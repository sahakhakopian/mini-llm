from __future__ import annotations

from contextlib import nullcontext
import time
from typing import Any

import torch

from mini_llm.config import PretrainConfig, to_dict
from mini_llm.data import build_pretrain_dataloader
from mini_llm.model import Transformer
from mini_llm.optim import WSDScheduler, build_optimizer
from mini_llm.tokenizer import BPETokenizer, TiktokenTokenizer, load_tokenizer
from mini_llm.train_utils import Logger, cleanup_distributed, load_checkpoint, save_checkpoint, set_seed, setup_distributed


def train_pretrain(
    cfg: PretrainConfig,
    dataloader: Any = None,
    tokenizer: BPETokenizer | TiktokenTokenizer | None = None,
) -> dict[str, Any]:
    dist_info = setup_distributed()
    set_seed(cfg.seed + dist_info.rank)
    own_dl = dataloader is None
    logger = Logger.from_config(cfg.log, config=cfg, rank=dist_info.rank)
    try:
        if tokenizer is None:
            tokenizer = load_tokenizer(cfg.tokenizer_path)
        device = dist_info.device
        use_cuda = device.type == "cuda"
        model = Transformer(cfg.model).to(device=device, dtype=torch.bfloat16 if use_cuda else torch.float32)
        optimizer = build_optimizer(model, cfg.optim)
        scheduler = WSDScheduler.from_config(optimizer, cfg.optim, total_steps=cfg.max_steps)
        start_step = 0
        if cfg.checkpoint.resume_from:
            start_step = int(load_checkpoint(cfg.checkpoint.resume_from, model, optimizer, scheduler)["step"])
        if dataloader is None:
            dataloader = build_pretrain_dataloader(cfg.data, tokenizer, seed=cfg.seed, infinite=True, pin_memory=use_cuda)
        data_iter = iter(dataloader)
        model.train()
        t_log, tokens_since_log, last_metrics = time.perf_counter(), 0, {}
        for step in range(start_step + 1, cfg.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for _ in range(cfg.grad_accum_steps):
                batch = next(data_iter)
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    position_ids=batch["position_ids"].to(device),
                    labels=batch["labels"].to(device),
                )
                (out["loss"] / cfg.grad_accum_steps).backward()
                loss_acc += float(out["loss"].detach().item()) / cfg.grad_accum_steps
                tokens_since_log += int(batch["input_ids"].numel())
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip).item()) if cfg.optim.grad_clip > 0 else 0.0
            optimizer.step()
            scheduler.step(step)
            if step == start_step + 1 or step == cfg.max_steps or (cfg.log.log_interval > 0 and step % cfg.log.log_interval == 0):
                dt = max(time.perf_counter() - t_log, 1e-6)
                last_metrics = {"loss": loss_acc, "grad_norm": grad_norm, "lr": scheduler.get_last_lr()[0], "tok_per_s": tokens_since_log / dt}
                logger.log(last_metrics, step=step)
                t_log, tokens_since_log = time.perf_counter(), 0
            if cfg.checkpoint.save_interval > 0 and (step % cfg.checkpoint.save_interval == 0 or step == cfg.max_steps):
                save_checkpoint(cfg.checkpoint.dir, model, optimizer, scheduler, step, to_dict(cfg), keep_last_n=cfg.checkpoint.keep_last_n)
        return {"step": cfg.max_steps, "metrics": last_metrics}
    finally:
        if own_dl and dataloader is not None and hasattr(dataloader, "close"):
            dataloader.close()
        logger.finish()
        cleanup_distributed()
