from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import time
from typing import Any

import torch
import yaml

from mini_llm.config import ModelConfig, SFTConfig, from_dict, to_dict
from mini_llm.data import build_sft_dataloader
from mini_llm.model import Transformer
from mini_llm.optim import WSDScheduler, build_optimizer
from mini_llm.parallel import apply_parallelism, build_parallel_state, shard_batch_for_cp
from mini_llm.tokenizer import BPETokenizer, TiktokenTokenizer, load_tokenizer
from mini_llm.train_utils import (
    Logger,
    _resolve_load_dir,
    cleanup_distributed,
    load_checkpoint,
    maybe_enable_fp8,
    refresh_fp8_state,
    save_checkpoint,
    set_seed,
    setup_distributed,
)


def resolve_model_config(ckpt_path: str | Path, fallback: ModelConfig | None = None) -> ModelConfig:
    """Walk checkpoint ancestry via `init_from` until a saved `model` config is found."""
    visited: set[Path] = set()
    cur = Path(ckpt_path)
    while True:
        ckpt_dir = _resolve_load_dir(cur)
        if ckpt_dir in visited:
            break
        visited.add(ckpt_dir)
        cfg_path = ckpt_dir / "config.yaml"
        if not cfg_path.exists():
            break
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, dict) and isinstance(raw.get("model"), dict):
            return from_dict(ModelConfig, raw["model"])
        parent = raw.get("init_from") if isinstance(raw, dict) else None
        if not parent:
            break
        cur = Path(parent)
    return fallback if fallback is not None else ModelConfig()


def load_base_model(
    ckpt_path: str | Path,
    device: torch.device,
    fallback_model_cfg: ModelConfig | None = None,
) -> tuple[Transformer, ModelConfig]:
    model_cfg = resolve_model_config(ckpt_path, fallback=fallback_model_cfg)
    model = Transformer(model_cfg).to(device)
    load_checkpoint(ckpt_path, model)
    return model, model_cfg


def train_sft(
    cfg: SFTConfig,
    dataloader: Any = None,
    tokenizer: BPETokenizer | TiktokenTokenizer | None = None,
) -> dict[str, Any]:
    dist_info = setup_distributed()
    set_seed(cfg.seed + dist_info.rank)
    own_dataloader = dataloader is None
    logger = Logger.from_config(cfg.log, config=cfg, rank=dist_info.rank)

    try:
        if tokenizer is None:
            tokenizer = load_tokenizer(cfg.tokenizer_path)

        device = dist_info.device
        use_cuda = device.type == "cuda"
        pstate = build_parallel_state(cfg.parallel, device_type=device.type)
        model, model_cfg = load_base_model(cfg.init_from, device)
        model = maybe_enable_fp8(model, cfg.use_fp8)
        model, _ = apply_parallelism(model, cfg.parallel, pstate, use_fsdp2_override=cfg.use_fsdp2)

        optimizer = build_optimizer(model, cfg.optim)
        scheduler = WSDScheduler.from_config(optimizer, cfg.optim, total_steps=cfg.max_steps)

        start_step = 0
        if cfg.checkpoint.resume_from:
            ckpt = load_checkpoint(cfg.checkpoint.resume_from, model, optimizer, scheduler)
            start_step = int(ckpt["step"])

        if dataloader is None:
            dataloader = build_sft_dataloader(
                cfg.data,
                tokenizer,
                enable_thinking=cfg.enable_thinking,
                seed=cfg.seed + pstate.dp_rank,
                infinite=True,
                pin_memory=use_cuda,
            )

        data_iter = iter(dataloader)
        model.train()
        # Carry forward resolved model config so downstream stages inherit architecture settings.
        save_cfg = {**to_dict(cfg), "model": to_dict(model_cfg)}
        amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_cuda else nullcontext

        t_log = time.perf_counter()
        tokens_since_log = 0
        last_metrics: dict[str, float] = {}

        for step in range(start_step + 1, cfg.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            acc = {"loss": 0.0, "lm_loss": 0.0, "mtp_loss": 0.0, "aux_loss": 0.0}

            for _ in range(cfg.grad_accum_steps):
                batch = next(data_iter)
                if pstate.cp_size > 1:
                    batch = shard_batch_for_cp(batch, pstate.cp_rank, pstate.cp_size)

                input_ids = batch["input_ids"].to(device, non_blocking=use_cuda)
                with amp_ctx():
                    # Labels already mask non-assistant tokens to -100 via the SFT dataloader.
                    out = model(
                        input_ids=input_ids,
                        position_ids=batch["position_ids"].to(device, non_blocking=use_cuda),
                        cu_seqlens=batch["cu_seqlens"].to(device, non_blocking=use_cuda),
                        max_seqlen=int(batch["max_seqlen"]),
                        prev_token_ids=batch["prev_token_ids"].to(device, non_blocking=use_cuda),
                        labels=batch["labels"].to(device, non_blocking=use_cuda),
                        bos_id=tokenizer.bos_id,
                    )
                    loss = out["loss"] / cfg.grad_accum_steps
                loss.backward()

                for k in ("loss", "lm_loss", "mtp_loss"):
                    acc[k] += float(out[k].detach().item()) / cfg.grad_accum_steps
                if "aux_loss" in out:
                    acc["aux_loss"] += float(out["aux_loss"].detach().item()) / cfg.grad_accum_steps
                tokens_since_log += int(input_ids.numel())

            grad_norm = (
                float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip).item())
                if cfg.optim.grad_clip > 0
                else 0.0
            )
            optimizer.step()
            # Re-quantize cached FP8 weights after each optimizer update.
            if cfg.use_fp8:
                refresh_fp8_state(model)
            scheduler.step(step)

            if step == start_step + 1 or step == cfg.max_steps or (cfg.log.log_interval > 0 and step % cfg.log.log_interval == 0):
                dt = max(time.perf_counter() - t_log, 1e-6)
                last_metrics = {
                    "loss": acc["loss"],
                    "lm_loss": acc["lm_loss"],
                    "mtp_loss": acc["mtp_loss"],
                    "grad_norm": grad_norm,
                    "lr": scheduler.get_last_lr()[0],
                    "tok_per_s": tokens_since_log / dt,
                }
                if model_cfg.use_moe:
                    last_metrics["aux_loss"] = acc["aux_loss"]
                logger.log(last_metrics, step=step)
                t_log = time.perf_counter()
                tokens_since_log = 0

            if cfg.checkpoint.save_interval > 0 and (step % cfg.checkpoint.save_interval == 0 or step == cfg.max_steps):
                save_checkpoint(
                    cfg.checkpoint.dir,
                    model,
                    optimizer,
                    scheduler,
                    step,
                    save_cfg,
                    keep_last_n=cfg.checkpoint.keep_last_n,
                )

        return {"step": cfg.max_steps, "metrics": last_metrics}
    finally:
        if own_dataloader and dataloader is not None and hasattr(dataloader, "close"):
            dataloader.close()
        logger.finish()
        cleanup_distributed()
