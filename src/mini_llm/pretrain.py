from __future__ import annotations

from contextlib import nullcontext
import time
from typing import Any

import torch

from mini_llm.config import PretrainConfig
from mini_llm.data import build_pretrain_dataloader
from mini_llm.model import Transformer
from mini_llm.optim import WSDScheduler, build_optimizer
from mini_llm.parallel import apply_parallelism, build_parallel_state, shard_batch_for_cp
from mini_llm.tokenizer import BPETokenizer, TiktokenTokenizer, load_tokenizer
from mini_llm.train_utils import (
    Logger,
    cleanup_distributed,
    load_checkpoint,
    maybe_enable_fp8,
    refresh_fp8_state,
    save_checkpoint,
    set_seed,
    setup_distributed,
)


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _amp_ctx(device: torch.device, enabled: bool = True):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def estimate_flops_per_token(model: Transformer, seq_len: int) -> float:
    """Estimate active training FLOPs per token (6*N_active + attention + Loom)."""
    cfg = model.cfg
    raw = getattr(model, "_orig_mod", model)
    active_ratio = min(cfg.num_experts_per_tok, cfg.num_experts) / max(1, cfg.num_experts)

    n_active = 0.0
    for name, p in raw.named_parameters():
        if p.ndim != 2 or name.startswith(("tok_embed", "bigram_embed", "value_embeds")):
            continue
        n_active += p.numel() * active_ratio if (cfg.use_moe and ".ffn.experts." in name) else p.numel()
    if cfg.mtp_loss_weight > 0:
        n_active += cfg.mtp_steps * raw.lm_head.weight.numel()

    n_attn = cfg.n_layers + (cfg.mtp_steps if cfg.mtp_loss_weight > 0 else 0)
    pattern = cfg.sliding_window_pattern or "F"
    s_eff = sum(
        min(seq_len, cfg.sliding_window)
        if (cfg.sliding_window > 0 and pattern[i % len(pattern)].upper() == "S")
        else seq_len
        for i in range(n_attn)
    )
    attn_flops = 12.0 * cfg.dim * s_eff

    loom_flops = 0.0
    if cfg.use_loom:
        head_dim = cfg.dim // cfg.n_heads
        unit = 6.0 * cfg.n_heads * cfg.loom_d_k * head_dim
        loom_flops = unit * (4 * cfg.n_layers + 1 + 2 * max(cfg.n_layers - 1, 0))

    return 6.0 * n_active + attn_flops + loom_flops


class StaticCUDAGraphRunner:
    """Captures a microbatch forward+backward pass into a static CUDA Graph."""

    def __init__(
        self,
        model: torch.nn.Module,
        max_tokens: int,
        max_seqlen: int,
        max_docs: int,
        grad_accum_steps: int,
        bos_id: int,
        device: torch.device,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.max_seqlen = max_seqlen
        self.max_docs = max_docs
        self.grad_accum_steps = grad_accum_steps
        self.bos_id = bos_id
        self.device = device

        self.static_input_ids = torch.zeros(max_tokens, device=device, dtype=torch.int64)
        self.static_labels = torch.zeros(max_tokens, device=device, dtype=torch.int64)
        self.static_pos_ids = torch.arange(max_tokens, device=device, dtype=torch.int64) % max_seqlen
        self.static_prev_ids = torch.full((max_tokens,), bos_id, device=device, dtype=torch.int64)
        self.static_cu = torch.full((max_docs + 1,), max_tokens, device=device, dtype=torch.int32)

        dummy_cu = torch.arange(0, max_tokens + 1, max_seqlen, device=device, dtype=torch.int32)
        if int(dummy_cu[-1].item()) != max_tokens:
            dummy_cu = torch.cat([dummy_cu, torch.tensor([max_tokens], device=device, dtype=torch.int32)])
        n_cu = min(int(dummy_cu.numel()), max_docs + 1)
        self.static_cu[:n_cu].copy_(dummy_cu[:n_cu])
        self.static_cu[n_cu - 1] = max_tokens

        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_out: dict[str, torch.Tensor] | None = None
        self.stream = torch.cuda.Stream(device=device)

    def _copy_inputs(self, batch: dict[str, Any]) -> bool:
        cu = batch["cu_seqlens"]
        n_tok = int(batch["input_ids"].numel())
        if n_tok != self.max_tokens or int(cu.numel()) > self.max_docs + 1:
            return False
        self.static_input_ids.copy_(batch["input_ids"], non_blocking=True)
        self.static_labels.copy_(batch["labels"], non_blocking=True)
        self.static_pos_ids.copy_(batch["position_ids"], non_blocking=True)
        self.static_prev_ids.copy_(batch["prev_token_ids"], non_blocking=True)
        # Pad trailing cu_seqlens entries with n_tok so static graph kernels see empty tail docs.
        n_cu = int(cu.numel())
        self.static_cu[:n_cu].copy_(cu.to(torch.int32), non_blocking=True)
        if n_cu < self.max_docs + 1:
            self.static_cu[n_cu:].fill_(n_tok)
        return True

    def _fwd_bwd(self) -> dict[str, torch.Tensor]:
        out = self.model(
            input_ids=self.static_input_ids,
            position_ids=self.static_pos_ids,
            cu_seqlens=self.static_cu,
            max_seqlen=self.max_seqlen,
            prev_token_ids=self.static_prev_ids,
            labels=self.static_labels,
            bos_id=self.bos_id,
        )
        (out["loss"] / self.grad_accum_steps).backward()
        return out

    def _capture(self) -> None:
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                for p in self.model.parameters():
                    if p.requires_grad:
                        p.grad = None
                self._fwd_bwd()
        torch.cuda.current_stream(self.device).wait_stream(self.stream)

        # Persistent zeroed grad buffers so graph replays accumulate gradients in-place.
        for p in self.model.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p) if p.grad is None else p.grad.zero_()

        torch.cuda.synchronize(self.device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream, capture_error_mode="thread_local"):
            self.static_out = self._fwd_bwd()

    def run_microbatch(self, batch: dict[str, Any]) -> dict[str, torch.Tensor] | None:
        # Fall back to eager execution if a batch exceeds static token/doc bounds.
        if not self._copy_inputs(batch):
            return None
        if self.graph is None:
            self._capture()
        self.graph.replay()
        return self.static_out


def train_pretrain(
    cfg: PretrainConfig,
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
        if cfg.model.vocab_size < tokenizer.vocab_size:
            cfg.model.vocab_size = ((tokenizer.vocab_size + 127) // 128) * 128

        device = dist_info.device
        use_cuda = device.type == "cuda"
        pstate = build_parallel_state(cfg.parallel, device_type=device.type)
        want_fsdp2 = bool(cfg.use_fsdp2 or cfg.parallel.use_fsdp2)
        model_dtype = torch.bfloat16 if (use_cuda and not want_fsdp2) else torch.float32

        raw_model = Transformer(cfg.model).to(device=device, dtype=model_dtype)
        raw_model = maybe_enable_fp8(raw_model, cfg.use_fp8)
        wrapped_model, pp_runner = apply_parallelism(
            raw_model, cfg.parallel, pstate, use_fsdp2_override=cfg.use_fsdp2
        )

        optimizer = build_optimizer(wrapped_model, cfg.optim)
        scheduler = WSDScheduler.from_config(optimizer, cfg.optim, total_steps=cfg.max_steps)

        start_step = 0
        if cfg.checkpoint.resume_from:
            ckpt = load_checkpoint(cfg.checkpoint.resume_from, wrapped_model, optimizer, scheduler)
            start_step = int(ckpt["step"])

        model: torch.nn.Module = wrapped_model
        if cfg.compile_model and use_cuda and pp_runner is None:
            torch._dynamo.config.cache_size_limit = 64
            model = torch.compile(wrapped_model)

        if dataloader is None:
            dataloader = build_pretrain_dataloader(
                cfg.data,
                tokenizer,
                seed=cfg.seed + pstate.dp_rank,
                infinite=True,
                pin_memory=use_cuda,
            )

        data_iter = iter(dataloader)
        model.train()

        # Static CUDA graphs require fixed tensor shapes; skip for MoE or multi-rank runs.
        use_graphs = bool(
            cfg.use_cuda_graphs and use_cuda and not want_fsdp2 and not cfg.model.use_moe and pstate.world_size == 1
        )
        graph_runner = (
            StaticCUDAGraphRunner(
                model=model,
                max_tokens=cfg.data.max_tokens_per_batch,
                max_seqlen=cfg.data.max_seq_len,
                max_docs=cfg.max_docs_per_batch,
                grad_accum_steps=cfg.grad_accum_steps,
                bos_id=tokenizer.bos_id,
                device=device,
            )
            if use_graphs
            else None
        )
        if graph_runner is not None:
            graph_runner._capture()

        t_log = time.perf_counter()
        tokens_since_log = 0
        last_metrics: dict[str, float] = {}

        for step in range(start_step + 1, cfg.max_steps + 1):
            # Keep grad buffers allocated (set_to_none=False) when replaying captured CUDA graphs.
            optimizer.zero_grad(set_to_none=not (graph_runner is not None and graph_runner.graph is not None))
            acc = {k: torch.zeros((), device=device, dtype=torch.float32) for k in ("loss", "lm_loss", "mtp_loss", "aux_loss")}

            for _ in range(cfg.grad_accum_steps):
                batch = next(data_iter)
                if pstate.cp_size > 1:
                    batch = shard_batch_for_cp(batch, pstate.cp_rank, pstate.cp_size)

                if pp_runner is not None:
                    out = pp_runner.run_microbatch(batch, cfg.grad_accum_steps, tokenizer.bos_id, dtype=model_dtype)
                else:
                    out = graph_runner.run_microbatch(batch) if graph_runner is not None else None
                    if out is None:
                        with _amp_ctx(device, enabled=model_dtype != torch.bfloat16):
                            out = model(
                                input_ids=batch["input_ids"].to(device, non_blocking=use_cuda),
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
                    acc[k].add_(out[k].detach())
                if "aux_loss" in out:
                    acc["aux_loss"].add_(out["aux_loss"].detach())
                tokens_since_log += int(batch["input_ids"].numel())

            grad_norm_t = (
                torch.nn.utils.clip_grad_norm_(wrapped_model.parameters(), cfg.optim.grad_clip)
                if cfg.optim.grad_clip > 0
                else None
            )
            optimizer.step()
            # Re-quantize cached FP8 weight tensors after each parameter update.
            if cfg.use_fp8:
                refresh_fp8_state(wrapped_model)
            scheduler.step(step)

            if step == start_step + 1 or step == cfg.max_steps or (cfg.log.log_interval > 0 and step % cfg.log.log_interval == 0):
                _sync_device(device)
                dt = max(time.perf_counter() - t_log, 1e-6)
                tok_s = tokens_since_log / dt
                last_metrics = {
                    "loss": float(acc["loss"].item()) / cfg.grad_accum_steps,
                    "lm_loss": float(acc["lm_loss"].item()) / cfg.grad_accum_steps,
                    "mtp_loss": float(acc["mtp_loss"].item()) / cfg.grad_accum_steps,
                    "grad_norm": float(grad_norm_t.item()) if grad_norm_t is not None else 0.0,
                    "lr": scheduler.get_last_lr()[0],
                    "tok_per_s": tok_s,
                }
                if cfg.model.use_moe:
                    last_metrics["aux_loss"] = float(acc["aux_loss"].item()) / cfg.grad_accum_steps
                logger.log(last_metrics, step=step)
                t_log = time.perf_counter()
                tokens_since_log = 0

            if cfg.checkpoint.save_interval > 0 and (step % cfg.checkpoint.save_interval == 0 or step == cfg.max_steps):
                save_checkpoint(
                    cfg.checkpoint.dir,
                    wrapped_model,
                    optimizer,
                    scheduler,
                    step,
                    cfg,
                    keep_last_n=cfg.checkpoint.keep_last_n,
                )

        return {"step": cfg.max_steps, "metrics": last_metrics}
    finally:
        if own_dataloader and dataloader is not None and hasattr(dataloader, "close"):
            dataloader.close()
        logger.finish()
        cleanup_distributed()
