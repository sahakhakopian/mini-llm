from __future__ import annotations

import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml

from mini_llm.config import to_dict

_FP8_EXCLUDE_TOKENS = (
    "embed", "bigram", "smear_gate", "attn_gate", "ve_gate", "w_r1", "w_w1", "qk_rope", "router",
)


class DistInfo(NamedTuple):
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_distributed() -> DistInfo:
    """Initialize process group (nccl on CUDA, gloo on CPU) and return local device info."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if torch.cuda.is_available():
        idx = local_rank if world_size > 1 else 0
        if world_size > 1:
            torch.cuda.set_device(idx)
            if not dist.is_initialized():
                dist.init_process_group(backend="nccl")
        device = torch.device("cuda", idx)
    elif world_size == 1 and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group(backend="gloo")
        device = torch.device("cpu")

    return DistInfo(rank=rank, local_rank=local_rank, world_size=world_size, device=device)


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def apply_fsdp2(
    model: nn.Module,
    param_dtype: torch.dtype = torch.bfloat16,
    reduce_dtype: torch.dtype = torch.float32,
    mesh: Any = None,
) -> nn.Module:
    if not _is_distributed():
        return model
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    kwargs: dict[str, Any] = {"mp_policy": MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=reduce_dtype)}
    if mesh is not None:
        kwargs["mesh"] = mesh
    # Shard blocks individually before the root module so FSDP2 overlaps per-layer all-gather.
    for block in getattr(model, "layers", None) or getattr(model, "blocks", None) or ():
        fully_shard(block, **kwargs)
    fully_shard(model, **kwargs)
    return model


def maybe_enable_fp8(model: nn.Module, use_fp8: bool) -> nn.Module:
    if not use_fp8:
        return model
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        print("[fp8] CUDA compute capability >= 8.9 required; skipping FP8.")
        return model

    from mini_llm.kernels import FastFP8Linear

    # Replace bias-free, 16-aligned hidden Linear layers with delayed-scaling FP8 kernels.
    def _replace(mod: nn.Module, prefix: str = "") -> None:
        for name, child in list(mod.named_children()):
            fqn = f"{prefix}.{name}" if prefix else name
            if (
                isinstance(child, nn.Linear)
                and child.bias is None
                and child.in_features % 16 == 0
                and child.out_features % 16 == 0
                and not any(tok in fqn.lower() for tok in _FP8_EXCLUDE_TOKENS)
            ):
                setattr(mod, name, FastFP8Linear(child.in_features, child.out_features, child.weight))
            else:
                _replace(child, fqn)

    _replace(model)
    return model


def refresh_fp8_state(model: nn.Module) -> None:
    """Advance delayed FP8 amax histories and refresh scale factors after each optimizer step."""
    from mini_llm.kernels import FastFP8Linear

    for mod in model.modules():
        if isinstance(mod, FastFP8Linear):
            mod.refresh_fp8_state(init=False)


def _fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{sec:02d}s" if m else f"{sec}s")


class Logger:
    """Hardware-neutral console and optional W&B training logger."""

    def __init__(
        self,
        backend: str = "console",
        project: str = "mini-llm",
        run_name: str | None = None,
        config: Any = None,
        rank: int = 0,
        total_steps: int | None = None,
    ):
        self.backend = backend
        self.enabled = rank == 0
        self._wandb = None
        self._tty = sys.stdout.isatty()
        self._total_steps = (
            total_steps
            if total_steps is not None
            else (int(config.max_steps) if getattr(config, "max_steps", None) else None)
        )
        self._t_start = self._t_last = time.perf_counter()
        self._last_step = 0

        if self.enabled and backend == "wandb":
            import wandb

            self._wandb = wandb
            wandb.init(project=project, name=run_name, config=to_dict(config) if config is not None else {})

    @classmethod
    def from_config(cls, log_cfg, config: Any = None, rank: int = 0) -> Logger:
        return cls(
            backend=log_cfg.backend, project=log_cfg.project, run_name=log_cfg.run_name,
            config=config, rank=rank,
        )

    def _style(self, text: str, code: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self._tty else text

    def log(self, metrics: dict[str, float], step: int) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        d_steps = max(1, step - self._last_step)
        sec_per_step = (now - self._t_last) / d_steps if self._last_step > 0 else (now - self._t_start) / max(1, step)
        self._t_last, self._last_step = now, step

        dim = lambda s: self._style(s, "2")
        bold = lambda s: self._style(s, "1")
        cyan = lambda s: self._style(s, "1;36")
        green = lambda s: self._style(s, "32")

        if self._total_steps:
            w = len(str(self._total_steps))
            parts = [cyan(f"step {step:{w}d}/{self._total_steps}")]
        else:
            parts = [cyan(f"step {step:6d}")]

        consumed: set[str] = set()
        if "loss" in metrics:
            consumed.add("loss")
            loss_val = f"{metrics['loss']:.4f}"
            s = f"{dim('loss')} {bold(loss_val)}"
            if "lm_loss" in metrics and "mtp_loss" in metrics:
                consumed.update(("lm_loss", "mtp_loss"))
                s += dim(f" (lm {metrics['lm_loss']:.4f}, mtp {metrics['mtp_loss']:.4f})")
            parts.append(s)
        if "grad_norm" in metrics:
            consumed.add("grad_norm")
            parts.append(f"{dim('grad_norm')} {metrics['grad_norm']:.2f}")
        if "lr" in metrics:
            consumed.add("lr")
            parts.append(f"{dim('lr')} {metrics['lr']:.2e}")
        if "tok_per_s" in metrics:
            consumed.add("tok_per_s")
            tok_str = f"{metrics['tok_per_s']:,.0f}"
            parts.append(f"{green(tok_str)} {dim('tok/s')}")

        for k, v in metrics.items():
            if k in consumed:
                continue
            if k == "reward_acc":
                parts.append(f"{dim('acc')} {100.0 * v:.1f}%")
            elif k.endswith("_lr"):
                parts.append(f"{dim(k)} {v:.2e}")
            elif isinstance(v, float):
                parts.append(f"{dim(k)} {v:.4f}")
            else:
                parts.append(f"{dim(k)} {v}")

        parts.append(dim(f"{sec_per_step * 1000.0:.0f}ms/step" if sec_per_step < 1.0 else f"{sec_per_step:.2f}s/step"))
        if self._total_steps and step < self._total_steps:
            parts.append(f"{dim('eta')} {_fmt_duration(sec_per_step * (self._total_steps - step))}")

        print(dim(" │ ").join(parts), flush=True)
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def finish(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None


def _resolve_save_dir(path: str | Path, step: int) -> tuple[Path, Path | None]:
    p = Path(path)
    return (p, p.parent) if p.name.startswith("step_") else (p / f"step_{step:07d}", p)


def _resolve_load_dir(path: str | Path) -> Path:
    p = Path(path)
    if p.is_symlink():
        p = p.resolve()
    if (p / "model.pt").exists():
        return p
    root = p.parent if (not p.exists() and p.name == "latest") else p
    step_dirs = sorted(d for d in root.glob("step_*") if d.is_dir() and (d / "model.pt").exists())
    if not step_dirs:
        raise FileNotFoundError(f"No checkpoint found in {p}")
    return step_dirs[-1]


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scheduler: Any,
    step: int,
    config: Any,
    keep_last_n: int = 3,
) -> Path:
    ckpt_dir, root_dir = _resolve_save_dir(path, step)
    distributed = _is_distributed()
    is_main = not distributed or dist.get_rank() == 0

    if distributed:
        # Gather full unsharded CPU state on rank 0 so checkpoints remain topology-agnostic.
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions, get_model_state_dict, get_optimizer_state_dict,
        )

        opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
        model_sd = get_model_state_dict(model, options=opts)
        optim_sd = get_optimizer_state_dict(model, optimizer, options=opts) if optimizer is not None else None
    else:
        model_sd = model.state_dict()
        optim_sd = optimizer.state_dict() if optimizer is not None else None

    if is_main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model_sd, ckpt_dir / "model.pt")
        torch.save(
            {"step": step, "optimizer": optim_sd, "scheduler": scheduler.state_dict() if scheduler else None},
            ckpt_dir / "train_state.pt",
        )
        (ckpt_dir / "config.yaml").write_text(
            yaml.safe_dump(to_dict(config) if config is not None else {}, sort_keys=False), encoding="utf-8"
        )
        if root_dir is not None:
            latest = root_dir / "latest"
            if latest.is_symlink() or latest.exists():
                latest.unlink()
            latest.symlink_to(ckpt_dir.name)
            if keep_last_n > 0:
                for old_dir in sorted(d for d in root_dir.glob("step_*") if d.is_dir())[:-keep_last_n]:
                    shutil.rmtree(old_dir, ignore_errors=True)

    if distributed:
        dist.barrier()
    return ckpt_dir


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
) -> dict[str, Any]:
    ckpt_dir = _resolve_load_dir(path)
    distributed = _is_distributed()
    is_main = not distributed or dist.get_rank() == 0

    model_sd = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True) if is_main else {}
    state_path = ckpt_dir / "train_state.pt"
    train_state = torch.load(state_path, map_location="cpu", weights_only=False) if (is_main and state_path.exists()) else {}

    if distributed:
        # Broadcast rank-0 full state dicts back into sharded FSDP2/TP/DDP modules.
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions, set_model_state_dict, set_optimizer_state_dict,
        )

        opts = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
        set_model_state_dict(model, model_sd, options=opts)
        if optimizer is not None and train_state.get("optimizer") is not None:
            set_optimizer_state_dict(model, optimizer, optim_state_dict=train_state["optimizer"], options=opts)
        meta = [train_state.get("step", 0), train_state.get("scheduler")]
        dist.broadcast_object_list(meta, src=0)
        step, sched_sd = meta
        if scheduler is not None and sched_sd is not None:
            scheduler.load_state_dict(sched_sd)
    else:
        model.load_state_dict(model_sd)
        step = train_state.get("step", 0)
        if optimizer is not None and train_state.get("optimizer") is not None:
            optimizer.load_state_dict(train_state["optimizer"])
        if scheduler is not None and train_state.get("scheduler") is not None:
            scheduler.load_state_dict(train_state["scheduler"])

    cfg_path = ckpt_dir / "config.yaml"
    config = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    return {"step": step, "config": config, "path": ckpt_dir}
