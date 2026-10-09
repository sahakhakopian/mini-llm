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
