from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from mini_llm.config import ParallelConfig
from mini_llm.model import Attention, LoomAttention, MoELayer, SwiGLU, Transformer


@dataclass
class ParallelState:
    world_size: int = 1
    rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    cp_size: int = 1
    cp_rank: int = 0
    pp_size: int = 1
    pp_rank: int = 0
    mesh: Any = None
    dp_mesh: Any = None
    tp_mesh: Any = None
    ep_group: Any = None
    cp_group: Any = None
    pp_group: Any = None


def build_parallel_state(cfg: ParallelConfig, device_type: str | None = None) -> ParallelState:
    """Build a 4D DeviceMesh (pp, dp, cp, tp) plus optional EP process group."""
    if not (dist.is_available() and dist.is_initialized()):
        return ParallelState()

    world_size, rank = dist.get_world_size(), dist.get_rank()
    pp, cp, tp, ep = max(1, int(cfg.pp_size)), max(1, int(cfg.cp_size)), max(1, int(cfg.tp_size)), max(1, int(cfg.ep_size))

    denom = pp * cp * tp
    if world_size % denom != 0:
        raise ValueError(f"world_size ({world_size}) must be divisible by pp*cp*tp ({denom})")
    dp = int(cfg.dp_size)
    # Auto-fill DP across remaining ranks when dp_size is unset or defaults to 1.
    if dp <= 0 or (dp == 1 and world_size > denom):
        dp = world_size // denom
    if pp * dp * cp * tp != world_size:
        raise ValueError(f"pp({pp})*dp({dp})*cp({cp})*tp({tp}) != world_size({world_size})")

    from torch.distributed.device_mesh import init_device_mesh

    dev = device_type or ("cuda" if torch.cuda.is_available() else "cpu")
    mesh_dev = "cuda" if dev == "cuda" else "cpu"
    # Order mesh outer->inner (pp, dp, cp, tp) so highest-bandwidth collectives stay on inner ranks.
    mesh = init_device_mesh(mesh_dev, (pp, dp, cp, tp), mesh_dim_names=("pp", "dp", "cp", "tp"))
    pp_mesh, dp_mesh, cp_mesh, tp_mesh = mesh["pp"], mesh["dp"], mesh["cp"], mesh["tp"]

    ep_group, ep_rank = None, 0
    if ep > 1:
        # Shard MoE experts across contiguous EP subgroups inside each pipeline stage.
        stage_size = dp * cp * tp
        if stage_size % ep != 0:
            raise ValueError(f"dp*cp*tp ({stage_size}) must be divisible by ep_size ({ep})")
        for base in range(0, world_size, ep):
            ranks = list(range(base, base + ep))
            grp = dist.new_group(ranks)
            if rank in ranks:
                ep_group, ep_rank = grp, ranks.index(rank)

    return ParallelState(
        world_size=world_size, rank=rank,
        dp_size=dp, dp_rank=dp_mesh.get_local_rank(),
        tp_size=tp, tp_rank=tp_mesh.get_local_rank(),
        ep_size=ep, ep_rank=ep_rank,
        cp_size=cp, cp_rank=cp_mesh.get_local_rank(),
        pp_size=pp, pp_rank=pp_mesh.get_local_rank(),
        mesh=mesh, dp_mesh=dp_mesh, tp_mesh=tp_mesh,
        ep_group=ep_group,
        cp_group=cp_mesh.get_group() if cp > 1 else None,
        pp_group=pp_mesh.get_group() if pp > 1 else None,
    )


def apply_tensor_parallel(model: Transformer, tp_mesh: Any, sequence_parallel: bool = False) -> Transformer:
    """Shard attention heads and FFN channels across tp_mesh using DTensor TP."""
    tp_size = tp_mesh.size()
    if tp_size <= 1:
        return model

    from torch.distributed.tensor.parallel import (
        ColwiseParallel, RowwiseParallel, SequenceParallel, parallelize_module,
    )

    ffn_plan = {"gate_up_proj": ColwiseParallel(), "down_proj": RowwiseParallel()}
    for layer in model.layers:
        if isinstance(layer.attn, Attention):
            if layer.attn.n_heads % tp_size != 0 or layer.attn.n_kv_heads % tp_size != 0:
                raise ValueError(f"Attention heads ({layer.attn.n_heads}, {layer.attn.n_kv_heads}) must divide tp_size ({tp_size})")
            # Adjust local head counts to match column-sharded QKV output before wrapping.
            layer.attn.n_heads //= tp_size
            layer.attn.n_kv_heads //= tp_size
            layer.attn.q_dim //= tp_size
            layer.attn.kv_dim //= tp_size
            parallelize_module(layer.attn, tp_mesh, {"qkv_proj": ColwiseParallel(), "o_proj": RowwiseParallel()})

        if isinstance(layer.ffn, SwiGLU):
            parallelize_module(layer.ffn, tp_mesh, ffn_plan)
        elif isinstance(layer.ffn, MoELayer):
            if layer.ffn.shared_expert is not None:
                parallelize_module(layer.ffn.shared_expert, tp_mesh, ffn_plan)
            # TP-shard routed experts only when EP is inactive; otherwise EP owns expert sharding.
            if layer.ffn.ep_size == 1:
                for exp in layer.ffn.experts:
                    parallelize_module(exp, tp_mesh, ffn_plan)

        if sequence_parallel:
            parallelize_module(layer, tp_mesh, {"attn_norm": SequenceParallel(), "ffn_norm": SequenceParallel()})
    return model


def apply_expert_parallel(model: Transformer, ep_group: Any, ep_rank: int, ep_size: int) -> Transformer:
    """Shard MoE routed experts evenly across ep_group ranks."""
    if ep_size <= 1 or ep_group is None:
        return model
    for layer in model.layers:
        if isinstance(layer.ffn, MoELayer):
            moe = layer.ffn
            if moe.num_experts % ep_size != 0:
                raise ValueError(f"num_experts ({moe.num_experts}) must be divisible by ep_size ({ep_size})")
            local_e = moe.num_experts // ep_size
            start, end = ep_rank * local_e, (ep_rank + 1) * local_e
            moe.experts = nn.ModuleList(list(moe.experts)[start:end])
            moe.ep_group, moe.ep_rank, moe.ep_size = ep_group, ep_rank, ep_size
            moe.expert_start, moe.expert_end = start, end
    return model


def apply_context_parallel(model: Transformer, cp_group: Any) -> Transformer:
    """Attach cp_group to attention layers for sequence-sharded KV all-gather."""
    if cp_group is None:
        return model
    for layer in model.layers:
        if isinstance(layer.attn, (Attention, LoomAttention)):
            layer.attn.cp_group = cp_group
    return model


def shard_batch_for_cp(batch: dict[str, Any], cp_rank: int, cp_size: int) -> dict[str, Any]:
    """Slice a packed 1D batch evenly across Context Parallel ranks."""
    if cp_size <= 1:
        return batch
    chunk = int(batch["input_ids"].numel()) // cp_size
    start, end = cp_rank * chunk, (cp_rank + 1) * chunk
    return {
        "input_ids": batch["input_ids"][start:end],
        "labels": batch["labels"][start:end],
        "position_ids": batch["position_ids"][start:end],
        "prev_token_ids": batch["prev_token_ids"][start:end],
        "cu_seqlens": torch.tensor([0, chunk], dtype=torch.int32),
        "max_seqlen": chunk,
    }


