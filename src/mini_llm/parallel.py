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


def slice_layers_for_pp(model: Transformer, pp_rank: int, pp_size: int) -> tuple[int, int]:
    """Keep only this pipeline stage's contiguous layer slice on the current rank."""
    n = len(model.layers)
    base, rem = divmod(n, pp_size)
    start = pp_rank * base + min(pp_rank, rem)
    end = start + base + (1 if pp_rank < rem else 0)

    model.layers = nn.ModuleList(list(model.layers)[start:end])
    # Drop non-local boundary modules so only first/last stages hold embedding and output heads.
    if pp_rank > 0:
        model.tok_embed = nn.Identity()  # type: ignore[assignment]
        model.bigram_embed = model.smear_gate = model.loom_embed_write = model.value_embeds = None
    if pp_rank < pp_size - 1:
        model.final_norm = nn.Identity()  # type: ignore[assignment]
        model.lm_head = nn.Identity()  # type: ignore[assignment]
        model.mtp_heads = nn.ModuleList()
    return start, end


class PipelineStageRunner:
    """Minimal GPipe P2P schedule across pipeline stages."""

    def __init__(self, model: Transformer, pp_rank: int, pp_size: int, pp_group: Any, device: torch.device) -> None:
        self.model = model
        self.pp_rank, self.pp_size, self.pp_group, self.device = pp_rank, pp_size, pp_group, device
        self.is_first, self.is_last = pp_rank == 0, pp_rank == pp_size - 1
        self.prev_rank = dist.get_global_rank(pp_group, pp_rank - 1) if not self.is_first else -1
        self.next_rank = dist.get_global_rank(pp_group, pp_rank + 1) if not self.is_last else -1

    def forward_stage(
        self, h_in: torch.Tensor | None, batch: dict[str, Any], bos_id: int
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        pos_ids = batch["position_ids"].to(self.device)
        cu = batch["cu_seqlens"].to(self.device, dtype=torch.int32)
        max_s = int(batch["max_seqlen"])

        if self.is_first:
            h = self.model._embed_tokens(
                batch["input_ids"].to(self.device), pos_ids,
                prev_token_ids=batch["prev_token_ids"].to(self.device), bos_id=bos_id,
            )
        else:
            assert h_in is not None
            h = h_in

        for layer in self.model.layers:
            h = layer(h, self.model.rope_cos, self.model.rope_sin, pos_ids, cu_seqlens=cu, max_seqlen=max_s)

        if not self.is_last:
            return h, None

        from mini_llm.kernels import triton_softcap_cross_entropy

        logits = self.model.lm_head(self.model.final_norm(h))
        lm_loss = triton_softcap_cross_entropy(
            logits, batch["labels"].to(self.device), softcap=self.model.cfg.final_logit_softcap
        )
        aux = [l.ffn.last_aux_loss for l in self.model.layers if isinstance(l.ffn, MoELayer) and l.ffn.last_aux_loss is not None]
        aux_loss = torch.stack(aux).mean() if aux else torch.zeros_like(lm_loss)
        total = lm_loss + aux_loss
        return total, {"loss": total, "lm_loss": lm_loss, "mtp_loss": torch.zeros_like(lm_loss), "aux_loss": aux_loss}

    def run_microbatch(
        self, batch: dict[str, Any], grad_accum_steps: int, bos_id: int, dtype: torch.dtype | None = None
    ) -> dict[str, torch.Tensor]:
        act_dtype = dtype or next(self.model.parameters()).dtype
        h_in: torch.Tensor | None = None
        # GPipe P2P handoff: recv upstream activations, send output forward, then pass grads back.
        if not self.is_first:
            T = int(batch["input_ids"].numel())
            h_in = torch.empty((T, self.model.cfg.dim), device=self.device, dtype=act_dtype, requires_grad=True)
            dist.recv(h_in, src=self.prev_rank, group=self.pp_group)

        out_t, metrics = self.forward_stage(h_in, batch, bos_id)

        if not self.is_last:
            dist.send(out_t.detach(), dst=self.next_rank, group=self.pp_group)
            grad_out = torch.empty_like(out_t)
            dist.recv(grad_out, src=self.next_rank, group=self.pp_group)
            out_t.backward(grad_out)
        else:
            (out_t / grad_accum_steps).backward()

        if not self.is_first and h_in is not None and h_in.grad is not None:
            dist.send(h_in.grad, dst=self.prev_rank, group=self.pp_group)

        if metrics is not None:
            return metrics
        zero = torch.zeros((), device=self.device, dtype=torch.float32)
        return {"loss": zero, "lm_loss": zero, "mtp_loss": zero, "aux_loss": zero}


def apply_parallelism(
    model: Transformer, cfg: ParallelConfig, pstate: ParallelState, use_fsdp2_override: bool = False
) -> tuple[nn.Module, PipelineStageRunner | None]:
    """Apply PP -> EP -> TP -> CP -> FSDP2/DDP in canonical order."""
    pp_runner: PipelineStageRunner | None = None
    if pstate.pp_size > 1 and pstate.pp_group is not None:
        slice_layers_for_pp(model, pstate.pp_rank, pstate.pp_size)
        device = next(model.parameters()).device
        pp_runner = PipelineStageRunner(model, pstate.pp_rank, pstate.pp_size, pstate.pp_group, device)

    if pstate.ep_size > 1:
        apply_expert_parallel(model, pstate.ep_group, pstate.ep_rank, pstate.ep_size)
    if pstate.tp_size > 1 and pstate.tp_mesh is not None:
        apply_tensor_parallel(model, pstate.tp_mesh, sequence_parallel=cfg.sequence_parallel)
    if pstate.cp_size > 1 and pstate.cp_group is not None:
        apply_context_parallel(model, pstate.cp_group)

    want_fsdp2 = bool(cfg.use_fsdp2 or use_fsdp2_override)
    if pstate.dp_size > 1 and pstate.dp_mesh is not None:
        if want_fsdp2:
            from mini_llm.train_utils import apply_fsdp2

            return apply_fsdp2(model, mesh=pstate.dp_mesh), pp_runner
        from torch.nn.parallel import DistributedDataParallel as DDP

        return DDP(model, process_group=pstate.dp_mesh.get_group()), pp_runner
    return model, pp_runner
