from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_varlen_func
except ImportError:
    flash_attn_varlen_func = None

from mini_llm.config import ModelConfig
from mini_llm.kernels import (
    triton_loom_read,
    triton_loom_shift_norm,
    triton_loom_write,
    triton_moe_combine,
    triton_paged_attention,
    triton_qk_norm_rope,
    triton_rmsnorm,
    triton_softcap_cross_entropy,
    triton_swiglu_fused,
    triton_xsa_attn_gate,
)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _rms_norm_unit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)


def _maybe_compile(fn):
    return torch.compile(fn, dynamic=True) if (torch.cuda.is_available() and torch.version.hip is None) else fn


def _precompute_rope(max_seq_len: int, rope_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _is_sliding_layer(layer_idx: int, pattern: str, sliding_window: int) -> bool:
    return sliding_window > 0 and bool(pattern) and pattern[layer_idx % len(pattern)].upper() == "S"


def _window_sizes(layer_idx: int, cfg: ModelConfig) -> tuple[tuple[int, int], int]:
    # Hybrid SWA/full attention: FlashAttention uses inclusive left radius (W - 1, 0), decode uses window W.
    if _is_sliding_layer(layer_idx, cfg.sliding_window_pattern, cfg.sliding_window):
        return (cfg.sliding_window - 1, 0), int(cfg.sliding_window)
    return (-1, -1), -1


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return triton_rmsnorm(x, self.weight, self.eps)


@_maybe_compile
def _loom_build_q_eff(
    r2_out: torch.Tensor, rg_out: torch.Tensor, rg_bar_out: torch.Tensor,
    q_bar: torch.Tensor, c_qk: torch.Tensor, c_vo: torch.Tensor, H: int, DK: int,
) -> torch.Tensor:
    # Combine dynamic token-conditioned read keys with learned static templates across the 4 (Q, K, V, O_m) arms.
    T = r2_out.shape[0]
    rk = r2_out.view(T, 4, H, DK).float()
    rk = rk * torch.rsqrt(rk.square().mean(dim=-1, keepdim=True) + 1e-4)
    dyn_g = 0.1 * torch.sigmoid(rg_out.view(T, 4, H, 1).float())
    stat_g = (1.1 / 0.99) * torch.sigmoid(rg_bar_out.view(T, 4, H, 1).float())
    q_eff = dyn_g * rk + stat_g * q_bar.float().unsqueeze(0)
    scales = torch.stack([c_qk, c_qk, c_vo, c_vo]).view(1, 4, 1, 1).float()
    return (q_eff * scales).to(r2_out.dtype).reshape(T, 4 * H, DK)


@_maybe_compile
def _loom_rope_cat(
    q_tilde: torch.Tensor, k_tilde: torch.Tensor, qr_raw: torch.Tensor, kr_raw: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, pos_ids: torch.Tensor, qk_content: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    c, s = cos[pos_ids].unsqueeze(1).to(qr_raw.dtype), sin[pos_ids].unsqueeze(1).to(qr_raw.dtype)
    q1, q2 = qr_raw.chunk(2, dim=-1)
    k1, k2 = kr_raw.chunk(2, dim=-1)
    q_rope = torch.cat((q1 * c - q2 * s, q2 * c + q1 * s), dim=-1)
    k_rope = torch.cat((k1 * c - k2 * s, k2 * c + k1 * s), dim=-1)
    if qk_content > 0:
        return torch.cat((q_tilde[..., :qk_content], q_rope), dim=-1), torch.cat((k_tilde[..., :qk_content], k_rope), dim=-1)
    return q_rope, k_rope


@_maybe_compile
def _loom_write_prep(
    w2_out: torch.Tensor, wg_out: torch.Tensor, content: torch.Tensor,
    H: int, DK: int, norm_content: bool, eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T = w2_out.shape[0]
    wk = w2_out.view(T, H, DK).float()
    wk = (wk * torch.rsqrt(wk.square().mean(dim=-1, keepdim=True) + eps)).to(w2_out.dtype)
    cf = content.float()
    if norm_content:
        cf = cf * torch.rsqrt(cf.square().mean(dim=-1, keepdim=True) + eps)
    gc = (torch.sigmoid(wg_out.float()).unsqueeze(-1) * cf).to(w2_out.dtype)
    return wk.transpose(1, 2).contiguous(), gc


def _write_kv_cache(
    kv_cache: Any, layer_idx: int, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(kv_cache, "write"):
        kv_cache.write(layer_idx, k, v, slot_mapping)
        return kv_cache.get_layer_cache(layer_idx) if hasattr(kv_cache, "get_layer_cache") else (kv_cache.k_cache[layer_idx], kv_cache.v_cache[layer_idx])
    k_layer, v_layer = kv_cache.k_cache[layer_idx], kv_cache.v_cache[layer_idx]
    bs = k_layer.shape[1]
    slots = slot_mapping.to(torch.int64)
    k_layer[slots // bs, slots % bs] = k.to(k_layer.dtype)
    v_layer[slots // bs, slots % bs] = v.to(v_layer.dtype)
    return k_layer, v_layer


def _gather_paged_kv(
    k_layer: torch.Tensor, v_layer: torch.Tensor, block_tables: torch.Tensor, context_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    # Materialize contiguous varlen K/V from paged blocks for chunked prefill or multi-token verification.
    bs = k_layer.shape[1]
    ctx = context_lens.to(torch.int64)
    seq_ids = torch.repeat_interleave(torch.arange(ctx.shape[0], device=ctx.device, dtype=torch.int64), ctx)
    cu_k = torch.zeros(ctx.shape[0] + 1, device=ctx.device, dtype=torch.int32)
    cu_k[1:] = torch.cumsum(context_lens.to(torch.int32), dim=0)
    tok_pos = torch.arange(seq_ids.shape[0], device=ctx.device, dtype=torch.int64) - cu_k[seq_ids].to(torch.int64)
    phys = block_tables[seq_ids, tok_pos // bs].to(torch.int64)
    offs = tok_pos % bs
    max_k = int(context_lens.max().item()) if context_lens.numel() > 0 else 0
    return k_layer[phys, offs], v_layer[phys, offs], cu_k, max_k


def _sdpa_causal(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    scale: float, window_size: int, softcap: float, q_offset: int = 0,
) -> torch.Tensor:
    rep = q.shape[1] // k.shape[1]
    if rep > 1:
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    Lq, Lk = q.shape[0], k.shape[0]
    q_idx = torch.arange(Lq, device=q.device) + q_offset
    k_idx = torch.arange(Lk, device=q.device)
    causal = k_idx[None, :] <= q_idx[:, None]
    if window_size > 0:
        causal = causal & ((q_idx[:, None] - k_idx[None, :]) < window_size)
    scores = torch.einsum("thd,shd->hts", q.float(), k.float()) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    scores = scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
    return torch.einsum("hts,shd->thd", torch.softmax(scores, dim=-1), v.float()).to(q.dtype)


def _horizontal_attn(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_idx: int,
    scale: float, fa_window_size: tuple[int, int], decode_window_size: int, softcap: float,
    cu_seqlens: torch.Tensor | None, max_seqlen: int | None,
    kv_cache: Any, slot_mapping: torch.Tensor | None, block_tables: torch.Tensor | None,
    context_lens: torch.Tensor | None, is_decode: bool, cp_group: Any = None,
) -> torch.Tensor:
    orig_dtype = q.dtype
    if cp_group is not None and kv_cache is None:
        # Context Parallelism: all-gather K/V across sequence shards and apply rank-offset causal mask.
        import torch.distributed as dist
        import torch.distributed.nn.functional as dist_fn

        if dist.get_world_size(cp_group) > 1:
            cp_rank = dist.get_rank(cp_group)
            k_full = torch.cat(dist_fn.all_gather(k.contiguous(), group=cp_group), dim=0)
            v_full = torch.cat(dist_fn.all_gather(v.contiguous(), group=cp_group), dim=0)
            return _sdpa_causal(q, k_full, v_full, scale, decode_window_size, softcap, q_offset=cp_rank * q.shape[0])

    if kv_cache is not None:
        k_layer, v_layer = _write_kv_cache(kv_cache, layer_idx, k, v, slot_mapping)
        if is_decode:
            # Single-token decode attends directly over paged KV blocks without gathering.
            return triton_paged_attention(
                q, k_layer, v_layer, block_tables, context_lens, scale,
                window_size=decode_window_size, softcap=softcap,
            )
        if block_tables is not None and context_lens is not None:
            k_attn, v_attn, cu_k, max_k = _gather_paged_kv(k_layer, v_layer, block_tables, context_lens)
        else:
            k_attn, v_attn, cu_k, max_k = k, v, cu_seqlens, max_seqlen
    else:
        k_attn, v_attn, cu_k, max_k = k, v, cu_seqlens, max_seqlen

    if flash_attn_varlen_func is None or not q.is_cuda or torch.version.hip is not None:
        out = torch.zeros_like(q)
        cu_q_list, cu_k_list = cu_seqlens.tolist(), cu_k.tolist()
        for i in range(len(cu_q_list) - 1):
            qs, qe, ks, ke = cu_q_list[i], cu_q_list[i + 1], cu_k_list[i], cu_k_list[i + 1]
            if qe > qs and ke > ks:
                out[qs:qe] = _sdpa_causal(
                    q[qs:qe], k_attn[ks:ke], v_attn[ks:ke],
                    scale, decode_window_size, softcap, q_offset=(ke - ks) - (qe - qs),
                )
        return out

    fa_dtype = q.dtype if q.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    out = flash_attn_varlen_func(
        q.to(fa_dtype), k_attn.to(fa_dtype), v_attn.to(fa_dtype),
        cu_seqlens, cu_k, max_seqlen, max_k,
        softmax_scale=scale, causal=True, window_size=fa_window_size, softcap=softcap,
    )
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.q_dim, self.kv_dim = self.n_heads * self.head_dim, self.n_kv_heads * self.head_dim
        self.scale = self.head_dim**-0.5
        self.norm_eps, self.softcap = cfg.norm_eps, float(cfg.attn_logit_softcap)
        self.fa_window_size, self.decode_window_size = _window_sizes(layer_idx, cfg)

        self.qkv_proj = nn.Linear(cfg.dim, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, cfg.dim, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim))

        self.gate_dim = min(12, cfg.dim)
        self.attn_gate = nn.Linear(self.gate_dim, self.n_heads, bias=False) if cfg.use_attn_gate else None
        self.ve_gate = nn.Linear(self.gate_dim, self.n_kv_heads, bias=False) if cfg.use_value_embeds else None
        self.xsa_alpha = nn.Parameter(torch.zeros(self.n_heads)) if cfg.use_xsa else None
        self.cp_group: Any = None

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None, max_seqlen: int | None = None,
        kv_cache: Any = None, slot_mapping: torch.Tensor | None = None,
        block_tables: torch.Tensor | None = None, context_lens: torch.Tensor | None = None,
        is_decode: bool = False, ve: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T = x.shape[0]
        q, k, v = self.qkv_proj(x).split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)
        q, k, v = q.view(T, self.n_heads, self.head_dim), k.view(T, self.n_kv_heads, self.head_dim), v.view(T, self.n_kv_heads, self.head_dim)
        if ve is not None and self.ve_gate is not None:
            v = v + (2.0 * torch.sigmoid(self.ve_gate(x[:, : self.gate_dim])).unsqueeze(-1)) * ve.view(T, self.n_kv_heads, self.head_dim)
        q, k = triton_qk_norm_rope(q, k, self.q_norm, self.k_norm, cos, sin, position_ids, self.norm_eps)
        out = _horizontal_attn(
            q, k, v, self.layer_idx, self.scale, self.fa_window_size, self.decode_window_size, self.softcap,
            cu_seqlens, max_seqlen, kv_cache, slot_mapping, block_tables, context_lens, is_decode, cp_group=self.cp_group,
        )
        gate_logits = self.attn_gate(x[:, : self.gate_dim]) if self.attn_gate is not None else None
        # Learnable XSA subtracts self-value projection along v before optional sparse head gating.
        return self.o_proj(triton_xsa_attn_gate(out, v, self.xsa_alpha, gate_logits).reshape(T, -1))


class LoomEmbedWrite(nn.Module):
    """Initializes per-token matrix memory M_0 [T, d_k, head_dim] from x_0."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads, self.head_dim, self.d_k, self.eps = cfg.n_heads, cfg.dim // cfg.n_heads, cfg.loom_d_k, cfg.norm_eps
        self.w_e = nn.Linear(cfg.dim, self.n_heads * self.head_dim, bias=False)
        self.w_w1 = nn.Linear(cfg.dim, cfg.loom_d_r, bias=False)
        self.w_w2 = nn.Linear(cfg.loom_d_r, self.n_heads * self.d_k, bias=True)
        self.w_wg = nn.Linear(cfg.dim, self.n_heads, bias=True)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        T = x0.shape[0]
        content = _rms_norm_unit(self.w_e(x0).view(T, self.n_heads, self.head_dim), self.eps)
        wk = _rms_norm_unit(self.w_w2(F.gelu(self.w_w1(x0), approximate="tanh")).view(T, self.n_heads, self.d_k), self.eps)
        return triton_loom_write(None, wk.transpose(1, 2), (torch.sigmoid(self.w_wg(x0)).unsqueeze(-1) * content).to(wk.dtype))


class LoomAttention(nn.Module):
    """Dual-stream Loom Attention with MShift/MRead/MWrite and learnable XSA."""

    def __init__(self, cfg: ModelConfig, layer_idx: int, write_M: bool) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = self.n_kv_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.d_k, self.d_r = cfg.loom_d_k, cfg.loom_d_r
        self.rope_dim = min(cfg.loom_rope_dim, self.head_dim)
        self.qk_content = self.head_dim - self.rope_dim
        self.scale = self.head_dim**-0.5
        self.norm_eps, self.softcap, self.write_M = cfg.norm_eps, float(cfg.attn_logit_softcap), write_M
        self.fa_window_size, self.decode_window_size = _window_sizes(layer_idx, cfg)

        self.w_sg = nn.Linear(cfg.dim, self.d_k, bias=True)
        self.qk_rope_proj = nn.Linear(cfg.dim, 2 * self.n_heads * self.rope_dim, bias=False)
        self.w_r1 = nn.Linear(cfg.dim, self.d_r, bias=False)
        self.w_r2_qkvo = nn.Linear(self.d_r, 4 * self.n_heads * self.d_k, bias=True)
        self.w_rg_qkvo = nn.Linear(cfg.dim, 4 * self.n_heads, bias=True)
        self.w_rg_bar_qkvo = nn.Linear(cfg.dim, 4 * self.n_heads, bias=True)
        self.q_bar = nn.Parameter(torch.zeros(4, self.n_heads, self.d_k))
        self.c_qk, self.c_vo = nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))

        self.q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim))
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.dim, bias=False)

        self.gate_dim = min(12, cfg.dim)
        self.attn_gate = nn.Linear(self.gate_dim, self.n_heads, bias=False) if cfg.use_attn_gate else None
        self.ve_gate = nn.Linear(self.gate_dim, self.n_heads, bias=False) if cfg.use_value_embeds else None
        self.xsa_alpha = nn.Parameter(torch.zeros(self.n_heads)) if cfg.use_xsa else None
        self.cp_group: Any = None

        if write_M:
            self.w_w1 = nn.Linear(cfg.dim, self.d_r, bias=False)
            self.w_w2 = nn.Linear(self.d_r, self.n_heads * self.d_k, bias=True)
            self.w_wg = nn.Linear(cfg.dim, self.n_heads, bias=True)

    def forward(
        self, x: torch.Tensor, M: torch.Tensor, M_prev: torch.Tensor | None, shift_valid: torch.Tensor,
        rope_cos: torch.Tensor, rope_sin: torch.Tensor, position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None, max_seqlen: int | None = None,
        kv_cache: Any = None, slot_mapping: torch.Tensor | None = None,
        block_tables: torch.Tensor | None = None, context_lens: torch.Tensor | None = None,
        is_decode: bool = False, ve: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        T, H, DK, DH = x.shape[0], self.n_heads, self.d_k, self.head_dim
        # Vertical memory read: MShift+MNorm blends M[t] with M[t-1], then MRead projects Q/K/V/O_m in one BMM.
        M_tilde = triton_loom_shift_norm(M, M_prev, self.w_sg(x), shift_valid, self.norm_eps)
        q_eff = _loom_build_q_eff(
            self.w_r2_qkvo(F.gelu(self.w_r1(x), approximate="tanh")),
            self.w_rg_qkvo(x), self.w_rg_bar_qkvo(x), self.q_bar, self.c_qk, self.c_vo, H, DK,
        )
        q_tilde, k_tilde, v, o_m = triton_loom_read(q_eff, M_tilde).view(T, 4, H, DH).unbind(dim=1)
        if ve is not None and self.ve_gate is not None:
            v = v + (2.0 * torch.sigmoid(self.ve_gate(x[:, : self.gate_dim])).unsqueeze(-1)) * ve.view(T, H, DH)

        qr_raw, kr_raw = self.qk_rope_proj(x).chunk(2, dim=-1)
        q, k = _loom_rope_cat(
            q_tilde, k_tilde, qr_raw.view(T, H, self.rope_dim), kr_raw.view(T, H, self.rope_dim),
            rope_cos, rope_sin, position_ids, self.qk_content,
        )
        q, k = triton_rmsnorm(q, self.q_norm, self.norm_eps), triton_rmsnorm(k, self.k_norm, self.norm_eps)

        # Horizontal attention + vertical O_m residual, followed by XSA self-value subtraction and head gating.
        out = _horizontal_attn(
            q, k, v, self.layer_idx, self.scale, self.fa_window_size, self.decode_window_size, self.softcap,
            cu_seqlens, max_seqlen, kv_cache, slot_mapping, block_tables, context_lens, is_decode, cp_group=self.cp_group,
        ) + o_m
        gate_logits = self.attn_gate(x[:, : self.gate_dim]) if self.attn_gate is not None else None
        dx = self.o_proj(triton_xsa_attn_gate(out, v, self.xsa_alpha, gate_logits).reshape(T, -1))
        if not self.write_M:
            return dx, None
        write_args = _loom_write_prep(
            self.w_w2(F.gelu(self.w_w1(x), approximate="tanh")), self.w_wg(x), out, H, DK, True, self.norm_eps
        )
        return dx, write_args


class SwiGLU(nn.Module):
    def __init__(self, dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(triton_swiglu_fused(self.gate_up_proj(x)))


class MoELayer(nn.Module):
    """Routed + shared expert MoE with aux-loss-free load-balancing bias, Switch aux/z-loss, and EP."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.dim = cfg.dim
        self.num_experts = cfg.num_experts
        self.top_k = min(cfg.num_experts_per_tok, cfg.num_experts)
        self.aux_loss_coef = float(cfg.moe_aux_loss_coef)
        self.z_loss_coef = float(cfg.moe_z_loss_coef)
        self.use_aux_free = bool(cfg.moe_use_aux_free_balancing)
        self.bias_update_rate = float(cfg.moe_bias_update_rate)

        self.router = nn.Linear(cfg.dim, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(cfg.dim, cfg.moe_ffn_dim) for _ in range(cfg.num_experts)])
        self.shared_expert = SwiGLU(cfg.dim, cfg.moe_ffn_dim * cfg.num_shared_experts) if cfg.num_shared_experts > 0 else None
        self.register_buffer("expert_bias", torch.zeros(cfg.num_experts, dtype=torch.float32))

        self.ep_group: Any = None
        self.ep_rank: int = 0
        self.ep_size: int = 1
        self.expert_start: int = 0
        self.expert_end: int = cfg.num_experts
        self.last_aux_loss: torch.Tensor | None = None

    def _run_local_experts(self, x_sorted: torch.Tensor, counts: list[int]) -> torch.Tensor:
        if x_sorted.shape[0] == 0:
            return x_sorted
        out = torch.empty_like(x_sorted)
        offset = 0
        for idx, count in enumerate(counts):
            if count > 0:
                out[offset : offset + count] = self.experts[idx](x_sorted[offset : offset + count])
                offset += count
        return out

    def _ep_dispatch(
        self, x_sorted: torch.Tensor, flat_experts: torch.Tensor, order: torch.Tensor, counts: list[int]
    ) -> torch.Tensor:
        # All-to-all token exchange across Expert Parallel ranks: send counts/ids/tokens, compute local experts, return.
        import torch.distributed as dist
        import torch.distributed.nn.functional as dist_fn

        local_e = self.num_experts // self.ep_size
        send_n = [sum(counts[r * local_e : (r + 1) * local_e]) for r in range(self.ep_size)]
        send_t = torch.tensor(send_n, device=x_sorted.device, dtype=torch.int64)
        recv_t = torch.empty_like(send_t)
        dist.all_to_all_single(recv_t, send_t, group=self.ep_group)
        recv_n = recv_t.tolist()

        eids_send = (flat_experts[order] % local_e).contiguous()
        eids_recv = torch.empty(sum(recv_n), device=x_sorted.device, dtype=eids_send.dtype)
        dist.all_to_all_single(eids_recv, eids_send, recv_n, send_n, group=self.ep_group)
        x_recv = dist_fn.all_to_all_single(
            torch.empty((sum(recv_n), x_sorted.shape[1]), device=x_sorted.device, dtype=x_sorted.dtype),
            x_sorted.contiguous(), recv_n, send_n, group=self.ep_group,
        )
        if x_recv.shape[0] > 0:
            r_order = torch.argsort(eids_recv, stable=True)
            r_inv = torch.empty_like(r_order)
            r_inv[r_order] = torch.arange(r_order.numel(), device=x_sorted.device)
            y_local = self._run_local_experts(x_recv[r_order], torch.bincount(eids_recv, minlength=local_e).tolist())[r_inv]
        else:
            y_local = x_recv
        return dist_fn.all_to_all_single(torch.empty_like(x_sorted), y_local.contiguous(), send_n, recv_n, group=self.ep_group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[0]
        if T == 0:
            self.last_aux_loss = x.new_zeros((), dtype=torch.float32)
            return x

        router_logits = self.router(x).float()
        probs = F.softmax(router_logits, dim=-1)
        # Aux-loss-free routing: pick top-k using biased scores, but weight outputs with unbiased softmax probs.
        sel_scores = probs + self.expert_bias.unsqueeze(0) if self.use_aux_free else probs
        topk_idx = torch.topk(sel_scores, k=self.top_k, dim=-1).indices
        topk_w = probs.gather(-1, topk_idx)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-9)).to(x.dtype)

        flat_experts = topk_idx.reshape(-1)
        counts_t = torch.bincount(flat_experts, minlength=self.num_experts)
        actual_load = counts_t.float() / max(1, T * self.top_k)

        if self.training:
            lb_loss = self.num_experts * (actual_load * probs.mean(dim=0)).sum()
            z_loss = torch.logsumexp(router_logits, dim=-1).square().mean()
            self.last_aux_loss = self.aux_loss_coef * lb_loss + self.z_loss_coef * z_loss
            if self.use_aux_free and self.bias_update_rate > 0.0:
                # Nudge non-grad expert bias toward uniform load without perturbing LM gradients.
                with torch.no_grad():
                    load = actual_load.detach()
                    if self.ep_group is not None and self.ep_size > 1:
                        import torch.distributed as dist

                        dist.all_reduce(load, op=dist.ReduceOp.AVG, group=self.ep_group)
                    self.expert_bias.add_(self.bias_update_rate * torch.sign((1.0 / self.num_experts) - load))
        else:
            self.last_aux_loss = None

        order = torch.argsort(flat_experts, stable=True)
        inv_perm = torch.empty_like(order)
        inv_perm[order] = torch.arange(order.numel(), device=x.device, dtype=order.dtype)
        inv_perm = inv_perm.view(T, self.top_k)
        x_sorted, counts = x[order // self.top_k], counts_t.tolist()

        y_sorted = (
            self._ep_dispatch(x_sorted, flat_experts, order, counts)
            if (self.ep_group is not None and self.ep_size > 1)
            else self._run_local_experts(x_sorted, counts)
        )
        out = triton_moe_combine(y_sorted, inv_perm, topk_w)
        return out + self.shared_expert(x) if self.shared_expert is not None else out


class TransformerBlock(nn.Module):
    def __init__(
        self, cfg: ModelConfig, layer_idx: int,
        use_loom: bool = False, write_M: bool = False, use_moe: bool = False,
    ) -> None:
        super().__init__()
        self.use_loom, self.write_M = use_loom, write_M
        self.n_heads, self.head_dim, self.d_k, self.norm_eps = cfg.n_heads, cfg.dim // cfg.n_heads, cfg.loom_d_k, cfg.norm_eps

        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn: Attention | LoomAttention = LoomAttention(cfg, layer_idx, write_M=write_M) if use_loom else Attention(cfg, layer_idx)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn: SwiGLU | MoELayer = MoELayer(cfg) if use_moe else SwiGLU(cfg.dim, cfg.ffn_dim)

        if use_loom and write_M:
            self.ffn_m = SwiGLU(cfg.dim, cfg.loom_ffn_m_dim)
            self.ffn_w_w1 = nn.Linear(cfg.dim, cfg.loom_d_r, bias=False)
            self.ffn_w_w2 = nn.Linear(cfg.loom_d_r, self.n_heads * self.d_k, bias=True)
            self.ffn_w_wg = nn.Linear(cfg.dim, self.n_heads, bias=True)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None, max_seqlen: int | None = None,
        kv_cache: Any = None, slot_mapping: torch.Tensor | None = None,
        block_tables: torch.Tensor | None = None, context_lens: torch.Tensor | None = None,
        is_decode: bool = False, ve: torch.Tensor | None = None,
        M: torch.Tensor | None = None, M_prev: torch.Tensor | None = None,
        shift_valid: torch.Tensor | None = None,
        loom_cos: torch.Tensor | None = None, loom_sin: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | torch.Tensor:
        kw = dict(
            cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, kv_cache=kv_cache,
            slot_mapping=slot_mapping, block_tables=block_tables, context_lens=context_lens,
            is_decode=is_decode, ve=ve,
        )
        if not self.use_loom:
            x = x + self.attn(self.attn_norm(x), cos, sin, position_ids, **kw)
            return x + self.ffn(self.ffn_norm(x))

        dx, attn_write = self.attn(self.attn_norm(x), M, M_prev, shift_valid, loom_cos, loom_sin, position_ids, **kw)
        x = x + dx
        hidden = self.ffn_norm(x)
        if attn_write is not None:
            # Update matrix memory M with both attention output and dedicated FFN-M branch.
            M = triton_loom_write(M, *attn_write)
            mem_c = self.ffn_m(hidden).view(hidden.shape[0], self.n_heads, self.head_dim)
            wk_ffn_t, gc_ffn = _loom_write_prep(
                self.ffn_w_w2(F.gelu(self.ffn_w_w1(hidden), approximate="tanh")),
                self.ffn_w_wg(hidden), mem_c, self.n_heads, self.d_k, False, self.norm_eps,
            )
            M = triton_loom_write(M, wk_ffn_t, gc_ffn)
        return x + self.ffn(hidden), M


class MTPHead(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.h_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.emb_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.proj = nn.Linear(2 * cfg.dim, cfg.dim, bias=False)
        self.block = TransformerBlock(cfg, layer_idx, use_loom=False, write_M=False)
        self.out_norm = RMSNorm(cfg.dim, cfg.norm_eps)

    def forward(
        self, h_prev: torch.Tensor, next_tok_emb: torch.Tensor,
        cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor, max_seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.proj(torch.cat([self.h_norm(h_prev), self.emb_norm(next_tok_emb)], dim=-1))
        h = self.block(x, cos, sin, position_ids, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen)
        return h, self.out_norm(h)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.dim // cfg.n_heads
        self.kv_heads = cfg.n_heads if cfg.use_loom else cfg.n_kv_heads
        self.kv_dim = self.kv_heads * self.head_dim

        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.bigram_embed = nn.Embedding(cfg.bigram_vocab_size, cfg.dim) if cfg.bigram_vocab_size > 0 else None
        self.loom_embed_write = LoomEmbedWrite(cfg) if cfg.use_loom else None

        self.smear_gate_dim = min(12, cfg.dim)
        self.smear_gate = nn.Linear(self.smear_gate_dim, 1, bias=False) if cfg.use_smear_gate else None
        self.smear_lambda = nn.Parameter(torch.zeros(1)) if cfg.use_smear_gate else None

        self.num_ve_tables = min(3, max(1, cfg.n_layers // 2)) if cfg.use_value_embeds else 0
        self.value_embeds = (
            nn.ModuleList([nn.Embedding(cfg.vocab_size, self.kv_dim) for _ in range(self.num_ve_tables)])
            if self.num_ve_tables > 0 else None
        )
        self._ve_layer_map: dict[int, int] = {}
        for j in range(self.num_ve_tables):
            self._ve_layer_map[j] = self._ve_layer_map[cfg.n_layers - 1 - j] = j

        self.resid_lambdas = nn.Parameter(torch.ones(cfg.n_layers)) if cfg.use_x0_skip else None
        self.x0_lambdas = nn.Parameter(torch.full((cfg.n_layers,), 0.1)) if cfg.use_x0_skip else None
        self.num_unet_skips = (cfg.n_layers // 2 if cfg.n_layers >= 4 else 0) if cfg.use_x0_skip else 0
        self.skip_weights = nn.Parameter(torch.zeros(self.num_unet_skips)) if self.num_unet_skips > 0 else None

        self.layers = nn.ModuleList([
            TransformerBlock(
                cfg, i,
                use_loom=cfg.use_loom,
                write_M=(cfg.use_loom and i < cfg.n_layers - 1),
                use_moe=(cfg.use_moe and (i % max(1, cfg.moe_layer_freq) == 0)),
            )
            for i in range(cfg.n_layers)
        ])
        self.final_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.mtp_heads = nn.ModuleList([MTPHead(cfg, cfg.n_layers + k) for k in range(cfg.mtp_steps)])

        cos, sin = _precompute_rope(cfg.max_seq_len, self.head_dim, cfg.rope_theta)
        lcos, lsin = _precompute_rope(cfg.max_seq_len, min(cfg.loom_rope_dim, self.head_dim), cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("loom_rope_cos", lcos, persistent=False)
        self.register_buffer("loom_rope_sin", lsin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        hidden_std = 0.02 / math.sqrt(self.cfg.dim / self.cfg.mup_base_dim)

        def _init_swiglu(m: SwiGLU) -> None:
            nn.init.normal_(m.gate_up_proj.weight, 0.0, hidden_std)
            nn.init.zeros_(m.down_proj.weight)

        def _init_writer(w1: nn.Linear, w2: nn.Linear, wg: nn.Linear) -> None:
            nn.init.normal_(w1.weight, 0.0, hidden_std)
            nn.init.normal_(w2.weight, 0.0, hidden_std)
            nn.init.zeros_(w2.bias)
            nn.init.zeros_(wg.weight)
            nn.init.constant_(wg.bias, _logit(0.1))

        # Zero-init residual projections, output head, and gates so blocks start as identity maps (uP-style).
        nn.init.normal_(self.tok_embed.weight, 0.0, 0.02)
        if self.bigram_embed is not None:
            nn.init.zeros_(self.bigram_embed.weight)
        if self.smear_gate is not None:
            nn.init.zeros_(self.smear_gate.weight)
        if self.value_embeds is not None:
            for ve in self.value_embeds:
                nn.init.normal_(ve.weight, 0.0, 0.01)
        if self.loom_embed_write is not None:
            nn.init.normal_(self.loom_embed_write.w_e.weight, 0.0, hidden_std)
            _init_writer(self.loom_embed_write.w_w1, self.loom_embed_write.w_w2, self.loom_embed_write.w_wg)
        nn.init.zeros_(self.lm_head.weight)

        def _init_block(block: TransformerBlock) -> None:
            if isinstance(block.attn, LoomAttention):
                a = block.attn
                nn.init.zeros_(a.w_sg.weight)
                nn.init.constant_(a.w_sg.bias, _logit(0.5))
                nn.init.normal_(a.qk_rope_proj.weight, 0.0, hidden_std)
                nn.init.normal_(a.w_r1.weight, 0.0, hidden_std)
                nn.init.normal_(a.w_r2_qkvo.weight, 0.0, hidden_std)
                nn.init.zeros_(a.w_r2_qkvo.bias)
                nn.init.zeros_(a.w_rg_qkvo.weight)
                nn.init.constant_(a.w_rg_qkvo.bias, _logit(0.05))
                nn.init.zeros_(a.w_rg_bar_qkvo.weight)
                nn.init.constant_(a.w_rg_bar_qkvo.bias, math.log(0.99 / (1.1 - 0.99)))
                nn.init.zeros_(a.q_bar)
                nn.init.normal_(a.q_bar[2], 0.0, a.d_k**-0.5)
                if a.write_M:
                    _init_writer(a.w_w1, a.w_w2, a.w_wg)
                if block.write_M:
                    _init_swiglu(block.ffn_m)
                    _init_writer(block.ffn_w_w1, block.ffn_w_w2, block.ffn_w_wg)
            else:
                nn.init.normal_(block.attn.qkv_proj.weight, 0.0, hidden_std)

            nn.init.zeros_(block.attn.o_proj.weight)
            if isinstance(block.ffn, MoELayer):
                nn.init.normal_(block.ffn.router.weight, 0.0, hidden_std)
                for exp in block.ffn.experts:
                    _init_swiglu(exp)
                if block.ffn.shared_expert is not None:
                    _init_swiglu(block.ffn.shared_expert)
            else:
                _init_swiglu(block.ffn)
            if block.attn.attn_gate is not None:
                nn.init.zeros_(block.attn.attn_gate.weight)
            if block.attn.ve_gate is not None:
                nn.init.zeros_(block.attn.ve_gate.weight)

        for layer in self.layers:
            _init_block(layer)
        for head in self.mtp_heads:
            nn.init.zeros_(head.proj.weight)
            _init_block(head.block)

    def _resolve_prev_tokens(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor,
        prev_token_ids: torch.Tensor | None, bos_id: int,
    ) -> torch.Tensor:
        if prev_token_ids is not None:
            return prev_token_ids
        prev = torch.empty_like(input_ids)
        if input_ids.numel() > 0:
            prev[0] = bos_id
            if input_ids.numel() > 1:
                prev[1:] = input_ids[:-1]
            prev = torch.where(position_ids == 0, bos_id, prev)
        return prev

    def _embed_tokens(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor,
        prev_token_ids: torch.Tensor | None = None, bos_id: int = 0,
    ) -> torch.Tensor:
        x = self.tok_embed(input_ids)
        prev = (
            self._resolve_prev_tokens(input_ids, position_ids, prev_token_ids, bos_id)
            if (self.smear_gate is not None or self.bigram_embed is not None) else None
        )
        if self.smear_gate is not None and prev is not None:
            # Mix previous-token embedding into current token, zeroed at document boundaries (position_ids == 0).
            gate = self.smear_lambda * torch.sigmoid(self.smear_gate(x[:, : self.smear_gate_dim]))
            x = x + (gate * (position_ids > 0).unsqueeze(-1).to(x.dtype)) * self.tok_embed(prev)
        if self.bigram_embed is not None and prev is not None:
            # Hash (prev_tok, cur_tok) into a fixed bigram embedding table for fast local n-gram recall.
            bigram_idx = (((prev.to(torch.int64) * 1000003) ^ input_ids.to(torch.int64)) & 0x7FFFFFFF) % self.cfg.bigram_vocab_size
            x = x + self.bigram_embed(bigram_idx)
        return x

    def _apply_final_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        cap = self.cfg.final_logit_softcap
        return cap * torch.tanh(logits / cap) if cap > 0.0 else logits

    def _build_loom_m_prev(
        self, M: torch.Tensor, layer_idx: int, kv_cache: Any,
        slot_mapping: torch.Tensor | None, is_decode: bool, has_prior_cache: bool,
    ) -> torch.Tensor | None:
        if kv_cache is None or not hasattr(kv_cache, "write_loom_m") or slot_mapping is None:
            return None
        if is_decode:
            m_prev = kv_cache.get_prev_loom_m(layer_idx, slot_mapping)
            kv_cache.write_loom_m(layer_idx, M, slot_mapping)
            return m_prev
        if has_prior_cache:
            first_prev = kv_cache.get_prev_loom_m(layer_idx, slot_mapping[:1])
            m_prev = torch.cat([first_prev, M[:-1]], dim=0) if M.shape[0] > 1 else first_prev
            kv_cache.write_loom_m(layer_idx, M, slot_mapping)
            return m_prev
        kv_cache.write_loom_m(layer_idx, M, slot_mapping)
        return None

    def _prepare_inputs(
        self, input_ids: torch.Tensor, position_ids: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None, max_seqlen: int | None,
        prev_token_ids: torch.Tensor | None, labels: torch.Tensor | None, is_decode: bool,
    ):
        was_2d = input_ids.ndim == 2
        B, S = input_ids.shape if was_2d else (0, 0)
        if was_2d:
            input_ids = input_ids.reshape(-1)
            position_ids = (
                torch.arange(S, device=input_ids.device, dtype=torch.int64).unsqueeze(0).expand(B, S).reshape(-1)
                if position_ids is None else position_ids.reshape(-1)
            )
            prev_token_ids = prev_token_ids.reshape(-1) if prev_token_ids is not None else None
            labels = labels.reshape(-1) if labels is not None else None
            if cu_seqlens is None:
                cu_seqlens = torch.arange(0, (B + 1) * S, S, device=input_ids.device, dtype=torch.int32)
                max_seqlen = S
        else:
            T = input_ids.shape[0]
            if position_ids is None:
                position_ids = torch.arange(T, device=input_ids.device, dtype=torch.int64)
            if not is_decode:
                if cu_seqlens is None:
                    cu_seqlens, max_seqlen = torch.tensor([0, T], device=input_ids.device, dtype=torch.int32), T
                else:
                    cu_seqlens = cu_seqlens.to(torch.int32)
                    if max_seqlen is None:
                        max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item()) if cu_seqlens.numel() > 1 else 0
        return was_2d, B, S, input_ids, position_ids, cu_seqlens, max_seqlen, prev_token_ids, labels

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
        prev_token_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_hidden: bool = False,
        kv_cache: Any = None,
        slot_mapping: torch.Tensor | None = None,
        block_tables: torch.Tensor | None = None,
        context_lens: torch.Tensor | None = None,
        is_decode: bool = False,
        bos_id: int = 0,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]:
        was_2d, B, S, input_ids, position_ids, cu_seqlens, max_seqlen, prev_token_ids, labels = self._prepare_inputs(
            input_ids, position_ids, cu_seqlens, max_seqlen, prev_token_ids, labels, is_decode
        )

        h = x0 = self._embed_tokens(input_ids, position_ids, prev_token_ids=prev_token_ids, bos_id=bos_id)
        M = self.loom_embed_write(x0) if self.loom_embed_write is not None else None
        shift_valid = (position_ids > 0) if M is not None else None
        has_prior_cache = kv_cache is not None and block_tables is not None and context_lens is not None
        ve_tables = [ve_emb(input_ids) for ve_emb in self.value_embeds] if self.value_embeds is not None else None

        skips: list[torch.Tensor] = []
        unet_start = len(self.layers) - self.num_unet_skips
        base_kw = dict(
            cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, kv_cache=kv_cache,
            slot_mapping=slot_mapping, block_tables=block_tables, context_lens=context_lens, is_decode=is_decode,
        )

        for i, layer in enumerate(self.layers):
            # Per-layer residual scaling with x0 skip connection and symmetric encoder->decoder U-Net skip.
            if self.resid_lambdas is not None and self.x0_lambdas is not None:
                h = self.resid_lambdas[i].to(h.dtype) * h + self.x0_lambdas[i].to(h.dtype) * x0
            if self.skip_weights is not None and i >= unet_start:
                h = h + self.skip_weights[i - unet_start].to(h.dtype) * skips.pop()

            ve = ve_tables[self._ve_layer_map[i]] if (ve_tables is not None and i in self._ve_layer_map) else None
            if M is not None:
                M_prev = self._build_loom_m_prev(M, i, kv_cache, slot_mapping, is_decode, has_prior_cache)
                h, M = layer(
                    h, self.rope_cos, self.rope_sin, position_ids, ve=ve,
                    M=M, M_prev=M_prev, shift_valid=shift_valid,
                    loom_cos=self.loom_rope_cos, loom_sin=self.loom_rope_sin, **base_kw,
                )
            else:
                h = layer(h, self.rope_cos, self.rope_sin, position_ids, ve=ve, **base_kw)
            if self.skip_weights is not None and i < self.num_unet_skips:
                skips.append(h)

        raw_logits = self.lm_head(self.final_norm(h))
        if labels is None:
            logits = self._apply_final_softcap(raw_logits)
            if was_2d:
                logits, h = logits.view(B, S, -1), h.view(B, S, -1)
            return (logits, h) if return_hidden else logits

        lm_loss = triton_softcap_cross_entropy(raw_logits, labels, softcap=self.cfg.final_logit_softcap)
        mtp_loss = torch.zeros_like(lm_loss)

        if self.mtp_heads and self.cfg.mtp_loss_weight > 0.0:
            T, h_mtp, mtp_losses = input_ids.shape[0], h, []
            for k, head in enumerate(self.mtp_heads, start=1):
                if k >= T:
                    break
                # Position t pairs h[t] with token[t+k] to predict labels[t+k] within the same document.
                valid = position_ids[k:] == (position_ids[:-k] + k)
                next_ids = torch.full_like(input_ids, bos_id)
                next_ids[:-k] = torch.where(valid, input_ids[k:], bos_id)
                mtp_labels = torch.full_like(labels, -100)
                mtp_labels[:-k] = torch.where(valid, labels[k:], -100)
                h_mtp, h_mtp_norm = head(h_mtp, self.tok_embed(next_ids), self.rope_cos, self.rope_sin, position_ids, cu_seqlens, max_seqlen)
                mtp_losses.append(triton_softcap_cross_entropy(self.lm_head(h_mtp_norm), mtp_labels, softcap=self.cfg.final_logit_softcap))
            if mtp_losses:
                mtp_loss = torch.stack(mtp_losses).mean()

        aux_losses = [l.ffn.last_aux_loss for l in self.layers if isinstance(l.ffn, MoELayer) and l.ffn.last_aux_loss is not None]
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else torch.zeros_like(lm_loss)
        out: dict[str, torch.Tensor] = {
            "loss": lm_loss + self.cfg.mtp_loss_weight * mtp_loss + aux_loss,
            "lm_loss": lm_loss, "mtp_loss": mtp_loss, "aux_loss": aux_loss,
        }
        if return_hidden:
            out["hidden_states"] = h.view(B, S, -1) if was_2d else h
        return out

    @torch.no_grad()
    def forward_mtp_draft(
        self, hidden_states: torch.Tensor, token_ids: torch.Tensor, position_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, device = hidden_states.shape[0], hidden_states.device
        if not self.mtp_heads or B == 0:
            return (
                torch.empty((B, 0), device=device, dtype=torch.int64),
                torch.empty((B, 0, self.cfg.vocab_size), device=device, dtype=hidden_states.dtype),
            )
        cu_seqlens = torch.arange(0, B + 1, device=device, dtype=torch.int32)
        cur_h, cur_tok = hidden_states, token_ids
        draft_tokens, draft_logits = [], []
        for head in self.mtp_heads:
            cur_h, h_norm = head(cur_h, self.tok_embed(cur_tok), self.rope_cos, self.rope_sin, position_ids, cu_seqlens, max_seqlen=1)
            logits = self._apply_final_softcap(self.lm_head(h_norm))
            cur_tok = logits.argmax(dim=-1)
            draft_tokens.append(cur_tok)
            draft_logits.append(logits)
        return torch.stack(draft_tokens, dim=1), torch.stack(draft_logits, dim=1)
