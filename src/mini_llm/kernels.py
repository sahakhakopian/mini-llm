from __future__ import annotations

import torch
import torch.nn.functional as F

def _use_triton(x: torch.Tensor) -> bool:
    return False

@torch.compiler.disable
def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if _use_triton(x):
        return _TritonRMSNorm.apply(x, weight, eps)
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * weight.float()).to(x.dtype)



@torch.compiler.disable
def triton_qk_norm_rope(
    q: torch.Tensor, k: torch.Tensor, q_weight: torch.Tensor, k_weight: torch.Tensor,
    cos: torch.Tensor, sin: torch.Tensor, pos_ids: torch.Tensor, eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _use_triton(q):
        return _TritonQKNormRoPE.apply(q, k, q_weight, k_weight, cos, sin, pos_ids, eps)
    c, s = cos[pos_ids].unsqueeze(1).float(), sin[pos_ids].unsqueeze(1).float()
    def _apply(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xn = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * w.float()
        x1, x2 = xn.chunk(2, dim=-1)
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)
    return _apply(q, q_weight), _apply(k, k_weight)



@torch.compiler.disable
def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if _use_triton(gate):
        return _TritonSwiGLU.apply(gate, up)
    return (F.silu(gate.float()) * up.float()).to(gate.dtype)


@torch.compiler.disable
def triton_swiglu_fused(gate_up: torch.Tensor) -> torch.Tensor:
    if _use_triton(gate_up):
        return _TritonSwiGLUFused.apply(gate_up)
    g, u = gate_up.chunk(2, dim=-1)
    return (F.silu(g.float()) * u.float()).to(gate_up.dtype)


@torch.compiler.disable
def triton_softcap_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor, softcap: float = 0.0, ignore_index: int = -100,
) -> torch.Tensor:
    if _use_triton(logits):
        return _TritonSoftcapCrossEntropy.apply(logits, targets, softcap, ignore_index)
    x = logits.reshape(-1, logits.shape[-1]).float()
    if softcap > 0.0:
        x = softcap * torch.tanh(x / softcap)
    t = targets.reshape(-1)
    return F.cross_entropy(x, t, ignore_index=ignore_index) if (t != ignore_index).any() else x.sum() * 0.0



@torch.compiler.disable
def triton_xsa_attn_gate(
    y: torch.Tensor, v: torch.Tensor,
    xsa_alpha: torch.Tensor | None = None, attn_gate: torch.Tensor | None = None,
) -> torch.Tensor:
    if xsa_alpha is None and attn_gate is None:
        return y
    if _use_triton(y):
        return _TritonXSAAttnGate.apply(y, v, xsa_alpha, attn_gate)
    out = y.float()
    if xsa_alpha is not None:
        # Subtract learnable fraction tanh(alpha) of the projection of y onto the token's own value vector v.
        vf = v.float().repeat_interleave(y.shape[1] // v.shape[1], dim=1)
        dot = (out * vf).sum(dim=-1, keepdim=True)
        denom = vf.square().sum(dim=-1, keepdim=True).clamp_min(1e-8)
        out = out - (torch.tanh(xsa_alpha.float()).view(1, -1, 1) * (dot / denom)) * vf
    if attn_gate is not None:
        out = out * (2.0 * torch.sigmoid(attn_gate.float())).unsqueeze(-1)
    return out.to(y.dtype)



@torch.compiler.disable
def triton_loom_shift_norm(
    M: torch.Tensor, M_prev: torch.Tensor | None,
    sg_logits: torch.Tensor, valid_mask: torch.Tensor, eps: float = 1e-6,
) -> torch.Tensor:
    if _use_triton(M):
        return _TritonLoomShiftNorm.apply(M, M_prev, sg_logits, valid_mask, eps)
    mf = M.float()
    mp = (torch.cat([mf[:1], mf[:-1]], dim=0) if mf.shape[0] > 0 else mf) if M_prev is None else M_prev.float()
    g = torch.sigmoid(sg_logits.float()).unsqueeze(-1)
    mixed = torch.where(valid_mask.bool().view(-1, 1, 1), (1.0 - g) * mf + g * mp, mf)
    return (mixed * torch.rsqrt(mixed.square().mean(dim=(-2, -1), keepdim=True) + eps)).to(M.dtype)


@torch.compiler.disable
def triton_loom_read(q_eff: torch.Tensor, M_tilde: torch.Tensor) -> torch.Tensor:
    if _use_triton(q_eff):
        return _TritonLoomRead.apply(q_eff, M_tilde)
    return torch.bmm(q_eff.float(), M_tilde.float()).to(M_tilde.dtype)


@torch.compiler.disable
def triton_loom_write(
    M: torch.Tensor | None, write_keys_t: torch.Tensor, gated_content: torch.Tensor,
) -> torch.Tensor:
    if _use_triton(write_keys_t):
        return _TritonLoomWrite.apply(M, write_keys_t, gated_content)
    prod = torch.bmm(write_keys_t.float(), gated_content.float())
    target_dtype = M.dtype if M is not None else write_keys_t.dtype
    return (M.float() + prod).to(target_dtype) if M is not None else prod.to(target_dtype)



@torch.compiler.disable
def triton_moe_combine(
    expert_out: torch.Tensor, inv_perm: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    if _use_triton(expert_out):
        return _TritonMoECombine.apply(expert_out, inv_perm, weights)
    T, K = inv_perm.shape
    gathered = expert_out[inv_perm.reshape(-1)].view(T, K, -1)
    return (gathered.float() * weights.float().unsqueeze(-1)).sum(dim=1).to(expert_out.dtype)
