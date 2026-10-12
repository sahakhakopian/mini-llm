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


