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


