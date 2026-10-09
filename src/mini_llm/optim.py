from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

# 5-step Polar Express polynomial coefficients (Amsel et al. 2025, safety_factor=2e-2).
POLAR_EXPRESS_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)

if triton is not None:

    @triton.jit
    def _adamw_step_kernel(
        p_ptr, g_ptr, m_ptr, v_ptr, n_elements,
        lr, beta1, beta2, eps, wd, bc1_inv, bc2_inv,
        CAUTIOUS_WD: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(p_ptr + offs, mask=mask).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
        m = beta1 * tl.load(m_ptr + offs, mask=mask).to(tl.float32) + (1.0 - beta1) * g
        v = beta2 * tl.load(v_ptr + offs, mask=mask).to(tl.float32) + (1.0 - beta2) * g * g
        u = (m * bc1_inv) / (tl.sqrt(v * bc2_inv) + eps)
        if CAUTIOUS_WD:
            p = p - (lr * wd) * p * tl.where(u * p >= 0.0, 1.0, 0.0) - lr * u
        else:
            p = p * (1.0 - lr * wd) - lr * u
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)
        tl.store(p_ptr + offs, p, mask=mask)

    @triton.jit
    def _muon_momentum_kernel(
        g_ptr, buf_ptr, out_ptr, n_elements, momentum,
        NESTEROV: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(g_ptr + offs, mask=mask).to(tl.float32)
        b = momentum * tl.load(buf_ptr + offs, mask=mask).to(tl.float32) + (1.0 - momentum) * g
        u = momentum * b + (1.0 - momentum) * g if NESTEROV else b
        tl.store(buf_ptr + offs, b, mask=mask)
        tl.store(out_ptr + offs, u, mask=mask)

    @triton.jit
    def _muon_update_kernel(
        p_ptr, u_ptr, n_elements, lr, wd, scale,
        CAUTIOUS_WD: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        p = tl.load(p_ptr + offs, mask=mask).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=mask).to(tl.float32)
        if CAUTIOUS_WD:
            p = p - (lr * wd) * p * tl.where(u * p >= 0.0, 1.0, 0.0) - (lr * scale) * u
        else:
            p = p * (1.0 - lr * wd) - (lr * scale) * u
        tl.store(p_ptr + offs, p, mask=mask)


def _use_triton(t: torch.Tensor) -> bool:
    return triton is not None and t.is_cuda and t.is_contiguous()


def _to_local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def polar_express(G: torch.Tensor, steps: int = 5, eps: float = 1e-6) -> torch.Tensor:
    """Polar Express orthogonalization for 2D [M, N] or batched 3D [B, M, N] tensors."""
    X = G.bfloat16() if G.is_cuda else G.float()
    # Ensure rows <= cols so A = X @ X.mT operates on the smaller Gram dimension.
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    # 1.02 safety margin keeps singular values < 1 for polynomial convergence.
    X = (X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + eps)).contiguous()
    # Odd Newton-Schulz polynomial iteration: X <- a*X + (b*A + c*A^2) @ X.
    for a, b, c in POLAR_EXPRESS_COEFFS[:steps]:
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    return (X.mT if transposed else X).contiguous()


def _apply_normuon_variance_reduction(
    v: torch.Tensor, second_buf: torch.Tensor, beta2: float
) -> torch.Tensor:
    """NorMuon row/column second-moment normalization preserving Frobenius norm."""
    # Reduce along the shorter axis, then rescale to preserve the update's Frobenius norm.
    red_dim = -1 if v.size(-2) >= v.size(-1) else -2
    red_size = v.size(red_dim)
    v_mean = v.float().square().mean(dim=red_dim, keepdim=True)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_size).sqrt()
    second_buf.lerp_(v_mean.to(second_buf.dtype), 1.0 - beta2)
    step_size = second_buf.float().clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * red_size) * step_size.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    return v.mul(scale.to(v.dtype))


def _apply_update(
    p: torch.Tensor, u: torch.Tensor, lr: float, wd: float, scale: float, cautious_wd: bool
) -> None:
    if _use_triton(p):
        n = p.numel()
        _muon_update_kernel[(triton.cdiv(n, 1024),)](
            p, u.contiguous(), n, lr, wd, scale, CAUTIOUS_WD=cautious_wd, BLOCK_SIZE=1024
        )
        return
    pf, uf = p.float(), u.float()
    # Cautious weight decay only decays coordinates where the update aligns with the weight sign.
    if cautious_wd:
        pf.sub_(pf * (uf * pf >= 0).float(), alpha=lr * wd)
    else:
        pf.mul_(1.0 - lr * wd)
    pf.sub_(uf, alpha=lr * scale)
    p.copy_(pf)


def _adamw_step(
    p: torch.Tensor, g: torch.Tensor, m: torch.Tensor, v: torch.Tensor,
    step: int, lr: float, beta1: float, beta2: float, eps: float, wd: float, cautious_wd: bool,
) -> None:
    bc1_inv = 1.0 / (1.0 - beta1**step)
    bc2_inv = 1.0 / (1.0 - beta2**step)
    if _use_triton(p) and g.is_contiguous():
        n = p.numel()
        _adamw_step_kernel[(triton.cdiv(n, 1024),)](
            p, g, m, v, n, lr, beta1, beta2, eps, wd, bc1_inv, bc2_inv,
            CAUTIOUS_WD=cautious_wd, BLOCK_SIZE=1024,
        )
        return
    gf = g.float()
    m.mul_(beta1).add_(gf, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
    u = (m * bc1_inv) / ((v * bc2_inv).sqrt() + eps)
    _apply_update(p, u, lr, wd, scale=1.0, cautious_wd=cautious_wd)


def _normuon_step(
    entries: list[tuple[torch.Tensor, torch.Tensor, dict]],
    lr: float, wd: float, momentum: float, beta2: float, ns_steps: int, nesterov: bool, cautious_wd: bool,
) -> None:
    rows, cols = entries[0][0].shape[-2], entries[0][0].shape[-1]
    # Aspect-ratio scaling preserves RMS update magnitude across non-square matrices.
    scale = max(1.0, rows / cols) ** 0.5
    use_vr = beta2 > 0.0

    # Batch same-shape matrices into one 3D Polar Express pass to cut launch overhead.
    if len(entries) >= 2:
        gs = torch.stack([e[1].float() for e in entries], dim=0)
        bufs = torch.stack([e[2]["momentum_buffer"] for e in entries], dim=0)
        bufs.mul_(momentum).add_(gs, alpha=1.0 - momentum)
        u = bufs.mul(momentum).add(gs, alpha=1.0 - momentum) if nesterov else bufs
        u = polar_express(u, steps=ns_steps)
        if use_vr:
            sbufs = torch.stack([e[2]["second_momentum_buffer"] for e in entries], dim=0)
            u = _apply_normuon_variance_reduction(u, sbufs, beta2)
            for idx, (_, _, st) in enumerate(entries):
                st["second_momentum_buffer"].copy_(sbufs[idx])
        for idx, (pl, _, st) in enumerate(entries):
            st["momentum_buffer"].copy_(bufs[idx])
            _apply_update(pl, u[idx], lr, wd, scale, cautious_wd)
        return

    pl, gl, st = entries[0]
    buf = st["momentum_buffer"]
    if _use_triton(pl) and gl.is_contiguous():
        n = pl.numel()
        u = torch.empty(pl.shape, device=pl.device, dtype=torch.bfloat16)
        _muon_momentum_kernel[(triton.cdiv(n, 1024),)](
            gl, buf, u, n, momentum, NESTEROV=nesterov, BLOCK_SIZE=1024
        )
    else:
        gf = gl.float()
        buf.mul_(momentum).add_(gf, alpha=1.0 - momentum)
        u = buf.mul(momentum).add(gf, alpha=1.0 - momentum) if nesterov else buf
    u = polar_express(u, steps=ns_steps)
    if use_vr:
        u = _apply_normuon_variance_reduction(u, st["second_momentum_buffer"], beta2)
    _apply_update(pl, u, lr, wd, scale, cautious_wd)


class MuonAdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable,
        lr: float = 3e-4,
        muon_lr: float = 0.02,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        muon_beta2: float = 0.95,
        ns_steps: int = 5,
        nesterov: bool = True,
        cautious_wd: bool = True,
        momentum_warmup_steps: int = 0,
    ):
        params = list(params)
        if params and isinstance(params[0], torch.Tensor):
            muon_p = [p for p in params if p.ndim == 2]
            adam_p = [p for p in params if p.ndim != 2]
            params = [
                *(({"params": muon_p, "use_muon": True, "lr": muon_lr},) if muon_p else ()),
                *(({"params": adam_p, "use_muon": False, "lr": lr},) if adam_p else ()),
            ]
        super().__init__(
            params,
            dict(
                lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                momentum=momentum, muon_beta2=muon_beta2, ns_steps=ns_steps,
                nesterov=nesterov, cautious_wd=cautious_wd,
                momentum_warmup_steps=momentum_warmup_steps, use_muon=False,
            ),
        )
        self._global_step = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._global_step += 1

        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            cautious_wd = group.get("cautious_wd", True)

            if group["use_muon"]:
                base_mom, warmup = group["momentum"], group.get("momentum_warmup_steps", 0)
                # Ramp Muon momentum linearly from 0.85 during warmup.
                if warmup > 0 and self._global_step <= warmup:
                    frac = min(1.0, self._global_step / warmup)
                    momentum = 0.85 * (1.0 - frac) + base_mom * frac
                else:
                    momentum = base_mom
                beta2 = group.get("muon_beta2", 0.95)

                # Group by local shard shape to enable batched Polar Express steps.
                by_shape: dict[tuple[int, ...], list[tuple[torch.Tensor, torch.Tensor, dict]]] = defaultdict(list)
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    pl, gl = _to_local(p), _to_local(p.grad).contiguous()
                    if pl.numel() == 0:
                        continue
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(pl, dtype=torch.float32)
                    if beta2 > 0.0 and "second_momentum_buffer" not in st:
                        red_shape = (pl.size(-2), 1) if pl.size(-2) >= pl.size(-1) else (1, pl.size(-1))
                        st["second_momentum_buffer"] = torch.zeros(red_shape, device=pl.device, dtype=torch.float32)
                    by_shape[tuple(pl.shape)].append((pl, gl, st))

                for entries in by_shape.values():
                    _normuon_step(
                        entries, lr, wd, momentum, beta2, group["ns_steps"], group["nesterov"], cautious_wd
                    )
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    pl, gl = _to_local(p), _to_local(p.grad).contiguous()
                    if pl.numel() == 0:
                        continue
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(pl, dtype=torch.float32)
                        st["exp_avg_sq"] = torch.zeros_like(pl, dtype=torch.float32)
                    st["step"] += 1
                    _adamw_step(
                        pl, gl, st["exp_avg"], st["exp_avg_sq"],
                        st["step"], lr, beta1, beta2, eps, wd, cautious_wd,
                    )
        return loss


_NON_MUON_TOKENS = (
    "embed", "lm_head", "wte", "wpe", "bigram", "smear_gate", "attn_gate", "ve_gate",
    "w_sg", "w_rg", "w_wg", "w_r1", "w_r2", "w_w1", "w_w2", "q_bar", "qk_rope", "router",
)


def build_optimizer(model: torch.nn.Module, cfg) -> MuonAdamW:
    # Route large hidden 2D matrices to NorMuon; embeddings, gates, routers, and 1D params use AdamW.
    muon_p, embed_p, sparse_p, gate_p, no_decay_p = [], [], [], [], []
    seen: set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        lname = name.lower()
        if p.ndim == 2 and min(p.shape) >= 32 and not any(t in lname for t in _NON_MUON_TOKENS):
            muon_p.append(p)
        elif any(t in lname for t in ("bigram", "value_embeds")):
            sparse_p.append(p)
        elif any(t in lname for t in ("tok_embed", "lm_head", "wte", "wpe")):
            embed_p.append(p)
        elif p.ndim >= 2:
            gate_p.append(p)
        else:
            no_decay_p.append(p)

    betas = tuple(cfg.betas)
    muon_beta2 = getattr(cfg, "muon_beta2", 0.9)
    cautious_wd = getattr(cfg, "cautious_wd", True)
    mom_warmup = getattr(cfg, "muon_momentum_warmup_steps", 0)

    specs = [
        (muon_p, {"use_muon": True, "lr": cfg.muon_lr, "weight_decay": cfg.weight_decay,
                  "momentum": cfg.muon_momentum, "muon_beta2": muon_beta2,
                  "ns_steps": cfg.muon_ns_steps, "cautious_wd": cautious_wd,
                  "momentum_warmup_steps": mom_warmup}),
        (embed_p, {"use_muon": False, "lr": cfg.adamw_lr, "weight_decay": cfg.weight_decay,
                   "betas": (0.5, betas[1]), "eps": cfg.eps, "cautious_wd": cautious_wd}),
        (sparse_p, {"use_muon": False, "lr": cfg.adamw_lr * 3.0, "weight_decay": cfg.weight_decay * 0.5,
                    "betas": (0.75, betas[1]), "eps": cfg.eps, "cautious_wd": cautious_wd}),
        (gate_p, {"use_muon": False, "lr": cfg.adamw_lr * 0.5, "weight_decay": cfg.weight_decay,
                  "betas": (0.9, 0.99), "eps": cfg.eps, "cautious_wd": cautious_wd}),
        (no_decay_p, {"use_muon": False, "lr": cfg.adamw_lr, "weight_decay": 0.0,
                      "betas": betas, "eps": cfg.eps, "cautious_wd": False}),
    ]
    groups = [{"params": ps, **kw} for ps, kw in specs if ps]
    return MuonAdamW(
        groups, lr=cfg.adamw_lr, muon_lr=cfg.muon_lr, betas=betas, eps=cfg.eps,
        weight_decay=cfg.weight_decay, momentum=cfg.muon_momentum, muon_beta2=muon_beta2,
        ns_steps=cfg.muon_ns_steps, cautious_wd=cautious_wd, momentum_warmup_steps=mom_warmup,
    )


class WSDScheduler:
    """Warmup-Stable-Decay learning rate scheduler (cosine or 1-sqrt decay)."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        warmup_steps: int = 0,
        decay_steps: int = 0,
        min_lr_ratio: float = 0.1,
        decay_style: str = "cosine",
    ):
        self.optimizer = optimizer
        self.total_steps = max(1, total_steps)
        self.warmup_steps = max(0, warmup_steps)
        self.decay_steps = max(0, decay_steps)
        self.min_lr_ratio = min_lr_ratio
        self.decay_style = decay_style
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.last_step = 0
        self._apply(0)

    @classmethod
    def from_config(cls, optimizer: torch.optim.Optimizer, cfg, total_steps: int) -> WSDScheduler:
        return cls(
            optimizer=optimizer,
            total_steps=total_steps,
            warmup_steps=int(total_steps * cfg.wsd_warmup_ratio),
            decay_steps=int(total_steps * cfg.wsd_decay_ratio),
            min_lr_ratio=cfg.min_lr_ratio,
            decay_style=cfg.decay_style,
        )

    def get_lr_multiplier(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        stable_end = max(self.warmup_steps, self.total_steps - self.decay_steps)
        if self.decay_steps <= 0 or step < stable_end:
            return 1.0
        progress = min(1.0, (step - stable_end) / max(1, self.decay_steps))
        if self.decay_style == "cosine":
            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        elif self.decay_style in ("1-sqrt", "sqrt"):
            decay = 1.0 - math.sqrt(progress)
        else:
            raise ValueError(f"Unsupported decay_style: {self.decay_style}")
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * decay

    def _apply(self, step: int) -> list[float]:
        mult = self.get_lr_multiplier(step)
        lrs = [base * mult for base in self.base_lrs]
        for group, lr in zip(self.optimizer.param_groups, lrs):
            group["lr"] = lr
        return lrs

    def step(self, step: int | None = None) -> list[float]:
        self.last_step = self.last_step + 1 if step is None else step
        return self._apply(self.last_step)

    def get_last_lr(self) -> list[float]:
        return [g["lr"] for g in self.optimizer.param_groups]

    def state_dict(self) -> dict:
        return {"last_step": self.last_step, "base_lrs": list(self.base_lrs)}

    def load_state_dict(self, state: dict) -> None:
        self.last_step = state["last_step"]
        self.base_lrs = list(state["base_lrs"])
        self._apply(self.last_step)
