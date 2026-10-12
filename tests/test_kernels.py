from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from mini_llm.kernels import (
    FastFP8Linear,
    dequantize_fp4,
    dequantize_fp8,
    quantize_fp4,
    quantize_fp8,
    triton_fp4_linear,
    triton_fp8_cast_transpose,
    triton_fp8_linear,
    triton_loom_read,
    triton_loom_shift_norm,
    triton_loom_write,
    triton_moe_combine,
    triton_paged_attention,
    triton_qk_norm_rope,
    triton_rmsnorm,
    triton_softcap_cross_entropy,
    triton_swiglu,
    triton_swiglu_fused,
    triton_xsa_attn_gate,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPES = [torch.float32, torch.bfloat16] + ([torch.float16] if DEVICE == "cuda" else [])


def _tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    return (2e-2, 2e-2) if dtype == torch.float16 else (3e-2, 3e-2)


@pytest.mark.parametrize("shape", [(4, 64), (2, 13, 192)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_rmsnorm(shape, dtype):
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE, dtype=dtype, requires_grad=True)
    w = torch.randn(shape[-1], device=DEVICE, dtype=dtype, requires_grad=True)
    xr, wr = x.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)

    y = triton_rmsnorm(x, w)
    xf = xr.float()
    yr = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * wr.float()).to(dtype)

    dy = torch.randn_like(y)
    y.backward(dy)
    yr.backward(dy)

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(y, yr, atol=atol, rtol=rtol)
    torch.testing.assert_close(x.grad, xr.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w.grad, wr.grad, atol=atol * 2, rtol=rtol * 2)


@pytest.mark.parametrize("T,H_q,H_kv,D,packed", [(1, 8, 2, 64, False), (25, 8, 2, 64, True), (19, 4, 4, 48, True)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qk_norm_rope(T, H_q, H_kv, D, packed, dtype):
    torch.manual_seed(1)
    q = torch.randn(T, H_q, D, device=DEVICE, dtype=dtype, requires_grad=True)
    k = torch.randn(T, H_kv, D, device=DEVICE, dtype=dtype, requires_grad=True)
    qw = torch.randn(D, device=DEVICE, dtype=dtype, requires_grad=True)
    kw = torch.randn(D, device=DEVICE, dtype=dtype, requires_grad=True)

    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device=DEVICE).float() / D))
    angles = torch.outer(torch.arange(64, device=DEVICE).float(), inv_freq)
    cos, sin = angles.cos().to(dtype), angles.sin().to(dtype)
    pos_ids = torch.tensor([i % 11 for i in range(T)] if packed else [17], device=DEVICE, dtype=torch.int64)

    qr, kr = q.detach().clone().requires_grad_(True), k.detach().clone().requires_grad_(True)
    qwr, kwr = qw.detach().clone().requires_grad_(True), kw.detach().clone().requires_grad_(True)

    qo, ko = triton_qk_norm_rope(q, k, qw, kw, cos, sin, pos_ids)

    def _ref(x, w):
        xf = x.float()
        xn = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w.float()
        x1, x2 = xn.chunk(2, dim=-1)
        c, s = cos[pos_ids].float().unsqueeze(1), sin[pos_ids].float().unsqueeze(1)
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).to(dtype)

    qor, kor = _ref(qr, qwr), _ref(kr, kwr)
    dqo, dko = torch.randn_like(qo), torch.randn_like(ko)
    ((qo * dqo).sum() + (ko * dko).sum()).backward()
    ((qor * dqo).sum() + (kor * dko).sum()).backward()

    atol, rtol = _tol(dtype)
    for a, b, mul in ((qo, qor, 1), (ko, kor, 1), (q.grad, qr.grad, 1), (k.grad, kr.grad, 1), (qw.grad, qwr.grad, 2), (kw.grad, kwr.grad, 2)):
        torch.testing.assert_close(a, b, atol=atol * mul, rtol=rtol * mul)


@pytest.mark.parametrize("shape", [(12, 64), (3, 11, 128)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_swiglu_split_and_fused(shape, dtype):
    torch.manual_seed(2)
    g = torch.randn(shape, device=DEVICE, dtype=dtype, requires_grad=True)
    u = torch.randn(shape, device=DEVICE, dtype=dtype, requires_grad=True)
    gr, ur = g.detach().clone().requires_grad_(True), u.detach().clone().requires_grad_(True)

    y = triton_swiglu(g, u)
    yr = (F.silu(gr.float()) * ur.float()).to(dtype)
    dy = torch.randn_like(y)
    y.backward(dy)
    yr.backward(dy)

    gu = torch.cat([g.detach(), u.detach()], dim=-1).requires_grad_(True)
    yf = triton_swiglu_fused(gu)
    yf.backward(dy)

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(y, yr, atol=atol, rtol=rtol)
    torch.testing.assert_close(yf, yr, atol=atol, rtol=rtol)
    torch.testing.assert_close(g.grad, gr.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(u.grad, ur.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(gu.grad, torch.cat([gr.grad, ur.grad], dim=-1), atol=atol, rtol=rtol)


@pytest.mark.parametrize("V", [128, 1024])
@pytest.mark.parametrize("softcap", [0.0, 30.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_softcap_cross_entropy(V, softcap, dtype):
    torch.manual_seed(3)
    logits = torch.randn(17, V, device=DEVICE, dtype=dtype, requires_grad=True)
    lr = logits.detach().clone().requires_grad_(True)
    targets = torch.randint(0, V, (17,), device=DEVICE, dtype=torch.int64)
    targets[::4] = -100

    loss = triton_softcap_cross_entropy(logits, targets, softcap=softcap)
    x = lr.float()
    if softcap > 0.0:
        x = softcap * torch.tanh(x / softcap)
    loss_r = F.cross_entropy(x, targets, ignore_index=-100)
    loss.backward()
    loss_r.backward()

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(loss, loss_r, atol=atol, rtol=rtol)
    torch.testing.assert_close(logits.grad, lr.grad, atol=atol, rtol=rtol)


def test_softcap_cross_entropy_all_ignored():
    logits = torch.randn(8, 64, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.full((8,), -100, device=DEVICE, dtype=torch.int64)
    loss = triton_softcap_cross_entropy(logits, targets, softcap=30.0)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.all(logits.grad == 0)


