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


@pytest.mark.parametrize("M", [1, 7, 32])
@pytest.mark.parametrize("N,K,group_size", [(64, 128, 64), (96, 128, 32)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_fp4_linear(M, N, K, group_size, dtype):
    torch.manual_seed(4)
    w = torch.randn(N, K, device=DEVICE, dtype=dtype)
    qw, scales = quantize_fp4(w, group_size=group_size)
    assert qw.shape == (N, K // 2) and qw.dtype == torch.uint8
    assert scales.shape == (N, K // group_size)

    x = torch.randn(M, K, device=DEVICE, dtype=dtype, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    y = triton_fp4_linear(x, qw, scales, group_size=group_size)
    yr = torch.matmul(xr, dequantize_fp4(qw, scales, group_size=group_size, dtype=dtype).t())

    dy = torch.randn_like(y)
    y.backward(dy)
    yr.backward(dy)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.float32 else (1e-1, 5e-2)
    torch.testing.assert_close(y, yr, atol=atol, rtol=rtol)
    torch.testing.assert_close(x.grad, xr.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("M", [1, 16, 33])
@pytest.mark.parametrize("dtype", DTYPES)
def test_fp8_linear_and_training_module(M, dtype):
    torch.manual_seed(6)
    N, K = 64, 128
    w = torch.randn(N, K, device=DEVICE, dtype=dtype)
    qw, scales = quantize_fp8(w)
    assert qw.shape == (N, K) and qw.dtype == torch.float8_e4m3fn
    assert scales.shape == (N,) and scales.dtype == torch.float32

    w_deq = dequantize_fp8(qw, scales, dtype=dtype)
    assert F.cosine_similarity(w.float().reshape(-1), w_deq.float().reshape(-1), dim=0).item() > 0.995

    x = torch.randn(M, K, device=DEVICE, dtype=dtype, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    y = triton_fp8_linear(x, qw, scales)
    yr = torch.matmul(xr, w_deq.t())
    dy = torch.randn_like(y)
    y.backward(dy)
    yr.backward(dy)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.float32 else (1e-1, 5e-2)
    torch.testing.assert_close(y, yr, atol=atol, rtol=rtol)
    torch.testing.assert_close(x.grad, xr.grad, atol=atol, rtol=rtol)

    # Delayed-scaling FP8 cast-transpose & FastFP8Linear fwd/bwd/refresh
    amax = torch.zeros((), device=DEVICE, dtype=torch.float32)
    s = torch.tensor(1.0 / 448.0, device=DEVICE, dtype=torch.float32)
    yf8, yf8_t = triton_fp8_cast_transpose(w, s, torch.float8_e4m3fn, amax_out=amax)
    assert yf8.shape == (N, K) and yf8_t.shape == (K, N) and amax.item() > 0.0
    torch.testing.assert_close(yf8.float().t(), yf8_t.float())

    lin = FastFP8Linear(K, N, torch.nn.Parameter(w.detach().clone()))
    out = lin(torch.randn(16, K, device=DEVICE, dtype=dtype, requires_grad=True))
    out.sum().backward()
    lin.refresh_fp8_state(init=False)
    assert lin.weight.grad is not None and torch.isfinite(out).all()


@pytest.mark.parametrize("window_size", [-1, 20])
@pytest.mark.parametrize("softcap", [0.0, 50.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_paged_attention(window_size, softcap, dtype):
    torch.manual_seed(5)
    B, H_q, H_kv, D, block_size, num_blocks, max_blocks = 3, 8, 2, 64, 16, 24, 6
    q = torch.randn(B, H_q, D, device=DEVICE, dtype=dtype)
    kc = torch.randn(num_blocks, block_size, H_kv, D, device=DEVICE, dtype=dtype)
    vc = torch.randn(num_blocks, block_size, H_kv, D, device=DEVICE, dtype=dtype)
    bt = torch.randperm(num_blocks, device=DEVICE, dtype=torch.int32)[: B * max_blocks].reshape(B, max_blocks).contiguous()
    cl = torch.tensor([1, 35, 79], device=DEVICE, dtype=torch.int32)
    scale = 1.0 / math.sqrt(D)

    out = triton_paged_attention(q, kc, vc, bt, cl, scale, window_size=window_size, softcap=softcap)

    outs = []
    for b in range(B):
        n = int(cl[b].item())
        phys = bt[b, : (n + block_size - 1) // block_size]
        k = kc[phys].reshape(-1, H_kv, D)[:n].float().repeat_interleave(H_q // H_kv, dim=1)
        v = vc[phys].reshape(-1, H_kv, D)[:n].float().repeat_interleave(H_q // H_kv, dim=1)
        scores = torch.einsum("hd,thd->ht", q[b].float(), k) * scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)
        if window_size > 0 and n > window_size:
            scores[:, : n - window_size] = float("-inf")
        outs.append(torch.einsum("ht,thd->hd", torch.softmax(scores, dim=-1), v).to(dtype))
    out_ref = torch.stack(outs, dim=0)

    atol, rtol = _tol(dtype)
    torch.testing.assert_close(out, out_ref, atol=atol, rtol=rtol)


@pytest.mark.parametrize("H_q,H_kv", [(8, 2), (8, 8)])
@pytest.mark.parametrize("has_gate", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_xsa_attn_gate(H_q, H_kv, has_gate, dtype):
    torch.manual_seed(6)
    T, D = 32, 32
    y = torch.randn(T, H_q, D, device=DEVICE, dtype=dtype, requires_grad=True)
    v = torch.randn(T, H_kv, D, device=DEVICE, dtype=dtype, requires_grad=True)
    alpha = torch.randn(H_q, device=DEVICE, dtype=dtype, requires_grad=True)
    gate = torch.randn(T, H_q, device=DEVICE, dtype=dtype, requires_grad=True) if has_gate else None

    yr, vr, ar = y.detach().clone().requires_grad_(True), v.detach().clone().requires_grad_(True), alpha.detach().clone().requires_grad_(True)
    gr = gate.detach().clone().requires_grad_(True) if has_gate else None

    out = triton_xsa_attn_gate(y, v, alpha, gate)
    v_exp = vr.repeat_interleave(H_q // H_kv, dim=1).float()
    yf = yr.float()
    out_r = yf - torch.tanh(ar.float())[None, :, None] * ((yf * v_exp).sum(-1, keepdim=True) / v_exp.square().sum(-1, keepdim=True).clamp_min(1e-8)) * v_exp
    if has_gate:
        out_r = out_r * (2.0 * torch.sigmoid(gr.float())).unsqueeze(-1)
    out_r = out_r.to(dtype)

    dout = torch.randn_like(out)
    out.backward(dout)
    out_r.backward(dout)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    torch.testing.assert_close(out, out_r, atol=atol, rtol=rtol)
    torch.testing.assert_close(y.grad, yr.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(v.grad, vr.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(alpha.grad, ar.grad, atol=atol * 5, rtol=rtol * 5)
    if has_gate:
        torch.testing.assert_close(gate.grad, gr.grad, atol=atol * 2, rtol=rtol * 2)


@pytest.mark.parametrize("use_self_shift", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_loom_shift_norm_read_write(use_self_shift, dtype):
    torch.manual_seed(7)
    T, H, DK, DH = 24, 4, 16, 32
    M = torch.randn(T, DK, DH, device=DEVICE, dtype=dtype, requires_grad=True)
    Mp = None if use_self_shift else torch.randn(T, DK, DH, device=DEVICE, dtype=dtype, requires_grad=True)
    sg = torch.randn(T, DK, device=DEVICE, dtype=dtype, requires_grad=True)
    valid = torch.ones(T, device=DEVICE, dtype=torch.bool)
    valid[0] = valid[11] = False

    Mr = M.detach().clone().requires_grad_(True)
    Mpr = None if use_self_shift else Mp.detach().clone().requires_grad_(True)
    sgr = sg.detach().clone().requires_grad_(True)

    out = triton_loom_shift_norm(M, Mp, sg, valid, eps=1e-6)
    mf = Mr.float()
    mpf = torch.cat([mf[:1], mf[:-1]], dim=0) if use_self_shift else Mpr.float()
    g = torch.sigmoid(sgr.float()).unsqueeze(-1)
    mixed = torch.where(valid[:, None, None], (1.0 - g) * mf + g * mpf, mf)
    out_r = (mixed * torch.rsqrt(mixed.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-6)).to(dtype)

    dout = torch.randn_like(out)
    out.backward(dout)
    out_r.backward(dout)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    torch.testing.assert_close(out, out_r, atol=atol, rtol=rtol)
    torch.testing.assert_close(M.grad, Mr.grad, atol=atol, rtol=rtol)
    if not use_self_shift:
        torch.testing.assert_close(Mp.grad, Mpr.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(sg.grad, sgr.grad, atol=atol * 2, rtol=rtol * 2)

    # Loom Read & Write
    q_eff = torch.randn(T, 4 * H, DK, device=DEVICE, dtype=dtype, requires_grad=True)
    M2 = torch.randn(T, DK, DH, device=DEVICE, dtype=dtype, requires_grad=True)
    qr, M2r = q_eff.detach().clone().requires_grad_(True), M2.detach().clone().requires_grad_(True)
    r_out = triton_loom_read(q_eff, M2)
    r_ref = torch.bmm(qr.float(), M2r.float()).to(dtype)
    dr = torch.randn_like(r_out)
    r_out.backward(dr)
    r_ref.backward(dr)
    tol_mm = (3e-2, 3e-2) if dtype == torch.bfloat16 else (2e-2, 2e-2)
    torch.testing.assert_close(r_out, r_ref, atol=tol_mm[0], rtol=tol_mm[1])
    torch.testing.assert_close(q_eff.grad, qr.grad, atol=tol_mm[0], rtol=tol_mm[1])
    torch.testing.assert_close(M2.grad, M2r.grad, atol=tol_mm[0], rtol=tol_mm[1])

    M3 = torch.randn(T, DK, DH, device=DEVICE, dtype=dtype, requires_grad=True)
    wk = torch.randn(T, DK, H, device=DEVICE, dtype=dtype, requires_grad=True)
    gc = torch.randn(T, H, DH, device=DEVICE, dtype=dtype, requires_grad=True)
    M3r, wkr, gcr = [t.detach().clone().requires_grad_(True) for t in (M3, wk, gc)]
    w_out = triton_loom_write(M3, wk, gc)
    w_ref = (M3r.float() + torch.bmm(wkr.float(), gcr.float())).to(dtype)
    dw = torch.randn_like(w_out)
    w_out.backward(dw)
    w_ref.backward(dw)
    for a, b in ((w_out, w_ref), (M3.grad, M3r.grad), (wk.grad, wkr.grad), (gc.grad, gcr.grad)):
        torch.testing.assert_close(a, b, atol=tol_mm[0], rtol=tol_mm[1])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("K", [1, 2, 4])
def test_moe_combine(dtype, K):
    torch.manual_seed(17)
    T, D = 32, 64
    exp = torch.randn(T * K, D, device=DEVICE, dtype=dtype, requires_grad=True)
    expr = exp.detach().clone().requires_grad_(True)
    perm = torch.randperm(T * K, device=DEVICE, dtype=torch.int64)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(T * K, device=DEVICE, dtype=torch.int64)
    inv = inv.view(T, K)

    w = torch.softmax(torch.randn(T, K, device=DEVICE), dim=-1).to(dtype).requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)

    out = triton_moe_combine(exp, inv, w)
    out_r = (expr[inv.reshape(-1)].view(T, K, D).float() * wr.float().unsqueeze(-1)).sum(dim=1).to(dtype)
    dout = torch.randn_like(out)
    out.backward(dout)
    out_r.backward(dout)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-4, 1e-4)
    torch.testing.assert_close(out, out_r, atol=atol, rtol=rtol)
    torch.testing.assert_close(exp.grad, expr.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(w.grad, wr.grad, atol=atol, rtol=rtol)
