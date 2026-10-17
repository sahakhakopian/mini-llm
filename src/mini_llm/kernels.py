import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_FP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
_FP8_E4M3_MAX = 448.0
_FP8_E5M2_MAX = 57344.0


def _use_triton(x: torch.Tensor) -> bool:
    return HAS_TRITON and x.is_cuda and torch.version.hip is None


def _c(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(-1) == 1 else x.contiguous()


# ---------------------------------------------------------------------------
# Quantization helpers (FP4 E2M1 group-wise & FP8 E4M3 per-channel)
# ---------------------------------------------------------------------------

def quantize_fp4(weight: torch.Tensor, group_size: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    # Pack pairs of 4-bit E2M1 codes (sign | 3-bit midpoint-quantized magnitude) into uint8 bytes.
    N, K = weight.shape
    w = weight.float().reshape(N, K // group_size, group_size)
    scale_dtype = weight.dtype if weight.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    scales = (w.abs().amax(dim=-1) / 6.0).clamp(min=1e-12).to(scale_dtype)
    w_norm = w / scales.float().unsqueeze(-1)
    sign = (w_norm < 0).to(torch.uint8) << 3
    a = w_norm.abs()
    mag = sum((a >= t).to(torch.uint8) for t in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0))
    code = (sign | mag).reshape(N, K)
    qweight = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    return qweight, scales.contiguous()


def dequantize_fp4(
    qweight: torch.Tensor, scales: torch.Tensor, group_size: int = 64, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    N, half_K = qweight.shape
    K = half_K * 2
    lut = torch.tensor(_FP4_E2M1_LUT, device=qweight.device, dtype=torch.float32)
    codes = torch.stack(((qweight & 0x0F).to(torch.int64), (qweight >> 4).to(torch.int64)), dim=-1)
    w = lut[codes.reshape(N, K // group_size, group_size)] * scales.float().unsqueeze(-1)
    return w.reshape(N, K).to(dtype)


def quantize_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w = weight.float()
    scales = (w.abs().amax(dim=-1) / _FP8_E4M3_MAX).clamp(min=1e-12)
    qweight = (w / scales.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return qweight.contiguous(), scales.to(torch.float32).contiguous()


def dequantize_fp8(
    qweight: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    return (qweight.float() * scales.float().unsqueeze(-1)).to(dtype)


# ---------------------------------------------------------------------------
# CUDA Triton kernels & autograd wrappers (defined only when Triton is installed)
# ---------------------------------------------------------------------------

if HAS_TRITON:

    # 1. RMSNorm
    @triton.jit
    def _rmsnorm_fwd_kernel(x_ptr, w_ptr, y_ptr, rstd_ptr, sx, sy, D, eps, BLOCK_SIZE: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < D
        x = tl.load(x_ptr + row * sx + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        tl.store(rstd_ptr + row, rstd)
        tl.store(y_ptr + row * sy + offs, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, partial_dw_ptr,
        sdy, sx, sdx, M, D, NUM_PROGS: tl.constexpr, BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < D
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dw_acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for row in range(pid, M, NUM_PROGS):
            x = tl.load(x_ptr + row * sx + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + row * sdy + offs, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + row)
            m = dy * w
            c = tl.sum(m * x, axis=0) * (rstd * rstd / D)
            tl.store(dx_ptr + row * sdx + offs, ((m - x * c) * rstd).to(dx_ptr.dtype.element_ty), mask=mask)
            dw_acc += dy * x * rstd
        tl.store(partial_dw_ptr + pid * D + offs, dw_acc, mask=mask)

    class _TritonRMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
            orig_shape, D = x.shape, x.shape[-1]
            x_2d = x.reshape(-1, D).contiguous()
            M = x_2d.shape[0]
            y = torch.empty_like(x_2d)
            rstd = torch.empty(M, device=x.device, dtype=torch.float32)
            if M > 0:
                _rmsnorm_fwd_kernel[(M,)](
                    x_2d, weight.contiguous(), y, rstd,
                    x_2d.stride(0), y.stride(0), D, eps, BLOCK_SIZE=triton.next_power_of_2(D),
                )
            ctx.save_for_backward(x_2d, weight, rstd)
            ctx.orig_shape = orig_shape
            return y.reshape(orig_shape)

        @staticmethod
        def backward(ctx, dy: torch.Tensor):
            x_2d, weight, rstd = ctx.saved_tensors
            M, D = x_2d.shape
            dy_2d = dy.reshape(M, D).contiguous()
            dx = torch.empty_like(x_2d)
            if M == 0:
                return dx.reshape(ctx.orig_shape), torch.zeros_like(weight), None
            num_progs = min(M, 256)
            partial_dw = torch.empty((num_progs, D), device=x_2d.device, dtype=torch.float32)
            _rmsnorm_bwd_kernel[(num_progs,)](
                dy_2d, x_2d, weight.contiguous(), rstd, dx, partial_dw,
                dy_2d.stride(0), x_2d.stride(0), dx.stride(0), M, D,
                NUM_PROGS=num_progs, BLOCK_SIZE=triton.next_power_of_2(D),
            )
            return dx.reshape(ctx.orig_shape), partial_dw.sum(dim=0).to(weight.dtype), None

    # 2. Per-Head QK RMSNorm + Half-Split RoPE
    @triton.jit
    def _qk_norm_rope_fwd_kernel(
        q_ptr, k_ptr, qw_ptr, kw_ptr, cos_ptr, sin_ptr, pos_ptr, qo_ptr, ko_ptr, qr_ptr, kr_ptr,
        sq_t, sq_h, sk_t, sk_h, sqo_t, sqo_h, sko_t, sko_h, scos_p, ssin_p,
        H_q, D, eps, HALF_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
    ):
        t, h = tl.program_id(0), tl.program_id(1)
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_D
        pos = tl.load(pos_ptr + t).to(tl.int64)
        c = tl.load(cos_ptr + pos * scos_p + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.load(sin_ptr + pos * ssin_p + offs, mask=mask, other=0.0).to(tl.float32)
        if h < H_q:
            base_in, base_out, w_ptr = q_ptr + t * sq_t + h * sq_h, qo_ptr + t * sqo_t + h * sqo_h, qw_ptr
            r_ptr = qr_ptr + t * H_q + h
        else:
            hk = h - H_q
            base_in, base_out, w_ptr = k_ptr + t * sk_t + hk * sk_h, ko_ptr + t * sko_t + hk * sko_h, kw_ptr
            r_ptr = kr_ptr + t * (tl.num_programs(1) - H_q) + hk
        x1 = tl.load(base_in + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(base_in + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.math.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / D + eps)
        xn1, xn2 = x1 * rstd * w1, x2 * rstd * w2
        tl.store(r_ptr, rstd)
        tl.store(base_out + offs, (xn1 * c - xn2 * s).to(base_out.dtype.element_ty), mask=mask)
        tl.store(base_out + HALF_D + offs, (xn1 * s + xn2 * c).to(base_out.dtype.element_ty), mask=mask)

    @triton.jit
    def _qk_norm_rope_bwd_kernel(
        dqo_ptr, dko_ptr, q_ptr, k_ptr, qw_ptr, kw_ptr, cos_ptr, sin_ptr, pos_ptr, qr_ptr, kr_ptr,
        dq_ptr, dk_ptr, partial_dqw_ptr, partial_dkw_ptr,
        sdqo_t, sdqo_h, sdko_t, sdko_h, sq_t, sq_h, sk_t, sk_h, sdq_t, sdq_h, sdk_t, sdk_h,
        scos_p, ssin_p, T, H_q, H_kv, D, NUM_T: tl.constexpr, HALF_D: tl.constexpr, BLOCK_HALF: tl.constexpr,
    ):
        pid_t, h = tl.program_id(0), tl.program_id(1)
        offs = tl.arange(0, BLOCK_HALF)
        mask = offs < HALF_D
        is_q, hk = h < H_q, h - H_q
        w_ptr = qw_ptr if is_q else kw_ptr
        w1 = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
        dw1_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        dw2_acc = tl.zeros([BLOCK_HALF], dtype=tl.float32)
        for t in range(pid_t, T, NUM_T):
            pos = tl.load(pos_ptr + t).to(tl.int64)
            c = tl.load(cos_ptr + pos * scos_p + offs, mask=mask, other=0.0).to(tl.float32)
            s = tl.load(sin_ptr + pos * ssin_p + offs, mask=mask, other=0.0).to(tl.float32)
            if is_q:
                dy_base = dqo_ptr + t * sdqo_t + h * sdqo_h
                x_base = q_ptr + t * sq_t + h * sq_h
                dx_base = dq_ptr + t * sdq_t + h * sdq_h
                rstd = tl.load(qr_ptr + t * H_q + h)
            else:
                dy_base = dko_ptr + t * sdko_t + hk * sdko_h
                x_base = k_ptr + t * sk_t + hk * sk_h
                dx_base = dk_ptr + t * sdk_t + hk * sdk_h
                rstd = tl.load(kr_ptr + t * H_kv + hk)
            dy1 = tl.load(dy_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy2 = tl.load(dy_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            x1 = tl.load(x_base + offs, mask=mask, other=0.0).to(tl.float32)
            x2 = tl.load(x_base + HALF_D + offs, mask=mask, other=0.0).to(tl.float32)
            dxn1, dxn2 = dy1 * c + dy2 * s, -dy1 * s + dy2 * c
            m1, m2 = dxn1 * w1, dxn2 * w2
            dot = tl.sum(m1 * x1 + m2 * x2, axis=0) * (rstd * rstd / D)
            tl.store(dx_base + offs, ((m1 - x1 * dot) * rstd).to(dx_base.dtype.element_ty), mask=mask)
            tl.store(dx_base + HALF_D + offs, ((m2 - x2 * dot) * rstd).to(dx_base.dtype.element_ty), mask=mask)
            dw1_acc += dxn1 * x1 * rstd
            dw2_acc += dxn2 * x2 * rstd
        if is_q:
            out_dw = partial_dqw_ptr + (pid_t * H_q + h) * D
        else:
            out_dw = partial_dkw_ptr + (pid_t * H_kv + hk) * D
        tl.store(out_dw + offs, dw1_acc, mask=mask)
        tl.store(out_dw + HALF_D + offs, dw2_acc, mask=mask)

    class _TritonQKNormRoPE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, q_weight, k_weight, cos, sin, pos_ids, eps):
            q, k = _c(q), _c(k)
            q_weight, k_weight = q_weight.contiguous(), k_weight.contiguous()
            cos, sin, pos_ids = cos.contiguous(), sin.contiguous(), pos_ids.contiguous()
            T, H_q, D = q.shape
            H_kv = k.shape[1]
            q_out, k_out = torch.empty_like(q), torch.empty_like(k)
            q_rstd = torch.empty((T, H_q), device=q.device, dtype=torch.float32)
            k_rstd = torch.empty((T, H_kv), device=k.device, dtype=torch.float32)
            if T > 0:
                _qk_norm_rope_fwd_kernel[(T, H_q + H_kv)](
                    q, k, q_weight, k_weight, cos, sin, pos_ids, q_out, k_out, q_rstd, k_rstd,
                    q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                    q_out.stride(0), q_out.stride(1), k_out.stride(0), k_out.stride(1),
                    cos.stride(0), sin.stride(0), H_q, D, eps,
                    HALF_D=D // 2, BLOCK_HALF=triton.next_power_of_2(D // 2),
                )
            ctx.save_for_backward(q, k, q_weight, k_weight, cos, sin, pos_ids, q_rstd, k_rstd)
            return q_out, k_out

        @staticmethod
        def backward(ctx, dq_out, dk_out):
            q, k, q_weight, k_weight, cos, sin, pos_ids, q_rstd, k_rstd = ctx.saved_tensors
            T, H_q, D = q.shape
            H_kv = k.shape[1]
            dq_out, dk_out = _c(dq_out), _c(dk_out)
            dq, dk = torch.empty_like(q), torch.empty_like(k)
            if T == 0:
                return dq, dk, torch.zeros_like(q_weight), torch.zeros_like(k_weight), None, None, None, None
            num_t = min(T, 64)
            partial_dqw = torch.empty((num_t, H_q, D), device=q.device, dtype=torch.float32)
            partial_dkw = torch.empty((num_t, H_kv, D), device=k.device, dtype=torch.float32)
            _qk_norm_rope_bwd_kernel[(num_t, H_q + H_kv)](
                dq_out, dk_out, q, k, q_weight, k_weight, cos, sin, pos_ids, q_rstd, k_rstd,
                dq, dk, partial_dqw, partial_dkw,
                dq_out.stride(0), dq_out.stride(1), dk_out.stride(0), dk_out.stride(1),
                q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                dq.stride(0), dq.stride(1), dk.stride(0), dk.stride(1),
                cos.stride(0), sin.stride(0), T, H_q, H_kv, D,
                NUM_T=num_t, HALF_D=D // 2, BLOCK_HALF=triton.next_power_of_2(D // 2),
            )
            return (
                dq, dk,
                partial_dqw.sum(dim=(0, 1)).to(q_weight.dtype),
                partial_dkw.sum(dim=(0, 1)).to(k_weight.dtype),
                None, None, None, None,
            )

    # 3. SwiGLU (unified 2D strided kernels for both split and fused gate_up views)
    @triton.jit
    def _swiglu_fwd_2d_kernel(gate_ptr, up_ptr, out_ptr, sg, su, so, D, BLOCK_D: tl.constexpr):
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = col < D
        g = tl.load(gate_ptr + row * sg + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * su + col, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * so + col, (g * tl.sigmoid(g) * u).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _swiglu_bwd_2d_kernel(
        dout_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, sdo, sg, su, sdg, sdu, D, BLOCK_D: tl.constexpr
    ):
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = col < D
        dout = tl.load(dout_ptr + row * sdo + col, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + row * sg + col, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * su + col, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        dup = dout * (g * sig)
        dgate = dout * u * sig * (1.0 + g * (1.0 - sig))
        tl.store(dgate_ptr + row * sdg + col, dgate.to(dgate_ptr.dtype.element_ty), mask=mask)
        tl.store(dup_ptr + row * sdu + col, dup.to(dup_ptr.dtype.element_ty), mask=mask)

    class _TritonSwiGLU(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate: torch.Tensor, up: torch.Tensor):
            orig_shape, D = gate.shape, gate.shape[-1]
            if gate.ndim == 2 and gate.stride(-1) == 1 and up.stride(-1) == 1:
                g_2d, u_2d = gate, up
            else:
                g_2d, u_2d = gate.reshape(-1, D).contiguous(), up.reshape(-1, D).contiguous()
            M = g_2d.shape[0]
            out = torch.empty((M, D), device=gate.device, dtype=gate.dtype)
            if M > 0 and D > 0:
                bd = min(1024, triton.next_power_of_2(D))
                _swiglu_fwd_2d_kernel[(M, triton.cdiv(D, bd))](
                    g_2d, u_2d, out, g_2d.stride(0), u_2d.stride(0), out.stride(0), D, BLOCK_D=bd
                )
            ctx.save_for_backward(g_2d, u_2d)
            ctx.orig_shape = orig_shape
            return out.reshape(orig_shape)

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            g_2d, u_2d = ctx.saved_tensors
            M, D = g_2d.shape
            do_2d = dout if (dout.ndim == 2 and dout.stride(-1) == 1) else dout.reshape(M, D).contiguous()
            dg, du = torch.empty((M, D), device=g_2d.device, dtype=g_2d.dtype), torch.empty((M, D), device=u_2d.device, dtype=u_2d.dtype)
            if M > 0 and D > 0:
                bd = min(1024, triton.next_power_of_2(D))
                _swiglu_bwd_2d_kernel[(M, triton.cdiv(D, bd))](
                    do_2d, g_2d, u_2d, dg, du,
                    do_2d.stride(0), g_2d.stride(0), u_2d.stride(0), dg.stride(0), du.stride(0), D, BLOCK_D=bd,
                )
            return dg.reshape(ctx.orig_shape), du.reshape(ctx.orig_shape)

    class _TritonSwiGLUFused(torch.autograd.Function):
        @staticmethod
        def forward(ctx, gate_up: torch.Tensor):
            orig_shape, D = gate_up.shape, gate_up.shape[-1] // 2
            gu_2d = gate_up.reshape(-1, 2 * D).contiguous()
            M = gu_2d.shape[0]
            out = torch.empty((M, D), device=gate_up.device, dtype=gate_up.dtype)
            if M > 0 and D > 0:
                g, u = gu_2d[:, :D], gu_2d[:, D:]
                bd = min(1024, triton.next_power_of_2(D))
                _swiglu_fwd_2d_kernel[(M, triton.cdiv(D, bd))](
                    g, u, out, g.stride(0), u.stride(0), out.stride(0), D, BLOCK_D=bd, num_warps=8
                )
            ctx.save_for_backward(gu_2d)
            ctx.orig_shape = orig_shape
            return out.reshape(*orig_shape[:-1], D)

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            (gu_2d,) = ctx.saved_tensors
            M, two_D = gu_2d.shape
            D = two_D // 2
            do_2d = dout.reshape(M, D).contiguous()
            dgu = torch.empty_like(gu_2d)
            if M > 0 and D > 0:
                g, u, dg, du = gu_2d[:, :D], gu_2d[:, D:], dgu[:, :D], dgu[:, D:]
                bd = min(1024, triton.next_power_of_2(D))
                _swiglu_bwd_2d_kernel[(M, triton.cdiv(D, bd))](
                    do_2d, g, u, dg, du,
                    do_2d.stride(0), g.stride(0), u.stride(0), dg.stride(0), du.stride(0),
                    D, BLOCK_D=bd, num_warps=8,
                )
            return dgu.reshape(ctx.orig_shape)

    # 4. Softcap + Online-LogSumExp Cross-Entropy
    @triton.jit
    def _ce_fwd_kernel(
        logits_ptr, targets_ptr, losses_ptr, lses_ptr,
        stride_n, V, softcap, ignore_index, HAS_SOFTCAP: tl.constexpr, BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        target = tl.load(targets_ptr + row)
        if target == ignore_index:
            tl.store(losses_ptr + row, 0.0)
            tl.store(lses_ptr + row, 0.0)
            return
        row_ptr = logits_ptr + row * stride_n
        m_i, l_i = -float("inf"), 0.0
        for v_start in range(0, V, BLOCK_V):
            offs = v_start + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=-float("inf")).to(tl.float32)
            if HAS_SOFTCAP:
                t = 2.0 * tl.sigmoid(2.0 * (x / softcap)) - 1.0
                x = tl.where(mask, softcap * t, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(x, axis=0))
            l_i = l_i * tl.exp(m_i - m_new) + tl.sum(tl.where(mask, tl.exp(x - m_new), 0.0), axis=0)
            m_i = m_new
        lse = m_i + tl.log(l_i)
        x_t = tl.load(row_ptr + target).to(tl.float32)
        if HAS_SOFTCAP:
            x_t = softcap * (2.0 * tl.sigmoid(2.0 * (x_t / softcap)) - 1.0)
        tl.store(losses_ptr + row, lse - x_t)
        tl.store(lses_ptr + row, lse)

    @triton.jit
    def _ce_bwd_kernel(
        logits_ptr, targets_ptr, lses_ptr, scale_ptr, dlogits_ptr,
        stride_n, stride_dn, V, softcap, ignore_index, HAS_SOFTCAP: tl.constexpr, BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = offs < V
        target = tl.load(targets_ptr + row)
        drow_ptr = dlogits_ptr + row * stride_dn
        if target == ignore_index:
            tl.store(drow_ptr + offs, tl.zeros([BLOCK_V], dtype=dlogits_ptr.dtype.element_ty), mask=mask)
            return
        scale = tl.load(scale_ptr)
        lse = tl.load(lses_ptr + row)
        x = tl.load(logits_ptr + row * stride_n + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_SOFTCAP:
            t = 2.0 * tl.sigmoid(2.0 * (x / softcap)) - 1.0
            dx = (tl.exp(softcap * t - lse) - tl.where(offs == target, 1.0, 0.0)) * (1.0 - t * t) * scale
        else:
            dx = (tl.exp(x - lse) - tl.where(offs == target, 1.0, 0.0)) * scale
        tl.store(drow_ptr + offs, dx.to(dlogits_ptr.dtype.element_ty), mask=mask)

    class _TritonSoftcapCrossEntropy(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, softcap: float, ignore_index: int):
            orig_shape, V = logits.shape, logits.shape[-1]
            logits_2d = logits.reshape(-1, V).contiguous()
            targets_1d = targets.reshape(-1).contiguous()
            N = logits_2d.shape[0]
            losses = torch.empty(N, device=logits.device, dtype=torch.float32)
            lses = torch.empty(N, device=logits.device, dtype=torch.float32)
            valid_count = (targets_1d != ignore_index).sum()
            zero = torch.zeros((), device=logits.device, dtype=torch.float32)
            if N > 0:
                _ce_fwd_kernel[(N,)](
                    logits_2d, targets_1d, losses, lses, logits_2d.stride(0), V, softcap, ignore_index,
                    HAS_SOFTCAP=softcap > 0.0, BLOCK_V=min(4096, triton.next_power_of_2(V)), num_warps=8,
                )
                mean_loss = torch.where(valid_count > 0, losses.sum() / valid_count.clamp(min=1), zero)
            else:
                mean_loss = zero
            ctx.save_for_backward(logits_2d, targets_1d, lses, valid_count)
            ctx.orig_shape, ctx.softcap, ctx.ignore_index = orig_shape, softcap, ignore_index
            # Reuse non-leaf contiguous logits buffer in backward to avoid a second [N, V] allocation.
            ctx.can_inplace = (not logits.is_leaf) and (logits_2d.data_ptr() == logits.data_ptr())
            return mean_loss

        @staticmethod
        def backward(ctx, dloss: torch.Tensor):
            logits_2d, targets_1d, lses, valid_count = ctx.saved_tensors
            N, V = logits_2d.shape
            dlogits = logits_2d if ctx.can_inplace else torch.empty_like(logits_2d)
            if N > 0:
                scale = torch.where(
                    valid_count > 0,
                    dloss.to(torch.float32) / valid_count.clamp(min=1),
                    torch.zeros((), device=logits_2d.device, dtype=torch.float32),
                )
                bv = min(4096, triton.next_power_of_2(V))
                _ce_bwd_kernel[(N, triton.cdiv(V, bv))](
                    logits_2d, targets_1d, lses, scale, dlogits,
                    logits_2d.stride(0), dlogits.stride(0), V, ctx.softcap, ctx.ignore_index,
                    HAS_SOFTCAP=ctx.softcap > 0.0, BLOCK_V=bv, num_warps=8,
                )
            return dlogits.reshape(ctx.orig_shape), None, None, None

    # 5. FP4 E2M1 Fused Dequant-Matmul
    @triton.jit
    def _dequant_e2m1(code):
        # Decode 4-bit E2M1: exp==0 is subnormal (0.0, 0.5); exp>=1 is (1 + 0.5*mant) * 2^(exp-1).
        sign = tl.where((code & 8) != 0, -1.0, 1.0)
        mag = code & 7
        exp, mant = mag >> 1, (mag & 1).to(tl.float32)
        val = tl.where(exp == 0, 0.5 * mant, (1.0 + 0.5 * mant) * (1 << tl.maximum(exp - 1, 0)).to(tl.float32))
        return sign * val

    @triton.jit
    def _fp4_decode_kernel(
        x_ptr, qw_ptr, s_ptr, out_ptr, M, N, K, sx_m, sqw_n, ss_n, so_m,
        GROUP_SIZE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        offs_kh = tl.arange(0, BLOCK_K // 2)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_even = k_start + offs_kh * 2
            mask_k = k_even < K
            x_even = tl.load(x_ptr + m * sx_m + k_even, mask=mask_k, other=0.0).to(tl.float32)
            x_odd = tl.load(x_ptr + m * sx_m + k_even + 1, mask=mask_k, other=0.0).to(tl.float32)
            packed = tl.load(
                qw_ptr + offs_n[:, None] * sqw_n + (k_start // 2 + offs_kh[None, :]),
                mask=mask_n[:, None] & mask_k[None, :], other=0,
            ).to(tl.int32)
            if GROUP_SIZE >= BLOCK_K:
                sc = tl.load(s_ptr + offs_n * ss_n + (k_start // GROUP_SIZE), mask=mask_n, other=0.0).to(tl.float32)[:, None]
            else:
                sc = tl.load(
                    s_ptr + offs_n[:, None] * ss_n + (k_even // GROUP_SIZE)[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0,
                ).to(tl.float32)
            acc += tl.sum((_dequant_e2m1(packed & 0x0F) * x_even[None, :] + _dequant_e2m1(packed >> 4) * x_odd[None, :]) * sc, axis=1)
        tl.store(out_ptr + m * so_m + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _fp4_prefill_kernel(
        x_ptr, qw_ptr, s_ptr, out_ptr, M, N, K, sx_m, sqw_n, ss_n, so_m,
        GROUP_SIZE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m, mask_n = offs_m < M, offs_n < N
        offs_kh = tl.arange(0, BLOCK_K // 2)
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        dot_dtype = x_ptr.dtype.element_ty
        for k_start in range(0, K, BLOCK_K):
            k_even = k_start + offs_kh * 2
            mask_k = k_even < K
            x_even = tl.load(x_ptr + offs_m[:, None] * sx_m + k_even[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            x_odd = tl.load(x_ptr + offs_m[:, None] * sx_m + (k_even + 1)[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            packed = tl.load(
                qw_ptr + offs_n[:, None] * sqw_n + (k_start // 2 + offs_kh[None, :]),
                mask=mask_n[:, None] & mask_k[None, :], other=0,
            ).to(tl.int32)
            if GROUP_SIZE >= BLOCK_K:
                sc = tl.load(s_ptr + offs_n * ss_n + (k_start // GROUP_SIZE), mask=mask_n, other=0.0).to(tl.float32)[:, None]
            else:
                sc = tl.load(
                    s_ptr + offs_n[:, None] * ss_n + (k_even // GROUP_SIZE)[None, :],
                    mask=mask_n[:, None] & mask_k[None, :], other=0.0,
                ).to(tl.float32)
            acc = tl.dot(x_even, tl.trans((_dequant_e2m1(packed & 0x0F) * sc).to(dot_dtype)), acc)
            acc = tl.dot(x_odd, tl.trans((_dequant_e2m1(packed >> 4) * sc).to(dot_dtype)), acc)
        tl.store(out_ptr + offs_m[:, None] * so_m + offs_n[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    class _TritonFP4Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, group_size: int):
            orig_shape, K, N = x.shape, x.shape[-1], qweight.shape[0]
            x_2d, qweight, scales = x.reshape(-1, K).contiguous(), qweight.contiguous(), scales.contiguous()
            M = x_2d.shape[0]
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            if M > 0:
                if M <= 16:
                    _fp4_decode_kernel[(M, triton.cdiv(N, 32))](
                        x_2d, qweight, scales, out, M, N, K,
                        x_2d.stride(0), qweight.stride(0), scales.stride(0), out.stride(0),
                        GROUP_SIZE=group_size, BLOCK_N=32, BLOCK_K=64,
                    )
                else:
                    bm = 32 if M <= 32 else 64
                    _fp4_prefill_kernel[(triton.cdiv(M, bm), triton.cdiv(N, 64))](
                        x_2d, qweight, scales, out, M, N, K,
                        x_2d.stride(0), qweight.stride(0), scales.stride(0), out.stride(0),
                        GROUP_SIZE=group_size, BLOCK_M=bm, BLOCK_N=64, BLOCK_K=64,
                    )
            ctx.save_for_backward(qweight, scales)
            ctx.group_size, ctx.orig_shape = group_size, orig_shape
            return out.reshape(*orig_shape[:-1], N)

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            qweight, scales = ctx.saved_tensors
            return torch.matmul(dout, dequantize_fp4(qweight, scales, ctx.group_size, dtype=dout.dtype)), None, None, None

    # 6. FP8 E4M3 Fused Dequant-Matmul
    @triton.jit
    def _fp8_decode_kernel(
        x_ptr, qw_ptr, s_ptr, out_ptr, M, N, K, sx_m, sqw_n, so_m,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n, offs_k = offs_n < N, tl.arange(0, BLOCK_K)
        acc = tl.zeros([BLOCK_N], dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k = k_start + offs_k
            mask_k = k < K
            x = tl.load(x_ptr + m * sx_m + k, mask=mask_k, other=0.0).to(tl.float32)
            w = tl.load(qw_ptr + offs_n[:, None] * sqw_n + k[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        acc = acc * tl.load(s_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(out_ptr + m * so_m + offs_n, acc.to(out_ptr.dtype.element_ty), mask=mask_n)

    @triton.jit
    def _fp8_prefill_kernel(
        x_ptr, qw_ptr, s_ptr, out_ptr, M, N, K, sx_m, sqw_n, so_m,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m, mask_n, offs_k = offs_m < M, offs_n < N, tl.arange(0, BLOCK_K)
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        dot_dtype = x_ptr.dtype.element_ty
        for k_start in range(0, K, BLOCK_K):
            k = k_start + offs_k
            mask_k = k < K
            x = tl.load(x_ptr + offs_m[:, None] * sx_m + k[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w = tl.load(qw_ptr + offs_n[:, None] * sqw_n + k[None, :], mask=mask_n[:, None] & mask_k[None, :], other=0.0).to(tl.float32).to(dot_dtype)
            acc = tl.dot(x, tl.trans(w), acc)
        acc = acc * tl.load(s_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        tl.store(out_ptr + offs_m[:, None] * so_m + offs_n[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])

    class _TritonFP8Linear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor):
            orig_shape, K, N = x.shape, x.shape[-1], qweight.shape[0]
            x_2d, qweight, scales = x.reshape(-1, K).contiguous(), qweight.contiguous(), scales.contiguous()
            M = x_2d.shape[0]
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
            if M > 0:
                if M <= 16:
                    _fp8_decode_kernel[(M, triton.cdiv(N, 32))](
                        x_2d, qweight, scales, out, M, N, K,
                        x_2d.stride(0), qweight.stride(0), out.stride(0), BLOCK_N=32, BLOCK_K=64,
                    )
                else:
                    bm = 32 if M <= 32 else 64
                    _fp8_prefill_kernel[(triton.cdiv(M, bm), triton.cdiv(N, 64))](
                        x_2d, qweight, scales, out, M, N, K,
                        x_2d.stride(0), qweight.stride(0), out.stride(0), BLOCK_M=bm, BLOCK_N=64, BLOCK_K=64,
                    )
            ctx.save_for_backward(qweight, scales)
            ctx.orig_shape = orig_shape
            return out.reshape(*orig_shape[:-1], N)

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            qweight, scales = ctx.saved_tensors
            return torch.matmul(dout, dequantize_fp8(qweight, scales, dtype=dout.dtype)), None, None

    # 7. Paged KV Cache Attention (Decode)
    @triton.jit
    def _paged_attention_kernel(
        q_ptr, kc_ptr, vc_ptr, bt_ptr, cl_ptr, out_ptr,
        sq_b, sq_h, sk_blk, sk_tok, sk_h, sv_blk, sv_tok, sv_h, sbt_b, so_b, so_h,
        scale, window_size, softcap,
        GQA_GROUP: tl.constexpr, BLOCK_SIZE: tl.constexpr, BLOCK_N: tl.constexpr,
        D: tl.constexpr, BLOCK_D: tl.constexpr, HAS_WINDOW: tl.constexpr, HAS_SOFTCAP: tl.constexpr,
    ):
        b, hq = tl.program_id(0), tl.program_id(1)
        hkv = hq // GQA_GROUP
        ctx_len = tl.load(cl_ptr + b)
        start_tok = tl.maximum(0, ctx_len - window_size) if HAS_WINDOW else 0
        offs_d, offs_n = tl.arange(0, BLOCK_D), tl.arange(0, BLOCK_N)
        mask_d = offs_d < D
        q = tl.load(q_ptr + b * sq_b + hq * sq_h + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        m_i, l_i, acc = -float("inf"), 0.0, tl.zeros([BLOCK_D], dtype=tl.float32)
        # Stream paged KV blocks with online softmax rescaling so peak SRAM stays O(BLOCK_N * D).
        for blk_idx in range(start_tok // BLOCK_SIZE, tl.cdiv(ctx_len, BLOCK_SIZE)):
            phys_blk = tl.load(bt_ptr + b * sbt_b + blk_idx).to(tl.int64)
            tok_pos = blk_idx * BLOCK_SIZE + offs_n
            tok_mask = (offs_n < BLOCK_SIZE) & (tok_pos >= start_tok) & (tok_pos < ctx_len)
            k = tl.load(
                kc_ptr + phys_blk * sk_blk + offs_n[:, None] * sk_tok + hkv * sk_h + offs_d[None, :],
                mask=tok_mask[:, None] & mask_d[None, :], other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k * q[None, :], axis=1) * scale
            if HAS_SOFTCAP:
                scores = softcap * (2.0 * tl.sigmoid(2.0 * (scores / softcap)) - 1.0)
            scores = tl.where(tok_mask, scores, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.exp(m_i - m_new)
            p = tl.where(tok_mask, tl.exp(scores - m_new), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(
                vc_ptr + phys_blk * sv_blk + offs_n[:, None] * sv_tok + hkv * sv_h + offs_d[None, :],
                mask=tok_mask[:, None] & mask_d[None, :], other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new
        out = tl.where(l_i > 0.0, acc / l_i, 0.0)
        tl.store(out_ptr + b * so_b + hq * so_h + offs_d, out.to(out_ptr.dtype.element_ty), mask=mask_d)

    # 8. FP8 Delayed-Scaling Cast + Transpose + Training Linear
    @triton.jit
    def _fp8_cast_transpose_amax_kernel(
        x_ptr, y_ptr, yt_ptr, scale_ptr, amax_ptr, M, N, stride_xm, stride_xn,
        IS_E5M2: tl.constexpr, RECORD_AMAX: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (rm[:, None] < M) & (rn[None, :] < N)
        inv_s = 1.0 / tl.load(scale_ptr)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rn[None, :] * stride_xn, mask=mask, other=0.0).to(tl.float32)
        if RECORD_AMAX:
            tl.atomic_max(amax_ptr, tl.max(tl.abs(x)))
        xs = x * inv_s
        if IS_E5M2:
            q = tl.clamp(xs, -57344.0, 57344.0).to(tl.float8e5)
        else:
            q = tl.clamp(xs, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(y_ptr + rm[:, None] * N + rn[None, :], q, mask=mask)
        tl.store(yt_ptr + rn[:, None] * M + rm[None, :], tl.trans(q), mask=tl.trans(mask))

    class _FastFP8LinearFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, w_f8, w_f8_t, x_s, w_s, dy_s, x_amax, dy_amax):
            orig_shape = x.shape
            x_f8, x_f8_t = triton_fp8_cast_transpose(x.reshape(-1, orig_shape[-1]), x_s, torch.float8_e4m3fn, amax_out=x_amax)
            out = torch._scaled_mm(x_f8, w_f8.t(), scale_a=x_s, scale_b=w_s, out_dtype=x.dtype, use_fast_accum=True)
            ctx.save_for_backward(x_f8_t, w_f8_t, x_s, w_s, dy_s, dy_amax)
            ctx.orig_shape = orig_shape
            return out.reshape(*orig_shape[:-1], weight.shape[0])

        @staticmethod
        def backward(ctx, dy):
            x_f8_t, w_f8_t, x_s, w_s, dy_s, dy_amax = ctx.saved_tensors
            dy_f8, dy_f8_t = triton_fp8_cast_transpose(dy.reshape(-1, dy.shape[-1]), dy_s, torch.float8_e5m2, amax_out=dy_amax)
            dx = torch._scaled_mm(dy_f8, w_f8_t.t(), scale_a=dy_s, scale_b=w_s, out_dtype=dy.dtype, use_fast_accum=True)
            dw = torch._scaled_mm(dy_f8_t, x_f8_t.t(), scale_a=dy_s, scale_b=x_s, out_dtype=dy.dtype, use_fast_accum=True)
            return dx.reshape(ctx.orig_shape), dw, None, None, None, None, None, None, None

    # 9. Learnable XSA + Sparse Attention Gate
    @triton.jit
    def _xsa_gate_fwd_kernel(
        y_ptr, v_ptr, alpha_ptr, gate_ptr, out_ptr,
        syt, syh, svt, svh, sgt, sot, soh,
        H_q, GQA_GROUP: tl.constexpr, HAS_XSA: tl.constexpr, HAS_GATE: tl.constexpr,
        D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        t, h = tl.program_id(0), tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        out = tl.load(y_ptr + t * syt + h * syh + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_XSA:
            v = tl.load(v_ptr + t * svt + (h // GQA_GROUP) * svh + offs, mask=mask, other=0.0).to(tl.float32)
            th = 2.0 * tl.sigmoid(2.0 * tl.load(alpha_ptr + h).to(tl.float32)) - 1.0
            out = out - (th * (tl.sum(out * v, axis=0) / tl.maximum(tl.sum(v * v, axis=0), 1e-8))) * v
        if HAS_GATE:
            out = out * (2.0 * tl.sigmoid(tl.load(gate_ptr + t * sgt + h).to(tl.float32)))
        tl.store(out_ptr + t * sot + h * soh + offs, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _xsa_gate_bwd_kernel(
        dout_ptr, y_ptr, v_ptr, alpha_ptr, gate_ptr, dy_ptr, dv_part_ptr, dalpha_part_ptr, dgate_ptr,
        sdot, sdoh, syt, syh, svt, svh, sgt, sdyt, sdyh, sdvpt, sdvph, sdgt,
        T, H_q, GQA_GROUP: tl.constexpr, HAS_XSA: tl.constexpr, HAS_GATE: tl.constexpr,
        NUM_T: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_t, h = tl.program_id(0), tl.program_id(1)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        if HAS_XSA:
            th = 2.0 * tl.sigmoid(2.0 * tl.load(alpha_ptr + h).to(tl.float32)) - 1.0
            dth_da = 1.0 - th * th
        else:
            th = 0.0
            dth_da = 0.0
        da_acc, h_kv = 0.0, h // GQA_GROUP
        for t in range(pid_t, T, NUM_T):
            dout = tl.load(dout_ptr + t * sdot + h * sdoh + offs, mask=mask, other=0.0).to(tl.float32)
            y = tl.load(y_ptr + t * syt + h * syh + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_XSA:
                v = tl.load(v_ptr + t * svt + h_kv * svh + offs, mask=mask, other=0.0).to(tl.float32)
                denom_raw = tl.sum(v * v, axis=0)
                denom = tl.maximum(denom_raw, 1e-8)
                proj = tl.sum(y * v, axis=0) / denom
                y_xsa = y - (th * proj) * v
            else:
                v, proj, denom_raw, denom, y_xsa = tl.zeros([BLOCK_D], dtype=tl.float32), 0.0, 1.0, 1.0, y
            if HAS_GATE:
                sig = tl.sigmoid(tl.load(gate_ptr + t * sgt + h).to(tl.float32))
                g = 2.0 * sig
                tl.store(dgate_ptr + t * sdgt + h, (tl.sum(dout * y_xsa, axis=0) * g * (1.0 - sig)).to(dgate_ptr.dtype.element_ty))
                dy_xsa = dout * g
            else:
                dy_xsa = dout
            if HAS_XSA:
                dy_dot_v = tl.sum(dy_xsa * v, axis=0)
                dy = dy_xsa - (th * (dy_dot_v / denom)) * v
                da_acc += -(dy_dot_v * proj) * dth_da
                dv = -th * (proj * dy_xsa + (dy_dot_v / denom) * y)
                if denom_raw > 1e-8:
                    dv = dv + (2.0 * th * dy_dot_v * proj / denom) * v
                tl.store(dv_part_ptr + t * sdvpt + h * sdvph + offs, dv.to(dv_part_ptr.dtype.element_ty), mask=mask)
            else:
                dy = dy_xsa
            tl.store(dy_ptr + t * sdyt + h * sdyh + offs, dy.to(dy_ptr.dtype.element_ty), mask=mask)
        if HAS_XSA:
            tl.store(dalpha_part_ptr + pid_t * H_q + h, da_acc)

    class _TritonXSAAttnGate(torch.autograd.Function):
        @staticmethod
        def forward(ctx, y: torch.Tensor, v: torch.Tensor, xsa_alpha: torch.Tensor | None, attn_gate: torch.Tensor | None):
            y_c, v_c = _c(y), _c(v)
            T, H_q, D = y_c.shape
            H_kv = v_c.shape[1]
            has_xsa, has_gate = xsa_alpha is not None, attn_gate is not None
            alpha_t = xsa_alpha.contiguous() if has_xsa else y_c
            gate_t = attn_gate.contiguous() if has_gate else y_c
            out = torch.empty_like(y_c)
            if T > 0:
                _xsa_gate_fwd_kernel[(T, H_q)](
                    y_c, v_c, alpha_t, gate_t, out,
                    y_c.stride(0), y_c.stride(1), v_c.stride(0), v_c.stride(1),
                    gate_t.stride(0) if has_gate else 0, out.stride(0), out.stride(1),
                    H_q, GQA_GROUP=H_q // H_kv, HAS_XSA=has_xsa, HAS_GATE=has_gate,
                    D=D, BLOCK_D=triton.next_power_of_2(D),
                )
            ctx.save_for_backward(y_c, v_c, alpha_t if has_xsa else None, gate_t if has_gate else None)
            ctx.has_xsa, ctx.has_gate, ctx.H_kv = has_xsa, has_gate, H_kv
            return out

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            y_c, v_c, alpha_t, gate_t = ctx.saved_tensors
            dout_c = _c(dout)
            T, H_q, D = y_c.shape
            H_kv, has_xsa, has_gate = ctx.H_kv, ctx.has_xsa, ctx.has_gate
            dy = torch.empty_like(y_c)
            dv_part = torch.empty((T, H_q, D), device=y_c.device, dtype=v_c.dtype) if has_xsa else y_c
            num_t = min(max(T, 1), 64)
            dalpha_part = torch.empty((num_t, H_q), device=y_c.device, dtype=torch.float32) if has_xsa else y_c
            dgate = torch.empty((T, H_q), device=y_c.device, dtype=gate_t.dtype) if has_gate else y_c
            if T > 0:
                _xsa_gate_bwd_kernel[(num_t, H_q)](
                    dout_c, y_c, v_c, alpha_t if has_xsa else y_c, gate_t if has_gate else y_c,
                    dy, dv_part, dalpha_part, dgate,
                    dout_c.stride(0), dout_c.stride(1), y_c.stride(0), y_c.stride(1), v_c.stride(0), v_c.stride(1),
                    gate_t.stride(0) if has_gate else 0, dy.stride(0), dy.stride(1),
                    dv_part.stride(0) if has_xsa else 0, dv_part.stride(1) if has_xsa else 0,
                    dgate.stride(0) if has_gate else 0,
                    T, H_q, GQA_GROUP=H_q // H_kv, HAS_XSA=has_xsa, HAS_GATE=has_gate,
                    NUM_T=num_t, D=D, BLOCK_D=triton.next_power_of_2(D),
                )
                dv = dv_part.view(T, H_kv, H_q // H_kv, D).sum(dim=2) if (has_xsa and H_q != H_kv) else (dv_part if has_xsa else None)
                dalpha = dalpha_part.sum(dim=0).to(alpha_t.dtype) if has_xsa else None
            else:
                dv = torch.zeros_like(v_c) if has_xsa else None
                dalpha = torch.zeros_like(alpha_t) if has_xsa else None
                if has_gate:
                    dgate = torch.zeros_like(gate_t)
            return dy, dv, dalpha, dgate if has_gate else None

    # 10. Loom Attention Memory Kernels (MShift+MNorm, MRead, MWrite)
    @triton.jit
    def _loom_shift_norm_fwd_kernel(
        M_ptr, Mp_ptr, sg_ptr, valid_ptr, out_ptr, rstd_ptr, T,
        DK: tl.constexpr, DH: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_H: tl.constexpr,
        USE_SELF_SHIFT: tl.constexpr, eps,
    ):
        t = tl.program_id(0)
        rk, rh = tl.arange(0, BLOCK_K), tl.arange(0, BLOCK_H)
        mask = (rk[:, None] < DK) & (rh[None, :] < DH)
        stride_t = DK * DH
        elem = rk[:, None] * DH + rh[None, :]
        base = t * stride_t + elem
        m = tl.load(M_ptr + base, mask=mask, other=0.0).to(tl.float32)
        if tl.load(valid_ptr + t) != 0:
            if USE_SELF_SHIFT:
                mp = tl.load(M_ptr + (t - 1) * stride_t + elem, mask=mask, other=0.0).to(tl.float32)
            else:
                mp = tl.load(Mp_ptr + base, mask=mask, other=0.0).to(tl.float32)
            g = tl.sigmoid(tl.load(sg_ptr + t * DK + rk, mask=rk < DK, other=0.0).to(tl.float32))[:, None]
            mixed = (1.0 - g) * m + g * mp
        else:
            mixed = m
        rstd = tl.rsqrt(tl.sum(mixed * mixed) / (DK * DH) + eps)
        tl.store(rstd_ptr + t, rstd)
        tl.store(out_ptr + base, (mixed * rstd).to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _loom_shift_norm_bwd_kernel(
        dout_ptr, M_ptr, Mp_ptr, sg_ptr, valid_ptr, rstd_ptr, dM_ptr, dMp_ptr, dsg_ptr, T,
        DK: tl.constexpr, DH: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_H: tl.constexpr,
        USE_SELF_SHIFT: tl.constexpr,
    ):
        t = tl.program_id(0)
        rk, rh = tl.arange(0, BLOCK_K), tl.arange(0, BLOCK_H)
        mask = (rk[:, None] < DK) & (rh[None, :] < DH)
        stride_t = DK * DH
        elem = rk[:, None] * DH + rh[None, :]
        base = t * stride_t + elem
        dout = tl.load(dout_ptr + base, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(M_ptr + base, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + t)
        valid = tl.load(valid_ptr + t)
        if valid != 0:
            if USE_SELF_SHIFT:
                mp = tl.load(M_ptr + (t - 1) * stride_t + elem, mask=mask, other=0.0).to(tl.float32)
            else:
                mp = tl.load(Mp_ptr + base, mask=mask, other=0.0).to(tl.float32)
            g = tl.sigmoid(tl.load(sg_ptr + t * DK + rk, mask=rk < DK, other=0.0).to(tl.float32))
            mixed = (1.0 - g[:, None]) * m + g[:, None] * mp
        else:
            mp, g, mixed = m, tl.zeros([BLOCK_K], dtype=tl.float32), m
        dmixed = (dout - mixed * (tl.sum(dout * mixed) * (rstd * rstd / (DK * DH)))) * rstd
        if valid != 0:
            dm, dmp = dmixed * (1.0 - g[:, None]), dmixed * g[:, None]
            dg = tl.sum(dmixed * (mp - m), axis=1) * g * (1.0 - g)
        else:
            dm, dmp, dg = dmixed, tl.zeros([BLOCK_K, BLOCK_H], dtype=tl.float32), tl.zeros([BLOCK_K], dtype=tl.float32)
        tl.store(dM_ptr + base, dm.to(dM_ptr.dtype.element_ty), mask=mask)
        tl.store(dMp_ptr + base, dmp.to(dMp_ptr.dtype.element_ty), mask=mask)
        tl.store(dsg_ptr + t * DK + rk, dg.to(dsg_ptr.dtype.element_ty), mask=rk < DK)

    class _TritonLoomShiftNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, M: torch.Tensor, M_prev: torch.Tensor | None, sg_logits: torch.Tensor, valid_mask: torch.Tensor, eps: float):
            M_c, use_self = M.contiguous(), M_prev is None
            Mp_c = M_c if use_self else M_prev.contiguous()
            sg_c, valid_u8 = sg_logits.contiguous(), valid_mask.to(torch.uint8).contiguous()
            T, DK, DH = M_c.shape
            out = torch.empty_like(M_c)
            rstd = torch.empty((T,), device=M_c.device, dtype=torch.float32)
            if T > 0:
                _loom_shift_norm_fwd_kernel[(T,)](
                    M_c, Mp_c, sg_c, valid_u8, out, rstd, T,
                    DK=DK, DH=DH, BLOCK_K=triton.next_power_of_2(DK), BLOCK_H=triton.next_power_of_2(DH),
                    USE_SELF_SHIFT=use_self, eps=eps, num_warps=4,
                )
            ctx.save_for_backward(M_c, None if use_self else Mp_c, sg_c, valid_u8, rstd)
            ctx.use_self = use_self
            return out

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            M_c, Mp_c, sg_c, valid_u8, rstd = ctx.saved_tensors
            use_self, dout_c = ctx.use_self, dout.contiguous()
            T, DK, DH = M_c.shape
            dM, dMp, dsg = torch.empty_like(M_c), torch.empty_like(M_c), torch.empty_like(sg_c)
            if T > 0:
                _loom_shift_norm_bwd_kernel[(T,)](
                    dout_c, M_c, M_c if use_self else Mp_c, sg_c, valid_u8, rstd, dM, dMp, dsg, T,
                    DK=DK, DH=DH, BLOCK_K=triton.next_power_of_2(DK), BLOCK_H=triton.next_power_of_2(DH),
                    USE_SELF_SHIFT=use_self, num_warps=4,
                )
                if use_self and T > 1:
                    # In self-shift mode, M[t-1] came from M itself so fold shifted grads back into dM[:-1].
                    dM[:-1].add_(dMp[1:])
            return dM, None if use_self else dMp, dsg, None, None

    @triton.jit
    def _loom_bmm_fwd_kernel(
        A_ptr, B_ptr, M_in_ptr, C_ptr,
        M_DIM: tl.constexpr, K_DIM: tl.constexpr, N_DIM: tl.constexpr,
        BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr, ACC_M: tl.constexpr,
    ):
        t = tl.program_id(0)
        rm, rk, rn = tl.arange(0, BM), tl.arange(0, BK), tl.arange(0, BN)
        a = tl.load(A_ptr + t * (M_DIM * K_DIM) + rm[:, None] * K_DIM + rk[None, :], mask=(rm[:, None] < M_DIM) & (rk[None, :] < K_DIM), other=0.0)
        b = tl.load(B_ptr + t * (K_DIM * N_DIM) + rk[:, None] * N_DIM + rn[None, :], mask=(rk[:, None] < K_DIM) & (rn[None, :] < N_DIM), other=0.0)
        acc = tl.dot(a, b, out_dtype=tl.float32)
        c_mask = (rm[:, None] < M_DIM) & (rn[None, :] < N_DIM)
        c_off = t * (M_DIM * N_DIM) + rm[:, None] * N_DIM + rn[None, :]
        if ACC_M:
            acc = acc + tl.load(M_in_ptr + c_off, mask=c_mask, other=0.0).to(tl.float32)
        tl.store(C_ptr + c_off, acc.to(C_ptr.dtype.element_ty), mask=c_mask)

    @triton.jit
    def _loom_bmm_bwd_kernel(
        dC_ptr, A_ptr, B_ptr, dA_ptr, dB_ptr,
        M_DIM: tl.constexpr, K_DIM: tl.constexpr, N_DIM: tl.constexpr,
        BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
    ):
        t = tl.program_id(0)
        rm, rk, rn = tl.arange(0, BM), tl.arange(0, BK), tl.arange(0, BN)
        a_off, b_off, c_off = t * (M_DIM * K_DIM) + rm[:, None] * K_DIM + rk[None, :], t * (K_DIM * N_DIM) + rk[:, None] * N_DIM + rn[None, :], t * (M_DIM * N_DIM) + rm[:, None] * N_DIM + rn[None, :]
        a_m, b_m, c_m = (rm[:, None] < M_DIM) & (rk[None, :] < K_DIM), (rk[:, None] < K_DIM) & (rn[None, :] < N_DIM), (rm[:, None] < M_DIM) & (rn[None, :] < N_DIM)
        dc = tl.load(dC_ptr + c_off, mask=c_m, other=0.0)
        a = tl.load(A_ptr + a_off, mask=a_m, other=0.0)
        b = tl.load(B_ptr + b_off, mask=b_m, other=0.0)
        tl.store(dA_ptr + a_off, tl.dot(dc, tl.trans(b), out_dtype=tl.float32).to(dA_ptr.dtype.element_ty), mask=a_m)
        tl.store(dB_ptr + b_off, tl.dot(tl.trans(a), dc, out_dtype=tl.float32).to(dB_ptr.dtype.element_ty), mask=b_m)

    def _bmm_blocks(m: int, k: int, n: int) -> tuple[int, int, int]:
        return max(16, triton.next_power_of_2(m)), max(16, triton.next_power_of_2(k)), max(16, triton.next_power_of_2(n))

    class _TritonLoomRead(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q_eff: torch.Tensor, M_tilde: torch.Tensor):
            m_c = M_tilde.contiguous()
            q_c = q_eff.to(m_c.dtype).contiguous()
            T, M_DIM, K_DIM = q_c.shape
            N_DIM = m_c.shape[2]
            out = torch.empty((T, M_DIM, N_DIM), device=q_c.device, dtype=q_c.dtype)
            if T > 0:
                BM, BK, BN = _bmm_blocks(M_DIM, K_DIM, N_DIM)
                _loom_bmm_fwd_kernel[(T,)](q_c, m_c, out, out, M_DIM=M_DIM, K_DIM=K_DIM, N_DIM=N_DIM, BM=BM, BK=BK, BN=BN, ACC_M=False, num_warps=4)
            ctx.save_for_backward(q_c, m_c)
            ctx.q_dtype = q_eff.dtype
            return out

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            q_c, m_c = ctx.saved_tensors
            dout_c = dout.to(q_c.dtype).contiguous()
            T, M_DIM, K_DIM = q_c.shape
            N_DIM = m_c.shape[2]
            dq, dm = torch.empty_like(q_c), torch.empty_like(m_c)
            if T > 0:
                BM, BK, BN = _bmm_blocks(M_DIM, K_DIM, N_DIM)
                _loom_bmm_bwd_kernel[(T,)](dout_c, q_c, m_c, dq, dm, M_DIM=M_DIM, K_DIM=K_DIM, N_DIM=N_DIM, BM=BM, BK=BK, BN=BN, num_warps=4)
            return dq.to(ctx.q_dtype), dm

    class _TritonLoomWrite(torch.autograd.Function):
        @staticmethod
        def forward(ctx, M: torch.Tensor | None, write_keys_t: torch.Tensor, gated_content: torch.Tensor):
            target_dtype = M.dtype if M is not None else write_keys_t.dtype
            wk_c, gc_c = write_keys_t.to(target_dtype).contiguous(), gated_content.to(target_dtype).contiguous()
            T, M_DIM, K_DIM = wk_c.shape
            N_DIM = gc_c.shape[2]
            has_M = M is not None
            M_in = M.contiguous() if has_M else wk_c
            out = torch.empty((T, M_DIM, N_DIM), device=wk_c.device, dtype=target_dtype)
            if T > 0:
                BM, BK, BN = _bmm_blocks(M_DIM, K_DIM, N_DIM)
                _loom_bmm_fwd_kernel[(T,)](wk_c, gc_c, M_in, out, M_DIM=M_DIM, K_DIM=K_DIM, N_DIM=N_DIM, BM=BM, BK=BK, BN=BN, ACC_M=has_M, num_warps=4)
            ctx.save_for_backward(wk_c, gc_c)
            ctx.has_M, ctx.wk_dtype, ctx.gc_dtype = has_M, write_keys_t.dtype, gated_content.dtype
            return out

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            wk_c, gc_c = ctx.saved_tensors
            dout_c = dout.to(wk_c.dtype).contiguous()
            T, M_DIM, K_DIM = wk_c.shape
            N_DIM = gc_c.shape[2]
            dwk, dgc = torch.empty_like(wk_c), torch.empty_like(gc_c)
            if T > 0:
                BM, BK, BN = _bmm_blocks(M_DIM, K_DIM, N_DIM)
                _loom_bmm_bwd_kernel[(T,)](dout_c, wk_c, gc_c, dwk, dgc, M_DIM=M_DIM, K_DIM=K_DIM, N_DIM=N_DIM, BM=BM, BK=BK, BN=BN, num_warps=4)
            return dout_c if ctx.has_M else None, dwk.to(ctx.wk_dtype), dgc.to(ctx.gc_dtype)

    # 11. MoE Weighted Unpermute-Combine (Zero-Atomic Fwd + Bwd)
    @triton.jit
    def _moe_combine_fwd_kernel(exp_ptr, inv_ptr, w_ptr, out_ptr, set_, sot, D: tl.constexpr, K: tl.constexpr, BLOCK_D: tl.constexpr):
        t = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k in tl.static_range(K):
            row = tl.load(inv_ptr + t * K + k)
            w = tl.load(w_ptr + t * K + k).to(tl.float32)
            acc += w * tl.load(exp_ptr + row * set_ + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + t * sot + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _moe_combine_bwd_kernel(dout_ptr, exp_ptr, inv_ptr, w_ptr, dexp_ptr, dw_ptr, sdot, set_, sdet, D: tl.constexpr, K: tl.constexpr, BLOCK_D: tl.constexpr):
        t = tl.program_id(0)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        dout = tl.load(dout_ptr + t * sdot + offs, mask=mask, other=0.0).to(tl.float32)
        for k in tl.static_range(K):
            row = tl.load(inv_ptr + t * K + k)
            w = tl.load(w_ptr + t * K + k).to(tl.float32)
            val = tl.load(exp_ptr + row * set_ + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(dw_ptr + t * K + k, tl.sum(dout * val, axis=0).to(dw_ptr.dtype.element_ty))
            tl.store(dexp_ptr + row * sdet + offs, (w * dout).to(dexp_ptr.dtype.element_ty), mask=mask)

    class _TritonMoECombine(torch.autograd.Function):
        @staticmethod
        def forward(ctx, expert_out: torch.Tensor, inv_perm: torch.Tensor, weights: torch.Tensor):
            exp_c, inv_c, w_c = expert_out.contiguous(), inv_perm.to(torch.int64).contiguous(), weights.contiguous()
            T, K = inv_c.shape
            D = exp_c.shape[1]
            out = torch.empty((T, D), device=exp_c.device, dtype=exp_c.dtype)
            if T > 0:
                _moe_combine_fwd_kernel[(T,)](
                    exp_c, inv_c, w_c, out, exp_c.stride(0), out.stride(0),
                    D=D, K=K, BLOCK_D=triton.next_power_of_2(D), num_warps=4,
                )
            ctx.save_for_backward(exp_c, inv_c, w_c)
            return out

        @staticmethod
        def backward(ctx, dout: torch.Tensor):
            exp_c, inv_c, w_c = ctx.saved_tensors
            dout_c = dout.contiguous()
            T, K = inv_c.shape
            D = exp_c.shape[1]
            dexp, dw = torch.empty_like(exp_c), torch.empty_like(w_c)
            if T > 0:
                _moe_combine_bwd_kernel[(T,)](
                    dout_c, exp_c, inv_c, w_c, dexp, dw,
                    dout_c.stride(0), exp_c.stride(0), dexp.stride(0),
                    D=D, K=K, BLOCK_D=triton.next_power_of_2(D), num_warps=4,
                )
            return dexp, None, dw


# ---------------------------------------------------------------------------
# Public API (Triton on CUDA; pure-PyTorch fallbacks on CPU / MPS / ROCm)
# ---------------------------------------------------------------------------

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


def triton_fp4_linear(
    x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, group_size: int = 64
) -> torch.Tensor:
    if _use_triton(x):
        return _TritonFP4Linear.apply(x, qweight, scales, group_size)
    return F.linear(x, dequantize_fp4(qweight, scales, group_size, dtype=x.dtype))


def triton_fp8_linear(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    if _use_triton(x):
        return _TritonFP8Linear.apply(x, qweight, scales)
    return F.linear(x, dequantize_fp8(qweight, scales, dtype=x.dtype))


def triton_paged_attention(
    q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    block_tables: torch.Tensor, context_lens: torch.Tensor,
    scale: float, window_size: int = -1, softcap: float = 0.0,
) -> torch.Tensor:
    if _use_triton(q):
        q, k_cache, v_cache = _c(q), _c(k_cache), _c(v_cache)
        block_tables, context_lens = block_tables.contiguous(), context_lens.contiguous()
        B, H_q, D = q.shape
        _, block_size, H_kv, _ = k_cache.shape
        out = torch.empty_like(q)
        if B > 0:
            _paged_attention_kernel[(B, H_q)](
                q, k_cache, v_cache, block_tables, context_lens, out,
                q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                block_tables.stride(0), out.stride(0), out.stride(1),
                scale, window_size, softcap,
                GQA_GROUP=H_q // H_kv, BLOCK_SIZE=block_size, BLOCK_N=triton.next_power_of_2(block_size),
                D=D, BLOCK_D=triton.next_power_of_2(D), HAS_WINDOW=window_size > 0, HAS_SOFTCAP=softcap > 0.0,
            )
        return out

    B, H_q, _ = q.shape
    _, block_size, H_kv, _ = k_cache.shape
    gqa = H_q // H_kv
    out = torch.zeros_like(q)
    for b in range(B):
        cl = int(context_lens[b].item())
        if cl <= 0:
            continue
        start = max(0, cl - window_size) if window_size > 0 else 0
        pos = torch.arange(start, cl, device=q.device, dtype=torch.int64)
        blks, offs = block_tables[b, pos // block_size].to(torch.int64), pos % block_size
        kb = k_cache[blks, offs].float().repeat_interleave(gqa, dim=1)
        vb = v_cache[blks, offs].float().repeat_interleave(gqa, dim=1)
        scores = torch.einsum("hd,shd->hs", q[b].float(), kb) * scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)
        out[b] = torch.einsum("hs,shd->hd", torch.softmax(scores, dim=-1), vb).to(q.dtype)
    return out


def triton_fp8_cast_transpose(
    x: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    amax_out: torch.Tensor | None = None,
    y_out: torch.Tensor | None = None,
    yt_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x.shape
    if _use_triton(x):
        y = y_out if y_out is not None else torch.empty((M, N), device=x.device, dtype=dtype)
        yt = yt_out if yt_out is not None else torch.empty((N, M), device=x.device, dtype=dtype)
        _fp8_cast_transpose_amax_kernel[(triton.cdiv(M, 128), triton.cdiv(N, 64))](
            x, y, yt, scale, amax_out if amax_out is not None else scale,
            M, N, x.stride(0), x.stride(1),
            IS_E5M2=(dtype == torch.float8_e5m2), RECORD_AMAX=(amax_out is not None),
            BLOCK_M=128, BLOCK_N=64, num_warps=4,
        )
        return y, yt

    xf = x.float()
    if amax_out is not None and xf.numel() > 0:
        amax_out.copy_(torch.maximum(amax_out, xf.abs().amax()))
    limit = _FP8_E5M2_MAX if dtype == torch.float8_e5m2 else _FP8_E4M3_MAX
    q = (xf / scale.float()).clamp(-limit, limit).to(dtype)
    y = y_out.copy_(q) if y_out is not None else q.contiguous()
    yt = yt_out.copy_(q.t()) if yt_out is not None else q.t().contiguous()
    return y, yt


class FastFP8Linear(torch.nn.Module):
    """Delayed-scaling FP8 training linear with cached FP8 weights and fallback to dense linear."""

    def __init__(self, in_features: int, out_features: int, weight: torch.nn.Parameter) -> None:
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight, self.bias = weight, None
        dev = weight.device
        self.register_buffer("x_s", torch.tensor(1.0 / _FP8_E4M3_MAX, device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("w_s", torch.tensor(1.0 / _FP8_E4M3_MAX, device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("dy_s", torch.tensor(1.0 / _FP8_E5M2_MAX, device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("x_amax", torch.zeros((), device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("dy_amax", torch.zeros((), device=dev, dtype=torch.float32), persistent=False)
        self.register_buffer("w_f8", torch.empty((out_features, in_features), device=dev, dtype=torch.float8_e4m3fn), persistent=False)
        self.register_buffer("w_f8_t", torch.empty((in_features, out_features), device=dev, dtype=torch.float8_e4m3fn), persistent=False)
        self.refresh_fp8_state(init=True)

    @torch.no_grad()
    def refresh_fp8_state(self, init: bool = False) -> None:
        # Refresh cached E4M3 weights and update delayed activation/grad scales from recorded amax.
        self.w_s.copy_(self.weight.detach().abs().amax().float().clamp_min(1e-12) / _FP8_E4M3_MAX)
        triton_fp8_cast_transpose(self.weight.detach(), self.w_s, torch.float8_e4m3fn, y_out=self.w_f8, yt_out=self.w_f8_t)
        if not init:
            self.x_s.copy_(torch.where(self.x_amax > 0, (self.x_amax * 1.1) / _FP8_E4M3_MAX, self.x_s).clamp_min(1e-12))
            self.dy_s.copy_(torch.where(self.dy_amax > 0, (self.dy_amax * 1.1) / _FP8_E5M2_MAX, self.dy_s).clamp_min(1e-12))
            self.x_amax.zero_()
            self.dy_amax.zero_()

    @torch.compiler.disable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _use_triton(x) and x.dtype in (torch.bfloat16, torch.float16) and x.reshape(-1, self.in_features).shape[0] % 16 == 0:
            return _FastFP8LinearFn.apply(
                x, self.weight, self.w_f8, self.w_f8_t, self.x_s, self.w_s, self.dy_s, self.x_amax, self.dy_amax
            )
        return F.linear(x, self.weight.to(x.dtype))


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
