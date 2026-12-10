"""
Zero-dependency Hopper (SM89/SM90+) rowwise FP8 Triton + torch._scaled_mm kernels
for VisionTransformer training and fp8_scout inference.

Design (empirically selected on H100 SXM, ViT-L/16, N=280,320 packed tokens):
  - Forward & checkpoint recompute: rowwise E4M3 torch._scaled_mm with
    use_fast_accum=True + fused bf16 bias + fused Triton LN->FP8 and GELU->FP8
    (1.51-1.53x faster than BF16 F.linear, cosine >= 0.9985).
  - Backward dgrad (dX = dY @ W): rowwise E4M3 torch._scaled_mm with
    use_fast_accum=True + fused GELU-bwd->(g_bf16, dy1_bf16, dy1_fp8)
    (1.52x faster GEMM, cosine >= 0.9992).
  - Backward wgrad (dW = dY.T @ X): exact BF16 torch.mm (1.67x faster than FP8
    wgrad by avoiding physical [280320, 4096] transpose copy, AND gives exact BF16
    weight gradients for training stability).
  - All ops registered via torch.library.custom_op + register_fake + register_autograd
    so per-branch torch.compile produces 0 Dynamo graph breaks.
"""

import torch
import triton
import triton.language as tl

from .triton_kernels import _fast_ln_bwd_impl

_INV_SQRT2 = 0.7071067811865476
_INV_SQRT2PI = 0.3989422804014327


# ============================================================================
# 1. Core Triton FP8 Quantization & Fused Activation Kernels
# ============================================================================
@triton.jit
def _quant_rowwise_fp8_kernel(
    X_ptr, X8_ptr, S_ptr,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    mask = mask_n[:, None] & mask_d[None, :]
    ptrs = offs_n.to(tl.int64)[:, None] * D + offs_d[None, :]

    x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
    scale = amax * (1.0 / 448.0)
    inv_scale = 448.0 / amax
    xq = tl.clamp(x * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(X8_ptr + ptrs, xq, mask=mask)
    tl.store(S_ptr + offs_n, scale, mask=mask_n)


@triton.jit
def _ln_quant_fp8_kernel(
    X_ptr, W_ptr, B_ptr,
    Y8_ptr, S_ptr, Y_BF16_ptr, MEAN_ptr, RSTD_ptr,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    eps,
    HAS_BIAS: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    WRITE_STATS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused LayerNorm -> rowwise FP8 (optionally also writing bf16 output + mean/rstd)."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    mask = mask_n[:, None] & mask_d[None, :]
    ptrs = offs_n.to(tl.int64)[:, None] * D + offs_d[None, :]

    x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) / D
    diff = tl.where(mask_d[None, :], x - mean[:, None], 0.0)
    rstd = tl.rsqrt(tl.sum(diff * diff, axis=1) / D + eps)
    w = tl.load(W_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    y = diff * rstd[:, None] * w[None, :]
    if HAS_BIAS:
        b = tl.load(B_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        y = y + b[None, :]

    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-12)
    scale = amax * (1.0 / 448.0)
    inv_scale = 448.0 / amax
    yq = tl.clamp(y * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)

    tl.store(Y8_ptr + ptrs, yq, mask=mask)
    tl.store(S_ptr + offs_n, scale, mask=mask_n)
    if WRITE_BF16:
        tl.store(Y_BF16_ptr + ptrs, y.to(tl.bfloat16), mask=mask)
    if WRITE_STATS:
        tl.store(MEAN_ptr + offs_n, mean, mask=mask_n)
        tl.store(RSTD_ptr + offs_n, rstd, mask=mask_n)


@triton.jit
def _gelu_quant_fp8_kernel(
    X_ptr, X8_ptr, S_ptr,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused exact GELU -> rowwise FP8 (never materializes bf16 GELU output)."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    mask = mask_n[:, None] & mask_d[None, :]
    ptrs = offs_n.to(tl.int64)[:, None] * D + offs_d[None, :]

    x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    y = 0.5 * x * (1.0 + tl.extra.cuda.libdevice.erf(x * 0.7071067811865476))
    amax = tl.maximum(tl.max(tl.abs(y), axis=1), 1e-12)
    scale = amax * (1.0 / 448.0)
    inv_scale = 448.0 / amax
    yq = tl.clamp(y * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    tl.store(X8_ptr + ptrs, yq, mask=mask)
    tl.store(S_ptr + offs_n, scale, mask=mask_n)


@triton.jit
def _gelu_bwd_recompute_fp8_kernel(
    X_ptr, DG_ptr, G_BF16_ptr, DY1_BF16_ptr, DY1_FP8_ptr, S_DY1_ptr,
    N,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass GELU backward + GELU recompute (for exact BF16 fc2 wgrad) + FP8 quant (for fc1 dgrad)."""
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    mask = mask_n[:, None] & mask_d[None, :]
    ptrs = offs_n.to(tl.int64)[:, None] * D + offs_d[None, :]

    x = tl.load(X_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    dg = tl.load(DG_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)

    cdf = 0.5 * (1.0 + tl.extra.cuda.libdevice.erf(x * 0.7071067811865476))
    g = x * cdf
    pdf = 0.3989422804014327 * tl.exp(-0.5 * x * x)
    dy1 = dg * (cdf + x * pdf)

    amax = tl.maximum(tl.max(tl.abs(dy1), axis=1), 1e-12)
    scale = amax * (1.0 / 448.0)
    inv_scale = 448.0 / amax
    dy1_q = tl.clamp(dy1 * inv_scale[:, None], -448.0, 448.0).to(tl.float8e4nv)

    tl.store(G_BF16_ptr + ptrs, g.to(tl.bfloat16), mask=mask)
    tl.store(DY1_BF16_ptr + ptrs, dy1.to(tl.bfloat16), mask=mask)
    tl.store(DY1_FP8_ptr + ptrs, dy1_q, mask=mask)
    tl.store(S_DY1_ptr + offs_n, scale, mask=mask_n)


def triton_quant_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast Triton rowwise E4M3 quantization: x [..., D] -> (x8 [N, D] fp8, s [N, 1] fp32)."""
    x2 = x.contiguous()
    D = x2.shape[-1]
    N = x2.numel() // D
    x8 = torch.empty((N, D), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((N, 1), dtype=torch.float32, device=x.device)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_N = 8 if BLOCK_D <= 1024 else 2
    nw = 4 if BLOCK_D <= 1024 else 8
    _quant_rowwise_fp8_kernel[(triton.cdiv(N, BLOCK_N),)](
        x2, x8, s, N, D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N, num_warps=nw,
    )
    return x8, s


def _ln_quant_fp8_raw(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, eps: float,
                      write_bf16: bool, write_stats: bool):
    x2 = x.contiguous()
    D = x2.shape[-1]
    N = x2.numel() // D
    has_bias = b is not None
    w_c = w.contiguous()
    b_c = b.contiguous() if has_bias else w_c
    y8 = torch.empty((N, D), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((N, 1), dtype=torch.float32, device=x.device)
    y_bf16 = torch.empty((N, D), dtype=torch.bfloat16, device=x.device) if write_bf16 else y8
    mean = torch.empty((N,), dtype=torch.float32, device=x.device) if write_stats else s
    rstd = torch.empty((N,), dtype=torch.float32, device=x.device) if write_stats else s
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_N = 4 if BLOCK_D <= 1024 else 2
    _ln_quant_fp8_kernel[(triton.cdiv(N, BLOCK_N),)](
        x2, w_c, b_c, y8, s, y_bf16, mean, rstd,
        N, D=D, BLOCK_D=BLOCK_D, eps=float(eps),
        HAS_BIAS=has_bias, WRITE_BF16=write_bf16, WRITE_STATS=write_stats,
        BLOCK_N=BLOCK_N, num_warps=4,
    )
    return y8, s, (y_bf16 if write_bf16 else None), (mean if write_stats else None), (rstd if write_stats else None)


def _gelu_quant_fp8_raw(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x2 = x.contiguous()
    D = x2.shape[-1]
    N = x2.numel() // D
    x8 = torch.empty((N, D), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((N, 1), dtype=torch.float32, device=x.device)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_N = 8 if BLOCK_D <= 1024 else 2
    nw = 4 if BLOCK_D <= 1024 else 8
    _gelu_quant_fp8_kernel[(triton.cdiv(N, BLOCK_N),)](
        x2, x8, s, N, D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N, num_warps=nw,
    )
    return x8, s


# ============================================================================
# 2. Fast fp8_scout Inference Ops (no_grad, torch.compile-friendly custom_ops)
# ============================================================================
@torch.library.custom_op("dinov2::fp8_scout_linear", mutates_args=())
def fp8_scout_linear_op(
    x: torch.Tensor,
    w8: torch.Tensor,
    s_w: torch.Tensor,
    bias_bf16: torch.Tensor | None,
) -> torch.Tensor:
    K = x.shape[-1]
    x8, s_x = triton_quant_rowwise_fp8(x.reshape(-1, K))
    y = torch._scaled_mm(
        x8, w8.t(), s_x, s_w,
        bias=bias_bf16, out_dtype=torch.bfloat16, use_fast_accum=True,
    )
    return y.reshape(*x.shape[:-1], w8.shape[0])


@fp8_scout_linear_op.register_fake
def _fp8_scout_linear_fake(x, w8, s_w, bias_bf16):
    return torch.empty((*x.shape[:-1], w8.shape[0]), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("dinov2::fp8_scout_ln_linear", mutates_args=())
def fp8_scout_ln_linear_op(
    x: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor | None,
    eps: float,
    w8: torch.Tensor,
    s_w: torch.Tensor,
    bias_bf16: torch.Tensor | None,
) -> torch.Tensor:
    x8, s_x, _, _, _ = _ln_quant_fp8_raw(x, ln_w, ln_b, eps, write_bf16=False, write_stats=False)
    y = torch._scaled_mm(
        x8, w8.t(), s_x, s_w,
        bias=bias_bf16, out_dtype=torch.bfloat16, use_fast_accum=True,
    )
    return y.reshape(*x.shape[:-1], w8.shape[0])


@fp8_scout_ln_linear_op.register_fake
def _fp8_scout_ln_linear_fake(x, ln_w, ln_b, eps, w8, s_w, bias_bf16):
    return torch.empty((*x.shape[:-1], w8.shape[0]), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("dinov2::fp8_scout_ln_mlp", mutates_args=())
def fp8_scout_ln_mlp_op(
    x: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor | None,
    eps: float,
    w1_8: torch.Tensor,
    sw1: torch.Tensor,
    b1_bf16: torch.Tensor | None,
    w2_8: torch.Tensor,
    sw2: torch.Tensor,
    b2_bf16: torch.Tensor | None,
) -> torch.Tensor:
    x8, s_x, _, _, _ = _ln_quant_fp8_raw(x, ln_w, ln_b, eps, write_bf16=False, write_stats=False)
    h = torch._scaled_mm(
        x8, w1_8.t(), s_x, sw1,
        bias=b1_bf16, out_dtype=torch.bfloat16, use_fast_accum=True,
    )
    g8, s_g = _gelu_quant_fp8_raw(h)
    y = torch._scaled_mm(
        g8, w2_8.t(), s_g, sw2,
        bias=b2_bf16, out_dtype=torch.bfloat16, use_fast_accum=True,
    )
    return y.reshape(*x.shape[:-1], w2_8.shape[0])


@fp8_scout_ln_mlp_op.register_fake
def _fp8_scout_ln_mlp_fake(x, ln_w, ln_b, eps, w1_8, sw1, b1_bf16, w2_8, sw2, b2_bf16):
    return torch.empty((*x.shape[:-1], w2_8.shape[0]), dtype=torch.bfloat16, device=x.device)


# ============================================================================
# 3. FP8 Training Custom Ops (Rowwise E4M3 Fwd & dgrad + Exact BF16 wgrad)
# ============================================================================
# 3a. Standalone FP8 Linear (used for Attention output proj)
@torch.library.custom_op("dinov2::fp8_train_linear_fwd", mutates_args=())
def _fp8_train_linear_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    K = x.shape[-1]
    x2 = x.reshape(-1, K)
    x8, s_x = triton_quant_rowwise_fp8(x2)
    w8, s_w = triton_quant_rowwise_fp8(weight)
    b_bf16 = bias.to(torch.bfloat16) if bias is not None else None
    y = torch._scaled_mm(
        x8, w8.t(), s_x, s_w.t().contiguous(),
        bias=b_bf16, out_dtype=torch.bfloat16, use_fast_accum=True,
    )
    return y.reshape(*x.shape[:-1], weight.shape[0])


@_fp8_train_linear_fwd_op.register_fake
def _fp8_train_linear_fwd_fake(x, weight, bias):
    return torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("dinov2::fp8_train_linear_bwd", mutates_args=())
def _fp8_train_linear_bwd_op(
    dout: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    K = x.shape[-1]
    N_out = weight.shape[0]
    dy2 = dout.reshape(-1, N_out).to(torch.bfloat16).contiguous()
    x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()

    # FP8 rowwise dgrad: dX = dY @ W
    dy8, s_dy = triton_quant_rowwise_fp8(dy2)
    wt8, s_wt = triton_quant_rowwise_fp8(weight.t().contiguous())
    dx = torch._scaled_mm(
        dy8, wt8.t(), s_dy, s_wt.t().contiguous(),
        out_dtype=torch.bfloat16, use_fast_accum=True,
    )

    # Exact BF16 wgrad: dW = dY.T @ X
    dw = torch.mm(dy2.t(), x2).to(weight.dtype)
    db = dy2.sum(dim=0, dtype=torch.float32).to(weight.dtype) if has_bias else torch.empty((0,), dtype=weight.dtype, device=x.device)
    return dx.reshape(x.shape).to(x.dtype), dw, db


@_fp8_train_linear_bwd_op.register_fake
def _fp8_train_linear_bwd_fake(dout, x, weight, has_bias):
    db = torch.empty((weight.shape[0],), dtype=weight.dtype, device=x.device) if has_bias else torch.empty((0,), dtype=weight.dtype, device=x.device)
    return torch.empty_like(x), torch.empty_like(weight), db


def _fp8_train_linear_setup_ctx(ctx, inputs, output):
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None


def _fp8_train_linear_backward(ctx, dout):
    x, weight = ctx.saved_tensors
    dx, dw, db = _fp8_train_linear_bwd_op(dout, x, weight, ctx.has_bias)
    return dx, dw, (db if ctx.has_bias else None)


_fp8_train_linear_fwd_op.register_autograd(
    _fp8_train_linear_backward, setup_context=_fp8_train_linear_setup_ctx
)


def fp8_train_linear(x: torch.Tensor, linear: torch.nn.Linear) -> torch.Tensor:
    return _fp8_train_linear_fwd_op(x, linear.weight, linear.bias)


# 3b. Fused LN + FP8 Linear (used for norm1 + qkv)
@torch.library.custom_op("dinov2::fp8_train_ln_linear_fwd", mutates_args=())
def _fp8_train_ln_linear_fwd_op(
    x: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor | None,
    eps: float,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x8, s_x, x_bf16, mean, rstd = _ln_quant_fp8_raw(x, ln_w, ln_b, eps, write_bf16=True, write_stats=True)
    w8, s_w = triton_quant_rowwise_fp8(weight)
    b_bf16 = bias.to(torch.bfloat16) if bias is not None else None
    y = torch._scaled_mm(
        x8, w8.t(), s_x, s_w.t().contiguous(),
        bias=b_bf16, out_dtype=torch.bfloat16, use_fast_accum=True,
    )
    return y.reshape(*x.shape[:-1], weight.shape[0]), x_bf16, mean, rstd


@_fp8_train_ln_linear_fwd_op.register_fake
def _fp8_train_ln_linear_fwd_fake(x, ln_w, ln_b, eps, weight, bias):
    D = x.shape[-1]
    N = x.numel() // D
    return (
        torch.empty((*x.shape[:-1], weight.shape[0]), dtype=torch.bfloat16, device=x.device),
        torch.empty((N, D), dtype=torch.bfloat16, device=x.device),
        torch.empty((N,), dtype=torch.float32, device=x.device),
        torch.empty((N,), dtype=torch.float32, device=x.device),
    )


@torch.library.custom_op("dinov2::fp8_train_ln_linear_bwd", mutates_args=())
def _fp8_train_ln_linear_bwd_op(
    dout: torch.Tensor,
    x: torch.Tensor,
    x_bf16: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    ln_w: torch.Tensor,
    weight: torch.Tensor,
    has_ln_bias: bool,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N_out = weight.shape[0]
    dy2 = dout.reshape(-1, N_out).to(torch.bfloat16).contiguous()

    # FP8 rowwise dgrad: d_xnorm = dY @ W
    dy8, s_dy = triton_quant_rowwise_fp8(dy2)
    wt8, s_wt = triton_quant_rowwise_fp8(weight.t().contiguous())
    d_xnorm = torch._scaled_mm(
        dy8, wt8.t(), s_dy, s_wt.t().contiguous(),
        out_dtype=torch.bfloat16, use_fast_accum=True,
    )

    # Exact BF16 wgrad: dW = dY.T @ x_bf16
    dw = torch.mm(dy2.t(), x_bf16).to(weight.dtype)
    db = dy2.sum(dim=0, dtype=torch.float32).to(weight.dtype) if has_bias else torch.empty((0,), dtype=weight.dtype, device=x.device)

    # 2-stage split-R Triton LN backward
    dx, d_lnw, d_lnb = _fast_ln_bwd_impl(d_xnorm.view(x.shape), x, ln_w, mean, rstd, has_ln_bias)
    return dx, d_lnw, d_lnb, dw, db


@_fp8_train_ln_linear_bwd_op.register_fake
def _fp8_train_ln_linear_bwd_fake(dout, x, x_bf16, mean, rstd, ln_w, weight, has_ln_bias, has_bias):
    d_lnb = torch.empty_like(ln_w) if has_ln_bias else torch.empty((0,), dtype=ln_w.dtype, device=x.device)
    db = torch.empty((weight.shape[0],), dtype=weight.dtype, device=x.device) if has_bias else torch.empty((0,), dtype=weight.dtype, device=x.device)
    return torch.empty(x.shape, dtype=x.dtype, device=x.device), torch.empty_like(ln_w), d_lnb, torch.empty_like(weight), db


def _fp8_train_ln_linear_setup_ctx(ctx, inputs, output):
    x, ln_w, ln_b, eps, weight, bias = inputs
    _, x_bf16, mean, rstd = output
    ctx.save_for_backward(x, x_bf16, mean, rstd, ln_w, weight)
    ctx.has_ln_bias = ln_b is not None
    ctx.has_bias = bias is not None


def _fp8_train_ln_linear_backward(ctx, dout, d_xbf16, d_mean, d_rstd):
    x, x_bf16, mean, rstd, ln_w, weight = ctx.saved_tensors
    dx, d_lnw, d_lnb, dw, db = _fp8_train_ln_linear_bwd_op(
        dout, x, x_bf16, mean, rstd, ln_w, weight, ctx.has_ln_bias, ctx.has_bias
    )
    return dx, d_lnw, (d_lnb if ctx.has_ln_bias else None), None, dw, (db if ctx.has_bias else None)


_fp8_train_ln_linear_fwd_op.register_autograd(
    _fp8_train_ln_linear_backward, setup_context=_fp8_train_ln_linear_setup_ctx
)


def fp8_train_ln_linear(x: torch.Tensor, ln_mod: torch.nn.LayerNorm, linear: torch.nn.Linear) -> torch.Tensor:
    y, _, _, _ = _fp8_train_ln_linear_fwd_op(
        x, ln_mod.weight, ln_mod.bias, float(ln_mod.eps), linear.weight, linear.bias
    )
    return y


# 3c. Fused LN + FP8 Mlp (norm2 -> fc1 -> GELU -> fc2)
@torch.library.custom_op("dinov2::fp8_train_ln_mlp_fwd", mutates_args=())
def _fp8_train_ln_mlp_fwd_op(
    x: torch.Tensor,
    ln_w: torch.Tensor,
    ln_b: torch.Tensor | None,
    eps: float,
    w1: torch.Tensor,
    b1: torch.Tensor | None,
    w2: torch.Tensor,
    b2: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x8, s_x, x_bf16, mean, rstd = _ln_quant_fp8_raw(x, ln_w, ln_b, eps, write_bf16=True, write_stats=True)
    w1_8, sw1 = triton_quant_rowwise_fp8(w1)
    b1_bf16 = b1.to(torch.bfloat16) if b1 is not None else None
    fc1_out = torch._scaled_mm(
        x8, w1_8.t(), s_x, sw1.t().contiguous(),
        bias=b1_bf16, out_dtype=torch.bfloat16, use_fast_accum=True,
    )
    g8, s_g = _gelu_quant_fp8_raw(fc1_out)
    w2_8, sw2 = triton_quant_rowwise_fp8(w2)
    b2_bf16 = b2.to(torch.bfloat16) if b2 is not None else None
    out = torch._scaled_mm(
        g8, w2_8.t(), s_g, sw2.t().contiguous(),
        bias=b2_bf16, out_dtype=torch.bfloat16, use_fast_accum=True,
    )
    return out.reshape(*x.shape[:-1], w2.shape[0]), x_bf16, fc1_out, mean, rstd


@_fp8_train_ln_mlp_fwd_op.register_fake
def _fp8_train_ln_mlp_fwd_fake(x, ln_w, ln_b, eps, w1, b1, w2, b2):
    D = x.shape[-1]
    N = x.numel() // D
    H = w1.shape[0]
    return (
        torch.empty((*x.shape[:-1], w2.shape[0]), dtype=torch.bfloat16, device=x.device),
        torch.empty((N, D), dtype=torch.bfloat16, device=x.device),
        torch.empty((N, H), dtype=torch.bfloat16, device=x.device),
        torch.empty((N,), dtype=torch.float32, device=x.device),
        torch.empty((N,), dtype=torch.float32, device=x.device),
    )


@torch.library.custom_op("dinov2::fp8_train_ln_mlp_bwd", mutates_args=())
def _fp8_train_ln_mlp_bwd_op(
    dout: torch.Tensor,
    x: torch.Tensor,
    x_bf16: torch.Tensor,
    fc1_out: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    ln_w: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    has_ln_bias: bool,
    has_b1: bool,
    has_b2: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, H = fc1_out.shape
    D_out = w2.shape[0]
    dy2 = dout.reshape(N, D_out).to(torch.bfloat16).contiguous()

    # 1. fc2 dgrad (FP8 rowwise): d_gelu = dY2 @ W2
    dy2_8, s_dy2 = triton_quant_rowwise_fp8(dy2)
    w2t_8, sw2t = triton_quant_rowwise_fp8(w2.t().contiguous())
    d_gelu = torch._scaled_mm(
        dy2_8, w2t_8.t(), s_dy2, sw2t.t().contiguous(),
        out_dtype=torch.bfloat16, use_fast_accum=True,
    )

    # 2. Single-pass Triton GELU backward + GELU recompute + dy1 FP8 quant
    g_bf16 = torch.empty_like(fc1_out)
    dy1_bf16 = torch.empty_like(fc1_out)
    dy1_fp8 = torch.empty((N, H), dtype=torch.float8_e4m3fn, device=x.device)
    s_dy1 = torch.empty((N, 1), dtype=torch.float32, device=x.device)
    BLOCK_H = triton.next_power_of_2(H)
    BLOCK_N = 8 if BLOCK_H <= 1024 else 2
    nw = 4 if BLOCK_H <= 1024 else 8
    _gelu_bwd_recompute_fp8_kernel[(triton.cdiv(N, BLOCK_N),)](
        fc1_out, d_gelu, g_bf16, dy1_bf16, dy1_fp8, s_dy1,
        N, D=H, BLOCK_D=BLOCK_H, BLOCK_N=BLOCK_N, num_warps=nw,
    )
    del d_gelu

    # 3. fc2 exact BF16 wgrad + db2
    dw2 = torch.mm(dy2.t(), g_bf16).to(w2.dtype)
    db2 = dy2.sum(dim=0, dtype=torch.float32).to(w2.dtype) if has_b2 else torch.empty((0,), dtype=w2.dtype, device=x.device)
    del g_bf16

    # 4. fc1 dgrad (FP8 rowwise): d_xnorm = dY1 @ W1
    w1t_8, sw1t = triton_quant_rowwise_fp8(w1.t().contiguous())
    d_xnorm = torch._scaled_mm(
        dy1_fp8, w1t_8.t(), s_dy1, sw1t.t().contiguous(),
        out_dtype=torch.bfloat16, use_fast_accum=True,
    )
    del dy1_fp8

    # 5. fc1 exact BF16 wgrad + db1
    dw1 = torch.mm(dy1_bf16.t(), x_bf16).to(w1.dtype)
    db1 = dy1_bf16.sum(dim=0, dtype=torch.float32).to(w1.dtype) if has_b1 else torch.empty((0,), dtype=w1.dtype, device=x.device)
    del dy1_bf16

    # 6. 2-stage split-R Triton LN backward
    dx, d_lnw, d_lnb = _fast_ln_bwd_impl(d_xnorm.view(x.shape), x, ln_w, mean, rstd, has_ln_bias)
    return dx, d_lnw, d_lnb, dw1, db1, dw2, db2


@_fp8_train_ln_mlp_bwd_op.register_fake
def _fp8_train_ln_mlp_bwd_fake(dout, x, x_bf16, fc1_out, mean, rstd, ln_w, w1, w2, has_ln_bias, has_b1, has_b2):
    d_lnb = torch.empty_like(ln_w) if has_ln_bias else torch.empty((0,), dtype=ln_w.dtype, device=x.device)
    db1 = torch.empty((w1.shape[0],), dtype=w1.dtype, device=x.device) if has_b1 else torch.empty((0,), dtype=w1.dtype, device=x.device)
    db2 = torch.empty((w2.shape[0],), dtype=w2.dtype, device=x.device) if has_b2 else torch.empty((0,), dtype=w2.dtype, device=x.device)
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty_like(ln_w), d_lnb,
        torch.empty_like(w1), db1,
        torch.empty_like(w2), db2,
    )


def _fp8_train_ln_mlp_setup_ctx(ctx, inputs, output):
    x, ln_w, ln_b, eps, w1, b1, w2, b2 = inputs
    _, x_bf16, fc1_out, mean, rstd = output
    ctx.save_for_backward(x, x_bf16, fc1_out, mean, rstd, ln_w, w1, w2)
    ctx.has_ln_bias = ln_b is not None
    ctx.has_b1 = b1 is not None
    ctx.has_b2 = b2 is not None


def _fp8_train_ln_mlp_backward(ctx, dout, d1, d2, d3, d4):
    x, x_bf16, fc1_out, mean, rstd, ln_w, w1, w2 = ctx.saved_tensors
    dx, d_lnw, d_lnb, dw1, db1, dw2, db2 = _fp8_train_ln_mlp_bwd_op(
        dout, x, x_bf16, fc1_out, mean, rstd, ln_w, w1, w2,
        ctx.has_ln_bias, ctx.has_b1, ctx.has_b2,
    )
    return (
        dx,
        d_lnw, (d_lnb if ctx.has_ln_bias else None), None,
        dw1, (db1 if ctx.has_b1 else None),
        dw2, (db2 if ctx.has_b2 else None),
    )


_fp8_train_ln_mlp_fwd_op.register_autograd(
    _fp8_train_ln_mlp_backward, setup_context=_fp8_train_ln_mlp_setup_ctx
)


def fp8_train_ln_mlp(x: torch.Tensor, ln_mod: torch.nn.LayerNorm, mlp_mod) -> torch.Tensor:
    y, _, _, _, _ = _fp8_train_ln_mlp_fwd_op(
        x, ln_mod.weight, ln_mod.bias, float(ln_mod.eps),
        mlp_mod.fc1.weight, mlp_mod.fc1.bias,
        mlp_mod.fc2.weight, mlp_mod.fc2.bias,
    )
    return y
