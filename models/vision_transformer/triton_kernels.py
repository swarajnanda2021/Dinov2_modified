"""
High-occupancy 2-stage split-R Triton kernels for packed VisionTransformer blocks.

Why these exist (measured on 8x H100 SXM, ViT-L/16, B=384, N=280,320 packed tokens):
  TorchInductor compiles weight-gradient reductions over a single huge packed sequence
  axis (N=280,320 for LayerScale/norm1/norm2; N=4,485,120 for q_norm/k_norm) into
  low-occupancy 1-stage Triton reductions (~5-6% of H100 HBM3 bandwidth), spending
  1,182.6 ms/step (34% of total step time) in just 4 backward reduction kernels.

  Replacing them with 2-stage split-R Triton kernels registered via
  `torch.library.custom_op` keeps zero Dynamo graph breaks under per-block
  `torch.compile` and cuts those 4 reductions by ~5-7x with exact fp32 accumulation.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ============================================================================
# 1. Fused LayerScale + DropPath + ResidualAdd:
#    y = shortcut + (gamma * x) * dp_scale
# ============================================================================
@triton.jit
def _layerscale_res_fwd_kernel(
    SHORTCUT, X, GAMMA, DP_SCALE, OUT,
    N, seq_len,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_DRAW: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    mask = mask_n[:, None] & mask_d[None, :]
    ptrs = offs_n[:, None] * D + offs_d[None, :]

    g = tl.load(GAMMA + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    sc = tl.load(SHORTCUT + ptrs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)

    if SINGLE_DRAW:
        dp = tl.load(DP_SCALE).to(tl.float32)
        out = sc + (x * g[None, :]) * dp
    else:
        b_idx = offs_n // seq_len
        dp = tl.load(DP_SCALE + b_idx, mask=mask_n, other=0.0).to(tl.float32)
        out = sc + (x * g[None, :]) * dp[:, None]

    tl.store(OUT + ptrs, out.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _layerscale_res_bwd_stage1_kernel(
    DOUT, X, GAMMA, DP_SCALE, DX, PARTIAL_DG,
    N, seq_len,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_DRAW: tl.constexpr,
):
    pid_s = tl.program_id(0)
    rows_per_split = tl.cdiv(N, SPLIT_N)
    n_start = pid_s * rows_per_split
    n_end = tl.minimum(n_start + rows_per_split, N)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    g = tl.load(GAMMA + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)

    if SINGLE_DRAW:
        dp_scalar = tl.load(DP_SCALE).to(tl.float32)
        g_scaled = g * dp_scalar

    n = n_start
    while n < n_end:
        offs_n = n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_end
        mask = mask_n[:, None] & mask_d[None, :]
        ptrs = offs_n[:, None] * D + offs_d[None, :]

        dy = tl.load(DOUT + ptrs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)

        if SINGLE_DRAW:
            dx = dy * g_scaled[None, :]
            acc_dg += tl.sum(dy * x, axis=0)
        else:
            b_idx = offs_n // seq_len
            dp = tl.load(DP_SCALE + b_idx, mask=mask_n, other=0.0).to(tl.float32)
            dx = (dy * dp[:, None]) * g[None, :]
            acc_dg += tl.sum((dy * dp[:, None]) * x, axis=0)

        tl.store(DX + ptrs, dx.to(DX.dtype.element_ty), mask=mask)
        n += BLOCK_N

    if SINGLE_DRAW:
        acc_dg = acc_dg * dp_scalar

    tl.store(PARTIAL_DG + pid_s * D + offs_d, acc_dg, mask=mask_d)


@torch.library.custom_op("dinov2::layerscale_res_fwd", mutates_args=())
def _layerscale_res_fwd_op(
    shortcut: torch.Tensor,
    x: torch.Tensor,
    gamma: torch.Tensor,
    dp_scale: torch.Tensor,
) -> torch.Tensor:
    orig_shape = x.shape
    B = orig_shape[0]
    D = orig_shape[-1]
    N = x.numel() // D
    seq_len = N // max(B, 1)
    sc2 = shortcut.contiguous().view(N, D)
    x2 = x.contiguous().view(N, D)
    g = gamma.contiguous()
    dp = dp_scale.contiguous()
    out = torch.empty_like(sc2)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_N = 8 if BLOCK_D <= 1024 else 4
    grid = (triton.cdiv(N, BLOCK_N),)
    _layerscale_res_fwd_kernel[grid](
        sc2, x2, g, dp, out,
        N, seq_len,
        D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N, SINGLE_DRAW=(B == 1),
        num_warps=4,
    )
    return out.view(orig_shape)


@_layerscale_res_fwd_op.register_fake
def _layerscale_res_fwd_fake(shortcut, x, gamma, dp_scale):
    return torch.empty_like(shortcut)


@torch.library.custom_op("dinov2::layerscale_res_bwd", mutates_args=())
def _layerscale_res_bwd_op(
    dout: torch.Tensor,
    x: torch.Tensor,
    gamma: torch.Tensor,
    dp_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    B = orig_shape[0]
    D = orig_shape[-1]
    N = x.numel() // D
    seq_len = N // max(B, 1)
    dy2 = dout.contiguous().view(N, D)
    x2 = x.contiguous().view(N, D)
    g = gamma.contiguous()
    dp = dp_scale.contiguous()
    dx = torch.empty_like(x2)
    BLOCK_D = triton.next_power_of_2(D)
    SPLIT_N = min(256, max(1, triton.cdiv(N, 16)))
    BLOCK_N = 16 if BLOCK_D <= 1024 else 8
    partial_dg = torch.empty((SPLIT_N, D), dtype=torch.float32, device=x.device)
    _layerscale_res_bwd_stage1_kernel[(SPLIT_N,)](
        dy2, x2, g, dp, dx, partial_dg,
        N, seq_len,
        D=D, BLOCK_D=BLOCK_D, SPLIT_N=SPLIT_N, BLOCK_N=BLOCK_N, SINGLE_DRAW=(B == 1),
        num_warps=8,
    )
    dgamma = partial_dg.sum(dim=0).to(gamma.dtype)
    return dx.view(orig_shape), dgamma


@_layerscale_res_bwd_op.register_fake
def _layerscale_res_bwd_fake(dout, x, gamma, dp_scale):
    return torch.empty_like(x), torch.empty_like(gamma)


def _layerscale_res_setup_ctx(ctx, inputs, output):
    shortcut, x, gamma, dp_scale = inputs
    ctx.save_for_backward(x, gamma, dp_scale)


def _layerscale_res_backward(ctx, dout):
    x, gamma, dp_scale = ctx.saved_tensors
    dx, dgamma = _layerscale_res_bwd_op(dout, x, gamma, dp_scale)
    return dout, dx, dgamma, None


_layerscale_res_fwd_op.register_autograd(_layerscale_res_backward, setup_context=_layerscale_res_setup_ctx)


@triton.jit
def _layerscale_res_scaled_fwd_kernel(
    SHORTCUT, X, GAMMA, OUT,
    N, scale,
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

    g = tl.load(GAMMA + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
    sc = tl.load(SHORTCUT + ptrs, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
    out = sc + x * g[None, :]
    tl.store(OUT + ptrs, out.to(OUT.dtype.element_ty), mask=mask)


@triton.jit
def _layerscale_res_scaled_bwd_stage1_kernel(
    DOUT, X, GAMMA, DX, PARTIAL_DG,
    N, scale,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    SPLIT_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_s = tl.program_id(0)
    rows_per_split = tl.cdiv(N, SPLIT_N)
    n_start = pid_s * rows_per_split
    n_end = tl.minimum(n_start + rows_per_split, N)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    g_scaled = tl.load(GAMMA + offs_d, mask=mask_d, other=0.0).to(tl.float32) * scale
    acc_dg = tl.zeros((BLOCK_D,), dtype=tl.float32)

    n = n_start
    while n < n_end:
        offs_n = n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_end
        mask = mask_n[:, None] & mask_d[None, :]
        ptrs = offs_n.to(tl.int64)[:, None] * D + offs_d[None, :]

        dy = tl.load(DOUT + ptrs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
        dx = dy * g_scaled[None, :]
        acc_dg += tl.sum(dy * x, axis=0)
        tl.store(DX + ptrs, dx.to(DX.dtype.element_ty), mask=mask)
        n += BLOCK_N

    tl.store(PARTIAL_DG + pid_s * D + offs_d, acc_dg * scale, mask=mask_d)


@torch.library.custom_op("dinov2::layerscale_res_scaled_fwd", mutates_args=())
def _layerscale_res_scaled_fwd_op(
    shortcut: torch.Tensor,
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    orig_shape = x.shape
    D = orig_shape[-1]
    N = x.numel() // D
    sc2 = shortcut.contiguous().view(N, D)
    x2 = x.contiguous().view(N, D)
    g = gamma.contiguous()
    out = torch.empty_like(sc2)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_N = 8 if BLOCK_D <= 1024 else 4
    grid = (triton.cdiv(N, BLOCK_N),)
    _layerscale_res_scaled_fwd_kernel[grid](
        sc2, x2, g, out, N, float(scale),
        D=D, BLOCK_D=BLOCK_D, BLOCK_N=BLOCK_N, num_warps=4,
    )
    return out.view(orig_shape)


@_layerscale_res_scaled_fwd_op.register_fake
def _layerscale_res_scaled_fwd_fake(shortcut, x, gamma, scale):
    return torch.empty_like(shortcut)


@torch.library.custom_op("dinov2::layerscale_res_scaled_bwd", mutates_args=())
def _layerscale_res_scaled_bwd_op(
    dout: torch.Tensor,
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_shape = x.shape
    D = orig_shape[-1]
    N = x.numel() // D
    dy2 = dout.contiguous().view(N, D)
    x2 = x.contiguous().view(N, D)
    g = gamma.contiguous()
    dx = torch.empty_like(x2)
    BLOCK_D = triton.next_power_of_2(D)
    SPLIT_N = min(256, max(1, triton.cdiv(N, 16)))
    BLOCK_N = 16 if BLOCK_D <= 1024 else 8
    partial_dg = torch.empty((SPLIT_N, D), dtype=torch.float32, device=x.device)
    _layerscale_res_scaled_bwd_stage1_kernel[(SPLIT_N,)](
        dy2, x2, g, dx, partial_dg, N, float(scale),
        D=D, BLOCK_D=BLOCK_D, SPLIT_N=SPLIT_N, BLOCK_N=BLOCK_N, num_warps=8,
    )
    dgamma = partial_dg.sum(dim=0).to(gamma.dtype)
    return dx.view(orig_shape), dgamma


@_layerscale_res_scaled_bwd_op.register_fake
def _layerscale_res_scaled_bwd_fake(dout, x, gamma, scale):
    return torch.empty_like(x), torch.empty_like(gamma)


def _layerscale_res_scaled_setup_ctx(ctx, inputs, output):
    shortcut, x, gamma, scale = inputs
    ctx.save_for_backward(x, gamma)
    ctx.scale = float(scale)


def _layerscale_res_scaled_backward(ctx, dout):
    x, gamma = ctx.saved_tensors
    dx, dgamma = _layerscale_res_scaled_bwd_op(dout, x, gamma, ctx.scale)
    return dout, dx, dgamma, None


_layerscale_res_scaled_fwd_op.register_autograd(
    _layerscale_res_scaled_backward, setup_context=_layerscale_res_scaled_setup_ctx
)


def fused_layerscale_residual_add_scaled(shortcut, x, gamma, scale: float):
    """Exact drop-in for shortcut + (gamma * x) * scale (used when packed DropPath already selected this branch)."""
    if not x.is_cuda:
        return shortcut + (gamma * x) * scale
    return _layerscale_res_scaled_fwd_op(shortcut, x, gamma, float(scale))


def fused_layerscale_residual_add(shortcut, x, gamma, drop_prob: float, training: bool):
    """
    Exact drop-in for: shortcut + drop_path(gamma * x, drop_prob, training)
    Preserves packed-path stochastic depth: when B=1 (packed), 1 Bernoulli draw covers
    all tokens in the branch; when B>1, 1 draw per batch item.
    """
    if not x.is_cuda:
        y = gamma * x
        if drop_prob > 0.0 and training:
            keep_prob = 1.0 - drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            mask = x.new_empty(shape).bernoulli_(keep_prob).div_(keep_prob)
            y = y * mask
        return shortcut + y

    B = x.shape[0]
    if drop_prob > 0.0 and training:
        keep_prob = 1.0 - drop_prob
        dp_scale = torch.empty((B,), dtype=torch.float32, device=x.device).bernoulli_(keep_prob).div_(keep_prob)
    else:
        return _layerscale_res_scaled_fwd_op(shortcut, x, gamma, 1.0)
    return _layerscale_res_fwd_op(shortcut, x, gamma, dp_scale)


# ============================================================================
# 2. 2-Stage Split-R Triton LayerNorm (handles norm1/norm2 and strided q_norm/k_norm)
# ============================================================================
def _strided_4d_info(t: torch.Tensor):
    """Return (is_strided_4d, H, stride_tok, stride_h) for zero-copy 4D [B,S,H,D] views
    such as q, k = qkv.reshape(B, S, 3, H, D).unbind(dim=2). Falls back to contiguous copy
    only for arbitrary non-4D/non-unit-last-stride layouts."""
    if t.is_contiguous():
        return False, 1, t.shape[-1], 0
    if (
        t.ndim == 4
        and t.stride(3) == 1
        and (t.shape[0] == 1 or t.stride(0) == t.shape[1] * t.stride(1))
    ):
        return True, int(t.shape[2]), int(t.stride(1)), int(t.stride(2))
    return None, 1, t.shape[-1], 0


@triton.jit
def _ln_fwd_kernel(
    X, W, B, Y, MEAN, RSTD,
    N,
    stride_tok, stride_h,
    H_HEADS: tl.constexpr,
    IS_STRIDED: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    eps,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    mask = mask_n[:, None] & mask_d[None, :]

    offs_n64 = offs_n.to(tl.int64)
    y_ptrs = offs_n64[:, None] * D + offs_d[None, :]
    if IS_STRIDED:
        tok = offs_n64 // H_HEADS
        hd = offs_n64 - tok * H_HEADS
        x_ptrs = tok[:, None] * stride_tok + hd[:, None] * stride_h + offs_d[None, :]
    else:
        x_ptrs = y_ptrs

    x = tl.load(X + x_ptrs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) / D
    diff = tl.where(mask_d[None, :], x - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) / D
    rstd = tl.rsqrt(var + eps)
    xhat = diff * rstd[:, None]

    w = tl.load(W + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    y = xhat * w[None, :]
    if HAS_BIAS:
        b = tl.load(B + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        y = y + b[None, :]

    tl.store(Y + y_ptrs, y.to(Y.dtype.element_ty), mask=mask)
    tl.store(MEAN + offs_n, mean, mask=mask_n)
    tl.store(RSTD + offs_n, rstd, mask=mask_n)


@triton.jit
def _ln_bwd_stage1_kernel(
    DY, X, W, MEAN, RSTD, DX, PARTIAL_DW, PARTIAL_DB,
    N,
    stride_x_tok, stride_x_h,
    stride_dy_tok, stride_dy_h,
    H_HEADS: tl.constexpr,
    IS_STRIDED_X: tl.constexpr,
    IS_STRIDED_DY: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SPLIT_N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_s = tl.program_id(0)
    rows_per_split = tl.cdiv(N, SPLIT_N)
    n_start = pid_s * rows_per_split
    n_end = tl.minimum(n_start + rows_per_split, N)

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    w = tl.load(W + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    acc_dw = tl.zeros((BLOCK_D,), dtype=tl.float32)
    acc_db = tl.zeros((BLOCK_D,), dtype=tl.float32)

    n = n_start
    while n < n_end:
        offs_n = n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_end
        mask = mask_n[:, None] & mask_d[None, :]
        offs_n64 = offs_n.to(tl.int64)
        c_ptrs = offs_n64[:, None] * D + offs_d[None, :]

        if IS_STRIDED_X or IS_STRIDED_DY:
            tok = offs_n64 // H_HEADS
            hd = offs_n64 - tok * H_HEADS
        if IS_STRIDED_DY:
            dy_ptrs = tok[:, None] * stride_dy_tok + hd[:, None] * stride_dy_h + offs_d[None, :]
        else:
            dy_ptrs = c_ptrs
        if IS_STRIDED_X:
            x_ptrs = tok[:, None] * stride_x_tok + hd[:, None] * stride_x_h + offs_d[None, :]
        else:
            x_ptrs = c_ptrs

        dy = tl.load(DY + dy_ptrs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + x_ptrs, mask=mask, other=0.0).to(tl.float32)
        mean = tl.load(MEAN + offs_n, mask=mask_n, other=0.0)
        rstd = tl.load(RSTD + offs_n, mask=mask_n, other=0.0)
        xhat = tl.where(mask_d[None, :], (x - mean[:, None]) * rstd[:, None], 0.0)

        acc_dw += tl.sum(dy * xhat, axis=0)
        if HAS_BIAS:
            acc_db += tl.sum(dy, axis=0)

        wdy = tl.where(mask_d[None, :], dy * w[None, :], 0.0)
        c1 = tl.sum(xhat * wdy, axis=1) / D
        c2 = tl.sum(wdy, axis=1) / D
        dx = (wdy - (xhat * c1[:, None] + c2[:, None])) * rstd[:, None]
        tl.store(DX + c_ptrs, dx.to(DX.dtype.element_ty), mask=mask)
        n += BLOCK_N

    tl.store(PARTIAL_DW + pid_s * D + offs_d, acc_dw, mask=mask_d)
    if HAS_BIAS:
        tl.store(PARTIAL_DB + pid_s * D + offs_d, acc_db, mask=mask_d)


@torch.library.custom_op("dinov2::fast_ln_fwd", mutates_args=())
def _fast_ln_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    eps: float,
    out_bf16: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig = x.shape
    D = orig[-1]
    N = x.numel() // D
    is_strided, H_heads, stride_tok, stride_h = _strided_4d_info(x)
    if is_strided is None:
        x_in = x.contiguous()
        is_strided, H_heads, stride_tok, stride_h = False, 1, D, 0
    else:
        x_in = x
    w = weight.contiguous()
    has_bias = bias is not None
    b = bias.contiguous() if has_bias else w
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    y = torch.empty((N, D), dtype=out_dtype, device=x.device)
    mean = torch.empty((N,), dtype=torch.float32, device=x.device)
    rstd = torch.empty((N,), dtype=torch.float32, device=x.device)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_N = 64 if BLOCK_D <= 128 else (4 if BLOCK_D <= 1024 else 2)
    grid = (triton.cdiv(N, BLOCK_N),)
    _ln_fwd_kernel[grid](
        x_in, w, b, y, mean, rstd,
        N, stride_tok, stride_h,
        H_HEADS=H_heads, IS_STRIDED=is_strided,
        D=D, BLOCK_D=BLOCK_D, eps=float(eps),
        HAS_BIAS=has_bias, BLOCK_N=BLOCK_N, num_warps=4,
    )
    return y.view(orig), mean, rstd


@_fast_ln_fwd_op.register_fake
def _fast_ln_fwd_fake(x, weight, bias, eps, out_bf16):
    D = x.shape[-1]
    N = x.numel() // D
    out_dtype = torch.bfloat16 if out_bf16 else torch.float32
    return (
        torch.empty(x.shape, dtype=out_dtype, device=x.device),
        torch.empty((N,), dtype=torch.float32, device=x.device),
        torch.empty((N,), dtype=torch.float32, device=x.device),
    )


def _fast_ln_bwd_impl(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    orig = x.shape
    D = orig[-1]
    N = x.numel() // D
    is_strided_x, H_x, sx_tok, sx_h = _strided_4d_info(x)
    if is_strided_x is None:
        x_in = x.contiguous()
        is_strided_x, H_x, sx_tok, sx_h = False, 1, D, 0
    else:
        x_in = x
    is_strided_dy, H_dy, sdy_tok, sdy_h = _strided_4d_info(dy)
    if is_strided_dy is None:
        dy_in = dy.contiguous()
        is_strided_dy, H_dy, sdy_tok, sdy_h = False, 1, D, 0
    else:
        dy_in = dy
    H_heads = H_x if is_strided_x else (H_dy if is_strided_dy else 1)

    w = weight.contiguous()
    dx = torch.empty((N, D), dtype=x.dtype, device=x.device)
    BLOCK_D = triton.next_power_of_2(D)
    if BLOCK_D <= 128:
        SPLIT_N, BLOCK_N, nw = min(512, max(1, triton.cdiv(N, 64))), 64, 4
    elif BLOCK_D <= 1024:
        SPLIT_N, BLOCK_N, nw = min(256, max(1, triton.cdiv(N, 16))), 16, 8
    else:
        SPLIT_N, BLOCK_N, nw = min(256, max(1, triton.cdiv(N, 8))), 8, 8
    p_dw = torch.empty((SPLIT_N, D), dtype=torch.float32, device=x.device)
    p_db = torch.empty((SPLIT_N, D), dtype=torch.float32, device=x.device) if has_bias else p_dw
    _ln_bwd_stage1_kernel[(SPLIT_N,)](
        dy_in, x_in, w, mean, rstd, dx, p_dw, p_db,
        N, sx_tok, sx_h, sdy_tok, sdy_h,
        H_HEADS=H_heads, IS_STRIDED_X=is_strided_x, IS_STRIDED_DY=is_strided_dy,
        D=D, BLOCK_D=BLOCK_D, HAS_BIAS=has_bias,
        SPLIT_N=SPLIT_N, BLOCK_N=BLOCK_N, num_warps=nw,
    )
    dw = p_dw.sum(dim=0).to(weight.dtype)
    db = p_db.sum(dim=0).to(weight.dtype) if has_bias else torch.empty((0,), dtype=weight.dtype, device=x.device)
    return dx.view(orig), dw, db


@torch.library.custom_op("dinov2::fast_ln_bwd", mutates_args=())
def _fast_ln_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    mean: torch.Tensor,
    rstd: torch.Tensor,
    has_bias: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _fast_ln_bwd_impl(dy, x, weight, mean, rstd, has_bias)


@_fast_ln_bwd_op.register_fake
def _fast_ln_bwd_fake(dy, x, weight, mean, rstd, has_bias):
    db = torch.empty_like(weight) if has_bias else torch.empty((0,), dtype=weight.dtype, device=x.device)
    return torch.empty(x.shape, dtype=x.dtype, device=x.device), torch.empty_like(weight), db


def _fast_ln_setup_ctx(ctx, inputs, output):
    x, weight, bias, eps, out_bf16 = inputs
    _, mean, rstd = output
    ctx.save_for_backward(x, weight, mean, rstd)
    ctx.has_bias = bias is not None


def _fast_ln_backward(ctx, dy, dmean, drstd):
    x, weight, mean, rstd = ctx.saved_tensors
    dx, dw, db = _fast_ln_bwd_op(dy, x, weight, mean, rstd, ctx.has_bias)
    return dx, dw, (db if ctx.has_bias else None), None, None


_fast_ln_fwd_op.register_autograd(_fast_ln_backward, setup_context=_fast_ln_setup_ctx)


def fast_layer_norm(x: torch.Tensor, ln_module: torch.nn.LayerNorm, out_bf16: bool = False) -> torch.Tensor:
    """Drop-in fast 2-stage split-R Triton LayerNorm for an nn.LayerNorm module."""
    if not x.is_cuda or ln_module.weight is None:
        y = ln_module(x)
        return y.to(torch.bfloat16) if out_bf16 else y
    y, _, _ = _fast_ln_fwd_op(x, ln_module.weight, ln_module.bias, float(ln_module.eps), bool(out_bf16))
    return y
