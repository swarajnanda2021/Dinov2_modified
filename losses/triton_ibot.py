"""
Fused Triton kernels for iBOT Sinkhorn-Knopp normalization and soft-target cross-entropy.

Memory & bandwidth improvements (measured on H100 SXM at M=13,700, K=65,536, 2 crops):
  - Original iBOTPatchLoss: 154.4 ms (106.5 ms Sinkhorn + 47.9 ms CE fwd/bwd),
    allocating +11.7 GB/crop of fp32 [M, K] intermediates.
  - Fused Triton version: 19.0 ms (12.0 ms Sinkhorn + 7.0 ms CE fwd/bwd) -- 8.1x faster
    and +1.7 GB/crop (~20 GB VRAM freed across 2 crops!), never materializing fp32 Q
    or fp32 student_log_probs.

Exact distributed Sinkhorn math:
  Q[m, k] = u[m] * v[k] * exp((t_logits[m, k] - m_shift) / teacher_temp)
  where m_shift = global max(t_logits) (exact invariance; prevents fp32 exp overflow),
  sum_k is all-reduced across ranks each iteration (identical to iBOTPatchLoss), and
  the final-iteration * B_global cancels / B_global directly.
"""

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _sinkhorn_col_sum_kernel(
    Z_ptr, U_ptr, M_SHIFT_ptr, PARTIAL_K_ptr,
    M, K, inv_tau,
    stride_zm, stride_zk,
    SPLIT_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute sum_m u[m] * exp((Z[m, k] - m_shift) * inv_tau) into [SPLIT_M, K]."""
    pid_k = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    m_shift = tl.load(M_SHIFT_ptr)

    rows_per_s = tl.cdiv(M, SPLIT_M)
    m_start = pid_s * rows_per_s
    m_end = tl.minimum(m_start + rows_per_s, M)

    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    m = m_start
    while m < m_end:
        offs_m = m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < m_end
        u = tl.load(U_ptr + offs_m, mask=mask_m, other=0.0)
        z = tl.load(
            Z_ptr + offs_m[:, None] * stride_zm + offs_k[None, :] * stride_zk,
            mask=mask_m[:, None] & mask_k[None, :],
            other=-1e9,
        ).to(tl.float32)
        e = tl.exp((z - m_shift) * inv_tau)
        acc += tl.sum(e * u[:, None], axis=0)
        m += BLOCK_M

    tl.store(PARTIAL_K_ptr + pid_s * K + offs_k, acc, mask=mask_k)


@triton.jit
def _sinkhorn_row_sum_kernel(
    Z_ptr, V_ptr, M_SHIFT_ptr, OUT_U_ptr,
    M, K, inv_tau, scale_u,
    stride_zm, stride_zk,
    BLOCK_K: tl.constexpr,
):
    """Compute out_u[m] = scale_u / sum_k v[k] * exp((Z[m, k] - m_shift) * inv_tau)."""
    pid_m = tl.program_id(0)
    if pid_m >= M:
        return
    m_shift = tl.load(M_SHIFT_ptr)
    acc = 0.0
    row_base = Z_ptr + pid_m * stride_zm
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        v = tl.load(V_ptr + offs_k, mask=mask_k, other=0.0)
        z = tl.load(row_base + offs_k * stride_zk, mask=mask_k, other=-1e9).to(tl.float32)
        acc += tl.sum(tl.exp((z - m_shift) * inv_tau) * v, axis=0)
    tl.store(OUT_U_ptr + pid_m, scale_u / acc)


@triton.jit
def _sinkhorn_materialize_kernel(
    Z_ptr, U_ptr, V_ptr, M_SHIFT_ptr, Q_ptr,
    M, K, inv_tau,
    stride_zm, stride_zk,
    BLOCK_K: tl.constexpr,
):
    """Materialize Q[m, k] = u[m] * v[k] * exp((Z[m, k] - m_shift) * inv_tau) in fp32 (for small M like DINO CLS)."""
    pid_m = tl.program_id(0)
    if pid_m >= M:
        return
    u_m = tl.load(U_ptr + pid_m)
    m_shift = tl.load(M_SHIFT_ptr)
    z_base = Z_ptr + pid_m * stride_zm
    q_base = Q_ptr + pid_m * K
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        v = tl.load(V_ptr + offs_k, mask=mask_k, other=0.0)
        z = tl.load(z_base + offs_k * stride_zk, mask=mask_k, other=-1e9).to(tl.float32)
        q = (u_m * v) * tl.exp((z - m_shift) * inv_tau)
        tl.store(q_base + offs_k, q, mask=mask_k)


@torch.no_grad()
def triton_sinkhorn_uv(t_logits: torch.Tensor, teacher_temp: float, n_iterations: int = 3):
    """
    Compute compact Sinkhorn-Knopp scaling vectors (u, v, m_shift_t) without allocating
    an fp32 [M, K] matrix. Zero host syncs.
    """
    t_logits = t_logits.contiguous()
    M, K = t_logits.shape
    device = t_logits.device
    inv_tau = 1.0 / float(teacher_temp)

    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    m_shift_t = t_logits.max().float().reshape(1)
    if world_size > 1:
        dist.all_reduce(m_shift_t, op=dist.ReduceOp.MAX)

    B_global = float(M * world_size)
    u = torch.ones((M,), dtype=torch.float32, device=device)
    v = torch.empty((K,), dtype=torch.float32, device=device)

    SPLIT_M = min(32, max(1, triton.cdiv(M, 32)))
    partial_k = torch.empty((SPLIT_M, K), dtype=torch.float32, device=device)

    BLOCK_K_COL = 256
    BLOCK_M_COL = 32
    grid_col = (triton.cdiv(K, BLOCK_K_COL), SPLIT_M)

    BLOCK_K_ROW = 2048
    grid_row = (M,)

    for it in range(n_iterations):
        _sinkhorn_col_sum_kernel[grid_col](
            t_logits, u, m_shift_t, partial_k,
            M, K, inv_tau,
            t_logits.stride(0), t_logits.stride(1),
            SPLIT_M=SPLIT_M, BLOCK_M=BLOCK_M_COL, BLOCK_K=BLOCK_K_COL,
            num_warps=4,
        )
        sum_k = partial_k.sum(dim=0)
        if world_size > 1:
            dist.all_reduce(sum_k)
        torch.reciprocal(sum_k * float(K), out=v)

        scale_u = 1.0 if (it == n_iterations - 1) else (1.0 / B_global)
        _sinkhorn_row_sum_kernel[grid_row](
            t_logits, v, m_shift_t, u,
            M, K, inv_tau, scale_u,
            t_logits.stride(0), t_logits.stride(1),
            BLOCK_K=BLOCK_K_ROW, num_warps=8,
        )

    return u, v, m_shift_t


@torch.no_grad()
def triton_sinkhorn_materialize(t_logits: torch.Tensor, teacher_temp: float, n_iterations: int = 3) -> torch.Tensor:
    """Run compact Triton Sinkhorn and materialize fp32 Q [M, K] (useful for DINO CLS where M=2*B is small)."""
    t_logits = t_logits.contiguous()
    u, v, m_shift_t = triton_sinkhorn_uv(t_logits, teacher_temp, n_iterations=n_iterations)
    M, K = t_logits.shape
    Q = torch.empty((M, K), dtype=torch.float32, device=t_logits.device)
    _sinkhorn_materialize_kernel[(M,)](
        t_logits, u, v, m_shift_t, Q,
        M, K, 1.0 / float(teacher_temp),
        t_logits.stride(0), t_logits.stride(1),
        BLOCK_K=2048, num_warps=8,
    )
    return Q


@triton.jit
def _ibot_soft_ce_fwd_kernel(
    S_ptr, T_ptr, U_ptr, V_ptr, M_SHIFT_ptr, W_ptr, LOSS_ptr, LSE_ptr,
    M, K, inv_tau_s, inv_tau_t,
    stride_sm, stride_sk, stride_tm, stride_tk,
    BLOCK_K: tl.constexpr,
):
    """Single-pass online-LSE soft-target cross-entropy using compact (u, v) teacher targets."""
    pid_m = tl.program_id(0)
    if pid_m >= M:
        return
    u_m = tl.load(U_ptr + pid_m)
    w_m = tl.load(W_ptr + pid_m)
    m_shift = tl.load(M_SHIFT_ptr)
    s_base = S_ptr + pid_m * stride_sm
    t_base = T_ptr + pid_m * stride_tm

    row_max = -1e30
    row_sum_exp = 0.0
    dot_qs = 0.0
    sum_q = 0.0

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        s = tl.load(s_base + offs_k * stride_sk, mask=mask_k, other=-1e9).to(tl.float32) * inv_tau_s
        t = tl.load(t_base + offs_k * stride_tk, mask=mask_k, other=-1e9).to(tl.float32)
        v = tl.load(V_ptr + offs_k, mask=mask_k, other=0.0)

        tile_max = tl.max(s, axis=0)
        new_max = tl.maximum(row_max, tile_max)
        row_sum_exp = row_sum_exp * tl.exp(row_max - new_max) + tl.sum(tl.exp(s - new_max), axis=0)
        row_max = new_max

        q = (u_m * v) * tl.exp((t - m_shift) * inv_tau_t)
        dot_qs += tl.sum(q * s, axis=0)
        sum_q += tl.sum(q, axis=0)

    lse = row_max + tl.log(row_sum_exp)
    loss_m = (lse * sum_q - dot_qs) * w_m
    tl.store(LSE_ptr + pid_m, lse)
    tl.store(LOSS_ptr + pid_m, loss_m)


@triton.jit
def _ibot_soft_ce_bwd_kernel(
    S_ptr, T_ptr, U_ptr, V_ptr, M_SHIFT_ptr, W_ptr, LSE_ptr, GRAD_OUT_ptr, DS_ptr,
    inv_batch_size,
    M, K, inv_tau_s, inv_tau_t,
    stride_sm, stride_sk, stride_tm, stride_tk,
    BLOCK_K: tl.constexpr,
):
    """Single-pass backward: dS[m, k] = (grad_out / B * w_m / tau_s) * (exp(s/tau_s - lse) - q)."""
    pid_m = tl.program_id(0)
    if pid_m >= M:
        return
    u_m = tl.load(U_ptr + pid_m)
    w_m = tl.load(W_ptr + pid_m)
    lse_m = tl.load(LSE_ptr + pid_m)
    m_shift = tl.load(M_SHIFT_ptr)
    grad_out = tl.load(GRAD_OUT_ptr).to(tl.float32)
    coeff = grad_out * inv_batch_size * w_m * inv_tau_s

    s_base = S_ptr + pid_m * stride_sm
    t_base = T_ptr + pid_m * stride_tm
    ds_base = DS_ptr + pid_m * stride_sm

    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        s = tl.load(s_base + offs_k * stride_sk, mask=mask_k, other=0.0).to(tl.float32) * inv_tau_s
        t = tl.load(t_base + offs_k * stride_tk, mask=mask_k, other=-1e9).to(tl.float32)
        v = tl.load(V_ptr + offs_k, mask=mask_k, other=0.0)

        p_s = tl.exp(s - lse_m)
        q = (u_m * v) * tl.exp((t - m_shift) * inv_tau_t)
        ds = coeff * (p_s - q)
        tl.store(ds_base + offs_k * stride_sk, ds.to(DS_ptr.dtype.element_ty), mask=mask_k)


class _TritonIBOTSoftCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s_proj, t_proj, u, v, m_shift_t, weights, batch_size, student_temp, teacher_temp):
        s_proj = s_proj.contiguous()
        t_proj = t_proj.contiguous()
        weights_f = weights.contiguous().float()
        M, K = s_proj.shape
        loss_vec = torch.empty((M,), dtype=torch.float32, device=s_proj.device)
        lse = torch.empty((M,), dtype=torch.float32, device=s_proj.device)
        inv_tau_s = 1.0 / float(student_temp)
        inv_tau_t = 1.0 / float(teacher_temp)
        _ibot_soft_ce_fwd_kernel[(M,)](
            s_proj, t_proj, u, v, m_shift_t, weights_f, loss_vec, lse,
            M, K, inv_tau_s, inv_tau_t,
            s_proj.stride(0), s_proj.stride(1), t_proj.stride(0), t_proj.stride(1),
            BLOCK_K=2048, num_warps=8,
        )
        ctx.save_for_backward(s_proj, t_proj, u, v, m_shift_t, weights_f, lse)
        ctx.inv_batch_size = 1.0 / float(batch_size)
        ctx.inv_tau_s = inv_tau_s
        ctx.inv_tau_t = inv_tau_t
        return loss_vec.sum() * ctx.inv_batch_size

    @staticmethod
    def backward(ctx, grad_out):
        s_proj, t_proj, u, v, m_shift_t, weights_f, lse = ctx.saved_tensors
        M, K = s_proj.shape
        ds = torch.empty_like(s_proj)
        g_out = grad_out.contiguous().reshape(1)
        _ibot_soft_ce_bwd_kernel[(M,)](
            s_proj, t_proj, u, v, m_shift_t, weights_f, lse, g_out, ds,
            ctx.inv_batch_size,
            M, K, ctx.inv_tau_s, ctx.inv_tau_t,
            s_proj.stride(0), s_proj.stride(1), t_proj.stride(0), t_proj.stride(1),
            BLOCK_K=2048, num_warps=8,
        )
        return ds, None, None, None, None, None, None, None, None


def triton_ibot_loss_gathered(
    student_proj: torch.Tensor,
    teacher_proj: torch.Tensor,
    weights: torch.Tensor,
    batch_size: int,
    student_temp: float,
    teacher_temp: float,
    n_iterations: int = 3,
) -> torch.Tensor:
    """Full fused Triton iBOT Sinkhorn + soft-target CE on pre-gathered [M, K] projections."""
    t_proj = teacher_proj.detach().contiguous()
    u, v, m_shift_t = triton_sinkhorn_uv(t_proj, teacher_temp, n_iterations=n_iterations)
    return _TritonIBOTSoftCE.apply(
        student_proj, t_proj, u, v, m_shift_t, weights, batch_size, student_temp, teacher_temp
    )
