"""Hand-rolled GPU DINOv2 multi-crop augmentation -- faster drop-in for data/gpu_augment.py.

STATUS: staged but NOT wired in. training/trainer.py still imports GPUCropAugment from
data/gpu_augment.py (the kornia path). To adopt this, either import FastCropAugment here or
replace gpu_augment.py's class. It changes the thinned arm's augmentation RNG stream (own RNG,
not kornia), so it is a science-arm change to an in-flight experiment -- adopt deliberately.

v3 = v1 + EXACT torchvision HSV hue (v1 used a YIQ rotation). Everything else is v1:
same RNG draw order and count (DDP-safe), no in-place mutation of caller tensors,
unchanged constructor signature.

Same interface and same augmentation DISTRIBUTION as GPUCropAugment (kornia), but built from
raw tensor ops:

  * RandomResizedCrop  -> torchvision's get_params sampling (10 vectorized attempts, log-uniform
    aspect in (3/4,4/3), area U(scale)), realized as ONE batched F.grid_sample per crop group.
    All 8 local crops are sampled in a single call by stacking their grids along the output H
    axis (output [N,3,8*96,96]) -- so the 224^2 source is never duplicated 8x in memory.
  * RandomHorizontalFlip(0.5) -> folded into the sampling grid (free).
  * ColorJitter(0.4,0.4,0.2,0.1)@0.8 -> per-sample brightness/contrast/saturation as tensor ops;
    hue as an exact torchvision HSV shift. Op order is permuted once per call (tv permutes per sample).
  * RandomGrayscale(0.2) -> luma (0.299,0.587,0.114) blend.
  * GaussianBlur(k=9, sigma U(0.1,2.0)) -> separable depthwise conv with PER-SAMPLE kernels via
    groups=B*3 (one conv per axis, not per sample).
  * RandomSolarize(0.5)@0.2 -> where(x>=0.5, 1-x, x).
  * Normalize with the PATHOLOGY mean/std (must match _normalize_raw in the trainer).

Deviations from torchvision/kornia, deliberate and flagged:
  (a) hue is an exact torchvision HSV shift (0.0 max abs err vs tv adjust_hue).
  (b) ColorJitter op order is permuted per CALL, not per SAMPLE.
  (c) resampling is grid_sample bicubic without antialias -- exactly what kornia's RRC does too
      (torchvision's PIL path does antialias; the CPU/GPU arms were already non-identical).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rrc_params(B, H, W, scale, ratio, device, tries=10):
    """torchvision RandomResizedCrop.get_params, vectorized. Returns (i, j, h, w) float tensors."""
    area = float(H * W)
    log_lo, log_hi = torch.log(torch.tensor(ratio[0], device=device)), torch.log(torch.tensor(ratio[1], device=device))

    ta = area * (torch.rand(tries, B, device=device) * (scale[1] - scale[0]) + scale[0])
    ar = torch.exp(torch.rand(tries, B, device=device) * (log_hi - log_lo) + log_lo)
    w = torch.sqrt(ta * ar).round()
    h = torch.sqrt(ta / ar).round()
    ok = (w > 0) & (w <= W) & (h > 0) & (h <= H)

    # first successful attempt per sample
    idx = torch.where(ok.any(0), ok.float().argmax(0), torch.zeros(B, dtype=torch.long, device=device))
    ar_b = torch.arange(B, device=device)
    w_s, h_s, ok_s = w[idx, ar_b], h[idx, ar_b], ok.any(0)

    # torchvision fallback: clamp aspect to the range and center-crop
    in_ratio = W / H
    if in_ratio < ratio[0]:
        fw, fh = torch.tensor(float(W), device=device), torch.tensor(round(W / ratio[0]), device=device).float()
    elif in_ratio > ratio[1]:
        fh, fw = torch.tensor(float(H), device=device), torch.tensor(round(H * ratio[1]), device=device).float()
    else:
        fw, fh = torch.tensor(float(W), device=device), torch.tensor(float(H), device=device)
    w_s = torch.where(ok_s, w_s, fw.expand(B))
    h_s = torch.where(ok_s, h_s, fh.expand(B))

    i = (torch.rand(B, device=device) * (H - h_s + 1).clamp(min=1)).floor()
    j = (torch.rand(B, device=device) * (W - w_s + 1).clamp(min=1)).floor()
    i = torch.where(ok_s, i, ((H - h_s) / 2).round())
    j = torch.where(ok_s, j, ((W - w_s) / 2).round())
    return i, j, h_s, w_s


def _crop_grid(i, j, h, w, H, W, out, flip):
    """Affine sampling grid in normalized [-1,1] coords for crop (i,j,h,w) resized to out x out."""
    B = i.shape[0]
    device = i.device
    lin = (torch.arange(out, device=device, dtype=torch.float32) + 0.5) / out    # (0,1) pixel centers
    # source pixel coords, then to normalized align_corners=False coords
    ys = (i.view(B, 1) + lin.view(1, out) * h.view(B, 1))
    xs = (j.view(B, 1) + lin.view(1, out) * w.view(B, 1))
    ysn = ys / H * 2 - 1
    xsn = xs / W * 2 - 1
    xsn = torch.where(flip.view(B, 1), -xsn, xsn)
    grid = torch.empty(B, out, out, 2, device=device)
    grid[..., 0] = xsn.view(B, 1, out).expand(B, out, out)
    grid[..., 1] = ysn.view(B, out, 1).expand(B, out, out)
    return grid


def _multi_crop(x, n_crops, out, scale, ratio):
    """n_crops RRC crops of every image in x, in ONE grid_sample.
    x: [N,3,H,W] -> [n_crops*N, 3, out, out] (crop-major: crop0 for all N, then crop1, ...)."""
    N, _, H, W = x.shape
    dev = x.device
    grids = []
    for _ in range(n_crops):
        i, j, h, w = _rrc_params(N, H, W, scale, ratio, dev)
        flip = torch.rand(N, device=dev) < 0.5
        grids.append(_crop_grid(i, j, h, w, H, W, out, flip))
    # stack along the output H axis -> [N, n*out, out, 2]; one sample call, no input duplication
    grid = torch.cat(grids, dim=1)
    o = F.grid_sample(x, grid, mode='bicubic', padding_mode='reflection', align_corners=False)
    o = o.view(N, 3, n_crops, out, out).permute(2, 0, 1, 3, 4).reshape(n_crops * N, 3, out, out)
    return o.clamp_(0.0, 1.0)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_adj_hue_kernel(X_ptr, F_ptr, B, HW, BLOCK_HW: tl.constexpr):
        """In-place exact torchvision HSV hue shift on [B, 3, H, W] in 1 single HBM pass."""
        pid_b = tl.program_id(0)
        pid_hw = tl.program_id(1)
        f = tl.load(F_ptr + pid_b)
        if f == 0.0:
            return
        offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        mask = offs < HW
        base = pid_b.to(tl.int64) * 3 * HW
        r = tl.load(X_ptr + base + offs, mask=mask, other=0.0)
        g = tl.load(X_ptr + base + HW + offs, mask=mask, other=0.0)
        b = tl.load(X_ptr + base + 2 * HW + offs, mask=mask, other=0.0)

        maxc = tl.maximum(tl.maximum(r, g), b)
        minc = tl.minimum(tl.minimum(r, g), b)
        eqc = maxc == minc
        cr = maxc - minc
        s = cr / tl.where(eqc, 1.0, maxc)
        cr_div = tl.where(eqc, 1.0, cr)
        rc = (maxc - r) / cr_div
        gc = (maxc - g) / cr_div
        bc = (maxc - b) / cr_div

        is_r = maxc == r
        is_g = (maxc == g) & (~is_r)
        is_b = (~is_r) & (~is_g)
        h = tl.where(is_r, bc - gc, 0.0) + tl.where(is_g, 2.0 + rc - bc, 0.0) + tl.where(is_b, 4.0 + gc - rc, 0.0)
        h = h * (1.0 / 6.0) + 1.0
        h = h - tl.floor(h)  # fmod(..., 1.0) for non-negative values
        h = h + f
        h = h - tl.floor(h)

        h6 = h * 6.0
        fi = tl.floor(h6)
        frac = h6 - fi
        idx = fi.to(tl.int32) % 6
        p = tl.clamp(maxc * (1.0 - s), 0.0, 1.0)
        q = tl.clamp(maxc * (1.0 - frac * s), 0.0, 1.0)
        t = tl.clamp(maxc * (1.0 - (1.0 - frac) * s), 0.0, 1.0)

        ro = tl.where(idx == 0, maxc, tl.where(idx == 1, q, tl.where(idx < 4, p, tl.where(idx == 4, t, maxc))))
        go = tl.where(idx == 0, t, tl.where(idx < 3, maxc, tl.where(idx == 3, q, p)))
        bo = tl.where(idx < 2, p, tl.where(idx == 2, t, tl.where(idx < 5, maxc, q)))

        tl.store(X_ptr + base + offs, ro, mask=mask)
        tl.store(X_ptr + base + HW + offs, go, mask=mask)
        tl.store(X_ptr + base + 2 * HW + offs, bo, mask=mask)

    @triton.jit
    def _triton_bcs_kernel(
        X_ptr, FAC_ptr, MEAN_G_ptr, B, HW,
        MODE: tl.constexpr,  # 0=brightness, 1=contrast, 2=saturation, 3=grayscale
        BLOCK_HW: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hw = tl.program_id(1)
        f = tl.load(FAC_ptr + pid_b)
        if MODE < 3 and f == 1.0:
            return
        if MODE == 3 and f == 0.0:
            return
        offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        mask = offs < HW
        base = pid_b.to(tl.int64) * 3 * HW
        r = tl.load(X_ptr + base + offs, mask=mask, other=0.0)
        g = tl.load(X_ptr + base + HW + offs, mask=mask, other=0.0)
        b = tl.load(X_ptr + base + 2 * HW + offs, mask=mask, other=0.0)

        if MODE == 0:
            r = tl.clamp(r * f, 0.0, 1.0)
            g = tl.clamp(g * f, 0.0, 1.0)
            b = tl.clamp(b * f, 0.0, 1.0)
        elif MODE == 1:
            mg = tl.load(MEAN_G_ptr + pid_b)
            r = tl.clamp(mg + (r - mg) * f, 0.0, 1.0)
            g = tl.clamp(mg + (g - mg) * f, 0.0, 1.0)
            b = tl.clamp(mg + (b - mg) * f, 0.0, 1.0)
        elif MODE == 2:
            luma = r * 0.299 + g * 0.587 + b * 0.114
            r = tl.clamp(luma + (r - luma) * f, 0.0, 1.0)
            g = tl.clamp(luma + (g - luma) * f, 0.0, 1.0)
            b = tl.clamp(luma + (b - luma) * f, 0.0, 1.0)
        else:
            luma = r * 0.299 + g * 0.587 + b * 0.114
            r = luma
            g = luma
            b = luma

        tl.store(X_ptr + base + offs, r, mask=mask)
        tl.store(X_ptr + base + HW + offs, g, mask=mask)
        tl.store(X_ptr + base + 2 * HW + offs, b, mask=mask)

    @triton.jit
    def _triton_sol_norm_kernel(
        X_ptr, SOL_ptr,
        m0, m1, m2, inv_s0, inv_s1, inv_s2,
        B, HW,
        DO_SOL: tl.constexpr,
        BLOCK_HW: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_hw = tl.program_id(1)
        offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        mask = offs < HW
        base = pid_b.to(tl.int64) * 3 * HW
        r = tl.load(X_ptr + base + offs, mask=mask, other=0.0)
        g = tl.load(X_ptr + base + HW + offs, mask=mask, other=0.0)
        b = tl.load(X_ptr + base + 2 * HW + offs, mask=mask, other=0.0)
        if DO_SOL:
            sol = tl.load(SOL_ptr + pid_b)
            if sol != 0:
                r = tl.where(r >= 0.5, 1.0 - r, r)
                g = tl.where(g >= 0.5, 1.0 - g, g)
                b = tl.where(b >= 0.5, 1.0 - b, b)
        tl.store(X_ptr + base + offs, (r - m0) * inv_s0, mask=mask)
        tl.store(X_ptr + base + HW + offs, (g - m1) * inv_s1, mask=mask)
        tl.store(X_ptr + base + 2 * HW + offs, (b - m2) * inv_s2, mask=mask)

    @triton.jit
    def _sep_blur_h_kernel(
        X_ptr, KER_ptr, APPLY_ptr, OUT_ptr,
        BC, H, W,
        BLOCK_W: tl.constexpr,
    ):
        pid_bc = tl.program_id(0)
        b = pid_bc // 3
        if tl.load(APPLY_ptr + b) == 0:
            return
        pid_h = tl.program_id(1)
        pid_w = tl.program_id(2)
        offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        mask_w = offs_w < W
        base = (pid_bc.to(tl.int64) * H + pid_h) * W
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for k in tl.static_range(-4, 5):
            kw = tl.load(KER_ptr + b * 9 + (k + 4))
            idx = offs_w + k
            idx = tl.where(idx < 0, -idx, idx)
            idx = tl.where(idx >= W, 2 * (W - 1) - idx, idx)
            acc += tl.load(X_ptr + base + idx, mask=mask_w, other=0.0) * kw
        tl.store(OUT_ptr + base + offs_w, acc, mask=mask_w)

    @triton.jit
    def _sep_blur_v_kernel(
        X_ptr, KER_ptr, APPLY_ptr, OUT_ptr,
        BC, H, W,
        BLOCK_W: tl.constexpr,
    ):
        pid_bc = tl.program_id(0)
        b = pid_bc // 3
        if tl.load(APPLY_ptr + b) == 0:
            return
        pid_h = tl.program_id(1)
        pid_w = tl.program_id(2)
        offs_w = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        mask_w = offs_w < W
        bc_base = pid_bc.to(tl.int64) * H * W
        out_base = bc_base + pid_h.to(tl.int64) * W
        acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        for k in tl.static_range(-4, 5):
            kw = tl.load(KER_ptr + b * 9 + (k + 4))
            ih = pid_h + k
            ih = tl.where(ih < 0, -ih, ih)
            ih = tl.where(ih >= H, 2 * (H - 1) - ih, ih)
            acc += tl.load(X_ptr + bc_base + ih.to(tl.int64) * W + offs_w, mask=mask_w, other=0.0) * kw
        tl.store(OUT_ptr + out_base + offs_w, acc, mask=mask_w)

    _HAS_TRITON_AUG = True
except Exception:
    _HAS_TRITON_AUG = False


def _rgb2hsv(img):
    """Exact port of torchvision.transforms._functional_tensor._rgb2hsv (batched)."""
    r, g, b = img.unbind(dim=-3)
    maxc = torch.max(img, dim=-3).values
    minc = torch.min(img, dim=-3).values

    eqc = maxc == minc
    cr = maxc - minc
    ones = torch.ones_like(maxc)
    s = cr / torch.where(eqc, ones, maxc)
    cr_divisor = torch.where(eqc, ones, cr)
    rc = (maxc - r) / cr_divisor
    gc = (maxc - g) / cr_divisor
    bc = (maxc - b) / cr_divisor

    hr = (maxc == r) * (bc - gc)
    hg = ((maxc == g) & ~(maxc == r)) * (2.0 + rc - bc)
    hb = (~(maxc == g) & ~(maxc == r)) * (4.0 + gc - rc)
    h = hr + hg + hb
    h = torch.fmod((h / 6.0 + 1.0), 1.0)
    return h, s, maxc


def _hsv2rgb(h, s, v):
    """Exact port of torchvision _hsv2rgb, but the one-hot 6-way einsum is replaced by
    where-chains.  The einsum is sum_k onehot_k * a_k = 0 + ... + a_sel + ... + 0, which in IEEE
    float is exactly a_sel, so the selection is bit-identical while never allocating [.,3,6,H,W]."""
    h6 = h * 6.0
    i = torch.floor(h6)
    f = h6 - i
    i = i.to(torch.int32) % 6

    p = torch.clamp(v * (1.0 - s), 0.0, 1.0)
    q = torch.clamp(v * (1.0 - f * s), 0.0, 1.0)
    t = torch.clamp(v * (1.0 - (1.0 - f) * s), 0.0, 1.0)

    # r = [v,q,p,p,t,v][i]; g = [t,v,v,q,p,p][i]; b = [p,p,t,v,v,q][i]
    r = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i < 4, p, torch.where(i == 4, t, v))))
    g = torch.where(i == 0, t, torch.where(i < 3, v, torch.where(i == 3, q, p)))
    b = torch.where(i < 2, p, torch.where(i == 2, t, torch.where(i < 5, v, q)))
    return torch.stack((r, g, b), dim=-3)


def _adj_hue(x, f):
    """torchvision.transforms.functional.adjust_hue, float path, per-sample factor."""
    if _HAS_TRITON_AUG and x.is_cuda and x.dtype == torch.float32 and x.shape[1] == 3:
        x = x.contiguous()
        B, _, H, W = x.shape
        HW = H * W
        BLOCK_HW = 1024
        _triton_adj_hue_kernel[(B, triton.cdiv(HW, BLOCK_HW))](
            x, f.contiguous(), B, HW, BLOCK_HW=BLOCK_HW, num_warps=4,
        )
        return x
    h, s, v = _rgb2hsv(x)
    h = (h + f.view(-1, 1, 1)) % 1.0
    return _hsv2rgb(h, s, v)


_LUMA = (0.299, 0.587, 0.114)


def _color_jitter(x, b=0.4, c=0.4, s=0.2, hue=0.1, p=0.8, order=None):
    B = x.shape[0]
    dev = x.device
    on = (torch.rand(B, 1, 1, 1, device=dev) < p).float()
    use_tri = _HAS_TRITON_AUG and x.is_cuda and x.dtype == torch.float32 and x.shape[1] == 3
    if use_tri:
        x = x.contiguous()
        HW = x.shape[2] * x.shape[3]
        BLOCK_HW = 1024
        grid = (B, triton.cdiv(HW, BLOCK_HW))
        dummy = on.view(B)

    def _b(y):
        f = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * b
        f = 1 + (f - 1) * on
        if use_tri:
            _triton_bcs_kernel[grid](y, f.view(B).contiguous(), dummy, B, HW, MODE=0, BLOCK_HW=BLOCK_HW, num_warps=4)
            return y
        return (y * f).clamp_(0, 1)

    def _c(y):
        f = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * c
        f = 1 + (f - 1) * on
        if use_tri:
            # Per-image mean luminance: sum over H,W then weighted channel sum
            ch_mean = y.mean(dim=(2, 3))
            mg = (ch_mean[:, 0] * _LUMA[0] + ch_mean[:, 1] * _LUMA[1] + ch_mean[:, 2] * _LUMA[2]).contiguous()
            _triton_bcs_kernel[grid](y, f.view(B).contiguous(), mg, B, HW, MODE=1, BLOCK_HW=BLOCK_HW, num_warps=4)
            return y
        g = (y[:, 0:1] * _LUMA[0] + y[:, 1:2] * _LUMA[1] + y[:, 2:3] * _LUMA[2]).mean((2, 3), keepdim=True)
        return (g + (y - g) * f).clamp_(0, 1)

    def _s(y):
        f = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * s
        f = 1 + (f - 1) * on
        if use_tri:
            _triton_bcs_kernel[grid](y, f.view(B).contiguous(), dummy, B, HW, MODE=2, BLOCK_HW=BLOCK_HW, num_warps=4)
            return y
        g = y[:, 0:1] * _LUMA[0] + y[:, 1:2] * _LUMA[1] + y[:, 2:3] * _LUMA[2]
        return (g + (y - g) * f).clamp_(0, 1)

    def _h(y):
        # exact torchvision adjust_hue semantics (RGB->HSV, wrap H, HSV->RGB), verified to
        # 0.0 max abs error vs torchvision.transforms.functional.adjust_hue including the
        # achromatic case. Replaces v1's YIQ-rotation approximation.
        f = (torch.rand(B, device=dev) * 2 - 1) * hue * on.view(B)
        return _adj_hue(y, f)

    ops = [_b, _c, _s, _h]
    for k in (order if order is not None else torch.randperm(4).tolist()):
        x = ops[k](x)
    return x


def _grayscale(x, p=0.2):
    B = x.shape[0]
    m = (torch.rand(B, 1, 1, 1, device=x.device) < p).float()
    if _HAS_TRITON_AUG and x.is_cuda and x.dtype == torch.float32 and x.shape[1] == 3:
        x = x.contiguous()
        HW = x.shape[2] * x.shape[3]
        BLOCK_HW = 1024
        mv = m.view(B).contiguous()
        _triton_bcs_kernel[(B, triton.cdiv(HW, BLOCK_HW))](x, mv, mv, B, HW, MODE=3, BLOCK_HW=BLOCK_HW, num_warps=4)
        return x
    g = x[:, 0:1] * _LUMA[0] + x[:, 1:2] * _LUMA[1] + x[:, 2:3] * _LUMA[2]
    return x * (1 - m) + g * m


def _blur(x, k=9, smin=0.1, smax=2.0, p=1.0, inplace=False):
    """Separable depthwise 9x9 with PER-SAMPLE sigma (bit-identical Triton path on CUDA)."""
    B, C, H, W = x.shape
    dev = x.device
    sig = torch.rand(B, device=dev) * (smax - smin) + smin
    if p < 1.0:
        apply = torch.rand(B, device=dev) < p
    else:
        apply = None

    if _HAS_TRITON_AUG and x.is_cuda and x.dtype == torch.float32 and k == 9 and C == 3:
        x = x.contiguous()
        apply_u8 = torch.ones(B, dtype=torch.uint8, device=dev) if apply is None else apply.to(torch.uint8)
        t = torch.arange(-4, 5, device=dev, dtype=torch.float32)
        ker = torch.exp(-(t.view(1, 9) ** 2) / (2.0 * sig.view(B, 1) ** 2))
        ker = (ker / ker.sum(1, keepdim=True)).contiguous()
        tmp = torch.empty_like(x)
        out = x if inplace else x.clone()
        BLOCK_W = 128 if W >= 128 else 64
        grid = (B * C, H, triton.cdiv(W, BLOCK_W))
        _sep_blur_h_kernel[grid](x, ker, apply_u8, tmp, B * C, H, W, BLOCK_W=BLOCK_W, num_warps=4)
        _sep_blur_v_kernel[grid](tmp, ker, apply_u8, out, B * C, H, W, BLOCK_W=BLOCK_W, num_warps=4)
        return out

    if apply is not None:
        sig = torch.where(apply, sig, torch.full_like(sig, 1e-6))   # ~identity kernel
    r = k // 2
    t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    ker = torch.exp(-(t.view(1, k) ** 2) / (2 * sig.view(B, 1) ** 2))
    ker = ker / ker.sum(1, keepdim=True)                             # [B,k]
    ker = ker.view(B, 1, 1, k).repeat_interleave(C, dim=0)           # [B*C,1,1,k]
    y = x.reshape(1, B * C, H, W)
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode='reflect'), ker, groups=B * C)
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode='reflect'), ker.transpose(2, 3), groups=B * C)
    return y.reshape(B, C, H, W)


def _solarize(x, thr=0.5, p=0.2):
    B = x.shape[0]
    m = (torch.rand(B, 1, 1, 1, device=x.device) < p)
    return torch.where(m & (x >= thr), 1.0 - x, x)


class FastCropAugment(nn.Module):
    """Drop-in replacement for data/gpu_augment.py::GPUCropAugment."""

    def __init__(self, global_size=224, local_size=96, n_local_crops=8,
                 global_scale=(0.32, 1.0), local_scale=(0.05, 0.32),
                 ratio=(3.0 / 4.0, 4.0 / 3.0),
                 mean=(0.6816, 0.5640, 0.7232), std=(0.1617, 0.1714, 0.1389)):
        super().__init__()
        self.G, self.L, self.n_local = global_size, local_size, n_local_crops
        self.gs, self.ls, self.ratio = global_scale, local_scale, ratio
        self._mean_t = tuple(float(v) for v in mean)
        self._inv_std_t = tuple(1.0 / float(v) for v in std)
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def _norm(self, x, solarize_p=0.0):
        if _HAS_TRITON_AUG and x.is_cuda and x.dtype == torch.float32 and x.shape[1] == 3:
            x = x.contiguous()
            B, _, H, W = x.shape
            HW = H * W
            BLOCK_HW = 1024
            do_sol = solarize_p > 0.0
            sol_u8 = (torch.rand(B, device=x.device) < solarize_p).to(torch.uint8) if do_sol else x
            _triton_sol_norm_kernel[(B, triton.cdiv(HW, BLOCK_HW))](
                x, sol_u8,
                self._mean_t[0], self._mean_t[1], self._mean_t[2],
                self._inv_std_t[0], self._inv_std_t[1], self._inv_std_t[2],
                B, HW, DO_SOL=do_sol, BLOCK_HW=BLOCK_HW, num_warps=4,
            )
            return x
        if solarize_p > 0.0:
            x = _solarize(x, p=solarize_p)
        return (x - self.mean) / self.std

    @torch.no_grad()
    def forward(self, raw_u8):
        x = raw_u8.float().div(255.0)
        N = x.shape[0]

        # ---- 2 global crops, one grid_sample ----
        g = _multi_crop(x, 2, self.G, self.gs, self.ratio)           # [2N,3,G,G]
        g = _color_jitter(g)
        g = _grayscale(g)
        g1, g2 = g[:N], g[N:]
        g1 = _blur(g1, p=1.0, inplace=True)                          # global_1: blur ALWAYS
        g2 = _blur(g2, p=0.1, inplace=True)                          # global_2: p=0.1
        out = [self._norm(g1), self._norm(g2, solarize_p=0.2)]

        # ---- 8 local crops, one grid_sample ----
        l = _multi_crop(x, self.n_local, self.L, self.ls, self.ratio)   # [8N,3,L,L]
        l = _color_jitter(l)
        l = _grayscale(l)
        l = _blur(l, p=0.5, inplace=True)
        l = self._norm(l)
        for i in range(self.n_local):
            out.append(l[i * N:(i + 1) * N])
        return out
