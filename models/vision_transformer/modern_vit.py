"""
Modern Vision Transformer with xformers memory-efficient attention.
Supports sequence packing, register tokens, and masking for DINOv2.
"""

import math
from functools import partial
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import PatchDropout, trunc_normal_

import xformers.ops as xops
from xformers.ops import fmha

from timm.models._manipulate import checkpoint_seq

try:
    from .triton_kernels import fast_layer_norm as _triton_fast_ln
    from .triton_kernels import fused_layerscale_residual_add as _triton_layerscale_res
    from .triton_kernels import fused_layerscale_residual_add_scaled as _triton_layerscale_res_scaled
except Exception:
    _triton_fast_ln = None
    _triton_layerscale_res = None
    _triton_layerscale_res_scaled = None

try:
    from .fp8_train import (
        fp8_train_ln_linear as _fp8_train_ln_linear,
        fp8_train_linear as _fp8_train_linear,
        fp8_train_ln_mlp as _fp8_train_ln_mlp,
        fp8_scout_ln_linear_op as _fp8_scout_ln_linear,
        fp8_scout_linear_op as _fp8_scout_linear,
        fp8_scout_ln_mlp_op as _fp8_scout_ln_mlp,
    )
except Exception:
    _fp8_train_ln_linear = None
    _fp8_train_linear = None
    _fp8_train_ln_mlp = None
    _fp8_scout_ln_linear = None
    _fp8_scout_linear = None
    _fp8_scout_ln_mlp = None

try:
    from models.fp8_scout import is_fp8_scout_on as _is_fp8_scout_on
except Exception:
    _is_fp8_scout_on = None

# Cache for attention bias to avoid recomputation
attn_bias_cache = {}


def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Per-sample stochastic depth. No-op in eval or when drop_prob=0."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Per-sample stochastic depth (drops whole residual branch)."""
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def get_attn_bias_and_cat(x_list, branges=None):
    """
    Pack multiple sequences and create block-diagonal attention mask.
    
    Args:
        x_list: List of tensors, each [B,N,D], N can differ
        branges: Optional batch ranges for stochastic depth
        
    Returns:
        attn_bias: Block diagonal matrix (BlockDiagonalMask)
        cat_tensors: Packed tensor [1, total_tokens, D]
    """
    batch_sizes = [x.shape[0] for x in x_list]
    
    # Create tuple of shapes for caching
    all_shapes = tuple((b, x.shape[1]) for b, x in zip(batch_sizes, x_list))
    
    if all_shapes not in attn_bias_cache:
        seqlens = []
        for b, x in zip(batch_sizes, x_list):
            for _ in range(b):
                seqlens.append(x.shape[1])
        
        attn_bias = fmha.BlockDiagonalMask.from_seqlens(seqlens)
        attn_bias._batch_sizes = batch_sizes
        attn_bias_cache[all_shapes] = attn_bias
    
    # Concatenate all tensors
    tensors_bs1 = tuple(x.reshape(1, -1, x.shape[-1]) for x in x_list)
    cat_tensors = torch.cat(tensors_bs1, dim=1)
    
    return attn_bias_cache[all_shapes], cat_tensors


class PatchEmbed(nn.Module):
    """Convert image into patch embeddings with optional dual normalization."""
    def __init__(
        self, 
        img_size, 
        patch_size, 
        in_channels=3, 
        embed_dim=768, 
        dual_norm=False, 
        norm_layer=None
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.n_patches = (img_size // patch_size)**2
        self.dual_norm = dual_norm
        
        self.project = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        
        if dual_norm and norm_layer is not None:
            self.pre_norm = norm_layer(in_channels)
            self.post_norm = norm_layer(embed_dim)
        else:
            self.pre_norm = nn.Identity()
            self.post_norm = nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        
        if self.dual_norm:
            x_flat = x.flatten(2).transpose(1, 2)
            x_flat = self.pre_norm(x_flat)
            x = x_flat.transpose(1, 2).reshape(B, C, H, W)
        
        x = self.project(x)
        x = x.flatten(2).transpose(1, 2)
        
        if self.dual_norm:
            x = self.post_norm(x)
            
        return x


class SwiGLUFFN(nn.Module):
    """Optimized SwiGLU implementation."""
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = None,
        drop: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        hidden = self.drop(hidden)
        return self.w3(hidden)


class SwiGLUFFNFused(SwiGLUFFN):
    """SwiGLU with optimized hidden dimension sizing."""
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = None,
        drop: float = 0.0,
        bias: bool = True,
    ):
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        hidden_features = (int(hidden_features * 2 / 3) + 7) // 8 * 8
        super().__init__(
            in_features=in_features,
            hidden_features=hidden_features,
            out_features=out_features,
            bias=bias,
        )


class Mlp(nn.Module):
    """Standard MLP FFN (Linear -> act -> Linear). DINOv2 ssl_default uses this
    in place of SwiGLU. Drop-in for `mlp_layer`: same call signature as
    SwiGLUFFNFused (in_features / hidden_features / out_features / drop / bias);
    act_layer defaults to GELU since the TransformerBlock call does not pass it."""
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer: Callable[..., nn.Module] = nn.GELU,
        drop: float = 0.0,
        bias: bool = True,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer block with xformers attention and SwiGLU MLP."""
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.,
        qkv_bias=False,
        qk_norm=False,
        proj_drop=0.,
        attn_drop=0.,
        init_values=None,
        drop_path=0.,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        mlp_layer=None,
        mlp_bias=True,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        
        if qk_norm:
            self.q_norm = nn.LayerNorm(self.head_dim, bias=False)
            self.k_norm = nn.LayerNorm(self.head_dim, bias=False)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
        
        self.drop_path_prob = float(drop_path)
        self._inv_keep = (1.0 / (1.0 - self.drop_path_prob)) if (0.0 < self.drop_path_prob < 1.0) else 1.0
        self.drop_path = nn.Identity() if drop_path == 0. else DropPath(drop_path)
        self.norm2 = norm_layer(dim)
        self._use_triton_ln = isinstance(self.norm1, nn.LayerNorm) and isinstance(self.norm2, nn.LayerNorm)
        self._use_triton_qknorm = isinstance(self.q_norm, nn.LayerNorm) and isinstance(self.k_norm, nn.LayerNorm)
        
        mlp_layer = mlp_layer or SwiGLUFFNFused
        mlp_hidden_dim = int(dim * mlp_ratio)
        
        self.mlp = mlp_layer(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            out_features=dim,
            drop=proj_drop,
            bias=mlp_bias,
        )
        
        if init_values is not None:
            self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
            self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        else:
            self.gamma_1 = None
            self.gamma_2 = None

        self.fp8_training = False
        _proj_drop_zero = isinstance(self.proj_drop, nn.Identity) or (
            isinstance(self.proj_drop, nn.Dropout) and self.proj_drop.p == 0.0
        )
        self._fp8_attn_ok = (
            isinstance(self.norm1, nn.LayerNorm)
            and _proj_drop_zero
            and (self.qkv.in_features % 16 == 0)
            and (self.qkv.out_features % 16 == 0)
            and (self.proj.out_features % 16 == 0)
        )
        _mlp_drop = getattr(self.mlp, "drop", nn.Identity())
        _mlp_drop_zero = isinstance(_mlp_drop, nn.Identity) or (
            isinstance(_mlp_drop, nn.Dropout) and _mlp_drop.p == 0.0
        )
        self._fp8_mlp_ok = (
            isinstance(self.mlp, Mlp)
            and isinstance(self.mlp.act, nn.GELU)
            and getattr(self.mlp.act, "approximate", "none") == "none"
            and _mlp_drop_zero
            and isinstance(self.norm2, nn.LayerNorm)
            and (self.mlp.fc1.in_features % 16 == 0)
            and (self.mlp.fc1.out_features % 16 == 0)
            and (self.mlp.fc2.out_features % 16 == 0)
        )

    def _attn_branch_train(self, x, attn_bias=None):
        """Training attention branch for a survived DropPath draw (scale = 1 / (1 - drop_path_prob))."""
        shortcut = x
        B, N, C = x.shape
        use_bf16 = x.is_cuda and torch.is_autocast_enabled() and (torch.get_autocast_dtype("cuda") == torch.bfloat16)

        if self.fp8_training and self._fp8_attn_ok and _fp8_train_ln_linear is not None and x.is_cuda:
            qkv = _fp8_train_ln_linear(x, self.norm1, self.qkv).reshape(B, N, 3, self.num_heads, self.head_dim)
        else:
            if x.is_cuda and _triton_fast_ln is not None and self._use_triton_ln:
                x_n = _triton_fast_ln(x, self.norm1, out_bf16=use_bf16)
            else:
                x_n = self.norm1(x)
            qkv = self.qkv(x_n).reshape(B, N, 3, self.num_heads, self.head_dim)

        q, k, v = qkv.unbind(dim=2)
        if x.is_cuda and _triton_fast_ln is not None and self._use_triton_qknorm:
            qk_bf16 = (v.dtype == torch.bfloat16)
            q = _triton_fast_ln(q, self.q_norm, out_bf16=qk_bf16)
            k = _triton_fast_ln(k, self.k_norm, out_bf16=qk_bf16)
            if not qk_bf16:
                q = q.to(v.dtype)
                k = k.to(v.dtype)
        else:
            q = self.q_norm(q).to(v.dtype)
            k = self.k_norm(k).to(v.dtype)

        attn_out = xops.memory_efficient_attention(q, k, v, attn_bias=attn_bias, scale=self.scale).reshape(B, N, C)
        if self.fp8_training and self._fp8_attn_ok and _fp8_train_linear is not None and x.is_cuda:
            proj_out = _fp8_train_linear(attn_out, self.proj)
        else:
            proj_out = self.proj_drop(self.proj(attn_out))

        scale = self._inv_keep
        if self.gamma_1 is not None:
            if x.is_cuda and _triton_layerscale_res_scaled is not None:
                return _triton_layerscale_res_scaled(shortcut, proj_out, self.gamma_1, scale)
            return shortcut + (self.gamma_1 * proj_out) * scale
        return shortcut + proj_out * scale

    def _mlp_branch_train(self, x):
        """Training MLP branch for a survived DropPath draw (scale = 1 / (1 - drop_path_prob))."""
        use_bf16 = x.is_cuda and torch.is_autocast_enabled() and (torch.get_autocast_dtype("cuda") == torch.bfloat16)

        if self.fp8_training and self._fp8_mlp_ok and _fp8_train_ln_mlp is not None and x.is_cuda:
            mlp_out = _fp8_train_ln_mlp(x, self.norm2, self.mlp)
        else:
            if x.is_cuda and _triton_fast_ln is not None and self._use_triton_ln:
                x_n = _triton_fast_ln(x, self.norm2, out_bf16=use_bf16)
            else:
                x_n = self.norm2(x)
            mlp_out = self.mlp(x_n)

        scale = self._inv_keep
        if self.gamma_2 is not None:
            if x.is_cuda and _triton_layerscale_res_scaled is not None:
                return _triton_layerscale_res_scaled(x, mlp_out, self.gamma_2, scale)
            return x + (self.gamma_2 * mlp_out) * scale
        return x + mlp_out * scale

    def _both_branches_train(self, x, attn_bias=None):
        """Run both survived branches under one checkpoint boundary (1 saved tensor instead of 2)."""
        x = self._attn_branch_train(x, attn_bias)
        return self._mlp_branch_train(x)

    def _eval_forward(self, x, attn_bias=None):
        """Clean eval / no-grad forward (Inductor fuses BF16 teacher with zero graph breaks)."""
        shortcut = x
        x = self.norm1(x)
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)
        x = xops.memory_efficient_attention(q, k, v, attn_bias=attn_bias, scale=self.scale).reshape(B, N, C)
        x = self.proj_drop(self.proj(x))
        if self.gamma_1 is not None:
            x = shortcut + self.gamma_1 * x
        else:
            x = shortcut + x
        mlp_out = self.mlp(self.norm2(x))
        if self.gamma_2 is not None:
            x = x + self.gamma_2 * mlp_out
        else:
            x = x + mlp_out
        return x

    def _scout_fp8_mlp_forward(
        self, x, attn_bias,
        qkv_w8, qkv_sw, qkv_b,
        proj_w8, proj_sw, proj_b,
        fc1_w8, fc1_sw, fc1_b,
        fc2_w8, fc2_sw, fc2_b,
    ):
        """Fused FP8 scout forward (LN->FP8 + _scaled_mm + GELU->FP8); weights passed as args for 0 Dynamo recompiles."""
        shortcut = x
        B, N, C = x.shape
        qkv = _fp8_scout_ln_linear(
            x, self.norm1.weight, self.norm1.bias, float(self.norm1.eps),
            qkv_w8, qkv_sw, qkv_b,
        ).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = self.q_norm(q).to(v.dtype)
        k = self.k_norm(k).to(v.dtype)
        x = xops.memory_efficient_attention(q, k, v, attn_bias=attn_bias, scale=self.scale).reshape(B, N, C)
        x = _fp8_scout_linear(x, proj_w8, proj_sw, proj_b)
        if self.gamma_1 is not None:
            x = shortcut + self.gamma_1 * x
        else:
            x = shortcut + x
        mlp_out = _fp8_scout_ln_mlp(
            x, self.norm2.weight, self.norm2.bias, float(self.norm2.eps),
            fc1_w8, fc1_sw, fc1_b,
            fc2_w8, fc2_sw, fc2_b,
        )
        if self.gamma_2 is not None:
            x = x + self.gamma_2 * mlp_out
        else:
            x = x + mlp_out
        return x

    def forward(self, x, attn_bias=None):
        """
        Args:
            x: Either [B,N,D] for regular or [1,total_tokens,D] for packed
            attn_bias: None for regular, BlockDiagonalMask for packed
        """
        if not torch.is_grad_enabled():
            if (
                _is_fp8_scout_on is not None
                and _is_fp8_scout_on()
                and getattr(self.qkv, "_w8", None) is not None
                and self._fp8_attn_ok
                and self._fp8_mlp_ok
                and _fp8_scout_ln_mlp is not None
                and x.is_cuda
            ):
                return self._scout_fp8_mlp_forward(
                    x, attn_bias,
                    self.qkv._w8, self.qkv._s_w, self.qkv._b_bf16,
                    self.proj._w8, self.proj._s_w, self.proj._b_bf16,
                    self.mlp.fc1._w8, self.mlp.fc1._s_w, self.mlp.fc1._b_bf16,
                    self.mlp.fc2._w8, self.mlp.fc2._s_w, self.mlp.fc2._b_bf16,
                )
            return self._eval_forward(x, attn_bias)

        if self.drop_path_prob == 0.0:
            x = self._attn_branch_train(x, attn_bias)
            return self._mlp_branch_train(x)

        use_triton = x.is_cuda
        use_bf16 = use_triton and torch.is_autocast_enabled() and (torch.get_autocast_dtype("cuda") == torch.bfloat16)
        shortcut = x
        B, N, C = x.shape

        if self.fp8_training and self._fp8_attn_ok and _fp8_train_ln_linear is not None and use_triton:
            qkv = _fp8_train_ln_linear(x, self.norm1, self.qkv).reshape(B, N, 3, self.num_heads, self.head_dim)
        else:
            if use_triton and _triton_fast_ln is not None and self._use_triton_ln:
                x_n = _triton_fast_ln(x, self.norm1, out_bf16=use_bf16)
            else:
                x_n = self.norm1(x)
            qkv = self.qkv(x_n).reshape(B, N, 3, self.num_heads, self.head_dim)

        q, k, v = qkv.unbind(dim=2)
        if use_triton and _triton_fast_ln is not None and self._use_triton_qknorm:
            qk_bf16 = (v.dtype == torch.bfloat16)
            q = _triton_fast_ln(q, self.q_norm, out_bf16=qk_bf16)
            k = _triton_fast_ln(k, self.k_norm, out_bf16=qk_bf16)
            if not qk_bf16:
                q = q.to(v.dtype)
                k = k.to(v.dtype)
        else:
            q = self.q_norm(q).to(v.dtype)
            k = self.k_norm(k).to(v.dtype)

        x = xops.memory_efficient_attention(q, k, v, attn_bias=attn_bias, scale=self.scale).reshape(B, N, C)
        if self.fp8_training and self._fp8_attn_ok and _fp8_train_linear is not None and use_triton:
            x = _fp8_train_linear(x, self.proj)
        else:
            x = self.proj_drop(self.proj(x))

        if self.gamma_1 is not None:
            if use_triton and _triton_layerscale_res is not None:
                x = _triton_layerscale_res(shortcut, x, self.gamma_1, self.drop_path_prob, self.training)
            else:
                x = shortcut + self.drop_path(self.gamma_1 * x)
        else:
            x = shortcut + self.drop_path(x)

        if self.fp8_training and self._fp8_mlp_ok and _fp8_train_ln_mlp is not None and use_triton:
            mlp_out = _fp8_train_ln_mlp(x, self.norm2, self.mlp)
        else:
            if use_triton and _triton_fast_ln is not None and self._use_triton_ln:
                x_norm2 = _triton_fast_ln(x, self.norm2, out_bf16=use_bf16)
            else:
                x_norm2 = self.norm2(x)
            mlp_out = self.mlp(x_norm2)

        if self.gamma_2 is not None:
            if use_triton and _triton_layerscale_res is not None:
                x = _triton_layerscale_res(x, mlp_out, self.gamma_2, self.drop_path_prob, self.training)
            else:
                x = x + self.drop_path(self.gamma_2 * mlp_out)
        else:
            x = x + self.drop_path(mlp_out)

        return x


class VisionTransformer(nn.Module):
    """
    Modern Vision Transformer with:
    - XFormers memory-efficient attention
    - SwiGLU MLP activation
    - Dynamic position embeddings
    - Register tokens
    - Mask token for DINOv2 training
    - Sequence packing support
    """
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        global_pool="token",
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        mlp_bias=True,
        qk_norm=False,
        dual_norm=False,
        class_token=True,
        no_embed_class=False,
        pre_norm=False,
        fc_norm=None,
        drop_rate=0.0,
        pos_drop_rate=0.0,
        patch_drop_rate=0.0,
        proj_drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.4,
        drop_path_uniform=False,
        weight_init="",
        norm_layer=None,
        act_layer=None,
        block_fn=TransformerBlock,
        mlp_layer=SwiGLUFFNFused,
        num_register_tokens=4,
        layerscale_init=None,
    ):
        super().__init__()
        assert global_pool in ("", "avg", "token")
        assert class_token or global_pool != "token"
        
        use_fc_norm = global_pool == "avg" if fc_norm is None else fc_norm
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.global_pool = global_pool
        self.num_features = self.embed_dim = embed_dim
        self.num_prefix_tokens = 1 if class_token else 0 
        self.no_embed_class = no_embed_class
        self.numregisters = num_register_tokens

        # Mask token for DINOv2
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

        # Patch embedding
        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_chans,
            embed_dim=embed_dim,
            dual_norm=dual_norm,
            norm_layer=norm_layer,
        )

        self.grad_checkpointing = False
        self.grad_checkpoint_blocks = None
        self.grad_checkpoint_skip_last_branches = 0
        self.drop_path_skip_mode = "balanced"
        self.fp8_training = False
        self._blocks_compiled = False
        self._dp_shared_seed = 1337
        self._dp_shared_gen = None
        self._drop_path_uniform_flag = bool(drop_path_uniform)
        self._drop_path_rate = float(drop_path_rate)
        
        if isinstance(img_size, tuple):
            num_patches = (img_size[0] // patch_size) * (img_size[1] // patch_size)
        else:
            num_patches = (img_size // patch_size) ** 2

        # Token embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))

        # Position embeddings
        embed_len = num_patches if no_embed_class else num_patches + self.num_prefix_tokens
        self.pos_embed = nn.Parameter(torch.randn(1, embed_len, embed_dim) * 0.02)
        
        # Dropouts
        self.pos_drop = nn.Dropout(p=pos_drop_rate)
        self.patch_drop = PatchDropout(
            patch_drop_rate,
            num_prefix_tokens=self.num_prefix_tokens,
        ) if patch_drop_rate > 0 else nn.Identity()
        
        self.norm_pre = norm_layer(embed_dim) if pre_norm else nn.Identity()

        # Stochastic depth
        if drop_path_uniform:
            dpr = [drop_path_rate] * depth   # canonical DINOv2: flat across depth
        else:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # CaiT ramp

        # LayerScale initialization
        if layerscale_init is not None:
            layer_init_values = [layerscale_init] * depth
        else:
            layer_init_values = []
            for i in range(depth):
                if depth < 18:
                    layer_init_values.append(0.1)
                elif depth < 24:
                    layer_init_values.append(1e-5)
                else:
                    layer_init_values.append(1e-6)
        
        # Transformer blocks
        self.blocks = nn.Sequential(*[
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                mlp_bias=mlp_bias,
                qk_norm=qk_norm,
                init_values=layer_init_values[i],
                proj_drop=proj_drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                mlp_layer=mlp_layer,
            )
            for i in range(depth)
        ])
        
        # Final normalization
        self.norm = norm_layer(embed_dim) if not use_fc_norm else nn.Identity()
        self.fc_norm = norm_layer(embed_dim) if use_fc_norm else nn.Identity()

        if weight_init != "skip":
            self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.normal_(self.cls_token, std=1e-6)
        nn.init.normal_(self.register_tokens, std=1e-6)
        nn.init.normal_(self.mask_token, std=1e-6)
        
        self.apply(self._init_module_weights)
    
    def _init_module_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    
    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token", "register_tokens", "mask_token"}
    
    @torch.jit.ignore
    def set_grad_checkpointing(self, enable=True, num_blocks=None, skip_last_branches=0):
        self.grad_checkpointing = bool(enable)
        self.grad_checkpoint_blocks = num_blocks
        self.grad_checkpoint_skip_last_branches = max(0, int(skip_last_branches))

    @torch.jit.ignore
    def set_drop_path_skip_mode(self, mode: str = "balanced"):
        if mode not in ("balanced", "independent", "off"):
            raise ValueError(f"drop_path_skip_mode must be 'balanced', 'independent', or 'off', got {mode!r}")
        self.drop_path_skip_mode = mode

    @torch.jit.ignore
    def seed_drop_path_shared(self, seed: int):
        self._dp_shared_seed = int(seed)
        self._dp_shared_gen = None

    @torch.jit.ignore
    def set_fp8_training(self, enable: bool = True):
        self.fp8_training = bool(enable)
        for blk in self.blocks:
            blk.fp8_training = self.fp8_training

    @torch.jit.ignore
    def compile_blocks(self):
        """Compile per-branch training, eval, and fused FP8 scout block methods (0 graph breaks)."""
        import torch._dynamo
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        for blk in self.blocks:
            blk._attn_branch_train = torch.compile(blk._attn_branch_train, dynamic=False)
            blk._mlp_branch_train = torch.compile(blk._mlp_branch_train, dynamic=False)
            blk._eval_forward = torch.compile(blk._eval_forward, dynamic=False)
            if blk._fp8_attn_ok and blk._fp8_mlp_ok and _fp8_scout_ln_mlp is not None:
                blk._scout_fp8_mlp_forward = torch.compile(blk._scout_fp8_mlp_forward, dynamic=False)
            blk.forward = torch.compile(blk.forward, dynamic=False)
        self._blocks_compiled = True

    def _sample_drop_path_keeps(self):
        """Sample (keep_attn, keep_mlp) boolean lists of length L for packed B=1 DropPath skipping.
        - 'balanced' (uniform drop_path): shares K_attn, K_mlp ~ Binomial(L, 1-p) across ranks via
          a deterministic CPU generator and draws rank-local random subsets via torch.randperm(L).
          Each GPU sees the exact i.i.d. Bernoulli(1-p)^L joint distribution with 0 straggler skew.
        - 'independent' (or CaiT ramp): draws independent per-branch Bernoulli(1 - p_i) on CPU."""
        L = len(self.blocks)
        if self.drop_path_skip_mode == "balanced" and self._drop_path_uniform_flag and (0.0 < self._drop_path_rate < 1.0):
            if self._dp_shared_gen is None:
                self._dp_shared_gen = torch.Generator(device="cpu").manual_seed(self._dp_shared_seed)
            keep_prob = 1.0 - self._drop_path_rate
            k_attn = int((torch.rand(L, generator=self._dp_shared_gen) < keep_prob).sum().item())
            k_mlp = int((torch.rand(L, generator=self._dp_shared_gen) < keep_prob).sum().item())
            perm_a = torch.randperm(L).tolist()
            perm_m = torch.randperm(L).tolist()
            keep_attn = [False] * L
            keep_mlp = [False] * L
            for idx in perm_a[:k_attn]:
                keep_attn[idx] = True
            for idx in perm_m[:k_mlp]:
                keep_mlp[idx] = True
            return keep_attn, keep_mlp

        ua = torch.rand(L).tolist()
        um = torch.rand(L).tolist()
        keep_attn = [(blk.drop_path_prob == 0.0) or (ua[i] < (1.0 - blk.drop_path_prob)) for i, blk in enumerate(self.blocks)]
        keep_mlp = [(blk.drop_path_prob == 0.0) or (um[i] < (1.0 - blk.drop_path_prob)) for i, blk in enumerate(self.blocks)]
        return keep_attn, keep_mlp

    def interpolate_pos_embed(self, x, h, w):
        """Interpolate position embeddings for different image sizes."""
        num_patches = x.shape[1] - 1
        N = self.pos_embed.shape[1] - 1
        
        if num_patches == N:
            return self.pos_embed
            
        class_pos_embed = self.pos_embed[:, 0:1]
        patch_pos_embed = self.pos_embed[:, 1:]
        
        dim = x.shape[-1]
        w0 = w // self.patch_embed.patch_size
        h0 = h // self.patch_embed.patch_size
        
        w0, h0 = w0 + 0.1, h0 + 0.1
        
        patch_pos_embed = nn.functional.interpolate(
            patch_pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
            scale_factor=(w0 / math.sqrt(N), h0 / math.sqrt(N)),
            mode='bicubic',
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim)
        
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    def prepare_tokens_with_masks(self, x, token_masks=None):
        """Prepare tokens with optional masking for DINOv2."""
        B, C, H, W = x.shape
        x = self.patch_embed(x)
        
        if token_masks is not None:
            x = torch.where(token_masks.unsqueeze(-1), 
                            self.mask_token.to(x.dtype).unsqueeze(0), 
                            x)
        
        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.interpolate_pos_embed(x, H, W)
        
        reg_tokens = self.register_tokens.expand(B, -1, -1)
        x = torch.cat((x[:, 0:1], reg_tokens, x[:, 1:]), dim=1)
        
        return self.pos_drop(x)

    def prepare_tokens(self, x):
        """Prepare tokens with register tokens and position embeddings."""
        B, C, H, W = x.shape 
        
        x = self.patch_embed(x)
        
        cls_token = self.cls_token.expand(B, -1, -1) if self.cls_token is not None else torch.zeros(B, 0, self.embed_dim, device=x.device)
        x = torch.cat((cls_token, x), dim=1) if self.cls_token is not None else x
        
        pos_embed = self.interpolate_pos_embed(x, H, W)
        x = x + pos_embed
        
        reg_tokens = self.register_tokens.expand(B, -1, -1)
        if self.cls_token is not None:
            x = torch.cat((x[:, 0:1], reg_tokens, x[:, 1:]), dim=1)
        else:
            x = torch.cat((reg_tokens, x), dim=1)
        
        return self.pos_drop(x)

    def get_intermediate_layers(self, x):
        """Extract features at specified points in the network."""
        x = self.prepare_tokens(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)

        features = []
        total_blocks = len(self.blocks)
        extraction_points = [
            (total_blocks // 4) - 1, 
            (total_blocks // 2) - 1, 
            (3 * total_blocks // 4) - 1, 
            total_blocks - 1
        ]

        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in extraction_points:
                features.append(x)

        return features        
    
    def forward_features(self, x):
        """Forward pass through features."""
        x = self.prepare_tokens(x)
        x = self.patch_drop(x)
        x = self.norm_pre(x)
        
        x = self.blocks(x)
            
        x = self.norm(x)
        return x

    def forward_features_list(self, x, masks_list):
        """
        Process multiple crops using sequence packing.
        
        Args:
            x: list of image tensors
            masks_list: list of mask tensors (can be None)
            
        Returns:
            List of output dictionaries, one per crop type
        """
        x_packed = []
        for img, masks in zip(x, masks_list):
            if masks is not None:
                x_prep = self.prepare_tokens_with_masks(img, masks)
            else:
                x_prep = self.prepare_tokens(img)
            x_packed.append(x_prep)

        attn_bias, x_cat = get_attn_bias_and_cat(x_packed)
        ext_compiled = (
            (not self._blocks_compiled)
            and len(self.blocks) > 0
            and hasattr(self.blocks[0].forward, "_torchdynamo_orig_callable")
        )
        if not torch.is_grad_enabled():
            if ext_compiled:
                for blk in self.blocks:
                    x_cat = blk(x_cat, attn_bias=attn_bias)
            elif (
                _is_fp8_scout_on is not None
                and _is_fp8_scout_on()
                and len(self.blocks) > 0
                and getattr(self.blocks[0].qkv, "_w8", None) is not None
                and x_cat.is_cuda
            ):
                for blk in self.blocks:
                    if blk._fp8_attn_ok and blk._fp8_mlp_ok and _fp8_scout_ln_mlp is not None:
                        x_cat = blk._scout_fp8_mlp_forward(
                            x_cat, attn_bias,
                            blk.qkv._w8, blk.qkv._s_w, blk.qkv._b_bf16,
                            blk.proj._w8, blk.proj._s_w, blk.proj._b_bf16,
                            blk.mlp.fc1._w8, blk.mlp.fc1._s_w, blk.mlp.fc1._b_bf16,
                            blk.mlp.fc2._w8, blk.mlp.fc2._s_w, blk.mlp.fc2._b_bf16,
                        )
                    else:
                        x_cat = blk._eval_forward(x_cat, attn_bias)
            else:
                for blk in self.blocks:
                    x_cat = blk._eval_forward(x_cat, attn_bias)
        else:
            use_ckpt = self.grad_checkpointing and not torch.jit.is_scripting()
            can_skip_dp = (
                self.training
                and x_cat.shape[0] == 1
                and self.drop_path_skip_mode != "off"
                and self._drop_path_rate > 0.0
                and not ext_compiled
            )
            if can_skip_dp:
                keep_attn, keep_mlp = self._sample_drop_path_keeps()
                active_blocks = [
                    (idx, blk, keep_attn[idx], keep_mlp[idx])
                    for idx, blk in enumerate(self.blocks)
                    if keep_attn[idx] or keep_mlp[idx]
                ]
                if use_ckpt:
                    if self.grad_checkpoint_blocks is not None:
                        n_ckpt = int(self.grad_checkpoint_blocks)
                        for idx, blk, ka, km in active_blocks:
                            if idx < n_ckpt:
                                if ka and km:
                                    x_cat = torch.utils.checkpoint.checkpoint(
                                        blk._both_branches_train, x_cat, attn_bias, use_reentrant=False
                                    )
                                elif ka:
                                    x_cat = torch.utils.checkpoint.checkpoint(
                                        blk._attn_branch_train, x_cat, attn_bias, use_reentrant=False
                                    )
                                else:
                                    x_cat = torch.utils.checkpoint.checkpoint(
                                        blk._mlp_branch_train, x_cat, use_reentrant=False
                                    )
                            else:
                                if ka:
                                    x_cat = blk._attn_branch_train(x_cat, attn_bias)
                                if km:
                                    x_cat = blk._mlp_branch_train(x_cat)
                    else:
                        skip_br = int(self.grad_checkpoint_skip_last_branches)
                        rem = sum(int(ka) + int(km) for _, _, ka, km in active_blocks)
                        for idx, blk, ka, km in active_blocks:
                            br = int(ka) + int(km)
                            if rem <= skip_br:
                                if ka:
                                    x_cat = blk._attn_branch_train(x_cat, attn_bias)
                                if km:
                                    x_cat = blk._mlp_branch_train(x_cat)
                            elif ka and km and (rem - 2) >= skip_br:
                                x_cat = torch.utils.checkpoint.checkpoint(
                                    blk._both_branches_train, x_cat, attn_bias, use_reentrant=False
                                )
                            elif ka and km:
                                x_cat = torch.utils.checkpoint.checkpoint(
                                    blk._attn_branch_train, x_cat, attn_bias, use_reentrant=False
                                )
                                x_cat = blk._mlp_branch_train(x_cat)
                            elif ka:
                                x_cat = torch.utils.checkpoint.checkpoint(
                                    blk._attn_branch_train, x_cat, attn_bias, use_reentrant=False
                                )
                            else:
                                x_cat = torch.utils.checkpoint.checkpoint(
                                    blk._mlp_branch_train, x_cat, use_reentrant=False
                                )
                            rem -= br
                else:
                    for _, blk, ka, km in active_blocks:
                        if ka:
                            x_cat = blk._attn_branch_train(x_cat, attn_bias)
                        if km:
                            x_cat = blk._mlp_branch_train(x_cat)
            elif use_ckpt:
                n_ckpt = len(self.blocks) if self.grad_checkpoint_blocks is None else int(self.grad_checkpoint_blocks)
                for idx, blk in enumerate(self.blocks):
                    if idx < n_ckpt:
                        x_cat = torch.utils.checkpoint.checkpoint(
                            blk,
                            x_cat,
                            attn_bias,
                            use_reentrant=False
                        )
                    else:
                        x_cat = blk(x_cat, attn_bias=attn_bias)
            else:
                for blk in self.blocks:
                    x_cat = blk(x_cat, attn_bias=attn_bias)

        if torch.is_grad_enabled() and _triton_fast_ln is not None and isinstance(self.norm, nn.LayerNorm) and x_cat.is_cuda:
            x_cat = _triton_fast_ln(x_cat, self.norm, out_bf16=False)
        else:
            x_cat = self.norm(x_cat)
        x_packed = attn_bias.split(x_cat)

        outputs = []
        for x_norm, masks in zip(x_packed, masks_list):
            outputs.append({
                "clstoken": x_norm[:, 0],
                "regtokens": x_norm[:, 1:self.numregisters+1],
                "patchtokens": x_norm[:, self.numregisters+1:],
                "masks": masks
            })

        return outputs

    def forward(self, x, token_masks=None, return_dict: bool = False):
        """
        Forward with automatic detection of single vs multi-crop input.

        Args:
            x: Either single tensor [B, C, H, W] or list of tensors
            token_masks: Either None, single mask, or list of masks
            return_dict: Single-image path only. False (default) returns the
                pre-self.norm CLS token of shape [B, D]. True returns a dict
                with prenorm and postnorm versions of CLS, patches, and
                register tokens. Ignored on the list-input path.

        Returns:
            - If list: List of dicts (unchanged)
            - If single, return_dict=False: Tensor [B, D] (pre-norm CLS)
            - If single, return_dict=True: Dict with prenorm/postnorm tokens
        """
        if isinstance(x, list):
            if token_masks is None:
                token_masks = [None] * len(x)
            elif not isinstance(token_masks, list):
                token_masks = [token_masks] + [None] * (len(x) - 1)
            
            return self.forward_features_list(x, token_masks)
        
        else:
            if token_masks is not None:
                x = self.prepare_tokens_with_masks(x, token_masks)
            else:
                x = self.prepare_tokens(x)
            
            x = self.patch_drop(x)
            x = self.norm_pre(x)
            
            if self.grad_checkpointing and torch.is_grad_enabled() and not torch.jit.is_scripting():
                x = checkpoint_seq(self.blocks, x)
            else:
                for blk in self.blocks:
                    x = blk(x, attn_bias=None)

            # x at this point is the post-blocks residual stream (pre-self.norm).
            if not return_dict:
                return x[:, 0]  # pre-norm CLS, [B, D]

            x_norm = self.norm(x)
            return {
                'clstoken_prenorm':     x[:, 0],
                'clstoken_postnorm':    x_norm[:, 0],
                'patchtokens_prenorm':  x[:, self.numregisters + 1:],
                'patchtokens_postnorm': x_norm[:, self.numregisters + 1:],
                'regtokens_prenorm':    x[:, 1:self.numregisters + 1],
                'regtokens_postnorm':   x_norm[:, 1:self.numregisters + 1],
                'masks':                token_masks,
            }


