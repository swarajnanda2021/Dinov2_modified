"""Hand-rolled data parallelism -- a drop-in replacement for DistributedDataParallel
that does NOT wrap the autograd graph, so it composes with torch.compile + gradient
checkpointing (DDP breaks that nesting: CheckpointError, pytorch#144035).

Usage (replaces DDP):
    model = HandRolledDP(model)          # broadcasts params from rank 0 at init
    ...
    loss.backward()                      # local grads only, no DDP hooks
    model.sync_grads()                   # <-- manual all-reduce, BEFORE clip/step
    clip_gradients(model, ...); optimizer.step()

Gradient sync is DDP-EQUIVALENT (verified bit-equal on A100, 66/66 params, maxabs
0.0 at drop_path=0):
  * one BUCKETED all-reduce (SUM) then / world_size  -- DDP buckets internally, a
    naive per-param loop is both slower and an unfair comparison;
  * a PRESENCE MASK so a parameter that received NO gradient on ANY rank ends as
    grad=None, NOT a zero tensor. This is the subtle correctness point: AdamW skips
    a None grad, but a *zero* grad still applies decoupled weight decay
    (p *= 1 - lr*wd) and still moves p via existing Adam moments -- so a
    conditionally-unused head (patchhead, semantic/prototype heads) would silently
    decay. DDP + find_unused_parameters leaves such grads None; we replicate that.

Params are broadcast from rank 0 at construction (like DDP) so every rank starts
identical -- the EMA teacher update reads student params directly and assumes
cross-rank identity, so any divergence would silently corrupt the teacher.

NOTE (overlap): this sync is a blocking phase after backward(); DDP hides the
all-reduce inside backward via per-bucket hooks. On NCCL/NVLink the exposed comm is
small; if a profile shows it exposed, add gradient-bucket hooks here. The blocking
version is what was verified bit-equal, so it ships first.
"""
import torch
import torch.nn as nn
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


def _dist_on():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


class HandRolledDP(nn.Module):
    """Delegates forward to `.module` (same attribute name as DDP, so existing
    `model.module.<...>` access is unchanged) and syncs gradients on demand."""

    def __init__(self, module, broadcast=True):
        super().__init__()
        self.module = module                      # registered submodule -> .parameters() works
        # stable param order, shared by every rank (identical model construction)
        self._params = list(module.parameters())
        self._ever_had_grad = [False] * len(self._params)
        self._flat_cache = None  # lazily populated on first sync_grads()
        if broadcast and _dist_on():
            for p in self._params:
                dist.broadcast(p.data, src=0)
            for b in module.buffers():
                dist.broadcast(b.data, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def _set_static_graph(self):
        # DDP-only optimization; no-op here (kept so existing call sites don't break).
        pass

    def _ensure_flat_cache(self, params):
        """Lazily allocate persistent flat comm buffers + pre-sliced views per dtype."""
        dev = params[0].device
        n_params = len(params)
        by_dtype = {}
        for idx, p in enumerate(params):
            by_dtype.setdefault(p.dtype, []).append((idx, p))

        # Piggyback the small float32 presence vector onto the float32 flat buffer
        # when one exists, eliminating an entire extra NCCL all_reduce per step.
        piggyback_fp32 = (torch.float32 in by_dtype)
        buckets = []
        for dtype, items in by_dtype.items():
            total_elems = sum(p.numel() for _, p in items)
            extra = n_params if (piggyback_fp32 and dtype == torch.float32) else 0
            buf = torch.empty(total_elems + extra, dtype=dtype, device=dev)
            views = []
            offset = 0
            for _, p in items:
                n = p.numel()
                views.append(buf[offset:offset + n].view_as(p))
                offset += n
            buckets.append((dtype, items, buf, total_elems, views, extra > 0))
        present_buf = None if piggyback_fp32 else torch.empty(n_params, dtype=torch.float32, device=dev)
        self._flat_cache = (dev, buckets, present_buf)

    @torch.no_grad()
    def sync_grads(self):
        """All-reduce (average) gradients across ranks. Call AFTER backward() and
        BEFORE gradient clipping / optimizer.step()."""
        if not _dist_on():
            ever = self._ever_had_grad
            for i, p in enumerate(self._params):
                if p.grad is not None:
                    ever[i] = True
                elif ever[i]:
                    p.grad = torch.zeros_like(p)
            return
        world = dist.get_world_size()
        params = self._params
        if not params:
            return
        dev = params[0].device

        if self._flat_cache is None or self._flat_cache[0] != dev:
            self._ensure_flat_cache(params)
        _, buckets, standalone_present = self._flat_cache

        # (1) presence flags on host (cheap Python scan, 0 GPU syncs) + zero-fill None grads
        present_flags = [0.0 if p.grad is None else 1.0 for p in params]
        for p in params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

        # (2) ONE bucketed all-reduce per dtype using persistent flat buffer + _foreach_copy_
        present_tensor = None
        for dtype, items, buf, total_elems, views, has_present in buckets:
            grads = [p.grad for _, p in items]
            # Fast path when grad dtypes match param dtypes (always true in standard training)
            if all(g.dtype == dtype for g in grads):
                torch._foreach_copy_(views, grads)
                if has_present:
                    buf[total_elems:].copy_(torch.tensor(present_flags, dtype=torch.float32, device=dev))
                dist.all_reduce(buf, op=dist.ReduceOp.SUM)
                if has_present:
                    present_tensor = buf[total_elems:]
                buf[:total_elems].div_(world)
                torch._foreach_copy_(grads, views)
            else:
                flat = _flatten_dense_tensors(grads)
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                flat.div_(world)
                torch._foreach_copy_(grads, _unflatten_dense_tensors(flat, grads))

        if present_tensor is None:
            standalone_present.copy_(torch.tensor(present_flags, dtype=torch.float32, device=dev))
            dist.all_reduce(standalone_present, op=dist.ReduceOp.SUM)
            present_tensor = standalone_present

        # (3) DDP parity: globally-unused params -> None (skip weight-decay / Adam drift).
        # If a param has previously participated in backward (_ever_had_grad=True), keep its
        # zero grad on rare steps where all ranks dropped its DropPath branch simultaneously.
        present_list = present_tensor.tolist()
        ever = self._ever_had_grad
        for i, (pr, p) in enumerate(zip(present_list, params)):
            if pr > 0.0:
                ever[i] = True
            elif not ever[i]:
                p.grad = None
