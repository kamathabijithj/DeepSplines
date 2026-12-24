"""
Fused Triton kernels for the 1D linear spline (CUDA; inputs in float32,
float16 or bfloat16, computed in float32).

Same maths as ``reference_forward`` / ``reference_backward`` in
``linear_spline.py``; see that module for the definition, the channel
grouping and the optional linear term b1 * x + b0.

- Forward: one memory-bound pass (load x, find the segment, gather two
  coefficients, add the linear term, store y).
- Backward: one pass that writes grad_x and adds each element's two
  coefficient-gradient contributions with atomics. With K small, many
  elements hit the same A*K bins and the atomics contend; the kernel
  therefore adds into R replicas of the coefficient gradient (program p
  uses replica p % R), which are summed afterwards. R is 1 when there are
  few elements per bin (e.g. fully-connected layers) and up to
  MAX_REPLICAS otherwise. With a linear term, one small kernel then sums
  the replicas and computes the linear-term gradients from the coefficient
  gradient (d b0 = sum_k g_k, d b1 = sum_k g_k t_k).
- When available, the backward pass runs the CUDA kernel of
  ``_cuda_linear_spline`` instead of the Triton one (same outputs, shared-
  memory accumulation, 1.45-1.9x lower GPU time); see ``fused_backward``.

  (A per-activation one-hot reduction in registers was tried first and
  dropped: it was slower than replicated atomics on every benchmark shape,
  and 11x slower for K = 101. See docs/HANDOFF.md.)

The kernels are wrapped in a plain autograd.Function
(LinearSplineTritonFunction), which torch.compile can trace.
"""

import math

import torch
import triton
import triton.language as tl

from deepsplines.functional import _cuda_linear_spline as _cuda
from deepsplines.functional.linear_spline import _knots, reference_backward

BLOCK = 1024
MAX_REPLICAS = 64
MIN_ELEMENTS_PER_BIN = 64  # below this, contention is low: no replicas
MAX_REPLICA_BYTES = 16 * 2**20
MAX_FINALIZE_K = 8192  # larger K: finish the linear-term grads in torch

# Tests set these: force a number of replicas; choose the backward kernel
# ('auto': CUDA if available, else Triton; 'triton'; 'cuda').
_FORCE_REPLICAS = None
BACKWARD_KERNEL = 'auto'


def num_replicas(numel, num_bins, num_programs):
    """ Number of replicas of the coefficient gradient (see module doc). """
    if _FORCE_REPLICAS is not None:
        return _FORCE_REPLICAS
    if numel < MIN_ELEMENTS_PER_BIN * num_bins:
        return 1
    by_memory = max(1, MAX_REPLICA_BYTES // (4 * num_bins))
    return max(1, min(MAX_REPLICAS, num_programs, by_memory))


@triton.jit
def _locate(x, x_min, step, inv_step, K):
    """ Segment index in [0, K-2] (int32) and fractional position (same
    formula as linear_spline._locate: the fraction is measured from the
    segment's left knot, for precision near x = 0). """
    u = (x - x_min) * inv_step
    left = tl.minimum(tl.maximum(tl.floor(u), 0.0), K - 2.0)
    frac = (x - (left * step + x_min)) * inv_step
    # the integer clamp makes NaN inputs safe (they give NaN outputs)
    li = tl.minimum(tl.maximum(left.to(tl.int32), 0), K - 2)
    return li, frac


@triton.jit
def _fwd_kernel(x_ptr, c_ptr, w_ptr, b_ptr, y_ptr, numel, S, A, K, x_min,
                step, inv_step, LINEAR: tl.constexpr, BLOCK: tl.constexpr,
                INT64: tl.constexpr):
    # S: values per (sample, activation) block; activation a = (i // S) % A.
    # torch.compile passes Python floats as fp64: keep the maths in fp32
    # (tl.cast, not .to: torch.compile's mutation analysis passes plain
    # Python floats here)
    x_min = tl.cast(x_min, tl.float32)
    step = tl.cast(step, tl.float32)
    inv_step = tl.cast(inv_step, tl.float32)
    pid = tl.program_id(0)
    if INT64:
        pid = pid.to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a = (offs // S) % A
    li, frac = _locate(x, x_min, step, inv_step, K)
    idx = a * K + li
    c0 = tl.load(c_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    c1 = tl.load(c_ptr + idx + 1, mask=mask, other=0.0).to(tl.float32)
    y = c0 + frac * (c1 - c0)
    if LINEAR:
        w = tl.load(w_ptr + a, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + a, mask=mask, other=0.0).to(tl.float32)
        y = y + w * x + b
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _bwd_kernel(g_ptr, x_ptr, c_ptr, w_ptr, gx_ptr, gc_ptr, numel, S, A, K,
                R, x_min, step, inv_step, NEED_X: tl.constexpr,
                NEED_C: tl.constexpr, LINEAR: tl.constexpr,
                BLOCK: tl.constexpr, INT64: tl.constexpr):
    x_min = tl.cast(x_min, tl.float32)
    step = tl.cast(step, tl.float32)
    inv_step = tl.cast(inv_step, tl.float32)
    pid = tl.program_id(0)
    if INT64:
        pid = pid.to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a = (offs // S) % A
    li, frac = _locate(x, x_min, step, inv_step, K)
    idx = a * K + li
    if NEED_X:
        c0 = tl.load(c_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        c1 = tl.load(c_ptr + idx + 1, mask=mask, other=0.0).to(tl.float32)
        if LINEAR:
            w = tl.load(w_ptr + a, mask=mask, other=0.0).to(tl.float32)
            gx = ((c1 - c0) * inv_step + w) * g
        else:
            gx = (c1 - c0) * inv_step * g
        tl.store(gx_ptr + offs, gx.to(gx_ptr.dtype.element_ty), mask=mask)
    if NEED_C:
        w_right = frac * g
        replica = gc_ptr + (pid % R) * (A * K) + idx
        tl.atomic_add(replica, g - w_right, mask=mask)
        tl.atomic_add(replica + 1, w_right, mask=mask)


@triton.jit
def _finalize_kernel(rep_ptr, gc_ptr, gw_ptr, gb_ptr, R, A, K, x_min, step,
                     STORE_C: tl.constexpr, BLOCK_K: tl.constexpr):
    """ One program per activation a: g = sum of the R replicas of row a;
    store g (if STORE_C), sum_k g_k t_k and sum_k g_k. """
    x_min = tl.cast(x_min, tl.float32)
    step = tl.cast(step, tl.float32)
    a = tl.program_id(0)
    k = tl.arange(0, BLOCK_K)
    mask = k < K
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for r in range(R):
        acc += tl.load(rep_ptr + r * A * K + a * K + k, mask=mask, other=0.0)
    if STORE_C:
        tl.store(gc_ptr + a * K + k, acc.to(gc_ptr.dtype.element_ty),
                 mask=mask)
    t = x_min + k.to(tl.float32) * step
    tl.store(gw_ptr + a, tl.sum(acc * t, axis=0).to(gw_ptr.dtype.element_ty))
    tl.store(gb_ptr + a, tl.sum(acc, axis=0).to(gb_ptr.dtype.element_ty))


def _layout(x, coefficients):
    """ (A, K, numel, S, int64): S values per (sample, activation). """
    A, K = coefficients.shape
    numel = x.numel()
    S = (x.shape[1] // A) * math.prod(x.shape[2:])
    return A, K, numel, S, numel >= 2**31 - BLOCK


def triton_forward(x, coefficients, x_min, step, linear_weight=None,
                   linear_bias=None):
    """ Fused forward. x: (N, C, *) CUDA, C a multiple of A; coefficients:
    (A, K); optional linear term (A,), (A,). """
    x = x.contiguous()
    c = coefficients.contiguous()
    y = torch.empty_like(x)
    A, K, numel, S, int64 = _layout(x, c)
    linear = linear_weight is not None
    if linear:  # the kernel indexes them with stride 1
        linear_weight = linear_weight.contiguous()
        linear_bias = linear_bias.contiguous()
    if numel > 0:
        _fwd_kernel[(triton.cdiv(numel, BLOCK), )](
            x, c, linear_weight if linear else c,
            linear_bias if linear else c, y, numel, S, A, K, x_min, step,
            1.0 / step, LINEAR=linear, BLOCK=BLOCK, INT64=int64)
    return y


def _tracing(*tensors):
    """ True while torch.compile traces (fake or functional tensors): the
    CUDA kernel's driver-API launch cannot be traced, Triton's can. """
    return (torch.compiler.is_compiling() or
            any(type(t) is not torch.Tensor for t in tensors))


def _cuda_kernel_wanted(grad_out, x):
    if BACKWARD_KERNEL == 'triton' or _tracing(grad_out, x):
        return False
    if BACKWARD_KERNEL == 'cuda':
        if not _cuda.available(x.device):
            raise RuntimeError('BACKWARD_KERNEL="cuda" but the CUDA kernel '
                               'is unavailable.')
        return True
    return _cuda.available(x.device)


def _triton_accumulate(g, x, c, x_min, step, linear_weight, need_x,
                       need_acc):
    """ Triton backward: grad_x and the (R, A, K) float32 replicas. """
    A, K, numel, S, int64 = _layout(x, c)
    gx = torch.empty_like(x) if need_x else None
    n_programs = triton.cdiv(numel, BLOCK)
    R = num_replicas(numel, A * K, n_programs) if need_acc else 1
    rep = (torch.zeros((R, A, K), device=x.device, dtype=torch.float32)
           if need_acc else None)
    if numel > 0 and (need_x or need_acc):
        linear = linear_weight is not None
        _bwd_kernel[(n_programs, )](
            g, x, c, linear_weight if linear else c,
            x if gx is None else gx, c if rep is None else rep, numel, S, A,
            K, R, x_min, step, 1.0 / step, NEED_X=need_x, NEED_C=need_acc,
            LINEAR=linear, BLOCK=BLOCK, INT64=int64)
    return gx, rep


def fused_backward(grad_out, x, coefficients, x_min, step,
                   linear_weight=None, need_x=True, need_c=True,
                   need_linear=False):
    """
    Fused backward. Returns (grad_x, grad_coefficients, grad_linear_weight,
    grad_linear_bias), None where not needed. Not differentiable (see
    LinearSplineTritonFunction for double backward). The accumulation runs
    in the CUDA kernel when available (BACKWARD_KERNEL), else in Triton.
    """
    x = x.contiguous()
    g = grad_out.contiguous()
    c = coefficients.contiguous()
    if linear_weight is not None:  # the kernels index it with stride 1
        linear_weight = linear_weight.contiguous()
    A, K = c.shape
    need_acc = need_c or need_linear
    out = None
    if _cuda_kernel_wanted(g, x):
        out = _cuda.backward(g, x, c, x_min, step, linear_weight, need_x,
                             need_acc)
        if out is not None:
            gx, acc = out
            rep = acc.view(1, A, K) if acc is not None else None
            R = 1
    if out is None:
        gx, rep = _triton_accumulate(g, x, c, x_min, step, linear_weight,
                                     need_x, need_acc)
        R = rep.shape[0] if rep is not None else 1

    gc = gw = gb = None
    if need_linear and K <= MAX_FINALIZE_K:
        gc = torch.empty((A, K), device=x.device, dtype=c.dtype)
        gw = torch.empty(A, device=x.device, dtype=linear_weight.dtype)
        gb = torch.empty_like(gw)
        _finalize_kernel[(A, )](rep, gc, gw, gb, R, A, K, x_min, step,
                                STORE_C=need_c,
                                BLOCK_K=triton.next_power_of_2(K))
        gc = gc if need_c else None
    elif need_acc:
        acc = rep[0] if R == 1 else rep.sum(0)
        if need_c:
            gc = acc.to(c.dtype)
        if need_linear:
            t = _knots(K, x_min, step, torch.float32, x.device)
            gw = (acc * t).sum(1).to(linear_weight.dtype)
            gb = acc.sum(1).to(linear_weight.dtype)
    return gx, gc, gw, gb


class LinearSplineTritonFunction(torch.autograd.Function):
    """
    Autograd op around the fused kernels;
    apply(x, coefficients, linear_weight, linear_bias, x_min, step), the
    linear term being optional (None, None).

    The kernels are launched directly (not through torch.library.triton_op):
    the custom-op dispatch cost ~0.5 ms of host time per forward+backward on
    the development machine, and torch.compile traces user-defined Triton
    kernels in an autograd.Function anyway.
    """
    @staticmethod
    def forward(ctx, x, coefficients, linear_weight, linear_bias, x_min,
                step):
        ctx.save_for_backward(x, coefficients, linear_weight)
        ctx.x_min, ctx.step = x_min, step
        return triton_forward(x, coefficients, x_min, step, linear_weight,
                              linear_bias)

    @staticmethod
    def backward(ctx, grad_out):
        x, coefficients, linear_weight = ctx.saved_tensors
        nx, nc, nw, nb = ctx.needs_input_grad[:4]
        backward = fused_backward
        if torch.is_grad_enabled():
            # create_graph=True: use the differentiable reference formulas so
            # that double backward works
            backward = reference_backward
        gx, gc, gw, gb = backward(grad_out, x, coefficients, ctx.x_min,
                                  ctx.step, linear_weight, nx, nc, nw or nb)
        return gx, gc, gw if nw else None, gb if nb else None, None, None
