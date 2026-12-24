"""
Triton kernels of the slope projection (``constraints.project_slopes``):
one program per spline, so that the forward and the backward are one kernel
each. Written with PyTorch ops, the projection launches about 30 small
kernels per forward+backward, and on a slow host their launch cost is most
of its time (docs/TODO.md §2.6).

For float32 coefficients on CUDA with K <= MAX_K. Same maths as the PyTorch
version in ``constraints.py`` (see ``_ProjectSlopes`` there); the clamp mask
is recomputed in the backward from the coefficients, so nothing else is
saved. Like torch.clamp, the gradient passes where
slope_min <= s_k <= slope_max, and a NaN slope stays NaN.
"""

import torch
import triton
import triton.language as tl

MAX_K = 8192  # one row per program, held in registers


@triton.jit
def _inside(s, slope_min, slope_max, HAS_MIN: tl.constexpr,
            HAS_MAX: tl.constexpr):
    """ Where torch.clamp passes the gradient (False for NaN). """
    ok = s == s
    if HAS_MIN:
        ok = ok & (s >= slope_min)
    if HAS_MAX:
        ok = ok & (s <= slope_max)
    return ok


@triton.jit
def _fwd_kernel(c_ptr, p_ptr, K, step, slope_min, slope_max,
                HAS_MIN: tl.constexpr, HAS_MAX: tl.constexpr,
                BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * K
    k = tl.arange(0, BLOCK_K)
    in_row = k < K
    has_slope = k < K - 1  # slope k joins knots k and k + 1
    step = tl.cast(step, tl.float32)
    c = tl.load(c_ptr + row + k, mask=in_row, other=0.)
    c_next = tl.load(c_ptr + row + k + 1, mask=has_slope, other=0.)
    s = (c_next - c) / step
    if HAS_MIN:
        s = tl.maximum(s, slope_min, propagate_nan=tl.PropagateNan.ALL)
    if HAS_MAX:
        s = tl.minimum(s, slope_max, propagate_nan=tl.PropagateNan.ALL)
    s = tl.where(has_slope, s, 0.)
    p = (tl.cumsum(s, axis=0) - s) * step  # p_k = step * sum_{j<k} s_j
    mean = tl.sum(tl.where(in_row, c - p, 0.), axis=0) / K
    tl.store(p_ptr + row + k, p + mean, mask=in_row)


@triton.jit
def _bwd_kernel(g_ptr, c_ptr, gc_ptr, K, step, slope_min, slope_max,
                HAS_MIN: tl.constexpr, HAS_MAX: tl.constexpr,
                BLOCK_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * K
    k = tl.arange(0, BLOCK_K)
    in_row = k < K
    has_slope = k < K - 1
    has_prev = (k >= 1) & in_row
    step = tl.cast(step, tl.float32)
    g = tl.load(g_ptr + row + k, mask=in_row, other=0.)
    mean = tl.sum(g, axis=0) / K
    gq = tl.where(in_row, g - mean, 0.)
    tail = tl.cumsum(gq, axis=0, reverse=True)  # sum_{j >= k} gq_j
    c_prev = tl.load(c_ptr + row + k - 1, mask=has_prev, other=0.)
    c = tl.load(c_ptr + row + k, mask=in_row, other=0.)
    c_next = tl.load(c_ptr + row + k + 1, mask=has_slope, other=0.)
    # masks m_k (slope k) and m_{k-1} (slope k-1), recomputed as in _fwd
    m = has_slope & _inside((c_next - c) / step, slope_min, slope_max,
                            HAS_MIN, HAS_MAX)
    m_prev = has_prev & _inside((c - c_prev) / step, slope_min, slope_max,
                                HAS_MIN, HAS_MAX)
    # dL/dc_k = mean + r_{k-1} - r_k, r_k = m_k sum_{j > k} gq_j
    gc = (mean + tl.where(m_prev, tail, 0.) -
          tl.where(m, tail - gq, 0.))
    tl.store(gc_ptr + row + k, gc, mask=in_row)


def supported(coefficients):
    return (coefficients.is_cuda and
            coefficients.dtype == torch.float32 and
            coefficients.shape[1] <= MAX_K)


def _launch(kernel, out, tensors, step, slope_min, slope_max):
    A, K = out.shape
    if A > 0:
        kernel[(A, )](*tensors, out, K, step,
                      0. if slope_min is None else slope_min,
                      0. if slope_max is None else slope_max,
                      HAS_MIN=slope_min is not None,
                      HAS_MAX=slope_max is not None,
                      BLOCK_K=triton.next_power_of_2(K))
    return out


def project_slopes_forward(coefficients, step, slope_min, slope_max):
    c = coefficients.contiguous()
    return _launch(_fwd_kernel, torch.empty_like(c), (c, ), step, slope_min,
                   slope_max)


def project_slopes_backward(grad_p, coefficients, step, slope_min,
                            slope_max):
    c = coefficients.contiguous()
    return _launch(_bwd_kernel, torch.empty_like(c),
                   (grad_p.contiguous(), c), step, slope_min, slope_max)
