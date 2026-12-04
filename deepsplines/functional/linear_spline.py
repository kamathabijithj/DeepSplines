"""
Per-channel linear splines on a uniform grid, as a differentiable op.

A linear spline with ``K`` coefficients ``c_0 ... c_{K-1}`` on the uniform
knots ``t_k = x_min + k * step`` is the linear interpolant of the points
``(t_k, c_k)`` (a sum of linear B-splines, i.e. hat functions, with
coefficients ``c_k``). Outside ``[t_0, t_{K-1}]`` it continues linearly
with the slope of the first/last segment.

For an input ``x`` the op finds the segment ``i = clamp(floor(u), 0, K-2)``
with ``u = (x - x_min) / step`` and returns ``c_i + (u - i)(c_{i+1} - c_i)``.
The fractional part ``u - i`` is *not* clamped, so it is < 0 left of the
range and > 1 right of it: this gives the linear extrapolation with no
extra work (the trick used by LearningRegularisers' LinearSpline).

Optional linear term: ``y = spline(x) + b1 * x + b0`` (one ``b1, b0`` per
spline).

Gradients:
    d y / d x       = (c_{i+1} - c_i) / step + b1
    d y / d c_i     = 1 - (u - i)
    d y / d c_{i+1} = u - i
    d y / d b1      = x,   d y / d b0 = 1
On a knot, d y / d x is the slope of one of the two adjacent segments
(which one depends on the rounding of (x - x_min) / step); y and the
coefficient gradients are continuous there.

The linear-term gradients are computed from the coefficient gradient
``g_k = sum_n grad_n B_k(x_n)``: the linear B-splines (with the unclamped
fraction) reproduce linear functions exactly, ``sum_k B_k(x) = 1`` and
``sum_k B_k(x) t_k = x``, so ``d L / d b0 = sum_k g_k`` and
``d L / d b1 = sum_k g_k t_k``. No extra per-element reduction is needed.

Precision: float16/bfloat16 operands are computed in float32. The output
and grad_x are rounded once to x's dtype, and the parameter gradients are
accumulated in float32 and rounded once to the parameters' dtype.
"""

import math

import torch

__all__ = ['linear_spline', 'LinearSplineFunction']

_HALF = (torch.float16, torch.bfloat16)
_TRITON_DTYPES = (torch.float32, ) + _HALF


def _compute_dtype(x, coefficients):
    """ float32 if any operand is half precision, else x's dtype. """
    if x.dtype in _HALF or coefficients.dtype in _HALF:
        return torch.float32
    return x.dtype


def _locate(x, num_knots, x_min, step):
    """
    Segment index and fractional position of every input.

    Returns:
        left (int64 tensor, x.shape): segment index i in [0, K-2].
        frac (x.dtype tensor, x.shape): u - i (unclamped).
    """
    inv_step = 1.0 / step
    u = (x - x_min) * inv_step
    # Clamp in floating point first (handles +-inf and huge values, whose
    # integer conversion is undefined), then as integers (NaN converts to
    # INT64_MIN): a NaN input gives a NaN output instead of an
    # out-of-bounds index.
    left_f = u.floor().clamp_(0, num_knots - 2)
    # u only selects the segment. The fractional position is measured from
    # the segment's left knot t_i: x - t_i is nearly exact, so its precision
    # is relative to |x|, not to |x_min| (u - floor(u) would lose
    # ulp(|x_min|) / step near x = 0 when the grid does not start at 0).
    frac = (x - (left_f * step + x_min)) * inv_step
    left = left_f.long().clamp_(0, num_knots - 2)
    return left, frac


def _grouped(t, num_activations):
    """ (N, C, *) -> (N, A, M), M = (C / A) * prod(*): spline a acts on
    t[:, a*G:(a+1)*G] (G = C / A), a contiguous block of M values per
    sample. """
    N, C = t.shape[0], t.shape[1]
    M = (C // num_activations) * math.prod(t.shape[2:])
    return t.reshape(N, num_activations, M)


def _flat_index(left, num_activations, num_knots):
    """ Index of c[a, left] in coefficients.view(-1), for left (N, A, M). """
    offsets = torch.arange(0, num_activations * num_knots, num_knots,
                           device=left.device).view(1, num_activations, 1)
    return left + offsets


def _knots(num_knots, x_min, step, dtype, device):
    k = torch.arange(num_knots, dtype=torch.float64, device=device)
    return (x_min + step * k).to(dtype)


def reference_forward(x, coefficients, x_min, step, linear_weight=None,
                      linear_bias=None):
    """ Plain-PyTorch forward (any device, any float dtype). x: (N, C, *),
    C a multiple of A; returns x.shape. """
    A, K = coefficients.shape
    cd = _compute_dtype(x, coefficients)
    xg = _grouped(x, A).to(cd)
    left, frac = _locate(xg, K, x_min, step)
    idx = _flat_index(left, A, K)
    cv = coefficients.to(cd).reshape(-1)
    y = torch.lerp(cv[idx], cv[idx + 1], frac)
    if linear_weight is not None:
        y = (y + linear_weight.to(cd).view(1, A, 1) * xg +
             linear_bias.to(cd).view(1, A, 1))
    y = y.view(x.shape)
    # Cast only when needed: under torch.compile (torch 2.11), an
    # autograd.Function whose forward ends with a same-dtype .to() (which
    # returns its input) receives a zero grad_out in its backward.
    return y if y.dtype == x.dtype else y.to(x.dtype)


def reference_backward(grad_out, x, coefficients, x_min, step,
                       linear_weight=None, need_x=True,
                       need_coefficients=True, need_linear=False):
    """
    Plain-PyTorch backward. Written with differentiable torch ops, so it can
    itself be differentiated (double backward).

    Returns:
        (grad_x, grad_coefficients, grad_linear_weight, grad_linear_bias),
        None where not needed (need_linear: both linear-term gradients).
    """
    A, K = coefficients.shape
    cd = _compute_dtype(x, coefficients)
    xg = _grouped(x, A).to(cd)
    g = _grouped(grad_out, A).to(cd)
    left, frac = _locate(xg, K, x_min, step)
    idx = _flat_index(left, A, K)
    cv = coefficients.to(cd).reshape(-1)

    grad_x = grad_c = grad_w = grad_b = None
    if need_x:
        grad_x = (cv[idx + 1] - cv[idx]) * (g / step)
        if linear_weight is not None:
            grad_x = grad_x + linear_weight.to(cd).view(1, A, 1) * g
        grad_x = grad_x.view(x.shape).to(x.dtype)
    if need_coefficients or need_linear:
        w_right = frac * g
        w_left = g - w_right
        flat = idx.reshape(-1)
        gc = torch.zeros_like(cv)
        gc = gc.index_add(0, flat, w_left.reshape(-1))
        gc = gc.index_add(0, flat + 1, w_right.reshape(-1))
        gc = gc.view(A, K)
        if need_coefficients:
            grad_c = gc.to(coefficients.dtype)
        if need_linear:  # see the module docstring
            t = _knots(K, x_min, step, cd, gc.device)
            grad_w = (gc * t).sum(1).to(linear_weight.dtype)
            grad_b = gc.sum(1).to(linear_weight.dtype)
    return grad_x, grad_c, grad_w, grad_b


class LinearSplineFunction(torch.autograd.Function):
    """
    Plain-PyTorch reference implementation (any device, any float dtype).
    apply(x, coefficients, linear_weight, linear_bias, x_min, step), the
    linear term being optional (None, None).

    Saves only ``x`` and the parameters for backward; the segment indices
    are recomputed. The backward is written with differentiable torch ops,
    so double backward works too.
    """
    @staticmethod
    def forward(ctx, x, coefficients, linear_weight, linear_bias, x_min,
                step):
        ctx.save_for_backward(x, coefficients, linear_weight)
        ctx.x_min, ctx.step = x_min, step
        return reference_forward(x, coefficients, x_min, step, linear_weight,
                                 linear_bias)

    @staticmethod
    def backward(ctx, grad_out):
        x, coefficients, linear_weight = ctx.saved_tensors
        nx, nc, nw, nb = ctx.needs_input_grad[:4]
        gx, gc, gw, gb = reference_backward(
            grad_out, x, coefficients, ctx.x_min, ctx.step, linear_weight,
            nx, nc, nw or nb)
        return gx, gc, gw if nw else None, gb if nb else None, None, None


_TRITON = None  # the Triton module once imported, False if unavailable


def _triton_ops():
    """ Import the Triton kernels on first use (None if unavailable). """
    global _TRITON
    if _TRITON is None:
        try:
            from deepsplines.functional import _triton_linear_spline
            _TRITON = _triton_linear_spline
        except ImportError:
            _TRITON = False
    return _TRITON or None


def _use_triton(x, coefficients, backend):
    """ Whether to run the fused kernels (dtypes already validated). """
    if backend == 'torch':
        return False
    ok = (x.is_cuda and x.dtype in _TRITON_DTYPES and
          coefficients.dtype in (x.dtype, torch.float32))
    if backend == 'triton':
        if not ok or _triton_ops() is None:
            raise RuntimeError('backend="triton" needs triton and a CUDA '
                               'tensor x in float32, float16 or bfloat16.')
        return True
    if backend != 'auto':
        raise ValueError(f'Unknown backend {backend!r}: use auto, torch or '
                         'triton.')
    return ok and _triton_ops() is not None


def _check_inputs(x, coefficients, linear_weight, linear_bias):
    if coefficients.dim() != 2 or coefficients.shape[1] < 2:
        raise ValueError('coefficients must have shape (A, K) with K >= 2, '
                         f'got {tuple(coefficients.shape)}.')
    A = coefficients.shape[0]
    if x.dim() < 2 or x.shape[1] % A != 0:
        raise ValueError(f'x must have shape (N, C, ...) with C a multiple '
                         f'of A = {A}, got {tuple(x.shape)}.')
    if x.dtype != coefficients.dtype and not (
            x.dtype in _HALF and coefficients.dtype == torch.float32):
        raise TypeError(f'x is {x.dtype} but coefficients are '
                        f'{coefficients.dtype}: use the same dtype, or '
                        'float16/bfloat16 x with float32 coefficients.')
    if (linear_weight is None) != (linear_bias is None):
        raise ValueError('Give both linear_weight and linear_bias, or '
                         'neither.')
    if linear_weight is not None:
        for name, t in [('linear_weight', linear_weight),
                        ('linear_bias', linear_bias)]:
            if t.shape != (A, ):
                raise ValueError(f'{name} must have shape ({A},), got '
                                 f'{tuple(t.shape)}.')
            if t.dtype != coefficients.dtype:
                raise TypeError(f'{name} is {t.dtype} but coefficients '
                                f'are {coefficients.dtype}.')


def linear_spline(x, coefficients, x_min, step, backend='auto',
                  linear_weight=None, linear_bias=None):
    """
    Evaluate one linear spline per activation, applied channel-wise.

    Args:
        x (Tensor): (N, C, *), any number of trailing dims, C a multiple of
            the number of splines A. With G = C / A, spline a acts on the
            consecutive channels a*G ... (a+1)*G - 1 (G = 1: one spline per
            channel).
        coefficients (Tensor): (A, K), K >= 2, on x's device. Same dtype as
            x, or float32 when x is float16/bfloat16 (mixed precision, e.g.
            under torch.autocast). Half-precision operands are computed in
            float32 (see the module docstring).
        x_min (float): position of the first knot t_0.
        step (float): knot spacing (> 0); t_k = x_min + k * step.
        backend (str): 'auto' (fused Triton kernels for float32, float16
            and bfloat16 CUDA tensors when triton is installed, the
            plain-PyTorch reference otherwise), 'torch' (always the
            reference) or 'triton'.
        linear_weight, linear_bias (Tensor or None): (A,), same dtype as the
            coefficients. If given (both), the output is
            spline(x) + linear_weight * x + linear_bias, computed in the
            same op.

    Returns:
        Tensor of the same shape and dtype as x.
    """
    _check_inputs(x, coefficients, linear_weight, linear_bias)
    if _use_triton(x, coefficients, backend):
        return _triton_ops().LinearSplineTritonFunction.apply(
            x, coefficients, linear_weight, linear_bias, float(x_min),
            float(step))
    return LinearSplineFunction.apply(x, coefficients, linear_weight,
                                      linear_bias, float(x_min), float(step))
