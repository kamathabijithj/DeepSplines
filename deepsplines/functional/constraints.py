"""
Constraints on spline coefficients, written as parametrisations: a function
maps the free coefficients (the trained parameter) to coefficients that
satisfy the constraint, and the spline op only ever sees the result
(docs/RULES.md §5.3).
"""

import math

import torch
import torch.nn.functional as F

__all__ = ['project_slopes']


def check_slope_bounds(slope_min, slope_max):
    """ Bounds as (float or None, float or None); ValueError if invalid. """
    bounds = tuple(None if s is None else float(s)
                   for s in (slope_min, slope_max))
    if any(s is not None and math.isnan(s) for s in bounds):
        raise ValueError('slope_min and slope_max must not be NaN.')
    if None not in bounds and bounds[0] > bounds[1]:
        raise ValueError(f'slope_min ({bounds[0]}) must not be larger than '
                         f'slope_max ({bounds[1]}).')
    return bounds


def project_slopes(coefficients, step, slope_min=None, slope_max=None):
    """
    Coefficients of linear splines whose slopes lie in
    [slope_min, slope_max] (the projection of BIG's LinearSpline,
    ``projected_coefficients``).

    With s_k = (c_{k+1} - c_k) / step the slopes of the K - 1 segments,

        p_0 = 0,    p_{k+1} = p_k + step * clamp(s_k, slope_min, slope_max),

    and the result is p shifted by a constant so that mean_k p_k = mean_k c_k.
    Slopes already within the bounds are kept, so p = c (up to rounding)
    when all of them are, and projecting twice changes nothing.

    The spline continues its end segments outside [t_0, t_{K-1}], so the
    slopes of the whole function are in the bounds: with both bounds it is
    Lipschitz with constant max(|slope_min|, |slope_max|), and with
    slope_min >= 0 it is non-decreasing.

    One autograd node. For float32 coefficients on CUDA, the forward and the
    backward are one Triton kernel each; otherwise they are PyTorch ops.
    Differentiable (as with torch.clamp, the gradient passes where
    slope_min <= s_k <= slope_max), with no host-device sync. Double
    backward (create_graph=True) uses the PyTorch formulas.

    Args:
        coefficients (Tensor): (A, K), K >= 2.
        step (float): knot spacing (> 0).
        slope_min, slope_max (float or None): the bounds; None for no bound.
            With no bound at all, ``coefficients`` itself is returned.

    Returns:
        Tensor (A, K), same dtype and device as ``coefficients``.
    """
    slope_min, slope_max = check_slope_bounds(slope_min, slope_max)
    if slope_min is None and slope_max is None:
        return coefficients
    fused = _triton() is not None and _triton().supported(coefficients)
    return _ProjectSlopes.apply(coefficients, float(step), slope_min,
                                slope_max, fused)


_TRITON = None


def _triton():
    """ The Triton kernels, imported on first use (None without triton). """
    global _TRITON
    if _TRITON is None:
        try:
            from deepsplines.functional import _triton_constraints
            _TRITON = _triton_constraints
        except ImportError:
            _TRITON = False
    return _TRITON or None


def _inside(slopes, slope_min, slope_max):
    """ Where torch.clamp passes the gradient (False for NaN). """
    if slope_max is None:
        return slopes >= slope_min
    if slope_min is None:
        return slopes <= slope_max
    return (slopes >= slope_min) & (slopes <= slope_max)


def _project_forward(c, step, slope_min, slope_max):
    """ Forward in PyTorch ops (the reference). """
    slopes = torch.clamp((c[:, 1:] - c[:, :-1]) / step, slope_min, slope_max)
    p = F.pad(torch.cumsum(slopes, dim=1) * step, (1, 0))  # p_0 = 0
    return p + (c - p).mean(dim=1, keepdim=True)


def _project_backward(grad_p, c, step, slope_min, slope_max):
    """ Backward in PyTorch ops (the reference), differentiable in grad_p.
    See _ProjectSlopes for the formula. """
    c = c.detach()
    inside = _inside((c[:, 1:] - c[:, :-1]) / step, slope_min, slope_max)
    mean = grad_p.mean(dim=1, keepdim=True)
    gq = (grad_p - mean)[:, 1:]
    r = torch.flip(torch.cumsum(torch.flip(gq, [1]), dim=1), [1])
    r = r.masked_fill(~inside, 0.)
    return mean + F.pad(r, (1, 0)) - F.pad(r, (0, 1))


class _ProjectSlopes(torch.autograd.Function):
    """
    ``project_slopes`` as one autograd node. Written with separate PyTorch
    ops it is about ten nodes and 30 kernels per forward+backward, and on a
    slow host their launch cost is most of its time (docs/TODO.md §2.6).

    Backward, with g = dL/dp (A, K), gq = g - mean_k g, and m_k = 1 where
    slope_min <= s_k <= slope_max, else 0:

        r_k = m_k * sum_{j > k} gq_j               k = 0 ... K-2,
        dL/dc_k = mean_k g + r_{k-1} - r_k         (r_{-1} = r_{K-1} = 0).

    The step cancels out. Only the coefficients are saved; the mask m is
    recomputed from them.

    apply(coefficients, step, slope_min, slope_max, fused): fused selects
    the Triton kernels (``_triton_constraints``).
    """
    @staticmethod
    def forward(ctx, coefficients, step, slope_min, slope_max, fused):
        ctx.save_for_backward(coefficients)
        ctx.args = (step, slope_min, slope_max)
        ctx.fused = fused
        if fused:
            return _triton().project_slopes_forward(coefficients, step,
                                                    slope_min, slope_max)
        return _project_forward(coefficients, step, slope_min, slope_max)

    @staticmethod
    def backward(ctx, grad_p):
        c, = ctx.saved_tensors
        if ctx.fused and not torch.is_grad_enabled():
            gc = _triton().project_slopes_backward(grad_p, c, *ctx.args)
        else:  # also with create_graph=True: differentiable formulas
            gc = _project_backward(grad_p, c, *ctx.args)
        return gc, None, None, None, None
