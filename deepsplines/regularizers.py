"""
Regularisers on the spline activations of a whole model.

They are batched: all splines with the same number of knots, knot spacing,
dtype and device are stacked and evaluated as one expression, instead of one
small autograd graph per module (31 graphs for a ResNet32). This matters
because each small op costs a kernel launch on the host.
"""

from collections import defaultdict

import torch
import torch.nn as nn

from deepsplines.nn import LinearSpline

__all__ = ['spline_modules', 'tv2']


def spline_modules(model_or_modules):
    """
    The LinearSpline modules of a model (nn.Module, searched recursively),
    or of an iterable of modules.
    """
    if isinstance(model_or_modules, nn.Module):
        return [m for m in model_or_modules.modules()
                if isinstance(m, LinearSpline)]
    return [m for m in model_or_modules if isinstance(m, LinearSpline)]


def _groups(modules):
    """ Coefficient tensors grouped by (num_knots, step, dtype, device):
    the projected coefficients of the splines with slope bounds. """
    groups = defaultdict(list)
    for m in modules:
        c = m.projected_coefficients
        groups[(m.num_knots, m.step, c.dtype, c.device)].append(c)
    return groups


def tv2(model_or_modules):
    """
    Second-order total variation of all LinearSpline activations,

        sum over splines of  sum_k |c_{k+1} - 2 c_k + c_{k-1}| / step,

    i.e. the sum of |slope changes| at the knots (the l1 norm of the ReLU
    coefficients). Equal to ``sum(m.tv2().sum() for m in modules)``, and to
    the legacy ``DSModule.TV2()`` for the same coefficients. The linear term
    of a spline does not contribute. For splines with slope bounds, c are
    the projected coefficients (the spline actually evaluated).

    Returns:
        0-dim tensor (a zero tensor on the CPU if there are no splines).
    """
    total = None
    for (K, step, _, _), cs in _groups(
            spline_modules(model_or_modules)).items():
        if K < 3:
            continue  # a single segment has no interior knot
        c = cs[0] if len(cs) == 1 else torch.cat(cs, 0)
        d2 = torch.diff(c, n=2, dim=1)
        term = torch.linalg.vector_norm(d2, ord=1) / step
        total = term if total is None else total + term
    if total is None:
        return torch.zeros(())
    return total
