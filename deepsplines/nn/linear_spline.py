"""
LinearSpline: learnable per-channel linear-spline activations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from deepsplines.functional import linear_spline, project_slopes
from deepsplines.functional.constraints import check_slope_bounds

__all__ = ['LinearSpline', 'grid_from_size_range']


def grid_from_size_range(size, range_, round_to=1e-6):
    """
    Knot spacing of the legacy DeepSplines convention (``size`` odd
    coefficients on ``k * T``, ``k = -(size//2) ... size//2``, with
    ``T = range_ / (size//2)`` rounded down to ``round_to``), so that
    ``LinearSpline.from_size_range`` reproduces the legacy grid exactly.
    """
    if int(size) % 2 == 0:
        raise ValueError('size should be an odd number.')
    if float(range_) <= 0:
        raise ValueError('range_ should be positive.')
    return ((float(range_) / (int(size) // 2)) // round_to) * round_to


def _init_values(init, grid, num_activations):
    """ Coefficients (A, K) such that the spline interpolates init(grid). """
    if callable(init):
        values = init(grid)
    elif isinstance(init, (int, float)) and not isinstance(init, bool):
        values = torch.full_like(grid, float(init))
    elif init == 'relu':
        values = F.relu(grid)
    elif init == 'leaky_relu':
        values = F.leaky_relu(grid, negative_slope=0.01)
    elif init == 'identity':
        values = grid.clone()
    elif init == 'zero':
        values = torch.zeros_like(grid)
    elif init == 'even_odd':
        # first half |x|, second half soft-threshold (legacy DeepBSpline)
        half = num_activations // 2
        values = grid.expand(num_activations, -1).clone()
        values[:half] = values[:half].abs()
        values[half:] = F.softshrink(values[half:], lambd=0.5)
    else:
        raise ValueError(f'Unknown init {init!r}. Use relu, leaky_relu, '
                         'identity, zero, even_odd, a float or a callable.')
    return values.expand(num_activations, -1).clone()


class LinearSpline(nn.Module):
    """
    One learnable linear spline per activation, applied channel-wise.

    Each spline has ``num_knots`` coefficients on the uniform knots
    ``t_k = x_min + k * step``, ``step = (x_max - x_min) / (num_knots - 1)``.
    It interpolates the points ``(t_k, c_k)`` linearly and continues
    linearly outside ``[x_min, x_max]`` with the end slopes (see
    ``deepsplines.functional.linear_spline``).

    Channel grouping: for an input of shape (N, C, *) with
    ``C % num_activations == 0``, spline ``a`` is applied to the consecutive
    channels ``a*C/A ... (a+1)*C/A - 1`` (as in LearningRegularisers'
    LinearSpline). With ``C == num_activations`` this is one spline per
    channel. Any number of trailing dims is allowed.

    Args:
        num_activations (int): number of splines A.
        num_knots (int): number of coefficients K >= 2 per spline.
        x_min, x_max (float): first and last knot.
        init: 'leaky_relu' (default), 'relu', 'identity', 'zero',
            'even_odd', a float (constant), or a callable mapping the knots
            (K,) to values (K,) or (A, K). The coefficients are the values
            of this function at the knots.
        linear_term (bool): if True, learn an extra ``b1 * x + b0`` per
            spline (initialised to zero), evaluated inside the spline op.
            Not available with slope bounds.
        backend (str): 'auto' (default: fused Triton kernels for CUDA
            inputs in float32, float16 or bfloat16, plain PyTorch
            otherwise), 'torch' or 'triton'. See
            ``deepsplines.functional.linear_spline``.
        slope_min, slope_max (float or None): bounds on the slopes of the
            splines (default None: no bound).

    Slope bounds: with ``slope_min`` and/or ``slope_max``, the spline
    evaluated is that of ``projected_coefficients``: the slopes of the
    trained ``coefficients`` clamped to the bounds (see
    ``deepsplines.functional.project_slopes``, the projection of BIG's
    LinearSpline). The bounds then hold for the whole function, including
    its extrapolation: e.g. ``slope_min=0, slope_max=1`` gives
    non-decreasing, 1-Lipschitz activations. ``relu_slopes``, ``tv2``,
    ``num_active_knots``, ``sparsify`` and ``deepsplines.regularizers`` use
    the projected coefficients. The projection adds a few small ops per
    call, before the spline op.

    Mixed precision: under ``torch.autocast`` (float16/bfloat16 inputs,
    float32 parameters) the spline is computed in float32 and its output
    has the input's dtype, like ReLU; the parameter gradients are float32.

    Parameters:
        coefficients: (A, K).
        linear_weight, linear_bias: (A,), only if linear_term.
    """
    def __init__(self, num_activations, num_knots, x_min, x_max,
                 init='leaky_relu', linear_term=False, backend='auto',
                 slope_min=None, slope_max=None):
        super().__init__()
        if int(num_activations) < 1:
            raise ValueError('num_activations must be a positive integer.')
        if int(num_knots) < 2:
            raise ValueError('num_knots must be at least 2.')
        if not float(x_max) > float(x_min):
            raise ValueError('x_max must be larger than x_min.')
        slope_min, slope_max = check_slope_bounds(slope_min, slope_max)
        if linear_term and (slope_min is not None or slope_max is not None):
            raise ValueError('linear_term cannot be combined with slope '
                             'bounds: the bounds apply to the whole '
                             'function, and the spline already contains '
                             'its linear part.')

        self.num_activations = int(num_activations)
        self.num_knots = int(num_knots)
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.step = (self.x_max - self.x_min) / (self.num_knots - 1)
        self.init = init
        self.linear_term = bool(linear_term)
        self.backend = backend
        self.slope_min = slope_min
        self.slope_max = slope_max

        knots = self.x_min + self.step * torch.arange(self.num_knots,
                                                      dtype=torch.float64)
        # non-persistent: derived from the config, follows .to()
        self.register_buffer('knots', knots.float(), persistent=False)
        self.coefficients = nn.Parameter(
            _init_values(init, knots, self.num_activations).float())
        if self.linear_term:
            self.linear_weight = nn.Parameter(torch.zeros(num_activations))
            self.linear_bias = nn.Parameter(torch.zeros(num_activations))

    @classmethod
    def from_size_range(cls, num_activations, size, range_, **kwargs):
        """
        Legacy DeepSplines convention: ``size`` (odd) coefficients on
        ``k * T``, ``k = -(size//2) ... size//2``, ``T`` from
        ``grid_from_size_range(size, range_)``.
        """
        T = grid_from_size_range(size, range_)
        half = int(size) // 2
        return cls(num_activations, int(size), -half * T, half * T,
                   **kwargs)

    @property
    def projected_coefficients(self):
        """ (A, K) coefficients with the slope bounds applied (see the class
        docstring); ``coefficients`` itself without bounds. Differentiable.
        The linear term is not included. """
        return project_slopes(self.coefficients, self.step, self.slope_min,
                              self.slope_max)

    def effective_coefficients(self):
        """ (A, K) coefficients actually evaluated (slope bounds applied,
        linear term folded). """
        c = self.projected_coefficients
        if self.linear_term:
            c = (c + self.linear_weight.unsqueeze(1) * self.knots +
                 self.linear_bias.unsqueeze(1))
        return c

    def forward(self, x):
        """ x: (N, C, *) with C % num_activations == 0. Returns x.shape.
        Without slope bounds, one autograd node: the grouping and the linear
        term are done inside the op. """
        c = self.projected_coefficients
        if self.linear_term:
            return linear_spline(x, c, self.x_min, self.step,
                                 backend=self.backend,
                                 linear_weight=self.linear_weight,
                                 linear_bias=self.linear_bias)
        return linear_spline(x, c, self.x_min, self.step,
                             backend=self.backend)

    @property
    def slopes(self):
        """ (A, K-1) slope of each segment (linear term included). """
        c = self.effective_coefficients()
        return (c[:, 1:] - c[:, :-1]) / self.step

    @property
    def relu_slopes(self):
        """
        (A, K-2) slope changes a_k = (c_{k+1} - 2 c_k + c_{k-1}) / step at
        the interior knots t_1 ... t_{K-2}, so that
        f(x) = c_0 + s_0 (x - t_0) + sum_k a_k ReLU(x - t_k), with c the
        projected coefficients (slope bounds applied). The linear term does
        not change them.
        """
        c = self.projected_coefficients
        return (c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]) / self.step

    def tv2(self):
        """ (A,) second-order total variation ||a||_1 of each spline. """
        return self.relu_slopes.abs().sum(1)

    def num_active_knots(self, threshold=0.):
        """ (A,) number of interior knots with |a_k| > threshold. """
        with torch.no_grad():
            return (self.relu_slopes.abs() > threshold).sum(1)

    @torch.no_grad()
    def sparsify(self, threshold, mode='drop'):
        """
        Remove the knots whose slope change is small (|a_k| <= threshold,
        a = relu_slopes) and rebuild the coefficients.

        The first two coefficients c_0, c_1 (hence the linear part at the
        left end) are kept and the others are rebuilt from the new a_k, in
        float64 to avoid accumulating rounding errors. The linear term, if
        any, is not changed. TV(2) training makes many a_k small but never
        exactly zero; this post-processing step removes them.

        With slope bounds, it starts from the projected coefficients and
        stores the result in ``coefficients``. Removing knots changes the
        slopes to their right, so where that takes a slope past a bound,
        the projection clamps it again when the spline is evaluated (which
        puts a smaller knot back).

        Args:
            threshold (float >= 0).
            mode (str):
                'drop' (default): set the small a_k to zero, as in Bohra et
                al. (2020), App. B. Removing a_j changes the function by
                -a_j ReLU(x - t_j), which grows linearly right of t_j.
                'merge': add each small a_j to the nearest kept knot of the
                same spline (if any). The sum of the slope changes, hence the
                slope right of each cluster of knots, is preserved: the
                function changes only between t_j and that knot, by at most
                |a_j| |t_j - t_kept|. Better when a kink of the data is
                spread over neighbouring knots.
        Returns:
            (A,) number of active knots left in each spline.
        """
        if float(threshold) < 0:
            raise ValueError('threshold must be non-negative.')
        if mode not in ('drop', 'merge'):
            raise ValueError(f"mode must be 'drop' or 'merge', got {mode!r}.")
        c = self.projected_coefficients.double()
        step = self.step
        a = (c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]) / step
        keep = a.abs() > float(threshold)
        if mode == 'merge':
            # not a hot path: a Python loop over the splines is fine
            merged = torch.zeros_like(a)
            positions = torch.arange(a.shape[1], device=a.device)
            for i in range(a.shape[0]):
                kept = positions[keep[i]]
                if kept.numel() == 0:
                    continue
                nearest = kept[(positions.view(-1, 1) - kept.view(1, -1))
                               .abs().argmin(1)]
                merged[i].index_add_(0, nearest, a[i])
            a = merged
        else:
            a = torch.where(keep, a, torch.zeros_like(a))
        s0 = (c[:, 1:2] - c[:, 0:1]) / step  # slope of the first segment
        slopes = torch.cat([s0, s0 + torch.cumsum(a, 1)], 1)  # (A, K-1)
        new_c = torch.cat([c[:, 0:1],
                           c[:, 0:1] + torch.cumsum(slopes * step, 1)], 1)
        self.coefficients.copy_(new_c.to(self.coefficients.dtype))
        return keep.sum(1)

    def extra_repr(self):
        s = (f'num_activations={self.num_activations}, '
             f'num_knots={self.num_knots}, '
             f'range=[{self.x_min:.4g}, {self.x_max:.4g}], '
             f'init={self.init!r}, linear_term={self.linear_term}')
        if self.slope_min is not None or self.slope_max is not None:
            s += f', slope_min={self.slope_min}, slope_max={self.slope_max}'
        return s
