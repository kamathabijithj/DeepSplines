"""
Stateless spline ops. Modules holding the coefficients are in
``deepsplines.nn``.
"""

from deepsplines.functional.constraints import project_slopes
from deepsplines.functional.linear_spline import (LinearSplineFunction,
                                                  linear_spline)

__all__ = ['linear_spline', 'LinearSplineFunction', 'project_slopes']
