"""Centring and variance that stay accurate for a nearly constant output.

Nothing in this module is public API. See :mod:`jaxgsa._core`.

A float mean of ``N`` values rounds. For an ordinary output the error is far
below the spread of the values, and it does not matter. For a nearly constant
output, whose values differ by a few units in the last place, the error of
the mean is about as large as the spread itself. A variance centred on that
mean carries the error squared: ``mean((y - m)**2) = var + delta**2``, with
``delta`` the error of ``m``. A covariance centred on it carries the same
``delta**2``. Measured in float32 with ``Y = 1 + 1e-6 * x1`` at ``N = 256``
(9 distinct values): ``jnp.var`` gave 1.64e-13, and the exact variance of the
same float32 values is 8.43e-14. The rank index of an inert input came out
0.45 instead of -0.07, and the dgsm upper bound 0.62 instead of 1.20.

:func:`centre` subtracts the mean of the centred values a second time. In
exact arithmetic this is the corrected two-pass algorithm of Chan, Golub &
LeVeque (1983), which subtracts ``sum(c)**2 / N`` from ``sum(c**2)``. The
first subtraction rounds only relative to its own result, so the centred
values keep their digits. Their mean is ``-delta`` plus a rounding error that
is small next to the spread, so the second subtraction removes ``delta``. A
variance or covariance of the result then carries only the square of that
small error. On ordinary data the second mean is a rounding-level number, so
the result changes at rounding level only.

For an exactly constant column the first pass leaves one repeated value. Its
float mean is usually that value exactly, and then the centred column is
exactly 0. That is not guaranteed: the sum is divided by ``N``, and when
``N`` is not a power of 2 that step can round (float32, ``N = 1e5``, value
123456.789: a variance of 3.5e-18). So the callers still decide a zero
variance with the exact :func:`jaxgsa._core.validation._zero_variance_mask`,
not with this variance alone.

References:
    Chan, Golub & LeVeque (1983). Algorithms for computing the sample
    variance: analysis and recommendations. The American Statistician
    37(3):242-247. doi:10.1080/00031305.1983.10483115.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

__all__ = ["centre", "variance"]


@partial(jax.jit, static_argnames=("axis",))
def centre(x: Array, axis: int = 0) -> Array:
    """Subtract the mean along ``axis``, with one correction pass.

    Args:
        x: Values, any shape.
        axis: The sample axis.

    Returns:
        ``x`` minus its mean along ``axis``, same shape as ``x``. The mean of
        the result is 0 up to a rounding of the spread of ``x``, also when
        ``x`` is nearly constant.
    """
    centred = x - jnp.mean(x, axis=axis, keepdims=True)
    return centred - jnp.mean(centred, axis=axis, keepdims=True)


@partial(jax.jit, static_argnames=("axis",))
def variance(x: Array, axis: int = 0) -> Array:
    """Population variance along ``axis`` (divisor ``N``), centred by :func:`centre`.

    Same quantity as ``jnp.var(x, axis=axis)``, but it does not carry the
    rounding error of the mean when ``x`` is nearly constant.

    Args:
        x: Values, any shape.
        axis: The sample axis.

    Returns:
        The variance, with ``axis`` removed.
    """
    # The same arithmetic as ``mean(centre(x)**2)``, written so that the
    # centred copy is never stored. Both reductions use ``x - mean``. XLA
    # merges the two equal expressions into one, writes it out as a full copy
    # of ``x``, and reads it twice. The barrier makes the second use a
    # different expression, so each reduction recomputes ``x - mean`` from
    # ``x``. Measured (float32, M1 Pro, x of shape (100000, 64)): 0.98 ms and
    # no temporary copy, against 2.3 ms with the copy; ``jnp.var`` takes
    # 0.63 ms.
    mean = jnp.mean(x, axis=axis, keepdims=True)
    shift = jnp.mean(x - mean, axis=axis, keepdims=True)
    mean_again = jax.lax.optimization_barrier(mean)
    return jnp.mean(((x - mean_again) - shift) ** 2, axis=axis)
