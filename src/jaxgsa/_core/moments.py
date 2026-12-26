"""Centring, variance and scaling that stay accurate for a nearly constant output.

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

:func:`power_of_two_scale` answers a different need: an output whose spread
is tiny or huge in absolute terms. Its squares and products can underflow
below the smallest normal float (about 1e-38 in float32), which XLA on CPU
flushes to 0, or overflow. A power of 2 multiplies every float exactly, so a
computation that is linear or scale-free in the output gives the same digits
on the scaled values, scaled, and the scaled values stay clear of both
limits.

:func:`overflow_scale` and :func:`undo_scale` are for a computation whose
result has the unit of the output. The scale is 1 for ordinary data, so nothing
changes there. The result is scaled back at the end. It is infinite only if its
own value does not fit the dtype.

References:
    Chan, Golub & LeVeque (1983). Algorithms for computing the sample
    variance: analysis and recommendations. The American Statistician
    37(3):242-247. doi:10.1080/00031305.1983.10483115.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core import cpu

__all__ = [
    "centre",
    "overflow_scale",
    "power_of_two_scale",
    "shrink_large",
    "shrink_scale",
    "undo_scale",
    "variance",
]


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


@partial(jax.jit, static_argnames=("axis",))
def power_of_two_scale(x: Array, axis: int = 0) -> Array:
    """Return the power of 2 that brings the spread of ``x`` along ``axis`` into [0.5, 1).

    The spread is ``max - min``. Multiplying ``x`` by the result is exact (no
    rounding) unless a product leaves the normal float range, so a caller
    that is linear or scale-free in ``x`` gets the same digits as from
    ``x`` itself. A constant or non-finite slice gets 1. The exponent is
    clipped so that the result is a normal float. No gradient flows through
    the result: it is a constant of the data.

    Args:
        x: Values, any shape, of a float dtype. Another dtype gets 1 everywhere.
        axis: The sample axis.

    Returns:
        The scale, with ``axis`` removed, in the dtype of ``x``.
    """
    x = jax.lax.stop_gradient(x)
    if not jnp.issubdtype(x.dtype, jnp.floating):
        return jnp.ones_like(jnp.max(x, axis=axis))
    high, low = jnp.max(x, axis=axis), jnp.min(x, axis=axis)
    spread = high - low
    # Finite values of both signs near the largest float have a spread that
    # overflows. Half of it does not.
    half = high / 2 - low / 2
    use_half = jnp.isinf(spread) & jnp.isfinite(half)
    spread = jnp.where(use_half, half, jnp.where(jnp.isfinite(spread), spread, 0.0))
    _, exponent = jnp.frexp(spread)
    exponent = exponent + use_half
    info = jnp.finfo(x.dtype)
    exponent = jnp.clip(exponent, -(info.maxexp - 1), -info.minexp)
    return jnp.ldexp(jnp.ones_like(spread), -exponent)


def shrink_large(x: Array, axis: int = 0) -> Array:
    """Multiply large slices of ``x`` by a power of 2, so that their squares are finite.

    For a computation that does not depend on the scale of ``x``. A slice with
    a spread below 1 is not scaled up: one whose variance underflows stays a
    zero-variance slice, as the warning about it says.

    Args:
        x: Values, any shape.
        axis: The sample axis.

    Returns:
        ``x`` times the smaller of 1 and :func:`power_of_two_scale`.
    """
    return x * jnp.expand_dims(jnp.minimum(power_of_two_scale(x, axis=axis), 1), axis)


def shrink_scale(x: Array, axis: int = 0) -> Array:
    """Return a power of 2 that shrinks large magnitudes along ``axis``, or 1.

    The scale follows the largest magnitude, not the spread, so a slice whose
    values all have one sign is not missed. It only shrinks: a slice of small
    values keeps its scale, so a variance that underflows stays zero. No
    gradient flows through it.

    Args:
        x: Values, any shape, of a float dtype.
        axis: The axis to reduce over.

    Returns:
        The scale in the dtype of ``x``, with ``axis`` removed.
    """
    x = jax.lax.stop_gradient(x)
    if not jnp.issubdtype(x.dtype, jnp.floating):
        return jnp.ones_like(jnp.max(x, axis=axis))
    largest = jnp.max(jnp.abs(x), axis=axis, initial=0.0, where=jnp.isfinite(x))
    _, exponent = jnp.frexp(largest)
    info = jnp.finfo(x.dtype)
    exponent = jnp.clip(exponent, -(info.maxexp - 1), -info.minexp)
    scale = jnp.ldexp(jnp.ones_like(largest), -exponent)
    return jnp.minimum(scale, 1.0)


def scale_down(xp: Any, largest: Any) -> Any:
    """Return the scale of :func:`overflow_scale` for slices with this largest absolute value.

    Args:
        xp: The array module, ``jax.numpy`` or ``numpy``.
        largest: The largest finite absolute value of each slice.
    """
    exponents = int(xp.finfo(largest.dtype).maxexp)
    large = largest > 2.0 ** (3 * exponents // 8)
    return xp.where(large, 2.0 ** -(5 * exponents // 8), 1.0).astype(largest.dtype)


def overflow_scale(x: Array, axis: int = 0) -> Array:
    """Return 1, or a small power of 2 where the squares of ``x`` could overflow.

    A slice is scaled when its largest finite absolute value is above ``2**48``
    (about 3e14, float32) or ``2**384`` (about 4e115, float64). The factor is
    ``2**-80`` or ``2**-640``. The scaled values and their differences are then
    far from both ends of the float range, and so are sums of their squares. No
    gradient flows through the result: it is a constant of the data.

    Args:
        x: Values, any shape. A dtype that is not floating gets 1 everywhere.
        axis: The sample axis.

    Returns:
        The scale, with ``axis`` removed. Undo it with :func:`undo_scale`. It is
        a NumPy array for a NumPy array of floats, and for finite floats in the
        CPU's memory.
    """
    if isinstance(x, np.ndarray) and np.issubdtype(x.dtype, np.floating):
        return scale_down(np, np.max(np.abs(x), axis=axis, initial=0.0, where=np.isfinite(x)))
    if axis == 0 and jnp.issubdtype(x.dtype, jnp.floating):
        view = cpu.view(x)
        if view is not None and view.size:
            # Ordinary data: one look at the whole array is cheaper than one per slice.
            largest = np.maximum(np.abs(view.max()), np.abs(view.min()))
            if np.isfinite(largest) and scale_down(np, largest) == 1:
                return np.ones(x.shape[1:], dtype=view.dtype)  # ty: ignore[invalid-return-type]
        found = cpu.column_range(x)
        if found is not None and found.finite:
            largest = np.maximum(np.abs(found.low), np.abs(found.high))
            return scale_down(np, largest.reshape(x.shape[1:]))
    return _overflow_scale(x, axis)


@partial(jax.jit, static_argnames=("axis",))
def _overflow_scale(x: Array, axis: int) -> Array:
    x = jax.lax.stop_gradient(x)
    if not jnp.issubdtype(x.dtype, jnp.floating):
        return jnp.ones_like(jnp.max(x, axis=axis))
    return scale_down(jnp, jnp.max(jnp.abs(x), axis=axis, initial=0.0, where=jnp.isfinite(x)))


def undo_scale(value: Array, scale: Array, power: int = 1) -> Array:
    """Return ``value`` divided ``power`` times by ``scale``.

    For a ``value`` with the unit of the output (``power=1``) or its square
    (``power=2``). The square of ``scale`` can underflow, so each division is
    its own step, and the barrier stops XLA from merging two of them.

    Args:
        value: Result computed from data times ``scale``.
        scale: From :func:`overflow_scale`, broadcastable to ``value``.
        power: How many times to divide.

    Returns:
        The result in the unit of the data. Infinite if it does not fit the dtype.
    """
    for _ in range(power):
        value = jax.lax.optimization_barrier(value) / scale
    return value
