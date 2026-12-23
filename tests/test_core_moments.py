"""The two-pass centring helper keeps the variance of a nearly constant column exact.

``jnp.var`` centres on the rounded mean. For a column whose values differ by
a few units in the last place, the error of that mean is about the spread
itself, and the variance carries its square (float32, ``1 + 1e-6 * u`` at
N = 256: 1.64e-13 against an exact 8.43e-14). :mod:`jaxgsa._core.moments`
subtracts the mean of the centred values a second time. rank and dgsm use it.
"""

from __future__ import annotations

from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa._core import moments

X64 = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])

# (offset, spread) pairs that leave 2 to 20 distinct values at N = 256.
NEAR = {
    False: [(0.1, 1e-7), (1.0, 1e-6), (1000.0, 1e-3), (0.3, 3e-8)],
    True: [(0.3, 3e-16), (1.0, 1e-15), (1000.0, 1e-12), (0.1, 3e-17)],
}


def _dtype(x64: bool) -> type[np.floating]:
    return np.float64 if x64 else np.float32


def _exact_variance(y: np.ndarray) -> float:
    """Population variance of the float values in ``y``, in exact arithmetic."""
    values = [Fraction(float(v)) for v in y]
    mean = sum(values, Fraction(0)) / len(values)
    return float(sum(((v - mean) ** 2 for v in values), Fraction(0)) / len(values))


@X64
@pytest.mark.parametrize("case", range(4))
def test_variance_of_a_nearly_constant_column_is_exact(x64, case):
    offset, spread = NEAR[x64][case]
    dt = _dtype(x64)
    u = np.random.default_rng(case).uniform(size=256)
    y = (offset + spread * u).astype(dt)
    assert 2 <= np.unique(y).size <= 20
    with jax.enable_x64(x64):
        got = float(moments.variance(jnp.asarray(y)))
    np.testing.assert_allclose(got, _exact_variance(y), rtol=1e-6 if x64 else 1e-4)


@X64
def test_variance_and_centre_match_a_float64_reference(x64):
    """Any axis, against float64 on the same values; and ``jnp.var`` on ordinary data."""
    dt = _dtype(x64)
    rng = np.random.default_rng(0)
    y = (rng.normal(size=(300, 2, 3)) * [1.0, 10.0, 1e-3] + [0.0, 50.0, -7.0]).astype(dt)
    y64 = y.astype(np.float64)
    rtol = 1e-6 if x64 else 1e-4
    # A centred value near 0 has no relative accuracy, so the absolute part of
    # the tolerance is a few units in the last place of the largest |y|.
    atol = 10 * float(np.finfo(dt).eps) * float(np.abs(y64).max())
    with jax.enable_x64(x64):
        Y = jnp.asarray(y)
        # Along axis 1 the third column holds pairs like -7.0004, -6.9991:
        # nearly constant, where jnp.var is off. The reference is float64.
        for axis in (0, 1):
            np.testing.assert_allclose(
                np.asarray(moments.variance(Y, axis=axis)), y64.var(axis=axis), rtol=rtol
            )
            centred = np.asarray(moments.centre(Y, axis=axis))
            assert centred.shape == y.shape
            np.testing.assert_allclose(
                centred, y64 - y64.mean(axis=axis, keepdims=True), rtol=rtol, atol=atol
            )
        # Along axis 0 the data is ordinary: the same values as jnp.var.
        np.testing.assert_allclose(
            np.asarray(moments.variance(Y, axis=0)), np.asarray(jnp.var(Y, axis=0)), rtol=rtol
        )


@X64
def test_gradient_of_the_variance_is_the_usual_one(x64):
    dt = _dtype(x64)
    y = np.random.default_rng(1).normal(size=64).astype(dt) + 3.0
    with jax.enable_x64(x64):
        grad = np.asarray(jax.grad(lambda v: moments.variance(v))(jnp.asarray(y)))
    expected = 2.0 * (y.astype(np.float64) - y.astype(np.float64).mean()) / y.size
    np.testing.assert_allclose(grad, expected, rtol=1e-6 if x64 else 1e-4, atol=1e-7)


@X64
def test_forward_mode_and_vmap_go_through_the_barrier(x64):
    """jacfwd and vmap of variance agree with the closed form and with jnp.var."""
    dt = _dtype(x64)
    y = np.random.default_rng(2).normal(size=(5, 32)).astype(dt) + 3.0
    rtol, atol = (1e-6, 1e-9) if x64 else (1e-4, 1e-6)
    with jax.enable_x64(x64):
        jac = np.asarray(jax.jacfwd(lambda v: moments.variance(v))(jnp.asarray(y[0])))
        batched = np.asarray(jax.vmap(moments.variance)(jnp.asarray(y)))
    y64 = y.astype(np.float64)
    expected = 2.0 * (y64[0] - y64[0].mean()) / y.shape[1]
    np.testing.assert_allclose(jac, expected, rtol=rtol, atol=atol)
    np.testing.assert_allclose(batched, y64.var(axis=1), rtol=rtol, atol=atol)


@X64
def test_power_of_two_scale_brings_each_spread_into_half_to_one(x64):
    """Spreads from 1e-30 to 1e30 (float32) or 1e-150 to 1e150 (float64) land in [0.5, 1).

    The scale is a power of 2, so log2 of it is an integer. A constant column
    and a non-finite one get 1.
    """
    dt = _dtype(x64)
    top = 150 if x64 else 30
    spreads = 10.0 ** np.linspace(-top, top, 41)
    u = np.random.default_rng(3).uniform(0.0, 1.0, (64, 1))
    varying = 5.0 * spreads[None, :] + spreads[None, :] * u
    cols = np.concatenate([varying, np.full((64, 1), 0.3), np.full((64, 1), 7.0)], axis=1)
    cols = cols.astype(dt)
    cols[3, -1] = np.inf
    with jax.enable_x64(x64):
        scale = np.asarray(moments.power_of_two_scale(jnp.asarray(cols), axis=0), np.float64)
    spread = (cols.max(axis=0).astype(np.float64) - cols.min(axis=0)) * scale
    assert np.all((spread[:-2] >= 0.5) & (spread[:-2] < 1.0))
    # A power of 2 has no mantissa bits set (checked on the float64 bits).
    assert np.all((scale.view(np.int64) & ((1 << 52) - 1)) == 0)
    np.testing.assert_allclose(scale[-2:], 1.0)


@X64
def test_power_of_two_scale_of_a_spread_that_overflows(x64):
    """Finite values of both signs near the largest float are scaled too."""
    with jax.enable_x64(x64):
        dtype = jnp.float64 if x64 else jnp.float32
        top = 0.9 * float(jnp.finfo(dtype).max)
        x = jnp.asarray([-top, 0.1 * top, top], dtype)
        scale = moments.power_of_two_scale(x)
        assert 0.0 < float(scale) < 1.0
        assert np.isfinite(float(jnp.var(x * scale)))
