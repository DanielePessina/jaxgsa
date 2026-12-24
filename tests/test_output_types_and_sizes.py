"""Integer, boolean and very large outputs give the indices of ordinary floats."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa._core import moments

PROBLEM = jaxgsa.Problem.from_dict({name: (0.0, 1.0) for name in "abc"})
X = np.random.default_rng(0).random((400, 3))
KEY = jax.random.key(0)


def _model(x):
    return x[:, 0] + 2 * x[:, 1] ** 2 + x[:, 0] * x[:, 2]


METHODS = {
    "rank": (jaxgsa.rank, ("S1",), {}),
    "pawn": (jaxgsa.pawn, ("pawn",), {}),
    "hsic": (jaxgsa.hsic, ("R2", "p_values"), {"key": KEY, "n_perms": 20}),
    "ot": (jaxgsa.optimal_transport, ("ot", "advective", "diffusive", "S1"), {}),
    "pce": (jaxgsa.pce, ("S1", "ST"), {}),
    "hdmr": (jaxgsa.hdmr, ("S", "ST"), {}),
    "borgonovo": (jaxgsa.borgonovo, ("delta", "S1"), {}),
}


def _fields(name, Y, **kwargs):
    module, fields, options = METHODS[name]
    dtype = jnp.result_type(float)
    result = module.analyze(
        PROBLEM, jnp.asarray(X, dtype), Y, verbose=False, **{**options, **kwargs}
    )
    return result, [np.asarray(getattr(result, field)) for field in fields]


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
@pytest.mark.parametrize("name", METHODS)
def test_integer_and_boolean_outputs(name, x64):
    """T4: the same indices as the same values stored as floats."""
    with jax.enable_x64(x64):
        counts = np.round(50 * _model(X)).astype(np.int32)
        cases = [counts] if name == "borgonovo" else [counts, counts > 60]
        for Y in cases:
            got = _fields(name, jnp.asarray(Y))[1]
            expected = _fields(name, jnp.asarray(Y, jnp.result_type(float)))[1]
            for a, b in zip(got, expected, strict=True):
                assert np.isfinite(a).all()
                np.testing.assert_allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
@pytest.mark.parametrize("standardize", [False, True])
def test_morris_of_integer_outputs(standardize, x64):
    """T4: the step must stay a fraction."""
    with jax.enable_x64(x64):
        design = jaxgsa.morris.sample(PROBLEM, 32, seed=0, verbose=False)
        counts = np.round(50 * _model(np.asarray(design.samples))).astype(np.int32)
        got, expected = (
            jaxgsa.morris.analyze(design, Y, standardize_outputs=standardize, verbose=False)
            for Y in (jnp.asarray(counts), jnp.asarray(counts, jnp.result_type(float)))
        )
        for field in ("mu", "mu_star", "sigma"):
            np.testing.assert_allclose(getattr(got, field), getattr(expected, field), rtol=1e-5)
        assert float(jnp.min(got.mu_star)) > 0.0


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
@pytest.mark.parametrize("name", ["rank", "ot"])
def test_very_large_outputs(name, x64):
    """T4: the squares overflow, and the indices do not depend on the scale."""
    with jax.enable_x64(x64):
        dtype = jnp.result_type(float)
        Y = jnp.asarray(_model(X), dtype)
        big = Y * (1e155 if x64 else 1e21)
        options = {"n_bootstrap": 10, "key": KEY}
        (a, got), (b, expected) = (_fields(name, y, **options) for y in (big, Y))
        for x, y in zip(got, expected, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-5)
        np.testing.assert_allclose(a.S1_conf, b.S1_conf, atol=1e-5)


def test_shrink_large_leaves_ordinary_and_small_slices():
    Y = jnp.asarray([[1.0, 1e-30, 3e20], [1.4, 3e-30, 5e20]], jnp.float32)
    out = moments.shrink_large(Y)
    np.testing.assert_allclose(out[:, :2], Y[:, :2], rtol=1e-6)
    assert float(jnp.max(jnp.abs(out[:, 2]))) < 4.0
    grad = jax.grad(lambda y: moments.shrink_large(y)[1, 2])(Y)
    np.testing.assert_allclose(grad[1, 2], out[1, 2] / Y[1, 2], rtol=1e-6)
