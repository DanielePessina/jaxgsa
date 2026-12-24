"""The order-2 HDMR fit of float32 data runs in float64 on the CPU.

The reference in every test is the same data, cast to float64, under x64.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa import Problem, hdmr, shapley
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.hdmr import _analyze as hdmr_impl

pytestmark = pytest.mark.skipif(jax.default_backend() != "cpu", reason="CPU only")

D, N = 4, 400
PROBLEM = Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(D)})


@pytest.fixture(params=[False, True], ids=["x64-off", "x64-on"])
def x64(request):
    """Run the test under both settings of the caller's flag, and check it is kept."""
    with jax.enable_x64(request.param):
        yield request.param
        assert bool(jax.config.jax_enable_x64) is request.param


def _data() -> tuple[np.ndarray, np.ndarray]:
    X = np.random.default_rng(0).random((N, D)).astype(np.float32)
    y = np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2]
    return X, np.stack([y, y + 0.5 * X[:, 3] ** 2 * X[:, 0]], axis=1).astype(np.float32)


def _wide(f):
    """Return ``f`` on the data in float64."""
    X, Y = _data()
    with jax.enable_x64(True):
        return jax.tree.map(np.asarray, f(jnp.asarray(X, "float64"), jnp.asarray(Y, "float64")))


def _close(got, want, atol=1e-6):
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert a.dtype == np.float32
        np.testing.assert_allclose(a, b, atol=atol)


def _indices(X, Y):
    return hdmr.indices(PROBLEM, X, Y, order=2)


def test_indices_match_float64_and_return_float32(x64):
    """T4: eager, ``jit`` and ``vmap`` all give the float64 answer as float32."""
    X, Y = (jnp.asarray(a) for a in _data())
    want = _wide(_indices)
    _close(_indices(X, Y), want)
    _close(jax.jit(_indices)(X, Y), want)
    by_output = jax.vmap(lambda y: _indices(X, y), in_axes=1)(Y)
    _close(by_output, want)


def test_forward_gradient_matches_float64(x64):
    """T4: ``jacfwd`` goes through the casts."""

    def jac(X, Y):
        return jax.jacfwd(lambda s: _indices(X, jnp.sin(s * Y)).ST)(jnp.ones((), Y.dtype))

    X, Y = (jnp.asarray(a) for a in _data())
    # The primal is rounded to float32 before the fit, so the tolerance is wider.
    _close(jac(X, Y), _wide(jac), atol=1e-4)


@pytest.mark.parametrize("batch_size", [None, 150])
def test_analyze_and_its_intervals_match_float64(x64, batch_size):
    """T4: the point fit and the bootstrap draws, in one batch and in several."""
    kwargs = dict(order=2, n_bootstrap=5, key=0, batch_size=batch_size, verbose=False)

    def fields(X, Y):
        r = hdmr.analyze(PROBLEM, X, Y, **kwargs)
        return r.Sa, r.Sb, r.S, r.ST, r.S_conf, r.ST_conf, r.rmse

    X, Y = (jnp.asarray(a) for a in _data())
    _close(fields(X, Y), _wide(fields))


def test_predict_uses_the_float64_fit(x64):
    """T4: the stored float32 coefficients predict as the float64 ones do."""

    def predict(X, Y):
        return hdmr.analyze(PROBLEM, X, Y, order=2, verbose=False).predict(X[:50])

    X, Y = (jnp.asarray(a) for a in _data())
    _close(predict(X, Y), _wide(predict), atol=1e-5)


def test_shapley_backend_matches_float64(x64):
    """T4: Shapley effects and their intervals use the same fit."""

    def fields(X, Y):
        r = shapley.analyze(
            PROBLEM, X, Y, backend="hdmr", n_bootstrap=5, key=jax.random.key(0), verbose=False
        )
        return r.Sh, r.Sh_conf

    X, Y = (jnp.asarray(a) for a in _data())
    _close(fields(X, Y), _wide(fields))


def test_which_fits_run_in_float64(monkeypatch):
    """T4: only an order-2 fit of float32 data on the CPU changes precision."""
    X, Y = (jnp.asarray(a) for a in _data())
    assert hdmr_impl._fit_dtype(X, Y, 2) == np.float64
    assert hdmr_impl._fit_dtype(X, Y, 1) == np.float32
    assert hdmr_impl._fit_dtype(X[:, :1], Y, 2) == np.float32
    monkeypatch.setattr(hdmr_impl, "runs_on_cpu", lambda *arrays: False)
    assert hdmr_impl._fit_dtype(X, Y, 2) == np.float32
    assert _indices(X, Y).ST.dtype == np.float32


@pytest.mark.parametrize("scale", [1e-20, 1e25])
def test_every_route_agrees_where_the_float32_variance_is_out_of_range(scale):
    """The variance of the output underflows or overflows in float32, but not in float64."""
    X, Y = (jnp.asarray(a) for a in _data())
    want = np.asarray(_indices(X, Y).ST)
    Y = Y * jnp.float32(scale)
    np.testing.assert_allclose(_indices(X, Y).ST, want, atol=1e-5)
    kwargs = dict(n_bootstrap=5, key=0, verbose=False)
    for policy in ("raise", "propagate", "skip", "drop"):
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*zero variance")
            result = hdmr.analyze(PROBLEM, X, Y, order=2, on_invalid=policy, **kwargs)
        np.testing.assert_allclose(result.ST, want, atol=1e-5)
        assert np.isfinite(result.ST_conf).all()
    effects = shapley.analyze(PROBLEM, X, Y, backend="hdmr", **kwargs)
    assert np.isfinite(effects.Sh).all() and np.isfinite(effects.Sh_conf).all()


def test_a_constant_output_still_gives_nan_and_a_warning():
    X, Y = (jnp.asarray(a) for a in _data())
    Y = Y.at[:, 1].set(0.1)
    with pytest.warns(JaxgsaWarning, match="zero variance"):
        result = hdmr.analyze(PROBLEM, X, Y, order=2, verbose=False)
    assert np.isfinite(result.ST[0]).all() and np.isnan(result.ST[1]).all()
