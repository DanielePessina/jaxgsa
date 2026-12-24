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
    """T4: the float64 answer comes back as float32."""
    X, Y = (jnp.asarray(a) for a in _data())
    _close(_indices(X, Y), _wide(_indices))


def test_transforms_match_float64_when_x64_is_on():
    """T4: with x64 on, ``jit`` and ``vmap`` run the float64 fit too."""
    want = _wide(_indices)
    with jax.enable_x64(True):
        X, Y = (jnp.asarray(a) for a in _data())
        _close(jax.jit(_indices)(X, Y), want)
        _close(jax.vmap(lambda y: _indices(X, y), in_axes=1)(Y), want)


# With x64 off, JAX cannot compile a transformed float64 trace, so these keep
# float32.
# Each takes a function of a vector and returns the function to call on it.
TRANSFORMS = {
    "jit": jax.jit,
    "jit-of-closed-over-data": lambda f: lambda c: jax.jit(lambda s: s * f(c))(1.0),
    "vmap": lambda f: lambda c: jax.vmap(f)(jnp.stack([c, c + 0.1])),
    "jit-vmap": lambda f: lambda c: jax.jit(jax.vmap(f))(jnp.stack([c, c + 0.1])),
    "vmap-jit": lambda f: lambda c: jax.vmap(jax.jit(f))(jnp.stack([c, c + 0.1])),
    "jacfwd": jax.jacfwd,
    "jit-jacfwd": lambda f: jax.jit(jax.jacfwd(f)),
    "jacfwd-jit": lambda f: jax.jacfwd(jax.jit(f)),
    "jit-jvp": lambda f: jax.jit(lambda c: jax.jvp(f, (c,), (c + 1.0,))[1]),
    "jit-vmap-jacfwd": lambda f: lambda c: jax.jit(jax.vmap(jax.jacfwd(f)))(jnp.stack([c, c])),
    "jit-jacfwd-jacfwd": lambda f: jax.jit(jax.jacfwd(jax.jacfwd(f))),
    "map": lambda f: lambda c: jax.lax.map(f, jnp.stack([c, c + 0.1])),
    "scan": lambda f: lambda c: jax.lax.scan(lambda s, _: (s, f(s)), c, length=2)[1],
    "checkpoint": lambda f: jax.jit(jax.jacfwd(jax.checkpoint(f))),
}


@pytest.mark.parametrize(
    ("name", "widths"),
    [(name, {}) for name in TRANSFORMS]
    + [
        (name, widths)
        for name in ("jit-vmap", "vmap-jit", "jit-jacfwd", "jacfwd-jit")
        for widths in ({"batch_size": 60}, {"slice_chunk_size": 1})
    ],
)
def test_transforms_run_when_x64_is_off(name, widths, monkeypatch):
    """T4: every transform gives what it gives on the plain float32 fit."""
    X, Y = (jnp.asarray(a[:150]) for a in _data())
    directions = jnp.asarray(np.random.default_rng(1).random((2, *X.shape)), jnp.float32) / 100

    def f(c):
        moved = X + jnp.tensordot(c, directions, 1)
        return hdmr.indices(PROBLEM, moved, Y, order=2, max_iter=5, n_intervals=1, **widths).ST

    c = jnp.zeros(2, jnp.float32)
    with jax.enable_x64(False):
        got = TRANSFORMS[name](f)(c)
        monkeypatch.setattr(hdmr_impl, "runs_on_cpu", lambda *arrays: False)
        want = TRANSFORMS[name](f)(c)
    assert got.dtype == np.float32 and np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "transform",
    [
        lambda f: jax.jacfwd(jax.jit(f)),
        lambda f: jax.jacfwd(lambda s: jax.lax.map(f, s * jnp.ones(2))),
    ],
    ids=["jacfwd-jit", "jacfwd-map"],
)
def test_transforms_run_on_unchanged_closed_over_data(transform):
    """T4: no operand of the fit is a tracer here, but JAX still stages it."""
    X, Y = (jnp.asarray(a[:150]) for a in _data())

    def f(s):
        return s * hdmr.indices(PROBLEM, X, Y, order=2, max_iter=5, n_intervals=1).ST

    with jax.enable_x64(False):
        got = transform(f)(1.0)
        want = jax.jit(f)(1.0)
    assert got.dtype == np.float32
    np.testing.assert_allclose(got, np.broadcast_to(want, got.shape), atol=1e-3)


def test_shapley_indices_run_under_transforms():
    """T4: the HDMR backend of Shapley effects goes through the same fit."""
    X, Y = (jnp.asarray(a[:150]) for a in _data())

    def total(s):
        out = shapley.indices(PROBLEM, X * s, Y, backend="hdmr", order=2, n_intervals=1)
        return jax.tree.leaves(out)[0]

    s = jnp.float32(0.99)
    with jax.enable_x64(False):
        assert np.isfinite(jax.jit(jax.jacfwd(total))(s)).all()
        np.testing.assert_allclose(jax.jit(total)(s), total(s), atol=5e-2)


def test_forward_gradient_matches_float64(x64):
    """T4: ``jacfwd`` of the fit, in either precision."""

    def jac(X, Y):
        return jax.jacfwd(lambda s: _indices(X, jnp.sin(s * Y)).ST)(jnp.ones((), Y.dtype))

    X, Y = (jnp.asarray(a) for a in _data())
    # The primal is rounded to float32 before the fit, so the tolerance is wider.
    # With x64 off the fit itself is float32.
    _close(jac(X, Y), _wide(jac), atol=1e-4 if x64 else 2e-2)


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


@pytest.mark.parametrize("ridge", [1e-6, 1e-2])
def test_a_float32_fit_keeps_first_order_effects_out_of_the_pairs(ridge):
    """T4: the pair terms are projected off the oscillating directions too.

    Their eigenvalues are about 1e-4 of the largest. A cut above that dropped
    them, and with ``ridge=1e-2`` two pairs of Ishigami took 0.14 each of the
    first-order effect of ``x2``. Here the fit runs in float32, as in ``jit``.
    """
    X = np.random.default_rng(0).uniform(-np.pi, np.pi, (2000, 3))
    Y = np.sin(X[:, 0]) + 7 * np.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * np.sin(X[:, 0])
    problem = Problem.from_dict({f"x{i}": (-np.pi, np.pi) for i in range(3)})

    def fit(x, y):
        return hdmr.indices(problem, x, y, order=2, ridge=ridge).S

    with jax.enable_x64(False):
        got = jax.jit(fit)(jnp.asarray(X, "float32"), jnp.asarray(Y, "float32"))
    with jax.enable_x64(True):
        want = fit(jnp.asarray(X), jnp.asarray(Y))
    # Terms: x1, x2, x3, (x1, x2), (x1, x3), (x2, x3).
    np.testing.assert_allclose(got[jnp.array([3, 5])], want[jnp.array([3, 5])], atol=0.01)


@pytest.mark.parametrize(("D", "N"), [(8, 300), (8, 1024), (15, 300)])
def test_a_float32_fit_keeps_the_effect_of_a_strong_pair(D, N):
    """T4: the pair system stays positive definite in float32.

    N = 300 has more pair coefficients than rows, N = 1024 fewer. The older
    fit, by CG with a cut of ``sqrt(eps)`` in the projection, was off by
    0.014 to 0.13 in ``S``.
    """
    rng = np.random.default_rng(0)
    X = rng.random((N, D))
    Y = 2 * (2 * X[:, 0] - 1) * (2 * X[:, 1] - 1) + 0.5 * X[:, 0] - 0.3 * X[:, 1]
    Y = Y + 0.02 * Y.std() * rng.normal(size=N)
    problem = Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(D)})

    def fit(x, y):
        return hdmr.indices(problem, x, y, order=2).S

    with jax.enable_x64(False):
        got = jax.jit(fit)(jnp.asarray(X, "float32"), jnp.asarray(Y, "float32"))
    with jax.enable_x64(True):
        want = fit(jnp.asarray(X), jnp.asarray(Y))
    np.testing.assert_allclose(got, want, atol=5e-3)
