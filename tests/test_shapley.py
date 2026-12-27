"""End-to-end Shapley checks against analytical variance fixtures."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa.benchmarks import ishigami, linear
from jaxgsa.problem import GaussianInputSpec, Problem
from jaxgsa.sampling import monte_carlo


@pytest.fixture(scope="module")
def linear_data():
    X = jnp.asarray(monte_carlo(linear.PROBLEM, n_samples=1024, seed=4))
    return X, linear.evaluate(X)


@pytest.fixture(scope="module")
def ishigami_data():
    X = jnp.asarray(monte_carlo(ishigami.PROBLEM, n_samples=2048, seed=5))
    return X, ishigami.evaluate(X)


@pytest.mark.parametrize("backend", ["pce", "hdmr"])
def test_linear_fixture_matches_true_shapley(backend, linear_data):
    X, Y = linear_data
    kwargs = {"backend": backend}
    if backend == "pce":
        kwargs["order"] = 2
    else:
        kwargs.update(order=2, max_iter=20)
    result = jaxgsa.shapley.analyze(linear.PROBLEM, X, Y, **kwargs)
    np.testing.assert_allclose(result.Sh, linear.ANALYTICAL_SHAPLEY, atol=0.05)
    np.testing.assert_allclose(result.Sh.sum(axis=-1), 1.0, atol=1e-5)


def test_ishigami_pce_matches_fixture(ishigami_data):
    X, Y = ishigami_data
    result = jaxgsa.shapley.analyze(ishigami.PROBLEM, X, Y, backend="pce", order=8)
    np.testing.assert_allclose(result.Sh, ishigami.ANALYTICAL_SHAPLEY, atol=0.04)


def test_wrapper_matches_fitted_result_method(linear_data):
    X, Y = linear_data
    wrapper = jaxgsa.shapley.analyze(linear.PROBLEM, X, Y, backend="pce", order=2)
    fitted = jaxgsa.pce.analyze(linear.PROBLEM, X, Y, order=2).shapley()
    np.testing.assert_array_equal(wrapper.Sh, fitted.Sh)
    np.testing.assert_array_equal(wrapper.S1, fitted.S1)
    np.testing.assert_array_equal(wrapper.ST, fitted.ST)


def test_multi_output_and_time_series_shapes(linear_data):
    X, Y = linear_data
    Y2 = jnp.stack([Y, 2.0 * Y + 1.0], axis=-1)
    Y3 = jnp.stack([Y2, 0.5 * Y2], axis=1)
    result = jaxgsa.shapley.analyze(linear.PROBLEM, X, Y3, backend="pce", order=2)
    assert result.Sh.shape == (2, 2, 3)
    np.testing.assert_allclose(result.Sh.sum(axis=-1), 1.0, atol=1e-5)


def test_bootstrap_returns_bracketed_effects(linear_data):
    X, Y = linear_data
    result = jaxgsa.shapley.analyze(
        linear.PROBLEM, X, Y, backend="pce", order=2, n_bootstrap=4, key=jax.random.key(3)
    )
    assert result.Sh_conf is not None
    assert np.asarray(result.Sh_conf).shape == (2, 3)
    assert np.all(np.asarray(result.Sh_conf[0]) <= np.asarray(result.Sh_conf[1]))


def test_correlative_hdmr_matches_closed_form():
    rho = 0.5
    problem = Problem.from_dict(
        {
            "x1": GaussianInputSpec(dist="gaussian", mean=0.0, variance=1.0),
            "x2": GaussianInputSpec(dist="gaussian", mean=0.0, variance=1.0),
        },
        correlation=np.array([[1.0, rho], [rho, 1.0]]),
    )
    L = np.linalg.cholesky(np.array([[1.0, rho], [rho, 1.0]]))
    X = jnp.asarray(np.random.default_rng(7).normal(size=(2048, 2)) @ L.T)
    Y = X[:, 0] + 2.0 * X[:, 1]
    result = jaxgsa.shapley.analyze(
        problem, X, Y, backend="hdmr", include_correlative=True, order=2, max_iter=20
    )
    expected = np.array([2.0 / 7.0, 5.0 / 7.0])
    np.testing.assert_allclose(result.Sh, expected, atol=0.06)


def test_constant_output_is_nan_with_a_warning(ishigami_data):
    X, _ = ishigami_data
    with pytest.warns(UserWarning, match="zero variance"):
        result = jaxgsa.shapley.analyze(ishigami.PROBLEM, X, jnp.ones(X.shape[0]), order=2)
    assert np.all(np.isnan(np.asarray(result.Sh)))


def test_invalid_backend_is_rejected(linear_data):
    X, Y = linear_data
    with pytest.raises(ValueError, match="backend"):
        jaxgsa.shapley.analyze(linear.PROBLEM, X, Y, backend="unknown")


def test_invalid_policy_drop_is_applied_once(linear_data):
    X, Y = linear_data
    dirty = Y.at[5].set(jnp.nan)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = jaxgsa.shapley.analyze(
            linear.PROBLEM,
            X,
            dirty,
            backend="pce",
            order=2,
            on_invalid="drop",
            n_bootstrap=5,
            key=0,
        )
    assert result.invalid.n_invalid == 1
    assert result.Sh_conf is not None and np.isfinite(result.Sh_conf).all()
    assert sum("non-finite" in str(w.message) for w in caught) == 1


_SCALED = 2.0**120


def _scaled_case(n: int = 256, d: int = 3):
    """A uniform problem and float32 data with a smooth response."""
    rng = np.random.default_rng(0)
    X = jnp.asarray(rng.uniform(0.0, 1.0, size=(n, d)).astype(np.float32))
    Y = (jnp.sin(3.0 * X[:, 0]) + X[:, 0] * X[:, 1] + 2.0 * X[:, -1] ** 2 + 0.5 * X[:, 1]).astype(
        jnp.float32
    )
    problem = Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(d)})
    return problem, X, Y


def _scale_output(Y):
    return (Y * jnp.asarray(_SCALED, jnp.float32)).astype(jnp.float32)


def test_pce_backend_indices_handle_scaled_output():
    problem, X, Y = _scaled_case()
    base = jaxgsa.shapley.indices(problem, X, Y, backend="pce", order=2)
    large = jaxgsa.shapley.indices(problem, X, _scale_output(Y), backend="pce", order=2)
    for name in ("Sh", "S1", "ST"):
        assert np.isfinite(np.asarray(getattr(large, name))).all()
        np.testing.assert_allclose(getattr(large, name), getattr(base, name), rtol=1e-3, atol=1e-4)


def test_pce_backend_bootstrap_handles_scaled_output():
    problem, X, Y = _scaled_case()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = jaxgsa.shapley.analyze(
            problem,
            X,
            _scale_output(Y),
            backend="pce",
            order=2,
            n_bootstrap=4,
            key=jax.random.key(0),
            keep_replicates=True,
            verbose=False,
        )
    assert isinstance(result, jaxgsa.shapley.ShapleyResult)
    assert np.isfinite(np.asarray(result.Sh)).all()
    assert result.ci is not None and result.ci.replicates is not None
    for name in ("Sh", "S1", "ST"):
        assert np.isfinite(np.asarray(result.ci.replicates[name])).all()


@pytest.mark.parametrize("scaled", [False, True], ids=["ordinary", "scaled"])
def test_pce_backend_indices_jit_vmap_and_grad_work_on_scaled_output(scaled):
    problem, X, Y = _scaled_case(n=128, d=2)
    ordinary = Y
    if scaled:
        Y = _scale_output(Y)

    def compute(X_, Y_):
        return jaxgsa.shapley.indices(problem, X_, Y_, backend="pce", order=2)

    eager = compute(X, Y)
    eager_values = tuple(np.asarray(a) for a in eager)

    jitted = jax.jit(compute)
    vmapped = jax.vmap(lambda y: compute(X, y))(jnp.stack([Y, 2.0 * Y]))
    for got, want in zip(jitted(X, Y), eager_values, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)
    for field, want in zip(vmapped, eager_values, strict=True):
        for lane in range(2):
            np.testing.assert_allclose(field[lane], want, rtol=1e-3, atol=1e-3)

    def total_st(X_, Y_):
        return compute(X_, Y_)[1].sum()

    grad_x = jax.jit(jax.grad(total_st, argnums=0))(X, Y)
    assert np.isfinite(np.asarray(grad_x)).all()
    assert np.abs(np.asarray(grad_x)).max() > 0.0

    factor = jnp.asarray(_SCALED if scaled else 1.0, jnp.float32)
    grad_y = jax.jit(jax.grad(lambda y: total_st(X, y) * factor))(Y)
    assert np.isfinite(np.asarray(grad_y)).all()
    assert np.abs(np.asarray(grad_y)).max() > 0.0

    grad_x_ordinary = jax.jit(jax.grad(total_st, argnums=0))(X, ordinary)
    grad_y_ordinary = jax.jit(jax.grad(lambda y: total_st(X, y)))(ordinary)
    np.testing.assert_allclose(grad_x, grad_x_ordinary, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(grad_y, grad_y_ordinary, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize(("dtype", "outlier"), [("float32", 1e15), ("float64", 1e130)])
def test_pce_bootstrap_one_large_value_leaves_other_resamples_finite(dtype, outlier):
    """A resample without the outlier must not take its scale."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 1.0, size=(300, 3)).astype(dtype)
    y = np.sin(3.0 * X[:, 0]) + X[:, 1] * X[:, 2]
    Y = np.stack([y, X[:, 2] - X[:, 0]], axis=1).astype(dtype)
    Y[7, 0] = outlier
    problem = Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    with jax.enable_x64(dtype == "float64"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = jaxgsa.shapley.analyze(
            problem,
            jnp.asarray(X),
            jnp.asarray(Y),
            backend="pce",
            order=2,
            n_bootstrap=20,
            key=0,
            keep_replicates=True,
            verbose=False,
        )
    assert isinstance(result, jaxgsa.shapley.ShapleyResult)
    assert result.ci is not None and result.ci.replicates is not None
    assert np.isfinite(np.asarray(result.ci.replicates["Sh"])).all()
