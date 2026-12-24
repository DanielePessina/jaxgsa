"""The ``engine="blood"`` of ``vkoga.analyze`` against JAX.

Both engines get the same folds and input draws. The comparison tests need the
``jaxgsa-blood`` package, which is not a dependency. Without it they are
skipped.
"""

import importlib
import sys
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa import vkoga
from jaxgsa._core.batching import get_memory_budget

try:
    _MISSING = not hasattr(importlib.import_module("jaxgsa_blood"), "vkoga_cv")
except (ImportError, OSError):
    _MISSING = True
needs_blood = pytest.mark.skipif(_MISSING, reason="jaxgsa-blood is not installed")

_INDICES = ("S_TC", "S_TU", "S_U", "S_C", "S_IU")
_SMALL: dict[str, Any] = {
    "max_centers": 60,
    "n_folds": 4,
    "n_outer": 64,
    "n_inner": 32,
    "n_variance": 1024,
}


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 240, d: int = 3):
    rng = np.random.default_rng(0)
    X = rng.random((n, d))
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(6 * X[:, :1]) * c + X[:, 1:2] * X[:, -1:] + 5
    return jnp.asarray(X, dtype), jnp.asarray(Y.reshape(n, *shape), dtype)


def _problem(d: int = 3, rho: float = 0.0):
    correlation = np.eye(d) * (1 - rho) + rho if rho else None
    return jaxgsa.Problem.from_dict(
        {f"x{i}": (0.0, 1.0) for i in range(d)}, correlation=correlation
    )


def _run(X, Y, engine: Any, rho: float = 0.0, **kwargs: Any) -> tuple[Any, list[str]]:
    kwargs = _SMALL | {"key": 0, "verbose": False} | kwargs
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Not from the engines: two test processes share one compile cache.
        warnings.filterwarnings("ignore", message="Error (read|writ)ing persistent")
        result = vkoga.analyze(_problem(X.shape[1], rho), X, Y, engine=engine, **kwargs)
    return result, [str(w.message) for w in caught]


def _compare(X, Y, tol: float = 1e-7, **kwargs: Any) -> Any:
    """Assert equal results and warnings, and return the Blood result."""
    (ref, before), (got, after) = (_run(X, Y, engine, **kwargs) for engine in ("jax", "blood"))
    assert before == after
    assert (ref.gamma, ref.ridge, ref.n_centers) == (got.gamma, got.ridge, got.n_centers)
    fields = [*_INDICES, "variance", "rmse", "explained_variance", "cv_rmse"]
    fields += [f"{name}_conf" for name in _INDICES]
    for name in fields:
        a, b = getattr(ref, name), getattr(got, name)
        assert (a is None) == (b is None), name
        if a is not None:
            assert (a.shape, a.dtype) == (b.shape, b.dtype), name
            size = max(1.0, float(jnp.nanmax(jnp.abs(a), initial=0.0)))
            np.testing.assert_allclose(b, a, rtol=0, atol=tol * size, err_msg=name)
    return got


# A narrow kernel keeps the greedy choice above rounding, so the engines must agree closely.
@needs_blood
@pytest.mark.parametrize("shape", [(), (1,), (3,), (2, 2)])
@pytest.mark.parametrize("rho", [0.0, 0.5])
def test_same_result(shape, rho):
    X, Y = _data(shape)
    got = _compare(X, Y, rho=rho, gamma=5.0)
    new = jnp.asarray(np.random.default_rng(1).random((50, 3)))
    ref, _ = _run(X, Y, "jax", rho=rho, gamma=5.0)
    np.testing.assert_allclose(got.predict(new), ref.predict(new), atol=1e-6)


@needs_blood
def test_same_grid_choice():
    X, Y = _data((2,))
    (ref, _), (got, _) = (_run(X, Y, engine) for engine in ("jax", "blood"))
    assert ref.gamma == got.gamma
    np.testing.assert_allclose(got.cv_rmse, ref.cv_rmse, rtol=0.05)
    for name in _INDICES:
        np.testing.assert_allclose(getattr(got, name), getattr(ref, name), atol=1e-4)


@needs_blood
def test_same_intervals():
    X, Y = _data((2,))
    _compare(X, Y, gamma=5.0, ridge=1e-4, n_bootstrap=6)


@needs_blood
def test_float32_data_is_fitted_in_float64():
    X, Y = _data()
    exact, _ = _run(X, Y, "blood", gamma=1.0, ridge=1e-5)
    got, messages = _run(X.astype("float32"), Y.astype("float32"), "blood", gamma=1.0, ridge=1e-5)
    # The fit keeps its digits, but ``predict`` works in float32 and can lose some.
    assert (
        messages == _run(X.astype("float32"), Y.astype("float32"), "jax", gamma=1.0, ridge=1e-5)[1]
    )
    for name in _INDICES:
        assert getattr(got, name).dtype == jnp.float32
        np.testing.assert_allclose(getattr(got, name), getattr(exact, name), atol=1e-4)


@needs_blood
@pytest.mark.parametrize("value", [0.0, 0.1])
def test_constant_output(value):
    X, Y = _data((2,))
    got = _compare(X, Y.at[:, 0].set(value), gamma=5.0, ridge=1e-5)
    assert jnp.isnan(got.S_TC[0]).all() and jnp.isfinite(got.S_TC[1]).all()


@needs_blood
def test_nonfinite_output():
    X, Y = _data((2,))
    got = _compare(X, Y.at[3, 0].set(jnp.nan), gamma=5.0, on_invalid="propagate")
    assert jnp.isnan(got.S_TC[0]).all() and jnp.isfinite(got.S_TC[1]).all()


@needs_blood
def test_small_memory_budget():
    X, Y = _data((3,))
    ref, _ = _run(X, Y, "blood", gamma=5.0)
    before = get_memory_budget()
    try:
        jaxgsa.config.set_memory_budget(2 * 2**20, unit="b")
        got, _ = _run(X, Y, "blood", gamma=5.0)
    finally:
        jaxgsa.config.set_memory_budget(before, unit="b")
    np.testing.assert_allclose(got.S_TC, ref.S_TC, atol=1e-10)


@needs_blood
def test_rmse_shows_the_digits_that_a_single_precision_predict_loses():
    """At a small gamma a float32 ``predict`` is mostly rounding error.

    That error changes with the computer and the batch width, so only its size is
    compared. The float64 fit is far better, and ``rmse`` must not report that one.
    """
    X, Y = _data((2,))
    exact, _ = _run(X, Y, "blood", gamma=0.05, ridge=1e-9)
    X, Y = X.astype("float32"), Y.astype("float32")
    got, messages = _run(X, Y, "blood", gamma=0.05, ridge=1e-9)
    of_predict = np.sqrt(np.mean((np.asarray(got.predict(X)) - np.asarray(Y)) ** 2, axis=0))
    assert any("single precision" in m for m in messages)
    assert np.all(np.asarray(got.rmse) > 3 * np.asarray(exact.rmse))
    np.testing.assert_allclose(got.rmse, of_predict, rtol=0.5)


@pytest.mark.parametrize("option", [{"batch_size": 50}, {"greedy_update": "incremental"}])
def test_an_option_the_kernel_does_not_have_is_refused(option):
    X, Y = _data()
    with pytest.raises(ValueError, match="engine='blood'"):
        _run(X, Y, "blood", **option)


def test_unknown_engine():
    X, Y = _data()
    with pytest.raises(ValueError, match="engine"):
        _run(X, Y, "fast")


def test_missing_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "jaxgsa_blood", None)
    X, Y = _data()
    with pytest.raises(ImportError, match="jaxgsa-blood"):
        _run(X, Y, "blood")
