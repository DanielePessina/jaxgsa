"""The compiled engines of ``vkoga.analyze`` against JAX.

Both engines get the same folds and input draws. The comparison tests need the
compiled engine and are skipped without it.
"""

import copy
import pickle
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import recorded_warnings

import jaxgsa
from jaxgsa import vkoga
from jaxgsa._core.batching import get_memory_budget
from jaxgsa.vkoga import _analyze, _blood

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
    with recorded_warnings() as caught:
        result = vkoga.analyze(_problem(X.shape[1], rho), X, Y, engine=engine, **kwargs)
    return result, [str(w.message) for w in caught]


def _compare(compiled_engine, X, Y, tol: float = 1e-7, **kwargs: Any) -> Any:
    """Assert equal results and warnings, and return the compiled result."""
    (ref, before), (got, after) = (
        _run(X, Y, engine, **kwargs) for engine in ("jax", compiled_engine)
    )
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
@pytest.mark.parametrize("shape", [(), (1,), (3,), (2, 2)])
@pytest.mark.parametrize("rho", [0.0, 0.5])
def test_same_result(compiled_engine, shape, rho):
    X, Y = _data(shape)
    got = _compare(compiled_engine, X, Y, rho=rho, gamma=5.0)
    new = jnp.asarray(np.random.default_rng(1).random((50, 3)))
    ref, _ = _run(X, Y, "jax", rho=rho, gamma=5.0)
    np.testing.assert_allclose(got.predict(new), ref.predict(new), atol=1e-6)


def test_float32_inputs_with_non_unit_bounds_use_the_jax_mapping(compiled_engine):
    """Both engines map float32 uniform inputs with the same reciprocal multiply."""
    bounds = [(2.3, 5.1), (-3.0, -1.5), (0.2, 1.7)]
    problem = jaxgsa.Problem([f"x{i}" for i in range(3)], bounds)
    rng = np.random.default_rng(0)
    X = np.stack([rng.uniform(low, high, 240) for low, high in bounds], axis=1)
    c = np.arange(1, 4)[None, :]
    Y = np.sin(6 * (X[:, :1] - 2.3) / 2.8) * c + (X[:, 1:2] + 3) * X[:, 2:3] + 5
    kwargs = _SMALL | {"key": 0, "verbose": False, "gamma": 5.0, "ridge": 1e-6}
    with recorded_warnings():
        jax_result = vkoga.analyze(
            problem, jnp.asarray(X, dtype="float32"), jnp.asarray(Y), engine="jax", **kwargs
        )
        got = vkoga.analyze(
            problem,
            jnp.asarray(X, dtype="float32"),
            jnp.asarray(Y),
            engine=compiled_engine,
            **kwargs,
        )
    assert jax_result.n_centers == got.n_centers
    np.testing.assert_allclose(
        np.asarray(got.S_TC), np.asarray(jax_result.S_TC), rtol=0, atol=1e-10
    )


@pytest.mark.verbose_output
def test_verbose_names_the_engine_instead_of_batch_size(compiled_engine, capsys):
    X, Y = _data()
    with recorded_warnings():
        vkoga.analyze(
            _problem(), X, Y, engine=compiled_engine, verbose=True, **_SMALL, key=0, gamma=5.0
        )
    out = capsys.readouterr().out
    assert f"engine: {compiled_engine}" in out
    assert "batch_size:" not in out


def test_same_grid_choice(compiled_engine):
    X, Y = _data((2,))
    (ref, _), (got, _) = (_run(X, Y, engine) for engine in ("jax", compiled_engine))
    assert ref.gamma == got.gamma
    np.testing.assert_allclose(got.cv_rmse, ref.cv_rmse, rtol=0.05)
    for name in _INDICES:
        np.testing.assert_allclose(getattr(got, name), getattr(ref, name), atol=1e-4)


def test_a_float32_fit_does_not_warn_of_single_precision(compiled_engine):
    """The compiled kernel fits float32 data in float64, so the warning is for JAX only."""
    X, Y = _data(dtype="float32")
    _, messages = _run(X, Y, compiled_engine, gamma=1.0, ridge=1e-5)
    assert not any("single precision" in message for message in messages)
    _, jax_messages = _run(X, Y, "jax", gamma=1.0, ridge=1e-5)
    assert any("single precision" in message for message in jax_messages)


def test_same_intervals(compiled_engine, monkeypatch):
    def by_jax(kernels, seed, *sizes):
        return (
            (np.asarray(rows), i) for rows, i in _analyze._resamples(jax.random.key(seed), *sizes)
        )

    monkeypatch.setattr(_blood, "resamples", by_jax)
    X, Y = _data((2,))
    _compare(compiled_engine, X, Y, gamma=5.0, ridge=1e-4, n_bootstrap=6)


def test_float32_data_is_fitted_in_float64(compiled_engine):
    X, Y = _data()
    exact, _ = _run(X, Y, compiled_engine, gamma=1.0, ridge=1e-5)
    got, _ = _run(X.astype("float32"), Y.astype("float32"), compiled_engine, gamma=1.0, ridge=1e-5)
    for name in _INDICES:
        assert getattr(got, name).dtype == jnp.float32
        np.testing.assert_allclose(getattr(got, name), getattr(exact, name), atol=1e-4)


@pytest.mark.parametrize("value", [0.0, 0.1])
def test_constant_output(compiled_engine, value):
    X, Y = _data((2,))
    got = _compare(compiled_engine, X, Y.at[:, 0].set(value), gamma=5.0, ridge=1e-5)
    assert jnp.isnan(got.S_TC[0]).all() and jnp.isfinite(got.S_TC[1]).all()


def test_nonfinite_output(compiled_engine):
    X, Y = _data((2,))
    got = _compare(compiled_engine, X, Y.at[3, 0].set(jnp.nan), gamma=5.0, on_invalid="propagate")
    assert jnp.isnan(got.S_TC[0]).all() and jnp.isfinite(got.S_TC[1]).all()


def test_small_memory_budget(compiled_engine):
    X, Y = _data((3,))
    ref, _ = _run(X, Y, compiled_engine, gamma=5.0)
    before = get_memory_budget()
    try:
        jaxgsa.config.set_memory_budget(2 * 2**20, unit="b")
        got, _ = _run(X, Y, compiled_engine, gamma=5.0)
    finally:
        jaxgsa.config.set_memory_budget(before, unit="b")
    np.testing.assert_allclose(got.S_TC, ref.S_TC, atol=1e-10)


@pytest.mark.parametrize("scale", [1.0, 2.0**80])
@pytest.mark.parametrize("x64", [True, False])
def test_predict_after_a_float32_fit_keeps_its_digits(compiled_engine, x64, scale):
    """At a small gamma a float32 sum with the large coefficients loses most digits."""
    X, Y = (np.asarray(a) for a in _data((2,)))
    new = np.random.default_rng(1).random((50, 3)).astype("float32")
    exact, _ = _run(jnp.asarray(X), jnp.asarray(Y), compiled_engine, gamma=0.05, ridge=1e-9)
    want, rmse = np.asarray(exact.predict(new)), np.asarray(exact.rmse)
    with jax.enable_x64(x64):
        x, y = jnp.asarray(X, "float32"), jnp.asarray(Y, "float32") * jnp.float32(scale)
        got, _ = _run(x, y, compiled_engine, gamma=0.05, ridge=1e-9)
        assert got.predict(new).dtype == jnp.float32
        for result in (got, copy.deepcopy(got), pickle.loads(pickle.dumps(got))):
            for batch_size in (None, 20):
                found = np.asarray(result.predict(new, batch_size=batch_size)) / scale
                np.testing.assert_allclose(found, want, atol=1e-2)
        error = np.sqrt(np.mean((np.asarray(got.predict(x) - y) / scale) ** 2, axis=0))
        np.testing.assert_allclose(np.asarray(got.rmse) / scale, error, atol=1e-4)
        assert np.all(error < 3 * rmse + 1e-4)


def test_predict_without_the_float64_coefficients(compiled_engine, monkeypatch):
    """Inside a transform, and without the engine, ``predict`` runs in float32."""
    X, Y = _data((2,), "float32")
    got, _ = _run(X, Y.at[3, 0].set(jnp.nan), compiled_engine, gamma=5.0, on_invalid="propagate")
    want = got.predict(X)
    assert jnp.isnan(want[:, 0]).all() and jnp.isfinite(want[:, 1]).all()
    np.testing.assert_allclose(jax.jit(got.predict)(X), want, atol=1e-3)
    finite, _ = _run(X, Y, compiled_engine, gamma=5.0)
    slope = jax.grad(lambda x: finite.predict(x).sum())(X)
    assert jnp.isfinite(slope).all() and jnp.abs(slope).max() > 1
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{compiled_engine}", None)
    with pytest.warns(jaxgsa.JaxgsaWarning, match="single precision"):
        np.testing.assert_allclose(got.predict(X), want, atol=1e-3)


@pytest.mark.parametrize("option", [{"batch_size": 50}, {"greedy_update": "incremental"}])
def test_an_option_the_kernel_does_not_have_is_refused(engine_name, option):
    X, Y = _data()
    with pytest.raises(ValueError, match=f"engine={engine_name!r}"):
        _run(X, Y, engine_name, **option)


def test_unknown_engine():
    X, Y = _data()
    with pytest.raises(ValueError, match="engine"):
        _run(X, Y, "cuda")


def test_missing_module(engine_name, monkeypatch):
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
    X, Y = _data()
    with pytest.raises(ImportError, match="no compiled engine"):
        _run(X, Y, engine_name)
