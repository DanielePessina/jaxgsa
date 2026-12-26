"""The compiled engines of ``hsic.analyze`` against JAX.

A compiled engine gets the permutations of the JAX engine. The comparison tests
need the compiled engine and are skipped without it.
"""

import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import jax_draws, recorded_warnings

import jaxgsa
from jaxgsa import hsic


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 200, d: int = 3):
    rng = np.random.default_rng(0)
    X = rng.random((n, d))
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(3 * X[:, :1]) * c + X[:, 1:2] * X[:, -1:] + 0.1 * rng.normal(size=(n, 1)) + 5
    return jnp.asarray(X, dtype), jnp.asarray(Y.reshape(n, *shape), dtype)


def _problem(d: int = 3):
    return jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(d)})


def _compare(compiled_engine, X, Y, tol: float = 1e-10, **kwargs: Any) -> tuple[Any, list[str]]:
    """Assert equal results and warnings; return the result and the warnings."""
    kwargs = {"n_perms": 30, "key": 0, "verbose": False} | kwargs
    results, messages = [], []
    for engine in ("jax", compiled_engine):
        with jax_draws("hsic"), recorded_warnings() as caught:
            results.append(hsic.analyze(_problem(X.shape[1]), X, Y, engine=engine, **kwargs))
        messages.append([str(w.message) for w in caught])
    ref, got = results
    assert messages[0] == messages[1]
    for name in ("R2", "T", "p_values", "hsic_raw"):
        a, b = getattr(ref, name), getattr(got, name)
        assert (a.shape, a.dtype) == (b.shape, b.dtype), name
        np.testing.assert_allclose(b, a, atol=tol, rtol=0, err_msg=name)
    return got, messages[0]


@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2)])
def test_same_result(compiled_engine, shape):
    with jax.enable_x64(True):
        _compare(compiled_engine, *_data(shape))


def test_mixed_dtypes_give_the_wider_one(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        got, _ = _compare(compiled_engine, X, Y.astype("float32"), tol=1e-6)
        assert got.R2.dtype == jnp.float64


@pytest.mark.parametrize("bandwidth", [0.05, 3.0])
def test_same_result_at_other_bandwidths(compiled_engine, bandwidth):
    with jax.enable_x64(True):
        _compare(compiled_engine, *_data((2,)), bandwidth=bandwidth)


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_the_units_of_the_output_do_not_matter(compiled_engine, scale):
    with jax.enable_x64(True):
        X, Y = _data()
        _compare(compiled_engine, X, Y * scale)


@pytest.mark.parametrize("n", [100, 600])
def test_p_values_of_unrelated_outputs_agree(compiled_engine, n):
    """With p-values of 0 the permutations would not matter."""
    with jax.enable_x64(True):
        X, _ = _data(n=n)
        Y = jnp.asarray(np.random.default_rng(1).normal(size=(n, 2)))
        got, _ = _compare(compiled_engine, X, Y, key=1)
        assert got.p_values.max() > 0.1


def test_float32(compiled_engine):
    with jax.enable_x64(False):
        got, _ = _compare(compiled_engine, *_data((2,), "float32"), tol=1e-4)
        assert got.R2.dtype == jnp.float32


def test_constant_input_and_output(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        got, messages = _compare(compiled_engine, X.at[:, 1].set(0.5), Y.at[:, 0].set(0.1))
        assert np.isnan(got.T[0]).all() and got.R2[1, 1] == 0
        assert any("constant" in m for m in messages)


@pytest.mark.parametrize("policy", ["drop", "propagate", "skip"])
def test_same_handling_of_invalid_outputs(compiled_engine, policy):
    with jax.enable_x64(True):
        X, Y = _data((3,))
        _compare(compiled_engine, X, Y.at[5, 1].set(jnp.nan), on_invalid=policy)


def test_splitting_the_outputs_changes_nothing(compiled_engine):
    """A small memory budget sends the outputs to the kernel in several calls."""
    old = jaxgsa.config.get_memory_budget()
    with jax.enable_x64(True):
        X, Y = _data((5,))
        want = hsic.analyze(
            _problem(), X, Y, n_perms=30, key=0, verbose=False, engine=compiled_engine
        )
        jaxgsa.config.set_memory_budget(8 * 4 * 200 * 30 * 2, unit="b")
        try:
            got = hsic.analyze(
                _problem(), X, Y, n_perms=30, key=0, verbose=False, engine=compiled_engine
            )
        finally:
            jaxgsa.config.set_memory_budget(old)
        for name in ("R2", "T", "p_values"):
            np.testing.assert_allclose(getattr(got, name), getattr(want, name), atol=1e-12)


def test_the_engine_argument_is_checked(engine_name, monkeypatch):
    X, Y = _data(dtype="float32")
    with pytest.raises(ValueError, match="engine"):
        hsic.analyze(_problem(), X, Y, engine="cuda", key=0)  # ty: ignore[invalid-argument-type]
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
    with pytest.raises(ImportError, match=r"jaxgsa\.hsic.*no compiled engine"):
        hsic.analyze(_problem(), X, Y, engine=engine_name, key=0, verbose=False)


def test_nonfinite_input_leaves_the_other_inputs(compiled_engine):
    X, Y = _data((2,))
    got, _ = _compare(
        compiled_engine, X.at[3, 2].set(jnp.nan), Y, tol=1e-6, on_invalid="propagate"
    )
    assert jnp.isfinite(got.R2[:, :2]).all() and jnp.isnan(got.R2[:, 2]).all()
