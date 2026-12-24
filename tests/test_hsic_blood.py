"""The ``engine="blood"`` of ``hsic.analyze`` against JAX.

Both engines get the same permutations. The comparison tests need the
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
from jaxgsa import hsic

try:
    _MISSING = not hasattr(importlib.import_module("jaxgsa_blood"), "hsic")
except (ImportError, OSError):
    _MISSING = True
needs_blood = pytest.mark.skipif(_MISSING, reason="jaxgsa-blood is not installed")


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 200, d: int = 3):
    rng = np.random.default_rng(0)
    X = rng.random((n, d))
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(3 * X[:, :1]) * c + X[:, 1:2] * X[:, -1:] + 0.1 * rng.normal(size=(n, 1)) + 5
    return jnp.asarray(X, dtype), jnp.asarray(Y.reshape(n, *shape), dtype)


def _problem(d: int = 3):
    return jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(d)})


def _compare(X, Y, tol: float = 1e-10, **kwargs: Any) -> tuple[Any, list[str]]:
    """Assert equal results and warnings; return the result and the warnings."""
    kwargs = {"n_perms": 30, "key": 0, "verbose": False} | kwargs
    results, messages = [], []
    for engine in ("jax", "blood"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Not from the engines: two test processes share one compile cache.
            warnings.filterwarnings("ignore", message="Error (read|writ)ing persistent")
            results.append(hsic.analyze(_problem(X.shape[1]), X, Y, engine=engine, **kwargs))
        messages.append([str(w.message) for w in caught])
    ref, got = results
    assert messages[0] == messages[1]
    for name in ("R2", "T", "p_values", "hsic_raw"):
        a, b = getattr(ref, name), getattr(got, name)
        assert (a.shape, a.dtype) == (b.shape, b.dtype), name
        np.testing.assert_allclose(b, a, atol=tol, rtol=0, err_msg=name)
    return got, messages[0]


@needs_blood
@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2)])
def test_same_result(shape):
    with jax.enable_x64(True):
        _compare(*_data(shape))


@needs_blood
def test_mixed_dtypes_give_the_wider_one():
    with jax.enable_x64(True):
        X, Y = _data((2,))
        got, _ = _compare(X, Y.astype("float32"), tol=1e-6)
        assert got.R2.dtype == jnp.float64


@needs_blood
@pytest.mark.parametrize("bandwidth", [0.05, 3.0])
def test_same_result_at_other_bandwidths(bandwidth):
    with jax.enable_x64(True):
        _compare(*_data((2,)), bandwidth=bandwidth)


@needs_blood
@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_the_units_of_the_output_do_not_matter(scale):
    with jax.enable_x64(True):
        X, Y = _data()
        _compare(X, Y * scale)


@needs_blood
@pytest.mark.parametrize("impl", ["rbg", "unsafe_rbg"])
@pytest.mark.parametrize("n", [100, 600])
def test_the_draws_are_the_same_for_every_generator(impl, n):
    """A batch of keys of these generators does not give the draws of each key alone."""
    with jax.enable_x64(True):
        X, _ = _data(n=n)
        Y = jnp.asarray(np.random.default_rng(1).normal(size=(n, 2)))
        got, _ = _compare(X, Y, key=jax.random.key(1, impl=impl))
        # With p-values of 0 the draws would not matter.
        assert got.p_values.max() > 0.1


@needs_blood
def test_float32():
    with jax.enable_x64(False):
        got, _ = _compare(*_data((2,), "float32"), tol=1e-4)
        assert got.R2.dtype == jnp.float32


@needs_blood
def test_constant_input_and_output():
    with jax.enable_x64(True):
        X, Y = _data((2,))
        got, messages = _compare(X.at[:, 1].set(0.5), Y.at[:, 0].set(0.1))
        assert np.isnan(got.T[0]).all() and got.R2[1, 1] == 0
        assert any("constant" in m for m in messages)


@needs_blood
@pytest.mark.parametrize("policy", ["drop", "propagate", "skip"])
def test_same_handling_of_invalid_outputs(policy):
    with jax.enable_x64(True):
        X, Y = _data((3,))
        _compare(X, Y.at[5, 1].set(jnp.nan), on_invalid=policy)


@needs_blood
def test_splitting_the_outputs_changes_nothing():
    """A small memory budget sends the outputs to the kernel in several calls."""
    old = jaxgsa.config.get_memory_budget()
    with jax.enable_x64(True):
        X, Y = _data((5,))
        want = hsic.analyze(_problem(), X, Y, n_perms=30, key=0, verbose=False, engine="blood")
        jaxgsa.config.set_memory_budget(8 * 4 * 200 * 30 * 2, unit="b")
        try:
            got = hsic.analyze(_problem(), X, Y, n_perms=30, key=0, verbose=False, engine="blood")
        finally:
            jaxgsa.config.set_memory_budget(old)
        for name in ("R2", "T", "p_values"):
            np.testing.assert_allclose(getattr(got, name), getattr(want, name), atol=1e-12)


def test_the_engine_argument_is_checked(monkeypatch):
    X, Y = _data(dtype="float32")
    with pytest.raises(ValueError, match="engine"):
        hsic.analyze(_problem(), X, Y, engine="rust", key=0)  # ty: ignore[invalid-argument-type]
    monkeypatch.setitem(sys.modules, "jaxgsa_blood", None)
    with pytest.raises(ImportError, match=r"jaxgsa\.hsic.*jaxgsa-blood"):
        hsic.analyze(_problem(), X, Y, engine="blood", key=0, verbose=False)


@needs_blood
def test_nonfinite_input_leaves_the_other_inputs():
    X, Y = _data((2,))
    got, _ = _compare(X.at[3, 2].set(jnp.nan), Y, tol=1e-6, on_invalid="propagate")
    assert jnp.isfinite(got.R2[:, :2]).all() and jnp.isnan(got.R2[:, 2]).all()
