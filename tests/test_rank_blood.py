"""The ``engine="blood"`` of ``rank.analyze`` against JAX.

The compiled engine gets the subsamples of the JAX engine. The comparison tests need
the compiled engine and are skipped without it.
"""

import importlib
import sys
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _jax_draws import jax_draws

import jaxgsa
from jaxgsa import rank
from jaxgsa._core.batching import get_memory_budget

try:
    _MISSING = not hasattr(importlib.import_module("jaxgsa._engines.blood"), "rank")
except (ImportError, OSError):
    _MISSING = True
needs_blood = pytest.mark.skipif(_MISSING, reason="the compiled engine is not installed")

_BOOT: dict[str, Any] = {"n_bootstrap": 40, "key": 3, "keep_replicates": True}


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 300):
    rng = np.random.default_rng(0)
    X = rng.random((n, 3))
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(6 * X[:, :1]) * c + X[:, 1:2] + 0.2 * rng.normal(size=(n, c.size)) + 5
    return jnp.asarray(X, dtype), jnp.asarray(Y.reshape(n, *shape), dtype)


def _run(X, Y, engine: Any, **kwargs: Any) -> tuple[Any, list[str]]:
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Not from the engines: two test processes share one compile cache.
        warnings.filterwarnings("ignore", message="Error (read|writ)ing persistent")
        result = rank.analyze(problem, X, Y, engine=engine, verbose=False, **kwargs)
    return result, [str(w.message) for w in caught]


def _agree(X, Y, atol: float = 1e-10, **kwargs: Any) -> Any:
    """Compare both engines, their draws and their warnings. Return the Blood result."""
    with jax_draws("rank"):
        (a, wa), (b, wb) = (_run(X, Y, e, **kwargs) for e in ("jax", "blood"))
    assert a.S1.dtype == b.S1.dtype
    np.testing.assert_allclose(a.S1, b.S1, atol=atol)
    if kwargs:
        np.testing.assert_allclose(a.S1_conf, b.S1_conf, atol=atol)
        np.testing.assert_allclose(a.ci.replicates["S1"], b.ci.replicates["S1"], atol=atol)
    assert wa == wb
    return b


@needs_blood
@pytest.mark.parametrize("shape", [(), (2,), (4, 2)])
@pytest.mark.parametrize("kwargs", [{}, _BOOT, _BOOT | {"ci_method": "gaussian"}])
def test_the_engines_agree(shape, kwargs):
    _agree(*_data(shape), **kwargs)


@needs_blood
def test_integer_outputs_agree():
    X, Y = _data((2,))
    _agree(X, jnp.round(10 * Y).astype("int32"), atol=1e-6, **_BOOT)


@needs_blood
def test_tied_inputs_agree():
    X, Y = _data((2,))
    X = X.at[:, 0].set(jnp.round(X[:, 0], 1)).at[:, 1].set(jnp.round(X[:, 1]))
    _agree(X, Y, **_BOOT)


@needs_blood
def test_a_constant_output_and_a_rare_event_agree():
    X, Y = _data((3,), n=40)
    # In the rare-event output some subsamples miss both ones and are constant.
    Y = Y.at[:, 0].set(0.1).at[:, 1].set(jnp.zeros(40).at[jnp.asarray([3, 17])].set(1.0))
    b = _agree(X, Y, **_BOOT)
    assert np.isnan(b.S1[0]).all() and np.isfinite(b.S1[1:]).all()
    assert np.isnan(b.ci.replicates["S1"][:, 1]).any()


@needs_blood
@pytest.mark.parametrize("where", ["X", "Y"])
def test_non_finite_values_agree(where):
    X, Y = _data((2,))
    if where == "X":
        X = X.at[jnp.asarray([5, 9]), 1].set(jnp.nan)
    else:
        Y = Y.at[5, 0].set(jnp.nan)
    b = _agree(X, Y, on_invalid="propagate", **_BOOT)
    assert np.isfinite(b.S1[1]).all()


@needs_blood
def test_single_precision_keeps_its_dtype():
    _agree(*_data((2,), "float32"), atol=1e-5, **_BOOT)


@needs_blood
def test_the_memory_budget_does_not_change_the_result():
    X, Y = _data((2,))
    whole, _ = _run(X, Y, "blood", **_BOOT)
    before = get_memory_budget()
    try:
        jaxgsa.config.set_memory_budget(20000, unit="b")
        split, _ = _run(X, Y, "blood", **_BOOT)
    finally:
        jaxgsa.config.set_memory_budget(before, unit="b")
    np.testing.assert_allclose(whole.S1_conf, split.S1_conf, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs", [{"engine": "rust"}, {"engine": "blood", "slice_chunk_size": 2}]
)
def test_a_wrong_setting_is_refused(kwargs):
    X, Y = _data()
    with pytest.raises(ValueError, match="engine"):
        _run(X, Y, **kwargs)


def test_a_missing_module_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "jaxgsa._engines.blood", None)
    X, Y = _data()
    with pytest.raises(ImportError, match="no compiled engine"):
        _run(X, Y, "blood")


@needs_blood
def test_a_variance_below_single_precision_agrees():
    """Both engines report NaN, as the shared warning says."""
    X, Y = _data(dtype="float32")
    result = _agree(
        X, Y / jnp.abs(Y).max() * jnp.float32(1e-19), n_bootstrap=10, key=3, keep_replicates=True
    )
    assert np.isnan(result.S1).all()
