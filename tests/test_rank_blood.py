"""The compiled engines of ``rank.analyze`` against JAX.

A compiled engine gets the subsamples of the JAX engine. The comparison tests need
the compiled engine and are skipped without it.
"""

import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import jax_draws, recorded_warnings

import jaxgsa
from jaxgsa import rank
from jaxgsa._core.batching import get_memory_budget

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
    with recorded_warnings() as caught:
        result = rank.analyze(problem, X, Y, engine=engine, verbose=False, **kwargs)
    return result, [str(w.message) for w in caught]


def _agree(compiled_engine, X, Y, atol: float = 1e-10, **kwargs: Any) -> Any:
    """Compare both engines, their draws and their warnings. Return the compiled result."""
    with jax_draws("rank"):
        (a, wa), (b, wb) = (_run(X, Y, e, **kwargs) for e in ("jax", compiled_engine))
    assert a.S1.dtype == b.S1.dtype
    np.testing.assert_allclose(a.S1, b.S1, atol=atol)
    if kwargs:
        np.testing.assert_allclose(a.S1_conf, b.S1_conf, atol=atol)
        np.testing.assert_allclose(a.ci.replicates["S1"], b.ci.replicates["S1"], atol=atol)
    assert wa == wb
    return b


@pytest.mark.parametrize("shape", [(), (2,), (4, 2)])
@pytest.mark.parametrize("kwargs", [{}, _BOOT, _BOOT | {"ci_method": "gaussian"}])
def test_the_engines_agree(compiled_engine, shape, kwargs):
    _agree(compiled_engine, *_data(shape), **kwargs)


def test_integer_outputs_agree(compiled_engine):
    X, Y = _data((2,))
    _agree(compiled_engine, X, jnp.round(10 * Y).astype("int32"), atol=1e-6, **_BOOT)


def test_tied_inputs_agree(compiled_engine):
    X, Y = _data((2,))
    X = X.at[:, 0].set(jnp.round(X[:, 0], 1)).at[:, 1].set(jnp.round(X[:, 1]))
    _agree(compiled_engine, X, Y, **_BOOT)


def test_a_constant_output_and_a_rare_event_agree(compiled_engine):
    X, Y = _data((3,), n=40)
    # In the rare-event output some subsamples miss both ones and are constant.
    Y = Y.at[:, 0].set(0.1).at[:, 1].set(jnp.zeros(40).at[jnp.asarray([3, 17])].set(1.0))
    b = _agree(compiled_engine, X, Y, **_BOOT)
    assert np.isnan(b.S1[0]).all() and np.isfinite(b.S1[1:]).all()
    assert np.isnan(b.ci.replicates["S1"][:, 1]).any()


@pytest.mark.parametrize("where", ["X", "Y"])
def test_non_finite_values_agree(compiled_engine, where):
    X, Y = _data((2,))
    if where == "X":
        X = X.at[jnp.asarray([5, 9]), 1].set(jnp.nan)
    else:
        Y = Y.at[5, 0].set(jnp.nan)
    b = _agree(compiled_engine, X, Y, on_invalid="propagate", **_BOOT)
    assert np.isfinite(b.S1[1]).all()


def test_single_precision_keeps_its_dtype(compiled_engine):
    _agree(compiled_engine, *_data((2,), "float32"), atol=1e-5, **_BOOT)


def test_the_memory_budget_does_not_change_the_result(compiled_engine):
    X, Y = _data((2,))
    whole, _ = _run(X, Y, compiled_engine, **_BOOT)
    before = get_memory_budget()
    try:
        jaxgsa.config.set_memory_budget(20000, unit="b")
        split, _ = _run(X, Y, compiled_engine, **_BOOT)
    finally:
        jaxgsa.config.set_memory_budget(before, unit="b")
    np.testing.assert_allclose(whole.S1_conf, split.S1_conf, atol=1e-12)


def test_an_unknown_engine_is_refused():
    X, Y = _data()
    with pytest.raises(ValueError, match="engine must be one of"):
        _run(X, Y, "cuda")


def test_a_wrong_setting_is_refused(engine_name):
    X, Y = _data()
    with pytest.raises(ValueError, match=f"engine={engine_name!r}"):
        _run(X, Y, engine_name, slice_chunk_size=2)


def test_a_missing_module_is_reported(engine_name, monkeypatch):
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
    X, Y = _data()
    with pytest.raises(ImportError, match="no compiled engine"):
        _run(X, Y, engine_name)


def test_a_variance_below_single_precision_agrees(compiled_engine):
    """Both engines report NaN, as the shared warning says."""
    X, Y = _data(dtype="float32")
    result = _agree(
        compiled_engine,
        X,
        Y / jnp.abs(Y).max() * jnp.float32(1e-19),
        n_bootstrap=10,
        key=3,
        keep_replicates=True,
    )
    assert np.isnan(result.S1).all()
