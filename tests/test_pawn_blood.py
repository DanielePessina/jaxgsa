"""The compiled engines of ``pawn.analyze`` against JAX.

A compiled engine gets the resamples of the JAX engine. The comparison tests need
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
from jaxgsa import pawn
from jaxgsa._core.batching import get_memory_budget
from jaxgsa.problem import CategoricalSpec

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


def _run(X, Y, engine: Any, problem=None, **kwargs: Any) -> tuple[Any, list[str]]:
    problem = problem or jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    with recorded_warnings() as caught:
        result = pawn.analyze(problem, X, Y, engine=engine, verbose=False, **kwargs)
    return result, [str(w.message) for w in caught]


def _agree(compiled_engine, X, Y, atol: float = 1e-10, **kwargs: Any) -> Any:
    """Compare both engines, their draws and their warnings. Return the compiled result."""
    with jax_draws("pawn"):
        (a, wa), (b, wb) = (_run(X, Y, e, **kwargs) for e in ("jax", compiled_engine))
    assert a.pawn.dtype == b.pawn.dtype
    np.testing.assert_allclose(a.pawn, b.pawn, atol=atol)
    if "n_bootstrap" in kwargs:
        np.testing.assert_allclose(a.pawn_conf, b.pawn_conf, atol=atol)
        np.testing.assert_allclose(a.ci.replicates["pawn"], b.ci.replicates["pawn"], atol=atol)
    assert wa == wb
    return b


@pytest.mark.parametrize("shape", [(), (2,), (4, 2)])
@pytest.mark.parametrize("statistic", ["median", "max", "mean"])
@pytest.mark.parametrize("kwargs", [{}, _BOOT, _BOOT | {"ci_method": "gaussian"}])
def test_the_engines_agree(compiled_engine, shape, statistic, kwargs):
    X, Y = _data(shape)
    _agree(compiled_engine, X, Y, statistic=statistic, **kwargs)


def test_whole_number_inputs_on_class_edges_agree_for_every_width(compiled_engine):
    """Both engines put a whole number on a class edge in the upper class."""
    from types import SimpleNamespace

    from jaxgsa._core.engines import load_engine
    from jaxgsa.pawn import _analyze, _blood

    kernels = load_engine(compiled_engine, "test")
    with jax.enable_x64(True):
        for width in range(1, 200):
            problem = jaxgsa.Problem.from_dict({"x": (0.0, float(width))})
            X = np.arange(width + 1, dtype=np.float64)[:, None]
            want = np.minimum(np.arange(width + 1) * 10 // width, 9)[:, None]
            got, _ = _blood.bin_indices(SimpleNamespace(problem=problem, X=X, blood=kernels), 10)
            np.testing.assert_array_equal(got, want, err_msg=f"width {width}")
            jax_bins = np.asarray(_analyze._bin_indices(problem, jnp.asarray(X), 10)[0])
            np.testing.assert_array_equal(jax_bins, want, err_msg=f"width {width}")


def test_tied_outputs_and_a_constant_output_agree(compiled_engine):
    X, Y = _data((3,))
    Y = Y.at[:, 0].set(jnp.round(Y[:, 0])).at[:, 1].set(0.1)
    assert not np.asarray(_agree(compiled_engine, X, Y, **_BOOT).pawn[1]).any()


def test_sparse_classes_agree(compiled_engine):
    # 40 rows in 20 classes: some classes hold fewer than two rows, more so in a resample.
    X, Y = _data((2,), n=40)
    _agree(compiled_engine, X, Y, n_classes=20, **_BOOT)


def test_a_categorical_input_agrees(compiled_engine):
    X, Y = _data()
    X = X.at[:, 1].set(jnp.floor(3 * X[:, 1]))
    problem = jaxgsa.Problem.from_dict(
        {"a": (0.0, 1.0), "b": CategoricalSpec((0.3, 0.3, 0.4)), "c": (0.0, 1.0)}
    )
    _agree(compiled_engine, X, Y, problem=problem, **_BOOT)


def test_a_non_finite_output_agrees(compiled_engine):
    X, Y = _data((2,))
    result = _agree(
        compiled_engine, X, Y.at[5:20, 0].set(jnp.nan), on_invalid="propagate", **_BOOT
    )
    assert np.isnan(result.pawn[0]).all()
    assert np.isfinite(result.pawn[1]).all()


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
    np.testing.assert_allclose(whole.pawn_conf, split.pawn_conf, atol=1e-12)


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
