"""The ``engine="blood"`` of ``pawn.analyze`` against JAX.

The compiled engine gets the resamples of the JAX engine. The comparison tests need
the compiled engine and are skipped without it.
"""

import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import jax_draws, needs_blood, recorded_warnings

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


def _agree(X, Y, atol: float = 1e-10, **kwargs: Any) -> Any:
    """Compare both engines, their draws and their warnings. Return the Blood result."""
    with jax_draws("pawn"):
        (a, wa), (b, wb) = (_run(X, Y, e, **kwargs) for e in ("jax", "blood"))
    assert a.pawn.dtype == b.pawn.dtype
    np.testing.assert_allclose(a.pawn, b.pawn, atol=atol)
    if "n_bootstrap" in kwargs:
        np.testing.assert_allclose(a.pawn_conf, b.pawn_conf, atol=atol)
        np.testing.assert_allclose(a.ci.replicates["pawn"], b.ci.replicates["pawn"], atol=atol)
    assert wa == wb
    return b


@needs_blood
@pytest.mark.parametrize("shape", [(), (2,), (4, 2)])
@pytest.mark.parametrize("statistic", ["median", "max", "mean"])
@pytest.mark.parametrize("kwargs", [{}, _BOOT, _BOOT | {"ci_method": "gaussian"}])
def test_the_engines_agree(shape, statistic, kwargs):
    X, Y = _data(shape)
    _agree(X, Y, statistic=statistic, **kwargs)


@needs_blood
def test_whole_number_inputs_on_class_edges_agree_for_every_width():
    """Both engines put a whole number on a class edge in the upper class."""
    from types import SimpleNamespace

    from jaxgsa._core.engines import load_engine
    from jaxgsa.pawn import _analyze, _blood

    blood = load_engine("blood", "test")
    with jax.enable_x64(True):
        for width in range(1, 200):
            problem = jaxgsa.Problem.from_dict({"x": (0.0, float(width))})
            X = np.arange(width + 1, dtype=np.float64)[:, None]
            want = np.minimum(np.arange(width + 1) * 10 // width, 9)[:, None]
            got, _ = _blood.bin_indices(SimpleNamespace(problem=problem, X=X, blood=blood), 10)
            np.testing.assert_array_equal(got, want, err_msg=f"width {width}")
            jax_bins = np.asarray(_analyze._bin_indices(problem, jnp.asarray(X), 10)[0])
            np.testing.assert_array_equal(jax_bins, want, err_msg=f"width {width}")


@needs_blood
def test_tied_outputs_and_a_constant_output_agree():
    X, Y = _data((3,))
    Y = Y.at[:, 0].set(jnp.round(Y[:, 0])).at[:, 1].set(0.1)
    assert not np.asarray(_agree(X, Y, **_BOOT).pawn[1]).any()


@needs_blood
def test_sparse_classes_agree():
    # 40 rows in 20 classes: some classes hold fewer than two rows, more so in a resample.
    X, Y = _data((2,), n=40)
    _agree(X, Y, n_classes=20, **_BOOT)


@needs_blood
def test_a_categorical_input_agrees():
    X, Y = _data()
    X = X.at[:, 1].set(jnp.floor(3 * X[:, 1]))
    problem = jaxgsa.Problem.from_dict(
        {"a": (0.0, 1.0), "b": CategoricalSpec((0.3, 0.3, 0.4)), "c": (0.0, 1.0)}
    )
    _agree(X, Y, problem=problem, **_BOOT)


@needs_blood
def test_a_non_finite_output_agrees():
    X, Y = _data((2,))
    result = _agree(X, Y.at[5:20, 0].set(jnp.nan), on_invalid="propagate", **_BOOT)
    assert np.isnan(result.pawn[0]).all()
    assert np.isfinite(result.pawn[1]).all()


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
    np.testing.assert_allclose(whole.pawn_conf, split.pawn_conf, atol=1e-12)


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
