"""The ``engine="blood"`` of ``efast.analyze`` against JAX.

The comparison tests need the compiled engine and are skipped without it.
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
from jaxgsa import efast

try:
    _MISSING = not hasattr(importlib.import_module("jaxgsa._engines.blood"), "efast")
except (ImportError, OSError):
    _MISSING = True
needs_blood = pytest.mark.skipif(_MISSING, reason="the compiled engine is not installed")

_PROBLEM = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 200, M: int = 4):
    design = efast.sample(_PROBLEM, n, M=M, seed=0, verbose=False)
    X = np.asarray(design.samples)
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(6 * X[:, :1]) * c + X[:, 1:2] ** 2 + X[:, :1] * X[:, 2:] + 5
    return design, jnp.asarray(Y.reshape(len(X), *shape), dtype)


def _run(design, Y, engine: Any, **kwargs: Any) -> tuple[Any, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Not from the engines: two test processes share one compile cache.
        warnings.filterwarnings("ignore", message="Error (read|writ)ing persistent")
        result = efast.analyze(design, Y, engine=engine, verbose=False, **kwargs)
    return result, [str(w.message) for w in caught]


def _agree(design, Y, atol: float = 1e-10, **kwargs: Any) -> tuple[Any, list[str]]:
    """Compare both engines and their warnings. Return the Blood result and its warnings."""
    (a, wa), (b, wb) = (_run(design, Y, e, **kwargs) for e in ("jax", "blood"))
    for x, y in ((a.S1, b.S1), (a.ST, b.ST)):
        assert isinstance(y, jax.Array) and x.dtype == y.dtype
        np.testing.assert_allclose(x, y, atol=atol)
    assert wa == wb
    assert a.invalid == b.invalid
    return b, wb


@needs_blood
@pytest.mark.parametrize("shape", [(), (2,), (4, 2), (100,)])
@pytest.mark.parametrize(("n", "M"), [(129, 4), (200, 4), (257, 4), (1024, 4), (400, 6)])
def test_the_engines_agree(shape, n, M):
    _agree(*_data(shape, n=n, M=M))


@needs_blood
def test_integer_outputs_agree():
    design, Y = _data((2,))
    _agree(design, jnp.round(10 * Y).astype("int32"))


@needs_blood
def test_single_precision_keeps_its_dtype():
    _agree(*_data((2,), "float32"), atol=1e-5)


@needs_blood
@pytest.mark.parametrize("on_invalid", ["raise", "skip"])
def test_constant_outputs_and_curves_agree(on_invalid):
    design, Y = _data((3,))
    # A constant output, and an output that is constant along one curve.
    Y = Y.at[:, 0].set(0.1).at[:200, 1].set(0.1)
    b, messages = _agree(design, Y, on_invalid=on_invalid)
    assert np.isnan(b.S1[0]).all() and np.isnan(b.S1[1, 0]) and np.isfinite(b.S1[1:, 1:]).all()
    assert len(messages) == (0 if on_invalid == "skip" else 2)


@needs_blood
@pytest.mark.parametrize("on_invalid", ["propagate", "skip"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_outputs_agree(on_invalid, bad):
    design, Y = _data((2,))
    b, _ = _agree(design, Y.at[5, 0].set(bad), on_invalid=on_invalid)
    assert np.isnan(b.ST[0, 0]) and np.isfinite(b.ST[0, 1:]).all()


@needs_blood
@pytest.mark.parametrize("on_invalid", ["raise", "drop"])
def test_a_non_finite_output_is_refused_by_both(on_invalid):
    design, Y = _data((2,))
    messages = []
    for engine in ("jax", "blood"):
        with pytest.raises(ValueError) as error:
            _run(design, Y.at[5, 0].set(jnp.nan), engine, on_invalid=on_invalid)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


@needs_blood
@pytest.mark.parametrize(
    ("dtype", "scale"),
    [
        *(("float64", s) for s in (1e-170, 1e-150, 1e200)),
        *(("float32", s) for s in (1e-25, 1e-15, 1e25)),
    ],
)
def test_extreme_scales_agree(dtype, scale):
    design, Y = _data((2,))
    _agree(design, jnp.asarray(Y * scale, dtype), atol=1e-10 if dtype == "float64" else 1e-5)


@needs_blood
def test_irregular_outputs_agree():
    design, Y = _data((5,))
    ragged = {"a": (np.arange(3.0), Y[:, :3]), "b": (np.arange(2.0), Y[:, 3:])}
    (a, _), (b, _) = (_run(design, ragged, e) for e in ("jax", "blood"))
    for name in ragged:
        np.testing.assert_allclose(b.channels[name].ST, a.channels[name].ST, atol=1e-10)


@needs_blood
def test_a_call_compiles_nothing():
    events: list[str] = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda event, *_, **__: events.append(event)
    )
    design, Y = _data((2,))
    Y = Y.at[:200, 0].set(0.1)
    counts = {}
    for engine in ("blood", "jax"):
        jax.clear_caches()
        events.clear()
        _run(design, Y, engine)
        counts[engine] = sum("/compile/" in event for event in events)
    assert counts["blood"] == 0 < counts["jax"]


@needs_blood
def test_the_summary_names_the_engine(capsys):
    design, Y = _data()
    efast.analyze(design, Y, engine="blood")
    assert "engine: blood" in capsys.readouterr().out


@pytest.mark.parametrize(
    "kwargs", [{"engine": "rust"}, {"engine": "blood", "slice_chunk_size": 2}]
)
def test_a_wrong_setting_is_refused(kwargs):
    with pytest.raises(ValueError, match="engine"):
        _run(*_data(), **kwargs)


def test_a_missing_module_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "jaxgsa._engines.blood", None)
    with pytest.raises(ImportError, match="no compiled engine"):
        _run(*_data(), "blood")
