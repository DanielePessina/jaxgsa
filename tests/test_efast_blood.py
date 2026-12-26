"""The compiled engines of ``efast.analyze`` against JAX.

The comparison tests run once for each compiled engine, and skip a
missing one.
"""

import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import recorded_warnings

import jaxgsa
from jaxgsa import efast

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
    with recorded_warnings() as caught:
        result = efast.analyze(design, Y, engine=engine, verbose=False, **kwargs)
    return result, [str(w.message) for w in caught]


def _agree(
    compiled_engine, design, Y, atol: float = 1e-10, **kwargs: Any
) -> tuple[Any, list[str]]:
    """Compare both engines and their warnings. Return the compiled result and its warnings."""
    (a, wa), (b, wb) = (_run(design, Y, e, **kwargs) for e in ("jax", compiled_engine))
    for x, y in ((a.S1, b.S1), (a.ST, b.ST)):
        assert isinstance(y, jax.Array) and x.dtype == y.dtype
        np.testing.assert_allclose(x, y, atol=atol)
    assert wa == wb
    assert a.invalid == b.invalid
    return b, wb


@pytest.mark.parametrize("shape", [(), (2,), (4, 2), (100,)])
@pytest.mark.parametrize(("n", "M"), [(129, 4), (200, 4), (257, 4), (1024, 4), (400, 6)])
def test_the_engines_agree(compiled_engine, shape, n, M):
    _agree(compiled_engine, *_data(shape, n=n, M=M))


def test_integer_outputs_agree(compiled_engine):
    design, Y = _data((2,))
    # The JAX engine calculates in float32 for integers.
    _agree(compiled_engine, design, jnp.round(10 * Y).astype("int32"), atol=1e-5)


def test_single_precision_keeps_its_dtype(compiled_engine):
    _agree(compiled_engine, *_data((2,), "float32"), atol=1e-5)


@pytest.mark.parametrize("on_invalid", ["raise", "skip"])
def test_constant_outputs_and_curves_agree(compiled_engine, on_invalid):
    design, Y = _data((3,))
    # A constant output, and an output that is constant along one curve.
    Y = Y.at[:, 0].set(0.1).at[:200, 1].set(0.1)
    b, messages = _agree(compiled_engine, design, Y, on_invalid=on_invalid)
    assert np.isnan(b.S1[0]).all() and np.isnan(b.S1[1, 0]) and np.isfinite(b.S1[1:, 1:]).all()
    assert len(messages) == (0 if on_invalid == "skip" else 2)


@pytest.mark.parametrize("on_invalid", ["propagate", "skip"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_outputs_agree(compiled_engine, on_invalid, bad):
    design, Y = _data((2,))
    b, _ = _agree(compiled_engine, design, Y.at[5, 0].set(bad), on_invalid=on_invalid)
    assert np.isnan(b.ST[0, 0]) and np.isfinite(b.ST[0, 1:]).all()


@pytest.mark.parametrize("on_invalid", ["raise", "drop"])
def test_a_non_finite_output_is_refused_by_both(compiled_engine, on_invalid):
    design, Y = _data((2,))
    messages = []
    for engine in ("jax", compiled_engine):
        with pytest.raises(ValueError) as error:
            _run(design, Y.at[5, 0].set(jnp.nan), engine, on_invalid=on_invalid)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize(
    ("dtype", "scale"),
    [
        *(("float64", s) for s in (1e-170, 1e-150, 1e200)),
        *(("float32", s) for s in (1e-25, 1e-15, 1e25)),
    ],
)
def test_extreme_scales_agree(compiled_engine, dtype, scale):
    design, Y = _data((2,))
    _agree(
        compiled_engine,
        design,
        jnp.asarray(Y * scale, dtype),
        atol=1e-10 if dtype == "float64" else 1e-5,
    )


def test_irregular_outputs_agree(compiled_engine):
    design, Y = _data((5,))
    ragged = {"a": (np.arange(3.0), Y[:, :3]), "b": (np.arange(2.0), Y[:, 3:])}
    (a, _), (b, _) = (_run(design, ragged, e) for e in ("jax", compiled_engine))
    for name in ragged:
        np.testing.assert_allclose(b.channels[name].ST, a.channels[name].ST, atol=1e-10)


@pytest.mark.verbose_output
def test_the_summary_names_the_engine(compiled_engine, capsys):
    design, Y = _data()
    efast.analyze(design, Y, engine=compiled_engine)
    assert f"engine: {compiled_engine}" in capsys.readouterr().out


def test_an_unknown_engine_is_refused():
    with pytest.raises(ValueError, match="engine must be one of"):
        _run(*_data(), "cuda")


def test_a_wrong_setting_is_refused(engine_name):
    with pytest.raises(ValueError, match=f"engine={engine_name!r}"):
        _run(*_data(), engine_name, slice_chunk_size=2)


def test_a_missing_module_is_reported(engine_name, monkeypatch):
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
    with pytest.raises(ImportError, match="no compiled engine"):
        _run(*_data(), engine_name)
