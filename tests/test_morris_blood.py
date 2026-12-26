"""The compiled engines of ``morris.analyze`` against JAX.

Both engines get the same resamples of the trajectories. The comparison tests need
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
from jaxgsa import morris
from jaxgsa._core.batching import get_memory_budget

_PROBLEM = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
_BOOT: dict[str, Any] = {"n_bootstrap": 40, "key": 3, "keep_replicates": True}
_FIELDS = ("mu", "mu_star", "sigma")


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


@pytest.fixture
def same_rows():
    """Give the compiled engines the resamples that the JAX engine draws."""
    with jax_draws("morris"):
        yield


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", r: int = 40, **options: Any):
    design = morris.sample(_PROBLEM, r, seed=0, verbose=False, **options)
    X = np.asarray(design.samples)
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(6 * X[:, :1]) * c + X[:, 1:2] ** 2 + X[:, :1] * X[:, 2:] + 5
    return design, jnp.asarray(Y.reshape(len(X), *shape), dtype)


def _run(design, Y, engine: Any, **kwargs: Any) -> tuple[Any, list[str]]:
    with recorded_warnings() as caught:
        result = morris.analyze(design, Y, engine=engine, verbose=False, **kwargs)
    return result, [str(w.message) for w in caught]


def _agree(
    compiled_engine, design, Y, rtol: float = 1e-10, atol: float = 1e-10, **kwargs: Any
) -> Any:
    """Compare both engines, their draws and their warnings. Return the compiled result."""
    (a, wa), (b, wb) = (_run(design, Y, e, **kwargs) for e in ("jax", compiled_engine))
    tolerance = {"rtol": rtol, "atol": atol}
    for field in _FIELDS:
        x, y = getattr(a, field), getattr(b, field)
        assert isinstance(y, jax.Array) and x.dtype == y.dtype
        np.testing.assert_allclose(x, y, **tolerance)
        if "n_bootstrap" in kwargs:
            conf = f"{field}_conf"
            np.testing.assert_allclose(getattr(a, conf), getattr(b, conf), **tolerance)
            draws = (result.ci.replicates[field] for result in (a, b))
            np.testing.assert_allclose(*draws, **tolerance)
    assert wa == wb
    assert a.invalid == b.invalid
    return b


@pytest.mark.parametrize("shape", [(), (2,), (4, 2)])
@pytest.mark.parametrize("standardize_outputs", [False, True])
@pytest.mark.parametrize("kwargs", [{}, _BOOT, _BOOT | {"ci_method": "gaussian"}])
def test_the_engines_agree(compiled_engine, same_rows, shape, standardize_outputs, kwargs):
    _agree(compiled_engine, *_data(shape), standardize_outputs=standardize_outputs, **kwargs)


@pytest.mark.parametrize("r", [2, 8])
def test_a_radial_design_and_few_trajectories_agree(compiled_engine, same_rows, r):
    _agree(compiled_engine, *_data((2,), r=r, method="radial"), **_BOOT)


def test_integer_outputs_agree(compiled_engine, same_rows):
    design, Y = _data((2,))
    _agree(
        compiled_engine,
        design,
        jnp.round(10 * Y).astype("int32"),
        standardize_outputs=True,
        **_BOOT,
    )


@pytest.mark.parametrize("standardize_outputs", [False, True])
def test_a_constant_and_a_linear_output_agree(compiled_engine, same_rows, standardize_outputs):
    design, Y = _data((3,))
    Y = Y.at[:, 0].set(0.1).at[:, 1].set(2 * jnp.asarray(design.samples)[:, 0])
    b = _agree(compiled_engine, design, Y, standardize_outputs=standardize_outputs, **_BOOT)
    assert not np.asarray(b.mu_star[0]).any() and not np.asarray(b.sigma_conf)[:, 0].any()


@pytest.mark.parametrize("on_invalid", ["drop", "propagate", "skip"])
@pytest.mark.parametrize("standardize_outputs", [False, True])
def test_non_finite_outputs_agree(compiled_engine, same_rows, on_invalid, standardize_outputs):
    design, Y = _data((2,))
    Y = Y.at[5, 0].set(jnp.nan)
    options = {"on_invalid": on_invalid, "standardize_outputs": standardize_outputs}
    b = _agree(compiled_engine, design, Y, **options, **_BOOT)
    assert np.isfinite(b.mu[1]).all()


def test_a_non_finite_output_is_refused_by_both(compiled_engine):
    design, Y = _data((2,))
    messages = []
    for engine in ("jax", compiled_engine):
        with pytest.raises(ValueError) as error:
            _run(design, Y.at[5, 0].set(jnp.inf), engine)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize("standardize_outputs", [False, True])
def test_single_precision_keeps_its_dtype(compiled_engine, same_rows, standardize_outputs):
    data = _data((2,), "float32")
    _agree(
        compiled_engine,
        *data,
        rtol=1e-4,
        atol=1e-4,
        standardize_outputs=standardize_outputs,
        **_BOOT,
    )


@pytest.mark.parametrize("standardize_outputs", [False, True])
@pytest.mark.parametrize(
    ("dtype", "scale"),
    [("float64", 1e-170), ("float64", 1e200), ("float32", 1e-25), ("float32", 1e25)],
)
def test_extreme_scales_agree(compiled_engine, same_rows, dtype, scale, standardize_outputs):
    design, Y = _data((2,))
    rtol, unit = 1e-10 if dtype == "float64" else 1e-3, 1.0 if standardize_outputs else scale
    options = {"standardize_outputs": standardize_outputs, **_BOOT}
    _agree(
        compiled_engine,
        design,
        jnp.asarray(Y * scale, dtype),
        rtol=rtol,
        atol=rtol * unit,
        **options,
    )


def test_many_outputs_agree(compiled_engine, same_rows):
    _agree(compiled_engine, *_data((300,)), **_BOOT)


def test_irregular_outputs_agree(compiled_engine):
    design, Y = _data((5,))
    ragged = {"a": (np.arange(3.0), Y[:, :3]), "b": (np.arange(2.0), Y[:, 3:])}
    (a, _), (b, _) = (_run(design, ragged, e) for e in ("jax", compiled_engine))
    for name in ragged:
        got, want = b.channels[name].mu_star, a.channels[name].mu_star
        np.testing.assert_allclose(got, want, rtol=1e-10)
    assert _run(design, ragged, compiled_engine, **_BOOT)[0].channels["b"].mu_conf.shape == (
        2,
        2,
        1,
        3,
    )


def test_the_memory_budget_does_not_change_the_result(compiled_engine):
    design, Y = _data((2,))
    whole, _ = _run(design, Y, compiled_engine, **_BOOT)
    before = get_memory_budget()
    try:
        jaxgsa.config.set_memory_budget(5000, unit="b")
        split, _ = _run(design, Y, compiled_engine, **_BOOT)
    finally:
        jaxgsa.config.set_memory_budget(before, unit="b")
    for field in _FIELDS:
        conf = f"{field}_conf"
        np.testing.assert_allclose(getattr(whole, conf), getattr(split, conf), rtol=1e-10)


@pytest.mark.verbose_output
def test_the_summary_names_the_engine(compiled_engine, capsys):
    design, Y = _data()
    morris.analyze(design, Y, engine=compiled_engine)
    assert f"engine: {compiled_engine}" in capsys.readouterr().out


def test_an_unknown_engine_is_refused():
    with pytest.raises(ValueError, match="engine must be one of"):
        _run(*_data(), "cuda")


@pytest.mark.parametrize("option", ["slice_chunk_size", "resample_chunk_size"])
def test_a_wrong_setting_is_refused(engine_name, option):
    with pytest.raises(ValueError, match=f"engine={engine_name!r}"):
        _run(*_data(), engine_name, **{option: 2})


def test_a_missing_module_is_reported(engine_name, monkeypatch):
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
    with pytest.raises(ImportError, match="no compiled engine"):
        _run(*_data(), engine_name)
