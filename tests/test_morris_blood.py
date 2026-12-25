"""The ``engine="blood"`` of ``morris.analyze`` against JAX.

Both engines get the same resamples of the trajectories. The comparison tests need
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

import jaxgsa
from jaxgsa import morris
from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.host import draw_seed

_BLOOD: Any = None
try:
    _BLOOD = importlib.import_module("jaxgsa._engines.blood")
except (ImportError, OSError):
    pass
needs_blood = pytest.mark.skipif(
    not hasattr(_BLOOD, "morris"), reason="the compiled engine is not installed"
)

_PROBLEM = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
_BOOT: dict[str, Any] = {"n_bootstrap": 40, "key": 3, "keep_replicates": True}
_FIELDS = ("mu", "mu_star", "sigma")


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


@pytest.fixture
def same_rows(monkeypatch):
    """Give the JAX engine the resamples that the Blood engine draws."""

    def rows(key, n_bootstrap, n):
        return jnp.asarray(_BLOOD.draw_rows(draw_seed(key, "morris"), n_bootstrap, n))

    monkeypatch.setattr("jaxgsa.morris._analyze.draw_row_matrix", rows)


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", r: int = 40, **options: Any):
    design = morris.sample(_PROBLEM, r, seed=0, verbose=False, **options)
    X = np.asarray(design.samples)
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(6 * X[:, :1]) * c + X[:, 1:2] ** 2 + X[:, :1] * X[:, 2:] + 5
    return design, jnp.asarray(Y.reshape(len(X), *shape), dtype)


def _run(design, Y, engine: Any, **kwargs: Any) -> tuple[Any, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Not from the engines: two test processes share one compile cache.
        warnings.filterwarnings("ignore", message="Error (read|writ)ing persistent")
        result = morris.analyze(design, Y, engine=engine, verbose=False, **kwargs)
    return result, [str(w.message) for w in caught]


def _agree(design, Y, rtol: float = 1e-10, atol: float = 1e-10, **kwargs: Any) -> Any:
    """Compare both engines, their draws and their warnings. Return the Blood result."""
    (a, wa), (b, wb) = (_run(design, Y, e, **kwargs) for e in ("jax", "blood"))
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


@needs_blood
@pytest.mark.parametrize("shape", [(), (2,), (4, 2)])
@pytest.mark.parametrize("standardize_outputs", [False, True])
@pytest.mark.parametrize("kwargs", [{}, _BOOT, _BOOT | {"ci_method": "gaussian"}])
def test_the_engines_agree(same_rows, shape, standardize_outputs, kwargs):
    _agree(*_data(shape), standardize_outputs=standardize_outputs, **kwargs)


@needs_blood
@pytest.mark.parametrize("r", [2, 8])
def test_a_radial_design_and_few_trajectories_agree(same_rows, r):
    _agree(*_data((2,), r=r, method="radial"), **_BOOT)


@needs_blood
def test_integer_outputs_agree(same_rows):
    design, Y = _data((2,))
    _agree(design, jnp.round(10 * Y).astype("int32"), standardize_outputs=True, **_BOOT)


@needs_blood
@pytest.mark.parametrize("standardize_outputs", [False, True])
def test_a_constant_and_a_linear_output_agree(same_rows, standardize_outputs):
    design, Y = _data((3,))
    Y = Y.at[:, 0].set(0.1).at[:, 1].set(2 * jnp.asarray(design.samples)[:, 0])
    b = _agree(design, Y, standardize_outputs=standardize_outputs, **_BOOT)
    assert not np.asarray(b.mu_star[0]).any() and not np.asarray(b.sigma_conf)[:, 0].any()


@needs_blood
@pytest.mark.parametrize("on_invalid", ["drop", "propagate", "skip"])
@pytest.mark.parametrize("standardize_outputs", [False, True])
def test_non_finite_outputs_agree(same_rows, on_invalid, standardize_outputs):
    design, Y = _data((2,))
    Y = Y.at[5, 0].set(jnp.nan)
    options = {"on_invalid": on_invalid, "standardize_outputs": standardize_outputs}
    b = _agree(design, Y, **options, **_BOOT)
    assert np.isfinite(b.mu[1]).all()


@needs_blood
def test_a_non_finite_output_is_refused_by_both():
    design, Y = _data((2,))
    messages = []
    for engine in ("jax", "blood"):
        with pytest.raises(ValueError) as error:
            _run(design, Y.at[5, 0].set(jnp.inf), engine)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


@needs_blood
@pytest.mark.parametrize("standardize_outputs", [False, True])
def test_single_precision_keeps_its_dtype(same_rows, standardize_outputs):
    data = _data((2,), "float32")
    _agree(*data, rtol=1e-4, atol=1e-4, standardize_outputs=standardize_outputs, **_BOOT)


@needs_blood
@pytest.mark.parametrize("standardize_outputs", [False, True])
@pytest.mark.parametrize(
    ("dtype", "scale"),
    [("float64", 1e-170), ("float64", 1e200), ("float32", 1e-25), ("float32", 1e25)],
)
def test_extreme_scales_agree(same_rows, dtype, scale, standardize_outputs):
    design, Y = _data((2,))
    rtol, unit = 1e-10 if dtype == "float64" else 1e-3, 1.0 if standardize_outputs else scale
    options = {"standardize_outputs": standardize_outputs, **_BOOT}
    _agree(design, jnp.asarray(Y * scale, dtype), rtol=rtol, atol=rtol * unit, **options)


@needs_blood
def test_many_outputs_agree(same_rows):
    _agree(*_data((300,)), **_BOOT)


@needs_blood
def test_irregular_outputs_agree():
    design, Y = _data((5,))
    ragged = {"a": (np.arange(3.0), Y[:, :3]), "b": (np.arange(2.0), Y[:, 3:])}
    (a, _), (b, _) = (_run(design, ragged, e) for e in ("jax", "blood"))
    for name in ragged:
        got, want = b.channels[name].mu_star, a.channels[name].mu_star
        np.testing.assert_allclose(got, want, rtol=1e-10)
    assert _run(design, ragged, "blood", **_BOOT)[0].channels["b"].mu_conf.shape == (2, 2, 1, 3)


@needs_blood
def test_the_memory_budget_does_not_change_the_result():
    design, Y = _data((2,))
    whole, _ = _run(design, Y, "blood", **_BOOT)
    before = get_memory_budget()
    try:
        jaxgsa.config.set_memory_budget(5000, unit="b")
        split, _ = _run(design, Y, "blood", **_BOOT)
    finally:
        jaxgsa.config.set_memory_budget(before, unit="b")
    for field in _FIELDS:
        conf = f"{field}_conf"
        np.testing.assert_allclose(getattr(whole, conf), getattr(split, conf), rtol=1e-10)


@needs_blood
def test_a_call_compiles_nothing():
    events: list[str] = []
    jax.monitoring.register_event_duration_secs_listener(
        lambda event, *_, **__: events.append(event)
    )
    design, Y = _data((2,))
    Y = Y.at[5, 0].set(jnp.nan)
    counts = {}
    for engine in ("blood", "jax"):
        jax.clear_caches()
        events.clear()
        _run(design, Y, engine, on_invalid="drop", standardize_outputs=True, **_BOOT)
        counts[engine] = sum("/compile/" in event for event in events)
    assert counts["blood"] == 0 < counts["jax"]


@needs_blood
def test_the_summary_names_the_engine(capsys):
    design, Y = _data()
    morris.analyze(design, Y, engine="blood")
    assert "engine: blood" in capsys.readouterr().out


@pytest.mark.parametrize(
    "kwargs",
    [
        {"engine": "rust"},
        {"engine": "blood", "slice_chunk_size": 2},
        {"engine": "blood", "resample_chunk_size": 2},
    ],
)
def test_a_wrong_setting_is_refused(kwargs):
    with pytest.raises(ValueError, match="engine"):
        _run(*_data(), **kwargs)


def test_a_missing_module_is_reported(monkeypatch):
    monkeypatch.setitem(sys.modules, "jaxgsa._engines.blood", None)
    with pytest.raises(ImportError, match="no compiled engine"):
        _run(*_data(), "blood")
