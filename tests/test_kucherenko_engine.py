"""The compiled engine of ``kucherenko.analyze`` against JAX and against the formulas in NumPy.

Both engines get the same resamples of the base points. The comparison tests skip
without the engine.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _engine_support import jax_draws, recorded_warnings

import jaxgsa
from jaxgsa import kucherenko

_R = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, -0.3], [0.0, -0.3, 1.0]])
_PROBLEM = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)}).with_correlation(_R)
_BOOT: dict[str, Any] = {"n_bootstrap": 40, "key": 3, "keep_replicates": True}
_N = 64


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", subsets: Any = "singletons"):
    design = kucherenko.sample(_PROBLEM, base_n=_N, seed=0, verbose=False, subsets=subsets)
    X = np.asarray(design.samples)
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(6 * X[:, :1]) * c + X[:, 1:2] ** 2 + X[:, :1] * X[:, 2:] + 5
    return design, jnp.asarray(Y.reshape(len(X), *shape), dtype)


def _run(design, Y, engine: Any, **kwargs: Any) -> tuple[Any, list[str]]:
    with recorded_warnings() as caught, jax_draws("kucherenko"):
        result = kucherenko.analyze(design, Y, engine=engine, verbose=False, **kwargs)
    return result, [str(w.message) for w in caught]


def _agree(
    compiled_engine, design, Y, tolerance: float = 1e-10, **kwargs: Any
) -> tuple[Any, list[str]]:
    """Compare both engines, their draws and their warnings. Return the compiled ones."""
    (a, wa), (b, wb) = (_run(design, Y, e, **kwargs) for e in ("jax", compiled_engine))
    names = ["S1", "ST", *(["closed", "subset_total"] if design.subsets == "all" else [])]
    pairs = [(getattr(a, f), getattr(b, f)) for f in ("variance", *names)]
    if kwargs.get("n_bootstrap"):
        pairs += [(getattr(a, f"{f}_conf"), getattr(b, f"{f}_conf")) for f in names]
        pairs += [(a.ci.replicates[f], b.ci.replicates[f]) for f in names]
    for x, y in pairs:
        assert isinstance(y, jax.Array) and x.dtype == y.dtype
        np.testing.assert_allclose(y, x, rtol=tolerance, atol=tolerance)
    assert wa == wb
    assert a.invalid == b.invalid
    return b, wb


@pytest.mark.parametrize("shape", [(), (3,), (4, 2)])
def test_the_indices_follow_the_formulas(compiled_engine, shape):
    design, Y = _data(shape)
    y = np.asarray(Y).reshape(7, _N, -1)
    a, first, total = y[0], y[1:4], y[4:]
    centred = a - a.mean(0)
    S1 = (centred * (first - first.mean(1, keepdims=True))).mean(1) / a.var(0)
    ST = 0.5 * ((a - total) ** 2).mean(1) / a.var(0)
    result, _ = _run(design, Y, compiled_engine)
    for got, want in ((result.S1, S1), (result.ST, ST)):
        np.testing.assert_allclose(got, want.T.reshape(*shape, 3), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result.variance, a.var(0).reshape(shape), rtol=1e-10)


@pytest.mark.parametrize("subsets", ["singletons", "all"])
@pytest.mark.parametrize(
    ("shape", "options"),
    [((), {}), ((3,), {"ci_method": "gaussian"}), ((4, 2), {"conf_level": 0.8})],
)
def test_the_engines_agree(compiled_engine, subsets, shape, options):
    _agree(compiled_engine, *_data(shape, subsets=subsets), **_BOOT, **options)


def test_the_subset_allocations_agree(compiled_engine):
    design, Y = _data((2,), subsets="all")
    a, b = (_run(design, Y, e, **_BOOT)[0] for e in ("jax", compiled_engine))
    for x, y in ((a.shapley(), b.shapley()), (a.pme(), b.pme())):
        np.testing.assert_allclose(y.Sh, x.Sh, atol=1e-10)
        np.testing.assert_allclose(y.Sh_conf, x.Sh_conf, atol=1e-10)


@pytest.mark.parametrize("subsets", ["singletons", "all"])
@pytest.mark.parametrize("on_invalid", ["raise", "skip"])
def test_an_output_without_variance_agrees(compiled_engine, subsets, on_invalid):
    design, Y = _data((3,), subsets=subsets)
    # A constant output, and one with few different values, so that some resamples are constant.
    Y = Y.at[:, 0].set(0.1).at[:, 1].set(0.1).at[jnp.asarray([5, _N + 5]), 1].set(0.3)
    b, messages = _agree(compiled_engine, design, Y, on_invalid=on_invalid, **_BOOT)
    draws = np.asarray(b.ci.replicates["ST"])
    assert np.isnan(b.ST[0]).all() and np.isfinite(b.ST[1:]).all()
    assert 0 < np.isnan(draws[:, 1]).sum() < draws[:, 1].size
    assert any("bootstrap draws" in m for m in messages)
    assert any("variance" in m for m in messages) == (on_invalid == "raise")


@pytest.mark.parametrize("on_invalid", ["drop", "propagate", "skip"])
def test_non_finite_outputs_agree(compiled_engine, on_invalid):
    design, Y = _data((2,))
    b, _ = _agree(
        compiled_engine, design, Y.at[_N + 5, 0].set(jnp.nan), on_invalid=on_invalid, **_BOOT
    )
    assert np.isfinite(b.S1[1]).all() and np.isfinite(b.S1[0, 0]) == (on_invalid == "drop")


def test_a_non_finite_output_is_refused_by_both(compiled_engine):
    design, Y = _data((2,))
    messages = []
    for engine in ("jax", compiled_engine):
        with pytest.raises(ValueError) as error:
            _run(design, Y.at[5, 0].set(jnp.inf), engine)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize(
    ("dtype", "scale"),
    [
        ("float64", 1e-170),
        ("float64", 1e200),
        ("float32", 1),
        ("float32", 1e-25),
        ("float32", 1e25),
    ],
)
def test_single_precision_and_extreme_scales_agree(compiled_engine, dtype, scale):
    design, Y = _data((2,))
    tolerance = 1e-10 if dtype == "float64" else 1e-5
    _agree(compiled_engine, design, jnp.asarray(Y * scale, dtype), tolerance, **_BOOT)


def test_irregular_outputs_agree(compiled_engine):
    design, Y = _data((5,))
    ragged = {"a": (np.arange(3.0), Y[:, :3]), "b": (np.arange(2.0), Y[:, 3:])}
    (a, _), (b, _) = (_run(design, ragged, e) for e in ("jax", compiled_engine))
    for name in ragged:
        np.testing.assert_allclose(b.channels[name].ST, a.channels[name].ST, atol=1e-10)
