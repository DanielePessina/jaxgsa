"""The compiled engines of ``optimal_transport.analyze`` against JAX.

A compiled engine gets the bootstrap and dummy draws of the JAX engine. The
comparison tests need the compiled engine and are skipped without it.
"""

import contextlib
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import jax_draws, recorded_warnings

import jaxgsa
from jaxgsa import optimal_transport
from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.bootstrap import draw_row_matrix
from jaxgsa.problem import CategoricalSpec

_INDICES = ("ot", "advective", "diffusive", "S1")


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


def _data(shape: tuple[int, ...] = (3,), dtype: str = "float64", n: int = 200):
    rng = np.random.default_rng(0)
    X = rng.random((n, 3))
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(6 * X[:, :1]) * c + X[:, 1:2] * X[:, 2:] + 0.2 * rng.normal(size=(n, c.size))
    return jnp.asarray(X, dtype), jnp.asarray(Y.reshape(n, *shape), dtype)


def _run(X, Y, engine: Any, problem=None, **kwargs: Any) -> tuple[Any, list[str]]:
    problem = problem or jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    kwargs = {
        "mode": "multivariate",
        "n_classes": 5,
        "max_iter": 20000,
        "tol": 1e-10,
        "verbose": False,
    } | kwargs
    same_draws = engine != "jax" and "key" in kwargs
    with (
        jax_draws("optimal_transport") if same_draws else contextlib.nullcontext(),
        recorded_warnings() as caught,
    ):
        result = optimal_transport.analyze(problem, X, Y, engine=engine, **kwargs)
    return result, [str(w.message) for w in caught]


def _agree(a, b, atol: float = 1e-7) -> None:
    for name in _INDICES:
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=atol, err_msg=name)


@pytest.mark.parametrize(
    ("mode", "shape"),
    [("multivariate", (3,)), ("multivariate", (4, 2)), ("trajectory", (4, 2))],
)
@pytest.mark.parametrize("standardize", [False, True])
def test_the_engines_agree(compiled_engine, mode, shape, standardize):
    X, Y = _data(shape)
    kwargs = {"mode": mode, "standardize_outputs": standardize}
    (a, _), (b, _) = (_run(X, Y, e, **kwargs) for e in ("jax", compiled_engine))
    _agree(a, b)


def test_intervals_dummy_and_uneven_classes_agree(compiled_engine):
    # 203 rows in 5 classes: the classes differ in size.
    X, Y = _data(n=203)
    kwargs = {"n_bootstrap": 6, "key": 1, "dummy": True, "keep_replicates": True}
    (a, _), (b, _) = (_run(X, Y, e, **kwargs) for e in ("jax", compiled_engine))
    _agree(a, b)
    np.testing.assert_allclose(a.ot_dummy, b.ot_dummy, atol=1e-7)
    for name in _INDICES[:3]:
        np.testing.assert_allclose(a.ci.replicates[name], b.ci.replicates[name], atol=1e-7)
        np.testing.assert_allclose(
            getattr(a, f"{name}_conf"), getattr(b, f"{name}_conf"), atol=1e-7
        )


def test_categorical_inputs_agree(compiled_engine):
    X, Y = _data()
    # The middle column is categorical, so the groups are not in column order.
    level = np.digitize(np.asarray(X[:, 1]), [0.1, 0.7])
    X = X.at[:, 1].set(level)
    problem = jaxgsa.Problem.from_dict(
        {
            "a": (0.0, 1.0),
            "b": CategoricalSpec((0.1, 0.6, 0.3)),
            "c": (0.0, 1.0),
        }
    )
    kwargs: dict[str, Any] = {"n_bootstrap": 4, "key": 2, "dummy": True}
    (a, _), (b, _) = (_run(X, Y, e, problem, **kwargs) for e in ("jax", compiled_engine))
    _agree(a, b)
    np.testing.assert_allclose(a.ot_dummy, b.ot_dummy, atol=1e-7)


def test_a_stop_at_max_iter_warns_the_same(compiled_engine):
    X, Y = _data()
    (a, wa), (b, wb) = (_run(X, Y, e, max_iter=10, tol=1e-12) for e in ("jax", compiled_engine))
    _agree(a, b, atol=1e-10)
    assert wa and wa == wb


def test_a_constant_output_agrees(compiled_engine):
    X, Y = _data((4, 2))
    Y = Y.at[:, :, 1].set(0.1)
    (a, wa), (b, wb) = (_run(X, Y, e, mode="trajectory") for e in ("jax", compiled_engine))
    _agree(a, b)
    assert wa == wb
    assert not np.asarray(b.ot[1]).any()


def test_a_non_finite_output_agrees(compiled_engine):
    X, Y = _data((4, 2))
    Y = Y.at[3, 1, 0].set(jnp.nan)
    kwargs = {"mode": "trajectory", "on_invalid": "propagate"}
    (a, wa), (b, wb) = (_run(X, Y, e, **kwargs) for e in ("jax", compiled_engine))
    _agree(a, b)
    assert np.isnan(b.ot[0]).all() and np.isfinite(b.ot[1]).all()
    assert wa == wb


def test_single_precision_keeps_its_dtype(compiled_engine):
    X, Y = _data(dtype="float32")
    (a, _), (b, _) = (_run(X, Y, e, tol=1e-5) for e in ("jax", compiled_engine))
    assert b.ot.dtype == a.ot.dtype == jnp.float32
    _agree(a, b, atol=1e-4)


@pytest.mark.parametrize("mode", ["multivariate", "trajectory"])
@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("dtype", ["int32", "bool"])
def test_integer_and_boolean_outputs_agree(compiled_engine, mode, standardize, dtype):
    X, Y = _data((3, 2))
    counts = jnp.round(10 * (Y - Y.mean(axis=0)))
    Y = counts > 0 if dtype == "bool" else counts.astype(dtype)
    options = {"mode": mode, "standardize_outputs": standardize, "n_bootstrap": 5, "key": 1}
    (a, _), (b, _) = (_run(X, Y, engine, **options) for engine in ("jax", compiled_engine))
    _agree(a, b, atol=1e-5)
    np.testing.assert_allclose(a.ot_conf, b.ot_conf, atol=1e-5)
    assert float(b.ot.max()) > 0.1


def test_rare_events_agree(compiled_engine):
    """Outputs that are nearly always 0: a class then has only a few distinct points."""
    rng = np.random.default_rng(0)
    points = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    X = jnp.asarray(rng.random((160, 3)))
    Y = jnp.asarray(points[np.digitize(X[:, 0] + X[:, 1], [1.5, 1.7])])
    kwargs: dict[str, Any] = {"max_iter": 2000, "tol": 1e-9, "n_bootstrap": 6, "key": 1}
    (a, wa), (b, wb) = (_run(X, Y, e, **kwargs) for e in ("jax", compiled_engine))
    _agree(a, b, atol=1e-6)
    np.testing.assert_allclose(a.ot_conf, b.ot_conf, atol=1e-6)
    assert wa == wb


@pytest.mark.parametrize("mode", ["multivariate", "trajectory"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_resample_of_equal_points_counts_as_the_point_estimate(compiled_engine, mode, dtype):
    """Its variance rounded to a little above 0, and its draw was 0."""
    X, _ = _data(n=203, dtype=dtype)
    Y = jnp.full((203, 1, 2), 0.1, dtype).at[:3].set(0.2)
    options: dict[str, Any] = {"n_bootstrap": 60, "key": 2, "keep_replicates": True}
    result, _ = _run(X, Y, compiled_engine, mode=mode, **options)
    rows = draw_row_matrix(jax.random.split(jax.random.key(2))[0], 60, 203)
    constant = np.asarray((rows >= 3).all(axis=1))
    assert constant.any() and not constant.all()
    by_jax, _ = _run(X, Y, "jax", mode=mode, **options)
    # A few solves of the JAX engine stop at max_iter in float32, and it warns about them.
    atol = 2e-3 if dtype == "float32" else 1e-8
    for name in ("ot_conf", "S1_conf"):
        np.testing.assert_allclose(getattr(result, name), getattr(by_jax, name), atol=atol)
    draws, point = np.asarray(result.ci.replicates["ot"])[constant], np.asarray(result.ot)
    np.testing.assert_array_equal(draws, np.broadcast_to(point, draws.shape))


def test_the_memory_budget_does_not_change_the_result(compiled_engine):
    X, Y = _data()
    whole, _ = _run(X, Y, compiled_engine)
    before = get_memory_budget()
    try:
        jaxgsa.config.set_memory_budget(1, unit="b")
        split, _ = _run(X, Y, compiled_engine)
    finally:
        jaxgsa.config.set_memory_budget(before, unit="b")
    _agree(whole, split)


def _awkward(case: str, Y: np.ndarray) -> np.ndarray:
    """Change some outputs of ``Y``, ``(N, 4, 2)``, into a difficult case."""
    if case == "integers":
        return np.round(3 * Y).astype(np.int32)
    if case == "booleans":
        return Y > Y.mean(axis=0)
    Y = Y.copy()
    if case == "constant":
        Y[:, 1] = 0.1
    elif case == "nan":
        Y[3, 1, 0], Y[5, 2, 1] = np.nan, np.inf
    elif case == "infinite":
        Y[:, 1, 0], Y[:, 2, 1] = np.inf, np.nan
    elif case == "offset":
        Y += 1e3
    elif case == "sizes":
        Y *= np.array([1e-12, 1.0, 1e12, 1e15])[:, None]
    elif case == "rare":
        # Few enough events for some resamples to miss them all. Their mean is exact: see below.
        Y[:] = 5
        Y[:3] = 6
    return Y


_CASES = ["plain", "integers", "booleans", "constant", "nan", "infinite", "offset"]
_CASES += ["sizes", "rare"]


@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_the_univariate_mode_agrees(compiled_engine, case, dtype):
    # 203 rows in 7 classes, of which the last 40 repeat others. The middle column is categorical.
    X, Y = _data((4, 2), n=203)
    X = X.at[:, 1].set(np.digitize(np.asarray(X[:, 1]), [0.1, 0.7]))
    X, y = X.at[163:].set(X[:40]), np.array(Y)
    y[163:] = y[:40]
    y = _awkward(case, y)
    Y = jnp.asarray(y, dtype) if y.dtype == np.float64 else jnp.asarray(y)
    problem = jaxgsa.Problem.from_dict(
        {"a": (0.0, 1.0), "b": CategoricalSpec((0.1, 0.6, 0.3)), "c": (0.0, 1.0)}
    )
    kwargs: dict[str, Any] = {"mode": "univariate", "n_classes": 7, "on_invalid": "propagate"}
    kwargs |= {"n_bootstrap": 12, "key": 2, "dummy": True, "keep_replicates": True}
    (a, wa), (b, wb) = (_run(X, Y, e, problem, **kwargs) for e in ("jax", compiled_engine))
    assert b.ot.dtype == a.ot.dtype
    # JAX works in float32 for integers too.
    atol = 1e-10 if a.ot.dtype == jnp.float64 else (2e-3 if case == "offset" else 2e-5)
    _agree(a, b, atol)
    np.testing.assert_allclose(a.ot_dummy, b.ot_dummy, atol=atol)
    for name in _INDICES[:3]:
        np.testing.assert_allclose(a.ci.replicates[name], b.ci.replicates[name], atol=atol)
        np.testing.assert_allclose(
            getattr(a, f"{name}_conf"), getattr(b, f"{name}_conf"), atol=atol
        )
    assert wa == wb


@pytest.mark.verbose_output
@pytest.mark.parametrize(("width", "origin"), [(2, "user-set"), (None, "resolved from")])
def test_the_univariate_summary_reports_the_width(compiled_engine, capsys, width, origin):
    X, Y = _data()
    _run(X, Y, compiled_engine, mode="univariate", slice_chunk_size=width, verbose=True)
    assert f"slice_chunk_size: {width or 3} ({origin}" in capsys.readouterr().out


def test_a_constant_resample_counts_as_the_point_estimate(compiled_engine):
    """Also where the mean of the equal values carries a rounding error."""
    X, _ = _data(n=203)
    Y = jnp.zeros(203).at[:3].set(1.0)
    options: dict[str, Any] = {"n_bootstrap": 40, "key": 2, "keep_replicates": True}
    result, _ = _run(X, Y, compiled_engine, mode="univariate", **options)
    rows = draw_row_matrix(jax.random.split(jax.random.key(2))[0], 40, 203)
    constant = np.asarray((rows >= 3).all(axis=1))
    assert constant.any() and not constant.all()
    draws = np.asarray(result.ci.replicates["ot"])
    np.testing.assert_array_equal(draws[constant], np.broadcast_to(result.ot, (constant.sum(), 3)))


@pytest.mark.parametrize("n_bootstrap", [0, 3])
def test_the_univariate_mode_agrees_for_many_outputs(compiled_engine, n_bootstrap):
    X, Y = _data((5, 60), n=150)
    kwargs = {"mode": "univariate", "n_bootstrap": n_bootstrap, "key": 1, "dummy": True}
    a, b, c = (
        _run(X, Y, engine, slice_chunk_size=width, **kwargs)[0]
        for engine, width in (("jax", None), (compiled_engine, None), (compiled_engine, 7))
    )
    for other in (a, c):
        _agree(other, b, 1e-11)
        np.testing.assert_allclose(other.ot_dummy, b.ot_dummy, atol=1e-11)


def test_a_wrong_engine_is_refused():
    X, Y = _data()
    with pytest.raises(ValueError, match="engine"):
        _run(X, Y, "cuda")


def test_a_missing_module_is_reported(engine_name, monkeypatch):
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
    X, Y = _data()
    with pytest.raises(ImportError, match="no compiled engine"):
        _run(X, Y, engine_name)


@pytest.mark.parametrize("standardize", [False, True])
@pytest.mark.parametrize(("dtype", "big"), [("float32", 1e15), ("float64", 1e300)])
def test_a_huge_constant_slice_does_not_set_the_scale(compiled_engine, dtype, big, standardize):
    """Both engines ignore a constant slice, whatever its scale."""
    X, Y = _data((1, 2), dtype=dtype, n=80)
    Y = Y.at[:, :, 0].set(big)
    kwargs = {
        "mode": "multivariate",
        "standardize_outputs": standardize,
        "n_bootstrap": 3,
        "key": 1,
    }
    (a, _), (b, _) = (_run(X, Y, e, **kwargs) for e in ("jax", compiled_engine))
    atol = 1e-4 if dtype == "float32" else 1e-8
    _agree(a, b, atol=atol)
    for name in ("ot_conf", "advective_conf", "diffusive_conf", "S1_conf"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=atol, err_msg=name)
    assert float(np.asarray(b.ot).max()) > 0.1
