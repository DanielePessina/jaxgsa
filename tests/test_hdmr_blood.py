"""The compiled engines of ``hdmr.analyze`` against JAX.

A compiled engine gets the bootstrap draws of the JAX engine, so every draw must
agree. The comparison tests run once for each compiled engine, and skip a
missing one.
"""

import importlib
import sys
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import jax_draws, recorded_warnings

import jaxgsa
from jaxgsa import hdmr
from jaxgsa.problem import GaussianSpec

FIELDS = ("Sa", "Sb", "S", "ST")

GAUSS = GaussianSpec(mean=0.0, variance=1.0)


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 400, d: int = 3):
    rng = np.random.default_rng(0)
    X = rng.random((n, d))
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(3 * X[:, :1]) * c + X[:, 1:2] * X[:, -1:] + 0.1 * rng.normal(size=(n, 1)) + 5
    return jnp.asarray(X, dtype), jnp.asarray(Y.reshape(n, *shape), dtype)


def _compare(
    compiled_engine, X, Y, tol: float = 1e-7, problem=None, **kwargs: Any
) -> tuple[Any, list[str]]:
    """Assert equal results, draws and warnings; return the result and the warnings."""
    kwargs = {"n_bootstrap": 10, "key": 0, "keep_replicates": True, "verbose": False} | kwargs
    problem = problem or jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(X.shape[1])})
    results, messages = [], []
    for engine in ("jax", compiled_engine):
        with jax_draws("hdmr"), recorded_warnings() as caught:
            results.append(hdmr.analyze(problem, X, Y, engine=engine, **kwargs))
        messages.append([str(w.message) for w in caught])
    ref, got = results
    assert messages[0] == messages[1]
    np.testing.assert_array_equal(got.select, ref.select)
    for name in ("rmse", "explained_variance"):
        np.testing.assert_allclose(getattr(got, name), getattr(ref, name), rtol=1e-3, atol=1e-6)
    names = [*FIELDS, *(f"{f}_conf" for f in FIELDS)]
    pairs = {f: (getattr(ref, f), getattr(got, f)) for f in names}
    # The coefficients are not unique: compare what they predict.
    new = np.random.default_rng(1).random((30, X.shape[1])).astype(X.dtype)
    a, b = (np.asarray(r.predict(new)) for r in (ref, got))
    size = np.nanmax(np.abs(a), axis=0, initial=1)
    np.testing.assert_allclose(b / size, a / size, atol=1e-4)
    pairs |= {f"{f} draws": (a, got.ci.replicates[f]) for f, a in ref.ci.replicates.items()}
    for name, (a, b) in pairs.items():
        assert (a.shape, a.dtype) == (b.shape, b.dtype), name
        np.testing.assert_allclose(b, a, atol=tol, rtol=0, err_msg=name)
    return got, messages[0]


@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2), (3, 1)])
def test_same_result(compiled_engine, shape):
    with jax.enable_x64(True):
        _compare(compiled_engine, *_data(shape))


@pytest.mark.parametrize(
    "options",
    [
        {"n_intervals": 1},
        {"n_intervals": 3},
        {"ridge": 0.0},
        {"ridge": 1e-2},
        {"max_iter": 1},
        {"ci_method": "gaussian", "conf_level": 0.8},
    ],
    ids=str,
)
def test_same_result_with_options(compiled_engine, options):
    with jax.enable_x64(True):
        _compare(compiled_engine, *_data((2,), n=700), **options)


def _first_order_case(case: str, y: np.ndarray) -> np.ndarray:
    """Change ``y``, ``(N, 4)``, into a difficult case."""
    y = y.copy()
    if case == "integers":
        return np.round(3 * y).astype(np.int32)
    if case == "constant":
        y[:, 1] = 0.1
    elif case == "rare":
        y[:, 1] = 0
        y[:3, 1] = 1
    elif case == "nan":
        y[5, 1], y[7, 2] = np.nan, np.inf
    elif case == "sizes":
        y *= np.array([1e-12, 1.0, 1e12, 1e17])
    elif case == "tiny":
        y[:, 1] *= 1e-30
    return y


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "case", ["plain", "integers", "constant", "rare", "nan", "sizes", "tiny", "repeats"]
)
def test_order_one_agrees(compiled_engine, case, dtype):
    with jax.enable_x64(dtype == "float64"):
        X, Y = _data((4,), "float64" if dtype == "float64" else "float32", d=4)
        if case == "repeats":
            X, Y = X.at[200:].set(X[:200]), Y.at[200:].set(Y[:200])
        y = _first_order_case(case, np.asarray(Y))
        Y = jnp.asarray(y, None if case == "integers" else dtype)
        options: dict[str, Any] = {"order": 1, "n_bootstrap": 40, "on_invalid": "propagate"}
        _compare(compiled_engine, X, Y, tol=1e-9 if dtype == "float64" else 2e-4, **options)


@pytest.mark.parametrize(
    "options",
    [{"n_intervals": 1}, {"n_intervals": 6}, {"ridge": 0.0}, {"ridge": 1e-2}, {"max_iter": 1}],
    ids=str,
)
@pytest.mark.parametrize("d", [1, 7])
def test_order_one_agrees_with_options(compiled_engine, options, d):
    with jax.enable_x64(True):
        X, Y = _data((2, 3), d=max(d, 3))
        _compare(compiled_engine, X[:, :d], Y, tol=1e-9, order=1, **options)


@pytest.mark.parametrize("shape", [(), (3,), (3, 2), (3, 1), (1, 2)])
def test_order_one_agrees_in_float32_for_every_output_shape(compiled_engine, shape):
    X, Y = _data(shape, "float32")
    if len(shape) == 2:
        Y = Y.at[:, 0, -1].set(0.1)
        assert np.isnan(_compare(compiled_engine, X, Y, tol=1e-4, order=1)[0].S1[0, -1]).all()
    else:
        _compare(compiled_engine, X, Y, tol=1e-4, order=1)


def test_a_large_offset_changes_nothing(compiled_engine):
    """The pair terms used a mean with one rounding more. `S_conf` was wrong by 8e-5 here."""
    with jax.enable_x64(True):
        X, Y = _data((2,), n=150)
        problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(X.shape[1])})
        far = Y + 1e7
        a, b = (
            hdmr.analyze(
                problem, X, y, engine=compiled_engine, n_bootstrap=20, key=0, verbose=False
            )
            for y in (far - 1e7, far)
        )
    for name in ("S", "ST", "S_conf"):
        np.testing.assert_allclose(getattr(b, name), getattr(a, name), rtol=0, atol=1e-8)


def test_one_input_makes_order_two_an_order_one_fit(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        _compare(compiled_engine, X[:, :1], Y, tol=1e-9, order=2)


@pytest.mark.parametrize("d", [2, 6])
def test_same_result_for_other_numbers_of_inputs(compiled_engine, d):
    with jax.enable_x64(True):
        _compare(compiled_engine, *_data((2,), n=800, d=d))


def test_an_input_that_does_not_fill_its_bounds(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,), n=800, d=4)
        _compare(compiled_engine, X.at[:, 0].set(0.5 + 0.01 * X[:, 0]), Y, tol=1e-6)


def test_a_constant_resample_is_nan(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        Y = Y.at[:, 1].set(0.1).at[7, 1].set(0.3)
        got, messages = _compare(compiled_engine, X, Y)
        nan = np.isnan(got.ci.replicates["ST"])
        assert nan[:, 1].any() and not nan[:, 0].any()
        assert any("NaN" in m for m in messages)


@pytest.mark.parametrize("policy", ["drop", "propagate", "skip"])
def test_same_handling_of_invalid_outputs(compiled_engine, policy):
    with jax.enable_x64(True):
        X, Y = _data((3,))
        _compare(compiled_engine, X, Y.at[5, 1].set(jnp.nan), on_invalid=policy)


@pytest.mark.parametrize(("x", "y"), [("float32", "float64"), ("float64", "float32")])
def test_mixed_dtypes_agree(compiled_engine, x, y):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        _compare(compiled_engine, X.astype(x), Y.astype(y), tol=1e-4)


def test_an_infinite_input_gives_nan_in_the_draws_that_contain_it(compiled_engine):
    """A non-finite input row poisons only the resamples that draw it."""
    with jax.enable_x64(True):
        X, Y = _data((2,))
        X = X.at[5, 1].set(jnp.inf)
        problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
        got, _ = _compare(
            compiled_engine, X, Y, problem=problem, order=2, on_invalid="propagate", n_bootstrap=9
        )
        assert np.isnan(got.S).all()
        nan = np.isnan(got.ci.replicates["S"]).any(axis=-1)
        assert nan.any() and not nan.all()


def test_a_nan_input_with_skip_poisons_only_the_draws_that_contain_it(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        X = X.at[5, 1].set(jnp.nan)
        _compare(compiled_engine, X, Y, order=2, on_invalid="skip", n_bootstrap=20)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_an_infinite_value_of_an_unbounded_input_is_valid(compiled_engine, order, value):
    """Its CDF is 0 or 1, so the fit and every draw are finite."""
    problem = jaxgsa.Problem.from_dict({"a": GAUSS, "b": GAUSS})
    with jax.enable_x64(True):
        X = np.random.default_rng(0).normal(size=(300, 2))
        Y = X[:, 0] + X[:, 0] * X[:, 1]
        X[3, 1] = value
        got, _ = _compare(
            compiled_engine, X, Y, problem=problem, order=order, on_invalid="propagate"
        )
    assert np.isfinite(got.S_conf).all() and np.isfinite(got.ST_conf).all()


@pytest.mark.parametrize("x64", [False, True])
def test_float32_data_is_fitted_in_float64(compiled_engine, x64, monkeypatch):
    """The compiled kernel must run, and its draws must be those of the float64 fit."""
    module, dtypes = importlib.import_module(f"jaxgsa._engines.{compiled_engine}"), []
    kernel = module.hdmr

    def spy(B, *args, **kwargs):
        dtypes.append(B.dtype)
        return kernel(B, *args, **kwargs)

    monkeypatch.setattr(module, "hdmr", spy)
    with jax.enable_x64(x64):
        got, _ = _compare(compiled_engine, *_data((2,), "float32"), tol=1e-6)
    assert dtypes == [np.float64]
    assert got.S.dtype == jnp.float32


def test_a_fit_the_kernel_cannot_make_is_made_by_jax(compiled_engine, monkeypatch):
    """A stand-in kernel that always gives up must give the draws of the JAX engine."""

    def give_up(B, Y, rows, *, inputs, **_):
        shape = (len(rows), Y.shape[1], inputs * (inputs + 1) // 2)
        return np.full(shape, np.nan), np.full(shape, np.nan), np.zeros(len(rows), bool)

    module = importlib.import_module(f"jaxgsa._engines.{compiled_engine}")
    monkeypatch.setattr(module, "hdmr", give_up)
    monkeypatch.setattr(module, "hdmr_fit", lambda *_, **__: None)
    with jax.enable_x64(True):
        got, _ = _compare(compiled_engine, *_data((3, 2)), n_bootstrap=3)
        assert np.isfinite(got.ci.replicates["ST"]).all()


@pytest.mark.parametrize("case", ["few rows", "budget"])
def test_a_fit_the_kernel_does_not_serve_is_refused(compiled_engine, case):
    problem = jaxgsa.Problem.from_dict({n: (0.0, 1.0) for n in "abc"})
    old = jaxgsa.config.get_memory_budget()
    with jax.enable_x64(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, Y = _data((), "float64", 60 if case == "few rows" else 400)
        if case == "budget":
            jaxgsa.config.set_memory_budget(200_000, unit="b")
        try:
            with pytest.raises(ValueError, match="does not support this fit"):
                hdmr.analyze(
                    problem, X, Y, engine=compiled_engine, n_bootstrap=3, key=0, verbose=False
                )
        finally:
            jaxgsa.config.set_memory_budget(old)


def test_the_engine_argument_is_checked(engine_name, monkeypatch):
    problem = jaxgsa.Problem.from_dict({n: (0.0, 1.0) for n in "abc"})
    boot: dict[str, Any] = {"n_bootstrap": 3, "key": 0, "verbose": False}
    with jax.enable_x64(True):
        X, Y = _data()
        with pytest.raises(ValueError, match="engine"):
            hdmr.analyze(problem, X, Y, engine="cuda", **boot)  # ty: ignore[invalid-argument-type]
        for option in ({"batch_size": 50}, {"slice_chunk_size": 1}):
            with pytest.raises(ValueError, match=f"engine={engine_name!r}"):
                hdmr.analyze(problem, X, Y, engine=engine_name, **boot, **option)
        monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
        with pytest.raises(ImportError, match=r"jaxgsa\.hdmr.*no compiled engine"):
            hdmr.analyze(problem, X, Y, engine=engine_name, **boot)


@pytest.mark.parametrize("rows", [10, 25])
def test_order_two_too_few_rows_gives_the_jax_message(compiled_engine, rows):
    """A compiled engine refuses too few rows with the same error as JAX."""
    problem = jaxgsa.Problem.from_dict({n: (0.0, 1.0) for n in "abc"})
    X = jnp.asarray(np.random.default_rng(0).random((rows, 3)))
    Y = jnp.asarray(np.sin(X[:, 0]) + X[:, 1])

    def call(method, engine):
        if method == "hdmr":
            return hdmr.analyze(problem, X, Y, order=2, engine=engine, verbose=False)
        return jaxgsa.shapley.analyze(
            problem, X, Y, backend="hdmr", order=2, engine=engine, verbose=False
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for method in ("hdmr", "shapley"):
            with pytest.raises(ValueError) as jax_error:
                call(method, "jax")
            with pytest.raises(ValueError) as compiled_error:
                call(method, compiled_engine)
            assert str(compiled_error.value) == str(jax_error.value)
            assert "rows is too few" in str(compiled_error.value)
