"""The compiled engines of ``shapley.analyze`` against JAX.

A compiled engine gets the bootstrap draws of the JAX engine, so every draw must
agree. The comparison tests run once for each compiled engine, and skip a
missing one.
"""

import sys
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import jax_draws

import jaxgsa
from jaxgsa import shapley
from jaxgsa.problem import GaussianSpec

FIELDS = ("Sh", "S1", "ST")
PCE: dict[str, Any] = {"backend": "pce"}
HDMR: dict[str, Any] = {"backend": "hdmr"}


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 400, d: int = 3):
    rng = np.random.default_rng(0)
    X = rng.random((n, d))
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(3 * X[:, :1]) * c + X[:, 1:2] * X[:, -1:] + 0.1 * rng.normal(size=(n, 1)) + 5
    return jnp.asarray(X, dtype), jnp.asarray(Y.reshape(n, *shape), dtype)


def _compare(
    compiled_engine, X, Y, tol: float = 1e-9, problem=None, **kwargs: Any
) -> tuple[Any, list[str]]:
    """Assert equal results, draws and warnings; return the result and the warnings."""
    kwargs = {"n_bootstrap": 12, "key": 0, "keep_replicates": True, "verbose": False} | kwargs
    problem = problem or jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(X.shape[1])})
    results, messages = [], []
    for engine in ("jax", compiled_engine):
        with jax_draws("shapley"), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("ignore")
            warnings.simplefilter("always", jaxgsa.JaxgsaWarning)
            results.append(shapley.analyze(problem, X, Y, engine=engine, **kwargs))
        messages.append([str(w.message) for w in caught])
    ref, got = results
    assert messages[0] == messages[1]
    names = [*FIELDS, *(f"{f}_conf" for f in FIELDS)]
    pairs = {f: (getattr(ref, f), getattr(got, f)) for f in names}
    pairs |= {f"{f} draws": (a, got.ci.replicates[f]) for f, a in ref.ci.replicates.items()}
    for name, (a, b) in pairs.items():
        assert (a.shape, a.dtype) == (b.shape, b.dtype), name
        np.testing.assert_allclose(b, a, atol=tol, rtol=0, err_msg=name)
    return got, messages[0]


@pytest.mark.parametrize("backend", ["pce", "hdmr"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2)])
def test_same_result(compiled_engine, backend, dtype, shape):
    with jax.enable_x64(dtype == "float64"):
        tol = 1e-9 if dtype == "float64" else 1e-4
        got, _ = _compare(compiled_engine, *_data(shape, dtype), tol=tol, backend=backend)
    draws = np.asarray(got.ci.replicates["Sh"])
    np.testing.assert_allclose(draws.sum(axis=-1), 1, atol=1e-5)


@pytest.mark.parametrize(
    "options",
    [
        PCE | {"order": 1},
        PCE | {"order": 6},
        PCE | {"ridge": 1e-3},
        PCE | {"fit_ratio": 0.1},
        HDMR | {"order": 1},
        HDMR | {"n_intervals": 3},
        HDMR | {"ridge": 1e-2},
        HDMR | {"max_iter": 1},
        HDMR | {"include_correlative": True},
        HDMR | {"include_correlative": True, "order": 1},
        PCE | {"ci_method": "gaussian", "conf_level": 0.8},
    ],
    ids=str,
)
def test_same_result_with_options(compiled_engine, options):
    with jax.enable_x64(True):
        _compare(compiled_engine, *_data((2,), n=700), **options)


@pytest.mark.parametrize("options", [PCE, HDMR, HDMR | {"order": 1}], ids=str)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "case", ["integers", "uint8", "constant", "rare", "nan", "sizes", "repeats"]
)
def test_difficult_outputs_agree(compiled_engine, options, dtype, case):
    with jax.enable_x64(dtype == "float64"):
        X, Y = _data((4,), dtype)
        y = np.array(Y)
        if case in ("integers", "uint8"):
            y = np.round(3 * y).astype("int32" if case == "integers" else "uint8")
        elif case == "constant":
            y[:, 1] = 0.1
        elif case == "rare":
            y[:, 1] = 0
            y[:2, 1] = 1
        elif case == "nan":
            y[5, 1], y[7, 2] = np.nan, np.inf
        elif case == "sizes":
            y *= np.array([1e-12, 1.0, 1e12, 1e25 if dtype == "float32" else 1e200])
        else:
            X, y[200:] = X.at[200:].set(X[:200]), y[:200]
        tol = 1e-8 if dtype == "float64" else 5e-4
        _compare(compiled_engine, X, jnp.asarray(y), tol=tol, on_invalid="propagate", **options)


@pytest.mark.parametrize("order", [1, 2])
def test_an_infinite_value_of_an_unbounded_input_is_valid(compiled_engine, order):
    spec = GaussianSpec(mean=0.0, variance=1.0)
    problem = jaxgsa.Problem.from_dict({"a": spec, "b": spec})
    with jax.enable_x64(True):
        X = np.random.default_rng(0).normal(size=(300, 2))
        Y = X[:, 0] + X[:, 0] * X[:, 1]
        X[3, 1] = np.inf
        options = HDMR | {"order": order, "on_invalid": "propagate"}
        got, _ = _compare(compiled_engine, X, Y, tol=1e-7, problem=problem, **options)
    assert np.isfinite(got.Sh_conf).all()


@pytest.mark.parametrize("backend", ["pce", "hdmr"])
def test_dropped_rows_and_one_input(compiled_engine, backend):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        _compare(compiled_engine, X, Y.at[3, 0].set(jnp.nan), backend=backend, on_invalid="drop")
        _compare(compiled_engine, X[:, :1], Y, backend=backend)


def test_a_resample_that_needs_a_qr_agrees(compiled_engine):
    """Few distinct rows: the kernel refuses some resamples, and JAX fits them."""
    with jax.enable_x64(True):
        X, Y = _data((2,), n=30)
        _compare(compiled_engine, X, Y, tol=1e-6, fit_ratio=1.0, n_bootstrap=20)


@pytest.mark.parametrize("options", [PCE, HDMR], ids=str)
@pytest.mark.parametrize(("dtype", "outlier"), [("float32", 1e15), ("float64", 1e130)])
def test_one_very_large_value_leaves_the_other_resamples_alone(
    compiled_engine, options, dtype, outlier
):
    """A resample without that value must not take its scale: its squares would underflow."""
    with jax.enable_x64(dtype == "float64"):
        X, Y = _data((2,), dtype)
        Y = Y.at[7, 0].set(outlier)
        got, _ = _compare(
            compiled_engine, X, Y, tol=1e-9 if dtype == "float64" else 1e-4, **options
        )
        assert np.isfinite(got.ci.replicates["Sh"]).all()


@pytest.mark.parametrize("ridge", [None, 1e-3])
def test_a_large_offset_in_float32_keeps_its_digits(compiled_engine, ridge):
    with jax.enable_x64(True):
        X, Y = _data((2,), "float32")
        with jax_draws("shapley"):
            got, exact = (
                shapley.analyze(
                    jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)}),
                    X.astype(dtype),
                    (Y + jnp.float32(1e4)).astype(dtype),
                    ridge=ridge or 1e-8,
                    n_bootstrap=12,
                    key=0,
                    engine=engine,
                    keep_replicates=True,
                    verbose=False,
                )
                for engine, dtype in ((compiled_engine, "float32"), ("jax", "float64"))
            )
        for name in FIELDS:
            draws, want = (r.ci.replicates[name] for r in (got, exact))
            np.testing.assert_allclose(draws, want, atol=1e-5, rtol=0)


def test_a_correlated_problem_agrees(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        X = X.at[:, 1].set(0.6 * X[:, 0] + 0.4 * X[:, 1])
        problem = jaxgsa.Problem.from_dict(
            {f"x{i}": (0.0, 1.0) for i in range(3)},
            correlation=[[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 1.0]],
        )
        _compare(compiled_engine, X, Y, problem=problem, backend="hdmr", include_correlative=True)


@pytest.mark.verbose_output
@pytest.mark.parametrize("backend", ["pce", "hdmr"])
def test_the_summary_names_the_engine(compiled_engine, backend, capsys):
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    shapley.analyze(
        problem,
        *_data(dtype="float32"),
        backend=backend,
        order=1,
        n_bootstrap=3,
        key=0,
        engine=compiled_engine,
    )
    assert f"engine: {compiled_engine}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"n_bootstrap": 3, "key": 0, "batch_size": 50}, "batch_size"),
        (
            HDMR | {"n_bootstrap": 3, "key": 0, "slice_chunk_size": 1},
            "slice_chunk_size",
        ),
    ],
    ids=str,
)
def test_unsupported_calls_are_refused(engine_name, options, match):
    X, Y = _data(dtype="float32")
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    with pytest.raises(ValueError, match=match):
        shapley.analyze(problem, X, Y, engine=engine_name, verbose=False, **options)


def test_an_unknown_engine_is_refused():
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    options: dict[str, Any] = {"engine": "cuda"}
    with pytest.raises(ValueError, match="engine must be one of"):
        shapley.analyze(problem, *_data(dtype="float32"), verbose=False, **options)


@pytest.mark.parametrize("backend", ["pce", "hdmr"])
def test_a_fit_that_needs_batches_is_refused(compiled_engine, backend):
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    X, Y = _data(dtype="float32")
    before = jaxgsa._core.batching.get_memory_budget()
    try:
        jaxgsa.config.set_memory_budget(100_000, unit="b")
        with pytest.raises(
            ValueError, match=f"shapley.analyze: engine={compiled_engine!r} does not support"
        ):
            shapley.analyze(
                problem,
                X,
                Y,
                backend=backend,
                n_bootstrap=3,
                key=0,
                engine=compiled_engine,
                verbose=False,
            )
    finally:
        jaxgsa.config.set_memory_budget(before, unit="b")


def test_a_missing_module_is_reported(engine_name, monkeypatch):
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    with pytest.raises(ImportError):
        shapley.analyze(problem, *_data(dtype="float32"), n_bootstrap=3, key=0, engine=engine_name)


def _tiny_variance_data(n: int = 400, d: int = 3):
    """Data whose first output slice has a float32 variance below its tiny value."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 1.0, size=(n, d)).astype(np.float32)
    values = [np.float32(6.15e-13)]
    for _ in range(3):
        values.append(np.nextafter(values[-1], np.float32(1.0)))
    level = np.zeros(n, dtype=int)
    order = np.argsort(X[:, 0], kind="stable")
    level[order[276:337]], level[order[337:379]], level[order[379:]] = 1, 2, 3
    y = np.asarray(values, dtype=np.float32)[level]
    Y = np.stack([y, X[:, 0] + 2.0 * X[:, 1]], axis=1).astype(np.float32)
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(d)})
    return problem, jnp.asarray(X), jnp.asarray(Y)


def test_hdmr_bootstrap_uses_the_fit_dtype_for_zero_variance(compiled_engine):
    problem, X, Y = _tiny_variance_data()
    result = shapley.analyze(
        problem,
        X,
        Y,
        backend="hdmr",
        engine=compiled_engine,
        order=2,
        n_bootstrap=4,
        key=0,
        keep_replicates=True,
        verbose=False,
    )
    assert isinstance(result, shapley.ShapleyResult)
    assert np.isfinite(np.asarray(result.Sh)).all()
    assert result.ci is not None and result.ci.replicates is not None
    assert np.isfinite(np.asarray(result.Sh_conf)).all()
    assert np.isfinite(np.asarray(result.ci.replicates["Sh"])).all()


def test_a_verbose_call_does_not_build_chunk_notes(compiled_engine, monkeypatch):
    import jaxgsa.shapley._analyze as shapley_module

    def fail(*args, **kwargs):
        raise AssertionError("chunk notes built JAX arrays for a compiled engine")

    monkeypatch.setattr(shapley_module, "_chunk_notes", fail)
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    X, Y = _data(dtype="float32")
    with jax.enable_x64(False):
        result = shapley.analyze(
            problem, X, Y, backend="pce", engine=compiled_engine, verbose=True
        )
    assert isinstance(result, shapley.ShapleyResult)
    assert np.asarray(result.Sh).shape == (3,)
