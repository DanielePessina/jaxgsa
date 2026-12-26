"""The compiled engines of ``pce.analyze`` against JAX.

A compiled engine gets the bootstrap draws of the JAX engine, so every draw must
agree. The comparison tests run once for each compiled engine, and skip a
missing one.
"""

import re
import sys
import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import jax_draws, recorded_warnings

import jaxgsa
from jaxgsa import pce

PROBLEM = jaxgsa.Problem.from_dict({n: (0.0, 1.0) for n in "abc"})


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 300):
    X = np.random.default_rng(0).random((n, 3))
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(3 * X[:, :1]) * c + X[:, 1:2] * X[:, 2:] + 5
    return jnp.asarray(X, dtype), jnp.asarray(Y.reshape(n, *shape), dtype)


def _compare(
    compiled_engine, X, Y, tol: float | None = None, **kwargs: Any
) -> tuple[Any, list[str]]:
    """Assert equal results, draws and warnings; return the result and the warnings."""
    kwargs = {"n_bootstrap": 20, "key": 0, "keep_replicates": True, "verbose": False} | kwargs
    results, messages = [], []
    for engine in ("jax", compiled_engine):
        with jax_draws("pce"), recorded_warnings() as caught:
            results.append(pce.analyze(PROBLEM, X, Y, engine=engine, **kwargs))
        messages.append([str(w.message) for w in caught])
    ref, got = results
    # The share of a singular design is rounding error.
    a, b = ([re.sub(r"only \S+e-3\d", "only 0", m) for m in found] for found in messages)
    assert a == b
    pairs = {f: (getattr(ref, f), getattr(got, f)) for f in ("S1", "ST", "S1_conf", "S2_conf")}
    pairs["explained_variance"] = ref.explained_variance, got.explained_variance
    for name in ("coefficients", "rmse", "cv_rmse"):
        a, b = (np.asarray(getattr(r, name)) for r in results)
        np.testing.assert_allclose(b, a, rtol=1e-3, atol=1e-4 * np.nanmax(np.abs(Y), initial=1))
    pairs |= {f"{f} draws": (a, got.ci.replicates[f]) for f, a in ref.ci.replicates.items()}
    for name, (a, b) in pairs.items():
        assert (a.shape, a.dtype) == (b.shape, b.dtype), name
        limit = tol or (1e-4 if Y.dtype == jnp.float32 else 1e-10)
        np.testing.assert_allclose(b, a, atol=limit, rtol=0, err_msg=name)
    return got, messages[0]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2), (3, 1)])
def test_same_result(compiled_engine, dtype, shape):
    with jax.enable_x64(dtype == "float64"):
        assert not _compare(compiled_engine, *_data(shape, dtype))[1]


@pytest.mark.parametrize(
    ("n", "options"),
    [(300, {}), (300, {"ridge": 1e-3}), (300, {"order": 6}), (12, {"fit_ratio": 1.0})],
    ids=["default", "ridge", "order-6", "qr"],
)
@pytest.mark.parametrize("shape", [(), (4,)])
@pytest.mark.parametrize("offset", [0.0, 1e3, -1e5])
def test_a_large_offset_in_float32_keeps_its_digits(compiled_engine, n, options, shape, offset):
    """The refits lost the digits of the offset. A draw was wrong by 0.07 at an offset of 1e5.

    With 12 rows, JAX refits every resample by QR.
    """
    with jax.enable_x64(True):
        X, Y = _data(shape, "float32", n=n)
        Y = Y + jnp.float32(offset)
        kwargs: dict[str, Any] = {"n_bootstrap": 20, "key": 0, "keep_replicates": True} | options
        with jax_draws("pce"), warnings.catch_warnings():
            warnings.simplefilter("ignore", jaxgsa.JaxgsaWarning)
            exact, got = (
                pce.analyze(
                    PROBLEM, X.astype(d), Y.astype(d), engine=engine, verbose=False, **kwargs
                )
                for engine, d in (("jax", "float64"), (compiled_engine, "float32"))
            )
    for name in ("S1", "ST"):
        for a, b in (
            (getattr(exact, f"{name}_conf"), getattr(got, f"{name}_conf")),
            (exact.ci.replicates[name], got.ci.replicates[name]),
        ):
            # An order-6 fit in JAX has the same error of 8e-5 in float32.
            np.testing.assert_allclose(b, a, rtol=0, atol=1e-4, err_msg=name)


@pytest.mark.parametrize(
    "options",
    [
        {"order": 1},
        {"order": 6},
        {"ridge": 0.0},
        {"ridge": 1e-3},
        {"ci_method": "gaussian", "conf_level": 0.8},
    ],
    ids=str,
)
def test_same_result_with_options(compiled_engine, options):
    with jax.enable_x64(True):
        _compare(compiled_engine, *_data((2,)), **options)


def test_inputs_that_do_not_fill_their_bounds(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,), n=600)
        _compare(compiled_engine, 0.3 * X, Y, tol=1e-7, order=5)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_resamples_that_the_kernel_cannot_fit_are_fitted_by_qr(compiled_engine, dtype):
    """20 terms on 24 rows: most resamples hold fewer distinct rows than terms."""
    with jax.enable_x64(dtype == "float64"):
        X, Y = _data((), dtype, n=24)
        got, _ = _compare(
            compiled_engine, X, Y, tol=1e-2 if dtype == "float32" else 1e-6, fit_ratio=1.0
        )
        assert np.isfinite(got.ci.replicates["ST"]).all()


def test_a_singular_design(compiled_engine):
    """A two-level input at order 3: the ridge decides some directions."""
    with jax.enable_x64(True):
        X, Y = _data((2,))
        _compare(compiled_engine, X.at[:, 0].set(jnp.round(X[:, 0])), Y, tol=1e-6)


def test_a_constant_resample_is_nan(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,), n=60)
        Y = Y.at[:, 1].set(0.1).at[7, 1].set(0.3)
        got, messages = _compare(compiled_engine, X, Y, order=2)
        nan = np.isnan(got.ci.replicates["ST"])
        assert nan[:, 1].any() and not nan[:, 0].any()
        assert any("NaN" in m for m in messages)


@pytest.mark.parametrize("policy", ["drop", "propagate", "skip"])
def test_same_handling_of_invalid_outputs(compiled_engine, policy):
    with jax.enable_x64(True):
        X, Y = _data((3,))
        _compare(compiled_engine, X, Y.at[5, 1].set(jnp.nan), on_invalid=policy)


def test_a_fit_over_the_memory_budget_is_refused(compiled_engine):
    X, Y = _data((), "float32", n=2000)
    old = jaxgsa.config.get_memory_budget()
    jaxgsa.config.set_memory_budget(200_000, unit="b")
    try:
        with pytest.raises(ValueError, match="row batches"):
            pce.analyze(PROBLEM, X, Y, engine=compiled_engine, n_bootstrap=3, key=0, verbose=False)
    finally:
        jaxgsa.config.set_memory_budget(old)


@pytest.mark.parametrize(("dtype", "outlier"), [("float32", 1e15), ("float64", 1e130)])
def test_one_very_large_value_leaves_the_other_resamples_alone(compiled_engine, dtype, outlier):
    with jax.enable_x64(dtype == "float64"):
        X, Y = _data((2,), dtype)
        Y = Y.at[7, 0].set(outlier)
        got, _ = _compare(
            compiled_engine,
            X,
            Y,
            tol=1e-9 if dtype == "float64" else 1e-4,
            n_bootstrap=20,
        )
    assert np.isfinite(got.ci.replicates["S1"]).all()


def test_the_engine_argument_is_checked(engine_name, monkeypatch):
    X, Y = _data((), "float32")
    boot: dict[str, Any] = {"n_bootstrap": 3, "key": 0, "verbose": False}
    with pytest.raises(ValueError, match="engine"):
        pce.analyze(PROBLEM, X, Y, engine="cuda", **boot)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="batch_size"):
        pce.analyze(PROBLEM, X, Y, engine=engine_name, batch_size=50, **boot)
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
    with pytest.raises(ImportError, match=r"jaxgsa\.pce.*no compiled engine"):
        pce.analyze(PROBLEM, X, Y, engine=engine_name, **boot)
