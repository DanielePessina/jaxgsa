"""The ``engine="blood"`` of ``hdmr.analyze`` against JAX.

Both engines get the same bootstrap draws, so every draw must agree. The
comparison tests need the ``jaxgsa-blood`` package, which is not a dependency.
Without it they are skipped.
"""

import importlib
import sys
import warnings
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa import hdmr

try:
    _MISSING = not hasattr(importlib.import_module("jaxgsa_blood"), "hdmr")
except (ImportError, OSError):
    _MISSING = True
needs_blood = pytest.mark.skipif(_MISSING, reason="jaxgsa-blood is not installed")

FIELDS = ("Sa", "Sb", "S", "ST")


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 400, d: int = 3):
    rng = np.random.default_rng(0)
    X = rng.random((n, d))
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(3 * X[:, :1]) * c + X[:, 1:2] * X[:, -1:] + 0.1 * rng.normal(size=(n, 1)) + 5
    return jnp.asarray(X, dtype), jnp.asarray(Y.reshape(n, *shape), dtype)


def _compare(X, Y, tol: float = 1e-7, **kwargs: Any) -> tuple[Any, list[str]]:
    """Assert equal results, draws and warnings; return the result and the warnings."""
    kwargs = {"n_bootstrap": 10, "key": 0, "keep_replicates": True, "verbose": False} | kwargs
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(X.shape[1])})
    results, messages = [], []
    for engine in ("jax", "blood"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # Not from the engines: two test processes share one compile cache.
            warnings.filterwarnings("ignore", message="Error (read|writ)ing persistent")
            results.append(hdmr.analyze(problem, X, Y, engine=engine, **kwargs))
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


@needs_blood
@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2), (3, 1)])
def test_same_result(shape):
    with jax.enable_x64(True):
        _compare(*_data(shape))


@needs_blood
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
def test_same_result_with_options(options):
    with jax.enable_x64(True):
        _compare(*_data((2,), n=700), **options)


@needs_blood
@pytest.mark.parametrize("d", [2, 6])
def test_same_result_for_other_numbers_of_inputs(d):
    with jax.enable_x64(True):
        _compare(*_data((2,), n=800, d=d))


@needs_blood
def test_an_input_that_does_not_fill_its_bounds():
    with jax.enable_x64(True):
        X, Y = _data((2,), n=800, d=4)
        _compare(X.at[:, 0].set(0.5 + 0.01 * X[:, 0]), Y, tol=1e-6)


@needs_blood
def test_a_constant_resample_is_nan():
    with jax.enable_x64(True):
        X, Y = _data((2,))
        Y = Y.at[:, 1].set(0.1).at[7, 1].set(0.3)
        got, messages = _compare(X, Y)
        nan = np.isnan(got.ci.replicates["ST"])
        assert nan[:, 1].any() and not nan[:, 0].any()
        assert any("NaN" in m for m in messages)


@needs_blood
@pytest.mark.parametrize("policy", ["drop", "propagate", "skip"])
def test_same_handling_of_invalid_outputs(policy):
    with jax.enable_x64(True):
        X, Y = _data((3,))
        _compare(X, Y.at[5, 1].set(jnp.nan), on_invalid=policy)


@needs_blood
@pytest.mark.parametrize(("x", "y"), [("float32", "float64"), ("float64", "float32")])
def test_mixed_dtypes_agree(x, y):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        _compare(X.astype(x), Y.astype(y), tol=1e-4)


@needs_blood
def test_an_infinite_input_gives_nan_in_the_same_draws():
    """The input counts as bad in every resample, also in one without the infinite row."""
    with jax.enable_x64(True):
        X, Y = _data((2,))
        got, _ = _compare(X.at[5, 1].set(jnp.inf), Y, on_invalid="propagate")
        assert np.isnan(got.S).all()


@needs_blood
@pytest.mark.parametrize("x64", [False, True])
def test_float32_data_is_fitted_in_float64(x64, monkeypatch):
    """The Blood kernel must run, and its draws must be those of the float64 fit."""
    module, dtypes = importlib.import_module("jaxgsa_blood"), []

    def spy(B, *args, **kwargs):
        dtypes.append(B.dtype)
        return module.hdmr(B, *args, **kwargs)

    monkeypatch.setitem(sys.modules, "jaxgsa_blood", SimpleNamespace(JAXGSA_INTERFACE=1, hdmr=spy))
    with jax.enable_x64(x64):
        got, _ = _compare(*_data((2,), "float32"), tol=1e-6)
    assert dtypes == [np.float64]
    assert got.S.dtype == jnp.float32


@needs_blood
def test_a_resample_the_kernel_cannot_fit_is_fitted_by_jax(monkeypatch):
    """A stand-in kernel that always gives up must give the draws of the JAX engine."""

    def give_up(B, Y, rows, *, inputs, **_):
        shape = (len(rows), Y.shape[1], inputs * (inputs + 1) // 2)
        return np.full(shape, np.nan), np.full(shape, np.nan), np.zeros(len(rows), bool)

    monkeypatch.setitem(
        sys.modules, "jaxgsa_blood", SimpleNamespace(JAXGSA_INTERFACE=1, hdmr=give_up)
    )
    with jax.enable_x64(True):
        got, _ = _compare(*_data((3, 2)), n_bootstrap=3)
        assert np.isfinite(got.ci.replicates["ST"]).all()


@needs_blood
@pytest.mark.parametrize("case", ["few rows", "budget"])
def test_a_fit_the_kernel_does_not_serve_is_refused(case):
    problem = jaxgsa.Problem.from_dict({n: (0.0, 1.0) for n in "abc"})
    old = jaxgsa.config.get_memory_budget()
    with jax.enable_x64(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X, Y = _data((), "float64", 60 if case == "few rows" else 400)
        if case == "budget":
            jaxgsa.config.set_memory_budget(200_000, unit="b")
        try:
            with pytest.raises(ValueError, match="does not support this fit"):
                hdmr.analyze(problem, X, Y, engine="blood", n_bootstrap=3, key=0, verbose=False)
        finally:
            jaxgsa.config.set_memory_budget(old)


def test_the_engine_argument_is_checked(monkeypatch):
    problem = jaxgsa.Problem.from_dict({n: (0.0, 1.0) for n in "abc"})
    boot: dict[str, Any] = {"n_bootstrap": 3, "key": 0, "verbose": False}
    with jax.enable_x64(True):
        X, Y = _data()
        with pytest.raises(ValueError, match="engine"):
            hdmr.analyze(problem, X, Y, engine="rust", **boot)  # ty: ignore[invalid-argument-type]
        for option in ({"batch_size": 50}, {"slice_chunk_size": 1}, {"order": 1}):
            with pytest.raises(ValueError, match="engine='blood'"):
                hdmr.analyze(problem, X, Y, engine="blood", **boot, **option)
        with pytest.raises(ValueError, match="n_bootstrap"):
            hdmr.analyze(problem, X, Y, engine="blood", verbose=False)
        monkeypatch.setitem(sys.modules, "jaxgsa_blood", None)
        with pytest.raises(ImportError, match=r"jaxgsa\.hdmr.*jaxgsa-blood"):
            hdmr.analyze(problem, X, Y, engine="blood", **boot)
