"""The ``engine="blood"`` of ``borgonovo.analyze`` against JAX.

The compiled engine gets the bootstrap draws of the JAX engine, so every draw must
agree. The comparison tests need the compiled engine and are skipped without it.
"""

import importlib
import sys
import warnings
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _jax_draws import jax_draws

import jaxgsa
from jaxgsa import CategoricalSpec, Problem, borgonovo

try:
    _MISSING = not hasattr(importlib.import_module("jaxgsa._engines.blood"), "borgonovo")
except (ImportError, OSError):
    _MISSING = True
needs_blood = pytest.mark.skipif(_MISSING, reason="the compiled engine is not installed")

PROBLEM = Problem.from_dict({"a": (0.0, 1.0), "b": (0.0, 1.0), "c": (-1.0, 1.0)})


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 300):
    X = jnp.asarray(jaxgsa.sampling.monte_carlo(PROBLEM, n, seed=2))
    c = jnp.arange(1, 1 + int(np.prod(shape)))
    Y = 50 + X[:, 0, None] ** 2 * c + X[:, 1, None] * X[:, 2, None]
    return X.astype(dtype), Y.reshape(-1, *shape).astype(dtype)


def _run(problem, X, Y, engine: Literal["jax", "blood"], **kwargs: Any):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Not from the engines: two test processes share one compile cache.
        warnings.filterwarnings("ignore", message="Error (read|writ)ing persistent")
        r = borgonovo.analyze(problem, X, Y, engine=engine, verbose=False, **kwargs)
    assert isinstance(r, borgonovo.BorgonovoResult)
    return r, [str(w.message) for w in caught]


def _compare(problem, X, Y, **kwargs: Any) -> list[str]:
    """Assert equal results, draws and warnings, and return the warnings."""
    if kwargs.get("n_bootstrap"):
        kwargs = {"key": 0, "keep_replicates": True, **kwargs}
    ref, ref_warnings = _run(problem, X, Y, "jax", **kwargs)
    with jax_draws("borgonovo"):
        got, got_warnings = _run(problem, X, Y, "blood", **kwargs)
    assert got_warnings == ref_warnings
    assert got.invalid == ref.invalid
    pairs = {
        f: (getattr(ref, f), getattr(got, f)) for f in ("delta", "S1", "delta_conf", "S1_conf")
    }
    if ref.ci is not None:
        assert got.ci is not None and got.ci.replicates is not None
        assert ref.ci.replicates is not None
        pairs |= {f"{f} draws": (a, got.ci.replicates[f]) for f, a in ref.ci.replicates.items()}
    tol = 1e-10 if Y.dtype == jnp.float64 else 1e-4
    for name, (a, b) in pairs.items():
        assert (a is None) == (b is None), name
        if a is not None:
            assert (a.shape, a.dtype) == (b.shape, b.dtype), name
            np.testing.assert_allclose(b, a, atol=tol, rtol=0, err_msg=name)
    return ref_warnings


@needs_blood
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2), (3, 1)])
@pytest.mark.parametrize("n_bootstrap", [0, 20])
def test_same_result(dtype, shape, n_bootstrap):
    with jax.enable_x64(dtype == "float64"):
        assert not _compare(PROBLEM, *_data(shape, dtype), n_bootstrap=n_bootstrap)


@needs_blood
@pytest.mark.parametrize(
    "options",
    [
        {"n_classes": 7},
        {"grid_size": 251},
        {"bandwidth": 0.4},
        {"bias_correct": True},
        {"ci_method": "gaussian", "conf_level": 0.8},
    ],
    ids=lambda o: next(iter(o)),
)
def test_same_result_with_options(options):
    with jax.enable_x64(True):
        _compare(PROBLEM, *_data((2,)), n_bootstrap=20, **options)


@needs_blood
@pytest.mark.parametrize("options", [{}, {"degenerate_bandwidth": 0.5}])
def test_same_result_with_categorical_inputs_and_a_narrow_class(options):
    """The categorical inputs sit between the others, so the order matters."""
    problem = Problem.from_dict(
        {
            "a": (0.0, 1.0),
            "u": CategoricalSpec((0.6, 0.3, 0.1)),
            "b": (0.0, 1.0),
            "v": CategoricalSpec((0.5, 0.5)),
        }
    )
    with jax.enable_x64(True):
        X = jnp.asarray(jaxgsa.sampling.monte_carlo(problem, 400, seed=3))
        Y = jnp.where(X[:, 1] == 2, 3.0, X[:, 0] + X[:, 1]) + 0.3 * X[:, 2] * X[:, 3]
        Y = jnp.where((X[:, 1] == 2), 3.0 + 1e-9 * X[:, 0], Y)
        caught = _compare(problem, X, Y, n_bootstrap=20, **options)
        assert any("too narrow" in w for w in caught)


@needs_blood
def test_a_constant_output_and_a_constant_input_give_zero():
    with jax.enable_x64(True):
        X, Y = _data((3,))
        X = X.at[:, 1].set(0.5)
        Y = Y.at[:, 1].set(0.1)
        _compare(PROBLEM, X, Y, n_bootstrap=20)
        r, _ = _run(PROBLEM, X, Y, "blood")
        assert not np.asarray(r.delta)[1].any() and not np.asarray(r.S1)[:, 1].any()


@needs_blood
@pytest.mark.parametrize("policy", ["drop", "propagate"])
@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
@pytest.mark.parametrize("n_bootstrap", [0, 20])
def test_same_handling_of_invalid_outputs(policy, bad, n_bootstrap):
    with jax.enable_x64(True):
        X, Y = _data((3,))
        _compare(PROBLEM, X, Y.at[5, 1].set(bad), n_bootstrap=n_bootstrap, on_invalid=policy)


@needs_blood
@pytest.mark.parametrize(
    ("dtype", "scale"),
    [("float32", 2.0**-60), ("float32", 1e19), ("float32", 1e21), ("float64", 1e155)],
)
def test_very_large_and_small_outputs_keep_their_indices(dtype, scale):
    with jax.enable_x64(dtype == "float64"):
        X, Y = _data((2,), dtype)
        assert not _compare(PROBLEM, X, Y * scale, n_bootstrap=10)
        plain, _ = _run(PROBLEM, X, Y, "blood")
        large, _ = _run(PROBLEM, X, Y * scale, "blood")
        np.testing.assert_allclose(large.delta, plain.delta, atol=1e-4)


@needs_blood
def test_integer_outputs_agree():
    with jax.enable_x64(True):
        X, Y = _data((2,))
        _compare(PROBLEM, X, jnp.round(10 * Y).astype("int32"), n_bootstrap=10)


def test_the_engine_argument_is_checked(monkeypatch):
    X, Y = _data((), "float32")
    with pytest.raises(ValueError, match="engine"):
        borgonovo.analyze(PROBLEM, X, Y, engine="rust", verbose=False)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="slice_chunk_size"):
        borgonovo.analyze(PROBLEM, X, Y, engine="blood", slice_chunk_size=1, verbose=False)
    monkeypatch.setitem(sys.modules, "jaxgsa._engines.blood", None)
    with pytest.raises(ImportError, match=r"jaxgsa\.borgonovo.*no compiled engine"):
        borgonovo.analyze(PROBLEM, X, Y, engine="blood", verbose=False)
