"""The compiled engines of ``borgonovo.analyze`` against JAX.

A compiled engine gets the bootstrap draws of the JAX engine, so every draw must
agree. The comparison tests run once for each compiled engine, and skip a
missing one.
"""

import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import jax_draws, recorded_warnings

import jaxgsa
from jaxgsa import CategoricalSpec, Problem, borgonovo

PROBLEM = Problem.from_dict({"a": (0.0, 1.0), "b": (0.0, 1.0), "c": (-1.0, 1.0)})


def _data(shape: tuple[int, ...] = (), dtype: str = "float64", n: int = 300):
    X = jnp.asarray(jaxgsa.sampling.monte_carlo(PROBLEM, n, seed=2))
    c = jnp.arange(1, 1 + int(np.prod(shape)))
    Y = 50 + X[:, 0, None] ** 2 * c + X[:, 1, None] * X[:, 2, None]
    return X.astype(dtype), Y.reshape(-1, *shape).astype(dtype)


def _run(problem, X, Y, engine: Any, **kwargs: Any):
    with recorded_warnings() as caught:
        r = borgonovo.analyze(problem, X, Y, engine=engine, verbose=False, **kwargs)
    assert isinstance(r, borgonovo.BorgonovoResult)
    return r, [str(w.message) for w in caught]


def _compare(compiled_engine, problem, X, Y, **kwargs: Any) -> list[str]:
    """Assert equal results, draws and warnings, and return the warnings."""
    if kwargs.get("n_bootstrap"):
        kwargs = {"key": 0, "keep_replicates": True, **kwargs}
    ref, ref_warnings = _run(problem, X, Y, "jax", **kwargs)
    with jax_draws("borgonovo"):
        got, got_warnings = _run(problem, X, Y, compiled_engine, **kwargs)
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


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2), (3, 1)])
@pytest.mark.parametrize("n_bootstrap", [0, 20])
def test_same_result(compiled_engine, dtype, shape, n_bootstrap):
    with jax.enable_x64(dtype == "float64"):
        assert not _compare(
            compiled_engine, PROBLEM, *_data(shape, dtype), n_bootstrap=n_bootstrap
        )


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
def test_same_result_with_options(compiled_engine, options):
    with jax.enable_x64(True):
        _compare(compiled_engine, PROBLEM, *_data((2,)), n_bootstrap=20, **options)


@pytest.mark.parametrize("options", [{}, {"degenerate_bandwidth": 0.5}])
def test_same_result_with_categorical_inputs_and_a_narrow_class(compiled_engine, options):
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
        caught = _compare(compiled_engine, problem, X, Y, n_bootstrap=20, **options)
        assert any("too narrow" in w for w in caught)


def test_a_constant_output_and_a_constant_input_give_zero(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((3,))
        X = X.at[:, 1].set(0.5)
        Y = Y.at[:, 1].set(0.1)
        _compare(compiled_engine, PROBLEM, X, Y, n_bootstrap=20)
        r, _ = _run(PROBLEM, X, Y, compiled_engine)
        assert not np.asarray(r.delta)[1].any() and not np.asarray(r.S1)[:, 1].any()


@pytest.mark.parametrize("policy", ["drop", "propagate"])
@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
@pytest.mark.parametrize("n_bootstrap", [0, 20])
def test_same_handling_of_invalid_outputs(compiled_engine, policy, bad, n_bootstrap):
    with jax.enable_x64(True):
        X, Y = _data((3,))
        _compare(
            compiled_engine,
            PROBLEM,
            X,
            Y.at[5, 1].set(bad),
            n_bootstrap=n_bootstrap,
            on_invalid=policy,
        )


@pytest.mark.parametrize(
    ("dtype", "scale"),
    [("float32", 2.0**-60), ("float32", 1e19), ("float32", 1e21), ("float64", 1e155)],
)
def test_very_large_and_small_outputs_keep_their_indices(compiled_engine, dtype, scale):
    with jax.enable_x64(dtype == "float64"):
        X, Y = _data((2,), dtype)
        assert not _compare(compiled_engine, PROBLEM, X, Y * scale, n_bootstrap=10)
        plain, _ = _run(PROBLEM, X, Y, compiled_engine)
        large, _ = _run(PROBLEM, X, Y * scale, compiled_engine)
        np.testing.assert_allclose(large.delta, plain.delta, atol=1e-4)


def test_integer_outputs_agree(compiled_engine):
    with jax.enable_x64(True):
        X, Y = _data((2,))
        _compare(compiled_engine, PROBLEM, X, jnp.round(10 * Y).astype("int32"), n_bootstrap=10)


def test_the_engine_argument_is_checked(engine_name, monkeypatch):
    X, Y = _data((), "float32")
    with pytest.raises(ValueError, match="engine"):
        borgonovo.analyze(PROBLEM, X, Y, engine="cuda", verbose=False)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="slice_chunk_size"):
        borgonovo.analyze(PROBLEM, X, Y, engine=engine_name, slice_chunk_size=1, verbose=False)
    monkeypatch.setitem(sys.modules, f"jaxgsa._engines.{engine_name}", None)
    with pytest.raises(ImportError, match=r"jaxgsa\.borgonovo.*no compiled engine"):
        borgonovo.analyze(PROBLEM, X, Y, engine=engine_name, verbose=False)
