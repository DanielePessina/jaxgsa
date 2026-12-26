"""Shared checks on the model output ``Y``: real values, rows and outputs."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _blood_support import ENGINES

import jaxgsa
from jaxgsa._core.validation import _validate_output
from jaxgsa.problem import Problem

N = 64
PROBLEM = Problem.from_dict({"a": (0.0, 1.0), "b": (0.0, 1.0)})
X_GIVEN = jnp.asarray(np.random.default_rng(0).random((N, 2), dtype=np.float32))
Y_GIVEN = jnp.asarray(np.sin(2.0 * np.asarray(X_GIVEN[:, 0])) + np.asarray(X_GIVEN[:, 1]))


def _assert_bad(y, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _validate_output(y, None, None)


@pytest.mark.parametrize("shape", [(N, 0), (N, 0, 2), (N, 2, 0)])
def test_zero_output_axis_is_rejected(shape):
    _assert_bad(jnp.zeros(shape), "Y has no outputs")


@pytest.mark.parametrize("x64", [False, True])
def test_complex_output_is_rejected(x64):
    with jax.enable_x64(x64):
        dtype = jnp.complex128 if x64 else jnp.complex64
        _assert_bad(jnp.ones((N,), dtype=dtype), "indices are defined for real outputs")


def test_shared_validation_works_under_transforms():
    y = jnp.asarray(Y_GIVEN, dtype=jnp.float32)

    def check(v):
        return _validate_output(v, N, None)

    np.testing.assert_allclose(jax.jit(check)(y), y)
    assert jax.vmap(check)(y[None])[0].shape == y.shape
    assert jax.grad(lambda v: jnp.sum(check(v) ** 2))(y).shape == y.shape
    assert jax.jacfwd(lambda v: jnp.sum(check(v) ** 2))(y).shape == y.shape


def _designs():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sobol = jaxgsa.sobol.sample(
            PROBLEM, n_samples=32, calc_second_order=False, seed=0, verbose=False
        )
        efast = jaxgsa.efast.sample(PROBLEM, n_per_curve=17, M=2, seed=0, verbose=False)
        morris = jaxgsa.morris.sample(PROBLEM, n_trajectories=2, seed=0, verbose=False)
        kucherenko = jaxgsa.kucherenko.sample(PROBLEM, base_n=8, seed=0, verbose=False)
    return sobol, efast, morris, kucherenko


_DESIGNS = _designs()


def _calls(engine: Literal["jax", "blood"]):
    sobol, efast, morris, kucherenko = _DESIGNS
    kw: dict[str, Any] = {"verbose": False}
    out = [
        ("sobol", sobol.n_runs, lambda y: jaxgsa.sobol.analyze(sobol, y, engine=engine, **kw)),
        (
            "efast",
            efast.samples.shape[0],
            lambda y: jaxgsa.efast.analyze(efast, y, engine=engine, **kw),
        ),
        (
            "morris",
            morris.n_runs,
            lambda y: jaxgsa.morris.analyze(morris, y, engine=engine, **kw),
        ),
        (
            "kucherenko",
            kucherenko.samples.shape[0],
            lambda y: jaxgsa.kucherenko.analyze(kucherenko, y, **kw),
        ),
        (
            "hsic",
            N,
            lambda y: jaxgsa.hsic.analyze(
                PROBLEM, X_GIVEN, y, n_perms=2, key=0, engine=engine, **kw
            ),
        ),
        (
            "pce",
            N,
            lambda y: jaxgsa.pce.analyze(PROBLEM, X_GIVEN, y, order=2, engine=engine, **kw),
        ),
        (
            "hdmr",
            N,
            lambda y: jaxgsa.hdmr.analyze(
                PROBLEM, X_GIVEN, y, order=1, max_iter=3, engine=engine, **kw
            ),
        ),
        (
            "dgsm",
            N,
            lambda y: jaxgsa.dgsm.analyze(PROBLEM, X_GIVEN, y, dfdx=jnp.ones((N, 2)), **kw),
        ),
        (
            "pawn",
            N,
            lambda y: jaxgsa.pawn.analyze(PROBLEM, X_GIVEN, y, engine=engine, **kw),
        ),
        (
            "vkoga",
            N,
            lambda y: jaxgsa.vkoga.analyze(
                PROBLEM,
                X_GIVEN,
                y,
                max_centers=4,
                n_folds=2,
                n_outer=4,
                n_inner=4,
                n_variance=16,
                engine=engine,
                key=0,
                **kw,
            ),
        ),
        (
            "borgonovo",
            N,
            lambda y: jaxgsa.borgonovo.analyze(
                PROBLEM, X_GIVEN, y, grid_size=24, engine=engine, **kw
            ),
        ),
        (
            "optimal_transport",
            N,
            lambda y: jaxgsa.optimal_transport.analyze(
                PROBLEM, X_GIVEN, y, max_iter=50, engine=engine, **kw
            ),
        ),
        (
            "rank",
            N,
            lambda y: jaxgsa.rank.analyze(PROBLEM, X_GIVEN, y, engine=engine, **kw),
        ),
        (
            "shapley",
            N,
            lambda y: jaxgsa.shapley.analyze(
                PROBLEM, X_GIVEN, y, backend="pce", engine=engine, **kw
            ),
        ),
    ]
    return out


@pytest.mark.parametrize("engine", ENGINES)
def test_every_analyze_rejects_complex_and_empty_outputs(engine):
    for name, rows, call in _calls(engine):
        if name == "kucherenko" and engine == "blood":
            continue
        if name == "dgsm" and engine == "blood":
            continue
        with pytest.raises(ValueError, match="indices are defined for real outputs"):
            call(jnp.ones((rows,), dtype=jnp.complex64))
        with pytest.raises(ValueError, match="Y has no outputs"):
            call(jnp.ones((rows, 0)))
        with pytest.raises(ValueError, match="Y must have at least one row"):
            call(jnp.ones((0,)))


def _index_calls():
    sobol, efast, morris, _ = _DESIGNS
    out = [
        ("sobol", sobol.n_runs, lambda y: jaxgsa.sobol.indices(sobol, y)),
        ("efast", efast.samples.shape[0], lambda y: jaxgsa.efast.indices(efast, y)),
        ("morris", morris.n_runs, lambda y: jaxgsa.morris.indices(morris, y)),
        (
            "hsic",
            N,
            lambda y: jaxgsa.hsic.indices(PROBLEM, X_GIVEN, y, n_perms=2, key=0),
        ),
        ("pce", N, lambda y: jaxgsa.pce.indices(PROBLEM, X_GIVEN, y, order=2)),
        (
            "hdmr",
            N,
            lambda y: jaxgsa.hdmr.indices(PROBLEM, X_GIVEN, y, order=1, max_iter=3),
        ),
        (
            "dgsm",
            N,
            lambda y: jaxgsa.dgsm.indices(PROBLEM, X_GIVEN, y, dfdx=jnp.ones((N, 2))),
        ),
        ("pawn", N, lambda y: jaxgsa.pawn.indices(PROBLEM, X_GIVEN, y)),
        (
            "borgonovo",
            N,
            lambda y: jaxgsa.borgonovo.indices(PROBLEM, X_GIVEN, y, grid_size=24),
        ),
        (
            "optimal_transport",
            N,
            lambda y: jaxgsa.optimal_transport.indices(PROBLEM, X_GIVEN, y, max_iter=50),
        ),
        ("rank", N, lambda y: jaxgsa.rank.indices(PROBLEM, X_GIVEN, y)),
        (
            "shapley",
            N,
            lambda y: jaxgsa.shapley.indices(PROBLEM, X_GIVEN, y, backend="pce"),
        ),
    ]
    return out


def test_every_indices_rejects_complex_and_empty_outputs():
    for name, rows, call in _index_calls():
        with pytest.raises(ValueError, match="indices are defined for real outputs"):
            call(jnp.ones((rows,), dtype=jnp.complex64))
        with pytest.raises(ValueError, match="Y has no outputs"):
            call(jnp.ones((rows, 0)))
        with pytest.raises(ValueError, match="Y must have at least one row"):
            call(jnp.ones((0,)))
