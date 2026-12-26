"""Non-native byte order inputs, after a program for the same shape is warm."""

from __future__ import annotations

import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _engine_support import ENGINES

import jaxgsa
from jaxgsa._core import cpu
from jaxgsa._core.validation import to_device
from jaxgsa.problem import Problem

N = 64
PROBLEM = Problem.from_dict({"a": (0.0, 1.0), "b": (0.0, 1.0)})
RNG = np.random.default_rng(0)
X = RNG.random((N, 2))
Y = np.sin(2.0 * X[:, 0]) + X[:, 1]
DFDX = jnp.ones((N, 2))

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    SOBOL = jaxgsa.sobol.sample(
        PROBLEM, n_samples=32, calc_second_order=False, seed=0, verbose=False
    )
    EFAST = jaxgsa.efast.sample(PROBLEM, n_per_curve=17, M=2, seed=0, verbose=False)
    MORRIS = jaxgsa.morris.sample(PROBLEM, n_trajectories=2, seed=0, verbose=False)
    KUCHERENKO = jaxgsa.kucherenko.sample(PROBLEM, base_n=8, seed=0, verbose=False)


def _design_y(design) -> np.ndarray:
    return np.asarray(design.samples[:, 0]) + 0.5 * np.asarray(design.samples[:, 1])


Y_SOBOL = _design_y(SOBOL)
Y_EFAST = _design_y(EFAST)
Y_MORRIS = _design_y(MORRIS)
Y_KUCHERENKO = _design_y(KUCHERENKO)


def _fields(result):
    names = (
        "S1",
        "ST",
        "S2",
        "mu",
        "mu_star",
        "sigma",
        "Sh",
        "R2",
        "T",
        "p_values",
        "hsic_raw",
        "Sa",
        "Sb",
        "S",
        "nu",
        "upper_bound",
        "lower_bound",
        "variance",
        "pawn",
        "delta",
        "ot",
        "advective",
        "diffusive",
        "S_TC",
        "S_TU",
        "S_U",
        "S_C",
        "S_IU",
    )
    found = []
    for name in names:
        if hasattr(result, name):
            value = getattr(result, name)
            if value is not None:
                found.append(np.asarray(value))
    return found


def _assert_close(a, b) -> None:
    left = list(a) if isinstance(a, tuple) else _fields(a)
    right = list(b) if isinstance(b, tuple) else _fields(b)
    assert len(left) == len(right) and len(left) > 0
    for x, y in zip(left, right, strict=True):
        if x is None or y is None:
            assert x is None and y is None
            continue
        x, y = np.asarray(x), np.asarray(y)
        assert x.shape == y.shape
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12, equal_nan=True)


def _analyze_cases(engine: str):
    kw: dict[str, Any] = {"verbose": False, "engine": engine}
    cases = [
        (
            "sobol",
            None,
            Y_SOBOL,
            lambda x, y: jaxgsa.sobol.analyze(SOBOL, y, **kw),
        ),
        (
            "efast",
            None,
            Y_EFAST,
            lambda x, y: jaxgsa.efast.analyze(EFAST, y, **kw),
        ),
        (
            "morris",
            None,
            Y_MORRIS,
            lambda x, y: jaxgsa.morris.analyze(MORRIS, y, **kw),
        ),
        (
            "kucherenko",
            None,
            Y_KUCHERENKO,
            lambda x, y: jaxgsa.kucherenko.analyze(KUCHERENKO, y, verbose=False),
        ),
        (
            "hsic",
            X,
            Y,
            lambda x, y: jaxgsa.hsic.analyze(PROBLEM, x, y, n_perms=2, key=0, **kw),
        ),
        (
            "pce",
            X,
            Y,
            lambda x, y: jaxgsa.pce.analyze(PROBLEM, x, y, order=2, **kw),
        ),
        (
            "hdmr",
            X,
            Y,
            lambda x, y: jaxgsa.hdmr.analyze(PROBLEM, x, y, order=1, max_iter=3, **kw),
        ),
        (
            "dgsm",
            X,
            Y,
            lambda x, y: jaxgsa.dgsm.analyze(PROBLEM, x, y, dfdx=DFDX, verbose=False),
        ),
        (
            "pawn",
            X,
            Y,
            lambda x, y: jaxgsa.pawn.analyze(PROBLEM, x, y, n_classes=3, **kw),
        ),
        (
            "vkoga",
            X,
            Y,
            lambda x, y: jaxgsa.vkoga.analyze(
                PROBLEM,
                x,
                y,
                max_centers=4,
                n_folds=2,
                n_outer=4,
                n_inner=4,
                n_variance=16,
                key=0,
                **kw,
            ),
        ),
        (
            "borgonovo",
            X,
            Y,
            lambda x, y: jaxgsa.borgonovo.analyze(PROBLEM, x, y, grid_size=24, **kw),
        ),
        (
            "optimal_transport",
            X,
            Y,
            lambda x, y: jaxgsa.optimal_transport.analyze(PROBLEM, x, y, max_iter=50, **kw),
        ),
        (
            "rank",
            X,
            Y,
            lambda x, y: jaxgsa.rank.analyze(PROBLEM, x, y, **kw),
        ),
        (
            "shapley",
            X,
            Y,
            lambda x, y: jaxgsa.shapley.analyze(PROBLEM, x, y, backend="pce", **kw),
        ),
    ]
    return cases


@pytest.mark.parametrize("engine", ENGINES)
def test_every_analyze_handles_both_byte_orders(engine):
    with jax.enable_x64(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, x, y, call in _analyze_cases(engine):
            if engine == "rust" and name in ("kucherenko", "dgsm"):
                continue
            warm = call(x, y)
            for xv, yv in (
                (None if x is None else x.astype(">f8"), y),
                (x, y.astype(">f8")),
                (
                    None if x is None else x.astype(">f8"),
                    y.astype(">f8"),
                ),
            ):
                _assert_close(warm, call(xv, yv))


def _index_cases():
    return [
        ("sobol", None, Y_SOBOL, lambda x, y: jaxgsa.sobol.indices(SOBOL, y)),
        ("efast", None, Y_EFAST, lambda x, y: jaxgsa.efast.indices(EFAST, y)),
        ("morris", None, Y_MORRIS, lambda x, y: jaxgsa.morris.indices(MORRIS, y)),
        (
            "hsic",
            X,
            Y,
            lambda x, y: jaxgsa.hsic.indices(PROBLEM, x, y, n_perms=2, key=0),
        ),
        (
            "pce",
            X,
            Y,
            lambda x, y: jaxgsa.pce.indices(PROBLEM, x, y, order=2),
        ),
        (
            "hdmr",
            X,
            Y,
            lambda x, y: jaxgsa.hdmr.indices(PROBLEM, x, y, order=1, max_iter=3),
        ),
        (
            "dgsm",
            X,
            Y,
            lambda x, y: jaxgsa.dgsm.indices(PROBLEM, x, y, dfdx=DFDX),
        ),
        ("pawn", X, Y, lambda x, y: jaxgsa.pawn.indices(PROBLEM, x, y)),
        (
            "borgonovo",
            X,
            Y,
            lambda x, y: jaxgsa.borgonovo.indices(PROBLEM, x, y, grid_size=24),
        ),
        (
            "optimal_transport",
            X,
            Y,
            lambda x, y: jaxgsa.optimal_transport.indices(PROBLEM, x, y, max_iter=50),
        ),
        ("rank", X, Y, lambda x, y: jaxgsa.rank.indices(PROBLEM, x, y)),
        (
            "shapley",
            X,
            Y,
            lambda x, y: jaxgsa.shapley.indices(PROBLEM, x, y, backend="pce"),
        ),
    ]


def test_every_indices_handles_both_byte_orders():
    with jax.enable_x64(True), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, x, y, call in _index_cases():
            warm = call(x, y)
            for xv, yv in (
                (None if x is None else x.astype(">f8"), y),
                (x, y.astype(">f8")),
                (
                    None if x is None else x.astype(">f8"),
                    y.astype(">f8"),
                ),
            ):
                _assert_close(warm, call(xv, yv))


def test_native_byte_order_copies_no_ordinary_array():
    a = np.arange(6.0).reshape(2, 3)
    assert cpu.native(a) is a
    j = jnp.asarray(a)
    assert cpu.native(j) is j
    assert to_device(j) is j
    b = a.astype(">f8")
    c = cpu.native(b)
    assert c.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(c, a)


def test_predict_and_dfdx_handle_both_byte_orders():
    # NumPy input is the point of this test, and the signatures name JAX arrays.
    x: Any = X
    y: Any = Y
    with jax.enable_x64(True):
        fit: Any = jaxgsa.pce.analyze(PROBLEM, x, y, verbose=False)
        np.testing.assert_allclose(fit.predict(x.astype(">f8")), fit.predict(x), rtol=1e-10)
        dfdx: Any = np.stack([np.cos(X[:, d]) for d in range(X.shape[1])], axis=-1)
        want = jaxgsa.dgsm.analyze(PROBLEM, x, Y=y, dfdx=dfdx, verbose=False)
        got = jaxgsa.dgsm.analyze(PROBLEM, x, Y=y, dfdx=dfdx.astype(">f8"), verbose=False)
        np.testing.assert_allclose(got.nu, want.nu, rtol=1e-10)


def test_dgsm_refuses_complex_derivatives():
    x: Any = X
    y: Any = Y
    dfdx: Any = np.ones((*Y.shape, X.shape[1]), complex)
    with pytest.raises(ValueError, match="real outputs, got dfdx"):
        jaxgsa.dgsm.analyze(PROBLEM, x, Y=y, dfdx=dfdx, verbose=False)
