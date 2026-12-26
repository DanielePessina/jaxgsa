"""Integer, boolean and very large outputs give the indices of ordinary floats."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa._core import moments

PROBLEM = jaxgsa.Problem.from_dict({name: (0.0, 1.0) for name in "abc"})
X = np.random.default_rng(0).random((400, 3))
KEY = jax.random.key(0)


def _model(x):
    return x[:, 0] + 2 * x[:, 1] ** 2 + x[:, 0] * x[:, 2]


METHODS = {
    "rank": (jaxgsa.rank, ("S1",), {}),
    "pawn": (jaxgsa.pawn, ("pawn",), {}),
    "hsic": (jaxgsa.hsic, ("R2", "p_values"), {"key": KEY, "n_perms": 20}),
    "ot": (jaxgsa.optimal_transport, ("ot", "advective", "diffusive", "S1"), {}),
    "pce": (jaxgsa.pce, ("S1", "ST"), {}),
    "hdmr": (jaxgsa.hdmr, ("S", "ST"), {}),
    "borgonovo": (jaxgsa.borgonovo, ("delta", "S1"), {}),
}


def _fields(name, Y, **kwargs):
    module, fields, options = METHODS[name]
    dtype = jnp.result_type(float)
    result = module.analyze(
        PROBLEM, jnp.asarray(X, dtype), Y, verbose=False, **{**options, **kwargs}
    )
    return result, [np.asarray(getattr(result, field)) for field in fields]


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
@pytest.mark.parametrize("name", METHODS)
def test_integer_and_boolean_outputs(name, x64):
    """T4: the same indices as the same values stored as floats."""
    with jax.enable_x64(x64):
        counts = np.round(50 * _model(X)).astype(np.int32)
        cases = [counts] if name == "borgonovo" else [counts, counts > 60]
        for Y in cases:
            got = _fields(name, jnp.asarray(Y))[1]
            expected = _fields(name, jnp.asarray(Y, jnp.result_type(float)))[1]
            for a, b in zip(got, expected, strict=True):
                assert np.isfinite(a).all()
                np.testing.assert_allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
@pytest.mark.parametrize("standardize", [False, True])
def test_morris_of_integer_outputs(standardize, x64):
    """T4: the step must stay a fraction."""
    with jax.enable_x64(x64):
        design = jaxgsa.morris.sample(PROBLEM, 32, seed=0, verbose=False)
        counts = np.round(50 * _model(np.asarray(design.samples))).astype(np.int32)
        got, expected = (
            jaxgsa.morris.analyze(design, Y, standardize_outputs=standardize, verbose=False)
            for Y in (jnp.asarray(counts), jnp.asarray(counts, jnp.result_type(float)))
        )
        for field in ("mu", "mu_star", "sigma"):
            np.testing.assert_allclose(getattr(got, field), getattr(expected, field), rtol=1e-5)
        assert float(jnp.min(got.mu_star)) > 0.0


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
@pytest.mark.parametrize("name", ["rank", "ot"])
def test_very_large_outputs(name, x64):
    """T4: the squares overflow, and the indices do not depend on the scale."""
    with jax.enable_x64(x64):
        dtype = jnp.result_type(float)
        Y = jnp.asarray(_model(X), dtype)
        big = Y * (1e155 if x64 else 1e21)
        options = {"n_bootstrap": 10, "key": KEY}
        (a, got), (b, expected) = (_fields(name, y, **options) for y in (big, Y))
        for x, y in zip(got, expected, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-5)
        np.testing.assert_allclose(a.S1_conf, b.S1_conf, atol=1e-5)


def _gradient(x):
    return np.stack([1 + x[:, 2], 4 * x[:, 1], x[:, 0]], axis=1)


def _given_data(module, *units, **options):
    def run(factor, dtype):
        Y = jnp.asarray(_model(X), dtype) * factor
        return module.analyze(PROBLEM, jnp.asarray(X, dtype), Y, verbose=False, **options)

    return run, units


def _design(module, *units, sample=None, **options):
    def run(factor, dtype):
        design = module.sample(PROBLEM, 32, seed=0, verbose=False, **(sample or {}))
        Y = jnp.asarray(_model(np.asarray(design.samples)), dtype) * factor
        return module.analyze(design, Y, verbose=False, **options)

    return run, units


def _dgsm(*units, autodiff=False, **options):
    def run(factor, dtype):
        x = jnp.asarray(X, dtype)
        if autodiff:
            fn = lambda row: factor * _model(row[None])[0]  # noqa: E731
            return jaxgsa.dgsm.analyze(PROBLEM, x, fn=fn, batch_size=150, verbose=False, **options)
        Y, dfdx = (factor * jnp.asarray(f(X), dtype) for f in (_model, _gradient))
        return jaxgsa.dgsm.analyze(PROBLEM, x, Y, dfdx=dfdx, verbose=False, **options)

    return run, units


BOOT = {"n_bootstrap": 8, "key": KEY}
# Method, then for each field the power of the output's unit it has.
LARGE = {
    "sobol": _design(jaxgsa.sobol, ("S1", 0), ("ST", 0), ("variance", 2)),
    "kucherenko": _design(jaxgsa.kucherenko, ("S1", 0), ("ST_conf", 0), ("variance", 2), **BOOT),
    "kucherenko-subsets": _design(
        jaxgsa.kucherenko, ("closed", 0), ("variance", 2), sample={"subsets": "all"}
    ),
    "morris": _design(
        jaxgsa.morris, ("mu", 1), ("mu_star", 1), ("sigma", 1), ("sigma_conf", 1), **BOOT
    ),
    "pce": _given_data(
        jaxgsa.pce,
        *(("S1", 0), ("S2_conf", 0), ("explained_variance", 0)),
        *(("coefficients", 1), ("rmse", 1), ("cv_rmse", 1)),
        **BOOT,
    ),
    "pce-batches": _given_data(jaxgsa.pce, ("ST", 0), ("cv_rmse", 1), batch_size=100),
    "shapley": _given_data(jaxgsa.shapley, ("Sh", 0), ("Sh_conf", 0), **BOOT),
    "ot-raw": _given_data(
        jaxgsa.optimal_transport,
        *(("ot", 0), ("S1", 0), ("ot_conf", 0)),
        **{"mode": "multivariate", "standardize_outputs": False, **BOOT},
    ),
    "vkoga": _given_data(
        jaxgsa.vkoga,
        *(("S_TC", 0), ("explained_variance", 0), ("rmse", 1), ("variance", 2)),
        **{"gamma": 1.0, "ridge": 1e-6, "key": KEY},
    ),
    "dgsm": _dgsm(("upper_bound", 0), ("mu", 1), ("nu", 2), ("nu_conf", 2), **BOOT),
    "dgsm-autodiff": _dgsm(
        *(("lower_bound", 0), ("upper_bound_conf", 0), ("mu", 1), ("variance", 2)),
        autodiff=True,
        **BOOT,
    ),
    "dgsm-standardized": _dgsm(
        ("mu", 0), ("nu", 0), ("mu_conf", 0), standardize_outputs=True, **BOOT
    ),
}


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
@pytest.mark.parametrize("name", LARGE)
def test_very_large_outputs_in_every_unit(name, x64):
    """T4: an index does not change, and a field with the unit of Y is scaled with it."""
    run, fields = LARGE[name]
    with jax.enable_x64(x64):
        dtype = jnp.result_type(float)
        # The square of the first factor fits the dtype, but a sum of squares does
        # not. The square of the second factor does not fit.
        factors = (2.0**510, 2.0**600) if x64 else (2.0**61, 2.0**80)
        expected = run(1.0, dtype)
        for factor in factors:
            got = run(factor, dtype)
            for field, power in fields:
                want = np.asarray(getattr(expected, field))
                for _ in range(power):
                    with np.errstate(over="ignore"):
                        want = want * want.dtype.type(factor)
                np.testing.assert_allclose(
                    getattr(got, field), want, rtol=1e-3, atol=1e-5, err_msg=field
                )


def test_surrogates_of_very_large_outputs_predict_and_aggregate():
    x = jnp.asarray(X, jnp.float32)
    Y = jnp.asarray(np.stack([_model(X), 3 * X[:, 0]], axis=1), jnp.float32)
    options = {"vkoga": {"key": KEY, "gamma": 1.0, "ridge": 1e-6}}
    for name in ("pce", "vkoga"):
        analyze = getattr(jaxgsa, name).analyze
        ordinary, large = (
            analyze(PROBLEM, x, Y * f, verbose=False, **options.get(name, {}))
            for f in (1.0, 2.0**80)
        )
        np.testing.assert_allclose(large.predict(x) / 2.0**80, ordinary.predict(x), atol=1e-3)
        if name == "pce":
            np.testing.assert_allclose(large.shapley().Sh, ordinary.shapley().Sh, atol=1e-5)
            np.testing.assert_allclose(large.aggregate().S1, ordinary.aggregate().S1, atol=1e-5)


def test_dgsm_when_only_a_later_batch_is_large():
    """The running sums take the scale of the largest batch so far."""
    x = np.sort(X, axis=0)
    fn = lambda row: jnp.exp(80 * row[0]) + row[1]  # noqa: E731
    row = jnp.asarray(x, jnp.float32)
    options = {"verbose": False, **BOOT}
    batches = jaxgsa.dgsm.analyze(PROBLEM, row, fn=fn, batch_size=50, **options)
    whole = jaxgsa.dgsm.analyze(PROBLEM, row, fn=fn, batch_size=400, **options)
    for field in ("mu", "upper_bound", "upper_bound_conf", "mu_conf"):
        got, want = (np.asarray(getattr(r, field)) for r in (batches, whole))
        assert np.isfinite(want).all()
        np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-30)
    assert float(whole.mu[1]) == pytest.approx(1.0)


def test_indices_of_very_large_outputs_under_jit():
    x = jnp.asarray(X, jnp.float32)
    Y = jnp.asarray(_model(X), jnp.float32)
    dfdx = jnp.asarray(_gradient(X), jnp.float32)
    calls = {
        "pce": lambda f: jaxgsa.pce.indices(PROBLEM, x, Y * f).S1,
        "shapley": lambda f: jaxgsa.shapley.indices(PROBLEM, x, Y * f).Sh,
        "dgsm": lambda f: jaxgsa.dgsm.indices(PROBLEM, x, Y=Y * f, dfdx=dfdx * f).upper_bound,
        "dgsm-autodiff": lambda f: (
            jaxgsa.dgsm.indices(PROBLEM, x, fn=lambda r: f * _model(r[None])[0]).upper_bound
        ),
    }
    for name, call in calls.items():
        got, want = jax.jit(call)(jnp.float32(2.0**80)), call(jnp.float32(1.0))
        np.testing.assert_allclose(got, want, atol=1e-4, err_msg=name)


def test_undo_scale_does_not_merge_two_divisions():
    x = jnp.asarray([[1.0, 2.0**60], [2.0, 2.0**61]], jnp.float32)
    scale = moments.overflow_scale(x)
    np.testing.assert_array_equal(scale, [1.0, 2.0**-80])
    square = jax.jit(lambda v, s: moments.undo_scale(jnp.sum((v * s) ** 2, axis=0), s, 2))
    np.testing.assert_allclose(square(x, scale), [5.0, 5.0 * 2.0**120], rtol=1e-6)


def test_shrink_large_leaves_ordinary_and_small_slices():
    Y = jnp.asarray([[1.0, 1e-30, 3e20], [1.4, 3e-30, 5e20]], jnp.float32)
    out = moments.shrink_large(Y)
    np.testing.assert_allclose(out[:, :2], Y[:, :2], rtol=1e-6)
    assert float(jnp.max(jnp.abs(out[:, 2]))) < 4.0
    grad = jax.grad(lambda y: moments.shrink_large(y)[1, 2])(Y)
    np.testing.assert_allclose(grad[1, 2], out[1, 2] / Y[1, 2], rtol=1e-6)


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
def test_vkoga_of_integer_inputs_and_outputs(x64):
    """T4: the same result as the same values stored as floats."""
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 50.0) for i in range(3)})
    x = np.round(50 * X).astype(np.int32)
    counts = np.round(50 * _model(X)).astype(np.int32)
    options = {"key": KEY, "gamma": 1.0, "ridge": 1e-4, "verbose": False}
    with jax.enable_x64(x64):
        dtype = jnp.result_type(float)
        for y in (counts, counts > 60):
            got = jaxgsa.vkoga.analyze(problem, jnp.asarray(x), jnp.asarray(y), **options)
            data = (jnp.asarray(a, dtype) for a in (x, y))
            expected = jaxgsa.vkoga.analyze(problem, *data, **options)
            assert got.S_TC.dtype == dtype
            np.testing.assert_allclose(got.S_TC, expected.S_TC, atol=1e-5)
            np.testing.assert_allclose(
                got.predict(jnp.asarray(x)), expected.predict(jnp.asarray(x)), atol=1e-3
            )
