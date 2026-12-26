"""HDMR indices for outputs with a very small variance, and for constant outputs.

The fit divided by ``max(Var(Y), 1e-30)``. For an output with ``Var(Y)`` below
1e-30 every index shrank by the factor ``Var(Y) / 1e-30``, and the only
warning said that the surrogate leaves most of the variance unexplained,
which was false. At N = 400, ``Y = 1e-17 * f`` gave ``S = [4e-5, 6e-5, 7e-8]``
where ``Y = f`` gives ``[0.396, 0.594, 0.0007]``, in both dtypes. The fit now
divides by the variance itself, computed in two passes, so ``Y`` and
``s * Y`` give the same indices.

The NaN of a zero-variance slice stays: an exactly constant slice, or one
whose variance is below the smallest normal float, which the CPU flushes to
0. Each comes with the zero-variance warning, except under
``on_invalid="skip"``.
"""

from __future__ import annotations

import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _engine_support import ENGINES

from jaxgsa import JaxgsaWarning, hdmr, shapley
from jaxgsa._core import moments
from jaxgsa.hdmr import HDMRResult
from jaxgsa.problem import Problem
from jaxgsa.shapley import ShapleyResult

D = 3
UNIT = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
ISHIGAMI = Problem.from_dict({f"x{i + 1}": (-np.pi, np.pi) for i in range(D)})
X64 = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
INDEX_FIELDS = ("Sa", "Sb", "S", "ST", "explained_variance")


def _dtype(x64: bool) -> type[np.floating]:
    return np.float64 if x64 else np.float32


def _tolerances(x64: bool) -> tuple[float, float]:
    return (1e-6, 1e-9) if x64 else (1e-4, 1e-5)


def _analyze(problem: Problem, X, Y, **kwargs) -> HDMRResult:
    """``hdmr.analyze`` on a regular ``Y``, narrowed to its result type."""
    r = hdmr.analyze(problem, X, Y, verbose=False, **kwargs)
    assert isinstance(r, HDMRResult)
    return r


def _reproduction(x64: bool) -> tuple[np.ndarray, np.ndarray]:
    """The ticket's data: N = 400, ``f = sin(2 pi x1) + 2 x2^2 + x1 x2``."""
    X = np.random.default_rng(0).uniform(0.0, 1.0, (400, D))
    f = np.sin(2 * np.pi * X[:, 0]) + 2.0 * X[:, 1] ** 2 + X[:, 0] * X[:, 1]
    return X.astype(_dtype(x64)), f


def _warnings_of(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(w.message) for w in caught if issubclass(w.category, JaxgsaWarning)]


# --- 05d: no absolute floor on Var(Y) ------------------------------------------


@X64
@pytest.mark.parametrize("scale", [1e-16, 1e-17, 2.0**-60, 2.0**60])
def test_scaled_output_gives_the_same_indices(x64, scale):
    """``s * f`` gives the indices of ``f``, and no warning.

    1e-16 and 1e-17 give ``Var`` of 1e-32 and 1e-34, below the old floor.
    At ``2**-60`` (``Var`` about 1e-36) the float32 fit also lost digits to
    float underflow before the fit scaled each output internally. ``2**60``
    is a large output.
    """
    X, f = _reproduction(x64)
    dt = _dtype(x64)
    rtol, atol = _tolerances(x64)
    with jax.enable_x64(x64):
        Xj = jnp.asarray(X)
        ref = _analyze(UNIT, Xj, jnp.asarray(f.astype(dt)), order=1)
        got, caught = _warnings_of(
            lambda: _analyze(UNIT, Xj, jnp.asarray((scale * f).astype(dt)), order=1)
        )
        ix = hdmr.indices(UNIT, Xj, jnp.asarray((scale * f).astype(dt)), order=1)
    assert caught == []
    for name in INDEX_FIELDS:
        np.testing.assert_allclose(
            np.asarray(getattr(got, name)), np.asarray(getattr(ref, name)), rtol=rtol, atol=atol
        )
    np.testing.assert_allclose(np.asarray(ix.S), np.asarray(ref.S), rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(ix.ST), np.asarray(ref.ST), rtol=rtol, atol=atol)


@X64
def test_shapley_hdmr_backend_gives_no_false_warning(x64):
    """Shapley kept its values at 1e-17 before; only the false warning goes."""
    X, f = _reproduction(x64)
    dt = _dtype(x64)
    rtol, atol = _tolerances(x64)
    with jax.enable_x64(x64):
        Xj = jnp.asarray(X)
        ref = shapley.analyze(UNIT, Xj, jnp.asarray(f.astype(dt)), backend="hdmr", verbose=False)
        got, caught = _warnings_of(
            lambda: shapley.analyze(
                UNIT, Xj, jnp.asarray((1e-17 * f).astype(dt)), backend="hdmr", verbose=False
            )
        )
    assert caught == []
    for name in ("Sh", "S1", "ST"):
        np.testing.assert_allclose(
            np.asarray(getattr(got, name)), np.asarray(getattr(ref, name)), rtol=rtol, atol=atol
        )


# (offset, spread, exponent) for Y = offset + spread * x1. The float values
# take only a few steps, so Y is a step function of x1. 2**exponent * (Y -
# offset) is the same step function at an ordinary scale: the subtraction is
# exact (Sterbenz) and the power of 2 is exact. Var(Y) is below 1e-30, where
# the old floor bit.
NEAR = {
    False: [(1e-10, 3e-17, 56)],
    True: [(0.3, 3e-16, 52), (0.3, 1e-15, 50)],
}


@X64
@pytest.mark.parametrize("case", [0, 1])
def test_nearly_constant_output_matches_the_same_steps_at_an_ordinary_scale(x64, case):
    if case >= len(NEAR[x64]):
        pytest.skip("one float32 case")
    offset, spread, exponent = NEAR[x64][case]
    dt = _dtype(x64)
    X = np.random.default_rng(1).uniform(0.0, 1.0, (400, D)).astype(dt)
    y = (offset + spread * X[:, 0].astype(np.float64)).astype(dt)
    assert 2 <= np.unique(y).size <= 30
    assert float(np.var(y.astype(np.float64))) < 1e-30
    steps = (y - dt(offset)) * dt(2.0**exponent)
    rtol, atol = _tolerances(x64)
    with jax.enable_x64(x64):
        Xj = jnp.asarray(X)
        got, caught = _warnings_of(lambda: _analyze(UNIT, Xj, jnp.asarray(y), order=1))
        ref = _analyze(UNIT, Xj, jnp.asarray(steps), order=1)
    assert not any("S.sum()" in m or "zero variance" in m for m in caught)
    for name in INDEX_FIELDS:
        np.testing.assert_allclose(
            np.asarray(getattr(got, name)), np.asarray(getattr(ref, name)), rtol=rtol, atol=atol
        )
    # Before the fix: S(x1) = 0.0077 for 0.3 + 3e-16 x1. It is now the share
    # the step function gives at an ordinary scale.
    assert float(np.asarray(got.S)[0]) > 0.5


# --- zero-variance slices: NaN with the warning ----------------------------------


@X64
@pytest.mark.parametrize("policy", ["raise", "skip"])
def test_constant_slice_is_nan_with_the_warning(x64, policy):
    X, f = _reproduction(x64)
    dt = _dtype(x64)
    Y = np.stack([f, np.full_like(f, 0.3)], axis=1).astype(dt)
    with jax.enable_x64(x64):
        res, caught = _warnings_of(
            lambda: _analyze(UNIT, jnp.asarray(X), jnp.asarray(Y), order=1, on_invalid=policy)
        )
    S = np.asarray(res.S)
    assert np.all(np.isfinite(S[0])) and np.all(np.isnan(S[1]))
    assert np.isnan(np.asarray(res.explained_variance)[1])
    warned = [m for m in caught if "zero variance" in m]
    if policy == "skip":
        assert warned == []
    else:
        assert len(warned) == 1 and "1/2" in warned[0] and "k=1" in warned[0]


def _flush_window_output(x64: bool) -> tuple[np.ndarray, np.ndarray]:
    """N = 400 rows and an output whose variance is below the smallest normal float.

    The output takes four neighbouring float values, in the order of x1. Its
    exact variance is about 2e-39 (float32) or 4e-309 (float64). XLA on CPU
    flushes such a number to 0, so the two-pass variance is 0. ``jnp.var``
    carries the error of the mean and stays above it, so the exact zero scan
    alone does not flag the slice.
    """
    dt = _dtype(x64)
    X = np.random.default_rng(0).uniform(0.0, 1.0, (400, D)).astype(dt)
    values = [dt(4.5e-139 if x64 else 6.15e-13)]
    for _ in range(3):
        values.append(np.nextafter(values[-1], dt(1.0)))
    level = np.zeros(400, dtype=int)
    order = np.argsort(X[:, 0], kind="stable")
    level[order[276:337]], level[order[337:379]], level[order[379:]] = 1, 2, 3
    return X, np.asarray(values, dt)[level]


@X64
@pytest.mark.parametrize("policy", ["raise", "skip"])
def test_a_variance_that_flushes_to_zero_is_nan_only_with_the_warning(x64, policy):
    """The NaN of a flushed variance comes with the zero-variance warning.

    Before the fix the slice gave finite indices (0 for every term, and an
    explained variance of 1) with no warning. The second output is ordinary
    and stays finite. Under "skip" the zero-variance scan is off.
    """
    X, y = _flush_window_output(x64)
    Y = np.stack([y, X[:, 0] + 2.0 * X[:, 1]], axis=1)
    with jax.enable_x64(x64):
        Yj = jnp.asarray(Y)
        flushed = bool(moments.variance(Yj[:, 0], axis=0) == 0)
        assert bool(jnp.var(Yj[:, 0]) > 0)
        res, caught = _warnings_of(
            lambda: _analyze(UNIT, jnp.asarray(X), Yj, order=1, on_invalid=policy)
        )
    S = np.asarray(res.S)
    assert np.all(np.isfinite(S[1]))
    # A CPU flushes; a device that keeps subnormals computes a variance.
    assert bool(np.all(np.isnan(S[0]))) == flushed
    warned = [m for m in caught if "zero variance" in m]
    if policy == "skip" or not flushed:
        assert warned == []
    else:
        assert len(warned) == 1 and "1/2" in warned[0] and "k=0" in warned[0]


# --- ordinary data: unchanged ----------------------------------------------------

# Recorded from the code before the fix (commit 936d0da), on the data of
# _ishigami_data. float32 order 2 is left out: its pair solve is ill-conditioned
# in float32 (the pair S differs from float64 by up to 0.04), so the recorded
# digits would be specific to one machine.
RECORDED = {
    (True, 2): {
        "ST": [0.5213398924902815, 0.3949128278154604, 0.2540693848105393],
        "S": [
            0.282330119032931,
            0.38412571058558487,
            0.004559669413131944,
            0.00014358764490927494,
            0.23886618581244115,
            0.010643529584966218,
        ],
        "explained_variance": 0.9216196033894811,
    },
    (True, 1): {
        "ST": [0.28233011903296235, 0.3841257105856488, 0.0045596694131215185],
        "explained_variance": 0.6715877458064056,
    },
    (False, 1): {
        "ST": [0.2823300063610077, 0.3841225206851959, 0.0045593371614813805],
        "explained_variance": 0.6715881824493408,
    },
}


def _ishigami_data(x64: bool) -> tuple[np.ndarray, np.ndarray]:
    X = np.random.default_rng(0).uniform(-np.pi, np.pi, (500, D))
    y = np.sin(X[:, 0]) + 7 * np.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * np.sin(X[:, 0])
    dt = _dtype(x64)
    return X.astype(dt), y.astype(dt)


@pytest.mark.parametrize(
    ("x64", "order", "offset"),
    [(True, 2, 0.0), (True, 1, 1000.0), (False, 1, 1000.0)],
    ids=["float64-order2", "float64-order1-offset", "float32-order1-offset"],
)
def test_ordinary_data_matches_the_values_before_the_fix(x64, order, offset):
    X, y = _ishigami_data(x64)
    rtol, _ = _tolerances(x64)
    with jax.enable_x64(x64):
        res = _analyze(ISHIGAMI, jnp.asarray(X), jnp.asarray(y + _dtype(x64)(offset)), order=order)
    for name, expected in RECORDED[(x64, order)].items():
        np.testing.assert_allclose(np.asarray(getattr(res, name)), expected, rtol=rtol, atol=1e-7)


@X64
def test_denominator_is_the_variance_of_the_output(x64):
    """``rmse**2 / (1 - explained_variance)`` is Var(Y), against float64 numpy.

    Three columns: an ordinary output, the same with an offset of 1000, and
    the same times 1e-17 (below the old floor).
    """
    X, y = _ishigami_data(x64)
    dt = _dtype(x64)
    Y = np.stack([y, y + dt(1000.0), (y.astype(np.float64) * 1e-17).astype(dt)], axis=1)
    with jax.enable_x64(x64):
        res = _analyze(ISHIGAMI, jnp.asarray(X), jnp.asarray(Y), order=1)
    rmse = np.asarray(res.rmse, np.float64)
    ev = np.asarray(res.explained_variance, np.float64)
    used = rmse**2 / (1.0 - ev)
    expected = np.var(Y.astype(np.float64), axis=0)
    np.testing.assert_allclose(used, expected, rtol=1e-6 if x64 else 1e-4)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_non_finite_input_gives_nan_indices(bad):
    """The value reaches the indices, as the ``propagate`` warning says."""
    X = np.random.default_rng(0).random((200, 2))
    Y = np.sin(3 * X[:, 0]) + X[:, 1]
    X[7, 1] = bad
    problem = Problem.from_dict({"x1": (0.0, 1.0), "x2": (0.0, 1.0)})
    with pytest.warns(JaxgsaWarning, match="non-finite"):
        result = hdmr.analyze(
            problem, jnp.asarray(X), jnp.asarray(Y), on_invalid="propagate", verbose=False
        )
    assert np.all(np.isnan(np.asarray(result.ST)))


@pytest.mark.parametrize("dtype", ["bool", "uint8", "int8", "uint16", "uint32", "int32"])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("x64", [False, True])
def test_integer_outputs_give_the_indices_of_the_same_floats(dtype, order, x64):
    """Unsigned differences wrap around below 0. A uint8 output gave ``S1 = 296``.

    The first value is the largest one, so each ``Y - Y[0]`` is 0 or negative.
    The int32 output uses most of the range of its dtype, so a difference overflows too.
    """
    X = np.random.default_rng(0).random((400, 3))
    y = np.round(20 * X[:, 0] + 10 * X[:, 1] * X[:, 2])
    order_of_rows = np.argsort(-y)
    X, y = X[order_of_rows], y[order_of_rows]
    if dtype == "bool":
        y = y > 12
    elif dtype == "int32":
        y = (y - 14) * 1.4e8
    problem = Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    kwargs: dict[str, Any] = {"n_bootstrap": 5, "key": jax.random.key(0), "verbose": False}
    with jax.enable_x64(x64), warnings.catch_warnings():
        warnings.simplefilter("ignore", JaxgsaWarning)
        X_j, exact = jnp.asarray(X, _dtype(x64)), jnp.asarray(y, _dtype(x64))
        outputs = (jnp.asarray(y.astype(dtype)), exact)
        got, ref = (hdmr.analyze(problem, X_j, Y, order=order, **kwargs) for Y in outputs)
        sh, sh_ref = (
            shapley.analyze(problem, X_j, Y, backend="hdmr", order=order, **kwargs)
            for Y in outputs
        )
        core = hdmr.indices(problem, X_j, outputs[0], order=order)
        core_ref = hdmr.indices(problem, X_j, exact, order=order)
    for a, b in [
        (got.S, ref.S),
        (got.ST_conf, ref.ST_conf),
        (sh.Sh, sh_ref.Sh),
        (sh.Sh_conf, sh_ref.Sh_conf),
        (jax.tree.leaves(core)[0], jax.tree.leaves(core_ref)[0]),
    ]:
        assert a.dtype == b.dtype
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 if x64 else 1e-4)


@pytest.mark.parametrize("dtype", ["uint8", "uint16"])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("x64", [False, True])
def test_unsigned_outputs_in_chunks_and_inside_jit(dtype, order, x64):
    """The row batches, the output chunks and a traced ``indices`` take the same conversion."""
    X = np.random.default_rng(0).random((400, 3))
    y = np.round(20 * X[:, 0] + 10 * X[:, 1] * X[:, 2])
    Y = np.stack([y, y.max() - y, np.round(y / 2)], axis=1)
    problem = Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    chunks: dict[str, Any] = {"batch_size": 150, "slice_chunk_size": 2}
    boot: dict[str, Any] = {"n_bootstrap": 3, "key": jax.random.key(0), "verbose": False}
    with jax.enable_x64(x64), warnings.catch_warnings():
        warnings.simplefilter("ignore", JaxgsaWarning)
        X_j = jnp.asarray(X, _dtype(x64))

        def run(Y_j):
            fit = hdmr.analyze(problem, X_j, Y_j, order=order, **chunks, **boot)
            sh = shapley.analyze(problem, X_j, Y_j, backend="hdmr", order=order, **chunks, **boot)
            hdmr_jit = jax.jit(lambda a: hdmr.indices(problem, X_j, a, order=order))(Y_j)
            sh_jit = jax.jit(
                lambda a: shapley.indices(problem, X_j, a, backend="hdmr", order=order)
            )(Y_j)
            return (fit.S, fit.S_conf, sh.Sh, sh.Sh_conf, hdmr_jit, sh_jit)

        got, ref = run(jnp.asarray(Y.astype(dtype))), run(jnp.asarray(Y, _dtype(x64)))
    atol = 1e-10 if x64 else 1e-4
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True):
        np.testing.assert_allclose(a, b, rtol=0, atol=atol)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("policy", ["propagate", "skip"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_input_nan_s1_s2_pairs_and_indices(engine, policy, bad):
    """Every index is NaN where S and ST are NaN, including S1 and the pair terms."""
    rng = np.random.default_rng(0)
    X = rng.random((80, 3))
    Y = np.sin(3 * X[:, 0]) + X[:, 1] + 0.2 * X[:, 2]
    X[7, 1] = bad
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = hdmr.analyze(
            UNIT,
            jnp.asarray(X),
            jnp.asarray(Y),
            order=2,
            max_iter=20,
            engine=engine,
            on_invalid=policy,
            verbose=False,
        )
        ind = hdmr.indices(UNIT, jnp.asarray(X), jnp.asarray(Y), order=2, max_iter=20)
    assert isinstance(result, HDMRResult)
    for value in (result.S1, result.S2, result.Sa, result.Sb, result.S, result.ST):
        assert np.isnan(np.asarray(value)).all()
    for value in ind:
        assert np.isnan(np.asarray(value)).all()


@pytest.mark.parametrize("engine", ENGINES)
def test_non_finite_input_bootstrap_s1_follows_s(engine):
    """In each bootstrap draw, S1 is NaN wherever S and ST are NaN."""
    rng = np.random.default_rng(0)
    X = rng.random((128, 3))
    Y = np.sin(3 * X[:, 0]) + X[:, 1] + 0.2 * X[:, 2]
    X[0, 1] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = hdmr.analyze(
            UNIT,
            jnp.asarray(X),
            jnp.asarray(Y),
            order=2,
            max_iter=20,
            n_bootstrap=8,
            key=0,
            keep_replicates=True,
            engine=engine,
            on_invalid="propagate",
            verbose=False,
        )
    assert isinstance(result, HDMRResult)
    assert np.isnan(np.asarray(result.S1)).all()
    assert result.ci is not None and result.ci.replicates is not None
    rep = result.ci.replicates
    Sa = np.asarray(rep["Sa"])
    S = np.asarray(rep["S"])
    ST = np.asarray(rep["ST"])
    missing = np.isnan(S[..., :D]) & np.isnan(ST)
    assert missing.any()
    assert np.isnan(Sa[..., :D][missing]).all()


@pytest.mark.parametrize("engine", ENGINES)
def test_non_finite_input_nan_shapley_hdmr(engine):
    """``shapley`` with the HDMR backend is NaN as well, for point and bootstrap draws."""
    rng = np.random.default_rng(0)
    X = rng.random((80, 3))
    Y = np.sin(3 * X[:, 0]) + X[:, 1] + 0.2 * X[:, 2]
    X[7, 1] = np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = shapley.analyze(
            UNIT,
            jnp.asarray(X),
            jnp.asarray(Y),
            backend="hdmr",
            order=2,
            max_iter=20,
            n_bootstrap=3,
            key=0,
            engine=engine,
            on_invalid="propagate",
            verbose=False,
        )
    assert isinstance(result, ShapleyResult)
    for value in (result.Sh, result.S1, result.ST):
        assert np.isnan(np.asarray(value)).all()
