"""DGSM's point variance on nearly constant outputs.

The point variance, the denominator of both bounds, was ``jnp.var``, which
centres on the rounded mean. For a nearly constant output that mean is off
by about the spread, so the variance was inflated and the upper bound fell
below the true total index, against the documented promise that ``ST_i`` is
never above it. In float32, ``Y = 1 + 1e-6 * x1`` at N = 256 (9 distinct
values, true ``ST_1 = 1``) gave a variance of 1.64e-13 against an exact
8.43e-14, and an upper bound of 0.62 against 1.20. The point also lay outside
its own bootstrap interval, because the bootstrap uses shifted raw moments
and was right. The point variance now takes two passes.

The exact references use ``Fraction`` arithmetic on the same float values.
"""

from __future__ import annotations

import warnings
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa import dgsm
from jaxgsa.benchmarks import ishigami
from jaxgsa.dgsm._core import draw_counts
from jaxgsa.problem import Problem
from jaxgsa.sampling import monte_carlo

D = 3
UNIT = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
# Poincare constant of U(0, 1).
C_UNIT = 1.0 / np.pi**2
X64 = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])

# (offset, spread) for Y = offset + spread * x1, true ST_1 = 1. At N = 256
# these leave 2 to 17 distinct values. The float32 rows are the ticket's.
NEAR = {
    False: [(1.0, 1e-6), (1000.0, 1e-3), (0.3, 3e-8)],
    True: [(1.0, 1e-15), (1000.0, 1e-12), (1.0, 3e-16)],
}


def _dtype(x64: bool) -> type[np.floating]:
    return np.float64 if x64 else np.float32


def _exact_variance(y: np.ndarray) -> float:
    values = [Fraction(float(v)) for v in y]
    mean = sum(values, Fraction(0)) / len(values)
    return float(sum(((v - mean) ** 2 for v in values), Fraction(0)) / len(values))


def _quiet(call):
    """Run ``call`` with the lower-bound marginal notice silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def _X(x64: bool) -> np.ndarray:
    return np.random.default_rng(0).uniform(0.0, 1.0, (256, D)).astype(_dtype(x64))


@X64
@pytest.mark.parametrize("case", range(3))
def test_given_path_variance_of_a_nearly_constant_output_is_exact(x64, case):
    offset, spread = NEAR[x64][case]
    dt = _dtype(x64)
    X = _X(x64)
    y = (offset + spread * X[:, 0].astype(np.float64)).astype(dt)
    assert 2 <= np.unique(y).size <= 20
    dfdx = np.zeros((256, D), dt)
    dfdx[:, 0] = spread
    exact = _exact_variance(y)
    rtol = 1e-6 if x64 else 1e-4
    with jax.enable_x64(x64):
        Xj, Yj, Jj = jnp.asarray(X), jnp.asarray(y), jnp.asarray(dfdx)
        res = _quiet(lambda: dgsm.analyze(UNIT, Xj, Y=Yj, dfdx=Jj, verbose=False))
        out = dgsm.indices(UNIT, Xj, Y=Yj, dfdx=Jj)
    for variance, upper, nu in (
        (res.variance, res.upper_bound, res.nu),
        (out.variance, out.upper_bound, out.nu),
    ):
        np.testing.assert_allclose(float(variance), exact, rtol=rtol)
        np.testing.assert_allclose(float(upper[0]), C_UNIT * float(nu[0]) / exact, rtol=rtol)


@X64
@pytest.mark.parametrize("case", range(3))
def test_fn_path_point_is_inside_its_bootstrap_interval(x64, case):
    offset, spread = NEAR[x64][case]
    with jax.enable_x64(x64):
        res = _quiet(
            lambda: dgsm.analyze(
                UNIT,
                jnp.asarray(_X(x64)),
                fn=lambda x: offset + spread * x[0],
                n_bootstrap=200,
                key=0,
                verbose=False,
            )
        )
    assert res.upper_bound_conf is not None
    upper = float(res.upper_bound[0])
    lo, hi = np.asarray(res.upper_bound_conf)[:, 0]
    assert lo <= upper <= hi
    if case < 2:
        # Enough distinct values for the bound to hold for the float output:
        # ST_1 = 1, the exact bound on these values is 1.18 to 1.22.
        assert upper >= 1.0 - 0.02


@X64
def test_a_variance_that_flushes_to_zero_is_nan_only_with_the_warning(x64):
    """As in test_rank_degenerate: four neighbouring float values, ordered by x1.

    The exact variance is about 2e-39 (float32) or 4e-309 (float64), which XLA
    on CPU flushes to 0. The bounds are then NaN, and the warning must name
    that slice. The second output is ordinary and stays finite.
    """
    dt = _dtype(x64)
    X = _X(x64)
    values = [dt(4.5e-139 if x64 else 6.15e-13)]
    for _ in range(3):
        values.append(np.nextafter(values[-1], dt(1.0)))
    level = np.zeros(256, dtype=int)
    order = np.argsort(X[:, 0], kind="stable")
    level[order[177:216]], level[order[216:243]], level[order[243:]] = 1, 2, 3
    Y = np.stack([np.asarray(values, dt)[level], X[:, 0] + 2.0 * X[:, 1]], axis=1)
    dfdx = np.zeros((256, 2, D), dt)
    dfdx[:, 0, 0] = values[1] - values[0]
    dfdx[:, 1, 0], dfdx[:, 1, 1] = 1.0, 2.0
    with jax.enable_x64(x64), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = dgsm.analyze(UNIT, jnp.asarray(X), Y=jnp.asarray(Y), dfdx=jnp.asarray(dfdx))
        out = dgsm.indices(UNIT, jnp.asarray(X), Y=jnp.asarray(Y), dfdx=jnp.asarray(dfdx))
    upper = np.asarray(res.upper_bound)
    assert np.all(np.isfinite(upper[1]))
    warned = [str(w.message) for w in caught if "zero variance" in str(w.message)]
    nan_slice = bool(np.all(np.isnan(upper[0])))
    assert nan_slice == bool(warned)
    if warned:
        assert len(warned) == 1 and "1/2" in warned[0] and "k=0" in warned[0]
    # indices gives the same NaN positions, with no warning of its own.
    np.testing.assert_array_equal(np.isnan(np.asarray(out.upper_bound)), np.isnan(upper))


@X64
@pytest.mark.parametrize("path", ["fn", "given"])
def test_ordinary_data_matches_the_plain_variance(x64, path):
    n = 512
    dt = _dtype(x64)
    X = np.asarray(monte_carlo(ishigami.PROBLEM, n_samples=n, seed=11), np.float64).astype(dt)
    rtol, atol = (1e-6, 1e-12) if x64 else (1e-4, 1e-7)

    def one(x):
        y = ishigami.evaluate(x[None, :])[0]
        return jnp.stack([y, 100.0 + 0.1 * y, x[0] * x[1]])

    def run(Xj, Y, standardize):
        if path == "fn":
            return _quiet(
                lambda: dgsm.analyze(
                    ishigami.PROBLEM, Xj, fn=one, standardize_outputs=standardize, verbose=False
                )
            )
        dfdx = jax.vmap(jax.jacfwd(one))(Xj)
        return _quiet(
            lambda: dgsm.analyze(
                ishigami.PROBLEM,
                Xj,
                Y=Y,
                dfdx=dfdx,
                standardize_outputs=standardize,
                verbose=False,
            )
        )

    with jax.enable_x64(x64):
        Xj = jnp.asarray(X)
        Y = jax.vmap(one)(Xj)
        raw = run(Xj, Y, False)
        std = run(Xj, Y, True)
    plain_var = np.asarray(Y, np.float64).var(axis=0)
    np.testing.assert_allclose(np.asarray(raw.variance), plain_var, rtol=rtol, atol=atol)
    # The bound with the plain variance as its denominator, as before. Ishigami
    # inputs are U(-pi, pi), so C = (2 pi)^2 / pi^2 = 4.
    nu = np.asarray(raw.nu, np.float64)
    upper = 4.0 * nu / plain_var[:, None]
    np.testing.assert_allclose(np.asarray(raw.upper_bound), upper, rtol=rtol, atol=atol)
    # Standardized: nu is divided by the same variance, the bound is unchanged.
    np.testing.assert_allclose(np.asarray(std.variance), 1.0, rtol=rtol)
    np.testing.assert_allclose(np.asarray(std.nu), nu / plain_var[:, None], rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(std.upper_bound), upper, rtol=rtol, atol=atol)


@X64
@pytest.mark.parametrize(
    ("values", "n"),
    [((0.0, 1.0), 40), ((0.0, 1.0), 1000), ((0.1, 0.3), 100), ((20.0, 21.0), 100)],
)
@pytest.mark.parametrize("extra", [0.0, 1e4], ids=["two_values", "one_large"])
def test_bootstrap_variance_of_rare_values(x64, values, n, extra):
    """A resample of equal outputs is NaN, and one without the peak keeps its digits.

    The shifted raw moments left round-off there, so bounds of 1e19 reached
    the interval with no warning.
    """
    n_boot = 200
    with jax.enable_x64(x64):
        y = np.full(n, values[0], dtype=_dtype(x64))
        y[[n // 2, n - 3]] = values[1]
        y[n // 3] += extra
        X = np.random.default_rng(3).random((n, D)).astype(y.dtype)
        jac = np.ones((n, D), dtype=y.dtype)
        res = _quiet(
            lambda: dgsm.analyze(
                UNIT,
                jnp.asarray(X),
                jnp.asarray(y),
                dfdx=jnp.asarray(jac),
                n_bootstrap=n_boot,
                key=0,
                keep_replicates=True,
                verbose=False,
            )
        )
        counts = np.asarray(draw_counts(jax.random.key(0), n_boot, n))
        assert res.ci is not None and res.ci.replicates is not None
        got = np.asarray(res.ci.replicates["upper_bound"])[:, 0]
    want = np.empty(n_boot)
    for b in range(n_boot):
        drawn = np.repeat(y.astype(np.float64), counts[b])
        want[b] = np.nan if np.ptp(drawn) == 0 else C_UNIT / np.var(drawn)
    assert np.isnan(want).any()
    np.testing.assert_allclose(got, want, rtol=1e-10 if x64 else 1e-4)
