"""Rank indices on nearly constant outputs, and bootstrap draws of constant subsamples.

Two bugs are covered:

* The kernel centred each output column on its rounded mean. For a nearly
  constant output that mean is off by about the spread, the lag product and
  the variance both carry the error squared, and their ratio goes to 1. In
  float32, ``Y = 1 + 1e-6 * x1`` at N = 256 (9 distinct values) gave an inert
  input an index of 0.45; exact arithmetic on the same float32 values gives
  -0.07. The centring now takes two passes.
* A subsample whose outputs are all equal has a NaN index. The plain mean of
  the subsample indices carried that NaN into every draw. A 0/1 output with
  two ones at N = 32 gave 600 of 600 NaN draws and a NaN interval, while the
  point estimate was finite. The mean now skips NaN subsamples, so only their
  own draws are NaN.

The exact references use ``Fraction`` arithmetic on the same float values.
"""

from __future__ import annotations

import warnings
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa import JaxgsaWarning, rank
from jaxgsa._core.validation import as_key
from jaxgsa.benchmarks import ishigami
from jaxgsa.problem import Problem
from jaxgsa.rank import RankResult
from jaxgsa.rank._analyze import _SUBSAMPLE_FRACTION
from jaxgsa.sampling import monte_carlo

D = 3
UNIT = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
X64 = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])

# (offset, spread) for Y = offset + spread * x1. The model ignores x2 and x3.
# At N = 256 these leave 2 to 19 distinct values. The float32 rows are the
# ticket's measurements.
NEAR = {
    False: [(0.1, 1e-7), (1.0, 1e-6), (1000.0, 1e-3), (0.3, 3e-8)],
    True: [(0.3, 3e-16), (1.0, 1e-15), (1000.0, 1e-12), (0.1, 3e-17)],
}


def _dtype(x64: bool) -> type[np.floating]:
    return np.float64 if x64 else np.float32


def _tolerances(x64: bool) -> tuple[float, float]:
    return (1e-6, 1e-9) if x64 else (1e-4, 1e-5)


def _analyze(X, Y, **kwargs) -> RankResult:
    """``rank.analyze`` on a regular ``Y``, narrowed to its result type."""
    r = rank.analyze(UNIT, X, Y, verbose=False, **kwargs)
    assert isinstance(r, RankResult)
    return r


def _exact_s1(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Eq. (20) of Gamboa et al. in exact arithmetic on the float values."""
    values = [Fraction(float(v)) for v in y]
    mean = sum(values, Fraction(0)) / len(values)
    centred = [v - mean for v in values]
    var = sum((c * c for c in centred), Fraction(0))
    out = []
    for d in range(X.shape[1]):
        s = [centred[i] for i in np.argsort(X[:, d], kind="stable")]
        lag = sum((a * b for a, b in zip(s, s[1:] + s[:1], strict=True)), Fraction(0))
        out.append(float(lag / var))
    return np.array(out)


def _near_data(x64: bool, offset: float, spread: float) -> tuple[np.ndarray, np.ndarray]:
    dt = _dtype(x64)
    X = np.random.default_rng(0).uniform(0.0, 1.0, (256, D)).astype(dt)
    y = (offset + spread * X[:, 0].astype(np.float64)).astype(dt)
    return X, y


# --- 05b: nearly constant outputs -------------------------------------------


@X64
@pytest.mark.parametrize("case", range(4))
def test_nearly_constant_output_matches_exact_arithmetic(x64, case):
    X, y = _near_data(x64, *NEAR[x64][case])
    assert 2 <= np.unique(y).size <= 20
    exact = _exact_s1(X, y)
    rtol, atol = _tolerances(x64)
    with jax.enable_x64(x64):
        Xj, yj = jnp.asarray(X), jnp.asarray(y)
        from_indices = np.asarray(rank.indices(UNIT, Xj, yj).S1)
        from_analyze = np.asarray(_analyze(Xj, yj).S1)
        from_jit = np.asarray(jax.jit(lambda a, b: rank.indices(UNIT, a, b).S1)(Xj, yj))
    for got in (from_indices, from_analyze, from_jit):
        np.testing.assert_allclose(got, exact, rtol=rtol, atol=atol)


@X64
def test_nearly_constant_columns_across_slice_chunks(x64):
    """Each column of a multi-output Y is centred on its own, in any chunk width."""
    cases = NEAR[x64]
    X, _ = _near_data(x64, *cases[0])
    dt = _dtype(x64)
    Y = np.stack([(c + s * X[:, 0].astype(np.float64)).astype(dt) for c, s in cases], axis=1)
    exact = np.stack([_exact_s1(X, Y[:, k]) for k in range(Y.shape[1])])
    rtol, atol = _tolerances(x64)
    with jax.enable_x64(x64):
        for width in (1, 3, None):
            got = np.asarray(_analyze(jnp.asarray(X), jnp.asarray(Y), slice_chunk_size=width).S1)
            np.testing.assert_allclose(got, exact, rtol=rtol, atol=atol)


@X64
def test_ordinary_data_matches_a_float64_reference(x64):
    n = 1024
    X = np.asarray(monte_carlo(ishigami.PROBLEM, n_samples=n, seed=3), np.float64)
    y = np.asarray(ishigami.evaluate(jnp.asarray(X)), np.float64)
    dt = _dtype(x64)
    X, y = X.astype(dt), y.astype(dt)
    Y = np.stack([y, 1000.0 + y, 0.01 * y], axis=1).astype(dt)
    rtol, atol = _tolerances(x64)
    expected = np.stack([_reference_s1(X, Y[:, k]) for k in range(Y.shape[1])])
    with jax.enable_x64(x64):
        got = np.asarray(rank.indices(ishigami.PROBLEM, jnp.asarray(X), jnp.asarray(Y)).S1)
    np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)


def _reference_s1(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Eq. (20) in float64 on the given values, centred in two passes."""
    c = y.astype(np.float64) - y.astype(np.float64).mean()
    c = c - c.mean()
    out = []
    for d in range(X.shape[1]):
        s = c[np.argsort(X[:, d], kind="stable")]
        out.append(np.mean(s * np.roll(s, -1)) / np.mean(c * c))
    return np.array(out)


def _flush_window_output(x64: bool) -> tuple[np.ndarray, np.ndarray]:
    """N = 256 rows and an output whose variance is below the smallest normal float.

    The output takes four neighbouring float values, in the order of x1, with
    counts 177, 39, 27 and 13. Its exact variance is about 2e-39 (float32) or
    4e-309 (float64). XLA on CPU flushes such a number to 0, so the two-pass
    variance is 0. ``jnp.var`` carries the error of the mean and stays above
    it (2.1e-38 in float32), so the exact zero scan alone does not flag it.
    """
    dt = _dtype(x64)
    X = np.random.default_rng(0).uniform(0.0, 1.0, (256, D)).astype(dt)
    values = [dt(4.5e-139 if x64 else 6.15e-13)]
    for _ in range(3):
        values.append(np.nextafter(values[-1], dt(1.0)))
    level = np.zeros(256, dtype=int)
    order = np.argsort(X[:, 0], kind="stable")
    level[order[177:216]], level[order[216:243]], level[order[243:]] = 1, 2, 3
    return X, np.asarray(values, dt)[level]


@X64
@pytest.mark.parametrize("policy", ["raise", "skip"])
def test_a_variance_that_flushes_to_zero_is_nan_only_with_the_warning(x64, policy):
    """The NaN of a flushed variance comes with the zero-variance warning.

    The second output is ordinary and must stay finite. Under "skip" the
    zero-variance scan is off, as for every method that uses prepare().
    """
    X, y = _flush_window_output(x64)
    Y = np.stack([y, X[:, 0] + 2.0 * X[:, 1]], axis=1)
    with jax.enable_x64(x64), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _analyze(jnp.asarray(X), jnp.asarray(Y), on_invalid=policy)
    s1 = np.asarray(res.S1)
    assert np.all(np.isfinite(s1[1]))
    warned = [str(w.message) for w in caught if "zero variance" in str(w.message)]
    if policy == "skip":
        assert warned == []
        return
    nan_slice = bool(np.all(np.isnan(s1[0])))
    # On a CPU that flushes, the slice is NaN; either way NaN and the warning
    # go together, and the warning names output 0 only.
    assert nan_slice == bool(warned)
    if warned:
        assert len(warned) == 1 and "1/2" in warned[0] and "k=0" in warned[0]


# --- 05h: constant subsamples in the bootstrap -------------------------------


def _subsample_rows(key: int, n_resamples: int, n: int) -> list[np.ndarray]:
    """The rows of each subsample, drawn as ``_subsample_estimates`` draws them."""
    m = min(max(int(_SUBSAMPLE_FRACTION * n), 2), n - 1)
    keys = jax.random.split(as_key(key, "rank"), n_resamples)
    return [np.asarray(jax.random.permutation(k, n)[:m]) for k in keys]


def _flag_data(x64: bool) -> tuple[np.ndarray, np.ndarray]:
    """N = 32, a 0/1 output with two ones (the ticket's reproduction)."""
    X = np.random.default_rng(1).uniform(0.0, 1.0, (32, D))
    flag = ((X[:, 0] > 0.8) & (X[:, 1] > 0.8)).astype(np.float64)
    assert int(flag.sum()) == 2
    dt = _dtype(x64)
    return X.astype(dt), flag.astype(dt)


@X64
@pytest.mark.parametrize("ci_method", ["quantile", "gaussian"])
def test_a_constant_subsample_makes_only_its_own_draws_nan(x64, ci_method):
    X, y = _flag_data(x64)
    n_boot = 200
    constant = np.array([np.unique(y[rows]).size == 1 for rows in _subsample_rows(0, n_boot, 32)])
    assert int(constant.sum()) > 0
    with jax.enable_x64(x64):
        res = _analyze(
            jnp.asarray(X),
            jnp.asarray(y),
            n_bootstrap=n_boot,
            key=0,
            keep_replicates=True,
            ci_method=ci_method,
        )
    assert res.ci is not None and res.ci.replicates is not None
    draws = np.asarray(res.ci.replicates["S1"])
    assert draws.shape == (n_boot, D)
    # NaN exactly in the constant subsamples' draws, for every input.
    np.testing.assert_array_equal(np.isnan(draws), np.repeat(constant[:, None], D, axis=1))
    assert int(np.isnan(draws).sum()) == D * int(constant.sum())
    assert np.all(np.isfinite(np.asarray(res.S1)))
    assert res.S1_conf is not None
    assert np.all(np.isfinite(np.asarray(res.S1_conf)))


@X64
def test_a_constant_output_still_gives_a_nan_interval(x64):
    dt = _dtype(x64)
    X = np.random.default_rng(2).uniform(0.0, 1.0, (40, D)).astype(dt)
    y = np.full(40, 0.3, dt)
    with jax.enable_x64(x64), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = _analyze(jnp.asarray(X), jnp.asarray(y), n_bootstrap=20, key=0)
    assert any(
        issubclass(w.category, JaxgsaWarning) and "zero variance" in str(w.message) for w in caught
    )
    assert np.all(np.isnan(np.asarray(res.S1)))
    assert res.S1_conf is not None
    assert np.all(np.isnan(np.asarray(res.S1_conf)))


def _written_out_interval(
    X: np.ndarray, y: np.ndarray, key: int, n_boot: int, level: float, ci_method: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The documented subsample interval, written out in float64.

    Returns the point estimate, the plain draws and the hull interval.
    """
    n = len(y)
    m = min(max(int(_SUBSAMPLE_FRACTION * n), 2), n - 1)
    point = _reference_s1(X, y)
    stacked = np.stack([_reference_s1(X[r], y[r]) for r in _subsample_rows(key, n_boot, n)])
    mean = np.nanmean(stacked, axis=0)
    spread = np.sqrt(m / (n - m)) * (stacked - mean)
    corrected_point = point - (mean - point) * (m / (n - m))
    plain, corrected = point + spread, corrected_point + spread
    alpha = (1.0 - level) / 2.0

    def endpoints(centre: np.ndarray, d: np.ndarray) -> np.ndarray:
        if ci_method == "quantile":
            return np.nanpercentile(d, [100 * alpha, 100 * (1 - alpha)], axis=0)
        z = float(jax.scipy.special.ndtri(1.0 - alpha))
        half = z * np.nanstd(d, axis=0, ddof=1)
        return np.stack([centre - half, centre + half])

    a, b = endpoints(point, plain), endpoints(corrected_point, corrected)
    return point, plain, np.stack([np.minimum(a[0], b[0]), np.maximum(a[1], b[1])])


@X64
@pytest.mark.parametrize("ci_method", ["quantile", "gaussian"])
def test_ordinary_data_interval_matches_the_written_out_estimator(x64, ci_method):
    n, n_boot = 500, 40
    X = np.asarray(monte_carlo(ishigami.PROBLEM, n_samples=n, seed=5), np.float64)
    y = np.asarray(ishigami.evaluate(jnp.asarray(X)), np.float64)
    dt = _dtype(x64)
    X, y = X.astype(dt), y.astype(dt)
    point, plain, hull = _written_out_interval(X, y, 7, n_boot, 0.95, ci_method)
    with jax.enable_x64(x64):
        res = rank.analyze(
            ishigami.PROBLEM,
            jnp.asarray(X),
            jnp.asarray(y),
            n_bootstrap=n_boot,
            key=7,
            ci_method=ci_method,
            keep_replicates=True,
            verbose=False,
        )
    assert isinstance(res, RankResult)
    assert res.ci is not None and res.ci.replicates is not None
    rtol, atol = _tolerances(x64)
    np.testing.assert_allclose(np.asarray(res.S1), point, rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(res.ci.replicates["S1"]), plain, rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(res.S1_conf), hull, rtol=rtol, atol=atol)
