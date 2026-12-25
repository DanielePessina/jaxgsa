"""The Sobol bootstrap uses count-weighted moment forms of the estimators."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa._core.bootstrap import draw_rows, resample_keys
from jaxgsa.problem import Problem
from jaxgsa.sobol import _bootstrap, _chunking
from jaxgsa.sobol._analyze import _separate_output_values
from jaxgsa.sobol._bootstrap import _bootstrap_indices, _resample_kernel
from jaxgsa.sobol._chunking import resolve_bootstrap_widths
from jaxgsa.sobol._estimators import (
    ESTIMATORS,
    first_total_kernel,
    moment_form,
    requires_second_order_design,
    second_order_kernel,
)
from jaxgsa.sobol._result import SobolResult

N, D = 512, 3


def _data(seed: int = 0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=N)
    B = rng.normal(size=N)
    AB = 0.6 * A[:, None] + 0.5 * rng.normal(size=(N, D)) + 0.3 * B[:, None]
    BA = 0.6 * B[:, None] + 0.5 * rng.normal(size=(N, D)) + 0.3 * A[:, None]
    out = []
    for x in (A, B, AB, BA):
        out.append(jnp.asarray(x, dtype=jnp.result_type(float)))
    A, B, AB, BA = out
    # The bootstrap assumes standardized A and B, as analyze() provides.
    pooled = jnp.concatenate([A, B])
    mu, sd = pooled.mean(), pooled.std()
    return (A - mu) / sd, (AB - mu) / sd, (BA - mu) / sd, (B - mu) / sd


def _moment(estimator, second, counts, A, AB, BA, B):
    features, finalize = moment_form(estimator, second, D)
    F = features(A, AB, B, BA if second else None)
    cross = jnp.einsum("rn,nj,nk->rjk", counts, BA, AB) if second else None
    return finalize(counts @ F, cross, N)


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("second", [False, True])
def test_moment_form_matches_point_kernel_and_gather(estimator, second):
    if requires_second_order_design(estimator) and not second:
        pytest.skip("needs BA")
    A, AB, BA, B = _data()
    tol = 1e-8 if jax.config.jax_enable_x64 else 2e-4

    def point(a, ab, ba, b):
        if second:
            return second_order_kernel(estimator)(a, ab, ba, b)
        s1, st = first_total_kernel(estimator)(a, ab, b)
        return s1, st, None

    ones = jnp.ones((1, N), dtype=A.dtype)
    got = _moment(estimator, second, ones, A, AB, BA, B)
    want = point(A, AB, BA, B)
    for g, w in zip(got, want, strict=True):
        if w is None:
            assert g is None
        else:
            np.testing.assert_allclose(np.asarray(g[0]), np.asarray(w), rtol=tol, atol=tol)

    keys = resample_keys(jax.random.key(3), 4)
    rows = jax.vmap(lambda k: draw_rows(k, N))(keys)
    counts = jax.vmap(lambda r: jnp.bincount(r, length=N))(rows).astype(A.dtype)
    got = _moment(estimator, second, counts, A, AB, BA, B)
    for r in range(4):
        i = rows[r]
        want = point(A[i], AB[i], BA[i], B[i])
        for g, w in zip(got, want, strict=True):
            if w is not None:
                np.testing.assert_allclose(np.asarray(g[r]), np.asarray(w), rtol=tol, atol=tol)


@pytest.mark.parametrize("near_constant", [False, True])
def test_draws_do_not_depend_on_resample_chunk_width(near_constant):
    A, AB, BA, B = _data()
    args = (A[None], AB[None], BA[None], B[None], 1, "saltelli-jansen")
    keys = resample_keys(jax.random.key(1), 10)
    whole = _bootstrap_indices(keys, *args, near_constant=near_constant)
    parts = _bootstrap_indices(keys, *args, resample_chunk_size=3, near_constant=near_constant)
    for w, p in zip(whole[:3], parts[:3], strict=True):
        np.testing.assert_allclose(np.asarray(w), np.asarray(p), rtol=1e-5, atol=1e-6)
    if near_constant:
        assert whole[3] is not None and parts[3] is not None
        assert whole[3].shape == parts[3].shape == (1, 10)
    else:
        assert whole[3] is None and parts[3] is None


@pytest.mark.parametrize("n_bootstrap", [1000, 5000])
def test_resamples_do_not_narrow_the_slice_width(n_bootstrap):
    """One bootstrap call carries many output slices at the default budget.

    The kernel gathers no copy of the data per resample. A width of 1, as
    before, draws all the resamples again for every output slice.
    """
    cs, rs = resolve_bootstrap_widths(None, 100, n_bootstrap, 8192, 8, False, 8, "saltelli-jansen")
    assert cs == 100
    assert rs >= 128


@pytest.mark.parametrize("itemsize", [4, 8])
@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("n, d", [(256, 2), (8192, 8), (65536, 30)])
def test_resampler_memory_stays_near_the_budget(monkeypatch, n, d, second, estimator, itemsize):
    """The compiled resampler's temporary memory fits the budget it was sized for."""
    if requires_second_order_design(estimator) and not second:
        pytest.skip("needs a second-order design")
    budget = 2**30
    monkeypatch.setattr(_chunking, "get_memory_budget", lambda: budget)
    cs, rs = resolve_bootstrap_widths(None, 2000, 1000, n, d, second, itemsize, estimator)
    with jax.enable_x64(itemsize == 8):
        dtype = {4: jnp.float32, 8: jnp.float64}[itemsize]
        y, z = (jax.ShapeDtypeStruct((cs, n, *t), dtype) for t in ((), (d,)))
        keys = jax.eval_shape(lambda: resample_keys(jax.random.key(0), rs))
        kernel = _resample_kernel(estimator, second, d, True)
        stats = kernel.lower(keys, y, z, z if second else None, y).compile().memory_analysis()
    used = stats.temp_size_in_bytes + stats.argument_size_in_bytes + stats.output_size_in_bytes
    assert used <= 1.25 * budget


def test_inert_input_first_order_replicates_are_exactly_zero():
    problem = Problem.from_dict({"a": (0.0, 1.0), "b": (0.0, 1.0), "inert": (0.0, 1.0)})
    s = jaxgsa.sobol.sample(problem, base_n=256, calc_second_order=False, seed=0, verbose=False)
    Y = np.asarray(s.samples[:, 0] + s.samples[:, 1] ** 2, dtype=np.float32)
    r = jaxgsa.sobol.analyze(s, Y, n_bootstrap=20, key=0, keep_replicates=True, verbose=False)
    assert isinstance(r, SobolResult)
    assert r.ci is not None and r.ci.replicates is not None
    np.testing.assert_array_equal(np.asarray(r.ci.replicates["S1"])[..., 2], 0.0)


# ---------------------------------------------------------------------------
# Degenerate resamples: every drawn A and B output is one value
# ---------------------------------------------------------------------------

JANSEN_TOTAL = ("jansen", "saltelli-jansen")


def _joint_exceedance_design():
    """A failure indicator: 1 where x1 > 0.7 and x2 > 0.7, else 0.

    With ``base_n=32`` about 3 in 1000 resamples draw only base rows whose A
    and B outputs are both 0, while some AB outputs are 1. Before the fix
    their ``ST`` draws were about -2e8 (float32) and -2e16 (float64).
    """
    problem = Problem.from_dict({"x1": (0.0, 1.0), "x2": (0.0, 1.0), "x3": (0.0, 1.0)})
    s = jaxgsa.sobol.sample(problem, base_n=32, calc_second_order=False, seed=2, verbose=False)
    X = np.asarray(s.samples)
    Y = ((X[:, 0] > 0.7) & (X[:, 1] > 0.7)).astype(jnp.result_type(float))
    return s, Y


def _constant_resamples(s, Y, n_bootstrap: int, key: int) -> list[int]:
    """Resamples whose drawn A and B outputs are all one value, found by hand."""
    D = s.n_params
    grouped = Y[np.asarray(s.expanded_to_unique)].reshape(-1, D + 2)
    A, B = grouped[:, 0], grouped[:, -1]
    keys = resample_keys(jax.random.key(key), n_bootstrap)
    out = []
    for r in range(n_bootstrap):
        rows = np.asarray(draw_rows(keys[r], A.shape[0]))
        if np.unique(np.concatenate([A[rows], B[rows]])).size == 1:
            out.append(r)
    return out


@pytest.mark.filterwarnings("ignore:jaxgsa.sobol.analyze.*bootstrap draws were NaN")
@pytest.mark.parametrize("estimator", JANSEN_TOTAL)
def test_constant_resamples_give_nan_and_no_negative_total_order(estimator):
    s, Y = _joint_exceedance_design()
    r = jaxgsa.sobol.analyze(
        s, Y, estimator=estimator, n_bootstrap=1000, key=0, keep_replicates=True, verbose=False
    )
    assert isinstance(r, SobolResult)
    assert r.ci is not None and r.ci.replicates is not None
    ST = np.asarray(r.ci.replicates["ST"])
    constant = _constant_resamples(s, Y, 1000, 0)
    assert len(constant) == 3
    # NaN exactly on those resamples, for every input; no other draw is NaN.
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(ST).any(axis=1)), constant)
    assert np.isnan(ST[constant]).all()
    finite = ST[~np.isnan(ST)]
    assert (finite >= 0).all()
    assert finite.max() < 10.0
    # The normal-approximation interval was about +-1e7 (float32) before.
    g = jaxgsa.sobol.analyze(
        s, Y, estimator=estimator, n_bootstrap=1000, key=0, ci_method="gaussian", verbose=False
    )
    assert isinstance(g, SobolResult) and g.ST_conf is not None
    assert np.abs(np.asarray(g.ST_conf)).max() < 10.0


@pytest.mark.filterwarnings("ignore:jaxgsa.sobol.analyze.*bootstrap draws were NaN")
@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("seed", range(4))
def test_tied_output_draws_are_nan_or_in_range(estimator, seed):
    """Jansen ST draws are >= 0 or NaN; every estimator's draws are not absurd."""
    second = requires_second_order_design(estimator)
    problem = Problem.from_dict({"x1": (0.0, 1.0), "x2": (0.0, 1.0), "x3": (0.0, 1.0)})
    s = jaxgsa.sobol.sample(problem, base_n=16, calc_second_order=second, seed=seed, verbose=False)
    X = np.asarray(s.samples)
    Y = np.maximum(0.0, X[:, 0] + X[:, 1] - 1.4).astype(jnp.result_type(float))
    r = jaxgsa.sobol.analyze(
        s, Y, estimator=estimator, n_bootstrap=500, key=seed, keep_replicates=True, verbose=False
    )
    assert isinstance(r, SobolResult)
    assert r.ci is not None and r.ci.replicates is not None
    ST = np.asarray(r.ci.replicates["ST"])
    if estimator in JANSEN_TOTAL:
        assert (ST[~np.isnan(ST)] >= 0).all()
    assert np.nanmax(np.abs(ST)) < 1e3


def test_moment_inv_var_is_nan_for_a_constant_column():
    """The raw-moment variance of a constant 0.3 used to give -7.2e16 in float64."""
    features, finalize = moment_form("jansen", False, 2)
    rng = np.random.default_rng(0)
    dt = jnp.result_type(float)
    A = jnp.full(64, 0.3, dt)
    AB = jnp.asarray(rng.normal(size=(64, 2)), dt)
    keys = resample_keys(jax.random.key(0), 50)
    rows = jax.vmap(lambda k: draw_rows(k, 64))(keys)
    counts = jax.vmap(lambda r: jnp.bincount(r, length=64))(rows).astype(dt)
    counts = jnp.concatenate([jnp.ones((1, 64), dt), counts])
    S1, ST, _ = finalize(counts @ features(A, AB, A, None), None, 64)
    assert np.isnan(np.asarray(S1)).all()
    assert np.isnan(np.asarray(ST)).all()


def test_exact_test_finds_constant_draws_of_every_kind():
    from jaxgsa.sobol._estimators import _exact_zero, _test_blocks, _test_features

    dt = jnp.result_type(float)
    A = jnp.asarray([0.3, 0.3, 0.3, 0.7, -0.0, 0.0, jnp.nan, 0.3], dt)
    B = jnp.asarray([0.3, 0.3, 0.3, 0.7, 0.0, -0.0, jnp.nan, 0.30000001], dt)
    AB = jnp.stack([A, A + 1.0], axis=1)
    blocks = _test_blocks("jansen", False)
    T = _test_features(blocks, A, AB, B)
    assert T.shape == (8, 1 + 3)

    def flag(rows):
        counts = jnp.bincount(jnp.asarray(rows), length=8).astype(dt)[None]
        pooled = _exact_zero(blocks, counts @ T, 8, 2).pooled
        assert pooled is not None
        return bool(pooled[0])

    assert flag([0, 1, 2, 0, 1, 2, 0, 1])  # all 0.3
    assert flag([3] * 8)  # one row drawn eight times
    assert flag([4, 5, 4, 5, 4, 5, 4, 5])  # -0 and +0 are one value
    assert not flag([0, 1, 2, 3, 0, 1, 2, 0])  # 0.3 and 0.7
    assert not flag([6] * 8)  # NaN is not equal to itself
    if jax.config.jax_enable_x64:
        assert not flag([0, 7, 0, 7, 0, 7, 0, 7])  # B differs from A in the last bit


@pytest.mark.parametrize("n", [3, 5, 7, 49, 100, 1000])
def test_exact_test_compares_counts_not_means(n):
    """A constant draw of a value whose label digit is 1 is found, for any N.

    XLA compiles ``x / N`` as ``x * fl(1 / N)``, and ``49 * fl(1 / 49)`` is
    ``1 - 2**-53`` in float64. A test that read the digit means for exactly 1
    missed such a draw. The test now compares the counts with ``N``.
    """
    from jaxgsa.sobol._estimators import _exact_zero, _n_digits, _test_blocks

    dt = jnp.result_type(float)
    # Row 0 holds 0.3 (label 0), every other row 0.7 (label 1, digit 0 set).
    A = jnp.full(n, 0.7, dt).at[0].set(0.3)
    AB = jnp.stack([A, jnp.linspace(-1.0, 1.0, n, dtype=dt)], axis=1)
    features, finalize = moment_form("jansen", False, 2)
    blocks = _test_blocks("jansen", False)
    F = features(A, AB, A, None)
    counts = jnp.zeros((1, n), dt).at[0, 1].set(float(n))  # row 1, n times

    @jax.jit
    def run(c, f):
        sums = jnp.einsum("rn,np->rp", c, f, precision=jax.lax.Precision.HIGHEST)
        tests = sums[:, -(1 + _n_digits(n)) :]
        return _exact_zero(blocks, tests, n, 2).pooled, finalize(sums, None, n)

    pooled, (S1, ST, _) = run(counts, F)
    assert pooled is not None and bool(pooled[0])
    assert np.isnan(np.asarray(S1)).all() and np.isnan(np.asarray(ST)).all()


def test_bootstrap_refuses_counts_the_dtype_cannot_hold():
    from jaxgsa.sobol._estimators import check_exact_count

    check_exact_count(2**24, jnp.float32)
    check_exact_count(2**24 + 1, jnp.float64)
    with pytest.raises(ValueError, match="base_n <= 16777216 in float32"):
        check_exact_count(2**24 + 1, jnp.float32)
    check_exact_count(2**11, jnp.float16)
    with pytest.raises(ValueError, match="base_n <= 2048 in float16"):
        check_exact_count(2**11 + 1, jnp.float16)
    with pytest.raises(ValueError, match="base_n <= 256 in bfloat16"):
        check_exact_count(2**8 + 1, jnp.bfloat16)


def _exact_rule_draw(A, AB, BA, B, estimator):
    """The exact rule for one resample, read off the drawn outputs.

    Every comparison is exact equality of floats, so this is the exact-
    arithmetic rule: a variance is 0 when its values are all equal.
    """

    def constant(*xs):
        return np.unique(np.concatenate(xs)).size == 1

    D = AB.shape[1]
    first, total = np.ones(D, bool), np.ones(D, bool)
    for j in range(D):
        if estimator == "janon-monod":
            first[j], total[j] = not constant(B, AB[:, j]), not constant(A, AB[:, j])
        elif estimator == "martinez":
            first[j] = not (constant(B) or constant(AB[:, j]))
            total[j] = not (constant(A) or constant(AB[:, j]))
        elif estimator == "azzini-rosati":
            first[j] = total[j] = not (np.all(A == B) and np.all(BA[:, j] == AB[:, j]))
        else:
            first[j] = total[j] = not constant(A, B)
    S2 = None
    if BA is not None:
        pooled = not constant(A, B)
        S2 = pooled & first[:, None] & first[None, :] & ~np.eye(D, dtype=bool)
    return first, total, S2


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("second", [False, True])
def test_draws_are_nan_exactly_where_the_exact_rule_says(estimator, second):
    """Every draw, for every estimator, has NaN exactly where the exact rule does.

    The outputs are a 0/1 flag, so many resamples have an exact zero
    variance somewhere. Before the exact tests covered Janon-Monod and
    Martinez, their float32 draws read 1 where the rule says NaN.
    """
    if requires_second_order_design(estimator) and not second:
        pytest.skip("needs BA")
    problem = Problem.from_dict({"x1": (0.0, 1.0), "x2": (0.0, 1.0), "x3": (0.0, 1.0)})
    s = jaxgsa.sobol.sample(problem, base_n=16, calc_second_order=second, seed=24, verbose=False)
    X = np.asarray(s.samples)
    Y = jnp.asarray((X[:, 0] > 0.8) & (X[:, 1] > 0.8), dtype=jnp.result_type(float))
    # The standardized blocks, as the bootstrap reads them.
    A, AB, BA, B = _separate_output_values(s.expand_outputs(Y), 3, second)
    keys = resample_keys(jax.random.key(0), 200)
    rows = jax.vmap(lambda k: draw_rows(k, 16))(keys)
    counts = jax.vmap(lambda r: jnp.bincount(r, length=16))(rows).astype(A.dtype)
    features, finalize = moment_form(estimator, second, 3)
    sums = counts @ features(A, AB, B, BA)
    cross = jnp.einsum("rn,nj,nk->rjk", counts, BA, AB) if second else None
    S1_d, ST_d, S2_d = finalize(sums, cross, 16)
    S1, ST = np.asarray(S1_d), np.asarray(ST_d)
    S2 = None if S2_d is None else np.asarray(S2_d)
    a, ab, b = np.asarray(A), np.asarray(AB), np.asarray(B)
    ba = None if BA is None else np.asarray(BA)
    n_undefined = 0
    for r in range(200):
        i = np.asarray(rows[r])
        first, total, s2 = _exact_rule_draw(
            a[i], ab[i], None if ba is None else ba[i], b[i], estimator
        )
        n_undefined += int((~first).sum() + (~total).sum())
        np.testing.assert_array_equal(np.isnan(S1[r]), ~first)
        np.testing.assert_array_equal(np.isnan(ST[r]), ~total)
        if s2 is not None:
            assert S2 is not None
            off = ~np.eye(3, dtype=bool)
            np.testing.assert_array_equal(np.isnan(S2[r])[off], ~s2[off])
    assert n_undefined > 0


@pytest.mark.parametrize("estimator", ["janon-monod", "martinez"])
def test_pair_ratios_are_nan_for_a_variance_that_is_not_positive(estimator):
    from jaxgsa.sobol._estimators import _moment_correlation, _moment_paired_ratio

    ratio = _moment_paired_ratio if estimator == "janon-monod" else _moment_correlation
    dt = jnp.result_type(float)
    mu = jnp.asarray([0.3, 0.3, 0.3], dt)
    mv = jnp.asarray([0.3, 0.5, 0.3], dt)
    # Second moments one rounding step below and above the squared means,
    # and one pair where both variances are negative.
    mu2 = jnp.asarray([0.09 - 1e-6, 0.09 + 1.0, 0.09 - 1e-6], dt)
    mv2 = jnp.asarray([0.09 + 1.0, 0.25 + 1.0, 0.09 - 1e-6], dt)
    muv = jnp.asarray([0.09, 0.15, 0.09], dt)
    out = np.asarray(ratio(mu, mv, muv, mu2, mv2, jnp.zeros(3, bool)))
    if estimator == "martinez":
        assert np.isnan(out[0]) and np.isnan(out[2]) and np.isfinite(out[1])
    else:
        assert np.isnan(out[2]) and np.isfinite(out[1])


def _hard_outputs(n: int, d: int, second: bool) -> np.ndarray:
    """Outputs, one per column, with many constant or nearly constant resamples."""
    rng = np.random.default_rng(5)
    rows = n * (2 * d + 2 if second else d + 2)
    group = np.repeat(np.arange(n), rows // n)
    rare = (group == 3).astype(float)  # missed by about 37% of the resamples
    one_row = np.zeros(rows)
    one_row[7] = 1.0
    noise = rng.normal(size=rows)
    columns = [
        rare,
        one_row,
        0.1 + 0.2 * rare,
        1e6 * rare + 0.3,
        rare + 1e-3 * noise,
        rare + 1e-7 * noise,
        np.full(rows, 0.3),
        noise,
    ]
    return np.stack(columns, axis=1)


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("n", [8, 49, 1024])
def test_the_exact_test_runs_whenever_it_matters(monkeypatch, n, second, estimator, x64):
    """Skipping the exact columns behind the cheap test changes no NaN and no draw.

    Each output is analyzed alone, so one hard output cannot make the exact
    test run for the others.
    """
    if requires_second_order_design(estimator) and not second:
        pytest.skip("needs a second-order design")
    d = 3
    with jax.enable_x64(x64):
        keys = resample_keys(jax.random.key(0), 200)
        for column in _hard_outputs(n, d, second).T:
            blocks = _separate_output_values(jnp.asarray(column), d, second)
            A, AB, BA, B = (None if x is None else x[None] for x in blocks)
            assert A is not None and AB is not None and B is not None

            def draws(A=A, AB=AB, BA=BA, B=B):
                return _bootstrap_indices(keys, A, AB, BA, B, 1, estimator, near_constant=False)

            got = draws()
            with monkeypatch.context() as m:
                m.setattr(_bootstrap, "constant_draw_tolerance", lambda n, dtype: 1.0)
                want = draws()
            for g, w in zip(got[:3], want[:3], strict=True):
                if w is None:
                    assert g is None
                    continue
                g, w = np.asarray(g), np.asarray(w)
                np.testing.assert_array_equal(np.isnan(g), np.isnan(w))
                # Draws of the noisy columns divide by a small variance, so the
                # rounding of the sums shows. The very large ones are round-off.
                ordinary = np.abs(w) < 10
                np.testing.assert_allclose(g[ordinary], w[ordinary], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("estimator", ["saltelli-jansen", "martinez"])
def test_an_ordinary_output_skips_the_exact_test(monkeypatch, estimator):
    """An ordinary output next to a constant one pays for the moment columns only."""
    A, AB, BA, B = (jnp.stack([x, jnp.zeros_like(x)]) for x in _data())
    asked = []
    real = _bootstrap._resample_kernel

    def recording(estimator, second, n_params, exact_test):
        kernel = real(estimator, second, n_params, exact_test)

        def call(*args):
            asked.append(exact_test)
            return kernel(*args)

        return call

    monkeypatch.setattr(_bootstrap, "_resample_kernel", recording)
    keys = resample_keys(jax.random.key(1), 50)
    _bootstrap_indices(keys, A, AB, BA, B, 2, estimator, near_constant=False)
    assert asked == [False]


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("second_order", [False, True])
@pytest.mark.parametrize("estimator", ["saltelli-jansen", "janon-monod"])
def test_one_program_gives_what_the_separate_programs_give(
    x64, second_order, estimator, monkeypatch
):
    """The first output is constant in most resamples, which needs the exact test.

    The fused program covers all resamples at once. With little memory the resamples
    run in blocks, one program per step.
    """
    from jaxgsa.sobol import _analyze

    used = []
    for name in ("_bootstrap_chunk", "_bootstrap_chunk_in_blocks"):
        real = getattr(_analyze, name)
        monkeypatch.setattr(
            _analyze,
            name,
            lambda *a, real=real, name=name, **k: used.append(name) or real(*a, **k),
        )
    with jax.enable_x64(x64):
        problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
        design = jaxgsa.sobol.sample(
            problem, base_n=64, seed=0, calc_second_order=second_order, verbose=False
        )
        X = np.asarray(design.samples)
        smooth = np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2]
        Y = np.stack([X[:, 0] > 0.99, smooth, X[:, 1], 1e3 * smooth + 7, X[:, 2] ** 2], axis=1)
        Y = jnp.asarray(Y, jnp.float64 if x64 else jnp.float32)

        def run():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = jaxgsa.sobol.analyze(
                    design,
                    Y,
                    estimator=estimator,
                    n_bootstrap=60,
                    key=1,
                    slice_chunk_size=3,  # the second chunk is a short one
                    keep_replicates=True,
                    verbose=False,
                )
            return result, sorted(str(w.message) for w in caught)

        one, warned = run()
        before = jaxgsa.config.get_memory_budget(unit="bytes")
        try:
            jaxgsa.config.set_memory_budget(50_000, unit="bytes")
            many, warned_too = run()
        finally:
            jaxgsa.config.set_memory_budget(before, unit="bytes")
    assert set(used) == {"_bootstrap_chunk", "_bootstrap_chunk_in_blocks"}
    assert warned == warned_too
    tolerance = 1e-10 if x64 else 2e-5
    names = ["S1", "ST", *(["S2"] if second_order else [])]
    for name in names:
        draws = one.ci.replicates[name]
        assert name == "S2" or bool(jnp.isnan(draws[:, 0]).any())
        for a, b in (
            (getattr(one, name), getattr(many, name)),
            (getattr(one, f"{name}_conf"), getattr(many, f"{name}_conf")),
            (draws, many.ci.replicates[name]),
        ):
            np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance)
