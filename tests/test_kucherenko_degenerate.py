"""Kucherenko indices and draws are NaN exactly where their variance is zero.

The rule is the one ``test_sobol_exact_nan.py`` checks for Sobol: an
index, or a bootstrap draw, is NaN when its
denominator is zero in exact arithmetic, and only then. The denominator is a
variance, and a variance is zero exactly when every output it pools is the
same value. The tests decide this with exact equality on the outputs.

Two bugs are covered:

* A bootstrap resample that draws only base points with the same joint output
  has zero variance. Its weighted variance came out as round-off, so its
  draws were huge numbers instead of NaN: an ``ST`` draw of 6.2e32 and an
  ``ST_conf`` of +/-1.1e32 at ``base_n=32`` in float64, with no warning.
* With ``subsets="all"`` the denominator pools the joint blocks A and B, but
  the zero-variance mask and warning read block A only. Block A set to 0.3,
  with B varying, gave NaN indices and the warning, while the denominator
  was 0.55.
"""

from __future__ import annotations

import warnings
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa import JaxgsaWarning
from jaxgsa._core.bootstrap import draw_row_matrix
from jaxgsa._core.validation import as_key
from jaxgsa.kucherenko import KucherenkoResult, KucherenkoSamples, _analyze
from jaxgsa.kucherenko._analyze import _bootstrap_estimates, _estimate, _estimate_subsets
from jaxgsa.problem import Problem

D = 3
UNIT = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
X64 = pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])


def _dtype(x64: bool) -> type[np.floating]:
    return np.float64 if x64 else np.float32


def _sample(
    problem: Problem, base_n: int, seed: int, subsets: Literal["singletons", "all"] = "singletons"
):
    """Draw a kucherenko design, silencing the independent-problem notice."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", JaxgsaWarning)
        return jaxgsa.kucherenko.sample(
            problem, base_n=base_n, seed=seed, subsets=subsets, verbose=False
        )


def _analyze_regular(design, Y, **kwargs) -> KucherenkoResult:
    """``kucherenko.analyze`` on a regular ``Y``, narrowed to its result type."""
    r = jaxgsa.kucherenko.analyze(design, Y, **kwargs)
    assert isinstance(r, KucherenkoResult)
    return r


def _zero_variance_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught if "zero variance" in str(w.message)]


# --- unit level: the count-weight bootstrap on hand-made resamples -----------


def _flag_blocks(n: int, n_blocks: int, dtype: type[np.floating], seed: int = 0) -> np.ndarray:
    """Blocks ``(n_blocks, n, 2)`` in float64, made of values exact in ``dtype``.

    Block 0 (joint A) is 0.1, except base points 0, 1 and 2, which are 0.3.
    With ``subsets="all"`` block 1 is the second joint block B: 0.1, except
    base points 0 to 3. Every other block varies. Neither 0.1 nor 0.3 is a
    dyadic value, so a constant resample's weighted variance is round-off,
    not 0. The second slice is the first plus 5, so its mean is far from 0.
    """
    rng = np.random.default_rng(seed)
    F = rng.uniform(size=(n_blocks, n, 1))
    F[0] = 0.1
    F[0, :3] = 0.3
    F = np.concatenate([F, F + 5.0], axis=2)
    return F.astype(dtype).astype(np.float64)


def _hand_rows(n: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thirty resamples in three groups of ten.

    * rows 0-9 draw only base points 4 to n-1: A and B are constant there;
    * rows 10-19 draw from points 3 to n-1 and always point 3: A is constant
      there, B is not;
    * rows 20-29 draw from every point and always point 0: A is not constant.

    Returns:
        ``(rows, a_constant, pooled_constant)``, the last two shaped ``(30,)``.
    """
    rng = np.random.default_rng(seed)
    both = rng.integers(4, n, size=(10, n))
    a_only = rng.integers(3, n, size=(10, n))
    a_only[:, n // 2] = 3
    mixed = rng.integers(0, n, size=(10, n))
    mixed[:, -1] = 0
    rows = np.concatenate([both, a_only, mixed])
    a_constant = np.arange(30) < 20
    pooled_constant = np.arange(30) < 10
    return rows, a_constant, pooled_constant


@pytest.mark.parametrize("tiny_chunks", [False, True], ids=["one-chunk", "chunked"])
@pytest.mark.parametrize("n", [32, 29], ids=["n32", "n29"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_bootstrap_draw_is_nan_exactly_for_a_constant_resample(dtype, n, tiny_chunks, monkeypatch):
    """First-order design: NaN draws for the resamples that draw one A value.

    ``n = 29`` is not a power of 2, so the weights ``counts / n`` round (the
    ``on_invalid="drop"`` case).
    """
    if tiny_chunks:
        monkeypatch.setattr(_analyze, "_BOOT_WEIGHT_ELEMENTS", 7 * n)  # ragged chunks of 7
    F = _flag_blocks(n, 2 * D + 1, dtype)
    fj, ff, ft = F[0], F[1 : D + 1], F[D + 1 :]
    rows, a_constant, _ = _hand_rows(n)
    first, second = _bootstrap_estimates(rows, fj, ff, ft, None, D)
    assert first.shape == second.shape == (30, D, 2)
    expected_nan = np.broadcast_to(a_constant[:, None, None], first.shape)
    np.testing.assert_array_equal(np.isnan(first), expected_nan)
    np.testing.assert_array_equal(np.isnan(second), expected_nan)
    # The point estimator on the gathered rows has the same NaN positions and
    # agrees on the rest.
    for r, i in enumerate(rows):
        s1, st, _ = _estimate(fj[i], ff[:, i], ft[:, i])
        np.testing.assert_array_equal(np.isnan(s1), np.isnan(first[r]))
        np.testing.assert_allclose(first[r], s1, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(second[r], st, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("n", [32, 29], ids=["n32", "n29"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_subsets_bootstrap_tests_the_pooled_a_and_b_rows(dtype, n):
    """subsets="all": a draw is NaN only where the drawn A and B rows are one value."""
    F = _flag_blocks(n, 2**D, dtype)
    F[1] = 0.1
    F[1, :4] = 0.3
    F[1, :, 1] += 5.0
    F = F.astype(dtype).astype(np.float64)
    fa, fb, fs = F[0], F[1], F[2:]
    rows, _, pooled_constant = _hand_rows(n)
    first, second = _bootstrap_estimates(rows, fa, fs, None, fb, D)
    assert first.shape == second.shape == (30, 2**D - 1, 2)
    expected_nan = np.broadcast_to(pooled_constant[:, None, None], first.shape)
    np.testing.assert_array_equal(np.isnan(first), expected_nan)
    np.testing.assert_array_equal(np.isnan(second), expected_nan)
    for r, i in enumerate(rows):
        closed, total, _ = _estimate_subsets(fa[i], fb[i], fs[:, i], D)
        np.testing.assert_array_equal(np.isnan(closed), np.isnan(first[r]))
        np.testing.assert_allclose(first[r], closed, rtol=1e-6, atol=1e-9)
        np.testing.assert_allclose(second[r], total, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["float32", "float64"])
def test_point_estimate_is_nan_for_a_constant_joint_block(dtype):
    """The point estimators test the joint rows exactly, not ``variance > 0``."""
    n = 29
    F = _flag_blocks(n, 2 * D + 1, dtype)
    fj = np.full((n, 2), dtype(0.1), dtype=np.float64)
    S1, ST, _ = _estimate(fj, F[1 : D + 1], F[D + 1 :])
    assert np.isnan(S1).all() and np.isnan(ST).all()
    G = _flag_blocks(n, 2**D, dtype)
    closed, total, _ = _estimate_subsets(fj, fj.copy(), G[2:], D)
    assert np.isnan(closed).all() and np.isnan(total).all()
    # Only block A constant: the pooled variance is not zero.
    closed, total, _ = _estimate_subsets(fj, G[1], G[2:], D)
    assert np.isfinite(closed).all() and np.isfinite(total).all()


def _tied_outputs(n: int, seed: int) -> np.ndarray:
    """Outputs ``(n, 5)`` with ties, a constant column, NaN, ``-0`` and ``+0``."""
    rng = np.random.default_rng(seed)
    f = np.stack(
        [
            rng.normal(size=n),  # no ties
            rng.integers(0, 3, size=n) * 0.1,  # three values
            np.where(rng.uniform(size=n) < 0.9, 0.1, 0.3),  # one value dominates
            np.full(n, 0.3),  # constant
            rng.choice([0.0, -0.0, 0.7, np.nan], size=n),
        ],
        axis=1,
    )
    f[0, 4] = np.nan
    return f


@pytest.mark.parametrize("seed", range(4))
def test_max_copies_counts_equal_outputs(seed):
    """The sort-based count equals a brute-force count with ``==``."""
    f = _tied_outputs(37, seed)
    brute = np.maximum((f[:, None, :] == f[None, :, :]).sum(axis=1).max(axis=0), 1)
    np.testing.assert_array_equal(_analyze._max_copies(f), brute)
    assert _analyze._max_copies(f)[0] == 1 and _analyze._max_copies(f)[3] == 37


@pytest.mark.parametrize("pooled", [False, True], ids=["first-total", "subsets-all"])
@pytest.mark.parametrize("seed", range(4))
def test_skipped_slices_give_the_same_constant_test(seed, pooled):
    """Skipping slices by ``max_copies`` never changes the exact test."""
    n = 37
    f_a = _tied_outputs(n, seed)
    f_b = _tied_outputs(n, seed + 10) if pooled else None
    if f_b is not None:
        f_b[:, 3] = 0.3  # keep one pooled-constant column
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, n, size=(300, n))
    rows[:40] = rng.integers(0, 3, size=(40, n))  # few distinct points
    rows[40:50] = rng.integers(0, n, size=(10, 1))  # a single point
    counts = _analyze.resample_counts(rows, n)
    always = np.full(f_a.shape[1], n)  # forces every comparison
    exact = _analyze._resample_is_constant(counts, rows, f_a, f_b, always)
    max_copies = _analyze._max_copies(f_a)
    # Each group as its own chunk, as the bootstrap loop passes them. In the
    # last group every resample draws many distinct points, so the untied
    # column 0 skips the comparisons there.
    assert np.count_nonzero(counts[50:], axis=1).min() > max_copies[0]
    for part in (slice(0, 40), slice(40, 50), slice(50, 300)):
        got = _analyze._resample_is_constant(counts[part], rows[part], f_a, f_b, max_copies)
        np.testing.assert_array_equal(got, exact[part])
    pools = [[f_a[r, s] if f_b is None else np.concatenate([f_a[r, s], f_b[r, s]])
              for s in range(f_a.shape[1])] for r in rows]  # fmt: skip
    # With equal_nan=False np.unique keeps every NaN apart, and it merges -0
    # with +0, as == does.
    gathered = [[np.unique(p, equal_nan=False).size == 1 for p in row] for row in pools]
    np.testing.assert_array_equal(exact, np.array(gathered))
    assert exact[:, 3].all()
    if not pooled:
        assert exact[40:50, :4].all()  # a single drawn point is constant


# --- public API: the reproductions --------------------------------------------


def _flag_design():
    """Return ``(design, y)``: the flag output, 0.1 or 0.3, at ``base_n=32``, seed 1."""
    design = _sample(UNIT, 32, seed=1)
    X = np.asarray(design.samples)
    flag = (X[:, 0] > 0.8) & (X[:, 1] > 0.8)
    return design, 0.1 + 0.2 * flag.astype(np.float64)


@X64
@pytest.mark.parametrize(
    ("bad", "policy"),
    [((), "raise"), ((), "skip"), ((5,), "drop"), ((5, 9, 17), "drop")],
    ids=["all-kept", "skip", "kept-31", "kept-29"],
)
def test_reproduction_bootstrap_draws_are_nan_not_huge(x64, bad, policy):
    """The flag reproduction: NaN draws exactly for the constant resamples.

    Before the fix, float64 gave an ``ST`` draw of 6.2e32 and an ``ST_conf``
    of +/-1.1e32 with every base point kept, and draws to 6.9e32 with 29
    kept. With 31 kept, float32 gave an ``ST_conf`` of +/-inf.
    """
    R = 200
    with jax.enable_x64(x64):
        design, y = _flag_design()
        y = y.copy()
        keep = np.ones(32, dtype=bool)
        for k in bad:
            y[k] = np.nan  # the joint row of base point k
            keep[k] = False
        Y = jnp.asarray(y, _dtype(x64))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", JaxgsaWarning)  # the dropped base points
            r = _analyze_regular(
                design,
                Y,
                n_bootstrap=R,
                key=0,
                ci_method="gaussian",
                keep_replicates=True,
                on_invalid=policy,
                verbose=False,
            )
        n_kept = int(keep.sum())
        rows = np.asarray(draw_row_matrix(as_key(0, "kucherenko"), R, n_kept))
        f_joint = np.asarray(Y, dtype=np.float64)[:32][keep]
    assert r.ci is not None and r.ci.replicates is not None and r.ST_conf is not None
    constant = np.array([np.unique(f_joint[row]).size == 1 for row in rows])
    assert constant.sum() > 0  # the reproduction needs constant resamples
    for name in ("S1", "ST"):
        draws = np.asarray(r.ci.replicates[name])
        assert draws.shape == (R, D)
        np.testing.assert_array_equal(np.isnan(draws), np.repeat(constant[:, None], D, axis=1))
        assert int(np.isnan(draws).sum()) == D * int(constant.sum())
        assert np.abs(draws[~constant]).max() <= 10.0
    conf = np.asarray(r.ST_conf)
    assert np.isfinite(conf).all() and np.abs(conf).max() <= 10.0


@X64
def test_reproduction_subsets_all_only_block_a_constant(x64):
    """Block A constant, B varying: finite indices, finite draws, no warning."""
    n = 64
    with jax.enable_x64(x64):
        design = _sample(UNIT, n, seed=0, subsets="all")
        X = np.asarray(design.samples)
        y = np.sin(2 * np.pi * X[:, 0]) + 2.0 * X[:, 1] ** 2 + X[:, 0] * X[:, 1]
        y[:n] = 0.3  # joint block A constant; block B and the subset blocks vary
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = _analyze_regular(
                design,
                jnp.asarray(y, _dtype(x64)),
                n_bootstrap=50,
                key=0,
                keep_replicates=True,
                verbose=False,
            )
    assert not _zero_variance_warnings(caught)
    assert r.closed is not None and r.subset_total is not None
    for value in (r.S1, r.ST, r.closed, r.subset_total, r.variance):
        assert np.isfinite(np.asarray(value)).all()
    np.testing.assert_allclose(float(r.variance), np.var(y[: 2 * n]), rtol=1e-4)
    assert r.ci is not None and r.ci.replicates is not None
    for name in ("S1", "ST", "closed", "subset_total"):
        assert np.isfinite(np.asarray(r.ci.replicates[name])).all()


@X64
def test_subsets_all_blocks_a_and_b_constant_is_nan_and_warns(x64):
    """Blocks A and B both constant: NaN indices and draws, and the warning."""
    n = 64
    with jax.enable_x64(x64):
        design = _sample(UNIT, n, seed=0, subsets="all")
        X = np.asarray(design.samples)
        y = np.sin(2 * np.pi * X[:, 0]) + 2.0 * X[:, 1] ** 2
        y[: 2 * n] = 0.3  # blocks A and B; the subset blocks vary
        with pytest.warns(JaxgsaWarning, match="zero variance"):
            r = _analyze_regular(
                design,
                jnp.asarray(y, _dtype(x64)),
                n_bootstrap=20,
                key=0,
                keep_replicates=True,
                verbose=False,
            )
    assert r.closed is not None and r.subset_total is not None
    for value in (r.S1, r.ST, r.closed, r.subset_total):
        assert np.isnan(np.asarray(value)).all()
    assert r.ci is not None and r.ci.replicates is not None
    for name in ("S1", "ST", "closed", "subset_total"):
        assert np.isnan(np.asarray(r.ci.replicates[name])).all()


@X64
def test_subsets_all_mask_per_slice_across_slice_chunks(x64):
    """Two outputs read one slice at a time: the pooled mask lines up per slice.

    Output 0 has block A constant only (finite), output 1 has blocks A and B
    constant (NaN). The warning names output 1 only.
    """
    n = 64
    with jax.enable_x64(x64):
        design = _sample(UNIT, n, seed=0, subsets="all")
        X = np.asarray(design.samples)
        y = np.sin(2 * np.pi * X[:, 0]) + 2.0 * X[:, 1] ** 2 + X[:, 0] * X[:, 2]
        Y = np.stack([y, y], axis=1)
        Y[:n, 0] = 0.3
        Y[: 2 * n, 1] = 0.3
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            r = _analyze_regular(
                design, jnp.asarray(Y, _dtype(x64)), slice_chunk_size=1, verbose=False
            )
    zero = _zero_variance_warnings(caught)
    assert len(zero) == 1 and "1/2" in zero[0]
    S1, ST = np.asarray(r.S1), np.asarray(r.ST)
    assert S1.shape == ST.shape == (2, D)
    assert np.isfinite(S1[0]).all() and np.isfinite(ST[0]).all()
    assert np.isnan(S1[1]).all() and np.isnan(ST[1]).all()


# --- ordinary data: unchanged ----------------------------------------------------


def _closed_ref(fj: np.ndarray, fb: np.ndarray, var: np.ndarray) -> np.ndarray:
    m = fj.mean(axis=0)
    a, b = fj - m, fb - m
    return ((a * b).mean(axis=0) - a.mean(axis=0) * b.mean(axis=0)) / var


def _jansen_ref(fj: np.ndarray, fb: np.ndarray, var: np.ndarray) -> np.ndarray:
    return 0.5 * ((fj - fb) ** 2).mean(axis=0) / var


def _reference(F: np.ndarray, subsets: bool) -> tuple[np.ndarray, np.ndarray]:
    """The single-loop estimators, written out on ``(n_blocks, N, S)`` blocks.

    Returns ``(first, second)``, each ``(M, S)``: ``(S1, ST)``, or
    ``(closed, subset_total)`` over the masks ``1 .. 2^D - 1``.
    """
    fj = F[0]
    if not subsets:
        var = fj.var(axis=0)
        S1 = np.stack([_closed_ref(fj, F[1 + i], var) for i in range(D)])
        ST = np.stack([_jansen_ref(fj, F[1 + D + i], var) for i in range(D)])
        return S1, ST
    full = 2**D - 1
    var = np.concatenate([F[0], F[1]]).var(axis=0)
    one = np.ones((1, fj.shape[1]))
    closed = [_closed_ref(fj, F[1 + m], var) for m in range(1, full)]
    total = [_jansen_ref(fj, F[1 + (u ^ full)], var) for u in range(1, full)]
    return np.concatenate([np.stack(closed), one]), np.concatenate([np.stack(total), one])


@X64
@pytest.mark.parametrize("subsets", ["singletons", "all"], ids=["first-total", "subsets-all"])
def test_ordinary_data_matches_the_written_out_estimators(x64, subsets):
    """Ishigami on a correlated design: indices and every draw as before.

    The reference is the plain estimator on the gathered rows, with no NaN
    rule, so a change on ordinary data beyond rounding fails here.
    """
    n, R = 128, 24
    rtol, atol = (1e-6, 1e-9) if x64 else (1e-4, 1e-6)
    lim = np.pi
    problem = Problem.from_dict({f"x{i + 1}": (-lim, lim) for i in range(D)})
    problem = problem.with_correlation(
        np.array([[1.0, 0.5, 0.0], [0.5, 1.0, -0.3], [0.0, -0.3, 1.0]])
    )
    with jax.enable_x64(x64):
        design = _sample(problem, n, seed=3, subsets=subsets)
        X = np.asarray(design.samples)
        y = np.sin(X[:, 0]) + 7 * np.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * np.sin(X[:, 0])
        Y = jnp.asarray(np.stack([y, 2.0 + 0.5 * y], axis=1), _dtype(x64))
        r = _analyze_regular(design, Y, n_bootstrap=R, key=0, keep_replicates=True, verbose=False)
        rows = np.asarray(draw_row_matrix(as_key(0, "kucherenko"), R, n))
    F = np.asarray(Y, dtype=np.float64).reshape(design.n_blocks, n, 2)
    first, second = _reference(F, subsets == "all")
    names = ("closed", "subset_total") if subsets == "all" else ("S1", "ST")
    for name, ref in zip(names, (first, second), strict=True):
        got = np.asarray(getattr(r, name))  # (K, M)
        np.testing.assert_allclose(got, ref.T, rtol=rtol, atol=atol)
    assert r.ci is not None and r.ci.replicates is not None
    draws_first = np.asarray(r.ci.replicates[names[0]])  # (R, K, M)
    draws_second = np.asarray(r.ci.replicates[names[1]])
    assert np.isfinite(draws_first).all() and np.isfinite(draws_second).all()
    for k, row in enumerate(rows):
        ref_first, ref_second = _reference(F[:, row], subsets == "all")
        np.testing.assert_allclose(draws_first[k], ref_first.T, rtol=rtol, atol=atol)
        np.testing.assert_allclose(draws_second[k], ref_second.T, rtol=rtol, atol=atol)


def _kept_design(design: KucherenkoSamples, keep: np.ndarray) -> KucherenkoSamples:
    """Return the same design with the base points in ``keep`` only."""
    n_blocks, n_base = design.n_blocks, design.base_n
    samples = np.asarray(design.samples).reshape(n_blocks, n_base, -1)[:, keep, :]
    samples = samples.reshape(n_blocks * int(keep.sum()), -1)
    return KucherenkoSamples(
        samples=samples,
        n_expanded=samples.shape[0],
        expanded_to_unique=np.arange(samples.shape[0]),
        base_n=int(keep.sum()),
        n_params=design.n_params,
        problem=design.problem,
        subsets=design.subsets,
    )


def _ordinary_multi_output(x: np.ndarray) -> np.ndarray:
    a = np.sin(2.0 * x[:, 0]) + x[:, 1] ** 2
    b = np.cos(3.0 * x[:, 2]) + 0.5 * x[:, 0]
    return np.stack([a, 1.5 * a - b, a + b], axis=1)


@pytest.mark.parametrize("subsets", ["singletons", "all"], ids=["first-total", "subsets-all"])
@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
def test_drop_matches_analysis_of_kept_base_points(subsets, x64):
    """Ordinary multi-output results after a drop equal the kept-point analysis."""
    problem = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
    with jax.enable_x64(x64):
        design = _sample(problem, 32, seed=4, subsets=subsets)
        Y = _ordinary_multi_output(np.asarray(design.samples)).astype(_dtype(x64))
        keep = np.ones(design.base_n, dtype=bool)
        keep[7] = False
        poisoned = Y.copy()
        poisoned[design.n_runs // design.n_blocks + 7] = np.nan
        kwargs = {"on_invalid": "drop", "n_bootstrap": 5, "key": 0, "verbose": False}
        result = jaxgsa.kucherenko.analyze(design, jnp.asarray(poisoned), **kwargs)
        kept = jaxgsa.kucherenko.analyze(
            _kept_design(design, keep), jnp.asarray(Y[np.tile(keep, design.n_blocks)]), **kwargs
        )
    rtol = 1e-10 if x64 else 1e-4
    atol = 1e-10 if x64 else 1e-4
    for name in ("S1", "ST", "variance"):
        np.testing.assert_allclose(
            np.asarray(getattr(result, name)),
            np.asarray(getattr(kept, name)),
            rtol=rtol,
            atol=atol,
        )
    for name in ("S1_conf", "ST_conf"):
        np.testing.assert_allclose(
            np.asarray(getattr(result, name)),
            np.asarray(getattr(kept, name)),
            rtol=rtol,
            atol=atol,
        )


def test_kucherenko_drop_scales_from_kept_base_points_only():
    """A dropped base point with 1e200 must not shrink the kept points to zero."""
    with jax.enable_x64(True):
        problem = Problem.from_dict({f"x{i + 1}": (0.0, 1.0) for i in range(D)})
        design = _sample(problem, 64, seed=0)
        Y = np.abs(np.random.default_rng(0).normal(size=(design.n_runs,))) + 1.0
        rows = np.arange(design.n_runs)
        # Base point 0 holds a huge finite value in one block and an infinite
        # one in another, so the whole base point is dropped.
        Y[(rows % design.base_n == 0) & (rows < design.base_n)] = 1e200
        in_second_block = (rows >= design.base_n) & (rows < 2 * design.base_n)
        Y[(rows % design.base_n == 0) & in_second_block] = np.inf
        keep = np.ones(design.base_n, dtype=bool)
        keep[0] = False
        kwargs = {"on_invalid": "drop", "n_bootstrap": 6, "key": 0, "verbose": False}
        result = jaxgsa.kucherenko.analyze(design, jnp.asarray(Y), **kwargs)
        kept = jaxgsa.kucherenko.analyze(
            _kept_design(design, keep), jnp.asarray(Y[np.tile(keep, design.n_blocks)]), **kwargs
        )
    for name in ("S1", "ST", "variance", "S1_conf", "ST_conf"):
        np.testing.assert_allclose(
            np.asarray(getattr(result, name)),
            np.asarray(getattr(kept, name)),
            rtol=1e-9,
            atol=1e-12,
        )
