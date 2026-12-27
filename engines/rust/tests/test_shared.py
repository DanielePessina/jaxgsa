"""The kernels that all methods share: checks, draws, classes and interval summaries."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_scan_describes_every_column(rust, dtype):
    rng = np.random.default_rng(0)
    y = rng.normal(size=(501, 6)).astype(dtype) * np.array([1, 1e-3, 1e3, 1, 1, 1], dtype)
    y[:, 3] = 0.1
    y[4, 4], y[5, 4], y[6, 5] = np.nan, np.inf, -np.inf
    ok, (low, high, mean, nans, largest) = rust.scan(y)
    variance = rust.spread(y, mean)[1]
    np.testing.assert_array_equal(ok, np.isfinite(y).all(axis=1))
    np.testing.assert_array_equal(low, np.nanmin(y, axis=0))
    np.testing.assert_array_equal(high, np.nanmax(y, axis=0))
    np.testing.assert_array_equal(nans, np.isnan(y).sum(axis=0))
    finite = np.where(np.isfinite(y), np.abs(y), 0)
    np.testing.assert_array_equal(largest, finite.max(axis=0))
    np.testing.assert_allclose(variance[:4], y[:, :4].astype(float).var(axis=0), rtol=1e-5, atol=1e-20)


def test_the_rows_are_uniform(rust):
    n, count = 97, 4000
    rows = rust.draw_rows(11, count, n)
    assert rows.shape == (count, n) and rows.min() == 0 and rows.max() == n - 1
    assert stats.chisquare(np.bincount(rows.ravel(), minlength=n)).pvalue > 1e-3
    # Neighbouring draws of one resample, and the same place in neighbouring resamples.
    for a, b in ((rows[:, :-1], rows[:, 1:]), (rows[:-1], rows[1:])):
        pairs = np.bincount((a // 10 * 10 + b // 10).ravel(), minlength=100)
        size = np.bincount(np.arange(n) // 10, minlength=10) / n
        assert stats.chisquare(pairs, np.outer(size, size).ravel() * a.size).pvalue > 1e-3


def test_a_shuffle_is_a_uniform_order(rust):
    n, count = 6, 36000
    rows = rust.draw_rows(5, count, n, shuffled=True)
    np.testing.assert_array_equal(np.sort(rows, axis=1), np.broadcast_to(np.arange(n), (count, n)))
    orders = np.unique(rows @ (n ** np.arange(n)), return_counts=True)[1]
    assert orders.size == 720 and stats.chisquare(orders).pvalue > 1e-3
    kept = rust.draw_rows(5, 3000, 50, keep=20, shuffled=True)
    assert all(np.unique(r).size == 20 for r in kept)
    assert stats.chisquare(np.bincount(kept.ravel(), minlength=50)).pvalue > 1e-3


@pytest.mark.parametrize("shuffled", [False, True])
def test_a_resample_depends_on_the_seed_and_its_number_alone(rust, shuffled):
    whole = rust.draw_rows(7, 40, 300, shuffled=shuffled)
    part = rust.draw_rows(7, 15, 300, first=12, shuffled=shuffled)
    np.testing.assert_array_equal(part, whole[12:27])
    assert (rust.draw_rows(8, 40, 300, shuffled=shuffled) != whole).mean() > 0.9


def test_a_seed_gives_the_same_draws_on_every_system(rust):
    np.testing.assert_array_equal(rust.draw_rows(3, 1, 101)[0, :8], [4, 89, 80, 88, 14, 72, 25, 80])
    order = rust.draw_rows(3, 1, 101, first=7, shuffled=True)[0, :8]
    np.testing.assert_array_equal(order, [27, 77, 52, 18, 98, 64, 59, 37])
    assert rust.split_seed(2**64 - 1, 2) == [16490336266968443936, 16834447057089888969]


def test_split_seeds_differ(rust):
    seeds = rust.split_seed(3, 1000)
    assert len(set(seeds) | set(rust.split_seed(4, 1000))) == 2000
    assert seeds[:10] == rust.split_seed(3, 10)
    assert 0 <= min(seeds) and max(seeds) < 2**64


@pytest.mark.parametrize(("n", "m"), [(300, 7), (64, 8), (50, 50)])
def test_the_classes_are_equal_parts_of_the_sorted_input(rust, n, m):
    rng = np.random.default_rng(1)
    x = rng.random((n, 3))
    x[:, 1] = np.round(x[:, 1], 1)
    rows = np.concatenate([np.arange(n)[None], rng.integers(0, n, (4, n))]).astype(np.int32)
    members, sizes = rust.classes(x, rows, m)
    assert sizes.sum() == n and np.ptp(sizes) <= 1
    for r, own in enumerate(rows):
        for d in range(3):
            parts = [members[r, d, c, :k] for c, k in enumerate(sizes)]
            np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.sort(own))
            np.testing.assert_array_equal(x[np.concatenate(parts), d], np.sort(x[own, d]))


def test_the_bins_are_those_of_the_edges(rust):
    edges = np.linspace(0, 1, 9)
    u = np.concatenate([edges, np.random.default_rng(2).random(91), [-0.1, 1.1, np.nan]])[:, None]
    want = np.minimum(np.searchsorted(edges, u, side="right") - 1, 7)
    want[~((u >= 0) & (u <= 1))] = -1
    np.testing.assert_array_equal(rust.bins(u, edges), want)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_intervals_are_those_of_numpy(rust, dtype):
    draws = np.random.default_rng(3).normal(size=(301, 5)).astype(dtype)
    draws[:40, 1], draws[:, 2] = np.nan, np.nan
    ends, mean, dropped = rust.intervals(draws, level=0.9)
    spread = rust.intervals(draws, level=0.9, normal=True)[0]
    np.testing.assert_array_equal(dropped, [0, 40, 0, 0, 0])
    for q in range(5):
        own = draws[~np.isnan(draws[:, q]), q].astype(float)
        if not own.size:
            assert np.isnan(ends[:, q]).all() and np.isnan(mean[q])
            continue
        np.testing.assert_allclose(ends[:, q], np.quantile(own, [0.05, 0.95]), rtol=1e-5)
        np.testing.assert_allclose(mean[q], own.mean(), atol=1e-6)
        assert np.isclose(spread[0, q], own.std(ddof=1), rtol=1e-5)


def test_the_intervals_of_infinite_draws_stay_infinite(rust):
    inf = np.inf
    columns = [
        [1, 2, 3, inf, inf, inf],
        [-inf, -inf, -inf, 1, 2, 3],
        [-inf, -inf, 1, 2, inf, inf],
        [1, 2, 3, 4, 5, inf],
        [inf] * 6,
    ]
    draws = np.array(columns).T
    for level in (0.5, 0.9):  # these percentiles lie between two draws
        tails = jnp.array([0.5 - level / 2, 0.5 + level / 2])
        want = jnp.quantile(jnp.asarray(draws), tails, axis=0)
        np.testing.assert_allclose(rust.intervals(draws, level=level)[0], want, rtol=1e-12)
    # A percentile on a draw is that draw. JAX gives NaN here, from 0 times infinity.
    ends = rust.intervals(draws, level=1.0)[0]
    np.testing.assert_array_equal(ends, [draws.min(axis=0), draws.max(axis=0)])
