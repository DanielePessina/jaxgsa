"""The Kucherenko kernel against its formulas in NumPy, on the rows of each resample."""

import numpy as np
import pytest


def outputs(n, blocks=7, s=2, seed=0):
    """Return ``(blocks n, s)`` outputs, where each block has a part in common with the first."""
    rng = np.random.default_rng(seed)
    y = rng.normal(size=(blocks, n, s))
    return rng, (0.6 * y[:1] + 0.8 * y + 3).reshape(-1, s)


def reference(Y, n, rows, closed, total, joint):
    y = Y.reshape(-1, n, Y.shape[1])[:, rows]  # (blocks, R, n, S)
    variance = y[:joint].swapaxes(0, 1).reshape(len(rows), joint * n, -1).var(1)
    a = y[0] - y[0].mean(1, keepdims=True)
    covariance = [(a * (y[b] - y[b].mean(1, keepdims=True))).mean(1) for b in closed]
    change = [0.5 * ((y[0] - y[b]) ** 2).mean(1) for b in total]
    return np.stack(covariance, 1) / variance[:, None], np.stack(change, 1) / variance[:, None], variance


def compare(rust, Y, n, rows, joint=1, **tolerance):
    blocks = {"closed": np.arange(joint, 4), "total": np.arange(4, 7), "joint": joint}
    want = reference(Y, n, rows, **blocks)
    for g, w in zip(rust.kucherenko(Y, n, rows, **blocks), want, strict=True):
        np.testing.assert_allclose(g, w, **({"rtol": 1e-10, "atol": 1e-12} | tolerance))


@pytest.mark.parametrize("joint", [1, 2])
@pytest.mark.parametrize(("n", "s", "many"), [(2, 1, 1), (100, 1, 60), (500, 300, 3), (3000, 2, 3000)])
def test_resamples(rust, n, s, many, joint):
    rng, Y = outputs(n, s=s)
    rows = rng.integers(0, n, (many, n))
    rows[:, :2] = [0, 1]  # no constant resample
    rows[0] = np.arange(n)
    compare(rust, Y, n, rows[:20] if n == 3000 else rows, joint)
    if n == 3000:  # more than one count matrix
        blocks = {"closed": [2], "total": [5], "joint": joint}
        got = rust.kucherenko(Y, n, rows, **blocks)
        for g, last in zip(got, rust.kucherenko(Y, n, rows[-9:], **blocks), strict=True):
            np.testing.assert_allclose(g[-9:], last, rtol=1e-10)


@pytest.mark.parametrize("row", [3, 64 * 2 + 3])
def test_a_far_output_costs_the_other_resamples_no_digits(rust, row):
    rng, Y = outputs(64)
    Y[row, 0] += 1e8
    compare(rust, Y, 64, rng.integers(0, 64, (100, 64)), rtol=1e-6)


@pytest.mark.parametrize("joint", [1, 2])
def test_only_a_resample_of_one_value_has_no_variance(rust, joint):
    _, Y = outputs(4)
    Y[[0, 1, 4, 5], 0] = 0.1
    rows = np.array([[0, 1, 1, 0], [0, 1, 2, 3]])
    closed, total, variance = rust.kucherenko(Y, 4, rows, closed=[2], total=[3], joint=joint)
    assert variance[0, 0] == 0 and (np.delete(variance.ravel(), 0) > 0).all()
    for index in (closed[:, 0], total[:, 0]):
        assert np.isnan(index).tolist() == [[True, False], [False, False]]


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_bad_output_reaches_only_its_own_indices(rust, bad):
    rng, Y = outputs(40)
    Y[2 * 40 + 5, 0] = bad
    got = rust.kucherenko(Y, 40, rng.integers(0, 40, (9, 40)), closed=[1, 2], total=[2, 3])
    for index, own in zip(got[:2], (1, 0), strict=True):
        assert np.isnan(index[:, own, 0]).all()
        assert np.isfinite(index[:, 1 - own]).all() and np.isfinite(index[..., 1]).all()


@pytest.mark.parametrize("many", [1, 3])
def test_a_design_of_joint_blocks_alone_has_a_variance(rust, many):
    _, Y = outputs(10, blocks=2)
    rows = np.tile(np.arange(10), (many, 1))
    closed, total, variance = rust.kucherenko(Y, 10, rows, closed=[], total=[], joint=2)
    assert closed.size == total.size == 0
    np.testing.assert_allclose(variance, np.tile(Y.var(0), (many, 1)), rtol=1e-12)


def test_wrong_sizes_are_refused(rust):
    _, Y = outputs(10)
    for change in ({"closed": [7]}, {"joint": 3}, {"rows": np.full((1, 10), 10)}, {"n": 9}):
        with pytest.raises((ValueError, RuntimeError)):
            rust.kucherenko(Y, **({"n": 10, "rows": np.zeros((1, 10)), "closed": [1], "total": [2]} | change))
