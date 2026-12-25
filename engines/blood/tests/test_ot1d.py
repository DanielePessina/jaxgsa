"""The univariate transport kernel against sums over a common refinement of both quantile functions."""

import numpy as np
import pytest
from jaxgsa._engines import blood as gb


def reference(y, rows, parts):
    """Total, advective and diffusive index of one input, from equal copies of every value.

    With ``c`` copies of the ``n`` sample values and ``n`` copies of the ``c`` members of a class,
    both have ``n c`` points of equal mass, and the best plan joins them in ascending order.
    """
    x, n = np.sort(y[rows]), len(rows)
    total = advective = diffusive = 0.0
    for part in parts:
        c = len(part)
        if c:
            cost = ((np.repeat(x, c) - np.repeat(np.sort(y[part]), n)) ** 2).mean()
            shift = (y[part].mean() - x.mean()) ** 2
            total, advective = total + c / n * cost, advective + c / n * shift
            diffusive += c / n * (cost - shift)
    return np.array([total, advective, diffusive]) / (2 * x.var(ddof=1))


def layout(x, resamples, sizes):
    """Split each resample by the rank of every column of ``x``: the class rows, padded, and sizes."""
    r, d, m = len(resamples), x.shape[1], len(sizes)
    members, counts = np.zeros((r, d, m, max(sizes)), np.int32), np.empty((r, d, m), np.int32)
    for i, rows in enumerate(resamples):
        for j in range(d):
            order = rows[np.argsort(x[rows, j], kind="stable")]
            for c, part in enumerate(np.split(order, np.cumsum(sizes)[:-1])):
                members[i, j, c, : len(part)], counts[i, j, c] = part, len(part)
    return members, counts


@pytest.mark.parametrize("sizes", [(30, 30, 30), (31, 0, 30, 29), (1, 88, 1), (90,)])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("r", [1, 40])
def test_matches_the_definition(sizes, ties, r):
    rng = np.random.default_rng(3)
    x = rng.random((90, 2))
    Y = np.stack([x[:, 0] + 0.1 * rng.normal(size=90), 1e6 + x[:, 1] ** 2, rng.normal(size=90)], axis=1)
    Y = np.round(Y - Y[0], 1) if ties else Y
    rows = np.concatenate([np.arange(90)[None], rng.integers(0, 90, (r - 1, 90))]).astype(np.int32)
    members, counts = layout(x, rows, sizes)
    *got, flat = gb.ot1d(Y, rows, members, counts)
    assert not flat.any()
    for i in range(r):
        for s in range(3):
            for j in range(2):
                parts = [p[:c] for p, c in zip(members[i, j], counts[i, j])]
                want = reference(Y[:, s] - Y[:, s].mean(), rows[i], parts)
                np.testing.assert_allclose([a[i, s, j] for a in got], want, rtol=1e-9, atol=1e-10)


def test_flat_and_non_finite_outputs():
    x = np.random.default_rng(0).random((40, 2))
    rows = np.arange(40, dtype=np.int32)[None]
    Y = np.stack([np.full(40, 0.1), x[:, 0], np.where(x[:, 1] > 0.9, np.nan, 1), np.r_[np.inf, x[1:, 0]]], axis=1)
    *indices, flat = gb.ot1d(Y, rows, *layout(x, rows, (20, 20)))
    assert flat.tolist() == [[True, False, True, True]]
    for a in indices:
        assert not a[0, 0].any() and np.isfinite(a[0, 1]).all() and np.isnan(a[0, 2:]).all()


def test_a_wrong_layout_is_refused():
    x = np.random.default_rng(0).random((40, 1))
    rows = np.arange(40, dtype=np.int32)[None]
    members, counts = layout(x, rows, (20, 20))
    twice, short, outside = members.copy(), counts.copy(), members.copy()
    twice[0, 0, 0, 0], short[0, 0, 0], outside[0, 0, 0, 0] = members[0, 0, 0, 1], 19, 40
    for bad in ((twice, counts), (members, short), (outside, counts)):
        with pytest.raises(RuntimeError, match="code 1"):
            gb.ot1d(x, rows, *bad)
