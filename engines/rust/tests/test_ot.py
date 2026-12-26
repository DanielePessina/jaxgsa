"""The transport kernel against a plain log-domain Sinkhorn in NumPy."""

import numpy as np
import pytest


def lse(a, axis):
    top = a.max(axis=axis, keepdims=True)
    return (top + np.log(np.exp(a - top).sum(axis=axis, keepdims=True))).squeeze(axis)


def reference(Z, members, epsilon, max_iter, tol):
    """Cost, advective part and last error of one class, as jaxgsa defines them."""
    n, scale = len(Z), 2 * Z.var(axis=0, ddof=1).sum()
    C = ((Z[:, None] - Z[members][None]) ** 2).sum(-1) / scale
    q = len(members)
    K, la, lb = -C / epsilon, -np.log(n), -np.log(q)
    f, error = np.zeros(n), np.inf
    for k in range(1, max_iter + 1):
        g = lb - lse(K + f[:, None], 0)
        f = la - lse(K + g, 1)
        if k % 10 == 0 or k == max_iter:
            P = np.exp(K + f[:, None] + g)
            error = np.abs(P.sum(0) - 1 / q).sum()
            if error <= tol:
                break
    P = np.exp(K + f[:, None] + g)
    apart = ((Z.mean(0) - Z[members].mean(0)) ** 2).sum()
    return (P * C).sum() * scale, apart, error


def split(x, m):
    """Classes of `x` by rank, padded: `(1, 1, M, P)` members and `(1, 1, M)` counts."""
    parts = np.array_split(np.argsort(x, kind="stable"), m)
    return pad(parts)


def pad(parts):
    width = max(len(p) for p in parts)
    members = np.zeros((1, 1, len(parts), width), np.int32)
    for i, p in enumerate(parts):
        members[0, 0, i, : len(p)] = p
    return members, np.array([[[len(p) for p in parts]]], np.int32)


def data(n=120, e=3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 2))
    Z = np.sin(4 * x[:, :1]) * np.arange(1, e + 1) + 0.3 * rng.normal(size=(n, e)) + x[:, 1:]
    return x[:, 0], Z


def solve(rust, Z, members, counts, rows=None, **kwargs):
    rows = np.arange(len(Z))[None] if rows is None else rows
    return rust.ot(Z, rows, members, counts, **({"epsilon": 0.03, "max_iter": 2000, "tol": 1e-9} | kwargs))


@pytest.mark.parametrize("e", [1, 3, 30])
@pytest.mark.parametrize("m", [2, 7])
def test_converged_costs(rust, e, m):
    x, Z = data(e=e)
    members, counts = split(x, m)
    cost, apart, error, scale = solve(rust, Z, members, counts)
    assert scale[0] == pytest.approx(2 * Z.var(axis=0, ddof=1).sum())
    assert error.max() <= 1e-9
    for i in range(m):
        want = reference(Z, members[0, 0, i, : counts[0, 0, i]], 0.03, 20000, 1e-10)
        np.testing.assert_allclose((cost[0, 0, i], apart[0, 0, i]), want[:2], rtol=1e-6)


@pytest.mark.parametrize("max_iter", [1, 5, 10, 20])
def test_the_first_iterations_are_those_of_jaxgsa(rust, max_iter):
    x, Z = data()
    members, counts = split(x, 4)
    cost, _, error, _ = solve(rust, Z, members, counts, max_iter=max_iter, tol=1e-15)
    for i in range(4):
        want = reference(Z, members[0, 0, i, : counts[0, 0, i]], 0.03, max_iter, 1e-15)
        np.testing.assert_allclose((cost[0, 0, i], error[0, 0, i]), (want[0], want[2]), rtol=1e-8)


def test_uneven_empty_and_single_member_classes(rust):
    x, Z = data()
    order = np.argsort(x)
    parts = [order[:80], order[80:80], order[80:81], order[81:]]
    members, counts = pad(parts)
    cost, apart, error, _ = solve(rust, Z, members, counts)
    assert cost[0, 0, 1] == apart[0, 0, 1] == error[0, 0, 1] == 0
    # One member takes all the mass, whatever the regularisation.
    assert cost[0, 0, 2] == pytest.approx(((Z - Z[order[80]]) ** 2).sum(1).mean())
    for i in (0, 3):
        want = reference(Z, parts[i], 0.03, 20000, 1e-10)
        np.testing.assert_allclose(cost[0, 0, i], want[0], rtol=1e-6)


def test_a_class_too_wide_for_newton_steps(rust):
    x, Z = data(n=1500, e=2)
    order = np.argsort(x)
    members, counts = pad([order[:1100], order[1100:]])
    cost, _, error, _ = solve(rust, Z, members, counts, epsilon=0.1, tol=1e-7, max_iter=3000)
    assert error.max() <= 1e-7
    want = reference(Z, order[:1100], 0.1, 3000, 1e-7)
    assert cost[0, 0, 0] == pytest.approx(want[0], rel=1e-5)


@pytest.mark.parametrize("workers", [1, 3, None])
@pytest.mark.parametrize("e", [3, 30])
def test_replicates_are_the_solves_of_the_resampled_clouds(rust, workers, e):
    x, Z = data(e=e)
    rows = np.random.default_rng(1).integers(0, len(Z), (3, len(Z)))
    parts = [split(x[r], 5) for r in rows]
    members = np.concatenate([row[p[0]] for row, p in zip(rows, parts)])
    counts = np.concatenate([p[1] for p in parts])
    together = solve(rust, Z, members, counts, rows, workers=workers)
    for r, row in enumerate(rows):
        alone = solve(rust, Z[row], *parts[r])
        for a, b in zip(together, alone):
            np.testing.assert_allclose(a[r], b[0], rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("scale", [1e-140, 1e140])
def test_extreme_scales(rust, scale):
    x, Z = data()
    members, counts = split(x, 4)
    plain, scaled = solve(rust, Z, members, counts), solve(rust, Z * scale, members, counts)
    np.testing.assert_allclose(scaled[0] / scale**2, plain[0], rtol=1e-6)


def test_a_far_offset(rust):
    x, Z = data()
    members, counts = split(x, 4)
    np.testing.assert_allclose(solve(rust, Z + 1e8, members, counts)[0], solve(rust, Z, members, counts)[0], rtol=1e-6)


def test_constant_and_non_finite_clouds(rust):
    x, Z = data()
    members, counts = split(x, 4)
    cost, _, error, scale = solve(rust, np.full_like(Z, 0.1), members, counts)
    assert not cost.any() and not error.any() and scale[0] == 0
    for bad in (np.nan, np.inf):
        broken = Z.copy()
        broken[3, 1] = bad
        cost, _, _, scale = solve(rust, broken, members, counts)
        assert np.isnan(cost).all() and np.isnan(scale).all()


@pytest.mark.parametrize("epsilon", [0.03, 1e-3])
def test_an_outlier_and_a_spike_converge(rust, epsilon):
    x, Z = data()
    Z[5] += 1000
    members, counts = split(x, 4)
    assert solve(rust, Z, members, counts, epsilon=epsilon)[2].max() <= 1e-9
    Z[5] -= 1000
    Z[np.argsort(x)[:70]] = 0.0
    assert solve(rust, Z, members, counts, epsilon=epsilon)[2].max() <= 1e-9


@pytest.mark.parametrize("scale", [1e-158, 1e-153, 6e152])
def test_scales_whose_squares_leave_the_range(rust, scale):
    """The cost over epsilon stays finite, and the solver stops."""
    x, Z = data(40, 2)
    members, counts = split(x, 4)
    plain, scaled = (
        solve(rust, Z, members, counts, epsilon=1e-3),
        solve(rust, 1e-150 * (scale < 1) + scale * Z, members, counts, epsilon=1e-3),
    )
    # 1e-158 squared keeps few digits, and an offset of 1e-150 takes some as well.
    np.testing.assert_allclose(scaled[0] / scaled[3], plain[0] / plain[3], rtol=1e-5)
    assert scaled[2].max() <= 1e-9


def test_twice_the_variance_may_be_near_the_largest_number(rust):
    Z = 6e153 * np.array([[-1.0], [1.0], [-0.5], [0.5]])
    members, counts = pad([np.array([0, 2]), np.array([1, 3])])
    cost, _, _, scale = solve(rust, Z, members, counts)
    small = solve(rust, Z / 6e153, members, counts)
    np.testing.assert_allclose(cost / scale, small[0] / small[3], rtol=1e-9)
    np.testing.assert_allclose(scale / 6e153 / 6e153, small[3], rtol=1e-9)


def test_an_epsilon_too_small_to_divide_by_stops(rust):
    x, Z = data(20, 1)
    *_, error, _ = solve(rust, Z, *split(x, 2), epsilon=1e-320, max_iter=100)
    assert not (error <= 1e-9).any()


@pytest.mark.parametrize("max_iter", [61, 62, 65, 70, 80])
def test_a_late_new_start_does_not_lose_the_better_plan(rust, max_iter):
    """After 60 iterations the solver starts again from a larger epsilon."""
    rng = np.random.default_rng(0)
    x, X = rng.random(120), rng.random((120, 2))
    Z = np.sin(4 * X[:, :1]) * np.arange(1, 4) + 0.3 * rng.normal(size=(120, 3)) + X[:, 1:]
    members, counts = split(x, 4)
    before = solve(rust, Z, members, counts, epsilon=1e-3, max_iter=60)
    cost, _, error, _ = solve(rust, Z, members, counts, epsilon=1e-3, max_iter=max_iter)
    best = solve(rust, Z, members, counts, epsilon=1e-3)[0]
    assert (error <= 1.01 * before[2] + 1e-9).all()
    near = before[2] < 1e-5
    assert near.any()
    np.testing.assert_allclose(cost[near], best[near], rtol=1e-5)


@pytest.mark.parametrize("max_iter", [100, 1000])
def test_a_cloud_of_three_points_does_not_alternate_between_two_bad_plans(rust, max_iter):
    """Newton steps that lower the error but also the dual once repeated here for ever."""
    points = np.array([[-0.23, -0.39], [-0.23, 2.57], [4.36, 2.57]])
    Z = np.repeat(points, [141, 12, 7], axis=0)
    members, counts = pad([np.array([0, 1, 141, 142, 143, 144, 145])])
    cost, _, error, *_ = solve(rust, Z, members, counts, max_iter=max_iter)
    exact, _, _ = reference(Z, members[0, 0, 0], 0.03, 20000, 1e-12)
    assert error[0, 0, 0] <= 1e-9
    np.testing.assert_allclose(cost[0, 0, 0], exact, rtol=1e-6)


@pytest.mark.parametrize("e", [3, 30])
def test_the_kernel_scales_the_coordinates(rust, e):
    x, Z = data(e=e)
    members, counts = split(x, 4)
    factors = 2.0 ** (np.arange(e) % 5 - 2)
    want = solve(rust, Z * factors, members, counts)
    for a, b in zip(solve(rust, Z, members, counts, factors=factors), want):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)
    want = solve(rust, Z / Z.std(axis=0), members, counts)
    for a, b in zip(solve(rust, Z, members, counts, factors=factors, standardize=True), want):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)


def test_a_factor_of_zero_leaves_a_coordinate_out(rust):
    x, Z = data()
    members, counts = split(x, 4)
    wide = np.column_stack([np.full(len(Z), 0.1), Z])
    got = solve(rust, wide, members, counts, factors=np.r_[0, 1, 1, 1], standardize=True)
    for a, b in zip(got, solve(rust, Z, members, counts, standardize=True)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8)


def test_a_small_variance_and_a_resample_of_equal_points_count_as_zero(rust):
    x, Z = data()
    members, counts = split(x, 4)
    for got in (
        solve(rust, 1e-20 * Z, members, counts, least=1e-38),
        solve(rust, Z, np.full_like(members, 7), counts, np.full((1, len(Z)), 7)),
    ):
        assert not any(a.any() for a in got)
