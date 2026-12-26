"""The VKOGA kernels against a plain NumPy version of the one-by-one greedy rule."""

import numpy as np
import pytest

GAMMAS, RIDGES = np.array([0.5, 3.0, 50.0]), np.array([1e-8, 1e-5, 1e-2])


def kernel(a, b, gamma):
    return np.exp(-gamma * ((a[:, None] - b[None]) ** 2).sum(-1))


def greedy(X, Y, gamma, cap, tol_power=5e-8, tol_residual=1e-4):
    """Pick one centre at a time and stop by jaxgsa's rules. Return the rows and the Newton basis."""
    n = len(X)
    V, power, r, picks = np.zeros((n, 0)), np.ones(n), Y.copy(), []
    norm = np.linalg.norm(Y, axis=0)
    norm[norm == 0] = 1
    while len(picks) < cap and np.max(power) > tol_power**2:
        if np.max(np.linalg.norm(r, axis=0) / norm) <= tol_residual:
            break
        i = int(np.argmax(power))
        v = (kernel(X, X[i : i + 1], gamma)[:, 0] - V @ V[i]) / np.sqrt(power[i])
        V = np.column_stack([V, v])
        r = r - np.outer(v, r[i] / v[i])
        picks.append(i)
        power = 1 - (V**2).sum(1)
        power[(X[:, None] == X[picks]).all(-1).any(-1)] = -np.inf
    return np.array(picks, int), V


def solve(V, Y, ridge):
    A = V.T @ V + ridge * np.eye(V.shape[1])
    return np.linalg.solve(A + 1e-8 * np.trace(A) / len(A) * np.eye(len(A)), V.T @ Y)


def data(n=300, d=3, s=1, seed=0):
    X = np.random.default_rng(seed).random((n, d))
    Y = np.stack([np.sin(5 * X[:, 0] + t) + X[:, 1 % d] * X[:, -1] for t in range(s)], 1)
    return X, Y - Y.mean(0)


@pytest.mark.parametrize("gamma", [3.0, 50.0])
@pytest.mark.parametrize(("d", "s", "cap"), [(2, 1, 60), (3, 4, 130), (6, 2, 300)])
def test_fit(rust, gamma, d, s, cap):
    X, Y = data(d=d, s=s)
    picks, V = greedy(X, Y, gamma, cap)
    rows, coef = rust.vkoga_fit(X, Y, gamma, 1e-5, max_centers=cap)
    # Where the power nears rounding level, rounding picks the centre.
    sure = np.append(1 - np.cumsum(V[picks] ** 2, axis=1).diagonal(-1), 0) > 1e-10 if len(picks) > 1 else [True]
    k = int(np.argmin(np.append(sure, False)))
    assert k > 20
    np.testing.assert_array_equal(rows[:k], picks[:k])
    T = np.random.default_rng(1).random((500, d))
    beta = np.linalg.solve(np.tril(V[picks]).T, solve(V, Y, 1e-5))
    want = kernel(T, X[picks], gamma) @ beta
    got = rust.vkoga_eval(T, X[rows], coef, np.zeros(s), gamma)
    np.testing.assert_allclose(got, want, atol=1e-6 * np.abs(want).max())


def test_scores(rust):
    X, Y = data(n=200, s=2)
    fold = np.random.default_rng(3).permutation(200) % 4
    got = rust.vkoga_cv(X, Y, fold, GAMMAS, RIDGES, n_folds=4, max_centers=50)
    assert got.shape == (3, 4, 3, 2)
    for g, gamma in enumerate(GAMMAS):
        for f in range(4):
            a, b = fold != f, fold == f
            picks, V = greedy(X[a], Y[a], gamma, 50)
            for r, ridge in enumerate(RIDGES):
                alpha = np.linalg.solve(np.tril(V[picks]).T, solve(V, Y[a], ridge))
                want = ((Y[b] - kernel(X[b], X[a][picks], gamma) @ alpha) ** 2).sum(0)
                np.testing.assert_allclose(got[g, f, r], want, rtol=1e-5)
    few = rust.vkoga_cv(X, Y, fold, GAMMAS, RIDGES, n_folds=4, max_centers=50, workers=2)
    np.testing.assert_allclose(few, got, rtol=1e-12)


def test_stops_at_the_residual(rust):
    X, _ = data()
    Y = np.stack([X[:, 0] ** 2, X[:, 1]], 1) - 0.4
    picks, _ = greedy(X, Y, 0.5, 300)
    rows, _ = rust.vkoga_fit(X, Y, 0.5, 1e-10, max_centers=300)
    assert 20 < len(picks) < 150
    np.testing.assert_array_equal(rows, picks)


def test_copies_are_picked_once(rust):
    X, Y = data(n=60)
    X, Y = np.repeat(X, 3, axis=0), np.repeat(Y, 3, axis=0)
    rows, coef = rust.vkoga_fit(X, Y, 50.0, 1e-8, max_centers=180)
    assert len(np.unique(X[rows], axis=0)) == len(rows) <= 60
    assert np.isfinite(coef).all()


def test_zero_output(rust):
    X, Y = data()
    rows, coef = rust.vkoga_fit(X, 0 * Y, 3.0, 1e-8, max_centers=20)
    assert len(rows) == len(coef) == 0
    fold = np.arange(300) % 3
    assert (rust.vkoga_cv(X, 0 * Y, fold, GAMMAS, RIDGES, n_folds=3, max_centers=20) == 0).all()
    mixed = np.column_stack([0 * Y[:, 0], Y[:, 0]])
    rows, coef = rust.vkoga_fit(X, mixed, 3.0, 1e-8, max_centers=20)
    assert len(rows) == 20 and (coef[:, 0] == 0).all()


@pytest.mark.parametrize("scale", [1e-150, 1e-6, 1e6, 1e150])
def test_scale(rust, scale):
    X, Y = data()
    rows, coef = rust.vkoga_fit(X, Y, 3.0, 1e-6, max_centers=80)
    rows2, coef2 = rust.vkoga_fit(X, Y * scale, 3.0, 1e-6, max_centers=80)
    np.testing.assert_array_equal(rows2, rows)
    np.testing.assert_allclose(coef2 / scale, coef, rtol=1e-6, atol=1e-6 * np.abs(coef).max())


@pytest.mark.parametrize("group", [1, 7, 128, 700])
def test_group_means(rust, group):
    rng = np.random.default_rng(0)
    U, C, a, mean = (
        rng.random((44800, 4)),
        rng.random((33, 4)),
        rng.normal(size=(33, 3)),
        rng.normal(size=3),
    )
    want = (kernel(U, C, 2.0) @ a + mean).reshape(-1, group, 3).mean(1)
    np.testing.assert_allclose(rust.vkoga_eval(U, C, a, mean, 2.0, group=group), want, rtol=0, atol=1e-12)


def test_wrong_sizes(rust):
    X, _ = data()
    with pytest.raises(RuntimeError):
        rust.vkoga_eval(X, X[:5], np.zeros((4, 1)), np.zeros(1), 1.0)
    with pytest.raises(RuntimeError):
        rust.vkoga_eval(X, X[:5], np.zeros((5, 1)), np.zeros(1), 1.0, group=7)


@pytest.mark.parametrize("bad", ["overflow", "nan"])
def test_an_output_without_a_finite_norm_gets_no_centres(rust, bad):
    rng = np.random.default_rng(0)
    X = rng.random((20, 2))
    Y = np.stack([np.sin(3 * X[:, 0]) + X[:, 1], rng.normal(size=20)], axis=1)
    if bad == "overflow":
        Y[:, 0] *= 1e155
    else:
        Y[3, 0] = np.nan
    rows, coef = rust.vkoga_fit(X, Y, 3.0, 1e-5, max_centers=12)
    assert rows.size == 0 and coef.shape == (0, 2)


def test_a_non_finite_query_point(rust):
    U = np.array([[np.nan, 0.0], [np.inf, 0.0], [0.5, 0.0]])
    out = rust.vkoga_eval(U, np.zeros((1, 2)), np.ones((1, 1)), np.zeros(1), 1.0)[:, 0]
    assert np.isnan(out[0])
    np.testing.assert_allclose(out[1:], [0.0, np.exp(-0.25)], atol=1e-12)
