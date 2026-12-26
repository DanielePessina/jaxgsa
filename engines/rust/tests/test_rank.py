"""The rank kernel against its definition in NumPy."""

import numpy as np
import pytest


def reference(x, y):
    """Lag-one autocovariance of `y` along `x` over its variance; ties keep their order."""
    c = y - y.mean()
    s = c[np.argsort(x, kind="stable")]
    return (s * np.roll(s, -1)).mean() / (c**2).mean()


def compare(rust, X, Y, rows, **tolerance):
    got = rust.rank(X, Y, rows)
    want = [[[reference(X[r, d], Y[r, s]) for d in range(X.shape[1])] for s in range(Y.shape[1])] for r in rows]
    np.testing.assert_allclose(got, want, **({"atol": 1e-12} | tolerance))


def data(n, d=3, s=2, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    return rng, X, np.sin(5 * X[:, :1]) * np.arange(1, s + 1) + rng.normal(size=(n, s))


@pytest.mark.parametrize("n", [2, 3, 5, 6, 200])
def test_the_whole_sample(rust, n):
    _, X, Y = data(n)
    compare(rust, X, Y, np.arange(n)[None])


@pytest.mark.parametrize("ties", ["none", "some", "all"])
@pytest.mark.parametrize("r", [1, 3, 20])
@pytest.mark.parametrize("s", [1, 70])
def test_subsamples(rust, ties, r, s):
    rng, X, Y = data(150, s=s)
    if ties == "some":
        X[:, 1] = np.round(X[:, 1], 1)
        X[3, 0] = X[90, 0]
    elif ties == "all":
        X[:] = 0.5
    compare(rust, X, Y, np.array([rng.permutation(150)[:117] for _ in range(r)]))


def test_signed_zeros_and_nan_inputs_are_ties(rust):
    _, X, Y = data(30)
    X[:10, 0], X[10:20, 0] = 0.0, -0.0
    X[[4, 11, 25], 1] = np.nan
    X[7, 1], X[8, 1] = np.inf, -np.inf
    compare(rust, X, Y, np.arange(30)[::-1][None])


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_extreme_scales(rust, scale):
    _, X, Y = data(100)
    rows = np.arange(100)[None]
    np.testing.assert_allclose(rust.rank(X, Y * scale, rows), rust.rank(X, Y, rows), rtol=1e-10)


def test_a_far_offset(rust):
    _, X, Y = data(100)
    rows = np.arange(100)[None]
    np.testing.assert_allclose(rust.rank(X, Y + 1e8, rows), rust.rank(X, Y, rows), atol=1e-6)


def test_constant_and_nan_outputs(rust):
    _, X, Y = data(50, s=3)
    Y[:, 0], Y[4, 1] = 0.1, np.nan
    out = rust.rank(X, Y, np.arange(50)[None])[0]
    assert np.isnan(out[:2]).all() and np.isfinite(out[2]).all()


def test_rows_outside_the_sample_are_refused(rust):
    _, X, Y = data(10)
    with pytest.raises(ValueError):
        rust.rank(X, Y, np.array([[0, 10]]))


def test_a_variance_below_the_type_of_the_outputs_is_zero(rust):
    X = np.random.default_rng(0).random((32, 2))
    Y = 1e-19 * np.sin(6 * X[:, :1])
    rows = np.arange(32)[None]
    assert np.isnan(rust.rank(X, Y.astype(np.float32), rows)).all()
    assert np.isfinite(rust.rank(X, Y, rows)).all()
