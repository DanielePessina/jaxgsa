"""The DGSM kernel against its definition in NumPy."""

import numpy as np
import pytest

C, V = np.array([0.1, 1.0, 2.5]), np.array([0.08, 1.0, 3.0])


def data(n=100, s=2, seed=0):
    """Return outputs far from zero, derivatives and resamples."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, s)) + 1e4, rng.normal(size=(n, s, 3)) + 1, rng.integers(0, n, (30, n))


def reference(Y, J, rows, standardize=False):
    """Return the four measures of every resample, each ``(R, S, D)``, and the variance."""
    y, j = Y[rows], J[rows]
    variance = y.var(axis=1)[..., None]
    nu, mu = (j**2).mean(axis=1), j.mean(axis=1)
    unit = variance if standardize else 1
    bounds = C * nu / variance, V * mu**2 / variance
    return nu / unit, mu / np.sqrt(unit), *bounds, (variance / unit)[..., 0]


@pytest.mark.parametrize("s", [1, 2, 400])
@pytest.mark.parametrize("standardize", [False, True])
def test_the_sample_and_its_resamples(rust, s, standardize):
    Y, J, rows = data(s=s)
    for drawn in (np.arange(len(Y))[None], rows):
        got = rust.dgsm(Y, J, drawn, C, V, standardize=standardize)
        for g, w in zip(got, reference(Y, J, drawn, standardize), strict=True):
            np.testing.assert_allclose(g, w, rtol=1e-9, atol=1e-11)


def test_one_very_large_output_costs_the_other_resamples_no_digits(rust):
    Y, J, rows = data()
    Y[3, 0] = 1e12
    got = rust.dgsm(Y, J, rows, C, V)
    np.testing.assert_allclose(got[2], reference(Y, J, rows)[2], rtol=1e-6)


def test_an_output_without_variance(rust):
    Y, J, rows = data(s=3)
    Y[:, 0], Y[:, 1] = 0.1, 1e-170 * Y[:, 1]
    *_, upper, lower, variance = rust.dgsm(Y, J, rows, C, V)
    assert not variance[:, :2].any() and variance[:, 2].all()
    for bound in (upper, lower):
        assert np.isnan(bound[:, :2]).all() and np.isfinite(bound[:, 2]).all()


def test_rows_outside_the_sample_are_refused(rust):
    Y, J, _ = data()
    with pytest.raises(ValueError):
        rust.dgsm(Y, J, np.full((1, 100), 100), C, V)
