"""The DGSM kernel against its definition in NumPy."""

import numpy as np
import pytest

C, V = np.array([0.1, 1.0, 2.5]), np.array([0.08, 1.0, 3.0])


def data(n=100, s=2, seed=0):
    """Return outputs far from zero, derivatives and resamples."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, s)) + 1e4, rng.normal(size=(n, s, 3)) + 1, rng.integers(0, n, (30, n))


def reference(Y, J, rows, standardize=False):
    """Return the four measures of every resample, each ``(R, S, D)``."""
    y, j = Y[rows], J[rows]
    variance = y.var(axis=1)[..., None]
    nu, mu = (j**2).mean(axis=1), j.mean(axis=1)
    unit = variance if standardize else 1
    return nu / unit, mu / np.sqrt(unit), C * nu / variance, V * mu**2 / variance


@pytest.mark.parametrize("s", [1, 2, 400])
@pytest.mark.parametrize("standardize", [False, True])
def test_the_sample_and_its_resamples(rust, s, standardize):
    Y, J, rows = data(s=s)
    for drawn in (None, rows):
        got, variance, flat = rust.dgsm(Y, J, C, V, rows=drawn, standardize=standardize)
        want = reference(Y, J, np.arange(len(Y))[None] if drawn is None else drawn, standardize)
        for g, w in zip(got, want, strict=True):
            np.testing.assert_allclose(g, w, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(variance, 1 if standardize else Y.var(axis=0), rtol=1e-9)
        assert not flat.any()


def test_one_very_large_output_costs_the_other_resamples_no_digits(rust):
    Y, J, rows = data()
    Y[3, 0] = 1e12
    got, *_ = rust.dgsm(Y, J, C, V, rows=rows)
    np.testing.assert_allclose(got[2], reference(Y, J, rows)[2], rtol=1e-6)


def test_an_output_without_variance(rust):
    Y, J, rows = data(s=3)
    Y[:, 0], Y[:, 1] = 0.1, 1e-170 * Y[:, 1]
    got, variance, flat = rust.dgsm(Y, J, C, V, rows=rows)
    assert flat.tolist() == [True, True, False]
    assert not variance[:2].any()
    for bound in got[2:]:
        assert np.isnan(bound[:, :2]).all() and np.isfinite(bound[:, 2]).all()


def test_rows_outside_the_sample_are_refused(rust):
    Y, J, _ = data()
    with pytest.raises(ValueError):
        rust.dgsm(Y, J, C, V, rows=np.full((1, 100), 100))
