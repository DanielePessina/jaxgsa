"""The PAWN kernel against its definition in NumPy: every gap at every output value."""

import numpy as np
import pytest

STATISTICS = {"median": np.median, "max": np.max, "mean": np.mean}


def reference(y, classes, n_classes, statistic):
    at = np.unique(y)
    whole = (y[None] <= at[:, None]).mean(1)
    gaps = []
    for c in range(n_classes):
        own = y[classes == c]
        if own.size >= 2:
            gaps.append(np.abs(whole - (own[None] <= at[:, None]).mean(1)).max())
    return STATISTICS[statistic](gaps) if gaps else np.nan


def compare(rust, Y, classes, rows, n_classes, statistic):
    got = rust.pawn(Y, classes, rows, n_classes=n_classes, statistic=statistic)
    want = [
        [
            [reference(Y[r, s], classes[r, d], n_classes, statistic) for d in range(classes.shape[1])]
            for s in range(Y.shape[1])
        ]
        for r in rows
    ]
    np.testing.assert_allclose(got, want, atol=1e-13)


def data(n=150, s=2, d=3, n_classes=6):
    rng = np.random.default_rng(0)
    return rng, rng.normal(size=(n, s)), rng.integers(-1, n_classes, (n, d))


@pytest.mark.parametrize("statistic", STATISTICS)
@pytest.mark.parametrize("digits", [None, 1, 0])
@pytest.mark.parametrize("r", [1, 3, 9, 12])
def test_resamples_with_and_without_ties(rust, statistic, digits, r):
    rng, Y, classes = data()
    Y = Y if digits is None else np.round(Y, digits)
    compare(rust, Y, classes, rng.integers(0, 150, (r, 150)), 6, statistic)


def test_the_whole_sample_and_more_outputs_than_one_block(rust):
    _, Y, classes = data(n=60, s=70)
    compare(rust, Y, classes, np.arange(60)[None], 6, "median")


def test_each_nan_comes_last_and_is_a_value_of_its_own(rust):
    rng, Y, classes = data()
    rows = rng.integers(0, 150, (3, 150))
    bad = rng.random(Y.shape) < 0.2
    last = np.where(bad, 100 + np.arange(150)[:, None], Y)
    a, b = (rust.pawn(y, classes, rows, n_classes=6, statistic="mean") for y in (np.where(bad, np.nan, Y), last))
    np.testing.assert_allclose(a, b, atol=1e-13)


def test_a_constant_output_is_zero(rust):
    _, Y, classes = data()
    assert not rust.pawn(np.full_like(Y, 0.1), classes, np.arange(150)[None], n_classes=6, statistic="max").any()


def test_classes_with_fewer_than_two_rows_are_left_out(rust):
    rng, Y, _ = data(n=12)
    classes = np.stack([np.arange(12), np.repeat([0, 1, 2], 4), np.full(12, -1)], axis=1)
    compare(
        rust,
        Y,
        classes,
        np.concatenate([np.arange(12)[None], rng.integers(0, 12, (6, 12))]),
        12,
        "median",
    )
    assert np.isnan(rust.pawn(Y, classes, np.arange(12)[None], n_classes=12, statistic="mean")[0, 0, [0, 2]]).all()


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_extreme_scales(rust, scale):
    _, Y, classes = data()
    rows = np.arange(150)[None]
    a, b = (rust.pawn(y, classes, rows, n_classes=6, statistic="mean") for y in (Y, Y * scale))
    np.testing.assert_allclose(a, b, atol=1e-13)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_tiny_samples(rust, n):
    _, Y, classes = data(n=n, n_classes=2)
    compare(rust, Y, classes, np.arange(n)[None], 2, "max")


def test_values_out_of_range_are_refused(rust):
    _, Y, classes = data()
    with pytest.raises(ValueError):
        rust.pawn(Y, classes, np.full((1, 150), 150), n_classes=6, statistic="max")
    with pytest.raises(ValueError):
        rust.pawn(Y, classes, np.arange(150)[None], n_classes=3, statistic="max")
