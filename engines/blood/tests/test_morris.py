"""The Morris kernel against its definition in NumPy."""

import numpy as np
import pytest


def design(r, d=3, s=2, seed=0):
    """Return outputs of a radial-like design with its rows and steps."""
    rng = np.random.default_rng(seed)
    base = np.arange(r)[:, None] * (d + 1)
    before = base + np.arange(d)
    return rng, rng.normal(size=(r * (d + 1), s)) + 3, before + 1, before, rng.choice([-0.5, 0.5, 0.75], (r, d))


def reference(Y, after, before, delta, rows):
    e = ((Y[after] - Y[before]) / delta[..., None])[rows]  # (R, r, D, S)
    return [np.swapaxes(m, 1, 2) for m in (e.mean(1), np.abs(e).mean(1), e.std(1, ddof=1))]


def compare(gb, Y, after, before, delta, rows, **tolerance):
    got = gb.morris(Y, after, before, delta, rows)
    for g, w in zip(got, reference(Y, after, before, delta, rows), strict=True):
        np.testing.assert_allclose(g, w, **({"rtol": 1e-11, "atol": 1e-12} | tolerance))


@pytest.mark.parametrize("r", [2, 5, 64, 500])
@pytest.mark.parametrize("s", [1, 3, 300])
def test_the_whole_design(gb, r, s):
    _, *data = design(r, s=s)
    compare(gb, *data, np.arange(r)[None])


@pytest.mark.parametrize("r", [2, 5, 64])
@pytest.mark.parametrize("many", [3, 200])
def test_resamples(gb, r, many):
    rng, *data = design(r)
    compare(gb, *data, rng.integers(0, r, (many, r)))


@pytest.mark.parametrize("extra", [1e4, 1e8, 1e12])
def test_one_large_effect_costs_the_other_resamples_no_digits(gb, extra):
    rng, Y, *data = design(64)
    Y[1, 0] += extra
    compare(gb, Y, *data, rng.integers(0, 64, (100, 64)), rtol=1e-9)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_bad_output_reaches_only_the_resamples_that_draw_it(gb, bad):
    rng, Y, *data = design(40)
    Y[5 * 4, 0] = bad  # the first point of trajectory 5
    rows = rng.integers(0, 40, (100, 40))
    hit = (rows == 5).any(1)
    assert 0 < hit.sum() < 100
    for m in gb.morris(Y, *data, rows):
        np.testing.assert_array_equal(np.isfinite(m[:, 0, 0]), ~hit)
        assert np.isfinite(m[:, 0, 1:]).all() and np.isfinite(m[:, 1]).all()


@pytest.mark.parametrize("scale", [1e-150, 1e200])
def test_extreme_scales(gb, scale):
    rng, Y, *data = design(40)
    rows = rng.integers(0, 40, (20, 40))
    for large, plain in zip(gb.morris(Y * scale, *data, rows), gb.morris(Y, *data, rows), strict=True):
        np.testing.assert_allclose(large / scale, plain, rtol=1e-9, atol=1e-12)


def test_a_variance_below_the_type_of_the_outputs_is_zero(gb):
    _, Y, *data = design(20)
    rows = np.arange(20)[None]
    assert not gb.morris((Y * 1e-21).astype(np.float32), *data, rows)[2].any()
    assert gb.morris(Y * 1e-21, *data, rows)[2].all()


def test_spread_divides_the_outputs(gb):
    _, Y, *data = design(20)
    rows, spread = np.arange(20)[None], np.array([2.0, 0.1])
    got, want = gb.morris(Y, *data, rows, spread=spread), gb.morris(Y / spread, *data, rows)
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-12)


def test_rows_outside_the_design_are_refused(gb):
    _, *data = design(10)
    with pytest.raises(ValueError):
        gb.morris(*data, np.full((1, 10), 10))
