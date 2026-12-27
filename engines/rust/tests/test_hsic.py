"""Compare the compiled HSIC kernels with jaxgsa's compiled passes on the same permutations, and with exact values."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxgsa.hsic import _analyze as host

NAMES = ("own_y", "own_x", "raw", "counts", "without", "full")


def _data(n=300, d=4, m=3, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, d))
    y = [
        np.sin(6 * x[:, 0]) + x[:, 1 % d] * x[:, -1],
        np.exp(2 * rng.normal(size=n)),
        np.round(3 * x[:, 1 % d]),
    ]
    return x, np.stack([y[i % 3] + (i // 3) * x[:, 0] for i in range(m)], axis=1)


def _permutations(keys, n, b):
    draw = jax.vmap(lambda k: jax.random.permutation(k, n))
    return np.asarray(jax.vmap(lambda k: draw(jax.random.split(k, b)))(keys))


def _both(rust, x, y, *, b=20, bandwidth=1.0, dtype=np.float64):
    """Return the values of jaxgsa and of the engine, in the order of ``NAMES``."""
    x, (y, _) = jnp.asarray(x, dtype), host._scaled_outputs(jnp.asarray(y, dtype))
    n, d = x.shape
    keys = jax.random.split(jax.random.key(0), y.shape[1])
    mx, my = host._medians(x, y)
    want = host._first_order_pass(x, y, mx, my, keys, n_perms=b, bandwidth=bandwidth, chunk=d)
    want += host._total_pass(x, y, mx, my, bandwidth=bandwidth, chunk=d)
    return [np.asarray(v) for v in want], rust.hsic(x, y, _permutations(keys, n, b), bandwidth=bandwidth)


def _compare(rust, x, y, tol=1e-13, **options):
    want, got = _both(rust, x, y, **options)
    for name, a, b in zip(NAMES, want, got):
        assert a.shape == b.shape, name
        if name == "counts":
            np.testing.assert_array_equal(b, a)
        else:
            np.testing.assert_allclose(b, a, rtol=0, atol=tol, err_msg=name)
    return got


@pytest.mark.parametrize("bandwidth", [0.02, 0.3, 1.0, 30.0])
@pytest.mark.parametrize(("n", "d", "m"), [(300, 4, 3), (129, 1, 1), (40, 6, 7)])
def test_every_value_matches_jaxgsa(rust, n, d, m, bandwidth):
    x, y = _data(n, d, m)
    # jaxgsa lets rounding decide ties, so the output with repeated values is checked apart.
    _compare(rust, x, y[:, [i for i in range(m) if i % 3 != 2]], bandwidth=bandwidth)


def test_a_rich_kernel_next_to_smooth_ones(rust):
    """Heavy tails with a narrow width need more columns than the factor may have."""
    x, y = _data(400, 3, 2)
    x[:, 1] = np.argsort(np.argsort(x[:, 1])) ** 3 / 400**3
    _compare(rust, x, y, bandwidth=0.05)


def test_float32_data(rust):
    _compare(rust, *_data(m=2), dtype=np.float32, tol=1e-6)


def test_repeated_values_and_a_constant_input(rust):
    x, y = _data(m=2)
    x[:, 1], x[:, 2] = x[:, 1] > 0.4, 0.5
    want, got = _both(rust, x, y)
    for i in (0, 1, 2, 4, 5):
        np.testing.assert_allclose(got[i], want[i], rtol=0, atol=1e-13)
    assert (got[1][2], got[2][0, 2], got[3][0, 2]) == (0, 0, 20)


@pytest.mark.parametrize("n", [20, 60, 700])
def test_ties_count_as_reached(rust, n):
    """On 0/1 data HSIC depends on the 2 x 2 table alone, so integers decide the ties."""
    rng = np.random.default_rng(n)
    x, y = rng.integers(0, 2, (n, 3)), rng.integers(0, 2, (n, 2))
    perms = _permutations(jax.random.split(jax.random.key(1), 2), n, 300)
    counts = rust.hsic(x, y, perms)[3]
    for t in range(2):
        for j in range(3):
            seen, drawn = (abs(n * (v @ x[:, j]) - v.sum(axis=-1) * x[:, j].sum()) for v in (y[:, t], y[perms[t], t]))
            assert counts[t, j] == (drawn >= seen).sum()


def test_ties_count_as_reached_for_rare_events(rust):
    """Few ones in few rows give the largest rounding spread between tied scores."""
    rng = np.random.default_rng(3)
    for n in (8, 20, 47, 60, 150):
        for a, b in ((1, 1), (2, 3), (3, 2), (5, 3)):
            x, y = np.zeros((n, 1), int), np.zeros((n, 1), int)
            x[rng.permutation(n)[:a]], y[rng.permutation(n)[:b]] = 1, 1
            perms = np.array([rng.permutation(n) for _ in range(300)])
            drawn, seen = (abs(n * (v @ x[:, 0]) - v.sum(axis=-1) * a) for v in (y[perms, 0], y[:, 0]))
            assert rust.hsic(x, y, perms[None])[3][0, 0] == (drawn >= seen).sum(), (
                n,
                a,
                b,
            )


def test_a_wide_kernel_tends_to_the_squared_correlation(rust):
    """jaxgsa's own R2 is off by about 6e-4 at this width."""
    x, y = _data(200, 3, 1)
    own_y, own_x, raw, *_ = rust.hsic(x, y, np.arange(200)[None, None], bandwidth=1e7)
    want = [np.corrcoef(x[:, j], y[:, 0])[0, 1] ** 2 for j in range(3)]
    np.testing.assert_allclose(raw[0] / np.sqrt(own_x * own_y), want, rtol=0, atol=1e-10)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_values_stay_in_their_column(rust, bad):
    x, y = _data(m=2)
    perms = np.stack([np.arange(300)] * 2)[:, None]
    clean = rust.hsic(x, y, perms)
    y[5, 1] = bad
    got = rust.hsic(x, y, perms)
    for i in (0, 2, 4, 5):
        assert np.isnan(got[i][1]).all()
        np.testing.assert_allclose(got[i][0], clean[i][0], rtol=0, atol=1e-13)
    x[3, 2] = bad
    own_y, own_x, raw = rust.hsic(x, y, perms)[:3]
    assert np.isfinite(own_y[0]) and np.isnan(own_x[2]) and np.isnan(raw[0, 2]) and np.isfinite(raw[0, [0, 1, 3]]).all()


def test_width_below_the_smallest_normal_number(rust):
    x = np.array([[0.0], [1.0], [2.0], [5.0]])
    perms = np.array([[[2, 0, 3, 1]]])
    want = rust.hsic(x, x**2, perms)
    got = rust.hsic(x * 2.0**-520, x**2, perms)
    for a, b in zip(got, want, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6)


def test_wrong_shapes_are_refused(rust):
    x, y = _data()
    with pytest.raises(ValueError, match="shapes do not fit"):
        rust.hsic(x, y, np.zeros((1, 5, 300), np.int32))


@pytest.mark.parametrize("scale", [1e-200, 1.0, 1e200])
def test_near_ties_are_found_as_jaxgsa_finds_them(rust, scale):
    rng = np.random.default_rng(5)
    noise = 1e-6 * rng.normal(size=(301, 6))
    spikes = np.where(rng.random(301) < 0.2, 5.0, 0.0)
    values = noise.copy()
    values[:, 0] += spikes  # near-ties
    values[:, 1] = spikes  # exact ties
    values[:, 2] += rng.random(301)
    values[:, 3] = 0.1  # constant
    values[:, 4] += spikes
    values[7, 4], values[8, 4] = np.nan, np.inf
    values[1:, 5] = np.nan
    values *= scale
    assert np.flatnonzero(rust.near_ties(values, 1e-6)).tolist() == host._collapsed_median_labels(values) == [0, 4]
