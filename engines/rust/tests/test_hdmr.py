"""Compare the compiled HDMR refits with jaxgsa's Gram-matrix refit, resample by resample, on the same rows."""

import itertools
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

host = pytest.importorskip("jaxgsa.hdmr._resample")


def _case(n=700, m=2, d=3, r=4, *, n_intervals=2, low=0.0, seed=0):
    """Return bases, outputs and rows; the first input fills only ``[low, 1]``."""
    rng = np.random.default_rng(seed)
    x = rng.random((n, d))
    x[:, 0] = low + (1 - low) * x[:, 0]
    m1 = n_intervals + 3
    pairs = np.array(list(itertools.combinations(range(d), 2)))
    products = np.array(list(itertools.product(range(m1), repeat=2)))
    basis = host.build_basis(*map(jnp.asarray, (x, pairs, products)), n_intervals=n_intervals)
    y = np.sin(3 * x[:, :1]) * np.arange(1, m + 1) + x[:, 1:2] * x[:, -1:] * np.arange(m)
    y = y + 5 + 0.1 * rng.normal(size=(n, m))
    return np.asarray(basis), y, rng.integers(0, n, (r, n)).astype(np.int32)


def _by_jax(basis, y, rows, *, inputs, n_intervals=2, max_iter=100, ridge=1e-6):
    f = partial(host.refit, D=inputs, n_intervals=n_intervals, max_iter=max_iter, ridge=ridge)
    f = jax.jit(f)
    draws = [f(jnp.asarray(r), jnp.asarray(basis), jnp.asarray(y)) for r in rows]
    return (np.stack([d[i] for d in draws]) for i in (0, 2))


def _compare(rust, basis, y, rows, tol=1e-7, **options):
    sa, s, ok = rust.hdmr(basis, y, rows, **options)
    assert ok.all()
    for got, want in zip((sa, s), _by_jax(basis, y, rows, **options)):
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, rtol=0, atol=tol)
    return sa, s


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"n_intervals": 1},
        {"n_intervals": 4},
        {"ridge": 0.0},
        {"ridge": 0.01},
        {"max_iter": 0},
        {"max_iter": 1},
    ],
    ids=str,
)
@pytest.mark.parametrize(("n", "m", "d"), [(700, 1, 3), (900, 7, 4), (257, 40, 2)])
def test_every_refit_matches_jaxgsa(rust, n, m, d, options):
    basis, y, rows = _case(n, m, d, n_intervals=options.get("n_intervals", 2))
    _compare(rust, basis, y, rows, inputs=d, **options)


@pytest.mark.parametrize("low", [0.5, 0.9, 0.999])
def test_an_input_that_does_not_fill_its_bounds(rust, low):
    """Needs jaxgsa 9711edd or later: before it, jaxgsa itself was off by up to 5e-5 here."""
    _compare(rust, *_case(800, 3, 4, low=low), inputs=4, tol=1e-6)


def test_rows_outside_the_bounds(rust):
    """The splines of such a row do not add up to the constant of the other rows."""
    x = np.random.default_rng(0).random((600, 3))
    x[3, 0], x[4, 1] = 1.3, -0.2
    y = np.sin(3 * x[:, :1]) + x[:, 1:2] * x[:, 2:]
    rows = np.random.default_rng(1).integers(0, 600, (4, 600)).astype(np.int32)
    assert np.isin([3, 4], rows).all()
    _compare(rust, rust.hdmr_basis(x), y, rows, inputs=3)


def test_a_hard_case_matches_forty_digits(rust):
    want = json.loads(Path(__file__).with_name("exact_hdmr.json").read_text())
    basis, y, rows = _case(**want["case"])
    sa, s, ok = rust.hdmr(basis, y, rows, inputs=want["case"]["d"])
    assert ok.all()
    np.testing.assert_allclose(sa[0, 0], want["Sa"], rtol=0, atol=1e-7)
    np.testing.assert_allclose(s[0, 0], want["S"], rtol=0, atol=1e-7)


def test_few_more_rows_than_columns(rust):
    basis, y, rows = _case(180, 2, 4)
    assert basis.shape[1] < 180
    _compare(rust, basis, y, rows, inputs=4, tol=1e-6)


def test_an_input_that_never_moves_is_left_out(rust):
    basis, y, rows = _case(600, 2, 3, low=1.0)
    sa, _ = _compare(rust, basis, y, rows, inputs=3, tol=1e-6)
    assert (np.abs(sa[..., [0, 3, 4]]) < 1e-6).all()


@pytest.mark.parametrize("scale", [1e-150, 1e-3, 1e150])
def test_the_units_of_the_output_do_not_matter(rust, scale):
    basis, y, rows = _case()
    one = rust.hdmr(basis, y, rows, inputs=3)
    for got, want in zip(_compare(rust, basis, y * scale, rows, inputs=3), one):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-7)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_constant_and_non_finite_outputs(rust, bad):
    basis, y, rows = _case(400, 4, r=8)
    y[:, 0] = 0.1
    y[7, 0] = 0.3
    y[7, 1] = bad
    y[:, 3] = 1e-170 * y[:, 2]  # its variance is below the smallest normal number
    _, s = _compare(rust, basis, y, rows, inputs=3)
    drawn = (rows == 7).any(axis=1)
    assert drawn.any() and not drawn.all()
    np.testing.assert_array_equal(np.isnan(s[:, 0]).all(-1), ~drawn)
    np.testing.assert_array_equal(np.isnan(s[:, 1]).all(-1), drawn)
    assert np.isfinite(s[:, 2]).all() and np.isnan(s[:, 3]).all()


def test_a_failed_factorization_is_reported(rust):
    """Without a ridge, functions that no row reaches leave a block singular."""
    basis, y, rows = _case(600, 2, 3, low=0.95, n_intervals=4)
    sa, s, ok = rust.hdmr(basis, y, rows, inputs=3, n_intervals=4, ridge=0.0)
    assert not ok.any()
    assert np.isnan(sa).all() and np.isnan(s).all()


def test_resamples_do_not_depend_on_their_batch(rust):
    basis, y, rows = _case(300, 2, r=150)
    whole = rust.hdmr(basis, y, rows, inputs=3)
    alone = rust.hdmr(basis, y, rows[-3:], inputs=3)
    for got, want in zip(alone[:2], whole[:2]):
        np.testing.assert_allclose(got, want[-3:], rtol=0, atol=1e-9)


def test_wrong_shapes_are_refused(rust):
    basis, y, rows = _case()
    with pytest.raises(ValueError, match="shapes do not fit"):
        rust.hdmr(basis[:, 1:], y, rows, inputs=3)


@pytest.mark.parametrize("n_intervals", [1, 2, 4])
def test_the_bases_match_jaxgsa(rust, n_intervals):
    x = np.random.default_rng(0).random((300, 4))
    x[0], x[1] = 0.0, 1.0
    x[2, 0], x[3, 1] = 1.2, -0.3
    m1 = n_intervals + 3
    pairs = np.array(list(itertools.combinations(range(4), 2)))
    products = np.array(list(itertools.product(range(m1), repeat=2)))
    want = host.build_basis(*map(jnp.asarray, (x, pairs, products)), n_intervals=n_intervals)
    np.testing.assert_allclose(rust.hdmr_basis(x, n_intervals=n_intervals), want, atol=1e-12)
    first = rust.hdmr_basis(x, n_intervals=n_intervals, pairs=False)
    np.testing.assert_allclose(first, want[:, : 4 * m1], atol=1e-12)
    x[5, 2] = np.inf
    bad = np.isnan(rust.hdmr_basis(x, n_intervals=n_intervals, pairs=False)).any(axis=0)
    np.testing.assert_array_equal(bad, np.arange(4 * m1) % 4 == 2)


@pytest.mark.parametrize("pairs", [False, True])
def test_the_fit_adds_up(rust, pairs):
    basis, y, _ = _case(700, 3, 3)
    basis = basis if pairs else basis[:, :15]
    got = rust.hdmr_fit(basis, y, inputs=3)
    sa, s, _ = rust.hdmr(basis, y, np.arange(700, dtype=np.int32)[None], inputs=3)
    np.testing.assert_allclose(got["Sa"], sa[0], atol=1e-12)
    np.testing.assert_allclose(got["S"], s[0], atol=1e-12)
    fitted = basis @ got["coefficients"].T + got["mean"]
    left = ((y - fitted) ** 2).sum(axis=0) * got["scale"] ** 2
    np.testing.assert_allclose(got["squares"][2], left, rtol=1e-8)
    total = ((y - y.mean(axis=0)) ** 2).sum(axis=0) * got["scale"] ** 2
    np.testing.assert_allclose(got["squares"][0], total, rtol=1e-10)
    np.testing.assert_allclose(got["mean"], y.mean(axis=0), rtol=1e-12)
