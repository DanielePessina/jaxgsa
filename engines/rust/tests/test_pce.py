"""Compare the compiled refits with jaxgsa's QR path, resample by resample, on the same rows."""

import jax.numpy as jnp
import jaxgsa
import numpy as np
import pytest
from jaxgsa.pce import _analyze as host
from jaxgsa.pce import _engine as engine

TOL = {np.float32: 1e-4, np.float64: 1e-10}
LEAST = {np.float32: 3e-5, np.float64: 1e-7}  # below this margin, jaxgsa refits by QR
D = 4


def _case(n, m, order, r, dtype, *, d=D, low=0.0, high=1.0, seed=0):
    """Return the design matrix, outputs, resample rows and multi-index; inputs fill ``[low, high]``."""
    rng = np.random.default_rng(seed)
    x = low + (high - low) * rng.random((n, d))
    problem = jaxgsa.Problem([f"x{i}" for i in range(d)], [(0.0, 1.0)] * d)
    index = engine.build_multi_index(d, order)
    reference, family = host._map_to_reference(jnp.asarray(x, dtype), problem, order)
    phi = np.asarray(engine.build_design_matrix(reference, index, family, order))
    y = np.stack(
        [
            (i % 5 + 1) * x[:, 0] ** 2 + x[:, 1] * x[:, i % d] + np.sin(5 * x[:, 2]) + 0.1 * rng.normal(size=n)
            for i in range(m)
        ],
        axis=1,
    ).astype(dtype)
    rows = np.vstack([np.arange(n), rng.integers(0, n, (r - 1, n))]).astype(np.int32)
    return phi, y, rows, np.asarray(index)


def _by_qr(phi, y, rows, index, ridge):
    """Refit each resample by jaxgsa's QR and return the draws as ``rust.pce`` does."""
    draws = []
    for r in rows:
        yr = jnp.asarray(y[r])
        c, factor, lam, share = engine.ridge_qr(jnp.asarray(phi[r]), yr, ridge)
        constant = yr.max(axis=0) == yr.min(axis=0)
        s1, st, s2 = engine.sobol_from_coefficients(c.T, index, constant)
        ratio = engine.ridge_sensitivity(factor, c.T[None], lam, index, constant[None])
        draws.append([np.asarray(v) for v in (s1, st, s2, share, ratio)])
    return [np.stack(v) for v in zip(*draws)]


def _refit(rust, phi, y, rows, index, ridge):
    q, r0 = jnp.linalg.qr(jnp.asarray(phi))
    return rust.pce(q, r0, y, rows, index > 0, ridge=ridge)


def _compare(rust, phi, y, rows, index, *, ridge=None, tol=None):
    want = _by_qr(phi, y, rows, index, ridge)
    got = _refit(rust, phi, y, rows, index, ridge)
    tol = tol or TOL[y.dtype.type]
    assert got["S1"].dtype == y.dtype
    assert (got["margin"] > LEAST[y.dtype.type]).all()
    for g, w in zip((got[name] for name in ("S1", "ST", "S2")), want[:3]):
        assert g.shape == w.shape
        np.testing.assert_allclose(g, w, rtol=0, atol=tol)
    np.testing.assert_allclose(got["share"], want[3], rtol=max(tol, 1e-8))
    np.testing.assert_allclose(got["ratio"], want[4], rtol=1e-3, atol=tol)
    return got


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ridge", [None, 0.0, 1e-3, 30.0])
@pytest.mark.parametrize(("n", "m", "order"), [(300, 1, 3), (700, 7, 3), (256, 3, 1), (257, 40, 2)])
def test_every_refit_matches_qr(rust, dtype, ridge, n, m, order):
    _compare(rust, *_case(n, m, order, 5, dtype), ridge=ridge)


def test_shapley_effects_split_each_term_equally_between_its_inputs(rust):
    phi, y, rows, index = _case(400, 3, 4, 3, np.float64, d=4)
    got = _refit(rust, phi, y, rows, index, 0.0)["Sh"]
    held = index[1:] > 0
    for r, sh in zip(rows, got):
        variance = np.linalg.lstsq(phi[r], y[r], rcond=None)[0][1:] ** 2
        want = (variance / held.sum(axis=1)[:, None]).T @ held / variance.sum(axis=0)[:, None]
        np.testing.assert_allclose(sh, want, atol=1e-10)
        np.testing.assert_allclose(sh.sum(axis=1), 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_leaving_out_the_pairs_changes_nothing_else(rust, dtype):
    phi, y, rows, index = _case(300, 3, 3, 4, dtype)
    q, r0 = jnp.linalg.qr(jnp.asarray(phi))
    full = rust.pce(q, r0, y, rows, index > 0)
    less = rust.pce(q, r0, y, rows, index > 0, second=False)
    assert less["S2"] is None
    for i in ("S1", "ST", "Sh", "share", "ratio", "margin"):
        np.testing.assert_allclose(less[i], full[i], rtol=1e-6)


def test_margin_is_a_lower_bound_on_the_smallest_eigenvalue(rust):
    phi, y, rows, index = _case(500, 1, 6, 6, np.float64, d=3)
    q = np.asarray(jnp.linalg.qr(jnp.asarray(phi))[0])
    got = _refit(rust, phi, y, rows, index, None)["margin"]
    for r, margin in zip(rows, got):
        smallest = np.linalg.eigvalsh(q[r].T @ q[r])[0]
        inverse = np.abs(np.linalg.inv(np.linalg.cholesky(q[r].T @ q[r])))
        np.testing.assert_allclose(margin, 1 / (inverse.sum(axis=0).max() * inverse.sum(axis=1).max()), rtol=1e-6)
        assert 0 < margin <= smallest


@pytest.mark.parametrize(("dtype", "tol"), [(np.float32, 5e-5), (np.float64, 1e-10)])
def test_resamples_that_nearly_lose_a_direction_match_qr(rust, dtype, tol):
    """455 terms on 1600 rows. Without its refinement step, float32 is off by 1e-3 here."""
    phi, y, rows, index = _case(1600, 2, 12, 6, dtype, d=3)
    want = _by_qr(phi.astype(float), y.astype(float), rows, index, None)
    got = _refit(rust, phi, y, rows, index, None)
    assert (got["margin"][1:] < 1e-2).all() and (got["margin"][1:] > LEAST[dtype]).any()
    np.testing.assert_allclose(got["ST"], want[1], rtol=0, atol=tol)


def test_a_very_large_ridge_matches_qr(rust):
    _compare(rust, *_case(300, 2, 3, 5, np.float64), ridge=1e5)


def test_a_ridge_that_decides_directions_of_the_fit_asks_for_qr(rust):
    phi, y, rows, index = _case(1500, 2, 4, 3, np.float64, high=0.1)
    assert np.isnan(_refit(rust, phi, y, rows, index, 1.0)["margin"]).all()


def test_one_input_and_only_a_constant_term(rust):
    _compare(rust, *_case(100, 2, 3, 4, np.float64, d=3))
    phi, y, rows, index = _case(100, 2, 1, 4, np.float64, d=3)
    got = _refit(rust, phi[:, :1], y, rows, index[:1], None)
    assert np.isnan(got["S1"]).all() and np.isnan(got["ST"]).all() and np.isfinite(got["margin"]).all()


@pytest.mark.parametrize(("low", "high", "order"), [(0.0, 0.3, 4), (0.4, 0.6, 3), (0.495, 0.505, 2)])
def test_inputs_that_do_not_fill_their_bounds_match_qr(rust, low, high, order):
    """The design is ill-conditioned here, and the default ridge rule has to see it."""
    phi, y, rows, index = _case(1500, 2, order, 4, np.float64, low=low, high=high)
    assert np.linalg.cond(phi) > 100
    _compare(rust, phi, y, rows, index, tol=1e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_outputs_are_nan_and_do_not_touch_the_ratio(rust, dtype):
    phi, y, rows, index = _case(300, 4, 2, 4, dtype)
    y[:, 1] = 0.3
    y[:, 2] = 0.1
    y[7, 2] = 0.3
    rows[2] = np.where(rows[2] == 7, 8, rows[2])
    got = _compare(rust, phi, y, rows, index)
    assert np.isnan(got["S1"][:, 1]).all() and np.isnan(got["ST"][2, 2]).all() and np.isfinite(got["ST"][0, 2]).all()


def test_non_finite_output_affects_only_its_column_and_the_resamples_that_draw_it(rust):
    phi, y, rows, index = _case(300, 3, 2, 6, np.float64)
    clean = _refit(rust, phi, y, rows, index, None)
    rows[3] = np.where(rows[3] == 7, 8, rows[3])
    clean = _refit(rust, phi, y, rows, index, None)
    for bad in (np.nan, np.inf):
        dirty = y.copy()
        dirty[7, 1] = bad
        got = _refit(rust, phi, dirty, rows, index, None)
        drawn = (rows == 7).any(axis=1)
        assert np.isnan(got["ST"][drawn, 1]).all() and not drawn[3]
        np.testing.assert_allclose(got["ST"][~drawn], clean["ST"][~drawn], rtol=1e-12)
        np.testing.assert_allclose(got["ST"][:, [0, 2]], clean["ST"][:, [0, 2]], rtol=1e-12)
        assert np.isfinite(got["ratio"]).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_singular_resample_asks_for_qr_and_leaves_the_others_alone(rust, dtype):
    """Fewer distinct rows than terms: the margin is NaN or tiny, never large."""
    phi, y, rows, index = _case(300, 2, 3, 5, dtype)
    clean = _refit(rust, phi, y, rows, index, None)
    rows[2] = rows[2] % 20
    got = _refit(rust, phi, y, rows, index, None)
    assert not got["margin"][2] > LEAST[dtype]
    keep = [0, 1, 3, 4]
    np.testing.assert_allclose(got["ST"][keep], clean["ST"][keep], rtol=1e-6)


def test_wrong_sizes_and_rows_are_refused(rust):
    phi, y, rows, index = _case(100, 2, 2, 3, np.float64)
    q, r0 = (np.asarray(a) for a in jnp.linalg.qr(jnp.asarray(phi)))
    with pytest.raises(ValueError):
        rust.pce(q[:-1], r0, y, rows, index > 0)
    rows[1, 5] = 100
    with pytest.raises(RuntimeError):
        rust.pce(q, r0, y, rows, index > 0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ridge", [None, 0.0, 1e-3])
@pytest.mark.parametrize(("n", "order"), [(300, 3), (45, 3), (36, 3)])
def test_the_fit_matches_jaxgsa(rust, dtype, ridge, n, order):
    phi, y, _, index = _case(n, 3, order, 1, dtype)
    y[:, 2] = 0.1
    got = rust.pce_fit(phi, y, index > 0, ridge=ridge)
    (c, share, ratio, s1, st, s2) = _point_by_jax(phi, y, index, ridge)
    tol = 2e-3 if dtype == np.float32 else 1e-8
    np.testing.assert_allclose(got["coefficients"], c, atol=tol)
    for name, want in (("S1", s1), ("ST", st), ("S2", s2)):
        np.testing.assert_allclose(got[name], want, atol=tol)
    np.testing.assert_allclose(got["share"], share, rtol=1e-3)
    np.testing.assert_allclose(got["ratio"], ratio, rtol=1e-2, atol=tol)
    np.testing.assert_allclose(got["Q"] @ got["R0"], phi, atol=1e-5 if dtype == np.float32 else 1e-12)


def _point_by_jax(phi, y, index, ridge):
    c, factor, lam, share = engine.ridge_qr(jnp.asarray(phi), jnp.asarray(y), ridge)
    constant = y.max(axis=0) == y.min(axis=0)
    ratio = engine.ridge_sensitivity(factor, c.T[None], lam, index, jnp.asarray(constant)[None])
    return c.T, share, ratio, *engine.sobol_from_coefficients(c.T, index, jnp.asarray(constant))


def test_the_leave_one_out_error_is_that_of_refits(rust):
    phi, y, _, index = _case(60, 2, 2, 1, np.float64)
    got = rust.pce_fit(phi, y, index > 0, ridge=0.0)
    left = np.empty_like(y)
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        left[i] = y[i] - phi[i] @ np.linalg.lstsq(phi[keep], y[keep], rcond=None)[0]
    np.testing.assert_allclose(got["loo"], np.sqrt((left**2).mean(axis=0)), rtol=1e-8)
    inside = y - phi @ got["coefficients"].T
    np.testing.assert_allclose(got["rmse"], np.sqrt((inside**2).mean(axis=0)), rtol=1e-8)
