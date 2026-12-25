"""Compare the Blood refits with jaxgsa's QR path, resample by resample, on the same rows."""

import jax.numpy as jnp
import jaxgsa
import numpy as np
import pytest
from jaxgsa._engines import blood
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
    """Refit each resample by jaxgsa's QR and return the draws as ``blood.pce`` does."""
    draws = []
    for r in rows:
        yr = jnp.asarray(y[r])
        c, factor, lam, share = engine.ridge_qr(jnp.asarray(phi[r]), yr, ridge)
        constant = yr.max(axis=0) == yr.min(axis=0)
        s1, st, s2 = engine.sobol_from_coefficients(c.T, index, constant)
        ratio = engine.ridge_sensitivity(factor, c.T[None], lam, index, constant[None])
        draws.append([np.asarray(v) for v in (s1, st, s2, share, ratio)])
    return [np.stack(v) for v in zip(*draws)]


def _blood(phi, y, rows, index, ridge):
    q, r0 = jnp.linalg.qr(jnp.asarray(phi))
    return blood.pce(q, r0, y, rows, index > 0, ridge=ridge)


def _compare(phi, y, rows, index, *, ridge=None, tol=None):
    want = _by_qr(phi, y, rows, index, ridge)
    got = _blood(phi, y, rows, index, ridge)
    tol = tol or TOL[y.dtype.type]
    assert got[0].dtype == y.dtype
    assert (got[5] > LEAST[y.dtype.type]).all()
    for g, w in zip(got[:3], want[:3]):
        assert g.shape == w.shape
        np.testing.assert_allclose(g, w, rtol=0, atol=tol)
    np.testing.assert_allclose(got[3], want[3], rtol=max(tol, 1e-8))
    np.testing.assert_allclose(got[4], want[4], rtol=1e-3, atol=tol)
    return got


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("ridge", [None, 0.0, 1e-3, 30.0])
@pytest.mark.parametrize(("n", "m", "order"), [(300, 1, 3), (700, 7, 3), (256, 3, 1), (257, 40, 2)])
def test_every_refit_matches_qr(dtype, ridge, n, m, order):
    _compare(*_case(n, m, order, 5, dtype), ridge=ridge)


def test_shapley_effects_split_each_term_equally_between_its_inputs():
    phi, y, rows, index = _case(400, 3, 4, 3, np.float64, d=4)
    got = _blood(phi, y, rows, index, 0.0)[6]
    held = index[1:] > 0
    for r, sh in zip(rows, got):
        variance = np.linalg.lstsq(phi[r], y[r], rcond=None)[0][1:] ** 2
        want = (variance / held.sum(axis=1)[:, None]).T @ held / variance.sum(axis=0)[:, None]
        np.testing.assert_allclose(sh, want, atol=1e-10)
        np.testing.assert_allclose(sh.sum(axis=1), 1)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_leaving_out_the_pairs_changes_nothing_else(dtype):
    phi, y, rows, index = _case(300, 3, 3, 4, dtype)
    q, r0 = jnp.linalg.qr(jnp.asarray(phi))
    full = blood.pce(q, r0, y, rows, index > 0)
    less = blood.pce(q, r0, y, rows, index > 0, second=False)
    assert less[2] is None
    for i in (0, 1, 3, 4, 5, 6):
        np.testing.assert_allclose(less[i], full[i], rtol=1e-6)


def test_margin_is_a_lower_bound_on_the_smallest_eigenvalue():
    phi, y, rows, index = _case(500, 1, 6, 6, np.float64, d=3)
    q = np.asarray(jnp.linalg.qr(jnp.asarray(phi))[0])
    got = _blood(phi, y, rows, index, None)[5]
    for r, margin in zip(rows, got):
        smallest = np.linalg.eigvalsh(q[r].T @ q[r])[0]
        inverse = np.abs(np.linalg.inv(np.linalg.cholesky(q[r].T @ q[r])))
        np.testing.assert_allclose(margin, 1 / (inverse.sum(axis=0).max() * inverse.sum(axis=1).max()), rtol=1e-6)
        assert 0 < margin <= smallest


@pytest.mark.parametrize(("dtype", "tol"), [(np.float32, 5e-5), (np.float64, 1e-10)])
def test_resamples_that_nearly_lose_a_direction_match_qr(dtype, tol):
    """455 terms on 1600 rows. Without its refinement step, float32 is off by 1e-3 here."""
    phi, y, rows, index = _case(1600, 2, 12, 6, dtype, d=3)
    want = _by_qr(phi.astype(float), y.astype(float), rows, index, None)
    got = _blood(phi, y, rows, index, None)
    assert (got[5][1:] < 1e-2).all() and (got[5][1:] > LEAST[dtype]).any()
    np.testing.assert_allclose(got[1], want[1], rtol=0, atol=tol)


def test_a_very_large_ridge_matches_qr():
    _compare(*_case(300, 2, 3, 5, np.float64), ridge=1e5)


def test_a_ridge_that_decides_directions_of_the_fit_asks_for_qr():
    phi, y, rows, index = _case(1500, 2, 4, 3, np.float64, high=0.1)
    assert np.isnan(_blood(phi, y, rows, index, 1.0)[5]).all()


def test_one_input_and_only_a_constant_term():
    _compare(*_case(100, 2, 3, 4, np.float64, d=3))
    phi, y, rows, index = _case(100, 2, 1, 4, np.float64, d=3)
    got = _blood(phi[:, :1], y, rows, index[:1], None)
    assert np.isnan(got[0]).all() and np.isnan(got[1]).all() and np.isfinite(got[5]).all()


@pytest.mark.parametrize(("low", "high", "order"), [(0.0, 0.3, 4), (0.4, 0.6, 3), (0.495, 0.505, 2)])
def test_inputs_that_do_not_fill_their_bounds_match_qr(low, high, order):
    """The design is ill-conditioned here, and the default ridge rule has to see it."""
    phi, y, rows, index = _case(1500, 2, order, 4, np.float64, low=low, high=high)
    assert np.linalg.cond(phi) > 100
    _compare(phi, y, rows, index, tol=1e-7)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_outputs_are_nan_and_do_not_touch_the_ratio(dtype):
    phi, y, rows, index = _case(300, 4, 2, 4, dtype)
    y[:, 1] = 0.3
    y[:, 2] = 0.1
    y[7, 2] = 0.3
    rows[2] = np.where(rows[2] == 7, 8, rows[2])
    got = _compare(phi, y, rows, index)
    assert np.isnan(got[0][:, 1]).all() and np.isnan(got[1][2, 2]).all() and np.isfinite(got[1][0, 2]).all()


def test_non_finite_output_affects_only_its_column_and_the_resamples_that_draw_it():
    phi, y, rows, index = _case(300, 3, 2, 6, np.float64)
    clean = _blood(phi, y, rows, index, None)
    rows[3] = np.where(rows[3] == 7, 8, rows[3])
    clean = _blood(phi, y, rows, index, None)
    for bad in (np.nan, np.inf):
        dirty = y.copy()
        dirty[7, 1] = bad
        got = _blood(phi, dirty, rows, index, None)
        drawn = (rows == 7).any(axis=1)
        assert np.isnan(got[1][drawn, 1]).all() and not drawn[3]
        np.testing.assert_allclose(got[1][~drawn], clean[1][~drawn], rtol=1e-12)
        np.testing.assert_allclose(got[1][:, [0, 2]], clean[1][:, [0, 2]], rtol=1e-12)
        assert np.isfinite(got[4]).all()


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_singular_resample_asks_for_qr_and_leaves_the_others_alone(dtype):
    """Fewer distinct rows than terms: the margin is NaN or tiny, never large."""
    phi, y, rows, index = _case(300, 2, 3, 5, dtype)
    clean = _blood(phi, y, rows, index, None)
    rows[2] = rows[2] % 20
    got = _blood(phi, y, rows, index, None)
    assert not got[5][2] > LEAST[dtype]
    keep = [0, 1, 3, 4]
    np.testing.assert_allclose(got[1][keep], clean[1][keep], rtol=1e-6)


def test_wrong_sizes_and_rows_are_refused():
    phi, y, rows, index = _case(100, 2, 2, 3, np.float64)
    q, r0 = (np.asarray(a) for a in jnp.linalg.qr(jnp.asarray(phi)))
    with pytest.raises(ValueError):
        blood.pce(q[:-1], r0, y, rows, index > 0)
    rows[1, 5] = 100
    with pytest.raises(RuntimeError):
        blood.pce(q, r0, y, rows, index > 0)
