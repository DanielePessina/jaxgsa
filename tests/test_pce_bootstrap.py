"""The refit of a PCE bootstrap resample, against a QR of the resampled rows."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa.pce import _analyze
from jaxgsa.pce._engine import ridge_qr, whitened_refit

X64 = bool(getattr(jax.config, "jax_enable_x64"))
TOL = 1e-9 if X64 else 2e-3


def _data(N: int, D: int = 3, M: int = 2):
    X = np.random.default_rng(0).random((N, D))
    Y = np.stack([(k + 1) * X[:, 0] ** 2 + X[:, 1] * X[:, 2] for k in range(M)], axis=1)
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(D)})
    return problem, jnp.asarray(X), jnp.asarray(Y)


def _design(problem, X, order):
    X_ref, kinds = _analyze._map_to_reference(X, problem, order)
    return _analyze.build_design_matrix(
        X_ref, _analyze.build_multi_index(X.shape[1], order), kinds, order
    )


@pytest.mark.parametrize("ridge", [None, 0.0, 1e-2])
@pytest.mark.parametrize("N", [60, 400])
def test_refit_equals_the_qr_of_the_resampled_rows(N, ridge):
    problem, X, Y = _data(N)
    Phi = _design(problem, X, 3)
    Q, R = jnp.linalg.qr(Phi)
    for seed in range(5):
        rows = jnp.asarray(np.random.default_rng(seed).integers(0, N, N))
        got, ok = whitened_refit(Q, R, Y, rows, ridge)
        want = ridge_qr(Phi[rows], Y[rows], ridge)
        assert ok
        np.testing.assert_allclose(got[0], want[0], atol=TOL)  # coefficients
        np.testing.assert_allclose(got[1].T @ got[1], want[1].T @ want[1], rtol=1e-3, atol=1e-2)
        np.testing.assert_allclose(got[2], want[2], rtol=1e-3)  # ridge
        np.testing.assert_allclose(got[3], want[3], rtol=1e-2)  # pivot share


def test_a_resample_that_loses_a_direction_is_refused_and_refitted():
    problem, X, Y = _data(60)
    Q, R = jnp.linalg.qr(_design(problem, X, 3))
    rows = jnp.asarray(np.arange(60) % 10)  # 10 distinct rows, 20 terms
    assert not whitened_refit(Q, R, Y, rows, None)[1]
    got = _analyze._resampled_fit(rows, X, Y[:, None, :], Q, R, problem=problem, order=3)
    want = _analyze._resampled_fit(rows, X, Y[:, None, :], problem=problem, order=3)
    for a, b in zip(got, want, strict=True):
        assert np.all(np.isfinite(a))
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("module", ["pce", "shapley"])
def test_intervals_equal_those_of_a_qr_per_resample(module, monkeypatch):
    problem, X, Y = _data(300)
    run = getattr(jaxgsa, module).analyze
    kwargs = {"n_bootstrap": 20, "key": 0, "order": 3, "verbose": False}
    new = run(problem, X, Y, **kwargs)
    monkeypatch.setattr(_analyze, "_bootstrap_operands", lambda problem, X, Y, **k: (X, Y))
    old = run(problem, X, Y, **kwargs)
    for name in ("S1_conf", "ST_conf"):
        np.testing.assert_allclose(
            getattr(new, name), getattr(old, name), atol=1e-10 if X64 else 1e-4
        )


def test_a_row_that_was_not_drawn_does_not_reach_the_fit():
    problem, X, Y = _data(60)
    Q, R = jnp.linalg.qr(_design(problem, X, 2))
    rows = jnp.asarray(np.random.default_rng(0).integers(1, 60, 60))
    got, _ = whitened_refit(Q, R, Y.at[0].set(jnp.nan), rows, None)
    want, _ = whitened_refit(Q, R, Y, rows, None)
    np.testing.assert_allclose(got[0], want[0], atol=TOL)


def test_good_pivots_do_not_hide_a_near_singular_resample():
    problem, X, Y = _data(400)
    Phi = _design(problem, X, 9)
    Q, R = jnp.linalg.qr(Phi)
    rows = np.random.default_rng(0).integers(0, 400, 400)
    drawn = np.asarray(Q, float)[rows]
    G = drawn.T @ drawn
    assert np.diag(np.linalg.cholesky(G)).min() ** 2 > 1e-2
    assert np.linalg.eigvalsh(G)[0] < 1e-5
    got, ok = whitened_refit(Q, R, Y, jnp.asarray(rows), None)
    assert ok == X64  # float32 refits it by QR
    if X64:
        want = ridge_qr(Phi[rows], Y[rows], None)
        np.testing.assert_allclose(got[0], want[0], atol=1e-8)


def test_factors_are_left_out_when_the_fit_streams():
    problem, X, Y = _data(300)
    assert len(_analyze._bootstrap_operands(problem, X, Y[:, None, :])) == 4
    assert len(_analyze._bootstrap_operands(problem, X, Y[:, None, :], batch_size=100)) == 2


@pytest.mark.parametrize(("dtype", "outlier"), [("float32", 1e15), ("float64", 1e130)])
def test_one_large_value_leaves_the_other_resamples_finite(dtype, outlier):
    """A resample without the outlier must not take its global scale."""
    with jax.enable_x64(dtype == "float64"):
        problem, X, Y = _data(300)
        Y = Y.astype(dtype).at[7, 0].set(outlier)
        result = jaxgsa.pce.analyze(
            problem,
            X,
            Y,
            order=2,
            n_bootstrap=20,
            key=0,
            keep_replicates=True,
            verbose=False,
        )
        assert isinstance(result, jaxgsa.pce.PCEResult)
        assert result.ci is not None and result.ci.replicates is not None
        assert np.isfinite(np.asarray(result.ci.replicates["S1"])).all()
