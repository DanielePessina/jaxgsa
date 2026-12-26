"""The HDMR refit of a resample from one Gram matrix, against a full fit."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa.hdmr import _analyze, _resample

FIELDS = ("Sa", "Sb", "S", "ST")


def _data(D: int = 3, N: int = 400, shape: tuple[int, ...] = (2,), low: float = 0.0):
    rng = np.random.default_rng(0)
    X = rng.random((N, D))
    X[:, 0] = low + (1 - low) * X[:, 0]
    c = np.arange(1, 1 + int(np.prod(shape)))
    Y = np.sin(3 * X[:, :1]) * c + X[:, 1:2] * X[:, 2:3] + 0.1 * rng.normal(size=(N, 1)) + 5
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(D)})
    return problem, jnp.asarray(X), jnp.asarray(Y.reshape(N, *shape))


def _both(problem, X, Y, **options: Any):
    """Return the refit from the Gram matrix and the full fit, for three resamples."""
    fit = {k: options[k] for k in ("order", "n_intervals") if k in options}
    basis = _analyze._bootstrap_basis(problem, X, Y, **fit)
    assert basis
    kwargs: dict[str, Any] = {"order": 2, "max_iter": 100, "n_intervals": 2, "ridge": 1e-6}
    kwargs |= {"slice_chunk_size": None, "batch_size": None, "problem": problem} | options
    for seed in range(3):
        rows = jnp.asarray(np.random.default_rng(seed).integers(0, len(X), len(X)))
        yield (
            _analyze._hdmr_replicate(rows, X, Y, *basis, **kwargs),
            _analyze._hdmr_replicate(rows, X, Y, **kwargs),
        )


@pytest.mark.parametrize(
    "options",
    [{}, {"n_intervals": 1}, {"n_intervals": 4}, {"ridge": 0.0}, {"ridge": 0.01}, {"max_iter": 1}],
    ids=str,
)
@pytest.mark.parametrize("shape", [(), (2,), (3, 2)])
def test_refit_equals_a_full_fit(shape, options):
    with jax.enable_x64(True):
        for got, want in _both(*_data(N=700, shape=shape), **options):
            for name in FIELDS:
                assert got[name].shape == want[name].shape
                np.testing.assert_allclose(got[name], want[name], atol=1e-7, err_msg=name)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    "options",
    [{}, {"n_intervals": 1}, {"n_intervals": 4}, {"ridge": 0.0}, {"ridge": 0.01}, {"max_iter": 1}],
    ids=str,
)
@pytest.mark.parametrize("shape", [(), (2,), (3, 3)])
def test_first_order_refit_equals_a_full_fit(shape, options, dtype, monkeypatch):
    monkeypatch.setattr(_resample, "_SLICES", 4)  # blocks of outputs, and a short last one
    with jax.enable_x64(dtype == "float64"):
        # Without a ridge, an input that does not fill its bounds gives NaN.
        problem, X, Y = _data(D=4, N=700, shape=shape, low=0.5 if options.get("ridge") != 0 else 0)
        X, Y = X.astype(dtype), Y.astype(dtype)
        for got, want in _both(problem, X, Y, order=1, **options):
            for name in FIELDS:
                assert got[name].shape == want[name].shape and got[name].dtype == dtype
                assert np.isfinite(got[name]).all()
                # Against float64, both float32 fits have errors of up to 1.6e-5.
                tol = 5e-5 if dtype == "float32" else 1e-10
                np.testing.assert_allclose(got[name], want[name], atol=tol, err_msg=name)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_first_order_refit_next_to_extreme_values(dtype):
    """One extreme output that a resample misses, a large offset, and heavy tails."""
    with jax.enable_x64(dtype == "float64"):
        problem, X, Y = _data(shape=(4,))
        noise = np.random.default_rng(1).standard_cauchy(len(X))
        Y = Y.at[7, 0].set(1e6).at[:, 1].add(1e3).at[:, 2].add(noise).at[:, 3].multiply(1e15)
        for got, want in _both(problem, X.astype(dtype), Y.astype(dtype), order=1):
            for name in FIELDS:
                tol = 2e-3 if dtype == "float32" else 1e-9
                np.testing.assert_allclose(got[name], want[name], atol=tol, err_msg=name)


def test_the_intervals_of_an_order_1_fit_do_not_change(monkeypatch):
    with jax.enable_x64(True):
        problem, X, Y = _data()

        def run():
            fit = {"order": 1, "n_bootstrap": 12, "key": 0, "verbose": False}
            hdmr = jaxgsa.hdmr.analyze(problem, X, Y, **fit)
            shapley = jaxgsa.shapley.analyze(problem, X, Y, backend="hdmr", **fit)
            return hdmr.S_conf, hdmr.ST_conf, shapley.Sh_conf, shapley.ST_conf

        new = run()
        monkeypatch.setattr(_analyze, "_bootstrap_basis", lambda *a, **k: ())
        for got, want in zip(new, run(), strict=True):
            np.testing.assert_allclose(got, want, atol=1e-10)


@pytest.mark.parametrize("low", [0.5, 0.999])
def test_an_input_that_does_not_fill_its_bounds(low):
    with jax.enable_x64(True):
        for got, want in _both(*_data(D=4, N=800, low=low)):
            for name in FIELDS:
                np.testing.assert_allclose(got[name], want[name], atol=1e-6, err_msg=name)


def test_the_order_of_the_rows_does_not_matter():
    """With an input on (0.72, 0.8) of (0, 1), S moved by 6e-7 here before."""
    with jax.enable_x64(True):
        problem, X, Y = _data(D=4, N=800, low=0.9)
        X = X.at[:, 0].multiply(0.8)
        order = np.random.default_rng(1).permutation(800)
        a = _analyze._hdmr_core(problem, X, Y)
        b = _analyze._hdmr_core(problem, X[order], Y[order])
        np.testing.assert_allclose(a.S, b.S, atol=1e-8)


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_the_units_of_the_output_do_not_matter(scale):
    with jax.enable_x64(True):
        problem, X, Y = _data()
        for (small, _), (one, _) in zip(
            _both(problem, X, Y * scale), _both(problem, X, Y), strict=True
        ):
            for name in FIELDS:
                np.testing.assert_allclose(small[name], one[name], atol=1e-7, err_msg=name)


@pytest.mark.parametrize("order", [1, 2])
def test_constant_and_missing_outputs(order):
    with jax.enable_x64(True):
        problem, X, Y = _data(shape=(3,))
        Y = Y.at[:, 0].set(0.1).at[7, 0].set(0.3).at[7, 1].set(jnp.nan)
        kinds = set()
        for got, want in _both(problem, X, Y, order=order):
            nan = np.isnan(np.asarray(got["S"])).all(axis=-1)[0]
            np.testing.assert_array_equal(np.isnan(got["S"]), np.isnan(want["S"]))
            np.testing.assert_allclose(got["S"], want["S"], atol=1e-7)
            # Row 7 is the only one that makes column 0 vary and column 1 NaN.
            assert nan[0] != nan[1] and not nan[2]
            kinds.add(bool(nan[0]))
        assert kinds == {True, False}


@pytest.mark.parametrize("correlative", [False, True])
def test_shapley_intervals_do_not_change(correlative, monkeypatch):
    with jax.enable_x64(True):
        problem, X, Y = _data()

        def run():
            return jaxgsa.shapley.analyze(
                problem,
                X,
                Y,
                backend="hdmr",
                include_correlative=correlative,
                n_bootstrap=10,
                key=0,
                verbose=False,
            )

        new = run()
        monkeypatch.setattr(_analyze, "_bootstrap_basis", lambda *a, **k: ())
        old = run()
        for name in ("Sh_conf", "S1_conf", "ST_conf"):
            np.testing.assert_allclose(getattr(new, name), getattr(old, name), atol=1e-7)


def test_which_fits_use_it():
    with jax.enable_x64(True):
        problem, X, Y = _data()
        assert _analyze._bootstrap_basis(problem, X, Y)
        assert _analyze._bootstrap_basis(problem, X, Y, order=1)
        assert _analyze._bootstrap_basis(
            problem, X.astype("float32"), Y.astype("float32"), order=1
        )
        assert not _analyze._bootstrap_basis(problem, X, Y, batch_size=100)
        assert not _analyze._bootstrap_basis(problem, X, Y, slice_chunk_size=1)
        assert not _analyze._bootstrap_basis(problem, X[:60], Y[:60])  # more columns than rows
        assert not _analyze._bootstrap_basis(problem, X.astype("float32"), Y.astype("float32"))


def test_an_undrawn_row_with_a_nan_basis_does_not_affect_the_refit():
    """Zero weight must mask the basis row too, not multiply it by 0."""
    with jax.enable_x64(True):
        problem, X, Y = _data(shape=())
        basis = _analyze._bootstrap_basis(problem, X, Y, order=2, n_intervals=2)
        assert basis
        B = basis[0]
        rows = jnp.asarray(np.random.default_rng(0).integers(1, len(X), len(X)))
        kwargs = {
            "problem": problem,
            "order": 2,
            "max_iter": 50,
            "n_intervals": 2,
            "ridge": 1e-6,
            "slice_chunk_size": None,
            "batch_size": None,
        }
        want = _analyze._hdmr_replicate(rows, X, Y, B, **kwargs)
        got = _analyze._hdmr_replicate(rows, X, Y, B.at[0].set(jnp.nan), **kwargs)
        for name in FIELDS:
            assert np.isfinite(np.asarray(got[name])).all(), name
            np.testing.assert_allclose(got[name], want[name], atol=1e-12, err_msg=name)
        drawn = _analyze._hdmr_replicate(rows.at[0].set(0), X, Y, B.at[0].set(jnp.nan), **kwargs)
        for name in FIELDS:
            assert np.isnan(np.asarray(drawn[name])).all(), name
