"""HSIC sums from bands of rows, and permutation counts from blocks."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa import Problem, hsic
from jaxgsa.hsic import _analyze as hsic_impl
from jaxgsa.hsic import _bands


def _data(n: int, d: int, total: int, seed: int = 0) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    X[:, -1] = X[:, -1] > 0.5
    Y = np.sin(4 * X[:, :1] * np.arange(1, total + 1)) + X[:, 1:2] + 0.1 * rng.normal(size=(n, 1))
    return jnp.asarray(X, jnp.result_type(float)), jnp.asarray(Y, jnp.result_type(float))


@pytest.mark.parametrize("band_rows", [7, 64, 1000], ids=["uneven", "even", "one-band"])
@pytest.mark.parametrize("total", [1, 3])
def test_bands_match_the_matrix_passes(band_rows, total, monkeypatch):
    """T4: the bands add up to the sums over whole matrices."""
    monkeypatch.setattr(_bands, "_MAX_BAND_ROWS", band_rows)
    X, Y = _data(128, 4, total)
    x_med, y_med = hsic_impl._medians(X, Y)
    got = _bands.hsic_sums(X, Y, x_med, y_med, bandwidth=1.3)
    keys = jax.random.split(jax.random.key(0), total)
    yy, xx, xy, _ = hsic_impl._first_order_pass(
        X, Y, x_med, y_med, keys, n_perms=1, bandwidth=1.3, chunk=4
    )
    compls, full = hsic_impl._total_pass(X, Y, x_med, y_med, bandwidth=1.3, chunk=4)
    rtol = 1e-10 if X.dtype == jnp.float64 else 1e-4
    for a, b in zip(got, (yy, xx, xy, compls, full), strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        np.testing.assert_allclose(a, b, rtol=rtol)


def test_each_kernel_keeps_the_precision_of_its_data():
    """The check for lost digits reads the dtype of each self-HSIC."""
    with jax.enable_x64(True):
        X, Y = _data(64, 3, 1)
        for x, y in ((X.astype("float32"), Y), (X, Y.astype("float32"))):
            sums = _bands.hsic_sums(x, y, *hsic_impl._medians(x, y), bandwidth=1.0)
            assert (sums.xx.dtype, sums.yy.dtype) == (x.dtype, y.dtype)


@pytest.mark.parametrize("n_perms", [1, 50, 333])
def test_blocks_give_the_counts_of_the_exact_pass(n_perms):
    """T4: every permutation is counted once, whatever the block size."""
    X, Y = _data(600, 4, 2)
    x_med, y_med = hsic_impl._medians(X, Y)
    keys = jax.random.split(jax.random.key(3), 2)
    counts, ok = hsic_impl._count_with_factors(
        X, Y, x_med, y_med, keys, n_perms=n_perms, bandwidth=1.0, chunk=3, width=n_perms
    )
    want = hsic_impl._first_order_pass(
        X, Y, x_med, y_med, keys, n_perms=n_perms, bandwidth=1.0, chunk=4
    )[3]
    assert bool(jnp.all(ok))
    np.testing.assert_array_equal(counts, want)


@pytest.mark.parametrize("bad_factor", [False, True], ids=["factors", "exact-counts"])
def test_analyze_matches_the_traced_call(bad_factor, monkeypatch):
    """T4: a plain call uses the bands, a call inside ``jit`` the matrix passes."""
    if bad_factor:
        # No output factor is wide enough, so the counts come from whole kernels.
        monkeypatch.setattr(hsic_impl, "_OUTPUT_RANKS", (2, 3, 4))
        jax.clear_caches()
    X, Y = _data(520, 3, 2)
    problem = Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
    key = jax.random.key(5)

    def run(x, y):
        return hsic.indices(problem, x, y, n_perms=30, key=key)

    plain, traced = run(X, Y), jax.jit(run)(X, Y)
    tol = 1e-10 if X.dtype == jnp.float64 else 1e-4
    for a, b in zip(plain, traced, strict=True):
        np.testing.assert_allclose(a, b, atol=tol)
    if bad_factor:
        jax.clear_caches()
