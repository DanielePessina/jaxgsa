"""Plain versions of the HSIC formulas, for tests that check the fast ones."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from jaxgsa.hsic._analyze import _kernel_from_median, _median_bandwidth_sq


def center_kernel(K: Array) -> Array:
    """Center a kernel matrix: K_c = HKH where H = I - (1/n)11^T.

    Args:
        K: Kernel matrix, shape ``(N, N)``.

    Returns:
        Centered kernel matrix, shape ``(N, N)``.
    """
    row_mean = jnp.mean(K, axis=1, keepdims=True)
    col_mean = jnp.mean(K, axis=0, keepdims=True)
    grand_mean = jnp.mean(K)
    return K - row_mean - col_mean + grand_mean


def hsic_v(K: Array, L: Array) -> Array:
    """Compute the biased V-statistic HSIC estimate for two kernels.

    The trace formula below avoids forming explicit centering matrices:
        HSIC = U/n^2 - 2V/n^3 + W/n^4
    where U = sum(K*L), V = sum(colsums(K)*colsums(L)), W = sum(K)*sum(L).

    Args:
        K: Kernel matrix, shape ``(N, N)``.
        L: Kernel matrix, shape ``(N, N)``.

    Returns:
        Scalar HSIC value.
    """
    n = K.shape[0]
    n_f = jnp.asarray(n, dtype=K.dtype)
    U = jnp.sum(K * L)
    col_K = jnp.sum(K, axis=0)
    col_L = jnp.sum(L, axis=0)
    V = jnp.dot(col_K, col_L)
    W = jnp.sum(K) * jnp.sum(L)
    return U / n_f**2 - 2.0 * V / n_f**3 + W / n_f**4


def build_one_kernel(x: Array, bandwidth: float) -> Array:
    """Build a Gaussian RBF kernel matrix for one variable.

    Args:
        x: Values for one variable, shape ``(N,)``.
        bandwidth: Positive multiplier on the median-heuristic bandwidth.

    Returns:
        Kernel matrix, shape ``(N, N)``.
    """
    return _kernel_from_median(x, _median_bandwidth_sq(x), bandwidth)
