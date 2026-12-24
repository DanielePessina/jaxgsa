"""Compute every HSIC sum of an analysis from bands of kernel rows.

Nothing in this module is public API.

Each HSIC value is a sum over an ``(N, N)`` product of centred kernels. The
sum over all rows is the sum over bands of rows, and a band needs the whole
kernels for one thing only: their row means. So one pass over the bands
gives the row means, and a second one gives the sums. No ``(N, N)`` matrix
is ever stored, the products over the inputs stay in the CPU cache, and the
bands run in several threads.

The passes of :mod:`jaxgsa.hsic._analyze` compute the same values from whole
matrices. They serve calls inside a JAX transform, gradients and small ``N``.
"""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.threads import map_blocks

_BAND_BYTES = 8 * 2**20
"""Target size of one band of all input kernels. Between 2 and 32 MB the time
changes by less than 20%."""

_MAX_BAND_ROWS = 256

_BANDS_IN_USE = 5
"""Bands of all input kernels that one task holds: the kernels, the products
over the inputs and transients."""


class HSICSums(NamedTuple):
    """The HSIC values of ``total`` output slices and ``D`` inputs.

    Attributes:
        yy: Output self-HSIC, shape ``(total,)``.
        xx: Input self-HSIC, shape ``(D,)``.
        xy: ``HSIC(x_d, y_t)``, shape ``(total, D)``.
        compls: ``HSIC(prod_{e != d} A_e, y_t)``, shape ``(total, D)``.
        full: ``HSIC(prod_e A_e, y_t)``, shape ``(total,)``.
    """

    yy: Array
    xx: Array
    xy: Array
    compls: Array
    full: Array


def _band(v: Array, median_sq: Array, bandwidth: float, rows: Array) -> Array:
    """Return the rows ``rows`` of the Gaussian kernel of one variable."""
    v, median_sq = jax.lax.optimization_barrier((v, median_sq))
    sigma_sq = jnp.asarray(bandwidth, dtype=v.dtype) ** 2 * median_sq
    return jnp.exp(-((v[rows, None] - v[None, :]) ** 2) / (2.0 * sigma_sq))


def _centered_band(
    v: Array, median_sq: Array, means: Array, bandwidth: float, rows: Array
) -> Array:
    """Return the rows ``rows`` of the centred kernel of one variable.

    ``means`` holds the row means of the whole kernel. The kernel is
    symmetric, so they are its column means too.
    """
    K = _band(v, median_sq, bandwidth, rows)
    return K - means[rows, None] - means[None, :] + jnp.mean(means)


@partial(jax.jit, static_argnames=("bandwidth",))
def _row_means(V: Array, medians: Array, bands: Array, *, bandwidth: float) -> Array:
    """Return the row means of each kernel, shape ``(bands, rows, C)``."""

    def one_band(rows: Array) -> Array:
        def one(args: tuple[Array, Array]) -> Array:
            return jnp.mean(_band(*args, bandwidth, rows), axis=1)

        return jax.lax.map(one, (V, medians)).T

    return jax.lax.map(one_band, bands)


@partial(jax.jit, static_argnames=("bandwidth",))
def _band_sums(
    X: Array,
    Y: Array,
    x_med: Array,
    y_med: Array,
    x_means: Array,
    y_means: Array,
    bands: tuple[Array, Array],
    *,
    bandwidth: float,
) -> HSICSums:
    """Return the sums of each band, one entry per band along the first axis.

    ``X`` and ``Y`` hold one variable per row here. ``bands`` holds the row
    indices of each band and a mask that is false on the padding.
    """

    def one_band(band: tuple[Array, Array]) -> HSICSums:
        rows, mask = band

        def in_kernel(args: tuple[Array, Array, Array]) -> Array:
            return _centered_band(*args, bandwidth, rows)

        K = jax.lax.map(in_kernel, (X, x_med, x_means))
        ones = jnp.ones(K.shape[1:], K.dtype)

        def extend(product: Array, Kj: Array) -> tuple[Array, Array]:
            """Multiply by the augmented kernel ``1 + Kj``, and return the product before."""
            return product * (1.0 + Kj), product

        # The product over all inputs but one is that of the inputs before it
        # times that of the inputs after it.
        _, after = jax.lax.scan(extend, ones, K, reverse=True, unroll=8)

        def complement(before: Array, args: tuple[Array, Array]) -> tuple[Array, Array]:
            Kj, after_j = args
            return before * (1.0 + Kj), before * after_j

        full, compls = jax.lax.scan(complement, ones, (K, after), unroll=8)

        def one_slice(args: tuple[Array, Array, Array]) -> tuple[Array, Array, Array, Array]:
            L = _centered_band(*args, bandwidth, rows)
            L = jax.lax.optimization_barrier(jnp.where(mask[:, None], L, 0.0))
            return (
                jnp.sum(L * L),
                jnp.sum(K * L, axis=(1, 2)),
                jnp.sum(compls * L, axis=(1, 2)),
                jnp.sum(full * L),
            )

        xx = jnp.sum(jnp.where(mask[:, None], K * K, 0.0), axis=(1, 2))
        yy, xy, hc, hf = jax.lax.map(one_slice, (Y, y_med, y_means))
        return HSICSums(yy, xx, xy, hc, hf)

    return jax.lax.map(one_band, bands)


def hsic_sums(X: Array, Y: Array, x_med: Array, y_med: Array, *, bandwidth: float) -> HSICSums:
    """Return the HSIC values behind ``R2`` and the total index.

    Args:
        X: Inputs mapped to the unit interval, shape ``(N, D)``.
        Y: Output columns, shape ``(N, total)``.
        x_med: Input median-heuristic squared bandwidths, shape ``(D,)``.
        y_med: Output median-heuristic squared bandwidths, shape ``(total,)``.
        bandwidth: Multiplier on the median-heuristic bandwidth.

    Returns:
        The values, equal to those of the matrix passes up to rounding.
    """
    n, d = X.shape
    row_bytes = d * n * max(X.dtype.itemsize, Y.dtype.itemsize)
    size = max(1, min(n, _MAX_BAND_ROWS, _BAND_BYTES // row_bytes))
    n_bands = -(-n // size)
    padded = np.arange(n_bands * size).reshape(n_bands, size)
    bands = (jnp.asarray(np.minimum(padded, n - 1)), jnp.asarray(padded < n))
    task_bytes = _BANDS_IN_USE * size * row_bytes
    cols = (X.T, Y.T)
    x_means, y_means = (
        map_blocks(
            partial(_row_means, bandwidth=bandwidth), (V, med), bands[0], bytes_per_task=task_bytes
        )
        .reshape(n_bands * size, -1)[:n]
        .T
        for V, med in zip(cols, (x_med, y_med), strict=True)
    )
    parts = map_blocks(
        partial(_band_sums, bandwidth=bandwidth),
        (*cols, x_med, y_med, x_means, y_means),
        bands,
        bytes_per_task=task_bytes,
    )
    return HSICSums(*(jnp.sum(p, axis=0) / jnp.asarray(n, p.dtype) ** 2 for p in parts))
