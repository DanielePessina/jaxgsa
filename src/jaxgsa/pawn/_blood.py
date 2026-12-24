"""Adapter: the PAWN statistics in Blood, a systems language.

For ``engine="blood"`` this replaces the KS statistics and their reduction over
the classes, on the sample and on its resamples, and nothing else. The classes
and the resample rows are those of the JAX engine, and the intervals and the
warnings are shared code.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.engines import host_outputs, load_engine, over_row_draws

_METHOD = "jaxgsa.pawn.analyze"


def _kernel(
    bin_idx: Array, Y_3d: Array, n_classes: int, statistic: str
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the function of the rows ``(R, N)`` that gives ``(R, T * K, D)`` indices."""
    pawn = load_engine("blood", _METHOD).pawn
    values = host_outputs(Y_3d, _METHOD).reshape(Y_3d.shape[0], -1)
    classes = np.asarray(bin_idx)
    return lambda rows: pawn(values, classes, rows, n_classes=n_classes, statistic=statistic)


def point_estimates(bin_idx: Array, Y_3d: Array, n_classes: int, statistic: str) -> Array:
    """Do the work of ``_pawn_core``, shape ``(T, K, D)``."""
    n, T, K = Y_3d.shape
    pawn = _kernel(bin_idx, Y_3d, n_classes, statistic)(np.arange(n)[None])
    return jnp.asarray(pawn.reshape(T, K, -1), jnp.result_type(Y_3d.dtype, jnp.float32))


def bootstrap_estimates(
    draw: Callable[[Array, int], Array],
    keys: Array,
    bin_idx: Array,
    Y_3d: Array,
    n_classes: int,
    statistic: str,
) -> Array:
    """Do the work of ``_pawn_boot_columns``, shape ``(n_bootstrap, T, K, D)``."""
    n, T, K = Y_3d.shape
    pawn = over_row_draws(draw, keys, n, _kernel(bin_idx, Y_3d, n_classes, statistic))
    return jnp.asarray(
        pawn.reshape(-1, T, K, bin_idx.shape[1]), jnp.result_type(Y_3d.dtype, jnp.float32)
    )
