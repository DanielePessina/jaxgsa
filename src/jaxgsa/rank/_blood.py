"""Adapter: the rank estimates in Blood, a systems language.

For ``engine="blood"`` this replaces the estimates on the full sample and on the
subsamples, and nothing else. The subsample rows are the draws of the JAX
engine, and the scaling, the intervals and the warnings are shared code.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.engines import load_engine, over_row_draws, scaled_outputs

_METHOD = "jaxgsa.rank.analyze"


def point_estimates(X: Array, Y_3d: Array) -> Array:
    """Do the work of ``_rank_core``, shape ``(T, K, D)``."""
    n, T, K = Y_3d.shape
    rank = load_engine("blood", _METHOD).rank
    values = scaled_outputs(Y_3d, _METHOD, only_down=True).reshape(n, T * K)
    S1 = rank(np.asarray(X), values, np.arange(n)[None])
    return jnp.asarray(S1.reshape(T, K, -1), jnp.result_type(Y_3d.dtype, jnp.float32))


def subsample_estimates(
    draw: Callable[[Array, int], Array], keys: Array, X: Array, Y_3d: Array
) -> Array:
    """Do the work of ``_subsample_estimates``, shape ``(n_resamples, T, K, D)``."""
    n, T, K = Y_3d.shape
    rank = load_engine("blood", _METHOD).rank
    inputs = np.asarray(X)
    values = scaled_outputs(Y_3d, _METHOD, only_down=True).reshape(n, T * K)
    S1 = over_row_draws(draw, keys, n, lambda rows: rank(inputs, values, rows))
    return jnp.asarray(S1.reshape(-1, T, K, X.shape[1]), jnp.result_type(Y_3d.dtype, jnp.float32))
