"""Adapter: the rank estimates in Blood, a systems language.

For ``engine="blood"`` this gives the estimates on the full sample and on the
subsamples.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from jaxgsa._core.engines import scaled_outputs
from jaxgsa._core.entry import Context
from jaxgsa._core.host import Columns, index_dtype, over_resamples

_METHOD = "jaxgsa.rank.analyze"


def _kernel(ctx: Context) -> Callable[[np.ndarray], np.ndarray]:
    """Return the function of the rows ``(R, m)`` that gives ``(R, T, K, D)`` indices."""
    blood, X, Y = ctx.blood, ctx.X, ctx.Y3
    assert blood is not None and X is not None
    columns = Columns.of(blood, Y) if ctx.columns is None else ctx.columns
    values = scaled_outputs(Y, _METHOD, only_down=True, columns=columns)
    values = values.reshape(Y.shape[0], -1)
    shape, dtype = (-1, *Y.shape[1:], X.shape[1]), index_dtype(Y)
    return lambda rows: blood.rank(X, values, rows).reshape(shape).astype(dtype, copy=False)


def point_estimates(ctx: Context) -> np.ndarray:
    """Do the work of ``_rank_core``, shape ``(T, K, D)``."""
    return _kernel(ctx)(np.arange(ctx.Y3.shape[0], dtype=np.int32)[None])[0]


def subsample_estimates(ctx: Context, seed: int, n_resamples: int, keep: int) -> np.ndarray:
    """Do the work of ``_subsample_estimates``, shape ``(n_resamples, T, K, D)``."""
    n = ctx.Y3.shape[0]
    assert ctx.blood is not None
    return over_resamples(ctx.blood, seed, n_resamples, n, _kernel(ctx), keep=keep, shuffled=True)
