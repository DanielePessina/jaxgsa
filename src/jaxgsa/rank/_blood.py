"""Adapter: the rank estimates in Blood, a systems language."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from jaxgsa._core.entry import Context
from jaxgsa._core.host import index_dtype, scaled_outputs


def kernel(ctx: Context) -> Callable[[np.ndarray], np.ndarray]:
    """Return the function of the rows ``(R, m)`` that gives ``(R, T, K, D)`` indices.

    On the whole sample it does the work of ``_rank_core``, and on subsamples
    that of ``_subsample_estimates``.
    """
    X, Y = ctx.X, ctx.Y
    values = scaled_outputs(Y, ctx.scan(), ctx.method, only_down=True).reshape(len(Y), -1)
    shape, dtype = (-1, *ctx.Y3.shape[1:], X.shape[1]), index_dtype(Y)
    return lambda rows: ctx.blood.rank(X, values, rows).reshape(shape).astype(dtype, copy=False)
