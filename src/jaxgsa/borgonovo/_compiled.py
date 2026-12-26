"""Adapter: the delta kernel of ``analyze`` in a compiled engine.

:func:`run_delta_kernel` replaces ``_run_delta_kernel`` for a compiled engine.
The checks, the draws, the classes and the intervals run in the engine too (see
:mod:`jaxgsa._core.host`).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from jaxgsa._core.entry import Context
from jaxgsa._core.host import index_dtype, scaled_outputs


def run_delta_kernel(
    Y_cols: np.ndarray,
    all_idx: np.ndarray,
    groups: list[tuple[np.ndarray, np.ndarray]],
    col_order: np.ndarray | None,
    *,
    ctx: Context,
    slice_chunk_size: int | None,
    **settings: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Do the work of ``_run_delta_kernel`` with the compiled kernel.

    It takes the same draws and the same classes, so it returns the same
    values to within rounding. It has no slice batches.
    """
    del slice_chunk_size  # analyze() rejects it
    columns = ctx.scan()
    values = scaled_outputs(Y_cols, columns, ctx.method, ctx.engine)
    d, s1, degen, floored = ctx.blood.borgonovo(values, all_idx, groups, **settings)
    # The columns that the zero-variance warning names get 0, as in the JAX kernel.
    named = columns.zero_variance()
    d, s1 = (x.astype(index_dtype(Y_cols), copy=False) for x in (d, s1))
    d[:, named] = s1[:, named] = 0
    if col_order is not None:
        d, s1 = d[..., col_order], s1[..., col_order]
    return d, s1, degen, floored
