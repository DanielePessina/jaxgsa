"""Adapter: the delta kernel of ``analyze`` in Blood, a systems language.

:func:`run_delta_kernel` replaces ``_run_delta_kernel`` for ``engine="blood"``.
The checks, the draws, the classes and the intervals run in Blood too (see
:mod:`jaxgsa._core.host`).
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

import numpy as np

from jaxgsa._core.engines import scaled_outputs
from jaxgsa._core.host import Columns, index_dtype

_METHOD = "jaxgsa.borgonovo.analyze"


def run_delta_kernel(
    Y_cols: np.ndarray,
    all_idx: np.ndarray,
    groups: list[tuple[np.ndarray, np.ndarray]],
    col_order: np.ndarray | None,
    *,
    blood: ModuleType,
    columns: Columns,
    slice_chunk_size: int | None,
    **settings: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Do the work of ``_run_delta_kernel`` with the Blood kernel.

    It takes the same draws and the same classes, so it returns the same
    values to within rounding. It has no slice batches.
    """
    del slice_chunk_size  # analyze() rejects it
    values = scaled_outputs(Y_cols, _METHOD, columns=columns)
    d, s1, degen, floored = blood.borgonovo(values, all_idx, groups, **settings)
    # The columns that the zero-variance warning names get 0, as in the JAX kernel.
    named = columns.zero_variance()
    d, s1 = (x.astype(index_dtype(Y_cols), copy=False) for x in (d, s1))
    d[:, named] = s1[:, named] = 0
    if col_order is not None:
        d, s1 = d[..., col_order], s1[..., col_order]
    return d, s1, degen, floored
