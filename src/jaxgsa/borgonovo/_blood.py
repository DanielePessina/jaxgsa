"""Adapter: the delta kernel of ``analyze`` in Blood, a systems language.

:func:`run_delta_kernel` replaces ``_run_delta_kernel`` for
``engine="blood"``, and nothing else. The partition, the bootstrap draws, the
intervals and the checks are the code both engines share.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.engines import host_outputs, load_engine

_METHOD = "jaxgsa.borgonovo.analyze"


def run_delta_kernel(
    Y_cols: Array,
    all_idx: Array,
    groups: list[tuple[Array, Array]],
    col_order: Array | None,
    *,
    slice_chunk_size: int | None,
    **settings: Any,
) -> tuple[Array, Array, Array, Array]:
    """Do the work of ``_run_delta_kernel`` with the Blood kernel.

    It takes the same draws and the same classes, so it returns the same
    values to within rounding. It has no slice batches.
    """
    del slice_chunk_size  # analyze() rejects it
    out = load_engine("blood", _METHOD).borgonovo(
        host_outputs(Y_cols, _METHOD),
        np.asarray(all_idx),
        [(np.asarray(cls_idx), np.asarray(counts)) for cls_idx, counts in groups],
        **settings,
    )
    d, s1, degen, floored = (jnp.asarray(x) for x in out)
    if col_order is not None:
        d, s1 = d[..., col_order], s1[..., col_order]
    return d, s1, degen, floored
