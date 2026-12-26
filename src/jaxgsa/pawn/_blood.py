"""Adapter: the PAWN statistics in Blood, a systems language.

For ``engine="blood"`` this gives the classes, the KS statistics and their
reduction over the classes, on the sample and on its resamples.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from jaxgsa._core.entry import Context
from jaxgsa._core.host import index_dtype, kernel_outputs
from jaxgsa._core.transforms import host_unit_interval
from jaxgsa.problem import _categorical_dims


def bin_indices(ctx: Context, n_classes: int) -> tuple[np.ndarray, int]:
    """Do the work of ``_bin_indices``: the class of each value, and the number of classes."""
    problem, X = ctx.problem, ctx.X
    levels = dict(_categorical_dims(problem))
    out = np.empty(X.shape, np.int32)
    cont = [d for d in range(problem.n_params) if d not in levels]
    if cont:
        specs = [problem.input_specs[d] for d in cont]
        unit = host_unit_interval(X[:, cont], specs)
        edges = (np.arange(n_classes + 1) / n_classes).astype(unit.dtype)
        if n_classes > 1:
            edges[1:n_classes] = np.nextafter(edges[1:n_classes], unit.dtype.type(0))
        out[:, cont] = ctx.blood.bins(unit, edges)
    for d, n_levels in levels.items():
        column = X[:, d]
        valid = (np.round(column) == column) & (column >= 0) & (column < n_levels)
        out[:, d] = np.where(valid, column, -1)
    return out, max(n_classes, *levels.values()) if levels else n_classes


def kernel(
    ctx: Context, classes: np.ndarray, n_classes: int, statistic: str
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the function of the rows ``(R, N)`` that gives ``(R, T, K, D)`` indices.

    On the sample it does the work of ``_pawn_core``, and on resamples that of
    ``_pawn_bootstrap``.
    """
    Y, invalid = ctx.Y3, ctx.invalid
    values = kernel_outputs(Y, ctx.method).reshape(len(Y), -1)
    bad = np.zeros(values.shape[1], bool)
    # Only "propagate" lets a reported bad output through. "skip" reports none.
    if "Y" in invalid.sources and invalid.policy == "propagate":
        columns = ctx.scan()
        bad = ~(np.isfinite(columns.low) & np.isfinite(columns.high))

    def run(rows: np.ndarray) -> np.ndarray:
        pawn = ctx.blood.pawn(values, classes, rows, n_classes=n_classes, statistic=statistic)
        pawn[:, bad] = np.nan
        return pawn.reshape(-1, *Y.shape[1:], classes.shape[1]).astype(index_dtype(Y), copy=False)

    return run
