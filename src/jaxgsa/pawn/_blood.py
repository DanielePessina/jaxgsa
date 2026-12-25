"""Adapter: the PAWN statistics in Blood, a systems language.

For ``engine="blood"`` this gives the classes, the KS statistics and their
reduction over the classes, on the sample and on its resamples.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from jaxgsa._core.engines import host_outputs
from jaxgsa._core.entry import Context
from jaxgsa._core.host import index_dtype, over_resamples
from jaxgsa._core.transforms import host_unit_interval
from jaxgsa.problem import _categorical_dims

_METHOD = "jaxgsa.pawn.analyze"


def bin_indices(ctx: Context, n_classes: int) -> tuple[np.ndarray, int]:
    """Do the work of ``_bin_indices``: the class of each value, and the number of classes."""
    problem, X = ctx.problem, ctx.X
    assert ctx.blood is not None and X is not None
    levels = dict(_categorical_dims(problem))
    out = np.empty(X.shape, np.int32)
    cont = [d for d in range(problem.n_params) if d not in levels]
    if cont:
        specs = [problem.input_specs[d] for d in cont]
        unit = host_unit_interval(np.asarray(X)[:, cont], specs)
        edges = (np.arange(n_classes + 1) / n_classes).astype(unit.dtype)
        out[:, cont] = ctx.blood.bins(unit, edges)
    for d, n_levels in levels.items():
        column = np.asarray(X)[:, d]
        valid = (np.round(column) == column) & (column >= 0) & (column < n_levels)
        out[:, d] = np.where(valid, column, -1)
    return out, max(n_classes, *levels.values()) if levels else n_classes


def _kernel(
    ctx: Context, classes: np.ndarray, n_classes: int, statistic: str
) -> Callable[[np.ndarray], np.ndarray]:
    """Return the function of the rows ``(R, N)`` that gives ``(R, T, K, D)`` indices."""
    blood, columns = ctx.blood, ctx.columns
    assert blood is not None
    values = host_outputs(ctx.Y3, _METHOD).reshape(ctx.Y3.shape[0], -1)
    invalid = ctx.invalid
    bad = None
    # Only "propagate" lets a reported bad output through. "skip" reports none.
    if "Y" in invalid.sources and invalid.policy == "propagate":
        assert columns is not None
        bad = ~(np.isfinite(columns.low) & np.isfinite(columns.high))

    def run(rows: np.ndarray) -> np.ndarray:
        pawn = blood.pawn(values, classes, rows, n_classes=n_classes, statistic=statistic)
        if bad is not None:
            pawn[:, bad] = np.nan
        return pawn.reshape(-1, *ctx.Y3.shape[1:], classes.shape[1]).astype(
            index_dtype(ctx.Y3), copy=False
        )

    return run


def point_estimates(
    ctx: Context, classes: np.ndarray, n_classes: int, statistic: str
) -> np.ndarray:
    """Do the work of ``_pawn_core``, shape ``(T, K, D)``."""
    rows = np.arange(classes.shape[0], dtype=np.int32)[None]
    return _kernel(ctx, classes, n_classes, statistic)(rows)[0]


def bootstrap_estimates(
    ctx: Context, seed: int, n_bootstrap: int, classes: np.ndarray, n_classes: int, statistic: str
) -> np.ndarray:
    """Do the work of ``_pawn_bootstrap``, shape ``(n_bootstrap, T, K, D)``."""
    assert ctx.blood is not None
    run = _kernel(ctx, classes, n_classes, statistic)
    return over_resamples(ctx.blood, seed, n_bootstrap, len(classes), run)
