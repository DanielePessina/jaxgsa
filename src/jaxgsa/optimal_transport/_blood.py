"""Adapter: the transport indices in a compiled engine.

For a compiled engine :func:`univariate` replaces ``_run_univariate`` and
:func:`joint` replaces ``_run_joint``. The checks, the draws, the classes and the
intervals run in the engine too (see :mod:`jaxgsa._core.host`). All arrays are NumPy
arrays, and nothing here runs in JAX.
"""

from __future__ import annotations

import numpy as np

from jaxgsa._core.batching import get_memory_budget, resolve_batch_size
from jaxgsa._core.entry import Context
from jaxgsa._core.host import Columns, index_dtype, kernel_outputs, scaled_outputs

# Live float64 ``(N, P)`` blocks of one solve.
_BLOCKS = 4

# Class members ``(R, Dg, M, P)`` and sizes ``(R, Dg, M)``.
_Group = tuple[np.ndarray, np.ndarray]


def _named(columns: Columns) -> np.ndarray:
    """Return the mask of the outputs that count as constant.

    These are the ones that the zero-variance warning names. An infinite
    output stays undefined.
    """
    return columns.zero_variance() & np.isfinite(columns.low) & np.isfinite(columns.high)


def boot_replicates(vals_all: np.ndarray, hat: np.ndarray, degen_all: np.ndarray) -> np.ndarray:
    """Do the work of ``_boot_replicates`` on NumPy arrays."""
    return np.where(degen_all[1:, ..., None], hat[None], vals_all[1:])


def univariate_slice_width(Y_3d: np.ndarray, slice_chunk_size: int | None) -> int:
    """Return the number of output columns that :func:`univariate` solves per kernel call."""
    n, T, K = Y_3d.shape
    # The kernel holds each output twice, and its rows in order.
    return resolve_batch_size(24 * n, T * K, slice_chunk_size)


def univariate(
    ctx: Context,
    all_idx: np.ndarray,
    groups: list[_Group],
    slice_chunk_size: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Do the work of ``_run_univariate``, with the parameters in group order.

    Args:
        ctx: The settled call.
        all_idx: Replicate row indices, shape ``(R, N)``.
        groups: Canonical ``(cls_idx, counts)`` partition groups.
        slice_chunk_size: Output columns per kernel call, or ``None`` for a
            memory-aware default.

    Returns:
        ``(ot, advective, diffusive, degenerate)`` of shapes ``(R, T, K, D)``
        three times and ``(R, T, K)``.
    """
    Y_3d, columns = ctx.Y3, ctx.scan()
    n, T, K = Y_3d.shape
    values = scaled_outputs(Y_3d.reshape(n, -1), columns, ctx.method, ctx.engine)
    width = univariate_slice_width(Y_3d, slice_chunk_size)
    named = _named(columns)
    parts = []
    for members, sizes in groups:
        blocks = [
            ctx.blood.ot1d(values[:, at : at + width], all_idx, members, sizes)
            for at in range(0, T * K, width)
        ]
        parts.append([np.concatenate(arrays, axis=1) for arrays in zip(*blocks, strict=True)])
    shape, dtype = (len(all_idx), T, K), index_dtype(Y_3d)
    ot, adv, diff = (
        np.where(named[:, None], 0.0, np.concatenate(arrays, axis=-1))
        .astype(dtype)
        .reshape(*shape, -1)
        for arrays in list(zip(*parts, strict=True))[:3]
    )
    return ot, adv, diff, (parts[0][3] | named).reshape(shape)


def _normalized(per_class: np.ndarray, weights: np.ndarray, V: np.ndarray) -> np.ndarray:
    """Do the work of ``_aggregate_normalized`` for all replicates, ``V`` of shape ``(R, 1)``."""
    total = (weights * per_class).sum(axis=-1)
    return np.divide(total, V, out=np.zeros_like(total), where=V != 0)


def joint(
    ctx: Context,
    all_idx: np.ndarray,
    groups: list[_Group],
    group_levels: list[list[int] | None],
    *,
    mode: str,
    standardize_outputs: bool,
    epsilon: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Do the work of ``_run_joint``, with the parameters in group order.

    Args:
        ctx: The settled call.
        all_idx: Replicate row indices, shape ``(R, N)``.
        groups: Canonical ``(cls_idx, counts)`` partition groups.
        group_levels: Declared level counts per group, ``None`` for the
            continuous group.
        mode: ``"multivariate"`` or ``"trajectory"``.
        standardize_outputs: Divide each cloud column by its standard deviation.
        epsilon: Entropic regularization strength.
        max_iter: Iteration cap.
        tol: Marginal stopping tolerance.

    Returns:
        ``(ot, advective, diffusive, degenerate, n_bad, n_solves)``, as
        ``_run_joint``.
    """
    columns, n = ctx.scan(), ctx.Y3.shape[0]
    # The division by the standard deviation gives JAX its default float type.
    wide = (np.integer, np.bool_) if standardize_outputs else ()
    dtype = index_dtype(ctx.Y3, *wide)
    values = kernel_outputs(ctx.Y3, ctx.method, ctx.engine)
    # One cloud per entry of the last axis.
    clouds = values.reshape(n, -1, 1) if mode == "multivariate" else values
    named = _named(columns).reshape(clouds.shape[1:])
    if standardize_outputs:
        factors = columns.power_of_two_scale().reshape(clouds.shape[1:])
    else:
        # One factor for the whole cloud cancels in the indices. A constant
        # coordinate adds nothing to any distance, so it must not set it.
        overflow = np.where(named, 1.0, columns.overflow_scale().reshape(clouds.shape[1:]))
        factors = np.broadcast_to(overflow.min(axis=0), overflow.shape)
    factors = np.where(named, 0.0, factors)

    n_bad, per_cloud = 0, []
    for k in range(clouds.shape[2]):
        per_group = []
        for members, sizes in groups:
            cost, shift, error, V = ctx.blood.ot(
                clouds[:, :, k],
                all_idx,
                members,
                sizes,
                epsilon=epsilon,
                max_iter=max_iter,
                tol=tol,
                factors=factors[:, k],
                standardize=standardize_outputs,
                # JAX on a CPU takes a number below the smallest normal one for 0.
                least=float(np.finfo(dtype).tiny),
                workers=max(1, get_memory_budget() // (8 * _BLOCKS * n * members.shape[-1])),
            )
            n_bad += int((~(error <= tol)).sum())
            costs = (cost, shift, np.maximum(cost - shift, 0.0))
            per_group.append([_normalized(c, sizes / n, V[:, None]) for c in costs])
        merged = [np.concatenate(a, axis=-1).astype(dtype) for a in zip(*per_group, strict=True)]
        per_cloud.append((*merged, ~(V > 0)))
    ot, adv, diff, degen = (np.stack(a, axis=1) for a in zip(*per_cloud, strict=True))
    if mode == "multivariate":
        ot, adv, diff, degen = ot[:, 0], adv[:, 0], diff[:, 0], degen[:, 0]
    n_classes = sum(
        members.shape[1] * members.shape[2] if levels is None else sum(levels)
        for (members, _), levels in zip(groups, group_levels, strict=True)
    )
    return ot, adv, diff, degen, n_bad, len(per_cloud) * len(all_idx) * n_classes
