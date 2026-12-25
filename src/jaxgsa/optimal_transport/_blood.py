"""Adapter: the transport costs in Blood, a systems language.

For ``engine="blood"`` this replaces the Sinkhorn solves of one point cloud,
or the closed-form costs of the univariate mode, and nothing else. The checks,
the partition, the bootstrap rows, the standardization, the intervals and the
warnings are the code both engines share.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.batching import get_memory_budget, resolve_batch_size
from jaxgsa._core.engines import host_outputs, load_engine, scaled_outputs
from jaxgsa._core.validation import _zero_variance_mask

_METHOD = "jaxgsa.optimal_transport.analyze"

# Live float64 ``(N, P)`` blocks of one solve.
_BLOCKS = 4


def _whole(group: tuple[Array, Array], n_replicates: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the class members and sizes of a group for every replicate and parameter."""
    members, sizes = (np.asarray(a) for a in group)
    shape = (n_replicates, *members.shape[1:])
    return np.broadcast_to(members, shape), np.broadcast_to(sizes, shape[:-1])


def univariate_slice_width(Y_3d: Array, slice_chunk_size: int | None) -> int:
    """Return the number of output columns that :func:`univariate` solves per kernel call."""
    n, T, K = Y_3d.shape
    # The kernel holds each output twice, and its rows in order.
    return resolve_batch_size(24 * n, T * K, slice_chunk_size)


def univariate(
    Y_3d: Array,
    all_idx: Array,
    groups: list[tuple[Array, Array]],
    slice_chunk_size: int | None,
) -> tuple[Array, Array, Array, Array]:
    """Do the work of ``_run_univariate``, with the parameters in group order.

    Args:
        Y_3d: Output promoted to ``(N, T, K)``.
        all_idx: Replicate row indices, shape ``(R, N)``.
        groups: Canonical ``(cls_idx, counts)`` partition groups.
        slice_chunk_size: Output columns per kernel call, or ``None`` for a
            memory-aware default.

    Returns:
        ``(ot, advective, diffusive, degenerate)`` of shapes ``(R, T, K, D)``
        three times and ``(R, T, K)``.
    """
    solve = load_engine("blood", _METHOD).ot1d
    n, T, K = Y_3d.shape
    columns = Y_3d.reshape(n, -1)
    values, rows = scaled_outputs(columns, _METHOD), np.asarray(all_idx)
    layouts = [_whole(group, len(rows)) for group in groups]
    width = univariate_slice_width(Y_3d, slice_chunk_size)
    dtype = jnp.result_type(Y_3d.dtype, jnp.float32)
    # The columns that the zero-variance warning names get 0, as in the JAX kernel.
    # An infinite column stays undefined.
    named = np.asarray(_zero_variance_mask(columns) & jnp.isfinite(columns).all(axis=0))
    parts = []
    for members, sizes in layouts:
        blocks = [
            solve(values[:, at : at + width], rows, members, sizes)
            for at in range(0, T * K, width)
        ]
        parts.append([np.concatenate(arrays, axis=1) for arrays in zip(*blocks)])
    ot, adv, diff = (
        jnp.asarray(
            np.where(named[:, None], 0.0, np.concatenate(arrays, axis=-1)).reshape(
                len(rows), T, K, -1
            ),
            dtype,
        )
        for arrays in list(zip(*parts))[:3]
    )
    return ot, adv, diff, jnp.asarray((parts[0][3] | named).reshape(len(rows), T, K))


def class_costs(
    Z: Array,
    all_idx: Array,
    groups: tuple[tuple[Array, Array], ...],
    *,
    epsilon: float,
    max_iter: int,
    tol: float,
) -> list[tuple[Array, Array, Array, np.ndarray, Array]]:
    """Solve every class of every replicate of one cloud.

    Args:
        Z: Point cloud, shape ``(N, E)``.
        all_idx: Replicate row indices, shape ``(R, N)``.
        groups: Canonical ``(cls_idx, counts)`` partition groups.
        epsilon: Entropic regularization strength.
        max_iter: Iteration cap.
        tol: Marginal stopping tolerance.

    Returns:
        Per group ``(cost, advective, weights, n_bad, V)``: two ``(R, Dg, M)``
        arrays of class costs, the class weights in the same shape, the
        unconverged solves per replicate, ``(R,)``, and ``2 * tr(Cov)`` per
        replicate, ``(R,)``.
    """
    solve = load_engine("blood", _METHOD).ot
    cloud, rows = host_outputs(Z, _METHOD), np.asarray(all_idx)
    n = cloud.shape[0]
    # The variance of equal points can round to a little above 0, as in the JAX kernel.
    point = np.unique(cloud, axis=0, return_inverse=True)[1].reshape(-1)[rows]
    constant = (point == point[:, :1]).all(axis=1)
    parts = []
    for group in groups:
        members, sizes = _whole(group, len(rows))
        cost, advective, error, V = solve(
            cloud,
            rows,
            members,
            sizes,
            epsilon=epsilon,
            max_iter=max_iter,
            tol=tol,
            workers=max(1, get_memory_budget() // (8 * _BLOCKS * n * members.shape[-1])),
        )
        parts.append(
            (
                jnp.asarray(cost, Z.dtype),
                jnp.asarray(advective, Z.dtype),
                jnp.asarray(sizes / n, Z.dtype),
                (~(error <= tol)).sum(axis=(1, 2)),
                jnp.asarray(np.where(constant & np.isfinite(V), 0.0, V), Z.dtype),
            )
        )
    return parts
