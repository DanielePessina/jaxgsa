"""Adapter: the joint-mode transport solves in Blood, a systems language.

For ``engine="blood"`` this replaces the Sinkhorn solves of one point cloud,
and nothing else. The checks, the partition, the bootstrap rows, the
standardization, the intervals and the warnings are the code both engines share.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.engines import host_outputs, load_engine

_METHOD = "jaxgsa.optimal_transport.analyze"

# Live float64 ``(N, P)`` blocks of one solve.
_BLOCKS = 4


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
    for cls_idx, counts in groups:
        members, sizes = np.asarray(cls_idx), np.asarray(counts)
        shape = (len(rows), *members.shape[1:])
        members, sizes = np.broadcast_to(members, shape), np.broadcast_to(sizes, shape[:-1])
        cost, advective, error, V = solve(
            cloud,
            rows,
            members,
            sizes,
            epsilon=epsilon,
            max_iter=max_iter,
            tol=tol,
            workers=max(1, get_memory_budget() // (8 * _BLOCKS * n * shape[-1])),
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
