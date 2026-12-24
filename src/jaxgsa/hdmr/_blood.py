"""Adapter: the bootstrap refits of ``analyze`` in Blood, a systems language.

:func:`bootstrap_indices` replaces the replicate loop of
``_bootstrap_indices`` for ``engine="blood"``, and nothing else. The point
fit, the bases, the bootstrap draws, the intervals and the checks are the code
both engines share.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.bootstrap import replicate_row_matrix
from jaxgsa._core.engines import host_outputs, load_engine

_METHOD = "jaxgsa.hdmr.analyze"


def bootstrap_indices(
    key: Array,
    n_bootstrap: int,
    Y_3d: Array,
    B: Array,
    *,
    D: int,
    n_intervals: int,
    max_iter: int,
    ridge: float,
    by_jax: Callable[[Array], dict[str, Array]],
) -> tuple[Array, Array]:
    """Refit the expansion on every row resample with the Blood kernel.

    Args:
        key: The caller's PRNG key. The draws are those of the JAX engine.
        n_bootstrap: Number of replicates.
        Y_3d: Outputs, shape ``(N, T, K)``, float64.
        B: Bases of the sample from :func:`jaxgsa.hdmr._resample.build_basis`, or
            from ``build_first_order_basis`` for an order-1 fit.
        D: Number of inputs.
        n_intervals: B-spline intervals per dimension.
        max_iter: Maximum backfitting iterations.
        ridge: Relative Tikhonov ridge.
        by_jax: Fits one resample from its row indices. It serves the
            resamples in which a factorization of the kernel failed.

    Returns:
        ``(Sa, S)`` draws, each of shape ``(n_bootstrap, T, K, n_terms)``.
    """
    N, T, K = Y_3d.shape
    rows, basis = replicate_row_matrix(key, n_bootstrap, N), np.asarray(B)
    if not (finite := np.isfinite(basis)).all():
        # In the JAX kernel a non-finite input takes part in every resample, also in one that
        # does not draw its row, because it multiplies each row by its count.
        basis = np.where(finite.all(axis=0), basis, np.nan)
    Sa, S, ok = load_engine("blood", _METHOD).hdmr(
        basis,
        host_outputs(Y_3d, _METHOD).reshape(N, T * K),
        np.asarray(rows),
        inputs=D,
        n_intervals=n_intervals,
        max_iter=max_iter,
        ridge=ridge,
    )
    Sa, S = (np.array(x).reshape(n_bootstrap, T, K, -1) for x in (Sa, S))
    for r in np.flatnonzero(~ok):
        fit = by_jax(rows[r])
        Sa[r], S[r] = np.asarray(fit["Sa"]), np.asarray(fit["S"])
    return jnp.asarray(Sa), jnp.asarray(S)
