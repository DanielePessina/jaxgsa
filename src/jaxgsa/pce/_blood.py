"""Adapter: the bootstrap refits of ``analyze`` in Blood, a systems language.

:func:`bootstrap_indices` replaces the replicate loop of
``_bootstrap_indices`` for ``engine="blood"``, and nothing else. The point
fit, the bootstrap draws, the intervals and the checks are the code both
engines share.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.bootstrap import replicate_row_matrix
from jaxgsa._core.engines import host_outputs, load_engine
from jaxgsa.pce._engine import WHITENED_MARGIN_MIN

_METHOD = "jaxgsa.pce.analyze"


def bootstrap_indices(
    key: Array,
    n_bootstrap: int,
    operands: tuple[Array, ...],
    multi_index: np.ndarray,
    ridge: float | None,
    by_qr: Callable[[Array], tuple[Array, ...]],
) -> tuple[Array, Array, Array, Array, Array]:
    """Refit the expansion on every row resample with the Blood kernel.

    Args:
        key: The caller's PRNG key. The draws are those of the JAX engine.
        n_bootstrap: Number of replicates.
        operands: ``(X, Y_3d, Q, R)`` from ``_bootstrap_operands``.
        multi_index: Multi-index of the expansion, ``(n_terms, D)``.
        ridge: As in :func:`jaxgsa.pce.analyze`.
        by_qr: Fits one resample from its row indices. It serves the
            resamples that the kernel reports as too close to singular.

    Returns:
        ``(S1, ST, S2, pivot_share, ridge_ratio)`` draws, as
        ``_bootstrap_indices`` returns them.
    """
    _, Y_3d, Q, R = operands
    N, T, K = Y_3d.shape
    rows = replicate_row_matrix(key, n_bootstrap, N)
    *draws, margin = load_engine("blood", _METHOD).pce(
        np.asarray(Q),
        np.asarray(R),
        host_outputs(Y_3d, _METHOD).reshape(N, T * K),
        np.asarray(rows),
        multi_index > 0,
        ridge=ridge,
    )
    S1, ST, S2, share, ratio = (np.array(x) for x in draws)
    D = multi_index.shape[1]
    out = (
        S1.reshape(-1, T, K, D),
        ST.reshape(-1, T, K, D),
        S2.reshape(-1, T, K, D, D),
        share,
        ratio,
    )
    limit = WHITENED_MARGIN_MIN[0 if Y_3d.dtype == jnp.float64 else 1]
    # The margin is NaN where the kernel gave up, and NaN fails this test.
    for r in np.flatnonzero(~(margin > limit)):
        for ours, theirs in zip(out, by_qr(rows[r]), strict=True):
            ours[r] = np.asarray(theirs)
    S1, ST, S2, share, ratio = (jnp.asarray(x) for x in out)
    return S1, ST, S2, share, ratio
