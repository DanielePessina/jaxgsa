"""Adapter: the bootstrap refits of ``analyze`` in Blood, a systems language.

:func:`bootstrap_indices` replaces the replicate loop of
``_bootstrap_indices`` for ``engine="blood"``, and nothing else, in
``pce.analyze`` and in ``shapley.analyze``. The point fit, the bootstrap
draws, the intervals and the checks are the code both engines share.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.bootstrap import replicate_row_matrix
from jaxgsa._core.engines import host_outputs, load_engine
from jaxgsa.pce._engine import WHITENED_MARGIN_MIN

_FIELDS = ("S1", "ST", "S2", "pivot_share", "ridge_ratio", "margin", "Sh")


def bootstrap_indices(
    key: Array,
    n_bootstrap: int,
    operands: tuple[Array, ...],
    multi_index: np.ndarray,
    ridge: float | None,
    by_qr: Callable[[Array], tuple[Array, ...]],
    *,
    fields: tuple[str, ...] = ("S1", "ST", "S2", "pivot_share", "ridge_ratio"),
    method: str = "jaxgsa.pce.analyze",
) -> tuple[Array, ...]:
    """Refit the expansion on every row resample with the Blood kernel.

    Args:
        key: The caller's PRNG key. The draws are those of the JAX engine.
        n_bootstrap: Number of replicates.
        operands: ``(X, Y_3d, Q, R)`` from ``_bootstrap_operands``.
        multi_index: Multi-index of the expansion, ``(n_terms, D)``.
        ridge: As in :func:`jaxgsa.pce.analyze`.
        by_qr: Fits one resample from its row indices and returns ``fields``.
            It serves the resamples that the kernel reports as too close to
            singular.
        fields: What to return, by the names in ``_FIELDS``.
        method: Name of the calling method, for the messages.

    Returns:
        The draws of each field, ``n_bootstrap`` first. An index has the
        shape ``(T, K, D)`` after that, and ``S2`` has ``(T, K, D, D)``.
    """
    _, Y_3d, Q, R = operands
    N, T, K = Y_3d.shape
    rows = replicate_row_matrix(key, n_bootstrap, N)
    arrays = load_engine("blood", method).pce(
        np.asarray(Q),
        np.asarray(R),
        host_outputs(Y_3d, method).reshape(N, T * K),
        np.asarray(rows),
        multi_index > 0,
        ridge=ridge,
        second="S2" in fields,
    )
    draws = dict(zip(_FIELDS, arrays, strict=True))
    out = tuple(
        # A field with one value per replicate has one axis.
        np.array(a).reshape(-1, T, K, *a.shape[2:]) if a.ndim > 1 else np.array(a)
        for a in (draws[name] for name in fields)
    )
    limit = WHITENED_MARGIN_MIN[0 if Y_3d.dtype == jnp.float64 else 1]
    # The margin is NaN where the kernel gave up, and NaN fails this test.
    for r in np.flatnonzero(~(draws["margin"] > limit)):
        for ours, theirs in zip(out, by_qr(rows[r]), strict=True):
            ours[r] = np.asarray(theirs)
    return tuple(jnp.asarray(a) for a in out)
