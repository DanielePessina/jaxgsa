"""Adapter: the Morris screening measures in Blood, a systems language.

For ``engine="blood"`` this gives the standardization, the elementary effects and
their measures, on the sample and on resamples of its trajectories.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from jaxgsa._core.engines import host_outputs, scaled_outputs
from jaxgsa._core.entry import Context
from jaxgsa._core.host import Columns, over_resamples

_METHOD = "jaxgsa.morris.analyze"
_Measures = tuple[np.ndarray, ...]


def _standard_deviations(ctx: Context, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the outputs and their standard deviations, 1 for an output without variance.

    The outputs come back smaller where their squares would overflow.
    """
    assert ctx.blood is not None
    columns = Columns.of(ctx.blood, values) if ctx.columns is None else ctx.columns
    if np.isinf(columns.rounded_variance).any():
        values = scaled_outputs(values, _METHOD, only_down=True, columns=columns)
        columns = Columns.of(ctx.blood, values)
    variance = np.where(columns.zero_variance(), 1, columns.rounded_variance)
    return values, np.sqrt(variance)


def measures(
    ctx: Context,
    Y: Any,
    idx_after: np.ndarray,
    idx_before: np.ndarray,
    delta: np.ndarray,
    standardize_outputs: bool,
) -> Callable[[np.ndarray], _Measures]:
    """Return the function of the trajectories ``(R, r)`` that gives the measures.

    Args:
        ctx: The settled call.
        Y: Expanded outputs of the kept trajectories, ``(r * (D + 1), T, K)``.
        idx_after: Rows of the perturbed points, ``(r, D)``.
        idx_before: Rows of the reference points, ``(r, D)``.
        delta: Steps, ``(r, D)``.
        standardize_outputs: As in ``analyze``.

    Returns:
        A function that returns ``(mu, mu_star, sigma)``, each ``(R, T, K, D)``.
    """
    blood = ctx.blood
    assert blood is not None
    values = host_outputs(Y, _METHOD).reshape(Y.shape[0], -1)
    shape, dtype, spread = (-1, *Y.shape[1:], delta.shape[1]), values.dtype, None
    if standardize_outputs:
        values, spread = _standard_deviations(ctx, values)

    def run(rows: np.ndarray) -> _Measures:
        found = blood.morris(values, idx_after, idx_before, delta, rows, spread=spread)
        # A measure that does not fit float32 is infinite, as in JAX.
        with np.errstate(over="ignore"):
            return tuple(m.reshape(shape).astype(dtype, copy=False) for m in found)

    return run


def point_estimates(run: Callable[[np.ndarray], _Measures], r: int) -> _Measures:
    """Do the work of ``_measures``: ``(mu, mu_star, sigma)``, each ``(T, K, D)``."""
    return tuple(m[0] for m in run(np.arange(r, dtype=np.int32)[None]))


def bootstrap_draws(
    ctx: Context, seed: int, n_bootstrap: int, r: int, run: Callable[[np.ndarray], _Measures]
) -> _Measures:
    """Do the work of ``_bootstrap_draws``: the same three, each ``(n_bootstrap, T, K, D)``."""
    assert ctx.blood is not None
    return over_resamples(ctx.blood, seed, n_bootstrap, r, run)
