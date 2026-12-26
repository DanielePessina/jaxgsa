"""Adapter: the Morris screening measures in a compiled engine.

The kernel gives the elementary effects and their measures. The outputs are
standardized here.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from jaxgsa._core.entry import Context
from jaxgsa._core.host import Columns, kernel_outputs, scaled_outputs


def _standard_deviations(ctx: Context, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the outputs and their standard deviations, 1 for an output without variance.

    The outputs come back smaller where their squares would overflow.
    """
    # A drop of trajectories leaves the context without a scan of these rows.
    columns = Columns.of(ctx.blood, values) if ctx.columns is None else ctx.columns
    if np.isinf(columns.rounded_variance).any():
        values = scaled_outputs(values, columns, ctx.method, ctx.engine, only_down=True)
        columns = Columns.of(ctx.blood, values)
    variance = np.where(columns.zero_variance(), 1, columns.rounded_variance)
    return values, np.sqrt(variance)


def kernel(
    ctx: Context,
    Y: np.ndarray,
    idx_after: np.ndarray,
    idx_before: np.ndarray,
    delta: np.ndarray,
    standardize_outputs: bool,
) -> Callable[[np.ndarray], tuple[np.ndarray, ...]]:
    """Return the function of the trajectories ``(R, r)`` that gives the measures.

    On all trajectories it does the work of ``_measures``, and on resamples
    that of ``_bootstrap_draws``.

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
    values, spread = kernel_outputs(Y, ctx.method, ctx.engine).reshape(len(Y), -1), None
    shape, dtype = (-1, *Y.shape[1:], delta.shape[1]), values.dtype
    if standardize_outputs:
        values, spread = _standard_deviations(ctx, values)

    def run(rows: np.ndarray) -> tuple[np.ndarray, ...]:
        found = ctx.blood.morris(values, idx_after, idx_before, delta, rows, spread=spread)
        # A measure that does not fit float32 is infinite, as in JAX.
        with np.errstate(over="ignore"):
            return tuple(m.reshape(shape).astype(dtype, copy=False) for m in found)

    return run
