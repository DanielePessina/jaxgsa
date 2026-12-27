"""Adapter: the DGSM moments and bounds in a compiled engine.

JAX still differentiates a model. The engine takes over from the outputs and
their derivatives.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from jax import Array

from jaxgsa._core.entry import Context
from jaxgsa._core.host import index_dtype, kernel_outputs
from jaxgsa.dgsm._core import jac_batches
from jaxgsa.dgsm._poincare import axis_constants


def evaluate(fn: Callable, X: Array, batch_size: int | None, n_outputs: int) -> tuple[Any, Any]:
    """Return the outputs of a model and its derivatives at every row, as NumPy arrays.

    Args:
        fn: One-sample model.
        X: The validated sample, ``(N, D)``.
        batch_size: Rows that JAX differentiates at a time, as in ``analyze``.
        n_outputs: ``T * K``.
    """
    Y, dfdx, at = None, None, 0
    for jac, y, _ in jac_batches(fn, X, batch_size, n_outputs=n_outputs):
        if Y is None or dfdx is None:
            Y, dfdx = (np.empty((len(X), *a.shape[1:]), a.dtype) for a in (y, jac))
        Y[at : at + len(y)], dfdx[at : at + len(y)] = y, jac
        at += len(y)
    assert Y is not None and dfdx is not None  # a sample has rows
    return Y, dfdx


def kernel(
    ctx: Context, dfdx: np.ndarray, standardize_outputs: bool
) -> Callable[[np.ndarray], tuple[np.ndarray, ...]]:
    """Return the function of the rows ``(R, N)`` that gives the measures.

    On the sample it does the work of ``bounds_from_moments`` and the steps
    before it, and on resamples that of ``_bootstrap_draws``.

    Args:
        ctx: The settled call.
        dfdx: The derivatives, ``(N, T, K, D)``.
        standardize_outputs: As in ``analyze``.

    Returns:
        A function that returns ``nu``, ``mu``, the upper bound and the lower
        bound, each ``(R, T, K, D)``, and the variance of the outputs,
        ``(R, T, K)``, which is 0 for an output without variance.
    """
    Y, D = ctx.Y3, ctx.problem.n_params
    values, slopes = (kernel_outputs(a, ctx.method) for a in (Y, dfdx))
    # The kernel works in one precision.
    wide = np.result_type(values, slopes)
    values = values.astype(wide, copy=False).reshape(len(Y), -1)
    slopes = slopes.astype(wide, copy=False).reshape(*values.shape, D)
    of_y, of_dfdx = (index_dtype(a, np.int64, np.uint64) for a in (Y, dfdx))
    bounds = np.result_type(of_y, of_dfdx)
    moments = bounds if standardize_outputs else of_dfdx
    dtypes = (moments, moments, bounds, bounds, of_y)
    constants = axis_constants(ctx.problem)

    def run(rows: np.ndarray) -> tuple[np.ndarray, ...]:
        *found, variance = ctx.rust.dgsm(
            values, slopes, rows, *constants, standardize=standardize_outputs
        )
        found = [a.reshape(-1, *dfdx.shape[1:]) for a in found]
        found.append(variance.reshape(-1, *Y.shape[1:]))
        # A measure that does not fit float32 is infinite, as in JAX.
        with np.errstate(over="ignore"):
            return tuple(a.astype(t, copy=False) for a, t in zip(found, dtypes, strict=True))

    return run
