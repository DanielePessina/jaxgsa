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
) -> Callable[..., tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]]:
    """Return the function of the rows of some resamples that gives the measures.

    On the sample it does the work of ``bounds_from_moments`` and the steps
    before it, and on resamples that of ``_bootstrap_draws``.

    Args:
        ctx: The settled call.
        dfdx: The derivatives, ``(N, T, K, D)``.
        standardize_outputs: As in ``analyze``.

    Returns:
        A function of the rows ``(R, N)``, or of ``None`` for the sample itself. It
        returns the four measures by name, each ``(R, T, K, D)`` or ``(T, K, D)``,
        the variance of the outputs, ``(T, K)``, and the mask of the outputs without
        variance, ``(T * K,)``.
    """
    Y = ctx.Y3
    values, slopes = (kernel_outputs(a, ctx.method) for a in (Y, dfdx))
    # The kernel works in one precision.
    values, slopes = (
        a.astype(np.result_type(values, slopes), copy=False).reshape(len(Y), -1, *tail)
        for a, tail in ((values, ()), (slopes, dfdx.shape[3:]))
    )
    of_y, of_dfdx = (index_dtype(a, np.int64, np.uint64) for a in (Y, dfdx))
    bounds = np.result_type(of_y, of_dfdx)
    moments = bounds if standardize_outputs else of_dfdx
    dtypes = {"nu": moments, "mu": moments, "upper_bound": bounds, "lower_bound": bounds}
    constants = axis_constants(ctx.problem)

    def run(rows: np.ndarray | None) -> Any:
        measures, variance, constant = ctx.rust.dgsm(
            values, slopes, *constants, rows=rows, standardize=standardize_outputs
        )
        shape = dfdx.shape[1:] if rows is None else (len(rows), *dfdx.shape[1:])
        # A measure that does not fit float32 is infinite, as in JAX.
        with np.errstate(over="ignore"):
            found = {
                name: a.reshape(shape).astype(dtype, copy=False)
                for (name, dtype), a in zip(dtypes.items(), measures, strict=True)
            }
            variance = variance.reshape(Y.shape[1:]).astype(of_y, copy=False)
        return found, variance, constant

    return run
