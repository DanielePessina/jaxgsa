"""Adapter: the eFAST indices in a compiled engine."""

from __future__ import annotations

import numpy as np

from jaxgsa._core.entry import Context
from jaxgsa._core.host import index_dtype, kernel_outputs


def indices_from_outputs(
    ctx: Context, *, omega: int, harmonics: int, low: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Do the work of ``_indices_from_outputs``.

    Args:
        ctx: The settled call.
        omega: Frequency of the input of a curve.
        harmonics: Number of its multiples to count.
        low: The highest frequency to count for the other inputs.

    Returns:
        ``(S1, ST, no_variance)``: the indices at the rank of the outputs, and the flag of each
        curve and output, ``(D, T * K)``.
    """
    Y, D = ctx.Y, ctx.problem.n_params
    values = kernel_outputs(Y, ctx.method, ctx.engine)
    S1, ST, flat = ctx.blood.efast(values, D, omega=omega, harmonics=harmonics, low=low)
    slice_zero = ctx.scan().zero_variance()
    dtype = index_dtype(Y, np.int64, np.uint64)
    S1, ST = (
        np.where(slice_zero, np.nan, a).T.reshape(*Y.shape[1:], D).astype(dtype) for a in (S1, ST)
    )
    return S1, ST, flat & ~slice_zero
