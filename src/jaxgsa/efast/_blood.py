"""Adapter: the eFAST indices in Blood, a systems language.

For ``engine="blood"`` this gives the indices of every search curve.
"""

from __future__ import annotations

import numpy as np

from jaxgsa._core.engines import host_outputs
from jaxgsa._core.entry import Context
from jaxgsa._core.host import Columns, index_dtype

_METHOD = "jaxgsa.efast.analyze"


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
    blood, Y, D = ctx.blood, ctx.Y, ctx.problem.n_params
    assert blood is not None
    values = host_outputs(Y, _METHOD)
    S1, ST, flat = blood.efast(values, D, omega=omega, harmonics=harmonics, low=low)
    slice_zero = ctx.zero_mask
    if slice_zero is None:
        slice_zero = Columns.of(blood, Y).zero_variance()
    S1, ST = (
        np.where(slice_zero, np.nan, a)
        .T.reshape(*Y.shape[1:], D)
        .astype(index_dtype(Y), copy=False)
        for a in (S1, ST)
    )
    return S1, ST, flat & ~slice_zero
