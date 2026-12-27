"""Adapter: the Kucherenko indices in a compiled engine."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from jaxgsa._core.entry import Context
from jaxgsa._core.host import Columns, host_array, kernel_outputs, on_sample, over_resamples


class Estimates(NamedTuple):
    """What the kernel gives for one design, with one row per index and one column per output.

    Attributes:
        first: ``S1`` or, for ``subsets="all"``, the closed index of every subset, ``(M, S)``.
        second: ``ST`` or the total index of every subset, ``(M, S)``.
        variance: Output variance, ``(S,)``.
        draws: ``first`` and ``second`` on each resample, ``(R, M, S)``, or None.
        joint: The outputs of the joint rows, ``(n, S)`` or ``(2 n, S)``.
        zero: Whether the joint rows of an output have no variance, ``(S,)``.
    """

    first: np.ndarray
    second: np.ndarray
    variance: np.ndarray
    draws: tuple[np.ndarray, np.ndarray] | None
    joint: np.ndarray
    zero: np.ndarray


def estimates(
    ctx: Context, *, n_blocks: int, subsets: bool, seed: int | None, n_bootstrap: int
) -> Estimates:
    """Do the work of ``_estimate`` or ``_estimate_subsets``, and of ``_bootstrap_estimates``.

    Args:
        ctx: The settled call.
        n_blocks: Number of blocks of the design.
        subsets: Whether it is a ``subsets="all"`` design.
        seed: Seed of the resamples.
        n_bootstrap: Number of resamples.
    """
    values = kernel_outputs(ctx.Y, ctx.method).reshape(len(ctx.Y), -1)
    n, columns = int(ctx.keep.sum()), ctx.columns
    if n < len(ctx.keep):
        values, columns = values[np.tile(ctx.keep, n_blocks)], None
    scale = np.ones(values.shape[1])
    if values.dtype == np.float64:  # squares of float32 values fit the float64 kernel
        columns = Columns.of(ctx.rust, values) if columns is None else columns
        scale = columns.overflow_scale()
        values = values if (scale == 1).all() else values * scale
    if subsets:
        # Block m + 1 keeps the subset m = 1 .. 2^D - 2. It gives the closed index of m, and the
        # total index of the other inputs. In reverse order, these are again 1 .. 2^D - 2.
        joint, closed = 2, np.arange(2, n_blocks)
        total = closed[::-1]
    else:
        joint, half = 1, (n_blocks + 1) // 2
        closed, total = np.arange(1, half), np.arange(half, n_blocks)

    def run(rows: np.ndarray) -> tuple[np.ndarray, ...]:
        *indices, variance = ctx.rust.kucherenko(
            values, n, rows, closed=closed, total=total, joint=joint
        )
        if subsets:  # both indices of the full set are 1
            full = np.where(variance > 0, 1.0, np.nan)[:, None]
            indices = [np.concatenate([index, full], axis=1) for index in indices]
        return *indices, variance

    first, second, variance = on_sample(run, n)
    draws = None
    if n_bootstrap > 0:
        assert seed is not None  # a missing key was refused by prepare
        draws = over_resamples(ctx.rust, seed, n_bootstrap, n, run)[:2]
    # A variance that does not fit the dtype is infinite. Two steps, as the square underflows.
    with np.errstate(over="ignore"):
        variance = variance / scale / scale
    rows = values[: joint * n]
    # The variance is a float64 one, as in JAX, if JAX has float64.
    zero = Columns.of(ctx.rust, host_array(rows.astype(np.float64, copy=False))).zero_variance()
    return Estimates(first, second, variance, draws, rows, zero)
