"""Rank-based first-order Sobol' index estimator.

Sort the sample by one input, pair each output with the output of the
next-ranked row, and read the first-order index off the lag-one
autocovariance of that sorted output sequence. If the output depends
strongly on the input, neighbours in the sort have similar outputs and the
autocovariance is large.

Array shape conventions used throughout:
    N  — number of samples
    D  — number of parameters
    T  — number of time steps (singleton-squeezed when absent)
    K  — number of output variables (singleton-squeezed when absent)

For one parameter, let ``pi(j)`` be the rank of ``X_ij`` among the ``N``
values of that column, and let ``N(j)`` be the row with rank ``pi(j) + 1``.
The row with the largest rank pairs with the row of rank 1. The estimator is::

    S1_i = (mean_j(Y_j * Y_N(j)) - mean(Y)**2) / (mean(Y**2) - mean(Y)**2)

The ranking uses a stable sort, so tied input values keep their row order.
The wrap-around pairing makes ``N(.)`` a permutation of the rows. The mean of
``Y_N(j)`` then equals the mean of ``Y``, so the numerator is the mean
product of the centred outputs. The kernel works on centred outputs, which
avoids the cancellation in ``mean(Y_j * Y_N(j)) - mean(Y)**2`` in float32.
The centring takes two passes (:func:`jaxgsa._core.moments.centre`), so a
nearly constant output is not centred on a mean whose rounding error is as
large as its spread.

The kernel is one stable ``argsort`` of ``X`` per column, a gather, a roll and
two means. It maps over the parameters with ``lax.map``, so the working set
is ``N * T * K`` elements rather than ``D`` times that. It also maps over
chunks of the flattened ``T * K`` output slices (``slice_chunk_size``), so
the working set is ``N`` times the chunk width.

References:
    Gamboa, Gremaud, Klein & Lagnoux (2022). Global sensitivity analysis: a
    novel generation of mighty estimators based on rank statistics.
    Bernoulli 28(4):2345-2374. doi:10.3150/21-BEJ1421. arXiv:2003.01772,
    Sec. 2.3 eq. (8) (the neighbour map N) and Sec. 3.2 eq. (20) (the
    estimator).
    Chatterjee (2021). A new coefficient of correlation. Journal of the
    American Statistical Association 116(536):2009-2022. (The rank-pairing
    idea that the estimator builds on.)
"""

from __future__ import annotations

from functools import partial
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core import cpu
from jaxgsa._core import moments as _moments
from jaxgsa._core import verbose as _verbose
from jaxgsa._core.batching import resolve_batch_size
from jaxgsa._core.bootstrap import draw_order, draw_width, shuffle_keys
from jaxgsa._core.column_chunks import map_column_chunks
from jaxgsa._core.engines import ENGINE_NAMES
from jaxgsa._core.entry import (
    Context,
    _user_stacklevel,
    bootstrap_checks,
    check_scalars,
    gates,
    one_of,
    positive_int,
    prepare,
    require,
    validate_inputs,
)
from jaxgsa._core.host import on_sample, over_resamples, resolve_key
from jaxgsa._core.invalid import OnInvalid
from jaxgsa._core.irregular import (
    IrregularResult,
    IrregularY,
    _fwd_kwargs,
    _is_irregular_y,
    analyze_irregular,
)
from jaxgsa._core.partition import _MAX_PACKED_ROWS
from jaxgsa._core.precision import runs_on_cpu
from jaxgsa._core.result import CIInfo
from jaxgsa._core.threads import map_blocks
from jaxgsa._core.validation import (
    _centred_zero_variance_stats_of,
    _prepare_Y,
    _validate_output,
    _warn_zero_variance_slices,
    _zero_variance_mask,
)
from jaxgsa.problem import Problem
from jaxgsa.rank import _blood
from jaxgsa.rank._result import RankResult

# Keyword-only parameters the irregular engine forwards unchanged to the
# per-channel recursive analyze() calls. verbose is excluded: the engine owns it.
_IRREGULAR_KWARGS = (
    "n_bootstrap",
    "conf_level",
    "ci_method",
    "key",
    "slice_chunk_size",
    "on_invalid",
    "keep_replicates",
    "engine",
)

# Fewest samples for which "the next-ranked row" means something.
_MIN_KEPT = 3

# Share of the rows each confidence-interval resample keeps. Same default as
# the R package ``sensitivity`` (``nsample = round(0.8 * nrow(X))``).
_SUBSAMPLE_FRACTION = 0.8

# Why a rank draw is NaN, for the shared dropped-draw warning. A non-finite
# output makes the point estimate NaN, so every draw is NaN and none is
# counted; only a constant subsample leaves draws out.
_DROPPED_DRAW_CAUSE = (
    "The resamples are subsamples without replacement. A draw is NaN where all "
    "the outputs its subsample drew in a slice have the same value, so the "
    "index is 0/0 there."
)


# Live (N,)-sized arrays per output slice in the forward pass: the gathered
# column, its centred copy, the sorted copy, its rolled neighbour, and the
# product the mean reads. The automatic slice chunk is sized against this.
_RANK_LIVE_ARRAYS = 6


def _slice_width(
    n_rows: int, n_slices: int, dtype: jnp.dtype, slice_chunk_size: int | None
) -> int:
    """Resolve the number of output slices the kernel reads per chunk.

    Args:
        n_rows: Number of samples ``N``.
        n_slices: Flattened output slices, ``T * K``.
        dtype: Dtype of the outputs.
        slice_chunk_size: The caller's value, or ``None`` to derive one from
            the active memory budget.

    Returns:
        Slices per chunk, in ``[1, n_slices]``.
    """
    itemsize = jnp.dtype(jnp.result_type(dtype, jnp.float32)).itemsize
    return resolve_batch_size(_RANK_LIVE_ARRAYS * n_rows * itemsize, n_slices, slice_chunk_size)


# Largest group of equal values that a subsample order handles without a sort.
_MAX_SMALL_TIE = 4


class _FullOrder(NamedTuple):
    """The order of the full sample, from which each subsample's order is read.

    Attributes:
        order: Rows of the full sample sorted by each input, shape ``(N, D)``.
        tied: For small ties: ``tied[j - 1, i, d]`` is True if places ``i`` and
            ``i + j`` of the order hold equal values, for ``j < _MAX_SMALL_TIE``.
            Shape ``(_MAX_SMALL_TIE - 1, N, D)``. ``None`` if there is no tie, or a
            larger one.
        ranks: For a value that occurs more than ``_MAX_SMALL_TIE`` times in an
            input: dense ranks, as from :func:`jaxgsa._core.partition._dense_ranks`,
            shape ``(N, D)``. ``None`` if there is no such value. Rounding to float32
            gives small ties by chance, and a larger tie comes from discrete data.
    """

    order: Any
    tied: Any = None
    ranks: Any = None


def _full_order(X: Any) -> _FullOrder:
    """Sort the full sample once, for :func:`_subsample_order`.

    It runs in NumPy, which sorts as fast as the compiled program, and reads the ties
    here. So only the code for one kind of ties compiles later, not all three.
    """
    x = np.asarray(X)
    n, D = x.shape
    order = np.argsort(x, axis=0, kind="stable").astype(np.int32)
    values = np.take_along_axis(x, order, axis=0)
    # NaN values count as equal.
    same = (values[1:] == values[:-1]) | (np.isnan(values[1:]) & np.isnan(values[:-1]))
    if not same.any():
        return _FullOrder(order)
    in_order = np.concatenate([np.zeros((1, D), np.uint32), np.cumsum(~same, axis=0)])

    def equal(j: int) -> np.ndarray:
        end = np.zeros((min(j, n), D), dtype=bool)
        return np.concatenate([in_order[j:] == in_order[:-j], end])

    if not equal(_MAX_SMALL_TIE).any():
        return _FullOrder(order, tied=np.stack([equal(j) for j in range(1, _MAX_SMALL_TIE)]))
    ranks = np.empty((n, D), dtype=np.uint32)
    np.put_along_axis(ranks, order, in_order.astype(np.uint32), axis=0)
    return _FullOrder(order, ranks=ranks)


def _subsample_order(X: Array, full: _FullOrder, rows: Array) -> Array:
    """Sort the rows of a subsample by every input, ties in subsample order.

    The subsample's rows come in the same order as in the full sample. So one
    pass over the full order that skips the other rows gives the result, and
    no sort is needed. Within a tie the pass has the order of the full sample.
    Each row of a small tie is moved past the rows of its tie that are on the
    wrong side of it. Data with a larger tie is sorted.

    Args:
        X: Input samples, shape ``(N, D)``.
        full: The order of the full sample, from :func:`_full_order`.
        rows: Rows of the subsample, distinct, shape ``(m,)``.

    Returns:
        ``jnp.argsort(X[rows], axis=0, stable=True)``, shape ``(m, D)``.
    """
    n, m = X.shape[0], rows.shape[0]

    def skip() -> Array:
        # Position of each full-sample row in the subsample, m if it is out.
        position = jnp.full(n, m, dtype=jnp.int32).at[rows].set(jnp.arange(m, dtype=jnp.int32))

        def one_input(order: Array, tied: Array | None) -> Array:
            positions = position[order]
            kept = positions < m
            slot = jnp.cumsum(kept, dtype=jnp.int32) - 1
            for j in range(1, 1 if tied is None else min(_MAX_SMALL_TIE, n)):
                # A row that is out has the largest position, m, so as the
                # second of a pair it never swaps. As the first it must not
                # move the other.
                assert tied is not None
                swapped = tied[j - 1, :-j] & kept[:-j] & (positions[:-j] > positions[j:])
                none = jnp.zeros(j, dtype=jnp.int32)
                step = swapped.astype(jnp.int32)
                slot = slot + jnp.concatenate([step, none]) - jnp.concatenate([none, step])
            # A row that is out writes to the spare last slot.
            slot = jnp.where(kept, slot, m)
            return jnp.zeros(m + 1, dtype=jnp.int32).at[slot].set(positions)[:m]

        axes = (1, None if full.tied is None else 2)
        return jax.vmap(one_input, in_axes=axes, out_axes=1)(full.order, full.tied)

    def sort() -> Array:
        if n > _MAX_PACKED_ROWS:
            return jnp.argsort(X[rows], axis=0, stable=True).astype(jnp.int32)
        # A sort of the integers rank * N + position. On a CPU that is 3x
        # faster than an argsort of floats.
        position = jnp.arange(m, dtype=jnp.uint32)
        keys = jax.lax.sort(full.ranks.T[:, rows] * jnp.uint32(n) + position)  # (D, m)
        return (keys % jnp.uint32(n)).astype(jnp.int32).T

    return skip() if full.ranks is None else sort()


# Pairs of neighbours in one step of :func:`_sum_of_neighbours`, and the largest size of a
# row it reads. The outputs of one block then fit the cache of the CPU.
_PAIRS_PER_STEP = 4
_STEPS_PER_SUM = 16

# Fewest outputs for which it is used.
_MIN_IN_PLACE = 4
_MAX_ROW_BYTES = 2048


def _sum_of_neighbours(y: Array, order: Array) -> Array:
    """Sum the products of neighbours in ``order``, where the last pairs with the first.

    The rows are read in place, a few pairs per step. For many outputs on the CPU that
    is faster than a sum over a sorted copy of ``y``, which does not fit the cache. The
    total is a sum of short sums, because one long sum loses digits in float32.

    Args:
        y: Values, shape ``(m, width)``.
        order: Row order, shape ``(m,)``.

    Returns:
        One sum per column, shape ``(width,)``.
    """

    zero = jnp.zeros_like(y[0])

    def add(total: Array, places: Array) -> tuple[Array, None]:
        values = [y[place] for place in places]
        for first, second in zip(values[:-1], values[1:], strict=True):
            total = total + first * second
        return total, None

    m = order.shape[0]
    ring = jnp.append(order, order[0])
    rest = m % _PAIRS_PER_STEP
    total, _ = add(zero, ring[: rest + 1])
    starts = jnp.arange(rest, m, _PAIRS_PER_STEP)
    steps = ring[starts[:, None] + jnp.arange(_PAIRS_PER_STEP + 1)]
    head = len(steps) % _STEPS_PER_SUM
    total, _ = jax.lax.scan(add, total, steps[:head])
    blocks = steps[head:].reshape(-1, _STEPS_PER_SUM, _PAIRS_PER_STEP + 1)
    return total + jnp.sum(jax.lax.map(lambda b: jax.lax.scan(add, zero, b)[0], blocks), axis=0)


def _rank_columns(
    X: Array,
    Y_cols: Array,
    width: int,
    rows: Array | None = None,
    full: _FullOrder | None = None,
    in_place: bool = False,
) -> Array:
    """Compute rank-based first-order indices for every output column.

    Every index reads one output column alone, so the columns are taken
    ``width`` at a time (:func:`jaxgsa._core.column_chunks.map_column_chunks`)
    and the working set is ``N * width`` elements, not ``N * T * K``.

    Args:
        X: Input samples, shape ``(N, D)``.
        Y_cols: Outputs with the slices flattened, shape ``(N, T * K)``.
        width: Columns per chunk (static at the jit boundary).
        rows: Rows to keep, shape ``(m,)``, or ``None`` for all. A subsample
            gathers its rows inside each chunk, so no subsampled copy of the
            whole of ``Y`` is formed.
        full: The order of ``X``, from :func:`_full_order`. Needed with
            ``rows``, for :func:`_subsample_order`. Without it, ``X`` is sorted
            here.
        in_place: Whether to use :func:`_sum_of_neighbours`.

    Returns:
        Indices, shape ``(T * K, D)``. A column with zero variance gives
        ``NaN``.
    """
    # Stable sort: tied input values keep their row order. One sort serves
    # every chunk.
    if rows is None:
        order = jnp.argsort(X, axis=0, stable=True) if full is None else full.order  # (N, D)
    else:
        assert full is not None
        order = _subsample_order(X, full, rows)

    def one_chunk(cols: Array) -> Array:
        """Indices of one chunk of columns, shape ``(width, D)``."""
        if rows is not None:
            cols = cols[rows]
        # Two-pass centring. Centred on the plain rounded mean, a nearly
        # constant column carries the mean's error in every value, and both
        # the lag product and the variance gain its square, so their ratio
        # goes to 1 (float32, Y = 1 + 1e-6 * x1, N = 256: an inert input
        # scored 0.45, exact -0.07). See jaxgsa._core.moments.
        # The index does not depend on the scale. Without the shrink, the squares
        # of outputs above about 1e19 (float32) or 1e154 (float64) overflow.
        centred = _moments.centre(_moments.shrink_large(cols), axis=0)
        variance = jnp.mean(centred**2, axis=0)  # (width,)
        # The zero-variance warning's own test. On a constant column the
        # ratio below is 0 / 0, or 1.0 if the centring leaves one repeated
        # round-off value, so the exact test decides, not the variance. A
        # column that varies can still have a variance of exactly 0: below
        # the smallest normal float (about 1e-38 in float32) XLA on CPU
        # flushes it to 0. That column is flagged too, and analyze warns
        # about it (_centred_zero_variance_stats_of). Double where: divide by
        # a safe 1 on a flagged column, then put the NaN back, so the
        # gradient of every other column stays finite.
        zero = _zero_variance_mask(cols) | (variance == 0)  # (width,)
        safe_variance = jnp.where(zero, jnp.ones_like(variance), variance)

        # Rematerialised in reverse mode: lax.map would otherwise save the
        # gathered and rolled (N, width) copies of every parameter, D of
        # each, for the backward pass (gradient about 20x Y at D = 8). With
        # the checkpoint only ``param_rows`` is saved and the gather is
        # recomputed.
        @jax.checkpoint
        def one_param(param_rows: Array) -> Array:
            """Lag-one autocovariance of the output sorted by one input column."""
            if in_place:
                ratio = _sum_of_neighbours(centred, param_rows) / len(param_rows) / safe_variance
                return jnp.where(zero, jnp.nan, ratio)
            sorted_y = centred[param_rows]  # (N, width)
            # Rank j pairs with rank j + 1. The largest rank wraps to rank 1.
            neighbour_y = jnp.roll(sorted_y, -1, axis=0)
            ratio = jnp.mean(sorted_y * neighbour_y, axis=0) / safe_variance
            return jnp.where(zero, jnp.nan, ratio)

        return jax.lax.map(one_param, order.T).T  # (width, D)

    return map_column_chunks(one_chunk, Y_cols, width, axis=0)


@partial(jax.jit, static_argnames=("width",))
def _rank_core(X: Array, Y_3d: Array, width: int, full: _FullOrder | None = None) -> Array:
    """Compute rank-based first-order indices for every output slice.

    Args:
        X: Input samples, shape ``(N, D)``.
        Y_3d: Output array promoted to shape ``(N, T, K)``.
        width: Output slices per chunk.
        full: The order of ``X``, if the caller has it.

    Returns:
        Indices, shape ``(T, K, D)``. A slice with zero variance gives ``NaN``.
    """
    n, T, K = Y_3d.shape
    return _rank_columns(X, Y_3d.reshape(n, T * K), width, full=full).reshape(T, K, -1)


def _subsample_size(n: int) -> int:
    """Return how many of the ``n`` rows a subsample keeps."""
    return min(max(int(_SUBSAMPLE_FRACTION * n), 2), n - 1)


def _subsample_rows(key: Any, n: int) -> Array:
    """Draw the distinct rows of one subsample, shape ``(_subsample_size(n),)``."""
    return draw_order(key, n)[: _subsample_size(n)]


@partial(jax.jit, static_argnames=("m", "width", "draw_together", "in_place"))
def _subsample_estimates(
    X: Array,
    Y_3d: Array,
    full: _FullOrder,
    keys: Any,
    m: int,
    width: int,
    draw_together: bool,
    in_place: bool,
) -> Array:
    """Compute the index on one subsample of ``m`` distinct rows per key.

    One compiled program runs every draw. The estimates run one after
    another, so the peak memory is one subsample of the outputs, not all of
    them.

    Args:
        X: Input samples, shape ``(N, D)``.
        Y_3d: Outputs, shape ``(N, T, K)``.
        full: The order of ``X``, from :func:`_full_order`.
        keys: One entry per resample, from
            :func:`jaxgsa._core.bootstrap.shuffle_keys`.
        m: Rows kept in each subsample.
        width: Output slices per chunk.
        draw_together: Draw the rows of every subsample first, in one batch.
            That is 5x faster than one at a time, but holds all the rows at
            once. The rows are the same.
        in_place: As in :func:`_rank_columns`.

    Returns:
        Indices per resample, shape ``(n_resamples, T, K, D)``.
    """
    n, T, K = Y_3d.shape
    Y_cols = Y_3d.reshape(n, T * K)

    def estimate(rows: Array) -> Array:
        return _rank_columns(X, Y_cols, width, rows, full, in_place).reshape(T, K, -1)

    if draw_together:
        return jax.lax.map(estimate, jax.vmap(lambda subkey: _subsample_rows(subkey, n))(keys))
    return jax.lax.map(lambda subkey: estimate(_subsample_rows(subkey, n)), keys)


def _subsample_draws(
    key: Any,
    s1_3d: Any,
    X: Array,
    Y_3d: Array,
    n_resamples: int,
    width: int,
    ctx: Context,
    full: _FullOrder | None,
) -> tuple[Array, Array]:
    """Draw resampled indices by subsampling rows without replacement.

    A resample with replacement repeats rows. Repeated rows have equal inputs,
    so they sort next to each other and pair with their own copy. That adds a
    positive bias (about 0.37 for a parameter with a true index of 0, measured
    on Ishigami at N = 4000), so this estimator cannot use the usual bootstrap.

    Each resample keeps ``m = floor(0.8 * N)`` distinct rows instead. Such an
    estimate scatters around the full-sample estimate less than a fresh
    sample would. The variance ratio is the finite-population factor
    ``(N - m) / m``. The deviations of the resamples from their own mean are
    therefore scaled by ``sqrt(m / (N - m))`` (2 for ``m = 0.8 N``).

    The estimator also carries a bias of order ``1/N``: neighbours in a
    smaller sample are farther apart. A smaller resample has a larger bias,
    so the gap between the resample mean and the point estimate measures it:
    the bias estimate is ``(mean - estimate) * m / (N - m)`` (one Richardson
    extrapolation step). The second set of draws is centred on the point
    estimate minus that bias. :func:`analyze` reports the hull of the two
    intervals. The plain interval misses the true value when the bias exceeds
    the spread, for example for ``Y = X_1``, where the estimate is about
    ``1 - 6/N`` and the spread is of order ``N^(-3/2)``. The corrected
    interval alone under-covers when the bias is small, because the bias
    estimate is noisy. In a simulation (300 samples each, 95% level) the hull
    covered the true value in 96 to 100% of samples for Ishigami at
    ``N = 500`` and ``2000`` and for ``Y = X_1`` at ``N = 200`` and ``1000``.
    It is about 10 to 15% wider than the plain interval.

    The scaling is a heuristic, not an exact result for a rank statistic.
    It degenerates for very small ``N`` (for ``N = 4`` every resample has the
    same value).

    Args:
        key: PRNG key.
        s1_3d: Point estimate, shape ``(T, K, D)``.
        X: Input samples, shape ``(N, D)``.
        Y_3d: Outputs, shape ``(N, T, K)``.
        n_resamples: Number of resamples.
        width: Output slices per chunk.
        ctx: The settled call, which knows the engine.
        full: The order of ``X``. ``None`` for the engine that does not use it.

    Returns:
        ``(plain, corrected)`` scaled draws, each of shape
        ``(n_resamples, T, K, D)``. ``plain`` is centred on the point estimate
        and ``corrected`` on the bias-corrected estimate. A draw is ``NaN``
        where its subsample's index is ``NaN`` (for example, when all the
        subsample's outputs are equal). The mean and the bias estimate are
        taken over the other subsamples.
    """
    n = int(X.shape[0])
    m = _subsample_size(n)
    scale = (m / (n - m)) ** 0.5
    if ctx.blood is not None:
        stacked = over_resamples(
            ctx.blood, key, n_resamples, n, _blood.kernel(ctx), keep=m, shuffled=True
        )
    else:
        assert full is not None
        keys = shuffle_keys(key, n_resamples, n)
        n_slices = Y_3d.shape[1] * Y_3d.shape[2]
        # A sum in float16 would lose digits, and its row count can overflow.
        small = Y_3d.dtype.itemsize < 4 and jnp.issubdtype(Y_3d.dtype, jnp.floating)
        in_place = n_slices >= _MIN_IN_PLACE and not small and runs_on_cpu(X, Y_3d)
        if in_place:
            width = min(width, _MAX_ROW_BYTES // max(Y_3d.dtype.itemsize, 4))
        stacked = map_blocks(
            partial(
                _subsample_estimates,
                m=m,
                width=width,
                draw_together=draw_width(key, n_resamples, n) >= n_resamples,
                in_place=in_place,
            ),
            (X, Y_3d, full),
            keys,
            bytes_per_task=8 * n * (min(width, n_slices) + X.shape[1]) * Y_3d.dtype.itemsize,
        )
    # A subsample whose outputs are all equal has a NaN index, which is right
    # for that subsample. A plain mean would carry the NaN into every draw
    # through ``spread`` and ``corrected`` (N = 32, a 0/1 output with two
    # ones: 600 of 600 draws NaN). nanmean keeps the NaN in that subsample's
    # own draws only. If every subsample is NaN, the mean is NaN, as before.
    stacked = cpu.readable(stacked)
    mean = cpu.readable(ctx.mean_of_draws(stacked))
    spread = scale * (stacked - mean)
    # The estimator carries a bias of order 1/N. Under that model the
    # resample mean sits b (1/m - 1/N) away from the full-sample estimate, so
    # the full-sample bias b/N is (mean - estimate) * m / (N - m).
    corrected = s1_3d - (mean - s1_3d) * (m / (n - m))
    return s1_3d + spread, corrected + spread


def _hull(first: Any, second: Any) -> Array:
    """Return the hull of two ``[lower, upper]`` intervals. A NaN end stays NaN."""
    found = cpu.views(first, second)
    xp, (a, b) = (jnp, (first, second)) if found is None else (np, found)
    return cpu.put(xp.stack([xp.minimum(a[0], b[0]), xp.maximum(a[1], b[1])]), like=first)


class RankIndices(NamedTuple):
    """Plain-array rank-based indices, as returned by :func:`indices`.

    Fields are named like the matching result fields. Tuple unpacking
    works as for a plain tuple.

    Attributes:
        S1: Rank-based first-order index per parameter.
    """

    S1: Array


def indices(
    problem: Problem, X: Array, Y: Array, *, slice_chunk_size: int | None = None
) -> RankIndices:
    """Compute rank-based first-order indices as plain arrays, with no diagnostics.

    This is the transformable core of :func:`analyze`. It runs the same kernel
    on the same data and returns the same numbers, but it does nothing else: no
    non-finite check, no zero-variance warning, no
    :class:`jaxgsa.rank.RankResult`, and no read of any array value on the
    host. So it composes with ``jax.jit`` and ``jax.vmap``. The capability gate
    still runs, because it reads only static problem metadata.

    The estimator reads the ranks of ``X``, which are piecewise constant, so
    the gradient with respect to ``X`` is 0 almost everywhere. The gradient
    with respect to ``Y`` is not 0.

    Tier T4 (behavioural contract): the returned array must equal the ``S1``
    field of ``analyze``'s result on clean outputs, and the function must
    survive ``jit`` and ``vmap``. Checked in ``tests/test_rank.py``.

    Args:
        problem: Problem definition with D parameters.
        X: Input samples, shape ``(N, D)``.
        Y: Model outputs, shape ``(N,)``, ``(N, K)``, or ``(N, T, K)``.
        slice_chunk_size: As in :func:`analyze`. The value changes only the
            peak memory, never an index.

    Returns:
        A one-field :class:`RankIndices` named tuple ``(S1,)``, shaped ``(D,)``, ``(K, D)`` or
        ``(T, K, D)`` to mirror the layout of ``Y``. A tuple, not a bare
        array, because every method's core returns one.

    Raises:
        ValueError: If the problem has categorical parameters, if ``X`` is not
            2-D, if its column count does not match the problem, if ``X`` and
            ``Y`` have differing row counts, if ``Y`` has an invalid rank, or
            if ``slice_chunk_size`` is given and is not an integer of at
            least 1.
    """
    from jaxgsa.rank import _SPEC

    gates(_SPEC, problem, method="jaxgsa.rank.indices")
    check_scalars(
        (positive_int("slice_chunk_size", slice_chunk_size),), method="jaxgsa.rank.indices"
    )
    X_arr = validate_inputs(problem, X)
    Y_arr = _validate_output(Y, int(X_arr.shape[0]), problem)
    Y3, layout = _prepare_Y(Y_arr)
    n, T, K = Y3.shape
    width = _slice_width(n, T * K, Y3.dtype, slice_chunk_size)
    return RankIndices(S1=layout.squeeze(_rank_core(X_arr, Y3, width)))


def analyze(
    problem: Problem,
    X: Array,
    Y: Array | IrregularY,
    *,
    n_bootstrap: int = 0,
    conf_level: float = 0.95,
    ci_method: Literal["quantile", "gaussian"] = "quantile",
    key: Array | int | None = None,
    slice_chunk_size: int | None = None,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    keep_replicates: bool = False,
    engine: Literal["jax", "blood", "rust"] = "jax",
) -> RankResult | IrregularResult:
    """Compute first-order Sobol' indices from a given sample by rank statistics.

    For each parameter, the rows are sorted by that parameter. Each output is
    paired with the output of the next-ranked row, and the last rank pairs with
    the first. The index is the covariance of the pairs divided by the output
    variance (Gamboa et al. 2022, eq. 20). It estimates
    ``S1_i = Var(E[Y | X_i]) / Var(Y)`` from one ``(X, Y)`` sample, with no
    special design and no binning choice.

    Any ``(X, Y)`` pair works. The estimator is cheap, since it needs one sort
    per parameter, and it is consistent for the first-order index.

    Correlated parameters are supported. ``Var(E[Y | X_i]) / Var(Y)`` is
    defined for any joint distribution of the inputs, so a declared
    ``problem.correlation`` or a custom sampler does not invalidate the index.
    Under dependence the index measures the parameter's total first-order
    influence, including the influence it carries through correlated partners.
    A parameter that the model ignores can score above 0 when it correlates
    with an influential parameter. That reading is correct, not an estimation
    error.

    Categorical parameters are refused. Their level codes are heavily tied, and
    the rank pairing is ill defined for ties.

    Ties in a continuous parameter are broken by row order (a stable sort). A
    few ties change nothing of substance. Many ties among the inputs bias the
    index, because row order then decides which outputs pair.

    The confidence intervals do not use the usual bootstrap. A resample with
    replacement repeats rows, repeated rows pair with their own copies, and the
    replicates are biased upward. The resamples here keep 80% of the rows,
    drawn without replacement, and the spread is rescaled to the full sample
    size. See ``n_bootstrap``.

    Use :func:`indices` when you need the same numbers inside ``jit`` or
    ``vmap``.

    Args:
        problem: Problem definition with D parameters.
        X: Input samples, shape ``(N, D)``.
        Y: Model outputs, shape ``(N,)``, ``(N, K)``, or ``(N, T, K)``.
        n_bootstrap: Number of resamples for confidence intervals. ``0``
            disables the confidence intervals. Each resample is a random 80%
            of the rows, drawn without replacement. The deviations from the
            point estimate are scaled by 2 to account for the smaller size.
            The interval is the hull of this interval and the same interval
            centred on a bias-corrected estimate. See the API page.
        conf_level: Confidence level for the intervals.
        ci_method: How the interval endpoints are formed. ``"quantile"``
            (default) reads them off the empirical resample distribution.
            ``"gaussian"`` centres them on the point estimate and takes
            ``+/- z * sd`` of the draws.
        key: A ``jax.random`` key for the resampling. Required when
            ``n_bootstrap > 0``. Pass ``jax.random.key(0)`` if you have an
            integer seed.
        slice_chunk_size: Maximum number of flattened ``T*K`` output slices
            the kernel reads at once. It caps the peak memory, and the memory
            of a gradient, for a large ``T * K``. Every index reads one slice
            alone, so the value never changes a result. ``None`` (default)
            derives one from the active memory budget
            (:func:`jaxgsa.config.set_memory_budget`). An explicit value wins
            over the budget, is clamped to ``T * K``, and must be an integer
            of at least 1.
        on_invalid: What to do about a row of ``X`` or ``Y`` that holds a
            non-finite value. ``"raise"`` (default) refuses the sample,
            ``"drop"`` removes those rows and analyzes the rest, and
            ``"propagate"`` warns and computes anyway. See
            :mod:`jaxgsa._core.invalid`.
        verbose: If ``True`` (default), print a short summary to stdout.
            Pass ``False`` for a silent run.
        keep_replicates: Keep the per-resample indices on
            ``RankResult.ci.replicates``. The kept draws are the plain
            bootstrap draws. Recomputing an interval from them gives the
            plain interval, which can be narrower than ``S1_conf``. That
            field is the hull of the plain and the bias-corrected
            intervals. A draw is NaN when its subsample had a constant
            output, so use ``np.nanpercentile`` on them.
        engine: Experimental; this keyword can still change. ``"jax"`` runs the
            JAX kernels. ``"blood"`` and ``"rust"`` run compiled CPU kernels.
            The estimates agree to within rounding. The compiled engines share
            their random numbers and JAX has others, so the intervals of JAX
            differ from theirs by sampling error. The compiled engines have no
            slice chunks, so they refuse ``slice_chunk_size``. They work in
            float64 for float32 data too.

    Returns:
        A :class:`RankResult` with ``S1`` shaped ``(D,)``, ``(K, D)``, or
        ``(T, K, D)``, optional confidence intervals in ``S1_conf``, how those
        intervals were made in ``ci``, and the non-finite report in
        ``invalid``.

    Raises:
        ImportError: If ``engine`` is ``"blood"`` or ``"rust"`` and this
            installation does not have that engine, or it does not load.
        ValueError: If the problem has categorical parameters, X is not 2-D,
            its column count does not match the problem, X and Y have differing
            row counts, ``conf_level`` is not in ``(0, 1)``, ``on_invalid`` is
            not one of the policies, ``n_bootstrap < 0``, ``ci_method`` is not
            ``"quantile"`` or ``"gaussian"``, ``n_bootstrap > 0`` and no
            ``key`` was given, ``slice_chunk_size`` is given and is not an
            integer of at least 1, or the non-finite policy refuses the
            sample.

    Warns:
        JaxgsaWarning: If an output slice has zero variance. The index is then
            ``NaN``, because it is a ratio to the output variance.
        JaxgsaWarning: If some bootstrap draws are NaN (a subsample whose
            outputs in a slice are all equal) and the interval leaves them
            out, with the number of such draws. This warning runs under every
            ``on_invalid`` policy.
    """
    key = resolve_key(key, "rank", engine)
    if _is_irregular_y(Y):
        return analyze_irregular(
            analyze,
            channel_data=X,
            problem=problem,
            Y=Y,
            n_expected=int(X.shape[0]),
            design_based=False,
            verbose=verbose,
            kwargs=_fwd_kwargs(locals(), _IRREGULAR_KWARGS),
        )
    Y = cast(Array, Y)

    from jaxgsa.rank import _SPEC

    ctx = prepare(
        _SPEC,
        problem,
        Y,
        X=X,
        on_invalid=on_invalid,
        checks=(
            *bootstrap_checks(n_bootstrap, ci_method, conf_level, key),
            positive_int("slice_chunk_size", slice_chunk_size),
            one_of("engine", engine, ENGINE_NAMES),
            require(
                engine == "jax" or slice_chunk_size is None,
                f"engine={engine!r} does not support slice_chunk_size; it has no slice batches",
            ),
        ),
        min_kept=_MIN_KEPT,
        # rank warns below, with the variance its kernel divides by.
        warn_zero_variance=False,
        engine=engine,
    )
    # The same gate prepare() applies: no zero-variance scan under "skip".
    # Besides an exactly constant slice, the warning names a slice whose
    # two-pass variance is 0 though its values differ (float32, a standard
    # deviation near 1e-19). The kernel reports NaN for both.
    if ctx.policy != "skip":
        if ctx.columns is None:
            zero = ctx.constant_slices()
            if zero is None:
                zero_stats = _centred_zero_variance_stats_of(ctx.Y)
            else:
                zero_stats = zero, zero.sum()
        else:
            zero_mask = ctx.columns.zero_variance(centred=True)
            zero_stats = zero_mask, zero_mask.sum()
        _warn_zero_variance_slices(
            ctx.Y,
            output_names=problem.output_names,
            stacklevel=_user_stacklevel(),
            method=ctx.method,
            zero_stats=zero_stats,
        )

    assert ctx.X is not None  # a given-data method always passes X to prepare()
    X, invalid = ctx.X, ctx.invalid
    if X.shape[0] < _MIN_KEPT:
        raise ValueError(f"jaxgsa.rank: analyze needs at least {_MIN_KEPT} rows, got {X.shape[0]}")
    Y_3d = ctx.Y3
    n, T, K = Y_3d.shape
    width = _slice_width(n, T * K, Y_3d.dtype, slice_chunk_size)
    t0 = _verbose.tic()
    full = _full_order(X) if ctx.blood is None and n_bootstrap > 0 else None
    if ctx.blood is None:
        s1_3d = cpu.readable(_rank_core(X, Y_3d, width, full))
    else:
        s1_3d = on_sample(_blood.kernel(ctx), n)

    s1_conf: Array | None = None
    ci: CIInfo | None = None
    if n_bootstrap > 0:
        assert key is not None  # checked above, before the point estimate ran
        plain, corrected = _subsample_draws(key, s1_3d, X, Y_3d, n_bootstrap, width, ctx, full)
        confs, ci = ctx.interval(
            {"S1": ctx.squeeze(s1_3d)},
            {"S1": ctx.squeeze(plain)},
            level=conf_level,
            method=ci_method,
            n_bootstrap=n_bootstrap,
            keep_replicates=keep_replicates,
        )
        # The corrected draws are NaN exactly where the plain ones are, so one
        # count covers both intervals of the hull below.
        ctx.report_dropped_draws({"S1": plain}, n_bootstrap, cause=_DROPPED_DRAW_CAUSE)
        # The centre of the corrected interval is the bias-corrected estimate.
        # nanmean, as in _subsample_draws: a NaN draw from a constant
        # subsample must not make the "gaussian" interval NaN.
        corrected_confs, _ = ctx.interval(
            {"S1": ctx.squeeze(s1_3d - cpu.readable(ctx.mean_of_draws(plain - corrected)))},
            {"S1": ctx.squeeze(corrected)},
            level=conf_level,
            method=ci_method,
            n_bootstrap=n_bootstrap,
            keep_replicates=False,
        )
        # Report the hull of the plain and the bias-corrected interval. See
        # _subsample_draws for why neither alone is enough.
        s1_conf = _hull(confs["S1"], corrected_confs["S1"])

    result = RankResult(
        S1=ctx.to_device(ctx.squeeze(s1_3d)),
        S1_conf=s1_conf,
        problem=problem,
        invalid=invalid,
        ci=ci,
        engine=engine,
    )

    if verbose:
        elapsed = _verbose.stop(t0, result.S1)
        origin = "user-set" if slice_chunk_size is not None else "resolved from the memory budget"
        chunks = f"slice_chunk_size: {width} ({origin})"
        _verbose.analysis_summary(
            method="jaxgsa.rank.analyze",
            problem=problem,
            n_runs=int(ctx.Y.shape[0]),
            T=T,
            K=K,
            invalid=invalid,
            timings=[("estimator (includes compile on the first call)", elapsed)],
            notes=[f"engine: {engine}" if engine != "jax" else chunks],
            index_name="S1",
            values=result.S1,
            conf=result.S1_conf,
        )
    return result
