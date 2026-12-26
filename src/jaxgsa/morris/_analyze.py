"""Morris elementary-effects analysis using JAX.

The analysis rebuilds the expanded Morris design from the unique model
outputs. One gather-subtract-divide then extracts one elementary effect per
trajectory and parameter. A final reduction gives the screening measures
``mu``, ``mu_star``, and ``sigma``, with optional bootstrap confidence
intervals resampled over trajectories.

Array shape conventions used throughout:
    r  — number of trajectories (after cleaning)
    D  — number of input parameters
    T  — number of time steps (singleton-squeezed when absent)
    K  — number of output variables (singleton-squeezed when absent)
    R  — number of bootstrap resamples
"""

import warnings
from collections.abc import Callable
from functools import lru_cache, partial
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core import cpu
from jaxgsa._core import moments as _moments
from jaxgsa._core import verbose as _verbose
from jaxgsa._core.batching import get_memory_budget, resolve_batch_size
from jaxgsa._core.bootstrap import draw_row_matrix, resample_counts
from jaxgsa._core.column_chunks import map_column_chunks
from jaxgsa._core.engines import ENGINE_NAMES
from jaxgsa._core.entry import (
    bootstrap_checks,
    check_scalars,
    one_of,
    positive_int,
    prepare,
    require,
)
from jaxgsa._core.host import on_sample, over_resamples, resolve_key
from jaxgsa._core.invalid import OnInvalid, _unit_of_row_for_policy
from jaxgsa._core.irregular import (
    IrregularResult,
    IrregularY,
    _fwd_kwargs,
    _is_irregular_y,
    analyze_irregular,
)
from jaxgsa._core.result import CIInfo
from jaxgsa._core.sampling import require_design
from jaxgsa._core.threads import run_tasks, worker_count
from jaxgsa._core.validation import (
    YLayout,
    _prepare_Y,
    _standardize_outputs,
    _validate_output,
)
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.morris import _blood
from jaxgsa.morris._result import MorrisResult
from jaxgsa.morris._sampling import MorrisSamples

# Keyword-only parameters the irregular engine forwards unchanged to the
# per-channel recursive analyze() calls. verbose is excluded:
# the engine owns it.
_IRREGULAR_KWARGS = (
    "standardize_outputs",
    "n_bootstrap",
    "conf_level",
    "ci_method",
    "key",
    "resample_chunk_size",
    "slice_chunk_size",
    "on_invalid",
    "keep_replicates",
    "engine",
)

# Why a Morris draw is NaN, for the shared dropped-draw warning. A constant
# output gives effects of 0, not NaN, so a non-finite output is the cause.
_DROPPED_DRAW_CAUSE = (
    "A draw is NaN where its resample drew a trajectory with a non-finite "
    'output, which on_invalid="propagate" or "skip" lets through.'
)

# Fewest trajectories that still give statistically meaningful screening
# measures. The analysis reports this floor only when the design lost blocks
# that the user did not give up, meaning blocks with an unmeasurable step. The
# shared non-finite policy carries its own copy of the floor for the blocks it
# drops. A small design the user asked for is deliberate, so it stays silent.
_MIN_TRAJECTORIES = 10


def _stats_from_ee(ee: Array) -> tuple[Array, Array, Array]:
    """Reduce elementary effects to mu, mu_star, and sigma over trajectories.

    Args:
        ee: Elementary effects, shape ``(r, D, T, K)``.

    Returns:
        ``(mu, mu_star, sigma)``, each shape ``(T, K, D)``. They hold the mean,
        the mean absolute value, and the sample standard deviation (ddof=1) of
        the r effects of each parameter.
    """
    # Sums and squares of very large effects overflow where the measures do not.
    scale = _moments.overflow_scale(ee)
    ee = ee * scale
    mu = jnp.mean(ee, axis=0)
    mu_star = jnp.mean(jnp.abs(ee), axis=0)
    # Double where: sqrt'(0) is infinite, so the zero cotangent of a constant
    # output would become NaN in reverse mode.
    var = jnp.var(ee, axis=0, ddof=1)
    zero = var == 0
    sigma = jnp.where(zero, 0.0, jnp.sqrt(jnp.where(zero, 1.0, var)))
    # Move the parameter axis last, (D, T, K) -> (T, K, D), to match the
    # package's index-array convention.
    mu, mu_star, sigma = (
        jnp.moveaxis(_moments.undo_scale(value, scale), 0, -1) for value in (mu, mu_star, sigma)
    )
    return mu, mu_star, sigma


# @jax.jit is applied directly, not through lru_cache, because these functions
# have a fixed signature. There is no configuration parameter to dispatch on.


@jax.jit
def _elementary_effects(Y: Array, idx_after: Array, idx_before: Array, delta: Array) -> Array:
    """Gather elementary effects from expanded outputs in one fused op.

    Args:
        Y: Expanded model outputs, shape ``(r * (D + 1), T, K)``.
        idx_after: Expanded-row indices of the perturbed points, shape
            ``(r, D)``.
        idx_before: Expanded-row indices of the reference points, shape
            ``(r, D)``.
        delta: Signed unit-cube steps, shape ``(r, D)``.

    Returns:
        Elementary effects, shape ``(r, D, T, K)``.
    """
    # Fancy indexing with (r, D) index arrays gathers (r, D, T, K) blocks, and
    # the signed delta broadcasts over the trailing output dimensions. The
    # design stores delta in float64; casting it to Y's dtype keeps float32
    # outputs in float32 when x64 is enabled.
    return (Y[idx_after] - Y[idx_before]) / delta.astype(Y.dtype)[:, :, None, None]


def _measures(
    Y: Array,
    idx_after: Array,
    idx_before: Array,
    delta: Array,
    standardize_outputs: bool,
) -> tuple[Array, Array, Array, Array]:
    """Standardize, gather elementary effects, and reduce to the screening measures.

    Shared by :func:`indices` and :func:`analyze`: both run this exact
    standardize-gather-reduce body over the expanded outputs, so the two can
    never drift apart.

    Args:
        Y: Expanded model outputs, shape ``(r * (D + 1), T, K)``.
        idx_after: Expanded-row indices of the perturbed points, shape
            ``(r, D)``.
        idx_before: Expanded-row indices of the reference points, shape
            ``(r, D)``.
        delta: Signed unit-cube steps, shape ``(r, D)``.
        standardize_outputs: Standardize ``Y`` over the expanded sample axis
            before gathering, as in :func:`analyze`.

    Returns:
        ``(ee, mu, mu_star, sigma)``: the elementary effects, shape
        ``(r, D, T, K)``, and the three measures, each shape ``(T, K, D)``.
    """
    if not jnp.issubdtype(Y.dtype, jnp.floating):
        # The step would be rounded to an integer, which is 0.
        Y = Y.astype(float)
    if standardize_outputs:
        Y, _, _, _ = _standardize_outputs(Y)
    ee = _elementary_effects(Y, idx_after, idx_before, delta)  # (r, D, T, K)
    mu, mu_star, sigma = _stats_from_ee(ee)  # each (T, K, D)
    return ee, mu, mu_star, sigma


@jax.jit
def _squares_fit(ee: Array) -> Array:
    """Whether no sum of squares in :func:`_count_stats` can overflow.

    A deviation from the centre is at most twice the largest effect, and a resample can
    draw one trajectory up to ``r`` times.
    """
    return jnp.isfinite(ee.shape[0] * (2 * jnp.abs(ee).max()) ** 2)


@partial(jax.jit, static_argnames=("standardize_outputs",))
def _measures_and_fit(
    Y: Array, idx_after: Any, idx_before: Any, delta: Any, standardize_outputs: bool
) -> tuple[Array, Array, Array, Array, Array]:
    """Return the arrays of :func:`_measures` and :func:`_squares_fit`, from one program."""
    ee, mu, mu_star, sigma = _measures(Y, idx_after, idx_before, delta, standardize_outputs)
    return ee, mu, mu_star, sigma, _squares_fit(ee)


@jax.jit
def _stats_and_fit(ee: Array) -> tuple[Array, Array, Array, Array]:
    """Return the arrays of :func:`_stats_from_ee` and :func:`_squares_fit`."""
    return *_stats_from_ee(ee), _squares_fit(ee)


# Bytes of outputs from which :func:`_measures_for_bootstrap` runs two programs.
_TWO_PROGRAMS_BYTES = 2**25


def _measures_for_bootstrap(
    Y: Array, idx_after: Any, idx_before: Any, delta: Any, standardize_outputs: bool
) -> tuple[Array, Array, Array, Array, Array]:
    """Return the arrays of :func:`_measures` and :func:`_squares_fit`.

    One program compiles faster than two. But it holds four arrays of the size of the
    effects, and two programs hold two. Many outputs therefore use two programs.
    """
    small = Y.nbytes < _TWO_PROGRAMS_BYTES
    if small or standardize_outputs or not jnp.issubdtype(Y.dtype, jnp.floating):
        return _measures_and_fit(Y, idx_after, idx_before, delta, standardize_outputs)
    ee = _elementary_effects(Y, idx_after, idx_before, delta)
    return ee, *_stats_and_fit(ee)


@lru_cache(maxsize=None)
def _get_morris_fused_measures(D: int, standardize_outputs: bool):
    """Build the one-executable take + standardize + measures caller.

    The expansion gather is fused into the estimator when the non-finite
    check was skipped (``on_invalid='skip'``, see
    :func:`jaxgsa._core.entry.prepare`): the expanded array is then read by
    nothing but the estimator, so materialising it as an eager pass wastes a
    write and a read of the whole array. Measured ~1.3x faster than the
    eager pipeline on a half-million-row isotropic design. The fused graph
    takes the unique-row outputs, the design's expansion map and the
    elementary-effect bookkeeping as plain arrays, so the gather stays
    traceable.

    Only the scalar layout (``T * K == 1``) uses this, matching the Sobol
    front half: wide layouts run slower fused (measured there), so they
    expand eagerly instead.

    Args:
        D: Number of input parameters (``n_params + 1`` rows per
            trajectory).
        standardize_outputs: Whether to standardize the expanded outputs
            before gathering, as :func:`analyze` defines it.

    Returns:
        A jitted function of ``(Y_raw, index_map, idx_after, idx_before,
        delta)`` returning the same ``(ee, mu, mu_star, sigma)`` tuple as
        :func:`_measures`, with the inserted ``(T, K)`` axes in place.
    """

    def fn(
        Y_raw: Array,
        index_map: Array,
        idx_after: Array,
        idx_before: Array,
        delta: Array,
    ) -> tuple[Array, Array, Array, Array]:
        Y3 = jnp.take(Y_raw, index_map, axis=0).reshape(-1, 1, 1)
        return _measures(Y3, idx_after, idx_before, delta, standardize_outputs)

    return jax.jit(fn)


@jax.jit
def _resample_stats(idx_chunk: Array, ee: Array) -> tuple[Array, Array, Array]:
    """Compute vectorised Morris statistics for one chunk of resamples.

    Args:
        idx_chunk: Trajectory index sets for this chunk, shape ``(C, r)``. Each
            row holds r indices in [0, r).
        ee: Elementary effects, shape ``(r, D, T, K)``.

    Returns:
        ``(mu, mu_star, sigma)``, each shape ``(C, T, K, D)``, one entry per
        resample.
    """

    # ee[idx] gathers r trajectories with replacement. lax.map runs the
    # resamples one after another, so one gathered copy of ee and one
    # scaled copy (reused in place for |ee| and the centred values) are live at a time. A vmap
    # would hold C of them at once, measured at 2x the estimate below.
    def single(idx: Array) -> tuple[Array, Array, Array]:
        return _stats_from_ee(ee[idx])

    return jax.lax.map(single, idx_chunk)


def _resample_temp_bytes(ee_shape: tuple[int, ...], itemsize: int, chunk: int) -> int:
    """Estimate the XLA temporary bytes of :func:`_resample_stats`.

    Args:
        ee_shape: Shape ``(r, D, T, K)`` of the elementary effects.
        itemsize: Bytes per element of ``ee``.
        chunk: Resamples per call.

    Returns:
        One gathered and one scaled copy of ``ee`` (the resamples run
        sequentially) plus the three ``(chunk, T, K, D)`` result arrays.
    """
    n_ee = int(np.prod(ee_shape))
    n_out = int(np.prod(ee_shape[1:]))  # D * T * K, one resample's statistic
    return (2 * n_ee + 3 * chunk * n_out) * itemsize


# Live (n_expanded,)-sized arrays per output slice while one slice chunk is
# turned into screening measures: the standardized column, the two gathered
# rows, the effects, their scaled copy, and the |ee| or centred copy the
# reduction reads. The bootstrap adds at most two copies of three features of the effects.
_MORRIS_LIVE_ARRAYS = 6
_MORRIS_BOOT_ARRAYS = 6


def _slice_width(
    n_expanded: int,
    n_slices: int,
    dtype: jnp.dtype,
    slice_chunk_size: int | None,
    *,
    bootstrap: bool = False,
) -> int:
    """Resolve the number of output slices turned into measures per chunk.

    Args:
        n_expanded: Rows of the expanded design, ``r * (D + 1)``.
        n_slices: Flattened output slices, ``T * K``.
        dtype: Dtype of the expanded outputs.
        slice_chunk_size: The caller's value, or ``None`` to derive one from
            the active memory budget.
        bootstrap: Whether the bootstrap runs on each chunk, which keeps more
            arrays live per slice.

    Returns:
        Slices per chunk, in ``[1, n_slices]``.
    """
    live = _MORRIS_LIVE_ARRAYS + (_MORRIS_BOOT_ARRAYS if bootstrap else 0)
    per_slice = live * n_expanded * jnp.dtype(dtype).itemsize
    return resolve_batch_size(per_slice, n_slices, slice_chunk_size)


@partial(jax.jit, static_argnames=("width",))
def _slice_chunk(Y3: Array, start: Array | int, width: int) -> Array:
    """Gather ``width`` flattened output slices of ``Y3`` from ``start`` on.

    ``lax.dynamic_slice`` clamps ``start`` to ``T * K - width``, so the last
    chunk has the same shape as the others and the gather compiles once. Its
    real slices are then the trailing ones, which :func:`_chunked_measures`
    selects.

    Args:
        Y3: Expanded outputs, shape ``(n_expanded, T, K)``.
        start: First flattened slice of the chunk.
        width: Slices per chunk (static).

    Returns:
        The chunk as ``(n_expanded, width, 1)``: each slice becomes one time
        step of a one-output layout.
    """
    flat = Y3.reshape(Y3.shape[0], -1)
    return jax.lax.dynamic_slice_in_dim(flat, start, width, axis=1)[:, :, None]


def _chunked_measures(
    Y3: Array,
    idx_after: Any,
    idx_before: Any,
    delta: Any,
    standardize_outputs: bool,
    width: int,
    on_chunk: Callable[[Array, Array], None] | None = None,
) -> tuple[Array, Array, Array]:
    """Compute the screening measures ``width`` output slices at a time.

    Standardization, the elementary effects and their reduction all act on
    each output slice alone, so a chunk of slices gives the same numbers as
    the whole array. :func:`analyze` runs this eagerly, one set of device
    calls per chunk, so only one chunk of the ``(r, D, T, K)`` effects exists
    at a time. :func:`indices` may be traced and uses
    :func:`_mapped_measures` instead.

    Args:
        Y3: Expanded outputs, shape ``(n_expanded, T, K)``.
        idx_after: Expanded-row indices of the perturbed points, ``(r, D)``.
        idx_before: Expanded-row indices of the reference points, ``(r, D)``.
        delta: Signed unit-cube steps, ``(r, D)``.
        standardize_outputs: As in :func:`analyze`.
        width: Slices per chunk.
        on_chunk: Called with the effects of each chunk's real slices,
            shape ``(r, D, actual, 1)``, in slice order, and with the flag of
            :func:`_measures_for_bootstrap`. The bootstrap uses it to resample
            one chunk at a time.

    Returns:
        ``(mu, mu_star, sigma)``, each shape ``(T, K, D)``.
    """
    _, T, K = Y3.shape
    total = T * K
    parts: list[tuple[Any, ...]] = []
    for start in range(0, total, width):
        actual = min(width, total - start)
        # Where the clamped gather put this chunk's first real slice.
        offset = start - min(start, total - width)
        real = slice(offset, offset + actual)
        Yc = _slice_chunk(Y3, start, width)
        ee, *measures, squares_fit = _measures_for_bootstrap(
            Yc, idx_after, idx_before, delta, standardize_outputs
        )
        if on_chunk is not None:
            on_chunk(ee if actual == width else ee[:, :, real], squares_fit)
        parts.append(tuple(cpu.readable(a)[real] for a in measures))  # each (actual, 1, D)
    mu, mu_star, sigma = (
        cpu.concatenate(list(p)).reshape(T, K, -1) for p in zip(*parts, strict=True)
    )
    return mu, mu_star, sigma


@partial(jax.jit, static_argnames=("standardize_outputs", "width"))
def _mapped_measures(
    Y3: Array,
    idx_after: Array,
    idx_before: Array,
    delta: Array,
    *,
    standardize_outputs: bool,
    width: int,
) -> tuple[Array, Array, Array]:
    """Compute the screening measures ``width`` slices at a time, in one program.

    The traceable twin of :func:`_chunked_measures`, for :func:`indices`.
    Under an outer ``jit`` a Python loop over chunks is traced into one
    program that keeps every chunk live, so the chunks run in a
    ``lax.map`` instead (:func:`jaxgsa._core.column_chunks.map_column_chunks`).

    Args:
        Y3: Expanded outputs, shape ``(n_expanded, T, K)``.
        idx_after: Expanded-row indices of the perturbed points, ``(r, D)``.
        idx_before: Expanded-row indices of the reference points, ``(r, D)``.
        delta: Signed unit-cube steps, ``(r, D)``.
        standardize_outputs: As in :func:`analyze` (static).
        width: Slices per chunk (static).

    Returns:
        ``(mu, mu_star, sigma)``, each shape ``(T, K, D)``.
    """
    n_expanded, T, K = Y3.shape

    def one_chunk(cols: Array) -> tuple[Array, Array, Array]:
        _, mu, mu_star, sigma = _measures(
            cols[:, :, None], idx_after, idx_before, delta, standardize_outputs
        )
        return mu[:, 0], mu_star[:, 0], sigma[:, 0]  # each (width, D)

    out = map_column_chunks(one_chunk, Y3.reshape(n_expanded, T * K), width, axis=0)
    mu, mu_star, sigma = (leaf.reshape(T, K, -1) for leaf in out)
    return mu, mu_star, sigma


# Fewest trajectories for which the bootstrap uses resample counts. Below it,
# gathering the effects is as fast, and a resample is more likely to hold one
# trajectory only, where the gathered effects give a sigma of exactly 0.
_MIN_COUNT_TRAJECTORIES = 32

# Fewest resamples per call for which the same holds. A caller can ask for fewer.
_MIN_COUNT_RESAMPLES = 3

# A resample variance below this fraction of the mean square it comes from has
# lost digits to the subtraction, and :func:`_repair_cancelled` computes it again. Effects
# with ordinary tails give no such values, and cubed Cauchy effects 2% of them.
_CANCELLED_FRACTION = 0.25

# Bytes of effects in one call of :func:`_count_stats` on the CPU. Larger calls are no
# faster, and the call holds six more arrays of this size.
_COUNT_BLOCK_BYTES = 2**24

# Counts that :func:`_repair_cancelled` reads at a time, and pairs of a parameter and an
# output in one of its tasks.
_REPAIR_CELLS = 2**17
_REPAIR_COLUMNS = 32


@jax.jit
def _count_stats(counts: Array, ee: Array) -> tuple[Array, Array, Array, Array]:
    """Compute the Morris statistics of one chunk of resamples from their counts.

    A resample's mean of any quantity is its counts times that quantity,
    divided by r. So one matrix product gives the means of the effects, their
    absolute values and their squares, for every resample at once. The effects
    are centred on the mean of the ordinary effects first, so the variance loses
    few digits when a resample has about that mean. A resample of effects that
    lie far from it does lose digits. The last return value marks these cells.

    Args:
        counts: How often each resample draws each trajectory, ``(C, r)``, in
            the dtype of ``ee``.
        ee: Finite elementary effects, shape ``(r, D, T, K)``. A non-finite
            one would reach the resamples that do not draw it, as 0 * NaN.

    Returns:
        ``(mu, mu_star, sigma, cancelled)``. The first three are as from
        :func:`_resample_stats`, to within rounding, except where the boolean
        ``cancelled``, shape ``(C, D, T, K)``, is True. There ``mu`` and
        ``sigma`` have lost digits, and the caller must use
        :func:`_repair_cancelled`.
    """
    r = ee.shape[0]
    # The centre is the mean of the effects near the mean. A few very large effects move
    # the mean of all, and then every resample without them would lose digits.
    mean = ee.mean(axis=0)
    off = jnp.abs(ee - mean)
    near = off <= 2 * off.mean(axis=0)
    centre = jnp.where(near, ee, 0.0).sum(axis=0) / jnp.maximum(near.sum(axis=0), 1)
    # The mean of equal effects can be one rounding step off. Their own value
    # gives deviations of exactly 0.
    centre = jnp.where((ee == ee[0]).all(axis=0), ee[0], centre)
    dev = ee - centre
    features = jnp.stack([dev, jnp.abs(ee), dev**2], axis=1).reshape(r, -1)
    means = (counts @ features / r).reshape(-1, 3, *ee.shape[1:])
    mean, mu_star, square = means[:, 0], means[:, 1], means[:, 2]
    var = square - mean**2
    cancelled = var < _CANCELLED_FRACTION * square
    sigma = jnp.sqrt(jnp.maximum(var, 0.0) * r / (r - 1))
    # (C, D, T, K) -> (C, T, K, D)
    return (
        jnp.moveaxis(mean + centre, 1, -1),
        jnp.moveaxis(mu_star, 1, -1),
        jnp.moveaxis(sigma, 1, -1),
        cancelled,
    )


def _repair_cancelled(
    mu: np.ndarray, sigma: np.ndarray, cancelled: np.ndarray, counts: np.ndarray, ee: Any
) -> None:
    """Compute the marked values of :func:`_count_stats` again, in place.

    Each marked resample is centred on an effect that it draws. The large effect that it
    misses then only enters as 0 times a finite number, so it costs no digits. A resample
    of equal effects gets a sigma of exactly 0.

    Args:
        mu: Means of the resamples, shape ``(C, T, K, D)``.
        sigma: Standard deviations, same shape.
        cancelled: The values to compute again, shape ``(C, D, T, K)``.
        counts: As in :func:`_count_stats`.
        ee: As in :func:`_count_stats`.
    """
    n_resamples, r = counts.shape
    D = ee.shape[1]
    n_slices = int(np.prod(ee.shape[2:]))
    marked = cancelled.reshape(n_resamples, -1)
    columns = np.flatnonzero(marked.any(axis=0))
    flat = cpu.readable(ee).reshape(r, -1)
    out_mu, out_sigma = (a.reshape(n_resamples, n_slices, D) for a in (mu, sigma))
    step = max(1, _REPAIR_CELLS // r)

    def task(start: int) -> None:
        some = columns[start : start + _REPAIR_COLUMNS]
        for column, x in zip(some, np.asarray(flat[:, some], dtype=np.float64).T, strict=True):
            d, output = divmod(int(column), n_slices)
            rows = np.flatnonzero(marked[:, column])
            for block in (rows[i : i + step] for i in range(0, len(rows), step)):
                drawn = counts[block].astype(np.float64)
                centre = x[(drawn > 0).argmax(axis=1)]
                dev = x - centre[:, None]
                shift = np.einsum("ij,ij->i", drawn, dev) / r
                dev -= shift[:, None]
                total = np.einsum("ij,ij,ij->i", drawn, dev, dev)
                out_mu[block, output, d] = centre + shift
                out_sigma[block, output, d] = np.sqrt(total / (r - 1))

    starts = range(0, len(columns), _REPAIR_COLUMNS)
    size = 8 * (_REPAIR_COLUMNS * r + 3 * step * r)
    small = int(marked.sum()) * r < _REPAIR_CELLS
    run_tasks(task, starts, 1 if small else worker_count(size, len(starts)))


def _count_temp_bytes(ee_shape: tuple[int, ...], itemsize: int, chunk: int) -> int:
    """Estimate the XLA temporary bytes and the input counts of :func:`_count_stats`.

    Args:
        ee_shape: Shape ``(r, D, T, K)`` of the elementary effects.
        itemsize: Bytes per element of ``ee``.
        chunk: Resamples per call.

    Returns:
        Two copies of the three features (stacked, and packed for the
        product), three copies of the ``(chunk, 3, D, T, K)`` means and the
        ``(chunk, r)`` counts.
    """
    n_out = int(np.prod(ee_shape[1:]))
    return (6 * int(np.prod(ee_shape)) + chunk * (9 * n_out + ee_shape[0])) * itemsize


def _resample_width(
    ee_shape: tuple[int, ...],
    itemsize: int,
    n_bootstrap: int,
    resample_chunk_size: int | None,
    temp_bytes: Callable[[tuple[int, ...], int, int], int] = _resample_temp_bytes,
) -> int:
    """Resolve the bootstrap resamples processed per call.

    One chunk holds copies of the ``(r, D, T, K)`` effects tensor plus the
    results of each resample. The copies are a fixed cost, so the budget left
    after them sets how many resamples fit in a chunk.

    Args:
        ee_shape: Shape ``(r, D, T, K)`` of the effects one call sees.
        itemsize: Bytes per element of the effects.
        n_bootstrap: Bootstrap replicates in total.
        resample_chunk_size: The caller's resamples per call, or ``None`` to
            derive one from the memory budget.
        temp_bytes: Memory estimate of the kernel that runs.

    Returns:
        The resamples per call, between 1 and ``n_bootstrap``.
    """
    fixed = temp_bytes(ee_shape, itemsize, 0)
    per_resample = temp_bytes(ee_shape, itemsize, 1) - fixed
    if resample_chunk_size is None:
        return max(1, min(n_bootstrap, (get_memory_budget() - fixed) // per_resample))
    return resolve_batch_size(per_resample, n_bootstrap, resample_chunk_size)


def _bootstrap_draws(
    ee: Array, resample_idx: Any, resample_chunk_size: int | None, squares_fit: Any = None
) -> tuple[Any, Any, Any]:
    """Bootstrap the screening measures over trajectories.

    Args:
        ee: Elementary effects, shape ``(r, D, T, K)``.
        resample_idx: Trajectory index sets, shape ``(R, r)``.
        resample_chunk_size: The caller's resamples per call, or ``None`` to
            derive one from the memory budget.
        squares_fit: :func:`_squares_fit` of ``ee``, if the caller has it.

    Returns:
        ``(mu, mu_star, sigma)`` draws, each shape ``(R, T, K, D)``. They are
        NumPy arrays if the analysis runs on the CPU.
    """
    n_bootstrap = resample_idx.shape[0]
    use_counts = (
        ee.shape[0] >= _MIN_COUNT_TRAJECTORIES
        and (resample_chunk_size is None or resample_chunk_size >= _MIN_COUNT_RESAMPLES)
        and bool(_squares_fit(ee) if squares_fit is None else squares_fit)
    )
    host = cpu.view(ee)
    n_slices = int(np.prod(ee.shape[2:]))
    if use_counts and host is not None and host.nbytes > _COUNT_BLOCK_BYTES and n_slices > 1:
        # A few outputs at a time. All blocks have one width, so that the kernel compiles
        # once, and the last one overlaps the one before it.
        n_blocks = min(n_slices, -(-host.nbytes // _COUNT_BLOCK_BYTES))
        width = -(-n_slices // n_blocks)
        flat = host.reshape(*host.shape[:2], n_slices, 1)
        draws = tuple(
            np.empty((n_bootstrap, n_slices, ee.shape[1]), dtype=host.dtype) for _ in range(3)
        )
        for start in range(0, n_slices, width):
            part = slice(min(start, n_slices - width), min(start + width, n_slices))
            block = cpu.put(flat[:, :, part], like=ee)
            found = _block_draws(block, resample_idx, resample_chunk_size, True)
            for out, values in zip(draws, found, strict=True):
                out[:, part] = values[:, :, 0]
        return cast(Any, tuple(a.reshape(n_bootstrap, *ee.shape[2:], ee.shape[1]) for a in draws))
    return _block_draws(ee, resample_idx, resample_chunk_size, use_counts)


def _block_draws(
    ee: Any, resample_idx: Any, resample_chunk_size: int | None, use_counts: bool
) -> tuple[Any, Any, Any]:
    """Return :func:`_bootstrap_draws` of effects that one call of the kernel takes.

    Args:
        ee: As in :func:`_bootstrap_draws`.
        resample_idx: As in :func:`_bootstrap_draws`.
        resample_chunk_size: As in :func:`_bootstrap_draws`.
        use_counts: Whether to use :func:`_count_stats` and not :func:`_resample_stats`.
    """
    n_bootstrap = resample_idx.shape[0]
    cs = _resample_width(
        ee.shape,
        ee.dtype.itemsize,
        n_bootstrap,
        resample_chunk_size,
        _count_temp_bytes if use_counts else _resample_temp_bytes,
    )
    resample_idx = cpu.readable(resample_idx)
    parts: list[tuple[Any, ...]] = []
    for start in range(0, n_bootstrap, cs):
        n_real = min(cs, n_bootstrap - start)
        idx_chunk = resample_idx[start : start + cs]
        if n_real < cs:
            # Fill the last chunk with copies of its last row, so that the kernel
            # compiles for one shape only. The copies are sliced off.
            idx_chunk = resample_idx[np.minimum(np.arange(start, start + cs), n_bootstrap - 1)]
        if use_counts:
            counts = resample_counts(np.asarray(idx_chunk), ee.shape[0]).astype(ee.dtype)
            *found, cancelled = _count_stats(counts, ee)
            cancelled = np.asarray(cancelled)
            if cancelled.any():
                mu, sigma = np.array(found[0]), np.array(found[2])
                _repair_cancelled(mu, sigma, cancelled, counts, ee)
                found = [cpu.put(mu, like=ee), found[1], cpu.put(sigma, like=ee)]
        else:
            found = _resample_stats(idx_chunk, ee)
        parts.append(tuple(cpu.readable(a)[:n_real] for a in found))
    mu, mu_star, sigma = (cpu.concatenate(list(p)) for p in zip(*parts, strict=True))
    return mu, mu_star, sigma


class MorrisIndices(NamedTuple):
    """The arrays :func:`indices` returns, named like the :class:`MorrisResult` fields.

    Attributes:
        mu: Mean elementary effect, signed.
        mu_star: Mean absolute elementary effect.
        sigma: Standard deviation of the elementary effects (ddof=1).
    """

    mu: Array
    mu_star: Array
    sigma: Array


def indices(
    samples: MorrisSamples,
    Y: Array,
    *,
    standardize_outputs: bool = False,
    slice_chunk_size: int | None = None,
) -> MorrisIndices:
    """Compute the Morris screening measures as plain arrays, with no diagnostics.

    This is the transformable core of :func:`analyze`. It runs the same
    gather-subtract-divide on the same data and returns the same numbers, but
    it does nothing else: no non-finite check, no trajectory dropping, no
    zero-variance warning, no thinned-design warning, no bootstrap, no
    :class:`jaxgsa.morris.MorrisResult`, and no read of any array value on
    the host. So it composes with ``jax.jit``, ``jax.vmap``, ``jax.grad`` and
    ``jax.jacrev``, which :func:`analyze` cannot, because a policy decision
    needs a concrete value and a tracer has none.

    The name is ``indices`` for the same reason it is ``indices`` everywhere
    else in jaxgsa: it names the role, the traceable and policy-free core of
    the method. Morris returns screening measures rather than variance
    shares, and the name does not try to say otherwise.

    Point estimates only. Morris's confidence intervals come from a bootstrap
    over trajectories, and which interval to report is a policy choice, so
    ``n_bootstrap``, ``conf_level``, ``ci_method`` and ``key`` stay on
    :func:`analyze`.

    Tier T4 (behavioural contract): the returned arrays must equal ``mu``,
    ``mu_star`` and ``sigma`` of ``analyze``'s result on clean outputs, and
    the function must survive ``jit``, ``vmap`` and ``jit(jacrev(...))``.
    Checked in ``tests/test_morris.py``.

    Use :func:`analyze` for ordinary analysis. Nothing here checks the
    outputs, so a single NaN silently turns whole trajectories of effects
    into NaN.

    Args:
        samples: The design from :func:`jaxgsa.morris.sample`, used
            only for its expansion map and its elementary-effect bookkeeping.
        Y: Model outputs evaluated at each unique row of
            ``samples.samples``, in the same row order. Shapes are
            those :func:`analyze` accepts: ``(n_runs,)``, ``(n_runs, K)`` or
            ``(n_runs, T, K)``.
        standardize_outputs: As in :func:`analyze`. It is kept on the core
            rather than left to the caller for two reasons. It is a pure
            affine rescale over the sample axis, selected by a Python
            ``bool``, so the branch is resolved at trace time and the traced
            graph is the same either way. And the caller cannot reproduce it
            from outside: the standardization reduces over the *expanded*
            sample axis, which this function builds and the caller never
            holds, so a pre-pass on the unique rows would use different means
            and a different scale whenever the design deduplicated a row.
        slice_chunk_size: As in :func:`analyze`. The value changes only the
            peak memory, never a measure.

    Returns:
        A :class:`MorrisIndices` ``(mu, mu_star, sigma)``, shaped ``(D,)``, ``(K, D)`` or
        ``(T, K, D)`` to match the rank of ``Y``, exactly as ``analyze``
        reports them.

    Raises:
        ValueError: If ``Y`` is not 1-D, 2-D, or 3-D, its first axis does
            not match ``samples.n_runs``, or ``slice_chunk_size`` is given and
            is not an integer of at least 1.
    """
    require_design(samples, MorrisSamples, "jaxgsa.morris.indices", "jaxgsa.morris.sample")
    check_scalars(
        (positive_int("slice_chunk_size", slice_chunk_size),), method="jaxgsa.morris.indices"
    )
    Y = _validate_output(Y, None, None)
    Y3, layout = _prepare_Y(samples.expand_outputs(Y))
    # Design facts, not facts about Y: moving them to the device under trace
    # is a constant fold, never a host read of an array.
    idx_after = jnp.asarray(samples.ee_idx_after)
    idx_before = jnp.asarray(samples.ee_idx_before)
    delta = jnp.asarray(samples.ee_delta)
    n_expanded, T, K = Y3.shape
    width = _slice_width(n_expanded, T * K, Y3.dtype, slice_chunk_size)
    if width >= T * K:
        _, mu, mu_star, sigma = _measures(Y3, idx_after, idx_before, delta, standardize_outputs)
    else:
        mu, mu_star, sigma = _mapped_measures(
            Y3, idx_after, idx_before, delta, standardize_outputs=standardize_outputs, width=width
        )
    return MorrisIndices(layout.squeeze(mu), layout.squeeze(mu_star), layout.squeeze(sigma))


def _reindex_after_drop(
    samples: MorrisSamples, keep: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rebuild the elementary-effect bookkeeping against the compacted layout.

    Removing whole trajectories shifts every later block down, so the global
    row indices stored on the design no longer point at the rows they named.
    The offset of a row *inside* its block does not change, so the fix is to
    strip the old block offset and add the new one.

    Args:
        samples: Sampling metadata with the original bookkeeping.
        keep: Boolean mask of shape ``(r,)``, True for surviving trajectories.

    Returns:
        ``(idx_after, idx_before, delta)``, re-indexed and restricted to the
        surviving trajectories. All three are unchanged when nothing is
        dropped.
    """
    idx_after = np.asarray(samples.ee_idx_after)
    idx_before = np.asarray(samples.ee_idx_before)
    delta = np.asarray(samples.ee_delta)
    if keep.all():
        return idx_after, idx_before, delta
    rows_per_traj = samples.n_params + 1
    kept = np.flatnonzero(keep)
    old_offsets = (idx_after // rows_per_traj) * rows_per_traj
    local_after = idx_after - old_offsets
    local_before = idx_before - old_offsets
    new_offsets = np.arange(len(kept))[:, None] * rows_per_traj
    return local_after[kept] + new_offsets, local_before[kept] + new_offsets, delta[kept]


def analyze(
    samples: MorrisSamples,
    Y: Array | IrregularY,
    *,
    standardize_outputs: bool = False,
    n_bootstrap: int = 0,
    conf_level: float = 0.95,
    ci_method: Literal["quantile", "gaussian"] = "quantile",
    key: Array | int | None = None,
    resample_chunk_size: int | None = None,
    slice_chunk_size: int | None = None,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    keep_replicates: bool = False,
    engine: Literal["jax", "blood", "rust"] = "jax",
) -> MorrisResult | IrregularResult:
    """Compute Morris elementary-effects screening measures using JAX.

    Pass the model outputs ``Y`` evaluated at the unique rows that
    :func:`jaxgsa.morris.sample` returned. The function rebuilds the expanded
    design internally and checks it for non-finite values under the
    ``on_invalid`` policy. It then reduces one elementary effect per trajectory
    and parameter to three measures. Rank parameters by ``mu_star``, the mean absolute
    effect and the headline importance measure. A ``sigma`` (the spread of the
    effects) that is large next to ``mu_star`` shows nonlinearity or
    interactions. ``mu`` keeps the effect sign, so it can cancel for a
    non-monotonic response.

    The function computes elementary effects in unit-cube coordinates, so
    ``mu_star`` compares directly across parameters whatever their physical
    ranges. Use :meth:`MorrisResult.to_physical_units` for derivative-scale
    values. That method works for uniform marginals only. It raises for a
    problem with Gaussian marginals, because their inverse-CDF transform is
    nonlinear.

    :func:`jaxgsa.morris.indices` is the transformable core: the same three
    measures as bare arrays, with none of the checks and no bootstrap, so it
    composes with ``jit``, ``vmap`` and ``jacrev``.

    Args:
        samples: Result from :func:`jaxgsa.morris.sample` with the
            unique sample matrix plus elementary-effect bookkeeping.
        Y: Model outputs evaluated at each unique row of
            ``samples.samples``. Accepted shapes:
                (n_runs,)       — scalar output, single time step
                (n_runs, K)     — K outputs, single time step
                (n_runs, T, K)  — K outputs over T time steps
            ``n_runs`` is the unique row count. Any other number of dimensions
            raises ``ValueError``.
        standardize_outputs: When ``True``, standardize each output slice to
            mean 0 and unit standard deviation over the expanded sample axis
            before the elementary effects are computed. Morris returns
            dimensional quantities: under ``Y -> a*Y + b`` every one of
            ``mu``, ``mu_star`` and ``sigma`` scales by ``a``. So this keyword
            changes what the numbers mean — they come back in units of the
            output standard deviation, which is what makes slices of
            different magnitude comparable with each other. It does not
            change the ranking within one slice. Defaults to ``False``, which
            reports the measures in the output's own units.
        n_bootstrap: R, the number of bootstrap resamples used for the
            confidence intervals. Resampling is over trajectories, with
            replacement. Set to 0 (default) to skip the bootstrap.
        conf_level: Confidence level for the bootstrap intervals (default
            0.95).
        ci_method: Bootstrap endpoint method, ``"quantile"`` (empirical
            percentiles) or ``"gaussian"`` (symmetric around the estimate).
        key: JAX PRNG key for the bootstrap randomness. Required when
            ``n_bootstrap > 0``.
        resample_chunk_size: Upper bound on the bootstrap replicates processed
            per vmap batch. The unit is bootstrap replicates, not output
            slices. Defaults to ``None``, which takes the width the active
            memory budget (:func:`jaxgsa.config.get_memory_budget`) allows.
            An explicit value is honoured as given, capped only at
            ``n_bootstrap``; the budget never overrides it.
        slice_chunk_size: Maximum number of flattened ``T*K`` output slices
            turned into elementary effects at once. It caps the peak memory
            of the ``(r, D, T, K)`` effects, and of the bootstrap, for a
            large ``T * K``. Every measure is computed per slice, so the
            value never changes a result. ``None`` (default) derives one from
            the active memory budget (:func:`jaxgsa.config.set_memory_budget`).
            An explicit value wins over the budget, is clamped to ``T * K``,
            and must be an integer of at least 1.
        on_invalid: What to do about non-finite model outputs. The unit here
            is one trajectory, so a single bad value removes the whole block
            of ``D + 1`` rows: the elementary effects are differences between
            neighbours inside the trajectory, and a gap invents an effect that
            was never measured. ``"raise"`` (the default) refuses the sample,
            ``"propagate"`` lets the value reach the measures, and ``"drop"``
            analyzes the surviving trajectories. See
            :mod:`jaxgsa._core.invalid`.
        verbose: If ``True`` (default), print a short summary to stdout: the
            problem and the data, the wall-clock timing, and the top
            parameters by ``mu_star``. Pass ``False`` for a silent run.
        keep_replicates: Keep the per-replicate measures on
            ``MorrisResult.ci.replicates``. Off by default because they are
            large: ``n_bootstrap`` copies of all three measure arrays. Turn
            it on to recompute an interval at another level without
            re-running the analysis.
        engine: Experimental; this keyword can still change. ``"jax"``
            (default) runs the JAX kernels. ``"blood"`` and ``"rust"`` run
            compiled CPU kernels. The measures agree to rounding. The bootstrap
            of the compiled engines uses another random generator, so the same
            ``key`` gives different draws, and the intervals agree
            statistically, not digit by digit. They have no batches, so they
            refuse ``slice_chunk_size`` and ``resample_chunk_size``. They work
            in float64 for float32 outputs too. :func:`jaxgsa.morris.indices`
            always uses JAX.

    Returns:
        A :class:`MorrisResult` holding:
            mu       — mean elementary effect, shape (D,) / (K, D) / (T, K, D)
            mu_star  — mean absolute elementary effect, same shape
            sigma    — standard deviation of elementary effects, same shape
            mu_conf, mu_star_conf, sigma_conf — (2, ...) CI bounds or None
            ci       — how the intervals were made, or None without a
                       bootstrap
            invalid  — what the non-finite check found, and what it did

    Raises:
        ImportError: If ``engine`` is ``"blood"`` or ``"rust"`` and this
            installation does not have that engine, or it does not load.
        ValueError: If ``Y`` does not have 1, 2, or 3 dimensions; if ``Y``'s
            first axis does not match ``samples.n_runs``; if
            ``on_invalid`` is not one of the three policies; if the sample
            holds a non-finite value under ``on_invalid="raise"``; if fewer
            than 2 trajectories survive; if ``ci_method`` is invalid; if
            ``n_bootstrap`` is negative; if ``conf_level`` is not in
            ``(0, 1)``; if ``n_bootstrap > 0`` but ``key`` is ``None``; if
            ``resample_chunk_size`` is given and below 1; if
            ``slice_chunk_size`` is given and is not an integer of at least 1;
            or if ``engine`` is not a known name, or is a compiled engine with one of
            these two sizes.

    Warns:
        JaxgsaWarning: If a derived design already lost blocks with no
            measurable step. The message adds a reliability note when fewer
            than 10 trajectories remain. A small design that the user asked
            for is deliberate, so it gives no warning.
        JaxgsaWarning: If an output slice has zero variance.
        JaxgsaWarning: If some bootstrap draws are NaN (a resample that drew
            a trajectory with a non-finite output, which
            ``on_invalid="propagate"`` or ``"skip"`` lets through) and the
            interval leaves them out, with the number of such draws. This
            warning runs under every ``on_invalid`` policy.
    """
    require_design(samples, MorrisSamples, "jaxgsa.morris.analyze", "jaxgsa.morris.sample")
    key = resolve_key(key, "morris", engine)
    if _is_irregular_y(Y):
        return analyze_irregular(
            analyze,
            channel_data=samples,
            problem=samples.problem,
            Y=Y,
            n_expected=int(samples.n_runs),
            design_based=True,
            verbose=verbose,
            kwargs=_fwd_kwargs(locals(), _IRREGULAR_KWARGS),
        )
    Y = cast(Array, Y)

    from jaxgsa.morris import _SPEC

    # A trajectory is an indivisible sampling unit: it occupies a contiguous
    # block of D+1 expanded rows, and one bad row corrupts every elementary
    # effect that references it.
    r = samples.n_trajectories
    rows_per_traj = samples.n_params + 1

    ctx = prepare(
        _SPEC,
        samples.problem,
        Y,
        on_invalid=on_invalid,
        checks=(
            *bootstrap_checks(n_bootstrap, ci_method, conf_level, key),
            positive_int("resample_chunk_size", resample_chunk_size),
            positive_int("slice_chunk_size", slice_chunk_size),
            one_of("engine", engine, ENGINE_NAMES),
            require(
                engine == "jax" or (slice_chunk_size is None and resample_chunk_size is None),
                f"engine={engine!r} does not support slice_chunk_size or resample_chunk_size; "
                "it has no batches",
            ),
        ),
        n_expected=int(samples.samples.shape[0]),
        expand=samples.expand_outputs if engine == "jax" else samples._expand_on_host,
        n_units=r,
        # Under on_invalid='skip' the check never reads the row map
        # (measured ~0.3 ms at r=16384), so it is built only where it is used.
        unit_of_row=_unit_of_row_for_policy(
            on_invalid, lambda: np.repeat(np.arange(r), rows_per_traj)
        ),
        # One trajectory is one unit of rows_per_traj contiguous rows.
        unit_stride=rows_per_traj,
        # Y is checked expanded, but the caller evaluated one output per
        # unique run. Report the rows they hold, not the expanded ones.
        row_labels=samples.expanded_to_unique,
        min_kept=2,
        # A constant slice gives elementary effects of exactly 0 (0/delta), so
        # the measures come out 0, not NaN as in the variance-based methods.
        zero_variance_outcome="morris",
        engine=engine,
    )
    Y = ctx.Y3
    keep, invalid = ctx.keep, ctx.invalid

    idx_after, idx_before, delta = _reindex_after_drop(samples, keep)
    if not keep.all():
        trailing = Y.shape[1:]
        grouped = Y.reshape(r, rows_per_traj, *trailing)
        if ctx.blood is not None:
            Y = grouped[keep]
        else:
            Y = jnp.take(grouped, jnp.asarray(np.flatnonzero(np.asarray(keep))), axis=0)
        Y = Y.reshape(-1, *trailing)
    remaining = int(keep.sum())

    # Warn on the cause of the thinning, not on the surviving count. A small r
    # that the user asked for is a deliberate choice, so it stays silent.
    # Blocks the user never gave up are worth reporting: blocks that
    # SobolSamples.to_morris dropped for having no measurable step. The
    # non-finite loss reports itself, through check_invalid. The message also
    # carries the reliability floor when the survivors fall below it.
    n_lost_upstream = samples.n_blocks_dropped
    if n_lost_upstream > 0:
        requested = r + n_lost_upstream
        message = (
            f"jaxgsa.morris: {r} of the {requested} requested trajectories remain: "
            f"the source design dropped {n_lost_upstream} for having no measurable step"
        )
        if remaining < _MIN_TRAJECTORIES:
            message += (
                f" — results may be statistically unreliable (recommend >= {_MIN_TRAJECTORIES})"
            )
        warnings.warn(message, stacklevel=2, category=JaxgsaWarning)

    if remaining < 2:
        raise ValueError("Fewer than 2 trajectories remain after cleaning")

    t0 = _verbose.tic()
    _, T, K = ctx.Y3.shape
    draws: tuple[Any, ...] | None = None
    if ctx.blood is not None:
        run = _blood.kernel(ctx, cast(Any, Y), idx_after, idx_before, delta, standardize_outputs)
        mu, mu_star, sigma = on_sample(run, remaining)
        if n_bootstrap > 0:
            assert key is not None  # a missing key was refused by prepare
            draws = over_resamples(ctx.blood, key, n_bootstrap, remaining, run)
    else:
        # Sized on the expanded design whichever path runs below, so the width
        # does not depend on whether the expansion was deferred.
        width = _slice_width(
            len(idx_after) * rows_per_traj,
            T * K,
            ctx.Y3.dtype,
            slice_chunk_size,
            bootstrap=n_bootstrap > 0,
        )
        resample_idx = None
        if n_bootstrap > 0:
            assert key is not None  # a missing key was refused right after prepare
            # Pre-generate all R bootstrap index sets, sampling with replacement.
            # Named resample_idx, not indices: `indices` is this module's public
            # transformable entry point. The same sets serve every slice chunk.
            resample_idx = draw_row_matrix(key, n_bootstrap, len(idx_after))

        if width < T * K:
            # More slices than one chunk holds: never form all of the
            # (r, D, T, K) effects. The bootstrap runs on each chunk's effects
            # with the same resample sets, so its draws equal the unchunked ones.
            if ctx.deferred_expand is not None:
                Y = ctx.deferred_expand(Y)
            boot_parts: list[tuple[Any, Any, Any]] = []

            def _boot_chunk(ee_chunk: Array, squares_fit: Array) -> None:
                if resample_idx is not None:
                    boot_parts.append(
                        _bootstrap_draws(ee_chunk, resample_idx, resample_chunk_size, squares_fit)
                    )

            mu, mu_star, sigma = _chunked_measures(
                Y, idx_after, idx_before, delta, standardize_outputs, width, _boot_chunk
            )
            if boot_parts:
                # Each part is (R, actual, 1, D); join the slices, then restore (T, K).
                draws = tuple(
                    cpu.concatenate(list(p), axis=1).reshape(n_bootstrap, T, K, -1)
                    for p in zip(*boot_parts, strict=True)
                )
        else:
            if (
                ctx.deferred_expand is not None
                and n_bootstrap == 0
                and keep.all()
                and ctx.layout is YLayout.SCALAR
            ):
                # on_invalid='skip' held the expansion back (see
                # Context.deferred_expand). The scalar no-bootstrap path fuses the
                # gather into the estimator -- one executable, measured ~1.3x
                # faster than the eager expansion on a half-million-row design.
                # Wide layouts run slower fused, and the bootstrap resamples from
                # the expanded rows, so both expand eagerly below.
                fused = _get_morris_fused_measures(samples.n_params, standardize_outputs)
                ee, mu, mu_star, sigma = fused(
                    ctx.Y,
                    samples._expanded_to_unique_jax,
                    idx_after,
                    idx_before,
                    delta,
                )
            else:
                if ctx.deferred_expand is not None:
                    # Deferral only happens under on_invalid='skip', where keep
                    # is all-True, so the compaction above never ran and Y is
                    # still the raw promoted rows; expanding here is exactly what
                    # prepare would have done under any other policy.
                    Y = ctx.deferred_expand(Y)
                ee, mu, mu_star, sigma, squares_fit = _measures_for_bootstrap(
                    Y, idx_after, idx_before, delta, standardize_outputs
                )
                if resample_idx is not None:
                    draws = _bootstrap_draws(ee, resample_idx, resample_chunk_size, squares_fit)

    points: dict[str, Any] = {"mu": mu, "mu_star": mu_star, "sigma": sigma}
    points = {name: ctx.squeeze(value) for name, value in points.items()}
    confs: dict[str, Array | None] = dict.fromkeys(points)
    ci: CIInfo | None = None
    if draws is not None:
        # The leading resample axis survives the squeeze, which addresses the
        # inserted T/K axes from the end.
        named_draws = {name: ctx.squeeze(value) for name, value in zip(points, draws, strict=True)}
        ends, ci = ctx.interval(
            points,
            named_draws,
            level=conf_level,
            method=ci_method,
            n_bootstrap=n_bootstrap,
            keep_replicates=keep_replicates,
        )
        confs = {name: ctx.to_device(value) for name, value in ends.items()}
        ctx.report_dropped_draws(named_draws, n_bootstrap, cause=_DROPPED_DRAW_CAUSE)

    result = MorrisResult(
        mu=ctx.to_device(points["mu"]),
        mu_star=ctx.to_device(points["mu_star"]),
        sigma=ctx.to_device(points["sigma"]),
        problem=samples.problem,
        invalid=invalid,
        mu_conf=confs["mu"],
        mu_star_conf=confs["mu_star"],
        sigma_conf=confs["sigma"],
        space="unit",
        ci=ci,
        engine=engine,
    )

    if verbose:
        elapsed = _verbose.stop(t0, result.mu, result.mu_star, result.sigma)
        if engine != "jax":
            notes = [f"engine: {engine}"]
        else:
            origin = (
                "user-set" if slice_chunk_size is not None else "resolved from the memory budget"
            )
            notes = [f"slice_chunk_size: {width} ({origin})"]
            # The resample width only exists when bootstrapping ran.
            if n_bootstrap > 0:
                # The effects one bootstrap call sees: one slice chunk of
                # (r, D, width, 1) when chunked, else the whole (r, D, T, K).
                ee_shape = (
                    (len(idx_after), samples.n_params, width, 1)
                    if width < T * K
                    else (len(idx_after), samples.n_params, T, K)
                )
                rs = _resample_width(
                    ee_shape, ctx.Y3.dtype.itemsize, n_bootstrap, resample_chunk_size
                )
                rs_origin = (
                    "user-set"
                    if resample_chunk_size is not None
                    else "resolved from the memory budget"
                )
                notes.append(f"resample_chunk_size: {rs} ({rs_origin})")
        _verbose.analysis_summary(
            method="jaxgsa.morris.analyze",
            problem=samples.problem,
            n_runs=int(Y.shape[0]),
            T=T,
            K=K,
            invalid=invalid,
            timings=[("estimator (includes compile on the first call)", elapsed)],
            notes=notes,
            index_name="mu_star",
            values=result.mu_star,
            conf=result.mu_star_conf,
        )
    return result
