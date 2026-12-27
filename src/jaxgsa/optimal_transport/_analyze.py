"""Optimal-transport index estimators for given data.

This module implements the optimal-transport (OT) sensitivity indices of
Borgonovo, Figalli, Plischke & Savare (2024). For each parameter the
estimator splits the sample into equal-frequency classes by the
parameter's rank. The index is the class-weighted squared 2-Wasserstein
distance between the conditional output distribution of each class and
the unconditional one. Dividing by twice the output variance, the
theoretical maximum of the averaged distance, puts the index in [0, 1].

Every index splits into two parts. The advective component is the
class-averaged squared distance between the conditional and the
unconditional means, so it says how far the parameter relocates the
output distribution. The diffusive remainder covers changes in spread
and shape. The advective numerator is exactly ``Var(E[Y|X_i])``, so the
advective component equals half the given-data first-order Sobol index.
That identity anchors the split to the variance-based indices.

Three modes cover jaxgsa's output shapes:

- ``"univariate"`` scores every output column independently with the
  closed-form 1-D optimal transport (sorted-quantile coupling, no
  solver). The unconditional sample supplies quantiles at the N uniform
  mass points. Each conditional class is evaluated at the same points
  through its empirical quantile function, coupling every mass point to
  the (at most two) class members its interval overlaps and weighting
  each by the exact overlap fraction, so the result is exact for any
  class size, not only one that divides N.
- ``"multivariate"`` and ``"trajectory"`` treat the flattened or
  per-output vector as a point cloud. They transport the unconditional
  cloud onto each class with entropic regularization (log-domain
  Sinkhorn, see :mod:`jaxgsa.optimal_transport._solver`) and report the
  unregularized cost of the entropic plan.

The original sample and any bootstrap resamples run through a single
scanned path. The original sample is replicate 0, gathered through the
identity permutation, so point estimates and confidence intervals share
one code path. The estimator rebuilds the class partitions per replicate
from the resampled parameters, exactly as in :mod:`jaxgsa.borgonovo`.

The estimator follows the paper's published equations. The test suite
validates it numerically against POT and against analytic closed forms.

References:
    Borgonovo, Figalli, Plischke & Savare (2024, online first; 2025 in
    print). Global sensitivity analysis via optimal transport. Management
    Science 71(5):3809-3828. doi:10.1287/mnsc.2023.01796.
"""

from __future__ import annotations

import functools
import warnings
from types import ModuleType
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import DTypeLike

from jaxgsa._core import cpu
from jaxgsa._core import moments as _moments
from jaxgsa._core import verbose as _verbose
from jaxgsa._core.batching import get_memory_budget, resolve_batch_size
from jaxgsa._core.bootstrap import draw_row_matrix, split_key
from jaxgsa._core.column_chunks import map_column_chunks
from jaxgsa._core.engines import ENGINE_NAMES
from jaxgsa._core.entry import (
    _user_stacklevel,
    at_least,
    bootstrap_checks,
    check_scalars,
    one_of,
    positive_int,
    prepare,
    require,
    validate_inputs,
)
from jaxgsa._core.host import resolve_key
from jaxgsa._core.invalid import OnInvalid
from jaxgsa._core.irregular import (
    IrregularResult,
    IrregularY,
    _fwd_kwargs,
    _is_irregular_y,
    analyze_irregular,
)
from jaxgsa._core.partition import (
    PartitionGroup,
    _bucket_width,
    _build_class_indices,
    _class_layout,
    _mask_from_counts,
    build_partition_groups,
    plan_partition,
    replicate_blocks,
)
from jaxgsa._core.precision import is_traced
from jaxgsa._core.result import CIInfo
from jaxgsa._core.threads import map_blocks
from jaxgsa._core.validation import (
    _join_capped,
    _prepare_Y,
    _reshape_without_copy,
    _standardize_outputs,
    _validate_output,
    _zero_variance_stats,
)
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.optimal_transport import _compiled
from jaxgsa.optimal_transport._result import OTResult
from jaxgsa.optimal_transport._solver import (
    _NEWTON_MAX_SIZE,
    _NEWTON_MAX_WIDTH,
    _Potential,
    _sinkhorn_potential,
    _sinkhorn_w2,
)
from jaxgsa.problem import Problem, _categorical_dims

# Keyword-only parameters the irregular engine forwards unchanged to the
# per-channel recursive analyze() calls. verbose is excluded:
# the engine owns it.
_IRREGULAR_KWARGS = (
    "mode",
    "n_classes",
    "standardize_outputs",
    "epsilon",
    "max_iter",
    "tol",
    "dummy",
    "n_bootstrap",
    "conf_level",
    "ci_method",
    "key",
    "slice_chunk_size",
    "on_invalid",
    "keep_replicates",
    "engine",
)

# Live copies of the per-column conditional-quantile tensor to budget for.
# The dominant intermediate of the "univariate" mode is that tensor, of size
# ``chunk_columns * D * M * N`` elements; it is gathered and then reduced, so
# two copies are resident at the peak. The chunk width is sized against this
# multiple of the tensor, in bytes, so the peak stays inside the active
# transient-memory budget at any dtype. Counting elements instead would be
# wrong by the item size, and wrong by a further factor of two under x64.
_CHUNK_LIVE_TENSORS = 2
# Live copies of the continuous group's (D, M, P) tensors; see
# ``_ot_1d_chunked``. Each is of size about ``D * N``.
_CONT_LIVE_TENSORS = 6

# Most output columns per step for which the resamples run in threads. XLA uses
# several cores itself on wide steps. With 40 resamples at N = 1024, threads
# took 48 to 21 ms at 10 columns and 100 to 80 ms at 50. At 500 they gained
# nothing and took three times the memory.
_THREADED_COLUMNS = 32

_MODES = ("univariate", "multivariate", "trajectory")

# The two modes that solve an entropic transport problem, and so carry the
# entropic bias floor that ``dummy=True`` measures.
_POINT_CLOUD_MODES = ("multivariate", "trajectory")

# Fewest samples that still build two conditioning classes of two points
# each, which is what the default ``M = min(25, N // 2)`` already assumes.
_MIN_KEPT = 4


def _aggregate_normalized(per_class: Array, weights: Array, V: Array) -> Array:
    """Class-weighted average of per-class costs, normalized by ``V = 2 * Var``.

    This is the defining [0, 1] normalization of the OT index. The 1-D
    and joint kernels share it, so the two modes can never drift apart. A
    non-positive ``V`` marks a constant output and yields exactly 0
    instead of NaN.

    A ``NaN`` ``V`` is not a constant output, it is a broken one. ``V > 0``
    is False for it, so without the second branch below it would take the
    constant-output path and report 0, which reads as "no influence" rather
    than "this did not compute". Only ``on_invalid="propagate"`` can reach
    that case: the other two policies remove the non-finite rows or refuse
    the sample.

    Args:
        per_class: Per-class costs, shape ``(D, M)``.
        weights: Class weights ``n_m / N`` that sum to 1 per column, shape
            ``(M,)`` when shared across columns or ``(D, M)`` when per
            column.
        V: Normalizer ``2 * Var`` (scalar). A non-positive value marks a
            constant output and yields exactly 0 instead of NaN.

    Returns:
        Normalized indices, shape ``(D,)``.
    """
    weighted_sum = (weights * per_class).sum(axis=-1)
    V_safe = jnp.where(V > 0, V, 1.0)
    normalized = jnp.where(V > 0, weighted_sum / V_safe, 0.0)
    return jnp.where(jnp.isnan(V), jnp.nan, normalized)


def _quantile_rank_split(
    counts: Array, N: int, dtype: DTypeLike | None = None
) -> tuple[Array, Array, Array]:
    """Exact conditional-quantile coupling for every full-sample mass point.

    Both empirical quantile functions are piecewise constant: the
    unconditional one over ``N`` intervals of width ``1/N``, a class of
    size ``c`` over ``c`` intervals of width ``1/c``. A class is a subset
    of the ``N``-row sample, so ``c <= N`` always, which means the class's
    breakpoints are spaced at least ``1/N`` apart -- at most one of them
    falls strictly inside any one ``1/N`` mass interval. So every mass
    interval couples to at most two class members: ``j_left`` over the
    fraction ``frac_left`` of the interval up to the breakpoint (if any),
    and ``j_right`` over the rest. Weighting each pair by that split
    reproduces the exact squared-2-Wasserstein integral
    ``sum_m (i-th interval) frac * (y - class_member)**2`` with no
    approximation, in particular when ``c`` does not divide ``N``, unlike
    the single nearest-rank lookup this replaced (which is exact only when
    it does).

    Args:
        counts: Integer class sizes, shape ``(..., M)``.
        N: Full sample size.
        dtype: Float dtype of ``frac_left``. Defaults to the promotion of
            ``counts.dtype`` with float32, which is float32 even for int64
            counts. Pass the kernel's working dtype to keep float64 under x64.

    Returns:
        ``(j_left, j_right, frac_left)``, each of shape ``(..., M, N)``.

    The function runs on device, per replicate, from the class counts. A
    precomputed ``(R, Dc, M, N)`` lookup table would be gigabytes for one
    high-cardinality column at large N, while this transient is
    ``(G, M, N)`` per replicate.

    The products ``i * c`` overflow int32 and exceed float32's
    exact-integer range, and float64 is unavailable without the x64 flag.
    The quotient and remainder are therefore formed exactly by schoolbook
    long division over the base-``S`` digits of ``c``, the same technique
    the coarser midpoint-rule lookup used, with more headroom here because
    the multiplier ``i < N`` instead of ``2i + 1 < 2N``. The bound below is
    kept identical to that lookup's for one proven-safe margin.

    Args:
        counts: Integer class sizes, shape ``(..., M)``.
        N: Number of samples.

    Returns:
        ``(j_left, j_right, frac_left)``. ``j_left`` and ``j_right`` are
        int32 lookup indices into each class's sorted members, and
        ``frac_left`` is the fraction of the mass interval's weight that
        goes to ``j_left`` (the rest goes to ``j_right``). All three have
        shape ``(..., M, N)``. ``j_left, j_right < c`` always, so the
        lookup never touches class padding; a zero-size class gets index 0
        and weight 0, discarded by the kernels through the zero class
        weight.
    """
    # int32-exactness bound: the multiplier here is i < N, half the size of
    # the midpoint-rule predecessor's 2i + 1 < 2N, so this bound has strictly
    # more headroom; kept at the same value for one proven-safe margin. A
    # raise, not an assert: asserts vanish under ``python -O`` and a
    # violated bound here is silent wrong numbers, not a debug aid.
    if N > (2**31 + 2) // 6:
        raise ValueError(
            f"jaxgsa.optimal_transport: N={N} exceeds {(2**31 + 2) // 6}, the "
            "largest sample size whose rank arithmetic is int32-exact."
        )
    # q = floor(i * c / N), r = i * c mod N, exact via long division of c's
    # base-S digits (i < N is the multiplier).
    i = jnp.arange(N, dtype=jnp.int32)  # (N,)
    c = counts.astype(jnp.int32)[..., None]  # (..., M, 1)
    shift = max(1, 29 - N.bit_length())  # S = 2**shift keeps 4*N*S <= 2**31
    S = 1 << shift
    n_digits = -(-max(1, N.bit_length()) // shift)  # ceil; c <= N
    q = jnp.zeros_like(c * i)  # broadcast to (..., M, N)
    r = jnp.zeros_like(q)
    for k in reversed(range(n_digits)):
        digit = (c >> (k * shift)) & (S - 1)
        t = r * S + i * digit  # < 4*N*S <= 2**31
        q = q * S + t // N
        r = t % N
    j_left = jnp.minimum(q, jnp.maximum(c - 1, 0)).astype(jnp.int32)
    j_right = jnp.minimum(q + 1, jnp.maximum(c - 1, 0)).astype(jnp.int32)
    width_left = jnp.minimum(N - r, c)  # in units of 1/(N * c), 0 for an empty class
    # Without a dtype, int64 counts would promote to float32 under x64.
    float_dtype = dtype if dtype is not None else jnp.result_type(counts.dtype, jnp.float32)
    frac_left = width_left.astype(float_dtype) / jnp.maximum(c, 1).astype(float_dtype)
    return j_left, j_right, frac_left


class _SlotTables(NamedTuple):
    """Device copies of :func:`_slot_tables` for one continuous group."""

    idx: Array  # (U, Cmax, L) sorted-sample positions
    w: Array  # (U, Cmax, L) overlap weights
    cmap: Array  # (M,) class -> distinct-size row
    a_m: Array  # (M, P) slot weights per class, zero on padding


def _make_slots(cls_idx: Array, N: int, dtype) -> _SlotTables:
    """Build the closed-form W2 tables for a continuous group.

    Args:
        cls_idx: Group class indices ``(Dg, M, P)``; only ``M`` and ``P`` are read.
        N: Number of samples.
        dtype: Working float dtype.

    Returns:
        The tables as device arrays at ``dtype``.
    """
    M, P = cls_idx.shape[-2:]
    _, sizes = _class_layout(N, M)
    idx, w, a, cmap = _slot_tables(sizes, N)
    a_m = np.zeros((M, P))
    a_m[:, : a.shape[-1]] = a[cmap][:, :P]
    a_m = np.where(np.arange(P)[None, :] < sizes[:, None], a_m, 0.0)
    return _SlotTables(
        jnp.asarray(idx),
        jnp.asarray(w, dtype=dtype),
        jnp.asarray(cmap),
        jnp.asarray(a_m, dtype=dtype),
    )


def _slot_tables(sizes: np.ndarray, N: int) -> tuple[np.ndarray, ...]:
    """Static overlap tables for the closed-form continuous-group W2.

    The sample's quantile function is constant on ``N`` intervals of width
    ``1/N``, and a class of size ``c`` has a constant value on each of its
    ``c`` slots of width ``1/c``. Slot ``k`` therefore overlaps a few
    consecutive intervals, with integer overlap lengths in units of
    ``1 / (N * c)``. Equal-frequency class sizes take at most two distinct
    values, so the tables are tiny and depend only on ``(sizes, N)``.

    Args:
        sizes: Static class sizes, shape ``(M,)``.
        N: Number of samples.

    Returns:
        ``(idx, w, a, cmap)``. ``idx (U, Cmax, L)`` holds the sorted-sample
        positions each slot overlaps, ``w`` the matching overlap weights
        (they sum to ``1/c`` per slot, zero on padding), ``a (U, Cmax)`` the
        slot weights ``1/c`` (zero on padding), and ``cmap (M,)`` maps each
        class to its distinct-size row ``U``. Empty classes map to row 0.
    """
    uniq = sorted({int(c) for c in sizes if c > 0})
    c_max = max(uniq)
    tabs = []
    for c in uniq:
        k = np.arange(c, dtype=np.int64)[:, None]
        i_lo = (k * N) // c
        n_i = -(-((k + 1) * N) // c) - i_lo
        length = int(n_i.max())
        i = i_lo + np.arange(length, dtype=np.int64)[None, :]
        ov = np.minimum((i + 1) * c, (k + 1) * N) - np.maximum(i * c, k * N)
        ov = np.maximum(ov, 0)
        tabs.append((np.minimum(i, N - 1), ov / float(N * c), c))
    length = max(t[0].shape[1] for t in tabs)
    idx = np.zeros((len(uniq), c_max, length), dtype=np.int32)
    w = np.zeros((len(uniq), c_max, length), dtype=np.float64)
    a = np.zeros((len(uniq), c_max), dtype=np.float64)
    for u, (ti, tw, c) in enumerate(tabs):
        idx[u, :c, : ti.shape[1]] = ti
        w[u, :c, : tw.shape[1]] = tw
        a[u, :c] = 1.0 / c
    cmap = np.array([uniq.index(int(c)) if c > 0 else 0 for c in sizes], dtype=np.int32)
    return idx, w, a, cmap


def _ot_1d_kernel(
    Y_cols: Array,
    all_idx: Array,
    groups: tuple[tuple[Array, Array], ...],
    group_levels: tuple[tuple[int, ...] | None, ...],
) -> tuple[Array, Array, Array, Array]:
    """Per-column 1-D optimal-transport indices for every replicate.

    Uses the closed-form 1-D coupling. Both empirical quantile functions
    are evaluated on the N uniform mass points of the full sample. The
    conditional one couples each mass point to the (at most two) class
    members its interval overlaps, exactly, through
    :func:`_quantile_rank_split`. No transport solver is involved.

    ``groups`` is a tuple of canonical ``(cls_idx, counts)``
    partition-group layouts from
    :func:`jaxgsa._core.partition.replicate_blocks`. The kernel
    processes every group in one call and concatenates the results on the
    parameter axis in group order. It computes the per-replicate column
    statistics (resample gather, sort, mean, variance) once and shares
    them. It derives the validity masks and quantile lookup indices
    in-kernel from the small counts, so it never materializes anything of
    size ``O(R * D * M * N)``. Zero-size classes (empty levels, padded
    level slots) carry zero weight and contribute zero cost.

    Args:
        Y_cols: Output columns, shape ``(N, C)``.
        all_idx: Replicate row indices, shape ``(R, N)``. Row 0 is the
            identity.
        groups: Canonical partition groups; see
            :mod:`jaxgsa._core.partition`.
        group_levels: One entry per group, ``None`` for a continuous group
            (whose class sizes are the same in every replicate) or a tuple
            of declared level counts for a categorical group. Static, so
            the group's quantile lookup table can be shared across
            replicates when it is continuous.

    Returns:
        ``(ot, advective, diffusive, degenerate)``. The three index arrays
        have shape ``(R, C, D)``. ``degenerate`` has shape ``(R, C)`` and
        flags constant (zero-variance) replicate columns, which yield zero
        indices.
    """
    dtype = jnp.result_type(Y_cols.dtype, jnp.float32)
    # The indices do not depend on the scale, and the squares of large outputs
    # must not overflow.
    Y_cols = _moments.shrink_large(Y_cols.astype(dtype))
    # Every quantity below is a difference of Y values (the W2^2 gap, the
    # advective mean shift), so a column-wide shift cancels exactly in
    # exact arithmetic. Centering first keeps that cancellation accurate in
    # float32 too: an output offset far from 0 (a large mean, an unshifted
    # physical unit) otherwise leaves the advective component off by up to
    # ~1e-3 at an offset of 1e5, because the shift itself, not the O(1)
    # signal riding on it, was eating the float32 mantissa.
    Y_cols = Y_cols - Y_cols.mean(axis=0, keepdims=True)
    N = Y_cols.shape[0]
    counts_list = tuple(counts for _, counts in groups)
    cls_list = tuple(cls_idx for cls_idx, _ in groups)
    group_is_shared = tuple(levels is None for levels in group_levels)
    # Per-column order statistics and position->rank maps, computed once per
    # kernel call instead of once per (replicate, column). Sorting int32 ranks
    # is far cheaper on XLA CPU than sorting the float32 values, and gathering
    # the pre-sorted column back at those ranks yields the same order
    # statistics to the last bit. One two-operand sort gives both the sorted
    # values and the sorting permutation, so every column is sorted once.
    Y_sorted, order = jax.lax.sort(
        (Y_cols, jax.lax.broadcasted_iota(jnp.int32, Y_cols.shape, 0)),
        dimension=0,
        is_stable=False,
        num_keys=1,
    )  # (N, C) twice
    # Inverting the permutation by scatter replaces a second argsort.
    pos2rank = jnp.put_along_axis(
        jnp.zeros_like(order),
        order,
        jnp.broadcast_to(jnp.arange(N, dtype=jnp.int32)[:, None], order.shape),
        axis=0,
        inplace=False,
    )  # (N, C)

    def _group_stats(
        y, y_sorted, mean_r, V, cls_idx, mask_b, counts_b, j_b, y_sorted_col, pos2rank_col
    ):
        """Weighted, normalized cost sums for one group's parameters.

        ``mask_b (G, M, P)``, ``counts_b (G, M)``, and ``j_b (G, M, N)``
        broadcast against the group's parameter axis Dg. ``G`` is always Dg.
        """
        weights = counts_b / N  # (G, M)
        safe_counts = jnp.maximum(counts_b, 1.0)
        valid = counts_b > 0

        y_cls = y[cls_idx]  # (Dg, M, P) resampled class members
        # Pads sort to the tail (rank INT32_MAX) and are unreachable through j.
        #
        # This class sort is the single most expensive operation in the
        # method: it orders every sample of every parameter, once per
        # output column and once per replicate. It asks only for the order
        # statistics, never for which tied element came first, so sorting
        # the int32 position->rank map instead of the float values is
        # equivalent to the last bit (equal float32 values are the same
        # bits) while measuring far cheaper on the CPU backend.
        y_cls_sorted = y_sorted_col[
            jnp.minimum(
                jax.lax.sort(
                    jnp.where(mask_b, pos2rank_col[cls_idx], jnp.iinfo(jnp.int32).max),
                    dimension=-1,
                    is_stable=False,
                ),
                N - 1,
            )
        ]
        if isinstance(j_b, _SlotTables):
            # Closed form for the continuous group. Class sizes are the same
            # for every parameter, so slot ``k`` of a size-``c`` class sees
            # the same run of sorted-sample values for all of them. Write the
            # weighted squared gap on slot ``k`` as ``S_k + A_k (ybar_k -
            # q_k)^2``, the weighted variance of that run plus the squared gap
            # of its mean to the class quantile. Both terms are non-negative.
            # Only ``q_k`` depends on the parameter, so the work is
            # ``O(D * M * P)`` instead of ``O(D * M * N)``.
            yk = y_sorted[j_b.idx]  # (U, Cmax, L)
            a_w = j_b.w.sum(axis=-1)  # (U, Cmax)
            a_safe = jnp.where(a_w > 0, a_w, 1.0)
            ybar = (j_b.w * yk).sum(axis=-1) / a_safe  # (U, Cmax)
            s_tot = (j_b.w * (yk - ybar[..., None]) ** 2).sum(axis=(-2, -1))  # (U,)
            P = y_cls_sorted.shape[-1]
            ybar_m = jnp.pad(ybar, ((0, 0), (0, P - ybar.shape[-1])))[j_b.cmap]  # (M, P)
            a_m = j_b.a_m  # (M, P)
            gap = jnp.where(a_m > 0, y_cls_sorted - ybar_m[None], 0.0)
            w2 = s_tot[j_b.cmap][None] + (a_m[None] * gap**2).sum(axis=-1)  # (Dg, M)
        else:
            j_left_b, j_right_b, frac_left_b = j_b
            shape = (y_cls.shape[0],) + j_left_b.shape[-2:]
            j_left_full = jnp.broadcast_to(j_left_b, shape)
            j_right_full = jnp.broadcast_to(j_right_b, shape)
            frac_left_full = jnp.broadcast_to(frac_left_b, shape)
            q_left = jnp.take_along_axis(y_cls_sorted, j_left_full, axis=-1)  # (Dg, M, N)
            q_right = jnp.take_along_axis(y_cls_sorted, j_right_full, axis=-1)  # (Dg, M, N)
            # Exact 1-D W2^2: every one of the N mass intervals couples to at
            # most two class members (see _quantile_rank_split), so this is
            # the exact integral, not the midpoint-rule approximation.
            y_b = y_sorted[None, None, :]
            w2 = (
                frac_left_full * (y_b - q_left) ** 2
                + (1.0 - frac_left_full) * (y_b - q_right) ** 2
            ).mean(axis=-1)  # (Dg, M)

        cls_mean = (y_cls * mask_b.astype(dtype)).sum(axis=-1) / safe_counts  # (Dg, M)
        adv = (cls_mean - mean_r) ** 2
        # A zero-size class carries zero weight; zero its (infinite) cost
        # so 0 * inf never poisons the weighted sum.
        w2 = jnp.where(valid, w2, 0.0)
        adv = jnp.where(valid, adv, 0.0)
        # W2^2 >= (mean shift)^2 mathematically; the clamp only absorbs
        # float cancellation noise near zero.
        diff = jnp.maximum(w2 - adv, 0.0)

        return (
            _aggregate_normalized(w2, weights, V),
            _aggregate_normalized(adv, weights, V),
            _aggregate_normalized(diff, weights, V),
        )

    def _col_stats(y: Array, y_sorted_col: Array, pos2rank_col: Array, r: Array, layouts):
        """OT/advective/diffusive indices for one column and replicate."""
        y_r = y[r]  # resampled column
        # Order statistics only, so sorting the int32 ranks and gathering
        # from the pre-sorted column is bitwise equal to a float sort; see
        # the class sort in _group_stats.
        y_sorted = y_sorted_col[jax.lax.sort(pos2rank_col[r], dimension=-1, is_stable=False)]
        mean_r = y_r.mean()
        # The variance of equal values can round to a little above 0. An infinite
        # column stays undefined, because inf - inf is NaN.
        V = jnp.where(y_sorted[-1] - y_sorted[0] == 0, 0.0, 2.0 * jnp.var(y_r, ddof=1))
        # Same predicate the aggregation zeroes on, so the CI
        # neutralization can never disagree with the reported zeros.
        degenerate = ~(V > 0)

        outs = [
            _group_stats(
                y, y_sorted, mean_r, V, cls_idx, mask_b, counts_b, j_b, y_sorted_col, pos2rank_col
            )
            for cls_idx, mask_b, counts_b, j_b in layouts
        ]
        merged = [jnp.concatenate([o[i] for o in outs]) for i in range(3)]
        return merged[0], merged[1], merged[2], degenerate

    # A continuous group's equal-frequency class sizes are the same in
    # every replicate (only the categorical group's class sizes vary with
    # the resample), so its quantile lookup is the same table every time.
    # Build it once here rather than R times inside the scan. For a
    # continuous group it is the static slot-overlap table of the closed-form
    # W2, see _SlotTables.
    shared_j = tuple(
        _make_slots(cls_g, N, dtype) if is_shared else None
        for cls_g, is_shared in zip(cls_list, group_is_shared, strict=True)
    )

    def _one_replicate(carry, xs):
        i, r, cls_parts = xs
        layouts = []
        for cls_r, counts_g, j_shared in zip(cls_parts, counts_list, shared_j):
            counts_r = counts_g[i]  # (G, M) int
            mask_r = _mask_from_counts(counts_r, cls_r.shape[-1])
            j_r = _quantile_rank_split(counts_r, N, dtype) if j_shared is None else j_shared
            layouts.append((cls_r, mask_r, counts_r.astype(dtype), j_r))
        out = jax.vmap(lambda t: _col_stats(t[0], t[1], t[2], r, layouts))(
            (Y_cols.T, Y_sorted.T, pos2rank.T)
        )
        return carry, out

    R = all_idx.shape[0]
    scan_xs = (jnp.arange(R), all_idx, cls_list)
    _, (ot, adv, diff, degen) = jax.lax.scan(_one_replicate, None, scan_xs)
    return ot, adv, diff, degen


@functools.partial(jax.jit, static_argnames=("group_levels", "chunk"))
def _ot_1d_columns(
    Y_3d: Array,
    all_idx: Array,
    groups: tuple[tuple[Array, Array], ...],
    group_levels: tuple[tuple[int, ...] | None, ...],
    chunk: int,
) -> tuple[Array, Array, Array, Array]:
    """Run :func:`_ot_1d_kernel` over every output column, one chunk at a time.

    The chunks run under :func:`jax.lax.map` inside this one program (see
    :func:`jaxgsa._core.column_chunks.map_column_chunks`), so the transient
    memory is one chunk wide in :func:`analyze` and under an outer ``jit``
    alike.

    Args:
        Y_3d: Output array, shape ``(N, T, K)``.
        all_idx: Replicate row indices, shape ``(R, N)``.
        groups: Canonical partition groups; see
            :mod:`jaxgsa._core.partition`.
        group_levels: Static level counts per group, as in
            :func:`_ot_1d_kernel`.
        chunk: Output columns per step (static).

    Returns:
        ``(ot, advective, diffusive, degenerate)`` of shapes ``(R, T*K, D)``
        three times and ``(R, T*K)``, parameters in group order.
    """
    N = Y_3d.shape[0]
    # The checkpoint makes reverse mode save only each chunk's input columns
    # and recompute the rest, one chunk at a time. Without it the gradient
    # kept every chunk's intermediates, about 1 MiB per output column at
    # N=4096. A forward-only run is unchanged.
    return map_column_chunks(
        jax.checkpoint(lambda cols: _ot_1d_kernel(cols, all_idx, groups, group_levels)),
        Y_3d.reshape(N, -1),
        chunk,
        axis=1,
    )


class _Cloud(NamedTuple):
    """One point cloud, prepared once for every input and resample.

    Attributes:
        Z: The centred cloud, shape ``(N, E)``.
        sq: Squared norm of each point, shape ``(N,)``.
        gram: ``Z @ Z.T``, shape ``(N, N)``, or ``None``. The costs of every
            class of every input and resample are entries of it.
    """

    Z: Array
    sq: Array
    gram: Array | None


@functools.partial(jax.jit, static_argnames=("mode", "standardize_outputs", "with_gram"))
def _make_cloud(
    Y_3d: Array, k: Array, mode: str, standardize_outputs: bool, with_gram: bool
) -> _Cloud:
    """Build one point cloud from ``Y_3d``.

    Args:
        Y_3d: Output promoted to ``(N, T, K)``.
        k: Output index of the cloud in ``"trajectory"`` mode (traced, so
            every output shares one compiled program). Ignored in
            ``"multivariate"`` mode.
        mode: ``"multivariate"`` (the flattened ``(N, T*K)`` cloud) or
            ``"trajectory"`` (the ``(N, T)`` time course of output ``k``).
        standardize_outputs: Divide each cloud column by its standard
            deviation first, so no single output dominates the joint
            distance through its units.
        with_gram: Also build the product of the cloud with itself.

    Returns:
        The cloud.
    """
    N, T, K = Y_3d.shape
    if mode == "multivariate":
        Z = Y_3d.reshape(N, T * K)
    else:
        Z = jax.lax.dynamic_index_in_dim(Y_3d, k, axis=2, keepdims=False)
    # A constant coordinate adds nothing to any distance, so zero it out
    # before scaling: a huge constant slice must not set the cloud's scale.
    # A coordinate that varies on a huge scale still sets it below.
    high, low = jnp.max(Z, axis=0), jnp.min(Z, axis=0)
    constant = (high == low) & jnp.isfinite(high)
    Z = jnp.where(constant, jnp.zeros_like(Z), Z)
    if standardize_outputs:
        Z = _standardize_outputs(Z)[0]
    # One factor for the whole cloud cancels in the indices. Keep it in both
    # paths: equal rows must stay exactly equal here, and multiplying by this
    # power of two keeps them so in float32 after standardization.
    Z = Z * _moments.overflow_scale(Z.reshape(-1))
    Z = Z.astype(jnp.result_type(Z.dtype, jnp.float32))
    if standardize_outputs:
        # Keep the mean here: a median shift makes equal rows differ in
        # float32, breaking the constant-resample check; four existing tests
        # fail on that equality.
        Z = Z - Z.mean(axis=0, keepdims=True)
    else:
        # See the matching comment in _ot_1d_kernel: the cost and the
        # advective mean shift are both differences of Z values, so a shift
        # keeps that cancellation accurate when the raw output sits far from
        # 0. A robust shift keeps a bootstrap resample that lost a rare large
        # event centred on its own constant value instead of the event's.
        Z = Z - _cloud_shift(Z)
    return _Cloud(Z, (Z**2).sum(axis=-1), Z @ Z.T if with_gram else None)


# Rows of the full cloud whose median sets its per-column shift. The median
# keeps a rare outlier from moving it, and a subset is far cheaper than a full
# sort.
_SHIFT_ROWS = 17


def _cloud_shift(Z: Array) -> Array:
    """Return one shift per column, robust to a rare large value.

    Args:
        Z: Cloud points, shape ``(N, E)``.

    Returns:
        The column-wise median of an evenly spaced subset of rows, shape ``(E,)``.
        No gradient flows through it: every distance and variance is unchanged
        by a constant shift per column.
    """
    N = Z.shape[0]
    count = min(N, _SHIFT_ROWS)
    if count % 2 == 0:
        count -= 1
    if count >= N:
        rows = Z
    else:
        idx = jnp.asarray(np.round(np.linspace(0, N - 1, count)).astype(np.int32))
        rows = Z[idx]
    return jax.lax.stop_gradient(jnp.median(rows, axis=0))


@jax.jit
def _replicate_stats(Z: Array, all_idx: Array) -> tuple[Array, Array]:
    """Mean and ``2 * Tr(Cov)`` of each resampled cloud, shapes ``(R, E)`` and ``(R,)``."""

    def one(rows: Array) -> tuple[Array, Array]:
        Z_r = Z[rows]
        # As in _ot_1d_kernel: the variance of equal values can round to a little above 0.
        var = jnp.where(jnp.ptp(Z_r, axis=0) == 0, 0.0, jnp.var(Z_r, axis=0, ddof=1))
        return Z_r.mean(axis=0), 2.0 * var.sum()

    return jax.lax.map(one, all_idx)


class _Slots(NamedTuple):
    """Class slots to solve. A slot is any class of any input of any replicate.

    Attributes:
        rows: Rows of the slot's resample, shape ``(Q, N)``.
        mean: Mean of the resampled cloud, shape ``(Q, E)``.
        V: ``2 * Tr(Cov)`` of the resampled cloud, shape ``(Q,)``.
        cls_idx: Cloud rows of the class, padded, shape ``(Q, P)``.
        counts: Class size, shape ``(Q,)``.
    """

    rows: Array
    mean: Array
    V: Array
    cls_idx: Array
    counts: Array


@jax.jit
def _take_slots(
    all_idx: Array, stats: tuple[Array, Array], group: tuple[Array, Array], r: Array, dm: Array
) -> _Slots:
    """Gather the slots ``dm = d * M + m`` of the replicates ``r``."""
    cls_idx, counts = group
    d, m = dm // cls_idx.shape[2], dm % cls_idx.shape[2]
    return _Slots(all_idx[r], stats[0][r], stats[1][r], cls_idx[r, d, m], counts[r, d, m])


@jax.jit
def _slot_costs(
    cloud: _Cloud, slots: _Slots, epsilon: Array, max_iter: Array, tol: Array
) -> tuple[Array, Array, Array]:
    """Transport each slot's resampled cloud onto its class.

    The slots are solved one after another, so the peak memory is that of one
    solve.

    Args:
        cloud: The cloud from :func:`_make_cloud`.
        slots: The slots to solve.
        epsilon: Entropic regularization strength (scalar).
        max_iter: Iteration cap per solve (scalar).
        tol: Marginal stopping tolerance (scalar).

    Returns:
        ``(cost, adv, err)``, each of shape ``(Q,)`` and 0 for an empty class:
        the entropic transport cost, the squared shift of the class mean, and
        the marginal residual of the solve.
    """
    Z, sq, gram = cloud
    dtype = Z.dtype
    P = slots.cls_idx.shape[1]

    def _class_problem(slot: _Slots) -> tuple[Array, Array, Array, Array]:
        """Cost block, target weights, normalizer and empty flag of one class."""
        rows, _, V, idx, count = slot
        count = count.astype(dtype)
        mask = _mask_from_counts(count, P)
        # Squared Euclidean cost block (N, P). Padded columns carry zero
        # target mass, so zeroing their costs is exact and keeps <P, C>
        # correct regardless of what a pad's raw coordinates are.
        cross = Z[rows] @ Z[idx].T if gram is None else gram[rows[:, None], idx[None, :]]
        C = sq[rows][:, None] + sq[idx][None, :] - 2.0 * cross
        C = jnp.maximum(C, 0.0) * mask[None, :].astype(dtype)
        # An empty class has no valid column, so its log_b is all -inf and the
        # solve returns NaN. jnp.where below discards that value, but a NaN
        # still leaks into a reverse-mode gradient through the discarded
        # branch. So give an empty class one dummy column of mass 1: the solve
        # stays finite and is discarded anyway.
        empty = ~(count > 0)
        log_b = jnp.where(mask, -jnp.log(jnp.maximum(count, 1.0)), -jnp.inf)
        log_b = jnp.where(empty, jnp.full((P,), -jnp.inf, dtype).at[0].set(0.0), log_b)
        # A constant cloud has V == 0, and every class cost is then 0 and
        # discarded by the aggregation. The solver's own floor on the scale has
        # a NaN derivative at exactly 0, which would leak into a reverse-mode
        # gradient. So hand it 1.0 in that case; V > 0 passes through
        # unchanged, bit for bit.
        # The regularization is relative to V, not to this class's own max
        # cost: see _sinkhorn_w2's docstring for why it must be one fixed,
        # class-independent normalizer.
        return C, log_b, jnp.where(V > 0, V, jnp.ones_like(V)), empty

    # Rematerialized under reverse mode: the backward pass rebuilds this
    # class's (N, P) blocks instead of saving those of every class, which grew
    # the gradient's memory as N**2 (3.6 GiB at N=4096 against 8 MiB for the
    # forward pass). Only the class index and the converged potential are
    # saved per class.
    @jax.checkpoint
    def _class_cost(slot: _Slots, potential: _Potential) -> tuple[Array, Array, Array]:
        """Transport cost of the cloud onto one class, from its solved potential."""
        C, log_b, safe_V, empty = _class_problem(slot)
        cost, err = _sinkhorn_w2(C, log_b, epsilon, max_iter, tol, safe_V, potential)
        count = slot.counts.astype(dtype)
        mask = _mask_from_counts(count, P).astype(dtype)
        cls_mean = (Z[slot.cls_idx] * mask[:, None]).sum(axis=0) / jnp.maximum(count, 1.0)
        adv = ((cls_mean - slot.mean) ** 2).sum()
        # An empty class carries zero weight; discard its (junk) solve so it
        # neither poisons the sum nor counts as a failure.
        zero = jnp.zeros((), dtype)
        return (
            jnp.where(empty, zero, cost),
            jnp.where(empty, zero, adv),
            jnp.where(empty, zero, err),
        )

    def _one_class(slot: _Slots) -> tuple[Array, Array, Array]:
        """Solve one class outside the derivative, then take its cost."""
        # The loop is never differentiated (the implicit derivative in
        # _sinkhorn_w2 replaces it), so it runs on stopped values, once, and
        # the checkpointed cost below never runs it again.
        C, log_b, safe_V = jax.lax.stop_gradient(_class_problem(slot)[:3])
        eps, stop = jax.lax.stop_gradient((epsilon, tol))
        return _class_cost(slot, _sinkhorn_potential(C, log_b, eps, max_iter, stop, safe_V))

    return jax.lax.map(_one_class, slots)


@jax.jit
def _joint_indices(
    costs: tuple[Array, Array, Array],
    V: Array,
    counts: Array,
    dm_grid: Array,
    N: int,
    tol: Array,
) -> tuple[Array, Array, Array, Array, Array]:
    """Turn the class costs of one partition group into indices.

    Args:
        costs: ``(cost, adv, err)`` of :func:`_slot_costs` for every slot of
            ``dm_grid``, one replicate after another.
        V: ``2 * Tr(Cov)`` per replicate, shape ``(R,)``.
        counts: Class sizes, shape ``(R, Dg, M)``.
        dm_grid: The solved class slots ``d * M + m``, shape ``(L,)``.
        N: Number of samples.
        tol: Marginal stopping tolerance.

    Returns:
        ``(ot, advective, diffusive, n_bad, degenerate)``. The three index
        arrays have shape ``(R, Dg)``. ``n_bad`` is the number of solves whose
        marginal residual stayed above ``tol``. ``degenerate`` has shape
        ``(R,)`` and flags constant (zero-variance) replicate clouds, which
        yield zero indices.
    """
    R, Dg, M = counts.shape

    def _dense(values: Array) -> Array:
        """The values on the class grid. A slot that was not solved stays 0."""
        grid = jnp.zeros((R, Dg * M), values.dtype)
        return grid.at[:, dm_grid].set(values.reshape(R, -1)).reshape(R, Dg, M)

    cost, adv, err = (_dense(values) for values in costs)
    weights = counts.astype(cost.dtype) / N
    normalize = jax.vmap(_aggregate_normalized)
    return (
        normalize(cost, weights, V),
        normalize(adv, weights, V),
        normalize(jnp.maximum(cost - adv, 0.0), weights, V),
        # ``~(err <= tol)`` and not ``err > tol``: a NaN residual fails the
        # first test too, so it counts as not converged.
        (~(err <= tol)).sum(),
        ~(V > 0),
    )


def _static_dm_grid(group: tuple[Array, Array], levels: list[int] | None) -> Array:
    """Flat ``d * Mg + m`` class slots the joint kernel must solve.

    A categorical group's class axis is padded to the largest level count.
    The pad slots are statically empty, because their counts are zero for
    every replicate. They are excluded here instead of running dead
    Sinkhorn solves.

    Args:
        group: One canonical ``(cls_idx, counts)`` partition group.
        levels: Declared level count per column for a categorical group, or
            ``None`` for the shared continuous layout.

    Returns:
        The int32 slot indices to solve.
    """
    D_g, M_g = group[0].shape[1], group[0].shape[2]
    if levels is None:
        return jnp.arange(D_g * M_g, dtype=jnp.int32)
    return jnp.asarray(
        [d * M_g + m for d, n_levels in enumerate(levels) for m in range(n_levels)],
        dtype=jnp.int32,
    )


def _univariate_slice_width(
    Y_3d: Array,
    groups: list[tuple[Array, Array]],
    group_levels: list[list[int] | None],
    slice_chunk_size: int | None,
) -> tuple[int, int]:
    """Resolve the output columns per ``lax.map`` step of the univariate run.

    Args:
        Y_3d: Output promoted to ``(N, T, K)``.
        groups: Canonical partition groups; see
            :mod:`jaxgsa._core.partition`.
        group_levels: Declared level counts per group, ``None`` for the
            continuous group, in the same order as ``groups``.
        slice_chunk_size: The caller's value, or ``None`` for a
            memory-aware default.

    Returns:
        ``(width, bytes_per_column)``. The width is between 1 and ``T*K``.
    """
    N, T, K = Y_3d.shape
    total = T * K
    # Peak memory scales with the summed per-group D_g * M_g
    # conditional-quantile tensors, in bytes at the kernel's working dtype.
    # The categorical groups still build (D, M, N) tensors. The continuous
    # group works on (D, M, P) tensors only, where M * P is about N, and keeps
    # a few of them live (class members, their ranks, sorted members, gaps).
    layout_elems = sum(
        g[0].shape[1] * g[0].shape[2] for g, lv in zip(groups, group_levels) if lv is not None
    )
    cont_elems = sum(
        g[0].shape[1] * g[0].shape[2] * g[0].shape[3]
        for g, lv in zip(groups, group_levels)
        if lv is None
    )
    itemsize = jnp.dtype(jnp.result_type(Y_3d.dtype, jnp.float32)).itemsize
    bytes_per_column = (
        _CHUNK_LIVE_TENSORS * layout_elems * N + _CONT_LIVE_TENSORS * cont_elems
    ) * itemsize
    return resolve_batch_size(bytes_per_column, total, slice_chunk_size), bytes_per_column


def _run_univariate(
    Y_3d: Array,
    all_idx: Array,
    groups: list[tuple[Array, Array]],
    group_levels: list[list[int] | None],
    col_order: Array | None,
    slice_chunk_size: int | None,
) -> tuple[Array, Array, Array, Array]:
    """Run :func:`_ot_1d_kernel` over every chunk of output columns.

    This is the whole ``"univariate"`` estimator, and nothing else: it
    branches on shapes and Python scalars only, reads no array value on the
    host, and raises and warns about nothing. :func:`analyze` and
    :func:`indices` both go through it, so the two can never compute
    different numbers.

    Args:
        Y_3d: Output promoted to ``(N, T, K)``.
        all_idx: Replicate row indices ``(R, N)``. Row 0 is the identity.
        groups: Canonical partition groups; see
            :mod:`jaxgsa._core.partition`.
        group_levels: Declared level counts per group, ``None`` for the
            continuous group, in the same order as ``groups``.
        col_order: Gather that restores the problem's column order, or
            ``None`` when the groups are already in order.
        slice_chunk_size: Output columns per ``lax.map`` step, or ``None``
            for a memory-aware default.

    Returns:
        ``(ot, advective, diffusive, degenerate)`` of shapes
        ``(R, T, K, D)`` three times and ``(R, T, K)``.
    """
    _, T, K = Y_3d.shape
    R_run = all_idx.shape[0]
    D_run = sum(g[0].shape[1] for g in groups)
    cs, bytes_per_column = _univariate_slice_width(Y_3d, groups, group_levels, slice_chunk_size)
    levels_static = tuple(tuple(lv) if lv is not None else None for lv in group_levels)

    def columns(Y: Array, block: tuple) -> tuple[Array, Array, Array, Array]:
        return _ot_1d_columns(Y, *block, levels_static, cs)

    rows = (all_idx, tuple(groups))
    if cs <= _THREADED_COLUMNS:
        ot, adv, diff, degen = map_blocks(
            columns, (Y_3d,), rows, bytes_per_task=cs * bytes_per_column
        )
    else:
        ot, adv, diff, degen = columns(Y_3d, rows)
    if col_order is not None:
        ot, adv, diff = (arr[..., col_order] for arr in (ot, adv, diff))
    return (
        ot.reshape(R_run, T, K, D_run),
        adv.reshape(R_run, T, K, D_run),
        diff.reshape(R_run, T, K, D_run),
        degen.reshape(R_run, T, K),
    )


def _run_joint(
    Y_3d: Array,
    mode: str,
    standardize_outputs: bool,
    all_idx: Array,
    groups: list[tuple[Array, Array]],
    group_levels: list[list[int] | None],
    col_order: Array | None,
    eps_s: Array,
    max_iter_s: Array,
    tol_s: Array,
) -> tuple[Array, Array, Array, Array, Array, int]:
    """Transport every point cloud onto every class of every input and resample.

    This is the whole point-cloud estimator, and nothing else: it branches
    on shapes and Python scalars only, reads no array value on the host, and
    raises and warns about nothing. The Sinkhorn convergence counters come
    back as an array and a Python integer for :func:`analyze` to warn from;
    :func:`indices` drops them without reading either.

    Args:
        Y_3d: Output promoted to ``(N, T, K)``.
        mode: ``"multivariate"`` (one flattened cloud) or ``"trajectory"``
            (one cloud per output, each output's time course, stacked onto
            a new output axis).
        standardize_outputs: Divide each cloud column by its standard
            deviation first, so no single output dominates the joint
            distance through its units.
        all_idx: Replicate row indices ``(R, N)``. Row 0 is the identity.
        groups: Canonical partition groups; see
            :mod:`jaxgsa._core.partition`.
        group_levels: Declared level counts per group, ``None`` for the
            continuous group, in the same order as ``groups``.
        col_order: Gather that restores the problem's column order, or
            ``None`` when the groups are already in order.
        eps_s: Entropic regularization strength.
        max_iter_s: Sinkhorn iteration cap.
        tol_s: Sinkhorn marginal stopping tolerance.

    Returns:
        ``(ot, advective, diffusive, degenerate, n_bad, n_solves)``. The
        index arrays are ``(R, D)`` in ``"multivariate"`` mode and
        ``(R, K, D)`` in ``"trajectory"`` mode, ``degenerate`` drops the
        parameter axis, ``n_bad`` is a scalar array counting the solves that
        stayed above ``tol``, and ``n_solves`` is how many ran.
    """
    dm_grids = [_static_dm_grid(group, levels) for group, levels in zip(groups, group_levels)]
    N, T, K = Y_3d.shape
    R = all_idx.shape[0]
    n_clouds, E = (1, T * K) if mode == "multivariate" else (K, T)
    n_solves = n_clouds * R * sum(grid.shape[0] for grid in dm_grids)
    itemsize = jnp.dtype(jnp.result_type(Y_3d.dtype, jnp.float32)).itemsize
    # A traced call keeps the small blocks, for the memory of its backward pass.
    with_gram = (
        E >= _GRAM_MIN_WIDTH
        and N * N * itemsize <= get_memory_budget() // 4
        and not is_traced(Y_3d, all_idx)
    )

    def _one_cloud(k: int) -> list[tuple[Array, Array, Array, Array, Array]]:
        cloud = _make_cloud(Y_3d, jnp.asarray(k, jnp.int32), mode, standardize_outputs, with_gram)
        stats = map_blocks(
            _replicate_stats,
            (cloud.Z,),
            all_idx,
            bytes_per_task=2 * N * E * itemsize,
        )
        out = []
        for group, grid in zip(groups, dm_grids):
            P = group[0].shape[-1]
            costs = map_blocks(
                _solve_slots,
                (cloud, stats, all_idx, group, eps_s, max_iter_s, tol_s),
                (jnp.repeat(jnp.arange(R), grid.shape[0]), jnp.tile(grid, R)),
                bytes_per_task=(_SOLVE_BLOCKS * N * P + 3 * P**2) * itemsize,
                size=_slots_per_task(N, *group[0].shape[2:]),
            )
            out.append(_joint_indices(costs, stats[1], group[1], grid, N, tol_s))
        return out

    cloud_outs = []
    for k in range(n_clouds):
        index = _one_cloud(k)
        merged = [jnp.concatenate([o[i] for o in index], axis=-1) for i in range(3)]
        if col_order is not None:
            merged = [arr[..., col_order] for arr in merged]
        n_bad = jnp.stack([o[3] for o in index]).sum()
        cloud_outs.append((*merged, n_bad, index[0][4]))
    n_bad_total = jnp.stack([o[3] for o in cloud_outs]).sum()
    if mode == "multivariate":
        ot, adv, diff, _, degen = cloud_outs[0]  # (R, D) / (R,)
        return ot, adv, diff, degen, n_bad_total, n_solves
    return (
        jnp.stack([o[0] for o in cloud_outs], axis=1),  # (R, K, D)
        jnp.stack([o[1] for o in cloud_outs], axis=1),
        jnp.stack([o[2] for o in cloud_outs], axis=1),
        jnp.stack([o[4] for o in cloud_outs], axis=1),  # (R, K)
        n_bad_total,
        n_solves,
    )


def _solve_slots(
    cloud: _Cloud,
    stats: tuple[Array, Array],
    all_idx: Array,
    group: tuple[Array, Array],
    epsilon: Array,
    max_iter: Array,
    tol: Array,
    ids: tuple[Array, Array],
) -> tuple[Array, Array, Array]:
    """Gather the slots ``ids = (r, dm)`` and solve them, in two programs.

    The second one does not depend on the number of inputs and resamples, so a
    dummy input shares it.
    """
    return _slot_costs(cloud, _take_slots(all_idx, stats, group, *ids), epsilon, max_iter, tol)


# Cloud columns from which one (N, N) product is cheaper than one product per class.
_GRAM_MIN_WIDTH = 128

# Live (N, P) blocks of one solve with Newton steps: 7.2 to 9.4 by compile-only
# analysis.
_SOLVE_BLOCKS = 10


def _slots_per_task(N: int, M: int, P: int) -> int:
    """Return how many classes one thread solves at a time.

    The dummy input has ``M`` classes. With a size below ``M`` that does not
    depend on the number of inputs, it shares their compiled program.
    """
    return 1 if N * P > 2**20 else min(4, M)


def _joint_blocks(N: int, P: int) -> int:
    """Return how many ``(N, P)`` blocks one joint solve holds at its peak.

    The scaling updates hold 4: the cost, the log-kernel, the plan and the new
    plan (4.07 by compile-only analysis). Newton steps hold ``_SOLVE_BLOCKS``.

    Args:
        N: Number of samples.
        P: Padded class width.
    """
    newton = P <= _NEWTON_MAX_WIDTH or N * P <= _NEWTON_MAX_SIZE
    return _SOLVE_BLOCKS if newton else 4


def _joint_peak_bytes(N: int, P: int, dtype: DTypeLike) -> int:
    """Estimate the peak transient bytes of one joint (Sinkhorn) solve.

    The joint kernel solves one class at a time (``lax.map``), so the peak is
    a few ``(N, P)`` blocks, with ``P`` the padded class width. It grows as
    ``N**2 / M`` and no per-class chunking lowers it.

    Args:
        N: Number of samples.
        P: Padded class width.
        dtype: Compute dtype.

    Returns:
        Estimated peak bytes.
    """
    return _joint_blocks(N, P) * N * P * jnp.dtype(dtype).itemsize


def _warn_joint_memory(N: int, P: int, dtype: DTypeLike, M: int, stacklevel: int) -> None:
    """Warn when one joint Sinkhorn solve is expected to exceed the memory budget.

    Args:
        N: Number of samples.
        P: Padded class width.
        dtype: Compute dtype.
        M: Number of classes.
        stacklevel: Passed to :func:`warnings.warn`.
    """
    need = _joint_peak_bytes(N, P, dtype)
    budget = get_memory_budget()
    if need <= budget:
        return
    warnings.warn(
        f"jaxgsa.optimal_transport: one Sinkhorn solve is expected to need about "
        f"{need / 2**30:.2f} GiB (about {_joint_blocks(N, P)} blocks of N={N} by "
        f"class width {P}), above the {budget / 2**30:.2f} GiB memory budget. "
        f"The size grows as N**2 / n_classes and cannot be batched. Raise n_classes "
        f"(now {M}) to shrink the class width, lower N, or raise the budget with "
        "jaxgsa.config.set_memory_budget if the device has room.",
        stacklevel=stacklevel,
        category=JaxgsaWarning,
    )


def _resolve_tol(tol: float | None, dtype: jnp.dtype) -> float:
    """Default the Sinkhorn stopping tolerance to what the dtype can resolve."""
    if tol is not None:
        return tol
    return 1e-9 if dtype == jnp.float64 else 1e-6


class OTIndices(NamedTuple):
    """Plain-array optimal-transport indices, as returned by :func:`indices`.

    Fields are named like the matching :class:`OTResult` fields. Plain tuple
    unpacking of the first three fields keeps working; ``S1`` comes last.

    Attributes:
        ot: Total optimal-transport index per parameter.
        advective: Advective part of ``ot``.
        diffusive: Diffusive part of ``ot``.
        S1: Given-data first-order Sobol index, ``2 N / (N - 1)`` times
            ``advective``.
    """

    ot: Array
    advective: Array
    diffusive: Array
    S1: Array


def _s1_scale(N: int) -> float:
    """Return the factor that turns ``advective`` into the given-data ``S1``.

    Args:
        N: Number of samples.

    Returns:
        ``2 N / (N - 1)``, which moves the OT normalizer from ddof=1 to ddof=0.
    """
    return 2.0 * N / (N - 1)


def _s1_from_advective(advective: Array, N: int) -> Array:
    """Return the given-data ``S1`` from the advective index.

    Args:
        advective: Advective index, any shape.
        N: Number of samples.

    Returns:
        ``advective`` rescaled by :func:`_s1_scale`.
    """
    return _s1_scale(N) * advective


def _resolve_n_classes(n_classes: int | None, N: int, *, needs_M: bool) -> int:
    """Resolve ``M``, the equal-frequency class count, from ``n_classes``.

    Shared between :func:`analyze` and :func:`indices`: both default
    ``n_classes`` to ``min(25, N // 2)`` and validate an explicit value
    against ``[2, N // 2]``. Only the default path can skip the too-small
    floor check, and only when nothing in this call actually consumes
    ``M`` -- an all-categorical problem, whose parameters and whose dummy
    floors all use one class per level. :func:`indices` always needs
    ``M``, since it refuses categorical parameters outright.

    Args:
        n_classes: The caller's ``n_classes`` argument.
        N: Sample size.
        needs_M: Whether anything in this call consumes ``M``. Only
            relevant when ``n_classes is None``.

    Returns:
        ``M``, resolved and validated.

    Raises:
        ValueError: If ``n_classes`` is outside ``[2, N // 2]``, or the
            default is used, ``needs_M`` is true, and ``N`` is too small to
            build two classes.
    """
    if n_classes is None:
        # The customary 25 classes, clamped so small samples do not raise
        # over a default the user never passed.
        M = min(25, N // 2)
        if needs_M and M < 2:
            raise ValueError(
                "jaxgsa.optimal_transport: building conditioning classes needs N >= 4 "
                f"samples, got N={N}"
            )
        return M
    M = int(n_classes)
    if not 2 <= M <= N // 2:
        raise ValueError(
            f"jaxgsa.optimal_transport: n_classes must be in [2, N//2={N // 2}], got {n_classes}"
        )
    return M


def _matched_dummy_group(
    key: Any, N: int, sizes: np.ndarray, rust: ModuleType | None = None
) -> PartitionGroup:
    """Random-membership partition group holding the given class sizes.

    The matched irrelevance floor for one categorical parameter (M4): the
    finite-sample OT bias scales with class size, so the null baseline for
    a categorical column must share its class-size structure, not the
    continuous dummy's equal-frequency M classes. Assigns the N samples to
    classes uniformly at random and independent of the output, holding the
    class sizes fixed at the real column's own observed, non-empty counts.

    Args:
        key: PRNG key for the random assignment, or a seed with ``rust``.
        N: Number of samples.
        sizes: Observed, non-empty class sizes, shape ``(M,)``, summing to
            ``N``.
        rust: The compiled engine that draws the assignment. The group then
            holds NumPy arrays.

    Returns:
        A canonical ``(cls_idx, counts)`` partition group for one column:
        ``cls_idx (1, 1, M, P)``, ``counts (1, 1, M)``.
    """
    edges = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    # Bucket the width so the kernels compile once per bucket, not once per
    # dataset. The padding is masked through the counts.
    P = _bucket_width(int(sizes.max()), N)
    if rust is not None:
        order = rust.draw_rows(key, 1, N, shuffled=True)[0]
        take = np.minimum(edges[:-1, None] + np.arange(P), N - 1)
        return order[take][None, None], sizes[None, None, :]
    cls_idx = _dummy_class_indices(key, jnp.asarray(edges[:-1]), N, P)
    return cls_idx, jnp.asarray(sizes)[None, None, :]


@functools.partial(jax.jit, static_argnames=("N", "P"))
def _dummy_class_indices(key: Array, starts: Array, N: int, P: int) -> Array:
    """Gather a random permutation into padded classes, in one compiled call.

    Args:
        key: PRNG key for the random assignment.
        starts: First position of every class in the permutation, ``(M,)``.
        N: Number of samples.
        P: Padded class width.

    Returns:
        Class indices ``(1, 1, M, P)``; entries past a class's size are
        clamped duplicates.
    """
    perm = jax.random.permutation(key, N)
    take = jnp.minimum(starts[:, None] + jnp.arange(P)[None, :], N - 1)  # (M, P)
    return perm[take][None, None]


@jax.jit
def _boot_replicates(vals_all: Array, hat: Array, degen_all: Array) -> Array:
    """The bootstrap draws the interval is taken from.

    A constant bootstrap resample carries no information. It contributes
    the point estimate instead of a spurious zero, so it neither widens
    nor shifts the interval (borgonovo convention).

    Args:
        vals_all: Replicate values, shape ``(R, ..., D)``. Row 0 is the
            point estimate.
        hat: Point estimate, shape ``(..., D)``.
        degen_all: Degeneracy flags, shape ``(R, ...)``.

    Returns:
        The ``(R - 1, ..., D)`` bootstrap draws with degenerate rows
        neutralized.
    """
    degen_boot = degen_all[1:][..., None]
    return jnp.where(degen_boot, hat[None], vals_all[1:])


def _warn_joint_zero_variance(
    Y: Array,
    output_names: tuple[str, ...] | None,
    *,
    stacklevel: int,
    zero_mask: np.ndarray | None = None,
) -> None:
    """Warn about constant output slices in a joint (point-cloud) mode.

    A joint mode scores the whole output cloud at once. A constant slice adds
    nothing to the transport distance, but the other slices still give a
    non-zero index. Only a fully constant cloud gives indices of exactly 0.

    Args:
        Y: Output array in the caller's own rank, ``(N, K)`` or ``(N, T, K)``.
        output_names: Declared output names, or ``None``.
        stacklevel: Passed to :func:`warnings.warn`, so the warning points at
            the caller's own line.
        zero_mask: The zero-variance mask of the flattened outputs, if a
            compiled engine found it. ``None`` computes it here.
    """
    if zero_mask is None:
        flat = _reshape_without_copy(Y, (Y.shape[0], -1))
        zero_mask = np.asarray(_zero_variance_stats(flat)[0])
    n_zero = int(zero_mask.sum())
    if n_zero == 0:
        return
    n_outputs = zero_mask.size
    method = "jaxgsa.optimal_transport.analyze"
    if n_zero == n_outputs:
        warnings.warn(
            f"{method}: every output slice has zero variance, so the whole cloud is "
            "constant and all indices will be 0",
            stacklevel=stacklevel,
            category=JaxgsaWarning,
        )
        return
    K = Y.shape[-1]
    names = output_names if output_names is not None and len(output_names) == K else None

    def _label(k: int) -> str:
        return f"k={k} ('{names[k]}')" if names is not None else f"k={k}"

    flat_idx = np.flatnonzero(zero_mask).tolist()
    labels = (
        [_label(i) for i in flat_idx]
        if Y.ndim == 2
        else [f"(t={i // K}, {_label(i % K)})" for i in flat_idx]
    )
    warnings.warn(
        f"{method}: {n_zero}/{n_outputs} output slice(s) have zero variance "
        f"({_join_capped(labels)}); they add nothing to the joint transport "
        "distance, so the indices come from the other slices and are not forced to 0",
        stacklevel=stacklevel,
        category=JaxgsaWarning,
    )


def analyze(
    problem: Problem,
    X: Array,
    Y: Array | IrregularY,
    *,
    mode: Literal["univariate", "multivariate", "trajectory"] = "univariate",
    n_classes: int | None = None,
    standardize_outputs: bool = True,
    epsilon: float = 0.03,
    max_iter: int = 2000,
    tol: float | None = None,
    dummy: bool = False,
    n_bootstrap: int = 0,
    conf_level: float = 0.95,
    ci_method: Literal["quantile", "gaussian"] = "quantile",
    key: Array | int | None = None,
    slice_chunk_size: int | None = None,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    keep_replicates: bool = False,
    engine: Literal["jax", "rust"] = "jax",
) -> OTResult | IrregularResult:
    """Compute optimal-transport sensitivity indices from given data.

    The optimal-transport (OT) index measures how much knowing a
    parameter's value displaces the whole output distribution. It is the
    class-averaged squared 2-Wasserstein distance between the output
    distribution conditional on the parameter and the unconditional one,
    normalized to [0, 1] by twice the output variance. 0 means the
    parameter leaves the output distribution unchanged. 1 means the
    parameter determines the output distribution fully. Variance-based
    indices do not react to changes in spread, tails and shape, and this
    index does.

    The returned split separates the location-shift part (``advective``)
    from the spread/shape remainder (``diffusive``). The advective part is
    exactly half the given-data first-order Sobol index. Any ``(X, Y)``
    sample works, and no special design is needed.

    Conditioning classes come from the ordinal ranks of the parameters.
    Ranks are invariant under monotone transforms, so the estimator is
    distribution-free in X. It works unchanged for uniform, Gaussian,
    truncated-Gaussian, or mixed marginals, and it applies no CDF
    transform. Categorical parameters work natively. Each one conditions
    on one class per level, and the class sizes are the observed level
    counts, so the index depends only on the level partition and never on
    the arbitrary code order. The estimator drops declared levels with no
    observed samples and warns.

    Correlated parameters are supported. The index stays well-defined
    under dependence, and it then measures each parameter's total
    association with the output, including effects mediated by correlated
    parameters. This is the same reading as the given-data S1, whose half
    remains the advective component. A parameter that does not enter the
    model but correlates with one that does therefore scores non-zero.
    That is the correct reading, not an error.

    Args:
        problem: Problem definition with D parameters.
        X: Parameter sample matrix, shape ``(N, D)``.
        Y: Model output, shape ``(N,)``, ``(N, K)``, or ``(N, T, K)``.
        mode: Output treatment. ``"univariate"`` (default) scores every
            output column independently with exact 1-D optimal transport,
            giving indices of shape ``(T, K, D)``, squeezed.
            ``"multivariate"`` treats the whole flattened output vector as
            one point cloud and gives a single index per parameter over
            the joint output distribution, shape ``(D,)``. It uses
            entropic Sinkhorn transport. ``"trajectory"`` does the same
            per output, with each output's time course as the cloud, shape
            ``(K, D)``. It requires a 3-D ``Y``.
        n_classes: Number of equal-frequency conditioning classes per
            continuous parameter. More classes localize the conditioning
            and lower the discretization bias, but they leave fewer
            samples per class and raise the estimation noise. About 25 is
            customary for the OT index at N >= 2500. ``None`` (default)
            selects ``min(25, N // 2)``. Categorical parameters ignore it
            and always use one class per level, and so does the dummy
            floor each of them is measured against. A passed value is
            always validated against ``[2, N // 2]``. If every parameter is
            categorical, nothing uses the value and a ``JaxgsaWarning``
            says it is ignored.
        standardize_outputs: Joint modes only. Divide each output column by its
            standard deviation before building the transport cost, so no
            single output dominates the joint distance through its units.
            In ``"trajectory"`` mode a "column" is one time step of the
            cloud, so this standardizes every time step to unit variance on
            its own; it does not preserve the trajectory's own relative
            shape over time, and the default (``True``) never computes a
            plain-units L2 trajectory transport. Pass ``False`` for that.
            Ignored in ``"univariate"`` mode, where each column is
            normalized by its own variance regardless.
        epsilon: Joint modes only. Entropic regularization strength,
            relative to ``V``, the index's own normalizer (``2 * Var`` or
            ``2 * tr(Cov)``). Every parameter and every class share that
            one scale, so the regularization means the same thing for all
            of them. Smaller values approach exact transport at the price
            of more iterations. Measured against POT's exact ``emd2`` on
            Ishigami (N=1000, 10 classes), the default 0.03 reads 7.3 per
            cent high; 0.02 reads 4.8 per cent high and takes half again
            as long; 0.05 reads 12.1 per cent high. The offset is close to
            uniform across parameters, because one ``V`` scales every
            cost, so it shifts the indices together and leaves their
            ranking and the ``above_dummy`` comparison alone.
        max_iter: Joint modes only. Iteration cap per solve. Sinkhorn updates
            and Newton steps both count. In a class of more than 1024
            samples each kind has its own count, up to ``max_iter``.
        tol: Joint modes only. Stopping tolerance on the L1 target-
            marginal violation. ``None`` selects ``1e-9`` in float64 and
            ``1e-6`` in float32, where a tighter value is unresolvable.
            One warning is emitted if any solve fails to converge. In
            float32 the residual can stop falling a little above ``1e-6``,
            because it is a sum over ``N`` rounded terms. A Sinkhorn loop
            that finds no progress over about 200 updates there stops
            before ``max_iter``, so raising ``max_iter`` does not always
            clear the warning. The indices are then less exact: with
            heavy-tailed outputs, a solve was up to 3e-4 (relative) from its
            float64 value in the tested cases. Float64 data, or a larger
            ``tol``, clears it.

            Cost: the time is spent in the solves. A Sinkhorn update
            costs about 1 to 3 ns times ``N * P``, where
            ``P`` is the size of one conditioning class (about
            ``N / n_classes``, or, for a categorical input, the sample
            count of the largest level, about ``N`` times its
            probability). The figure was measured on an Apple M1 Pro. One
            analysis runs about ``R * D * M`` solves: ``R`` replicates,
            ``D`` parameters and ``M`` classes per parameter, plus the
            synthetic parameters when ``dummy=True``. A default solve
            usually needs 10 updates and fewer than 20 Newton steps. A
            Newton step also forms a ``P * P`` matrix, at a cost of about
            ``N * P**2 / 2`` multiplications. ``"trajectory"`` mode runs one cloud
            per output, so its cost is ``K`` times the cost of one cloud.
            The loop over ``K`` adds no overhead, and a ``vmap`` over it
            is slower. The float64 default ``1e-9`` is about twice as
            slow as ``1e-5``, which gives the same indices to about
            five decimals in the cases we measured. Pass ``tol=1e-5``
            for a faster float64 run.
        dummy: Also push one synthetic parameter through the identical
            pipeline per parameter and report the result as ``ot_dummy``.
            Every synthetic parameter is independent of the output by
            construction. Its index estimates the floor a fully irrelevant
            parameter receives from finite-sample bias and, in the
            point-cloud modes, from entropic bias. All continuous
            parameters share one floor, built from the same equal-frequency
            classes they use themselves. Each categorical parameter gets
            its own floor instead, matched to that column's own observed
            class sizes, because the finite-sample bias scales with class
            size. Parameters not clearly above their own floor are
            indistinguishable from noise.
        n_bootstrap: Number of bootstrap resamples for confidence
            intervals. ``0`` (default) skips them, and the ``*_conf``
            fields are ``None``. Joint modes solve
            ``n_bootstrap * D * n_classes`` transport problems, so keep
            the value modest there. A resample whose joint cloud is
            constant carries no information, so its draw is the point
            estimate instead of a spurious zero. In float64 a resample that
            lost a rare large output can be constant for the same reason once
            that output is above about 4e115, and it takes that path too.
        conf_level: Confidence level for the bootstrap intervals.
        ci_method: How the interval endpoints are formed. ``"quantile"``
            (default) reads them off the empirical bootstrap distribution.
            It first shifts the draws so that their mean equals the point
            estimate, because resampling pushes a small index upwards. The
            lower bound can then be negative. The shift does not correct the
            bias of the estimate itself, and ``ci.replicates`` keeps the raw
            draws.
            ``"gaussian"`` centres them on the point estimate and takes
            ``+/- z * sd`` of the bootstrap draws, which is smoother for a
            small ``n_bootstrap`` but assumes the draws are normal.
        key: A ``jax.random`` key. It feeds the bootstrap resampling and the
            synthetic ``dummy`` parameter, which are two independent
            consumers, so it is required when either ``n_bootstrap > 0`` or
            ``dummy=True``. Pass ``jax.random.key(0)`` if you have an
            integer seed.
        slice_chunk_size: ``"univariate"`` mode only. Number of flattened
            ``T*K`` output columns processed per kernel call. ``None``
            picks a memory-aware default. The point-cloud modes accept it
            but ignore it, because one ``(N, N/M)`` cost block per solve
            bounds their peak memory.
        on_invalid: What to do about a row of ``X`` or ``Y`` that holds a
            non-finite value. ``"raise"`` (default) refuses the sample,
            ``"drop"`` removes those rows and analyzes the rest, and
            ``"propagate"`` warns and computes anyway. The check reads the
            real ``X`` and ``Y`` the caller passed, not the synthetic
            ``dummy`` column, and it reads them together, so a bad input
            takes its own output with it. See :mod:`jaxgsa._core.invalid`.
        verbose: If ``True`` (default), print a short summary to stdout: the
            problem and the data, the wall-clock timing, and the top
            parameters by ``ot``. Pass ``False`` for a silent run.
        keep_replicates: Keep the per-resample indices on
            ``OTResult.ci.replicates``. Off by default because they are
            large: ``n_bootstrap`` copies of all three index arrays. Turn it
            on to recompute an interval at another level without re-running
            the analysis, which for this method means without re-solving
            every transport problem.
        engine: Experimental; this keyword can still change. ``"jax"`` runs the
            JAX code. ``"rust"`` runs compiled CPU code, in float64 for float32
            data too, and compiles nothing in JAX. In the ``"univariate"`` mode
            both engines compute the same closed form, so the indices agree to
            rounding. In the point-cloud modes the Rust solver also takes
            scaling updates and then Newton steps, but not the same ones as
            JAX, so it needs another number of iterations. Converged indices
            agree to about ``tol``. The two engines draw different random numbers
            for the same ``key``, so they have other resamples and another
            ``dummy`` parameter. Their intervals and ``ot_dummy`` then differ
            by sampling noise.

    Returns:
        An :class:`OTResult` with the total, advective and diffusive
        indices, the given-data first-order Sobol index ``S1`` (the
        advective component on borgonovo's ddof=0 Sobol convention),
        optional confidence intervals, the optional dummy baseline together
        with the floor-cleared ``above_dummy``, and the non-finite report in
        ``invalid``. Every index is
        0 for a constant (zero-variance) output
        slice rather than NaN. In the point-cloud modes the entropic and
        finite-sample bias keeps the indices of irrelevant parameters
        strictly positive. Compare those against ``ot_dummy`` rather than
        against 0.

    Raises:
        ImportError: If ``engine`` is ``"rust"`` and this installation
            does not have that engine, or it does not load.
        ValueError: If X is not 2-D, its column count does not match the
            problem, Y is not 1-D/2-D/3-D, X and Y have differing row
            counts, ``mode`` is unknown, ``mode="trajectory"`` is
            used with a non-3-D Y, a passed ``n_classes`` is not in
            ``[2, N // 2]``, a categorical column of X holds
            values other than its integer level codes, ``epsilon <= 0``,
            ``max_iter < 1``,
            ``tol <= 0``, ``n_bootstrap < 0``, ``ci_method`` is neither
            ``"quantile"`` nor ``"gaussian"``, no ``key`` was given while
            ``n_bootstrap > 0`` or ``dummy=True``, ``conf_level`` is not in
            ``(0, 1)``, ``slice_chunk_size`` is not a positive integer,
            ``on_invalid`` is not one of the four policies, or the
            non-finite policy refuses the sample.
    Warns:
        JaxgsaWarning: If an output slice has zero variance. In
            ``mode="univariate"`` every conditional distribution then equals
            the unconditional one, so the index is an exact 0 rather than an
            answer. In the joint modes a constant slice only adds nothing to
            the transport distance; the indices are 0 only when every slice
            is constant.
    """
    key = resolve_key(key, "optimal_transport", engine)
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

    from jaxgsa.optimal_transport import _SPEC

    # The check runs on the user's own sample, before any partition layout is
    # built and before the dummy column exists. The dummy is synthetic and
    # finite by construction, so it is not part of what is checked here.
    ctx = prepare(
        _SPEC,
        problem,
        Y,
        X=X,
        on_invalid=on_invalid,
        checks=(
            require(mode in _MODES, f"mode must be one of {_MODES}, got {mode!r}"),
            one_of("engine", engine, ENGINE_NAMES),
            # Written as a positive comparison so NaN is rejected too:
            # ``epsilon > 0`` is False for NaN, while ``not epsilon <= 0``
            # was True for NaN and let it flow into log_K, where the
            # Sinkhorn loop exits at once (NaN > tol is False) and returns
            # NaN indices with zero diagnostics.
            require(epsilon > 0, f"epsilon must be > 0, got {epsilon}"),
            at_least("max_iter", max_iter, 1),
            require(tol is None or tol > 0, f"tol must be > 0, got {tol}"),
            # The bootstrap and the dummy baseline are the two consumers of
            # ``key``, so it fires before the data is touched, not after.
            *bootstrap_checks(n_bootstrap, ci_method, conf_level, key),
            positive_int("slice_chunk_size", slice_chunk_size),
            require(key is not None or not dummy, "key is required when dummy=True"),
        ),
        min_kept=_MIN_KEPT,
        # A constant slice leaves every conditional distribution equal to
        # the unconditional one, so the indices come out an exact 0, not
        # the NaN a variance ratio would give. That holds for the univariate
        # mode only. The joint modes score the whole cloud at once, so a
        # constant slice just adds nothing to the distance; they word their
        # own warning below.
        warn_zero_variance=mode not in _POINT_CLOUD_MODES,
        zero_variance_outcome="zero",
        engine=engine,
    )
    assert ctx.X is not None
    X, Y, invalid, rust, xp = ctx.X, ctx.Y, ctx.invalid, ctx.rust, ctx.xp
    if mode in _POINT_CLOUD_MODES and on_invalid != "skip":
        _warn_joint_zero_variance(
            Y,
            problem.output_names,
            stacklevel=_user_stacklevel(),
            zero_mask=None if rust is None else ctx.scan().zero_variance(),
        )

    if mode == "trajectory" and Y.ndim != 3:
        raise ValueError(
            "jaxgsa.optimal_transport: mode='trajectory' requires a 3-D (N, T, K) Y, "
            f"got ndim={Y.ndim}"
        )
    if mode in _POINT_CLOUD_MODES and not dummy:
        # The univariate mode reads a closed-form 1-D transport cost, but the
        # point-cloud modes solve an entropic problem, and that regularization
        # biases every index upward by an amount that does not vanish with N.
        # A parameter the model never reads still scores visibly above zero,
        # and nothing in the index array says which part of the value is bias.
        # `dummy=True` measures the floor on a synthetic independent column
        # and reports it as `ot_dummy`, with `above_dummy` holding the index
        # with the floor subtracted.
        warnings.warn(
            f"jaxgsa.optimal_transport: mode={mode!r} solves entropic transport, whose "
            "bias holds an irrelevant parameter's index above zero however large N is. "
            "Pass dummy=True (with a key) to measure that floor and read above_dummy, "
            "or read these indices against each other rather than against 0.",
            stacklevel=2,
            category=JaxgsaWarning,
        )
    N = X.shape[0]
    # n_classes applies to the continuous columns only. Categorical
    # columns always get one class per level, and so does the matched dummy
    # each of them is measured against (M4), so an all-categorical problem
    # has no consumer for the value even when it asks for a dummy floor.
    dims_levels = _categorical_dims(problem)
    cat_dims = [d for d, _ in dims_levels]
    cont_dims = [d for d in range(problem.n_params) if d not in set(cat_dims)]
    M = _resolve_n_classes(n_classes, N, needs_M=bool(cont_dims))
    if n_classes is not None and not cont_dims:
        warnings.warn(
            "jaxgsa.optimal_transport: n_classes is ignored because every parameter is "
            "categorical (one conditioning class per level, and each dummy floor "
            "matches its own parameter's level sizes)",
            stacklevel=2,
            category=JaxgsaWarning,
        )
    Y_3d = ctx.Y3
    _, T, K = Y_3d.shape

    dtype = jnp.result_type(Y_3d.dtype, jnp.float32)
    tol = _resolve_tol(tol, dtype)

    # The bootstrap and the dummy column are independent consumers of
    # randomness, so each gets its own child key rather than sharing one.
    # Both are optional, so a caller who asks for neither needs no key.
    # With the compiled engine they are integer seeds.
    split = split_key if rust is None else rust.split_seed
    key_boot: Any = None
    key_dummy: Any = None
    if key is not None:
        key_boot, key_dummy = split(key, 2)

    # Replicate 0 is the identity permutation (the original sample); the
    # remaining rows are the bootstrap resamples. Building them together
    # means the point estimate and its interval share one code path.
    identity = np.arange(N, dtype=np.int32)[None, :]
    if n_bootstrap > 0:
        assert key_boot is not None  # a missing key was refused above
        draw = draw_row_matrix if rust is None else rust.draw_rows
        all_idx = cpu.concatenate([identity, cpu.readable(draw(key_boot, n_bootstrap, N))])
    else:
        all_idx = identity

    # Build one partition layout per column group, shared with borgonovo.
    # Continuous columns share one equal-frequency rank layout, identical
    # for every replicate. Categorical columns get one class per level,
    # with sizes that vary per column and per bootstrap resample, so their
    # layout carries leading (R, Dc) axes. Grouping keeps the padded class
    # tensors rectangular without padding continuous classes up to a
    # categorical level size, or the other way round. Each group is
    # (cls_idx, counts); masks and quantile lookups are derived in-kernel
    # from the counts. plan_partition also returns plan.group_levels,
    # the declared level count per group in the same order, so a caller
    # never needs to rebuild it from cont_dims/cat_dims.
    t0 = _verbose.tic()
    # The class tensors are built per block of replicates (inside the memory
    # budget); blocking changes no value.
    plan = plan_partition(
        problem,
        X,
        all_idx,
        M,
        dims_levels,
        method="jaxgsa.optimal_transport.analyze",
        rust=rust,
    )
    group_levels = plan.group_levels
    col_order = plan.col_order

    # The dummy floors (M4) are synthetic parameters, each a random-membership
    # permutation baseline whose class structure matches the real parameter
    # it stands in for, because the finite-sample OT bias scales with class
    # size, not with the parameter itself. Continuous parameters share one
    # floor, built from the equal-frequency M-class layout every continuous
    # column already uses. Categorical parameters cannot share that floor: a
    # 3-level column's finite-sample bias is nothing like a 25-class
    # continuous column's, so each gets its own matched dummy, built from
    # that column's own observed level counts. Each dummy is one more
    # partition group of one parameter, so they run through the identical
    # estimator, on the original sample only, because the baseline needs no
    # bootstrap interval.
    dummy_groups: list[tuple[Array, Array]] = []
    dummy_levels: list[list[int] | None] = []
    if dummy:
        assert key_dummy is not None  # a missing key was refused above
        dummy_keys = split(key_dummy, 1 + len(cat_dims))
        if cont_dims:
            take_np, sizes_np = _class_layout(N, M)
            if rust is None:
                dummy_col = jax.random.permutation(dummy_keys[0], N)[:, None]
                dummy_cls_idx = _build_class_indices(dummy_col, identity, jnp.asarray(take_np))
            else:
                dummy_col = rust.draw_rows(dummy_keys[0], 1, N, shuffled=True).T
                dummy_cls_idx, _ = rust.classes(dummy_col, identity, M)
            # (1, 1, M, P) and (1, 1, M)
            dummy_groups.append((dummy_cls_idx, xp.asarray(sizes_np)[None, None, :]))
            dummy_levels.append(None)
        if cat_dims:
            # The plan keeps the level counts of replicate 0, which give each real column's
            # own observed, non-empty level sizes to match.
            if plan.cat_counts0 is None:
                raise RuntimeError(
                    "jaxgsa.optimal_transport: categorical level counts are missing."
                )
            cat_counts0 = plan.cat_counts0  # (Dc, M)
            for j, key_j in enumerate(dummy_keys[1:]):
                sizes_j = cat_counts0[j]
                sizes_j = sizes_j[sizes_j > 0]
                dummy_groups.append(_matched_dummy_group(key_j, N, sizes_j, rust))
                dummy_levels.append([len(sizes_j)])

    # `_run` maps replicate indices and partition-layout groups to
    # (ot, advective, diffusive, degenerate) arrays with the parameter axis
    # last, in group order, plus a Sinkhorn convergence count (0 in
    # "univariate" mode, which needs no solver) and the number of solves.
    if mode != "univariate":
        P_est = max(
            [-(-N // M)] * bool(cont_dims) + [plan._cat_pad] * bool(cat_dims),
            default=1,
        )
        _warn_joint_memory(N, P_est, dtype, M, stacklevel=2)

    slice_widths: list[int] = []

    def _run(
        idx: Any,
        run_groups: list[Any],
        run_levels: list[list[int] | None],
    ) -> tuple[Any, Any, Any, Any, Any, int]:
        if rust is not None and mode == "univariate":
            if verbose and not slice_widths:
                slice_widths.append(_compiled.univariate_slice_width(Y_3d, slice_chunk_size))
            found = _compiled.univariate(ctx, idx, run_groups, slice_chunk_size)
            return *found, 0, 0
        if rust is not None:
            return _compiled.joint(
                ctx,
                idx,
                run_groups,
                run_levels,
                mode=mode,
                standardize_outputs=standardize_outputs,
                epsilon=epsilon,
                max_iter=max_iter,
                tol=tol,
            )
        if mode == "univariate":
            if verbose and not slice_widths:
                # The width the first (real) run resolves, for the summary.
                slice_widths.append(
                    _univariate_slice_width(Y_3d, run_groups, run_levels, slice_chunk_size)[0]
                )
            ot, adv, diff, degen = _run_univariate(
                Y_3d, idx, run_groups, run_levels, None, slice_chunk_size
            )
            return ot, adv, diff, degen, jnp.zeros((), jnp.int32), 0
        return _run_joint(
            Y_3d,
            mode,
            standardize_outputs,
            idx,
            run_groups,
            run_levels,
            None,
            jnp.asarray(epsilon, dtype),
            jnp.asarray(max_iter, jnp.int32),
            jnp.asarray(tol, dtype),
        )

    def _restore(arr: Array) -> Array:
        return arr if col_order is None else arr[..., col_order]

    # Without a bootstrap the real run is the original sample alone, so the
    # dummy groups join it as extra parameters and share its per-column work
    # (the sorts, the moments). With a bootstrap they run once, together,
    # on the original sample.
    fold_dummy = bool(dummy_groups) and n_bootstrap == 0
    D_real = problem.n_params
    n_bad_parts: list[Array] = []
    n_solves_parts: list[int] = []
    block_outs: list[tuple[Array, Array, Array, Array]] = []
    dummy_ot: Array | None = None
    for idx_block, groups_block in replicate_blocks(plan):
        if fold_dummy and dummy_ot is None:
            ot_b, adv_b, diff_b, degen_b, n_bad_b, solves_b = _run(
                idx_block, groups_block + dummy_groups, group_levels + dummy_levels
            )
            dummy_ot = ot_b[0][..., D_real:]
            ot_b, adv_b, diff_b = (arr[..., :D_real] for arr in (ot_b, adv_b, diff_b))
        else:
            ot_b, adv_b, diff_b, degen_b, n_bad_b, solves_b = _run(
                idx_block, groups_block, group_levels
            )
        block_outs.append((_restore(ot_b), _restore(adv_b), _restore(diff_b), degen_b))
        n_bad_parts.append(n_bad_b)
        n_solves_parts.append(solves_b)
        del groups_block  # free this block's class tensors before the next
    ot_all, adv_all, diff_all, degen_all = (
        cpu.concatenate([cpu.readable(a) for a in parts]) for parts in zip(*block_outs)
    )

    ot_dummy: Array | None = None
    if dummy_groups:
        if dummy_ot is None:
            ot_d, _, _, _, n_bad_d, solves_d = _run(identity, dummy_groups, dummy_levels)
            n_bad_parts.append(n_bad_d)
            n_solves_parts.append(solves_d)
            dummy_ot = ot_d[0]
        # One floor per synthetic group: the continuous floor (if any) first,
        # shared by every continuous parameter, then one per categorical
        # parameter, which is the group order the real parameters come in.
        n_cont_dummy = 1 if cont_dims else 0
        dummy_vals = [dummy_ot[..., 0]] * len(cont_dims) + [
            dummy_ot[..., n_cont_dummy + j] for j in range(len(cat_dims))
        ]
        ot_dummy = _restore(xp.stack(dummy_vals, axis=-1))  # (..., D)

    # n_solves_parts is plain Python ints (0 in "univariate" mode, which
    # needs no solver), so this check costs no host sync; only the joint
    # modes ever pay for the one host sync int(sum(n_bad_parts)) below.
    n_solves = sum(n_solves_parts)
    if n_solves:
        # One host sync for the whole analysis. The solver itself never
        # raises, because exceptions cannot cross a traced while_loop.
        n_bad = int(sum(n_bad_parts))
        if n_bad:
            warnings.warn(
                f"jaxgsa.optimal_transport: {n_bad} of {n_solves} Sinkhorn solves did not reach "
                f"tol={tol:g} (max_iter={max_iter}); results use the last iterate. "
                "Consider raising max_iter or epsilon, loosening tol, or enabling jax "
                "x64. In float32 a solve can also stop before max_iter, when its "
                "residual makes no more progress near the rounding limit",
                stacklevel=2,
                category=JaxgsaWarning,
            )

    # Squeeze the point estimates (and the dummy floor) to the caller's own
    # rank before building the interval, so interval()'s ci.replicates comes
    # back already at that layout and needs no second pass.
    hats_raw = {"ot": ot_all[0], "advective": adv_all[0], "diffusive": diff_all[0]}
    hats = (
        {name: ctx.squeeze(val) for name, val in hats_raw.items()}
        if mode == "univariate"
        else hats_raw
    )
    if mode == "univariate" and ot_dummy is not None:
        ot_dummy = ctx.squeeze(ot_dummy)

    confs: dict[str, Array | None] = dict.fromkeys(hats, None)
    ci_info: CIInfo | None = None
    if n_bootstrap > 0:
        on_host = isinstance(ot_all, np.ndarray)
        replicates = _compiled.boot_replicates if on_host else _boot_replicates
        raw_draws = {
            "ot": replicates(ot_all, hats_raw["ot"], degen_all),
            "advective": replicates(adv_all, hats_raw["advective"], degen_all),
            "diffusive": replicates(diff_all, hats_raw["diffusive"], degen_all),
        }
        draws = (
            {name: ctx.squeeze(d) for name, d in raw_draws.items()}
            if mode == "univariate"
            else raw_draws
        )
        endpoints, ci_info = ctx.interval(
            hats,
            draws,
            level=conf_level,
            method=ci_method,
            n_bootstrap=n_bootstrap,
            keep_replicates=keep_replicates,
            shift_draws=True,
        )
        confs.update(endpoints)

    # Given-data first-order Sobol index. The advective numerator is exactly
    # Var(E[Y|X_i]) in the population (ddof=0) convention, but the OT
    # normalizer V = 2 * Var(Y) uses ddof=1. Rescaling by N / (N - 1) puts
    # both variances on ddof=0, which is jaxgsa.borgonovo's S1 convention, so
    # the identity "advective = S1 / 2" holds with no ddof caveat. Every
    # bootstrap resample also has N rows, so the same constant rescales the
    # interval exactly.
    ddof_scale = _s1_scale(N)
    S1 = ddof_scale * hats["advective"]
    S1_conf = None if confs["advective"] is None else ddof_scale * confs["advective"]

    # The part of the total index that clears the irrelevance floor. The
    # clamp only absorbs sampling noise: an irrelevant parameter's ot
    # fluctuates around the floor, and a negative excess reads as influence.
    # ot_dummy already carries its own trailing parameter axis (M4: each
    # categorical column's floor is matched to its own class structure),
    # so no broadcast is inserted here.
    above_dummy: Array | None = None
    if ot_dummy is not None:
        above_dummy = xp.maximum(hats["ot"] - ot_dummy, 0.0)

    def _device(arr: Any) -> Any:
        return None if arr is None else ctx.to_device(arr)

    result = OTResult(
        ot=_device(hats["ot"]),
        ot_conf=_device(confs["ot"]),
        advective=_device(hats["advective"]),
        advective_conf=_device(confs["advective"]),
        diffusive=_device(hats["diffusive"]),
        diffusive_conf=_device(confs["diffusive"]),
        S1=_device(S1),
        S1_conf=_device(S1_conf),
        above_dummy=_device(above_dummy),
        ot_dummy=_device(ot_dummy),
        mode=mode,
        problem=problem,
        invalid=invalid,
        ci=ci_info,
        engine=engine,
    )

    if verbose:
        elapsed = _verbose.stop(t0, result.ot)
        if slice_widths:
            origin = (
                "user-set" if slice_chunk_size is not None else "resolved from the memory budget"
            )
            chunking = f"slice_chunk_size: {slice_widths[0]} ({origin})"
        else:
            chunking = f"slice_chunk_size: not used in the {mode!r} mode"
        _verbose.analysis_summary(
            method="jaxgsa.optimal_transport.analyze",
            problem=problem,
            n_runs=N,
            T=T,
            K=K,
            invalid=invalid,
            timings=[("estimator (includes compile on the first call)", elapsed)],
            notes=[
                *([f"engine: {engine}"] if engine != "jax" else []),
                f"mode: {mode}",
                f"epsilon: {epsilon}",
                chunking,
            ],
            index_name="ot",
            values=result.ot,
            conf=result.ot_conf,
        )
    return result


def indices(
    problem: Problem,
    X: Array,
    Y: Array,
    *,
    mode: Literal["univariate", "multivariate", "trajectory"] = "univariate",
    n_classes: int | None = None,
    standardize_outputs: bool = True,
    epsilon: float = 0.03,
    max_iter: int = 2000,
    tol: float | None = None,
    slice_chunk_size: int | None = None,
) -> OTIndices:
    """Compute optimal-transport indices as plain arrays, with no diagnostics.

    This is the transformable core of :func:`analyze`. It runs the same
    kernels on the same data and returns the same numbers, but it does
    nothing else: no non-finite check, no zero-variance warning, no
    Sinkhorn convergence warning, no ``dummy`` baseline, no
    :class:`jaxgsa.optimal_transport.OTResult`, and no read of any array
    value on the host. So it composes with ``jax.jit``, ``jax.vmap``,
    ``jax.grad`` and ``jax.jacrev``, which :func:`analyze` cannot, because
    a policy decision needs a concrete value and a tracer has none.

    Use :func:`analyze` for ordinary analysis. Nothing here checks the
    outputs, so a single NaN silently turns every index into NaN, and a
    Sinkhorn solve that never converged is reported as if it had.

    ``mode`` stays a branch here, because it is a Python string and so is
    static at trace time: one mode is traced per concrete value, exactly as
    ``analyze`` compiles one. The point-cloud modes go through the
    entropic solver, whose stopping rule is a ``while_loop`` on the
    marginal residual. The derivative does not go through that loop. It
    comes from the implicit function theorem at the solver's fixed point,
    so reverse mode (``jax.grad``, ``jax.jacrev``) and forward mode both
    work. The derivative is that of the converged solution: if a solve
    stops at ``max_iter`` before it reaches ``tol``, the derivative is as
    unreliable as the value. Second derivatives work too: Hessian-vector
    products (``grad`` of ``grad``, ``jacfwd`` of ``grad``) match finite
    differences to about 1e-8 for converged solves.

    With a small ``epsilon`` (about 1e-3 or less), the solve can stop early on
    data with far outliers. Then the value and the gradient are both
    unreliable. Raise ``max_iter``, use a larger ``epsilon``, or enable
    x64. In float32 the solve can also stop early on smooth data. In the
    tested cases the indices still agreed with float64 to 1e-5.

    Index values are bitwise stable for :func:`analyze` and for an eager call
    of this function. Under your own outer ``jax.jit`` they can differ in the
    last float32 bits (XLA fuses the operations differently), by up to about
    5e-6 relative.

    There is no ``n_bootstrap``, no ``key`` and no ``dummy``. All three are
    policy: the bootstrap and the dummy baseline draw randomness and return
    a spread rather than an estimate, and both are diagnostics layered on
    the same point estimate this returns.

    Continuous parameters only. A categorical parameter's conditioning
    classes are one class per observed level, and both their number and
    their padded width are read off the data on the host, so that layout
    cannot be built from a tracer. :func:`analyze` handles categorical
    parameters.

    Tier T4 (behavioural contract): the returned arrays must equal the
    ``ot``, ``advective`` and ``diffusive`` fields of ``analyze``'s result
    on clean outputs, and the function must survive ``jit``, ``vmap`` and
    ``jit(jacrev(...))``. Checked in ``tests/test_optimal_transport.py``.

    Args:
        problem: Problem definition with D continuous parameters.
        X: Parameter sample matrix, shape ``(N, D)``.
        Y: Model output, shape ``(N,)``, ``(N, K)``, or ``(N, T, K)``.
        mode: Output treatment, as in :func:`analyze`.
        n_classes: Number of equal-frequency conditioning classes.
            ``None`` selects ``min(25, N // 2)``, which reads ``N`` only, so
            it stays static under a trace.
        standardize_outputs: Joint modes only. Divide each output column by its
            standard deviation before building the transport cost, as in
            :func:`analyze`. It is arithmetic over the sample axis, not
            policy, so it stays traceable.
        epsilon: Joint modes only. Entropic regularization strength,
            relative to ``V``, as in :func:`analyze`.
        max_iter: Joint modes only. Iteration cap per solve. Sinkhorn updates
            and Newton steps both count. In a class of more than 1024
            samples each kind has its own count, up to ``max_iter``.
        tol: Joint modes only. Marginal stopping tolerance. ``None``
            selects ``1e-9`` in float64 and ``1e-6`` in float32. In
            float32 the residual can floor a little above ``1e-6`` for a
            large cloud without the cost being wrong, as in
            :func:`analyze`.
        slice_chunk_size: ``"univariate"`` mode only. Output columns per
            kernel call, as in :func:`analyze`.

    Returns:
        An :class:`OTIndices` named tuple ``(ot, advective, diffusive, S1)``,
        so unpacking the first three fields still works. In ``"univariate"`` mode the shapes
        are those of the caller's ``Y``: ``(D,)`` for a 1-D ``Y``,
        ``(K, D)`` for 2-D, ``(T, K, D)`` for 3-D. ``"multivariate"``
        returns ``(D,)`` and ``"trajectory"`` returns ``(K, D)``. The shapes
        are those ``analyze`` reports.

    Raises:
        ValueError: If ``X`` is not ``(N, D)`` for the problem's ``D``; if
            ``Y`` is not 1-D, 2-D or 3-D, or its row count does not match
            ``X``; if ``mode`` is unknown; if ``mode="trajectory"`` is used
            with a non-3-D ``Y``; if ``n_classes`` is not in
            ``[2, N // 2]``; if ``epsilon <= 0``, ``max_iter < 1`` or
            ``tol <= 0``; if ``slice_chunk_size`` is below 1; or if any
            parameter is categorical.
    """
    check_scalars(
        (
            require(mode in _MODES, f"mode must be one of {_MODES}, got {mode!r}"),
            # Written as a positive comparison so NaN is rejected too:
            # ``epsilon > 0`` is False for NaN, while ``not epsilon <= 0``
            # was True for NaN and let it flow into log_K, where the
            # Sinkhorn loop exits at once (NaN > tol is False) and returns
            # NaN indices with zero diagnostics.
            require(epsilon > 0, f"epsilon must be > 0, got {epsilon}"),
            at_least("max_iter", max_iter, 1),
            require(tol is None or tol > 0, f"tol must be > 0, got {tol}"),
            positive_int("slice_chunk_size", slice_chunk_size),
        ),
        method="jaxgsa.optimal_transport.indices",
    )
    X = validate_inputs(problem, X)
    Y = _validate_output(Y, int(X.shape[0]), problem)
    if mode == "trajectory" and Y.ndim != 3:
        raise ValueError(
            "jaxgsa.optimal_transport: mode='trajectory' requires a 3-D (N, T, K) Y, "
            f"got ndim={Y.ndim}"
        )
    dims_levels = _categorical_dims(problem)
    if dims_levels:
        names = ", ".join(repr(problem.names[d]) for d, _ in dims_levels)
        raise ValueError(
            "jaxgsa.optimal_transport: indices supports continuous parameters "
            f"only, but {names} is categorical. A categorical parameter "
            "conditions on one class per observed level, and both the class "
            "count and the padded class width are read off the sample on the "
            "host, so the layout cannot be built from a tracer. Use "
            "jaxgsa.optimal_transport.analyze instead; it supports "
            "categorical parameters and is not traceable for this reason."
        )

    N = X.shape[0]
    M = _resolve_n_classes(n_classes, N, needs_M=True)

    Y_3d, layout = _prepare_Y(Y)
    _, T, K = Y_3d.shape
    dtype = jnp.result_type(Y_3d.dtype, jnp.float32)

    # One replicate, the identity permutation: the original sample. The
    # bootstrap axis exists only for the interval, which is policy.
    all_idx = jnp.arange(N, dtype=jnp.int32)[None, :]
    # Every parameter is continuous here (categorical is refused above), so
    # this always returns exactly one group carrying no level list.
    groups, group_levels, col_order = build_partition_groups(
        problem, X, all_idx, M, dims_levels, method="jaxgsa.optimal_transport.indices"
    )

    if mode == "univariate":
        ot, adv, diff, _ = _run_univariate(
            Y_3d,
            all_idx,
            groups,
            group_levels,
            col_order,
            slice_chunk_size,
        )
        return OTIndices(
            ot=layout.squeeze(ot[0]),
            advective=layout.squeeze(adv[0]),
            diffusive=layout.squeeze(diff[0]),
            S1=layout.squeeze(_s1_from_advective(adv[0], N)),
        )

    tol_v = _resolve_tol(tol, dtype)
    ot, adv, diff, _, _, _ = _run_joint(
        Y_3d,
        mode,
        standardize_outputs,
        all_idx,
        groups,
        group_levels,
        col_order,
        jnp.asarray(epsilon, dtype),
        jnp.asarray(max_iter, jnp.int32),
        jnp.asarray(tol_v, dtype),
    )
    return OTIndices(
        ot=ot[0], advective=adv[0], diffusive=diff[0], S1=_s1_from_advective(adv[0], N)
    )
