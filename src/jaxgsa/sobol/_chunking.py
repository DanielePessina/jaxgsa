"""Chunk sizing and ragged-chunk padding for the Sobol slice loops.

Both the point-estimate path and the bootstrap path walk the flattened
``T*K`` output slices in chunks and call one jitted kernel per chunk. The two
helpers here are what keeps that loop honest.

**One compilation, not two.** A jitted kernel is traced per input shape, so a
trailing chunk narrower than the rest compiles the same kernel a second time.
The fix is to pad the trailing chunk back to the full width and slice the
answer back to the rows that were asked for. Every slice is independent of
every other under ``vmap``, so the padded lanes cannot reach the real ones and
the sliced answer is bit-for-bit the unpadded one. See ``efast/_analyze.py``,
``morris/_analyze.py`` and ``dgsm/_core.py`` for the same pattern.

**Widths from the budget, not constants.** ``slice_chunk_size=None`` means
"derive one from :func:`jaxgsa._core.batching.get_memory_budget`", which needs
a model of what one slice actually costs. :func:`slice_elements` is that
model and both paths share it: the gathered A, B and AB (and BA) arrays, plus
two live working copies. Second order used to be quadratic in ``D``
because every second-order estimator formed an ``(N, D, D)`` outer product;
since ``_estimators.second_order_kernel`` writes the cross-moment as an
explicit matrix product (``BA.T @ AB``), that term no longer materialises and
the per-slice cost is linear in ``D`` for both orders.

The bootstrap has its own model, :func:`resolve_bootstrap_widths`. Its kernel
gathers no copy of the data per resample, so its slice width does not shrink
with ``R``. It chooses the slice width and the resample width together.

The budget is a transient working-set estimate. Resident input arrays
and already assembled results are not included, so it is a sizing aid
rather than a hard process-memory cap.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from jaxgsa._core.batching import balanced_width, get_memory_budget
from jaxgsa.sobol._estimators import moment_feature_copies, moment_width

# A chunk holds its inputs plus about two working copies of them at its peak:
# the standardized columns inside the front half, then the centred products
# and reduction temporaries inside the estimator. So the input term of the
# per-slice estimate carries a factor of three. With a factor of two the
# measured transient ran about 1.3-1.4x over the budget (D=8, N=4096, 1000
# and 5000 slices, float32 and float64, 2026-10-25).
_POINT_LIVE_COPIES = 3

# The slice width of a bootstrap chunk leaves room for at least this many
# resamples per device call. Every slice chunk draws all R resamples again, so
# a wide slice chunk is cheaper. Every device call builds the feature matrix
# again, so a wide resample chunk is cheaper too. At 128 the features are a
# small part of a call: D=8, N=8192, 96 slices, 512 resamples took 3.7 s at 4
# resamples per call, 0.35 s at 64, 0.24 s at 128 and 0.16 s at 512.
_MIN_RESAMPLES_PER_CALL = 128

# Bytes per row that one resample draw needs besides its count: the int32 row
# index (4) and the transient inside randint (about 6x that, jax 0.11).
_DRAW_BYTES_PER_ROW = 28

# Copies of the finished draws of one slice chunk that are alive together:
# the per-call parts, their concatenation, the copy with the resample axis
# first, and the sorted copy of the quantile step.
_DRAW_LIVE_COPIES = 4


def pad_slice_axis(a: Array, width: int) -> Array:
    """Zero-pad the leading slice axis of ``a`` up to ``width`` entries.

    Args:
        a: Array whose leading axis indexes output slices.
        width: Target length of the leading axis. Must be at least
            ``a.shape[0]``.

    Returns:
        ``a`` unchanged when it is already ``width`` long, otherwise ``a``
        with zero-filled slices appended. The dtype is preserved, so the
        padded call traces at the same shape *and* the same dtype as a full
        chunk and reuses its compilation.
    """
    n_slices = a.shape[0]
    if n_slices == width:
        return a
    pad = jnp.zeros((width - n_slices, *a.shape[1:]), dtype=a.dtype)
    return jnp.concatenate([a, pad], axis=0)


def _explicit_width(slice_chunk_size: int, n_slices: int) -> int:
    """Return the caller's slice width, capped at the number of slices."""
    if slice_chunk_size < 1:
        raise ValueError(f"slice_chunk_size must be >= 1, got {slice_chunk_size}")
    return min(slice_chunk_size, n_slices)


def resolve_point_chunk_size(
    slice_chunk_size: int | None,
    n_slices: int,
    base_n: int,
    D: int,
    calc_second_order: bool,
    itemsize: int,
) -> int:
    """Resolve how many output slices one point-estimate call may carry.

    An explicit value is an upper bound the caller chose and is honoured as
    given, capped at the number of slices there are. ``None`` derives a width
    from the active memory budget and the kernel's real working set.

    One slice of the working set is the gathered outputs, ``base_n * (D + 2)``
    elements, plus the estimator's own intermediates. See
    :func:`slice_elements` for what that comes to, and why second order is
    not merely twice first order.

    Args:
        slice_chunk_size: Caller's cap on slices per chunk, honoured as
            given, or ``None`` to derive one from
            :func:`jaxgsa._core.batching.get_memory_budget`. The memory
            budget only sizes the ``None`` default; it never overrides an
            explicit choice.
        n_slices: Total number of flattened (T, K) output slices.
        base_n: N, the number of base samples.
        D: Number of input parameters.
        calc_second_order: Whether the design carries the BA blocks.
        itemsize: Bytes per element of the output dtype.

    Returns:
        A chunk width in ``[1, n_slices]``.

    Raises:
        ValueError: If ``slice_chunk_size`` is given and is below 1.
    """
    if slice_chunk_size is not None:
        return _explicit_width(slice_chunk_size, n_slices)
    bytes_per_slice = slice_elements(base_n, D, calc_second_order) * itemsize
    budget = max(1, get_memory_budget() // max(bytes_per_slice, 1))
    # Even chunks: a ragged last chunk is padded back to full width.
    return balanced_width(n_slices, max(1, min(n_slices, budget)))


def resolve_bootstrap_widths(
    slice_chunk_size: int | None,
    n_slices: int,
    n_bootstrap: int,
    base_n: int,
    D: int,
    calc_second_order: bool,
    itemsize: int,
    estimator: str,
) -> tuple[int, int]:
    """Resolve the output slices and the resamples one bootstrap call may carry.

    The two widths share one budget. What the kernel holds, in elements:

    * per slice, for any number of resamples: the A, B, AB (and BA) blocks,
      the ``(N, P)`` feature matrix, and the finished draws of all ``R``
      resamples;
    * per resample, shared by the slices: the row draw and the count row;
    * per slice and resample: a row of weighted sums and the indices;
    * per slice, with second order: the intermediate of the three-operand
      product ``counts, BA, AB``. XLA contracts the smaller pair first, so it
      is ``(N, D)`` per resample up to ``D`` resamples and one ``(N, D, D)``
      array above that.

    The slice width is the widest that leaves room for
    ``_MIN_RESAMPLES_PER_CALL`` resamples (or all ``R``, if fewer). The
    resample width then takes what is left of the budget.

    Args:
        slice_chunk_size: Caller's cap on slices per chunk, honoured as
            given, or ``None`` to derive one from the memory budget.
        n_slices: Total number of flattened (T, K) output slices.
        n_bootstrap: Total number of bootstrap resamples, ``R``.
        base_n: Number of base sample evaluations, ``N``.
        D: Number of input parameters.
        calc_second_order: Whether the design carries the BA blocks.
        itemsize: Bytes per output element.
        estimator: The estimator name. It sets the number of feature columns,
            see :func:`jaxgsa.sobol._estimators.moment_width`.

    Returns:
        ``(slice_width, resample_width)``, in ``[1, n_slices]`` and
        ``[1, n_bootstrap]``.

    Raises:
        ValueError: If ``slice_chunk_size`` is given and is below 1.
    """
    budget = get_memory_budget()
    n_features = moment_width(estimator, calc_second_order, base_n, D)
    n_indices = 2 * D + (D * D if calc_second_order else 0)
    blocks = base_n * (2 * D + 2 if calc_second_order else D + 2)
    features = base_n * n_features * moment_feature_copies(estimator)
    draws = n_bootstrap * n_indices * _DRAW_LIVE_COPIES
    slice_bytes = (blocks + features + draws) * itemsize
    resample_bytes = base_n * (_DRAW_BYTES_PER_ROW + itemsize)
    pair_bytes = (n_features + n_indices) * itemsize
    cross_bytes = base_n * D * itemsize if calc_second_order else 0

    if slice_chunk_size is not None:
        cs = _explicit_width(slice_chunk_size, n_slices)
    else:
        rs = min(n_bootstrap, _MIN_RESAMPLES_PER_CALL)
        per_slice = slice_bytes + rs * pair_bytes + min(rs, D) * cross_bytes
        fit = (budget - rs * resample_bytes) // per_slice
        # Even chunks: a ragged last chunk is padded back to full width.
        cs = balanced_width(n_slices, max(1, min(n_slices, fit)))

    # When the slices alone fill the budget, a narrow resample width saves
    # little memory and rebuilds the features on every call. So the resamples
    # always get at least an eighth of what the slices hold.
    left = max(budget - cs * slice_bytes, cs * slice_bytes // 8)
    per_resample = resample_bytes + cs * pair_bytes
    if left >= D * (per_resample + cs * cross_bytes):
        rs = (left - D * cs * cross_bytes) // per_resample
    else:
        rs = left // (per_resample + cs * cross_bytes)
    return cs, balanced_width(n_bootstrap, max(1, min(n_bootstrap, rs)))


def slice_elements(base_n: int, D: int, calc_second_order: bool) -> int:
    """Estimate the live element count of one slice of estimator work.

    Both orders are linear in ``D``. The gathered A, B, AB (and BA for second
    order) are ``base_n * (D + 2)`` or ``base_n * (2D + 2)`` elements, and a
    chunk holds about two working copies of them alive at its peak, hence the
    factor ``_POINT_LIVE_COPIES``.

    This used to be quadratic in ``D`` for second order, because the
    joint-variance matrix was formed as an ``(N, D, D)`` outer product
    (``BA[:, :, None] * AB[:, None, :]``) that existed in full before the
    reduction collapsed it to ``(D, D)``. The kernel now writes the same
    quantity as ``BA.T @ AB``, a GEMM that accumulates inside the matmul
    kernel, so no ``(N, D, D)`` intermediate is materialised and second order
    costs no more transient than first order plus its larger input set. The
    output of one slice is at most a ``(D, D)`` matrix, negligible next to
    the inputs.

    The estimate counts the inputs three times, which matches the measured
    peak of a chunk. It counts no XLA scheduling slack.

    Args:
        base_n: N, the number of base samples.
        D: Number of input parameters.
        calc_second_order: Whether the design carries the BA blocks, which
            adds the ``(N, D)`` BA array to the input set.

    Returns:
        Live elements for one slice.
    """
    inputs = base_n * (2 * D + 2 if calc_second_order else D + 2)
    return _POINT_LIVE_COPIES * inputs
