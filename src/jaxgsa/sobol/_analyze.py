"""Main Sobol sensitivity analysis computation using JAX.

This module implements the Saltelli sampling-based Sobol variance
decomposition. It splits the model outputs Y into the base matrices A and B
and their cross-matrices AB (plus BA for second order). It then computes
first-order (S1), total-order (ST), and optionally second-order (S2) Sobol
indices.

The estimator formulas live in :mod:`jaxgsa.sobol._estimators`, one function
per named ``estimator=``. This module reaches them through exactly one seam,
``_indices_from_expanded``. ``analyze`` runs the host-side diagnostics and
wraps that seam in a result object; ``indices`` calls it with nothing around
it, so it stays traceable by ``jit``, ``vmap`` and ``jacrev``. The bootstrap
path standardizes the outputs once, with the full-sample centre and scale,
then resamples base points and runs the same named estimator on them. A
draw that takes every base point once is the point estimate. A draw is not
``analyze`` re-run on the resample: ``mauntz-kucherenko`` and ``S2`` are not
shift invariant, so re-centring would change them.

Array shape conventions used throughout:
    N: number of base Sobol samples (base_n after cleaning)
    D: number of input parameters
    T: number of time steps (singleton-squeezed when absent)
    K: number of output variables (singleton-squeezed when absent)
    R: number of bootstrap resamples
    step: rows per Saltelli group, 2D+2 (second order) or D+2 (first only)
"""

import dataclasses
import math
import warnings
from functools import lru_cache, partial
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array

from jaxgsa._core import cpu
from jaxgsa._core import moments as _moments
from jaxgsa._core import verbose as _verbose
from jaxgsa._core.bootstrap import (
    ci_array,
    count_dropped_draws,
    resample_keys,
    warn_dropped_draws,
)
from jaxgsa._core.engines import ENGINE_NAMES
from jaxgsa._core.entry import (
    bootstrap_checks,
    check_scalars,
    one_of,
    positive_int,
    prepare,
    require,
)
from jaxgsa._core.fit_quality import PACKAGE_DIR
from jaxgsa._core.host import Columns, resolve_key
from jaxgsa._core.invalid import InvalidReport, OnInvalid, _unit_of_row_for_policy
from jaxgsa._core.irregular import (
    IrregularResult,
    IrregularY,
    _fwd_kwargs,
    _is_irregular_y,
    analyze_irregular,
)
from jaxgsa._core.result import CIInfo
from jaxgsa._core.sampling import require_design
from jaxgsa._core.validation import (
    YLayout,
    _join_capped,
    _layout_of,
    _slice_labels,
    _standardize_outputs,
    _validate_output,
    to_device,
)
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.sobol._bootstrap import (
    _bootstrap_indices,
    _count_near_constant,
    _needs_exact_test,
    _resample_kernel,
)
from jaxgsa.sobol._chunking import (
    pad_slice_axis,
    resolve_bootstrap_widths,
    resolve_point_chunk_size,
)
from jaxgsa.sobol._estimators import (
    DEFAULT_ESTIMATOR,
    ESTIMATORS,
    LARGE_INDEX,
    NEAR_CONSTANT_RATIO,
    Estimator,
    check_exact_count,
    constant_draw_tolerance,
    first_total_kernel,
    requires_second_order_design,
    second_order_kernel,
)
from jaxgsa.sobol._result import SobolResult
from jaxgsa.sobol._sampling import SobolSamples, _saltelli_step

# Keyword-only parameters the irregular engine forwards unchanged to the
# per-channel recursive analyze() calls. verbose is excluded:
# the engine owns it.
_IRREGULAR_KWARGS = (
    "engine",
    "estimator",
    "n_bootstrap",
    "conf_level",
    "ci_method",
    "key",
    "slice_chunk_size",
    "on_invalid",
    "keep_replicates",
)

# ---------------------------------------------------------------------------
# Cached JIT kernels
# ---------------------------------------------------------------------------


# lru_cache ensures each (calc_second_order, estimator) variant is JIT-compiled
# exactly once across the process lifetime, avoiding repeated tracing overhead.


@lru_cache(maxsize=None)
def _get_scalar_kernel(calc_second_order: bool, estimator: str):
    """Cache JIT-compiled fused kernels for the scalar (T*K=1) path."""
    if calc_second_order:
        return jax.jit(second_order_kernel(estimator))
    return jax.jit(first_total_kernel(estimator))


@lru_cache(maxsize=None)
def _get_batched_kernel(calc_second_order: bool, estimator: str):
    """Cache JIT-compiled batched kernels for the multi-output path."""
    # vmap over axis 0 maps fused kernels across T*K output slices in parallel
    if calc_second_order:
        return jax.jit(jax.vmap(second_order_kernel(estimator), in_axes=(0, 0, 0, 0)))
    return jax.jit(jax.vmap(first_total_kernel(estimator), in_axes=(0, 0, 0)))


@lru_cache(maxsize=None)
def _get_fused_scalar_indices(D: int, calc_second_order: bool, estimator: str):
    """Build the one-executable take + standardize + split + flatten + kernel.

    The expansion gather is fused into the scalar front half when the
    non-finite check was skipped (``on_invalid='skip'``, see
    :func:`jaxgsa._core.entry.prepare`): the expanded array is then read by
    nothing but the estimator, so materialising it as an eager pass wastes a
    write and a read of the whole array. Measured ~2.2x faster than the
    eager pipeline on a million-row ishigami scalar analysis. The fused
    graph takes the unique-row outputs and the design's expansion map, both
    plain arrays, so the take stays traceable.

    Only the scalar layout (``T * K == 1``) uses this. Wide layouts run
    slower fused (measured ~20% worse at 32 slices: the memory planner
    composes the big gather worse than the eager dispatch), so they expand
    eagerly instead.

    Args:
        D: Number of input parameters.
        calc_second_order: Whether the layout includes the BA blocks.
        estimator: Which named estimator pair to use.

    Returns:
        A jitted function of ``(Y_raw, index_map)`` returning the raw
        ``(S1, ST, S2)`` tuples in the pre-squeezed ``(1, 1, ...)`` shapes.
    """

    def fn(Y_raw: Array, index_map: Array) -> tuple[Array, Array, Array | None]:
        Y3 = jnp.take(Y_raw, index_map, axis=0).reshape(-1, 1, 1)
        # A constant output needs no guard of its own here. Every estimator
        # tests its own denominator for an exact zero with equality
        # comparisons, which stay exact when XLA fuses the standardization
        # into the estimator (see jaxgsa.sobol._estimators). A guard on all
        # rows used to stand here, and it missed outputs whose A and B rows
        # are all one value while some AB rows differ.
        return _point_indices_3d(
            _SeparatedSlices(Y3, D, calc_second_order),
            T=1,
            K=1,
            D=D,
            is_scalar=True,
            slice_chunk_size=1,
            estimator=estimator,
        )

    return jax.jit(fn)


def _separate_output_values(
    Y: Array, D: int, calc_second_order: bool
) -> tuple[Array, Array, Array | None, Array]:
    """Standardize the outputs, then de-interleave them into A, AB, BA, B.

    The standardization is ``(Y - mean) / std`` over the sample axis, one mean
    and one standard deviation per output slice, and it is not optional. The
    Sobol'-Mauntz first-order estimator and every second-order estimator are
    uncentred products, so a non-zero output mean adds an error term
    proportional to that mean: on Ishigami at ``N = 4096`` an offset of 1e4
    turns S1 into ``[6.26, 0.434, 1.71]`` against the analytic
    ``[0.314, 0.442, 0.000]``, in float64 as well as float32. This is
    estimator bias, not rounding, and SALib removes it the same way
    (``SALib/analyze/sobol.py``: ``Y = (Y - Y.mean()) / Y.std()``).

    Scaling by the standard deviation on top of centring moves no index
    (every estimator is a ratio of two quantities of the same degree), but
    doing both makes the arithmetic identical to SALib's rather than merely
    equivalent to it.

    This function is the one seam both the point-estimate path and the
    bootstrap path pass through, which is why the standardization lives here:
    :func:`indices` and :func:`analyze` cannot drift apart, and the bootstrap
    resamples an already-standardized array, so an interval and its centre
    describe the same quantity. It is plain arithmetic with no host read, so
    the ``jit``/``vmap``/``jacrev`` guarantee on :func:`indices` survives.

    Args:
        Y: Expanded outputs, shape ``(N * step, ...)``, with rows in Saltelli
            group order.
        D: Number of input parameters.
        calc_second_order: Whether the layout includes BA blocks.

    Returns:
        Tuple ``(A, AB, BA, B)`` with shapes ``(N, ...)``, ``(N, D, ...)``,
        ``(N, D, ...)`` and ``(N, ...)``. This is the order every estimator
        kernel in :mod:`jaxgsa.sobol._estimators` consumes, so a caller that
        unpacks this tuple straight into a kernel call cannot swap two
        blocks by accident. BA is None when second order is off.

    Raises:
        ValueError: If ``Y``'s row count is not a multiple of the Saltelli
            group size ``step``, which a hand-built design or a misaligned
            ``Y`` can produce. Designs built by :func:`jaxgsa.sobol.sample`
            always satisfy it.
    """
    # Per output slice: axis 0 is the expanded sample axis, every trailing
    # axis keeps its own mean and standard deviation.
    Y, _, _, _ = _standardize_outputs(Y)

    step = 2 * D + 2 if calc_second_order else D + 2
    n_rows = Y.shape[0]
    if n_rows % step != 0:
        raise ValueError(
            f"Y has n_rows={n_rows}, which is not a multiple of the Saltelli "
            f"group size step={step}; the design cannot be split into whole "
            "groups. This design was not built by jaxgsa.sobol.sample, or Y "
            "does not match its expanded layout."
        )
    base_n = n_rows // step
    trailing = Y.shape[1:]

    # Reshape-based extraction: one reshape converts the flat output vector
    # into (base_n, step, ...) groups, then simple slicing pulls A/B/AB/BA.
    # This is much faster than D separate stride-slices + a stack.
    #
    # Saltelli row layout within each group of `step` rows:
    #   [0]=A, [1..D]=AB_j (A with col j from B), [D+1..2D]=BA_j (B with
    #   col j from A), [2D+1]=B.  For first-order only, BA is omitted and
    #   step = D+2 with B at position [D+1].
    grouped = Y.reshape(base_n, step, *trailing)

    A = grouped[:, 0]  # (N, ...)
    B = grouped[:, -1]  # (N, ...)
    AB = grouped[:, 1 : D + 1]  # (N, D, ...)

    BA = None
    if calc_second_order:
        BA = grouped[:, D + 1 : 2 * D + 1]  # (N, D, ...)

    return A, AB, BA, B


@lru_cache(maxsize=None)
def _get_separate_flatten(D: int, calc_second_order: bool):
    """Build the jitted standardize-split-flatten for one (D, design) pair.

    ``D`` and ``calc_second_order`` are Python ints and bools in every traced
    call, but as jit arguments they would arrive as tracers and break the
    ``step`` arithmetic and the bounded slices inside
    :func:`_separate_output_values`. Closing over them, and keying the jit
    cache on them, keeps both static, the same pattern the estimator kernels
    use for ``calc_second_order`` and ``estimator``.
    """

    def fn(Y: Array) -> tuple[Array, Array, Array | None, Array]:
        A, AB, BA, B = _separate_output_values(Y, D, calc_second_order)
        return _flatten_slices(A, AB, BA, B)

    return jax.jit(fn)


@lru_cache(maxsize=32)
def _get_chunk_front(D: int, calc_second_order: bool, width: int):
    """Build the jitted slice-standardize-split-flatten for one chunk width.

    The chunk start is a traced scalar, so every chunk of the same width
    shares one executable. Slicing inside the executable lets XLA read the
    columns straight out of ``Y`` instead of an eager copy of them.

    Args:
        D: Number of input parameters.
        calc_second_order: Whether the layout includes the BA blocks.
        width: Number of output slices in the chunk.

    Returns:
        A jitted function of ``(Y, start)`` returning the flattened blocks of
        slices ``start : start + width``. ``Y`` may have rank 1, 2 or 3; its
        trailing axes are read as the flattened ``T * K`` slices.
    """

    def fn(Y: Array, start: Array) -> tuple[Array, Array, Array | None, Array]:
        # The fold to (rows, T * K) happens in here, where a reshape is free.
        # An eager reshape (or an eager promotion to rank 3) of ``Y`` would
        # write a full copy of it first.
        rows = Y.shape[0]
        cols = jax.lax.dynamic_slice_in_dim(Y.reshape(rows, -1), start, width, axis=1)
        A, AB, BA, B = _separate_output_values(cols.reshape(rows, width, 1), D, calc_second_order)
        return _flatten_slices(A, AB, BA, B)

    return jax.jit(fn)


def _promoted_slice_dims(Y: Array) -> tuple[int, int]:
    """Return the ``(T, K)`` that :func:`_prepare_Y` would give ``Y``, from its shape.

    Args:
        Y: Outputs of rank 1, 2 or 3, sample axis first.

    Returns:
        ``(1, 1)`` for rank 1, ``(1, K)`` for rank 2, ``(T, K)`` for rank 3.
    """
    if Y.ndim == 1:
        return 1, 1
    if Y.ndim == 2:
        return 1, int(Y.shape[1])
    return int(Y.shape[1]), int(Y.shape[2])


class _SeparatedSlices:
    """Lazy per-chunk front half: standardize, split and flatten one slice chunk.

    The whole-array front half materialises the standardized copy and the
    four flattened blocks next to ``Y``, about three times ``Y`` before any
    kernel runs, and keeps one more copy alive for the whole analysis. This
    object takes the slices a chunk at a time instead. Each output slice is
    standardized on its own, so a chunk of columns gives the same values as
    the same columns of the whole array, and only one chunk's working copy
    exists at a time.

    ``Y`` is kept at the caller's own rank. Promoting it to ``(N, T, K)``
    outside a trace is an eager reshape, which writes a full copy of ``Y``;
    the chunk executable folds the trailing axes itself, for free.

    Attributes:
        outputs: The outputs, ``Y``.
        n_params: Number of input parameters.
        total: Number of output slices ``T * K``.
        base_n: Base sample size ``N``.
        dtype: Dtype of the flattened blocks.
        calc_second_order: Whether the layout includes the BA blocks.
    """

    def __init__(self, Y: Array, D: int, calc_second_order: bool) -> None:
        """Wrap an expanded ``(N * step, ...)`` array at any output rank.

        Args:
            Y: Expanded outputs, shape ``(N * step,)``, ``(N * step, K)`` or
                ``(N * step, T, K)``.
            D: Number of input parameters.
            calc_second_order: Whether the layout includes the BA blocks.

        Raises:
            ValueError: If the row count is not a multiple of the Saltelli
                group size (raised while tracing the front half).
        """
        self.n_params = D
        self.calc_second_order = calc_second_order
        self._rows = Y.shape[0]
        self.total = math.prod(Y.shape[1:])
        self.outputs = Y
        probe = jax.ShapeDtypeStruct((self._rows, 1, 1), Y.dtype)
        a, _, _, _ = jax.eval_shape(_get_separate_flatten(D, calc_second_order), probe)
        self.base_n = a.shape[1]
        self.dtype = a.dtype

    def chunk(self, start: int, end: int, width: int) -> tuple[Array, Array, Array | None, Array]:
        """Return the flattened blocks of slices ``start:end``, padded to ``width``.

        Args:
            start: First slice of the chunk.
            end: One past the last slice of the chunk.
            width: Slice count to pad the chunk to, so the kernel traces once.

        Returns:
            ``(A, AB, BA, B)`` with shapes ``(width, N)``, ``(width, N, D)``,
            ``(width, N, D)`` and ``(width, N)``; ``BA`` is ``None`` without
            second order. Lanes past ``end - start`` are zero padding.
        """
        # The slice happens inside the executable, so the only new buffers
        # are one chunk's blocks, never a copy of the whole ``Y``. A chunk
        # that spans every slice is the same program with a no-op slice.
        front = _get_chunk_front(self.n_params, self.calc_second_order, end - start)
        A, AB, BA, B = front(self.outputs, start)
        return (
            pad_slice_axis(A, width),
            pad_slice_axis(AB, width),
            None if BA is None else pad_slice_axis(BA, width),
            pad_slice_axis(B, width),
        )


@jax.jit
def _symmetrize_s2(S2: Array) -> Array:
    """Average the upper and lower triangles of a raw S2 matrix.

    The kernel computes ``S2_jk`` and ``S2_kj`` independently, from the same
    formula with ``j`` and ``k`` swapped. They estimate the same second-order
    index, and the two triangles differ only by Monte Carlo noise, not
    floating-point drift: on Ishigami at ``base_n = 256`` the mean absolute
    gap is 0.026. Averaging the two is a deliberate departure from SALib,
    which reports the upper triangle alone. The cost is that S2 matches
    SALib only up to that noise, not bit for bit.

    Averaging usually lowers the error, but it is not a guarantee. Measured
    on Ishigami over 200 seeds, against the analytic S2, over all three
    parameter pairs: RMSE falls 25 per cent at ``base_n = 64`` and 13 per
    cent at ``base_n = 1024``, and rises 9 per cent at ``base_n = 256``.
    The rise comes from one pair whose lower-triangle estimate happened to
    be three times noisier than its upper one at that design size, which
    the scrambled Sobol' sequence can do. Averaging two estimates of
    unequal spread can beat neither of them. It is still the better default:
    the caller cannot know which triangle is the lucky one, and picking the
    upper one always, as SALib does, is a coin flip.

    Args:
        S2: The kernel's raw ``(D, D)``-trailing output, both triangles
            populated, diagonal undefined.

    Returns:
        The symmetric average, same shape. The diagonal is meaningless here
        too; :func:`_normalize_s2_matrix` masks it.
    """
    return 0.5 * (S2 + jnp.swapaxes(S2, -1, -2))


def _mask_s2_diagonal(S2: Any) -> Any:
    """Set the diagonal of an already-symmetric S2 matrix to NaN.

    ``S2_jj`` (a parameter's interaction with itself) is undefined in Sobol
    ANOVA, so it is never a value to read; NaN says so. A NumPy array gives a
    NumPy array.
    """
    xp = np if isinstance(S2, np.ndarray) else jnp
    return xp.where(np.eye(S2.shape[-1], dtype=bool), S2.dtype.type(np.nan), S2)


def _normalize_s2_matrix(S2: Array) -> Array:
    """Symmetrise the S2 matrix (see :func:`_symmetrize_s2`) and NaN the diagonal."""
    return _mask_s2_diagonal(_symmetrize_s2(S2))


def _estimator_checks(estimator: str, calc_second_order: bool) -> tuple:
    """Build the scalar checks that settle ``estimator`` before any array work.

    Both entry points run these, so a bad name or an estimator the design
    cannot feed is refused in the same words either way.

    Args:
        estimator: The requested estimator name, unvalidated.
        calc_second_order: Whether the design carries the BA blocks.

    Returns:
        The checks, in the order they should be reported: the name first,
        then whether the design can feed it.
    """
    return (
        one_of("estimator", estimator, ESTIMATORS),
        require(
            not (requires_second_order_design(estimator) and not calc_second_order),
            f"estimator={estimator!r} reads the BA blocks of the Saltelli design, "
            "so it needs a design drawn with calc_second_order=True. Either "
            "re-draw the design, or pick an estimator that runs on the N(D+2) "
            "layout.",
        ),
    )


def _flatten_slices(
    A: Array, AB: Array, BA: Array | None, B: Array
) -> tuple[Array, Array, Array | None, Array]:
    """Fold the (T, K) output axes of the separated matrices into one slice axis.

    Every estimator kernel reads one output slice at a time, so the (T, K)
    grid becomes a single leading batch axis of ``S = T * K`` slices. Both the
    point-estimate path and the bootstrap path map over that axis, so they
    flatten the same way and index the same slices in the same order.

    Args and return both use ``(A, AB, BA, B)``, the order every estimator
    kernel consumes, so unpacking straight into a kernel call cannot swap two
    blocks by accident.

    Args:
        A: Outputs from sample matrix A, shape ``(N, T, K)``.
        AB: Outputs from the AB cross-matrices, shape ``(N, D, T, K)``.
        BA: Outputs from the BA cross-matrices, shape ``(N, D, T, K)``, or
            ``None`` when second order is off.
        B: Outputs from sample matrix B, shape ``(N, T, K)``.

    Returns:
        ``(A_flat, AB_flat, BA_flat, B_flat)`` with shapes ``(S, N)``,
        ``(S, N, D)``, ``(S, N, D)`` and ``(S, N)``. ``BA_flat`` is ``None``
        when ``BA`` is.
    """
    base_n, T, K = A.shape
    D = AB.shape[1]
    total = T * K
    # (N,T,K) -> transpose -> (T,K,N) -> reshape -> (T*K, N)
    # AB is (N,D,T,K) so its transpose puts (T,K) first then (N,D).
    A_flat = A.transpose(1, 2, 0).reshape(total, base_n)
    B_flat = B.transpose(1, 2, 0).reshape(total, base_n)
    AB_flat = AB.transpose(2, 3, 0, 1).reshape(total, base_n, D)
    BA_flat = None if BA is None else BA.transpose(2, 3, 0, 1).reshape(total, base_n, D)
    return A_flat, AB_flat, BA_flat, B_flat


def _point_kernel_chunk(
    blocks: tuple[Array, Array, Array | None, Array],
    *,
    D: int,
    is_scalar: bool,
    estimator: str,
) -> tuple[Array, Array, Array | None]:
    """Run the point-estimate kernel on one already-separated chunk of slices.

    Both :func:`_point_indices_3d` and the bootstrap loop call this on the
    blocks they already built, so a chunk is standardized, split and flattened
    once, and the point estimate comes from the same arithmetic on both paths.

    Args:
        blocks: ``(A, AB, BA, B)`` from :meth:`_SeparatedSlices.chunk`. ``BA``
            is ``None`` when second order is off.
        D: Number of input parameters.
        is_scalar: Whether the single slice takes the direct fused-kernel path
            (T*K=1, so the chunk holds one slice).
        estimator: Which named estimator pair to use.

    Returns:
        ``(S1, ST, S2)`` with a leading slice axis: ``(n, D)``, ``(n, D)`` and
        ``(n, D, D)``, ``S2`` ``None`` when second order is off. Padded lanes
        are still present; the caller drops them.
    """
    A_c, AB_c, BA_c, B_c = blocks
    if is_scalar:
        # Scalar path (T*K=1): call the fused kernel directly on 1-D arrays.
        # This avoids vmap dispatch overhead and produces a simpler XLA graph.
        a, b, ab = A_c[0], B_c[0], AB_c[0]
        if BA_c is not None:
            s1, st, s2_raw = _get_scalar_kernel(True, estimator)(a, ab, BA_c[0], b)
            return s1.reshape(1, D), st.reshape(1, D), s2_raw.reshape(1, D, D)
        s1, st = _get_scalar_kernel(False, estimator)(a, ab, b)
        return s1.reshape(1, D), st.reshape(1, D), None
    if BA_c is not None:
        return _get_batched_kernel(True, estimator)(A_c, AB_c, BA_c, B_c)
    s1, st = _get_batched_kernel(False, estimator)(A_c, AB_c, B_c)
    return s1, st, None


def _point_indices_3d(
    slices: _SeparatedSlices,
    *,
    T: int,
    K: int,
    D: int,
    is_scalar: bool,
    slice_chunk_size: int | None,
    estimator: str,
) -> tuple[Array, Array, Array | None]:
    """Run the estimator over every output slice, in the promoted 3-D layout.

    :func:`_indices_from_expanded` calls it. The bootstrap path calls
    :func:`_point_kernel_chunk` directly on the blocks it already built, so
    both paths run the same point-estimate kernel.

    The shape is the library's usual one: an atomic kernel for a single
    slice, ``vmap`` over a chunk of slices, a host loop over the chunks. A
    scalar output skips the ``vmap`` and calls the fused kernel directly,
    which avoids the dispatch and traces a simpler graph.

    Args:
        slices: Lazy front half over the promoted outputs. It standardizes,
            splits and flattens one chunk of slices at a time, so only a
            chunk's working copy of ``Y`` exists, never a full one.
        T: Number of time steps in the promoted layout.
        K: Number of output variables in the promoted layout.
        D: Number of input parameters.
        is_scalar: Whether the caller passed a rank-1 ``Y``, which enables
            the direct fused-kernel path.
        slice_chunk_size: Number of output slices per vmap batch, or ``None``
            to derive one from the active memory budget.
        estimator: Which named estimator pair to use.

    Returns:
        ``(S1, ST, S2)`` shaped ``(T, K, D)``, ``(T, K, D)`` and
        ``(T, K, D, D)``, with ``S2`` ``None`` when second order is off. The
        S2 matrix is the kernel's raw output, not yet symmetrised: see
        :func:`_symmetrize_s2`. The bootstrap path symmetrises the point
        estimate and every draw the same way before either feeds a
        confidence interval, so an interval always describes the symmetrised
        quantity the point estimate reports. The inserted T and K axes are
        still in place; the caller squeezes them.

    Raises:
        ValueError: If ``slice_chunk_size`` is below 1.
    """
    calc_second_order = slices.calc_second_order
    total = T * K
    # Sizes the automatic width, and refuses an explicit width below 1. Both
    # happen before the scalar shortcut so every path validates the argument.
    cs = resolve_point_chunk_size(
        slice_chunk_size,
        total,
        slices.base_n,
        D,
        calc_second_order,
        slices.dtype.itemsize,
    )

    # Every chunk is padded back to `cs` slices, so the kernel traces once
    # instead of once more for a ragged tail. The padded lanes are separate
    # vmap lanes and are dropped before anything reads them.
    s1_parts, st_parts, s2_parts = [], [], []
    for start in range(0, total, cs):
        end = min(start + cs, total)
        actual = end - start
        s1, st, s2 = _point_kernel_chunk(
            slices.chunk(start, end, cs),
            D=D,
            is_scalar=is_scalar,
            estimator=estimator,
        )
        s1_parts.append(s1[:actual])
        st_parts.append(st[:actual])
        if s2 is not None:
            s2_parts.append(s2[:actual])

    S1_out = jnp.concatenate(s1_parts).reshape(T, K, D)
    ST_out = jnp.concatenate(st_parts).reshape(T, K, D)
    S2_out = jnp.concatenate(s2_parts).reshape(T, K, D, D) if calc_second_order else None
    return S1_out, ST_out, S2_out


def _indices_from_expanded(
    Y: Array,
    D: int,
    calc_second_order: bool,
    slice_chunk_size: int | None,
    estimator: str,
    *,
    expand_map: Array | None = None,
) -> tuple[Array, Array, Array | None]:
    """Compute Sobol indices from expanded-layout outputs, picking the faster kernel.

    This is the single implementation of the estimator maths. Both the public
    :func:`indices` and the ``analyze`` no-bootstrap path go through it, so
    the two can never drift apart.

    It is deliberately free of policy: no diagnostics, no host-side reads of
    array values, no result object. Every branch here is on a shape or a
    Python flag, all of which stay concrete under tracing, so the function is
    ``jit``-, ``vmap``- and ``jacrev``-able.

    For a scalar output (T*K=1) it calls a direct fused kernel that computes
    the variance once. For a multi-output analysis it vmaps the fused kernel
    over a chunk of the T*K slices at a time.

    Args:
        Y: Model outputs in the expanded Saltelli layout, shape
            ``(base_n * step, ...)``. The callers that defer the expansion
            pass the unique-row outputs instead, with the design's
            ``expanded_to_unique`` map in ``expand_map``; the gather then
            runs fused with the standardization on the scalar layout (see
            :func:`_get_fused_scalar_indices`) or eagerly before the
            standard path on a wide layout.
        D: Number of input parameters.
        calc_second_order: Whether the layout includes the BA blocks.
        slice_chunk_size: Number of (T, K) output slices per vmap batch, or
            ``None`` to derive one from the active memory budget.
        estimator: Which named estimator pair to use. See
            :mod:`jaxgsa.sobol._estimators`.
        expand_map: The design's ``expanded_to_unique`` index map, when
            ``Y`` holds one output per unique run instead of the expanded
            layout. ``None`` (the default, and always for the transformable
            :func:`indices`) means ``Y`` is already expanded.

    Returns:
        ``(S1, ST, S2)``, with ``S2`` ``None`` when second order is off. The
        output axes match ``Y``'s trailing axes, as ``analyze`` documents.

    Raises:
        ValueError: If ``slice_chunk_size`` is below 1.
    """
    if expand_map is not None:
        # The non-finite check was skipped (on_invalid='skip'), so nothing
        # read the expanded rows before here. The scalar layout fuses the
        # gather into the front half (one executable, measured ~2.2x faster
        # than the eager pipeline); wide layouts run slower fused, so they
        # gather eagerly and take the standard path below.
        if _layout_of(Y) is YLayout.SCALAR:
            fused = _get_fused_scalar_indices(D, calc_second_order, estimator)
            return _squeeze_indices(YLayout.SCALAR, fused(Y, expand_map))
        Y = jnp.take(Y, expand_map, axis=0)

    # Read the (T, K) the promotion would give, without promoting: an eager
    # promotion would copy all of Y. _SeparatedSlices folds the axes itself.
    layout = _layout_of(Y)
    T, K = _promoted_slice_dims(Y)

    S1_out, ST_out, S2_out = _point_indices_3d(
        _SeparatedSlices(Y, D, calc_second_order),
        T=T,
        K=K,
        D=D,
        is_scalar=layout is YLayout.SCALAR,
        slice_chunk_size=slice_chunk_size,
        estimator=estimator,
    )
    return _squeeze_indices(layout, (S1_out, ST_out, S2_out))


def _squeeze_indices(
    layout: YLayout, raw: tuple[Array, Array, Array | None]
) -> tuple[Array, Array, Array | None]:
    """Bring the raw ``(T, K, ...)`` kernel outputs back to the caller's rank.

    Both the fused scalar path and the standard front half produce the same
    pre-squeezed shapes, so the demotion is one helper instead of two copies
    of the three squeezes (the S2 symmetrising is part of the demotion: the
    raw pair matrix is symmetric only after :func:`_symmetrize_s2`).

    Args:
        layout: The caller's rank, read off the promoted array.
        raw: ``(S1, ST, S2)`` from the estimator, with inserted ``(T, K)``
            axes; ``S2`` may be ``None`` when second order is off.

    Returns:
        ``(S1, ST, S2)`` at the caller's rank.
    """
    S1_out, ST_out, S2_out = raw
    S1_out = layout.squeeze(S1_out)
    ST_out = layout.squeeze(ST_out)
    if S2_out is not None:
        S2_out = layout.squeeze(_normalize_s2_matrix(S2_out), n_trailing=2)
    return S1_out, ST_out, S2_out


def _output_variance(Y: Array, expand_map: Array | None) -> Array:
    """Variance of each output slice over every row of the expanded layout.

    This is the squared divisor of the standardization in
    :func:`_separate_output_values`, so ``SobolResult.aggregate`` weights the
    outputs by the same scale the estimator removed. It reads ``Y`` only and
    changes no index.

    Args:
        Y: Expanded outputs, or the unique-row outputs when ``expand_map`` is
            given.
        expand_map: The design's ``expanded_to_unique`` map, when ``Y`` holds
            one output per unique run. Each row is then counted as often as
            the map repeats it, without building the expanded array.

    Returns:
        The variance per output slice, shape ``Y.shape[1:]``.
    """
    if expand_map is None:
        return jnp.var(Y, axis=0)
    counts = jnp.bincount(expand_map, length=Y.shape[0]).astype(Y.dtype)
    counts = counts.reshape((-1,) + (1,) * (Y.ndim - 1))
    n = jnp.sum(counts)
    mean = jnp.sum(counts * Y, axis=0) / n
    return jnp.sum(counts * (Y - mean) ** 2, axis=0) / n


def _analyze_no_bootstrap(
    samples: SobolSamples,
    Y: Array,
    *,
    slice_chunk_size: int | None,
    estimator: str,
    invalid: InvalidReport,
    expand_map: Array | None = None,
) -> SobolResult:
    """Wrap the estimator core in a ``SobolResult``, without a bootstrap."""
    S1_out, ST_out, S2_out = _indices_from_expanded(
        Y,
        samples.n_params,
        samples.calc_second_order,
        slice_chunk_size,
        estimator,
        expand_map=expand_map,
    )
    return SobolResult(
        S1=S1_out,
        ST=ST_out,
        S2=S2_out,
        problem=samples.problem,
        invalid=invalid,
        estimator=estimator,
    )


class SobolIndices(NamedTuple):
    """Sobol indices as plain arrays, returned by :func:`indices`.

    Tuple unpacking works: ``S1, ST, S2 = indices(design, Y)``.

    Attributes:
        S1: First-order indices, the same array as ``SobolResult.S1``.
        ST: Total-order indices, the same array as ``SobolResult.ST``.
        S2: Second-order indices, the same array as ``SobolResult.S2``, or
            ``None`` when the design was drawn with ``calc_second_order=False``.
    """

    S1: Array
    ST: Array
    S2: Array | None


def indices(
    samples: SobolSamples,
    Y: Array,
    *,
    estimator: Estimator = DEFAULT_ESTIMATOR,
    slice_chunk_size: int | None = None,
) -> SobolIndices:
    """Compute Sobol indices as plain arrays, with no diagnostics.

    This is the transformable core of :func:`analyze`. It runs the same
    estimators on the same data and returns the same numbers, but it does
    nothing else: no non-finite check, no zero-variance warning, no
    :class:`jaxgsa.sobol.SobolResult`, and no read of any array value on the
    host. So it composes with ``jax.jit``, ``jax.vmap``, ``jax.grad`` and
    ``jax.jacrev``, which :func:`analyze` cannot, because a policy decision
    needs a concrete value and a tracer has none.

    Pair it with :meth:`jaxgsa.sobol.SobolSamples.transform` to differentiate
    an index with respect to the input distribution parameters::

        def s1(theta):
            Y = model(design.transform(theta))
            return jaxgsa.sobol.indices(design, Y)[0]

        dS1_dtheta = jax.jacrev(s1)(theta)

    Use :func:`analyze` for ordinary analysis. Nothing here checks the outputs,
    so a single NaN silently turns every index into NaN.

    Like :func:`analyze`, this standardizes every output slice to mean 0 and
    unit standard deviation before the estimators run. That is arithmetic, not
    policy: the first- and second-order estimators are uncentred products, so
    the standardization removes a bias term proportional to the output mean.
    It reduces over the sample axis only, so it stays traceable.

    Tier T4 (behavioural contract): the returned arrays must equal the
    corresponding fields of ``analyze``'s result on clean outputs, and the
    function must survive ``jit``, ``vmap`` and ``jit(jacrev(...))``. Checked
    in ``tests/test_sobol_gradients.py``.

    Args:
        samples: The design from :func:`jaxgsa.sobol.sample`, used
            only for its expansion map and its Saltelli layout flags.
        Y: Model outputs evaluated at each unique row of
            ``samples.samples``, in the same row order. Shapes are
            those :func:`analyze` accepts: ``(n_runs,)``, ``(n_runs, K)`` or
            ``(n_runs, T, K)``.
        estimator: Which estimator pair to use, as in :func:`analyze`. Every
            one of them is plain arithmetic on the output vectors, so the
            choice does not affect what ``jit``, ``vmap`` or ``jacrev`` can
            do with this function.
        slice_chunk_size: Number of (T, K) output slices per vmap batch, or
            ``None`` (the default) to derive one from
            :func:`jaxgsa.config.set_memory_budget`. Lower it if you hit
            device out-of-memory errors.

    Returns:
        A :class:`SobolIndices` named tuple ``(S1, ST, S2)``. ``S2`` is
        ``None`` when the design was drawn with ``calc_second_order=False``.
        The shapes are those ``analyze`` reports.

    Raises:
        TypeError: If ``samples`` is not a ``SobolSamples``.
        ValueError: If ``estimator`` is not a known name; if it needs the BA
            blocks and the design has none; if ``Y``'s first axis does not
            match ``samples.n_runs``; or if ``slice_chunk_size`` is
            below 1.
    """
    require_design(samples, SobolSamples, "jaxgsa.sobol.indices", "jaxgsa.sobol.sample")
    check_scalars(_estimator_checks(estimator, samples.calc_second_order))
    Y = _validate_output(Y, None, None)
    S1, ST, S2 = _indices_from_expanded(
        samples.expand_outputs(Y),
        samples.n_params,
        samples.calc_second_order,
        slice_chunk_size,
        estimator,
    )
    return SobolIndices(S1, ST, S2)


# Why a Sobol draw is NaN, for the shared dropped-draw warning.
_DROPPED_DRAW_CAUSE = (
    "A draw is NaN where its resample has a denominator that is zero or rounds to "
    "zero, for example where every drawn A and B output is the same value."
)


def _large_draws_sentence(near: np.ndarray, n_bootstrap: int, ci_method: str) -> str | None:
    """Say how many bootstrap draws are large because of a tiny denominator.

    Args:
        near: Number of such draws per resample, shape ``(R,)``.
        n_bootstrap: Number of resamples, ``R``.
        ci_method: The interval method, named in the sentence.

    Returns:
        The sentence for :func:`_warn_unusable`, or ``None`` if there are none.
    """
    if not near.any():
        return None
    ratio = f"{NEAR_CONSTANT_RATIO:.0e}".replace("e-0", "e-")
    return (
        f"{near.sum()} bootstrap draws, from {np.count_nonzero(near)} of "
        f"{n_bootstrap} resamples, are above {LARGE_INDEX:g} in absolute value, because "
        f"the variance they divide by is below {ratio} times the output variance. "
        f"They are kept, and they can widen the {ci_method!r} intervals."
    )


def _large_points(xp: Any, S1: Any, ST: Any, S2: Any | None) -> tuple[Any, Any, Any]:
    """Find the point estimates above ``LARGE_INDEX`` in absolute value.

    NaN is not large and an infinity is. A pair of ``S2`` counts once.

    Args:
        xp: ``jax.numpy``, or ``numpy`` for NumPy arrays.
        S1: First-order indices, shape ``(..., D)``.
        ST: Total-order indices, shape ``(..., D)``.
        S2: Second-order indices, shape ``(..., D, D)``, or ``None``.

    Returns:
        ``(count, inputs, outputs)``: the number of large estimates, a mask of
        the inputs they belong to, shape ``(D,)``, and a mask of the output
        slices, shape ``(n_slices,)``.
    """
    D = S1.shape[-1]
    first = (xp.abs(S1) > LARGE_INDEX).reshape(-1, D)
    total = (xp.abs(ST) > LARGE_INDEX).reshape(-1, D)
    count = xp.sum(first) + xp.sum(total)
    hit = first | total
    if S2 is not None:
        pairs = xp.triu((xp.abs(S2) > LARGE_INDEX).reshape(-1, D, D), 1)
        count = count + xp.sum(pairs)
        hit = hit | xp.any(pairs, axis=-1) | xp.any(pairs, axis=-2)
    return count, xp.any(hit, axis=0), xp.any(hit, axis=1)


_large_points_jit = jax.jit(partial(_large_points, jnp))


def _warn_unusable(result: SobolResult, constant: Any, large_draws: str | None) -> None:
    """Warn once about NaN point estimates, and estimates and draws far outside [0, 1].

    Args:
        result: The analysis, with its variance.
        constant: Mask of the constant output slices, shape ``(n_slices,)``.
            They have a warning of their own.
        large_draws: The sentence about large bootstrap draws from
            :func:`_analyze_bootstrap`, or ``None`` if there are none.

    Warns:
        JaxgsaWarning: If ``S1`` or ``ST`` of an output that varies is NaN, if
            any point estimate is above
            :data:`~jaxgsa.sobol._estimators.LARGE_INDEX` in absolute value,
            or if ``large_draws`` is given.
    """
    fields = (result.S1, result.ST, result.S2)
    if cpu.view(result.S1) is not None:
        arrays = (None if a is None else cpu.view(a) for a in fields)
        count, inputs, outputs = _large_points(np, *arrays)
    else:
        count, inputs, outputs = jax.device_get(_large_points_jit(*fields))
    parts = []
    problem = result.problem
    undefined = (np.isnan(np.asarray(result.S1)) | np.isnan(np.asarray(result.ST))).any(axis=-1)
    # The variance is NaN if the output holds a NaN or an infinity, which has its own warning.
    undefined &= ~np.isnan(np.asarray(result.variance))
    slices = np.flatnonzero(undefined.reshape(-1) & ~np.asarray(constant))
    if slices.size:
        where = ""
        if result.S1.ndim > 1:
            labels = _slice_labels(slices.tolist(), result.S1.shape[:-1], problem.output_names)
            where = f" (outputs: {_join_capped(labels)})"
        parts.append(
            f"S1 or ST is NaN{where}, because the runs that its denominator uses have "
            "equal, or almost equal, outputs. Try a larger base_n."
        )
    if count:
        names = [problem.names[i] for i in np.flatnonzero(inputs)]
        where = f"inputs: {_join_capped(names)}"
        if result.S1.ndim > 1:
            labels = _slice_labels(
                np.flatnonzero(outputs).tolist(), result.S1.shape[:-1], problem.output_names
            )
            where += f"; outputs: {_join_capped(labels)}"
        parts.append(
            f"{count} point estimates are above {LARGE_INDEX:g} in absolute value ({where}). "
            "A true Sobol index lies between 0 and 1, so do not use these estimates. The usual "
            "cause is too few base points for an output that is almost constant. Try a larger "
            "base_n."
        )
    if large_draws is not None:
        parts.append(large_draws)
    if parts:
        warnings.warn(
            f"jaxgsa.sobol.analyze: {' Also, '.join(parts)}",
            skip_file_prefixes=(PACKAGE_DIR,),
            category=JaxgsaWarning,
        )


class _Chunk(NamedTuple):
    """What the bootstrap keeps of one chunk of output slices.

    The arrays are NumPy arrays if the analysis runs on the CPU.

    Attributes:
        points: Point estimates per index name, slices first.
        draws: Draws per index name, resamples first, slices second. ``S2`` is symmetric.
        near: The large draws of each slice and resample, or ``None``.
        variance: Variance of each output slice, or ``None``.
    """

    points: dict[str, Any]
    draws: dict[str, Any]
    near: Any
    variance: Any


@lru_cache(maxsize=32)
def _get_chunk_program(
    D: int,
    calc_second_order: bool,
    width: int,
    is_scalar: bool,
    estimator: str,
    exact_test: bool,
    near_constant: bool,
):
    """Build the program that does everything for one chunk of output slices.

    A program costs at least 8 ms on its first call, and a repeat call pays for the
    dispatch and the wait of each one. The barriers keep the parts apart, so each
    part gives the digits it gives as its own program.

    Args:
        D: Number of input parameters.
        calc_second_order: Whether the layout includes the BA blocks.
        width: Number of output slices.
        is_scalar: Whether the output is a scalar, see :func:`_point_kernel_chunk`.
        estimator: Which named estimator pair to use.
        exact_test: As in :func:`jaxgsa.sobol._bootstrap._resample_kernel`.
        near_constant: Whether to count the large draws.

    Returns:
        A jitted function ``(Y, start, keys) -> (points, draws, near, variance, retry)``,
        the fields of :class:`_Chunk`, with ``None`` for an ``S2`` that the design does
        not have. ``retry`` is True if the draws need ``exact_test=True``.
    """
    front = _get_chunk_front(D, calc_second_order, width)
    resample = _resample_kernel(estimator, calc_second_order, D, exact_test)

    def fn(Y: Array, start: Array, keys: Any):
        cols = jax.lax.dynamic_slice_in_dim(Y.reshape(Y.shape[0], -1), start, width, axis=1)
        blocks = jax.lax.optimization_barrier(front(Y, start))
        n = blocks[0].shape[1]
        points = _point_kernel_chunk(blocks, D=D, is_scalar=is_scalar, estimator=estimator)
        found = jax.lax.optimization_barrier(resample(keys, *blocks))
        near = _count_near_constant(*found, estimator, n) if near_constant else None
        retry = _needs_exact_test(found[-1], estimator, calc_second_order, n, D)
        S1, ST, S2 = (None if a is None else jnp.moveaxis(a, 1, 0) for a in found[:3])
        if S2 is not None:
            points = (*points[:2], _symmetrize_s2(points[2]))
            S2 = _symmetrize_s2(S2)
        return points, (S1, ST, S2), near, jnp.var(cols, axis=0), retry

    return jax.jit(fn)


def _bootstrap_chunk(
    slices: _SeparatedSlices,
    start: int,
    width: int,
    keys: Any,
    *,
    resample_chunk_size: int,
    is_scalar: bool,
    estimator: str,
    near_constant: bool,
) -> _Chunk:
    """Compute one chunk of output slices with all its resamples in one program.

    Args:
        slices: The outputs.
        start: First slice of the chunk.
        width: Slices per chunk. The last chunk can have fewer.
        keys: One entry per resample, from
            :func:`jaxgsa._core.bootstrap.resample_keys`.
        resample_chunk_size: Not used. All resamples run together.
        is_scalar: Whether the output is a scalar.
        estimator: Which named estimator pair to use.
        near_constant: Whether to count the large draws.
    """
    del resample_chunk_size
    # Above this tolerance an ordinary resample would fail the cheap test too.
    exact = constant_draw_tolerance(slices.base_n, slices.dtype) > 0.1
    # A short last chunk starts earlier, so that all chunks share one program. The
    # slices that it repeats are cut off.
    first = min(start, slices.total - width)
    for exact_test in (exact, True):
        program = _get_chunk_program(
            slices.n_params,
            slices.calc_second_order,
            width,
            is_scalar,
            estimator,
            exact_test,
            near_constant,
        )
        points, draws, near, variance, retry = program(slices.outputs, first, keys)
        if exact_test or not bool(retry):
            break
    skip = start - first
    names = ("S1", "ST", "S2")
    return _Chunk(
        points={n: cpu.readable(a)[skip:] for n, a in zip(names, points) if a is not None},
        draws={n: cpu.readable(a)[:, skip:] for n, a in zip(names, draws) if a is not None},
        near=None if near is None else cpu.readable(near)[skip:],
        variance=cpu.readable(variance)[skip:],
    )


def _bootstrap_chunk_in_blocks(
    slices: _SeparatedSlices,
    start: int,
    width: int,
    keys: Any,
    *,
    resample_chunk_size: int,
    is_scalar: bool,
    estimator: str,
    near_constant: bool,
) -> _Chunk:
    """Do the work of :func:`_bootstrap_chunk` with a limited number of resamples per call.

    The blocks of resamples share the prepared outputs, so those stay outside the
    program. The arguments are those of :func:`_bootstrap_chunk`.
    """
    actual = min(width, slices.total - start)
    blocks = slices.chunk(start, start + actual, width)
    S1, ST, S2 = _point_kernel_chunk(
        blocks, D=slices.n_params, is_scalar=is_scalar, estimator=estimator
    )
    A, AB, BA, B = blocks
    S1_draws, ST_draws, S2_draws, near = _bootstrap_indices(
        keys,
        A,
        AB,
        BA,
        B,
        width,
        estimator,
        resample_chunk_size=resample_chunk_size,
        near_constant=near_constant,
    )
    points = {"S1": S1, "ST": ST}
    draws = {"S1": S1_draws, "ST": ST_draws}
    if S2 is not None:
        points["S2"] = _symmetrize_s2(S2)
        draws["S2"] = _symmetrize_s2(S2_draws)
    return _Chunk(
        points={name: cpu.readable(a)[:actual] for name, a in points.items()},
        draws={name: cpu.readable(a)[:actual].swapaxes(0, 1) for name, a in draws.items()},
        near=None if near is None else cpu.readable(near)[:actual],
        variance=None,
    )


def _analyze_bootstrap(
    samples: SobolSamples,
    Y: Array,
    *,
    estimator: str,
    n_bootstrap: int,
    conf_level: float,
    ci_method: Literal["quantile", "gaussian"],
    key: Array,
    slice_chunk_size: int | None,
    invalid: InvalidReport,
    keep_replicates: bool,
    check_near_constant: bool,
) -> tuple[SobolResult, str | None]:
    """Compute Sobol indices with bootstrap confidence intervals.

    The point estimates come from :func:`_point_kernel_chunk`, run on the
    same blocks as the draws, so each chunk is prepared once. It is the kernel
    the no-bootstrap path uses. The chunk width can be narrower here, so the
    two paths agree to float rounding, not bit for bit.

    The draws follow the same shape one level deeper. The atomic unit is one
    estimator call on one slice and one resample; the resamples of a slice are
    vmapped in a bounded batch, that pair is vmapped over a chunk of slices,
    and both loops run on the host. Each draw has its own key, so changing
    either width does not change any draw.
    When ``keep_replicates=False``, each output chunk is reduced to CI
    endpoints before the next chunk is processed. Keeping replicates opts in
    to assembling the full public draw arrays.

    With ``check_near_constant``, the second return value is a sentence about
    the draws that are large because their denominator is nearly 0, or
    ``None`` if there are none. No draw changes either way.
    """
    layout = _layout_of(Y)
    D = samples.n_params
    calc_second_order = samples.calc_second_order

    T, K = _promoted_slice_dims(Y)
    slices = _SeparatedSlices(Y, D, calc_second_order)
    base_n = slices.base_n
    total = T * K
    # Refuse a base_n whose resample counts the dtype cannot hold exactly,
    # before any work (the resampler checks again for direct callers).
    check_exact_count(base_n, slices.dtype)

    # One key per draw: draw r depends on draw_keys[r] alone, so the chunk
    # widths change no draw and no (R, N) index matrix is ever built. Shared
    # across (T, K) slices so every output sees the same resamples.
    draw_keys = resample_keys(key, n_bootstrap)

    # The input arrays and the final result remain resident, so the two widths
    # bound the transient of a call, not the process memory.
    cs, rs = resolve_bootstrap_widths(
        slice_chunk_size,
        total,
        n_bootstrap,
        base_n,
        D,
        calc_second_order,
        slices.dtype.itemsize,
        estimator,
    )

    # The names of the indices, with the axes of each one after its output slices.
    fields = {"S1": (D,), "ST": (D,)}
    if calc_second_order:
        fields["S2"] = (D, D)
    one_program = rs >= n_bootstrap
    chunks: list[_Chunk] = []
    confs: dict[str, list[Any]] = {name: [] for name in fields}
    dropped = dict.fromkeys(fields, 0)
    dropped_resamples = np.zeros(n_bootstrap, dtype=bool)
    for start in range(0, total, cs):
        run = _bootstrap_chunk if one_program else _bootstrap_chunk_in_blocks
        chunk = run(
            slices,
            start,
            cs,
            draw_keys,
            resample_chunk_size=rs,
            is_scalar=layout is YLayout.SCALAR,
            estimator=estimator,
            near_constant=check_near_constant,
        )
        for name, draws in chunk.draws.items():
            count, hit = count_dropped_draws(draws, pairs=name == "S2")
            dropped[name] += count
            dropped_resamples |= hit
            if not keep_replicates:
                ends = ci_array(
                    chunk.points[name], draws, conf_level=conf_level, ci_method=ci_method
                )
                confs[name].append(cpu.readable(ends))
        chunks.append(chunk if keep_replicates else chunk._replace(draws={}))

    warn_dropped_draws(
        "jaxgsa.sobol.analyze",
        dropped,
        int(dropped_resamples.sum()),
        n_bootstrap,
        cause=_DROPPED_DRAW_CAUSE,
    )
    large_draws = None
    if check_near_constant:
        near = np.sum([np.asarray(c.near).sum(axis=0) for c in chunks], axis=0)
        large_draws = _large_draws_sentence(near, n_bootstrap, ci_method)

    def joined(parts: list[Any], lead: tuple[int, ...], name: str) -> Any:
        """Join the chunks of one index along the slices, at the caller's rank."""
        whole = cpu.concatenate(parts, axis=len(lead)).reshape(*lead, T, K, *fields[name])
        return layout.squeeze(whole, n_trailing=len(fields[name]))

    def finished(value: Any, name: str) -> Array:
        """Bring one index to the device, with NaN on the diagonal of ``S2``."""
        return cpu.put(_mask_s2_diagonal(value) if name == "S2" else value, like=Y)

    points = {name: joined([c.points[name] for c in chunks], (), name) for name in fields}
    replicates = None
    if keep_replicates:
        draws = {
            name: joined([c.draws[name] for c in chunks], (n_bootstrap,), name) for name in fields
        }
        conf = {
            name: cpu.readable(
                ci_array(points[name], draws[name], conf_level=conf_level, ci_method=ci_method)
            )
            for name in fields
        }
        replicates = {name: finished(value, name) for name, value in draws.items()}
    else:
        conf = {name: joined(parts, (2,), name) for name, parts in confs.items()}
    ci = CIInfo(level=conf_level, method=ci_method, n_bootstrap=n_bootstrap, replicates=replicates)
    variance = None
    if one_program:
        variance = cpu.concatenate([c.variance for c in chunks]).reshape(T, K)
        variance = cpu.put(layout.squeeze(variance, n_trailing=0), like=Y)

    arrays: dict[str, Any] = {"S2": None}
    arrays |= {name: finished(value, name) for name, value in points.items()}
    arrays |= {f"{name}_conf": finished(value, name) for name, value in conf.items()}
    result = SobolResult(
        **arrays,
        problem=samples.problem,
        invalid=invalid,
        estimator=estimator,
        ci=ci,
        variance=variance,
    )
    return result, large_draws


def _expansion_is_identity(samples: SobolSamples, Y: npt.ArrayLike) -> bool:
    """Whether expanding ``Y`` to the design layout would only copy it.

    A design with no repeated row has ``expanded_to_unique == arange``, and
    the expansion is then a gather that writes a full copy of ``Y`` and
    changes nothing. For a wide ``Y`` that copy is the size of the input, so
    it is skipped. A scalar ``Y`` keeps the expansion: it is small, and under
    ``on_invalid='skip'`` the scalar path fuses the gather into its kernel.

    Args:
        samples: The Sobol design.
        Y: The caller's outputs, before any conversion.

    Returns:
        True when the expansion is the identity and ``Y`` has rank 2 or more.
    """
    if np.ndim(Y) < 2 or samples.n_runs != samples.n_expanded:
        return False
    return bool(np.array_equal(samples.expanded_to_unique, np.arange(samples.n_expanded)))


def analyze(
    samples: SobolSamples,
    Y: Array | IrregularY,
    *,
    estimator: Estimator = DEFAULT_ESTIMATOR,
    n_bootstrap: int = 0,
    conf_level: float = 0.95,
    ci_method: Literal["quantile", "gaussian"] = "quantile",
    key: Array | int | None = None,
    slice_chunk_size: int | None = None,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    keep_replicates: bool = False,
    engine: Literal["jax", "rust"] = "jax",
) -> SobolResult | IrregularResult:
    """Compute Sobol sensitivity indices from model outputs using JAX.

    This is the main entry point of the package. Sobol indices apportion the
    variance of a model output among its input parameters. S1 (first-order) is
    the fraction of output variance explained by each parameter alone. ST
    (total-order) also includes all of that parameter's interactions with the
    other parameters. S2 (second-order) isolates pairwise interactions.

    Every output slice is standardized to mean 0 and unit standard deviation
    over the sample axis before the estimators run, exactly as SALib does. The
    first-order and second-order estimators are uncentred products, so a
    non-zero output mean would otherwise add an error term proportional to
    that mean. The indices are ratios, so the standardization itself moves
    nothing else.

    The function takes the model outputs Y evaluated at the unique rows that
    ``jaxgsa.sobol.sample()`` returned. It rebuilds the expanded Saltelli
    ordering internally and checks it for non-finite values under the
    ``on_invalid`` policy. It then dispatches on ``n_bootstrap``: to the
    fast no-bootstrap path, or to the bootstrap confidence-interval path.

    Those checks read array values on the host, so ``analyze`` cannot be
    traced by ``jax.jit`` or differentiated by ``jax.grad``. Use
    :func:`jaxgsa.sobol.indices` when you need that; it runs the same
    estimators and skips every check.

    Args:
        samples: Result from ``jaxgsa.sobol.sample()`` with the unique
            sample matrix plus expansion metadata.
        Y: Model outputs evaluated at each unique row of
            ``samples.samples``, in the same row order, where
            ``n_runs`` is the unique row count. Accepted shapes:
                ``(n_runs,)``: scalar output, single time step
                ``(n_runs, K)``: K outputs, single time step
                ``(n_runs, T, K)``: K outputs over T time steps
            Indices are computed independently for every (t, k) output slice.
        estimator: Which pair of estimator formulas to use. Every one of
            them converges to the same indices; they differ in how much
            sampling noise they carry at a small ``N``, and in whether they
            can return a value outside ``[0, 1]``.

                ``"saltelli-jansen"`` (default): Sobol'-Mauntz first order,
                Jansen (1999) total order. It is the default because Jansen's
                total-order estimator is a mean of squares, so the point
                estimate of ``ST`` is never negative (it can be NaN), and
                because it is the same pairing SALib
                uses by default, so the two libraries agree out of the box.
                ``"jansen"``: Jansen (1999) for both orders. The point
                estimate of ``ST`` is never negative; ``S1`` can be, and is
                unbounded below (see
                :mod:`jaxgsa.sobol._estimators`).
                ``"janon-monod"``: one self-consistent normaliser shared
                between numerator and denominator. Its asymptotic variance
                is never worse than the classical one.
                ``"martinez"``: the same pairings read as empirical
                correlations.
                ``"mauntz-kucherenko"``: Sobol' et al. (2007) for both
                orders. Same first order as the default.
                ``"azzini-rosati"``: Azzini, Mara and Rosati (2021). It is
                the only scheme that holds ``S1 <= ST`` on every sample on
                which ``ST`` is not NaN, and
                the only one that reads the BA blocks, so it needs a design
                drawn with ``calc_second_order=True``.

            See :mod:`jaxgsa.sobol._estimators` for the formulas and the
            references, and the methods guide for the measured errors.
        n_bootstrap: R, the number of bootstrap resamples used to estimate
            confidence intervals. Set to 0 (default) to skip the bootstrap
            entirely; a few hundred resamples is typically enough for stable
            intervals.
        conf_level: Two-sided confidence level for bootstrap CIs
            (default 0.95).
        ci_method: Bootstrap CI endpoint method. ``"quantile"`` returns
            percentile lower/upper endpoints from the bootstrap draws.
            ``"gaussian"`` returns symmetric gaussian lower/upper endpoints
            from the bootstrap standard deviation around the point estimate.
            Both methods still return lower/upper bounds, not half-widths.
        key: JAX PRNG key for bootstrap randomness. Required when
            ``n_bootstrap > 0``.
        slice_chunk_size: Memory/speed trade-off for batched computation.
            It is the number of (T, K) output slices per vmap batch on both
            paths. ``None`` (the default) derives it from the memory budget
            (:func:`jaxgsa.config.set_memory_budget`). Without a bootstrap, a
            slice costs about ``3 * N * (D + 2)`` elements, and
            ``3 * N * (2D + 2)`` with second order. With a bootstrap the
            resample axis is batched too, and the two widths are chosen
            together. A wide slice batch is faster there, because every slice
            batch draws the resamples again. The input arrays and the final
            result are outside this estimate. Give an integer to cap the
            slice width yourself if you hit device out-of-memory errors; the
            resample width still follows the budget.

            It changes no index beyond floating-point noise. The estimator
            sums over the sample axis, and XLA schedules that reduction
            differently for a different batch width, so two chunk sizes can
            disagree in the last bits of a float32 result.
        on_invalid: What to do about non-finite model outputs. The unit here
            is one Saltelli group, so a single bad value removes the whole
            group of ``D + 2`` (or ``2D + 2``) rows. ``"raise"`` (the default)
            refuses the sample, ``"propagate"`` lets the value reach the
            indices, and ``"drop"`` analyzes the surviving groups. See
            :mod:`jaxgsa._core.invalid`.
        keep_replicates: Keep the per-resample index draws on
            ``result.ci.replicates``, keyed ``"S1"``, ``"ST"`` and (with a
            second-order design) ``"S2"``, each leading with the resample
            axis. The stored ``S2`` draws follow the reported convention:
            symmetrised, with a NaN diagonal, exactly as the ``S2`` point
            estimate is. Off by default, because the draws are ``n_bootstrap``
            copies of every index array.
        engine: Experimental; the name and the place of this keyword can still
            change. ``"jax"`` (default) runs the kernels described here.
            ``"rust"`` runs compiled CPU kernels. The checks, warnings and
            result fields are the same. The point estimates agree to rounding.
            The bootstrap of the Rust engine uses another random generator, so
            the same ``key`` gives different draws, and the intervals agree
            statistically, not digit by digit. It supports
            ``estimator="saltelli-jansen"`` and ``ci_method="quantile"``, and
            not ``keep_replicates`` or ``slice_chunk_size``.
            :func:`jaxgsa.sobol.indices` always uses JAX.
        verbose: If ``True`` (default), print a short summary to stdout: the
            problem and the data, the wall-clock timing, and the top
            parameters by ``ST``. Pass ``False`` for a silent run.
    Returns:
        SobolResult holding:
            S1: first-order indices, shape ``(D,)`` / ``(K, D)`` /
                ``(T, K, D)`` for Y of shape (n,) / (n, K) / (n, T, K)
                respectively
            ST: total-order indices, same shape as S1
            S2: second-order indices with shape ``(..., D, D)``, or None when
                the design was drawn with ``calc_second_order=False``
            S1_conf, ST_conf, S2_conf: ``(2, ...)`` [lower, upper] CI bounds,
                or None when ``n_bootstrap == 0``
            invalid: What the non-finite check found, and what it did

    Raises:
        TypeError: If ``samples`` is not a ``SobolSamples``.
        ImportError: If ``engine`` is ``"rust"`` and this installation
            does not have that engine, or it does not load.
        ValueError: If ``estimator`` is not a known name, or needs the BA
            blocks and the design has none; if ``on_invalid`` is not one of
            the four policies; if
            ``ci_method`` is not ``"quantile"`` or ``"gaussian"``; if
            ``n_bootstrap`` is negative; if ``slice_chunk_size`` is below 1;
            if ``conf_level`` is not in ``(0, 1)``; if the sample holds a
            non-finite value under ``on_invalid="raise"``; if fewer than 2
            Saltelli groups survive a drop; or if ``n_bootstrap > 0`` and the
            surviving ``base_n`` is above ``2**24`` with float32 outputs, where
            the bootstrap's resample counts are not exact. Also if
            ``engine`` is not a known name, or a compiled engine does not support
            one of the other arguments.

    Warns:
        JaxgsaWarning: If an output slice has zero variance, which makes its
            indices NaN. If ``S1`` or ``ST`` of another output is NaN because
            the runs that its denominator uses have equal outputs. If some
            bootstrap draws of an index are NaN and
            the interval leaves them out, with the number of such draws. If
            some point estimates are above 10 in absolute value, with their
            number, inputs and outputs. If some bootstrap draws are above 10
            because they divide by a variance below 1e-5 times the output
            variance, with their number. One warning covers both, and the
            values are kept.
            Under ``on_invalid="skip"`` only the NaN draws are reported.
    """
    require_design(samples, SobolSamples, "jaxgsa.sobol.analyze", "jaxgsa.sobol.sample")
    key = resolve_key(key, "sobol", engine)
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

    from jaxgsa.sobol import _SPEC

    # Which of the two kernels a call needs; see _compiled for the seam.
    kernels = cast(Any, (_analyze_no_bootstrap, _analyze_bootstrap))
    engine_checks = [one_of("engine", engine, ENGINE_NAMES)]
    if engine == "rust":
        from jaxgsa.sobol import _compiled

        kernels = cast(Any, (_compiled.analyze_no_bootstrap, _compiled.analyze_bootstrap))
        reason = _compiled.unsupported_reason(
            estimator=estimator,
            n_bootstrap=n_bootstrap,
            ci_method=ci_method,
            keep_replicates=keep_replicates,
            slice_chunk_size=slice_chunk_size,
        )
        engine_checks.append(
            require(reason is None, f"engine={engine!r} does not support {reason}")
        )
    no_bootstrap_kernel, bootstrap_kernel = kernels

    D = samples.n_params
    # step = rows per Saltelli group: D+2 (first-order only) or 2D+2 (with S2)
    step = _saltelli_step(D, samples.calc_second_order)
    # A Saltelli group [A_i, AB_{i,0}, …, B_i] is one indivisible sampling
    # unit, so the check runs at group granularity: a single bad row condemns
    # the whole block of `step` rows, and a partial group would corrupt the
    # A/B/AB/BA split. The group count comes from the design, not from Y, so
    # it is known before Y is looked at.
    base_n = samples.n_expanded // step
    # Under on_invalid='skip' the check never reads the row map (measured
    # ~0.6 ms of the fixed cost at base_n=16384), so it is built only where
    # it is used.
    unit_of_row = _unit_of_row_for_policy(on_invalid, lambda: np.repeat(np.arange(base_n), step))
    ctx = prepare(
        _SPEC,
        samples.problem,
        Y,
        on_invalid=on_invalid,
        checks=(
            *_estimator_checks(estimator, samples.calc_second_order),
            *bootstrap_checks(n_bootstrap, ci_method, conf_level, key),
            positive_int("slice_chunk_size", slice_chunk_size),
            *engine_checks,
        ),
        n_expected=int(samples.samples.shape[0]),
        expand=(
            None
            if _expansion_is_identity(samples, Y)
            else samples.expand_outputs
            if engine == "jax"
            else samples._expand_on_host
        ),
        n_units=base_n,
        unit_of_row=unit_of_row,
        # The Saltelli layout groups units contiguously, step rows each.
        unit_stride=step,
        # Y is checked expanded, but the caller passed one output per unique
        # run. Report the rows they hold, not the expanded ones.
        row_labels=samples.expanded_to_unique,
        min_kept=2,
        # Under on_invalid='skip' the check never reads the expanded rows, so
        # the expansion is deferred to the estimator, which fuses the gather
        # into the scalar front half (see _get_fused_scalar_indices). Every
        # other policy expands here, inside prepare.
        engine=engine,
    )
    # The estimator reads the expanded layout, and its scalar fast path
    # branches on Y's own rank, so this is ctx.Y and not ctx.Y3.
    Y = ctx.Y
    invalid = ctx.invalid
    _, T, K = ctx.Y3.shape
    layout = ctx.layout
    keep = ctx.keep
    deferred_expand = ctx.deferred_expand
    check_near_constant = ctx.policy != "skip"
    zero_mask = ctx.zero_mask
    rust, columns = ctx.rust, ctx.columns
    # ctx.Y3 is a promoted copy of Y whenever Y has rank 1 or 2. Nothing below
    # reads it, so the context is dropped here instead of holding that copy
    # alive through the estimator.
    del ctx
    if not keep.all():
        trailing = Y.shape[1:]
        # Boolean indexing gives a variable-length result, which JAX cannot
        # trace, so the compaction round-trips through NumPy.
        grouped = np.asarray(Y).reshape(base_n, step, *trailing)[keep]
        Y = grouped.reshape(-1, *trailing)
        Y = jnp.asarray(Y) if rust is None else Y

    # on_invalid='skip' held the expansion back from the preamble (see
    # Context.deferred_expand). A scalar analysis without a bootstrap
    # fuses the gather into the estimator front half -- measured ~2.2x
    # faster than the eager expansion, the gather becoming part of one
    # executed graph instead of one pass over the expanded array. Wide
    # layouts run slower fused (measured), and the bootstrap resamples from
    # the expanded rows, so both expand eagerly here: the same thing prepare
    # would have done, one dispatch earlier in the pipeline.
    expand_map = None
    if deferred_expand is not None:
        if n_bootstrap == 0 and keep.all() and layout is YLayout.SCALAR:
            expand_map = samples._expanded_to_unique_jax
        else:
            Y = deferred_expand(Y)

    # The outputs are standardized inside _separate_output_values, which both
    # paths below reach, so there is nothing to do to Y here.
    t0 = _verbose.tic()
    if rust is not None:
        columns = Columns.of(rust, Y) if columns is None else columns
        no_bootstrap_kernel, bootstrap_kernel = (
            partial(k, rust=rust, columns=columns) for k in kernels
        )
    large_draws = None
    if n_bootstrap > 0:
        assert key is not None  # checked above, in checks=
        result, large_draws = bootstrap_kernel(
            samples,
            Y,
            estimator=estimator,
            n_bootstrap=n_bootstrap,
            conf_level=conf_level,
            ci_method=ci_method,
            key=key,
            slice_chunk_size=slice_chunk_size,
            invalid=invalid,
            keep_replicates=keep_replicates,
            check_near_constant=check_near_constant,
        )
    else:
        result = no_bootstrap_kernel(
            samples,
            Y,
            slice_chunk_size=slice_chunk_size,
            estimator=estimator,
            invalid=invalid,
            expand_map=expand_map,
        )

    if rust is not None:
        variance = to_device(_compiled.output_variance(rust, Y, cast(Columns, columns)))
    else:
        # The bootstrap has computed it already, unless its resamples ran in blocks.
        variance = result.variance
        if variance is None:
            variance = _output_variance(Y, expand_map)
        if np.isinf(np.asarray(variance)).any():
            # The squares overflowed. The variance itself can still fit the dtype.
            scale = _moments.overflow_scale(Y)
            variance = _moments.undo_scale(_output_variance(Y * scale, expand_map), scale, 2)
    result = dataclasses.replace(result, variance=variance)
    if check_near_constant:
        _warn_unusable(result, zero_mask, large_draws)

    if verbose:
        elapsed = _verbose.stop(t0, result.S1, result.ST)
        if engine != "jax":
            notes = [f"engine: {engine}"]
        else:
            # The same resolvers the kernels ran, on the same shapes: cheap
            # arithmetic, reported rather than re-derived by hand.
            shape = (int(Y.shape[0]) // step, D, samples.calc_second_order, Y.dtype.itemsize)
            budgeted = "resolved from the memory budget"
            origin = "user-set" if slice_chunk_size is not None else budgeted
            if n_bootstrap > 0:
                cs, rs = resolve_bootstrap_widths(
                    slice_chunk_size, T * K, n_bootstrap, *shape, estimator
                )
                # Not a keyword: an internal width, always from the memory budget.
                extra = [f"bootstrap resamples per call: {rs} ({budgeted})"]
            else:
                cs = resolve_point_chunk_size(slice_chunk_size, T * K, *shape)
                extra = []
            notes = [f"slice_chunk_size: {cs} ({origin})", *extra]
        notes.append(f"estimator: {estimator}")
        _verbose.analysis_summary(
            method="jaxgsa.sobol.analyze",
            problem=samples.problem,
            n_runs=int(samples.n_runs),
            T=T,
            K=K,
            invalid=invalid,
            timings=[("estimators (includes compile on the first call)", elapsed)],
            notes=notes,
            index_name="ST",
            values=result.ST,
            conf=result.ST_conf,
        )
    return result
