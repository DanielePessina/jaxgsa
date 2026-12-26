"""HSIC index estimators for kernel-based sensitivity analysis.

The estimators compute R2-HSIC (normalized first-order) and Total HSIC
indices from arbitrary (X, Y) sample pairs. They use Gaussian RBF kernels
and pick the bandwidth with the median heuristic. A caller's ``bandwidth``
multiplies that heuristic rather than replacing it, so every width carries
the scale of its own variable and the indices are invariant under
``Y -> a*Y + b`` and under a rescaling of any input.

Array shape conventions used throughout:
    N  — number of samples
    D  — number of parameters
    T  — number of time steps (singleton-squeezed when absent)
    K  — number of output variables (singleton-squeezed when absent)

Total HSIC uses augmented kernels k*(x,x') = 1 + k_c(x,x') per Larsen &
Alexanderian (2026), where k_c is the centered kernel. The product of
augmented kernels captures all interaction orders, not just the highest.
This gives correct total indices for additive models.

No bootstrap. HSIC is the only index method here that offers no
``n_bootstrap``, and the omission is deliberate rather than unfinished work.
The uncertainty statement HSIC already makes is the permutation ``p_value``:
it resamples the pairing between ``x_i`` and ``Y`` under the null of
independence and reports where the measured index falls in that null. A row
bootstrap would answer the same question about the same quantity, and worse.
The index is a V-statistic, a double sum over all N^2 sample pairs, so
resampling rows with replacement duplicates rows and the duplicates land on
the diagonal of the kernel matrix, where the kernel is exactly 1. The
resampled statistic is therefore biased upward by construction, and its
spread mixes that bias with the sampling variability it was meant to
measure. So HSIC reports a p-value and no interval, and ``key`` is still
required — the permutation test draws randomness even though nothing here
bootstraps.

References:
    Gretton, Bousquet, Smola & Schölkopf (2005). Measuring statistical
    dependence with Hilbert-Schmidt norms. ALT 2005, LNCS 3734:63-77.
    (The ``tr(KHLH)/n^2`` V-statistic estimator used here is from this
    paper, not from Gretton et al.'s separate JMLR 6:2075-2129 paper on
    kernel independence tests.)
    Da Veiga (2015). Global sensitivity analysis with dependence measures.
    J. Stat. Comput. Simul. 85(7):1283-1305, doi 10.1080/00949655.2014.945932.
    Larsen & Alexanderian (2026). arXiv:2603.00849.
"""

from __future__ import annotations

import math
import warnings
from functools import partial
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
from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.bootstrap import draw_width, map_draws
from jaxgsa._core.dispatch import AnyArray
from jaxgsa._core.engines import ENGINE_NAMES
from jaxgsa._core.entry import (
    Context,
    _user_stacklevel,
    at_least,
    one_of,
    prepare,
    require,
)
from jaxgsa._core.host import Columns, resolve_key
from jaxgsa._core.invalid import OnInvalid
from jaxgsa._core.irregular import (
    IrregularResult,
    IrregularY,
    _fwd_kwargs,
    _is_irregular_y,
    analyze_irregular,
)
from jaxgsa._core.precision import is_traced, runs_on_cpu, x64_enabled
from jaxgsa._core.threads import BLOCKS_PER_WORKER, map_blocks, usable_cpus
from jaxgsa._core.transforms import cdf_to_unit_interval
from jaxgsa._core.validation import (
    _is_constant_slice,
    _prepare_Y,
    _validate_output,
    _zero_variance_mask,
    as_key,
    to_device,
)
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.hsic._bands import hsic_sums
from jaxgsa.hsic._blood import hsic_values
from jaxgsa.hsic._result import HSICResult
from jaxgsa.problem import Problem

# Keyword-only parameters the irregular engine forwards unchanged to the
# per-channel recursive analyze() calls. verbose is excluded:
# the engine owns it.
_IRREGULAR_KWARGS = ("n_perms", "key", "bandwidth", "on_invalid", "engine")

_MIN_SAMPLES = 4

_UINT_BY_ITEMSIZE: dict[int, type] = {2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}
"""Unsigned integer type of the same width as a float type, by byte count."""


def _linear_quantile_plan(q: float, n_elements: int) -> tuple[int, int, Array]:
    """Reproduce the index and weight arithmetic of ``jnp.quantile``.

    ``jnp.quantile(a, q)`` with the default ``method="linear"`` reads two
    order statistics of the sorted array and blends them. The position
    ``q * (n - 1)`` is computed in the dtype ``q`` promotes to, which for a
    bare Python float is the default float dtype, and only the finished
    value is cast back to the dtype of ``a``. So the rounding of that
    product is part of the answer, and it is the *default* float dtype that
    decides it, not the dtype of ``a``. This helper repeats exactly that
    arithmetic on the host, which is possible because both ``q`` and the
    element count are static.

    Taking the dtype from ``a`` instead breaks the match. With x64 on and a
    ``float32`` ``a`` of about ``2^23`` elements or more, the target
    position is a half-integer that ``float32`` cannot hold: ``jnp.quantile``
    still computes ``8390655.5`` in ``float64`` and returns ``8390656.0``,
    while a ``float32`` plan collapses to the single rank ``8390655`` and
    returns ``8390655.0``. The float32 rounding at that size is
    ``jnp.quantile``'s own, and reproducing it is this helper's job.

    Args:
        q: Quantile in [0, 1], as a Python float.
        n_elements: Number of elements the quantile is taken over.

    Returns:
        ``(low_rank, high_rank, high_weight)``. The ranks are 0-based
        positions into the ascending sort, and the weight is the share of the
        higher of the two, a scalar of the default float dtype.
    """
    dtype = jnp.result_type(float)
    pos = np.asarray(q, dtype=dtype) * np.asarray(n_elements - 1, dtype=dtype)
    low = np.floor(pos)
    high = np.ceil(pos)
    high_weight = np.asarray(pos - low, dtype=dtype)
    return int(low), int(high), jnp.asarray(high_weight)


_MAX_N_32BIT = 65_535
"""Largest N whose ``N^2`` pair count fits a ``uint32``, the x64-off counter."""


def _count_dtype() -> DTypeLike:
    """Return the integer dtype that counts the ``N^2`` pairs of the median heuristic.

    Asking for ``int64`` while ``jax_enable_x64`` is off makes JAX truncate to
    ``int32`` and emit a ``UserWarning`` on every call, so the dtype follows
    the mode. Without x64 the count is unsigned: ``int32`` overflows once
    ``N^2`` passes ``2^31 - 1`` (``N > 46,340``), but ``uint32`` holds every
    count up to ``N = 65,535``. :func:`_check_sample_size` refuses larger N.
    All counts and ranks are non-negative and nothing subtracts them, so the
    unsigned type changes no result.

    Returns:
        ``jnp.int64`` in x64 mode, otherwise ``jnp.uint32``.
    """
    return jnp.int64 if x64_enabled() else jnp.uint32


def _check_sample_size(n: int) -> None:
    """Refuse a sample too large for the 32-bit pair count of the median heuristic.

    N is a static shape, so the check also works under ``jit``. It runs
    before any kernel is built.

    Args:
        n: Number of samples.

    Raises:
        ValueError: If x64 is off and ``n`` exceeds 65,535.
    """
    if n > _MAX_N_32BIT and not x64_enabled():
        raise ValueError(
            f"jaxgsa.hsic: N = {n} is too large without x64; the median-heuristic "
            f"bandwidth counts all N^2 sample pairs, and that count only fits 32 bits "
            f"for N <= {_MAX_N_32BIT}. Enable x64 (64-bit integers and floats) with "
            'jax.config.update("jax_enable_x64", True), or thin the sample. At this N '
            "the dense (N, N) kernels need many GB of memory anyway."
        )


def _pair_boundaries(y: Array, t: Array) -> tuple[Array, Array]:
    """Find, in every row, where the squared distances cross a threshold.

    ``y`` is sorted ascending. In row ``i`` the value
    ``fl((y_j - y_i)^2)`` does not decrease as ``j`` moves away from ``i`` in
    either direction. Floating-point subtraction and squaring both round
    monotonically, so the claim holds exactly, not just in real arithmetic.
    The entries ``<= t`` of a row are therefore one contiguous block around
    the diagonal, and two binary searches find its ends.

    Args:
        y: Sorted values, shape ``(N,)``.
        t: Scalar threshold of the same dtype, not NaN.

    Returns:
        ``(right, left)`` integer arrays of shape ``(N,)``. ``right[i]`` is
        the first ``j >= i`` with ``d2(i, j) > t`` (``N`` if none).
        ``left[i]`` is the first ``j <= i`` with ``d2(i, j) <= t``. Row ``i``
        holds ``right[i] - left[i]`` entries ``<= t``, the diagonal included.
    """
    n = y.shape[0]
    i = jnp.arange(n, dtype=jnp.int32)

    def d2(j: Array) -> Array:
        return (y[j] - y) ** 2

    # A rolled loop, not a Python unroll: this runs inside a bisection that is
    # itself inlined once per input, and unrolling made the first call
    # compile for tens of seconds at N = 1024.
    def body(_: Array, carry: tuple[Array, Array, Array, Array]) -> tuple[Array, ...]:
        right_lo, right_hi, left_lo, left_hi = carry
        active = right_lo < right_hi
        mid = (right_lo + right_hi) // 2
        ok = d2(jnp.minimum(mid, n - 1)) <= t
        right_lo = jnp.where(active & ok, mid + 1, right_lo)
        right_hi = jnp.where(active & ~ok, mid, right_hi)

        active = left_lo < left_hi
        mid = (left_lo + left_hi) // 2
        ok = d2(mid) <= t
        left_hi = jnp.where(active & ok, mid, left_hi)
        left_lo = jnp.where(active & ~ok, mid + 1, left_lo)
        return right_lo, right_hi, left_lo, left_hi

    init = (i, jnp.full((n,), n, dtype=jnp.int32), jnp.zeros((n,), dtype=jnp.int32), i)
    right_lo, _, left_lo, _ = jax.lax.fori_loop(0, n.bit_length(), body, init)
    return right_lo, left_lo


def _pairwise_quantile_by_selection(x: Array, q: float, *, skip_zero: bool = False) -> Array:
    """Take a linear quantile of all ``N^2`` squared distances without forming them.

    This returns bit for bit what ``jnp.quantile`` returns on
    ``(x[:, None] - x[None, :]) ** 2``, but it never builds the ``(N, N)``
    matrix. After one sort of ``x``, every row of that matrix is
    unimodal around its diagonal entry (see :func:`_pair_boundaries`), so the
    number of entries ``<= t`` costs ``O(N log N)``. A bisection over the bit
    pattern of the answer then finds the exact order statistic. Squared
    distances are non-negative, so the raw bit pattern is already ordered
    like the value. The pair set is the full matrix: the ``N`` zero
    diagonal entries and both copies of each pair.

    NaN follows ``jnp.quantile``. Any NaN or infinity in ``x`` puts a NaN in the
    distance matrix (``inf - inf`` on the diagonal), so the result is NaN.
    The selection is not differentiable.

    Args:
        x: Values, shape ``(N,)``.
        q: Quantile in [0, 1], as a Python float.
        skip_zero: If true, ignore the zero-distance pairs (the diagonal and
            tied values) and return the median of the non-zero pairs. ``q``
            is then not used for columns with tied values. For a column with
            no ties the result equals the ``q`` quantile, bit for bit. If
            every pair is zero, the result is 0.

    Returns:
        Scalar quantile, in the dtype of ``x``.

    Raises:
        TypeError: If the float width of ``x`` has no unsigned integer
            counterpart.
    """
    itemsize = jnp.dtype(x.dtype).itemsize
    if itemsize not in _UINT_BY_ITEMSIZE:
        raise TypeError(f"cannot select order statistics of dtype {x.dtype}")
    uint = _UINT_BY_ITEMSIZE[itemsize]
    n_bits = itemsize * 8
    n = x.shape[0]
    count_dtype = _count_dtype()

    finite = jnp.all(jnp.isfinite(x))
    y = jnp.sort(jax.lax.stop_gradient(x))
    inf_bits = jax.lax.bitcast_convert_type(jnp.asarray(jnp.inf, dtype=x.dtype), uint)
    one = jnp.asarray(1, dtype=uint)

    def count_at_or_below(bits: Array) -> tuple[Array, Array, Array]:
        # Patterns above infinity are NaN. Every entry is below them, which
        # is the same count as at infinity.
        t = jax.lax.bitcast_convert_type(jnp.minimum(bits, inf_bits), x.dtype)
        right, left = _pair_boundaries(y, t)
        return jnp.sum((right - left).astype(count_dtype)), right, left

    def select(rank: int | Array) -> Array:
        """Return the bit pattern of the entry at 0-based ``rank``."""
        r = jnp.asarray(rank, dtype=count_dtype)

        def step(k: Array, ans: Array) -> Array:
            cand = ans | (one << (n_bits - 2 - k).astype(uint))
            below, _, _ = count_at_or_below(cand - one)
            return jnp.where(below <= r, cand, ans)

        # The sign bit is never set: every entry is non-negative.
        return jax.lax.fori_loop(0, n_bits - 1, step, jnp.zeros((), dtype=uint))

    low_rank, high_rank, high_weight = _linear_quantile_plan(q, n * n)
    low_r: int | Array = low_rank
    high_r: int | Array = high_rank
    n_zero: Array | None = None
    if skip_zero:
        # Zero distances: the N diagonal entries plus every tied pair.
        n_zero = count_at_or_below(jnp.zeros((), dtype=uint))[0]
        n_nonzero_pairs = (jnp.asarray(n * n, dtype=count_dtype) - n_zero) // 2
        is_tie_free = n_zero == n
        # The non-zero entries fill the top of the sorted array, each twice.
        # Positions Z + M - 1 and Z + M, weight 1/2, give their median.
        dyn_low = n_zero + n_nonzero_pairs - 1
        low_r = jnp.where(is_tie_free, jnp.asarray(low_rank, dtype=count_dtype), dyn_low)
        high_r = jnp.where(is_tie_free, jnp.asarray(high_rank, dtype=count_dtype), dyn_low + 1)
        high_weight = jnp.where(
            is_tie_free, high_weight, jnp.asarray(0.5, dtype=high_weight.dtype)
        )
    lo_bits = select(low_r)
    low_value = jax.lax.bitcast_convert_type(lo_bits, x.dtype)

    # The next distinct value above ``low_value`` sits at a row boundary:
    # the first entry past the block of entries ``<= low_value``.
    n_at_or_below, right, left = count_at_or_below(lo_bits)
    top = jnp.asarray(jnp.inf, dtype=x.dtype)
    right_next = jnp.where(right < n, (y[jnp.minimum(right, n - 1)] - y) ** 2, top)
    left_next = jnp.where(left > 0, (y[jnp.maximum(left - 1, 0)] - y) ** 2, top)
    next_value = jnp.minimum(jnp.min(right_next), jnp.min(left_next))
    high_value = jnp.where(
        n_at_or_below >= jnp.asarray(high_r, dtype=count_dtype) + 1, low_value, next_value
    )
    if n_zero is not None:
        # Every pair is zero: no non-zero distance exists. Return 0.
        all_zero = n_zero == jnp.asarray(n * n, dtype=count_dtype)
        low_value = jnp.where(all_zero, 0.0, low_value)
        high_value = jnp.where(all_zero, 0.0, high_value)

    blended = jnp.quantile(jnp.stack([low_value, high_value]), high_weight)
    return jnp.where(finite, blended, jnp.nan)


def _median_bandwidth_sq(x: Array) -> Array:
    """Compute the median-heuristic squared bandwidth for one variable.

    The median heuristic takes the median of the non-zero pairwise squared
    distances. For a column with no tied values these are the
    ``M = (N^2 - N) / 2`` off-diagonal pairs. Zero distances (the diagonal and
    tied values) carry no information about the spread of the sample, and an
    atom holding more than half of the pairs would otherwise pull the median
    to 0 and collapse the kernel to an equality test. A column with
    near-ties (not exact ones) can still collapse; :func:`_warn_collapsed_median`
    warns about it.

    Building the strict upper triangle to do that costs two index arrays and a
    gathered copy. It is not needed: the diagonal zeros are the *smallest*
    entries of the full ``(N, N)`` matrix, so they only shift the target
    position in the sorted array, and a quantile of the full matrix reaches the
    same value.

    Derivation. Sort all ``N^2`` entries. The N zeros occupy positions
    ``0 .. N-1``. Each off-diagonal value appears twice, so the j-th smallest
    upper-triangle value (0-based) occupies positions ``N + 2j`` and
    ``N + 2j + 1``. Write ``S = N + M = (N^2 + N) / 2``.

    - M odd: the upper-triangle median is element ``j = (M - 1) / 2``, which
      occupies positions ``S - 1`` and ``S``. Any position in ``[S-1, S]``
      selects it.
    - M even: the median averages elements ``j = M/2 - 1`` and ``j = M/2``,
      which end at position ``S - 1`` and start at position ``S``. Linear
      interpolation at position ``S - 0.5`` returns exactly that average.

    Position ``S - 0.5`` therefore serves both parities, and a linear-
    interpolated quantile puts the target at ``q * (N^2 - 1)``. Solving for q
    and substituting S gives the expression below. It reproduces
    ``jnp.median`` of the strict upper triangle exactly at every N tested from
    4 to 1024.

    The quantile is taken by selection rather than by sorting — see
    :func:`_pairwise_quantile_by_selection`, which returns exactly what
    ``jnp.quantile`` would return and is roughly 40x faster here.

    Args:
        x: Values for one variable, shape ``(N,)``.

    The median is 0 only when every pair is tied, that is for a constant
    column. Then 1 is returned instead, so the width is never 0; the kernel of
    a constant column is all ones at any width. There is no other floor. An
    absolute floor (it was 1e-20) stops the width from scaling with a
    variable whose spread is below about 1e-10, and the indices then change.

    Returns:
        Scalar median of the non-zero squared distances, or 1 for a constant
        column. NaN if ``x`` holds a non-finite value.
    """
    N = x.shape[0]
    q = (N**2 + N - 1) / (2 * (N**2 - 1))
    median = _pairwise_quantile_by_selection(x, q, skip_zero=True)
    return jnp.where(median == 0, 1.0, median)


def _center_kernel(K: Array) -> Array:
    """Center a kernel matrix: K_c = HKH where H = I - (1/n)11^T.

    Args:
        K: Kernel matrix, shape ``(N, N)``.

    Returns:
        Centered kernel matrix, shape ``(N, N)``.
    """
    row_mean = jnp.mean(K, axis=1, keepdims=True)
    col_mean = jnp.mean(K, axis=0, keepdims=True)
    grand_mean = jnp.mean(K)
    return K - row_mean - col_mean + grand_mean


def _hsic_v(K: Array, L: Array) -> Array:
    """Compute the biased V-statistic HSIC estimate for two kernels.

    The trace formula below avoids forming explicit centering matrices:
        HSIC = U/n^2 - 2V/n^3 + W/n^4
    where U = sum(K*L), V = sum(colsums(K)*colsums(L)), W = sum(K)*sum(L).

    Args:
        K: Kernel matrix, shape ``(N, N)``.
        L: Kernel matrix, shape ``(N, N)``.

    Returns:
        Scalar HSIC value.
    """
    n = K.shape[0]
    n_f = jnp.asarray(n, dtype=K.dtype)
    U = jnp.sum(K * L)
    col_K = jnp.sum(K, axis=0)
    col_L = jnp.sum(L, axis=0)
    V = jnp.dot(col_K, col_L)
    W = jnp.sum(K) * jnp.sum(L)
    return U / n_f**2 - 2.0 * V / n_f**3 + W / n_f**4


def _build_one_kernel(x: Array, bandwidth: float) -> Array:
    """Build a Gaussian RBF kernel matrix for one variable.

    ``bandwidth`` is a multiplier on the median heuristic, not a width: the
    resolved squared bandwidth is ``bandwidth**2 * median_sq``, so a
    multiplier of exactly 1.0 uses the heuristic itself, bit for bit. The
    heuristic already carries the scale of ``x``, so the kernel -- and every
    index built from it -- is unchanged under ``x -> a*x + b``.

    Args:
        x: Values for one variable, shape ``(N,)``.
        bandwidth: Positive multiplier on the median-heuristic bandwidth.

    Returns:
        Kernel matrix, shape ``(N, N)``.
    """
    return _kernel_from_median(x, _median_bandwidth_sq(x), bandwidth)


def _kernel_from_median(x: Array, median_sq: Array, bandwidth: float) -> Array:
    """Build a Gaussian RBF kernel matrix from a known median squared distance.

    Args:
        x: Values for one variable, shape ``(N,)``.
        median_sq: Median-heuristic squared bandwidth of ``x``, a scalar.
        bandwidth: Positive multiplier on the median-heuristic bandwidth.

    Returns:
        Kernel matrix, shape ``(N, N)``.
    """
    sigma_sq = jnp.asarray(bandwidth, dtype=x.dtype) ** 2 * median_sq
    return jnp.exp(-((x[:, None] - x[None, :]) ** 2) / (2.0 * sigma_sq))


def _hsic_centered(Kc: Array, Lc: Array) -> Array:
    """Compute the V-statistic HSIC from two centred kernels.

    With ``H = I - (1/n) 1 1^T``, ``tr(K H L H) = sum(HKH * HLH)``, so the
    estimate of :func:`_hsic_v` is one elementwise product sum once both
    kernels are centred. It needs one pass over each matrix instead of
    three, and it does not subtract three large sums from each other, so
    float32 keeps its digits. Measured on Ishigami with a dummy fourth input
    at ``N = 128, 2048, 4096``: every float32 ``R2`` is within ``3e-6``
    relative of float64, the dummy input (``R2`` down to ``6e-4``)
    included, and a reorder of the sample rows moves an index by at most
    ``2e-7``. An output with one or a few rare events is the exception: its
    float32 total-order index can be wrong (see the HSIC guide).

    Args:
        Kc: Centred kernel matrix, shape ``(N, N)``.
        Lc: Centred kernel matrix, shape ``(N, N)``.

    Returns:
        Scalar HSIC value.
    """
    n = Kc.shape[-1]
    return jnp.sum(Kc * Lc) / jnp.asarray(n, dtype=Kc.dtype) ** 2


class _Plan(NamedTuple):
    """How many ``(N, N)`` input-side matrices each pass keeps live at once.

    Attributes:
        input_chunk: Centred input kernels held during the R2 and
            permutation pass.
        total_chunk: Complement products held during the total-index pass.
    """

    input_chunk: int
    total_chunk: int


_R_FIXED_MATRICES = 4
"""Matrices the first-order pass holds besides the input chunk: the centred
output kernel, one kernel being built and its transients. Calibrated against
the peak process RSS at ``N = 4096``, which sits about two matrices above
XLA's own temp-buffer estimate."""

_T_FIXED_MATRICES = 6
"""Matrices the total-index pass holds besides the chunk: the running prefix,
one augmented kernel being built, the full product, the centred output kernel
and transients. Calibrated against the peak process RSS at ``N = 4096``."""


def _plan(d: int, n: int, itemsize: int) -> _Plan:
    """Size the chunks of the two passes from the memory budget.

    The working set of each pass is a fixed number of ``(N, N)`` matrices plus
    one per chunk member, so the budget of :func:`get_memory_budget` gives the
    chunk widths directly. Every width is at least 1: the estimator needs a
    few ``(N, N)`` matrices whatever the budget, and a budget below that is
    exceeded by those few.

    Args:
        d: Number of inputs.
        n: Number of samples.
        itemsize: Bytes per float.

    Returns:
        The chunk widths.
    """
    n_mat = get_memory_budget() // (n * n * itemsize)
    input_chunk = max(1, min(d, n_mat - _R_FIXED_MATRICES))
    total_chunk = max(1, min(d, n_mat - _T_FIXED_MATRICES))
    return _Plan(input_chunk, total_chunk)


def _pad_columns(X: Array, medians: Array, chunk: int) -> tuple[Array, Array, int]:
    """Pad the inputs with constant columns to a whole number of chunks.

    A constant column has an all-ones kernel, whose centred form is exactly
    0. So a padded column adds an exact 0 to the first-order pass, whose
    results for it are dropped anyway, and an augmented kernel of exactly 1
    to the total-index products, which leaves them unchanged.

    Args:
        X: Inputs on the unit interval, shape ``(N, D)``.
        medians: Median-heuristic squared bandwidths, shape ``(D,)``.
        chunk: Inputs per chunk.

    Returns:
        ``(X_pad, medians_pad, n_chunks)``.
    """
    n, d = X.shape
    n_chunks = -(-d // chunk)
    pad = n_chunks * chunk - d
    X_pad = jnp.concatenate([X, jnp.zeros((n, pad), dtype=X.dtype)], axis=1)
    medians_pad = jnp.concatenate([medians, jnp.ones((pad,), dtype=medians.dtype)])
    return X_pad, medians_pad, n_chunks


def _centered_kernel(x: Array, median_sq: Array, bandwidth: float) -> Array:
    """Build the centred Gaussian kernel ``HKH`` of one variable.

    The kernel is symmetric, so its column means are its row means and one
    reduction gives both. Nothing forces the raw kernel to be written out:
    XLA may fuse the exponential into the reduction and into whatever reads
    the result.

    Args:
        x: Values for one variable, shape ``(N,)``.
        median_sq: Median-heuristic squared bandwidth of ``x``, a scalar.
        bandwidth: Positive multiplier on the median-heuristic bandwidth.

    Returns:
        Centred kernel matrix, shape ``(N, N)``.
    """
    K = _kernel_from_median(x, median_sq, bandwidth)
    r = jnp.mean(K, axis=1)
    return K - r[:, None] - r[None, :] + jnp.mean(r)


def _column(X: Array, medians: Array, j: Array) -> tuple[Array, Array]:
    """Read column ``j`` and its median behind an optimisation barrier.

    Inside a loop ``j`` is traced. Without the barrier XLA fuses the dynamic
    slice into the ``(N, N)`` exponential that reads it, and the fused loop
    no longer vectorises: building one kernel inside a ``fori_loop`` measured
    56 ms at ``N = 4096`` against 8 ms with the column read out first.

    Args:
        X: Samples, shape ``(N, C)``.
        medians: Median-heuristic squared bandwidths, shape ``(C,)``.
        j: Column index (may be traced).

    Returns:
        ``(x, median_sq)``: the column, shape ``(N,)``, and its median.
    """
    return jax.lax.optimization_barrier((X[:, j], medians[j]))


def _out_kernel(Y_cols: Array, y_med: Array, t: Array, bandwidth: float) -> Array:
    """Build the centred kernel of output slice ``t``.

    The barrier stops XLA fusing the kernel build into the reductions that
    read it, which would recompute the exponential inside each of them. The
    kernel is read many times per slice, so materialising it once is cheaper.

    Args:
        Y_cols: Output columns, shape ``(N, total)``.
        y_med: Median-heuristic squared bandwidths, shape ``(total,)``.
        t: Slice index (may be traced).
        bandwidth: Multiplier on the median-heuristic bandwidth.

    Returns:
        Centred output kernel, shape ``(N, N)``.
    """
    y, med = _column(Y_cols, y_med, t)
    return jax.lax.optimization_barrier(_centered_kernel(y, med, bandwidth))


@jax.jit
def _scaled_outputs(Y_cols: Array) -> tuple[Array, Array]:
    """Scale each output column by a power of 2, and find the constant ones.

    The power of 2 brings the spread of each column into [0.5, 1)
    (:func:`jaxgsa._core.moments.power_of_two_scale`). It multiplies every
    value exactly, the median heuristic scales with the column, and so the
    kernel does not change. What it prevents is float underflow and overflow
    of the squared distances. In float32 a spread below about 1e-19 squares
    to below the smallest normal float, which XLA on CPU flushes to 0, and a
    spread above about 1e19 squares to infinity. No gradient flows through
    the scale, so the gradient is still taken at a frozen bandwidth.

    The zero-variance mask is the test the zero-variance warning makes
    (:func:`jaxgsa._core.validation._zero_variance_mask`), on the caller's
    values, so the indices are NaN exactly on the slices the warning names.

    Args:
        Y_cols: Output columns, shape ``(N, total)``.

    Returns:
        ``(Y_scaled, zero_var)``, shapes ``(N, total)`` and ``(total,)``.
    """
    scale = _moments.power_of_two_scale(Y_cols, axis=0)
    return Y_cols * scale[None, :], _zero_variance_mask(Y_cols)


@jax.jit
def _column_medians(V: Array) -> Array:
    """Return the median-heuristic squared bandwidth of each row of ``V``."""
    return jax.vmap(_median_bandwidth_sq)(V)


def _medians(X_unit: Array, Y_cols: Array) -> tuple[Array, Array]:
    """Return the median-heuristic squared bandwidths of every input and output.

    The variables are independent, and XLA runs the selection on one core, so
    each variable is a task of its own.

    Args:
        X_unit: Inputs mapped to the unit interval, shape ``(N, D)``.
        Y_cols: Output columns, shape ``(N, total)``.

    Returns:
        ``(x_med, y_med)``, shapes ``(D,)`` and ``(total,)``.
    """
    # One variable holds a few vectors of N values, each at most 8 bytes wide.
    pick = partial(map_blocks, _column_medians, (), bytes_per_task=100 * X_unit.shape[0], size=1)
    return pick(X_unit.T), pick(Y_cols.T)


def _tie_tolerance(n: int, x_dtype: DTypeLike, y_dtype: DTypeLike) -> float:
    """Tie tolerance of the permutation test, as a share of the HSIC scale.

    A permutation counts when its HSIC is at least the unpermuted one minus
    this tolerance times ``sqrt(HSIC(x, x) * HSIC(y, y))``. Inputs and outputs
    with repeated values (0/1 flags, categories, counts) give many
    permutations that tie with the unpermuted HSIC in exact arithmetic.
    Without the tolerance, rounding decided each tie, and the p-value came
    out too small.

    The numbers bound the rounding spread of exact ties, measured on CPU
    against integer counts for bandwidth multipliers up to 50. The spread was
    at most ``8800 * eps / n`` for n < 64, and ``250 * eps / n`` for n from 64
    to 4096. XLA adds the terms of a small matrix in one long run and those
    of a larger one in blocks, which rounds less. A wide tolerance is not
    safe either: two different values of the HSIC of 0/1 data can differ by
    only about ``1 / n**3``, and float32 cannot always tell them apart.

    Args:
        n: Number of samples.
        x_dtype: Dtype of the input kernels.
        y_dtype: Dtype of the output kernel. The coarser dtype of the two sets
            the rounding.

    Returns:
        The tolerance.
    """
    eps = max(float(jnp.finfo(x_dtype).eps), float(jnp.finfo(y_dtype).eps))
    return (2.0**14 if n < 64 else 2.0**10) * eps / n


_INPUT_RANK = 24
"""Columns of an input factor. A uniform input needs about 16 in float64."""

_OUTPUT_RANKS = (32, 64, 128)
"""Widths of an output factor. The permutation loop runs at the smallest one
that holds the kernel. In float64 a normal output needs about 23, a lognormal
one 49 and a Cauchy one 107."""

_MIN_PERM_BLOCK = 16
"""Fewest permutations in one block. Each block computes its output factor again,
which takes about as long as 3 permutations."""

_MAX_PERM_BLOCK = 256
"""Most permutations in one block. All draws of a block are held at once."""

_FACTOR_MIN_N = 512
"""Fewest samples for the factors. Below it they save less than 20 ms a call and
add about 0.3 s to the first one."""


def _kernel_factor(
    x: Array, median_sq: Array, bandwidth: float, max_rank: int
) -> tuple[Array, Array, Array, Array]:
    """Write the centred Gaussian kernel of one variable as ``G @ G.T``.

    A Gaussian kernel of one variable has few eigenvalues above rounding
    error, so a Cholesky factorisation with pivoting reaches it in a few
    columns. Rows with equal values get equal rows of ``G``, so permutations
    that tie in exact arithmetic still tie up to rounding.

    Args:
        x: Values for one variable, shape ``(N,)``.
        median_sq: Median-heuristic squared bandwidth of ``x``, a scalar.
        bandwidth: Positive multiplier on the median-heuristic bandwidth.
        max_rank: Most columns to compute (static).

    Returns:
        ``(G, rank, rms, ok)``: the factor of shape ``(N, max_rank)``, the
        number of columns in use, the root mean square of the centred kernel,
        and whether ``G`` holds the kernel up to rounding. A NaN stops the
        factorisation and leaves ``ok`` true: the index and the p-value are
        NaN then, whatever the count is.
    """
    x, median_sq = jax.lax.optimization_barrier((x, median_sq))
    n = x.shape[0]
    eps = jnp.finfo(x.dtype).eps
    sigma_sq = jnp.asarray(bandwidth, dtype=x.dtype) ** 2 * median_sq

    def more(state: tuple[Array, Array, Array]) -> Array:
        _, left, k = state
        return (k < max_rank) & (jnp.max(left) > 4 * eps)

    def add_column(state: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        G, left, k = state
        p = jnp.argmax(left)
        col = jnp.exp(-((x - x[p]) ** 2) / (2.0 * sigma_sq)) - G @ G[p]
        g = col / jnp.sqrt(left[p])
        return G.at[:, k].set(g), jnp.maximum(left - g * g, 0.0), k + 1

    start = (jnp.zeros((n, max_rank), x.dtype), jnp.ones_like(x), jnp.asarray(0, jnp.int32))
    G, left, rank = jax.lax.while_loop(more, add_column, start)
    G = G - jnp.mean(G, axis=0)
    rms = jnp.sqrt(jnp.sum((G.T @ G) ** 2)) / n
    # A kernel that is nearly constant has a small rms, and what the factor
    # leaves out must be small against that.
    return G, rank, rms, ~(jnp.max(left) > 64 * eps * rms)


@partial(jax.jit, static_argnames=("bandwidth",))
def _input_factors(X_cols: Array, x_med: Array, *, bandwidth: float) -> tuple[Array, Array, Array]:
    """Return the factors of every input side by side, their rms and ``ok``.

    ``X_cols`` holds one input per row, shape ``(d, N)``. The factors have shape
    ``(N, d * _INPUT_RANK)``. See :func:`_kernel_factor`.
    """

    def one(args: tuple[Array, Array]) -> tuple[Array, Array, Array]:
        G, _, rms, ok = _kernel_factor(*args, bandwidth, _INPUT_RANK)
        return G, rms, ok

    A, rms, ok = jax.lax.map(one, (X_cols, x_med))
    return jnp.moveaxis(A, 0, 1).reshape(X_cols.shape[1], -1), rms, ok


@partial(jax.jit, static_argnames=("bandwidth", "width"))
def _count_blocks(
    A: Array,
    rms_x: Array,
    ok_x: Array,
    Y_cols: Array,
    y_med: Array,
    blocks: tuple[Array, Array, Array],
    *,
    bandwidth: float,
    width: int,
) -> tuple[Array, Array]:
    """Count, for each block of permutations, those that reach the unpermuted HSIC.

    Args:
        A: Input factors, from :func:`_input_factors`.
        rms_x: Root mean square of each input kernel, shape ``(d,)``.
        ok_x: Whether each input factor holds its kernel, shape ``(d,)``.
        Y_cols: Output columns, one per row, shape ``(total, N)``.
        y_med: Output median-heuristic squared bandwidths, shape ``(total,)``.
        blocks: ``(slices, keys, real)``: the output slice of each block, its
            permutation keys, and a mask that is false on the padding.
        bandwidth: Multiplier on the median-heuristic bandwidth (static).
        width: Permutations drawn together (static).

    Returns:
        ``(counts, ok)``, both of shape ``(blocks, d)``.
    """
    d, n = rms_x.shape[0], Y_cols.shape[1]
    tie = _tie_tolerance(n, A.dtype, Y_cols.dtype)

    def score(B: Array) -> Array:
        """HSIC of every input against one output factor."""
        cross = (A.T @ B).reshape(d, -1)
        return jnp.sum(cross * cross, axis=1) / jnp.asarray(n, cross.dtype) ** 2

    def one_block(block: tuple[Array, Array, Array]) -> tuple[Array, Array]:
        t, keys, real = block
        B, rank, rms_y, ok_y = _kernel_factor(Y_cols[t], y_med[t], bandwidth, _OUTPUT_RANKS[-1])

        def count(rank: int) -> Array:
            """Counts from the first ``rank`` columns of the output factor."""
            Bw = B[:, :rank]
            reached = score(Bw) - tie * rms_x * rms_y

            def body(counts: Array, args: tuple[Array, Array]) -> tuple[Array, None]:
                perm, real = args
                hit = (score(jnp.take(Bw, perm, axis=0)) >= reached) & real
                return counts + hit.astype(counts.dtype), None

            draws = map_draws(lambda k: jax.random.permutation(k, n), keys, width)
            return jax.lax.scan(body, jnp.zeros((d,), dtype=jnp.int32), (draws, real))[0]

        ok = ok_x & ok_y
        # The last branch leaves the slice to the exact pass.
        leave = partial(jnp.zeros, (d,), jnp.int32)
        branches = [*(partial(count, r) for r in _OUTPUT_RANKS), leave]
        which = jnp.sum(rank > jnp.asarray(_OUTPUT_RANKS))
        counts = jax.lax.switch(jnp.where(jnp.any(ok), which, len(_OUTPUT_RANKS)), branches)
        return counts, ok

    return jax.lax.map(one_block, blocks)


def _permutation_blocks(keys: Array, n_perms: int) -> tuple[Array, Array, Array]:
    """Split the permutations of every slice into blocks of one size.

    A slice splits its key into ``n_perms`` permutation keys, as
    :func:`_first_order_pass` does, so the draws do not depend on the blocks.

    Args:
        keys: One PRNG key per output slice, shape ``(total,)``.
        n_perms: Number of permutations per slice.

    Returns:
        ``(slices, keys, real)`` for :func:`_count_blocks`, one entry per block.
        The blocks of one slice follow each other.
    """
    total = keys.shape[0]
    wanted = -(-BLOCKS_PER_WORKER * usable_cpus() // total)
    size = min(n_perms, max(_MIN_PERM_BLOCK, min(_MAX_PERM_BLOCK, -(-n_perms // wanted))))
    per_slice = -(-n_perms // size)
    padded = np.arange(per_slice * size)
    perm_keys = jax.vmap(lambda k: jax.random.split(k, n_perms))(keys)
    perm_keys = perm_keys[:, np.minimum(padded, n_perms - 1)]
    perm_keys = perm_keys.reshape(total * per_slice, size, *perm_keys.shape[2:])
    real = np.tile((padded < n_perms).reshape(per_slice, size), (total, 1))
    return jnp.asarray(np.repeat(np.arange(total), per_slice)), perm_keys, jnp.asarray(real)


def _count_with_factors(
    X_unit: Array,
    Y_cols: Array,
    x_med: Array,
    y_med: Array,
    keys: Array,
    *,
    n_perms: int,
    bandwidth: float,
    chunk: int,
    width: int,
) -> tuple[Array, Array]:
    """Count the permutations that reach the unpermuted HSIC, from factors.

    With ``HKH = A A^T`` and ``HLH = B B^T``, ``sum(HKH * HLH)`` is the squared
    Frobenius norm of ``A^T B``. A permutation only reorders the rows of
    ``B``. So one permutation costs a product of two thin matrices instead of
    a pass over an ``(N, N)`` matrix per input. The draws are those of
    :func:`_first_order_pass`. XLA runs the loop over the permutations on one
    core, so blocks of them run in several threads.

    Args:
        X_unit: Inputs mapped to the unit interval, shape ``(N, D)``.
        Y_cols: Output columns, shape ``(N, total)``.
        x_med: Input median-heuristic squared bandwidths, shape ``(D,)``.
        y_med: Output median-heuristic squared bandwidths, shape ``(total,)``.
        keys: One PRNG key per output slice, shape ``(total,)``.
        n_perms: Number of permutations.
        bandwidth: Multiplier on the median-heuristic bandwidth.
        chunk: Input factors held at once.
        width: Permutations drawn together, from
            :func:`jaxgsa._core.bootstrap.draw_width`.

    Returns:
        ``(counts, ok)``, both of shape ``(total, D)``. A count is valid only
        where ``ok`` is true.
    """
    n, d = X_unit.shape
    total = Y_cols.shape[1]
    Xr, mr, n_chunks = _pad_columns(X_unit, x_med, chunk)
    blocks = _permutation_blocks(keys, n_perms)
    n_blocks, size = blocks[2].shape
    # The output factor twice, and the permutations as 32-bit integers.
    itemsize = Y_cols.dtype.itemsize
    task_bytes = 2 * n * _OUTPUT_RANKS[-1] * itemsize + 4 * n * size
    parts = []
    for start in range(0, n_chunks * chunk, chunk):
        inputs = slice(start, start + chunk)
        factors = _input_factors(Xr[:, inputs].T, mr[inputs], bandwidth=bandwidth)
        counts, ok = map_blocks(
            partial(_count_blocks, bandwidth=bandwidth, width=width),
            (*factors, Y_cols.T, y_med),
            blocks,
            bytes_per_task=task_bytes,
            size=max(1, n_blocks // (BLOCKS_PER_WORKER * usable_cpus())),
        )
        parts.append(
            (
                counts.reshape(total, -1, chunk).sum(axis=1, dtype=counts.dtype),
                ok.reshape(total, -1, chunk)[:, 0],
            )
        )
    counts, ok = (jnp.concatenate(part, axis=1)[:, :d] for part in zip(*parts, strict=True))
    return counts, ok


@partial(jax.jit, static_argnames=("n_perms", "bandwidth", "chunk"))
def _first_order_pass(
    X_unit: Array,
    Y_cols: Array,
    x_med: Array,
    y_med: Array,
    keys: Array,
    known: tuple[Array, Array] | None = None,
    *,
    n_perms: int,
    bandwidth: float,
    chunk: int,
) -> tuple[Array, Array, Array, Array]:
    """Compute the HSIC values behind R2 and the permutation test.

    The inputs are taken ``chunk`` at a time. A chunk of centred input
    kernels is built once and shared by every output slice and every
    permutation, so the input kernels are never rebuilt per slice and never
    all held at once. For each slice the centred output kernel is built once;
    each permutation reads it through two ``take`` gathers that XLA fuses
    into the reduction, so no permuted ``(N, N)`` matrix is written.

    Centring commutes with a permutation, so the permuted centred kernel is
    the centred permuted kernel, and each HSIC value is one product sum
    (:func:`_hsic_centered`). When ``known`` already has the counts of a
    slice, its permutations are skipped. Slice ``t`` splits ``keys[t]`` into its
    ``n_perms`` permutation keys, as a scalar analysis of that slice does, so
    the draws do not depend on the chunking.

    Peak memory is about ``chunk + 4`` matrices of shape ``(N, N)``
    (``_R_FIXED_MATRICES``, measured as process RSS).

    Args:
        X_unit: Inputs mapped to the unit interval, shape ``(N, D)``.
        Y_cols: Output columns, shape ``(N, total)``.
        x_med: Input median-heuristic squared bandwidths, shape ``(D,)``.
        y_med: Output median-heuristic squared bandwidths, shape ``(total,)``.
        keys: One PRNG key per output slice, shape ``(total,)``.
        known: ``(counts, ok)`` from :func:`_count_with_factors`, or ``None``.
        n_perms: Number of permutations (static).
        bandwidth: Multiplier on the median-heuristic bandwidth (static).
        chunk: Input kernels held at once (static).

    Returns:
        ``(hsic_yy, hsic_xx, hsic_xy, counts)``: the output self-HSIC
        ``(total,)``, the input self-HSIC ``(D,)``, ``HSIC(x_d, y_t)`` of
        shape ``(total, D)``, and the number of permutations whose HSIC
        reached the unpermuted one, ``(total, D)``. A permutation that ties
        with it in exact arithmetic counts, see :func:`_tie_tolerance`.
    """
    n, d = X_unit.shape
    total = Y_cols.shape[1]

    def self_hsic(t: Array) -> Array:
        Lc = _out_kernel(Y_cols, y_med, t, bandwidth)
        return _hsic_centered(Lc, Lc)

    hsic_yy = jax.lax.map(self_hsic, jnp.arange(total))
    Xr, mr, n_chunks = _pad_columns(X_unit, x_med, chunk)
    if known is not None:
        pad = ((0, 0), (0, n_chunks * chunk - d))
        known_counts = jnp.pad(known[0], pad)
        known_ok = jnp.pad(known[1], pad, constant_values=True)
    perm_keys = jax.vmap(lambda k: jax.random.split(k, n_perms))(keys)

    def one_chunk(start: Array) -> tuple[Array, Array, Array]:
        """Self-HSIC, HSIC and exceedance counts of one input chunk."""

        def in_kernel(j: Array) -> Array:
            return _centered_kernel(*_column(Xr, mr, j), bandwidth)

        Kc = jax.lax.map(in_kernel, start + jnp.arange(chunk))

        def score(Kc: Array, Lc: Array) -> Array:
            """HSIC of every kernel of the chunk against one centred kernel."""
            return jnp.sum(Kc * Lc[None], axis=(1, 2)) / jnp.asarray(n, dtype=Kc.dtype) ** 2

        hxx = jax.lax.map(lambda K: _hsic_centered(K, K), Kc)

        # Two roots, because the product of two small values can underflow.
        tie_x = _tie_tolerance(n, Kc.dtype, Y_cols.dtype) * jnp.sqrt(hxx)

        def one_slice(args: tuple[Array, Array]) -> tuple[Array, Array]:
            t, pkeys = args
            Lc = _out_kernel(Y_cols, y_med, t, bandwidth)
            raw = score(Kc, Lc)
            reached = jax.lax.stop_gradient(raw - tie_x * jnp.sqrt(hsic_yy[t]))

            def permute(K: Array, L: Array, reached: Array, pkeys: Array) -> Array:
                """Count over all permutations, with the full kernels."""

                def body(counts: Array, pkey: Array) -> tuple[Array, None]:
                    perm = jax.random.permutation(pkey, n)
                    # Left unmaterialised on purpose: XLA fuses the two takes
                    # into the reduction in score(), which measured 4x faster
                    # than writing the permuted kernel out and reading it back.
                    Lp = jnp.take(jnp.take(L, perm, axis=0), perm, axis=1)
                    return counts + (score(K, Lp) >= reached).astype(counts.dtype), None

                return jax.lax.scan(body, jnp.zeros((chunk,), dtype=jnp.int32), pkeys)[0]

            operands = (*jax.lax.stop_gradient((Kc, Lc)), reached, pkeys)
            if known is None:
                return raw, permute(*operands)
            have = jax.lax.dynamic_slice_in_dim(known_counts[t], start, chunk)
            all_ok = jnp.all(jax.lax.dynamic_slice_in_dim(known_ok[t], start, chunk))

            # Under vmap a cond runs both branches. One member at a time, it runs one.
            @jax.custom_batching.sequential_vmap
            def missing(all_ok: Array, have: Array, *operands: Array) -> Array:
                return jax.lax.cond(all_ok, lambda *_: have, permute, *operands)

            return raw, missing(all_ok, have, *operands)

        raw, counts = jax.lax.map(one_slice, (jnp.arange(total), perm_keys))
        return hxx, raw, counts

    hxx, raw, counts = jax.lax.map(one_chunk, jnp.arange(n_chunks) * chunk)
    hxx = hxx.reshape(-1)[:d]
    raw = jnp.moveaxis(raw, 0, 1).reshape(total, -1)[:, :d]
    counts = jnp.moveaxis(counts, 0, 1).reshape(total, -1)[:, :d]
    return hsic_yy, hxx, raw, counts


def _total_streamed(
    X_unit: Array,
    Y_cols: Array,
    x_med: Array,
    y_med: Array,
    bandwidth: float,
    chunk: int,
) -> tuple[Array, Array]:
    """Compute the HSIC values behind the total index, chunk by chunk.

    Total HSIC uses augmented kernels ``A_d = 1 + center(K_d)`` (Larsen &
    Alexanderian, 2026): the constant term makes the product over inputs
    carry every interaction order, which correct total indices need. For a
    chunk of inputs, the product of the augmented kernels of the earlier
    chunks is carried over and the product of the later ones is streamed one
    kernel at a time. A prefix-suffix pass inside the chunk
    then writes each complement product ``prod_{e != d} A_e`` in place.
    Each augmented kernel is rebuilt from ``X`` when it is needed instead of
    being stored, so peak memory is about ``chunk + 6`` matrices of shape
    ``(N, N)`` (``_T_FIXED_MATRICES``) and the cost is about ``D^2 / (2 chunk)``
    kernel builds.

    The output kernel is centred, so the products need not be:
    ``sum(C * HLH) = sum(HCH * HLH)``.

    Args:
        X_unit: Inputs mapped to the unit interval, shape ``(N, D)``.
        Y_cols: Output columns, shape ``(N, total)``.
        x_med: Input median-heuristic squared bandwidths, shape ``(D,)``.
        y_med: Output median-heuristic squared bandwidths, shape ``(total,)``.
        bandwidth: Multiplier on the median-heuristic bandwidth (static).
        chunk: Complement products held at once (static).

    Returns:
        ``(hsic_compls, hsic_full)``: ``HSIC(prod_{e != d} A_e, y_t)`` of
        shape ``(total, D)`` and ``HSIC(prod_e A_e, y_t)`` of shape
        ``(total,)``.
    """
    n, d = X_unit.shape
    total = Y_cols.shape[1]
    Xt, mt, n_chunks = _pad_columns(X_unit, x_med, chunk)
    n_pad = n_chunks * chunk

    def aug(j: Array) -> Array:
        """Augmented kernel ``1 + center(K_j)``; exactly ones for a padded column."""
        return 1.0 + _centered_kernel(*_column(Xt, mt, j), bandwidth)

    def one_chunk(before: Array, start: Array) -> tuple[Array, tuple[Array, Array]]:
        """Complement and full-product HSIC of one input chunk, every slice.

        ``before`` is the product of the augmented kernels of every earlier
        chunk, carried from chunk to chunk; only the product after the chunk
        is streamed. The forward pass is never differentiated (see
        :func:`_total_core`), so the dynamic loop bound is fine.
        """
        ones = jnp.ones((n, n), dtype=Xt.dtype)
        after = jax.lax.fori_loop(start + chunk, n_pad, lambda k, acc: acc * aug(k), ones)
        buf = jnp.zeros((chunk, n, n), dtype=Xt.dtype).at[chunk - 1].set(after)

        def back(i: int, buf: Array) -> Array:
            """Write the suffix product (times ``out``) into slot ``chunk - 2 - i``."""
            k = chunk - 2 - i
            return buf.at[k].set(buf[k + 1] * aug(start + k + 1))

        buf = jax.lax.fori_loop(0, chunk - 1, back, buf)

        def fwd(k: int, carry: tuple[Array, Array]) -> tuple[Array, Array]:
            """Multiply the running prefix into slot ``k``, then extend it."""
            buf, prefix = carry
            return buf.at[k].set(prefix * buf[k]), prefix * aug(start + k)

        C, through = jax.lax.fori_loop(0, chunk, fwd, (buf, before))
        F = C[chunk - 1] * aug(start + chunk - 1)

        def one_slice(t: Array) -> tuple[Array, Array]:
            Lc = _out_kernel(Y_cols, y_med, t, bandwidth)
            hc = jax.lax.map(lambda Ck: _hsic_centered(Ck, Lc), C)
            return hc, _hsic_centered(F, Lc)

        return through, jax.lax.map(one_slice, jnp.arange(total))

    ones = jnp.ones((n, n), dtype=Xt.dtype)
    _, (hc, hf) = jax.lax.scan(one_chunk, ones, jnp.arange(n_chunks) * chunk)
    hsic_compls = jnp.moveaxis(hc, 0, 1).reshape(total, -1)[:, :d]
    # Every chunk forms the same full product; chunk 0's is the one used.
    return hsic_compls, hf[0]


def _total_listed(
    X_unit: Array, Y_cols: Array, x_med: Array, y_med: Array, bandwidth: float
) -> tuple[Array, Array]:
    """Compute the same values as :func:`_total_streamed` with every kernel stored.

    This is the form the backward pass differentiates. Reverse mode through
    the streamed loops saves the running product of every step of every
    chunk, ``n_chunks * D`` matrices, which grows without bound as the
    budget shrinks. Differentiating this form costs a fixed few ``D``
    matrices instead: the augmented kernels and their prefix, suffix and
    complement products. Each slice is checkpointed, so its output kernel is
    rebuilt in the backward pass rather than kept for every slice.

    Args:
        X_unit: Inputs mapped to the unit interval, shape ``(N, D)``.
        Y_cols: Output columns, shape ``(N, total)``.
        x_med: Input median-heuristic squared bandwidths, shape ``(D,)``.
        y_med: Output median-heuristic squared bandwidths, shape ``(total,)``.
        bandwidth: Multiplier on the median-heuristic bandwidth.

    Returns:
        Same as :func:`_total_streamed`.
    """
    d = X_unit.shape[1]
    total = Y_cols.shape[1]
    aug = [1.0 + _centered_kernel(X_unit[:, e], x_med[e], bandwidth) for e in range(d)]
    prefix = [jnp.ones_like(aug[0])] * d
    for i in range(1, d):
        prefix[i] = prefix[i - 1] * aug[i - 1]
    suffix = [jnp.ones_like(aug[0])] * d
    for i in range(d - 2, -1, -1):
        suffix[i] = suffix[i + 1] * aug[i + 1]
    C = jnp.stack([prefix[e] * suffix[e] for e in range(d)])
    F = prefix[-1] * aug[-1]

    @jax.checkpoint
    def one_slice(t: Array) -> tuple[Array, Array]:
        Lc = _out_kernel(Y_cols, y_med, t, bandwidth)
        hc = jnp.sum(C * Lc[None], axis=(1, 2)) / jnp.asarray(Lc.shape[0], Lc.dtype) ** 2
        return hc, _hsic_centered(F, Lc)

    return jax.lax.map(one_slice, jnp.arange(total))


@partial(jax.custom_vjp, nondiff_argnums=(4, 5))
def _total_core(
    X_unit: Array, Y_cols: Array, x_med: Array, y_med: Array, bandwidth: float, chunk: int
) -> tuple[Array, Array]:
    """Streamed forward values, with the gradient of :func:`_total_listed`."""
    return _total_streamed(X_unit, Y_cols, x_med, y_med, bandwidth, chunk)


def _total_core_fwd(
    X_unit: Array, Y_cols: Array, x_med: Array, y_med: Array, bandwidth: float, chunk: int
):
    """Forward rule: keep only the inputs as residuals."""
    out = _total_streamed(X_unit, Y_cols, x_med, y_med, bandwidth, chunk)
    return out, (X_unit, Y_cols, x_med, y_med)


def _total_core_bwd(bandwidth: float, chunk: int, residuals, cotangents):
    """Backward rule: differentiate the stored-kernel form."""
    del chunk
    _, vjp = jax.vjp(lambda X, Y, xm, ym: _total_listed(X, Y, xm, ym, bandwidth), *residuals)
    return vjp(cotangents)


_total_core.defvjp(_total_core_fwd, _total_core_bwd)


@partial(jax.jit, static_argnames=("bandwidth", "chunk"))
def _total_pass(
    X_unit: Array,
    Y_cols: Array,
    x_med: Array,
    y_med: Array,
    *,
    bandwidth: float,
    chunk: int,
) -> tuple[Array, Array]:
    """Compute the HSIC values behind the total index.

    The values come from :func:`_total_streamed`, whose memory follows the
    budget. The gradient comes from :func:`_total_listed` (see there why).

    Args:
        X_unit: Inputs mapped to the unit interval, shape ``(N, D)``.
        Y_cols: Output columns, shape ``(N, total)``.
        x_med: Input median-heuristic squared bandwidths, shape ``(D,)``.
        y_med: Output median-heuristic squared bandwidths, shape ``(total,)``.
        bandwidth: Multiplier on the median-heuristic bandwidth (static).
        chunk: Complement products held at once (static).

    Returns:
        ``(hsic_compls, hsic_full)``, shapes ``(total, D)`` and ``(total,)``.
    """
    return _total_core(X_unit, Y_cols, x_med, y_med, bandwidth, chunk)


_MIN_KERNEL_RMS_EPS = 32.0
"""Smallest usable RMS of a centred kernel, in units of machine epsilon.

A wide bandwidth makes every kernel entry close to 1. The rounding of those
entries is then as large as the kernel itself. Measured at N = 64 to 2048: at
32 and above, R2 was within 4e-3 of the reference. At 8 the error was up to
0.04, and at 4 up to 0.27.
"""


def _combine_values(
    hsic_yy: AnyArray,
    hsic_xx: AnyArray,
    hsic_xy: AnyArray,
    counts: AnyArray,
    hsic_compls: AnyArray,
    hsic_full: AnyArray,
    zero_var: AnyArray,
    constant_input: AnyArray,
    *,
    n_perms: int,
    xp: Any = jnp,
) -> tuple[Any, Any, Any, Any]:
    """Turn the HSIC values of both passes into the reported indices.

    Args:
        hsic_yy: Output self-HSIC, shape ``(total,)``.
        hsic_xx: Input self-HSIC, shape ``(D,)``.
        hsic_xy: ``HSIC(x_d, y_t)``, shape ``(total, D)``.
        counts: Permutation exceedance counts, shape ``(total, D)``.
        hsic_compls: Complement-product HSIC, shape ``(total, D)``.
        hsic_full: Full-product HSIC, shape ``(total,)``.
        zero_var: Zero-variance mask of the output slices, shape ``(total,)``.
        constant_input: Mask of the input columns with ``max == min``, shape
            ``(D,)``.
        n_perms: Number of permutations (static).
        xp: The array module, ``jax.numpy`` or ``numpy`` (static).

    Returns:
        ``(R2, T, p_values, hsic_raw)``, each of shape ``(total, D)``.
    """
    # Each kernel has the dtype of its own data. With float32 inputs and a
    # float64 output (or the reverse), the promoted dtype of hsic_xy would let
    # a float32 kernel pass that has lost its digits.
    eps_x, eps_y = (float(jnp.finfo(h.dtype).eps) for h in (hsic_xx, hsic_yy))
    # The zero-variance test is on the outputs (max == min, or a variance
    # that underflows to 0), not on the rounded hsic_yy: compared with eps,
    # hsic_yy made a varying output NaN once the kernel was nearly constant.
    zero_var = zero_var[:, None]
    # A constant input column has an all-ones kernel whose centred form is
    # exactly 0, and it provably depends on no output. Those parameters
    # report exactly 0 (matching PAWN), not NaN. This test is on the inputs
    # for the same reason: hsic_xx also rounds to 0 for a varying input with a
    # wide bandwidth, and 0 would then be a wrong answer.
    constant = constant_input[None, :]
    # A self-HSIC is the mean square of a centred kernel. Below this limit
    # the kernel is mostly rounding error, so R2 and its p-value are NaN.
    lost_x = hsic_xx < (_MIN_KERNEL_RMS_EPS * eps_x) ** 2
    lost_y = hsic_yy < (_MIN_KERNEL_RMS_EPS * eps_y) ** 2
    lost = (lost_x[None, :] | lost_y[:, None]) & ~constant
    # Two roots, because the product of two small values can underflow. The
    # replaced values keep the gradient finite where R2 is masked.
    root_x = xp.sqrt(xp.where(lost_x, 1.0, hsic_xx))
    root_y = xp.sqrt(xp.where(lost_y, 1.0, hsic_yy))
    ratio = hsic_xy / (root_x[None, :] * root_y[:, None])
    r2 = xp.where(zero_var | lost, xp.nan, xp.where(constant, 0.0, ratio))
    full_safe = xp.where(xp.abs(hsic_full) < max(eps_x, eps_y), xp.nan, hsic_full)[:, None]
    t_hsic = xp.where(zero_var, xp.nan, 1.0 - hsic_compls / full_safe)
    p_vals = (counts.astype(hsic_xy.dtype) + 1.0) / (n_perms + 1.0)
    # A degenerate output has no dependence to test: R2 and T are NaN, so the
    # p-value is NaN too, not a confident 1.0.
    # A NaN statistic is never exceeded, so its count of 0 would read as the
    # smallest possible p-value.
    p_vals = xp.where(zero_var | lost | xp.isnan(hsic_xy), xp.nan, p_vals)
    return r2, t_hsic, p_vals, hsic_xy


_combine = jax.jit(_combine_values, static_argnames=("n_perms", "xp"))


def _run_kernel(
    X_unit: Array,
    Y_cols: Array,
    zero_var: Array,
    constant_input: Array,
    keys: Array,
    n_perms: int,
    bandwidth: float,
    plan: _Plan,
) -> tuple[Array, Array, Array, Array]:
    """Compute the indices and p-values of every output slice.

    A plain call on the CPU with ``N >= _FACTOR_MIN_N`` counts the
    permutations from thin factors and takes every HSIC value from bands of
    rows (:func:`jaxgsa.hsic._bands.hsic_sums`). Other calls run the two
    matrix passes. So does the count of a slice whose kernels no factor holds.

    The matrix passes are separate compiled calls on purpose. In one program XLA
    keeps both working sets live at once (measured: 19 ``(N, N)`` matrices
    where each pass alone needs 10 or 13), because buffers inside different
    loops are not shared. Under an outer ``jit`` they are inlined into one
    program again, which is correct but forgoes that saving.

    Args:
        X_unit: Inputs mapped to the unit interval, shape ``(N, D)``.
        Y_cols: Output columns, scaled by :func:`_scaled_outputs`, shape
            ``(N, total)``.
        zero_var: Zero-variance mask of the output slices, shape ``(total,)``.
        constant_input: Mask of the constant input columns, shape ``(D,)``.
        keys: One PRNG key per output slice, shape ``(total,)``.
        n_perms: Number of permutations.
        bandwidth: Multiplier on the median-heuristic bandwidth.
        plan: Chunk widths from :func:`_plan`.

    Returns:
        ``(R2, T, p_values, hsic_raw)``, each of shape ``(total, D)``.
    """
    x_med, y_med = _medians(X_unit, Y_cols)
    data = (X_unit, Y_cols, x_med, y_med)
    plain = runs_on_cpu(*data) and not is_traced(*data, keys)
    n, d = X_unit.shape
    known = None
    if n >= _FACTOR_MIN_N:
        # Two copies of a chunk of input factors: before and after the reshape.
        factor_bytes = 2 * n * _INPUT_RANK * X_unit.dtype.itemsize
        count = partial(
            _count_with_factors,
            n_perms=n_perms,
            bandwidth=bandwidth,
            chunk=max(1, min(d, get_memory_budget() // factor_bytes)),
            width=draw_width(keys, n_perms, n),
        )
        if not plain:
            # Under vmap, a switch runs all its branches. One member at a time,
            # it runs one.
            count = jax.custom_batching.sequential_vmap(count)
        known = count(*jax.lax.stop_gradient(data), keys)
    in_bands = plain and known is not None
    if in_bands:
        hsic_yy, hsic_xx, hsic_xy, hsic_compls, hsic_full = hsic_sums(*data, bandwidth=bandwidth)
    else:
        hsic_compls, hsic_full = _total_pass(*data, bandwidth=bandwidth, chunk=plan.total_chunk)
    if in_bands and bool(jnp.all(known[1])):
        counts = known[0]
    else:
        # The counts of some slices need the whole kernels.
        hsic_yy, hsic_xx, hsic_xy, counts = _first_order_pass(
            *data, keys, known, n_perms=n_perms, bandwidth=bandwidth, chunk=plan.input_chunk
        )
    return _combine(
        hsic_yy,
        hsic_xx,
        hsic_xy,
        counts,
        hsic_compls,
        hsic_full,
        zero_var,
        constant_input,
        n_perms=n_perms,
    )


def _warn_constant_inputs(problem: Problem, constant: np.ndarray) -> None:
    """Warn that a parameter is constant in the sample.

    A constant column's Gaussian kernel is identically 1, so its R2-HSIC is
    exactly 0 and its dependence on any output is provably zero. The kernel
    applies that value on its own; this only says it out loud, because a
    constant input is almost always a modelling mistake worth naming.

    Args:
        problem: Problem definition, used to name the parameters.
        constant: Mask of the input columns with ``max == min``, shape ``(D,)``.

    Warns:
        JaxgsaWarning: If any column of ``X`` is constant, naming the parameter.
    """
    dims = np.flatnonzero(constant)
    if dims.size == 0:
        return
    names = ", ".join(repr(problem.names[d]) for d in dims)
    plural = "s" if dims.size > 1 else ""
    warnings.warn(
        f"jaxgsa.hsic: parameter{plural} {names} {'are' if dims.size > 1 else 'is'} "
        "constant in the sample, so their Gaussian kernel is identically 1 "
        "and R2 is exactly 0 — a constant input has provably zero "
        "dependence on any output",
        stacklevel=2,
        category=JaxgsaWarning,
    )


def _warn_lost_total(R2: Array, T: Array, raw: Array, stacklevel: int) -> None:
    """Warn that ``T`` is NaN for outputs that do vary.

    ``T`` divides by the HSIC of all inputs together. For a weak or rare
    signal that value can round to 0, and :func:`_combine` then returns NaN.

    Args:
        R2: First-order indices, inputs on the last axis.
        T: Total-order indices, same shape.
        raw: Raw HSIC values, same shape. A slice with a non-finite value is
            left out: the data held one, which has its own report.
        stacklevel: Stack level that points the warning at the caller's line.

    Warns:
        JaxgsaWarning: If any output slice has a finite ``R2`` and a NaN ``T``.
    """
    r2, t, values = (np.asarray(a) for a in (R2, T, raw))
    clean = np.isfinite(values).all(axis=-1)
    lost = int(np.sum(clean & (np.isfinite(r2) & np.isnan(t)).any(axis=-1)))
    if lost == 0:
        return
    hint = " Use float64 (jax_enable_x64)." if T.dtype != jnp.float64 else ""
    warnings.warn(
        f"jaxgsa.hsic: T is NaN for {lost} output slice(s) that vary, because the HSIC "
        f"of all inputs together rounds to 0. The finite R2 and p_values are not affected.{hint}",
        stacklevel=stacklevel,
        category=JaxgsaWarning,
    )


def _warn_lost_first_order(R2: Array, raw: Array, zero_var: Array, stacklevel: int) -> None:
    """Warn that ``R2`` is NaN because a kernel is lost to rounding.

    :func:`_combine` returns that NaN when the bandwidth is so wide that a
    centred kernel is mostly rounding error.

    Args:
        R2: First-order indices, shape ``(T, K, D)``.
        raw: Raw HSIC values, same shape. A non-finite value means the data
            held one, which has its own report.
        zero_var: Zero-variance mask of the output slices, shape ``(T * K,)``.
            Those slices have their own warning.
        stacklevel: Stack level that points the warning at the caller's line.

    Warns:
        JaxgsaWarning: If ``R2`` is NaN for any other reason.
    """
    lost_params = (np.isnan(np.asarray(R2)) & np.isfinite(np.asarray(raw))).any(axis=-1)
    lost = int(np.sum(lost_params.reshape(-1) & ~np.asarray(zero_var)))
    if lost == 0:
        return
    hint = " or use float64 (jax_enable_x64)" if R2.dtype != jnp.float64 else ""
    warnings.warn(
        f"jaxgsa.hsic: R2 and p_values are NaN for at least one parameter in {lost} output "
        "slice(s) that vary, because the kernel is so flat that rounding error hides it. "
        f"If the bandwidth is wide, use a smaller one{hint}. Otherwise, check that X lies "
        "inside its declared bounds or distribution: far outside, all values map to one point.",
        stacklevel=stacklevel,
        category=JaxgsaWarning,
    )


_NEAR_COLLAPSE_RATIO = 1e-6
"""Warn when the median non-zero squared distance is below this share of the variance."""

_COLLAPSE_CHECK_MAX_ROWS = 2048
"""Rows used by the host near-collapse check (an even stride subsample)."""


def _nonzero_pair_sq_dists(col: np.ndarray) -> np.ndarray:
    """Return the non-zero squared distances over all pairs ``i < j`` of a column.

    The pairs are built row by row into one flat buffer. This avoids the full
    ``(n, n)`` matrix and the ``triu_indices`` arrays.

    Args:
        col: Finite samples, shape ``(n,)``.

    Returns:
        Squared distances above zero, in no particular order.
    """
    n = col.size
    buf = np.empty(n * (n - 1) // 2, dtype=np.float64)
    pos = 0
    for i in range(n - 1):
        m = n - 1 - i
        np.subtract(col[i + 1 :], col[i], out=buf[pos : pos + m])
        pos += m
    np.square(buf, out=buf)
    return buf[buf > 0]


def _may_collapse(col: np.ndarray, var: float) -> bool:
    """Rule out a near-collapse of the median by counting the close pairs.

    The median of the non-zero squared distances is below the limit only if
    at least half of the non-zero pairs are. Sorting the column gives an
    upper bound of that count in ``O(n log n)``, where the median itself
    needs all ``n (n - 1) / 2`` distances.

    Args:
        col: Finite samples, shape ``(n,)``.
        var: Variance of ``col``.

    Returns:
        False if the median cannot be below ``_NEAR_COLLAPSE_RATIO * var``.
        True means that :func:`_collapsed_median_labels` must compute it.
    """
    n = col.size
    y = np.sort(col)
    # The margin covers the rounding of a computed distance.
    reach = np.sqrt(_NEAR_COLLAPSE_RATIO * var) * (1.0 + 1e-9)
    end_close = np.searchsorted(y, y + reach, side="right")
    end_tied = np.searchsorted(y, y, side="right")
    n_tied = int((end_tied - np.arange(1, n + 1)).sum())
    n_close = int((end_close - end_tied).sum())
    return 2 * n_close >= n * (n - 1) // 2 - n_tied


def _collapsed_median_labels(values: np.ndarray, blood: ModuleType | None = None) -> list[int]:
    """Return the columns whose median heuristic nearly collapses.

    The heuristic takes the median over the non-zero pairwise squared
    distances, so exact atoms are handled. Near-ties are not: a column where
    most values sit within a tiny distance of each other (a spike plus
    noise of order 1e-6) makes that median tiny against the spread of the
    column, and the kernel then separates only the near-equal values. A
    column is flagged when the median non-zero squared distance is below
    ``1e-6`` times its variance. A constant column is left alone, since it
    has its own warning. Large samples are checked on an even stride
    subsample of at most 2048 rows.

    Args:
        values: Samples, shape ``(N, C)``.
        blood: The compiled engine that makes the same test, or ``None`` for
            NumPy.

    Returns:
        Indices of the affected columns.
    """
    n = values.shape[0]
    if n > _COLLAPSE_CHECK_MAX_ROWS:
        values = values[:: -(-n // _COLLAPSE_CHECK_MAX_ROWS)]
    if blood is not None:
        return np.flatnonzero(blood.near_ties(values, _NEAR_COLLAPSE_RATIO)).tolist()
    bad = []
    for c in range(values.shape[1]):
        col = values[:, c].astype(np.float64)
        col = col[np.isfinite(col)]
        if col.size:
            # The test is a ratio, so a scale does not change it. Without one,
            # the squares of a very large column overflow.
            col = np.ldexp(col, -int(np.frexp(np.abs(col).max())[1]))
        var = float(np.var(col)) if col.size else 0.0
        if var == 0.0 or not _may_collapse(col, var):
            continue
        nonzero = _nonzero_pair_sq_dists(col)
        if nonzero.size and float(np.median(nonzero)) < _NEAR_COLLAPSE_RATIO * var:
            bad.append(c)
    return bad


def _warn_collapsed_median(
    problem: Problem, X: Array, Y3: Array, stacklevel: int, blood: ModuleType | None = None
) -> None:
    """Warn when the median heuristic nearly collapses for an input or an output slice.

    The heuristic ignores exact ties, so atoms (a spike of zeros) are fine.
    Near-ties are not: when the median non-zero squared distance is below
    1e-6 times the variance, the Gaussian kernel reads about 1 for
    near-equal values and 0 for the rest, and the indices react strongly to
    tiny perturbations. The check reads concrete values, so it lives here and
    not in :func:`indices`. ``bandwidth`` multiplies the heuristic, so it
    cannot rescue a collapsed one.

    Args:
        problem: Problem definition, used to name the parameters.
        X: Input samples, shape ``(N, D)``.
        Y3: Output samples, shape ``(N, T, K)``.
        stacklevel: Stack level that points the warning at the caller's line.
        blood: The compiled engine of the call, or ``None``.

    Warns:
        JaxgsaWarning: If an input or an output slice has a median non-zero
            squared distance below 1e-6 times its variance.
    """
    x_host = np.asarray(X)
    y_host = np.asarray(Y3)
    n, n_t, n_k = y_host.shape
    parts = [f"parameter {problem.names[d]!r}" for d in _collapsed_median_labels(x_host, blood)]
    for c in _collapsed_median_labels(y_host.reshape(n, n_t * n_k), blood):
        t, k = divmod(c, n_k)
        parts.append(f"output slice (t={t}, k={k})")
    if not parts:
        return
    warnings.warn(
        f"jaxgsa.hsic: the median heuristic failed for {', '.join(parts)}: most values lie "
        "within a tiny distance of each other (near-ties), so the median non-zero squared "
        "distance is below 1e-6 times the variance and the kernel only tests whether two "
        "values are nearly equal. The indices then react strongly to tiny changes in the "
        "other samples. The bandwidth multiplier cannot fix this. Round the near-equal "
        "values to exact ties, analyse the non-zero part of the variable separately, or "
        "use a method that does not rely on a bandwidth.",
        stacklevel=stacklevel,
        category=JaxgsaWarning,
    )


class HSICIndices(NamedTuple):
    """HSIC indices as plain arrays, in the order :func:`indices` returns them.

    Tuple unpacking works: ``R2, T, p_values, hsic_raw = indices(...)``.

    Attributes:
        R2: Normalized first-order HSIC indices, as ``HSICResult.R2``.
        T: Total-order HSIC indices, as ``HSICResult.T``.
        p_values: Permutation-test p-values, as ``HSICResult.p_values``.
        hsic_raw: Unnormalized ``HSIC(x_i, Y)``, as ``HSICResult.hsic_raw``.
    """

    R2: Array
    T: Array
    p_values: Array
    hsic_raw: Array


def indices(
    problem: Problem,
    X: Array,
    Y: Array,
    *,
    n_perms: int = 200,
    key: Array | int,
    bandwidth: float = 1.0,
) -> HSICIndices:
    """Compute HSIC indices as plain arrays, with no diagnostics.

    This is the transformable core of :func:`analyze`. It builds the same
    kernels, runs the same permutation test and returns the same numbers, but
    it does nothing else: no non-finite check, no row dropping, no
    zero-variance warning, no constant-input warning, no sample-count
    check, no :class:`jaxgsa.hsic.HSICResult`, and no read of any array value
    on the host. So it composes with ``jax.jit``, ``jax.vmap``, ``jax.grad``
    and ``jax.jacrev``, which :func:`analyze` cannot, because a policy
    decision needs a concrete value and a tracer has none.

    Every branch here is on a shape or on a Python scalar. ``n_perms`` and
    ``bandwidth`` are both static: they are read while the graph is being
    traced and never at run time. ``bandwidth`` scales the median-heuristic
    width and is baked into the compiled passes, which are keyed on it.
    Changing it recompiles; it costs no device-side conditional. How many
    input kernels a pass holds at once is also static: it follows from the
    shapes and the memory budget (:func:`_plan`), and is part of the same
    cache key.

    Inside a JAX transform the estimator stores whole ``(N, N)`` matrices, at
    least about six. A plain call on the CPU usually does not, see
    :func:`analyze`.
    Under an outer ``jit`` the two passes are compiled into one program, and
    XLA may then hold both working sets at once.

    No bootstrap and no confidence interval, here or on :func:`analyze`. The
    permutation ``p_values`` are the uncertainty statement, and the module
    docstring says why a row bootstrap of a V-statistic would be worse than
    redundant.

    Tier T4 (behavioural contract): the returned arrays must equal
    ``R2``, ``T``, ``p_values`` and ``hsic_raw`` of ``analyze``'s
    result on clean outputs, and the function must survive ``jit``, ``vmap``
    and ``jit(jacrev(...))``. Checked in ``tests/test_hsic.py``.

    ``X`` is traceable whatever the marginals are. The unit-interval
    transform stays on device for uniform, Gaussian and truncated-Gaussian
    columns alike, and the T4 test covers all three.

    A parameter that is constant in the sample yields an exact 0 for
    ``R2`` from inside the kernel, as in :func:`analyze`; only the
    warning is missing here, because a warning needs a concrete value.

    Use :func:`analyze` for ordinary analysis. Nothing here checks the
    inputs, so a single NaN silently poisons every index.

    Args:
        problem: Problem definition with D parameters, used only for the
            marginal CDFs that map ``X`` to the unit interval.
        X: Input samples in physical units, shape ``(N, D)``.
        Y: Model outputs, shape ``(N,)``, ``(N, K)`` or ``(N, T, K)``.
        n_perms: Number of permutations for the p-value test, as in
            :func:`analyze`.
        key: JAX PRNG key driving the permutation test. Required, and
            keyword-only with no default: the p-values are random, and a
            constant fallback would silently correlate repeated analyses.
        bandwidth: Multiplier on the median-heuristic bandwidth, as in
            :func:`analyze`.

            Gradients are always taken at a frozen bandwidth. The median
            heuristic picks an order statistic through a bit-pattern
            bisection, which carries no derivative, and the multiplier rides
            on top of it, so a gradient with respect to ``X`` or ``Y`` never
            sees the width move. There is no way to opt out of that: every
            bandwidth is a multiple of the same selected median. What comes
            back is the exact derivative of the estimator whose bandwidth is
            held at the value the heuristic chose for the point being
            differentiated at, which is the usual convention for a
            median-heuristic kernel. Read it that way, and remember that a
            finite difference of the same call is *not* the same quantity:
            it also moves the median, so it will not match.

    Returns:
        An :class:`HSICIndices` named tuple ``(R2, T, p_values, hsic_raw)``,
        each of shape ``(D,)``, ``(K, D)`` or ``(T, K, D)`` to match the rank
        of ``Y``, exactly as ``analyze`` reports them.

    Raises:
        ValueError: If any parameter is categorical. The Gaussian input
            kernel would read a level code as a distance.
        ValueError: If x64 is off and ``N > 65,535``. The median heuristic
            counts all ``N^2`` sample pairs, and without x64 that count has
            only 32 bits. Enable x64 or thin the sample.
        TypeError: If the float width of ``X`` or ``Y`` has no unsigned
            integer counterpart for the median-heuristic selection.
    """
    key = as_key(key, "hsic")
    X = cpu.native(X)
    _check_sample_size(X.shape[0])
    D = problem.n_params
    X_unit = cdf_to_unit_interval(X, problem)

    Y = _validate_output(Y, None, None)
    Y_3d, layout = _prepare_Y(Y)
    _N, T, K = Y_3d.shape

    # One column per output slice, in the same (t, k) order the indices are
    # written back in, and one key per column. Each slice reads its own key,
    # so the permutation draws do not depend on how the columns are grouped.
    N = X_unit.shape[0]
    total = T * K
    if not jnp.issubdtype(Y_3d.dtype, jnp.floating):  # counts and yes/no outputs
        Y_3d = Y_3d.astype(X_unit.dtype)
    Y_cols, zero_var = _scaled_outputs(Y_3d.reshape(N, total))
    keys = jax.vmap(lambda i: jax.random.fold_in(key, i))(jnp.arange(total))
    itemsize = jnp.result_type(X_unit.dtype, Y_cols.dtype).itemsize
    plan = _plan(D, N, itemsize)
    r2_all, t_all, p_all, raw_all = _run_kernel(
        X_unit, Y_cols, zero_var, _is_constant_slice(X), keys, n_perms, bandwidth, plan
    )
    return HSICIndices(
        R2=layout.squeeze(r2_all.reshape(T, K, D)),
        T=layout.squeeze(t_all.reshape(T, K, D)),
        p_values=layout.squeeze(p_all.reshape(T, K, D)),
        hsic_raw=layout.squeeze(raw_all.reshape(T, K, D)),
    )


def _blood_indices(
    ctx: Context, constant_input: np.ndarray, seed: int, *, n_perms: int, bandwidth: float
) -> HSICIndices:
    """Do the work of :func:`indices` in a compiled engine, each field of shape ``(T, K, D)``.

    Args:
        ctx: The settled call.
        constant_input: Mask of the constant input columns, shape ``(D,)``.
        seed: Seed of the permutations.
        n_perms: Number of permutations.
        bandwidth: Multiplier on the median-heuristic bandwidth.

    Returns:
        The indices as NumPy arrays.
    """
    values = (*hsic_values(ctx, seed, n_perms=n_perms, bandwidth=bandwidth), constant_input)
    with np.errstate(all="ignore"):
        fields = _combine_values(*values, n_perms=n_perms, xp=np)
    shape = (*ctx.Y3.shape[1:], constant_input.size)
    return HSICIndices(*(field.reshape(shape) for field in fields))


def analyze(
    problem: Problem,
    X: Array,
    Y: Array | IrregularY,
    *,
    n_perms: int = 200,
    key: Array | int,
    bandwidth: float = 1.0,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    engine: Literal["jax", "blood", "rust"] = "jax",
) -> HSICResult | IrregularResult:
    """Compute HSIC (Hilbert-Schmidt Independence Criterion) sensitivity indices.

    HSIC uses kernel embeddings to measure the statistical dependence between
    each parameter and the output. It therefore finds nonlinear and
    non-monotonic relationships that correlation-based screening misses. HSIC
    is a given-data method: any (X, Y) sample pair works, and no special
    sampling design is required. The function reports two indices:

    - **R2-HSIC**: ``HSIC(x_i, Y)`` normalized by the geometric mean of the
      self-similarities, ``HSIC(x_i, Y) / sqrt(HSIC(x_i, x_i) * HSIC(Y, Y))``.
      It lies in [0, 1]. A value of 0 means x_i and Y are independent. A
      parameter that is constant in the sample yields exactly 0: its kernel
      is identically 1, and a constant input has provably zero dependence on
      any output. This is the first-order view.
    - **Total HSIC (T)**: the fraction of the joint dependence lost when
      x_i is removed. It is analogous to a total-order Sobol index, so it also
      counts influence carried through interactions with other parameters.

    A permutation test supplies p-values for the null hypothesis that x_i and
    Y are independent. HSIC can therefore screen out non-influential
    parameters with a significance level attached.

    **No bootstrap, and no confidence interval.** Almost every other method
    here takes ``n_bootstrap``; HSIC does not, on purpose. The ``p_values``
    are already the uncertainty statement, and they are the right one for
    this estimator: the permutation test breaks the pairing between ``x_i``
    and ``Y`` and reports where the measured index sits in the resulting
    null distribution. A row bootstrap would be redundant against that, and
    it would also be wrong in a way the p-value is not. HSIC is a
    V-statistic, a double sum over all ``N^2`` pairs of rows, so resampling
    rows with replacement repeats rows, the repeats land on the kernel
    diagonal where the kernel equals 1, and the resampled index is biased
    upward by construction. The interval would then mix that bias with the
    sampling spread it was meant to show. ``key`` is still required despite
    the absence of a bootstrap, because the permutation test draws
    randomness of its own.

    :func:`jaxgsa.hsic.indices` is the transformable core: the same numbers
    as bare arrays, with none of the checks, so it composes with ``jit``,
    ``vmap`` and ``jacrev``.

    **Time grows with N squared, memory does not.** On the CPU, from 512
    samples on, the estimator works through bands of kernel rows and stores
    no ``(N, N)`` matrix (:mod:`jaxgsa.hsic._bands`). On other devices, below
    512 samples, and for a kernel that no thin factor can hold, it needs at
    least about six ``(N, N)`` matrices. It then holds as many more input
    kernels as ``jaxgsa.config.set_memory_budget`` allows, and builds the
    rest again when it needs them. There is no per-call batching keyword.

    Correlated parameters are supported. HSIC is a dependence measure and
    assumes no input independence, so a declared ``problem.correlation`` does
    not invalidate the indices. Each index then measures the parameter's total
    association with the output, which includes influence carried through its
    correlated partners. A parameter that the model ignores can therefore
    score above 0 when it correlates with an influential parameter. That
    reading is correct, not an estimation error.

    Args:
        problem: Problem definition with D parameters.
        X: Input samples in physical units, shape ``(N, D)``.
        Y: Model outputs, shape ``(N,)``, ``(N, K)``, or ``(N, T, K)``.
            The indices do not depend on the units: the bandwidth tracks the
            data, so ``Y`` and ``a*Y + b`` give the same answer. Each output
            slice is scaled by a power of 2 before the kernel is built. That
            is exact, so it changes no value, and the squared distances
            cannot underflow or overflow for a tiny or huge output. The one
            limit is a slice whose variance underflows to 0 in the working
            dtype (in float32, a spread below about 1e-19). It counts as
            zero-variance: NaN with the warning.
        n_perms: Number of random permutations for the p-value test. More
            permutations give finer p-value resolution at linearly higher
            cost. The smallest attainable p-value is ``1 / (n_perms + 1)``,
            so the default of 200 resolves down to p ~ 0.005.
        key: JAX PRNG key that drives the permutation test. Required: the
            p-values are random, so there is no sensible default. Write
            ``jax.random.key(0)`` if you only want reproducibility. A key
            rather than an integer seed because a key can be split, so
            nested or repeated analyses draw independent permutations
            instead of silently correlated ones.
        bandwidth: Multiplier on the Gaussian-kernel bandwidth, applied to
            every parameter and to the output. The width itself is always
            chosen per variable by the median heuristic, and this scales it:
            ``1.0`` (default) is exactly the heuristic, ``0.5`` halves every
            width, ``2.0`` doubles them. Precisely, the standard deviation of
            the Gaussian is ``bandwidth * sqrt(m)``, where ``m`` is the median
            of the off-diagonal *squared* pairwise distances of that variable.
            Squaring is monotone on distances, so ``sqrt(m)`` is the median
            pairwise distance itself — the two agree to 1.6e-11 relative at
            ``N = 257``, and differ only for a tiny sample, where the linear
            interpolation between the two middle order statistics is done on
            the squares.

            The multiplier is relative on purpose. The heuristic carries the
            scale of each variable, so every bandwidth this method uses does
            too, and the indices are unchanged under ``Y -> a*Y + b`` and
            under a rescaling of any input. There is deliberately no way to
            ask for an absolute width: an absolute number would have to be
            read against units this method otherwise never sees, and one
            fixed value cannot be right for both a parameter mapped to
            ``[0, 1]`` and an output measured in megapascals.
        on_invalid: What to do about a row of ``X`` or ``Y`` that holds a
            non-finite value. ``"raise"`` (default) refuses the sample,
            ``"drop"`` removes those rows and analyzes the rest, and
            ``"propagate"`` warns and computes anyway. ``X`` and ``Y`` are
            checked together, so a bad input takes its own output with it.
            See :mod:`jaxgsa._core.invalid`.
        verbose: If ``True`` (default), print a short summary to stdout: the
            problem and the data, the wall-clock timing, and the top
            parameters by ``T``. Pass ``False`` for a silent run.
        engine: Experimental; this keyword can still change. ``"jax"`` runs the
            JAX kernels. ``"blood"`` and ``"rust"`` run compiled CPU kernels.
            They give the same ``R2``, ``T`` and ``hsic_raw`` to within
            rounding. They draw other permutations than JAX for the same
            ``key``, so their p-values differ by the noise of the permutation
            test. They work in float64 for float32 data too. A permutation that
            ties with the data in exact arithmetic always counts.

    Returns:
        An :class:`HSICResult` with ``R2``, ``T``, ``p_values``, and
        ``hsic_raw``, each shaped ``(D,)``, ``(K, D)``, or ``(T, K, D)``, the
        non-finite report in ``invalid``, and the ``bandwidth`` and
        ``n_perms`` the run used. Those two are on the result because the
        index moves with the bandwidth, so a stored HSIC number is ambiguous
        without it.

    Raises:
        ImportError: If ``engine`` is ``"blood"`` or ``"rust"`` and this
            installation does not have that engine, or it does not load.
        ValueError: If X is not 2-D, its column count does not match the
            problem, X and Y have differing row counts, ``n_perms < 1``,
            ``N < 4``, ``bandwidth`` is non-positive or non-finite,
            ``on_invalid`` is not one of the three policies, the non-finite
            policy refuses the sample, ``key`` is ``None``, or
            ``problem`` has categorical parameters. Categorical parameters
            are rejected because the Gaussian input kernel reads a level code
            as a distance, and the arbitrary code order makes that
            meaningless.
            Also raised if x64 is off and ``N > 65,535``: the median
            heuristic counts all ``N^2`` sample pairs, and without x64 that
            count has only 32 bits. Enable x64 with
            ``jax.config.update("jax_enable_x64", True)`` or thin the sample.

    Warns:
        JaxgsaWarning: If an output slice has zero variance (all indices NaN),
            if a parameter is constant in the sample (its R2 is exactly
            0), or if ``R2`` or ``T`` is NaN for an output that varies.
    """
    key = resolve_key(key, "hsic", engine)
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

    from jaxgsa.hsic import _SPEC

    ctx = prepare(
        _SPEC,
        problem,
        Y,
        X=X,
        on_invalid=on_invalid,
        checks=(
            at_least("n_perms", n_perms, 1),
            require(
                bandwidth > 0 and math.isfinite(bandwidth),
                f"bandwidth must be positive and finite, got {bandwidth}",
            ),
            one_of("engine", engine, ENGINE_NAMES),
        ),
        min_kept=_MIN_SAMPLES,
        engine=engine,
    )
    assert ctx.X is not None  # a given-data method always passes X to prepare()
    X, invalid = ctx.X, ctx.invalid
    # A sample count, not a scalar argument: it is checked once the shape
    # contract has held, and a sample this small costs nothing to have read.
    if X.shape[0] < _MIN_SAMPLES:
        raise ValueError(f"N must be >= {_MIN_SAMPLES} for HSIC, got {X.shape[0]}")
    _check_sample_size(X.shape[0])
    # Checked after the preamble and the shape contract, so a problem this
    # method refuses outright (categorical parameters, a sample too small)
    # still reports that, and not a missing key.
    if key is None:
        raise ValueError("key is required for the permutation test")
    if ctx.blood is None:
        X_host = np.asarray(X)
        constant_input = np.max(X_host, axis=0) == np.min(X_host, axis=0)
    else:
        constant_input = Columns.of(ctx.blood, np.asarray(X)).constant
    _warn_constant_inputs(problem, constant_input)
    _warn_collapsed_median(problem, X, ctx.Y3, _user_stacklevel(), ctx.blood)

    t0 = _verbose.tic()
    if ctx.blood is None:
        values = indices(problem, X, ctx.Y3, n_perms=n_perms, key=key, bandwidth=bandwidth)
    else:
        values = _blood_indices(
            ctx, constant_input, cast(int, key), n_perms=n_perms, bandwidth=bandwidth
        )
    r2_all, t_all, p_all, raw_all = values

    if on_invalid != "skip":
        zero_var = ctx.zero_mask
        if zero_var is None:
            zero_var = _zero_variance_mask(ctx.Y3.reshape(ctx.Y3.shape[0], -1))
        _warn_lost_first_order(r2_all, raw_all, zero_var, _user_stacklevel())
        _warn_lost_total(r2_all, t_all, raw_all, _user_stacklevel())

    r2_all, t_all, p_all, raw_all = (to_device(ctx.squeeze(v)) for v in values)

    result = HSICResult(
        R2=r2_all,
        T=t_all,
        p_values=p_all,
        hsic_raw=raw_all,
        problem=problem,
        invalid=invalid,
        bandwidth=bandwidth,
        n_perms=n_perms,
        engine=engine,
    )

    if verbose:
        elapsed = _verbose.stop(t0, result.T)
        n_runs, T, K = ctx.Y3.shape
        _verbose.analysis_summary(
            method="jaxgsa.hsic.analyze",
            problem=problem,
            n_runs=int(n_runs),
            T=T,
            K=K,
            invalid=invalid,
            timings=[("estimator (includes compile on the first call)", elapsed)],
            notes=[
                *([f"engine: {engine}"] if engine != "jax" else []),
                f"n_perms: {n_perms}",
                f"bandwidth: {bandwidth} (median-heuristic multiplier)",
            ],
            index_name="T",
            values=result.T,
        )
    return result
