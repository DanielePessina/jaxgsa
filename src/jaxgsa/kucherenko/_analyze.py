"""Kucherenko index estimators over the conditional-copula design.

Write ``y = X_i`` and ``z = X_{~i}``. The design supplies, for each base point
``k``: a joint row ``(y_k, z_k)``, a first-order row ``(y_k, z'_k)`` with
``z' ~ p(z | y_k)``, and a total row ``(y'_k, z_k)`` with ``y' ~ p(y | z_k)``.
The implemented estimators are the single-loop forms of Kucherenko, Tarantola
& Annoni (2012), per output slice with ``N`` base points:

.. code-block:: text

    f0_A   = (1/N) sum_k f(y_k, z_k)
    f0_B,i = (1/N) sum_k f(y_k, z'_k)
    V      = (1/N) sum_k f(y_k, z_k)^2  -  f0_A^2

    S1_i = [ (1/N) sum_k f(y_k, z_k) f(y_k, z'_k)  -  f0_A f0_B,i ] / V
    ST_i = [ (1/(2N)) sum_k ( f(y_k, z_k) - f(y'_k, z_k) )^2 ] / V

``S1_i`` estimates ``V(E(Y|X_i)) / V(Y)``. The product pairs two draws that
share ``y_k``, so its expectation is ``E[E(Y|y)^2]``. Subtracting the mean
product then leaves the variance of the conditional mean. The mean correction
uses the product of the two block means, since each block estimates ``f0``.
That cancels the shared Monte-Carlo error of the two blocks. With ``f0_A^2``
the estimator carries a strictly larger O(1/N) bias. The implementation
subtracts one shared shift (the joint-block mean) from both factors before the
product. The estimator is algebraically identical, but the arithmetic stays
centered when ``Y`` carries a large mean.

``ST_i`` estimates ``E(V(Y|X_{~i})) / V(Y)``. The squared difference pairs two
draws of ``y`` under the same ``z_k``, which is the Jansen form of the
conditional variance.

Under an identity correlation the conditional draws are plain independent
draws and both formulas reduce exactly to the classic Saltelli column-swap
estimators: the Sobol'/Homma-Saltelli form for ``S1`` and the Jansen form for
``ST``.

**This module has no pure core.** Every other method exposes an ``indices()``
that returns bare arrays and survives ``jit``, ``vmap`` and ``jacrev``.
Kucherenko does not, and is not going to: it is host NumPy end to end, and
that is why it is the fastest method in the library. Its work is many small
operations on modest arrays, where dispatch and host-device transfer dominate,
so a JAX rewrite measured slower, and in float32 less accurate as well. That
is a declared exemption (see ``jaxgsa._core.registry.MethodRecord.pure_core``),
not a gap: no traceable core exists to export.

References:
    Kucherenko, Tarantola & Annoni (2012). Comput. Phys. Commun. 183:937-946.
    Jansen (1999). Comput. Phys. Commun. 117:35-43.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any, Literal, NamedTuple, cast, overload

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core import host
from jaxgsa._core import moments as _moments
from jaxgsa._core import verbose as _verbose
from jaxgsa._core.batching import get_memory_budget, resolve_batch_size
from jaxgsa._core.bootstrap import draw_row_matrix, interval, report_dropped_draws, resample_counts
from jaxgsa._core.engines import ENGINE_NAMES
from jaxgsa._core.entry import (
    _user_stacklevel,
    bootstrap_checks,
    one_of,
    positive_int,
    prepare,
    require,
)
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
from jaxgsa._core.validation import (
    _warn_zero_variance_slices,
    _zero_variance_stats_of,
    to_device,
)
from jaxgsa.kucherenko import _compiled
from jaxgsa.kucherenko._result import KucherenkoResult
from jaxgsa.kucherenko._sampling import KucherenkoSamples

# Keyword-only parameters the irregular engine forwards unchanged to the
# per-channel recursive analyze() calls. verbose is excluded:
# the engine owns it.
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

# Why a Kucherenko draw is NaN, for the shared dropped-draw warning. The
# resampling unit is one base point.
_DROPPED_DRAW_CAUSE = (
    "A draw is NaN where all the base points its resample drew have the same "
    "joint output in a slice, so the index is 0/0 there, or where the resample "
    "holds a non-finite output."
)


class _HostBlocks:
    """Design blocks of ``Y`` on the host, converted to float64 one block at a time.

    The estimators read one ``(N, S)`` block at a time, so the float64 copy of
    the whole design (twice the size of a float32 ``Y``) never has to exist.
    Indexing with an integer converts that block (and drops the removed base
    points); indexing with a slice returns a narrower lazy view. An
    ``ndarray`` of shape ``(M, N, S)`` supports the same two operations, so
    every estimator below takes either.
    """

    def __init__(
        self,
        Y_blocks: np.ndarray,
        keep: np.ndarray | None,
        cols: slice,
        rows: range | None = None,
    ) -> None:
        """Wrap ``(n_blocks, N, S)`` outputs at their own dtype.

        Args:
            Y_blocks: The design outputs, blocks first. Not copied.
            keep: Boolean mask of the surviving base points, shape ``(N,)``,
                or ``None`` when every point survives.
            cols: The output slices to read.
            rows: The blocks this view covers. ``None`` means all of them.
        """
        self._Y = Y_blocks
        self._keep = keep
        self._cols = cols
        self._rows = range(Y_blocks.shape[0]) if rows is None else rows

    def __len__(self) -> int:
        """Number of blocks in the view."""
        return len(self._rows)

    @overload
    def __getitem__(self, index: int) -> np.ndarray: ...
    @overload
    def __getitem__(self, index: slice) -> _HostBlocks: ...
    def __getitem__(self, index: int | slice) -> np.ndarray | _HostBlocks:
        """Return block ``index`` as float64 ``(N, S)``, or a narrower view."""
        if isinstance(index, slice):
            return _HostBlocks(self._Y, self._keep, self._cols, self._rows[index])
        block = np.asarray(self._Y[self._rows[index], :, self._cols], dtype=np.float64)
        return block if self._keep is None else block[self._keep]

    def materialize(self) -> np.ndarray:
        """Every block of the view at once, shape ``(M, N, S)``, in float64."""
        return np.stack([self[m] for m in range(len(self))])


_Blocks = np.ndarray | _HostBlocks
"""An ``(M, N, S)`` stack of blocks: an array, or a lazy :class:`_HostBlocks`."""


# An index is NaN exactly where its denominator, a variance, is zero in exact
# arithmetic. That variance is zero exactly when every output it is computed
# from is the same value, so each estimator below tests this with equality
# comparisons. It does not compare the computed variance with 0: that variance
# is centred on a rounded mean, so a constant output gives round-off, not 0. A
# bootstrap resample of a two-valued output (0.1 or 0.3, set by a flag) at
# base_n 32 that drew only points with the output 0.1 gave a variance of about
# 1e-33 and an ST draw of 6.2e32 in float64. ``-0`` and ``+0`` compare equal,
# as they are equal in exact arithmetic. A NaN output is not equal to itself,
# so it fails the test, and its NaN variance gives a NaN index anyway. A
# variance is also used only where it is above zero after rounding
# (:func:`_safe_variance`), as a last guard against an underflow.


def _is_constant(f: np.ndarray) -> np.ndarray:
    """Report, per slice, whether every output of ``f`` is the same value.

    This is the exact test for a zero variance of ``f``.

    Args:
        f: Outputs, shape ``(N, S)``.

    Returns:
        Boolean, shape ``(S,)``.
    """
    return np.all(f == f[0], axis=0)


def _pooled_is_constant(f_a: np.ndarray, f_b: np.ndarray) -> np.ndarray:
    """Report, per slice, whether every output of ``f_a`` and ``f_b`` is one value.

    This is the exact test for a zero variance of the pooled rows.

    Args:
        f_a: Outputs, shape ``(N, S)``.
        f_b: Outputs, shape ``(N, S)``.

    Returns:
        Boolean, shape ``(S,)``.
    """
    return _is_constant(f_a) & np.all(f_b == f_a[0], axis=0)


def _safe_variance(variance: np.ndarray, constant: np.ndarray) -> np.ndarray:
    """Return the variance where it can divide, else NaN.

    Args:
        variance: Computed variance, any shape.
        constant: True where the outputs behind the variance are all one
            value, so the exact variance is 0. Same shape as ``variance``.

    Returns:
        ``variance`` where ``constant`` is false and ``variance`` is above
        zero, NaN elsewhere.
    """
    return np.where(~constant & (variance > 0.0), variance, np.nan)


class _JointMoments(NamedTuple):
    """What the per-block estimators reuse from the joint block.

    Attributes:
        f_joint: Joint-block outputs, shape ``(N, S)``.
        f0: Joint-block mean, the shared shift, shape ``(S,)``.
        g_joint: Joint block centred on ``f0``, shape ``(N, S)``.
        g_joint_mean: Mean of ``g_joint`` (rounding-level, kept for exactness),
            shape ``(S,)``.
        safe_variance: Output variance, ``NaN`` where it is zero (see
            :func:`_safe_variance`), shape ``(S,)``.
    """

    f_joint: np.ndarray
    f0: np.ndarray
    g_joint: np.ndarray
    g_joint_mean: np.ndarray
    safe_variance: np.ndarray

    @classmethod
    def of(cls, f_joint: np.ndarray, safe_variance: np.ndarray) -> _JointMoments:
        """Compute the moments of ``f_joint`` once, for every block after it."""
        f0 = f_joint.mean(axis=0)
        g_joint = f_joint - f0
        return cls(f_joint, f0, g_joint, g_joint.mean(axis=0), safe_variance)


def _closed_one(joint: _JointMoments, f_block: np.ndarray) -> np.ndarray:
    """Single-loop closed (first-order) estimate for one block.

    Both factors are shifted by one shared constant (the joint-block mean)
    before the product. The estimator is algebraically unchanged: for any
    shift c, mean((a-c)(b-c)) - mean(a-c) mean(b-c) == mean(ab) - mean(a)
    mean(b). Numerically it is decisive: the uncentered product form loses the
    O(1) covariance in rounding when Y carries a large mean, because
    mean(f_joint f_first) and f0_joint f0_first are both O(mean^2). The cross
    moment is an einsum, a per-slice dot product that never forms the
    ``(N, S)`` product.

    Args:
        joint: Moments of the joint block.
        f_block: Outputs of a block that keeps some columns of the joint rows,
            shape ``(N, S)``.

    Returns:
        ``V(E(Y | kept columns)) / V(Y)``, shape ``(S,)``.
    """
    g_block = f_block - joint.f0
    n = joint.f_joint.shape[0]
    cov = np.einsum("ns,ns->s", g_block, joint.g_joint) / n
    return (cov - joint.g_joint_mean * g_block.mean(axis=0)) / joint.safe_variance


def _jansen_one(joint: _JointMoments, f_block: np.ndarray) -> np.ndarray:
    """Jansen squared-difference estimate of ``E(V(Y | kept columns)) / V(Y)``.

    It is a squared difference over a central-moment variance, so it is
    shift-safe as it stands, and exactly 0 when the model ignores the redrawn
    columns.

    Args:
        joint: Moments of the joint block.
        f_block: Block outputs, shape ``(N, S)``.

    Returns:
        Shape ``(S,)``.
    """
    diff = joint.f_joint - f_block
    np.square(diff, out=diff)
    return 0.5 * diff.mean(axis=0) / joint.safe_variance


def _closed_estimate(
    f_joint: np.ndarray, f_block: _Blocks, safe_variance: np.ndarray
) -> np.ndarray:
    """Closed (first-order) estimate of every block in a stack, one block at a time.

    Args:
        f_joint: Joint-block outputs, shape ``(N, S)``.
        f_block: Block outputs, shape ``(M, N, S)``.
        safe_variance: Output variance, ``NaN`` where it is zero (see
            :func:`_safe_variance`), shape ``(S,)``.

    Returns:
        Shape ``(M, S)``. See :func:`_closed_one`.
    """
    joint = _JointMoments.of(f_joint, safe_variance)
    out = np.empty((len(f_block), f_joint.shape[1]))
    for m in range(len(f_block)):
        out[m] = _closed_one(joint, f_block[m])
    return out


def _jansen_estimate(
    f_joint: np.ndarray, f_block: _Blocks, safe_variance: np.ndarray
) -> np.ndarray:
    """Jansen estimate of every block in a stack, one block at a time.

    The arguments are as in :func:`_closed_estimate`. The result has shape
    ``(M, S)``. See :func:`_jansen_one`.
    """
    joint = _JointMoments.of(f_joint, safe_variance)
    out = np.empty((len(f_block), f_joint.shape[1]))
    for m in range(len(f_block)):
        out[m] = _jansen_one(joint, f_block[m])
    return out


def _estimate(
    f_joint: np.ndarray,
    f_first: _Blocks,
    f_total: _Blocks,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run both single-loop estimators on one block of base points.

    One copy of the arithmetic, so a bootstrap replicate cannot drift from
    the point estimate it is an interval around.

    Args:
        f_joint: Joint-block outputs, shape ``(N, S)``.
        f_first: First-order block outputs, shape ``(D, N, S)``.
        f_total: Total block outputs, shape ``(D, N, S)``.

    Returns:
        ``(S1, ST, variance)``, the first two shaped ``(D, S)`` and the last
        ``(S,)``.
    """
    variance = f_joint.var(axis=0)  # (S,)
    safe_variance = _safe_variance(variance, _is_constant(f_joint))
    S1 = _closed_estimate(f_joint, f_first, safe_variance)
    # ST is a squared difference and the variance a central moment, so both
    # are already shift-safe.
    ST = _jansen_estimate(f_joint, f_total, safe_variance)
    return S1, ST, variance


def _estimate_subsets(
    f_a: np.ndarray, f_b: np.ndarray, f_blocks: _Blocks, n_params: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed and total index of every subset from the ``subsets="all"`` design.

    Block ``m`` keeps the columns of the bitmask ``m`` and redraws the others
    from their conditional. It gives two estimates:

    * the closed index of ``m``, ``V(E(Y | X_m)) / V(Y)``, with the same
      arithmetic as ``S1`` (Kucherenko, Tarantola & Annoni 2012);
    * the total index of the complement of ``m``,
      ``E(V(Y | X_m)) / V(Y)``, with the same Jansen form as ``ST``.

    The variance is taken over the two independent joint blocks ``A`` and
    ``B`` together. The full set has closed and total index 1, and the empty
    set is left out.

    Args:
        f_a: Outputs of the joint block ``A``, shape ``(N, S)``.
        f_b: Outputs of the independent joint block ``B``, shape ``(N, S)``.
        f_blocks: Outputs of blocks for the masks ``1 .. 2^D - 2``, shape
            ``(2^D - 2, N, S)``.
        n_params: Number of parameters ``D``.

    Returns:
        ``(closed, total, variance)``. The first two are shaped
        ``(2^D - 1, S)`` with mask ``m`` at row ``m - 1``. ``variance`` is
        ``(S,)``.
    """
    n_masks = 2**n_params - 1
    variance = np.concatenate([f_a, f_b], axis=0).var(axis=0)
    safe_variance = _safe_variance(variance, _pooled_is_constant(f_a, f_b))
    # One pass over the blocks for both estimates, so a lazy block is
    # converted once.
    joint = _JointMoments.of(f_a, safe_variance)
    closed_blocks = np.empty((len(f_blocks), f_a.shape[1]))
    total_of_complement = np.empty_like(closed_blocks)
    for m in range(len(f_blocks)):
        block = f_blocks[m]
        closed_blocks[m] = _closed_one(joint, block)
        total_of_complement[m] = _jansen_one(joint, block)
    one = np.where(np.isnan(safe_variance), np.nan, 1.0)
    closed = np.concatenate([closed_blocks, one[None]], axis=0)
    # total(u) comes from the block that keeps the complement of u.
    complement = np.arange(1, n_masks) ^ n_masks  # for u = 1 .. 2^D - 2
    total = np.concatenate([total_of_complement[complement - 1], one[None]], axis=0)
    return closed, total, variance


# Live float64 (N,) columns per output slice while the point estimators run
# one block at a time: the joint block and its centred copy, the converted
# block and its centred copy or squared difference, and the second joint
# block plus the pooled copy for the variance of subsets="all". The automatic
# slice chunk width is sized against this and the memory budget.
_KUCHERENKO_LIVE_COPIES = 6

# Largest (chunk, N) weight matrix the bootstrap builds, in elements (32 MiB).
_BOOT_WEIGHT_ELEMENTS = 1 << 22


def _max_copies(f: np.ndarray) -> np.ndarray:
    """Per slice, how many base points share the most repeated output.

    Equal values (``-0`` and ``+0`` included) count as copies; each NaN
    counts alone, as it is not equal to itself.

    Args:
        f: Outputs, shape ``(N, S)``.

    Returns:
        Integer array of shape ``(S,)``, each entry from 1 to ``N``.
    """
    srt = np.sort(f, axis=0)
    position = np.arange(f.shape[0])[:, None]
    starts = np.ones(f.shape, dtype=bool)
    starts[1:] = srt[1:] != srt[:-1]
    run_start = np.maximum.accumulate(np.where(starts, position, 0), axis=0)
    return (position - run_start + 1).max(axis=0)


def _resample_is_constant(
    counts: np.ndarray,
    rows: np.ndarray,
    f_a: np.ndarray,
    f_b: np.ndarray | None,
    max_copies: np.ndarray,
) -> np.ndarray:
    """Report, per resample and slice, whether every output it pools is one value.

    This is the exact test for a zero resample variance. A resample pools
    the outputs of the base points it draws (count above 0): the joint
    block ``f_a``, and with ``f_b`` also the second joint block. The test
    reads the integer counts, not the weights ``counts / n``, which round
    when ``n`` is not a power of 2.

    The comparisons cost ``(r, N, S)``. A slice skips them when no resample
    can pass: a constant resample draws only points that share one ``f_a``
    value, so it draws at most ``max_copies`` distinct points. Continuous
    outputs have ``max_copies`` 1, so they skip the comparisons.

    Args:
        counts: Resample counts, shape ``(r, N)``, from :func:`resample_counts`.
        rows: The same resamples as indices, shape ``(r, N)``.
        f_a: Joint-block outputs, shape ``(N, S)``.
        f_b: Second joint block for ``subsets="all"``, shape ``(N, S)``, or
            ``None``.
        max_copies: :func:`_max_copies` of ``f_a``, shape ``(S,)``.

    Returns:
        Boolean, shape ``(r, S)``.
    """
    constant = np.zeros((counts.shape[0], f_a.shape[1]), dtype=bool)
    n_distinct = np.count_nonzero(counts, axis=1)  # (r,)
    cols = np.flatnonzero(max_copies >= n_distinct.min())
    if cols.size == 0:
        return constant
    undrawn = (counts == 0)[:, :, None]
    a = f_a[:, cols]
    # rows[:, 0] is a base point that the resample draws.
    first = a[rows[:, 0]][:, None, :]  # (r, 1, s)
    passed = np.logical_or(a[None] == first, undrawn).all(axis=1)
    if f_b is not None:
        passed &= np.logical_or(f_b[:, cols][None] == first, undrawn).all(axis=1)
    constant[:, cols] = passed
    return constant


def _bootstrap_closed(
    W: np.ndarray,
    c_a: np.ndarray,
    f_blocks: np.ndarray,
    safe_variance: np.ndarray,
    shift: np.ndarray,
) -> np.ndarray:
    """Closed estimate of every block for a chunk of resamples.

    Equals :func:`_closed_estimate` on the gathered rows ``f[rows[r]]``. The
    covariance is taken about each resample's own means, ``sum_n w_rn
    (a_n - m_a,r)(b_n - m_b,r)``, in two passes. The one-pass form
    ``W@(ab) - m_a m_b`` cancels badly when a resample misses a far-off group
    of points. The cost is a ``(r, N, S)`` temporary, so the caller sizes the
    chunk ``r`` from the memory budget.

    Args:
        W: Count weights, shape ``(r, N)``.
        c_a: Joint block centred about each resample's mean, shape
            ``(r, N, S)``.
        f_blocks: Block outputs, shape ``(M, N, S)``.
        safe_variance: Resample variance with ``NaN`` where undefined,
            shape ``(r, S)``.
        shift: Global centring constant, shape ``(S,)``.

    Returns:
        Array of shape ``(r, M, S)``.
    """
    out = np.empty((W.shape[0], f_blocks.shape[0], c_a.shape[2]))
    for m in range(f_blocks.shape[0]):
        g_b = f_blocks[m] - shift
        c_b = g_b[None] - (W @ g_b)[:, None, :]
        out[:, m] = np.einsum("rn,rns,rns->rs", W, c_a, c_b) / safe_variance
    return out


# Output columns that share one matrix product with the bootstrap weights.
_PRODUCT_COLUMNS = 64

# A one-pass resample variance or covariance, ``mean(ab) - mean(a) mean(b)``,
# loses digits when the products are large against the variance. It is used
# where no squared output is above this many resample variances. Its error is
# then at most about 1e-12 of the variance.
_ONE_PASS_RATIO = 1e4


def _bootstrap_moments(
    W: np.ndarray,
    g_a: np.ndarray,
    g_b: np.ndarray | None,
    f_blocks: np.ndarray,
    shift: np.ndarray,
    peak_sq: np.ndarray,
    constant: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample variance and closed estimates of every block for a chunk of resamples.

    Most slices need matrix products with ``W`` only. A slice where a one-pass
    moment would lose digits (see ``_ONE_PASS_RATIO``), or that holds a
    non-finite output or a constant resample, takes the two-pass route, whose
    temporaries have shape ``(r, N, S)``.

    Args:
        W: Count weights, shape ``(r, N)``.
        g_a: Joint block minus ``shift``, shape ``(N, S)``.
        g_b: Second joint block minus ``shift`` for ``subsets="all"``, shape
            ``(N, S)``, or ``None``. The variance then pools both blocks.
        f_blocks: Block outputs, shape ``(M, N, S)``.
        shift: Global centring constant, shape ``(S,)``.
        peak_sq: Largest squared output of any block about ``shift``, shape
            ``(S,)``.
        constant: True where the resample variance is exactly zero, shape
            ``(r, S)``.

    Returns:
        ``(safe_variance, closed)``, shapes ``(r, S)`` (see
        :func:`_safe_variance`) and ``(r, M, S)``.
    """
    m_a = W @ g_a
    if g_b is None:
        var = W @ g_a**2 - m_a**2
    else:
        var = 0.5 * (W @ (g_a**2 + g_b**2)) - (0.5 * (m_a + W @ g_b)) ** 2
    # False for a NaN, which leaves the slice to the two-pass route.
    one_pass = (peak_sq <= _ONE_PASS_RATIO * var).all(axis=0)
    closed = np.empty((W.shape[0], f_blocks.shape[0], g_a.shape[1]))
    if not one_pass.all():
        rest = np.flatnonzero(~one_pass) if one_pass.any() else slice(None)
        a = g_a[:, rest]
        c_a = a[None] - m_a[:, None, rest]  # about each resample's mean
        if g_b is None:
            var[:, rest] = np.einsum("rn,rns,rns->rs", W, c_a, c_a)
        else:
            # Variance of the pooled A and B rows of the resample, about
            # the pooled mean.
            b = g_b[:, rest]
            pooled = 0.5 * (m_a[:, rest] + W @ b)
            ca = a[None] - pooled[:, None, :]
            cb = b[None] - pooled[:, None, :]
            var[:, rest] = 0.5 * (
                np.einsum("rn,rns,rns->rs", W, ca, ca) + np.einsum("rn,rns,rns->rs", W, cb, cb)
            )
            del ca, cb
        safe = _safe_variance(var, constant)
        closed[:, :, rest] = _bootstrap_closed(
            W, c_a, f_blocks[:, :, rest], safe[:, rest], shift[rest]
        )
        del c_a
    else:
        safe = _safe_variance(var, constant)
    cols = slice(None) if one_pass.all() else np.flatnonzero(one_pass)
    a, m_a, safe_cols = g_a[:, cols], m_a[:, cols], safe[:, cols]
    for blocks in _block_groups(f_blocks.shape[0], a.shape[1]):
        b = f_blocks[blocks][:, :, cols] - shift[cols]
        moment = _weigh_blocks(W, a * b) - m_a[:, None] * _weigh_blocks(W, b)
        closed[:, blocks, cols] = moment / safe_cols[:, None]
    return safe, closed


def _block_groups(n_blocks: int, n_slices: int) -> list[slice]:
    """Split the blocks into groups of about ``_PRODUCT_COLUMNS`` output columns.

    Args:
        n_blocks: Number of blocks ``M``.
        n_slices: Output columns per block.

    Returns:
        Consecutive slices of the block axis, at least one block each.
    """
    step = max(1, _PRODUCT_COLUMNS // max(n_slices, 1))
    return [slice(start, min(start + step, n_blocks)) for start in range(0, n_blocks, step)]


def _weigh_blocks(W: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Apply the weights to several blocks with one matrix product.

    A product with one column reads all of ``W`` for it. Side by side, the
    columns share one read.

    Args:
        W: Count weights, shape ``(r, N)``.
        values: Block values, shape ``(m, N, S)``.

    Returns:
        Weighted sums, shape ``(r, m, S)``.
    """
    m, n, n_slices = values.shape
    columns = values.transpose(1, 0, 2).reshape(n, m * n_slices)
    return (W @ columns).reshape(W.shape[0], m, n_slices)


def _bootstrap_jansen(
    W: np.ndarray, f_a: np.ndarray, f_blocks: np.ndarray, safe_variance: np.ndarray
) -> np.ndarray:
    """Jansen estimate of every block for a chunk of resamples.

    Equals :func:`_jansen_estimate` on gathered rows. The arguments are as in
    :func:`_bootstrap_closed`; the result has shape ``(R, M, S)``.
    """
    out = np.empty((W.shape[0], f_blocks.shape[0], f_a.shape[1]))
    for blocks in _block_groups(f_blocks.shape[0], f_a.shape[1]):
        squares = (f_a - f_blocks[blocks]) ** 2
        out[:, blocks] = 0.5 * _weigh_blocks(W, squares) / safe_variance[:, None]
    return out


def _bootstrap_estimates(
    rows: np.ndarray,
    f_joint: np.ndarray,
    f_blocks: np.ndarray,
    f_total: np.ndarray | None,
    f_other: np.ndarray | None,
    n_params: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap replicates of the index estimates, without gathering blocks.

    Each resample takes the same base points out of every block. The result
    is the point estimator applied to the gathered rows of every resample,
    in exact arithmetic. In floating point it agrees to rounding error of
    the centred sums (checked at rtol 1e-6, including a resample that misses
    outliers 1e8 sigma away). Peak memory is a few ``(r, N, S)`` blocks, with
    ``r`` set from the memory budget.

    Args:
        rows: Resample indices, shape ``(R, N)``.
        f_joint: Joint-block outputs, shape ``(N, S)``.
        f_blocks: First-order blocks ``(D, N, S)`` or, with ``f_other``, the
            subset blocks ``(2^D - 2, N, S)``.
        f_total: Total blocks ``(D, N, S)``, or ``None`` for ``subsets="all"``.
        f_other: Independent joint block ``B`` for ``subsets="all"``, else
            ``None``.
        n_params: Number of parameters ``D``.

    Returns:
        ``(first, second)`` replicates, each ``(R, M, S)`` with ``M = D`` or
        ``2^D - 1``.
    """
    n, n_slices = f_joint.shape
    shift = f_joint.mean(axis=0)
    g_a = f_joint - shift
    g_b = None if f_other is None else f_other - shift
    peak_sq = np.max(g_a**2, axis=0)
    for block in (*f_blocks, *(() if f_other is None else (f_other,))):
        peak_sq = np.maximum(peak_sq, np.max((block - shift) ** 2, axis=0))
    max_copies = _max_copies(f_joint)
    # The weight matrix is (r, N); the centred temporaries are (r, N, S) and
    # about four are live at once, so r is bounded by both.
    tensor_rows = get_memory_budget() // (4 * 8 * n * n_slices)
    chunk = max(1, min(_BOOT_WEIGHT_ELEMENTS // n, tensor_rows))
    first_parts: list[np.ndarray] = []
    second_parts: list[np.ndarray] = []
    for start in range(0, rows.shape[0], chunk):
        chunk_rows = rows[start : start + chunk]
        counts = resample_counts(chunk_rows, n)
        # Exact test for a zero resample variance. Its boolean (r, N, S)
        # temporaries are gone before the float64 ones below exist. A
        # constant full sample makes every resample constant, so this also
        # covers the point variance.
        constant = _resample_is_constant(counts, chunk_rows, f_joint, f_other, max_copies)
        W = counts / n
        safe, closed = _bootstrap_moments(W, g_a, g_b, f_blocks, shift, peak_sq, constant)
        if f_other is None:
            assert f_total is not None
            first_parts.append(closed)
            second_parts.append(_bootstrap_jansen(W, f_joint, f_total, safe))
        else:
            jansen = _bootstrap_jansen(W, f_joint, f_blocks, safe)
            one = np.where(np.isfinite(safe), 1.0, np.nan)[:, None]
            complement = np.arange(1, 2**n_params - 1) ^ (2**n_params - 1)
            first_parts.append(np.concatenate([closed, one], axis=1))
            second_parts.append(np.concatenate([jansen[:, complement - 1], one], axis=1))
    return np.concatenate(first_parts), np.concatenate(second_parts)


def analyze(
    samples: KucherenkoSamples,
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
    engine: Literal["jax", "rust"] = "jax",
) -> KucherenkoResult | IrregularResult:
    """Compute Kucherenko first-order and total indices from model outputs.

    The estimators run on the actual model outputs. No surrogate is fitted.
    This is the design-based counterpart to :func:`jaxgsa.vkoga.analyze`. It
    estimates the same two conditional-variance quantities, but it evaluates
    the model on a conditional-copula design instead of querying a fitted
    kernel surrogate. Under independent inputs the indices are the classic
    Sobol' ``S1`` and ``ST``.

    A design drawn with ``subsets="all"`` also gives the closed index
    ``closed`` and the total index ``subset_total`` of every subset of the
    inputs. ``result.shapley()`` and ``result.pme()`` turn them into exact
    Shapley effects and proportional marginal effects. The singleton entries
    come from the singleton blocks, and the variance is taken over the two
    independent joint blocks ``A`` and ``B`` together.

    Args:
        samples: Design from :func:`jaxgsa.kucherenko.sample`.
        Y: Model outputs evaluated at each row of
            ``samples.samples``, in the same row order. Accepted
            shapes: ``(n_runs,)``, ``(n_runs, K)``, or ``(n_runs, T, K)``.
            Indices are computed independently for every output slice.
        n_bootstrap: Number of bootstrap resamples for confidence intervals.
            ``0`` (default) computes no intervals. The resampling unit is one
            **base point**, which carries the joint row and all ``2D``
            conditional rows drawn around it. Base points are i.i.d., so
            resampling them is a clean bootstrap of the design; resampling
            individual rows would not be, because dropping part of a
            conditional block would leave the estimator reading rows that no
            longer line up. ``S1`` and ``ST`` get intervals, and so do
            ``closed`` and ``subset_total`` on a ``subsets="all"`` design. ``variance``
            does not: it is the denominator of both indices, a property of
            the joint block rather than a sensitivity measure, and its
            uncertainty is already inside the two index intervals.
        conf_level: Confidence level for the bootstrap intervals.
        ci_method: How the interval endpoints are formed. ``"quantile"``
            (default) reads them off the empirical bootstrap distribution.
            ``"gaussian"`` centres them on the point estimate and takes
            ``+/- z * sd`` of the bootstrap draws, which is smoother for a
            small ``n_bootstrap`` but assumes the draws are normal.
        key: A ``jax.random`` key for the bootstrap resampling. Required when
            ``n_bootstrap > 0``. Pass ``jax.random.key(0)`` if you have an
            integer seed.
        slice_chunk_size: Maximum number of flattened ``T*K`` output slices
            the estimators read at once. Every index is computed per slice,
            so the value changes only the peak memory and the wall clock,
            never an index. ``None`` (default) derives one from the active
            memory budget (:func:`jaxgsa.config.set_memory_budget`). An
            explicit value wins over the budget, is clamped to the number of
            slices, and must be an integer of at least 1.
        on_invalid: What to do about non-finite model outputs. The unit here
            is one base point, which appears once in the joint block and once
            in each of the ``2D`` conditional blocks, so a single bad value
            removes all ``2D + 1`` of its rows. ``"raise"`` (the default)
            refuses the sample, ``"propagate"`` lets the value reach the
            indices, and ``"drop"`` analyzes the surviving base points. See
            :mod:`jaxgsa._core.invalid`.
        verbose: If ``True`` (default), print a short summary to stdout: the
            problem and the data, the wall-clock timing, and the top
            parameters by ``ST``. Pass ``False`` for a silent run.
        keep_replicates: Keep the per-resample indices on
            ``KucherenkoResult.ci.replicates``. Off by default because they
            are large: ``n_bootstrap`` copies of two index arrays, or of four
            on a ``subsets="all"`` design. ``result.shapley()`` and
            ``result.pme()`` need them to give an interval.
        engine: Experimental; this keyword can still change. ``"jax"``
            (default) runs the NumPy estimators of this module, and draws
            the resamples with JAX. ``"rust"`` runs compiled CPU kernels, also
            for a ``subsets="all"`` design. The indices agree to rounding.
            The bootstrap of the Rust engine uses another random generator,
            so the same ``key`` gives different draws, and the intervals
            agree statistically, not digit by digit. It has no slice chunks,
            so it refuses ``slice_chunk_size``. It works in float64 for
            float32 outputs too.

    Returns:
        A :class:`KucherenkoResult` with ``S1`` and ``ST`` shaped ``(D,)``,
        ``(K, D)``, or ``(T, K, D)`` to mirror ``Y``, the optional ``S1_conf``
        and ``ST_conf`` intervals with the ``ci`` record that describes them,
        plus the ``invalid`` report.

    Raises:
        ImportError: If ``engine`` is ``"rust"`` and this installation
            does not have that engine, or it does not load.
        TypeError: If ``samples`` is not a ``KucherenkoSamples``.
        ValueError: If ``Y``'s shape violates the output contract; if
            ``on_invalid`` is not one of the four policies; if the sample
            holds a non-finite value under ``on_invalid="raise"``; if fewer
            than 2 base points survive a drop; if ``n_bootstrap`` is negative,
            ``conf_level`` is not in ``(0, 1)``, ``ci_method`` is not
            ``"quantile"`` or ``"gaussian"``, ``n_bootstrap > 0`` and no
            ``key`` was given, or ``slice_chunk_size`` is given and is not an
            integer of at least 1; or if ``engine`` is not a known name, or is
            a compiled engine with a ``slice_chunk_size``.

    Warns:
        JaxgsaWarning: If any output slice has zero variance (its indices are
            NaN), except under ``on_invalid="skip"``, where the indices are
            still NaN but there is no warning. Also if non-finite outputs are
            found under a policy that does not raise.
        JaxgsaWarning: If some bootstrap draws of an index are NaN (a
            resample of base points with equal joint outputs in a slice) and
            the interval leaves them out, with the number of such draws. This
            warning runs under every ``on_invalid`` policy.
    """
    require_design(
        samples, KucherenkoSamples, "jaxgsa.kucherenko.analyze", "jaxgsa.kucherenko.sample"
    )
    key = host.resolve_key(key, "kucherenko", engine)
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

    from jaxgsa.kucherenko import _SPEC

    problem = samples.problem
    N = samples.base_n
    D = samples.n_params
    all_subsets = samples.subsets == "all"
    n_blocks = samples.n_blocks

    ctx = prepare(
        _SPEC,
        problem,
        Y,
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
        n_expected=samples.n_runs,
        # A base point k feeds the joint row and every conditional row with
        # the same k, so one non-finite output anywhere invalidates all of
        # them. The design is block-major, so base point k sits at rows
        # k, N + k, 2N + k, … rather than in a contiguous run.
        n_units=N,
        # The map is the interleaved base-point pattern, built on the host
        # only where the check reads it (never under on_invalid='skip').
        unit_of_row=_unit_of_row_for_policy(on_invalid, lambda: np.tile(np.arange(N), n_blocks)),
        min_kept=2,
        # The denominator of both indices is the variance of the joint block
        # alone, not of the whole design, so the zero-variance check has to
        # wait until that block has been separated out below.
        warn_zero_variance=False,
        engine=engine,
    )
    keep, invalid = ctx.keep, ctx.invalid
    layout = ctx.layout
    n_time, n_out = ctx.Y3.shape[1], ctx.Y3.shape[2]
    out_axes = ctx.Y.shape[1:]
    # The host estimators run in float64; the results come back in Y's dtype
    # (float32 data stays float32 under x64).
    out_dtype = (
        ctx.Y.dtype if jnp.issubdtype(ctx.Y.dtype, jnp.floating) else jnp.result_type(float)
    )
    n_slices = n_time * n_out
    n_kept = int(keep.sum())
    rust = ctx.rust

    t0 = _verbose.tic()
    boot_first = boot_second = None
    if rust is not None:
        found = _compiled.estimates(
            ctx, n_blocks=n_blocks, subsets=all_subsets, seed=key, n_bootstrap=n_bootstrap
        )
        first_est, second_est, variance = found.first, found.second, found.variance
        if found.draws is not None:
            boot_first, boot_second = found.draws
        f_joint, zero_stats = found.joint, (found.zero, found.zero.sum())
    else:
        # A host view of the caller's Y, blocks first. On a CPU backend this is
        # zero-copy, and NumPy's reshape of it is a view. ctx is dropped so the
        # promoted copy it holds (ctx.Y3, a full copy of Y for rank 1 or 2) does
        # not stay alive through the estimators.
        Y_blocks = np.asarray(ctx.Y).reshape(n_blocks, N, n_slices)
        # The estimators square float64 values, so only huge float64 outputs need a
        # scale. The indices do not depend on it. The variance is scaled back below.
        y_scale = np.ones(n_slices)
        if ctx.Y.dtype == jnp.float64:
            if keep.all():
                y_scale = np.asarray(_moments.overflow_scale(ctx.Y)).reshape(n_slices)
            else:
                # Only the surviving base points may set the scale. A dropped
                # point with a huge finite value would otherwise shrink the kept
                # rows until their variances underflow to zero.
                for block in range(n_blocks):
                    scale = np.asarray(_moments.overflow_scale(Y_blocks[block][keep])).reshape(
                        n_slices
                    )
                    y_scale = np.minimum(y_scale, scale)
            if (y_scale != 1).any():
                Y_blocks = Y_blocks * y_scale
        del ctx

        idx = None
        if n_bootstrap > 0:
            assert key is not None  # refused by the missing-key check above
            idx = np.asarray(draw_row_matrix(key, n_bootstrap, n_kept))

        # The estimators work in float64 on the host. Converting all of Y at
        # once costs twice its float32 size, plus the estimators' temporaries on
        # top. Instead the point estimates read one (N, S) block at a time
        # (_HostBlocks), and only when even that is over the memory budget (or
        # the caller set slice_chunk_size) are the output slices taken a chunk at
        # a time. Every estimate is per slice,
        # so neither choice changes an index. The bootstrap reads every block of
        # a chunk many times, so it converts its chunk once, sized to half the
        # budget; it sizes its own resample temporaries from the budget.
        per_slice = 2 * n_blocks * N * 8 if n_bootstrap > 0 else _KUCHERENKO_LIVE_COPIES * N * 8
        width = resolve_batch_size(per_slice, n_slices, slice_chunk_size)
        keep_mask = None if keep.all() else keep
        parts: list[tuple[np.ndarray, ...]] = []
        boot_parts: list[tuple[np.ndarray, np.ndarray]] = []
        joint_parts: list[np.ndarray] = []
        for start in range(0, n_slices, width):
            lazy = _HostBlocks(Y_blocks, keep_mask, slice(start, start + width))
            F: _Blocks = lazy.materialize() if idx is not None else lazy
            f_joint = F[0]  # (N, w)
            if all_subsets:
                f_other = F[1]  # (N, w) — independent joint block B
                # The denominator here is the variance of the pooled A and B
                # rows, so the zero-variance warning and mask below read the same
                # rows. Block A alone set to 0.3, with B varying, gave NaN indices
                # and the warning, while the denominator was 0.55.
                joint_parts.append(np.concatenate([f_joint, f_other], axis=0))
                f_sub = F[2:]  # (2^D - 2, N, w) — block for mask m at row m - 1
                parts.append(_estimate_subsets(f_joint, f_other, f_sub, D))
                if idx is not None:
                    assert isinstance(f_sub, np.ndarray)
                    boot_parts.append(_bootstrap_estimates(idx, f_joint, f_sub, None, f_other, D))
            else:
                # Keep a copy: a view of F[0] would keep the whole materialised
                # float64 chunk alive after ``del F``, for every chunk.
                joint_parts.append(np.array(f_joint))
                f_first = F[1 : D + 1]  # (D, N, w) — z redrawn given x_i
                f_total = F[D + 1 :]  # (D, N, w) — x_i redrawn given z
                parts.append(_estimate(f_joint, f_first, f_total))
                if idx is not None:
                    assert isinstance(f_first, np.ndarray) and isinstance(f_total, np.ndarray)
                    boot_parts.append(
                        _bootstrap_estimates(idx, f_joint, f_first, f_total, None, D)
                    )
            del F

        # The joint rows (block A, or blocks A and B with subsets="all") are 1 /
        # n_blocks or 2 / n_blocks of the design, so the whole of them is cheap
        # to hold for the one zero-variance warning over every slice.
        f_joint = joint_parts[0] if len(joint_parts) == 1 else np.concatenate(joint_parts, axis=1)
        del joint_parts
        # One scan feeds the warning and the NaN mask below, so the slices the
        # warning names are exactly the slices reported as NaN. The estimators
        # test a constant slice exactly too; this scan also flags a variance that
        # underflows to 0 in Y's dtype.
        zero_stats = _zero_variance_stats_of(cast(Array, f_joint))
        first_est, second_est, variance = (
            np.concatenate([part[i] for part in parts], axis=-1) for i in range(3)
        )
        # Two steps: the square of the scale underflows. A variance that does not fit
        # the dtype is infinite.
        with np.errstate(over="ignore"):
            variance = variance / y_scale / y_scale
        if boot_parts:
            boot_first, boot_second = (
                np.concatenate([part[i] for part in boot_parts], axis=-1) for i in range(2)
            )  # (R, D or 2^D - 1, S)
    zero_slices = np.asarray(zero_stats[0])  # (S,)
    # The mask applies under every policy. The warning follows prepare()'s
    # rule: on_invalid="skip" promises no zero-variance warning.
    if on_invalid != "skip":
        _warn_zero_variance_slices(
            # Read on the host, like the rest of this module (see its docstring).
            cast(Array, f_joint.reshape((-1, *out_axes))),
            output_names=problem.output_names,
            method="jaxgsa.kucherenko.analyze",
            stacklevel=_user_stacklevel(),
            zero_stats=zero_stats,
        )
    # (M, S) estimates: a flagged slice is NaN in every index, as warned.
    first_est = np.where(zero_slices, np.nan, first_est)
    second_est = np.where(zero_slices, np.nan, second_est)
    closed = subset_total = None
    singles = (1 << np.arange(D)) - 1
    if all_subsets:
        closed, subset_total = first_est, second_est
        S1, ST = closed[singles], subset_total[singles]
    else:
        S1, ST = first_est, second_est

    # A compiled engine works on NumPy arrays up to the result.
    as_array: Any = jnp.asarray if rust is None else np.asarray

    def _shape(index: np.ndarray) -> Any:
        """Reshape a ``(..., M, S)`` block to the output contract, ``M`` last."""
        lead = index.shape[:-2]
        arr = np.moveaxis(index, -2, -1).reshape(*lead, n_time, n_out, index.shape[-2])
        return layout.squeeze(as_array(arr, dtype=out_dtype), n_trailing=1)

    confs: Mapping[str, Any] = {}
    ci: CIInfo | None = None
    if boot_first is not None and boot_second is not None:
        boot_first = np.where(zero_slices, np.nan, boot_first)
        boot_second = np.where(zero_slices, np.nan, boot_second)
        point = {"S1": _shape(S1), "ST": _shape(ST)}
        if all_subsets:
            assert closed is not None and subset_total is not None
            point |= {"closed": _shape(closed), "subset_total": _shape(subset_total)}
            draws = {
                "S1": _shape(boot_first[:, singles]),
                "ST": _shape(boot_second[:, singles]),
                "closed": _shape(boot_first),
                "subset_total": _shape(boot_second),
            }
        else:
            draws = {"S1": _shape(boot_first), "ST": _shape(boot_second)}
        interval_of: Any = interval if rust is None else partial(host.interval, rust)
        confs, ci = interval_of(
            point,
            draws,
            level=conf_level,
            method=ci_method,
            n_bootstrap=n_bootstrap,
            keep_replicates=keep_replicates,
        )
        report_dropped_draws(
            "jaxgsa.kucherenko.analyze", draws, n_bootstrap, cause=_DROPPED_DRAW_CAUSE
        )

    with np.errstate(over="ignore"):  # a variance that does not fit the dtype is infinite
        variance_shaped = layout.squeeze(
            as_array(variance.reshape(n_time, n_out), dtype=out_dtype), n_trailing=0
        )
    confs = {name: to_device(value) for name, value in confs.items()}
    result = KucherenkoResult(
        S1=to_device(_shape(S1)),
        ST=to_device(_shape(ST)),
        problem=problem,
        variance=to_device(variance_shaped),
        invalid=invalid,
        S1_conf=confs.get("S1"),
        ST_conf=confs.get("ST"),
        ci=ci,
        closed=None if closed is None else to_device(_shape(closed)),
        subset_total=None if subset_total is None else to_device(_shape(subset_total)),
        closed_conf=confs.get("closed"),
        subset_total_conf=confs.get("subset_total"),
        engine=engine,
    )

    if verbose:
        elapsed = _verbose.stop(t0, result.S1, result.ST)
        if engine != "jax":
            engine_note = f"engine: {engine}"
        else:
            origin = (
                "user-set" if slice_chunk_size is not None else "resolved from the memory budget"
            )
            engine_note = f"slice_chunk_size: {width} ({origin})"
        _verbose.analysis_summary(
            method="jaxgsa.kucherenko.analyze",
            problem=problem,
            dependence=problem.dependence,
            n_runs=n_blocks * n_kept,
            T=n_time,
            K=n_out,
            invalid=invalid,
            timings=[("compute", elapsed)],
            notes=[
                engine_note,
                f"design: {problem.dependence} "
                f"({'subsets=all, 2^D' if all_subsets else '2D+1'} = {n_blocks} "
                f"blocks of {n_kept} base points)",
            ],
            index_name="ST",
            values=result.ST,
            conf=result.ST_conf,
        )
    return result
