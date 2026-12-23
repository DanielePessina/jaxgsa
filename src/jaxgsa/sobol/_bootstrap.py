"""Bootstrap resampling kernels for confidence intervals on Sobol indices.

Bootstrap strategy
------------------
Given N base model evaluations, the code draws R resamples of N row indices
in [0, N), which is sampling with replacement. Draw ``r`` comes from its own
key, ``keys[r]``, so no draw depends on the chunk width or the memory budget,
and no ``(R, N)`` index matrix ever exists.

A resample is stored as a count row: how often each base row was drawn. Every
Sobol estimator is a function of sample means, so the indices of a resample
are a function of the count-weighted means of a per-row feature matrix (see
:func:`jaxgsa.sobol._estimators.moment_form`). The features depend on the data
only. One matrix product ``counts @ features`` gives all resamples of a
slice, with no gather of ``N`` rows per resample.

A resample can draw rows whose outputs are all equal. Its variance is then
exactly zero, and its indices are NaN. The exact test for this needs extra
feature columns, which can be most of the matrix. So the kernel runs without
them first. A bound on the rounding error then shows whether any variance could
be exactly zero. Only then does the same chunk run again with the columns.

Dimensions used throughout:
    R = number of bootstrap resamples
    N = number of base-sample evaluations (base_n)
    D = number of input parameters
    S = number of flattened (T, K) output slices

Chunking
~~~~~~~~
:func:`_resample_kernel` builds the count rows for one chunk of resamples
once and shares them across every output slice of the chunk. The chunks are
looped over on the host. Both axes are bounded: the slice width follows
``slice_chunk_size`` and the resample width follows the active transient-memory
budget.

When ``keep_replicates=False``, the caller processes one output chunk at a
time and reduces its ``R`` draws to confidence endpoints before moving on.
With ``keep_replicates=True`` the full draw arrays are assembled deliberately
for the result's public ``ci.replicates`` field.

A trailing chunk narrower than the rest would trace the jitted resampler a
second time, so it is padded back to the full width and the answer is sliced
back. The padded lanes are separate, so this too is exact.

With ``near_constant=True`` the draws that are large are counted too, per slice and resample,
the draws that :func:`jaxgsa.sobol._estimators.count_near_constant` finds. The
denominators come from the sums the draws are made from, so no output is read
again. The count is a second compiled program. Inside the resampler, more reads
of the denominators changed how XLA fuses the Janon-Monod and Martinez draws,
and so their last bits.
"""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.bootstrap import draw_rows
from jaxgsa.sobol._chunking import pad_slice_axis
from jaxgsa.sobol._estimators import (
    check_exact_count,
    constant_draw_tolerance,
    count_near_constant,
    may_have_zero_denominator,
    moment_form,
    moment_shares,
)


@partial(jax.jit, static_argnames=("estimator", "n"))
def _count_near_constant(
    S1: Array, ST: Array, S2: Array | None, sums: Array, estimator: str, n: int
) -> Array:
    """Count the large draws of each slice and resample from the resampler's output."""
    shares = jax.vmap(lambda s: moment_shares(estimator, s, n, S1.shape[-1]))(sums)
    return count_near_constant(S1, ST, S2, *shares)


@partial(jax.jit, static_argnames=("estimator", "calc_second_order", "n", "n_params"))
def _needs_exact_test(
    sums: Array, estimator: str, calc_second_order: bool, n: int, n_params: int
) -> Array:
    """Whether any slice and resample could have a zero denominator."""
    test = partial(may_have_zero_denominator, estimator, calc_second_order, n=n, D=n_params)
    return jnp.any(jax.vmap(lambda s: test(sums=s))(sums))


def _pair_products(AB: Array, BA: Array) -> Array:
    """Return ``(BA_j AB_k + BA_k AB_j) / 2`` for each pair ``j < k``, shape ``(N, pairs)``."""
    j, k = np.triu_indices(AB.shape[1], 1)
    return 0.5 * (BA[:, j] * AB[:, k] + BA[:, k] * AB[:, j])


def _symmetric(pairs: Array, D: int) -> Array:
    """Put values of the pairs ``j < k`` into symmetric ``(D, D)`` matrices with a 0 diagonal."""
    j, k = np.triu_indices(D, 1)
    out = jnp.zeros((*pairs.shape[:-1], D, D), pairs.dtype)
    return out.at[..., j, k].set(pairs).at[..., k, j].set(pairs)


@lru_cache(maxsize=None)
def _resample_kernel(estimator: str, calc_second_order: bool, n_params: int, exact_test: bool):
    """Build the jitted bootstrap resampler for one estimator and design.

    Args:
        estimator: The estimator name, as validated by ``analyze``.
        calc_second_order: Whether the design carries the BA blocks.
        n_params: Number of input parameters, ``D``.
        exact_test: Whether to carry the exact test columns, see
            :func:`jaxgsa.sobol._estimators.moment_form`.

    Returns:
        A jitted function ``(keys, A, AB, BA, B) -> (S1, ST, S2, sums)``. ``keys``
        has shape ``(R_chunk,)``. ``A`` and ``B`` have shape ``(C, N)`` and
        ``AB`` and ``BA`` have shape ``(C, N, D)`` for a chunk of ``C``
        slices. ``BA`` is ``None`` without second order, and ``S2`` is then
        ``None``. Outputs have shape ``(C, R_chunk, D)`` and
        ``(C, R_chunk, D, D)``. ``S2`` is symmetric and its diagonal has no
        meaning. ``sums`` holds the weighted sums ``C @ F``, shape
        ``(C, R_chunk, P)``.
    """
    features, finalize = moment_form(estimator, calc_second_order, n_params, exact_test=exact_test)
    highest = jax.lax.Precision.HIGHEST

    def resample(keys: Array, A: Array, AB: Array, BA: Array | None, B: Array):
        n = A.shape[1]
        check_exact_count(n, A.dtype)
        rows = jax.vmap(lambda k: draw_rows(k, n))(keys)
        counts = jax.vmap(lambda r: jnp.bincount(r, length=n))(rows).astype(A.dtype)
        F = jax.vmap(features)(A, AB, B, BA)
        P = F.shape[-1]
        if calc_second_order:
            # S2 is reported symmetrised, so each pair needs one column.
            assert BA is not None
            F = jnp.concatenate([F, jax.vmap(_pair_products)(AB, BA)], axis=-1)
        # Weighted sums, not means: finalize divides by n itself, after it has
        # compared the test columns with 0 and n exactly (see moment_form).
        sums = jnp.einsum("rn,snp->srp", counts, F, precision=highest)
        cross = _symmetric(sums[..., P:], n_params) if calc_second_order else None
        sums = sums[..., :P]
        S1, ST, S2 = jax.vmap(lambda s, c: finalize(s, c, n))(sums, cross)
        return S1, ST, S2, sums

    return jax.jit(resample)


def _bootstrap_indices(
    keys: Array,
    A: Array,
    AB: Array,
    BA: Array | None,
    B: Array,
    slice_chunk_size: int,
    estimator: str,
    *,
    resample_chunk_size: int | None = None,
    near_constant: bool,
) -> tuple[Array, Array, Array | None, Array | None]:
    """Bootstrap Sobol indices over every output slice.

    Iterates over the output slices in chunks of ``slice_chunk_size`` and the
    resample keys in chunks of ``resample_chunk_size``.

    Args:
        keys: One PRNG key per resample, shape ``(R,)``, from
            :func:`jaxgsa._core.bootstrap.resample_keys`. Shared across
            slices, so every output sees the same resamples.
        A: Model outputs from sample matrix A, shape ``(S, N)``.
        AB: Model outputs from the AB cross-matrices, shape ``(S, N, D)``.
        BA: Model outputs from the BA cross-matrices, shape ``(S, N, D)``, or
            ``None`` to run the first/total-order-only formulas.
        B: Model outputs from sample matrix B, shape ``(S, N)``.
        slice_chunk_size: Maximum output slices in a single device call.
        estimator: Which named estimator to resample. The bootstrap must use
            the same formulas as the point estimate, or the interval would
            describe a different quantity from the number at its centre.
        resample_chunk_size: Maximum bootstrap resamples in one device call.
            ``None`` keeps all keys together for compatibility with direct
            internal callers; the analysis path resolves this width from the
            transient memory budget before calling here.
        near_constant: Whether to count the large draws of each resample. The
            outputs must then be standardized to variance 1 per slice.

    Returns:
        ``S1_boot``, ``ST_boot``: first- and total-order indices per slice
        and resample, shape ``(S, R, D)``. ``S2_boot``: second-order indices,
        shape ``(S, R, D, D)``, symmetric, or ``None`` when ``BA`` is ``None``.
        ``near``: the counts, shape ``(S, R)``, or ``None``.
    """
    calc_second_order = BA is not None
    n_slices = A.shape[0]
    n_bootstrap = keys.shape[0]
    cs = max(1, min(slice_chunk_size, n_slices))
    rs = (
        n_bootstrap
        if resample_chunk_size is None
        else max(1, min(resample_chunk_size, n_bootstrap))
    )
    n, n_params = A.shape[1], AB.shape[2]
    # Above this tolerance an ordinary resample would fail the cheap test too.
    exact_only = constant_draw_tolerance(n, A.dtype) > 0.1
    exact = _resample_kernel(estimator, calc_second_order, n_params, True)
    fast = _resample_kernel(estimator, calc_second_order, n_params, exact_only)

    s1_parts, st_parts, s2_parts, near_parts = [], [], [], []
    for start in range(0, n_slices, cs):
        end = min(start + cs, n_slices)
        actual = end - start
        # A short trailing output chunk is padded back to C so the jitted
        # resampler traces once rather than twice.
        A_chunk = pad_slice_axis(A[start:end], cs)
        AB_chunk = pad_slice_axis(AB[start:end], cs)
        B_chunk = pad_slice_axis(B[start:end], cs)
        BA_chunk = None if BA is None else pad_slice_axis(BA[start:end], cs)
        s1_draws, st_draws, s2_draws, near_draws = [], [], [], []
        for resample_start in range(0, n_bootstrap, rs):
            resample_end = min(resample_start + rs, n_bootstrap)
            n_real = resample_end - resample_start
            key_chunk = keys[resample_start:resample_end]
            if n_real < rs:
                # Pad a ragged resample tail back to the compiled width with
                # copies of the first key. The padded draws are sliced away
                # below, and draw r depends on keys[r] alone.
                key_chunk = jnp.concatenate([key_chunk, jnp.repeat(key_chunk[:1], rs - n_real)])
            data = (key_chunk, A_chunk, AB_chunk, BA_chunk, B_chunk)
            s1, st, s2, sums = fast(*data)
            if not exact_only and _needs_exact_test(
                sums, estimator, calc_second_order, n, n_params
            ):
                s1, st, s2, sums = exact(*data)
            s1_draws.append(s1[:, :n_real])
            st_draws.append(st[:, :n_real])
            if s2 is not None:
                s2_draws.append(s2[:, :n_real])
            if near_constant:
                counts = _count_near_constant(s1, st, s2, sums, estimator, n)
                near_draws.append(counts[:, :n_real])
        s1_parts.append(jnp.concatenate(s1_draws, axis=1)[:actual])
        st_parts.append(jnp.concatenate(st_draws, axis=1)[:actual])
        if calc_second_order:
            s2_parts.append(jnp.concatenate(s2_draws, axis=1)[:actual])
        if near_constant:
            near_parts.append(jnp.concatenate(near_draws, axis=1)[:actual])

    S1 = jnp.concatenate(s1_parts)
    ST = jnp.concatenate(st_parts)
    S2 = jnp.concatenate(s2_parts) if calc_second_order else None
    return S1, ST, S2, jnp.concatenate(near_parts) if near_constant else None
