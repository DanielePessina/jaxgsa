"""eFAST analysis: compute S1 and ST from Fourier amplitude decomposition.

For each parameter i the model output along its search curve is
Fourier-transformed. First-order indices are estimated from the power
at harmonics of the focal frequency omega_0, and total-order indices
from the complementary low-frequency content.

eFAST reports no confidence interval, and that is a property of the design
rather than a missing feature. Its resampling unit is the search curve, one
per parameter, and a curve is an ordered sweep read by a discrete Fourier
transform: removing a point does not shrink the sample, it changes what the
estimator computes. With exactly one curve per parameter there is nothing to
resample, so :func:`analyze` takes no ``n_bootstrap``. An eFAST interval needs
replicated designs drawn with different random phase shifts, which is a change
to :func:`jaxgsa.efast.sample`, not a keyword on :func:`analyze`.

Array shape conventions used throughout:
    N: number of samples per search curve (``n_per_curve``)
    D: number of input parameters
    T: number of time steps (singleton-squeezed when absent)
    K: number of output variables (singleton-squeezed when absent)

References:
    Saltelli, Tarantola & Chan (1999). Technometrics 41(1):39-56.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core import moments as _moments
from jaxgsa._core import verbose as _verbose
from jaxgsa._core.batching import resolve_batch_size
from jaxgsa._core.engines import COMPILED_ENGINES, ENGINE_NAMES
from jaxgsa._core.entry import (
    _user_stacklevel,
    check_scalars,
    one_of,
    positive_int,
    prepare,
    require,
)
from jaxgsa._core.host import host_array
from jaxgsa._core.invalid import OnInvalid
from jaxgsa._core.irregular import (
    IrregularResult,
    IrregularY,
    _fwd_kwargs,
    _is_irregular_y,
    analyze_irregular,
)
from jaxgsa._core.sampling import require_design
from jaxgsa._core.validation import (
    YLayout,
    _layout_of,
    _zero_variance_mask,
    row_count_message,
    to_device,
)
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.efast import _blood
from jaxgsa.efast._result import EFASTResult
from jaxgsa.efast._sampling import EFASTSamples, _frequency_plan

# Keyword-only parameters the irregular engine forwards unchanged to the
# per-channel recursive analyze() calls. verbose is excluded:
# the engine owns it.
_IRREGULAR_KWARGS = ("slice_chunk_size", "on_invalid", "engine")

# Live length-N arrays the per-slice kernel holds at once: the padded curve
# batch, the complex spectrum (two reals per element), its magnitude, and the
# one-sided power spectrum, plus headroom for the reduction temporaries. The
# automatic ``slice_chunk_size`` is sized against this, so it tracks the
# memory budget instead of a hard-coded slice count.
_EFAST_LIVE_ARRAYS = 8


def _compute_indices(
    Y_curve: Array, N: int, M: int, omega_0: int, analysis_max: int
) -> tuple[Array, Array, Array]:
    """Compute S1 and ST for a single search curve.

    Args:
        Y_curve: Model outputs along one search curve, shape ``(N,)``.
        N: Number of samples in the curve.
        M: Interference factor.
        omega_0: Primary frequency, from the design's frequency plan.
        analysis_max: Top of the analysis band, from the same plan. It is
            wider than the band the sampler assigned carriers in; see
            :class:`jaxgsa.efast._sampling._FrequencyPlan`.

    Returns:
        A tuple ``(S1, ST, no_variance)`` of scalar arrays. ``no_variance``
        is the boolean the NaN of ``S1`` and ``ST`` comes from: the curve is
        constant, or its spread underflows to 0 in the working dtype.
    """
    # Discrete Fourier spectrum of the model output along one search curve.
    # The curve is centred first. Its mean only feeds the DC bin, which is
    # never read, but in float32 the round-off of an N * mean DC term leaks
    # into every other bin and swamps the variance of a large-mean output.
    # The curve is first multiplied by a power of 2 that brings its spread
    # into [0.5, 1), so the squared amplitudes below cannot underflow or
    # overflow. The product is exact, and S1 and ST are ratios, so the scale
    # cancels exactly. The spread of (highest, lowest) is the spread of the
    # curve.
    highest, lowest = jnp.max(Y_curve), jnp.min(Y_curve)
    Y_scaled = Y_curve * _moments.power_of_two_scale(jnp.stack([highest, lowest]))
    # The curve is real, so the negative frequencies repeat the positive ones.
    f = jnp.fft.rfft(Y_scaled - jnp.mean(Y_scaled))
    # The squares below use the real and imaginary parts, not jnp.abs: abs has
    # no finite gradient at 0, where a constant curve puts every bin.
    f = f / N
    power = f.real**2 + f.imag**2
    # One-sided power spectrum |F_k/N|^2, positive frequencies only. The DC
    # term at k=0 is skipped. Dividing by N before squaring keeps N**2 out of
    # the jitted kernel: as a Python int it would trace as int32, which
    # overflows for N >= 46341 (SALib divides the same way, for the same
    # reason). S1 and ST are both ratios of these values, so the normaliser
    # cancels either way.
    Sp = power[1 : (N + 1) // 2]
    V = 2.0 * jnp.sum(Sp)
    if N % 2 == 0:
        V = V + power[N // 2]

    # First-order partial variance: sum the power at the harmonics p*omega_0
    # for p = 1..M. Those frequencies carry variance attributable to the focal
    # parameter alone.
    harmonics = jnp.arange(1, M + 1) * omega_0
    D1 = 2.0 * jnp.sum(Sp[harmonics - 1])

    # Complementary variance: power at frequencies 1..analysis_max, DC
    # excluded, where Sp[k] holds frequency k+1. Everything in that band comes
    # from the non-focal parameters — the carriers the sampler assigned, and
    # the interference between them, which lands on frequencies nobody was
    # assigned. The band is therefore wider than the assigned band on purpose.
    compl_range = jnp.arange(analysis_max)
    Dt = 2.0 * jnp.sum(Sp[compl_range])

    # A constant curve has no variance to attribute, so S1 and ST are
    # 0/0. max == min is the exact test (jaxgsa's _is_constant_slice
    # semantics): a constant float32 curve leaves FFT round-off behind, so
    # V is tiny-but-nonzero and a V == 0 guard would miss it. V == 0 is left
    # for a curve whose spread itself underflows, which the scale above
    # cannot help. Both cases are in one flag, which analyze() reads for the
    # per-curve warning, so the warning names the entries this flag sets to
    # NaN.
    no_variance = (highest == lowest) | (V == 0)
    # Double where: divide by a safe 1 on such a curve, so that its zero
    # cotangent does not become NaN in reverse mode.
    safe_V = jnp.where(no_variance, 1.0, V)
    S1 = jnp.where(no_variance, jnp.nan, D1 / safe_V)
    ST = jnp.where(no_variance, jnp.nan, 1.0 - Dt / safe_V)
    return S1, ST, no_variance


# ---------------------------------------------------------------------------
# Cached JIT kernels
# ---------------------------------------------------------------------------


def _row_count_message(n_rows: int, N: int, D: int, n_runs: int) -> str:
    """Build the eFAST "wrong number of Y rows" message.

    The text comes from the shared :func:`row_count_message`, so it names
    ``design.samples`` as every other design-based method does. eFAST adds
    how the design arrives at its row count.

    Args:
        n_rows: The number of rows ``Y`` actually has.
        N: ``n_per_curve`` from the design.
        D: Number of parameters, one search curve each.
        n_runs: The row count the design expects.

    Returns:
        The error text, naming both the mismatch and how to fix it.
    """
    return row_count_message(
        n_rows,
        n_runs,
        "design.samples",
        detail=f" (n_runs = n_per_curve * D = {N} * {D})",
    )


# The closure captures concrete (N, M, omega_0), so jnp.arange() sees Python
# ints rather than JAX tracers. vmap traces the Y_curve argument only.


@lru_cache(maxsize=32)
def _get_efast_kernel(N: int, M: int, omega_0: int, analysis_max: int):
    """Build and cache a JIT-compiled eFAST kernel for one design.

    Every argument is a plain Python int, so it can serve as a cache key. The
    frequency plan itself holds a NumPy array and must not be passed here;
    read its fields instead.

    Args:
        N: Number of samples per search curve.
        M: Interference factor.
        omega_0: Primary frequency, from the design's frequency plan.
        analysis_max: Top of the analysis band, from the same plan.

    Returns:
        A compiled callable mapping a batch of curve outputs, vmapped over a
        leading curve axis, to ``(S1, ST, no_variance)``.
    """

    def kernel(Y_curve: Array) -> tuple[Array, Array, Array]:
        return _compute_indices(Y_curve, N, M, omega_0, analysis_max)

    return jax.jit(jax.vmap(kernel))


@lru_cache(maxsize=32)
def _get_slice_chunk(D: int, N: int, width: int):
    """Build the jitted gather of ``width`` output slices, all ``D`` curves each.

    The chunk holds every search curve of ``width`` consecutive output
    slices, as ``D * width`` rows of length ``N``: row ``d * width + j`` is
    curve ``d`` of slice ``start + j``. The reshapes and the gather run inside
    one executable, so the only new buffer is the ``(D * width, N)`` chunk.
    Done eagerly, the reshape of ``Y`` to ``(D, N, T * K)`` alone writes a
    full copy of ``Y`` on every chunk. The chunk start is a traced scalar, so
    every chunk of a call shares one compilation, the ragged last one
    included.

    Args:
        D: Number of search curves.
        N: Number of samples per curve.
        width: Output slices per chunk.

    Returns:
        A jitted function of ``(Y, start)``, with ``Y`` the outputs at any
        rank, ``(D * N, ...)``, returning the ``(D * width, N)`` chunk.
        Slices past the end repeat the last slice; the caller drops them.
    """

    def fn(Y: Array, start: Array) -> Array:
        flat = Y.reshape(D, N, -1)
        n_slices = flat.shape[2]
        cols = jnp.minimum(start + jnp.arange(width), n_slices - 1)
        return flat[:, :, cols].transpose(0, 2, 1).reshape(D * width, N)

    return jax.jit(fn)


def _slice_width(
    D: int, N: int, n_slices: int, dtype: np.dtype, slice_chunk_size: int | None
) -> int:
    """Resolve the output slices per vmapped batch.

    One output slice costs ``D`` search curves, each a handful of length-N
    arrays, so the automatic width follows the transient-memory budget.

    Args:
        D: Number of search curves.
        N: Number of samples per curve.
        n_slices: Flattened output slices ``T*K``.
        dtype: dtype of the outputs.
        slice_chunk_size: The caller's slices per batch, or ``None``.

    Returns:
        The width, between 1 and ``n_slices``.
    """
    itemsize = jnp.dtype(jnp.result_type(dtype, jnp.float32)).itemsize
    return resolve_batch_size(_EFAST_LIVE_ARRAYS * D * N * itemsize, n_slices, slice_chunk_size)


@jax.jit
def _mask_zero_slices(
    S1: Array, ST: Array, no_variance: Array, Y: Array, slice_zero: Array | None
) -> tuple[Array, Array, Array]:
    """Set the slices that :func:`prepare` flags to NaN, and drop their curve flags.

    :func:`prepare` also flags a slice that varies but whose variance
    underflows to 0. The kernel scales each curve, so it can give numbers
    there, while the slice warning says NaN. The test here is the one of that
    warning, so the two always agree.

    Args:
        S1: First-order indices, ``(D, T * K)``, or ``(D,)`` for one slice.
        ST: Total-order indices, same shape.
        no_variance: The kernel's flags, same shape.
        Y: Outputs at any rank, ``(D * N, ...)``.
        slice_zero: The mask :func:`prepare` computed, ``(T * K,)``, or
            ``None`` to compute it from ``Y``.

    Returns:
        ``(S1, ST, no_variance)``, same shapes. The flags are False in the
        slices :func:`prepare` flags, because the slice warning covers them.
    """
    if slice_zero is None:
        slice_zero = _zero_variance_mask(Y.reshape(Y.shape[0], -1))
    return (
        jnp.where(slice_zero, jnp.nan, S1),
        jnp.where(slice_zero, jnp.nan, ST),
        no_variance & ~slice_zero,
    )


def _warn_zero_variance_curves(no_variance: Array | np.ndarray, *, stacklevel: int) -> None:
    """Warn about the search curves whose indices are NaN for lack of variance.

    The flags come from the kernel itself (:func:`_compute_indices`). The
    count is the curves whose ``S1`` and ``ST`` it set to NaN, outside the
    output slices that :func:`prepare` flags as a whole
    (:func:`_mask_zero_slices`), because the slice warning covers those. The
    kernel flags a constant curve (``max == min``; a ``var == 0`` test misses a constant
    such as 0.1, whose variance rounds to about 1e-33 in float64), or a curve
    whose spread underflows to 0. When every curve of a slice is constant at
    a different value, they all count: that slice varies, so :func:`prepare`
    does not warn, and every index of it is NaN.

    Args:
        no_variance: The flags of :func:`_indices_from_outputs`.
        stacklevel: ``stacklevel`` for the warning, from
            :func:`jaxgsa._core.entry._user_stacklevel`.
    """
    n_zero_curves = int(no_variance.sum())
    if n_zero_curves > 0:
        warnings.warn(
            f"jaxgsa.efast: {n_zero_curves} search-curve/output slice(s) have zero "
            "variance — corresponding indices will be NaN",
            stacklevel=stacklevel,
            category=JaxgsaWarning,
        )


def _indices_from_outputs(
    Y: Array,
    D: int,
    N: int,
    M: int,
    omega_0: int,
    analysis_max: int,
    slice_chunk_size: int | None,
    slice_zero: Array | None = None,
) -> tuple[Array, Array, Array]:
    """Run the eFAST kernel over every output slice of ``Y``.

    This is the shared estimator body of :func:`analyze` and :func:`indices`,
    so the two can never report different numbers. Everything it branches on
    is a shape or a Python scalar, and it reads no array value on the host.

    ``Y`` stays at the caller's rank. Promoting it to ``(n_runs, T, K)``
    outside a trace is an eager reshape that copies all of it; the chunk
    gather folds the trailing axes inside its own executable instead.

    Args:
        Y: Model outputs, ``(n_runs,)``, ``(n_runs, K)`` or ``(n_runs, T, K)``.
        D: Number of parameters, which is also the number of search curves.
        N: Number of samples per search curve.
        M: Interference factor.
        omega_0: Primary frequency, from the design's frequency plan.
        analysis_max: Top of the analysis band, from the same plan.
        slice_chunk_size: Output slices (of the ``T*K``) per vmapped batch,
            each with all ``D`` search curves, or ``None`` to derive one from
            the memory budget.
        slice_zero: The zero-variance mask of the output slices, if
            :func:`prepare` computed it, or ``None`` to compute it here.

    Returns:
        ``(S1, ST, no_variance)``. ``S1`` and ``ST`` are at the caller's own
        rank: ``(D,)``, ``(K, D)`` or ``(T, K, D)``. ``no_variance`` is the
        kernel's flag per curve and output slice, ``(D, T * K)`` (``(D,)``
        for a rank-1 ``Y``): ``True`` where the curve has no variance in a
        slice that varies as a whole.
    """
    layout = _layout_of(Y)
    if layout is YLayout.SCALAR:
        # Scalar path: split the contiguous search curves into (D, N) and
        # vmap over the D curves only. Y is one value per run, so the eager
        # reshape is cheap.
        kernel = _get_efast_kernel(N, M, omega_0, analysis_max)
        return _mask_zero_slices(*kernel(Y.reshape(D, N)), Y, slice_zero)  # each (D,)
    T, K = (1, Y.shape[1]) if layout is YLayout.MULTI_OUTPUT else Y.shape[1:]
    # Batched path: chunk the T*K output slices; each chunk gathers all D
    # curves of its slices, so no full-size copy of Y exists.
    total = T * K
    cs = _slice_width(D, N, total, Y.dtype, slice_chunk_size)
    batched = _get_efast_kernel(N, M, omega_0, analysis_max)
    gather = _get_slice_chunk(D, N, cs)
    s1_parts: list[Array] = []
    st_parts: list[Array] = []
    flag_parts: list[Array] = []
    for start in range(0, total, cs):
        # The last chunk is padded to cs slices by the gather (it repeats the
        # final slice), so the kernel traces once. Every curve is its own
        # vmap lane, so the padding cannot reach a real one, and it is dropped.
        actual = min(cs, total - start)
        s1_chunk, st_chunk, flag_chunk = batched(gather(Y, start))
        s1_parts.append(s1_chunk.reshape(D, cs)[:, :actual])
        st_parts.append(st_chunk.reshape(D, cs)[:, :actual])
        flag_parts.append(flag_chunk.reshape(D, cs)[:, :actual])
    S1_flat, ST_flat, no_variance = _mask_zero_slices(
        *(jnp.concatenate(parts, axis=1) for parts in (s1_parts, st_parts, flag_parts)),
        Y,
        slice_zero,
    )  # each (D, T*K)
    # Reshape to (D, T, K), then transpose to the (T, K, D) convention.
    S1 = S1_flat.reshape(D, T, K).transpose(1, 2, 0)
    ST = ST_flat.reshape(D, T, K).transpose(1, 2, 0)
    # Drop the singleton dims the promotion to (T, K) would have inserted.
    return layout.squeeze(S1), layout.squeeze(ST), no_variance


class EFASTIndices(NamedTuple):
    """The arrays :func:`indices` returns, named like the :class:`EFASTResult` fields.

    Attributes:
        S1: First-order indices.
        ST: Total-order indices.
    """

    S1: Array
    ST: Array


def indices(
    samples: EFASTSamples,
    Y: Array,
    *,
    slice_chunk_size: int | None = None,
) -> EFASTIndices:
    """Compute eFAST indices as plain arrays, with no diagnostics.

    This is the transformable core of :func:`analyze`. It runs the same
    Fourier decomposition on the same data and returns the same numbers, but
    it does nothing else: no non-finite check, no zero-variance warning, no
    out-of-range warning, no :class:`jaxgsa.efast.EFASTResult`, and no read of
    any array value on the host. So it composes with ``jax.jit``, ``jax.vmap``,
    ``jax.grad`` and ``jax.jacrev``, which :func:`analyze` cannot, because a
    policy decision needs a concrete value and a tracer has none.

    Use :func:`analyze` for ordinary analysis. Nothing here checks the outputs,
    so a single NaN silently turns every index on that curve into NaN. A
    constant curve (``max == min``) yields NaN rather than a warning, and so
    does an output slice whose variance underflows to 0.

    Like :func:`analyze`, this reports no confidence interval, and for a
    reason that no keyword can fix: see the module docstring and
    :func:`analyze`.

    Tier T4 (behavioural contract): the returned arrays must equal the ``S1``
    and ``ST`` fields of ``analyze``'s result on clean outputs, and the
    function must survive ``jit``, ``vmap`` and ``jit(jacrev(...))``. Checked
    in ``tests/test_efast.py``.

    Args:
        samples: The design from :func:`jaxgsa.efast.sample`, used
            only for its curve layout: ``n_per_curve``, ``M`` and the
            parameter count.
        Y: Model outputs evaluated at each row of
            ``samples.samples``, in the same row order. Shapes are
            those :func:`analyze` accepts: ``(n_runs,)``, ``(n_runs, K)`` or
            ``(n_runs, T, K)``.
        slice_chunk_size: Number of output slices (of the ``T*K``) per
            vmapped batch; each batch runs all ``D`` search curves of its
            slices. ``None`` (default) derives one from the active memory
            budget. Lower it if
            you hit device out-of-memory errors. It changes no index.

    Returns:
        An :class:`EFASTIndices` ``(S1, ST)``, each shaped ``(D,)``, ``(K, D)`` or ``(T, K, D)`` to
        mirror the layout of ``Y``. The shapes are those ``analyze`` reports.

    Raises:
        ValueError: If ``Y`` has an invalid rank, if its leading dimension
            does not equal ``samples.n_runs``, or if
            ``slice_chunk_size`` is given and is below 1.
    """
    require_design(samples, EFASTSamples, "jaxgsa.efast.indices", "jaxgsa.efast.sample")
    problem = samples.problem
    D = problem.n_params
    N = samples.n_per_curve
    M = samples.M

    Y_arr = jnp.asarray(Y)
    rank_ok = Y_arr.ndim in (1, 2, 3)
    check_scalars(
        (
            positive_int("slice_chunk_size", slice_chunk_size),
            require(rank_ok, f"Y must have 1, 2 or 3 dimensions, got {Y_arr.ndim}"),
            require(
                not rank_ok or Y_arr.shape[0] == samples.n_runs,
                _row_count_message(Y_arr.shape[0] if Y_arr.ndim else 0, N, D, samples.n_runs),
            ),
        )
    )

    # Rebuild the frequency plan sample() used, from the design metadata that
    # travels inside EFASTSamples.
    plan = _frequency_plan(D, N, M)
    S1, ST, _ = _indices_from_outputs(
        Y_arr, D, N, M, plan.omega_0, plan.analysis_max, slice_chunk_size
    )
    return EFASTIndices(S1, ST)


def analyze(
    samples: EFASTSamples,
    Y: Array | IrregularY,
    *,
    slice_chunk_size: int | None = None,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    engine: Literal["jax", "blood", "rust"] = "jax",
) -> EFASTResult | IrregularResult:
    """Compute eFAST first- and total-order sensitivity indices.

    eFAST attributes output variance to each parameter from the Fourier
    spectrum of the model output along that parameter's search curve. It is a
    structured, deterministic alternative to Monte Carlo Sobol estimation. It
    yields S1 and ST, but no second-order indices, from ``n_per_curve * D``
    model runs.

    ``Y`` must be the model evaluated row by row on
    ``samples.samples``, with the rows in the same order. The design
    metadata ``n_per_curve``, ``M``, and ``problem`` is read from
    ``samples``, so it can never be mismatched with the sampling step.

    **There is no confidence interval, and there is no ``n_bootstrap``
    keyword.** This is a property of the eFAST design, not an omission. The
    resampling unit is the search curve, and a curve is an ordered sweep read
    by a discrete Fourier transform: removing a point does not shrink the
    sample, it changes what the estimator computes. The design holds exactly
    one curve per parameter, so there is nothing to resample. To put an
    interval on an eFAST index, draw several designs with different random
    phase shifts and compare the indices across those designs. That is a
    change to :func:`jaxgsa.efast.sample`, not a keyword here.

    Use :func:`indices` when you need the same numbers inside ``jit``,
    ``vmap`` or ``jacrev``.

    Args:
        samples: Design returned by ``jaxgsa.efast.sample()``,
            carrying the sample matrix plus ``n_per_curve``, ``M``, and the
            problem.
        Y: Model outputs evaluated at each row of
            ``samples.samples``, in the same row order. Accepted
            shapes, where ``n_runs`` is
            ``samples.n_runs = n_per_curve * D``:
            - ``(n_runs,)`` for scalar output
            - ``(n_runs, K)`` for K output variables
            - ``(n_runs, T, K)`` for K outputs over T time steps
        slice_chunk_size: Maximum number of output slices (of the ``T*K``)
            to process in one vmapped batch, each with all ``D`` search
            curves, like the other methods. It caps peak device memory for a large ``T * K``. A
            smaller value trades speed for memory. ``None`` (default) derives
            one from the active memory budget
            (:func:`jaxgsa.config.set_memory_budget`). An explicit value must
            be at least 1.
        on_invalid: What to do about non-finite model outputs. Only
            ``"raise"`` (the default) and ``"propagate"`` are available.
            ``"drop"`` raises, because a search curve is an ordered sweep read
            by a discrete Fourier transform: removing a point changes what the
            estimator computes instead of shrinking the sample. See
            :mod:`jaxgsa._core.invalid`.
        verbose: If ``True`` (default), print a short summary to stdout: the
            problem and the data, the wall-clock timing, and the top
            parameters by ``ST``. Pass ``False`` for a silent run.
        engine: Experimental; this keyword can still change. ``"jax"``
            (default) runs the JAX kernels. ``"blood"`` and ``"rust"`` run
            compiled CPU kernels. The indices agree to rounding. The compiled
            engines have no slice chunks, so they refuse ``slice_chunk_size``.
            They work in float64 for float32 outputs too. :func:`indices`
            always uses JAX.

    Returns:
        An ``EFASTResult`` with ``S1`` and ``ST``, shape ``(D,)`` /
        ``(K, D)`` / ``(T, K, D)``, mirroring the layout of ``Y``, plus the
        ``invalid`` report.

    Raises:
        ImportError: If ``engine`` is ``"blood"`` or ``"rust"`` and this
            installation does not have that engine, or it does not load.
        ValueError: If ``Y``'s leading dimension does not equal
            ``samples.n_runs``, or ``Y`` has an invalid rank; if
            ``on_invalid`` is not one of the three policies or is ``"drop"``;
            if ``slice_chunk_size`` is given and is not a positive integer; if
            ``engine`` is not a known name, or is a compiled engine with a
            ``slice_chunk_size``; or if the sample holds a non-finite value under
            ``on_invalid="raise"``.
    """
    require_design(samples, EFASTSamples, "jaxgsa.efast.analyze", "jaxgsa.efast.sample")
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

    from jaxgsa.efast import _SPEC

    problem = samples.problem
    M = samples.M
    D = problem.n_params
    N = samples.n_per_curve

    Y_arr = host_array(Y) if engine in COMPILED_ENGINES else jnp.asarray(Y)
    # A row-count complaint reads better in the design's own terms than in the
    # generic one, so it is phrased here and handed to prepare as a check.
    rows_match = Y_arr.ndim not in (1, 2, 3) or Y_arr.shape[0] == samples.n_runs

    ctx = prepare(
        _SPEC,
        problem,
        Y_arr,
        on_invalid=on_invalid,
        checks=(
            positive_int("slice_chunk_size", slice_chunk_size),
            require(
                rows_match,
                _row_count_message(Y_arr.shape[0] if Y_arr.ndim else 0, N, D, samples.n_runs),
            ),
            one_of("engine", engine, ENGINE_NAMES),
            require(
                engine == "jax" or slice_chunk_size is None,
                f"engine={engine!r} does not support slice_chunk_size; it has no slice batches",
            ),
        ),
        n_expected=samples.n_runs,
        # The design lays the D search curves out contiguously, N rows each.
        # A curve cannot be dropped, so `keep` is always all-True; the report
        # still names the curve to investigate.
        n_units=D,
        unit_of_row=np.repeat(np.arange(D), N),
        # One search curve is one unit of N contiguous rows.
        unit_stride=N,
        engine=engine,
    )
    invalid = ctx.invalid
    # The caller's own array, not ctx.Y3: for a rank-1 or rank-2 Y the
    # promoted copy is a full copy of it, and nothing below needs it.
    Y = ctx.Y
    _, T, K = ctx.Y3.shape

    # Rebuild the frequency plan sample() used, from the design metadata that
    # travels inside EFASTSamples. Both sides read the same numbers, so the
    # harmonics line up by construction rather than by agreement.
    plan = _frequency_plan(D, N, M)
    omega_0 = plan.omega_0

    t0 = _verbose.tic()
    if ctx.blood is not None:
        S1, ST, no_variance = _blood.indices_from_outputs(
            ctx, omega=omega_0, harmonics=M, low=plan.analysis_max
        )
    else:
        slice_zero = ctx.zero_mask
        del ctx
        S1, ST, no_variance = _indices_from_outputs(
            Y, D, N, M, omega_0, plan.analysis_max, slice_chunk_size, slice_zero
        )

    # Per-curve zero-variance check. The global zero-variance warning that
    # prepare() ran (see _core/entry.py) cannot see a curve along which the
    # output is flat while the slice as a whole varies; its indices would be a
    # silent NaN. A slice that prepare() flagged as a whole is not counted here.
    # Under on_invalid="skip" prepare() runs no zero-variance check, and this
    # one follows the same rule. The NaN values do not depend on the policy.
    if on_invalid != "skip":
        _warn_zero_variance_curves(no_variance, stacklevel=_user_stacklevel())

    result = EFASTResult(
        S1=to_device(S1),
        ST=to_device(ST),
        problem=problem,
        invalid=invalid,
        omega_0=omega_0,
        M=M,
        engine=engine,
    )

    if verbose:
        elapsed = _verbose.stop(t0, result.S1, result.ST)
        if engine != "jax":
            engine_note = f"engine: {engine}"
        else:
            # Same resolver the kernel loop ran, on the same shapes: cheap
            # arithmetic, reported rather than re-derived by hand.
            cs = _slice_width(D, N, T * K, Y.dtype, slice_chunk_size)
            budgeted = "resolved from the memory budget"
            origin = "user-set" if slice_chunk_size is not None else budgeted
            engine_note = f"slice_chunk_size: {cs} ({origin})"
        _verbose.analysis_summary(
            method="jaxgsa.efast.analyze",
            problem=problem,
            n_runs=int(Y.shape[0]),
            T=T,
            K=K,
            invalid=invalid,
            timings=[("estimator (includes compile on the first call)", elapsed)],
            notes=[engine_note, f"omega_0: {omega_0}, M: {M}"],
            index_name="ST",
            values=result.ST,
        )
    return result
