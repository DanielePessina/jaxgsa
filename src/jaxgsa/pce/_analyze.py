"""PCE analysis and emulation entry points."""

from __future__ import annotations

import math
import warnings
from functools import lru_cache, partial
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.linalg import solve_triangular

from jaxgsa._core import cpu
from jaxgsa._core import moments as _moments
from jaxgsa._core import verbose as _verbose
from jaxgsa._core.batching import get_memory_budget, pad_rows, resolve_batch_size
from jaxgsa._core.bootstrap import bootstrap_draws
from jaxgsa._core.engines import ENGINE_NAMES
from jaxgsa._core.entry import (
    _METHOD_ALIAS,
    at_least,
    bootstrap_checks,
    check_scalars,
    gates,
    one_of,
    positive_int,
    prepare,
    require,
)
from jaxgsa._core.fit_quality import (
    PACKAGE_DIR,
    all_finite,
    check_degenerate_inputs,
    check_fit_finite,
    check_gram_rank,
    warn_cv_overfit,
    warn_gram_rank_replicates,
    warn_ridge_dominance,
    warn_variance_fit,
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
from jaxgsa._core.precision import default_float_dtype
from jaxgsa._core.result import CIInfo
from jaxgsa._core.surrogate import _PredictPlan
from jaxgsa._core.transforms import GROUPED_MIN_D, _in_column_order, family_cdf_block
from jaxgsa._core.validation import (
    _prepare_Y,
    _validate_output,
    to_device,
)
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.pce._engine import (
    TruncatedFamily,
    build_design_matrix,
    build_multi_index,
    fold_ridge,
    loo_fit,
    loo_residuals,
    qr_with_rhs,
    r_pivot_share,
    resolve_ridge,
    ridge_qr,
    ridge_sensitivity,
    sobol_from_coefficients,
    truncated_gaussian_family,
    whitened_refit,
)
from jaxgsa.pce._result import PCEResult
from jaxgsa.problem import (
    _CONTINUOUS_FAMILY_SPECS,
    CategoricalSpec,
    ContinuousFamilySpec,
    GaussianSpec,
    Problem,
    UniformSpec,
)

# Keyword-only parameters the irregular engine forwards unchanged to the
# per-channel recursive analyze() calls. verbose is excluded:
# the engine owns it.
_IRREGULAR_KWARGS = (
    "engine",
    "order",
    "ridge",
    "fit_ratio",
    "batch_size",
    "n_bootstrap",
    "conf_level",
    "ci_method",
    "key",
    "on_invalid",
    "keep_replicates",
)

# Fewest rows the fit can still run on after ``on_invalid="drop"`` removed
# some. Two is the floor of the arithmetic itself: a sample variance, which
# every index divides by, is undefined below it. `_auto_order` never drops
# below the order-1 expansion (D + 1 terms), so a row count between this
# floor and that expansion's term budget still fails, with a clear message
# (M2), rather than fitting an underdetermined system silently.
_MIN_ROWS = 2


_RIDGE_ADVICE = (
    "Check that the inputs fill their declared bounds, pass a smaller ridge "
    "(or ridge=None), or lower order."
)


def _map_to_reference(
    X: Array, problem: Problem, order: int
) -> tuple[Array, tuple[str | TruncatedFamily, ...]]:
    """Map physical inputs to the orthogonal polynomial reference domain.

    This is the Wiener-Askey rule. Uniform inputs use Legendre, mapped to
    [-1, 1]. Untruncated Gaussian inputs use Hermite, standardized to
    N(0, 1). Lognormal, Weibull, triangular and beta inputs have no matched
    basis here: they are mapped to U(0, 1) through their own CDF and then use
    Legendre like a uniform input. The indices stay unbiased, but convergence
    in the degree is algebraic rather than spectral.

    A truncated Gaussian has no classical family, so it gets the orthonormal
    polynomials of its own measure. The input is standardised by the mean and
    standard deviation of the truncated distribution, and the recurrence comes
    from :func:`jaxgsa.pce._engine.truncated_gaussian_family`. That function
    runs the Stieltjes procedure on a Gauss-Legendre discretisation of the
    truncated density (``400 + 25 * order`` nodes, tails cut where the density
    is negligible), so the basis is orthonormal up to that quadrature error,
    for every truncation width and every order; it is not orthonormal exactly,
    as the Legendre and Hermite bases are. The two
    older routes were not. Raw Hermite polynomials lose orthogonality against a
    truncated normal as the degree grows, and the Legendre route through the
    truncated CDF has to approximate the steep inverse normal CDF.

    Args:
        X: Inputs in physical units, shape ``(N, D)``.
        problem: Problem whose ``input_specs`` decide the per-dimension map.
        order: Effective maximum polynomial degree of the expansion.

    Returns:
        Tuple of the reference-domain inputs, shape ``(N, D)``, and a
        length-``D`` tuple of tags telling ``build_design_matrix`` which 1-D
        polynomial family each dimension needs: ``"uniform"``,
        ``"gaussian"``, or a :class:`~jaxgsa.pce._engine.TruncatedFamily`.
    """
    if problem.n_params < GROUPED_MIN_D:
        return _map_by_column(X, problem, order)
    return _map_by_group(X, problem, order)


def _gaussian_standardisation(
    spec: GaussianSpec, order: int
) -> tuple[float, float, str | TruncatedFamily]:
    """Find the centre, scale and polynomial family of a Gaussian input.

    The values are host floats computed in double precision, so a column is
    mapped by ``(x - centre) / scale`` in whatever dtype ``x`` has.

    Args:
        spec: A Gaussian input spec, truncated or not.
        order: Effective maximum polynomial degree of the expansion.

    Returns:
        ``(centre, scale, family)``. An untruncated input gives its mean, its
        standard deviation and ``"gaussian"``.
    """
    mean = spec.mean
    # math, not jnp: the standard deviation is a property of the declared
    # marginal, so it must stay a host float. Under `jit` a `jnp` call on
    # it returns a tracer, and `float()` on a tracer raises -- which is
    # what made the reference map untraceable for a Gaussian input.
    std = math.sqrt(float(spec.variance))
    if spec.low is None and spec.high is None:
        return mean, std, "gaussian"
    a = -math.inf if spec.low is None else (spec.low - mean) / std
    b = math.inf if spec.high is None else (spec.high - mean) / std
    mean_t, std_t, family = truncated_gaussian_family(a, b, order)
    return mean + std * mean_t, std * std_t, family


def _map_by_column(
    X: Array, problem: Problem, order: int
) -> tuple[Array, tuple[str | TruncatedFamily, ...]]:
    """Map physical inputs to the reference domain, one column at a time.

    See :func:`_map_to_reference` for the rule and why this loop is kept for
    small ``D``.

    Args:
        X: Inputs in physical units, shape ``(N, D)``.
        problem: Problem whose ``input_specs`` decide the per-dimension map.
        order: Effective maximum polynomial degree of the expansion.

    Returns:
        The reference-domain inputs and the per-dimension family tags.
    """
    D = problem.n_params
    cols = []
    input_types: list[str | TruncatedFamily] = []
    for d in range(D):
        spec = problem.input_specs[d]
        if isinstance(spec, CategoricalSpec):
            # Layered guard: pce.analyze rejects categorical problems up front.
            raise ValueError(
                f"Parameter {problem.names[d]!r} is categorical; no orthogonal "
                "polynomial family exists for an unordered marginal"
            )
        if isinstance(spec, UniformSpec):
            cols.append(2.0 * (X[:, d] - spec.low) / (spec.high - spec.low) - 1.0)
            input_types.append("uniform")
            continue
        if isinstance(spec, _CONTINUOUS_FAMILY_SPECS):
            # No matched basis: map through the CDF to U(0, 1) and use Legendre.
            cols.append(2.0 * family_cdf_block(X[:, d : d + 1], [spec])[:, 0] - 1.0)
            input_types.append("uniform")
            continue

        centre, scale, family = _gaussian_standardisation(spec, order)
        cols.append((X[:, d] - centre) / scale)
        input_types.append(family)

    return jnp.column_stack(cols), tuple(input_types)


def _map_by_group(
    X: Array, problem: Problem, order: int
) -> tuple[Array, tuple[str | TruncatedFamily, ...]]:
    """Map physical inputs to the reference domain, one op per map family.

    Args:
        X: Inputs in physical units, shape ``(N, D)``.
        problem: Problem whose ``input_specs`` decide the per-dimension map.
        order: Effective maximum polynomial degree of the expansion.

    Returns:
        The reference-domain inputs and the per-dimension family tags.
    """
    D = problem.n_params
    X = jnp.asarray(X)
    dtype = X.dtype if jnp.issubdtype(X.dtype, jnp.floating) else jnp.result_type(X.dtype, float)
    X = X.astype(dtype)

    # Columns are grouped by map and each group goes through one broadcast op,
    # so the number of eager dispatches does not grow with D. Per-column
    # constants are computed on the host in double precision and cast to the
    # column dtype, which is what a Python-float operand becomes inside a
    # single-column op, so, run eagerly, the result is bit-identical to a column loop.
    input_types: list[str | TruncatedFamily] = ["gaussian"] * D
    uniform: list[int] = []
    standard: list[int] = []  # Gaussian, truncated or not: (x - centre) / scale
    consts: dict[int, tuple[float, float]] = {}
    # lognormal, Weibull, triangular, beta: CDF to U(0, 1), then Legendre
    families: dict[str, list[tuple[int, ContinuousFamilySpec]]] = {}
    for d in range(D):
        spec = problem.input_specs[d]
        if isinstance(spec, CategoricalSpec):
            # Layered guard: pce.analyze rejects categorical problems up front.
            raise ValueError(
                f"Parameter {problem.names[d]!r} is categorical; no orthogonal "
                "polynomial family exists for an unordered marginal"
            )
        if isinstance(spec, UniformSpec):
            uniform.append(d)
            input_types[d] = "uniform"
            consts[d] = (spec.low, spec.high - spec.low)
            continue
        if isinstance(spec, _CONTINUOUS_FAMILY_SPECS):
            families.setdefault(spec.dist, []).append((d, spec))
            input_types[d] = "uniform"
            continue

        centre, scale, family = _gaussian_standardisation(spec, order)
        standard.append(d)
        input_types[d] = family
        consts[d] = (centre, scale)

    def column_consts(group: list[int]) -> list[Array]:
        values = np.asarray([consts[d] for d in group], dtype=np.float64)
        return [jnp.asarray(values[:, j], dtype=dtype) for j in range(2)]

    parts: list[tuple[list[int], Array]] = []
    if uniform:
        low, width = column_consts(uniform)
        parts.append((uniform, 2.0 * (X[:, uniform] - low) / width - 1.0))
    if standard:
        centre, scale = column_consts(standard)
        parts.append((standard, (X[:, standard] - centre) / scale))
    for members in families.values():
        group = [d for d, _ in members]
        u = family_cdf_block(X[:, group], [spec for _, spec in members])
        parts.append((group, 2.0 * u - 1.0))

    return _in_column_order(parts, D), tuple(input_types)


def _auto_order(D: int, N: int, max_order: int, fit_ratio: float) -> int:
    """Reduce polynomial order so the term count fits within the sample budget."""
    from math import comb

    # Reduce order until C(D+p, p) <= fit_ratio * N to prevent overfitting
    # when the design matrix would have more columns than rows.
    cap = max(1, int(fit_ratio * N))
    order = max_order
    while order >= 1 and comb(D + order, order) > cap:
        order -= 1
    return max(order, 1)


def effective_order(
    problem: Problem, n_samples: int, *, order: int = 3, fit_ratio: float = 0.5
) -> int:
    """Report the polynomial degree a fit would actually use.

    A PCE with ``C(D + order, order)`` terms cannot be fitted on fewer rows
    than terms, so :func:`analyze` and :func:`indices` reduce ``order`` until
    the term count fits within ``fit_ratio * n_samples``. That reduction is
    real information: an expansion fitted at degree 2 does not represent the
    cubic effects a caller who asked for degree 3 expects to see.

    :func:`analyze` reports it twice, as a warning and as ``result.order``.
    :func:`indices` reports it neither way — it is traceable, so it has no
    result object to carry it and no place to put a side effect. This
    function is where an ``indices`` caller reads it instead. It needs only
    the sample size, so it answers before the model has been run.

    Args:
        problem: Parameter names and distributions. Only ``n_params`` is
            read.
        n_samples: Number of rows the fit will run on, after any invalid
            rows have been dropped.
        order: Maximum total polynomial degree requested.
        fit_ratio: Maximum ratio of terms to samples, as in :func:`analyze`.

    Returns:
        The degree a fit with these settings would use. Equal to ``order``
        when the sample budget allows it, and lower otherwise, never below 1.
    """
    return _auto_order(problem.n_params, n_samples, order, fit_ratio)


class PCEIndices(NamedTuple):
    """PCE Sobol indices as plain arrays, as :func:`indices` returns them.

    Tuple unpacking works: ``S1, ST, S2 = indices(...)``.

    Attributes:
        S1: First-order Sobol indices, shape ``(D,)`` / ``(K, D)`` /
            ``(T, K, D)``.
        ST: Total-order Sobol indices, same shape as ``S1``.
        S2: Second-order interaction indices, shape ``(D, D)`` /
            ``(K, D, D)`` / ``(T, K, D, D)``, NaN on the diagonal.
    """

    S1: Array
    ST: Array
    S2: Array


class _PCEFit(NamedTuple):
    """The shared PCE fit: coefficients and everything needed to reuse them.

    PCE analysis derives Sobol indices and the leave-one-out (LOO) diagnostic
    from this state. :meth:`PCEResult.shapley` reuses its coefficients and
    multi-index. The design matrix and the QR factor are deliberately
    NOT carried: the streamed path never materializes them at full ``N``, so
    both fit paths reduce to the same coefficient, LOO and fitted-variance
    summary. The small ``(n_terms, n_terms)`` QR factor is kept for the rank
    and ridge checks.
    """

    coefficients: Array  # (T, K, n_terms), terms-last
    multi_index: np.ndarray  # (n_terms, D)
    order: int  # effective order after _auto_order
    loo_flat: Array | None  # (T*K,) per-slice LOO RMSE, or None (diagnostics=False)
    rmse_flat: Array | None  # (T*K,) per-slice in-sample RMSE, or None (diagnostics=False)
    streamed: bool  # True when the row-streamed fit path ran
    # Smallest unexplained column share of the ridge-augmented design, read off
    # the QR factor (see r_pivot_share).
    pivot_share: Array | None = None
    # The QR factor of the ridge-augmented design and its Tikhonov parameter,
    # for the ridge check (see ridge_sensitivity). Both are small.
    R: Array | None = None
    lam: Array | None = None


@lru_cache(maxsize=32)
def _get_streamed_steps(
    input_types: tuple[str | TruncatedFamily, ...], order: int, loo_floor: bool
):
    """Build and cache the two jitted per-batch steps of the streamed fit.

    The streamed fit used to rebuild the design block and run its
    accumulation matmuls as eagerly dispatched ops, once per batch — the
    same per-batch dispatch overhead the HDMR fit unification measured at
    1.2-1.67x and fixed with jitted, padded per-batch steps (see
    ``jaxgsa/hdmr/_fit.py``). This is the same house pattern: each step is
    one jitted call, and the caller pads the ragged trailing batch so each
    step compiles once per shape.

    Masking. A padded row of ``X_ref`` is all zeros, and the constant basis
    term evaluates to 1 there, so the raw design block is NOT zero on padded
    rows. Both steps therefore multiply the design block by the 0/1 row mask
    ``w``. A zeroed design row adds nothing to the QR update, and in the LOO
    pass it makes the padded row's leverage 0 and its residual ``Y_pad - 0 =
    0`` (``Y`` is zero-padded), so the accumulated sum of squares gains
    exactly nothing.

    The multi-index is rebuilt from ``(D, order)`` inside the cache rather
    than passed in: :func:`build_multi_index` is deterministic in those two
    scalars, and an array argument would not be hashable as a cache key.

    Args:
        input_types: Per-dimension ``"uniform"`` / ``"gaussian"`` tags. Its
            length is ``D``.
        order: Effective (post-``_auto_order``) polynomial order.
        loo_floor: Take clipped leave-one-out rows from the fallback fit of
            :func:`jaxgsa.pce._engine.loo_fit` (float64 default ridge).

    Returns:
        ``(acc_qr, acc_loo)``. ``acc_qr(X_b, Y_b, w, mean, R, z)`` folds one
        batch into the running triangular factor ``R`` and the rotated
        right-hand side ``z = Q^T (Y - mean)``; ``acc_loo(X_b, Y_b, w, coeffs_flat, R,
        coeffs_loo, R_loo, R_double, sse)`` folds one batch into the running
        ``(LOO, in-sample)`` sums of squares
        (:func:`jaxgsa.pce._engine.loo_residuals`). ``coeffs_loo`` and
        ``R_loo``, ``R_double`` come from :func:`jaxgsa.pce._engine.loo_fit`,
        read only when ``loo_floor``.
    """
    multi_index = build_multi_index(len(input_types), order)

    @jax.jit
    def acc_qr(
        X_b: Array, Y_b: Array, w: Array, mean: Array, R: Array, z: Array
    ) -> tuple[Array, Array]:
        Phi_b = build_design_matrix(X_b, multi_index, input_types, order) * w[:, None]
        # Tall-skinny QR: factor the old R stacked on the new rows. The
        # product of the two orthogonal factors is the orthogonal factor of
        # all the rows so far, so Q^T Y carries over as z.
        Y_b = Y_b - w[:, None] * mean
        return qr_with_rhs(jnp.concatenate([R, Phi_b], axis=0), jnp.concatenate([z, Y_b], axis=0))

    @jax.jit
    def acc_loo(
        X_b: Array,
        Y_b: Array,
        w: Array,
        coeffs_flat: Array,
        R: Array,
        coeffs_loo: Array,
        R_loo: Array,
        R_double: Array,
        sse: tuple[Array, Array],
    ) -> tuple[Array, Array]:
        Phi_b = build_design_matrix(X_b, multi_index, input_types, order) * w[:, None]
        # Zero on padded rows: their leverage is 0 and their residual 0.
        loo, residuals = loo_residuals(
            Phi_b,
            Y_b,
            coeffs_flat,
            R,
            (lambda: (coeffs_loo, R_loo, R_double)) if loo_floor else None,
        )
        sse_loo, sse_fit = sse
        return sse_loo + jnp.sum(loo**2, axis=0), sse_fit + jnp.sum(residuals**2, axis=0)

    return acc_qr, acc_loo


def _fit_pce_streamed(
    X_ref: Array,
    Y_flat: Array,
    multi_index: np.ndarray,
    input_types: tuple[str | TruncatedFamily, ...],
    order: int,
    ridge: float | None,
    batch_size: int | None,
    diagnostics: bool,
) -> tuple[Array, Array | None, Array | None, Array, Array, Array]:
    """Fit the PCE by streaming row batches.

    The QR pass always runs. A second pass computes LOO and the in-sample
    RMSE (from the same residuals) only when ``diagnostics`` is true. Neither
    pass holds more than one ``(batch, n_terms)`` design block:

    1. Fold each batch into a running QR factorisation of the ridge-augmented
       design (tall-skinny QR). The carry is the ``(n_terms, n_terms)``
       factor ``R`` and ``z = Q^T Y``, which both start at zero. The mean of
       ``Y`` is left out and put back at the end, for the reason given in
       :func:`jaxgsa.pce._engine.ridge_qr`. The ridge
       rows are folded in after the last batch
       (:func:`jaxgsa.pce._engine.fold_ridge`), as in the single pass, and
       the coefficients solve ``R c = z`` once. This is the same Tikhonov
       problem as the single pass, and only the rounding differs.
    2. When diagnostics are enabled, with ``R`` known, rebuild each design
       block, get its hat-matrix diagonal from
       :func:`jaxgsa.pce._engine.hat_diagonal` and its per-row residuals, and
       accumulate the exact LOO sum of squares, from the residuals of
       :func:`jaxgsa.pce._engine.loo_residuals`. Both paths call the same leverage
       function, so they cannot disagree about the clip or the formula; only
       the ``mean`` over rows is re-derived here, from the accumulated sum.

    Each per-batch step is one jitted call from :func:`_get_streamed_steps`,
    and the ragged trailing batch is zero-padded back to the full width with
    a row mask, so each step compiles once instead of once per batch shape.

    Args:
        X_ref: Inputs already mapped to the reference domain, shape
            ``(N, D)``.
        Y_flat: Flattened output slices, shape ``(N, T*K)``.
        multi_index: Multi-index array, shape ``(n_terms, D)``.
        input_types: Per-dimension ``"uniform"`` / ``"gaussian"`` tags.
        order: Effective (post-``_auto_order``) polynomial order.
        ridge: Tikhonov parameter, or ``None`` for the dtype default (see
            :func:`jaxgsa.pce._engine.resolve_ridge`).
        batch_size: Rows per batch, or ``None`` to derive one from the
            active memory budget.
        diagnostics: Whether to run the streamed LOO pass.

    Returns:
        Tuple of ``coeffs_flat``, shape ``(n_terms, T*K)``, the per-slice LOO
        RMSE, shape ``(T*K,)``, the per-slice in-sample RMSE, same shape, the
        triangular factor ``R``, shape ``(n_terms, n_terms)``, and the
        Tikhonov parameter used, and the pivot share for the rank check
        (see :func:`jaxgsa.pce._engine.resolve_ridge`). The two RMSEs are
        ``None`` when diagnostics
        are disabled.
    """
    N = X_ref.shape[0]
    n_terms = multi_index.shape[0]
    M = Y_flat.shape[1]
    dtype = jnp.result_type(X_ref.dtype, Y_flat.dtype)

    b = _streamed_batch_width(N, n_terms, M, jnp.dtype(dtype).itemsize, batch_size, diagnostics)
    # The batch count comes from the row count's bucket, so every N in a
    # bucket reuses the compiled steps (see _bucket).
    n_bucket = _bucket(N)

    # Pad the sample axis so every batch traces at the same shape. The padded
    # rows are masked to zero inside the jitted steps, so they contribute
    # nothing to either pass.
    n_batches = math.ceil(n_bucket / b)
    n_pad = n_batches * b - N
    X_p = pad_rows(X_ref, n_pad)
    Y_p = pad_rows(Y_flat, n_pad)
    w = jnp.concatenate([jnp.ones((N,), dtype=dtype), jnp.zeros((n_pad,), dtype=dtype)])
    # Equal-width batches stacked on a leading axis, so ``lax.scan`` can fold
    # them. A scan traces under ``jit``, ``grad`` and ``lax.map``, which a
    # Python loop over the batches does not do without unrolling.
    X_batches = X_p.reshape(n_batches, b, *X_p.shape[1:])
    Y_batches = Y_p.reshape(n_batches, b, *Y_p.shape[1:])
    w_batches = w.reshape(n_batches, b)

    # Only the float64 default ridge is tiny enough to leave interpolated
    # rows at round-off; an explicit ridge keeps the exact shortcut.
    loo_floor = ridge is None and jnp.dtype(dtype) == jnp.float64
    acc_qr, acc_loo = _get_streamed_steps(input_types, order, loo_floor)

    # Pass 1: fold the batches into the QR factor, starting from zero; the
    # ridge rows come last. A scan carry keeps one type, so the carry starts
    # at the type the step returns.
    R0 = jnp.zeros((n_terms, n_terms), dtype=dtype)
    z0 = jnp.zeros((n_terms, M), dtype=dtype)
    mean = jnp.mean(Y_flat, axis=0)
    first = (X_batches[0], Y_batches[0], w_batches[0])
    R_type, z_type = jax.eval_shape(acc_qr, *first, mean, R0, z0)
    R = R0.astype(R_type.dtype)
    z = z0.astype(z_type.dtype)

    def qr_step(carry: tuple[Array, Array], batch: tuple[Array, Array, Array]):
        return acc_qr(*batch, mean, *carry), None

    (R, z), _ = jax.lax.scan(qr_step, (R, z), (X_batches, Y_batches, w_batches))
    lam, share = resolve_ridge(ridge, R)
    R, z = fold_ridge(R, z + R[:, :1] * mean, lam)
    if not (ridge is None and R.dtype == jnp.float64):
        share = r_pivot_share(R)
    coeffs_flat = solve_triangular(R, z, lower=False)  # (n_terms, M)

    if diagnostics:
        # Pass 2: exact LOO from the hat-matrix diagonal, streamed. The
        # leverage comes from the shared hat_diagonal helper, which only needs
        # the small (n_terms, n_terms) factor, so this path holds nothing that
        # scales with N and applies the same clip as the single-pass path.
        coeffs_loo, R_loo, R_double = (
            loo_fit(R, coeffs_flat, lam) if loo_floor else (coeffs_flat, R, R)
        )
        sse0 = (jnp.zeros((M,), dtype=dtype), jnp.zeros((M,), dtype=dtype))
        sse_type = jax.eval_shape(
            acc_loo,
            X_batches[0],
            Y_batches[0],
            w_batches[0],
            coeffs_flat,
            R,
            coeffs_loo,
            R_loo,
            R_double,
            sse0,
        )
        sse = (sse0[0].astype(sse_type[0].dtype), sse0[1].astype(sse_type[1].dtype))

        def loo_step(carry: tuple[Array, Array], batch: tuple[Array, Array, Array]):
            return acc_loo(*batch, coeffs_flat, R, coeffs_loo, R_loo, R_double, carry), None

        sse, _ = jax.lax.scan(loo_step, sse, (X_batches, Y_batches, w_batches))
        loo_flat = jnp.sqrt(sse[0] / N)  # == sqrt(mean(loo_residuals^2, axis=0))
        rmse_flat = jnp.sqrt(sse[1] / N)  # in-sample, from the same residuals
    else:
        loo_flat = None
        rmse_flat = None

    return coeffs_flat, loo_flat, rmse_flat, R, lam, share


def _streamed_batch_width(
    N: int, n_terms: int, M: int, itemsize: int, batch_size: int | None, diagnostics: bool
) -> int:
    """Rows per batch of the streamed fit.

    Per-row transient cost of one batch: the design block peaks at 3*n_terms
    floats (the running product). The QR step then holds the stacked block,
    its orthogonal factor and the factorisation workspace, about 4*n_terms
    floats per row, plus 2*M for the residual and right-hand-side arrays. The
    LOO step is dearer: the design block, the leverage solve against R and
    the residuals measured about 5.4*n_terms floats per row, so it is priced
    at 6*n_terms. Both passes share one batch width, so the dearer pass sets
    it when diagnostics run. The width comes from the row count's bucket, so
    every N in a bucket reuses the compiled steps (see :func:`_bucket`).

    Args:
        N: Number of rows.
        n_terms: Number of expansion terms.
        M: Number of flattened output slices.
        itemsize: Bytes per element of the fit dtype.
        batch_size: The caller's rows per batch, or ``None``.
        diagnostics: Whether the leave-one-out pass runs.

    Returns:
        The batch width, at least 1 and at most the bucket of ``N``.
    """
    floats_per_term = 6 if diagnostics else 4
    bytes_per_row = itemsize * (floats_per_term * n_terms + 2 * M)
    return resolve_batch_size(bytes_per_row, _bucket(N), batch_size)


def _resolve_fit_width(
    N: int,
    D: int,
    n_terms: int,
    M: int,
    itemsize: int,
    batch_size: int | None,
    diagnostics: bool = True,
) -> tuple[bool, int]:
    """Whether the fit streams, and the rows per batch it runs with.

    The single source of the decision for :func:`_fit_pce_core` and for the
    verbose summaries of :func:`analyze` and ``jaxgsa.shapley``. The fit
    streams iff the caller's explicit width splits the sample, or no width
    was given and the single-pass residents exceed the budget. An explicit
    ``batch_size`` always wins over the budget, so ``batch_size >= N`` runs
    the single pass even on an over-budget problem.

    The single pass runs on rows padded to their bucket, and ``_pad_x`` and
    ``_pad_y`` hold second copies of ``X`` and ``Y``, so all of them are
    priced at the padded row count.

    Args:
        N: Number of rows.
        D: Number of inputs.
        n_terms: Number of expansion terms.
        M: Number of flattened output slices.
        itemsize: Bytes per element of the fit dtype.
        batch_size: The caller's rows per batch, or ``None``.
        diagnostics: Whether the leave-one-out pass runs.

    Returns:
        ``(streamed, width)``. The width is ``N`` for the single pass (one
        row block) and the streamed batch width otherwise.
    """
    n_padded = _bucket(N)
    single_pass_bytes = _single_pass_fit_bytes(n_padded, n_terms, M, itemsize)
    if n_padded != N:
        single_pass_bytes += itemsize * n_padded * (D + M)
    if batch_size is not None:
        streamed = batch_size < N
    else:
        streamed = single_pass_bytes > get_memory_budget()
    if not streamed:
        return False, N
    return True, _streamed_batch_width(N, n_terms, M, itemsize, batch_size, diagnostics)


def _batch_note(
    problem: Problem,
    n_rows: int,
    n_slices: int,
    dtype: jnp.dtype,
    order: int,
    batch_size: int | None,
) -> str:
    """The verbose ``batch_size`` line, with the width the fit resolved.

    Args:
        problem: The problem the fit is for.
        n_rows: Rows the fit used.
        n_slices: Flattened output slices ``T*K``.
        dtype: The fit dtype.
        order: The effective order of the fit.
        batch_size: The caller's rows per batch, or ``None``.

    Returns:
        ``"batch_size: <width> (user-set)"`` or ``"... (resolved from the
        memory budget)"``.
    """
    D = problem.n_params
    n_terms = build_multi_index(D, order).shape[0]
    _, width = _resolve_fit_width(
        n_rows, D, n_terms, n_slices, jnp.dtype(dtype).itemsize, batch_size
    )
    origin = "user-set" if batch_size is not None else "resolved from the memory budget"
    return f"batch_size: {width} ({origin})"


def _single_pass_fit_bytes(N: int, n_terms: int, M: int, itemsize: int) -> int:
    """Estimate the resident bytes of the single-pass PCE fit path.

    Derived from the arrays the single-pass code actually materializes. At the
    peak, inside the QR solve, these are resident at once:

    - ``Phi``, the design matrix, kept for the leave-one-out step.
    - the ridge-augmented copy ``[Phi; sqrt(ridge)*I]``, shape
      ``(N + n_terms, n_terms)``.
    - its orthogonal factor ``Q``, the same shape.
    - the factorisation workspace, about one more array of that size.

    The coefficient solve reads ``Q^T Y`` (an ``(n_terms, M)`` product), so no
    ``(n_terms, N)`` array is held across the leave-one-out step. Inside that
    step, ``Phi`` and the triangular-solve result of
    :func:`jaxgsa.pce._engine.hat_diagonal` are the two ``(N, n_terms)``
    arrays, which is fewer than the fit step holds.

    Plus the (N, M) prediction and residual arrays that
    :func:`jaxgsa.pce._engine.loo_residuals` holds,
    for ``2 * N * M``.

    ``build_design_matrix`` also peaks at ~3 (N, n_terms) transients in an
    earlier phase, but that phase ends before ``Y`` is touched, so it does not
    add to this one.

    ``Y`` itself and the (n_terms, n_terms) factor are excluded: the caller
    holds Y either way, and the factor is negligible next to the N-sized
    arrays.

    Args:
        N: Number of sample rows.
        n_terms: Number of expansion terms.
        M: Number of flattened output slices (T*K).
        itemsize: Bytes per element of the working dtype.

    Returns:
        Estimated peak resident bytes of the single-pass fit + LOO.
    """
    return itemsize * N * (4 * n_terms + 2 * M)


def _bucket(n: int) -> int:
    """Round a row count up to its bucket, eight buckets per octave.

    A jitted fit compiles once per input shape. Rounding ``N`` up to a bucket
    lets every ``N`` in the bucket reuse one compiled program, at the price of
    at most 12.5% extra rows, which a 0/1 row mask removes from every sum.

    Args:
        n: Number of real rows.

    Returns:
        The smallest ``2**k * (1 + j/8)`` that is at least ``n``, as an
        integer. Counts below 16 are their own bucket.
    """
    if n < 16:
        return n
    base = 1 << (n.bit_length() - 1)
    step = base // 8
    return base + -(-(n - base) // step) * step


def _pad_x(X: Array) -> Array:
    """Pad ``X`` with extra rows up to the bucket of its row count.

    The extra rows repeat the first row, so the basis evaluates to finite
    numbers there however the inputs are scaled. The fit multiplies the design
    rows by a 0/1 mask, so none of them changes a sum.

    Args:
        X: Inputs in physical units, shape ``(N, D)``.

    Returns:
        ``X`` with the extra rows appended.
    """
    n_pad = _bucket(X.shape[0]) - X.shape[0]
    if n_pad == 0:
        return X
    return jnp.concatenate([X, jnp.broadcast_to(X[:1], (n_pad, X.shape[1]))], axis=0)


def _pad_y(Y_3d: Array) -> tuple[Array, int]:
    """Pad ``Y`` with zero rows up to the bucket of its row count.

    Args:
        Y_3d: Outputs in canonical layout, shape ``(N, T, K)``.

    Returns:
        ``(Y_padded, N)``.
    """
    return pad_rows(Y_3d, _bucket(Y_3d.shape[0]) - Y_3d.shape[0]), Y_3d.shape[0]


def _row_mask(n_total: int, n_rows: Array | int, dtype: jnp.dtype) -> Array:
    """The 0/1 weight of each row of a padded array: 1 for a real row.

    Args:
        n_total: Rows in the padded array.
        n_rows: Number of real rows. May be a traced scalar.
        dtype: Dtype of the mask.

    Returns:
        Array of shape ``(n_total,)``.
    """
    return (jnp.arange(n_total) < n_rows).astype(dtype)


@partial(jax.jit, static_argnames=("problem", "order"))
def _single_pass_coefficients(
    problem: Problem,
    X: Array,
    Y_3d: Array,
    n_rows: Array | int,
    ridge: float | None,
    *,
    order: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Fit the expansion in one pass, as a single compiled computation.

    Run eagerly, every op in this body compiles on its own on the first call
    (dozens of tiny XLA programs). Jitted, they compile once together. The
    problem and the effective order are static, so the multi-index and the
    basis family per dimension are trace-time constants.

    The coefficients come from this one program whether or not the caller
    wants diagnostics, so :func:`analyze` and :func:`indices` fit bit for bit
    the same expansion. The diagnostics run in :func:`_single_pass_loo`.

    ``X`` and ``Y_3d`` may carry extra rows after the first ``n_rows`` (see
    :func:`_pad_x` and :func:`_pad_y`). The design rows of those are zeroed, so a zero
    row adds nothing to the QR factor or to ``Q^T Y``. ``n_rows`` is traced,
    so every row count in a bucket shares one compiled program.

    Args:
        problem: Parameter names and distributions (static).
        X: Inputs in physical units, shape ``(N_pad, D)``.
        Y_3d: Outputs in canonical layout, shape ``(N_pad, T, K)``.
        n_rows: Number of real rows, at most ``N_pad``.
        ridge: Tikhonov parameter, or ``None`` for the dtype default (see
            :func:`jaxgsa.pce._engine.resolve_ridge`).
        order: Effective (post-``_auto_order``) polynomial order.

    Returns:
        ``(coefficients, Phi, R, lam, share)``: coefficients in terms-last
        layout, shape ``(T, K, n_terms)``, the masked design matrix, the
        triangular QR factor of the ridge-augmented design, the Tikhonov
        parameter used and the pivot share for the rank check. A caller that
        skips the diagnostics drops the design matrix.
    """
    N = X.shape[0]
    _, T, K = Y_3d.shape
    mi = build_multi_index(problem.n_params, order)
    X_ref, input_types = _map_to_reference(X, problem, order)
    Y_flat = Y_3d.reshape(N, T * K)  # column t*K + k is slice (t, k)
    Phi = build_design_matrix(X_ref, mi, input_types, order)
    # The barrier makes XLA write Phi out once. Without it, XLA fuses the
    # design-matrix build into the QR operand and the fit takes twice as long
    # (measured at N = 16384, 165 terms, float64: 87 ms against 48 ms).
    Phi = jax.lax.optimization_barrier(Phi * _row_mask(N, n_rows, Phi.dtype)[:, None])
    # The basis is identical for every output slice (the effective order
    # depends only on N and D), so fitting all T*K slices is ONE QR with
    # multiple right-hand sides.
    coeffs_flat, R, lam, share = ridge_qr(Phi, Y_flat, ridge)  # (n_terms, T*K)
    # Terms-last layout, matching HDMR's Sa convention (slices lead).
    return coeffs_flat.T.reshape(T, K, mi.shape[0]), Phi, R, lam, share


@partial(jax.jit, static_argnames=("loo_floor",))
def _single_pass_loo(
    Phi: Array,
    R: Array,
    lam: Array,
    Y_3d: Array,
    coefficients: Array,
    n_rows: Array | int,
    *,
    loo_floor: bool,
) -> tuple[Array, Array]:
    """Per-slice LOO and in-sample RMSE of a single-pass fit.

    Args:
        Phi: Masked design matrix, shape ``(N_pad, n_terms)``.
        R: Triangular QR factor of the ridge-augmented design, shape
            ``(n_terms, n_terms)``.
        lam: Tikhonov parameter of the fit.
        Y_3d: Outputs in canonical layout, shape ``(N_pad, T, K)``, zero after
            the first ``n_rows`` rows.
        coefficients: Fitted coefficients, shape ``(T, K, n_terms)``.
        n_rows: Number of real rows.
        loo_floor: Take rows whose leverage hits the clip from the fallback
            fit of :func:`jaxgsa.pce._engine.loo_fit` (float64 default
            ridge only).

    Returns:
        ``(loo_flat, rmse_flat)``, each of shape ``(T*K,)``.
    """
    N = Phi.shape[0]
    Y_flat = Y_3d.reshape(N, -1)
    coeffs_flat = coefficients.reshape(-1, coefficients.shape[-1]).T  # (n_terms, T*K)
    # R^T R = Phi^T Phi + ridge*I, so R.T is the Cholesky factor hat_diagonal
    # wants. A zero row has leverage 0 and residual 0, so only the divisor
    # needs the real count.
    # A thunk: loo_residuals runs the fallback fit only when a row needs it.
    fallback = (lambda: loo_fit(R, coeffs_flat, lam)) if loo_floor else None
    loo, residuals = loo_residuals(Phi, Y_flat, coeffs_flat, R, fallback)
    loo_flat = jnp.sqrt(jnp.sum(loo**2, axis=0) / n_rows)
    rmse_flat = jnp.sqrt(jnp.sum(residuals**2, axis=0) / n_rows)
    return loo_flat, rmse_flat


def _masked_extremes(flat: Array, n_rows: Array | int) -> tuple[Array, Array]:
    """The smallest and largest value per column over the real rows only.

    Args:
        flat: Array of shape ``(N_pad, S)``.
        n_rows: Number of real rows.

    Returns:
        ``(lowest, highest)``, each of shape ``(S,)``.
    """
    real = _row_mask(flat.shape[0], n_rows, jnp.bool_)[:, None]
    return jnp.min(jnp.where(real, flat, jnp.inf), axis=0), jnp.max(
        jnp.where(real, flat, -jnp.inf), axis=0
    )


@partial(jax.jit, static_argnames=("D", "order", "budget"))
def _sobol_from_fit(
    coefficients: Array, Y_3d: Array, n_rows: Array | int, *, D: int, order: int, budget: int
) -> tuple[Array, Array, Array]:
    """Read the Sobol indices off a fitted expansion, as one compiled call.

    ``budget`` is the memory budget in bytes. It is static only so that a
    changed budget retraces :func:`sobol_from_coefficients`, which sizes its
    pair chunks from it at trace time.

    Args:
        coefficients: Fitted coefficients, shape ``(T, K, n_terms)``.
        Y_3d: Outputs in canonical layout, shape ``(N_pad, T, K)``, zero after
            the first ``n_rows`` rows.
        n_rows: Number of real rows.
        D: Number of parameters.
        order: Effective polynomial order that built the multi-index.
        budget: Active memory budget in bytes.

    Returns:
        ``(S1, ST, S2)`` in canonical ``(T, K, ...)`` layout.
    """
    _ = budget
    # is_constant reads the raw Y column, not the fit: a constant slice's
    # fitted non-constant coefficients are rarely bit-exact zero in float32
    # (M1), so the fit-only guard inside sobol_from_coefficients would miss
    # most of them. The extremes run over the real rows only.
    lowest, highest = _masked_extremes(Y_3d.reshape(Y_3d.shape[0], -1), n_rows)
    is_constant = (highest == lowest).reshape(Y_3d.shape[1:])
    return sobol_from_coefficients(coefficients, build_multi_index(D, order), is_constant)


@jax.jit
def _fit_summary(
    loo_flat: Array, rmse_flat: Array, Y_3d: Array, n_rows: Array | int
) -> tuple[Array, Array, Array, Array, Array]:
    """Shape the fit diagnostics and derive the explained variance.

    Args:
        loo_flat: Per-slice LOO RMSE, shape ``(T*K,)``.
        rmse_flat: Per-slice in-sample RMSE, shape ``(T*K,)``.
        Y_3d: Outputs in canonical layout, shape ``(N_pad, T, K)``, zero after
            the first ``n_rows`` rows.
        n_rows: Number of real rows.

    Returns:
        ``(loo, rmse, explained_variance, std, is_constant)``, each of shape
        ``(T, K)``. ``std`` is ``sqrt(Var(Y))`` per slice over the real rows,
        and NaN on a slice whose rows all have the same value
        (``is_constant``). The rounded ``Var(Y)`` of such a slice is not 0
        (about 1e-34 for ``Y = 0.3`` in float64), and the fit-quality checks
        that divide by ``std`` would read rounding error. NaN makes them skip
        the slice, as they skip a slice whose ``std`` is exactly 0.
    """
    T, K = Y_3d.shape[1:]
    flat = Y_3d.reshape(Y_3d.shape[0], -1)
    real = _row_mask(flat.shape[0], n_rows, flat.dtype)[:, None]
    centred = (flat - jnp.sum(flat * real, axis=0) / n_rows) * real
    total_var = (jnp.sum(centred**2, axis=0) / n_rows).reshape(T, K)  # (T, K)
    lowest, highest = _masked_extremes(flat, n_rows)
    is_constant = (highest == lowest).reshape(T, K)
    loo = loo_flat.reshape(T, K)
    rmse = rmse_flat.reshape(T, K)
    # 1 - in-sample MSE / sample variance of Y, on the same rows. The residual
    # comes straight from the fit, so a good fit cannot be pushed above 1 by
    # a mismatch between numerator and denominator.
    explained_variance = jnp.where(is_constant, jnp.nan, 1.0 - rmse**2 / total_var)
    std = jnp.where(is_constant, jnp.nan, jnp.sqrt(total_var))
    return loo, rmse, explained_variance, std, is_constant


def _fit_pce_core(
    problem: Problem,
    X: Array,
    Y_canonical: Array,
    *,
    # The defaults mirror `analyze`'s, so a caller that forwards only the
    # arguments it was given -- `jaxgsa.shapley.indices` does -- fits the same
    # expansion `analyze` would. `tests/test_shapley.py` compares the two.
    order: int = 3,
    ridge: float | None = None,
    fit_ratio: float = 0.5,
    batch_size: int | None = None,
    diagnostics: bool = True,
) -> _PCEFit:
    """Fit the shared PCE expansion for every output slice at once.

    Operates on an already-canonical Y (no validation, no zero-variance
    warning, no index extraction). The basis is identical across slices, so
    fitting all ``T*K`` right-hand sides is a single QR solve.

    The fit streams over row batches instead (see :func:`_fit_pce_streamed`)
    in two cases: when an explicit ``batch_size`` is smaller than ``N``, so
    it actually splits the sample, or when ``batch_size`` is ``None`` and
    the single-pass residents (design matrix, QR factorization, LOO
    residual arrays) would exceed the active memory budget. An explicit
    width always wins over the budget: ``batch_size >= N`` degenerates to
    the single-pass path, as one full row block, even when the single pass
    is over budget. The streamed fit solves the
    same ridge least squares and computes the same exact LOO. It differs only
    in float32 summation order.

    Nothing here warns. The order it actually fitted at comes back on
    ``_PCEFit.order``, and :func:`analyze` compares that against the request
    and warns. A warning inside the fit would put a host-side side effect on
    the path :func:`indices` traces, for information the caller can also get
    from :func:`effective_order` without running a fit at all.

    Args:
        diagnostics: Compute ``loo_flat`` and ``rmse_flat``. Off for
            :func:`indices` and every bootstrap replicate, neither of which
            reads them: on the single-pass path this skips an
            ``(n_terms, N)`` triangular solve and an ``(N, T*K)``
            residual array that the Sobol-index extraction never touches.
            ``rmse_flat`` is then ``None``. So is ``loo_flat`` on either fit
            path.
    """
    Y_3d, _ = _prepare_Y(Y_canonical)
    # One working dtype for the whole fit: float32 only when both X and Y
    # are float32. A float64 Y fitted in float32 would lose its digits.
    work = jnp.result_type(X.dtype, Y_3d.dtype)
    if not jnp.issubdtype(work, jnp.floating):
        work = default_float_dtype()
    X = X.astype(work)
    Y_3d = Y_3d.astype(work)
    N, D = X.shape
    _, T, K = Y_3d.shape

    # Cap polynomial order so n_terms <= fit_ratio * N (prevents overfitting).
    effective_order = _auto_order(D, N, order, fit_ratio)
    mi = build_multi_index(D, effective_order)
    n_terms = mi.shape[0]

    # Streamed iff the caller's explicit batch width actually splits the
    # sample, or no width was given and the single-pass residents exceed the
    # budget. An explicit ``batch_size`` always wins over the budget, so
    # ``batch_size >= N`` runs the single-pass path even on an over-budget
    # problem — the library-wide semantics: ``batch_size`` sizes row blocks,
    # clamped to N, and never selects a different algorithm.
    itemsize = jnp.dtype(work).itemsize
    streamed, _ = _resolve_fit_width(N, D, n_terms, T * K, itemsize, batch_size, diagnostics)
    if not streamed:
        # Single-pass path: one jitted call maps the inputs, builds the design
        # matrix, solves the ridge least squares by QR and (optionally) the exact LOO.
        # The rows are padded to their bucket first, so every N in a bucket
        # shares one compiled program (see _bucket).
        Y_p, n_rows = _pad_y(Y_3d)
        coeffs, Phi, R, lam, share = _single_pass_coefficients(
            problem, _pad_x(X), Y_p, n_rows, ridge, order=effective_order
        )
        loo_flat = None
        rmse_flat = None
        if diagnostics:
            loo_flat, rmse_flat = _single_pass_loo(
                Phi,
                R,
                lam,
                Y_p,
                coeffs,
                n_rows,
                loo_floor=ridge is None and Phi.dtype == jnp.float64,
            )
    else:
        # Streamed path: same least squares and exact LOO, accumulated
        # over row batches so peak memory stays within the budget.
        # Map inputs to reference domain; (N, D) is small next to (N, n_terms).
        X_ref, input_types = _map_to_reference(X, problem, effective_order)
        Y_flat = Y_3d.reshape(N, T * K)  # column t*K + k is slice (t, k)
        coeffs_flat, loo_flat, rmse_flat, R, lam, share = _fit_pce_streamed(
            X_ref, Y_flat, mi, input_types, effective_order, ridge, batch_size, diagnostics
        )
        # Terms-last layout, matching HDMR's Sa convention (slices lead).
        coeffs = coeffs_flat.T.reshape(T, K, n_terms)

    return _PCEFit(
        coefficients=coeffs,
        multi_index=mi,
        order=effective_order,
        loo_flat=loo_flat,
        rmse_flat=rmse_flat,
        streamed=streamed,
        pivot_share=share,
        R=R,
        lam=lam,
    )


@partial(jax.jit, static_argnames=("problem", "order"))
def _design_factors(problem: Problem, X: Array, *, order: int) -> tuple[Array, Array]:
    """Return the reduced QR ``(Q, R)`` of the design matrix of ``X``."""
    X_ref, input_types = _map_to_reference(X, problem, order)
    Phi = build_design_matrix(
        X_ref, build_multi_index(problem.n_params, order), input_types, order
    )
    Q, R = jnp.linalg.qr(jax.lax.optimization_barrier(Phi), mode="reduced")
    return Q, R


def _keeps_design_factors(
    N: int, D: int, M: int, itemsize: int, *, order: int, fit_ratio: float, batch_size: int | None
) -> bool:
    """Say whether the bootstrap refits of this fit read the factors of the full design."""
    n_terms = build_multi_index(D, _auto_order(D, N, order, fit_ratio)).shape[0]
    streamed, _ = _resolve_fit_width(N, D, n_terms, M, itemsize, batch_size, False)
    return not streamed and n_terms <= N


def _bootstrap_operands(
    problem: Problem,
    X: Array,
    Y_3d: Array,
    *,
    order: int = 3,
    fit_ratio: float = 0.5,
    batch_size: int | None = None,
) -> tuple[Array, ...]:
    """The arrays a bootstrap refit reads: ``(X, Y_3d)`` or ``(X, Y_3d, Q, R)``.

    ``Q`` and ``R`` factor the design of the full sample, so that
    :func:`_resampled_fit` can skip the QR of each resample. They are left
    out when the fit streams, because ``Q`` would not fit the budget, and
    when the design has more terms than rows. The defaults are those of
    :func:`_fit_pce_core`.
    """
    work = jnp.result_type(X.dtype, Y_3d.dtype)
    if not jnp.issubdtype(work, jnp.floating):
        work = default_float_dtype()
    X, Y_3d = X.astype(work), Y_3d.astype(work)
    N, D = X.shape
    M = Y_3d.shape[1] * Y_3d.shape[2]
    if not _keeps_design_factors(
        N, D, M, work.itemsize, order=order, fit_ratio=fit_ratio, batch_size=batch_size
    ):
        return X, Y_3d
    return X, Y_3d, *_design_factors(problem, X, order=_auto_order(D, N, order, fit_ratio))


def _needs_resample_scale(Y_3d: Array) -> bool:
    """Say whether resamples of ``Y_3d`` need their own output scale.

    A resample only holds rows of the sample, so its largest absolute value is
    at most the sample's. When :func:`overflow_scale` leaves the whole sample
    alone, it leaves every resample alone too. Concrete values are checked on
    the host; a traced value conservatively returns ``True``.
    """
    scale = _moments.overflow_scale(Y_3d)
    return not (isinstance(scale, np.ndarray) and bool((scale == 1).all()))


def _resampled_fit(
    rows: Array,
    X: Array,
    Y_3d: Array,
    Q: Array | None = None,
    R: Array | None = None,
    *,
    problem: Problem,
    order: int = 3,
    ridge: float | None = None,
    fit_ratio: float = 0.5,
    batch_size: int | None = None,
    scale_resamples: bool = True,
) -> tuple[Array, Array, Array, Array]:
    """Fit the expansion on the rows ``rows`` of the full sample.

    With the factors ``Q`` and ``R`` of :func:`_bootstrap_operands`, the fit
    is :func:`jaxgsa.pce._engine.whitened_refit`, and a resample it cannot
    serve is fitted by QR. Without them every resample is fitted by QR.

    Args:
        rows: Drawn row indices, shape ``(N,)``.
        X: Input samples of the full sample.
        Y_3d: Outputs of the full sample, in canonical layout.
        Q: Orthonormal factor of the full design, or ``None``.
        R: Triangular factor of the full design, or ``None``.
        problem: Parameter names and distributions.
        order: Requested maximum polynomial degree.
        ridge: Tikhonov parameter, or ``None`` for the dtype default.
        fit_ratio: Terms-to-samples cap.
        batch_size: Rows per fit batch, or ``None``.
        scale_resamples: Give each resample its own output scale. Off when
            the whole sample needs no scale, which no resample of it can.

    Returns:
        ``(coefficients, R, lam, pivot_share)`` of the fit, with coefficients
        of shape ``(T, K, n_terms)``.
    """
    # Fit the resample at its own scale when the sample's scale is not 1: a
    # large value in a row it did not draw must not underflow the outputs it
    # did draw. If the whole sample needs no scale, no subset of its rows can.
    if scale_resamples:
        Y_3d = Y_3d * _moments.overflow_scale(Y_3d[rows])

    def by_qr() -> tuple[Array, Array, Array, Array]:
        fit = _fit_pce_core(
            problem,
            X[rows],
            Y_3d[rows],
            order=order,
            ridge=ridge,
            fit_ratio=fit_ratio,
            batch_size=batch_size,
            diagnostics=False,
        )
        assert fit.R is not None and fit.lam is not None and fit.pivot_share is not None
        return fit.coefficients, fit.R, fit.lam, fit.pivot_share

    if Q is None or R is None:
        return by_qr()
    N, T, K = Y_3d.shape
    (flat, R1, lam, share), ok = whitened_refit(Q, R, Y_3d.reshape(N, T * K), rows, ridge)
    whitened = (flat.T.reshape(T, K, -1), R1, lam, share)
    return jax.lax.cond(ok, lambda: whitened, by_qr)


def _indices_3d(
    problem: Problem,
    X: Array,
    Y_3d: Array,
    *,
    order: int,
    ridge: float | None,
    fit_ratio: float,
    batch_size: int | None,
) -> tuple[Array, Array, Array]:
    """Fit the expansion and read the indices off it, in canonical layout.

    It takes ``Y`` already promoted to ``(N, T, K)`` and returns
    ``(T, K, ...)`` arrays. The caller reads neither ``loo_flat`` nor
    ``rmse_flat``, so the fit skips them (``diagnostics=False``). It drops the
    rank share, which :func:`indices` cannot act on: it traces, so it cannot
    raise.
    """
    # The squares of very large outputs overflow in the fit. Indices do not
    # depend on the scale of the output, so fit on a scaled copy.
    scale = _moments.overflow_scale(Y_3d)
    if not (isinstance(scale, np.ndarray) and bool((scale == 1).all())):
        Y_3d = Y_3d * scale
    fit = _fit_pce_core(
        problem,
        X,
        Y_3d,
        order=order,
        ridge=ridge,
        fit_ratio=fit_ratio,
        batch_size=batch_size,
        diagnostics=False,
    )
    Y_p, n_rows = _pad_y(Y_3d)
    return _sobol_from_fit(
        fit.coefficients,
        Y_p,
        n_rows,
        D=problem.n_params,
        order=fit.order,
        budget=get_memory_budget(),
    )


def _pce_replicate(
    rows: Array,
    X: Array,
    Y_3d: Array,
    Q: Array | None = None,
    R: Array | None = None,
    *,
    problem: Problem,
    order: int,
    ridge: float | None,
    fit_ratio: float,
    batch_size: int | None,
    scale_resamples: bool = True,
) -> tuple[Array, Array, Array, Array, Array]:
    """Refit the expansion on the rows ``rows`` and read its indices.

    Returns:
        ``(S1, ST, S2, pivot_share, ridge_ratio)``. The share is the rank
        diagnostic of :func:`jaxgsa.pce._engine.r_pivot_share`, and the ratio
        that of :func:`jaxgsa.pce._engine.ridge_sensitivity`. :func:`analyze`
        counts from them the resamples that fitted a near-singular design or
        one the ridge dominates.
    """
    coefficients, R1, lam, share = _resampled_fit(
        rows,
        X,
        Y_3d,
        Q,
        R,
        problem=problem,
        order=order,
        ridge=ridge,
        fit_ratio=fit_ratio,
        batch_size=batch_size,
        scale_resamples=scale_resamples,
    )
    multi_index = build_multi_index(
        problem.n_params, _auto_order(problem.n_params, X.shape[0], order, fit_ratio)
    )
    # A resample whose outputs in a slice are all equal (a 0.1 or 0.3 output
    # that drew only 0.1) has NaN indices there. Its coefficients are a fit
    # to rounding error, so the ridge test skips that slice too.
    drawn = Y_3d[rows]
    constant = jnp.max(drawn, axis=0) == jnp.min(drawn, axis=0)
    ratio = ridge_sensitivity(R1, coefficients, lam, multi_index, constant)
    S1, ST, S2 = sobol_from_coefficients(coefficients, multi_index, constant)
    return S1, ST, S2, share, ratio


def _bootstrap_indices(
    problem: Problem,
    X: Array,
    Y_3d: Array,
    key: Array,
    *,
    n_bootstrap: int,
    order: int,
    ridge: float | None,
    fit_ratio: float,
    batch_size: int | None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Refit the expansion on ``n_bootstrap`` row resamples.

    One replicate is a full refit: the rows are drawn with replacement and
    the least squares is solved again (:func:`_resampled_fit`). A PCE index is
    a function of the coefficients, not of any per-row statistic, so nothing
    cheaper can be resampled. The replicates run as a sequential ``lax.map``
    over independent fits, and the cost is ``n_bootstrap`` fits.

    The row draw is shared by every output slice, exactly as the point
    estimate shares one basis across slices.

    Args:
        problem: Parameter names and distributions.
        X: Input samples with invalid rows already removed, shape ``(N, D)``.
        Y_3d: Outputs in canonical ``(N, T, K)`` layout.
        key: A ``jax.random`` key, split once per replicate.
        n_bootstrap: Number of replicates.
        order: Requested maximum polynomial degree.
        ridge: Tikhonov parameter, or ``None`` for the dtype default.
        fit_ratio: Terms-to-samples cap.
        batch_size: Rows per fit batch, or ``None``.

    Returns:
        ``(S1, ST, S2, pivot_share, ridge_ratio)`` draws, each with a
        leading axis of length ``n_bootstrap``. The indices follow with the
        canonical ``(T, K, ...)`` shape, and the share and the ratio are a
        scalar per replicate.
    """

    operands = _bootstrap_operands(
        problem, X, Y_3d, order=order, fit_ratio=fit_ratio, batch_size=batch_size
    )
    static = (
        ("problem", problem),
        ("order", order),
        ("ridge", ridge),
        ("fit_ratio", fit_ratio),
        ("batch_size", batch_size),
        ("scale_resamples", _needs_resample_scale(Y_3d)),
    )
    return bootstrap_draws(key, n_bootstrap, _pce_replicate, operands, static=static)


def indices(
    problem: Problem,
    X: Array,
    Y: Array,
    *,
    order: int = 3,
    ridge: float | None = None,
    fit_ratio: float = 0.5,
    batch_size: int | None = None,
) -> PCEIndices:
    """Compute PCE Sobol indices as plain arrays, with no diagnostics.

    This is the transformable core of :func:`analyze`. It fits the same
    expansion on the same data and returns the same numbers, but it does
    nothing else: no non-finite check, no zero-variance warning, no
    reduced-order warning, no leave-one-out diagnostic, no
    :class:`jaxgsa.pce.PCEResult`, and no read of any array value on the
    host. So it composes with ``jax.jit``, ``jax.vmap``, ``jax.grad`` and
    ``jax.jacrev``, which :func:`analyze` cannot, because a policy decision
    needs a concrete value and a tracer has none.

    Use :func:`analyze` for ordinary analysis. Nothing here checks the
    inputs, so a single NaN reaches the QR factorisation and turns every
    index into NaN without a word. Nothing here reports the fit quality
    either: ``cv_rmse`` and ``explained_variance`` are what tell you whether
    a PCE index means anything, and only :func:`analyze` computes them.

    The polynomial degree may still be reduced to fit the sample budget, as
    in :func:`analyze`, and here that happens silently. Call
    :func:`effective_order` to find out what degree a fit will use.

    Tier T4 (behavioural contract): the returned arrays must equal the
    corresponding fields of ``analyze``'s result on clean outputs, and the
    function must survive ``jit``, ``vmap`` and ``jit(jacrev(...))``. Checked
    in ``tests/test_pce_gradients.py``.

    Args:
        problem: Parameter names and distributions.
        X: Input samples, shape ``(N, D)``.
        Y: Model outputs, shape ``(N,)``, ``(N, K)`` or ``(N, T, K)``, as
            :func:`analyze` accepts them.
        order: Maximum total polynomial degree, as in :func:`analyze`.
        ridge: Tikhonov regularization for the least-squares fit, as an
            absolute parameter. ``None`` (default) picks it from the working
            dtype: ``1e-8`` in float32, and in float64 machine epsilon times
            the mean diagonal of the Gram matrix, the size of its own
            round-off. That default only guards against a singular design
            and does not bias a direction the data resolves, also when the
            inputs do not fill their declared bounds. A float64 design that
            is singular to round-off (a two-level input, say) gets ``1e-12``
            times the mean diagonal instead: the minimum-norm fit. The ridge
            varies smoothly between the two. See
            :func:`jaxgsa.pce._engine.resolve_ridge`.
            The ridge also shrinks the constant term. With few rows and an
            output whose mean is large compared with its spread, this moves
            the indices. Subtract the mean from ``Y`` first to avoid it.
        fit_ratio: Maximum ratio of terms to samples before ``order`` is
            reduced. Must be at most 1, and must leave room for the order-1
            expansion: ``D + 1 <= int(fit_ratio * N)``.
        batch_size: Rows per batch during the fit, clamped to ``N``, or
            ``None`` to derive one from the memory budget, as in
            :func:`analyze`. Both paths trace; they differ only in float32
            summation order.

    Returns:
        A :class:`PCEIndices` ``(S1, ST, S2)``, at the shapes ``analyze``
        reports for this ``Y``.

    Raises:
        ValueError: If ``order``, ``ridge``, ``fit_ratio`` or ``batch_size``
            is out of range, ``fit_ratio`` is above 1, ``X`` has too few rows
            for even the order-1 expansion at that ``fit_ratio``
            (``D + 1 > int(fit_ratio * N)``, which would make the fit
            underdetermined), ``problem.correlation`` declares a dependence
            structure (the basis is not orthogonal under the dependent
            measure, so the indices would be silently wrong, exactly as in
            :func:`analyze`), or ``problem`` has a categorical parameter,
            which no orthogonal polynomial family covers.
    """
    from jaxgsa.pce import _SPEC

    X = cpu.native(X)
    D = problem.n_params
    N = X.shape[0]
    min_terms = D + 1  # term count of the order-1 expansion
    check_scalars(
        (
            at_least("order", order, 1),
            at_least("ridge", ridge, 0.0),
            at_least("fit_ratio", fit_ratio, 0.0),
            require(fit_ratio <= 1.0, f"fit_ratio must be <= 1, got {fit_ratio}"),
            positive_int("batch_size", batch_size),
            require(
                min_terms <= int(fit_ratio * N),
                f"fit_ratio={fit_ratio} and N={N} rows cannot fit even the "
                f"order-1 expansion ({min_terms} terms for D={D} parameters); "
                "raise fit_ratio or provide more rows",
            ),
        ),
        method="jaxgsa.pce.indices",
    )
    # The same capability gate analyze applies through prepare().
    # problem.dependence is static host-side metadata, so the check
    # runs at trace time and the core still composes with jit/vmap/grad.
    gates(_SPEC, problem, method="jaxgsa.pce.indices")
    Y = _validate_output(Y, None, None)
    Y_3d, layout = _prepare_Y(Y)
    S1, ST, S2 = _indices_3d(
        problem,
        jnp.asarray(X),
        Y_3d,
        order=order,
        ridge=ridge,
        fit_ratio=fit_ratio,
        batch_size=batch_size,
    )
    return PCEIndices(
        S1=layout.squeeze(S1), ST=layout.squeeze(ST), S2=layout.squeeze(S2, n_trailing=2)
    )


def analyze(
    problem: Problem,
    X: Array,
    Y: Array | IrregularY,
    *,
    order: int = 3,
    ridge: float | None = None,
    fit_ratio: float = 0.5,
    batch_size: int | None = None,
    n_bootstrap: int = 0,
    conf_level: float = 0.95,
    ci_method: Literal["quantile", "gaussian"] = "quantile",
    key: Array | int | None = None,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    keep_replicates: bool = False,
    engine: Literal["jax", "blood", "rust"] = "jax",
) -> PCEResult | IrregularResult:
    """Compute Sobol indices via polynomial chaos expansion (PCE).

    Fits an orthogonal polynomial surrogate to arbitrary (X, Y) pairs, so no
    structured sampling is required. First-, total-, and second-order Sobol
    indices are then read directly off the expansion coefficients
    (Sudret, 2008), with no extra model evaluations. Compared with Monte
    Carlo Sobol estimators, PCE needs far fewer samples when the model
    response is smooth. It only captures effects the polynomial can
    represent, so check ``PCEResult.cv_rmse`` before trusting the indices.

    Args:
        problem: Parameter names and distributions.
        X: Input samples, shape ``(N, D)``.
        Y: Model outputs, shape ``(N,)`` scalar, ``(N, K)`` multi-output, or
            ``(N, T, K)`` time-series. All slices share one basis and are
            fitted in a single multi-right-hand-side solve. Indices are
            computed independently per (t, k) slice.
        order: Maximum total polynomial degree. Higher orders capture
            sharper nonlinearity and higher-order interactions, but the
            term count C(D+order, order) grows fast and needs more samples
            to fit. Automatically reduced (with a warning) if the term
            count would exceed ``fit_ratio * N``.
        ridge: Tikhonov regularization for the least-squares fit, as an
            absolute parameter. ``None`` (default) picks it from the working
            dtype: ``1e-8`` in float32, and in float64 machine epsilon times
            the mean diagonal of the Gram matrix, the size of its own
            round-off. That default only guards against a singular design
            and does not bias a direction the data resolves, also when the
            inputs do not fill their declared bounds. A float64 design that
            is singular to round-off (a two-level input, say) gets ``1e-12``
            times the mean diagonal instead: the minimum-norm fit. The ridge
            varies smoothly between the two. See
            :func:`jaxgsa.pce._engine.resolve_ridge`.
            The ridge also shrinks the constant term. With few rows and an
            output whose mean is large compared with its spread, this moves
            the indices. Subtract the mean from ``Y`` first to avoid it.
            Increase it if coefficients look unstable (noisy Y,
            near-duplicate rows). In float64, a ridge whose doubling moves
            ``ST`` by more than 1e-3 warns: it then sets the indices.
            A large ridge (about 1e-3 or more) also hides a singular design
            from the rank check, because it keeps the pivot share up. The
            indices of such a design can be wrong with no warning, apart from
            the constant, duplicated and linearly dependent inputs, which
            raise whatever the ridge.
        fit_ratio: Maximum ratio of terms to samples before ``order`` is
            reduced. Lower values demand more samples per term (a more
            conservative, less overfit-prone fit). Must be at most 1, and
            must leave room for the order-1 expansion:
            ``D + 1 <= int(fit_ratio * N)``.
        batch_size: Rows of ``X``/``Y`` processed per batch during the fit
            (the package-wide ``batch_size`` convention): it sizes row
            blocks, clamped to ``N``. ``None`` (default) keeps the
            single-shot fit unless its estimated resident memory (design
            matrix, QR factorization, LOO residuals) exceeds the active
            memory budget (~2 GiB, see
            ``jaxgsa.config.set_memory_budget``), in which case the fit
            streams over auto-sized row batches. An explicit
            ``batch_size < N`` streams over row blocks of that many rows;
            ``batch_size >= N`` is one full block, which is the single-pass
            fit. Both fit paths solve the same least squares by QR and compute
            the same exact leave-one-out error; results differ only at the
            level of float32 summation order.
        n_bootstrap: Number of bootstrap resamples for confidence intervals.
            ``0`` (default) disables them. The resampling unit is one row of
            ``(X, Y)``.

            This is the expensive kind of bootstrap. Every replicate refits
            the whole expansion — a fresh design matrix, a fresh QR solve —
            so the cost is an order of magnitude above the row resample of a
            method such as ``jaxgsa.pawn``, which only re-reduces numbers it
            already has. Twenty replicates cost about twenty fits. That is
            why the default is ``0``, and why a small ``n_bootstrap`` is the
            usual choice here.

            The interval measures the sampling variability of ``(X, Y)``,
            propagated through the fit. It does not measure truncation
            error: an expansion too coarse to represent the model gives a
            biased index, and every replicate inherits the same bias, so the
            interval stays narrow and wrong. ``cv_rmse`` and
            ``explained_variance`` are what report that.

            A resample whose outputs in a slice are all equal gives NaN draws
            there. The interval leaves them out, and ``analyze`` warns once
            with their number, under every ``on_invalid`` policy.
        conf_level: Two-sided confidence level for the intervals.
        ci_method: How the interval endpoints are formed. ``"quantile"``
            (default) reads them off the empirical bootstrap distribution.
            ``"gaussian"`` centres them on the point estimate and takes
            ``+/- z * sd`` of the draws, which is smoother for a small
            ``n_bootstrap`` but assumes the draws are normal.
        key: A ``jax.random`` key for the bootstrap resampling. Required when
            ``n_bootstrap > 0``. Pass ``jax.random.key(0)`` if you have an
            integer seed.
        on_invalid: What to do about non-finite values in ``X`` or ``Y``.
            One row is one unit here, so ``"drop"`` removes the affected
            ``(X, Y)`` pairs and fits on the rest. See
            :mod:`jaxgsa._core.invalid`. The check matters for PCE: a single
            NaN reaches the QR factorisation and poisons every coefficient,
            every leave-one-out RMSE and every index.
        verbose: If ``True`` (default), print a short summary to stdout: the
            problem and the data, the wall-clock timing, and the top
            parameters by ``ST``. Pass ``False`` for a silent run.
        keep_replicates: Retain the per-replicate index arrays on
            ``result.ci``. Off by default: the draws are large.
        engine: Experimental; this keyword can still change. ``"jax"`` runs the
            JAX code. ``"blood"`` and ``"rust"`` run the fit and the bootstrap
            in compiled CPU kernels. They give the same estimates to within
            rounding. They make their own bootstrap draws, so their intervals
            differ from those of JAX by their Monte Carlo error. They do not
            take ``batch_size``.

    Returns:
        PCEResult holding S1 and ST, shape ``(D,)`` / ``(K, D)`` /
        ``(T, K, D)``, and S2, shape ``(D, D)`` / ``(K, D, D)`` /
        ``(T, K, D, D)``, with leading output and time dims mirroring ``Y``.
        It also carries the fitted coefficients and multi-index (reused by
        ``result.predict``), the effective ``order``, the per-slice
        leave-one-out RMSE goodness-of-fit diagnostic, and the confidence
        intervals when ``n_bootstrap > 0``.

    Raises:
        ImportError: If ``engine`` is ``"blood"`` or ``"rust"`` and this
            installation does not have that engine, or it does not load.
        ValueError: If ``X`` fails validation against ``problem``, ``Y``'s
            layout cannot be resolved against ``X``'s row count,
            ``batch_size`` is given and not a positive integer,
            ``problem.correlation`` declares a dependence structure (the
            Wiener-Askey basis is orthogonal only under independent
            inputs), or ``problem`` has categorical parameters (a
            polynomial in an unordered level code has no meaning),
            ``on_invalid`` is not one of the three policies,
            ``on_invalid="raise"`` (the default) and ``X`` or ``Y`` holds a
            non-finite value, ``n_bootstrap > 0`` without a ``key``,
            ``fit_ratio`` is above 1, or too few rows survive
            ``on_invalid`` for even the order-1 expansion
            (``D + 1 > int(fit_ratio * N)``, which would make the fit
            underdetermined). Also raised when an input is constant, two
            inputs are equal in every row, or an input is a linear
            combination of other inputs to within rounding error, or when
            the fitted coefficients are not finite: the indices are then
            undefined. A near-singular design only warns.
    """
    key = resolve_key(key, "pce", engine)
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

    from jaxgsa.pce import _SPEC, _blood

    # The non-finite check runs here, in the public entry point only.
    # Everything downstream (`_fit_pce_core`, and Shapley routing through
    # `PCEResult.shapley`) then works on data the policy has already passed,
    # so the policy is applied exactly once per user call.
    ctx = prepare(
        _SPEC,
        problem,
        Y,
        X=X,
        on_invalid=on_invalid,
        checks=(
            at_least("order", order, 1),
            at_least("ridge", ridge, 0.0),
            at_least("fit_ratio", fit_ratio, 0.0),
            require(fit_ratio <= 1.0, f"fit_ratio must be <= 1, got {fit_ratio}"),
            positive_int("batch_size", batch_size),
            *bootstrap_checks(n_bootstrap, ci_method, conf_level, key),
            one_of("engine", engine, ENGINE_NAMES),
            require(
                engine == "jax" or batch_size is None,
                f"engine={engine!r} does not support batch_size; it has no row batches",
            ),
        ),
        min_kept=_MIN_ROWS,
        engine=engine,
    )
    assert ctx.X is not None
    X, Y, invalid = ctx.X, ctx.Y, ctx.invalid

    # M2: an underdetermined fit (fewer rows than even the order-1 expansion
    # has terms) used to pass silently and hand back a plausible-looking but
    # meaningless index. N is the row count after `on_invalid` has run, so
    # this reads the fit's real sample budget.
    _D = problem.n_params
    _N = X.shape[0]
    _min_terms = _D + 1
    if _min_terms > int(fit_ratio * _N):
        raise ValueError(
            f"fit_ratio={fit_ratio} and N={_N} rows (after invalid-row handling) "
            f"cannot fit even the order-1 expansion ({_min_terms} terms for "
            f"D={_D} parameters); raise fit_ratio or provide more rows"
        )
    _itemsize = jnp.result_type(X.dtype, Y.dtype, float).itemsize
    if engine != "jax" and not _keeps_design_factors(
        _N, _D, ctx.Y3[0].size, _itemsize, order=order, fit_ratio=fit_ratio, batch_size=None
    ):
        raise ValueError(
            f"{ctx.method}: engine={engine!r} does not support a fit in row batches, and "
            "this fit does not fit the memory budget in one pass. Raise the budget with "
            "jaxgsa.config.set_memory_budget, or use engine='jax'."
        )

    t0 = _verbose.tic()
    # The squares of very large outputs overflow. Such an output is fitted at
    # another scale, and the fields with its unit are scaled back below.
    blood, xp = ctx.blood, ctx.xp
    T, K = ctx.Y3.shape[1:]
    if blood is None:
        y_scale = _moments.overflow_scale(ctx.Y3)  # (T, K)
    else:
        columns = ctx.scan()
        y_scale = columns.overflow_scale().reshape(T, K)
    scaled = bool((y_scale != 1).any())
    Y3 = ctx.Y3 * y_scale if scaled else ctx.Y3
    if blood is None:
        fit = _fit_pce_core(
            problem, X, Y3, order=order, ridge=ridge, fit_ratio=fit_ratio, batch_size=batch_size
        )
    else:
        fit = _blood.fit(
            blood,
            problem,
            X,
            Y3,
            order=order,
            ridge=ridge,
            fit_ratio=fit_ratio,
            factors=n_bootstrap > 0,
        )
    fit = cast(Any, fit)  # one of two classes; `blood` tells which
    # Messages name the public entry point the caller used: jaxgsa.shapley
    # runs this function under its own alias.
    namespace = _METHOD_ALIAS.get() or "jaxgsa.pce"
    if fit.order < order:
        # The fit is coarser than requested; surface it so callers do not
        # mistake a truncated expansion for the order they asked for. The
        # warning lives here rather than in the fit, so that `indices` stays
        # free of host-side side effects. `effective_order` answers the same
        # question without a fit.
        warnings.warn(
            f"{namespace}: PCE order reduced from {order} to {fit.order} to keep the "
            f"term count within the sample budget (fit_ratio={fit_ratio}, N={X.shape[0]})",
            skip_file_prefixes=(PACKAGE_DIR,),
            category=JaxgsaWarning,
        )
    # Sobol indices are extracted analytically from the coefficients
    # (Sudret 2008), batched over all slices: no extra sampling, no loops.
    # Per-slice LOO RMSE (cv_rmse) and in-sample RMSE are goodness-of-fit
    # diagnostics, computed by the fit path (single-pass hat-matrix diagonal,
    # or the streamed equivalent); the leverage is shared by every slice.
    # _fit_pce_core ran with its default diagnostics=True here, so both
    # fields are populated. The extraction is two jitted calls; the warnings
    # below then read their outputs on the host.
    if blood is None:
        assert fit.loo_flat is not None
        assert fit.rmse_flat is not None
        Y_p, n_rows = _pad_y(Y3)
        S1, ST, S2 = _sobol_from_fit(
            fit.coefficients,
            Y_p,
            n_rows,
            D=problem.n_params,
            order=fit.order,
            budget=get_memory_budget(),
        )  # S1/ST (T,K,D), S2 (T,K,D,D)
        loo, rmse, explained_variance, y_std, is_constant = _fit_summary(
            fit.loo_flat, fit.rmse_flat, Y_p, n_rows
        )
        coeffs, share = fit.coefficients, fit.pivot_share
        finite_data = all_finite(X, ctx.Y3)
    else:
        names = ("S1", "ST", "S2", "loo", "rmse", "coefficients", "share")
        S1, ST, S2, loo, rmse, coeffs, share = (fit.fields[name] for name in names)
        columns = Columns.of(blood, Y3) if scaled else columns
        explained_variance, y_std = _blood.fit_summary(fit, columns)
        finite_data = bool(columns.ok.all() and Columns.of(blood, X).ok.all())

    # Non-finite numbers come first: the two checks below skip them, so a
    # failed fit would otherwise pass as a clean one.
    # Skipped when non-finite rows were let through (`on_invalid="propagate"`):
    # NaN coefficients are then the documented outcome, already warned about,
    # and not a sign of a singular design.
    if finite_data:
        # The rank checks come first. A singular design leaves every number
        # finite and wrong, so they read the inputs and the QR factor.
        # Constant and duplicated inputs are the provable cases, so they are
        # read off the inputs; the pivot share covers the rest.
        check_degenerate_inputs(namespace, X, problem.names)
        assert share is not None
        check_gram_rank(
            namespace,
            share,
            advice="Remove duplicated or constant inputs, lower order, or add rows.",
        )
        if blood is None:
            assert fit.R is not None and fit.lam is not None
            ratio = ridge_sensitivity(fit.R, coeffs, fit.lam, fit.multi_index, is_constant)
        else:
            ratio = fit.fields["ratio"]
        warn_ridge_dominance(namespace, ratio, share, advice=_RIDGE_ADVICE)
        check_fit_finite(
            namespace,
            coeffs,
            loo,
            rmse,
            y_std,
            advice=(
                "Enable jax x64 (jax.config.update('jax_enable_x64', True)), lower "
                "order, or remove duplicated or constant inputs."
            ),
        )

    # Both fit-quality checks run here, in the public entry point only, so
    # that `indices` stays free of host-side side effects and one analyze call
    # speaks once. They are the difference between an index that is wrong and
    # an index that says it is wrong: `order` defaults to 3, which does not
    # resolve a strong nonlinearity, and the indices of a cubic that is not
    # this model look exactly like the indices of this model.
    warn_variance_fit(
        namespace,
        explained_variance,
        quantity="explained_variance",
        advice_low=(
            "Raise order until cv_rmse stops falling, or use jaxgsa.hdmr for a "
            "response with kinks a polynomial cannot follow."
        ),
        # Unreachable for PCE, whose diagnostic is a true in-sample R-squared
        # and so cannot pass 1. Passed for the shared signature.
        advice_high="Check the output for a near-constant slice.",
    )
    warn_cv_overfit(
        namespace,
        loo,
        y_std,
        explained_variance,
        advice="Refit with a lower order or more samples.",
    )

    # Drop the singleton axes _prepare_Y inserted. S1/ST/coeffs end in
    # (T, K, per-slice); S2 carries an extra trailing D and loo has no trailing
    # per-slice axis, so they pass n_trailing=2 and 0 respectively.
    S1_conf: Array | None = None
    ST_conf: Array | None = None
    S2_conf: Array | None = None
    ci: CIInfo | None = None
    if n_bootstrap > 0:
        assert key is not None  # checked above, before the fit ran
        if blood is None:
            draws = _bootstrap_indices(
                problem,
                X,
                ctx.Y3,
                key,
                n_bootstrap=n_bootstrap,
                order=order,
                ridge=ridge,
                fit_ratio=fit_ratio,
                batch_size=batch_size,
            )
        else:
            draws = _blood.bootstrap_indices(blood, key, n_bootstrap, fit, values=ctx.Y3)
        S1_draws, ST_draws, S2_draws, share_draws, ratio_draws = draws
        # Every resample is its own fit, and its rank is not the point
        # estimate's. Resampling repeats rows, which can only lose rank.
        if finite_data:
            warn_gram_rank_replicates(
                namespace,
                share_draws,
                advice="Remove duplicated or constant inputs, lower order, or add rows.",
            )
            warn_ridge_dominance(namespace, ratio_draws, share_draws, advice=_RIDGE_ADVICE)
        # Squeeze before calling interval(): it reads no shape of its own, so
        # points and draws must already be at the layout the result reports
        # (the leading replicate axis on the draws survives the squeeze,
        # which addresses the T/K axes from the end).
        points = {
            "S1": ctx.squeeze(S1),
            "ST": ctx.squeeze(ST),
            "S2": ctx.squeeze(S2, n_trailing=2),
        }
        draws_sq = {
            "S1": ctx.squeeze(S1_draws),
            "ST": ctx.squeeze(ST_draws),
            "S2": ctx.squeeze(S2_draws, n_trailing=2),
        }
        field_conf, ci = ctx.interval(
            points,
            draws_sq,
            level=conf_level,
            method=ci_method,
            n_bootstrap=n_bootstrap,
            keep_replicates=keep_replicates,
        )
        # One warning for the NaN draws the intervals leave out. Under the
        # shapley alias the message names the shapley entry point.
        ctx.report_dropped_draws(
            draws_sq,
            n_bootstrap,
            method=_METHOD_ALIAS.get() or "jaxgsa.pce.analyze",
            pairs=("S2",),
        )
        S1_conf, ST_conf, S2_conf = (to_device(field_conf[n]) for n in ("S1", "ST", "S2"))

    if scaled:
        coeffs = xp.divide(coeffs, y_scale[..., None])
        loo, rmse = (xp.divide(value, y_scale) for value in (loo, rmse))
    S1 = to_device(ctx.squeeze(S1))
    ST = to_device(ctx.squeeze(ST))
    coeffs = to_device(ctx.squeeze(coeffs))
    S2 = to_device(ctx.squeeze(S2, n_trailing=2))
    loo = to_device(ctx.squeeze(loo, n_trailing=0))
    rmse = to_device(ctx.squeeze(rmse, n_trailing=0))
    explained_variance = to_device(ctx.squeeze(explained_variance, n_trailing=0))

    result = PCEResult(
        S1=S1,
        ST=ST,
        S2=S2,
        problem=problem,
        coefficients=coeffs,
        multi_index=fit.multi_index,
        order=fit.order,
        rmse=rmse,
        cv_rmse=loo,
        explained_variance=explained_variance,
        streamed=blood is None and fit.streamed,
        invalid=invalid,
        S1_conf=S1_conf,
        ST_conf=ST_conf,
        S2_conf=S2_conf,
        ci=ci,
        engine=engine,
    )

    if verbose:
        elapsed = _verbose.stop(t0, result.ST)
        batch_note = _batch_note(
            problem,
            int(X.shape[0]),
            T * K,
            jnp.result_type(X.dtype, ctx.Y3.dtype),
            fit.order,
            batch_size,
        )
        _verbose.analysis_summary(
            method="jaxgsa.pce.analyze",
            problem=problem,
            n_runs=int(ctx.Y.shape[0]),
            T=T,
            K=K,
            invalid=invalid,
            timings=[("fit + estimator (includes compile on the first call)", elapsed)],
            notes=[
                f"order: {order}",
                f"fit: {'streamed' if result.streamed else 'single-pass'}",
                f"engine: {engine}" if engine != "jax" else batch_note,
            ],
            index_name="ST",
            values=result.ST,
            conf=result.ST_conf,
        )
    return result


def _pce_predict_plan(result: PCEResult, X_new: Array) -> _PredictPlan:
    """Build the prediction plan behind :meth:`PCEResult.predict`.

    Maps the (already validated) inputs to the polynomial reference domain.
    It then packages the per-row transient cost together with a kernel that
    rebuilds the basis and contracts it with the fitted coefficients. The
    shared template in :class:`jaxgsa._core.surrogate.SurrogateResult` runs
    the kernel in row batches sized against a transient-memory budget.
    """
    X_ref, input_types = _map_to_reference(X_new, result.problem, result.order)
    n_terms = result.multi_index.shape[0]
    # Transient footprint per row: build_design_matrix accumulates a running
    # product, so at most the (batch, n_terms) accumulator, one gathered
    # (batch, n_terms) factor, and the multiply output are live at once
    # (~3 * n_terms floats per row), plus the einsum output slices.
    slices = math.prod(result.coefficients.shape[:-1])
    bytes_per_row = X_ref.dtype.itemsize * (3 * n_terms + slices)

    def _predict(X_chunk: Array) -> Array:
        Phi = build_design_matrix(X_chunk, result.multi_index, input_types, result.order)
        # Prediction contracts the term axis (last on coefficients) for every
        # output slice at once: Y = Phi @ c per slice, one einsum.
        return jnp.einsum("nt,...t->n...", Phi, result.coefficients)

    return _PredictPlan(X=X_ref, bytes_per_row=bytes_per_row, kernel=_predict)
