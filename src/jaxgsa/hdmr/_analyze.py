"""RS-HDMR (Random Sampling High-Dimensional Model Representation) analysis.

Computes ANCOVA-based sensitivity indices from arbitrary ``(X, Y)`` pairs
using B-spline surrogate modelling. The result keeps the fitted surrogate, so
it can also predict at new points and give Shapley effects.
"""

import itertools
import math
import warnings
from collections.abc import Callable, Mapping
from functools import lru_cache, partial
from types import MappingProxyType, ModuleType
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core import cpu
from jaxgsa._core import verbose as _verbose
from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.bootstrap import bootstrap_draws, bootstrap_draws_host
from jaxgsa._core.dispatch import AnyArray
from jaxgsa._core.engines import ENGINE_NAMES
from jaxgsa._core.entry import (
    _METHOD_ALIAS,
    Context,
    ScalarCheck,
    _user_stacklevel,
    at_least,
    bootstrap_checks,
    check_scalars,
    gates,
    one_of,
    positive_int,
    prepare,
    require,
)
from jaxgsa._core.fit_quality import all_finite, check_degenerate_inputs, warn_variance_fit
from jaxgsa._core.host import Columns, resolve_key
from jaxgsa._core.invalid import OnInvalid
from jaxgsa._core.irregular import (
    IrregularResult,
    IrregularY,
    _fwd_kwargs,
    _is_irregular_y,
    analyze_irregular,
)
from jaxgsa._core.precision import in_float64, is_traced, runs_on_cpu, x64_enabled
from jaxgsa._core.result import CIInfo
from jaxgsa._core.surrogate import _PredictPlan
from jaxgsa._core.transforms import cdf_to_unit_interval
from jaxgsa._core.validation import (
    YLayout,
    _centred_zero_variance_stats_of,
    _prepare_Y,
    _validate_output,
    _warn_zero_variance_slices,
    to_device,
)
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.hdmr._engine import (
    _build_B1,
    _build_B2,
    _build_B3,
    _compute_f_crits,
)
from jaxgsa.hdmr._fit import (
    DEFAULT_RIDGE,
    _fit_bytes_per_row,
    _fit_hdmr,
    _resolve_fit_widths,
    pair_solve_warning,
    ridge_loss_warning,
)
from jaxgsa.hdmr._resample import (
    build_basis,
    can_resample,
    first_order_bytes,
    refit,
    refit_first_order,
)
from jaxgsa.hdmr._result import HDMRResult, _HDMRFit
from jaxgsa.problem import Problem

# Keyword-only parameters the irregular engine forwards unchanged to the
# per-channel recursive analyze() calls. verbose is excluded:
# the engine owns it.
_IRREGULAR_KWARGS = (
    "engine",
    "order",
    "max_iter",
    "n_intervals",
    "ridge",
    "slice_chunk_size",
    "batch_size",
    "n_bootstrap",
    "conf_level",
    "ci_method",
    "key",
    "on_invalid",
    "keep_replicates",
)

# Row count below which the fit still runs but its indices are unreliable. It
# is a practical figure, not a computability limit: see :func:`_min_rows` for
# the hard floor.
_RELIABLE_ROWS = 300

_OPEN_TAIL_REASON = (
    "A lognormal or Weibull input has an open upper tail. HDMR fits each "
    "component on the CDF scale of its input, where a long tail becomes a "
    "steep rise near 1 that the few B-spline intervals cannot follow, so S1 "
    "comes out biased low. More samples do not remove the bias. Measured on "
    "Y = a + b with b uniform: S1 of a was 0.79 at N = 2000 and 0.67 at "
    "N = 8000 for LognormalSpec(0, 1) against an exact 0.98, and 0.87 for "
    "WeibullSpec(0.8, 1) against an exact 0.96."
)

REFUSED_MARGINALS: Mapping[str, str] = MappingProxyType(
    {"lognormal": _OPEN_TAIL_REASON, "weibull": _OPEN_TAIL_REASON}
)
"""The marginal families HDMR refuses, with the reason, for its registry record.

Triangular and beta are bounded and accepted: on the same model HDMR gave
0.343 against an exact 0.345 (triangular) and 0.230 against 0.234 (beta) at
N = 8000, the same accuracy as for a Gaussian input (0.918 against 0.923).
"""


def _order_message(order: int) -> str:
    """Build the error text for an unsupported expansion order.

    Args:
        order: The requested order.

    Returns:
        A short message. ``order=3`` gets its own explanation.
    """
    if order == 3:
        return (
            "order=3 is not supported because the third-order terms are fitted "
            "one at a time and double-count variance. Use order 1 or 2."
        )
    return f"order must be 1 or 2, got {order}"


def _min_rows(D: int, order: int, n_intervals: int) -> int:
    """Fewest rows the B-spline fit can be computed on.

    The largest single regression in the fit is the highest-order term, which
    has ``(n_intervals + 3) ** order`` coefficients, with ``order`` clamped to
    ``D``. The F-test that selects terms divides by ``N - p`` for a term with
    ``p`` coefficients, so it is undefined once ``N <= p``, and the
    regression itself is under-determined there. The floor is therefore one
    row more than that coefficient count. It is not the total coefficient
    count over all terms, because the terms are fitted one at a time (each
    solve sees only its own ``p`` columns plus a ridge term).

    Args:
        D: Number of parameters.
        order: Requested maximum expansion order.
        n_intervals: B-spline intervals per dimension.

    Returns:
        The smallest row count for which the fit is computable.
    """
    return (n_intervals + 3) ** max(1, min(order, D)) + 1


def _check_rows(N: int, D: int, order: int, n_intervals: int) -> None:
    """Refuse a fit on fewer rows than :func:`_min_rows`."""
    floor = _min_rows(D, order, n_intervals)
    if N < floor:
        raise ValueError(
            f"jaxgsa.hdmr: N={N} rows is too few to fit order={min(order, D)} "
            f"with n_intervals={n_intervals}. The largest term has "
            f"{floor - 1} coefficients and the fit needs more rows than that "
            f"(at least {floor}). Add rows, lower order, or lower n_intervals."
        )


def _fit_scalar_checks(max_iter: int, n_intervals: int, ridge: float) -> tuple[ScalarCheck, ...]:
    """Build the scalar checks the HDMR fit arguments must pass.

    One definition serves both entry points: :func:`analyze` hands these to
    ``prepare`` and :func:`_hdmr_core` (which :func:`indices` routes through)
    re-runs them with ``check_scalars``, so the two cannot drift apart.

    The bounds are where the fit degenerates silently rather than loudly:

    * ``n_intervals >= 1``: the cubic B-spline basis is scaled by
      ``n_intervals**3`` (see ``_engine._bspline_basis``), so
      ``n_intervals = 0`` makes every basis function exactly zero and every
      index silently 0. ``n_intervals = 1`` is the smallest valid basis, one
      knot interval and ``n_intervals + 3 = 4`` functions.
    * ``max_iter >= 1``: zero iterations skips backfitting entirely and
      returns the unfitted coefficients without a word.
    * ``ridge >= 0``: a negative value subtracts from the Gram diagonal,
      which turns the regularized solve into NaN coefficients.

    Args:
        max_iter: Maximum backfitting iterations.
        n_intervals: B-spline intervals per dimension.
        ridge: Tikhonov regularization strength.

    Returns:
        The checks, ready for ``prepare(checks=...)`` or ``check_scalars``.
    """
    return (
        at_least("max_iter", max_iter, 1),
        at_least("n_intervals", n_intervals, 1),
        at_least("ridge", ridge, 0.0),
    )


class HDMRIndices(NamedTuple):
    """HDMR indices as plain arrays, as :func:`indices` returns them.

    Tuple unpacking works: ``Sa, Sb, S, ST = indices(...)``.

    Attributes:
        Sa: Structural variance fraction per term, shape ``(n_terms,)`` /
            ``(K, n_terms)`` / ``(T, K, n_terms)``.
        Sb: Correlative variance fraction per term, same shape as ``Sa``.
        S: ``Sa + Sb``, same shape as ``Sa``.
        ST: SCSA total per parameter, shape ``(D,)`` / ``(K, D)`` /
            ``(T, K, D)``.
    """

    Sa: Array
    Sb: Array
    S: Array
    ST: Array


class _HDMRStaticData(NamedTuple):
    """Term metadata and basis index tables for one ``(D, order, n_intervals)``.

    Every field is host-side and shared by all output slices. The names
    matter: the values used to travel as a bare twelve-tuple unpacked
    positionally at three call sites, two of them with blind placeholders, so
    reordering the fields produced silently wrong indices instead of an error.
    Every consumer now reads by attribute name, and the one construction site
    passes keywords, so the field order carries no meaning of its own.

    Attributes:
        c1: First-order parameter indices, one per dimension.
        c2: Second-order parameter index pairs, empty below ``order=2``.
        c3: Third-order parameter index triples, empty below ``order=3``.
        n1: Number of first-order terms (``= D``).
        n2: Number of second-order terms.
        n3: Number of third-order terms.
        n: Total number of terms, ``n1 + n2 + n3``.
        m1: Number of B-spline basis functions per dimension, ``n_intervals + 3``.
        m2: Tensor-product basis size of a second-order term, ``m1 ** 2``.
        m3: Tensor-product basis size of a third-order term, ``m1 ** 3``.
        beta2: Flat index -> ``(i, j)`` lookup for the order-2 tensor
            product, shape ``(m2, 2)``.
        beta3: Flat index -> ``(i, j, k)`` lookup for the order-3 tensor
            product, shape ``(m3, 3)``.
    """

    c1: tuple[int, ...]
    c2: tuple[tuple[int, int], ...]
    c3: tuple[tuple[int, int, int], ...]
    n1: int
    n2: int
    n3: int
    n: int
    m1: int
    m2: int
    m3: int
    beta2: np.ndarray
    beta3: np.ndarray


@lru_cache(maxsize=None)
def _get_hdmr_static_data(D: int, order: int, n_intervals: int) -> _HDMRStaticData:
    """Build and cache the HDMR term metadata and basis index tables (host side)."""
    # Enumerate all parameter index combinations up to order.
    # c1: single dimensions, c2: pairs, c3: triples.
    c1 = tuple(range(D))
    c2 = tuple(itertools.combinations(range(D), 2)) if order >= 2 else tuple()
    c3 = tuple(itertools.combinations(range(D), 3)) if order >= 3 else tuple()
    n1 = D
    n2 = len(c2)
    n3 = len(c3)
    # Total number of HDMR component functions across all active orders.
    n = n1 + n2 + n3
    # m1 = basis functions per dimension (n_intervals + 3 for cubic B-spline
    # boundary support); m2, m3 = tensor-product basis sizes for orders 2, 3.
    m1 = n_intervals + 3
    m2 = m1**2
    m3 = m1**3
    # beta tables enumerate all multi-index pairs/triples into the 1-D basis.
    # They turn the tensor product into a flat index -> (i, j[, k]) lookup
    # so the basis can be built via gather + elementwise multiply.
    beta2 = (
        np.asarray(list(itertools.product(range(m1), repeat=2)), dtype=np.int32)
        if n2 > 0
        else np.zeros((0, 2), dtype=np.int32)
    )
    beta3 = (
        np.asarray(list(itertools.product(range(m1), repeat=3)), dtype=np.int32)
        if n3 > 0
        else np.zeros((0, 3), dtype=np.int32)
    )
    return _HDMRStaticData(
        c1=c1,
        c2=c2,
        c3=c3,
        n1=n1,
        n2=n2,
        n3=n3,
        n=n,
        m1=m1,
        m2=m2,
        m3=m3,
        beta2=beta2,
        beta3=beta3,
    )


def _fit_dtype(X: Any, Y: Any, order: int, *, engine: str = "jax") -> np.dtype:
    """Return the dtype a fit of this data runs in.

    An order-2 fit of float32 data runs in float64 on the CPU. The pair system
    is too ill-conditioned for a direct float32 solve, so a float32 fit uses
    conjugate gradients and a larger ridge floor. Measured on the CPU at
    D = 8, N = 2048 and 8192, with 1 to 100 outputs: the largest error in
    ``S`` falls from between 4e-4 and 0.03 to below 1e-7. A bootstrap of 40
    resamples is 4 to 20 times faster, because it can refit from Gram matrices
    (:mod:`jaxgsa.hdmr._resample`). Without a bootstrap, one output takes 1.5
    times as long and ten outputs take less time than in float32. Other
    backends keep float32: nobody has measured them, and many GPUs are slow in
    float64. A fit inside a JAX transform keeps float32 too, unless the caller
    has x64 on: see :func:`~jaxgsa._core.precision.in_float64`. A compiled
    engine always runs on the CPU with host arrays, whatever the JAX default
    device is, so it follows the CPU rule.

    Args:
        X: Input samples, shape ``(N, D)``.
        Y: Model outputs.
        order: Requested expansion order. It is clamped to ``D`` here.
        engine: Name of the engine, as in ``engine=``.

    Returns:
        ``float64`` for the case above, else the promoted dtype of the data.
    """
    dtype = np.dtype(jnp.result_type(X, Y))
    on_cpu = engine != "jax" or runs_on_cpu(X, Y)
    if dtype != np.float32 or min(order, X.shape[1]) < 2 or not on_cpu:
        return dtype
    if engine == "jax" and is_traced(X, Y) and not x64_enabled():
        return dtype
    return np.dtype(np.float64)


def _rust_zero_variance(
    rust: ModuleType,
    Y: Any,
    fit_dtype: np.dtype,
    columns: Columns | None = None,
) -> np.ndarray:
    """Return the zero-variance mask of ``Y`` as the fit computes it.

    The point estimate and the bootstrap must share one decision, taken in
    the dtype the fit divides by, not in the dtype of the caller's data.

    Args:
        rust: The compiled engine.
        Y: Outputs, samples first.
        fit_dtype: The dtype the fit runs in.
        columns: Scan of ``Y`` already in ``fit_dtype``, or ``None``.

    Returns:
        Boolean mask over the flattened output slices.
    """
    if columns is None or np.dtype(Y.dtype) != np.dtype(fit_dtype):
        columns = Columns.of(rust, Y.astype(fit_dtype))
    return columns.zero_variance(centred=True)


def warn_float32_pairs(method: str, X: Array, Y: Array, order: int) -> None:
    """Warn when the order-2 terms of a fit are solved in float32.

    The public entry points call this for the JAX engine only, after
    :func:`check_rust_fit` has refused a float32 order-2 fit of the Rust engine. It is not
    the fit's own call, so a bootstrap gives one warning and not one per draw.
    Irregular outputs give one per output, because each has its own fit. Under
    a JAX transform it runs once per trace. It reads dtypes and shapes only,
    so tracers are fine.

    Args:
        method: Dotted public name of the caller, used in the message.
        X: Input samples, shape ``(N, D)``.
        Y: Model outputs.
        order: Requested expansion order.
    """
    if min(order, X.shape[1]) < 2 or _fit_dtype(X, Y, order) != np.float32:
        return
    if runs_on_cpu(X, Y):
        where = "inside a JAX transform (jit, vmap, jacfwd, ...) with jax_enable_x64 off"
        remedy = "Turn on jax_enable_x64, or call it outside the transform"
    else:
        where = "on a device that is not a CPU"
        remedy = (
            "Pass float64 arrays"
            if x64_enabled()
            else "Turn on jax_enable_x64 and pass float64 arrays"
        )
        remedy += ", or run it on the CPU"
    warnings.warn(
        f"{method}: this order=2 fit runs in float32, because it runs {where}. Rounding "
        "errors in the pair terms can make the indices and their gradients clearly wrong. When "
        "the data fill a small part of the bounds, the indices can be useless, even infinite. "
        f"{remedy}, to fit in float64. order=1 does not have this problem.",
        stacklevel=_user_stacklevel() - 1,  # it counts for a helper of this function
        category=JaxgsaWarning,
    )


def check_rust_fit(method: str, X: Array, Y: Array, *, order: int, n_intervals: int) -> None:
    """Refuse a fit whose resamples the compiled kernel does not serve.

    Args:
        method: Name of the calling method, for the message.
        X: Input samples, shape ``(N, D)``.
        Y: Outputs, samples first, in the dtype of ``X``.
        order: Requested expansion order.
        n_intervals: B-spline intervals per dimension.

    Raises:
        ValueError: If the kernel does not serve the fit.
    """
    N, D = X.shape
    _check_rows(N, D, order, n_intervals)
    if min(order, D) > 1 and not can_resample(
        N,
        D,
        math.prod(Y.shape[1:]),
        order=order,
        n_intervals=n_intervals,
        dtype=_fit_dtype(X, Y, order, engine="rust"),
    ):
        raise ValueError(
            f"{method}: engine='rust' does not support this fit. With order=2 it "
            "needs a fit in float64, at least as many rows as pair coefficients "
            "((n_intervals + 3)**2 per pair), and arrays that fit a quarter of the memory "
            "budget (jaxgsa.config.set_memory_budget). Use engine='jax' for the other fits."
        )


def _resolved_widths(
    problem: Problem,
    n_rows: int,
    n_slices: int,
    dtype: np.dtype,
    *,
    order: int,
    n_intervals: int,
    batch_size: int | None,
    slice_chunk_size: int | None,
) -> tuple[int, int]:
    """Resolve the row batch and slice chunk a fit of these sizes runs with.

    The same resolver :func:`jaxgsa.hdmr._fit._fit_hdmr` runs: cheap
    arithmetic, so a verbose summary reports the widths rather than
    re-deriving them by hand.

    Args:
        problem: The problem the fit is for.
        n_rows: Rows of the design.
        n_slices: Flattened output slices ``T*K``.
        dtype: The fit dtype.
        order: The requested expansion order; it is clamped to ``D`` here.
        n_intervals: Number of B-spline intervals.
        batch_size: The caller's rows per batch, or ``None``.
        slice_chunk_size: The caller's slices per chunk, or ``None``.

    Returns:
        ``(batch_size, slice_chunk_size)`` as the fit resolves them.
    """
    D = problem.n_params
    fitted_order = min(order, D)
    static = _get_hdmr_static_data(D, fitted_order, n_intervals)
    return _resolve_fit_widths(
        n_rows,
        D,
        n_slices,
        jnp.dtype(dtype).itemsize,
        fitted_order,
        static.n2,
        static.n3,
        static.n,
        static.m1,
        static.m2,
        static.m3,
        batch_size,
        slice_chunk_size,
    )


def _build_term_labels(
    problem: Problem,
    c1: tuple[int, ...],
    c2: tuple[tuple[int, int], ...],
    c3: tuple[tuple[int, int, int], ...],
) -> tuple[str, ...]:
    """Build one human-readable label per HDMR term, in term order."""
    names = problem.names
    labels = [names[i] for i in c1]
    labels += ["/".join(names[i] for i in combo) for combo in c2]
    labels += ["/".join(names[i] for i in combo) for combo in c3]
    return tuple(labels)


def _compute_ST(
    S: Array,
    c2: Array,
    c3: Array,
    n1: int,
) -> Array:
    """Sum S over every term that contains a parameter, giving its total index."""
    # ST_j = S_j + sum_{i<j or j<i} S_{ij} + sum_{i<j<k, j in {i,j,k}} S_{ijk}
    # i.e. the total for parameter j is its first-order term plus every
    # interaction term (2nd and 3rd order) that contains j.
    ST = S[..., :n1]  # First-order terms map 1:1 to parameters.

    # Scatter-add each 2nd-order term S_{ab} to both parameters a and b.
    n2 = c2.shape[0]
    S2 = S[..., n1 : n1 + n2]
    ST = ST.at[..., c2[:, 0]].add(S2)
    ST = ST.at[..., c2[:, 1]].add(S2)

    # Scatter-add each 3rd-order term S_{abc} to all three participating params.
    S3 = S[..., n1 + n2 :]
    ST = ST.at[..., c3[:, 0]].add(S3)
    ST = ST.at[..., c3[:, 1]].add(S3)
    ST = ST.at[..., c3[:, 2]].add(S3)

    return ST


@partial(jax.jit, static_argnames=("T", "K", "n", "n1"))
def _assemble_indices(
    Sa: Array,
    Sb: Array,
    S: Array,
    select: Array,
    c2: Array,
    c3: Array,
    *,
    T: int,
    K: int,
    n: int,
    n1: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Reshape the flat fit indices to ``(T, K, n)`` and derive ``ST``.

    One jit, so these small array ops compile together.

    Returns:
        ``(Sa, Sb, S, ST, select_sum)``.
    """
    S_out = S.reshape(T, K, n)
    return (
        Sa.reshape(T, K, n),
        Sb.reshape(T, K, n),
        S_out,
        _compute_ST(S_out, c2, c3, n1),
        jnp.sum(select, axis=0),
    )


def _reshape_emulator_value(value: Array, T: int, K_out: int, layout: YLayout) -> Array:
    """Reshape flattened per-output emulator state back to the analyzed layout."""
    value = value.reshape((T, K_out) + value.shape[1:])
    return layout.squeeze(value, n_trailing=value.ndim - 2)


def _warn_large_order2(N: int, itemsize: int, *, n1: int, n2: int, m1: int, m2: int) -> None:
    """Warn when the order-2 fit is too big for the data or the memory budget.

    This lives in :func:`analyze`, not the fit, so that ``indices`` and every
    bootstrap replicate stay silent. It reads shapes only.

    Args:
        N: Number of rows.
        itemsize: Bytes per element of the working dtype.
        n1: Number of first-order terms.
        n2: Number of pair terms.
        m1: First-order basis size.
        m2: Pair basis size.
    """
    if n2 == 0:
        return
    budget = get_memory_budget()
    fixed = 2 * m1 * n1 * m2 * n2 * itemsize  # the projection A and the cross Gram
    if fixed > budget:
        warnings.warn(
            f"jaxgsa.hdmr: the order-2 projection needs about {fixed / 2**20:.0f} MiB, "
            f"above the {budget / 2**20:.0f} MiB memory budget. "
            "Use fewer inputs or a smaller n_intervals.",
            category=JaxgsaWarning,
            stacklevel=3,
        )
    # Free coefficients: each 1-D basis sums to one, so an input adds
    # m1 - 1 functions beyond the constant, and a projected pair adds
    # (m1 - 1)^2 (its tensor basis minus both 1-D spans).
    n_coef = n1 * (m1 - 1) + n2 * (m1 - 1) ** 2
    if n_coef > 0.8 * N:
        warnings.warn(
            f"jaxgsa.hdmr: order 2 has {n_coef} coefficients for "
            f"{N} samples. The pair fit can interpolate the data, so pair "
            "indices may be too small or too large. Use more samples, "
            "fewer inputs or a smaller n_intervals.",
            category=JaxgsaWarning,
            stacklevel=3,
        )


def _warn_correlated_index_reading(problem: Problem) -> None:
    """Warn once that ST and S1 carry the SCSA reading on a correlated problem.

    HDMR accepts correlated inputs, and the ANCOVA split stays valid. The two
    aggregate fields are the risk. ``ST`` is the SCSA total of Li et al.
    (2010) Section 2.2.3, not a Sobol total. ``S1`` is a structural share
    only. The paper itself invites the confusion: it reuses the symbol
    ``S_Ti`` for both this term-membership sum and the classical
    conditional-variance total of its Eq. (4). Both are valid published
    quantities that are easy to misread, so this warns rather than raises.
    Independent problems stay silent.

    Args:
        problem: Problem definition for the analysis; nothing is emitted
            unless it declares a dependence structure.
    """
    if problem.dependence == "independent":
        return

    warnings.warn(
        "jaxgsa.hdmr: this problem declares dependent inputs (problem.correlation "
        "or problem.sampler). HDMRResult.ST "
        "is then the SCSA total, sum over every term u containing i of "
        "(Sa_u + Sb_u) (Li et al. 2010, Section 2.2.3; the SALib HDMR "
        "convention). It is not a Sobol total-order index: it can be "
        "negative, it is not bounded in [0, 1], and it does not measure the "
        "expected variance reduction from fixing a parameter, so do not use "
        "it to decide a parameter can be fixed. Li et al. also require the "
        "per-term S values to sum to about 1 for the totals to be reliable "
        "(their Eq. 24) -- check result.S.sum(). HDMRResult.S1 is likewise "
        "the structural share only, not the Sobol first-order index. For a "
        "conditional-variance total under dependence use jaxgsa.kucherenko "
        "(ST) or jaxgsa.vkoga (S_TU). The per-term Sa/Sb/S fields are "
        "unaffected.",
        stacklevel=3,
        category=JaxgsaWarning,
    )


def analyze(
    problem: Problem,
    X: Array,
    Y: Array | IrregularY,
    *,
    order: int = 2,
    max_iter: int = 100,
    n_intervals: int = 2,
    ridge: float = 1e-6,
    slice_chunk_size: int | None = None,
    batch_size: int | None = None,
    n_bootstrap: int = 0,
    conf_level: float = 0.95,
    ci_method: Literal["quantile", "gaussian"] = "quantile",
    key: Array | int | None = None,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    keep_replicates: bool = False,
    engine: Literal["jax", "rust"] = "jax",
) -> HDMRResult | IrregularResult:
    """Compute sensitivity indices via RS-HDMR (public entry point).

    Validates ``(X, Y)``, warns once about any zero-variance output slice, then
    delegates to :func:`_analyze_hdmr_core`. See that function for the full
    parameter and return documentation.

    Correlated inputs are supported, so a declared ``problem.correlation`` is
    welcome. The ANCOVA decomposition splits each term's variance share into a
    structural part (``Sa``) and a correlation-induced part (``Sb``). ``Sb``
    doubles as a correlation diagnostic, and
    ``result.shapley(include_correlative=True)`` folds it into the Shapley
    allocation.

    Args:
        n_bootstrap: Number of bootstrap resamples for confidence intervals
            on ``Sa``, ``Sb``, ``S`` and ``ST``. ``0`` (default) disables
            them. The resampling unit is one row of ``(X, Y)``.

            This is the expensive kind of bootstrap. Every replicate refits
            the whole expansion — fresh B-spline bases, a fresh backfitting
            solve, a fresh F-test — so the cost is an order of magnitude
            above the row resample of a method such as ``jaxgsa.pawn``, which
            only re-reduces numbers it already has. Twenty replicates cost
            about twenty fits. That is why the default is ``0``.

            The interval measures the sampling variability of ``(X, Y)``
            propagated through the fit. It does not measure the surrogate's
            truncation error: every replicate uses the same basis and the
            same maximum order, so a systematic misfit stays inside every
            interval. ``rmse`` and ``S.sum()`` are what report that.

            A resample whose outputs in a slice are all equal gives NaN draws
            there. The interval leaves them out, and ``analyze`` warns once
            with their number, under every ``on_invalid`` policy.
        conf_level: Two-sided confidence level for the intervals.
        ci_method: How the interval endpoints are formed. ``"quantile"``
            (default) reads them off the empirical bootstrap distribution.
            It first shifts the draws so that their mean equals the point
            estimate, because resampling pushes a small index upwards. The
            lower bound can then be negative. The shift does not correct the
            bias of the estimate itself, and ``ci.replicates`` keeps the raw
            draws.
            ``"gaussian"`` centres them on the point estimate and takes
            ``+/- z * sd`` of the draws.
        key: A ``jax.random`` key for the bootstrap resampling. Required when
            ``n_bootstrap > 0``. Pass ``jax.random.key(0)`` if you have an
            integer seed.
        on_invalid: What to do about non-finite values in ``X`` or ``Y``. One
            row is one unit here, so ``"drop"`` removes the affected
            ``(X, Y)`` pairs and fits on the rest. See
            :mod:`jaxgsa._core.invalid`. Every other argument is documented on
            :func:`_analyze_hdmr_core`.
        verbose: If ``True`` (default), print a short summary to stdout: the
            problem and the data, the wall-clock timing, and the top
            parameters by ``ST``. Pass ``False`` for a silent run.
        keep_replicates: Retain the per-replicate index arrays on
            ``result.ci``. Off by default: the draws are large.
        engine: Experimental; this keyword can still change. ``"jax"`` runs the
            JAX code. ``"rust"`` runs the fit and the bootstrap in compiled CPU
            kernels. The point values agree to within rounding. The two engines
            draw different random numbers, so their intervals differ by sampling
            error. The Rust kernels fit in float64, also for float32 data, so a
            resample whose variance is too small for float32 keeps its value.
            An order-2 fit needs the CPU, at least as many rows as pair
            coefficients, and arrays that fit a quarter of the memory budget.
            The Rust engine does not take ``batch_size`` or
            ``slice_chunk_size``.

    Raises:
        ImportError: If ``engine`` is ``"rust"`` and this installation
            does not have that engine, or it does not load.
        ValueError: If ``X`` or ``Y`` violates the shared shape contract, or
            ``problem`` has categorical parameters. The B-spline component
            functions need an orderable axis, which an unordered level code
            does not give. Also if ``problem`` has a lognormal or Weibull
            parameter: the open tail biases S1 low (see
            :data:`REFUSED_MARGINALS`). Also if ``on_invalid`` is not one of the three
            policies, ``on_invalid="raise"`` (the default) and ``X`` or
            ``Y`` holds a non-finite value, or ``n_bootstrap > 0`` without a
            ``key``. Also if an input is constant, two inputs are equal in
            every row, or an input is a linear combination of the others to
            within rounding error: the fit cannot separate them and would
            split their effect in any proportion. :func:`_analyze_hdmr_core`
            raises for the remaining argument checks.

    Warns:
        JaxgsaWarning: If an ``order=2`` fit runs in float32, which happens on
            a device that is not a CPU. See :func:`warn_float32_pairs`. Other
            warnings report too few rows, a zero-variance output, a pair
            solve that did not converge, a large ``ridge`` and correlated
            inputs.
    """
    key = resolve_key(key, "hdmr", engine)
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

    from jaxgsa.hdmr import _SPEC

    # The preamble runs in this public wrapper only. Callers routing through
    # `_analyze_hdmr_core` (Shapley) must not have the policy applied, or the
    # zero-variance warning issued, a second time.
    ctx = prepare(
        _SPEC,
        problem,
        Y,
        X=X,
        on_invalid=on_invalid,
        checks=(
            require(order in (1, 2), _order_message(order)),
            *_fit_scalar_checks(max_iter, n_intervals, ridge),
            *bootstrap_checks(n_bootstrap, ci_method, conf_level, key),
            positive_int("slice_chunk_size", slice_chunk_size),
            positive_int("batch_size", batch_size),
            one_of("engine", engine, ENGINE_NAMES),
            require(
                engine == "jax" or (batch_size is None and slice_chunk_size is None),
                f"engine={engine!r} does not support batch_size or slice_chunk_size; it fits all "
                "rows and outputs at once",
            ),
        ),
        # An invalid order is refused by the checks above; do not size its floor.
        min_kept=_min_rows(problem.n_params, order, n_intervals) if order in (1, 2) else 0,
        # hdmr warns below, with the variance its fit divides by.
        warn_zero_variance=False,
        engine=engine,
    )
    # The same gate prepare() applies: no zero-variance scan under "skip".
    # Besides an exactly constant slice, the warning names a slice whose
    # two-pass variance is 0 though its values differ (a variance below the
    # smallest normal float, about 1e-38 in float32). The fit reports NaN
    # for both (see jaxgsa.hdmr._fit._get_finalize).
    # The fit reuses the mask, so it is computed once. It is computed in the
    # dtype of the fit: a variance that underflows in float32 does not in float64.
    zero_stats = None
    assert ctx.X is not None
    X, Y, invalid = ctx.X, ctx.Y, ctx.invalid
    if ctx.rust is not None:
        # The results have one dtype. The JAX fit promotes to the same one.
        X, Y = (a.astype(jnp.result_type(X, Y, float), copy=False) for a in (X, Y))
    fit_dtype = _fit_dtype(X, Y, order, engine=engine)
    if ctx.rust is not None:
        zero_mask = _rust_zero_variance(ctx.rust, ctx.Y, fit_dtype, ctx.columns)
        zero_stats = zero_mask, zero_mask.sum()
    elif ctx.policy != "skip":
        constant = ctx.constant_slices()
        if constant is not None:
            zero_stats = constant, constant.sum()
        elif fit_dtype != jnp.result_type(ctx.X, ctx.Y):
            zero_stats = in_float64(_centred_zero_variance_stats_of, ctx.Y)
        else:
            zero_stats = _centred_zero_variance_stats_of(ctx.Y)
    if ctx.policy != "skip":
        _warn_zero_variance_slices(
            ctx.Y,
            output_names=problem.output_names,
            stacklevel=_user_stacklevel(),
            method=ctx.method,
            zero_stats=zero_stats,
        )
    if ctx.rust is None:
        finite_inputs = all_finite(X)
    else:
        check_rust_fit(ctx.method, X, Y, order=order, n_intervals=n_intervals)
        finite_inputs = bool(Columns.of(ctx.rust, X).ok.all())
    if ctx.rust is None:
        warn_float32_pairs(_METHOD_ALIAS.get() or "jaxgsa.hdmr", X, Y, order)
    # A constant, duplicated or linearly dependent input cannot be separated
    # from the others, and the fit splits its effect between them in any
    # proportion with no error. Skipped when non-finite rows were let through
    # (`on_invalid="propagate"`): the check reads the inputs and needs them
    # finite.
    if finite_inputs:
        check_degenerate_inputs(_METHOD_ALIAS.get() or "jaxgsa.hdmr", X, problem.names)
    if X.shape[0] < _RELIABLE_ROWS:
        warnings.warn(
            f"jaxgsa.hdmr: N={X.shape[0]} rows is below the {_RELIABLE_ROWS} the "
            "B-spline fit needs to be reliable; the indices may be unstable",
            stacklevel=2,
            category=JaxgsaWarning,
        )
    # ST and S1 change meaning under dependence; say so once per analyze call,
    # in the public wrapper only, so Shapley routing through the core stays
    # quiet.
    _warn_correlated_index_reading(problem)
    if order >= 2 and problem.n_params >= 2:
        static = _get_hdmr_static_data(problem.n_params, 2, n_intervals)
        _warn_large_order2(
            X.shape[0],
            fit_dtype.itemsize,
            n1=static.n1,
            n2=static.n2,
            m1=static.m1,
            m2=static.m2,
        )
    t0 = _verbose.tic()
    result = _analyze_hdmr_core(
        ctx,
        X,
        Y,
        order=order,
        max_iter=max_iter,
        n_intervals=n_intervals,
        ridge=ridge,
        slice_chunk_size=slice_chunk_size,
        batch_size=batch_size,
        n_bootstrap=n_bootstrap,
        conf_level=conf_level,
        ci_method=ci_method,
        key=key,
        keep_replicates=keep_replicates,
        zero_var=None if zero_stats is None else zero_stats[0],
    )
    # Li et al. (2010) attach a precondition to every index this fit reports:
    # the per-term S values must sum to about 1 (their Eq. 24). The shortfall
    # is variance the decomposition did not capture, and Sa, Sb, S and ST all
    # inherit it. The check lives here, in the public wrapper, so that Shapley
    # routing through the core stays quiet and one analyze call speaks once.
    warn_variance_fit(
        "jaxgsa.hdmr",
        ctx.xp.sum(ctx.xp.asarray(result.S), axis=-1),
        quantity="result.S.sum()",
        advice_low=(
            "Li et al. (2010, Eq. 24) require the per-term S values to sum to about 1 "
            "before the indices are read. Raise order or n_intervals, or accept that this "
            "model does not decompose into low-order terms."
        ),
        advice_high=(
            "The terms overlap rather than partition the variance, which happens when "
            "the component functions are not orthogonal on this sample. Treat the "
            "per-parameter indices as unreliable and check the fit with result.rmse."
        ),
    )

    if verbose:
        elapsed = _verbose.stop(t0, result.ST)
        _, T, K = ctx.Y3.shape
        notes = [f"order: {order}", f"engine: {engine}"]
        if engine == "jax":
            b, cs = _resolved_widths(
                problem,
                int(X.shape[0]),
                T * K,
                fit_dtype,
                order=order,
                n_intervals=n_intervals,
                batch_size=batch_size,
                slice_chunk_size=slice_chunk_size,
            )
            resolved = "resolved from the memory budget"
            notes = [
                f"order: {order}",
                f"slice_chunk_size: {cs} ({resolved if slice_chunk_size is None else 'user-set'})",
                f"batch_size: {b} ({resolved if batch_size is None else 'user-set'})",
            ]
        _verbose.analysis_summary(
            method="jaxgsa.hdmr.analyze",
            problem=problem,
            n_runs=int(ctx.Y.shape[0]),
            T=T,
            K=K,
            invalid=invalid,
            timings=[("fit + estimator (includes compile on the first call)", elapsed)],
            notes=notes,
            index_name="ST",
            values=result.ST,
            conf=result.ST_conf,
        )
    return result


class _HDMRCore(NamedTuple):
    """One HDMR fit, as arrays, before any result is built.

    The index fields are in canonical ``(T, K, ...)`` layout: the caller
    squeezes them back to its own rank. The emulator fields are still in the
    flat ``(T*K, ...)`` layout the kernel produced, because only a caller
    that wants a surrogate pays for reshaping them.

    Attributes:
        Sa: Structural variance fraction per term, shape ``(T, K, n_terms)``.
        Sb: Correlative variance fraction per term, same shape.
        S: ``Sa + Sb``, same shape.
        ST: SCSA total per parameter, shape ``(T, K, D)``.
        select: F-test significance count per term, shape ``(n_terms,)``.
        rmse: Per-slice in-sample fit RMSE, shape ``(T*K,)``.
        explained_variance: Per-slice ``1 - MSE / Var(Y)``, shape ``(T*K,)``.
        C1: First-order component coefficients, flat slice axis leading.
        C2: Second-order coefficients, or ``None`` below ``order=2``.
        C3: Third-order coefficients, or ``None`` below ``order=3``.
        f0: Grand mean per slice.
        order: The expansion order actually fitted, clamped to ``D``.
        streamed: Whether the sample axis was split into row batches.
        c2: Parameter index pairs, in term order.
        c3: Parameter index triples, in term order.
        layout: Which rank the caller's ``Y`` had, for the squeeze back.
        pair_rel: Worst relative residual of the joint pair CG, or ``None``.
        ridge_loss: Share of ``Var(Y)`` the ridge takes from each term, at
            least, shape ``(T*K, n_terms)``, or ``None`` when not asked for.
    """

    Sa: AnyArray
    Sb: AnyArray
    S: AnyArray
    ST: AnyArray
    select: AnyArray
    rmse: AnyArray
    explained_variance: AnyArray
    C1: AnyArray
    C2: AnyArray | None
    C3: AnyArray | None
    f0: AnyArray
    order: int
    streamed: bool
    c2: tuple[tuple[int, int], ...]
    c3: tuple[tuple[int, int, int], ...]
    layout: YLayout
    pair_rel: AnyArray | None = None
    ridge_loss: AnyArray | None = None


def _hdmr_core(
    problem: Problem,
    X: Array,
    Y: Array,
    *,
    order: int = 2,
    max_iter: int = 100,
    n_intervals: int = 2,
    ridge: float = 1e-6,
    slice_chunk_size: int | None = None,
    batch_size: int | None = None,
    zero_var: Array | None = None,
    check_ridge: bool = False,
) -> _HDMRCore:
    """Fit RS-HDMR and return the arrays, with no result and no diagnostics.

    This is the whole estimator: the CDF transform, the B-spline bases, the
    backfitting solve, the F-test and the ANCOVA split. What it does not do
    is anything that needs the host — no non-finite check, no zero-variance
    warning, no clamp warning, no term labels, no result class. Every branch
    it takes is on a shape or on a Python scalar, so it traces.

    There is one fit path, and it chunks both axes: row batches over the
    sample axis, slice chunks over the output-slice axis. ``batch_size`` and
    ``slice_chunk_size`` size them, and both compose. The old "in-memory"
    fit is now the degenerate corner ``batch_size = N`` and
    ``slice_chunk_size = T*K``, which is what the automatic sizes resolve to
    whenever the whole fit fits the memory budget. Both sizes are Python
    values, so the loop bounds are fixed at trace time and nothing reads a
    sample value on the host. See :mod:`jaxgsa.hdmr._fit`.

    Args:
        problem: Parameter names and distributions.
        X: Input samples, shape ``(N, D)``.
        Y: Model outputs, at any of the three accepted ranks.
        order: Requested maximum expansion order; clamped to ``D``.
        max_iter: Maximum backfitting iterations.
        n_intervals: B-spline intervals per dimension.
        ridge: Tikhonov regularization strength.
        slice_chunk_size: Output slices per vmap batch, or ``None``.
        batch_size: Rows per fit batch, or ``None``.
        zero_var: The zero-variance mask of ``Y.reshape(N, -1)``, if the
            caller has it, or ``None`` to compute it in the fit.
        check_ridge: Also compute ``ridge_loss``.

    Returns:
        The :class:`_HDMRCore` bundle.

    Raises:
        ValueError: If ``N`` is below the fit's floor (see :func:`_min_rows`),
            ``order`` is not 1 or 2 (``order=3`` is refused: see above), ``max_iter``
            or ``n_intervals`` is below 1, ``ridge`` is negative, or a chunk size is
            below 1. All are decided on Python scalars. See
            :func:`_fit_scalar_checks` for why those bounds.
    """
    N, D = X.shape
    if not jnp.issubdtype(Y.dtype, jnp.floating):
        # The fit works on Y - Y[0], which wraps around in an integer dtype.
        Y = Y.astype(jnp.result_type(X, Y, float))
    if order not in (1, 2):
        raise ValueError(f"jaxgsa.hdmr: {_order_message(order)}")
    check_scalars(
        _fit_scalar_checks(max_iter, n_intervals, ridge), method="jaxgsa.hdmr._hdmr_core"
    )
    # Below the 300 rows of `_RELIABLE_ROWS` the fit runs, and `analyze` warns.
    # Below this floor it cannot be computed at all.
    _check_rows(N, D, order, n_intervals)
    # Clamped silently: there is no more expansion order available than there
    # are parameters. `analyze` warns about it; this is the traceable half,
    # and the clamped value comes back on `_HDMRCore.order`.
    order = min(order, D)
    if _fit_dtype(X, Y, order) != jnp.result_type(X, Y):
        fit_f64 = partial(
            _hdmr_core,
            problem,
            order=order,
            max_iter=max_iter,
            n_intervals=n_intervals,
            ridge=ridge,
            slice_chunk_size=slice_chunk_size,
            batch_size=batch_size,
            zero_var=zero_var,
            check_ridge=check_ridge,
        )
        return in_float64(fit_f64, X, Y)
    check_scalars(
        (
            positive_int("slice_chunk_size", slice_chunk_size),
            positive_int("batch_size", batch_size),
        ),
        method="jaxgsa.hdmr._hdmr_core",
    )
    ridge = float(ridge)

    # Build term metadata (cached on host; only computed once per D/order/n_intervals).
    static = _get_hdmr_static_data(D, order, n_intervals)
    c2, c3 = static.c2, static.c3
    n1, n2, n3, n = static.n1, static.n2, static.n3, static.n
    m1, m2, m3 = static.m1, static.m2, static.m3
    beta2_host, beta3_host = static.beta2, static.beta3
    # Transfer index tables to device; empty arrays for inactive orders.
    c2_idx = jnp.asarray(c2, dtype=int) if n2 > 0 else jnp.zeros((0, 2), dtype=int)
    c3_idx = jnp.asarray(c3, dtype=int) if n3 > 0 else jnp.zeros((0, 3), dtype=int)
    beta2 = jnp.asarray(beta2_host, dtype=int)
    beta3 = jnp.asarray(beta3_host, dtype=int)

    # CDF transform: maps each dimension's marginal to U[0,1] so the B-spline
    # basis operates on a uniform domain regardless of the original distribution.
    X_n = cdf_to_unit_interval(X, problem)

    # F critical values at alpha=0.95, computed on the host with SciPy. The
    # cache returns a plain tuple (see _compute_f_crits), so the array
    # conversion happens here, not inside the cached function.
    f_crits = jnp.asarray(_compute_f_crits(0.95, m1, m2, m3, N))

    # Promote Y to canonical (N, T, K) layout; track which dims were singleton
    # so the output arrays can be squeezed back to the user's original shape.
    Y_3d, layout = _prepare_Y(Y)
    _, T, K_out = Y_3d.shape

    total = T * K_out

    # (N, T, K) -> (N, T*K): keep the sample axis leading so row batches are
    # contiguous slices; column t*K + k is output slice (t, k).
    Y_nl = Y_3d.reshape(N, total)
    fit = _fit_hdmr(
        X_n,
        Y_nl,
        n_intervals=n_intervals,
        order=order,
        max_iter=max_iter,
        ridge=ridge,
        f_crits=f_crits,
        c2_idx=c2_idx,
        c3_idx=c3_idx,
        beta2=beta2,
        beta3=beta3,
        n1=n1,
        n2=n2,
        n3=n3,
        n=n,
        m1=m1,
        m2=m2,
        m3=m3,
        batch_size=batch_size,
        slice_chunk_size=slice_chunk_size,
        zero_var=zero_var,
        check_ridge=check_ridge,
    )
    Sa_out, Sb_out, S_out, ST_out, select_sum = _assemble_indices(
        fit.Sa, fit.Sb, fit.S, fit.select, c2_idx, c3_idx, T=T, K=K_out, n=n, n1=n1
    )

    return _HDMRCore(
        Sa=Sa_out,
        Sb=Sb_out,
        S=S_out,
        ST=ST_out,
        select=select_sum,
        rmse=fit.rmse,
        explained_variance=fit.explained_variance,
        C1=fit.C1,
        C2=fit.C2,
        C3=fit.C3,
        f0=fit.f0,
        order=order,
        streamed=fit.streamed,
        c2=tuple(c2),
        c3=tuple(c3),
        layout=layout,
        pair_rel=fit.pair_rel,
        ridge_loss=fit.ridge_loss,
    )


_INDEX_FIELDS = ("Sa", "Sb", "S", "ST")
"""The index arrays an interval is reported for, in ``_HDMRCore`` order."""


def indices(
    problem: Problem,
    X: Array,
    Y: Array,
    *,
    order: int = 2,
    max_iter: int = 100,
    n_intervals: int = 2,
    ridge: float = 1e-6,
    slice_chunk_size: int | None = None,
    batch_size: int | None = None,
) -> HDMRIndices:
    """Compute HDMR indices as plain arrays, with no checks of the data.

    This is the transformable core of :func:`analyze`. It fits the same
    B-spline expansion on the same data and returns the same numbers, but it
    does nothing else: no non-finite check, no zero-variance warning, no
    clamp warning, no SCSA reinterpretation warning, no term labels, no
    F-test counts, no fitted surrogate, no :class:`jaxgsa.hdmr.HDMRResult`,
    and no read of any array value on the host. So it composes with
    ``jax.jit``, ``jax.vmap`` and ``jax.jacfwd``, which :func:`analyze`
    cannot, because a policy decision needs a concrete value and a tracer has
    none.

    Use :func:`analyze` for ordinary analysis. Nothing here checks the
    inputs, so a single NaN reaches the regression and turns every index into
    NaN without a word, and nothing here says that ``ST`` and ``Sa[:D]``
    change meaning under a declared correlation. That reading is in
    :func:`analyze`'s warning and in :class:`jaxgsa.hdmr.HDMRResult`.

    There is one warning, because it needs no array value: an ``order=2`` fit
    that runs in float32 can give clearly wrong indices. It appears once per
    trace. See :func:`warn_float32_pairs`.

    Tier T4 (behavioural contract): the returned arrays must equal the
    corresponding fields of ``analyze``'s result on clean outputs, and the
    function must survive ``jit``, ``vmap`` and ``jit(jacfwd(...))``. Checked
    in ``tests/test_hdmr_gradients.py``.

    Note:
        **Reverse mode does not work, forward mode does.** The backfitting
        solve stops early once the coefficients settle, and it expresses that
        as a ``lax.while_loop``, which JAX cannot differentiate in reverse.
        ``jacfwd`` works and is the right tool anyway here: the Jacobian this
        core has is tall, one row per index against ``N`` outputs. Making
        ``jacrev`` work means replacing the loop with a fixed-trip
        ``lax.scan`` of ``max_iter`` iterations, which costs every fit the
        iterations the early stop currently saves. That is a real trade, not
        an oversight, so it is not made here.

    Args:
        problem: Parameter names and distributions.
        X: Input samples, shape ``(N, D)``.
        Y: Model outputs, shape ``(N,)``, ``(N, K)`` or ``(N, T, K)``, as
            :func:`analyze` accepts them.
        order: Maximum expansion order, clamped to ``D`` silently rather
            than with the warning :func:`analyze` gives.
        max_iter: Maximum backfitting iterations.
        n_intervals: B-spline intervals per dimension.
        ridge: Tikhonov regularization strength.
        slice_chunk_size: Output slices per vmap batch, or ``None``.
        batch_size: Rows per fit batch, or ``None``.

    Returns:
        An :class:`HDMRIndices` ``(Sa, Sb, S, ST)``, at the shapes
        ``analyze`` reports for this ``Y``. ``Sa``/``Sb``/``S`` are per term
        and ``ST`` is per parameter.

    Raises:
        ValueError: If ``N`` is below the fit's floor (see :func:`_min_rows`),
            ``order`` is not 1 or 2 (``order=3`` is refused: see above), ``max_iter``
            or ``n_intervals`` is below 1, ``ridge`` is negative, a chunk size is
            below 1, or ``problem`` has a categorical parameter, whose step
            CDF has no unit-interval image, or a lognormal or Weibull
            parameter, whose open tail biases the fit (see
            :data:`REFUSED_MARGINALS`).
    """
    from jaxgsa.hdmr import _SPEC

    # The same registry gates analyze applies in its preamble. problem is
    # static host-side metadata, so they run at trace time.
    gates(_SPEC, problem, method="jaxgsa.hdmr.indices")
    X = cpu.native(X)
    Y = _validate_output(Y, None, None)
    core = _hdmr_core(
        problem,
        X,
        Y,
        order=order,
        max_iter=max_iter,
        n_intervals=n_intervals,
        ridge=ridge,
        slice_chunk_size=slice_chunk_size,
        batch_size=batch_size,
    )
    warn_float32_pairs("jaxgsa.hdmr.indices", X, Y, order)
    return HDMRIndices(*(core.layout.squeeze(getattr(core, name)) for name in _INDEX_FIELDS))


def _bootstrap_basis(
    problem: Problem,
    X: Array,
    Y: Array,
    *,
    order: int = 2,
    n_intervals: int = 2,
    slice_chunk_size: int | None = None,
    batch_size: int | None = None,
) -> tuple[Array, ...]:
    """The bases a resample can be refitted from, or nothing.

    The defaults are those of :func:`_hdmr_core`.

    Returns:
        ``(B,)``, the bases of the sample, when
        :mod:`jaxgsa.hdmr._resample` serves the fit. Otherwise ``()``:
        each resample is then a fit from the rows, as the point estimate is.
        A caller's own row batch or slice chunk also gives ``()``.
    """
    N, D = X.shape
    L = math.prod(Y.shape[1:])
    if (batch_size or N) < N or (slice_chunk_size or L) < L or X.dtype != Y.dtype:
        return ()
    order = min(order, D)
    if not can_resample(N, D, L, order=order, n_intervals=n_intervals, dtype=Y.dtype):
        return ()
    static = _get_hdmr_static_data(D, order, n_intervals)
    X_n = cdf_to_unit_interval(X, problem)
    c2, beta2 = jnp.asarray(static.c2, dtype=int), jnp.asarray(static.beta2, dtype=int)
    return (build_basis(X_n, c2, beta2, n_intervals=n_intervals),)


def _totals(S: Array, D: int, order: int, n_intervals: int) -> Array:
    """Return ``ST`` from an ``S`` of order 1 or 2, over any leading axes."""
    if order == 1:
        return S
    c2 = jnp.asarray(_get_hdmr_static_data(D, order, n_intervals).c2, dtype=int)
    return _compute_ST(S, c2, jnp.zeros((0, 3), dtype=int), D)


def _hdmr_replicate(
    rows: Array,
    X: Array,
    Y: Array,
    B: Array | None = None,
    *,
    problem: Problem,
    order: int,
    max_iter: int,
    n_intervals: int,
    ridge: float,
    slice_chunk_size: int | None,
    batch_size: int | None,
) -> dict[str, Array]:
    """Refit the expansion on the rows ``rows`` and return the index fields.

    ``B`` holds the bases of :func:`_bootstrap_basis`, if it gave them.
    """
    if B is not None:
        D = X.shape[1]
        Y_3d, _ = _prepare_Y(Y)
        N, T, K = Y_3d.shape
        Sa, Sb, S = (
            a.reshape(T, K, -1)
            for a in (refit_first_order if min(order, D) == 1 else refit)(
                rows,
                B,
                Y_3d.reshape(N, T * K),
                D=D,
                n_intervals=n_intervals,
                max_iter=max_iter,
                ridge=float(ridge),
            )
        )
        return {"Sa": Sa, "Sb": Sb, "S": S, "ST": _totals(S, D, min(order, D), n_intervals)}
    core = _hdmr_core(
        problem,
        X[rows],
        Y[rows],
        order=order,
        max_iter=max_iter,
        n_intervals=n_intervals,
        ridge=ridge,
        slice_chunk_size=slice_chunk_size,
        batch_size=batch_size,
    )
    return {name: getattr(core, name) for name in _INDEX_FIELDS}


_JIT_REPLICATE_SHARE = 16
"""A fit whose working set is at most ``budget / _JIT_REPLICATE_SHARE`` jits its replicates."""


def _jit_replicates(
    N: int,
    D: int,
    L: int,
    *,
    order: int,
    n_intervals: int,
    itemsize: int,
    batch_size: int | None,
    slice_chunk_size: int | None,
) -> bool:
    """Say whether the bootstrap replicates can run as one jitted program.

    Traced as one program, the fit keeps more buffers live than the eager
    fit, because XLA schedules all of its passes together. Its Python row
    and slice loops also unroll, so a streamed fit compiles one copy of
    every pass per row batch. Measured at float64, order 2, the default 2 GiB
    budget:

    * D=10, N=20000 (one row batch): one jitted replicate peaked at 1.7 GB
      RSS, the eager fit at 0.9-1.2 GB.
    * D=3, N=800 at a 32 KiB budget (many row batches): the program took 12 s
      and 1.3 GB to compile, against 0.5 GB for the eager fit.

    The eager host loop costs dispatch time instead, about 5-35 ms per
    replicate, which dominates a small fit (a jitted replicate at D=3,
    N=800 takes about 1 ms). So the jitted path is kept for the fits where
    its extra memory is small next to the budget: one row batch, one slice
    chunk, and a working set within ``1/16`` of the budget.

    Args:
        N: Number of rows.
        D: Number of parameters.
        L: Number of flattened output slices.
        order: Requested expansion order, clamped to ``D`` here.
        n_intervals: B-spline intervals per dimension.
        itemsize: Bytes per element of the fit's dtype.
        batch_size: The caller's rows per batch, or ``None``.
        slice_chunk_size: The caller's slices per chunk, or ``None``.

    Returns:
        ``True`` when the replicates should run in one jitted ``lax.map``.
    """
    if batch_size is not None and batch_size < N:
        return False
    if slice_chunk_size is not None and slice_chunk_size < L:
        return False
    s = _get_hdmr_static_data(D, min(order, D), n_intervals)
    per_row = _fit_bytes_per_row(D, s.m1, s.m2, s.m3, s.n2, s.n3, s.n, L, itemsize)
    # The pair solver's per-lane state, which also caps the slice chunk.
    lane_fixed = 7 * s.n2 * s.m2 * itemsize
    working_set = N * per_row + L * lane_fixed
    return working_set * _JIT_REPLICATE_SHARE <= get_memory_budget()


def _bootstrap_indices(
    problem: Problem,
    X: Array,
    Y: Array,
    key: Array,
    *,
    n_bootstrap: int,
    order: int,
    max_iter: int,
    n_intervals: int,
    ridge: float,
    slice_chunk_size: int | None,
    batch_size: int | None,
) -> dict[str, Array]:
    """Refit the expansion on ``n_bootstrap`` row resamples.

    One replicate is a full refit: the rows are drawn with replacement and
    the expansion is fitted again. The cost is ``n_bootstrap`` fits. An
    order-1 fit, and an order-2 float64 fit that uses the dense pair solve,
    refit from one Gram matrix per resample (:mod:`jaxgsa.hdmr._resample`), in
    one jitted ``lax.map``. The rest of this text is about the other fits.

    How the replicates run depends on the fit's size; the row draws are the
    same either way (see :func:`_jit_replicates`). A small fit runs all
    replicates in one jitted ``lax.map``
    (:func:`~jaxgsa._core.bootstrap.bootstrap_draws`), which is fastest. A
    larger or streamed fit runs as a host loop of eager fits
    (:func:`~jaxgsa._core.bootstrap.bootstrap_draws_host`). Each fit then
    runs pass by pass, as the point estimate does, so the peak is the point
    fit's peak and does not grow with ``n_bootstrap`` or with the number of
    row batches.

    The row draw is shared by every output slice, exactly as the point
    estimate shares one basis across slices.

    Args:
        problem: Parameter names and distributions.
        X: Input samples with invalid rows already removed, shape ``(N, D)``.
        Y: Outputs at the caller's own rank.
        key: A ``jax.random`` key, split once per replicate.
        n_bootstrap: Number of replicates.
        order: Requested maximum expansion order.
        max_iter: Maximum backfitting iterations.
        n_intervals: B-spline intervals per dimension.
        ridge: Tikhonov regularization strength.
        slice_chunk_size: Output slices per vmap batch, or ``None``.
        batch_size: Rows per fit batch, or ``None``.

    Returns:
        One stacked draw array per index field, each with a leading axis of
        length ``n_bootstrap`` followed by the canonical ``(T, K, ...)``
        shape.
    """
    if _fit_dtype(X, Y, order) != jnp.result_type(X, Y):
        draws_f64 = partial(
            _bootstrap_indices,
            problem,
            key=key,
            n_bootstrap=n_bootstrap,
            order=order,
            max_iter=max_iter,
            n_intervals=n_intervals,
            ridge=ridge,
            slice_chunk_size=slice_chunk_size,
            batch_size=batch_size,
        )
        return in_float64(draws_f64, X, Y)
    N, D = X.shape
    L = math.prod(Y.shape[1:])
    itemsize = jnp.dtype(jnp.result_type(X.dtype, Y.dtype, float)).itemsize
    jit_ok = _jit_replicates(
        N,
        D,
        L,
        order=order,
        n_intervals=n_intervals,
        itemsize=itemsize,
        batch_size=batch_size,
        slice_chunk_size=slice_chunk_size,
    )
    basis = _bootstrap_basis(
        problem,
        X,
        Y,
        order=order,
        n_intervals=n_intervals,
        slice_chunk_size=slice_chunk_size,
        batch_size=batch_size,
    )
    static: dict[str, Any] = {
        "problem": problem,
        "order": order,
        "max_iter": max_iter,
        "n_intervals": n_intervals,
        "ridge": ridge,
        "slice_chunk_size": slice_chunk_size,
        "batch_size": batch_size,
    }
    operands, options = (X, Y, *basis), tuple(static.items())
    if not basis and not jit_ok:
        return bootstrap_draws_host(key, n_bootstrap, _hdmr_replicate, operands, static=options)
    size = first_order_bytes(N, D, L, n_intervals, Y.dtype) if min(order, D) == 1 else None
    return bootstrap_draws(
        key,
        n_bootstrap,
        _hdmr_replicate,
        operands,
        static=options,
        bytes_per_task=size if basis else None,
    )


def _analyze_hdmr_core(
    ctx: Context,
    X: Any,
    Y: Any,
    *,
    order: int = 2,
    max_iter: int = 100,
    n_intervals: int = 2,
    ridge: float = 1e-6,
    slice_chunk_size: int | None = None,
    batch_size: int | None = None,
    n_bootstrap: int = 0,
    conf_level: float = 0.95,
    ci_method: Literal["quantile", "gaussian"] = "quantile",
    key: Any = None,
    keep_replicates: bool = False,
    zero_var: Any = None,
) -> HDMRResult:
    """Fit RS-HDMR on an already-canonical Y (no re-validation, no warn).

    Compute sensitivity indices via RS-HDMR with B-spline surrogate modelling.

    Works with any set of (X, Y) pairs. No structured sampling is required, so
    it suits existing datasets and expensive models where Sobol/eFAST sampling
    schemes are unaffordable. B-spline regression decomposes the input-output
    relationship into hierarchical component functions: one per parameter, one
    per parameter pair, and so on. The ANCOVA-based sensitivity indices then
    come from the fitted components. Unlike pure Sobol
    estimators, the ANCOVA split into structural (Sa) and correlative (Sb)
    parts remains meaningful when inputs are correlated.

    Args:
        ctx: What :func:`analyze` settled: the problem, the engine and the
            non-finite report, which goes onto the result.
        X: Input samples, shape ``(N, D)``.
        Y: Model outputs, shape ``(N,)`` / ``(N, K)`` / ``(N, T, K)``. A 2-D
            array is read as ``(N, K)`` unless ``problem.output_names`` has
            exactly one entry. In that case the columns are T timepoints of
            that single output.
        order: Maximum HDMR expansion order (1 or 2), which is the
            largest interaction size modelled. Order 2 (default) captures
            pairwise interactions. Order 3 is refused: its triples were
            fitted one at a time and double-counted variance. Clamped to D
            (with a warning) when D < order.
        max_iter: Maximum backfitting iterations for the first-order terms.
            The default rarely needs raising, because iteration stops early
            once the coefficients stop changing.
        n_intervals: Number of B-spline intervals per dimension (basis size
            ``n_intervals + 3``). Larger values resolve sharper features of
            the component functions. It also multiplies the coefficient count
            (the per-term basis grows as ``(n_intervals+3)^order``) and needs more
            samples to avoid overfitting.
        ridge: Tikhonov regularization strength, relative to the mean diagonal
            of each term's Gram matrix ``B^T B``. It does not depend on ``N``
            or on ``n_intervals``. At ``ridge=0.01``, a direction is shrunk when
            its Gram eigenvalue is below about 1% of a typical column's energy.
            Increase it for noisy Y or small N, which gives smoother and more
            stable components. Decrease it if genuine sharp features are being
            oversmoothed. The second-order blocks are rank-deficient (they are
            orthogonal to the first-order space), so they use at least
            ``sqrt(eps)`` of the working precision whatever you pass. In
            float64 there is one more floor: the ridge of each pair is at
            least ``sqrt(eps)`` times that pair's Gram before the projection.
            This stops round-off from creating pair indices when an input
            does not fill its bounds. It can raise a small ridge: below about
            1.75e-7 at ``n_intervals=2``, and below about 1.2e-6 at
            ``n_intervals=1``, where it also raises the default ridge.
        slice_chunk_size: Maximum number of (T, K) output slices fitted per
            vmap. It caps peak device memory for large T*K, and a smaller
            value trades speed for memory. ``None`` (default) derives the
            chunk size from the active memory budget
            (``jaxgsa.config.set_memory_budget``), because the per-slice
            transient scales with ``batch_size * n_terms``. It composes with
            ``batch_size``: there is one fit path and it honours both.
        batch_size: Rows of ``X``/``Y`` processed per batch during the fit
            (the package-wide ``batch_size`` convention). ``None`` (default)
            derives one from the active memory budget, which resolves to a
            single batch whenever the whole fit fits; an explicit int forces
            that many rows per batch. Row batching is exact: it accumulates
            the same Gram matrices and moments, solves the same regressions
            and runs the same F-test, so results differ only at the level of
            float32 summation order.
        n_bootstrap: Number of row resamples behind the confidence intervals,
            or ``0`` for none. Each one is a full refit; see :func:`analyze`.
        conf_level: Two-sided confidence level for the intervals.
        ci_method: Endpoint rule, ``"quantile"`` or ``"gaussian"``.
        key: A ``jax.random`` key, or a seed for the compiled engine.
            :func:`analyze` has already refused a
            missing one when ``n_bootstrap > 0``.
        keep_replicates: Retain the per-replicate arrays on ``result.ci``.
        zero_var: The zero-variance mask of ``Y.reshape(N, -1)``, if
            :func:`analyze` has already computed it for its warning. The fit
            on all rows reuses it; ``None`` makes the fit compute it. The
            bootstrap refits compute their own.

    Returns:
        HDMRResult with per-term indices Sa, Sb, S, per-parameter ST,
        human-readable term labels, F-test selection counts, the fitted
        surrogate state and its RMSE.

        ``ST`` is the SCSA total: ``ST_i = sum over u containing i of
        (Sa_u + Sb_u)``. Section 2.2.3 of Li et al. (2010) defines it from
        the per-term indices of their Eqs. (19)-(22). It is the same
        convention as SALib's HDMR. With independent inputs the
        correlative shares vanish and it reduces to the ordinary Sobol
        total-order index.

    Warning:
        With correlated inputs, ``ST`` is not a Sobol total-order index. It
        can be negative. It is not bounded in ``[0, 1]``. It does not measure
        the expected reduction of output variance from fixing a parameter. Do
        not use it as a fixing criterion. It is also not comparable with the
        ``ST`` of ``jaxgsa.kucherenko`` or the ``S_TU`` of ``jaxgsa.vkoga``.
        Use one of those when you need a genuine total under dependence.
        ``S1`` is the structural share only, not the Sobol first-order index.
        The per-term ``Sa``, ``Sb`` and ``S`` fields keep their ANCOVA
        meaning. A correlated problem emits one ``JaxgsaWarning`` that says
        this.

    Raises:
        ValueError: If ``N`` is below the fit's floor (see :func:`_min_rows`),
            ``order`` is not 1 or 2 (``order=3`` is refused: see above), an explicit
            ``slice_chunk_size < 1`` or ``batch_size < 1`` is passed, or
            ``problem`` has categorical parameters. The B-spline component
            functions need an orderable axis, which an unordered level code
            does not give. The gate on categorical parameters runs in the
            public :func:`analyze` wrapper.

    Note:
        The fit materializes B-spline basis tensors of roughly
        ``batch_size * (n_intervals+3)^2 * n2`` floats at order 2 and
        ``batch_size * (n_intervals+3)^3 * n3`` floats at order 3 (``n2``/``n3`` =
        number of parameter pairs/triples). That footprint is what
        ``batch_size`` bounds; ``slice_chunk_size`` bounds the per-slice
        statistics transient, ``batch_size * slice_chunk_size * n_terms``.
        Both default to the whole axis when the memory budget allows it.
    """
    problem, rust = ctx.problem, ctx.rust
    check_ridge = ridge > DEFAULT_RIDGE
    fit_options: dict[str, Any] = {
        "order": order,
        "max_iter": max_iter,
        "n_intervals": n_intervals,
        "ridge": ridge,
    }
    chunks = {"slice_chunk_size": slice_chunk_size, "batch_size": batch_size}
    if rust is None:
        core = _hdmr_core(
            problem, X, Y, **fit_options, **chunks, zero_var=zero_var, check_ridge=check_ridge
        )
    else:
        from jaxgsa.hdmr import _compiled

        Y_3d = Y.reshape(ctx.Y3.shape)
        B = _compiled.bases(rust, problem, X, order=order, n_intervals=n_intervals)
        core = _compiled.fit(
            rust,
            problem,
            X,
            Y_3d,
            B,
            layout=ctx.layout,
            zero_var=zero_var,
            check_ridge=check_ridge,
            **fit_options,
        )
    if core.order < order:
        # This runs inside _analyze_hdmr_core, one call below the public
        # analyze() the user actually called, so it needs stacklevel=3 (one
        # more than a warning raised directly in analyze()'s own body) to
        # report the user's line instead of the internal call site.
        warnings.warn(
            f"jaxgsa.hdmr: order clamped to {core.order} (need D >= order, got D={X.shape[1]})",
            stacklevel=3,
            category=JaxgsaWarning,
        )
    if (msg := pair_solve_warning(core.pair_rel, max_iter)) is not None:
        warnings.warn(msg, stacklevel=3, category=JaxgsaWarning)
    layout = core.layout
    T, K_out = core.Sa.shape[:2]
    term_labels = _build_term_labels(problem, tuple(range(problem.n_params)), core.c2, core.c3)
    if (msg := ridge_loss_warning(core.ridge_loss, ridge, term_labels)) is not None:
        # Shapley and irregular outputs also come through here, so count the frames.
        warnings.warn(msg, stacklevel=_user_stacklevel() - 1, category=JaxgsaWarning)

    def flat_field(value: Any) -> Any:
        """Give a field of one value per output slice the caller's layout."""
        if value is None:
            return None
        return to_device(_reshape_emulator_value(value, T, K_out, layout))

    # Bundle all fitted state needed to reconstruct predictions at new points.
    fit_state: _HDMRFit = {
        "C1": flat_field(core.C1),
        "C2": flat_field(core.C2),
        "C3": flat_field(core.C3),
        "f0": flat_field(core.f0),
        "n_intervals": n_intervals,
        "order": core.order,
    }

    conf: dict[str, Array | None] = {f"{name}_conf": None for name in _INDEX_FIELDS}
    ci: CIInfo | None = None
    if n_bootstrap > 0:
        assert key is not None  # checked in analyze, before the fit ran
        if rust is None:
            draws = _bootstrap_indices(
                problem, X, Y, key, n_bootstrap=n_bootstrap, **fit_options, **chunks
            )
        else:
            draws = _compiled.bootstrap_indices(
                rust, key, n_bootstrap, problem, X, Y_3d, B, zero_var=zero_var, **fit_options
            )
        # Squeeze before calling interval(): it reads no shape of its own,
        # so points and draws must already be at the layout the result
        # reports (the leading replicate axis on draws survives the
        # squeeze, which addresses the T/K axes from the end).
        points = {name: layout.squeeze(getattr(core, name)) for name in _INDEX_FIELDS}
        draws_sq = {name: layout.squeeze(draw) for name, draw in draws.items()}
        field_conf, ci = ctx.interval(
            points,
            draws_sq,
            level=conf_level,
            method=ci_method,
            n_bootstrap=n_bootstrap,
            keep_replicates=keep_replicates,
            shift_draws=True,
        )
        ctx.report_dropped_draws(
            draws_sq, n_bootstrap, method=_METHOD_ALIAS.get() or "jaxgsa.hdmr.analyze"
        )
        conf = {f"{name}_conf": to_device(field_conf[name]) for name in _INDEX_FIELDS}

    Sa_out, Sb_out, S_out, ST_out = (
        to_device(layout.squeeze(a)) for a in (core.Sa, core.Sb, core.S, core.ST)
    )

    return HDMRResult(
        Sa=Sa_out,
        Sb=Sb_out,
        S=S_out,
        ST=ST_out,
        problem=problem,
        terms=term_labels,
        invalid=ctx.invalid,
        _fit=fit_state,
        select=to_device(core.select),
        rmse=flat_field(core.rmse),
        cv_rmse=None,
        explained_variance=flat_field(core.explained_variance),
        streamed=core.streamed,
        order=core.order,
        _c2=core.c2,
        _c3=core.c3,
        Sa_conf=conf["Sa_conf"],
        Sb_conf=conf["Sb_conf"],
        S_conf=conf["S_conf"],
        ST_conf=conf["ST_conf"],
        ci=ci,
        engine=ctx.engine,
    )


def _emulator_contract(B: Array, C: Array) -> Array:
    """Contract basis B (N, m, j) with coefficients C, summing over terms.

    Dispatches on C.ndim to handle scalar (m, j), multi-output (K, m, j),
    and time-series (T, K, m, j) coefficient layouts.
    """
    # Dispatch on C.ndim to handle different output layouts:
    #   2D (m, j):      scalar output   -> einsum("rmj,mj->rj")   -> sum over j terms
    #   3D (K, m, j):   multi-output    -> einsum("rmj,kmj->rkj") -> sum over j terms
    #   4D (T, K, m, j): time-series    -> einsum("rmj,tkmj->rtkj") -> sum over j terms
    if C.ndim == 2:
        return jnp.sum(jnp.einsum("rmj,mj->rj", B, C), axis=1)
    if C.ndim == 3:
        return jnp.sum(jnp.einsum("rmj,kmj->rkj", B, C), axis=2)
    return jnp.sum(jnp.einsum("rmj,tkmj->rtkj", B, C), axis=3)


def _hdmr_predict_plan(result: HDMRResult, X_new: Array) -> _PredictPlan:
    """Build the prediction plan behind :meth:`HDMRResult.predict`.

    Applies the same CDF -> [0,1] transform used during fitting to the
    (already validated) inputs. It then packages the per-row transient cost
    together with a kernel that reconstructs ``f0 + sum of component
    functions``. The shared template in
    :class:`jaxgsa._core.surrogate.SurrogateResult` runs that kernel in row
    batches sized against a transient-memory budget. The fit runs on the
    output scale the caller passed in, so predictions land on that scale with
    no inverse transform.

    Note: The kernel is not JIT-compatible because ``HDMRResult`` is not a
    registered JAX pytree type.

    Raises:
        ValueError: If ``result`` carries no fitted surrogate state.
    """
    em = result._fit
    if em is None:
        raise ValueError(
            "jaxgsa.hdmr: HDMRResult carries no fitted surrogate state; "
            "obtain results from jaxgsa.hdmr.analyze()"
        )

    order = em["order"]
    C1 = em["C1"]
    f0 = em["f0"]

    # Apply the same CDF -> [0,1] transform used during fitting.
    X_n = cdf_to_unit_interval(X_new, result.problem)

    # Hoist the static basis index tables out of the per-batch path. Each
    # higher_orders entry is (basis builder, term index table, tensor-product
    # index table, coefficients) for one interaction order. The loop also
    # tracks the transient footprint per prediction row: each basis tensor,
    # its build temporaries (2 gathered factors for B2, 3 for B3), and the
    # pre-sum einsum intermediate of _emulator_contract, (slices, n_terms).
    m1 = C1.shape[-2]
    D = C1.shape[-1]
    slices = math.prod(C1.shape[:-2])
    higher_orders: list[tuple[Callable[[Array, Array, Array], Array], Array, Array, Array]] = []
    elems_per_row = m1 * D + slices * D
    if order >= 2:
        static = _get_hdmr_static_data(result.problem.n_params, order, em["n_intervals"])
        beta2_host, beta3_host = static.beta2, static.beta3
        C2 = em["C2"]
        if C2 is not None:
            c2 = jnp.asarray(result._c2, dtype=int)
            higher_orders.append((_build_B2, c2, jnp.asarray(beta2_host, dtype=int), C2))
            elems_per_row += (3 * m1**2 + slices) * len(result._c2)
        C3 = em["C3"]
        if order >= 3 and C3 is not None:
            c3 = jnp.asarray(result._c3, dtype=int)
            higher_orders.append((_build_B3, c3, jnp.asarray(beta3_host, dtype=int), C3))
            elems_per_row += (4 * m1**3 + slices) * len(result._c3)

    def _predict(X_chunk: Array) -> Array:
        # Reconstruct prediction as f0 + sum of component functions.
        # Start with first-order: sum_j B1_j @ C1_j.
        B1 = _build_B1(X_chunk, em["n_intervals"])  # (batch, m1, D)
        Y_total = _emulator_contract(B1, C1)
        for build, c_idx, beta, C in higher_orders:
            Y_total = Y_total + _emulator_contract(build(B1, c_idx, beta), C)
        # Add the grand mean to recover the full surrogate prediction. It is
        # elementwise per row, so doing it per batch matches single-shot.
        return Y_total + f0

    return _PredictPlan(X=X_n, bytes_per_row=X_n.dtype.itemsize * elems_per_row, kernel=_predict)
