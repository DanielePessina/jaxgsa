"""Fit-quality warnings shared by the surrogate-backed methods.

Every index a surrogate method reports is read off the fitted surrogate, so a
surrogate that does not represent the model returns indices that are exactly
right about the wrong function. Nothing in the index arrays says so: they carry
the same shapes, the same [0, 1] range and the same plausible ranking either
way. The two diagnostics that do say so are an in-sample variance fraction and
an out-of-sample error, and both live here because ``pce``, ``hdmr`` and the
Shapley effects derived from them read the same numbers on the same scale.

The thresholds are shared for the same reason. One line at "half the output
variance is unaccounted for" means a warning from ``jaxgsa.pce`` and one from
``jaxgsa.hdmr`` report comparable severity.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Callable, Sequence
from functools import partial, wraps
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.warning_types import JaxgsaWarning

# The directory this package's own frames live under. A warning raised with it
# points at the first frame outside jaxgsa, whichever call chain arrived:
# `pce.analyze` called directly, `shapley.analyze` calling it one frame deeper,
# or `result.shapley()` from a fit the caller already holds. A hand-counted
# stacklevel cannot be right for all three at once.
PACKAGE_DIR = str(Path(__file__).resolve().parent.parent) + os.sep


def _on_either(statistic: Callable[..., Any]) -> Callable[..., Any]:
    """Compile a function of the array module and some arrays, or run it on NumPy arrays.

    The JAX engine passes JAX arrays and gets one compiled program. The compiled
    engine passes NumPy arrays only, and then nothing is compiled.
    """
    jitted = jax.jit(partial(statistic, jnp))

    @wraps(statistic)
    def run(*arrays: Any) -> Any:
        if any(isinstance(a, jax.Array) for a in arrays):
            return jitted(*arrays)
        with np.errstate(divide="ignore", invalid="ignore"):
            return statistic(np, *arrays)

    return run


# A surrogate that leaves more than half the output variance unaccounted for.
POORFIT_THRESHOLD = 0.5

# A decomposition that accounts for more variance than the output has. Only
# reachable for a diagnostic that is not a true R-squared: HDMR's per-term sum
# can pass 1 when the terms overlap, while PCE's in-sample fraction cannot.
OVERFIT_THRESHOLD = 1.3

# The out-of-sample twin of POORFIT_THRESHOLD, for a surrogate that reports a
# leave-one-out error.
#
# An in-sample fraction cannot see an overfit: an expansion with as many terms
# as it has rows scores near 1 on the rows it was fitted to, by construction.
# The signal that does move is the leave-one-out error turning back up towards
# the spread of the data itself. Predicting every row by the output mean
# already scores ``cv_rmse == std(Y)``, so a ratio anywhere near 1 says the
# surrogate carries no usable predictive information, whatever its in-sample
# fit looks like.
#
# The line sits where the leave-one-out R-squared falls to POORFIT_THRESHOLD,
# that is ``1 - ratio**2 < 0.5``. Both warnings then fire at "half the variance
# is unaccounted for" and only the sample they measure on differs. Measured
# cases sit well clear of it on both sides: an order-5 PCE on 64 Ishigami rows
# (fit_ratio=0.9) gives cv_rmse 9.59 against std(Y) 3.59, a ratio of 2.67,
# while its in-sample fraction reads 0.98 and reports nothing wrong at all. An
# order-8 fit on 2000 rows gives cv_rmse 0.076 against std(Y) 3.75, a ratio
# of 0.020.
CV_RATIO_THRESHOLD = math.sqrt(1.0 - POORFIT_THRESHOLD)

# Limits on the pivot share of the design, per dtype.
#
# The pivot share of column j is the squared QR pivot ``R[j, j]**2`` over the
# squared norm of the ridge-augmented column: the fraction of the column's
# variance that is left after the columns before it explain it. It is read off
# the QR factor of the fit, which never squares the condition number, so it is
# finite and accurate in float32 down to about 1e-11.
#
# In float64 the share alone cannot prove that the indices are undefined.
# Accurate high-order Hermite fits and exactly dependent designs give
# shares in overlapping ranges, so no fixed limit separates them. Order 20 on
# two Gaussian inputs gives 1.7e-9 and exact indices, while a three-level
# input on 2000 rows gives 1.7e-10 and a two-level input 1e-11. The ridge
# floors the share of any singular design near ``ridge / |column|**2``. The
# provable cases, a constant input, two identical inputs and a linear
# combination of inputs, are read off the inputs instead
# (:func:`check_degenerate_inputs`). The share only warns. An input that
# copies another up to 1e-3 noise gives about 3e-10 on 2000 rows, and its
# copy then gets a total index of 0.08 instead of 0. In float64 the share
# only warns.
ILL_CONDITIONED_PIVOT_THRESHOLD = 1e-9

# float32 raises below this share, as in 1.1.2. Rounding in float32 is far
# larger than in float64, so a share this small cannot be told from a
# singular design. Measured on Gaussian inputs, N=6000: share 1.3e-8 gives a
# total index off by 2e-3, and share 1.8e-9 off by 0.05.
SINGULAR_PIVOT_THRESHOLD_F32 = 1e-5

# float32 needs a higher line for a warning. The leave-one-out error divides
# a residual by ``1 - h``, where ``h`` is the leverage of the row. A design
# with a small pivot share gives rows with ``h`` near 1, so ``1 - h`` is
# mostly rounding noise in float32. Measured on Gaussian inputs, N=6000, the
# float32 ``cv_rmse`` against float64: share 3.3e-3 agrees to 1%, share 7.7e-4
# is off by 3%, share 9.8e-5 is off by a factor 45 (0.23 against 0.005), and
# share 1.6e-6 by a factor 2000. The indices stay exact far longer (to 1e-5 at
# a share of 1.4e-7), so the warning is about ``cv_rmse`` first. It fires
# below 1e-4. float64 never reaches the line before it reaches the one above.
AMBIGUOUS_PIVOT_THRESHOLD_F32 = 1e-4

# Limit on how far the total indices may move when the ridge is doubled
# (float64 only; see jaxgsa.pce._engine.ridge_sensitivity).
#
# When the inputs do not fill their declared bounds, a small direction of the
# data is large on the declared domain, where the indices are read, and a
# ridge that shrinks it moves them. Measured in float64 on an additive cubic,
# D = 4, N = 4096, inputs on [0, 0.3], order 6: ``ridge=1e-8`` biased ST by
# 0.25, and doubling it moved ST by 5e-2 (3.6e-3 on [0.495, 0.505], order 3).
# With the default ridge, doubling it moves ST by about 1e-7 on accurate
# fits, including an order-20 Hermite fit where the ridge is 1.4e-3 of the
# smallest Gram eigenvalue (a test on that ratio warned there). Float32
# refuses such designs through the pivot share first.
RIDGE_SENSITIVITY_THRESHOLD = 1e-3


def warn_ridge_dominance(
    namespace: str, sensitivity: Array, pivot_share: Array, *, advice: str
) -> None:
    """Warn when the indices depend on the ridge.

    float64 only (see :data:`RIDGE_SENSITIVITY_THRESHOLD`). ``sensitivity`` is
    one fit's :func:`jaxgsa.pce._engine.ridge_sensitivity`, or one value per
    bootstrap replicate; the message then counts the replicates. A fit whose
    pivot share is below :data:`ILL_CONDITIONED_PIVOT_THRESHOLD` is skipped:
    the rank check already warns about it, and its smallest direction is at
    round-off level, where any ridge matters.

    Args:
        namespace: The public function the message speaks for.
        sensitivity: ``max |ST(2 ridge) - ST(ridge)|``, a scalar or shape
            ``(n_bootstrap,)``.
        pivot_share: The pivot share of the same fits, same shape.
        advice: What to do about it. Appended to the message.

    Warns:
        JaxgsaWarning: If a float64 sensitivity is above
            :data:`RIDGE_SENSITIVITY_THRESHOLD`.
    """
    values = np.asarray(sensitivity)
    if values.dtype != np.float64:
        return
    shares = np.asarray(pivot_share)
    bad = (
        np.isfinite(values)
        & (values > RIDGE_SENSITIVITY_THRESHOLD)
        & (shares >= ILL_CONDITIONED_PIVOT_THRESHOLD)
    )
    if not bad.any():
        return
    if values.ndim == 0:
        lead = f"{namespace}: doubling the ridge moves ST by {float(values):.1e}"
    else:
        lead = (
            f"{namespace}: in {int(bad.sum())} of {values.size} bootstrap replicates, "
            f"doubling the ridge moves ST by more than {RIDGE_SENSITIVITY_THRESHOLD:.0e}"
        )
    warnings.warn(
        f"{lead}, so the indices depend on the ridge: it shrinks a direction "
        "the data resolves. This happens when the inputs do not fill their "
        f"declared bounds, or when the ridge is large. {advice}",
        skip_file_prefixes=(PACKAGE_DIR,),
        category=JaxgsaWarning,
    )


# Limit on the residual of an input that is a linear combination of others.
#
# Regress input j, centred and scaled to unit spread, on the inputs before it.
# The residual ``rho_j`` is the part of j they cannot explain: 1 for an
# independent input, 0 for an exact copy. Data that is exactly dependent still
# shows rounding noise. Measured on uniform inputs with N from 500 to 5000 and
# D from 3 to 400, ``rho_j`` stays between 0.14 and 0.3 times
# ``eps * rms_j / std_j`` for float32 data (``c = 1 - a``, ``c = a + b``,
# ``c = 0.3a + 0.7b + 5``, ``c = 1000 + a``), where ``rms_j / std_j`` is the
# column's offset-to-spread ratio. For float64 data the QR in the check
# adds up to 33 eps, so the same ratio reaches 0.33 (``c = 1000 + a``) and
# 0.01 (``c = 1 - a``). An input that copies another with noise of 1e-5 gives
# ``rho`` of 3.4e-5 and with noise of 1e-3 gives 3.4e-3. The limit is 100 times
# ``eps * rms_j / std_j``, capped at 1e-3. That is 4 to 20 times the exact
# cases, and below the noisy copies for float64 data. Float32 data cannot tell
# a noise of 1e-5 or less from rounding, and the pivot share covers it.
LINEAR_DEPENDENCE_FACTOR = 100.0
LINEAR_DEPENDENCE_CAP = 1e-3


@_on_either
def _finite_range(xp: Any, values: Array) -> tuple[Array, Array, Array]:
    """Count the finite entries and find their smallest and largest.

    One compiled program replaces a boolean-mask gather and two reductions,
    each of which would compile on its first eager call. The masked min and
    max return the same elements the gather would have picked.

    Args:
        values: Any array.

    Returns:
        ``(count, lowest, highest)``. The extremes are meaningless when the
        count is zero.
    """
    values = xp.asarray(values)
    ok = xp.isfinite(values)
    lowest = xp.min(xp.where(ok, values, xp.inf))
    highest = xp.max(xp.where(ok, values, -xp.inf))
    return xp.sum(ok), lowest, highest


@_on_either
def _cv_ratio_stats(
    xp: Any, cv_rmse: Array, std_y: Array, explained: Array | None
) -> tuple[Array, Array, Array, Array]:
    """Everything :func:`warn_cv_overfit` reads, from one compiled program.

    Args:
        cv_rmse: Leave-one-out RMSE per output slice.
        std_y: Standard deviation of ``Y`` per output slice.
        explained: The in-sample variance fraction, or ``None``.

    Returns:
        ``(n_finite, worst, n_healthy, lowest_in_sample)``: the count of
        finite ratios, the largest of them, and the count and smallest of the
        finite in-sample fractions (zero and ``inf`` when ``explained`` is
        ``None``).
    """
    ratio = xp.asarray(cv_rmse) / xp.asarray(std_y)
    ok = xp.isfinite(ratio)
    worst = xp.max(xp.where(ok, ratio, -xp.inf))
    if explained is None:
        return xp.sum(ok), worst, xp.zeros((), xp.int32), xp.asarray(xp.inf, ratio.dtype)
    in_sample = xp.asarray(explained)
    healthy = xp.isfinite(in_sample)
    lowest = xp.min(xp.where(healthy, in_sample, xp.inf))
    return xp.sum(ok), worst, xp.sum(healthy), lowest


def warn_variance_fit(
    namespace: str,
    explained: Array | None,
    *,
    quantity: str,
    advice_low: str,
    advice_high: str,
) -> None:
    """Warn when a surrogate's in-sample variance fraction is implausible.

    The check is per output slice, and one warning names the worst slice
    rather than one warning per slice. Slices whose value is not finite (a
    constant output has no variance to divide by) are skipped.

    Args:
        namespace: The public function the warning speaks for, e.g.
            ``"jaxgsa.pce"``. It opens the message.
        explained: The fraction of output variance the fit accounts for, per
            output slice. ``None`` silences the check.
        quantity: What to call that number in the message, as the caller's
            own users would read it, e.g. ``"explained_variance"``.
        advice_low: What to do about a fit that explains too little. Appended
            to the message.
        advice_high: What to do about a fit that accounts for more variance
            than the output has.

    Warns:
        JaxgsaWarning: If the worst slice falls below
            :data:`POORFIT_THRESHOLD` or rises above :data:`OVERFIT_THRESHOLD`.
    """
    if explained is None:
        return
    n_finite, lowest_dev, highest_dev = _finite_range(explained)
    if int(n_finite) == 0:
        return
    lowest = float(lowest_dev)
    highest = float(highest_dev)
    if lowest < POORFIT_THRESHOLD:
        warnings.warn(
            f"{namespace}: {quantity} is {lowest:.2f} on at least one output slice, "
            f"below {POORFIT_THRESHOLD}, so the surrogate leaves more than half of "
            "the output variance unexplained. Every index is computed from the fit, "
            f"so they describe the surrogate rather than your model. {advice_low}",
            skip_file_prefixes=(PACKAGE_DIR,),
            category=JaxgsaWarning,
        )
    elif highest > OVERFIT_THRESHOLD:
        warnings.warn(
            f"{namespace}: {quantity} is {highest:.2f} on at least one output slice, "
            f"above {OVERFIT_THRESHOLD}, so the fitted terms account for more variance "
            f"than the output has. {advice_high}",
            skip_file_prefixes=(PACKAGE_DIR,),
            category=JaxgsaWarning,
        )


def warn_cv_overfit(
    namespace: str,
    cv_rmse: Array | None,
    std_y: Array,
    explained: Array | None = None,
    *,
    advice: str,
) -> None:
    """Warn when a surrogate's leave-one-out error approaches ``std(Y)``.

    This is the out-of-sample half of the pair. :func:`warn_variance_fit`
    catches a surrogate that missed variance on the rows it was fitted to.
    An overfit surrogate passes that check by construction, and only a
    leave-one-out number sees it.

    The check is per output slice, and one warning names the worst slice.
    Slices whose ratio is not finite are skipped.

    Args:
        namespace: The public function the warning speaks for.
        cv_rmse: Cross-validated (leave-one-out) RMSE per output slice, in the units of ``Y``,
            or ``None`` when the fit reported none, which silences the check.
        std_y: Sample standard deviation of ``Y`` per output slice, over the
            rows the surrogate was fitted on. Same shape as ``cv_rmse``.
        explained: The in-sample variance fraction, when the caller has it.
            A fit that already failed :func:`warn_variance_fit` is
            underfitting, and calling it overfit as well would be two
            warnings for one problem and the wrong name for it. A real
            overfit scores near 1 in sample, so this gate costs no
            sensitivity.
        advice: What to do about it. Appended to the message.

    Warns:
        JaxgsaWarning: If the worst slice's ratio passes
            :data:`CV_RATIO_THRESHOLD`.
    """
    if cv_rmse is None:
        return
    n_finite, worst_dev, n_healthy, lowest_dev = _cv_ratio_stats(cv_rmse, std_y, explained)
    if int(n_finite) == 0:
        return
    worst = float(worst_dev)
    if worst <= CV_RATIO_THRESHOLD:
        return
    if explained is not None and int(n_healthy) and float(lowest_dev) < POORFIT_THRESHOLD:
        return
    warnings.warn(
        f"{namespace}: cv_rmse is {worst:.2f} times std(Y) on at least one output "
        "slice, so the surrogate predicts less than half of the output variance out "
        "of sample. A leave-one-out error approaching std(Y) is the signature of an "
        f"overfit, which a high in-sample fit will not show. {advice}",
        skip_file_prefixes=(PACKAGE_DIR,),
        category=JaxgsaWarning,
    )


def warn_gram_rank_replicates(namespace: str, pivot_share: Array, *, advice: str) -> None:
    """Warn when bootstrap resamples fit near-singular designs.

    :func:`check_gram_rank` judges the one fit on the full sample and can
    refuse it. A bootstrap replicate is a fit on repeated rows, which can
    only lose rank, and the replicates run in a loop that cannot stop for one
    bad draw. This counts the replicates with a share below
    :data:`ILL_CONDITIONED_PIVOT_THRESHOLD` (or not finite), in both dtypes,
    and warns once with that count. It does not count the float32 precision
    band that :func:`check_gram_rank` also warns about.

    Args:
        namespace: The public function the message speaks for.
        pivot_share: The pivot share of each replicate, shape
            ``(n_bootstrap,)``.
        advice: What to do about it. Appended to the message.

    Warns:
        JaxgsaWarning: If any replicate share is not finite or is below
            :data:`ILL_CONDITIONED_PIVOT_THRESHOLD`.
    """
    shares = np.asarray(pivot_share)
    limit = ILL_CONDITIONED_PIVOT_THRESHOLD
    n_bad = int(np.sum(~np.isfinite(shares) | (shares < limit)))
    if n_bad:
        warnings.warn(
            f"{namespace}: {n_bad} of {shares.size} bootstrap replicates fitted a "
            "near-singular design: one basis column has less than "
            f"{limit:.0e} of its variance left after the earlier columns explain "
            "it. The intervals built from these draws may be unreliable. "
            f"{advice}",
            skip_file_prefixes=(PACKAGE_DIR,),
            category=JaxgsaWarning,
        )


@jax.jit
def all_finite(*arrays: Array) -> Array:
    """Say whether every value of every array is finite, in one compiled program."""
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(a)) for a in arrays]))


@_on_either
def _input_fingerprints(xp: Any, X: Array, weights: Array) -> tuple[Array, Array]:
    """Per-column spread and a projection that identical columns share.

    Args:
        X: Inputs, shape ``(N, D)``, of any real, integer or boolean dtype.
        weights: One random weight per row, shape ``(N,)``.

    Returns:
        ``(spread, projection)``, each of shape ``(D,)``. ``spread`` is
        ``max - min`` per column, in floating point. Identical columns get
        equal projections up to the summation order. The projection is
        floating point even for integer ``X``.
    """
    dtype = xp.result_type(X.dtype, xp.float32)
    values = X.astype(dtype)
    spread = xp.max(values, axis=0) - xp.min(values, axis=0)
    return spread, xp.sum(values * weights.astype(dtype)[:, None], axis=0)


def _linear_dependence(X: Array, names: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Find inputs that are linear combinations of the inputs before them.

    Each column is centred and scaled to unit spread, and a QR factorisation
    in float64 on the host reads off how much of column ``j`` the columns
    before it leave unexplained. The rows go through in blocks sized by the
    memory budget, so the cost in memory does not grow with ``N``.

    Args:
        X: Finite inputs, shape ``(N, D)``, no constant column.
        names: Input names, length ``D``.

    Returns:
        ``(name, parents)`` for every input whose residual is below the limit
        (see :data:`LINEAR_DEPENDENCE_FACTOR`). ``parents`` lists the earlier
        inputs with a clear weight in the combination.
    """
    N, D = X.shape
    if D < 2 or N <= D:
        return []
    dtype = np.dtype(X.dtype)
    eps = float(np.finfo(dtype).eps) if np.issubdtype(dtype, np.floating) else 2.0**-52
    # Moments in float64, over blocks of rows.
    block = int(max(D, min(N, get_memory_budget() // (3 * 8 * D))))
    total = np.zeros(D)
    total_sq = np.zeros(D)
    for start in range(0, N, block):
        chunk = np.asarray(X[start : start + block], dtype=np.float64)
        total += chunk.sum(axis=0)
        total_sq += (chunk**2).sum(axis=0)
    mean = total / N
    # A second pass over the centred values: the one-pass variance loses
    # digits when the offset is large.
    var = np.zeros(D)
    for start in range(0, N, block):
        chunk = np.asarray(X[start : start + block], dtype=np.float64) - mean
        var += (chunk**2).sum(axis=0)
    std = np.sqrt(var / N)
    safe = np.where(std > 0, std, 1.0)
    ratio = np.sqrt(total_sq / N) / safe
    # Streamed QR: carry R and fold in one block of rows at a time.
    R = np.zeros((0, D))
    for start in range(0, N, block):
        chunk = (np.asarray(X[start : start + block], dtype=np.float64) - mean) / safe
        R = np.linalg.qr(np.vstack([R, chunk]), mode="r")
    residual = np.abs(np.diag(R)) / math.sqrt(N)
    limit = np.minimum(LINEAR_DEPENDENCE_FACTOR * eps * ratio, LINEAR_DEPENDENCE_CAP)
    found: list[tuple[str, list[str]]] = []
    for j in np.flatnonzero(residual[1:] < limit[1:]) + 1:
        j = int(j)
        # Weights of the earlier columns in the combination, from R. The
        # pivot R[j, j] is tiny, so only the leading block is solved.
        weights = np.linalg.lstsq(R[:j, :j], R[:j, j], rcond=None)[0]
        parents = [names[i] for i in range(j) if abs(weights[i]) > 1e-4]
        found.append((names[j], parents))
    return found


def check_degenerate_inputs(namespace: str, X: Array, names: Sequence[str]) -> None:
    """Refuse constant or duplicated inputs, which a surrogate cannot separate.

    A constant input carries no variance, so the sample says nothing about
    its effect: a polynomial fit cannot estimate its index. Two identical
    inputs cannot be told apart, so the fit can split their effect between
    them in any proportion. Both make the Gram matrix of a polynomial basis
    exactly singular, but the pivot shares cannot prove that in float64. This
    check reads the inputs directly, so both dtypes refuse the same designs.

    An input that is an affine copy of another (``c = 2 * a``, ``c = 1 - a``),
    or a linear combination of several (``c = a + b``), makes the Gram matrix
    singular too. It is refused in the same way when the combination holds
    to within the rounding error of the data's dtype (see
    :data:`LINEAR_DEPENDENCE_FACTOR`). A copy with more noise than that is
    left to the pivot share, which only warns, in both dtypes.

    Args:
        namespace: The public function the message speaks for.
        X: Finite inputs, shape ``(N, D)``.
        names: Input names, length ``D``.

    Raises:
        ValueError: If an input is constant over all rows, two inputs are
            equal in every row, or an input is a linear combination of the
            inputs before it to within rounding error.
    """
    # Drawn with NumPy: a jax.random draw here took 0.1 s to compile.
    weights = np.random.default_rng(0).standard_normal(X.shape[0], np.float32)
    spread_dev, projection_dev = _input_fingerprints(X, weights)
    spread = np.asarray(spread_dev)
    constant = [names[int(j)] for j in np.flatnonzero(spread == 0)]
    if constant:
        raise ValueError(
            f"{namespace}: the input(s) {constant} have the same value in every row. "
            "A constant input has no variance, so the fit cannot estimate its "
            "indices from this sample, and the design is "
            "singular. Remove the input from the problem, or sample it over its "
            "range."
        )
    projection = np.asarray(projection_dev, dtype=np.float64)
    order = np.argsort(projection)
    scale = np.max(np.abs(projection)) if projection.size else 0.0
    duplicates: list[tuple[str, str]] = []
    for a, b in zip(order[:-1], order[1:], strict=True):
        if abs(projection[a] - projection[b]) > 1e-4 * scale:
            continue
        if bool((X[:, a] == X[:, b]).all()):
            first, second = sorted((int(a), int(b)))
            duplicates.append((names[first], names[second]))
    if duplicates:
        raise ValueError(
            f"{namespace}: the inputs {duplicates} are equal in every row. Two "
            "identical inputs cannot be told apart, so the fit cannot estimate "
            "their indices, and the design is singular. Remove "
            "one input of each pair, or sample them independently."
        )
    dependent = _linear_dependence(X, names)
    if dependent:
        described = [f"{name} = linear combination of {parents}" for name, parents in dependent]
        raise ValueError(
            f"{namespace}: the inputs are linearly dependent to within rounding "
            f"error: {'; '.join(described)}. A copy such as c = 2 * a, c = 1 - a "
            "or c = a + b cannot be told apart from its parents, so the fit "
            "cannot estimate their indices, and the design is "
            "singular. Remove the dependent input, or sample the inputs "
            "independently."
        )


def check_gram_rank(namespace: str, pivot_share: Array, *, advice: str) -> None:
    """Refuse or warn on a fit whose design is near singular.

    :func:`check_fit_finite` sees a failed fit only when it turns into NaN.
    This check reads the conditioning directly, from the pivot share of the
    QR factor. The limits depend on the dtype of ``pivot_share``; see
    :data:`ILL_CONDITIONED_PIVOT_THRESHOLD`.

    Args:
        namespace: The public function the message speaks for.
        pivot_share: The output of :func:`jaxgsa.pce._engine.r_pivot_share`.
        advice: What to do about it. Appended to the message.

    Raises:
        ValueError: If ``pivot_share`` is not finite, or in float32 is below
            :data:`SINGULAR_PIVOT_THRESHOLD_F32`.

    Warns:
        JaxgsaWarning: If ``pivot_share`` is below
            :data:`ILL_CONDITIONED_PIVOT_THRESHOLD`, or in float32 below
            :data:`AMBIGUOUS_PIVOT_THRESHOLD_F32`.
    """
    is_f64 = np.asarray(pivot_share).dtype == np.float64
    share = float(pivot_share)
    precision = (
        ""
        if is_f64
        else " float32 rounding may be the cause: enable jax x64 "
        "(jax.config.update('jax_enable_x64', True)) to fit in float64."
    )
    if not math.isfinite(share):
        raise ValueError(
            f"{namespace}: the design is numerically singular: a column of its QR "
            "factor is not finite. The coefficients are not identified, so the "
            f"indices are undefined.{precision} {advice}"
        )
    if not is_f64 and share < SINGULAR_PIVOT_THRESHOLD_F32:
        raise ValueError(
            f"{namespace}: the design is numerically singular in float32: one basis "
            f"column has only {share:.1e} of its variance left after the earlier "
            "columns explain it, below "
            f"{SINGULAR_PIVOT_THRESHOLD_F32:.0e}. The coefficients are not identified, "
            f"so the indices are undefined.{precision} {advice}"
        )
    if share < ILL_CONDITIONED_PIVOT_THRESHOLD:
        warnings.warn(
            f"{namespace}: the design is near singular: one basis column has only "
            f"{share:.1e} of its variance left after the earlier columns explain "
            "it. Near-singular or dependent inputs make the indices unreliable. A "
            f"very high order on Gaussian inputs can also cause this, and its "
            f"indices can still be accurate.{precision} {advice}",
            skip_file_prefixes=(PACKAGE_DIR,),
            category=JaxgsaWarning,
        )
    elif not is_f64 and share < AMBIGUOUS_PIVOT_THRESHOLD_F32:
        warnings.warn(
            f"{namespace}: one basis column has only {share:.1e} of its variance "
            "left after the earlier columns explain it. float32 carries about 7 "
            "digits, and this conditioning costs it several of them. The "
            "leave-one-out error cv_rmse can be wrong by a large factor, and "
            "the indices may be off in the third digit or worse. Enable jax x64 "
            f"(jax.config.update('jax_enable_x64', True)) to fit in float64. {advice}",
            skip_file_prefixes=(PACKAGE_DIR,),
            category=JaxgsaWarning,
        )


@_on_either
def _non_finite_stats(
    xp: Any, coefficients: Array, cv_rmse: Array, rmse: Array, std_y: Array
) -> tuple[Array, Array]:
    """Count the non-finite fit entries that a constant output cannot explain.

    A constant output slice has ``std(Y) == 0`` and legitimately reports
    undefined ratios. A slice with spread has no such excuse, so a non-finite
    leave-one-out or in-sample error there means the fit itself failed.

    Args:
        coefficients: Fitted coefficients, any shape.
        cv_rmse: Leave-one-out RMSE per output slice.
        rmse: In-sample RMSE per output slice, same shape as ``cv_rmse``.
        std_y: Standard deviation of ``Y`` per slice, same shape as
            ``cv_rmse``.

    Returns:
        ``(n_bad_coefficients, n_bad_slices)``.
    """
    spread = xp.asarray(std_y) > 0
    bad_slice = spread & ~(xp.isfinite(cv_rmse) & xp.isfinite(rmse))
    return xp.sum(~xp.isfinite(coefficients)), xp.sum(bad_slice)


def check_fit_finite(
    namespace: str,
    coefficients: Array,
    cv_rmse: Array | None,
    rmse: Array | None,
    std_y: Array,
    *,
    advice: str,
) -> None:
    """Refuse or warn when a fit produced non-finite numbers.

    The other checks in this module skip non-finite entries, because a
    constant output has none to report. That also hides a real failure: when
    the Gram matrix is numerically singular, the Cholesky factor behind the
    leave-one-out error is NaN, the coefficients can overflow, and every
    index read from them is meaningless, yet the arrays keep their shapes.

    Non-finite coefficients make the indices undefined, so the call raises.
    A non-finite error on a slice with spread leaves the indices defined but
    unverified, so the call warns.

    Args:
        namespace: The public function the message speaks for.
        coefficients: Fitted coefficients, any shape.
        cv_rmse: Leave-one-out RMSE per output slice, or ``None`` when the
            fit reported none (the error check is then skipped).
        rmse: In-sample RMSE per output slice, or ``None``.
        std_y: Standard deviation of ``Y`` per output slice.
        advice: What to do about it. Appended to the message.

    Raises:
        ValueError: If any coefficient is not finite.

    Warns:
        JaxgsaWarning: If ``cv_rmse`` or ``rmse`` is not finite on a slice
            whose output is not constant.
    """
    check_errors = cv_rmse is not None and rmse is not None
    n_coef, n_slices = _non_finite_stats(
        coefficients,
        cv_rmse if cv_rmse is not None else np.zeros((), np.float32),
        rmse if rmse is not None else np.zeros((), np.float32),
        std_y if check_errors else np.ones((), np.float32),
    )
    if int(n_coef):
        raise ValueError(
            f"{namespace}: the fitted coefficients are not finite, because the Gram "
            "matrix of the design is numerically singular. The indices are "
            f"undefined. {advice}"
        )
    if check_errors and int(n_slices):
        warnings.warn(
            f"{namespace}: cv_rmse or rmse is not finite on {int(n_slices)} output "
            "slice(s) whose output is not constant. The Gram matrix of the design "
            "is numerically singular, so the leave-one-out factorisation failed. "
            f"The indices are unreliable. {advice}",
            skip_file_prefixes=(PACKAGE_DIR,),
            category=JaxgsaWarning,
        )
