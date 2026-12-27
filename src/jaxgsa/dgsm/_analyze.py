"""DGSM analysis: compute derivative-based sensitivity measures and bounds.

Computes the DGSM moments (nu, mu) from a JAX-differentiable function
via autodiff — forward mode when the output slices outnumber the inputs,
reverse mode otherwise — then derives Poincare upper bounds and
Kucherenko-Song lower bounds on the total Sobol index ST.

References:
    Sobol' & Kucherenko (2009). Math. Comp. Sim. 79:3009-3017.
    Kucherenko & Song (2016). In: Monte Carlo and Quasi-Monte Carlo Methods
        2014 (MCQMC 2014), Springer Proceedings in Mathematics & Statistics
        163, pp. 455-469. doi: 10.1007/978-3-319-33507-0_23.
    Lamboni et al. (2013). Math. Comp. Sim. 87:45-54.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array

from jaxgsa._core import moments as _moments
from jaxgsa._core import verbose as _verbose
from jaxgsa._core.batching import resolve_batch_size
from jaxgsa._core.engines import ENGINE_NAMES, load_engine
from jaxgsa._core.entry import (
    _user_stacklevel,
    bootstrap_checks,
    check_scalars,
    gates,
    one_of,
    positive_int,
    prepare,
    require,
    validate_inputs,
)
from jaxgsa._core.host import host_array, on_sample, over_resamples, resolve_key
from jaxgsa._core.invalid import InvalidUnit, OnInvalid, resolve_policy
from jaxgsa._core.irregular import _is_irregular_y
from jaxgsa._core.result import CIInfo
from jaxgsa._core.validation import (
    _prepare_Y,
    _validate_output,
    _warn_zero_variance_slices,
    _zero_variance_stats_of,
    to_device,
)
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.dgsm import _compiled
from jaxgsa.dgsm._core import (
    _CANCELLED_FRACTION,
    _jac_bytes_per_row,
    bounds_from_moments,
    draw_counts,
    exact_variances,
    jac_batches,
    jacobian_mode,
    jacobian_sums,
    moment_sums,
    promote_jac,
    promote_moments,
    resample_moment_sums,
    slice_count,
)
from jaxgsa.dgsm._result import DGSMResult
from jaxgsa.problem import GaussianSpec, InputSpec, Problem

# Both bounds divide by Var(Y), so a single surviving row leaves nothing to
# divide by. Two is the fewest rows that still define a variance.
_MIN_KEPT = 2

# What the report calls the two arrays it checked. DGSM puts the model
# output and its derivative into one slot, because on the autodiff path the
# derivative is model output too. Saying "Y" alone would send a reader to an
# output array that is finite everywhere.
_SOURCE_NAMES = ("X", "Y or its derivative")

_METHOD = "jaxgsa.dgsm.analyze"

# The fields a bootstrap reports an interval for. ``variance`` is left out on
# purpose: it is the denominator of both bounds, a property of the output
# sample rather than a sensitivity measure, and its uncertainty is already
# carried inside the two bound intervals.
_INTERVAL_FIELDS = ("nu", "mu", "upper_bound", "lower_bound")

# How many offending parameter names the lower-bound warning prints before it
# stops and counts the rest. A 50-parameter uniform problem must not paste 50
# names into one warning line.
_MAX_NAMED = 8


def _meets_lower_bound_condition(spec: InputSpec) -> bool:
    """Report whether a marginal satisfies the Kucherenko-Song condition.

    ``lower_bound`` is ``Var(x_i) * mu_i^2 / Var(Y)``. Kucherenko & Song
    (2016), Theorem 6 (Section 4.1, eq. 31), prove it is a lower bound on
    ``ST_i`` through Stein's identity ``Cov(f, x_i) = E[tau(x_i) * df/dx_i]``.
    The kernel ``tau`` is the constant ``Var(x_i)`` only for an untruncated
    Gaussian. Truncating the
    Gaussian bends ``tau`` back to zero at each finite edge, so a truncated
    marginal fails the condition just as a uniform one does.

    Args:
        spec: Marginal spec of one parameter.

    Returns:
        True only for an untruncated Gaussian marginal.
    """
    return isinstance(spec, GaussianSpec) and spec.low is None and spec.high is None


def _warn_lower_bound_condition(problem: Problem) -> None:
    """Warn once when ``lower_bound`` is reported outside its proven case.

    The docstrings state the condition, but a result object read on its own
    carries no docstring, and the uniform marginal — the common case — is
    exactly where the number can mislead. So ``analyze`` says it at runtime
    too, once per call rather than once per parameter.

    ``upper_bound`` is deliberately left out. Its condition is a
    square-integrable derivative, not the marginal type the lower bound needs.
    With jaxgsa's constants it is proved for uniform and untruncated Gaussian
    marginals; a truncated Gaussian's constant comes from a finite-element
    solve and is not a proven bound.

    Args:
        problem: Problem definition whose marginals are checked.
    """
    offenders = [
        name
        for name, spec in zip(problem.names, problem.input_specs, strict=True)
        if not _meets_lower_bound_condition(spec)
    ]
    if not offenders:
        return
    shown = ", ".join(offenders[:_MAX_NAMED])
    if len(offenders) > _MAX_NAMED:
        shown += f", and {len(offenders) - _MAX_NAMED} more"
    warnings.warn(
        "jaxgsa.dgsm: lower_bound is a valid lower bound on the total Sobol index "
        "only for untruncated Gaussian marginals (Kucherenko & Song 2016, "
        "Theorem 6, Section 4.1, eq. 31). These marginals do not meet that "
        f"condition: {shown}. For them lower_bound is an estimate, not a bound: "
        "it is exact when the response is linear in that input, and it can "
        "exceed the true total index when the response is curved. Confirm "
        "anything that rests on it "
        "with jaxgsa.sobol. upper_bound does not use this condition: it needs "
        "a square-integrable derivative. With jaxgsa's constants it is proved "
        "for uniform and untruncated Gaussian marginals; for a truncated "
        "Gaussian the constant comes from a finite-element solve and is not a "
        "proven bound.",
        stacklevel=3,
        category=JaxgsaWarning,
    )


def _warn_vacuous_upper_bounds(upper: Any, xp: Any) -> None:
    """Warn when the Poincare bound exceeds 1 for every parameter in a slice.

    A total Sobol index is a variance fraction, so it is at most 1 by
    definition. An upper bound above 1 therefore rules nothing out, and a
    slice where every parameter is above 1 rules nothing out at all: the
    bounds cannot rank the parameters and cannot say any of them is
    negligible. That state is common rather than exotic. On Ishigami at
    ``N=1024`` the bounds come out ``[2.35, 7.38, 3.11]``, and raising ``N``
    does not bring them down, because the Poincare constant, not the sample
    size, is what sets the slack.

    The bounds are still correct. They are simply not usable, and the numbers
    alone do not say so.

    Args:
        upper: Poincare upper bounds, shape ``(T, K, D)``.
        xp: The array module of ``upper``.

    Warns:
        JaxgsaWarning: If some output slice has every bound above 1.
    """
    finite = xp.isfinite(upper)
    # Per slice: every parameter finite and above 1. A slice holding a NaN is
    # not evidence either way, so it is not counted.
    vacuous = xp.all(finite & (upper > 1.0), axis=-1)
    if not bool(xp.any(vacuous)):
        return
    worst = float(xp.min(xp.where(vacuous[..., None], upper, xp.inf)))
    warnings.warn(
        "jaxgsa.dgsm: every upper_bound exceeds 1 on at least one output slice "
        f"(the smallest is {worst:.2f}), and a total Sobol index is at most 1 by "
        "definition, so the bound excludes nothing there. The Poincare constant "
        "sets the slack, not the sample size, so more samples will not tighten "
        "it. Screen on nu for parameters that do nothing, and rank the rest with "
        "jaxgsa.sobol.",
        stacklevel=3,
        category=JaxgsaWarning,
    )


def _check_x_is_array(X: object) -> None:
    """Reject a callable passed where the sample matrix belongs.

    Args:
        X: The argument given as the sample matrix.

    Raises:
        TypeError: If ``X`` is callable. Older versions took the model as the
            second positional argument, so this is the likeliest mistake.
    """
    if callable(X):
        raise TypeError("X must be an array; pass the model as fn=...")


def _resolve_call_style(
    fn: Callable | None,
    Y: Array | None,
    dfdx: Array | None,
) -> bool:
    """Pick one calling convention, and reject an ambiguous or incomplete call.

    ``analyze`` accepts two argument groups next to the sample ``X``: ``fn``
    for the autodiff path and ``(Y, dfdx)`` for the pre-computed path. Exactly
    one group must be complete. Resolving this once, before any computation,
    stops an over-specified call from silently dropping an argument.

    Args:
        fn: The model function, or None.
        Y: Pre-computed outputs, or None.
        dfdx: Pre-computed Jacobian, or None.

    Returns:
        True for the autodiff path ``fn``, False for the pre-computed path
        ``(Y, dfdx)``.

    Raises:
        TypeError: If ``Y`` is a callable, which means the model was passed
            in the position of the outputs.
        ValueError: If arguments from both groups are given, if neither group
            is given, or if the pre-computed group is only partly filled.
    """
    if callable(Y):
        raise TypeError(
            "jaxgsa.dgsm: the third argument is Y, the model outputs. Pass the model as fn=..."
        )
    precomputed_given = [name for name, v in (("Y", Y), ("dfdx", dfdx)) if v is not None]

    if fn is not None and precomputed_given:
        raise ValueError(
            f"Provide either fn or (Y, dfdx), not both: got fn from the autodiff "
            f"path and {', '.join(precomputed_given)} from the pre-computed path. "
            f"Drop {', '.join(precomputed_given)} to differentiate the model, or drop "
            "fn to use the values you already have."
        )

    if fn is not None:
        return True

    if precomputed_given:
        if len(precomputed_given) == 2:
            return False
        missing = "dfdx" if Y is not None else "Y"
        raise ValueError(
            f"The pre-computed path needs both Y and dfdx: {precomputed_given[0]} was "
            f"given, {missing} was not."
        )

    raise ValueError("Provide either fn=... or both Y and dfdx")


def _looks_like_missing_axis(exc: BaseException) -> bool:
    """Report whether a trace failure says ``fn`` wanted an axis the row lacks.

    A batch callable fails on a one-row trace in one of two recognisable
    ways: it indexes a sample axis (``x[:, 0]``), which raises an
    ``IndexError`` about too many indices, or it reduces over one
    (``sum(x, axis=1)``), which raises an out-of-bounds-axis error. Both say
    the function wanted a second axis that a ``(D,)`` row does not have, so
    the "wrap the batch model" advice is right for them.

    Everything else stays out. A broadcasting mismatch, for one, is far more
    often an ordinary bug inside the model than a batch-convention error, and
    pointing that caller at a wrapper sends them the wrong way.

    Args:
        exc: The exception raised while tracing ``fn`` on one row.

    Returns:
        True if the failure matches a missing-axis signature.
    """
    message = str(exc).lower()
    if isinstance(exc, IndexError) and "too many indices" in message:
        return True
    return "out of bounds for array of dimension 1" in message


def _check_point_callable(fn: Callable, X: Array) -> int:
    """Reject a batch callable before it reaches the autodiff machinery.

    ``analyze`` differentiates a **one-sample** function: it maps one row of
    shape ``(D,)`` to ``()``, ``(K,)``, or ``(T, K)``. Every other module in
    this package takes the whole ``(N, D)`` matrix, so a batch callable is the
    natural thing to try, and it used to fail with an ``IndexError`` raised
    deep inside ``jax.jacrev``.

    The check uses :func:`jax.eval_shape`, which traces ``fn`` on an abstract
    row and never runs it. An expensive model therefore pays nothing: no
    forward evaluation, and no compilation. ``analyze`` already requires a
    traceable function, because the autodiff has to differentiate it, so the
    check demands nothing the method did not already demand.

    That same trace also answers ``T*K``, the number of output slices the
    autodiff mode is picked from, so the caller reads it off here instead of
    tracing the row a second time through :func:`jaxgsa.dgsm._core.n_output_slices`.

    A trace failure is reported with its original error and the expected
    signature. The "wrap the batch model" advice is added only where it is
    indicated: an output with more than two axes, or a trace failure that
    :func:`_looks_like_missing_axis` recognises. A generic failure gets no
    guess at its cause.

    Args:
        fn: The candidate one-sample function.
        X: The validated sample matrix, shape ``(N, D)``. Only its column
            count and dtype are used.

    Returns:
        ``T*K``, the number of scalar output slices ``fn`` produces.

    Raises:
        ValueError: If ``fn`` cannot be traced on a single row, or if it
            returns an array with more than two axes.
    """
    D = int(X.shape[1])
    row = jax.ShapeDtypeStruct((D,), X.dtype)
    expected = (
        "jaxgsa.dgsm.analyze differentiates a one-sample function: it maps one "
        f"row of shape ({D},) to a scalar (), a (K,) vector, or a (T, K) array."
    )
    wrap_hint = "Wrap a batch model that takes (N, D) as `lambda x: model(x[None, :])[0]`."
    try:
        out = jax.eval_shape(fn, row)
    except Exception as exc:  # noqa: BLE001 - re-raised with the real cause named
        # A trace failure has many causes, and a batch callable is only one of
        # them. Report the real error and state the expected signature, but
        # add the wrapper advice only when the failure actually looks like a
        # missing sample axis. Telling a user whose model has an unrelated
        # internal shape bug to wrap an already-correct function sends them
        # the wrong way.
        advice = f" {wrap_hint}" if _looks_like_missing_axis(exc) else ""
        raise ValueError(
            f"fn could not be evaluated on a single sample row: "
            f"{type(exc).__name__}: {exc}\n{expected}{advice}"
        ) from exc

    for leaf in jax.tree.leaves(out):
        if getattr(leaf, "ndim", 0) > 2:
            # An extra leading axis is what a batch callable returns, so here
            # the wrap hint is indicated.
            raise ValueError(
                f"fn returned an output of shape {tuple(leaf.shape)} for one sample "
                f"row, which has more than two axes. {expected} {wrap_hint}"
            )
    return slice_count(out)


def _finite_flag(row_finite: Array | npt.NDArray[np.bool_]) -> npt.NDArray[np.floating]:
    """Turn a per-row verdict back into a one-column array the check reads.

    This runs only from ``analyze``, which is eager, so converting a JAX
    array to NumPy here reads a value that already exists on the host.

    Args:
        row_finite: True where the row is clean, shape ``(N,)``.

    Returns:
        A ``(N, 1)`` array holding ``0.0`` on the clean rows and ``NaN`` on
        the rest.
    """
    return np.where(np.asarray(row_finite), 0.0, np.nan)[:, None]


def _check_dfdx(dfdx: Any, Y: Any, D: int) -> Any:
    """Check a pre-computed Jacobian against ``Y``, and promote it to 4-D.

    The rules read against the validated ``Y``, so they run after any row
    removal. Every one of them compares shapes, which is why the pure core can
    run them as well.

    Args:
        dfdx: The caller's Jacobian.
        Y: The validated model output, at the caller's own rank.
        D: The problem's parameter count.

    Returns:
        The Jacobian as ``(N, T, K, D)``.

    Raises:
        ValueError: If ``dfdx`` is complex, has the wrong rank, the wrong trailing width,
            or a leading shape that does not mirror ``Y``.
    """
    if jnp.issubdtype(dfdx.dtype, jnp.complexfloating):
        raise ValueError(f"indices are defined for real outputs, got dfdx with dtype {dfdx.dtype}")
    if dfdx.ndim != Y.ndim + 1:
        raise ValueError("dfdx ndim must equal Y.ndim + 1 and end with the derivative axis")
    if dfdx.shape[-1] != D:
        raise ValueError(
            f"dfdx last dimension ({dfdx.shape[-1]}) must match problem.n_params ({D})"
        )
    if dfdx.shape[:-1] != Y.shape:
        raise ValueError(
            f"dfdx shape {dfdx.shape} does not match Y shape {Y.shape} with trailing D={D}"
        )
    return promote_jac(dfdx)


def _check_moment_layout(mu: Array, Y_3d: Array) -> None:
    """Check the moments' slice axes against the canonicalized ``Y``.

    The moments were realigned in lockstep with ``Y``'s canonicalization, so
    their slice axes must already match. A mismatch means ``dfdx`` did not
    mirror ``Y``'s layout: wrong ndim, or a transposed Jacobian that inference
    could not recover.

    Args:
        mu: The mean derivative, shape ``(T, K, D)``.
        Y_3d: The canonicalized output, shape ``(N, T, K)``.

    Raises:
        ValueError: If the two slice shapes disagree.
    """
    if mu.shape[:2] != Y_3d.shape[1:3]:
        raise ValueError(
            f"dfdx ndim/shape is incompatible with Y: derivative slice dims "
            f"{mu.shape[:2]} do not match Y's output dims {Y_3d.shape[1:3]}; "
            "dfdx must mirror Y's layout with one extra trailing (D,) axis"
        )


class DGSMIndices(NamedTuple):
    """The arrays :func:`indices` returns, named like the :class:`DGSMResult` fields.

    Attributes:
        nu: Mean squared partial derivative ``E[(df/dx_i)^2]``.
        mu: Mean signed partial derivative ``E[df/dx_i]``.
        upper_bound: Poincare upper bound on the total Sobol index.
        lower_bound: ``Var(x_i) * mu_i^2 / Var(Y)``, a proven floor on the
            total Sobol index for untruncated Gaussian marginals only.
        variance: Output variance per slice.
    """

    nu: Array
    mu: Array
    upper_bound: Array
    lower_bound: Array
    variance: Array


def indices(
    problem: Problem,
    X: Array,
    Y: Array | None = None,
    *,
    fn: Callable | None = None,
    dfdx: Array | None = None,
    standardize_outputs: bool = False,
    batch_size: int | None = None,
) -> DGSMIndices:
    """Compute the DGSM moments and bounds as plain arrays, with no diagnostics.

    This is the transformable core of :func:`analyze`. It differentiates the
    same model, runs the same estimator on the same data, and returns the same
    numbers, but it does nothing else: no non-finite check, no zero-variance
    warning, no bound-ordering warning, no warning that ``lower_bound`` is
    outside its proven Gaussian case, no :class:`jaxgsa.dgsm.DGSMResult`,
    and no read of any array value on the host. So it composes with
    ``jax.jit``, ``jax.vmap``, ``jax.grad`` and ``jax.jacrev``, which
    :func:`analyze` cannot, because a policy decision needs a concrete value
    and a tracer has none.

    Differentiating a bound with respect to the sample is one line::

        def upper(X):
            return jaxgsa.dgsm.indices(problem, X, fn=fn)[2]

        d_upper = jax.jacrev(upper)(X)

    That nests one differentiation inside another: the Jacobian of ``fn`` is
    itself the thing being differentiated, so the outer pass needs ``fn`` to
    be twice differentiable.

    Use :func:`analyze` for ordinary analysis. Nothing here checks the model
    output or its derivative, so a single NaN silently turns every returned
    number into NaN.

    Tier T4 (behavioural contract): the returned arrays must equal the
    corresponding fields of ``analyze``'s result on clean outputs, and the
    function must survive ``jit``, ``vmap`` and ``jit(jacrev(...))``. Checked
    in ``tests/test_dgsm.py``.

    Args:
        problem: Problem definition with D parameters. Read for the Poincare
            constants and the marginal variances only, and both are static, so
            passing one never turns a marginal parameter into a tracer.
        X: Sample matrix in the problem's physical units, shape ``(N, D)``.
        Y: Forward model outputs for the pre-computed path, shape ``(N,)`` /
            ``(N, K)`` / ``(N, T, K)``.
        fn: JAX-differentiable **one-sample** function, as in :func:`analyze`.
        dfdx: Pre-computed Jacobian mirroring ``Y``'s layout with one extra
            trailing ``(D,)`` axis.
        standardize_outputs: As in :func:`analyze`.
        batch_size: Sample rows per batch on the autodiff path, clamped to
            ``N``, or ``None`` to derive one from the active memory budget,
            as in :func:`analyze`.

    Returns:
        A :class:`DGSMIndices` ``(nu, mu, upper_bound, lower_bound, variance)``.
        The first four have the shapes ``analyze`` reports for them, and
        ``variance`` is the per-slice output variance.

    Raises:
        ValueError: If the calling convention is ambiguous or incomplete, if
            ``fn`` cannot be traced on one sample row, if ``dfdx`` does not
            mirror ``Y``, if ``problem.correlation`` declares a dependence
            structure (both Sobol-index bounds assume independent inputs, so
            they would be silently wrong, exactly as in :func:`analyze`), or
            if ``problem`` has a categorical parameter.
    """
    from jaxgsa.dgsm import _SPEC

    # The same capability gates analyze applies through prepare().
    # problem.dependence is static host-side metadata, so the check
    # runs at trace time and the core still composes with jit/vmap/grad.
    gates(_SPEC, problem, method="jaxgsa.dgsm.indices")
    _check_x_is_array(X)
    use_autodiff = _resolve_call_style(fn, Y, dfdx)
    # A shape check on static metadata, so it stays traceable.
    X = validate_inputs(problem, X)
    D = problem.n_params

    if use_autodiff:
        assert fn is not None  # guaranteed by _resolve_call_style
        n_outputs = _check_point_callable(fn, X)
        sum_jac, sum_jac2, Y_raw, jac_scale = moment_sums(fn, X, batch_size, n_outputs=n_outputs)
        n_rows = X.shape[0]
        mu = promote_moments(sum_jac / n_rows)
        nu = promote_moments(sum_jac2 / n_rows)
        Y_3d, layout = _prepare_Y(_validate_output(Y_raw, None, None))
    else:
        assert Y is not None and dfdx is not None  # guaranteed by _resolve_call_style
        Y_arr = _validate_output(Y, None, None)
        dfdx_arr = _check_dfdx(to_device(dfdx), Y_arr, D)
        jac_scale = _moments.overflow_scale(dfdx_arr)
        dfdx_arr = dfdx_arr * jac_scale
        mu = jnp.mean(dfdx_arr, axis=0)
        nu = jnp.mean(dfdx_arr**2, axis=0)
        Y_3d, layout = _prepare_Y(Y_arr)

    _check_moment_layout(mu, Y_3d)
    # The warning's own constant-slice test, so analyze and indices agree.
    zero_mask, _ = _zero_variance_stats_of(Y_3d)
    y_scale = _moments.overflow_scale(Y_3d)
    nu, mu, upper, lower, variance = bounds_from_moments(
        problem,
        nu=nu,
        mu=mu,
        # Two-pass centring, as in analyze, so the two agree.
        variance=_moments.variance(Y_3d * y_scale, axis=0),
        standardize_outputs=standardize_outputs,
        jac_scale=promote_moments(jac_scale),
        y_scale=y_scale,
        zero_variance=zero_mask.reshape(Y_3d.shape[1:]),
    )
    return DGSMIndices(
        layout.squeeze(nu),
        layout.squeeze(mu),
        layout.squeeze(upper),
        layout.squeeze(lower),
        layout.squeeze(variance, n_trailing=0),
    )


def analyze(
    problem: Problem,
    X: Array,
    Y: Array | None = None,
    *,
    fn: Callable | None = None,
    dfdx: Array | None = None,
    standardize_outputs: bool = False,
    n_bootstrap: int = 0,
    conf_level: float = 0.95,
    ci_method: Literal["quantile", "gaussian"] = "quantile",
    key: Array | int | None = None,
    batch_size: int | None = None,
    on_invalid: OnInvalid = "raise",
    verbose: bool = True,
    keep_replicates: bool = False,
    engine: Literal["jax", "rust"] = "jax",
) -> DGSMResult:
    """Compute DGSM sensitivity indices and Sobol index bounds.

    DGSM ranks inputs by how strongly the output reacts to them on average.
    The measure is ``nu_i = E[(df/dx_i)^2]``, the mean squared partial
    derivative over the input distribution. It is the natural pick when the
    model is JAX-differentiable: one autodiff sweep over an ordinary Monte
    Carlo sample replaces a dedicated Sobol design.

    The moments then convert into two numbers that frame the total Sobol
    index:

    - **Upper bound** (Poincare / Sobol-Kucherenko inequality):
      ``ST_i <= C_i * nu_i / Var(Y)``. ``C_i`` is the Poincare constant of
      input i's marginal distribution, the sharpest factor for which the
      inequality holds (see :mod:`jaxgsa.dgsm._poincare`). It holds for a
      model that is differentiable in ``x_i`` and whose derivative
      ``df/dx_i`` is square-integrable. A model with a jump, such as a
      threshold or a 0/1 flag, does not meet this condition, and the bound
      can fall below ``ST_i``. With jaxgsa's constants it is proved for
      uniform and Gaussian marginals; a truncated Gaussian's ``C_i`` is a
      finite-element value that approximates the constant and is not a proven
      bound. The reported bound uses sample estimates of ``nu_i`` and
      ``Var(Y)``, so an input whose upper bound is near zero, by more than the
      Monte Carlo error, is negligible.
    - **Lower bound**: ``Var(x_i) * mu_i^2 / Var(Y)``, with
      ``mu_i = E[df/dx_i]``, the mean (signed) derivative. Kucherenko &
      Song (2016), Theorem 6 (Section 4.1, eq. 31), prove ``ST_i >=`` this
      expression when input i's marginal is an **untruncated Gaussian**. That
      condition is not decoration: the proof needs Stein's identity, which
      holds with a
      constant kernel only for the Gaussian. On a uniform or truncated
      marginal the expression is exact for a response linear in that input
      and near-exact for a nearly linear one, but a strongly curved response
      can push it above the true ``ST_i``. ``f(p) = 1/p`` on
      ``p ~ U(0.1, 0.4)`` returns 1.29 for the only input of a one-input
      model, whose ``ST`` is 1 by definition.

    So, for a differentiable model, ``upper_bound`` estimates a proved cap
    and, off the Gaussian case, ``lower_bound`` is a guide. Confirm anything
    that rests on the latter with :mod:`jaxgsa.sobol`.
    :class:`jaxgsa.dgsm.DGSMResult` carries the full statement.

    There are two calling conventions, and you must use exactly one of them:

    - **Autodiff path** (primary): pass ``X`` and ``fn=``. JAX differentiates
      the function, and one pass returns both the Jacobian and the forward
      outputs. The autodiff mode is selected from the shapes: ``jax.jacfwd``
      when the output slices outnumber the inputs (``T*K > D``), ``jax.jacrev``
      otherwise. The two modes compute the same Jacobian; only float
      arithmetic order differs.
    - **Pre-computed path**: pass ``X``, ``Y`` and ``dfdx=``. Use it when the model is
      not JAX-differentiable, or when the Jacobian comes from elsewhere.

    ``X`` is always required. ``fn`` together with ``Y`` or ``dfdx``, neither
    convention, or ``Y`` without ``dfdx`` (or the reverse) raises a
    ``ValueError``. Nothing is dropped silently. A callable passed as ``X``
    raises a ``TypeError``.

    ``fn`` takes **one sample**, not a batch. Unlike the other methods in this
    package, which call the model on the whole ``(N, D)`` matrix, ``fn`` maps a
    single row of shape ``(D,)`` to ``()``, ``(K,)``, or ``(T, K)``. Wrap a
    batch model as ``lambda x: model(x[None, :])[0]``.

    Args:
        problem: Problem definition with D parameters.
        X: Sample matrix in the problem's physical units, shape ``(N, D)``.
        Y: Forward model outputs for the pre-computed path, shape ``(N,)`` /
            ``(N, K)`` / ``(N, T, K)``. Irregular outputs are not supported.
        fn: JAX-differentiable **one-sample** function: ``(D,) -> ()``,
            ``(D,) -> (K,)``, or ``(D,) -> (T, K)`` for time-series outputs.
            It is called on one row at a time; ``analyze`` does the batching.
        dfdx: Pre-computed Jacobian, mirroring ``Y``'s layout with one extra
            trailing ``(D,)`` axis: ``(N, D)`` for ``(N,)`` Y, ``(N, K, D)``
            for ``(N, K)``, and ``(N, T, K, D)`` for ``(N, T, K)``.
        standardize_outputs: When ``True``, report ``nu``, ``mu`` and
            ``variance`` for the standardized output ``(Y - mean) / std``, one
            mean and one standard deviation per output slice. DGSM returns
            dimensional quantities: under ``Y -> a*Y + b``, ``mu`` scales
            by ``a`` and ``nu`` by ``a^2``. Dividing them out puts every
            output slice in units of its own standard deviation, so slices of
            different magnitude compare directly. ``upper_bound`` and
            ``lower_bound`` are ratios and do not move. Defaults to
            ``False``, which reports the moments in the output's own units.
        n_bootstrap: Number of bootstrap resamples for confidence intervals.
            ``0`` (default) computes no intervals. The resampling unit is one
            row of the sample. ``nu`` and ``mu`` are plain i.i.d. means
            over rows, so a row bootstrap is exactly the right resample for
            them, and both bounds are the plug-in ratios of those means to
            ``Var(Y)``, recomputed on the same resampled rows. Intervals are
            reported for all four: ``nu``, ``mu``, ``upper_bound`` and
            ``lower_bound``. ``variance`` gets none. It is the denominator, a
            property of the output sample rather than a sensitivity measure,
            and its uncertainty is already inside the two bound intervals.
            The cost is one extra sweep of the Jacobian over the sample, not
            one sweep per replicate: a replicate is a weighted row sum, so
            the resample is a matrix product against the same batches.
        conf_level: Confidence level for the bootstrap intervals.
        ci_method: How the interval endpoints are formed. ``"quantile"``
            (default) reads them off the empirical bootstrap distribution.
            ``"gaussian"`` centres them on the point estimate and takes
            ``+/- z * sd`` of the bootstrap draws, which is smoother for a
            small ``n_bootstrap`` but assumes the draws are normal.
        key: A ``jax.random`` key for the bootstrap resampling. Required when
            ``n_bootstrap > 0``. Pass ``jax.random.key(0)`` if you have an
            integer seed.
        batch_size: Number of N sample rows per batch on the autodiff path,
            clamped to ``N``. The Jacobian accumulates in batches of this
            many samples, which bounds peak memory. None (default) derives a
            width from the active memory budget (see
            ``jaxgsa.config.set_memory_budget``), pricing each row at a few
            Jacobian-sized transients (``T*K*D`` floats per row times a
            small live factor).
        on_invalid: What to do about a sample row that holds a non-finite
            value. ``"raise"`` (default) refuses the sample, ``"drop"``
            removes those rows and analyzes the rest, and ``"propagate"``
            warns and computes anyway. The check covers the **derivative** as
            well as the output, on both calling conventions: a derivative that
            blows up poisons ``nu`` even where the output itself is finite.
            The derivative is checked in the output slot, so the report names
            ``"Y or its derivative"`` for a bad derivative. On the autodiff path ``X`` is
            checked too, and the rows are masked before the batch reduction,
            so ``"drop"`` gives the same moments as re-running on the smaller
            sample. See :mod:`jaxgsa._core.invalid`.
        verbose: If ``True`` (default), print a short summary to stdout: the
            problem and the data, the wall-clock timing, and the top
            parameters by ``nu``. Pass ``False`` for a silent run.
        keep_replicates: Keep the per-resample moments and bounds on
            ``DGSMResult.ci.replicates``. Off by default because they are
            large: ``n_bootstrap`` copies of four index arrays.
        engine: Experimental; this keyword can still change. ``"jax"``
            (default) runs the JAX kernels. ``"rust"`` runs compiled CPU
            kernels. The measures and the bounds agree to rounding. The
            bootstrap of the Rust engine uses another random generator, so the
            same ``key`` gives different draws, and the intervals agree
            statistically, not digit by digit. With ``Y`` and ``dfdx``, the
            whole call runs without JAX. It has no batches, so it refuses
            ``batch_size``. With ``fn``, JAX still computes the outputs and
            the derivatives, ``batch_size`` rows at a time. They are then all
            in memory at once, ``N * T * K * D`` numbers, where ``"jax"`` holds
            one batch. The Rust engine works in float64 for float32 data too.
            :func:`jaxgsa.dgsm.indices` always uses JAX.

    Returns:
        A ``DGSMResult`` with ``nu``, ``mu``, ``upper_bound``, and
        ``lower_bound``, each of shape ``(D,)`` / ``(K, D)`` / ``(T, K, D)``
        mirroring the output layout, plus ``variance``, the optional ``*_conf``
        intervals with the ``ci`` record that describes them, and the
        non-finite report in ``invalid``.

    Raises:
        TypeError: ``X`` is a callable. The model goes in ``fn=...``.
        ImportError: If ``engine`` is ``"rust"`` and this installation
            does not have that engine, or it does not load.
        ValueError: In any of these cases. ``on_invalid`` is not one of the
            four policies, or the non-finite policy refuses the sample.
            ``fn`` was given together with ``Y`` or ``dfdx``. Neither ``fn`` nor
            ``(Y, dfdx)`` was given. Only one of ``Y`` and ``dfdx`` was
            given. ``fn`` takes a batch
            ``(N, D)`` instead of one ``(D,)`` row, or cannot be traced on one
            row. ``dfdx`` has an unexpected shape, or does
            not match ``Y`` or the problem dimension. ``problem.correlation``
            declares a dependence structure, and the Poincare-inequality bounds
            assume independent inputs. ``problem`` has categorical parameters,
            and a derivative along an unordered level code has no meaning.
            ``n_bootstrap`` is negative, ``conf_level`` is not in ``(0, 1)``,
            ``ci_method`` is not ``"quantile"`` or ``"gaussian"``, or
            ``n_bootstrap > 0`` and no ``key`` was given. ``engine`` is not a
            known name, or is ``"rust"`` with ``batch_size`` and no ``fn``.

    Warns:
        JaxgsaWarning: If an output slice has zero variance, which makes both
            bounds for that slice NaN. Under ``on_invalid="skip"`` the bounds
            are still NaN but there is no warning. If some bootstrap draws
            are NaN (a resample whose outputs in a slice are all equal) and
            the interval leaves them out, with the number of such draws,
            under every policy. Also, once per call, if any marginal is
            not an untruncated Gaussian, because ``lower_bound`` is a proven
            bound only there; the warning names the marginals that fail the
            condition. ``upper_bound`` does not depend on this condition.
    """
    key = resolve_key(key, "dgsm", engine)
    _check_x_is_array(X)
    if _is_irregular_y(Y):
        raise NotImplementedError(
            "jaxgsa.dgsm.analyze does not support irregularly sampled outputs yet: "
            "the pre-computed Jacobian path would need a per-channel dfdx. "
            "Analyze with a method that supports ragged Y instead, "
            "or re-grid the outputs to a shared grid first."
        )

    from jaxgsa.dgsm import _SPEC

    # DGSM cannot call the one-shot prepare(), because on the autodiff path
    # the model output is what the preamble would validate and it does not
    # exist yet. It runs the same preamble in its two halves instead. The
    # scalar half settles the policy and batch_size before anything expensive
    # runs — a misspelled on_invalid must not cost a differentiation sweep —
    # and applies the capability gates from the registry record: the
    # Poincare-inequality bound on ST assumes independent inputs, so both
    # calling conventions are refused for a correlated problem.
    checks = (
        positive_int("batch_size", batch_size),
        *bootstrap_checks(n_bootstrap, ci_method, conf_level, key),
        one_of("engine", engine, ENGINE_NAMES),
        require(
            engine == "jax" or batch_size is None or fn is not None,
            f"engine={engine!r} does not support batch_size without fn; it has no batches",
        ),
    )
    unit = _SPEC.invalid_unit
    assert unit is not None  # dgsm declares InvalidUnit.ROW
    policy = resolve_policy(
        on_invalid,
        method=_METHOD,
        unit=unit,
        allow_drop=unit is not InvalidUnit.CURVE,
    )
    check_scalars(checks, _METHOD)
    gates(_SPEC, problem, method=_METHOD)
    if engine != "jax":
        load_engine(_METHOD)  # a missing engine must not cost a differentiation sweep
    # Say once, before the expensive work, that lower_bound is only a proven
    # bound for untruncated Gaussian marginals. The gates above already
    # rejected categorical parameters, so the check only separates untruncated
    # Gaussians from uniform and truncated ones.
    _warn_lower_bound_condition(problem)
    # The clock starts before the model is differentiated or evaluated: on
    # the autodiff path the Jacobian sweep is the expensive work, so it
    # belongs inside the timed span.
    t0 = _verbose.tic()
    D = problem.n_params

    # Resolve the calling convention once, before any computation, so that an
    # over-specified call cannot pick one branch and drop the other group's
    # arguments unchecked.
    use_autodiff = _resolve_call_style(fn, Y, dfdx)
    # X is checked here rather than in the data half on the autodiff path,
    # because the model is about to be differentiated on it.
    if use_autodiff or engine == "jax":
        X = validate_inputs(problem, X)

    n_outputs = 0
    if use_autodiff:
        assert fn is not None  # guaranteed by _resolve_call_style
        # Free shape-only trace: catches a batch (N, D) callable here, instead
        # of as an IndexError from inside the autodiff.
        n_outputs = _check_point_callable(fn, X)
        if engine != "jax":
            # From here on, the call is the one with given derivatives.
            Y, dfdx = _compiled.evaluate(fn, X, batch_size, n_outputs)

    # Whether JAX sums the derivatives batch by batch while it computes them.
    streamed = use_autodiff and engine == "jax"
    if streamed:
        assert fn is not None  # guaranteed by _resolve_call_style
        N = int(X.shape[0])
        # With a bootstrap, the resampling joins the Jacobian sweep itself, so
        # the model is not differentiated a second time. The draw is made for
        # all N rows, which is right unless rows are dropped below.
        full_counts = (
            draw_counts(key, n_bootstrap, N) if n_bootstrap > 0 and key is not None else None
        )
        moments = jacobian_sums(
            fn,
            X,
            batch_size,
            n_outputs=n_outputs,
            counts=full_counts,
            need_kept=policy == "drop",
        )
        # The Jacobian never leaves the device whole, so it reaches the check
        # as a per-row verdict rather than as its own array. The verdict is
        # the same one the batch loop masked with. It rides in as an extra
        # array, which puts it on the model side of the check with Y.
        ctx = prepare(
            _SPEC,
            problem,
            moments.Y,
            X=X,
            on_invalid=on_invalid,
            checks=checks,
            method=_METHOD,
            extra={"derivative": _finite_flag(moments.jac_finite)},
            min_kept=_MIN_KEPT,
            source_names=_SOURCE_NAMES,
            # The bounds need Var(Y) anyway, so DGSM warns with the variance
            # it already has, further down.
            warn_zero_variance=False,
        )
        keep, invalid = ctx.keep, ctx.invalid
        Y_valid = ctx.Y
        if keep.all():
            # No row was removed, so the totals over every row are the ones
            # to divide. Under "propagate" this is the branch that lets the
            # non-finite value through, which is what it is for.
            mu = moments.sum_jac / N
            nu = moments.sum_jac2 / N
        else:
            # The batch loop masked with its own copy of this verdict, built
            # from the same three arrays. If the two ever disagreed, the
            # moments below would come from a different set of rows than the
            # ones the report names. Raised, not asserted: the check is
            # load-bearing and must survive python -O.
            if not np.array_equal(keep, moments.row_ok):
                raise ValueError(
                    "jaxgsa.dgsm.analyze: internal error: the non-finite check kept "
                    f"{int(keep.sum())} rows but the batched moments kept "
                    f"{int(moments.row_ok.sum())}; the reported rows would not be the "
                    "rows the moments were computed from. Please report this bug."
                )
            n_kept = int(keep.sum())
            mu = moments.sum_jac_kept / n_kept
            nu = moments.sum_jac2_kept / n_kept
        mu = promote_moments(mu)
        nu = promote_moments(nu)
        if keep.all():
            jac_scale = promote_moments(moments.jac_scale)  # (T, K, D)
            y_scale = moments.y_scale.reshape(ctx.Y3.shape[1:])  # (T, K)
        else:
            jac_scale = promote_moments(moments.jac_scale_kept)  # (T, K, D)
            y_scale = moments.y_scale_kept.reshape(ctx.Y3.shape[1:])  # (T, K)
    else:
        assert Y is not None and dfdx is not None  # guaranteed by _resolve_call_style
        # Pre-computed path: the caller supplies the Jacobian and the forward
        # outputs directly.
        convert = to_device if engine == "jax" else host_array
        Y = _validate_output(Y, None, None, convert=convert)
        dfdx_arr = convert(dfdx)
        n_x, n_y, n_d = (int(np.shape(a)[0]) if np.ndim(a) else 0 for a in (X, Y, dfdx_arr))
        if not n_x == n_y == n_d:
            raise ValueError(
                f"X has {n_x} rows, Y has {n_y} rows and dfdx has {n_d} rows; "
                "pass one row of Y and one row of dfdx for each row of X"
            )
        # Both arrays are in hand here, so the derivative needs no stand-in:
        # it goes into the check whole, on the model side with Y, and comes
        # back compacted by the same mask.
        ctx = prepare(
            _SPEC,
            problem,
            Y,
            X=X,
            on_invalid=on_invalid,
            checks=checks,
            method=_METHOD,
            extra={"derivative": dfdx_arr},
            n_expected=int(dfdx_arr.shape[0]),
            min_kept=_MIN_KEPT,
            source_names=_SOURCE_NAMES,
            warn_zero_variance=False,
            engine=engine,
        )
        invalid = ctx.invalid
        Y_valid = ctx.Y
        # The mirror rules on dfdx are read against the validated Y, so they
        # come after the data half. Row counts are settled before this point:
        # prepare() was told to expect one Y row per Jacobian row.
        dfdx_arr = _check_dfdx(ctx.extra["derivative"], Y_valid, D)
        if ctx.rust is None:
            # The squares of very large values overflow. For ordinary values both
            # scales are 1. bounds_from_moments scales the results back.
            jac_scale = _moments.overflow_scale(dfdx_arr)  # (T, K, D)
            y_scale = _moments.overflow_scale(ctx.Y3)  # (T, K)
            dfdx_arr = dfdx_arr * jac_scale
            # One vectorized reduction over N covers every (t, k) slice at once.
            mu = jnp.mean(dfdx_arr, axis=0)  # E[df/dx_i], (T, K, D)
            nu = jnp.mean(dfdx_arr**2, axis=0)  # E[(df/dx_i)^2]

    if ctx.rust is not None:
        run = _compiled.kernel(ctx, dfdx_arr, standardize_outputs)
        *found, variance = on_sample(run, len(ctx.Y3))
        points = dict(zip(_INTERVAL_FIELDS, found, strict=True))
        zero_mask = variance.reshape(-1) == 0
    else:
        # Canonicalize Y to (N, T, K), then check the moments line up with it.
        Y_3d = ctx.Y3 * y_scale
        _check_moment_layout(mu, Y_3d)

        # Var(Y) per (t, k) output slice, denominator of both bounds. A constant
        # slice makes both bounds NaN, so say so rather than returning it silently.
        # Two-pass centring: jnp.var centres on the rounded mean, and for a nearly
        # constant slice that mean is off by about the spread, which inflates the
        # variance and pushes the upper bound below ST (float32,
        # Y = 1 + 1e-6 * x1, N = 256: 0.62 against 1.20 on the exact variance).
        # The bootstrap below uses shifted raw moments, and computes the variance
        # again from the rows where they cancel. See jaxgsa._core.moments.
        variance = _moments.variance(Y_3d, axis=0)  # (T, K)
        # One mask feeds both the warning and the bounds, so the slices the
        # warning names are exactly the slices reported as NaN. Y_3d flattens
        # to the same (t, k) column order as Y_valid. bounds_from_moments also
        # gives NaN where this variance is exactly 0, which happens on a slice
        # that varies but whose variance is below the smallest normal float
        # (XLA on CPU flushes it to 0; float32, a standard deviation near
        # 1e-19). The exact scan does not see that slice, so it is added here.
        zero_mask = _zero_variance_stats_of(Y_3d)[0] | (variance.reshape(-1) == 0)
        zero_variance = zero_mask.reshape(Y_3d.shape[1:])
        nu, mu, upper, lower, variance = bounds_from_moments(
            problem,
            nu=nu,
            mu=mu,
            variance=variance,
            standardize_outputs=standardize_outputs,
            jac_scale=jac_scale,
            y_scale=y_scale,
            zero_variance=zero_variance,
        )
        points = {"nu": nu, "mu": mu, "upper_bound": upper, "lower_bound": lower}

    # The mask applies under every policy. The warning follows prepare()'s
    # rule: on_invalid="skip" promises no zero-variance warning.
    if ctx.policy != "skip":
        _warn_zero_variance_slices(
            Y_valid,
            output_names=problem.output_names,
            method=_METHOD,
            stacklevel=_user_stacklevel(),
            zero_stats=(zero_mask, zero_mask.sum()),
        )

    xp, upper, lower = ctx.xp, points["upper_bound"], points["lower_bound"]
    # The upper bound must sit at or above the lower bound. Check it within a
    # numerical tolerance and warn if it does not hold.
    if xp.any(xp.isfinite(upper) & xp.isfinite(lower) & (upper < lower * 0.9)):
        warnings.warn(
            "jaxgsa.dgsm: some upper bounds are below lower bounds, suggesting "
            "insufficient samples or numerical issues",
            stacklevel=2,
            category=JaxgsaWarning,
        )
    _warn_vacuous_upper_bounds(upper, xp)

    draws: dict[str, Any] | None = None
    if n_bootstrap > 0 and ctx.rust is not None:
        *found, _ = over_resamples(ctx.rust, key, n_bootstrap, len(ctx.Y3), run)
        draws = dict(zip(_INTERVAL_FIELDS, found, strict=True))
    elif n_bootstrap > 0:
        assert key is not None  # checked before the point estimate ran
        n_rows = int(Y_3d.shape[0])
        if streamed and keep.all():
            # No row was dropped, so the sweep above already did the work.
            assert moments.resample is not None
            sums = moments.resample
        else:
            counts = draw_counts(key, n_bootstrap, n_rows)
            batches: Iterator[tuple[Array, Array]]
            if streamed:
                assert fn is not None
                # ctx.X is X with the dropped rows already removed, so the
                # resample draws from the same rows the point estimate averaged.
                assert ctx.X is not None  # the autodiff path always passes X to prepare()
                batches = (
                    (jac * moments.jac_scale_kept, y * moments.y_scale_kept)
                    for jac, y, _ in jac_batches(fn, ctx.X, batch_size)
                )
            else:
                batches = _array_batches(dfdx_arr, Y_3d, batch_size)
            sums = resample_moment_sums(batches, counts)
        draws = _bootstrap_draws(
            problem,
            sums=sums,
            Y_3d=Y_3d,
            draw_counts_fn=lambda: draw_counts(key, n_bootstrap, n_rows),
            n_params=D,
            n_bootstrap=n_bootstrap,
            standardize_outputs=standardize_outputs,
            jac_scale=jac_scale,
            y_scale=y_scale,
            zero_variance=zero_variance,
        )

    # Drop the singleton axes the preamble inserted. The leading axis of the
    # draws survives, because the squeeze addresses (T, K) from the end.
    points = {name: ctx.squeeze(value) for name, value in points.items()}
    confs: dict[str, Array | None] = dict.fromkeys(_INTERVAL_FIELDS)
    ci: CIInfo | None = None
    if draws is not None:
        draws = {name: ctx.squeeze(value) for name, value in draws.items()}
        ends, ci = ctx.interval(
            points,
            draws,
            level=conf_level,
            method=ci_method,
            n_bootstrap=n_bootstrap,
            keep_replicates=keep_replicates,
        )
        confs = {name: ctx.to_device(value) for name, value in ends.items()}
        ctx.report_dropped_draws(draws, n_bootstrap)

    result = DGSMResult(
        nu=ctx.to_device(points["nu"]),
        mu=ctx.to_device(points["mu"]),
        upper_bound=ctx.to_device(points["upper_bound"]),
        lower_bound=ctx.to_device(points["lower_bound"]),
        # variance has no trailing parameter axis.
        variance=ctx.to_device(ctx.squeeze(variance, n_trailing=0)),
        problem=problem,
        invalid=invalid,
        nu_conf=confs["nu"],
        mu_conf=confs["mu"],
        upper_bound_conf=confs["upper_bound"],
        lower_bound_conf=confs["lower_bound"],
        ci=ci,
        engine=engine,
    )

    if verbose:
        elapsed = _verbose.stop(t0, result.nu)
        _, T, K = ctx.Y3.shape
        # On the autodiff path the timed span includes the Jacobian sweep;
        # on the pre-computed path only the estimator ran.
        label = (
            "model sweep + estimator (includes compile on the first call)"
            if use_autodiff
            else "estimator (includes compile on the first call)"
        )
        if use_autodiff:
            mode = jacobian_mode(n_inputs=problem.n_params, n_outputs=T * K)
            gradients = f"gradients: {mode}-mode autodiff (T*K={T * K}, D={problem.n_params})"
        else:
            gradients = "gradients: user-supplied dfdx"
        # Same bytes model the batch loops resolve with: cheap arithmetic,
        # reported rather than re-derived by hand.
        origin = "user-set" if batch_size is not None else "resolved from the memory budget"
        if use_autodiff:
            b = resolve_batch_size(
                _jac_bytes_per_row(n_outputs, D, jnp.dtype(X.dtype).itemsize),
                int(X.shape[0]),
                batch_size,
            )
            batching = f"batch_size: {b} ({origin})"
        elif n_bootstrap > 0 and engine == "jax":
            b = resolve_batch_size(
                _jac_bytes_per_row(T * K, D, jnp.dtype(dfdx_arr.dtype).itemsize),
                int(Y_3d.shape[0]),
                batch_size,
            )
            batching = f"batch_size: {b} ({origin})"
        else:
            batching = "batch_size: not used (pre-computed dfdx, no bootstrap)"
        notes = [gradients, batching]
        if engine != "jax":
            notes = [f"engine: {engine}", *(notes if use_autodiff else notes[:1])]
        _verbose.analysis_summary(
            method="jaxgsa.dgsm.analyze",
            problem=problem,
            n_runs=int(ctx.Y.shape[0]),
            T=T,
            K=K,
            invalid=ctx.invalid,
            timings=[(label, elapsed)],
            notes=notes,
            index_name="nu",
            values=result.nu,
            conf=result.nu_conf,
        )
    return result


def _array_batches(
    dfdx: Array,
    Y_3d: Array,
    batch_size: int | None,
) -> Iterator[tuple[Array, Array]]:
    """Walk a pre-computed Jacobian and its output in batches of sample rows.

    The pre-computed path holds both arrays already, so there is nothing to
    differentiate. This only re-uses the batch protocol the autodiff path
    yields, so one resampler serves both conventions.

    Args:
        dfdx: The validated Jacobian, shape ``(N, T, K, D)``.
        Y_3d: The validated output, shape ``(N, T, K)``.
        batch_size: Rows per batch, or ``None`` to derive one from the active
            memory budget with the same Jacobian bytes model the autodiff
            path uses. The Jacobian already exists whole here, and so does the
            bootstrap's ``(B, N)`` count matrix, so the batch width only
            bounds the per-batch float cast of the counts and the squared
            block, but the two calling conventions read one keyword and must give it one meaning.

    Yields:
        ``(jac, Y)`` per batch, in row order.
    """
    N = int(Y_3d.shape[0])
    _, T, K, D = dfdx.shape
    step = resolve_batch_size(
        _jac_bytes_per_row(T * K, D, jnp.dtype(dfdx.dtype).itemsize), N, batch_size
    )
    for start in range(0, N, step):
        end = min(start + step, N)
        yield dfdx[start:end], Y_3d[start:end]


def _bootstrap_draws(
    problem: Problem,
    *,
    sums: tuple[Array, Array, Array, Array],
    Y_3d: Array,
    draw_counts_fn: Callable[[], Array],
    n_params: int,
    n_bootstrap: int,
    standardize_outputs: bool,
    jac_scale: Array,
    y_scale: Array,
    zero_variance: Array | None = None,
) -> dict[str, Array]:
    """Recompute the four reported fields on ``n_bootstrap`` row resamples.

    Rows are drawn with replacement, and every quantity DGSM reports is a
    weighted sum over rows, so the whole bootstrap is one weighted pass over
    the same batches. ``Var(Y)`` is resampled along with the moments, which is
    what makes each bound an honest plug-in ratio rather than a numerator
    interval over a frozen denominator.

    Args:
        problem: Problem definition, for the bound constants.
        sums: The four resampled sums of :func:`resample_moment_sums`, over
            the surviving rows only.
        Y_3d: The outputs of those rows, shape ``(N, T, K)``. ``N`` is also
            the resample size.
        draw_counts_fn: Returns the ``(n_bootstrap, N)`` draw counts behind
            ``sums``. It is called only when a replicate variance has to be
            computed again from the rows.
        n_params: ``D``.
        n_bootstrap: Number of replicates.
        standardize_outputs: As in :func:`analyze`.
        jac_scale: Scale of the derivatives in ``sums``, shape ``(T, K, D)``.
        y_scale: Scale of the outputs in ``sums`` and ``Y_3d``, shape ``(T, K)``.
        zero_variance: ``(T, K)`` mask of the slices the point estimate
            found constant. A constant slice is constant in every resample,
            so its bounds are NaN in every replicate too.

    Returns:
        Mapping from field name to a ``(n_bootstrap, T, K, D)`` array of
        replicate values.
    """
    sum_jac, sum_jac2, sum_y, sum_y2 = sums

    n_rows, T, K = Y_3d.shape
    mu = sum_jac.reshape(n_bootstrap, T, K, n_params) / n_rows
    nu = sum_jac2.reshape(n_bootstrap, T, K, n_params) / n_rows
    mean_y = sum_y.reshape(n_bootstrap, T, K) / n_rows
    # Var(Y) from the two raw moments, because a replicate never materialises
    # the rows it drew. The output sums are of Y minus one constant per slice
    # (see _core._output_shift): the variance does not change, and the
    # subtraction does not cancel to nothing when Y has a large offset. mean_y
    # is the shifted mean and is used only here. Clipped at zero: the
    # raw-moment form can go a rounding step negative on a near-constant
    # slice, and a negative variance would turn into a NaN standard deviation.
    mean_square = sum_y2.reshape(n_bootstrap, T, K) / n_rows
    variance = jnp.maximum(mean_square - mean_y**2, 0.0)
    # The shift is one constant for all replicates. A replicate whose rows all
    # have the same output, or that misses one very large output, lies far from
    # it for its spread. The subtraction then leaves round-off, for example
    # 1e-18 and not 0, and the bounds divide by it. Those variances are
    # computed again from the rows.
    cancelled = variance < _CANCELLED_FRACTION * mean_square
    if zero_variance is not None:
        cancelled = cancelled & ~zero_variance
    if bool(cancelled.any()):
        mask = np.asarray(cancelled).reshape(n_bootstrap, T * K)
        exact = np.array(variance).reshape(n_bootstrap, T * K)
        counts = np.asarray(draw_counts_fn())
        columns = np.asarray(Y_3d).reshape(n_rows, T * K)
        for j in np.flatnonzero(mask.any(axis=0)):
            exact[mask[:, j], j] = exact_variances(counts[mask[:, j]], columns[:, j])
        variance = jnp.asarray(exact.reshape(n_bootstrap, T, K))

    # Every step below broadcasts over the leading replicate axis, so a
    # replicate runs through exactly the arithmetic the point estimate did.
    nu, mu, upper, lower, _ = bounds_from_moments(
        problem,
        nu=nu,
        mu=mu,
        variance=variance,
        standardize_outputs=standardize_outputs,
        jac_scale=jac_scale,
        y_scale=y_scale,
        zero_variance=zero_variance,
    )
    return {"nu": nu, "mu": mu, "upper_bound": upper, "lower_bound": lower}
