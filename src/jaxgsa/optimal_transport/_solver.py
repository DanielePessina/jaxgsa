"""Sinkhorn and Newton solver for entropic optimal transport.

This module implements the standard entropic-regularization scheme for
discrete optimal transport (Cuturi 2013; Peyre & Cuturi 2019,
"Computational Optimal Transport"). The scaling updates run in the log
domain for numerical stability. After a few updates the solve goes on with
damped Newton steps on the dual problem, which need far fewer iterations for a
small epsilon. Both have the same solution.

The ``"multivariate"`` and ``"trajectory"`` modes of
:func:`jaxgsa.optimal_transport.analyze` use this solver to transport the
unconditional output point cloud onto each conditional class. The
``"univariate"`` mode never needs a solver, because 1-D optimal transport
has a closed form through sorted quantiles.

The solver is a pure jit/vmap-compatible function. It never raises on
non-convergence, because exceptions cannot cross a ``lax.while_loop``.
Instead it returns the final marginal residual. The caller can then warn
once per analysis after a single host sync.

Derivatives do not go through the loop. ``jax.lax.custom_root`` keeps the
loop's values and differentiates the fixed point of the scaling update by the
implicit function theorem. Reverse and forward mode both work, and both give
the derivative of the converged solution, not of the iterate where the loop
stopped (Luise et al. 2018; Eisenberger et al. 2022). GMRES solves the
linear system of that derivative. Second derivatives run, but no test
covers them.

References:
    Cuturi (2013). Sinkhorn distances: lightspeed computation of optimal
    transport. NeurIPS 26.

    Peyre & Cuturi (2019). Computational Optimal Transport. Foundations
    and Trends in Machine Learning 11(5-6):355-607.

    Thibault, Chizat, Dossal & Papadakis (2021). Overrelaxed Sinkhorn-Knopp
    algorithm for regularized optimal transport. Algorithms 14(5):143.

    Young (1954). Iterative methods for solving partial difference equations
    of elliptic type. Transactions of the AMS 76(1):92-111.

    Luise, Rudi, Pontil & Ciliberto (2018). Differential properties of
    Sinkhorn approximation for learning with Wasserstein distance. NeurIPS 31.
    arXiv:1805.11897.

    Eisenberger, Toker, Leal-Taixe, Bernard & Cremers (2022). A unified
    framework for implicit Sinkhorn differentiation. CVPR.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.sparse.linalg import gmres
from jax.scipy.special import logsumexp

# Iterations between convergence checks: measuring the marginal residual
# costs as much as one scaling update, so checking every iteration would
# tax the whole loop by ~50%.
_CHECK_EVERY = 10

# Over-relaxation of the scaling updates. After the first check, the plan is held
# for this many updates, and the last ones of them give the rate of convergence
# that sets the relaxation. A window right after a change of the relaxation shows
# a rate that is not settled yet.
_RELAXED_EVERY = 20
_RATE_WINDOW = 8

# Largest relaxation (2 no longer converges). The formula for the relaxation holds
# near the solution, so the larger value needs a residual below _RELAX_NEAR. With
# 1.95 from the start, some solves of 0/1 outputs and tight clusters stalled on an
# early plateau, where the residual hardly falls and the measured rate is near 1.
_RELAX_MAX = 1.95
_RELAX_MAX_FAR = 1.8
_RELAX_NEAR = 1e-3

# The factor that takes the relaxation back towards 1 when the residual grows.
_RELAX_BACK = 0.7

# A check without progress finds more than this fraction of the smallest residual of
# the checks before it.
_STALLED = 0.9

# After this many checks in a row without progress, a residual below this many units
# of machine epsilon is at its rounding floor. One check is not enough: the residual
# of a relaxed solve can rise for a few checks and then fall again.
_FLOOR_CHECKS = 10
_FLOOR_EPS = 100

# Krylov vectors GMRES keeps before it restarts, in the implicit-derivative
# solve.
_GMRES_RESTART = 30

# Scaling updates before the first Newton step. They cost little and bring the
# potential near enough that most Newton steps need no damping.
_WARM_UP = 10

# Damping of the Newton steps: the smallest value above 0, the factor between
# two values, and the value at which a solve gives up.
_DAMPING_MIN = 1e-3
_DAMPING_STEP = 8.0
_DAMPING_MAX = 1e8

# A fall of the dual by less than this many units of machine epsilon, relative to
# its size, counts as rounding.
_DUAL_EPS = 1000

# Newton steps at the target epsilon before the solve restarts from
# 4**_LEVELS times that epsilon.
_DIRECT_STEPS = 30
_LEVELS = 6

# After this many steps the direct attempt ends if the residual is above this
# value, or above this fraction of the residual it started from. It then needs
# more steps than the restart does.
_TRIAL_STEPS = 5
_TRIAL_ERR = 0.3
_TRIAL_FALL = 0.9

# The direct attempt does not end early when fewer iterations than this are left,
# because the restart would not reach the target epsilon.
_RESTART_STEPS = 40

# Steps and tolerance of the solves at a larger epsilon, and steps of the last
# solve at the target epsilon. The tolerance is a fraction of the mass of one
# sample: a looser one is met while the mass of a far outlier is still missing.
_STAGE_STEPS = 30
_STAGE_TOL = 0.3
_LAST_STEPS = 100

# Widest class that starts with Newton steps after the warm-up. One step costs
# about N P^2 / 2 for the Hessian, against 2 N P for a scaling update. So a wider
# class goes on with over-relaxed updates while they converge fast enough. The
# updates are limited by the memory bandwidth and gain little from threads, so
# they do not win earlier: at P = 330 whole calls took twice as long.
_NEWTON_MAX_WIDTH = 1024

# Scaling updates that cost as much as the Newton steps of a wide class, per
# column. On an M1 Pro at P = 1150, one Newton step costs about 40 updates, and
# most solves need 5 to 20 steps.
_NEWTON_COST = 0.5

# Most entries of the (N, P) kernel of such a wide class. Newton steps hold
# several more blocks of that size. Above the limit only scaling updates run.
_NEWTON_MAX_SIZE = 2**24


def _log_kernel(C: Array, epsilon: Array, scale: Array) -> tuple[Array, Array]:
    """Floor the cost normalizer and form the log-kernel.

    Args:
        C: Cost matrix, shape ``(N, P)``.
        epsilon: Entropic regularization strength relative to ``scale``.
        scale: The cost normalizer (scalar).

    Returns:
        ``(scale, log_K)``: the floored normalizer and the ``(N, P)``
        log-kernel ``-C / (scale * epsilon)``.
    """
    dtype = C.dtype
    # Regularization relative to the index's own normalizer, not the cost
    # matrix's per-class maximum: see the docstring of _sinkhorn_w2.
    # The floor keeps scale * epsilon above 0. The factor 2 leaves room for the
    # rounding of the division: a product below tiny counts as 0.
    scale = jnp.maximum(scale, 2.0 * jnp.finfo(dtype).tiny / epsilon)
    # The kernel of the final cost must be rounded like the kernel of the solve,
    # or float32 indices are off by up to 3e-5 next to an outlier. XLA turns two
    # divisions into one in some places only, so this writes one. The barrier
    # stops XLA from merging it with the sum that comes next.
    return scale, jax.lax.optimization_barrier(-C / (scale * epsilon))


def _log_source(C: Array) -> Array:
    """Log weights of the uniform source over the ``N`` rows of ``C``."""
    N = C.shape[0]
    return jnp.full((N,), -jnp.log(N), dtype=C.dtype)


class _Potential(NamedTuple):
    """The target potential of one solve, in two parts.

    The potential is ``base + shift``, with 0 on the padded entries. Next to an
    outlier ``base`` can be near 1e4, and its spacing in float32 is then about
    1e-3. Adding the shift to it would lose the shift, which holds the last
    Newton steps. So the shift is added after ``log_K + base``, whose entries
    that matter are small.

    Attributes:
        base: Potential of the held plan, shape ``(P,)``.
        shift: Log factors on that plan's columns, shape ``(P,)``.
        err: L1 target-marginal violation at exit (scalar).
    """

    base: Array
    shift: Array
    err: Array


def _factor_limit(dtype: jnp.dtype) -> Array:
    """Largest |log factor| allowed on the rows and columns of a held plan.

    Plan entries below the smallest normal float count as 0. A factor below
    its fourth root in size keeps what they would have added below rounding.
    """
    return -0.25 * jnp.log(jnp.finfo(dtype).tiny)


def _loop_potential(
    log_K: Array,
    log_b: Array,
    log_a: Array,
    max_iter: Array,
    tol: Array,
    log_f: Array | None = None,
    patience: float = math.inf,
) -> tuple[Array, Array, Array]:
    """Run the Sinkhorn loop to its stopping rule.

    The potentials are held in the log domain. Between two convergence
    checks, the updates run as matrix-vector products with the plan of the
    last check, as factors ``u`` and ``v`` on its rows and columns. In exact
    arithmetic these are the log-domain updates, without an ``exp`` of the
    ``(N, P)`` kernel in each of them. If a factor leaves the range the
    dtype handles well, those steps run again in the log domain.

    The updates before the first check are plain. The later ones are
    over-relaxed: each moves the potential by ``relax`` times the plain update,
    with ``relax`` between 1 and 2 (Thibault et al. 2021). Near the solution this
    is successive over-relaxation, and Young's formula links its rate to the rate
    ``lam`` of the plain updates: ``(rate + relax - 1)**2 = lam * relax**2 *
    rate``. So each window of updates gives an estimate of ``lam``, and the best
    ``relax`` for it is ``2 / (1 + sqrt(1 - lam))``. The number of updates then
    grows like the square root of what plain updates need.

    Args:
        log_K: Log-kernel, shape ``(N, P)``.
        log_b: Log target weights, shape ``(P,)``, ``-inf`` on padding.
        log_a: Log source weights, shape ``(N,)``.
        max_iter: Iteration cap (scalar).
        tol: Stopping tolerance on the L1 target-marginal violation.
        log_f: Source potential to start from, shape ``(N,)``. ``None``
            starts from 0.
        patience: Stop also when the loop is likely to need more than this
            many iterations in all, or when a check shows little progress.

    Returns:
        ``(g_safe, err, used)``: the target potential with the padded entries
        set to 0, the L1 target-marginal violation at exit, and the number of
        iterations.
    """
    dtype = log_K.dtype
    N = log_K.shape[0]
    log_f = jnp.zeros(N, dtype=dtype) if log_f is None else log_f
    a, b = jnp.exp(log_a), jnp.exp(log_b)
    valid = jnp.isfinite(log_b)
    limit = _factor_limit(dtype)

    def _log_step(log_f: Array) -> tuple[Array, Array]:
        """One iteration in the log domain: the target update, then the source update."""
        # Alternate scaling: after the f-update the source marginal is
        # exact, so convergence is measured on the target side.
        log_g = log_b - logsumexp(log_K + log_f[:, None], axis=0)
        return log_a - logsumexp(log_K + log_g[None, :], axis=1), log_g

    def _plan(log_f: Array, log_g: Array) -> tuple[Array, Array]:
        """The implied plan and the L1 violation of its target marginal."""
        plan = jnp.exp(log_f[:, None] + log_K + log_g[None, :])
        return plan, jnp.abs(plan.sum(axis=0) - b).sum()

    def _body(state: tuple[Array, ...]) -> tuple[Array, ...]:
        log_f, log_g, plan, it, before, _, relax, low, idle = state
        # Measuring the residual of a new plan costs a full (N, P) exponential, so
        # it is done every few iterations and on the final one.
        stop = jnp.where(it < _CHECK_EVERY, _CHECK_EVERY, it + _RELAXED_EVERY)
        stop = jnp.minimum(stop, max_iter)

        def _step(state: tuple[Array, ...]) -> tuple[Array, ...]:
            u, v, errs, k = state
            # The residual of the last pair (u, v) comes with the update. It is
            # not exact, because a relaxed u leaves an error in the source marginal.
            r = u @ plan
            errs = jnp.append(errs[1:], jnp.abs(jnp.where(valid, v * r, 0.0) - b).sum())
            plain = jnp.where(valid, b / jnp.where(valid, r, 1.0), 1.0)
            v = v * (plain / v) ** relax
            u = u * (a / (plan @ v) / u) ** relax
            return u, v, errs, k + 1

        ones = (jnp.ones(N, dtype=dtype), jnp.ones(log_b.shape, dtype=dtype))
        no_errs = jnp.full((_RATE_WINDOW + 1,), jnp.inf, dtype)
        _, v, errs, end = jax.lax.while_loop(
            lambda s: (s[3] < stop) & (s[2][-1] > 0.5 * tol), _step, (*ones, no_errs, it)
        )
        u = a / (plan @ v)
        # Read on the plan the steps used. A new plan is rounded again, and in
        # float32 that alone can keep the residual above tol.
        err_uv = jnp.abs(jnp.where(valid, v * (u @ plan), 0.0) - b).sum()
        log_u, log_v = jnp.log(u), jnp.log(v)
        # False for a NaN too.
        ok = (jnp.abs(log_u).max() < limit) & (jnp.abs(log_v).max() < limit)
        # A while loop and not a cond: under vmap a cond runs both branches.
        log_f, log_g, _ = jax.lax.while_loop(
            lambda s: s[2] < stop,
            lambda s: (*_log_step(s[0]), s[2] + 1),
            (
                jnp.where(ok, log_f + log_u, log_f),
                jnp.where(ok, log_g + log_v, log_g),
                jnp.where(ok, stop, it),
            ),
        )
        plan, err = _plan(log_f, log_g)
        err = jnp.where(ok, err_uv, err)

        rate = (errs[-1] / errs[0]) ** (1.0 / _RATE_WINDOW)
        # 0 for a window that is not full, and for a NaN.
        rate = jnp.where((rate > 0.0) & (rate < 1.0), rate, 0.0)
        lam = jnp.minimum((rate + relax - 1.0) ** 2 / (relax**2 * rate), 1.0)
        top = jnp.where(err < _RELAX_NEAR, _RELAX_MAX, _RELAX_MAX_FAR)
        best = jnp.minimum(2.0 / (1.0 + jnp.sqrt(1.0 - lam)), top)
        # Below relax - 1 the rate says nothing about lam.
        faster = jnp.where((rate > 0.0) & (rate > relax - 1.0), jnp.maximum(relax, best), relax)
        relax = jnp.where(ok & (err < before), faster, 1.0 + _RELAX_BACK * (relax - 1.0))
        idle = jnp.where(err > _STALLED * low, idle + 1, 0)
        low = jnp.minimum(low, err)
        return log_f, log_g, plan, jnp.where(ok, end, stop), err, before, relax, low, idle

    def _cond(state: tuple[Array, ...]) -> Array:
        *_, it, err, before, relax, _, idle = state
        # The best rate for a relaxation is relax - 1. The first check has no
        # relaxation yet.
        needed = jnp.log(err / tol) / -jnp.log(jnp.maximum(relax - 1.0, 0.1))
        slow = (patience < math.inf) & ((it + needed > patience) | (idle > 0))
        floor = (idle >= _FLOOR_CHECKS) & (err < _FLOOR_EPS * jnp.finfo(dtype).eps)
        return (err > tol) & (it < max_iter) & ~(jnp.isfinite(before) & (slow | floor))

    # The first iteration starts from the raw kernel, which can underflow in
    # a whole column, so it runs in the log domain. Its residual counts only
    # if it is also the last.
    log_f, log_g = _log_step(log_f)
    plan, err = _plan(log_f, log_g)
    one = jnp.asarray(1, dtype=jnp.int32)
    err = jnp.where(one >= max_iter, err, jnp.inf)
    inf = jnp.full_like(err, jnp.inf)
    relax = jnp.ones((), dtype)
    start = (log_f, log_g, plan, one, err, inf, relax, inf, jnp.zeros((), jnp.int32))
    _, log_g, _, used, err, *_ = jax.lax.while_loop(_cond, _body, start)
    return jnp.where(valid, log_g, 0.0), err, used


def _newton_steps(
    log_K: Array,
    log_b: Array,
    log_a: Array,
    g: Array,
    max_iter: Array,
    tol: Array,
    *,
    trial: bool | Array = False,
) -> tuple[_Potential, Array]:
    """Raise the dual with damped Newton steps on the target potential.

    With the source potential eliminated, the dual is a smooth concave function
    of the ``P`` target potentials ``g`` only (Peyre & Cuturi 2019, section
    4.4). Its gradient is ``b - r``, with ``r`` the target marginal of the plan
    ``Q`` that has the exact source marginal ``a``. Its negative Hessian is
    ``diag(r) - Q^T diag(1/a) Q``. ``damping * diag(b)`` is added to it. With no
    damping a step near the solution squares the error. With a large damping
    the step is a short move up the gradient, which always raises the dual. A
    step that fails raises the damping, and a step that works lowers it.

    Args:
        log_K: Log-kernel, shape ``(N, P)``.
        log_b: Log target weights, shape ``(P,)``, ``-inf`` on padding.
        log_a: Log source weights, shape ``(N,)``.
        g: Target potential to start from, shape ``(P,)``, 0 on padding.
        max_iter: Largest number of steps, failed ones included (scalar).
        tol: Stopping tolerance on the L1 target-marginal violation.
        trial: Give up after ``_TRIAL_STEPS`` steps if the residual has not
            fallen enough (see ``_TRIAL_ERR`` and ``_TRIAL_FALL``).

    Returns:
        ``(potential, used)``: the new potential, and the number of steps.
    """
    dtype = log_K.dtype
    a, b = jnp.exp(log_a), jnp.exp(log_b)
    valid = jnp.isfinite(log_b)
    limit = _factor_limit(dtype)

    def _base(g: Array) -> tuple[Array, Array, Array]:
        """The plan of ``g`` with an exact source marginal, and its log row sums."""
        log_w = log_K + jnp.where(valid, g, -jnp.inf)[None, :]
        top = log_w.max(axis=1)
        w = jnp.exp(log_w - top[:, None])
        total = w.sum(axis=1)
        return g, w * (a / total)[:, None], top + jnp.log(total)

    def _held(base: tuple[Array, Array, Array], shift: Array) -> tuple[Array, Array, Array]:
        """Plan, dual rise and residual at ``g + shift``, as factors on the held plan.

        No ``exp`` of the ``(N, P)`` kernel, and no new rounding of
        ``log_K + g``: in float32 that rounding alone keeps the residual
        above ``tol``.
        """
        w = base[1] * jnp.exp(shift)
        total = w.sum(axis=1) / a
        plan = w / total[:, None]
        return plan, b @ shift - a @ jnp.log(total), jnp.abs(plan.sum(axis=0) - b).sum()

    def _moved(base: tuple[Array, Array, Array], shift: Array):
        """The same three values from the log domain, with the new held plan."""
        new = _base(base[0] + shift)
        rise = b @ shift - a @ (new[2] - base[2])
        return new, new[1], rise, jnp.abs(new[1].sum(axis=0) - b).sum()

    def _hessian(plan: Array) -> Array:
        half = plan / jnp.sqrt(a)[:, None]
        # b b^T removes the null direction, the constant shift of g.
        return jnp.diag(plan.sum(axis=0)) - half.T @ half + jnp.outer(b, b)

    def _body(state: tuple) -> tuple:
        base, shift, plan, rise, err, hessian, damping, it = state
        slope = jnp.where(valid, b - plan.sum(axis=0), 0.0)
        # A pad has a zero row and column. A 1 on its diagonal keeps its step 0.
        damped = hessian + jnp.diag(jnp.where(valid, damping * b, 1.0))
        factor = jax.scipy.linalg.cho_factor(damped, lower=True)
        step = jax.scipy.linalg.cho_solve(factor, slope)
        far = ~(jnp.abs(shift + step).max() < limit)
        base_new, plan_new, rise_new, err_new = jax.lax.cond(
            far, lambda: _moved(base, shift + step), lambda: (base, *_held(base, shift + step))
        )
        # The dual cannot show the last steps, which change it by less than its
        # rounding. The residual can, but a halved residual alone is not enough:
        # next to an outlier a step can halve it while the potential jumps far
        # away and the dual falls. Both tests are False for a NaN, which a failed
        # Cholesky factor gives.
        rounding = _DUAL_EPS * jnp.finfo(dtype).eps * (1.0 + jnp.abs(b @ (base[0] + shift)))
        good = (rise_new > rise + 1e-4 * (step @ slope)) | (
            (err_new < 0.5 * err) & (rise_new > rise - rounding)
        )
        # On a new held plan the shift and the dual rise count from 0 again.
        zero = jnp.zeros((), dtype)
        new = (
            base_new,
            jnp.where(far, zero, shift + step),
            plan_new,
            jnp.where(far, zero, rise_new),
            err_new,
        )
        old = (base, shift, plan, rise, err)
        base, shift, plan, rise, err = jax.tree.map(lambda x, y: jnp.where(good, x, y), new, old)
        damping = jnp.where(
            good,
            jnp.where(damping > _DAMPING_MIN, damping / _DAMPING_STEP, 0.0),
            jnp.maximum(damping * _DAMPING_STEP, _DAMPING_MIN),
        )
        hessian = jax.lax.cond(good, lambda: _hessian(plan), lambda: hessian)
        return base, shift, plan, rise, err, hessian, damping, it + 1

    base = _base(g)
    plan = base[1]
    zero = jnp.zeros((), dtype)
    err = jnp.abs(plan.sum(axis=0) - b).sum()
    base, shift, _, _, err, _, _, used = jax.lax.while_loop(
        lambda s: (
            ~(s[4] <= tol)
            & (s[7] < max_iter)
            & (s[6] < _DAMPING_MAX)
            & ~(
                trial
                & (s[7] >= _TRIAL_STEPS)
                & (s[4] > jnp.minimum(_TRIAL_ERR, _TRIAL_FALL * err))
            )
        ),
        _body,
        (base, jnp.zeros_like(g), plan, zero, err, _hessian(plan), zero, jnp.zeros((), jnp.int32)),
    )
    return _Potential(base[0], shift, err), used


def _newton_potential(
    log_K: Array, log_b: Array, log_a: Array, max_iter: Array, tol: Array
) -> _Potential:
    """Solve for the target potential: scaling updates, then Newton steps.

    A scaling update gains a fixed factor per iteration, and that factor is
    near 1 for a small epsilon. So the solve starts with ``_WARM_UP`` updates
    and goes on with :func:`_newton_steps`. If those make too little progress, or
    do not converge within ``_DIRECT_STEPS``, the solve starts again from a
    larger epsilon, where the dual is smoother, and divides it by 4 until it
    reaches the target. Each result, multiplied by 4, starts the next solve.
    If that fails too, scaling updates use up the iterations that are left.

    A class wider than ``_NEWTON_MAX_WIDTH`` goes on with scaling updates after
    the warm-up, as long as they are likely to converge at a lower cost than
    Newton steps. Its Newton steps are counted apart from the updates. Above
    ``_NEWTON_MAX_SIZE`` kernel entries there are no Newton steps.

    Args:
        log_K: Log-kernel, shape ``(N, P)``.
        log_b: Log target weights, shape ``(P,)``, ``-inf`` on padding.
        log_a: Log source weights, shape ``(N,)``.
        max_iter: Iteration cap (scalar). A Newton step, also a failed one,
            counts as one iteration.
        tol: Stopping tolerance on the L1 target-marginal violation.

    Returns:
        The potential and its residual.
    """

    def _whole(g: Array, err: Array) -> _Potential:
        """A potential from the loop, which has no separate shift."""
        return _Potential(g, jnp.zeros_like(g), err)

    wide = log_K.shape[1] > _NEWTON_MAX_WIDTH
    if wide and log_K.size > _NEWTON_MAX_SIZE:
        return _whole(*_loop_potential(log_K, log_b, log_a, max_iter, tol)[:2])
    dtype = log_K.dtype
    valid = jnp.isfinite(log_b)

    def _better(new: _Potential, old: _Potential) -> _Potential:
        """The one with the smaller residual. ``old`` if the new one is NaN."""
        return jax.tree.map(lambda x, y: jnp.where(new.err < old.err, x, y), new, old)

    def _stage(state: tuple) -> tuple:
        """Solve at ``4**level`` times the target epsilon, from the last result."""
        g, best, level, it = state
        last = level == 0
        shrink = jnp.asarray(0.25, dtype) ** level
        cap = jnp.minimum(jnp.where(last, _LAST_STEPS, _STAGE_STEPS), max_iter - it)
        # The larger epsilons only give a start, so they stop early.
        goal = jnp.where(last, tol, jnp.maximum(tol, _STAGE_TOL / log_K.shape[0]))
        new, used = _newton_steps(log_K * shrink, log_b, log_a, g, cap, goal)
        # Only a result at the target epsilon counts.
        candidate = new._replace(err=jnp.where(last, new.err, jnp.inf))
        return 4.0 * (new.base + new.shift), _better(candidate, best), level - 1, it + used

    warm = max_iter if wide else jnp.minimum(jnp.asarray(_WARM_UP, dtype=jnp.int32), max_iter)
    patience = _NEWTON_COST * log_K.shape[1] if wide else math.inf
    g, err, updates = _loop_potential(log_K, log_b, log_a, warm, tol, patience=patience)
    start = _whole(g, err)
    # The iterations that count against max_iter: a wide class counts its Newton
    # steps apart from its scaling updates.
    spent = jnp.zeros_like(updates) if wide else updates
    # The direct attempt, with no steps if the warm-up converged.
    left_all = max_iter - spent
    left = jnp.where(start.err <= tol, 0, jnp.minimum(_DIRECT_STEPS, left_all))
    new, used = _newton_steps(
        log_K, log_b, log_a, start.base, left, tol, trial=left_all >= _RESTART_STEPS
    )
    best = _better(new, start)
    # The restart. The loop is not entered if the direct attempt converged.
    _, best, _, it = jax.lax.while_loop(
        lambda s: ~(s[1].err <= tol) & (s[2] >= 0) & (s[3] < max_iter),
        _stage,
        (jnp.zeros_like(start.base), best, jnp.asarray(_LEVELS, jnp.int32), spent + used),
    )

    if wide:
        it = updates

    def _finish() -> _Potential:
        """Go on with scaling updates from the best potential."""
        log_g = jnp.where(valid, best.base + best.shift, -jnp.inf)
        log_f = log_a - logsumexp(log_K + log_g[None, :], axis=1)
        return _better(
            _whole(*_loop_potential(log_K, log_b, log_a, max_iter - it, tol, log_f)[:2]), best
        )

    return jax.lax.cond((best.err <= tol) | (it >= max_iter), lambda: best, _finish)


def _sinkhorn_potential(
    C: Array, log_b: Array, epsilon: Array, max_iter: Array, tol: Array, scale: Array
) -> _Potential:
    """Run only the Sinkhorn loop of :func:`_sinkhorn_w2`, with no derivative.

    Pass the result to :func:`_sinkhorn_w2` as ``potential``. The arguments
    are those of :func:`_sinkhorn_w2`. Call it on values outside any
    derivative (for example under ``jax.lax.stop_gradient``), because the
    loop itself is not differentiable in reverse mode.

    Args:
        C: Cost matrix, shape ``(N, P)``.
        log_b: Log target weights, shape ``(P,)``.
        epsilon: Entropic regularization strength relative to ``scale``.
        max_iter: Iteration cap (scalar).
        tol: Stopping tolerance (scalar).
        scale: The cost normalizer (scalar).

    Returns:
        The potential and its residual.
    """
    _, log_K = _log_kernel(C, epsilon, scale)
    return _newton_potential(log_K, log_b, _log_source(C), max_iter, tol)


def _sinkhorn_w2(
    C: Array,
    log_b: Array,
    epsilon: Array,
    max_iter: Array,
    tol: Array,
    scale: Array,
    potential: _Potential | None = None,
) -> tuple[Array, Array]:
    """Entropic OT cost from a uniform source onto one masked target class.

    Solves the entropic optimal-transport problem between the uniform
    distribution on the ``N`` source points and the target histogram
    ``exp(log_b)`` over ``P`` (padded) target points. It then reports the
    unregularized transport cost ``<P, C>`` of the entropic plan, not the
    epsilon-regularized objective. The value therefore approaches the
    exact squared Wasserstein distance as ``epsilon -> 0``.

    The caller passes ``scale``, the same normalizer that turns the index
    itself into a [0, 1] quantity (``V = 2 * Var`` or ``2 * tr(Cov)``), so
    ``epsilon`` is a regularization strength relative to that one fixed
    scale. Scaling by the cost matrix's own per-class maximum instead (an
    earlier version of this function did that) makes the effective
    regularization outlier-driven and different for every class, which
    left a class-dependent entropic bias that did not cancel between
    parameters. Updates run in the log domain. ``log_b = -inf`` handles
    padded target columns exactly: they carry zero mass and stay inert in
    every ``logsumexp``.

    Args:
        C: Cost matrix of squared Euclidean distances, shape ``(N, P)``.
        log_b: Log target weights, shape ``(P,)``. The value is
            ``-log(n_m)`` for the class's ``n_m`` valid entries and
            ``-inf`` at padded entries.
        epsilon: Entropic regularization strength relative to ``scale``
            (scalar).
        max_iter: Iteration cap (scalar).
        tol: Stopping tolerance on the L1 violation of the target
            marginal (scalar).
        scale: The cost normalizer (scalar), the same one the caller
            divides the index by. Must be positive; the caller guards the
            degenerate (zero-variance) case before calling.
        potential: What :func:`_sinkhorn_potential` returned for the same
            arguments, or ``None`` to run the solve here. Passing it skips the
            solve and gives the same value and the same derivative. A
            ``jax.checkpoint`` around this call then rebuilds the cost blocks
            in the backward pass without solving again.

    Returns:
        A tuple ``(cost, err)``. ``cost`` is the transport cost ``<P, C>``
        on the original cost scale. ``err`` is the L1 target-marginal
        violation at exit, refreshed on the final iteration, and
        ``err <= tol`` means the solve converged.
    """
    scale, log_K = _log_kernel(C, epsilon, scale)
    log_a = _log_source(C)

    if potential is None:
        # On stopped values: the implicit derivative below replaces the solve's.
        fixed = jax.lax.stop_gradient((log_K, log_b, log_a, tol))
        potential = _newton_potential(*fixed[:3], max_iter, fixed[3])
    base, shift, err = jax.lax.stop_gradient(potential)

    # The root variable of the implicit derivative is the shift, with log_g =
    # base + shift and a constant base (see _Potential). It is 0 on the padded
    # target columns. Their log_g = -inf comes from the base.
    valid = jnp.isfinite(log_b)
    log_based = log_K + jnp.where(valid, base, -jnp.inf)[None, :]

    def _residual(shift: Array) -> Array:
        """One full scaling update of log_g minus log_g. Zero at the fixed point."""
        log_w = log_based + shift[None, :]
        # The source half-update: the exact source marginal for a given log_g.
        log_f = log_a - logsumexp(log_w, axis=1)
        # Pads read the plain kernel, which is finite, so that no NaN reaches
        # a derivative through the branch that is not taken.
        inner = jnp.where(valid[None, :], log_based, log_K)
        g_next = log_b - logsumexp(inner + log_f[:, None], axis=0)
        return jnp.where(valid, g_next, 0.0) - shift

    n_valid = jnp.maximum(valid.sum(), 1)

    def _project(x: Array) -> Array:
        """Remove the constant shift of log_g on the valid columns."""
        return jnp.where(valid, x - jnp.where(valid, x, 0.0).sum() / n_valid, 0.0)

    def _krylov(linear: Callable[[Array], Array], rhs: Array) -> Array:
        """Solve ``linear(x) = rhs`` by GMRES on the mean-zero subspace.

        ``linear`` is ``J - I`` or its transpose ``J^T - I``, with ``J`` the
        Jacobian of one scaling update. Both are singular. ``J`` keeps the
        constant shift of log_g, because the potentials are only defined up
        to that shift. ``J^T`` keeps a different direction: the target
        weights ``b``, not the constant vector.

        The solve works on the mean-zero vectors for both. Let ``Pi``
        remove the mean on the valid columns. The right-hand side has no
        component along the constant vector, because the transport cost
        does not change under the shift, so ``Pi`` does not change it.
        ``Pi J`` and ``Pi J^T`` have the same spectrum: ``0`` on the
        constant vector, then ``lambda_2 < 1`` and smaller. So the projected
        system is nonsingular for ``J`` and for ``J^T``.

        A plain fixed-point iteration converges at the rate ``lambda_2``.
        That rate is close to 1 for small epsilon, so the iteration stops
        far from the solution. GMRES does not depend on that rate. Its
        tolerance ``tol`` is relative to the norm of the right-hand side.
        """
        x = gmres(
            lambda v: _project(linear(_project(v))),
            _project(rhs),
            tol=tol,
            restart=_GMRES_RESTART,
            maxiter=max_iter,
            solve_method="incremental",
        )[0]
        return _project(x)

    def _tangent_solve(linear: Callable[[Array], Array], rhs: Array) -> Array:
        """Solve the linear system of the implicit derivative.

        ``custom_linear_solve`` gives JAX an explicit transpose solve, so
        reverse mode never has to transpose the ``while_loop`` inside
        :func:`_krylov`.
        """
        return jax.lax.custom_linear_solve(linear, rhs, solve=_krylov, transpose_solve=_krylov)

    # custom_root keeps the solve's values and differentiates the fixed point
    # by the implicit function theorem, in forward and reverse mode. Only the
    # residual's inputs (C, scale, epsilon, log_b) carry derivatives; a
    # derivative in log_b is meaningful only for changes that keep its total
    # mass. The loop itself is never differentiated.
    root = jax.lax.custom_root(
        _residual, jnp.zeros_like(shift), lambda _residual_fn, _guess: shift, _tangent_solve
    )

    # The source half-update makes each row of the plan its source weight
    # times a softmax. The softmax sums to 1 after rounding too. Written as
    # exp(log_f + log_K + log_g), the three terms cancel. With |log_K| near
    # 1e5 (an outlier, a small epsilon) that moved float32 indices by up to
    # 5e-3.
    rows = jax.nn.softmax(log_based + root[None, :], axis=1)
    # <P, C> on the scaled cost, mapped back to the original scale. Since
    # log_K = -C / (scale * epsilon), C / scale = -epsilon * log_K, so the
    # cost reads off log_K and C need not stay live. The softmax of -inf
    # (padded columns) is exactly 0, and log_K is finite there, so pads add
    # nothing.
    cost = -(jnp.exp(log_a) * (rows * log_K).sum(axis=1)).sum() * (scale * epsilon)
    return cost, err
