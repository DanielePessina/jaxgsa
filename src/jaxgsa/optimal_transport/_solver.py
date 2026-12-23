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

    Luise, Rudi, Pontil & Ciliberto (2018). Differential properties of
    Sinkhorn approximation for learning with Wasserstein distance. NeurIPS 31.
    arXiv:1805.11897.

    Eisenberger, Toker, Leal-Taixe, Bernard & Cremers (2022). A unified
    framework for implicit Sinkhorn differentiation. CVPR.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array
from jax.scipy.sparse.linalg import gmres
from jax.scipy.special import logsumexp

# Iterations between convergence checks: measuring the marginal residual
# costs as much as one scaling update, so checking every iteration would
# tax the whole loop by ~50%.
_CHECK_EVERY = 10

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

# Newton steps at the target epsilon before the solve restarts from
# 4**_LEVELS times that epsilon.
_DIRECT_STEPS = 30
_LEVELS = 6

# Steps and tolerance of the solves at a larger epsilon, and steps of the last
# solve at the target epsilon.
_STAGE_STEPS = 30
_STAGE_TOL = 1e-3
_LAST_STEPS = 100

# Widest class solved with Newton steps. One step costs about N P^2 / 2 for the
# Hessian, against 2 N P for a scaling update.
_NEWTON_MAX_WIDTH = 1024


def _log_kernel(C: Array, epsilon: Array, scale: Array) -> tuple[Array, Array]:
    """Floor the cost normalizer and form the log-kernel.

    Args:
        C: Cost matrix, shape ``(N, P)``.
        epsilon: Entropic regularization strength relative to ``scale``.
        scale: The cost normalizer (scalar).

    Returns:
        ``(scale, log_K)``: the floored normalizer and the ``(N, P)``
        log-kernel ``-(C / scale) / epsilon``.
    """
    dtype = C.dtype
    # Regularization relative to the index's own normalizer, not the cost
    # matrix's per-class maximum: see the docstring of _sinkhorn_w2.
    scale = jnp.maximum(scale, jnp.asarray(jnp.finfo(dtype).tiny, dtype))
    return scale, -(C / scale) / epsilon


def _log_source(C: Array) -> Array:
    """Log weights of the uniform source over the ``N`` rows of ``C``."""
    N = C.shape[0]
    return jnp.full((N,), -jnp.log(N), dtype=C.dtype)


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
) -> tuple[Array, Array]:
    """Run the Sinkhorn loop to its stopping rule.

    The potentials are held in the log domain. Between two convergence
    checks, the updates run as matrix-vector products with the plan of the
    last check, as factors ``u`` and ``v`` on its rows and columns. In exact
    arithmetic these are the log-domain updates, without an ``exp`` of the
    ``(N, P)`` kernel in each of them. If a factor leaves the range the
    dtype handles well, those steps run again in the log domain.

    Args:
        log_K: Log-kernel, shape ``(N, P)``.
        log_b: Log target weights, shape ``(P,)``, ``-inf`` on padding.
        log_a: Log source weights, shape ``(N,)``.
        max_iter: Iteration cap (scalar).
        tol: Stopping tolerance on the L1 target-marginal violation.
        log_f: Source potential to start from, shape ``(N,)``. ``None``
            starts from 0.

    Returns:
        ``(g_safe, err)``: the target potential with the padded entries
        set to 0, and the L1 target-marginal violation at exit.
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

    def _body(state: tuple[Array, Array, Array, Array, Array]):
        log_f, log_g, plan, it, _ = state
        # Measuring the residual costs a full (N, P) exponential, so it is
        # done every _CHECK_EVERY iterations and on the final one.
        stop = jnp.minimum((it // _CHECK_EVERY + 1) * _CHECK_EVERY, max_iter)

        def _step(_: Array, uv: tuple[Array, Array]) -> tuple[Array, Array]:
            v = jnp.where(valid, b / (uv[0] @ plan), 1.0)
            return a / (plan @ v), v

        ones = (jnp.ones(N, dtype=dtype), jnp.ones(log_b.shape, dtype=dtype))
        u, v = jax.lax.fori_loop(it, stop, _step, ones)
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
        return log_f, log_g, plan, stop, jnp.where(ok, err_uv, err)

    def _cond(state: tuple[Array, Array, Array, Array, Array]) -> Array:
        return (state[4] > tol) & (state[3] < max_iter)

    # The first iteration starts from the raw kernel, which can underflow in
    # a whole column, so it runs in the log domain. Its residual counts only
    # if it is also the last.
    log_f, log_g = _log_step(log_f)
    plan, err = _plan(log_f, log_g)
    one = jnp.asarray(1, dtype=jnp.int32)
    err = jnp.where(one >= max_iter, err, jnp.inf)
    _, log_g, _, _, err = jax.lax.while_loop(_cond, _body, (log_f, log_g, plan, one, err))
    return jnp.where(valid, log_g, 0.0), err


def _newton_steps(
    log_K: Array, log_b: Array, log_a: Array, g: Array, max_iter: Array, tol: Array
) -> tuple[Array, Array, Array]:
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

    Returns:
        ``(g, err, used)``: the new potential, its L1 target-marginal
        violation, and the number of steps.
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
        # rounding. The residual can. Both tests are False for a NaN, which a
        # failed Cholesky factor gives.
        good = (rise_new > rise + 1e-4 * (step @ slope)) | (err_new < 0.5 * err)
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
        lambda s: ~(s[4] <= tol) & (s[7] < max_iter) & (s[6] < _DAMPING_MAX),
        _body,
        (base, jnp.zeros_like(g), plan, zero, err, _hessian(plan), zero, jnp.zeros((), jnp.int32)),
    )
    return base[0] + shift, err, used


def _newton_potential(
    log_K: Array, log_b: Array, log_a: Array, max_iter: Array, tol: Array
) -> tuple[Array, Array]:
    """Solve for the target potential: scaling updates, then Newton steps.

    A scaling update gains a fixed factor per iteration, and that factor is
    near 1 for a small epsilon. So the solve starts with ``_WARM_UP`` updates
    and goes on with :func:`_newton_steps`. If those do not converge within
    ``_DIRECT_STEPS``, the solve starts again from a larger epsilon, where the
    dual is smoother, and divides it by 4 until it reaches the target. Each
    result, multiplied by 4, starts the next solve. If that fails too, scaling
    updates use up the iterations that are left.

    Args:
        log_K: Log-kernel, shape ``(N, P)``.
        log_b: Log target weights, shape ``(P,)``, ``-inf`` on padding.
        log_a: Log source weights, shape ``(N,)``.
        max_iter: Iteration cap (scalar). A Newton step, also a failed one,
            counts as one iteration.
        tol: Stopping tolerance on the L1 target-marginal violation.

    Returns:
        ``(g_safe, err)``, as :func:`_loop_potential` returns them.
    """
    if log_K.shape[1] > _NEWTON_MAX_WIDTH:
        return _loop_potential(log_K, log_b, log_a, max_iter, tol)
    dtype = log_K.dtype
    valid = jnp.isfinite(log_b)
    warm = jnp.minimum(jnp.asarray(_WARM_UP, dtype=jnp.int32), max_iter)
    g, err = _loop_potential(log_K, log_b, log_a, warm, tol)

    def _stage(state: tuple[Array, ...]) -> tuple[Array, ...]:
        """Solve at ``4**level`` times the target epsilon, from the last result."""
        g, err, level, it, best_g, best_err = state
        shrink = jnp.asarray(0.25, dtype) ** level
        cap = jnp.minimum(jnp.where(level == 0, _LAST_STEPS, _STAGE_STEPS), max_iter - it)
        # The larger epsilons only give a start, so they stop early.
        goal = jnp.where(level == 0, tol, jnp.maximum(tol, _STAGE_TOL))
        g, err, used = _newton_steps(log_K * shrink, log_b, log_a, g, cap, goal)
        err = jnp.where(level == 0, err, jnp.inf)
        better = err < best_err
        return (
            jnp.where(level == 0, g, 4.0 * g),
            err,
            level - 1,
            it + used,
            jnp.where(better, g, best_g),
            jnp.where(better, err, best_err),
        )

    # The direct attempt, then the restart. Under vmap a cond would run both,
    # and a while loop that is never entered costs nothing.
    left = jnp.minimum(_DIRECT_STEPS, max_iter - warm)
    todo = ~(err <= tol) & (warm < max_iter)
    g_new, err_new, used = _newton_steps(log_K, log_b, log_a, g, jnp.where(todo, left, 0), tol)
    better = todo & (err_new < err)
    g, err = jnp.where(better, g_new, g), jnp.where(better, err_new, err)
    _, _, _, it, g, err = jax.lax.while_loop(
        lambda s: ~(s[5] <= tol) & (s[2] >= 0) & (s[3] < max_iter),
        _stage,
        (jnp.zeros_like(g), err, jnp.asarray(_LEVELS, jnp.int32), warm + used, g, err),
    )

    def _finish() -> tuple[Array, Array]:
        """Go on with scaling updates from the best potential."""
        log_f = log_a - logsumexp(log_K + jnp.where(valid, g, -jnp.inf)[None, :], axis=1)
        g_new, err_new = _loop_potential(log_K, log_b, log_a, max_iter - it, tol, log_f)
        better = err_new < err
        return jnp.where(better, g_new, g), jnp.where(better, err_new, err)

    return jax.lax.cond((err <= tol) | (it >= max_iter), lambda: (g, err), _finish)


def _sinkhorn_potential(
    C: Array, log_b: Array, epsilon: Array, max_iter: Array, tol: Array, scale: Array
) -> tuple[Array, Array]:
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
        ``(g_safe, err)``, as :func:`_loop_potential` returns them.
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
    potential: tuple[Array, Array] | None = None,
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
        potential: The ``(g_safe, err)`` that :func:`_sinkhorn_potential`
            returned for the same arguments, or ``None`` to run the loop
            here. Passing it skips the loop and gives the same value and
            the same derivative. A ``jax.checkpoint`` around this call then
            rebuilds the cost blocks in the backward pass without solving
            again.

    Returns:
        A tuple ``(cost, err)``. ``cost`` is the transport cost ``<P, C>``
        on the original cost scale. ``err`` is the L1 target-marginal
        violation at exit, refreshed on the final iteration, and
        ``err <= tol`` means the solve converged.
    """
    dtype = C.dtype
    scale, log_K = _log_kernel(C, epsilon, scale)
    log_a = _log_source(C)

    def _solve(_residual_fn, _guess: Array) -> tuple[Array, Array]:
        """Run the stopping-rule loop, or return the caller's converged one."""
        if potential is not None:
            return potential
        return _newton_potential(log_K, log_b, log_a, max_iter, tol)

    # Padded target columns hold log_g = -inf. The implicit derivative below
    # needs a finite root variable, so it works on log_g with the pads set
    # to 0 and restores -inf before every use.
    valid = jnp.isfinite(log_b)
    neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)

    def _f_from_g(g_safe: Array) -> Array:
        """Source half-update: the exact source marginal for a given log_g."""
        log_g = jnp.where(valid, g_safe, neg_inf)
        return log_a - logsumexp(log_K + log_g[None, :], axis=1)

    def _residual(g_safe: Array) -> Array:
        """One full scaling update of log_g minus log_g. Zero at the fixed point."""
        g_next = log_b - logsumexp(log_K + _f_from_g(g_safe)[:, None], axis=0)
        return jnp.where(valid, g_next, 0.0) - g_safe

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

    # custom_root keeps the loop's values and differentiates the fixed point
    # by the implicit function theorem, in forward and reverse mode. Only the
    # residual's inputs (C, scale, epsilon, log_b) carry derivatives; a
    # derivative in log_b is meaningful only for changes that keep its total
    # mass. The loop itself is never differentiated.
    g_safe, err = jax.lax.custom_root(
        _residual, jnp.zeros(log_b.shape, dtype=dtype), _solve, _tangent_solve, has_aux=True
    )
    log_g = jnp.where(valid, g_safe, neg_inf)

    # The source half-update makes each row of the plan its source weight
    # times a softmax. The softmax sums to 1 after rounding too. Written as
    # exp(log_f + log_K + log_g), the three terms cancel. With |log_K| near
    # 1e5 (an outlier, a small epsilon) that moved float32 indices by up to
    # 5e-3.
    rows = jax.nn.softmax(log_K + log_g[None, :], axis=1)
    # <P, C> on the scaled cost, mapped back to the original scale. Since
    # log_K = -(C / scale) / epsilon, C / scale = -epsilon * log_K, so the
    # cost reads off log_K and C need not stay live. The softmax of -inf
    # (padded columns) is exactly 0, and log_K is finite there, so pads add
    # nothing.
    cost = -(jnp.exp(log_a) * (rows * log_K).sum(axis=1)).sum() * (scale * epsilon)
    return cost, err
