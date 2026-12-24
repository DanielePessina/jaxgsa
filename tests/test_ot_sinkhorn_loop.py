"""The Sinkhorn loop against the log-domain iteration, and the Newton solve against the loop."""

import itertools
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp

import jaxgsa
from jaxgsa.optimal_transport import _solver as solver
from jaxgsa.optimal_transport._solver import _loop_potential
from jaxgsa.optimal_transport._solver import _newton_potential as _newton_parts


def _only_plain_updates(monkeypatch):
    monkeypatch.setattr(solver, "_RELAX_MAX", 1.0)
    monkeypatch.setattr(solver, "_RELAX_MAX_FAR", 1.0)


def _reference(log_K, log_b, log_a, max_iter, tol):
    """Plain log-domain Sinkhorn, with a residual every 10 iterations and at the cap."""
    log_f, err, it = np.zeros(len(log_a)), np.inf, 0
    log_g = np.zeros(len(log_b))
    while it < max_iter and err > tol:
        log_g = log_b - logsumexp(log_K + log_f[:, None], axis=0)
        log_f = log_a - logsumexp(log_K + log_g[None, :], axis=1)
        it += 1
        if it % 10 == 0 or it == max_iter:
            plan = jnp.exp(log_f[:, None] + log_K + log_g[None, :])
            err = float(jnp.abs(plan.sum(axis=0) - jnp.exp(log_b)).sum())
    return jnp.where(jnp.isfinite(log_b), log_g, 0.0), err


@pytest.mark.parametrize("max_iter", [1, 7, 10, 23, 200])
@pytest.mark.parametrize("epsilon", [0.03, 1e-4])
def test_plain_loop_matches_log_domain(max_iter, epsilon, monkeypatch):
    """Same potential and residual, also where the kernel underflows (small epsilon)."""
    _only_plain_updates(monkeypatch)
    with jax.enable_x64(True):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(40, 2))
        x[3] += 30.0
        y = np.concatenate([x[:7], np.zeros((2, 2))])
        cost = ((x[:, None] - y[None]) ** 2).sum(axis=-1)
        cost[:, 7:] = 0.0  # padding
        log_K = jnp.asarray(-cost / epsilon)
        log_b = jnp.asarray(np.r_[np.full(7, -np.log(7)), [-np.inf, -np.inf]])
        log_a = jnp.full(40, -np.log(40))
        tol = 1e-9
        got, err, _ = _loop_potential(log_K, log_b, log_a, jnp.asarray(max_iter), jnp.asarray(tol))
        want, want_err = _reference(log_K, log_b, log_a, max_iter, tol)
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-7)
        np.testing.assert_allclose(err, want_err, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("epsilon", [0.03, 0.003])
def test_relaxed_loop_needs_fewer_updates(epsilon, monkeypatch):
    """T4: the same solution as Newton steps, in a third of the plain updates or less."""
    with jax.enable_x64(True):
        log_K, log_b, log_a, tol = _problem("float64", n=400, p=60, epsilon=epsilon)
        args = (log_K, log_b, log_a, jnp.asarray(20_000), jnp.asarray(tol))
        got, err, used = _loop_potential(*args)
        want, _ = _newton_potential(*args)
        assert float(err) <= tol
        np.testing.assert_allclose(_centered(got), _centered(want), atol=1e-6)
        _only_plain_updates(monkeypatch)
        _, _, plain = _loop_potential(*args)
        assert int(used) <= max(int(plain) // 3, 100)


def test_loop_stops_at_the_rounding_floor():
    """In float32, a tolerance below rounding does not use up all iterations."""
    log_K, log_b, log_a, _ = _problem("float32", n=400, p=60, epsilon=0.03)
    _, err, used = _loop_potential(log_K, log_b, log_a, jnp.asarray(5000), jnp.asarray(1e-9))
    assert float(err) < 1e-5
    assert int(used) < 2000  # about 500; the count depends on the rounding of the machine


def _class_problem(x, columns, epsilon, dtype):
    """The class ``columns`` of the cloud ``x``, scaled as ``analyze`` does it."""
    cost = ((x[:, None] - x[columns][None]) ** 2).sum(axis=-1)
    n, p = cost.shape
    log_K = jnp.asarray(-cost / (2 * x.var(axis=0).sum() * epsilon), dtype)
    return log_K, jnp.full(p, -np.log(p), dtype), jnp.full(n, -np.log(n), dtype)


def _tail_and_random(x, p, rng):
    """Half of the class from the largest values of the first output, half at random."""
    order = np.argsort(x[:, 0], kind="stable")
    half = p // 2
    return np.r_[order[-half:], rng.choice(order[:-half], p - half, replace=False)]


def _plan_cost(log_K, log_b, log_a, g):
    """Transport cost over epsilon of the plan of ``g`` with the exact source marginal."""
    plan = jnp.exp(log_a)[:, None] * jax.nn.softmax(log_K + g, axis=1)
    return float(-(plan * log_K).sum())


def test_relaxed_loop_does_not_stall_on_a_binary_output(monkeypatch):
    """A 0/1 output has an early plateau, on which the measured rate is near 1."""
    rng = np.random.default_rng(6)
    x = (rng.normal(size=(120, 2)) > 0.3).astype(float)
    with jax.enable_x64(True):
        args = _class_problem(x, _tail_and_random(x, 40, rng), 0.03, jnp.float64)
        args = (*args, jnp.asarray(2000), jnp.asarray(1e-9))
        got, err, used = _loop_potential(*args)
        _only_plain_updates(monkeypatch)
        want, plain_err, _ = _loop_potential(*args)
        assert float(plain_err) <= 1e-9
        assert float(err) <= 1e-9
        assert int(used) < 400
        # The plan has two groups that are almost separate, so the potentials of one can
        # shift against the other. The transport cost does not change with that shift.
        costs = [_plan_cost(*args[:3], g) for g in (got, want)]
        np.testing.assert_allclose(costs[0], costs[1], rtol=1e-7)


@pytest.mark.parametrize("mix", [False, True])
def test_float32_loop_goes_on_while_the_residual_can_still_fall(mix):
    """Near its rounding floor the residual of a heavy-tailed cloud rises, then falls again."""
    rng = np.random.default_rng(15)
    rng.normal(size=(120, 2))  # moves the generator to a cloud that shows the fault
    x = rng.standard_cauchy((120, 2))
    columns = _tail_and_random(x, 40, rng) if mix else rng.permutation(120)[:40]
    args = _class_problem(x, columns, 0.3, jnp.float32)
    _, err, used = _loop_potential(*args, jnp.asarray(5000), jnp.asarray(1e-6, jnp.float32))
    # The loop used to stop at 1.2e-5, after 350 updates.
    assert float(err) < 4e-6
    assert int(used) < 5000


def test_loop_falls_back_to_the_log_domain():
    """A float32 case whose factors leave the safe range within one block of steps.

    Nearly all sources sit at one of the seven targets, so the other targets'
    potentials grow by about ``log(N)`` per iteration.
    """
    n, p = 400, 7
    x = 1e-3 * np.random.default_rng(0).normal(size=(n, 1))
    log_K = jnp.asarray(-((x - np.arange(p)) ** 2) / 1e-4, jnp.float32)
    log_a = jnp.full(n, -np.log(n), jnp.float32)
    log_b = jnp.full(p, -np.log(p), jnp.float32)
    got, err, _ = _loop_potential(log_K, log_b, log_a, jnp.asarray(30), jnp.asarray(1e-6))
    want, want_err = _reference(log_K, log_b, log_a, 30, 1e-6)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(err, want_err, atol=1e-2)


def _problem(dtype, *, n=300, p=12, epsilon=0.003, offset=0.0):
    """A smooth cloud, one of its classes with two padded columns, and the tolerance."""
    rng = np.random.default_rng(0)
    u = rng.random(n)
    z = np.stack([np.sin(3 * u) + 0.3 * rng.random(n), u**2 + 0.3 * rng.random(n)], axis=1)
    z[0] += offset
    z = (z - z.mean(axis=0)) / z.std(axis=0)
    cost = ((z[:, None] - z[np.argsort(u)[:p]][None]) ** 2).sum(axis=-1)
    cost = np.pad(cost, ((0, 0), (0, 2)))
    log_K = jnp.asarray(-cost / (4.0 * epsilon), dtype)
    log_b = jnp.asarray(np.r_[np.full(p, -np.log(p)), [-np.inf, -np.inf]], dtype)
    log_a = jnp.full(n, -np.log(n), dtype)
    return log_K, log_b, log_a, 1e-9 if dtype == "float64" else 1e-6


def _newton_potential(*args):
    """The potential as one array, and the residual."""
    base, shift, err = _newton_parts(*args)
    return base + shift, err


def _centered(g):
    """The potential on the real columns, without its free constant."""
    return np.asarray(g[:-2]) - np.asarray(g[:-2]).mean()


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_newton_gives_the_potential_of_the_converged_loop(dtype):
    with jax.enable_x64(dtype == "float64"):
        log_K, log_b, log_a, tol = _problem(dtype, epsilon=0.03)
        want, want_err, _ = _loop_potential(
            log_K, log_b, log_a, jnp.asarray(20000), jnp.asarray(tol)
        )
        got, err = _newton_potential(log_K, log_b, log_a, jnp.asarray(60), jnp.asarray(tol))
        assert float(want_err) <= tol
        assert float(err) <= tol
        assert np.all(np.asarray(got[-2:]) == 0)
        atol = 1e-7 if dtype == "float64" else 2e-4
        np.testing.assert_allclose(_centered(got), _centered(want), atol=atol)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("offset", [0.0, 50.0])
def test_newton_converges_where_the_plain_loop_does_not(dtype, offset, monkeypatch):
    """A small epsilon: plain updates use all iterations, also with a far outlier."""
    with jax.enable_x64(dtype == "float64"):
        log_K, log_b, log_a, tol = _problem(dtype, epsilon=1e-5 if offset else 3e-4, offset=offset)
        args = (log_K, log_b, log_a, jnp.asarray(2000), jnp.asarray(tol))
        _only_plain_updates(monkeypatch)
        _, loop_err, _ = _loop_potential(*args)
        got, err = _newton_potential(*args)
        assert float(loop_err) > tol
        assert float(err) <= tol
        assert np.isfinite(got).all()


@pytest.mark.parametrize("max_iter", [1, 10, 11, 35])
def test_newton_with_few_iterations_stays_finite(max_iter):
    """The cap holds in every stage, and more iterations never give a larger residual."""
    log_K, log_b, log_a, tol = _problem("float32", epsilon=3e-4)
    args = (log_K, log_b, log_a)
    got, err = _newton_potential(*args, jnp.asarray(max_iter), jnp.asarray(tol))
    _, warm, _ = _loop_potential(*args, jnp.asarray(min(max_iter, 10)), jnp.asarray(tol))
    assert np.isfinite(got).all()
    assert float(err) <= float(warm) * (1 + 1e-3)


def test_newton_under_vmap():
    log_K, log_b, log_a, tol = _problem("float32", epsilon=0.03)

    def solve(K):
        return _newton_potential(K, log_b, log_a, jnp.asarray(500), jnp.asarray(tol))

    batch = jnp.stack([log_K, 3.0 * log_K])
    got, err = jax.vmap(solve)(batch)
    assert np.all(np.asarray(err) <= tol)
    for k in range(2):
        np.testing.assert_allclose(_centered(got[k]), _centered(solve(batch[k])[0]), atol=1e-3)


def test_float32_keeps_the_last_steps_next_to_an_outlier():
    """The potential is near 1e4 there, so its float32 spacing would hide those steps."""
    rng = np.random.default_rng(0)
    X = rng.random((200, 2))
    Y = np.stack([np.sin(6 * X[:, 0]) + X[:, 1], X[:, 1] ** 2 + X[:, 0]], axis=1)
    Y[0] *= 1000.0
    problem = jaxgsa.Problem.from_dict({"x1": (0.0, 1.0), "x2": (0.0, 1.0)})
    values = []
    with jax.enable_x64(True):
        for dtype in (jnp.float32, jnp.float64):
            result = jaxgsa.optimal_transport.analyze(
                problem,
                jnp.asarray(X, dtype),
                jnp.asarray(Y, dtype),
                mode="multivariate",
                n_classes=10,
                verbose=False,
            )
            values.append(np.asarray(result.ot, np.float64))
    np.testing.assert_allclose(values[0], values[1], atol=1e-5)


def test_a_wide_class_gets_newton_steps_only_after_the_loop_fails(monkeypatch):
    """Above the width limit the loop runs first. Its result stays if it converged."""
    monkeypatch.setattr(solver, "_NEWTON_MAX_WIDTH", 4)
    with jax.enable_x64(True):
        for epsilon, loop_converges in ((0.1, True), (3e-4, False)):
            log_K, log_b, log_a, tol = _problem("float64", epsilon=epsilon)
            args = (log_K, log_b, log_a, jnp.asarray(1000), jnp.asarray(tol))
            loop, loop_err, _ = _loop_potential(*args)
            got, err = _newton_potential(*args)
            assert (float(loop_err) <= tol) is loop_converges
            assert float(err) <= tol
            if loop_converges:
                np.testing.assert_allclose(got, loop, atol=1e-12)
        monkeypatch.setattr(solver, "_NEWTON_MAX_SIZE", 100)
        _, err = _newton_potential(*args)
        np.testing.assert_allclose(err, loop_err, rtol=1e-6)


def _wide_problem(n, epsilon):
    """One of two levels, with a far outlier in the class."""
    g = np.random.default_rng(0)
    level = np.arange(n) % 2
    Z = g.random((n, 3))
    t = np.linspace(0.1, 3, 4)
    y = np.exp(-(0.5 + level[:, None]) * t) * (1 + Z[:, :1]) + 0.3 * np.sin(3 * t * Z[:, 1:2])
    y += 0.07 * g.normal(size=(n, 1))
    y[1] += 20
    cost = jnp.asarray(((y[:, None] - y[None, 1::2]) ** 2).sum(-1))
    log_b = jnp.full(cost.shape[1], -np.log(cost.shape[1]))
    scale = 2 * jnp.asarray(y).var(axis=0, ddof=1).sum()
    return cost, log_b, jnp.asarray(epsilon), jnp.asarray(2000), jnp.asarray(1e-9), scale


def test_a_wide_class_converges_next_to_an_outlier(monkeypatch):
    """T4: the updates are left early, and Newton steps finish the solve."""
    monkeypatch.setattr(solver, "_NEWTON_MAX_WIDTH", 16)
    with jax.enable_x64(True):
        assert float(solver._sinkhorn_potential(*_wide_problem(300, 0.03)).err) <= 1e-9


@pytest.mark.slow
def test_a_class_above_the_width_limit_converges_next_to_an_outlier():
    """T4: the larger epsilons must move a sample that holds 1/N of the mass.

    With a tolerance of 1e-3 there, they left the outlier where it was, and the
    solve stopped at a residual of 9e-4. Small classes converge either way.
    """
    with jax.enable_x64(True):
        assert float(solver._sinkhorn_potential(*_wide_problem(2300, 0.03)).err) <= 1e-9


def _outlier_problem(n, p, seed, size, epsilon):
    """A class of the first ``p`` samples of a normal output, with one far outlier."""
    Z = np.random.default_rng(seed).standard_normal((n, 2))
    Z[3] *= size
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    tol = 1e-9 if jax.config.jax_enable_x64 else 1e-6
    return (
        jnp.asarray(((Z[:, None] - Z[None, :p]) ** 2).sum(-1)),
        jnp.full(p, -jnp.log(p)),
        jnp.asarray(epsilon),
        jnp.asarray(2000),
        jnp.asarray(tol),
        jnp.asarray(2 * Z.var(axis=0, ddof=1).sum()),
    )


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
def test_a_step_that_lowers_the_dual_is_refused_next_to_an_outlier(x64):
    """T4: such a step can halve the residual, and the solve never came back from it."""
    with jax.enable_x64(x64):
        solve = jax.jit(solver._sinkhorn_potential)
        failed = [
            case
            for case in itertools.product(range(6), (30, 100, 1000), (0.003, 0.03, 0.1))
            if not float(solve(*(args := _outlier_problem(300, 220, *case))).err) <= args[4]
        ]
    assert failed == []


def test_analyze_with_one_outlier_and_a_large_level():
    """T4: the index of a level with 1100 of 1500 samples, at the default settings."""
    rng = np.random.default_rng(2)
    Y = rng.standard_normal((1500, 2))
    Y[3] *= 100
    X = np.stack([rng.random(1500), np.arange(1500) < 1100], axis=1)
    level = jaxgsa.CategoricalInputSpec(dist="categorical", probs=(0.27, 0.73))
    problem = jaxgsa.Problem.from_dict({"a": (0.0, 1.0), "c": level})
    with jax.enable_x64(True), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = jaxgsa.optimal_transport.analyze(
            problem,
            jnp.asarray(X),
            jnp.asarray(Y),
            mode="multivariate",
            verbose=False,
        )
    assert not [w for w in caught if "did not reach" in str(w.message)]
    # From plain Sinkhorn updates, which converge here.
    np.testing.assert_allclose(result.ot, [0.58497, 0.17740], atol=2e-5)


@pytest.mark.parametrize("epsilon", [0.03, 0.001, 1e-4])
def test_a_scale_near_the_smallest_float_gives_no_nan(epsilon):
    """The product of the floored scale and epsilon must not round to 0."""
    with jax.enable_x64(False):
        cost = jnp.asarray([[0.0, 1e-35], [1e-35, 0.0]], jnp.float32)
        scale, log_K = solver._log_kernel(
            cost, jnp.float32(epsilon), jnp.asarray(5e-38, jnp.float32)
        )
        assert float(scale * jnp.float32(epsilon)) > 0.0
        assert jnp.isfinite(log_K).all()


def test_few_iterations_are_not_spent_on_a_restart():
    """T4: with 40 iterations the direct attempt converges, and a restart does not."""
    Z = np.exp(np.random.default_rng(20).standard_normal((400, 2)))
    Z = (Z - Z.mean(axis=0)) / Z.std(axis=0)
    with jax.enable_x64(True):
        cost = jnp.asarray(((Z[:, None] - Z[None, :60]) ** 2).sum(-1))
        scale = jnp.asarray(2 * Z.var(axis=0, ddof=1).sum())
        args = (cost, jnp.full(60, -np.log(60)), jnp.asarray(0.01), jnp.asarray(40))
        assert float(solver._sinkhorn_potential(*args, jnp.asarray(1e-9), scale).err) <= 1e-9
