"""The Sinkhorn loop against the same iteration written in the log domain."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import logsumexp

from jaxgsa.optimal_transport._solver import _loop_potential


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
def test_loop_matches_log_domain(max_iter, epsilon):
    """Same potential and residual, also where the kernel underflows (small epsilon)."""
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
        got, err = _loop_potential(log_K, log_b, log_a, jnp.asarray(max_iter), jnp.asarray(tol))
        want, want_err = _reference(log_K, log_b, log_a, max_iter, tol)
        assert np.isfinite(got).all()
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-7)
        np.testing.assert_allclose(err, want_err, rtol=1e-6, atol=1e-9)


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
    got, err = _loop_potential(log_K, log_b, log_a, jnp.asarray(30), jnp.asarray(1e-6))
    want, want_err = _reference(log_K, log_b, log_a, 30, 1e-6)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-2)
    np.testing.assert_allclose(err, want_err, atol=1e-2)
