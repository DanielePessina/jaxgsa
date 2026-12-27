"""The bootstrap draws do not depend on how many are drawn together."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa import Problem, hdmr, pce, shapley
from jaxgsa._core import bootstrap
from jaxgsa._core.bootstrap import draw_row_matrix, draw_rows, draw_width, resample_keys
from jaxgsa.dgsm._core import draw_counts


@pytest.mark.parametrize("impl", ["threefry2x32", "rbg", "unsafe_rbg"])
@pytest.mark.parametrize("budget", [1, 50_000, 2**31, float("inf")])
def test_the_budget_changes_no_draw(budget, impl, monkeypatch):
    R, n = 13, 100
    monkeypatch.setattr(bootstrap, "get_memory_budget", lambda: budget)
    key = jax.random.key(4, impl=impl)
    want = np.stack([np.asarray(draw_rows(k, n)) for k in resample_keys(key, R)])
    np.testing.assert_array_equal(np.asarray(draw_row_matrix(key, R, n)), want)
    counts = np.stack([np.bincount(row, minlength=n) for row in want])
    np.testing.assert_array_equal(np.asarray(draw_counts(key, R, n)), counts)


def test_the_width_follows_the_budget(monkeypatch):
    for budget, width in ((1, 1), (9600 * 5, 5), (float("inf"), 1000)):
        monkeypatch.setattr(bootstrap, "get_memory_budget", lambda b=budget: b)
        assert draw_width(jax.random.key(0), 1000, 100) == width


def test_array_ridge_with_bootstrap() -> None:
    problem = Problem(("a", "b"), ((0.0, 1.0), (0.0, 1.0)))
    X = jax.random.uniform(jax.random.key(0), (256, 2))
    Y = X[:, 0] + 2.0 * X[:, 1] ** 2
    key = jax.random.key(1)
    r: Any = jnp.asarray(1e-6)
    pce.analyze(problem, X, Y, ridge=r, n_bootstrap=2, key=key)
    hdmr.analyze(problem, X, Y, ridge=r, n_bootstrap=2, key=key)
    shapley.analyze(problem, X, Y, ridge=r, n_bootstrap=2, key=key)
