"""The bootstrap draws do not depend on how many are drawn together."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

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


@pytest.mark.parametrize("width", [16, 64, 1000])
def test_a_block_stays_within_its_memory_estimate(width):
    n = 20_000
    lowered = bootstrap._draw_row_matrix.lower(resample_keys(jax.random.key(0), 1000), n, width)
    temp = lowered.compile().memory_analysis().temp_size_in_bytes
    matrix = 1000 * n * jnp.dtype(jnp.int32).itemsize
    assert temp <= bootstrap._DRAW_BYTES_PER_INDEX * width * n + 1.1 * matrix
