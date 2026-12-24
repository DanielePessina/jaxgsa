"""Adapter: the HSIC values of ``analyze`` in Blood, a systems language.

:func:`hsic_values` replaces the median, first-order and total passes for
``engine="blood"``, and nothing else. The checks, the scaling, the permutation
draws, the indices and p-values made from the HSIC values, and the warnings are
the code both engines share.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.bootstrap import draw_width, map_draws
from jaxgsa._core.engines import host_outputs, load_engine

_METHOD = "jaxgsa.hsic.analyze"

# Permutations drawn by one compiled call. The calls run in a few threads,
# because XLA sorts on one.
_DRAWS_PER_CALL = 25
_DRAW_THREADS = 8

# The permutations and factors of one kernel call may take this part of the memory budget.
_BUDGET_SHARE = 8


@partial(jax.jit, static_argnames=("n", "width"))
def _permutations(keys: Array, n: int, width: int) -> Array:
    """Draw one permutation of ``n`` rows per key, ``width`` at a time, ``(len(keys), n)``."""
    return map_draws(lambda k: jax.random.permutation(k, n), keys, width).astype(jnp.int32)


def _draw(keys: Array, n: int, n_perms: int) -> np.ndarray:
    """Return the permutations ``_first_order_pass`` draws, shape ``(len(keys), n_perms, n)``."""
    each = jax.vmap(lambda k: jax.random.split(k, n_perms))(keys).reshape(-1, *keys.shape[1:])
    parts = [each[i : i + _DRAWS_PER_CALL] for i in range(0, each.shape[0], _DRAWS_PER_CALL)]
    width = draw_width(keys, _DRAWS_PER_CALL, n)
    with ThreadPoolExecutor(_DRAW_THREADS) as pool:
        rows = list(pool.map(lambda part: np.asarray(_permutations(part, n, width)), parts))
    return np.concatenate(rows).reshape(keys.shape[0], n_perms, n)


def hsic_values(
    X_unit: Array, Y_cols: Array, keys: Array, *, n_perms: int, bandwidth: float
) -> tuple[Array, ...]:
    """Compute the HSIC values behind the indices with the Blood kernel.

    Args:
        X_unit: Inputs mapped to the unit interval, shape ``(N, D)``.
        Y_cols: Scaled output columns, shape ``(N, total)``.
        keys: One PRNG key per output slice. The draws are those of the JAX engine.
        n_perms: Number of permutations.
        bandwidth: Multiplier on the median-heuristic width.

    Returns:
        ``(hsic_yy, hsic_xx, hsic_xy, counts, hsic_compls, hsic_full)``, the
        first six arguments of ``_combine``.
    """
    kernel = load_engine("blood", _METHOD).hsic
    X, Y = np.asarray(X_unit), host_outputs(Y_cols, _METHOD)
    n, total = Y.shape
    # Besides its permutations, an output holds a factor of up to 128 float64 columns.
    step = max(1, get_memory_budget() // (_BUDGET_SHARE * n * (4 * n_perms + 8 * 128)))
    parts = [
        kernel(X, Y[:, i : i + step], _draw(keys[i : i + step], n, n_perms), bandwidth=bandwidth)
        for i in range(0, total, step)
    ]
    dtype = jnp.result_type(X_unit.dtype, Y.dtype)
    # Every part returns the same self-HSIC of the inputs.
    values = [parts[0][1] if i == 1 else np.concatenate([p[i] for p in parts]) for i in range(6)]
    return tuple(jnp.asarray(v, None if i == 3 else dtype) for i, v in enumerate(values))
