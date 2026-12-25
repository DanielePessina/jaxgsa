"""Give the compiled engine the random draws of the JAX engine.

The two engines draw different resamples for one key. To compare their intervals
draw by draw, a test runs the compiled engine inside :func:`jax_draws`, which
replaces its two random functions by the ones that the JAX engine uses. The real
draws have their own tests, in ``test_blood_draws.py``.
"""

import contextlib
import importlib
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa._core.bootstrap import draw_row_matrix, replicate_row_matrix


def _key(seed: Any) -> jax.Array:
    return seed if isinstance(seed, jax.Array) else jax.random.key(seed)


def _fold(key: jax.Array, count: int) -> list[jax.Array]:
    return [jax.random.fold_in(key, i) for i in range(count)]


# How each JAX engine draws its resamples, and how it splits its key.
_METHODS: dict[str, dict[str, Any]] = {
    "borgonovo": {"rows": draw_row_matrix},
    "hdmr": {"rows": replicate_row_matrix},
    "hsic": {"split": _fold},
    "morris": {"rows": draw_row_matrix},
    "optimal_transport": {"rows": draw_row_matrix},
    "pawn": {"rows": replicate_row_matrix},
    "pce": {"rows": replicate_row_matrix},
    "rank": {},
    "shapley": {"rows": replicate_row_matrix},
}


@contextlib.contextmanager
def jax_draws(method: str):
    """Run ``engine="blood"`` with the resamples that ``method`` draws with JAX."""
    scheme = _METHODS[method]

    def draw_rows(seed, count, n, *, first=0, keep=None, shuffled=False):
        assert first == 0, "the JAX engine makes all draws at once"
        key = _key(seed)
        if not shuffled:
            return np.asarray(scheme["rows"](key, count, n), np.int32)
        # Optimal transport uses the key of its only permutation as it is.
        keys = key[None] if method == "optimal_transport" else jax.random.split(key, count)
        orders = [jax.random.permutation(k, n)[:keep] for k in keys]
        return np.asarray(jnp.stack(orders), np.int32)

    def split_seed(seed, count):
        return list(scheme.get("split", jax.random.split)(_key(seed), count))

    blood = importlib.import_module("jaxgsa._engines.blood")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(blood, "draw_rows", draw_rows)
        patch.setattr(blood, "split_seed", split_seed)
        yield
