"""What the tests of the compiled engine share.

``needs_rust`` skips a test where the engine does not load. ``recorded_warnings`` records
the warnings of a call.

The compiled engine and JAX draw different resamples for one key. To compare their
intervals draw by draw, a test runs the compiled engine inside :func:`jax_draws`,
which replaces its two random functions by the ones that the JAX engine uses. The
real draws have their own tests, in ``test_engine_draws.py``.
"""

import contextlib
import warnings
from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa._core.bootstrap import chain_keys, draw_row_matrix, draw_rows
from jaxgsa._core.engines import load_engine

RUST: Any = None
"""The module of the compiled engine, or None if it does not load here."""
_reason = ""
try:
    RUST = load_engine("tests")
except ImportError as err:
    _reason = str(err)

needs_rust = pytest.mark.skipif(RUST is None, reason=_reason)

# For a test that runs with each engine.
ENGINES = ["jax", pytest.param("rust", marks=needs_rust)]


@contextlib.contextmanager
def recorded_warnings() -> Iterator[list[warnings.WarningMessage]]:
    """Record every warning, except those about the compile cache that test processes share."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message="Error (read|writ)ing persistent")
        yield caught


def _key(seed: Any) -> jax.Array:
    return seed if isinstance(seed, jax.Array) else jax.random.key(seed)


def _fold(key: jax.Array, count: int) -> list[jax.Array]:
    return [jax.random.fold_in(key, i) for i in range(count)]


def _replicate_rows_of(key: jax.Array, count: int, n: int) -> jax.Array:
    """The rows that ``bootstrap_draws`` gives its replicates, ``(count, n)``."""
    return jax.lax.map(lambda sub: draw_rows(sub, n), chain_keys(key, count))


# How each JAX engine draws its resamples, and how it splits its key.
_METHODS: dict[str, dict[str, Any]] = {
    "borgonovo": {"rows": draw_row_matrix},
    "dgsm": {"rows": draw_row_matrix},
    "hdmr": {"rows": _replicate_rows_of},
    "hsic": {"split": _fold},
    "kucherenko": {"rows": draw_row_matrix},
    "morris": {"rows": draw_row_matrix},
    "optimal_transport": {"rows": draw_row_matrix},
    "pawn": {"rows": _replicate_rows_of},
    "pce": {"rows": _replicate_rows_of},
    "rank": {},
    "shapley": {"rows": _replicate_rows_of},
}


@contextlib.contextmanager
def jax_draws(method: str):
    """Run the compiled engine with the resamples that ``method`` draws with JAX."""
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

    with pytest.MonkeyPatch.context() as patch:
        if RUST is not None:
            patch.setattr(RUST, "draw_rows", draw_rows)
            patch.setattr(RUST, "split_seed", split_seed)
        yield
