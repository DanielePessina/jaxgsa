"""What the tests of the compiled engines share.

``ENGINE_PARAMS`` gives a test one parameter for each compiled engine and skips an
engine that does not load here. ``recorded_warnings`` records the warnings of a call.

A compiled engine and JAX draw different resamples for one key. To compare their
intervals draw by draw, a test runs the compiled engine inside :func:`jax_draws`,
which replaces its two random functions by the ones that the JAX engine uses. The
real draws have their own tests, in ``test_blood_draws.py``.
"""

import contextlib
import importlib
import warnings
from collections.abc import Iterator
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa._core.bootstrap import chain_keys, draw_row_matrix, draw_rows
from jaxgsa._core.engines import COMPILED_ENGINES


def _load(name: str) -> ModuleType | str:
    """Return the module of an engine, or the reason why it does not load."""
    try:
        return importlib.import_module(f"jaxgsa._engines.{name}")
    except (ImportError, OSError) as err:
        return str(err)


_LOADED = {name: _load(name) for name in COMPILED_ENGINES}

AVAILABLE = {name: found for name, found in _LOADED.items() if isinstance(found, ModuleType)}
"""The module of each compiled engine that loads here."""

ENGINE_PARAMS = [
    pytest.param(
        name,
        marks=pytest.mark.skipif(
            name not in AVAILABLE,
            reason=f"the compiled engine {name!r} does not load here: {found}",
        ),
    )
    for name, found in _LOADED.items()
]
"""A parameter for each compiled engine, skipped without its library."""

# For a test that runs with each engine (JAX and each available compiled engine).
ENGINES = ["jax", *ENGINE_PARAMS]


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
    "hdmr": {"rows": _replicate_rows_of},
    "hsic": {"split": _fold},
    "morris": {"rows": draw_row_matrix},
    "optimal_transport": {"rows": draw_row_matrix},
    "pawn": {"rows": _replicate_rows_of},
    "pce": {"rows": _replicate_rows_of},
    "rank": {},
    "shapley": {"rows": _replicate_rows_of},
}


@contextlib.contextmanager
def jax_draws(method: str):
    """Run every compiled engine with the resamples that ``method`` draws with JAX."""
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
        for module in AVAILABLE.values():
            patch.setattr(module, "draw_rows", draw_rows)
            patch.setattr(module, "split_seed", split_seed)
        yield
