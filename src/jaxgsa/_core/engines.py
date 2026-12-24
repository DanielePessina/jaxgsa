"""Find the optional compiled engines behind ``engine="blood"``.

jaxgsa imports an engine on first use. So a library that is missing or does
not fit this computer affects neither ``import jaxgsa`` nor ``engine="jax"``.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Callable
from functools import partial
from importlib import import_module
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.bootstrap import draw_width, map_draws
from jaxgsa._core.moments import power_of_two_scale

# The module of each engine name. An engine can move to its own package with a change here.
_ENGINES = {"blood": "jaxgsa._engines.blood"}


def load_engine(name: str, method: str) -> ModuleType:
    """Import the compiled kernels of an engine.

    Args:
        name: Name of the engine, as in ``engine="blood"``.
        method: Name of the calling method, for the message.

    Returns:
        The module with the kernel functions.

    Raises:
        ImportError: If this installation has no such engine, or it does not
            load. jaxgsa never changes to JAX by itself.
    """
    try:
        return import_module(_ENGINES[name])
    except ModuleNotFoundError as err:
        raise ImportError(
            f"{method}: this installation of jaxgsa has no compiled engine {name!r}. It is "
            "experimental and comes only with the wheels on PyPI for macOS on Apple silicon and "
            "for Linux with glibc on x86-64 and arm64. This computer is "
            f"{sys.platform} {platform.machine()}. Use engine='jax' instead."
        ) from err
    except Exception as err:  # a broken library can raise anything, for example an OSError
        raise ImportError(
            f"{method}: engine={name!r} does not load: {err} Use engine='jax' instead."
        ) from err


def host_outputs(Y: Array, method: str) -> np.ndarray:
    """Return ``Y`` as a NumPy array of a dtype the kernels have. Integers become floats.

    A non-finite value needs no care here. The kernels make every index of
    its output NaN, as the JAX kernels do.

    Args:
        Y: Model outputs.
        method: Name of the calling method, for the message.

    Returns:
        ``Y`` on the host.

    Raises:
        ValueError: If the dtype is float16 or another that the kernels lack.
    """
    if not jnp.issubdtype(Y.dtype, jnp.inexact):
        Y = Y.astype(jnp.result_type(Y, float))
    if Y.dtype not in (jnp.float32, jnp.float64):
        raise ValueError(
            f"{method}: engine='blood' needs float32 or float64 outputs, got {Y.dtype}"
        )
    return np.asarray(Y)


def scaled_outputs(Y: Array, method: str, *, only_down: bool = False) -> np.ndarray:
    """Return :func:`host_outputs` with each column times a power of 2.

    The spread of a column is then near 1, so its squares neither overflow nor
    vanish. For an index that does not depend on the scale of the output.

    Args:
        Y: Model outputs, samples first.
        method: Name of the calling method, for the message.
        only_down: Leave columns with a small spread as they are.

    Returns:
        The scaled outputs on the host.
    """
    values = host_outputs(Y, method)
    scale = np.asarray(power_of_two_scale(Y, axis=0))
    scale = np.minimum(scale, 1) if only_down else scale
    return values if (scale == 1).all() else values * scale.astype(values.dtype)


@partial(jax.jit, static_argnames=("draw", "n", "width"))
def _draw_block(draw: Callable[[Array, int], Array], keys: Array, n: int, width: int) -> Array:
    """Draw the rows of every key, shape ``(len(keys), m)``."""
    return map_draws(lambda key: draw(key, n), keys, width)


def over_row_draws(
    draw: Callable[[Array, int], Array],
    keys: Array,
    n: int,
    kernel: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Draw the rows of every resample in JAX and run a kernel on them, block by block.

    Args:
        draw: Function of a key and ``n`` that returns ``int32`` rows. It must
            be a module-level function, because it is part of the jit key.
        keys: One PRNG key per resample, shape ``(R,)``.
        n: Number of rows of the sample.
        kernel: Function of the rows ``(r, m)`` of some resamples that returns
            their results, resamples first.

    Returns:
        The results of all resamples.
    """
    # The rows of one block may use a quarter of the memory budget.
    block = int(max(1, min(keys.shape[0], get_memory_budget() / 4 / (4 * n))))
    width = draw_width(keys[0], block, n)
    return np.concatenate(
        [
            kernel(np.asarray(_draw_block(draw, keys[at : at + block], n, width)))
            for at in range(0, keys.shape[0], block)
        ]
    )
