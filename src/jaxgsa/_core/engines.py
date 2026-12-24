"""Find the optional compiled engines behind ``engine="blood"``.

The kernels live in a separate package, ``jaxgsa-blood``, with one wheel per
platform. jaxgsa imports it on first use.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Callable
from functools import partial
from importlib.metadata import entry_points
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.bootstrap import draw_width, map_draws
from jaxgsa._core.moments import power_of_two_scale

# The version of the kernel functions that the ``_blood.py`` adapters call. When a function, its
# arguments or its result change, raise it together with ``JAXGSA_INTERFACE`` and the second part
# of the version of the engine package. So interface 1 is jaxgsa-blood 0.1.*, and the extra of a
# released jaxgsa never installs an engine with another interface.
INTERFACE = 1

# Engines by the name a user types: the package, and the platforms it has wheels for.
_ENGINES = {
    "blood": (
        "jaxgsa-blood",
        {("darwin", "arm64"), ("linux", "x86_64"), ("linux", "aarch64")},
    )
}


def load_engine(name: str, method: str) -> ModuleType:
    """Import the compiled kernels of an engine.

    An engine is a package with an entry point ``name`` in the group
    ``jaxgsa.engines``. The entry point is a module with the kernel functions
    and the integer ``JAXGSA_INTERFACE``.

    Args:
        name: Name of the engine, as in ``engine="blood"``.
        method: Name of the calling method, for the message.

    Returns:
        The module.

    Raises:
        ImportError: If the package is missing, does not load, or has another
            interface version. jaxgsa never changes to JAX by itself.
    """
    package, platforms = _ENGINES[name]
    use_jax = "Use engine='jax' instead."
    found = next(iter(entry_points(group="jaxgsa.engines", name=name)), None)
    if found is None:
        here = (sys.platform, platform.machine())
        if here not in platforms:
            raise ImportError(
                f"{method}: engine={name!r} needs {package}, which has no version for "
                f"{' '.join(here)}. {use_jax}"
            )
        raise ImportError(
            f"{method}: engine={name!r} needs {package}, which is not on PyPI yet. "
            f"Build it as engines/{name}/README.md in the jaxgsa repository says. {use_jax}"
        )
    try:
        module = found.load()
    except Exception as err:  # a broken package can raise anything, for example a SyntaxError
        raise ImportError(
            f"{method}: engine={name!r}: {package} does not load: {err} {use_jax}"
        ) from err
    version = getattr(module, "JAXGSA_INTERFACE", None)
    if version != INTERFACE:
        raise ImportError(
            f"{method}: {package} has interface version {version}, and this jaxgsa needs "
            f"{INTERFACE}. Update jaxgsa and {package} together. {use_jax}"
        )
    return module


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
