"""Find the optional compiled engines behind ``engine="blood"``.

jaxgsa imports an engine on first use. So a library that is missing or does
not fit this computer affects neither ``import jaxgsa`` nor ``engine="jax"``.
"""

from __future__ import annotations

import platform
import sys
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.moments import power_of_two_scale

if TYPE_CHECKING:
    from jaxgsa._core.host import Columns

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


def host_outputs(Y: Array | np.ndarray, method: str) -> np.ndarray:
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


def scaled_outputs(
    Y: Array | np.ndarray, method: str, *, only_down: bool = False, columns: Columns | None = None
) -> np.ndarray:
    """Return :func:`host_outputs` with each column times a power of 2.

    The spread of a column is then near 1, so its squares neither overflow nor
    vanish. For an index that does not depend on the scale of the output.

    Args:
        Y: Model outputs, samples first.
        method: Name of the calling method, for the message.
        only_down: Leave columns with a small spread as they are.
        columns: The scan of ``Y``. With it, nothing runs in JAX.

    Returns:
        The scaled outputs on the host.
    """
    values = host_outputs(Y, method)
    if columns is None:
        scale = np.asarray(power_of_two_scale(Y, axis=0))
    else:
        scale = columns.power_of_two_scale().reshape(Y.shape[1:])
    scale = np.minimum(scale, 1) if only_down else scale
    return values if (scale == 1).all() else values * scale.astype(values.dtype)
