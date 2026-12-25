"""Find the optional compiled engines behind ``engine="blood"``.

jaxgsa imports an engine on first use. So a library that is missing or does
not fit this computer affects neither ``import jaxgsa`` nor ``engine="jax"``.
"""

from __future__ import annotations

import platform
import sys
from importlib import import_module
from types import ModuleType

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
