"""Find the optional compiled engine behind ``engine="rust"``.

``import jaxgsa`` loads it with :func:`preload_engine`, so that the first call
does not wait for it. A library that is missing or does not fit this computer
affects neither ``import jaxgsa`` nor ``engine="jax"``.
"""

from __future__ import annotations

import platform
import sys
from contextlib import suppress
from importlib import import_module
from types import ModuleType

_MODULE = "jaxgsa._engines.rust"

ENGINE_NAMES = ("jax", "rust")
"""Every value that ``engine=`` takes."""


def preload_engine() -> None:
    """Import the compiled engine if it works here, and ignore it otherwise.

    :func:`load_engine` imports a failed engine again, so its error has the reason.
    """
    with suppress(Exception):  # a broken library can raise anything
        import_module(_MODULE)


def load_engine(method: str) -> ModuleType:
    """Import the compiled kernels of ``engine="rust"``.

    Args:
        method: Name of the calling method, for the message.

    Returns:
        The module with the kernel functions.

    Raises:
        ImportError: If this installation has no compiled engine, or it does not
            load. jaxgsa never changes to JAX by itself.
    """
    try:
        return import_module(_MODULE)
    except ModuleNotFoundError as err:
        raise ImportError(
            f"{method}: this installation of jaxgsa has no compiled engine 'rust'. It is "
            "experimental and comes only with the wheels on PyPI for macOS 11 or later on Apple "
            "silicon, for Linux with glibc on x86-64 and arm64, and for Windows on x86-64. "
            f"This computer is {sys.platform} {platform.machine()}. Use engine='jax' instead."
        ) from err
    except Exception as err:  # a broken library can raise anything, for example an OSError
        raise ImportError(
            f"{method}: engine='rust' does not load: {err} Use engine='jax' instead."
        ) from err
