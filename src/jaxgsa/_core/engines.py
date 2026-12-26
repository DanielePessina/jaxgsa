"""Find the optional compiled engines behind ``engine="blood"`` and ``engine="rust"``.

``import jaxgsa`` loads them with :func:`preload_engines`, so that the first call
does not wait for it. A library that is missing or does not fit this computer
affects neither ``import jaxgsa`` nor ``engine="jax"``.
"""

from __future__ import annotations

import platform
import sys
from contextlib import suppress
from importlib import import_module
from types import ModuleType

# The module of each engine name. An engine can move to its own package with a change here.
_ENGINES = {"blood": "jaxgsa._engines.blood", "rust": "jaxgsa._engines.rust"}

COMPILED_ENGINES = tuple(_ENGINES)
"""The engines that run compiled CPU kernels on NumPy arrays."""

ENGINE_NAMES = ("jax", *COMPILED_ENGINES)
"""Every value that ``engine=`` takes."""

# Where each engine comes from, for the message of a missing one.
_SOURCES = {
    "blood": (
        "It is experimental and comes only with the wheels on PyPI for macOS 15 or later on Apple "
        "silicon and for Linux with glibc on x86-64 and arm64."
    ),
    "rust": (
        "It is experimental and no wheel on PyPI has it. Build it from a source checkout with "
        "engines/rust/build.py, on macOS 15 or later on Apple silicon, Linux with glibc on x86-64 "
        "and arm64, or Windows on x86-64."
    ),
}


def preload_engines() -> None:
    """Import every engine that works here, and ignore the others.

    :func:`load_engine` imports a failed engine again, so its error has the reason.
    """
    for module in _ENGINES.values():
        with suppress(Exception):  # a broken library can raise anything
            import_module(module)


def load_engine(name: str, method: str) -> ModuleType:
    """Import the compiled kernels of an engine.

    Args:
        name: Name of the engine, one of :data:`COMPILED_ENGINES`.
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
            f"{method}: this installation of jaxgsa has no compiled engine {name!r}. "
            f"{_SOURCES[name]} This computer is {sys.platform} {platform.machine()}. "
            "Use engine='jax' instead."
        ) from err
    except Exception as err:  # a broken library can raise anything, for example an OSError
        raise ImportError(
            f"{method}: engine={name!r} does not load: {err} Use engine='jax' instead."
        ) from err
