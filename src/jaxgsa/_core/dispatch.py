"""One definition of a small computation for JAX and for NumPy arrays."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial, wraps
from typing import Any, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core import cpu

# An array of the JAX engine, or one of the compiled engine.
AnyArray: TypeAlias = Array | np.ndarray

# Most elements for which on_either takes JAX arrays to NumPy.
_NUMPY_ELEMENTS = 2**20


def on_either(statistic: Callable[..., Any]) -> Callable[..., Any]:
    """Compile a function of the array module and some arrays, or run it on NumPy arrays.

    The JAX engine passes JAX arrays and gets one compiled program. Small ones in the
    CPU's memory go through NumPy, because the program would cost more than the
    computation, and the results come back as JAX arrays on the same device.
    The compiled engine passes NumPy arrays only, and then nothing is compiled.
    """
    jitted = jax.jit(partial(statistic, jnp))

    def on_host(*arrays: Any) -> Any:
        with np.errstate(divide="ignore", invalid="ignore"):
            return statistic(np, *arrays)

    @wraps(statistic)
    def run(*arrays: Any) -> Any:
        if any(isinstance(a, jax.Array) for a in arrays):
            small = sum(np.size(a) for a in arrays) <= _NUMPY_ELEMENTS
            found = cpu.views(*arrays) if small else None
            if found is None:
                return jitted(*arrays)
            like = cpu.placed(*arrays)
            return jax.tree.map(lambda a: cpu.put(np.asarray(a), like=like), on_host(*found))
        return on_host(*arrays)

    return run
