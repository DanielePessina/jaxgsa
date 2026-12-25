"""One definition of a small computation for JAX and for NumPy arrays."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial, wraps
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def on_either(statistic: Callable[..., Any]) -> Callable[..., Any]:
    """Compile a function of the array module and some arrays, or run it on NumPy arrays.

    The JAX engine passes JAX arrays and gets one compiled program. The compiled
    engine passes NumPy arrays only, and then nothing is compiled.
    """
    jitted = jax.jit(partial(statistic, jnp))

    @wraps(statistic)
    def run(*arrays: Any) -> Any:
        if any(isinstance(a, jax.Array) for a in arrays):
            return jitted(*arrays)
        with np.errstate(divide="ignore", invalid="ignore"):
            return statistic(np, *arrays)

    return run
