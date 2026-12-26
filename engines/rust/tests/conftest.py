"""Run every kernel test with each compiled engine, and jaxgsa's references in double precision."""

from importlib import import_module

import jax
import pytest
from jaxgsa._core.engines import COMPILED_ENGINES

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=COMPILED_ENGINES)
def gb(request):
    """Return the kernels of one compiled engine. Skip the test if the engine does not load here."""
    try:
        return import_module(f"jaxgsa._engines.{request.param}")
    except (ImportError, OSError) as err:
        pytest.skip(f"the compiled engine {request.param!r} does not load here: {err}")
