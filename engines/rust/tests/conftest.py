"""Give the tests the kernels, and run jaxgsa's references in double precision."""

import jax
import pytest
from jaxgsa._core.engines import load_engine

jax.config.update("jax_enable_x64", True)


@pytest.fixture
def rust():
    """Return the kernels of the engine. Skip the test if it does not load here."""
    try:
        return load_engine("tests")
    except ImportError as err:
        pytest.skip(str(err))
