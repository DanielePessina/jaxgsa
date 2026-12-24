"""Run the reference calculations of jaxgsa in double precision."""

import jax

jax.config.update("jax_enable_x64", True)
