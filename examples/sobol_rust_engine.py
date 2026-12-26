"""One Sobol workflow on two engines. Only the ``engine`` keyword changes.

``engine="rust"`` comes with the jaxgsa wheels for macOS (Apple silicon), Linux and Windows only.
"""

import time

import jax.numpy as jnp
import numpy as np

import jaxgsa

TIMES = np.linspace(0.0, 5.0, 50)

problem = jaxgsa.Problem.from_dict({"dose": (50.0, 150.0), "k": (0.1, 1.0), "volume": (5.0, 20.0)})


def concentration(X: np.ndarray) -> np.ndarray:
    """An ordinary NumPy model: drug concentration at 50 times, shape ``(n, 50)``."""
    dose, k, volume = X.T[:, :, None]
    return dose / volume * np.exp(-k * TIMES)


design = jaxgsa.sobol.sample(problem, base_n=4096, seed=0, verbose=False)
Y = jnp.asarray(concentration(np.asarray(design.samples)))

for engine in ("jax", "rust"):
    for _ in range(2):  # the first call includes compilation and loading
        start = time.perf_counter()
        result = jaxgsa.sobol.analyze(
            design, Y, n_bootstrap=1000, key=0, verbose=False, engine=engine
        )
        table = result.to_pandas()
        elapsed = time.perf_counter() - start
    print(f"\nengine={engine!r}: {1e3 * elapsed:.0f} ms, analyze and to_pandas")
    print(table.tail(3).to_string())
