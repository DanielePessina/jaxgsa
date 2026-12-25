"""Run every method with both engines, print the times and the largest difference.

    uv run python engines/blood/bench/compare.py [repeats]

Whole ``analyze`` calls in float64, median time after one warm-up call. Close other programs first.
The Sobol intervals differ by design, because the two engines draw other resamples.
"""

import sys
import time
import warnings
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jaxgsa
import numpy as np

INPUTS = 6
PROBLEM = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(INPUTS)})


def model(X: np.ndarray) -> np.ndarray:
    """Return three outputs of a smooth test function, shape ``(n, 3)``."""
    wave = np.sin(6 * X[:, :1]) * np.arange(1, 4)
    return wave + X[:, 1:2] * X[:, 2:3] + 0.3 * X[:, 3:4] ** 2 + 5


def given_data(module: Any, n: int, **options: Any) -> Callable[[Any], Any]:
    """Return a function of the engine that analyses ``n`` random rows with ``module``."""
    X = np.random.default_rng(0).random((n, INPUTS))
    data = jnp.asarray(X), jnp.asarray(model(X))
    return lambda engine: module.analyze(PROBLEM, *data, key=0, verbose=False, engine=engine, **options)


def designed(module: Any, n: int, **options: Any) -> Callable[[Any], Any]:
    """Return a call of ``analyze`` on a design of ``module`` that takes the engine."""
    design = module.sample(PROBLEM, n, seed=0, verbose=False)
    Y = jnp.asarray(model(np.asarray(design.samples)))
    return lambda engine: module.analyze(design, Y, verbose=False, engine=engine, **options)


def timed(call: Callable[[Any], Any], engine: str, repeats: int) -> tuple[float, dict[str, np.ndarray]]:
    """Return the median time in milliseconds and the float arrays of the result."""
    times, arrays = [], {}
    for _ in range(repeats + 1):
        start = time.perf_counter()
        result = call(engine)
        arrays = {k: np.asarray(v) for k, v in vars(result).items() if hasattr(v, "dtype")}
        times.append(1e3 * (time.perf_counter() - start))
    return float(np.median(times[1:])), {k: v for k, v in arrays.items() if v.dtype.kind == "f"}


def main(repeats: int) -> None:
    """Compare every method."""
    small = {"max_centers": 80, "n_folds": 4, "n_outer": 64, "n_inner": 32, "n_variance": 1024}
    calls = {
        "sobol": designed(jaxgsa.sobol, 16384, n_bootstrap=200, key=0),
        "morris": designed(jaxgsa.morris, 256, n_bootstrap=200, key=0),
        "efast": designed(jaxgsa.efast, 1024),
        "borgonovo": given_data(jaxgsa.borgonovo, 2000, n_bootstrap=50),
        "pce": given_data(jaxgsa.pce, 1000, n_bootstrap=50),
        "shapley": given_data(jaxgsa.shapley, 1000, n_bootstrap=50),
        "hdmr": given_data(jaxgsa.hdmr, 1000, n_bootstrap=10),
        "hsic": given_data(jaxgsa.hsic, 500, n_perms=100),
        "vkoga": given_data(jaxgsa.vkoga, 400, **small),
        "optimal_transport": given_data(jaxgsa.optimal_transport, 1000, mode="multivariate"),
        "ot_univariate": given_data(jaxgsa.optimal_transport, 2000, n_bootstrap=100),
        "rank": given_data(jaxgsa.rank, 2000, n_bootstrap=100),
        "pawn": given_data(jaxgsa.pawn, 2000, n_bootstrap=100),
    }
    print(f"{'method':18s} {'jax':>9s} {'blood':>9s}  largest difference")
    for name, call in calls.items():
        (jax_ms, want), (blood_ms, got) = (timed(call, engine, repeats) for engine in ("jax", "blood"))
        gaps = {k: float(np.nanmax(np.abs(want[k] - got[k]), initial=0.0)) for k in want}
        worst = max(gaps, key=lambda k: gaps[k])
        print(f"{name:18s} {jax_ms:6.1f} ms {blood_ms:6.1f} ms  {gaps[worst]:.1e} ({worst})")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    warnings.simplefilter("ignore")
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
