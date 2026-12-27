"""Time Sobol, PCE, HDMR and Morris with one engine on the same examples.

Run one engine per process, so their libraries and JAX caches do not mix:

    uv run python engines/rust/bench/methods.py --engine jax
    uv run python engines/rust/bench/methods.py --engine rust --lib /path/to/libjaxgsa_rust.dylib

With ``--lib``, the library is copied to ``src/jaxgsa/_engines/rust`` before jaxgsa is imported.
Without it, the run uses the library that is there.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "src/jaxgsa/_engines/rust"


def _place_library(lib: str) -> None:
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    shutil.copy2(lib, ENGINE / f"libjaxgsa_rust{suffix}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("jax", "rust"), required=True)
    parser.add_argument("--lib", help="library to load for the rust engine")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.lib:
        if args.engine == "jax":
            parser.error("--lib needs --engine rust")
        _place_library(args.lib)

    import jax
    import jax.numpy as jnp
    import numpy as np

    import jaxgsa

    jax.config.update("jax_enable_x64", True)
    engine = args.engine
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(6)})

    def model(x: np.ndarray) -> np.ndarray:
        wave = np.sin(6 * x[:, :1]) * np.arange(1, 4)
        return wave + x[:, 1:2] * x[:, 2:3] + 0.3 * x[:, 3:4] ** 2 + 5

    rng = np.random.default_rng(0)
    x_given = rng.random((1000, 6))
    y_given = jnp.asarray(model(x_given))
    morris_design = jaxgsa.morris.sample(problem, 256, seed=0, verbose=False)
    morris_y = jnp.asarray(model(np.asarray(morris_design.samples)))

    def sobol(n: int, outputs: int):
        design = jaxgsa.sobol.sample(problem, n, seed=0, verbose=False)
        y = jnp.asarray(model(np.asarray(design.samples))[:, :outputs])
        return lambda: jaxgsa.sobol.analyze(
            design, y, n_bootstrap=200, key=0, verbose=False, engine=engine
        )

    calls = {
        "sobol_small": sobol(1024, 1),
        "sobol_large": sobol(16384, 3),
        "morris": lambda: jaxgsa.morris.analyze(
            morris_design, morris_y, n_bootstrap=200, key=0, verbose=False, engine=engine
        ),
        "pce": lambda: jaxgsa.pce.analyze(
            problem, x_given, y_given, n_bootstrap=50, key=0, verbose=False, engine=engine
        ),
        "hdmr": lambda: jaxgsa.hdmr.analyze(
            problem, x_given, y_given, n_bootstrap=10, key=0, verbose=False, engine=engine
        ),
    }
    fields = {
        "sobol_small": ("S1",),
        "sobol_large": ("S1",),
        "morris": ("mu", "mu_star", "sigma"),
        "pce": ("S1", "ST"),
        "hdmr": ("S", "ST"),
    }
    results: dict[str, dict[str, float]] = {}
    for name, call in calls.items():
        start = time.perf_counter()
        first = call()
        first_ms = 1e3 * (time.perf_counter() - start)
        times = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            again = call()
            times.append(1e3 * (time.perf_counter() - start))
        for field in fields[name]:
            a, b = np.asarray(getattr(first, field)), np.asarray(getattr(again, field))
            assert np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True), (name, field)
        results[name] = {
            "first_ms": round(first_ms, 2),
            "repeat_ms": round(statistics.median(times), 2),
        }
    print(json.dumps({"engine": args.engine, "results": results}))


if __name__ == "__main__":
    sys.exit(main())
