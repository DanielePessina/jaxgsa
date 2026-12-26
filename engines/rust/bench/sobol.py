"""Time Sobol's full ``analyze`` call with one engine on the same examples.

Run one engine per process, so their libraries and JAX caches do not mix:

    uv run python engines/rust/bench/sobol.py --engine jax
    uv run python engines/rust/bench/sobol.py --engine blood --lib /path/to/libjaxgsa_blood.dylib
    uv run python engines/rust/bench/sobol.py --engine rust --lib /path/to/libjaxgsa_blood.dylib

With ``--lib``, the library is copied to ``src/jaxgsa/_engines/blood`` before jaxgsa is imported.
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
LIB_DIR = ROOT / "src/jaxgsa/_engines/blood"


def _place_library(lib: str) -> None:
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    shutil.copy2(lib, LIB_DIR / f"libjaxgsa_blood{suffix}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("jax", "blood", "rust"), required=True)
    parser.add_argument("--lib", help="library to load for the blood or rust engine")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.lib:
        _place_library(args.lib)

    import jax
    import jax.numpy as jnp
    import numpy as np

    import jaxgsa

    jax.config.update("jax_enable_x64", True)
    engine = "blood" if args.engine in ("blood", "rust") else "jax"
    problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(6)})

    def model(x: np.ndarray) -> np.ndarray:
        wave = np.sin(6 * x[:, :1]) * np.arange(1, 4)
        return wave + x[:, 1:2] * x[:, 2:3] + 0.3 * x[:, 3:4] ** 2 + 5

    cases = {
        "small_single": (1024, lambda x: model(x)[:, :1]),
        "large_multi": (16384, model),
    }
    results: dict[str, dict[str, float]] = {}
    for name, (n, fn) in cases.items():
        design = jaxgsa.sobol.sample(problem, n, seed=0, verbose=False)
        Y = jnp.asarray(fn(np.asarray(design.samples)))
        kwargs = {"n_bootstrap": 200, "key": 0, "verbose": False, "engine": engine}

        start = time.perf_counter()
        first = jaxgsa.sobol.analyze(design, Y, **kwargs)
        first_ms = 1e3 * (time.perf_counter() - start)
        times = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            again = jaxgsa.sobol.analyze(design, Y, **kwargs)
            times.append(1e3 * (time.perf_counter() - start))
        s1 = np.asarray(first.S1)
        assert np.allclose(s1, np.asarray(again.S1), rtol=1e-6, atol=1e-9)
        results[name] = {
            "first_ms": round(first_ms, 2),
            "repeat_ms": round(statistics.median(times), 2),
        }
    print(json.dumps({"engine": args.engine, "results": results}))


if __name__ == "__main__":
    sys.exit(main())
