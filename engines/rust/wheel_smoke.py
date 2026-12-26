"""Check the compiled engines of an installed jaxgsa wheel.

Usage: ``python engines/rust/wheel_smoke.py [ENGINE ...]`` with the engines that must work, for
example ``blood rust``. Every other compiled engine must give the error of a missing engine.
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np

import jaxgsa
from jaxgsa._core.engines import COMPILED_ENGINES, load_engine


def main(engines: list[str]) -> None:
    """Run a method without BLAS and one with it on each engine, and compare with JAX."""
    assert jaxgsa.__file__ is not None
    package = Path(jaxgsa.__file__).resolve()
    assert "site-packages" in package.parts, package
    assert package.is_relative_to(Path(sys.prefix).resolve()), package

    problem = jaxgsa.Problem.from_dict({"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)})
    X = np.random.default_rng(0).uniform(-1, 1, (512, 2))
    Y = X[:, 0] + 2 * X[:, 1]
    options: dict[str, Any] = {"n_bootstrap": 10, "key": 0, "verbose": False}
    methods: dict[str, Any] = {"delta": jaxgsa.borgonovo.analyze, "S1": jaxgsa.pce.analyze}
    for name in COMPILED_ENGINES:
        if name not in engines:
            try:
                load_engine(name, "smoke")
            except ImportError as err:
                assert f"no compiled engine {name!r}" in str(err), err
                print(f"{name}: not in this wheel")
                continue
            raise AssertionError(f"the engine {name!r} is here, but must not be")
        module = load_engine(name, "smoke")
        for field, analyze in methods.items():
            want, got = (analyze(problem, X, Y, engine=e, **options) for e in ("jax", name))
            assert (want.engine, got.engine) == ("jax", name)
            np.testing.assert_allclose(getattr(got, field), getattr(want, field), atol=1e-3)
            assert np.isfinite(getattr(got, f"{field}_conf")).all()
        print(f"{name}: works, from {module.__file__}")


if __name__ == "__main__":
    main(sys.argv[1:])
