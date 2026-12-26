"""Check the compiled engine of an installed jaxgsa wheel.

Usage: ``python engines/rust/wheel_smoke.py engine|pure``. With ``engine``, the engine must work.
With ``pure``, it must be absent, and loading it must give the error of a missing engine.
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np

import jaxgsa
from jaxgsa._core.engines import load_engine


def main(expected: str) -> None:
    """Run a method without BLAS and one with it on the engine, and compare with JAX.

    Args:
        expected: ``"engine"`` or ``"pure"``.
    """
    assert jaxgsa.__file__ is not None
    package = Path(jaxgsa.__file__).resolve()
    assert "site-packages" in package.parts, package
    assert package.is_relative_to(Path(sys.prefix).resolve()), package

    if expected == "pure":
        try:
            load_engine("smoke")
        except ImportError as err:
            assert "no compiled engine 'rust'" in str(err), err
            print("The engine is not in this wheel")
            return
        raise AssertionError("the pure wheel has an engine")

    assert expected == "engine", expected
    problem = jaxgsa.Problem.from_dict({"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)})
    X = np.random.default_rng(0).uniform(-1, 1, (512, 2))
    Y = X[:, 0] + 2 * X[:, 1]
    options: dict[str, Any] = {"n_bootstrap": 10, "key": 0, "verbose": False}
    methods: dict[str, Any] = {"delta": jaxgsa.borgonovo.analyze, "S1": jaxgsa.pce.analyze}
    for field, analyze in methods.items():
        want, got = (analyze(problem, X, Y, engine=e, **options) for e in ("jax", "rust"))
        assert (want.engine, got.engine) == ("jax", "rust")
        np.testing.assert_allclose(getattr(got, field), getattr(want, field), atol=1e-3)
        assert np.isfinite(getattr(got, f"{field}_conf")).all()
    print(f"The engine works, from {load_engine('smoke').__file__}")


if __name__ == "__main__":
    main(*sys.argv[1:])
