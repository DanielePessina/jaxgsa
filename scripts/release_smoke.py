"""Check public workflows against an installed wheel, outside the checkout.

With the argument ``engine``, the compiled engine must also work. With ``pure``, it must be absent
and ``engine="blood"`` must give the clear error.
"""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
import numpy as np
import xarray as xr

import jaxgsa


def check_engine(expected: str) -> None:
    """Run ``engine="blood"``, or check that this installation refuses it.

    Args:
        expected: ``"engine"`` or ``"pure"``.
    """
    problem = jaxgsa.Problem.from_dict({"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)})
    X = jnp.asarray(jaxgsa.sampling.monte_carlo(problem, 512, seed=3))
    Y = X[:, 0] + 2 * X[:, 1]
    # The import of jaxgsa loads the engine, or stays silent without it.
    assert ("jaxgsa._engines.blood" in sys.modules) == (expected == "engine")
    want = jaxgsa.borgonovo.analyze(problem, X, Y, engine="jax", verbose=False)
    if expected == "pure":
        try:
            jaxgsa.borgonovo.analyze(problem, X, Y, engine="blood", verbose=False)
        except ImportError as err:
            assert "no compiled engine 'blood'" in str(err) and "Linux with glibc" in str(err), err
            print(f"The pure wheel refuses the engine: {err}")
            return
        raise AssertionError("the pure wheel has an engine")
    got = jaxgsa.borgonovo.analyze(problem, X, Y, engine="blood", verbose=False)
    assert isinstance(got, jaxgsa.borgonovo.BorgonovoResult)
    assert isinstance(want, jaxgsa.borgonovo.BorgonovoResult)
    np.testing.assert_allclose(got.delta, want.delta, rtol=1e-3)
    print("The compiled engine works")


def main() -> None:
    """Verify installation, persisted sampling, analytical indices, and export."""
    assert jaxgsa.__file__ is not None
    package_path = Path(jaxgsa.__file__).resolve()
    assert package_path.is_relative_to(Path(sys.prefix).resolve()), package_path
    problem = jaxgsa.Problem.from_dict({"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)})
    expected = np.array([0.2, 0.8])  # Var(x1 + 2*x2), independent equal variances.

    with TemporaryDirectory() as directory:
        design = jaxgsa.sobol.sample(problem, n_samples=2048, seed=17, verbose=False)
        design_path = Path(directory) / "design.npz"
        design.save(design_path)
        loaded = jaxgsa.sobol.SobolSamples.load(design_path)
        np.testing.assert_array_equal(loaded.samples, design.samples)
        outputs = jnp.asarray(loaded.samples[:, 0] + 2 * loaded.samples[:, 1])
        result = jaxgsa.sobol.analyze(loaded, outputs, verbose=False)
        assert isinstance(result, jaxgsa.sobol.SobolResult)
        np.testing.assert_allclose(result.S1, expected, atol=0.015, rtol=0)
        np.testing.assert_allclose(result.ST, expected, atol=0.015, rtol=0)
        dataset = result.to_dataset()
        dataset_path = Path(directory) / "indices.nc"
        dataset.to_netcdf(dataset_path, engine="scipy")
        with xr.open_dataset(dataset_path, engine="scipy") as restored:
            xr.testing.assert_allclose(restored, dataset)

    inputs = jnp.asarray(jaxgsa.sampling.monte_carlo(problem, 64, seed=19))
    outputs = inputs[:, 0] + 2 * inputs[:, 1]
    surrogate = jaxgsa.pce.analyze(problem, inputs, outputs, order=1, verbose=False)
    assert isinstance(surrogate, jaxgsa.pce.PCEResult)
    held_out = jnp.asarray(jaxgsa.sampling.monte_carlo(problem, 16, seed=23))
    np.testing.assert_allclose(
        surrogate.predict(held_out), held_out[:, 0] + 2 * held_out[:, 1], atol=1e-5, rtol=1e-5
    )
    np.testing.assert_allclose(surrogate.S1, expected, atol=1e-5, rtol=0)
    if len(sys.argv) > 1:
        check_engine(sys.argv[1])
    print(f"Installed-wheel workflows passed: {package_path}")


if __name__ == "__main__":
    main()
