"""Tests for core fixes: netCDF bool attributes, stacklevels, chunk-size types."""

import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

import jaxgsa
from jaxgsa._core.result import _attr_value
from jaxgsa.benchmarks.ishigami import PROBLEM, evaluate

_THIS_FILE = str(Path(__file__).resolve())


def _data(n: int = 400) -> tuple[jnp.ndarray, jnp.ndarray]:
    X = jnp.asarray(jaxgsa.sampling.monte_carlo(PROBLEM, n, seed=1))
    return X, evaluate(X)


def test_attr_value_bool_becomes_int():
    assert _attr_value(True) == 1
    assert type(_attr_value(True)) is int
    assert _attr_value(np.bool_(False)) == 0
    assert _attr_value(jnp.asarray(True)) == 1
    assert _attr_value("text") == "text"


@pytest.mark.parametrize("method", ["pce", "hdmr", "shapley"])
def test_netcdf_roundtrip_scipy_engine(method, tmp_path):
    X, Y = _data()
    result = getattr(jaxgsa, method).analyze(PROBLEM, X, Y, verbose=False)
    ds = result.to_dataset()
    for value in ds.attrs.values():
        assert not isinstance(value, bool)
    path = tmp_path / f"{method}.nc"
    ds.to_netcdf(path, engine="scipy")
    back = xr.load_dataset(path, engine="scipy")
    for key in ("streamed", "include_correlative"):
        if key in ds.attrs:
            assert int(back.attrs[key]) == int(ds.attrs[key])


def test_netcdf_roundtrip_ot(tmp_path):
    X, Y = _data()
    result = jaxgsa.optimal_transport.analyze(PROBLEM, X, Y, verbose=False)
    path = tmp_path / "ot.nc"
    result.to_dataset().to_netcdf(path, engine="scipy")
    xr.load_dataset(path, engine="scipy")


def _constant_output(n: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    X, Y = _data(n)
    return X, jnp.stack([Y, jnp.ones_like(Y)], axis=-1)


@pytest.mark.parametrize("method", ["hdmr", "pce", "shapley"])
def test_zero_variance_warning_points_at_caller(method):
    X, Y = _constant_output(400)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(jaxgsa, method).analyze(PROBLEM, X, Y, verbose=False)
    zero = [w for w in caught if "zero variance" in str(w.message) or "constant" in str(w.message)]
    assert zero, [str(w.message) for w in caught]
    assert all(w.filename == _THIS_FILE for w in zero)


def test_efast_constant_slice_warns_once():
    e = jaxgsa.efast.sample(PROBLEM, n_per_curve=129, seed=0, verbose=False)
    Y = jnp.stack([evaluate(jnp.asarray(e.samples)), jnp.ones(len(e.samples))], axis=-1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jaxgsa.efast.analyze(e, Y, verbose=False)
    zero = [w for w in caught if "zero" in str(w.message) and "variance" in str(w.message)]
    assert len(zero) == 1, [str(w.message) for w in zero]


def test_shapley_drop_names_shapley():
    X, Y = _data()
    Y = Y.at[3].set(jnp.nan)
    for backend in ("pce", "hdmr"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            jaxgsa.shapley.analyze(
                PROBLEM, X, Y, backend=backend, on_invalid="drop", verbose=False
            )
        dropped = [str(w.message) for w in caught if "dropped" in str(w.message)]
        assert dropped
        assert all(m.startswith("jaxgsa.shapley.analyze") for m in dropped), dropped
