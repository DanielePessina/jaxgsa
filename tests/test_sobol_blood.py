"""The ``engine="blood"`` of ``sobol.analyze`` against the JAX kernels.

The comparison tests need the ``jaxgsa-blood`` package, which is not a
dependency. Without it they are skipped. The argument checks always run.
"""

import importlib
import re
import sys
import warnings
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa.benchmarks import sobol_g
from jaxgsa.sobol import SobolResult

try:
    importlib.import_module("jaxgsa_blood")
    _MISSING = False
except (ImportError, OSError):
    _MISSING = True
needs_blood = pytest.mark.skipif(_MISSING, reason="jaxgsa-blood is not installed")

FIELDS = ("S1", "ST", "S2", "variance", "S1_conf", "ST_conf", "S2_conf")


def _design(second: bool = False, n: int = 256):
    return jaxgsa.sobol.sample(
        sobol_g.PROBLEM, base_n=n, calc_second_order=second, seed=1, verbose=False
    )


def _outputs(design, shape: tuple[int, ...], dtype: str):
    X = jnp.asarray(design.samples)
    c = jnp.arange(1, 1 + int(np.prod(shape)))
    Y = sobol_g.evaluate(X)[:, None] * c + X[:, 2, None] * jnp.sin(c)
    return Y.reshape(-1, *shape).astype(dtype)


def _run(
    design, Y, engine: Literal["jax", "blood"], **kwargs: Any
) -> tuple[SobolResult, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # Not from the engines: two test processes share one compile cache.
        warnings.filterwarnings("ignore", message="Error (read|writ)ing persistent")
        r = jaxgsa.sobol.analyze(design, Y, verbose=False, engine=engine, **kwargs)
    assert isinstance(r, SobolResult)
    return r, [str(w.message) for w in caught]


def _compare(design, Y, conf_tol: float | None = 0.15, **kwargs: Any) -> list[str]:
    """Assert equal fields and equal warnings, and return the warnings."""
    ref, ref_warnings = _run(design, Y, "jax", **kwargs)
    got, got_warnings = _run(design, Y, "blood", **kwargs)
    tol = 1e-9 if Y.dtype == jnp.float64 else 1e-4
    for name in FIELDS:
        a, b = getattr(ref, name), getattr(got, name)
        assert (a is None) == (b is None), name
        if a is None:
            continue
        assert (a.shape, a.dtype) == (b.shape, b.dtype), name
        a, b = np.asarray(a), np.asarray(b)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=name)
        if name.endswith("_conf"):  # other random draws: compare to the width
            gap = np.abs(a - b)[np.isfinite(a)]
            width = np.broadcast_to(a[1] - a[0], a.shape)[np.isfinite(a)]
            if conf_tol is not None:
                assert np.all(gap <= conf_tol * width + tol), name
        else:
            np.testing.assert_allclose(b, a, atol=tol, rtol=tol, err_msg=name)
    assert ref.invalid == got.invalid
    if ref.ci is not None:
        assert got.ci is not None and got.ci.n_bootstrap == ref.ci.n_bootstrap
    assert [re.sub(r"\d+", "#", w) for w in got_warnings] == [
        re.sub(r"\d+", "#", w) for w in ref_warnings
    ]
    return ref_warnings


@needs_blood
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(), (1,), (4,), (3, 2), (3, 1)])
@pytest.mark.parametrize("second", [False, True])
@pytest.mark.parametrize("n_bootstrap", [0, 2000])
def test_same_result(dtype, shape, second, n_bootstrap):
    with jax.enable_x64(dtype == "float64"):
        design = _design(second)
        Y = _outputs(design, shape, dtype)
        assert not _compare(design, Y, n_bootstrap=n_bootstrap, key=0)


@needs_blood
@pytest.mark.parametrize("policy", ["drop", "propagate", "skip"])
@pytest.mark.parametrize("shape", [(), (3,)])
@pytest.mark.parametrize("n_bootstrap", [0, 2000])
@pytest.mark.parametrize("row", [0, 3])  # an A row and an AB row
@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
def test_same_handling_of_invalid_outputs(policy, shape, n_bootstrap, row, bad):
    with jax.enable_x64(True):
        design = _design()
        Y = _outputs(design, shape, "float64")
        Y = Y.at[(row, *([0] * len(shape)))].set(bad)
        _compare(design, Y, n_bootstrap=n_bootstrap, key=0, on_invalid=policy)


@needs_blood
@pytest.mark.parametrize("second", [False, True])
def test_same_warnings_for_constant_and_nearly_constant_outputs(second):
    with jax.enable_x64(True):
        design = _design(second, n=32)
        X = jnp.asarray(design.samples)
        flag = (X[:, 0] > 0.96).astype("float64")
        constant = jnp.stack([flag * 0 + 0.1, X[:, 0]], axis=1)
        assert _compare(design, constant, n_bootstrap=2000, key=0)
        # A resample that misses the flag has a zero or a tiny variance.
        for Y in (flag, flag + 1e-4 * X[:, 2]):
            assert _compare(design, Y, conf_tol=None, n_bootstrap=2000, key=0)


@needs_blood
@pytest.mark.parametrize(
    ("dtype", "scale"),
    [("float32", 1e19), ("float32", 1e21), ("float64", 1e155), ("float64", 1e-170)],
)
def test_same_result_for_very_large_and_small_outputs(dtype, scale):
    """The variance of the last case underflows, so both engines give NaN there."""
    with jax.enable_x64(dtype == "float64"):
        design = _design()
        _compare(design, _outputs(design, (2,), dtype) * scale, n_bootstrap=2000, key=0)


@needs_blood
def test_integer_outputs_agree():
    with jax.enable_x64(True):
        design = _design()
        Y = jnp.round(10 * _outputs(design, (2,), "float64")).astype("int32")
        _compare(design, Y, n_bootstrap=2000, key=0)


@needs_blood
def test_the_key_sets_the_draws():
    design = _design()
    Y = _outputs(design, (), "float32")
    a, b, c = (_run(design, Y, "blood", n_bootstrap=200, key=k)[0].S1_conf for k in (0, 0, 1))
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-6)
    assert not np.allclose(np.asarray(a), np.asarray(c), rtol=1e-6)


@pytest.mark.parametrize(
    "kwargs, named",
    [
        ({"estimator": "jansen"}, "estimator='jansen'"),
        ({"n_bootstrap": 10, "key": 0, "ci_method": "gaussian"}, "ci_method='gaussian'"),
        ({"n_bootstrap": 10, "key": 0, "keep_replicates": True}, "keep_replicates"),
        ({"slice_chunk_size": 4}, "slice_chunk_size"),
    ],
)
def test_an_unsupported_request_is_refused(kwargs, named):
    design = _design()
    with pytest.raises(ValueError, match="engine='blood' does not support") as err:
        _run(design, _outputs(design, (), "float32"), "blood", **kwargs)
    assert named in str(err.value)


def test_an_unknown_engine_is_refused():
    design = _design()
    with pytest.raises(ValueError, match="engine must be one of"):
        _run(design, _outputs(design, (), "float32"), cast(Any, "numpy"))


def test_a_missing_module_is_named(monkeypatch):
    monkeypatch.setitem(sys.modules, "jaxgsa_blood", None)
    design = _design()
    with pytest.raises(ImportError, match="jaxgsa-blood"):
        _run(design, _outputs(design, (), "float32"), "blood")
