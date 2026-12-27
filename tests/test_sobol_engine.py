"""The compiled engine of ``sobol.analyze`` against the JAX kernels.

The comparison tests skip without the engine. The argument checks always run.
"""

import re
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _engine_support import recorded_warnings

import jaxgsa
from jaxgsa.benchmarks import sobol_g
from jaxgsa.sobol import SobolResult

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


def _run(design, Y, engine: Any, **kwargs: Any) -> tuple[SobolResult, list[str]]:
    with recorded_warnings() as caught:
        r = jaxgsa.sobol.analyze(design, Y, verbose=False, engine=engine, **kwargs)
    assert isinstance(r, SobolResult)
    return r, [str(w.message) for w in caught]


def _compare(
    compiled_engine, design, Y, conf_tol: float | None = 0.15, **kwargs: Any
) -> list[str]:
    """Assert equal fields and equal warnings, and return the warnings."""
    ref, ref_warnings = _run(design, Y, "jax", **kwargs)
    got, got_warnings = _run(design, Y, compiled_engine, **kwargs)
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


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("shape", [(), (4,), (3, 2)])
@pytest.mark.parametrize("second", [False, True])
def test_same_result(compiled_engine, dtype, shape, second):
    with jax.enable_x64(dtype == "float64"):
        design = _design(second)
        Y = _outputs(design, shape, dtype)
        assert not _compare(compiled_engine, design, Y, n_bootstrap=2000, key=0)


@pytest.mark.parametrize("policy", ["drop", "propagate", "skip"])
@pytest.mark.parametrize(("row", "bad"), [(0, jnp.nan), (3, jnp.inf)])  # an A row, an AB row
def test_same_handling_of_invalid_outputs(compiled_engine, policy, row, bad):
    with jax.enable_x64(True):
        design = _design()
        Y = _outputs(design, (3,), "float64").at[:, 1].set(0.1)  # constant without the bad row
        Y = Y.at[row, :2].set(bad)
        _compare(compiled_engine, design, Y, n_bootstrap=2000, key=0, on_invalid=policy)


@pytest.mark.parametrize("second", [False, True])
def test_same_warnings_for_constant_and_nearly_constant_outputs(compiled_engine, second):
    with jax.enable_x64(True):
        design = _design(second, n=32)
        X = jnp.asarray(design.samples)
        flag = (X[:, 0] > 0.96).astype("float64")
        constant = jnp.stack([flag * 0 + 0.1, X[:, 0]], axis=1)
        assert _compare(compiled_engine, design, constant, n_bootstrap=2000, key=0)
        # A resample that misses the flag has a zero or a tiny variance.
        for Y in (flag, flag + 1e-4 * X[:, 2]):
            assert _compare(compiled_engine, design, Y, conf_tol=None, n_bootstrap=2000, key=0)


@pytest.mark.parametrize(
    ("dtype", "scale"),
    [("float32", 1e19), ("float32", 1e21), ("float64", 1e155), ("float64", 1e-170)],
)
def test_same_result_for_very_large_and_small_outputs(compiled_engine, dtype, scale):
    """The variance of the last case underflows, so both engines give NaN there."""
    with jax.enable_x64(dtype == "float64"):
        design = _design()
        _compare(
            compiled_engine, design, _outputs(design, (2,), dtype) * scale, n_bootstrap=2000, key=0
        )


def test_integer_outputs_agree(compiled_engine):
    with jax.enable_x64(True):
        design = _design()
        Y = jnp.round(10 * _outputs(design, (2,), "float64")).astype("int32")
        _compare(compiled_engine, design, Y, n_bootstrap=2000, key=0)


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
    with pytest.raises(ValueError, match="engine='rust' does not support") as err:
        _run(design, _outputs(design, (), "float32"), "rust", **kwargs)
    assert named in str(err.value)
