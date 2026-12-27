"""The quantile interval of an index that cannot be negative.

Resampling pushes the draws of such an index upwards. ``pawn``, ``optimal_transport``,
``hdmr`` and ``shapley`` with ``backend="hdmr"`` shift the draws so that their mean equals
the estimate, and then take the quantiles. ``result.ci.replicates`` keeps the raw draws.
"""

import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import needs_rust

import jaxgsa
from jaxgsa._core import bootstrap, host
from jaxgsa._core.engines import load_engine

PROBLEM = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
R = 60

_OT = ("optimal_transport", ("ot", "advective", "diffusive"))
CASES = {
    "pawn": ("pawn", ("pawn",), {}, (2,)),
    "ot-univariate": (*_OT, {}, (2,)),
    "ot-multivariate": (*_OT, {"mode": "multivariate"}, (2,)),
    "ot-trajectory": (*_OT, {"mode": "trajectory"}, (2, 1)),
    "hdmr-order-1": ("hdmr", ("Sa", "Sb", "S", "ST"), {"order": 1}, (2,)),
    "hdmr-order-2": ("hdmr", ("Sa", "Sb", "S", "ST"), {"order": 2}, (2,)),
    "shapley-hdmr": ("shapley", ("Sh", "S1", "ST"), {"backend": "hdmr"}, (2,)),
}
ENGINES = ["jax", pytest.param("rust", marks=needs_rust)]


def _run(case: str, engine: str, dtype: str = "float64", **options: Any):
    """Analyze a model that ignores its last input. Return the result and its index names."""
    method, fields, kwargs, shape = CASES[case]
    rng = np.random.default_rng(1)
    X = rng.random((200, 3))
    Y = X[:, :1] + 0.4 * X[:, 1:2] + 0.3 * rng.normal(size=(200, 2))
    options = {"n_bootstrap": R, "key": 0, "keep_replicates": True} | kwargs | options
    with jax.enable_x64(dtype == "float64"), warnings.catch_warnings():
        warnings.simplefilter("ignore", jaxgsa.JaxgsaWarning)
        result = getattr(jaxgsa, method).analyze(
            PROBLEM,
            jnp.asarray(X, dtype),
            jnp.asarray(Y.reshape(200, *shape), dtype),
            engine=engine,
            verbose=False,
            **options,
        )
    return result, fields


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", CASES)
def test_the_quantile_interval_is_the_one_of_the_shifted_draws(case, engine):
    result, fields = _run(case, engine)
    for name in fields:
        point = np.asarray(getattr(result, name))
        conf = np.asarray(getattr(result, f"{name}_conf"))
        draws = np.asarray(result.ci.replicates[name])
        shifted = draws - draws.mean(axis=0) + point
        want = np.quantile(shifted, [0.025, 0.975], axis=0)
        np.testing.assert_allclose(conf, want, atol=1e-9, err_msg=name)
        assert (conf[0] <= point + 1e-9).all() and (point <= conf[1] + 1e-9).all(), name


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", CASES)
def test_the_raw_draws_of_an_input_without_effect_lie_above_the_estimate(case, engine):
    """This is the fault that the shift removes, and the kept draws show it."""
    result, fields = _run(case, engine)
    name = fields[0]
    draws, point = (np.asarray(a) for a in (result.ci.replicates[name], getattr(result, name)))
    assert (draws.mean(axis=0) > point)[..., 2].all()


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", CASES)
def test_the_gaussian_interval_and_the_estimates_do_not_shift(case, engine):
    gaussian, fields = _run(case, engine, ci_method="gaussian")
    plain, _ = _run(case, engine, n_bootstrap=0, key=None, keep_replicates=False)
    for name in fields:
        point, conf = (np.asarray(getattr(gaussian, f)) for f in (name, f"{name}_conf"))
        np.testing.assert_allclose(point, np.asarray(getattr(plain, name)), atol=1e-7)
        half = 1.959964 * np.asarray(gaussian.ci.replicates[name]).std(axis=0, ddof=1)
        np.testing.assert_allclose(conf, [point - half, point + half], atol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("case", CASES)
def test_the_interval_keeps_the_dtype(case, engine):
    result, fields = _run(case, engine, dtype="float32", n_bootstrap=4)
    for name in fields:
        assert getattr(result, f"{name}_conf").dtype == getattr(result, name).dtype, name


def test_the_pce_backend_of_shapley_does_not_shift():
    X = np.random.default_rng(1).random((200, 3))
    Y = X[:, 0] + 0.4 * X[:, 1] + 0.3 * np.random.default_rng(2).normal(size=200)
    result: Any = jaxgsa.shapley.analyze(
        PROBLEM,
        jnp.asarray(X),
        jnp.asarray(Y),
        n_bootstrap=R,
        key=0,
        keep_replicates=True,
        verbose=False,
    )
    want = np.quantile(np.asarray(result.ci.replicates["Sh"]), [0.025, 0.975], axis=0)
    np.testing.assert_allclose(np.asarray(result.Sh_conf), want, atol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_nan_draw_is_left_out_of_the_shift(engine):
    draws = np.random.default_rng(0).random((40, 4)).astype("float32")
    draws[::5, 0] = np.nan
    draws[:, 1] = np.nan
    point = np.full(4, 0.2, "float32")
    point[2] = np.nan
    options: dict[str, Any] = {"level": 0.9, "n_bootstrap": 40, "keep_replicates": True}
    options |= {"method": "quantile", "shift_draws": True}
    if engine == "jax":
        conf, ci = bootstrap.interval(
            {"S": jnp.asarray(point)}, {"S": jnp.asarray(draws)}, **options
        )
    else:
        conf, ci = host.interval(load_engine("test"), {"S": point}, {"S": draws}, **options)
    kept = draws[~np.isnan(draws[:, 0]), 0]
    want = np.quantile(kept - kept.mean() + 0.2, [0.05, 0.95])
    got = np.asarray(conf["S"])
    np.testing.assert_allclose(got[:, 0], want, atol=1e-6)
    assert np.isnan(got[:, 1:3]).all() and np.isfinite(got[:, 3]).all()
    assert got.dtype == np.float32
    assert ci.replicates is not None
    np.testing.assert_array_equal(np.asarray(ci.replicates["S"]), draws)
