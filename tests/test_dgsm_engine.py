"""The compiled engine of ``dgsm.analyze`` against NumPy and against JAX.

Both engines get the same resamples of the rows.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from _engine_support import jax_draws, recorded_warnings

import jaxgsa
from jaxgsa import dgsm

_PROBLEM = jaxgsa.Problem.from_dict(
    {"a": (0.0, 1.0), "b": {"dist": "gaussian", "mean": 1.0, "variance": 0.5}, "c": (-1.0, 2.0)}
)
_BOOT: dict[str, Any] = {"n_bootstrap": 40, "key": 3, "keep_replicates": True}
_FIELDS = ("nu", "mu", "upper_bound", "lower_bound")


@pytest.fixture(autouse=True)
def _same_rows_in_float64():
    with jax.enable_x64(True), jax_draws("dgsm"):
        yield


def _model(shape: tuple[int, ...]) -> Any:
    size = int(np.prod(shape))

    def fn(x: jax.Array) -> jax.Array:
        wave = jnp.sin(3 * x[0] * jnp.arange(1, 1 + size))
        return (wave + x[1] * x[2] + x[2] ** 2 + 5).reshape(shape)

    return fn


def _data(shape: tuple[int, ...] = (), n: int = 200) -> tuple[Any, Any, Any]:
    X = jaxgsa.sampling.monte_carlo(_PROBLEM, n, seed=0)
    fn = _model(shape)
    return tuple(np.array(a) for a in (X, jax.vmap(fn)(X), jax.vmap(jax.jacrev(fn))(X)))


def _run(engine: Any, X: Any, Y: Any, dfdx: Any, **kwargs: Any) -> tuple[Any, list[str]]:
    with recorded_warnings() as caught:
        result = dgsm.analyze(
            _PROBLEM, X, Y, dfdx=dfdx, engine=engine, verbose=False, **(_BOOT | kwargs)
        )
    return result, [str(w.message) for w in caught]


def _compare(a: Any, b: Any, rtol: float) -> None:
    """Compare every number of two results, and their draws."""
    for field in (*_FIELDS, *(f"{f}_conf" for f in _FIELDS), "variance"):
        x, y = getattr(a, field), getattr(b, field)
        assert isinstance(y, jax.Array) and (x.shape, x.dtype) == (y.shape, y.dtype), field
        size = np.nanmax(np.abs(x), initial=0, where=np.isfinite(x))
        np.testing.assert_allclose(y, x, rtol=rtol, atol=rtol * size, err_msg=field)
    for field in _FIELDS:
        x, y = (np.asarray(r.ci.replicates[field]) for r in (a, b))
        size = np.nanmax(np.abs(x), initial=0, where=np.isfinite(x))
        np.testing.assert_allclose(y, x, rtol=rtol, atol=rtol * size, err_msg=field)


def _agree(compiled_engine, *data: Any, rtol: float = 1e-10, **kwargs: Any) -> Any:
    """Compare both engines and their warnings. Return the compiled result."""
    (a, wa), (b, wb) = (_run(engine, *data, **kwargs) for engine in ("jax", compiled_engine))
    _compare(a, b, rtol)
    assert wa == wb
    assert a.invalid == b.invalid
    return b


# T equal to K, and T equal to the 3 inputs, would show a swap of two axes.
@pytest.mark.parametrize("shape", [(), (2,), (4, 2), (3, 3)])
def test_the_formulas(compiled_engine, shape):
    X, Y, dfdx = _data(shape)
    result = _agree(compiled_engine, X, Y, dfdx)
    C, V = np.array([1 / np.pi**2, 0.5, 9 / np.pi**2]), np.array([1 / 12, 0.5, 9 / 12])
    nu, mu, variance = (dfdx**2).mean(axis=0), dfdx.mean(axis=0), Y.var(axis=0)
    np.testing.assert_allclose(result.nu, nu, rtol=1e-11)
    np.testing.assert_allclose(result.mu, mu, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(result.variance, variance, rtol=1e-11)
    np.testing.assert_allclose(result.upper_bound, C * nu / variance[..., None], rtol=1e-11)
    np.testing.assert_allclose(result.lower_bound, V * mu**2 / variance[..., None], rtol=1e-10)


@pytest.mark.parametrize(
    "options", [{"standardize_outputs": True}, {"ci_method": "gaussian", "conf_level": 0.8}]
)
def test_the_options_agree(compiled_engine, options):
    _agree(compiled_engine, *_data((2,)), **options)


@pytest.mark.parametrize("shape", [(), (4, 2)])
@pytest.mark.parametrize("on_invalid", ["raise", "drop"])
def test_a_model_agrees_with_its_derivatives(compiled_engine, shape, on_invalid):
    """JAX differentiates the model in batches, and the engine does the rest."""
    X, *_ = _data(shape)
    if on_invalid == "drop":
        X[7, 0] = np.nan
    options: dict[str, Any] = {"fn": _model(shape), "batch_size": 64, "on_invalid": on_invalid}
    a, b = (_run(engine, X, None, None, **options)[0] for engine in ("jax", compiled_engine))
    _compare(a, b, 1e-10)
    assert a.invalid == b.invalid and b.invalid.n_invalid == (on_invalid == "drop")


@pytest.mark.parametrize("on_invalid", ["drop", "propagate", "skip"])
def test_non_finite_values_agree(compiled_engine, on_invalid):
    X, Y, dfdx = _data((3,))
    Y[5, 0], dfdx[9, 1, 2] = np.nan, np.nan
    options = {"on_invalid": on_invalid, "standardize_outputs": on_invalid == "skip"}
    b = _agree(compiled_engine, X, Y, dfdx, **options)
    assert np.isfinite(b.upper_bound).all() == (on_invalid == "drop")
    assert np.isfinite(b.upper_bound_conf[:, 2]).all()


def test_a_non_finite_derivative_is_refused_by_both(compiled_engine):
    X, Y, dfdx = _data((2,))
    dfdx[9, 1, 2] = np.inf
    messages = []
    for engine in ("jax", compiled_engine):
        with pytest.raises(ValueError, match="Y or its derivative") as error:
            _run(engine, X, Y, dfdx)
        messages.append(str(error.value))
    assert messages[0] == messages[1]


@pytest.mark.parametrize("on_invalid", ["raise", "skip"])
@pytest.mark.parametrize("standardize_outputs", [False, True])
def test_outputs_without_variance_agree(compiled_engine, on_invalid, standardize_outputs):
    """A constant output has NaN bounds, and a rare flag has them in the resamples that miss it."""
    X, Y, dfdx = _data((3,))
    Y[:, 0], dfdx[:, 0] = 0.1, 0.0
    Y[:, 1] = np.arange(len(Y)) < 2
    options = {"on_invalid": on_invalid, "standardize_outputs": standardize_outputs}
    b = _agree(compiled_engine, X, Y, dfdx, **options)
    assert np.isnan(b.upper_bound[0]).all() and np.isfinite(b.upper_bound[1:]).all()
    assert 0 < np.isnan(b.ci.replicates["upper_bound"][:, 1, 0]).sum() < 40


@pytest.mark.parametrize("dtype", ["float32", "int32"])
def test_other_types_agree(compiled_engine, dtype):
    X, Y, dfdx = _data((2,))
    X, Y, dfdx = X.astype("float32"), (9 * Y).astype(dtype), (9 * dfdx).astype(dtype)
    _agree(compiled_engine, X, Y, dfdx, rtol=1e-4)


def test_the_moments_of_a_very_large_output_can_be_infinite(compiled_engine):
    """``nu`` does not fit, and the bounds, which are ratios, do."""
    X, Y, dfdx = _data((2,))
    b = _agree(compiled_engine, X, Y * 1e200, dfdx * 1e200)
    assert np.isinf(b.nu).all() and np.isfinite(b.upper_bound).all()


def test_a_very_small_output_agrees(compiled_engine):
    X, Y, dfdx = _data((2,))
    _agree(compiled_engine, X, Y * 1e-140, dfdx * 1e-140)
