"""An order-2 HDMR fit that runs in float32 says so, once per call or trace."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa import Problem, hdmr, shapley
from jaxgsa._core.warning_types import JaxgsaWarning
from jaxgsa.hdmr import _analyze as hdmr_impl

pytestmark = pytest.mark.skipif(jax.default_backend() != "cpu", reason="CPU only")

D, N = 3, 300
PROBLEM = Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(D)})


def _data() -> tuple[jax.Array, jax.Array]:
    X = np.random.default_rng(0).random((N, D)).astype(np.float32)
    Y = np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2]
    return jnp.asarray(X), jnp.asarray(Y)


def _hdmr(X, Y, **kwargs):
    return hdmr.indices(PROBLEM, X, Y, **kwargs)


def _shapley(X, Y, **kwargs):
    return shapley.indices(PROBLEM, X, Y, backend="hdmr", **kwargs)


def _messages(f) -> list[warnings.WarningMessage]:
    """Run ``f`` and return its float32 warnings, repeats included."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        f()
    return [w for w in caught if "order=2 fit runs in float32" in str(w.message)]


@pytest.fixture
def not_a_cpu(monkeypatch):
    """Make the fit believe that its arrays are on another device."""
    monkeypatch.setattr(hdmr_impl, "runs_on_cpu", lambda *arrays: False)


TRANSFORMS = {
    "jit": lambda f, X, Y: jax.jit(lambda a, b: f(a, b))(X, Y),
    "vmap": lambda f, X, Y: jax.vmap(lambda y: f(X, y))(jnp.stack([Y, 2 * Y])),
    "jacfwd": lambda f, X, Y: jax.jacfwd(lambda a: f(X, a * Y).ST)(1.0),
    "lax.map": lambda f, X, Y: jax.lax.map(lambda y: f(X, y), jnp.stack([Y, 2 * Y])),
}


@pytest.mark.parametrize("name", TRANSFORMS)
@pytest.mark.parametrize("f", [_hdmr, _shapley], ids=["hdmr", "shapley"])
def test_a_transform_with_x64_off_warns_once(name, f):
    """One warning per trace, of the right class, on the caller's line."""
    with jax.enable_x64(False):
        X, Y = _data()
        found = _messages(lambda: TRANSFORMS[name](f, X, Y))
    assert len(found) == 1
    assert issubclass(found[0].category, JaxgsaWarning)
    assert found[0].filename == __file__
    text = str(found[0].message)
    assert text.startswith(f"jaxgsa.{f.__name__[1:]}.indices:")
    assert "inside a JAX transform" in text and "Turn on jax_enable_x64" in text


def test_a_compiled_function_does_not_warn_again():
    with jax.enable_x64(False):
        X, Y = _data()
        f = jax.jit(lambda a, b: _hdmr(a, b))
        assert len(_messages(lambda: f(X, Y))) == 1
        assert _messages(lambda: f(X, 2 * Y)) == []


@pytest.mark.parametrize("f", [_hdmr, _shapley], ids=["hdmr", "shapley"])
def test_a_float64_fit_is_silent(f):
    """A plain CPU call fits in float64, and so does a transform with x64 on."""
    with jax.enable_x64(False):
        X, Y = _data()
        assert _messages(lambda: f(X, Y)) == []
    with jax.enable_x64(True):
        X, Y = _data()
        assert X.dtype == np.float32
        assert _messages(lambda: jax.jit(lambda a, b: f(a, b))(X, Y)) == []


@pytest.mark.parametrize("module", [hdmr, shapley], ids=["hdmr", "shapley"])
def test_a_plain_analyze_with_a_bootstrap_is_silent(module):
    """The compiled draws are inside a transform, but they run in float64."""
    with jax.enable_x64(False):
        X, Y = _data()
        kwargs = {"backend": "hdmr"} if module is shapley else {}
        key = jax.random.key(0)
        assert (
            _messages(
                lambda: module.analyze(
                    PROBLEM, X, Y, n_bootstrap=4, key=key, verbose=False, **kwargs
                )
            )
            == []
        )


@pytest.mark.parametrize("f", [_hdmr, _shapley], ids=["hdmr", "shapley"])
def test_order_1_is_silent(f):
    with jax.enable_x64(False):
        X, Y = _data()
        assert _messages(lambda: jax.jit(lambda a, b: f(a, b, order=1))(X, Y)) == []


def test_a_single_input_is_silent():
    """Order 2 is clamped to 1 when there is one input, so there are no pairs."""
    problem = Problem.from_dict({"x": (0.0, 1.0)})
    with jax.enable_x64(False):
        X, Y = _data()
        assert (
            _messages(lambda: jax.jit(lambda a, b: hdmr.indices(problem, a, b))(X[:, :1], Y)) == []
        )


@pytest.mark.parametrize("x64", [False, True], ids=["x64-off", "x64-on"])
@pytest.mark.parametrize("module", [hdmr, shapley], ids=["hdmr", "shapley"])
def test_another_device_warns_once_and_not_per_draw(module, x64, not_a_cpu):
    """Float32 data stay float32 there under both settings of x64."""
    with jax.enable_x64(x64):
        X, Y = _data()
        kwargs = {"backend": "hdmr"} if module is shapley else {}
        key = jax.random.key(0)
        found = _messages(
            lambda: module.analyze(PROBLEM, X, Y, n_bootstrap=4, key=key, verbose=False, **kwargs)
        )
    assert len(found) == 1
    assert found[0].filename == __file__
    text = str(found[0].message)
    assert text.startswith(f"jaxgsa.{module.__name__.rsplit('.', 1)[-1]}")
    assert "not a CPU" in text and "pass float64 arrays" in text.lower()


def test_float64_data_on_another_device_is_silent(not_a_cpu):
    """The advice for another device holds: float64 arrays end the warning."""
    with jax.enable_x64(True):
        X, Y = (a.astype(jnp.float64) for a in _data())
        assert _messages(lambda: _hdmr(X, Y)) == []


def test_a_wrong_argument_gives_its_error_and_no_warning():
    with jax.enable_x64(False):
        X, Y = _data()

        def bad():
            with pytest.raises(ValueError, match="order"):
                jax.jit(lambda a, b: hdmr.indices(PROBLEM, a, b, order=3))(X, Y)

        assert _messages(bad) == []


def test_x64_on_is_not_told_to_turn_it_on(not_a_cpu):
    with jax.enable_x64(True):
        X, Y = _data()
        found = _messages(lambda: hdmr.analyze(PROBLEM, X, Y, verbose=False))
    assert len(found) == 1
    assert "Turn on" not in str(found[0].message)
    assert "Pass float64 arrays" in str(found[0].message)
