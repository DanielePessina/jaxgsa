"""``hdmr.analyze`` warns when a raised ``ridge`` removes a clear effect."""

from __future__ import annotations

import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxgsa import Problem, hdmr, shapley


def _ishigami(U):
    Z = 2 * np.pi * U - np.pi
    return np.sin(Z[:, 0]) + 7 * np.sin(Z[:, 1]) ** 2 + 0.1 * Z[:, 2] ** 4 * np.sin(Z[:, 0])


FUNCTIONS = {
    "ishigami": _ishigami,
    "linear": lambda U: U[:, 0] + 0.5 * U[:, 1] + 0.2 * U[:, 2],
    "smooth": lambda U: np.exp(U[:, 0]) + U[:, 1] * U[:, 2] + U[:, 1] ** 2,
    "pair": lambda U: np.sin(2 * np.pi * U[:, 0]) * np.sin(2 * np.pi * U[:, 1]),
    "noise": lambda U: 0.0 * U[:, 0],
}


def _data(name, d=3, n=1000):
    rng = np.random.default_rng(0)
    U = rng.random((n, d))
    y = FUNCTIONS[name](U)
    y = y + (0.3 * y.std() or 1.0) * rng.normal(size=n)
    return Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(d)}), U, y


def _ridge_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    return out, [w for w in caught if "removes a clear part" in str(w.message)]


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize(
    ("name", "term"), [("ishigami", "x1"), ("pair", "x0/x1"), ("linear", None), ("noise", None)]
)
def test_only_a_lost_effect_warns(name, term, order, dtype):
    """T1: smooth effects and noise are quiet, and so is a term that is not fitted."""
    with jax.enable_x64(dtype == "float64"):
        problem, X, y = _data(name)
        X, y = jnp.asarray(X, dtype), jnp.asarray(y, dtype)
        _, caught = _ridge_warnings(
            lambda: hdmr.analyze(problem, X, y, order=order, ridge=1e-2, verbose=False)
        )
    if term is None or (term == "x0/x1" and order == 1):
        assert not caught
    else:
        assert len(caught) == 1 and f"effect of {term} (" in str(caught[0].message)
        assert caught[0].filename == __file__


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize(("d", "n"), [(3, 1000), (15, 300)])
def test_the_default_ridge_is_silent(name, d, n):
    problem, X, y = _data(name, d, n)
    result, caught = _ridge_warnings(
        lambda: hdmr.analyze(problem, jnp.asarray(X), jnp.asarray(y), verbose=False)
    )
    assert not caught


def test_the_number_is_the_lost_index():
    """T4: the closed formula against a second fit at the default ridge."""
    problem, X, y = _data("ishigami", n=2000)
    fit = {}
    for ridge in (1e-6, 1e-2):
        fit[ridge], caught = _ridge_warnings(
            lambda ridge=ridge: hdmr.analyze(
                problem, jnp.asarray(X), jnp.asarray(y), order=1, ridge=ridge, verbose=False
            )
        )
    said = re.search(r"x1 \((0\.\d+)\)", str(caught[0].message))
    assert said is not None
    lost = float(fit[1e-6].S[1] - fit[1e-2].S[1])
    np.testing.assert_allclose(float(said.group(1)), lost, atol=0.03)


def test_one_slice_and_a_constant_slice():
    """One lossy output among others warns. A constant output does not add to it."""
    problem, X, y = _data("ishigami")
    _, _, quiet = _data("linear")
    Y = jnp.asarray(np.stack([quiet, y, np.ones_like(y)], axis=1))
    _, caught = _ridge_warnings(
        lambda: hdmr.analyze(
            problem, jnp.asarray(X), Y, ridge=1e-2, slice_chunk_size=2, verbose=False
        )
    )
    assert len(caught) == 1


def test_a_bootstrap_and_shapley_warn_once():
    problem, X, y = _data("ishigami")
    X, y = jnp.asarray(X), jnp.asarray(y)
    calls = (
        lambda: hdmr.analyze(
            problem, X, y, ridge=1e-2, n_bootstrap=5, key=jax.random.key(0), verbose=False
        ),
        lambda: shapley.analyze(problem, X, y, backend="hdmr", ridge=1e-2, verbose=False),
    )
    for call in calls:
        assert len(_ridge_warnings(call)[1]) == 1


def test_indices_stay_silent_and_traceable():
    problem, X, y = _data("ishigami")
    X, y = jnp.asarray(X), jnp.asarray(y)

    def total(x):
        return hdmr.indices(problem, x, y, ridge=1e-2).ST

    assert not _ridge_warnings(lambda: (total(X), jax.jit(total)(X)))[1]


@pytest.mark.parametrize("module", [hdmr, shapley], ids=["hdmr", "shapley"])
def test_irregular_outputs_warn_on_the_callers_line(module):
    """Each output has its own fit, so each gives its own warning."""
    problem, X, y = _data("ishigami")
    problem = problem.with_output_names(("a", "b"))
    Y = {"a": (np.arange(1.0), y[:, None]), "b": (np.arange(2.0), np.stack([y, y], axis=1))}
    kwargs = {"backend": "hdmr"} if module is shapley else {}
    _, caught = _ridge_warnings(
        lambda: module.analyze(problem, X, Y, ridge=1e-2, verbose=False, **kwargs)
    )
    assert len(caught) == 2
    assert all(w.filename == __file__ for w in caught)
