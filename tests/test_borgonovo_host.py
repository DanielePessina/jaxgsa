"""The NumPy version of the Borgonovo kernel gives the values of the compiled one.

Tier T1 (independent implementation): the compiled kernel sums one Gaussian per sample
and grid point. The NumPy version sums a Fourier series, and finds its classes from
counts instead of a sort. The two share no step after the draws.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa.borgonovo import _analyze, _host

N = 600
PLAIN = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
MIXED = jaxgsa.Problem.from_dict(
    {"a": (0.0, 1.0), "b": {"dist": "categorical", "probs": [0.25] * 4}, "c": (0.0, 1.0)}
)
BOTH = pytest.mark.parametrize("dtype", ["float32", "float64"])
# Largest difference of an index or an interval end. A few roundings of the densities.
LIMIT = {"float32": 3e-6, "float64": 1e-11}


def _sample():
    rng = np.random.default_rng(0)
    X = rng.random((N, 3))
    k = np.arange(1, 5) / 4
    Y = np.sin(3 * X[:, :1] * (1 + k)) + X[:, 1:2] * X[:, 2:] * k
    return X, Y + 0.05 * rng.normal(size=(N, 1)), rng


def _case(name):
    """Return ``(problem, X, Y, keywords)``."""
    X, Y, rng = _sample()
    categorical = X.copy()
    categorical[:, 1] = rng.choice(4, N, p=[0.6, 0.3, 0.095, 0.005])
    broken = Y.copy()
    broken[3, 1], broken[5, 2] = np.nan, np.inf
    constant = Y.copy()
    constant[:, 2] = 0.0539
    of_levels = np.where(categorical[:, 1:2] == 2, 3.0, categorical[:, :1] + categorical[:, 2:])
    return {
        "smooth": (PLAIN, X, Y, {}),
        "one output": (PLAIN, X, Y[:, 0], {}),
        "time": (PLAIN, X, Y.reshape(N, 2, 2), {}),
        "equal inputs": (PLAIN, np.round(X, 1), Y, {}),
        "constant input": (PLAIN, np.where([True, True, False], X, 0.5), Y, {}),
        "categorical": (MIXED, categorical, Y, {}),
        "one value per level": (MIXED, categorical, of_levels, {}),
        "own floor": (MIXED, categorical, of_levels, {"degenerate_bandwidth": 0.5}),
        "heavy tail": (PLAIN, X, rng.standard_cauchy((N, 3)) + X[:, :1], {}),
        "narrow classes": (PLAIN, X, 10 * X[:, :1] + 1e-3 * Y, {}),
        "rare event": (PLAIN, X, np.where(X[:, :1] > 0.995, 100 * X, 1e-3 * X), {}),
        "constant output": (PLAIN, X, constant, {}),
        "not finite": (PLAIN, X, broken, {"on_invalid": "propagate"}),
        "offset": (PLAIN, X, Y + 1e4, {}),
        "tiny": (PLAIN, X, Y * 1e-20, {}),
        "huge": (PLAIN, X, Y * 1e20, {}),
        "integers": (PLAIN, X, np.round(1000 * Y).astype(np.int32), {}),
        "fine grid": (PLAIN, X, Y, {"grid_size": 333}),
        "own bandwidth": (PLAIN, X, Y, {"bandwidth": 0.05}),
        "very narrow": (PLAIN, X, Y, {"bandwidth": 0.004, "degenerate_tol": 1e-9}),
        "two classes": (PLAIN, X, Y, {"n_classes": 2}),
        "two columns a step": (PLAIN, X, Y, {"slice_chunk_size": 2}),
    }[name]


CASES = [
    "smooth",
    "one output",
    "time",
    "equal inputs",
    "constant input",
    "categorical",
    "one value per level",
    "own floor",
    "heavy tail",
    "narrow classes",
    "rare event",
    "constant output",
    "not finite",
    "offset",
    "tiny",
    "huge",
    "integers",
    "fine grid",
    "own bandwidth",
    "very narrow",
    "two classes",
    "two columns a step",
]


def _analyze_with(case, dtype, **more):
    """Return the arrays of the result, or the text of the error."""
    problem, X, Y, keywords = case
    Y = Y if Y.dtype.kind == "i" else Y.astype(dtype)
    options = {"n_bootstrap": 25, "key": jax.random.key(1), "keep_replicates": True}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", jaxgsa.JaxgsaWarning)
        try:
            found = _analyze.analyze(
                problem,
                jnp.asarray(X.astype(dtype)),
                jnp.asarray(Y),
                verbose=False,
                **{**options, **keywords, **more},
            )
        except ValueError as error:
            # The message holds the value of delta.
            return str(error)[:60]
    arrays = {k: getattr(found, k) for k in ("delta", "S1", "delta_conf", "S1_conf")}
    if found.ci is not None:
        arrays.update({f"draws of {k}": v for k, v in found.ci.replicates.items()})
    return arrays


def _compare(found, expected, limit):
    if isinstance(expected, str):
        assert found == expected
        return
    for name, want in expected.items():
        got = found[name]
        assert (got.dtype, got.shape) == (want.dtype, want.shape), name
        np.testing.assert_allclose(got, want, rtol=0, atol=limit, equal_nan=True, err_msg=name)


def _compiled(monkeypatch):
    monkeypatch.setattr(_analyze, "_run_on_host", lambda *args, **kwargs: None)


@BOTH
@pytest.mark.parametrize("name", CASES)
def test_the_two_versions_agree(name, dtype, monkeypatch):
    with jax.enable_x64(dtype == "float64"):
        case = _case(name)
        found = _analyze_with(case, dtype)
        _compiled(monkeypatch)
        # An integer output is computed in float32 in both x64 settings.
        limit = LIMIT["float32" if case[2].dtype.kind == "i" else dtype]
        if name == "very narrow" and dtype == "float32":
            # Both versions miss the float64 values by up to 1.5e-5 here.
            limit = 5e-5
        _compare(found, _analyze_with(case, dtype), limit)


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("name", ["smooth", "equal inputs", "categorical"])
def test_a_small_budget_and_both_product_routes(name, whole, monkeypatch):
    """Blocks of resamples and of columns, for each kind of matrix library."""
    with jax.enable_x64(True):
        case = _case(name)
        expected = _analyze_with(case, "float64", n_bootstrap=50)
        monkeypatch.setattr(_host, "_WHOLE_PRODUCTS", whole)
        monkeypatch.setattr(_host, "_MIN_THREADED", 1)
        with monkeypatch.context() as patch:
            patch.setattr(_host, "get_memory_budget", lambda: 1)
            found = _analyze_with(case, "float64", n_bootstrap=50)
        _compare(found, expected, LIMIT["float64"])


def test_which_calls_use_it(monkeypatch):
    """The NumPy version takes bootstrap calls with classes of an ordinary size."""
    calls = []
    run = _host.run
    monkeypatch.setattr(_host, "run", lambda *a, **k: calls.append(1) or run(*a, **k))
    case = _case("smooth")
    for more, expected in (
        ({}, 1),
        ({"n_bootstrap": 0}, 0),
        ({"n_bootstrap": 5}, 0),
        ({"n_classes": 60}, 0),
        ({"degenerate_tol": 0.0}, 0),
    ):
        calls.clear()
        _analyze_with(case, "float32", **more)
        assert len(calls) == expected, more


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize(
    "shape", [(1, 1, 1, 1), (2, 5, 7, 3), (3, 33, 241, 65), (1, 201, 500, 100)]
)
def test_the_blocks_of_a_product(shape, whole, monkeypatch):
    monkeypatch.setattr(_host, "_WHOLE_PRODUCTS", whole)
    B, n, p, m = shape
    rng = np.random.default_rng(0)
    a, b = rng.random((1, n, p)).astype(np.float32), rng.random((B, p, m))
    found = _host._product(a, b, _host._Buffers(), "result")
    np.testing.assert_allclose(found, a.astype(float) @ b, rtol=1e-12)
