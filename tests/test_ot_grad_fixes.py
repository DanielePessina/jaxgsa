"""Gradients through OT indices with constant outputs, and the joint-mode warnings."""

from __future__ import annotations

import warnings
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa import morris
from jaxgsa._core.validation import _standardize_outputs
from jaxgsa.benchmarks import ishigami
from jaxgsa.optimal_transport import OTResult, analyze, indices

PROBLEM = jaxgsa.Problem(("a", "b"), ((0.0, 1.0), (0.0, 1.0)))
N, T = 64, 3
TS = jnp.linspace(0.0, 1.0, T)


@pytest.fixture(scope="module")
def X():
    return jnp.asarray(np.random.default_rng(0).uniform(size=(N, 2)), dtype=jnp.float32)


def _traj(X, theta):
    """(N, T, 1) output whose t=0 column is exactly constant."""
    return (X[:, :1] * TS * theta + X[:, 1:2] * TS**2)[..., None]


@pytest.mark.parametrize(("mode", "standardize"), [("trajectory", True), ("multivariate", False)])
def test_grad_finite_with_constant_column(X, mode, standardize):
    def f(th):
        Y = _traj(X, th)
        if mode == "multivariate":
            Y = Y[..., 0]
        return indices(
            PROBLEM, X, Y, mode=mode, n_classes=4, standardize_outputs=standardize
        ).ot.sum()

    g = jax.grad(f)(1.3)
    assert np.isfinite(float(g))
    # forward and reverse mode agree
    gf = jax.jacfwd(f)(1.3)
    np.testing.assert_allclose(float(g), float(gf), rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize(("mode", "standardize"), [("trajectory", True), ("multivariate", False)])
def test_grad_wrt_y_finite_with_constant_column(X, mode, standardize):
    Y = _traj(X, 1.3)
    if mode == "multivariate":
        Y = Y[..., 0]

    def f(y):
        return indices(
            PROBLEM, X, y, mode=mode, n_classes=4, standardize_outputs=standardize
        ).ot.sum()

    assert bool(jnp.all(jnp.isfinite(jax.grad(f)(Y))))


@pytest.mark.parametrize("standardize", [True, False])
def test_all_constant_y_has_finite_grad(X, standardize):
    def f(c):
        Y = jnp.broadcast_to(c, (N, 3))
        return indices(
            PROBLEM, X, Y, mode="multivariate", n_classes=4, standardize_outputs=standardize
        ).ot.sum()

    assert np.isfinite(float(jax.grad(f)(0.7)))


def test_standardize_outputs_value_and_grad():
    rng = np.random.default_rng(1)
    Y = jnp.asarray(rng.normal(size=(50, 3)), dtype=jnp.float32)
    _, _, y_std, _ = _standardize_outputs(Y)
    assert np.array_equal(np.asarray(y_std), np.asarray(jnp.std(Y, axis=0)))
    Yc = Y.at[:, 1].set(2.0)
    _, _, y_std_c, scale = _standardize_outputs(Yc)
    assert float(y_std_c[1]) == 0.0 or float(y_std_c[1]) < 1e-6
    g = jax.grad(lambda y: _standardize_outputs(y)[0].sum() + _standardize_outputs(y)[2].sum())(Yc)
    assert bool(jnp.all(jnp.isfinite(g)))
    assert float(scale[1]) == 1.0


def test_morris_grad_finite_with_constant_column():
    sr = morris.sample(ishigami.PROBLEM, n_trajectories=8, seed=1, verbose=False)
    Y = ishigami.evaluate(jnp.asarray(sr.samples))

    def f(th):
        Ym = jnp.stack([Y * th, jnp.zeros_like(Y)], axis=-1)
        r = morris.indices(sr, Ym, standardize_outputs=True)
        return r.mu_star.sum()

    assert np.isfinite(float(jax.grad(f)(1.5)))


def _zero_col_data():
    rng = np.random.default_rng(1)
    X = jnp.asarray(rng.uniform(-np.pi, np.pi, (100, 2)), dtype=jnp.float32)
    y = jnp.sin(X[:, 0]) + 2 * jnp.sin(X[:, 1]) ** 2
    return X, jnp.stack([jnp.zeros(100), y], 1)


def _warnings(mode, Y, X):
    problem = jaxgsa.Problem(("a", "b"), ((-np.pi, np.pi),) * 2)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        analyze(problem, X, Y, mode=mode, n_classes=4, verbose=False)
    return [str(x.message) for x in w if "zero variance" in str(x.message)]


def test_joint_zero_variance_warning_does_not_claim_zero_index():
    X, Y = _zero_col_data()
    msgs = _warnings("multivariate", Y, X)
    assert len(msgs) == 1
    assert "indices will be 0" not in msgs[0]
    assert "k=0" in msgs[0]
    assert "joint transport" in msgs[0]
    # trajectory layout labels (t, k)
    msgs_t = _warnings("trajectory", Y[:, None, :], X)
    assert len(msgs_t) == 1 and "(t=0, k=0)" in msgs_t[0]


def test_joint_all_constant_warning_says_zero():
    X, _ = _zero_col_data()
    msgs = _warnings("multivariate", jnp.zeros((100, 2)), X)
    assert len(msgs) == 1
    assert "all indices will be 0" in msgs[0]


def test_univariate_zero_variance_warning_unchanged():
    X, Y = _zero_col_data()
    msgs = _warnings("univariate", Y, X)
    assert len(msgs) == 1 and "indices will be 0" in msgs[0]


def test_non_convergence_warning_mentions_tol_and_x64():
    X, Y = _zero_col_data()
    problem = jaxgsa.Problem(("a", "b"), ((-np.pi, np.pi),) * 2)
    with pytest.warns(jaxgsa.JaxgsaWarning, match="x64"):
        analyze(
            problem,
            X,
            Y[:, 1:].repeat(2, axis=1) + jnp.arange(2.0),
            mode="multivariate",
            n_classes=4,
            max_iter=2,
            tol=1e-12,
            verbose=False,
        )


def test_joint_warning_points_at_caller_for_ragged_outputs(X):
    """A ragged (dict) Y routes through irregular.py, but the warning still names this file."""
    y = np.asarray(X[:, 0] + X[:, 1] ** 2)
    Y = {
        "c1": (np.array([0.0, 1.0]), np.stack([np.zeros(N), y], 1)),
        "c2": (np.array([0.0, 0.5, 1.0]), np.stack([y, 2 * y, 3 * y], 1)),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        analyze(PROBLEM, X, Y, mode="trajectory", n_classes=4, verbose=False)
    hits = [w for w in caught if "zero variance" in str(w.message)]
    assert hits
    assert all(w.filename == __file__ for w in hits)


def _unit_problem(d: int) -> jaxgsa.Problem:
    return jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(d)})


def test_ot_point_cloud_grad_matches_finite_differences() -> None:
    """The checkpointed class cost keeps the implicit derivative exact."""
    with jax.enable_x64():
        n, d = 60, 2
        problem = _unit_problem(d)
        rng = np.random.default_rng(3)
        X = jnp.asarray(rng.random((n, d)))
        Y = jnp.stack([jnp.sin(4 * X[:, 0]) + 0.1 * X[:, 1], X[:, 0] * X[:, 1]], axis=1)
        direction = jnp.asarray(rng.normal(size=Y.shape))

        def loss(y):
            return jaxgsa.optimal_transport.indices(
                problem, X, y, mode="multivariate", n_classes=3, epsilon=0.1, tol=1e-12
            ).ot.sum()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = jax.grad(loss)(Y)
            h = 1e-5
            fd = (loss(Y + h * direction) - loss(Y - h * direction)) / (2 * h)
        along = float((g * direction).sum())
    np.testing.assert_allclose(along, float(fd), rtol=1e-5)


def _cat_problem() -> jaxgsa.Problem:
    return jaxgsa.Problem.from_dict(
        {
            "a": (0.0, 1.0),
            "b": (0.0, 1.0),
            "c": {"dist": "categorical", "probs": [0.5, 0.3, 0.2]},
        }
    )


@pytest.mark.parametrize(("categorical", "mode"), [(True, "univariate"), (False, "multivariate")])
def test_dummy_floor_is_the_same_folded_or_apart(
    categorical: bool, mode: Literal["univariate", "multivariate"]
) -> None:
    """The dummy groups fold into the real run without a bootstrap.

    With a bootstrap they run apart, on the original sample. The dummy key
    does not depend on ``n_bootstrap``, so both paths must give the same
    floor and the same point estimate.
    """
    n = 400
    rng = np.random.default_rng(4)
    X = rng.random((n, 3))
    if categorical:
        problem = _cat_problem()
        X[:, 2] = rng.integers(0, 3, n)
    else:
        problem = _unit_problem(3)
    X = jnp.asarray(X, jnp.float32)
    Y = jnp.stack([jnp.sin(6 * X[:, 0]) + X[:, 2], X[:, 1] * X[:, 0]], axis=1)
    key = jax.random.key(7)
    max_iter = 2000 if mode == "univariate" else 300

    def run(n_bootstrap: int) -> OTResult:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = jaxgsa.optimal_transport.analyze(
                problem,
                X,
                Y,
                mode=mode,
                dummy=True,
                key=key,
                max_iter=max_iter,
                n_bootstrap=n_bootstrap,
                verbose=False,
            )
        assert isinstance(out, OTResult)
        return out

    folded, apart = run(0), run(2)
    assert folded.ot_dummy is not None and apart.ot_dummy is not None
    assert folded.ot_dummy.shape == folded.ot.shape
    np.testing.assert_allclose(
        np.asarray(folded.ot_dummy), np.asarray(apart.ot_dummy), rtol=1e-5, atol=1e-7
    )
    np.testing.assert_allclose(np.asarray(folded.ot), np.asarray(apart.ot), rtol=1e-5, atol=1e-7)
    if not categorical:
        # Every continuous parameter shares the one continuous floor.
        floor = np.asarray(folded.ot_dummy)
        np.testing.assert_allclose(floor, floor[..., :1] * np.ones_like(floor), rtol=1e-6)
