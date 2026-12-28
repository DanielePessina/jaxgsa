"""The index estimators with and without the product form of the kernel.

``estimate_correlated_indices(kernel=...)`` must return the indices of the plain
route, which evaluates the surrogate at every conditional sample.
"""

from typing import Any

import numpy as np
import pytest

from jaxgsa._core.dependence import draws_for
from jaxgsa.problem import Problem
from jaxgsa.vkoga._indices import KernelSum, estimate_correlated_indices

_MARGINALS: dict[str, Any] = {
    "uniform": (0.0, 1.0),
    "normal": {"dist": "gaussian", "mean": 0.0, "variance": 1.0},
    "truncated": {"dist": "gaussian", "mean": 0.0, "variance": 1.0, "low": -0.5, "high": 3.0},
}


def _surrogate(d: int, gamma: float, slices: int = 2) -> KernelSum:
    rng = np.random.default_rng(d)
    # Narrow kernels at random centres are almost 0 everywhere. Beside a mean of
    # 1 their variance would be below the resolution of float64.
    mean = np.arange(slices) if gamma <= 3 else np.zeros(slices)
    return KernelSum(rng.random((40, d)), rng.normal(size=(40, slices)), gamma, mean)


def _predict(kernel: KernelSum, U: np.ndarray) -> np.ndarray:
    distance = ((U[:, None] - kernel.centers) ** 2).sum(-1)
    return np.exp(-kernel.gamma * distance) @ kernel.coefficients + kernel.mean


def _correlation(d: int, linked: int, rho: float) -> np.ndarray:
    R = np.eye(d)
    R[:linked, :linked] = rho
    np.fill_diagonal(R, 1.0)
    return R


@pytest.mark.parametrize("gamma", [0.05, 3.0, 50.0, 1e4])
@pytest.mark.parametrize(
    ("d", "marginal", "linked", "rho"),
    [
        (3, "uniform", 0, 0.0),
        (4, "normal", 4, 0.9),
        (4, "truncated", 2, 0.6),
        (15, "uniform", 15, 0.4),
    ],
)
def test_same_indices(d, marginal, linked, rho, gamma):
    problem = Problem.from_dict(
        {f"x{i}": _MARGINALS[marginal] for i in range(d)},
        correlation=_correlation(d, linked, rho) if linked else None,
    )
    kernel = _surrogate(d, gamma)
    evaluated: list[int] = []

    def predict(U: np.ndarray) -> np.ndarray:
        evaluated.append(U.shape[0])
        return _predict(kernel, U)

    kwargs: dict[str, Any] = dict(
        problem=problem,
        draws=draws_for(problem),
        predict=predict,
        n_outer=256,
        n_inner=64,
        n_variance=512,
        entropy=0,
        batch_size=700,
    )
    want = estimate_correlated_indices(**kwargs)
    full = sum(evaluated)
    evaluated.clear()
    got = estimate_correlated_indices(**kwargs, kernel=kernel)
    if gamma <= 3:
        # S_TU needs no row here, and S_TC at most half of the outer points.
        assert sum(evaluated) - 512 <= (full - 512) / 4
    for name in ("S_TC", "S_TU", "S_U"):
        a, b = getattr(want, name), getattr(got, name)
        np.testing.assert_allclose(b, a, rtol=1e-9, atol=1e-12, err_msg=name)


def test_same_indices_with_a_custom_sampler():
    def sampler(u, *, conditioning_rows=None, fixed_indices=()):
        rows = u.copy()
        for i in fixed_indices:
            assert conditioning_rows is not None
            rows[:, i] = conditioning_rows[:, i]
        return rows

    problem = Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)}).with_sampler(
        sampler, sampler_dimension=3
    )
    kernel = _surrogate(3, 2.0)
    kwargs: dict[str, Any] = dict(
        problem=problem,
        draws=draws_for(problem),
        predict=lambda U: _predict(kernel, U),
        n_outer=32,
        n_inner=64,
        n_variance=512,
        entropy=0,
        batch_size=None,
    )
    want = estimate_correlated_indices(**kwargs)
    got = estimate_correlated_indices(**kwargs, kernel=kernel)
    # Without x64 the unit-cube map of a custom sampler runs in float32.
    for name in ("S_TC", "S_TU", "S_U"):
        np.testing.assert_allclose(getattr(got, name), getattr(want, name), rtol=1e-5, atol=1e-6)
