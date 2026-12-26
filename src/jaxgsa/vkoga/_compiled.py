"""Adapter: the surrogate work of ``vkoga.analyze`` in a compiled engine.

For a compiled engine this gives the scores of the cross-validation grid, the
fit, the evaluation of the surrogate and the bootstrap resamples. The fold
assignment, the grid choice, the quasi-random index samples and the index
estimators run in NumPy and SciPy for both engines.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.dependence import CustomDraws
from jaxgsa._core.engines import load_engine
from jaxgsa._core.host import kernel_outputs
from jaxgsa._core.transforms import host_unit_interval
from jaxgsa.vkoga._engine import _cv_workers, _fold_of, _VKOGAState

_METHOD = "jaxgsa.vkoga.analyze"


class HostCustomDraws(CustomDraws):
    """The draws of a custom sampler, mapped to CDF coordinates without JAX."""

    def to_unit(self, rows: np.ndarray) -> np.ndarray:
        """Map physical rows through the declared marginal CDFs."""
        return host_unit_interval(rows, self.problem.input_specs)


def resamples(
    blood: ModuleType, seed: int, n_bootstrap: int, n_rows: int
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield the training rows ``(n_rows,)`` of each replicate and the entropy of its indices."""
    row_seed, index_seed = blood.split_seed(seed, 2)
    for replicate, entropy in enumerate(blood.split_seed(index_seed, n_bootstrap)):
        yield blood.draw_rows(row_seed, 1, n_rows, first=replicate)[0], entropy


def cross_validate(
    blood: ModuleType,
    U: np.ndarray,
    Y: np.ndarray,
    *,
    gammas: np.ndarray,
    ridges: np.ndarray,
    max_centers: int,
    n_folds: int,
    seed: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score the grid as :func:`jaxgsa.vkoga._engine._cross_validate` does.

    Args:
        blood: The engine.
        U: Training inputs, shape ``(n, D)``.
        Y: Centred training outputs, shape ``(n, S)``.
        gammas: Candidate kernel shapes, ``(G,)``.
        ridges: Candidate regularisation values, ``(R,)``.
        max_centers: Centre cap of each fit.
        n_folds: Number of folds.
        seed: Seed of the fold assignment.

    Returns:
        The held-out RMSE per slice, ``(G, R, S)``, and over all slices, ``(G, R)``.
    """
    y = kernel_outputs(Y, _METHOD, blood.ENGINE)
    n, n_slices = y.shape
    n_folds = min(n_folds, n)
    n_tasks = len(gammas) * n_folds
    sse = blood.vkoga_cv(
        U,
        y,
        _fold_of(n, n_folds, seed),
        gammas,
        ridges,
        n_folds=n_folds,
        max_centers=min(max_centers, n),
        workers=_cv_workers(n, n_slices, min(max_centers, n), len(ridges), 8, n_tasks),
    )
    per_slice = np.sqrt(sse.sum(axis=1) / n)
    pooled = np.sqrt(sse.sum(axis=(1, 3)) / (n * n_slices))
    return per_slice, pooled


def fit(
    blood: ModuleType,
    U: np.ndarray,
    Y: np.ndarray,
    y_mean: np.ndarray,
    *,
    gamma: float,
    ridge: float,
    max_centers: int,
) -> tuple[
    _VKOGAState, Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray, int], np.ndarray]
]:
    """Fit the surrogate and return it with its two evaluators.

    The state holds NumPy arrays. The coefficients are in float64, and the
    other fields have the dtype of ``U``.

    Args:
        blood: The engine.
        U: Training inputs, shape ``(n, D)``.
        Y: Centred training outputs, shape ``(n, S)``.
        y_mean: Training mean the evaluators add back, shape ``(S,)``.
        gamma: Kernel shape.
        ridge: Regularisation.
        max_centers: Centre cap.

    Returns:
        ``(state, predict, group_mean)``. ``predict`` maps ``(rows, D)`` points
        to ``(rows, S)`` outputs; ``group_mean(points, g)`` returns the means
        over consecutive groups of ``g`` rows.
    """
    x, y = np.asarray(U, dtype=np.float64), kernel_outputs(Y, _METHOD, blood.ENGINE)
    picks, coef = blood.vkoga_fit(x, y, gamma, ridge, max_centers=max_centers)
    centers = x[picks]
    if not len(picks):
        # An output of zeros selects no centre. One with coefficient 0 keeps
        # the shapes valid.
        centers, coef = x[:1], np.zeros((1, y.shape[1]))
    mean = np.asarray(y_mean, dtype=np.float64)

    def group_mean(points: np.ndarray, group: int) -> np.ndarray:
        return blood.vkoga_eval(points, centers, coef, mean, gamma, group=group)

    error = blood.vkoga_eval(x, centers, coef, np.zeros_like(mean), gamma) - y
    fields: dict[str, Any] = dict(
        centers=centers.astype(U.dtype),
        coefficients=coef,
        gamma=np.asarray(gamma, U.dtype),
        ridge=np.asarray(ridge, U.dtype),
        n_centers=np.asarray(len(picks), np.int32),
        rmse=np.sqrt(np.mean(error**2, axis=0)).astype(U.dtype),
    )
    return _VKOGAState(**fields), lambda points: group_mean(points, 1), group_mean


def exact_kernel(
    engine: str, state: _VKOGAState, coefficients: np.ndarray, y_mean: Array, gamma: float
) -> Callable[[Array], Array]:
    """Return an evaluator that works in float64 and returns the dtype of the state.

    It is for ``result.predict`` after a float32 fit. The coefficients are large
    at a small ``gamma``, and a sum with them in float32 loses most digits.

    Args:
        engine: Name of the compiled engine that made the fit.
        state: Fitted surrogate in float32. The centres are exact.
        coefficients: The float64 coefficients, shape ``(m, S)``.
        y_mean: Training mean to add back, shape ``(S,)``.
        gamma: Kernel shape of the fit.

    Returns:
        A function that maps ``(rows, D)`` points to ``(rows, S)`` outputs. It
        needs concrete arrays.

    Raises:
        ImportError: If this installation does not have that engine.
    """
    blood = load_engine(engine, "jaxgsa.vkoga.VKOGAResult.predict")
    dtype = state.centers.dtype
    centers = np.asarray(state.centers, dtype=np.float64)

    def kernel(U: Array) -> Array:
        with np.errstate(over="ignore"):  # a value that does not fit is infinite
            values = blood.vkoga_eval(np.asarray(U), centers, coefficients, y_mean, gamma)
            return jnp.asarray(values.astype(dtype))

    return kernel
