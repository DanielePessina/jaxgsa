"""Adapter: the surrogate work of ``vkoga.analyze`` in Blood, a systems language.

For ``engine="blood"`` this replaces the scores of the cross-validation grid,
the fit, and the evaluation of the surrogate, and nothing else. The checks,
the fold assignment, the grid choice, the input draws, the index estimators
and the warnings are the code both engines share.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxgsa._core.engines import host_outputs, load_engine
from jaxgsa.vkoga._engine import _cv_workers, _fold_of, _VKOGAState

_METHOD = "jaxgsa.vkoga.analyze"


def cross_validate(
    U: Array,
    Y: Array,
    *,
    gammas: np.ndarray,
    ridges: np.ndarray,
    max_centers: int,
    n_folds: int,
    seed: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Score the grid as :func:`jaxgsa.vkoga._engine._cross_validate` does.

    Args:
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
    kernels = load_engine("blood", _METHOD)
    x, y = np.asarray(U), host_outputs(Y, _METHOD)
    n, n_slices = y.shape
    n_folds = min(n_folds, n)
    n_tasks = len(gammas) * n_folds
    sse = kernels.vkoga_cv(
        x,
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
    U: Array, Y: Array, y_mean: Array, *, gamma: float, ridge: float, max_centers: int
) -> tuple[
    _VKOGAState, Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray, int], np.ndarray]
]:
    """Fit the surrogate and return it with its two evaluators.

    The state holds the coefficients as a float64 NumPy array. Its other
    fields have the dtype of ``U``.

    Args:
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
    kernels = load_engine("blood", _METHOD)
    x, y = np.asarray(U, dtype=np.float64), host_outputs(Y, _METHOD)
    picks, coef = kernels.vkoga_fit(x, y, gamma, ridge, max_centers=max_centers)
    centers = x[picks]
    if not len(picks):
        # An output of zeros selects no centre. One with coefficient 0 keeps
        # the shapes valid.
        centers, coef = x[:1], np.zeros((1, y.shape[1]))
    mean = np.asarray(y_mean, dtype=np.float64)

    def group_mean(points: np.ndarray, group: int) -> np.ndarray:
        return kernels.vkoga_eval(points, centers, coef, mean, gamma, group=group)

    error = kernels.vkoga_eval(x, centers, coef, np.zeros_like(mean), gamma) - y
    state = _VKOGAState(
        centers=jnp.asarray(centers, U.dtype),
        coefficients=cast(Array, coef),  # analyze() converts it
        gamma=jnp.asarray(gamma, U.dtype),
        ridge=jnp.asarray(ridge, U.dtype),
        n_centers=jnp.asarray(len(picks), jnp.int32),
        rmse=jnp.asarray(np.sqrt(np.mean(error**2, axis=0)), U.dtype),
    )
    return state, lambda points: group_mean(points, 1), group_mean


def exact_kernel(
    state: _VKOGAState, coefficients: np.ndarray, y_mean: Array, gamma: float
) -> Callable[[Array], Array]:
    """Return an evaluator that works in float64 and returns the dtype of the state.

    It is for ``result.predict`` after a float32 fit. The coefficients are large
    at a small ``gamma``, and a sum with them in float32 loses most digits.

    Args:
        state: Fitted surrogate in float32. The centres are exact.
        coefficients: The float64 coefficients, shape ``(m, S)``.
        y_mean: Training mean to add back, shape ``(S,)``.
        gamma: Kernel shape of the fit.

    Returns:
        A function that maps ``(rows, D)`` points to ``(rows, S)`` outputs. It
        needs concrete arrays.

    Raises:
        ImportError: If this installation has no Blood engine.
    """
    kernels = load_engine("blood", "jaxgsa.vkoga.VKOGAResult.predict")
    dtype = state.centers.dtype
    centers = np.asarray(state.centers, dtype=np.float64)

    def kernel(U: Array) -> Array:
        with np.errstate(over="ignore"):  # a value that does not fit is infinite
            values = kernels.vkoga_eval(np.asarray(U), centers, coefficients, y_mean, gamma)
            return jnp.asarray(values.astype(dtype))

    return kernel
