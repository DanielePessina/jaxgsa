"""Adapter: the expansion and its bootstrap refits in Blood, a systems language.

For ``engine="blood"``, :func:`fit` replaces ``_fit_pce_core`` and what
``analyze`` reads off the fit, and :func:`bootstrap_indices` replaces the
replicate loop of ``_bootstrap_indices``, in ``pce.analyze`` and in
``shapley.analyze``. NumPy arrays go in and come out.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import ModuleType

import jax.numpy as jnp
import numpy as np

from jaxgsa._core.host import Columns, over_resamples
from jaxgsa._core.moments import scale_down
from jaxgsa._core.transforms import host_unit_interval
from jaxgsa.pce import _analyze as host
from jaxgsa.pce._engine import WHITENED_MARGIN_MIN, TruncatedFamily, build_multi_index
from jaxgsa.problem import _CONTINUOUS_FAMILY_SPECS, GaussianSpec, Problem, UniformSpec


@dataclass(frozen=True)
class Fit:
    """An expansion fitted to every output, and what a refit on a resample needs.

    Attributes:
        Y: The outputs in the precision of the fit, ``(N, T, K)``.
        Phi: The design matrix, ``(N, P)``.
        multi_index: Multi-index of the expansion, ``(P, D)``.
        order: Its total degree.
        ridge: As in :func:`jaxgsa.pce.analyze`.
        fields: The coefficients, the indices, ``loo``, ``rmse``, ``share`` and ``ratio``
            of the engine's ``pce_fit``.
    """

    Y: np.ndarray
    Phi: np.ndarray
    multi_index: np.ndarray
    order: int
    ridge: float | None
    fields: dict[str, np.ndarray]


def _design_matrix(
    blood: ModuleType, problem: Problem, X: np.ndarray, multi_index: np.ndarray, order: int
) -> np.ndarray:
    """Do the work of ``_map_to_reference`` and ``build_design_matrix``."""
    k = np.arange(order + 1)
    # The orthonormal Legendre and Hermite polynomials as three-term recurrences.
    legendre = k / np.sqrt(np.maximum(4.0 * k**2 - 1, 1))
    hermite = np.sqrt(k)
    D = problem.n_params
    centre, width = np.zeros(D), np.ones(D)
    alpha, beta = np.zeros((D, order + 1)), np.empty((D, order + 1))
    by_cdf = []
    for d, spec in enumerate(problem.input_specs):
        if isinstance(spec, UniformSpec):
            centre[d], width[d] = (spec.low + spec.high) / 2, (spec.high - spec.low) / 2
            beta[d] = legendre
        elif isinstance(spec, _CONTINUOUS_FAMILY_SPECS):
            centre[d], width[d] = 0.5, 0.5
            beta[d] = legendre
            by_cdf.append(d)
        else:
            assert isinstance(spec, GaussianSpec)  # a categorical input was refused
            centre[d], width[d], family = host._gaussian_standardisation(spec, order)
            beta[d] = hermite
            if isinstance(family, TruncatedFamily):
                alpha[d, :order], beta[d] = family.alpha, family.root_beta
    if by_cdf:
        X = X.copy()
        X[:, by_cdf] = host_unit_interval(X[:, by_cdf], [problem.input_specs[d] for d in by_cdf])
    return blood.basis(X, centre, width, alpha, beta, multi_index)


def fit(
    blood: ModuleType,
    problem: Problem,
    X: np.ndarray,
    Y_3d: np.ndarray,
    *,
    order: int = 3,
    ridge: float | None = None,
    fit_ratio: float = 0.5,
    second: bool = True,
    factors: bool = True,
) -> Fit:
    """Fit the expansion on the full sample.

    The other arguments are those of ``_fit_pce_core``. :func:`bootstrap_indices` needs a
    fit with ``factors``, which take about as long as the fit itself.
    """
    work = np.dtype(jnp.result_type(X.dtype, Y_3d.dtype))
    if not np.issubdtype(work, np.floating):
        work = np.dtype(jnp.result_type(float))
    X, Y_3d = X.astype(work, copy=False), Y_3d.astype(work, copy=False)
    N, D = X.shape
    order = host._auto_order(D, N, order, fit_ratio)
    multi_index = build_multi_index(D, order)
    Phi = _design_matrix(blood, problem, X, multi_index, order)
    fields = blood.pce_fit(
        Phi,
        Y_3d.reshape(N, -1),
        multi_index > 0,
        ridge=ridge,
        second=second,
        factors=factors,
    )
    return Fit(Y_3d, Phi, multi_index, order, ridge, _with_slices(fields, Y_3d.shape[1:]))


def _with_slices(fields: dict[str, np.ndarray], slices: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Split the output axis, the first one of a field with outputs, into ``(T, K)``."""
    without = ("share", "ratio", "Q", "R0")
    return {
        name: a if name in without else a.reshape(*slices, *a.shape[1:])
        for name, a in fields.items()
    }


def bootstrap_indices(
    blood: ModuleType,
    seed: int,
    n_bootstrap: int,
    fit: Fit,
    fields: tuple[str, ...] = ("S1", "ST", "S2", "share", "ratio"),
    values: np.ndarray | None = None,
) -> tuple[np.ndarray, ...]:
    """Refit the expansion on every row resample.

    Args:
        blood: The engine.
        seed: Seed of the draws.
        n_bootstrap: Number of replicates.
        fit: The fit on the full sample.
        fields: What to return: ``"S1"``, ``"ST"``, ``"S2"``, ``"Sh"`` (the Shapley
            effects), ``"share"`` (the pivot share) or ``"ratio"`` (the ridge sensitivity).
        values: The resampled outputs, if not ``fit.Y``. The full-sample fit may
            use scaled outputs for the point estimate; the resamples need the
            caller's own values so each can pick its own scale.

    Returns:
        The draws of each field, ``n_bootstrap`` first. An index has the
        shape ``(T, K, D)`` after that, and ``S2`` has ``(T, K, D, D)``.
    """
    N, *slices = fit.Y.shape
    if values is None:
        values = fit.Y
    values = np.asarray(values, dtype=fit.Y.dtype).reshape(N, -1)
    active, second = fit.multi_index > 0, "S2" in fields
    limit = WHITENED_MARGIN_MIN[0 if values.dtype == np.float64 else 1]

    def refit(rows: np.ndarray) -> tuple[np.ndarray, ...]:
        draws = blood.pce(
            fit.fields["Q"],
            fit.fields["R0"],
            values,
            rows,
            active,
            ridge=fit.ridge,
            second=second,
        )
        # The margin is NaN where the kernel gave up, and NaN fails this test. Such a
        # resample is close to singular, and a QR of its own design serves it.
        for r in np.flatnonzero(~(draws["margin"] > limit)):
            Y = values[rows[r]]
            scale = scale_down(np, np.where(np.isfinite(Y), np.abs(Y), 0).max(axis=0))
            by_qr = blood.pce_fit(
                fit.Phi[rows[r]],
                Y * scale,
                active,
                ridge=fit.ridge,
                second=second,
                factors=False,
            )
            for name in fields:
                draws[name][r] = by_qr[name]
        kept = (draws[name] for name in fields)
        return tuple(a.reshape(len(a), *slices, *a.shape[2:]) if a.ndim > 1 else a for a in kept)

    return over_resamples(blood, seed, n_bootstrap, N, refit)


def fit_summary(fit: Fit, columns: Columns) -> tuple[np.ndarray, np.ndarray]:
    """Return the explained variance and the standard deviation of each output, ``(T, K)``.

    Args:
        fit: The fit.
        columns: The scan of the outputs that it read.
    """
    shape = fit.Y.shape[1:]
    variance = columns.variance.reshape(shape)
    constant = columns.constant.reshape(shape)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        explained = 1 - fit.fields["rmse"] ** 2 / variance
        return np.where(constant, np.nan, explained), np.where(constant, np.nan, np.sqrt(variance))
