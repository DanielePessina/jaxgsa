"""Adapter: the expansion and its bootstrap refits in Blood, a systems language.

For ``engine="blood"``, :func:`fit` replaces ``_hdmr_core`` and
:func:`bootstrap_indices` replaces the replicate loop of ``_bootstrap_indices``,
in ``hdmr.analyze`` and in ``shapley.analyze``. NumPy arrays go in and come out,
and the fits run in float64.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from jaxgsa._core.host import over_resamples
from jaxgsa._core.transforms import host_unit_interval
from jaxgsa._core.validation import YLayout
from jaxgsa.hdmr import _analyze as host
from jaxgsa.hdmr._engine import _compute_f_crits
from jaxgsa.problem import Problem


def bases(
    blood: ModuleType, problem: Problem, X: np.ndarray, *, order: int, n_intervals: int
) -> np.ndarray:
    """Return the B-spline bases of every row of ``X``."""
    unit = host_unit_interval(X, problem.input_specs)
    return blood.hdmr_basis(unit, n_intervals=n_intervals, pairs=min(order, X.shape[1]) == 2)


def totals(S: np.ndarray, D: int) -> np.ndarray:
    """Do the work of ``_compute_ST``: sum ``S`` over the terms that contain each input."""
    ST = S[..., :D].copy()
    order = 1 if S.shape[-1] == D else 2
    for j, pair in enumerate(host._get_hdmr_static_data(D, order, 1).c2):
        for d in pair:
            ST[..., d] += S[..., D + j]
    return ST


def _by_jax(problem: Problem, X: np.ndarray, Y_3d: np.ndarray, **options: Any) -> host._HDMRCore:
    """Fit with the JAX engine, for data on which a factorization of the kernel failed."""
    core = host._hdmr_core(problem, jnp.asarray(X), jnp.asarray(Y_3d), **options)
    arrays = {k: np.asarray(v) for k, v in core._asdict().items() if isinstance(v, jax.Array)}
    return core._replace(**arrays)


def fit(
    blood: ModuleType,
    problem: Problem,
    X: np.ndarray,
    Y_3d: np.ndarray,
    B: np.ndarray,
    *,
    layout: YLayout,
    zero_var: np.ndarray,
    check_ridge: bool,
    order: int,
    max_iter: int,
    n_intervals: int,
    ridge: float,
) -> host._HDMRCore:
    """Fit the expansion on the full sample.

    Args:
        blood: The engine.
        problem: Parameter names and distributions.
        X: Input samples, shape ``(N, D)``, in the dtype of ``Y_3d``.
        Y_3d: Outputs, shape ``(N, T, K)``.
        B: The :func:`bases` of ``X``.
        layout: Which rank the caller's outputs had.
        zero_var: Whether each output counts as constant, shape ``(T * K,)``.
        check_ridge: Whether to measure what the ridge takes from each term.
        order: As in :func:`jaxgsa.hdmr.analyze`.
        max_iter: As in :func:`jaxgsa.hdmr.analyze`.
        n_intervals: As in :func:`jaxgsa.hdmr.analyze`.
        ridge: As in :func:`jaxgsa.hdmr.analyze`.
    """
    (N, T, K), D, dtype = Y_3d.shape, X.shape[1], Y_3d.dtype
    host._check_rows(N, D, order, n_intervals)
    options = {"max_iter": max_iter, "n_intervals": n_intervals, "ridge": float(ridge)}
    found = blood.hdmr_fit(B, Y_3d.reshape(N, -1), inputs=D, losses=check_ridge, **options)
    if found is None:
        core = _by_jax(problem, X, Y_3d, order=order, check_ridge=check_ridge, **options)
        return core._replace(layout=layout)
    static = host._get_hdmr_static_data(D, min(order, D), n_intervals)
    m1, m2 = static.m1, static.m2
    Sa, S = (np.where(zero_var[:, None], np.nan, found[name]) for name in ("Sa", "S"))

    # The F-test of each term against the residuals of the terms of the lower orders.
    total, first, left = found["squares"]
    pair = np.arange(static.n) >= D
    size = np.where(pair, m2, m1)
    critical = np.where(pair, *_compute_f_crits(0.95, m1, m2, static.m3, N)[1::-1])
    before = np.where(pair, first[:, None], total[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        F = found["gain"] / size / ((before - found["gain"]) / np.maximum(N - size, 1))
        explained = np.where(zero_var, np.nan, 1 - left / total)

    c = found["coefficients"]
    C1 = c[:, : m1 * D].reshape(-1, m1, D)
    C2 = c[:, m1 * D :].reshape(-1, static.n2, m2).swapaxes(1, 2) if static.n2 else None
    Sa, S = (a.reshape(T, K, -1) for a in (Sa, S))
    return host._HDMRCore(
        Sa=Sa.astype(dtype),
        Sb=(S - Sa).astype(dtype),
        S=S.astype(dtype),
        ST=totals(S, D).astype(dtype),
        select=(F > critical).sum(axis=0).astype(dtype),
        rmse=(np.sqrt(left / N) / found["scale"]).astype(dtype),
        explained_variance=explained.astype(dtype),
        C1=C1.astype(dtype),
        C2=None if C2 is None else C2.astype(dtype),
        C3=None,
        f0=found["mean"].astype(dtype),
        order=min(order, D),
        streamed=False,
        c2=static.c2,
        c3=static.c3,
        layout=layout,
        ridge_loss=found["loss"] if check_ridge else None,
    )


def bootstrap_indices(
    blood: ModuleType,
    seed: int,
    n_bootstrap: int,
    problem: Problem,
    X: np.ndarray,
    Y_3d: np.ndarray,
    B: np.ndarray,
    *,
    zero_var: np.ndarray,
    order: int,
    max_iter: int,
    n_intervals: int,
    ridge: float,
) -> dict[str, np.ndarray]:
    """Refit the expansion on every row resample.

    Args:
        blood: The engine.
        seed: Seed of the draws.
        n_bootstrap: Number of replicates.
        problem: As in :func:`fit`, with the arguments that follow.
        X: Input samples.
        Y_3d: Outputs.
        B: The bases.
        zero_var: Whether each output counts as constant. Its draws are NaN.
        order: Expansion order.
        max_iter: Maximum backfitting iterations.
        n_intervals: B-spline intervals per dimension.
        ridge: Relative Tikhonov ridge.

    Returns:
        The draws of ``S``, ``ST``, ``Sa`` and ``Sb``, each of shape
        ``(n_bootstrap, T, K, terms)``.
    """
    (N, T, K), D = Y_3d.shape, X.shape[1]
    values = Y_3d.reshape(N, -1)
    options = {"max_iter": max_iter, "n_intervals": n_intervals, "ridge": float(ridge)}
    # With a non-finite basis every draw is NaN, also one without its row, as in the JAX engine.
    # (There, ``Sa`` of the other inputs is the state of the sweep that met the NaN.) An infinite
    # value of an unbounded input has a finite basis, because its CDF is 0 or 1.
    no_index = zero_var | (not np.isfinite(B).all())

    def refit(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Sa, S, ok = blood.hdmr(B, values, rows, inputs=D, **options)
        for r in () if no_index.all() else np.flatnonzero(~ok):
            core = _by_jax(problem, X[rows[r]], Y_3d[rows[r]], order=order, **options)
            Sa[r], S[r] = (a.reshape(T * K, -1) for a in (core.Sa, core.S))
        return Sa, S

    draws = over_resamples(blood, seed, n_bootstrap, N, refit)
    Sa, S = (np.where(no_index[:, None], np.nan, a).reshape(n_bootstrap, T, K, -1) for a in draws)
    # The warning about NaN draws lists the fields in this order, as with the JAX engine.
    fields = {"S": S, "ST": totals(S, D), "Sa": Sa, "Sb": S - Sa}
    return {name: a.astype(Y_3d.dtype) for name, a in fields.items()}
