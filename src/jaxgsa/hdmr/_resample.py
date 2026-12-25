"""The order-2 refit of a bootstrap resample from one weighted Gram matrix.

A resample repeats rows of the sample, and the B-spline bases are functions of
a row alone. So the bases are built once, for the sample. With ``W`` the
number of times each row was drawn, every matrix of the fit is a block of
``B^T W B``, where ``B`` holds the first-order and the pair bases. The indices
are quadratic forms in that matrix, so the refit needs no pass over the rows
after it.

It covers the fits that :func:`jaxgsa.hdmr._fit._pair_solver` solves by one
dense system, which only float64 fits do. The equations, the ridge and the
stopping rules are those of :func:`jaxgsa.hdmr._fit._fit_hdmr`.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import Array

from jaxgsa._core.batching import get_memory_budget
from jaxgsa.hdmr._engine import _build_B1, _build_B2
from jaxgsa.hdmr._fit import (
    _dense_pair_solve,
    _get_gram_backfit,
    _lane_setup,
    _pair_solver,
    _project_on_first_order,
    _ridge_scale,
)

# Largest part of the memory budget the bases and the matrices may take.
_BUDGET_SHARE = 4


def can_resample(
    N: int, D: int, L: int, *, order: int, n_intervals: int, dtype: jnp.dtype
) -> bool:
    """Say whether :func:`refit` serves this fit.

    Args:
        N: Number of rows.
        D: Number of inputs.
        L: Number of flattened output slices.
        order: Expansion order, clamped to ``D``.
        n_intervals: B-spline intervals per dimension.
        dtype: Dtype of the fit.

    Returns:
        ``True`` for an order-2 float64 fit that uses the dense pair solve and
        whose arrays fit a quarter of the memory budget.
    """
    if order != 2 or dtype != jnp.float64:
        return False
    m1 = n_intervals + 3
    n2 = D * (D - 1) // 2
    if _pair_solver(N, L, n2, m1**2, 8) != "dense":
        return False
    n_cols = m1 * D + m1**2 * n2
    # The bases and their weighted copy, the Gram matrix with the copies of
    # the pair solve, and the outputs with their coefficients.
    size = 2 * N * n_cols + 5 * n_cols**2 + 4 * L * (N + n_cols)
    return 8 * size * _BUDGET_SHARE <= get_memory_budget()


@partial(jax.jit, static_argnames=("n_intervals",))
def build_basis(X_n: Array, c2: Array, beta2: Array, *, n_intervals: int) -> Array:
    """Return the first-order and the pair bases of every row as one matrix.

    Args:
        X_n: Inputs in [0, 1], shape ``(N, D)``.
        c2: Parameter index pairs, shape ``(n2, 2)``.
        beta2: Tensor-product basis index table, shape ``(m2, 2)``.
        n_intervals: B-spline intervals per dimension.

    Returns:
        Shape ``(N, P + n2 * m2)`` with ``P = m1 * D``. Column ``m * D + j`` is
        first-order basis function ``m`` of input ``j``. Column
        ``P + j * m2 + m`` is basis function ``m`` of pair ``j``.
    """
    N = X_n.shape[0]
    B1 = _build_B1(X_n, n_intervals)
    B2 = _build_B2(B1, c2, beta2)
    return jnp.concatenate([B1.reshape(N, -1), B2.transpose(0, 2, 1).reshape(N, -1)], axis=1)


@partial(jax.jit, static_argnames=("n_intervals",))
def build_first_order_basis(X_n: Array, *, n_intervals: int) -> Array:
    """Return the first ``P`` columns of :func:`build_basis`, for an order-1 fit."""
    return _build_B1(X_n, n_intervals).reshape(X_n.shape[0], -1)


def refit(
    rows: Array,
    B: Array,
    Y_nl: Array,
    *,
    D: int,
    n_intervals: int,
    max_iter: int,
    ridge: float,
) -> tuple[Array, Array, Array]:
    """Refit the order-2 expansion on the rows ``rows`` and return its indices.

    Args:
        rows: Drawn row indices, shape ``(N,)``.
        B: Bases of the sample from :func:`build_basis`.
        Y_nl: Outputs with the slices flattened, shape ``(N, L)``.
        D: Number of inputs.
        n_intervals: B-spline intervals per dimension.
        max_iter: Maximum backfitting iterations.
        ridge: Relative Tikhonov ridge.

    Returns:
        ``(Sa, Sb, S)``, each of shape ``(L, D + n2)``.
    """
    N, L = Y_nl.shape
    m1 = n_intervals + 3
    m2, n2, P = m1**2, D * (D - 1) // 2, m1 * D
    weights = jnp.zeros(N, B.dtype).at[rows].add(1.0)[:, None]
    scale, V_Y, zero_var, shift = _lane_setup(Y_nl[rows], None, B.dtype, 0)

    H = B.T @ (weights * B)
    G1 = H[:P, :P]
    G12 = H[:P, P:].reshape(P, n2, m2).transpose(0, 2, 1)  # (P, m2, n2)
    G22 = H[P:, P:]
    colsum = weights[:, 0] @ B

    # A row that was not drawn must not enter, not even as 0 * NaN.
    Z = jnp.where(weights > 0, Y_nl * scale - shift, 0.0)
    mean_z = weights[:, 0] @ Z / N
    moments = (weights * (Z - mean_z)).T @ B  # (L, P + n2 * m2)

    # First order: the backfit of _fit_hdmr on its Gram blocks.
    G1_blocks = G1.reshape(m1, D, m1, D).transpose(1, 0, 3, 2)
    diag = jnp.arange(D)
    b1 = moments[:, :P].reshape(L, m1, D).transpose(0, 2, 1)
    C1 = _get_gram_backfit(m1, D, max_iter, ridge)(G1_blocks, G1_blocks[diag, :, diag, :], b1)
    c1 = C1.reshape(L, P)

    # Pairs: projected off the first-order space, then solved together.
    term_ridge = max(ridge, float(jnp.finfo(B.dtype).eps) ** 0.5)
    A = _project_on_first_order(G1, G12)
    pairs = jnp.arange(n2)
    BtB = G22.reshape(n2, m2, n2, m2)[pairs, :, pairs, :]
    raw_scale = _ridge_scale(BtB)
    BtB = BtB - jnp.einsum("pmj,pnj->jmn", A, G12)
    BtB = (BtB + BtB.transpose(0, 2, 1)) / 2
    rhs = (moments[:, P:] - c1 @ H[:P, P:]).reshape(L, n2, m2)
    rhs = rhs - jnp.einsum("pmj,lp->ljm", A, moments[:, :P] - c1 @ G1)
    C2 = _dense_pair_solve(
        G22, G12, A, BtB, rhs[None], jnp.asarray(term_ridge, B.dtype), raw_scale
    )[0]  # (L, m2, n2)

    # Term j is B g_j. A pair term is its basis minus the projection A, so
    # g_j also holds the first-order coefficients -A_j C2_j.
    folded = jnp.einsum("pmj,lmj->ljp", A, C2)
    total = jnp.concatenate(
        [c1 - jnp.sum(folded, axis=1), C2.transpose(0, 2, 1).reshape(L, n2 * m2)], axis=1
    )
    # B^T W (y0 - mean(y0)), with y0 the sum of all terms.
    Ht = total @ H - (total @ colsum)[:, None] * colsum / N
    cov1 = jnp.sum((c1 * Ht[:, :P]).reshape(L, m1, D), axis=1)
    cov2 = jnp.einsum("lmj,ljm->lj", C2, Ht[:, P:].reshape(L, n2, m2))
    cov2 = cov2 - jnp.einsum("ljp,lp->lj", folded, Ht[:, :P])
    mean1 = jnp.sum((c1 * colsum[:P]).reshape(L, m1, D), axis=1) / N
    projected = colsum[P:].reshape(n2, m2) - jnp.einsum("p,pmj->jm", colsum[:P], A)
    mean2 = jnp.einsum("jm,lmj->lj", projected, C2) / N
    var1 = jnp.einsum("lmj,jmn,lnj->lj", C1, G1_blocks[diag, :, diag, :], C1) - N * mean1**2
    var2 = jnp.einsum("lmj,jmn,lnj->lj", C2, BtB, C2) - N * mean2**2

    # NaN on the slices the zero-variance test flags, as in _get_finalize.
    V = jnp.where(zero_var, jnp.nan, V_Y)[:, None] * N
    Sa = jnp.maximum(jnp.concatenate([var1, var2], axis=1), 0.0) / V
    S = jnp.concatenate([cov1, cov2], axis=1) / V
    return Sa, S - Sa, S
