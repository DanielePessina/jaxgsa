"""Shapley-effect aggregation from ANOVA subset variances.

Implements the exact Shapley-value allocation of output variance across
inputs (Owen, 2014). Given the partial variance ``V_u`` of every modelled
ANOVA subset ``u``, the Shapley effect of input ``i`` is
``Sh_i = sum_{u : i in u} V_u / |u|``. Each term's variance is split equally
among its participants. The aggregation is a single weighted matrix product,
batched over any leading output dimensions.

:func:`_shapley_result_from_variances` is the shared tail both surrogate
backends finish with. It lives here rather than in ``_analyze`` because
``PCEResult`` and ``HDMRResult`` call it, and a method package should not have
to import a sibling's private analysis module to reach it.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from jax import Array

from jaxgsa._core.dispatch import on_either
from jaxgsa._core.invalid import InvalidReport
from jaxgsa.shapley._result import ShapleyResult

if TYPE_CHECKING:
    from jaxgsa.problem import Problem


def build_membership(subsets: Sequence[tuple[int, ...]], D: int) -> np.ndarray:
    """Build the boolean membership matrix of ANOVA terms over parameters.

    Args:
        subsets: One parameter-index tuple per modelled ANOVA term,
            e.g. ``[(0,), (1,), (2,), (0, 1), (0, 2)]``.
        D: Number of parameters.

    Returns:
        Boolean array of shape ``(n_terms, D)`` where entry ``[t, d]`` marks
        whether parameter ``d`` participates in term ``t``.
    """
    membership = np.zeros((len(subsets), D), dtype=bool)
    for t, u in enumerate(subsets):
        membership[t, list(u)] = True
    return membership


def shapley_from_variances(
    xp: Any,
    V: Array,
    membership: Array | np.ndarray,
) -> tuple[Array, Array, Array]:
    """Aggregate per-term variance fractions into Shapley, S1, and ST indices.

    Args:
        xp: The array module, ``jax.numpy`` or ``numpy``.
        V: Variance fraction of each modelled ANOVA term, shape
            ``(..., n_terms)``. It is already normalized so the modelled
            terms sum to 1, that is, divided by the total decomposed variance
            ``sum_u V_u``. Leading dimensions (output, time) are batched
            through unchanged.
        membership: Boolean membership matrix from
            :func:`build_membership`, shape ``(n_terms, D)``.

    Returns:
        Tuple ``(Sh, S1, ST)``, each of shape ``(..., D)``:
            Sh: Shapley effects ``sum_{u:i in u} V_u / |u|``.
            S1: First-order indices (singleton terms only).
            ST: Total-order indices ``sum_{u:i in u} V_u``.
    """
    card = membership.sum(axis=1)  # |u| per term
    M = xp.asarray(membership, dtype=V.dtype)
    # The three indices only differ in how a term's variance is credited to
    # its participants: split evenly (Shapley), singletons only (S1), or in
    # full (ST). All three are therefore weighted variants of one matmul.
    Sh = (V / xp.asarray(card, dtype=V.dtype)) @ M
    S1 = V @ xp.asarray(membership & (card[:, None] == 1), dtype=V.dtype)
    ST = V @ M
    return Sh, S1, ST


def _normalize_partial_variances(
    xp: Any,
    partial: Array,
    explained_variance: Array,
) -> Array:
    """Normalize term contributions while preserving degenerate output slices.

    Args:
        xp: The array module, ``jax.numpy`` or ``numpy``.
        partial: Per-term variance contributions, shape ``(..., n_terms)``.
        explained_variance: Per-slice fit diagnostic, shape ``(...,)``;
            non-finite slices are propagated as NaN.

    Returns:
        ``partial / partial.sum(axis=-1)`` with degenerate slices (zero or
        non-finite total, non-finite explained variance) set to NaN.
    """
    total = xp.sum(partial, axis=-1, keepdims=True)
    invalid = (
        (total == 0)
        | ~xp.isfinite(total)
        | ~xp.isfinite(xp.asarray(explained_variance)[..., None])
    )
    return xp.where(invalid, xp.nan, partial / xp.where(invalid, 1.0, total))


@on_either
def _allocate_variances(
    xp: Any, partial: Array, explained: Array, membership: Array | np.ndarray
) -> tuple[Array, Array, Array]:
    """Normalize ``partial`` and allocate it to ``(Sh, S1, ST)`` in one jitted call.

    Run eagerly, the normalization and the three weighted matmuls compile as
    a dozen tiny programs on the first call. Jitted, they compile once per
    shape. The membership matrix is an argument, not a constant, so a new
    matrix of the same shape does not compile again. NumPy arrays stay in NumPy.

    Args:
        xp: The array module, which the caller does not pass.
        partial: Per-term variance contributions, shape ``(..., n_terms)``.
        explained: Per-slice fit diagnostic, shape ``(...,)``.
        membership: Boolean membership matrix, shape ``(n_terms, D)``.

    Returns:
        Tuple ``(Sh, S1, ST)``, each of shape ``(..., D)``.
    """
    normalized = _normalize_partial_variances(xp, partial, explained)
    return shapley_from_variances(xp, normalized, membership)


def _shapley_result_from_variances(
    partial: Array,
    membership: np.ndarray,
    explained: Array,
    *,
    problem: "Problem",
    backend: Literal["hdmr", "pce"],
    order: int,
    invalid: InvalidReport,
    include_correlative: bool = False,
    engine: str = "jax",
) -> ShapleyResult:
    """Finish a Shapley analysis from a surrogate's variance decomposition.

    This is the single shared tail of both ``shapley()`` result methods. It
    normalizes the partial variances so the modelled terms sum to 1,
    allocates each term's share equally among its participants, and assembles
    the result. Callers perform their fitted-state precheck and decomposition
    before delegating here.

    Args:
        partial: Per-term variance contributions, shape ``(..., n_terms)``.
        membership: Boolean matrix marking which parameters participate in
            each term, shape ``(n_terms, D)``.
        explained: Per-slice explained-variance diagnostic, shape ``(...,)``.
            For HDMR this is the same array as ``partial.sum(axis=-1)``; for
            PCE it is that sum divided by ``Var(Y)``.
        problem: Problem definition carried onto the result.
        backend: Surrogate backend label, ``"hdmr"`` or ``"pce"``.
        order: Effective surrogate order actually used.
        invalid: The non-finite report the surrogate's ``analyze`` produced,
            carried through unchanged. This tail never applies the policy
            itself; the backend already did, exactly once.
        include_correlative: Whether the correlative ANCOVA part was folded
            into ``partial`` (HDMR only).
        engine: Name of the engine that fitted the surrogate.

    Returns:
        ShapleyResult with ``Sh``/``S1``/``ST``, the diagnostic, and
        provenance fields.

    Note:
        Nothing here warns about the fit. The backend's own ``analyze`` read
        the same diagnostic and warned about it before this result existed,
        and warning again would report one problem twice.
    """
    Sh, S1, ST = _allocate_variances(partial, explained, membership)
    return ShapleyResult(
        Sh=Sh,
        S1=S1,
        ST=ST,
        problem=problem,
        backend=backend,
        explained_variance=explained,
        order=order,
        invalid=invalid,
        include_correlative=include_correlative,
        engine=engine,
    )
