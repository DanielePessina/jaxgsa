"""Result container for HSIC kernel-based sensitivity indices."""

from __future__ import annotations

from dataclasses import dataclass

from jax import Array

from jaxgsa._core.invalid import InvalidReport
from jaxgsa._core.result import CIInfo, FieldSpec, ResultSchema, SchemaResult
from jaxgsa.problem import Problem


@dataclass(frozen=True, repr=False)
class HSICResult(SchemaResult):
    """HSIC (Hilbert-Schmidt Independence Criterion) sensitivity analysis results.

    Index arrays have shape ``(D,)`` for a scalar output, ``(K, D)`` for a
    multi-output model, and ``(T, K, D)`` for a time-resolved analysis.

    Attributes:
        R2: Normalized first-order HSIC indices, shape ``(..., D)``.
            Each entry is ``HSIC(x_i, Y)`` divided by
            ``sqrt(HSIC(x_i, x_i) * HSIC(Y, Y))`` and lies in [0, 1]. A value
            of 0 means the parameter and the output are independent, and
            larger values mean stronger dependence.
        T: Total-order HSIC indices, shape ``(..., D)``. Each entry is
            the fraction of the joint dependence lost when parameter i is
            removed, so it also counts influence carried through interactions
            (analogous to ST).
        p_values: Permutation-test p-values, shape ``(..., D)``, for the null
            hypothesis that ``x_i`` and ``Y`` are independent. Small values
            mean the detected dependence is unlikely to be sampling noise.
        hsic_raw: Unnormalized ``HSIC(x_i, Y)`` values, shape ``(..., D)``.
            They depend on the kernel and on the scale of the data, so
            compare them only within one analysis.
        problem: Problem definition used for the analysis.
        invalid: What the non-finite check found in the sample, and which
            ``on_invalid`` policy ran. ``invalid.n_invalid == 0`` means the
            check ran and found nothing.
        bandwidth: The median-heuristic multiplier the kernels were built
            with. It is carried because the index depends on it: the same
            data at ``0.25`` and at the default ``1.0`` can rank the
            parameters differently, so a stored ``R2`` without its
            bandwidth does not say what it measured.
        n_perms: How many permutations the p-values rest on. A p-value
            cannot fall below ``1 / (n_perms + 1)``, so the floor of the
            reported values is a property of this number.
        ci: Always ``None``. HSIC reports permutation ``p_values`` and no
            confidence interval, because a row bootstrap of a V-statistic is
            biased upward. The field exists so every result carries ``ci``.
            See :class:`jaxgsa._core.result.CIInfo` for the other methods.
        engine: Which engine computed the result: ``"jax"``, ``"blood"`` or ``"rust"``.
    """

    R2: Array
    T: Array
    p_values: Array
    hsic_raw: Array
    problem: Problem
    invalid: InvalidReport
    bandwidth: float = 1.0
    n_perms: int = 200
    ci: CIInfo | None = None
    engine: str = "jax"

    _schema = ResultSchema(
        primary="R2",
        fields=(
            FieldSpec("R2"),
            FieldSpec("T"),
            FieldSpec("p_values"),
            FieldSpec("hsic_raw"),
        ),
        meta=("bandwidth", "n_perms", "engine"),
    )
