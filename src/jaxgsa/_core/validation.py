"""Shared input/output validation and labeling for analysis entrypoints.

The helpers here do four jobs. They check the canonical ``(N, D)`` input and
``(N,)`` / ``(N, K)`` / ``(N, T, K)`` output contracts. They promote outputs to
the canonical 3-D layout, and squeeze the inserted singleton axes back out of
the results. They resolve output and time coordinate labels for the result
containers. Finally, they gate the methods that cannot handle a correlated or
categorical problem.
"""

from __future__ import annotations

import warnings
from enum import Enum
from typing import TYPE_CHECKING, Any, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer

from jaxgsa._core import cpu, moments
from jaxgsa._core.dispatch import AnyArray
from jaxgsa._core.warning_types import JaxgsaWarning

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from jaxgsa.problem import Problem


class YLayout(Enum):
    """Which rank of ``Y`` the caller passed, before the promotion to 3-D.

    Every analysis works on ``(N, T, K)``, and ``_prepare_Y`` inserts whatever
    axes are missing. The result arrays then have to come back out at the
    caller's own rank. Two same-typed booleans could not do this job: they
    admit a fourth combination the promotion never produces (an inserted K
    axis with a real T axis), and are easy to hand over in the wrong order.
    One value with three members can only say something true.

    Attributes:
        SCALAR: The caller passed ``(N,)``; both T and K were inserted.
        MULTI_OUTPUT: The caller passed ``(N, K)``; only T was inserted.
        TIME_SERIES: The caller passed ``(N, T, K)``; nothing was inserted.
    """

    SCALAR = 1
    MULTI_OUTPUT = 2
    TIME_SERIES = 3

    def squeeze(self, arr: Any, *, n_trailing: int = 1) -> Any:
        """Undo the promotion, for one result field.

        The ``(T, K)`` slice axes sit immediately before ``n_trailing``
        trailing axes, and are addressed relative to the end. The ``Ellipsis``
        therefore leaves any leading axes alone, such as a confidence array's
        ``[lower, upper]`` axis. ``n_trailing`` says how many axes follow
        ``K``: ``1`` for the usual ``(..., T, K, D)`` point and confidence
        arrays, ``2`` for ``(..., T, K, D, D)`` pair matrices, and ``0`` for
        per-slice ``(..., T, K)`` scalars.

        Args:
            arr: Array whose axes are ``(..., T, K)`` plus ``n_trailing``
                trailing axes.
            n_trailing: Number of axes after K.

        Returns:
            The array with the inserted singleton axes removed.
        """
        at = arr.ndim - n_trailing  # the first axis after K
        if self is YLayout.SCALAR:
            return _reshape_without_copy(arr, arr.shape[: at - 2] + arr.shape[at:])
        if self is YLayout.MULTI_OUTPUT:
            return _reshape_without_copy(arr, arr.shape[: at - 2] + arr.shape[at - 1 :])
        return arr


def _default_output_names(K: int, problem: Problem) -> list[str]:
    """Resolve the output coordinate labels, defaulting to ``y0``, ``y1``, ....

    Args:
        K: Number of output variables.
        problem: Problem definition, which may carry ``output_names``.

    Returns:
        A list of ``K`` string labels.
    """
    if problem.output_names is not None:
        if len(problem.output_names) != K:
            raise ValueError(f"output_names length {len(problem.output_names)} != K={K}")
        return list(problem.output_names)
    return [f"y{i}" for i in range(K)]


def _validate_x(problem: Problem, X: AnyArray) -> None:
    """Validate the shared ``(N, D)`` input-matrix contract.

    Args:
        problem: Problem definition with ``n_params`` parameters.
        X: Input sample matrix, expected shape ``(N, D)``.

    Raises:
        ValueError: If ``X`` is not 2-D, has no rows, or its column count
            does not match the problem.
    """
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (N, D), got ndim={X.ndim}")
    if X.shape[0] == 0:
        raise ValueError("X must have at least one row, got 0")
    if X.shape[1] != problem.n_params:
        raise ValueError(
            f"X has {X.shape[1]} columns but problem has {problem.n_params} parameters"
        )


def to_device(a: object, *, like: Any = None) -> Array:
    """Bring an array-like onto the device without compiling a copy.

    ``jnp.asarray`` on a NumPy array stages a small compiled program
    for every new shape, which is a first-call compile. ``jax.device_put``
    moves the same bytes with no compile. With x64 off a float64 array is
    cast on the host first, which gives the same float32 values (both round
    to nearest even).

    Args:
        a: Anything ``jnp.asarray`` accepts.
        like: An array whose device a NumPy array goes to, see
            :func:`jaxgsa._core.cpu.put`. ``None`` means the default device.

    Returns:
        The array on the device, in the dtype ``jnp.asarray`` would give it.
    """
    a = cpu.native(a)
    # Only a plain ndarray: subclasses such as masked arrays keep the
    # jnp.asarray path, which refuses them instead of dropping the mask.
    if type(a) is np.ndarray and a.dtype.kind in "fiub":
        target = jax.dtypes.canonicalize_dtype(a.dtype)
        if target != a.dtype:
            a = np.asarray(a, dtype=target)
        return cpu.put(a, like=like)
    return jnp.asarray(a)


def row_count_message(
    n_rows: int,
    n_expected: int,
    expected_from: str = "X",
    detail: str = "",
) -> str:
    """Build the "wrong number of Y rows" error text.

    This is the one source of the message. ``_validate_output`` and the
    design-based methods that check the row count themselves (such as eFAST)
    all call it, so the wording cannot drift between methods.

    Args:
        n_rows: The number of rows ``Y`` actually has.
        n_expected: The number of rows ``Y`` must have.
        expected_from: What fixes ``n_expected``. ``"X"`` means the caller's
            input matrix. Any other value names the design attribute to
            evaluate, such as ``"design.samples"``.
        detail: Optional text placed after the expected count, such as how
            the design arrives at that count. Include a leading space.

    Returns:
        The error text, naming both the mismatch and how to fix it.
    """
    if expected_from == "X":
        return (
            f"Y has {n_rows} rows but X has {n_expected}{detail}; "
            "pass one row of Y for each row of X, as (N,), (N, K), or (N, T, K)"
        )
    return (
        f"Y has {n_rows} rows but the design has {n_expected}{detail}; "
        f"evaluate the model once per row of {expected_from}, in order"
    )


def _validate_output(
    Y: Array,
    n_expected: int | None,
    problem: Problem | None = None,
    expected_from: str = "X",
    convert: Callable[[Any], Any] = to_device,
) -> Array:
    """Validate a model output using the canonical jaxgsa axis layouts.

    Accepted layouts are ``(N,)``, ``(N, K)``, and ``(N, T, K)``. The sample
    axis must be first. jaxgsa deliberately does not infer or transpose axes.

    Args:
        Y: User-supplied output array, 1-D to 3-D.
        n_expected: Expected sample count, or ``None`` when it is derived by
            the calling method.
        problem: Optional problem definition used to validate output labels.
        expected_from: What fixes ``n_expected``. ``"X"`` (the default) means
            the caller's input matrix. Any other value names the design
            attribute to evaluate, such as ``"design.samples"``, and the
            error then talks about the design.
        convert: How to make the array. A compiled engine passes a function
            that makes a NumPy array.

    Returns:
        The validated array.

    Raises:
        ValueError: If the rank or leading sample dimension is invalid.
    """
    Y = convert(Y)
    if Y.ndim not in (1, 2, 3):
        raise ValueError(f"Y must be 1-D (N,), 2-D (N, K), or 3-D (N, T, K), got ndim={Y.ndim}")
    if Y.shape[0] == 0:
        raise ValueError("Y must have at least one row, got 0")
    if jnp.issubdtype(Y.dtype, jnp.complexfloating):
        raise ValueError(f"indices are defined for real outputs, got Y with dtype {Y.dtype}")
    if Y.ndim > 1 and Y.size == 0:
        raise ValueError("Y has no outputs")
    if n_expected is not None and Y.shape[0] != n_expected:
        raise ValueError(row_count_message(int(Y.shape[0]), n_expected, expected_from))
    if problem is not None and problem.output_names is not None:
        n_outputs = 1 if Y.ndim == 1 else Y.shape[-1]
        if len(problem.output_names) != n_outputs:
            raise ValueError(
                f"output_names length {len(problem.output_names)} does not match "
                f"the output axis K={n_outputs}"
            )
    return Y


# Correlation-tolerant routes, keyed in the order the rejection message
# lists them: the variance-based routes come first, since they answer the
# same question the refused method was asked. A method registered but not
# listed here sorts after these, alphabetically. The value is the hand-kept
# parenthetical for that route, or "" for a route that needs none. Keying
# order and note together in one dict is what stops the list drifting: a new
# dependence-tolerant method appears in the message the moment it registers,
# note or no note.
_CORRELATION_ROUTES: dict[str, str] = {
    "vkoga": " (variance-based indices from given data, through a kernel surrogate)",
    "kucherenko": " (variance-based indices from its own conditional-copula design)",
    "optimal_transport": "",
    "borgonovo": "",
    "hdmr": (
        " (whose ANCOVA Sb term quantifies the correlation-induced contribution, "
        "and whose result supports shapley(include_correlative=True))"
    ),
}

# The one route the registry cannot express. ``jaxgsa.shapley`` declares
# correlation="refuses" because its default backend does refuse; the hdmr
# backend does not. A capability that depends on an argument has no place in a
# per-method record, so it is named here instead.
_EXTRA_CORRELATION_ROUTE = 'jaxgsa.shapley with backend="hdmr"'

# Same idea for categorical-tolerant routes: order and note in one dict.
_CATEGORICAL_ROUTES: dict[str, str] = {
    "optimal_transport": "",
    "borgonovo": "",
    "pawn": " (one conditioning class per level)",
    "sobol": " Saltelli pipeline",
}


def _tolerant_names(kind: str, order: tuple[str, ...]) -> list[tuple[str, bool]]:
    """Return the registered methods that tolerate ``kind``, in message order.

    Args:
        kind: ``"correlation"`` or ``"categorical"``.
        order: Namespace names to list first, in that order. Anything the
            registry holds beyond this list follows, alphabetically, so a new
            method still reaches the message without an edit here.

    Returns:
        A list of ``(name, is_design_based)`` pairs.
    """
    # Imported here, not at module level: the registry fills up as the method
    # packages import, and this module is imported before they do.
    from jaxgsa._core.registry import methods

    def rank(name: str) -> tuple[int, str]:
        return (order.index(name), "") if name in order else (len(order), name)

    accepting = sorted(
        (spec for spec in methods().values() if getattr(spec, kind) == "accepts"),
        key=lambda spec: rank(spec.name),
    )
    return [(spec.name, spec.is_design_based) for spec in accepting]


def _dependence_tolerant_methods() -> str:
    """Name every dependence-tolerant route, for a rejection message."""
    named = _tolerant_names("correlation", tuple(_CORRELATION_ROUTES))
    items = [f"jaxgsa.{n}{_CORRELATION_ROUTES.get(n, '')}" for n, _ in named]
    items.append(_EXTRA_CORRELATION_ROUTE)
    return f"{', '.join(items[:-1])}, or {items[-1]}"


def _categorical_tolerant_methods() -> str:
    """Name every categorical-tolerant route, for a rejection message."""
    named = _tolerant_names("categorical", tuple(_CATEGORICAL_ROUTES))
    given = [f"jaxgsa.{n}{_CATEGORICAL_ROUTES.get(n, '')}" for n, design in named if not design]
    design = [f"jaxgsa.{n}{_CATEGORICAL_ROUTES.get(n, '')}" for n, is_d in named if is_d]
    listed = f"{', '.join(given[:-1])}, and {given[-1]}" if len(given) > 1 else given[0]
    if not design:
        return listed
    return f"{listed}, or the design-based {', '.join(design)}"


def _categorical_param_names(problem: Problem) -> list[str]:
    """Return the names of the problem's categorical parameters."""
    # Imported lazily: this module is type-checking-only on Problem.
    from jaxgsa.problem import _categorical_dims

    return [problem.names[d] for d, _ in _categorical_dims(problem)]


def _raise_categorical_and_correlated(method: str, names: list[str], *, design: bool) -> None:
    """Reject a problem that is both categorical and correlated.

    This combination has no variance-based route. The categorical-tolerant
    variance-based method (``jaxgsa.sobol``) refuses a declared correlation.
    The dependence-tolerant variance-based methods (``jaxgsa.vkoga``,
    ``jaxgsa.kucherenko``) refuse a categorical parameter. Naming only one of
    the two faults would send the user to a method that then refuses the
    other. All four gates therefore route the combined case here: design and
    analysis, categorical and correlated.

    Both ends of the library reach the same dead end, so both recommend the
    same three methods: ``jaxgsa.optimal_transport``, ``jaxgsa.borgonovo`` and
    ``jaxgsa.pawn``. Those are the only ones that accept both faults. Only the
    opening clause and the call to action differ. A design caller has no
    samples yet and is told how to draw them, while an analysis caller already
    holds ``(X, Y)``.

    Args:
        method: Fully qualified sampler or analyzer name for the message.
        names: Names of the categorical parameters, for the message.
        design: Whether the refusing gate builds a design (``True``) or
            analyzes given data (``False``). Selects the wording only.

    Raises:
        ValueError: Always. Callers check the combined condition first.
    """
    lead = "cannot build a design for" if design else "cannot analyze"
    if design:
        action = (
            "Draw dependent samples with jaxgsa.sampling.monte_carlo and "
            "analyze them with jaxgsa.optimal_transport, jaxgsa.borgonovo or "
            "jaxgsa.pawn, which handle both."
        )
    else:
        action = (
            "Analyze the same (X, Y) data with jaxgsa.optimal_transport, "
            "jaxgsa.borgonovo or jaxgsa.pawn, which handle both."
        )
    raise ValueError(
        f"{method} {lead} this problem: parameters {names} "
        "are categorical and the problem declares dependent inputs "
        "(problem.correlation or problem.sampler). No variance-based method "
        "supports categorical plus dependent inputs yet. The "
        "categorical-tolerant methods refuse a dependence, and the "
        "dependence-tolerant ones refuse a categorical parameter, so naming "
        f"either route alone would send you in a circle. {action} To drop one "
        "of the two constraints, use problem.with_correlation(None) or "
        "problem.with_sampler(None), or declare the parameter continuous."
    )


def _drop_dependence_hint(problem: Problem) -> str:
    """Name the call that removes a problem's declared dependence.

    Args:
        problem: A problem that declares dependent inputs.

    Returns:
        ``"problem.with_sampler(None)"`` for a custom sampler, otherwise
        ``"problem.with_correlation(None)"``.
    """
    if problem.dependence == "custom":
        return "problem.with_sampler(None)"
    return "problem.with_correlation(None)"


def _unsupported_message(
    problem: Problem, method: str, kind: str, design: bool, names: list[str]
) -> str:
    """Build the single-cause rejection text for one gate.

    Args:
        problem: Problem being rejected.
        method: Fully qualified method name for the message.
        kind: ``"correlated"`` or ``"categorical"``.
        design: True for a design sampler, False for an analyzer.
        names: Names of the categorical parameters.

    Returns:
        The error message.
    """
    if kind == "correlated" and design:
        return (
            f"{method} builds a structured design whose sensitivity indices assume "
            "independent inputs. This problem declares dependent inputs "
            "(problem.correlation or problem.sampler). Draw dependent samples with "
            "jaxgsa.sampling.monte_carlo (it honors both) and analyze them with a "
            f"dependence-tolerant given-data method: {_dependence_tolerant_methods()}. "
            f"To analyze the independent problem instead, drop the dependence with "
            f"{_drop_dependence_hint(problem)}."
        )
    if kind == "correlated":
        return (
            f"{method} computes indices that assume independent inputs. They are "
            "invalid, not merely approximate, when the problem declares dependent "
            "inputs (problem.correlation or problem.sampler). Use a "
            f"dependence-tolerant given-data method instead: {_dependence_tolerant_methods()}. "
            f"To analyze the independent problem instead, drop the dependence with "
            f"{_drop_dependence_hint(problem)}."
        )
    if design:
        return (
            f"{method} requires continuous (orderable) inputs, but parameters "
            f"{names} are categorical. Use a categorical-aware method instead: "
            f"{_categorical_tolerant_methods()}. The Saltelli design comes from "
            "jaxgsa.sobol.sample and needs a problem with no declared correlation."
        )
    return (
        f"{method} treats every input as continuous, but parameters {names} "
        "are categorical (unordered level codes); its indices would depend on "
        "the arbitrary code order. Use a categorical-aware method instead: "
        f"{_categorical_tolerant_methods()}."
    )


def _raise_unsupported(problem: Problem, method: str, *, kind: str, design: bool) -> None:
    """Reject a problem whose dependence or categorical inputs a method cannot handle.

    A structured design places its points assuming independent marginals, and
    a correlation-naive analyzer computes indices that are invalid, not merely
    approximate, under a declared dependence. The Morris and eFAST designs walk
    or sweep a continuous space, so an unordered categorical axis has no
    meaningful step or frequency. The copula conditionals of
    ``jaxgsa.kucherenko.sample`` need a continuous marginal CDF on every
    coordinate. Each gate therefore refuses up front instead of returning
    something silently wrong.

    A problem that is both correlated and categorical gets the combined message
    from either gate. Either single-cause text would recommend methods that
    then refuse the other cause, so the result does not depend on the order in
    which the two gates run.

    Args:
        problem: Problem the design or analysis was requested for.
        method: Fully qualified sampler or analyzer name for the error message.
        kind: ``"correlated"`` to reject a declared dependence, or
            ``"categorical"`` to reject any categorical parameter.
        design: True when ``method`` is a design sampler, False for an analyzer.

    Raises:
        ValueError: If ``problem`` has the rejected property. The message names
            the combined dead end when it also has the other one.
    """
    names = _categorical_param_names(problem)
    correlated = problem.dependence != "independent"
    if not (correlated if kind == "correlated" else names):
        return
    if names and correlated:
        _raise_categorical_and_correlated(method, names, design=design)
    raise ValueError(_unsupported_message(problem, method, kind, design, names))


def _raise_correlated_design(problem: Problem, method: str) -> None:
    """Reject a correlated problem in a structured design sampler."""
    _raise_unsupported(problem, method, kind="correlated", design=True)


def _raise_correlated_analysis(problem: Problem, method: str) -> None:
    """Reject a correlated problem in a correlation-naive analyzer."""
    _raise_unsupported(problem, method, kind="correlated", design=False)


def _raise_categorical_design(problem: Problem, method: str) -> None:
    """Reject a categorical problem in an incompatible design sampler."""
    _raise_unsupported(problem, method, kind="categorical", design=True)


def _raise_categorical_analysis(problem: Problem, method: str) -> None:
    """Reject a categorical problem in a categorical-naive analyzer."""
    _raise_unsupported(problem, method, kind="categorical", design=False)


def _marginal_tolerant_methods(families: Sequence[str]) -> str:
    """Name every registered method that accepts all of ``families``.

    Given-data methods come first and the design-based ones follow, as in the
    categorical message. A method that registers later reaches the message
    with no edit here.

    Args:
        families: Family tags the problem uses and the refusing method refuses.

    Returns:
        A comma-separated list of ``jaxgsa.<name>`` routes.
    """
    from jaxgsa._core.registry import methods

    accepting = [
        spec
        for spec in methods().values()
        if not any(family in spec.refused_marginals for family in families)
    ]
    given = [f"jaxgsa.{spec.name}" for spec in accepting if not spec.is_design_based]
    design = [f"jaxgsa.{spec.name}" for spec in accepting if spec.is_design_based]
    listed = ", ".join(given)
    if design:
        listed = f"{listed}, or the design-based {', '.join(design)}"
    return listed


def refused_marginal_message(
    method: str,
    lead: str,
    hits: Mapping[str, Sequence[str]],
    refused: Mapping[str, str],
) -> str:
    """Build the refusal text for marginal families a method refuses.

    This is the one source of the message. :func:`_raise_refused_marginals`
    and the DGSM per-marginal helpers both call it, so the wording cannot
    drift between the problem-level and the marginal-level refusal.

    Args:
        method: Fully qualified sampler or analyzer name.
        lead: What the method cannot do, such as ``"cannot analyze this
            problem"``.
        hits: Each refused family tag the input uses, with the names of the
            parameters that use it. An empty name list leaves the names out,
            for a refusal of one bare marginal.
        refused: The method's ``MethodSpec.refused_marginals``: family tag to
            the reason for the refusal.

    Returns:
        The message. It names each refused family and its spec class, states
        each reason once, and lists the methods that accept every refused
        family the input uses.
    """
    from jaxgsa.problem import _FAMILY_BY_DIST

    def label(family: str) -> str:
        cls = _FAMILY_BY_DIST.get(family)
        return family if cls is None else cls.display_name

    def described(family: str, names: Sequence[str]) -> str:
        cls = _FAMILY_BY_DIST.get(family)
        what = f"{label(family)} ({family if cls is None else cls.__name__})"
        return f"parameters {list(names)} are {what}" if names else what

    found = "; ".join(described(family, names) for family, names in hits.items())
    # Two families can share one reason; state it once.
    reasons = " ".join(dict.fromkeys(refused[family] for family in hits))
    names_ = [label(f) for f in hits]
    labels = ", ".join(names_[:-1]) + " and " + names_[-1] if len(names_) > 1 else names_[0]
    return (
        f"{method} {lead}. It does not support these marginals: {found}. "
        f"{reasons} Use a method that accepts {labels} "
        f"inputs instead: {_marginal_tolerant_methods(tuple(hits))}."
    )


def _raise_refused_marginals(
    problem: Problem, method: str, refused: Mapping[str, str], *, design: bool
) -> None:
    """Reject a problem whose marginal families the method has declared it refuses.

    Args:
        problem: Problem the design or analysis was requested for.
        method: Fully qualified sampler or analyzer name for the message.
        refused: The method's ``MethodSpec.refused_marginals``: family tag to
            the reason for the refusal.
        design: True when ``method`` builds a design, False for an analyzer.
            Selects the wording only.

    Raises:
        ValueError: If any parameter uses a refused family. The message comes
            from :func:`refused_marginal_message`.
    """
    if not refused:
        return
    hits: dict[str, list[str]] = {}
    for name, spec in zip(problem.names, problem.input_specs, strict=True):
        if spec.dist in refused:
            hits.setdefault(spec.dist, []).append(name)
    if not hits:
        return
    lead = "cannot build a design for this problem" if design else "cannot analyze this problem"
    raise ValueError(refused_marginal_message(method, lead, hits, refused))


def _dims_and_coords(
    ndim: int,
    shape: tuple[int, ...],
    problem: Problem,
    time_coords: "np.ndarray | list | None" = None,
) -> tuple[tuple[str, ...], dict]:
    """Resolve xarray dimension names and coordinates for a result array.

    Shared by every result class's ``to_dataset`` so the ``param`` /
    ``output`` / ``time`` schema stays consistent across methods.

    Args:
        ndim: Number of dimensions of the index array (1, 2, or 3).
        shape: Shape of the index array; used to recover K (and T).
        problem: Problem definition supplying parameter and output names.
        time_coords: Optional coordinate values for the time dimension when
            ``ndim == 3``; defaults to integer indices.

    Returns:
        A tuple ``(dims, coords)`` suitable for constructing an
        ``xr.Dataset``.

    Raises:
        ValueError: If ``ndim`` is not 1, 2, or 3, or if ``time_coords`` does
            not have one value per time step.
    """
    param_names = list(problem.names)
    if ndim == 1:
        return ("param",), {"param": param_names}
    if ndim == 2:
        K = shape[0]
        onames = _default_output_names(K, problem)
        return ("output", "param"), {"output": onames, "param": param_names}
    if ndim == 3:
        T = shape[0]
        K = shape[1]
        onames = _default_output_names(K, problem)
        tcoords = list(time_coords) if time_coords is not None else list(range(T))
        if len(tcoords) != T:
            raise ValueError(
                f"time_coords has {len(tcoords)} values but the result has {T} time steps; "
                "pass one coordinate per time step"
            )
        return (
            ("time", "output", "param"),
            {"time": tcoords, "output": onames, "param": param_names},
        )
    raise ValueError(f"Unexpected index array ndim={ndim}")


def _layout_of(Y: AnyArray) -> YLayout:
    """Name the layout :func:`_prepare_Y` would record for ``Y``."""
    if Y.ndim == 1:
        return YLayout.SCALAR
    if Y.ndim == 2:
        return YLayout.MULTI_OUTPUT
    return YLayout.TIME_SERIES


def _reshape_without_copy(Y: Any, shape: tuple[int, ...]) -> Any:
    """Reshape a concrete CPU array into a new array that shares its buffer.

    An eager ``jnp.reshape`` (or ``Y[:, None, :]``) outside ``jit`` runs as
    its own XLA program, and that program writes a full copy of ``Y``. On a
    CPU backend the buffer can be shared instead: ``np.asarray`` exposes it
    as a read-only NumPy view, NumPy reshapes the view for free, and
    ``jax.device_put(..., may_alias=True)`` wraps it back into a JAX array
    without copying. JAX arrays are immutable and the view is read-only, so
    nothing can write through the shared buffer.

    Anything else takes the plain ``reshape``: a tracer (under ``jit`` the
    reshape is free anyway), a NumPy array (its reshape is already a view),
    an array on an accelerator (``np.asarray`` would copy it to the host), a
    sharded array, or a buffer NumPy could not view without a copy.

    Args:
        Y: The array to reshape.
        shape: Target shape, with the same number of elements as ``Y``.

    Returns:
        ``Y`` reshaped to ``shape``, with the same values and dtype.
    """
    if (
        isinstance(Y, Tracer)
        or not isinstance(Y, jax.Array)
        or not Y.is_fully_addressable
        or len(Y.sharding.device_set) != 1
        or next(iter(Y.sharding.device_set)).platform != "cpu"
    ):
        return Y.reshape(shape)
    view = np.asarray(Y)
    if view.size and view.__array_interface__["data"][0] != Y.unsafe_buffer_pointer():
        # NumPy copied the buffer, so aliasing it would not save anything.
        return Y.reshape(shape)
    # Keep the placement the caller had: a committed array stays committed to
    # its device, an uncommitted one stays free to move.
    sharding = Y.sharding if Y.committed else None
    out = jax.device_put(view.reshape(shape), sharding, may_alias=True)
    if isinstance(out, Tracer) or out.sharding.device_set != Y.sharding.device_set:
        # Under an outer trace (a concrete Y closed over by a jitted or
        # differentiated function) device_put is staged, not run; and an
        # uncommitted Y can sit off the current default device. Either way
        # the plain reshape keeps what the caller had.
        return Y.reshape(shape)
    return out


def _prepare_Y(Y: Array) -> tuple[Array, YLayout]:
    """Promote Y to the canonical 3-D shape ``(N, T, K)``.

    The promotion only inserts singleton axes, so on a CPU backend the result
    shares ``Y``'s buffer (see :func:`_reshape_without_copy`) rather than
    holding a second full copy of the outputs.

    Args:
        Y: Model output array with 1, 2, or 3 dimensions.

    Returns:
        A tuple ``(Y_3d, layout)``, where ``layout`` records the rank the
        caller passed so :meth:`YLayout.squeeze` can undo the promotion.
    """
    # Normalize to 3-D so downstream kernels always see (samples, T, K)
    # without shape-dependent branching.
    if Y.ndim == 1:  # scalar output per sample -- both T and K are singleton
        return _reshape_without_copy(Y, (Y.shape[0], 1, 1)), YLayout.SCALAR
    if Y.ndim == 2:  # multi-output but single timestep -- only T is singleton
        return _reshape_without_copy(Y, (Y.shape[0], 1, Y.shape[1])), YLayout.MULTI_OUTPUT
    return Y, YLayout.TIME_SERIES


# What a constant output slice does to the numbers, per method family. A
# variance-based method divides by that variance and reports NaN. A
# distribution-comparison method (Borgonovo, PAWN, optimal transport) finds
# every conditional distribution identical to the unconditional one and
# reports an exact 0, and Morris divides by the step size and reports 0 for
# all three of its measures. Those are three different things to tell a user,
# and the wording is the only part that differs, so it lives here rather than
# in three copies of the whole check.
_ZERO_VARIANCE_OUTCOMES: dict[str, tuple[str, str]] = {
    "nan": ("all indices will be NaN", "corresponding indices will be NaN"),
    "zero": ("all indices will be 0", "corresponding indices will be 0"),
    "morris": (
        "the screening measures (mu, mu_star, sigma) will be 0",
        "the corresponding screening measures (mu, mu_star, sigma) will be 0",
    ),
}


def _is_constant_slice(flat: Array) -> Array:
    """Report which columns of a flattened output are numerically constant.

    Every caller that has to know whether a ``Y`` slice is constant — because
    a constant slice turns its index into ``0 / 0`` — should call this
    instead of comparing its own sample variance to zero. A constant float32
    slice's sample variance is almost never bit-exact zero: the mean itself
    rounds, so ``var(full(N, 0.1))`` comes out around ``1e-16``, not ``0``,
    and a ``var == 0`` guard misses it silently. Testing the two extremes
    for exact equality has no such rounding gap, and traces cleanly under
    ``jit``.

    Args:
        flat: ``(N, S)`` array, one column per output slice.

    Returns:
        Boolean array of shape ``(S,)``, ``True`` where every sample in that
        column is the same value.
    """
    return jnp.max(flat, axis=0) == jnp.min(flat, axis=0)


@jax.jit
def _zero_variance_mask(flat: Array) -> Array:
    """Per-slice constant-or-zero-variance mask, computed in one device call.

    The three reductions behind the zero-variance warning (max, min, var)
    all walk the same array. Run in one executable they cost one dispatch
    and XLA can schedule the loads together, which matters when the warned
    array is the expanded design with millions of rows. The mask is
    bit-identical to running the three ops separately: same reductions, same
    comparisons, nothing reordered.

    Args:
        flat: ``(N, S)`` array, one column per output slice.

    Returns:
        Boolean array of shape ``(S,)``: True where the column is constant
        or its variance underflows to zero in the working dtype.
    """
    return _is_constant_slice(flat) | (jnp.var(flat, axis=0) == 0)


@jax.jit
def _zero_variance_stats(flat: Array) -> tuple[Array, Array]:
    """The zero-variance mask and how many slices it flags, in one program.

    Args:
        flat: ``(N, S)`` array, one column per output slice.

    Returns:
        The mask of :func:`_zero_variance_mask` and its sum.
    """
    mask = _zero_variance_mask(flat)
    return mask, jnp.sum(mask)


@jax.jit
def _zero_variance_stats_of(Y: Array) -> tuple[Array, Array]:
    """:func:`_zero_variance_stats` of ``Y`` at any rank, flattened inside ``jit``.

    Flattening the trailing axes eagerly would be its own XLA program and
    would write a full copy of ``Y``; inside the trace it is free.

    Args:
        Y: Model output with 1, 2 or 3 dimensions, samples first.

    Returns:
        The mask of :func:`_zero_variance_mask` over ``Y.reshape(N, -1)``,
        and its sum.
    """
    return _zero_variance_stats(Y.reshape(Y.shape[0], -1))


@jax.jit
def _centred_zero_variance_stats_of(Y: Array) -> tuple[Array, Array]:
    """:func:`_zero_variance_stats_of`, plus the slices whose two-pass variance is 0.

    For an estimator that divides by :func:`jaxgsa._core.moments.variance`.
    That variance does not carry the rounding error of the mean, so it can be
    exactly 0 where ``jnp.var`` is not: on a nearly constant slice whose true
    variance is below the smallest normal float (about 1e-38 in float32),
    which XLA on CPU flushes to 0. Such a slice gives a NaN index, so the
    warning has to name it too.

    Args:
        Y: Model output with 1, 2 or 3 dimensions, samples first.

    Returns:
        The mask over ``Y.reshape(N, -1)`` and its sum.
    """
    flat = Y.reshape(Y.shape[0], -1)
    mask = _zero_variance_mask(flat) | (moments.variance(flat, axis=0) == 0)
    return mask, jnp.sum(mask)


def _promote_with_zero_stats(Y: Array) -> tuple[Array | None, Array, Array]:
    """Promote ``Y`` to ``(N, T, K)`` and compute its zero-variance stats.

    The stats run as one compiled program over ``Y`` at its own rank. The
    promotion goes through :func:`_prepare_Y`, which shares ``Y``'s buffer on
    a CPU backend: returned from the compiled program instead, the promoted
    array would be a full copy of ``Y``. A rank-3 ``Y`` is not returned, so
    the caller keeps the array it has.

    Args:
        Y: Model output with 1, 2 or 3 dimensions.

    Returns:
        ``(Y3, mask, count)``. ``Y3`` is ``None`` when ``Y`` is already rank 3.
    """
    mask, count = _zero_variance_stats_of(Y)
    if Y.ndim == 3:
        return None, mask, count
    return _prepare_Y(Y)[0], mask, count


def _join_capped(labels: list[str], *, limit: int = 5) -> str:
    """Join warning labels, capping the list so a long warning stays readable.

    Args:
        labels: Labels to join, already formatted.
        limit: Maximum number of labels to show before summarizing the rest.

    Returns:
        A comma-joined string, with any labels past ``limit`` collapsed into
        an "... and N more" tail.
    """
    if len(labels) <= limit:
        return ", ".join(labels)
    shown = ", ".join(labels[:limit])
    return f"{shown}, ... and {len(labels) - limit} more"


def _slice_labels(
    flat: list[int], trailing: tuple[int, ...], output_names: tuple[str, ...] | None
) -> list[str]:
    """Name output slices by their flat index, for a warning.

    Args:
        flat: Flat slice indices, row-major over ``trailing``.
        trailing: The output axes of ``Y``: ``(K,)`` or ``(T, K)``.
        output_names: One name per output, or ``None``.

    Returns:
        One label per slice, such as ``k=1 ('mass')`` or ``(t=0, k=1)``.
    """
    K = trailing[-1]

    def name(k: int) -> str:
        return f"k={k}" if output_names is None else f"k={k} ('{output_names[k]}')"

    if len(trailing) == 1:
        return [name(i) for i in flat]
    return [f"(t={i // K}, {name(i % K)})" for i in flat]


def _warn_zero_variance_slices(
    Y: Array,
    output_names: tuple[str, ...] | None = None,
    var_per_slice: Array | None = None,
    *,
    outcome: str = "nan",
    stacklevel: int = 2,
    method: str = "jaxgsa",
    zero_stats: tuple[Any, Any] | None = None,
) -> None:
    """Check for zero-variance output slices before analysis and warn.

    A constant slice turns every index into ``0 / 0``, so the analysis still
    runs and reports NaN for that slice. The other slices are unaffected, so
    this warns rather than raising. A slice counts as constant when
    :func:`_is_constant_slice` says so, or when its sample variance underflows
    to zero in the working dtype. The first test alone misses a slice too
    small for its dtype; the second alone misses a constant float32 slice.

    Args:
        Y: Model output array with shape ``(n_expanded, ...)`` where
            trailing dims are ``()``, ``(K,)``, or ``(T, K)``.
        output_names: Optional names for the K output dimension.
        var_per_slice: Deprecated and ignored. This value alone cannot
            answer the question: a constant float32 slice rarely has a
            bit-exact zero variance (see :func:`_is_constant_slice`), so the
            check is made here instead. Kept only so callers that still pass
            their own precomputed variance keep working; stop passing it.
        outcome: Which consequence to report, ``"nan"`` or ``"zero"``. See
            :data:`_ZERO_VARIANCE_OUTCOMES`.
        stacklevel: Frames to skip so the warning points at the user's
            ``analyze()`` call rather than at this helper.
        method: Fully qualified analyzer name to prefix the warning with.
        zero_stats: The ``(mask, count)`` pair :func:`_zero_variance_stats`
            returns for ``Y``, when the caller already computed it inside a
            larger jitted program. ``None`` computes it here.
    """
    single_tail, plural_tail = _ZERO_VARIANCE_OUTCOMES[outcome]
    # Collapse trailing dims so variance is computed per (t, k) slice.
    n_outputs = int(np.prod(Y.shape[1:], dtype=np.int64))

    # Recover K from the original shape to map flat indices back to named outputs.
    trailing = Y.shape[1:]
    if len(trailing) == 0:
        K = 1
    elif len(trailing) == 1:
        K = trailing[0]
    else:
        K = trailing[1]

    if output_names is not None and len(output_names) != K:
        # Diagnostics should not mask the entrypoint's primary shape error.
        output_names = None

    # Two different slices turn every index into 0/0 = NaN, and both must be
    # caught. A slice that is exactly constant: tested with _is_constant_slice,
    # because a constant float32 slice rarely has a bit-exact zero variance.
    # A slice that does vary, but so little that its variance underflows to
    # zero in the working dtype: only the variance test sees that one.
    if zero_stats is None:
        # Flattened inside jit: an eager reshape would copy all of Y.
        zero_mask, n_zero_dev = _zero_variance_stats_of(Y)
    else:
        zero_mask, n_zero_dev = zero_stats
    n_zero = int(n_zero_dev)

    if n_zero == 0:
        return

    if n_outputs == 1:
        if output_names is not None and len(output_names) == 1:
            msg = f"{method}: output '{output_names[0]}' has zero variance — {single_tail}"
        else:
            msg = f"{method}: output has zero variance — {single_tail}"
        warnings.warn(msg, stacklevel=stacklevel, category=JaxgsaWarning)
        return

    # Materialize indices eagerly -- this is a rare warning path, not a hot loop.
    zero_indices = np.flatnonzero(np.asarray(zero_mask)).tolist()

    if len(trailing) == 1:  # single-timestep: flat index equals output index k
        labels = _slice_labels(zero_indices, trailing, output_names)
        warnings.warn(
            f"{method}: {n_zero}/{n_outputs} output(s) have zero variance "
            f"({_join_capped(labels)}) — {plural_tail}",
            stacklevel=stacklevel,
            category=JaxgsaWarning,
        )
    elif len(trailing) == 2:  # multi-timestep: flat index encodes (t, k) in row-major order
        affected = _slice_labels(zero_indices, trailing, output_names)
        warnings.warn(
            f"{method}: {n_zero}/{n_outputs} output slice(s) have zero variance "
            f"[{_join_capped(affected)}] — {plural_tail}",
            stacklevel=stacklevel,
            category=JaxgsaWarning,
        )


def _standardize_outputs(Y: Array) -> tuple[Array, Array, Array, Array]:
    """Standardize outputs over the sample axis.

    Args:
        Y: Output array with shape ``(N, ...)``. The first axis is treated as
            the sample axis, and all trailing axes are normalized
            independently.

    Returns:
        A tuple ``(Y_norm, y_mean, y_std, safe_scale)`` where:
            - ``Y_norm`` is the centered/scaled output array.
            - ``y_mean`` is the per-output-slice mean.
            - ``y_std`` is the per-output-slice original standard deviation.
            - ``safe_scale`` is the divisor actually used, with zeros replaced
              by ``1.0`` to avoid division by zero.
    """
    # Centering is what removes the mean-proportional bias of an uncentred
    # estimator (see jaxgsa.sobol._analyze._separate_output_values, which
    # applies this unconditionally). Scaling on top of it puts slices of
    # different magnitude on one numerical footing, and matches what SALib
    # does, so a comparison against SALib is exact rather than equivalent.
    # The square of a spread above about 1e19 (float32) or 1e154 (float64)
    # overflows, so such a slice is multiplied by a power of 2. That is exact
    # and cancels in ``Y_norm``. Small slices are not scaled up: one whose
    # variance underflows stays a zero-variance slice, as the warning says.
    # The mean is of the unscaled outputs, so XLA finds it in the same pass as
    # the extremes. A mean of scaled outputs costs one more pass (Sobol, 100
    # outputs, float64: 40 ms instead of 36 ms). The constant factor
    # ``small`` stops the sum of huge outputs from overflowing.
    shrink = jnp.minimum(moments.power_of_two_scale(Y, axis=0), 1)
    n = Y.shape[0]
    small = 0.5 ** n.bit_length()
    y_mean = jnp.sum(Y * small, axis=0) / (n * small)
    centred = Y * shrink - y_mean * shrink
    # This is ``jnp.std``, the square root of the variance. It is spelt out so
    # the square root never sees a zero: sqrt has an infinite derivative at 0,
    # and a constant slice would turn the ``jnp.where`` guard below into
    # ``0 * inf = NaN`` in a reverse-mode gradient. The inner ``where`` feeds
    # sqrt a safe 1.0 where the variance is exactly 0, and the outer one puts
    # the 0 back. A NaN variance is not 0, so it still flows through as NaN.
    var = jnp.mean(centred**2, axis=0)
    nonzero = var != 0
    y_std = jnp.where(nonzero, jnp.sqrt(jnp.where(nonzero, var, jnp.ones_like(var))), 0.0)
    # ``jnp.std`` can leave a tiny positive residue for an exactly constant
    # float64 slice (the mean reduction is not necessarily bit-identical to
    # each input element). Detect exact constancy on device, without the host
    # warning scan, so a constant output still reaches the estimators as a
    # zero-variance slice and their NaN contract remains intact under x64.
    flat = Y.reshape(Y.shape[0], -1)
    constant = _is_constant_slice(flat).reshape(Y.shape[1:])
    safe_scale = jnp.where(constant | (y_std == 0), jnp.ones_like(y_std), y_std)
    Y_norm = centred / safe_scale
    return Y_norm, y_mean, y_std / shrink, safe_scale / shrink


@overload
def as_key(key: None, method: str) -> None: ...


@overload
def as_key(key: Array | int, method: str) -> Array: ...


@overload
def as_key(key: object, method: str) -> Array | None: ...


def as_key(key: object, method: str) -> Array | None:
    """Coerce a user-supplied ``key`` to a JAX PRNG key.

    An ``int`` becomes ``jax.random.key(int)``. One typed key, or one raw
    ``uint32`` key as from ``jax.random.PRNGKey``, passes through unchanged. An array
    that holds several keys is refused. ``None`` stays ``None``, so the caller
    keeps deciding whether a key is required.

    Args:
        key: The value the user passed as ``key=``.
        method: Method name for the error message, such as ``"pawn"``.

    Returns:
        A JAX PRNG key, or ``None`` when ``key`` is ``None``.

    Raises:
        TypeError: If ``key`` is not ``None``, an ``int``, or one JAX key
            (a ``bool``, a float, a NumPy ``Generator``, an array of keys and
            similar).
    """
    if key is None:
        return None
    if isinstance(key, int | np.integer) and not isinstance(key, bool | np.bool_):
        return cpu.seed_key(int(key))
    dtype = getattr(key, "dtype", None)
    if isinstance(key, jax.Array | np.ndarray) and dtype is not None:
        if jnp.issubdtype(dtype, jax.dtypes.prng_key):
            if key.shape != ():
                raise TypeError(
                    f"jaxgsa.{method}: key must be one jax.random.key(...), "
                    f"got an array of shape {key.shape}"
                )
            return key if isinstance(key, jax.Array) else jnp.asarray(key)
        if dtype == np.uint32:
            # The number of words depends on the generator: 2 for threefry, 4 for rbg.
            if key.ndim != 1:
                raise TypeError(
                    f"jaxgsa.{method}: a legacy uint32 key must be one jax.random.PRNGKey(...), "
                    f"got an array of shape {key.shape}"
                )
            return key if isinstance(key, jax.Array) else jnp.asarray(key)
    raise TypeError(
        f"jaxgsa.{method}: key must be a jax.random.key(...) or an int, got {type(key).__name__}"
    )
