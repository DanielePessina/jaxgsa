"""Private shared base for deduplicated sample designs.

Some samplers follow a two-layer contract. They return only the unique rows a
user must evaluate, plus an index map back to the full expanded design. Those
samplers share their dedup bookkeeping, output re-expansion, NPZ persistence
skeleton, and prefix-slicing mechanics through :class:`UniqueDesignSamples`.

Nothing in this module is public API. Concrete sample classes
(``jaxgsa.sobol.SobolSamples``, ``jaxgsa.morris.MorrisSamples``) remain the
user-facing surface; this base may be promoted later if a public extension
point is warranted.
"""

from __future__ import annotations

import json
import math
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Mapping, Self

import jax.numpy as jnp
import numpy as np

from jaxgsa._core import cpu
from jaxgsa._core.validation import to_device
from jaxgsa.problem import (
    Problem,
    _canonical_correlation,
    _normalize_input_spec,
    _normalized_input_to_dict,
)

if TYPE_CHECKING:
    from jax import Array

# NPZ array names owned by the base skeleton; everything else in a saved file
# belongs to the concrete subclass (collected into the ``arrays`` payload).
_RESERVED_ARRAY_NAMES = frozenset({"samples", "expanded_to_unique", "metadata"})


def _npz_path(path: str | Path) -> Path:
    """Return a path with the canonical ``.npz`` suffix.

    A missing suffix is appended, never substituted, which matches NumPy's own
    ``savez`` convention: ``"run.A"`` becomes ``"run.A.npz"``, not
    ``"run.npz"``. Substituting via ``Path.with_suffix`` would make dotted
    stems like ``"run.A"`` and ``"run.B"`` silently collide on disk.

    Args:
        path: Destination or source path, with or without the suffix.

    Returns:
        The path ending in ``.npz``.
    """
    path = Path(path)
    return path if path.suffix == ".npz" else Path(str(path) + ".npz")


def _save_target(path: str | Path) -> Path:
    """Resolve a save destination and check its parent directory exists.

    ``np.savez_compressed`` on a path under a directory that is not there
    raises ``FileNotFoundError`` from inside NumPy, and the message names a
    NumPy temporary file rather than the directory the caller has to make.
    This check moves the failure to the front and names the real problem.

    The directory is not created here. A missing parent is a violated
    precondition, and making directories the caller never asked for is a side
    effect a save call should not have.

    Args:
        path: Destination path, with or without the ``.npz`` suffix.

    Returns:
        The destination path ending in ``.npz``.

    Raises:
        FileNotFoundError: If the parent directory does not exist.
    """
    target = _npz_path(path)
    parent = target.parent
    if not parent.is_dir():
        raise FileNotFoundError(
            f"cannot save to {target}: the directory {parent} does not exist. "
            "Make it first, for example with "
            f'Path("{parent}").mkdir(parents=True, exist_ok=True), '
            "or save to a directory that is already there."
        )
    return target


def _jaxgsa_version() -> str:
    """Return the installed jaxgsa version, or ``"unknown"`` outside a package."""
    try:
        return _pkg_version("jaxgsa")
    except PackageNotFoundError:
        return "unknown"


def _problem_to_meta(problem: Problem) -> dict[str, Any]:
    """Serialize a :class:`Problem` to a JSON-compatible metadata dict."""
    correlation = problem.correlation
    return {
        "names": list(problem.names),
        "input_specs": [_normalized_input_to_dict(spec) for spec in problem.input_specs],
        "output_names": list(problem.output_names) if problem.output_names is not None else None,
        "correlation": correlation.tolist() if correlation is not None else None,
        "sampler_dimension": problem.sampler_dimension,
    }


def _unsaved_sampler(
    uniform_points: np.ndarray,
    /,
    *,
    conditioning_rows: np.ndarray | None = None,
    fixed_indices: tuple[int, ...] = (),
) -> np.ndarray:
    """Stand in for a custom sampler that a saved file cannot store.

    A loaded problem keeps ``dependence == "custom"`` through this stand-in, so
    the independence checks still refuse it. Drawing new rows needs the real
    sampler.

    Raises:
        ValueError: Always.
    """
    del uniform_points, conditioning_rows, fixed_indices
    raise ValueError(
        "This problem was loaded from a file. The file does not store the "
        "custom sampler, so it cannot draw new rows. Attach it again with "
        "problem.with_sampler(f, sampler_dimension=k)."
    )


def _problem_from_meta(problem_meta: Mapping[str, Any]) -> Problem:
    """Reconstruct a :class:`Problem` from its metadata dict."""
    output_names = problem_meta["output_names"]
    names = tuple(problem_meta["names"])
    input_specs = tuple(_normalize_input_spec(spec) for spec in problem_meta["input_specs"])
    return Problem._from_normalized_inputs(
        names=names,
        input_specs=input_specs,
        output_names=tuple(output_names) if output_names is not None else None,
        # `.get`: files written before jaxgsa 0.6 carry no correlation key.
        # The stored matrix was already validated and repaired at construction,
        # so the repair is a no-op here. The lenient policy keeps a reload from
        # reporting, or refusing, what the user was already told about once.
        correlation=_canonical_correlation(
            problem_meta.get("correlation"), names, input_specs, policy="fitted"
        ),
        # `.get`: files written before the custom sampler carry no key.
        sampler=_unsaved_sampler if problem_meta.get("sampler_dimension") is not None else None,
        sampler_dimension=problem_meta.get("sampler_dimension"),
    )


# Most elements that expand_outputs gathers in NumPy. The compiled gather is a little
# faster, 0.16 ms against 0.21 ms at this size, and costs about 15 ms on a first call.
_NUMPY_GATHER = 2**19


def _design_header(cls: type, problem: Problem) -> dict[str, Any]:
    """Return the metadata entries that every saved design starts with."""
    return {
        "jaxgsa_version": _jaxgsa_version(),
        "samples_class": cls.__name__,
        "samples_class_path": ".".join([*cls.__module__.split(".")[:2], cls.__name__]),
        "problem": _problem_to_meta(problem),
    }


def _read_design_meta(data: Mapping[str, Any], cls: type) -> dict[str, Any]:
    """Read the metadata of a saved design and check that ``cls`` wrote it.

    Args:
        data: The open NPZ file.
        cls: The samples class that is loading the file.

    Returns:
        The metadata.

    Raises:
        ValueError: If the file holds another samples class. A file from an
            older version has no class name and passes.
    """
    meta = json.loads(data["metadata"].item())
    saved_class = meta.get("samples_class")
    if saved_class is not None and saved_class != cls.__name__:
        saved_path = meta.get("samples_class_path", saved_class)
        raise ValueError(
            f"this file holds a {saved_class}; load it with {saved_path}.load, "
            f"not {cls.__name__}.load"
        )
    return meta


class UniqueDesignSamples:
    """Shared machinery for unique-row sample designs (private base).

    Subclasses are frozen dataclasses that declare (at least) the attributes
    annotated below. The base contributes, once for all designs:

    - the two row counts (``n_runs`` unique rows to evaluate vs.
      ``n_expanded`` pre-dedup design rows) and the ``expanded_to_unique``
      index map connecting them;
    - :meth:`expand_outputs`, gathering unique-row model outputs back into
      the full expanded layout;
    - the NPZ :meth:`save`/:meth:`load` skeleton (one compressed file, JSON
      metadata blob, identity-mapping optimization);
    - :meth:`_prefix_slice`, the mechanics behind per-class ``downsample``.

    Persistence hooks (template method pattern): subclasses override
    :meth:`_extra_arrays` / :meth:`_extra_metadata` to declare their design
    specific payload, and :meth:`_from_payload` to rebuild an instance from
    the loaded common fields plus that payload.
    """

    # Attributes every concrete design dataclass must declare as fields.
    samples: np.ndarray
    n_expanded: int
    expanded_to_unique: np.ndarray
    problem: Problem

    @property
    def n_runs(self) -> int:
        """Number of unique rows in ``samples`` (model runs to evaluate)."""
        return self.samples.shape[0]

    # Set by __post_init__; declared here so the type checker sees it.
    # ClassVar (not a plain annotation) so a subclass's dataclass machinery
    # can never turn it into a field.
    _jax_expansion_map: ClassVar[Array]
    _expansion_is_identity: ClassVar[bool]

    # ------------------------------------------------------------------
    # Output re-expansion
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        """Warm the device copy of the expansion map at construction time.

        The map has one entry per expanded row, so at million-row scales it
        is an 8 MB array and a per-call ``jnp.asarray`` is a measurable
        fixed cost of every ``analyze`` (measured ~0.8 ms at base_n=16384,
        D=30, second order). Creating the device copy once, here, makes
        every later read a constant: :meth:`expand_outputs` is also called
        inside ``jit(indices(...))`` traces, where a cache *write* would
        leak a tracer (JAX forbids side effects under transformation), but
        a read of an already-existing array is harmless. Subclasses are
        frozen dataclasses, so the warmed cache is stored with
        ``object.__setattr__``, which the frozen contract does not block.
        """
        object.__setattr__(self, "_jax_expansion_map", to_device(self.expanded_to_unique))
        # A design with no repeated row maps every expanded row to itself.
        # Its expansion would be a gather that writes a full copy of Y and
        # changes nothing, so expand_outputs skips it. Read once here, for
        # the same reason as the map above: it is a constant under a trace.
        object.__setattr__(
            self,
            "_expansion_is_identity",
            self.n_runs == self.n_expanded
            and bool(np.array_equal(self.expanded_to_unique, np.arange(self.n_expanded))),
        )

    @property
    def _expanded_to_unique_jax(self) -> Array:
        """Return the device copy of ``expanded_to_unique``.

        Set once by :meth:`__post_init__`; the property is a plain read so
        it stays safe under JAX tracing (a cache *write* under a transform
        would leak a tracer, but nothing writes here).
        """
        return self._jax_expansion_map

    def expand_outputs(self, Y: Array) -> Array:
        """Rebuild expanded-layout outputs from unique user-evaluated outputs.

        The sampler deduplicates the design before returning samples to the
        user, so Y has only unique rows (shape ``(n_runs, ...)``). This
        method gathers them back into the full expanded layout the
        estimators expect, shape ``(n_expanded, ...)``.

        Args:
            Y: Model outputs aligned with ``samples``, shape ``(n_runs, ...)``.

        Returns:
            Outputs in the expanded design layout, shape ``(n_expanded, ...)``.
            When the design has no repeated row the expansion is the
            identity, and ``Y`` comes back as a JAX array without a copy.

        Raises:
            ValueError: If ``Y``'s first axis does not match ``n_runs``.
        """
        if Y.shape[0] != self.n_runs:
            raise ValueError(
                f"Y.shape[0] must match samples.n_runs ({self.n_runs}), got {Y.shape[0]}"
            )
        if self._expansion_is_identity:
            return jnp.asarray(Y)
        small = self.n_expanded * math.prod(Y.shape[1:]) <= _NUMPY_GATHER
        host = cpu.view(Y) if small else None
        if host is not None:
            return cpu.put(self._expand_on_host(host), like=Y)
        # expanded_to_unique[i] gives the unique-row index for expanded
        # position i. The map was warmed at construction (see
        # __post_init__), so this read is a constant even under a jit trace.
        return jnp.take(Y, self._expanded_to_unique_jax, axis=0)

    # ------------------------------------------------------------------
    # Downsample mechanics (semantics stay per-class)
    # ------------------------------------------------------------------

    def _expand_on_host(self, Y: np.ndarray) -> np.ndarray:
        """Do the work of :meth:`expand_outputs` on a NumPy array."""
        if self._expansion_is_identity:
            return Y
        # take copies whole rows faster, and indexing is faster for single values.
        rows = self.expanded_to_unique
        return Y[rows] if Y.ndim == 1 else np.take(Y, rows, axis=0)

    def _validate_downsample_Y(self, Y: np.ndarray | None) -> None:
        """Raise if optional co-sliced outputs are misaligned with ``samples``."""
        if Y is not None and Y.shape[0] != self.n_runs:
            raise ValueError(f"Y.shape[0]={Y.shape[0]} does not match n_runs={self.n_runs}")

    def _prefix_slice(
        self, new_expanded_n: int, Y: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None]:
        """Slice the design to its first ``new_expanded_n`` expanded rows.

        First-occurrence dedup order makes the unique index set of any
        expanded prefix itself a prefix, so ``max() + 1`` on the sliced index
        map recovers the new unique count.

        There is one exception. A design built from another method's design
        (see :meth:`jaxgsa.sobol.SobolSamples.to_morris`) references only a
        subset of the source's rows. Its index set is then not a prefix, and
        ``max() + 1`` is a conservative upper bound rather than the exact
        count, so a few rows the smaller design never gathers are carried
        along. Slicing stays correct because every retained index is still
        below the bound. Do not tighten this to an exact count without
        special-casing such derived designs.

        Args:
            new_expanded_n: Expanded row count of the smaller design.
            Y: Optional model outputs aligned with ``samples`` to co-slice.

        Returns:
            ``(samples_small, expanded_to_unique_small, n_unique_new,
            Y_small)`` where ``Y_small`` is ``None`` when ``Y`` is ``None``.
            All returned arrays are copies (no memory shared with ``self``).
        """
        new_exp2uniq = self.expanded_to_unique[:new_expanded_n].copy()
        n_unique_new = int(new_exp2uniq.max()) + 1
        samples_small = self.samples[:n_unique_new].copy()
        Y_small = Y[:n_unique_new].copy() if Y is not None else None
        return samples_small, new_exp2uniq, n_unique_new, Y_small

    # ------------------------------------------------------------------
    # Persistence hooks
    # ------------------------------------------------------------------

    def _extra_arrays(self) -> dict[str, np.ndarray]:
        """Return the design-specific arrays to persist in the NPZ file.

        Subclass hook. Keys must not collide with the base-owned array names
        ``samples``, ``expanded_to_unique``, or ``metadata``.

        Returns:
            Array name to array. Empty for a design with no extra payload.
        """
        return {}

    def _extra_metadata(self) -> dict[str, Any]:
        """Return the design-specific metadata entries to persist.

        Subclass hook. The entries must be JSON-serializable. They are merged
        into the top level of the metadata blob, next to the common keys
        ``jaxgsa_version``, ``problem``, ``n_expanded``, and
        ``identity_mapping``.

        Returns:
            Metadata key to value. Empty for a design with no extra payload.
        """
        return {}

    @classmethod
    def _from_payload(
        cls,
        *,
        samples: np.ndarray,
        n_expanded: int,
        expanded_to_unique: np.ndarray,
        problem: Problem,
        arrays: Mapping[str, np.ndarray],
        meta: Mapping[str, Any],
    ) -> Self:
        """Rebuild an instance from a loaded NPZ payload.

        Subclass hook, called by :meth:`load` once the common fields are read
        back.

        Args:
            samples: Unique sample matrix, shape ``(n_runs, D)``.
            n_expanded: Pre-dedup expanded design size.
            expanded_to_unique: Index map, identity-rebuilt when it was
                omitted from the file.
            problem: Reconstructed problem definition.
            arrays: All non-base arrays stored in the file (the subclass's
                :meth:`_extra_arrays` payload).
            meta: Full metadata dict (common keys plus the subclass's
                :meth:`_extra_metadata` payload).

        Returns:
            The reconstructed design instance.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Persistence skeleton
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Save the full design to one compressed NPZ file.

        The file contains the unique sample matrix, any design-specific
        arrays, the expansion map (omitted when it is a trivial identity
        mapping, i.e. the design has no duplicate rows), and a JSON metadata
        blob describing the problem definition, the design parameters, and
        the jaxgsa version that wrote the file.

        Args:
            path: Destination file path. If it does not already end in
                ``.npz``, the suffix is appended, matching NumPy's ``savez``
                convention. The file written to disk may therefore differ
                from the exact string passed: ``"run.A"`` is saved as
                ``"run.A.npz"``.

        Raises:
            FileNotFoundError: If the parent directory of ``path`` does not
                exist. The directory is never created for you.
        """
        # Identity-mapping optimization: when no duplicate rows were removed,
        # expanded_to_unique is exactly arange(n_expanded) (the common
        # case in higher dimensions). Record a boolean flag instead of storing
        # the full index array; load() reconstructs it with np.arange.
        identity_mapping = bool(
            np.array_equal(
                self.expanded_to_unique,
                np.arange(self.n_expanded, dtype=self.expanded_to_unique.dtype),
            )
        )
        meta = {
            **_design_header(type(self), self.problem),
            "n_expanded": self.n_expanded,
            "identity_mapping": identity_mapping,
            **self._extra_metadata(),
        }
        arrays: dict[str, np.ndarray] = {"samples": self.samples, **self._extra_arrays()}
        overlap = _RESERVED_ARRAY_NAMES.intersection(arrays) - {"samples"}
        if overlap:
            raise ValueError(f"_extra_arrays() may not use reserved names: {sorted(overlap)}")
        if not identity_mapping:
            arrays["expanded_to_unique"] = self.expanded_to_unique
        arrays["metadata"] = np.asarray(json.dumps(meta))
        np.savez_compressed(_save_target(path), allow_pickle=False, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load a design saved by :meth:`save`.

        Args:
            path: Path to the saved design. If it does not already end in
                ``.npz``, the suffix is appended before opening, mirroring
                the convention used by :meth:`save`. The file actually read
                may therefore differ from the exact string passed.

        Returns:
            The reconstructed design, equal to the instance that was saved.

        Raises:
            FileNotFoundError: If no file exists at the resolved path.
            ValueError: If the file holds a different samples class, for
                example a ``SobolSamples`` file loaded with
                ``MorrisSamples.load``. Files saved by older versions carry
                no class name and skip this check.
            KeyError: If the file is missing required arrays or metadata
                entries (i.e. it was not written by :meth:`save`).
        """
        with np.load(_npz_path(path), allow_pickle=False) as data:
            meta = _read_design_meta(data, cls)
            problem = _problem_from_meta(meta["problem"])
            n_expanded = int(meta["n_expanded"])
            if meta["identity_mapping"]:
                expanded_to_unique = np.arange(n_expanded, dtype=np.int64)
            else:
                expanded_to_unique = data["expanded_to_unique"]
            arrays = {name: data[name] for name in data.files if name not in _RESERVED_ARRAY_NAMES}
            return cls._from_payload(
                samples=data["samples"],
                n_expanded=n_expanded,
                expanded_to_unique=expanded_to_unique,
                problem=problem,
                arrays=arrays,
                meta=meta,
            )
