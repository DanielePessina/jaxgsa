"""Tests for the method registry in ``jaxgsa._core.registry``.

Two jobs, and the second is the one that matters.

**Completeness.** Every method package on disk must be registered. This is a
filesystem walk, not a list, so a fourteenth method cannot be quietly left
out. The pattern comes from ``tests/test_warning_category.py``, the one
cross-cutting test in this suite that could not drift. Before the registry,
``tests/test_imports.py`` enumerated eleven of the thirteen methods by hand,
having silently missed ``kucherenko`` and ``vkoga``.

**Truthfulness.** Every capability a spec claims is checked against what the
method actually does. A registry that merely restates a hand-written table is
a second copy of that table, and it would drift the same way. These tests make
the declaration answerable to the code.

Tier T4 (behavioural contract). No external oracle: these pin the registry
against the library's own behaviour, not against any numerical result.
"""

from __future__ import annotations

import pathlib
import warnings
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa._core.registry import MethodSpec, methods

SRC_ROOT = pathlib.Path(jaxgsa.__file__).parent
NOT_A_METHOD = {"_core", "_engines", "benchmarks", "__pycache__"}

D = 3
PLAIN = jaxgsa.Problem(("a", "b", "c"), ((0.0, 1.0),) * D)
_R = np.eye(D)
_R[0, 1] = _R[1, 0] = 0.5
CORRELATED = PLAIN.with_correlation(_R)
CATEGORICAL = jaxgsa.Problem.from_dict(
    {
        "a": jaxgsa.CategoricalInputSpec(dist="categorical", probs=[0.5, 0.5]),
        "b": jaxgsa.UniformInputSpec(dist="uniform", low=0.0, high=1.0),
        "c": jaxgsa.UniformInputSpec(dist="uniform", low=0.0, high=1.0),
    }
)

# One problem per continuous family added in 1.3: the family under test in
# the first column, uniforms elsewhere.
NEW_FAMILY_SPECS = {
    "lognormal": jaxgsa.LognormalSpec(0.0, 0.5),
    "weibull": jaxgsa.WeibullSpec(2.0, 1.0),
    "triangular": jaxgsa.TriangularSpec(0.0, 0.3, 1.0),
    "beta": jaxgsa.BetaSpec(2.0, 3.0),
}
FAMILY_PROBLEMS = {
    family: jaxgsa.Problem.from_dict({"a": spec, "b": (0.0, 1.0), "c": (0.0, 1.0)})
    for family, spec in NEW_FAMILY_SPECS.items()
}
FAMILIES = list(NEW_FAMILY_SPECS)

# Enough rows for each design-based sampler to get past its own size checks,
# so a refusal we observe is the capability gate and not a size complaint.
# eFAST needs 4 * M**2 * (D - 1) + 1 rows per curve.
DESIGN_SIZE = {"sobol": 64, "morris": 8, "efast": 400, "kucherenko": 64}

# The same idea for the given-data methods: enough rows that a refusal is the
# capability gate and not a size complaint. 64 rows are enough for all but
# hdmr, whose regression needs 300.
GIVEN_DATA_SIZE = {"hdmr": 320}
NEEDS_A_KEY = ("hsic", "vkoga")
"""Methods whose randomness is not optional, so ``key`` has no default.

The gate has to be reached, and a missing required keyword would refuse the
call before it ever got there.
"""
DEFAULT_GIVEN_DATA_SIZE = 64

CHEAP_KW: dict[str, dict] = {
    "vkoga": {"max_centers": 4, "n_folds": 2, "n_outer": 4, "n_inner": 4, "n_variance": 16},
    "hdmr": {"order": 1, "max_iter": 3},
    "hsic": {"n_perms": 3},
    "optimal_transport": {"max_iter": 50},
    "borgonovo": {"grid_size": 24},
    "pawn": {"n_classes": 3},
    "pce": {"order": 2},
}
"""Tiny settings for the given-data methods.

Each call here only has to get past the capability gate or run to the end, so
the numerical settings are the smallest the method accepts. The gate does not
read them.
"""

MIN_METHODS = 13
"""The count at the time this test was written. Methods are only ever added."""


def _discover_method_packages() -> set[str]:
    """Find every method package by walking the source tree.

    A method package is any subpackage of ``jaxgsa`` that is not on the
    not-a-method list. The walk used to look for a file named ``_analyze.py``,
    which made the completeness assertion pass for free for any package that
    named its analysis module something else. Nothing but the directory name
    is read now.

    Returns:
        The package names found on disk.
    """
    return {
        p.name
        for p in SRC_ROOT.iterdir()
        if p.is_dir() and p.name not in NOT_A_METHOD and (p / "__init__.py").exists()
    }


def _point_model(x):
    """One sample in, one scalar out. The dgsm calling convention."""
    return jnp.sin(x[0]) + x[1] ** 2 + 0.1 * x[2]


def _batch_model(X):
    """A whole design in, one output per row. Every other method."""
    return jnp.sin(X[:, 0]) + X[:, 1] ** 2 + 0.1 * X[:, 2]


def _invoke(spec: MethodSpec, problem: jaxgsa.Problem) -> Callable[[], object]:
    """Return a callable that puts ``problem`` through ``spec``'s gate.

    Three calling conventions exist and the registry does not model them, so
    they are spelled out here. That divergence is itself the subject of a
    later change; this test only has to reach the gate.
    """
    sampler = spec.sample
    if sampler is not None:
        n = DESIGN_SIZE[spec.name]
        # efast.sample and kucherenko.sample take no `verbose`.
        kw = {} if spec.name in ("efast", "kucherenko") else {"verbose": False}
        return lambda: sampler(problem, n, **kw)

    n = GIVEN_DATA_SIZE.get(spec.name, DEFAULT_GIVEN_DATA_SIZE)
    X = jnp.asarray(jaxgsa.sampling.monte_carlo(problem, n, seed=0))
    if spec.name == "dgsm":
        return lambda: spec.analyze(problem, X, fn=_point_model)
    extra = {"key": jax.random.key(0)} if spec.name in NEEDS_A_KEY else {}
    extra |= CHEAP_KW.get(spec.name, {})
    return lambda: spec.analyze(problem, X, _batch_model(X), **extra)


def _invoke_core(spec: MethodSpec, problem: jaxgsa.Problem) -> Callable[[], object]:
    """Return a callable that puts ``problem`` through ``spec``'s pure core.

    The pure ``indices()`` cores skip the diagnostics of ``analyze`` but must
    not skip its capability gates: an ungated core silently returns wrong
    numbers on a problem the method refuses. Only the given-data cores are
    invocable here — a design-based core takes a ``SamplingResult`` that
    ``sample()`` already refused to build for such a problem, so its gate is
    proven by the sampler half of ``_invoke``.
    """
    import importlib

    core = importlib.import_module(f"jaxgsa.{spec.name}").indices
    n = GIVEN_DATA_SIZE.get(spec.name, DEFAULT_GIVEN_DATA_SIZE)
    X = jnp.asarray(jaxgsa.sampling.monte_carlo(problem, n, seed=0))
    if spec.name == "dgsm":
        return lambda: core(problem, X, fn=_point_model)
    extra = {"key": jax.random.key(0)} if spec.name in NEEDS_A_KEY else {}
    extra |= CHEAP_KW.get(spec.name, {})
    return lambda: core(problem, X, _batch_model(X), **extra)


_UPDATE_INVOKE = (
    "Update _invoke (and DESIGN_SIZE / GIVEN_DATA_SIZE) in tests/test_registry.py "
    "so the call reaches this method's capability gate."
)


def _gate_fires(spec: MethodSpec, call: Callable[[], object], topic: str) -> bool:
    """Whether the capability gate for ``topic`` refused this problem.

    A call that completes proves an ``"accepts"`` claim. A ``ValueError``
    naming the topic proves a ``"refuses"`` claim. Nothing else is an answer,
    so nothing else is tolerated.

    The earlier version read every other exception as "the gate passed". A
    method with one extra required keyword raised ``TypeError`` before it
    reached any gate, and both truthfulness tests then passed while
    exercising nothing. Only a ``"refuses"`` claim could ever fail.

    Args:
        spec: The method under test, named in the failure message.
        call: A zero-argument callable that runs the method.
        topic: The lowercase substring a refusal must name.

    Returns:
        True if the gate refused, False if the call ran to completion.

    Raises:
        AssertionError: If the call fails for any other reason. The call has
            then proved nothing, so the test must not read it as a verdict.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            call()
        except ValueError as e:
            if topic in str(e).lower():
                return True
            raise AssertionError(
                f"{spec.name}: the call reached no verdict on {topic!r}. It raised "
                f"ValueError({e}), which names no capability. {_UPDATE_INVOKE}"
            ) from e
        except Exception as e:
            raise AssertionError(
                f"{spec.name}: the call reached no verdict on {topic!r}. It raised "
                f"{type(e).__name__}({e}) before any capability gate ran, so an "
                f"'accepts' claim is unproven. {_UPDATE_INVOKE}"
            ) from e
    return False


ALL_SPECS = sorted(methods().values(), key=lambda s: s.name)
SPEC_IDS = [s.name for s in ALL_SPECS]

CORE_SPECS = [s for s in ALL_SPECS if s.pure_core and not s.is_design_based]
"""The given-data pure cores, the ones ``_invoke_core`` can reach directly.

The design-based cores (sobol, morris, efast) are gated by construction:
``indices()`` takes a ``SamplingResult``, and ``sample()`` refuses to build
one for a problem the method cannot handle — which the sampler half of
``TestTheSpecsAreTrue`` proves behaviorally.
"""
CORE_IDS = [s.name for s in CORE_SPECS]


class TestCompleteness:
    """A fourteenth method cannot be left out of the registry."""

    def test_every_method_package_on_disk_is_registered(self):
        discovered = _discover_method_packages()
        registered = set(methods())
        assert len(discovered) >= MIN_METHODS, (
            f"the walk found only {len(discovered)} method packages under {SRC_ROOT}; "
            "an empty or near-empty walk makes this assertion pass for free"
        )
        assert discovered == registered, (
            f"not registered: {sorted(discovered - registered)}; "
            f"registered but no package: {sorted(registered - discovered)}"
        )

    def test_every_registered_method_is_exported_by_name(self):
        """``MethodSpec.name`` promises the entry in ``jaxgsa.__all__``.

        Only a docs job enforced this before. A method that registers under
        one name and exports under another breaks every message that points a
        caller at ``jaxgsa.<name>``.
        """
        exported = set(jaxgsa.__all__)
        missing = sorted(set(methods()) - exported)
        assert not missing, (
            f"registered but not in jaxgsa.__all__: {missing}. Import the package in "
            "src/jaxgsa/__init__.py and add its name to __all__."
        )
        for name in methods():
            assert getattr(jaxgsa, name, None) is not None, (
                f"jaxgsa.__all__ names {name!r} but jaxgsa has no such attribute"
            )


class TestTheSpecsAreTrue:
    """Every claim is answerable to the code."""

    @pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
    def test_the_correlation_claim_matches_behaviour(self, spec):
        fired = _gate_fires(spec, _invoke(spec, CORRELATED), "correlat")
        assert fired == (spec.correlation == "refuses"), (
            f"{spec.name} declares correlation={spec.correlation!r} but the gate "
            f"{'fired' if fired else 'did not fire'}"
        )

    @pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
    def test_the_categorical_claim_matches_behaviour(self, spec):
        fired = _gate_fires(spec, _invoke(spec, CATEGORICAL), "categorical")
        assert fired == (spec.categorical == "refuses"), (
            f"{spec.name} declares categorical={spec.categorical!r} but the gate "
            f"{'fired' if fired else 'did not fire'}"
        )

    @pytest.mark.parametrize("family", FAMILIES)
    @pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
    def test_the_marginal_claim_matches_behaviour(self, spec, family):
        fired = _gate_fires(spec, _invoke(spec, FAMILY_PROBLEMS[family]), "marginals")
        assert fired == (family in spec.refused_marginals), (
            f"{spec.name} declares refused_marginals={sorted(spec.refused_marginals)} "
            f"but the gate {'fired' if fired else 'did not fire'} on a {family} input"
        )

    def test_the_marginal_refusals_are_the_decided_ones(self):
        """The refusal list is closed: a new entry is a decision, not drift.

        dgsm has no Poincare constant for any of the four families in 1.3.
        eFAST and HDMR read S1 biased low on the heavy-tailed lognormal and
        Weibull.
        """
        declared = {s.name: set(s.refused_marginals) for s in ALL_SPECS if s.refused_marginals}
        assert declared == {
            "dgsm": {"lognormal", "weibull", "triangular", "beta"},
            "efast": {"lognormal", "weibull"},
            "hdmr": {"lognormal", "weibull"},
        }
        for spec in ALL_SPECS:
            for family, reason in spec.refused_marginals.items():
                assert family in FAMILIES, (spec.name, family)
                assert reason.strip(), (spec.name, family)

    @pytest.mark.parametrize("spec", ALL_SPECS, ids=SPEC_IDS)
    def test_every_spec_is_hashable(self, spec):
        """A frozen spec must hash, so it can key a dict or sit in a set."""
        assert hash(spec) == hash(spec)
        assert {spec: spec.name}[spec] == spec.name

    def test_the_bootstrap_claim_matches_the_signature(self):
        """A method claims a bootstrap exactly when it offers the full interval controls.

        Only one spelling is legal, so the check is for that one. A set of two
        would keep passing for a method that regressed to a retired name.
        """
        import inspect

        for spec in ALL_SPECS:
            params = inspect.signature(spec.analyze, eval_str=True).parameters
            if spec.bootstrap is None:
                assert "n_bootstrap" not in params, (
                    f"{spec.name} declares no bootstrap but its signature offers one"
                )
                continue
            assert spec.bootstrap == "n_bootstrap", (
                f"{spec.name} declares bootstrap={spec.bootstrap!r}; the only "
                "legal spelling is 'n_bootstrap'"
            )
            for required in ("n_bootstrap", "conf_level", "ci_method", "key", "keep_replicates"):
                assert required in params, (spec.name, required)
            assert params["n_bootstrap"].default == 0, spec.name


class TestPureCoresShareTheGates:
    """The pure ``indices()`` cores enforce the same capability claims.

    ``analyze`` gates through the shared preamble, but the cores skip the
    preamble, so each one carries the gate itself. A core that skipped it
    would silently return wrong numbers on a problem its ``analyze`` refuses
    — which is exactly what dgsm, pce and shapley did before these tests.
    The gates read only static host-side problem metadata, so they run at
    trace time and cost the cores none of their transformability.
    """

    @pytest.mark.parametrize("spec", CORE_SPECS, ids=CORE_IDS)
    def test_the_correlation_claim_matches_core_behaviour(self, spec):
        fired = _gate_fires(spec, _invoke_core(spec, CORRELATED), "correlat")
        assert fired == (spec.correlation == "refuses"), (
            f"{spec.name}.indices: the spec declares correlation="
            f"{spec.correlation!r} but the gate {'fired' if fired else 'did not fire'}"
        )

    # Cores allowed to refuse a categorical problem their analyze accepts.
    # borgonovo.indices and optimal_transport.indices read the class count and
    # padded class width off the sample on the host, so a categorical layout
    # cannot be built from a tracer; each core refuses with a message that
    # points at its analyze. The list is closed on purpose: a new entry is a
    # design decision, not drift.
    CORE_CATEGORICAL_OVER_REFUSERS = frozenset({"borgonovo", "optimal_transport"})

    @pytest.mark.parametrize("spec", CORE_SPECS, ids=CORE_IDS)
    def test_the_categorical_claim_matches_core_behaviour(self, spec):
        fired = _gate_fires(spec, _invoke_core(spec, CATEGORICAL), "categorical")
        if spec.name in self.CORE_CATEGORICAL_OVER_REFUSERS:
            assert fired, (
                f"{spec.name}.indices no longer refuses a categorical problem; "
                "remove it from CORE_CATEGORICAL_OVER_REFUSERS"
            )
            return
        assert fired == (spec.categorical == "refuses"), (
            f"{spec.name}.indices: the spec declares categorical="
            f"{spec.categorical!r} but the gate {'fired' if fired else 'did not fire'}"
        )

    @pytest.mark.parametrize("family", FAMILIES)
    @pytest.mark.parametrize("spec", CORE_SPECS, ids=CORE_IDS)
    def test_the_marginal_claim_matches_core_behaviour(self, spec, family):
        fired = _gate_fires(spec, _invoke_core(spec, FAMILY_PROBLEMS[family]), "marginals")
        assert fired == (family in spec.refused_marginals), (
            f"{spec.name}.indices: the spec declares refused_marginals="
            f"{sorted(spec.refused_marginals)} but the gate "
            f"{'fired' if fired else 'did not fire'} on a {family} input"
        )

    @pytest.mark.parametrize("spec", CORE_SPECS, ids=CORE_IDS)
    def test_an_identity_correlation_passes_every_core(self, spec):
        """``with_correlation(I)`` declares independence, so no gate may fire.

        ``problem.dependence`` is ``"independent"`` for an identity matrix, and the gates
        must preserve that: an explicit identity matrix is the independent
        problem, spelled out.
        """
        identity = PLAIN.with_correlation(np.eye(D))
        fired = _gate_fires(spec, _invoke_core(spec, identity), "correlat")
        assert not fired, (
            f"{spec.name}.indices refused an identity correlation matrix, "
            "which declares independence"
        )


class TestTheRegistryIsProtected:
    def test_a_duplicate_name_is_refused(self):
        """Two declarations for one name would depend on import order."""
        from jaxgsa._core.registry import register

        existing = methods()["sobol"]
        clash = MethodSpec(
            name="sobol",
            analyze=existing.analyze,
            sample=None,
            result=existing.result,
            correlation="accepts",
            categorical="accepts",
            bootstrap=None,
            invalid_unit=None,
        )
        with pytest.raises(ValueError, match="already registered"):
            register(clash)

    def test_registering_the_same_spec_again_is_harmless(self):
        """Re-importing a module must not explode."""
        from jaxgsa._core.registry import register

        assert register(methods()["sobol"]) is methods()["sobol"]


class TestPureCoreDeclaration:
    """``pure_core`` is checked against the package, not merely recorded.

    Every method is expected to have a pure ``indices()`` that survives
    ``jit``, ``vmap`` and ``jacrev``. kucherenko and vkoga are host
    host numerical routines end to end and are exempt, and they declare the exemption in
    the registry rather than leaving it as an absence. A declaration nobody
    checks is the same as an absence, so these assert both directions.
    """

    def test_a_declared_core_exists_and_is_exported(self):
        """``pure_core=True`` means the package really exports ``indices``."""
        import importlib

        for spec in ALL_SPECS:
            module = importlib.import_module(f"jaxgsa.{spec.name}")
            has_indices = hasattr(module, "indices")
            if spec.pure_core:
                assert has_indices, (
                    f"{spec.name} declares pure_core=True but exports no indices(). "
                    "Either build the core or declare the exemption."
                )
                assert "indices" in module.__all__, (
                    f"{spec.name}.indices exists but is missing from __all__"
                )
            else:
                assert not has_indices, (
                    f"{spec.name} declares pure_core=False but exports indices(). "
                    "Flip the declaration."
                )

    def test_exactly_the_two_documented_methods_are_exempt(self):
        """The exemption list is closed.

        A third method quietly opting out would pass the test above. Only
        kucherenko and vkoga are exempt, and adding a third is a decision that
        should require editing this line.
        """
        exempt = {s.name for s in ALL_SPECS if not s.pure_core}
        assert exempt == {"kucherenko", "vkoga"}, (
            f"exempt from the pure-core rule: {sorted(exempt)}. Only kucherenko "
            "and vkoga are exempt, each for a measured reason. A new method "
            "must not join them without one."
        )
