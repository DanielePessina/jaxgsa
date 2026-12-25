"""Run the exact Lean oracle on Saltelli design outputs.

The oracle is a Lean 4 program in a separate repository
(``JaxgsaLean/Oracle/Main.lean``). It reads the expanded outputs and inputs of
a Saltelli design as exact rationals, checks the Saltelli row pattern of the
inputs, and evaluates the Lean definition of jaxgsa's Sobol pipeline
(``JaxgsaLean/Estimators/Pipeline.lean``) in exact rational arithmetic. Lean
theorems (``JaxgsaLean/Oracle/Spec.lean``) state that its numbers are jaxgsa's
pipeline in exact real arithmetic on the same outputs: the values themselves
for five estimators, and intervals of width ``2^-200`` around them for
Martinez, whose correlation needs a square root.

The oracle is only as good as its proofs. Before the first run in a session,
the harness builds the oracle modules, scans their sources for ``sorry``,
``implemented_by`` and similar escapes, and runs the library's axiom audit
(``scripts/AuditCommand.lean``) on every ``JaxgsaLean`` constant the oracle
imports. Any constant that depends on ``sorryAx`` or on an axiom other than
``propext``, ``Classical.choice`` and ``Quot.sound`` fails the test.

The oracle repository is found at ``$JAXGSA_LEAN_DIR``, or in its default folder
next to this repository (see :func:`lean_dir`). If it or the ``lake`` tool is missing, the test is
skipped, unless ``JAXGSA_REQUIRE_LEAN_ORACLE=1`` is set, in which case it fails.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_TIMEOUT_SECONDS = 1200
_MAIN_MODULE = "JaxgsaLean.Oracle.Main"
_MAIN = Path("JaxgsaLean") / "Oracle" / "Main.lean"
_AUDIT_COMMAND = Path("scripts") / "AuditCommand.lean"
_FORBIDDEN = re.compile(
    r"\b(sorry|admit|native_decide|implemented_by|extern|unsafe)\b|^\s*axiom\s",
    re.M,
)
_audited: set[Path] = set()


def lean_dir() -> Path:
    """Return the checkout of the oracle repository that this test uses.

    Returns:
        ``$JAXGSA_LEAN_DIR`` when set, else the default directory next to this
        repository.
    """
    env = os.environ.get("JAXGSA_LEAN_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "jaxgsa_lean"


def exact(value: float) -> str:
    """Write a float as the exact rational it stores.

    Args:
        value: A finite float (any NumPy float dtype converts exactly).

    Returns:
        The rational as ``"num/den"``.
    """
    fr = Fraction(float(value))
    return f"{fr.numerator}/{fr.denominator}"


def _from_json(value: Any) -> Any:
    """Turn the oracle's ``"num/den"`` strings into Fractions, recursively.

    ``null`` stays ``None``; lists, dicts and booleans keep their shape.
    """
    if isinstance(value, str):
        num, _, den = value.partition("/")
        return Fraction(int(num), int(den) if den else 1)
    if isinstance(value, list):
        return [_from_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _from_json(v) for k, v in value.items()}
    return value


def _lake(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run ``lake`` in the oracle repository and return the finished process."""
    return subprocess.run(
        ["lake", *args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_SECONDS,
        check=False,
    )


def _strip_comments(text: str) -> str:
    """Remove Lean block and line comments (docstrings included)."""
    return re.sub(r"/-.*?-/|--[^\n]*", "", text, flags=re.S)


def _oracle_modules(root: Path) -> list[str]:
    """Return every ``JaxgsaLean`` module the oracle imports, itself included."""
    seen: set[str] = set()
    stack = [_MAIN_MODULE]
    while stack:
        module = stack.pop()
        if module in seen:
            continue
        seen.add(module)
        text = (root / Path(*module.split("."))).with_suffix(".lean").read_text()
        stack.extend(re.findall(r"^import (JaxgsaLean\S*)", text, re.M))
    return sorted(seen)


def _build_and_audit(root: Path) -> None:
    """Build the oracle and audit every Lean constant it depends on.

    Raises:
        AssertionError: If the build fails; if an oracle module's source uses
            ``sorry``, ``admit``, ``native_decide``, ``implemented_by``,
            ``extern``, ``unsafe`` or declares an axiom; or if the axiom audit
            does not print ``AUDIT OK``.
    """
    if root in _audited:
        return
    build = _lake(root, "build", _MAIN_MODULE)
    assert build.returncode == 0, (
        f"Lean oracle modules do not build:\n{build.stdout[-5000:]}{build.stderr[-5000:]}"
    )
    escapes = []
    for module in _oracle_modules(root):
        source = (root / Path(*module.split("."))).with_suffix(".lean").read_text()
        hits = {m.group(0).strip() for m in _FORBIDDEN.finditer(_strip_comments(source))}
        if hits:
            escapes.append(f"{module}: {sorted(hits)}")
    assert not escapes, "Lean oracle sources use unchecked escapes:\n" + "\n".join(escapes)
    body = (root / _AUDIT_COMMAND).read_text().replace("import Lean\n", "", 1)
    with tempfile.TemporaryDirectory(dir=root / ".lake") as tmp:
        check = Path(tmp) / "OracleAudit.lean"
        check.write_text(f"import Lean\nimport {_MAIN_MODULE}\n{body}\n#audit_axioms\n")
        audit = _lake(root, "env", "lean", str(check))
    text = audit.stdout + audit.stderr
    assert audit.returncode == 0 and "AUDIT OK" in text, f"Lean oracle axiom audit failed:\n{text}"
    _audited.add(root)


def run_lean_oracle(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the oracle on several designs in one Lean process.

    Args:
        cases: One dict per output slice of a design, with keys ``D``, ``N``
            (base points), ``second_order``, ``Y`` (1-D expanded outputs in
            Saltelli row order, ``N * step`` floats), ``X`` (expanded inputs,
            shape ``(N * step, D)``), ``estimators`` (names as jaxgsa spells
            them) and optionally ``bootstrap`` (index vectors into the base
            points).

    Returns:
        One dict per case, as ``JaxgsaLean/Oracle/Main.lean`` documents it, with
        every rational as a ``Fraction`` and every ``null`` as ``None``:
        ``layout_ok``, ``spread_zero``, ``estimators`` (per name ``S1``, ``ST``
        and, for second-order designs, ``S2``; Martinez entries are
        ``[lo, hi]`` intervals) and ``bootstrap`` (one such dict per index
        vector).
    """
    root = lean_dir()
    if shutil.which("lake") is None or not (root / _MAIN).exists():
        message = f"jaxgsa_lean oracle not found at {root} (or lake is missing)"
        if os.environ.get("JAXGSA_REQUIRE_LEAN_ORACLE") == "1":
            pytest.fail(message)
        pytest.skip(message)
    _build_and_audit(root)
    payload = {
        "cases": [
            {
                "D": int(c["D"]),
                "N": int(c["N"]),
                "second_order": bool(c["second_order"]),
                "Y": [exact(y) for y in np.asarray(c["Y"]).ravel()],
                "X": [[exact(x) for x in row] for row in np.asarray(c["X"])],
                "estimators": list(c["estimators"]),
                "bootstrap": [[int(i) for i in idx] for idx in c.get("bootstrap", [])],
            }
            for c in cases
        ]
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.json"
        path.write_text(json.dumps(payload))
        proc = _lake(root, "env", "lean", "--run", str(_MAIN), str(path))
    if proc.returncode != 0:
        raise RuntimeError(f"Lean oracle failed:\n{proc.stderr}")
    return [_from_json(c) for c in json.loads(proc.stdout)["cases"]]
