"""Run an external exact oracle on Saltelli design outputs.

The oracle is a separate program. Its runner is not part of this repository.
The program reads the expanded outputs and inputs of a Saltelli design as
exact rationals, checks the Saltelli row pattern of the inputs, and evaluates
jaxgsa's Sobol pipeline in exact rational arithmetic on the same outputs: the
values themselves for five estimators, and intervals of width ``2^-200``
around them for Martinez, whose correlation needs a square root.

``$JAXGSA_ORACLE`` is the path of the runner. It gets the path of a JSON file
with the cases as its only argument, and prints the results as JSON. If the
variable is not set, the test is skipped, unless ``JAXGSA_REQUIRE_ORACLE=1`` is
set, in which case it fails.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_TIMEOUT_SECONDS = 3600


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


def run_exact_oracle(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run the oracle on several designs in one process.

    Args:
        cases: One dict per output slice of a design, with keys ``D``, ``N``
            (base points), ``second_order``, ``Y`` (1-D expanded outputs in
            Saltelli row order, ``N * step`` floats), ``X`` (expanded inputs,
            shape ``(N * step, D)``), ``estimators`` (names as jaxgsa spells
            them) and optionally ``bootstrap`` (index vectors into the base
            points).

    Returns:
        One dict per case, with every rational as a ``Fraction`` and every
        ``null`` as ``None``: ``layout_ok``, ``spread_zero``, ``estimators``
        (per name ``S1``, ``ST`` and, for second-order designs, ``S2``;
        Martinez entries are ``[lo, hi]`` intervals) and ``bootstrap`` (one
        such dict per index vector).
    """
    program = os.environ.get("JAXGSA_ORACLE")
    if not program:
        message = (
            "the exact oracle runner is not included in this repository: "
            "set JAXGSA_ORACLE to the path of a runner that implements its interface"
        )
        if os.environ.get("JAXGSA_REQUIRE_ORACLE") == "1":
            pytest.fail(message)
        pytest.skip(message)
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
        proc = subprocess.run(
            [program, str(path)],
            capture_output=True,
            text=True,
            timeout=_TIMEOUT_SECONDS,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"the exact oracle failed:\n{proc.stderr}")
    return [_from_json(c) for c in json.loads(proc.stdout)["cases"]]
