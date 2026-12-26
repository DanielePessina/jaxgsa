"""Reference PCE and Shapley indices for inputs that fill a part of their ranges.

The data lie in the first 30% of each range, as in a table whose ranges the user
widened. A fixed ridge moves these indices, so they check the default ridge.

Regeneration, from the repository root:

    uv run python web/scripts/pce_range_golden.py
"""

import json
import warnings
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from jaxgsa import Problem, shapley  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "src" / "jaxgsa" / "pce" / "range.golden.json"
NAMES = ["a", "b", "c"]
ROWS = 300


def main() -> None:
    x = np.round(0.3 * np.random.default_rng(3).uniform(size=(ROWS, 3)), 6)
    a, b, c = x.T
    y = a + 2.0 * b**2 + 4.0 * a * c + 1.5 * c**3
    problem = Problem.from_dict({name: (0.0, 1.0) for name in NAMES})
    cases = []

    for order in (3, 5):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = shapley.analyze(problem, x, y, backend="pce", order=order, verbose=False)
        assert not caught, [str(w.message) for w in caught]
        cases.append(
            {"order": order}
            | {k: np.asarray(getattr(result, k)).tolist() for k in ("S1", "ST", "Sh")}
        )

    OUT.write_text(json.dumps({"x": x.tolist(), "y": y.tolist(), "cases": cases}) + "\n")
    print(json.dumps(cases, indent=1))


main()
