"""Write small Sobol designs from jaxgsa and SALib, with their indices, for the studio tests.

The studio reads a Sobol design from the rows of a table. The tests need tables
that other programs really write, and CI must not depend on SALib for them. This
script stores the tables with the ``S1`` and ``ST`` of ``jaxgsa.sobol.analyze``
in float64. For a design with second-order rows, the indices come from the A, AB
and B rows, because the studio uses only these.

Regeneration, from the repository root (SALib is in the dev extra)::

    uv run --extra dev python web/scripts/sobol_tables.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, cast

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
from SALib.sample import saltelli  # noqa: E402
from SALib.sample import sobol as salib_sobol  # noqa: E402

from jaxgsa import Problem, sobol  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "src" / "tables" / "sobol-tables.golden.json"

RANGES = [(0.0, 1.0), (280.0, 350.0), (-3.0, 3.0), (0.001, 0.005)]


def rounded(x: np.ndarray, digits: int) -> np.ndarray:
    """Round to significant digits, as a spreadsheet or a CSV writer does."""
    return np.array([float(f"{v:.{digits}g}") for v in x.ravel()]).reshape(x.shape)


def model(x: np.ndarray) -> np.ndarray:
    """Evaluate a smooth model with one interaction on inputs in their own ranges."""
    low, high = np.array(RANGES[: x.shape[1]]).T
    u = (x - low) / (high - low)
    return 5 + u[:, 0] + 3 * u[:, 1] ** 2 + 2 * u[:, 0] * u[:, 1] + np.sin(4 * u[:, -1])


def entry(
    name: str, x: np.ndarray, base_n: int, order: list[int], digits: int = 6
) -> dict[str, Any]:
    """Store one table. ``order`` holds the row of every run as A, AB, B per base point."""
    n_params = x.shape[1]
    y = model(x)
    design = sobol.SobolSamples(
        samples=x,
        n_expanded=len(order),
        expanded_to_unique=np.array(order),
        base_n=base_n,
        n_params=n_params,
        calc_second_order=False,
        problem=Problem.from_dict({f"x{j + 1}": RANGES[j] for j in range(n_params)}),
    )
    result = cast(sobol.SobolResult, sobol.analyze(design, jax.numpy.asarray(y), verbose=False))
    return {
        "name": name,
        "inputs": n_params,
        "baseN": base_n,
        "x": rounded(x, digits).tolist(),
        "y": y.tolist(),
        "S1": np.ravel(result.S1).tolist(),
        "ST": np.ravel(result.ST).tolist(),
    }


def interleaved(n_params: int, base_n: int, second: bool) -> list[int]:
    """Rows of A, AB and B when each base point holds A, AB, (BA,) B."""
    step = 2 * n_params + 2 if second else n_params + 2
    return [i * step + k for i in range(base_n) for k in (*range(n_params + 1), step - 1)]


def main() -> None:
    """Build every table and write the file."""
    warnings.filterwarnings("ignore")
    tables = []
    for n_params, base_n, second in ((2, 32, False), (3, 32, True), (4, 64, False)):
        kind = "second order" if second else "first order"
        problem = Problem.from_dict({f"x{j + 1}": RANGES[j] for j in range(n_params)})
        order = interleaved(n_params, base_n, second)
        ours = sobol.sample(
            problem, base_n=base_n, calc_second_order=second, seed=1, verbose=False
        )
        tables.append(
            entry(f"jaxgsa, {kind}, {n_params} inputs", np.asarray(ours.samples), base_n, order)
        )
        spec = {
            "num_vars": n_params,
            "names": list(problem.names),
            "bounds": [list(r) for r in RANGES[:n_params]],
        }
        theirs = salib_sobol.sample(spec, base_n, calc_second_order=second, seed=1)
        for digits in (6, 3):
            tables.append(
                entry(
                    f"SALib, {kind}, {n_params} inputs, {digits} digits",
                    theirs,
                    base_n,
                    order,
                    digits,
                )
            )
        old = saltelli.sample(spec, base_n, calc_second_order=second)
        tables.append(entry(f"SALib saltelli, {kind}, {n_params} inputs", old, base_n, order))

    OUT.write_text(json.dumps(tables) + "\n")
    print(f"wrote {len(tables)} tables to {OUT}")


if __name__ == "__main__":
    main()
