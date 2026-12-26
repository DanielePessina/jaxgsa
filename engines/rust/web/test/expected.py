"""Write ``expected.json``: results of the Python package on inputs that once went wrong here.

Usage, from the repository root: ``JAX_ENABLE_X64=1 uv run engines/rust/web/test/expected.py``. The
inputs come from the same stream of numbers as in ``check.mjs``.
"""

import json
import warnings
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from jaxgsa import Problem, borgonovo, pce
from jaxgsa.pce import PCEResult


def cloud(n: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the inputs and outputs of ``cloud`` in ``check.mjs``.

    Args:
        n: Number of rows.
        d: Number of inputs.

    Returns:
        ``(x, y)`` of shapes ``(n, d)`` and ``(n,)``.
    """
    state, numbers = n + d, np.empty(n * d + n)
    for i in range(len(numbers)):
        state = (state * 1664525 + 1013904223) % 2**32
        numbers[i] = state / 2**32
    x = numbers[: n * d].reshape(n, d)
    y = np.sin(6 * x[:, 0]) + x[:, 1] ** 2
    for k in range(2, d):
        y = y + x[:, k] * x[:, k - 1] / k
    return x, y + 0.05 * numbers[n * d :]


def fit(x: np.ndarray, y: np.ndarray, order: int, fit_ratio: float = 0.5) -> dict[str, object]:
    """Fit a polynomial expansion on inputs with the declared range 0 to 1.

    Args:
        x: Inputs, ``(n, d)``.
        y: Outputs, ``(n,)``.
        order: Highest total degree.
        fit_ratio: Most terms per row.

    Returns:
        The indices and the leave-one-out error.
    """
    found = pce.analyze(
        problem(x.shape[1]),
        jnp.asarray(x),
        jnp.asarray(y),
        order=order,
        fit_ratio=fit_ratio,
        verbose=False,
    )
    lists = {name: np.asarray(getattr(found, name)).tolist() for name in ("S1", "ST")}
    assert isinstance(found, PCEResult) and found.cv_rmse is not None
    return {**lists, "cvRmse": float(found.cv_rmse)}


def problem(d: int) -> Problem:
    """Return a problem of ``d`` uniform inputs from 0 to 1.

    Args:
        d: Number of inputs.

    Returns:
        The problem.
    """
    return Problem([f"x{k}" for k in range(d)], [(0.0, 1.0)] * d)


def main() -> None:
    """Write the file."""
    warnings.simplefilter("ignore")
    x, y = cloud(400, 3)
    levels = np.round(x * 3) / 3
    edges_x, edges_y = cloud(1782, 2)
    edges = borgonovo.analyze(
        problem(2), jnp.asarray(edges_x), jnp.asarray(edges_y), verbose=False
    )
    expected = {
        "narrow": fit(0.3 * x, y, 6),
        "narrower": fit(0.05 * x, y, 4),
        "levels": fit(levels, y, 6),
        "offset": fit(x, y + 1e6, 3),
        "interpolated": fit(x[:20], y[:20], 3, 1.0),
        "edges": {k: np.asarray(getattr(edges, k)).tolist() for k in ("delta", "S1")},
    }
    Path(__file__).with_name("expected.json").write_text(json.dumps(expected, indent=1) + "\n")


if __name__ == "__main__":
    main()
