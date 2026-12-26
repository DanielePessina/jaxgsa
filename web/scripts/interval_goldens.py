"""Reference intervals for the bootstrap tests of the studio.

The data are those of ``goldens/generate.py``. The random draws of JAX and of the
studio differ, so the tests compare the intervals with a loose tolerance.

Regeneration, from the repository root:

    uv run python web/scripts/interval_goldens.py
"""

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "goldens"))

import generate as g  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

RESAMPLES = 4000
OUT = ROOT / "web" / "src" / "jaxgsa" / "intervals.golden.json"


def main() -> None:
    boot = {"n_bootstrap": RESAMPLES, "key": 0, "verbose": False}
    found = {}

    def keep(method: str, result, names: list[str]) -> None:
        found[method] = {k: np.asarray(getattr(result, f"{k}_conf")).tolist() for k in names}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        design = g.sobol.sample(
            g.PROBLEM, base_n=g.N_SOBOL_BASE, calc_second_order=False, seed=g.SEED, verbose=False
        )
        keep("sobol", g.sobol.analyze(design, g.evaluate(design.samples), **boot), ["S1", "ST"])
        design = g.kucherenko.sample(g.PROBLEM, base_n=g.N_KUCHERENKO, seed=g.SEED, verbose=False)
        y = g.evaluate(design.samples)
        keep("kucherenko", g.kucherenko.analyze(design, y, **boot), ["S1", "ST"])
        design = g.morris.sample(
            g.PROBLEM, n_trajectories=g.N_TRAJECTORIES, seed=g.SEED, verbose=False
        )
        y = g.evaluate(design.samples)
        keep("morris", g.morris.analyze(design, y, **boot), ["mu", "mu_star", "sigma"])
        x, y = (jnp.asarray(a) for a in g.build_cloud())
        keep("borgonovo", g.borgonovo.analyze(g.PROBLEM, x, y, **boot), ["delta", "S1"])
        keep("pawn", g.pawn.analyze(g.PROBLEM, x, y, **boot), ["pawn"])
        # Order 5 has 56 terms. The fit of the point goldens has 220, for 512 rows.
        keep("pce", g.pce.analyze(g.PROBLEM, x, y, order=5, **boot), ["S1", "ST"])
        keep("shapley", g.shapley.analyze(g.PROBLEM, x, y, backend="pce", order=5, **boot), ["Sh"])

    OUT.write_text(json.dumps({"resamples": RESAMPLES, "conf": found}, indent=1) + "\n")


main()
