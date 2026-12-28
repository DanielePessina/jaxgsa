"""Write the shared test problems and Python answers for the studio.

The studio has its own TypeScript copy of every calculation. This script builds
one set of small problems, runs each through ``jaxgsa`` with ``engine="jax"`` in
float64, and stores the inputs, marginals, outputs and answers in one JSON file.
The studio tests run the same problems through every engine.

Regeneration, from the repository root::

    uv run python web/scripts/shared_problems.py

Check that the committed file is current (CI runs this)::

    uv run python web/scripts/shared_problems.py --check
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import warnings
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from scipy import special  # noqa: E402

from jaxgsa import (  # noqa: E402
    Problem,
    borgonovo,
    efast,
    hdmr,
    hsic,
    kucherenko,
    morris,
    optimal_transport,
    pawn,
    pce,
    rank,
    shapley,
    sobol,
    vkoga,
)
from jaxgsa.vkoga import _engine as vkoga_engine  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "src" / "site" / "shared-problems.golden.json"

METHODS = (
    "sobol",
    "efast",
    "morris",
    "kucherenko",
    "borgonovo",
    "pawn",
    "optimal_transport",
    "rank",
    "hsic",
    "pce",
    "shapley",
    "hdmr",
    "vkoga",
)
KEYS = {
    "sobol": ("S1", "ST"),
    "efast": ("S1", "ST"),
    "morris": ("mu", "mu_star", "sigma"),
    "kucherenko": ("S1", "ST"),
    "borgonovo": ("delta", "S1"),
    "pawn": ("pawn",),
    "optimal_transport": ("ot", "advective", "diffusive", "S1"),
    "rank": ("S1",),
    "hsic": ("R2", "T"),
    "pce": ("S1", "ST"),
    "shapley": ("Sh", "S1", "ST"),
    "hdmr": ("S1", "ST", "explained_variance", "rmse"),
    "vkoga": ("S1", "ST", "cv_rmse"),
}

# The modes of optimal transport that take several outputs as one point per row. Each case has one
# answer for all of its outputs.
JOINT = {
    "optimal_transport_multivariate": "multivariate",
    "optimal_transport_trajectory": "trajectory",
}
KEYS |= dict.fromkeys(JOINT, KEYS["optimal_transport"])
JOINT_RTOL = 1e-7
JOINT_REASON = "the solvers take other steps and stop at an error of 1e-9"

CONSTANTS = (("0", 0.0), ("0.1", 0.1), ("3.3", 3.3), ("1e300", 1e300))
SCALES = (
    ("1e-200", 1e-200),
    ("1e-150", 1e-150),
    ("1e-30", 1e-30),
    ("1e10", 1e10),
    ("1e150", 1e150),
    ("1e200", 1e200),
)
MEANS = (("1e6", 1e6), ("1e9", 1e9))

# Looser tolerances only where the arithmetic loses digits, with the reason.
TOLERANCES = {
    "mean-1e6": (1e-8, "the output is 1e6 plus a spread of 1, so centring loses about six digits"),
    "mean-1e9": (
        1e-6,
        "the output is 1e9 plus a spread of 1, so centring loses about nine digits",
    ),
    "hdmr": (
        1e-7,
        "each solve has other rounding, and the small fit error and ridge make it visible",
    ),
    "hsic/one-huge-row": (
        1e-3,
        "JAX takes the smallest squared distances for 0, so its median misses the closest pairs",
    ),
}

# The p-values are shares of random orders. Python takes many, so that its shares are almost exact.
N_PERMS = 5000

# Python takes S1 and ST of VKOGA from random points. The studio has other points, and none for S1.
# So Python takes many here, and the error on held-out rows compares the fits. The ST of Python is
# too large by 1 / (n_inner - 1), because it divides the variance over even points by one less.
VKOGA_POINTS = {"n_outer": 2048, "n_inner": 1024, "n_variance": 65536}
VKOGA_ATOL = 0.005
VKOGA_FIT_RTOL = 1e-6
VKOGA_REASON = "ST has a sampling error in both, about 0.001 each"
VKOGA_CASES = {
    "one-huge-row": {"atol": 0.1, "reason": "one narrow peak, which few of the points hit"},
    "scale-1e-150": {
        "near": {"cv_rmse": 0.005},
        "reason": "the squares in Python are so small that they lose digits",
    },
    "non-uniform": {
        "near": {"cv_rmse": 1e-4},
        "reason": "the smallest ridge, where rounding picks the last centres",
    },
}

CHECK_RTOL = 1e-9
CHECK_ATOL = 1e-12


def _folds(n: int, n_folds: int, seed: int | None) -> np.ndarray:
    """The folds of the studio. Python shuffles the rows with its own random numbers."""
    return np.argsort(np.argsort(np.arange(n) * ((np.sqrt(5) - 1) / 2) % 1)) % n_folds


vkoga_engine._fold_of = _folds


def _uniform_rows(count: int, cols: int, seed: int, digits: int = 6) -> np.ndarray:
    """Return ``(count, cols)`` uniform draws from a small fixed LCG."""
    state = seed
    values = np.empty(count * cols)
    for i in range(values.size):
        state = (state * 1664525 + 1013904223) % 2**32
        values[i] = state / 2**32
    return np.round(values.reshape(count, cols), digits)


def _default_problem_specs() -> dict[str, dict[str, Any]]:
    """The problems, with marginals in the studio's serialized form."""
    uniform = {"kind": "uniform", "low": 0.0, "high": 1.0}
    gaussian = {"kind": "gaussian", "mean": 0.0, "variance": 1.0}
    gaussian_b = {"kind": "gaussian", "mean": 2.0, "variance": 0.25}
    return {
        "uniform3": {"names": ["a", "b", "c"], "marginals": [uniform, uniform, uniform]},
        "uniform1": {"names": ["a"], "marginals": [uniform]},
        "uniform4": {"names": ["a", "b", "c", "d"], "marginals": [uniform] * 4},
        "uniform2": {"names": ["a", "b"], "marginals": [uniform, uniform]},
        "mixed3": {"names": ["a", "b", "c"], "marginals": [gaussian, gaussian_b, uniform]},
        "edges": {
            "names": ["n35", "n55"],
            "marginals": [
                {"kind": "uniform", "low": 0.0, "high": 35.0},
                {"kind": "uniform", "low": 0.0, "high": 55.0},
            ],
        },
        "truncated": {
            "names": ["a", "b"],
            "marginals": [
                {"kind": "gaussian", "mean": 0.0, "variance": 1.0, "low": -1.0, "high": 1.0},
                {"kind": "uniform", "low": 0.0, "high": 1.0},
            ],
        },
    }


def _python_problem(spec: dict[str, Any]) -> Problem:
    """Convert one serialized problem into a ``Problem``."""
    params: dict[str, Any] = {}
    for name, marginal in zip(spec["names"], spec["marginals"], strict=True):
        if marginal["kind"] == "uniform":
            params[name] = {"dist": "uniform", "low": marginal["low"], "high": marginal["high"]}
        else:
            params[name] = {
                "dist": "gaussian",
                "mean": marginal["mean"],
                "variance": marginal["variance"],
            }
            if "low" in marginal or "high" in marginal:
                params[name]["low"] = marginal.get("low")
                params[name]["high"] = marginal.get("high")
    return Problem.from_dict(params)


def _model(x: np.ndarray) -> dict[str, np.ndarray]:
    """Two outputs on a three-input table."""
    a, b, c = x[:, 0], x[:, 1], x[:, 2]
    return {
        "base": a + 2.0 * b**2 + 4.0 * a * c,
        "second": 1000.0 * (np.sin(3.0 * a) + b * c) + 5.0,
    }


def _add_variants(ys: dict[str, np.ndarray]) -> None:
    """Add the shared output edge cases to ``ys`` from its ``base`` output."""
    base = ys["base"]
    n = base.shape[0]

    for label, value in CONSTANTS:
        ys[f"const_{label}"] = np.full(n, value)

    for count in (1, 2, 3):
        y = np.zeros(n)
        y[:count] = 1.0
        ys[f"few_{count}"] = y

    for label, scale in SCALES:
        ys[f"scale_{label}"] = base * scale

    spread = (base - np.mean(base)) / np.std(base)
    for label, mean in MEANS:
        ys[f"mean_{label}"] = spread + mean

    huge = base.copy()
    huge[n // 3] = 1e150
    ys["huge_row"] = huge


def _plain_rows(values: np.ndarray) -> list[list[float]]:
    """Nested lists of finite floats for JSON."""
    return np.asarray(values, dtype=float).tolist()


def _plain_values(values: np.ndarray) -> list[float | str]:
    """A flat list with a clear form for missing and infinite values."""
    out: list[float | str] = []
    for value in np.asarray(values, dtype=float).ravel():
        number = float(value)
        if math.isnan(number):
            out.append("NaN")
        elif math.isinf(number):
            out.append("Infinity" if number > 0 else "-Infinity")
        else:
            out.append(number)
    return out


def _field(method: str, result: Any, key: str, suffix: str = "") -> np.ndarray:
    """Read one index of a result. The studio has the names S1 and ST for HDMR and VKOGA too."""
    if method == "hdmr" and key == "S1":
        terms = np.asarray(getattr(result, f"Sa{suffix}"), dtype=float)
        return terms[..., : result.ST.shape[-1]]
    if method == "vkoga":
        key = {"S1": "S_TC", "ST": "S_TU"}.get(key, key)
    return np.asarray(getattr(result, f"{key}{suffix}"), dtype=float)


def _encode_result(method: str, result: Any, output: int | None = None) -> dict[str, Any]:
    """Turn one Python result into a value, no-value or error record."""
    arrays: dict[str, np.ndarray] = {}
    for key in KEYS[method]:
        array = _field(method, result, key)
        if output is not None:
            array = array[output]
        arrays[key] = array.ravel()
    if all(np.isnan(array).all() for key, array in arrays.items() if key != "cv_rmse"):
        return {"status": "no-value"}
    values = {key: _plain_values(a) for key, a in arrays.items()}
    if method == "hsic":
        return {"status": "value", "values": values, "p_values": _plain_values(result.p_values)}
    if method == "vkoga":
        near = {"cv_rmse": VKOGA_FIT_RTOL}
        return {
            "status": "value",
            "values": values,
            "near": near,
            "atol": VKOGA_ATOL,
            "reason": VKOGA_REASON,
        }
    return {"status": "value", "values": values}


def _call_design_or_given(
    method: str, runtime: dict[str, Any], ys: list[np.ndarray], order: int | None
) -> Any:
    """Call the Python method once on the selected output arrays."""
    problem = runtime["problem"]
    y = jnp.asarray(ys[0])
    if method == "sobol":
        return sobol.analyze(runtime["design"], y, verbose=False, engine="jax")
    if method == "efast":
        return efast.analyze(runtime["design"], y, verbose=False, engine="jax")
    if method == "morris":
        return morris.analyze(runtime["design"], y, verbose=False, engine="jax")
    if method == "kucherenko":
        return kucherenko.analyze(runtime["design"], y, verbose=False)
    x = jnp.asarray(runtime["x"])
    if method == "borgonovo":
        return borgonovo.analyze(problem, x, y, verbose=False, engine="jax")
    if method == "pawn":
        return pawn.analyze(problem, x, y, verbose=False, engine="jax")
    if method == "optimal_transport":
        return optimal_transport.analyze(problem, x, y, verbose=False, engine="jax")
    if method == "hsic":
        return hsic.analyze(problem, x, y, n_perms=N_PERMS, key=0, verbose=False, engine="jax")
    if method == "rank":
        return rank.analyze(problem, x, y, verbose=False, engine="jax")
    if method == "vkoga":
        return vkoga.analyze(problem, x, y, key=0, verbose=False, engine="jax", **VKOGA_POINTS)
    y = y if len(ys) == 1 else jnp.asarray(np.column_stack(ys))
    if method == "pce":
        return pce.analyze(problem, x, y, order=order or 3, verbose=False, engine="jax")
    if method == "hdmr":
        return hdmr.analyze(problem, x, y, verbose=False, engine="jax")
    return shapley.analyze(
        problem, x, y, backend="pce", order=order or 3, verbose=False, engine="jax"
    )


def _answers(
    method: str, runtime: dict[str, Any], ys: list[np.ndarray], order: int | None
) -> list[dict[str, Any]]:
    """Return one outcome per requested output."""
    if method in ("pce", "shapley", "hdmr"):
        try:
            result = _call_design_or_given(method, runtime, ys, order)
        except Exception:
            return [{"status": "error"} for _ in ys]
        return [
            _encode_result(method, result, index if len(ys) > 1 else None)
            for index in range(len(ys))
        ]

    outcomes = []
    for y in ys:
        try:
            result = _call_design_or_given(method, runtime, [y], order)
        except Exception:
            outcomes.append({"status": "error"})
        else:
            outcomes.append(_encode_result(method, result))
    return outcomes


def _joint_transport(
    method: str, runtime: dict[str, Any], labels: list[str], **options: Any
) -> Any:
    """Run optimal transport on all the named outputs together."""
    y = np.column_stack([runtime["ys"][label] for label in labels])
    mode = JOINT[method]
    return optimal_transport.analyze(
        runtime["problem"],
        jnp.asarray(runtime["x"]),
        # The outputs are the times of one output for "trajectory".
        jnp.asarray(y if mode == "multivariate" else y[:, :, None]),
        mode=mode,
        verbose=False,
        engine="jax",
        **options,
    )


def _register_input(
    inputs_json: dict[str, Any],
    runtime: dict[str, dict[str, Any]],
    problem: Problem,
    input_id: str,
    kind: str,
    problem_key: str,
    samples: np.ndarray,
    ys: dict[str, np.ndarray],
    design_json: dict[str, Any] | None = None,
    design_obj: Any = None,
) -> None:
    """Record one input for JSON and for the Python calls."""
    ys_json = {label: _plain_values(values) for label, values in ys.items()}
    entry: dict[str, Any] = {"kind": kind, "problem": problem_key, "ys": ys_json}
    if kind == "given":
        entry["x"] = _plain_rows(samples)
    else:
        assert design_json is not None
        entry["samples"] = _plain_rows(samples)
        entry["design"] = design_json
    inputs_json[input_id] = entry
    runtime[input_id] = {
        "kind": kind,
        "problem": problem,
        "x": samples if kind == "given" else None,
        "samples": samples if kind != "given" else None,
        "design": design_obj,
        "ys": ys,
    }


def _design_sobol(problem: Problem, base_n: int, seed: int) -> dict[str, Any]:
    design = sobol.sample(
        problem, base_n=base_n, calc_second_order=False, seed=seed, verbose=False
    )
    samples = np.asarray(design.samples, dtype=float)
    ys = _model(samples)
    _add_variants(ys)
    unique = np.asarray(design.expanded_to_unique, dtype=int)
    if samples.shape[0] == int(design.n_expanded):
        equal_ab = np.zeros(samples.shape[0])
        for row in (1, 7, 13):
            equal_ab[unique[row]] = 1.0
        ys["equal_ab"] = equal_ab
        equal_some = np.zeros(samples.shape[0])
        step = int(design.n_params) + 2
        for base in (0, 5, 10):
            equal_some[unique[base * step]] = 1.0
            equal_some[unique[base * step + step - 1]] = 1.0
        ys["equal_some"] = equal_some
    else:
        raise AssertionError("the ordinary Sobol design needs one unique row per expanded row")
    return {
        "design": design,
        "samples": samples,
        "ys": ys,
        "design_json": {
            "nParams": int(design.n_params),
            "baseN": int(design.base_n),
            "nExpanded": int(design.n_expanded),
            "expandedToUnique": unique.tolist(),
        },
    }


def _design_efast(
    problem: Problem, n_per_curve: int, interference: int, seed: int
) -> dict[str, Any]:
    design = efast.sample(
        problem, n_per_curve=n_per_curve, M=interference, seed=seed, verbose=False
    )
    samples = np.asarray(design.samples, dtype=float)
    ys = _model(samples)
    _add_variants(ys)
    n = int(design.n_per_curve)
    constant_curve = ys["base"].copy()
    constant_curve[:n] = 0.1
    ys["constant_curve"] = constant_curve
    tiny_curve = ys["base"].copy()
    tiny_curve[:n] *= 1e-200
    ys["tiny_curve"] = tiny_curve
    ys["underflow_slice"] = ys["base"] * 1e-154
    return {
        "design": design,
        "samples": samples,
        "ys": ys,
        "design_json": {
            "nParams": int(problem.n_params),
            "nPerCurve": int(design.n_per_curve),
            "M": int(design.M),
        },
    }


def _design_morris(problem: Problem, trajectories: int, seed: int) -> dict[str, Any]:
    design = morris.sample(
        problem, n_trajectories=trajectories, n_levels=4, seed=seed, verbose=False
    )
    samples = np.asarray(design.samples, dtype=float)
    ys = _model(samples)
    _add_variants(ys)
    return {
        "design": design,
        "samples": samples,
        "ys": ys,
        "design_json": {
            "nParams": int(design.n_params),
            "nTrajectories": int(design.n_trajectories),
            "nLevels": int(design.n_levels),
            "nExpanded": int(design.n_expanded),
            "expandedToUnique": np.asarray(design.expanded_to_unique, dtype=int).tolist(),
            "eeIdxAfter": np.asarray(design.ee_idx_after, dtype=int).ravel().tolist(),
            "eeIdxBefore": np.asarray(design.ee_idx_before, dtype=int).ravel().tolist(),
            "eeDelta": np.asarray(design.ee_delta, dtype=float).ravel().tolist(),
        },
    }


def _design_kucherenko(problem: Problem, base_n: int, seed: int) -> dict[str, Any]:
    design = kucherenko.sample(problem, base_n=base_n, seed=seed, verbose=False)
    samples = np.asarray(design.samples, dtype=float)
    ys = _model(samples)
    _add_variants(ys)
    constant_joint = ys["base"].copy()
    constant_joint[: int(design.base_n)] = 3.3
    ys["constant_joint"] = constant_joint
    return {
        "design": design,
        "samples": samples,
        "ys": ys,
        "design_json": {
            "nParams": int(design.n_params),
            "baseN": int(design.base_n),
        },
    }


def _interval_answer(spec: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    """Run one Python bootstrap interval case and return its endpoints."""
    method = spec["method"]
    ys = [jnp.asarray(runtime["ys"][label]) for label in spec["ys"]]
    n_bootstrap = int(spec["resamples"])
    key = int(spec["seed"])
    if method in JOINT:
        result = _joint_transport(method, runtime, spec["ys"], n_bootstrap=n_bootstrap, key=key)
    elif method == "sobol":
        result = sobol.analyze(
            runtime["design"],
            ys[0],
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )
    elif method == "morris":
        result = morris.analyze(
            runtime["design"],
            ys[0],
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )
    elif method == "kucherenko":
        result = kucherenko.analyze(
            runtime["design"], ys[0], n_bootstrap=n_bootstrap, key=key, verbose=False
        )
    elif method == "borgonovo":
        result = borgonovo.analyze(
            runtime["problem"],
            jnp.asarray(runtime["x"]),
            ys[0],
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )
    elif method == "pawn":
        result = pawn.analyze(
            runtime["problem"],
            jnp.asarray(runtime["x"]),
            ys[0],
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )
    elif method == "optimal_transport":
        result = optimal_transport.analyze(
            runtime["problem"],
            jnp.asarray(runtime["x"]),
            ys[0],
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )
    elif method == "rank":
        result = rank.analyze(
            runtime["problem"],
            jnp.asarray(runtime["x"]),
            ys[0],
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )
    elif method == "pce":
        result = pce.analyze(
            runtime["problem"],
            jnp.asarray(runtime["x"]),
            ys[0],
            order=int(spec.get("order", 3)),
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )
    elif method == "vkoga":
        result = vkoga.analyze(
            runtime["problem"],
            jnp.asarray(runtime["x"]),
            ys[0],
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )
    elif method == "hdmr":
        result = hdmr.analyze(
            runtime["problem"],
            jnp.asarray(runtime["x"]),
            ys[0],
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )
    else:
        result = shapley.analyze(
            runtime["problem"],
            jnp.asarray(runtime["x"]),
            ys[0],
            backend="pce",
            order=int(spec.get("order", 3)),
            n_bootstrap=n_bootstrap,
            key=key,
            verbose=False,
            engine="jax",
        )

    values: dict[str, Any] = {}
    for name in spec["keys"]:
        conf = _field(method, result, name, "_conf")
        if method in JOINT:
            conf = conf.reshape(2, -1)
        if conf.ndim != 2 or conf.shape[0] != 2:
            raise AssertionError(f"unexpected interval shape {conf.shape} for {method} {name}")
        values[name] = {"low": _plain_values(conf[0]), "high": _plain_values(conf[1])}
    return {"status": "value", "values": values}


def build() -> dict[str, Any]:
    """Build the complete shared-problem document."""
    warnings.simplefilter("ignore")

    problem_specs = _default_problem_specs()
    problems = {key: _python_problem(spec) for key, spec in problem_specs.items()}

    inputs_json: dict[str, Any] = {}
    runtime: dict[str, dict[str, Any]] = {}

    def add_given(
        input_id: str, problem_key: str, x: np.ndarray, ys: dict[str, np.ndarray]
    ) -> None:
        _register_input(
            inputs_json, runtime, problems[problem_key], input_id, "given", problem_key, x, ys
        )

    # Given-data tables.
    ordinary_x = _uniform_rows(120, 3, seed=11)
    ordinary_ys = _model(ordinary_x)
    _add_variants(ordinary_ys)
    noise = np.random.default_rng(15).standard_normal(ordinary_x.shape[0])
    ordinary_ys["noisy"] = ordinary_ys["base"] + 0.5 * noise
    add_given("given_ordinary", "uniform3", ordinary_x, ordinary_ys)

    outside_x = ordinary_x.copy()
    outside_x[0, 0] = -0.5
    outside_x[1, 1] = 1.5
    outside_x[2, 2] = 1.25
    add_given("given_outside", "uniform3", outside_x, {"base": _model(outside_x)["base"]})

    trunc_x = np.column_stack(
        [
            np.linspace(-0.9, 0.9, 40),
            _uniform_rows(40, 1, seed=16)[:, 0],
        ]
    )
    trunc_y = trunc_x[:, 0] + 2.0 * trunc_x[:, 1] ** 2
    add_given("given_truncated", "truncated", trunc_x, {"base": trunc_y})

    one_x = np.zeros((20, 2))
    one_x[:, 0] = [0.05, 0.15, 0.16, 0.17] + [
        (c + 0.3) / 10.0 for c in range(2, 10) for _ in range(2)
    ]
    one_x[:, 1] = [(c + 0.3) / 10.0 for c in range(10) for _ in range(2)]
    one_y = np.array([100.0] + [0.1 * i for i in range(1, 20)])
    add_given("given_one_row", "uniform2", one_x, {"base": one_y})

    repeated_x = np.tile(_uniform_rows(24, 3, seed=12), (5, 1))
    add_given("given_repeated", "uniform3", repeated_x, _model(repeated_x))

    u = _uniform_rows(120, 3, seed=13, digits=12)
    z0 = special.ndtri(np.clip(u[:, 0], 1e-4, 1 - 1e-4))
    z1 = 2.0 + 0.5 * special.ndtri(np.clip(u[:, 1], 1e-4, 1 - 1e-4))
    gaussian_x = np.round(np.column_stack([z0, z1, u[:, 2]]), 6)
    add_given("given_gaussian", "mixed3", gaussian_x, {"base": _model(gaussian_x)["base"]})

    small_x = _uniform_rows(16, 2, seed=14)
    small_y = small_x[:, 0] + 2.0 * small_x[:, 1] ** 2
    add_given("given_small", "uniform2", small_x, {"base": small_y})

    row_index = np.arange(350)
    edges_x = np.column_stack([(row_index * 13 + 7) % 36, (row_index * 23 + 11) % 56]).astype(
        float
    )
    edges_y = (
        edges_x[:, 0] / 35.0
        + 2.0 * (edges_x[:, 1] / 55.0) ** 2
        + 0.3 * ((row_index % 7) - 3)
        + 0.01 * np.sin(row_index)
    )
    add_given("given_edges", "edges", edges_x, {"base": edges_y})

    constant_x = ordinary_x.copy()
    constant_x[:, 2] = 0.5
    add_given("given_constant_col", "uniform3", constant_x, {"base": _model(constant_x)["base"]})

    range_x = np.round(0.3 * np.random.default_rng(3).uniform(size=(300, 3)), 6)
    a, b, c = range_x[:, 0], range_x[:, 1], range_x[:, 2]
    range_y = a + 2.0 * b**2 + 4.0 * a * c + 1.5 * c**3
    add_given("given_range", "uniform3", range_x, {"base": range_y})

    one_input = _uniform_rows(40, 1, seed=17)
    add_given("given_one", "uniform1", one_input, {"base": np.sin(4.0 * one_input[:, 0])})

    wide_x = _uniform_rows(60, 4, seed=18)
    add_given("given_wide", "uniform4", wide_x, {"base": _model(wide_x)["base"] + wide_x[:, 3]})

    # Design inputs for the design-based methods.
    def add_design(input_id: str, problem_key: str, built: dict[str, Any], kind: str) -> None:
        _register_input(
            inputs_json,
            runtime,
            problems[problem_key],
            input_id,
            kind,
            problem_key,
            built["samples"],
            built["ys"],
            design_json=built["design_json"],
            design_obj=built["design"],
        )

    add_design(
        "sobol_ordinary",
        "uniform3",
        _design_sobol(problems["uniform3"], base_n=32, seed=5),
        "sobol",
    )
    gauss_sobol = sobol.sample(
        problems["mixed3"], base_n=16, calc_second_order=False, seed=6, verbose=False
    )
    gauss_sobol_samples = np.asarray(gauss_sobol.samples, dtype=float)
    add_design(
        "sobol_gaussian",
        "mixed3",
        {
            "design": gauss_sobol,
            "samples": gauss_sobol_samples,
            "ys": {"base": _model(gauss_sobol_samples)["base"]},
            "design_json": {
                "nParams": int(gauss_sobol.n_params),
                "baseN": int(gauss_sobol.base_n),
                "nExpanded": int(gauss_sobol.n_expanded),
                "expandedToUnique": np.asarray(gauss_sobol.expanded_to_unique, dtype=int).tolist(),
            },
        },
        "sobol",
    )
    small_sobol = sobol.sample(
        problems["uniform3"], base_n=8, calc_second_order=False, seed=7, verbose=False
    )
    small_sobol_samples = np.asarray(small_sobol.samples, dtype=float)
    add_design(
        "sobol_small",
        "uniform3",
        {
            "design": small_sobol,
            "samples": small_sobol_samples,
            "ys": {"base": _model(small_sobol_samples)["base"]},
            "design_json": {
                "nParams": int(small_sobol.n_params),
                "baseN": int(small_sobol.base_n),
                "nExpanded": int(small_sobol.n_expanded),
                "expandedToUnique": np.asarray(small_sobol.expanded_to_unique, dtype=int).tolist(),
            },
        },
        "sobol",
    )

    add_design(
        "efast_ordinary",
        "uniform3",
        _design_efast(problems["uniform3"], n_per_curve=65, interference=2, seed=5),
        "efast",
    )
    gauss_efast = efast.sample(problems["mixed3"], n_per_curve=65, M=2, seed=6, verbose=False)
    gauss_efast_samples = np.asarray(gauss_efast.samples, dtype=float)
    add_design(
        "efast_gaussian",
        "mixed3",
        {
            "design": gauss_efast,
            "samples": gauss_efast_samples,
            "ys": {"base": _model(gauss_efast_samples)["base"]},
            "design_json": {
                "nParams": int(problems["mixed3"].n_params),
                "nPerCurve": int(gauss_efast.n_per_curve),
                "M": int(gauss_efast.M),
            },
        },
        "efast",
    )
    small_efast = efast.sample(problems["uniform3"], n_per_curve=17, M=1, seed=7, verbose=False)
    small_efast_samples = np.asarray(small_efast.samples, dtype=float)
    add_design(
        "efast_small",
        "uniform3",
        {
            "design": small_efast,
            "samples": small_efast_samples,
            "ys": {"base": _model(small_efast_samples)["base"]},
            "design_json": {
                "nParams": int(problems["uniform3"].n_params),
                "nPerCurve": int(small_efast.n_per_curve),
                "M": int(small_efast.M),
            },
        },
        "efast",
    )

    add_design(
        "efast_even",
        "uniform3",
        _design_efast(problems["uniform3"], n_per_curve=64, interference=2, seed=5),
        "efast",
    )

    add_design(
        "morris_ordinary",
        "uniform3",
        _design_morris(problems["uniform3"], trajectories=8, seed=5),
        "morris",
    )
    gauss_morris = morris.sample(problems["mixed3"], n_trajectories=6, seed=6, verbose=False)
    gauss_morris_samples = np.asarray(gauss_morris.samples, dtype=float)
    add_design(
        "morris_gaussian",
        "mixed3",
        {
            "design": gauss_morris,
            "samples": gauss_morris_samples,
            "ys": {"base": _model(gauss_morris_samples)["base"]},
            "design_json": {
                "nParams": int(gauss_morris.n_params),
                "nTrajectories": int(gauss_morris.n_trajectories),
                "nLevels": int(gauss_morris.n_levels),
                "nExpanded": int(gauss_morris.n_expanded),
                "expandedToUnique": np.asarray(
                    gauss_morris.expanded_to_unique, dtype=int
                ).tolist(),
                "eeIdxAfter": np.asarray(gauss_morris.ee_idx_after, dtype=int).ravel().tolist(),
                "eeIdxBefore": np.asarray(gauss_morris.ee_idx_before, dtype=int).ravel().tolist(),
                "eeDelta": np.asarray(gauss_morris.ee_delta, dtype=float).ravel().tolist(),
            },
        },
        "morris",
    )
    small_morris = morris.sample(problems["uniform3"], n_trajectories=4, seed=7, verbose=False)
    small_morris_samples = np.asarray(small_morris.samples, dtype=float)
    add_design(
        "morris_small",
        "uniform3",
        {
            "design": small_morris,
            "samples": small_morris_samples,
            "ys": {"base": _model(small_morris_samples)["base"]},
            "design_json": {
                "nParams": int(small_morris.n_params),
                "nTrajectories": int(small_morris.n_trajectories),
                "nLevels": int(small_morris.n_levels),
                "nExpanded": int(small_morris.n_expanded),
                "expandedToUnique": np.asarray(
                    small_morris.expanded_to_unique, dtype=int
                ).tolist(),
                "eeIdxAfter": np.asarray(small_morris.ee_idx_after, dtype=int).ravel().tolist(),
                "eeIdxBefore": np.asarray(small_morris.ee_idx_before, dtype=int).ravel().tolist(),
                "eeDelta": np.asarray(small_morris.ee_delta, dtype=float).ravel().tolist(),
            },
        },
        "morris",
    )

    add_design(
        "morris_many",
        "uniform3",
        _design_morris(problems["uniform3"], trajectories=20, seed=5),
        "morris",
    )

    add_design(
        "kucherenko_ordinary",
        "uniform3",
        _design_kucherenko(problems["uniform3"], base_n=8, seed=5),
        "kucherenko",
    )
    gauss_kuch = kucherenko.sample(problems["mixed3"], base_n=4, seed=6, verbose=False)
    gauss_kuch_samples = np.asarray(gauss_kuch.samples, dtype=float)
    add_design(
        "kucherenko_gaussian",
        "mixed3",
        {
            "design": gauss_kuch,
            "samples": gauss_kuch_samples,
            "ys": {"base": _model(gauss_kuch_samples)["base"]},
            "design_json": {
                "nParams": int(gauss_kuch.n_params),
                "baseN": int(gauss_kuch.base_n),
            },
        },
        "kucherenko",
    )
    small_kuch = kucherenko.sample(problems["uniform3"], base_n=2, seed=7, verbose=False)
    small_kuch_samples = np.asarray(small_kuch.samples, dtype=float)
    add_design(
        "kucherenko_small",
        "uniform3",
        {
            "design": small_kuch,
            "samples": small_kuch_samples,
            "ys": {"base": _model(small_kuch_samples)["base"]},
            "design_json": {
                "nParams": int(small_kuch.n_params),
                "baseN": int(small_kuch.base_n),
            },
        },
        "kucherenko",
    )

    # A constant input column, for the designs where the analysis accepts one.
    for base_id, new_id in (
        ("sobol_ordinary", "sobol_const_col"),
        ("efast_ordinary", "efast_const_col"),
        ("morris_ordinary", "morris_const_col"),
        ("kucherenko_ordinary", "kucherenko_const_col"),
    ):
        original = runtime[base_id]
        changed = np.asarray(original["samples"], dtype=float).copy()
        changed[:, 2] = 0.5
        changed_design = dataclasses.replace(original["design"], samples=changed)
        _register_input(
            inputs_json,
            runtime,
            original["problem"],
            new_id,
            original["kind"],
            inputs_json[base_id]["problem"],
            changed,
            {"base": _model(changed)["base"]},
            design_json=inputs_json[base_id]["design"],
            design_obj=changed_design,
        )

    cases: dict[str, list[dict[str, Any]]] = {method: [] for method in METHODS}

    def add_case(
        method: str, case_id: str, input_id: str, labels: list[str], order: int | None = None
    ) -> None:
        ys = [runtime[input_id]["ys"][label] for label in labels]
        expected = _answers(method, runtime[input_id], ys, order)
        keys = (case_id, method, f"{method}/{case_id}")
        if found := [TOLERANCES[key] for key in keys if key in TOLERANCES]:
            rtol, reason = max(found)
            for outcome in expected:
                if outcome["status"] == "value":
                    outcome["rtol"] = rtol
                    outcome["reason"] = reason
        if method == "vkoga" and case_id in VKOGA_CASES:
            expected[0] |= VKOGA_CASES[case_id]
        entry: dict[str, Any] = {
            "id": case_id,
            "input": input_id,
            "ys": labels,
            "expected": expected,
        }
        if order is not None:
            entry["order"] = order
        cases[method].append(entry)

    inputs_for = {
        "sobol": ("sobol_ordinary", "sobol_gaussian", "sobol_small"),
        "efast": ("efast_ordinary", "efast_gaussian", "efast_small"),
        "morris": ("morris_ordinary", "morris_gaussian", "morris_small"),
        "kucherenko": ("kucherenko_ordinary", "kucherenko_gaussian", "kucherenko_small"),
        "borgonovo": ("given_ordinary", "given_gaussian", "given_small"),
        "pawn": ("given_ordinary", "given_gaussian", "given_small"),
        "optimal_transport": ("given_ordinary", "given_gaussian", "given_small"),
        "rank": ("given_ordinary", "given_gaussian", "given_small"),
        "hsic": ("given_ordinary", "given_gaussian", "given_small"),
        "pce": ("given_ordinary", "given_gaussian", "given_small"),
        "shapley": ("given_ordinary", "given_gaussian", "given_small"),
        "hdmr": ("given_ordinary", "given_gaussian", "given_small"),
        "vkoga": ("given_ordinary", "given_gaussian", "given_small"),
    }

    for method in METHODS:
        ordinary, gaussian, small = inputs_for[method]
        add_case(method, "ordinary", ordinary, ["base"])
        add_case(method, "several-outputs", ordinary, ["base", "second"])
        for label, _ in CONSTANTS:
            add_case(method, f"constant-{label}", ordinary, [f"const_{label}"])
        for count in (1, 2, 3):
            add_case(method, f"few-rows-{count}", ordinary, [f"few_{count}"])
        for label, _ in SCALES:
            add_case(method, f"scale-{label}", ordinary, [f"scale_{label}"])
        for label, _ in MEANS:
            add_case(method, f"mean-{label}", ordinary, [f"mean_{label}"])
        add_case(method, "one-huge-row", ordinary, ["huge_row"])
        add_case(method, "non-uniform", gaussian, ["base"])
        add_case(method, "small-n", small, ["base"])

    add_case("sobol", "equal-a-b-runs", "sobol_ordinary", ["equal_ab"])
    add_case("sobol", "constant-beside-varying", "sobol_ordinary", ["base", "const_0.1"])
    add_case("efast", "constant-curve", "efast_ordinary", ["constant_curve"])
    add_case("efast", "tiny-curve", "efast_ordinary", ["tiny_curve"])
    add_case("efast", "underflow-slice", "efast_ordinary", ["underflow_slice"])
    add_case("efast", "even-curve", "efast_even", ["base"])
    add_case("pawn", "outside-range", "given_outside", ["base"])
    add_case("pawn", "truncated-normal", "given_truncated", ["base"])
    add_case("hsic", "truncated-normal", "given_truncated", ["base"])
    add_case("kucherenko", "constant-joint-block", "kucherenko_ordinary", ["constant_joint"])
    for method in ("sobol", "efast", "morris", "kucherenko"):
        add_case(method, "constant-input-column", f"{method}_const_col", ["base"])
    for method in METHODS[METHODS.index("borgonovo") :]:
        add_case(method, "class-edges", "given_edges", ["base"])
        add_case(method, "repeated-rows", "given_repeated", ["base"])
        add_case(method, "constant-input-column", "given_constant_col", ["base"])
    add_case("hdmr", "truncated-normal", "given_truncated", ["base"])
    add_case("hdmr", "outside-range", "given_outside", ["base"])
    add_case("hdmr", "part-of-the-range", "given_range", ["base"])
    add_case("hdmr", "noisy", "given_ordinary", ["noisy", "base"])
    add_case("hdmr", "one-input", "given_one", ["base"])
    add_case("hdmr", "more-terms-than-rows", "given_wide", ["base"])
    cases["hdmr"][-1]["refusedBy"] = "Rust"
    add_case("vkoga", "truncated-normal", "given_truncated", ["base"])
    add_case("vkoga", "outside-range", "given_outside", ["base"])
    add_case("vkoga", "part-of-the-range", "given_range", ["base"])
    add_case("vkoga", "noisy", "given_ordinary", ["noisy"])
    add_case("vkoga", "one-input", "given_one", ["base"])
    add_case("vkoga", "four-inputs", "given_wide", ["base"])
    for method in ("pce", "shapley"):
        for order in (3, 5):
            add_case(method, f"range-order-{order}", "given_range", ["base"], order=order)

    for method, case_id, input_id, labels in (
        ("optimal_transport_multivariate", "ordinary", "given_ordinary", ["base", "second"]),
        ("optimal_transport_multivariate", "one-output", "given_ordinary", ["base"]),
        (
            "optimal_transport_multivariate",
            "constant",
            "given_ordinary",
            ["const_0.1", "const_3.3"],
        ),
        (
            "optimal_transport_multivariate",
            "constant-beside-varying",
            "given_ordinary",
            ["base", "const_0.1", "second"],
        ),
        ("optimal_transport_multivariate", "few-rows", "given_ordinary", ["few_1", "few_3"]),
        (
            "optimal_transport_multivariate",
            "one-huge-row",
            "given_ordinary",
            ["huge_row", "second"],
        ),
        (
            "optimal_transport_multivariate",
            "scales",
            "given_ordinary",
            ["scale_1e-150", "scale_1e200", "second"],
        ),
        ("optimal_transport_multivariate", "repeated-rows", "given_repeated", ["base", "second"]),
        (
            "optimal_transport_trajectory",
            "ordinary",
            "given_ordinary",
            ["base", "second", "noisy"],
        ),
        ("optimal_transport_trajectory", "class-edges", "given_edges", ["base"]),
        ("optimal_transport_trajectory", "non-uniform", "given_gaussian", ["base"]),
    ):
        outcome = _encode_result(method, _joint_transport(method, runtime[input_id], labels))
        outcome |= {"rtol": JOINT_RTOL, "atol": JOINT_RTOL, "reason": JOINT_REASON}
        cases.setdefault(method, []).append(
            {"id": case_id, "input": input_id, "ys": labels, "expected": [outcome]}
        )

    interval_specs: list[dict[str, Any]] = [
        {
            "id": "sobol-interval",
            "method": "sobol",
            "input": "sobol_ordinary",
            "ys": ["base"],
            "keys": ["S1", "ST"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "1000 draws on 32 base points; endpoints are quantiles of a noisy sample",
        },
        {
            "id": "sobol-equal-interval",
            "method": "sobol",
            "input": "sobol_ordinary",
            "ys": ["equal_ab"],
            "keys": ["S1", "ST"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.3,
            "reason": "every resample draws equal A and B outputs, so every draw is NaN",
        },
        {
            "id": "sobol-some-equal-interval",
            "method": "sobol",
            "input": "sobol_ordinary",
            "ys": ["equal_some"],
            "keys": ["S1", "ST"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.3,
            "reason": "some resamples draw only equal A and B outputs, so their draws are NaN",
        },
        {
            "id": "morris-interval",
            "method": "morris",
            "input": "morris_ordinary",
            "ys": ["base"],
            "keys": ["mu", "mu_star", "sigma"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.4,
            "reason": "8 trajectories give few distinct resampled values, so the ends jump",
        },
        {
            "id": "morris-sigma-interval",
            "method": "morris",
            "input": "morris_many",
            "ys": ["base"],
            "keys": ["sigma"],
            "resamples": 2000,
            "seed": 0,
            "share": 0.12,
            "reason": "20 trajectories make sigma smooth enough to see the r-1 divisor",
        },
        {
            "id": "kucherenko-interval",
            "method": "kucherenko",
            "input": "kucherenko_ordinary",
            "ys": ["base"],
            "keys": ["S1", "ST"],
            "resamples": 2000,
            "seed": 0,
            "share": 0.12,
            "reason": "8 base points give a discrete bootstrap; 2000 draws and a 12% share",
        },
        {
            "id": "kucherenko-equal-interval",
            "method": "kucherenko",
            "input": "kucherenko_ordinary",
            "ys": ["constant_joint"],
            "keys": ["S1", "ST"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.3,
            "reason": "every resample draws equal joint outputs, so every draw is NaN",
        },
        {
            "id": "borgonovo-interval",
            "method": "borgonovo",
            "input": "given_ordinary",
            "ys": ["base"],
            "keys": ["delta", "S1"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "row bootstrap with 1000 draws and a KDE grid",
        },
        {
            "id": "pawn-interval",
            "method": "pawn",
            "input": "given_ordinary",
            "ys": ["base"],
            "keys": ["pawn"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "row bootstrap with 1000 draws and a KS maximum",
        },
        {
            "id": "pawn-small-interval",
            "method": "pawn",
            "input": "given_small",
            "ys": ["base"],
            "keys": ["pawn"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.3,
            "reason": "16 rows leave classes with one row; 1000 draws and a 30% share",
        },
        {
            "id": "pawn-one-row-interval",
            "method": "pawn",
            "input": "given_one_row",
            "ys": ["base"],
            "keys": ["pawn"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "one class has a single row with a far output; 1000 draws and a 12% share",
        },
        {
            "id": "optimal-transport-interval",
            "method": "optimal_transport",
            "input": "given_ordinary",
            "ys": ["base"],
            "keys": ["ot", "advective", "diffusive", "S1"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "row bootstrap with 1000 draws",
        },
        {
            "id": "optimal-transport-rare-interval",
            "method": "optimal_transport",
            "input": "given_ordinary",
            "ys": ["few_3"],
            "keys": ["ot", "advective", "diffusive", "S1"],
            "resamples": 2000,
            "seed": 0,
            "share": 0.2,
            "reason": "some resamples draw one output value only and count as the estimate",
        },
        {
            "id": "optimal-transport-joint-interval",
            "method": "optimal_transport_multivariate",
            "input": "given_ordinary",
            "ys": ["base", "second"],
            "keys": ["ot", "advective", "diffusive", "S1"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "row bootstrap with 1000 draws",
        },
        {
            "id": "rank-interval",
            "method": "rank",
            "input": "given_ordinary",
            "ys": ["base"],
            "keys": ["S1"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "1000 subsamples without replacement",
        },
        {
            "id": "rank-equal-inputs-interval",
            "method": "rank",
            "input": "given_edges",
            "ys": ["base"],
            "keys": ["S1"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "equal inputs keep the drawn order of each subsample",
        },
        {
            "id": "rank-rare-interval",
            "method": "rank",
            "input": "given_ordinary",
            "ys": ["few_1"],
            "keys": ["S1"],
            "resamples": 2000,
            "seed": 0,
            "share": 0.2,
            "reason": "a fifth of the subsamples draw one output value only and give no index",
        },
        {
            "id": "pce-interval",
            "method": "pce",
            "input": "given_ordinary",
            "ys": ["noisy"],
            "order": 3,
            "keys": ["S1", "ST"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "1000 refits of the PCE expansion on a noisy output",
        },
        {
            "id": "shapley-interval",
            "method": "shapley",
            "input": "given_ordinary",
            "ys": ["noisy"],
            "order": 3,
            "keys": ["Sh", "S1", "ST"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "1000 refits of the PCE expansion on a noisy output",
        },
        {
            "id": "hdmr-interval",
            "method": "hdmr",
            "input": "given_ordinary",
            "ys": ["noisy"],
            "keys": ["S1", "ST"],
            "resamples": 1000,
            "seed": 0,
            "share": 0.12,
            "reason": "1000 refits of the curves and surfaces on a noisy output",
        },
        {
            "id": "vkoga-interval",
            "method": "vkoga",
            "input": "given_ordinary",
            "ys": ["noisy"],
            "keys": ["S1", "ST"],
            "resamples": 300,
            "seed": 0,
            "share": 0.2,
            "atol": 0.01,
            "reason": "300 refits of the kernel, and Python adds the noise of its random points",
        },
    ]

    intervals = []
    for spec in interval_specs:
        entry: dict[str, Any] = dict(spec)
        entry["expected"] = _interval_answer(spec, runtime[spec["input"]])
        intervals.append(entry)

    # The noise floor of one input is a random draw, so the file holds its range over many keys.
    given = runtime["given_ordinary"]
    floors = [
        optimal_transport.analyze(
            given["problem"],
            jnp.asarray(given["x"]),
            jnp.asarray(given["ys"]["base"]),
            dummy=True,
            key=key,
            verbose=False,
            engine="jax",
        ).ot_dummy
        for key in range(200)
    ]
    floor = {
        "input": "given_ordinary",
        "y": "base",
        "low": float(np.min(floors)),
        "high": float(np.max(floors)),
    }

    return {
        "format": 1,
        "problems": problem_specs,
        "inputs": inputs_json,
        "cases": cases,
        "intervals": intervals,
        "transportFloor": floor,
    }


def _diff(
    got: Any,
    want: Any,
    path: str,
    out: list[str],
    rtol: float = CHECK_RTOL,
    atol: float = CHECK_ATOL,
    scale: float | None = None,
) -> None:
    """Collect differences between generated and committed JSON, with tolerance.

    ``atol`` is a fraction of the largest finite answer in the same list, so a
    small answer is not accepted as 0. A stored ``rtol`` or ``atol`` on an
    expected outcome replaces the defaults for its values.
    """
    if len(out) >= 12:
        return
    if isinstance(want, dict):
        if not isinstance(got, dict):
            out.append(f"{path}: expected object")
            return
        if set(got) != set(want):
            out.append(f"{path}: keys differ {sorted(got)} != {sorted(want)}")
            return
        local_rtol = rtol
        local_atol = atol
        if isinstance(want.get("rtol"), (int, float)) and not isinstance(want.get("rtol"), bool):
            local_rtol = float(want["rtol"])
        if isinstance(want.get("atol"), (int, float)) and not isinstance(want.get("atol"), bool):
            local_atol = float(want["atol"])
        for key in want:
            _diff(got[key], want[key], f"{path}.{key}", out, local_rtol, local_atol)
        return
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            out.append(f"{path}: list length differs")
            return
        numbers = [
            abs(float(value))
            for value in want
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ]
        scale = max(numbers, default=0.0)
        for index, (left, right) in enumerate(zip(got, want, strict=True)):
            _diff(left, right, f"{path}[{index}]", out, rtol, atol, scale)
        return
    if isinstance(want, bool) or isinstance(want, str) or want is None:
        if got != want:
            out.append(f"{path}: {got!r} != {want!r}")
        return
    if isinstance(got, bool) or isinstance(got, str) or got is None:
        out.append(f"{path}: {got!r} != {want!r}")
        return
    if isinstance(want, int) and isinstance(got, int):
        if got != want:
            out.append(f"{path}: {got} != {want}")
        return
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        left, right = float(got), float(want)
        if math.isnan(left) and math.isnan(right):
            return
        if not math.isfinite(left) or not math.isfinite(right):
            if left != right:
                out.append(f"{path}: {left} != {right}")
            return
        local_scale = abs(right) if scale is None else scale
        if abs(left - right) > atol * local_scale + rtol * abs(right):
            out.append(f"{path}: {left} != {right}")
        return
    if got != want:
        out.append(f"{path}: {got!r} != {want!r}")


def _check(path: Path, document: dict[str, Any]) -> int:
    """Compare ``document`` with the committed file and print differences."""
    if not path.exists():
        print(f"{path} is missing; run web/scripts/shared_problems.py")
        return 1
    committed = json.loads(path.read_text())
    differences: list[str] = []
    _diff(document, committed, "$", differences)
    if differences:
        print(f"{path} is out of date; run web/scripts/shared_problems.py")
        for line in differences:
            print(f"  {line}")
        return 1
    print(f"{path} is up to date")
    return 0


def main() -> None:
    """Write the file, or check it with ``--check``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare freshly computed answers with the committed file",
    )
    args = parser.parse_args()
    document = build()
    if args.check:
        raise SystemExit(_check(OUT, document))
    OUT.write_text(json.dumps(document, indent=1, separators=(",", ": ")) + "\n")
    size = OUT.stat().st_size
    total = sum(len(cases) for cases in document["cases"].values())
    print(f"wrote {OUT} ({size / 1024:.0f} KiB, {total} cases)")


if __name__ == "__main__":
    main()
