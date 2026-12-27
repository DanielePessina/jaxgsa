"""Very large outputs with the compiled engine, in every method that has them."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa

PROBLEM = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
X = np.random.default_rng(0).random((200, 3))
BOOT: dict[str, Any] = {"n_bootstrap": 8, "key": 3}


def _model(x: np.ndarray) -> np.ndarray:
    first = np.sin(3 * x[:, 0]) + 2 * x[:, 1] ** 2 + x[:, 0] * x[:, 2]
    return np.stack([first, x[:, 2] - x[:, 0]], axis=1)


def _slopes(x: np.ndarray) -> np.ndarray:
    one = np.ones(len(x))
    first = [3 * np.cos(3 * x[:, 0]) + x[:, 2], 4 * x[:, 1], x[:, 0]]
    return np.stack([np.stack(first, axis=1), np.stack([-one, 0 * one, one], axis=1)], axis=1)


# Method, its options, then for each field the power of the output's unit it has.
METHODS: dict[str, tuple[str, dict[str, Any], dict[str, int]]] = {
    "sobol": ("sobol", BOOT, {"S1": 0, "ST": 0, "S2": 0, "S1_conf": 0, "variance": 2}),
    "morris": ("morris", BOOT, {"mu": 1, "mu_star": 1, "sigma": 1, "mu_star_conf": 1}),
    "morris-scaled": (
        "morris",
        BOOT | {"standardize_outputs": True},
        {"mu": 0, "mu_star": 0, "sigma": 0, "mu_star_conf": 0},
    ),
    "efast": ("efast", {}, {"S1": 0, "ST": 0}),
    "kucherenko": ("kucherenko", BOOT, {"S1": 0, "ST": 0, "ST_conf": 0, "variance": 2}),
    "borgonovo": ("borgonovo", BOOT, {"delta": 0, "S1": 0, "delta_conf": 0}),
    "dgsm": (
        "dgsm",
        BOOT,
        {"nu": 2, "mu": 1, "upper_bound": 0, "lower_bound": 0, "nu_conf": 2, "variance": 2},
    ),
    "pce": (
        "pce",
        BOOT,
        {"S1": 0, "ST_conf": 0, "S2_conf": 0, "coefficients": 1, "cv_rmse": 1},
    ),
    "hdmr": ("hdmr", BOOT, {"S": 0, "ST": 0, "S_conf": 0, "ST_conf": 0, "rmse": 1}),
    "shapley": ("shapley", BOOT, {"Sh": 0, "Sh_conf": 0, "ST_conf": 0}),
    "shapley-hdmr": ("shapley", BOOT | {"backend": "hdmr"}, {"Sh": 0, "Sh_conf": 0}),
    "hsic": ("hsic", {"key": 3, "n_perms": 20}, {"R2": 0, "T": 0, "p_values": 0}),
    "vkoga": (
        "vkoga",
        {"key": 3, "gamma": 5.0, "ridge": 1e-4, "max_centers": 40, "n_bootstrap": 2},
        {"S_TC": 0, "S_TU_conf": 0, "explained_variance": 0, "rmse": 1, "variance": 2},
    ),
    "ot": ("optimal_transport", BOOT | {"mode": "multivariate"}, {"ot": 0, "ot_conf": 0}),
    "ot-univariate": ("optimal_transport", BOOT, {"ot": 0, "S1": 0, "ot_conf": 0}),
    "ot-raw": (
        "optimal_transport",
        BOOT | {"mode": "multivariate", "standardize_outputs": False},
        {"ot": 0, "S1": 0, "ot_conf": 0},
    ),
    "rank": ("rank", BOOT, {"S1": 0, "S1_conf": 0}),
    "pawn": ("pawn", BOOT, {"pawn": 0, "pawn_conf": 0}),
}


@pytest.mark.parametrize(("dtype", "exponent"), [("float64", 664), ("float32", 83)])
@pytest.mark.parametrize("name", METHODS)
def test_very_large_outputs(compiled_engine, name, dtype, exponent):
    """T4: an index does not change, and a field with the unit of Y is scaled with it.

    The outputs are near 1e200 and 1e25. Their squares do not fit the dtype.
    """
    method, options, fields = METHODS[name]
    module = getattr(jaxgsa, method)
    factor = 2.0**exponent
    with jax.enable_x64(True):
        if method in ("sobol", "morris", "efast", "kucherenko"):
            design = module.sample(PROBLEM, 256, seed=0, verbose=False)
            data, Y = (design,), _model(np.asarray(design.samples))
        else:
            data, Y = (PROBLEM, jnp.asarray(X, dtype)), _model(X)
        ordinary, large = (
            module.analyze(
                *data,
                jnp.asarray(Y * f, dtype),
                engine=compiled_engine,
                verbose=False,
                **options,
                **({"dfdx": jnp.asarray(_slopes(X) * f, dtype)} if method == "dgsm" else {}),
            )
            for f in (1.0, factor)
        )
        for field, power in fields.items():
            want = np.asarray(getattr(ordinary, field))
            assert np.isfinite(want).any(), field
            for _ in range(power):
                with np.errstate(over="ignore"):
                    want = want * want.dtype.type(factor)
            np.testing.assert_allclose(
                getattr(large, field), want, rtol=1e-3, atol=1e-5, err_msg=field
            )
