"""Adapter: the HSIC values of ``analyze`` in Blood, a systems language.

:func:`hsic_values` replaces the median, first-order and total passes for
``engine="blood"``. It scales the outputs and draws the permutations too.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from jaxgsa._core.batching import get_memory_budget
from jaxgsa._core.engines import scaled_outputs
from jaxgsa._core.entry import Context
from jaxgsa._core.host import Columns
from jaxgsa._core.transforms import host_unit_interval

_METHOD = "jaxgsa.hsic.analyze"

# The permutations and factors of one kernel call may take this part of the memory budget.
_BUDGET_SHARE = 8


def hsic_values(ctx: Context, seed: int, *, n_perms: int, bandwidth: float) -> tuple[Any, ...]:
    """Compute the HSIC values behind the indices with the Blood kernel.

    Every output has its own stream of permutations. So its values do not
    depend on the number of outputs in one kernel call.

    Args:
        ctx: The settled call.
        seed: Seed of the permutations.
        n_perms: Number of permutations.
        bandwidth: Multiplier on the median-heuristic width.

    Returns:
        ``(hsic_yy, hsic_xx, hsic_xy, counts, hsic_compls, hsic_full, zero_var)``,
        the first seven arguments of ``_combine``.
    """
    blood = ctx.blood
    assert blood is not None and ctx.X is not None
    X = host_unit_interval(np.asarray(ctx.X), ctx.problem.input_specs)
    Y = np.asarray(ctx.Y3).reshape(X.shape[0], -1)
    if not jnp.issubdtype(Y.dtype, jnp.floating):  # counts and yes/no outputs
        Y = Y.astype(X.dtype)
    columns = Columns.of(blood, Y) if ctx.columns is None else ctx.columns
    Y = scaled_outputs(Y, _METHOD, columns=columns)

    n, total = Y.shape
    seeds = blood.split_seed(seed, total)
    # Besides its permutations, an output holds a factor of up to 128 float64 columns.
    step = max(1, get_memory_budget() // (_BUDGET_SHARE * n * (4 * n_perms + 8 * 128)))
    parts = []
    for i in range(0, total, step):
        perms = [blood.draw_rows(s, n_perms, n, shuffled=True) for s in seeds[i : i + step]]
        parts.append(blood.hsic(X, Y[:, i : i + step], np.stack(perms), bandwidth=bandwidth))
    # Every part returns the same self-HSIC of the inputs.
    values = [parts[0][1] if i == 1 else np.concatenate([p[i] for p in parts]) for i in range(6)]
    dtype = jnp.result_type(X.dtype, Y.dtype)
    values = [v if i == 3 else v.astype(dtype, copy=False) for i, v in enumerate(values)]
    return *values, columns.zero_variance()
