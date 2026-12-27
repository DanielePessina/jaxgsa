"""``cdf_to_unit_interval`` stays on device and preserves CDF invariants.

Every method's pure ``indices()`` core runs its inputs through this transform,
so a single host read here breaks the ``jit``/``vmap``/``jacrev`` contract for
all of them at once. Two separate defects did exactly that, and both are
pinned below. The scalar CDF checks use only monotonicity, normalization, and
the declared truncation interval, so this module does not depend on a second
implementation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import jaxgsa
from jaxgsa._core.transforms import _truncnorm_cdf, cdf_to_unit_interval, host_unit_interval

TRUNCATED = jaxgsa.Problem.from_dict(
    {
        "x1": {"dist": "gaussian", "mean": 0.0, "variance": 4.0, "low": -3.0, "high": 3.0},
        "x2": (0.0, 1.0),
    }
)
PLAIN_GAUSSIAN = jaxgsa.Problem.from_dict(
    {"x1": {"dist": "gaussian", "mean": 1.0, "variance": 4.0}, "x2": (0.0, 1.0)}
)


def _sample(problem):
    """Return a small in-range sample for a two-parameter problem."""
    rng = np.random.default_rng(0)
    return jnp.asarray(rng.uniform(-1.0, 1.0, size=(16, problem.n_params)))


@pytest.mark.parametrize("problem", [TRUNCATED, PLAIN_GAUSSIAN], ids=["truncated", "untruncated"])
def test_the_transform_survives_jit_vmap_and_jacrev(problem):
    """Tier T4 (behavioural contract): no host read of an array value.

    Both parametrisations bite, and they caught different defects.

    ``truncated`` previously failed because the transform converted a tracer
    to a host array while evaluating the truncated CDF.

    ``untruncated`` failed under ``jit`` alone because of
    ``std = float(jnp.sqrt(spec.variance))``. The variance is a plain Python
    float, but ``jnp.sqrt`` of it *inside a trace* returns a tracer, so
    ``float()`` on the result raises. That one broke every Gaussian input, not
    only the truncated ones, and it passed eagerly, which is why it survived.
    """
    X = _sample(problem)
    eager = cdf_to_unit_interval(X, problem)
    jitted = jax.jit(lambda x: cdf_to_unit_interval(x, problem))(X)
    vmapped = jax.vmap(lambda row: cdf_to_unit_interval(row[None, :], problem)[0])(X)
    jax.jacrev(lambda x: cdf_to_unit_interval(x, problem).sum())(X)
    # Tracing must not change the numbers.
    np.testing.assert_allclose(np.asarray(jitted), np.asarray(eager), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(np.asarray(vmapped), np.asarray(eager), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("x64", [False, True], ids=["x32", "x64"])
@pytest.mark.parametrize("dtype", [np.int32, np.uint8])
def test_an_integer_sample_maps_like_the_same_floats(dtype, x64):
    """The bounds keep their fractions when ``X`` holds integers.

    A width cut to the type of ``X`` turns 3.5 into 3 and 0.5 into 0, and 300 does
    not fit into ``uint8``.
    """
    problem = jaxgsa.Problem.from_dict({"x1": (0.0, 3.5), "x2": (0.0, 0.5), "x3": (0.0, 300.0)})
    X = np.random.default_rng(0).integers(0, 4, size=(16, 3))
    with jax.enable_x64(x64):
        of_floats = cdf_to_unit_interval(jnp.asarray(X, dtype=float), problem)
        of_integers = cdf_to_unit_interval(jnp.asarray(X, dtype=dtype), problem)
    np.testing.assert_allclose(np.asarray(of_integers), X / [3.5, 0.5, 300.0], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(of_integers), np.asarray(of_floats), rtol=1e-6)


@pytest.mark.parametrize("dims", [3, 17], ids=["column", "group"])
def test_host_uniform_transform_matches_the_jax_path_in_float32(dims):
    """The NumPy and JAX paths map uniform columns to the same float32 bits.

    XLA divides by the width as multiplication by its reciprocal. A division
    on the host differs in the last bit for a non-unit width. The comparison
    is exact on purpose: a last-bit difference is the defect this pins, and a
    tolerance would hide it.
    """
    bounds = [(2.3 + 0.1 * i, 5.1 + 0.3 * i) for i in range(dims)]
    problem = jaxgsa.Problem([f"x{i}" for i in range(dims)], bounds)
    rng = np.random.default_rng(0)
    X = np.stack([rng.uniform(low, high, 64) for low, high in bounds], axis=1).astype(np.float32)
    want = np.asarray(cdf_to_unit_interval(jnp.asarray(X), problem))
    got = host_unit_interval(X, problem.input_specs)
    np.testing.assert_array_equal(got, want)


def test_truncnorm_cdf_is_monotone_and_normalized():
    """The on-device CDF is ordered and spans the declared interval.

    ``(5.0, 6.0)`` is the case that justifies the survival-function branch.
    The endpoint checks ensure that the branch does not collapse a far-tail
    interval to a constant value.
    """
    cases = [
        (-2.0, 2.0),
        (-5.0, 5.0),
        (-np.inf, 1.5),
        (-1.5, np.inf),
        (0.5, 3.0),
        (3.0, 4.0),
        (5.0, 6.0),
    ]
    with jax.enable_x64():
        for a, b in cases:
            lo = a if np.isfinite(a) else -8.0
            hi = b if np.isfinite(b) else 8.0
            z = np.linspace(lo, hi, 201)
            got = np.asarray(_truncnorm_cdf(jnp.asarray(z), a, b))
            assert np.all(np.isfinite(got)), (a, b)
            assert np.all((got >= 0.0) & (got <= 1.0)), (a, b)
            assert np.all(np.diff(got) >= 0.0), (a, b)
            assert got[0] == pytest.approx(0.0, abs=1e-12), (a, b)
            assert got[-1] == pytest.approx(1.0, abs=1e-12), (a, b)
