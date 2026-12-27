# Differentiation

The default engine of jaxgsa is [JAX](https://docs.jax.dev/), which can
differentiate code. This page needs some knowledge of JAX. jaxgsa uses
derivatives in two ways:

1. **Derivatives of the model.** DGSM measures sensitivity with the derivatives
   of the model over the input distribution.
2. **Derivatives of the analysis.** You can calculate how an index changes when
   the outputs, the inputs or the input distributions change. The index can then
   be part of a larger JAX calculation, such as an optimization.

The [Rust engine](/guide/engines) gives no derivatives.

## Derivatives of the model: DGSM

`dgsm.analyze` takes a function of one input row and computes its Jacobian:

```python
import jax.numpy as jnp
import jaxgsa


def model(x):
    return jnp.sin(x[0]) + x[1] ** 2


problem = jaxgsa.Problem.from_dict({"x1": (-1.0, 1.0), "x2": (-1.0, 1.0)})
X = jnp.asarray(jaxgsa.sampling.monte_carlo(problem, n_samples=2048, seed=0))
result = jaxgsa.dgsm.analyze(problem, X, fn=model)
```

The function returns one number, a vector or an array of outputs. jaxgsa runs it
over all rows of `X`. It uses forward mode when there are more output slices than
inputs, and reverse mode otherwise.

If the model is not written in JAX, calculate the outputs and the Jacobians
elsewhere and pass them as `Y=` and `dfdx=`. See the [DGSM API](/api/dgsm) for the
shapes and the bounds.

## Derivatives of an analysis

`analyze()` checks the data, gives warnings and builds a labelled result. You
cannot differentiate it. Twelve methods also have an `indices()` function. It
runs the same estimator on clean data and returns only JAX arrays. It works inside
`jax.jit`, `jax.vmap`, `jax.grad`, `jax.jacfwd` and `jax.jacrev`, within the
limits of this table:

| Method | Traceable core | Differentiation note |
| --- | --- | --- |
| Sobol' | `jaxgsa.sobol.indices` | Reverse and forward mode |
| eFAST | `jaxgsa.efast.indices` | Reverse and forward mode |
| Morris | `jaxgsa.morris.indices` | Reverse and forward mode |
| DGSM | `jaxgsa.dgsm.indices` | May differentiate through the model Jacobian |
| HDMR | `jaxgsa.hdmr.indices` | **Forward mode only** |
| PCE | `jaxgsa.pce.indices` | Reverse and forward mode |
| Shapley | `jaxgsa.shapley.indices` | Backend-dependent; see below |
| HSIC | `jaxgsa.hsic.indices` | **Reverse mode only**. The bandwidth is held fixed, so the gradient differs from a finite difference |
| PAWN | `jaxgsa.pawn.indices` | Traceable, but gradients need care |
| Borgonovo | `jaxgsa.borgonovo.indices` | Reverse and forward mode |
| Optimal transport | `jaxgsa.optimal_transport.indices` | Reverse and forward mode. Point-cloud modes differentiate the converged Sinkhorn solution (implicit function theorem). Second derivatives work. See the note below the table |
| Rank | `jaxgsa.rank.indices` | Traces. The index is piecewise constant in `X`, so `d/dX` is 0. `d/dY` is not |
| Kucherenko | None | Host NumPy implementation |
| VKOGA | None | Host quasi-Monte Carlo index stage |

Optimal transport notes:

- Hessian-vector products (`grad` of `grad`, `jacfwd` of `grad`) match
  finite differences to about 1e-8 for converged solves.
- With `epsilon` of about 1e-3 or less, the solve can stop early on data with
  far outliers. In float32 it can also stop early on smooth data. `analyze()`
  then warns. With outliers, the value and the gradient are both unreliable. On
  smooth float32 data, the indices of the tested cases still agreed with float64
  to 1e-5.
- Index values are bitwise stable for `analyze()` and for an eager
  `indices()` call. Under your own outer `jax.jit`, they can differ in the
  last float32 bits (XLA fusion), by up to about 5e-6 relative.
- A constant output column has a finite gradient. It adds nothing to the
  joint distance.

A function that JAX can trace does not always have a useful derivative. Ranks,
bins and extreme values can make an index constant between jumps.

`indices()` does not check anything. A `NaN` passes through without a message, and
the surrogate methods do not report the quality of the fit. So run `analyze()` on
the same data first.

## Derivatives of Sobol indices

A Sobol' design keeps its points in the unit cube. `design.transform(theta)` maps
these fixed points to physical inputs, for the distribution parameters in `theta`.
Together with a JAX model and `sobol.indices`, it gives the derivative of an index
with respect to an input distribution:

```python
import jax
import jax.numpy as jnp
import numpy as np

import jaxgsa
from jaxgsa.benchmarks.ishigami import PROBLEM

jax.config.update("jax_enable_x64", True)


def ishigami(X):
    x1, x2, x3 = X.T
    return jnp.sin(x1) + 7.0 * jnp.sin(x2) ** 2 + 0.1 * x3**4 * jnp.sin(x1)


design = jaxgsa.sobol.sample(PROBLEM, n_samples=8192, seed=0)
theta = {
    name: {"low": -np.pi, "high": np.pi}
    for name in PROBLEM.names
}


def first_order(parameters):
    X = design.transform(parameters)
    Y = ishigami(X)
    S1 = jaxgsa.sobol.indices(design, Y).S1
    return S1


dS1 = jax.jacrev(first_order)(theta)
print(dS1["x1"]["high"])
```

Each part of `dS1` is a vector over all first-order indices. One bound can change
every index, because they share the same output variance.

- The model must be written in JAX and be differentiable.
- Categorical inputs raise an error, because their inverse CDF is a step function.
- Turn on float64 first. In float32, rounding can dominate these derivatives.
- `theta` can hold only some of the parameters. The others keep the values of the
  `Problem`. Uniform inputs use `low` and `high`. Gaussian inputs use `mean` and
  `variance`, with optional truncation bounds.
- Compare an important gradient with a finite difference.

The example
[Fit input ranges to target Sobol indices](/examples/inverse-sobol-bounds) uses
these derivatives in an optimization. Run `analyze()` again after such an
optimization, because the new point can have other warnings.

## Method-specific limits

### HDMR and HDMR-backed Shapley

HDMR's early-stopping backfitting loop blocks reverse-mode differentiation.
Use `jax.jacfwd` with `jaxgsa.hdmr.indices`.

The same rule applies to
`jaxgsa.shapley.indices(..., backend="hdmr")`, because that path allocates the
HDMR decomposition. The default PCE-backed Shapley core supports both forward
and reverse mode.

### DGSM through DGSM

Differentiating `dgsm.indices` can nest an outer derivative around the
Jacobian that DGSM already takes of the model. The model must then be twice
differentiable along that path. If you only want ordinary DGSM values, this
extra requirement does not apply.

### PAWN

`pawn.indices` can be traced and compiled, but PAWN is built from hard
conditioning bins and empirical CDF comparisons. Gradients with respect to
`X` or `Y` are therefore commonly zero between bin or rank changes and
undefined at those changes. Treating such an autodiff result as a smooth
measure of how PAWN changes is usually misleading.

You can still use `pawn.indices` in a compiled or vectorized pipeline. Compare
any derivative with finite changes that are large enough to cross the bins.

### Kucherenko and VKOGA

Kucherenko uses NumPy, and so does the index stage of VKOGA. Neither has an
`indices()` function, so their analysis cannot run inside a JAX transformation.

The API page of each method gives the signature of its `indices()` function.
