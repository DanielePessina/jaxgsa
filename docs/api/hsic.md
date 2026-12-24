# HSIC

```python
jaxgsa.hsic.analyze(
    problem, X, Y, *,
    n_perms=200,
    key,
    bandwidth=1.0,
    on_invalid="raise",
    verbose=True,
    engine="jax",
) -> HSICResult | IrregularResult
```

HSIC measures kernel dependence between each input and the output. It is not a
variance decomposition, so it reacts to any statistical dependence, including
the non-monotonic kind that a rank correlation reports as zero. A permutation
test attaches a p-value to every index, which makes HSIC a screening tool with
a stated significance level.

Any `(X, Y)` pair works. No design is required.

The HSIC V-statistic estimator comes from
[Gretton et al. (2005)](https://doi.org/10.1007/11564089_7); the normalized
`R2` sensitivity measure follows
[Da Veiga (2015)](https://doi.org/10.1080/00949655.2014.945932).
`T` uses products of augmented centered kernels, `1 + k_c`, to capture
interactions of all orders, following
[Larsen and Alexanderian (2026)](https://arxiv.org/abs/2603.00849), currently
an arXiv preprint.

## A run

```python
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import jaxgsa
from jaxgsa.sampling import monte_carlo

problem = jaxgsa.Problem(names=("x1", "x2", "x3"), bounds=((-np.pi, np.pi),) * 3)

X = monte_carlo(problem, 1024, seed=0)
Y = np.sin(X[:, 0]) + 7.0 * np.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * np.sin(X[:, 0])

res = jaxgsa.hsic.analyze(problem, X, Y, key=jax.random.key(0))
print(np.asarray(res.R2).round(4))
print(np.asarray(res.T).round(4))
print(np.asarray(res.p_values).round(4))
```

```
jaxgsa.hsic.analyze
  problem: D=3 (x1, x2, x3)
    marginals: uniform=3
    dependence: independent
    output: N=1024 runs, T=1 x K=1 output slice
    invalid: none found in 1024 rows (policy 'raise')
  timing:
    estimator (includes compile on the first call): 3.172 s
    n_perms: 200
    bandwidth: 1.0 (median-heuristic multiplier)
  results: top 3 of 3 parameters by T
    1. x1  T=0.7996
    2. x3  T=0.1873
    3. x2  T=0.07121

[0.135  0.0097 0.0252]
[0.7996 0.0712 0.1873]
[0.005 0.005 0.005]
```

That is the Ishigami function. `x3` enters it only through the `x3^4 * sin(x1)`
term, so its first-order `R2` is 0.025 while its total `T` is 0.187.
The gap is the interaction. All three p-values sit at `1 / (n_perms + 1)`,
the smallest value 200 permutations can resolve, so all three parameters are
significant and none of them is more significant than the others.

`verbose=True` is the default and produced the block above. Pass
`verbose=False` for a silent run.

## Memory and time

The estimator sums over `N x N` kernel matrices. The time grows with `N * N`.

On the CPU, from `N = 512` on, `analyze` usually stores no such matrix. It computes
the sums from bands of rows, and it counts the permutations from thin factors
of the kernels. With 4 inputs, `N = 16384` and 50 permutations, the process
used 0.7 GB in float32. One `N x N` matrix would take 1.1 GB.

In these cases the estimator still stores whole matrices:

- `jaxgsa.hsic.indices` inside a JAX transform (`jit`, `vmap`, `jacrev`)
- a GPU
- `N` below 512
- an input or output kernel that a thin factor cannot hold, for example with a
  very narrow `bandwidth`

It then needs at least about six `N x N` matrices. It holds as many more input
kernels as `jaxgsa.config.set_memory_budget` allows, and builds the rest again
when it needs them. A smaller budget costs time, not accuracy. At `N = 20000` in
float64 one matrix is 3.2 GB. If they do not fit, cut `N`.

`analyze` has no `batch_size`: it chooses the bands itself.

## No bootstrap either

HSIC is the one analysis here without `n_bootstrap`. The `p_values` are already
the uncertainty statement, and a row bootstrap would be worse than redundant.
HSIC is a V-statistic, a double sum over all `N^2` row pairs. Resampling rows
with replacement repeats rows, the repeats land on the kernel diagonal where the
Gaussian kernel equals 1, and the resampled index is biased upward by
construction. The interval would mix that bias with the sampling spread it was
meant to show.

`key` is still required, because the permutation test needs randomness of its
own.

## Arguments

| Argument | Default | What it changes |
| --- | --- | --- |
| `n_perms` | `200` | Permutations behind the p-values. Cost is linear in it. The smallest reachable p-value is `1 / (n_perms + 1)`, so 200 bottoms out at 0.005. Raise it only when you need to separate parameters that all hit that floor. |
| `key` | required, keyword-only | A `jax.random` key for the permutations. There is no default because the p-values are random. An `int` also works and jaxgsa converts it with `jax.random.key`. Pass a key if you want to split it for nested analyses. |
| `bandwidth` | `1.0` | Multiplier on the Gaussian bandwidth, applied to every input and to the output. The width itself always comes from the median heuristic per variable: the Gaussian standard deviation is `bandwidth * sqrt(m)`, with `m` the median off-diagonal squared pairwise distance. `0.5` halves every width, `2.0` doubles them. There is no absolute-width setting, because one fixed number cannot be right for both a parameter on `[0, 1]` and an output in megapascals. |
| `on_invalid` | `"raise"` | Policy for non-finite rows. `"drop"` removes the `(X, Y)` pair, `"propagate"` warns and computes anyway. `X` and `Y` are checked together, so a bad input takes its output with it. |
| `verbose` | `True` | Prints the summary block shown above. |
| `engine` | `"jax"` | `"blood"` runs the calculation in compiled CPU kernels. Experimental, not on every platform. See [Compiled engine](/guide/engines). |

Because the bandwidth tracks the data, the indices are unchanged under
`Y -> a*Y + b` and under any rescaling of an input. Rescaling an output of
extreme magnitude by hand is still worth doing: the squared distances can
overflow float32 long before the index would care.

## HSICResult

| Field | Shape | Meaning |
| --- | --- | --- |
| `R2` | `(..., D)` | `HSIC(x_i, Y) / sqrt(HSIC(x_i, x_i) * HSIC(Y, Y))`, in `[0, 1]`. The first-order view. 0 means independence. |
| `T` | `(..., D)` | Fraction of the joint dependence lost when `x_i` is removed. The analogue of a total-order index, so it counts interactions. |
| `p_values` | `(..., D)` | Permutation-test p-values against the null that `x_i` and `Y` are independent. |
| `hsic_raw` | `(..., D)` | Unnormalized `HSIC(x_i, Y)`. Kernel- and scale-dependent, so compare only within one analysis. |
| `problem` | | The problem the analysis ran on. |
| `invalid` | | What the non-finite check found and which policy ran. |
| `bandwidth` | | The median-heuristic multiplier the kernels were built with. The index moves with it, so a stored `R2` without it does not say what it measured. |
| `n_perms` | | How many permutations the p-values rest on. A p-value cannot fall below `1 / (n_perms + 1)`. |
| `ci` | | Always `None`. HSIC reports permutation `p_values` and no interval. |

The leading axes follow the shape contract: `(D,)` for `Y` of shape `(N,)`,
`(K, D)` for `(N, K)`, `(T, K, D)` for `(N, T, K)`.

`bandwidth` and `n_perms` are provenance rather than indices, so `to_dataset()`
writes them into the dataset attributes rather than as variables.

There is no `ci` field and no `*_conf` field. See the section above.

`res.to_dataset(time_coords=None)` gives the labeled xarray view.

## Correlated inputs

Supported, and the reading changes. HSIC is a dependence measure that assumes
nothing about input independence, so a declared `problem.correlation` does not
invalidate anything. Each index then measures a parameter's total association
with the output, including what it carries through its correlated partners. A
parameter the model never reads can score well above 0 when it correlates with
one that matters. That is the right answer, not an estimation error.

## What it refuses

`analyze` raises `ValueError` for a non-2-D `X`, a column count that disagrees
with the problem, mismatched row counts, `n_perms < 1`, `N < 4`, a non-positive
or non-finite `bandwidth`, an unknown `on_invalid`, a sample
the non-finite policy refuses, and any categorical parameter. Categorical
parameters are rejected because the Gaussian input kernel would read a level
code as a distance, and the code order is arbitrary.

It warns on a zero-variance output slice, on a constant input, and when
near-ties make the median bandwidth almost zero. It does not warn on float32.
The index is one sum over the product of two centred kernels, so no large sums
cancel. On Ishigami up to N = 4096, float32 stays within 3e-6 relative of
float64 for every parameter, a dummy input included.

## Traceable core

`jaxgsa.hsic.indices(problem, X, Y, *, n_perms=200, key, bandwidth=1.0)`
returns an `HSICIndices` named tuple `(R2, T, p_values, hsic_raw)` of bare arrays with none of the
checks, so it composes with `jit`, `vmap` and `jacrev`. `key` is keyword-only
and has no default there either.

## References

- Gretton, A., Bousquet, O., Smola, A., and Schölkopf, B. (2005). [Measuring Statistical Dependence with Hilbert-Schmidt Norms](https://doi.org/10.1007/11564089_7). *Algorithmic Learning Theory*, Lecture Notes in Computer Science, 3734, 63–77. Introduces HSIC and the V-statistic estimator used here.
- Da Veiga, S. (2015). [Global sensitivity analysis with dependence measures](https://doi.org/10.1080/00949655.2014.945932). *Journal of Statistical Computation and Simulation*, 85(7), 1283–1305. Develops dependence-based sensitivity measures, including normalized HSIC.
- Larsen, T., and Alexanderian, A. (2026). [A new kernel-based approach for the global sensitivity analysis of models with correlated inputs](https://arxiv.org/abs/2603.00849). *arXiv preprint*, arXiv:2603.00849. Develops total HSIC indices using augmented kernels.

See the [HSIC guide page](/guide/methods/hsic), [Methods](/guide/methods), and the
[API overview](/api/).
