# Scaling to large problems

Three costs limit a large study: the model runs, the time of the analysis, and
the memory. This page shows what each method needs. Here, $D$ is the number of
inputs, $N$ a sample size that each method defines, $K$ the number of outputs
and $T$ the number of time points.

## Model runs

For an expensive model, the model runs usually cost more than the analysis.

| Method | Model runs | What follows |
| --- | --- | --- |
| Sobol | $N(D+2)$, or $N(2D+2)$ with second order | Grows linearly with $D$. |
| Morris | $r(D+1)$ for $r$ trajectories | Grows linearly with $D$. |
| eFAST | At least $4M^2D(D-1)+D$ | Grows with the square of $D$. |
| Kucherenko | $N(2D+1)$, or $N\,2^D$ with `subsets="all"` | `"all"` needs $D \le 12$. |
| DGSM | $N$ model Jacobians | The cost depends on the numbers of inputs and outputs. |
| The other methods | None | They read the data that you have. |

`n_samples` does not mean the same for every sampler. In `sobol.sample` it is the
total number of runs that you want, and jaxgsa chooses the base size $N$. eFAST
and Morris take the size of a curve and the number of trajectories. Look at
`design.samples.shape[0]` before you start the model.

A Morris screen can come before a detailed analysis with fewer inputs. The example
[Screen first, then quantify](/examples/advanced-workflow) shows this, and its
risk.

## Many outputs or time points

Pass the full `(N, T, K)` array in one call. jaxgsa handles the outputs together
and returns one labelled result. A Python loop over the outputs is slower.

With the JAX engine, the first call for a new array shape also compiles code.
Later calls with the same shapes reuse it. The
[compilation cache](/guide/configuration#persistent-compilation-cache) keeps the
code between processes. The [Rust engine](/guide/engines) compiles nothing.

## Memory

### Sampling designs

A Saltelli design has $N(D+2)$ or $N(2D+2)$ rows of $D$ columns. So the array
grows with the square of $D$, although the number of model runs grows linearly.

The [memory budget](/guide/configuration#memory-budget) limits the temporary
arrays of an analysis. It does not make a design or your model outputs smaller.
Estimate the size of those arrays before you make them.

### Methods with extra costs

- **HSIC** compares every pair of rows, so its time grows with $N^2$. It also grows
  with the number of outputs, because each output is a full analysis. From 512
  rows on, the permutation test uses a compact form of each kernel when one
  exists. The cost of a permutation then grows with $N$.
- **HDMR** with `order=2` fits every pair of inputs, so its cost grows with $D^2$.
  At 4,096 rows it has more coefficients than rows from 23 inputs on, and the
  indices of the pairs can then be too small or too large. It warns from 21 inputs on.
- **PCE** and Shapley with the PCE backend: the number of terms grows quickly
  with $D$ and the order. jaxgsa lowers the order when the rows cannot support
  it. At 4,096 rows, order 3 falls to 2 from 22 inputs on, and to 1 from 63 inputs
  on. A fit of order 1 has no interactions and can miss most of the variance. jaxgsa
  warns when a fit explains less than half of it.
- **VKOGA** repeats its fit during cross-validation. With many inputs and few
  rows, the surrogate can miss most of the output variation. It then warns.
- **Optimal transport** solves one or more problems for each input and output.

A smaller setting can change the analysis, not only its time. A lower `order` in
HDMR removes interactions. A lower `n_perms` in HSIC makes the p-values coarser.
More rows do not make a surrogate suitable. Check the fit.

## Before a large run

1. Calculate the number of model runs.
2. Estimate the size of the design, the outputs and the
   [analysis arrays](/guide/configuration#memory-budget).
3. Run a small case with the same options, to check the shapes.
4. Time the first call and a later call separately. Measure the memory too.
5. Check the intervals or the fit before you add rows.

The [benchmarks](/guide/benchmarks) give measured times for one computer. Time
depends on the hardware, the versions, the precision and the array shapes.
