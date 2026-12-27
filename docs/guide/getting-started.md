# Getting started

This tutorial answers a practical question: **which inputs matter to my
model's output?** You run a Sobol analysis, read its result, and check how
uncertain it is.

## Install

```bash
uv add jaxgsa
```

jaxgsa needs Python 3.12 or newer. If you do not use uv, install with
`pip install jaxgsa`.

## Run your first analysis

The Ishigami test model has three inputs and a known answer. So you can compare
the estimates with the exact values.

Save this as `first_analysis.py` and run it with `uv run first_analysis.py`:

```python
import numpy as np
import jaxgsa

problem = jaxgsa.Problem.from_dict({
    "x1": (-np.pi, np.pi),
    "x2": (-np.pi, np.pi),
    "x3": (-np.pi, np.pi),
})

design = jaxgsa.sobol.sample(problem, n_samples=4096, seed=42, verbose=False)


def model(X):
    return (
        np.sin(X[:, 0])
        + 7.0 * np.sin(X[:, 1]) ** 2
        + 0.1 * X[:, 2] ** 4 * np.sin(X[:, 0])
    )


Y = model(design.samples)
result = jaxgsa.sobol.analyze(design, Y, verbose=False)

print("S1:", np.round(result.S1, 2))
print("ST:", np.round(result.ST, 2))
```

For this seed and sample size, the estimates are:

```text
S1: [0.34 0.44 0.02]
ST: [0.63 0.44 0.24]
```

## Use your own model

jaxgsa does not call your model. It gives you input values and takes back
outputs:

- `design.samples` is a NumPy array with one row per model run and one column
  per input, in the order of `problem.names`.
- `Y` is an array with one output per row, in the same order. For several
  outputs, use the shape `(N, K)`. For a time series, use `(N, T, K)`.

Everything between these two arrays is up to you. The model can be a Python
function, a simulator in another language, or a program on another computer. You
can write `design.samples` to a file, run the model elsewhere and read the
results back. `design.save(path)` keeps the design for later.

The results are arrays of JAX, the numerical library that jaxgsa uses by default.
NumPy functions accept them, and
`result.to_pandas()` returns a table.

## Read the result

Each index estimates a share of the output variation:

| Input | `S1`: effect on its own | `ST`: including interactions |
| --- | ---: | ---: |
| `x1` | 0.34 | 0.63 |
| `x2` | 0.44 | 0.44 |
| `x3` | 0.02 | 0.24 |

`x2` matters on its own. `x3` has almost no effect on its own, but it matters
when another input changes. Here that input is `x1`. A gap between `S1` and
`ST` is a sign of an interaction, although sampling noise can also cause a small
gap.

## Check the uncertainty

These are estimates from a finite number of model runs. For example, `S1` for
`x3` is 0.02, but its exact value is zero. Add bootstrap resamples to get a
confidence interval for each index. Continue the script above:

```python
boot = jaxgsa.sobol.analyze(design, Y, n_bootstrap=1000, key=0, verbose=False)
print("S1 lower and upper bounds:\n", boot.S1_conf)
print("ST lower and upper bounds:\n", boot.ST_conf)
```

`key` is the seed of the resampling. Each array has a lower row and an upper row.
The lower bound of an index near zero can fall below zero, as it does for `S1` of
`x3`. Sampling error causes this. Read it as "no detectable effect on its own".

If an interval is too wide for your decision, run more model evaluations. The
[Ishigami example](/examples/basic) shows how the estimates change with the
number of runs.

## Before you trust the numbers

- Give each input its real range or distribution. The indices depend on them.
- Run the model at the exact rows of `design.samples`. Sobol analysis needs this
  layout. Other random samples do not work with it.
- Sobol analysis needs independent inputs. The
  [methods page](/guide/methods#method-capabilities) shows which methods accept
  dependent inputs.
- JAX calculates in single precision unless you change a setting. See
  [precision](/guide/configuration#precision).

### When a model run fails

By default, `analyze()` raises an error if any output is `NaN` or infinite. Find
the failed runs first. With `on_invalid="drop"`, jaxgsa removes the affected
data and reports how much was lost. For a Sobol design, one bad row removes its
whole group of rows. See [failed model runs](/guide/failed-runs).

## The printed summary

`sample()` and `analyze()` print a short report unless you pass
`verbose=False`. This is the report for the example above. Times differ between
computers:

```text
jaxgsa.sobol.sample: D=3, mode=second-order, base_n=512, requested_runs>=4096, n_runs=4096, n_expanded=4096, duplicates_removed=0 (0.0%), scramble=True
jaxgsa.sobol.analyze
  problem: D=3 (x1, x2, x3)
    marginals: uniform=3
    dependence: independent
    output: N=4096 runs, T=1 x K=1 output slice
    invalid: none found in 512 Saltelli groups (policy 'raise')
  timing:
    estimators (includes compile on the first call): 0.2622 s
    slice_chunk_size: 1 (resolved from the memory budget)
    estimator: saltelli-jansen
  results: top 3 of 3 parameters by ST
    1. x1  ST=0.6266
    2. x2  ST=0.44
    3. x3  ST=0.2423
```

The `sample()` line has these fields:

- `D`: the number of inputs.
- `mode`: `second-order` if the design also supports `S2`, or `first/total-order` with `calc_second_order=False`.
- `base_n`: the number of base points, a power of 2. The full design has `base_n * (2D + 2)` rows with second order, or `base_n * (D + 2)` without.
- `requested_runs`: the value of `n_samples`. jaxgsa takes the smallest `base_n` that reaches it.
- `n_runs`: the number of unique rows. Run your model on exactly these rows.
- `n_expanded` and `duplicates_removed`: the size of the full layout, and the duplicate rows that jaxgsa removed. Duplicates occur, for example, with categorical inputs.
- `scramble`: whether the Sobol' sequence is randomised.

The `analyze()` report has these parts:

- `problem`: the inputs, their distributions and their dependence.
- `output`: `N` is the number of rows, `T` the number of time points and `K` the number of outputs. Each (T, K) pair is one output slice.
- `invalid`: the result of the check for `NaN` and infinite values.
- `timing`: the time of the estimators. The first call includes the compilation. `slice_chunk_size` is the number of output slices that run together.
- `results`: the top five inputs. With a bootstrap, each line also shows the interval. With several output slices, the values are means over the slices.

## Where to go next

- [Concepts](/guide/concepts): what the indices mean.
- [Methods](/guide/methods): what each of the fourteen methods measures and needs.
- [Multi-output and time series](/examples/multi-output): more than one output.
- [Compiled engine](/guide/engines): the experimental Rust engine.
- [API reference](/api/): signatures and result fields.

For research, cite the version of jaxgsa that you ran and the papers of your
method. See [Please cite](/#please-cite) and the
[Sobol' references](/api/sobol#references).
