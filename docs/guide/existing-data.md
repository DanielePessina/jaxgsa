# Sensitivity indices from existing data

You have input rows `X` and model outputs `Y`, and you did not build them with a
sensitivity design. This page shows which methods accept such data and what each
one gives you.

All of them have the same call: `method.analyze(problem, X, Y)`. `hsic` and `vkoga`
also need `key=`, the seed of their random draws, for example `key=0`. `X` has the shape
`(N, D)`. `Y` has the shape `(N,)`, `(N, K)` for several outputs, or `(N, T, K)`
for time series.

| Method | What it gives | Main limit |
| --- | --- | --- |
| `rank` | First-order index `S1` | No total effect and no interactions. |
| `pce` | `S1`, `S2` and `ST` from a fitted polynomial | Needs a smooth model and independent inputs. |
| `hdmr` | Variance shares per term of a fitted surrogate | Order 2 at most. |
| `shapley` | One share of the variance per input | Interactions are shared among the inputs. |
| `vkoga` | Variance quantities for dependent inputs | Depends on a kernel surrogate. |
| `borgonovo` | `delta`, the change of the output density | Not a share of variance. |
| `pawn` | KS distance between output distributions | Not a share of variance. |
| `optimal_transport` | Distance that the output distribution moves | Not a share of variance. |
| `hsic` | Kernel dependence and p-values | Not a share of variance. |

The [methods page](/guide/methods) says more about each one.

## Rank: first-order effects

`rank.analyze` estimates `S1 = Var(E[Y | X_i]) / Var(Y)`. It sorts the rows by
one input at a time and compares each output with the next one in that order.
It has no tuning settings.

```python
import jaxgsa
from jaxgsa.benchmarks.ishigami import PROBLEM, evaluate

X = jaxgsa.sampling.monte_carlo(PROBLEM, n_samples=2048, seed=0)
Y = evaluate(X)

result = jaxgsa.rank.analyze(PROBLEM, X, Y, verbose=False)
print("S1:", result.S1)
```

## PCE and HDMR: total effects and interactions

`pce.analyze` fits a polynomial and reads `S1`, `S2` and `ST` from its
coefficients. `hdmr.analyze` fits one function per input and per pair of inputs.
Both report how well the fit agrees with the data. Read that before the indices.
The Ishigami model needs a high PCE `order`. The default of 3 fits it poorly, and
`analyze` warns.

```python
pce = jaxgsa.pce.analyze(PROBLEM, X, Y, order=9, verbose=False)
print("ST (PCE):", pce.ST)

hdmr = jaxgsa.hdmr.analyze(PROBLEM, X, Y, verbose=False)
print("HDMR terms:", hdmr.terms)
```

## Borgonovo and PAWN: the whole distribution

`borgonovo.analyze` and `pawn.analyze` measure how much an input changes the shape
of the output distribution. This also covers changes that the variance does not
show, for example in a skewed output.

```python
delta = jaxgsa.borgonovo.analyze(PROBLEM, X, Y, verbose=False)
print("delta:", delta.delta)

pawn = jaxgsa.pawn.analyze(PROBLEM, X, Y, verbose=False)
print("PAWN:", pawn.pawn)
```

## Limits of all these methods

- The sample size matters. `n_bootstrap` gives confidence intervals for every
  method above except `hsic`, which gives p-values.
- Check the intervals before you rank inputs with similar values.
- With correlated columns in `X`, the values include effects of the correlation.
  See [dependent inputs](/guide/dependent-inputs).
- For failed runs, see [failed model runs](/guide/failed-runs).
