# HDMR

```python
jaxgsa.hdmr.analyze(
    problem, X, Y, *,
    order=2,
    max_iter=100,
    n_intervals=2,
    ridge=1e-6,
    slice_chunk_size=None,
    batch_size=None,
    n_bootstrap=0,
    conf_level=0.95,
    ci_method="quantile",
    key=None,
    on_invalid="raise",
    verbose=True,
    keep_replicates=False,
    engine="jax",
) -> HDMRResult | IrregularResult
```

RS-HDMR fits B-spline component functions to arbitrary `(X, Y)` pairs: one per
parameter, one per parameter pair, and so on up to `order`. The ANCOVA
sensitivity indices then come from the fitted components. No structured design
is needed, so it suits existing datasets and models too expensive for a Sobol or
eFAST scheme. The B-spline construction follows
[Li, Wang & Rabitz (2002)](https://doi.org/10.1021/jp014567t).

Its distinguishing feature is the ANCOVA split. Each term's variance share
divides into a structural part `Sa` and a correlation-induced part `Sb`, and
that split stays meaningful when the inputs are dependent
([Li et al., 2010](https://doi.org/10.1021/jp9096919)).

`analyze` warns below `N = 300`, where the fit may be unstable. It raises only
when `N` is too small to compute the fit at all: the largest term has
`(n_intervals + 3) ** order` coefficients, and the fit needs more rows than
that (26 at the defaults).

## A run

```python
import numpy as np
import jaxgsa
from jaxgsa.sampling import monte_carlo

problem = jaxgsa.Problem(names=("x1", "x2", "x3"), bounds=((-np.pi, np.pi),) * 3)
X = monte_carlo(problem, 2000, seed=0)
Y = np.sin(X[:, 0]) + 7.0 * np.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * np.sin(X[:, 0])

res = jaxgsa.hdmr.analyze(problem, X, Y)
print("terms ", res.terms)
print("Sa    ", np.asarray(res.Sa).round(4))
print("Sb    ", np.asarray(res.Sb).round(4))
print("select", np.asarray(res.select))
print("S.sum ", float(np.asarray(res.S).sum()))
```

```
jaxgsa.hdmr.analyze
  problem: D=3 (x1, x2, x3)
    marginals: uniform=3
    dependence: independent
    output: N=2000 runs, T=1 x K=1 output slice
    invalid: none found in 2000 rows (policy 'raise')
  timing:
    fit + estimator (includes compile on the first call): 1.601 s
    order: 2
    slice_chunk_size: 1 (resolved from the memory budget)
    batch_size: 2000 (resolved from the memory budget)
  results: top 3 of 3 parameters by ST
    1. x1  ST=0.5265
    2. x2  ST=0.3726
    3. x3  ST=0.2336

terms  ('x1', 'x2', 'x3', 'x1/x2', 'x1/x3', 'x2/x3')
Sa     [0.3015 0.3771 0.0018 0.0018 0.229  0.0014]
Sb     [-0.0076 -0.0089 -0.0002  0.0007  0.0011  0.0004]
select [1. 1. 0. 0. 1. 0.]
S.sum  0.8982697129249573
```

The per-term layout is what makes this method different from PCE. `x1/x3` carries
`Sa = 0.229` while `x3` alone carries 0.002, so the fit puts almost all of `x3`'s
influence in its interaction with `x1`. That is correct for Ishigami. The inputs
are independent here, so every `Sb` sits near zero, as it should.

`select` is the F-test significance count per term. `x3`, `x1/x2` and `x2/x3`
scored 0 out of 1 output slice, so the F-test did not keep them.

`S.sum() = 0.898` is the precondition check, not a decoration.
[Li et al. (2010)](https://doi.org/10.1021/jp9096919), Eq. (24), attach
their totals to the condition that the per-term `S` values sum to about 1; the
shortfall is unexplained variance. Read it before ranking anything.

`verbose=True` is the default and printed the block. Pass `verbose=False` for a
silent run.

## Arguments

| Argument | Default | What it changes |
| --- | --- | --- |
| `order` | `2` | Largest interaction size modelled, 1 or 2. Order 2 captures pairwise interactions. `order=3` raises `ValueError`: third-order terms were fitted one at a time and double-counted variance. Clamped to `D` with a warning when `D < order`. |
| `max_iter` | `100` | Backfitting iterations for the first-order terms. It rarely needs raising, because iteration stops early once the coefficients stop moving. |
| `n_intervals` | `2` | B-spline intervals per dimension, giving a basis of size `n_intervals + 3`. A larger value resolves sharper features in the component functions. It also multiplies the coefficient count, since a per-term basis grows as `(n_intervals+3)^order`, and it needs more samples to avoid overfitting. |
| `ridge` | `1e-6` | Tikhonov regularization strength, relative to the mean diagonal of each term's Gram matrix. Raise it for noisy `Y` or small `N`, which smooths and stabilises the components. Lower it when genuine sharp features are being flattened. A large value removes effects that change direction many times over the range: on Ishigami (`N = 2000`), `ridge=0.01` lowers `ST` of `x2` from 0.37 to 0.01. With a `ridge` above the default, `analyze` estimates how much of `Var(Y)` it takes from each term. It warns when the estimate is 3% or more for a term, and names the terms. The estimate is on the low side, and it leaves out correlation between inputs, so no warning does not prove that the ridge is harmless. `jaxgsa.hdmr.indices` does not make this check. A fit that runs in float32 gives other values. See [Precision](#precision). |
| `slice_chunk_size` | `None` | Maximum `(T, K)` output slices fitted per vmap. It bounds the per-slice statistics transient, about `batch_size * slice_chunk_size * n_terms`. `None` derives it from the memory budget. |
| `batch_size` | `None` | Rows per batch during the fit. It bounds the B-spline basis tensors, roughly `batch_size * (n_intervals+3)^2 * n2` floats at order 2, where `n2` counts parameter pairs. `None` derives it from the memory budget, which resolves to a single batch whenever the whole fit fits. |
| `n_bootstrap` | `0` | Row resamples on `Sa`, `Sb`, `S` and `ST`. See below. |
| `key` | `None` | A `jax.random` key for the resampling. Required when `n_bootstrap > 0`. |
| `on_invalid` | `"raise"` | Policy for non-finite rows. One row is one unit, so `"drop"` removes the `(X, Y)` pair and fits on the rest. |
| `verbose` | `True` | Prints the summary block shown above. |
| `engine` | `"jax"` | `"rust"` runs the calculation in compiled CPU kernels. Experimental, not on every platform. See [Compiled engine](/guide/engines). |
| `keep_replicates` | `False` | Retains the per-replicate index arrays on `result.ci`. |

The two size arguments compose: there is one fit path and it honours both. Both
default to the whole axis when the memory budget allows it.

## Precision

On the CPU, an `order=2` fit of float32 data runs in float64 inside the call.
The results come back in float32. Your `jax_enable_x64` setting does not
change. The same rule applies to `jaxgsa.shapley` with `backend="hdmr"`.

The fit solves one system for all pairs of inputs. Float32 does not have the
digits for a direct solve of that system. In float64, the indices of float32
data differ from a full float64 run by less than 1e-6 in our tests. The fit
uses about twice the memory of a float32 fit.

On other backends, and at `order=1`, the fit runs in the precision of the data.

`jaxgsa.hdmr.indices` also keeps the precision of the data inside a JAX
transform, such as `jax.jit`, `jax.vmap`, `jax.jacfwd` or `jax.lax.map`, when
`jax_enable_x64` is off. The same holds for `jaxgsa.shapley.indices` with
`backend="hdmr"`. While that setting is off, JAX cannot compile a float64
computation that it has transformed. With `jax_enable_x64` on, the fit runs in
float64 on the CPU, and a call inside a transform gives the same result as a
plain call. On another device, float32 arrays stay float32, also with that
setting on.

### Order 2 in float32

::: warning
An `order=2` fit that runs in float32 can give clearly wrong indices, because
of rounding errors. When the data fill a small part of the bounds, the indices
can be useless, even infinite. jaxgsa warns when an `order=2` fit runs in float32.
:::

It happens in two cases:

- The call is inside a JAX transform, and `jax_enable_x64` is off. Turn on
  `jax_enable_x64`, or call the function outside the transform.
- The arrays are float32 and are on a device that is not a CPU. Pass float64
  arrays, which needs `jax_enable_x64`, or run the fit on the CPU.

The warning appears once per call, and under `jax.jit` once per trace. A second
call of the same compiled function does not repeat it. A plain call on the CPU
does not give it. When the outputs have different time points, each output has
its own fit and its own warnings.

This table compares a float32 call inside `jax.jit` with the same data fitted in
float64, on the CPU. Each row gives the largest error of four samples:

| Data | `ridge` | Largest error in `S` | Largest error in `ST` |
|---|---|---|---|
| Ishigami, 3 inputs, `N = 2000` | `1e-6` (default) | 0.03 | 0.03 |
| The same | `0.001` | 0.09 | 0.23 |
| The same | `0.01` | 0.14 | 0.32 |
| Ishigami plus `x4 * x5` and noise, 8 inputs, `N = 1024` | `1e-6` (default) | 0.13 | 0.13 |
| `x1 * x2`, 15 inputs, `N = 300` | `1e-6` (default) | 0.07 | 0.06 |
| The same, but the data of each input fill 2% of the bounds | `1e-6` (default) | 2e37 | 4e37 |

::: details The data of the table
The samples are `U = numpy.random.default_rng(seed).random((N, D))` for `seed` 0
to 3. Ishigami uses `X = -pi + 2 * pi * U`, with the bounds `(-pi, pi)`. The
noise is standard normal, from `default_rng(100 + seed)`. The product uses the
bounds `(0, 1)`, with `X = U` and `X = 0.5 + 0.02 * (U - 0.5)`.
:::

The error depends on the data in a way that is hard to predict. In the last row,
two of the four samples had errors of 0.2 and 0.002 in `ST`. Fits on other
devices were not measured.

Gradients have the same error, and it can change their sign. An output with a
standard deviation below about 1e-19 gives NaN there, because its variance
underflows in float32. A float64 fit avoids all of this.

An `order=1` fit does not have this problem. In 126 fits with 3 to 25 inputs, the
largest difference in `S` was 0.002.

## The two fit paths

Row batching is exact. The fit accumulates the same Gram matrices and moments,
solves the same regressions, runs the same F-test and reports the same indices
either way. The paths differ only in the order of the sums and in peak memory.

Streaming engages when `batch_size` is an integer below `N`, or when a single
batch would exceed the memory budget (`jaxgsa.config.set_memory_budget`).
`result.streamed` reports which path ran. Read it when a fit takes much longer
than you expect: `True` means the budget engaged.

See [`jaxgsa.pce`](/api/pce) for the equivalent memory estimate there; the two
methods size their single-pass thresholds independently.

## Confidence intervals

Expensive, like PCE's. Every replicate refits the whole expansion: fresh
B-spline bases, a fresh backfitting solve, a fresh F-test. Twenty replicates
cost about twenty fits, an order of magnitude above the row resample of
[`jaxgsa.pawn`](/api/pawn). Hence the `0` default.

The interval measures the sampling variability of `(X, Y)` propagated through
the fit. It does not measure truncation error: every replicate uses the same
basis and the same maximum order, so a systematic misfit sits inside every
interval. `rmse` and `S.sum()` are what report that.

`Sa` cannot be negative, so resampling pushes the draws of a small or zero `Sa`
upwards. `S` and `ST` contain `Sa`, so their draws move in the same way. With
`ci_method="quantile"`, `analyze` therefore shifts the draws of each index so that their
mean equals the estimate, and then takes the quantiles. This removes the upward push. The
lower bound of a small index can be negative.

The shift does not correct the bias of the estimate itself. With few rows, the estimate
of a term without effect is above 0, and its interval can lie above 0 too.
`result.ci.replicates` holds the draws before the shift.

## HDMRResult

Per-term arrays carry a trailing `n_terms` axis; per-parameter arrays carry a
trailing `D` axis.

| Field | Shape | Meaning |
| --- | --- | --- |
| `Sa` | `(..., n_terms)` | Structural variance fraction per term, the part independent of other inputs. |
| `Sb` | `(..., n_terms)` | Correlative contribution per term. Near zero under independence. A non-zero value flags variance shared through input correlation, and it can be negative. |
| `S` | `(..., n_terms)` | `Sa + Sb`, exactly. Measured against the fitted expansion (Li et al. 2010), not against `Y` itself: this is why the identity holds exactly rather than approximately, and it is what `S.sum()` reads for the Eq. (24) reliability check. SALib's `ancova` instead measures against `Y`, which differs by a few percent under correlated inputs. |
| `ST` | `(..., D)` | SCSA total per parameter. See the warning below. |
| `terms` | | Human-readable term labels, e.g. `("x1", "x2", "x1/x2")`. Interaction terms join names with `/`. |
| `select` | `(n_terms,)` | F-test significance count per term, summed over the `T*K` output slices, so the maximum is `T*K`. A low count marks a term the F-test deems insignificant. |
| `rmse` | `()` / `(K,)` / `(T, K)` | In-sample RMSE of the fit per output slice, in the units of `Y`. |
| `cv_rmse` | same | Out-of-sample RMSE. HDMR computes none, so it is always `None`. |
| `explained_variance` | same | `1 - rmse**2 / Var(Y)` per output slice, NaN on a constant slice. Not the same as `S.sum()`, which is `Var(f_hat) / Var(Y)`. |
| `order` | | The expansion order actually used. HDMR cuts the requested `order` down to `D` when `order > D`. |
| `streamed` | | Which fit path ran. |
| `Sa_conf`, `Sb_conf`, `S_conf`, `ST_conf` | leading `(2, ...)` | `None` when `n_bootstrap=0`. |
| `problem`, `invalid`, `ci` | | Problem, non-finite report, interval provenance. |

Three properties reshape the structural (`Sa`) blocks into the conventional
Sobol layouts: `S1` as a `(D,)` vector, `S2` as a symmetric `(D, D)` matrix, and
`S3` as a `(D, D, D)` tensor. They are views on `Sa`, not separate estimates.

Operations:

- `result.predict(X_new, batch_size=None)` evaluates the fitted surrogate.
- `result.shapley(include_correlative=False)` derives Shapley effects. See
  [Shapley effects](/api/shapley).
- `result.to_dataset(time_coords=None)` gives the labeled xarray view.

## ST under correlated inputs

Correlated inputs are supported and a declared `problem.correlation` is welcome.
`Sb` doubles as the correlation diagnostic, and
`result.shapley(include_correlative=True)` folds it into the Shapley allocation.

`ST` is the SCSA total: `ST_i` sums `Sa_u + Sb_u` over every term `u` containing
parameter `i`. That is the convention of
[Li et al. (2010)](https://doi.org/10.1021/jp9096919) Section 2.2.3,
restated as Eq. (8) by Sarazin, Viaud & Cournede (2017), and the same one SALib
and Vrugt's `HDMR_end.m` use. With independent inputs the `Sb` shares vanish and
it reduces to the ordinary Sobol total-order index.

With correlated inputs it does not. It can be negative. It is not bounded in
`[0, 1]`. It does not measure the expected reduction of output variance from
fixing a parameter, so **do not use it as a fixing criterion**: the bias runs
toward "cannot be fixed", and a parameter the model ignores can outrank one with
a negative value. Li et al. reuse the symbol `S_Ti` for two different
quantities, this term-membership sum and the classical conditional-variance
total of their Eq. (4); only the first is computed here.

`ST` is also not comparable with the `ST` of
[`jaxgsa.kucherenko`](/api/kucherenko) or the `S_TU` of
[`jaxgsa.vkoga`](/api/vkoga). Use one of those when you need a genuine
conditional-variance total under dependence.

The `S1` property carries the matching caveat: it is the structural share only,
so under correlation it sits below the Sobol `S1` of the same parameter by
whatever `Sb` holds. The per-term `Sa`, `Sb` and `S` fields keep their ANCOVA
meaning throughout. A correlated problem emits one `JaxgsaWarning` saying all of
this.

## What it refuses

`ValueError` when `X` or `Y` violates the shape contract, when `N` is below the
computable floor above, when `order` is not 1 or 2 (`order=3` is refused), when an explicit `slice_chunk_size < 1` or
`batch_size < 1` is passed, when `on_invalid` is unknown or refuses the sample,
when `n_bootstrap > 0` without a `key`, and when the problem has any categorical
parameter. The B-spline component functions need an orderable axis, which an
unordered level code does not give. Use
[`jaxgsa.optimal_transport`](/api/optimal-transport),
[`jaxgsa.borgonovo`](/api/borgonovo), or [`jaxgsa.pawn`](/api/pawn) instead.

A 2-D `Y` is read as `(N, K)` unless `problem.output_names` has exactly one
entry, in which case the columns are `T` timepoints of that single output.

## Traceable core

`jaxgsa.hdmr.indices(problem, X, Y, *, order=2, max_iter=100, n_intervals=2,
ridge=1e-6, slice_chunk_size=None, batch_size=None)` returns an `HDMRIndices`
named tuple `(Sa, Sb, S, ST)` of bare arrays with none of the checks, so it composes with
`jit`, `vmap` and `jacfwd`. The first three carry the `n_terms` axis, `ST`
carries `D`, and there is no `terms` tuple to label them with.

## References

- **RS-HDMR component fitting with B-splines:** Li, G., Wang, S.-W., & Rabitz, H.
  (2002).
  [Practical Approaches To Construct RS-HDMR Component Functions](https://doi.org/10.1021/jp014567t).
  *Journal of Physical Chemistry A*, 106(37), 8721–8733.
- **ANCOVA structural/correlative split and SCSA totals:** Li, G., Rabitz, H.,
  Yelvington, P. E., Oluwole, O. O., Bacon, F., Kolb, C. E., & Schoendorf, J. (2010).
  [Global Sensitivity Analysis for Systems with Independent and/or Correlated Inputs](https://doi.org/10.1021/jp9096919).
  *Journal of Physical Chemistry A*, 114(19), 6022–6032.

See the [HDMR guide page](/guide/methods/hdmr) and the [API overview](/api/).
