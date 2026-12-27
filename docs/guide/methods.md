# Methods

jaxgsa has fourteen analysis methods. They measure different things, so their
values are not on one scale. This page lists what each method measures, what
data it needs, and what it supports. [Concepts](/guide/concepts) explains the
quantities.

## What each method measures

"Own design" means that jaxgsa generates the input rows with `sample()`, and
you run the model at those rows. The other methods read any inputs `X` and
outputs `Y`. Each name links to a guide page with a worked example.

| Method | Question and result | Data | Limits |
| --- | --- | --- | --- |
| [Sobol'](/guide/methods/sobol) | How much variance comes from each input, alone and with interactions? $S_1$, $S_T$, optional $S_2$ | Own design | Independent inputs only. |
| [eFAST](/guide/methods/efast) | How much variance is due to each input? $S_1$, $S_T$ | Own design | Independent inputs only. The design grows quickly with the number of inputs. |
| [Morris](/guide/methods/morris) | How much does the output change when one input moves? $\mu^*$, $\sigma$ | Own design | Screening statistics, not shares of variance. |
| [Kucherenko](/guide/methods/kucherenko) | What are the conditional variance effects of dependent inputs? $S_1$, $S_T$, and with `subsets="all"` exact Shapley effects and PME | Own design | The meaning differs from Sobol' indices of independent inputs. The `"all"` design needs $N\,2^D$ runs and $D \le 12$. |
| [PCE](/guide/methods/pce) | What are the variance indices of a fitted polynomial? $S_1$, $S_T$, $S_2$ | Existing `X`, `Y` | Depends on the fit. The number of terms grows with the inputs and the order. |
| [HDMR](/guide/methods/hdmr) | Which fitted component contributes, also under dependence? ANCOVA terms | Existing `X`, `Y` | Depends on the fit. Order 2 at most. |
| [VKOGA](/guide/methods/vkoga) | How do correlated and uncorrelated effects differ? Five variance quantities | Existing `X`, `Y` | Depends on a kernel surrogate. |
| [Shapley](/guide/methods/shapley) | What is one share of the variance per input? Shapley effects | Existing `X`, `Y` | Interactions are shared, not reported separately. Depends on the fit. |
| [DGSM](/guide/methods/dgsm) | What bounds on $S_T$ follow from the derivatives of the model? | Existing `X`, and a JAX model or an array of derivatives | The bounds can be loose. |
| [PAWN](/guide/methods/pawn) | How much does an input change the output distribution? KS distance | Existing `X`, `Y` | Depends on the number of classes. |
| [Rank](/guide/methods/rank) | How much variance does each input explain alone? $S_1$ from ranks | Existing `X`, `Y` | First order only. Many tied inputs bias it. |
| [Borgonovo delta](/guide/methods/borgonovo) | How much does an input change the output density? $\delta$ | Existing `X`, `Y` | The density estimate needs enough data. |
| [Optimal transport](/guide/methods/optimal-transport) | How far does the output distribution move? Transport distance | Existing `X`, `Y` | The joint modes cost more than the other distribution measures. |
| [HSIC](/guide/methods/hsic) | Are an input and the output statistically dependent? Kernel dependence and p-values | Existing `X`, `Y` | The cost grows with the square of the number of rows. |

The API page of each method lists its assumptions, its options and its
references. When you report an analysis, cite the method and the estimator. For
Sobol', see the
[estimator-specific citation table](/api/sobol#choosing-an-estimator).

[Scaling to large problems](/guide/scale#model-runs) gives the number of model
runs that each design needs.

## Method capabilities

This is the compatibility reference for input types and confidence intervals.
A cross means the method refuses that input type.

| Method | Reports | Own design | Correlated | Categorical | Lognormal, Weibull, triangular, beta | Bootstrap CI |
|---|---|:--:|:--:|:--:|:--:|---|
| [`borgonovo`](/api/borgonovo) | $\delta$, $S_1$ | ✗ | ✓ § | ✓ | ✓ | `n_bootstrap` |
| [`dgsm`](/api/dgsm) | bounds on $S_T$ | ✗ | ✗ | ✗ | ✗ | `n_bootstrap` |
| [`efast`](/api/efast) | $S_1$, $S_T$ | ✓ | ✗ | ✗ | triangular, beta ¶ | — |
| [`hdmr`](/api/hdmr) | $S_a$ / $S_b$ / $S$ per term, surrogate | ✗ | ✓ † | ✗ | triangular, beta ¶ | `n_bootstrap` |
| [`hsic`](/api/hsic) | dependence measure | ✗ | ✓ § | ✗ | ✓ | — |
| [`kucherenko`](/api/kucherenko) | $S_1$, $S_T$ under dependence; Shapley and PME with `subsets="all"` | ✓ | ✓ | ✗ | ✓ | `n_bootstrap` |
| [`morris`](/api/morris) | $\mu^*$, $\sigma$ | ✓ | ✗ | ✗ | ✓ | `n_bootstrap` |
| [`optimal_transport`](/api/optimal-transport) | $W_2^2$ index, advective + diffusive | ✗ | ✓ § | ✓ | ✓ | `n_bootstrap` |
| [`pawn`](/api/pawn) | KS distance | ✗ | ✓ § | ✓ | ✓ | `n_bootstrap` |
| [`pce`](/api/pce) | $S_1$, $S_2$, $S_T$, surrogate | ✗ | ✗ | ✗ | ✓ ‖ | `n_bootstrap` |
| [`rank`](/api/rank) | $S_1$ by rank statistics | ✗ | ✓ § | ✗ | ✓ | `n_bootstrap` |
| [`shapley`](/api/shapley) | allocation summing to 1 | ✗ | ✗ ‡ | ✗ | ✓ ‖ | `n_bootstrap` |
| [`sobol`](/api/sobol) | $S_1$, $S_2$, $S_T$ | ✓ | ✗ | ✓ | ✓ | `n_bootstrap` |
| [`vkoga`](/api/vkoga) | $S_{TC}$, $S_{TU}$, $S_U$, $S_C$, $S_{IU}$, surrogate | ✗ | ✓ | ✗ | ✓ | `n_bootstrap` |

† HDMR accepts dependent inputs through its ANCOVA decomposition. Its $S_T$
is not a classical total-effect index under dependence.

‡ The default PCE-backed Shapley analysis refuses dependent inputs. The HDMR
backend accepts them, and `include_correlative=True` includes the ANCOVA
correlative contribution in the allocation.

§ These measures include correlation-borne influence. A parameter may score
above zero because it is correlated with a parameter used by the model.

¶ eFAST and HDMR accept triangular and beta inputs. They refuse lognormal and
Weibull inputs: a long upper tail biases $S_1$ low, and more samples do not
remove the bias. DGSM refuses all four families, because it has no Poincare
constant for them.

‖ PCE, and Shapley with its default PCE backend, map these inputs through
their CDF onto Legendre polynomials. This is correct but converges slower
than a basis matched to the distribution. Shapley with `backend="hdmr"`
refuses lognormal and Weibull inputs, as HDMR does.

All methods support scalar, multi-output, and time-series outputs. Twelve
methods offer bootstrap confidence intervals through `n_bootstrap`; eFAST has
no row-bootstrap interval, while HSIC reports permutation p-values. The
[API overview](/api/#confidence-intervals) describes the intervals.

### More on inputs and outputs

- [Dependent inputs](/guide/dependent-inputs) explains the quantities that the
  methods report when inputs are correlated.
- [Categorical inputs](/examples/categorical-inputs) shows unordered categories.
- [Non-uniform inputs](/examples/non-uniform-inputs) shows the other
  distributions.
- [Irregular output grids](/examples/irregular-outputs) shows outputs with
  different time grids. All methods except DGSM accept them.
- [Differentiation](/guide/differentiation) shows which methods can be
  differentiated.
