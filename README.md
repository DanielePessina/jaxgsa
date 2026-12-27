# jaxgsa

**Global sensitivity analysis for Python**

[![PyPI](https://img.shields.io/pypi/v/jaxgsa)](https://pypi.org/project/jaxgsa/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22099117.svg)](https://doi.org/10.5281/zenodo.22099117)
[![CI](https://github.com/DanielePessina/jaxgsa/actions/workflows/ci.yml/badge.svg)](https://github.com/DanielePessina/jaxgsa/actions/workflows/ci.yml)
[![Documentation](https://img.shields.io/badge/docs-online-blue)](https://danielepessina.github.io/jaxgsa/)
[![jaxgsa studio](https://img.shields.io/badge/jaxgsa-studio-16a6c7)](https://danielepessina.github.io/jaxgsa/studio/)
[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-blue.svg)](https://github.com/DanielePessina/jaxgsa/blob/master/LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org)

jaxgsa finds which inputs of a model cause the variation in its outputs. You
describe the inputs, run your model at sample points, and jaxgsa estimates the
effect of each input.

jaxgsa does not run your model. It gives you a NumPy array of input values and
takes an array of outputs, one row per run. So the model can be Python code, a
simulator in another language, or data that you already have.

## Why jaxgsa

- **Fourteen methods behind one interface.** Variance-based, screening,
  distribution-based, kernel and surrogate methods share the same `Problem`
  and the same kind of result.
- **Many outputs in one call.** Pass a time series or several outputs as one
  array. You need no loop over the outputs.
- **A fast compiled engine.** With `engine="rust"`, twelve methods run as
  compiled code on the CPU. On an Apple M1 Pro, Sobol analysis of 4,608 model
  runs with 1,000 outputs and 1,000 bootstrap resamples takes 0.34 s. The
  default engine takes 1.2 s for the first call and 0.89 s for the next ones
  ([benchmarks](https://danielepessina.github.io/jaxgsa/guide/benchmarks)).
- **A studio in the browser.**
  [jaxgsa studio](https://danielepessina.github.io/jaxgsa/studio/) analyses a
  table without an installation.
- **Derivatives and GPUs.** The default engine is
  [JAX](https://docs.jax.dev/), a library for numerical computing. With it you
  can differentiate the indices and run on a GPU or a TPU. You do not need to
  know JAX to use jaxgsa.

## Install

```bash
uv add jaxgsa
```

Python 3.12 or newer is required. If you do not use uv, install with
`pip install jaxgsa`.

## First analysis

This example uses the Ishigami test model, whose sensitivity indices are
known. Save it as `first_analysis.py` and run `uv run first_analysis.py`:

```python
import jaxgsa
from jaxgsa.benchmarks.ishigami import PROBLEM, evaluate

# Draw the structured input values Sobol analysis needs.
design = jaxgsa.sobol.sample(PROBLEM, n_samples=4096, seed=42, verbose=False)

# In your work, run your own model here. design.samples is a NumPy array with
# one row per run and one column per input.
Y = evaluate(design.samples)

result = jaxgsa.sobol.analyze(design, Y, verbose=False)
print("S1:", result.S1)
print("ST:", result.ST)
```

`S1` estimates how much output variation an input explains on its own.
`ST` also counts its interactions with other inputs. Here `x3` has `S1` near
zero but `ST` around 0.24: it matters through an interaction with `x1`. The
[getting-started tutorial](https://danielepessina.github.io/jaxgsa/guide/getting-started)
explains each step, and how to check the uncertainty of the estimates.

## Capabilities

| Capability | Methods | Example |
| --- | --- | --- |
| Generate a sampling design | `sobol`, `efast`, `morris`, `kucherenko` | [Basic example](https://danielepessina.github.io/jaxgsa/examples/basic) |
| Analyse existing `X`, `Y` with no special design | `borgonovo`, `hdmr`, `hsic`, `optimal_transport`, `pawn`, `pce`, `rank`, `shapley`, `vkoga` | [Existing data](https://danielepessina.github.io/jaxgsa/guide/existing-data) |
| Drop failed or NaN model runs (`on_invalid="drop"`) | every method except `efast` | [Failed runs](https://danielepessina.github.io/jaxgsa/guide/failed-runs) |
| Many outputs, or an output over time, in one call | every method | [Multi-output example](https://danielepessina.github.io/jaxgsa/examples/multi-output) |
| Correlated inputs | `borgonovo`, `hdmr`, `hsic`, `kucherenko`, `optimal_transport`, `pawn`, `rank`, `vkoga`, `shapley` with `backend="hdmr"` | [Dependent inputs](https://danielepessina.github.io/jaxgsa/guide/dependent-inputs) |
| Categorical inputs | `borgonovo`, `optimal_transport`, `pawn`, `sobol` | [Categorical example](https://danielepessina.github.io/jaxgsa/examples/categorical-inputs) |
| Lognormal, Weibull, triangular and beta inputs | every method except `dgsm`; `efast`, `hdmr` and `shapley` with `backend="hdmr"` take triangular and beta only | [Non-uniform inputs](https://danielepessina.github.io/jaxgsa/examples/non-uniform-inputs#lognormal-weibull-triangular-and-beta-inputs) |
| Derivatives of an index | the `indices` function of every method except `kucherenko` and `vkoga`; the limits differ by method | [Differentiation guide](https://danielepessina.github.io/jaxgsa/guide/differentiation) |
| Bootstrap confidence intervals (`n_bootstrap`) | every method except `efast` and `hsic` (HSIC reports permutation p-values) | [Bootstrap example](https://danielepessina.github.io/jaxgsa/examples/bootstrap) |
| Outputs with different time grids | every method except `dgsm` | [Irregular outputs](https://danielepessina.github.io/jaxgsa/examples/irregular-outputs) |
| Compiled engine (`engine="rust"`, experimental) | every method except `dgsm` and `kucherenko` | [Compiled engine](https://danielepessina.github.io/jaxgsa/guide/engines) |

The [methods guide](https://danielepessina.github.io/jaxgsa/guide/methods)
describes what each method measures and what it assumes. The
[API reference](https://danielepessina.github.io/jaxgsa/api/) gives signatures
and result fields.

`dgsm` also needs the derivatives of the model. It is the only method that can
call your model: it computes the derivatives if the model is written in JAX. Otherwise you pass them as an array.

The Rust engine comes with jaxgsa on macOS (Apple silicon), Linux (x86-64 and
arm64) and Windows (x86-64). It is experimental: its keyword can still change.
JAX stays the default. See the
[engine guide](https://danielepessina.github.io/jaxgsa/guide/engines).

## jaxgsa studio

[jaxgsa studio](https://danielepessina.github.io/jaxgsa/studio/) runs eight of
the methods in the browser. You open a table of inputs and outputs, load an
example, or generate a sampling design for your own model. The studio shows the
indices with 95% intervals (eFAST has none) and exports them. Your data stay on
your computer.

## Use with a coding agent

An [agent skill](https://github.com/DanielePessina/jaxgsa/blob/master/skills/jaxgsa/SKILL.md) tells a coding agent how to use the API
and the limits of each method. Install it with the
[skills](https://github.com/vercel-labs/skills) CLI:

```bash
npx skills add DanielePessina/jaxgsa --skill jaxgsa
```

## Develop

```bash
git clone https://github.com/DanielePessina/jaxgsa.git
cd jaxgsa
uv sync --extra dev
uv run pytest
```

See [CONTRIBUTING.md](https://github.com/DanielePessina/jaxgsa/blob/master/CONTRIBUTING.md).

## Cite jaxgsa

For research, please cite jaxgsa and the primary paper for each sensitivity
method (see the
[methods guide](https://danielepessina.github.io/jaxgsa/guide/methods)).
For the software citation, use the general DOI
[10.5281/zenodo.22099117](https://doi.org/10.5281/zenodo.22099117), which
covers all versions:

```bibtex
@software{pessina2026jaxgsa,
  author    = {Pessina, Daniele and Papathanasiou, Maria M.},
  title     = {jaxgsa: Global Sensitivity Analysis in JAX},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22099117},
  url       = {https://doi.org/10.5281/zenodo.22099117}
}
```

Or as a text citation:

> Daniele Pessina and Maria M. Papathanasiou (2026). *jaxgsa: Global
> Sensitivity Analysis in JAX*. Zenodo.
> https://doi.org/10.5281/zenodo.22099117

To cite a specific release, use its version DOI instead. The
[Zenodo record](https://doi.org/10.5281/zenodo.22099117) lists the DOI of
each release. See [CITATION.cff](https://github.com/DanielePessina/jaxgsa/blob/master/CITATION.cff) for machine-readable citation
metadata.

## Acknowledgements

jaxgsa is designed, written and maintained by Daniele Pessina, as part of his
work in the [Papathanasiou Lab](https://www.papathanlab.com/) (Life Science
and Process Systems Engineering Lab, Imperial College London;
[GitHub](https://github.com/papathanlab)). The lab supported and funded its
development.

<a href="https://www.papathanlab.com/"><img src="https://danielepessina.github.io/jaxgsa/logos/papathanlab.svg" alt="Life Science and Process Systems Engineering Lab" height="48"></a>

## License

BSD-3-Clause. See [LICENSE](https://github.com/DanielePessina/jaxgsa/blob/master/LICENSE).
