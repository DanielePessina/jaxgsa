---
layout: home

hero:
  name: jaxgsa
  text: Global sensitivity analysis for Python
  tagline: Find which inputs of your model cause the variation in its outputs. Your model can be any code that you can run at given input values.
  actions:
    - theme: brand
      text: Get started
      link: /guide/getting-started
    - theme: alt
      text: Compare the methods
      link: /guide/methods
    - theme: alt
      text: API reference
      link: /api/
    - theme: alt
      text: jaxgsa studio
      link: https://danielepessina.github.io/jaxgsa/studio/
features:
  - title: Fourteen methods, one interface
    details: Variance-based, screening, distribution-based and surrogate methods share the same problem definition and the same kind of result.
    link: /guide/methods
  - title: Many outputs in one call
    details: Analyse several outputs or a time series as one array. The outputs can have different time grids.
    link: /examples/multi-output
  - title: A fast compiled engine
    details: Twelve methods can run as compiled Rust code on the CPU, with one keyword. This engine is experimental.
    link: /guide/engines
  - title: A studio in the browser
    details: jaxgsa studio analyses a table of inputs and outputs. You install nothing, and your data stay on your computer.
    link: https://danielepessina.github.io/jaxgsa/studio/
  - title: Data that you already have
    details: Nine methods need only the inputs and outputs that you have. Four others design the model runs for you.
    link: /guide/existing-data
  - title: Derivatives and GPUs
    details: The default engine is JAX. With it you can differentiate the indices, and run on a GPU or a TPU.
    link: /guide/differentiation
---

## Install

```bash
uv add jaxgsa        # or: pip install jaxgsa
```

jaxgsa needs Python 3.12 or newer.

## How it works

1. You describe the inputs: a range or a distribution for each one.
2. jaxgsa gives you a NumPy array of input values. You can also use values that
   you already have.
3. You run your model for each row and put the outputs in an array. jaxgsa does
   not call your model, so the model can be Python code, a simulator in another
   language or a laboratory experiment.
4. jaxgsa calculates how much each input matters.

[Getting started](/guide/getting-started) does these steps with a small model.
[Concepts](/guide/concepts) explains what the numbers mean.

You do not need to know JAX, the numerical library that jaxgsa uses. One method,
[DGSM](/api/dgsm), needs derivatives of the model. It calls a model written in
JAX to get them, or takes them from an array that you supply.

## Use with a coding agent

A skill tells a coding agent (Claude Code, Codex, Cursor and others) how to use
jaxgsa:

```bash
npx skills add DanielePessina/jaxgsa --skill jaxgsa
```

## Please cite

If you use jaxgsa in research, please cite it and the paper of each method that
you use. For the software, use the general DOI
[10.5281/zenodo.22099117](https://doi.org/10.5281/zenodo.22099117), which
covers all versions:

```bibtex
@software{pessina2026jaxgsa,
  author    = {Pessina, Daniele and Papathanasiou, Maria M.},
  title     = {jaxgsa: Global Sensitivity Analysis in JAX},
  year      = {2026},
  doi       = {10.5281/zenodo.22099117},
  publisher = {Zenodo},
  url       = {https://doi.org/10.5281/zenodo.22099117}
}
```

For reproducible work, cite the version that you ran. Each release has its own
DOI on the [Zenodo record](https://doi.org/10.5281/zenodo.22099117).

## Acknowledgements

jaxgsa is designed, written and maintained by Daniele Pessina, as part of his
work in the [Papathanasiou Lab](https://www.papathanlab.com/) (Life Science
and Process Systems Engineering Lab, Imperial College London). The lab
supported and funded its development. The Sobol workflow follows
[SALib](https://salib.readthedocs.io/).

<a href="https://www.papathanlab.com/"><img src="/logos/papathanlab.svg" alt="Life Science and Process Systems Engineering Lab" style="height: 48px"></a>
