---
description: Measured times of the jaxgsa methods with the JAX and Rust engines, and with SALib.
---

<script setup>
import chart from './benchmarks.svg?raw'
import memory from './benchmarks-memory.svg?raw'
</script>

<style>
.bench-chart { overflow-x: auto; }
.bench-chart svg { min-width: 620px; }
.vp-doc td[style*="right"] { white-space: nowrap; }
</style>

# Benchmarks

This page gives the time of one `analyze` call for every method. It compares JAX,
the default engine, with the experimental [Rust engine](/guide/engines) and with [SALib](https://salib.readthedocs.io/)
where SALib has the method. The numbers apply to one computer. They are not
limits of the package. `dgsm` and `kucherenko` have [a table of their
own](#dgsm-and-kucherenko). The other sections cover the other twelve methods.

## Results

- On average over the example models, a repeat call is 1.2 to 7.4 times as fast
  with Rust as with JAX. A first call is 4 to 146 times as fast, because JAX
  compiles code then and Rust does not.
- Rust is not faster in every case. Joint `optimal_transport` with 4,096
  outputs takes 3.4 s with JAX and 10.3 s with Rust. `efast` with one output and
  8 or 15 inputs takes less than 1.2 ms with both, and JAX is faster.
  `morris` and `pawn` with intervals take the same time in both engines at 4,096
  outputs.
- `dgsm` and `kucherenko` are faster with Rust in all cases of
  [their table](#dgsm-and-kucherenko): 1.2 to 12 times for repeat calls and 7 to 126
  times for first calls.
- Repeat calls with JAX are 2.3 to 48 times as fast as SALib on average, without
  counting the projected PAWN time.
- JAX is slower than SALib in some cases. The first call is slower on average
  for `morris`, `efast` and `hdmr`. For `hdmr` with `order=2` and 15 inputs,
  repeat calls are slower too: 8.5 s against 2.3 s with 20 resamples, and
  605 ms against 282 ms without. Rust takes 598 ms and 72 ms there. With 8 inputs,
  one output and 20 resamples, JAX takes 669 ms and SALib 596 ms.

<div class="bench-chart" v-html="chart" />

The chart shows repeat calls with intervals. The tables below hold the numbers.

## Time per method

Each value is the geometric mean over the [example models](#models). "First call"
is the first call in a new Python process. "Repeat" is the median of the calls
after it. SALib compiles nothing, so its first call and its repeat calls take
about the same time.

### With confidence intervals

| Method | Resamples | JAX, first call | JAX, repeat | Rust, first call | Rust, repeat | SALib |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sobol | 1,000 | 311 ms | 9.89 ms | 4.48 ms | 3.09 ms | 441 ms |
| Morris | 1,000 | 237 ms | 12.4 ms | 5.81 ms | 4.73 ms | 52.7 ms |
| Borgonovo | 100 | 331 ms | 208 ms | 43.8 ms | 44.2 ms | 7.15 s |
| PAWN | 100 | 383 ms | 23.4 ms | 10.3 ms | 8.28 ms | 36.7 s * |
| Rank | 100 | 334 ms | 31.7 ms | 9.83 ms | 8.1 ms | - |
| PCE, order 3 | 100 | 1.35 s | 83.8 ms | 42.1 ms | 37.2 ms | - |
| Shapley, PCE backend | 100 | 1.38 s | 89.7 ms | 48.2 ms | 44.3 ms | - |
| HDMR, order 1 | 100 | 1.01 s | 39.2 ms | 11.8 ms | 9.31 ms | 840 ms |
| HDMR, order 2 | 20 | 2.37 s | 144 ms | 22.8 ms | 19.6 ms | 596 ms |
| Optimal transport, each output | 100 | 651 ms | 160 ms | 31.9 ms | 29.7 ms | - |
| Optimal transport, joint | 20 | 2.67 s | 1.47 s | 591 ms | 600 ms | - |
| Optimal transport, trajectory | 20 | 3.51 s | 2.15 s | 826 ms | 846 ms | - |

\* SALib has no intervals for PAWN. We timed 6 SALib calls and projected them to
the 101 calls that 100 resamples need. Two full runs agreed with the projection
to within 6%.

A dash means that SALib does not have the method. The joint row uses the three
models with more than one output. The trajectory row uses the two models with
time points.

### Without resamples

| Method | JAX, first call | JAX, repeat | Rust, first call | Rust, repeat | SALib |
| --- | ---: | ---: | ---: | ---: | ---: |
| eFAST | 152 ms | 1.59 ms | 2.53 ms | 1.38 ms | 3.62 ms |
| PAWN | 213 ms | 7.24 ms | 3.93 ms | 2.5 ms | 345 ms |
| HDMR, order 1 | 650 ms | 5.98 ms | 4.45 ms | 2.78 ms | 25.2 ms |
| HDMR, order 2 | 1.19 s | 28.1 ms | 9.19 ms | 6.7 ms | 73.2 ms |
| HSIC | 2.09 s | 354 ms | 62.1 ms | 62.9 ms | - |
| VKOGA | 2.36 s | 820 ms | 304 ms | 303 ms | - |

These calls give the indices only. HSIC also runs 50 permutations.

## Time against the number of outputs

Repeat calls for the [Campbell2D model](#models), with 8 inputs. A dash means that
the case was not run, or that it passed the limit of 300 s or 3 GB.

### With confidence intervals {#outputs-with-intervals}

| Method | Engine | 1 output | 10 | 100 | 1,000 | 4,096 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sobol | JAX | 4.21 ms | 17.2 ms | 95.2 ms | 889 ms | 4.33 s |
| Sobol | Rust | 1.45 ms | 4.75 ms | 33.4 ms | 341 ms | 1.41 s |
| Sobol | SALib | 212 ms | 853 ms | 8.22 s | 75.7 s | - |
| Morris | JAX | 7.02 ms | 11.6 ms | 52.2 ms | 319 ms | 1.24 s |
| Morris | Rust | 1.97 ms | 5.1 ms | 28.3 ms | 282 ms | 1.31 s |
| Morris | SALib | 17.4 ms | 62.3 ms | 571 ms | 5.36 s | 21.6 s |
| Borgonovo | JAX | 138 ms | 343 ms | 1.91 s | 17.4 s | 71.9 s |
| Borgonovo | Rust | 23 ms | 117 ms | 631 ms | 6.18 s | 25.2 s |
| Borgonovo | SALib | 4.14 s | 13 s | 121 s | - | - |
| PAWN | JAX | 15.9 ms | 24 ms | 114 ms | 1 s | 4.09 s |
| PAWN | Rust | 3.28 ms | 12.1 ms | 98.9 ms | 972 ms | 4.08 s |
| PAWN | SALib | 17.6 s * | 56.1 s * | 515 s * | - | - |
| Rank | JAX | 21 ms | 28 ms | 111 ms | 966 ms | 3.76 s |
| Rank | Rust | 3.69 ms | 10.4 ms | 74.3 ms | 719 ms | 3.04 s |
| PCE, order 3 | JAX | 268 ms | 270 ms | 421 ms | 1.85 s | 7.36 s |
| PCE, order 3 | Rust | 76.6 ms | 82.4 ms | 138 ms | 664 ms | 3.47 s |
| Shapley, PCE backend | JAX | 253 ms | 251 ms | 404 ms | 1.81 s | 7.92 s |
| Shapley, PCE backend | Rust | 92 ms | 99.5 ms | 161 ms | 707 ms | 3.74 s |
| HDMR, order 1 | JAX | 21.3 ms | 34.8 ms | 177 ms | 1.55 s | 6.31 s |
| HDMR, order 1 | Rust | 7.55 ms | 10.8 ms | 33 ms | 284 ms | 1.17 s |
| HDMR, order 1 | SALib | 508 ms | 1.68 s | - | - | - |
| HDMR, order 2 | JAX | 669 ms | 697 ms | 841 ms | 2.36 s | - |
| HDMR, order 2 | Rust | 46.1 ms | 49.4 ms | 74.2 ms | 337 ms | - |
| HDMR, order 2 | SALib | 596 ms | 2.08 s | - | - | - |
| Optimal transport, each output | JAX | 66.3 ms | 286 ms | 2.46 s | 23.8 s | 118 s |
| Optimal transport, each output | Rust | 12.6 ms | 38.2 ms | 286 ms | 2.76 s | 11.3 s |
| Optimal transport, joint | JAX | - | 2.91 s | 3.12 s | 3.14 s | 3.41 s |
| Optimal transport, joint | Rust | - | 1.25 s | 1.43 s | 2.91 s | 10.3 s |

\* Projected from 6 calls to 101, as above.

In these tables, a first call with JAX takes 0.1 s to 2.2 s longer, for the
compilation. With Rust it takes about as long as a repeat call.

### Without resamples {#outputs-without-resamples}

| Method | Engine | 1 output | 10 | 100 | 1,000 | 4,096 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| eFAST | JAX | 0.62 ms | 3.01 ms | 22.7 ms | 191 ms | - |
| eFAST | Rust | 0.79 ms | 1.82 ms | 12.9 ms | 134 ms | - |
| eFAST | SALib | 1.92 ms | 6.66 ms | 61.1 ms | 586 ms | - |
| PAWN | JAX | 2.1 ms | 11.9 ms | 81 ms | 621 ms | 2.4 s |
| PAWN | Rust | 1.23 ms | 2.25 ms | 11.3 ms | 103 ms | 473 ms |
| PAWN | SALib | 162 ms | 525 ms | 4.75 s | - | - |
| HDMR, order 1 | JAX | 3.71 ms | 5.51 ms | 16.5 ms | 110 ms | 526 ms |
| HDMR, order 1 | Rust | 2.23 ms | 2.73 ms | 5.24 ms | 29.5 ms | 130 ms |
| HDMR, order 1 | SALib | 14.6 ms | 47.1 ms | 420 ms | - | - |
| HDMR, order 2 | JAX | 71.2 ms | 76.9 ms | 118 ms | 543 ms | - |
| HDMR, order 2 | Rust | 11 ms | 12.2 ms | 17.4 ms | 71 ms | - |
| HDMR, order 2 | SALib | 76.9 ms | 276 ms | 2.52 s | - | - |
| HSIC | JAX | 139 ms | 458 ms | - | - | - |
| HSIC | Rust | 30.5 ms | 75.7 ms | - | - | - |
| VKOGA | JAX | 797 ms | 928 ms | - | - | - |
| VKOGA | Rust | 318 ms | 388 ms | - | - | - |

## Memory

<div class="bench-chart" v-html="memory" />

The chart and the table show the highest memory use of the whole Python process
during the calls of the size tables, with intervals. `efast`, `hsic` and `vkoga` have
no intervals. Python, the libraries and the data use about 0.3 GB before the call,
and up to 1.1 GB with many outputs.

| Method | JAX, 1 output | Rust, 1 output | JAX, 1,000 | Rust, 1,000 | JAX, 4,096 | Rust, 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sobol | 375 MB | 292 MB | 1.7 GB | 571 MB | 2.0 GB | 946 MB |
| Morris | 347 MB | 292 MB | 991 MB | 744 MB | 1.9 GB | 2.1 GB |
| eFAST | 321 MB | 300 MB | 1.6 GB | 1.1 GB | - | - |
| Borgonovo | 327 MB | 314 MB | 677 MB | 536 MB | 1.1 GB | 1.1 GB |
| PAWN | 360 MB | 288 MB | 469 MB | 411 MB | 756 MB | 751 MB |
| Rank | 366 MB | 289 MB | 556 MB | 448 MB | 1.1 GB | 887 MB |
| PCE, order 3 | 506 MB | 329 MB | 774 MB | 533 MB | 1.7 GB | 1.3 GB |
| Shapley, PCE backend | 494 MB | 321 MB | 847 MB | 512 MB | 2.5 GB | 1.2 GB |
| HDMR, order 1 | 428 MB | 292 MB | 1.5 GB | 441 MB | 2.2 GB | 911 MB |
| HDMR, order 2 | 733 MB | 339 MB | 2.5 GB | 649 MB | - | - |
| HSIC | 595 MB | 307 MB | - | - | - | - |
| VKOGA | 665 MB | 416 MB | - | - | - | - |
| Optimal transport, each output | 386 MB | 307 MB | 1.3 GB | 632 MB | 1.7 GB | 1.3 GB |
| Optimal transport, joint | - | - | 726 MB | 343 MB | 976 MB | 541 MB |

- With 1,000 outputs, Rust uses less memory than JAX for every method in the chart.
- With 4,096 outputs, `morris` uses 2.1 GB with Rust and 1.9 GB with JAX.
  `borgonovo` and `pawn` use about the same with both.
- All calls used the default [memory budget](/guide/configuration#memory-budget) of
  2 GiB. It limits the temporary arrays, not the whole process.

A dash means that the case does not apply, was not run, or passed the limit of 300 s
or 3 GB. The values are the higher of two rounds.

## What was measured

| Component | Value |
| --- | --- |
| Date | 26 and 27 December 2026. VKOGA: 28 December, after it was made faster |
| Computer | MacBook Pro, Apple M1 Pro, 8 CPU cores, 16 GB memory, on mains power |
| Operating system | macOS 15.6.1, arm64 |
| Python | 3.12.13 |
| Libraries | JAX 0.11.2 on the CPU, NumPy 2.5.3, SciPy 1.18.1, SALib 1.6.0 |
| Precision | float64 |
| Threads | 4 for each engine. SALib: 1 process, or 4 processes with one output each |
| Isolation | A new process for each case. JAX starts without compiled code on disk |
| Repeats | The faster of two rounds. For 21 of the 450 timings only one round counts, because other programs disturbed the other |

The time covers `analyze` only. Sampling, model runs and imports are outside it.
Each call waits until all results are ready.

### Rows and settings

- `sobol`: a design with second-order indices and 4,096 to 5,120 runs.
- `morris`: up to 4,096 runs in trajectories of $D + 1$ runs.
- `efast`: 4,097 runs per input.
- `hsic`: 2,048 rows. `vkoga` and the joint and trajectory modes of
  `optimal_transport`: 1,024 rows.
- The other methods: 4,096 rows.
- `pawn` uses 10 classes. All other settings are the defaults, except those that
  the tables name.

### What SALib computed

- SALib analyses one output per call. We called it once per output, with one
  process and with four. The tables show the faster of the two. With one output,
  only one process applies.
- `sobol` and `morris` read the same runs as jaxgsa and make 1,000 resamples.
- `efast` reads the same curves. The time leaves out SALib's intervals, because
  jaxgsa has none for this method.
- `borgonovo` makes 100 resamples, with the same number of classes and a density
  grid of 100 points.
- `pawn` uses 10 classes.
- `hdmr` with intervals uses SALib's own scheme. It makes the same number of fits
  as jaxgsa, but each fit reads half of the rows. Without intervals, both make
  one fit on all rows.

### Models

| Model | Inputs | Outputs |
| --- | ---: | ---: |
| Ishigami | 3 | 1 |
| Reactor of jaxgsa studio | 4 | 2 |
| [Batch reactor](/examples/batch_reactor) | 3 | 40 time points |
| [Damped oscillator](/examples/multi-output) | 4 | 2 at 40 time points |
| Oakley and O'Hagan | 15 | 1 |
| Campbell2D, [Marrel et al. (2011)](https://arxiv.org/abs/0911.1189) | 8 | A map of 64 × 64 = 4,096 points |

The first five are the example models of the averages. The size tables use evenly
spaced points of the Campbell2D map.

## Version 1.4 against 1.3.1

This table shows how many times as fast version 1.4.0 is with the JAX engine, for
calls with intervals. The values are geometric means over the five example models.

| Method | First call | Repeat call |
| --- | ---: | ---: |
| `sobol` | 2.9 | 1.5 |
| `morris` | 2.9 | 2.7 |
| `pce` | 1.9 | 5.1 |
| `shapley` | 1.7 | 4.6 |
| `hdmr`, order 1 | 2.0 | 4.7 |
| `hdmr`, order 2 <sup>1</sup> | 2.0 | 3.4 |
| `pawn` | 4.0 | 15 |
| `rank` | 2.0 | 8.3 |
| `borgonovo` | 12 | 11 |
| `optimal_transport`, univariate | 1.5 | 1.9 |
| `optimal_transport`, multivariate <sup>2</sup> | more than 79 | more than 142 |

<sup>1</sup> Four models. With 15 inputs and 200 resamples, both versions took more
than 200 s. With 20 resamples, version 1.4.0 takes 10 s for the first call and 8.5 s
for a repeat call.

<sup>2</sup> The three models with more than one output. 1.3.1 was stopped at 200 s,
so the values are lower bounds.

We measured this table on 25 December 2026 on the same computer, with 4 threads,
float64 and 200 resamples (20 for multivariate `optimal_transport`). The values are
medians of two rounds. Both versions ran with JAX 0.12.2 on Python 3.13.

## DGSM and Kucherenko

Each value is one `analyze` call with 8 inputs and 4,096 base rows. That is 4,096
model runs for `dgsm`, and 69,632 for `kucherenko`. `dgsm` gets the derivatives as
an array, so their calculation is not in the time.

| Method | Outputs | Resamples | JAX, first call | JAX, repeat | Rust, first call | Rust, repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dgsm` | 1 | 0 | 462 ms | 1.64 ms | 4.87 ms | 0.45 ms |
| `dgsm` | 1 | 200 | 971 ms | 8.17 ms | 7.71 ms | 2.96 ms |
| `dgsm` | 100 | 0 | 620 ms | 10.4 ms | 7.1 ms | 2.2 ms |
| `dgsm` | 100 | 200 | 1.3 s | 36.6 ms | 24 ms | 19.2 ms |
| `dgsm` | 1,000 | 0 | 656 ms | 98.3 ms | 35.9 ms | 18.4 ms |
| `dgsm` | 1,000 | 200 | 1.42 s | 271 ms | 156 ms | 142 ms |
| `kucherenko` | 1 | 0 | 46.8 ms | 0.74 ms | 1.18 ms | 0.64 ms |
| `kucherenko` | 1 | 200 | 140 ms | 9.03 ms | 4.02 ms | 3.32 ms |
| `kucherenko` | 100 | 0 | 75.9 ms | 17.6 ms | 3.76 ms | 2.91 ms |
| `kucherenko` | 100 | 200 | 235 ms | 92 ms | 25 ms | 24.9 ms |
| `kucherenko` | 1,000 | 0 | 242 ms | 155 ms | 35.6 ms | 24.8 ms |
| `kucherenko` | 1,000 | 200 | 2.32 s | 2.15 s | 185 ms | 177 ms |

The test function is the sine of a weighted sum of the inputs, with other weights
for each output. The estimates of `kucherenko` with `engine="jax"` run in NumPy, and
JAX draws the resamples. The computer and the settings are those of
[What was measured](#what-was-measured), on 27 December 2026. The two rounds differed
by at most 8%. We did not time SALib here.

## What the numbers do not show

- For an expensive model, the model runs can take most of the time of a study.
- The times do not rank the methods. The methods measure different things.
- The tables do not vary the number of rows or inputs one at a time. The time of
  `hsic` and `vkoga` grows quickly with the rows, and that of `hdmr` with `order=2`
  grows quickly with the inputs.
- A fast fit is not a good fit. Check the fit of PCE, HDMR, Shapley and VKOGA.
- All runs used a CPU. There are no GPU or TPU timings.

[Scaling to large problems](/guide/scale) explains what makes a study slow or
large. The test models of the package are listed under
[Benchmark functions](/api/#benchmarks).
