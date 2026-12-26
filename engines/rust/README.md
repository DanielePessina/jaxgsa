# The compiled engine of jaxgsa, in Rust

This folder is a port of the Blood kernels of `engine="blood"` to Rust. It exports the same C ABI
(`gsa_*` and `gsa32_*` plus `blood_last_trap_code`), so the Python and TypeScript glue stays the
same.

Status: all kernels of the Blood engine are ported (branch `feat/rust-engine`):

- Sobol: `scan`, `rows`, `seeds`, `intervals`, `point`, `bootstrap`, `draws`.
- PCE: `basis`, `pce`, `pce_fit` (which also brings Shapley through PCE).
- HDMR: `hdmr_basis`, `hdmr`, `hdmr_fit` (which also brings Shapley through HDMR).
- Morris: `morris`.
- Borgonovo: `borgonovo`.
- PAWN: `pawn`.
- Rank: `rank`.
- eFAST: `efast`.
- HSIC: `hsic` and `near_ties`.
- VKOGA: `vkoga_cv`, `vkoga_fit` and `vkoga_eval`.
- Optimal transport: `ot` and `ot1d`.
- Shared: `classes` and `bins`.

## Build and test

Needs Rust (rustup) and the Python environment of jaxgsa.

```sh
uv run --script engines/rust/build.py                 # library into src/jaxgsa/_engines/blood
uv run pytest tests/test_sobol_blood.py tests/test_blood_draws.py -k "sobol or shared"
uv run pytest engines/blood/tests/test_shared.py engines/blood/tests/test_against_jaxgsa.py
```

## Platforms

| Target | BLAS | Oldest processor |
|---|---|---|
| macOS arm64 | Accelerate, part of macOS | Every Apple silicon Mac |
| `x86_64-unknown-linux-gnu` | `libscipy_openblas.so` | Haswell or Zen: AVX2, FMA, F16C, BMI1, BMI2 |
| `aarch64-unknown-linux-gnu` | `libscipy_openblas.so` | Armv8.2 with dot product and LSE atomics |
| `x86_64-pc-windows-msvc` | `scipy_openblas.dll` | Haswell or Zen, as on Linux |

On Windows, `build.py` expects the MSVC Rust toolchain (`x86_64-pc-windows-msvc`). On Linux and
Windows, `build.py` gets OpenBLAS from the `scipy-openblas32` wheel, pinned by its hash. It copies the shared library next to the engine, which needs it there at run time, and the
licence to `licenses/`. On Windows, the import library for the linker goes to `target/openblas`.
To run `cargo build` directly, set `JAXGSA_OPENBLAS_DIR` to the folder of the file to link.

An older processor gets an `ImportError` that names the missing features. On Linux the loader
reads `/proc/cpuinfo` before it loads the library. On Windows it loads the library and calls
`jaxgsa_cpu_features` before any kernel.

`.github/workflows/rust-engine.yml` builds and tests all four.

## Layout

| File | Contents |
|---|---|
| `src/real.rs` | The scalar trait (`f32`/`f64`), with the constants each precision uses |
| `src/blas.rs` | The BLAS and LAPACK calls: Accelerate on macOS, OpenBLAS on Linux and Windows |
| `src/cpu.rs` | The processor check that the Windows loader calls |
| `src/alloc.rs` | Fallible allocations for user-sized buffers |
| `src/par.rs` | Parallel loops: rayon on native targets, serial on wasm |
| `src/rng.rs` | The splitmix64 stream and the rows of the resamples |
| `src/rows.rs` | Row loops, sums and squared sums |
| `src/scan.rs` | The scan of outputs: finite rows, range and variance |
| `src/quant.rs` | Selection and the linear-interpolation quantile |
| `src/intervals.rs` | Percentile and normal intervals of the draws |
| `src/design.rs` | Saltelli design sizes and accumulators |
| `src/point.rs` | Sobol point estimates |
| `src/boot.rs` | Bootstrap counts, feature matrix product and draws |
| `src/pce.rs` | Polynomial chaos fits, refits and basis |
| `src/hdmr.rs` | HDMR fits, refits and B-spline basis |
| `src/morris.rs` | Morris elementary effects and their measures |
| `src/borgonovo.rs` | Borgonovo's delta and the given-data S1 |
| `src/pawn.rs` | The PAWN indices: gaps between the output distributions |
| `src/rank.rs` | The rank estimates: lag-one autocovariance along each input |
| `src/ot.rs` | Entropic optimal transport of a point cloud onto each class |
| `src/ot1d.rs` | Optimal transport of one output by joining equal quantiles |
| `src/efast.rs` | The eFAST indices: power of the search curves at a few frequencies |
| `src/hsic.rs` | HSIC values, their permutation counts, and the near-tie check |
| `src/vkoga.rs` | The VKOGA surrogate: cross-validation, fit and evaluation |
| `src/kde.rs` | Gaussian densities on a grid, and the fast exponential |
| `src/series.rs` | Densities of many resamples as Fourier series |
| `src/vector.rs` | Short vectors for SIMD loops |
| `src/order.rs` | Sorts by value with NaN last and ties in place order |
| `src/classes.rs` | Classes by input rank, and bins by edges |
| `src/lib.rs` | C ABI exports and the panic guard |
