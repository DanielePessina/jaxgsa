# The compiled engine of jaxgsa, in Rust

This folder is a port of the Blood kernels to Rust, for `engine="rust"`. It exports the same C ABI
as Blood (`gsa_*` and `gsa32_*` plus `blood_last_trap_code`), so both engines share their Python
code: `src/jaxgsa/_engines/_loader.py` loads a library and `src/jaxgsa/_engines/_adapters.py` calls
its kernels. Each engine has its own folder and library, and one process can use both.

`engine="rust"` is experimental. The wheels on PyPI for the platforms below have it. One `key` gives
the same random draws in both compiled engines.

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

Needs rustup and the Python environment of jaxgsa. `rust-toolchain.toml` fixes the version of Rust,
and rustup installs it at the first build.

```sh
uv run --script engines/rust/build.py                 # library into src/jaxgsa/_engines/rust
uv run python -c "from jaxgsa._core.engines import load_engine; print(load_engine('rust', 'test'))"
```

## Platforms

| Target | BLAS | Oldest processor |
|---|---|---|
| macOS arm64 | Accelerate, part of macOS | Every Apple silicon Mac |
| `x86_64-unknown-linux-gnu` | `libscipy_openblas.so` | Haswell or Zen: AVX2, FMA, F16C, BMI1, BMI2 |
| `aarch64-unknown-linux-gnu` | `libscipy_openblas.so` | Armv8.2 with dot product and LSE atomics |
| `x86_64-pc-windows-msvc` | `scipy_openblas.dll` | Haswell or Zen, as on Linux |

On Windows, `build.py` expects the MSVC Rust toolchain (`x86_64-pc-windows-msvc`). On Linux and
Windows, `build.py` gets OpenBLAS from the `scipy-openblas32` wheel, pinned by its hash. It copies
the shared library next to the engine, which needs it there at run time, and its licence to
`licenses/`. On Windows, the import library for the linker goes to `target/openblas`.

Git ignores the build output.

`build.py` links the Linux library with Zig (`cargo zigbuild`), so that it runs on glibc 2.27 and
newer. It gets Zig from PyPI.

To run `cargo build` directly on Linux or Windows, set `JAXGSA_OPENBLAS_DIR` to the folder of the file to link.

An older processor gets an `ImportError` that names the missing features. On Linux the loader
reads `/proc/cpuinfo` before it loads the library. On Windows it loads the library and calls
`jaxgsa_cpu_features` before any kernel.

`.github/workflows/rust-engine.yml` builds and tests all four, and `publish.yml` uploads its files for
a release.

## Licences

`build.py` writes the licences of everything in the library to `src/jaxgsa/_engines/rust/licenses`,
and every wheel with the engine has them:

| File | Contents |
|---|---|
| `Rust-NOTICE.txt` | What the library holds, the version of Rust, and which file belongs to what |
| `Rust-engine-LICENSE.txt` | The licence of the engine |
| `Rust-std-*` | The full licences and notices of the Rust standard library, from the toolchain |
| `crates/<name>-<version>/` | The licence files of each crate that the library links |
| `OpenBLAS-LICENSE.txt` | The licence of the OpenBLAS copy, on Linux and Windows |
| `Zig-LICENSE.txt` | The licence of Zig, on Linux |

`notices.py` finds the crates in `Cargo.lock` for the target of the build. A new crate or a new
version of Rust thus needs no change here. A crate without a licence file stops the build.

## Wheel

To build a wheel with the engine, set the platform tag. The wheel then gets every
engine that is built for that system:

```sh
JAXGSA_ENGINE_TAG=macosx_15_0_arm64 uv build --wheel --out-dir dist
python engines/rust/check_wheel.py dist macosx_15_0_arm64 rust       # files and sizes
```

The other tags are `manylinux_2_27_x86_64`, `manylinux_2_27_aarch64` and `win_amd64`. If the Blood
engine is built too, name both engines: `blood rust`. `engines/hatch_build.py` selects the
files. `check_wheel.py` needs Rust, because it takes the licences that the wheel must have from
`Cargo.lock` too. `wheel_smoke.py` runs the engines of an installed wheel, and
`scripts/check_dist.py` checks all files of a release.

## WebAssembly module for the studio

`web/` holds the kernels that the jaxgsa studio calls, as one WebAssembly file, and the TypeScript
functions around it. The file has the same exports as the module of the Blood engine, and
`web/src/index.ts` has the same functions as `engines/blood/web/src/index.ts`, with `initRust` in
place of `initBlood`. The module works in float64 on one thread and imports nothing. Nothing in
`web/` needs `engines/blood`, except one part of the check.

```bash
uv run --script engines/rust/web/build.py     # writes web/wasm/
node engines/rust/web/test/check.mjs          # Node 24 or newer
```

The check compares the module with pinned results of Python and with the Blood module. The part with
Blood stands on its own at the end of the file. `web/test/expected.py` writes the results for the
fits that are hard to get right. The unit tests of the studio in `web/` run the module on the shared
Python problems.

There is no BLAS or LAPACK for WebAssembly, so `src/dense.rs` does that work there in plain Rust.
`cargo test --release` compares it with the libraries of the platform. On Linux and Windows, run
`build.py` first, because it fetches OpenBLAS.

`web/build.py` also writes the licences to `web/wasm/`, as `build.py` does for the library. The module
links no crate today, because it does not use rayon, so there is no folder `crates`.

## Layout

| File | Contents |
|---|---|
| `src/real.rs` | The scalar trait (`f32`/`f64`), with the constants each precision uses |
| `src/blas.rs` | The BLAS and LAPACK calls: Accelerate on macOS, OpenBLAS on Linux and Windows |
| `src/dense.rs` | The same routines in plain Rust, for WebAssembly |
| `src/web.rs` | The exports for the studio only: memory, Morris, Kucherenko, eFAST and the surrogate |
| `src/surrogate.rs` | The polynomial chaos fit of the studio, with its refits |
| `src/cpu.rs` | The processor check that the Windows loader calls |
| `src/alloc.rs` | Allocations that end the kernel, not the process, when there is no memory |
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
