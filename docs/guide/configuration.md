# Configuration

jaxgsa needs no configuration. Three settings help with specific problems:

| Setting | Problem | How |
| --- | --- | --- |
| [Precision](#precision) | An index needs more correct digits | A JAX setting |
| [Memory budget](#memory-budget) | An analysis needs too much memory | `jaxgsa.config.set_memory_budget` |
| [Compilation cache](#persistent-compilation-cache) | Each new process compiles again | `jaxgsa.config.enable_compilation_cache` |

All three change the state of the whole process. `import jaxgsa` changes none of
them. The compilation cache matters for the JAX engine only.
The [Rust engine](/guide/engines) is a keyword of `analyze`, not a setting.

## Precision

JAX calculates in 32-bit numbers (float32) by default. It converts a NumPy
`float64` array to float32 on the way in. So a model that returns `float64` does
not give a `float64` analysis. For 64-bit calculations, turn on `jax_enable_x64`
before you use jaxgsa or make a JAX array:

```python
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import jaxgsa

problem = jaxgsa.Problem.from_dict({
    "x1": (-np.pi, np.pi), "x2": (-np.pi, np.pi), "x3": (-np.pi, np.pi),
})
design = jaxgsa.sobol.sample(problem, n_samples=4096, seed=42, verbose=False)
X = design.samples
Y = np.sin(X[:, 0]) + 7.0 * np.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * np.sin(X[:, 0])

result = jaxgsa.sobol.analyze(design, Y, verbose=False)
print("S1 dtype", result.S1.dtype, np.asarray(result.S1))
```

```
S1 dtype float64 [0.33872493 0.44205618 0.01550918]
```

The setting has no effect on JAX arrays that already exist, so set it first. The
context manager `jax.enable_x64()` also works. jaxgsa has no helper for this,
because a library call cannot make sure that it runs first.

### When float32 is not enough

Variance-based estimators subtract large numbers that are almost equal. Rounding
in that difference goes straight into the index. The
effect is larger with many samples, with indices near zero, and with outputs over
many orders of magnitude. [VKOGA](/api/vkoga#enable-float64) loses accuracy with a
small `gamma`, and [HSIC](/guide/methods/hsic) with a very wide `bandwidth`.

jaxgsa warns once per analysis when values of `Y` do not survive the conversion to
float32, because they become infinite or zero. Float64 avoids
this, and so does a rescaling of `Y`. jaxgsa does not warn for lost digits, and it does
not check `X`.

Float64 needs up to 2.1 times the memory. On consumer NVIDIA GPUs it can be 64
times slower, and TPUs do not have it. It does not make repeated runs with other
batch sizes bit-identical: the sums then run in another order. In our tests this
difference fell from about `2e-7` to about `2e-16`.

### The one fit that runs in float64

On the CPU, an `order=2` fit of `hdmr` runs in float64 also for float32 data. This
includes `shapley` with `backend="hdmr"`. The results are float32, and your
`jax_enable_x64` setting does not change. Inside a JAX transform such as
`jax.jit`, the fit stays in float32 unless that setting is on. The result can then
differ clearly from a plain call, and jaxgsa warns. See
[`jaxgsa.hdmr`](/api/hdmr#order-2-in-float32).

In the Rust engine, some methods always calculate in float64. See
[Differences in the numbers](/guide/engines#differences-in-the-numbers).

## Memory budget

jaxgsa processes data in blocks, and the memory budget sets the size of the blocks.
The default is 2 GiB. The budget covers the temporary arrays of an analysis. It
does not cover the inputs, the compilation or reverse-mode gradients, so a process
can use more than the budget.

```python
import jaxgsa

print(jaxgsa.config.get_memory_budget())            # MB, the default
print(jaxgsa.config.get_memory_budget(unit="b"))

jaxgsa.config.set_memory_budget(256)                # 256 MiB
jaxgsa.config.set_memory_budget(1.5, unit="gb")     # 1.5 GiB
jaxgsa.config.set_memory_budget(65536, unit="b")    # 64 KiB
print(jaxgsa.config.get_memory_budget())
```

```
2048.0
2147483648
0.0625
```

A lower budget gives more and smaller blocks. A higher budget gives fewer and
larger ones. The indices do not depend on it, except for rounding. A new budget
applies to later calls only.

These parts read the budget:

- `predict` of PCE, HDMR and VKOGA
- the batches of output slices in Sobol, HDMR, PAWN, Borgonovo, eFAST, optimal
  transport, Kucherenko, Morris and rank
- the resamples of Sobol and Morris
- the Jacobians of DGSM
- HSIC: the bands of kernel rows that run at the same time, or, inside a JAX
  transform, the number of input kernels in memory
- the `S2` step of PCE
- the fits of PCE and HDMR. A fit that is too large for the budget reads the rows
  in small blocks instead of all at once. `result.streamed` is then `True`

Borgonovo has its own limits on a batch. With 20 or more resamples on the CPU, a
batch has at most 256 outputs. Each output holds `(n_bootstrap + 1) * grid_size`
values, two copies of its values, and about two values for each class of each
resample. Otherwise a batch has at most 16 outputs, and each one holds about three
copies of the class layout, which is close to `D * N` values.

### Units

| `unit` | Bytes in one |
| --- | --- |
| `b`, `bytes` | 1 |
| `kb`, `kib` | 1024 |
| `mb`, `mib` | 1024² |
| `gb`, `gib` | 1024³ |
| `tb`, `tib` | 1024⁴ |

Every unit is binary: `mb` means 1024², not 1000². Upper and lower case are the
same. Any other name raises a `ValueError`. The value must be positive and finite,
and at least one byte. The default unit of both functions is the megabyte.
`get_memory_budget()` returns a `float`, and `get_memory_budget(unit="b")` an exact
`int`.

## The batching contract

You can also set the size of a block per call:

| Keyword | Blocks over | Methods |
| --- | --- | --- |
| `batch_size` | rows of `X` | `pce`, `hdmr`, `dgsm`, `vkoga`, `shapley`, and `predict` on a result |
| `slice_chunk_size` | output slices, `T * K` of them | `sobol`, `efast`, `borgonovo`, `pawn`, `optimal_transport`, `hdmr`, `kucherenko`, `morris`, `rank`, and `shapley` with `backend="hdmr"` |
| `resample_chunk_size` | bootstrap resamples | `morris` |

- `None`, the default, takes the size from the memory budget.
- Your own value has priority over the budget.
- A value above the length of the axis means one block. A value below 1, or a
  `float` such as `2.0`, raises a `ValueError`.
- The indices do not depend on the size, except for rounding. Only the memory and
  the time change.

`hsic` has none of these keywords and chooses its own blocks. See
[`jaxgsa.hsic`](/api/hsic#memory-and-time). `slice_chunk_size` with
`backend="pce"` raises a `ValueError`, because PCE fits all outputs in one solve.
The Rust engine does not take most of these keywords. See
[what the engine runs](/guide/engines#what-the-engine-runs).

The verbose summary prints the size that ran and where it came from:

```
    batch_size: 4096 (resolved from the memory budget)
    batch_size: 256 (user-set)
```

## Persistent compilation cache

JAX compiles code on the first call and keeps it for the life of the process. A
new process compiles again. A cache on disk avoids this. It helps repeated scripts,
CI jobs and cluster jobs that run the same analysis shape. Call this once,
before the first `analyze`:

```python
import jaxgsa
print(jaxgsa.config.enable_compilation_cache("~/.cache/jaxgsa-jax"))
```

It returns the absolute path. JAX makes the directory at the first write. Two
keywords limit what the cache stores:

| Argument | Meaning |
| --- | --- |
| `min_compile_time_secs` | Store only code that took at least this many seconds to compile. The default `0` stores all of it. An analysis compiles many small programs, and most take less than 1 s, so a high value stores little or nothing. |
| `min_entry_size_bytes` | The minimum size of an entry in bytes. The default `0` lets the file system decide. |

::: warning
JAX runs the compiled code that it finds in this directory. Anyone who can write to
it can make your process run their code. Use a directory that only you control, never
a shared one.
:::

You can delete the directory at any time. Delete it if JAX warns that it cannot read
an entry. A process that is killed while it writes can leave a broken entry, and JAX
does not repair it. The analysis still finishes, because JAX compiles that code
again. If you turn warnings into errors, the analysis raises until you delete the
directory. If this process cannot write to the directory,
`enable_compilation_cache` warns once, and JAX uses the entries that are there.

### Fill the cache before the real runs

For a container image, a CI job or a cluster job, run the analysis once on dummy
data in one process. Compiled code depends on the shapes and the precision of the
arrays, not on their values. So use the numbers of rows, inputs and outputs of the
real data, and the same options:

```python
import numpy as np
import jaxgsa

jaxgsa.config.enable_compilation_cache("~/.cache/jaxgsa-jax")
problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(4)})
X = np.random.default_rng(0).random((400, 4))
Y = X[:, 0] + X[:, 1] * X[:, 2]
jaxgsa.pce.analyze(problem, X, Y, n_bootstrap=100, key=0, verbose=False)
```

Processes that start together on an empty cache can warn about an entry that another
process is still writing. The results are correct. A filled cache avoids the warning.
Fill the cache again after an upgrade of JAX, or on another type of processor.

## CPU threads

With the JAX engine on a CPU, jaxgsa uses several threads for the resamples of
`pawn`, `rank`, `pce`, `shapley` and `hdmr`, the solves of `optimal_transport`, and
the sums and permutations of `hsic`. The results do not depend on the number of
threads. It is the smallest of these numbers:

- the CPUs that the process may use (on Linux, `taskset` and similar tools
  limit this number)
- the number of blocks
- the number of blocks that fit in the memory budget

A lower memory budget therefore uses fewer threads. Calls inside a JAX transform and
calls on a GPU do not use these threads. The Rust engine has
[its own setting](/guide/engines#interrupts-and-threads).
