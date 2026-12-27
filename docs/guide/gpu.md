# Run on a GPU or TPU

The JAX engine runs on a CPU, a GPU or a TPU. JAX chooses the device. You change
the JAX installation, not your code. The [Rust engine](/guide/engines) runs on the
CPU only.

## Install JAX with GPU support

Follow the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for your hardware. For an NVIDIA GPU, the command is usually:

```bash
uv add "jax[cuda13]"
```

Compare the name in the brackets with the JAX guide, because it changes between
JAX releases. Then look at the device:

```python
import jax

print(jax.devices())
```

If the list shows a CUDA device, JAX uses it. The analysis code is the same as on
a CPU.

## What to know about GPUs

- Sampling runs on the CPU, and the estimators run on the device. Two methods are
  different: [Kucherenko](/api/kucherenko) uses NumPy, and so does the index
  stage of [VKOGA](/api/vkoga).
- Float64 is slow on consumer GPUs. TPUs have no float64. See
  [precision](/guide/configuration#precision).
- `hdmr` with `order=2` can give wrong indices in float32 on a GPU. It warns. See
  [HDMR precision](/api/hdmr#precision).
- A large design can need more memory than the GPU has. See
  [scaling to large problems](/guide/scale).
- The [benchmarks](/guide/benchmarks) are for a CPU. jaxgsa publishes no GPU
  times.
