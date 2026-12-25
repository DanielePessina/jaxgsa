"""The array fields of a result are JAX arrays, on the device of the data."""

import subprocess
import sys

import pytest

_SCRIPT = """
import sys, warnings
import jax, jax.numpy as jnp, numpy as np
import jaxgsa

warnings.simplefilter("ignore")
x64, committed = sys.argv[1] == "1", sys.argv[2] == "1"
jax.config.update("jax_enable_x64", x64)
where = jax.devices()[1 if committed else 0]
place = (lambda a: jax.device_put(jnp.asarray(a), where)) if committed else jnp.asarray
problem = jaxgsa.Problem.from_dict({f"x{i}": (0.0, 1.0) for i in range(3)})
X = np.random.default_rng(0).random((150, 3))

def model(x):
    x = np.asarray(x)
    y = np.sin(3 * x[:, 0]) + x[:, 1] * x[:, 2]
    return np.stack([y, x[:, 1] + y], axis=1)

found = {}
quiet = {"verbose": False}
def add(name, result):
    fields = dict(result._asdict() if hasattr(result, "_asdict") else vars(result))
    ci = fields.pop("ci", None)
    if ci is not None and ci.replicates:
        fields |= {f"draws of {k}": v for k, v in ci.replicates.items()}
    for field, value in fields.items():
        if isinstance(value, (np.ndarray, jax.Array)):
            found[f"{name}.{field}"] = value

for n in (0, 4):
    boot = quiet | ({"n_bootstrap": n, "key": 0, "keep_replicates": True} if n else {})
    s = jaxgsa.sobol.sample(problem, n_samples=256, seed=0, **quiet)
    add(f"sobol {n}", jaxgsa.sobol.analyze(s, place(model(s.samples)), **boot))
    s = jaxgsa.morris.sample(problem, 20, seed=0, **quiet)
    add(f"morris {n}", jaxgsa.morris.analyze(s, place(model(s.samples)), **boot))
    s = jaxgsa.kucherenko.sample(problem, 256, seed=0, **quiet)
    add(f"kucherenko {n}", jaxgsa.kucherenko.analyze(s, place(model(s.samples)), **boot))
    data = problem, place(X), place(model(X))
    for method in ("rank", "pawn", "borgonovo", "optimal_transport", "pce", "hdmr", "shapley"):
        result = getattr(jaxgsa, method).analyze(*data, **boot)
        add(f"{method} {n}", result)
        if method in ("pce", "hdmr"):
            add(f"{method} {n} shapley()", result.shapley())
    add(f"shapley hdmr {n}", jaxgsa.shapley.analyze(*data, backend="hdmr", **boot))
    slopes = place(np.random.default_rng(1).random((150, 2, 3)))
    add(f"dgsm {n}", jaxgsa.dgsm.analyze(*data, dfdx=slopes, **boot))
s = jaxgsa.efast.sample(problem, 129, seed=0, **quiet)
add("efast", jaxgsa.efast.analyze(s, place(model(s.samples)), **quiet))
add("hsic", jaxgsa.hsic.analyze(*data, n_perms=5, key=0, **quiet))
add("vkoga", jaxgsa.vkoga.analyze(
    *data, n_outer=16, n_inner=8, n_variance=64, max_centers=10, key=0, **quiet))
for backend in ("pce", "hdmr"):
    add(f"shapley.indices {backend}", jaxgsa.shapley.indices(*data, backend=backend))

found = {k: v for k, v in found.items() if not k.endswith("multi_index")}  # a host table
assert len(found) > 100, len(found)
bad = [k for k, v in found.items() if not isinstance(v, jax.Array)]
assert not bad, f"not a JAX array: {bad}"
if committed:
    # These two compute on the host and return on the default device.
    host = ("kucherenko", "vkoga")
    bad = [k for k, v in found.items() if not k.startswith(host) and v.devices() != {where}]
    assert not bad, f"on another device: {bad}"
"""


@pytest.mark.parametrize("x64", ["0", "1"])
@pytest.mark.parametrize("committed", ["0", "1"])
def test_every_array_field_is_a_jax_array_on_the_device_of_the_data(x64, committed):
    """It needs a process of its own, because the number of devices is fixed at the start."""
    code = (
        "import os; os.environ['JAX_PLATFORMS'] = 'cpu'; "
        "os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=2'\n" + _SCRIPT
    )
    done = subprocess.run(
        [sys.executable, "-c", code, x64, committed], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-3000:]
