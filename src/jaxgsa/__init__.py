"""Global sensitivity analysis for Python.

jaxgsa finds which inputs of a model cause the variation in its outputs. You
describe the inputs, run your model at sample points, and jaxgsa estimates the
effect of each input. The model can be any code: jaxgsa gives you a NumPy array
of input values and takes an array of outputs.

JAX is the default engine. Twelve methods can also run in an experimental
engine compiled from Rust, with ``engine="rust"``.
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from . import (
    benchmarks,
    borgonovo,
    config,
    dgsm,
    efast,
    hdmr,
    hsic,
    kucherenko,
    morris,
    optimal_transport,
    pawn,
    pce,
    rank,
    sampling,
    shapley,
    sobol,
    vkoga,
)
from ._core.engines import preload_engine as _preload_engine
from ._core.invalid import InvalidReport, InvalidUnit, OnInvalid
from ._core.warning_types import JaxgsaWarning
from .problem import (
    BetaInputSpec,
    BetaSpec,
    CategoricalInputSpec,
    CategoricalSpec,
    GaussianInputSpec,
    GaussianSpec,
    InputSpec,
    LognormalInputSpec,
    LognormalSpec,
    Problem,
    TriangularInputSpec,
    TriangularSpec,
    UniformInputSpec,
    UniformSpec,
    WeibullInputSpec,
    WeibullSpec,
)

try:
    __version__ = _pkg_version("jaxgsa")
except PackageNotFoundError:  # running from a source tree without the package
    __version__ = "unknown"

_preload_engine()

__all__ = [
    "BetaInputSpec",
    "BetaSpec",
    "CategoricalInputSpec",
    "CategoricalSpec",
    "GaussianInputSpec",
    "GaussianSpec",
    "InputSpec",
    "InvalidReport",
    "InvalidUnit",
    "JaxgsaWarning",
    "LognormalInputSpec",
    "LognormalSpec",
    "OnInvalid",
    "Problem",
    "TriangularInputSpec",
    "TriangularSpec",
    "UniformInputSpec",
    "UniformSpec",
    "WeibullInputSpec",
    "WeibullSpec",
    "__version__",
    "benchmarks",
    "borgonovo",
    "config",
    "dgsm",
    "efast",
    "hdmr",
    "hsic",
    "kucherenko",
    "morris",
    "optimal_transport",
    "pawn",
    "pce",
    "rank",
    "sampling",
    "shapley",
    "sobol",
    "vkoga",
]
