"""Load the library of a compiled engine and declare its C functions.

Every engine exports the same C functions, so all of them share this module. It keeps no state:
each call opens one library and returns its handle.
"""

import ctypes as ct
import os
import platform
import sys
import threading
from pathlib import Path

# What the compiled code needs, by the names of /proc/cpuinfo: Haswell, Zen or Armv8.2 with dot
# product.
_CPU_NEEDS = {
    "x86_64": ("flags", {"avx2", "bmi1", "bmi2", "f16c", "fma"}),
    "aarch64": ("Features", {"asimddp", "atomics"}),
}


# The bits of the same x86-64 names in jaxgsa_cpu_features(), a function of the Windows library.
_CPU_BITS = {"bmi1": 3, "avx2": 5, "bmi2": 8, "fma": 12, "f16c": 29}

# Windows searches an added DLL folder while the handle that add_dll_directory returns exists.
_DLL_FOLDERS: list[object] = []

# OPENBLAS_NUM_THREADS is process-wide, so two loads at once must not restore each other's value.
_ENV_LOCK = threading.Lock()


def _check_cpu(info, machine):
    """Raise ImportError if this processor would stop the process with an illegal instruction."""
    field, needs = _CPU_NEEDS.get(machine, ("", set()))
    line = next((line for line in info.splitlines() if field and line.startswith(field)), None)
    missing = needs - set(line.split()) if line else set()
    if missing:
        raise ImportError(
            f"it needs a newer processor, because this one has no {', '.join(sorted(missing))}."
        )


def _array(kind):
    """Return the C types of an array argument: a pointer and a length."""
    return [ct.POINTER(kind), ct.c_size_t]


def _declare(library, prefix, real, signatures):
    """Set the argument types of the kernels ``prefix_name``, whose numbers are ``real``."""
    kinds = {
        **{"F": _array(real), "I": _array(ct.c_int32), "L": _array(ct.c_int64)},
        **{"U": _array(ct.c_uint64), "B": _array(ct.c_uint8)},
        **{"f": [real], "u": [ct.c_uint64], "w": [ct.c_uint32]},
    }
    for name, signature in signatures.items():
        getattr(library, f"{prefix}_{name}").argtypes = [
            t for key in signature for t in kinds[key]
        ]


# One letter per argument. Arrays: F real, I int32, L int64, U uint64, B uint8. Numbers: f real,
# u uint64, w uint32.
_BOTH = {
    "point": "FuuuwF",
    "bootstrap": "FuuuwuufFF",
    "draws": "FuuuwFF",
    "borgonovo": "FuuuuIUILufffF",
    "basis": "FFFFFIF",
    "pce": "FFFIBuuuuufF",
    "pce_fit": "FFBuuuuufFFFF",
    "scan": "FuBF",
    "intervals": "FufwF",
}
_DOUBLE = {
    "bins": "FuFI",
    "classes": "FuIuuI",
    "efast": "FuuuuufF",
    "hdmr": "FFIuuuuufF",
    "hdmr_basis": "FuuuF",
    "hdmr_fit": "FFuuuuufwFF",
    "hsic": "FFIuuuufF",
    "morris": "FIIFFIufF",
    "near_ties": "FufI",
    "ot": "FFIIIuuuwfffFF",
    "ot1d": "FIIIuuuF",
    "pawn": "FIIuuuF",
    "rank": "FFIuufF",
    "vkoga_cv": "FFIFFuuuffF",
    "vkoga_eval": "FFFFuufF",
    "vkoga_fit": "FFuffffIF",
}
_DRAWS = {"rows": "uuuuwI", "seeds": "uU"}


def library_path(engine: str, folder: Path) -> Path:
    """Return where the library of an engine is on this system.

    Args:
        engine: Name of the engine, such as ``"blood"``.
        folder: The package folder of the engine.
    """
    name = {"darwin": f"libjaxgsa_{engine}.dylib", "win32": f"jaxgsa_{engine}.dll"}.get(
        sys.platform, f"libjaxgsa_{engine}.so"
    )
    return folder / name


def load_library(path: Path) -> ct.CDLL:
    """Load the library of an engine, ready for its kernels to be called.

    Args:
        path: The library, from :func:`library_path`.

    Raises:
        ModuleNotFoundError: If the file does not exist.
        ImportError: If this processor is too old for the library.
        OSError: If the system cannot load the file.
    """
    if not path.exists():
        raise ModuleNotFoundError(f"{path.name} is not part of this installation")
    if sys.platform == "linux":
        _check_cpu(Path("/proc/cpuinfo").read_text(), platform.machine())
    if sys.platform == "win32":
        # The OpenBLAS copy is in this folder. Windows searches it while the returned handle
        # exists, so keep it until the process ends.
        _DLL_FOLDERS.append(os.add_dll_directory(str(path.parent)))
    # The kernels already use every core. With its own threads too, the OpenBLAS copy next to the
    # library makes them up to five times slower. It reads this variable and starts its threads
    # while it loads. The OpenBLAS copies of numpy and SciPy are other libraries, and keep their
    # threads.
    with _ENV_LOCK:
        before = os.environ.get("OPENBLAS_NUM_THREADS")
        os.environ["OPENBLAS_NUM_THREADS"] = "1"
        try:
            library = ct.CDLL(str(path))
        finally:
            if before is None:
                del os.environ["OPENBLAS_NUM_THREADS"]
            else:
                os.environ["OPENBLAS_NUM_THREADS"] = before
    if sys.platform == "win32":
        # Loading the library runs no kernel, and this function runs on every x86-64 processor.
        bits = library.jaxgsa_cpu_features()
        _check_cpu("flags " + " ".join(n for n, b in _CPU_BITS.items() if bits >> b & 1), "x86_64")
    _declare(library, "gsa", ct.c_double, _BOTH | _DOUBLE | _DRAWS)
    _declare(library, "gsa32", ct.c_float, _BOTH)
    return library
