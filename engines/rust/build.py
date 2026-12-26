# /// script
# requires-python = ">=3.12"
# ///
"""Build the Rust kernels and put the library where jaxgsa loads it.

Usage: uv run --script engines/rust/build.py [target]

A Linux target also fetches the SciPy OpenBLAS wheel and copies its shared library next to the
engine, so the engine can link and load it. `uv` must be on PATH for that step.
"""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB_DIR = ROOT / "src/jaxgsa/_engines/blood"
OPENBLAS = "scipy-openblas32==0.3.34.481.7"
# Linux cargo target -> (uv platform, SHA-256 of the scipy-openblas32 wheel).
LINUX_PLATFORMS = {
    "x86_64-unknown-linux-gnu": (
        "x86_64-manylinux_2_28",
        "b55275763ab5653836fd8fe309792a1d47aa92baccb894471db327a6b0613def",
    ),
    "aarch64-unknown-linux-gnu": (
        "aarch64-manylinux_2_28",
        "95041a3b7d184e3e86966f03b0b5be9bc9e1a640492bdb5c96a9a2033c2b473f",
    ),
}


def fetch_openblas(folder: Path, uv_platform: str, digest: str) -> tuple[Path, Path]:
    """Download the OpenBLAS that SciPy's developers publish and return it and its licence."""
    folder.mkdir()
    wanted = folder / "requirements.txt"
    wanted.write_text(f"{OPENBLAS} --hash=sha256:{digest}\n")
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--quiet",
            "--no-deps",
            "--require-hashes",
            "--only-binary=:all:",
            "--python-platform",
            uv_platform,
            "--target",
            str(folder / "wheel"),
            "-r",
            str(wanted),
        ],
        check=True,
    )
    (library,) = folder.glob("wheel/scipy_openblas32/lib/libscipy_openblas.so")
    (licence,) = folder.glob("wheel/*.dist-info/licenses/LICENSE.txt")
    return library, licence


def target_os(target: str | None) -> str:
    """Return macos, linux or windows for a cargo target triple, or the host when None."""
    if target is None:
        system = platform.system()
        if system == "Darwin":
            return "macos"
        if system == "Linux":
            return "linux"
        return "windows"
    name = target.lower()
    if "windows" in name:
        return "windows"
    if "linux" in name:
        return "linux"
    return "macos"


def main() -> None:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.cargo/bin'}{os.pathsep}{env.get('PATH', '')}"
    cargo = shutil.which("cargo", path=env["PATH"])
    if cargo is None:
        sys.exit("cargo is missing; install Rust with rustup")
    target = sys.argv[1] if len(sys.argv) > 1 else None
    system = target_os(target)
    suffix = {"macos": ".dylib", "linux": ".so", "windows": ".dll"}[system]
    name = f"jaxgsa_blood{suffix}" if system == "windows" else f"libjaxgsa_blood{suffix}"
    LIB_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch OpenBLAS before cargo builds: build.rs links against the copy next to the engine.
    if system == "linux":
        if target not in LINUX_PLATFORMS:
            sys.exit(f"unknown Linux target {target!r}")
        license_dir = HERE / "licenses"
        license_dir.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory() as temporary:
            uv_platform, digest = LINUX_PLATFORMS[target]
            library, licence = fetch_openblas(Path(temporary) / "openblas", uv_platform, digest)
            shutil.copy2(library, LIB_DIR / "libscipy_openblas.so")
            shutil.copy2(licence, license_dir / "OpenBLAS-LICENSE.txt")
        env["JAXGSA_OPENBLAS_DIR"] = str(LIB_DIR)

    cmd = [cargo, "build", "--release", "--manifest-path", str(HERE / "Cargo.toml")]
    if target:
        cmd += ["--target", target]
    subprocess.run(cmd, check=True, env=env, cwd=HERE)
    base = HERE / "target" / (f"{target}/" if target else "")
    built = base / "release" / name
    # Remove only the engine library, never a bundled libscipy_openblas.so.
    for old in (
        LIB_DIR / "libjaxgsa_blood.dylib",
        LIB_DIR / "libjaxgsa_blood.so",
        LIB_DIR / "jaxgsa_blood.dll",
    ):
        old.unlink(missing_ok=True)
    shutil.copy2(built, LIB_DIR / name)


if __name__ == "__main__":
    main()
