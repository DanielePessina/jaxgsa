# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "cargo-zigbuild==0.25.1; sys_platform != 'win32'",
#     "ziglang==0.17.1; sys_platform != 'win32'",
# ]
# ///
"""Build the Rust kernels and put the library where jaxgsa loads it.

Usage: uv run --script engines/rust/build.py [target]

Without a target it builds for this computer. The targets for Linux and Windows are the keys of
OPENBLAS_WHEELS. They also fetch the SciPy OpenBLAS wheel and copy its shared library next to the
engine, which loads it from there. `uv` must be on PATH for that step. The licences go to the
`licenses` folder next to the library; notices.py finds those of the Rust code.

Zig links the Linux library, because it brings the C library stubs of an old glibc. The result then
does not depend on the computer that builds it.
"""

import os
import platform
import shutil
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

import notices

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB_DIR = ROOT / "src/jaxgsa/_engines/rust"
# Every name that the engine library can have. The OpenBLAS copy next to it has another one.
LIBRARIES = {
    "macos": "libjaxgsa_rust.dylib",
    "linux": "libjaxgsa_rust.so",
    "windows": "jaxgsa_rust.dll",
}
# Must stay the same version as the OpenBLAS of engines/blood/build.py: on Linux both engines load
# a library called libscipy_openblas.so, so the loader can share one copy between them.
OPENBLAS = "scipy-openblas32==0.3.34.481.7"
# Cargo target -> (uv platform, SHA-256 of the scipy-openblas32 wheel).
OPENBLAS_WHEELS = {
    "x86_64-unknown-linux-gnu": (
        "x86_64-manylinux_2_28",
        "b55275763ab5653836fd8fe309792a1d47aa92baccb894471db327a6b0613def",
    ),
    "aarch64-unknown-linux-gnu": (
        "aarch64-manylinux_2_28",
        "95041a3b7d184e3e86966f03b0b5be9bc9e1a640492bdb5c96a9a2033c2b473f",
    ),
    "x86_64-pc-windows-msvc": (
        "x86_64-pc-windows-msvc",
        "fea9579f792e1ec4d8cd231894f767199da10d725aee10b10275d7fb75a13693",
    ),
}
# The files to load and to link. On Linux they are one file.
OPENBLAS_FILES = {
    "linux": ("libscipy_openblas.so", "libscipy_openblas.so"),
    "windows": ("scipy_openblas.dll", "scipy_openblas.lib"),
}
# The oldest glibc that the Linux library runs on, as in the wheel's tag manylinux_2_27.
GLIBC = "2.27"
# The import library of Windows is only for the linker, so it stays out of the package.
IMPORT_DIR = HERE / "target/openblas"


def fetch_openblas(folder: Path, uv_platform: str, digest: str) -> tuple[Path, Path]:
    """Download the OpenBLAS of SciPy's developers and return its library folder and licence."""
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
    (licence,) = folder.glob("wheel/*.dist-info/licenses/LICENSE.txt")
    return folder / "wheel/scipy_openblas32/lib", licence


def add_openblas(target: str, system: str) -> Path:
    """Copy OpenBLAS next to the engine and return the folder that the linker searches."""
    uv_platform, digest = OPENBLAS_WHEELS[target]
    loaded, linked = OPENBLAS_FILES[system]
    link_dir = LIB_DIR if loaded == linked else IMPORT_DIR
    license_dir = HERE / "licenses"
    link_dir.mkdir(parents=True, exist_ok=True)
    license_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary:
        libraries, licence = fetch_openblas(Path(temporary) / "openblas", uv_platform, digest)
        shutil.copy2(libraries / loaded, LIB_DIR / loaded)
        if loaded != linked:
            shutil.copy2(libraries / linked, link_dir / linked)
        shutil.copy2(licence, license_dir / "OpenBLAS-LICENSE.txt")
    return link_dir


def copy_licences(system: str, target: str) -> None:
    """Copy the licences of all Rust code, of OpenBLAS and of Zig next to the library."""
    folder = LIB_DIR / "licenses"
    shutil.rmtree(folder, ignore_errors=True)  # a build for another system can have left more
    notices.write_notices(folder, target)
    if system != "macos":
        shutil.copy2(HERE / "licenses/OpenBLAS-LICENSE.txt", folder)
    if system == "linux":
        zig = find_spec("ziglang")
        assert zig is not None and zig.origin is not None
        shutil.copy2(Path(zig.origin).with_name("LICENSE"), folder / "Zig-LICENSE.txt")


def host_target() -> str:
    """Return the cargo target of this computer, for Linux and Windows."""
    machine = {"amd64": "x86_64", "arm64": "aarch64"}.get(
        platform.machine().lower(), platform.machine().lower()
    )
    system = "pc-windows-msvc" if platform.system() == "Windows" else "unknown-linux-gnu"
    return f"{machine}-{system}"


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
    name = LIBRARIES[system]
    LIB_DIR.mkdir(parents=True, exist_ok=True)

    if system == "linux":
        target = target or host_target()
    # Fetch OpenBLAS before cargo builds, because build.rs links against it.
    if system != "macos":
        openblas_target = target or host_target()
        if openblas_target not in OPENBLAS_WHEELS:
            sys.exit(f"no OpenBLAS for {openblas_target}; use one of {', '.join(OPENBLAS_WHEELS)}")
        env["JAXGSA_OPENBLAS_DIR"] = str(add_openblas(openblas_target, system))

    cmd = [cargo, "zigbuild" if system == "linux" else "build", "--locked", "--release"]
    cmd += ["--manifest-path", str(HERE / "Cargo.toml")]
    if target:
        cmd += ["--target", f"{target}.{GLIBC}" if system == "linux" else target]
    subprocess.run(cmd, check=True, env=env, cwd=HERE)
    base = HERE / "target" / (f"{target}/" if target else "")
    built = base / "release" / name
    # Remove only the engine library, never the OpenBLAS copy next to it.
    for old in LIBRARIES.values():
        (LIB_DIR / old).unlink(missing_ok=True)
    shutil.copy2(built, LIB_DIR / name)
    copy_licences(system, target or notices.host_target())


if __name__ == "__main__":
    main()
