# /// script
# requires-python = ">=3.12"
# ///
"""Build the Rust kernels and put the library where jaxgsa loads it.

Usage: uv run --script engines/rust/build.py [target]
"""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIB_DIR = ROOT / "src/jaxgsa/_engines/blood"


def main() -> None:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.cargo/bin'}{os.pathsep}{env.get('PATH', '')}"
    cargo = shutil.which("cargo", path=env["PATH"])
    if cargo is None:
        sys.exit("cargo is missing; install Rust with rustup")
    target = sys.argv[1] if len(sys.argv) > 1 else None
    cmd = [cargo, "build", "--release", "--manifest-path", str(HERE / "Cargo.toml")]
    if target:
        cmd += ["--target", target]
    subprocess.run(cmd, check=True, env=env, cwd=HERE)
    suffix = ".dylib" if platform.system() == "Darwin" else ".so"
    base = HERE / "target" / (f"{target}/" if target else "")
    built = base / "release" / f"libjaxgsa_blood{suffix}"
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    for old in (*LIB_DIR.glob("*.dylib"), *LIB_DIR.glob("*.so")):
        old.unlink()
    shutil.copy2(built, LIB_DIR / built.name)


if __name__ == "__main__":
    main()
