# /// script
# requires-python = ">=3.12"
# ///
"""Build ``wasm/jaxgsa_rust.wasm``, the kernels for a browser, with the licences next to it.

Usage: ``uv run --script engines/rust/web/build.py``. It needs a stable Rust toolchain with the
target ``wasm32-unknown-unknown``. Without the target it stops and names the command that adds it.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent
TARGET = "wasm32-unknown-unknown"
NAME = "jaxgsa_rust.wasm"
NOTICE = """\
jaxgsa_rust.wasm holds parts of the Rust standard library (https://github.com/rust-lang/rust).
Copyright The Rust Project Developers (see https://thanks.rust-lang.org). It is licensed under
Apache-2.0 or MIT, at your option: see Rust-std-Apache-2.0.txt and Rust-std-MIT.txt.

The standard library includes code of others, such as dlmalloc and libm. Their notices are in
share/doc/rust/COPYRIGHT-library.html of the Rust toolchain.
"""


def output_of(*command: str) -> str:
    """Run a command and return the first line that it prints.

    Args:
        *command: The program and its arguments.

    Returns:
        The line, without the line break.
    """
    done = subprocess.run(command, check=True, capture_output=True, text=True, cwd=ENGINE)
    return done.stdout.strip().splitlines()[0]


def copy_licences(sysroot: Path, out: Path) -> None:
    """Copy the licences of the engine and of the Rust standard library, with a notice.

    The module holds parts of the standard library, and of no other package.

    Args:
        sysroot: Folder of the Rust toolchain.
        out: Folder for the licences.
    """
    shutil.copyfile(ENGINE / "LICENSE", out / "Rust-engine-LICENSE.txt")
    texts = sysroot / "share/doc/rust/licenses"
    for name in ("MIT", "Apache-2.0"):
        if not (texts / f"{name}.txt").is_file():
            sys.exit(f"{texts} has no {name}.txt: the module must ship with the licence of Rust")
        shutil.copyfile(texts / f"{name}.txt", out / f"Rust-std-{name}.txt")
    (out / "Rust-std-NOTICE.txt").write_text(NOTICE)


def main() -> None:
    """Build the module and copy it to ``wasm``."""
    os.environ["PATH"] = f"{os.environ['PATH']}{os.pathsep}{Path.home() / '.cargo/bin'}"
    if shutil.which("cargo") is None:
        sys.exit("cargo is missing. Install Rust from https://rustup.rs")
    library = output_of("rustc", "--print", "target-libdir", "--target", TARGET)
    if not Path(library).is_dir():
        sys.exit(f"The Rust target is missing. Run: rustup target add {TARGET}")
    # Cargo reads .cargo/config.toml, which turns on SIMD, only from the folder it runs in.
    command = ("cargo", "build", "--locked", "--release", "--target", TARGET)
    subprocess.run(command, check=True, cwd=ENGINE)
    folder = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
    out = HERE / "wasm"
    out.mkdir(exist_ok=True)
    shutil.copyfile(ENGINE / folder / TARGET / "release" / NAME, out / NAME)
    copy_licences(Path(output_of("rustc", "--print", "sysroot")), out)
    print(f"{out / NAME}: {(out / NAME).stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
