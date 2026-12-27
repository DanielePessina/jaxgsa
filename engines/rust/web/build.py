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
sys.path.insert(0, str(ENGINE))
import notices  # noqa: E402

TARGET = "wasm32-unknown-unknown"
NAME = "jaxgsa_rust.wasm"


def main() -> None:
    """Build the module and copy it to ``wasm``."""
    os.environ["PATH"] = f"{os.environ['PATH']}{os.pathsep}{Path.home() / '.cargo/bin'}"
    if shutil.which("cargo") is None:
        sys.exit("cargo is missing. Install Rust from https://rustup.rs")
    library = notices.run("rustc", "--print", "target-libdir", "--target", TARGET)
    if not Path(library).is_dir():
        sys.exit(f"The Rust target is missing. Run: rustup target add {TARGET}")
    # Cargo reads .cargo/config.toml, which turns on SIMD, only from the folder it runs in.
    command = ("cargo", "build", "--locked", "--release", "--target", TARGET)
    subprocess.run(command, check=True, cwd=ENGINE)
    folder = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
    out = HERE / "wasm"
    out.mkdir(exist_ok=True)
    shutil.copyfile(ENGINE / folder / TARGET / "release" / NAME, out / NAME)
    notices.write_notices(out, TARGET)
    print(f"{out / NAME}: {(out / NAME).stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
