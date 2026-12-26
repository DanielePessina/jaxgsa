# /// script
# requires-python = ">=3.12"
# dependencies = ["ziglang==0.17.1"]
# ///
"""Build ``wasm/jaxgsa_blood.wasm``, the kernels for a browser, with the licences next to it.

The result is committed, so that the studio can be deployed without Blood. CI builds it again and
compares.

Usage: ``uv run --script web/build.py``. It needs Blood, see README.md. Zig brings the linker.

Some kernels in ``../kernels`` are used after the text changes in ``RULES``. Those in
``kernels`` are for the browser only.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from build import run, toolchain_folder  # noqa: E402

SHARED = ("rows", "point", "boot", "kde", "series", "borgonovo", "order", "pawn")
RULES = [
    ("std.tasks.par_for_chunks_mut(", "each_chunk("),
    ("std.tasks.par_map_dynamic(slices, 1, ", "each_ladder(slices, "),
    ("provide { std.tasks.PoolTasks } {", "if true {"),
    (" needs { std.tasks.Tasks }", ""),
    # There is no BLAS: dense.blood has a plain product. The wrapper draws the resamples in small batches.
    ("provide { std.tasks.PoolTasks, Cblas } {", "if true {"),
    (" needs { std.tasks.Tasks, Cblas }", ""),
    (" needs { Cblas }", ""),
    ("COST_PRODUCT: f64 = 0.02", "COST_PRODUCT: f64 = 0.1"),
    ('@export("gsa_bootstrap")\n', ""),
    ("namespace gsablood", "namespace gsawasm"),
]
PACKAGE = 'Package {\n    name: "gsawasm"\n    version: "0.1.0"\n    ffi: Ffi { symbols: ["gsa_*"] }\n}\n'
# Zig brings the compiler and the linker. Apple's clang cannot compile for WebAssembly, and another
# clang on the computer would give another file.
TOOL = '#!/bin/sh\nexec "$JAXGSA_BLOOD_PYTHON" -m ziglang {} "$@"\n'


def unfuse(text: str) -> str:
    """Turn every ``a.fma(b, c)`` into ``(a * (b) + c)``.

    WebAssembly has no fused multiply-add. Blood would compute it in software, which is slow.

    Args:
        text: Blood source.

    Returns:
        The source without ``.fma``.
    """
    while (at := text.rfind(".fma(")) >= 0:
        start, depth = at, 0
        while depth or text[start - 1].isalnum() or text[start - 1] in "_)":
            start -= 1
            depth += {")": 1, "(": -1}.get(text[start], 0)
        end, depth, comma = at + 5, 0, 0
        while depth or text[end] != ")":
            depth += {"(": 1, ")": -1}.get(text[end], 0)
            comma = end if text[end] == "," and not depth else comma
            end += 1
        product = f"{text[start:at]} * ({text[at + 5 : comma]})"
        text = f"{text[:start]}({product} + {text[comma + 2 : end]}){text[end + 1 :]}"
    return text


def main() -> None:
    """Build the module."""
    os.environ["PATH"] = f"{os.environ['PATH']}{os.pathsep}{Path.home() / '.blood/bin'}"
    blood = shutil.which("blood")
    if blood is None:
        sys.exit("Blood is missing; see README.md")
    out = HERE / "wasm"
    out.mkdir(exist_ok=True)
    for notice in ("LICENSE", "THIRD-PARTY-NOTICES.md", "UNICODE-LICENSE.txt"):
        shutil.copy(toolchain_folder(Path(blood)) / notice, out / f"Blood-{notice}")
    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary) / "gsawasm"
        shutil.copytree(HERE / "kernels", stage)
        (stage / "package.blood").write_text(PACKAGE)
        for name in SHARED:
            text = (HERE.parent / "kernels" / f"{name}.blood").read_text()
            for old, new in RULES:
                text = text.replace(old, new)
            (stage / f"{name}.blood").write_text(unfuse(text))
        tools = {name: Path(temporary) / name for name in ("clang", "wasm-ld")}
        for name, path in tools.items():
            path.write_text(TOOL.format(name))
            path.chmod(0o755)
        target = ("--target", "wasm32-unknown-unknown", "--emit", "cdylib")
        run(
            *(blood, "build", ".", *target, "-o", str(out / "jaxgsa_blood.wasm")),
            folder=stage,
            BLOOD_CACHE_DIR=str(Path(temporary) / "cache"),
            BLOOD_CC=str(tools["clang"]),
            BLOOD_WASM_LD=str(tools["wasm-ld"]),
            JAXGSA_BLOOD_PYTHON=sys.executable,
        )


if __name__ == "__main__":
    main()
