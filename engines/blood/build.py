# /// script
# requires-python = ">=3.12"
# dependencies = ["ziglang==0.17.1"]
# ///
"""Build the compiled engine and the jaxgsa wheel of one platform.

Usage: ``uv run --script build.py [macos-arm64 | linux-x86_64 | linux-arm64]``. The Linux ones build
on a Mac too. It needs Blood and clang, see README.md.
"""

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGE, NOTICES = ROOT / "src/jaxgsa/_engines/blood", HERE / "licenses"
# Blood's target, the wheel's tag and, for OpenBLAS on Linux, uv's platform and the wheel's hash.
# Blood 0.0.23 needs macOS 14.4, and pip has no tag for 14.4: a wheel for 14.0 would not load on 14.0
# to 14.3. The glibc version is that of jaxlib. Other systems get the pure Python wheel.
PLATFORMS = {
    "macos-arm64": ("aarch64-apple-darwin", "macosx_15_0_arm64", None, None),
    "linux-x86_64": (
        "x86_64-unknown-linux-gnu",
        "manylinux_2_27_x86_64",
        "x86_64-manylinux_2_28",
        "b55275763ab5653836fd8fe309792a1d47aa92baccb894471db327a6b0613def",
    ),
    "linux-arm64": (
        "aarch64-unknown-linux-gnu",
        "manylinux_2_27_aarch64",
        "aarch64-manylinux_2_28",
        "95041a3b7d184e3e86966f03b0b5be9bc9e1a640492bdb5c96a9a2033c2b473f",
    ),
}
# Another version can need another macOS or other options. blood-engine.yml names it too.
BLOOD_VERSION = "0.0.23"
OPENBLAS = "scipy-openblas32==0.3.34.481.7"
BLAS_NAME = re.compile(r"\b(cblas_[ds]\w+|[ds](?:potrf|syev|geqrf|ormqr|orgqr)_)\b")

SINGLE_MODULES = ("rows", "check", "point", "boot", "summary", "kde", "series", "borgonovo", "blas", "pce", "pce_fit")
SINGLE_RULES = [
    ("std.simd.f64x4", "std.simd.f32x8"),
    ("/ 4 * 4", "/ 8 * 8"),
    ("s += 4", "s += 8"),
    ("j += 4", "j += 8"),
    # The exponential works on the bits of the number, so its constants differ.
    ("EXP_ROUND: f64 = 6755399441055744.0", "EXP_ROUND: f64 = 12582912.0"),
    ("LN2_HIGH: f64 = 0.6931471803691238", "LN2_HIGH: f64 = 0.693359375"),
    ("LN2_LOW: f64 = 1.9082149292705877e-10", "LN2_LOW: f64 = -2.12194440e-4"),
    ("EXP_BIAS: u64 = 1023", "EXP_BIAS: u32 = 127"),
    ("EXP_SHIFT: u64 = 52", "EXP_SHIFT: u32 = 23"),
    ("LANES: u64 = 4", "LANES: u64 = 8"),
    # exp(-6^2 / 2) is 2e-8, and exponents must stay below 87.
    ("REACH: f64 = 8.5", "REACH: f64 = 6.0"),
    ("HALF: f64 = 20.0", "HALF: f64 = 5.0"),
    # jaxgsa's float32 default is an absolute ridge. Zero means its float64 rule.
    ("REFINE_BELOW: f64 = 0.0", "REFINE_BELOW: f64 = 1e-2"),
    ("VERY_LARGE: f64 = 3.940200619639448e+115", "VERY_LARGE: f64 = 281474976710656.0"),
    ("SCALE_DOWN: f64 = 2.191809349008403e-193", "SCALE_DOWN: f64 = 8.271806125530277e-25"),
    # The largest float32 below 1, and no second leave-one-out fit.
    ("LEVERAGE_GAP: f64 = 1e-13", "LEVERAGE_GAP: f64 = 5.9604645e-8"),
    ("LOO_GATE: f64 = 1e-6", "LOO_GATE: f64 = 0.0"),
    ("FIXED_RIDGE: f64 = 0.0", "FIXED_RIDGE: f64 = 1e-8"),
    ("RIDGE_LIMIT: f64 = 1e5", "RIDGE_LIMIT: f64 = 100.0"),
    ("f64", "f32"),
    *[
        (f"d{name}", f"s{name}")
        for name in ("gemm", "gemv", "syrk", "trsm", "trmm", "symm", "potrf", "syev", "geqrf", "ormqr", "orgqr")
    ],
    ('"gsa_', '"gsa32_'),
    ("namespace gsablood", "namespace gsablood.single"),
    # Rounding is 2^29 times larger, so the exact constant test starts earlier.
    ("TINY_POINT: f32 = 1e-20", "TINY_POINT: f32 = 1e-8"),
    ("TINY_DRAW: f32 = 1e-9", "TINY_DRAW: f32 = 1e-2"),
]


def stage_sources(stage: Path, linux: bool) -> None:
    """Write the sources that Blood compiles.

    Args:
        stage: Empty folder to fill.
        linux: Whether to use the names of the OpenBLAS build, which start with ``scipy_``.
    """
    # Versions of Blood before 0.0.23 left a cache folder there.
    shutil.copytree(HERE / "kernels", stage, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".blood"))
    (stage / "single").mkdir()
    matched = [False] * len(SINGLE_RULES)
    for name in SINGLE_MODULES:
        text = (stage / f"{name}.blood").read_text()
        for index, (old, new) in enumerate(SINGLE_RULES):
            if old in text:
                matched[index] = True
            text = text.replace(old, new)
        (stage / "single" / f"{name}.blood").write_text(text)
    unmatched = [old for (old, _), hit in zip(SINGLE_RULES, matched, strict=True) if not hit]
    if unmatched:
        sys.exit("these float32 substitutions matched no kernel source: " + ", ".join(repr(old) for old in unmatched))
    if linux:
        for path in stage.rglob("*.blood"):
            path.write_text(BLAS_NAME.sub(r"scipy_\1", path.read_text()))


def fetch_openblas(folder: Path, uv_platform: str, digest: str) -> tuple[Path, Path]:
    """Download the OpenBLAS that SciPy's developers publish.

    Args:
        folder: Folder to unpack it in.
        uv_platform: Platform by uv's name.
        digest: SHA-256 of the wheel.

    Returns:
        The library and its licence.
    """
    folder.mkdir()
    wanted = folder / "requirements.txt"
    wanted.write_text(f"{OPENBLAS} --hash=sha256:{digest}\n")
    run(
        *(
            "uv",
            "pip",
            "install",
            "--quiet",
            "--no-deps",
            "--require-hashes",
            "--only-binary=:all:",
        ),
        *("--python-platform", uv_platform, "--target", str(folder / "wheel"), "-r", str(wanted)),
    )
    (library,) = folder.glob("wheel/scipy_openblas32/lib/libscipy_openblas.so")
    (licence,) = folder.glob("wheel/*.dist-info/licenses/LICENSE.txt")
    return library, licence


def run(*command: str, folder: Path = HERE, **env: str) -> None:
    """Run a command and stop on failure.

    Args:
        *command: The command.
        folder: Folder to run it in.
        **env: Variables to add to the environment.
    """
    subprocess.run(command, check=True, cwd=folder, env=os.environ | env)


def main(name: str) -> None:
    """Build the library and the wheel.

    Args:
        name: A key of ``PLATFORMS``.
    """
    target, tag, uv_platform, digest = PLATFORMS[name]
    os.environ["PATH"] = f"{os.environ['PATH']}{os.pathsep}{Path.home() / '.blood/bin'}"
    blood = shutil.which("blood")
    if blood is None:
        sys.exit("Blood is missing; see README.md")
    toolchain = toolchain_folder(Path(blood))
    for old in [*PACKAGE.glob("*.so"), *PACKAGE.glob("*.dylib"), *NOTICES.glob("*")]:
        old.unlink()
    NOTICES.mkdir(exist_ok=True)
    for notice in ("LICENSE", "THIRD-PARTY-NOTICES.md", "UNICODE-LICENSE.txt"):
        shutil.copy(toolchain / notice, NOTICES / f"Blood-{notice}")
    with tempfile.TemporaryDirectory() as temporary:
        stage = Path(temporary) / "gsablood"
        stage_sources(stage, linux=uv_platform is not None)
        # The version in the wheel's tag. Blood takes 15.0 without a warning if this is below 14.4.
        env = {"MACOSX_DEPLOYMENT_TARGET": "15.0"}
        suffix = "dylib"
        if uv_platform and digest:
            library, licence = fetch_openblas(Path(temporary) / "openblas", uv_platform, digest)
            (stage / "lib").mkdir()
            for folder in (stage / "lib", PACKAGE):
                shutil.copy(library, folder)
            shutil.copy(licence, NOTICES / "OpenBLAS-LICENSE.txt")
            zig = find_spec("ziglang")
            assert zig is not None and zig.origin is not None
            shutil.copy(Path(zig.origin).with_name("LICENSE"), NOTICES / "Zig-LICENSE.txt")
            env = {"BLOOD_CC": str(HERE / "linux_cc.sh"), "JAXGSA_BLOOD_PYTHON": sys.executable}
            suffix = "so"
        out = PACKAGE / f"libjaxgsa_blood.{suffix}"
        run(
            blood,
            "build",
            ".",
            "--emit",
            "cdylib",
            "--target",
            target,
            "-o",
            str(out),
            folder=stage,
            # Else every build leaves a cache in the user's folder, because the stage is new each time.
            BLOOD_CACHE_DIR=str(Path(temporary) / "cache"),
            **env,
        )
    run("uv", "build", "--wheel", "--out-dir", str(ROOT / "dist"), str(ROOT), JAXGSA_ENGINE_TAG=tag)


def toolchain_folder(blood: Path) -> Path:
    """Check the version of Blood and return the folder of its release, which holds its licences.

    Args:
        blood: The ``blood`` program or launcher.

    Returns:
        The folder.
    """
    version = subprocess.run([blood, "--version"], check=True, capture_output=True, text=True)
    (number,) = re.findall(r"\d+\.\d+\.\d+", version.stdout)[:1]
    if number != BLOOD_VERSION:
        sys.exit(f"{blood} is Blood {number}, but this build needs {BLOOD_VERSION}; see README.md")
    for folder in (blood.resolve().parent, Path.home() / f".blood/toolchains/v{number}"):
        if (folder / "THIRD-PARTY-NOTICES.md").exists():
            return folder
    sys.exit(f"The licences of Blood {number} are missing")


if __name__ == "__main__":
    here = {"Darwin": "macos", "Linux": "linux"}.get(platform.system(), "")
    main(sys.argv[1] if len(sys.argv) > 1 else f"{here}-{platform.machine().replace('aarch64', 'arm64')}")
