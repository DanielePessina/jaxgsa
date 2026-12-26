use std::env;

/// Link the BLAS and LAPACK library of the target: Accelerate on macOS, OpenBLAS on Linux and
/// Windows.
fn main() {
    // Without this, a build after `cargo clippy` would keep the clippy run's empty search path.
    println!("cargo:rerun-if-env-changed=JAXGSA_OPENBLAS_DIR");
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "macos" => {
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        "linux" | "windows" => {
            if let Ok(dir) = env::var("JAXGSA_OPENBLAS_DIR") {
                println!("cargo:rustc-link-search=native={dir}");
            }
            println!("cargo:rustc-link-lib=dylib=scipy_openblas");
            // Windows has no rpath. The Python loader searches the folder of the engine.
            if target_os == "linux" {
                println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
            }
        }
        _ => {}
    }
}
