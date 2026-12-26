use std::env;

/// Link the BLAS and LAPACK library of the target: Accelerate on macOS, OpenBLAS on Linux.
fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "macos" => {
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        "linux" => {
            if let Ok(dir) = env::var("JAXGSA_OPENBLAS_DIR") {
                println!("cargo:rustc-link-search=native={dir}");
            }
            println!("cargo:rustc-link-lib=dylib=scipy_openblas");
            println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN");
        }
        _ => {}
    }
}
