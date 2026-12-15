//! Compiles the OptiX shim when the OptiX headers are there (references/optix-dev). Without them
//! the runtime still builds, only `gpu.scene` is missing.

use std::path::Path;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(optix)");
    println!("cargo:rerun-if-changed=src/optix.cpp");
    let include = Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("references/optix-dev/include");
    if !cfg!(windows) || !include.join("optix.h").exists() {
        return;
    }
    cc::Build::new().cpp(true).std("c++17").file("src/optix.cpp").include(&include).warnings(false).compile("lg_optix");
    println!("cargo:rustc-link-lib=advapi32");
    println!("cargo:rustc-link-lib=cfgmgr32");
    println!("cargo:rustc-cfg=optix");
}
