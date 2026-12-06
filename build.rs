use std::env;
use std::path::Path;

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_embedded_daspr)");

    let feature_enabled = env::var_os("CARGO_FEATURE_EMBEDDED_DASPR").is_some();
    if !feature_enabled {
        return;
    }

    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
    let src_dir = env::var("DASPR_SRC_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| Path::new(&manifest_dir).join("third_party/dASPR/src"));
    let cpp_dir = Path::new(&manifest_dir).join("cpp");

    let core_sources = [
        "AAName.cpp",
        "Utility.cpp",
        "Structure.cpp",
        "RotamerBuilder.cpp",
        "SelfEnergy.cpp",
        "PairEnergy.cpp",
    ];
    let search_src = src_dir.join("Search.cpp");

    let all_present = core_sources.iter().all(|f| src_dir.join(f).is_file())
        && search_src.is_file()
        && cpp_dir.join("daspr_ffi.cpp").is_file();
    if !all_present {
        println!(
            "cargo:warning=embedded-daspr feature enabled but C++ sources not found at {}; building subprocess-only fallback",
            src_dir.display()
        );
        return;
    }

    println!("cargo:rerun-if-env-changed=DASPR_SRC_DIR");
    println!("cargo:rerun-if-changed={}", cpp_dir.join("daspr_ffi.h").display());
    println!("cargo:rerun-if-changed={}", cpp_dir.join("daspr_ffi.cpp").display());
    println!("cargo:rerun-if-changed={}", search_src.display());

    // Compile FFI wrapper and Search.cpp without -ffast-math so IEEE NaN/Inf checks remain exact.
    let mut ffi_build = cc::Build::new();
    ffi_build
        .cpp(true)
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-O3")
        .flag_if_supported("-w")
        .define("DASPR_QUIET", None)
        .define("DASPR_LIBRARY_MODE", None)
        .include(&src_dir)
        .include(&cpp_dir)
        .file(cpp_dir.join("daspr_ffi.cpp"))
        .file(&search_src);
    ffi_build.compile("daspr_ffi");

    // Compile core geometry and energy kernels with -ffast-math matching upstream dASPR.
    let mut core_build = cc::Build::new();
    core_build
        .cpp(true)
        .flag_if_supported("-std=c++17")
        .flag_if_supported("-O3")
        .flag_if_supported("-ffast-math")
        .flag_if_supported("-w")
        .define("DASPR_QUIET", None)
        .define("DASPR_LIBRARY_MODE", None)
        .include(&src_dir)
        .include(&cpp_dir);

    for f in &core_sources {
        let p = src_dir.join(f);
        println!("cargo:rerun-if-changed={}", p.display());
        core_build.file(p);
    }
    core_build.compile("daspr_core");

    println!("cargo:rustc-cfg=has_embedded_daspr");
}
