//! Compiles libsamplerate 0.2.2 (`.cache/libsamplerate/`: run `just libsamplerate`) as the
//! sample-rate port's oracle: strict IEEE float. `-ffp-contract=off` keeps the source order (gcc
//! contracts by default in GNU C: aarch64 -O2 and x86-64-v3 builds fuse multiply-adds and change
//! every output); `-mno-fma` on x86-64 as in aotuv-sys. Measured before the port (2026-11-21,
//! in the development repository): x86-64 -O0…-O3 and aarch64 uncontracted give the
//! same 60 hashes; `tests/oracle.rs` pins them.
//!
//! On x86-64 and aarch64 two more copies, the speed bar, each linked into one relocatable object
//! whose only globals are its public API renamed `<prefix>_src_*` (`objcopy`): `deb`, Debian's
//! flags (`-O2 -g -fstack-protector-strong -Wformat -D_FORTIFY_SOURCE=2`, what distro users
//! link), and `v3`, the fastest C: `-O3 -march=x86-64-v3`, on aarch64 `-O3` (NEON and FMA are its
//! baseline). Contracted, so not exact: `v3`, and on aarch64 `deb` too.
use std::path::Path;

#[allow(dead_code)] // each build uses a part
mod sys_build {
    include!("../../scripts/sys_build.rs");
}
use sys_build::*;

/// The public API (`include/samplerate.h`), the globals each speed copy keeps (prefixed).
const API: &[&str] = &[
    "src_new",
    "src_clone",
    "src_callback_new",
    "src_delete",
    "src_process",
    "src_callback_read",
    "src_simple",
    "src_get_name",
    "src_get_description",
    "src_get_version",
    "src_set_ratio",
    "src_get_channels",
    "src_reset",
    "src_is_valid_ratio",
    "src_error",
    "src_strerror",
    "src_short_to_float_array",
    "src_float_to_short_array",
    "src_int_to_float_array",
    "src_float_to_int_array",
];

/// The library's sources and configuration (CMake's defaults: every converter on, no clipping
/// shortcut), without `HAVE_CONFIG_H`.
fn build(root: &Path) -> cc::Build {
    let mut b = cc::Build::new();
    b.include(root.join("include"))
        .include(root.join("src"))
        .define("ENABLE_SINC_BEST_CONVERTER", "1")
        .define("ENABLE_SINC_MEDIUM_CONVERTER", "1")
        .define("ENABLE_SINC_FAST_CONVERTER", "1")
        .define("HAVE_STDBOOL_H", "1")
        .define("CPU_CLIPS_POSITIVE", "0")
        .define("CPU_CLIPS_NEGATIVE", "0")
        .define("PACKAGE", "\"libsamplerate\"")
        .define("VERSION", "\"0.2.2\"")
        .warnings(false);
    for s in ["samplerate", "src_sinc", "src_linear", "src_zoh"] {
        b.file(root.join(format!("src/{s}.c")));
    }
    b
}

fn main() {
    let root = cache_dir("libsamplerate").join("libsamplerate/libsamplerate-0.2.2");
    assert!(
        root.join("src/src_sinc.c").exists(),
        "libsamplerate not found at {}: run `just libsamplerate`",
        root.display()
    );
    // (on every target: `speed_copy` runs on x86-64 and aarch64 only)
    println!("cargo::rustc-check-cfg=cfg(lsr_deb, lsr_v3)");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let x86 = arch == "x86_64";
    let mut b = build(&root);
    b.file("src/shim.c")
        .opt_level(3)
        .flag("-fno-fast-math")
        .flag("-ffp-contract=off");
    if x86 {
        b.flag("-mno-fma");
    }
    assert_strict(&b);
    b.compile("samplerate");
    if x86 || arch == "aarch64" {
        let mut deb = build(&root);
        deb.opt_level(2)
            .debug(true)
            .flag("-fstack-protector-strong")
            .flag("-Wformat")
            .define("_FORTIFY_SOURCE", "2");
        speed_copy_of(&deb, "deb");
        let mut v3 = build(&root);
        v3.opt_level(3);
        if x86 {
            v3.flag("-march=x86-64-v3");
        }
        speed_copy_of(&v3, "v3");
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/shim.c");
    println!("cargo:rerun-if-changed={}", root.display());
}

/// `libsamplerate<prefix>.a` (benchmark-only): only the public API global, renamed
/// `<prefix>_src_*`; `cfg(lsr_<prefix>)`.
fn speed_copy_of(b: &cc::Build, prefix: &str) {
    let syms: Vec<(String, String)> = API
        .iter()
        .map(|f| (f.to_string(), format!("{prefix}_{f}")))
        .collect();
    let (lib, cfg) = (format!("samplerate{prefix}"), format!("lsr_{prefix}"));
    speed_copy(b, prefix, &lib, &cfg, &["-nostdlib"], &syms);
}
