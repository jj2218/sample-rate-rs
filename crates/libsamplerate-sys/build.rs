//! Compiles libsamplerate 0.2.2 (`.cache/libsamplerate/`: run `just libsamplerate`) as the
//! sample-rate port's oracle: strict IEEE float. `-ffp-contract=off` keeps the source order (gcc
//! contracts by default in GNU C: aarch64 -O2 and x86-64-v3 builds fuse multiply-adds and change
//! every output); `-mno-fma` on x86-64 as in aotuv-sys. Measured before the port (2026-11-21,
//! in the development repository): x86-64 -O0…-O3 and aarch64 uncontracted give the
//! same 60 hashes; `tests/oracle.rs` pins them.
//!
//! On x86-64 two more copies, the speed bar, each linked into one relocatable object whose only
//! globals are its public API renamed `<prefix>_src_*` (`objcopy`): `deb`, Debian's flags (`-O2
//! -g -fstack-protector-strong -Wformat -D_FORTIFY_SOURCE=2`, what distro users link), and `v3`,
//! `-O3 -march=x86-64-v3` (the fastest C; contracted, so not exact).
use std::path::{Path, PathBuf};
use std::process::Command;

/// The gitignored `.cache/` of this checkout, or of the main checkout when building in a
/// `git worktree`.
fn cache_dir() -> PathBuf {
    let ws = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    if ws.join(".cache/libsamplerate").exists() {
        return ws.join(".cache");
    }
    let out = Command::new("git")
        .args(["rev-parse", "--path-format=absolute", "--git-common-dir"])
        .current_dir(&ws)
        .output()
        .ok()
        .filter(|o| o.status.success());
    match out {
        Some(o) => PathBuf::from(String::from_utf8_lossy(&o.stdout).trim())
            .parent()
            .map_or_else(|| ws.join(".cache"), |main| main.join(".cache")),
        None => ws.join(".cache"),
    }
}

include!("../../scripts/strict_c.rs");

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
    let root = cache_dir().join("libsamplerate/libsamplerate-0.2.2");
    assert!(
        root.join("src/src_sinc.c").exists(),
        "libsamplerate not found at {}: run `just libsamplerate`",
        root.display()
    );
    let x86 = std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64");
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
    if x86 {
        let mut deb = build(&root);
        deb.opt_level(2)
            .debug(true)
            .flag("-fstack-protector-strong")
            .flag("-Wformat")
            .define("_FORTIFY_SOURCE", "2");
        speed_copy(&deb, "deb");
        let mut v3 = build(&root);
        v3.opt_level(3).flag("-march=x86-64-v3");
        speed_copy(&v3, "v3");
    }
    println!("cargo::rustc-check-cfg=cfg(lsr_deb)");
    println!("cargo::rustc-check-cfg=cfg(lsr_v3)");
    println!("cargo:rerun-if-env-changed=OBJCOPY");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/shim.c");
    println!("cargo:rerun-if-changed={}", root.display());
}

/// `libsamplerate<prefix>.a`: the copy linked into one relocatable object whose only globals are
/// `<prefix>_src_*`, and `cfg(lsr_<prefix>)`. Benchmark-only: without GCC and binutils it is
/// skipped with a warning, and the oracle still builds.
fn speed_copy(b: &cc::Build, prefix: &str) {
    warn_user_cflags(prefix);
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cc = b.get_compiler();
    if !cc.is_like_gnu() {
        println!("cargo:warning={prefix} copy skipped: its relocatable link needs GCC");
        return;
    }
    let objs = b.compile_intermediates();
    let merged = out.join(format!("samplerate{prefix}.o"));
    let ok = |c: &mut Command| c.status().is_ok_and(|s| s.success());
    let mut link = Command::new(cc.path());
    link.args(["-r", "-nostdlib", "-o"])
        .arg(&merged)
        .args(&objs);
    let objcopy = std::env::var("OBJCOPY").unwrap_or_else(|_| "objcopy".into());
    let mut rename = Command::new(&objcopy);
    let mut keep = Command::new(&objcopy);
    for f in API {
        rename.arg(format!("--redefine-sym={f}={prefix}_{f}"));
        keep.arg(format!("--keep-global-symbol={prefix}_{f}"));
    }
    rename.arg(&merged);
    keep.arg(&merged);
    let lib = out.join(format!("libsamplerate{prefix}.a"));
    let _ = std::fs::remove_file(&lib);
    let mut ar = b.get_archiver();
    ar.arg("crs").arg(&lib).arg(&merged);
    for (step, c) in [
        ("relocatable link", &mut link),
        ("objcopy rename", &mut rename),
        ("objcopy keep", &mut keep),
        ("ar", &mut ar),
    ] {
        if !ok(c) {
            println!("cargo:warning={prefix} copy skipped: {step} failed");
            return;
        }
    }
    println!("cargo:rustc-link-lib=static=samplerate{prefix}");
    println!("cargo:rustc-cfg=lsr_{prefix}");
}
