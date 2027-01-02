# sample-rate-rs

Audio sample rate conversion (resampling) in pure Rust, no C compiler or CMake: a port of
libsamplerate 0.2.2 (Secret Rabbit Code) whose output is bit for bit the C's.

```sh
cargo add sample-rate
```

| crate | |
|---|---|
| [`sample-rate`](crates/sample-rate) | libsamplerate's five converters (best, medium and fastest sinc, zero-order hold, linear), any channel count, ratios 1/256 to 256, varispeed; the full, simple (`convert_into`) and callback APIs. Bit-identical with libsamplerate built strict-IEEE, on x86-64 and aarch64. [README: example, results, scope](crates/sample-rate/README.md) |
| `libsamplerate-sys` | test-only (not published): libsamplerate 0.2.2 as the oracle (strict IEEE: `-fno-fast-math -ffp-contract=off`), plus the speed baselines (Debian's flags and `-O3 -march=x86-64-v3`), compiled from the pinned release tarball |

No dependencies. Measured results, each with the command that reproduces it:
[`docs/RESULTS.md`](docs/RESULTS.md).

## Development
Needs a stable Rust toolchain (pinned in `rust-toolchain.toml`, installed by rustup), [`just`](https://github.com/casey/just),
a C compiler, `objcopy` (binutils), `curl`, `xz` and `python3`.

```sh
just check     # the full gate: guard, fmt, clippy, docs, tests against libsamplerate
just conform   # bit-exactness vs libsamplerate (process, callback and simple APIs), one summary line
just bench     # ms per pass, Rust vs libsamplerate (Debian's flags and -march=x86-64-v3)
just --list    # everything else (fuzz, perf, ...)
```

**Oracle.** The tests compare against libsamplerate 0.2.2 (BSD-2-Clause, its release tarball),
built without `-ffast-math` or floating-point contraction so its output is the same on every
CPU. `just check` downloads it on first use into the gitignored `.cache/` and verifies it
against a pinned SHA-256. The converters are ported from libsamplerate.

**CI** runs what builds without the download, and the tests against libsamplerate; run
`just check` locally before a pull request.

**Releases** are published from a private development repository, one commit per release.
Pull requests are welcome: an accepted change is applied there with the same paths, credited
with `Co-authored-by`, and ships with the next release; the pull request is then closed with a
link to it.

## License
BSD-2-Clause ([LICENSE](LICENSE)), as libsamplerate; attribution in
[`crates/sample-rate/NOTICE`](crates/sample-rate/NOTICE).
