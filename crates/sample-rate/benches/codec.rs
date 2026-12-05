//! Converter speed: Rust vs libsamplerate 0.2.2 built with Debian's flags ("deb": `-O2`, what
//! distro users link; the speed bar) and at `-O3 -march=x86-64-v3` ("v3": the fastest C,
//! contracted), from `libsamplerate-sys`. Each mode is one converter × channel count (`best1`
//! … `lin8`: 1, 2, 4, 6, 8 channels): 2 s of 44.1 kHz noise plus a sine converted to 48 kHz
//! (`BENCH_RATIO`: another ratio) through the full API (`src_process`), 1024 input frames per
//! call, then flushed (`end_of_input`). The Rust output is asserted equal to the strict C's
//! first. Columns after Rust/deb (which `just bench`'s `AB=` reads) only append.
//! `BENCH_MODE=<mode>`: one mode. Run via `CRATE=sample-rate just bench` (pins one core).
//! Prints ms per pass (best of BENCH_REPS, default 15, and of as many more as fit 0.25 s) and
//! the Rust side's input Msamples/s per channel.

use libsamplerate_sys as c;
use sample_rate::{ConverterType, Resampler};
use std::hint::black_box;
use std::time::Instant;

const RATE_IN: f64 = 44_100.0;
/// `BENCH_RATIO=<output/input>` (default 48000/44100, upsampling; e.g. 0.91875 down).
fn ratio() -> f64 {
    std::env::var("BENCH_RATIO")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(48_000.0 / RATE_IN)
}
const FRAMES: usize = 88_200;
const CHUNK: usize = 1024;
const CONVERTERS: [(&str, ConverterType); 5] = [
    ("best", ConverterType::SincBestQuality),
    ("med", ConverterType::SincMediumQuality),
    ("fast", ConverterType::SincFastest),
    ("zoh", ConverterType::ZeroOrderHold),
    ("lin", ConverterType::Linear),
];

fn reps() -> usize {
    std::env::var("BENCH_REPS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(15)
}

fn wanted(name: &str) -> bool {
    std::env::var("BENCH_MODE").map_or(true, |m| m == name)
}

/// `BENCH_IMPL=rust|deb|v3|none`: only that implementation is timed, `reps()` passes exactly
/// (instruction counting: `AB=<ref> COUNT=1 just bench`); `none`: the setup alone.
fn timed(which: &str) -> bool {
    std::env::var("BENCH_IMPL").map_or(true, |i| i == which)
}

/// The best of `reps()` passes, and (without `BENCH_IMPL`) of more until 0.25 s have run (a 1 ms
/// pass needs hundreds).
fn best<F: FnMut()>(mut f: F) -> f64 {
    let floor = if std::env::var("BENCH_IMPL").is_ok() {
        0.0
    } else {
        0.25
    };
    let (start, mut min, mut n) = (Instant::now(), f64::INFINITY, 0);
    while n < reps() || start.elapsed().as_secs_f64() < floor {
        let t = Instant::now();
        f();
        min = min.min(t.elapsed().as_secs_f64());
        n += 1;
    }
    min
}

/// Interleaved input: per channel a sine (its own frequency) plus LCG noise, about −6 dBFS.
fn input(ch: usize) -> Vec<f32> {
    let mut s = 0x1234_5678u32;
    (0..FRAMES * ch)
        .map(|i| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5;
            let (n, c) = ((i / ch) as f64, (i % ch) as f64);
            let sine = (n * (440.0 + 110.0 * c) * std::f64::consts::TAU / RATE_IN).sin();
            (0.4 * sine) as f32 + 0.1 * noise
        })
        .collect()
}

/// The streaming loop over one `step(input, output, end_of_input) -> (frames used, frames
/// generated)`: `CHUNK` frames per call, the rest of the output buffer flushed at the end.
fn drive(
    ch: usize,
    pcm: &[f32],
    out: &mut Vec<f32>,
    mut step: impl FnMut(&[f32], &mut [f32], bool) -> (usize, usize),
) {
    out.clear();
    let mut buf = vec![0.0f32; ((CHUNK as f64 * ratio().max(1.0)) as usize * 3 + 16) * ch];
    let mut pos = 0;
    loop {
        let end = (pos + CHUNK * ch).min(pcm.len());
        let eoi = end == pcm.len();
        let (used, made) = step(&pcm[pos..end], &mut buf, eoi);
        out.extend_from_slice(&buf[..made * ch]);
        pos += used * ch;
        if eoi && made == 0 && pos == pcm.len() {
            break;
        }
    }
}

fn rust(conv: ConverterType, ch: usize, pcm: &[f32], out: &mut Vec<f32>) {
    let (mut r, ratio) = (Resampler::new(conv, ch).unwrap(), ratio());
    drive(ch, pcm, out, |i, o, eoi| {
        let p = r.process(i, o, ratio, eoi).unwrap();
        (p.input_frames_used, p.output_frames_gen)
    });
}

#[allow(unsafe_code)]
fn c_run(api: c::Api, conv: ConverterType, ch: usize, pcm: &[f32], out: &mut Vec<f32>) {
    let (mut err, ratio) = (0, ratio());
    // SAFETY: a valid converter and channel count; the state is deleted below.
    let st = unsafe { (api.new)(conv.index(), ch as i32, &mut err) };
    assert!(!st.is_null(), "src_new: error {err}");
    drive(ch, pcm, out, |i, o, eoi| {
        let mut d = c::SrcData {
            data_in: i.as_ptr(),
            data_out: o.as_mut_ptr(),
            input_frames: (i.len() / ch) as _,
            output_frames: (o.len() / ch) as _,
            input_frames_used: 0,
            output_frames_gen: 0,
            end_of_input: eoi.into(),
            src_ratio: ratio,
        };
        // SAFETY: the buffers outlive the call and hold the frame counts given.
        let e = unsafe { (api.process)(st, &mut d) };
        assert_eq!(e, 0, "src_process");
        (d.input_frames_used as usize, d.output_frames_gen as usize)
    });
    // SAFETY: created above, deleted once.
    unsafe { (api.delete)(st) };
}

fn main() {
    let modes: Vec<(String, ConverterType, usize)> = CONVERTERS
        .iter()
        .flat_map(|&(n, c)| [1, 2, 4, 6, 8].map(|ch| (format!("{n}{ch}"), c, ch)))
        .collect();
    if let Ok(m) = std::env::var("BENCH_MODE")
        && !modes.iter().any(|p| p.0 == m)
    {
        let names: Vec<&str> = modes.iter().map(|m| m.0.as_str()).collect();
        eprintln!("bench: unknown BENCH_MODE '{m}' ({})", names.join(" "));
        std::process::exit(2);
    }
    let which = std::env::var("BENCH").unwrap_or_default();
    if !["", "enc", "dec"].contains(&which.as_str()) {
        eprintln!("bench: unknown BENCH '{which}' (the converter is both sides)");
        std::process::exit(2);
    }
    println!(
        "mode   {:>9} {:>9} {:>8} {:>9} {:>8} {:>10}",
        "rust ms", "deb ms", "speedup", "v3 ms", "speedup", "rust Ms/s"
    );
    let (mut tot, mut samples) = ([0.0; 3], 0.0);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for (name, conv, ch) in modes.iter().filter(|m| wanted(&m.0)) {
        let pcm = input(*ch);
        rust(*conv, *ch, &pcm, &mut a);
        c_run(c::STRICT, *conv, *ch, &pcm, &mut b);
        assert!(
            a.iter()
                .map(|x| x.to_bits())
                .eq(b.iter().map(|x| x.to_bits())),
            "{name}: Rust differs from the strict C"
        );
        let t = [
            if timed("rust") {
                best(|| rust(*conv, *ch, black_box(&pcm), &mut a))
            } else {
                f64::NAN
            },
            match c::DEB {
                Some(api) if timed("deb") => {
                    best(|| c_run(api, *conv, *ch, black_box(&pcm), &mut b))
                }
                _ => f64::NAN,
            },
            match c::v3() {
                Some(api) if timed("v3") => {
                    best(|| c_run(api, *conv, *ch, black_box(&pcm), &mut b))
                }
                _ => f64::NAN,
            },
        ];
        row(name, t, FRAMES as f64);
        for i in 0..3 {
            tot[i] += t[i];
        }
        samples += FRAMES as f64;
    }
    if std::env::var("BENCH_MODE").is_err() {
        row("all", tot, samples);
        println!(
            "({FRAMES} frames 44.1 kHz at ratio {:.5} per mode, {CHUNK} per call, \
             best of >= {} and 0.25 s)",
            ratio(),
            reps()
        );
    }
}

/// One row: ms per pass of Rust, deb and v3, the speedups (C time / Rust time), and the Rust
/// side's input Msamples/s per channel.
fn row(name: &str, t: [f64; 3], frames: f64) {
    let ms = t.map(|v| v * 1e3);
    println!(
        "{name:<6} {:>9.2} {:>9.2} {:>7.2}x {:>9.2} {:>7.2}x {:>10.2}",
        ms[0],
        ms[1],
        t[1] / t[0],
        ms[2],
        t[2] / t[0],
        frames / t[0] / 1e6
    );
}
