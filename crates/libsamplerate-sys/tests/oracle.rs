//! The oracle build reproduces the 60 output hashes measured before the port (the spike harness
//! `lsr_oracle.c`, identical on x86-64 -O0…-O3 and aarch64
//! uncontracted): 5 converters × 1/2/6 channels × 4 ratios, each `src_simple` on float plus the
//! full API in 1000-frame chunks with a ratio varying per chunk and short I/O. On x86-64 the
//! Debian-flags copy gives the same, and the x86-64-v3 copy differs exactly in the 4 linear cases
//! that gcc's contraction changes (as aarch64's default build does):
//! proof that each speed copy is the build it claims. One summary line.
use libsamplerate_sys as lsr;
use std::ffi::{c_int, c_long, c_short};

const NF: usize = 65536;

/// FNV-1a 64 over `b`, continuing from `h`.
fn fnv(b: &[u8], mut h: u64) -> u64 {
    for &x in b {
        h = (h ^ u64::from(x)).wrapping_mul(1_099_511_628_211);
    }
    h
}
const FNV0: u64 = 1_469_598_103_934_665_603;

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: f32/i16 have no padding; the length covers the same memory.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// The 60 case hashes, in the harness's order (converter, channels, ratio).
fn hashes(api: lsr::Api) -> Vec<u64> {
    let mut input = vec![0f32; NF * 6];
    // SAFETY: the buffer holds NF * 6 floats.
    unsafe { lsr::lsr_input(input.as_mut_ptr(), (NF * 6) as c_long) };
    let mut sin = vec![0 as c_short; NF * 6];
    // SAFETY: both buffers hold NF * 6 samples.
    unsafe { (api.f2s)(input.as_ptr(), sin.as_mut_ptr(), (NF * 6) as c_int) };
    let mut out = vec![0f32; NF * 6 * 4];
    let mut sout = vec![0 as c_short; NF * 6 * 4];
    let mut tmp = vec![0f32; 4096 * 6];
    let mut all = Vec::new();
    for t in 0..5 {
        for ch in [1usize, 2, 6] {
            for ratio in [48000.0 / 44100.0, 44100.0 / 48000.0, 16000.0 / 48000.0, 3.0] {
                let nf = NF / ch / 2;
                let cap = NF * 4 / ch;
                let mut d = lsr::SrcData {
                    data_in: input.as_ptr(),
                    data_out: out.as_mut_ptr(),
                    input_frames: nf as c_long,
                    output_frames: cap as c_long,
                    input_frames_used: 0,
                    output_frames_gen: 0,
                    end_of_input: 0,
                    src_ratio: ratio,
                };
                // SAFETY: `d` describes buffers of the stated sizes; ch is 1, 2 or 6.
                let e = unsafe { (api.simple)(&mut d, t, ch as c_int) };
                let gen_ = d.output_frames_gen as usize;
                let mut h = fnv(bytes(&out[..gen_ * ch]), FNV0) ^ e as u64;
                let mut e = 0;
                // SAFETY: as above; the state is deleted below.
                let st = unsafe { (api.new)(t, ch as c_int, &mut e) };
                let (mut ip, mut op, mut k) = (0usize, 0usize, 0u32);
                loop {
                    let n = (nf - ip).min(1000);
                    // SAFETY: `sin` holds nf * ch samples from ip, `tmp` at least n * ch.
                    unsafe {
                        (api.s2f)(sin[ip * ch..].as_ptr(), tmp.as_mut_ptr(), (n * ch) as c_int)
                    };
                    let mut q = lsr::SrcData {
                        data_in: tmp.as_ptr(),
                        data_out: out[op * ch..].as_mut_ptr(),
                        input_frames: n as c_long,
                        output_frames: (cap - op) as c_long,
                        input_frames_used: 0,
                        output_frames_gen: 0,
                        end_of_input: c_int::from(n == nf - ip),
                        src_ratio: ratio * (1.0 + 0.3 * (f64::from(k) * 0.7).sin()),
                    };
                    k += 1;
                    // SAFETY: `q` describes `tmp` and the rest of `out`.
                    e = unsafe { (api.process)(st, &mut q) };
                    if e != 0 {
                        break;
                    }
                    ip += q.input_frames_used as usize;
                    op += q.output_frames_gen as usize;
                    if q.end_of_input != 0 && q.output_frames_gen == 0 || op >= cap - 8192 {
                        break;
                    }
                }
                // SAFETY: `st` came from `new`.
                unsafe { (api.delete)(st) };
                // SAFETY: both hold op * ch samples.
                unsafe { (api.f2s)(out.as_ptr(), sout.as_mut_ptr(), (op * ch) as c_int) };
                h = fnv(bytes(&sout[..op * ch]), h) ^ e as u64;
                h = fnv(bytes(&out[..op * ch]), h);
                all.push(h);
            }
        }
    }
    all
}

/// The cases a contracting build (x86-64-v3, aarch64 gcc's default) changes: linear at 1 and 2
/// channels × ratio 3, and 6 channels × 1.088 and 3 (measured 2026-11-21: the sinc and ZOH
/// converters are unaffected).
#[cfg(lsr_v3)]
const CONTRACTED: [usize; 4] = [51, 55, 56, 59];

/// The toolchain the speed copies' relation to strict was measured with (`env!("C_TOOLCHAIN")`),
/// on x86-64 (on aarch64 gcc contracts the Debian flags too).
#[cfg(any(lsr_deb, lsr_v3))]
const SPEED_TOOLCHAIN: &str = "gcc 12.2.0, glibc 2.36";

#[test]
fn oracle_hashes() {
    let strict = hashes(lsr::STRICT);
    let bad: Vec<usize> = (0..60)
        .filter(|&i| strict[i] != lsr::SPIKE_HASHES[i])
        .collect();
    assert!(
        bad.is_empty(),
        "strict copy differs from the spike in cases {bad:?}"
    );
    let mut line = String::from("oracle: 60/60 spike hashes (strict)");
    // The speed copies' outputs (no strictness) hold on the toolchain they were measured with;
    // elsewhere their relation to strict is printed, not asserted.
    #[cfg(any(lsr_deb, lsr_v3))]
    let measured =
        cfg!(target_arch = "x86_64") && option_env!("C_TOOLCHAIN") == Some(SPEED_TOOLCHAIN);
    #[cfg(lsr_deb)]
    {
        let same = hashes(lsr::DEB.unwrap()) == strict;
        assert!(
            same || !measured,
            "the Debian-flags copy differs from strict ({SPEED_TOOLCHAIN})"
        );
        line += if same {
            ", deb = strict"
        } else {
            ", deb ≠ strict"
        };
    }
    // the v3 copy only where this CPU runs it
    #[cfg(lsr_v3)]
    if let Some(v3) = lsr::v3() {
        let v3 = hashes(v3);
        let diff: Vec<usize> = (0..60).filter(|&i| v3[i] != strict[i]).collect();
        assert!(
            diff == CONTRACTED || !measured,
            "the v3 copy is not the contracted build: {diff:?} ({SPEED_TOOLCHAIN})"
        );
        line += &format!(", v3 differs in {diff:?}");
    }
    #[cfg(any(lsr_deb, lsr_v3))]
    if !measured {
        line += &format!(
            " (built with {:?}, measured with {SPEED_TOOLCHAIN} on x86-64)",
            option_env!("C_TOOLCHAIN")
        );
    }
    println!("{line}");
}
