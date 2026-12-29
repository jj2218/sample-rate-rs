//! The oracle's 60 pinned spike hashes (`libsamplerate_sys::SPIKE_HASHES`, measured with the C
//! before the port) reproduced through this crate's API: 5 converters × 1/2/6 channels × 4
//! ratios, each `convert_into` on float plus `Resampler::process` in 1000-frame chunks with the
//! ratio varying per chunk (varispeed) and 16-bit I/O (`short_to_float`, `float_to_short`): the
//! harness of `libsamplerate-sys/tests/oracle.rs`, the C calls replaced by the port's. The
//! hashes are of little-endian bytes (`to_le_bytes`), as the C's on the x86-64 it was measured on.
#![allow(unsafe_code)] // one FFI call: the oracle's test signal

use libsamplerate_sys as lsr;
use sample_rate::{ConverterType, Resampler, convert_into, float_to_short, short_to_float};
use std::ffi::c_long;

const NF: usize = 65536;

/// FNV-1a 64 over `b`, continuing from `h`.
fn fnv(b: &[u8], mut h: u64) -> u64 {
    for &x in b {
        h = (h ^ u64::from(x)).wrapping_mul(1_099_511_628_211);
    }
    h
}
const FNV0: u64 = 1_469_598_103_934_665_603;

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i16_bytes(v: &[i16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn code(r: Result<sample_rate::Processed, sample_rate::Error>) -> u64 {
    r.err().and_then(|e| e.code()).map_or(0, |c| c as u64)
}

#[test]
fn port_spike_hashes() {
    let mut input = vec![0f32; NF * 6];
    // SAFETY: the buffer holds NF * 6 floats (the C's sinf: the same signal as the oracle's).
    unsafe { lsr::lsr_input(input.as_mut_ptr(), (NF * 6) as c_long) };
    let mut sin = vec![0i16; NF * 6];
    float_to_short(&input, &mut sin);
    let mut out = vec![0f32; NF * 6 * 4];
    let mut sout = vec![0i16; NF * 6 * 4];
    let mut tmp = vec![0f32; 4096 * 6];
    let (mut i, mut checked) = (0, 0);
    for conv in ConverterType::ALL {
        if Resampler::new(conv, 1).is_err() {
            i += 12; // a sinc converter compiled out: its cases skipped
            continue;
        }
        for ch in [1usize, 2, 6] {
            for ratio in [48000.0 / 44100.0, 44100.0 / 48000.0, 16000.0 / 48000.0, 3.0] {
                let nf = NF / ch / 2;
                let cap = NF * 4 / ch;
                let r = convert_into(&input[..nf * ch], &mut out[..cap * ch], ratio, conv, ch);
                let gen_ = r.map_or(0, |p| p.output_frames_gen);
                let mut h = fnv(&f32_bytes(&out[..gen_ * ch]), FNV0) ^ code(r);
                let mut e;
                let mut st = Resampler::new(conv, ch).unwrap();
                let (mut ip, mut op, mut k) = (0usize, 0usize, 0u32);
                loop {
                    let n = (nf - ip).min(1000);
                    short_to_float(&sin[ip * ch..(ip + n) * ch], &mut tmp[..n * ch]);
                    let q = ratio * (1.0 + 0.3 * (f64::from(k) * 0.7).sin());
                    k += 1;
                    let end_of_input = n == nf - ip;
                    let r =
                        st.process(&tmp[..n * ch], &mut out[op * ch..cap * ch], q, end_of_input);
                    e = code(r);
                    let Ok(p) = r else { break };
                    ip += p.input_frames_used;
                    op += p.output_frames_gen;
                    if end_of_input && p.output_frames_gen == 0 || op >= cap - 8192 {
                        break;
                    }
                }
                float_to_short(&out[..op * ch], &mut sout[..op * ch]);
                h = fnv(&i16_bytes(&sout[..op * ch]), h) ^ e;
                h = fnv(&f32_bytes(&out[..op * ch]), h);
                assert_eq!(
                    h,
                    lsr::SPIKE_HASHES[i],
                    "case {i}: {conv:?} {ch} ch ratio {ratio}"
                );
                i += 1;
                checked += 1;
            }
        }
    }
    println!("spike: {checked}/60 hashes through the port");
}
