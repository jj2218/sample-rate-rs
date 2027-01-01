//! Each converter's output on a synthetic signal as one hash: any build on any target gives the
//! same bits (the comparison with libsamplerate needs its C and stays in the repository). A
//! difference means this build is not bit-exact: please report it.
use sample_rate::{CallbackResampler, ConverterType, Resampler, convert, float_to_short};

#[path = "../src/testutil.rs"]
#[allow(dead_code)] // a part of it
mod testutil;
use testutil::Rng;

/// FNV-1a, 64 bits.
fn hash(h: &mut u64, bytes: impl IntoIterator<Item = u8>) {
    for b in bytes {
        *h = (*h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3);
    }
}

#[test]
fn output_is_pinned() {
    for (conv, want) in ConverterType::ALL.into_iter().zip([
        0x3c57_87e9_305a_7524u64,
        0x6e13_7c6e_6f70_6044,
        0x0a02_15a1_d661_6185,
        0x2530_0210_a5ef_7bbf,
        0x2366_8d26_b919_4fba,
    ]) {
        let mut h = 0xcbf2_9ce4_8422_2325;
        for ch in [1usize, 2, 6] {
            let Ok(mut r) = Resampler::new(conv, ch) else {
                continue; // a sinc converter compiled out
            };
            let mut g = Rng::new(ch as u64);
            let x: Vec<f32> = (0..3000 * ch).map(|_| g.unit()).collect();
            // up, a ramp down across 1, far down, up again, the end
            for (k, ratio) in [2.5, 0.6, 0.6, 0.05, 48_000.0 / 44_100.0, 1.0]
                .into_iter()
                .enumerate()
            {
                let (mut at, end) = (k * 500 * ch, k == 5);
                let stop = at + 500 * ch;
                loop {
                    let mut out = vec![0f32; 700 * ch];
                    let p = r.process(&x[at..stop], &mut out, ratio, end).unwrap();
                    at += p.input_frames_used * ch;
                    out.truncate(p.output_frames_gen * ch);
                    let mut pcm = vec![0i16; out.len()];
                    float_to_short(&out, &mut pcm);
                    hash(&mut h, out.iter().flat_map(|v| v.to_bits().to_le_bytes()));
                    hash(&mut h, pcm.iter().flat_map(|v| v.to_le_bytes()));
                    if at == stop && p.output_frames_gen < 700 {
                        break;
                    }
                }
            }
        }
        if Resampler::new(conv, 1).is_ok() {
            // `convert`, and the callback API with 77-frame inputs
            let mut g = Rng::new(7);
            let x: Vec<f32> = (0..2 * 1000).map(|_| g.unit()).collect();
            for (from, to) in [(44100, 48000), (48000, 16000)] {
                let y = convert(&x, from, to, conv, 2).unwrap();
                hash(&mut h, y.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            }
            let mut chunks = x.chunks(2 * 77);
            let fill = move |v: &mut Vec<f32>| v.extend(chunks.next().unwrap_or(&[]));
            let mut r = CallbackResampler::new(fill, conv, 2).unwrap();
            for ratio in [1.5, 0.7, 1.2] {
                let mut out = [0f32; 2 * 300];
                assert_eq!(r.read(&mut out, ratio), Ok(300));
                hash(&mut h, out.iter().flat_map(|v| v.to_bits().to_le_bytes()));
            }
            assert_eq!(h, want, "{conv:?}: {h:#018x}");
        }
    }
}
