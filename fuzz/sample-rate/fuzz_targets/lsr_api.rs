//! The public API on any call sequence, no C oracle: any converter and channel count (valid
//! ones build, the rest are BadChannelCount), any ratio (NaN, inf, 0, negative, subnormal, the
//! extremes and just past them: BadSrcRatio exactly where `is_valid_ratio` says), any
//! chunking (a ragged tail: PartialFrame), any sample values; end of input (input after it:
//! Ended until a reset), reset, set_ratio, clone, `convert`; the callback API with a callback
//! returning nothing, ragged data, more data than asked, data after its end, or panicking (the
//! state stays usable after catch_unwind). Checks: no panic; exactly the expected error;
//! counts within the buffers; nothing written past the frames generated; a clone and a reset
//! converter behave as a fresh one (a shadow run, `ratio()` included); finite in-range input
//! gives finite output; the end-of-input flush ends; `convert` within `output_frames_max`.
#![no_main]

#[path = "common.rs"]
mod common;

use common::{Bytes, frames, pool, ratio};
use libfuzzer_sys::fuzz_target;
use sample_rate::{
    CallbackResampler, ConverterType, Error, Resampler, convert, float_to_int, float_to_short,
    int_to_float, is_valid_ratio, output_frames_max, short_to_float,
};
use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

const CHS: [usize; 16] = [
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    64,
    128,
    0,
    129,
    1000,
    1 << 31,
    usize::MAX,
    1 << 16,
];
const FILL: u32 = 0x7fc0_dead;

fn bits(a: &[f32]) -> Vec<u32> {
    a.iter()
        .map(|x| if x.is_nan() { 0x7fc0_0000 } else { x.to_bits() })
        .collect()
}

fn ch_ok(conv: ConverterType, ch: usize) -> bool {
    ch >= 1 && ch <= i32::MAX as usize && (conv.index() >= 3 || ch <= 128)
}

fuzz_target!(init: {
    // libfuzzer-sys's hook aborts on any panic: let the callback's own one unwind (caught).
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if info.payload().downcast_ref::<&str>() != Some(&"callback panic") {
            prev(info);
        }
    }));
}, |data: &[u8]| {
    let [a, b, split, rest @ ..] = data else { return };
    let conv = ConverterType::ALL[*a as usize % 5];
    let ch = CHS[*b as usize % CHS.len()];
    // keep allocations sane: 1000+ channels only for the cheap converters' tests
    let cut = (*split as usize * rest.len() / 256).min(rest.len());
    let (ops, samples) = rest.split_at(cut);
    let pool = pool(samples);
    let finite = pool.iter().all(|x| x.is_finite() && x.abs() <= 1.0);
    let mut b = Bytes(ops);
    pcm(&pool);
    let r = Resampler::new(conv, ch);
    assert_eq!(r.is_ok(), ch_ok(conv, ch), "{conv:?} {ch}");
    if let Err(e) = r {
        assert!(matches!(e, Error::BadChannelCount { channels, .. } if channels == ch), "{e:?}");
        assert!(CallbackResampler::new(|_: &mut Vec<f32>| {}, conv, ch).is_err());
        return;
    }
    if b.u8() % 3 == 0 {
        callback(conv, ch, &mut b, &pool, finite);
    } else {
        process(r.unwrap(), &mut b, &pool, finite);
    }
});

/// Samples per input, by converter cost (taps per frame).
fn budget(conv: ConverterType) -> usize {
    [1 << 18, 1 << 20, 1 << 21, 1 << 23, 1 << 23][conv.index() as usize]
}

fn pcm(pool: &[f32]) {
    let mut s = vec![0i16; pool.len()];
    float_to_short(pool, &mut s);
    let mut i = vec![0i32; pool.len()];
    float_to_int(pool, &mut i);
    let mut f = vec![0f32; pool.len()];
    short_to_float(&s, &mut f);
    for (x, y) in pool.iter().zip(&f) {
        if x.is_finite() && x.abs() < 0.99 {
            assert!((x - y).abs() <= 1.0 / 32768.0, "{x} -> {y}");
        }
    }
    int_to_float(&i, &mut f);
}

fn process(mut r: Resampler, b: &mut Bytes, pool: &[f32], finite: bool) {
    let (conv, ch) = (r.converter(), r.channels());
    let mut shadow = Resampler::new(conv, ch).unwrap();
    let mut pos = 0usize;
    let mut calls = 0;
    let mut work = 0usize;
    // the model: a call with end of input used all its input (more input is Ended)
    let mut ended = false;
    while !b.done() && calls < 300 && work < budget(conv) {
        calls += 1;
        let op = b.u8();
        match op % 16 {
            0 => {
                r.reset();
                shadow = Resampler::new(conv, ch).unwrap();
                ended = false;
            }
            1 => {
                let q = ratio(b, true);
                let x = r.set_ratio(q);
                assert_eq!(x.is_ok(), is_valid_ratio(q), "{q}");
                assert_eq!(x, shadow.set_ratio(q));
            }
            2 => r = r.clone(),
            3 => {
                // drain: the flush after the end of the input ends
                let mut out = vec![0f32; 64 * ch];
                let q = ratio(b, false);
                if !is_valid_ratio(q) {
                    continue;
                }
                let mut n = 0;
                loop {
                    let p = r.process(&[], &mut out, q, true).unwrap();
                    let _ = shadow.process(&[], &mut out, q, true).unwrap();
                    ended = true;
                    assert_eq!(p.input_frames_used, 0);
                    if p.output_frames_gen == 0 {
                        break;
                    }
                    n += 1;
                    work += 64 * ch;
                    assert!(n < 100_000, "{conv:?} {ch}: the flush never ends at {q}");
                }
                continue;
            }
            4 if ch <= 16 => {
                // the one-call conversion: the stream within output_frames_max
                let n = frames(b).min(pool.len() / ch);
                let (from, to) = (u32::from(b.u16()), u32::from(b.u16()));
                let q = f64::from(to) / f64::from(from);
                if is_valid_ratio(q) {
                    // output frames, and sinc taps per frame below ratio 1
                    work += (n as f64 * (q + 1.0 / q.max(1e-3))) as usize * ch + 4096 * ch;
                }
                match convert(&pool[..n * ch], from, to, conv, ch) {
                    Ok(y) => {
                        assert!(is_valid_ratio(q), "{from} {to}");
                        assert!(y.len().is_multiple_of(ch));
                        assert!(y.len() / ch <= output_frames_max(n, q), "{n} {from} {to}");
                    }
                    Err(e) => assert!(e == Error::BadSrcRatio && !is_valid_ratio(q), "{e:?}"),
                }
                continue;
            }
            _ => {}
        }
        let (nin, nout) = (frames(b), frames(b));
        let (nin, nout) = if ch > 128 {
            (nin.min(4), nout.min(4))
        } else {
            (nin, nout)
        };
        work += (nin + nout) * ch;
        let q = ratio(b, true);
        if q.is_finite() && q < 1.0 {
            work += (nout as f64 / q.max(1e-3)) as usize * ch;
        }
        let eoi = op & 0x80 != 0;
        let (tin, tout) = ((op as usize >> 4 & 7) % ch, b.u8() as usize % ch);
        let input: Vec<f32> = (0..nin * ch + tin)
            .map(|i| pool[(pos + i) % pool.len()])
            .collect();
        let mut out = vec![f32::from_bits(FILL); nout * ch + tout];
        let mut sout = out.clone();
        let got = r.process(&input, &mut out, q, eoi);
        let sgot = shadow.process(&input, &mut sout, q, eoi);
        assert_eq!(got, sgot, "clone/reset differs from a fresh converter");
        assert_eq!(bits(&out), bits(&sout), "clone/reset output differs");
        assert_eq!(
            r.ratio().map(f64::to_bits),
            shadow.ratio().map(f64::to_bits)
        );
        assert!(r.ratio().is_none_or(is_valid_ratio));
        let want = if tin > 0 {
            Some(Error::PartialFrame {
                samples: input.len(),
                channels: ch,
            })
        } else if !is_valid_ratio(q) {
            Some(Error::BadSrcRatio)
        } else if ended && nin > 0 {
            Some(Error::Ended)
        } else {
            None
        };
        assert_eq!(
            got.err(),
            want,
            "{conv:?} {ch}: nin {nin} tin {tin} ratio {q}"
        );
        match got {
            Err(_) => {
                assert!(out.iter().all(|x| x.to_bits() == FILL), "written on error");
            }
            Ok(p) => {
                ended |= eoi && p.input_frames_used == nin;
                assert!(is_valid_ratio(q), "{q} accepted");
                assert!(
                    p.input_frames_used <= nin && p.output_frames_gen <= nout,
                    "{p:?} {nin} {nout}"
                );
                let g = p.output_frames_gen * ch;
                assert!(
                    out[g..].iter().all(|x| x.to_bits() == FILL),
                    "written past the frames generated"
                );
                if finite {
                    assert!(
                        out[..g].iter().all(|x| x.is_finite()),
                        "non-finite output from finite input"
                    );
                }
                pos += p.input_frames_used * ch;
            }
        }
    }
}

struct Cb {
    chunks: Vec<Vec<f32>>,
    k: usize,
    panic_at: Option<usize>,
}

fn callback(conv: ConverterType, ch: usize, b: &mut Bytes, pool: &[f32], finite: bool) {
    let n = b.u8() as usize % 64;
    let ch_small = ch.min(16);
    let mut pos = 0;
    let chunks = (0..n)
        .map(|_| {
            // whole frames, rarely a ragged tail, sometimes a lot more than any read asks
            let f = if b.u8() == 255 { 5000 } else { frames(b) };
            let t = b.u8();
            let tail = if t.is_multiple_of(8) {
                t as usize / 8 % ch_small
            } else {
                0
            };
            let len = (f * ch + tail).min(1 << 16);
            let v: Vec<f32> = (0..len).map(|i| pool[(pos + i) % pool.len()]).collect();
            pos += len;
            v
        })
        .collect();
    let panic_at = b.u8().is_multiple_of(4).then(|| b.u8() as usize % 16);
    let state = Rc::new(RefCell::new(Cb {
        chunks,
        k: 0,
        panic_at,
    }));
    let s2 = state.clone();
    let mut r = CallbackResampler::new(
        move |v: &mut Vec<f32>| {
            let mut s = s2.borrow_mut();
            let k = s.k;
            s.k += 1;
            if s.panic_at == Some(k) {
                drop(s);
                panic!("callback panic");
            }
            if let Some(c) = s.chunks.get(k % (s.chunks.len() + 1)) {
                v.extend_from_slice(c);
            }
        },
        conv,
        ch,
    )
    .unwrap();
    let mut calls = 0;
    let mut work = 0usize;
    while !b.done() && calls < 200 && work < budget(conv) {
        calls += 1;
        let op = b.u8();
        match op % 16 {
            0 => r.reset(),
            1 => {
                let q = ratio(b, true);
                assert_eq!(r.set_ratio(q).is_ok(), is_valid_ratio(q));
            }
            2 => r = r.clone(),
            _ => {}
        }
        let m = if ch > 128 {
            frames(b).min(4)
        } else {
            frames(b)
        };
        let tail = b.u8() as usize % ch_small;
        let q = ratio(b, true);
        work += m
            * ch
            * if q.is_finite() && q < 1.0 {
                (1.0 / q.max(1e-3)) as usize
            } else {
                1
            };
        let mut out = vec![f32::from_bits(FILL); m * ch + tail];
        let got = catch_unwind(AssertUnwindSafe(|| r.read(&mut out, q)));
        let got = match got {
            Ok(g) => g,
            Err(p) => {
                let msg = p.downcast_ref::<&str>().copied().unwrap_or("");
                assert_eq!(msg, "callback panic", "the resampler panicked");
                continue;
            }
        };
        assert!(r.ratio().is_none_or(is_valid_ratio));
        match got {
            Err(Error::BadSrcRatio) => assert!(m > 0 && !is_valid_ratio(q)),
            Err(Error::PartialFrame { samples, channels }) => {
                assert!(channels == ch && !samples.is_multiple_of(ch) && samples <= 1 << 16);
            }
            // data after an empty fill: the chunks cycle (k % (len + 1)), an empty one between
            Err(Error::Ended) => {}
            Err(e) => panic!("{e:?}"),
            Ok(g) => {
                assert!(g <= m);
                assert!(m == 0 || is_valid_ratio(q), "{q} accepted");
                assert!(
                    out[g * ch..].iter().all(|x| x.to_bits() == FILL),
                    "written past the frames read"
                );
                if finite {
                    assert!(out[..g * ch].iter().all(|x| x.is_finite()));
                }
            }
        }
    }
}
