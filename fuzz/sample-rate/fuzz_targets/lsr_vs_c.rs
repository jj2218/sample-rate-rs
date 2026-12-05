//! The port against the strict C (libsamplerate-sys), bit for bit (NaN compared as a class):
//! any converter, 1–9/16 channels (128 for the cheap converters), any chunking (0–8 frames
//! mostly; a ragged tail: the port's `PartialFrame`, then both get the whole frames), ratios
//! across [1/256, 256], the extremes, past them (both refuse: the same error) and varispeed
//! per call, end of input and calls after it (input there: the port's `Ended`, then both get
//! none), reset, set_ratio,
//! clone; the full API (`src_process`) or the callback API (`src_callback_read`), on any
//! sample values (NaN, inf, subnormal, huge). The linear converter's one deviation (the C reads
//! the frame before its input on a 1-frame call) is fed to the C as a guard frame holding
//! what the port reads (`last_value`), as src/vs_c.rs does. Where the port's sinc history
//! starts before its buffer (B1, `sample_rate::fuzz_before_buffer`: the C reads before its heap
//! buffer there), the C is not called and both restart.
#![no_main]

#[path = "common.rs"]
mod common;

use common::{Bytes, frames, pool, ratio};
use libfuzzer_sys::fuzz_target;
use libsamplerate_sys as c;
use sample_rate::{CallbackResampler, ConverterType, Error, Resampler};
use std::cell::RefCell;
use std::ffi::{c_long, c_void};
use std::rc::Rc;

#[cfg(fuzzing)]
use sample_rate::fuzz_before_buffer;
/// Outside cargo-fuzz (`just lint`'s stable clippy build) the port has no counter.
#[cfg(not(fuzzing))]
fn fuzz_before_buffer() -> usize {
    0
}

const CHS: [usize; 11] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 128];

fn same(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits())
}

struct C(*mut c::SrcState);
impl Drop for C {
    fn drop(&mut self) {
        unsafe { c::src_delete(self.0) };
    }
}

/// The callback stream both sides read: chunk k (ragged tail included); once a side has seen
/// the end (a chunk of no whole frame) it gets nothing until its reset (the API's contract:
/// the C never returns from a sinc read after the end while input is supplied).
struct Stream {
    chunks: Vec<Vec<f32>>,
}
struct Side {
    k: usize,
    ended: bool,
}
impl Stream {
    fn next(&self, s: &mut Side, ch: usize) -> &[f32] {
        if s.ended || s.k >= self.chunks.len() {
            s.ended = true;
            return &[];
        }
        let x = &self.chunks[s.k];
        s.k += 1;
        if x.len() < ch {
            s.ended = true;
        }
        x
    }
}
struct Script {
    st: Rc<Stream>,
    side: Side,
    ch: usize,
    held: Vec<Vec<f32>>,
    last: Option<Vec<f32>>,
}
unsafe extern "C" fn c_cb(data: *mut c_void, out: *mut *mut f32) -> c_long {
    let s = unsafe { &mut *data.cast::<Script>() };
    let st = s.st.clone();
    let x = st.next(&mut s.side, s.ch);
    let n = x.len() / s.ch;
    if n == 0 {
        return 0;
    }
    let ch = s.ch;
    let mut buf = s.last.take().unwrap_or_else(|| x[..ch].to_vec());
    buf.extend_from_slice(&x[..n * ch]);
    s.last = Some(x[(n - 1) * ch..n * ch].to_vec());
    unsafe { *out = buf.as_mut_ptr().add(ch) };
    s.held.push(buf);
    n as c_long
}

fuzz_target!(|data: &[u8]| {
    let [a, b, m, split, rest @ ..] = data else {
        return;
    };
    let conv = ConverterType::ALL[*a as usize % 5];
    let mut ch = CHS[*b as usize % CHS.len()];
    if ch == 128 && conv.index() < 2 {
        ch = 12;
    }
    let cut = (*split as usize * rest.len() / 256).min(rest.len());
    let (ops, samples) = rest.split_at(cut);
    let pool = pool(samples);
    let mut b = Bytes(ops);
    if m % 4 == 0 {
        callback(conv, ch, &mut b, &pool);
    } else {
        process(conv, ch, &mut b, &pool);
    }
});

/// Samples per input, by converter cost (taps per frame).
fn budget(conv: ConverterType) -> usize {
    [1 << 18, 1 << 20, 1 << 21, 1 << 23, 1 << 23][conv.index() as usize]
}

fn process(conv: ConverterType, ch: usize, b: &mut Bytes, pool: &[f32]) {
    let mut r = Resampler::new(conv, ch).unwrap();
    let mut e = 0;
    let mut cs = C(unsafe { c::src_new(conv.index(), ch as i32, &mut e) });
    assert!(!cs.0.is_null() && e == 0);
    let mut pos = 0usize;
    // The frame the linear converter's `last_value` holds (None: just reset, the input's first).
    let mut last: Option<Vec<f32>> = None;
    let mut calls = 0;
    // Work budget (samples, scaled by the converter's cost): keeps an input fast.
    let budget = budget(conv);
    let mut work = 0usize;
    while !b.done() && calls < 300 && work < budget {
        calls += 1;
        let op = b.u8();
        match op % 16 {
            0 => {
                r.reset();
                unsafe { c::src_reset(cs.0) };
                last = None;
            }
            1 => {
                let q = ratio(b, false);
                let x = r.set_ratio(q).err().and_then(Error::code).unwrap_or(0);
                assert_eq!(x, unsafe { c::src_set_ratio(cs.0, q) }, "set_ratio {q}");
            }
            2 => {
                r = r.clone();
                let n = unsafe { c::src_clone(cs.0, &mut e) };
                assert!(!n.is_null() && e == 0);
                cs = C(n);
            }
            _ => {}
        }
        let (mut nin, nout) = (frames(b), frames(b));
        let q = ratio(b, false);
        work += (nin + nout) * ch
            + if q < 1.0 {
                (nout as f64 / q.max(1e-3)) as usize * ch
            } else {
                0
            };
        let eoi = op & 0x80 != 0;
        let (tin, tout) = ((op as usize >> 4 & 7) % ch, b.u8() as usize % ch);
        let mut input: Vec<f32> = (0..nin * ch + tin)
            .map(|i| pool[(pos + i) % pool.len()])
            .collect();
        let fill = f32::from_bits(0x7fc0_dead);
        let mut ro = vec![fill; nout * ch + tout];
        let mut co = ro.clone();
        if tin > 0 {
            let samples = input.len();
            let x = r.process(&input, &mut ro, q, eoi);
            assert_eq!(
                x,
                Err(Error::PartialFrame {
                    samples,
                    channels: ch
                })
            );
            input.truncate(nin * ch);
        }
        let before = fuzz_before_buffer();
        let mut got = r.process(&input, &mut ro, q, eoi);
        if got == Err(Error::Ended) {
            // input after the end: the C takes it (linear, ZOH) or ignores it (sinc); both
            // flush on without it
            assert!(nin > 0);
            (nin, input) = (0, vec![]);
            got = r.process(&input, &mut ro, q, eoi);
        }
        if fuzz_before_buffer() > before {
            r.reset();
            unsafe { c::src_reset(cs.0) };
            last = None;
            continue;
        }
        let mut cin = last
            .clone()
            .unwrap_or_else(|| input.get(..ch).map_or(vec![0.0; ch], <[f32]>::to_vec));
        cin.extend_from_slice(&input);
        let mut d = c::SrcData {
            data_in: unsafe { cin.as_ptr().add(ch) },
            data_out: co.as_mut_ptr(),
            input_frames: nin as c_long,
            output_frames: nout as c_long,
            input_frames_used: 0,
            output_frames_gen: 0,
            end_of_input: eoi as i32,
            src_ratio: q,
        };
        let ce = unsafe { c::src_process(cs.0, &mut d) };
        let ctx =
            format!("{conv:?} ch {ch} call {calls}: nin {nin} nout {nout} ratio {q} eoi {eoi}");
        match got {
            Ok(p) => {
                assert_eq!(ce, 0, "C error {ce}, Rust ok: {ctx}");
                assert_eq!(
                    (p.input_frames_used as c_long, p.output_frames_gen as c_long),
                    (d.input_frames_used, d.output_frames_gen),
                    "{ctx}"
                );
                pos += p.input_frames_used * ch;
                if p.input_frames_used > 0 {
                    let u = p.input_frames_used * ch;
                    last = Some(input[u - ch..u].to_vec());
                } else if last.is_none() && nin > 0 && conv == ConverterType::Linear {
                    // the reset's last_value is set from the first input frame seen
                    last = Some(input[..ch].to_vec());
                }
            }
            Err(x) => assert_eq!(Some(ce), x.code(), "{ctx}"),
        }
        assert!(
            same(&ro, &co),
            "output differs at {:?}: {ctx}",
            ro.iter().zip(&co).position(|(x, y)| !same(&[*x], &[*y]))
        );
    }
}

fn callback(conv: ConverterType, ch: usize, b: &mut Bytes, pool: &[f32]) {
    // The stream: up to 64 chunks of 0–8 frames (sometimes more) plus a ragged tail.
    let n = b.u8() as usize % 64;
    let mut pos = 0;
    let chunks = (0..n)
        .map(|_| {
            let len = frames(b) * ch + b.u8() as usize % ch;
            let v: Vec<f32> = (0..len).map(|i| pool[(pos + i) % pool.len()]).collect();
            pos += len;
            v
        })
        .collect();
    let st = Rc::new(Stream { chunks });
    let rside = Rc::new(RefCell::new(Side { k: 0, ended: false }));
    let (st2, rs2) = (st.clone(), rside.clone());
    // the port's callback gives whole frames (a ragged fill is `PartialFrame`: lsr_api)
    let mut r = CallbackResampler::new(
        move |v: &mut Vec<f32>| {
            let x = st2.next(&mut rs2.borrow_mut(), ch);
            v.extend_from_slice(&x[..x.len() / ch * ch]);
        },
        conv,
        ch,
    )
    .unwrap();
    // Raw from here on: the C holds the pointer, the Rust side reborrows from it per access (a
    // Box written through after `&raw mut *script` invalidates the C's pointer: Stacked Borrows).
    let sp = Box::into_raw(Box::new(Script {
        st,
        side: Side { k: 0, ended: false },
        ch,
        held: vec![],
        last: None,
    }));
    let script = || unsafe { &mut *sp };
    let mut e = 0;
    let mut cs =
        C(unsafe { c::src_callback_new(c_cb, conv.index(), ch as i32, &mut e, sp.cast()) });
    assert!(!cs.0.is_null() && e == 0);
    let mut calls = 0;
    let budget = budget(conv);
    let mut work = 0usize;
    while !b.done() && calls < 200 && work < budget {
        calls += 1;
        let op = b.u8();
        match op % 16 {
            0 => {
                r.reset();
                unsafe { c::src_reset(cs.0) };
                script().last = None;
                // both sides start the stream over at their own position, ended cleared
                rside.borrow_mut().ended = false;
                script().side.ended = false;
            }
            1 => {
                let q = ratio(b, false);
                let x = r.set_ratio(q).err().and_then(Error::code).unwrap_or(0);
                assert_eq!(x, unsafe { c::src_set_ratio(cs.0, q) }, "set_ratio {q}");
            }
            2 => {
                r = r.clone();
                let n = unsafe { c::src_clone(cs.0, &mut e) };
                assert!(!n.is_null() && e == 0);
                cs = C(n);
            }
            _ => {}
        }
        let m = frames(b);
        let tail = b.u8() as usize % ch;
        let q = ratio(b, false);
        work += m * ch
            + if q < 1.0 {
                (m as f64 / q.max(1e-3)) as usize * ch
            } else {
                0
            };
        let fill = f32::from_bits(0x7fc0_dead);
        let mut ro = vec![fill; m * ch + tail];
        let mut co = ro.clone();
        let before = fuzz_before_buffer();
        let got = r.read(&mut ro, q);
        if fuzz_before_buffer() > before {
            // the C side continues the stream where the port's callback left it
            r.reset();
            unsafe { c::src_reset(cs.0) };
            script().last = None;
            let mut rs = rside.borrow_mut();
            rs.ended = false;
            (script().side.k, script().side.ended) = (rs.k, false);
            continue;
        }
        let nc = unsafe { c::src_callback_read(cs.0, q, m as c_long, co.as_mut_ptr()) };
        let ctx = format!("callback {conv:?} ch {ch} call {calls}: frames {m} ratio {q}");
        match got {
            Ok(g) => assert_eq!(g as c_long, nc, "{ctx}"),
            Err(x) => {
                assert_eq!(nc, 0, "{ctx}");
                assert_eq!(x.code(), Some(unsafe { c::src_error(cs.0) }), "{ctx}");
            }
        }
        assert!(
            same(&ro, &co),
            "output differs at {:?}: {ctx}",
            ro.iter().zip(&co).position(|(x, y)| !same(&[*x], &[*y]))
        );
        assert_eq!(rside.borrow().k, script().side.k, "callback calls: {ctx}");
    }
    drop(cs);
    drop(unsafe { Box::from_raw(sp) });
}
