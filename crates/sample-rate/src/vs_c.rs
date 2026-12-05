//! Differential tests against libsamplerate 0.2.2 built strict-IEEE (`libsamplerate-sys`):
//! every converter × 1–6 and 8 channels (and 128, 200: `many_channels`), ≥ 1000-call
//! sequences through the full and the callback API with random input and output lengths,
//! varispeed ratios (edges 1/256 and 256, ramps around the converters' 1e-20 and 1e-10
//! thresholds), `end_of_input`, `reset`, `set_ratio` and `clone` mid-stream; per call the
//! result, the whole output buffer and the whole C state (`SRC_STATE` and the converter's
//! private data, sinc buffer included) bit for bit.
//!
//! The C's one out-of-bounds read (`src_linear.c` reads the frame before `data_in` when a call
//! gets one input frame while `last_position < 1`) is made well-defined by construction: the C's
//! input is placed after a guard frame holding the frame those indices mean (the converter's
//! `last_value`, which the port reads instead); a test shows the C's output follows the guard.
//!
//! The C's NaN handling of the ratio is not compared: it accepts a NaN ratio (its range checks
//! are false for NaN) and then indexes with `lrint(NaN)`; this port refuses it.
// The C has every converter; a feature subset's converters are the same code (its tests:
// `features_select_the_converters`, tests/).
#![cfg(all(
    feature = "sinc-best",
    feature = "sinc-medium",
    feature = "sinc-fastest"
))]

use super::*;
use testutil::{Rng, bits, signal};

#[path = "testutil.rs"]
mod testutil;
use libsamplerate_sys::{self as lsr, internal as raw};
use std::ffi::{c_int, c_long};

/// An owned C state.
struct C(*mut lsr::SrcState);

impl C {
    fn new(conv: ConverterType, ch: usize) -> Self {
        let mut e = 0;
        // SAFETY: plain constructor; the result is checked.
        let p = unsafe { lsr::src_new(conv.index(), ch as c_int, &mut e) };
        assert!(!p.is_null() && e == 0, "src_new {conv:?} {ch}: {e}");
        Self(p)
    }

    fn try_clone(&self) -> Self {
        let mut e = 0;
        // SAFETY: self.0 is a live state.
        let p = unsafe { lsr::src_clone(self.0, &mut e) };
        assert!(!p.is_null() && e == 0);
        Self(p)
    }

    fn raw(&self) -> &raw::SrcStateRaw {
        // SAFETY: SrcStateRaw mirrors `struct SRC_STATE_tag` (checked by the magic markers).
        unsafe { &*self.0.cast::<raw::SrcStateRaw>() }
    }
}

impl Drop for C {
    fn drop(&mut self) {
        // SAFETY: self.0 came from src_new/src_clone/src_callback_new and is freed once.
        unsafe { lsr::src_delete(self.0) };
    }
}

/// Asserts the port's state equals the C's, field by field and bit for bit.
fn check(rs: &State, c: &C, saved_frames: i64, ctx: &dyn Fn() -> String) {
    let cr = c.raw();
    let eq = |what: &str, a: u64, b: u64| assert_eq!(a, b, "{what}: {}", ctx());
    eq(
        "last_ratio",
        rs.c.last_ratio.to_bits(),
        cr.last_ratio.to_bits(),
    );
    eq(
        "last_position",
        rs.c.last_position.to_bits(),
        cr.last_position.to_bits(),
    );
    eq("error", rs.c.error as u64, cr.error as u64);
    eq("channels", rs.c.channels as u64, cr.channels as u64);
    eq("saved_frames", saved_frames as u64, cr.saved_frames as u64);
    let ch = rs.c.channels as usize;
    match &rs.kind {
        Kind::Linear(p) | Kind::Zoh(p) => {
            // SAFETY: a linear/ZOH state's private data is LINEAR_DATA/ZOH_DATA.
            let q = unsafe { &*cr.private_data.cast::<raw::InterpData>() };
            let magic = match rs.kind {
                Kind::Linear(_) => raw::LINEAR_MAGIC_MARKER,
                _ => raw::ZOH_MAGIC_MARKER,
            };
            eq("magic", magic as u64, q.magic_marker as u64);
            eq("dirty", p.dirty as u64, q.dirty as u64);
            eq("in_count", p.in_count as u64, q.in_count as u64);
            eq("in_used", p.in_used as u64, q.in_used as u64);
            eq("out_count", p.out_count as u64, q.out_count as u64);
            eq("out_gen", p.out_gen as u64, q.out_gen as u64);
            // SAFETY: last_value holds `channels` floats.
            let lv = unsafe { std::slice::from_raw_parts(q.last_value, ch) };
            assert_eq!(bits(&p.last_value), bits(lv), "last_value: {}", ctx());
        }
        Kind::Sinc(f) => {
            // SAFETY: a sinc state's private data is SINC_FILTER.
            let q = unsafe { &*cr.private_data.cast::<raw::SincFilter>() };
            eq(
                "magic",
                raw::SINC_MAGIC_MARKER as u64,
                q.sinc_magic_marker as u64,
            );
            eq("in_count", f.in_count as u64, q.in_count as u64);
            eq("in_used", f.in_used as u64, q.in_used as u64);
            eq("out_count", f.out_count as u64, q.out_count as u64);
            eq("out_gen", f.out_gen as u64, q.out_gen as u64);
            eq(
                "coeff_half_len",
                f.coeff_half_len as u64,
                q.coeff_half_len as u64,
            );
            eq("index_inc", f.index_inc as u64, q.index_inc as u64);
            eq("src_ratio", f.src_ratio.to_bits(), q.src_ratio.to_bits());
            eq(
                "input_index",
                f.input_index.to_bits(),
                q.input_index.to_bits(),
            );
            eq("b_current", f.b_current as u64, q.b_current as u64);
            eq("b_end", f.b_end as u64, q.b_end as u64);
            eq("b_real_end", f.b_real_end as u64, q.b_real_end as u64);
            eq("b_len", f.b_len as u64, q.b_len as u64);
            // SAFETY: the buffer holds b_len + channels floats.
            let b = unsafe { std::slice::from_raw_parts(q.buffer, q.b_len as usize + ch) };
            if bits(&f.buffer) != bits(b) {
                let i = (0..b.len()).find(|&i| f.buffer[i].to_bits() != b[i].to_bits());
                panic!("buffer differs first at {i:?}: {}", ctx());
            }
        }
    }
}

/// A ratio: the edges, common rates, near 1, or log-uniform over the whole range.
fn pick_ratio(r: &mut Rng) -> f64 {
    match r.u64() % 10 {
        0 => 1.0 / 256.0,
        1 => 256.0,
        2 => 1.0,
        3 => [
            48000.0 / 44100.0,
            44100.0 / 48000.0,
            1.0 / 3.0,
            3.0,
            2.0,
            0.5,
            160.0 / 147.0,
        ][(r.u64() % 7) as usize],
        4 => 1.0 + f64::from(r.unit()) * [1e-15, 1e-9, 1e-3][(r.u64() % 3) as usize],
        5 => 1.0 / 256.0 * (1.0 + f64::from(r.unit().abs()) * 0.01),
        6 => 256.0 * (1.0 - f64::from(r.unit().abs()) * 0.01),
        _ => 2f64.powf(f64::from(r.unit()) * 8.0),
    }
}

/// The next call's ratio: mostly the same, else a step around the converters' thresholds
/// (linear and ZOH ramp above 1e-20, sinc above 1e-10), a fall onto 1/256 from near it (the
/// sinc's history then outgrows its buffer: `HIT_BEFORE_BUFFER`), or a new one.
fn next_ratio(r: &mut Rng, ratio: f64) -> f64 {
    let q = match r.u64() % 8 {
        _ if ratio < 1.0 / 250.0 && r.u64().is_multiple_of(4) => 1.0 / 256.0,
        0..=3 => ratio,
        4 => ratio + [1e-21, 1e-16, 5e-11, 1e-10, 2e-10, 1e-6][(r.u64() % 6) as usize],
        5 => ratio * (1.0 + 0.3 * f64::from(r.unit())),
        _ => pick_ratio(r),
    };
    q.clamp(1.0 / 256.0, 256.0)
}

/// A frame count: often none or one, else up to 64, 1024 or 8192.
fn frames(r: &mut Rng) -> usize {
    match r.u64() % 10 {
        0 => 0,
        1 | 2 => 1,
        3 => 2,
        4 | 5 => (r.u64() % 64) as usize,
        6..=8 => (r.u64() % 1024) as usize,
        _ => (r.u64() % 8192) as usize,
    }
}

thread_local! {
    /// [`input`] mixes in infinities, NaNs and huge values ([`wild_input`]).
    static WILD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `n` samples of a random signal class.
fn input(r: &mut Rng, n: usize) -> Vec<f32> {
    let k = r.u64();
    let mut x = signal(r, k, n);
    if WILD.with(std::cell::Cell::get) {
        for v in &mut x {
            if r.u64().is_multiple_of(64) {
                *v = [
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    f32::NAN,
                    -f32::NAN,
                    f32::MAX,
                    1e30,
                ][(r.u64() % 6) as usize];
            }
        }
    }
    x
}

/// Random float bits (NaNs included): what output buffers hold before a call.
fn garbage(r: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| f32::from_bits(r.u64() as u32)).collect()
}

/// The previous frame the linear converter means (see the module doc) for a call on `input`:
/// its `last_value`, which a reset converter first sets to the input's first frame.
fn guard(rs: &State, r: &mut Rng, input: &[f32]) -> Vec<f32> {
    let ch = rs.c.channels as usize;
    match &rs.kind {
        Kind::Linear(p) | Kind::Zoh(p) if !p.dirty && input.len() >= ch => input[..ch].to_vec(),
        Kind::Linear(p) | Kind::Zoh(p) => p.last_value.clone(),
        Kind::Sinc(_) => garbage(r, ch),
    }
}

/// Where `a` and `b` first differ, bit for bit. Wild input: a NaN's sign and payload are not
/// compared. Where two NaNs meet in an add, IEEE 754 leaves the result's unspecified: x86 keeps
/// the first operand's, and gcc and LLVM order a commutative operation's operands differently
/// (measured: 7fc00000 vs ffc00000 from +NaN and -NaN input).
fn first_difference(a: &[f32], b: &[f32]) -> Option<usize> {
    let wild = WILD.with(std::cell::Cell::get);
    let key = |x: f32| {
        if wild && x.is_nan() {
            f32::NAN.to_bits()
        } else {
            x.to_bits()
        }
    };
    (0..a.len()).find(|&i| key(a[i]) != key(b[i]))
}

/// Both back to a new converter's state, where the port went on alone (a path the C can't
/// take); the per-call counters (which reset keeps) hold the C's last call: synced.
fn restart(rs: &mut State, c: &C) {
    rs.reset();
    // SAFETY: a live state.
    unsafe { lsr::src_reset(c.0) };
    if let Kind::Sinc(f) = &mut rs.kind {
        // SAFETY: a sinc state's private data is SINC_FILTER.
        let q = unsafe { &*c.raw().private_data.cast::<raw::SincFilter>() };
        (f.in_count, f.in_used, f.out_count, f.out_gen) =
            (q.in_count, q.in_used, q.out_count, q.out_gen);
    }
}

/// One `process` call on both, compared. Where the port's end move starts before its buffer
/// (`HIT_BEFORE_BUFFER`: the C reads before its heap buffer, undefined), the C is not called
/// and both restart. After the end of the stream, input is refused ([`Error::Ended`], the C
/// not called): both flush on with empty input, and restart once no output comes.
#[allow(clippy::too_many_arguments)]
fn process_both(
    rs: &mut Resampler,
    c: &C,
    r: &mut Rng,
    n: usize,
    m: usize,
    ratio: f64,
    eoi: bool,
    ctx: &dyn Fn() -> String,
) -> Processed {
    let ch = rs.channels();
    let mut n = n;
    if rs.state.c.ended && n > 0 && is_valid_ratio(ratio) {
        let x = input(r, n * ch);
        let refused = rs.process(&x, &mut [0.0; 8], ratio, eoi);
        assert_eq!(refused, Err(Error::Ended), "input after the end: {}", ctx());
        n = 0;
    }
    // The C's input after a guard frame; an output tail the frame count ignores.
    let tail = (r.u64() % ch as u64) as usize;
    let x = input(r, n * ch);
    let mut cin = guard(&rs.state, r, &x);
    cin.extend(x);
    let mut out = garbage(r, m * ch + tail + 3);
    let mut cout = out.clone();
    let before = hits()[sinc::HIT_BEFORE_BUFFER];
    let got = rs.process(&cin[ch..], &mut out[..m * ch + tail], ratio, eoi);
    if hits()[sinc::HIT_BEFORE_BUFFER] > before {
        restart(&mut rs.state, c);
        return got.unwrap_or_default();
    }
    let mut d = lsr::SrcData {
        // SAFETY (pointer arithmetic): inside cin.
        data_in: unsafe { cin.as_ptr().add(ch) },
        data_out: cout.as_mut_ptr(),
        input_frames: n as c_long,
        output_frames: m as c_long,
        input_frames_used: -1,
        output_frames_gen: -1,
        end_of_input: c_int::from(eoi),
        src_ratio: ratio,
    };
    // SAFETY: `d` describes live buffers of the stated sizes (the guard frame before data_in).
    let e = unsafe { lsr::src_process(c.0, &mut d) };
    match got {
        Ok(p) => {
            assert_eq!(e, 0, "C failed where the port did not: {}", ctx());
            assert_eq!(
                p.input_frames_used as c_long,
                d.input_frames_used,
                "used: {}",
                ctx()
            );
            assert_eq!(
                p.output_frames_gen as c_long,
                d.output_frames_gen,
                "gen: {}",
                ctx()
            );
        }
        Err(x) => assert_eq!(x.code(), Some(e), "error: {}", ctx()),
    }
    if let Some(i) = first_difference(&out, &cout) {
        panic!(
            "output differs first at {i}: {} vs C {} (n {n} m {m} ratio {ratio} eoi {eoi} \
             got {got:?} C used {} gen {} pos {}): {}",
            out[i],
            cout[i],
            d.input_frames_used,
            d.output_frames_gen,
            c.raw().last_position,
            ctx()
        );
    }
    check(&rs.state, c, 0, ctx);
    if rs.state.c.ended && m > 0 && got.is_ok_and(|p| p.output_frames_gen == 0) {
        restart(&mut rs.state, c); // the stream flushed: the next one
    }
    got.unwrap_or_default()
}

/// A ≥ `calls`-call `process` sequence of one converter and channel count.
fn process_run(conv: ConverterType, ch: usize, seed: u64, calls: usize) {
    let mut r = Rng::new(seed);
    let mut rs = Resampler::new(conv, ch).unwrap();
    let mut c = C::new(conv, ch);
    check(&rs.state, &c, 0, &|| format!("{conv:?} {ch} ch: new"));
    let mut ratio = pick_ratio(&mut r);
    for call in 0..calls {
        let ctx = || format!("{conv:?} {ch} ch seed {seed} call {call}");
        match r.u64() % 64 {
            0 => {
                rs.reset();
                // SAFETY: a live state.
                unsafe { lsr::src_reset(c.0) };
            }
            1 => {
                let q = if r.u64().is_multiple_of(4) {
                    [0.0, 1.0 / 257.0, 257.0, -1.0, f64::INFINITY][(r.u64() % 5) as usize]
                } else {
                    pick_ratio(&mut r)
                };
                let a = rs.set_ratio(q).err().and_then(Error::code).unwrap_or(0);
                // SAFETY: a live state.
                assert_eq!(
                    a,
                    unsafe { lsr::src_set_ratio(c.0, q) },
                    "set_ratio: {}",
                    ctx()
                );
            }
            2 => {
                rs = rs.clone();
                c = c.try_clone();
            }
            _ => {}
        }
        let before = ratio;
        ratio = next_ratio(&mut r, ratio);
        let q = if r.u64().is_multiple_of(100) {
            257.0
        } else {
            ratio
        };
        let (n, m) = (frames(&mut r), frames(&mut r));
        // a fall onto 1/256 often ends the stream (`HIT_BEFORE_BUFFER` needs both at once)
        let falls = ratio == 1.0 / 256.0 && before > ratio;
        let eoi = r.u64().is_multiple_of(if falls { 2 } else { 16 });
        let _ = process_both(&mut rs, &c, &mut r, n, m, q, eoi, &ctx);
    }
}

fn hits() -> [usize; 21] {
    HITS.with(|h| std::array::from_fn(|i| h[i].get()))
}

/// The channel counts tested: each sinc path (mono, stereo, quad, hex) and the generic one.
const CHANNELS: [usize; 7] = [1, 2, 3, 4, 5, 6, 8];

#[test]
fn linear_and_zoh_process() {
    for conv in [ConverterType::Linear, ConverterType::ZeroOrderHold] {
        for (i, ch) in CHANNELS.into_iter().enumerate() {
            process_run(conv, ch, 100 + i as u64, 2000);
        }
    }
    let h = hits();
    use interp::{HIT_FIRST_BREAK, HIT_LAST_VALUE, HIT_NO_INPUT, HIT_PAST_INPUT, HIT_RAMP};
    for (i, what) in [
        (HIT_LAST_VALUE, "last_value"),
        (HIT_FIRST_BREAK, "first break"),
        (HIT_PAST_INPUT, "past input"),
        (HIT_RAMP, "ramp"),
        (HIT_NO_INPUT, "no input"),
    ] {
        assert!(h[i] > 0, "interp path {what} never reached: {h:?}");
    }
    eprintln!(
        "sample-rate vs libsamplerate: linear, ZOH × {} channel counts, 28000 process calls \
         bit-exact (output, state)",
        CHANNELS.len()
    );
}

#[test]
fn sinc_process() {
    for conv in [
        ConverterType::SincFastest,
        ConverterType::SincMediumQuality,
        ConverterType::SincBestQuality,
    ] {
        for (i, ch) in CHANNELS.into_iter().enumerate() {
            process_run(conv, ch, 200 + i as u64, 1000);
        }
    }
    let h = hits();
    use sinc::{
        HIT_APPEND, HIT_END, HIT_END_CLIPPED, HIT_END_MOVE, HIT_INITIAL, HIT_MOVE, HIT_RAMP,
        HIT_STARVED, HIT_TERMINATE, HIT_UNDERFLOW,
    };
    for (i, what) in [
        (HIT_INITIAL, "initial"),
        (HIT_APPEND, "append"),
        (HIT_MOVE, "move"),
        (HIT_END, "end"),
        (HIT_END_MOVE, "end move"),
        (HIT_END_CLIPPED, "end clipped"),
        (HIT_TERMINATE, "terminate"),
        (HIT_UNDERFLOW, "underflow"),
        (HIT_RAMP, "ramp"),
        (HIT_STARVED, "starved"),
    ] {
        assert!(h[i] > 0, "sinc path {what} never reached: {h:?}");
    }
    assert!(
        h[sinc::HIT_BEFORE_BUFFER] > 0,
        "a fall onto 1/256 before the buffer never reached: {h:?}"
    );
    // the dispatch picks the AVX2 kernel wherever the CPU has it (6 mutants hid without this)
    #[cfg(all(target_arch = "x86_64", not(portable)))]
    if std::arch::is_x86_feature_detected!("avx2") {
        use crate::simd::{HIT_AVX2_BLOCKS, HIT_LANES_BLOCKS, HIT_POLY_BLOCKS};
        for (i, what) in [
            (HIT_AVX2_BLOCKS, "AVX2"),
            (HIT_POLY_BLOCKS, "polyphase"),
            (HIT_LANES_BLOCKS, "4/6-channel lanes"),
        ] {
            assert!(h[i] > 0, "the {what} kernel never ran: {h:?}");
        }
    }
    eprintln!(
        "sample-rate vs libsamplerate: 3 sinc × {} channel counts, 21000 process calls \
         bit-exact (output, state)",
        CHANNELS.len()
    );
}

/// The callback input both sides read: chunk `k` of stream `seed` (a ragged tail included,
/// which the C's frame count ignores and the port's callback drops; often less than a frame:
/// the end of the input).
fn chunk(seed: u64, k: u64, ch: usize) -> Vec<f32> {
    let mut r = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(k));
    let n = frames(&mut r) * ch + (r.u64() % ch as u64) as usize;
    input(&mut r, n)
}

/// The C callback's data: the chunks it handed out (alive while the C may read them), each
/// after a guard frame (see the module doc): the previous chunk's last frame, or after a reset
/// the chunk's own first frame (what `last_value` holds when the C would read the guard).
struct Script {
    seed: u64,
    k: u64,
    ch: usize,
    chunks: Vec<Vec<f32>>,
    last: Option<Vec<f32>>,
}

unsafe extern "C" fn c_callback(data: *mut std::ffi::c_void, out: *mut *mut f32) -> c_long {
    // SAFETY: `data` is the test's live Script.
    let s = unsafe { &mut *data.cast::<Script>() };
    let ch = s.ch;
    let x = chunk(s.seed, s.k, ch);
    s.k += 1;
    let n = x.len() / ch;
    if n == 0 {
        return 0;
    }
    let mut buf = s.last.take().unwrap_or_else(|| x[..ch].to_vec());
    buf.extend_from_slice(&x);
    s.last = Some(x[(n - 1) * ch..n * ch].to_vec());
    // SAFETY: `out` is the C's pointer slot; buf's heap data stays put inside `chunks`.
    unsafe { *out = buf.as_mut_ptr().add(ch) };
    s.chunks.push(buf);
    n as c_long
}

/// A ≥ `calls`-read callback sequence of one converter and channel count (at `fixed`, else
/// varispeed).
fn callback_run(conv: ConverterType, ch: usize, seed: u64, calls: usize, fixed: Option<f64>) {
    let mut r = Rng::new(seed);
    let k = std::rc::Rc::new(std::cell::Cell::new(0u64));
    let rust_k = std::rc::Rc::clone(&k);
    let rust_cb = move |v: &mut Vec<f32>| {
        let x = chunk(seed, rust_k.get(), ch);
        v.extend_from_slice(&x[..x.len() / ch * ch]);
        rust_k.set(rust_k.get() + 1);
    };
    let mut rs = CallbackResampler::new(rust_cb, conv, ch).unwrap();
    // Raw from here on: the C holds the pointer, so the Rust side reborrows from it for each
    // access (a `Box` used after handing out `&raw mut *script` invalidates the C's pointer
    // under Stacked Borrows).
    let sp = Box::into_raw(Box::new(Script {
        seed,
        k: 0,
        ch,
        chunks: Vec::new(),
        last: None,
    }));
    // SAFETY: `sp` is live until the `from_raw` below; no other reference is held across a C
    // call.
    let script = || unsafe { &mut *sp };
    let mut e = 0;
    // SAFETY: the callback and its data outlive the state (dropped first, below).
    let mut c = C(unsafe {
        lsr::src_callback_new(c_callback, conv.index(), ch as c_int, &mut e, sp.cast())
    });
    assert!(!c.0.is_null() && e == 0);
    let mut ratio = pick_ratio(&mut r);
    for call in 0..calls {
        let ctx = || format!("callback {conv:?} {ch} ch seed {seed} call {call}");
        match r.u64() % 64 {
            0 => {
                rs.reset();
                script().last = None;
                // SAFETY: a live state.
                unsafe { lsr::src_reset(c.0) };
            }
            1 => {
                let q = fixed.unwrap_or_else(|| pick_ratio(&mut r));
                let a = rs.set_ratio(q).err().and_then(Error::code).unwrap_or(0);
                // SAFETY: a live state.
                assert_eq!(
                    a,
                    unsafe { lsr::src_set_ratio(c.0, q) },
                    "set_ratio: {}",
                    ctx()
                );
            }
            2 => {
                rs = rs.clone();
                c = c.try_clone();
            }
            _ => {}
        }
        ratio = next_ratio(&mut r, ratio);
        let q = if r.u64().is_multiple_of(50) {
            1.0 / 300.0
        } else {
            fixed.unwrap_or(ratio)
        };
        let m = frames(&mut r);
        let tail = (r.u64() % ch as u64) as usize;
        let mut out = garbage(&mut r, m * ch + tail + 3);
        let mut cout = out.clone();
        let pending = hits()[crate::HIT_READ_PENDING];
        let got = rs.read(&mut out[..m * ch + tail], q);
        // (the read returned the frames it wrote, the error waits: not compared either)
        if got == Err(Error::Ended) || hits()[crate::HIT_READ_PENDING] > pending {
            // Data after the callback's end (a read after the end without a reset): the port
            // refuses it, the C takes it on linear/ZOH and loops forever on sinc: restart both.
            ENDED_READS.with(|e| e.set(e.get() + 1));
            restart(&mut rs.state, &c);
            (rs.saved_at, rs.saved_frames) = (0, 0);
            script().last = None;
            script().k = k.get();
            continue;
        }
        // SAFETY: cout holds m frames; the callback's data is live.
        let n = unsafe { lsr::src_callback_read(c.0, q, m as c_long, cout.as_mut_ptr()) };
        match got {
            Ok(g) => assert_eq!(g as c_long, n, "frames read: {}", ctx()),
            Err(x) => {
                assert_eq!(n, 0, "{}", ctx());
                assert_eq!(x.code(), Some(c.raw().error), "error: {}", ctx());
            }
        }
        if let Some(i) = first_difference(&out, &cout) {
            panic!("output differs first at {i}: {}", ctx());
        }
        assert_eq!(k.get(), script().k, "callback calls: {}", ctx());
        check(&rs.state, &c, rs.saved_frames, &ctx);
    }
    drop(c);
    // SAFETY: from `into_raw` above; the state that used it is gone.
    drop(unsafe { Box::from_raw(sp) });
}

#[test]
fn callback_api() {
    for conv in ConverterType::ALL {
        for (i, ch) in CHANNELS.into_iter().enumerate() {
            callback_run(conv, ch, 300 + i as u64, 1000, None);
        }
    }
    assert!(
        ENDED_READS.with(std::cell::Cell::get) > 0,
        "the read after the end never reached"
    );
    eprintln!(
        "sample-rate vs libsamplerate: 5 converters × {} channel counts, 35000 callback reads \
         bit-exact (output, state, callback calls)",
        CHANNELS.len()
    );
}

thread_local! {
    /// How often a callback read met data after the end ([`Error::Ended`]).
    static ENDED_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The C's `src_callback_read` never returns when a sinc stream is read past its end without a
/// reset while the callback still supplies input (linear and ZOH take it); the port's returns
/// [`Error::Ended`] on every converter, until a reset.
#[test]
fn read_after_the_end_is_ended() {
    for conv in ConverterType::ALL {
        let mut k = 0;
        let cb = move |v: &mut Vec<f32>| {
            k += 1;
            if k != 2 {
                v.extend([0.5f32; 100]);
            }
        };
        let mut rs = CallbackResampler::new(cb, conv, 1).unwrap();
        let mut out = vec![0f32; 1000];
        // sinc flushes after the empty fill and meets the data in the same read (the error
        // then waits for the next one); linear and ZOH return at the empty fill, and meet the
        // data on the next read. Either way the stream's frames come first.
        let pending = hits()[crate::HIT_READ_PENDING];
        assert!(rs.read(&mut out, 1.0).unwrap() >= 99, "{conv:?}");
        assert_eq!(
            hits()[crate::HIT_READ_PENDING] > pending,
            conv.index() < 3,
            "{conv:?}"
        );
        assert_eq!(rs.read(&mut out, 1.0), Err(Error::Ended), "{conv:?}");
        assert_eq!(rs.read(&mut out, 1.0), Err(Error::Ended), "{conv:?}");
        rs.reset();
        assert!(rs.read(&mut out[..50], 1.0).unwrap() > 0, "{conv:?}");
    }
}

#[test]
fn simple_api() {
    let mut r = Rng::new(400);
    for case in 0..3000 {
        let conv = ConverterType::ALL[(r.u64() % 5) as usize];
        let ch = 1 + (r.u64() % 7) as usize;
        let ratio = if r.u64().is_multiple_of(20) {
            300.0
        } else {
            pick_ratio(&mut r)
        };
        let (n, m) = (frames(&mut r), frames(&mut r));
        let x = input(&mut r, n * ch);
        let mut out = garbage(&mut r, m * ch);
        let mut cout = out.clone();
        let got = convert_into(&x, &mut out, ratio, conv, ch);
        // The guard frame (module doc): a new converter's last_value is the first frame.
        let mut cin = x.get(..ch).unwrap_or(&vec![0.0; ch]).to_vec();
        cin.extend_from_slice(&x);
        let mut d = lsr::SrcData {
            // SAFETY (pointer arithmetic): inside cin.
            data_in: unsafe { cin.as_ptr().add(ch) },
            data_out: cout.as_mut_ptr(),
            input_frames: n as c_long,
            output_frames: m as c_long,
            input_frames_used: 0,
            output_frames_gen: 0,
            end_of_input: 0,
            src_ratio: ratio,
        };
        // SAFETY: `d` describes live buffers of the stated sizes.
        let e = unsafe { lsr::src_simple(&mut d, conv.index(), ch as c_int) };
        let ctx = format!("simple case {case}: {conv:?} {ch} ch ratio {ratio} n {n} m {m}");
        match got {
            Ok(p) => {
                assert_eq!(e, 0, "{ctx}");
                assert_eq!(p.input_frames_used as c_long, d.input_frames_used, "{ctx}");
                assert_eq!(p.output_frames_gen as c_long, d.output_frames_gen, "{ctx}");
            }
            Err(x) => assert_eq!(x.code(), Some(e), "{ctx}"),
        }
        assert_eq!(bits(&out), bits(&cout), "{ctx}");
    }
    eprintln!("sample-rate vs libsamplerate: 3000 simple calls bit-exact");
}

/// Inputs with infinities, NaNs and huge values: the same NaNs and infinities out.
#[test]
fn wild_input() {
    for (i, conv) in ConverterType::ALL.into_iter().enumerate() {
        for ch in [1usize, 2, 5] {
            let mut r = Rng::new(500 + i as u64);
            let mut rs = Resampler::new(conv, ch).unwrap();
            let c = C::new(conv, ch);
            let mut ratio = pick_ratio(&mut r);
            for call in 0..300 {
                ratio = next_ratio(&mut r, ratio);
                let n = frames(&mut r);
                let m = frames(&mut r);
                let ctx = || format!("wild {conv:?} {ch} ch call {call}");
                let eoi = r.u64().is_multiple_of(32);
                WILD.with(|w| w.set(true));
                let _ = process_both(&mut rs, &c, &mut r, n, m, ratio, eoi, &ctx);
                WILD.with(|w| w.set(false));
            }
            WILD.with(|w| w.set(true));
            callback_run(conv, ch, 550 + i as u64, 300, None);
            WILD.with(|w| w.set(false));
        }
    }
}

/// Ratio 1 held (no varispeed step ever): sinc stereo through `process`, every converter in
/// stereo through the callback.
#[test]
fn constant_unit_ratio() {
    for conv in ConverterType::ALL {
        callback_run(conv, 2, 700 + conv.index() as u64, 300, Some(1.0));
        if conv.index() >= 3 {
            continue;
        }
        let mut r = Rng::new(710 + conv.index() as u64);
        let mut rs = Resampler::new(conv, 2).unwrap();
        let c = C::new(conv, 2);
        for call in 0..300 {
            let (n, m) = (frames(&mut r), frames(&mut r));
            let eoi = r.u64().is_multiple_of(64);
            let ctx = || format!("ratio 1 {conv:?} call {call}");
            let _ = process_both(&mut rs, &c, &mut r, n, m, 1.0, eoi, &ctx);
        }
    }
}

#[test]
fn many_channels() {
    for conv in ConverterType::ALL {
        process_run(conv, 128, 600, 60);
    }
    for conv in [ConverterType::Linear, ConverterType::ZeroOrderHold] {
        process_run(conv, 200, 601, 60);
    }
}

#[test]
fn errors_names_and_ratios() {
    for i in -1..7 {
        let mut e = 0;
        // SAFETY: src_new with any converter number; deleted at once.
        let p = unsafe { lsr::src_new(i, 1, &mut e) };
        // SAFETY: p is null or a live state.
        unsafe { lsr::src_delete(p) };
        let conv = ConverterType::from_index(i);
        assert_eq!(conv.is_none(), e == SRC_ERR_BAD_CONVERTER, "converter {i}");
        // SAFETY: the C returns static strings or null.
        let name = |s: *const std::ffi::c_char| unsafe {
            (!s.is_null()).then(|| std::ffi::CStr::from_ptr(s).to_str().unwrap())
        };
        // SAFETY: plain calls.
        let (n, d) = unsafe { (lsr::src_get_name(i), lsr::src_get_description(i)) };
        assert_eq!(conv.map(ConverterType::name), name(n));
        assert_eq!(conv.map(ConverterType::description), name(d));
    }
    for conv in ConverterType::ALL {
        let max = if conv.index() < 3 {
            128
        } else {
            i32::MAX as usize
        };
        assert_eq!(
            Resampler::new(conv, 0).unwrap_err(),
            Error::BadChannelCount { channels: 0, max }
        );
        let sinc = conv.index() < 3;
        let mut e = 0;
        // SAFETY: as above.
        unsafe { lsr::src_delete(lsr::src_new(conv.index(), 129, &mut e)) };
        assert_eq!(
            Resampler::new(conv, 129)
                .err()
                .and_then(Error::code)
                .unwrap_or(0),
            e
        );
        assert_eq!(e != 0, sinc);
    }
    for code in 0..24 {
        // SAFETY: the C returns static strings (null from 24 on).
        let s = unsafe { lsr::src_strerror(code) };
        // SAFETY: as above.
        let s = unsafe { std::ffi::CStr::from_ptr(s) }.to_str().unwrap();
        // the errors whose text is the C's (the others carry their detail)
        let ours = [
            Error::BadSrcRatio,
            Error::BadChannelCount {
                channels: 0,
                max: 128,
            },
            Error::SincPrepareDataBadLen,
            Error::BadInternalState,
        ]
        .into_iter()
        .find(|e| e.code() == Some(code));
        if let Some(e) = ours {
            assert_eq!(e.to_string(), s, "strerror {code}");
        }
    }
    let mut r = Rng::new(700);
    let edges = [
        0.0,
        1.0 / 256.0,
        1.0 / 256.0 - 1e-18,
        256.0,
        256.000001,
        -1.0,
        f64::INFINITY,
    ];
    for ratio in edges
        .into_iter()
        .chain((0..1000).map(|_| pick_ratio(&mut r) * 1.0001))
    {
        // SAFETY: plain call.
        let c = unsafe { lsr::src_is_valid_ratio(ratio) } != 0;
        assert_eq!(is_valid_ratio(ratio), c, "{ratio}");
    }
    // The C accepts NaN (its checks are comparisons); this port refuses it.
    // SAFETY: plain call.
    assert_eq!(unsafe { lsr::src_is_valid_ratio(f64::NAN) }, 1);
    assert!(!is_valid_ratio(f64::NAN));
    let mut rs = Resampler::new(ConverterType::Linear, 1).unwrap();
    assert_eq!(rs.set_ratio(f64::NAN), Err(Error::BadSrcRatio));
    assert_eq!(
        rs.process(&[0.0], &mut [0.0], f64::NAN, false),
        Err(Error::BadSrcRatio)
    );
}

/// The C's linear converter reads the frame before `data_in` (a 1-frame call while
/// `last_position < 1`): its output follows whatever is there; the port's is the guard
/// frame's, `last_value`.
#[test]
fn c_linear_reads_before_its_input() {
    let mut rs = Resampler::new(ConverterType::Linear, 1).unwrap();
    let c = C::new(ConverterType::Linear, 1);
    let mut out = [0f32; 8];
    let _ = rs.process(&[0.25, 0.5], &mut out, 0.75, false).unwrap();
    let mut d = lsr::SrcData {
        data_in: [0.25f32, 0.5].as_ptr(),
        data_out: [0f32; 8].as_mut_ptr(),
        input_frames: 2,
        output_frames: 8,
        input_frames_used: 0,
        output_frames_gen: 0,
        end_of_input: 0,
        src_ratio: 0.75,
    };
    // SAFETY: live buffers of the stated sizes (the temporaries live to the end of the statement).
    assert_eq!(unsafe { lsr::src_process(c.0, &mut d) }, 0);
    assert!(rs.state.c.last_position < 1.0);
    let via = |g: f32| {
        let c2 = c.try_clone();
        let cin = [g, 1.0];
        let mut o = [0f32; 4];
        let mut d = lsr::SrcData {
            // SAFETY: inside cin.
            data_in: unsafe { cin.as_ptr().add(1) },
            data_out: o.as_mut_ptr(),
            input_frames: 1,
            output_frames: 4,
            input_frames_used: 0,
            output_frames_gen: 0,
            end_of_input: 0,
            src_ratio: 0.75,
        };
        // SAFETY: as above.
        assert_eq!(unsafe { lsr::src_process(c2.0, &mut d) }, 0);
        o[0]
    };
    let (a, b) = (via(0.5), via(-7.0));
    assert_ne!(a, b, "the C's output depends on the frame before its input");
    let mut o = [0f32; 4];
    let _ = rs.process(&[1.0], &mut o, 0.75, false).unwrap();
    assert_eq!(
        o[0].to_bits(),
        a.to_bits(),
        "the port reads last_value (0.5)"
    );
}

/// A ratio falling onto 1/256 right before the end of input: the end-of-input move starts
/// before the buffer (`half_filter_chan_len > b_current`), where the C reads before its heap
/// buffer (valgrind: "Invalid read … before a block"; 15 channels: SIGSEGV). Every call up to
/// that one is compared with the C; that call and the flush after it run the port only (the
/// missing history is silence), finite and complete.
#[test]
fn end_move_before_the_buffer() {
    let cases = [
        (ConverterType::SincFastest, 1, 2000),
        (ConverterType::SincFastest, 2, 2644),
        (ConverterType::SincFastest, 15, 2644),
        (ConverterType::SincMediumQuality, 1, 10000),
    ];
    for (conv, ch, n1) in cases {
        let before = hits();
        let mut r = Rng::new(n1 as u64 * 31 + ch as u64);
        let mut rs = Resampler::new(conv, ch).unwrap();
        let c = C::new(conv, ch);
        let ctx = || format!("{conv:?} {ch}");
        let _ = process_both(&mut rs, &c, &mut r, n1, 1, 0.003_908_125, false, &ctx);
        let x = input(&mut r, 3000 * ch);
        let mut out = vec![0f32; 64 * ch];
        let (mut at, mut total) = (0, 0);
        loop {
            let p = rs.process(&x[at..], &mut out, 1.0 / 256.0, true).unwrap();
            assert!(
                out[..p.output_frames_gen * ch]
                    .iter()
                    .all(|v| v.is_finite()),
                "{}",
                ctx()
            );
            at += p.input_frames_used * ch;
            total += p.output_frames_gen;
            if p.output_frames_gen == 0 {
                break;
            }
        }
        assert_eq!(at, x.len(), "{}", ctx());
        assert!(total > 0, "{}", ctx());
        assert!(
            hits()[sinc::HIT_BEFORE_BUFFER] > before[sinc::HIT_BEFORE_BUFFER],
            "{}",
            ctx()
        );
    }
}

/// The end padding clipped (`b_end == b_len`) with the right half's first tap reaching past
/// `b_end`, into the guard samples (`b_len ≡ 1 mod ch`, the filter's reach without slack): the
/// C reads them too, and its assert fires there, so the strict oracle aborts; the C built with
/// `-DNDEBUG` gives these 803 frames (hash `2093e1b20f3544e9` on the review's input). The port's
/// first call is compared, the flush runs the port only (debug assertions on in tests).
#[test]
fn end_reads_the_guard() {
    let (conv, ch, ratio) = (ConverterType::SincBestQuality, 2, 0.004_754_484_497_058_475);
    let before = hits();
    let mut r = Rng::new(35);
    let mut rs = Resampler::new(conv, ch).unwrap();
    let c = C::new(conv, ch);
    let p = process_both(&mut rs, &c, &mut r, 100_112, 145, ratio, false, &|| {
        String::new()
    });
    let x = input(&mut r, (172_765 - p.input_frames_used) * ch);
    let mut out = vec![0f32; 4096 * ch];
    let (mut at, mut total) = (0, p.output_frames_gen);
    loop {
        let p = rs.process(&x[at..], &mut out, ratio, true).unwrap();
        at += p.input_frames_used * ch;
        total += p.output_frames_gen;
        if p.output_frames_gen == 0 {
            break;
        }
    }
    assert_eq!(total, 803);
    assert!(hits()[sinc::HIT_END_CLIPPED] > before[sinc::HIT_END_CLIPPED]);
}

#[test]
fn coeffs_are_the_c_tables() {
    let tables: [(&[f32], i32); 3] = [
        (
            &crate::fastest_coeffs::COEFFS,
            crate::fastest_coeffs::INCREMENT,
        ),
        (
            &crate::mid_qual_coeffs::COEFFS,
            crate::mid_qual_coeffs::INCREMENT,
        ),
        (
            &crate::high_qual_coeffs::COEFFS,
            crate::high_qual_coeffs::INCREMENT,
        ),
    ];
    for (i, (t, inc)) in tables.into_iter().enumerate() {
        let (mut ci, mut n) = (0, 0);
        // SAFETY: the shim returns a static table of `n` floats.
        let c = unsafe {
            std::slice::from_raw_parts(lsr::lsr_coeffs(i as c_int, &mut ci, &mut n), n as usize)
        };
        assert_eq!((inc, bits(t)), (ci, bits(c)), "table {i}");
    }
}

#[test]
fn pcm_conversions() {
    let all: Vec<i16> = (i16::MIN..=i16::MAX).collect();
    let (mut a, mut b) = (vec![0f32; all.len()], vec![0f32; all.len()]);
    short_to_float(&all, &mut a);
    // SAFETY: both hold all.len() samples.
    unsafe { lsr::src_short_to_float_array(all.as_ptr(), b.as_mut_ptr(), all.len() as c_int) };
    assert_eq!(bits(&a), bits(&b));
    let mut r = Rng::new(800);
    let edge = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.99997,
        32767.0 / 32768.0,
        32767.5 / 32768.0,
        -32768.5 / 32768.0,
        0.5 / 32768.0,
        1.5 / 32768.0,
        -0.5 / 32768.0,
        2.0,
        f32::MAX,
        f32::MIN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::MIN_POSITIVE,
        1e-45,
    ];
    let mut f: Vec<f32> = edge.to_vec();
    f.extend((0..1 << 20).map(|i| match i % 3 {
        0 => f32::from_bits(r.u64() as u32),
        1 => r.unit() * 1.01,
        _ => ((r.u64() % 70000) as f32 - 35000.0 + 0.5 * (r.u64() % 3) as f32) / 32768.0,
    }));
    let (mut s, mut cs) = (vec![0i16; f.len()], vec![0i16; f.len()]);
    float_to_short(&f, &mut s);
    // SAFETY: both hold f.len() samples.
    unsafe { lsr::src_float_to_short_array(f.as_ptr(), cs.as_mut_ptr(), f.len() as c_int) };
    assert_eq!(s, cs);
    let (mut n, mut cn) = (vec![0i32; f.len()], vec![0i32; f.len()]);
    float_to_int(&f, &mut n);
    // SAFETY: as above.
    unsafe { lsr::src_float_to_int_array(f.as_ptr(), cn.as_mut_ptr(), f.len() as c_int) };
    assert_eq!(n, cn);
    let ints: Vec<i32> = [0, 1, -1, i32::MAX, i32::MIN, 1 << 24, (1 << 24) + 1]
        .into_iter()
        .chain((0..1 << 20).map(|_| r.u64() as i32))
        .collect();
    let (mut a, mut b) = (vec![0f32; ints.len()], vec![0f32; ints.len()]);
    int_to_float(&ints, &mut a);
    // SAFETY: as above.
    unsafe { lsr::src_int_to_float_array(ints.as_ptr(), b.as_mut_ptr(), ints.len() as c_int) };
    assert_eq!(bits(&a), bits(&b));
}

/// Whole inputs that end a few samples from the buffer's end, so prepare_data's append/move
/// and end-move tests meet their equality cases.
#[test]
fn buffer_end_edges() {
    let mut r = Rng::new(900);
    for conv in [ConverterType::SincFastest, ConverterType::SincMediumQuality] {
        for ch in [1usize, 2, 4] {
            let probe = Resampler::new(conv, ch).unwrap();
            let Kind::Sinc(f) = &probe.state.kind else {
                unreachable!()
            };
            let (b_len, inc, half_len) = (f.b_len as usize, f.index_inc, f.coeff_half_len);
            let count = (f64::from(half_len) + 2.0) / f64::from(inc);
            let half = ch * (count.round() as usize + 1);
            for extra in 0..12 {
                for eoi in [false, true] {
                    let n = (b_len - 2 * half - extra) / ch;
                    let mut rs = Resampler::new(conv, ch).unwrap();
                    let c = C::new(conv, ch);
                    let ctx = || format!("edges {conv:?} {ch} ch n {n} eoi {eoi}");
                    let _ = process_both(&mut rs, &c, &mut r, n, n + 4096, 1.0, eoi, &ctx);
                    for _ in 0..4 {
                        let _ = process_both(&mut rs, &c, &mut r, 64, 4096, 1.0, eoi, &ctx);
                    }
                }
            }
        }
    }
}

/// The rare end-of-input paths on every sinc layout (mono, stereo, quad, hex, generic): whole
/// inputs that end a few samples short of the buffer's end (`buffer_end_edges` at other ratios;
/// near 1/256 the filter's half nearly fills the buffer, and the end padding is clipped: the
/// kernels' reach into the guard samples), and chunked ones for the refill move; compared with
/// the C per call.
#[test]
fn end_paths_per_layout() {
    let paths = [sinc::HIT_MOVE, sinc::HIT_END_MOVE, sinc::HIT_END_CLIPPED];
    for conv in [
        ConverterType::SincFastest,
        ConverterType::SincMediumQuality,
        ConverterType::SincBestQuality,
    ] {
        for ch in [1usize, 2, 3, 4, 6] {
            let mut seen = [false; 3];
            let mut tries = 0;
            let mut r = Rng::new(conv.index() as u64 * 100 + ch as u64);
            while seen.contains(&false) {
                tries += 1;
                assert!(
                    tries <= 200,
                    "{conv:?} {ch} ch: paths {paths:?} seen {seen:?}"
                );
                let mut rs = Resampler::new(conv, ch).unwrap();
                let Kind::Sinc(f) = &rs.state.kind else {
                    unreachable!()
                };
                let (b_len, inc, half_len) = (f.b_len as usize, f.index_inc, f.coeff_half_len);
                let ratio = match tries % 3 {
                    0 => 1.0,
                    1 => 1.0 / 256.0,
                    _ => 1.0 / 256.0 * (1.0 + f64::from(r.unit().abs()) * 0.3),
                };
                let count = (f64::from(half_len) + 2.0) / f64::from(inc) / ratio.min(1.0);
                let half = ch * (count.round() as usize + 1);
                let Some(n) = b_len.checked_sub(2 * half + (r.u64() % 8) as usize) else {
                    continue;
                };
                let n = n / ch;
                let c = C::new(conv, ch);
                let before = hits();
                let ctx = || format!("end paths {conv:?} {ch} ch n {n} ratio {ratio}");
                // whole, or in chunks of up to a third
                let chunk = if r.u64().is_multiple_of(2) {
                    n
                } else {
                    1 + n / 3
                };
                let mut left = n;
                for _ in 0..1000 {
                    let k = left.min(chunk);
                    let p = process_both(&mut rs, &c, &mut r, k, 4096, ratio, k == left, &ctx);
                    left -= p.input_frames_used;
                    if p.output_frames_gen == 0 && p.input_frames_used == 0 && left == 0 {
                        break;
                    }
                }
                let h = hits();
                for (k, &i) in paths.iter().enumerate() {
                    seen[k] |= h[i] > before[i];
                }
            }
        }
    }
}
