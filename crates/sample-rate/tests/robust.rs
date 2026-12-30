//! Hostile input through the public API, no C oracle (the test profile keeps overflow checks
//! on): invalid arguments are their error and leave the converter as it was; NaN, ±inf, huge
//! and subnormal samples never panic (finite input in range gives finite output); errors
//! display the C's texts or their detail; `Debug` stays short. The port's own API: partial
//! frames, input after the end, `convert` and `output_frames_max`, the small accessors, `reset`
//! (a new converter), a panicking callback (the converter stays usable), the features.

use sample_rate::{
    CallbackResampler, ConverterType, Error, Processed, Resampler, convert, convert_into,
    float_to_int, float_to_short, int_to_float, output_frames_max, short_to_float,
};

/// The converters compiled in (a sinc converter is a feature).
fn converters() -> impl Iterator<Item = ConverterType> {
    ConverterType::ALL
        .into_iter()
        .filter(|&c| Resampler::new(c, 1).is_ok())
}

/// `n` samples of xorshift noise at `amp`, every 37th replaced by `spike`.
fn signal(n: usize, amp: f32, spike: f32) -> Vec<f32> {
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    (0..n)
        .map(|j| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            if j % 37 == 36 {
                spike
            } else {
                amp * ((s >> 40) as f32 / (1 << 23) as f32 - 1.0)
            }
        })
        .collect()
}

#[test]
fn invalid_arguments_are_rejected() {
    for conv in ConverterType::ALL {
        let sinc = conv.index() < 3;
        for (ch, ok) in [(0, false), (1, true), (128, true), (129, !sinc)] {
            // as the C: no channels first, then the converter, then sinc's channel limit
            let max = if sinc { 128 } else { i32::MAX as usize };
            let want = if ch == 0 {
                Err(Error::BadChannelCount { channels: 0, max })
            } else if Resampler::new(conv, 1).is_err() {
                Err(Error::ConverterNotCompiled(conv))
            } else if ok {
                Ok(())
            } else {
                Err(Error::BadChannelCount { channels: ch, max })
            };
            assert_eq!(Resampler::new(conv, ch).map(|_| ()), want, "{conv:?} {ch}");
            let cb = CallbackResampler::new(|_: &mut Vec<f32>| {}, conv, ch);
            assert_eq!(cb.map(|_| ()), want, "callback {conv:?} {ch}");
        }
    }
    for conv in converters() {
        let mut r = Resampler::new(conv, 2).unwrap();
        let mut out = [0f32; 64];
        for q in [
            0.0,
            -1.0,
            f64::NAN,
            f64::INFINITY,
            1.0 / 257.0,
            257.0,
            5e-324,
        ] {
            assert_eq!(r.set_ratio(q), Err(Error::BadSrcRatio), "{q}");
            let p = r.process(&[0.5; 64], &mut out, q, false);
            assert_eq!(p, Err(Error::BadSrcRatio), "{conv:?} {q}");
            assert_eq!(
                convert_into(&[0.5; 8], &mut out, q, conv, 2),
                Err(Error::BadSrcRatio)
            );
        }
        for q in [1.0 / 256.0, 256.0] {
            assert_eq!(r.set_ratio(q), Ok(()), "{q}");
        }
    }
}

/// A refused call (a bad ratio) leaves the converter as it was: the stream continues exactly
/// as on a converter that never saw it.
#[test]
fn errors_leave_the_converter_unchanged() {
    let x = signal(4000, 0.5, 0.0);
    for conv in converters() {
        let (mut a, mut b) = (
            Resampler::new(conv, 2).unwrap(),
            Resampler::new(conv, 2).unwrap(),
        );
        let (mut oa, mut ob) = (vec![0f32; 3000], vec![0f32; 3000]);
        let (mut at_a, mut at_b) = (0, 0);
        for k in 0..6 {
            if k % 2 == 1 {
                assert!(a.process(&x[at_a..], &mut oa, f64::NAN, false).is_err());
            }
            let pa = a
                .process(&x[at_a..at_a + 600], &mut oa, 1.5, k == 5)
                .unwrap();
            let pb = b
                .process(&x[at_b..at_b + 600], &mut ob, 1.5, k == 5)
                .unwrap();
            assert_eq!(pa, pb, "{conv:?} call {k}");
            assert_eq!(oa, ob, "{conv:?} call {k}");
            (at_a, at_b) = (
                at_a + 2 * pa.input_frames_used,
                at_b + 2 * pb.input_frames_used,
            );
        }
    }
}

/// Every converter, through the full and the callback API, on far out-of-range and
/// non-finite samples at several ratios: no panic, every count within its buffer.
#[test]
fn hostile_input_never_panics() {
    let cases = [
        (1e30, 0.0),
        (f32::MAX, f32::MIN),
        (0.5, f32::NAN),
        (0.5, f32::INFINITY),
        (0.5, f32::NEG_INFINITY),
        (1e-40, 1e-45),
        (f32::NAN, f32::NAN),
    ];
    for conv in converters() {
        for ch in [1usize, 2, 3, 6] {
            for (amp, spike) in cases {
                let x = signal(600 * ch, amp, spike);
                // 1/256 (the longest filter: best sinc ~73k taps a frame) on mono only, keeping
                // packagers' unoptimised `cargo test` short
                let ratios: &[f64] = if ch == 1 {
                    &[1.0 / 256.0, 0.37, 256.0]
                } else {
                    &[0.37, 256.0]
                };
                for &q in ratios {
                    let mut r = Resampler::new(conv, ch).unwrap();
                    let mut out = vec![0f32; 1024 * ch];
                    let mut at = 0;
                    for k in 0..16 {
                        let eoi = at == x.len();
                        let n = (x.len() - at).min(250 * ch);
                        let p: Processed = r.process(&x[at..at + n], &mut out, q, eoi).unwrap();
                        assert!(p.input_frames_used * ch <= n && p.output_frames_gen <= 1024);
                        at += p.input_frames_used * ch;
                        if eoi && p.output_frames_gen == 0 || k == 15 {
                            break;
                        }
                    }
                }
                let mut k = 0;
                let x2 = x.clone();
                let mut cb = CallbackResampler::new(
                    move |v: &mut Vec<f32>| {
                        let s = (k * 500 * ch) % x2.len();
                        v.extend_from_slice(&x2[s..(s + 500 * ch).min(x2.len())]);
                        k += 1;
                    },
                    conv,
                    ch,
                )
                .unwrap();
                let mut out = vec![0f32; 100 * ch];
                for q in [0.5, 1.0, 3.0] {
                    assert!(cb.read(&mut out, q).unwrap() <= 100);
                }
            }
        }
    }
    // the PCM helpers on the same values
    let x = signal(4096, f32::MAX, f32::NAN);
    let (mut s, mut i, mut f) = (
        vec![0i16; x.len()],
        vec![0i32; x.len()],
        vec![0f32; x.len()],
    );
    float_to_short(&x, &mut s);
    float_to_int(&x, &mut i);
    short_to_float(&s, &mut f);
    int_to_float(&i, &mut f);
}

/// The PCM helpers panic on a length mismatch (as `copy_from_slice`), either way round.
#[test]
#[should_panic(expected = "input length (3) does not match output length (2)")]
fn short_to_float_length_mismatch() {
    short_to_float(&[0; 3], &mut [0.0; 2]);
}

#[test]
#[should_panic(expected = "input length (2) does not match output length (3)")]
fn float_to_short_length_mismatch() {
    float_to_short(&[0.0; 2], &mut [0; 3]);
}

#[test]
#[should_panic(expected = "input length (0) does not match output length (1)")]
fn int_to_float_length_mismatch() {
    int_to_float(&[], &mut [0.0; 1]);
}

#[test]
#[should_panic(expected = "input length (1) does not match output length (0)")]
fn float_to_int_length_mismatch() {
    float_to_int(&[0.0], &mut []);
}

/// Finite input within ±1 gives finite output on every converter, ratio and layout.
#[test]
fn finite_in_finite_out() {
    for conv in converters() {
        for ch in [1usize, 2, 4, 5] {
            for q in [1.0 / 256.0, 0.5, 1.0, 1.7, 256.0] {
                let x = signal(500 * ch, 1.0, -1.0);
                let mut out = vec![0f32; 4096 * ch];
                let p = convert_into(&x, &mut out, q, conv, ch).unwrap();
                let y = &out[..p.output_frames_gen * ch];
                assert!(y.iter().all(|v| v.is_finite()), "{conv:?} {ch} {q}");
            }
        }
    }
}

#[test]
fn errors_display() {
    let msgs = [
        (
            Error::BadSrcRatio,
            6,
            "SRC ratio outside [1/256, 256] range.",
        ),
        (
            Error::ConverterNotCompiled(ConverterType::SincMediumQuality),
            10,
            "Medium Sinc Interpolator not compiled in: feature `sinc-medium` is off.",
        ),
        (Error::UnknownConverter(7), 10, "Bad converter number 7."),
        (
            Error::BadChannelCount {
                channels: 0,
                max: 128,
            },
            11,
            "Channel count must be >= 1.",
        ),
        (
            Error::BadChannelCount {
                channels: 129,
                max: 128,
            },
            11,
            "Channel count 129 above this converter's maximum, 128.",
        ),
        (
            Error::SincPrepareDataBadLen,
            21,
            "Internal error : Bad length in prepare_data ().",
        ),
        (
            Error::BadInternalState,
            22,
            "Error : Someone is trampling on my internal state.",
        ),
    ];
    for (e, code, msg) in msgs {
        assert_eq!((e.code(), e.to_string()), (Some(code), msg.to_string()));
    }
    // the port's own: no C number
    for (e, msg) in [
        (
            Error::PartialFrame {
                samples: 5,
                channels: 2,
            },
            "Input of 5 samples is not a whole number of 2-channel frames.",
        ),
        (
            Error::Ended,
            "Input after the end of the stream: reset first.",
        ),
    ] {
        assert_eq!((e.code(), e.to_string()), (None, msg.to_string()));
    }
}

/// `Debug` shows the settings, never the buffers (best sinc's at 128 channels: 56 MB).
#[test]
fn debug_is_short() {
    let rs = Resampler::new(ConverterType::Linear, 3).unwrap();
    assert_eq!(
        format!("{rs:?}"),
        "Resampler { converter: Linear, channels: 3, .. }"
    );
    let cb =
        CallbackResampler::new(|_: &mut Vec<f32>| {}, ConverterType::ZeroOrderHold, 5).unwrap();
    assert_eq!(
        format!("{cb:?}"),
        "CallbackResampler { converter: ZeroOrderHold, channels: 5, .. }"
    );
    for conv in converters() {
        let r = Resampler::new(conv, 128).unwrap();
        assert!(format!("{r:?}").len() < 80, "{r:?}");
        let c = CallbackResampler::new(|_: &mut Vec<f32>| {}, conv, 128).unwrap();
        assert!(format!("{c:?}").len() < 80, "{c:?}");
    }
}

/// Input not a whole number of frames is refused everywhere, the converter unchanged.
#[test]
fn partial_frames_are_refused() {
    let x = signal(3 * 400, 0.5, 0.0);
    for conv in converters() {
        let e = Error::PartialFrame {
            samples: 3 * 400 - 1,
            channels: 3,
        };
        let (mut a, mut b) = (
            Resampler::new(conv, 3).unwrap(),
            Resampler::new(conv, 3).unwrap(),
        );
        let (mut oa, mut ob) = (vec![0f32; 3 * 900], vec![0f32; 3 * 900]);
        assert_eq!(a.process(&x[..x.len() - 1], &mut oa, 1.5, false), Err(e));
        // the output's remainder (here 2 samples) is left as it is
        let pa = a.process(&x, &mut oa[..3 * 800 + 2], 1.5, true).unwrap();
        let pb = b.process(&x, &mut ob[..3 * 800 + 2], 1.5, true).unwrap();
        assert_eq!((pa, &oa), (pb, &ob), "{conv:?}");
        assert_eq!(convert_into(&x[1..], &mut oa, 1.5, conv, 3), Err(e));
        assert_eq!(convert(&x[1..], 44100, 48000, conv, 3), Err(e));
        let mut cb =
            CallbackResampler::new(|v: &mut Vec<f32>| v.extend([0.5; 7]), conv, 3).unwrap();
        let want = Err(Error::PartialFrame {
            samples: 7,
            channels: 3,
        });
        assert_eq!(cb.read(&mut oa, 1.0), want, "{conv:?}");
    }
}

/// Once a call with `end_of_input` used all its input, more input is `Ended` until a reset
/// (every converter); empty calls flush on, and an end call that left input over is no end.
#[test]
fn input_after_the_end_is_ended() {
    let x = signal(2 * 1000, 0.5, 0.0);
    for conv in converters() {
        let mut r = Resampler::new(conv, 2).unwrap();
        let mut out = vec![0f32; 2 * 2000];
        // no output room: the input is not used, so not the end yet
        let p = r.process(&x, &mut [], 1.0, true).unwrap();
        assert_eq!(p.input_frames_used, 0, "{conv:?}");
        let p = r.process(&x, &mut out, 1.0, true).unwrap();
        assert_eq!(2 * p.input_frames_used, x.len(), "{conv:?}");
        for _ in 0..3 {
            assert_eq!(
                r.process(&x, &mut out, 1.0, true),
                Err(Error::Ended),
                "{conv:?}"
            );
            assert_eq!(
                r.process(&x, &mut out, 1.0, false),
                Err(Error::Ended),
                "{conv:?}"
            );
            assert!(r.process(&[], &mut out, 1.0, true).is_ok(), "{conv:?}");
        }
        let mut c = r.clone();
        assert_eq!(
            c.process(&x, &mut out, 1.0, true),
            Err(Error::Ended),
            "{conv:?}"
        );
        r.reset();
        assert!(r.process(&x, &mut out, 1.0, false).is_ok(), "{conv:?}");
        // the callback API: an empty fill ends it, data after it is Ended until a reset
        let mut k = 0;
        let fill = move |v: &mut Vec<f32>| {
            k += 1;
            if k % 3 != 0 {
                v.extend([0.25; 2 * 300]);
            }
        };
        let mut cb = CallbackResampler::new(fill, conv, 2).unwrap();
        let mut seen = false;
        for _ in 0..20 {
            match cb.read(&mut out, 1.0) {
                Ok(_) => {}
                Err(e) => {
                    assert_eq!(e, Error::Ended, "{conv:?}");
                    seen = true;
                    break;
                }
            }
        }
        assert!(seen, "{conv:?}");
        cb.reset();
        // a read that meets data after the end returns the frames it wrote (a sinc's tail),
        // the next one the error
        let mut k = 0;
        let fill = move |v: &mut Vec<f32>| {
            k += 1;
            if k != 2 {
                v.extend([0.5; 100]);
            }
        };
        let mut once = CallbackResampler::new(fill, conv, 1).unwrap();
        assert!(once.read(&mut out, 1.0).unwrap() >= 99, "{conv:?}");
        assert_eq!(once.read(&mut out, 1.0), Err(Error::Ended), "{conv:?}");
        assert!(cb.read(&mut out[..20], 1.0).is_ok(), "{conv:?}");
    }
}

/// `convert` gives what a `process` loop gives, within `output_frames_max`; every converter's
/// whole stream stays within that bound (lengths 0…, ratios across the range).
#[test]
fn convert_and_output_frames_max() {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for conv in converters() {
        for ch in [1usize, 2, 3] {
            for t in 0..24u64 {
                let n = if t < 8 {
                    t as usize
                } else {
                    (rnd() % 2000) as usize
                };
                let (from, to) = match t % 4 {
                    0 => (44100, 48000),
                    1 => (256 * 1000, 1000 + (rnd() % 100) as u32),
                    2 => (1000, 255_000 + (rnd() % 1000) as u32),
                    _ => (1 + (rnd() % 96000) as u32, 1 + (rnd() % 96000) as u32),
                };
                let q = f64::from(to) / f64::from(from);
                // upsampling far: a short input (packagers' unoptimised `cargo test`)
                let n = if q > 4.0 { n % 40 } else { n };
                if !sample_rate::is_valid_ratio(q) {
                    assert_eq!(convert(&[], from, to, conv, ch), Err(Error::BadSrcRatio));
                    continue;
                }
                let x = signal(n * ch, 0.5, 0.0);
                let y = convert(&x, from, to, conv, ch).unwrap();
                assert!(
                    y.len() / ch <= output_frames_max(n, q),
                    "{conv:?} {ch} {n} {q}"
                );
                // the same stream through process, output in 7-frame calls
                let mut r = Resampler::new(conv, ch).unwrap();
                let (mut z, mut out, mut at) = (Vec::new(), vec![0f32; 7 * ch], 0);
                loop {
                    let p = r.process(&x[at..], &mut out, q, true).unwrap();
                    at += p.input_frames_used * ch;
                    z.extend_from_slice(&out[..p.output_frames_gen * ch]);
                    if p.output_frames_gen == 0 && at == x.len() {
                        break;
                    }
                }
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&y), bits(&z), "{conv:?} {ch} {n} {q}");
            }
        }
    }
    for (from, to) in [(0, 48000), (48000, 0), (0, 0), (1, 257), (257, 1)] {
        assert_eq!(
            convert(&[0.0; 8], from, to, ConverterType::Linear, 2),
            Err(Error::BadSrcRatio)
        );
    }
    assert_eq!(output_frames_max(0, 2.0), 2);
    assert_eq!(output_frames_max(1000, 2.0), 2002);
    // a convert of two process calls (the first stops one input frame short): the second
    // resumes at the right input and output offsets, and the loop runs on to the flush
    let x = signal(40 * 3, 0.5, 0.0);
    let q = 2047.0 / 8.0;
    let mut r = Resampler::new(ConverterType::Linear, 3).unwrap();
    let mut z = vec![0f32; output_frames_max(40, q) * 3];
    let a = r.process(&x, &mut z, q, true).unwrap();
    assert_eq!((a.input_frames_used, a.output_frames_gen), (39, 10235));
    let b = r
        .process(&x[39 * 3..], &mut z[10235 * 3..], q, true)
        .unwrap();
    assert_eq!((b.input_frames_used, b.output_frames_gen), (1, 1));
    z.truncate(10236 * 3);
    let y = convert(&x, 8, 2047, ConverterType::Linear, 3).unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&y), bits(&z));
    // a convert whose first call makes no output (sinc fastest at 1/256 fills its filter
    // first: 4929 frames used, none made): the loop goes on to the end of the input
    if Resampler::new(ConverterType::SincFastest, 2).is_ok() {
        let x = signal(5000 * 2, 0.5, 0.0);
        let y = convert(&x, 256, 1, ConverterType::SincFastest, 2).unwrap();
        assert_eq!(y.len(), 20 * 2);
    }
}

/// `convert` loses no frames below a ratio of 1/192, where one `process` call with the end of the
/// input set does ([`Resampler::process`]): the stream fed in 64-frame calls, bit for bit.
#[test]
fn convert_gives_the_whole_signal_at_low_ratios() {
    for conv in converters() {
        for (ch, den, n) in [
            (1usize, 256u32, 48_000usize),
            (1, 256, 51_200),
            (2, 256, 47_003),
            (3, 255, 40_000),
            (1, 230, 48_000),
            (2, 192, 30_000),
        ] {
            let ctx = format!("{conv:?} {ch} ch 1/{den}, {n} frames");
            let q = 1.0 / f64::from(den);
            let x = signal(n * ch, 0.5, 0.0);
            let y = convert(&x, den, 1, conv, ch).unwrap();
            let mut r = Resampler::new(conv, ch).unwrap();
            let (mut z, mut out, mut at) = (Vec::new(), vec![0f32; 64 * ch], 0);
            loop {
                let end = x.len().min(at + 64 * ch);
                let p = r.process(&x[at..end], &mut out, q, end == x.len());
                let p = p.unwrap();
                at += p.input_frames_used * ch;
                z.extend_from_slice(&out[..p.output_frames_gen * ch]);
                if p.output_frames_gen == 0 && at == x.len() {
                    break;
                }
            }
            assert!(z.len() / ch >= n / den as usize, "{ctx}");
            assert_eq!(y.len(), z.len(), "{ctx}");
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&y), bits(&z), "{ctx}");
        }
    }
}

/// `ConverterType`'s conversions, the ratio getters, the callback accessors.
#[test]
fn accessors() {
    for conv in ConverterType::ALL {
        assert_eq!(conv.to_string(), conv.name());
        assert_eq!(ConverterType::try_from(conv.index()), Ok(conv));
        assert_eq!(i32::from(conv), conv.index());
    }
    for i in [-1, 5, i32::MAX] {
        assert_eq!(ConverterType::try_from(i), Err(Error::UnknownConverter(i)));
    }
    for conv in converters() {
        for ch in [1, 2, 7] {
            let rs = Resampler::new(conv, ch).unwrap();
            assert_eq!((rs.channels(), rs.converter()), (ch, conv));
            let cb = CallbackResampler::new(|_: &mut Vec<f32>| {}, conv, ch).unwrap();
            assert_eq!((cb.channels(), cb.converter()), (ch, conv));
        }
        let mut r = Resampler::new(conv, 1).unwrap();
        assert_eq!(r.ratio(), None);
        let _ = r.process(&[0.5; 100], &mut [0.0; 400], 3.0, false).unwrap();
        assert_eq!(r.ratio(), Some(3.0)); // a first call: no ramp
        r.set_ratio(2.0).unwrap();
        assert_eq!(r.ratio(), Some(2.0));
        r.reset();
        assert_eq!(r.ratio(), None);
        let mut cb =
            CallbackResampler::new(|v: &mut Vec<f32>| v.extend([0.5; 64]), conv, 1).unwrap();
        assert_eq!(cb.ratio(), None);
        let _ = cb.read(&mut [0.0; 10], 0.5).unwrap();
        assert_eq!(cb.ratio(), Some(0.5));
        let _: &dyn FnMut(&mut Vec<f32>) = cb.callback();
        let mut f = cb.into_callback();
        let mut v = Vec::new();
        f(&mut v);
        assert_eq!(v.len(), 64);
    }
}

/// The callback API ends its stream on an empty fill, and its length can then differ by a frame
/// from a one-call conversion's (as the C's `src_callback_read`, which `vs_c` checks read by
/// read): ZOH one frame shorter at 0.9, linear one longer at 1.5.
#[test]
fn callback_stream_length() {
    let x = signal(100, 0.5, 0.0);
    for (conv, q, one_call, callback) in [
        (ConverterType::ZeroOrderHold, 0.9, 91, 90),
        (ConverterType::Linear, 1.5, 150, 151),
        (ConverterType::ZeroOrderHold, 1.5, 151, 151),
    ] {
        let mut out = vec![0f32; output_frames_max(100, q)];
        let p = convert_into(&x, &mut out, q, conv, 1).unwrap();
        let mut fill = Some(x.clone());
        let mut r = CallbackResampler::new(
            move |v: &mut Vec<f32>| v.extend(fill.take().into_iter().flatten()),
            conv,
            1,
        )
        .unwrap();
        let mut n = 0;
        loop {
            let g = r.read(&mut [0f32; 7], q).unwrap();
            if g == 0 {
                break;
            }
            n += g;
        }
        assert_eq!(
            (p.output_frames_gen, n),
            (one_call, callback),
            "{conv:?} {q}"
        );
    }
}

type Fills = std::rc::Rc<std::cell::RefCell<std::collections::VecDeque<Vec<f32>>>>;

/// A callback that hands out `q`'s fills in turn, then empty fills (the end).
fn feeder(q: &Fills) -> impl FnMut(&mut Vec<f32>) + use<> {
    let q = q.clone();
    move |v: &mut Vec<f32>| v.extend(q.borrow_mut().pop_front().unwrap_or_default())
}

/// Reads of 128 stereo frames at ratio 1 until the end: each result and every sample.
fn drain<F: FnMut(&mut Vec<f32>)>(
    cb: &mut CallbackResampler<F>,
) -> (Vec<Result<usize, Error>>, Vec<f32>) {
    let (mut res, mut all) = (Vec::new(), Vec::new());
    let mut out = [0f32; 2 * 128];
    for _ in 0..100 {
        let r = cb.read(&mut out, 1.0);
        res.push(r);
        match r {
            Ok(0) => break,
            Ok(n) => all.extend_from_slice(&out[..2 * n]),
            Err(_) => {}
        }
    }
    (res, all)
}

/// `y` through `process` in calls of 250 frames in, 128 out, at ratio 1, then flushed.
fn drain_process(r: &mut Resampler, y: &[f32]) -> Vec<f32> {
    let (mut all, mut at) = (Vec::new(), 0);
    let mut out = [0f32; 2 * 128];
    for _ in 0..1000 {
        let end = (at + 2 * 250).min(y.len());
        let p = r
            .process(&y[at..end], &mut out, 1.0, end == y.len())
            .unwrap();
        at += 2 * p.input_frames_used;
        all.extend_from_slice(&out[..2 * p.output_frames_gen]);
        if at == y.len() && p.output_frames_gen == 0 {
            break;
        }
    }
    all
}

/// A reset converter is a new one: stream X left in each state a reset must clear (stopped
/// with input saved, ended, a fill's error pending; at another ratio), reset, then stream Y
/// gives what a new converter gives on Y, results and samples. Each field `reset` clears,
/// dropped by hand, fails it (cargo-mutants makes no field-drop mutants) but two no read
/// observes: `saved_at` (read only with `saved_frames` > 0) and `c.error` (the C's field, for
/// `vs_c`'s state comparison).
#[test]
fn reset_equals_fresh() {
    let x = signal(2 * 600, 0.7, -0.9);
    let y = signal(2 * 900, 0.5, 0.9);
    let y_fills = || -> Vec<Vec<f32>> { y.chunks(2 * 250).map(<[f32]>::to_vec).collect() };
    for conv in converters() {
        let q = Fills::default();
        q.borrow_mut().extend(y_fills());
        let fresh = drain(&mut CallbackResampler::new(feeder(&q), conv, 2).unwrap());
        // X: read once and stop (input saved); read to the end; a fill's error pending
        let xs: [(&str, Vec<Vec<f32>>, usize); 3] = [
            ("saved", vec![x.clone()], 64),
            ("ended", vec![x.clone()], 2000),
            ("pending", vec![x[..2 * 300].to_vec(), vec![0.5; 3]], 2000),
        ];
        for (name, fills, frames) in xs {
            let q = Fills::default();
            let mut cb = CallbackResampler::new(feeder(&q), conv, 2).unwrap();
            q.borrow_mut().extend(fills);
            let mut out = vec![0f32; 2 * frames];
            let reads = if name == "ended" { 100 } else { 1 };
            for _ in 0..reads {
                if cb.read(&mut out, 0.7) == Ok(0) {
                    break;
                }
            }
            cb.reset();
            q.borrow_mut().clear();
            q.borrow_mut().extend(y_fills());
            assert!(drain(&mut cb) == fresh, "{conv:?} callback, X {name}");
        }
        let fresh = drain_process(&mut Resampler::new(conv, 2).unwrap(), &y);
        for end in [false, true] {
            let mut r = Resampler::new(conv, 2).unwrap();
            let mut out = vec![0f32; 2 * 2000];
            assert!(r.process(&x, &mut out, 0.7, end).is_ok());
            r.reset();
            assert!(
                drain_process(&mut r, &y) == fresh,
                "{conv:?} process, X end {end}"
            );
        }
    }
}

/// A callback that panics mid-read leaves nothing pending: later reads work (they used to
/// index the emptied buffer at the stale offset, on linear and ZOH). Each fill covers the
/// first read with every converter's filter reach, so only the guarded read panics.
#[test]
fn callback_panic_leaves_it_usable() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    for conv in ConverterType::ALL {
        let mut k = 0;
        let cb = move |v: &mut Vec<f32>| {
            k += 1;
            assert!(k != 2, "callback panic");
            v.extend((0..20_000).map(|i| (i as f32 * 0.1).sin()));
        };
        let Ok(mut rs) = CallbackResampler::new(cb, conv, 1) else {
            continue; // a sinc converter compiled out
        };
        let mut out = vec![0f32; 15_000];
        assert_eq!(rs.read(&mut out[..50], 0.5), Ok(50), "{conv:?}");
        let r = catch_unwind(AssertUnwindSafe(|| rs.read(&mut out, 0.5)));
        assert!(r.is_err(), "{conv:?}");
        for _ in 0..3 {
            assert!(rs.read(&mut out, 0.5).is_ok(), "{conv:?}");
        }
    }
}

/// A sinc converter whose feature is off is refused, as the C built without it.
#[test]
fn features_select_the_converters() {
    let on = [
        cfg!(feature = "sinc-best"),
        cfg!(feature = "sinc-medium"),
        cfg!(feature = "sinc-fastest"),
        true,
        true,
    ];
    for (conv, on) in ConverterType::ALL.into_iter().zip(on) {
        let r = Resampler::new(conv, 1).map(|_| ());
        assert_eq!(
            r,
            if on {
                Ok(())
            } else {
                Err(Error::ConverterNotCompiled(conv))
            },
            "{conv:?}"
        );
    }
}

/// The public types move and share across threads and need no pinning: losing an auto trait
/// (a `Rc` or raw pointer inside) would break users, so it fails here first.
#[test]
fn public_types_are_send_sync_unpin() {
    fn ok<T: Send + Sync + Unpin>() {}
    ok::<sample_rate::Resampler>();
    ok::<sample_rate::CallbackResampler<fn(&mut Vec<f32>)>>();
    ok::<(
        sample_rate::Error,
        sample_rate::ConverterType,
        sample_rate::Processed,
    )>();
}
