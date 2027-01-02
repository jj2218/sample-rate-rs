//! Audio sample rate conversion (resampling) in pure Rust, no C or CMake: a port of libsamplerate
//! (Secret Rabbit Code), bit-exact with the C; sinc, linear and zero-order-hold converters.
//!
//! Ported from libsamplerate 0.2.2 (BSD-2, see NOTICE), its output bit for bit the C's (built
//! without `-ffast-math` and without floating-point contraction, the operation order its source
//! states): its five converters (three band-limited sinc filters, zero-order hold, linear), any
//! channel count, ratios from 1/256 to 256, changed smoothly between calls (varispeed).
//!
//! ```
//! use sample_rate::{ConverterType, Resampler};
//!
//! // One second of a 440 Hz stereo tone at 44.1 kHz, to 48 kHz.
//! let input: Vec<f32> = (0..44100 * 2).map(|i| ((i / 2) as f32 * 0.0627).sin() * 0.5).collect();
//! let mut output = vec![0.0; 48000 * 2 + 1024];
//! # if !cfg!(feature = "sinc-medium") { return Ok(()); } // the converter compiled out
//! let mut src = Resampler::new(ConverterType::SincMediumQuality, 2)?;
//! let done = src.process(&input, &mut output, 48000.0 / 44100.0, true)?;
//! assert_eq!(done.input_frames_used, 44100);
//! assert!(done.output_frames_gen.abs_diff(48000) <= 1); // one call: 48001
//! # Ok::<(), sample_rate::Error>(())
//! ```
//!
//! [`convert`] converts a whole signal in one call; [`Resampler`] is libsamplerate's full API
//! (`src_process`), [`convert_into`] its one-call `src_simple`, [`CallbackResampler`] its callback
//! API (`src_callback_read`); [`short_to_float`], [`float_to_short`], [`int_to_float`] and
//! [`float_to_int`] convert to and from 16- and 32-bit PCM as the C's do; [`is_valid_ratio`]
//! checks a ratio.
//!
//! **Delay and length:** the sinc converters' output is aligned with the input; linear and
//! zero-order hold lag one input frame. A whole signal gives its length times the ratio, a frame
//! more or less (see [`convert`]). Equal rates still filter: skip the conversion.
//!
//! Where the API differs from the C's: input is whole frames ([`Error::PartialFrame`]); input
//! after the end of a stream is an error ([`Error::Ended`]) until a reset; errors carry their
//! detail; NaN ratios are refused.
//!
//! `no_std` (with `alloc`) without the default feature `std`, the output the same. `std` adds the
//! sinc converters' polyphase tables (see [`Resampler::new`]), which speed up ratios of 1 and more.

#![cfg_attr(not(test), no_std)]

extern crate alloc;
#[cfg(any(feature = "std", fuzzing))]
extern crate std;

// x87 floats (32-bit x86 without SSE2) round every operation to 80 bits first: the output is
// then not libsamplerate's.
#[cfg(all(target_arch = "x86", not(target_feature = "sse2")))]
compile_error!(
    "sample-rate needs IEEE single/double float arithmetic: on 32-bit x86 enable SSE2 \
     (e.g. target i686, or -C target-feature=+sse2); x87 floats change the output"
);

#[cfg(feature = "sinc-fastest")]
mod fastest_coeffs;
#[cfg(feature = "sinc-best")]
mod high_qual_coeffs;
mod interp;
#[cfg(feature = "sinc-medium")]
mod mid_qual_coeffs;
mod simd;
mod sinc;
// The C oracle is a dev-only path crate, absent from the published `.crate`: `cfg(oracle)`, set
// by scripts/test.sh, keeps `cargo test` from the `.crate` compiling (scripts/package-test.sh).
#[cfg(all(test, oracle))]
#[allow(unsafe_code)]
mod vs_c;

#[cfg(all(doctest, feature = "sinc-medium"))] // its example's converter
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

use alloc::{boxed::Box, vec, vec::Vec};
use core::fmt;

/// The special cases the tests (and the fuzz targets: cargo-fuzz sets `cfg(fuzzing)`) count
/// reaching (`hit`), so a test can assert its inputs reach each one.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Hit {
    /// interp: the previous frame from `last_value` (linear, one input frame: the C reads before
    /// its input).
    InterpLastValue,
    /// interp: the input index past the input.
    InterpPastInput,
    /// interp: a ratio ramp.
    InterpRamp,
    /// interp: no input.
    InterpNoInput,
    /// sinc `prepare_data`: the initial fill.
    SincInitial,
    /// sinc `prepare_data`: append.
    SincAppend,
    /// sinc `prepare_data`: move back.
    SincMove,
    /// sinc `prepare_data`: end of input.
    SincEnd,
    /// sinc `prepare_data`: end of input moved down.
    SincEndMove,
    /// sinc `prepare_data`: end padding clipped.
    SincEndClipped,
    /// sinc: the termination test.
    SincTerminate,
    /// sinc: the filter's left half clipped at the buffer start.
    SincUnderflow,
    /// sinc: a ratio ramp.
    SincRamp,
    /// sinc: too little input to go on.
    SincStarved,
    /// sinc: an end move's history started before the buffer (B1: zero-filled here, where the
    /// C reads before its heap buffer).
    SincBeforeBuffer,
    /// [`CallbackResampler::read`] met a fill it can't use after writing frames (the error
    /// waits for the next read).
    ReadPending,
    /// simd: the AVX2 kernel did blocks (the dispatch picked it).
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_feature = "sse2", not(portable))),
        allow(dead_code)
    )]
    Avx2Blocks,
    /// simd: the polyphase kernel did blocks.
    PolyBlocks,
    /// simd: the 4/6-channel lanes did blocks (either kernel).
    #[cfg_attr(
        not(all(target_arch = "x86_64", target_feature = "sse2", not(portable))),
        allow(dead_code)
    )]
    LanesBlocks,
    /// Not a case: the number of them (new cases go above).
    #[cfg(any(test, fuzzing))]
    Count,
}

impl Hit {
    /// The number of special cases.
    #[cfg(any(test, fuzzing))]
    const COUNT: usize = Hit::Count as usize;
}

#[cfg(any(test, fuzzing))]
std::thread_local! {
    /// How often each [`Hit`] was reached. Per thread: tests running in parallel don't count
    /// for each other.
    pub(crate) static HITS: [std::cell::Cell<usize>; Hit::COUNT] = Default::default();
}

/// Counts special case `_h` in tests (see `HITS`).
#[inline]
fn hit(_h: Hit) {
    #[cfg(any(test, fuzzing))]
    HITS.with(|h| h[_h as usize].set(h[_h as usize].get() + 1));
}

/// Fuzz builds only (`cfg(fuzzing)`): how often `Hit::SincBeforeBuffer` was reached, so the
/// differential fuzz target skips the C there.
#[cfg(fuzzing)]
#[doc(hidden)]
pub fn fuzz_before_buffer() -> usize {
    HITS.with(|h| h[Hit::SincBeforeBuffer as usize].get())
}

/// `SRC_MAX_RATIO`.
const SRC_MAX_RATIO: f64 = 256.0;

/// A converter (`SRC_SINC_BEST_QUALITY` … `SRC_LINEAR`, in the C's order).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConverterType {
    /// Band-limited sinc interpolation, best quality, 144 dB SNR, 96 % bandwidth.
    SincBestQuality,
    /// Band-limited sinc interpolation, medium quality, 121 dB SNR, 90 % bandwidth.
    SincMediumQuality,
    /// Band-limited sinc interpolation, fastest, 97 dB SNR, 80 % bandwidth.
    SincFastest,
    /// Zero-order hold interpolator, very fast, poor quality.
    ZeroOrderHold,
    /// Linear interpolator, very fast, poor quality.
    Linear,
}

impl ConverterType {
    /// Every converter, in the C's numbering (`SRC_SINC_BEST_QUALITY` = 0 … `SRC_LINEAR` = 4).
    pub const ALL: [Self; 5] = [
        Self::SincBestQuality,
        Self::SincMediumQuality,
        Self::SincFastest,
        Self::ZeroOrderHold,
        Self::Linear,
    ];

    /// The converter numbered `i` by the C, if any.
    #[must_use]
    pub fn from_index(i: i32) -> Option<Self> {
        usize::try_from(i)
            .ok()
            .and_then(|i| Self::ALL.get(i).copied())
    }

    /// The C's number for this converter.
    #[must_use]
    pub fn index(self) -> i32 {
        self as i32
    }

    /// The C's name (`src_get_name`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::SincBestQuality => "Best Sinc Interpolator",
            Self::SincMediumQuality => "Medium Sinc Interpolator",
            Self::SincFastest => "Fastest Sinc Interpolator",
            Self::ZeroOrderHold => "ZOH Interpolator",
            Self::Linear => "Linear Interpolator",
        }
    }

    /// The C's description (`src_get_description`).
    #[must_use]
    pub fn description(self) -> &'static str {
        match self {
            Self::SincBestQuality => {
                "Band limited sinc interpolation, best quality, 144dB SNR, 96% BW."
            }
            Self::SincMediumQuality => {
                "Band limited sinc interpolation, medium quality, 121dB SNR, 90% BW."
            }
            Self::SincFastest => "Band limited sinc interpolation, fastest, 97dB SNR, 80% BW.",
            Self::ZeroOrderHold => "Zero order hold interpolator, very fast, poor quality.",
            Self::Linear => "Linear interpolator, very fast, poor quality.",
        }
    }

    /// The cargo feature that compiles this converter in (`None`: always compiled).
    fn feature(self) -> Option<&'static str> {
        match self {
            Self::SincBestQuality => Some("sinc-best"),
            Self::SincMediumQuality => Some("sinc-medium"),
            Self::SincFastest => Some("sinc-fastest"),
            Self::ZeroOrderHold | Self::Linear => None,
        }
    }

    /// The most channels this converter takes (the C's sinc `MAX_CHANNELS`, 128).
    fn max_channels(self) -> usize {
        match self {
            Self::ZeroOrderHold | Self::Linear => i32::MAX as usize,
            _ => sinc::MAX_CHANNELS as usize,
        }
    }
}

/// The C's name ([`ConverterType::name`]).
impl fmt::Display for ConverterType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The converter the C numbers so ([`ConverterType::from_index`]).
impl TryFrom<i32> for ConverterType {
    type Error = Error;

    fn try_from(i: i32) -> Result<Self, Error> {
        Self::from_index(i).ok_or(Error::UnknownConverter(i))
    }
}

/// The C's number ([`ConverterType::index`]).
impl From<ConverterType> for i32 {
    fn from(c: ConverterType) -> Self {
        c.index()
    }
}

/// An error: the C's (`SRC_ERR_*`, [`Error::code`] its number) with its detail, and the port's
/// own two ([`Error::PartialFrame`], [`Error::Ended`]: the C has no check there). The C's other
/// errors (null pointers, overlapping buffers, the wrong mode) cannot happen through this API.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// The ratio is outside [1/256, 256] or NaN (`SRC_ERR_BAD_SRC_RATIO`).
    BadSrcRatio,
    /// The converter is not compiled in: its `sinc-*` feature is off (`SRC_ERR_BAD_CONVERTER`).
    ConverterNotCompiled(ConverterType),
    /// No converter has this number ([`ConverterType::try_from`]; `SRC_ERR_BAD_CONVERTER`).
    UnknownConverter(i32),
    /// The channel count is 0 or above the converter's `max`: 128 for a sinc converter,
    /// `i32::MAX` else (`SRC_ERR_BAD_CHANNEL_COUNT`).
    BadChannelCount {
        /// The count asked for.
        channels: usize,
        /// The converter's maximum.
        max: usize,
    },
    /// The input (`samples` long, or the callback's fill) is not a whole number of
    /// `channels`-sample frames. The C ignores the remainder.
    PartialFrame {
        /// The input's length, in samples.
        samples: usize,
        /// The channel count.
        channels: usize,
    },
    /// Input after the end of the stream: after a call with `end_of_input` that consumed all
    /// its input, or after the callback's empty fill. [`Resampler::reset`] (or the callback
    /// API's) starts a new stream. The C takes the input on linear and ZOH, and ignores it on a
    /// sinc converter (whose callback read then never returns).
    Ended,
    /// `SRC_ERR_SINC_PREPARE_DATA_BAD_LEN`: the C's buffer consistency check, unreachable here.
    SincPrepareDataBadLen,
    /// `SRC_ERR_BAD_INTERNAL_STATE`: the C's state check, unreachable here.
    BadInternalState,
}

// `SRC_ERR_*` numbers.
const SRC_ERR_BAD_SRC_RATIO: i32 = 6;
const SRC_ERR_BAD_CONVERTER: i32 = 10;
const SRC_ERR_BAD_CHANNEL_COUNT: i32 = 11;
const SRC_ERR_SINC_PREPARE_DATA_BAD_LEN: i32 = 21;
const SRC_ERR_BAD_INTERNAL_STATE: i32 = 22;

impl Error {
    /// The C's error number (`SRC_ERR_*`); `None` for the port's own errors
    /// ([`Error::PartialFrame`], [`Error::Ended`]).
    #[must_use]
    pub fn code(self) -> Option<i32> {
        match self {
            Self::BadSrcRatio => Some(SRC_ERR_BAD_SRC_RATIO),
            Self::ConverterNotCompiled(_) | Self::UnknownConverter(_) => {
                Some(SRC_ERR_BAD_CONVERTER)
            }
            Self::BadChannelCount { .. } => Some(SRC_ERR_BAD_CHANNEL_COUNT),
            Self::SincPrepareDataBadLen => Some(SRC_ERR_SINC_PREPARE_DATA_BAD_LEN),
            Self::BadInternalState => Some(SRC_ERR_BAD_INTERNAL_STATE),
            Self::PartialFrame { .. } | Self::Ended => None,
        }
    }
}

/// The C's `src_strerror` text where it says all; else the detail.
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::BadSrcRatio => f.write_str("SRC ratio outside [1/256, 256] range."),
            Self::ConverterNotCompiled(c) => match c.feature() {
                Some(feat) => write!(f, "{c} not compiled in: feature `{feat}` is off."),
                None => write!(f, "{c} not compiled in."), // unreachable: always compiled
            },
            Self::UnknownConverter(i) => write!(f, "Bad converter number {i}."),
            Self::BadChannelCount { channels: 0, .. } => f.write_str("Channel count must be >= 1."),
            Self::BadChannelCount { channels, max } => {
                write!(
                    f,
                    "Channel count {channels} above this converter's maximum, {max}."
                )
            }
            Self::PartialFrame { samples, channels } => write!(
                f,
                "Input of {samples} samples is not a whole number of {channels}-channel frames."
            ),
            Self::Ended => f.write_str("Input after the end of the stream: reset first."),
            Self::SincPrepareDataBadLen => {
                f.write_str("Internal error : Bad length in prepare_data ().")
            }
            Self::BadInternalState => {
                f.write_str("Error : Someone is trampling on my internal state.")
            }
        }
    }
}

impl core::error::Error for Error {}

/// What one call consumed and produced, in frames (one sample per channel).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
#[must_use]
pub struct Processed {
    /// Input frames consumed (`input_frames_used`).
    pub input_frames_used: usize,
    /// Output frames written to the start of the output (`output_frames_gen`).
    pub output_frames_gen: usize,
}

/// Whether `ratio` (output rate / input rate) is one the converters take: 1/256 to 256
/// (`src_is_valid_ratio`; the C also accepts NaN, which this port refuses).
#[must_use]
pub fn is_valid_ratio(ratio: f64) -> bool {
    !is_bad_src_ratio(ratio)
}

/// `is_bad_src_ratio`, NaN refused (the C's comparisons let it through).
fn is_bad_src_ratio(ratio: f64) -> bool {
    !(1.0 / SRC_MAX_RATIO..=SRC_MAX_RATIO).contains(&ratio)
}

/// 2^51: below it the magic-number rounding holds.
const TWO_POW_51: f64 = (1u64 << 51) as f64;

/// C `rint` (the default rounding: ties to even) without libm (`round_ties_even` is a libm call
/// on baseline x86-64): `round_ties_even` where it is one instruction (SSE4.1, aarch64), else
/// adding and subtracting 1.5 * 2^52 below 2^51 (two operations on the converters' serial
/// chain); up to 2^52 |x| + 2^52 rounds itself, the sign restored; beyond, every value is an
/// integer already (NaN passes through). A zero result's sign is not the C's on the magic path
/// (+0 for -0.3): the callers can't tell (`lrint`'s integer, `fmod_one` adds +0).
#[inline]
fn rint(x: f64) -> f64 {
    #[cfg(all(
        feature = "std", // `core` has no `round_ties_even`
        any(target_arch = "aarch64", target_feature = "sse4.1")
    ))]
    {
        x.round_ties_even()
    }
    #[cfg(not(all(
        feature = "std",
        any(target_arch = "aarch64", target_feature = "sse4.1")
    )))]
    {
        const MAGIC: f64 = 1.5 * (1u64 << 52) as f64;
        const TWO_52: f64 = (1u64 << 52) as f64;
        if x.abs() < TWO_POW_51 {
            (x + MAGIC) - MAGIC
        } else if x.abs() < TWO_52 {
            ((x.abs() + TWO_52) - TWO_52).copysign(x)
        } else {
            x
        }
    }
}

/// C `lrint` in the default rounding mode, for the values the converters pass (far from
/// `i64`'s range).
#[inline]
fn lrint(x: f64) -> i64 {
    rint(x) as i64
}

/// The C's position split: `x`'s whole part (`lrint(x - fmod_one(x))`) and its fraction.
#[inline(always)]
fn split_index(x: f64) -> (i64, f64) {
    let rem = fmod_one(x);
    (lrint(x - rem), rem)
}

/// The C's ratio ramp: the ratio after `out_gen` of `out_count` output samples, moving from
/// `last` to `ratio` over the call.
#[inline(always)]
fn ramp(last: f64, ratio: f64, out_gen: i64, out_count: i64) -> f64 {
    last + out_gen as f64 * (ratio - last) / out_count as f64
}

/// `fmod_one`: `x` minus its nearest integer, moved into [0, 1]. On the converters' serial
/// chain (the position per output frame): rounded in f64 (no integer round trip) below 2^51,
/// the sign fixed by a select (the branch is data-dependent).
#[inline]
fn fmod_one(x: f64) -> f64 {
    let r = if x.abs() < TWO_POW_51 {
        // `+ 0.0`: the C's integer round trip makes a -0 rounding +0 (so `fmod_one(-0.0)` is
        // -0); the magic add does too, `round_ties_even` (SSE4.1, aarch64) keeps the sign.
        rint(x) + 0.0
    } else {
        lrint(x) as f64
    };
    let res = x - r;
    let up = res + 1.0;
    if res < 0.0 { up } else { res }
}

/// `SRC_DATA`: the C's pointers as slices; `data_in` holds at least `input_frames` frames,
/// `data_out` at least `output_frames`.
pub(crate) struct Data<'a> {
    pub data_in: &'a [f32],
    pub data_out: &'a mut [f32],
    pub input_frames: i64,
    pub output_frames: i64,
    pub input_frames_used: i64,
    pub output_frames_gen: i64,
    pub end_of_input: bool,
    pub src_ratio: f64,
}

/// `SRC_STATE`'s fields that every converter reads.
#[derive(Clone)]
pub(crate) struct Common {
    pub last_ratio: f64,
    pub last_position: f64,
    pub channels: i32,
    /// The stream has ended (a call with `end_of_input` consumed all its input): more input is
    /// [`Error::Ended`] until a reset. The port's own (no C field).
    pub ended: bool,
}

/// The converter's private data.
#[derive(Clone)]
pub(crate) enum Kind {
    Linear(interp::Interp),
    Zoh(interp::Interp),
    Sinc(Box<sinc::Filter>),
}

/// A converter's state: libsamplerate's full API (`src_new`, `src_process`, `src_reset`,
/// `src_set_ratio`; `clone` is `src_clone`).
#[derive(Clone)]
pub struct Resampler {
    c: Common,
    kind: Kind,
    converter: ConverterType,
}

impl fmt::Debug for Resampler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Resampler")
            .field("converter", &self.converter())
            .field("channels", &self.channels())
            .finish_non_exhaustive()
    }
}

impl Resampler {
    /// A converter for `channels` interleaved channels (`src_new`). Its state grows with the
    /// channel count, as the C's: 4 bytes per channel for linear and ZOH (8 GiB at `i32::MAX`
    /// channels), and a sinc converter's (at most 128 channels) delay line: best 439 KB, medium 140
    /// KB, fastest 59 KB per channel. With `std`, the first sinc converter of each type with 1, 2,
    /// 4, 6 or 8 channels in a process also builds a polyphase copy of its table, shared and kept
    /// for the process (best: ~4 ms and 1.36 MB once; medium, fastest: less), so that
    /// [`process`](Self::process) never allocates.
    ///
    /// # Errors
    ///
    /// As the C, in this order: [`Error::BadChannelCount`] for 0 channels (or more than
    /// `i32::MAX`), [`Error::ConverterNotCompiled`] for a sinc converter whose feature is off,
    /// [`Error::BadChannelCount`] for more than 128 channels on a sinc converter.
    pub fn new(converter: ConverterType, channels: usize) -> Result<Self, Error> {
        let s = Self::without_table(converter, channels)?;
        if let Kind::Sinc(f) = &s.kind
            && simd::layout(s.c.channels) != 0
        {
            sinc::Polyphase::of(f); // here, so that `process` never allocates, as the C's
        }
        Ok(s)
    }

    /// [`new`](Self::new), the polyphase table left to the first call that reads it: for the
    /// one-call conversions, which allocate anyway and may not need it (a ratio below 1).
    fn without_table(converter: ConverterType, channels: usize) -> Result<Self, Error> {
        // The C asserts `channels > 0` (an abort, or with NDEBUG undefined behaviour).
        let ch = match i32::try_from(channels) {
            Ok(c) if c > 0 => c,
            _ => {
                return Err(Error::BadChannelCount {
                    channels,
                    max: converter.max_channels(),
                });
            }
        };
        let kind = match converter {
            ConverterType::Linear => Kind::Linear(interp::Interp::new(ch)),
            ConverterType::ZeroOrderHold => Kind::Zoh(interp::Interp::new(ch)),
            _ => Kind::Sinc(Box::new(sinc::Filter::new(converter, ch)?)),
        };
        let mut s = Self {
            c: Common {
                last_ratio: 0.0,
                last_position: 0.0,
                channels: ch,
                ended: false,
            },
            kind,
            converter,
        };
        s.reset();
        Ok(s)
    }

    /// Converts interleaved `input` into `output` at `ratio` (output rate / input rate;
    /// `src_process`). `input` holds whole frames; `output.len() / channels` output frames are
    /// available (a remainder is left as it is). When the ratio differs from the previous
    /// call's, it moves linearly from that to `ratio` over this call's output (varispeed): over
    /// **all of `output`**, not the frames written. A buffer longer than needed ends the call short
    /// of `ratio`, so pass only what the call can fill, or step with
    /// [`set_ratio`](Self::set_ratio):
    ///
    /// ```
    /// # use sample_rate::{ConverterType, Resampler, output_frames_max};
    /// // Clock drift: a new ratio for each block of 480 stereo frames.
    /// let mut src = Resampler::new(ConverterType::Linear, 2)?;
    /// let (block, mut out) = ([0.0f32; 480 * 2], [0.0f32; 4096]);
    /// for ratio in [1.0, 1.0002, 1.0001] {
    ///     let room = output_frames_max(480, ratio) * 2;
    ///     let done = src.process(&block, &mut out[..room], ratio, false)?;
    ///     let _resampled = &out[..done.output_frames_gen * 2];
    /// }
    /// # Ok::<(), sample_rate::Error>(())
    /// ```
    ///
    /// Keep the input a call did not use (`input_frames_used`) for the next one. A sinc converter
    /// takes in all it has room for, not what the output needs: up to 109,000 frames (best
    /// quality), 35,000 (medium) or 15,000 (fastest). A player that steers its ratio by the length
    /// of its input queue must offer only what the block needs, `output frames / ratio` and one
    /// more, or use [`CallbackResampler`], which asks for input as it needs it.
    ///
    /// With zero-order hold a stream in blocks can end a frame short of [`convert`]'s.
    ///
    /// `end_of_input`: no input follows, so a sinc converter flushes its delay line (linear and
    /// ZOH keep none); call again with the input not yet used, then with empty input until no
    /// output comes. Once a call with `end_of_input` has used all its input the stream has
    /// ended: [`reset`](Self::reset) before the next one.
    ///
    /// Below a ratio of 1/192 a sinc converter, as the C's, can leave out the last output frames
    /// (up to 142 measured, half the filter) when `end_of_input` comes with the last input,
    /// though it reports all input used. Nothing is lost when all input goes in without
    /// `end_of_input` and an empty call with it follows, as [`convert`] does.
    ///
    /// # Errors
    ///
    /// [`Error::BadSrcRatio`] for a ratio outside [1/256, 256] or NaN; [`Error::PartialFrame`]
    /// when `input.len()` is not a multiple of the channel count; [`Error::Ended`] for input
    /// after the end of the stream. A refused call leaves the converter as it was.
    pub fn process(
        &mut self,
        input: &[f32],
        output: &mut [f32],
        ratio: f64,
        end_of_input: bool,
    ) -> Result<Processed, Error> {
        let ch = self.channels();
        if !input.len().is_multiple_of(ch) {
            return Err(Error::PartialFrame {
                samples: input.len(),
                channels: ch,
            });
        }
        if is_bad_src_ratio(ratio) {
            return Err(Error::BadSrcRatio);
        }
        if self.c.ended && !input.is_empty() {
            return Err(Error::Ended);
        }
        // Special case for when last_ratio has not been set.
        if self.ratio().is_none() {
            self.c.last_ratio = ratio;
        }
        let mut d = Data {
            input_frames: (input.len() / ch) as i64,
            output_frames: (output.len() / ch) as i64,
            data_in: input,
            data_out: output,
            input_frames_used: 0,
            output_frames_gen: 0,
            end_of_input,
            src_ratio: ratio,
        };
        // The C picks `const_process` or `vari_process`: the same function for every converter.
        match &mut self.kind {
            Kind::Linear(p) => interp::process(&mut self.c, p, &mut d, true),
            Kind::Zoh(p) => interp::process(&mut self.c, p, &mut d, false),
            Kind::Sinc(f) => simd::sinc_vari_process(&mut self.c, f, &mut d),
        }?;
        if end_of_input && d.input_frames_used == d.input_frames {
            self.c.ended = true;
        }
        Ok(Processed {
            input_frames_used: d.input_frames_used as usize,
            output_frames_gen: d.output_frames_gen as usize,
        })
    }

    /// Sets the ratio to start the next call from, so that call has no ramp from the previous
    /// ratio (`src_set_ratio`).
    ///
    /// # Errors
    ///
    /// [`Error::BadSrcRatio`] for a ratio outside [1/256, 256] or NaN (the converter unchanged).
    pub fn set_ratio(&mut self, ratio: f64) -> Result<(), Error> {
        if is_bad_src_ratio(ratio) {
            return Err(Error::BadSrcRatio);
        }
        self.c.last_ratio = ratio;
        Ok(())
    }

    /// The ratio the next call starts from (the last call's final ratio, or
    /// [`set_ratio`](Self::set_ratio)'s); `None` on a new or reset converter.
    #[must_use]
    pub fn ratio(&self) -> Option<f64> {
        (self.c.last_ratio >= 1.0 / SRC_MAX_RATIO).then_some(self.c.last_ratio)
    }

    /// Back to the state of a new converter (`src_reset`): a new stream.
    pub fn reset(&mut self) {
        match &mut self.kind {
            Kind::Linear(p) | Kind::Zoh(p) => p.reset(),
            Kind::Sinc(f) => f.reset(self.c.channels),
        }
        self.c.last_position = 0.0;
        self.c.last_ratio = 0.0;
        self.c.ended = false;
    }

    /// The channel count (`src_get_channels`).
    #[must_use]
    pub fn channels(&self) -> usize {
        self.c.channels as usize
    }

    /// The converter.
    #[must_use]
    pub fn converter(&self) -> ConverterType {
        self.converter
    }
}

/// Converts all of `input` into `output` in one call (`src_simple`): a new converter,
/// `end_of_input` set. The output holds at most `output.len() / channels` frames: when they are all
/// written (`output_frames_gen` fills it), the rest of the stream is cut off. [`convert`] sizes the
/// output itself; [`output_frames_max`] gives a size that holds every frame. Below a ratio of
/// 1/192 a sinc converter can leave out the end: see [`Resampler::process`].
///
/// # Errors
///
/// As [`Resampler::new`] and [`Resampler::process`].
#[doc(alias = "src_simple")]
pub fn convert_into(
    input: &[f32],
    output: &mut [f32],
    ratio: f64,
    converter: ConverterType,
    channels: usize,
) -> Result<Processed, Error> {
    Resampler::without_table(converter, channels)?.process(input, output, ratio, true)
}

/// An output size, in frames, that holds a whole stream of `input_frames` frames at a constant
/// `ratio`, its end flushed: `⌈input_frames × ratio⌉ + 2` (every converter gives at most
/// `⌈input_frames × ratio⌉ + 1`; tested). An output this long holds all of a [`convert_into`]
/// call's. Exact below 2^53 input frames (`input_frames` as an `f64`); saturates at
/// `usize::MAX`.
#[must_use]
pub fn output_frames_max(input_frames: usize, ratio: f64) -> usize {
    let x = input_frames as f64 * ratio;
    // `ceil` (not in `core`): the cast truncates, saturates, and takes NaN to 0
    let whole = x as usize;
    whole
        .saturating_add(usize::from((whole as f64) < x))
        .saturating_add(2)
}

/// Converts the whole interleaved `input`, `channels` channels at `from_rate`, to `to_rate`
/// with `converter` (the argument order of [`convert_into`] and [`Resampler::new`]):
/// [`Resampler::process`] until the stream's end is flushed. The whole signal at every ratio: the
/// flush is a call of its own, so a sinc converter loses no frames below 1/192 (see there).
///
/// ```
/// # use sample_rate::{convert, ConverterType};
/// let input = vec![0.25f32; 2 * 44100]; // one second of stereo at 44.1 kHz
/// let output = convert(&input, 44100, 48000, ConverterType::Linear, 2)?;
/// assert!((output.len() / 2).abs_diff(48000) <= 1); // 48001
///
/// // Exactly the input's length times the ratio, rounded up (a frame added or cut):
/// let mut packet = convert(&input[..2 * 441], 44100, 48000, ConverterType::Linear, 2)?;
/// packet.resize((441 * 48000usize).div_ceil(44100) * 2, 0.0);
/// assert_eq!(packet.len(), 2 * 480);
/// # Ok::<(), sample_rate::Error>(())
/// ```
///
/// # Errors
///
/// As [`Resampler::new`] and [`Resampler::process`]: [`Error::BadSrcRatio`] when
/// `to_rate / from_rate` is outside [1/256, 256] (a rate of 0 included).
#[allow(clippy::missing_panics_doc)] // its `panic!` is in test and fuzz builds only
pub fn convert(
    input: &[f32],
    from_rate: u32,
    to_rate: u32,
    converter: ConverterType,
    channels: usize,
) -> Result<Vec<f32>, Error> {
    let ratio = f64::from(to_rate) / f64::from(from_rate);
    let mut rs = Resampler::without_table(converter, channels)?;
    if is_bad_src_ratio(ratio) {
        return Err(Error::BadSrcRatio);
    }
    if !input.len().is_multiple_of(channels) {
        return Err(Error::PartialFrame {
            samples: input.len(),
            channels,
        });
    }
    let frames = input.len() / channels;
    // (an output beyond memory panics, as `vec!` does)
    let mut out = vec![0f32; output_frames_max(frames, ratio).saturating_mul(channels)];
    let (mut used, mut made) = (0, 0);
    loop {
        if made * channels == out.len() {
            // unreachable (`output_frames_max` holds the stream: tested, fuzzed): grow rather
            // than cut it off
            if cfg!(any(test, fuzzing)) {
                panic!("convert: the output outgrew output_frames_max");
            }
            out.resize(out.len() + 1024 * channels, 0.0);
        }
        // The end is flushed by empty calls: set with the last input, it can find the sinc
        // converters' buffer too full for the end padding below a ratio of 1/192.
        let end_of_input = used == frames;
        let p = rs.process(
            &input[used * channels..],
            &mut out[made * channels..],
            ratio,
            end_of_input,
        )?;
        used += p.input_frames_used;
        made += p.output_frames_gen;
        if end_of_input && p.output_frames_gen == 0 {
            break;
        }
    }
    out.truncate(made * channels);
    Ok(out)
}

/// libsamplerate's callback API (`src_callback_new`, `src_callback_read`): the converter pulls
/// its input from `callback`, which gets an empty `Vec` to fill with interleaved whole frames
/// and leaves it empty at the end of the input. An empty fill ends the stream on every
/// converter (a live source's underrun too): a later fill with data is [`Error::Ended`] until
/// [`reset`](Self::reset). `clone` is `src_clone` (the callback cloned too).
#[derive(Clone)]
pub struct CallbackResampler<F> {
    resampler: Resampler,
    callback: F,
    /// The callback's last input.
    buf: Vec<f32>,
    /// The samples of `buf` used (`saved_data`, `saved_frames`: the rest).
    used: usize,
    /// A fill's error met after this read wrote frames: returned by the next read.
    pending: Option<Error>,
}

impl<F> fmt::Debug for CallbackResampler<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CallbackResampler")
            .field("converter", &self.resampler.converter)
            .field("channels", &self.resampler.channels())
            .finish_non_exhaustive()
    }
}

impl<F: FnMut(&mut Vec<f32>)> CallbackResampler<F> {
    /// A converter for `channels` interleaved channels reading from `callback`
    /// (`src_callback_new`).
    ///
    /// # Errors
    ///
    /// As [`Resampler::new`].
    pub fn new(callback: F, converter: ConverterType, channels: usize) -> Result<Self, Error> {
        Ok(Self {
            resampler: Resampler::new(converter, channels)?,
            callback,
            buf: Vec::new(),
            used: 0,
            pending: None,
        })
    }

    /// Fills `output` (`output.len() / channels` frames; a remainder is left as it is) at
    /// `ratio`, calling the callback for input as needed; returns the frames written, fewer at
    /// the end of the input (`src_callback_read`). After the end, [`reset`](Self::reset)
    /// before reading a new stream: as the C, a read after the end calls the callback, which
    /// must leave its `Vec` empty until then. The end is always an empty fill: as the C's, the
    /// stream's length can then differ by a frame from [`convert_into`]'s (ZOH one shorter at
    /// 0.9, linear one longer at 1.5). The callback returns no error: one met by the source (a
    /// decoder's, a file's) is kept in the closure's state and read through
    /// [`callback_mut`](Self::callback_mut) or [`into_callback`](Self::into_callback) after the
    /// read that ends the stream.
    ///
    /// # Errors
    ///
    /// [`Error::BadSrcRatio`] for a ratio outside [1/256, 256] or NaN (nothing read);
    /// [`Error::PartialFrame`] when a fill is not whole frames, [`Error::Ended`] when it has
    /// data after the end of the stream (the C's sinc read never returns there). On those two
    /// the fill is dropped; a read that had written frames by then returns them, and the next
    /// read returns the error.
    #[allow(clippy::missing_panics_doc)] // its `panic!` is in test and fuzz builds only
    pub fn read(&mut self, output: &mut [f32], ratio: f64) -> Result<usize, Error> {
        let ch = self.channels();
        let frames = output.len() / ch;
        if frames == 0 {
            return Ok(0);
        }
        if let Some(e) = self.pending.take() {
            return Err(e);
        }
        if is_bad_src_ratio(ratio) {
            return Err(Error::BadSrcRatio);
        }
        let mut made = 0;
        while made < frames {
            if self.used == self.buf.len() {
                // Taken: a panic in the callback leaves nothing pending.
                let mut fill = core::mem::take(&mut self.buf);
                self.used = 0;
                fill.clear();
                (self.callback)(&mut fill);
                self.buf = fill;
            }
            let end = self.buf.is_empty();
            let input = &self.buf[self.used..];
            match self
                .resampler
                .process(input, &mut output[made * ch..], ratio, end)
            {
                Ok(p) => {
                    self.used += p.input_frames_used * ch;
                    made += p.output_frames_gen;
                    if p.output_frames_gen == 0 && (end || p.input_frames_used == 0) {
                        // Without the end unreachable: with input pending and room for output,
                        // every call makes progress.
                        #[cfg(any(test, fuzzing))]
                        assert!(end, "a callback read made no progress");
                        break;
                    }
                }
                Err(e) => {
                    // The fill can't be used (a partial frame, data after the end): dropped.
                    self.buf.clear();
                    self.used = 0;
                    if made == 0 {
                        return Err(e);
                    }
                    hit(Hit::ReadPending);
                    self.pending = Some(e);
                    break;
                }
            }
        }
        Ok(made)
    }

    /// Sets the ratio to start the next read from (`src_set_ratio`).
    ///
    /// # Errors
    ///
    /// [`Error::BadSrcRatio`] for a ratio outside [1/256, 256] or NaN (the converter unchanged).
    pub fn set_ratio(&mut self, ratio: f64) -> Result<(), Error> {
        self.resampler.set_ratio(ratio)
    }

    /// The ratio the next read starts from; `None` on a new or reset converter.
    #[must_use]
    pub fn ratio(&self) -> Option<f64> {
        self.resampler.ratio()
    }

    /// Back to the state of a new converter, the callback's pending input dropped (`src_reset`).
    pub fn reset(&mut self) {
        self.resampler.reset();
        self.buf.clear();
        self.used = 0;
        self.pending = None;
    }

    /// The channel count (`src_get_channels`).
    #[must_use]
    pub fn channels(&self) -> usize {
        self.resampler.channels()
    }

    /// The converter.
    #[must_use]
    pub fn converter(&self) -> ConverterType {
        self.resampler.converter
    }

    /// The callback.
    #[must_use]
    pub fn callback(&self) -> &F {
        &self.callback
    }

    /// The callback, mutable.
    pub fn callback_mut(&mut self) -> &mut F {
        &mut self.callback
    }

    /// The callback, the converter dropped.
    #[must_use]
    pub fn into_callback(self) -> F {
        self.callback
    }
}

/// 16-bit PCM to float, `x / 32768` (`src_short_to_float_array`).
///
/// # Panics
///
/// When `input` and `output` differ in length (as [`slice::copy_from_slice`]).
#[track_caller]
pub fn short_to_float(input: &[i16], output: &mut [f32]) {
    same_len(input.len(), output.len());
    for (o, &i) in output.iter_mut().zip(input) {
        *o = (f64::from(i) / 32768.0) as f32;
    }
}

/// Float to 16-bit PCM, `x * 32768` rounded to nearest-even and clipped
/// (`src_float_to_short_array`; NaN gives 0, as the C's where `long` is 64-bit).
///
/// # Panics
///
/// When `input` and `output` differ in length (as [`slice::copy_from_slice`]).
#[track_caller]
pub fn float_to_short(input: &[f32], output: &mut [i16]) {
    same_len(input.len(), output.len());
    for (o, &i) in output.iter_mut().zip(input) {
        let scaled_value = i * 32768.0f32;
        *o = if scaled_value >= 32767.0 {
            32767
        } else if scaled_value <= -32768.0 {
            -32768
        } else {
            // lrintf (exact in f64, without libm); NaN converts to 0, as the C's (long) lrintf →
            // short does on x86-64 and aarch64
            lrint(f64::from(scaled_value)) as i16
        };
    }
}

/// 32-bit PCM to float, `x / 2^31` (`src_int_to_float_array`).
///
/// # Panics
///
/// When `input` and `output` differ in length (as [`slice::copy_from_slice`]).
#[track_caller]
pub fn int_to_float(input: &[i32], output: &mut [f32]) {
    same_len(input.len(), output.len());
    for (o, &i) in output.iter_mut().zip(input) {
        *o = (f64::from(i) / (8.0 * f64::from(0x1000_0000))) as f32;
    }
}

/// Float to 32-bit PCM, `x * 2^31` rounded to nearest-even and clipped
/// (`src_float_to_int_array`; NaN gives 0, as the C's where `long` is 64-bit: x86-64 and
/// aarch64 Linux and macOS).
///
/// # Panics
///
/// When `input` and `output` differ in length (as [`slice::copy_from_slice`]).
#[track_caller]
pub fn float_to_int(input: &[f32], output: &mut [i32]) {
    same_len(input.len(), output.len());
    for (o, &i) in output.iter_mut().zip(input) {
        let scaled_value = f64::from(i) * (8.0 * f64::from(0x1000_0000));
        *o = if scaled_value >= f64::from(i32::MAX) {
            i32::MAX
        } else if scaled_value <= -8.0 * f64::from(0x1000_0000) {
            i32::MIN
        } else {
            lrint(scaled_value) as i32
        };
    }
}

/// The PCM helpers' length check, worded as `copy_from_slice`'s.
#[track_caller]
fn same_len(input: usize, output: usize) {
    assert!(
        input == output,
        "input length ({input}) does not match output length ({output})"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The inline `rint`, `lrint` and `fmod_one` against `round_ties_even`: ties both ways,
    /// signs, the 2^51 and 2^52 boundaries, non-finite values and a dense sweep of fractions.
    #[test]
    fn lrint_and_fmod_one_match_round_ties_even() {
        let b = TWO_POW_51;
        let mut xs = vec![
            0.0,
            -0.0,
            0.5,
            1.5,
            2.5,
            -0.5,
            -1.5,
            -2.5,
            0.49999999999999994,
            b - 0.5,
            b - 1.0,
            -(b - 0.5),
            b,
            -b,
            b + 1.0,
            b + 0.5,
            b + 1.5,
            -(b + 2.5),
            2.0 * b - 0.5,
            2.0 * b,
            4.0 * b + 2.0,
            1e18,
            -1e18,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MAX,
        ];
        xs.extend((0..100_000).map(|i| (f64::from(i) - 50_000.0) / 64.0 + 1e-9 * f64::from(i)));
        for x in xs {
            let (r, want) = (super::rint(x), x.round_ties_even());
            let same = (r + 0.0).to_bits() == (want + 0.0).to_bits(); // a zero's sign aside
            assert!(same || r.is_nan() && want.is_nan(), "rint {x}");
            assert_eq!(super::lrint(x), x.round_ties_even() as i64, "{x}");
            let res = x - x.round_ties_even() as i64 as f64;
            let want = if res < 0.0 { res + 1.0 } else { res };
            assert_eq!(super::fmod_one(x).to_bits(), want.to_bits(), "fmod_one {x}");
        }
    }
}
