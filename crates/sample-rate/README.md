# sample-rate

Audio sample rate conversion (resampling) in pure Rust: a port of libsamplerate 0.2.2 (Secret Rabbit
Code) whose output is bit for bit the C's. Three band-limited sinc resamplers, linear and zero-order
hold; any channel count, any ratio from 1/256 to 256, changed while streaming (varispeed). Faster
than the C on x86-64; no dependencies, no C compiler or CMake.

**Use it** instead of the `samplerate` crate (bindings to the C library), for the output of
libsamplerate or Python's `samplerate`, for one-call conversion with `convert`, for short clips, or
for a ratio that changes, anywhere within 1/256 to 256. **Look at
[`rubato`](https://crates.io/crates/rubato)** for long signals at a fixed ratio where CPU time
matters (in stereo its FFT resampler needs 5 to 11 times fewer instructions than the medium and best
converters here from 44.1 to 48 kHz, 7 to 18 times from 48 to 44.1 kHz) or for `f64` samples. Its
sinc resampler follows a changing ratio too, within limits set when it is created, and needs 1.4 to
6 times fewer instructions.

## Example
```rust
use sample_rate::{ConverterType, Resampler, convert};

fn main() -> Result<(), sample_rate::Error> {
    // A whole signal in one call (interleaved stereo, 44.1 kHz to 48 kHz):
    let one_second = vec![0.0f32; 44100 * 2];
    let out = convert(&one_second, 44100, 48000, ConverterType::SincMediumQuality, 2)?;
    assert!((out.len() / 2).abs_diff(48000) <= 1);

    // Streaming, call by call (libsamplerate's src_process):
    // 0.1 s of a 440 Hz stereo tone, 44.1 kHz to 48 kHz.
    let input: Vec<f32> = (0..4410 * 2).map(|i| ((i / 2) as f32 * 0.0627).sin() * 0.5).collect();
    let mut output = vec![0.0f32; 4800 * 2 + 256];
    let mut src = Resampler::new(ConverterType::SincMediumQuality, 2)?;
    let done = src.process(&input, &mut output, 48000.0 / 44100.0, true)?;
    assert_eq!(done.input_frames_used, 4410);
    let resampled = &output[..done.output_frames_gen * 2];
    assert!(resampled.len() >= 4799 * 2);
    Ok(())
}
```

## Good to know
- **Length:** `convert` returns what libsamplerate gives, which can be a frame more or less than
  `input × to / from` rounded up. For exactly that many (an Opus frame, a fixed block):
  `out.resize((frames * to).div_ceil(from) * channels, 0.0)`.
- **Delay:** the sinc converters' output is aligned with the input. Linear and zero-order hold lag
  one input frame. In a stream, a sinc converter first takes in 145 (best), 48 (medium) or 21
  (fastest) frames before any comes out at a ratio of 1 or more, below it as many divided by the
  ratio.
- **Changing ratio** (clock drift between two devices): give each call a new one. It moves over the
  whole of `output`, not over the frames written: see `Resampler::process`.
- **Equal rates** still filter: skip the conversion.
- **Debug builds** are slow (the sinc converters 24 to 40 times the instructions). In your
  `Cargo.toml`: `[profile.dev.package.sample-rate]`, `opt-level = 3`.

**From the `samplerate` crate** (its build of libsamplerate fails under CMake 4: "Compatibility
with CMake < 3.5 has been removed"): `convert(from, to, channels, type, input)` becomes
`convert(input, from, to, type, channels)`, with the `resize` above for the same length.
`Samplerate::new(type, from, to, channels)` becomes `Resampler::new(type, channels)`, its two rates
the ratio `to / from` of each call; `process` takes an output buffer of `output_frames_max` frames,
`process_last` is `process` with `end_of_input`, then again with empty input until no output comes.
The sinc and zero-order-hold samples are the same, linear's differ by rounding. **From
`libsamplerate-sys`:** `src_process` is `Resampler::process` on slices, without `unsafe`; a
`Resampler` is `Send`.

## Results
Measured, with the recipe that reproduces each number, in
[`docs/RESULTS.md`](https://github.com/jj2218/sample-rate-rs/blob/main/docs/RESULTS.md).

- **The same output as libsamplerate 0.2.2** (built without `-ffast-math` or floating-point
  contraction, so its output is the one its source states): every converter, 1–6, 8, 128 and
  200 channels tested, 1–9 and 16 fuzzed (any count works), ratios 1/256 to 256 changed between
  calls, through the full, simple (`convert_into`) and callback APIs, every output sample and
  the converter's whole state after every call, on x86-64 and aarch64 (Linux).
- **libsamplerate's own tests pass**: its 13 test programs, ported, thresholds unchanged.
- **Six defects of the C absent** (a read before the input, a read that never returns, NaN
  ratios, zero channels, over 2^31 samples per call, a read before the buffer when the ratio
  falls): see the results page.
- **Faster than libsamplerate** as distributions build it (`-O2`): 1.5–4.6× per converter
  and channel count (1, 2, 4, 6, 8), 44.1 to 48 kHz on x86-64 with AVX2 (picked at run
  time); 1.2–4.1× vs its fastest build (`-O3 -march=x86-64-v3`). Without AVX2 (1 and 2
  channels) it is faster too. On aarch64 the best sinc is 1.5–2.9× the `-O2` build, the others
  0.8–2.1× (slower at 4 channels for the medium and fastest sinc; per mode on the results page).

## Scope
libsamplerate's full, simple (`convert_into`) and callback APIs, clone, reset, set_ratio, and its
16- and 32-bit PCM conversions; each sinc converter's table behind a cargo feature (all on by
default). The first converter of each sinc type with 1, 2, 4, 6 or 8 channels in a process builds a
polyphase copy of its table, kept for the process (best quality: ~4 ms, 1.36 MB; `process` itself
never allocates; `convert` and `convert_into` to a lower rate do without it). The C's errors for
null pointers, overlapping buffers and the wrong mode cannot occur. Where the C misbehaves, the port
differs: the six defects on the results page are absent, and input that is not whole frames, input
after the end of a stream (until `reset`) and a NaN ratio are errors; errors carry their detail
(`code()` is the C's number). `convert` converts a whole signal in one call.

**Below a ratio of 1/192** the sinc converters can leave out the end of the signal, as the C
does: when `end_of_input` comes with the last input, up to 142 of the last output frames
(measured; half the filter) never come, though all input is reported used. `convert` gives the
whole signal; with `Resampler`, pass all input without `end_of_input`, then empty calls with it.
`convert_into` is the C's `src_simple`, its loss included. `CallbackResampler`, zero-order hold
and linear are not affected.

Needs Rust 1.88 or later. Bit-identical output is tested on
Linux (x86-64, aarch64); the converters and the PCM helpers call no libm function (only exact
rounding), so the output does not depend on the platform's libm. Builds for
`wasm32-unknown-unknown`. `no_std` (with `alloc`) without the default feature `std`, the output the
same: `default-features = false` and the converters' features (`sinc-best`, `sinc-medium`,
`sinc-fastest`). `std` adds the polyphase tables (above; they speed up ratios of 1 and more) and the
processor's rounding instruction: keep it (`features = ["std", "sinc-fastest"]`) when you only want
fewer converters. 32-bit x86 needs SSE2 (x87 floats are refused at compile time).
No dependencies; the only `unsafe` is `src/simd.rs` (the runtime AVX2 dispatch and its two
tap kernels, gather and polyphase; the portable code is their contract, all tested against the
C).

## License
BSD-2-Clause, as libsamplerate
([LICENSE](https://github.com/jj2218/sample-rate-rs/blob/main/crates/sample-rate/LICENSE));
derived from libsamplerate 0.2.2 (© Erik de Castro Lopo), see
[NOTICE](https://github.com/jj2218/sample-rate-rs/blob/main/crates/sample-rate/NOTICE).
