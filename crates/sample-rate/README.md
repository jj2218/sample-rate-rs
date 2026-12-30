# sample-rate

Sample rate conversion in pure Rust: a port of libsamplerate 0.2.2 (Secret Rabbit Code) whose
output is bit for bit the C's: its three band-limited sinc converters, zero-order hold and
linear, any channel count, ratios 1/256 to 256, varispeed. (Not the `samplerate` crate, which
binds the C library.)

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
  time); 1.2–4.1× vs its fastest build (`-O3 -march=x86-64-v3`). Without AVX2 (1 and 2 channels):
  1.03–1.71× vs `-O2` (in cycles).

## Scope
libsamplerate's full, simple (`convert_into`) and callback APIs, clone, reset, set_ratio, and
its 16- and 32-bit PCM conversions; each sinc converter's table behind a cargo feature (all on
by default). On a CPU with AVX2, the first converter of each sinc type in a process builds a
polyphase copy of its table, kept for the process (best quality: ~4 ms, 1.36 MB; `process`
itself never allocates). The C's errors for null pointers, overlapping buffers and the wrong
mode cannot occur. Where the C misbehaves, the port differs: the six defects on the results page are
absent, and input that is not whole frames, input after the end of a stream (until `reset`) and
a NaN ratio are errors; errors carry their detail (`code()` is the C's number). `convert`
converts a whole signal in one call.

**Below a ratio of 1/192** the sinc converters can leave out the end of the signal, as the C
does: when `end_of_input` comes with the last input, up to 142 of the last output frames
(measured; half the filter) never come, though all input is reported used. `convert` gives the
whole signal; with `Resampler`, pass all input without `end_of_input`, then empty calls with it.
`convert_into` is the C's `src_simple`, its loss included. `CallbackResampler`, zero-order hold
and linear are not affected.

Needs Rust 1.88 or later. Bit-identical output is tested on
Linux (x86-64, aarch64); the converters and the PCM helpers call no libm function (only exact
rounding), so the output does not depend on the platform's libm. 32-bit x86 needs SSE2 (x87
floats are refused at compile time).
No dependencies; the only `unsafe` is `src/simd.rs` (the runtime AVX2 dispatch and its two
tap kernels, gather and polyphase; the portable code is their contract, all tested against the
C).

## License
BSD-2-Clause, as libsamplerate
([LICENSE](https://github.com/jj2218/sample-rate-rs/blob/main/crates/sample-rate/LICENSE));
derived from libsamplerate 0.2.2 (© Erik de Castro Lopo), see
[NOTICE](https://github.com/jj2218/sample-rate-rs/blob/main/crates/sample-rate/NOTICE).
