# Changelog

One section per release, newest first. The release commit in the repository carries the
section of each crate it releases.

## 0.1.5 (2027-01-02)
The output is unchanged, bit for bit.

Added
- `no_std` (with `alloc`): without the new default feature `std`, which adds the polyphase tables
  and the processor's rounding instruction.

**If you already use `default-features = false`** to pick converters, add `std` (`features =
["std", "sinc-fastest"]`): without it ratios of 1 and more are slower, above all without AVX2.

Changed
- At ratios of 1 and more, 6 channels need 11–19% fewer instructions on aarch64 (0.1.4 had made the
  fastest converter slower there).
- `Resampler::new` builds the polyphase table only for 1, 2, 4, 6 and 8 channels, which read it.
- Documentation: how much input a sinc converter takes in and what a player does about it, debug
  builds, coming from `samplerate` and `libsamplerate-sys`, `rubato` measured in both directions.

## 0.1.4 (2027-01-01)
The output is unchanged, bit for bit.

Changed
- Without AVX2 (older x86-64, aarch64) the sinc converters need up to 2.5× fewer instructions at
  ratios of 1 and more; every target now builds the polyphase table (best quality: 1.36 MB, ~4 ms,
  once per process). With AVX2 about as before. `convert` and `convert_into` to a lower rate no
  longer build it.
- README and documentation: `rubato` or this crate, coming from `samplerate`, exact lengths, delay,
  and how the ratio moves over the whole output buffer when it changes.

## 0.1.3 (2026-12-30)
Fixed
- `convert` gives the whole signal below a ratio of 1/192 too: with a sinc converter the end of
  the signal was missing (up to 142 output frames measured). Every other output is unchanged, bit
  for bit; `Resampler` and `convert_into` still do as the C.
- Documented: how to lose nothing with `Resampler` there (all input without `end_of_input`, then
  empty calls with it). 0.1.2's advice, calls of at most 512 frames, can still lose one frame.

## 0.1.2 (2026-12-29)
The output is unchanged, bit for bit.

Changed
- Documented: below a ratio of 1/192 the sinc converters can leave out the end of the signal, as
  the C does, when the input ends in a large call (up to 44 output frames measured). Input passed
  in calls of at most 512 frames loses nothing.
- Less `unsafe` in the AVX2 kernels: loads and stores go through checked array references.
- The crate ships more tests that need no C code (the public API's, `reset`).

## 0.1.1 (2026-12-05)
Changed
- Faster: the sinc converters at 8 channels run a fixed layout (best 1.57×, medium 1.84× the
  0.1.0 time; now 1.5–3.1× libsamplerate's fastest build, was 0.95–1.03×). Output unchanged,
  bit for bit the C's.

## 0.1.0 (2026-12-05)
First release: sample rate conversion, ported from libsamplerate 0.2.2 (Secret Rabbit Code),
its output bit for bit the C's (built strict-IEEE) on x86-64 and aarch64.
- The five converters (`ConverterType`: best, medium and fastest sinc, zero-order hold,
  linear), any channel count, ratios 1/256 to 256 changed between calls (varispeed).
- `Resampler` (`src_process`: `process`, `set_ratio`, `reset`, `Clone`), `CallbackResampler`
  (`src_callback_read`: `read(output, ratio)`), `convert_into` (`src_simple`), `convert(input,
  from_rate, to_rate, converter, channels)` (a whole signal, its output sized by
  `output_frames_max`), the 16- and 32-bit PCM conversions (panicking on a length mismatch, as
  `copy_from_slice`).
- `Error` carries its detail (`BadChannelCount { channels, max }`, `PartialFrame { samples,
  channels }`, `ConverterNotCompiled(converter)`, `Ended`, …; `code()` is the C's number) and
  is `#[non_exhaustive]`. Input that is not whole frames, input after the end of a stream
  (until `reset`) and a NaN ratio are errors.
- Six defects of the C absent (reads before the input and before the buffer, a callback read
  that never returns, NaN ratios, zero channels, over 2^31 samples per call).
- Each sinc converter's coefficient table behind a cargo feature (`sinc-best`, `sinc-medium`,
  `sinc-fastest`, all on by default). No dependencies; Rust 1.88 or later. Two AVX2 tap kernels
  (gather, polyphase) picked at run time on x86-64, whose polyphase tables are built once per
  process (best quality: ~4 ms, 1.36 MB); `process` never allocates. 32-bit x86 needs SSE2.
