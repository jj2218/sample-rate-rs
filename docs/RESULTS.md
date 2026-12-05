# Results

Measured results of the sample rate converter (`crates/sample-rate`), a port of libsamplerate
0.2.2. Every number is reproducible with the command in its heading; the oracle (libsamplerate
0.2.2's release tarball) is downloaded and SHA-verified on first use into `.cache/`, never
committed.

## Conformance against libsamplerate (`just conform`; all tests: `just test`)
libsamplerate built without `-ffast-math` or floating-point contraction (`-O3 -fno-fast-math
-ffp-contract=off`, x86-64 `-mno-fma`: `crates/libsamplerate-sys`), so its operation order is
the source's and its output the same at -O0…-O3 and on aarch64: the port keeps that order.
- Bit-identical output and state: every converter (best, medium and fastest sinc, zero-order
  hold, linear) × 1, 2, 3, 4, 5, 6 and 8 channels (each of the C's sinc paths: mono, stereo,
  quad, hex and the generic one), 128 and 200 channels; ≥ 1000-call sequences through the full
  API and the callback API with random input and output lengths (0 to 8191 frames), ratios over
  the whole range (1/256 and 256 included) changed between calls (varispeed ramps around the
  converters' 1e-20 and 1e-10 thresholds), `end_of_input`, `reset`, `set_ratio` and `clone`
  mid-stream; per call the result, the whole output buffer and the whole C state (`SRC_STATE`
  and the converter's private data, the sinc delay line included) compared bit for bit (input
  after the end of a stream: the port's `Error::Ended`, then both flush on without it); every
  special case of the converters reached (hit-counted). Also `src_simple` (3,000 random
  cases), input with infinities and NaNs (a NaN's sign is not compared: where two NaNs meet,
  IEEE 754 leaves it unspecified), the PCM conversions (every 16-bit value, 2^20 random floats
  and edge values), the coefficient tables (every bit), names, descriptions and error texts.
- One assert of the C fires on valid input: with the end padding clipped, the right half's
  first tap reads up to `channels - 1` guard samples past the data (best sinc, stereo, ratio
  0.0047545: `end_reads_the_guard`); the port reads the same guard values, the output that of
  the C built with `-DNDEBUG` (803 frames, bit for bit), and asserts only the memory bound.
- libsamplerate's own tests (its 13 `make check` programs, ported: `tests/upstream`): green,
  their thresholds unchanged (SNR, bandwidth, output lengths, termination, reset, clone).
- x86-64 and aarch64 (qemu); the tests run with overflow checks on.

## Fuzzing (`just fuzz <target> [seconds]`)
| target | checks | findings |
|---|---|---|
| `lsr_vs_c` | the port vs strict libsamplerate, bit for bit (NaN as a class): any converter, 1–9, 16 and 128 channels, any chunking (a ragged tail: `PartialFrame`), ratios over the range, past it and varying per call, end of input and input after it (`Ended`), reset, set_ratio, clone; the full and the callback API; any sample values | defect 6 (3 inputs); after the fix none (2026-11-22: 72k runs in 15 min) |
| `lsr_api` | the public API alone: any converter and channel count, any ratio (NaN, inf, 0, subnormal), any call sequence, `convert` at any rates, a callback that returns nothing, ragged data, data after its end or panics; exactly the expected error (a model of `PartialFrame`, `BadSrcRatio`, `Ended`), no panic, nothing written past the frames generated, a clone or reset behaves as a new converter (`ratio()` included), the flush ends, `convert` within `output_frames_max` | defect 6, the callback panic (fixed before the publish); after the fixes none (20k runs in 15 min) |

## Speed (`CRATE=sample-rate just bench`)
ms per pass, single core (pinned), x86-64 with AVX2 (the shipped build picks its AVX2 path at
run time). "deb": libsamplerate built with Debian's flags (`-O2`, what distributions ship);
"v3": `-O3 -march=x86-64-v3` (the fastest C build: AVX2, FMA contracted, so not bit-exact).
2 s of 44.1 kHz audio to 48 kHz through `src_process` in 1024-frame calls; medians of 3 runs.

| converter | channels | Rust | deb | v3 | vs deb | vs v3 |
|---|---:|---:|---:|---:|---:|---:|
| best sinc | 1 | 22.21 | 81.25 | 80.83 | **3.63×** | **3.35×** |
| best sinc | 2 | 28.75 | 103.09 | 89.83 | **3.59×** | **3.23×** |
| best sinc | 4 | 33.62 | 116.80 | 87.14 | **3.35×** | **2.59×** |
| best sinc | 6 | 50.00 | 187.87 | 102.10 | **3.78×** | **2.05×** |
| best sinc | 8 | 143.24 | 227.01 | 147.16 | **1.58×** | **1.03×** |
| medium sinc | 1 | 10.45 | 30.77 | 25.95 | **2.55×** | **2.52×** |
| medium sinc | 2 | 14.78 | 32.12 | 32.80 | **2.23×** | **2.29×** |
| medium sinc | 4 | 15.09 | 40.78 | 30.10 | **2.70×** | **1.99×** |
| medium sinc | 6 | 21.44 | 66.82 | 36.44 | **3.03×** | **1.60×** |
| medium sinc | 8 | 56.87 | 90.77 | 50.47 | **1.60×** | 0.95× |
| fastest sinc | 1 | 7.76 | 12.73 | 12.13 | **1.64×** | **1.56×** |
| fastest sinc | 2 | 8.26 | 15.11 | 15.00 | **1.83×** | **1.82×** |
| fastest sinc | 4 | 10.20 | 17.34 | 14.95 | **1.73×** | **1.47×** |
| fastest sinc | 6 | 12.86 | 29.17 | 15.51 | **2.27×** | **1.21×** |
| fastest sinc | 8 | 21.15 | 32.77 | 39.65 | **1.53×** | **1.88×** |
| zero-order hold | 1 | 0.64 | 1.14 | 1.42 | **1.75×** | **2.01×** |
| zero-order hold | 2 | 0.85 | 1.37 | 1.50 | **1.71×** | **1.95×** |
| zero-order hold | 4 | 0.76 | 1.68 | 1.61 | **2.20×** | **2.11×** |
| zero-order hold | 6 | 0.84 | 1.80 | 1.90 | **2.14×** | **2.10×** |
| zero-order hold | 8 | 1.06 | 2.12 | 1.65 | **1.99×** | **1.84×** |
| linear | 1 | 1.00 | 1.36 | 1.55 | **1.53×** | **1.54×** |
| linear | 2 | 1.14 | 1.74 | 1.77 | **1.46×** | **1.55×** |
| linear | 4 | 1.22 | 2.04 | 1.79 | **1.69×** | **1.63×** |
| linear | 6 | 1.37 | 2.29 | 1.76 | **1.55×** | **1.32×** |
| linear | 8 | 1.51 | 2.35 | 1.96 | **1.55×** | **1.30×** |

Measured 2026-12-05 on an i7-12700H held at a 1.2 GHz clock (power saving: times ~1.5× the
2026-11-22 run's, ratios within ±0.3 over the runs). Upsampling, the sinc converters use
polyphase rows (each converter type's table reordered once per process when its first converter
is created on an AVX2 machine: best +1.36 MB, medium +90 KB, fastest +10 KB). Zero-order hold
and linear run fixed 4/6/8-channel layouts that LLVM vectorises (linear 6 channels 1.38× its
previous time, interleaved A/B). The one loss: the sinc converters at 8 channels (their generic
path, no lanes: medium 0.95×, best 1.03× vs v3). Downsampling (`BENCH_RATIO=0.91875`, medians
of 3 runs, noisier): the sinc converters at 1–6 channels 1.59–2.79× vs deb, 1.21–1.94× vs v3,
at 8 channels 1.33–1.78× vs deb, 0.95–0.97× vs v3; zero-order hold and linear 1.07–1.88× vs deb,
1.18–2.23× vs v3. Without AVX2 (the portable build: `--cfg portable`, cycles, 2026-11-21, 1
and 2 channels): the sinc converters 1.03–1.11× vs deb, zero-order hold and linear 1.31–1.71×.
aarch64: no lane kernel yet, unmeasured.

## Defects found in the C (libsamplerate 0.2.2; each absent in the Rust port)
Each: **the defect**: its effect. Found: how. Rust: how the port avoids it.
1. **The linear converter reads before its input**: `linear_vari_process` reads
   `data_in[-channels…-1]` on every call with exactly one input frame while its position is
   before the next frame (`src_simple` on one frame; a callback handing out one frame at a
   time): an out-of-bounds read (undefined behaviour), the output frame interpolated from
   whatever memory precedes the input. Found: the differential test (`src_simple`, 5 channels,
   one frame: the C's first output frame came from the heap before the buffer). Rust: reads
   the frame those indices mean, the previous call's last frame (after a reset, the input's
   first): the C's output whenever that memory holds it.
2. **A callback read after the end never returns**: once a sinc converter has flushed (the
   callback returned no frames), a later `src_callback_read` without `src_reset` whose callback
   supplies input loops forever (the converter takes no input after its end; zero frames used
   and produced, retried). Found: the callback differential test hung. Rust: data after the
   end is `Error::Ended` (improvement 5); `reset` starts the next stream.
3. **A NaN ratio passes the range checks**: `src_is_valid_ratio (NaN)` is true, and
   `src_process`, `src_set_ratio` and `src_callback_read` take NaN (their checks are
   comparisons); the converters then index with `lrint (NaN)`. Found: porting
   `is_bad_src_ratio`. Rust: NaN is `Error::BadSrcRatio`.
4. **Zero channels abort**: `src_new (…, 0, …)` reaches `assert (channels > 0)` (with
   `NDEBUG`, a zero-size allocation and undefined behaviour). Found: porting
   `psrc_set_converter`. Rust: `Error::BadChannelCount`.

5. **More than 2^31 samples in one call stall or fail**: `prepare_data` casts the remaining
   input count (`long`) to `int` before taking the minimum with the buffer space, so one
   `src_process` call with over 2^31 input samples left loads a wrapped count: an error
   (`SRC_ERR_SINC_PREPARE_DATA_BAD_LEN`) or almost no input. Found: the code review. Rust: the
   minimum in 64 bits, then the cast (the same for every smaller input).
6. **A falling ratio makes the sinc converters read before their buffer**: the history a sinc
   converter keeps follows the smaller of the last and the new ratio; a ratio falling to near
   1/256 just before the end of the input makes the end-of-input move (and the buffer-refill
   move) copy from before the start of the heap buffer (valgrind: "Invalid read … bytes before
   a block"; a crash at 15 channels). Found: both fuzz targets and the differential sweep
   (fastest and medium sinc, most channel counts). Rust: the history older than the buffer
   holds is silence, as before the first input (`end_move_before_the_buffer`).

## Improvements over the C (libsamplerate 0.2.2)
1. **No buffer misuse to report**: the C checks pointers and overlap at run time
   (`SRC_ERR_BAD_DATA_PTR`, `SRC_ERR_DATA_OVERLAP`, the mode errors) and trusts the frame
   counts; a frame count larger than the buffer reads or writes past it. Found: porting
   `src_process`. Rust: slices carry their lengths (frames = length / channels), separate
   types for the full and the callback API: those errors cannot occur.
2. **The callback's data needn't outlive the call**: the C keeps a pointer into the callback's
   buffer across reads (it must stay valid until the next callback). Found: porting
   `src_callback_read`. Rust: the callback fills a `Vec` the converter owns.
3. **The flush keeps the whole sinc tail**: a C flush call (`end_of_input`) with `data_in ==
   NULL` and no input drops the tail: 980 instead of 1000 frames from 1000 (fastest sinc,
   ratio 1; a non-NULL empty input gives 1000). Found: the review. Rust: an empty input slice always flushes the whole tail.
4. **Partial frames are an error**: the C takes `input_frames`, so input that is not a whole
   number of frames loses its remainder unnoticed (a channel-count mix-up shifts every
   channel). Found: the review. Rust: `process`, `convert_into`, `convert` and a callback's fill
   refuse it (`Error::PartialFrame { samples, channels }`, the converter unchanged); an
   output's remainder is left as it is (`partial_frames_are_refused`).
5. **Input after the end is an error**: after a call with `end_of_input` that used all its
   input, the C's linear and ZOH converters take more input as a new stream would not (their
   state continues), and a sinc converter silently takes none: 0 frames used, 0 produced,
   forever (a loop feeding until the input is used never ends; the callback read, defect 2).
   Found: the review. Rust: `Error::Ended` on every converter until `reset`; empty calls
   flush on; an end call that left input over is no end; a callback read that wrote frames
   before meeting the data returns them, the next read the error (`input_after_the_end_is_ended`,
   `read_after_the_end_is_ended`; the differential tests and both fuzz targets).
6. **Errors carry their detail**: the C's error numbers say "bad converter" for both an
   unknown number and one compiled out, and its channel-count text says ">= 1" for 129
   channels on a sinc converter. Found: the review. Rust: `ConverterNotCompiled(converter)` (naming the cargo
   feature), `UnknownConverter(n)`, `BadChannelCount { channels, max }`; `code()` is the C's
   number (`None` for the two errors the C lacks), `Display` the C's text where it is right
   (`errors_display`).
7. **One call converts a whole signal**: the C's `src_simple` cuts the output off silently
   when it is too short. Found: the review. Rust: `convert_into` is the same (documented: a full output means cut);
   `convert(input, from_rate, to_rate, converter, channels)` sizes the output itself
   (`output_frames_max`: ⌈frames × ratio⌉ + 2, every converter's stream measured within
   ⌈frames × ratio⌉ + 1; `convert_and_output_frames_max`, `lsr_api`).
8. **A length mismatch in the PCM conversions panics**: the C's `src_*_array` functions take
   one length for both arrays. Found: the pre-release review (converting the shorter length
   hid a mix-up). Rust: `short_to_float`, `float_to_short`, `int_to_float` and `float_to_int`
   panic when the lengths differ, as `copy_from_slice` does (`*_length_mismatch`).
