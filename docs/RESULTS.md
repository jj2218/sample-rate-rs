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
- Below a ratio of 1/192 the C's sinc converters can leave out the end of the signal, and the
  port with them (`low_ratio_tail_is_cut_as_in_the_c`): the buffer holds three filter halves at
  1/256, so when the input ends in a large call the end padding is clipped and the last output
  frames never come, all input reported used. The whole input in one call loses up to about half
  a filter: 142 frames measured (best; medium 45, fastest 19), at 1/256, on lengths up to five
  filter halves (180,000 frames for best, whose peaks are near 73,000 and 110,000; shorter ones
  show less); 2 at 1/193, none at 1/192 and above. On 24 lengths per converter, 1, 2, 3 and 8
  channels and 7 ratios: calls of 512 still lose one frame at 1/256 and 1/255.3 (0.1.2's
  documentation said 44 and none), calls of 256 or 64 none. All input without `end_of_input`, then empty calls with it: none lost,
  every other bit equal. `convert` flushes so; `convert_into` stays the C's `src_simple`.
  Zero-order hold, linear and the callback API (its end is an empty fill) are not affected.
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
| best sinc | 1 | 42.04 | 192.03 | 174.07 | **4.57×** | **4.14×** |
| best sinc | 2 | 52.56 | 218.82 | 198.38 | **4.16×** | **3.77×** |
| best sinc | 4 | 65.16 | 265.74 | 194.58 | **4.08×** | **2.99×** |
| best sinc | 6 | 99.88 | 444.78 | 225.17 | **4.45×** | **2.25×** |
| best sinc | 8 | 210.57 | 521.11 | 323.68 | **2.47×** | **1.54×** |
| medium sinc | 1 | 16.56 | 46.29 | 46.58 | **2.80×** | **2.81×** |
| medium sinc | 2 | 21.25 | 56.44 | 50.28 | **2.66×** | **2.37×** |
| medium sinc | 4 | 24.57 | 67.39 | 53.55 | **2.74×** | **2.18×** |
| medium sinc | 6 | 37.83 | 123.22 | 59.40 | **3.26×** | **1.57×** |
| medium sinc | 8 | 52.44 | 138.40 | 87.61 | **2.64×** | **1.67×** |
| fastest sinc | 1 | 11.41 | 20.20 | 19.30 | **1.77×** | **1.69×** |
| fastest sinc | 2 | 13.37 | 25.05 | 22.47 | **1.87×** | **1.68×** |
| fastest sinc | 4 | 15.50 | 29.09 | 22.08 | **1.88×** | **1.42×** |
| fastest sinc | 6 | 19.23 | 53.68 | 27.44 | **2.79×** | **1.43×** |
| fastest sinc | 8 | 24.79 | 62.98 | 77.32 | **2.54×** | **3.12×** |
| zero-order hold | 1 | 1.05 | 1.74 | 1.82 | **1.66×** | **1.73×** |
| zero-order hold | 2 | 1.07 | 1.91 | 1.96 | **1.79×** | **1.83×** |
| zero-order hold | 4 | 1.08 | 1.99 | 2.08 | **1.84×** | **1.93×** |
| zero-order hold | 6 | 1.22 | 2.28 | 2.28 | **1.87×** | **1.87×** |
| zero-order hold | 8 | 1.33 | 2.45 | 2.36 | **1.84×** | **1.77×** |
| linear | 1 | 1.16 | 1.94 | 1.88 | **1.67×** | **1.62×** |
| linear | 2 | 1.36 | 2.11 | 2.14 | **1.55×** | **1.57×** |
| linear | 4 | 1.39 | 2.47 | 2.31 | **1.78×** | **1.66×** |
| linear | 6 | 1.78 | 2.70 | 2.47 | **1.52×** | **1.39×** |
| linear | 8 | 2.11 | 3.20 | 2.58 | **1.52×** | **1.22×** |

Measured 2026-12-05 (0.1.1) on an i7-12700H in power saving (absolute times vary between
sessions, up to ~2× the 2026-11-22 run's; ratios within ±0.3 over the runs). Upsampling, the sinc converters use
polyphase rows (each converter type's table reordered once per process, by its first
`Resampler::new` or first conversion at a ratio of 1 or more: best +1.36 MB, medium +90 KB,
fastest +10 KB). Zero-order hold
and linear run fixed 4/6/8-channel layouts that LLVM vectorises (linear 6 channels 1.38× its
previous time, interleaved A/B); so do the sinc converters at 8 channels since 0.1.1 (best
1.57×, medium 1.84× their 0.1.0 time; 0.95–1.03× → 1.54–3.12× vs v3). Downsampling (`BENCH_RATIO=0.91875`, medians
of 3 runs, noisier): the sinc converters at 1–6 channels 1.59–2.79× vs deb, 1.21–1.94× vs v3,
at 8 channels 2.57–2.79× vs deb, 1.54–1.67× vs v3 (0.1.1; 0.1.0: 0.95–0.97×); zero-order hold and linear 1.07–1.88× vs deb,
1.18–2.23× vs v3. Without AVX2 (the portable build: `--cfg portable`, cycles, 2026-11-21, 1
and 2 channels): the sinc converters 1.03–1.11× vs deb, zero-order hold and linear 1.31–1.71×.
That was before the portable polyphase kernel, which needs 0.40–0.71× the instructions at ratios
of 1 and more.

On aarch64 (GitHub's `ubuntu-24.04-arm` runner, a shared VM: the ratios count; Neoverse-N2, gcc
13.3, medians of 3 runs, 2027-01-01) Rust runs that portable kernel; "deb" is the same flags, "O3"
plain `-O3` (NEON and FMA are the baseline there, and gcc contracts both builds). The sum of all
modes: 1.68× vs deb, 1.42× vs O3 (a second run 1.64×, 1.40×). Slower than the C: the medium and
fastest sinc at 4 channels, at 6 channels against O3, and zero-order hold and linear in mono
against deb.

| vs deb / vs O3 | 1 channel | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| best sinc | 2.85 / 3.06× | 2.34 / 2.37× | 1.61 / 1.71× | 1.46 / 1.05× | 2.07 / 1.56× |
| medium sinc | 1.34 / 1.34× | 1.25 / 1.25× | 0.89 / 0.95× | 1.30 / 0.74× | 1.80 / 1.17× |
| fastest sinc | 1.08 / 1.08× | 1.05 / 1.05× | 0.84 / 0.88× | 1.19 / 0.72× | 1.62 / 1.06× |
| zero-order hold | 0.88 / 1.01× | 0.99 / 1.00× | 1.08 / 1.17× | 1.26 / 1.32× | 1.34 / 1.16× |
| linear | 0.91 / 1.02× | 1.04 / 1.04× | 1.47 / 1.19× | 2.00 / 1.38× | 2.09 / 1.30× |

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
