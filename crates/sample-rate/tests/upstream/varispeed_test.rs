//! `varispeed_test.c`: a ramp from 1/3 to 3 and back keeps the SNR; hard ratio switches over
//! 1–9 channels end, produce output and no NaN.

use crate::util::{calculate_snr, compiled, gen_windowed_sines};
use sample_rate::{ConverterType, Resampler};

const BUFFER_LEN: usize = 1 << 14;

#[test]
fn varispeed() {
    varispeed_test(ConverterType::ZeroOrderHold, 10.0);
    varispeed_test(ConverterType::Linear, 10.0);
    varispeed_test(ConverterType::SincFastest, 115.0);
    for conv in [
        ConverterType::ZeroOrderHold,
        ConverterType::Linear,
        ConverterType::SincFastest,
    ] {
        if !compiled(conv) {
            continue;
        }
        varispeed_bounds_test(conv);
    }
}

fn varispeed_test(converter: ConverterType, target_snr: f64) {
    if !compiled(converter) {
        return;
    }
    let mut input = vec![0f32; BUFFER_LEN];
    let mut output = vec![0f32; BUFFER_LEN];
    let mut input_len = BUFFER_LEN / 2;
    let sine_freq = 0.0111;
    gen_windowed_sines(&[sine_freq], 1.0, &mut input[..input_len]);
    let mut state = Resampler::new(converter, 1).unwrap();
    let src_ratio = 3.0;
    state.set_ratio(1.0 / src_ratio).unwrap();
    let d = state
        .process(&input[..input_len], &mut output, src_ratio, true)
        .unwrap();
    assert_eq!(d.input_frames_used, input_len, "unused input");
    // Copy the last output to the input.
    input.copy_from_slice(&output);
    input[..d.output_frames_gen].reverse();
    state.reset();
    input_len = d.output_frames_gen;
    state.set_ratio(1.0 / src_ratio).unwrap();
    let d = state
        .process(&input[..input_len], &mut output, src_ratio, true)
        .unwrap();
    assert_eq!(d.input_frames_used, input_len, "unused input");
    let snr = calculate_snr(&output[..d.output_frames_gen], 1);
    assert!(
        snr >= target_snr,
        "{converter:?}: snr ({snr:3.1}) does not meet target ({target_snr:3.1})"
    );
}

fn varispeed_bounds_test(converter: ConverterType) {
    if !compiled(converter) {
        return;
    }
    let ratios = [0.1, 0.01, 20.0];
    for chan in 1..=9 {
        for (r1, &a) in ratios.iter().enumerate() {
            for (r2, &b) in ratios.iter().enumerate() {
                if r1 != r2 {
                    set_ratio_test(converter, chan, a, b);
                }
            }
        }
    }
}

fn set_ratio_test(
    converter: ConverterType,
    channels: usize,
    initial_ratio: f64,
    second_ratio: f64,
) {
    let total_input_frames = BUFFER_LEN;
    // Maximum upsample ratio is 20, use a value bigger.
    let total_output_frames = 25 * BUFFER_LEN;
    // Interested in array boundary conditions, so all zero data here is fine.
    let input = vec![0f32; total_input_frames * channels];
    let mut output = vec![0f32; total_output_frames * channels];
    let details =
        format!("{converter:?} {channels} channels, ratio {initial_ratio} -> {second_ratio}");
    let max_loop_count = 100000;
    let chunk_size = 128;
    let mut state = Resampler::new(converter, channels).unwrap();
    let (mut total_frames_used, mut total_frames_gen) = (0, 0);
    let mut src_ratio = initial_ratio;
    let mut end_of_input = false;
    let (mut input_frames, mut output_frames) = (chunk_size, total_output_frames);
    let mut k = 0;
    while k < max_loop_count {
        if k == 1 {
            // Hard switch to second_ratio after processing one chunk.
            src_ratio = second_ratio;
            state.set_ratio(second_ratio).unwrap();
        }
        let (i, o) = (total_frames_used * channels, total_frames_gen * channels);
        let d = state
            .process(
                &input[i..i + input_frames * channels],
                &mut output[o..o + output_frames * channels],
                src_ratio,
                end_of_input,
            )
            .unwrap_or_else(|e| panic!("{details}: {e}"));
        if end_of_input && d.output_frames_gen == 0 {
            break;
        }
        total_frames_used += d.input_frames_used;
        total_frames_gen += d.output_frames_gen;
        input_frames = total_input_frames - total_frames_used;
        output_frames = total_output_frames - total_frames_gen;
        end_of_input = total_frames_used >= total_input_frames;
        k += 1;
    }
    assert!(k < max_loop_count, "{details}: no end");
    assert!(total_frames_gen > 0, "{details}: no output");
    assert!(
        output[..total_frames_gen * channels]
            .iter()
            .all(|x| !x.is_nan()),
        "{details}: NaN"
    );
}
