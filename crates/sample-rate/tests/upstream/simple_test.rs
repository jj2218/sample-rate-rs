//! `simple_test.c`: `src_simple`'s output length, and output at every ratio and 1–9 channels.

use crate::util::compiled;
use sample_rate::{ConverterType, convert_into};

const BUFFER_LEN: usize = 2048;

#[test]
fn simple_tests() {
    let src_ratios = [
        1.0001,
        0.099,
        0.1,
        0.33333333,
        0.789,
        1.9,
        3.1,
        9.9,
        256.0,
        1.0 / 256.0,
    ];
    for conv in [
        ConverterType::ZeroOrderHold,
        ConverterType::Linear,
        ConverterType::SincFastest,
    ] {
        if !compiled(conv) {
            continue;
        }
        for &ratio in &src_ratios {
            simple_test(conv, ratio);
            for channels in 1..=9 {
                src_simple_produces_output(conv, channels, ratio);
            }
        }
    }
}

fn src_simple_produces_output(converter: ConverterType, channels: usize, src_ratio: f64) {
    if !compiled(converter) {
        return;
    }
    // At least 256 so a conversion ratio of 1/256 can produce any output.
    const NUM_FRAMES: usize = 1000;
    let input = vec![0f32; NUM_FRAMES * channels];
    let mut output = vec![0f32; NUM_FRAMES * channels];
    let d = convert_into(&input, &mut output, src_ratio, converter, channels).unwrap();
    assert!(
        d.input_frames_used > 0,
        "No input frames used: {converter:?} {channels} {src_ratio}"
    );
    assert!(
        d.output_frames_gen > 0,
        "No output frames generated: {converter:?} {channels} {src_ratio}"
    );
}

fn simple_test(converter: ConverterType, src_ratio: f64) {
    if !compiled(converter) {
        return;
    }
    let input = [0f32; BUFFER_LEN];
    let mut output = [0f32; BUFFER_LEN];
    let mut input_len = if src_ratio >= 1.0 {
        (BUFFER_LEN as f64 / src_ratio).floor() as i64
    } else {
        BUFFER_LEN as i64
    };
    // Reduce input_len by 10 so output is longer than necessary (at ratio 256: -2, which the
    // C's src_process reads as 0).
    input_len -= 10;
    let input = &input[..input_len.max(0) as usize];
    let d = convert_into(input, &mut output, src_ratio, converter, 1).unwrap();
    let terminate = (if src_ratio >= 1.0 {
        src_ratio
    } else {
        1.0 / src_ratio
    })
    .ceil();
    assert!(
        (d.output_frames_gen as f64 - src_ratio * input_len as f64).abs() <= 2.0 * terminate,
        "{converter:?} ratio {src_ratio}: bad output data length {}",
        d.output_frames_gen
    );
}
