//! `multi_channel_test.c`: per-channel SNR through the simple, full and callback APIs.

use crate::util::{
    calculate_snr, compiled, deinterleave_data, gen_windowed_sines, interleave_data,
};
use sample_rate::{CallbackResampler, ConverterType, Resampler, convert_into};

const BUFFER_LEN: usize = 50000;
const BLOCK_LEN: usize = 12;
const MAX_CHANNELS: usize = 10;

#[test]
fn multi_channel() {
    for (conv, target, max_ch) in [
        (ConverterType::ZeroOrderHold, 38.0, 3),
        (ConverterType::Linear, 79.0, 3),
        (ConverterType::SincFastest, 100.0, MAX_CHANNELS),
    ] {
        if !compiled(conv) {
            continue;
        }
        for k in 1..=max_ch {
            simple_test(conv, k, target);
            process_test(conv, k, target);
            callback_test(conv, k, target);
        }
    }
}

/// `channel_count` windowed sines at `base + step * ch` Hz (of 44.1 kHz), interleaved.
fn input(channel_count: usize, base: f64, step: f64) -> Vec<f32> {
    let frames = BUFFER_LEN;
    let mut input_serial = vec![0f32; frames * channel_count];
    for ch in 0..channel_count {
        let freq = (base + step * ch as f64) / 44100.0;
        gen_windowed_sines(
            &[freq],
            1.0,
            &mut input_serial[ch * frames..(ch + 1) * frames],
        );
    }
    let mut input_interleaved = vec![0f32; frames * channel_count];
    interleave_data(&input_serial, &mut input_interleaved, frames, channel_count);
    input_interleaved
}

/// De-interleaves `output` and checks each channel's SNR.
fn check_snr(
    what: &str,
    conv: ConverterType,
    output: &[f32],
    channel_count: usize,
    target_snr: f64,
) {
    let frames = BUFFER_LEN;
    let mut output_serial = vec![0f32; frames * channel_count];
    deinterleave_data(output, &mut output_serial, frames, channel_count);
    for ch in 0..channel_count {
        let snr = calculate_snr(&output_serial[ch * frames..(ch + 1) * frames], 1);
        assert!(
            snr >= target_snr,
            "{what} {conv:?} {channel_count} ch: channel {ch} snr {snr} should be {target_snr}"
        );
    }
}

fn simple_test(conv: ConverterType, channel_count: usize, target_snr: f64) {
    if !compiled(conv) {
        return;
    }
    let frames = BUFFER_LEN;
    let input = input(channel_count, 200.0, 33.333333333);
    let mut output = vec![0f32; frames * channel_count];
    // Choose a converstion ratio <= 1.0.
    let ratio = 0.95;
    let d = convert_into(&input, &mut output, ratio, conv, channel_count).unwrap();
    assert!(
        (d.output_frames_gen as f64 - ratio * frames as f64).abs() <= 2.0,
        "bad output data length {}",
        d.output_frames_gen
    );
    check_snr("simple", conv, &output, channel_count, target_snr);
}

fn process_test(conv: ConverterType, channel_count: usize, target_snr: f64) {
    if !compiled(conv) {
        return;
    }
    let frames = BUFFER_LEN;
    let input = input(channel_count, 400.0, 11.333333333);
    let mut output = vec![0f32; frames * channel_count];
    let mut state = Resampler::new(conv, channel_count).unwrap();
    let ratio = 0.95;
    let (mut current_in, mut current_out) = (0usize, 0usize);
    let mut end_of_input = false;
    loop {
        let input_frames = BLOCK_LEN.min(frames - current_in);
        let output_frames = BLOCK_LEN.min(frames - current_out);
        let (i, o) = (current_in * channel_count, current_out * channel_count);
        let d = state
            .process(
                &input[i..i + input_frames * channel_count],
                &mut output[o..o + output_frames * channel_count],
                ratio,
                end_of_input,
            )
            .unwrap();
        if end_of_input && d.output_frames_gen == 0 {
            break;
        }
        current_in += d.input_frames_used;
        current_out += d.output_frames_gen;
        end_of_input = current_in >= frames;
    }
    assert!(
        (current_out as f64 - ratio * current_in as f64).abs() <= 2.0,
        "bad output data length {current_out}"
    );
    check_snr("process", conv, &output, channel_count, target_snr);
}

fn callback_test(conv: ConverterType, channel_count: usize, target_snr: f64) {
    if !compiled(conv) {
        return;
    }
    let frames = BUFFER_LEN;
    let input = input(channel_count, 200.0, 33.333333333);
    let mut output = vec![0f32; frames * channel_count];
    let ratio = 0.95;
    let mut current_frame = 0;
    // `test_callback_func`: BLOCK_LEN frames at a time.
    let callback = move |v: &mut Vec<f32>| {
        let n = BLOCK_LEN.min(frames - current_frame);
        v.extend_from_slice(
            &input[current_frame * channel_count..(current_frame + n) * channel_count],
        );
        current_frame += n;
    };
    let mut state = CallbackResampler::new(callback, conv, channel_count).unwrap();
    let mut read_total = 0;
    while read_total < frames {
        let read_count = state
            .read(&mut output[read_total * channel_count..], ratio)
            .unwrap();
        if read_count == 0 {
            break;
        }
        read_total += read_count;
    }
    assert!(
        (read_total as f64 - ratio * frames as f64).abs() <= 2.0,
        "bad output data length {read_total}"
    );
    check_snr("callback", conv, &output, channel_count, target_snr);
}
