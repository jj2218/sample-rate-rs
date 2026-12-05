//! `clone_test.c`: a clone continues exactly as its original. (The C compares one sample per
//! channel, its index not depending on the frame; here every sample.)

use crate::util::{compiled, gen_windowed_sines, interleave_data};
use sample_rate::{ConverterType, Resampler};

const BUFFER_LEN: usize = 1 << 16;
const NUM_CHANNELS: usize = 2;
const FRAMES_PER_PASS: usize = BUFFER_LEN >> 1;

#[test]
fn clone_test() {
    for conv in [
        ConverterType::ZeroOrderHold,
        ConverterType::Linear,
        ConverterType::SincFastest,
    ] {
        if !compiled(conv) {
            continue;
        }
        let mut input_serial = vec![0f32; BUFFER_LEN * NUM_CHANNELS];
        let mut input_interleaved = vec![0f32; BUFFER_LEN * NUM_CHANNELS];
        let mut output = vec![0f32; BUFFER_LEN * NUM_CHANNELS];
        let mut output_cloned = vec![0f32; BUFFER_LEN * NUM_CHANNELS];
        // Fill input buffer with an n-channel interleaved sine wave.
        let sine_freq = 0.0111;
        gen_windowed_sines(&[sine_freq], 1.0, &mut input_serial[..BUFFER_LEN]);
        gen_windowed_sines(&[sine_freq], 1.0, &mut input_serial[BUFFER_LEN..]);
        interleave_data(
            &input_serial,
            &mut input_interleaved,
            BUFFER_LEN,
            NUM_CHANNELS,
        );

        let mut state = Resampler::new(conv, NUM_CHANNELS).unwrap();
        // Initial pass using the first half of the buffer, so the state is non-trivial.
        let pass = FRAMES_PER_PASS * NUM_CHANNELS;
        let _ = state
            .process(&input_interleaved[..pass], &mut output[..pass], 1.1, false)
            .unwrap();
        let mut cloned = state.clone();
        // Process the second half of the buffer with both handles (the C's data_in moves by
        // FRAMES_PER_PASS samples).
        let input = &input_interleaved[FRAMES_PER_PASS..FRAMES_PER_PASS + pass];
        let a = state
            .process(input, &mut output[..pass], 1.1, false)
            .unwrap();
        let b = cloned
            .process(input, &mut output_cloned[..pass], 1.1, false)
            .unwrap();
        assert_eq!(a, b, "{conv:?}: the clone's frame counts differ");
        let n = a.output_frames_gen * NUM_CHANNELS;
        assert_eq!(
            output[..n],
            output_cloned[..n],
            "{conv:?}: cloned data differs"
        );
    }
}
