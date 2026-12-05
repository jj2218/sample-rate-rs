//! `termination_test.c`: the output length at the end of the input, one buffer and streamed.

use crate::util::compiled;
use sample_rate::{ConverterType, Resampler, convert_into};

const SHORT_BUFFER_LEN: usize = 2048;
const LONG_BUFFER_LEN: usize = (1 << 16) - 20;

const CONVERTERS: [ConverterType; 3] = [
    ConverterType::ZeroOrderHold,
    ConverterType::Linear,
    ConverterType::SincFastest,
];

/// The C's `main`, in its order: `next_block_length`'s index carries from test to test.
#[test]
fn termination() {
    let src_ratios = [
        0.999900, 1.000100, 0.789012, 1.200000, 0.333333, 3.100000, 0.125000, 8.000000, 0.099900,
        9.990000, 0.100000, 10.00000,
    ];
    let mut block = BlockLengths(0);
    for conv in CONVERTERS {
        for &ratio in &src_ratios {
            init_term_test(conv, ratio);
        }
        for &ratio in &src_ratios {
            stream_test(conv, ratio, &mut block);
        }
    }
    simple_test(ConverterType::SincFastest);
}

fn simple_test(converter: ConverterType) {
    if !compiled(converter) {
        return;
    }
    const ILEN: usize = 199030;
    const OLEN: usize = 1000;
    let input = vec![0f32; ILEN];
    let mut out = vec![0f32; OLEN];
    let ratio = (1.0 * OLEN as f64) / ILEN as f64;
    let _ = convert_into(&input, &mut out, ratio, converter, 1).unwrap();
}

fn init_term_test(converter: ConverterType, src_ratio: f64) {
    if !compiled(converter) {
        return;
    }
    let input = [1.0f32; SHORT_BUFFER_LEN];
    let mut output = [0f32; SHORT_BUFFER_LEN];
    let mut input_len = if src_ratio >= 1.0 {
        (SHORT_BUFFER_LEN as f64 / src_ratio).floor() as usize
    } else {
        SHORT_BUFFER_LEN
    };
    input_len -= 10;
    let d = convert_into(&input[..input_len], &mut output, src_ratio, converter, 1).unwrap();
    let terminate = if src_ratio >= 1.0 {
        1.0
    } else {
        (1.0 / src_ratio).ceil()
    };
    assert!(
        (src_ratio * input_len as f64 - d.output_frames_gen as f64).abs() <= terminate,
        "{converter:?} ratio {src_ratio}: bad output frame count {}",
        d.output_frames_gen
    );
    assert!(
        d.input_frames_used.abs_diff(input_len) <= 1,
        "input_frames_used"
    );
    assert!(
        output[0].abs() >= 0.1,
        "First output sample is bad: {}",
        output[0]
    );
}

/// `next_block_length`.
struct BlockLengths(usize);

impl BlockLengths {
    fn next(&mut self) -> usize {
        // Should be an odd length.
        const BLOCK_LENGTHS: [usize; 9] = [5, 400, 10, 300, 20, 200, 50, 100, 70];
        self.0 = (self.0 + 1) % BLOCK_LENGTHS.len();
        BLOCK_LENGTHS[self.0]
    }
}

fn stream_test(converter: ConverterType, src_ratio: f64, block: &mut BlockLengths) {
    if !compiled(converter) {
        return;
    }
    let input: Vec<f32> = (0..LONG_BUFFER_LEN).map(|k| k as f32).collect();
    let mut output = vec![0f32; LONG_BUFFER_LEN];
    let (mut input_len, output_len) = if src_ratio >= 1.0 {
        (
            (LONG_BUFFER_LEN as f64 / src_ratio).floor() as usize,
            LONG_BUFFER_LEN,
        )
    } else {
        (
            LONG_BUFFER_LEN,
            (LONG_BUFFER_LEN as f64 * src_ratio).floor() as usize,
        )
    };
    input_len -= 20;
    let mut state = Resampler::new(converter, 1).unwrap();
    let terminate = 1
        + (if src_ratio >= 1.0 {
            src_ratio
        } else {
            1.0 / src_ratio
        })
        .ceil() as usize;
    let (mut current_in, mut current_out) = (0, 0);
    loop {
        let input_frames = block.next().min(input_len - current_in);
        let end_of_input = current_in >= input_len;
        let d = state
            .process(
                &input[current_in..current_in + input_frames],
                &mut output[current_out..],
                src_ratio,
                end_of_input,
            )
            .unwrap();
        if end_of_input && d.output_frames_gen == 0 {
            break;
        }
        assert!(
            d.input_frames_used <= input_frames,
            "input_frames_used > input_frames"
        );
        current_in += d.input_frames_used;
        current_out += d.output_frames_gen;
        assert!(
            current_in <= input_len + terminate,
            "current_in {current_in} > {input_len} + {terminate}"
        );
        assert!(
            current_out <= output_len,
            "current_out {current_out} > output_len {output_len}"
        );
    }
    assert!(
        (current_out as f64 - src_ratio * input_len as f64).abs() <= terminate as f64,
        "{converter:?} ratio {src_ratio}: bad output data length {current_out}"
    );
    assert_eq!(current_in, input_len, "unused input");
}
