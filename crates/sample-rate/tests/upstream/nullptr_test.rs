//! `nullptr_test.c`: zero-length input and/or output (the C passes null pointers with them; a
//! slice is never null, so here they are empty).

use crate::util::compiled;
use sample_rate::{ConverterType, Resampler};

const BUFFER_LEN: usize = 1 << 16;

#[test]
fn nullptr_test() {
    for conv in [
        ConverterType::ZeroOrderHold,
        ConverterType::Linear,
        ConverterType::SincFastest,
    ] {
        if !compiled(conv) {
            continue;
        }
        let input = vec![0f32; BUFFER_LEN];
        let mut output = vec![0f32; BUFFER_LEN];
        let mut state = Resampler::new(conv, 1).unwrap();
        let _ = state.process(&input, &mut output, 1.1, false).unwrap();
        // Input is zero-length.
        let _ = state.process(&[], &mut output, 1.1, false).unwrap();
        // Output is zero-length.
        let _ = state.process(&input, &mut [], 1.1, false).unwrap();
        // Input and output are zero-length.
        let _ = state.process(&[], &mut [], 1.1, false).unwrap();
    }
}
