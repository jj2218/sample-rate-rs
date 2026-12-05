//! `downsample_test.c`: 1000 frames at ratio 1/255 into 10.

use crate::util::compiled;
use sample_rate::{ConverterType, convert_into};

#[test]
fn downsample_test() {
    for conv in [
        ConverterType::ZeroOrderHold,
        ConverterType::Linear,
        ConverterType::SincFastest,
        ConverterType::SincMediumQuality,
        ConverterType::SincBestQuality,
    ] {
        if !compiled(conv) {
            continue;
        }
        let input = [0f32; 1000];
        let mut out = [0f32; 10];
        let _ = convert_into(&input, &mut out, 1.0 / 255.0, conv, 1).unwrap();
    }
}
