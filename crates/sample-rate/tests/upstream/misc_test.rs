//! `misc_test.c`: names, errors, the ratio range, empty input, the channel count.

use crate::util::compiled;
use sample_rate::{ConverterType, Error, Resampler, is_valid_ratio};

#[test]
fn name_test() {
    let mut k = 0;
    while let Some(c) = ConverterType::from_index(k) {
        assert!(!c.name().is_empty() && !c.description().is_empty());
        k += 1;
    }
    assert_eq!(k, 5);
}

/// The C walks `src_strerror` up to its placeholder, failing on a missing text; here every
/// error has one.
#[test]
fn error_test() {
    for e in [
        Error::BadSrcRatio,
        Error::ConverterNotCompiled(ConverterType::SincBestQuality),
        Error::UnknownConverter(5),
        Error::BadChannelCount {
            channels: 0,
            max: 128,
        },
        Error::BadChannelCount {
            channels: 129,
            max: 128,
        },
        Error::PartialFrame {
            samples: 3,
            channels: 2,
        },
        Error::Ended,
        Error::SincPrepareDataBadLen,
        Error::BadInternalState,
    ] {
        assert!(!e.to_string().is_empty(), "{e:?}");
    }
}

#[test]
fn src_ratio_test() {
    for (ratio, should_pass) in [
        (1.0 / 256.1, false),
        (1.0 / 256.0, true),
        (1.0, true),
        (256.0, true),
        (256.1, false),
        (-1.0, false),
    ] {
        assert_eq!(is_valid_ratio(ratio), should_pass, "SRC ratio {ratio}");
    }
}

#[test]
fn zero_input_test() {
    for conv in [
        ConverterType::ZeroOrderHold,
        ConverterType::Linear,
        ConverterType::SincFastest,
    ] {
        if !compiled(conv) {
            continue;
        }
        let mut state = Resampler::new(conv, 1).unwrap();
        let mut out = [0f32; 100];
        let _ = state.process(&[], &mut out, 1.0, false).unwrap();
    }
}

#[test]
fn get_channels_test() {
    for conv in [
        ConverterType::ZeroOrderHold,
        ConverterType::Linear,
        ConverterType::SincFastest,
    ] {
        if !compiled(conv) {
            continue;
        }
        for channels_in in 1..=8 {
            assert_eq!(
                Resampler::new(conv, channels_in).unwrap().channels(),
                channels_in
            );
        }
    }
}
