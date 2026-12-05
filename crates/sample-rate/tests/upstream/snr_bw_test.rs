//! `snr_bw_test.c`: each converter's SNR and output peak on sines at several ratios, and its
//! -3 dB bandwidth bracketed.

use crate::util::{calculate_snr, compiled, gen_windowed_sines};
use sample_rate::{ConverterType, Resampler, convert_into};

const BUFFER_LEN: usize = 50000;
const MAX_SPEC_LEN: usize = 1 << 15;

/// `SINGLE_TEST`: frequencies, ratio, expected pass-band peaks, minimum SNR, output peak.
type SingleTest = (&'static [f64], f64, usize, f64, f64);

/// `snr_test_data`: per converter its tests and whether it gets the bandwidth test.
fn snr_test_data() -> Vec<(ConverterType, Vec<SingleTest>, bool)> {
    use ConverterType::*;
    const F1: &[f64] = &[0.01111111111];
    vec![
        (
            ZeroOrderHold,
            vec![
                (F1, 3.0, 1, 28.0, 1.0),
                (F1, 0.6, 1, 36.0, 1.0),
                (F1, 0.3, 1, 36.0, 1.0),
                (F1, 1.0, 1, 150.0, 1.0),
                (F1, 1.001, 1, 38.0, 1.0),
                (&[0.011111, 0.324], 1.9999, 2, 14.0, 1.0),
                (&[0.012345, 0.457], 0.456789, 1, 12.0, 1.0),
                (&[0.3511111111], 1.33, 1, 10.0, 1.0),
            ],
            false,
        ),
        (
            Linear,
            vec![
                (F1, 3.0, 1, 73.0, 1.0),
                (F1, 0.6, 1, 73.0, 1.0),
                (F1, 0.3, 1, 73.0, 1.0),
                (F1, 1.0, 1, 150.0, 1.0),
                (F1, 1.001, 1, 77.0, 1.0),
                (&[0.011111, 0.324], 1.9999, 2, 15.0, 0.94),
                (&[0.012345, 0.457], 0.456789, 1, 25.0, 0.96),
                (&[0.3511111111], 1.33, 1, 22.0, 0.99),
            ],
            false,
        ),
        (
            SincFastest,
            vec![
                (F1, 3.0, 1, 100.0, 1.0),
                (F1, 0.6, 1, 99.0, 1.0),
                (F1, 0.3, 1, 100.0, 1.0),
                (F1, 1.0, 1, 150.0, 1.0),
                (F1, 1.001, 1, 100.0, 1.0),
                (&[0.011111, 0.324], 1.9999, 2, 97.0, 1.0),
                (&[0.012345, 0.457], 0.456789, 1, 100.0, 0.5),
                (&[0.011111, 0.45], 0.6, 1, 97.0, 0.5),
                (&[0.3511111111], 1.33, 1, 97.0, 1.0),
            ],
            true,
        ),
        (
            SincMediumQuality,
            vec![
                (F1, 3.0, 1, 145.0, 1.0),
                (F1, 0.6, 1, 132.0, 1.0),
                (F1, 0.3, 1, 138.0, 1.0),
                (F1, 1.0, 1, 157.0, 1.0),
                (F1, 1.001, 1, 148.0, 1.0),
                (&[0.011111, 0.324], 1.9999, 2, 127.0, 1.0),
                (&[0.012345, 0.457], 0.456789, 1, 123.0, 0.5),
                (&[0.011111, 0.45], 0.6, 1, 126.0, 0.5),
                (&[0.43111111111], 1.33, 1, 121.0, 1.0),
            ],
            true,
        ),
        (
            SincBestQuality,
            vec![
                (F1, 3.0, 1, 147.0, 1.0),
                (F1, 0.6, 1, 147.0, 1.0),
                (F1, 0.3, 1, 148.0, 1.0),
                (F1, 1.0, 1, 155.0, 1.0),
                (F1, 1.001, 1, 148.0, 1.0),
                (&[0.011111, 0.324], 1.9999, 2, 146.0, 1.0),
                (&[0.012345, 0.457], 0.456789, 1, 147.0, 0.5),
                (&[0.011111, 0.45], 0.6, 1, 144.0, 0.5),
                (&[0.43111111111], 1.33, 1, 145.0, 1.0),
            ],
            true,
        ),
    ]
}

#[test]
fn snr_bw() {
    for (conv, tests, do_bandwidth_test) in snr_test_data() {
        if !compiled(conv) {
            continue;
        }
        for (number, t) in tests.iter().enumerate() {
            snr_test(t, number, conv);
        }
        if do_bandwidth_test {
            bandwidth_test(conv);
        }
    }
}

fn snr_test(
    &(freqs, src_ratio, pass_band_peaks, min_snr, peak_value): &SingleTest,
    number: usize,
    converter: ConverterType,
) {
    let mut data = vec![0f32; BUFFER_LEN + 1];
    let mut output = vec![0f32; MAX_SPEC_LEN];
    // Set up the output array.
    let (input_len, output_len) = if src_ratio >= 1.0 {
        let i = ((MAX_SPEC_LEN as f64 / src_ratio).ceil() as usize).min(BUFFER_LEN);
        (i, MAX_SPEC_LEN)
    } else {
        let mut o = (BUFFER_LEN as f64 * src_ratio).ceil() as usize;
        o &= !0 << 4;
        o = o.min(MAX_SPEC_LEN);
        ((o as f64 / src_ratio).ceil() as usize, o)
    };
    // Generate input data array.
    gen_windowed_sines(freqs, 1.0, &mut data[..input_len]);
    let mut state = Resampler::new(converter, 1).unwrap();
    let d = state
        .process(
            &data[..input_len],
            &mut output[..output_len],
            src_ratio,
            true,
        )
        .unwrap();
    let ctx = format!("{converter:?} test {number}");
    assert!(
        d.output_frames_gen.abs_diff(output_len) <= 4,
        "{ctx}: output data length should be {output_len}"
    );
    // Check output peak.
    let output_peak = find_peak(&output[..d.output_frames_gen]);
    assert!(
        (output_peak - peak_value).abs() <= 0.01,
        "{ctx}: output peak ({output_peak:6.4}) should be {peak_value:6.4}"
    );
    // Calculate signal-to-noise ratio.
    let snr = calculate_snr(&output[..d.output_frames_gen], pass_band_peaks);
    assert!(snr >= 0.0, "{ctx}: calculate_snr failed");
    assert!(
        snr >= min_snr,
        "{ctx}: SNR ({snr:5.2}) should be > {min_snr:6.2} dB"
    );
}

fn find_peak(data: &[f32]) -> f64 {
    data.iter().fold(0.0, |p, &x| {
        if f64::from(x).abs() > p {
            f64::from(x).abs()
        } else {
            p
        }
    })
}

fn find_attenuation(freq: f64, converter: ConverterType) -> f64 {
    let mut input = vec![0f32; BUFFER_LEN];
    let mut output = vec![0f32; 2 * BUFFER_LEN];
    gen_windowed_sines(&[freq], 1.0, &mut input);
    let _ = convert_into(&input, &mut output, 1.999, converter, 1).unwrap();
    let output_peak = find_peak(&output);
    20.0 * (1.0 / output_peak).log10()
}

fn bandwidth_test(converter: ConverterType) -> f64 {
    let (mut f1, mut f2) = (0.35, 0.495);
    let mut a1 = find_attenuation(f1, converter);
    let mut a2 = find_attenuation(f2, converter);
    assert!(
        a1 <= 3.0 && a2 >= 3.0,
        "{converter:?}: cannot bracket 3dB point."
    );
    while a2 - a1 > 1.0 {
        let freq = f1 + 0.5 * (f2 - f1);
        let atten = find_attenuation(freq, converter);
        if atten < 3.0 {
            f1 = freq;
            a1 = atten;
        } else {
            f2 = freq;
            a2 = atten;
        }
    }
    let freq = f1 + (3.0 - a1) * (f2 - f1) / (a2 - a1);
    200.0 * freq
}
