//! `util.c` and `calc_snr.c`.

use rustfft::{FftPlanner, num_complex::Complex};
use std::f64::consts::PI;

/// `gen_windowed_sines`: the sum of `freqs` (cycles per sample, each in (0, 0.5)) at
/// amplitude `max / freqs.len()`, Hann-windowed.
pub fn gen_windowed_sines(freqs: &[f64], max: f64, output: &mut [f32]) {
    let n = output.len();
    let amplitude = max / freqs.len() as f64;
    output.fill(0.0);
    for &f in freqs {
        let phase = 0.9 * PI / freqs.len() as f64;
        assert!(
            f > 0.0 && f < 0.5,
            "freq {f} is out of range. Should be < 0.5."
        );
        for (k, o) in output.iter_mut().enumerate() {
            *o = (f64::from(*o) + amplitude * (f * (2 * k) as f64 * PI + phase).sin()) as f32;
        }
    }
    // Apply Hanning Window.
    for (k, o) in output.iter_mut().enumerate() {
        *o = (f64::from(*o) * (0.5 - 0.5 * ((2 * k) as f64 * PI / (n - 1) as f64).cos())) as f32;
    }
}

/// `interleave_data`: channel-major `input` to frame-major `output`.
pub fn interleave_data(input: &[f32], output: &mut [f32], frames: usize, channels: usize) {
    for fr in 0..frames {
        for ch in 0..channels {
            output[ch + channels * fr] = input[fr + frames * ch];
        }
    }
}

/// `deinterleave_data`.
pub fn deinterleave_data(input: &[f32], output: &mut [f32], frames: usize, channels: usize) {
    for ch in 0..channels {
        for fr in 0..frames {
            output[fr + frames * ch] = input[ch + channels * fr];
        }
    }
}

/// `MAX_SPEC_LEN`, `MAX_PEAKS`.
const MAX_SPEC_LEN: usize = 1 << 18;
const MAX_PEAKS: usize = 10;

/// `calculate_snr`: the signal-to-noise ratio (dB) of `data`, a sum of `expected_peaks`
/// sines; -1 when fewer peaks are found.
pub fn calculate_snr(data: &[f32], expected_peaks: usize) -> f64 {
    assert!(data.len() <= MAX_SPEC_LEN, "data length too large.");
    let mut datacopy: Vec<f64> = data.iter().map(|&x| f64::from(x)).collect();
    // Pad the data just a little to speed up the FFT.
    while datacopy.len() & 0x1F != 0 && datacopy.len() < MAX_SPEC_LEN {
        datacopy.push(0.0);
    }
    let len = datacopy.len();
    let mut magnitude = log_mag_spectrum(&datacopy);
    smooth_mag_spectrum(&mut magnitude[..len / 2]);
    find_snr(&magnitude, expected_peaks)
}

#[derive(Clone, Copy, Default)]
struct PeakData {
    peak: f64,
    index: usize,
}

/// `smooth_mag_spectrum`: wipes out the troughs between adjacent peaks (the side lobes of
/// the windowed FFT), keeping noise and aliasing peaks.
fn smooth_mag_spectrum(mag: &mut [f64]) {
    let len = mag.len();
    let mut peaks = [PeakData::default(); 2];
    // Find first peak.
    for k in 1..len.saturating_sub(1) {
        if mag[k - 1] < mag[k] && mag[k] >= mag[k + 1] {
            peaks[0] = PeakData {
                peak: mag[k],
                index: k,
            };
            break;
        }
    }
    // Find subsequent peaks ans smooth between peaks.
    for k in peaks[0].index + 1..len.saturating_sub(1) {
        if mag[k - 1] < mag[k] && mag[k] >= mag[k + 1] {
            peaks[1] = PeakData {
                peak: mag[k],
                index: k,
            };
            if peaks[1].peak > peaks[0].peak {
                linear_smooth(mag, peaks[1], peaks[0]);
            } else {
                linear_smooth(mag, peaks[0], peaks[1]);
            }
            peaks[0] = peaks[1];
        }
    }
}

/// `linear_smooth`.
fn linear_smooth(mag: &mut [f64], larger: PeakData, smaller: PeakData) {
    if smaller.index < larger.index {
        for k in smaller.index + 1..larger.index {
            if mag[k] < mag[k - 1] {
                mag[k] = 0.999 * mag[k - 1];
            }
        }
    } else {
        for k in (larger.index..smaller.index).rev() {
            if mag[k] < mag[k + 1] {
                mag[k] = 0.999 * mag[k + 1];
            }
        }
    }
}

/// `find_snr`.
fn find_snr(magnitude: &[f64], expected_peaks: usize) -> f64 {
    let len = magnitude.len();
    let mut peaks: Vec<PeakData> = Vec::new();
    // Find the MAX_PEAKS largest peaks (qsort by descending peak).
    let sort = |p: &mut Vec<PeakData>| p.sort_by(|a, b| b.peak.total_cmp(&a.peak));
    for k in 1..len - 1 {
        if magnitude[k - 1] < magnitude[k] && magnitude[k] >= magnitude[k + 1] {
            if peaks.len() < MAX_PEAKS {
                peaks.push(PeakData {
                    peak: magnitude[k],
                    index: k,
                });
                sort(&mut peaks);
            } else if magnitude[k] > peaks[MAX_PEAKS - 1].peak {
                peaks[MAX_PEAKS - 1] = PeakData {
                    peak: magnitude[k],
                    index: k,
                };
                sort(&mut peaks);
            }
        }
    }
    if peaks.len() < expected_peaks {
        eprintln!(
            "bad peak_count ({}), expected {expected_peaks}.",
            peaks.len()
        );
        return -1.0;
    }
    let snr = peaks[0].peak;
    for p in &peaks[1..] {
        if (snr - p.peak).abs() > 10.0 {
            return p.peak.abs();
        }
    }
    snr
}

/// `log_mag_spectrum`: the DFT magnitude of `input` relative to its maximum, in dB (-200
/// below 1e-15), bins `0..len/2`, the rest and DC zero (as FFTW's R2HC halfcomplex output).
fn log_mag_spectrum(input: &[f64]) -> Vec<f64> {
    let len = input.len();
    let mut buf: Vec<Complex<f64>> = input.iter().map(|&x| Complex::new(x, 0.0)).collect();
    FftPlanner::new().plan_fft_forward(len).process(&mut buf);
    let mut magnitude = vec![0.0; len];
    let mut maxval = 0.0f64;
    for k in 1..len / 2 {
        magnitude[k] = buf[k].norm();
        maxval = if maxval < magnitude[k] {
            magnitude[k]
        } else {
            maxval
        };
    }
    // Don't care about DC component. Make it zero.
    magnitude[0] = 0.0;
    for m in &mut magnitude {
        *m /= maxval;
        *m = if *m < 1e-15 { -200.0 } else { 20.0 * m.log10() };
    }
    magnitude
}

/// Whether `conv` is compiled in (a sinc converter is a feature: `new` refuses it without): the
/// tests skip the others.
pub fn compiled(conv: sample_rate::ConverterType) -> bool {
    sample_rate::Resampler::new(conv, 1).is_ok()
}
