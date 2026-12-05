//! `float_short_test.c`: the PCM conversions clip and round-trip.

use sample_rate::{float_to_int, float_to_short, int_to_float, short_to_float};

const BUFFER_LEN: usize = 10000;

#[test]
fn float_to_short_test() {
    let fpos = [
        0.95f32,
        0.99,
        1.0,
        1.01,
        1.1,
        2.0,
        11.1,
        111.1,
        2222.2,
        33333.3,
        // Some "almost 1" as corner cases.
        (32767.0 / 32768.0) as f32,
        ((32767.0 + 0.4) / 32768.0) as f32,
        ((32767. + 0.5) / 32768.0) as f32,
        ((32767.0 + 0.6) / 32768.0) as f32,
        ((32767.0 + 0.9) / 32768.0) as f32,
    ];
    let fneg = fpos.map(|x| -x);
    let mut out = [0i16; 15];
    float_to_short(&fpos, &mut out);
    for (k, &o) in out.iter().enumerate() {
        assert!(o >= 30000, "out [{k}] == {o}");
    }
    float_to_short(&fneg, &mut out);
    for (k, &o) in out.iter().enumerate() {
        assert!(o <= -30000, "out [{k}] == {o}");
    }
}

#[test]
fn short_to_float_test() {
    let input: Vec<i16> = (0..BUFFER_LEN as i32)
        .map(|k| ((k * 0x8000) / BUFFER_LEN as i32) as i16)
        .collect();
    let mut temp = vec![0f32; BUFFER_LEN];
    let mut output = vec![0i16; BUFFER_LEN];
    short_to_float(&input, &mut temp);
    float_to_short(&temp, &mut output);
    assert_eq!(input, output);
}

#[test]
fn float_to_int_test() {
    let fpos = [
        0.95f32, 0.99, 1.0, 1.01, 1.1, 2.0, 11.1, 111.1, 2222.2, 33333.3,
    ];
    let fneg = fpos.map(|x| -x);
    let mut out = [0i32; 10];
    float_to_int(&fpos, &mut out);
    for (k, &o) in out.iter().enumerate() {
        assert!(o >= 30000 * 0x10000, "out [{k}] == {o}");
    }
    float_to_int(&fneg, &mut out);
    for (k, &o) in out.iter().enumerate() {
        assert!(o <= -30000 * 0x1000, "out [{k}] == {o}");
    }
}

/// The C's `input [k] = (k * 0x80000000) / ARRAY_LEN (input)` is unsigned arithmetic
/// (0x80000000 is an `unsigned int`): it wraps to 0 or 2^31 / 10000; kept as written.
#[test]
fn int_to_float_test() {
    let input: Vec<i32> = (0..BUFFER_LEN as u32)
        .map(|k| (k.wrapping_mul(0x8000_0000) / BUFFER_LEN as u32) as i32)
        .collect();
    let mut temp = vec![0f32; BUFFER_LEN];
    let mut output = vec![0i32; BUFFER_LEN];
    int_to_float(&input, &mut temp);
    float_to_int(&temp, &mut output);
    assert_eq!(input, output);
}
