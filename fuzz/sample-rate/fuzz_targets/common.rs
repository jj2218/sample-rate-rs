//! Shared by both targets: a byte reader and the sample pool.

/// Reads bytes, 0 once exhausted.
pub struct Bytes<'a>(pub &'a [u8]);

impl Bytes<'_> {
    pub fn u8(&mut self) -> u8 {
        match self.0 {
            [b, rest @ ..] => {
                self.0 = rest;
                *b
            }
            [] => 0,
        }
    }
    pub fn u16(&mut self) -> u16 {
        u16::from_le_bytes([self.u8(), self.u8()])
    }
    pub fn u64(&mut self) -> u64 {
        u64::from(self.u16())
            | u64::from(self.u16()) << 16
            | u64::from(self.u16()) << 32
            | u64::from(self.u16()) << 48
    }
    pub fn done(&self) -> bool {
        self.0.is_empty()
    }
}

pub const SPECIAL: [f32; 12] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::MAX,
    f32::MIN,
    1e-45,
    -1e-45,
    f32::MIN_POSITIVE,
    -0.0,
    1.0,
    -1.0,
    1e30,
];

/// Samples from 3-byte groups: 16-bit PCM, a special value, a raw bit pattern (any exponent:
/// NaN, inf, subnormal), or quiet PCM. A sine when there are none.
pub fn pool(b: &[u8]) -> Vec<f32> {
    let mut v: Vec<f32> = b
        .as_chunks::<3>()
        .0
        .iter()
        .map(|g| {
            let x = i16::from_le_bytes([g[1], g[2]]);
            match g[0] % 8 {
                0 => SPECIAL[x as u16 as usize % SPECIAL.len()],
                1 => f32::from_bits(u32::from(x as u16) << 16 | u32::from(g[0])),
                2 => f32::from(x) / 32768.0 / 1000.0,
                _ => f32::from(x) / 32768.0,
            }
        })
        .collect();
    if v.is_empty() {
        v = (0..997).map(|i| (i as f32 * 0.37).sin() * 0.7).collect();
    }
    v
}

/// Frames for a call: mostly 0..=8, sometimes up to ~3.5k.
pub fn frames(b: &mut Bytes) -> usize {
    let x = b.u8();
    if x < 200 {
        x as usize % 9
    } else {
        (x as usize - 200) * 64 + x as usize % 7
    }
}

/// A ratio: the extremes and just past them, common rates, log-uniform in range, invalid.
pub fn ratio(b: &mut Bytes, with_nan: bool) -> f64 {
    const T: [f64; 14] = [
        1.0 / 256.0,
        256.0,
        1.0,
        0.5,
        2.0,
        44100.0 / 48000.0,
        48000.0 / 44100.0,
        1.0 / 3.0,
        3.0,
        0.999_999_9,
        1.000_000_1,
        0.003_906_250_000_000_001,
        255.999_999_999,
        8000.0 / 96000.0,
    ];
    const BAD: [f64; 10] = [
        0.0,
        -0.0,
        -1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        5e-324,
        300.0,
        1.0 / 300.0,
        256.000_000_000_1,
        0.003_906_249_999,
    ];
    let k = b.u8();
    match k % 16 {
        0..=6 => T[b.u8() as usize % T.len()],
        7..=12 => 2f64
            .powf((f64::from(b.u16()) / 65535.0) * 16.0 - 8.0)
            .clamp(1.0 / 256.0, 256.0),
        13 => BAD[b.u8() as usize % BAD.len()],
        14 if with_nan => f64::from_bits(b.u64()),
        14 => f64::from_bits(b.u64())
            .abs()
            .clamp(0.0, 1000.0)
            .max(1e-3)
            .min(if k & 0x80 != 0 { 256.0 } else { 1000.0 }),
        _ => T[0] * (1.0 + f64::from(b.u8()) * 1e-3),
    }
}
