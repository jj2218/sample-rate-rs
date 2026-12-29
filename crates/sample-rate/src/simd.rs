//! Runtime CPU dispatch and the AVX2 sinc tap kernel: the only shipped module allowed to use
//! `unsafe` (the cfg(test) C oracle `vs_c` aside).
//!
//! Each sinc layout's process loop (`sinc::vari_process`) has a portable copy and an AVX2 copy
//! of the same source (`#[target_feature(enable = "avx2")]`), picked per call from
//! `is_x86_feature_detected!` (std caches the answer). Two vector tap kernels: [`Avx2`] (any
//! ratio) and [`Poly`] (ratio >= 1, the [`Polyphase`] table); both cover layouts 1, 2, 4 and 6,
//! while 8 channels and any count run the scalar loop in the AVX2 copy. Each computes four
//! taps' products per vector, exactly as the C computes each (the
//! f32 coefficient difference, the f64 interpolation and product: separate multiplies and adds,
//! no FMA), and adds them to each half's sum one at a time in the C's order: the lanes hold the
//! independent sums (left, right; per channel), never parts of one. `--cfg portable` compiles
//! the dispatch out (`just test` runs both paths); the portable copy is the contract.
#![allow(unsafe_code)] // the approved scope: the #[target_feature] copies and the AVX2 kernel

use crate::sinc::{Filter, Portable, vari_process};
#[cfg(all(target_arch = "x86_64", not(portable)))]
use crate::sinc::{Kernel, Polyphase, SHIFT_BITS, fp_to_double};
use crate::{Common, Data, Error};

/// `sinc_mono_vari_process` … `sinc_multichan_vari_process`: [`crate::sinc::vari_process`],
/// one copy per common layout (1, 2, 4, 6, 8 channels; any other count), on the best
/// instruction set here.
pub(crate) fn sinc_vari_process(
    st: &mut Common,
    filter: &mut Filter,
    data: &mut Data<'_>,
) -> Result<(), Error> {
    match st.channels {
        1 => dispatch::<1>(st, filter, data),
        2 => dispatch::<2>(st, filter, data),
        4 => dispatch::<4>(st, filter, data),
        6 => dispatch::<6>(st, filter, data),
        8 => dispatch::<8>(st, filter, data),
        _ => dispatch::<0>(st, filter, data),
    }
}

/// [`crate::sinc::vari_process`] for `CH` channels (0: any count) on the best instruction set
/// here.
fn dispatch<const CH: usize>(
    st: &mut Common,
    filter: &mut Filter,
    data: &mut Data<'_>,
) -> Result<(), Error> {
    #[cfg(all(target_arch = "x86_64", not(portable)))]
    if let Some(k) = Avx2::detect() {
        #[target_feature(enable = "avx2")]
        fn avx2_copy<const CH: usize, K: Kernel>(
            st: &mut Common,
            filter: &mut Filter,
            data: &mut Data<'_>,
            k: K,
        ) -> Result<(), Error> {
            vari_process::<CH, K>(st, filter, data, k)
        }
        // Ratio >= 1 at both ends of the call (a ramp's lie between them): every increment is
        // the filter's whole one, the polyphase kernel's case (it checks, per frame).
        if CH != 0 && st.last_ratio >= 1.0 && data.src_ratio >= 1.0 {
            let k = Poly(k, Polyphase::of(filter));
            // SAFETY: `avx2_copy` only requires AVX2, which `Avx2::detect` just confirmed.
            return unsafe { avx2_copy::<CH, Poly>(st, filter, data, k) };
        }
        // SAFETY: as above.
        return unsafe { avx2_copy::<CH, Avx2>(st, filter, data, k) };
    }
    vari_process::<CH, Portable>(st, filter, data, Portable)
}

/// Builds `filter`'s [`Polyphase`] table where the AVX2 kernels will use it (a new converter:
/// `process` then never allocates).
pub(crate) fn prepare(_filter: &Filter) {
    #[cfg(all(target_arch = "x86_64", not(portable)))]
    if Avx2::detect().is_some() {
        Polyphase::of(_filter);
    }
}

/// Proof that this CPU has AVX2: only [`Avx2::detect`] makes one.
#[cfg(all(target_arch = "x86_64", not(portable)))]
#[derive(Clone, Copy)]
pub(crate) struct Avx2(());

#[cfg(all(target_arch = "x86_64", not(portable)))]
impl Avx2 {
    #[inline(always)]
    fn detect() -> Option<Self> {
        std::arch::is_x86_feature_detected!("avx2").then_some(Self(()))
    }
}

/// The AVX2 kernel: each tap's coefficient pair loaded from its filter index (any increment).
#[cfg(all(target_arch = "x86_64", not(portable)))]
impl Kernel for Avx2 {
    #[inline(always)]
    fn taps<const CH: usize>(
        self,
        coeffs: &[f32],
        lx: &[f32],
        rx: &[f32],
        m: usize,
        fl: i32,
        fr: i32,
        increment: i32,
        left: &mut [f64],
        right: &mut [f64],
    ) -> usize {
        let blocks = m / 4;
        // A shortcut (the kernels below do no block either): skips their setup.
        if blocks == 0 {
            return 0;
        }
        match CH {
            1 => {
                // SAFETY: `self` proves AVX2; `taps1` checks its own bounds.
                let (l, r) = unsafe {
                    avx2::taps1(coeffs, lx, rx, blocks, fl, fr, increment, left[0], right[0])
                };
                (left[0], right[0]) = (l, r);
            }
            2 => {
                let lr = [left[0], left[1], right[0], right[1]];
                // SAFETY: `self` proves AVX2; `taps2` checks its own bounds.
                let s = unsafe { avx2::taps2(coeffs, lx, rx, blocks, fl, fr, increment, lr) };
                (left[0], left[1], right[0], right[1]) = (s[0], s[1], s[2], s[3]);
            }
            4 | 6 => {
                // SAFETY: `self` proves AVX2; `taps_lanes` checks its own bounds.
                unsafe {
                    avx2::taps_lanes::<CH>(coeffs, lx, rx, blocks, fl, fr, increment, left, right);
                }
            }
            _ => return 0,
        }
        crate::hit(crate::Hit::Avx2Blocks);
        4 * blocks
    }
}

/// The polyphase kernel ([`Polyphase`]): a half's coefficients are consecutive floats, loaded
/// four at a time, one fraction per half. At an increment with a fraction it is the [`Avx2`]
/// kernel: unreachable from the dispatch (a ratio >= 1 at both ends of a call keeps every
/// increment whole; 24k random calls, no hit), kept as a safe fallback.
#[cfg(all(target_arch = "x86_64", not(portable)))]
#[derive(Clone, Copy)]
pub(crate) struct Poly(Avx2, &'static Polyphase);

#[cfg(all(target_arch = "x86_64", not(portable)))]
impl Kernel for Poly {
    #[inline(always)]
    fn taps<const CH: usize>(
        self,
        coeffs: &[f32],
        lx: &[f32],
        rx: &[f32],
        m: usize,
        fl: i32,
        fr: i32,
        increment: i32,
        left: &mut [f64],
        right: &mut [f64],
    ) -> usize {
        let Self(avx2, t) = self;
        let blocks = m / 4;
        // no kernel for other layouts (8 channels: the scalar loop): skip the table lookups
        if blocks == 0 || !matches!(CH, 1 | 2 | 4 | 6) {
            return 0;
        }
        if increment as usize != t.increment << SHIFT_BITS {
            return avx2.taps::<CH>(coeffs, lx, rx, m, fl, fr, increment, left, right);
        }
        let n = 4 * blocks;
        // the taps' coefficient pairs (`Polyphase::taps` checks they are the filter's) and each
        // half's fraction
        let (l, r) = (t.taps(fl, n), t.taps(fr, n));
        let (fl, fr) = ((l.0, l.1, fp_to_double(fl)), (r.0, r.1, fp_to_double(fr)));
        // SAFETY: `avx2` proves AVX2; the kernels check their own bounds.
        unsafe {
            match CH {
                1 => {
                    (left[0], right[0]) = avx2::poly1(fl, fr, lx, rx, blocks, left[0], right[0]);
                }
                2 => {
                    let lr = [left[0], left[1], right[0], right[1]];
                    let s = avx2::poly2(fl, fr, lx, rx, blocks, lr);
                    (left[0], left[1], right[0], right[1]) = (s[0], s[1], s[2], s[3]);
                }
                4 | 6 => avx2::poly_lanes::<CH>(fl, fr, lx, rx, blocks, left, right),
                _ => return 0,
            }
        }
        crate::hit(crate::Hit::PolyBlocks);
        n
    }
}

#[cfg(all(target_arch = "x86_64", not(portable)))]
mod avx2 {
    use std::arch::x86_64::*;

    // Safe unaligned loads and stores: the array is the vector's width.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn ld4(a: &[f32; 4]) -> __m128 {
        // SAFETY: 16 bytes.
        unsafe { _mm_loadu_ps(a.as_ptr()) }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    fn ld8(a: &[f32; 8]) -> __m256 {
        // SAFETY: 32 bytes.
        unsafe { _mm256_loadu_ps(a.as_ptr()) }
    }
    /// Two floats in the low half (`movq`).
    #[target_feature(enable = "avx2")]
    #[inline]
    fn ld2(a: &[f32; 2]) -> __m128 {
        // SAFETY: 8 bytes.
        _mm_castsi128_ps(unsafe { _mm_loadl_epi64(a.as_ptr().cast()) })
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    fn ld4d(a: &[f64; 4]) -> __m256d {
        // SAFETY: 32 bytes.
        unsafe { _mm256_loadu_pd(a.as_ptr()) }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    fn st4d(a: &mut [f64; 4], v: __m256d) {
        // SAFETY: 32 bytes.
        unsafe { _mm256_storeu_pd(a.as_mut_ptr(), v) }
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    fn st2d(a: &mut [f64; 2], v: __m128d) {
        // SAFETY: 16 bytes.
        unsafe { _mm_storeu_pd(a.as_mut_ptr(), v) }
    }

    /// The coefficient loads' bounds: `blocks` blocks of 4 taps per half fit `lx`/`rx` (`ch`
    /// samples per tap), and every tap's filter index lies in `[0, max(fl, fr)]` with its
    /// coefficient pair inside `coeffs`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn check(
        coeffs: &[f32],
        lx: &[f32],
        rx: &[f32],
        ch: usize,
        blocks: usize,
        fl: i32,
        fr: i32,
        increment: i32,
    ) {
        let last = (4 * blocks - 1) as i64 * i64::from(increment);
        assert!(
            increment > 0
                && 4 * blocks * ch <= lx.len().min(rx.len())
                && i64::from(fl) - last >= 0
                && i64::from(fr) - last >= 0
                && (fl.max(fr) >> crate::sinc::SHIFT_BITS) as usize + 1 < coeffs.len()
        );
    }

    #[cfg(test)]
    #[test]
    #[should_panic]
    fn check_rejects_a_last_tap_below_zero() {
        // 3 blocks, increment 300: the last tap's index is fl - 11 * 300 = -1.
        check(&[0.0; 4096], &[0.0; 12], &[0.0; 12], 1, 3, 3299, 4000, 300);
    }

    #[cfg(test)]
    #[test]
    #[should_panic]
    fn check_rejects_a_right_tap_below_zero() {
        check(&[0.0; 4096], &[0.0; 12], &[0.0; 12], 1, 3, 4000, 3299, 300);
    }

    #[cfg(test)]
    #[test]
    #[should_panic]
    fn check_rejects_a_pair_past_the_table() {
        // Index 3 of 4 coefficients: its pair would be coeffs[3], coeffs[4].
        check(
            &[0.0; 4],
            &[0.0; 12],
            &[0.0; 12],
            1,
            3,
            3 << 12,
            3 << 12,
            300,
        );
    }

    #[cfg(test)]
    #[test]
    fn check_accepts_the_last_valid_taps() {
        // The tests above, one step inside each bound.
        check(&[0.0; 4], &[0.0; 12], &[0.0; 12], 1, 3, 3300, 3300, 300);
        check(
            &[0.0; 5],
            &[0.0; 12],
            &[0.0; 12],
            1,
            3,
            3 << 12,
            3 << 12,
            300,
        );
    }

    /// Four taps' interpolated coefficients (`icoeff`), at filter indices `fi`: `coeffs[i] +
    /// fraction * (coeffs[i + 1] - coeffs[i])`, the difference in f32 as in the C.
    ///
    /// # Safety
    /// Every lane of `fi` is a valid filter index: `0 <= fi` and `(fi >> 12) + 1 < coeffs.len()`.
    #[target_feature(enable = "avx2")]
    #[inline]
    // SAFETY: (callers) the indices as in `# Safety`; `check` proves them for a block loop.
    unsafe fn icoeff4(coeffs: &[f32], fi: __m128i) -> __m256d {
        let idx = _mm_srai_epi32::<{ crate::sinc::SHIFT_BITS as i32 }>(fi);
        let pair = |k: i32| {
            let i = match k {
                0 => _mm_cvtsi128_si32(idx),
                1 => _mm_extract_epi32::<1>(idx),
                2 => _mm_extract_epi32::<2>(idx),
                _ => _mm_extract_epi32::<3>(idx),
            };
            // SAFETY: (caller) the 8-byte pair coeffs[i], coeffs[i + 1] is inside the slice.
            unsafe {
                coeffs
                    .as_ptr()
                    .add(i as usize)
                    .cast::<i64>()
                    .read_unaligned()
            }
        };
        let pairs = _mm256_setr_epi64x(pair(0), pair(1), pair(2), pair(3));
        let p = _mm256_permutevar8x32_ps(
            _mm256_castsi256_ps(pairs),
            _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7),
        );
        let (c0, c1) = (_mm256_castps256_ps128(p), _mm256_extractf128_ps::<1>(p));
        let frac = _mm_and_si128(fi, _mm_set1_epi32((1 << crate::sinc::SHIFT_BITS) - 1));
        let fraction = _mm256_mul_pd(
            _mm256_cvtepi32_pd(frac),
            _mm256_set1_pd(crate::sinc::INV_FP_ONE),
        );
        interpolate(c0, c1, fraction)
    }

    /// `c0 + fraction * (c1 - c0)` per lane, the difference in f32 (the C's `icoeff`).
    #[target_feature(enable = "avx2")]
    #[inline]
    fn interpolate(c0: __m128, c1: __m128, fraction: __m256d) -> __m256d {
        let d = _mm_sub_ps(c1, c0);
        _mm256_add_pd(
            _mm256_cvtps_pd(c0),
            _mm256_mul_pd(fraction, _mm256_cvtps_pd(d)),
        )
    }

    /// The gather source: each call the next four taps' coefficients from filter index `f` down
    /// by `increment` each.
    ///
    /// # Safety
    /// `check` holds for `coeffs`, `f` and `increment` over `blocks` blocks, and the returned
    /// closure is called at most `blocks` times.
    #[target_feature(enable = "avx2")]
    #[inline]
    // SAFETY: (callers) `check` as in `# Safety`.
    unsafe fn gather(coeffs: &[f32], f: i32, increment: i32) -> impl FnMut() -> __m256d {
        // no overflow: the increment is at most the filter's whole one (ratios below 1 scale it
        // down), best's `2381 << 12`; `check` alone bounds only `3 * increment` at one block
        let step = _mm_set1_epi32(4 * increment);
        let mut fi = _mm_sub_epi32(
            _mm_set1_epi32(f),
            _mm_setr_epi32(0, increment, 2 * increment, 3 * increment),
        );
        move || {
            // SAFETY: (caller) `check`: the indices of every block called lie in [0, f].
            let c = unsafe { icoeff4(coeffs, fi) };
            fi = _mm_sub_epi32(fi, step);
            c
        }
    }

    /// One half's polyphase rows (`Polyphase::taps`: `coeffs[i - k * increment]`, then
    /// `coeffs[i + 1 - k * increment]`, in tap order) and its fraction.
    pub(super) type Rows<'a> = (&'a [f32], &'a [f32], f64);

    /// The polyphase source: each call the next four taps' coefficients of `rows` (unchecked
    /// loads: a bounds check per row and block cost up to 14% instructions, best1).
    ///
    /// # Safety
    /// The returned closure is called at most `blocks = rows.0.len() / 4` times, and `rows.1`
    /// is as long as `rows.0`.
    #[target_feature(enable = "avx2")]
    #[inline]
    // SAFETY: (callers) the call count as in `# Safety`; `check_rows` proves the lengths.
    unsafe fn rows((c0, c1, fraction): Rows<'_>) -> impl FnMut() -> __m256d {
        let (fraction, mut at) = (_mm256_set1_pd(fraction), 0);
        move || {
            // SAFETY: (caller) floats `at .. at + 4` lie in both rows.
            let (c0, c1) = unsafe {
                (
                    _mm_loadu_ps(c0.as_ptr().add(at)),
                    _mm_loadu_ps(c1.as_ptr().add(at)),
                )
            };
            at += 4;
            interpolate(c0, c1, fraction)
        }
    }

    /// The bounds of the polyphase kernels: both halves' rows hold `blocks` blocks.
    #[inline(always)]
    fn check_rows(l: &Rows<'_>, r: &Rows<'_>, blocks: usize) {
        let n = 4 * blocks;
        assert!(l.0.len() == n && l.1.len() == n && r.0.len() == n && r.1.len() == n);
    }

    #[cfg(test)]
    #[test]
    #[should_panic]
    fn check_rows_rejects_a_short_row() {
        // 2 blocks: 8 floats per row; the right half's second row holds 7.
        let (full, short) = ([0.0f32; 8], [0.0f32; 7]);
        check_rows(&(&full, &full, 0.0), &(&full, &short, 0.0), 2);
    }

    /// Mono: `blocks` × 4 taps of both halves added to `left` and `right` (lanes of one register,
    /// one add per tap each), the coefficients from `cl` and `cr` (four taps per call). `lx`:
    /// the left taps' samples in tap order; `rx`: the right taps' in memory order (tap k at
    /// `rx[rx.len() - 1 - k]`).
    #[target_feature(enable = "avx2")]
    #[inline]
    fn sum1(
        mut cl: impl FnMut() -> __m256d,
        mut cr: impl FnMut() -> __m256d,
        lx: &[f32],
        rx: &[f32],
        blocks: usize,
        left: f64,
        right: f64,
    ) -> (f64, f64) {
        let mut lr = _mm_setr_pd(left, right);
        // the taps' samples per block, left from the start, right from the end
        let (xls, xrs) = (lx.as_chunks::<4>().0, rx.as_rchunks::<4>().1);
        assert!(blocks <= xls.len().min(xrs.len()));
        for (xl, xr) in xls.iter().zip(xrs.iter().rev()).take(blocks) {
            let (cl, cr) = (cl(), cr());
            let (xl, xr) = (ld4(xl), ld4(xr));
            let pl = _mm256_mul_pd(cl, _mm256_cvtps_pd(xl));
            let pr = _mm256_mul_pd(cr, _mm256_cvtps_pd(_mm_shuffle_ps::<0x1b>(xr, xr)));
            let (pl0, pl1) = (_mm256_castpd256_pd128(pl), _mm256_extractf128_pd::<1>(pl));
            let (pr0, pr1) = (_mm256_castpd256_pd128(pr), _mm256_extractf128_pd::<1>(pr));
            lr = _mm_add_pd(lr, _mm_unpacklo_pd(pl0, pr0));
            lr = _mm_add_pd(lr, _mm_unpackhi_pd(pl0, pr0));
            lr = _mm_add_pd(lr, _mm_unpacklo_pd(pl1, pr1));
            lr = _mm_add_pd(lr, _mm_unpackhi_pd(pl1, pr1));
        }
        let mut out = [0.0; 2];
        st2d(&mut out, lr);
        (out[0], out[1])
    }

    /// Stereo: as [`sum1`] with two samples per tap, the sums `[left 0, left 1, right 0,
    /// right 1]` in one register.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn sum2(
        mut cl: impl FnMut() -> __m256d,
        mut cr: impl FnMut() -> __m256d,
        lx: &[f32],
        rx: &[f32],
        blocks: usize,
        lr: [f64; 4],
    ) -> [f64; 4] {
        let mut acc = ld4d(&lr);
        // the taps' samples per block, left from the start, right from the end
        let (xls, xrs) = (lx.as_chunks::<8>().0, rx.as_rchunks::<8>().1);
        assert!(blocks <= xls.len().min(xrs.len()));
        for (xl, xr) in xls.iter().zip(xrs.iter().rev()).take(blocks) {
            let (cl, cr) = (cl(), cr());
            let (xl, xr) = (ld8(xl), ld8(xr));
            // Left: taps 0, 1 in the low half, 2, 3 in the high one, two channels each.
            let xl01 = _mm256_cvtps_pd(_mm256_castps256_ps128(xl));
            let xl23 = _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(xl));
            // Right, in memory order taps 3, 2 | 1, 0: swap each half's taps.
            let xr01 = _mm256_permute4x64_pd::<0b0100_1110>(_mm256_cvtps_pd(
                _mm256_extractf128_ps::<1>(xr),
            ));
            let xr23 =
                _mm256_permute4x64_pd::<0b0100_1110>(_mm256_cvtps_pd(_mm256_castps256_ps128(xr)));
            let pl01 = _mm256_mul_pd(_mm256_permute4x64_pd::<0b0101_0000>(cl), xl01);
            let pl23 = _mm256_mul_pd(_mm256_permute4x64_pd::<0b1111_1010>(cl), xl23);
            let pr01 = _mm256_mul_pd(_mm256_permute4x64_pd::<0b0101_0000>(cr), xr01);
            let pr23 = _mm256_mul_pd(_mm256_permute4x64_pd::<0b1111_1010>(cr), xr23);
            acc = _mm256_add_pd(acc, _mm256_permute2f128_pd::<0x20>(pl01, pr01));
            acc = _mm256_add_pd(acc, _mm256_permute2f128_pd::<0x31>(pl01, pr01));
            acc = _mm256_add_pd(acc, _mm256_permute2f128_pd::<0x20>(pl23, pr23));
            acc = _mm256_add_pd(acc, _mm256_permute2f128_pd::<0x31>(pl23, pr23));
        }
        let mut out = [0.0; 4];
        st4d(&mut out, acc);
        out
    }

    /// 4 or 6 channels (`CH`): one lane per channel (channels 4, 5 in a second register), each
    /// tap's coefficient broadcast to them; `left`, `right` the sums, `CH` each.
    #[target_feature(enable = "avx2")]
    #[inline]
    fn sum_lanes<const CH: usize>(
        mut cl: impl FnMut() -> __m256d,
        mut cr: impl FnMut() -> __m256d,
        lx: &[f32],
        rx: &[f32],
        blocks: usize,
        left: &mut [f64],
        right: &mut [f64],
    ) {
        assert!(CH == 4 || CH == 6);
        crate::hit(crate::Hit::LanesBlocks);
        let (left, right) = (&mut left[..CH], &mut right[..CH]);
        let (mut l03, mut r03) = (
            ld4d(left.first_chunk().unwrap()),
            ld4d(right.first_chunk().unwrap()),
        );
        let (mut l45, mut r45) = if CH == 6 {
            (
                _mm_setr_pd(left[4], left[5]),
                _mm_setr_pd(right[4], right[5]),
            )
        } else {
            (_mm_setzero_pd(), _mm_setzero_pd())
        };
        let nr = rx.len();
        for b in 0..blocks {
            let (cl4, cr4) = (cl(), cr());
            macro_rules! tap {
                ($k:literal, $imm:literal) => {{
                    let t = 4 * b + $k;
                    let (c, d) = (
                        _mm256_permute4x64_pd::<$imm>(cl4),
                        _mm256_permute4x64_pd::<$imm>(cr4),
                    );
                    let (x, y) = (
                        &lx[CH * t..CH * t + CH],
                        &rx[nr - CH * (t + 1)..nr - CH * t],
                    );
                    let (x03, y03) = (ld4(x.first_chunk().unwrap()), ld4(y.first_chunk().unwrap()));
                    l03 = _mm256_add_pd(l03, _mm256_mul_pd(c, _mm256_cvtps_pd(x03)));
                    r03 = _mm256_add_pd(r03, _mm256_mul_pd(d, _mm256_cvtps_pd(y03)));
                    if CH == 6 {
                        let (x45, y45) = (
                            _mm_cvtps_pd(ld2(x[4..].first_chunk().unwrap())),
                            _mm_cvtps_pd(ld2(y[4..].first_chunk().unwrap())),
                        );
                        l45 = _mm_add_pd(l45, _mm_mul_pd(_mm256_castpd256_pd128(c), x45));
                        r45 = _mm_add_pd(r45, _mm_mul_pd(_mm256_castpd256_pd128(d), y45));
                    }
                }};
            }
            tap!(0, 0x00);
            tap!(1, 0x55);
            tap!(2, 0xaa);
            tap!(3, 0xff);
        }
        st4d(left.first_chunk_mut().unwrap(), l03);
        st4d(right.first_chunk_mut().unwrap(), r03);
        if CH == 6 {
            st2d(left[4..].first_chunk_mut().unwrap(), l45);
            st2d(right[4..].first_chunk_mut().unwrap(), r45);
        }
    }

    /// Mono, the gather source: `blocks` × 4 taps of each half from filter indices `fl`, `fr`.
    #[target_feature(enable = "avx2")]
    // inlined into each kernel's per-frame loop (each entry has two callers, Poly's fallback the
    // second: out of line it was a call per frame, +3% instructions at ratio < 1)
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn taps1(
        coeffs: &[f32],
        lx: &[f32],
        rx: &[f32],
        blocks: usize,
        fl: i32,
        fr: i32,
        increment: i32,
        left: f64,
        right: f64,
    ) -> (f64, f64) {
        check(coeffs, lx, rx, 1, blocks, fl, fr, increment);
        // SAFETY: `check` over `blocks` blocks; `sum1` calls each source `blocks` times.
        let (cl, cr) = unsafe { (gather(coeffs, fl, increment), gather(coeffs, fr, increment)) };
        sum1(cl, cr, lx, rx, blocks, left, right)
    }

    /// Stereo, the gather source.
    #[target_feature(enable = "avx2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn taps2(
        coeffs: &[f32],
        lx: &[f32],
        rx: &[f32],
        blocks: usize,
        fl: i32,
        fr: i32,
        increment: i32,
        lr: [f64; 4],
    ) -> [f64; 4] {
        check(coeffs, lx, rx, 2, blocks, fl, fr, increment);
        // SAFETY: as in `taps1` (`sum2`).
        let (cl, cr) = unsafe { (gather(coeffs, fl, increment), gather(coeffs, fr, increment)) };
        sum2(cl, cr, lx, rx, blocks, lr)
    }

    /// 4 or 6 channels, the gather source.
    #[target_feature(enable = "avx2")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn taps_lanes<const CH: usize>(
        coeffs: &[f32],
        lx: &[f32],
        rx: &[f32],
        blocks: usize,
        fl: i32,
        fr: i32,
        increment: i32,
        left: &mut [f64],
        right: &mut [f64],
    ) {
        check(coeffs, lx, rx, CH, blocks, fl, fr, increment);
        // SAFETY: as in `taps1` (`sum_lanes`).
        let (cl, cr) = unsafe { (gather(coeffs, fl, increment), gather(coeffs, fr, increment)) };
        sum_lanes::<CH>(cl, cr, lx, rx, blocks, left, right);
    }

    /// Mono, the polyphase source (each half's rows `4 * blocks` long).
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) fn poly1(
        l: Rows<'_>,
        r: Rows<'_>,
        lx: &[f32],
        rx: &[f32],
        blocks: usize,
        left: f64,
        right: f64,
    ) -> (f64, f64) {
        check_rows(&l, &r, blocks);
        // SAFETY: `check_rows`; the sum calls each source `blocks` times.
        let (cl, cr) = unsafe { (rows(l), rows(r)) };
        sum1(cl, cr, lx, rx, blocks, left, right)
    }

    /// Stereo, the polyphase source.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) fn poly2(
        l: Rows<'_>,
        r: Rows<'_>,
        lx: &[f32],
        rx: &[f32],
        blocks: usize,
        lr: [f64; 4],
    ) -> [f64; 4] {
        check_rows(&l, &r, blocks);
        // SAFETY: `check_rows`; the sum calls each source `blocks` times.
        let (cl, cr) = unsafe { (rows(l), rows(r)) };
        sum2(cl, cr, lx, rx, blocks, lr)
    }

    /// 4 or 6 channels, the polyphase source.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) fn poly_lanes<const CH: usize>(
        l: Rows<'_>,
        r: Rows<'_>,
        lx: &[f32],
        rx: &[f32],
        blocks: usize,
        left: &mut [f64],
        right: &mut [f64],
    ) {
        check_rows(&l, &r, blocks);
        // SAFETY: `check_rows`; the sum calls each source `blocks` times.
        let (cl, cr) = unsafe { (rows(l), rows(r)) };
        sum_lanes::<CH>(cl, cr, lx, rx, blocks, left, right);
    }
}

#[cfg(all(test, target_arch = "x86_64", not(portable)))]
mod tests {
    use super::*;

    /// Both AVX2 kernels run where the CPU has AVX2 and do 4 * (m / 4) taps of each half for
    /// every vector layout, summing exactly as the scalar chain: the gather kernel at an
    /// increment with a fraction, both at a whole one (the polyphase kernel's case).
    #[test]
    fn avx2_kernels_do_the_blocks() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let k = Avx2::detect().expect("AVX2 CPU, no Avx2");
        let coeffs: Vec<f32> = (0..4096).map(|i| 1.0 / (1.0 + i as f32)).collect();
        let table: &'static Polyphase = Box::leak(Box::new(Polyphase::new(&coeffs, 7)));
        // (300, true): the polyphase kernel's fallback at an increment with a fraction
        for (inc, poly) in [(300, false), (7 << 12, false), (7 << 12, true), (300, true)] {
            for m in 1..=13usize {
                for ch in [1usize, 2, 4, 6] {
                    let lx: Vec<f32> = (0..m * ch).map(|i| (i as f32 * 0.37).sin()).collect();
                    let rx: Vec<f32> = (0..m * ch).map(|i| (i as f32 * 0.91).cos()).collect();
                    let (fl, fr) = (inc * m as i32 + 77, inc * m as i32 - 5);
                    let (mut l, mut r) = (vec![0.5; ch], vec![-0.25; ch]);
                    let args = (&coeffs[..], &lx[..], &rx[..], m, fl, fr, inc);
                    let done = if poly {
                        taps(Poly(k, table), ch, args, &mut l, &mut r)
                    } else {
                        taps(k, ch, args, &mut l, &mut r)
                    };
                    assert_eq!(done, 4 * (m / 4), "inc {inc} poly {poly} m {m} ch {ch}");
                    // the scalar chain over the same taps
                    let icoeff = |f: i32| {
                        let i = (f >> 12) as usize;
                        f64::from(coeffs[i])
                            + f64::from(f & 4095)
                                * crate::sinc::INV_FP_ONE
                                * f64::from(coeffs[i + 1] - coeffs[i])
                    };
                    let (mut el, mut er) = (vec![0.5f64; ch], vec![-0.25f64; ch]);
                    for t in 0..done {
                        let (il, ir) = (icoeff(fl - t as i32 * inc), icoeff(fr - t as i32 * inc));
                        for c in 0..ch {
                            el[c] += il * f64::from(lx[t * ch + c]);
                            er[c] += ir * f64::from(rx[rx.len() - (t + 1) * ch + c]);
                        }
                    }
                    assert_eq!(l, el, "left inc {inc} poly {poly} m {m} ch {ch}");
                    assert_eq!(r, er, "right inc {inc} poly {poly} m {m} ch {ch}");
                }
            }
        }
    }

    /// The dispatch's kernel at every vector layout: the polyphase one while the ratio is >= 1
    /// at both ends of a call (exactly 1 included), the gather one below 1 and on a ramp down
    /// from above 1. (Picking the polyphase kernel on a ramp would not show here: its fallback
    /// at an increment with a fraction is the gather kernel.)
    #[test]
    fn dispatch_picks_the_kernel() {
        use crate::{ConverterType, Resampler};
        if Avx2::detect().is_none() {
            return;
        }
        let hits = || {
            crate::HITS.with(|h| {
                [
                    h[crate::Hit::Avx2Blocks as usize].get(),
                    h[crate::Hit::PolyBlocks as usize].get(),
                ]
            })
        };
        let sinc = [
            ConverterType::SincFastest,
            ConverterType::SincMediumQuality,
            ConverterType::SincBestQuality,
        ];
        let Some(conv) = sinc.into_iter().find(|&c| Resampler::new(c, 1).is_ok()) else {
            return; // no sinc converter compiled in
        };
        for ch in [1usize, 2, 4, 6] {
            let x = vec![0.25f32; 2000 * ch];
            let mut out = vec![0f32; 8000 * ch];
            // the calls' ratios, and whether the last one runs the polyphase kernel
            for (ratios, poly) in [
                (&[1.0][..], true),
                (&[2.0], true),
                (&[0.5], false),
                (&[2.0, 0.5], false),
            ] {
                let mut r = Resampler::new(conv, ch).unwrap();
                let (last, first) = ratios.split_last().unwrap();
                for &q in first {
                    let _ = r.process(&x, &mut out, q, false).unwrap();
                }
                let before = hits();
                let _ = r.process(&x, &mut out, *last, false).unwrap();
                let after = hits();
                let (gather, polyphase) = (after[0] - before[0], after[1] - before[1]);
                let ctx = format!(
                    "{conv:?} {ch} ch ratios {ratios:?}: gather {gather}, poly {polyphase}"
                );
                assert!(
                    if poly {
                        polyphase > 0 && gather == 0
                    } else {
                        gather > 0 && polyphase == 0
                    },
                    "{ctx}"
                );
            }
        }
    }

    type Args<'a> = (&'a [f32], &'a [f32], &'a [f32], usize, i32, i32, i32);

    /// `k.taps` for `ch` channels.
    fn taps<K: Kernel>(k: K, ch: usize, a: Args<'_>, l: &mut [f64], r: &mut [f64]) -> usize {
        let (coeffs, lx, rx, m, fl, fr, inc) = a;
        match ch {
            1 => k.taps::<1>(coeffs, lx, rx, m, fl, fr, inc, l, r),
            2 => k.taps::<2>(coeffs, lx, rx, m, fl, fr, inc, l, r),
            4 => k.taps::<4>(coeffs, lx, rx, m, fl, fr, inc, l, r),
            _ => k.taps::<6>(coeffs, lx, rx, m, fl, fr, inc, l, r),
        }
    }
}
