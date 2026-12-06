//! The band-limited sinc converters (`src_sinc.c`). The C has one process and one dot-product
//! function per channel layout (mono, stereo, quad, hex, any): the same arithmetic in the same
//! order per channel, so here one generic function over the layout (`CH` 1, 2, 4, 6; 0 = any
//! count) and the tap kernel ([`Kernel`]); mono differs only in its termination test (`>` where
//! the others have `>=`).

use crate::{
    Common, ConverterType, Data, Error, SRC_MAX_RATIO, fmod_one, hit, is_bad_src_ratio, lrint,
};
use std::sync::OnceLock;

/// [`hit`] numbers (after [`crate::interp`]'s): `prepare_data`'s initial fill, append, move
/// back, end of input, end of input moved down, end padding clipped; the termination test, the
/// filter's left half clipped at the buffer start, a ratio ramp, too little input to go on.
pub(crate) const HIT_INITIAL: usize = 5;
pub(crate) const HIT_APPEND: usize = 6;
pub(crate) const HIT_MOVE: usize = 7;
pub(crate) const HIT_END: usize = 8;
pub(crate) const HIT_END_MOVE: usize = 9;
pub(crate) const HIT_END_CLIPPED: usize = 10;
pub(crate) const HIT_TERMINATE: usize = 11;
pub(crate) const HIT_UNDERFLOW: usize = 12;
pub(crate) const HIT_RAMP: usize = 13;
pub(crate) const HIT_STARVED: usize = 14;
pub(crate) const HIT_BEFORE_BUFFER: usize = 16;

/// `SHIFT_BITS`: the filter index's fixed-point fraction bits.
pub(crate) const SHIFT_BITS: u32 = 12;
/// `FP_ONE`.
const FP_ONE: f64 = (1i32 << SHIFT_BITS) as f64;
/// `INV_FP_ONE`.
pub(crate) const INV_FP_ONE: f64 = 1.0 / FP_ONE;
/// `MAX_CHANNELS`.
pub(crate) const MAX_CHANNELS: i32 = 128;

/// `double_to_fp`.
fn double_to_fp(x: f64) -> i32 {
    lrint(x * FP_ONE) as i32
}

/// `int_to_fp`.
fn int_to_fp(x: i32) -> i32 {
    x << SHIFT_BITS
}

/// `fp_to_int`.
fn fp_to_int(x: i32) -> i32 {
    x >> SHIFT_BITS
}

/// `fp_fraction_part`.
fn fp_fraction_part(x: i32) -> i32 {
    x & ((1 << SHIFT_BITS) - 1)
}

/// `fp_to_double`.
fn fp_to_double(x: i32) -> f64 {
    f64::from(fp_fraction_part(x)) * INV_FP_ONE
}

/// `int_div_ceil`, for non-negative `divident`.
fn int_div_ceil(divident: i32, divisor: i32) -> i32 {
    (divident + (divisor - 1)) / divisor
}

/// Each sinc converter's [`Polyphase`] table, built on first use.
#[cfg_attr(
    not(any(
        feature = "sinc-best",
        feature = "sinc-medium",
        feature = "sinc-fastest"
    )),
    allow(dead_code)
)]
static POLYPHASE: [OnceLock<Polyphase>; 3] = [const { OnceLock::new() }; 3];

/// The converter's coefficient table, increment and polyphase slot, if compiled in.
fn coeffs(converter: ConverterType) -> Option<(&'static [f32], i32, &'static OnceLock<Polyphase>)> {
    match converter {
        #[cfg(feature = "sinc-fastest")]
        ConverterType::SincFastest => Some((
            &crate::fastest_coeffs::COEFFS,
            crate::fastest_coeffs::INCREMENT,
            &POLYPHASE[2],
        )),
        #[cfg(feature = "sinc-medium")]
        ConverterType::SincMediumQuality => Some((
            &crate::mid_qual_coeffs::COEFFS,
            crate::mid_qual_coeffs::INCREMENT,
            &POLYPHASE[1],
        )),
        #[cfg(feature = "sinc-best")]
        ConverterType::SincBestQuality => Some((
            &crate::high_qual_coeffs::COEFFS,
            crate::high_qual_coeffs::INCREMENT,
            &POLYPHASE[0],
        )),
        _ => None,
    }
}

/// The coefficients in polyphase order, for the vector kernels at ratio >= 1. There every tap's
/// filter index steps down by `increment` whole coefficients (the fixed-point increment has no
/// fraction), so all taps of a half share one fraction and their coefficient pairs `i`, `i + 1`
/// lie `increment` apart: row `p` holds `coeffs[p + j * increment]` for `j` descending, and a
/// half's taps (and their `i + 1` partners) are consecutive floats of one row.
#[cfg_attr(not(all(target_arch = "x86_64", not(portable))), allow(dead_code))] // AVX2 only
pub(crate) struct Polyphase {
    /// The table's increment, as the filter's (whole coefficients).
    pub increment: usize,
    /// The rows, `p = 0 .. increment`.
    c: Vec<f32>,
    /// Per row: the position of its `j = 0` coefficient (the row's last).
    last: Vec<usize>,
    /// `2^40 / increment + 1`: `i / increment` is `i * recip >> 40` for every index here.
    recip: u64,
}

#[cfg_attr(not(all(target_arch = "x86_64", not(portable))), allow(dead_code))]
impl Polyphase {
    /// The table of `coeffs` for filter increment `increment`.
    pub(crate) fn new(coeffs: &[f32], increment: usize) -> Self {
        // `i * recip / 2^40` exceeds `i / increment` by less than `i / 2^40`, below the
        // `1 / increment` from it to the next integer while `i < 2^40 / increment`. Every
        // phase has a row: `increment <= coeffs.len()`.
        assert!(
            increment > 0
                && increment <= coeffs.len()
                && (coeffs.len() as u64) < (1 << 40) / increment as u64
        );
        let mut c = Vec::with_capacity(coeffs.len());
        let mut last = Vec::with_capacity(increment);
        for p in 0..increment {
            c.extend(coeffs[p..].iter().step_by(increment).rev());
            last.push(c.len() - 1);
        }
        Self {
            increment,
            c,
            last,
            recip: (1 << 40) / increment as u64 + 1,
        }
    }

    /// The filter's table, built on first use.
    pub fn of(filter: &Filter) -> &'static Self {
        filter
            .polyphase
            .get_or_init(|| Self::new(filter.coeffs, filter.index_inc as usize))
    }

    /// The coefficients `coeffs[i - k * increment]` and `coeffs[i + 1 - k * increment]`, `k =
    /// 0 .. n`, where `i` is filter index `f`'s coefficient: two slices of `n` in tap order.
    /// Panics unless every tap lies in the table (`f >= 0`, the last tap's index `>= 0`, `i + 1`
    /// inside it).
    #[inline(always)]
    pub fn taps(&self, f: i32, n: usize) -> (&[f32], &[f32]) {
        let i = usize::try_from(f >> SHIFT_BITS).expect("a negative filter index");
        // i = p + j * increment
        let j = ((i as u64 * self.recip) >> 40) as usize;
        let p = i - j * self.increment;
        assert!(n > 0 && j + 1 >= n && i + 1 < self.c.len());
        let at = self.last[p] - j;
        // i + 1: row p + 1 at the same j, or after the last row, row 0 at j + 1
        let at1 = match self.last.get(p + 1) {
            Some(&last) => last - j,
            None => self.last[0] - (j + 1),
        };
        (&self.c[at..at + n], &self.c[at1..at1 + n])
    }
}

/// `SINC_FILTER`.
#[derive(Clone)]
pub(crate) struct Filter {
    pub in_count: i64,
    pub in_used: i64,
    pub out_count: i64,
    pub out_gen: i64,
    pub coeff_half_len: i32,
    pub index_inc: i32,
    pub src_ratio: f64,
    pub input_index: f64,
    pub coeffs: &'static [f32],
    /// The coefficients' [`Polyphase`] table (built when a vector kernel first needs it).
    #[cfg_attr(not(all(target_arch = "x86_64", not(portable))), allow(dead_code))]
    pub polyphase: &'static OnceLock<Polyphase>,
    pub b_current: i32,
    pub b_end: i32,
    pub b_real_end: i32,
    pub b_len: i32,
    /// `b_len + channels` samples.
    pub buffer: Vec<f32>,
    /// `left_calc` then `right_calc` (`channels` each), the any-count layout's accumulators.
    pub calc: Vec<f64>,
}

impl Filter {
    /// `sinc_filter_new` with `sinc_state_new`'s channel check.
    pub fn new(converter: ConverterType, channels: i32) -> Result<Self, Error> {
        let (coeffs, index_inc, polyphase) =
            coeffs(converter).ok_or(Error::ConverterNotCompiled(converter))?;
        if channels > MAX_CHANNELS {
            return Err(Error::BadChannelCount {
                channels: channels as usize,
                max: MAX_CHANNELS as usize,
            });
        }
        let coeff_half_len = coeffs.len() as i32 - 2;
        let mut b_len = 3 * lrint(
            (f64::from(coeff_half_len) + 2.0) / f64::from(index_inc) * SRC_MAX_RATIO + 1.0,
        ) as i32;
        b_len = b_len.max(4096);
        b_len *= channels;
        // There is a <= check against samples_in_hand requiring a buffer bigger than the
        // calculation above.
        b_len += 1;
        let filter = Self {
            in_count: 0,
            in_used: 0,
            out_count: 0,
            out_gen: 0,
            coeff_half_len,
            index_inc,
            src_ratio: 0.0,
            input_index: 0.0,
            coeffs,
            polyphase,
            b_current: 0,
            b_end: 0,
            b_real_end: 0,
            b_len,
            buffer: vec![0.0; (b_len + channels) as usize],
            calc: vec![0.0; 2 * channels as usize],
        };
        // The polyphase table, where the AVX2 kernels will use it: built here (once per
        // converter type) so `process` never allocates, as the C's.
        crate::simd::prepare(&filter);
        Ok(filter)
    }

    /// `sinc_reset`.
    pub fn reset(&mut self, channels: i32) {
        self.b_current = 0;
        self.b_end = 0;
        self.b_real_end = -1;
        self.src_ratio = 0.0;
        self.input_index = 0.0;
        let b_len = self.b_len as usize;
        self.buffer[..b_len].fill(0.0);
        // Set this for a sanity check.
        self.buffer[b_len..b_len + channels as usize].fill(f32::from_bits(0xAAAA_AAAA));
    }
}

/// The tap loop's lane kernel: adds the first taps of both filter halves to `left` and `right`
/// (each half's sum one tap at a time, in the C's order) and returns how many taps of each it
/// did, at most `m` (the shorter half's count). `lx`: the left taps' samples in tap order; `rx`:
/// the right taps' in memory order (tap k is the (k + 1)-th frame from the end); `fl`, `fr`:
/// their first filter indices.
pub(crate) trait Kernel: Copy {
    #[allow(clippy::too_many_arguments)]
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
    ) -> usize;
}

/// The scalar tap loop alone (the contract): no lane kernel.
#[derive(Clone, Copy)]
pub(crate) struct Portable;

impl Kernel for Portable {
    #[inline(always)]
    fn taps<const CH: usize>(
        self,
        _: &[f32],
        _: &[f32],
        _: &[f32],
        _: usize,
        _: i32,
        _: i32,
        _: i32,
        _: &mut [f64],
        _: &mut [f64],
    ) -> usize {
        0
    }
}

/// `calc_output_single` / `_stereo` / `_quad` / `_hex` / `_multi`: one output frame into `output`
/// (`ch` samples), `scale` times the left plus the right half of the filter. `left` and `right`
/// are the zeroed accumulators, `ch` long (`CH`, or any count when `CH` is 0).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn calc_output<const CH: usize, K: Kernel>(
    k: K,
    coeffs: &[f32],
    buffer: &[f32],
    b_end: i32,
    b_current: i32,
    coeff_half_len: i32,
    increment: i32,
    start_filter_index: i32,
    scale: f64,
    left: &mut [f64],
    right: &mut [f64],
    output: &mut [f32],
) {
    let ch = if CH == 0 { left.len() } else { CH };
    let chi = ch as i32;
    let icoeff = |filter_index: i32| {
        let fraction = fp_to_double(filter_index);
        let indx = fp_to_int(filter_index) as usize;
        f64::from(coeffs[indx]) + fraction * f64::from(coeffs[indx + 1] - coeffs[indx])
    };

    // Convert input parameters into fixed point.
    let max_filter_index = int_to_fp(coeff_half_len);

    // First apply the left half of the filter.
    let mut filter_index = start_filter_index;
    let coeff_count = (max_filter_index - filter_index) / increment;
    filter_index += coeff_count * increment;
    let mut data_index = b_current - chi * coeff_count;

    if data_index < 0 {
        // Avoid underflow access to filter->buffer.
        hit(HIT_UNDERFLOW);
        let steps = int_div_ceil(-data_index, chi);
        debug_assert!(steps <= int_div_ceil(filter_index, increment)); // the C's assert
        filter_index -= increment * steps;
        data_index += steps * chi;
    }

    // Taps while filter_index >= 0, data_index rising by ch. (The C's guard: never false, as
    // `steps <= coeff_count` (`b_current >= 0`) keeps filter_index >= start_filter_index >= 0.)
    let (mut fl, nl, dl) = if filter_index >= 0 {
        let n = (filter_index / increment + 1) as usize;
        (filter_index, n, data_index as usize)
    } else {
        (filter_index, 0, 0)
    };

    // Now apply the right half of the filter.
    filter_index = increment - start_filter_index;
    let coeff_count = (max_filter_index - filter_index) / increment;
    filter_index += coeff_count * increment;
    let d = (b_current + chi * (1 + coeff_count)) as usize;
    // Taps while filter_index > 0 after the first, data_index falling by ch. (The first arm is
    // the C's guard, never taken: start_filter_index <= increment, and coeff_count * increment
    // > 0 as the filter's half spans more than one increment.)
    let nr = if filter_index <= 0 {
        1
    } else {
        int_div_ceil(filter_index, increment) as usize
    };
    let mut fr = filter_index;

    // The two halves' sums are independent chains, each in the C's order: their taps
    // interleaved (the first `done` by the lane kernel), then the longer one's rest.
    // The C asserts every tap below `b_end`; with the end padding clipped (`HIT_END_CLIPPED`,
    // `b_end == b_len`) the right half's first tap can reach `ch - 1` samples past it, into the
    // guard samples `reset` fills (the C reads them too and its assert fires): there only the
    // memory bound holds (`buffer` is `b_len + ch` samples).
    let clipped = b_end as usize + ch == buffer.len();
    debug_assert!(dl + nl * ch <= b_end as usize);
    debug_assert!(d + ch <= b_end as usize || clipped && d + ch <= buffer.len());
    let (lx, rx) = (&buffer[dl..dl + nl * ch], &buffer[d + ch - nr * ch..d + ch]);
    let m = nl.min(nr);
    let done = k.taps::<CH>(coeffs, lx, rx, m, fl, fr, increment, left, right);
    fl -= done as i32 * increment;
    fr -= done as i32 * increment;
    // The rest: the common taps, then each half's own (left: higher addresses, right: lower).
    let (lx, rx) = (&lx[done * ch..], &rx[..rx.len() - done * ch]);
    let (lc, ll) = lx.split_at((m - done) * ch);
    let (rl, rc) = rx.split_at(rx.len() - (m - done) * ch);
    for (xl, xr) in lc.chunks_exact(ch).zip(rc.chunks_exact(ch).rev()) {
        let (il, ir) = (icoeff(fl), icoeff(fr));
        for (l, &x) in left.iter_mut().zip(xl) {
            *l += il * f64::from(x);
        }
        for (r, &x) in right.iter_mut().zip(xr) {
            *r += ir * f64::from(x);
        }
        fl -= increment;
        fr -= increment;
    }
    // The left half has at most one tap more than the right (the halves' first indices differ
    // by less than one increment): this loop runs at most once.
    debug_assert!(ll.len() <= ch);
    for xl in ll.chunks_exact(ch) {
        let il = icoeff(fl);
        for (l, &x) in left.iter_mut().zip(xl) {
            *l += il * f64::from(x);
        }
        fl -= increment;
    }
    for xr in rl.chunks_exact(ch).rev() {
        let ir = icoeff(fr);
        for (r, &x) in right.iter_mut().zip(xr) {
            *r += ir * f64::from(x);
        }
        fr -= increment;
    }

    for ((o, l), r) in output[..ch].iter_mut().zip(&*left).zip(&*right) {
        *o = (scale * (l + r)) as f32;
    }
}

/// `sinc_mono_vari_process` … `sinc_multichan_vari_process`: one copy per common layout.
pub(crate) fn sinc_vari_process(
    st: &mut Common,
    filter: &mut Filter,
    data: &mut Data<'_>,
) -> Result<(), Error> {
    use crate::simd::sinc_vari_process as p;
    match st.channels {
        1 => p::<1>(st, filter, data),
        2 => p::<2>(st, filter, data),
        4 => p::<4>(st, filter, data),
        6 => p::<6>(st, filter, data),
        8 => p::<8>(st, filter, data),
        _ => p::<0>(st, filter, data),
    }
}

/// The process loop for `CH` channels (0: any count) with tap kernel `k` (see [`crate::simd`]).
#[inline(always)]
pub(crate) fn vari_process<const CH: usize, K: Kernel>(
    st: &mut Common,
    filter: &mut Filter,
    data: &mut Data<'_>,
    k: K,
) -> Result<(), Error> {
    let channels = st.channels;
    let ch = channels as usize;
    debug_assert!(CH == 0 || CH == ch);
    let chl = i64::from(channels);
    filter.in_count = data.input_frames * chl;
    filter.out_count = data.output_frames * chl;
    filter.in_used = 0;
    filter.out_gen = 0;

    let mut src_ratio = st.last_ratio;
    if is_bad_src_ratio(src_ratio) {
        return Err(Error::BadInternalState);
    }

    // Check the sample rate ratio wrt the buffer len.
    let mut count = (f64::from(filter.coeff_half_len) + 2.0) / f64::from(filter.index_inc);
    let min = if st.last_ratio < data.src_ratio {
        st.last_ratio
    } else {
        data.src_ratio
    };
    if min < 1.0 {
        count /= min;
    }

    // Maximum coefficients on either side of center point.
    let half_filter_chan_len = channels * (lrint(count) + 1) as i32;

    let mut input_index = st.last_position;
    let rem = fmod_one(input_index);
    filter.b_current = ((i64::from(filter.b_current) + chl * lrint(input_index - rem))
        % i64::from(filter.b_len)) as i32;
    input_index = rem;

    let terminate = 1.0 / src_ratio + 1e-20;

    // Main processing loop.
    while filter.out_gen < filter.out_count {
        // Need to reload buffer?
        let mut samples_in_hand = (filter.b_end - filter.b_current + filter.b_len) % filter.b_len;

        if samples_in_hand <= half_filter_chan_len {
            // The C stores prepare_data's result in state->error, success (0) included.
            let r = prepare_data(filter, channels, data, half_filter_chan_len);
            st.error = r.err().and_then(Error::code).unwrap_or(0);
            r?;
            samples_in_hand = (filter.b_end - filter.b_current + filter.b_len) % filter.b_len;
            if samples_in_hand <= half_filter_chan_len {
                hit(HIT_STARVED);
                break;
            }
        }

        // This is the termination condition.
        if filter.b_real_end >= 0 {
            let t = f64::from(filter.b_current) + input_index + terminate;
            let end = f64::from(filter.b_real_end);
            if if ch == 1 { t > end } else { t >= end } {
                hit(HIT_TERMINATE);
                break;
            }
        }

        if filter.out_count > 0 && (st.last_ratio - data.src_ratio).abs() > 1e-10 {
            hit(HIT_RAMP);
            src_ratio = st.last_ratio
                + filter.out_gen as f64 * (data.src_ratio - st.last_ratio)
                    / filter.out_count as f64;
        }

        let float_increment =
            f64::from(filter.index_inc) * if src_ratio < 1.0 { src_ratio } else { 1.0 };
        let increment = double_to_fp(float_increment);

        let start_filter_index = double_to_fp(input_index * float_increment);

        let at = filter.out_gen as usize;
        let scale = float_increment / f64::from(filter.index_inc);
        let out = &mut data.data_out[at..at + ch];
        let (coeffs, buffer, b_end, b_current, coeff_half_len) = (
            filter.coeffs,
            &filter.buffer,
            filter.b_end,
            filter.b_current,
            filter.coeff_half_len,
        );
        if CH == 0 {
            let (left, right) = filter.calc.split_at_mut(ch);
            left.fill(0.0);
            right.fill(0.0);
            calc_output::<0, K>(
                k,
                coeffs,
                buffer,
                b_end,
                b_current,
                coeff_half_len,
                increment,
                start_filter_index,
                scale,
                left,
                right,
                out,
            );
        } else {
            let (mut left, mut right) = ([0.0; CH], [0.0; CH]);
            calc_output::<CH, K>(
                k,
                coeffs,
                buffer,
                b_end,
                b_current,
                coeff_half_len,
                increment,
                start_filter_index,
                scale,
                &mut left,
                &mut right,
                out,
            );
        }
        filter.out_gen += chl;

        // Figure out the next index.
        input_index += 1.0 / src_ratio;
        let rem = fmod_one(input_index);
        filter.b_current = ((i64::from(filter.b_current) + chl * lrint(input_index - rem))
            % i64::from(filter.b_len)) as i32;
        input_index = rem;
    }

    st.last_position = input_index;

    // Save current ratio rather then target ratio.
    st.last_ratio = src_ratio;

    data.input_frames_used = filter.in_used / chl;
    data.output_frames_gen = filter.out_gen / chl;
    Ok(())
}

/// `prepare_data`: refills the buffer from the input, and at the end of the input appends the
/// zeros the filter's right half reads.
fn prepare_data(
    filter: &mut Filter,
    channels: i32,
    data: &Data<'_>,
    half_filter_chan_len: i32,
) -> Result<(), Error> {
    if filter.b_real_end >= 0 {
        return Ok(()); // Should be terminating. Just return.
    }
    // (The C returns here when data_in is NULL: a slice never is.)
    let mut len;
    if filter.b_current == 0 {
        // Initial state. Set up zeros at the start of the buffer and then load new data after
        // that.
        hit(HIT_INITIAL);
        len = filter.b_len - 2 * half_filter_chan_len;
        filter.b_current = half_filter_chan_len;
        filter.b_end = half_filter_chan_len;
    } else if filter.b_end + half_filter_chan_len + channels < filter.b_len {
        // Load data at current end position.
        hit(HIT_APPEND);
        len = (filter.b_len - filter.b_current - half_filter_chan_len).max(0);
    } else {
        // Move data at end of buffer back to the start of the buffer.
        hit(HIT_MOVE);
        len = filter.b_end - filter.b_current;
        move_down(filter, half_filter_chan_len, len);
        // Now load data at current end of buffer.
        len = (filter.b_len - filter.b_current - half_filter_chan_len).max(0);
    }

    // The C casts the remaining count to int first, wrong beyond 2^31 samples in one call.
    len = (filter.in_count - filter.in_used).min(i64::from(len)) as i32;
    len -= len % channels;

    // The C's consistency check: unreachable (len was bounded by the buffer space above).
    if len < 0 || filter.b_end + len > filter.b_len {
        return Err(Error::SincPrepareDataBadLen);
    }

    let (end, used) = (filter.b_end as usize, filter.in_used as usize);
    filter.buffer[end..end + len as usize]
        .copy_from_slice(&data.data_in[used..used + len as usize]);

    filter.b_end += len;
    filter.in_used += i64::from(len);

    if filter.in_used == filter.in_count
        && filter.b_end - filter.b_current < 2 * half_filter_chan_len
        && data.end_of_input
    {
        // Handle the case where all data in the current buffer has been consumed and this is
        // the last buffer.
        hit(HIT_END);
        if filter.b_len - filter.b_end < half_filter_chan_len + 5 {
            // If necessary, move data down to the start of the buffer.
            hit(HIT_END_MOVE);
            len = filter.b_end - filter.b_current;
            move_down(filter, half_filter_chan_len, len);
        }

        filter.b_real_end = filter.b_end;
        len = half_filter_chan_len + 5;

        if len < 0 || filter.b_end + len > filter.b_len {
            hit(HIT_END_CLIPPED);
            len = filter.b_len - filter.b_end;
        }

        let end = filter.b_end as usize;
        filter.buffer[end..end + len as usize].fill(0.0);
        filter.b_end += len;
    }
    Ok(())
}

/// The C's `memmove (filter->buffer, filter->buffer + filter->b_current - half_filter_chan_len,
/// …)`: the `half_filter_chan_len` samples before `b_current` and the `len` after it move to the
/// buffer's start. The half follows the smaller of the last and the new ratio, so a ratio falling
/// towards 1/256 can make it exceed `b_current`, where the C reads before its buffer (undefined
/// behaviour; a crash at 15 channels): history older than the buffer holds is silence here, as
/// before the first input.
fn move_down(filter: &mut Filter, half_filter_chan_len: i32, len: i32) {
    let missing = (half_filter_chan_len - filter.b_current).max(0) as usize;
    if missing > 0 {
        hit(HIT_BEFORE_BUFFER);
    }
    let from = (filter.b_current - half_filter_chan_len).max(0) as usize;
    let count = (half_filter_chan_len + len) as usize - missing;
    filter.buffer.copy_within(from..from + count, missing);
    filter.buffer[..missing].fill(0.0);
    filter.b_current = half_filter_chan_len;
    filter.b_end = filter.b_current + len;
}

#[cfg(all(test, feature = "sinc-fastest"))]
mod tests {
    use super::*;

    /// `Polyphase::taps` gives `coeffs[i - k * increment]` and `coeffs[i + 1 - k * increment]`
    /// for every index and the most taps the table holds there.
    #[test]
    fn polyphase_taps_are_the_coefficients() {
        let (coeffs, inc) = (&crate::fastest_coeffs::COEFFS[..], 128);
        let t = Polyphase::new(coeffs, inc);
        for i in 0..coeffs.len() - 1 {
            let n = i / inc + 1;
            let f = (i << SHIFT_BITS) as i32 + 4095;
            let (c0, c1) = t.taps(f, n);
            for k in 0..n {
                assert_eq!(
                    c0[k].to_bits(),
                    coeffs[i - k * inc].to_bits(),
                    "i {i} k {k}"
                );
                assert_eq!(
                    c1[k].to_bits(),
                    coeffs[i + 1 - k * inc].to_bits(),
                    "i {i} k {k}"
                );
            }
        }
    }

    /// One tap more than the index has (the last at `-128`): refused.
    #[test]
    #[should_panic]
    fn polyphase_refuses_a_tap_below_zero() {
        let t = Polyphase::new(&crate::fastest_coeffs::COEFFS, 128);
        let _ = t.taps(127 << SHIFT_BITS, 2);
    }
}
