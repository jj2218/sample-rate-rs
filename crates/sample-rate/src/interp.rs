//! The linear interpolator (`src_linear.c`) and the zero-order hold (`src_zoh.c`): the same
//! state (`LINEAR_DATA` = `ZOH_DATA`) and loop, different output.

use crate::{Common, Data, Error, fmod_one, hit, is_bad_src_ratio, lrint};

/// [`hit`] numbers: the linear previous frame from `last_value` (the C reads before its input),
/// the first loop out of input, the input index past the input, a ratio ramp, no input.
pub(crate) const HIT_LAST_VALUE: usize = 0;
pub(crate) const HIT_FIRST_BREAK: usize = 1;
pub(crate) const HIT_PAST_INPUT: usize = 2;
pub(crate) const HIT_RAMP: usize = 3;
pub(crate) const HIT_NO_INPUT: usize = 4;

/// `SRC_MIN_RATIO_DIFF`.
const SRC_MIN_RATIO_DIFF: f64 = 1e-20;

/// `LINEAR_DATA` / `ZOH_DATA`.
#[derive(Clone)]
pub(crate) struct Interp {
    pub dirty: bool,
    pub in_count: i64,
    pub in_used: i64,
    pub out_count: i64,
    pub out_gen: i64,
    /// The previous call's last frame; on a new or reset converter set from the first call's
    /// first frame (so a first call given one frame reads that frame as its predecessor).
    pub last_value: Vec<f32>,
}

impl Interp {
    /// `linear_data_new` / `zoh_data_new`.
    pub fn new(channels: i32) -> Self {
        Self {
            dirty: false,
            in_count: 0,
            in_used: 0,
            out_count: 0,
            out_gen: 0,
            last_value: vec![0.0; channels as usize],
        }
    }

    /// `linear_reset` / `zoh_reset`.
    pub fn reset(&mut self) {
        self.dirty = false;
        self.last_value.fill(0.0);
    }
}

/// `linear_vari_process` (`linear`) or `zoh_vari_process`: the same loop, different output and
/// loop bounds; one copy per common layout. One linear deviation: the C reads
/// `data_in[-channels..0]` (before its input) when a call gets one input frame while
/// `last_position < 1`; this port reads `last_value`, the frame those indices mean (the previous
/// call's last frame).
pub(crate) fn process(
    st: &mut Common,
    p: &mut Interp,
    data: &mut Data<'_>,
    linear: bool,
) -> Result<(), Error> {
    match (st.channels, linear) {
        (1, false) => process_ch::<1, false>(st, p, data),
        (1, true) => process_ch::<1, true>(st, p, data),
        (2, false) => process_ch::<2, false>(st, p, data),
        (2, true) => process_ch::<2, true>(st, p, data),
        (4, false) => process_ch::<4, false>(st, p, data),
        (4, true) => process_ch::<4, true>(st, p, data),
        (6, false) => process_ch::<6, false>(st, p, data),
        (6, true) => process_ch::<6, true>(st, p, data),
        (8, false) => process_ch::<8, false>(st, p, data),
        (8, true) => process_ch::<8, true>(st, p, data),
        (_, false) => process_ch::<0, false>(st, p, data),
        (_, true) => process_ch::<0, true>(st, p, data),
    }
}

/// [`process`] for `CH` channels (0: any count).
fn process_ch<const CH: usize, const LINEAR: bool>(
    st: &mut Common,
    p: &mut Interp,
    data: &mut Data<'_>,
) -> Result<(), Error> {
    if data.input_frames <= 0 {
        hit(HIT_NO_INPUT);
        return Ok(());
    }
    let ch = if CH == 0 { st.channels as usize } else { CH };
    let chl = i64::from(st.channels);
    let chf = f64::from(st.channels);
    let din = data.data_in;

    if !p.dirty {
        // If we have just been reset, set the last_value data.
        p.last_value.copy_from_slice(&din[..ch]);
        p.dirty = true;
    }

    p.in_count = data.input_frames * chl;
    p.out_count = data.output_frames * chl;
    p.in_used = 0;
    p.out_gen = 0;

    let mut src_ratio = st.last_ratio;
    if is_bad_src_ratio(src_ratio) {
        return Err(Error::BadInternalState);
    }
    let mut input_index = st.last_position;

    // Calculate samples before first sample in input array. (Redundant in this port: the main
    // loop's `last_value` branch computes the same frames; kept as the C's structure. Deleting
    // it is an equivalent mutant.)
    while input_index < 1.0 && p.out_gen < p.out_count {
        let need = if LINEAR {
            chf * (1.0 + input_index)
        } else {
            chf * input_index
        };
        // ZOH never breaks here: its need, ch * input_index, is below ch, and in_count >= ch.
        if p.in_used as f64 + need >= p.in_count as f64 {
            hit(HIT_FIRST_BREAK);
            break;
        }
        if p.out_count > 0 && (st.last_ratio - data.src_ratio).abs() > SRC_MIN_RATIO_DIFF {
            hit(HIT_RAMP);
            src_ratio = st.last_ratio
                + p.out_gen as f64 * (data.src_ratio - st.last_ratio) / p.out_count as f64;
        }
        for c in 0..ch {
            let last = f64::from(p.last_value[c]);
            data.data_out[p.out_gen as usize] = if LINEAR {
                (last + input_index * (f64::from(din[c]) - last)) as f32
            } else {
                p.last_value[c]
            };
            p.out_gen += 1;
        }
        // Figure out the next index.
        input_index += 1.0 / src_ratio;
    }

    let rem = fmod_one(input_index);
    p.in_used += chl * lrint(input_index - rem);
    input_index = rem;

    // Main processing loop.
    loop {
        let at = p.in_used as f64 + chf * input_index;
        let more = if LINEAR {
            at < p.in_count as f64
        } else {
            at <= p.in_count as f64
        };
        if !(p.out_gen < p.out_count && more) {
            break;
        }
        if p.out_count > 0 && (st.last_ratio - data.src_ratio).abs() > SRC_MIN_RATIO_DIFF {
            hit(HIT_RAMP);
            src_ratio = st.last_ratio
                + p.out_gen as f64 * (data.src_ratio - st.last_ratio) / p.out_count as f64;
        }
        let (used, at) = (p.in_used as usize, p.out_gen as usize);
        let out = &mut data.data_out[at..at + ch];
        // in_used is a multiple of channels: 0 here only in the linear case above.
        if used >= ch {
            let prev = &din[used - ch..used];
            if LINEAR {
                lerp::<CH>(out, prev, &din[used..used + ch], input_index);
            } else {
                out.copy_from_slice(prev);
            }
        } else {
            // Linear only, given the loop above (ZOH's leaves in_used >= ch).
            hit(HIT_LAST_VALUE);
            if LINEAR {
                lerp::<CH>(out, &p.last_value, &din[used..used + ch], input_index);
            } else {
                out.copy_from_slice(&p.last_value);
            }
        }
        p.out_gen += chl;
        // Figure out the next index.
        input_index += 1.0 / src_ratio;
        let rem = fmod_one(input_index);
        p.in_used += chl * lrint(input_index - rem);
        input_index = rem;
    }

    if p.in_used > p.in_count {
        hit(HIT_PAST_INPUT);
        input_index += ((p.in_used - p.in_count) / chl) as f64;
        p.in_used = p.in_count;
    }

    st.last_position = input_index;

    if p.in_used > 0 {
        let used = p.in_used as usize;
        p.last_value.copy_from_slice(&din[used - ch..used]);
    }

    // Save current ratio rather then target ratio.
    st.last_ratio = src_ratio;

    data.input_frames_used = p.in_used / chl;
    data.output_frames_gen = p.out_gen / chl;
    Ok(())
}

/// One output frame of the linear main loop: `prev + t * (x - prev)` per channel, in f64. At a
/// fixed `CH` every input is read before `out` is written (LLVM can't prove the output apart
/// from the input otherwise), so the channels vectorise: separate multiply and add, no FMA.
#[inline(always)]
fn lerp<const CH: usize>(out: &mut [f32], prev: &[f32], x: &[f32], t: f64) {
    let one = |prev: f32, x: f32| {
        let prev = f64::from(prev);
        (prev + t * (f64::from(x) - prev)) as f32
    };
    if CH < 4 {
        for ((o, &prev), &x) in out.iter_mut().zip(prev).zip(x) {
            *o = one(prev, x);
        }
    } else {
        let (prev, x): (&[f32; CH], &[f32; CH]) = (prev.try_into().unwrap(), x.try_into().unwrap());
        let (prev, x) = (*prev, *x);
        let r: [f32; CH] = std::array::from_fn(|c| one(prev[c], x[c]));
        out.copy_from_slice(&r);
    }
}
