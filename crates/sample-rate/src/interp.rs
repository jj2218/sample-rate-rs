//! The linear interpolator (`src_linear.c`) and the zero-order hold (`src_zoh.c`): the same
//! state (`LINEAR_DATA` = `ZOH_DATA`) and loop, different output.

use alloc::{vec, vec::Vec};

use crate::{Common, Data, Error, Hit, hit, is_bad_src_ratio, ramp, split_index};

/// `SRC_MIN_RATIO_DIFF`.
const SRC_MIN_RATIO_DIFF: f64 = 1e-20;

/// `LINEAR_DATA` / `ZOH_DATA`.
#[derive(Clone)]
pub(crate) struct Interp {
    pub dirty: bool,
    /// The previous call's last frame; on a new or reset converter set from the first call's
    /// first frame (so a first call given one frame reads that frame as its predecessor).
    pub last_value: Vec<f32>,
}

impl Interp {
    /// `linear_data_new` / `zoh_data_new`.
    pub fn new(channels: i32) -> Self {
        Self {
            dirty: false,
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
        hit(Hit::InterpNoInput);
        return Ok(());
    }
    let ch = if CH == 0 { st.channels as usize } else { CH };
    let chl = ch as i64;
    let chf = ch as f64;
    let din = data.data_in;

    if !p.dirty {
        // If we have just been reset, set the last_value data.
        p.last_value.copy_from_slice(&din[..ch]);
        p.dirty = true;
    }

    let in_count = data.input_frames * chl;
    let out_count = data.output_frames * chl;
    let mut out_gen = 0;

    let mut src_ratio = st.last_ratio;
    if is_bad_src_ratio(src_ratio) {
        return Err(Error::BadInternalState);
    }
    let ramps = (st.last_ratio - data.src_ratio).abs() > SRC_MIN_RATIO_DIFF;
    let mut step = 1.0 / src_ratio;
    let (whole, mut input_index) = split_index(st.last_position);
    let mut in_used = chl * whole;

    // The C's first loop (the frames before the input's first) is the `last_value` branch here.
    // Main processing loop.
    loop {
        let at = in_used as f64 + chf * input_index;
        let more = if LINEAR {
            at < in_count as f64
        } else {
            at <= in_count as f64
        };
        if !(out_gen < out_count && more) {
            break;
        }
        if ramps {
            hit(Hit::InterpRamp);
            src_ratio = ramp(st.last_ratio, data.src_ratio, out_gen, out_count);
            step = 1.0 / src_ratio;
        }
        let (used, at) = (in_used as usize, out_gen as usize);
        let out = &mut data.data_out[at..at + ch];
        // in_used is a multiple of channels.
        let prev = if used >= ch {
            &din[used - ch..used]
        } else {
            hit(Hit::InterpLastValue);
            &p.last_value[..ch]
        };
        if LINEAR {
            lerp::<CH>(out, prev, &din[used..used + ch], input_index);
        } else {
            out.copy_from_slice(prev);
        }
        out_gen += chl;
        // Figure out the next index.
        input_index += step;
        let (whole, rem) = split_index(input_index);
        in_used += chl * whole;
        input_index = rem;
    }

    if in_used > in_count {
        hit(Hit::InterpPastInput);
        input_index += ((in_used - in_count) / chl) as f64;
        in_used = in_count;
    }

    st.last_position = input_index;

    if in_used > 0 {
        let used = in_used as usize;
        p.last_value.copy_from_slice(&din[used - ch..used]);
    }

    // Save current ratio rather then target ratio.
    st.last_ratio = src_ratio;

    data.input_frames_used = in_used / chl;
    data.output_frames_gen = out_gen / chl;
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
        let r: [f32; CH] = core::array::from_fn(|c| one(prev[c], x[c]));
        out.copy_from_slice(&r);
    }
}
