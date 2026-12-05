//! `reset_test.c`: after `reset`, nothing of the previous stream reaches the output.

use crate::util::compiled;
use sample_rate::{CallbackResampler, ConverterType, Resampler};
use std::cell::RefCell;
use std::rc::Rc;

const BUFFER_LEN: usize = 2048;
const CB_READ_LEN: usize = 256;
const CONVERTERS: [ConverterType; 3] = [
    ConverterType::ZeroOrderHold,
    ConverterType::Linear,
    ConverterType::SincFastest,
];

#[test]
fn process_reset_test() {
    let data_one = [1.0f32; BUFFER_LEN];
    let data_zero = [0.0f32; BUFFER_LEN];
    for conv in CONVERTERS.into_iter().filter(|&c| compiled(c)) {
        let mut output = [0f32; BUFFER_LEN];
        let mut state = Resampler::new(conv, 1).unwrap();
        // Process a bunch of 1.0 valued samples.
        let _ = state.process(&data_one, &mut output, 0.9, true).unwrap();
        // Reset the state of the converter.
        state.reset();
        // Now process some zero data.
        let _ = state.process(&data_zero, &mut output, 0.9, true).unwrap();
        // Finally make sure that the output data is zero ie reset was sucessful.
        for (k, &o) in output[..BUFFER_LEN / 2].iter().enumerate() {
            assert_eq!(o, 0.0, "{conv:?}: output [{k}] should be 0.0");
        }
        state.set_ratio(1.0).unwrap();
    }
}

/// `TEST_CB_DATA`: the callback returns everything left at once.
struct TestCbData {
    count: usize,
    data: Vec<f32>,
}

#[test]
fn callback_reset_test() {
    for conv in CONVERTERS.into_iter().filter(|&c| compiled(c)) {
        let mut output = [0f32; BUFFER_LEN];
        let cb = Rc::new(RefCell::new(TestCbData {
            count: 0,
            data: vec![1.0; BUFFER_LEN],
        }));
        let c2 = Rc::clone(&cb);
        let callback = move |v: &mut Vec<f32>| {
            let mut d = c2.borrow_mut();
            v.extend_from_slice(&d.data[d.count..]);
            d.count = d.data.len();
        };
        let mut state = CallbackResampler::new(callback, conv, 1).unwrap();
        let read_all = |state: &mut CallbackResampler<_>, output: &mut [f32]| {
            let mut read_total = 0;
            loop {
                let n = (BUFFER_LEN - read_total).min(CB_READ_LEN);
                let read_count = state
                    .read(&mut output[read_total..read_total + n], 1.1)
                    .unwrap();
                read_total += read_count;
                if read_count == 0 {
                    break;
                }
            }
        };
        // Process a bunch of 1.0 valued samples.
        read_all(&mut state, &mut output);
        // Reset the state of the converter.
        state.reset();
        // Process a bunch of 0.0 valued samples.
        *cb.borrow_mut() = TestCbData {
            count: 0,
            data: vec![0.0; BUFFER_LEN],
        };
        read_all(&mut state, &mut output);
        for (k, &o) in output[..BUFFER_LEN / 2].iter().enumerate() {
            assert_eq!(o, 0.0, "{conv:?}: output [{k}] should be 0.0");
        }
        state.set_ratio(1.0).unwrap();
    }
}
