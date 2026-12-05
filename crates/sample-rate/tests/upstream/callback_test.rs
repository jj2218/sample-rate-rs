//! `callback_test.c`: the callback API's output length, and the end of the stream signalled by
//! a callback that returns no data without setting its pointer.

use crate::util::compiled;
use sample_rate::{CallbackResampler, ConverterType};

const BUFFER_LEN: usize = 10000;
const CB_READ_LEN: usize = 256;

/// `TEST_CB_DATA`. As in the C, `count` advances by frames but indexes and is bounded in
/// samples (`total` = the buffer's length).
#[derive(Clone)]
struct TestCbData {
    channels: usize,
    count: usize,
    total: usize,
    end_of_data: bool,
    data: Vec<f32>,
}

impl TestCbData {
    fn new() -> Self {
        Self {
            channels: 2,
            count: 0,
            total: BUFFER_LEN,
            end_of_data: false,
            data: vec![0.0; BUFFER_LEN],
        }
    }

    /// `test_callback_func`.
    fn next(&mut self, v: &mut Vec<f32>) {
        let frames = if self.total - self.count > CB_READ_LEN {
            CB_READ_LEN / self.channels
        } else {
            (self.total - self.count) / self.channels
        };
        v.extend_from_slice(&self.data[self.count..self.count + frames * self.channels]);
        self.count += frames;
    }

    /// `eos_callback_func`: no data once `end_of_data` is set (after half the buffer).
    fn next_eos(&mut self, v: &mut Vec<f32>) {
        if self.end_of_data {
            return;
        }
        self.next(v);
        if self.total < 2 * self.count {
            self.end_of_data = true;
        }
    }
}

#[test]
fn callback_tests() {
    let src_ratios = [1.0, 0.099, 0.1, 0.33333333, 0.789, 1.0001, 1.9, 3.1, 9.9];
    let convs = [
        ConverterType::ZeroOrderHold,
        ConverterType::Linear,
        ConverterType::SincFastest,
    ];
    for conv in convs {
        for ratio in src_ratios {
            callback_test(conv, ratio);
        }
    }
    for conv in convs {
        end_of_stream_test(conv);
    }
}

fn callback_test(converter: ConverterType, src_ratio: f64) {
    if !compiled(converter) {
        return;
    }
    let mut output = vec![0f32; BUFFER_LEN];
    let mut data = TestCbData::new();
    let mut state =
        CallbackResampler::new(move |v: &mut Vec<f32>| data.next(v), converter, 2).unwrap();
    let mut read_total = 0;
    loop {
        let read_count = state.read(&mut output, src_ratio).unwrap();
        read_total += read_count;
        if read_count == 0 {
            break;
        }
    }
    assert!(
        (read_total as f64 / src_ratio - BUFFER_LEN as f64).abs() <= 2.0,
        "{converter:?} ratio {src_ratio}: read_total {read_total}"
    );
}

fn end_of_stream_test(converter: ConverterType) {
    if !compiled(converter) {
        return;
    }
    let mut output = vec![0f32; BUFFER_LEN];
    let mut state = CallbackResampler::new(
        |v: &mut Vec<f32>| CB.with(|d| d.borrow_mut().next_eos(v)),
        converter,
        2,
    )
    .unwrap();
    CB.with(|d| *d.borrow_mut() = TestCbData::new());
    loop {
        if state.read(&mut output, 0.3).unwrap() == 0 {
            break;
        }
    }
    assert!(
        CB.with(|d| d.borrow().end_of_data),
        "{converter:?}: end of data not reached"
    );
}

thread_local! {
    static CB: std::cell::RefCell<TestCbData> = std::cell::RefCell::new(TestCbData::new());
}
