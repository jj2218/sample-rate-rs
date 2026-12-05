//! `callback_hang_test.c`: reads at changing ratios with a callback that always has input must
//! return (the C guards with `alarm (1)`; here a thread and a 10 s timeout: a hang fails).

use crate::util::compiled;
use sample_rate::{CallbackResampler, ConverterType};

#[test]
fn callback_hang_test() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        reads();
        tx.send(()).unwrap();
    });
    let r = rx.recv_timeout(std::time::Duration::from_secs(10));
    assert_ne!(
        r,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout),
        "a read hangs"
    );
    r.expect("the reads panicked");
}

fn reads() {
    for conv in [
        ConverterType::ZeroOrderHold,
        ConverterType::Linear,
        ConverterType::SincFastest,
    ] {
        if !compiled(conv) {
            continue;
        }
        let mut output = vec![0f32; 1 << 14];
        let pairs = [
            (1.2, 5),
            (1.1, 1),
            (1.0, 1),
            (3.0, 1),
            (2.0, 1),
            (0.3, 1),
            (1.2, 0),
            (1.1, 10),
            (1.0, 1),
        ];
        let input_callback = |v: &mut Vec<f32>| v.extend([0f32; 20]);
        let mut state = CallbackResampler::new(input_callback, conv, 1).unwrap();
        for (ratio, count) in pairs {
            state.read(&mut output[..count], ratio).unwrap();
        }
    }
}
