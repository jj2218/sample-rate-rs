//! `process` never allocates: a new converter holds everything it needs, the polyphase table
//! included where it reads one; `convert` builds that only for a ratio of 1 or more. Its own test
//! binary: the table is a process-wide static that other tests would fill first.
#![allow(unsafe_code)] // a counting global allocator: forwards to `System`

use sample_rate::{ConverterType, Resampler, convert};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// The system allocator, counting this thread's allocations (`realloc` and `alloc_zeroed`
/// come through `alloc`, the trait's defaults).
struct Counting;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: forwards to `System` unchanged; the counter is a const-initialised thread-local
// (no allocation, no destructor).
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.with(|a| a.set(a.get() + 1));
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The number of allocations `f` makes, and its result.
fn allocs<T>(f: impl FnOnce() -> T) -> (usize, T) {
    let before = ALLOCS.with(Cell::get);
    let r = f();
    (ALLOCS.with(Cell::get) - before, r)
}

#[test]
fn process_never_allocates() {
    for conv in ConverterType::ALL {
        // The first conversion down allocates what the next one does: no table.
        let down = || allocs(|| convert(&[0.25; 1000], 48000, 16000, conv, 1)).0;
        assert_eq!(down(), down(), "{conv:?}: convert built the table");
        // nor does a new converter of 3 channels, which reads none
        let three = || allocs(|| Resampler::new(conv, 3).is_ok()).0;
        assert_eq!(three(), three(), "{conv:?}: 3 channels built the table");
        for ch in [1usize, 2, 3, 4, 6, 8] {
            let Ok(mut r) = Resampler::new(conv, ch) else {
                continue; // a sinc converter compiled out
            };
            let x = vec![0.25f32; 1000 * ch];
            let mut out = vec![0f32; 3000 * ch];
            // ratio >= 1 (the polyphase kernel), a ramp down, < 1, the flush
            let (n, ()) = allocs(|| {
                for (q, end) in [(1.5, false), (2.0, false), (0.5, false), (0.7, true)] {
                    let _ = r.process(&x, &mut out, q, end).unwrap();
                }
                r.reset();
            });
            assert_eq!(n, 0, "{conv:?} {ch} ch: process allocated {n} times");
        }
    }
}
