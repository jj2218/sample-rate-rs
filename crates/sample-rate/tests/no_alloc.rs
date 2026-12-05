//! `process` never allocates: a new converter holds everything it needs, the AVX2 polyphase
//! table included (`Resampler::new` builds it where the dispatch will use it). Its own test
//! binary: the table is a process-wide static that other tests would fill first.
#![allow(unsafe_code)] // a counting global allocator: forwards to `System`

use sample_rate::{ConverterType, Resampler};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

/// The system allocator, counting this thread's allocations.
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
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.with(|a| a.set(a.get() + 1));
        // SAFETY: the caller's contract, forwarded.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn process_never_allocates() {
    for conv in ConverterType::ALL {
        for ch in [1usize, 2, 3, 4, 6, 8] {
            let Ok(mut r) = Resampler::new(conv, ch) else {
                continue; // a sinc converter compiled out
            };
            let x = vec![0.25f32; 1000 * ch];
            let mut out = vec![0f32; 3000 * ch];
            let before = ALLOCS.with(Cell::get);
            // ratio >= 1 (the polyphase kernel on AVX2), a ramp down, < 1, the flush
            for (q, end) in [(1.5, false), (2.0, false), (0.5, false), (0.7, true)] {
                let _ = r.process(&x, &mut out, q, end).unwrap();
            }
            let n = ALLOCS.with(Cell::get) - before;
            assert_eq!(n, 0, "{conv:?} {ch} ch: process allocated {n} times");
        }
    }
}
