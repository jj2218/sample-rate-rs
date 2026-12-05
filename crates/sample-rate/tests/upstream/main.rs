//! libsamplerate 0.2.2's test programs (its `tests/*.c`, BSD-2-Clause, Copyright (c) 2002-2021
//! Erik de Castro Lopo; see NOTICE), ported to this crate's API: one module per program that
//! upstream's `make check` runs, its checks as asserts, its thresholds unchanged. FFTW's real
//! DFT (`calc_snr.c`) is rustfft's. Not ported: what this API cannot express (null pointers,
//! `src_get_version`), and `throughput_test`, a benchmark (`just bench`).

mod util;

mod callback_hang_test;
mod callback_test;
mod clone_test;
mod downsample_test;
mod float_short_test;
mod misc_test;
mod multi_channel_test;
mod nullptr_test;
mod reset_test;
mod simple_test;
mod snr_bw_test;
mod termination_test;
mod varispeed_test;
