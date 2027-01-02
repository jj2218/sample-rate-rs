//! FFI to libsamplerate 0.2.2, used only as a test and benchmark oracle (strict IEEE float:
//! `build.rs`). The crate root is the strict copy; `deb` (Debian's flags) and `v3` (`-O3
//! -march=x86-64-v3`; on aarch64 `-O3`) are the speed bar. Signatures mirror
//! `include/samplerate.h`.

/// The workbench's `.cache/` (the main checkout's from a git worktree): the downloads.
pub const CACHE_DIR: &str = env!("CACHE_DIR");

use std::ffi::{c_char, c_double, c_int, c_long, c_short, c_void};

/// `SRC_DATA`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SrcData {
    pub data_in: *const f32,
    pub data_out: *mut f32,
    pub input_frames: c_long,
    pub output_frames: c_long,
    pub input_frames_used: c_long,
    pub output_frames_gen: c_long,
    pub end_of_input: c_int,
    pub src_ratio: c_double,
}

/// The spike harness's 60 output hashes (its `lsr_oracle.c`:
/// 5 converters × 1/2/6 channels × 4 ratios, each `src_simple` on float plus the full API in
/// 1000-frame chunks with a ratio varying per chunk and short I/O), pinned before the port:
/// `tests/oracle.rs` reproduces them with the C, the port's `tests/spike.rs` with the Rust.
/// They hold where the test signal (`lsr_input`, the C's `sinf`) is glibc's and the hashed
/// bytes are little-endian: Linux on x86-64 and aarch64 (another libm's `sinf` or a big-endian
/// target gives other hashes from equally correct output).
pub const SPIKE_HASHES: [u64; 60] = [
    0x84fd582888117159,
    0x7464d9f6309f7923,
    0xecbc74ef99095d29,
    0xcfd026dbf2b645fc,
    0x707d2a5a4f90baf0,
    0xde587baca2a6bc92,
    0xfed634a99d27de89,
    0x95e96ccd25259bc9,
    0xae523a2675a16475,
    0x329f061c92cfc6b7,
    0x020ddce5d4fa0510,
    0x77f132f4e9d09feb,
    0xec3aa22be2ebbeaf,
    0xd959d682a81d1af7,
    0x9cbc29a4d02a9f8b,
    0xeb8c61d98cdb593b,
    0xa01486dcf9ff2b5b,
    0xf3ea8247d09f0bfc,
    0x66c8419485a406f5,
    0x4e7c11ef2e335970,
    0x50117287e1af1d27,
    0x8cbf0d37c9554964,
    0xa46daa23ba866bd2,
    0x8c6d1af542684468,
    0x10d5bf509592de20,
    0x37f8189520514ebf,
    0x23e3c8b9d7dc8ee6,
    0x3bab362a32b2256e,
    0x6958ff301996e21d,
    0xb99f28f02f5ea698,
    0xdaca23f7f612e39a,
    0x5b7c20a644bde903,
    0xd31cb7ae75f7d09c,
    0xc3a9b8b03b067336,
    0xb1947015a24a2c79,
    0x935ebf6e8012f46b,
    0xde68497fad2ac45e,
    0x03d947a9fb860030,
    0x89e7f90ab9c26b8c,
    0x088f600d1e339652,
    0xfe45224da40017b9,
    0xf7ea5c8be7f8764d,
    0xd11071e6074742f4,
    0xe4caa06e2b5fa81b,
    0x97c6e26690edee02,
    0x99724e5af6a66150,
    0x1f760fc1be7e984f,
    0xc91683308b3661f8,
    0x2c648a60ef711459,
    0x1b835b1f4da679e5,
    0x5d20a22ba6be610a,
    0xeaa236062f7f21d7,
    0xdaa77f7231d5767e,
    0x404dfc436bdb100a,
    0x8b6b4c252d77a067,
    0x67f268dcd3d0c511,
    0xb3ff7ff686c2fdac,
    0xcf0bdbf15be07401,
    0xffaa15b6d92bca05,
    0x4565ac5daf60b135,
];

/// `SRC_STATE`, opaque.
pub type SrcState = c_void;
/// `src_callback_t`.
pub type SrcCallback = unsafe extern "C" fn(cb_data: *mut c_void, data: *mut *mut f32) -> c_long;

unsafe extern "C" {
    /// The spike harness's test signal (`src/shim.c`).
    pub fn lsr_input(input: *mut f32, n: c_long);
    /// Coefficient table `which` (0 fastest, 1 medium, 2 best) as compiled (`src/shim.c`).
    pub fn lsr_coeffs(which: c_int, increment: *mut c_int, len: *mut c_int) -> *const f32;
}

/// The C's private state layouts (`common.h`, `src_linear.c`/`src_zoh.c`, `src_sinc.c`), for the
/// port's per-call state comparison; each carries the C's magic marker, which the reader checks.
pub mod internal {
    use std::ffi::{c_int, c_long, c_void};

    /// `struct SRC_STATE_tag`.
    #[repr(C)]
    #[derive(Debug)]
    pub struct SrcStateRaw {
        pub vt: *const c_void,
        pub last_ratio: f64,
        pub last_position: f64,
        pub error: c_int,
        pub channels: c_int,
        pub mode: c_int,
        pub callback_func: *const c_void,
        pub user_callback_data: *mut c_void,
        pub saved_frames: c_long,
        pub saved_data: *const f32,
        pub private_data: *mut c_void,
    }

    /// `LINEAR_DATA` = `ZOH_DATA`.
    #[repr(C)]
    #[derive(Debug)]
    pub struct InterpData {
        pub magic_marker: c_int,
        pub dirty: bool,
        pub in_count: c_long,
        pub in_used: c_long,
        pub out_count: c_long,
        pub out_gen: c_long,
        pub last_value: *mut f32,
    }

    /// `SINC_FILTER`.
    #[repr(C)]
    #[derive(Debug)]
    pub struct SincFilter {
        pub sinc_magic_marker: c_int,
        pub in_count: c_long,
        pub in_used: c_long,
        pub out_count: c_long,
        pub out_gen: c_long,
        pub coeff_half_len: c_int,
        pub index_inc: c_int,
        pub src_ratio: f64,
        pub input_index: f64,
        pub coeffs: *const f32,
        pub b_current: c_int,
        pub b_end: c_int,
        pub b_real_end: c_int,
        pub b_len: c_int,
        pub left_calc: [f64; 128],
        pub right_calc: [f64; 128],
        pub buffer: *mut f32,
    }

    /// `MAKE_MAGIC`.
    const fn magic(m: [u8; 6]) -> c_int {
        m[0] as c_int
            + ((m[1] as c_int) << 4)
            + ((m[2] as c_int) << 8)
            + ((m[3] as c_int) << 12)
            + ((m[4] as c_int) << 16)
            + ((m[5] as c_int) << 20)
    }
    pub const LINEAR_MAGIC_MARKER: c_int = magic(*b"linear");
    pub const ZOH_MAGIC_MARKER: c_int = magic(*b"srczoh");
    pub const SINC_MAGIC_MARKER: c_int = magic(*b" sinc ");
}

/// The public API with every symbol prefixed by `$p` (empty for the strict copy).
macro_rules! api {
    ($p:literal) => {
        use super::*;
        unsafe extern "C" {
            #[link_name = concat!($p, "src_new")]
            pub fn src_new(
                converter_type: c_int,
                channels: c_int,
                error: *mut c_int,
            ) -> *mut SrcState;
            #[link_name = concat!($p, "src_clone")]
            pub fn src_clone(orig: *mut SrcState, error: *mut c_int) -> *mut SrcState;
            #[link_name = concat!($p, "src_callback_new")]
            pub fn src_callback_new(
                func: SrcCallback,
                converter_type: c_int,
                channels: c_int,
                error: *mut c_int,
                cb_data: *mut c_void,
            ) -> *mut SrcState;
            #[link_name = concat!($p, "src_delete")]
            pub fn src_delete(state: *mut SrcState) -> *mut SrcState;
            #[link_name = concat!($p, "src_process")]
            pub fn src_process(state: *mut SrcState, data: *mut SrcData) -> c_int;
            #[link_name = concat!($p, "src_callback_read")]
            pub fn src_callback_read(
                state: *mut SrcState,
                src_ratio: c_double,
                frames: c_long,
                data: *mut f32,
            ) -> c_long;
            #[link_name = concat!($p, "src_simple")]
            pub fn src_simple(data: *mut SrcData, converter_type: c_int, channels: c_int) -> c_int;
            #[link_name = concat!($p, "src_get_name")]
            pub fn src_get_name(converter_type: c_int) -> *const c_char;
            #[link_name = concat!($p, "src_get_description")]
            pub fn src_get_description(converter_type: c_int) -> *const c_char;
            #[link_name = concat!($p, "src_get_version")]
            pub fn src_get_version() -> *const c_char;
            #[link_name = concat!($p, "src_set_ratio")]
            pub fn src_set_ratio(state: *mut SrcState, new_ratio: c_double) -> c_int;
            #[link_name = concat!($p, "src_get_channels")]
            pub fn src_get_channels(state: *mut SrcState) -> c_int;
            #[link_name = concat!($p, "src_reset")]
            pub fn src_reset(state: *mut SrcState) -> c_int;
            #[link_name = concat!($p, "src_is_valid_ratio")]
            pub fn src_is_valid_ratio(ratio: c_double) -> c_int;
            #[link_name = concat!($p, "src_error")]
            pub fn src_error(state: *mut SrcState) -> c_int;
            #[link_name = concat!($p, "src_strerror")]
            pub fn src_strerror(error: c_int) -> *const c_char;
            #[link_name = concat!($p, "src_short_to_float_array")]
            pub fn src_short_to_float_array(input: *const c_short, out: *mut f32, len: c_int);
            #[link_name = concat!($p, "src_float_to_short_array")]
            pub fn src_float_to_short_array(input: *const f32, out: *mut c_short, len: c_int);
            #[link_name = concat!($p, "src_int_to_float_array")]
            pub fn src_int_to_float_array(input: *const c_int, out: *mut f32, len: c_int);
            #[link_name = concat!($p, "src_float_to_int_array")]
            pub fn src_float_to_int_array(input: *const f32, out: *mut c_int, len: c_int);
        }
    };
}

mod strict {
    api!("");
}
pub use strict::*;

/// libsamplerate built with Debian's flags (the speed bar).
#[cfg(lsr_deb)]
pub mod deb {
    api!("deb_");
}

/// libsamplerate at `-O3 -march=x86-64-v3`, on aarch64 `-O3` (the fastest C, contracted: not
/// exact).
#[cfg(lsr_v3)]
pub mod v3 {
    api!("v3_");
}

/// The calls the oracle test and the benchmark drive, from one copy.
#[derive(Clone, Copy)]
pub struct Api {
    pub simple: unsafe extern "C" fn(*mut SrcData, c_int, c_int) -> c_int,
    pub new: unsafe extern "C" fn(c_int, c_int, *mut c_int) -> *mut SrcState,
    pub process: unsafe extern "C" fn(*mut SrcState, *mut SrcData) -> c_int,
    pub delete: unsafe extern "C" fn(*mut SrcState) -> *mut SrcState,
    pub clone: unsafe extern "C" fn(*mut SrcState, *mut c_int) -> *mut SrcState,
    pub reset: unsafe extern "C" fn(*mut SrcState) -> c_int,
    pub set_ratio: unsafe extern "C" fn(*mut SrcState, c_double) -> c_int,
    pub callback_read: unsafe extern "C" fn(*mut SrcState, c_double, c_long, *mut f32) -> c_long,
    pub s2f: unsafe extern "C" fn(*const c_short, *mut f32, c_int),
    pub f2s: unsafe extern "C" fn(*const f32, *mut c_short, c_int),
}

macro_rules! api_of {
    ($m:path) => {{
        use $m as m;
        Api {
            simple: m::src_simple,
            new: m::src_new,
            process: m::src_process,
            delete: m::src_delete,
            clone: m::src_clone,
            reset: m::src_reset,
            set_ratio: m::src_set_ratio,
            callback_read: m::src_callback_read,
            s2f: m::src_short_to_float_array,
            f2s: m::src_float_to_short_array,
        }
    }};
}

/// The strict oracle.
pub const STRICT: Api = api_of!(strict);
/// [`deb`], if built.
#[cfg(lsr_deb)]
pub const DEB: Option<Api> = Some(api_of!(deb));
#[cfg(not(lsr_deb))]
pub const DEB: Option<Api> = None;

/// [`v3`](mod@v3), if built and this CPU runs it (`-march=x86-64-v3` code: elsewhere it dies of
/// SIGILL).
#[must_use]
pub fn v3() -> Option<Api> {
    #[cfg(all(lsr_v3, target_arch = "aarch64"))]
    return Some(api_of!(v3));
    #[cfg(all(lsr_v3, target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("bmi2")
        && std::arch::is_x86_feature_detected!("f16c")
        && std::arch::is_x86_feature_detected!("movbe")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("lzcnt")
        && std::arch::is_x86_feature_detected!("xsave")
    {
        return Some(api_of!(v3));
    }
    #[cfg(not(all(lsr_v3, target_arch = "aarch64")))]
    None
}

/// An owned `SRC_STATE` of one copy ([`Api`]), freed on drop.
pub struct State {
    st: *mut SrcState,
    api: Api,
    channels: usize,
}

impl State {
    /// `src_new`: `converter` (`SRC_*`) over `channels`; the C's error code if it refuses.
    pub fn new(api: Api, converter: c_int, channels: usize) -> Result<Self, c_int> {
        let mut e = 0;
        // SAFETY: a plain constructor; the result is checked.
        let st = unsafe { (api.new)(converter, channels as c_int, &mut e) };
        if st.is_null() || e != 0 {
            return Err(e);
        }
        Ok(Self { st, api, channels })
    }

    /// `src_callback_new` (the strict copy): `cb` reads `data`.
    ///
    /// # Safety
    /// `data` stays valid for `cb` while the state lives, and `cb` upholds `src_callback_t`'s
    /// contract (its frames stay readable until the next call).
    pub unsafe fn callback_new(
        cb: SrcCallback,
        converter: c_int,
        channels: usize,
        data: *mut c_void,
    ) -> Result<Self, c_int> {
        let mut e = 0;
        // SAFETY: the caller's contract.
        let st = unsafe { src_callback_new(cb, converter, channels as c_int, &mut e, data) };
        if st.is_null() || e != 0 {
            return Err(e);
        }
        Ok(Self {
            st,
            api: STRICT,
            channels,
        })
    }

    /// `src_clone` (a callback state's clone shares its callback data).
    pub fn try_clone(&self) -> Result<Self, c_int> {
        let mut e = 0;
        // SAFETY: a live state.
        let st = unsafe { (self.api.clone)(self.st, &mut e) };
        if st.is_null() || e != 0 {
            return Err(e);
        }
        Ok(Self { st, ..*self })
    }

    /// `src_reset`.
    pub fn reset(&mut self) -> c_int {
        // SAFETY: a live state.
        unsafe { (self.api.reset)(self.st) }
    }

    /// `src_set_ratio`.
    pub fn set_ratio(&mut self, ratio: f64) -> c_int {
        // SAFETY: a live state.
        unsafe { (self.api.set_ratio)(self.st, ratio) }
    }

    /// `src_process` of the whole frames in `input` from frame `at` into `output`: the C's
    /// error code and frames used and generated. The frame before `at` is the one the linear
    /// converter may read (`src_linear.c` reads before `data_in`; at 0 it reads out of
    /// bounds, as the C does).
    pub fn process(
        &mut self,
        input: &[f32],
        at: usize,
        output: &mut [f32],
        ratio: f64,
        eoi: bool,
    ) -> (c_int, c_long, c_long) {
        let ch = self.channels;
        assert!(
            input.len().is_multiple_of(ch)
                && output.len().is_multiple_of(ch)
                && at * ch <= input.len()
        );
        let mut d = SrcData {
            data_in: input[at * ch..].as_ptr(),
            data_out: output.as_mut_ptr(),
            input_frames: (input.len() / ch - at) as c_long,
            output_frames: (output.len() / ch) as c_long,
            input_frames_used: -1,
            output_frames_gen: -1,
            end_of_input: c_int::from(eoi),
            src_ratio: ratio,
        };
        // SAFETY: `d` describes live buffers of the stated sizes; the state is live.
        let e = unsafe { (self.api.process)(self.st, &mut d) };
        (e, d.input_frames_used, d.output_frames_gen)
    }

    /// `src_callback_read` of `output.len() / channels` frames: the frames read.
    pub fn callback_read(&mut self, ratio: f64, output: &mut [f32]) -> c_long {
        let frames = (output.len() / self.channels) as c_long;
        // SAFETY: `output` holds the frames; a callback state's data is live (`callback_new`).
        unsafe { (self.api.callback_read)(self.st, ratio, frames, output.as_mut_ptr()) }
    }

    /// The C's whole state (`SRC_STATE`), for comparisons.
    pub fn raw(&self) -> &internal::SrcStateRaw {
        // SAFETY: SrcStateRaw mirrors `struct SRC_STATE_tag` (checked by the magic markers).
        unsafe { &*self.st.cast::<internal::SrcStateRaw>() }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        // SAFETY: from src_new/src_clone/src_callback_new, freed once.
        unsafe { (self.api.delete)(self.st) };
    }
}
