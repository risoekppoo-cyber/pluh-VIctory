//! Clocks: milliseconds since start, the coarse tick, and frame-and-time moments.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}
