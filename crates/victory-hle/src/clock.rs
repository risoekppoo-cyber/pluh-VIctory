//! Opt-in guest monotonic clock freeze / stall clamping (`VICTORY_CAPTURE_FREEZE=1`).
//!
//! Prevents the title's internal 30-second GPU hang watchdog from terminating it
//! during slow PIX / Nsight Graphics / RenderDoc frame captures or GBV stalls without
//! relying on fragile binary patches.
//!
//! When `VICTORY_CAPTURE_FREEZE` is unset (the default), guest `QueryPerformanceCounter`
//! and `GetTickCount64` calls pass straight through to the host Windows APIs with zero
//! clock modification.

#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Whether `VICTORY_CAPTURE_FREEZE` is enabled (`1`, `true`, `yes`, `on`).
#[inline]
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_CAPTURE_FREEZE").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    })
}

/// Real-time gap threshold (in milliseconds) above which a single pause is treated as
/// an external profiler/capture stall and clamped smoothly to `CLAMP_STEP_MS` (default: 500 ms).
fn stall_threshold_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_CAPTURE_FREEZE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(500)
            .max(50)
    })
}

const CLAMP_STEP_MS: u64 = 16;

#[derive(Default)]
struct ClockCore {
    in_flight: bool,
    last_qpc_raw: Option<i64>,
    qpc_offset: i64,
    qpc_frozen_at: i64,
    qpc_epsilon: i64,
    last_tick_raw: Option<u64>,
    tick_offset: u64,
    tick_frozen_at: u64,
    tick_epsilon: u64,
}

impl ClockCore {
    fn begin_freeze(&mut self, raw_qpc: i64, raw_tick: u64) {
        if !self.in_flight {
            self.in_flight = true;
            self.qpc_frozen_at = raw_qpc.saturating_sub(self.qpc_offset);
            self.qpc_epsilon = 0;
            self.tick_frozen_at = raw_tick.saturating_sub(self.tick_offset);
            self.tick_epsilon = 0;
            self.last_qpc_raw = Some(raw_qpc);
            self.last_tick_raw = Some(raw_tick);
        }
    }

    fn end_freeze(&mut self, raw_qpc: i64, raw_tick: u64) {
        if self.in_flight {
            let target_qpc = self.qpc_frozen_at.saturating_add(self.qpc_epsilon);
            self.qpc_offset = raw_qpc.saturating_sub(target_qpc);
            self.last_qpc_raw = Some(raw_qpc);

            let target_tick = self.tick_frozen_at.saturating_add(self.tick_epsilon);
            self.tick_offset = raw_tick.saturating_sub(target_tick);
            self.last_tick_raw = Some(raw_tick);

            self.in_flight = false;
        }
    }

    fn sample_qpc(&mut self, raw: i64, freq: i64, threshold_ms: u64) -> i64 {
        if self.in_flight {
            // Tiny strictly monotonic progression so zero-delta divides never NaN.
            self.qpc_epsilon = self.qpc_epsilon.saturating_add(1);
            return self.qpc_frozen_at.saturating_add(self.qpc_epsilon);
        }
        if let Some(prev) = self.last_qpc_raw
            && freq > 0
        {
            let delta = raw.saturating_sub(prev);
            let threshold_ticks = (freq as i128 * i128::from(threshold_ms) / 1000) as i64;
            let clamp_ticks = ((freq as i128 * i128::from(CLAMP_STEP_MS) / 1000) as i64).max(1);
            if delta > threshold_ticks {
                self.qpc_offset = self
                    .qpc_offset
                    .saturating_add(delta.saturating_sub(clamp_ticks));
            }
        }
        self.last_qpc_raw = Some(raw);
        raw.saturating_sub(self.qpc_offset)
    }

    fn sample_tick64(&mut self, raw: u64, threshold_ms: u64) -> u64 {
        if self.in_flight {
            self.tick_epsilon = self.tick_epsilon.saturating_add(1);
            return self.tick_frozen_at.saturating_add(self.tick_epsilon);
        }
        if let Some(prev) = self.last_tick_raw {
            let delta = raw.saturating_sub(prev);
            if delta > threshold_ms {
                self.tick_offset = self
                    .tick_offset
                    .saturating_add(delta.saturating_sub(CLAMP_STEP_MS));
            }
        }
        self.last_tick_raw = Some(raw);
        raw.saturating_sub(self.tick_offset)
    }
}

fn core() -> &'static Mutex<ClockCore> {
    static CORE: OnceLock<Mutex<ClockCore>> = OnceLock::new();
    CORE.get_or_init(|| Mutex::new(ClockCore::default()))
}

static FREEZE_DEPTH: AtomicU32 = AtomicU32::new(0);
static CAPTURE_IN_FLIGHT: AtomicBool = AtomicBool::new(false);
static QPC_FREQ: AtomicI64 = AtomicI64::new(0);
static LAST_FROZEN_LOG: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
fn host_qpc() -> i64 {
    let mut v = 0i64;
    // SAFETY: valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut v) };
    v
}

#[cfg(not(windows))]
fn host_qpc() -> i64 {
    0
}

#[cfg(windows)]
fn host_qpc_freq() -> i64 {
    let cached = QPC_FREQ.load(Ordering::Relaxed);
    if cached > 0 {
        return cached;
    }
    let mut f = 0i64;
    // SAFETY: valid out pointer.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
    if f > 0 {
        QPC_FREQ.store(f, Ordering::Relaxed);
    }
    f
}

#[cfg(not(windows))]
fn host_qpc_freq() -> i64 {
    10_000_000
}

#[cfg(windows)]
fn host_tick64() -> u64 {
    // SAFETY: plain Windows timer query.
    unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount64() }
}

#[cfg(not(windows))]
fn host_tick64() -> u64 {
    0
}

/// Explicitly freezes guest clock progression (e.g., around a programmatic capture or
/// heavy GBV/replay stall). Nestable; must be paired with [`end_freeze`].
pub fn begin_freeze() {
    if !enabled() {
        return;
    }
    if FREEZE_DEPTH.fetch_add(1, Ordering::AcqRel) == 0 {
        let qpc = host_qpc();
        let tick = host_tick64();
        core()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .begin_freeze(qpc, tick);
        CAPTURE_IN_FLIGHT.store(true, Ordering::Release);
        if LAST_FROZEN_LOG.fetch_add(1, Ordering::Relaxed) < 4 {
            tracing::info!("VICTORY_CAPTURE_FREEZE: guest monotonic clock frozen for capture");
        }
    }
}

/// Resumes guest clock progression smoothly, absorbing the real elapsed time into the
/// clock offset so watchdogs never see a multi-second jump.
pub fn end_freeze() {
    if !enabled() {
        return;
    }
    if FREEZE_DEPTH.fetch_sub(1, Ordering::AcqRel) == 1 {
        let qpc = host_qpc();
        let tick = host_tick64();
        core()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .end_freeze(qpc, tick);
        CAPTURE_IN_FLIGHT.store(false, Ordering::Release);
    }
}

/// RAII guard for [`begin_freeze`] / [`end_freeze`].
pub struct FreezeGuard {
    active: bool,
}

impl FreezeGuard {
    pub fn enter() -> Self {
        let active = enabled();
        if active {
            begin_freeze();
        }
        Self { active }
    }
}

impl Drop for FreezeGuard {
    fn drop(&mut self) {
        if self.active {
            end_freeze();
        }
    }
}

/// Guest-visible `QueryPerformanceCounter` (pass-through unless `VICTORY_CAPTURE_FREEZE=1`).
pub extern "system" fn QueryPerformanceCounter(out: *mut i64) -> i32 {
    if out.is_null() {
        return 0;
    }
    if !enabled() {
        #[cfg(windows)]
        // SAFETY: passing the title's valid non-null pointer straight to Win32.
        return unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(out) };
        #[cfg(not(windows))]
        {
            // SAFETY: non-null pointer checked above.
            unsafe { *out = 0 };
            return 1;
        }
    }
    let raw = host_qpc();
    let freq = host_qpc_freq();
    let adjusted = core()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .sample_qpc(raw, freq, stall_threshold_ms());
    // SAFETY: non-null out pointer checked above.
    unsafe { *out = adjusted };
    1
}

/// Guest-visible `GetTickCount64` (pass-through unless `VICTORY_CAPTURE_FREEZE=1`).
pub extern "system" fn GetTickCount64() -> u64 {
    let raw = host_tick64();
    if !enabled() {
        return raw;
    }
    core()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .sample_tick64(raw, stall_threshold_ms())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_freeze_prevents_watchdog_jump_and_stays_monotonic() {
        let mut c = ClockCore::default();
        let freq = 10_000_000i64; // 10 MHz
        let t0 = c.sample_qpc(100_000_000, freq, 500);
        assert_eq!(t0, 100_000_000);

        // Freeze at 10.0s real time; simulate 25 seconds passing during a PIX capture.
        c.begin_freeze(100_000_000, 10_000);
        let f1 = c.sample_qpc(200_000_000, freq, 500);
        let f2 = c.sample_qpc(350_000_000, freq, 500);
        assert_eq!(f1, 100_000_001);
        assert_eq!(f2, 100_000_002);

        let k1 = c.sample_tick64(25_000, 500);
        assert_eq!(k1, 10_001);

        // Resume at 35.0s real time; next tick 10ms later must advance by 10ms, NOT 25s.
        c.end_freeze(350_000_000, 35_000);
        let after_qpc = c.sample_qpc(350_100_000, freq, 500);
        assert_eq!(after_qpc, 100_100_002);
        let after_tick = c.sample_tick64(35_010, 500);
        assert_eq!(after_tick, 10_011);
    }

    #[test]
    fn automatic_stall_clamp_absorbs_external_capture_pause() {
        let mut c = ClockCore::default();
        let freq = 10_000_000i64;
        assert_eq!(c.sample_qpc(10_000_000, freq, 500), 10_000_000);
        // External PIX UI freezes process for 20 seconds (200_000_000 ticks).
        let clamped = c.sample_qpc(210_000_000, freq, 500);
        // Should advance by only 16 ms (160_000 ticks), not 20 seconds!
        assert_eq!(clamped, 10_160_000);
        // Subsequent normal 16ms frame advances normally.
        assert_eq!(c.sample_qpc(210_160_000, freq, 500), 10_320_000);

        // Same for GetTickCount64.
        assert_eq!(c.sample_tick64(1_000, 500), 1_000);
        assert_eq!(c.sample_tick64(21_000, 500), 1_016);
        assert_eq!(c.sample_tick64(21_016, 500), 1_032);
    }
}
