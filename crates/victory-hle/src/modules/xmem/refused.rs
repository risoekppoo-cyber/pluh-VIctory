//! Memory the host refuses the title: one warning per refusal, for every
//! path that answers the title's allocation calls (`XMemVirtualAlloc`,
//! `XMemAllocatePhysicalPages`, the commits behind its mappings,
//! `XMemAllocDefault`, `ApuAlloc`, the title's `VirtualAlloc` when we pass
//! it through). The first [`FULL`] are said in full, then one count every
//! [`EVERY`] with the latest one. Nothing is done unless a call fails.

use std::fmt::Display;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{ERROR_COMMITMENT_LIMIT, ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY};
use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, PERFORMANCE_INFORMATION};

/// Refusals said in full.
const FULL: u64 = 10;
/// After those, a count at most this often.
const EVERY: Duration = Duration::from_secs(10);

/// Refusals since the start (for tests and the count).
pub(crate) static REFUSED: AtomicU64 = AtomicU64::new(0);

/// What has been said.
#[derive(Default)]
struct Limiter {
    seen: u64,
    /// Refusals not said since the last line.
    unsaid: u64,
    said_at: Option<Instant>,
}

#[derive(Debug, PartialEq, Eq)]
enum Say {
    /// In full.
    Line,
    /// A count: refusals since the last line (this one included), all.
    Count(u64, u64),
    Nothing,
}

impl Limiter {
    fn admit(&mut self, now: Instant) -> Say {
        self.seen += 1;
        if self.seen <= FULL {
            self.said_at = Some(now);
            return Say::Line;
        }
        self.unsaid += 1;
        match self.said_at {
            Some(at) if now.duration_since(at) < EVERY => Say::Nothing,
            _ => {
                self.said_at = Some(now);
                Say::Count(std::mem::take(&mut self.unsaid), self.seen)
            }
        }
    }
}

static LIMITER: Mutex<Limiter> = Mutex::new(Limiter { seen: 0, unsaid: 0, said_at: None });

/// The host's error, named where it is about memory.
fn error_text(error: Option<i32>) -> String {
    let Some(code) = error else {
        return "no error code (a heap allocation)".to_owned();
    };
    let name = match code as u32 {
        ERROR_COMMITMENT_LIMIT => "ERROR_COMMITMENT_LIMIT",
        ERROR_NOT_ENOUGH_MEMORY => "ERROR_NOT_ENOUGH_MEMORY",
        ERROR_OUTOFMEMORY => "ERROR_OUTOFMEMORY",
        _ => "",
    };
    let text = std::io::Error::from_raw_os_error(code);
    if name.is_empty() { format!("error {code} ({text})") } else { format!("{name} ({code}: {text})") }
}

/// The system's commit still available and its limit, MiB.
fn commit_available() -> Option<(u64, u64)> {
    let mut info = PERFORMANCE_INFORMATION { cb: size_of::<PERFORMANCE_INFORMATION>() as u32, ..Default::default() };
    // SAFETY: the buffer and size describe a writable PERFORMANCE_INFORMATION.
    if unsafe { K32GetPerformanceInfo(&mut info, info.cb) } == 0 {
        return None;
    }
    let mib = |pages: usize| (pages as u64 * info.PageSize as u64) >> 20;
    Some((mib(info.CommitLimit.saturating_sub(info.CommitTotal)), mib(info.CommitLimit)))
}

/// The line of one refusal.
fn line(call: &str, size: usize, asked: &dyn Display, error: Option<i32>, commit: Option<(u64, u64)>) -> String {
    let commit = match commit {
        Some((available, limit)) => format!("system commit available {available} MiB of {limit} MiB"),
        None => "system commit unknown".to_owned(),
    };
    format!("the host refused the title's {call}: {size} bytes, {asked}; {}; {commit}", error_text(error))
}

/// One refusal through `limiter`, said to `say`.
fn note(limiter: &Mutex<Limiter>, now: Instant, text: impl FnOnce() -> String, say: impl FnOnce(String)) {
    let admitted = limiter.lock().unwrap_or_else(|e| e.into_inner()).admit(now);
    match admitted {
        Say::Line => say(text()),
        Say::Count(since, all) => say(format!(
            "{since} more allocations refused the title in the last {} s or more ({all} since the start); the latest: {}",
            EVERY.as_secs(),
            text()
        )),
        Say::Nothing => {}
    }
}

/// The host refused `size` bytes the title asked for through `call`, with
/// `asked` (its protection, flags or memory type); `error`: the host's error
/// code (`GetLastError`, read by the caller right after the failed call),
/// `None` where there is none (a heap allocation). The host's error stays
/// the thread's last error, for the title to read.
pub(crate) fn refused(call: &str, size: usize, asked: impl Display, error: Option<i32>) {
    REFUSED.fetch_add(1, Ordering::Relaxed);
    note(&LIMITER, Instant::now(), || line(call, size, &asked, error, commit_available()), |l| tracing::warn!("{l}"));
    if let Some(code) = error {
        // SAFETY: a plain call.
        unsafe { windows_sys::Win32::Foundation::SetLastError(code as u32) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A constructed refusal is said once, with the call, the size, what was
    /// asked, the error by name and the commit left.
    #[test]
    fn a_refusal_is_said_once_with_its_error_and_size() {
        let limiter = Mutex::new(Limiter::default());
        let mut said = Vec::new();
        note(
            &limiter,
            Instant::now(),
            || line("XMemVirtualAlloc", 4096, &"protection 0x2404", Some(ERROR_COMMITMENT_LIMIT as i32), Some((3685, 65536))),
            |l| said.push(l),
        );
        assert_eq!(said.len(), 1);
        let l = &said[0];
        for part in ["XMemVirtualAlloc", "4096 bytes", "protection 0x2404", "ERROR_COMMITMENT_LIMIT (1455", "available 3685 MiB of 65536 MiB"] {
            assert!(l.contains(part), "{part}: {l}");
        }
        assert!(error_text(Some(ERROR_NOT_ENOUGH_MEMORY as i32)).starts_with("ERROR_NOT_ENOUGH_MEMORY (8"));
        assert!(error_text(Some(87)).starts_with("error 87"));
        assert!(error_text(None).contains("no error code"));
    }

    /// Ten in full, then nothing until ten seconds after the last line, then
    /// a count of those not said.
    #[test]
    fn after_ten_a_count_every_ten_seconds() {
        let mut limiter = Limiter::default();
        let start = Instant::now();
        for _ in 0..FULL {
            assert_eq!(limiter.admit(start), Say::Line);
        }
        assert_eq!(limiter.admit(start + Duration::from_secs(1)), Say::Nothing);
        assert_eq!(limiter.admit(start + Duration::from_secs(9)), Say::Nothing);
        assert_eq!(limiter.admit(start + Duration::from_secs(10)), Say::Count(3, FULL + 3));
        assert_eq!(limiter.admit(start + Duration::from_secs(11)), Say::Nothing);
        assert_eq!(limiter.admit(start + Duration::from_secs(25)), Say::Count(2, FULL + 5));
    }

    /// The real path: an address range the host cannot give is refused,
    /// counted, and the title gets a null.
    #[test]
    fn a_virtual_allocation_the_host_refuses_is_noted() {
        let before = REFUSED.load(Ordering::Relaxed);
        // More than the 40-bit window holds.
        let p = super::super::XMemVirtualAlloc(std::ptr::null_mut(), 1 << 41, super::super::MEM_RESERVE, 3, 0x04);
        assert!(p.is_null());
        assert!(REFUSED.load(Ordering::Relaxed) > before);
    }
}
