//! The process's private bytes around the boot video (`PrivateUsage`, the
//! commit charge): just before it starts and at its peak while it plays,
//! looked at each present, and said once at the end, for either path (the
//! frames decoded on the processor, or the file decoded on the card).

/// The process's private bytes now, if the system says.
fn private_bytes() -> Option<u64> {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS_EX { cb: size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32, ..Default::default() };
    // SAFETY: our own process and the extended counters, of the size given.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast::<PROCESS_MEMORY_COUNTERS>(), c.cb) };
    (ok != 0).then_some(c.PrivateUsage as u64)
}

/// The private bytes before the video, and the most since.
#[derive(Clone, Copy, Debug)]
pub(super) struct Private {
    before: Option<u64>,
    peak: u64,
}

impl Private {
    /// Now, just before the video starts.
    pub(super) fn before() -> Private {
        Private::from(private_bytes())
    }

    /// Counted from `before` bytes (`None`: the system did not say).
    fn from(before: Option<u64>) -> Private {
        Private { before, peak: before.unwrap_or(0) }
    }

    /// A present while it plays: the peak kept.
    pub(super) fn look(&mut self) {
        self.saw(private_bytes());
    }

    /// The private bytes `now` (if the system said), into the peak.
    fn saw(&mut self, now: Option<u64>) {
        if let Some(now) = now {
            self.peak = self.peak.max(now);
        }
    }

    /// Bytes more at the peak than before (negative: fewer); `None` if the system did not say.
    pub(super) fn more(&self) -> Option<i64> {
        self.before.map(|b| self.peak as i64 - b as i64)
    }

    /// The one line at the end: "boot video: N MB more while it played".
    pub(super) fn say(mut self, video: &str, path: &str) {
        self.look();
        let mb = |b: i64| b as f64 / f64::from(1u32 << 20);
        match (self.before, self.more()) {
            (Some(before), Some(more)) => tracing::info!(
                video = %video,
                path,
                before_mb = format!("{:.1}", mb(before as i64)),
                peak_mb = format!("{:.1}", mb(self.peak as i64)),
                "boot video: {:.1} MB more while it played",
                mb(more)
            ),
            _ => tracing::info!(video = %video, path, "boot video: the private bytes were not known"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bookkeeping, on given numbers: the process's private bytes are
    /// the whole process's, which tests running beside this one raise and
    /// lower at any moment (a 64 MB buffer freed on another thread between
    /// `before` and `look` made "64 MB held" read as less, run in parallel).
    #[test]
    fn the_peak_is_kept_and_counted_from_before() {
        const MB: u64 = 1 << 20;
        let mut private = Private::from(Some(100 * MB));
        private.saw(Some(164 * MB));
        private.saw(Some(120 * MB));
        private.saw(None);
        assert_eq!(private.more(), Some(64 * MB as i64), "the peak, not the last look");
        let mut fewer = Private::from(Some(100 * MB));
        fewer.saw(Some(90 * MB));
        assert_eq!(fewer.more(), Some(0), "the peak starts at before");
        let mut unknown = Private::from(None);
        unknown.saw(Some(10 * MB));
        assert_eq!(unknown.more(), None, "nothing counted without a before");
        unknown.say("test", "frames");
    }

    /// The system's own numbers: known, and never below before (whatever
    /// other tests allocate or free meanwhile).
    #[test]
    fn the_system_says_the_private_bytes() {
        assert!(private_bytes().is_some_and(|b| b > 0), "the system says");
        let mut private = Private::before();
        let held: Vec<u8> = vec![1; 16 << 20];
        private.look();
        drop(std::hint::black_box(held));
        assert!(private.more().is_some_and(|more| more >= 0), "{:?}", private.more());
        private.say("test", "frames");
    }
}
