//! A target dump of a frame asked for while the title runs
//! (`VICTORY_DUMP_TRIGGER=<path>`; diagnostics builds).
//!
//! The frames [`super::listed`] names are named before the run starts, and
//! the faults chased come and go: whoever watches the run asks for "the next
//! frame" while the fault is on screen, by making a file at `<path>`. At a
//! present, at most once a second, the file is looked for; one found is
//! renamed `<path>.taken-<n>` (kept, as the record of the request) and frame
//! `n`, the one after next, is listed: its picture, its `frame-<n>-ops.txt`
//! and, with `VICTORY_DUMP_TARGETS=1`, its targets are saved in the
//! `VICTORY_CAPTURE` folder. (The next frame may be recorded in part already:
//! its ops and targets would lack their start.)
//!
//! Unset, nothing is looked for and nothing changes: one `OnceLock` read a
//! present.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How often the file is looked for.
const LOOK_EVERY: Duration = Duration::from_secs(1);

/// The file that asks for a dump, and the frames it asked for.
pub(super) struct Trigger {
    path: PathBuf,
    /// When the file was last looked for (`None`: not yet), and the slot of
    /// `asked` the next frame asked for goes to.
    look: Mutex<(Option<Instant>, usize)>,
    /// The frames asked for (`u64::MAX`: a free slot). Each is two presents
    /// ahead of its request and the file is looked for at most once a
    /// present, so no more than two are pending at a time.
    asked: [AtomicU64; 4],
    /// Whether a file found and not renamed has been reported.
    stuck: AtomicBool,
}

impl Trigger {
    /// The trigger a value of `VICTORY_DUMP_TRIGGER` names: none if it is
    /// unset or empty.
    pub(super) fn from_var(value: Option<&OsStr>) -> Option<Self> {
        let path = PathBuf::from(value.filter(|v| !v.is_empty())?);
        Some(Self {
            path,
            look: Mutex::new((None, 0)),
            asked: std::array::from_fn(|_| AtomicU64::new(u64::MAX)),
            stuck: AtomicBool::new(false),
        })
    }

    /// The file's name, for the log: not its folder (a path can name the
    /// user).
    fn name(&self) -> std::borrow::Cow<'_, str> {
        self.path.file_name().unwrap_or_default().to_string_lossy()
    }

    /// At a present, with `presented` frames presented, at `now`: if a
    /// second has passed since the file was last looked for, it is looked
    /// for; one found is renamed and the frame after next asked for. That
    /// frame, if one is.
    fn at_present(&self, presented: u64, now: Instant) -> Option<u64> {
        let mut look = self.look.lock().unwrap_or_else(|e| e.into_inner());
        if look
            .0
            .is_some_and(|last| now.saturating_duration_since(last) < LOOK_EVERY)
        {
            return None;
        }
        look.0 = Some(now);
        if !std::fs::metadata(&self.path).is_ok_and(|m| m.is_file()) {
            return None;
        }
        let frame = presented + 2;
        // Not renamed, it would be found again every second: then nothing is
        // asked for until it is (an editor may still hold it open).
        if let Err(error) = std::fs::rename(&self.path, taken_name(&self.path, frame)) {
            if !self.stuck.swap(true, Relaxed) {
                tracing::warn!(
                    %error,
                    file = %self.name(),
                    "a target dump was asked for, but its file could not be renamed: none is taken until it can be (tried again every second)"
                );
            }
            return None;
        }
        self.asked[look.1 % self.asked.len()].store(frame, Relaxed);
        look.1 += 1;
        tracing::info!("target dump asked for by {}: frame {frame}", self.name());
        Some(frame)
    }

    /// Whether frame `n` was asked for.
    pub(super) fn asked(&self, n: u64) -> bool {
        n != u64::MAX && self.asked.iter().any(|a| a.load(Relaxed) == n)
    }
}

/// `<path>.taken-<frame>`; if that is there already (left by an earlier
/// run), the first of `-2`, `-3`, ... after it that is not: a rename would
/// replace it.
fn taken_name(path: &Path, frame: u64) -> PathBuf {
    let with = |suffix: String| {
        let mut name = path.as_os_str().to_owned();
        name.push(suffix);
        PathBuf::from(name)
    };
    let mut taken = with(format!(".taken-{frame}"));
    for k in 2..1000 {
        if !taken.exists() {
            break;
        }
        taken = with(format!(".taken-{frame}-{k}"));
    }
    taken
}

/// The trigger, if `VICTORY_DUMP_TRIGGER` names a file.
pub(super) fn trigger() -> Option<&'static Trigger> {
    static TRIGGER: OnceLock<Option<Trigger>> = OnceLock::new();
    TRIGGER
        .get_or_init(|| {
            let trigger = Trigger::from_var(std::env::var_os("VICTORY_DUMP_TRIGGER").as_deref());
            if let Some(t) = &trigger {
                tracing::info!(
                    "VICTORY_DUMP_TRIGGER: making the file {} asks for a target dump of the frame after next (looked for once a second)",
                    t.name()
                );
            }
            trigger
        })
        .as_ref()
}

/// At a present, after it is counted: the file is looked for, once a second.
pub(crate) fn at_present() {
    look(trigger(), crate::queue::presented, Instant::now);
}

/// [`at_present`], of `trigger`, with the count of frames presented and the
/// clock (neither read without a trigger): the frame asked for, if one is.
fn look(
    trigger: Option<&Trigger>,
    presented: impl FnOnce() -> u64,
    clock: impl FnOnce() -> Instant,
) -> Option<u64> {
    let frame = trigger?.at_present(presented(), clock())?;
    if !super::dump_on() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            if super::folder().is_none() {
                tracing::warn!(
                    "a target dump was asked for, but nothing of it is saved: its picture and ops need VICTORY_CAPTURE=<folder>, its targets VICTORY_DUMP_TARGETS=1 too"
                );
            } else {
                tracing::warn!(
                    "a target dump was asked for: its picture and ops are saved, its targets only with VICTORY_DUMP_TARGETS=1"
                );
            }
        });
    }
    Some(frame)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::ffi::OsStr;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use super::super::listed_by;
    use super::{LOOK_EVERY, Trigger, look};

    /// A trigger on `dump-now` in `dir`, and that path.
    fn trigger_in(dir: &Path) -> (Trigger, PathBuf) {
        let path = dir.join("dump-now");
        (Trigger::from_var(Some(path.as_os_str())).unwrap(), path)
    }

    /// The frames of `0..200` [`listed_by`] answers yes for, with no other
    /// list than `trigger`'s.
    fn listed(trigger: Option<&Trigger>) -> Vec<u64> {
        (0..200)
            .filter(|&n| listed_by(n, &[], &[], u64::MAX, trigger))
            .collect()
    }

    /// The names in `dir`, sorted.
    fn names(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_trigger_file_lists_the_frame_after_next_and_is_renamed() {
        let dir = tempfile::tempdir().unwrap();
        let (trigger, path) = trigger_in(dir.path());
        std::fs::write(&path, b"").unwrap();
        let now = Instant::now();
        assert_eq!(look(Some(&trigger), || 40, || now), Some(42));
        assert_eq!(listed(Some(&trigger)), [42]);
        // Renamed, not deleted.
        assert_eq!(names(dir.path()), ["dump-now.taken-42"]);
        // Not taken again a second later.
        assert_eq!(look(Some(&trigger), || 41, || now + LOOK_EVERY), None);
        assert_eq!(listed(Some(&trigger)), [42]);
    }

    #[test]
    fn no_trigger_file_lists_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let (trigger, _) = trigger_in(dir.path());
        let now = Instant::now();
        for (frame, second) in (40..44).zip(0..) {
            assert_eq!(
                look(Some(&trigger), || frame, || now + LOOK_EVERY * second),
                None
            );
        }
        assert_eq!(listed(Some(&trigger)), [0u64; 0]);
        assert_eq!(names(dir.path()), [""; 0]);
    }

    #[test]
    fn unset_makes_no_check() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dump-now");
        std::fs::write(&path, b"").unwrap();
        for unset in [None, Some(OsStr::new(""))] {
            let trigger = Trigger::from_var(unset);
            assert!(trigger.is_none());
            // Neither the count of frames nor the clock is read.
            let read = Cell::new(false);
            let presented = || {
                read.set(true);
                40
            };
            let clock = || {
                read.set(true);
                Instant::now()
            };
            assert_eq!(look(trigger.as_ref(), presented, clock), None);
            assert!(!read.get());
            assert_eq!(listed(trigger.as_ref()), [0u64; 0]);
        }
        // The file is where it was.
        assert_eq!(names(dir.path()), ["dump-now"]);
    }

    #[test]
    fn the_file_is_looked_for_once_a_second() {
        let dir = tempfile::tempdir().unwrap();
        let (trigger, path) = trigger_in(dir.path());
        let now = Instant::now();
        assert_eq!(look(Some(&trigger), || 10, || now), None);
        std::fs::write(&path, b"").unwrap();
        // Within the second of the last look: not looked for.
        assert_eq!(
            look(Some(&trigger), || 11, || now + Duration::from_millis(999)),
            None
        );
        assert_eq!(names(dir.path()), ["dump-now"]);
        assert_eq!(look(Some(&trigger), || 12, || now + LOOK_EVERY), Some(14));
        // Asked for again before frame 14 is presented (slow frames): both
        // are listed.
        std::fs::write(&path, b"").unwrap();
        assert_eq!(
            look(Some(&trigger), || 13, || now + LOOK_EVERY * 2),
            Some(15)
        );
        assert_eq!(listed(Some(&trigger)), [14, 15]);
        assert_eq!(
            names(dir.path()),
            ["dump-now.taken-14", "dump-now.taken-15"]
        );
    }

    #[test]
    fn a_taken_file_left_by_an_earlier_run_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let (trigger, path) = trigger_in(dir.path());
        std::fs::write(dir.path().join("dump-now.taken-42"), b"earlier").unwrap();
        std::fs::write(&path, b"now").unwrap();
        assert_eq!(look(Some(&trigger), || 40, Instant::now), Some(42));
        assert_eq!(
            names(dir.path()),
            ["dump-now.taken-42", "dump-now.taken-42-2"]
        );
        assert_eq!(
            std::fs::read(dir.path().join("dump-now.taken-42")).unwrap(),
            b"earlier"
        );
        assert_eq!(
            std::fs::read(dir.path().join("dump-now.taken-42-2")).unwrap(),
            b"now"
        );
    }
}
