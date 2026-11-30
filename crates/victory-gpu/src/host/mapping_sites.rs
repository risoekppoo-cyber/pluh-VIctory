//! Optional allocation attribution for a bounded run of presented frames.
use std::panic::Location;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

const PENDING: u8 = 0;
const ACTIVE: u8 = 1;
const DONE: u8 = 2;
const SITES: usize = 128;
const FRAMES: usize = 192;
const PRINTED: usize = 8;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Lane {
    Submit,
    List,
    Relay,
    Other,
}

impl Lane {
    fn current() -> Self {
        match std::thread::current().name() {
            Some("victory-submit") => Self::Submit,
            Some("victory-relay") => Self::Relay,
            Some(s) if s.starts_with("victory-list-") => Self::List,
            _ => Self::Other,
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) struct Site {
    kind: &'static str,
    file: &'static str,
    line: u32,
    lane: Lane,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Counts {
    resident: u64,
    resident_us: u64,
    mapped: u64,
    mapped_us: u64,
    checkpoints: u64,
    sizes: Option<(u64, u64)>,
}

impl Counts {
    fn add(&mut self, c: Self) {
        self.resident += c.resident;
        self.resident_us += c.resident_us;
        self.mapped += c.mapped;
        self.mapped_us += c.mapped_us;
        self.checkpoints += c.checkpoints;
        if let Some((lo, hi)) = c.sizes {
            self.sizes = Some(self.sizes.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
        }
    }

    fn cost(&self) -> u64 {
        self.resident_us + self.mapped_us
    }
}

impl std::fmt::Display for Counts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "resident={}/{}us,mapped={}/{}us,checkpoints={}",
            self.resident, self.resident_us, self.mapped, self.mapped_us, self.checkpoints
        )?;
        if let Some((lo, hi)) = self.sizes {
            write!(f, ",bytes={lo}..{hi}")?;
        }
        Ok(())
    }
}

pub(super) enum Operation {
    Resident,
    Mapping(bool),
}

#[derive(Default)]
pub(super) struct Window {
    all: Counts,
    submit: Counts,
    sites: Vec<(Site, Counts)>,
}

impl Window {
    fn note(&mut self, key: Site, op: Operation, us: u64, bytes: Option<u64>) {
        let mut delta = Counts {
            sizes: bytes.map(|n| (n, n)),
            ..Default::default()
        };
        match op {
            Operation::Resident => {
                delta.resident = 1;
                delta.resident_us = us;
            }
            Operation::Mapping(checkpoint) => {
                delta.mapped = 1;
                delta.mapped_us = us;
                delta.checkpoints = u64::from(checkpoint);
            }
        }
        self.all.add(delta);
        if key.lane == Lane::Submit {
            self.submit.add(delta);
        }
        if let Some((_, counts)) = self.sites.iter_mut().find(|(s, _)| *s == key) {
            counts.add(delta);
        } else if self.sites.len() < SITES {
            self.sites.push((key, delta));
        }
    }

    fn order(&mut self) {
        self.sites
            .sort_unstable_by_key(|(_, c)| std::cmp::Reverse(c.cost()));
    }
}

impl std::fmt::Display for Window {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "all[{}] submit[{}]", self.all, self.submit)?;
        let submitted = self.sites.iter().position(|(s, _)| s.lane == Lane::Submit);
        let mut shown = Counts::default();
        for (i, (s, c)) in self.sites.iter().enumerate() {
            if i >= PRINTED && Some(i) != submitted {
                continue;
            }
            shown.add(*c);
            write!(f, " | {:?} {} {}:{} [{}]", s.lane, s.kind, s.file, s.line, c)?;
        }
        write!(
            f,
            " | unlisted resident={}/{}us,mapped={}/{}us,checkpoints={}",
            self.all.resident - shown.resident,
            self.all.resident_us - shown.resident_us,
            self.all.mapped - shown.mapped,
            self.all.mapped_us - shown.mapped_us,
            self.all.checkpoints - shown.checkpoints
        )
    }
}

#[derive(Default)]
struct Rolling {
    number: usize,
    window: Window,
}
impl Rolling {
    fn end(&mut self) -> (usize, Window) {
        self.number += 1;
        (self.number, std::mem::take(&mut self.window))
    }
}
static STATE: AtomicU8 = AtomicU8::new(PENDING);
static DATA: Mutex<Rolling> = Mutex::new(Rolling {
    number: 0,
    window: Window {
        all: ZERO,
        submit: ZERO,
        sites: Vec::new(),
    },
});
const ZERO: Counts = Counts {
    resident: 0,
    resident_us: 0,
    mapped: 0,
    mapped_us: 0,
    checkpoints: 0,
    sizes: None,
};

pub(super) fn on() -> bool {
    STATE.load(Ordering::Acquire) == ACTIVE
}

/// Called for allocations that started in the enabled window. Each measurement
/// belongs to the interval in which it finished. No native handle is retained.
pub(super) fn sample(
    kind: &'static str,
    caller: &'static Location<'static>,
    bytes: Option<u64>,
    op: Operation,
    us: u64,
) {
    let site = Site {
        kind,
        file: caller.file(),
        line: caller.line(),
        lane: Lane::current(),
    };
    let mut data = DATA.lock().unwrap_or_else(|e| e.into_inner());
    if on() {
        data.window.note(site, op, us, bytes);
    }
}

pub(super) enum Present {
    None,
    Armed,
    Frame(usize, Window),
}

/// The caller emits each completed interval immediately. A marker is checked only
/// at presentation and only until observed. Identical guest tick values can occur
/// across different presents, so each report has a separate interval number.
pub(super) fn presented() -> Present {
    match STATE.load(Ordering::Acquire) {
        PENDING => {
            static CONFIG: OnceLock<(bool, Option<PathBuf>)> = OnceLock::new();
            let (enabled, marker) = CONFIG.get_or_init(|| {
                (
                    std::env::var_os("VICTORY_MAPPING_SITES").is_some_and(|v| v == "1"),
                    std::env::var_os("VICTORY_MAPPING_SITES_ARM").map(PathBuf::from),
                )
            });
            if !*enabled {
                STATE.store(DONE, Ordering::Release);
            } else if marker.as_ref().is_none_or(|p| p.is_file())
                && STATE
                    .compare_exchange(PENDING, ACTIVE, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                return Present::Armed;
            }
            Present::None
        }
        ACTIVE => {
            let mut data = DATA.lock().unwrap_or_else(|e| e.into_inner());
            if !on() {
                return Present::None;
            }
            let (n, mut window) = data.end();
            if n == FRAMES {
                STATE.store(DONE, Ordering::Release);
            }
            drop(data);
            window.order();
            Present::Frame(n, window)
        }
        _ => Present::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distinct_completed_presents_retain_submit_cost_and_do_not_leak_samples() {
        let mut roll = Rolling::default();
        let site = Site {
            file: "test.rs",
            kind: "card",
            line: 4,
            lane: Lane::List,
        };
        roll.window.note(site, Operation::Resident, 21, Some(256));
        roll.window.note(site, Operation::Mapping(false), 4, Some(256));
        roll.window.note(
            Site {
                lane: Lane::Submit,
                ..site
            },
            Operation::Mapping(true),
            7,
            Some(65536),
        );
        let (n, w) = roll.end();
        assert_eq!(n, 1);
        assert_eq!(
            (
                w.all.resident,
                w.all.mapped,
                w.all.checkpoints,
                w.all.cost(),
                w.all.sizes
            ),
            (1, 2, 1, 32, Some((256, 65536)))
        );
        assert_eq!((w.submit.cost(), w.submit.mapped), (7, 1));
        let (n, next) = roll.end();
        assert_eq!((n, next.all.cost(), next.sites.len()), (2, 0, 0));
    }
    #[test]
    fn per_frame_cap_preserves_total_and_shows_the_dominant_submit_site() {
        let mut w = Window::default();
        let site = Site {
            file: "test.rs",
            kind: "card",
            line: 0,
            lane: Lane::List,
        };
        w.note(
            Site {
                lane: Lane::Submit,
                ..site
            },
            Operation::Mapping(true),
            1,
            None,
        );
        for i in 1..=2 * SITES {
            w.note(
                Site {
                    line: i as u32,
                    ..site
                },
                Operation::Resident,
                10,
                Some(4),
            );
        }
        w.order();
        let report = w.to_string();
        assert!(report.contains("Submit card test.rs:0"));
        assert_eq!(w.sites.len(), SITES);
        assert_eq!(w.all.resident, 2 * SITES as u64);
        assert!(report.contains(&format!(
            "unlisted resident={}/{}us",
            2 * SITES - PRINTED,
            10 * (2 * SITES - PRINTED)
        )));
    }
}
