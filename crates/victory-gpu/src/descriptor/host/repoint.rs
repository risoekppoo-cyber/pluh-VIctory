//! `VICTORY_VIEW_REPOINT=1` (off unless set): placed texture views that [`super::Spans`] left
//! out are put back into the queue as soon as the memory under them is mapped, unmapped or
//! written, or the span that left them out goes, instead of waiting for the texture sweep.
//!
//! A placed view leaves the spans when a newer view makes it stale (`Spans::note`, `newer`), or
//! when a draw makes it while its memory clashes with another span (`newer` false: left out).
//! The slot is then out of the queue and the title never writes it again, so nothing queues it
//! again: `texture_slots_remapped` and `slots_written_under` find slots only through the spans.
//! Its texture's data lands and the slot stays null (or keeps its old view) until the sweep
//! reaches it.
//!
//! Here each slot left out is kept with its span, and each one whose span is overlapped by memory
//! that was mapped, unmapped or written, or by a span that went, is due in the queue again. Off:
//! nothing is kept and the clock is not read. From Foxhound (readmet3xt-lab/foxhound bd9e093,
//! after El1xr ac2bb5ef2 by Kyle Pelham; GPL-3.0-or-later).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether `VICTORY_VIEW_REPOINT=1` is set (read once; off by default).
pub(super) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_REPOINT").is_some_and(|v| v == "1"))
}

/// Slots kept at most; past it a slot left out is only counted.
const MOST: usize = 1 << 17;

/// Since the start: slots left out of the spans; put back as memory under them changed; put
/// back as a span over them went; not kept (full).
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Why a slot left out is due again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Why {
    /// Memory under it was mapped, unmapped or written.
    Landed,
    /// The span that overlapped it went.
    Freed,
}

/// Slots whose placed view the spans left out, by their span.
#[derive(Default)]
pub(super) struct Orphans {
    spans: BTreeMap<(u64, u64), BTreeSet<u32>>,
    /// Each slot's span and when it was left out (ms).
    by_slot: HashMap<u32, ((u64, u64), u64)>,
    /// The longest span kept: how far back an overlap is looked for.
    longest: u64,
    /// Slots due again: slot, why, ms waited.
    ready: Vec<(u32, Why, u64)>,
    /// Tests: the switch's value.
    forced: Option<bool>,
}

impl Orphans {
    pub(super) fn enabled(&self) -> bool {
        self.forced.unwrap_or_else(on)
    }

    #[cfg(test)]
    pub(super) fn force(&mut self, on: bool) {
        self.forced = Some(on);
    }

    /// Slot `slot`'s view of `[start, end)` was left out of the spans.
    pub(super) fn left_out(&mut self, slot: u32, start: u64, end: u64, now: u64) {
        if !self.enabled() || end <= start {
            return;
        }
        self.forget(slot);
        if self.by_slot.len() >= MOST {
            COUNTS[3].fetch_add(1, Relaxed);
            return;
        }
        COUNTS[0].fetch_add(1, Relaxed);
        self.spans.entry((start, end)).or_default().insert(slot);
        self.by_slot.insert(slot, ((start, end), now));
        self.longest = self.longest.max(end - start);
    }

    /// Slot `slot` holds something else now (noted again, or no placed view): not kept.
    pub(super) fn forget(&mut self, slot: u32) {
        let Some((span, _)) = self.by_slot.remove(&slot) else {
            return;
        };
        if let Some(slots) = self.spans.get_mut(&span) {
            slots.remove(&slot);
            if slots.is_empty() {
                self.spans.remove(&span);
            }
        }
    }

    /// The slots kept whose span overlaps `[start, end)` are due again for `why`.
    pub(super) fn touched(&mut self, start: u64, end: u64, why: Why, now: u64) {
        if self.by_slot.is_empty() || end <= start {
            return;
        }
        let from = start.saturating_sub(self.longest);
        let hit: Vec<(u64, u64)> = self
            .spans
            .range((from, 0)..(end, 0))
            .map(|(&span, _)| span)
            .filter(|span| span.1 > start)
            .collect();
        for span in hit {
            let Some(slots) = self.spans.remove(&span) else {
                continue;
            };
            for slot in slots {
                let since = self.by_slot.remove(&slot).map_or(now, |(_, at)| at);
                self.ready.push((slot, why, now.saturating_sub(since)));
            }
        }
    }

    /// The slots due again since the last call.
    pub(super) fn take_ready(&mut self) -> Vec<(u32, Why, u64)> {
        std::mem::take(&mut self.ready)
    }

    #[cfg(test)]
    pub(super) fn holds(&self, slot: u32) -> bool {
        self.by_slot.contains_key(&slot)
    }
}

impl super::HostHeap {
    /// `VICTORY_VIEW_REPOINT`: the slots left out under `ranges` (memory mapped, unmapped or
    /// written), and those whose clashing span went, are due `after` frames on. Slots tables read
    /// are left to their draws, as `texture_slots_remapped` leaves them. Returns how many.
    pub(super) fn repoint(&self, ranges: &[(u64, u64)], frame: u64, after: u64) -> usize {
        if self.sampler || !on() {
            return 0;
        }
        let now = crate::host::now_ms();
        let ready = {
            let mut placed = self.placed.lock().unwrap_or_else(|e| e.into_inner());
            for &(start, end) in ranges {
                placed.orphans.touched(start, end, Why::Landed, now);
            }
            placed.orphans.take_ready()
        };
        if ready.is_empty() {
            return 0;
        }
        let due: Vec<u32> = ready
            .iter()
            .map(|r| r.0)
            .filter(|&slot| !self.tabled_lately(slot, frame))
            .collect();
        {
            let mut textures = self.queue(crate::descriptor::queue_site::MADE_DUE);
            for &slot in &due {
                textures.changed(slot, frame, frame + after);
            }
        }
        static SAID: AtomicU64 = AtomicU64::new(0);
        for &(slot, why, waited) in &ready {
            COUNTS[if why == Why::Landed { 1 } else { 2 }].fetch_add(1, Relaxed);
            if SAID.fetch_add(1, Relaxed) < 48 {
                tracing::info!(
                    slot,
                    ?why,
                    waited_ms = waited,
                    frame,
                    "view repoint: a slot left out of the spans is due again"
                );
            }
        }
        static LAST: AtomicU64 = AtomicU64::new(0);
        let last = LAST.load(Relaxed);
        if now.saturating_sub(last) >= 5_000
            && LAST.compare_exchange(last, now, Relaxed, Relaxed).is_ok()
        {
            let [left, landed, freed, dropped] = COUNTS.each_ref().map(|c| c.load(Relaxed));
            tracing::info!(
                left_out = left,
                landed,
                freed,
                dropped,
                "view repoint: slots left out of the spans, put back as memory under them changed, as the span over them went, not kept"
            );
        }
        due.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_left_out_is_due_when_its_memory_changes() {
        let mut o = Orphans::default();
        o.force(true);
        o.left_out(7, 0x4000, 0x7000, 10);
        assert!(o.holds(7));
        // Memory elsewhere: nothing.
        o.touched(0x8000, 0x9000, Why::Landed, 20);
        assert!(o.take_ready().is_empty());
        // Memory just before it, ending where it starts: nothing.
        o.touched(0x3000, 0x4000, Why::Landed, 20);
        assert!(o.take_ready().is_empty());
        // Under it: due, with how long it waited.
        o.touched(0x6000, 0x6800, Why::Landed, 50);
        assert_eq!(o.take_ready(), [(7, Why::Landed, 40)]);
        assert!(!o.holds(7));
    }

    #[test]
    fn a_long_span_that_starts_earlier_is_found() {
        let mut o = Orphans::default();
        o.force(true);
        o.left_out(1, 0x0, 0x10_0000, 0);
        o.left_out(2, 0x8_0000, 0x8_2000, 0);
        o.touched(0xf_0000, 0xf_1000, Why::Freed, 5);
        assert_eq!(o.take_ready(), [(1, Why::Freed, 5)]);
        assert!(o.holds(2));
    }

    #[test]
    fn a_slot_written_again_is_forgotten_and_off_keeps_nothing() {
        let mut o = Orphans::default();
        o.force(true);
        o.left_out(3, 0x0, 0x3000, 0);
        o.forget(3);
        o.touched(0x0, 0x3000, Why::Freed, 1);
        assert!(o.take_ready().is_empty());
        let mut off = Orphans::default();
        off.force(false);
        off.left_out(3, 0x0, 0x3000, 0);
        assert!(!off.holds(3));
    }

    /// Through the spans (`Rule::Never`): a view that clashes is left out and kept; the span it
    /// clashed with going makes it due.
    #[test]
    fn spans_keep_what_they_leave_out() {
        let mut spans = super::super::Spans {
            rule: super::super::Rule::Never,
            ..Default::default()
        };
        spans.orphans.force(true);
        assert!(spans.note(1, 0x1_0000, 0x2_0000, true).is_empty());
        assert!(spans.note(2, 0x1_8000, 0x2_8000, true).is_empty());
        assert!(spans.orphans.holds(2));
        spans.forget(1);
        let ready = spans.orphans.take_ready();
        assert_eq!(
            ready.iter().map(|r| (r.0, r.1)).collect::<Vec<_>>(),
            [(2, Why::Freed)]
        );
    }
}
