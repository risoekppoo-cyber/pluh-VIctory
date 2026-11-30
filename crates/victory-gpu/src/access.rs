//! What the title declared of its memory when it asked for it: how its own
//! processor may reach each range, and the GPU access bits it asked for with
//! it (`XMemVirtualAlloc`'s protection, kept by `victory-hle`'s xmem module
//! before it masks the console bits off).
//!
//! Kept only with `VICTORY_ACCESS_CENSUS=1` ([`on`]): off, the allocation
//! calls take no lock here. Nothing here changes what is watched, refreshed
//! or compared. The record is for a census first ([`census`], diagnostics builds): how many of the
//! bytes the write watch is asked about, the refreshes check and the
//! compares after the lists look at fall in each declared class. Memory no
//! allocation call declared (the host heap, our own, the title's
//! `VirtualAlloc`) is counted as unknown, never guessed.

use std::collections::BTreeMap;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// The console's GPU access bits of a protection (0x800 to 0x40000).
pub const CARD_BITS: u32 = 0x7_f800;
/// The one GPU access bit our code names: the GPU reads and writes the
/// memory (the xmem module's tests ask for it so).
pub const CARD_READS_WRITES: u32 = 0x2000;
/// The console's write-combining bit: the processor writes the memory and
/// does not read it back.
const WRITE_COMBINED: u32 = 0x400;

/// How the title's processor may reach a range, by the host protection it
/// asked for (the low byte; `PAGE_GUARD` and the cache bits aside).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuReach {
    /// `PAGE_NOACCESS`, or no protection at all.
    None,
    /// Read or execute, no write.
    Reads,
    /// Writable, cached.
    ReadsWrites,
    /// Writable, write-combined (0x400): written, not read back.
    WritesCombined,
}

impl CpuReach {
    /// Of a protection as the title passes it.
    pub fn of(protect: u32) -> CpuReach {
        // Writable: PAGE_READWRITE, PAGE_WRITECOPY, PAGE_EXECUTE_READWRITE,
        // PAGE_EXECUTE_WRITECOPY. Readable: PAGE_READONLY, PAGE_EXECUTE,
        // PAGE_EXECUTE_READ.
        const WRITES: u32 = 0x04 | 0x08 | 0x40 | 0x80;
        const READS: u32 = 0x02 | 0x10 | 0x20;
        match protect & 0xff {
            p if p & WRITES != 0 && protect & WRITE_COMBINED != 0 => CpuReach::WritesCombined,
            p if p & WRITES != 0 => CpuReach::ReadsWrites,
            p if p & READS != 0 => CpuReach::Reads,
            _ => CpuReach::None,
        }
    }
}

/// What one allocation call declared of its range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Declared {
    /// The title's processor.
    pub cpu: CpuReach,
    /// The GPU access bits asked for ([`CARD_BITS`]), as they came: which of
    /// them means read-only is not established, so they are kept whole.
    pub card_bits: u32,
}

impl Declared {
    /// Of a protection as the title passes it.
    pub fn of(protect: u32) -> Declared {
        Declared { cpu: CpuReach::of(protect), card_bits: protect & CARD_BITS }
    }
}

/// One declared range, keyed by its start.
#[derive(Clone, Copy, Debug)]
struct Record {
    end: usize,
    /// Where the allocation it belongs to starts: what a release without a
    /// length names.
    allocation: usize,
    declared: Declared,
}

/// Declared ranges, none overlapping; a later declaration of a range takes
/// the place of what was declared of it before.
#[derive(Default)]
pub(crate) struct Declarations(BTreeMap<usize, Record>);

impl Declarations {
    /// Takes `[from, to)` out, keeping what lies on either side of it.
    fn cut(&mut self, from: usize, to: usize) {
        let before = self.0.range(..from).next_back().filter(|(_, r)| r.end > from).map(|(&s, _)| s);
        let inside: Vec<usize> = before.into_iter().chain(self.0.range(from..to).map(|(&s, _)| s)).collect();
        for start in inside {
            let Some(r) = self.0.remove(&start) else { continue };
            if start < from {
                self.0.insert(start, Record { end: from, ..r });
            }
            if r.end > to {
                self.0.insert(to, r);
            }
        }
    }

    /// The allocation `[at, at + len)` belongs to: its own (`own`), else
    /// that of what is declared at `at` (a commit inside a reservation).
    fn declare(&mut self, at: usize, len: usize, protect: u32, own: bool) {
        let Some(end) = at.checked_add(len).filter(|_| len > 0) else { return };
        let allocation = match self.0.range(..=at).next_back() {
            Some((_, r)) if !own && r.end > at => r.allocation,
            _ => at,
        };
        self.cut(at, end);
        self.0.insert(at, Record { end, allocation, declared: Declared::of(protect) });
    }

    /// `[at, at + len)` was let go of; `len` 0: all of the allocation that
    /// starts at `at`.
    fn forget(&mut self, at: usize, len: usize) {
        if len == 0 {
            self.0.retain(|_, r| r.allocation != at);
        } else {
            self.cut(at, at.saturating_add(len));
        }
    }

    /// A record across `at` becomes two, the second from `at` on.
    fn divide(&mut self, at: usize) {
        let Some((&start, &r)) = self.0.range(..at).next_back() else { return };
        if r.end > at {
            self.0.insert(start, Record { end: at, ..r });
            self.0.insert(at, r);
        }
    }

    /// `[at, at + len)` was split off the placeholder it lay in: it is an
    /// allocation of its own, and so is what followed it of that one.
    fn split(&mut self, at: usize, len: usize) {
        let end = at.saturating_add(len);
        let Some(old) = self.0.range(..=at).next_back().filter(|(_, r)| r.end > at).map(|(_, r)| r.allocation) else {
            return;
        };
        self.divide(at);
        self.divide(end);
        for (&start, r) in self.0.range_mut(at..) {
            if r.allocation == old {
                r.allocation = if start < end { at } else { end };
            }
        }
    }

    /// The placeholders in `[at, at + len)` were joined into one allocation
    /// at `at`.
    fn join(&mut self, at: usize, len: usize) {
        for (_, r) in self.0.range_mut(at..at.saturating_add(len)) {
            r.allocation = at;
        }
    }

    /// `[at, at + len)` piece by piece, in order: each piece's bytes and
    /// what is declared of it (`None`: nothing).
    fn pieces(&self, at: usize, len: usize, mut each: impl FnMut(usize, Option<Declared>)) {
        let end = at.saturating_add(len);
        let mut now = at;
        let before = self.0.range(..at).next_back().filter(|(_, r)| r.end > at);
        for (&start, r) in before.into_iter().chain(self.0.range(at..end)) {
            let start = start.max(at);
            if start > now {
                each(start - now, None);
            }
            let to = r.end.min(end);
            each(to - start, Some(r.declared));
            now = to;
        }
        if end > now {
            each(end - now, None);
        }
    }
}

/// The record. A leaf lock: nothing else is taken while it is held (its
/// holders change or walk the map, and the census adds to atomics), so it
/// can be taken under any other lock.
static DECLARED: RwLock<Declarations> = RwLock::new(Declarations(BTreeMap::new()));

/// Whether the record is kept and the census counts
/// (`VICTORY_ACCESS_CENSUS=1`): 0 not read yet, 1 off, 2 on. Read once,
/// at the first allocation call, so the census sees every allocation.
/// Off, nothing is recorded and no lock is taken.
static ON: AtomicU8 = AtomicU8::new(0);

pub(crate) fn on() -> bool {
    match ON.load(Ordering::Relaxed) {
        0 => {
            let on = crate::switch::on("VICTORY_ACCESS_CENSUS");
            // (A test's [`census_on_for_tests`] wins over the variable.)
            let _ = ON.compare_exchange(0, if on { 2 } else { 1 }, Ordering::Relaxed, Ordering::Relaxed);
            ON.load(Ordering::Relaxed) == 2
        }
        state => state == 2,
    }
}

/// Tests only (here and in the crates that call the record): the record
/// kept and the census counting, whatever the environment says.
#[doc(hidden)]
pub fn census_on_for_tests() {
    ON.store(2, Ordering::Relaxed);
}

/// `change` on `record`, if `on`; else nothing, and no lock.
fn change(record: &RwLock<Declarations>, on: bool, change: impl FnOnce(&mut Declarations)) {
    if on {
        change(&mut record.write().unwrap_or_else(|e| e.into_inner()));
    }
}

/// The title asked for `[at, at + len)` with protection `protect` (the
/// console's, its GPU access and cache bits included). `own`: the range is
/// an allocation of its own (a reservation, or a placeholder of its own),
/// else part of the one at `at` (a commit inside a reservation).
pub fn title_memory_declared(at: usize, len: usize, protect: u32, own: bool) {
    change(&DECLARED, on(), |d| d.declare(at, len, protect, own));
}

/// The title let go of `[at, at + len)`; `len` 0: of the whole allocation
/// at `at`.
pub fn title_memory_undeclared(at: usize, len: usize) {
    change(&DECLARED, on(), |d| d.forget(at, len));
}

/// The title split `[at, at + len)` off the placeholder it lay in (a
/// release that keeps the placeholder): what is declared of it stays, and
/// it, and what followed it, are allocations of their own.
pub fn title_memory_split(at: usize, len: usize) {
    change(&DECLARED, on(), |d| d.split(at, len));
}

/// The title joined the placeholders in `[at, at + len)` into one.
pub fn title_memory_joined(at: usize, len: usize) {
    change(&DECLARED, on(), |d| d.join(at, len));
}

/// What is declared of `[at, at + len)`, piece by piece: start, length, and
/// the declaration (`None`: memory no allocation call declared).
pub fn declared(at: usize, len: usize) -> Vec<(usize, usize, Option<Declared>)> {
    let mut all = Vec::new();
    let mut now = at;
    DECLARED.read().unwrap_or_else(|e| e.into_inner()).pieces(at, len, |n, d| {
        all.push((now, n, d));
        now += n;
    });
    all
}

/// Diagnostics: bytes looked at, by the declared class of their memory.
#[cfg(feature = "diagnostics")]
pub(crate) mod census;

#[cfg(test)]
mod tests {
    use super::*;

    const RW: u32 = 0x04;

    fn of(d: &Declarations, at: usize, len: usize) -> Vec<(usize, usize, Option<Declared>)> {
        let mut all = Vec::new();
        let mut now = at;
        d.pieces(at, len, |n, x| {
            all.push((now, n, x));
            now += n;
        });
        all
    }

    #[test]
    fn each_class_looks_up_as_itself() {
        let mut d = Declarations::default();
        let classes = [
            (0x01, CpuReach::None, 0),
            (0x02, CpuReach::Reads, 0),
            (0x20, CpuReach::Reads, 0),
            (RW, CpuReach::ReadsWrites, 0),
            (RW | 0x400, CpuReach::WritesCombined, 0),
            (RW | 0x1000, CpuReach::ReadsWrites, 0x1000),
            (RW | 0x2000, CpuReach::ReadsWrites, CARD_READS_WRITES),
            (RW | 0x8400, CpuReach::WritesCombined, 0x8000),
            (RW | 0x2_2000, CpuReach::ReadsWrites, 0x2_2000),
            (0, CpuReach::None, 0),
        ];
        for (i, &(protect, ..)) in classes.iter().enumerate() {
            d.declare(0x10_0000 * (i + 1), 0x1_0000, protect, true);
        }
        for (i, &(_, cpu, card_bits)) in classes.iter().enumerate() {
            let at = 0x10_0000 * (i + 1);
            assert_eq!(of(&d, at + 0x100, 0x100), [(at + 0x100, 0x100, Some(Declared { cpu, card_bits }))], "{i}");
        }
    }

    #[test]
    fn a_range_over_two_allocations_is_split() {
        let mut d = Declarations::default();
        d.declare(0x1000, 0x1000, RW | 0x2000, true);
        d.declare(0x2000, 0x1000, 0x02 | 0x1000, true);
        let pieces = of(&d, 0x1800, 0x1000);
        assert_eq!(
            pieces,
            [
                (0x1800, 0x800, Some(Declared { cpu: CpuReach::ReadsWrites, card_bits: 0x2000 })),
                (0x2000, 0x800, Some(Declared { cpu: CpuReach::Reads, card_bits: 0x1000 })),
            ]
        );
    }

    #[test]
    fn undeclared_memory_is_unknown() {
        let mut d = Declarations::default();
        assert_eq!(of(&d, 0x5000, 0x100), [(0x5000, 0x100, None)]);
        d.declare(0x1000, 0x1000, RW, true);
        d.declare(0x3000, 0x1000, RW, true);
        let pieces = of(&d, 0x0800, 0x4000);
        let known = Some(Declared { cpu: CpuReach::ReadsWrites, card_bits: 0 });
        assert_eq!(
            pieces,
            [(0x0800, 0x800, None), (0x1000, 0x1000, known), (0x2000, 0x1000, None), (0x3000, 0x1000, known), (0x4000, 0x800, None)]
        );
    }

    /// A commit inside a reservation takes the place of what the reservation
    /// declared there and belongs to it; a release without a length forgets
    /// the whole allocation, and one with a length only its range.
    #[test]
    fn later_declarations_replace_and_releases_forget() {
        let mut d = Declarations::default();
        d.declare(0x10_0000, 0x10_0000, 0x01, true);
        d.declare(0x14_0000, 0x1_0000, RW | 0x2000, false);
        let pieces = of(&d, 0x13_0000, 0x3_0000);
        let none = Some(Declared { cpu: CpuReach::None, card_bits: 0 });
        let rw = Some(Declared { cpu: CpuReach::ReadsWrites, card_bits: 0x2000 });
        assert_eq!(pieces, [(0x13_0000, 0x1_0000, none), (0x14_0000, 0x1_0000, rw), (0x15_0000, 0x1_0000, none)]);
        // A placeholder of its own inside it: a release names it alone.
        d.declare(0x18_0000, 0x1_0000, RW, true);
        d.forget(0x10_0000, 0);
        assert_eq!(of(&d, 0x10_0000, 0x7_0000), [(0x10_0000, 0x7_0000, None)]);
        assert_eq!(of(&d, 0x18_0000, 0x1_0000)[0].2.map(|x| x.cpu), Some(CpuReach::ReadsWrites));
        d.forget(0x18_4000, 0x4000);
        assert_eq!(of(&d, 0x18_0000, 0x1_0000).iter().filter(|p| p.2.is_none()).map(|p| (p.0, p.1)).collect::<Vec<_>>(), [(0x18_4000, 0x4000)]);
    }

    /// A placeholder split in three: each part is released on its own; the
    /// parts joined again go together.
    #[test]
    fn split_placeholders_are_allocations_of_their_own() {
        let known = |d: &Declarations, at| of(d, at, 1)[0].2.is_some();
        let mut d = Declarations::default();
        d.declare(0x10_0000, 0x3_0000, RW | 0x1000, true);
        d.split(0x11_0000, 0x1_0000);
        d.declare(0x11_0000, 0x1_0000, RW | 0x2000, true);
        assert_eq!(of(&d, 0x11_0000, 1)[0].2.map(|x| x.card_bits), Some(0x2000));
        d.forget(0x12_0000, 0);
        assert!(known(&d, 0x10_0000) && known(&d, 0x11_0000) && !known(&d, 0x12_0000));
        d.forget(0x10_0000, 0);
        assert!(!known(&d, 0x10_0000) && known(&d, 0x11_ffff));
        d.declare(0x20_0000, 0x1_0000, RW, true);
        d.declare(0x21_0000, 0x1_0000, RW | 0x400, true);
        d.join(0x20_0000, 0x2_0000);
        d.forget(0x20_0000, 0);
        assert!(!known(&d, 0x20_0000) && !known(&d, 0x21_0000));
    }

    /// With the switch off nothing is recorded (and no lock taken: the
    /// change is never run).
    #[test]
    fn off_the_record_stays_empty() {
        let record = RwLock::new(Declarations::default());
        let ran = std::cell::Cell::new(false);
        change(&record, false, |d| {
            ran.set(true);
            d.declare(0x1000, 0x1000, RW, true);
        });
        assert!(!ran.get());
        assert!(record.read().unwrap().0.is_empty());
        change(&record, true, |d| d.declare(0x1000, 0x1000, RW, true));
        assert_eq!(record.read().unwrap().0.len(), 1);
    }

    #[test]
    fn the_global_record_answers() {
        census_on_for_tests();
        // Far above what the tests of this crate allocate.
        let at = 0x7f00_0000_0000;
        title_memory_declared(at, 0x1_0000, RW | 0x400 | 0x2000, true);
        assert_eq!(declared(at, 0x10), [(at, 0x10, Some(Declared { cpu: CpuReach::WritesCombined, card_bits: 0x2000 }))]);
        title_memory_undeclared(at, 0);
        assert_eq!(declared(at, 0x10), [(at, 0x10, None)]);
    }
}
