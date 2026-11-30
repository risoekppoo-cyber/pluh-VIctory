//! Diagnostics, with `VICTORY_ACCESS_CENSUS=1`: the bytes a frame of the
//! write-watch askings, the refreshes' checked ranges and the compares
//! after the lists, by what the title declared of their memory
//! ([`super::Declared`]). Two splits of each, both adding up to its total:
//! by the processor's declared reach, and by the GPU access bits asked for.
//! Memory no allocation call declared is a class of its own in both.
//! Counting changes nothing that is watched, refreshed or compared; off,
//! it costs one load where it would count.
#![allow(dead_code)] // Stage-3 glue: line(frames) called by Wave-7 copystat.rs

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use super::{CARD_READS_WRITES, CpuReach, DECLARED, Declarations, Declared, on};

/// What is counted.
#[derive(Clone, Copy)]
pub(crate) enum Looked {
    /// A kernel write-watch asking that answered: its whole range.
    Asked,
    /// A guard asking (view memory, which the kernel cannot watch) that
    /// answered: its whole range.
    Guarded,
    /// A refresh's range checked (`Checked` on the copies line).
    Checked,
    /// A piece compared after the lists (`compared back`).
    Compared,
}
const LOOKED: usize = 4;

/// Processor classes: [`CpuReach`]'s four, then unknown.
const CPU: usize = 5;
/// GPU access bit patterns told apart, in the order first seen; one more
/// for any later pattern, then unknown.
const PATTERNS: usize = 8;
const CARD: usize = PATTERNS + 2;
/// Per thing counted: the total, the processor split, the GPU split.
const FIELDS: usize = 1 + CPU + CARD;

/// The counts, and the GPU bit patterns their slots stand for.
pub(crate) struct Tally {
    bytes: [[AtomicU64; FIELDS]; LOOKED],
    /// Pattern + 1 per slot, 0 while free.
    patterns: [AtomicU32; PATTERNS],
}

impl Tally {
    pub(crate) const fn new() -> Tally {
        Tally {
            bytes: [const { [const { AtomicU64::new(0) }; FIELDS] }; LOOKED],
            patterns: [const { AtomicU32::new(0) }; PATTERNS],
        }
    }

    /// The GPU split's slot of `bits`.
    fn slot(&self, bits: u32) -> usize {
        let want = bits + 1;
        for (i, p) in self.patterns.iter().enumerate() {
            match p.compare_exchange(0, want, Relaxed, Relaxed) {
                Ok(_) => return i,
                Err(had) if had == want => return i,
                Err(_) => {}
            }
        }
        PATTERNS
    }

    fn add(&self, what: Looked, bytes: usize, declared: Option<Declared>) {
        let row = &self.bytes[what as usize];
        let (cpu, card) = match declared {
            Some(d) => (
                match d.cpu {
                    CpuReach::None => 0,
                    CpuReach::Reads => 1,
                    CpuReach::ReadsWrites => 2,
                    CpuReach::WritesCombined => 3,
                },
                self.slot(d.card_bits),
            ),
            None => (CPU - 1, CARD - 1),
        };
        let n = bytes as u64;
        row[0].fetch_add(n, Relaxed);
        row[1 + cpu].fetch_add(n, Relaxed);
        row[1 + CPU + card].fetch_add(n, Relaxed);
    }

    /// `[at, at + len)` was looked at, as `what`.
    pub(crate) fn count(&self, declarations: &Declarations, what: Looked, at: usize, len: usize) {
        declarations.pieces(at, len, |n, d| self.add(what, n, d));
    }

    /// Since the last time: per thing counted, its fields, from now on 0.
    fn take(&self) -> [[u64; FIELDS]; LOOKED] {
        self.bytes.each_ref().map(|row| row.each_ref().map(|c| c.swap(0, Relaxed)))
    }

    /// The lines, per frame over `frames`, one per thing counted.
    pub(crate) fn lines(&self, frames: f64) -> Vec<String> {
        let counts = self.take();
        let patterns: Vec<u32> = self.patterns.iter().map(|p| p.load(Relaxed)).collect();
        let mb = |v: u64| v as f64 / 1e6 / frames.max(1.0);
        let names = ["kernel write-watch askings", "guard askings", "refresh ranges checked", "compared after the lists"];
        counts
            .iter()
            .zip(names)
            .map(|(row, name)| {
                let cpu = &row[1..1 + CPU];
                let card = &row[1 + CPU..];
                let mut by_card: Vec<String> = (0..PATTERNS)
                    .filter(|&i| patterns[i] != 0)
                    .map(|i| {
                        let bits = patterns[i] - 1;
                        let named = match bits {
                            0 => "none".to_owned(),
                            CARD_READS_WRITES => format!("{bits:#x} (read-write)"),
                            _ => format!("{bits:#x}"),
                        };
                        format!("{named} {:.1}", mb(card[i]))
                    })
                    .collect();
                by_card.push(format!("other {:.1}", mb(card[PATTERNS])));
                by_card.push(format!("unknown {:.1}", mb(card[PATTERNS + 1])));
                format!(
                    "declared access per frame, {name}: {:.1} MB; by the processor's reach: none {:.1}, reads {:.1}, \
                     reads and writes {:.1}, write-combined {:.1}, unknown {:.1}; by GPU access bits: {}",
                    mb(row[0]),
                    mb(cpu[0]),
                    mb(cpu[1]),
                    mb(cpu[2]),
                    mb(cpu[3]),
                    mb(cpu[4]),
                    by_card.join(", ")
                )
            })
            .collect()
    }
}

static TALLY: Tally = Tally::new();

/// `[at, at + len)` (title addresses) was looked at, as `what`.
pub(crate) fn count(what: Looked, at: usize, len: usize) {
    if !on() || len == 0 {
        return;
    }
    let declarations = DECLARED.read().unwrap_or_else(|e| e.into_inner());
    TALLY.count(&declarations, what, at, len);
}

/// On the 5-second line (`copystat::log`), with the census on.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    for line in TALLY.lines(frames) {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A constructed frame: what is counted adds up to the bytes looked at,
    /// in both splits, unknown memory included.
    #[test]
    fn the_counts_add_up() {
        let mut d = Declarations::default();
        d.declare(0x1_0000, 0x1_0000, 0x04 | 0x2000, true);
        d.declare(0x2_0000, 0x1_0000, 0x04 | 0x400 | 0x1000, true);
        d.declare(0x3_0000, 0x1_0000, 0x02, true);
        let t = Tally::new();
        // Over all three and 0x8000 bytes no call declared.
        t.count(&d, Looked::Asked, 0x1_8000, 0x3_0000);
        t.count(&d, Looked::Checked, 0x1_0000, 0x100);
        t.count(&d, Looked::Compared, 0x3_f000, 0x2000);
        let rows = t.take();
        let asked = rows[Looked::Asked as usize];
        assert_eq!(asked[0], 0x3_0000);
        assert_eq!(asked[1..1 + CPU].iter().sum::<u64>(), asked[0]);
        assert_eq!(asked[1 + CPU..].iter().sum::<u64>(), asked[0]);
        // reads and writes 0x8000, write-combined 0x1_0000, reads 0x1_0000,
        // unknown 0x8000.
        assert_eq!(asked[1..1 + CPU], [0, 0x1_0000, 0x8000, 0x1_0000, 0x8000]);
        // Patterns in the order first seen: 0x2000, 0x1000, none.
        assert_eq!(asked[1 + CPU..1 + CPU + 3], [0x8000, 0x1_0000, 0x1_0000]);
        assert_eq!(asked[FIELDS - 1], 0x8000);
        let compared = rows[Looked::Compared as usize];
        assert_eq!(compared[0], 0x2000);
        assert_eq!((compared[1 + 1], compared[1 + CPU - 1]), (0x1000, 0x1000));
        assert_eq!(rows[Looked::Guarded as usize], [0; FIELDS]);
        assert_eq!(rows[Looked::Checked as usize][1 + 2], 0x100);
        // Taken: from now on 0.
        assert_eq!(t.take(), [[0; FIELDS]; LOOKED]);
    }

    #[test]
    fn later_patterns_share_one_slot() {
        let t = Tally::new();
        for bits in 0..PATTERNS as u32 + 3 {
            t.add(Looked::Checked, 1, Some(Declared { cpu: CpuReach::Reads, card_bits: bits << 11 }));
        }
        let row = t.take()[Looked::Checked as usize];
        assert_eq!(row[1 + CPU..1 + CPU + PATTERNS], [1; PATTERNS]);
        assert_eq!(row[1 + CPU + PATTERNS], 3);
    }

    #[test]
    fn the_lines_name_each_class() {
        let mut d = Declarations::default();
        d.declare(0x1_0000, 0x10_0000, 0x04 | 0x2000, true);
        let t = Tally::new();
        t.count(&d, Looked::Compared, 0x1_0000, 2_000_000);
        let lines = t.lines(1.0);
        assert_eq!(lines.len(), LOOKED);
        assert!(lines[3].starts_with("declared access per frame, compared after the lists: 2.0 MB;"), "{}", lines[3]);
        assert!(lines[3].contains("0x2000 (read-write) 1.0"), "{}", lines[3]);
        assert!(lines[3].contains("unknown 1.0"), "{}", lines[3]);
    }
}
