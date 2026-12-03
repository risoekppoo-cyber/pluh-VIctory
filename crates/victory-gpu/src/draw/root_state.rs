//! `VICTORY_THIN_ROOT_STATE=<1..3>` (default off): leaves out a root argument
//! that a host list already holds.
//!
//! `bind` sets every root argument of every draw and dispatch. Consecutive
//! draws in a list often set the same ones, and each call costs the list
//! worker driver time. This cache remembers what each `(graphics|compute,
//! parameter)` was last given on one host list and skips a call that would
//! give it the same thing again.
//!
//! The levels are separate so each can be measured on its own:
//! 1. root constants (`Set*Root32BitConstants`);
//! 2. and root views (`Set*Root{ConstantBuffer,ShaderResource,UnorderedAccess}View`);
//! 3. and descriptor tables (`Set*RootDescriptorTable`).
//!
//! A domain's cache is only good since `bind` last set that domain's root
//! signature on the list. Everything that changes a list's root signature
//! behind `bind` (a new list, a replay cut, the plane pass, the stand-in
//! lighting passes, the indirect helpers, heap changes) already makes the next
//! `bind` set it again, and that clears the domain. What writes a root
//! argument without a root signature change (the dispatch-thread and
//! group-base words, `ExecuteIndirect`) clears what it touched explicitly.

use std::sync::atomic::{AtomicU64, Ordering};

pub(super) const CONSTANTS: u8 = 1;
pub(super) const VIEWS: u8 = 2;
pub(super) const TABLES: u8 = 3;

/// The level, read once: 0 (off) to 3.
pub(super) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = std::env::var("VICTORY_THIN_ROOT_STATE")
            .ok()
            .and_then(|v| v.trim().parse::<u8>().ok())
            .unwrap_or(0)
            .min(TABLES);
        if level > 0 {
            tracing::info!(
                level,
                "identical root arguments are left out per host list (VICTORY_THIN_ROOT_STATE: 1 constants, 2 and views, 3 and tables)"
            );
        }
        level
    })
}

/// Parameters tracked per domain (a root signature holds at most 64 dwords,
/// so few have more parameters than this; others are always set).
const PARAMS: usize = 32;
/// Constant parameters tracked per domain (title root signatures have one).
const CONST_SLOTS: usize = 4;
const CONST_DWORDS: usize = 64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Slot {
    Empty,
    Cbv(u64),
    Srv(u64),
    Uav(u64),
    Table(u64),
}

impl Slot {
    fn level(self) -> u8 {
        match self {
            Slot::Table(_) => TABLES,
            _ => VIEWS,
        }
    }
}

#[derive(Clone, Copy)]
struct Constants {
    param: u32,
    len: u8,
    data: [u32; CONST_DWORDS],
}

impl Constants {
    const EMPTY: Self = Self { param: u32::MAX, len: 0, data: [0; CONST_DWORDS] };
}

/// What one host list's root parameters hold: graphics, compute.
pub(super) struct Cache {
    slots: [[Slot; PARAMS]; 2],
    consts: [[Constants; CONST_SLOTS]; 2],
    const_next: [u8; 2],
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            slots: [[Slot::Empty; PARAMS]; 2],
            consts: [[Constants::EMPTY; CONST_SLOTS]; 2],
            const_next: [0; 2],
        }
    }
}

/// `[left out, set]` while `VICTORY_THIN_SPLIT=1`.
static STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn count(due: bool) {
    if super::thin_split_on() {
        STATS[usize::from(due)].fetch_add(1, Ordering::Relaxed);
    }
}

/// Per frame: root arguments left out, root arguments set (through the cache).
pub(super) fn take(frames: f64) -> (f64, f64) {
    (
        STATS[0].swap(0, Ordering::Relaxed) as f64 / frames,
        STATS[1].swap(0, Ordering::Relaxed) as f64 / frames,
    )
}

impl Cache {
    /// The list's root signature for `compute` was set: all its arguments
    /// are unset.
    pub(super) fn clear_domain(&mut self, compute: bool) {
        let d = usize::from(compute);
        self.slots[d].fill(Slot::Empty);
        for c in &mut self.consts[d] {
            c.param = u32::MAX;
            c.len = 0;
        }
        self.const_next[d] = 0;
    }

    pub(super) fn clear(&mut self) {
        self.clear_domain(false);
        self.clear_domain(true);
    }

    /// Something other than the cache set (part of) `param`.
    pub(super) fn clear_param(&mut self, compute: bool, param: u32) {
        let d = usize::from(compute);
        if let Some(slot) = self.slots[d].get_mut(param as usize) {
            *slot = Slot::Empty;
        }
        for c in &mut self.consts[d] {
            if c.param == param {
                c.param = u32::MAX;
                c.len = 0;
            }
        }
    }

    /// Whether the root view or table call must be made: `false` when the
    /// list already holds exactly `next` at `(compute, param)`.
    pub(super) fn slot_due(&mut self, compute: bool, param: u32, next: Slot) -> bool {
        if level() < next.level() {
            return true;
        }
        let due = self.slot_due_at(compute, param, next);
        count(due);
        due
    }

    fn slot_due_at(&mut self, compute: bool, param: u32, next: Slot) -> bool {
        let d = usize::from(compute);
        let Some(slot) = self.slots[d].get_mut(param as usize) else {
            return true;
        };
        if *slot == next {
            return false;
        }
        *slot = next;
        true
    }

    /// Whether the `Set*Root32BitConstants` call must be made: `false` when
    /// the list already holds exactly `values` at `(compute, param)`.
    pub(super) fn constants_due(&mut self, compute: bool, param: u32, values: &[u32]) -> bool {
        if level() < CONSTANTS {
            return true;
        }
        let due = self.constants_due_at(compute, param, values);
        count(due);
        due
    }

    fn constants_due_at(&mut self, compute: bool, param: u32, values: &[u32]) -> bool {
        let d = usize::from(compute);
        let n = values.len();
        if n == 0 || n > CONST_DWORDS {
            self.clear_param(compute, param);
            return true;
        }
        for c in &mut self.consts[d] {
            if c.param == param {
                if usize::from(c.len) == n && c.data[..n] == *values {
                    return false;
                }
                c.len = n as u8;
                c.data[..n].copy_from_slice(values);
                return true;
            }
        }
        let at = usize::from(self.const_next[d]) % CONST_SLOTS;
        self.const_next[d] = ((at + 1) % CONST_SLOTS) as u8;
        let c = &mut self.consts[d][at];
        c.param = param;
        c.len = n as u8;
        c.data[..n].copy_from_slice(values);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_are_left_out_per_domain_and_param() {
        let mut cache = Cache::default();
        assert!(cache.slot_due_at(false, 0, Slot::Cbv(0x1000)));
        assert!(!cache.slot_due_at(false, 0, Slot::Cbv(0x1000)));
        // Compute is separate from graphics.
        assert!(cache.slot_due_at(true, 0, Slot::Cbv(0x1000)));
        assert!(!cache.slot_due_at(true, 0, Slot::Cbv(0x1000)));
        // Another kind at the same address, or another address, is set.
        assert!(cache.slot_due_at(false, 0, Slot::Srv(0x1000)));
        assert!(cache.slot_due_at(false, 0, Slot::Srv(0x2000)));
        assert!(!cache.slot_due_at(false, 0, Slot::Srv(0x2000)));
        assert!(cache.slot_due_at(false, 1, Slot::Table(0x3000)));
        assert!(!cache.slot_due_at(false, 1, Slot::Table(0x3000)));
        // A parameter past what is tracked is always set.
        assert!(cache.slot_due_at(false, PARAMS as u32, Slot::Srv(5)));
        assert!(cache.slot_due_at(false, PARAMS as u32, Slot::Srv(5)));
    }

    #[test]
    fn constants_compare_every_dword_and_the_length() {
        let mut cache = Cache::default();
        assert!(cache.constants_due_at(false, 3, &[1, 2, 3]));
        assert!(!cache.constants_due_at(false, 3, &[1, 2, 3]));
        assert!(cache.constants_due_at(false, 3, &[1, 9, 3]));
        assert!(cache.constants_due_at(false, 3, &[1, 9]));
        assert!(!cache.constants_due_at(false, 3, &[1, 9]));
        assert!(cache.constants_due_at(true, 3, &[1, 9]));
        // Empty and oversized slices are always set.
        assert!(cache.constants_due_at(false, 4, &[]));
        assert!(cache.constants_due_at(false, 4, &[0; CONST_DWORDS + 1]));
        assert!(cache.constants_due_at(false, 4, &[0; CONST_DWORDS + 1]));
    }

    #[test]
    fn more_constant_params_than_slots_evict_the_oldest() {
        let mut cache = Cache::default();
        for p in 0..=CONST_SLOTS as u32 {
            assert!(cache.constants_due_at(false, p, &[p]));
        }
        // Param 0 was evicted by the fifth; the others are held.
        assert!(cache.constants_due_at(false, 0, &[0]));
        assert!(!cache.constants_due_at(false, CONST_SLOTS as u32, &[CONST_SLOTS as u32]));
    }

    #[test]
    fn clearing_forgets_exactly_what_it_names() {
        let mut cache = Cache::default();
        cache.slot_due_at(false, 1, Slot::Table(0x3000));
        cache.constants_due_at(false, 3, &[7]);
        cache.slot_due_at(true, 0, Slot::Uav(0x4000));
        cache.constants_due_at(true, 2, &[8]);

        cache.clear_param(false, 3);
        assert!(cache.constants_due_at(false, 3, &[7]));
        assert!(!cache.slot_due_at(false, 1, Slot::Table(0x3000)));

        // A compute root word written behind the cache.
        cache.clear_param(true, 2);
        assert!(cache.constants_due_at(true, 2, &[8]));
        assert!(!cache.slot_due_at(true, 0, Slot::Uav(0x4000)));

        cache.clear_domain(true);
        assert!(cache.slot_due_at(true, 0, Slot::Uav(0x4000)));
        assert!(!cache.slot_due_at(false, 1, Slot::Table(0x3000)));

        cache.clear();
        assert!(cache.slot_due_at(false, 1, Slot::Table(0x3000)));
        assert!(cache.constants_due_at(false, 3, &[7]));
    }
}
