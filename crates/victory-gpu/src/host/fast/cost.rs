//! `VICTORY_FRONT_COST_PLAN=1` (default off; only with `VICTORY_FRONT_FAST=1`
//! and the front pass joined at once): the front pass's items claimed by what
//! they took before rather than by their span's length alone.
//!
//! The fast pass claims long copies (1 MiB or more) and textures likely to be
//! read first and the rest in blocks of up to 64 in their order. A short span
//! whose check falls through to the page walk, or a texture that hashes, can
//! cost far more than its length says and land last, so its thread finishes
//! late and the submitting thread waits at the join.
//!
//! With the switch on, every item gets an estimate in nanoseconds from a
//! history of what the same item took, or a seed from its size when the
//! history has none. The items are sorted by estimate (longest first, equal
//! ones in their order). Those at or above a claim budget are claimed one at
//! a time, first; the rest are packed in that order into claims up to the
//! budget and [`BLOCK`] items. Threads still take the next claim when free.
//!
//! The estimate only orders and groups. Every item still runs once, with the
//! same checks, floors, fallbacks, updates and texture rules, and everything
//! is still joined before the pass returns.
//!
//! The history is sampled on the first pass and on every eighth after it;
//! the other passes take no extra clocks. One lock is taken to estimate a
//! pass and one to fold in its samples after the join.

use super::BLOCK;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Whether the front pass is planned by cost (`VICTORY_FRONT_COST_PLAN=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("VICTORY_FRONT_COST_PLAN");
        if on {
            tracing::info!("the front pass claims its items by what they took before (VICTORY_FRONT_COST_PLAN=1)");
        }
        on
    })
}

/// Entries in the history (direct-mapped).
const ENTRIES: usize = 4096;
/// A sample older than this many planned passes is a miss.
const STALE: u64 = 128;
/// Every this many planned passes, one is sampled.
const SAMPLE_EVERY: u64 = 8;
/// What an estimate or sample is held to.
const MIN_NS: u64 = 500;
const MAX_NS: u64 = 10_000_000;
/// The budget of one claim.
const BUDGET_MIN: u64 = 8_000;
const BUDGET_MAX: u64 = 64_000;

/// What identifies an item from pass to pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Key {
    /// A copy's span: the copy, its 64 KiB pages, and how it is checked.
    Copy { shadow: u64, first_page: u64, end_page: u64, many: bool, batched: bool },
    /// A texture: its staging (by address), the power of two of its read,
    /// and whether it is likely read this time.
    Texture { staging: usize, len_log2: u8, likely: bool },
}

impl Key {
    pub(super) fn copy(shadow: u64, from: usize, to: usize, many: bool, batched: bool) -> Key {
        Key::Copy {
            shadow,
            first_page: (from >> 16) as u64,
            end_page: (to as u64).div_ceil(1 << 16),
            many,
            batched,
        }
    }

    pub(super) fn texture(staging: usize, read_len: usize, likely: bool) -> Key {
        let len_log2 = (usize::BITS - read_len.max(1).leading_zeros()) as u8;
        Key::Texture { staging, len_log2, likely }
    }

    fn slot(&self) -> usize {
        // A multiply-xorshift mix of the fields (cheaper than SipHash; a
        // collision only costs a miss, the whole key is compared).
        let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
        let h = match *self {
            Key::Copy { shadow, first_page, end_page, many, batched } => {
                let h = mix(1, shadow);
                let h = mix(h, first_page);
                let h = mix(h, end_page);
                mix(h, u64::from(many) | u64::from(batched) << 1)
            }
            Key::Texture { staging, len_log2, likely } => {
                let h = mix(2, staging as u64);
                mix(h, u64::from(len_log2) | u64::from(likely) << 8)
            }
        };
        (h ^ (h >> 32)) as usize & (ENTRIES - 1)
    }
}

/// The estimate for an item the history does not know.
pub(super) fn seed_copy(bytes: usize) -> u64 {
    clamp(1_000u64.saturating_add(8u64.saturating_mul((bytes as u64).div_ceil(1024))))
}

pub(super) fn seed_texture(read_len: usize, likely: bool) -> u64 {
    if likely { clamp(1_000u64.saturating_add(64u64.saturating_mul((read_len as u64).div_ceil(1024)))) } else { 1_000 }
}

fn clamp(ns: u64) -> u64 {
    ns.clamp(MIN_NS, MAX_NS)
}

#[derive(Clone, Copy)]
struct Entry {
    key: Key,
    ema_ns: u32,
    pass: u64,
}

pub(super) struct History {
    entries: Vec<Option<Entry>>,
}

impl History {
    pub(super) fn new() -> History {
        History { entries: vec![None; ENTRIES] }
    }

    /// What `key` took, if sampled within [`STALE`] passes of `pass`.
    pub(super) fn get(&self, key: &Key, pass: u64) -> Option<u64> {
        let e = self.entries[key.slot()].as_ref()?;
        (e.key == *key && pass.saturating_sub(e.pass) <= STALE).then_some(u64::from(e.ema_ns))
    }

    /// Folds in a sample of `key` from `pass`: the first one as it is, then
    /// three parts the old to one part the new.
    pub(super) fn put(&mut self, key: Key, sample_ns: u64, pass: u64) {
        let sample = clamp(sample_ns);
        let slot = &mut self.entries[key.slot()];
        let ema = match slot {
            Some(e) if e.key == key && pass.saturating_sub(e.pass) <= STALE => {
                (3 * u128::from(e.ema_ns) + u128::from(sample) + 2) / 4
            }
            _ => u128::from(sample),
        };
        *slot = Some(Entry { key, ema_ns: ema.min(u128::from(MAX_NS)) as u32, pass });
    }
}

static HISTORY: Mutex<Option<History>> = Mutex::new(None);
/// Planned passes so far.
static PASSES: AtomicU64 = AtomicU64::new(0);

/// A pass's estimates, and whether it is sampled.
pub(super) struct Estimate {
    pub(super) costs: Vec<u64>,
    keys: Vec<Key>,
    pass: u64,
    pub(super) sampled: bool,
    hits: usize,
}

/// Estimates every item of a pass (`keys` with the seeds for a miss).
pub(super) fn estimate(keys: Vec<Key>, seeds: Vec<u64>) -> Estimate {
    let pass = PASSES.fetch_add(1, Ordering::Relaxed);
    let mut hits = 0;
    let costs = {
        let mut held = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
        let history = held.get_or_insert_with(History::new);
        keys.iter()
            .zip(&seeds)
            .map(|(k, &seed)| match history.get(k, pass) {
                Some(ns) => {
                    hits += 1;
                    ns
                }
                None => seed,
            })
            .collect()
    };
    Estimate { costs, keys, pass, sampled: pass.is_multiple_of(SAMPLE_EVERY), hits }
}

/// After the join: a sampled pass's samples (by item, 0 for none) folded in.
pub(super) fn publish(estimate: &Estimate, samples: &[AtomicU64]) {
    if !estimate.sampled {
        return;
    }
    let mut held = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    let history = held.get_or_insert_with(History::new);
    for (k, s) in estimate.keys.iter().zip(samples) {
        let ns = s.load(Ordering::Relaxed);
        if ns > 0 {
            history.put(*k, ns, estimate.pass);
        }
    }
}

/// The claims of a pass by cost for `threads`: the order, how many are
/// claimed alone first, and where each claim ends in the order.
pub(super) fn plan(costs: &[u64], threads: usize) -> (Vec<usize>, usize, Vec<usize>) {
    let n = costs.len();
    let mut order: Vec<usize> = (0..n).collect();
    // (Stable: equal estimates stay in their order.)
    order.sort_by_key(|&i| std::cmp::Reverse(costs[i]));
    let sum = costs.iter().fold(0u64, |a, &c| a.saturating_add(c));
    let budget = sum.div_ceil(8 * threads.max(1) as u64).clamp(BUDGET_MIN, BUDGET_MAX);
    let alone = order.iter().take_while(|&&i| costs[i] >= budget).count();
    let mut ends: Vec<usize> = (1..=alone).collect();
    let (mut sum_claim, mut len) = (0u64, 0usize);
    for (k, &i) in order.iter().enumerate().skip(alone) {
        if len > 0 && (len == BLOCK || sum_claim.saturating_add(costs[i]) > budget) {
            ends.push(k);
            (sum_claim, len) = (0, 0);
        }
        sum_claim = sum_claim.saturating_add(costs[i]);
        len += 1;
    }
    if len > 0 {
        ends.push(n);
    }
    (order, alone, ends)
}

/// Since the last frame-rate line: planned passes, sampled passes, items,
/// history hits, planning ns, folding ns.
static COUNT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(super) fn count(estimate: &Estimate, plan_ns: u64, publish_ns: u64) {
    let add = |i: usize, n: u64| COUNT[i].fetch_add(n, Ordering::Relaxed);
    add(0, 1);
    add(1, u64::from(estimate.sampled));
    add(2, estimate.costs.len() as u64);
    add(3, estimate.hits as u64);
    add(4, plan_ns);
    add(5, publish_ns);
}

pub(super) fn line(frames: f64) {
    let n: [u64; 6] = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed));
    if n[0] == 0 {
        return;
    }
    tracing::info!(
        "the front pass by cost, per frame (VICTORY_FRONT_COST_PLAN=1): {:.1} passes, {:.1} of them sampled; {:.0} items, \
         {:.0}% known from before; {:.3} ms planning, {:.3} ms folding in samples",
        n[0] as f64 / frames,
        n[1] as f64 / frames,
        n[2] as f64 / frames,
        if n[2] > 0 { n[3] as f64 * 100.0 / n[2] as f64 } else { 0.0 },
        n[4] as f64 / 1e6 / frames,
        n[5] as f64 / 1e6 / frames,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy_key(shadow: u64) -> Key {
        Key::copy(shadow, 0x1_0000, 0x3_0000, true, false)
    }

    #[test]
    fn the_history_seeds_from_the_first_sample_then_averages() {
        let mut h = History::new();
        let k = copy_key(7);
        assert_eq!(h.get(&k, 0), None);
        h.put(k, 4_000, 0);
        assert_eq!(h.get(&k, 0), Some(4_000));
        h.put(k, 8_000, 8);
        // (3 * 4000 + 8000 + 2) / 4
        assert_eq!(h.get(&k, 8), Some(5_000));
        // Clamped samples.
        h.put(k, 1, 16);
        assert_eq!(h.get(&k, 16), Some((3 * 5_000 + 500 + 2) / 4));
        let big = copy_key(8);
        h.put(big, u64::MAX, 0);
        assert_eq!(h.get(&big, 0), Some(MAX_NS));
    }

    #[test]
    fn keys_are_kept_apart_and_old_samples_miss() {
        let mut h = History::new();
        let a = copy_key(1);
        let b = Key::copy(1, 0x1_0000, 0x3_0000, false, false);
        let t = Key::texture(0x1000, 4096, true);
        let t_unlikely = Key::texture(0x1000, 4096, false);
        h.put(a, 2_000, 10);
        h.put(t, 9_000, 10);
        assert_eq!(h.get(&a, 10), Some(2_000));
        assert_eq!(h.get(&b, 10), None, "checked otherwise: another item");
        assert_eq!(h.get(&t, 10), Some(9_000));
        assert_eq!(h.get(&t_unlikely, 10), None);
        assert_eq!(h.get(&a, 10 + STALE), Some(2_000));
        assert_eq!(h.get(&a, 11 + STALE), None, "stale");
        // A stale entry restarts from the new sample.
        h.put(a, 6_000, 11 + STALE);
        assert_eq!(h.get(&a, 11 + STALE), Some(6_000));
    }

    #[test]
    fn a_collision_is_a_miss_not_another_items_cost() {
        let mut h = History::new();
        let a = copy_key(1);
        let slot = a.slot();
        let b = (2..100_000u64).map(copy_key).find(|k| k.slot() == slot).expect("a colliding key");
        h.put(a, 3_000, 0);
        assert_eq!(h.get(&b, 0), None);
        h.put(b, 5_000, 0);
        assert_eq!(h.get(&a, 0), None, "replaced");
        assert_eq!(h.get(&b, 0), Some(5_000));
    }

    #[test]
    fn seeds_follow_the_size() {
        assert_eq!(seed_copy(0), 1_000);
        assert_eq!(seed_copy(1), 1_008);
        assert_eq!(seed_copy(64 << 10), 1_000 + 8 * 64);
        assert_eq!(seed_copy(usize::MAX), MAX_NS);
        assert_eq!(seed_texture(1 << 20, true), 1_000 + 64 * 1024);
        assert_eq!(seed_texture(1 << 20, false), 1_000);
    }
}
