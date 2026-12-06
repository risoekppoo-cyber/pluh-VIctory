//! A cheaper front pass ([`Batch::refresh_front`], joined at once), with
//! `VICTORY_FRONT_FAST=1` ([`on`]; off by default, and off the pass is
//! today's: the same items, in the same order, claimed one at a time).
//!
//! On (three levers from a read of the front pass's cost; no lock and no
//! order of the steps changes):
//! - **longest first**: the items likely to be long are claimed first, the
//!   longest of them first, one item a claim: a copy of [`LONG`] bytes or
//!   more (by its span's length), a texture likely to be read
//!   (`Staging::likely_read`: exact, never read, hot or on its hash turn,
//!   told without asking anything). Every item stays independent of the
//!   others and all are joined before the steps, so only the order changes;
//! - **the rest in blocks**: the checks and short copies after them, claimed
//!   [`BLOCK`] at a time at most (fewer in a small pass, so that every thread
//!   still has some), and the shared counters added once a block, not once
//!   an item;
//! - `crate::watch::ask_ahead` looks at the submission's one asking first:
//!   standing, it returns before its ranges are gathered, filtered and
//!   sorted ([`ask_ahead`]; `crate::watch`'s `ahead_pieces`).
//!
//! Joined late (`VICTORY_REFRESH_JOIN=late`) the pass is as it is: its joins
//! name items by their place.
//!
//! [`line`], with the frame-rate line, counts the front passes joined at
//! once with the switch on or off: items, claims, this thread's time working
//! in them and waiting at their join.

use super::{Batch, FLUSHES, PREPARING};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// A copy refreshed in the front pass: the copy, from, to.
pub(super) type Span = (Arc<crate::shadow::Shadow>, usize, usize);

/// A copy's span of this many bytes or more is a long item: as much as the
/// copy's own refresh spreads over threads (`crate::shadow`'s `WIDE_JOB`).
/// The largest, 174 MiB, was 0.32 ms an item (measured).
const LONG: usize = 1 << 20;

/// With `VICTORY_FAST_PREP=1`, only very large spans (>= 8 MiB) are claimed
/// individually so 1-4 MiB mostly-unchanged spans stay batched.
const LONG_FAST_PREP: usize = 8 << 20;

/// The most items of the rest one claim takes.
pub(super) const BLOCK: usize = 64;

/// Local `asked_for!` helper matching Wave-6 `switch.rs` (`crate::asked_for!`).
macro_rules! asked_for {
    ($name:literal) => {{
        #[cfg(feature = "diagnostics")]
        if let Some(on) = crate::ab::pick($name) {
            return on;
        }
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| crate::switch::on($name))
    }};
}

/// Whether the front pass is the cheaper one (`VICTORY_FRONT_FAST=1`; with
/// `VICTORY_AB` naming it in diagnostics builds, on and off while the title
/// runs: a pass reads it once).
pub(crate) fn on() -> bool {
    asked_for!("VICTORY_FRONT_FAST")
}

/// Keep a byte-range copy floor and prune proven-clean spans before claiming.
/// Fixed for the process so writes and invalidations always maintain the floor.
pub(crate) fn refresh_shortcuts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_REFRESH_FAST").is_some_and(|v| v == "1"))
}

/// Retain spans in order. Truncate only after releasing the journal, since
/// dropping the last reference to a shadow may take other locks.
pub(super) fn prefilter(spans: &mut Vec<Span>) -> usize {
    if spans.is_empty() {
        return 0;
    }
    let started = super::submit_split_on().then(std::time::Instant::now);
    let original = spans.len();
    let mut keep = 0;
    {
        let journal = crate::watch::journal_read();
        for i in 0..original {
            let (shadow, from, to) = &spans[i];
            if !shadow.refresh_floor_clean(*from, *to, &journal) {
                spans.swap(keep, i);
                keep += 1;
            }
        }
    }
    spans.truncate(keep);
    let skipped = original - keep;
    if let Some(t) = started {
        add_refresh_split([original as u64, skipped as u64, t.elapsed().as_nanos() as u64, 0, 0, 0, 0, 0, 0]);
    }
    skipped
}

/// The claims a front pass made: how many, and how many of them were long
/// items (one each, first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Claims {
    pub(super) claims: usize,
    pub(super) long: usize,
}

/// Runs the front pass's items at once on the kept threads and this one,
/// the textures `due` and the copies' `spans` (a copy checked for nothing
/// new in its item if `many`), and returns when all are done.
pub(super) fn at_once(fast: bool, spans: Vec<Span>, due: Vec<Arc<crate::texture::Staging>>, many: bool) -> Claims {
    at_once_with(fast, fast && cost::on(), spans, due, many)
}

/// [`at_once`], claimed by cost ([`cost`]) if `by_cost` (with `fast` only).
pub(super) fn at_once_with(
    fast: bool,
    by_cost: bool,
    spans: Vec<Span>,
    due: Vec<Arc<crate::texture::Staging>>,
    many: bool,
) -> Claims {
    let items = spans.len() + due.len();
    if !fast {
        // Today's pass, as it was.
        crate::shadow::wide_each(items, move |i| {
            // The textures first: they are the longer pieces.
            let Some(i) = i.checked_sub(due.len()) else {
                texture_item(&due[i], |t| t.refresh_read());
                return;
            };
            #[cfg(test)]
            trace::note(Arc::as_ptr(&spans[i].0) as usize);
            copy_item(many, &spans[i], || {
                FLUSHES[2].fetch_add(1, Ordering::Relaxed);
            }, |(shadow, from, to)| Batch::update(shadow, *from, *to));
        });
        return Claims { claims: items, long: 0 };
    }
    let shortcuts = refresh_shortcuts();
    let fast_prep = crate::watch::fast_prep();
    let long_min = if fast_prep && !shortcuts { LONG_FAST_PREP } else { LONG };
    let threads = crate::shadow::helpers() + 1;
    let (plan, estimate) = if by_cost {
        let started = std::time::Instant::now();
        let batched = cfg!(not(feature = "diagnostics")) && fast_prep && many;
        let mut keys = Vec::with_capacity(items);
        let mut seeds = Vec::with_capacity(items);
        for t in &due {
            let (likely, len) = (t.likely_read(), t.read_len());
            keys.push(cost::Key::texture(Arc::as_ptr(t) as usize, len, likely));
            seeds.push(cost::seed_texture(len, likely));
        }
        for (shadow, from, to) in &spans {
            keys.push(cost::Key::copy(shadow.id(), *from, *to, many, batched));
            seeds.push(cost::seed_copy(to.saturating_sub(*from)));
        }
        let estimate = cost::estimate(keys, seeds);
        let plan = Plan::by_cost(&estimate.costs, threads);
        (plan, Some((estimate, started.elapsed().as_nanos() as u64)))
    } else {
        // A texture that looked cheap can still wait for its staging lock, do a
        // watch query, or read/detile. Keep it out of the short buffer claims.
        let weights = due
            .iter()
            .map(|t| if shortcuts || t.likely_read() { t.read_len().max(1) as u64 } else { 0 })
            .chain(spans.iter().map(|(_, from, to)| span_weight_min(*from, *to, long_min)));
        (Plan::new(weights, threads), None)
    };
    // (A sampled pass: what each item took, by its place.)
    let samples: Option<Arc<Vec<AtomicU64>>> = estimate
        .as_ref()
        .filter(|(e, _)| e.sampled)
        .map(|_| Arc::new((0..items).map(|_| AtomicU64::new(0)).collect()));
    let claims = Claims { claims: plan.claims(), long: plan.long };
    let textures = due.len();
    #[cfg(not(feature = "diagnostics"))]
    if fast_prep && many {
        let split = super::submit_split_on();
        let sampling = samples.clone();
        run_batched(plan, move |claim, tally| {
            use crate::shadow::NothingNewPrep;
            let t0 = split.then(std::time::Instant::now);
            // Sampled passes only: a clock, and what an item took added to its place.
            let clock = || sampling.is_some().then(std::time::Instant::now);
            let note = |idx: usize, since: Option<std::time::Instant>| {
                if let (Some(s), Some(t)) = (&sampling, since) {
                    s[idx].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            };
            let mut floor_checks = [(0usize, 0usize, 0usize, 0u64); BLOCK];
            let mut n_floor = 0usize;
            let mut fallbacks = [0usize; BLOCK];
            let mut n_fallback = 0usize;
            let mut updates = [0usize; BLOCK];
            let mut n_update = 0usize;
            let mut tex_items = [0usize; BLOCK];
            let mut n_tex = 0usize;

            for &idx in claim {
                let Some(si) = idx.checked_sub(textures) else {
                    tex_items[n_tex] = idx;
                    n_tex += 1;
                    continue;
                };
                let (shadow, from, to) = &spans[si];
                let c = clock();
                let prep = shadow.nothing_new_prep(*from, *to - *from);
                note(idx, c);
                match prep {
                    NothingNewPrep::Clean => tally.dropped += 1,
                    NothingNewPrep::Dirty => {
                        updates[n_update] = si;
                        n_update += 1;
                    }
                    NothingNewPrep::CheckFloor { from, to, floor } => {
                        floor_checks[n_floor] = (si, from, to, floor);
                        n_floor += 1;
                    }
                    NothingNewPrep::Fallback => {
                        fallbacks[n_fallback] = si;
                        n_fallback += 1;
                    }
                }
            }
            if n_floor > 0 {
                let c = clock();
                let j = crate::watch::journal_read();
                for &(si, from, to, floor) in &floor_checks[..n_floor] {
                    match crate::watch::nothing_new_floor_status(&j, from, to, floor) {
                        crate::watch::FloorCheck::Clean => tally.dropped += 1,
                        crate::watch::FloorCheck::Uncovered => {
                            updates[n_update] = si;
                            n_update += 1;
                        }
                        crate::watch::FloorCheck::CheckPages => {
                            fallbacks[n_fallback] = si;
                            n_fallback += 1;
                        }
                    }
                }
                // The floor checks' time (with the journal's lock), shared
                // equally among them.
                if let (Some(s), Some(c)) = (&sampling, c) {
                    let each = c.elapsed().as_nanos() as u64 / n_floor as u64;
                    for &(si, ..) in &floor_checks[..n_floor] {
                        s[si + textures].fetch_add(each, Ordering::Relaxed);
                    }
                }
            }
            for &si in &fallbacks[..n_fallback] {
                let (shadow, from, to) = &spans[si];
                let c = clock();
                let nothing_new = shadow.nothing_new(*from, *to - *from);
                note(si + textures, c);
                if nothing_new {
                    tally.dropped += 1;
                } else {
                    updates[n_update] = si;
                    n_update += 1;
                }
            }
            let t1 = t0.map(|t| {
                super::CARD_SUB_SPLIT[8].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                std::time::Instant::now()
            });
            for &si in &updates[..n_update] {
                let (shadow, from, to) = &spans[si];
                let c = clock();
                let (us, copied) = update_quiet(shadow, *from, *to);
                note(si + textures, c);
                tally.preparing[0] += us;
                tally.preparing[1] += copied as u64;
            }
            let t2 = t1.map(|t| {
                if n_update > 0 {
                    super::CARD_SUB_SPLIT[9].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                std::time::Instant::now()
            });
            for &ti in &tex_items[..n_tex] {
                let c = clock();
                texture_item(&due[ti], |t| {
                    let (us, read) = t.refresh_quiet();
                    tally.preparing[2] += us;
                    tally.preparing[3] += read as u64;
                    if shortcuts && split {
                        tally.texture(us, read);
                    }
                    read
                });
                note(ti, c);
            }
            if let Some(t) = t2
                && n_tex > 0
            {
                super::CARD_SUB_SPLIT[10].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        });
        published(estimate, samples.as_deref());
        return claims;
    }
    let texture_split = shortcuts && super::submit_split_on();
    let sampling = samples.clone();
    run(plan, move |idx, tally| {
        let started = sampling.is_some().then(std::time::Instant::now);
        let Some(i) = idx.checked_sub(textures) else {
            texture_item(&due[idx], |t| {
                let (us, read) = t.refresh_quiet();
                tally.preparing[2] += us;
                tally.preparing[3] += read as u64;
                if texture_split {
                    tally.texture(us, read);
                }
                read
            });
            if let (Some(s), Some(t)) = (&sampling, started) {
                s[idx].store(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            return;
        };
        #[cfg(test)]
        trace::note(Arc::as_ptr(&spans[i].0) as usize);
        // (Two uses of the tally, one of them run.)
        let tally = std::cell::RefCell::new(tally);
        copy_item(many, &spans[i], || tally.borrow_mut().dropped += 1, |(shadow, from, to)| {
            let (us, copied) = update_quiet(shadow, *from, *to);
            let mut tally = tally.borrow_mut();
            tally.preparing[0] += us;
            tally.preparing[1] += copied as u64;
        });
        if let (Some(s), Some(t)) = (&sampling, started) {
            s[idx].store(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    });
    published(estimate, samples.as_deref());
    claims
}

/// After the join of a pass planned by cost: its samples folded into the
/// history, and the pass counted.
fn published(estimate: Option<(cost::Estimate, u64)>, samples: Option<&Vec<AtomicU64>>) {
    let Some((estimate, plan_ns)) = estimate else {
        return;
    };
    let started = std::time::Instant::now();
    if let Some(samples) = samples {
        cost::publish(&estimate, samples);
    }
    cost::count(&estimate, plan_ns, started.elapsed().as_nanos() as u64);
}

/// A copy's item: checked for nothing new first if `many` (then
/// `dropped`), else brought up to date (`update`). Diagnostics builds time
/// it by kind ([`items`]); the others call the same, nothing more.
pub(super) fn copy_item(many: bool, span: &Span, dropped: impl FnOnce(), update: impl FnOnce(&Span)) {
    let (shadow, from, to) = span;
    #[cfg(feature = "diagnostics")]
    items::copy(many, shadow, *from, *to, dropped, || update(span));
    #[cfg(not(feature = "diagnostics"))]
    if many && shadow.nothing_new(*from, *to - *from) {
        dropped();
    } else {
        update(span);
    }
}

/// A texture's item: `refresh` (it returns the bytes of title memory read).
/// Diagnostics builds time it by kind ([`items`]).
pub(super) fn texture_item(staging: &crate::texture::Staging, refresh: impl FnOnce(&crate::texture::Staging) -> usize) {
    #[cfg(feature = "diagnostics")]
    items::texture(std::ptr::from_ref(staging) as usize, || refresh(staging));
    #[cfg(not(feature = "diagnostics"))]
    refresh(staging);
}

/// A copy's item's weight: its span's bytes if long, else 0 (the rest).
fn span_weight_min(from: usize, to: usize, long_min: usize) -> u64 {
    let len = to.saturating_sub(from);
    if len >= long_min { len as u64 } else { 0 }
}

/// `Batch::update_us` with the shared counters left to the caller: its
/// microseconds and the bytes copied.
fn update_quiet(shadow: &crate::shadow::Shadow, from: usize, to: usize) -> (u64, usize) {
    let timed = !crate::watch::fast_prep() || super::fine_timers();
    let started = timed.then(std::time::Instant::now);
    let _one = crate::timeline::span("a copy's refresh");
    let copied = shadow.update(from, to - from);
    let us = started.map_or(0, |s| s.elapsed().as_micros() as u64);
    #[cfg(feature = "diagnostics")]
    crate::copystat::range(from, to - from, us, 0);
    (us, copied)
}

/// What a claim's items add to the shared counters, added once.
#[derive(Default)]
pub(super) struct Tally {
    /// Copies found to hold what a refresh would bring (`FLUSHES[2]`).
    pub(super) dropped: u64,
    /// To `PREPARING`'s four.
    pub(super) preparing: [u64; 4],
    /// Number and microseconds of textures checked, by whether they read.
    textures: [(u64, u64); 2],
}

impl Tally {
    fn texture(&mut self, us: u64, read: usize) {
        let (items, elapsed) = &mut self.textures[usize::from(read > 0)];
        *items += 1;
        *elapsed += us;
    }

    fn add(&self) {
        if self.dropped > 0 {
            FLUSHES[2].fetch_add(self.dropped, Ordering::Relaxed);
        }
        for (slot, &n) in PREPARING.iter().zip(&self.preparing) {
            if n > 0 {
                slot.fetch_add(n, Ordering::Relaxed);
            }
        }
        let [(no_read, no_read_us), (read, read_us)] = self.textures;
        if no_read + read > 0 {
            add_refresh_split([0, 0, 0, 0, 0, no_read, read, no_read_us, read_us]);
        }
    }
}

/// The order a fast pass claims its items in.
#[derive(Debug)]
pub(super) struct Plan {
    /// The items: the long ones first, longest first (equal ones in their
    /// order), then the rest in their order.
    pub(super) order: Vec<usize>,
    /// How many are long: claimed one each.
    pub(super) long: usize,
    /// The rest, this many a claim at most.
    pub(super) block: usize,
    /// (By cost) where each claim ends in `order`, instead of `long` and
    /// `block`.
    pub(super) ends: Option<Vec<usize>>,
}

impl Plan {
    /// For items of `weights` (0: of the rest), claimed by `threads`.
    pub(super) fn new(weights: impl Iterator<Item = u64>, threads: usize) -> Plan {
        let (mut long, mut rest) = (Vec::new(), Vec::new());
        for (i, w) in weights.enumerate() {
            if w > 0 {
                long.push((w, i));
            } else {
                rest.push(i);
            }
        }
        // (Stable: equal weights stay in their order.)
        long.sort_by_key(|a| std::cmp::Reverse(a.0));
        let block = block_for(rest.len(), threads);
        Plan::with_block(long.into_iter().map(|(_, i)| i).collect(), rest, block)
    }

    /// `long` (in claim order) then `rest`, `block` a claim.
    pub(super) fn with_block(long: Vec<usize>, rest: Vec<usize>, block: usize) -> Plan {
        let n = long.len();
        let mut order = long;
        order.extend(rest);
        Plan { order, long: n, block: block.max(1), ends: None }
    }

    /// For items estimated to take `costs` (ns), claimed by `threads`
    /// ([`cost::plan`]).
    pub(super) fn by_cost(costs: &[u64], threads: usize) -> Plan {
        let (order, long, ends) = cost::plan(costs, threads);
        Plan { order, long, block: BLOCK, ends: Some(ends) }
    }

    /// How many claims take all the items.
    pub(super) fn claims(&self) -> usize {
        if let Some(ends) = &self.ends {
            return ends.len();
        }
        self.long + (self.order.len() - self.long).div_ceil(self.block)
    }

    /// The items of claim `c` (under [`Plan::claims`]).
    pub(super) fn claim(&self, c: usize) -> &[usize] {
        if let Some(ends) = &self.ends {
            let from = if c == 0 { 0 } else { ends[c - 1] };
            return &self.order[from..ends[c]];
        }
        if c < self.long {
            return &self.order[c..c + 1];
        }
        let from = self.long + (c - self.long) * self.block;
        &self.order[from..(from + self.block).min(self.order.len())]
    }
}

/// The rest's items a claim: [`BLOCK`], or fewer so that each of `threads`
/// has about eight claims of a small pass.
pub(super) fn block_for(rest: usize, threads: usize) -> usize {
    (rest / (threads.max(1) * 8)).clamp(1, BLOCK)
}

/// Calls `work` with every item of `plan`, the next claim to whichever
/// thread is free, each claim's [`Tally`] added once it is done.
pub(super) fn run(plan: Plan, work: impl Fn(usize, &mut Tally) + Send + Sync + 'static) {
    let plan = Arc::new(plan);
    let claims = plan.claims();
    crate::shadow::wide_each(claims, move |c| {
        let mut tally = Tally::default();
        for &i in plan.claim(c) {
            work(i, &mut tally);
        }
        tally.add();
    });
}

#[cfg(not(feature = "diagnostics"))]
fn run_batched(plan: Plan, work: impl Fn(&[usize], &mut Tally) + Send + Sync + 'static) {
    let plan = Arc::new(plan);
    let claims = plan.claims();
    crate::shadow::wide_each(claims, move |c| {
        let mut tally = Tally::default();
        work(plan.claim(c), &mut tally);
        tally.add();
    });
}

/// The ranges of the copies `spans` that the write watch is asked about
/// together, asked ([`crate::watch::ask_ahead`]); `fast`: not even gathered
/// while the submission's one asking stands.
pub(super) fn ask_ahead(fast: bool, spans: &[Span]) {
    if fast && crate::watch::asking_stands() {
        asked_nothing();
        return;
    }
    let ranges: Vec<(usize, usize)> = spans.iter().filter(|r| r.0.asked_ahead()).map(|r| (r.1, r.2)).collect();
    crate::watch::ask_ahead(&ranges);
}

/// Since the last frame-rate line: the front passes joined at once, those
/// with the switch on, their items, claims and long items, this thread's
/// time in them and waiting at their join (ns), and the askings ahead that
/// returned before their filter (the switch on, the one asking standing).
static COUNT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

// Prefilter inputs, skips, and ns; direct-page queries and ns; texture items
// without and with a read and their respective us. Compare existing refresh
// wall and clean/update/tex CPU counters between matched runs for time saved.
static REFRESH_SPLIT: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

fn add_refresh_split(values: [u64; 9]) {
    for (slot, n) in REFRESH_SPLIT.iter().zip(values) {
        if n > 0 {
            slot.fetch_add(n, Ordering::Relaxed);
        }
    }
}

pub(crate) fn note_direct_page(ns: u64) {
    add_refresh_split([0, 0, 0, 1, ns, 0, 0, 0, 0]);
}

pub(super) fn refresh_split_line(frames: f64) {
    if !refresh_shortcuts() {
        return;
    }
    let n: [f64; 9] = std::array::from_fn(|i| REFRESH_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "submit refresh fast per frame (VICTORY_SUBMIT_SPLIT=1): prefilter skipped {:.0}/{:.0} copies in {:.2} ms; \
         direct-page queries {:.0} in {:.2} ms CPU; texture items {:.0} without a read ({:.2} ms CPU), \
         {:.0} with a read ({:.2} ms CPU)",
        n[1], n[0], n[2] / 1e6, n[3], n[4] / 1e6, n[5], n[7] / 1e3, n[6], n[8] / 1e3,
    );
}

/// A front pass joined at once: `items` in `claims`, `took_ns` here, of
/// them `waited_ns` waiting for the helpers.
pub(super) fn count(fast: bool, items: usize, claims: Claims, took_ns: u64, waited_ns: u64) {
    let add = |i: usize, n: u64| COUNT[i].fetch_add(n, Ordering::Relaxed);
    add(0, 1);
    add(1, u64::from(fast));
    add(2, items as u64);
    add(3, claims.claims as u64);
    add(4, claims.long as u64);
    add(5, took_ns);
    add(6, waited_ns);
}

/// An asking ahead returned before its filter ([`on`]).
pub(crate) fn asked_nothing() {
    COUNT[7].fetch_add(1, Ordering::Relaxed);
}

/// The count's line, per frame, with the frame-rate line.
pub(super) fn line(frames: f64) {
    let n: [u64; 8] = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed));
    if n[0] + n[7] == 0 {
        return;
    }
    cost::line(frames);
    let per = |i: usize| n[i] as f64 / frames;
    let ms = |i: usize| n[i] as f64 / 1e6 / frames;
    tracing::info!(
        "the front pass joined at once, per frame (VICTORY_FRONT_FAST={}, a count): {:.1} passes, {:.1} of them with the switch \
         on; {:.0} items in {:.0} claims, {:.1} of them long items claimed first; this thread {:.2} ms working in them and {:.2} ms \
         waiting at their join; {:.1} askings ahead returned before their filter (the submission's one asking stood)",
        if on() { "1" } else { "off" },
        per(0),
        per(1),
        per(2),
        per(3),
        per(4),
        (n[5].saturating_sub(n[6])) as f64 / 1e6 / frames,
        ms(6),
        per(7),
    );
}

/// Tests: the copies' items noted, by the copy (address), with the thread
/// that ran each, while a test watches that copy.
#[cfg(test)]
pub(super) mod trace {
    use std::sync::Mutex;
    use std::thread::ThreadId;

    static WATCHED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static SEEN: Mutex<Vec<(usize, ThreadId)>> = Mutex::new(Vec::new());

    pub(in crate::host) fn watch(keys: &[usize]) {
        WATCHED.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(keys);
    }

    /// What was noted of `keys`, in the order noted, and they are no longer
    /// watched.
    pub(in crate::host) fn take(keys: &[usize]) -> Vec<(usize, ThreadId)> {
        WATCHED.lock().unwrap_or_else(|e| e.into_inner()).retain(|k| !keys.contains(k));
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, others): (Vec<_>, Vec<_>) = seen.drain(..).partition(|s| keys.contains(&s.0));
        *seen = others;
        mine
    }

    pub(in crate::host) fn note(key: usize) {
        if WATCHED.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
            SEEN.lock().unwrap_or_else(|e| e.into_inner()).push((key, std::thread::current().id()));
        }
    }
}

/// Diagnostics builds: the items by kind, counted and timed.
#[cfg(feature = "diagnostics")]
pub(crate) mod items;

/// `VICTORY_FRONT_COST_PLAN=1`: the claims by what the items took before.
pub(crate) mod cost;

#[cfg(test)]
mod tests;

/// The host side's CPU planning as `crate::microbench` times it: no state of
/// a running title is read or changed here, and nothing calls it at run time.
pub(crate) mod bench {
    use super::Plan;
    use crate::host::card_steps::{self, Does};

    /// A fast front pass's claims ([`Plan::new`], or [`Plan::by_cost`] if
    /// `by_cost`), flattened: the items in claim order, how many are long,
    /// how many claims.
    pub(crate) fn front_plan(weights: &[u64], threads: usize, by_cost: bool) -> (Vec<usize>, usize, usize) {
        let plan = if by_cost { Plan::by_cost(weights, threads) } else { Plan::new(weights.iter().copied(), threads) };
        let claims = plan.claims();
        let mut order = Vec::with_capacity(plan.order.len());
        for c in 0..claims {
            order.extend_from_slice(plan.claim(c));
        }
        (order, plan.long, claims)
    }

    /// A step as the card-step plan sees it.
    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Step {
        Copy { dst: usize, src: usize, len: usize, asked: bool },
        Fill { src: usize, len: usize, asked: bool, to: bool },
        Read { from: usize, to: usize, asked: bool },
        Placed { dst: usize, src: usize, len: usize },
    }

    /// Steps made ready for the plan once, so that the plan alone is timed.
    pub(crate) struct Steps(Vec<Does>);

    impl Steps {
        pub(crate) fn new(steps: &[Step]) -> Steps {
            Steps(
                steps
                    .iter()
                    .map(|s| match *s {
                        Step::Copy { dst, src, len, asked } => Does::Copy { dst, src, len, asked },
                        Step::Fill { src, len, asked, to } => Does::Fill { src, len, asked, to },
                        Step::Read { from, to, asked } => Does::Read { from, to, asked },
                        Step::Placed { dst, src, len } => Does::Placed { dst, src, len },
                    })
                    .collect(),
            )
        }
    }

    /// The card-step plan with every dependency looked at
    /// (`card_steps::plan_dependencies`): the steps done on the card, each
    /// with its level, or why not.
    pub(crate) fn card_plan(steps: &Steps, stage: u32, by_order: bool) -> Result<Vec<(usize, u32)>, &'static str> {
        card_steps::plan_dependencies(&steps.0, stage, by_order, &mut None)
    }

    /// [`card_plan`] as `VICTORY_CARD_PLAN_FAST=1` does it
    /// (`card_steps::plan_dependencies_fast`): the same result.
    pub(crate) fn card_plan_fast(steps: &Steps, stage: u32, by_order: bool) -> Result<Vec<(usize, u32)>, &'static str> {
        card_steps::plan_dependencies_fast(&steps.0, stage, by_order, &mut None)
    }

    /// The short way for fills apart from all else
    /// (`card_steps::independent_fills`); `None` where it does not apply.
    pub(crate) fn independent_fills(steps: &Steps, allow_placed: bool) -> Option<Vec<(usize, u32)>> {
        card_steps::independent_fills(&steps.0, allow_placed)
    }
}
