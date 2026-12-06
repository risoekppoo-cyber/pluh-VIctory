//! The CPU hot paths `tests/cpu_microbench.rs` times, reachable from outside
//! the crate. Not an interface: the names and shapes follow the code they
//! wrap. Nothing here reads or changes the state of a running title, and
//! nothing calls it at run time.
//!
//! - [`front_plan`]: the claims of a fast front pass (`host/fast.rs`, `Plan`);
//! - [`card_plan`], [`card_plan_fast`], [`independent_fills`]: which steps of a submission are
//!   done on the card, at which level (`host/card_steps.rs`);
//! - [`thin`]: a thin list's stream of words, written and walked
//!   (`list/thin.rs`);
//! - [`constant_round_trip`], [`changed_slots`]: descriptor records
//!   (`descriptor.rs`).

use crate::host::fast::bench as fast;

/// The claims of a fast front pass for items of `weights` (0: not a long
/// item; by cost: the items' estimated ns), claimed by `threads`: the items
/// in claim order, how many were claimed alone first, how many claims.
pub fn front_plan(weights: &[u64], threads: usize, by_cost: bool) -> (Vec<usize>, usize, usize) {
    fast::front_plan(weights, threads, by_cost)
}

/// A step of a submission as the card-step plan sees it. `asked`: flights in
/// the air stop it from being done on the CPU now; `to`: a fill whose memory
/// can be given the bytes on the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CardStep {
    Copy { dst: usize, src: usize, len: usize, asked: bool },
    Fill { src: usize, len: usize, asked: bool, to: bool },
    Read { from: usize, to: usize, asked: bool },
    Placed { dst: usize, src: usize, len: usize },
}

/// Steps made ready for the plan once, so that the plan alone is timed.
pub struct CardSteps(fast::Steps);

impl CardSteps {
    pub fn new(steps: &[CardStep]) -> CardSteps {
        let steps: Vec<fast::Step> = steps
            .iter()
            .map(|s| match *s {
                CardStep::Copy { dst, src, len, asked } => fast::Step::Copy { dst, src, len, asked },
                CardStep::Fill { src, len, asked, to } => fast::Step::Fill { src, len, asked, to },
                CardStep::Read { from, to, asked } => fast::Step::Read { from, to, asked },
                CardStep::Placed { dst, src, len } => fast::Step::Placed { dst, src, len },
            })
            .collect();
        CardSteps(fast::Steps::new(&steps))
    }
}

/// The card-step plan with every dependency looked at: the steps done on the
/// card (by place) each with its level, or why not. `stage` as
/// `VICTORY_CARD_STEPS` (2: copies too).
pub fn card_plan(steps: &CardSteps, stage: u32, by_order: bool) -> Result<Vec<(usize, u32)>, &'static str> {
    fast::card_plan(&steps.0, stage, by_order)
}

/// [`card_plan`] as `VICTORY_CARD_PLAN_FAST=1` does it: the same result,
/// found through interval trees instead of every pair of steps.
pub fn card_plan_fast(steps: &CardSteps, stage: u32, by_order: bool) -> Result<Vec<(usize, u32)>, &'static str> {
    fast::card_plan_fast(&steps.0, stage, by_order)
}

/// The short way for fills apart from all else; `None` where it does not
/// apply.
pub fn independent_fills(steps: &CardSteps, allow_placed: bool) -> Option<Vec<(usize, u32)>> {
    fast::independent_fills(&steps.0, allow_placed)
}

/// A thin list's stream of words (`VICTORY_THIN=1`).
pub mod thin {
    use crate::list::thin::bench as b;

    pub const RESET: u64 = b::RESET;
    pub const CLOSE: u64 = b::CLOSE;
    pub const VIEWPORTS: u64 = b::VIEWPORTS;
    pub const DRAW_INDEXED: u64 = b::DRAW_INDEXED;
    pub const GRAPHICS_TABLE: u64 = b::GRAPHICS_TABLE;
    pub const GRAPHICS_VIEW: u64 = b::GRAPHICS_VIEW;
    pub const DEPTH_BOUNDS: u64 = b::DEPTH_BOUNDS;

    /// A call of plain arguments, as a title list's call writes it.
    #[inline]
    pub fn put(words: &mut Vec<u64>, op: u64, args: &[u64]) {
        b::put(words, op, args);
    }

    /// A call with the bytes of things (viewports, barriers...).
    #[inline]
    pub fn put_with(words: &mut Vec<u64>, op: u64, args: &[u64], blobs: &[&[u8]]) {
        b::put_with(words, op, args, blobs);
    }

    /// A float argument as its word.
    pub fn float_word(v: f32) -> u64 {
        b::float_word(v)
    }

    /// A word as a float argument.
    pub fn word_float(w: u64) -> f32 {
        b::word_float(w)
    }

    /// Walks a stream call by call as the translating threads do: calls,
    /// argument words, and a fold of all of them; `None` if a call runs past
    /// the end.
    pub fn walk(stream: &[u64]) -> Option<(u64, u64, u64)> {
        b::walk(stream)
    }
}

/// A constant buffer view named whole in its record and read back; `None`
/// where it would be a table entry.
#[inline]
pub fn constant_round_trip(address: u64, size: u32) -> Option<(u64, u32)> {
    crate::descriptor::bench::constant_round_trip(address, size)
}

/// The heap slots a changed byte range `[from, end)` of a heap at `start`
/// with slots of `step` bytes covers, at most `count`.
#[inline]
pub fn changed_slots(from: usize, end: usize, start: usize, step: u64, count: u32) -> std::ops::Range<u64> {
    crate::descriptor::bench::changed_slots(from, end, start, step, count)
}
