//! The batch of compare jobs one dispatch carries (`VICTORY_PLUH_COMPARE_BATCH=1`).
//!
//! The compare ([`CARD_COMPARE`](crate::host::CARD_COMPARE)) costs one pass per range:
//! they were 514 a frame in run 102. A job is a range: its first piece, how many, and
//! where its flags go in `differs`. Jobs whose pieces do not overlap can share one
//! dispatch, each group finding its own job through the jobs' end groups, which rise.
//!
//! # What a job costs, and why there are twelve
//!
//! A job is four root constants (first piece, length, result dword, end group) after the
//! four the batch's own header takes (`size`, `skew`, `compare`, `count`). D3D12 allows
//! a root signature 64 dwords, and charges two for each root descriptor:
//!
//! ```text
//! 4 + 4 * JOBS   root constants
//! 2 + 2 + 2      SRV(t0), UAV(u0), UAV(u1)
//! ```
//!
//! so 58 of the 64 are used here and one more job would need 62: `JOBS` cannot go past
//! 13 without a smaller job. Two dwords a job (`first`, `count`, the result offsets
//! taken as cumulative, which the plan's `at` already is) would allow 27, but the depth
//! is not what the compare is short of: one group hashes a whole 64 KiB piece, and a
//! batch only forms between ranges of the same copy that do not overlap, which after
//! `joined` merges them is rarely more than a few. Raising it would not pay for the
//! arithmetic the shader would need to find a job.
use super::{CardRange, D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION};
use std::sync::Arc;

/// Ranges one dispatch may carry (see the header for what stops it rising).
const JOBS: usize = 12;
/// The batch's root constants: `size`, `skew`, `compare`, `count`, then `JOBS` jobs.
pub(crate) const WORDS: usize = 4 * (1 + JOBS);

// The shader's root signature says this number out loud
// (`RootConstants(num32BitConstants=52, b0)` in `CARD_COMPARE`, which the preprocessor
// cannot take from here). A `JOBS` that outgrew it would be a root signature that
// disagreed with what `SetComputeRoot32BitConstants` writes, which the debug layer calls
// a hole and a driver may call a removed device.
const _: () = assert!(
    WORDS == 52,
    "CARD_COMPARE's batch root signature says 52 dwords"
);

pub(crate) struct Batch {
    pub words: [u32; WORDS],
    pub groups: u32,
}

impl Batch {
    pub fn new(size: u32, skew: u32, mode: u32) -> Self {
        let mut words = [0; WORDS];
        words[..3].copy_from_slice(&[size, skew, mode]);
        Self { words, groups: 0 }
    }

    /// Record disjoint hash ranges with their original result offsets.
    pub fn push(&mut self, first: u32, count: u32, result: u32) -> bool {
        let jobs = self.words[3] as usize;
        let Some(end) = first.checked_add(count) else {
            return false;
        };
        if jobs == JOBS
            || count == 0
            || count > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION - self.groups
            || self.words[4..4 + jobs * 4]
                .chunks_exact(4)
                .any(|j| first < j[0] + j[1] && end > j[0])
        {
            return false;
        }
        self.groups += count;
        self.words[3] += 1;
        self.words[4 + jobs * 4..8 + jobs * 4].copy_from_slice(&[
            first,
            count,
            result,
            self.groups,
        ]);
        true
    }
}

pub(super) fn take<'a>(
    first: &CardRange,
    rest: &mut std::iter::Peekable<impl Iterator<Item = &'a CardRange>>,
    size: u32,
    mode: u32,
) -> Batch {
    let mut batch = Batch::new(size, first.span.skew, mode);
    if batch.push(first.span.first, first.span.pieces, first.at) {
        while let Some(next) = rest.peek() {
            if !Arc::ptr_eq(&first.shadow, &next.shadow)
                || first.picked != next.picked
                || first.span.skew != next.span.skew
                || !batch.push(next.span.first, next.span.pieces, next.at)
            {
                break;
            }
            rest.next();
        }
    }
    batch
}

#[cfg(test)]
mod tests {
    use super::*;

    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;

    /// The job a dispatched group belongs to, as `CARD_COMPARE` finds it: the job, the
    /// piece of it, and the dword of `differs` its flag goes to. `None` past the batch.
    ///
    /// The shader's arithmetic exactly: the jobs' end groups rise, so the first whose
    /// end is past the group is the job, and what is left of the group after the ends
    /// before it is the piece.
    fn chosen(group: u32, words: &[u32; WORDS]) -> Option<(usize, u32, u32)> {
        let count = words[3];
        let (mut n, mut begin) = (0u32, 0u32);
        while n < count && group >= words[4 + n as usize * 4 + 3] {
            begin = words[4 + n as usize * 4 + 3];
            n += 1;
        }
        if n >= count {
            return None;
        }
        let at = group - begin;
        let job = 4 + n as usize * 4;
        Some((n as usize, words[job] + at, words[job + 2] + at))
    }

    /// Batches in the shapes a frame makes: one piece a range (the common case), one
    /// range a copy, ranges out of order, and a batch that could not take a range.
    fn batches() -> Vec<([(u32, u32, u32); JOBS], usize)> {
        let mut out = Vec::new();
        let all = |f: &dyn Fn(usize) -> (u32, u32, u32)| {
            let mut jobs = [(0, 0, 0); JOBS];
            for (i, job) in jobs.iter_mut().enumerate() {
                *job = f(i);
            }
            jobs
        };
        out.push((all(&|i| (100 + i as u32, 1, 7 + i as u32)), JOBS));
        out.push((all(&|i| (4 * i as u32, 4, 1000 - i as u32)), JOBS));
        out.push((all(&|i| (900 - 5 * i as u32, 5, i as u32)), JOBS));
        let mut three = [(0, 0, 0); JOBS];
        three[0] = (20, 3, 99);
        three[1] = (10, 7, 104);
        three[2] = (17, 3, 114);
        out.push((three, 3));
        out
    }

    #[test]
    fn disjoint_jobs_keep_original_result_offsets_and_overlaps_stay_ordered() {
        let mut batch = Batch::new(1 << 24, 0, 2);
        assert!(batch.push(20, 3, 99));
        assert!(batch.push(10, 7, 104));
        assert!(!batch.push(22, 1, 200));
        assert!(!batch.push(8, 3, 200));
        assert!(batch.push(17, 3, 114));
        assert!(!batch.push(0, MOST, 200));
        assert_eq!(batch.groups, 13);
        assert_eq!(
            &batch.words[..16],
            &[
                1 << 24,
                0,
                2,
                3,
                20,
                3,
                99,
                3,
                10,
                7,
                104,
                10,
                17,
                3,
                114,
                13
            ]
        );
    }

    /// Every group a batch dispatches is one piece of one job, and every piece of every
    /// job is that group and no other: no piece hashed twice, none left out, and each
    /// flag lands on the dword its range asked for.
    #[test]
    fn every_dispatched_group_is_one_piece_of_one_job() {
        for (jobs, used) in batches() {
            let mut batch = Batch::new(1 << 26, 0, 2);
            for &(first, count, result) in &jobs[..used] {
                assert!(batch.push(first, count, result), "{first} {count}");
            }
            let mut seen = Vec::new();
            for group in 0..batch.groups {
                let (n, piece, out) = chosen(group, &batch.words).expect("a group of the batch");
                assert!(n < used);
                let (first, count, result) = jobs[n];
                assert!(
                    piece >= first && piece < first + count,
                    "{piece} outside job {n}"
                );
                assert_eq!(out, result + (piece - first));
                seen.push(piece);
            }
            let total: u32 = jobs[..used].iter().map(|j| j.1).sum();
            assert_eq!(batch.groups, total);
            seen.sort_unstable();
            let mut wanted: Vec<u32> = jobs[..used].iter().flat_map(|j| j.0..j.0 + j.1).collect();
            wanted.sort_unstable();
            assert_eq!(seen, wanted, "pieces hashed once each");
        }
    }

    /// The groups past the last job are not part of the batch: the shader returns before
    /// it reads a job, and the host dispatches `groups`, never more.
    #[test]
    fn groups_past_the_last_job_belong_to_no_job() {
        let mut batch = Batch::new(1 << 20, 0, 0);
        assert!(batch.push(0, 2, 0));
        assert!(batch.push(5, 1, 2));
        assert_eq!(batch.groups, 3);
        assert!(chosen(0, &batch.words).is_some());
        assert!(chosen(2, &batch.words).is_some());
        for group in 3..8 {
            assert_eq!(chosen(group, &batch.words), None, "group {group}");
        }
        let empty = Batch::new(1 << 20, 0, 0);
        assert_eq!(chosen(0, &empty.words), None);
    }

    /// Ranges that touch join one batch (their pieces are still disjoint); ranges that
    /// overlap, a repeat, nothing, and an end past the last piece do not.
    #[test]
    fn touching_ranges_join_and_overlapping_ones_do_not() {
        let mut batch = Batch::new(1 << 24, 7, 1);
        assert!(batch.push(0, 4, 0));
        assert!(batch.push(4, 4, 4), "touching");
        assert!(!batch.push(3, 2, 8), "overlapping the first");
        assert!(!batch.push(7, 1, 8), "inside the second");
        assert!(!batch.push(8, 0, 8), "empty");
        assert!(batch.push(8, 1, 8));
        assert!(!batch.push(u32::MAX, 1, 9), "past the last piece");
        assert!(!batch.push(u32::MAX - 1, 2, 9), "ending past it");
        assert_eq!(batch.words[3], 3);
        assert_eq!(batch.groups, 9);
    }

    /// Twelve jobs, and the thirteenth is left for the next dispatch: the root constants
    /// have no room for it.
    #[test]
    fn a_batch_holds_its_jobs_and_no_more() {
        let mut batch = Batch::new(1 << 24, 0, 2);
        for i in 0..JOBS {
            assert!(batch.push(i as u32, 1, i as u32), "job {i}");
        }
        assert_eq!(batch.words[3] as usize, JOBS);
        assert!(!batch.push(JOBS as u32, 1, JOBS as u32));
        assert_eq!(batch.groups as usize, JOBS);
        assert_eq!(JOBS, 12, "the shader's `uint4 jobs[12]`");
    }

    /// A dispatch may not ask for more groups than D3D12 takes in one dimension, so a
    /// job that would take the batch past it is left to the next dispatch, and the one
    /// that fills it exactly is taken.
    #[test]
    fn a_batch_never_asks_for_more_groups_than_one_dispatch_takes() {
        let mut batch = Batch::new(1 << 20, 0, 2);
        assert!(batch.push(0, MOST - 2, 0));
        assert!(batch.push(MOST, 2, MOST - 2), "fills it exactly");
        assert_eq!(batch.groups, MOST);
        assert!(!batch.push(MOST + 2, 1, 0));
    }

    /// The shader's root signature, its job array and `WORDS` are one number in three
    /// places: the host writes `WORDS` constants, the signature reserves them, and the
    /// array holds `JOBS` of them.
    #[test]
    fn the_root_signature_and_the_job_array_agree_with_the_words() {
        let source = crate::host::CARD_COMPARE;
        let batch = source
            .split_once("#ifdef PLUH_BATCH")
            .expect("the batch half")
            .1
            .split_once("#else")
            .expect("the plain half")
            .0;
        let constants = batch
            .split_once("num32BitConstants=")
            .expect("a root signature")
            .1
            .split_once(',')
            .expect("a number")
            .0
            .parse::<usize>()
            .expect("a number");
        assert_eq!(
            constants, WORDS,
            "SetComputeRoot32BitConstants writes WORDS"
        );
        let jobs = batch
            .split_once("uint4 jobs[")
            .expect("the job array")
            .1
            .split_once(']')
            .expect("a length")
            .0
            .parse::<usize>()
            .expect("a length");
        assert_eq!(jobs, JOBS, "the array holds every job of a batch");
    }
}
