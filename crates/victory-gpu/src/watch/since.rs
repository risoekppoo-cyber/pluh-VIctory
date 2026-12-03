//! The journal's pages by the asking that last found each written
//! (`VICTORY_REFRESH_NAMED`): which pages of a range were noted after a
//! given asking, found without going through every page ever written in
//! the range.
//!
//! A refresh of a range that was taken whole as of asking N
//! (`Shadow::ranged`) copies only pages noted after N: every other page of
//! it was last written at N or before, and the copy holds it as of N.
//! [`super::writes`] lists every page ever written in the range, about all
//! 2,784 pages of the world's 174 MiB view copy, 13 times a frame; this
//! lists the few noted since.

use std::collections::BTreeSet;

/// `(asking, page)` for each page of the journal's `written`, and only
/// those: kept equal to it by `Journal::note`, its one writer.
#[derive(Default)]
pub(super) struct BySince(BTreeSet<(u64, usize)>);

/// The fewest pages [`BySince::since`] looks at before it gives up for the
/// whole list: below this a range's own pages cost about nothing.
const LOOK_AT_LEAST: usize = 64;

impl BySince {
    pub(super) const fn new() -> Self {
        Self(BTreeSet::new())
    }

    /// `page`, last found written by asking `before` (`None`: never), was
    /// found written by `now`.
    pub(super) fn moved(&mut self, page: usize, before: Option<u64>, now: u64) {
        if let Some(before) = before {
            self.0.remove(&(before, page));
        }
        self.0.insert((now, page));
    }

    /// Removes `page` noted at `at` when its memory is unmapped/remapped.
    pub(super) fn remove(&mut self, page: usize, at: u64) {
        self.0.remove(&(at, page));
    }

    /// How many pages it holds (`written`'s length, if it is kept right).
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }

    /// The pages of `[first, last)` last noted by an asking after `since`,
    /// with that asking, in page order. `None` if more pages of all memory
    /// were noted since than the range has (at least [`LOOK_AT_LEAST`]):
    /// looking through them would cost more than the range's own pages.
    pub(super) fn since(&self, first: usize, last: usize, since: u64) -> Option<Vec<(usize, u64)>> {
        let most = last.saturating_sub(first).max(LOOK_AT_LEAST);
        let mut out = Vec::new();
        for (seen, &(at, page)) in self.0.range((since.saturating_add(1), 0)..).enumerate() {
            if seen >= most {
                return None;
            }
            if (first..last).contains(&page) {
                out.push((page, at));
            }
        }
        out.sort_unstable_by_key(|&(page, _)| page);
        Some(out)
    }
}

/// What [`super::writes_named`] answers: the number of this asking, every
/// page of the range ever written (`all`: if asked for, or if `named` could
/// not be had), and the pages noted after the asking the caller named
/// (`named`), both `(page, asking)` in page order and from one look at the
/// journal.
pub(crate) struct Answer {
    pub(crate) now: u64,
    pub(crate) all: Option<Vec<(usize, u64)>>,
    pub(crate) named: Option<Vec<(usize, u64)>>,
}

/// For short ranges in one shard, read its address-ordered journal directly.
/// The global index may otherwise visit many unrelated writes before giving
/// up and reading the same shard. Full and comparison answers keep their
/// current path.
fn local_range(first: usize, last: usize, since: u64, all: bool) -> bool {
    !all && since > 0 && last > first && last - first <= 8
        && (first >> super::SHARD_SHIFT) == ((last - 1) >> super::SHARD_SHIFT)
}

fn local_answer(shard: &super::Shard, first: usize, last: usize, now: u64, since: u64) -> Answer {
    let named = shard.written.range(first..last)
        .filter_map(|(&page, &asking)| (asking > since).then_some((page, asking)))
        .collect();
    Answer { now, all: None, named: Some(named) }
}

/// [`Answer`]'s lists of `[first, last)` from journal `j`: the named ones
/// if `since` is not 0, every page if `all` or if the named could not be had.
pub(super) fn answer(j: &super::Journal, first: usize, last: usize, now: u64, since: u64, all: bool) -> Answer {
    if !all && since > 0 && crate::host::submit_fast() && j.notes.super_all_at_or_below(first, last, since) {
        return Answer { now, all: None, named: Some(Vec::new()) };
    }
    if local_range(first, last, since, all) && crate::asked_for!("VICTORY_JOURNAL_LOCAL_NAMED") {
        let shard = j.notes.read(super::shard_of(first));
        return local_answer(&shard, first, last, now, since);
    }
    let named = if since > 0 {
        j.by_asking.read().unwrap_or_else(|e| e.into_inner()).since(first, last, since)
    } else {
        None
    };
    let all = (all || named.is_none()).then(|| j.notes.range(first, last));
    Answer { now, all, named }
}

/// [`answer`] with the range's shard locks already held (renderer port #7).
pub(super) fn answer_held(
    j: &super::Journal,
    held: &super::Held<'_>,
    first: usize,
    last: usize,
    now: u64,
    since: u64,
    all: bool,
) -> Answer {
    if !all && since > 0 && crate::host::submit_fast() && j.notes.super_all_at_or_below(first, last, since) {
        return Answer { now, all: None, named: Some(Vec::new()) };
    }
    if local_range(first, last, since, all) && crate::asked_for!("VICTORY_JOURNAL_LOCAL_NAMED") {
        return local_answer(held.shard(first), first, last, now, since);
    }
    let named = if since > 0 {
        j.by_asking.read().unwrap_or_else(|e| e.into_inner()).since(first, last, since)
    } else {
        None
    };
    let all = (all || named.is_none()).then(|| held.range(first, last));
    Answer { now, all, named }
}

#[cfg(test)]
mod tests {
    use super::BySince;
    use std::collections::BTreeMap;

    #[test]
    fn performance_local_answer_is_the_same_journal_snapshot() {
        use super::super::{SHARD_SHIFT, Shard};
        let mut shard = Shard::new();
        let mut by = BySince::new();
        for (page, before, at) in [(1, None, 2), (3, None, 6), (3, Some(6), 10), (6, None, 7), (8, None, 9)] {
            shard.written.insert(page, at);
            by.moved(page, before, at);
        }
        for first in 0..9 {
            for last in first + 1..=first + 8 {
                for since in 1..11 {
                    let direct = super::local_answer(&shard, first, last, 11, since);
                    assert_eq!(direct.now, 11);
                    assert!(direct.all.is_none());
                    assert_eq!(direct.named, by.since(first, last, since));
                }
            }
        }
        let boundary = 1 << SHARD_SHIFT;
        assert!(!super::local_range(boundary - 2, boundary + 1, 4, false));
        assert!(super::local_range(boundary - 2, boundary, 4, false));
        assert!(!super::local_range(1, 2, 4, true));
        assert!(!super::local_range(1, 2, 0, false));
    }

    /// Kept beside a `written` map as `note` keeps it, the index answers as
    /// a look through `written` does, and gives up past its bound.
    #[test]
    fn named_pages_are_those_noted_after_the_asking() {
        let (mut written, mut by) = (BTreeMap::<usize, u64>::new(), BySince::new());
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for now in 1..400u64 {
            for _ in 0..next(6) {
                let page = 1000 + next(300) as usize;
                // (Askings may note out of order: the index follows `written`.)
                let at = if next(10) == 0 { now.saturating_sub(3).max(1) } else { now };
                let before = written.insert(page, at);
                by.moved(page, before, at);
            }
            assert_eq!(by.len(), written.len());
            let first = 1000 + next(200) as usize;
            let last = first + 1 + next(250) as usize;
            let since = now.saturating_sub(next(8));
            let expected: Vec<(usize, u64)> =
                written.range(first..last).filter(|&(_, &w)| w > since).map(|(&p, &w)| (p, w)).collect();
            let noted_since = written.values().filter(|&&w| w > since).count();
            match by.since(first, last, since) {
                Some(got) => assert_eq!(got, expected, "since {since}, [{first}, {last})"),
                None => assert!(noted_since >= (last - first).max(super::LOOK_AT_LEAST), "gave up early"),
            }
        }
        // Past the bound: the whole list instead.
        assert!(by.since(1000, 1001, 0).is_none());
    }
}
