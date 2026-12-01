use super::{CardRange, D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION};
use std::sync::Arc;

const JOBS: usize = 12;
pub(crate) const WORDS: usize = 4 * (1 + JOBS);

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

    #[test]
    fn disjoint_jobs_keep_original_result_offsets_and_overlaps_stay_ordered() {
        let mut batch = Batch::new(1 << 24, 0, 2);
        assert!(batch.push(20, 3, 99));
        assert!(batch.push(10, 7, 104));
        assert!(!batch.push(22, 1, 200));
        assert!(!batch.push(8, 3, 200));
        assert!(batch.push(17, 3, 114));
        assert!(!batch.push(0, D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION, 200));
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
}
