use std::sync::{Arc, OnceLock};

pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("VICTORY_PLUH_READBACK").is_some_and(|v| v == "1"))
}

/// All flagged pieces in one range, including flags contributed by overlapping ranges.
/// The caller supplies the sorted, deduplicated flags for the whole plan.
pub(super) fn selected(
    flags: &[(usize, u32)],
    copy: usize,
    first: u32,
    count: u32,
) -> impl Iterator<Item = u32> + '_ {
    let start = flags.partition_point(|&key| key < (copy, first));
    flags[start..]
        .iter()
        .take_while(move |&&(id, p)| id == copy && p - first < count)
        .map(move |&(_, p)| p - first)
}

/// Each emitted copy preserves the order and exact byte coverage of its input.
/// The CPU merge and hash checks continue to use the original pieces.
pub(super) fn record<T>(
    pieces: &[(Arc<T>, usize, usize, u64)],
    mut emit: impl FnMut(&T, usize, usize, u64),
) {
    let mut remaining = pieces;
    while let Some(((owner, lo, hi, dest), tail)) = remaining.split_first() {
        let mut end = *hi;
        remaining = tail;
        while let Some(((next, from, to, dest_next), rest)) = remaining.split_first() {
            if !Arc::ptr_eq(owner, next)
                || *from != end
                || dest.checked_add((end - lo) as u64) != Some(*dest_next)
            {
                break;
            }
            end = *to;
            remaining = rest;
        }
        emit(owner, *lo, end, *dest);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_selection_matches_per_piece_probes() {
        let flags = [(2, 1), (2, 3), (2, 4), (2, 7), (4, 0), (4, u32::MAX)];
        for id in 0..6 {
            for first in 0..10 {
                for count in 0..10 {
                    let old: Vec<_> = (0..count)
                        .filter(|p| flags.binary_search(&(id, first + p)).is_ok())
                        .collect();
                    assert_eq!(selected(&flags, id, first, count).collect::<Vec<_>>(), old);
                }
            }
        }
        assert_eq!(selected(&flags, 4, u32::MAX, 1).next(), Some(0));
    }

    #[test]
    fn only_joins_contiguous_bytes_of_the_same_resource() {
        let a = Arc::new(1);
        let b = Arc::new(2);
        let pieces = [
            (a.clone(), 1, 3, 0),
            (a.clone(), 3, 6, 2),
            (a.clone(), 8, 9, 5),
            (b.clone(), 9, 10, 6),
            (b.clone(), 10, 11, 12),
            (b, 10, 11, 13),
        ];
        let mut commands = Vec::new();
        record(&pieces, |owner, lo, hi, dest| {
            commands.push((*owner, lo, hi, dest))
        });
        assert_eq!(
            commands,
            [
                (1, 1, 6, 0),
                (1, 8, 9, 5),
                (2, 9, 10, 6),
                (2, 10, 11, 12),
                (2, 10, 11, 13)
            ]
        );
        record::<i32>(&[], |_, _, _, _| panic!("empty plan"));
    }
}
