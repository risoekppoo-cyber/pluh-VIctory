//! Index of the page ranges a submission already queried. Keep the old
//! single-range containment rule; adjacent or overlapping queries are not
//! evidence that a single query covered their union.

pub(crate) fn index(ranges: &mut Vec<(usize, usize)>) {
    // Largest end first for identical starts. A range ending no later
    // than an earlier range is wholly contained in it.
    ranges.sort_unstable_by_key(|&(start, end)| (start, std::cmp::Reverse(end)));
    let mut furthest = None;
    ranges.retain(|&(_, end)| {
        if furthest.is_some_and(|prev| end <= prev) {
            return false;
        }
        furthest = Some(end);
        true
    });
}

pub(crate) fn covers(index: &[(usize, usize)], first: usize, last: usize) -> bool {
    // Ends now increase with starts. The last eligible start also reaches
    // furthest; none of the earlier entries can do better.
    let n = index.partition_point(|&(start, _)| start <= first);
    n != 0 && last <= index[n - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_preserves_the_linear_journal_answer() {
        let ranges = [
            (9, 13),
            (2, 6),
            (3, 4),
            (4, 8),
            (8, 9),
            (1, 1),
            (2, 5),
            (2, 6),
        ];
        for mask in 0..1 << ranges.len() {
            let input: Vec<_> = ranges
                .iter()
                .copied()
                .enumerate()
                .filter_map(|(i, r)| (mask & (1 << i) != 0).then_some(r))
                .collect();
            let mut indexed = input.clone();
            index(&mut indexed);
            for first in 0..=14 {
                for last in first..=14 {
                    assert_eq!(
                        covers(&indexed, first, last),
                        input.iter().any(|&(a, b)| a <= first && last <= b)
                    );
                }
            }
        }
    }
}
