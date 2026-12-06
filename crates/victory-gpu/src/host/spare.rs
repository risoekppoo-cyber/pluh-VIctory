use super::Spare;

/// Kept things come back by size, the last given first, and nothing is
/// kept past the limit.
#[test]
fn kept_things_come_back_by_size_within_the_limit() {
    let mut spare: Spare<u32> = Spare::new();
    assert_eq!(spare.take(4), None);
    assert_eq!(spare.give(1, 4, 10), None);
    assert_eq!(spare.give(2, 1, 10), None);
    assert_eq!(spare.give(3, 4, 10), None);
    assert_eq!(spare.bytes, 9);
    // Past the limit: handed back, nothing changes.
    assert_eq!(spare.give(4, 4, 10), Some(4));
    assert_eq!(spare.bytes, 9);
    assert_eq!(spare.take(2), None, "no thing of that size");
    assert_eq!(spare.take(4), Some(3));
    assert_eq!(spare.take(4), Some(1));
    assert_eq!(spare.take(4), None);
    assert_eq!(spare.take(1), Some(2));
    assert_eq!(spare.bytes, 0);
    assert!(spare.kept.is_empty());
}

#[test]
fn a_trim_frees_only_what_was_never_asked_for_since_the_last() {
    let mut spare: Spare<u32> = Spare::new();
    for (thing, size) in [(1, 4), (2, 4), (3, 4)] {
        assert_eq!(spare.give(thing, size, 100), None);
    }
    assert!(spare.trim().is_empty());
    assert_eq!(spare.bytes, 12);
    assert_eq!(spare.take(4), Some(3));
    assert_eq!(spare.give(3, 4, 100), None);
    let gone = spare.trim();
    assert_eq!(gone.iter().map(|g| g.1).sum::<u64>(), 8);
    assert_eq!(gone.iter().map(|g| g.0).collect::<Vec<_>>(), vec![1, 2], "the oldest go");
    assert_eq!(spare.bytes, 4);
    assert_eq!(spare.take(4), Some(3));
}

#[test]
fn pressure_trim_keeps_the_working_set_and_the_floor() {
    let mut spare = Spare::new();
    for thing in 1..=4 {
        assert_eq!(spare.give(thing, 4, 16), None);
    }
    assert!(spare.trim_idle_above(8).is_empty());
    for thing in [4, 3, 2] {
        assert_eq!(spare.take(4), Some(thing));
    }
    for thing in [2, 3, 4] {
        assert_eq!(spare.give(thing, 4, 16), None);
    }
    assert_eq!(spare.trim_idle_above(8), vec![(1, 4)]);
    assert_eq!(spare.trim_idle_above(8), vec![(2, 4)]);
    assert!(spare.trim_idle_above(8).is_empty());
}
