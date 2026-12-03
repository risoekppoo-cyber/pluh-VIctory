//! `VICTORY_CARD_RECORD_SENDER=1`: which submissions the sender records the
//! card's lists of, where their slots are, and that what it records from is
//! what the submitting thread read, once. CPU only: no device.

use super::*;

fn admitted() -> SenderAdmit {
    SenderAdmit {
        eligible: true,
        fast: true,
        upcheck: false,
        two_queues: false,
        phase: false,
        sparse: false,
        has_sync: true,
        join_sync: true,
    }
}

#[test]
fn a_submission_meeting_every_precondition_goes_to_the_sender() {
    assert_eq!(sender_admit(&admitted()), Ok(()));
    // A compare alone needs no joined sync.
    let check_only = SenderAdmit {
        has_sync: false,
        join_sync: false,
        ..admitted()
    };
    assert_eq!(sender_admit(&check_only), Ok(()));
}

#[test]
fn each_failed_precondition_falls_back_with_its_reason() {
    let cases: [(SenderAdmit, SenderFallback); 7] = [
        (SenderAdmit { eligible: false, ..admitted() }, SenderFallback::NotAsync),
        (SenderAdmit { fast: false, ..admitted() }, SenderFallback::NotFast),
        (SenderAdmit { upcheck: true, ..admitted() }, SenderFallback::Upcheck),
        (SenderAdmit { two_queues: true, ..admitted() }, SenderFallback::TwoQueues),
        (SenderAdmit { phase: true, ..admitted() }, SenderFallback::Phase),
        (SenderAdmit { sparse: true, ..admitted() }, SenderFallback::Sparse),
        (SenderAdmit { join_sync: false, ..admitted() }, SenderFallback::NoJoin),
    ];
    for (admit, why) in cases {
        assert_eq!(sender_admit(&admit), Err(why), "{admit:?}");
    }
    // Every reason is one of the counted ones, at its own index.
    for (i, why) in SenderFallback::ALL.into_iter().enumerate() {
        assert_eq!(why as usize, i);
    }
}

#[test]
fn the_first_failed_precondition_is_the_reason() {
    let all_bad = SenderAdmit {
        eligible: false,
        fast: false,
        upcheck: true,
        two_queues: true,
        phase: true,
        sparse: true,
        has_sync: true,
        join_sync: false,
    };
    assert_eq!(sender_admit(&all_bad), Err(SenderFallback::NotAsync));
    assert_eq!(sender_admit(&SenderAdmit { eligible: true, ..all_bad }), Err(SenderFallback::NotFast));
    let only_sparse_and_join = SenderAdmit {
        sparse: true,
        join_sync: false,
        ..admitted()
    };
    assert_eq!(sender_admit(&only_sparse_and_join), Err(SenderFallback::Sparse));
}

/// The slots reserved for the sender are exactly where the lists recorded
/// here go: the sync first (the title's parts behind it), the compare last.
#[test]
fn reserved_slots_are_where_recorded_lists_go() {
    let title = || (vec![Some(10u32), Some(11), Some(12)], vec![0usize, 2]);
    for (sync, check) in [(true, true), (true, false), (false, true), (false, false)] {
        let (mut here, mut here_firsts) = title();
        let at_here = place_card_lists(&mut here, &mut here_firsts, sync.then_some(Some(1)), check.then_some(Some(2)));
        let (mut sender, mut sender_firsts) = title();
        let at_sender = place_card_lists(&mut sender, &mut sender_firsts, sync.then_some(None), check.then_some(None));
        assert_eq!(at_here, at_sender);
        assert_eq!(here_firsts, sender_firsts);
        assert_eq!(here.len(), sender.len());
        // The sender's slots are free and its own; the recorded ones are not.
        let slots = (sync.then_some(at_sender.0), check.then_some(at_sender.1));
        assert_eq!(card_slots_ok(&sender, slots.0, slots.1), Ok(()));
        if sync || check {
            assert!(card_slots_ok(&here, slots.0, slots.1).is_err());
        }
        // Patched, the sender's lists are the recorded ones.
        if let Some(at) = at_sender.0 {
            sender[at] = Some(1);
        }
        if let Some(at) = at_sender.1 {
            sender[at] = Some(2);
        }
        assert_eq!(here, sender, "sync {sync}, check {check}");
    }
    let (mut lists, mut firsts) = title();
    assert_eq!(place_card_lists(&mut lists, &mut firsts, Some(Some(1)), Some(Some(2))), (Some(0), Some(4)));
    assert_eq!(lists, vec![Some(1), Some(10), Some(11), Some(12), Some(2)]);
    assert_eq!(firsts, vec![1, 3]);
}

#[test]
fn a_missing_taken_or_shared_slot_is_refused_before_anything_is_recorded() {
    let lists: Vec<Option<u32>> = vec![None, Some(5), None];
    assert!(card_slots_ok(&lists, Some(None), None).unwrap_err().contains("no slot"));
    assert!(card_slots_ok(&lists, None, Some(Some(3))).unwrap_err().contains("past the lists"));
    assert!(card_slots_ok(&lists, Some(Some(1)), None).unwrap_err().contains("holds a list"));
    assert!(card_slots_ok(&lists, Some(Some(0)), Some(Some(0))).unwrap_err().contains("one slot"));
    assert_eq!(card_slots_ok(&lists, Some(Some(0)), Some(Some(2))), Ok(()));
    assert_eq!(card_slots_ok(&lists, None, None), Ok(()));
}

/// A stand-in for the copies: what each read returns, and the reads made.
struct Copies {
    metas: Vec<Option<(Option<BeforeHash>, u64)>>,
    sizes: Vec<u64>,
    reads: std::cell::RefCell<Vec<(&'static str, usize)>>,
}

impl SyncInputs for Copies {
    fn zero(&self, i: usize) -> Option<(Vec<(usize, usize)>, ID3D12Resource)> {
        self.reads.borrow_mut().push(("zero", i));
        None
    }

    fn meta(&self, i: usize) -> Option<(Option<BeforeHash>, u64)> {
        self.reads.borrow_mut().push(("meta", i));
        self.metas[i].clone()
    }

    fn hash_size(&self, i: usize) -> u64 {
        self.reads.borrow_mut().push(("size", i));
        self.sizes[i]
    }
}

#[test]
fn the_frozen_inputs_are_what_the_copies_said_read_once() {
    let copies = Copies {
        metas: vec![Some((None, 1 << 16)), None, Some((None, 3 << 16))],
        sizes: vec![65_536, 0, 131_088],
        reads: Default::default(),
    };
    let frozen = FrozenInputs::read(&copies, 3);
    // Each zero flag taken once, every one before anything else is read.
    let reads = copies.reads.borrow().clone();
    let zeros: Vec<usize> = reads.iter().filter(|r| r.0 == "zero").map(|r| r.1).collect();
    assert_eq!(zeros, vec![0, 1, 2]);
    assert!(reads[..3].iter().all(|r| r.0 == "zero"));
    assert_eq!(reads.len(), 9, "one read of each kind per copy");
    // The recording then reads only the frozen inputs, as often as it likes.
    for _ in 0..2 {
        for i in 0..3 {
            assert_eq!(frozen.meta(i).map(|m| (m.0.is_some(), m.1)), copies.metas[i].clone().map(|m| (m.0.is_some(), m.1)));
            assert_eq!(frozen.hash_size(i), copies.sizes[i]);
            assert!(frozen.zero(i).is_none());
        }
    }
    assert_eq!(copies.reads.borrow().len(), 9, "the copies are not read again");
    // Past the dirty list: nothing.
    assert!(frozen.meta(3).is_none());
    assert_eq!(frozen.hash_size(3), 0);
    let zero_sources = frozen.zero_sources();
    assert!(zero_sources.last.is_none() && zero_sources.earlier.is_empty());
}

#[test]
fn what_a_copy_holds_for_the_compare_is_read_once_per_copy() {
    let mut reads = Vec::new();
    let got = read_once([(7usize, 'a'), (9, 'b'), (7, 'c'), (9, 'd'), (1, 'e')].into_iter(), |item| {
        reads.push(item);
        item
    });
    assert_eq!(reads, vec!['a', 'b', 'e'], "the first range of each copy is read");
    assert_eq!(got.len(), 3);
    assert_eq!((got[&7], got[&9], got[&1]), ('a', 'b', 'e'));
}

#[test]
fn the_frame_line_counts_the_sender_and_each_fallback_then_starts_again() {
    note_sender(Ok(()));
    note_sender(Ok(()));
    note_sender(Err(SenderFallback::Sparse));
    note_sender(Err(SenderFallback::NoJoin));
    note_sender(Err(SenderFallback::NoJoin));
    CARD_SENDER[1].fetch_add(3_000_000, Ordering::Relaxed);
    let line = card_sender_line(1.0);
    assert!(line.contains("2.0 submissions, 3.000 ms recording there"), "{line}");
    assert!(line.contains("sparse 1.0"), "{line}");
    assert!(line.contains("sync not joined 2.0"), "{line}");
    assert!(line.contains("not sent ahead 0.0"), "{line}");
    assert!(!line.ends_with(','), "{line}");
    let again = card_sender_line(1.0);
    assert!(again.contains("0.0 submissions, 0.000 ms"), "{again}");
}
