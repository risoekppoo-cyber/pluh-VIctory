//! The item counts add up on constructed passes of each kind: dropped
//! checks (with their pieces, and told before any lock), copies refreshed
//! (checked in the item or not), textures read and not. Device-free: host
//! copies of plain write-watched memory (`Shadow::unbacked`).

use super::super::{Span, at_once};
use super::seen::{self, Seen};
use super::{AT_ONCE, CHECKED, Kind, MARKS, N, NS, PER, PIECE, PIECES, pieces, shared, text, texture};
use crate::shadow::Shadow;
use std::sync::Arc;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

const LEN: usize = 1 << 16;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

fn alloc(len: usize, flags: u32) -> usize {
    // SAFETY: a plain allocation (never given back: copies of it stay in the
    // write watch's books).
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | flags, PAGE_READWRITE) } as usize;
    assert_ne!(at, 0);
    at
}

/// `n` copies of fresh write-watched title memory, their spans whole.
fn copies(n: usize) -> Vec<Span> {
    (0..n)
        .map(|i| {
            let title = alloc(LEN, MEM_WRITE_WATCH);
            // SAFETY: the test's own memory.
            unsafe { std::ptr::write_bytes(title as *mut u8, i as u8 + 1, LEN) };
            let data = alloc(LEN, 0);
            (Shadow::unbacked(title as u64, data as *mut u8, LEN as u64, false), title, title + LEN)
        })
        .collect()
}

fn key(span: &Span) -> usize {
    Arc::as_ptr(&span.0) as usize
}

/// A pass of `spans` (on `fast`, checked in the items if `many`), what its
/// items noted, and the shared counts before and after it.
fn pass(fast: bool, spans: &[Span], many: bool) -> (Vec<Seen>, [u64; 2 * PER], [u64; 2 * PER]) {
    let keys: Vec<usize> = spans.iter().map(key).collect();
    seen::watch(&keys);
    let before = shared();
    at_once(fast, spans.to_vec(), Vec::new(), many);
    let after = shared();
    (seen::take(&keys), before, after)
}

/// Each item once, all of `kind`, each one's time at least its check's,
/// and the shared counts grown by at least as many of that kind.
fn all_of(kind: Kind, seen: &[Seen], n: usize, before: &[u64; 2 * PER], after: &[u64; 2 * PER]) {
    assert_eq!(seen.len(), n, "every item noted once");
    assert!(seen.iter().all(|s| s.1 == kind), "all {kind:?}: {:?}", seen.iter().map(|s| s.1).collect::<Vec<_>>());
    assert!(seen.iter().all(|s| s.3 <= s.2), "an item's check is part of its time");
    let grew = after[N + kind as usize].saturating_sub(before[N + kind as usize]);
    assert!(grew >= n as u64, "{grew} {kind:?} counted of {n}");
    let ns: u64 = seen.iter().map(|s| s.2).sum();
    assert!(after[NS + kind as usize].saturating_sub(before[NS + kind as usize]) >= ns, "their time counted");
    let here = seen.iter().filter(|s| s.5).count() as u64;
    assert!(after[PER + N + kind as usize].saturating_sub(before[PER + N + kind as usize]) >= here, "this thread's share counted");
}

/// Copies never refreshed: their checks cannot drop them, so every item is
/// a copy refreshed, its check's time counted; unchecked, no check time.
#[test]
fn copies_refreshed_count_with_their_checks() {
    for fast in [false, true] {
        let spans = copies(40);
        let (seen, before, after) = pass(fast, &spans, true);
        all_of(Kind::Copied, &seen, 40, &before, &after);
        let checked: u64 = seen.iter().map(|s| s.3).sum();
        assert!(after[CHECKED].saturating_sub(before[CHECKED]) >= checked);
        let spans = copies(10);
        let (seen, before, after) = pass(fast, &spans, false);
        all_of(Kind::Copied, &seen, 10, &before, &after);
        assert!(seen.iter().all(|s| s.3 == 0), "not checked in the item");
    }
}

/// Copies brought up to date and asked about by the submission's one
/// asking: their checks drop them, each with its pieces, which add up to
/// its time; spans outside their copies are dropped before any lock.
#[test]
fn dropped_checks_count_with_their_pieces() {
    let spans = copies(24);
    at_once(false, spans.clone(), Vec::new(), false);
    let ranges: Vec<(usize, usize)> = spans.iter().map(|s| (s.1, s.2)).collect();
    crate::watch::ask_once(&ranges);
    let (seen, before, after) = pass(true, &spans, true);
    crate::watch::ask_once_end();
    if !crate::watch::once() {
        // (`VICTORY_ASK_ONCE=0`: no standing asking, nothing is dropped.)
        return;
    }
    all_of(Kind::Dropped, &seen, 24, &before, &after);
    for s in &seen {
        let pieces = s.4.expect("a check that took its locks has its pieces");
        assert_eq!(pieces.iter().sum::<u64>(), s.2, "the pieces are the check's time");
    }
    let pieces: u64 = seen.iter().flat_map(|s| s.4.unwrap()).sum();
    let grew: u64 = (0..PIECES).map(|i| after[PIECE + i].saturating_sub(before[PIECE + i])).sum();
    assert!(grew >= pieces, "the pieces counted");
    // Spans that miss their copies: told before any lock.
    let outside: Vec<Span> = copies(5).into_iter().map(|(shadow, _, to)| (shadow, to, to + LEN)).collect();
    let (seen, before, after) = pass(false, &outside, true);
    all_of(Kind::Dropped, &seen, 5, &before, &after);
    assert!(seen.iter().all(|s| s.4.is_none()), "no pieces");
    assert!(after[AT_ONCE].saturating_sub(before[AT_ONCE]) >= 5);
}

/// Textures: by what their refresh read; on the test's own thread, this
/// thread's share.
#[test]
fn textures_count_by_what_they_read() {
    let keys = [Box::into_raw(Box::new(0u8)) as usize, Box::into_raw(Box::new(0u8)) as usize];
    seen::watch(&keys);
    let before = shared();
    texture(keys[0], || 0);
    texture(keys[1], || 4096);
    texture(keys[1], || 4096);
    let after = shared();
    let seen = seen::take(&keys);
    let kinds: Vec<Kind> = seen.iter().map(|s| s.1).collect();
    assert_eq!(kinds, [Kind::TextureUnread, Kind::TextureRead, Kind::TextureRead]);
    assert!(seen.iter().all(|s| s.5), "the test's thread is not a helper");
    for (kind, n) in [(Kind::TextureUnread, 1), (Kind::TextureRead, 2)] {
        assert!(after[N + kind as usize] - before[N + kind as usize] >= n);
        assert!(after[PER + N + kind as usize] - before[PER + N + kind as usize] >= n);
    }
}

/// The pieces: from each mark to the next, a mark not made adding nothing;
/// none without the last mark.
#[test]
fn the_pieces_of_a_check() {
    let marks: [u64; MARKS] = std::array::from_fn(|i| 100 + 10 * i as u64);
    let all = pieces(50, marks, 300).unwrap();
    assert_eq!(all, [50, 10, 10, 10, 10, 10, 10, 10, 10, 120]);
    assert_eq!(all.iter().sum::<u64>(), 250);
    let mut missing = marks;
    missing[3] = 0;
    missing[4] = 0;
    let some = pieces(50, missing, 300).unwrap();
    assert_eq!(some[3] + some[4] + some[5], 0, "ranged not taken: its pieces are nothing");
    missing[8] = 0;
    assert!(pieces(50, missing, 300).is_none());
}

/// The line: per frame, all threads and this thread's share, the pieces
/// summed as held.
#[test]
fn the_line_reads_per_frame() {
    let mut n = [0u64; 2 * PER];
    n[N + Kind::Dropped as usize] = 2000;
    n[PER + N + Kind::Dropped as usize] = 400;
    n[NS + Kind::Dropped as usize] = 4_000_000;
    n[PIECE + 8] = 2_000_000;
    n[PIECE + 7] = 1_000_000;
    n[N + Kind::TextureRead as usize] = 20;
    let line = text(&n, 2.0);
    assert!(line.contains("copy checks dropped 1000 (200) in 2.00 ms (0.00)"), "{line}");
    assert!(line.contains("the journal waiting 0.00 (0.00) held 1.50 (0.00) of which the range of its pages 1.00 (0.00)"), "{line}");
    assert!(line.contains("copied waiting 0.00 (0.00) held 1.50 (0.00)"), "{line}");
    assert!(line.contains("textures read 10 (0)"), "{line}");
}
