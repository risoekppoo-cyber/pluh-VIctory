//! The no-store rule in shadow mode (diagnostics builds only; nothing it does changes
//! what is declared, compared, twinned or fetched): of the pieces the
//! compare after a submission hashes, which it could leave out because no
//! invocation of that submission can write any byte of them.
//!
//! Each declaration of a range written ([`HostList::defer_gpu_write`]) is
//! noted with whether it came through a table entry whose program has no
//! store or atomic that can reach it ([`through`], from `draw.rs`). Every
//! other declaration counts as a write: root views, stores by address, our
//! own copies, a slot picked by index, and an entry the translator cannot
//! tell of. A compare piece is predicted removable only when a no-store
//! declaration covers it and no write of the whole submission (all its
//! lists, every draw and dispatch, rebinding included, and any copy of the
//! same title bytes) touches any byte of the piece.
//!
//! Three cases the translator's per-entry fact does not cover:
//!
//! - **A program that may store through a view it picks from the view heap**
//!   ([`may_pick`]): its writes fall outside its entries. Its index is
//!   computed (from a buffer, per lane), so the host cannot bound the slots
//!   it picks: the range it picks from is the whole bound view heap, and the
//!   table entries with no store name views in that same heap. So in a
//!   submission with such a program nothing is removable; what would have
//!   been is counted as held back.
//! - **A root UAV** ([`root_view`]): its write range runs from the bound
//!   address (less the up to 15 bytes its raw view starts below it) to the
//!   end of the title buffer, whatever `VICTORY_ROOT_UAV_MB` cuts the
//!   declaration to: a constant in the code can move the address.
//! - **Stages** ([`no_store_entry`]): an entry is no-store only if no entry
//!   of another stage of the pipeline at the same root parameter and slot
//!   is written (`victory_shader::written::across_stages`).
//!
//! The safety check: a piece predicted removable that the compare then
//! finds changed is counted, and the first one's range is logged. The
//! switch that would skip such pieces waits for a world run that shows none.

use super::{AddressHash, CardPlan, HostList, torn};
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use victory_shader::UsedResource;

/// Whether entry `u` of a stage of a pipeline whose stages' entries are
/// `stages` is one no store reaches: an unordered access entry its program
/// does not write, and no entry of any stage at the same root parameter and
/// slot is written. (`stages` may hold `u`'s own stage; empty: `u` alone.)
pub(crate) fn no_store_entry(u: &UsedResource, stages: &[&[UsedResource]]) -> bool {
    if u.kind != victory_shader::ResourceType::Uav || u.written {
        return false;
    }
    let mut all: Vec<&[UsedResource]> = vec![std::slice::from_ref(u)];
    all.extend_from_slice(stages);
    !victory_shader::written::across_stages(&all)[0][0]
}

/// Whether a stage may store through a view it picks from the view heap: it
/// stores, a program of it has the view heap among its parameters, and the
/// host's tracing of its descriptors (`crate::picked`) has not said no. That
/// tracing is asked only with `VICTORY_PICKED_WRITES` or `VICTORY_R3_PICKS=1`
/// (about 50 ms a shader, on a thread of ours); without an answer, yes.
pub(crate) fn may_pick(shader: &std::sync::Arc<crate::pipeline::Shader>, t: &crate::pipeline::Translated) -> bool {
    t.stores && t.heap && crate::picked::answered(shader, &t.picks) != Some(false)
}

/// `list` runs a stage that may store through a view it picks ([`may_pick`]).
pub(crate) fn picks_in(list: &HostList) {
    list.deferred().no_store.picks = true;
}

/// A root UAV of `list` at title address `address` in `copy`, whose shader
/// can store: written from the address (less the 15 bytes its raw view may
/// start below) to the end of the title buffer.
pub(crate) fn root_view(list: &HostList, copy: &std::sync::Arc<crate::shadow::Shadow>, address: u64) {
    let from = address.saturating_sub(15);
    let len = copy.left(address) + (address - from);
    list.deferred().no_store.note_as(std::sync::Arc::as_ptr(copy) as usize, from as usize, len as usize, false);
}

thread_local! {
    /// While a table entry with no store is made readable ([`through`]).
    static NO_STORE: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f`, whose declarations of ranges written are noted as made through
/// a table entry whose program has no store or atomic that can reach it.
pub(crate) fn through<R>(f: impl FnOnce() -> R) -> R {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            NO_STORE.set(self.0);
        }
    }
    let _back = Back(NO_STORE.replace(true));
    f()
}

/// A declaration of a list: its host copy (by address), the title bytes
/// `[from, to)`, and whether only an entry with no store made it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Note {
    copy: usize,
    from: usize,
    to: usize,
    no_store: bool,
}

/// The declarations of a list since it was reset, each once.
#[derive(Default)]
pub(super) struct Notes {
    seen: HashSet<(usize, usize, usize, bool), BuildHasherDefault<AddressHash>>,
    notes: Vec<Note>,
    any_no_store: bool,
    /// The list runs a stage that may store through a view it picks.
    picks: bool,
}

impl Notes {
    /// `[address, address + len)` of copy `copy` is declared written.
    /// (Before the list's own once-only filter: a range declared through an
    /// entry with no store and then through one that stores must be seen as
    /// written.)
    pub(super) fn note(&mut self, copy: usize, address: usize, len: usize) {
        self.note_as(copy, address, len, NO_STORE.get());
    }

    fn note_as(&mut self, copy: usize, address: usize, len: usize, no_store: bool) {
        if len > 0 && self.seen.insert((copy, address, len, no_store)) {
            self.notes.push(Note { copy, from: address, to: address + len, no_store });
            self.any_no_store |= no_store;
        }
    }
}

/// The counts, since the start: no-store views; of them, those a write of
/// the same submission reaches; compare pieces they cover and those
/// pieces' bytes; of those, the pieces (and bytes) no write of the
/// submission touches; the pieces predicted removable that the compare
/// found changed; and the pieces that would have been removable but for a
/// stage of the submission that may store through a view it picks.
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
const N: usize = 8;
const VIEWS: usize = 0;
const REACHED: usize = 1;
const PIECES: usize = 2;
const BYTES: usize = 3;
const REMOVABLE: usize = 4;
const REMOVABLE_BYTES: usize = 5;
const FLAGS: usize = 6;
const HELD: usize = 7;

/// [`COUNTS`] as they are.
pub(super) fn counts() -> [u64; N] {
    std::array::from_fn(|i| COUNTS[i].load(Relaxed))
}

/// Of a submission's plan: the compare pieces predicted removable, sorted
/// (copy by address, piece number).
#[derive(Default)]
pub(super) struct Predicted {
    removable: Vec<(usize, u32)>,
}

/// A compare piece: its copy (by address), its number in the copy, and the
/// title bytes the whole piece holds.
type Piece = (usize, u32, (usize, usize));

/// What [`predict`] counts of one submission, as [`COUNTS`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counted {
    views: u64,
    reached: u64,
    pieces: u64,
    bytes: u64,
    removable: u64,
    removable_bytes: u64,
    held: u64,
}

/// Sorted and joined where they touch or overlap.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Whether any of `ranges` ([`joined`]) holds a byte of `[from, to)`.
fn touches(ranges: &[(usize, usize)], (from, to): (usize, usize)) -> bool {
    let i = ranges.partition_point(|r| r.1 <= from);
    ranges.get(i).is_some_and(|r| r.0 < to)
}

/// Of one submission: its declarations `notes` (from all its lists, in any
/// order, repeats allowed), the other ranges declared written
/// (`also_written`, title bytes: what `crate::picked` declares) and the
/// pieces its compare hashes: the counts, and the pieces predicted
/// removable, sorted. Writes are joined across copies by title address, so
/// a write through another copy of the same bytes keeps a piece. `picks`:
/// a stage of the submission may store through a view it picks from the
/// heap, which may be any of the heap's views, those of the no-store
/// entries' tables among them: nothing is removable, and what would have
/// been is held back.
fn predict(notes: &[Note], also_written: &[(usize, usize)], pieces: &[Piece], picks: bool) -> (Counted, Vec<(usize, u32)>) {
    let written = joined(
        notes
            .iter()
            .filter(|n| !n.no_store)
            .map(|n| (n.from, n.to))
            .chain(also_written.iter().copied())
            .collect(),
    );
    let compared: HashSet<usize> = pieces.iter().map(|p| p.0).collect();
    let mut views: HashSet<(usize, usize, usize)> = HashSet::new();
    let mut no_store: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    let mut counted = Counted::default();
    for n in notes.iter().filter(|n| n.no_store && compared.contains(&n.copy)) {
        if views.insert((n.copy, n.from, n.to)) {
            counted.views += 1;
            counted.reached += u64::from(touches(&written, (n.from, n.to)));
            no_store.entry(n.copy).or_default().push((n.from, n.to));
        }
    }
    let no_store: HashMap<usize, Vec<(usize, usize)>> = no_store.into_iter().map(|(c, r)| (c, joined(r))).collect();
    let mut seen: HashSet<(usize, u32)> = HashSet::new();
    let mut removable = Vec::new();
    for &(copy, piece, title) in pieces {
        if !seen.insert((copy, piece)) || !no_store.get(&copy).is_some_and(|r| touches(r, title)) {
            continue;
        }
        let bytes = (title.1 - title.0) as u64;
        counted.pieces += 1;
        counted.bytes += bytes;
        if picks && !touches(&written, title) {
            counted.held += 1;
        } else if !touches(&written, title) {
            counted.removable += 1;
            counted.removable_bytes += bytes;
            removable.push((copy, piece));
        }
    }
    removable.sort_unstable();
    (counted, removable)
}

/// Of the pieces the compare found changed (`flagged`), those predicted
/// removable, each once: misses.
fn missed(removable: &[(usize, u32)], flagged: impl IntoIterator<Item = Piece>) -> Vec<Piece> {
    let mut seen = HashSet::new();
    flagged
        .into_iter()
        .filter(|p| removable.binary_search(&(p.0, p.1)).is_ok() && seen.insert((p.0, p.1)))
        .collect()
}

/// The compare pieces of `plan`: of its ranges the card compares, other
/// than those `crate::picked` only looks at.
fn pieces(plan: &CardPlan) -> impl Iterator<Item = (&super::CardRange, u32, Piece)> {
    plan.ranges.iter().filter(|r| r.compared && !r.picked).flat_map(|r| {
        let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
        let whole = r.shadow.card_run(0, usize::MAX);
        let start = r.shadow.span().0 as usize;
        (0..r.span.pieces).map(move |p| {
            let piece = r.span.first + p;
            let (lo, hi) = r.shadow.card_piece(&whole, piece);
            (r, p, (copy, piece, (start + lo, start + hi)))
        })
    })
}

/// `card` (the plan of the submission of `runs`), with its prediction, and
/// the counts added. `picked`: what `crate::picked` declares.
pub(super) fn predicted(card: Option<CardPlan>, runs: &[&HostList], picked: &crate::picked::Ranges) -> Option<CardPlan> {
    let mut card = card?;
    // One list's lock at a time: a submission may name a list twice.
    if !runs.iter().any(|l| l.deferred().no_store.any_no_store) {
        return Some(card);
    }
    let mut notes = Vec::new();
    for list in runs {
        notes.extend_from_slice(&list.deferred().no_store.notes);
    }
    let also: Vec<(usize, usize)> = picked.written.iter().map(|(_, at, len)| (*at, at + len)).collect();
    let picks = runs.iter().any(|l| l.deferred().no_store.picks);
    let all: Vec<Piece> = pieces(&card).map(|(_, _, piece)| piece).collect();
    let (counted, removable) = predict(&notes, &also, &all, picks);
    for (i, n) in [
        counted.views,
        counted.reached,
        counted.pieces,
        counted.bytes,
        counted.removable,
        counted.removable_bytes,
        0,
        counted.held,
    ]
    .into_iter()
    .enumerate()
    {
        COUNTS[i].fetch_add(n, Relaxed);
    }
    card.no_store = Predicted { removable };
    Some(card)
}

impl CardPlan {
    /// With the compare's results: the pieces predicted removable that it
    /// found changed, counted, and the first one logged.
    pub(super) fn no_store_found(&self, differs: &[u32]) {
        if self.no_store.removable.is_empty() {
            return;
        }
        let flagged = pieces(self)
            .filter(|(r, p, _)| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)))
            .map(|(_, _, piece)| piece);
        let misses = missed(&self.no_store.removable, flagged);
        if misses.is_empty() {
            return;
        }
        COUNTS[FLAGS].fetch_add(misses.len() as u64, Relaxed);
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !LOGGED.swap(true, Relaxed) {
            let (copy, piece, (from, to)) = misses[0];
            let id = self.ranges.iter().find(|r| std::sync::Arc::as_ptr(&r.shadow) as usize == copy).map(|r| r.shadow.id());
            tracing::warn!(
                copy = ?id,
                piece,
                from = format_args!("{from:#x}"),
                to = format_args!("{to:#x}"),
                "no-store shadow: a compare piece predicted removable (only views of entries with no store over it, no write \
                 in its submission) was found changed: skipping it would lose a write (logged once; counted on the \
                 5-second line)"
            );
        }
    }
}

/// The 5-second line, per frame over `frames` frames.
pub(super) fn line(frames: f64) {
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let now = counts();
    let was = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), now);
    let d: [u64; N] = std::array::from_fn(|i| now[i] - was[i]);
    if d.iter().all(|&n| n == 0) && now[FLAGS] == 0 || frames <= 0.0 {
        return;
    }
    let per = |i: usize| d[i] as f64 / frames;
    tracing::info!(
        "no-store shadow, compares as before (per frame): {:.1} views declared through entries with no store, {:.1} of them \
         reached by a write in their submission; compare pieces covered by them {:.1} ({:.2} MB), of those removable \
         after the submission's writes {:.1} ({:.2} MB), held back by a stage that may store through views it picks \
         from the heap {:.1}; removable pieces found changed: {} in these frames, {} since the start (must be 0)",
        per(VIEWS),
        per(REACHED),
        per(PIECES),
        per(BYTES) / 1e6,
        per(REMOVABLE),
        per(REMOVABLE_BYTES) / 1e6,
        per(HELD),
        d[FLAGS],
        now[FLAGS],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIECE: usize = 1 << 16;

    fn note(copy: usize, from: usize, len: usize, no_store: bool) -> Note {
        Note { copy, from, to: from + len, no_store }
    }

    /// The pieces of copy `copy` at title `base`, numbers `first..last`.
    fn of(copy: usize, base: usize, pieces: std::ops::Range<u32>) -> Vec<Piece> {
        pieces.map(|p| (copy, p, (base + p as usize * PIECE, base + (p as usize + 1) * PIECE))).collect()
    }

    const A: usize = 0xa;
    const B: usize = 0xb;
    const BASE: usize = 0x1000_0000;

    #[test]
    fn a_view_only_read_is_removable_once_whatever_reads_it() {
        // Two draws read the same view through entries with no store, and a
        // third another view in the same piece.
        let notes = [note(A, BASE + 0x100, 256, true), note(A, BASE + 0x100, 256, true), note(A, BASE + 0x800, 64, true)];
        let (counted, removable) = predict(&notes, &[], &of(A, BASE, 0..2), false);
        assert_eq!(
            counted,
            Counted { views: 2, reached: 0, pieces: 1, bytes: PIECE as u64, removable: 1, removable_bytes: PIECE as u64, held: 0 }
        );
        assert_eq!(removable, [(A, 0)]);
    }

    /// Case 1: with a stage that may store through a view it picks from the
    /// heap, no piece is removable; those that would be are held back, and
    /// pieces a write keeps are not counted as held.
    #[test]
    fn a_stage_that_may_store_through_picked_views_holds_every_piece() {
        let notes = [note(A, BASE, 2 * PIECE, true), note(A, BASE + PIECE, 16, false)];
        let (counted, removable) = predict(&notes, &[], &of(A, BASE, 0..2), true);
        assert_eq!((counted.views, counted.pieces, counted.removable, counted.held), (1, 2, 0, 1));
        assert!(removable.is_empty());
        let (counted, removable) = predict(&notes, &[], &of(A, BASE, 0..2), false);
        assert_eq!((counted.removable, counted.held, removable), (1, 0, vec![(A, 0)]));
    }

    fn entry(slot: u8, table_offset_dwords: u32, written: bool) -> UsedResource {
        UsedResource {
            kind: victory_shader::ResourceType::Uav,
            root: victory_shader::RootType::Table,
            table_offset_dwords,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot,
            written,
        }
    }

    /// Case 3: two stages share an entry (same root parameter and slot); one
    /// stores through it: the other stage's entry is written too.
    #[test]
    fn an_entry_another_stage_stores_through_is_written() {
        let vertex = [entry(2, 0, false), entry(3, 0, false)];
        let pixel = [entry(2, 0, true)];
        let stages: [&[UsedResource]; 2] = [&vertex, &pixel];
        assert!(!no_store_entry(&vertex[0], &stages), "shared with a stage that stores");
        assert!(no_store_entry(&vertex[1], &stages), "another root parameter");
        assert!(no_store_entry(&vertex[0], &[&vertex]), "the vertex stage alone");
        assert!(!no_store_entry(&pixel[0], &stages), "written itself");
        let srv = UsedResource { kind: victory_shader::ResourceType::Srv, ..vertex[1] };
        assert!(!no_store_entry(&srv, &[]), "not an unordered access entry");
    }

    #[test]
    fn a_view_rebound_through_an_entry_that_stores_is_kept() {
        for order in [[true, false], [false, true]] {
            let notes = order.map(|ns| note(A, BASE + 0x100, 256, ns));
            let (counted, removable) = predict(&notes, &[], &of(A, BASE, 0..1), false);
            assert_eq!((counted.views, counted.reached, counted.pieces, counted.removable), (1, 1, 1, 0), "{order:?}");
            assert!(removable.is_empty());
        }
    }

    #[test]
    fn a_write_anywhere_in_the_piece_keeps_it_and_only_it() {
        // Two pieces read; a later command writes one byte of the second.
        let notes = [note(A, BASE, 2 * PIECE, true), note(A, BASE + 2 * PIECE - 1, 1, false)];
        let (counted, removable) = predict(&notes, &[], &of(A, BASE, 0..2), false);
        assert_eq!((counted.reached, counted.pieces, counted.removable), (1, 2, 1));
        assert_eq!(removable, [(A, 0)]);
        // A write that ends where the piece begins does not touch it.
        let notes = [note(A, BASE + PIECE, 64, true), note(A, BASE, PIECE, false)];
        assert_eq!(predict(&notes, &[], &of(A, BASE, 1..2), false).1, [(A, 1)]);
    }

    #[test]
    fn a_write_through_another_copy_of_the_bytes_keeps_the_piece() {
        let notes = [note(A, BASE + 0x100, 256, true), note(B, BASE + 0x180, 16, false)];
        assert!(predict(&notes, &[], &of(A, BASE, 0..1), false).1.is_empty());
        // As does what `crate::picked` declares.
        let notes = [note(A, BASE + 0x100, 256, true)];
        assert!(predict(&notes, &[(BASE + 0x200, BASE + 0x300)], &of(A, BASE, 0..1), false).1.is_empty());
    }

    #[test]
    fn a_piece_no_view_without_a_store_covers_is_not_counted() {
        let notes = [note(A, BASE, 64, false), note(B, BASE, 64, true)];
        let (counted, removable) = predict(&notes, &[], &of(A, BASE, 0..1), false);
        assert_eq!(counted, Counted::default(), "B is not compared: its view is not counted either");
        assert!(removable.is_empty());
    }

    #[test]
    fn a_removable_piece_found_changed_is_a_miss_once() {
        let removable = [(A, 0), (A, 3)];
        let flagged = [of(A, BASE, 0..2), of(A, BASE, 0..1)].concat();
        assert_eq!(missed(&removable, flagged), of(A, BASE, 0..1));
        assert!(missed(&removable, of(A, BASE, 1..3)).is_empty());
    }

    #[test]
    fn through_notes_as_no_store_and_restores() {
        let mut notes = Notes::default();
        through(|| notes.note(A, BASE, 64));
        notes.note(A, BASE, 64);
        through(|| through(|| {}));
        notes.note(A, BASE + 64, 64);
        let flags: Vec<bool> = notes.notes.iter().map(|n| n.no_store).collect();
        assert_eq!(flags, [true, false, false]);
        assert!(notes.any_no_store);
    }
}
