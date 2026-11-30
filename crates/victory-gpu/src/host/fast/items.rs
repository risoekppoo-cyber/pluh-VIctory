//! Diagnostics builds: the front pass's items by kind, counted and timed on
//! every thread that runs them (the kept helpers and the submitting thread),
//! for the 5-second line ([`line`], from `crate::copystat::log`).
//!
//! Kinds ([`Kind`]): a copy's check that ends dropped (`Shadow::nothing_new`
//! true), a copy refreshed (`Shadow::update`, after a check that did not
//! drop it when the check is in the item), a texture's refresh that reads
//! nothing, one that reads (and hashes or detiles). Each item is one clock
//! pair; a dropped check also has its time split by marks (`mark`, a clock
//! reading each) into the locks it takes, waiting to take them and held,
//! the journal's read lock and the range of its written pages
//! (`crate::watch::nothing_new`). The clock is `Instant` (the performance
//! counter, ticks of 100 ns on most machines): one piece is often a tick or
//! none, the sums over thousands are what to read.
//!
//! Counted per thread and added to the shared counters every [`FLUSH`]
//! items, so the threads do not contend per item; what a thread has not
//! added yet comes in a later line.

use crate::shadow::Shadow;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};

/// What an item was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A copy's check that found it holds what a refresh would bring.
    Dropped = 0,
    /// A copy brought up to date (its check, if any, did not drop it).
    Copied = 1,
    /// A texture's refresh that read nothing of title memory.
    TextureUnread = 2,
    /// A texture's refresh that read it (and hashed or detiled it).
    TextureRead = 3,
}

/// The marks a dropped check makes (`mark`), in the order it makes them.
#[derive(Clone, Copy)]
pub(crate) enum Mark {
    /// `pending` taken; let go (the ranges shaders write looked at).
    PendingTaken = 0,
    PendingLeft = 1,
    /// `copied` taken.
    CopiedTaken = 2,
    /// `ranged` taken; let go.
    RangedTaken = 3,
    RangedLeft = 4,
    /// The blocks' bits looked at (`published`).
    Bits = 5,
    /// The journal's read lock taken.
    JournalTaken = 6,
    /// The range of the journal's written pages begun; ended.
    RangeBegun = 7,
    RangeEnded = 8,
}

const MARKS: usize = 9;

/// The pieces of a dropped check's time, from its marks: waiting for
/// `pending`, holding it, waiting for `copied`, waiting for `ranged`,
/// holding it, the bits, waiting for the journal, holding it (the range
/// not counted), the range, the rest under `copied` (to the check's end).
pub(crate) const PIECES: usize = 10;

/// Per thread kind (all threads, then the submitting thread): per kind the
/// items and their ns; the copies' checks that did not drop them (ns); the
/// dropped checks told before any lock; the pieces ([`PIECES`]).
const PER: usize = 4 + 4 + 1 + 1 + PIECES;
const N: usize = 0;
const NS: usize = 4;
const CHECKED: usize = 8;
const AT_ONCE: usize = 9;
const PIECE: usize = 10;

static COUNT: [AtomicU64; 2 * PER] = [const { AtomicU64::new(0) }; 2 * PER];

/// A thread's counts are added every this many items (tests: each).
const FLUSH: u32 = if cfg!(test) { 1 } else { 64 };

thread_local! {
    /// A check is timed on this thread: [`mark`] notes the clock.
    static TIMING: Cell<bool> = const { Cell::new(false) };
    static AT: Cell<[u64; MARKS]> = const { Cell::new([0; MARKS]) };
    /// The thread's counts not added yet, and the items since.
    static MINE: RefCell<([u64; 2 * PER], u32)> = const { RefCell::new(([0; 2 * PER], 0)) };
    /// 0: not known yet; 1: a kept helper; 2: another thread.
    static HELPER: Cell<u8> = const { Cell::new(0) };
}

/// Nanoseconds on one clock, never 0 (0: no mark).
fn now() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64 + 1
}

/// In a dropped check's steps (`Shadow::nothing_new`,
/// `crate::watch::nothing_new`): the clock at `at`, while an item times it.
pub(crate) fn mark(at: Mark) {
    if TIMING.get() {
        let mut marks = AT.get();
        marks[at as usize] = now();
        AT.set(marks);
    }
}

/// Whether this thread is not one of the kept helpers (the submitting
/// thread, or a test's).
fn here() -> bool {
    match HELPER.get() {
        1 => false,
        2 => true,
        _ => {
            let helper = std::thread::current().name().is_some_and(|n| n.starts_with("victory-wide"));
            HELPER.set(if helper { 1 } else { 2 });
            !helper
        }
    }
}

/// A dropped check's pieces from its marks, begun at `begun`, ended at
/// `ended`; `None` if it was told before any lock.
pub(crate) fn pieces(begun: u64, marks: [u64; MARKS], ended: u64) -> Option<[u64; PIECES]> {
    if marks[Mark::RangeEnded as usize] == 0 {
        return None;
    }
    let mut at = [0u64; MARKS + 2];
    at[0] = begun;
    at[1..=MARKS].copy_from_slice(&marks);
    at[MARKS + 1] = ended;
    // (Each piece from one mark to the next; a mark not made adds nothing.)
    Some(std::array::from_fn(|i| if at[i] != 0 && at[i + 1] >= at[i] { at[i + 1] - at[i] } else { 0 }))
}

/// An item of `kind` took `ns`; `checked`: of a copy refreshed, the ns of
/// its check; of a dropped check, its pieces or `None`.
fn note(kind: Kind, ns: u64, checked: u64, split: Option<Option<[u64; PIECES]>>, key: usize) {
    let here = here();
    MINE.with_borrow_mut(|(mine, items)| {
        for at in [0].into_iter().chain(here.then_some(PER)) {
            mine[at + N + kind as usize] += 1;
            mine[at + NS + kind as usize] += ns;
            mine[at + CHECKED] += checked;
            match split {
                Some(None) => mine[at + AT_ONCE] += 1,
                Some(Some(pieces)) => {
                    for (i, p) in pieces.iter().enumerate() {
                        mine[at + PIECE + i] += p;
                    }
                }
                None => {}
            }
        }
        *items += 1;
        if *items >= FLUSH {
            for (shared, n) in COUNT.iter().zip(mine.iter_mut()) {
                if *n > 0 {
                    shared.fetch_add(std::mem::take(n), Ordering::Relaxed);
                }
            }
            *items = 0;
        }
    });
    #[cfg(test)]
    seen::note(key, kind, ns, checked, split.flatten(), here);
    #[cfg(not(test))]
    let _ = key;
}

/// A copy's item, timed: checked for nothing new first if `many` (dropped:
/// `dropped`), else brought up to date (`update`).
pub(crate) fn copy(many: bool, shadow: &Shadow, from: usize, to: usize, dropped: impl FnOnce(), update: impl FnOnce()) {
    let key = std::ptr::from_ref(shadow) as usize;
    let begun = now();
    let mut checked = 0;
    if many {
        AT.set([0; MARKS]);
        TIMING.set(true);
        let same = shadow.nothing_new(from, to - from);
        TIMING.set(false);
        let ended = now();
        if same {
            dropped();
            note(Kind::Dropped, ended - begun, 0, Some(pieces(begun, AT.get(), ended)), key);
            return;
        }
        checked = ended - begun;
    }
    update();
    note(Kind::Copied, now() - begun, checked, None, key);
}

/// A texture's item, timed: `refresh` returns the bytes of title memory it
/// read. `key`: the staging buffer (tests).
pub(crate) fn texture(key: usize, refresh: impl FnOnce() -> usize) {
    let begun = now();
    let read = refresh();
    let kind = if read > 0 { Kind::TextureRead } else { Kind::TextureUnread };
    note(kind, now() - begun, 0, None, key);
}

/// The count's line, per frame (all threads, the submitting thread's share
/// in brackets).
#[allow(dead_code)] // Stage-3 glue: called by Wave-7 copystat.rs
pub(crate) fn line(frames: f64) {
    let n: [u64; 2 * PER] = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed));
    if n[..PER].iter().all(|&v| v == 0) {
        return;
    }
    tracing::info!("{}", text(&n, frames));
}

/// [`line`]'s text, of the counts `n` over `frames`.
fn text(n: &[u64; 2 * PER], frames: f64) -> String {
    let per = |i: usize| (n[i] as f64 / frames, n[PER + i] as f64 / frames);
    let ms = |i: usize| (n[i] as f64 / 1e6 / frames, n[PER + i] as f64 / 1e6 / frames);
    let sum_ms = |of: &[usize]| {
        let at = |base: usize| of.iter().map(|&i| n[base + PIECE + i]).sum::<u64>() as f64 / 1e6 / frames;
        (at(0), at(PER))
    };
    let kind = |k: Kind| {
        let (c, h) = per(N + k as usize);
        let (t, th) = ms(NS + k as usize);
        format!("{c:.0} ({h:.0}) in {t:.2} ms ({th:.2})")
    };
    let two = |(a, b): (f64, f64)| format!("{a:.2} ({b:.2})");
    // Held: `pending` piece 1; `copied` pieces 3 to 9; `ranged` 4; the
    // journal 7 and 8 (the range in it).
    format!(
        "front pass items per frame, all threads (the submitting thread's share): copy checks dropped {}, {:.0} ({:.0}) of them \
         told before any lock, the others' ms: pending waiting {} held {}, copied waiting {} held {}, ranged waiting {} held {}, \
         the bits {}, the journal waiting {} held {} of which the range of its pages {}; copies refreshed {}, {} ms of it their \
         checks; textures that read nothing {}; textures read {}",
        kind(Kind::Dropped),
        per(AT_ONCE).0,
        per(AT_ONCE).1,
        two(sum_ms(&[0])),
        two(sum_ms(&[1])),
        two(sum_ms(&[2])),
        two(sum_ms(&[3, 4, 5, 6, 7, 8, 9])),
        two(sum_ms(&[3])),
        two(sum_ms(&[4])),
        two(sum_ms(&[5])),
        two(sum_ms(&[6])),
        two(sum_ms(&[7, 8])),
        two(sum_ms(&[8])),
        kind(Kind::Copied),
        two(ms(CHECKED)),
        kind(Kind::TextureUnread),
        kind(Kind::TextureRead),
    )
}

/// Tests: what each item of a watched key (a copy's or a texture's
/// address) noted, in the order noted.
#[cfg(test)]
pub(crate) mod seen {
    use super::{Kind, PIECES};
    use std::sync::Mutex;

    /// Key, kind, ns, its check's ns, its pieces, on the test's thread.
    pub(crate) type Seen = (usize, Kind, u64, u64, Option<[u64; PIECES]>, bool);

    static WATCHED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    static SEEN: Mutex<Vec<Seen>> = Mutex::new(Vec::new());

    pub(crate) fn watch(keys: &[usize]) {
        WATCHED.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(keys);
    }

    pub(crate) fn take(keys: &[usize]) -> Vec<Seen> {
        WATCHED.lock().unwrap_or_else(|e| e.into_inner()).retain(|k| !keys.contains(k));
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, others): (Vec<_>, Vec<_>) = seen.drain(..).partition(|s| keys.contains(&s.0));
        *seen = others;
        mine
    }

    pub(super) fn note(key: usize, kind: Kind, ns: u64, checked: u64, pieces: Option<[u64; PIECES]>, here: bool) {
        if WATCHED.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
            SEEN.lock().unwrap_or_else(|e| e.into_inner()).push((key, kind, ns, checked, pieces, here));
        }
    }
}

/// Tests: the shared counts, as they stand (other tests' items add to them
/// too, never take away).
#[cfg(test)]
pub(crate) fn shared() -> [u64; 2 * PER] {
    std::array::from_fn(|i| COUNT[i].load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests;
