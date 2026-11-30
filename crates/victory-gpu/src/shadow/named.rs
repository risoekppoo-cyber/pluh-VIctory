//! A refresh that looks only at the pages the journal names
//! (`VICTORY_REFRESH_NAMED`).
//!
//! [`super::Shadow::copy_stale`] looks at every 64 KiB page of a range,
//! under the copy's `copied` lock, to find those written after their last
//! copy: 2,784 pages for each of about 13 refreshes a frame of the world's
//! 174 MiB view copy, for a few pages written. A page is copied when it was
//! never taken, or when the journal found it written after it was taken
//! (`taken` being the later of its own note and `ranged`, the asking after
//! which a range holding this one was taken whole). Where the range is known
//! taken whole as of an asking N (`ranged` at least N, N not 0), no page of
//! it is untaken, and a page the journal last noted at N or before is held
//! as of its last write: only the pages noted after N can be stale, and
//! those the journal's index by asking lists (`crate::watch::writes_named`).
//! For those the decision and the runs are the walk's own.
//!
//! - `VICTORY_REFRESH_NAMED` unset or `0`: the walk, as before.
//! - `=1`: the named pages where the range is known taken whole, the walk
//!   where it is not (taken in part, never taken, the index giving up).
//! - `=compare`: the walk is what is copied; the named pages are looked at
//!   too, against the same notes, and any page the two disagree on is
//!   counted and the first such range told once.

use crate::watch::PAGE;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// What `VICTORY_REFRESH_NAMED` asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// Every page looked at: as before.
    Off,
    /// The named pages where the range is known taken whole.
    On,
    /// The walk copies; the named pages are checked against it.
    Compare,
}

/// `VICTORY_REFRESH_NAMED`: `1`, `compare`, else off.
pub(crate) fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_REFRESH_NAMED").as_deref() {
        Ok("1") => Mode::On,
        Ok("compare") => Mode::Compare,
        _ => Mode::Off,
    })
}

/// One refresh's look at a copy: `[from, to)` of the copy `[start, end)`,
/// whose notes (`copied`) begin at page `base`; `now`, this asking; and
/// `ranged`, the asking after which a range holding this one was taken
/// whole (0: none known).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Look {
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) base: usize,
    pub(crate) now: u64,
    pub(crate) ranged: u64,
}

/// Runs `(from, to, taken before)` and the pages taken before among them
/// with the asking they were taken at, as [`super::Shadow::walk`] gives them.
pub(crate) type Runs = (Vec<(usize, usize, bool)>, Vec<(usize, u64)>);

/// The walk's decision and runs over the pages `pages` alone (`(page,
/// last write)`, in page order), against the notes `copied`: the runs,
/// and the pages to note as taken by `look.now` (whole in the range and
/// in the copy). Pages outside the range are passed over.
pub(crate) fn build(copied: &[u64], look: &Look, pages: &[(usize, u64)]) -> (Runs, Vec<usize>) {
    let Look { from, to, start, end, base, ranged, .. } = *look;
    let (first_page, last) = (from / PAGE, (to - 1) / PAGE);
    let (mut runs, mut again_at, mut noted) = (Vec::new(), Vec::new(), Vec::new());
    // (first page, last page, taken before)
    let mut run: Option<(usize, usize, bool)> = None;
    let close = |(first, prev, known): (usize, usize, bool), runs: &mut Vec<(usize, usize, bool)>| {
        runs.push(((first * PAGE).max(from), ((prev + 1) * PAGE).min(to), known));
    };
    let mut after = None::<usize>;
    for &(page, write) in pages {
        if page < first_page || page > last {
            continue;
        }
        // In page order, once each: a page twice would be taken twice.
        debug_assert!(after.is_none_or(|a| a < page), "named pages out of order at {page}");
        if after.is_some_and(|a| a >= page) {
            continue;
        }
        after = Some(page);
        let Some(&at) = page.checked_sub(base).and_then(|i| copied.get(i)) else {
            continue;
        };
        let taken = at.max(ranged);
        if !(taken == 0 || write > taken) {
            continue;
        }
        // A page only partly in the range is copied in part: it stays
        // stale for the rest.
        if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
            noted.push(page);
        }
        let again = taken != 0;
        if again {
            again_at.push((page, taken));
        }
        run = match run {
            Some((first, prev, known)) if prev + 1 == page && known == again => Some((first, page, known)),
            Some(done) => {
                close(done, &mut runs);
                Some((page, page, again))
            }
            None => Some((page, page, again)),
        };
    }
    if let Some(done) = run {
        close(done, &mut runs);
    }
    ((runs, again_at), noted)
}

/// [`build`] over the named pages `list`, noting in `copied` what it takes.
pub(crate) fn take_named(copied: &mut [u64], look: &Look, list: &[(usize, u64)]) -> Runs {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let (runs, noted) = build(copied, look, list);
    for page in noted {
        copied[page - look.base] = look.now;
    }
    #[cfg(feature = "diagnostics")]
    named(list.len(), started.elapsed());
    visited(Path::Named, list.len());
    runs
}

/// Pages the two disagreed on (`=compare`), since the start.
static DISAGREED: AtomicU64 = AtomicU64::new(0);

/// `=compare`: the named pages `list` looked at against `before`, the notes
/// of the range's pages (from `look.from`'s page on) as the walk found them,
/// and set beside the walk's runs `walk`. Counts the pages the two disagree
/// on, tells of the first such range once, and gives their number.
pub(crate) fn compare(copy: u64, look: &Look, before: &[u64], list: &[(usize, u64)], walk: (&[(usize, usize, bool)], &[(usize, u64)])) -> usize {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let at_range = Look { base: look.from / PAGE, ..*look };
    let ((runs, again_at), _) = build(before, &at_range, list);
    #[cfg(feature = "diagnostics")]
    named(list.len(), started.elapsed());
    let pages = |runs: &[(usize, usize, bool)], again_at: &[(usize, u64)]| -> BTreeSet<(usize, bool, u64)> {
        let mut taken = again_at.iter().copied().peekable();
        let mut all = BTreeSet::new();
        for &(a, b, known) in runs {
            for page in a / PAGE..b.div_ceil(PAGE) {
                let at = taken.next_if(|&(p, _)| p == page).map_or(0, |(_, t)| t);
                all.insert((page, known, at));
            }
        }
        all
    };
    let (walked, named) = (pages(walk.0, walk.1), pages(&runs, &again_at));
    let differ: BTreeSet<usize> = walked.symmetric_difference(&named).map(|&(page, ..)| page).collect();
    if differ.is_empty() {
        return 0;
    }
    let before_all = DISAGREED.fetch_add(differ.len() as u64, Relaxed);
    if before_all == 0 {
        let (first, last) = (differ.first().copied().unwrap_or(0), differ.last().copied().unwrap_or(0));
        tracing::warn!(
            copy,
            refreshed = format_args!("{:#x}..{:#x}", look.from, look.to),
            pages = differ.len(),
            first = format_args!("{:#x}", first * PAGE),
            last = format_args!("{:#x}", last * PAGE + PAGE),
            walk_takes = walked.iter().filter(|p| p.0 == first).count(),
            named_takes = named.iter().filter(|p| p.0 == first).count(),
            "a refresh's named pages and its walk disagree (VICTORY_REFRESH_NAMED=compare): the walk's are copied; \
             told once, counted on the copies lines"
        );
    }
    differ.len()
}

/// `=1`: a refresh that wanted the named pages and walked.
static FELL_BACK: AtomicU64 = AtomicU64::new(0);

/// `=1`: this refresh looks at every page after all.
pub(crate) fn fell_back() {
    FELL_BACK.fetch_add(1, Relaxed);
}

/// Which way a refresh looked at its pages ([`visited`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Path {
    Walk,
    Named,
}

#[cfg(test)]
thread_local! {
    /// For tests, on this thread: walks and pages walked, named looks and
    /// pages named.
    static VISITED: std::cell::Cell<[usize; 4]> = const { std::cell::Cell::new([0; 4]) };
}

/// A refresh looked at `pages` pages its `path` way (counted for tests).
pub(crate) fn visited(path: Path, pages: usize) {
    #[cfg(test)]
    VISITED.with(|v| {
        let mut all = v.get();
        let at = if path == Path::Walk { 0 } else { 2 };
        all[at] += 1;
        all[at + 1] += pages;
        v.set(all);
    });
    #[cfg(not(test))]
    let _ = (path, pages);
}

/// Per frame on the copies lines (all threads): walks, pages walked, ns;
/// named looks, pages named, ns; asking ns for walks and for named looks.
#[cfg(feature = "diagnostics")]
static TIMES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

#[cfg(feature = "diagnostics")]
fn timed(at: usize, pages: usize, took: std::time::Duration) {
    TIMES[at].fetch_add(1, Relaxed);
    TIMES[at + 1].fetch_add(pages as u64, Relaxed);
    TIMES[at + 2].fetch_add(took.as_nanos() as u64, Relaxed);
}

/// A walk of `pages` pages took `took`.
#[cfg(feature = "diagnostics")]
pub(crate) fn walked(pages: usize, took: std::time::Duration) {
    timed(0, pages, took);
}

/// A look at `pages` named pages took `took`.
#[cfg(feature = "diagnostics")]
pub(crate) fn named(pages: usize, took: std::time::Duration) {
    timed(3, pages, took);
}

/// Asking the journal (the write watch, the guards) for a refresh took
/// `took`; `named`: and it answered with the named pages.
#[cfg(feature = "diagnostics")]
pub(crate) fn asked(named: bool, took: std::time::Duration) {
    TIMES[if named { 7 } else { 6 }].fetch_add(took.as_nanos() as u64, Relaxed);
}

/// The copies line of the walks and the named looks, per frame over all
/// threads, since the last.
#[cfg(feature = "diagnostics")]
#[allow(dead_code)]
pub(crate) fn log(frames: f64) {
    let t: Vec<f64> = TIMES.iter().map(|c| c.swap(0, Relaxed) as f64 / frames).collect();
    let fell = FELL_BACK.swap(0, Relaxed) as f64 / frames;
    let ms = |ns: f64| ns / 1e6;
    tracing::info!(
        "refresh pages per frame (VICTORY_REFRESH_NAMED {:?}, all threads): walked {:.1}x, {:.0} pages, {:.3} ms, \
         asking {:.3} ms; named {:.1}x, {:.0} pages, {:.3} ms, asking {:.3} ms; {:.1} fell back to the walk; \
         {} pages disagreed (compare, since the start)",
        mode(),
        t[0],
        t[1],
        ms(t[2]),
        ms(t[6]),
        t[3],
        t[4],
        ms(t[5]),
        ms(t[7]),
        fell,
        DISAGREED.load(Relaxed),
    );
}

#[cfg(test)]
mod tests {
    use super::{Look, Mode, VISITED, build, compare};
    use crate::shadow::Shadow;
    use crate::watch::PAGE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE, VirtualAlloc,
    };

    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    fn random(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed >> 8
    }

    /// Where a range is known taken whole as of `floor`, the pages noted
    /// after it give the walk's runs, pages taken before and notes, ends
    /// not on pages and copies not on pages included.
    #[test]
    fn named_pages_give_the_walks_runs() {
        let mut seed = 0x51_7cc1_b727_220au64;
        for round in 0..3000 {
            let pages = 1 + random(&mut seed) as usize % 40;
            let base = 100;
            let start = base * PAGE + random(&mut seed) as usize % 3 * 1000;
            let end = (base + pages) * PAGE - random(&mut seed) as usize % 3 * 1000;
            let from = start + random(&mut seed) as usize % ((end - start) / 2);
            let to = (from + 1 + random(&mut seed) as usize % (end - from)).min(end);
            let ranged = 1 + random(&mut seed) % 20;
            let floor = 1 + random(&mut seed) % ranged;
            let mut copied: Vec<u64> = (0..pages).map(|_| random(&mut seed) % 30).collect();
            let mut written: Vec<(usize, u64)> = Vec::new();
            // As the journal lists them: the range's pages alone.
            for page in from / PAGE..=(to - 1) / PAGE {
                if random(&mut seed).is_multiple_of(3) {
                    written.push((page, 1 + random(&mut seed) % 30));
                }
            }
            let now = 31;
            let look = Look { from, to, start, end, base, now, ranged };
            let list: Vec<(usize, u64)> = written.iter().copied().filter(|&(_, w)| w > floor).collect();
            let mut by_walk = copied.clone();
            let walk = Shadow::walk(&mut by_walk, base, (from, to), (start, end), now, &written, ranged);
            let (runs, noted) = build(&copied, &look, &list);
            noted.iter().for_each(|&p| copied[p - base] = now);
            assert_eq!(runs, walk, "round {round}: {look:?}");
            assert_eq!(copied, by_walk, "round {round}: the notes");
        }
    }

    /// `=compare` finds a page the named list left out, and nothing where
    /// the two agree.
    #[test]
    fn compare_reports_a_constructed_disagreement() {
        let base = 50;
        let (from, to) = (base * PAGE, (base + 12) * PAGE);
        let look = Look { from, to, start: from, end: to, base, now: 9, ranged: 5 };
        let before = vec![5u64; 12];
        let written = [(base + 3, 7), (base + 9, 8)];
        let mut copied = before.clone();
        let walk = Shadow::walk(&mut copied, base, (from, to), (from, to), 9, &written, 5);
        assert_eq!(walk.0, [((base + 3) * PAGE, (base + 4) * PAGE, true), ((base + 9) * PAGE, (base + 10) * PAGE, true)]);
        assert_eq!(compare(1, &look, &before, &written, (&walk.0, &walk.1)), 0, "the same pages");
        let was = super::DISAGREED.load(std::sync::atomic::Ordering::Relaxed);
        // Page 9 left out of the named list: one page the card would miss.
        assert_eq!(compare(1, &look, &before, &written[..1], (&walk.0, &walk.1)), 1);
        assert!(super::DISAGREED.load(std::sync::atomic::Ordering::Relaxed) > was, "counted");
        // A page named that the walk does not take (taken at 7, not after).
        let more = [(base + 3, 7), (base + 5, 5), (base + 9, 8)];
        assert_eq!(compare(1, &look, &before, &more, (&walk.0, &walk.1)), 0, "named and not stale: not taken");
        // A page never taken, which the walk takes and no list names.
        let mut late = before.clone();
        late[5] = 0;
        let walk = Shadow::walk(&mut late.clone(), base, (from, to), (from, to), 9, &written, 0);
        assert_eq!(compare(1, &Look { ranged: 0, ..look }, &late, &written, (&walk.0, &walk.1)), 1, "an untaken page");
    }

    /// Title memory, write-watched or a view of a section, every byte 1
    /// (read for the first time, a page counts as written).
    fn title(len: usize, view: bool) -> usize {
        // SAFETY: plain allocations of the test's own.
        let at = unsafe {
            if view {
                let section =
                    CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
                crate::title_memory_section(section as usize, len as u64, true);
                crate::title_memory_remapped(at, len);
                crate::title_memory_view(at, len, section as usize, 0);
                at
            } else {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize
            }
        };
        assert_ne!(at, 0);
        // SAFETY: the test's own memory.
        unsafe { std::ptr::write_bytes(at as *mut u8, 1, len) };
        at
    }

    fn memory(len: usize) -> *mut u8 {
        // SAFETY: a plain allocation.
        unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
    }

    /// One submission's refresh of `[at, at + len)`: its one asking, the
    /// title's writes `meanwhile` after it, the refresh as `mode` says. The
    /// bytes copied, and this thread's walks and named looks.
    fn submit(copy: &Shadow, at: usize, len: usize, mode: Mode, meanwhile: impl FnOnce()) -> (usize, [usize; 4]) {
        let _standing = crate::watch::lock_standing_asking();
        VISITED.set([0; 4]);
        crate::watch::ask_once(&[(at, at + len)]);
        meanwhile();
        let copied = copy.update_as(at, len, mode);
        crate::watch::ask_once_end();
        (copied, VISITED.get())
    }

    fn poke(at: usize, value: u8) {
        // SAFETY: the test's own memory.
        unsafe { (at as *mut u8).write_volatile(value) };
    }

    /// A page the title writes after a submission's asking reaches the
    /// copy, and goes up to the card, by the next submission's refresh, as
    /// with the walk.
    #[test]
    fn a_page_written_after_the_asking_reaches_the_card_by_the_next_submission() {
        const LEN: usize = 256 * PAGE;
        for view in [false, true] {
            for mode in [Mode::On, Mode::Compare, Mode::Off] {
                let region = title(LEN, view);
                let data = memory(LEN);
                let copy = Shadow::unbacked(region as u64, data, LEN as u64, true);
                submit(&copy, region, LEN, mode, || {});
                copy.take_dirty();
                let at = region + 7 * PAGE + 300;
                // Written after this submission's asking.
                submit(&copy, region, LEN, mode, || poke(at, 42));
                let between = copy.take_dirty();
                let (_, seen) = submit(&copy, region, LEN, mode, || {});
                let mut dirty = between;
                dirty.extend(copy.take_dirty());
                // SAFETY: the copy's own memory.
                assert_eq!(unsafe { data.add(7 * PAGE + 300).read() }, 42, "view {view}, {mode:?}: the byte");
                assert!(
                    dirty.iter().any(|&(a, b)| a <= 7 * PAGE + 300 && 7 * PAGE + 300 < b),
                    "view {view}, {mode:?}: goes up to the card: {dirty:?}"
                );
                if mode == Mode::On {
                    assert_eq!(seen[0], 0, "view {view}: taken whole before, no walk: {seen:?}");
                }
            }
        }
    }

    /// A range with no whole take behind it (never taken; taken only in
    /// part) is walked, and copies what the walk of a twin copy does.
    #[test]
    fn a_range_with_no_list_walks_as_today() {
        const LEN: usize = 64 * PAGE;
        for view in [false, true] {
            let (one, two) = (title(LEN, view), title(LEN, view));
            let (named, walked) = (
                Shadow::unbacked(one as u64, memory(LEN), LEN as u64, true),
                Shadow::unbacked(two as u64, memory(LEN), LEN as u64, true),
            );
            // Never taken.
            let (bytes, seen) = submit(&named, one, LEN, Mode::On, || {});
            assert_eq!((bytes, seen[0], seen[1], seen[2]), (LEN, 1, 64, 0), "view {view}: never taken");
            assert_eq!(submit(&walked, two, LEN, Mode::Off, || {}).0, LEN);
            // Taken whole only as far as the half; then the whole range,
            // with pages of both halves written.
            let (named, walked) = (
                Shadow::unbacked(one as u64, memory(LEN), LEN as u64, true),
                Shadow::unbacked(two as u64, memory(LEN), LEN as u64, true),
            );
            submit(&named, one, LEN / 2, Mode::On, || {});
            submit(&walked, two, LEN / 2, Mode::Off, || {});
            for (at, value) in [(3, 5u8), (40, 6)] {
                poke(one + at * PAGE + 8, value);
                poke(two + at * PAGE + 8, value);
            }
            let (bytes, seen) = submit(&named, one, LEN, Mode::On, || {});
            assert_eq!((seen[0], seen[2]), (1, 0), "view {view}: taken in part: walked");
            assert_eq!(bytes, submit(&walked, two, LEN, Mode::Off, || {}).0, "view {view}: as the walk");
            // (Cut as `take_all`'s threads cut them: the bytes, not the pieces.)
            let union = |mut runs: Vec<(usize, usize)>| {
                runs.sort_unstable();
                let mut all: Vec<(usize, usize)> = Vec::new();
                for (a, b) in runs {
                    match all.last_mut() {
                        Some(last) if a <= last.1 => last.1 = last.1.max(b),
                        _ => all.push((a, b)),
                    }
                }
                all
            };
            assert_eq!(union(named.take_dirty()), union(walked.take_dirty()), "view {view}: the same goes up");
        }
    }

    /// A range taken whole at asking N looks at the pages written after N
    /// alone, and copies those.
    #[test]
    fn a_range_taken_whole_at_n_walks_only_pages_written_after_n() {
        const PAGES: usize = 512;
        const LEN: usize = PAGES * PAGE;
        for view in [false, true] {
            let region = title(LEN, view);
            let data = memory(LEN);
            let copy = Shadow::unbacked(region as u64, data, LEN as u64, true);
            let (bytes, seen) = submit(&copy, region, LEN, Mode::On, || {});
            assert_eq!((bytes, seen[0], seen[1]), (LEN, 1, PAGES), "view {view}: first, all of it");
            let written = [5, 200, 511];
            for (i, page) in written.into_iter().enumerate() {
                poke(region + page * PAGE + 64, 10 + i as u8);
            }
            let (bytes, seen) = submit(&copy, region, LEN, Mode::On, || {});
            assert_eq!(seen, [0, 0, 1, 3], "view {view}: the three pages written alone");
            // (The kernel names 4 KiB of the page, the guards the page.)
            assert_eq!(bytes, 3 * if view { PAGE } else { 4096 }, "view {view}: bytes");
            for (i, page) in written.into_iter().enumerate() {
                // SAFETY: the copy's own memory.
                assert_eq!(unsafe { data.add(page * PAGE + 64).read() }, 10 + i as u8, "view {view}: page {page}");
            }
            let (bytes, seen) = submit(&copy, region, LEN, Mode::On, || {});
            assert_eq!((bytes, seen), (0, [0, 0, 1, 0]), "view {view}: nothing written since");
        }
    }
}
