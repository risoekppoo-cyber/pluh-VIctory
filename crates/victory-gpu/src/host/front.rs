//! Batches, fronts and written spans.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
pub(super) struct Batch {
    pub(super) heap_writes: crate::port_journal::PrepWrites,
    pub(super) refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    pub(super) index: ByCopy<usize>,
    /// Staging buffers (by address) refreshed since the last title write,
    /// or due to be.
    pub(super) textures: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Title memory spans `(start, end)` of entries in `textures`, used by
    /// surgical `title_written_range` (`VICTORY_SUBMIT_FAST=1`).
    pub(super) texture_spans: ByCopy<(usize, usize)>,
    /// Declared shader writes collected inline during `run_deferred`
    /// (`VICTORY_SUBMIT_FAST=1`), avoiding a second scan of all deferred steps.
    pub(super) declared: Vec<Declared>,
    pub(super) declared_places: ByCopy<usize>,
    pub(super) declared_seen: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Those due ([`Batch::refresh_textures`]).
    pub(super) due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    pub(super) placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    pub(super) fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    pub(super) ahead: ByCopy<(usize, usize)>,
    /// Single-entry cache for the most recent `ahead` hit (`(key, from, to)`),
    /// plus a 32-slot direct-mapped cache for alternating hot buffers.
    pub(super) last_ahead: (usize, usize, usize),
    pub(super) ahead_cache: [(usize, usize, usize); 32],
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    pub(super) front: bool,
    /// Per copy the submission refreshes, the span of all its refreshes, in
    /// the order the copies first come ([`Batch::copy_spans`]); where each
    /// copy (by address) is in it.
    pub(super) spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    pub(super) spans_at: ByCopy<usize>,
    /// Single-pass front spans (`(from, to, given_part)`) parallel to `spans`
    /// and due textures gathered in [`Batch::copy_spans_and_front`].
    pub(super) front_spans_buf: Vec<(usize, usize, u32)>,
    pub(super) front_due: Vec<std::sync::Arc<crate::texture::Staging>>,
    pub(super) front_ready: bool,
    /// Room for the submission's one asking's ranges, and for
    /// [`Batch::refresh_front`]'s walk over the steps.
    pub(super) ranges: Vec<(usize, usize)>,
    pub(super) touches: Vec<Touch>,
    /// The refreshes the steps wait for ([`join`]).
    pub(super) join: join::State,
}

thread_local! {
    /// The last submission's [`Batch`] on this thread, emptied, with the
    /// room its tables and lists grew to.
    pub(super) static SPARE_REFRESH_BATCH: std::cell::Cell<Option<Batch>> = const { std::cell::Cell::new(None) };
}

/// Removes spans proven unchanged (`nothing_new`). With `VICTORY_FAST_PREP=1`,
/// amortizes `JOURNAL.read()` across the whole batch via `nothing_new_prep` +
/// `nothing_new_floor` without ever holding `Shadow::copied` under `JOURNAL`.
pub(super) fn retain_dirty_spans(spans: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>) {
    if !crate::watch::fast_prep() || cfg!(feature = "diagnostics") || spans.len() < 4 {
        spans.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
        return;
    }
    use crate::shadow::NothingNewPrep;
    // 0 = drop (clean), 1 = keep (dirty), 2 = fallback to exact nothing_new
    let mut state = vec![1u8; spans.len()];
    let mut floor_checks = Vec::new();
    for (i, (shadow, from, to)) in spans.iter().enumerate() {
        match shadow.nothing_new_prep(*from, *to - *from) {
            NothingNewPrep::Clean => state[i] = 0,
            NothingNewPrep::Dirty => state[i] = 1,
            NothingNewPrep::CheckFloor { from, to, floor } => {
                floor_checks.push((i, from, to, floor));
                state[i] = 2;
            }
            NothingNewPrep::Fallback => state[i] = 2,
        }
    }
    if !floor_checks.is_empty() {
        let j = crate::watch::journal_read();
        for &(i, from, to, floor) in &floor_checks {
            if crate::watch::nothing_new_floor(&j, from, to, floor) {
                state[i] = 0;
            }
        }
    }
    for (i, (shadow, from, to)) in spans.iter().enumerate() {
        if state[i] == 2 && shadow.nothing_new(*from, *to - *from) {
            state[i] = 0;
        }
    }
    let mut idx = 0usize;
    spans.retain(|_| {
        let keep = state[idx] != 0;
        idx += 1;
        keep
    });
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
pub(super) fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
pub(super) fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && (joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT")))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
pub(super) fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (Room for as many copies as the last submission's: `Batch::sized`.)
    let room = BATCH_ROOM[0].load(Ordering::Relaxed);
    let mut at: ByCopy<usize> = ByCopy::with_capacity_and_hasher(room, Default::default());
    // (Copy, from, to), in the order they come, and the part that gave it to
    // shaders last.
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// Steps of a submission's lists from which [`Batch::refresh_front`] makes
/// each list's part beside the submitting thread (renderer port #6).
pub(super) const WIDE_PLAN_STEPS: usize = 1024;

/// One list's part of [`front_spans`] (renderer port #6, [`list_front`]).
#[derive(Default)]
pub(super) struct ListFront {
    /// The copies it touches, in the order of their first touch, each with
    /// the span its refreshes cover before the list's first write of it by
    /// shaders (`usize::MAX, 0`: none) and whether it writes it: what
    /// [`join_fronts`] takes.
    pub(super) copies: Vec<(usize, usize, usize, bool)>,
    /// A copy the list refreshes, by address.
    pub(super) shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)>,
    /// The textures to bring up to date, in order.
    pub(super) textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

pub(super) fn closed_front_enabled() -> bool {
    crate::asked_for!("VICTORY_CLOSED_FRONT")
}

pub(super) static CLOSED_FRONT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

impl Deferred {
    pub(super) fn seal_front(&mut self, textures: bool) {
        static EMPTY: OnceLock<std::sync::Arc<ListFront>> = OnceLock::new();
        let plan = if self.copies.is_empty() {
            EMPTY.get_or_init(Default::default).clone()
        } else {
            std::sync::Arc::new(list_front(&self.copies, textures, true))
        };
        self.closed_front = Some((self.copies.len(), plan));
    }

    /// New steps append or splice into this recording. The only in-place
    /// edit extends a Step::Copy, which has no front refreshes. A changed
    /// length needs the original scan.
    pub(super) fn closed_plan(&self) -> Option<std::sync::Arc<ListFront>> {
        let (count, plan) = self.closed_front.as_ref()?;
        (*count == self.copies.len()).then(|| plan.clone())
    }
}

/// A list's steps as [`front_spans`] takes them, folded per copy
/// ([`ListFront`]).
pub(super) fn list_front(steps: &[Step], textures: bool, collect_shadows: bool) -> ListFront {
    let mut shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)> = Vec::new();
    let mut staged: Vec<std::sync::Arc<crate::texture::Staging>> = Vec::new();
    let mut refreshed: ByCopy<()> = ByCopy::default();
    let touches = steps.iter().filter_map(|step| match step {
        Step::Refresh(shadow, from, len) => {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if collect_shadows && refreshed.insert(key, ()).is_none() {
                shadows.push((key, shadow.clone()));
            }
            Some(Touch::Refresh(key, *from, *from + *len))
        }
        Step::GpuWrite(shadow, ..) => Some(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
        Step::Texture(staging) if textures => {
            staged.push(staging.clone());
            None
        }
        _ => None,
    });
    let copies = fold_touches(touches);
    ListFront { copies, shadows, textures: staged }
}

/// Touches of one list, per copy in the order of their first touch: the span
/// of its refreshes before its first write, and whether it is written.
pub(super) fn fold_touches(touches: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize, bool)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut copies: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut last = usize::MAX;
    for touch in touches {
        let (key, range) = match touch {
            Touch::Refresh(key, from, to) => (key, Some((from, to))),
            Touch::Write(key) => (key, None),
            _ => continue,
        };
        // (Most come several times on end.)
        let i = if copies.get(last).is_some_and(|c| c.0 == key) {
            last
        } else {
            *at.entry(key).or_insert_with(|| {
                copies.push((key, usize::MAX, 0, false));
                copies.len() - 1
            })
        };
        last = i;
        let c = &mut copies[i];
        match range {
            Some((from, to)) if !c.3 => (c.1, c.2) = (c.1.min(from), c.2.max(to)),
            Some(_) => {}
            None => c.3 = true,
        }
    }
    copies
}

/// [`front_spans`] of the lists whose parts are `lists` ([`fold_touches`]), a
/// new part of the submission beginning at each of `parts`: the same spans,
/// in the same order (`front_tests`).
pub(super) fn join_keys<'a>(lists: impl Iterator<Item = &'a [(usize, usize, usize, bool)]>, parts: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let mut part = 1;
    for (n, copies) in lists.enumerate() {
        if parts.contains(&n) {
            part += 1;
        }
        for &(key, from, to, written) in copies {
            let i = *at.entry(key).or_insert_with(|| {
                spans.push((key, usize::MAX, 0));
                given.push(0);
                spans.len() - 1
            });
            // What the list refreshes before it writes the copy counts unless
            // an earlier list of this part gave the copy to shaders.
            if given[i] != part && from <= to {
                (spans[i].1, spans[i].2) = (spans[i].1.min(from), spans[i].2.max(to));
            }
            if written {
                given[i] = part;
            }
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// [`join_keys`] of the lists' parts, with their copies.
pub(super) fn join_fronts<F: std::borrow::Borrow<ListFront>>(fronts: &[F], parts: &[usize]) -> Vec<fast::Span> {
    let mut shadows: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
    for front in fronts {
        for (key, shadow) in &front.borrow().shadows {
            shadows.entry(*key).or_insert_with(|| shadow.clone());
        }
    }
    join_keys(fronts.iter().map(|f| f.borrow().copies.as_slice()), parts)
        .into_iter()
        .filter_map(|(key, from, to)| Some((shadows.remove(&key)?, from, to)))
        .collect()
}

/// What a step is to the copies' refreshes, for [`written_spans`].
pub(super) enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written. The callers stop their walk there instead
    /// (`refresh_ahead`); the tests of [`written_spans`] use it.
    #[cfg_attr(not(test), allow(dead_code))]
    Title,
    Nothing,
    /// Another part of the submission begins.
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
pub(super) fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans.into_iter().filter(|(_, s)| s.2).map(|(copy, (from, to, _))| (copy, from, to)).collect()
}

/// Whether `Batch::refresh_front` and `flush_all` run `list_front` and
/// `nothing_new` checks on the wide worker pool beside `victory-submit`
/// (`VICTORY_WIDE_PLAN=1` opts in without `VICTORY_PORT_GUARD`; default off on
/// 8-core hosts where extra small-span worker wakeups regressed R9).
pub(super) fn wide_plan() -> bool {
    if std::env::var_os("VICTORY_PORT_GUARD_PLAN").is_some_and(|v| v == "0") {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_PLAN").is_some_and(|v| v == "1") && wide_refresh())
}

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
pub(super) fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
pub(super) fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether per-step / per-copy fine timers run (`VICTORY_FINE_TIMERS=1`, off
/// by default).
pub(super) fn fine_timers() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::fine()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_FINE_TIMERS").is_some_and(|v| v == "1"))
    }
}

/// The sizes the last submission's [`Batch`] grew to (copies by address,
/// copies ahead): the next is made with room for as many, not grown to them
/// one doubling at a time (some 4,100 copies a submission, a dozen
/// doublings each time: 0.6 ms a frame of the submitting thread rehashing).
pub(super) static BATCH_ROOM: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];
