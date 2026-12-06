//! Steps of a submission that read title memory flights in the air may
//! still write, done on the card in the flights' order instead of on the
//! CPU after a wait for them (`VICTORY_CARD_STEPS`, see [`stage`]).

use std::collections::hash_map::Entry;
use std::sync::Arc;

use super::*;
use crate::shadow::Shadow;

/// The stage (`VICTORY_CARD_STEPS`; off by default): `1` constant buffers
/// of descriptor tables (`Step::Fill` with a slot of its own), `2` the
/// title's buffer copies (`Step::Copy`) too, with the steps of the same
/// submission that depend on them. Only with the relay's second stage
/// (`relay_exact`).
///
/// Why: eleven dispatches a frame (the skinning passes, in two early
/// submissions) write through a view of the title's whole 174 MB heap, at
/// places they read out of job records in buffers: no bound of what they
/// write is known before they ran (frame capture replay2: 17af15c4015cb4b6,
/// 55679a0547649d0b, 89d08e561897d4e5, fdd56d97a806bcca and three more,
/// all through one view at offset 5920 of the title's bindless table). The
/// title's ring of constants lies in the same heap. One constant buffer of
/// 480 bytes and one copy of 20 KiB a frame, at a new place of the ring
/// each time, waited for these passes to land: 25-30 ms of a 105 ms frame,
/// the submitting thread standing (run record-1; with `VICTORY_FILL_TITLE=1`
/// in run relaycopy-1 the copy alone took over the wait).
///
/// What is done: a list of ours goes to the card in front of the
/// submission's lists, in the same call. It copies the bytes read from the
/// host copy that the flights write into a buffer of ours, and from there
/// to the destination's host copy (a copy), or the fill's descriptor slot
/// is pointed at that buffer (a fill; the slot is the fill's alone, the
/// root signatures say such descriptors are volatile, and the list that
/// names it has not gone to the card).
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait title memory holds, for every byte read, what the title wrote, or
/// what the last of the flights that wrote it wrote (the landings put it
/// there, in order). The host copy on the card holds the same when our list
/// runs: every flight that may write one of these bytes writes this same
/// host copy ([`holder`]: a write through another host copy, a read-back
/// or a value written behind a flight there, and the old wait is taken),
/// they are all ahead of our list on the queue, and the title's own bytes
/// are brought up to date by a refresh step of our list, which is prepared
/// like any other list's (also under flights' declared writes:
/// `stale_under_flights`, which settles if it cannot). Nothing of this
/// submission writes these bytes earlier than our list: the steps are done
/// in front of all its lists in either case, and among themselves in the
/// order they stand in wherever one depends on another: [`plan`] takes
/// every copy and fill of the submission that writes what a taken one
/// reads or writes, or reads what a taken one writes. Every draw that
/// reads a buffer view of the heap relies on the same refresh and the same
/// order; what is new is only that a constant buffer and a copy do too.
/// Where a page is not mapped the host copy may hold other bytes than the
/// CPU's copy would have left: refused.
///
/// For a copy's destination our list declares a shader write, exactly the
/// bytes copied, after a refresh of them: from there on it is what any
/// shader's write is. The relay compares, and puts what changed into title
/// memory before the title is told anything of this flight (its
/// bottom-of-pipe writes and fences come after, in order); CPU steps of
/// later submissions that read it find it declared and wait, or are done
/// here. Refused: a step of the submission that cannot be taken (a texture,
/// vertices expanded, a fill of memory of another kind) reads the
/// destination behind the copy, or a refresh brings another host copy of it
/// up to date ([`plan`], [`elsewhere`]). While such a copy is in the air a
/// submission that refreshes another host copy of its destination, or
/// reads it in a step that is not checked otherwise, waits for it
/// ([`copied_read`]); with the copy done on the CPU it was there at once.
///
/// What stage 2 does not see: code of ours that reads title memory away
/// from a submission's steps (the pass over textures picked by index, while
/// a list is recorded). With the CPU's copy such a read of the destination
/// found the bytes at once; now it finds them when the flight has landed.
/// The landing tells the guards (`crate::watch::landing`), so a texture
/// made from older bytes is made again. This is why stage 2 is its own.
pub(super) fn stage() -> u32 {
    static STAGE: OnceLock<u32> = OnceLock::new();
    *STAGE.get_or_init(|| match std::env::var("VICTORY_CARD_STEPS").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// Whether a copy at its place in a list ([`place`]) is only in the way of
/// what is done on the card in front of the lists if that stands behind it in
/// them (`VICTORY_PLACED_ORDER=1`; off: wherever it stands), and a
/// submission where it does is cut behind the copy's list ([`cut_for`]). Off:
/// the case did not come up once in runs submit-1 to submit-3, so it has only
/// its tests behind it.
///
/// The fills of constant buffers read the title's ring (7,500 a frame in the
/// opening), and one copy of a few hundred bytes a frame writes into it at its
/// place in a list. The whole submission was refused for it, and stood 40 to
/// 60 ms until the flights had landed (run n19).
fn placed_order() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PLACED_ORDER") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PLACED_ORDER"))
}

/// Whether a fill behind a copy at its place in a list that reads only bytes the copy writes is
/// done on the card out of the bytes the copy reads (`VICTORY_PLACED_READS=1`; off: the
/// submission is refused for it, [`BEHIND_PLACED`], and waits until the flights have landed).
fn placed_reads() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PLACED_READS"))
}

/// Fills of `does` that stand behind a copy at its place, read nothing but bytes it writes and
/// would have to be done on the card (flights write what the copy reads or writes, or what
/// the fill reads): they are made to read the same bytes where the copy takes them from.
/// Returns how many.
fn read_behind_placed(does: &mut [Does], written: &[(usize, usize)]) -> usize {
    let placed: Vec<(usize, (usize, usize), usize)> = does
        .iter()
        .enumerate()
        .filter_map(|(i, d)| match *d {
            Does::Placed { dst, src, len } => Some((i, (dst, dst + len), src)),
            _ => None,
        })
        .collect();
    if placed.is_empty() {
        return 0;
    }
    let mut moved = 0;
    for i in 0..does.len() {
        let Does::Fill { src, len, asked, to: true } = does[i] else {
            continue;
        };
        let (mut at, mut before, mut waits) = (src, i, asked);
        let found = loop {
            let Some(&(p, to, from)) = placed.iter().rev().find(|&&(p, to, _)| p < before && meet(to, (at, at + len))) else {
                break before < i;
            };
            let copies = &does[p + 1..before];
            let between =
                |range: (usize, usize)| copies.iter().any(|d| matches!(*d, Does::Copy { dst, len: n, .. } if meet((dst, dst + n), range)));
            if at < to.0 || at + len > to.1 || between((at, at + len)) {
                break false;
            }
            waits |= touches(written, to.0, to.1) || touches(written, from, from + (to.1 - to.0));
            (at, before) = (from + (at - to.0), p);
            if between((at, at + len)) {
                break false;
            }
        };
        if found && waits {
            does[i] = Does::Fill { src: at, len, asked: true, to: true };
            moved += 1;
        }
    }
    if moved > 0 {
        DONE[4].fetch_add(moved as u64, Ordering::Relaxed);
    }
    moved
}

/// Why a submission whose fills read where a copy at its place does ([`read_behind_placed`]) is
/// refused all the same.
const PLACED_READER: &str = "a step other than a fill done on the card reads what a copy at its place writes";
/// A copy at its place takes its source through upload memory on the CPU, from bytes flights
/// write (`place::Waits::Yes`): taking the card's steps skips the wait for them ([`PlacedWait`]).
const PLACED_SOURCE: &str = "a copy at its place takes on the CPU a source flights write";

/// What a submission whose steps the card takes does about a copy at its place that needs bytes
/// flights write (`VICTORY_PLACED_WAIT`; off by default: only [`read_behind_placed`]'s fills
/// refuse it): `1` waits before it is prepared until no flight may write that copy's source or
/// destination ([`Taken::placed_wait`]); `refuse` has the card's steps refused, as without them.
/// The copy's source through upload memory ([`PLACED_SOURCE`]), or a step behind it on the CPU
/// that reads its destination ([`placed_read_ranges`]): taking the card's steps skips
/// `late_blocked`, so these read stale bytes. From readmet3xt-lab/foxhound 40c316d and 9e0ed15.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PlacedWait {
    Off,
    Narrow,
    Refuse,
}

fn parse_placed_wait(v: Option<&str>) -> PlacedWait {
    match v.map(str::trim) {
        Some("1") => PlacedWait::Narrow,
        Some("refuse") => PlacedWait::Refuse,
        _ => PlacedWait::Off,
    }
}

fn placed_wait() -> PlacedWait {
    static SET: OnceLock<PlacedWait> = OnceLock::new();
    *SET.get_or_init(|| parse_placed_wait(std::env::var("VICTORY_PLACED_WAIT").ok().as_deref()))
}

/// Before the submission is prepared ([`PlacedWait::Narrow`]): until no flight in the air may
/// write `ranges`. Landings come in order, so only the last flight that writes them.
pub(super) fn wait_for_placed(ranges: &[(usize, usize)]) {
    relay_wait(WHY_READ, |line| !ranges.iter().any(|&(from, to)| touches(&line.written, from, to)));
}

/// The source and destination of each copy at its place whose source or destination flights may
/// write, that a step behind it reads on the CPU (not a copy or fill flights stop there: [`plan`]
/// takes those, and its rule for copies at their place covers them).
fn placed_read_ranges(does: &[Does], written: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    for (p, d) in does.iter().enumerate() {
        let Does::Placed { dst, src, len } = *d else {
            continue;
        };
        if !touches(written, src, src + len) && !touches(written, dst, dst + len) {
            continue;
        }
        let to = (dst, dst + len);
        let read = does[p + 1..].iter().any(|r| match *r {
            Does::Read { from, to: end, .. } => meet((from, end), to),
            Does::Copy { src, len: n, asked: false, .. } | Does::Fill { src, len: n, asked: false, .. } => meet((src, src + n), to),
            Does::Placed { src, len: n, .. } => meet((src, src + n), to),
            _ => false,
        });
        if read {
            ranges.push((src, src + len));
            ranges.push(to);
        }
    }
    ranges
}

/// Whether a step reads the destination of a copy at its place whose source or destination
/// flights may write: title memory does not hold that copy's bytes until they have landed
/// (`place::Placed`), so a texture, expanded vertices, a buffer copy or a fill that reads them
/// there reads what was there before.
fn placed_read_on_cpu(does: &[Does], written: &[(usize, usize)]) -> bool {
    does.iter().enumerate().any(|(p, d)| {
        let Does::Placed { dst, src, len } = *d else {
            return false;
        };
        if !touches(written, src, src + len) && !touches(written, dst, dst + len) {
            return false;
        }
        let to = (dst, dst + len);
        does.iter().enumerate().any(|(i, r)| match *r {
            Does::Read { from, to: end, .. } => meet((from, end), to),
            Does::Copy { src, len: n, .. } | Does::Fill { src, len: n, .. } => meet((src, src + n), to),
            Does::Placed { src, len: n, .. } => i != p && meet((src, src + n), to),
            _ => false,
        })
    })
}

/// Why [`plan`] refuses for [`place`].
const BEHIND_PLACED: &str = "a copy at its place in a list writes what it reads, or reads or writes what it writes";

/// The bytes of our buffer between reading and writing: what one submission
/// may do this way (each place read once, however many fills take it).
const BETWEEN: u64 = 4 << 20;

/// The most steps of a submission done this way.
const MOST: usize = 12288;

/// How a fill's bytes get where its list reads them, if the card brings
/// them.
#[derive(Clone)]
pub(super) enum FillTo {
    /// A descriptor slot that shows the fill's memory, and nothing else does
    /// (title heap, slot): it is made to show our buffer instead.
    Slot(usize, u32),
    /// A buffer the card can write, filled from its beginning.
    Buffer(ID3D12Resource),
}

/// Title memory something in the air writes: the host copy it goes through
/// (`None`: none, the bytes reach title memory when the flight lands), from,
/// to, and whether it is the destination of a copy done here.
pub(super) struct Writer {
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
}

/// What `items` of the line write.
pub(super) fn writers(items: &[Late]) -> Vec<Writer> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Late::Run(flight) => {
                for (shadow, ranges) in &flight.back {
                    out.extend(ranges.iter().map(|&(from, to)| Writer {
                        shadow: Some(shadow.clone()),
                        from,
                        to,
                        copy: false,
                    }));
                }
                out.extend(flight.texture_back_ranges.iter().map(|&(from, to)| Writer {
                    shadow: None,
                    from,
                    to,
                    copy: false,
                }));
                out.extend(flight.own.iter().flat_map(Taken::copied));
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                shadow: None,
                from: *at,
                to: *at + *bytes,
                copy: false,
            }),
            Late::Signal(..) => {}
        }
    }
    out
}

/// The destinations of copies done here that have not landed.
pub(super) fn copies(line: &Line) -> Vec<Writer> {
    if stage() < 2 {
        return Vec::new();
    }
    let flying = line.line.iter().filter_map(|l| match l {
        Late::Run(flight) => flight.own.as_ref(),
        _ => None,
    });
    let landing = line.landing.iter().filter(|w| w.copy).map(|w| Writer {
        shadow: w.shadow.clone(),
        ..*w
    });
    flying.flat_map(Taken::copied).chain(landing).collect()
}

/// Whether `runs` refresh another host copy of a destination in `copies`,
/// or read it in a step that flights are not waited for otherwise
/// (`Step::Host`): that reads title memory, where the copy is not yet.
pub(super) fn copied_read(copies: &[Writer], runs: &[&HostList]) -> bool {
    if copies.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(shadow, at, len) => copies
                .iter()
                .any(|w| w.from < *at + *len && *at < w.to && w.shadow.as_ref().is_none_or(|s| !Arc::ptr_eq(s, shadow))),
            Step::Host(_, (from, to)) => copies.iter().any(|w| w.from < *to && *from < w.to),
            Step::Plane((at, len), _) => copies.iter().any(|w| w.from < at.saturating_add(*len) && *at < w.to),
            _ => false,
        })
    })
}

/// What a step of a submission does to title memory, as the plan sees it.
/// `asked`: flights in the air stop it from being done on the CPU now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Does {
    Copy { dst: usize, src: usize, len: usize, asked: bool },
    /// `to`: its memory can be given the bytes on the card.
    Fill { src: usize, len: usize, asked: bool, to: bool },
    /// Another read on the CPU (a texture, vertices expanded).
    Read { from: usize, to: usize, asked: bool },
    /// A refresh of a host copy (named by its address).
    Refresh { shadow: usize, from: usize, to: usize },
    /// A copy that its list does on the card ([`place`]).
    Placed { dst: usize, src: usize, len: usize },
    /// Anything, anywhere.
    Run,
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The bytes `d` reads and writes as a copy or a fill (empty ranges for
/// what it does not).
fn reads_writes(d: &Does) -> Option<((usize, usize), (usize, usize))> {
    match *d {
        Does::Copy { dst, src, len, .. } => Some(((src, src + len), (dst, dst + len))),
        Does::Fill { src, len, .. } => Some(((src, src + len), (0, 0))),
        _ => None,
    }
}

fn touched(ranges: &[(usize, usize)], r: (usize, usize)) -> bool {
    touches(ranges, r.0, r.1)
}

/// The steps of `does` (by place) to be done on the card, in order, each
/// with its level; or why not. All that are asked for, and every copy and
/// fill that is in the way of one that is done there: it writes what that
/// one reads or writes, or reads what it writes, whichever comes first. So
/// what is left on the CPU writes none of their bytes, and reads of them
/// only what a taken copy has not been told to write yet: bytes a step
/// ahead of it reads, in title memory as it is.
///
/// `behind`: for [`BEHIND_PLACED`], the copy at its place and the first step
/// behind it that is in its way.
///
/// Steps of a level are done together, every read before every write; a
/// step that writes what an earlier one reads or writes, or reads what it
/// writes, is of a higher level. Our list does them level by level.
fn plan(does: &[Does], stage: u32, by_order: bool, behind: &mut Option<(usize, usize)>) -> Result<Vec<(usize, u32)>, &'static str> {
    let allow_placed = crate::asked_for!("VICTORY_CARD_FILL_DISJOINT");
    if (submit_fast() || crate::asked_for!("VICTORY_FILL_PLAN") || allow_placed)
        && let Some(steps) = independent_fills(does, allow_placed)
    {
        return Ok(steps);
    }
    if card_plan_fast() {
        return plan_dependencies_fast(does, stage, by_order, behind);
    }
    plan_dependencies(does, stage, by_order, behind)
}

/// All selected fills can run at level zero when there are no CPU copies
/// and none of them read what a placed copy writes. Let the general planner
/// handle overlaps, refusals, and placing the submission split.
pub(super) fn independent_fills(does: &[Does], allow_placed: bool) -> Option<Vec<(usize, u32)>> {
    let mut steps = Vec::new();
    let mut placed = Vec::new();
    for (i, step) in does.iter().enumerate() {
        match step {
            Does::Fill { asked: true, to: true, .. } if steps.len() < MOST => steps.push((i, 0)),
            Does::Fill { asked: false, .. } | Does::Refresh { .. } | Does::Read { asked: false, .. } => {}
            &Does::Placed { dst, len, .. } if allow_placed => placed.push((dst, dst.checked_add(len)?)),
            _ => return None,
        }
    }
    if !placed.is_empty() {
        placed.retain(|&(from, to)| from < to);
        placed.sort_unstable();
        super::compact_sorted_ranges(&mut placed);
        for &(i, _) in &steps {
            let Does::Fill { src, len, .. } = does[i] else { unreachable!("only fills are selected") };
            if touches(&placed, src, src.checked_add(len)?) {
                return None;
            }
        }
    }
    Some(steps)
}

pub(super) fn plan_dependencies(does: &[Does], stage: u32, by_order: bool, behind: &mut Option<(usize, usize)>) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)"),
        Does::Fill { to: false, .. } => Err("a fill of memory the card cannot be given the bytes of"),
        _ => Ok(()),
    };
    let mut taken = vec![false; does.len()];
    let (mut read, mut written) = (Vec::new(), Vec::new());
    let mut more = Vec::new();
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a texture reads it"),
            Does::Copy { asked: true, .. } | Does::Fill { asked: true, .. } => more.push(i),
            _ => {}
        }
    }
    while !more.is_empty() {
        // (Joined once for the round: one by one the 2,800 fills of a frame
        // sorted the ranges each time, 16 ms of the submitting thread.)
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for i in std::mem::take(&mut more) {
            takes(&does[i])?;
            taken[i] = true;
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 && meet(r, w) {
                    return Err("a copy onto itself");
                }
                reads.push(r);
                writes.push(w);
            }
        }
        join_ranges(&mut read, reads);
        if writes.iter().any(|w| w.0 < w.1) {
            join_ranges(&mut written, writes);
        }
        if taken.iter().filter(|t| **t).count() > MOST {
            return Err("too many steps depend on it");
        }
        for (i, d) in does.iter().enumerate() {
            // A fill that cannot be taken is looked at below.
            if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                continue;
            }
            if let Some((r, w)) = reads_writes(d)
                && (touched(&written, r) || touched(&written, w) || touched(&read, w))
            {
                more.push(i);
            }
        }
    }
    // A copy at its place in a list comes after what is done in front of all
    // of them: as it should after the steps ahead of it, but not after those
    // behind it that read or write its bytes.
    for (p, d) in does.iter().enumerate() {
        if let Does::Placed { dst, src, len } = *d
            && (touched(&read, (dst, dst + len)) || touched(&written, (dst, dst + len)) || touched(&written, (src, src + len)))
        {
            let (to, from) = ((dst, dst + len), (src, src + len));
            let in_the_way = |i: usize| {
                reads_writes(&does[i]).is_some_and(|(r, w)| meet(r, to) || w.0 < w.1 && (meet(w, to) || meet(w, from)))
            };
            let found = (p + 1..does.len()).find(|&i| taken[i] && in_the_way(i));
            *behind = found.map(|i| (p, i));
            if !by_order || found.is_some() {
                return Err(BEHIND_PLACED);
            }
        }
    }
    let order: Vec<usize> = (0..does.len()).filter(|&i| taken[i]).collect();
    // What stays on the CPU and reads what an earlier taken copy writes
    // would read it too early.
    let mut behind: Vec<(usize, usize)> = Vec::new();
    for (i, d) in does.iter().enumerate() {
        if taken[i] {
            if let Some((_, w)) = reads_writes(d)
                && w.0 < w.1
            {
                join_ranges(&mut behind, [w]);
            }
            continue;
        }
        match *d {
            Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                return Err("a texture or expanded vertices read what it writes");
            }
            Does::Fill { src, len, .. } if touched(&behind, (src, src + len)) => {
                return Err("a fill of memory the card cannot be given the bytes of reads what it writes");
            }
            _ => {}
        }
    }
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(order.len());
    // Cached `(reads, writes)` per entry in `out` so the inner loop avoids
    // re-matching `reads_writes(&does[j])` O(N^2) times.
    let mut out_rw: Vec<((usize, usize), (usize, usize))> = Vec::with_capacity(order.len());
    // The copies among them, which alone put others behind them or have to
    // stand behind others.
    let mut copies: Vec<usize> = Vec::new();
    for &i in &order {
        let Some((r, w)) = reads_writes(&does[i]) else {
            continue;
        };
        let writes = w.0 < w.1;
        let mut level = 0;
        // Behind what writes what this reads or writes, and, if this
        // writes, behind what reads it.
        if writes {
            for k in 0..out.len() {
                let at = out[k].1;
                if at >= level {
                    let (jr, jw) = out_rw[k];
                    if meet(jw, r) || meet(jw, w) || meet(jr, w) {
                        level = at + 1;
                    }
                }
            }
        } else {
            for &k in &copies {
                let at = out[k].1;
                if at >= level {
                    let (jr, jw) = out_rw[k];
                    if meet(jw, r) || meet(jw, w) || meet(jr, w) {
                        level = at + 1;
                    }
                }
            }
        }
        if writes {
            copies.push(out.len());
        }
        out.push((i, level));
        out_rw.push((r, w));
    }
    Ok(out)
}

/// Whether [`plan`] uses [`plan_dependencies_fast`] (`VICTORY_CARD_PLAN_FAST=1`; off: the
/// planner above, [`plan_dependencies`]). Same steps, levels, refusals and `behind`.
///
/// Why: the levels of [`plan_dependencies`] look at every earlier step for each copy, and at
/// every earlier copy for each fill: with the 2,800 fills, 640 copies and 400 reads of a frame
/// about 4 million range pairs, 2.1 ms of the submitting thread (cpu_microbench
/// `card_plan_frame`, dev-iter).
fn card_plan_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CARD_PLAN_FAST"))
}

/// The ends of ranges as [`meet`] sees them, on one line of whole numbers: a range `[a, b)`
/// with bytes is its inside `2a + 1 ..= 2b - 1`, an empty one at `x` the number `2x`. Two
/// ranges meet exactly when these share a number, unless both are empty (empty ranges never
/// meet one another; [`PlanTree`]s keep them apart).
#[derive(Clone, Copy)]
struct Span(u128, u128);

impl Span {
    fn of((from, to): (usize, usize)) -> Span {
        if from < to {
            Span(2 * from as u128 + 1, 2 * to as u128 - 1)
        } else {
            // (`from > to` cannot come from a step's `src + len`.)
            Span(2 * from as u128, 2 * from as u128)
        }
    }

    fn empty(self) -> bool {
        self.0 == self.1 && self.0.is_multiple_of(2)
    }
}

/// Every end of a [`Span`] the plan looks at, sorted once: a span is the run of places
/// between its ends' places.
struct Ends(Vec<u128>);

impl Ends {
    fn at(&self, v: u128) -> usize {
        self.0.binary_search(&v).expect("every end is collected")
    }

    fn cells(&self, s: Span) -> (usize, usize) {
        (self.at(s.0), self.at(s.1))
    }
}

/// The highest value given to any place of a run, over runs of [`Ends`]' places: `tag` what
/// is given to all of a node's places, `sub` the most given to any of them.
struct PlanTree {
    n: usize,
    tag: Vec<u32>,
    sub: Vec<u32>,
}

impl PlanTree {
    fn new(n: usize) -> PlanTree {
        let size = 4 * n.max(1);
        PlanTree { n, tag: vec![0; size], sub: vec![0; size] }
    }

    fn give(&mut self, (l, r): (usize, usize), v: u32) {
        if v > 0 {
            self.give_at(1, 0, self.n - 1, l, r, v);
        }
    }

    fn give_at(&mut self, node: usize, nl: usize, nr: usize, l: usize, r: usize, v: u32) {
        if r < nl || nr < l {
            return;
        }
        self.sub[node] = self.sub[node].max(v);
        if l <= nl && nr <= r {
            self.tag[node] = self.tag[node].max(v);
            return;
        }
        let mid = nl + (nr - nl) / 2;
        self.give_at(2 * node, nl, mid, l, r, v);
        self.give_at(2 * node + 1, mid + 1, nr, l, r, v);
    }

    fn most(&self, (l, r): (usize, usize)) -> u32 {
        self.most_at(1, 0, self.n - 1, l, r)
    }

    fn most_at(&self, node: usize, nl: usize, nr: usize, l: usize, r: usize) -> u32 {
        if r < nl || nr < l || self.sub[node] == 0 {
            return 0;
        }
        if l <= nl && nr <= r {
            return self.sub[node];
        }
        let mid = nl + (nr - nl) / 2;
        self.tag[node]
            .max(self.most_at(2 * node, nl, mid, l, r))
            .max(self.most_at(2 * node + 1, mid + 1, nr, l, r))
    }
}

/// `ranges` (sorted, apart) with `r` joined in where it overlaps or touches, as
/// `join_ranges(ranges, [r])` leaves them for [`touches`], without sorting all again.
fn join_one(ranges: &mut Vec<(usize, usize)>, r: (usize, usize)) {
    if r.0 >= r.1 {
        return;
    }
    let lo = ranges.partition_point(|x| x.1 < r.0);
    let hi = ranges.partition_point(|x| x.0 <= r.1);
    if lo == hi {
        ranges.insert(lo, r);
        return;
    }
    let joined = (ranges[lo].0.min(r.0), ranges[hi - 1].1.max(r.1));
    ranges.splice(lo..hi, [joined]);
}

/// Iterative bottom-up segment tree for range-chmax (`give`) and range-max (`most`)
/// over half-open elementary intervals `[l, r)`. Because `max` is commutative and
/// associative, no lazy push-down is needed: every strict ancestor of any covered
/// decomposition node is an ancestor of `l` or `r - 1`.
///
/// Each node packs `[tag, sub]` in 8 bytes so both fields share one cache line.
struct IterMaxTree {
    size: usize,
    nodes: Vec<[u32; 2]>,
}

impl IterMaxTree {
    fn reset(&mut self, n: usize) {
        let size = n.max(1).next_power_of_two();
        self.size = size;
        let need = 2 * size;
        if self.nodes.len() < need {
            self.nodes.resize(need, [0, 0]);
        }
        self.nodes[..need].fill([0, 0]);
    }

    #[inline]
    fn give(&mut self, l: usize, r: usize, v: u32) {
        if l >= r || v == 0 {
            return;
        }
        let (mut a, mut b) = (l + self.size, r + self.size);
        let (mut pa, mut pb) = (a >> 1, (b - 1) >> 1);
        while a < b {
            if (a & 1) != 0 {
                let n = &mut self.nodes[a];
                if v > n[0] {
                    n[0] = v;
                }
                if v > n[1] {
                    n[1] = v;
                }
                a += 1;
            }
            if (b & 1) != 0 {
                b -= 1;
                let n = &mut self.nodes[b];
                if v > n[0] {
                    n[0] = v;
                }
                if v > n[1] {
                    n[1] = v;
                }
            }
            a >>= 1;
            b >>= 1;
        }
        while pa > 0 {
            if v > self.nodes[pa][1] {
                self.nodes[pa][1] = v;
            }
            if v > self.nodes[pb][1] {
                self.nodes[pb][1] = v;
            }
            pa >>= 1;
            pb >>= 1;
        }
    }

    #[inline]
    fn most(&self, l: usize, r: usize) -> u32 {
        if l >= r || self.nodes[1][1] == 0 {
            return 0;
        }
        let (mut a, mut b) = (l + self.size, r + self.size);
        let (mut pa, mut pb) = (a >> 1, (b - 1) >> 1);
        let mut ans = 0u32;
        while a < b {
            if (a & 1) != 0 {
                let s = self.nodes[a][1];
                if s > ans {
                    ans = s;
                }
                a += 1;
            }
            if (b & 1) != 0 {
                b -= 1;
                let s = self.nodes[b][1];
                if s > ans {
                    ans = s;
                }
            }
            a >>= 1;
            b >>= 1;
        }
        while pa > 0 {
            let ta = self.nodes[pa][0];
            let tb = self.nodes[pb][0];
            if ta > ans {
                ans = ta;
            }
            if tb > ans {
                ans = tb;
            }
            pa >>= 1;
            pb >>= 1;
        }
        ans
    }
}

/// Reusable per-thread scratch buffers so [`plan_dependencies_fast`] avoids
/// per-frame heap allocations on the submitting thread.
#[derive(Default)]
struct FastPlanScratch {
    taken: Vec<bool>,
    remaining: Vec<(usize, (usize, usize), (usize, usize))>,
    more: Vec<usize>,
    read: Vec<(usize, usize)>,
    written: Vec<(usize, usize)>,
    wave_reads: Vec<(usize, usize)>,
    wave_writes: Vec<(usize, usize)>,
    behind: Vec<(usize, usize)>,
    coords: Vec<usize>,
    copy_w: IterMaxTree,
    all_r: IterMaxTree,
}

impl Default for IterMaxTree {
    fn default() -> Self {
        Self { size: 1, nodes: Vec::new() }
    }
}

thread_local! {
    static FAST_PLAN_SCRATCH: std::cell::RefCell<FastPlanScratch> =
        std::cell::RefCell::new(FastPlanScratch::default());
}

/// Maps a non-empty `[a, b)` onto the half-open range of elementary intervals
/// `[k_lo, k_hi)` over sorted distinct copy-write endpoints `coords` that `[a, b)`
/// overlaps. Returns `(0, 0)` if `a >= b` or `[a, b)` lies outside `coords`.
#[inline]
fn overlap_intervals(coords: &[usize], (a, b): (usize, usize)) -> (usize, usize) {
    let m = coords.len();
    if m < 2 || a >= b || b <= coords[0] || a >= coords[m - 1] {
        return (0, 0);
    }
    let lo = coords.partition_point(|&x| x <= a);
    let hi = coords.partition_point(|&x| x < b);
    let k_lo = lo.saturating_sub(1);
    let k_hi = hi.min(m - 1);
    if k_lo < k_hi { (k_lo, k_hi) } else { (0, 0) }
}

/// [`plan_dependencies`] with its levels found through L1-resident iterative
/// segment trees over copy-write endpoints instead of checking every pair of
/// steps (`VICTORY_CARD_PLAN_FAST=1`): `O(n log c)` where `c` is the number of
/// taken copies, vs `O(n^2)` in [`plan_dependencies`].
///
/// The same result, errors and `behind` for every input (tests `fast_plan_*`).
/// If any taken step has a zero-length range (rare), falls back to the 5-tree
/// half-integer [`PlanTree`] path to preserve exact empty-range semantics.
pub(super) fn plan_dependencies_fast(does: &[Does], stage: u32, by_order: bool, behind: &mut Option<(usize, usize)>) -> Result<Vec<(usize, u32)>, &'static str> {
    FAST_PLAN_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        plan_dependencies_fast_with(does, stage, by_order, behind, &mut s)
    })
}

fn plan_dependencies_fast_with(
    does: &[Does],
    stage: u32,
    by_order: bool,
    behind_out: &mut Option<(usize, usize)>,
    s: &mut FastPlanScratch,
) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)"),
        Does::Fill { to: false, .. } => Err("a fill of memory the card cannot be given the bytes of"),
        _ => Ok(()),
    };
    s.taken.clear();
    s.taken.resize(does.len(), false);
    s.remaining.clear();
    s.more.clear();
    s.read.clear();
    s.written.clear();
    let mut count = 0usize;
    let mut has_placed = false;
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a texture reads it"),
            Does::Copy { asked: true, .. } | Does::Fill { asked: true, .. } => s.more.push(i),
            Does::Copy { dst, src, len, asked: false } => {
                s.remaining.push((i, (src, src + len), (dst, dst + len)));
            }
            Does::Fill { src, len, asked: false, to: true } => {
                s.remaining.push((i, (src, src + len), (0, 0)));
            }
            Does::Placed { .. } => has_placed = true,
            _ => {}
        }
    }
    while !s.more.is_empty() {
        s.wave_reads.clear();
        s.wave_writes.clear();
        for &i in &s.more {
            takes(&does[i])?;
            s.taken[i] = true;
            count += 1;
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 && meet(r, w) {
                    return Err("a copy onto itself");
                }
                if r.0 < r.1 {
                    s.wave_reads.push(r);
                }
                if w.0 < w.1 {
                    s.wave_writes.push(w);
                }
            }
        }
        s.more.clear();
        if count > MOST {
            return Err("too many steps depend on it");
        }
        // Compact newly added ranges for incremental matching and merge into totals.
        s.wave_reads.sort_unstable();
        super::compact_sorted_ranges(&mut s.wave_reads);
        s.wave_writes.sort_unstable();
        super::compact_sorted_ranges(&mut s.wave_writes);
        if !s.wave_reads.is_empty() {
            join_ranges(&mut s.read, s.wave_reads.iter().copied());
        }
        if !s.wave_writes.is_empty() {
            join_ranges(&mut s.written, s.wave_writes.iter().copied());
        }
        if s.remaining.is_empty() || (s.wave_reads.is_empty() && s.wave_writes.is_empty()) {
            break;
        }
        let has_w = !s.wave_writes.is_empty();
        let has_r = !s.wave_reads.is_empty();
        let mut keep = 0usize;
        for idx in 0..s.remaining.len() {
            let (i, r, w) = s.remaining[idx];
            let hit = (has_w && (touched(&s.wave_writes, r) || (w.0 < w.1 && touched(&s.wave_writes, w))))
                || (has_r && w.0 < w.1 && touched(&s.wave_reads, w));
            if hit {
                s.more.push(i);
            } else {
                s.remaining[keep] = (i, r, w);
                keep += 1;
            }
        }
        s.remaining.truncate(keep);
    }
    if has_placed {
        for (p, d) in does.iter().enumerate() {
            if let Does::Placed { dst, src, len } = *d
                && (touched(&s.read, (dst, dst + len))
                    || touched(&s.written, (dst, dst + len))
                    || touched(&s.written, (src, src + len)))
            {
                let (to, from) = ((dst, dst + len), (src, src + len));
                let in_the_way = |i: usize| {
                    reads_writes(&does[i])
                        .is_some_and(|(r, w)| meet(r, to) || w.0 < w.1 && (meet(w, to) || meet(w, from)))
                };
                let found = (p + 1..does.len()).find(|&i| s.taken[i] && in_the_way(i));
                *behind_out = found.map(|i| (p, i));
                if !by_order || found.is_some() {
                    return Err(BEHIND_PLACED);
                }
            }
        }
    }
    s.behind.clear();
    let mut copy_count = 0usize;
    let mut has_empty = false;
    s.coords.clear();
    for (i, d) in does.iter().enumerate() {
        if s.taken[i] {
            if let Some((r, w)) = reads_writes(d) {
                if r.0 == r.1 || (w.0 == w.1 && w.0 != 0) {
                    has_empty = true;
                }
                if w.0 < w.1 {
                    join_one(&mut s.behind, w);
                    s.coords.push(w.0);
                    s.coords.push(w.1);
                    copy_count += 1;
                }
            }
            continue;
        }
        if !s.behind.is_empty() {
            match *d {
                Does::Read { from, to, .. } if touched(&s.behind, (from, to)) => {
                    return Err("a texture or expanded vertices read what it writes");
                }
                Does::Fill { src, len, .. } if touched(&s.behind, (src, src + len)) => {
                    return Err("a fill of memory the card cannot be given the bytes of reads what it writes");
                }
                _ => {}
            }
        }
    }
    // Zero copies taken: every remaining taken step is a fill at level 0.
    if copy_count == 0 && !has_empty {
        let mut out = Vec::with_capacity(count);
        for (i, d) in does.iter().enumerate() {
            if s.taken[i] && reads_writes(d).is_some() {
                out.push((i, 0));
            }
        }
        return Ok(out);
    }
    if has_empty {
        return Ok(levels_with_empty_spans(does, &s.taken));
    }
    // Fast path (99.99% of frames): all taken reads and copy writes are non-empty,
    // and fills have `w = (0, 0)` which meets nothing. Compress ONLY the copy-write
    // endpoints (`2 * copy_count` usizes) so both iterative segment trees fit in L1.
    s.coords.sort_unstable();
    s.coords.dedup();
    let intervals = s.coords.len().saturating_sub(1);
    s.copy_w.reset(intervals);
    s.all_r.reset(intervals);
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(count);
    for (i, d) in does.iter().enumerate() {
        if !s.taken[i] {
            continue;
        }
        let Some((r, w)) = reads_writes(d) else {
            continue;
        };
        let (rl, rr) = overlap_intervals(&s.coords, r);
        if w.0 < w.1 {
            // Exact endpoints are guaranteed to exist in `s.coords`.
            let wl = s.coords.binary_search(&w.0).expect("copy write start");
            let wr = s.coords.binary_search(&w.1).expect("copy write end");
            let level = s
                .copy_w
                .most(rl, rr)
                .max(s.copy_w.most(wl, wr))
                .max(s.all_r.most(wl, wr));
            let given = level + 1;
            s.copy_w.give(wl, wr, given);
            s.all_r.give(rl, rr, given);
            out.push((i, level));
        } else {
            // Fill: `w = (0, 0)` meets nothing, so it depends only on earlier copy writes.
            let level = s.copy_w.most(rl, rr);
            s.all_r.give(rl, rr, level + 1);
            out.push((i, level));
        }
    }
    Ok(out)
}

/// Exact fallback when any taken step carries a zero-length range (rare): uses
/// half-integer `Span` coordinates so empty ranges meet enclosing non-empty
/// ranges without meeting each other.
fn levels_with_empty_spans(does: &[Does], taken: &[bool]) -> Vec<(usize, u32)> {
    let steps: Vec<(usize, Span, Span, bool)> = (0..does.len())
        .filter(|&i| taken[i])
        .filter_map(|i| reads_writes(&does[i]).map(|(r, w)| (i, Span::of(r), Span::of(w), w.0 < w.1)))
        .collect();
    let mut ends: Vec<u128> = steps.iter().flat_map(|&(_, r, w, _)| [r.0, r.1, w.0, w.1]).collect();
    ends.sort_unstable();
    ends.dedup();
    let ends = Ends(ends);
    let n = ends.0.len();
    let (mut copy_w, mut all_r, mut empty_r, mut empty_w, mut copy_r) =
        (PlanTree::new(n), PlanTree::new(n), PlanTree::new(n), PlanTree::new(n), PlanTree::new(n));
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(steps.len());
    for &(i, r, w, writes) in &steps {
        let (rc, wc) = (ends.cells(r), ends.cells(w));
        let level = if writes {
            let mut most = copy_w.most(rc).max(copy_w.most(wc)).max(all_r.most(wc)).max(empty_r.most(wc));
            if !r.empty() {
                most = most.max(empty_w.most(rc));
            }
            most.max(empty_w.most(wc))
        } else {
            copy_w.most(rc).max(copy_w.most(wc)).max(copy_r.most(wc))
        };
        let given = level + 1;
        if r.empty() {
            empty_r.give(rc, given);
        } else {
            all_r.give(rc, given);
        }
        if writes {
            copy_w.give(wc, given);
            copy_r.give(rc, given);
        } else if w.empty() && w.0 != 0 {
            empty_w.give(wc, given);
        }
        out.push((i, level));
    }
    out
}

/// Whether a refresh of `does` brings a host copy other than `shadow` up to
/// date in `[from, to)`.
fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh { shadow: s, from: a, to: b } => s != shadow && meet((a, b), (from, to)),
        _ => false,
    })
}

/// The host copy that holds `[from, to)` on the card once what `writers`
/// write is there: the one they all write it through, or without any the
/// one shaders would be given.
fn holder(writers: &[Writer], from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
    let mut found: Option<&Arc<Shadow>> = None;
    for w in writers.iter().filter(|w| meet((w.from, w.to), (from, to))) {
        match (&w.shadow, found) {
            (None, _) => return Err("a read-back or a value behind a flight is written there"),
            (Some(s), Some(f)) if !Arc::ptr_eq(s, f) => return Err("flights write it through two host copies"),
            (Some(s), _) => found = Some(s),
        }
    }
    let shadow = match found {
        Some(s) => s.clone(),
        None => crate::shadow::find(from as u64, (to - from) as u64).ok_or("no host copy of it")?,
    };
    let (start, len) = shadow.span();
    if shadow.in_place() || (from as u64) < start || to as u64 > start + len {
        return Err("no host copy holds all of it");
    }
    Ok(shadow)
}

/// What the steps of `runs` do, and which step each is (its list by address,
/// its place in it, and its index in `runs`). `written`: what flights may write.
fn does_of(written: &[(usize, usize)], runs: &[&HostList]) -> (Vec<Does>, Vec<(usize, usize)>, Vec<usize>) {
    let all: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
    let mut does = Vec::with_capacity(all);
    // Which step each is. One list's lock at a time: a submission may
    // name a list twice.
    let mut steps = Vec::with_capacity(all);
    let mut run_idx = Vec::with_capacity(all);
    for (r_i, list) in runs.iter().enumerate() {
        let ptr = std::ptr::from_ref::<HostList>(list) as usize;
        for (i, step) in list.deferred().copies.iter().enumerate() {
            does.push(match step {
                &Step::Copy(dst, src, len) => Does::Copy {
                    dst,
                    src,
                    len,
                    asked: copy_blocked(written, dst, src, len).is_some(),
                },
                Step::Fill(_, src, len, to, declared) => Does::Fill {
                    src: *src,
                    len: *len,
                    asked: read_blocked(written, *src, *len, *declared),
                    to: to.is_some(),
                },
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    Does::Read {
                        from: at,
                        to: at + len,
                        asked: touches(written, at, at + len),
                    }
                }
                &Step::Plane((at, len), _) => Does::Read {
                    from: at,
                    to: at.saturating_add(len),
                    asked: touches(written, at, at.saturating_add(len)),
                },
                &Step::Host(_, (from, to)) if from < to => Does::Read { from, to, asked: false },
                Step::Refresh(shadow, at, len) => Does::Refresh {
                    shadow: Arc::as_ptr(shadow) as usize,
                    from: *at,
                    to: *at + *len,
                },
                Step::Run(_) => Does::Run,
                Step::Placed(p) => Does::Placed { dst: p.dst, src: p.src, len: p.len },
                Step::GpuWrite(..) | Step::Host(..) => continue,
            });
            steps.push((ptr, i));
            run_idx.push(r_i);
        }
    }
    (does, steps, run_idx)
}

/// With flights in the air: before which of `runs` the submission is cut so
/// that what reads or writes the bytes of a copy at its place in an earlier
/// list ([`BEHIND_PLACED`]) is done on the card in front of a submission of
/// its own, behind that copy.
pub(super) fn cut_for(runs: &[&HostList]) -> Option<usize> {
    if stage() == 0 || !relay_exact() || !placed_order() || runs.len() < 2 {
        return None;
    }
    // (Most submissions have none.)
    let first = runs.iter().position(|l| l.deferred().copies.iter().any(|s| matches!(s, Step::Placed(_))))?;
    if first + 1 == runs.len() {
        return None;
    }
    let written = line().written.clone();
    blocked_by(&written, runs, false)?;
    let (does, steps, _) = does_of(&written, runs);
    let mut behind = None;
    if plan(&does, stage(), true, &mut behind) != Err(BEHIND_PLACED) {
        return None;
    }
    let (placed, reader) = behind?;
    let place = |i: usize| runs.iter().position(|l| std::ptr::from_ref::<HostList>(l) as usize == steps[i].0);
    let cut = place(placed)? + 1;
    (place(reader)? >= cut).then_some(cut)
}

/// Whether every page of `[from, to)` can be read (through the kernel:
/// asking Windows walks the page tables, milliseconds in the title's heap).
/// `known`: pages that could be, of the same submission: its fills' places
/// lie eight to a page, and each was read whole to find out.
fn mapped(from: usize, to: usize, known: &mut HashMap<usize, ()>) -> bool {
    const PAGE: usize = 4096;
    (from / PAGE..to.div_ceil(PAGE)).all(|page| {
        known.contains_key(&page) || {
            let there = read_into((page * PAGE).max(from) as *const u8, &mut [0]);
            if there {
                known.insert(page, ());
            }
            there
        }
    })
}

/// A table by addresses and numbers of ours.
type HashMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<AddressHash>>;

/// Where the bytes of the fill that is `step` (its list by address, its place
/// in it) go.
fn fill_to(runs: &[&HostList], step: (usize, usize)) -> Option<FillTo> {
    let list = runs.iter().find(|l| std::ptr::from_ref::<HostList>(l) as usize == step.0)?;
    match list.deferred().copies.get(step.1)? {
        Step::Fill(_, _, _, to, _) => to.clone(),
        _ => None,
    }
}

/// The chosen steps are in submission order, so each run's fill targets can
/// be read under one deferred lock, including when a list is submitted twice.
fn chosen_fill_targets<T>(
    chosen: &[(usize, u32)],
    run_idx: &[usize],
    does: &[Does],
    mut targets: impl FnMut(usize, &[(usize, u32)], &mut Vec<Option<T>>),
) -> Vec<Option<T>> {
    let mut out = Vec::with_capacity(chosen.len());
    for group in chosen.chunk_by(|a, b| run_idx[a.0] == run_idx[b.0]) {
        if group.iter().any(|&(i, _)| matches!(does[i], Does::Fill { .. })) {
            targets(run_idx[group[0].0], group, &mut out);
        } else {
            out.resize_with(out.len() + group.len(), || None);
        }
    }
    out
}

/// A step done on the card.
struct Op {
    from: (Arc<Shadow>, usize),
    len: usize,
    /// Its place in the buffer between.
    at: u64,
    level: u32,
    /// First operation to read this scratch range at this level.
    read_once: bool,
    to: To,
}

enum To {
    /// A host copy, and the title address.
    Copy(Arc<Shadow>, usize),
    /// A descriptor slot (title heap, slot).
    Slot(usize, u32),
    /// A buffer's beginning.
    Buffer(ID3D12Resource),
}

/// Records a level of what [`stage`] describes into `list` (open): `reads`
/// are copied into `between` (source, offset in it, offset in `between`,
/// bytes), then `writes` out of it (destination, offset in it, offset in
/// `between`, bytes). `between` is left readable as constants (and must be
/// so, unless this is the `first` level), the others in the common state,
/// as the submission's lists expect them.
fn record(
    first: bool,
    list: &ID3D12GraphicsCommandList,
    between: &ID3D12Resource,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    // Every range is checked against its buffer and the staging buffer before
    // it is recorded so out-of-range copies are dropped instead of faulting.
    // Cache `GetDesc().Width` per unique buffer pointer to avoid thousands of
    // redundant D3D12 COM virtual calls per frame.
    let mut widths: Vec<(*mut std::ffi::c_void, u64)> = Vec::new();
    let mut fits = |&&(buffer, offset, at, len): &&(&ID3D12Resource, u64, u64, u64)| {
        let raw = buffer.as_raw();
        let width = match widths.iter().find(|&&(p, _)| p == raw) {
            Some(&(_, w)) => w,
            None => {
                // SAFETY: a plain query of a live buffer.
                let w = unsafe { buffer.GetDesc() }.Width;
                widths.push((raw, w));
                w
            }
        };
        let ok = len != 0
            && offset.checked_add(len).is_some_and(|end| end <= width)
            && at.checked_add(len).is_some_and(|end| end <= BETWEEN);
        if !ok {
            static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 16 || n.is_power_of_two() {
                tracing::warn!(
                    offset,
                    at,
                    len,
                    width,
                    skipped = n + 1,
                    "card step: a copy out of its buffer's range left out"
                );
            }
        }
        ok
    };
    let reads: Vec<_> = reads.iter().filter(|x| fits(x)).copied().collect();
    let writes: Vec<_> = writes.iter().filter(|x| fits(x)).copied().collect();
    let (reads, writes) = (&reads[..], &writes[..]);
    let common = D3D12_RESOURCE_STATE_COMMON;
    let (source, dest) = (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    let mut sources: Vec<&ID3D12Resource> = Vec::new();
    let mut dests: Vec<&ID3D12Resource> = Vec::new();
    for (all, list) in [(reads, &mut sources), (writes, &mut dests)] {
        for &(buffer, ..) in all {
            if !list.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                list.push(buffer);
            }
        }
    }
    let both = |b: &ID3D12Resource| dests.iter().any(|d| d.as_raw() == b.as_raw());
    let constants = source | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    let mut barriers = vec![transition(between, dest, constants)];
    barriers.extend(sources.iter().map(|b| transition(b, source, if both(b) { dest } else { common })));
    let done: Vec<D3D12_RESOURCE_BARRIER> = dests.iter().map(|b| transition(b, dest, common)).collect();
    // SAFETY: an open list; live buffers, and the callers' ranges lie in
    // them. The buffers start in the common state (the list is the first of
    // its call) and are promoted by their first use.
    unsafe {
        if first {
            // What earlier lists' shaders wrote, first.
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
        } else {
            list.ResourceBarrier(&[transition(between, constants, dest)]);
        }
        for &(buffer, offset, at, len) in reads {
            list.CopyBufferRegion(between, at, buffer, offset, len);
        }
        list.ResourceBarrier(&barriers);
        for &(buffer, offset, at, len) in writes {
            list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        if !done.is_empty() {
            list.ResourceBarrier(&done);
        }
    }
}

/// The list in front of a submission's, and its buffer ([`BETWEEN`] bytes).
struct Own {
    list: HostList,
    between: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded, and the list is touched by one
// thread at a time (the submitting one until it is sent, then the one that
// lands it, then nobody until it is taken out of `POOL`).
unsafe impl Send for Own {}

/// Those that have landed: closed, their steps dropped.
static POOL: Mutex<Vec<Own>> = Mutex::new(Vec::new());
const POOL_MOST: usize = 16;

pub(super) fn trim() {
    let dropped: Vec<Own> = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let n = pool.len().saturating_sub(2);
        pool.drain(..n).collect()
    };
    drop(dropped);
}

/// Since the last frame-rate line: fills and copies done on the card, their
/// bytes, submissions that waited instead, refused by a check, and fills that read where a
/// copy at its place ahead of them takes its bytes from ([`read_behind_placed`]).
/// Diagnostic sub-split for `planning steps done on the card` (`VICTORY_SUBMIT_SPLIT=1`):
/// `[does+plan, holder+mapped, record, slots]` in nanoseconds.
static STEP_SPLIT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

static DONE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// What [`Host::card_steps`] took off a submission: the list that does it,
/// for the submission to run first, and the steps the CPU leaves out (their
/// list by address, their place in it).
pub(super) struct Taken {
    own: Own,
    steps: std::collections::HashSet<(usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    copied: Vec<(Arc<Shadow>, usize, usize)>,
    /// What the submission waits for before it is prepared ([`wait_for_placed`]; empty unless
    /// `VICTORY_PLACED_WAIT=1`).
    placed_wait: Vec<(usize, usize)>,
}

impl Taken {
    pub(super) fn list(&self) -> &HostList {
        &self.own.list
    }

    pub(super) fn placed_wait(&self) -> &[(usize, usize)] {
        &self.placed_wait
    }

    /// Whether step `i` of `list` is done by this.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        self.steps.contains(&(std::ptr::from_ref(list) as usize, i))
    }

    fn copied(&self) -> impl Iterator<Item = Writer> {
        self.copied.iter().map(|(shadow, from, to)| Writer {
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
        })
    }

    /// The submission has run and landed: the list and its buffer are free.
    pub(super) fn landed(self) {
        // The host copies its steps held go; its commands stay until the
        // next use resets it.
        drop(std::mem::take(&mut *self.own.list.deferred()));
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < POOL_MOST {
            pool.push(self.own);
        } else {
            drop(pool);
            drop(self.own);
        }
    }
}

impl Host {
    /// With flights in the air: if what keeps `runs` from being prepared
    /// now is reads of title memory that can all be done on the card
    /// ([`stage`]), the list that does them. `None` if nothing is in the
    /// way or the old wait is due. Under the submission lock.
    pub(super) fn card_steps(&self, runs: &[&HostList]) -> Option<Taken> {
        if stage() == 0 || !relay_exact() {
            return None;
        }
        let (written, copies) = {
            let line = line();
            if line.written.is_empty() {
                return None;
            }
            (line.written.clone(), copies(&line))
        };
        blocked_by(&written, runs, false)?;
        let taken = if copied_read(&copies, runs) {
            Err("a copy done on the card is read through another host copy")
        } else {
            self.take_steps(&written, runs)
        };
        match taken {
            Ok(taken) => taken,
            Err(why) => {
                DONE[3].fetch_add(1, Ordering::Relaxed);
                count_refusal(why);
                #[cfg(feature = "diagnostics")]
                refused(why);
                let _ = why;
                None
            }
        }
    }

    fn take_steps(&self, written: &[(usize, usize)], runs: &[&HostList]) -> Result<Option<Taken>, &'static str> {
        let split = submit_split_on();
        let t0 = split.then(std::time::Instant::now);
        let mut spent = crate::timeline::span("steps on the card: chosen");
        let (mut does, steps, run_idx) = does_of(written, runs);
        let mode = placed_wait();
        let mut placed_wait = Vec::new();
        if mode != PlacedWait::Off {
            for list in runs {
                for step in &list.deferred().copies {
                    if let Step::Placed(p) = step
                        && matches!(p.waits(written), super::place::Waits::Yes)
                    {
                        if mode == PlacedWait::Refuse {
                            return Err(PLACED_SOURCE);
                        }
                        placed_wait.extend([(p.src, p.src + p.len), (p.dst, p.dst + p.len)]);
                    }
                }
            }
        }
        let by_source = placed_reads() && read_behind_placed(&mut does, written) > 0;
        if mode == PlacedWait::Off {
            if by_source && placed_read_on_cpu(&does, written) {
                return Err(PLACED_READER);
            }
        } else {
            let read = placed_read_ranges(&does, written);
            if !read.is_empty() && mode == PlacedWait::Refuse {
                return Err(PLACED_READER);
            }
            placed_wait.extend(read);
        }
        let chosen = plan(&does, stage(), placed_order() || by_source, &mut None)?;
        if chosen.is_empty() {
            return Ok(None);
        }
        let t1 = t0.map(|t| {
            STEP_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            std::time::Instant::now()
        });
        spent.next("steps on the card: what holds their bytes");
        let mut writers = {
            let line = line();
            let mut all = writers(&line.line);
            all.extend(line.landing.iter().map(|w| Writer {
                shadow: w.shadow.clone(),
                ..*w
            }));
            all
        };
        let reuse = super::upcheck::reuse_card_recording();
        let mut fill_targets = reuse.then(|| chosen_fill_targets(&chosen, &run_idx, &does, |run, group, out| {
            let deferred = runs[run].deferred();
            out.extend(group.iter().map(|&(i, _)| match deferred.copies.get(steps[i].1) {
                Some(Step::Fill(_, _, _, to, _)) => to.clone(),
                _ => None,
            }));
        }));
        let mut ops: Vec<Op> = Vec::with_capacity(chosen.len());
        // The places read (host copy, address, bytes, level): where in the
        // buffer between their bytes are.
        let mut places: HashMap<(usize, usize, usize, u32), (u64, bool)> = HashMap::default();
        // Some 2,800 fills a frame, of a few hundred places: what holds each
        // is looked for once, as long as no copy is added to the writers.
        let mut held: HashMap<(usize, usize), Arc<Shadow>> = HashMap::default();
        let mut room = HashMap::default();
        let mut end = 0u64;
        for (choice, &(i, level)) in chosen.iter().enumerate() {
            let Some(((src, _), (dst, _))) = reads_writes(&does[i]) else {
                continue;
            };
            let (Does::Copy { len, .. } | Does::Fill { len, .. }) = does[i] else {
                continue;
            };
            if len == 0 {
                return Err("nothing to read");
            }
            let from = match held.get(&(src, len)) {
                Some(from) => from.clone(),
                None => {
                    let from = holder(&writers, src, src + len)?;
                    held.insert((src, len), from.clone());
                    from
                }
            };
            let place = (Arc::as_ptr(&from) as usize, src, len, level);
            let (at, read) = match places.entry(place) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    if end + len as u64 > BETWEEN {
                        return Err("too much at once");
                    }
                    if !mapped(src, src + len, &mut room) {
                        return Err("not all of what it reads is mapped");
                    }
                    let at = end;
                    end = (end + len as u64).next_multiple_of(256);
                    entry.insert((at, false))
                }
            };
            let to = match does[i] {
                Does::Copy { .. } => {
                    let to = holder(&writers, dst, dst + len)?;
                    if elsewhere(&does, Arc::as_ptr(&to) as usize, dst, dst + len) {
                        return Err("another host copy of what it writes is read");
                    }
                    if !mapped(dst, dst + len, &mut room) {
                        return Err("not all of what it writes is mapped");
                    }
                    // What the steps behind it read of it is in that host
                    // copy, or nowhere.
                    writers.push(Writer {
                        shadow: Some(to.clone()),
                        from: dst,
                        to: dst + len,
                        copy: true,
                    });
                    held.clear();
                    To::Copy(to, dst)
                }
                _ => {
                    let ft = if let Some(targets) = fill_targets.as_mut() {
                        targets[choice].take()
                    } else if submit_fast() {
                        match runs[run_idx[i]].deferred().copies.get(steps[i].1) {
                            Some(Step::Fill(_, _, _, to, _)) => to.clone(),
                            _ => None,
                        }
                    } else {
                        fill_to(runs, steps[i])
                    };
                    match ft {
                        Some(FillTo::Slot(heap, index)) => To::Slot(heap, index),
                        Some(FillTo::Buffer(buffer)) => To::Buffer(buffer),
                        None => continue,
                    }
                }
            };
            ops.push(Op {
                from: (from, src),
                len,
                at: *at,
                level,
                read_once: reuse && !std::mem::replace(read, true),
                to,
            });
        }
        let t2 = t1.map(|t| {
            STEP_SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            std::time::Instant::now()
        });
        spent.next("steps on the card: the list");
        let Some(own) = self.own_list() else {
            return Err("no host list or buffer for it");
        };
        // First every refresh, then the writes: the bytes compared with are
        // the title's. (One step for each host copy, over all that is read of
        // it: a flush brings a copy up to date from the first range asked for
        // to the last, whatever the steps.)
        let mut spans: ByCopy<(Arc<Shadow>, usize, usize)> = ByCopy::default();
        for op in &ops {
            let to = match &op.to {
                To::Copy(to, dst) => Some((to, *dst)),
                _ => None,
            };
            for (shadow, at) in std::iter::once((&op.from.0, op.from.1)).chain(to) {
                let span = spans.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| (shadow.clone(), at, at + op.len));
                (span.1, span.2) = (span.1.min(at), span.2.max(at + op.len));
            }
        }
        for (shadow, from, to) in spans.into_values() {
            shadow.refresh(&own.list, from as u64, (to - from) as u64);
        }
        let mut copied = Vec::new();
        for op in &ops {
            if let To::Copy(to, dst) = &op.to {
                to.gpu_writes(&own.list, *dst as u64, op.len as u64);
                copied.push((to.clone(), *dst, *dst + op.len));
            }
        }
        #[cfg(feature = "diagnostics")]
        own.list.note_op(|| format!("{} copies of title memory done on the card, {end} bytes (VICTORY_CARD_STEPS)", ops.len()));
        let levels = ops.iter().map(|op| op.level).max().unwrap_or(0);
        for level in 0..=levels {
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            for op in ops.iter().filter(|op| op.level == level) {
                let len = op.len as u64;
                // (Each place once.)
                let read_once = if reuse {
                    op.read_once
                } else {
                    places.remove(&(Arc::as_ptr(&op.from.0) as usize, op.from.1, op.len, level)).is_some()
                };
                if read_once {
                    reads.push((&op.from.0.buffer, op.from.0.offset(op.from.1 as u64), op.at, len));
                }
                match &op.to {
                    To::Copy(to, dst) => writes.push((&to.buffer, to.offset(*dst as u64), op.at, len)),
                    To::Buffer(buffer) => writes.push((buffer, 0, op.at, len)),
                    To::Slot(..) => {}
                }
            }
            record(level == 0, &own.list.list, &own.between, &reads, &writes);
        }
        own.list.close();
        // SAFETY: a live buffer.
        let gpu = unsafe { own.between.GetGPUVirtualAddress() };
        let t3 = t2.map(|t| {
            STEP_SPLIT[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            std::time::Instant::now()
        });
        spent.next("steps on the card: the slots");
        // (11,000 slots a frame in a street, two descriptors each: on
        // several threads, a slot always on the same one, in the steps'
        // order.)
        let parts = if submit_fast() {
            if ops.len() < 64 { 1 } else if ops.len() < 256 { 4 } else { 8 }
        } else if ops.len() < 256 {
            1
        } else {
            8
        };
        crate::land::each_under(parts, &|part| {
            // (A heap that is gone: nothing can read the slot.)
            crate::descriptor::constant_slots(
                &own.between,
                ops.iter().filter_map(|op| match &op.to {
                    To::Slot(heap, index) if *index as usize / 4 % parts == part => Some((*heap, *index, gpu + op.at, op.len as u32)),
                    _ => None,
                }),
            );
        });
        if let Some(t) = t3 {
            STEP_SPLIT[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let copies = ops.iter().filter(|op| matches!(op.to, To::Copy(..))).count();
        DONE[0].fetch_add((ops.len() - copies) as u64, Ordering::Relaxed);
        DONE[1].fetch_add(copies as u64, Ordering::Relaxed);
        DONE[2].fetch_add(ops.iter().map(|op| op.len as u64).sum(), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        noted(&ops);
        spent.end();
        Ok(Some(Taken {
            own,
            steps: chosen.iter().map(|&(i, _)| steps[i]).collect(),
            copied,
            placed_wait,
        }))
    }

    /// A list of ours open for recording, and its buffer.
    fn own_list(&self) -> Option<Own> {
        let pooled = POOL.lock().unwrap_or_else(|e| e.into_inner()).pop();
        if let Some(own) = pooled {
            own.list.reset();
            return Some(own);
        }
        let between = self.uav_buffer(BETWEEN)?;
        name(&between, || "copies of title memory on the card".into());
        let list = self.new_list().ok()?;
        Some(Own { list, between })
    }
}

/// Diagnostics: the copies and fills done on the card since the last
/// frame-rate line, by bytes, host copy read and host copy written (start
/// and length; zeros for a fill): how many, and the last title addresses.
#[cfg(feature = "diagnostics")]
type Noted = std::collections::HashMap<(usize, (u64, u64), (u64, u64)), (u64, usize, usize)>;
#[cfg(feature = "diagnostics")]
static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn noted(ops: &[Op]) {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Default::default);
    for op in ops {
        let (to, dst) = match &op.to {
            To::Copy(to, dst) => (to.span(), *dst),
            To::Slot(..) | To::Buffer(_) => ((0, 0), 0),
        };
        let e = noted.entry((op.len, op.from.0.span(), to)).or_default();
        *e = (e.0 + 1, op.from.1, dst);
    }
}

/// Why submissions were refused since the last line, and how often (few a frame: a list is enough).
static REFUSALS: std::sync::Mutex<Vec<(&'static str, u32)>> = std::sync::Mutex::new(Vec::new());

fn count_refusal(why: &'static str) {
    let mut all = REFUSALS.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|(w, _)| std::ptr::eq(*w, why)) {
        Some((_, n)) => *n += 1,
        None => all.push((why, 1)),
    }
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    if stage() == 0 {
        return;
    }
    let refusals = std::mem::take(&mut *REFUSALS.lock().unwrap_or_else(|e| e.into_inner()));
    if !refusals.is_empty() {
        let all: Vec<String> = refusals.iter().map(|(why, n)| format!("{:.2} {why}", f64::from(*n) / frames)).collect();
        tracing::info!("submissions refused for the card's steps, per frame: {}", all.join("; "));
    }
    let d: Vec<f64> = DONE.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "steps done on the card instead of waiting for flights, per frame (VICTORY_CARD_STEPS={}): {:.2} fills, {:.2} buffer \
         copies, {:.1} KB; {:.2} submissions refused and waited; {:.2} fills read where a copy at its place takes its bytes \
         from (VICTORY_PLACED_READS)",
        stage(),
        d[0],
        d[1],
        d[2] / 1024.0,
        d[3],
        d[4],
    );
    if submit_split_on() {
        let s: [f64; 4] = std::array::from_fn(|i| STEP_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
        tracing::info!(
            "card_steps sub-split per frame (VICTORY_SUBMIT_SPLIT=1): plan {:.2} ms, holder+map {:.2} ms, record {:.2} ms, slots {:.2} ms",
            s[0], s[1], s[2], s[3]
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let noted = NOTED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut noted: Vec<_> = noted.into_iter().collect();
        noted.sort_unstable_by_key(|(_, e)| std::cmp::Reverse(e.0));
        for ((len, from, to), (n, src, dst)) in noted.into_iter().take(5) {
            let n = n as f64 / frames;
            if to.1 == 0 {
                tracing::info!("done on the card, per frame: {n:.2} fills of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x})", from.0, from.1);
            } else {
                tracing::info!(
                    "done on the card, per frame: {n:.2} copies of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x}) \
                     to that of {:#x}+{:#x} (last {dst:#x})",
                    from.0,
                    from.1,
                    to.0,
                    to.1
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
        Does::Copy { dst, src, len, asked }
    }

    fn fill(src: usize, len: usize, asked: bool) -> Does {
        Does::Fill { src, len, asked, to: true }
    }

    fn stuck(src: usize, len: usize) -> Does {
        Does::Fill { src, len, asked: false, to: false }
    }

    /// What is done on the card, as (place, level), in stage 2.
    fn planned(does: &[Does]) -> Vec<(usize, u32)> {
        plan(does, 2, true, &mut None).unwrap()
    }

    #[test]
    fn performance_disjoint_placed_fills_match_general_plan() {
        let placed = Does::Placed { dst: 200, src: 300, len: 10 };
        let adjoining = Does::Placed { dst: 210, src: 400, len: 10 };
        for src in 176..225 {
            for len in [1, 4, 11, 20] {
                let does = [
                    fill(src, len, true), placed, fill(800, 16, false), adjoining, fill(500, 16, true),
                ];
                let fast = independent_fills(&does, true);
                if src < 220 && 200 < src + len {
                    assert!(fast.is_none(), "overlap must use the general plan: {does:?}");
                } else {
                    for by_order in [false, true] {
                        let mut split = None;
                        assert_eq!(fast, plan_dependencies(&does, 2, by_order, &mut split).ok(), "{does:?}");
                        assert_eq!(split, None);
                    }
                }
            }
        }
        assert!(independent_fills(&[placed], false).is_none());
        assert!(independent_fills(&[placed, copy(800, 900, 8, false)], true).is_none());
        assert!(independent_fills(&[placed, Does::Read { from: 8, to: 16, asked: true }], true).is_none());
        assert!(independent_fills(&[placed, Does::Run], true).is_none());
        assert!(independent_fills(&vec![fill(0, 16, true); MOST + 1], true).is_none());
    }

    #[test]
    fn submit_card_watch_reads_fill_targets_once_per_run_in_step_order() {
        let does = [
            copy(800, 100, 64, true),
            fill(100, 64, true),
            fill(100, 64, true),
            fill(100, 64, true),
            copy(900, 100, 64, true),
            fill(100, 64, true),
        ];
        let runs = [0, 1, 1, 2, 2, 2];
        let chosen = [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 0)];
        let mut looked = Vec::new();
        let targets = chosen_fill_targets(&chosen, &runs, &does, |run, group, out| {
            looked.push(run);
            out.extend(group.iter().map(|&(i, _)| matches!(does[i], Does::Fill { .. }).then_some(i)));
        });
        assert_eq!(looked, [1, 2]);
        assert_eq!(targets, [None, Some(1), Some(2), Some(3), None, Some(5)]);
    }

    /// Only what is asked for is taken, all of it, and a step that stands
    /// in none of their ways stays where it is.
    #[test]
    fn steps_apart_from_one_another_are_taken() {
        let does = [
            copy(1000, 5000, 100, false),
            fill(2000, 64, true),
            Does::Refresh { shadow: 1, from: 0, to: 9000 },
            copy(3000, 6000, 100, true),
            fill(1000, 64, false),
            Does::Read { from: 3100, to: 4000, asked: false },
            stuck(3100, 5),
        ];
        assert_eq!(planned(&does), [(1, 0), (3, 0)]);
        // Two fills of the same bytes.
        assert_eq!(plan(&[fill(0, 64, true), fill(32, 64, true)], 1, true, &mut None), Ok(vec![(0, 0), (1, 0)]));
        assert_eq!(plan(&[fill(0, 64, false)], 1, true, &mut None), Ok(vec![]));
        // Ends that touch are apart.
        let does = [
            copy(1000, 5000, 100, true),
            copy(900, 9000, 100, false),
            copy(1100, 9000, 5, false),
            copy(4900, 9000, 100, false),
        ];
        assert_eq!(planned(&does), [(0, 0)]);
    }

    /// What depends on a taken step, or it on it, is taken too, on the level
    /// the order of the steps asks for.
    #[test]
    fn steps_that_depend_on_one_another_are_taken_in_order() {
        let taken = copy(1000, 5000, 100, true);
        // Reads what it writes, behind and ahead of it.
        assert_eq!(planned(&[taken, fill(1099, 64, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[fill(1099, 64, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(7000, 1050, 10, false)]), [(0, 0), (1, 1)]);
        // Writes what it reads, and what it writes.
        assert_eq!(planned(&[copy(5099, 9000, 1, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(5099, 9000, 1, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(999, 9000, 2, false)]), [(0, 0), (1, 1)]);
        // The same list twice.
        assert_eq!(planned(&[taken, taken]), [(0, 0), (1, 1)]);
        // A chain, with steps apart from it in between, and two fills of one
        // copy on one level.
        let does = [
            copy(8000, 7000, 50, false),
            taken,
            copy(2000, 1010, 20, false),
            fill(90_000, 10, false),
            fill(2000, 20, false),
            fill(2010, 20, true),
            copy(1000, 2005, 5, false),
            fill(1000, 100, false),
        ];
        assert_eq!(planned(&does), [(1, 0), (2, 1), (4, 2), (5, 2), (6, 2), (7, 3)]);
        // A fill is in nobody's way.
        assert_eq!(planned(&[taken, fill(5000, 100, false)]), [(0, 0)]);
        // A copy ahead that a taken one only shares its source with.
        assert_eq!(planned(&[copy(7000, 5000, 10, false), taken]), [(1, 0)]);
    }

    /// A copy at its place in a list is in the way of what reads or writes its
    /// bytes behind it, not of what did ahead of it.
    #[test]
    fn copies_at_their_place_stand_in_the_way_of_what_is_behind_them() {
        let placed = Does::Placed { dst: 2000, src: 3000, len: 64 };
        let behind = |does: &[Does]| {
            let mut found = None;
            let refused = plan(does, 2, true, &mut found);
            assert!(refused.is_ok() || found.is_some() && refused == Err(BEHIND_PLACED));
            assert_eq!(plan(does, 2, false, &mut None).is_err(), does.len() > 1 && !matches!(does, [_, Does::Fill { src: 5000, .. }]));
            found
        };
        assert_eq!(behind(&[fill(2032, 64, true), placed]), None);
        assert_eq!(behind(&[placed, fill(2032, 64, true)]), Some((0, 1)));
        assert_eq!(behind(&[placed, fill(5000, 64, true)]), None);
        assert_eq!(behind(&[fill(2000, 8, true), placed, fill(2000, 8, true)]), Some((1, 2)));
        // One that writes what it copies from, and one that writes over it.
        assert_eq!(behind(&[copy(3000, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(3000, 5000, 8, true)]), Some((0, 1)));
        assert_eq!(behind(&[copy(2060, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(2060, 5000, 8, true)]), Some((0, 1)));
    }

    /// Whatever the steps, done level by level (in a level every read
    /// before every write) they read and leave what they read and leave one
    /// after the other, the CPU's steps ahead of all of them.
    #[test]
    fn levels_do_what_the_order_does() {
        let mut seed = 12345u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (mut done, mut refused) = (0, 0);
        for _ in 0..4000 {
            let does: Vec<Does> = (0..2 + random(9))
                .map(|_| {
                    let (at, other, len) = (random(60) as usize, random(60) as usize, 1 + random(8) as usize);
                    let asked = random(4) == 0;
                    match random(8) {
                        0..4 => copy(at, other, len, asked),
                        4..6 => fill(at, len, asked),
                        6 => stuck(at, len),
                        _ => Does::Read { from: at, to: at + len, asked: false },
                    }
                })
                .collect();
            let Ok(chosen) = plan(&does, 2, true, &mut None) else {
                refused += 1;
                continue;
            };
            done += 1;
            let start: Vec<u32> = (0..80).collect();
            // One after the other: what each reads, and what is left.
            let mut memory = start.clone();
            let mut wanted = Vec::new();
            for d in &does {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                wanted.push(memory[from..to].to_vec());
                if let Does::Copy { dst, src, len, .. } = *d {
                    memory.copy_within(src..src + len, dst);
                }
            }
            // The CPU's, then the card's.
            let mut cpu = start.clone();
            let taken = |i: usize| chosen.iter().any(|c| c.0 == i);
            for (i, d) in does.iter().enumerate().filter(|&(i, _)| !taken(i)) {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                assert_eq!(cpu[from..to], wanted[i][..], "step {i} of {does:?}");
                if let Does::Copy { dst, src, len, .. } = *d {
                    cpu.copy_within(src..src + len, dst);
                }
            }
            let mut card = cpu.clone();
            for level in 0..=chosen.iter().map(|c| c.1).max().unwrap_or(0) {
                let of: Vec<usize> = chosen.iter().filter(|c| c.1 == level).map(|c| c.0).collect();
                let before = card.clone();
                for i in of {
                    let ((from, to), (dst, _)) = reads_writes(&does[i]).unwrap();
                    assert_eq!(before[from..to], wanted[i][..], "step {i} of {does:?}: {chosen:?}");
                    if matches!(does[i], Does::Copy { .. }) {
                        card[dst..dst + to - from].copy_from_slice(&before[from..to]);
                    }
                }
            }
            assert_eq!(card, memory, "{does:?}: {chosen:?}");
        }
        assert!(done > 500 && refused > 100, "{done} {refused}");
    }

    #[test]
    fn a_fill_behind_a_copy_at_its_place_reads_where_the_copy_does() {
        let fill = |src| Does::Fill { src, len: 0x100, asked: true, to: true };
        let mut does = vec![
            fill(0x1000),
            Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 },
            fill(0x1080),
            fill(0x1180),
        ];
        assert_eq!(read_behind_placed(&mut does, &[(0x1000, 0x1200)]), 1);
        assert!(matches!(does[0], Does::Fill { src: 0x1000, .. }));
        assert!(matches!(does[2], Does::Fill { src: 0x9080, .. }));
        assert!(matches!(does[3], Does::Fill { src: 0x1180, .. }));
        assert_eq!(plan(&does, 2, true, &mut None), Err(BEHIND_PLACED));
        does.pop();
        assert!(plan(&does, 2, true, &mut None).is_ok());
        let mut does = vec![
            Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 },
            Does::Copy { dst: 0x1040, src: 0x5000, len: 0x80, asked: false },
            fill(0x1080),
        ];
        assert_eq!(read_behind_placed(&mut does, &[(0x1000, 0x1200)]), 0);
        let mut does = vec![Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 }, Does::Fill { src: 0x1080, len: 0x100, asked: false, to: true }];
        assert_eq!(read_behind_placed(&mut does, &[(0x4000, 0x5000)]), 0);
        let mut does = vec![
            Does::Placed { dst: 0x9000, src: 0x7000, len: 0x200 },
            Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 },
            fill(0x1080),
        ];
        assert_eq!(read_behind_placed(&mut does, &[(0x1000, 0x1200)]), 1);
        assert!(matches!(does[2], Does::Fill { src: 0x7080, .. }));
    }

    /// What cannot be done on the card refuses the lot, where it stands in
    /// the way.
    #[test]
    fn steps_in_the_way_are_refused() {
        let taken = copy(1000, 5000, 100, true);
        assert!(plan(&[taken, Does::Run], 2, true, &mut None).is_err());
        // A texture that itself waits for flights; a fill that cannot be
        // taken but waits.
        assert!(plan(&[taken, Does::Read { from: 1, to: 2, asked: true }], 2, true, &mut None).is_err());
        assert!(plan(&[Does::Fill { src: 1, len: 1, asked: true, to: false }], 2, true, &mut None).is_err());
        // Reads on the CPU of what it writes: behind it, not ahead of it.
        for read in [Does::Read { from: 900, to: 1001, asked: false }, stuck(1050, 3)] {
            assert!(plan(&[taken, read], 2, true, &mut None).is_err(), "{read:?} behind");
            assert_eq!(planned(&[read, taken]), [(1, 0)], "{read:?} ahead");
        }
        // Also of what is taken along.
        assert!(plan(&[taken, copy(3000, 1000, 10, false), stuck(3005, 1)], 2, true, &mut None).is_err());
        // Into itself, and copies without stage 2.
        assert!(plan(&[copy(1000, 1050, 100, true)], 2, true, &mut None).is_err());
        assert!(plan(&[taken], 1, true, &mut None).is_err());
        assert!(plan(&[fill(1000, 4, true), copy(1000, 5000, 100, false)], 1, true, &mut None).is_err());
    }

    #[test]
    fn a_refresh_of_another_host_copy_is_seen() {
        let does = [Does::Refresh { shadow: 7, from: 100, to: 200 }];
        assert!(!elsewhere(&does, 7, 100, 200));
        assert!(elsewhere(&does, 8, 199, 300));
        assert!(!elsewhere(&does, 8, 200, 300));
    }

    /// A value written behind a flight, or a read-back, is in no host copy
    /// before it lands.
    #[test]
    fn what_no_host_copy_holds_is_refused() {
        let writers = [Writer { shadow: None, from: 100, to: 108, copy: false }];
        assert!(holder(&writers, 104, 120).is_err());
    }

    /// Reads are all before writes, between two buffers and within one, and
    /// the buffers are usable in the lists that follow in the same call.
    #[test]
    fn the_card_copies_what_is_recorded() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let (a, a_data) = host.shared_buffer(1 << 16).unwrap();
        let (b, b_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: mappings of 64 KiB.
        let (a_bytes, b_bytes) =
            unsafe { (std::slice::from_raw_parts_mut(a_data, 1 << 16), std::slice::from_raw_parts_mut(b_data, 1 << 16)) };
        for (i, (x, y)) in a_bytes.iter_mut().zip(b_bytes.iter_mut()).enumerate() {
            (*x, *y) = (i as u8 ^ (i >> 8) as u8, 0xee);
        }
        let was = a_bytes.to_vec();
        let own = host.own_list().unwrap();
        // Within `a` (there and back), from `a` to `b`, and a read alone.
        record(
            true,
            &own.list.list,
            &own.between,
            &[(&a, 33, 0, 100), (&a, 2000, 256, 100), (&a, 5001, 512, 7), (&a, 9, 1024, 4)],
            &[(&a, 2000, 0, 100), (&a, 33, 256, 100), (&b, 77, 512, 7)],
        );
        // A level behind it, of what it wrote.
        record(false, &own.list.list, &own.between, &[(&b, 77, 2048, 7)], &[(&b, 1077, 2048, 7)]);
        own.list.close();
        // A list behind it that uses the buffers in other ways.
        let next = host.new_list().unwrap();
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: an open list; live buffers.
        unsafe {
            next.list.CopyBufferRegion(&out, 0, &own.between, 1024, 4);
            next.list.CopyBufferRegion(&b, 4096, &a, 33, 100);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        // With the debug layer (`VICTORY_D3D12_DEBUG=1`, diagnostics).
        assert_eq!(host.log_messages(), None);
        assert_eq!(a_bytes[2000..2100], was[33..133]);
        assert_eq!(a_bytes[33..133], was[2000..2100]);
        assert_eq!(b_bytes[77..84], was[5001..5008]);
        assert_eq!(b_bytes[1077..1084], was[5001..5008]);
        assert_eq!(b_bytes[4096..4196], was[2000..2100]);
        // SAFETY: a mapping of 64 KiB.
        assert_eq!(unsafe { std::slice::from_raw_parts(out_data, 4) }, &was[9..13]);
        assert!(b_bytes[..77].iter().all(|&x| x == 0xee));
        a_bytes[2000..2100].copy_from_slice(&was[2000..2100]);
        a_bytes[33..133].copy_from_slice(&was[33..133]);
        assert_eq!(a_bytes, &was[..]);
        // As the landing does: its next use records anew.
        POOL.lock().unwrap().push(own);
        let own = host.own_list().unwrap();
        own.list.close();
    }

    /// The whole way, in a process of its own with the relay on:
    /// `VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 cargo test -p victory-gpu --lib
    /// card_steps -- --ignored --test-threads=1`. A flight's list writes
    /// part of what the next submission's copy reads, the title wrote the
    /// rest; the copy is done on the card behind the flight, and a second
    /// one reads what the first wrote. Title memory ends as on the CPU.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 and a process of its own"]
    fn a_copy_behind_a_flight_reads_what_the_flight_wrote() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 4 << 20;
        // Without it (`TEST_UNWATCHED=1`) the title's bytes cannot be put in
        // under a flight's writes: the flights that declared them are waited
        // for.
        let write_watch = if std::env::var_os("TEST_UNWATCHED").is_some() { 0 } else { 0x20_0000 };
        let Some(host) = host() else {
            return;
        };
        assert!(relay_exact() && stage() == 2, "set VICTORY_RELAY=2 VICTORY_CARD_STEPS=2");
        // Two title buffers: in the first a copy within it, from it into the
        // second, and back.
        let (title, start) = {
            // SAFETY: memory of our own, never freed.
            let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | write_watch, PAGE_READWRITE) }.cast::<u8>();
            assert!(!base.is_null());
            // SAFETY: `LEN` bytes just committed.
            (unsafe { std::slice::from_raw_parts_mut(base, LEN) }, base as usize)
        };
        const HALF: usize = LEN / 2;
        crate::shadow::register(0x1111, start as u64, HALF as u64);
        crate::shadow::register(0x2222, (start + HALF) as u64, HALF as u64);
        let first = crate::shadow::find(start as u64, 64).unwrap();
        let (slow_from, slow_to) = (host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap());
        let before = DONE[1].load(Ordering::Relaxed);
        let mut lists = Vec::new();
        for round in 0..8usize {
            // The title writes; then a "shader" of a flight writes 300 bytes
            // of what the copy reads, behind some work.
            let seed = |i: usize| (i * 7 + round * 13 + i / 251) as u8;
            for (i, b) in title[4000..6000].iter_mut().enumerate() {
                *b = seed(i);
            }
            let (upload, data) = host.upload_buffer(4096).unwrap();
            for i in 0..300 {
                // SAFETY: inside the mapping.
                unsafe { data.add(i).write(0x80 | (round * 31 + i) as u8) };
            }
            let a = host.new_list().unwrap();
            first.refresh(&a, start as u64, HALF as u64);
            first.gpu_writes(&a, start as u64, HALF as u64);
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..24 {
                    a.list.CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
                }
                a.list.CopyBufferRegion(&first.buffer, 4500, &upload, 0, 300);
                a.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            a.close();
            host.execute_own(&a);
            // With the flight in the air, beside what it writes.
            for (i, b) in title[5300..5400].iter_mut().enumerate() {
                *b = seed(1300 + i) ^ 0x5c;
            }
            // Thousands of runs of bytes of its own.
            for b in title[1_700_000..1_708_000].iter_mut().step_by(2) {
                *b = 1 + round as u8;
            }
            // Into the second buffer, and within the first.
            let b = host.new_list().unwrap();
            b.defer_copy((start + HALF + 100) as *mut u8, (start + 4001) as *const u8, 1500);
            b.defer_copy((start + 900_001) as *mut u8, (start + 4400) as *const u8, 777);
            b.defer_copy((start + HALF + 10_000) as *mut u8, (start + 1_700_000) as *const u8, 8000);
            // What depends on them: a copy of the first copy, upload memory
            // filled from that, and the first one's bytes copied over.
            b.defer_copy((start + 1_500_000) as *mut u8, (start + HALF + 600) as *const u8, 700);
            let (staging, staged) = b.upload(host, 4096).unwrap();
            b.defer_fill_buffer(&staging, staged, (start + 1_500_100) as *const u8, 500);
            b.defer_copy((start + HALF + 300) as *mut u8, (start + 8000) as *const u8, 64);
            b.close();
            host.execute_own(&b);
            // What the first wrote, read by the next submission.
            let c = host.new_list().unwrap();
            c.defer_copy((start + 1_200_000) as *mut u8, (start + HALF + 100) as *const u8, 1500);
            c.close();
            let number = host.execute_own(&c);
            settle_now(WHY_SYNC);
            assert!(FINISHED.load(Ordering::Acquire) >= number);
            let wanted: Vec<u8> = (0..2000)
                .map(|i| match i {
                    500..800 => 0x80 | (round * 31 + i - 500) as u8,
                    1300..1400 => seed(i) ^ 0x5c,
                    _ => seed(i),
                })
                .collect();
            assert!(title[4000..6000] == wanted[..], "what the flight wrote, round {round}");
            // (The copy over the first one's bytes came last.)
            let mut over = wanted[1..1501].to_vec();
            over[200..264].fill(0);
            assert!(title[HALF + 100..HALF + 1600] == over[..], "the copy to the other buffer, round {round}");
            assert!(title[1_500_000..1_500_700] == wanted[501..1201], "the copy behind a copy, round {round}");
            // SAFETY: the mapping, which the flight wrote and has landed.
            let staged = unsafe { std::slice::from_raw_parts(staged, 500) };
            assert!(staged == &wanted[601..1101], "the fill behind it, round {round}");
            assert!(title[900_001..900_778] == wanted[400..1177], "the copy within the buffer, round {round}");
            assert!(title[1_200_000..1_201_500] == over[..], "the copy of the copy, round {round}");
            assert!(title[HALF..HALF + 100].iter().all(|&x| x == 0));
            assert!(title[HALF + 1600..HALF + 10_000].iter().all(|&x| x == 0));
            assert!(title[HALF + 18_000..].iter().all(|&x| x == 0));
            let runs = &title[HALF + 10_000..HALF + 18_000];
            assert!(runs.chunks(2).all(|b| b == [1 + round as u8, 0]), "the runs, round {round}");
            a.keep(&upload);
            lists.extend([a, b, c]);
        }
        assert_eq!(host.log_messages(), None);
        let done = DONE[1].load(Ordering::Relaxed) - before;
        eprintln!("{done} of 48 copies were done on the card, {} submissions waited", DONE[3].load(Ordering::Relaxed));
        eprintln!("settles for title memory under shader writes: {}", LATE_STATS[WHY_STALE].load(Ordering::Relaxed));
        assert!(done >= 20, "only {done} copies were done on the card");
    }
}

#[cfg(test)]
mod placed_wait_tests {
    use super::*;

    /// `VICTORY_PLACED_WAIT`'s ranges: the source and destination of the copy that a step behind
    /// it reads on the CPU; none for a reader ahead of it, one flights stop on the CPU, or a copy
    /// nothing flying writes.
    #[test]
    fn placed_wait_names_only_the_copy_a_reader_behind_it_needs() {
        let written = [(0x9000, 0x9200)];
        let copy = Does::Placed { dst: 0x1000, src: 0x9000, len: 0x200 };
        let fill = Does::Fill { src: 0x1080, len: 0x40, asked: false, to: false };
        assert_eq!(placed_read_ranges(&[copy, fill], &written), vec![(0x9000, 0x9200), (0x1000, 0x1200)]);
        assert!(placed_read_ranges(&[fill, copy], &written).is_empty());
        let on_card = Does::Fill { src: 0x1080, len: 0x40, asked: true, to: true };
        assert!(placed_read_ranges(&[copy, on_card], &written).is_empty());
        assert!(placed_read_ranges(&[copy, fill], &[(0x5000, 0x5100)]).is_empty());
        let texture = Does::Read { from: 0x11f0, to: 0x1300, asked: false };
        assert_eq!(placed_read_ranges(&[copy, texture], &[(0x1100, 0x1101)]).len(), 2, "its destination written");
    }

    #[test]
    fn placed_wait_settings() {
        assert_eq!(parse_placed_wait(None), PlacedWait::Off);
        assert_eq!(parse_placed_wait(Some("0")), PlacedWait::Off);
        assert_eq!(parse_placed_wait(Some("1")), PlacedWait::Narrow);
        assert_eq!(parse_placed_wait(Some(" refuse ")), PlacedWait::Refuse);
    }
}

/// `VICTORY_CARD_PLAN_FAST`: [`plan_dependencies_fast`] gives what [`plan_dependencies`] gives,
/// result, error and `behind`, for every input tried.
#[cfg(test)]
mod fast_plan_tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
        fn chance(&mut self, percent: u64) -> bool {
            self.below(100) < percent
        }
    }

    /// Both planners on `does` in every stage and order, from the same `behind`.
    fn same(does: &[Does]) -> usize {
        let mut planned = 0;
        for stage in 0..=2 {
            for by_order in [false, true] {
                for start in [None, Some((usize::MAX, 7))] {
                    let (mut slow_behind, mut fast_behind) = (start, start);
                    let slow = plan_dependencies(does, stage, by_order, &mut slow_behind);
                    let fast = plan_dependencies_fast(does, stage, by_order, &mut fast_behind);
                    assert_eq!(fast, slow, "stage {stage} by_order {by_order}: {does:?}");
                    assert_eq!(fast_behind, slow_behind, "behind, stage {stage} by_order {by_order}: {does:?}");
                    planned += usize::from(slow.is_ok_and(|o| o.iter().any(|&(_, l)| l > 0)));
                }
            }
        }
        planned
    }

    /// The microbenchmark's frame (`tests/cpu_microbench.rs`, `card_frame`), `scale` of it.
    fn frame(rng: &mut Rng, scale: usize) -> Vec<Does> {
        const A: usize = 0x1_0000_0000;
        const B: usize = 0x2_0000_0000;
        const C: usize = 0x3_0000_0000;
        const D: usize = 0x4_0000_0000;
        let mut steps = Vec::new();
        let mut copy_dsts = Vec::new();
        for i in 0..640 / scale {
            let len = 256 << rng.below(8);
            let dst = B + i * (64 << 10) + (rng.below(16) as usize) * 256;
            let src = C + (rng.below(1 << 16) as usize) * 256;
            copy_dsts.push((dst, len));
            steps.push(Does::Copy { dst, src, len, asked: rng.chance(30) });
        }
        for _ in 0..2800 / scale {
            let len = 64 << rng.below(6);
            let src = if rng.chance(20) {
                let (dst, dlen) = copy_dsts[rng.below(copy_dsts.len() as u64) as usize];
                dst + (rng.below(dlen as u64) as usize & !63)
            } else {
                A + (rng.below(1 << 20) as usize) * 64
            };
            steps.push(Does::Fill { src, len, asked: rng.chance(90), to: true });
        }
        for _ in 0..400 / scale {
            let from = D + (rng.below(1 << 18) as usize) * 4096;
            steps.push(Does::Read { from, to: from + 4096 * (1 + rng.below(16) as usize), asked: false });
        }
        for i in (1..steps.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            steps.swap(i, j);
        }
        steps
    }

    #[test]
    fn fast_plan_matches_on_the_benchmark_frame() {
        let mut rng = Rng(0x5eed_f00d_cafe_d00d | 1);
        let does = frame(&mut rng, 1);
        let slow = plan_dependencies(&does, 2, true, &mut None).expect("the frame plans");
        assert!(slow.iter().any(|&(_, l)| l > 0), "the frame has levels above 0");
        same(&does);
        // Smaller frames, denser in copies' destinations.
        for seed in 1..40u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
            same(&frame(&mut rng, 8));
        }
    }

    /// One random step in `[base, base + space)`: overlapping, touching, empty and repeated
    /// ranges, every kind of step (`Run` and asked reads seldom, as they refuse all).
    fn step(rng: &mut Rng, base: usize, space: u64, last: Option<Does>) -> Does {
        if let Some(d) = last
            && rng.chance(8)
        {
            return d;
        }
        let at = |rng: &mut Rng| base + rng.below(space) as usize;
        let len = |rng: &mut Rng| match rng.below(10) {
            0 => 0,
            1 => 1,
            2..=6 => rng.below(8) as usize,
            _ => rng.below(space / 2) as usize,
        };
        match rng.below(100) {
            0..=29 => Does::Copy { dst: at(rng), src: at(rng), len: len(rng), asked: rng.chance(40) },
            30..=69 => Does::Fill { src: at(rng), len: len(rng), asked: rng.chance(50), to: !rng.chance(10) },
            70..=79 => {
                let from = at(rng);
                Does::Read { from, to: from + len(rng), asked: rng.chance(3) }
            }
            80..=87 => Does::Placed { dst: at(rng), src: at(rng), len: len(rng) },
            88..=98 => {
                let from = at(rng);
                Does::Refresh { shadow: rng.below(3) as usize, from, to: from + len(rng) }
            }
            _ => Does::Run,
        }
    }

    #[test]
    fn fast_plan_matches_on_random_steps() {
        let mut rng = Rng(0x0dd_ba11_5eed | 1);
        let mut levels = 0;
        for round in 0..6000 {
            let n = 1 + rng.below(if round % 10 == 0 { 120 } else { 24 }) as usize;
            let space = [8, 24, 64, 4096][round % 4];
            // Near the top of the address space too (the spans double the ends).
            let base = if round % 7 == 0 { usize::MAX / 2 - 8192 } else { 0 };
            let mut does: Vec<Does> = Vec::with_capacity(n);
            for _ in 0..n {
                let d = step(&mut rng, base, space, does.last().copied());
                does.push(d);
            }
            levels += same(&does);
            // Without what refuses all, so that more of them plan.
            does.retain(|d| !matches!(d, Does::Run | Does::Read { asked: true, .. } | Does::Placed { .. } | Does::Fill { to: false, .. }));
            levels += same(&does);
        }
        assert!(levels > 1000, "only {levels} plans had levels above 0");
    }

    #[test]
    fn fast_plan_matches_at_the_edges() {
        let copy = |dst, src, len, asked| Does::Copy { dst, src, len, asked };
        let fill = |src, len, asked| Does::Fill { src, len, asked, to: true };
        let cases: Vec<Vec<Does>> = vec![
            vec![],
            vec![Does::Run],
            vec![fill(0, 0, true)],
            vec![fill(0, 0, true), copy(0, 10, 5, true)],
            // Empty ranges inside, at the ends of, and between others.
            vec![copy(10, 100, 10, true), fill(15, 0, true), fill(10, 0, true), fill(20, 0, true), copy(15, 300, 0, true)],
            vec![copy(15, 12, 0, true), copy(10, 100, 10, true), copy(200, 15, 0, true), copy(12, 400, 8, true)],
            vec![copy(5, 6, 0, true), copy(5, 6, 0, true), fill(5, 0, true), copy(0, 50, 10, true)],
            // Ends that touch, the same range many times, chains.
            vec![copy(100, 0, 10, true), copy(110, 100, 10, true), copy(120, 110, 10, true), fill(119, 2, true), fill(130, 4, true)],
            (0..50).map(|i| copy(1000, 2000 + i * 16, 16, true)).collect(),
            (0..50).map(|i| if i % 2 == 0 { copy(1000 + i, 1500 + i, 8, true) } else { fill(1004 + i, 4, true) }).collect(),
            // Pulled in through what is taken, and refused behind it.
            vec![copy(100, 200, 10, true), fill(105, 4, false), copy(300, 105, 2, false), Does::Read { from: 300, to: 301, asked: false }],
            vec![copy(100, 200, 10, true), Does::Fill { src: 104, len: 2, asked: false, to: false }],
            vec![copy(100, 105, 10, true)],
            vec![copy(100, 200, 10, true), Does::Placed { dst: 300, src: 100, len: 4 }, fill(300, 4, true)],
            vec![Does::Placed { dst: 300, src: 100, len: 4 }, copy(100, 200, 10, true), fill(300, 4, true)],
            vec![copy(usize::MAX - 64, usize::MAX - 128, 32, true), fill(usize::MAX - 40, 8, true), fill(usize::MAX - 1, 1, true)],
            vec![fill(0, 16, true); MOST + 1],
        ];
        for does in &cases {
            same(does);
        }
    }

    #[test]
    fn join_one_is_join_ranges() {
        let mut rng = Rng(77);
        for _ in 0..2000 {
            let (mut one, mut all) = (Vec::new(), Vec::new());
            for _ in 0..rng.below(30) {
                let from = rng.below(200) as usize;
                let r = (from, from + rng.below(12) as usize);
                join_one(&mut one, r);
                join_ranges(&mut all, [r]);
                assert_eq!(one, all);
            }
        }
    }
}
