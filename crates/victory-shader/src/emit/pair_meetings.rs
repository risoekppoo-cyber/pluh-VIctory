//! Per-console-wave host-wave meetings (`with_pair_meetings`), strict half-wave
//! guards (`strict_halves`), LDS ordering analysis (`lds_order`), host-wave loop
//! branching (`loop_branches`), dynamic view-heap address lookup (`slot_address`),
//! and software 3D trilinear filtering (`filter_3d`).
//!
//! Child module of [`super`] (`lower.rs`) so it shares `Lower`'s emitter state
//! while keeping `lower.rs` well under the repository's file-size ceiling.

use crate::fx::Set as HashSet;
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};
use crate::native::{RootType, StageIo};
use crate::structure::{Atom, LaneExit, Structured};

use super::super::bitcode::{Attr, Bin, Cast, Rmw, Tag, Term, V, pred};
use super::super::shader::flags;
use super::{Lower, NEEDS, Site, Stop, Val, Why, lane_regions, meeting_mode, reads_mask_as_data, unsupported};

/// The local-wave form's refusal of a read across lanes in a loop whose two halves may go
/// round different numbers of times (a group of one console wave), until a form keeps both
/// halves going round together. Refused unless `VICTORY_WAVE_WIDE=1`: with it,
/// such a program is left to the wave-wide form, which runs both halves as one so their
/// trips cannot differ (`emit` tries it after the local idiom form and before the
/// approximate ones, the last resort after them all); this refusal only
/// keeps a local form from taking such a program first.
pub(in crate::emit) const UNEQUAL_LOOP: Why =
    "a cross-lane read in a loop the two halves may go round unequally";

/// A varying first-lane read whose exchange would wait at group barriers in a block the
/// group's console waves may not all reach as often.
pub(in crate::emit) const GROUP_UNEVEN: Why = "a first-lane read where not every thread of the group runs";

/// A varying first-lane read across the halves of a console wave whose exchange barriers do
/// not wait (`VICTORY_GROUP_SYNC=0`): the other half's first lane may not be written yet.
pub(in crate::emit) const FIRST_LANE_NO_WAIT: Why =
    "a first-lane read across the halves whose barriers do not wait (group sync off)";

thread_local! {
    /// The program being translated on this thread is one `VICTORY_STRICT_HALVES` names by
    /// its hash ([`crate::emit::with_program_strict`]): the strict forms and the wave-wide form for it.
    pub(in crate::emit) static PROGRAM_STRICT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_pair_meetings`].
    pub(super) static PAIR_MEETINGS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`strict_halves`], for its thread only.
    pub(in crate::emit) static TEST_STRICT_HALVES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// A test's choice for [`filter_3d_on`], for its thread only.
    pub(in crate::emit) static TEST_FILTER_3D: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_STRICT_HALVES=1`: the strict forms for a console wave64 program run as
/// two host waves of 32: a first-lane read of a value its lanes may not share asks for the
/// console's lanes, a per-lane loop's latch is a region of its own, and a cross-lane read where
/// the halves may go round a loop unequally, or where the console waves of a group may not all
/// arrive, is refused. Off by default (unset or any other value): the lowering before them,
/// which reads each host wave's own first lane and takes such loops per half. Tests default to
/// strict, as their fixtures were written; a test chooses for its own thread. Part of the
/// translation: the shader cache keys on it.
pub(super) fn strict_halves() -> bool {
    if PROGRAM_STRICT.get() {
        return true;
    }
    #[cfg(test)]
    return TEST_STRICT_HALVES.get().unwrap_or(true);
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_STRICT_HALVES").is_some_and(|v| v == "1"))
    }
}

/// The refusals of the meetings as group barriers ([`crate::emit::pair_meetings_barrier`],
/// `Lower::census`): a wait in a block the census cannot show every thread of the group
/// reaches alike (branches taken group-wide would be needed);
pub(in crate::emit) const PAIR_UNPROVEN: Why =
    "a meeting as a group barrier where not every thread of the group is shown to arrive alike";
/// a wait a thread may still reach after another left at the iteration limit;
pub(in crate::emit) const PAIR_CUT: Why =
    "a meeting as a group barrier after a loop that may return some threads at its iteration limit";
/// threads past a dispatch's count, which leave at the start;
pub(in crate::emit) const PAIR_COUNTED: Why =
    "meetings as group barriers in a program whose threads past the dispatch's count leave";
/// a program the census cannot follow;
pub(in crate::emit) const PAIR_INDIRECT: Why =
    "meetings as group barriers in a program with an indirect exit";
/// and barriers that do not wait (`VICTORY_GROUP_SYNC=0`, [`meeting_mode`]).
pub(in crate::emit) const PAIR_NO_WAIT: Why =
    "meetings as group barriers whose barriers do not wait (group sync off)";

/// Whether `what` is one of the refusals above.
pub(in crate::emit) fn pair_barrier_refusal(what: &str) -> bool {
    [
        PAIR_UNPROVEN,
        PAIR_CUT,
        PAIR_COUNTED,
        PAIR_INDIRECT,
        PAIR_NO_WAIT,
    ]
    .contains(&what)
}

/// LDS dwords a host thread group has (D3D12: 32 KiB).
pub(super) const HOST_LDS_DWORDS: u32 = 8192;

/// Runs `f` with the two host waves of each console wave meeting on their own
/// ([`Lower::meet`]) in console wave64 programs on 32-lane hosts whose thread group holds
/// several console waves, instead of with the whole group. Every console wave of such a group
/// takes its wave-wide branches ([`crate::structure::structure_wide`]) its own way, as the
/// console does: a group barrier inside one would wait for threads that took the other way.
/// The meeting is an LDS counter per console wave that its 64 lanes count up and wait on
/// (spinning, bounded): the host has no barrier for part of a group. Groups of whole console
/// waves only.
pub(in crate::emit) fn with_pair_meetings<R>(f: impl FnOnce() -> R) -> R {
    super::super::with_flag(&PAIR_MEETINGS, true, f)
}

/// Polls of a meeting's counter before a host wave goes on without its partner
/// ([`Lower::meet`]): a partner that never comes (lanes cut out of a loop at
/// `LOOP_LIMIT`) costs wrong values, not a hung card. A poll is a few hundred
/// nanoseconds; the partner, in the same group on the same unit, is at most a memory
/// fetch behind.
const MEETING_POLLS: u32 = 1 << 12;

/// `VICTORY_FILTER_3D=1`: a level-0 sample of a 3D texture with an immediate
/// sampler that filters linearly and clamps (`image_sample_lz`: the colour
/// grading's 33^3 and 64^3 tables in PS_CompositeNMB) is done in the shader:
/// the eight texels around the point are read as they are (`textureLoad`)
/// and weighted by distance, instead of the card's filtered sample.
/// Off by default.
pub(super) fn filter_3d_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_FILTER_3D.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILTER_3D").is_some_and(|v| v == "1"))
}

/// Whether immediate sampler words filter linearly in both directions
/// (any mip filter) without anisotropy, comparison or min/max reduction,
/// and clamp on all three axes: what [`filter_3d_on`] does by hand.
pub(super) fn linear_clamp_sampler(words: &[u32]) -> bool {
    let Some(&[w0, w1, w2, w3]) = words.get(..4) else {
        return false;
    };
    let s = super::super::sampler::StaticSampler::from_words([w0, w1, w2, w3]);
    s.filter & !1 == 0x14 && s.address == [3, 3, 3]
}

/// Whether LDS atomics in loops go without a meeting of the host waves ([`LdsOrder::looped`];
/// `VICTORY_LDS_LOOP_ATOMICS=0`: they meet, as before).
pub(super) fn loop_atomics_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LDS_LOOP_ATOMICS").is_none_or(|v| v != "0"))
}

/// Whether accesses outside a program's own shared memory are done as the console does them
/// (reads give 0, writes are dropped; `VICTORY_LDS_BOUNDS=0`: taken as inside, as before).
pub(super) fn lds_bounds() -> bool {
    !std::env::var("VICTORY_LDS_BOUNDS").is_ok_and(|v| v.trim() == "0")
}

/// Whether programs with console lanes in groups of several host waves take their console
/// threads from a group counter (`wave_ticket`). `VICTORY_THREAD_TICKET=0`: as before.
pub(super) fn ticket_on() -> bool {
    std::env::var_os("VICTORY_THREAD_TICKET").is_none_or(|v| v != "0")
}

/// Per IR block: inside a loop that a lane may leave on its own, by a per-lane branch
/// ([`lane_regions`]) that closes the loop or leaves it. The two host waves of a console wave
/// go round such a loop as many times as their own lanes need, which may differ.
pub(super) fn unequal_loop_blocks(p: &Program, st: &Structured) -> Vec<bool> {
    let n = st.exits.len();
    let mut out = vec![false; n];
    let Some(regions) = lane_regions(st) else {
        return out;
    };
    let per_lane: HashSet<usize> = regions.into_iter().map(|(d, _)| d).collect();
    let succ = |b: usize| match st.exits[b] {
        LaneExit::Jump(t) => vec![t],
        LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
        LaneExit::End | LaneExit::Indirect => Vec::new(),
    };
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in 0..n {
        for t in succ(b).into_iter().filter(|&t| t < n) {
            preds[t].push(b);
        }
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut place = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        if b < n {
            place[b] = k;
        }
    }
    for x in 0..n {
        for h in succ(x) {
            if h >= n || place[h] > place[x] || place[x] == usize::MAX {
                continue; // not a back edge
            }
            // the natural loop of back edge x -> h: h, and the blocks that reach x without
            // passing h (not an enclosing loop's blocks, which reach x only through h)
            let mut inside = vec![false; n];
            inside[h] = true;
            let mut stack = vec![x];
            while let Some(b) = stack.pop() {
                if !inside[b] {
                    inside[b] = true;
                    stack.extend(preds[b].iter().copied());
                }
            }
            let body: Vec<usize> = (0..n).filter(|&b| inside[b]).collect();
            let leaves = body
                .iter()
                .any(|&d| per_lane.contains(&d) && succ(d).iter().any(|t| !body.contains(t)));
            if leaves {
                for &b in &body {
                    out[b] = true;
                }
            }
        }
    }
    out
}

/// Per IR block: whether some path from it reaches an End (false in a loop with no way out,
/// which only the iteration limit leaves).
pub(in crate::emit) fn reaches_end(st: &Structured) -> Vec<bool> {
    let n = st.exits.len();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut stack = Vec::new();
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => preds[t].push(b),
            LaneExit::Branch { taken, not_taken, .. } => {
                preds[taken].push(b);
                preds[not_taken].push(b);
            }
            LaneExit::End => stack.push(b),
            LaneExit::Indirect => {}
        }
    }
    let mut live = vec![false; n];
    while let Some(b) = stack.pop() {
        if !std::mem::replace(&mut live[b], true) {
            stack.extend(preds[b].iter().copied());
        }
    }
    live
}

/// The per-lane branches (by block) that close a loop or leave one, whose wave-wide meaning
/// is known ([`Structured::wave_any`]): the ones a host wave takes together
/// ([`crate::structure::structure_wide_host`]) so that its lanes stay one wave behind the
/// loop. Not the branches the wave takes together already, nor those on scalar conditions.
pub(in crate::emit) fn loop_branches(p: &Program, st: &Structured) -> std::collections::HashSet<usize> {
    let n = p.blocks.len();
    let mut rpo = vec![usize::MAX; n];
    for (i, b) in crate::ir::reverse_postorder(&p.blocks).into_iter().enumerate() {
        rpo[b] = i;
    }
    let succ = |b: usize| -> Vec<usize> {
        match p.blocks[b].exit {
            Exit::Jump(t) => vec![t],
            Exit::Branch { taken, not_taken } => vec![taken, not_taken],
            _ => Vec::new(),
        }
    };
    let mut out = std::collections::HashSet::new();
    for latch in (0..n).filter(|&b| rpo[b] != usize::MAX) {
        for head in succ(latch).into_iter().filter(|&h| rpo[h] <= rpo[latch]) {
            // the loop's blocks: the head, and what reaches the latch without passing it
            let mut body = vec![false; n];
            body[head] = true;
            let mut stack = vec![latch];
            while let Some(b) = stack.pop() {
                if body[b] {
                    continue;
                }
                body[b] = true;
                stack.extend(p.blocks[b].preds.iter().copied().filter(|&q| rpo[q] != usize::MAX));
            }
            for b in (0..n).filter(|&b| body[b]) {
                let LaneExit::Branch { when, taken, not_taken } = st.exits[b] else {
                    continue;
                };
                let leaves = !body[taken] || !body[not_taken] || b == latch;
                let per_lane = !st.wide.contains(&b)
                    && !st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)));
                if leaves && per_lane && st.wave_any.get(b).copied().flatten().is_some() {
                    out.insert(b);
                }
            }
        }
    }
    out
}

/// LDS accesses (block, instruction) whose order against the other lanes of their console wave
/// does not count, and of those the reads that may see an LDS atomic of another lane
/// ([`with_pair_meetings`] only).
#[derive(Default)]
pub(in crate::emit) struct LdsOrder {
    /// No plain write (`ds_write*`) can stand between them and another access without a group
    /// barrier (`s_barrier`) between: what they read was written before the last barrier, or
    /// is changed by atomics only, whose order among the lanes is any the console may take
    /// between its waves too. They need no meeting of the host waves.
    pub(in crate::emit) unordered: HashSet<(usize, usize)>,
    /// Of `unordered`, the reads near an LDS atomic: the two halves of a console wave may see
    /// different values there (`lane_uniform` does not take them as alike).
    pub(in crate::emit) unstable: HashSet<(usize, usize)>,
    /// LDS atomics in a loop that no plain LDS write or read leads into or stands in: they get
    /// no meeting of the host waves ([`loop_atomics_on`]), with or without
    /// [`with_pair_meetings`].
    pub(in crate::emit) looped: HashSet<(usize, usize)>,
}

/// [`LdsOrder`] of `p`: the program cut at its `s_barrier`s into pieces joined by the edges
/// between blocks; an access is ordered when a plain write stands in a piece it can reach or
/// be reached from (or it is a plain write that can reach itself or another access).
pub(in crate::emit) fn lds_order(p: &Program, st: &Structured) -> LdsOrder {
    #[derive(Clone, Copy, PartialEq)]
    enum Kind {
        Read,
        Write,
        Atomic,
    }
    let n = st.exits.len().min(p.blocks.len());
    // pieces: per block, the barriers' places; piece k of block b lies after its k-th barrier
    let mut first = vec![0usize; n + 1];
    for b in 0..n {
        let barriers = p.blocks[b].insts.iter().filter(|i| i.name() == "s_barrier").count();
        first[b + 1] = first[b] + barriers + 1;
    }
    let pieces = first[n];
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); pieces];
    let mut accesses: Vec<Vec<(usize, usize, Kind)>> = vec![Vec::new(); pieces];
    for b in 0..n {
        let mut k = first[b];
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            let name = inst.name();
            if name == "s_barrier" {
                k += 1;
                continue;
            }
            if !matches!(inst.fields, Fields::Ds { gds: false, .. })
                || name.starts_with("ds_swizzle")
                || name.contains("permute")
            {
                continue;
            }
            let kind = if name.starts_with("ds_read") {
                Kind::Read
            } else if name.starts_with("ds_write") {
                Kind::Write
            } else {
                Kind::Atomic
            };
            accesses[k].push((b, i, kind));
        }
        let last = first[b + 1] - 1;
        let to: Vec<usize> = match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End => Vec::new(),
            // (anywhere: every access stays ordered)
            LaneExit::Indirect => return LdsOrder::default(),
        };
        succ[last].extend(to.into_iter().filter(|&t| t < n).map(|t| first[t]));
    }
    let mut pred: Vec<Vec<usize>> = vec![Vec::new(); pieces];
    for (a, s) in succ.iter().enumerate() {
        for &t in s {
            pred[t].push(a);
        }
    }
    // the pieces reachable from each (`next`) and reaching it, itself only on a cycle
    let reach = |edges: &[Vec<usize>], from: usize| -> Vec<bool> {
        let mut seen = vec![false; pieces];
        let mut stack = edges[from].clone();
        while let Some(x) = stack.pop() {
            if !seen[x] {
                seen[x] = true;
                stack.extend(edges[x].iter().copied());
            }
        }
        seen
    };
    let mut out = LdsOrder::default();
    for k in 0..pieces {
        if accesses[k].is_empty() {
            continue;
        }
        let (fwd, bwd) = (reach(&succ, k), reach(&pred, k));
        let near: Vec<&(usize, usize, Kind)> = (0..pieces)
            .filter(|&x| x == k || fwd[x] || bwd[x])
            .flat_map(|x| accesses[x].iter())
            .collect();
        let writes = near.iter().any(|a| a.2 == Kind::Write);
        let atomics = near.iter().any(|a| a.2 == Kind::Atomic);
        // (on a cycle, and nothing but atomics in it and in what leads to it)
        if fwd[k]
            && (0..pieces)
                .filter(|&x| x == k || bwd[x])
                .flat_map(|x| accesses[x].iter())
                .all(|a| a.2 == Kind::Atomic)
        {
            out.looped.extend(accesses[k].iter().map(|a| (a.0, a.1)));
        }
        for &(b, i, kind) in &accesses[k] {
            let ordered = match kind {
                Kind::Read | Kind::Atomic => writes,
                Kind::Write => fwd[k] || near.iter().any(|a| (a.0, a.1) != (b, i)),
            };
            if !ordered {
                out.unordered.insert((b, i));
                if kind == Kind::Read && atomics {
                    out.unstable.insert((b, i));
                }
            }
        }
    }
    out
}

impl Lower<'_> {
    /// `inst` reads other lanes than its own (or a lane mask as a number): what the local-wave
    /// form takes per host wave. A waterfall loop's descriptor read is the lane's own.
    pub(super) fn reads_across(&self, inst: &Inst) -> bool {
        let n = inst.name();
        (n == "v_readfirstlane_b32"
            && !inst
                .writes
                .first()
                .is_some_and(|w| self.x.res.waterfall.reads.contains(&w.1)))
            || matches!(n, "v_readlane_b32" | "v_writelane_b32")
            || n.starts_with("v_permlane")
            || n.starts_with("v_mbcnt")
            || n.starts_with("ds_swizzle")
            || n.contains("permute")
            || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some())
            || reads_mask_as_data(self.x.st, inst)
    }

    /// With console waves meeting on their own: the ballots of the lane masks `inst` reads as
    /// numbers, and "some lane" of the SCC it reads, exchanged before its own code is lowered.
    /// Their meetings start new blocks ([`Self::meet`]), and an instruction's code goes on in
    /// the block it began in; made here, its code finds them made. What fails here fails
    /// again, and is told, where the instruction reads it.
    pub(super) fn exchange_first(&mut self, inst: &Inst) {
        let needs = NEEDS.with_borrow(|n| n.clone());
        let st = self.x.st;
        let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
        let ops: Vec<Operand> = match &inst.fields {
            Fields::Sop { src, .. } => src.clone(),
            Fields::Valu(v) => v.src.clone(),
            _ => Vec::new(),
        };
        for op in ops {
            let Operand::Scalar { code, .. } = op else {
                continue;
            };
            if code == NULL {
                continue;
            }
            for c in [code, code + 1] {
                if let Some(v) = inst.read(Reg::S(c)).filter(|&v| is_mask(v)) {
                    let lo = st.highs.get(&v).copied().unwrap_or(v);
                    if !self.ballots.contains_key(&lo) {
                        let _ = self.mask_dword(v);
                    }
                }
            }
        }
        if let Some(v) = inst.read(Reg::Scc)
            && st.scc_some.contains_key(&v)
            && matches!(self.vals.get(&v), None | Some(Val::Missing(_)))
            && let Ok(x) = self.scc_some(v)
        {
            self.vals.insert(v, Val::Bit(x));
        }
        NEEDS.with_borrow_mut(|n| *n = needs);
    }

    /// The two host waves of this thread's console wave meet: what either wrote to LDS
    /// before is seen by both after. A group barrier with an LDS fence; with
    /// [`with_pair_meetings`], the console wave's own meeting: the first lane of each host
    /// wave counts it in on the console wave's LDS counter (two a meeting), and the wave reads
    /// the counter (one load every lane shares, behind a fence so that it is read again)
    /// until it reaches the next even number, at most [`MEETING_POLLS`] times. The code
    /// after it is in a new block (`self.cur`).
    pub(super) fn meet(&mut self) {
        if self.pairs.is_none() {
            let c = self.cur;
            self.group_sync(c);
            return;
        }
        if self.pair_barriers {
            // One group barrier with the LDS fence, which every thread of the group reaches
            // alike (the census refuses the program otherwise); the exchange buffer flips.
            // Barrier order is the same in every thread, so each read after meeting k comes
            // before its thread arrives at k + 1, and the buffer is written again only after
            // k + 1.
            let c = self.cur;
            self.wait(c, "meeting");
            if let Some(p) = self.parity {
                let one = self.s.m.i32(1);
                self.parity = Some(self.s.m.bin(c, Bin::Xor, p, one));
            }
            return;
        }
        self.waits.push((self.cur_ir, "meeting"));
        let (i1t, i32t, void) = (self.s.t.i1, self.s.t.i32, self.s.t.void);
        let fence = self.s.m.i32(8);
        let head = self.cur;
        self.s.op(head, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
        if super::super::group_sync() == 0 {
            return;
        }
        let index = self.meeting_index();
        let lds = self.s.lds();
        let ptr = self.s.m.element(head, lds, index);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        // (one lane of the host wave counts it in; every lane learns what it found)
        let first = self.s.op(head, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
        self.s.flags |= flags::WAVE_OPS;
        let at = self.begin_guarded(Some(first));
        let old = self.s.m.atomic(self.cur, Rmw::Add, ptr, one);
        let none = self.s.m.undef(i32t);
        let old = self.end_guarded(at, &[(old, none)])[0];
        let c = self.cur;
        let old = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
        let (even, two) = (self.s.m.i32(!1u32), self.s.m.i32(2));
        let base = self.s.m.bin(c, Bin::And, old, even);
        let target = self.s.m.bin(c, Bin::Add, base, two);
        let (wait, done) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::Br(wait));
        let n = self.s.m.phi(wait, i32t);
        self.s.op(wait, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
        let now = self.s.m.load(wait, ptr);
        let now = self.s.op(wait, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[now]);
        let short = self.s.m.bin(wait, Bin::Sub, now, target);
        let early = self.s.m.cmp(wait, pred::SLT, short, zero);
        let n1 = self.s.m.bin(wait, Bin::Add, n, one);
        let limit = self.s.m.i32(MEETING_POLLS);
        let more = self.s.m.cmp(wait, pred::IULT, n1, limit);
        let again = self.s.m.bin(wait, Bin::And, early, more);
        self.s.m.terminate(wait, Term::CondBr(again, wait, done));
        self.s.m.set_phi(n, vec![(zero, c), (n1, wait)]);
        self.cur = done;
        self.s.op(done, "barrier", Attr::NoDuplicate, void, 80, &[fence]);
    }

    /// The census of waits of a program whose console waves meet on their own
    /// (`pairs`): per wait, whether every thread of the group reaches its block alike
    /// ([`crate::emit::group_uniform`]), one `WAVE64-WAIT` line each with `VICTORY_WAVE_WHY`.
    /// As group barriers (`pair_barriers`) the program is refused unless every wait is in such a
    /// block, no thread can be cut out at the iteration limit before a later wait, and the
    /// barriers wait at all.
    pub(super) fn census(&mut self, counted: bool) -> Result<(), Stop> {
        let why = std::env::var_os("VICTORY_WAVE_WHY").is_some();
        if self.pairs.is_none() || !(why || self.pair_barriers) {
            return Ok(());
        }
        let (p, st) = (self.x.p, self.x.st);
        let census = super::super::group_uniform::blocks(p, st, self.x.native, self.x.res);
        // A loop closed by a plain jump returns a thread at the iteration limit
        // (`Self::abort_block`); unless every thread goes round it alike, the group then
        // does not end together, and a wait it can reach afterwards is undefined on D3D12.
        let mut cut = None;
        for (b, e) in st.exits.iter().enumerate() {
            let LaneExit::Jump(t) = *e else { continue };
            let alike = census.as_ref().is_some_and(|c| c[b].is_none());
            if self.block[b].is_none()
                || !self.counters.contains_key(&t)
                || self.rpo[t] > self.rpo[b]
                || alike
            {
                continue;
            }
            let mut seen = vec![false; st.exits.len()];
            let mut stack = vec![b];
            while let Some(x) = stack.pop() {
                if !std::mem::replace(&mut seen[x], true) {
                    stack.extend(match st.exits[x] {
                        LaneExit::Jump(t) => vec![t],
                        LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
                        _ => Vec::new(),
                    });
                }
            }
            if let Some(&(w, _)) = self.waits.iter().find(|&&(w, _)| seen[w])
                && cut.is_none()
            {
                cut = Some((b, w));
            }
        }
        let at = |b: usize| p.blocks[b].offset;
        if why {
            let group: u32 = self.s.threads.map_or(0, |t| t.iter().product());
            let unproven = self
                .waits
                .iter()
                .filter(|(b, _)| census.as_ref().is_none_or(|c| c[*b].is_some()))
                .count();
            eprintln!(
                "WAVE64-WAITS group={group} form={} waits={} not-group-uniform={unproven}{}{}",
                if self.pair_barriers { "barrier" } else { "spin" },
                self.waits.len(),
                if census.is_none() { " (no census: an indirect exit)" } else { "" },
                cut.map_or(String::new(), |(b, w)| format!(
                    " limit-return: the loop closed at {:#x} may return threads, and the wait at {:#x} follows",
                    at(b),
                    at(w)
                )),
            );
            for &(b, kind) in &self.waits {
                match census.as_ref().map(|c| c[b]) {
                    Some(None) => eprintln!("WAVE64-WAIT {kind} at {:#x}: group-uniform", at(b)),
                    Some(Some((d, r))) => {
                        eprintln!(
                            "WAVE64-WAIT {kind} at {:#x}: NOT group-uniform, {r} (the branch at {:#x})",
                            at(b),
                            at(d)
                        )
                    }
                    None => eprintln!("WAVE64-WAIT {kind} at {:#x}: unknown", at(b)),
                }
            }
        }
        if !self.pair_barriers {
            return Ok(());
        }
        if super::super::group_sync() == 0 {
            return Err(unsupported(0, PAIR_NO_WAIT));
        }
        if counted {
            return Err(unsupported(0, PAIR_COUNTED));
        }
        let Some(census) = census else {
            return Err(unsupported(0, PAIR_INDIRECT));
        };
        if let Some(&(b, _)) = self.waits.iter().find(|(b, _)| census[*b].is_some()) {
            return Err(unsupported(at(b), PAIR_UNPROVEN));
        }
        if let Some((b, _)) = cut {
            return Err(unsupported(at(b), PAIR_CUT));
        }
        Ok(())
    }

    /// With `pairs`: the LDS dword of this console wave's meeting counter (made in the entry
    /// block).
    fn meeting_index(&mut self) -> V {
        if let Some(v) = self.meeting {
            return v;
        }
        let first = self.pairs.expect("console waves meeting on their own");
        let e = self.s.entry;
        let thread = self.console_thread();
        let six = self.s.m.i32(6);
        let wave = self.s.m.bin(e, Bin::LShr, thread, six);
        let base = self.s.m.i32(first);
        let v = self.s.m.bin(e, Bin::Add, base, wave);
        self.meeting = Some(v);
        v
    }

    /// With `pairs`: the first dword of this console wave's exchange buffer for the next
    /// meeting. Each console wave has two buffers of four dwords past the counters (the lower
    /// half's two, then the upper half's), taken in turn by the count of meetings: a half
    /// writes one only after the meeting that the other half's reads of it came before, so an
    /// exchange is one meeting.
    pub(super) fn exchange_dword(&mut self) -> V {
        let c = self.cur;
        let at = if self.pair_barriers {
            // (as group barriers: the buffer the parity names, no counter before the buffers)
            let buffer = self.parity.unwrap_or_else(|| self.s.m.i32(0));
            let two = self.s.m.i32(2);
            self.s.m.bin(c, Bin::Shl, buffer, two)
        } else {
            let counter = self.meeting_index();
            let lds = self.s.lds();
            let ptr = self.s.m.element(c, lds, counter);
            let now = self.s.m.load(c, ptr);
            let i32t = self.s.t.i32;
            let now = self.s.op(c, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[now]);
            self.s.flags |= flags::WAVE_OPS;
            let (one, two) = (self.s.m.i32(1), self.s.m.i32(2));
            let met = self.s.m.bin(c, Bin::LShr, now, one);
            let buffer = self.s.m.bin(c, Bin::And, met, one);
            self.s.m.bin(c, Bin::Shl, buffer, two)
        };
        let base = match self.pair_base {
            Some(v) => v,
            None => {
                let (e, waves) = (
                    self.s.entry,
                    if self.pair_barriers { 0 } else { self.pair_waves },
                );
                let thread = self.console_thread();
                let (six, three) = (self.s.m.i32(6), self.s.m.i32(3));
                let wave = self.s.m.bin(e, Bin::LShr, thread, six);
                let eight = self.s.m.bin(e, Bin::Shl, wave, three);
                let first = self.s.m.i32(self.pairs.expect("pairs") + waves);
                let v = self.s.m.bin(e, Bin::Add, first, eight);
                self.pair_base = Some(v);
                v
            }
        };
        self.s.m.bin(c, Bin::Add, base, at)
    }

    /// With `pairs`: each host wave gives the values `mine` (each the same in all its lanes,
    /// two at most) for its half; all get (lower half's, upper half's) of each, after one
    /// meeting.
    pub(super) fn exchange_pairs(&mut self, mine: &[V]) -> Vec<(V, V)> {
        debug_assert!(mine.len() <= 2);
        let at = self.exchange_dword();
        let c = self.cur;
        let cl = self.console_lane();
        let (five, one) = (self.s.m.i32(5), self.s.m.i32(1));
        let half = self.s.m.bin(c, Bin::LShr, cl, five);
        let half = self.s.m.bin(c, Bin::Shl, half, one);
        let own = self.s.m.bin(c, Bin::Add, at, half);
        let lds = self.s.lds();
        // (as group barriers: one writer per half-slot, the host wave's first lane)
        let writer = if self.pair_barriers {
            let i1t = self.s.t.i1;
            let first = self.s.op(c, "waveIsFirstLane", Attr::NoUnwind, i1t, 110, &[]);
            self.s.flags |= flags::WAVE_OPS;
            self.begin_guarded(Some(first))
        } else {
            None
        };
        for (w, &x) in mine.iter().enumerate() {
            let c = self.cur;
            let k = self.s.m.i32(w as u32);
            let dword = self.s.m.bin(c, Bin::Add, own, k);
            let ptr = self.s.m.element(c, lds, dword);
            self.s.m.store(c, ptr, x);
        }
        self.end_guarded(writer, &[]);
        self.meet();
        let c = self.cur;
        let two = self.s.m.i32(2);
        (0..mine.len())
            .map(|w| {
                let k = self.s.m.i32(w as u32);
                let lo = self.s.m.bin(c, Bin::Add, at, k);
                let hi = self.s.m.bin(c, Bin::Add, lo, two);
                let (p0, p1) = (self.s.m.element(c, lds, lo), self.s.m.element(c, lds, hi));
                (self.s.m.load(c, p0), self.s.m.load(c, p1))
            })
            .collect()
    }

    /// `group_sync`, counted in the census as a wait of `kind` (`self.waits`; the
    /// DXIL entry block is IR block 0's).
    pub(super) fn wait(&mut self, block: usize, kind: &'static str) {
        let ir = if block == self.s.entry { 0 } else { self.cur_ir };
        self.waits.push((ir, kind));
        let mode = self.s.m.i32(meeting_mode());
        let void = self.s.t.void;
        self.s.op(block, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// `view_address` of a buffer view the scalar load at `site` picks from the view heap
    /// (root type `ResourceHeap`) at an index the code computes: entry `heap index` of the
    /// host's table of addresses by heap slot ([`crate::emit::shader::SLOT_ADDRESSES`]),
    /// read in the current block. None without [`crate::emit::shader::slot_addresses`], or
    /// for a load from anywhere else.
    pub(super) fn slot_address(&mut self, site: Site) -> Result<Option<(V, V)>, Why> {
        use super::super::shader::{SLOT_ADDRESSES, SLOT_STRIDES_COUNT, slot_addresses};
        let Some(a) = self.scalar.get(&site).copied() else {
            return Ok(None);
        };
        let heap = self.x.native.layout.get(a.param).map(|p| p.root) == Some(RootType::ResourceHeap);
        if !slot_addresses() || !heap || !a.offset.is_multiple_of(32) {
            return Ok(None);
        }
        let c = self.cur;
        let slot = self.heap_index(site, 0, false)?;
        // Inside the table whatever the index, as `slot_word`'s.
        let last = self.s.m.i32(SLOT_STRIDES_COUNT - 1);
        let i32t = self.s.t.i32;
        let slot = self.s.op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[slot, last]);
        self.s.m.tag(slot, Tag::Clamp);
        let three = self.s.m.i32(3);
        let byte = self.s.m.bin(c, Bin::Shl, slot, three);
        let h = self.s.root_srv_handle(SLOT_ADDRESSES);
        let iu = self.s.m.undef(i32t);
        // Both dwords at once: the host writes an entry as one 8-byte store.
        let (mask, align) = (self.s.m.i8(3), self.s.m.i32(8));
        let r = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            &[h, byte, iu, mask, align],
        );
        let [lo, hi] = [0, 1].map(|k| {
            let f = self.s.m.extract(c, r, k);
            self.as_int(f)
        });
        Ok(Some((lo, hi)))
    }

    /// Trilinear filter by hand at level 0 of a 3D texture ([`filter_3d_on`]): the texel
    /// centres around the point `cs`, their indices clamped to the texture, weighted by the
    /// point's place between them.
    pub(super) fn filter_3d(&mut self, c: usize, h: V, cs: [V; 3], iu: V, fu: V) -> ([V; 4], V) {
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let level = self.s.m.i32(0);
        let dims = self.s.m.named_struct("dx.types.Dimensions", vec![i32t; 4]);
        let d = self.s.op(c, "getDimensions", Attr::ReadOnly, dims, 72, &[h, level]);
        let half = self.s.m.f32(0.5f32.to_bits());
        let one = self.s.m.f32(1.0f32.to_bits());
        let zero = self.s.m.f32(0);
        let (mut lo, mut hi, mut part) = ([iu; 3], [iu; 3], [fu; 3]);
        for k in 0..3 {
            let n = self.s.m.extract(c, d, k as u32);
            let n = self.s.m.cast(c, Cast::UiToFp, n, f32t);
            let last = self.s.m.bin(c, Bin::Sub, n, one);
            let t = self.s.m.bin(c, Bin::Mul, cs[k], n);
            let t = self.s.m.bin(c, Bin::Sub, t, half);
            let first = self.unary(27, t); // round down
            part[k] = self.s.m.bin(c, Bin::Sub, t, first);
            let next = self.s.m.bin(c, Bin::Add, first, one);
            for (slot, x) in [(&mut lo[k], first), (&mut hi[k], next)] {
                let x = self.binary(35, x, zero); // maximum
                let x = self.binary(36, x, last); // minimum
                *slot = self.s.m.cast(c, Cast::FpToSi, x, i32t);
            }
        }
        // The eight texels, x fastest.
        let mut texels = Vec::with_capacity(8);
        for n in 0..8 {
            let pick = |k: usize| if n >> k & 1 == 0 { lo[k] } else { hi[k] };
            let r = self.s.op(
                c,
                "textureLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                66,
                &[h, level, pick(0), pick(1), pick(2), iu, iu, iu],
            );
            texels.push(r);
        }
        let lerp = |l: &mut Self, a: V, b: V, t: V| {
            let d = l.s.m.bin(c, Bin::Sub, b, a);
            let d = l.s.m.bin(c, Bin::Mul, d, t);
            l.s.m.bin(c, Bin::Add, a, d)
        };
        let mut g = [fu; 4];
        for (ch, slot) in g.iter_mut().enumerate() {
            let mut v: Vec<V> = texels
                .iter()
                .map(|&r| self.s.m.extract(c, r, ch as u32))
                .collect();
            // Along x, then y, then z.
            for (k, &t) in part.iter().enumerate() {
                let step = 1 << k;
                for i in (0..8).step_by(2 * step) {
                    v[i] = lerp(self, v[i], v[i + step], t);
                }
            }
            *slot = v[0];
        }
        (g, texels[0])
    }

    /// Logs `WAVE64-LDS` when `VICTORY_WAVE_WHY` is set and refuses `pairs` when the total
    /// LDS exceeds the host's 32 KiB.
    pub(super) fn check_lds_budget(&self) -> Result<(), Stop> {
        if self.s.lds_dwords > HOST_LDS_DWORDS && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
            let own = match &self.x.native.io {
                StageIo::Cs(cs) => cs.lds_bytes() / 4,
                _ => 0,
            };
            eprintln!(
                "WAVE64-LDS {} dwords of the host's {HOST_LDS_DWORDS}: the program's own {own}, the translation's {} (exchange {:?}, counter {:?}, meetings {:?})",
                self.s.lds_dwords,
                self.s.lds_dwords.saturating_sub(own),
                self.exchange.as_ref().map(|e| e.0),
                self.wave_ticket,
                self.pairs,
            );
        }
        if self.pairs.is_some() && self.s.lds_dwords > HOST_LDS_DWORDS {
            return Err(unsupported(
                0,
                "LDS for the console waves' meetings past the host's 32 KiB",
            ));
        }
        Ok(())
    }

    /// Taints `group_every` for every block reachable from a non-group-uniform loop that may
    /// abort threads at `LOOP_LIMIT`.
    pub(super) fn taint_group_every_aborts(&mut self) {
        if self.group_every.is_empty() {
            return;
        }
        let st = self.x.st;
        for (b, e) in st.exits.iter().enumerate() {
            let LaneExit::Jump(t) = *e else { continue };
            let alike = self.group_every.get(b).copied().unwrap_or(false);
            if self.block[b].is_none()
                || !self.counters.contains_key(&t)
                || self.rpo[t] > self.rpo[b]
                || alike
            {
                continue;
            }
            let mut stack = vec![b];
            let mut seen = vec![false; st.exits.len()];
            while let Some(x) = stack.pop() {
                if !std::mem::replace(&mut seen[x], true) {
                    if let Some(g) = self.group_every.get_mut(x) {
                        *g = false;
                    }
                    match st.exits[x] {
                        LaneExit::Jump(t) => stack.push(t),
                        LaneExit::Branch { taken, not_taken, .. } => {
                            stack.extend([taken, not_taken]);
                        }
                        _ => {}
                    }
                }
            }
        }
    }
}
