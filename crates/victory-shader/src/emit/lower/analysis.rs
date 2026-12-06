//! Program analyses the lowering decides by: which blocks every lane runs, lane-branch
//! regions, lane-uniform values, natural loops, LDS meetings of the two host waves, and
//! lane masks read as data.

use super::*;

/// Instructions that read a lane mask (not EXEC implicitly, not a lane's
/// bit) as a number.
/// Per IR block: every lane of the wave that started the program runs it – no per-lane branch
/// separates it from the entry (it lies in no lane branch's region: the blocks reachable from
/// the branch that do not post-dominate it). None with an indirect exit (not followed).
pub(super) fn all_lane_blocks(st: &Structured) -> Option<Vec<bool>> {
    all_lane_blocks_of(st, false)
}

/// [`all_lane_blocks`]; with `group`, of every console wave of the thread group: the branches
/// a console wave takes together ([`Structured::wide`]) count as per-lane branches too, as
/// two console waves of one group may take them different ways.
pub(super) fn all_lane_blocks_of(st: &Structured, group: bool) -> Option<Vec<bool>> {
    let n = st.exits.len();
    let mut all = vec![true; n];
    for (_, region) in lane_regions_of(st, group)? {
        for b in (0..n).filter(|&b| region[b]) {
            all[b] = false;
        }
    }
    Some(all)
}

/// Every per-lane branch (by its block) with its region: the blocks reachable from it that do
/// not post-dominate it, which only some lanes run. Not the branches the wave takes together
/// ([`Structured::wide`]), nor those on scalar conditions. None with an indirect exit.
pub(super) fn lane_regions(st: &Structured) -> Option<Vec<(usize, Vec<bool>)>> {
    lane_regions_of(st, false)
}

/// [`lane_regions`]; with `group`, the wave-wide branches too ([`all_lane_blocks_of`]).
pub(super) fn lane_regions_of(st: &Structured, group: bool) -> Option<Vec<(usize, Vec<bool>)>> {
    // (a wave-wide or uniform branch: all lanes go the same way; a branch each host wave takes
    // for itself separates the halves of a console wave)
    branch_regions(st, false, |d, when| {
        st.wide.contains(&d) && !st.host_wide.contains(&d) && !group
            || st.bools.support(when).iter().all(|a| matches!(a, Atom::Uniform(_)))
    })
}

/// Every branch (by its block) but those `skip` names, with its region: the blocks reachable
/// from it that do not post-dominate it (a virtual exit after every End). With `closed`, a
/// block no path leads from to an End ([`reaches_end`]) has a virtual exit too.
/// None with an indirect exit.
pub(in crate::emit) fn branch_regions(
    st: &Structured,
    closed: bool,
    skip: impl Fn(usize, Bool) -> bool,
) -> Option<Vec<(usize, Vec<bool>)>> {
    let n = st.exits.len();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (b, e) in st.exits.iter().enumerate() {
        match *e {
            LaneExit::Jump(t) => succ[b].push(t),
            LaneExit::Branch { taken, not_taken, .. } => {
                succ[b].push(taken);
                succ[b].push(not_taken);
            }
            LaneExit::End => {}
            LaneExit::Indirect => return None,
        }
    }
    // post-dominators (bitsets; a virtual exit after every End)
    let words = n.div_ceil(64);
    let full = vec![u64::MAX; words];
    let live = if closed { reaches_end(st) } else { vec![true; n] };
    let exit = |b: usize| succ[b].is_empty() || !live[b];
    let mut pdom: Vec<Vec<u64>> = (0..n)
        .map(|b| {
            if exit(b) {
                let mut v = vec![0; words];
                v[b / 64] |= 1 << (b % 64);
                v
            } else {
                full.clone()
            }
        })
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if exit(b) {
                continue;
            }
            let mut v = full.clone();
            for &t in &succ[b] {
                for w in 0..words {
                    v[w] &= pdom[t][w];
                }
            }
            v[b / 64] |= 1 << (b % 64);
            if v != pdom[b] {
                pdom[b] = v;
                changed = true;
            }
        }
    }
    let mut regions = Vec::new();
    for (d, e) in st.exits.iter().enumerate() {
        let LaneExit::Branch { when, .. } = *e else { continue };
        if skip(d, when) {
            continue;
        }
        // blocks reachable from the lane branch that do not post-dominate it
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = succ[d].clone();
        while let Some(b) = stack.pop() {
            if seen[b]
                || pdom[d][b / 64] >> (b % 64) & 1 == 1
                    && !((strict_halves() || PAIR_MEETINGS.get()) && b == d)
            {
                continue;
            }
            seen[b] = true;
            stack.extend(succ[b].iter().copied());
        }
        regions.push((d, seen));
    }
    Some(regions)
}

/// The per-lane branches (by block) whose regions hold a block of `needs` (blocks where two
/// host waves must meet, [`take_needs`]): the ones to take wave-wide
/// ([`crate::structure::structure_wide`]) so that every lane runs those blocks. None if one
/// of them is a branch whose wave-wide meaning is not known ([`Structured::wave_any`]).
pub(in crate::emit) fn branches_around(st: &Structured, needs: &[usize]) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    for (d, region) in lane_regions(st)? {
        if needs.iter().any(|&b| region.get(b).copied().unwrap_or(false)) {
            st.wave_any.get(d).copied().flatten()?;
            out.push(d);
        }
    }
    Some(out)
}

/// Whether a refusal is of code that needs every lane of the wave where it stands (two host
/// waves meeting there), which the other forms of the program may give it.
pub(in crate::emit) fn needs_every_lane(what: &str) -> bool {
    what.ends_with("where not every lane runs") || what == MASK_ELSEWHERE
}

/// The blocks where the last lowering on this thread wanted every lane and did not have it
/// (its "... where not every lane runs" refusals), which it forgets.
pub(in crate::emit) fn take_needs() -> Vec<usize> {
    NEEDS.take()
}

/// Puts back what [`take_needs`] gave (a lowering tried in between is forgotten).
pub(in crate::emit) fn set_needs(needs: Vec<usize>) {
    NEEDS.set(needs);
}

pub(super) fn need(block: usize) {
    NEEDS.with_borrow_mut(|n| {
        if !n.contains(&block) {
            n.push(block);
        }
    });
}

/// What [`lane_uniform`] shows of a program's VGPR values ([`Self::alike_at`]).
#[derive(Default)]
pub(in crate::emit) struct LaneUniform {
    /// The values alike in a console wave where they are made.
    same: HashSet<Value>,
    /// The block each instruction's or phi's value is made in.
    made: HashMap<Value, usize>,
    /// The loops the lanes of a console wave may leave at different turns, by their blocks.
    apart: Vec<Vec<bool>>,
}

impl LaneUniform {
    /// Whether every lane of a console wave holds `v` alike where block `b` reads it: alike
    /// where it is made, and not made in one of the loops the lanes may leave at different
    /// turns while `b` lies outside it (each lane holds there what it had when it left).
    pub(in crate::emit) fn alike_at(&self, v: Value, b: usize) -> bool {
        self.same.contains(&v) && !escapes(&self.made, self.apart.iter().map(Vec::as_slice), v, b)
    }
}

/// Whether `v`, read in block `b`, is made in one of the loops `apart` (each as its blocks)
/// that `b` lies outside of.
pub(super) fn escapes<'a>(
    made: &HashMap<Value, usize>,
    mut apart: impl Iterator<Item = &'a [bool]>,
    v: Value,
    b: usize,
) -> bool {
    let Some(&d) = made.get(&v) else {
        return false;
    };
    let inside = |l: &[bool], x: usize| l.get(x).copied().unwrap_or(false);
    apart.any(|l| inside(l, d) && !inside(l, b))
}

/// The natural loops of `p`, each as its blocks: per header, the header and the blocks that
/// reach one of its back edges (from a block it dominates) without passing it. (`ir::build`
/// leaves the control flow reducible.) `order` is reverse postorder.
pub(super) fn natural_loops(p: &Program, order: &[usize]) -> Vec<Vec<bool>> {
    let n = p.blocks.len();
    let mut index = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        index[b] = k;
    }
    let idom = crate::ir::idoms(&p.blocks, order, &index);
    let reached = |b: usize| idom.get(b).is_some_and(|&d| d != usize::MAX);
    let dominates = |a: usize, mut b: usize| loop {
        if a == b {
            break true;
        }
        match idom.get(b) {
            Some(&d) if d != b && d != usize::MAX => b = d,
            _ => break false,
        }
    };
    let mut loops = Vec::new();
    for h in (0..n).filter(|&h| reached(h)) {
        let mut work: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| reached(q) && dominates(h, q))
            .collect();
        if work.is_empty() {
            continue;
        }
        let mut inside = vec![false; n];
        inside[h] = true;
        while let Some(b) = work.pop() {
            if !inside[b] {
                inside[b] = true;
                work.extend(p.blocks[b].preds.iter().copied().filter(|&q| reached(q)));
            }
        }
        loops.push(inside);
    }
    loops
}

/// Whether the VALU instruction `name` writes over only part of what its VGPR destination
/// held, so that the old value is one of its inputs: an accumulator (`mac`, `v_dot2c`,
/// `v_dot4c`...), the other side of a swap, or a 16-bit result, which goes to one half of the
/// destination and keeps the other ([`Lower::write_half`], `v_fma_mixlo/hi`). The type a name
/// gives first is its result's: `v_cvt_f16_f32` writes 16 bits, `v_cvt_f32_f16` all 32; packed
/// results fill the register.
pub(super) fn keeps_old(name: &str) -> bool {
    let accumulates = name
        .split('_')
        .nth(1)
        .is_some_and(|op| op.starts_with("dot") && op.ends_with('c'));
    if name == "v_swap_b32" || name.contains("mac_") || accumulates {
        return true;
    }
    if name.contains("_pk") {
        return false;
    }
    let is_type = |t: &&str| {
        let mut c = t.chars();
        matches!(c.next(), Some('f' | 'i' | 'u' | 'b')) && t.len() > 1 && c.all(|d| d.is_ascii_digit())
    };
    name.split('_').find(is_type).is_some_and(|t| t.ends_with("16"))
}

/// VGPR values that are the same in every lane of a console wave holding them (`all` is
/// [`all_lane_blocks`]): written lane by lane from scalars, constants and such values, by an
/// instruction that either every arriving lane runs or that runs under a condition itself the
/// same in every lane of the console wave (then only over an old value that is such a value
/// too: a wave the condition leaves out keeps that); loaded from LDS at such an address; or
/// the thread id's x shifted right past the console wave (`wave_tid`, ids `>> 6` or more,
/// where a console wave is one run of 64 ids along x). The compiler keeps wave-uniform data
/// in VGPRs and fetches it with `v_readfirstlane`.
/// A value joined by a phi counts where every predecessor is a block every lane of the console
/// wave reaches together: no branch on a lane-dependent condition can have split them (a
/// branch on such alike values does not). Loop-carried values count only when what the loop
/// carries is made of such values; the analysis runs to a fixed point from nothing, so a value
/// that needs itself to be alike never is.
/// Where the lanes may leave a loop at different turns (on a lane condition not alike, or from
/// a block some of them do not reach in a turn), a value made in it is alike only inside it:
/// after it each lane holds what it had when it left ([`LaneUniform::alike_at`]). And the old
/// value of a destination an instruction writes only in part ([`keeps_old`]) is one of its
/// inputs.
pub(super) fn lane_uniform(
    p: &Program,
    st: &Structured,
    all: &[bool],
    wave_tid: Option<Value>,
    ordered_lds: bool,
    unstable: &HashSet<(usize, usize)>,
) -> LaneUniform {
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let order = crate::ir::reverse_postorder(&p.blocks);
    let regions = lane_regions(st);
    let loops = natural_loops(p, &order);
    let mut made: HashMap<Value, usize> = HashMap::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            made.insert(phi.value, b);
        }
        for inst in &block.insts {
            for w in &inst.writes {
                made.insert(w.1, b);
            }
        }
    }
    let mut same: HashSet<Value> = HashSet::default();
    // (from every loop, which only shrinks as `same` grows)
    let mut apart: Vec<usize> = (0..loops.len()).collect();
    loop {
        // An atom of a lane condition that every lane of a console wave holds alike in block
        // `at`.
        let alike_atom = |same: &HashSet<Value>, apart: &[usize], a: &Atom, at: usize| match *a {
            Atom::Uniform(_) => true,
            Atom::Lane(v) => {
                same.contains(&v) && !escapes(&made, apart.iter().map(|&k| loops[k].as_slice()), v, at)
            }
            _ => false,
        };
        let alike_bool = |same: &HashSet<Value>, apart: &[usize], b: Bool, at: usize| {
            st.bools.support(b).iter().all(|a| alike_atom(same, apart, a, at))
        };
        // The loops lanes may leave at different turns: from a block on a lane condition not
        // alike, or from one in the region of such a branch inside the loop (which not every
        // lane reaches in a turn).
        let now: Vec<usize> = apart
            .iter()
            .copied()
            .filter(|&k| {
                let l = &loops[k];
                let inside = |x: usize| l.get(x).copied().unwrap_or(false);
                (0..l.len())
                    .filter(|&q| inside(q) && p.blocks[q].exit.successors().into_iter().any(|s| !inside(s)))
                    .any(|q| {
                        let split = match st.exits.get(q) {
                            Some(&LaneExit::Branch { when, .. }) => {
                                !(st.wide.contains(&q) || alike_bool(&same, &apart, when, q))
                            }
                            Some(LaneExit::Jump(_) | LaneExit::End) => false,
                            _ => true,
                        };
                        split
                            || regions.as_ref().is_none_or(|regions| {
                                regions.iter().any(|&(d, ref region)| {
                                    inside(d)
                                        && region.get(q).copied().unwrap_or(false)
                                        && matches!(st.exits[d], LaneExit::Branch { when, .. }
                                            if !alike_bool(&same, &apart, when, d))
                                })
                            })
                    })
            })
            .collect();
        // Blocks every lane of a console wave reaches together: `all`, or reached only past
        // branches on alike conditions.
        let wave_all: Vec<bool> = match &regions {
            Some(regions) => {
                let mut w = vec![true; st.exits.len()];
                for &(d, ref region) in regions {
                    let LaneExit::Branch { when, .. } = st.exits[d] else {
                        continue;
                    };
                    if alike_bool(&same, &now, when, d) {
                        continue;
                    }
                    for (b, r) in region.iter().enumerate() {
                        if *r {
                            w[b] = false;
                        }
                    }
                }
                w
            }
            None => all.to_vec(),
        };
        let mut next: HashSet<Value> = HashSet::default();
        for &b in &order {
            let block = &p.blocks[b];
            // alike where block `b` reads it
            let known = |next: &HashSet<Value>, x: &Value| {
                (next.contains(x) || same.contains(x))
                    && !escapes(&made, now.iter().map(|&k| loops[k].as_slice()), *x, b)
            };
            let whole = block
                .preds
                .iter()
                .all(|&q| wave_all.get(q).copied().unwrap_or(false));
            for phi in &block.phis {
                if matches!(phi.reg, Reg::V(_)) && whole && phi.args.iter().all(|a| known(&next, a)) {
                    next.insert(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                // under a condition: only one every lane of the console wave holds alike, and
                // over an old value that is alike too
                if let Some(g) = st.guards[b][i] {
                    if !alike_bool(&same, &now, g, b) {
                        continue;
                    }
                    let old_alike = inst
                        .writes
                        .iter()
                        .filter(|w| matches!(w.0, Reg::V(_)))
                        .all(|w| inst.read(w.0).is_none_or(|old| known(&next, &old)));
                    if !old_alike {
                        continue;
                    }
                }
                // an LDS read at an alike address reads one value in every lane
                if let Fields::Ds {
                    addr: Some(Operand::Vector { reg, .. }),
                    dst: Some(_),
                    data,
                    gds: false,
                    ..
                } = &inst.fields
                    && ordered_lds
                    && name.starts_with("ds_read")
                    && !name.contains("_d16")
                    && data.is_empty()
                    && !unstable.contains(&(b, i))
                {
                    if inst.read(Reg::V(*reg)).is_some_and(|a| known(&next, &a)) {
                        next.extend(
                            inst.writes
                                .iter()
                                .filter(|w| matches!(w.0, Reg::V(_)))
                                .map(|w| w.1),
                        );
                    }
                    continue;
                }
                // (`v_cmpx` too: of alike operands, its EXEC holds or leaves out every lane of
                // the console wave that runs it, as a loop's exit on it does)
                let ops = match &inst.fields {
                    Fields::Valu(v)
                        if v.dpp.is_none()
                            && v.sdwa.is_none()
                            && !name.starts_with("v_mbcnt")
                            && !name.starts_with("v_movrel")
                            && !name.starts_with("v_swaprel")
                            && !name.starts_with("v_div_fmas")
                            && !name.contains("lane") =>
                    {
                        v.src.as_slice()
                    }
                    _ => continue,
                };
                // the thread id's x shifted past the console wave: one value per console wave
                // The b32 instruction uses only the low five bits of the shift count.
                if let (
                    Some(tid),
                    "v_lshrrev_b32",
                    [Operand::Const(k @ 128..=192), Operand::Vector { reg, .. }, ..],
                ) = (wave_tid, name, ops)
                    && ((k - 128) & 31) >= 6
                    && inst.read(Reg::V(*reg)) == Some(tid)
                {
                    next.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                    continue;
                }
                // Implicit VGPR inputs: the old destination of one written in part
                // (`keeps_old`), the other side of a swap. (The IR has every VGPR write read
                // the old value, which a whole write leaves to the lanes outside EXEC.)
                let implicit_alike = !keeps_old(name)
                    || inst
                        .reads
                        .iter()
                        .all(|(reg, value)| !matches!(reg, Reg::V(_)) || known(&next, value));
                let mask_alike = name != "v_cndmask_b32"
                    || matches!(ops.get(2), Some(Operand::Scalar { code, .. })
                        if inst.read(Reg::S(*code))
                            .and_then(|v| st.masks.get(&v))
                            .is_some_and(|&m| alike_bool(&same, &now, m, b)));
                let operands_alike = ops.iter().all(|op| match *op {
                    Operand::Vector { reg, dwords } => (0..dwords).all(|i| {
                        reg.checked_add(i)
                            .and_then(|r| inst.read(Reg::V(r)))
                            .is_some_and(|v| known(&next, &v))
                    }),
                    Operand::Scalar { code, dwords } if code != NULL => (0..dwords).all(|i| {
                        code.checked_add(i)
                            .and_then(|r| inst.read(Reg::S(r)))
                            .is_some_and(|v| !is_mask(v) || known(&next, &v))
                    }),
                    // These sources depend on execution or an implicit register.
                    Operand::Const(251..=254) | Operand::Attr { .. } => false,
                    _ => true,
                });
                if implicit_alike && mask_alike && operands_alike {
                    next.extend(inst.writes.iter().filter(|w| w.0 != Reg::Scc).map(|w| w.1));
                }
            }
        }
        if next.is_subset(&same) && now == apart {
            let apart = now.iter().map(|&k| loops[k].clone()).collect();
            return LaneUniform { same, made, apart };
        }
        same.extend(next);
        apart = now;
    }
}

/// The thread id's x (`v0` on entry) of a console wave64 compute program whose console waves are
/// runs of 64 ids along x (a group 64-aligned along x, or one row): `id >> 6` and up is then one
/// value per console wave ([`lane_uniform`]).
pub(super) fn wave_tid(p: &Program, x: &Parts<'_>) -> Option<Value> {
    let StageIo::Cs(cs) = &x.native.io else {
        return None;
    };
    let [tx, ty, tz] = cs.threads;
    if !x.native.wave64 || !(tx.is_multiple_of(64) || (ty, tz) == (1, 1)) {
        return None;
    }
    p.inputs
        .iter()
        .find(|(r, _)| *r == Reg::V(0))
        .map(|(_, v)| *v)
}

/// The paired form: scalar values each console lane has its own of in the lowering, a waterfall
/// loop's first-lane reads (the lane's own dword, `resource::Waterfall`) and what scalar code
/// and joins make of them.
pub(super) fn lane_scalars(p: &Program, res: &Resources) -> HashSet<Value> {
    let mut own: HashSet<Value> = res.waterfall.reads.iter().copied().collect();
    if own.is_empty() {
        return own;
    }
    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let before = own.len();
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) && phi.args.iter().any(|a| own.contains(a)) {
                    own.insert(phi.value);
                }
            }
            for inst in &block.insts {
                if matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. })
                    && inst.reads.iter().any(|r| own.contains(&r.1))
                {
                    own.extend(inst.writes.iter().map(|w| w.1));
                }
            }
        }
        if own.len() == before {
            return own;
        }
    }
}

/// The mode of a group barrier the translation adds (host waves meeting):
/// a wait for the group with a shared-memory fence; the fence alone with
/// `VICTORY_GROUP_SYNC=0` ([`super::super::group_sync`]).
pub(super) fn meeting_mode() -> u32 {
    if super::super::group_sync() == 0 { 8 } else { 1 | 8 }
}

/// LDS accesses of a console wave run as two host waves, where some sit in blocks that only
/// some lanes run (`all` is [`all_lane_blocks`]): per IR block, whether the host waves meet (a
/// group barrier) at its start and before its exit. `None` if barriers cannot keep the
/// console's order.
///
/// The console runs the wave's lanes in step, so an LDS write is seen by every later read. Two
/// host waves keep that order if they meet between any two accesses of which one writes. A
/// barrier must be run by every thread, so it cannot stand in a lane branch's region; but
/// every way into and out of such a region passes a block all lanes run, and the waves meet
/// there: before the exit of an all-lane block into a region with LDS accesses, and at the
/// start of an all-lane block entered from one. Accesses in all-lane blocks get their own
/// barrier as before. What that cannot order is a write and a read inside one region (blocks
/// joined without an all-lane block between them): refused.
/// shortcut: two writes in one region are taken not to hit the same dword from both halves.
pub(super) fn lds_meetings(
    p: &crate::ir::Program,
    st: &Structured,
    all: &[bool],
    threads: [u32; 3],
    tid_vgprs: u8,
    unordered: &HashSet<(usize, usize)>,
) -> Option<Vec<(bool, bool)>> {
    let n = st.exits.len();
    let succ = |b: usize| -> Vec<usize> {
        match st.exits[b] {
            LaneExit::Jump(t) => vec![t],
            LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
            LaneExit::End | LaneExit::Indirect => Vec::new(),
        }
    };
    // regions: blocks not every lane runs, joined by the edges between them
    let mut region: Vec<usize> = (0..n).collect();
    fn find(region: &mut [usize], mut b: usize) -> usize {
        while region[b] != b {
            region[b] = region[region[b]];
            b = region[b];
        }
        b
    }
    for b in 0..n {
        for t in succ(b) {
            if !all[b] && !all[t] {
                let (x, y) = (find(&mut region, b), find(&mut region, t));
                region[x] = y;
            }
        }
    }
    // per region: LDS reads, LDS writes, and access sites
    let mut reads = vec![false; n];
    let mut writes = vec![false; n];
    let mut sites: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    let lds_op = |i: &Inst| {
        let name = i.name();
        (matches!(i.fields, Fields::Ds { .. })
            && !name.starts_with("ds_swizzle")
            && !name.contains("permute"))
        .then_some(name)
    };
    for (b, block) in p.blocks.iter().enumerate().take(n) {
        if all[b] {
            continue;
        }
        let r = find(&mut region, b);
        for (idx, inst) in block.insts.iter().enumerate() {
            let Some(name) = lds_op(inst) else {
                continue;
            };
            if unordered.contains(&(b, idx)) {
                continue; // (no meeting: [`LdsOrder`])
            }
            sites[r].push((b, idx));
            if name.starts_with("ds_read") {
                reads[r] = true;
            } else {
                writes[r] = true;
                // Only ordinary stores are write-only. An atomic depends on the
                // previous LDS value even when it has no return register.
                reads[r] |= !(name.starts_with("ds_write_b") || name.starts_with("ds_write2"));
            }
        }
    }
    let flags_on = std::env::var_os("VICTORY_LDS_FLAGS").is_none_or(|v| v != "0");
    let mut addresses: Option<super::super::lds_order::Addresses<'_>> = None;
    for r in (0..n).filter(|&r| reads[r] && writes[r]).collect::<Vec<_>>() {
        let blocks: Vec<usize> = (0..n)
            .filter(|&b| !all[b] && find(&mut region, b) == r)
            .collect();
        let mut ops = blocks
            .iter()
            .flat_map(|&b| p.blocks[b].insts.iter().filter_map(lds_op));
        // One kind of integer reduction, with no value returned to any lane:
        // its final value at each address is independent of the order of the halves.
        if let Some(op) = ops.next()
            && super::super::lds_order::is_commuting_reduction(op)
            && ops.all(|next| next == op)
        {
            continue;
        }
        // In a flag region a read that misses the other half's write changes
        // nothing the region leaves behind.
        if flags_on && lds_flag_region(p, st, &blocks) {
            continue;
        }
        // Or every access runs in one thread at most, or no two accesses touch
        // the same dword from different threads (`lds_order::region_safe`).
        let addr = addresses.get_or_insert_with(|| super::super::lds_order::Addresses::new(p, tid_vgprs));
        if super::super::lds_order::region_safe(addr, st, &sites[r], threads) {
            continue;
        }
        if LDS_LOOSE.get() {
            continue;
        }
        return None;
    }
    let mut meet = vec![(false, false); n];
    for b in 0..n {
        for t in succ(b) {
            if all[b] && !all[t] {
                let r = find(&mut region, t);
                meet[b].1 |= reads[r] || writes[r];
            } else if !all[b] && all[t] {
                let r = find(&mut region, b);
                meet[t].0 |= reads[r] || writes[r];
            }
        }
    }
    Some(meet)
}

/// Whether a lane-branch region (`blocks`, see [`lds_meetings`]) that both reads and writes
/// LDS only raises flags, so that it may run as two host waves with group barriers at its
/// edges alone. The console runs such a region as one wave, where a lane's read sees every
/// write before it; split in two, a read may miss the other half's write. That changes nothing
/// the region leaves behind when:
/// - every LDS access in it is a `ds_read_b32` or `ds_write_b32` at a constant address, and
///   every write stores the same constant;
/// - one address at most is both read and written in it (the flag), and every write a lane
///   can reach after one of its reads goes to that flag;
/// - it has no other effect (no store, atomic, export, message or barrier);
/// - no value it computes is used after it.
///
/// A missed write only makes a lane go on as if the flag were still down; whatever that lane
/// writes is the flag's own constant, which the write it missed has already put there. So the
/// flag ends up raised exactly when some lane raises it, as on the console, and no other word
/// or register depends on when it was seen.
pub(super) fn lds_flag_region(p: &Program, st: &Structured, blocks: &[usize]) -> bool {
    let inside: HashSet<usize> = blocks.iter().copied().collect();
    // where each value is written: (block, instruction)
    let mut def: HashMap<Value, (usize, usize)> = HashMap::default();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                def.insert(v, (b, i));
            }
        }
    }
    let inline = |op: &Operand| -> Option<u32> {
        match *op {
            Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
            Operand::Const(c @ 193..=208) => Some((-(i32::from(c) - 192)) as u32),
            Operand::Literal(x) => Some(x),
            _ => None,
        }
    };
    // a VGPR value a `v_mov_b32` of a constant wrote, unguarded or under the same guard as `at`
    let constant = |v: Option<Value>, at: (usize, usize)| -> Option<u32> {
        let (b, i) = *def.get(&v?)?;
        let inst = &p.blocks[b].insts[i];
        if inst.name() != "v_mov_b32" {
            return None;
        }
        let guard = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten();
        let same = guard.is_none() || (b == at.0 && guard == st.guards[at.0][at.1]);
        let Fields::Valu(valu) = &inst.fields else { return None };
        if !same || valu.dpp.is_some() || valu.sdwa.is_some() {
            return None;
        }
        inline(valu.src.first()?)
    };
    // every LDS access: (block, index, is_read, address)
    let mut access: Vec<(usize, usize, bool, u32)> = Vec::new();
    let mut stored: Option<u32> = None;
    for &b in blocks {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            let name = inst.name();
            if name.contains("store")
                || name.contains("atomic")
                || name.starts_with("exp")
                || name.starts_with("s_sendmsg")
                || name == "s_barrier"
            {
                return false;
            }
            let Fields::Ds { addr, data, offset0, offset1, gds, .. } = &inst.fields else {
                if name.starts_with("ds_") {
                    return false;
                }
                continue;
            };
            if name.starts_with("ds_swizzle") || name.contains("permute") {
                continue;
            }
            let is_read = match name {
                "ds_read_b32" => true,
                "ds_write_b32" => false,
                _ => return false,
            };
            if *gds {
                return false;
            }
            let Some(Operand::Vector { reg, .. }) = *addr else { return false };
            let Some(base) = constant(inst.read(Reg::V(reg)), (b, i)) else { return false };
            let at = base.wrapping_add(u32::from(*offset0) | u32::from(*offset1) << 8);
            if !is_read {
                let Some(&Operand::Vector { reg, .. }) = data.first() else { return false };
                let Some(k) = constant(inst.read(Reg::V(reg)), (b, i)) else { return false };
                if stored.is_some_and(|s| s != k) {
                    return false;
                }
                stored = Some(k);
            }
            access.push((b, i, is_read, at));
        }
    }
    let read_at: HashSet<u32> = access.iter().filter(|a| a.2).map(|a| a.3).collect();
    let written_at: HashSet<u32> = access.iter().filter(|a| !a.2).map(|a| a.3).collect();
    let flags: Vec<u32> = read_at.intersection(&written_at).copied().collect();
    if flags.len() > 1 {
        return false;
    }
    if let Some(&flag) = flags.first() {
        // the blocks of the region a lane can reach from `b` along one edge or more
        let succ = |b: usize| -> Vec<usize> {
            match st.exits[b] {
                LaneExit::Jump(t) => vec![t],
                LaneExit::Branch { taken, not_taken, .. } => vec![taken, not_taken],
                LaneExit::End | LaneExit::Indirect => Vec::new(),
            }
        };
        for &(rb, ri, is_read, _) in &access {
            if !is_read {
                continue;
            }
            let mut seen: HashSet<usize> = HashSet::default();
            let mut work: Vec<usize> = succ(rb).into_iter().filter(|t| inside.contains(t)).collect();
            while let Some(b) = work.pop() {
                if seen.insert(b) {
                    work.extend(succ(b).into_iter().filter(|t| inside.contains(t)));
                }
            }
            let after = access.iter().any(|&(wb, wi, w_read, at)| {
                !w_read && at != flag && ((wb == rb && wi > ri) || seen.contains(&wb))
            });
            if after {
                return false;
            }
        }
    }
    // Nothing the region computes is used after it: no register it writes is live, lane by
    // lane, where a lane leaves it. A lane's own write kills a register for that lane (an
    // unguarded instruction that writes the whole dword); what an instruction reads of a VGPR
    // only for the lanes outside EXEC (the old value of the one it writes) is no use.
    let succ = |b: usize| -> Option<Vec<usize>> {
        match st.exits[b] {
            LaneExit::Jump(t) => Some(vec![t]),
            LaneExit::Branch { taken, not_taken, .. } => Some(vec![taken, not_taken]),
            LaneExit::End => Some(Vec::new()),
            LaneExit::Indirect => None,
        }
    };
    let n = st.exits.len().min(p.blocks.len());
    if (0..n).any(|b| succ(b).is_none()) {
        return false;
    }
    let exec = |r: Reg| matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    let covers = |ops: &[Operand], r: Reg| {
        let Reg::V(x) = r else { return false };
        ops.iter().any(|op| {
            matches!(*op, Operand::Vector { reg, dwords }
                if (u16::from(reg)..u16::from(reg) + u16::from(dwords.max(1))).contains(&u16::from(x)))
        })
    };
    // per instruction: the registers it reads for its lanes, and those it writes in full
    let effect = |b: usize, i: usize| -> (Vec<Reg>, Vec<Reg>) {
        let inst = &p.blocks[b].insts[i];
        let name = inst.name();
        let partial = name.contains("16") || name.contains("mac") || name.contains("lane")
            || matches!(&inst.fields, Fields::Valu(v) if v.dpp.is_some() || v.sdwa.is_some());
        // the operands it reads explicitly, where its old destination is not one of them
        let sources: Option<Vec<Operand>> = match &inst.fields {
            Fields::Valu(v) if !partial => Some(v.src.clone()),
            Fields::Ds { addr, data, .. } if !partial => Some(addr.iter().copied().chain(data.iter().copied()).collect()),
            Fields::Buffer { addr, data, .. } if !partial && !name.contains("store") && !name.contains("atomic") => {
                let _ = data;
                Some(vec![*addr])
            }
            Fields::Image { addr, .. } if !partial && !name.contains("store") && !name.contains("atomic") => {
                Some(addr.clone())
            }
            _ => None,
        };
        let mut reads = Vec::new();
        for &(r, _) in &inst.reads {
            if exec(r) {
                continue;
            }
            let old_only = matches!(r, Reg::V(_))
                && inst.write(r).is_some()
                && sources.as_ref().is_some_and(|src| !covers(src, r));
            if !old_only {
                reads.push(r);
            }
        }
        let whole = st.guards.get(b).and_then(|g| g.get(i)).copied().flatten().is_none();
        let kills: Vec<Reg> = if whole && (sources.is_some() || !matches!(inst.fields, Fields::Valu(_) | Fields::Ds { .. } | Fields::Buffer { .. } | Fields::Image { .. })) {
            inst.writes.iter().map(|w| w.0).filter(|&r| !exec(r) && !(partial && matches!(r, Reg::V(_)))).collect()
        } else {
            Vec::new()
        };
        (reads, kills)
    };
    let mut live_in: Vec<HashSet<Reg>> = vec![HashSet::default(); n];
    loop {
        let mut changed = false;
        for b in (0..n).rev() {
            let mut live: HashSet<Reg> = HashSet::default();
            for t in succ(b).unwrap_or_default() {
                if let Some(l) = live_in.get(t) {
                    live.extend(l.iter().copied());
                }
            }
            for i in (0..p.blocks[b].insts.len()).rev() {
                let (reads, kills) = effect(b, i);
                for r in kills {
                    live.remove(&r);
                }
                live.extend(reads);
            }
            if live != live_in[b] {
                live_in[b] = live;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let written: HashSet<Reg> = blocks
        .iter()
        .flat_map(|&b| p.blocks[b].insts.iter().flat_map(|i| i.writes.iter().map(|w| w.0)))
        .filter(|&r| !exec(r))
        .collect();
    let mut leaks: Vec<(usize, Reg)> = Vec::new();
    for &b in blocks {
        for t in succ(b).unwrap_or_default() {
            if inside.contains(&t) {
                continue;
            }
            for r in &live_in[t] {
                if written.contains(r) {
                    leaks.push((t, *r));
                }
            }
        }
    }
    if std::env::var_os("VICTORY_WAVE_DUMP").is_some() {
        eprintln!(
            "WAVE64-LDS-FLAGS blocks={blocks:?} flag={flags:?} stored={stored:?} leaks={leaks:?}"
        );
    }
    leaks.is_empty()
}

/// Masks held as numbers or constant lane sets in guards or lane branches: the lane tests its
/// own bit by its console lane.
pub(super) fn lane_constant_masks(st: &Structured) -> bool {
    let whens = st.exits.iter().filter_map(|e| match *e {
        LaneExit::Branch { when, .. } => Some(when),
        _ => None,
    });
    let mut work: Vec<Bool> = st.guards.iter().flatten().flatten().copied().chain(whens).collect();
    // Through lane-mask joins too: an edge that brings a number or a constant lane set needs
    // the lane's own bit of it.
    // shortcut: masks only selects read (`v_cndmask_b32`, carries in) are not followed; such
    // a program still stops with "a constant lane mask" or "an opaque lane mask".
    let (mut seen, mut joins) = (HashSet::default(), HashSet::default());
    while let Some(g) = work.pop() {
        if !seen.insert(g) {
            continue;
        }
        for a in st.bools.support(g) {
            match a {
                Atom::Opaque(_) | Atom::Constant(_) => return true,
                Atom::Phi(id) if joins.insert(id) => {
                    if let Some(edges) = st.phi_masks.get(&id) {
                        work.extend(edges.iter().copied());
                    }
                }
                _ => {}
            }
        }
    }
    false
}

pub(in crate::emit) fn reads_mask_as_data(st: &Structured, i: &Inst) -> bool {
    // A scalar select uses the condition of the whole guest wave, even
    // when the preceding mask operation has no scalar-dword consumers.
    if matches!(i.fields, Fields::Sop { .. } | Fields::Valu(_))
        && i.read(Reg::Scc).is_some_and(|s| st.scc_some.contains_key(&s))
    {
        return true;
    }
    let is_mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v);
    let ops: Vec<&Operand> = match &i.fields {
        // A mask operation (its result a mask) is no data use.
        Fields::Sop { .. }
            if i.writes
                .iter()
                .any(|&(r, w)| matches!(r, Reg::S(_)) && is_mask(w)) =>
        {
            return false;
        }
        Fields::Sop { src, .. } => src.iter().collect(),
        Fields::Valu(v)
            if !matches!(i.name(), "v_cndmask_b32") && !i.name().contains("_co_ci_") =>
        {
            v.src.iter().collect()
        }
        _ => return false,
    };
    ops.into_iter().any(|op| match *op {
        Operand::Scalar { code, .. } if code != NULL => i.read(Reg::S(code)).is_some_and(is_mask),
        _ => false,
    })
}

/// A select (`v_cndmask_b32`) on a mask the code holds as a number, not one it
/// tracks as lanes (a constant bit pattern, one loaded from memory): the
/// lowering takes this lane's bit of it, which is the console's bit only where
/// host lanes are the console's.
pub(in crate::emit) fn selects_on_mask_data(st: &Structured, i: &Inst) -> bool {
    let Fields::Valu(v) = &i.fields else {
        return false;
    };
    i.name() == "v_cndmask_b32"
        && matches!(v.src.get(2), Some(&Operand::Scalar { code, .. })
            if i.read(Reg::S(code)).is_some_and(|m| {
                !st.masks.contains_key(&m)
                    && !st.others.get(&m).is_some_and(|&b| {
                        st.bools.support(b).iter().all(|a| matches!(a, Atom::Uniform(_)))
                    })
            }))
}
