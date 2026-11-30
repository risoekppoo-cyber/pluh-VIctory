//! Whether LDS accesses inside one lane-branch region of a console wave64 program run as
//! two host waves of 32 can do without a barrier between them (see `lower::lds_meetings`).
//!
//! The console runs a wave's 64 lanes in step, so inside a region (blocks not every lane
//! runs, between two that all do) a read sees every earlier write of the wave. Two host
//! waves cannot meet there, so a read in one half could miss a write of the other. That
//! cannot happen when no thread in the region reads or writes a dword another thread
//! writes, which this module proves from the addresses where it can:
//!
//! - every access in the region runs in one thread at most (it is under a compare of a
//!   value unique to each thread, its thread index, with one the whole group shares), or
//! - for each pair of accesses of which one writes (two instances of the same non-returning
//!   commuting integer reduction excepted: their final value in memory is independent of
//!   wave order), the bytes the two can touch over all threads are apart, or both are the
//!   same thread's own slot: the same multiple of the thread index plus the same shared base,
//!   with the slots of two threads apart.
//!
//! Addresses are followed as sums of the thread index's components times constants, of
//! scalar values (shared by the group) and of a constant, through moves, adds, subtracts,
//! shifts and multiplies by constants. Anything else is not proven, and the region keeps
//! its refusal.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use crate::structure::{Atom, Bool, Structured};

/// Non-returning integer LDS reductions whose final memory value is independent of the
/// relative order of the two host half-waves (`avatarmanz#204`).
pub(super) fn is_commuting_reduction(name: &str) -> bool {
    matches!(
        name,
        "ds_add_u32"
            | "ds_sub_u32"
            | "ds_and_b32"
            | "ds_or_b32"
            | "ds_xor_b32"
            | "ds_min_i32"
            | "ds_max_i32"
            | "ds_min_u32"
            | "ds_max_u32"
    )
}

/// An address as a linear form: `tid · thread index + Σ coefficient · scalar + k`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Lin {
    tid: [i64; 3],
    /// Scalar values and their coefficients, sorted, without zeros.
    sym: Vec<(u32, i64)>,
    k: i64,
}

impl Lin {
    fn konst(k: i64) -> Self {
        Lin { tid: [0; 3], sym: Vec::new(), k }
    }

    fn add(&self, o: &Lin, sign: i64) -> Lin {
        let mut sym: HashMap<u32, i64> = self.sym.iter().copied().collect();
        for &(v, c) in &o.sym {
            *sym.entry(v).or_default() += sign * c;
        }
        let mut sym: Vec<(u32, i64)> = sym.into_iter().filter(|s| s.1 != 0).collect();
        sym.sort_unstable();
        Lin {
            tid: [0, 1, 2].map(|i| self.tid[i] + sign * o.tid[i]),
            sym,
            k: self.k.wrapping_add(sign.wrapping_mul(o.k)),
        }
    }

    fn scale(&self, m: i64) -> Lin {
        Lin {
            tid: self.tid.map(|t| t * m),
            sym: self.sym.iter().map(|&(v, c)| (v, c * m)).filter(|s| s.1 != 0).collect(),
            k: self.k.wrapping_mul(m),
        }
    }

    fn uniform(&self) -> bool {
        self.tid == [0; 3]
    }
}

/// Linear forms of VGPR values, with the instructions that write them.
pub(super) struct Addresses<'a> {
    p: &'a Program,
    defs: HashMap<Value, &'a Inst>,
    /// The thread index components on entry (v0, v1, v2), by value.
    tid: HashMap<Value, usize>,
    memo: HashMap<Value, Option<Lin>>,
}

impl<'a> Addresses<'a> {
    pub(super) fn new(p: &'a Program, tid_vgprs: u8) -> Self {
        let mut defs = HashMap::new();
        for inst in p.blocks.iter().flat_map(|b| &b.insts) {
            for &(_, w) in &inst.writes {
                defs.insert(w, inst);
            }
        }
        let tid = p
            .inputs
            .iter()
            .filter_map(|&(r, v)| match r {
                Reg::V(i) if i < tid_vgprs.min(3) => Some((v, usize::from(i))),
                _ => None,
            })
            .collect();
        Addresses { p, defs, tid, memo: HashMap::new() }
    }

    /// The linear form of an operand of `inst`, if it has one.
    fn operand(&mut self, inst: &Inst, op: &Operand, depth: u32) -> Option<Lin> {
        match *op {
            Operand::Const(c) => crate::resource::inline(c).map(|k| Lin::konst(i64::from(k as i32))),
            Operand::Literal(x) => Some(Lin::konst(i64::from(x as i32))),
            Operand::Scalar { code, .. } => {
                let v = inst.read(Reg::S(code))?;
                Some(Lin { tid: [0; 3], sym: vec![(v.0, 1)], k: 0 })
            }
            Operand::Vector { reg, .. } => {
                let v = inst.read(Reg::V(reg))?;
                self.value(v, depth)
            }
            _ => None,
        }
    }

    fn constant(&mut self, inst: &Inst, op: &Operand) -> Option<i64> {
        let l = self.operand(inst, op, 0)?;
        (l.uniform() && l.sym.is_empty()).then_some(l.k)
    }

    /// The linear form of VGPR value `v`.
    fn value(&mut self, v: Value, depth: u32) -> Option<Lin> {
        if let Some(&i) = self.tid.get(&v) {
            let mut t = [0; 3];
            t[i] = 1;
            return Some(Lin { tid: t, sym: Vec::new(), k: 0 });
        }
        if let Some(l) = self.memo.get(&v) {
            return l.clone();
        }
        if depth > 24 {
            return None;
        }
        let r = self.def(v, depth);
        self.memo.insert(v, r.clone());
        r
    }

    fn def(&mut self, v: Value, depth: u32) -> Option<Lin> {
        let inst = *self.defs.get(&v)?;
        let Fields::Valu(f) = &inst.fields else {
            return None;
        };
        if f.abs != 0 || f.neg != 0 || f.clamp || f.omod != 0 || f.sdwa.is_some() || f.dpp.is_some() || f.opsel != 0 {
            return None;
        }
        // the value is the instruction's first destination dword
        match f.dst {
            Some(Operand::Vector { reg, .. }) if inst.write(Reg::V(reg)) == Some(v) => {}
            _ => return None,
        }
        let src = |l: &mut Self, k: usize| -> Option<Lin> { l.operand(inst, f.src.get(k)?, depth + 1) };
        let k = |l: &mut Self, i: usize| -> Option<i64> { l.constant(inst, f.src.get(i)?) };
        Some(match inst.name() {
            "v_mov_b32" => src(self, 0)?,
            "v_add_nc_u32" | "v_add_u32" | "v_add_co_u32" => src(self, 0)?.add(&src(self, 1)?, 1),
            "v_sub_nc_u32" | "v_sub_co_u32" => src(self, 0)?.add(&src(self, 1)?, -1),
            "v_subrev_nc_u32" | "v_subrev_co_u32" => src(self, 1)?.add(&src(self, 0)?, -1),
            "v_lshlrev_b32" => {
                let sh = k(self, 0)?;
                if !(0..31).contains(&sh) {
                    return None;
                }
                src(self, 1)?.scale(1 << sh)
            }
            "v_lshl_add_u32" => {
                let sh = k(self, 1)?;
                if !(0..31).contains(&sh) {
                    return None;
                }
                src(self, 0)?.scale(1 << sh).add(&src(self, 2)?, 1)
            }
            "v_add_lshl_u32" => {
                let sh = k(self, 2)?;
                if !(0..31).contains(&sh) {
                    return None;
                }
                src(self, 0)?.add(&src(self, 1)?, 1).scale(1 << sh)
            }
            "v_mul_u32_u24" | "v_mul_lo_u32" | "v_mul_i32_i24" => match (k(self, 0), k(self, 1)) {
                (Some(m), _) => src(self, 1)?.scale(m),
                (_, Some(m)) => src(self, 0)?.scale(m),
                _ => return None,
            },
            "v_mad_u32_u24" | "v_mad_i32_i24" => {
                let prod = match (k(self, 0), k(self, 1)) {
                    (Some(m), _) => src(self, 1)?.scale(m),
                    (_, Some(m)) => src(self, 0)?.scale(m),
                    _ => return None,
                };
                prod.add(&src(self, 2)?, 1)
            }
            _ => return None,
        })
    }

    /// Whether VGPR or scalar `op` of `inst` is the same in every thread of the group.
    fn shared(&mut self, inst: &Inst, op: &Operand) -> bool {
        self.operand(inst, op, 0).is_some_and(|l| l.uniform())
    }

    /// Whether lane bit `v` (a compare's result) holds in one thread of the group at most:
    /// an equality of a value unique to each thread with one they all share.
    fn single_thread(&mut self, v: Value, threads: [u32; 3]) -> bool {
        let Some(inst) = self.defs.get(&v).copied() else {
            return false;
        };
        if !matches!(inst.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_u32" | "v_cmpx_eq_i32") {
            return false;
        }
        let Fields::Valu(f) = &inst.fields else {
            return false;
        };
        let (Some(a), Some(b)) = (f.src.first(), f.src.get(1)) else {
            return false;
        };
        let unique = |l: &mut Self, x: &Operand| l.operand(inst, x, 0).is_some_and(|lin| injective(&lin.tid, threads, 1));
        (unique(self, a) && self.shared(inst, b)) || (unique(self, b) && self.shared(inst, a))
    }

    /// The LDS bytes an instruction touches: its address's form and, relative to it,
    /// (offset, size) of each access; whether it writes, and its name if it is a
    /// non-returning commuting integer reduction.
    fn lds_access(&mut self, inst: &Inst) -> Option<(Lin, Vec<(i64, i64)>, bool, Option<&'static str>)> {
        let Fields::Ds { addr, offset0, offset1, gds, .. } = &inst.fields else {
            return None;
        };
        if *gds {
            return None;
        }
        let name = inst.name();
        let addr = match addr {
            Some(a) => self.operand(inst, a, 0)?,
            None => Lin::konst(0),
        };
        let off16 = i64::from(*offset1) << 8 | i64::from(*offset0);
        let size = |n: &str| -> Option<i64> {
            Some(if n.ends_with("_b128") {
                16
            } else if n.ends_with("_b96") {
                12
            } else if n.ends_with("_b64") || n.ends_with("_u64") || n.ends_with("_i64") || n.ends_with("_f64") {
                8
            } else if n.ends_with("_b32") || n.ends_with("_u32") || n.ends_with("_i32") || n.ends_with("_f32") {
                4
            } else if n.contains("_u16") || n.contains("_i16") || n.ends_with("_b16") || n.contains("d16") {
                2
            } else if n.contains("_u8") || n.contains("_i8") || n.ends_with("_b8") {
                1
            } else {
                return None;
            })
        };
        let two = name.starts_with("ds_read2") || name.starts_with("ds_write2");
        let st64 = name.contains("st64");
        let s = size(name)?;
        let parts = if two {
            let unit = s * if st64 { 64 } else { 1 };
            vec![(i64::from(*offset0) * unit, s), (i64::from(*offset1) * unit, s)]
        } else {
            vec![(off16, s)]
        };
        let read = name.starts_with("ds_read") || name.starts_with("ds_load");
        let write = name.starts_with("ds_write") || name.starts_with("ds_store");
        let atomic = !read && !write;
        let commuting = is_commuting_reduction(name).then_some(name);
        Some((addr, parts, write || atomic, commuting))
    }
}

/// Whether `tid · thread index` gives every thread of a group of `threads` its own value, at
/// least `spacing` apart.
fn injective(tid: &[i64; 3], threads: [u32; 3], spacing: i64) -> bool {
    let mut dims: Vec<(i64, i64)> = (0..3)
        .filter(|&i| threads[i] > 1)
        .map(|i| (tid[i].abs(), i64::from(threads[i])))
        .collect();
    if dims.is_empty() {
        return true;
    }
    dims.sort_unstable();
    let mut covered = 0i64;
    for (c, n) in dims {
        if c < covered + spacing.max(1) {
            return false;
        }
        covered += c * (n - 1);
    }
    true
}

/// Whether `b` holds only where atom `a` does: with `a` false, `b` is false (every way to
/// true in the diagram goes through `a` true).
fn implies(st: &Structured, b: Bool, a: Atom) -> bool {
    match st.bools.node(b) {
        None => b == Bool::FALSE,
        Some((x, lo, _)) if x == a => lo == Bool::FALSE,
        Some((_, lo, hi)) => implies(st, lo, a) && implies(st, hi, a),
    }
}

/// Abstract state of a VGPR value modulo 256 bytes for a single console wave (`<= 64` threads).
/// `Col(k)` proves `(value & 0xFF) == (4 * console_lane + k) & 0xFF` for all lanes holding it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LaneCol {
    Top,
    Col(u8),
    Bot,
}

impl LaneCol {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (Self::Col(a), Self::Col(b)) if a == b => Self::Col(a),
            _ => Self::Bot,
        }
    }
}

/// Exact constant operand value (inline integer or 32-bit literal).
fn const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

/// Whether `sites` in a single-console-wave group (`threads.product() <= 64`) all touch a
/// thread-private 4-byte column interleaved at stride 256 bytes (`addr % 256 == 4 * lane + C`,
/// with the same aligned column base `C` across every access in the region, and access size
/// fitting inside that 4-byte column). Such an LDS region is a per-thread stack (e.g. RT BVH
/// traversal): no two threads in the 64-thread group can ever access the same byte, regardless
/// of instruction kind (`ds_read`, `ds_write`, `ds_wrxchg_rtn_b32`, etc.) or wave ordering.
fn per_lane_column_safe(
    p: &Program,
    st: &Structured,
    sites: &[(usize, usize)],
    threads: [u32; 3],
) -> bool {
    let total = threads.iter().try_fold(1u32, |acc, &d| acc.checked_mul(d)).unwrap_or(u32::MAX);
    if total == 0 || total > 64 || sites.is_empty() {
        return false;
    }
    let clean = |f: &crate::gfx10::Valu| {
        f.abs == 0
            && f.neg == 0
            && !f.clamp
            && f.omod == 0
            && f.sdwa.is_none()
            && f.dpp.is_none()
            && f.opsel == 0
    };
    let guard_of = |b: usize, i: usize| st.guards.get(b).and_then(|g| g.get(i)).copied().flatten();
    let mut lane_vals: std::collections::HashSet<Value> = std::collections::HashSet::new();
    let mut mbcnt_lo: std::collections::HashSet<Value> = std::collections::HashSet::new();
    if threads[1] == 1
        && threads[2] == 1
        && let Some(&(_, v0)) = p.inputs.iter().find(|&&(r, _)| r == Reg::V(0))
    {
        lane_vals.insert(v0);
    }
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if guard_of(b, i).is_some() {
                continue;
            }
            let Fields::Valu(f) = &inst.fields else {
                continue;
            };
            if !clean(f) {
                continue;
            }
            let Some(Operand::Vector { reg: dst, .. }) = f.dst else {
                continue;
            };
            let Some(w) = inst.write(Reg::V(dst)) else {
                continue;
            };
            match inst.name() {
                // `v_mbcnt_lo_u32_b32 dst, -1, 0` followed by `v_mbcnt_hi_u32_b32 dst, -1, lo`
                // computes `console_lane` (0..63), unique per thread in a <= 64-thread group.
                "v_mbcnt_lo_u32_b32"
                    if f.src.first() == Some(&Operand::Const(193))
                        && f.src.get(1) == Some(&Operand::Const(128)) =>
                {
                    mbcnt_lo.insert(w);
                }
                "v_mbcnt_hi_u32_b32"
                    if f.src.first() == Some(&Operand::Const(193))
                        && matches!(
                            f.src.get(1),
                            Some(&Operand::Vector { reg, .. })
                                if inst.read(Reg::V(reg)).is_some_and(|v| mbcnt_lo.contains(&v))
                        ) =>
                {
                    lane_vals.insert(w);
                }
                "v_mov_b32"
                    if matches!(
                        f.src.first(),
                        Some(&Operand::Vector { reg, .. })
                            if inst.read(Reg::V(reg)).is_some_and(|v| lane_vals.contains(&v))
                    ) =>
                {
                    lane_vals.insert(w);
                }
                _ => {}
            }
        }
    }
    if lane_vals.is_empty() {
        return false;
    }

    let mut all_lanes: HashMap<Value, LaneCol> = HashMap::new();
    let mut active_only: HashMap<Value, (usize, Option<Bool>, LaneCol)> = HashMap::new();
    for &(_, v) in &p.inputs {
        all_lanes.insert(v, LaneCol::Bot);
    }
    let val_at = |all: &HashMap<Value, LaneCol>,
                  act: &HashMap<Value, (usize, Option<Bool>, LaneCol)>,
                  v: Value,
                  b: usize,
                  g: Option<Bool>|
     -> LaneCol {
        if let Some(&c) = all.get(&v)
            && c != LaneCol::Bot
        {
            return c;
        }
        if g.is_some()
            && let Some(&(ab, ag, ac)) = act.get(&v)
            && ab == b
            && ag == g
        {
            return ac;
        }
        all.get(&v).copied().unwrap_or(LaneCol::Top)
    };
    let op_col = |all: &HashMap<Value, LaneCol>,
                  act: &HashMap<Value, (usize, Option<Bool>, LaneCol)>,
                  inst: &Inst,
                  op: &Operand,
                  b: usize,
                  g: Option<Bool>|
     -> LaneCol {
        match *op {
            Operand::Vector { reg, .. } => inst
                .read(Reg::V(reg))
                .map_or(LaneCol::Bot, |v| val_at(all, act, v, b, g)),
            _ => LaneCol::Bot,
        }
    };
    let is_lane_op = |inst: &Inst, op: &Operand| -> bool {
        matches!(
            *op,
            Operand::Vector { reg, .. }
                if inst.read(Reg::V(reg)).is_some_and(|v| lane_vals.contains(&v))
        )
    };

    let order = crate::ir::reverse_postorder(&p.blocks);
    loop {
        let mut changed = false;
        for &b in &order {
            let block = &p.blocks[b];
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::V(_)) {
                    continue;
                }
                let next = phi
                    .args
                    .iter()
                    .fold(LaneCol::Top, |acc, &a| acc.join(all_lanes.get(&a).copied().unwrap_or(LaneCol::Top)));
                if all_lanes.get(&phi.value).copied().unwrap_or(LaneCol::Top) != next {
                    all_lanes.insert(phi.value, next);
                    changed = true;
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let g = guard_of(b, i);
                let mut computed_for: Option<(Reg, Value, LaneCol)> = None;
                if let Fields::Valu(f) = &inst.fields
                    && clean(f)
                    && let Some(Operand::Vector { reg: dst, .. }) = f.dst
                    && let Some(w) = inst.write(Reg::V(dst))
                {
                    let res = match inst.name() {
                        "v_lshlrev_b32"
                            if f.src.first().and_then(const_u32) == Some(2)
                                && f.src.get(1).is_some_and(|op| is_lane_op(inst, op)) =>
                        {
                            LaneCol::Col(0)
                        }
                        "v_mul_u32_u24" | "v_mul_lo_u32" | "v_mul_i32_i24"
                            if (f.src.first().and_then(const_u32) == Some(4)
                                && f.src.get(1).is_some_and(|op| is_lane_op(inst, op)))
                                || (f.src.get(1).and_then(const_u32) == Some(4)
                                    && f.src.first().is_some_and(|op| is_lane_op(inst, op))) =>
                        {
                            LaneCol::Col(0)
                        }
                        "v_lshl_add_u32"
                            if f.src.first().is_some_and(|op| is_lane_op(inst, op))
                                && f.src.get(1).and_then(const_u32) == Some(2) =>
                        {
                            f.src.get(2).and_then(const_u32).map_or(LaneCol::Bot, |c| LaneCol::Col(c as u8))
                        }
                        "v_mad_u32_u24" | "v_mad_i32_i24"
                            if (f.src.first().and_then(const_u32) == Some(4)
                                && f.src.get(1).is_some_and(|op| is_lane_op(inst, op)))
                                || (f.src.get(1).and_then(const_u32) == Some(4)
                                    && f.src.first().is_some_and(|op| is_lane_op(inst, op))) =>
                        {
                            f.src.get(2).and_then(const_u32).map_or(LaneCol::Bot, |c| LaneCol::Col(c as u8))
                        }
                        "v_mov_b32" => f
                            .src
                            .first()
                            .map_or(LaneCol::Bot, |op| op_col(&all_lanes, &active_only, inst, op, b, g)),
                        "v_add_nc_u32" | "v_add_u32" | "v_add_co_u32" => {
                            match (f.src.first(), f.src.get(1)) {
                                (Some(a), Some(b_op)) => match (const_u32(a), const_u32(b_op)) {
                                    (Some(c), _) => match op_col(&all_lanes, &active_only, inst, b_op, b, g) {
                                        LaneCol::Col(k) => LaneCol::Col(k.wrapping_add(c as u8)),
                                        other => other,
                                    },
                                    (_, Some(c)) => match op_col(&all_lanes, &active_only, inst, a, b, g) {
                                        LaneCol::Col(k) => LaneCol::Col(k.wrapping_add(c as u8)),
                                        other => other,
                                    },
                                    _ => LaneCol::Bot,
                                },
                                _ => LaneCol::Bot,
                            }
                        }
                        "v_sub_nc_u32" | "v_sub_co_u32" => match (f.src.first(), f.src.get(1).and_then(const_u32)) {
                            (Some(a), Some(c)) => match op_col(&all_lanes, &active_only, inst, a, b, g) {
                                LaneCol::Col(k) => LaneCol::Col(k.wrapping_sub(c as u8)),
                                other => other,
                            },
                            _ => LaneCol::Bot,
                        },
                        "v_subrev_nc_u32" | "v_subrev_co_u32" => {
                            match (f.src.first().and_then(const_u32), f.src.get(1)) {
                                (Some(c), Some(b_op)) => match op_col(&all_lanes, &active_only, inst, b_op, b, g) {
                                    LaneCol::Col(k) => LaneCol::Col(k.wrapping_sub(c as u8)),
                                    other => other,
                                },
                                _ => LaneCol::Bot,
                            }
                        }
                        "v_and_b32" => match (f.src.first(), f.src.get(1)) {
                            (Some(a), Some(b_op)) => {
                                let check = |mask: u32, col: LaneCol| match col {
                                    LaneCol::Col(k)
                                        if (mask & 0xFC) == 0xFC && ((mask & 3) == 3 || (k & 3) == 0) =>
                                    {
                                        LaneCol::Col(k)
                                    }
                                    LaneCol::Top => LaneCol::Top,
                                    _ => LaneCol::Bot,
                                };
                                match (const_u32(a), const_u32(b_op)) {
                                    (Some(m), _) => check(m, op_col(&all_lanes, &active_only, inst, b_op, b, g)),
                                    (_, Some(m)) => check(m, op_col(&all_lanes, &active_only, inst, a, b, g)),
                                    _ => LaneCol::Bot,
                                }
                            }
                            _ => LaneCol::Bot,
                        },
                        "v_or_b32" => match (f.src.first(), f.src.get(1)) {
                            (Some(a), Some(b_op)) => match (const_u32(a), const_u32(b_op)) {
                                (Some(c), _) if c & 0xFF == 0 => op_col(&all_lanes, &active_only, inst, b_op, b, g),
                                (_, Some(c)) if c & 0xFF == 0 => op_col(&all_lanes, &active_only, inst, a, b, g),
                                _ => LaneCol::Bot,
                            },
                            _ => LaneCol::Bot,
                        },
                        "v_and_or_b32" => {
                            let low_zero = f.src.first().and_then(const_u32).is_some_and(|m| m & 0xFF == 0)
                                || f.src.get(1).and_then(const_u32).is_some_and(|m| m & 0xFF == 0);
                            if low_zero {
                                f.src
                                    .get(2)
                                    .map_or(LaneCol::Bot, |op| op_col(&all_lanes, &active_only, inst, op, b, g))
                            } else {
                                LaneCol::Bot
                            }
                        }
                        "v_bfe_u32"
                            if f.src.get(1).and_then(const_u32) == Some(0)
                                && f.src.get(2).and_then(const_u32).is_some_and(|w| w >= 8) =>
                        {
                            f.src
                                .first()
                                .map_or(LaneCol::Bot, |op| op_col(&all_lanes, &active_only, inst, op, b, g))
                        }
                        "v_cndmask_b32" => match (f.src.first(), f.src.get(1)) {
                            (Some(a), Some(b_op)) => op_col(&all_lanes, &active_only, inst, a, b, g)
                                .join(op_col(&all_lanes, &active_only, inst, b_op, b, g)),
                            _ => LaneCol::Bot,
                        },
                        _ => LaneCol::Bot,
                    };
                    computed_for = Some((Reg::V(dst), w, res));
                }
                for &(r, w) in &inst.writes {
                    if !matches!(r, Reg::V(_)) {
                        continue;
                    }
                    let (next_all, next_act) = match computed_for {
                        Some((cr, cw, res)) if cr == r && cw == w => {
                            if g.is_some() {
                                let old = inst
                                    .read(r)
                                    .map_or(LaneCol::Bot, |ov| all_lanes.get(&ov).copied().unwrap_or(LaneCol::Top));
                                (res.join(old), Some((b, g, res)))
                            } else {
                                (res, None)
                            }
                        }
                        _ => (LaneCol::Bot, None),
                    };
                    if all_lanes.get(&w).copied().unwrap_or(LaneCol::Top) != next_all {
                        all_lanes.insert(w, next_all);
                        changed = true;
                    }
                    if let Some(na) = next_act
                        && active_only.get(&w).copied() != Some(na)
                    {
                        active_only.insert(w, na);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let size_of = |n: &str| -> Option<u32> {
        if n.starts_with("ds_read2") || n.starts_with("ds_write2") {
            return None;
        }
        Some(if n.ends_with("_b32") || n.ends_with("_u32") || n.ends_with("_i32") || n.ends_with("_f32") {
            4
        } else if n.contains("_u16") || n.contains("_i16") || n.ends_with("_b16") || n.contains("d16") {
            2
        } else if n.contains("_u8") || n.contains("_i8") || n.ends_with("_b8") {
            1
        } else {
            return None;
        })
    };

    let mut common_col: Option<u8> = None;
    for &(b, i) in sites {
        let inst = &p.blocks[b].insts[i];
        let name = inst.name();
        if name.starts_with("ds_swizzle") || name.contains("permute") {
            continue;
        }
        let Fields::Ds { addr: Some(Operand::Vector { reg, .. }), offset0, offset1, gds: false, .. } =
            &inst.fields
        else {
            return false;
        };
        let Some(sz) = size_of(name) else {
            return false;
        };
        let Some(addr_val) = inst.read(Reg::V(*reg)) else {
            return false;
        };
        let LaneCol::Col(k) = val_at(&all_lanes, &active_only, addr_val, b, guard_of(b, i)) else {
            return false;
        };
        let off16 = u32::from(*offset1) << 8 | u32::from(*offset0);
        let eff = k.wrapping_add(off16 as u8);
        if u32::from(eff & 3) + sz > 4 {
            return false;
        }
        let col_base = eff & 0xFC;
        if let Some(prev) = common_col {
            if prev != col_base {
                return false;
            }
        } else {
            common_col = Some(col_base);
        }
    }
    common_col.is_some()
}

/// Whether the LDS accesses `sites` (block, instruction) of one lane-branch region can run
/// without a barrier between the two host waves of a console wave.
pub(super) fn region_safe(
    a: &mut Addresses,
    st: &Structured,
    sites: &[(usize, usize)],
    threads: [u32; 3],
) -> bool {
    let p = a.p;
    // every access runs in one thread at most
    let single = sites.iter().all(|&(b, i)| {
        let cond = [Some(st.reach[b]), st.guards.get(b).and_then(|g| g.get(i).copied().flatten())];
        cond.into_iter().flatten().any(|c| {
            st.bools.support(c).into_iter().any(|atom| match atom {
                Atom::Lane(v) => implies(st, c, atom) && a.single_thread(v, threads),
                _ => false,
            })
        })
    });
    if single {
        return true;
    }
    if per_lane_column_safe(p, st, sites, threads) {
        return true;
    }
    let mut acc = Vec::new();
    for &(b, i) in sites {
        let inst = &p.blocks[b].insts[i];
        let name = inst.name();
        if name.starts_with("ds_swizzle") || name.contains("permute") {
            continue;
        }
        match a.lds_access(inst) {
            Some(x) => acc.push(x),
            None => return false,
        }
    }
    // the bytes an access can touch over all threads
    let bounds = |l: &Lin, parts: &[(i64, i64)]| -> (i64, i64) {
        let lo = parts.iter().map(|p| p.0).min().unwrap_or(0);
        let hi = parts.iter().map(|p| p.0 + p.1).max().unwrap_or(0);
        let (mut min, mut max) = (l.k + lo, l.k + hi);
        for d in 0..3 {
            let span = l.tid[d] * (i64::from(threads[d]) - 1);
            min += span.min(0);
            max += span.max(0);
        }
        (min, max)
    };
    for x in 0..acc.len() {
        for y in x..acc.len() {
            let (la, pa, wa, ca) = &acc[x];
            let (lb, pb, wb, cb) = &acc[y];
            if !(*wa || *wb) || (ca.is_some() && ca == cb) {
                continue;
            }
            if x == y && !*wa {
                continue;
            }
            if la.sym != lb.sym {
                return false;
            }
            let ((a0, a1), (b0, b1)) = (bounds(la, pa), bounds(lb, pb));
            if a1 <= b0 || b1 <= a0 {
                continue;
            }
            // the same per-thread slot: one thread's bytes of both within the spacing
            if la.tid == lb.tid && !la.uniform() {
                let lo = pa.iter().chain(pb.iter()).map(|p| p.0).min().unwrap_or(0);
                let lo = (la.k + lo).min(lb.k + lo);
                let hi = pa
                    .iter()
                    .map(|p| la.k + p.0 + p.1)
                    .chain(pb.iter().map(|p| lb.k + p.0 + p.1))
                    .max()
                    .unwrap_or(0);
                if injective(&la.tid, threads, hi - lo) {
                    continue;
                }
            }
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::injective;

    #[test]
    fn thread_slots() {
        // 64 threads in x, 16 bytes each: apart
        assert!(injective(&[16, 0, 0], [64, 1, 1], 16));
        // 16 bytes each but only 8 apart: overlap
        assert!(!injective(&[8, 0, 0], [64, 1, 1], 16));
        // 8 x 8: x by 4, y by 32 = 8 * 4: every thread its own dword
        assert!(injective(&[4, 32, 0], [8, 8, 1], 4));
        // y by 16 < 8 * 4: rows overlap
        assert!(!injective(&[4, 16, 0], [8, 8, 1], 4));
        // x alone in an 8 x 8 group: threads of one column share it
        assert!(!injective(&[4, 0, 0], [8, 8, 1], 4));
    }

    #[test]
    fn per_lane_strided_lds_stack_proof_accepts_disjoint_and_rejects_aliasing() {
        // Synthesizes a 64-thread wave64 program with a per-lane mod-256 interleaved stack:
        // v1 = (mbcnt(-1) << 2); push at v1, then inside a lane branch pop via ds_wrxchg_rtn_b32
        // at (v1 & mask), adjust by delta, OR high flags `or_flags`, and push again.
        let run = |mask: u32, delta: u32, or_flags: u32, extra_off: u32, threads: [u32; 3]| -> bool {
            let words: Vec<u32> = vec![
                0xD765_0001, 0x0001_00C1, // v_mbcnt_lo_u32_b32 v1, -1, 0
                0xD766_0001, 0x0002_02C1, // v_mbcnt_hi_u32_b32 v1, -1, v1
                0x3402_0282,              // v_lshlrev_b32 v1, 2, v1
                0x7D88_008A,              // v_cmp_gt_u32 vcc, 10, v0
                0xBE8C_246A,              // s_and_saveexec_b64 s[12:13], vcc
                0xBF88_000C,              // s_cbranch_execz +12
                0x3604_02FF, mask,        // v_and_b32 v2, mask, v1
                0xD8B4_0000, 0x0300_0302, // ds_wrxchg_rtn_b32 v3, v2, v3
                0x4A02_02FF, delta,       // v_add_nc_u32 v1, delta, v1
                0x3802_02FF, or_flags,    // v_or_b32 v1, or_flags, v1
                0x3604_02FF, mask,        // v_and_b32 v2, mask, v1
                0xD834_0000 | extra_off, 0x0000_0302, // ds_write_b32 v2, v3 offset:extra_off
                0xBEFE_040C,              // s_mov_b64 exec, s[12:13]
                0xBF81_0000,              // s_endpgm
            ];
            let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let p = crate::ir::build(&code, true, 8).unwrap();
            let st = crate::structure::structure(&p).unwrap();
            let sites: Vec<(usize, usize)> = p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, blk)| {
                    blk.insts
                        .iter()
                        .enumerate()
                        .filter(|(_, inst)| inst.name().starts_with("ds_"))
                        .map(move |(i, _)| (b, i))
                })
                .collect();
            assert_eq!(sites.len(), 2);
            let mut addrs = super::Addresses::new(&p, 1);
            super::region_safe(&mut addrs, &st, &sites, threads)
        };
        // Exact per-lane 256-byte interleaved stack (4092 = 0xFFC, stride 256, high-bit flag): SAFE.
        assert!(run(4092, 256, 0x4_0000, 0, [64, 1, 1]));
        // Negative stride (-256): SAFE.
        assert!(run(4092, (-256i32) as u32, 0, 0, [64, 1, 1]));
        // ORing a low-byte bit (0x4) aliases lanes: REJECTED.
        assert!(!run(4092, 256, 0x4, 0, [64, 1, 1]));
        // Mask 124 (0x7C) clears bit 7, aliasing lane n with lane n+32: REJECTED.
        assert!(!run(124, 256, 0, 0, [64, 1, 1]));
        // Stride +4 shifts into neighbor lane's column: REJECTED.
        assert!(!run(4092, 4, 0, 0, [64, 1, 1]));
        // Offset +4 on second access aliases thread t+1's column: REJECTED.
        assert!(!run(4092, 256, 0, 4, [64, 1, 1]));
        // Multi-wave group (128 threads): console_lane repeats across waves -> REJECTED.
        assert!(!run(4092, 256, 0, 0, [128, 1, 1]));
    }
}
