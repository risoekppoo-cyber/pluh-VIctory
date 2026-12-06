//! Construction of the emitter's state, the code walk (sections, wave shapes, paired
//! halves) and the run over the program's blocks.

use super::*;

impl<'a> Lower<'a> {
    pub(super) fn new(x: &'a Parts<'a>, bad: &'a HashMap<Value, Why>) -> Self {
        let p = x.p;
        let mut phi_at = HashMap::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, phi) in block.phis.iter().enumerate() {
                phi_at.insert(phi.value, (b, i));
            }
        }
        let mut s = Shader::new(x.native.stage == HwStage::Ps);
        s.inputs = x.inputs.clone();
        s.outputs = x.outputs.clone();
        if let StageIo::Ps { db_shader_control, .. } = &x.native.io
            && super::super::early_depth_of(*db_shader_control, &s.outputs, super::super::early_depth())
                == super::super::EarlyDepth::Given
        {
            s.flags |= flags::EARLY_DEPTH;
        }
        // (the signatures stay whole while the program is lowered: rows of 16-bit values and
        // the like are found by the elements around them; what is left out goes at the end)
        let (drop_in, drop_out) = super::super::link::left_out(&x.inputs, &x.outputs);
        let insts = || p.blocks.iter().flat_map(|b| &b.insts);
        let writes_uavs = insts().any(|i| {
            matches!(i.fields, Fields::Image { .. } | Fields::Buffer { .. })
                && (i.name().contains("store") || i.name().contains("atomic"))
        });
        let mut console_lanes = false;
        // LDS accesses get a group barrier each (a console wave split in two host waves)
        let mut split_lds = false;
        // with `split_lds`, LDS accesses in lane branches: the blocks every lane runs, and
        // where the host waves meet around those branches (`lds_meetings`)
        let mut lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)> = None;
        // a console wave64 program in two host waves of 32 (`exchange`)
        let mut exchange: Option<(u32, bool, Vec<bool>)> = None;
        let mut split_wave = false;
        let mut wave_ticket = None;
        let mut paired_ticket: Option<(u32, bool)> = None;
        // its host waves meet per console wave (`with_pair_meetings`): the first counter's dword
        let mut pairs: Option<u32> = None;
        let mut pair_waves = 0;
        let mut pair_barriers = false;
        let lds_order = {
            let all = if PAIR_MEETINGS.get() || loop_atomics_on() {
                lds_order(p, x.st)
            } else {
                LdsOrder::default()
            };
            let looped = if loop_atomics_on() {
                all.looped
            } else {
                HashSet::default()
            };
            if PAIR_MEETINGS.get() {
                LdsOrder {
                    looped,
                    unordered: all.unordered,
                    unstable: all.unstable,
                }
            } else {
                LdsOrder {
                    looped,
                    ..LdsOrder::default()
                }
            }
        };
        let paired = PAIRED.get() && x.native.wave64 && host_max_wave() == 32;
        if let StageIo::Cs(cs) = x.native.io
            && paired
        {
            // (`with_paired_lanes`) a host wave of 32 for each console wave of the group, its
            // threads in a row; the caller has checked that the console's waves are full.
            let waves = cs.threads.iter().product::<u32>().div_ceil(64);
            s.threads = Some([32 * waves, 1, 1]);
            s.lds_dwords = cs.lds_bytes() / 4;
            s.lds_title_dwords = s.lds_dwords;
            if waves > 1 {
                // `paired_wave_base_prologue`'s counter: a dword past the program's LDS, or
                // the program's first where it takes all a host group has (32 KiB).
                let reuse = s.lds_dwords >= 8192;
                let slot = if reuse { 0 } else { s.lds_dwords };
                s.lds_dwords = s.lds_dwords.max(slot + 1);
                paired_ticket = Some((slot, reuse));
            }
            console_lanes = true;
            s.wave_size = Some(32);
        } else if let StageIo::Cs(cs) = x.native.io {
            s.threads = Some(cs.threads);
            s.lds_dwords = cs.lds_bytes() / 4;
            s.lds_title_dwords = s.lds_dwords;
            // A console wave64 program's first-lane read of a value its lanes may not share
            // reads across lanes like the ones below: run in host waves of 32 with no
            // exchange, lanes 32-63 would take lane 32's value, not the console's first lane
            // (`wave_model_tests`).
            let varying_first_lane = x.native.wave64 && strict_halves() && {
                let alike = all_lane_blocks(x.st).map(|all| {
                    lane_uniform(p, x.st, &all, wave_tid(p, x), false, &HashSet::default())
                });
                p.blocks.iter().enumerate().any(|(b, blk)| {
                    blk.insts.iter().any(|i| {
                        i.name() == "v_readfirstlane_b32"
                            && !i.writes.first().is_some_and(|w| x.res.waterfall.reads.contains(&w.1))
                            && matches!(&i.fields, Fields::Valu(v) if matches!(v.src.first(),
                                Some(&Operand::Vector { reg, .. })
                                    if !i.read(Reg::V(reg)).is_some_and(|r| alike.as_ref().is_some_and(|a| a.alike_at(r, b)))))
                    })
                })
            };
            // Code reading other lanes needs the console's wave size and
            // lane order; so do lane masks read as numbers, and LDS shared
            // within one wave, where the console compiler leaves out barriers.
            console_lanes = varying_first_lane
                || insts().any(|i| {
                    let n = i.name();
                    n.starts_with("ds_swizzle")
                        || n.contains("permute")
                        || n.starts_with("v_permlane")
                        || n.starts_with("v_mbcnt")
                        || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                        || matches!(&i.fields, Fields::Valu(v) if v.dpp.is_some())
                        || reads_mask_as_data(x.st, i)
                        || selects_on_mask_data(x.st, i)
                })
                || lane_constant_masks(x.st)
                // (a branch the wave takes together asks the wave)
                || !x.st.wide.is_empty();
            let mut wave = if x.native.wave64 { 64 } else { 32 };
            let group = cs.threads.iter().product::<u32>();
            let one_wave = group <= wave;
            // A host whose waves are at most 32 lanes (NVIDIA) refuses `WaveSize(64)`. A console
            // wave64 program whose cross-lane code stays inside 32-lane halves – DPP rows,
            // `ds_swizzle`, `ds_bpermute`, `v_permlane16` / `v_permlanex16`, which the ISA
            // confines there – runs exactly in waves of 32: the thread relabelling makes each
            // host wave one half of a console wave (lanes 32k..32k+31). Not when it crosses
            // halves (`v_mbcnt`, `v_readlane`, `v_writelane`, `ds_permute`, masks as numbers or
            // lane-constant masks), nor when LDS may be shared within the console wave without
            // barriers (a group over 32 threads with LDS): those still need 64-lane waves.
            if wave == 64 && host_max_wave() == 32 && (console_lanes || one_wave && s.lds_dwords > 0) {
                let crosses = varying_first_lane
                    || insts().any(|i| {
                        let n = i.name();
                        n.starts_with("v_mbcnt")
                            || matches!(n, "v_readlane_b32" | "v_writelane_b32")
                            || n.starts_with("ds_permute")
                            || reads_mask_as_data(x.st, i)
                    })
                    || lane_constant_masks(x.st)
                    || !x.st.wide.is_empty();
                if !crosses && (s.lds_dwords == 0 || group <= 32) {
                    wave = 32;
                } else {
                    // (Groups of several console waves too: each console wave is two host
                    // waves, which exchange through their own pair of dwords.)
                    // LDS the console shares within its one wave without barriers: split into
                    // two waves of 32, a group barrier before every LDS access keeps their order
                    // – where every thread of the group gets there (no lane branch around it,
                    // no guard), else a barrier would hang the group
                    // (with console waves meeting on their own, only the accesses whose order
                    // counts: [`LdsOrder`])
                    let lds = |b: usize, k: usize, i: &Inst| {
                        matches!(i.fields, Fields::Ds { .. })
                            && !(i.name().starts_with("ds_swizzle") || i.name().contains("permute"))
                            && !lds_order.unordered.contains(&(b, k))
                    };
                    if let Some(all) = all_lane_blocks(x.st) {
                        let ok = p.blocks.iter().enumerate().all(|(b, blk)| {
                            blk.insts.iter().enumerate().all(|(k, inst)| {
                                !lds(b, k, inst) || all.get(b).copied().unwrap_or(false)
                            })
                        });
                        let mut lds_ok = !(s.lds_dwords > 0 && group > 32) || ok;
                        if !lds_ok
                            && let Some(meet) = lds_meetings(
                                p,
                                x.st,
                                &all,
                                cs.threads,
                                cs.thread_id_vgprs(),
                                &lds_order.unordered,
                            )
                        {
                            lds_meet = Some((all.clone(), meet));
                            lds_ok = true;
                        }
                        if !lds_ok {
                            // (the blocks whose LDS accesses not every lane runs: with the
                            // branches around them taken wave-wide they get their barriers)
                            for (b, blk) in p.blocks.iter().enumerate() {
                                if !all.get(b).copied().unwrap_or(false)
                                    && blk.insts.iter().enumerate().any(|(k, inst)| lds(b, k, inst))
                                {
                                    need(b);
                                }
                            }
                        }
                        if lds_ok {
                            wave = 32;
                            split_lds = s.lds_dwords > 0 && group > 32;
                            if crosses {
                                // lanes 32..63 are the other host wave: masks, lane reads and lane
                                // numbers go through two exchange dwords past the program's LDS
                                exchange = Some((s.lds_dwords, group <= 32, all));
                                s.lds_dwords += 2 * group.div_ceil(64);
                            }
                        }
                    }
                }
                // `VICTORY_WAVE_WHY=1`: why a program keeps 64-lane waves (one line per reason)
                if wave == 64 && std::env::var_os("VICTORY_WAVE_WHY").is_some() {
                    let mut why: Vec<&str> = Vec::new();
                    for i in insts() {
                        let n = i.name();
                        let r = if n.starts_with("v_mbcnt") {
                            "v_mbcnt"
                        } else if n == "v_readlane_b32" {
                            "v_readlane"
                        } else if n == "v_writelane_b32" {
                            "v_writelane"
                        } else if n.starts_with("ds_permute") {
                            "ds_permute"
                        } else if reads_mask_as_data(x.st, i) {
                            "mask as data"
                        } else {
                            continue;
                        };
                        if !why.contains(&r) {
                            why.push(r);
                        }
                    }
                    if lane_constant_masks(x.st) {
                        why.push("lane-constant mask");
                    }
                    if s.lds_dwords > 0 && group > 32 {
                        why.push("LDS in a group over 32");
                        match all_lane_blocks(x.st) {
                            None => why.push("an indirect exit"),
                            Some(all)
                                if lds_meetings(
                                    p,
                                    x.st,
                                    &all,
                                    cs.threads,
                                    cs.thread_id_vgprs(),
                                    &lds_order.unordered,
                                )
                                .is_none() =>
                            {
                                why.push("an LDS read and write in one lane-branch region")
                            }
                            Some(_) => {}
                        }
                    }
                    why.sort_unstable();
                    eprintln!("WAVE64-WHY group={group} lds={} [{}]", s.lds_dwords > 0, why.join(", "));
                }
            }
            split_wave = wave == 32 && x.native.wave64;
            let [_, y, z] = cs.threads;
            let tiled = (y != 1 || z != 1) && s.lds_dwords < HOST_LDS_DWORDS && ticket_on();
            if console_lanes && group > wave && (split_wave || tiled) {
                wave_ticket = Some(s.lds_dwords);
                s.lds_dwords += 1;
            }
            if split_wave
                && PAIR_MEETINGS.get()
                && group > 64
                && group.is_multiple_of(64)
                && (split_lds || exchange.is_some())
            {
                // a counter per console wave, then two exchange buffers of four dwords each
                // (as group barriers: the buffers only)
                pairs = Some(s.lds_dwords);
                pair_waves = group / 64;
                pair_barriers = super::super::pair_meetings_barrier();
                s.lds_dwords += if pair_barriers { 8 } else { 9 } * pair_waves;
                if wave_ticket.is_none() {
                    wave_ticket = Some(s.lds_dwords);
                    s.lds_dwords += 1;
                }
            }
            if console_lanes || one_wave && s.lds_dwords > 0 {
                s.wave_size = Some(wave);
            }
        }
        // The title's barriers a thread of the group may never reach, which
        // leaves the others waiting on the host: those in blocks some lanes
        // do not run, and all of them in a program with a loop closed by a
        // plain jump (a lane still in it at the iteration limit leaves the
        // program there, `abort_block`).
        let fence_only: HashSet<usize> = if insts().any(|i| i.name() == "s_barrier") {
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut place = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                place[b] = n;
            }
            let back = |from: usize, to: usize| {
                let at = |b: usize| place.get(b).copied().unwrap_or(usize::MAX);
                at(from) != usize::MAX && at(to) <= at(from)
            };
            let cut_short = x
                .st
                .exits
                .iter()
                .enumerate()
                .any(|(b, e)| matches!(*e, LaneExit::Jump(t) if back(b, t)));
            // (with console waves meeting on their own, a branch one takes wave-wide may be
            // taken another way by the others)
            let all = all_lane_blocks_of(x.st, pairs.is_some());
            (0..p.blocks.len())
                .filter(|&b| p.blocks[b].insts.iter().any(|i| i.name() == "s_barrier"))
                .filter(|&b| {
                    cut_short
                        || all
                            .as_ref()
                            .is_none_or(|all| !all.get(b).copied().unwrap_or(false))
                })
                .collect()
        } else {
            HashSet::default()
        };
        let mut no_barrier = HashSet::default();
        if let StageIo::Ms(ms) = &x.native.io {
            s.prims = x.prims.clone();
            s.threads = Some([ms.threads, 1, 1]);
            s.lds_dwords = ms.lds_bytes.div_ceil(4);
            s.lds_title_dwords = s.lds_dwords;
            s.mesh = Some(super::super::shader::Mesh {
                max_vertices: ms.max_vertices,
                max_primitives: ms.max_primitives,
                topology: ms.topology,
            });
            // Barriers order the lanes' LDS accesses; the console's
            // allocation request needs them too, but the host does not. One
            // lane sends that request, and what it dominates (the path for
            // counts out of range) runs in that lane alone, so its barrier
            // would hang the host.
            let order = crate::ir::reverse_postorder(&p.blocks);
            let mut index = vec![usize::MAX; p.blocks.len()];
            for (n, &b) in order.iter().enumerate() {
                index[b] = n;
            }
            let idom = crate::ir::idoms(&p.blocks, &order, &index);
            let alloc: Vec<usize> = (0..p.blocks.len())
                .filter(|&b| {
                    p.blocks[b].insts.iter().any(|i| {
                        i.name() == "s_sendmsg"
                            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == GS_ALLOC_REQ)
                    })
                })
                .collect();
            for &b in &order {
                let mut d = b;
                let dominated = loop {
                    if alloc.contains(&d) {
                        break true;
                    }
                    if idom[d] == d || idom[d] == usize::MAX {
                        break false;
                    }
                    d = idom[d];
                };
                if ms.lds_bytes == 0 || dominated {
                    no_barrier.insert(b);
                }
            }
        }
        Lower {
            s,
            x,
            bad,
            lane_fail: HashMap::default(),
            vals: HashMap::default(),
            floats: HashMap::default(),
            block: vec![None; p.blocks.len()],
            cur: 0,
            bools: HashMap::default(),
            lane_bits: HashMap::default(),
            phi_at,
            mask_phis: HashMap::default(),
            pending_masks: Vec::new(),
            data_phis: Vec::new(),
            read_phis: HashSet::default(),
            stale: HashSet::default(),
            coherent: HashSet::default(),
            root_copy: None,
            page_there: None,
            ordered: if x.native.stage == HwStage::Ps {
                ordered_section(p)
            } else {
                HashSet::default()
            },
            params: x.res.params.iter().map(|&(v, p, d)| (v, (p, d))).collect(),
            user_data: None,
            user_reads: BTreeMap::new(),
            samplers: Vec::new(),
            descriptors: x
                .res
                .descriptors
                .iter()
                .map(|d| ((d.site, d.role == Role::Sampler), &d.source))
                .collect(),
            scalar: x.res.scalar.iter().copied().collect(),
            exports: x.io.exports.iter().map(|e| (e.site, e)).collect(),
            interps: {
                let mut m: HashMap<Site, &Interp> = x.io.interps.iter().map(|(s, i)| (*s, i)).collect();
                // A first half whose result is also read as data (an f16 second half keeps
                // the other half of its dst, PS_DeferredTextured): evaluated as the pair it
                // starts. Approximate for those other bits (P0 + i P10 on the console); a
                // first half only the second half reads is gone before lowering.
                // Only in the second translation of a program the first
                // one refused for it ([`with_first_half_pairs`]).
                if FIRST_HALF_PAIRS.get() && std::env::var_os("VICTORY_FIRST_HALF").is_none_or(|v| v != "0") {
                    for (_, i) in &x.io.interps {
                        if let Interp::Interpolated { first, .. } = i {
                            for s in first {
                                m.entry(*s).or_insert(i);
                            }
                        }
                    }
                }
                m
            },
            handles: HashMap::default(),
            strides: HashMap::default(),
            edges: HashMap::default(),
            exported: vec![false; p.blocks.len()],
            rpo: vec![usize::MAX; p.blocks.len()],
            tail: vec![None; p.blocks.len()],
            writes_uavs,
            src0: None,
            console_lanes,
            split_lds,
            lds_meet,
            local: exchange.is_some() && LOCAL_WAVES.get(),
            local_ok: false,
            local_any: LOCAL_ANY.get(),
            unequal_loops: match (&exchange, &x.native.io) {
                (Some(_), StageIo::Cs(cs))
                    if LOCAL_WAVES.get() && cs.threads.iter().product::<u32>() <= 64 =>
                {
                    unequal_loop_blocks(p, x.st)
                }
                _ => Vec::new(),
            },
            group_every: match (&exchange, &x.native.io) {
                (Some(_), StageIo::Cs(cs))
                    if strict_halves()
                        && pairs.is_none()
                        && cs.threads.iter().product::<u32>() > 64 =>
                {
                    super::super::group_uniform::blocks(p, x.st, x.native, x.res).map_or_else(
                        || vec![false; p.blocks.len()],
                        |c| c.iter().map(Option::is_none).collect(),
                    )
                }
                _ => Vec::new(),
            },
            uniform: match &exchange {
                Some((_, false, all)) if !LOCAL_WAVES.get() => lane_uniform(
                    p,
                    x.st,
                    all,
                    wave_tid(p, x),
                    split_lds && super::super::group_sync() != 0,
                    &lds_order.unstable,
                ),
                _ => LaneUniform::default(),
            },
            own_bits: match &exchange {
                Some((_, false, _)) if !LOCAL_WAVES.get() && own_bits_on() => {
                    super::super::own_bits::find(p, x.st, std::env::var_os("VICTORY_WAVE_WHY").is_some())
                }
                _ => Default::default(),
            },
            exchange,
            clane: None,
            pair: None,
            split_wave,
            wave_ticket,
            console_flat: None,
            partial_active: None,
            pairs,
            meeting: None,
            lds_unordered: lds_order.unordered.clone(),
            lds_looped: lds_order.looped.clone(),
            pair_waves,
            pair_base: None,
            pair_barriers,
            parity: None,
            parity_in: vec![None; p.blocks.len()],
            parity_out: vec![None; p.blocks.len()],
            waits: Vec::new(),
            flat: None,
            sums64: HashMap::default(),
            no_barrier,
            fence_only,
            half_outputs: half_outputs(&x.native.io, &x.outputs),
            mask_data: match x.native.stage {
                HwStage::Cs => MaskData::Console,
                HwStage::Ps | HwStage::Vs => MaskData::Host,
                _ => MaskData::None,
            },
            mask_ok: false,
            ballots: HashMap::default(),
            balloting: HashSet::default(),
            def_block: p
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, block)| {
                    block
                        .insts
                        .iter()
                        .flat_map(move |i| i.writes.iter().map(move |w| (w.1, b)))
                        .chain(block.phis.iter().map(move |phi| (phi.value, b)))
                })
                .collect(),
            cur_ir: 0,
            sections: HashMap::default(),
            section_out: HashSet::default(),
            code_table: None,
            counters: HashMap::default(),
            abort: None,
            value_uses: {
                let max_val = p
                    .inputs
                    .iter()
                    .map(|i| i.1)
                    .chain(p.blocks.iter().flat_map(|b| {
                        b.phis
                            .iter()
                            .flat_map(|phi| {
                                std::iter::once(phi.value).chain(phi.args.iter().copied())
                            })
                            .chain(b.insts.iter().flat_map(|i| {
                                i.reads
                                    .iter()
                                    .map(|r| r.1)
                                    .chain(i.writes.iter().map(|w| w.1))
                            }))
                    }))
                    .map(|v| v.0 as usize + 1)
                    .max()
                    .unwrap_or(0);
                let mut uses = vec![0u8; max_val];
                for block in &p.blocks {
                    for phi in &block.phis {
                        for &a in &phi.args {
                            uses[a.0 as usize] |= USE_PHI;
                        }
                    }
                    for inst in &block.insts {
                        let name = inst.name();
                        let is_sop_valu =
                            matches!(inst.fields, Fields::Sop { .. } | Fields::Valu(_));
                        const BFE_HEIGHT_IMM: u32 = 16 << 16 | 14;
                        let is_bfe_height = name == "s_bfe_u32"
                            && matches!(&inst.fields, Fields::Sop { src, .. }
                                if matches!(src.get(1), Some(Operand::Literal(BFE_HEIGHT_IMM))));
                        let is_move = is_sop_valu
                            && matches!(
                                name,
                                "s_mov_b32"
                                    | "s_mov_b64"
                                    | "v_mov_b32"
                                    | "v_readfirstlane_b32"
                                    | "v_readlane_b32"
                                    | "v_writelane_b32"
                                    | "v_cndmask_b32"
                            );
                        let is_arith = is_sop_valu
                            && !is_move
                            && !(name.starts_with("v_cmp") || name.starts_with("s_cmp"));
                        let bits = USE_INST
                            | if is_sop_valu { USE_SOP_VALU } else { 0 }
                            | if is_bfe_height { USE_BFE_HEIGHT } else { 0 }
                            | if is_arith { USE_ARITH } else { 0 };
                        for &(_, r) in &inst.reads {
                            uses[r.0 as usize] |= bits;
                        }
                    }
                }
                uses
            },
            move_defs: {
                let mut moves: HashMap<Value, Vec<Value>> = HashMap::default();
                for block in &p.blocks {
                    for inst in &block.insts {
                        if !matches!(inst.fields, Fields::Sop { .. } | Fields::Valu(_))
                            || inst.writes.is_empty()
                        {
                            continue;
                        }
                        if !matches!(
                            inst.name(),
                            "s_mov_b32"
                                | "s_mov_b64"
                                | "v_mov_b32"
                                | "v_readfirstlane_b32"
                                | "v_readlane_b32"
                                | "v_writelane_b32"
                                | "v_cndmask_b32"
                        ) {
                            continue;
                        }
                        for &(_, r) in &inst.reads {
                            let dsts = moves.entry(r).or_default();
                            for &(_, w) in &inst.writes {
                                if !dsts.contains(&w) {
                                    dsts.push(w);
                                }
                            }
                        }
                    }
                }
                moves
            },
            load_use: {
                let mut map: HashMap<Site, (Site, u8, bool)> = HashMap::default();
                for d in &x.res.descriptors {
                    if d.role != Role::Resource {
                        continue;
                    }
                    let non_scalar = !matches!(
                        p.blocks[d.site.0].insts[d.site.1].fields,
                        Fields::Smem { .. }
                    );
                    let leaves = d.source.leaves();
                    for (idx, l) in leaves.iter().enumerate() {
                        if let Source::Loaded { load, first } = **l {
                            if leaves[..idx].iter().any(|prev| {
                                matches!(**prev, Source::Loaded { load: pl, .. } if pl == load)
                            }) {
                                continue;
                            }
                            match map.get_mut(&load) {
                                None => {
                                    map.insert(load, (d.site, first, non_scalar));
                                }
                                Some(cur) if !cur.2 && non_scalar => {
                                    *cur = (d.site, first, true);
                                }
                                Some(_) => {}
                            }
                        }
                    }
                }
                map.into_iter().map(|(k, (s, f, _))| (k, (s, f))).collect()
            },
            twin_loads: {
                let mut map: HashMap<AddrKey, Vec<Site>> = HashMap::default();
                for &(s, a) in &x.res.scalar {
                    map.entry((a.param, a.offset, a.dynamic.map(|v| v.0)))
                        .or_default()
                        .push(s);
                }
                map
            },
            sampler_loads: {
                let mut set = HashSet::default();
                for d in &x.res.descriptors {
                    if d.role == Role::Sampler {
                        for l in d.source.leaves() {
                            if let Source::Loaded { load, .. } = *l {
                                set.insert(load);
                            }
                        }
                    }
                }
                set
            },
            lane_copied_sites: x.res.lane_copied.iter().copied().collect(),
            counter_entries: HashSet::default(),
            drop_in,
            drop_out,
            paired_ticket,
            paired_base: None,
            twin: paired.then(Box::default),
            upper: false,
            lds_last: None,
            lane_scalars: if paired {
                lane_scalars(p, x.res)
            } else {
                HashSet::default()
            },
        }
    }

    /// Element `id` of the inputs (`input`) or the vertex outputs as the finished signature
    /// numbers it, without those left out ([`super::super::link`]).
    pub(super) fn sig_id(&self, input: bool, id: usize) -> u32 {
        let drop = if input { &self.drop_in } else { &self.drop_out };
        (id - drop.iter().take(id).filter(|&&d| d).count()) as u32
    }

    /// The paired form: makes the other console lane of this thread the one being lowered.
    pub(super) fn swap_lanes(&mut self) {
        let Some(t) = self.twin.as_deref_mut() else {
            return;
        };
        std::mem::swap(&mut self.vals, &mut t.vals);
        std::mem::swap(&mut self.floats, &mut t.floats);
        std::mem::swap(&mut self.bools, &mut t.bools);
        std::mem::swap(&mut self.lane_bits, &mut t.lane_bits);
        std::mem::swap(&mut self.lane_fail, &mut t.lane_fail);
        std::mem::swap(&mut self.mask_phis, &mut t.mask_phis);
        std::mem::swap(&mut self.pending_masks, &mut t.pending_masks);
        std::mem::swap(&mut self.data_phis, &mut t.data_phis);
        std::mem::swap(&mut self.handles, &mut t.handles);
        std::mem::swap(&mut self.strides, &mut t.strides);
        std::mem::swap(&mut self.clane, &mut t.clane);
        self.upper = !self.upper;
    }

    /// The paired form: `f` for each console lane of this thread, the lower one first; the lane
    /// being lowered stays the same.
    pub(super) fn both<T>(&mut self, mut f: impl FnMut(&mut Self) -> Result<T, Why>) -> Result<[T; 2], Why> {
        let was = self.upper;
        if was {
            self.swap_lanes();
        }
        let lo = f(self);
        self.swap_lanes();
        let hi = f(self);
        if !was {
            self.swap_lanes();
        }
        Ok([lo?, hi?])
    }

    /// The paired form: `lo` as the lower lane's value of `v`, `hi` as the upper lane's.
    pub(super) fn put_lanes(&mut self, v: Value, lo: Val, hi: Val) {
        let (mine, other) = if self.upper { (hi, lo) } else { (lo, hi) };
        self.vals.insert(v, mine);
        if let Some(t) = self.twin.as_deref_mut() {
            t.vals.insert(v, other);
        }
    }

    /// The dword of the program's code at byte `byte` (a constant table
    /// the compiler appends to the code), as an internal constant array.
    // shortcut: an index outside the table reads its last dword (the
    // console would read whatever memory follows the code).
    pub(super) fn code_dword(&mut self, byte: V) -> Result<V, Why> {
        let (g, base, len) = match self.code_table {
            Some(t) => t,
            None => {
                let addresses: Vec<&Address> = self
                    .x
                    .res
                    .scalar
                    .iter()
                    .map(|s| &s.1)
                    .chain(self.x.res.descriptors.iter().flat_map(|d| {
                        d.source.leaves().into_iter().filter_map(|l| match l {
                            Source::Built { address, .. } => Some(address),
                            _ => None,
                        })
                    }))
                    .filter(|a| a.param == CODE)
                    .collect();
                let lowest = addresses
                    .iter()
                    .map(|a| a.offset & !3)
                    .min()
                    .ok_or("a code table")?;
                let first = code_table_start(self.x.p, &addresses, lowest);
                let code = &self.x.native.code;
                let words: Vec<u32> = code
                    .get(first as usize..)
                    .ok_or("a code table past the code")?
                    .chunks(4)
                    .map(|c| {
                        let mut w = [0u8; 4];
                        w[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(w)
                    })
                    .collect();
                if words.is_empty() {
                    return Err("a code table past the code");
                }
                let elems: Vec<V> = words.iter().map(|&w| self.s.m.i32(w)).collect();
                let arr = self.s.m.array(words.len() as u32, self.s.t.i32);
                let init = self.s.m.aggregate(arr, &elems);
                let g = self.s.m.constant_global("code", init);
                let t = (g, first, words.len() as u32);
                self.code_table = Some(t);
                t
            }
        };
        let c = self.cur;
        let k = self.s.m.i32(base);
        let rel = self.s.m.bin(c, Bin::Sub, byte, k);
        let two = self.s.m.i32(2);
        let index = self.s.m.bin(c, Bin::LShr, rel, two);
        let last = self.s.m.i32(len - 1);
        let over = self.s.m.cmp(c, pred::IUGT, index, last);
        let index = self.s.m.select(c, over, last, index);
        let at = self.s.m.element(c, g, index);
        Ok(self.s.m.load(c, at))
    }

    /// A global memory load (`global_load_*`): from the program's constant
    /// table, or from a root SRV at the address the title sets.
    pub(super) fn flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Flat { dst, .. } = &inst.fields else {
            unreachable!()
        };
        self.root_copy = None;
        let name = inst.name();
        if self.scalar.get(&(b, i)).is_some_and(|a| a.param == MEMORY) {
            return self.memory_flat(inst, b, i);
        }
        let rest = name
            .strip_prefix("global_load_")
            .ok_or("a global memory write")?;
        let (n, sub) = match rest {
            "dword" => (1, None),
            "dwordx2" => (2, None),
            "dwordx3" => (3, None),
            "dwordx4" => (4, None),
            "ubyte" => (1, Some((8, false))),
            "sbyte" => (1, Some((8, true))),
            "ushort" => (1, Some((16, false))),
            "sshort" => (1, Some((16, true))),
            _ => return Err(name),
        };
        let a = *self
            .scalar
            .get(&(b, i))
            .ok_or("an untracked global address")?;
        let guard = self.memory_guard(b, i)?;
        let Some(Operand::Vector { reg, .. }) = *dst else {
            return Err("a global load result");
        };
        let c = self.cur;
        let mut off = self.s.m.i32(a.offset);
        if let Some(d) = a.dynamic {
            let d = self.i32_of(d)?;
            off = self.s.m.bin(c, Bin::Add, off, d);
        }
        let h = if a.param == CODE {
            None
        } else {
            let src = Source::Built {
                address: a,
                bits: 0,
                words: [0, 0],
            };
            if let Some(bias) = self.root_bias(a.param) {
                off = self.s.m.bin(c, Bin::Add, off, bias);
            }
            match self.root_memory(&src, off, guard, false) {
                Some((h, byte)) => {
                    off = byte;
                    Some(h)
                }
                None => Some(self.handle((b, i), &src, false, (11, 0))?),
            }
        };
        let c = self.cur;
        let dword = |l: &mut Self, byte: V| -> Result<V, Why> {
            match h {
                None => l.code_dword(byte),
                Some(h) => {
                    let c = l.cur;
                    let (u, mask, al) = (l.s.m.undef(l.s.t.i32), l.s.m.i8(1), l.s.m.i32(4));
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, byte, u, mask, al],
                    );
                    let x = l.s.m.extract(c, r, 0);
                    Ok(l.as_int(x))
                }
            }
        };
        for k in 0..n {
            let x = match sub {
                None => {
                    let four = self.s.m.i32(4 * k);
                    let at = self.s.m.bin(c, Bin::Add, off, four);
                    dword(self, at)?
                }
                Some((width, signed)) => {
                    // shortcut: the field is taken not to cross a dword.
                    let (not3, three) = (self.s.m.i32(!3), self.s.m.i32(3));
                    let at = self.s.m.bin(c, Bin::And, off, not3);
                    let w = dword(self, at)?;
                    let byte = self.s.m.bin(c, Bin::And, off, three);
                    let sh = self.s.m.bin(c, Bin::Shl, byte, three);
                    let x = self.s.m.bin(c, Bin::LShr, w, sh);
                    let left = self.s.m.i32(32 - width);
                    let x = self.s.m.bin(c, Bin::Shl, x, left);
                    self.s
                        .m
                        .bin(c, if signed { Bin::AShr } else { Bin::LShr }, x, left)
                }
            };
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

    /// Finds the whole-wave sections and the values they leave.
    pub(super) fn find_sections(&mut self) {
        let p = self.x.p;
        let mut inside: HashMap<Value, (usize, usize, usize)> = HashMap::default();
        for b in 0..p.blocks.len() {
            let found = super::super::wave::sections(p, b);
            for (&start, sec) in &found {
                for i in start + 1..sec.end {
                    for &(_, w) in &p.blocks[b].insts[i].writes {
                        inside.insert(w, (b, start, sec.end));
                    }
                }
            }
            if !found.is_empty() {
                self.sections.insert(b, found);
            }
        }
        if inside.is_empty() {
            return;
        }
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                self.section_out
                    .extend(phi.args.iter().filter(|a| inside.contains_key(a)));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, r) in &inst.reads {
                    if let Some(&(sb, start, end)) = inside.get(&r)
                        && !(sb == b && i > start && i < end)
                    {
                        self.section_out.insert(r);
                    }
                }
            }
        }
    }

    /// An instruction inside a whole-wave section: the values that leave
    /// the section are made from what the simulation found them to be.
    pub(super) fn section_inst(&mut self, b: usize, i: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let val = if self.section_out.contains(&w) {
                let shape = self.sections[&b][&start].shapes.get(&w).copied();
                let own = self.own_bits.totals.contains(&w);
                match shape.ok_or(UNKNOWN).and_then(|sh| self.shape(sh, own)) {
                    Ok(x) => Val::I32(x),
                    Err(why) => Val::Missing(why),
                }
            } else {
                Val::Missing(UNKNOWN)
            };
            self.vals.insert(w, val);
        }
    }

    /// [`Self::section_inst`] in the paired form: a value over the wave's lanes takes both
    /// lanes of every thread ([`Self::paired_shape`]), a lane's own value each lane's.
    pub(super) fn paired_section_inst(&mut self, b: usize, i: usize, start: usize) {
        use super::super::wave::Shape;
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[i];
        for &(_, w) in &inst.writes {
            let shape = match self.section_out.contains(&w) {
                true => self.sections[&b][&start].shapes.get(&w).copied(),
                false => None,
            };
            let made = match shape {
                None => Err(UNKNOWN),
                Some(sh @ (Shape::Active(..) | Shape::Prefix(..) | Shape::Sum64 { .. })) => {
                    self.paired_shape(sh)
                }
                Some(sh) => self.both(|l| l.shape(sh, false)),
            };
            match made {
                Ok([lo, hi]) => self.put_lanes(w, Val::I32(lo), Val::I32(hi)),
                Err(why) => self.put_lanes(w, Val::Missing(why), Val::Missing(why)),
            }
        }
    }

    /// A value a whole-wave section leaves, as DXIL wave operations over the
    /// host's active lanes: the console's result with console lanes; on
    /// another wave size, what the HLSL wave operation the console compiler
    /// expanded gives on that wave.
    ///
    /// `own`: a wave OR that only steers a loop over each lane's own bits
    /// ([`super::super::own_bits`]); where two host waves cannot exchange their halves' ORs it is
    /// this host wave's.
    pub(super) fn shape(&mut self, shape: super::super::wave::Shape, own: bool) -> Result<V, Why> {
        use super::super::wave::{Op, Shape};
        let (op, src, mask, ident, prefix) = match shape {
            Shape::K(k) => return Ok(self.s.m.i32(k)),
            Shape::Value(v) => return self.i32_of(v),
            Shape::Sum64 { high, lo, hi, mask } => {
                return self.sum64(lo, hi, mask).map(|d| d[usize::from(high)]);
            }
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::Masked(src, mask, ident) => {
                let c = self.cur;
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = self.boolean(m, c)?;
                let on = self.launched(c, on, mask);
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                return Ok(self.s.m.select(c, on, x, id));
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                (op, src, mask, ident, Some(inclusive))
            }
        };
        // Mesh: no host wave size can be declared, so a reduction is over this host wave
        // only. A minimum or maximum is taken that way: the compiler's "next distinct
        // value" loop (the wave's minimum, then the lanes that hold it) serves every
        // lane however the lanes are divided into waves. A sum, a bit reduction or a
        // prefix would be of part of a console wave: still refused.
        if self.mask_data == MaskData::None
            && (prefix.is_some()
                || !matches!(
                    op,
                    Op::MinU | Op::MaxU | Op::MinI | Op::MaxI | Op::MinF | Op::MaxF
                ))
        {
            return Err("a wave reduction in a mesh shader");
        }
        let c = self.cur;
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let on = self.boolean(m, c)?;
        let on = self.launched(c, on, mask);
        let x = self.i32_of(src)?;
        let id = self.s.m.i32(ident);
        let x = self.s.m.select(c, on, x, id);
        self.s.flags |= flags::WAVE_OPS;
        if op == Op::AddH {
            return match prefix {
                Some(_) => Err("a wave prefix of an operation other than a sum"),
                None => self.half_sum(x),
            };
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let arg = if float { self.as_float(x) } else { x };
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        let r = self.host_wave_op(op, arg, float, prefix)?;
        // two host waves of 32 hold the console's 64 lanes: their results combine
        let r = if self.local || self.exchange.as_ref().is_some_and(|e| e.1) {
            // this host wave's own result (and prefix): each wave on its own, or a group of
            // 32 threads or fewer, which one host wave holds whole (combining with the 0 a
            // missing half "gives" broke AND, MIN and signed MAX)
            r
        } else if own && prefix.is_none() && op == Op::Or && !self.all_lanes(self.cur_ir) {
            // each thread walks the bits of this value and works only at its own, which the
            // host wave's OR holds: the same run as with the console wave's OR
            r
        } else if self.exchange.is_some() {
            if !self.all_lanes(self.cur_ir) {
                need(self.cur_ir);
                return Err("a wave reduction where not every lane runs");
            }
            let bits = |l: &mut Self, v: V| if float { l.as_int(v) } else { v };
            let back = |l: &mut Self, v: V| if float { l.as_float(v) } else { v };
            match prefix {
                Some(_) => {
                    // the upper half adds the lower half's total to its prefix
                    let (k0, ku) = (self.s.m.i8(0), self.s.m.i8(u8::from(!float)));
                    let total = self.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, k0, ku]);
                    let tb = bits(self, total);
                    let c = self.cur;
                    let (lo, _) = self.exchange_halves(c, tb)?;
                    let c = self.cur;
                    let lo = back(self, lo);
                    let cl = self.console_lane();
                    let k32 = self.s.m.i32(32);
                    let upper = self.s.m.cmp(c, pred::IUGE, cl, k32);
                    let zero = if float { self.s.m.f32(0) } else { self.s.m.i32(0) };
                    let add = self.s.m.select(c, upper, lo, zero);
                    self.s.m.bin(c, Bin::Add, r, add)
                }
                None => {
                    let rb = bits(self, r);
                    let c = self.cur;
                    let (lo, hi) = self.exchange_halves(c, rb)?;
                    let (lo, hi) = (back(self, lo), back(self, hi));
                    self.join_halves(op, lo, hi, float)
                }
            }
        } else {
            r
        };
        Ok(if float { self.as_int(r) } else { r })
    }

    /// `op` of `arg` (`float`: a float, else bits) over this host wave's active lanes; with
    /// `prefix` the sum over the lanes below each lane (`Some(true)`: and the lane's own).
    pub(super) fn host_wave_op(
        &mut self,
        op: super::super::wave::Op,
        arg: V,
        float: bool,
        prefix: Option<bool>,
    ) -> Result<V, Why> {
        use super::super::wave::Op;
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let ty = if float { f32t } else { i32t };
        let sfx = if float { "f32" } else { "i32" };
        Ok(match (op, prefix) {
            (Op::AddU | Op::AddF, Some(inclusive)) => {
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    self.s.m.bin(c, Bin::Add, r, arg)
                } else {
                    r
                }
            }
            (_, Some(_)) => return Err("a wave prefix of an operation other than a sum"),
            (Op::Or | Op::And | Op::Xor, None) => {
                let k = self.s.m.i8(match op {
                    Op::And => 0,
                    Op::Or => 1,
                    _ => 2,
                });
                self.s
                    .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
            }
            (_, None) => {
                let (code, unsigned) = match op {
                    Op::AddU => (0, 1),
                    Op::AddF => (0, 0),
                    Op::MinU => (2, 1),
                    Op::MaxU => (3, 1),
                    Op::MinI | Op::MinF => (2, 0),
                    _ => (3, 0),
                };
                let (k, u) = (self.s.m.i8(code), self.s.m.i8(unsigned));
                self.s.op(
                    c,
                    &format!("waveActiveOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    119,
                    &[arg, k, u],
                )
            }
        })
    }

    /// The results of a reduction by `op` (`float`: floats, else bits) over the two halves of
    /// a console wave, joined into the wave's.
    pub(super) fn join_halves(&mut self, op: super::super::wave::Op, lo: V, hi: V, float: bool) -> V {
        use super::super::wave::Op;
        let c = self.cur;
        let ty = if float { self.s.t.f32 } else { self.s.t.i32 };
        let sfx = if float { "f32" } else { "i32" };
        match op {
            Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, lo, hi),
            Op::Or => self.s.m.bin(c, Bin::Or, lo, hi),
            Op::And => self.s.m.bin(c, Bin::And, lo, hi),
            Op::Xor => self.s.m.bin(c, Bin::Xor, lo, hi),
            _ => {
                // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                let code = match op {
                    Op::MaxF => 35,
                    Op::MinF => 36,
                    Op::MinU => 40,
                    Op::MaxU => 39,
                    Op::MinI => 38,
                    _ => 37,
                };
                self.s
                    .op(c, &format!("binary.{sfx}"), Attr::ReadNone, ty, code, &[lo, hi])
            }
        }
    }

    /// [`Self::shape`] of a reduction or prefix in the paired form, over the console wave's 64
    /// lanes: for the lower and the upper lane of this thread. Each half is a host wave
    /// operation over the lower or the upper lanes, and the halves join as two host waves' do
    /// in `shape`: a reduction of the two results, a prefix of the upper lanes after the lower
    /// lanes' total.
    pub(super) fn paired_shape(&mut self, shape: super::super::wave::Shape) -> Result<[V; 2], Why> {
        use super::super::wave::{Op, Shape};
        if let Shape::Sum64 { high, lo, hi, mask } = shape {
            return self.paired_sum64(high, lo, hi, mask);
        }
        let (op, src, mask, ident, prefix) = match shape {
            Shape::Active(op, src, mask, ident) => (op, src, mask, ident, None),
            Shape::Prefix(op, src, mask, ident, inclusive) => (op, src, mask, ident, Some(inclusive)),
            _ => return Err("a whole-wave section value of another shape"),
        };
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let c = self.cur;
        let [lo, hi] = self.both(|l| {
            let on = l.boolean(m, c)?;
            let x = l.i32_of(src)?;
            let id = l.s.m.i32(ident);
            Ok(l.s.m.select(c, on, x, id))
        })?;
        self.s.flags |= flags::WAVE_OPS;
        if op == Op::AddH {
            if prefix.is_some() {
                return Err("a wave prefix of an operation other than a sum");
            }
            // (the paired form runs every host lane: all are here)
            let (lo, hi) = (self.half_tree(lo, 5, true), self.half_tree(hi, 5, true));
            let r = self.join_half_sums(lo, hi);
            return Ok([r, r]);
        }
        let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
        let (lo, hi) = if float {
            (self.as_float(lo), self.as_float(hi))
        } else {
            (lo, hi)
        };
        let r = match prefix {
            Some(inclusive) => {
                let mine = self.host_wave_op(op, lo, float, Some(inclusive))?;
                let theirs = self.host_wave_op(op, hi, float, Some(inclusive))?;
                let below = self.host_wave_op(op, lo, float, None)?;
                [mine, self.s.m.bin(c, Bin::Add, theirs, below)]
            }
            None => {
                let lo = self.host_wave_op(op, lo, float, None)?;
                let hi = self.host_wave_op(op, hi, float, None)?;
                let r = self.join_halves(op, lo, hi, float);
                [r, r]
            }
        };
        Ok(if float { r.map(|x| self.as_int(x)) } else { r })
    }

    /// The sum of two 16-bit floats (the low halves of `a` and `b`) as the console's
    /// `v_add_f16` gives it: added in f32 and rounded to 16 bits, to nearest
    /// ([`Self::f16_nearest`]).
    pub(super) fn add_halves(&mut self, a: V, b: V) -> V {
        let c = self.cur;
        let f32t = self.s.t.f32;
        let low = self.s.m.i32(0xFFFF);
        let wide = |l: &mut Self, x: V| {
            let h = l.s.m.bin(c, Bin::And, x, low);
            l.s.op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[h])
        };
        let (fa, fb) = (wide(self, a), wide(self, b));
        let f = self.s.m.bin(c, Bin::Add, fa, fb);
        self.f16_nearest(f)
    }

    /// `WaveActiveSum` of 16-bit floats (`x`: each lane's term in its low half, +0 in the
    /// lanes outside the mask), bit for bit as the console adds it: every addition rounds to
    /// 16 bits, so the order counts, and the compiler's is the balanced tree over the lanes
    /// in their order (lanes 2k and 2k+1, then pairs, ... then the wave's two halves;
    /// [`super::super::wave::buddies`]). Each lane adds its partner's partial sum, read from the
    /// lane whose number differs in one bit, step by step; two host waves of 32 then exchange
    /// their halves' sums for the last addition. The high half of the result is lane 0's,
    /// which no `v_add_f16` writes.
    /// On a host wave of 64 lanes where not every lane runs, the lanes that are elsewhere
    /// count as the console's do (it masks them to +0): a partner's partial sum is read from
    /// the first lane there is of the partner's run of lanes, and is +0 without one. Two host
    /// waves of 32 can only exchange where every lane runs: refused elsewhere, in a thread
    /// group that does not fill its waves, and for each half-wave on its own (half a sum is
    /// no sum).
    pub(super) fn half_sum(&mut self, x: V) -> Result<V, Why> {
        const WHERE: Why = "a wave sum of 16-bit floats where not every lane runs";
        let threads = self.s.threads.ok_or("a wave sum of 16-bit floats outside compute")?;
        if threads.iter().product::<u32>() % 64 != 0 {
            return Err("a wave sum of 16-bit floats in a wave that is not full");
        }
        if self.local {
            return Err("a wave sum of 16-bit floats in a half-wave");
        }
        // two host waves of 32 that exchange, or one host wave of 64 lanes
        let halves = match (&self.exchange, self.s.wave_size) {
            (Some((_, false, _)), _) => true,
            (None, Some(64)) if self.x.p.wave64 => false,
            _ => return Err("a wave sum of 16-bit floats on these waves"),
        };
        let every = if halves {
            self.all_lanes(self.cur_ir)
        } else {
            all_lane_blocks(self.x.st).is_some_and(|all| all.get(self.cur_ir).copied().unwrap_or(false))
        };
        if !every && halves {
            need(self.cur_ir);
            return Err(WHERE);
        }
        let c = self.cur;
        let mine = self.half_tree(x, if halves { 5 } else { 6 }, every);
        if !halves {
            return Ok(mine);
        }
        let (lo, hi) = self.exchange_halves(c, mine)?;
        Ok(self.join_half_sums(lo, hi))
    }

    /// The first `steps` levels of [`Self::half_sum`]'s tree over this host wave: its lanes'
    /// sum when they are all of its waves' lanes (6 steps for 64, 5 for 32), in the low half;
    /// the high half lane 0's. `every`: every lane of the host wave runs (else the lanes
    /// that are elsewhere count as +0).
    pub(super) fn half_tree(&mut self, x: V, steps: u32, every: bool) -> V {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let lane = self.s.op(c, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let (high, low, zero) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF), self.s.m.i32(0));
        // the lanes that are here, when not all are
        let here = (!every).then(|| {
            self.s.flags |= flags::WAVE_OPS;
            let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
            let yes = self.s.m.bool(true);
            let r = self.s.op(c, "waveActiveBallot", Attr::NoUnwind, four, 116, &[yes]);
            (self.s.m.extract(c, r, 0), self.s.m.extract(c, r, 1))
        });
        // `v` of the first lane here of the `n` (a power of two) lanes from `base`: +0 of none
        let first_of = |l: &mut Self, v: V, base: V, n: u32| {
            let Some((lo, hi)) = here else {
                return l.read_lane(v, base);
            };
            let (k31, k32) = (l.s.m.i32(31), l.s.m.i32(32));
            let lower = l.s.m.cmp(c, pred::IULT, base, k32);
            let word = l.s.m.select(c, lower, lo, hi);
            let shift = l.s.m.bin(c, Bin::And, base, k31);
            let word = l.s.m.bin(c, Bin::LShr, word, shift);
            let run = l.s.m.i32(u32::MAX >> (32 - n));
            let word = l.s.m.bin(c, Bin::And, word, run);
            let any = l.s.m.cmp(c, pred::NE, word, zero);
            let nth = l.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[word]);
            let from = l.s.m.bin(c, Bin::Add, base, nth);
            // (no lane there: this one, which is here; the read is not used)
            let from = l.s.m.select(c, any, from, lane);
            let got = l.read_lane(v, from);
            l.s.m.select(c, any, got, zero)
        };
        let mut sum = x;
        for step in 0..steps {
            let bit = self.s.m.i32(1 << step);
            let mut partner = self.s.m.bin(c, Bin::Xor, lane, bit);
            if !every {
                let run = self.s.m.i32(!((1 << step) - 1));
                partner = self.s.m.bin(c, Bin::And, partner, run);
            }
            let theirs = first_of(self, sum, partner, 1 << step);
            sum = self.add_halves(sum, theirs);
        }
        let first = first_of(self, x, zero, 1);
        let first = self.s.m.bin(c, Bin::And, first, high);
        let sum = self.s.m.bin(c, Bin::And, sum, low);
        self.s.m.bin(c, Bin::Or, first, sum)
    }

    /// The last addition of [`Self::half_sum`]'s tree: the sums of a console wave's two halves
    /// (from [`Self::half_tree`]), with the high half of the lower one's (lane 0's).
    pub(super) fn join_half_sums(&mut self, lo: V, hi: V) -> V {
        let c = self.cur;
        let total = self.add_halves(lo, hi);
        let (high, low) = (self.s.m.i32(0xFFFF_0000), self.s.m.i32(0xFFFF));
        let total = self.s.m.bin(c, Bin::And, total, low);
        let first = self.s.m.bin(c, Bin::And, lo, high);
        self.s.m.bin(c, Bin::Or, first, total)
    }

    pub(super) fn run(mut self, counted: bool) -> Result<Lowered, Stop> {
        let p = self.x.p;
        self.check_lds_budget()?;
        if let Some((slot, reuse)) = self.paired_ticket {
            self.paired_base = Some(paired_wave_base_prologue(&mut self.s, slot, reuse));
        }
        if let Some(slot) = self.wave_ticket
            && (counted
                || self.exchange.is_some()
                || self.split_wave
                || self.pairs.is_some()
                || self
                    .x
                    .io
                    .inputs
                    .iter()
                    .any(|(_, input)| matches!(input, Input::ThreadIdInGroup(_))))
        {
            let pair_counters = self
                .pairs
                .filter(|_| !self.pair_barriers)
                .map(|first| (first, self.pair_waves));
            let wave = self.s.wave_size.unwrap_or(32);
            self.waits.push((0, "group barrier"));
            self.console_flat = Some(wave_ticket_prologue_with(
                &mut self.s,
                slot,
                wave,
                pair_counters,
            ));
        }
        // The paired form (one host thread runs two console lanes) has no per-lane form of a
        // partial group: leave it uncounted.
        let counted = counted && (self.twin.is_none() || !self.x.native.wave64 || host_max_wave() >= 64);
        if counted {
            // Before anything else, so that wave counts, reads of the first
            // lane and stores know only the lanes that run.
            let original = self.s.entry;
            let width = self.s.threads.expect("compute thread count")[0];
            let limit = self.host_word(RootType::Other(super::super::shader::USER_DISPATCH_THREADS_X), 0, width);
            let Val::I32(group) = self.compute_id("groupId.i32", 94, 0) else {
                unreachable!()
            };
            let Val::I32(thread) = self.thread_id(0) else {
                unreachable!()
            };
            let width = self.s.m.i32(width);
            let first = self.s.m.bin(original, Bin::Mul, group, width);
            let x = self.s.m.bin(original, Bin::Add, first, thread);
            let zero = self.s.m.i32(0);
            let all = self.s.m.cmp(original, pred::EQ, limit, zero);
            let inside = self.s.m.cmp(original, pred::IULT, x, limit);
            let runs = self.s.m.bin(original, Bin::Or, all, inside);
            if self.split_wave || self.exchange.is_some() {
                // A console wave in two host waves exchanges through group
                // barriers, which every thread must reach: the threads stay.
                self.partial_active = Some(runs);
            } else {
                let (body, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(original, Term::CondBr(runs, body, done));
                self.s.m.terminate(done, Term::Ret);
                self.s.entry = body;
            }
        }
        self.find_coherent();
        let order = crate::ir::reverse_postorder(&p.blocks);
        for (n, &b) in order.iter().enumerate() {
            self.rpo[b] = n;
        }
        for (n, &b) in order.iter().enumerate() {
            self.block[b] = Some(if n == 0 {
                self.s.entry
            } else {
                self.s.m.new_block()
            });
        }
        // Loop headers count iterations (`LOOP_LIMIT`).
        for &b in &order {
            let header = p.blocks[b]
                .preds
                .iter()
                .any(|&q| self.block[q].is_some() && self.rpo[b] <= self.rpo[q]);
            if header {
                let blk = self.block[b].expect("reachable");
                let phi = self.s.m.phi(blk, self.s.t.i32);
                self.counters.insert(b, (phi, Vec::new()));
            }
        }
        self.taint_group_every_aborts();
        self.cur = self.s.entry;
        self.find_sections();
        self.inputs()?;
        if self.twin.is_some() {
            // (the upper lanes' inputs: their own thread ids)
            self.swap_lanes();
            let r = self.inputs();
            self.swap_lanes();
            r?;
        }
        if let Some(mesh) = self.s.mesh {
            self.mesh_prologue(mesh).map_err(|w| unsupported(0, w))?;
            self.block[order[0]] = Some(self.cur);
        }
        for &b in &order {
            self.cur = self.block[b].expect("reachable");
            self.cur_ir = b;
            let preds: Vec<usize> = p.blocks[b]
                .preds
                .iter()
                .copied()
                .filter(|&q| self.block[q].is_some())
                .collect();
            self.exported[b] = !preds.is_empty() && preds.iter().all(|&q| self.exported_out(q));
            self.block_phis(b);
            if self.twin.is_some() {
                self.swap_lanes();
                self.block_phis(b);
                self.swap_lanes();
            }
            if self.pair_barriers {
                // the exchange parity: 0 at the entry, else joined from the blocks before
                self.parity = Some(if preds.is_empty() {
                    self.s.m.i32(0)
                } else {
                    let v = self.s.m.phi(self.cur, self.s.t.i32);
                    self.parity_in[b] = Some(v);
                    v
                });
            }
            // This state is local to the block. A predecessor could have
            // written LDS or taken a different path to this block.
            let mut lds_reads_ordered = false;
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].0) {
                self.lds_meeting();
                lds_reads_ordered = super::super::group_sync() != 0;
            }
            self.lds_last = None;
            let mut i = 0;
            while i < p.blocks[b].insts.len() {
                // (a whole-wave section is lowered from its first instruction: all of it counts)
                let to = self
                    .sections
                    .get(&b)
                    .and_then(|s| s.get(&i))
                    .map_or(i + 1, |s| s.end);
                if self.twin.is_none()
                    && strict_halves()
                    && self.unequal_loops.get(b).copied().unwrap_or(false)
                    && p.blocks[b].insts[i..to]
                        .iter()
                        .any(|inst| self.reads_across(inst))
                {
                    return Err(unsupported(
                        p.blocks[b].insts[i].machine.offset,
                        UNEQUAL_LOOP,
                    ));
                }
                if self.twin.is_some() {
                    self.paired_inst(b, i)?;
                } else {
                    self.inst(b, i, &mut lds_reads_ordered)?;
                }
                if let Some(end) = self.sections.get(&b).and_then(|s| s.get(&i)).map(|s| s.end) {
                    for j in i + 1..end {
                        if self.twin.is_some() {
                            self.paired_section_inst(b, j, i);
                        } else {
                            self.section_inst(b, j, i);
                        }
                    }
                    lds_reads_ordered = false;
                    i = end;
                    continue;
                }
                i += 1;
            }
            self.mask_ok = self.mask_data == MaskData::Console;
            if self.lds_meet.as_ref().is_some_and(|(_, meet)| meet[b].1) {
                self.lds_meeting();
            }
            self.tail[b] = Some(self.cur);
            self.exit(b)?;
        }
        self.census(counted)?;
        self.fill_phis()?;
        // (the paired form: the other lane's joins too; filling one lane's can ask for lane
        // masks joined in either lane, until neither has any left)
        while self.twin.is_some() {
            self.swap_lanes();
            let r = self.fill_phis();
            self.swap_lanes();
            r?;
            let left = self
                .twin
                .as_deref()
                .is_some_and(|t| !t.pending_masks.is_empty());
            if self.pending_masks.is_empty() && !left {
                break;
            }
            self.fill_phis()?;
        }
        // A linked stage's signatures without what it leaves out; an input left out must not
        // have been read.
        if !self.drop_in.is_empty() || !self.drop_out.is_empty() {
            if self
                .s
                .inputs
                .iter()
                .zip(&self.drop_in)
                .any(|(e, &d)| d && e.usage != 0)
            {
                return Err(unsupported(0, "an input left out of a linked pipeline read"));
            }
            let keep = |els: &mut Vec<SigElement>, drop: &[bool]| {
                let mut d = drop.iter();
                els.retain(|_| !d.next().copied().unwrap_or(false));
            };
            keep(&mut self.s.inputs, &self.drop_in);
            keep(&mut self.s.outputs, &self.drop_out);
        }
        let user_data = self.user_reads.values().copied().collect();
        self.s.samplers = self.samplers.len() as u32;
        let root_cbvs = self.s.root_cbvs.iter().map(|r| r.0).collect();
        let root_srvs = self.s.root_srvs.iter().map(|r| r.0).collect();
        let root_uavs = self.s.root_uavs.iter().map(|r| r.0).collect();
        let cmp_samplers = self.s.cmp_samplers;
        let wave_size = self.s.wave_size;
        Ok(Lowered {
            wave_size,
            cmp_samplers,
            root_cbvs,
            root_srvs,
            root_uavs,
            #[cfg(test)]
            nonuniform_handles: self.s.nonuniform_handles,
            #[cfg(test)]
            barrier_modes: self.s.m.barrier_modes(),
            #[cfg(test)]
            wave_ops: self.s.flags & flags::WAVE_OPS != 0,
            #[cfg(test)]
            uses_lane_index: self.s.m.has_function("dx.op.waveGetLaneIndex"),
            #[cfg(test)]
            has_half_wave_mask: self.s.m.has_i32_const(!31),
            #[cfg(test)]
            early_depth: self.s.flags & flags::EARLY_DEPTH != 0,
            #[cfg(all(test, windows))]
            lds_dwords: self.s.lds_dwords,
            dxil: self.s.finish(),
            user_data,
            samplers: self.samplers,
        })
    }

    /// The joins at the start of IR block `b`, filled once every block is lowered
    /// ([`Self::fill_phis`]).
    pub(super) fn block_phis(&mut self, b: usize) {
        let p = self.x.p;
        for (i, phi) in p.blocks[b].phis.iter().enumerate() {
            let val = match phi.reg {
                Reg::S(c) if c == EXEC || c == EXEC + 1 => Val::Missing("a lane mask"),
                _ if self.bad.contains_key(&phi.value) => Val::Missing(self.bad[&phi.value]),
                Reg::Scc => {
                    let v = self.s.m.phi(self.cur, self.s.t.i1);
                    self.data_phis.push((v, b, i));
                    Val::Bit(v)
                }
                _ => {
                    let v = self.s.m.phi(self.cur, self.s.t.i32);
                    self.data_phis.push((v, b, i));
                    Val::I32(v)
                }
            };
            self.vals.insert(phi.value, val);
        }
    }
}
