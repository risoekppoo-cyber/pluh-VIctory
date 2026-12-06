use super::{Lowered, Numeric, Parts, buffer_format, half_shift, lower};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

#[test]
fn automatic_barriers_keep_fences_and_only_drop_unsafe_sync() {
    for writes in [false, true] {
        let fence = 8 | if writes { 2 } else { 0 };
        for (host, console, threads, divergent, waits) in [
            (32, 64, Some(64), true, false),
            (32, 64, Some(64), false, true),
            (32, 64, Some(128), true, true),
            (32, 64, None, true, true),
            (64, 64, Some(64), true, true),
            (32, 32, Some(32), true, true),
            (0, 64, Some(64), true, true),
        ] {
            assert_eq!(
                super::barrier_mode(3, host, console, threads, divergent, writes),
                fence | u32::from(waits),
            );
        }
        assert_eq!(super::barrier_mode(0, 32, 64, Some(64), false, writes), fence);
        assert_eq!(super::barrier_mode(1, 64, 64, Some(64), true, writes), fence);
        assert_eq!(super::barrier_mode(1, 32, 64, Some(64), false, writes), fence | 1);
        assert_eq!(super::barrier_mode(2, 32, 64, Some(64), true, writes), fence | 1);
    }
}

#[test]
fn automatic_barrier_flags_reach_the_emitted_shader() {
    let divergent = [
        0x7D88_0090, // v_cmp_gt_u32 vcc, 16, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0001, // s_cbranch_execz past the barrier
        0xBF8A_0000, // s_barrier
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
    ];
    let mut divergent32 = divergent;
    divergent32[1] = 0xBE8C_3C6A; // s_and_saveexec_b32 s12, vcc_lo
    divergent32[4] = 0xBEFE_030C; // s_mov_b32 exec_lo, s12
    for (body, wave64, threads, host, expected) in [
        (&divergent[..], true, 64, 32, 8),
        (&divergent[..], true, 128, 32, 9),
        (&divergent[..], true, 64, 64, 9),
        (&divergent32[..], false, 64, 32, 9),
        (&[0xBF8A_0000][..], true, 64, 32, 9),
    ] {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 16,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [threads, 1, 1] }),
            code: body
                .iter()
                .copied()
                .chain([S_ENDPGM])
                .flat_map(u32::to_le_bytes)
                .collect(),
        };
        let p = ir::build(&native.code, wave64, native.vgprs).expect("IR");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &[], native.stage, Some(&st)).expect("resources");
        let io = io::raise(&p, &native).expect("IO");
        let old_wave = super::TEST_HOST_WAVE.replace(Some(host));
        let old_mode = super::super::TEST_GROUP_SYNC.replace(Some(3));
        let shader = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        });
        super::TEST_HOST_WAVE.set(old_wave);
        super::super::TEST_GROUP_SYNC.set(old_mode);
        let shader = shader.unwrap_or_else(|e| panic!("wave64={wave64}, host={host}: {e:?}"));
        assert_eq!(shader.barrier_modes, vec![expected]);
    }
}

#[test]
fn divergent_lds_atomics_need_instruction_order_between_halves() {
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

    let run_in_batches = |batches: &[u32]| {
        let word = AtomicU32::new(7);
        for &lanes in batches {
            for _ in 0..lanes {
                word.fetch_min(0, Relaxed);
            }
            for _ in 0..lanes {
                word.fetch_add(1, Relaxed);
            }
        }
        word.load(Relaxed)
    };
    assert_eq!(run_in_batches(&[33]), 33);
    assert_eq!(run_in_batches(&[32, 1]), 1);
    assert_eq!(run_in_batches(&[1, 32]), 32);
    let mut words: [u32; 15] = [
        0x7E12_0280, // v_mov_b32 v9, 0 (address and minimum)
        0x7E04_0281, // v_mov_b32 v2, 1 (increment)
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0xBE8C_246A, // s_and_saveexec_b64 s[12:13], vcc
        0xBF88_0006, // s_cbranch_execz past both atomics
        0x36 << 26 | 0x07 << 18,
        9 << 8 | 9,  // ds_min_u32 v9, v9
        0xBF07_8001, // s_cmp_lg_u32 s1, 0
        0xBF85_0002, // s_cbranch_scc1 past the increment
        0x36 << 26,
        2 << 8 | 9,  // ds_add_u32 v9, v2
        0xBEFE_040C, // s_mov_b64 exec, s[12:13]
        0x36 << 26 | 0x36 << 18,
        5 << 24 | 9, // ds_read_b32 v5, v9
        S_ENDPGM,
    ];
    let empty = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&empty).unwrap();
    for (first, second, names, ordered) in [
        (0x07, 0, ["ds_min_u32", "ds_add_u32"], true),
        (0x07, 0x20, ["ds_min_u32", "ds_add_rtn_u32"], true),
        (0, 0, ["ds_add_u32", "ds_add_u32"], false),
    ] {
        words[5] = 0x36 << 26 | first << 18;
        words[9] = 0x36 << 26 | second << 18;
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: true,
            vgprs: 16,
            layout: vec![RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: 0,
            }],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 1 << 15 | 2 << 1,
                threads: [64, 1, 1],
            }),
            code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let all = super::all_lane_blocks(&st).unwrap();
        let divergent_ds: Vec<_> = p
            .blocks
            .iter()
            .zip(&all)
            .filter(|(_, full)| !**full)
            .flat_map(|(block, _)| &block.insts)
            .map(|i| i.name())
            .filter(|name| name.starts_with("ds_"))
            .collect();
        assert_eq!(divergent_ds, names);
        let io = io::raise(&p, &native).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let was = super::TEST_HOST_WAVE.replace(Some(32));
        let original = super::super::emit_program(&c, &native, &p, &st, &io, &res);
        let translated = super::super::emit(&c, &native, &p, &st, &io, &res);
        super::TEST_HOST_WAVE.set(was);
        assert_eq!(
            super::lds_meetings(&p, &st, &all, [64, 1, 1], 1, &Default::default()).is_none(),
            ordered
        );
        assert_eq!(original.unwrap().1, Some(if ordered { 64 } else { 32 }));
        let shader = translated.unwrap();
        if ordered {
            let flat = ir::without_skips(&p, false).unwrap();
            let fst = structure::structure(&flat).unwrap();
            let full = super::all_lane_blocks(&fst).unwrap();
            for (b, block) in flat.blocks.iter().enumerate() {
                if block.insts.iter().any(|i| names.contains(&i.name())) {
                    assert!(full[b], "a reordered atomic remained divergent");
                }
            }
            let fio = io::raise(&flat, &native).unwrap();
            let fres = resource::track(&flat, &native.layout, native.stage, Some(&fst)).unwrap();
            let was = super::TEST_HOST_WAVE.replace(Some(32));
            let alternative = super::super::emit_program(&c, &native, &flat, &fst, &fio, &fres);
            super::TEST_HOST_WAVE.set(was);
            let (alternative, wave) = alternative.unwrap();
            assert_eq!(wave, Some(32));
            assert_eq!(shader.dxil, alternative.dxil);
        }
    }
}

fn alike_in(words: &[u32]) -> (ir::Program, super::LaneUniform) {
    use crate::ir::Reg;
    let code: Vec<_> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, true, 16).unwrap();
    let st = structure::structure(&p).unwrap();
    let all = super::all_lane_blocks(&st).unwrap();
    let tid = p.inputs.iter().find(|(r, _)| *r == Reg::V(0)).map(|(_, v)| *v);
    let uniform = super::lane_uniform(&p, &st, &all, tid, true, &Default::default());
    (p, uniform)
}

fn first_lane_read(p: &ir::Program) -> (usize, ir::Value) {
    use crate::gfx10::{Fields, Operand};
    use crate::ir::Reg;
    let reads: Vec<_> = (0..p.blocks.len())
        .flat_map(|b| p.blocks[b].insts.iter().map(move |i| (b, i)))
        .filter(|(_, i)| i.name() == "v_readfirstlane_b32")
        .collect();
    let [(b, inst)] = reads[..] else {
        panic!("{} first-lane reads", reads.len());
    };
    let Fields::Valu(v) = &inst.fields else { unreachable!() };
    let Some(&Operand::Vector { reg, .. }) = v.src.first() else { unreachable!() };
    (b, inst.read(Reg::V(reg)).unwrap())
}

fn loop_left_at(turns: u32) -> Vec<u32> {
    vec![
        turns,       // v9 = v0 >> k
        0x4A12_1281, // v_add_nc_u32 v9, 1, v9
        0x7E10_0280, // v_mov_b32 v8, 0
        0xBE80_047E, // s_mov_b64 s[0:1], exec
        0xBE86_047E, // s_mov_b64 s[6:7], exec
        0xBE92_0380, // s_mov_b32 s18, 0
        0xBF82_0001, // s_branch BODY
        0x87FE_0614, // LOOPTOP: s_and_b64 exec, s[20:21], s[6:7]
        0x8112_8112, // BODY: s_add_i32 s18, s18, 1
        0x7E10_0212, // v_mov_b32 v8, s18
        0xBE94_047E, // s_mov_b64 s[20:21], exec
        0x7DA4_1212, // v_cmpx_eq_u32 s18, v9
        0x8A86_7E06, // s_andn2_b64 s[6:7], s[6:7], exec
        0xBF85_FFF9, // s_cbranch_scc1 LOOPTOP
        0xBEFE_0400, // END: s_mov_b64 exec, s[0:1]
        0x7E20_0508, // v_readfirstlane_b32 s16, v8
    ]
}

fn turn_number(p: &ir::Program) -> (usize, ir::Value) {
    use crate::ir::Reg;
    (0..p.blocks.len())
        .flat_map(|b| p.blocks[b].insts.iter().map(move |i| (b, i)))
        .find(|(_, i)| i.name() == "v_mov_b32" && i.machine.words[0] == 0x7E10_0212)
        .map(|(b, i)| (b, i.write(Reg::V(8)).unwrap()))
        .unwrap()
}

#[test]
fn a_value_made_in_a_loop_lanes_leave_at_different_turns_is_alike_only_inside_it() {
    let (p, uniform) = alike_in(&loop_left_at(0x2C12_0085));
    let (body, v8) = turn_number(&p);
    assert!(uniform.alike_at(v8, body), "the turn's number, in the turn");
    let (end, read) = first_lane_read(&p);
    assert_eq!(read, v8);
    assert!(!uniform.alike_at(read, end), "after the loop: what each lane had when it left");
}

#[test]
fn a_value_made_in_a_loop_the_console_wave_leaves_together_is_alike_after_it() {
    let (p, uniform) = alike_in(&loop_left_at(0x2C12_0086));
    let (end, read) = first_lane_read(&p);
    assert!(uniform.alike_at(read, end));
}

fn written_over(first: u32, write: u32) -> bool {
    let words = [
        first,
        0x7E04_0201, // v_mov_b32 v2, s1
        write,
        0x7E20_0501, // v_readfirstlane_b32 s16, v1
    ];
    let (p, uniform) = alike_in(&words);
    let (b, read) = first_lane_read(&p);
    uniform.alike_at(read, b)
}

#[test]
fn a_write_in_part_keeps_what_the_destination_held() {
    const LANE: u32 = 0x7E02_0300;
    const ZERO: u32 = 0x7E02_0280;
    assert!(!written_over(LANE, 0x6402_0400));
    assert!(written_over(ZERO, 0x6402_0400));
    assert!(!written_over(LANE, 0x1A02_0400));
    assert!(written_over(ZERO, 0x1A02_0400));
    assert!(written_over(LANE, 0x7E02_0200));
    assert!(written_over(LANE, 0x7E02_1600));
}

#[test]
fn writes_in_part_by_name() {
    for (name, keeps) in [
        ("v_add_f16", true),
        ("v_cvt_f16_f32", true),
        ("v_fma_mixlo_f16", true),
        ("v_mad_u16", true),
        ("v_lshlrev_b16", true),
        ("v_dot2c_f32_f16", true),
        ("v_dot4c_i32_i8", true),
        ("v_fmac_f32", true),
        ("v_pk_fmac_f16", true),
        ("v_swap_b32", true),
        ("v_cvt_f32_f16", false),
        ("v_fma_mix_f32", false),
        ("v_pk_add_f16", false),
        ("v_cvt_pkrtz_f16_f32", false),
        ("v_dot2_f32_f16", false),
        ("v_add_nc_u32", false),
        ("v_mov_b32", false),
        ("v_cvt_f32_ubyte0", false),
    ] {
        assert_eq!(super::keeps_old(name), keeps, "{name}");
    }
}

#[test]
fn shifted_thread_ids_are_uniform_only_when_every_lane_agrees() {
    use crate::ir::Reg;
    for shift in 0..=64u32 {
        let words = [0x2C0E_0080 + shift, S_ENDPGM];
        let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let p = ir::build(&code, true, 8).unwrap();
        let st = structure::structure(&p).unwrap();
        let inst = &p.blocks[0].insts[0];
        let tid = inst.read(Reg::V(0)).unwrap();
        let shifted = inst.writes.iter().find(|w| w.0 == Reg::V(7)).unwrap().1;
        let uniform = super::lane_uniform(&p, &st, &[true], Some(tid), true, &Default::default());
        let expected = (0..64u32).all(|lane| lane.wrapping_shr(shift) == 0);
        assert_eq!(uniform.alike_at(shifted, 0), expected, "inline shift {shift}");
    }
}

#[test]
fn a_swap_also_depends_on_its_old_destination() {
    use crate::ir::Reg;
    let words = [
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E00_CB01, // v_swap_b32 v0, v1
        S_ENDPGM,
    ];
    let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    let p = ir::build(&code, true, 8).unwrap();
    let st = structure::structure(&p).unwrap();
    let swap = &p.blocks[0].insts[1];
    assert_eq!(swap.name(), "v_swap_b32");
    let old_v0 = swap.read(Reg::V(0)).unwrap();
    let new_v1 = swap.write(Reg::V(1)).unwrap();
    let uniform = super::lane_uniform(&p, &st, &[true], Some(old_v0), true, &Default::default());
    assert!(!uniform.alike_at(new_v1, 0));
}

#[test]
fn ds_bpermute_wave64_preserves_32_lane_half() {
    let words = [
        0x7E02_02FF,
        0x0000_0104, // v_mov_b32 v1, 0x104
        0x7E04_0285, // v_mov_b32 v2, 5
        0xDACC_000C,
        0x0300_0201, // ds_bpermute_b32 v3, v1, v2 offset:12
        0x7E00_0503, // v_readfirstlane_b32 s0, v3
        0xBF07_8000, // s_cmp_lg_u32 s0, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    for wave64 in [false, true] {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 8,
            layout: vec![],
            used: vec![],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 0,
                threads: [if wave64 { 64 } else { 32 }, 1, 1],
            }),
            code: code.clone(),
        };
        let p = ir::build(&native.code, wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, &native).unwrap();
        // On a 64-lane host, wave64 keeps `!31` masking via waveGetLaneIndex.
        let was = super::TEST_HOST_WAVE.replace(Some(64));
        let lowered = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        });
        super::TEST_HOST_WAVE.set(was);
        let mut lowered = lowered.unwrap();
        assert!(lowered.wave_ops);
        assert_eq!(lowered.uses_lane_index, wave64, "wave64={wave64}");
        assert_eq!(lowered.has_half_wave_mask, wave64, "wave64={wave64}");
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut lowered.dxil).unwrap();
        }
        // On a 32-lane host, ds_bpermute stays inside each 32-lane half and lowers to WaveSize(32).
        let was = super::TEST_HOST_WAVE.replace(Some(32));
        let lowered32 = lower(&Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: vec![],
            outputs: vec![],
            prims: vec![],
            mesh_stride: 0,
        });
        super::TEST_HOST_WAVE.set(was);
        let mut lowered32 = lowered32.unwrap();
        assert_eq!(lowered32.wave_size, Some(32), "wave64={wave64} on wave32 host");
        #[cfg(windows)]
        if let Ok(mut v) = crate::emit::validator::Validator::load(
            crate::emit::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut lowered32.dxil).unwrap();
        }
    }
}

#[test]
fn ds_bpermute_refuses_gds() {
    let words = [
        0x7E02_0285,           // v_mov_b32 v1, 5
        0xDACC_0000 | 1 << 17, // ds_bpermute_b32 gds
        2 << 24 | 1 << 8,
        0x7E00_0502, // v_readfirstlane_b32 s0, v2
        0xBF07_8000, // s_cmp_lg_u32 s0, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [32, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, false, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let err = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    });
    assert!(matches!(err, Err(crate::ShaderError::Unsupported { what: "GDS", .. })));
}

#[test]
fn packed_pixel_inputs_find_their_second_row() {
    use super::super::container::SigElement;
    use super::half_input_partners;
    use crate::native::{PsInput, Usage};
    let entry = |row, row2, pack2| PsInput {
        usage: Usage::Generic,
        row,
        mask: 0xF,
        attr: row,
        flat: false,
        fp16: true,
        pack2,
        row2,
    };
    let element = |row| SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    // Rows 0 and 3 pack and leave their second row out; 5 names its
    // own (6). Unnamed 16-bit rows: 1, 4, 6, 7.
    let io = StageIo::Ps {
        inputs: vec![entry(0, 0, true), entry(3, 3, true), entry(5, 6, true)],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let sig: Vec<_> = [0, 1, 3, 4, 5, 6, 7].map(element).into();
    let p = half_input_partners(&io, &sig);
    assert_eq!(p.get(&0), Some(&1));
    assert_eq!(p.get(&3), Some(&4));
    assert_eq!(p.get(&5), None);
}

/// A mesh-linked pixel stage's pruned inputs lack a row the console
/// packs: with `VICTORY_PACKED_HALF_FULL_SIG=1` the partner comes from
/// the whole signature (row 1), not the next row left in the pruned
/// list (row 2).
#[test]
fn packed_half_partners_come_from_the_full_signature() {
    use super::super::container::SigElement;
    use super::{TEST_PACKED_HALF_FULL_SIG, input_packs, packed_half_sig};
    use crate::native::{PsInput, Usage};
    let element = |row| SigElement {
        name: "TEXCOORD".into(),
        index: row,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col: 0,
        cols: 4,
        usage: 0,
        half: true,
    };
    let io = StageIo::Ps {
        inputs: vec![PsInput {
            usage: Usage::Generic,
            row: 0,
            mask: 0xF,
            attr: 0,
            flat: false,
            fp16: true,
            pack2: true,
            row2: 0,
        }],
        input_addr: 0,
        db_shader_control: 0,
        patches: vec![],
    };
    let full: Vec<_> = [0, 1, 2].map(element).into();
    let pruned: Vec<_> = [0, 2].map(element).into();
    let packs = |on| {
        TEST_PACKED_HALF_FULL_SIG.set(Some(on));
        let p = input_packs(&io, packed_half_sig(&full, &pruned));
        TEST_PACKED_HALF_FULL_SIG.set(None);
        p
    };
    assert_eq!(packs(true), vec![(0, Some(1))]);
    // Off: the pruned list's pairing, as before.
    assert_eq!(packs(false), vec![(0, Some(2))]);
}

/// The packed pedestrian layouts of the title: an element
/// behind another one in its register follows in the first parameter
/// with a dword left, and is not a half of its register's row.
#[test]
fn packed_elements_behind_another_take_the_first_free_dword() {
    use super::super::container::SigElement;
    use super::packed_half;
    let element = |index, row, col, cols| SigElement {
        name: "TEXCOORD".into(),
        index,
        kind: 0,
        comp: 9,
        interp: 2,
        row: Some(row),
        col,
        cols,
        usage: 0,
        half: true,
    };
    // MS_VS_PedTransformPreSkinD_Packed 005fe88ec1bdc0c7 and its pixel
    // shader 93667197d3d05e1c: TEXCOORD6 is one value at register 4
    // column 3; parameter 3 (rows 6 and 7) carries it in dword 3.
    let sig = vec![
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
        element(6, 4, 3, 1),
        element(3, 5, 0, 4),
        element(5, 6, 0, 4),
        element(7, 7, 0, 2),
        element(9, 9, 0, 3),
        element(11, 10, 0, 3),
        element(15, 12, 0, 4),
    ];
    let packs = [
        (2, Some(3)),
        (4, Some(5)),
        (6, Some(7)),
        (9, Some(10)),
        (12, None),
    ];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    // Parameter 2: TEXCOORD4's three values, a zero half, TEXCOORD3.
    assert_eq!(at(4, 2), Some((4, 2)));
    assert_eq!(at(4, 3), None);
    assert_eq!(at(4, 4), Some((5, 0)));
    assert_eq!(at(4, 7), Some((5, 3)));
    // Parameter 3: TEXCOORD5, TEXCOORD7, then TEXCOORD6 alone.
    assert_eq!(at(6, 3), Some((6, 3)));
    assert_eq!(at(6, 5), Some((7, 1)));
    assert_eq!(at(6, 6), Some((4, 3)));
    assert_eq!(at(6, 7), None);
    // Parameters without such an element are as before.
    assert_eq!(at(9, 3), None);
    assert_eq!(at(9, 4), Some((10, 0)));
    assert_eq!(at(12, 3), Some((12, 3)));
    assert_eq!(at(12, 4), None);
    // The common layout (29805d23a495cdf8): TEXCOORD7 is two values at
    // register 1 columns 2-3; parameter 0 is TEXCOORD0, TEXCOORD1,
    // TEXCOORD7.
    let sig = vec![
        element(0, 1, 0, 2),
        element(7, 1, 2, 2),
        element(1, 2, 0, 4),
        element(2, 3, 0, 4),
        element(4, 4, 0, 3),
    ];
    let packs = [(3, Some(4)), (1, Some(2))];
    let at = |a, h| packed_half(&sig, &packs, a, h);
    assert_eq!(at(1, 1), Some((1, 1)));
    assert_eq!(at(1, 2), Some((2, 0)));
    assert_eq!(at(1, 5), Some((2, 3)));
    assert_eq!(at(1, 6), Some((1, 2)));
    assert_eq!(at(1, 7), Some((1, 3)));
    assert_eq!(at(3, 6), Some((4, 2)));
    assert_eq!(at(3, 7), None);
    // A row no element holds gives nothing, as before.
    assert_eq!(packed_half(&sig, &[(8, None)], 8, 0), None);
}

/// Whether a synthetic compute program translates with these input registers.
fn lowers(words: &[u32], rsrc2: u32) -> Result<(), crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
    .map(|_| ())
}

/// Lowers a compute program with the root parameters `layout` (in user
/// SGPRs from s0 on) and the used resources `used`.
fn lower_with(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
) -> Result<Lowered, crate::ShaderError> {
    lower_wave(words, layout, used, false)
}

/// [`lower_with`] in wave64 if `wave64`.
fn lower_wave(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    wave64: bool,
) -> Result<Lowered, crate::ShaderError> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let sgprs: u32 = layout.iter().map(|p| p.sgprs).sum();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 256,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            // The layout's user SGPRs (at least two), 512 bytes of LDS.
            rsrc2: 1 << 15 | sgprs.max(2) << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, wave64, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native).unwrap();
    lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    })
}

/// Root parameter `slot` in user SGPRs from `user_data` on.
fn root(root: RootType, user_data: u8, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: if root == RootType::Descriptor { 2 } else { 1 },
        base_register: 0,
        user_data,
        slot,
    }
}

/// Lowers a one-thread compute program that copies four root constants
/// (s0..s3) into v1..v4, runs `body`, and stores v0 to a raw buffer from a
/// descriptor table, so the vector instructions in `body` have an effect.
fn lowers_valu(body: &[u32]) -> Result<(), crate::ShaderError> {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202, // s_load_dwordx4 s[8:11], s[4:5], 0
        0xFA00_0000,
    ];
    // v_mov_b32 v1..v4, s0..s3
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[
        0xE070_0000, // buffer_store_dword v0, off, s[8:11], 0
        0x8002_0000,
        S_ENDPGM,
    ]);
    let constants = RootParam {
        sgprs: 4,
        ..root(RootType::Constants, 0, 0)
    };
    let buffer = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
        written: true,
    };
    lower_with(
        &words,
        vec![constants, root(RootType::Table, 4, 1)],
        vec![buffer],
    )
    .map(|_| ())
}

#[test]
fn the_24_bit_multiplies_lower_both_halves() {
    // VOP2 `op v0, v1, v2`: v_mul_i32_i24 and v_mul_u32_u24 (the low
    // dword) and v_mul_hi_i32_i24 and v_mul_hi_u32_u24 (the high one).
    for op in [0x09u32, 0x0A, 0x0B, 0x0C] {
        let word = op << 25 | 2 << 9 | 0x101;
        lowers_valu(&[word]).unwrap_or_else(|e| panic!("VOP2 {op:#x}: {e}"));
    }
}

#[test]
fn buffer_cache_invalidations_lower_as_no_ops() {
    // MUBUF opcode 0x071/0x072 with no data operand: the title asks the
    // host to invalidate its cached view of a buffer.
    assert!(lowers(&[0xE1C4_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl0_inv");
    assert!(lowers(&[0xE1C8_0000, 0, S_ENDPGM], 0).is_ok(), "buffer_gl1_inv");
}

#[test]
fn sums_of_absolute_differences_lower() {
    // VOP3 `op v0, v1, v2, v3`: v_sad_u8, v_sad_hi_u8, v_sad_u16,
    // v_sad_u32 and v_msad_u8.
    for op in [0x15Au32, 0x15B, 0x15C, 0x15D, 0x171] {
        let words = [0xD400_0000 | op << 16, 0x101 | 0x102 << 9 | 0x103 << 18];
        lowers_valu(&words).unwrap_or_else(|e| panic!("VOP3 {op:#x}: {e}"));
    }
}

#[test]
fn a_scalar_carry_chain_reaches_the_select() {
    // The high dword of a 64-bit add or subtract, then a select on the
    // carry (borrow) the high half leaves in SCC, and a branch on it
    // (only code with an effect needs its operands).
    let add = [
        0xBE80_03C1, // s_mov_b32 s0, -1
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8000_8100, // s_add_u32 s0, s0, 1
        0x8201_8001, // s_addc_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];
    let sub = [
        0xBE80_0380, // s_mov_b32 s0, 0
        0xBE81_0380, // s_mov_b32 s1, 0
        0x8080_8100, // s_sub_u32 s0, s0, 1
        0x8281_8001, // s_subb_u32 s1, s1, 0
        0x8502_0001, // s_cselect_b32 s2, s1, s0
        0xBF07_8002, // s_cmp_lg_u32 s2, 0
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE83_0380, // s_mov_b32 s3, 0
        S_ENDPGM,
    ];

    for words in [add, sub] {
        lowers(&words, 0).unwrap();
    }
}

fn perm_features(selector: u32) -> u64 {
    // Synthetic compute shader:
    // v0 is the thread ID and can supply a dynamic selector.
    // Store the result in LDS to keep the permutation live.
    let words = [
        0x7E02_02FFu32,
        0x817F_34AB,
        0x7E04_02FF,
        0xFE01_56CD,
        0xD744_0003,
        257 | (258 << 9) | (selector << 18),
        0x3408_0082,
        0xD834_0000,
        0x0000_0304,
        S_ENDPGM,
    ];

    let code: Vec<u8> = words.iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();

    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![],
        used: vec![],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15,
            threads: [64, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, false, 256).unwrap();

    assert!(p.blocks.iter()
        .flat_map(|b| &b.insts)
        .any(|i| i.name() == "v_perm_b32"));

    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();

    let io = io::raise(&p, &native).unwrap();

    let emitted = lower(&Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
    }).unwrap();

    let container =
        crate::Container::parse(&emitted.dxil).unwrap();

    let features =
        container.part(crate::FourCC::SFI0).unwrap();

    u64::from_le_bytes(features.data.try_into().unwrap())
}

#[test]
fn perm_constant_selector_needs_no_int64() {
    assert_eq!(perm_features(128) & 0x8000, 0);
}

#[test]
fn perm_dynamic_selector_needs_no_int64() {
    assert_eq!(
        perm_features(256) & 0x8000,
        0,
        "dynamic v_perm_b32 must not require INT64"
    );
}

#[test]
fn a_descriptor_selected_by_scc_picks_its_heap_index() {
    // Two buffer descriptors loaded from the table at s0, one picked by
    // a root constant (s1) with s_cselect_b64 per half, and loaded
    // through by index and stored to LDS so the load is needed.
    let words = [
        0xBE84_0300, // s_mov_b32 s4, s0
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
        0xF408_0302,
        0xFA00_0010, // s_load_dwordx4 s[12:15], s[4:5], 0x10
        0xBF06_8001, // s_cmp_eq_u32 s1, 0
        0x8590_0C08, // s_cselect_b64 s[16:17], s[8:9], s[12:13]
        0x8592_0E0A, // s_cselect_b64 s[18:19], s[10:11], s[14:15]
        0xE030_2000,
        0x8004_0100, // buffer_load_dword v1, v0, s[16:19], 0 idxen
        0xD834_0000,
        0x0000_0100, // ds_write_b32 v0, v1
        S_ENDPGM,
    ];
    let layout = || vec![root(RootType::Table, 0, 0), root(RootType::Constants, 1, 1)];
    // Both are structured buffers of dwords in the table's range.
    let used = || {
        vec![UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 4,
            dwords: 4,
            user_data: 0,
            slot: 0,
            written: true,
        }]
    };
    lower_with(&words, layout(), used()).unwrap();
}

/// Tables of 2D textures at s0 and samplers at s1.
fn texture_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let range = |kind, user_data, slot| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: if kind == ResourceType::Sampler { 4 } else { 8 },
        user_data,
        slot,
        written: true,
    };
    (
        vec![root(RootType::Table, 0, 0), root(RootType::Table, 1, 1)],
        vec![
            range(ResourceType::Srv, 0, 0),
            range(ResourceType::Sampler, 1, 1),
        ],
    )
}

#[test]
fn waterfall_loops_over_per_lane_descriptors_sample_with_each_lanes_own() {
    use crate::resource::tests::{
        WATERFALL_FETCHED_WAVE32, WATERFALL_FETCHED_WAVE64, WATERFALL_PICKED_WAVE32,
    };
    for (words, wave64) in [
        (WATERFALL_FETCHED_WAVE32, false),
        (WATERFALL_FETCHED_WAVE64, true),
        (WATERFALL_PICKED_WAVE32, false),
    ] {
        let (layout, used) = texture_tables();
        let l = lower_wave(words, layout, used, wave64).unwrap();
        // The loop's reads of the first lane became each lane's own
        // dwords: no wave operation is left.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

/// [`texture_tables`] with a raw buffer UAV at dword 16 of the first.
pub(crate) fn texture_and_uav_tables() -> (Vec<RootParam>, Vec<UsedResource>) {
    let (layout, mut used) = texture_tables();
    used.push(UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 16,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 0,
        slot: 0,
        written: true,
    });
    (layout, used)
}

#[test]
fn waterfall_loops_over_descriptors_joined_per_lane_sample_with_each_lanes_own() {
    use crate::resource::tests::{WATERFALL_JOINED_MIXED_WAVE32, WATERFALL_JOINED_WAVE32};
    for words in [WATERFALL_JOINED_WAVE32, WATERFALL_JOINED_MIXED_WAVE32] {
        let (layout, used) = texture_and_uav_tables();
        let l = lower_wave(words, layout, used, false).unwrap();
        // One image handle, from the join's per-lane heap index.
        assert_eq!(l.nonuniform_handles, 1);
        assert!(!l.wave_ops);
    }
}

#[test]
fn scalar_bit_tests_lower() {
    // Each tests one bit of a constant into SCC and branches on it (only
    // code with an effect needs its operands).
    let tail = [
        0xBF85_0001, // s_cbranch_scc1 -> s_endpgm
        0xBE84_0380, // s_mov_b32 s4, 0
        S_ENDPGM,
    ];
    let bit_tests: [&[u32]; 4] = [
        &[0xBE81_0387, 0xBF0C_8301], // s_mov_b32 s1, 7; s_bitcmp0_b32 s1, 3
        &[0xBE81_0387, 0xBF0D_8301], // s_mov_b32 s1, 7; s_bitcmp1_b32 s1, 3
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0E_8300, // s_bitcmp0_b64 s[0:1], 3
        ],
        &[
            0xBE80_0387, // s_mov_b32 s0, 7
            0xBE81_0380, // s_mov_b32 s1, 0
            0xBF0F_8300, // s_bitcmp1_b64 s[0:1], 3
        ],
    ];
    for head in bit_tests {
        let words: Vec<u32> = head.iter().chain(&tail).copied().collect();
        lowers(&words, 0).unwrap();
    }
}

#[test]
#[ignore = "ours marks joins read through joins only with VICTORY_STRICT_JOINS (40 programs stop otherwise)"]
fn a_missing_value_stays_missing_through_two_live_joins() {
    let mut words = [
        0xF490_0180,
        0,           // s_memtime s[6:7]
        0xBF06_8000, // s_cmp_eq_u32 s0, 0 (s0 = group id X)
        0xBF85_0001, // skip the first overwrite
        0xBE86_0380, // s_mov_b32 s6, 0
        0xBF06_8101, // s_cmp_eq_u32 s1, 1 (s1 = group id Y)
        0xBF85_0001, // skip the second overwrite
        0xBE86_0381, // s_mov_b32 s6, 1
        0xBF07_8006, // s_cmp_lg_u32 s6, 0
        0xBF85_0001, // use the result to branch
        0xBE83_0380,
        S_ENDPGM,
    ];
    let group_ids_xy = 3 << 7;
    // Compare to a direct read so future timestamp support works in both cases.
    let refusal = |code: &[u32]| match lowers(code, group_ids_xy) {
        Ok(()) => None,
        Err(crate::ShaderError::Unsupported { what, .. }) => Some(what),
        Err(error) => panic!("{error}"),
    };
    let direct = [&words[..2], &words[8..]].concat();
    assert_eq!(refusal(&words), refusal(&direct));
    words[8] = 0xBF07_8000; // read the group id instead; the timestamp is dead
    lowers(&words, group_ids_xy).expect("dead timestamp");
}

#[test]
fn buffer_formats_by_number() {
    // The numbers the disassembler names 8_8_8_8_UNORM, 16_16_SNORM,
    // 2_10_10_10_UNORM, 16_FLOAT, 32_32_32_32_FLOAT.
    assert_eq!(buffer_format(56), Some((&[8, 8, 8, 8][..], Numeric::Unorm)));
    assert_eq!(buffer_format(24), Some((&[16, 16][..], Numeric::Snorm)));
    assert_eq!(
        buffer_format(50),
        Some((&[10, 10, 10, 2][..], Numeric::Unorm))
    );
    assert_eq!(buffer_format(13), Some((&[16][..], Numeric::Float)));
    assert_eq!(
        buffer_format(77),
        Some((&[32, 32, 32, 32][..], Numeric::Float))
    );
    // Invalid, past the table.
    assert_eq!(buffer_format(0), None);
    assert_eq!(buffer_format(78), None);
}

#[test]
fn packed_buffer_formats_by_number() {
    // LLVM's `UfmtGFX10`: 10_11_11 is 30-36, 11_11_10 37-43,
    // 10_10_10_2 44-49. Channels from the lowest bits: R11G11B10_FLOAT
    // is 10_11_11 (Mesa), 10_10_10_2 has the 2-bit channel first.
    assert_eq!(buffer_format(30), Some((&[11, 11, 10][..], Numeric::Unorm)));
    assert_eq!(buffer_format(36), Some((&[11, 11, 10][..], Numeric::Float)));
    assert_eq!(buffer_format(37), Some((&[10, 11, 11][..], Numeric::Unorm)));
    assert_eq!(buffer_format(43), Some((&[10, 11, 11][..], Numeric::Float)));
    assert_eq!(
        buffer_format(44),
        Some((&[2, 10, 10, 10][..], Numeric::Unorm))
    );
    assert_eq!(
        buffer_format(45),
        Some((&[2, 10, 10, 10][..], Numeric::Snorm))
    );
    assert_eq!(
        buffer_format(46),
        Some((&[2, 10, 10, 10][..], Numeric::Uscaled))
    );
    assert_eq!(
        buffer_format(47),
        Some((&[2, 10, 10, 10][..], Numeric::Sscaled))
    );
    assert_eq!(
        buffer_format(48),
        Some((&[2, 10, 10, 10][..], Numeric::Uint))
    );
    assert_eq!(
        buffer_format(49),
        Some((&[2, 10, 10, 10][..], Numeric::Sint))
    );
}

/// A half's value (sign, 5-bit exponent biased 15, 10-bit mantissa), as
/// `legacyF16ToF32` widens it.
fn half(h: u32) -> f32 {
    let (s, e, m) = ((h >> 15) & 1, (h >> 10) & 31, h & 1023);
    let v = match e {
        0 => m as f32 * 2f32.powi(-24),
        31 if m == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1024 + m) as f32 * 2f32.powi(e as i32 - 25),
    };
    if s == 1 { -v } else { v }
}

#[test]
fn small_floats_widen_as_halves() {
    // Unsigned 11- and 10-bit floats: a 5-bit exponent biased 15 over a
    // 6- or 5-bit mantissa, no sign; values from the D3D/GL spec.
    let f11 = |x: u32| half(x << half_shift(11));
    let f10 = |x: u32| half(x << half_shift(10));
    assert_eq!(f11(0), 0.0);
    assert_eq!(f11(0x001), 2f32.powi(-20)); // smallest denormal
    assert_eq!(f11(0x03F), 63.0 * 2f32.powi(-20)); // largest denormal
    assert_eq!(f11(0x040), 2f32.powi(-14)); // smallest normal
    assert_eq!(f11(0x3C0), 1.0);
    assert_eq!(f11(0x3E0), 1.5);
    assert_eq!(f11(0x7BF), 65024.0); // largest
    assert_eq!(f11(0x7C0), f32::INFINITY);
    assert!(f11(0x7C1).is_nan());
    assert_eq!(f10(0x001), 2f32.powi(-19));
    assert_eq!(f10(0x020), 2f32.powi(-14));
    assert_eq!(f10(0x1E0), 1.0);
    assert_eq!(f10(0x3DF), 64512.0);
    assert_eq!(f10(0x3E0), f32::INFINITY);
    assert!(f10(0x3FF).is_nan());
    // A 16-bit float is a half already, sign included.
    assert_eq!(half(0xBC00 << half_shift(16)), -1.0);
}

/// A program's constant table starts after its instructions, unless a
/// load at a fixed offset reads below that.
#[test]
fn the_code_table_starts_after_the_instructions() {
    // s_nop 0, s_endpgm, then 1,000 dwords of constants.
    let mut words = vec![0xBF80_0000, S_ENDPGM];
    words.extend(0..1000u32);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 256).unwrap();
    let at = |offset: u32, dynamic: bool| resource::Address {
        param: resource::CODE,
        offset,
        dynamic: dynamic.then_some(ir::Value(0)),
    };
    let (computed, fixed_after, fixed_inside) = (at(0, true), at(12, false), at(4, false));
    // A load at a computed offset from the code's start: the table is
    // the constants only, not the whole program.
    assert_eq!(super::code_table_start(&p, &[&computed], 0), 8);
    assert_eq!(super::code_table_start(&p, &[&computed, &fixed_after], 0), 8);
    // A load at a fixed offset inside the instructions keeps the start.
    assert_eq!(super::code_table_start(&p, &[&computed, &fixed_inside], 0), 0);
    // Loads past the instructions only: from the lowest of them.
    assert_eq!(super::code_table_start(&p, &[&fixed_after], 12), 12);
}

#[test]
fn v_cndmask_accepts_uniform_and_constant_masks() {
    // Uniform select (`s_cselect_b32`) and inline constant masks in `v_cndmask_b32`
    // (resolved in `Structured::others` or directly as constants).
    let words = [
        0xBF06_8000u32, // s_cmp_eq_u32 s0, 0
        0x8500_80C1,    // s_cselect_b32 s0, -1, 0
        0xD501_0001,
        0x0001_0080,    // v_cndmask_b32 v1, 0, 1, s0
        0xD501_0002,
        0x0201_02C1,    // v_cndmask_b32 v2, 1, v1, -1
        0xD834_0000,
        0x0000_0200,    // ds_write_b32 v0, v2
        S_ENDPGM,
    ];
    lowers(&words, 1 << 15 | 1 << 7).unwrap();
}
