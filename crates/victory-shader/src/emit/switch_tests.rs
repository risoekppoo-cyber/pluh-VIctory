//! The switches of [`super::switches`]: with every one of them unset the
//! translation of a few programs is byte for byte deterministic and unchanged
//! vs explicitly off (`0`), and each one changes what it says.

use super::container::{self, SigElement};
use super::host::{Dispatch, Host, Root, View};
use super::switches::with_switches;
use super::wave64_programs as w64p;
use super::wave64_tests as w64;
use super::{HostShader, emit, lower, validator};
use crate::dxbc::{Container, FourCC};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{ShaderError, io, ir, resource, structure};

/// FNV-1a of `bytes`: a fingerprint that stays the same across builds.
fn fingerprint(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn table(slot: u8, user_data: u8) -> RootParam {
    RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot }
}

fn uav(table_offset_dwords: u32, lower_bound: u32, stride: u32, dwords: u8, user_data: u8) -> UsedResource {
    UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound,
        stride,
        dwords,
        user_data,
        slot: 0,
        written: true,
    }
}

/// A pixel program: an image's texel loaded, 1 added, stored back, and
/// exported to a float colour target.
const PIXEL: &[u32] = &[
    0xBE82_0300, // s_mov_b32 s2, s0
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF40C_0201, // s_load_dwordx8 s[8:15], s[2:3], 0
    0xFA00_0000,
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xF000_3F88, // image_load v[2:5], v[0:1], s[8:15] dmask:0xf 2D glc dlc
    0x0002_0200,
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0x0604_04F2, // v_add_f32 v2, 1.0, v2
    0xF020_3F08, // image_store v[2:5], v[0:1], s[8:15] dmask:0xf 2D glc
    0x0002_0200,
    0xF800_180F, // exp mrt0 v2, v3, v4, v5 done vm
    0x0504_0302,
    0xBF81_0000, // s_endpgm
];

/// The pixel program `words` translated, with one float colour target.
pub(super) fn pixel(words: &[u32]) -> Result<HostShader, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 8,
        layout: vec![table(0, 0)],
        used: vec![uav(0, 0, 4, 8, 0)],
        io: StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, patches: vec![] },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 15,
        half: false,
    };
    let osg1 = container::signature(&[target], false);
    let bytes = crate::dxbc::build(&[(FourCC::OSG1, &osg1)]);
    let c = Container::parse(&bytes)?;
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let out = emit(&c, &native, &p, &st, &io, &res)?;
    validate(&out);
    Ok(out)
}

/// MUBUF `op vdata, vaddr, s[srsrc:srsrc+3], 0 idxen`.
const fn mubuf_idxen(op: u8, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    [0x38 << 26 | (op as u32) << 18 | 1 << 13, 0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32]
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], byte_offset`.
const fn s_load_dwordx4(dst: u8, base: u8, byte_offset: u32) -> [u32; 2] {
    [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), (125 << 25) | (byte_offset & 0x1F_FFFF)]
}

/// A compute program of four threads: element `thread` of the typed buffer
/// view at table dword 0 loaded (four floats), each channel multiplied by
/// itself, and stored to the same element of the view at dword 8.
fn typed_body() -> Vec<u32> {
    let mut w = vec![0xBE85_0380]; // s_mov_b32 s5, 0
    w.extend_from_slice(&s_load_dwordx4(8, 4, 0));
    w.extend_from_slice(&s_load_dwordx4(12, 4, 32));
    w.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0)
    w.extend_from_slice(&mubuf_idxen(0x03, 2, 0, 8)); // buffer_load_format_xyzw v[2:5], v0
    w.push(0xBF8C_3F70); // s_waitcnt vmcnt(0)
    for r in 2..6u32 {
        w.push(0x1000_0000 | r << 17 | r << 9 | (256 + r)); // v_mul_f32 vr, vr, vr
    }
    w.extend_from_slice(&mubuf_idxen(0x07, 2, 0, 12)); // buffer_store_format_xyzw v[2:5], v0
    w.push(0xBF81_0000); // s_endpgm
    w
}

/// The compute program `words` translated (four threads, a table at s4).
pub(super) fn compute(words: &[u32]) -> Result<HostShader, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![table(0, 4)],
        used: vec![uav(0, 0, 16, 4, 4), uav(8, 1, 16, 4, 4)],
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [4, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })?;
    let out = HostShader {
        stage: HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        samplers: l.samplers,
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: res.root_indexed_views,
        written: None,
    };
    validate(&out);
    Ok(out)
}

fn validate(s: &HostShader) {
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut s.dxil.clone()).expect("DXIL validation failed");
    }
}

/// `super::emit` of `native` for a host of 32-lane waves.
fn emitted_for_32(native: &NativeProgram) -> Result<HostShader, ShaderError> {
    let mut bytes = b"DXBC".to_vec();
    bytes.extend([0u8; 16]);
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(32u32.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    let c = Container::parse(&bytes)?;
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    lower::set_thread_max_wave(Some(32));
    let out = emit(&c, native, &p, &st, &io, &res);
    lower::set_thread_max_wave(None);
    out
}

/// The programs whose translations are checked, by name.
pub(super) fn programs() -> Vec<(&'static str, Box<dyn Fn() -> Result<HostShader, ShaderError>>)> {
    vec![
        ("pixel", Box::new(|| pixel(PIXEL))),
        ("typed", Box::new(|| compute(&typed_body()))),
        ("wave64 or", Box::new(|| emitted_for_32(&w64::program(0xBF88_0000)))),
        ("wave64 prefix", Box::new(|| emitted_for_32(&w64p::wave_prefix_program(false)))),
        ("wave64 flag", Box::new(|| emitted_for_32(&w64::flag_program(Some(1))))),
        ("counted", Box::new(|| counted(&counted_body(), 64))),
        ("counted on 32", Box::new(|| counted(&counted_body(), 32))),
    ]
}

#[test]
fn with_every_switch_unset_translations_are_unchanged() {
    let off = [("VICTORY_NAN_GUARD", "0"), ("VICTORY_NAN_METER", "0"), ("VICTORY_NAN_ORIGIN", "")];
    for (name, make) in programs() {
        let plain = with_switches(&[], &make).unwrap_or_else(|e| panic!("{name}: {e}"));
        let explicit_off = with_switches(&off, &make).unwrap_or_else(|e| panic!("{name} (off): {e}"));
        assert_eq!(
            fingerprint(&plain.dxil),
            fingerprint(&explicit_off.dxil),
            "{name}: unset vs explicitly off diverged"
        );
        assert!(!plain.root_uavs.contains(&super::SLOT_NAN), "{name}: unexpected SLOT_NAN");
        assert!(
            !plain.user_data.iter().any(|u| u.root == RootType::Other(super::USER_NAN_SLOT)),
            "{name}: unexpected USER_NAN_SLOT"
        );
    }
    assert_ne!(super::USER_NAN_SLOT, super::USER_GROUP_BASE, "USER_NAN_SLOT must not collide with USER_GROUP_BASE");
}

/// A program of one console wave of 64 threads where each lane adds 1 to
/// counter[local x] through a buffer atomic, picks by a compare, ballots,
/// and stores what it picked.
fn counted_body() -> Vec<u32> {
    vec![
        0x3402_0082, // v_lshlrev_b32 v1, 2, v0
        0x7E04_0281, // v_mov_b32 v2, 1
        0xE0C8_1000, 0x8002_0201, // buffer_atomic_add v2, v1, s[8:11], 0 offen
        0x7D88_0000, // v_cmp_gt_u32 vcc, s0, v0
        0x0206_0480, // v_cndmask_b32 v3, 0, v2, vcc
        0x7E08_026A, // v_mov_b32 v4, vcc_lo
        0x4A06_0903, // v_add_nc_u32 v3, v3, v4
        0x38 << 26 | 0x1C << 18 | 1 << 12,
        0x80 << 24 | 2 << 16 | 3 << 8 | 1, // buffer_store_dword v3, v1, s[8:11], 0 offen
    ]
}

/// `body` as a program of [`w64p::native`] whose dispatch is counted in
/// threads, for a host of waves of `host_wave` lanes.
fn counted(body: &[u32], host_wave: u32) -> Result<HostShader, ShaderError> {
    let native = w64p::native(body);
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    w64p::lowered_counted(&native, &p, &std::collections::HashSet::new(), host_wave, true)
}

/// `VICTORY_NAN_GUARD`: the typed program run on the card over four
/// elements, with the stored dwords back.
fn typed_on_card(shader: &HostShader, input: &[u32; 16], view_kind: u32) -> Option<Vec<Vec<u32>>> {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32G32B32A32_FLOAT;
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut all = Vec::new();
    for warp in [false, true] {
        let Ok(host) = Host::new(warp) else { continue };
        let (root, pso) = host.compute_pipeline(shader).expect("a pipeline");
        let zeros = [0u32; 16];
        let views = [
            View::TypedUav { data: input, format: DXGI_FORMAT_R32G32B32A32_FLOAT, elem_bytes: 16 },
            View::TypedUav { data: &zeros, format: DXGI_FORMAT_R32G32B32A32_FLOAT, elem_bytes: 16 },
        ];
        let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        let out = host
            .dispatch(&root, &pso, &Dispatch { roots: roots(shader, ud, view_kind), views: &views, samplers: &[], groups: [1, 1, 1] })
            .expect("a dispatch");
        all.push(out[1].clone());
    }
    (!all.is_empty()).then_some(all)
}

/// The user data, and the table of view kinds when the program asks for it
/// (both views of the kind `view_kind`, 16 bytes an element).
fn roots(shader: &HostShader, ud: Vec<u32>, view_kind: u32) -> Vec<(u32, Root)> {
    let mut roots = vec![(0, Root::Constants(ud))];
    if shader.root_srvs.contains(&super::SLOT_TABLE_STRIDES) {
        roots.push((1, Root::View { srv: true, data: vec![16 | view_kind; 2] }));
    }
    roots
}

/// Typed stores keep NaNs and infinities unless `VICTORY_NAN_GUARD=2`,
/// which stores the NaNs cards make as 0 and infinities as +-65504, and
/// lets other numbers through, through a view of a float format only (the
/// host's view kinds say). Colour exports are guarded from `1` on.
#[test]
fn the_nan_guard_clamps_what_it_says_where_it_says() {
    let inf = f32::INFINITY.to_bits();
    let big = 1e30f32.to_bits();
    let nan = 0x7FC0_0000;
    // Squared: 4, +inf, +inf (made by the card), the card's NaN.
    let input = [
        2f32.to_bits(), inf, big, nan,
        (-3f32).to_bits(), (-1e30f32).to_bits(), 0, 0x3F80_0000,
        nan, nan, inf, inf,
        0x4000_0000, 0x4000_0000, 0x4000_0000, 0x4000_0000,
    ];
    let square = |x: u32| {
        let f = f32::from_bits(x);
        (f * f).to_bits()
    };
    let clamp = |x: u32| match x {
        x if x & 0x7FFF_FFFF == 0x7FC0_0000 || x == 0x7FFF_FFFF => 0,
        x if x & 0x7FFF_FFFF == 0x7F80_0000 => x & 0x8000_0000 | 65504f32.to_bits(),
        x => x,
    };
    for (mode, kind, guarded) in [("", 0, false), ("1", 0, false), ("2", 0, true), ("2", super::VIEW_INTEGER, false)] {
        let shader = with_switches(&[("VICTORY_NAN_GUARD", mode)], || compute(&typed_body())).unwrap();
        let Some(runs) = typed_on_card(&shader, &input, kind) else { return };
        for got in runs {
            for (k, (&x, &y)) in input.iter().zip(&got).enumerate() {
                let want = if guarded { clamp(square(x)) } else { square(x) };
                let nans = f32::from_bits(want).is_nan() && f32::from_bits(y).is_nan();
                assert!(y == want || nans, "guard {mode:?}, view kind {kind:#x}, element {k}: {y:#x}, want {want:#x}");
            }
        }
    }
    // Colour exports: `1` and `2` change the pixel program, which still validates.
    let plain = with_switches(&[], || pixel(PIXEL)).unwrap().dxil;
    for mode in ["1", "2"] {
        let guarded = with_switches(&[("VICTORY_NAN_GUARD", mode)], || pixel(PIXEL)).unwrap().dxil;
        assert_ne!(guarded, plain, "guard {mode}");
    }
    let only_stores = with_switches(&[("VICTORY_NAN_GUARD", "1")], || compute(&typed_body())).unwrap().dxil;
    assert_eq!(only_stores, compute(&typed_body()).unwrap().dxil, "guard 1 leaves typed stores");
}

/// `VICTORY_NAN_METER=1` gives colour exports and typed stores their counts
/// in the host's buffer, at the place the host names; `VICTORY_NAN_ORIGIN`
/// adds the counts by instruction in the programs it names, and only there.
#[test]
fn the_nan_meter_asks_for_its_buffer_and_its_place() {
    let asks = |s: &HostShader| {
        (s.root_uavs.contains(&super::SLOT_NAN), s.user_data.iter().any(|u| u.root == RootType::Other(super::USER_NAN_SLOT)))
    };
    for make in [(|| pixel(PIXEL)) as fn() -> Result<HostShader, ShaderError>, || compute(&typed_body())] {
        assert_eq!(asks(&with_switches(&[], make).unwrap()), (false, false));
        let metered = with_switches(&[("VICTORY_NAN_METER", "1")], make).unwrap();
        assert_eq!(asks(&metered), (true, true));
        // Named by another hash: as without the origin switch.
        let other = with_switches(&[("VICTORY_NAN_METER", "1"), ("VICTORY_NAN_ORIGIN", "00000000000000aa")], || super::with_program(0xbb, make)).unwrap();
        assert_eq!(other.dxil, metered.dxil);
        let named = with_switches(&[("VICTORY_NAN_METER", "1"), ("VICTORY_NAN_ORIGIN", "00000000000000bb")], || super::with_program(0xbb, make)).unwrap();
        assert_ne!(named.dxil, metered.dxil);
        // Without the meter the origin switch does nothing.
        let alone = with_switches(&[("VICTORY_NAN_ORIGIN", "00000000000000bb")], || super::with_program(0xbb, make)).unwrap();
        assert_eq!(asks(&alone), (false, false));
    }
    assert_eq!(super::switches::parse_hashes(Some(" 0x00000000000000bb, 12,ffffffffffffffff")), vec![0xbb, u64::MAX]);
}
