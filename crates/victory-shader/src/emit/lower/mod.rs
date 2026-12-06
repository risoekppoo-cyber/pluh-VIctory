//! IR to DXIL, one machine instruction at a time (decision 0003).
//!
//! Every register dword is an `i32` (SCC an `i1`); float operations bitcast
//! their operands. Lane masks exist only as the per-lane booleans of
//! structurisation; branches and guards are built from them. A value the
//! emitter cannot express is `Missing` with a reason, and only fails the
//! program when something with an effect (an export, a branch) needs it.

use crate::fx::{Map as HashMap, Set as HashSet};
use std::collections::BTreeMap;

use super::UserData;
use super::bitcode::{Attr, Bin, Cast, Rmw, Tag, Term, V, pred};
use super::container::SigElement;
use super::shader::{Shader, flags};
use crate::ShaderError;
use crate::gfx10::{Dpp, Fields, NULL, Operand};
use crate::io::{Barycentric, Export, Input, Interp, Io, Target};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram, ResourceType, RootType, StageIo, Usage, UsedResource};
use crate::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source};
use crate::structure::{Atom, Bool, LaneExit, Structured};

/// The ray-tracing node test (`image_bvh_intersect_ray`), a child module so
/// it shares the emitter's state.
#[path = "../intersect.rs"]
pub(super) mod intersect;

/// 64-bit floats (the water volumetrics' wave sums of doubles, taken back as floats), a child
/// module so it shares the emitter's state.
#[path = "../float64.rs"]
mod float64;

/// Lane masks the ballot cannot give, as their writing instruction makes them (a child module
/// for the same reason).
#[path = "../mask_numbers.rs"]
pub(super) mod mask_numbers;

/// The first thread's set-up of the group's shared memory (a child module for the same reason).
#[path = "../first_init.rs"]
mod first_init;

/// Per-console-wave host-wave meetings, strict half-wave guards, LDS ordering analysis,
/// host-wave loop branching, dynamic slot addresses, and software 3D filtering.
#[path = "../pair_meetings.rs"]
mod pair_meetings;
pub(super) use pair_meetings::*;

/// The forms' flags after a panic in a translation (a child module so it sees them).
#[cfg(test)]
#[path = "../scope_tests.rs"]
mod scope_tests;

// The emitter split by concern: the analyses and host settings it decides by, then
// `Lower`'s methods, one `impl` block per file.
mod analysis;
pub(super) use analysis::*;
mod settings;
pub use settings::{host_settings, set_host_max_wave, set_host_rdna, set_thread_max_wave};
pub(super) use settings::*;
#[cfg(test)]
pub(super) use settings::THREAD_MAX_WAVE as TEST_HOST_WAVE;
mod run;
mod inputs;
mod memory;
mod masks;
mod operands;
mod lanes;
mod results;
mod lds;
mod inst;
mod scalar;
mod smem;
mod format;
mod descriptors;
mod valu;
mod valu16;
mod integer;
mod interp;
mod image;
mod buffer;
mod export;
mod control_flow;

/// `VICTORY_D16_BITS` (default 0; `=1` enables): heuristic for image `d16` loads and gathers
/// through integer views (`Lower::d16_bits`). Off by default because float textures have no
/// view-kind word, so positive f32 subnormals (`0x0000_0001..=0x0000_FFFF`) and negative NaNs
/// (`0xFFFF_8000..=0xFFFF_FFFF`) are otherwise misclassified as 16-bit integers and returned as
/// raw f16 bits (`1.0`, `+Inf`, `NaN`). Typed buffers use exact view-kind words
/// (`Lower::integer_view` + `SLOT_TABLE_STRIDES`) and are unaffected.
pub(super) fn d16_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_D16_BITS").is_some_and(|v| v == "1"))
}

type Why = &'static str;

/// How an interpolation evaluates an input channel.
#[derive(Debug, Clone, Copy)]
enum Eval {
    /// Loaded with this DXIL interpolation mode (1: constant, P0).
    Mode(u8),
    /// From the vertex values of a constant element: P0 when `p0`, plus
    /// i (P1 - P0), plus j (P2 - P0), weights as floats.
    Weights {
        p0: bool,
        i: Option<V>,
        j: Option<V>,
    },
}

#[derive(Debug, Clone, Copy)]
enum Val {
    I32(V),
    Bit(V),
    Missing(Why),
}

pub(crate) struct Lowered {
    pub dxil: Vec<u8>,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    pub root_cbvs: Vec<u8>,
    pub root_srvs: Vec<u8>,
    pub root_uavs: Vec<u8>,
    pub user_data: Vec<UserData>,
    pub samplers: Vec<[u32; 4]>,
    /// The wave size the shader requires of the host, if any.
    pub wave_size: Option<u32>,
    /// Heap handles made with a non-uniform index.
    #[cfg(test)]
    pub nonuniform_handles: u32,
    #[cfg(test)]
    pub barrier_modes: Vec<u32>,
    /// Whether the program uses wave operations.
    #[cfg(test)]
    pub wave_ops: bool,
    /// Whether the module declares `dx.op.waveGetLaneIndex`.
    #[cfg(test)]
    pub uses_lane_index: bool,
    /// Whether the module contains the 32-lane half mask (`!31`).
    #[cfg(test)]
    pub has_half_wave_mask: bool,
    /// Whether the program declares D3D12's early depth-stencil test.
    #[cfg(test)]
    pub early_depth: bool,
    #[cfg(all(test, windows))]
    pub lds_dwords: u32,
}

pub(crate) struct Parts<'a> {
    pub native: &'a NativeProgram,
    pub p: &'a Program,
    pub st: &'a Structured,
    pub io: &'a Io,
    pub res: &'a Resources,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    pub prims: Vec<SigElement>,
    /// Mesh: what the group id arrives multiplied by.
    pub mesh_stride: u32,
}

enum Stop {
    /// A phi whose incoming value has no DXIL form was read: redo with it missing.
    Retry(Value, Why),
    Fail(ShaderError),
}

pub(crate) fn lower(parts: &Parts) -> Result<Lowered, ShaderError> {
    super::first_group::lower(parts, counted_in_threads(parts))
}

/// Whether the title dispatches the program by a count of threads whose last
/// group may be partial: the structure builder's programs of one dimension.
/// Their lanes past the count must not run (they count the lanes of a wave
/// and store). Not where a group barrier would wait for lanes that left. Where
/// two host waves of 32 stand for a console wave (they exchange, which takes
/// all lanes) the lanes past the count stay and are left out of memory, EXEC's
/// ballots and the wave's reductions instead (`Lower::partial_active`).
fn counted_in_threads(parts: &Parts) -> bool {
    let crate::native::StageIo::Cs(cs) = &parts.native.io else {
        return false;
    };
    cs.threads[0] > 1
        && cs.threads[1..] == [1, 1]
        && crate::spill::is_spilled(parts.native)
        && !parts.p.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name() == "s_barrier")
}

/// [`lower`]; `counted`: the lanes past a dispatch's count of threads leave
/// at once (`shader.rs` `USER_DISPATCH_THREADS_X`; after DexNom/VIctory
/// bc3cd4b0, which does so for two of the programs by their digests).
pub(super) fn lower_counted(parts: &Parts, counted: bool) -> Result<Lowered, ShaderError> {
    let mut bad = HashMap::default();
    loop {
        match Lower::new(parts, &bad).run(counted) {
            Ok(l) => return Ok(l),
            Err(Stop::Retry(v, why)) => {
                if bad.insert(v, why).is_some() {
                    return Err(ShaderError::Unsupported {
                        offset: 0,
                        what: "a phi that does not settle",
                    });
                }
            }
            Err(Stop::Fail(e)) => return Err(e),
        }
    }
}

const TWO_PI: f32 = std::f32::consts::TAU;
/// `s_sendmsg` id of a mesh or NGG stage's output allocation request.
const GS_ALLOC_REQ: u16 = 9;
/// `s_sendmsg` id that ends a pixel wave's ordered section.
const ORDERED_PS_DONE: u16 = 7;
/// Hardware register (of `s_setreg_b32`) a pixel wave names its packer in
/// before it waits for the waves it overlaps.
const POPS_PACKER: u16 = 25;
/// The operand `src_pops_exiting_wave_id`.
const POPS_EXITING: u8 = 239;

/// The instructions inside a pixel program's ordered section
/// (primitive-ordered pixel shading, which the console compiler makes of
/// rasterizer ordered views): from the write of `POPS_PACKER`, along every
/// path, to the message that ends the section or the program's end. The
/// console waits there until the waves holding earlier primitives' samples
/// of the same pixels have left their sections; a host's rasterizer ordered
/// views wait by themselves, at their first access. Empty for a program
/// without such a section.
fn ordered_section(p: &Program) -> HashSet<Site> {
    let starts = |i: &Inst| {
        matches!(i.name(), "s_setreg_b32" | "s_setreg_imm32_b32")
            && matches!(i.fields, Fields::Sop { imm: Some(imm), .. } if imm & 0x3F == POPS_PACKER)
    };
    let ends = |i: &Inst| {
        i.name() == "s_sendmsg"
            && matches!(i.fields, Fields::Sopp { imm } if imm & 0xF == ORDERED_PS_DONE)
    };
    let mut section = HashSet::default();
    let mut entered = vec![false; p.blocks.len()];
    let mut work: Vec<Site> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            (0..block.insts.len())
                .filter(|&i| starts(&block.insts[i]))
                .map(move |i| (b, i))
        })
        .collect();
    while let Some((b, from)) = work.pop() {
        let block = &p.blocks[b];
        let mut done = false;
        for i in from..block.insts.len() {
            if ends(&block.insts[i]) {
                done = true;
                break;
            }
            section.insert((b, i));
        }
        if done {
            continue;
        }
        for (t, next) in p.blocks.iter().enumerate() {
            if next.preds.contains(&b) && !std::mem::replace(&mut entered[t], true) {
                work.push((t, 0));
            }
        }
    }
    section
}

/// The f16 bits of inline float constant `c` (240..=248: 0.5, -0.5, 1.0,
/// -1.0, 2.0, -2.0, 4.0, -4.0, 1/(2 pi)).
fn inline_f16(c: u8) -> u32 {
    [
        0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118,
    ][usize::from(c - 240)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Numeric {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A GFX10 buffer format (the unified format of typed buffer loads): the
/// channel widths from the lowest bits up, and how the channels convert.
/// Formats are numbered in families (`8`, `16`, `8_8`, ...: AMD names
/// list channels from the highest bits), each with its numeric formats in
/// the order unorm, snorm, uscaled, sscaled, uint, sint, float.
fn buffer_format(format: u8) -> Option<(&'static [u32], Numeric)> {
    use Numeric::*;
    const NORM: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint];
    const ALL: &[Numeric] = &[Unorm, Snorm, Uscaled, Sscaled, Uint, Sint, Float];
    const WIDE: &[Numeric] = &[Uint, Sint, Float];
    // Numbers and order from LLVM's `UfmtGFX10` (`SIDefines.h`); the GFX10
    // buffer formats have no 5_9_9_9. Channel order from Mesa
    // (`ac_formats.c`): R11G11B10_FLOAT is 10_11_11, and 10_10_10_2 has
    // its 2-bit channel in the lowest bits.
    const FAMILIES: [(&[u32], &[Numeric]); 14] = [
        (&[8], NORM),
        (&[16], ALL),
        (&[8, 8], NORM),
        (&[32], WIDE),
        (&[16, 16], ALL),
        (&[11, 11, 10], ALL),     // 10_11_11
        (&[10, 11, 11], ALL),     // 11_11_10
        (&[2, 10, 10, 10], NORM), // 10_10_10_2
        (&[10, 10, 10, 2], NORM), // 2_10_10_10
        (&[8, 8, 8, 8], NORM),
        (&[32, 32], WIDE),
        (&[16, 16, 16, 16], ALL),
        (&[32, 32, 32], WIDE),
        (&[32, 32, 32, 32], WIDE),
    ];
    let mut n = usize::from(format.checked_sub(1)?);
    for (bits, numerics) in FAMILIES {
        if n < numerics.len() {
            return Some((bits, numerics[n]));
        }
        n -= numerics.len();
    }
    None
}

/// How far a float channel of `width` bits (16, or the unsigned 11- and
/// 10-bit floats of the packed formats) shifts up to be a half:
/// the small floats are a half's exponent (5 bits, biased 15) and the top
/// of its mantissa, without the sign, so `legacyF16ToF32` widens them
/// exactly, denormals, infinities and NaNs included.
fn half_shift(width: u32) -> u32 {
    debug_assert!(matches!(width, 10 | 11 | 16), "{width}-bit float");
    if width == 16 { 0 } else { 15 - width }
}

const USE_INST: u8 = 1 << 0;
const USE_PHI: u8 = 1 << 1;
const USE_SOP_VALU: u8 = 1 << 2;
const USE_BFE_HEIGHT: u8 = 1 << 3;
const USE_ARITH: u8 = 1 << 4;

type AddrKey = (usize, u32, Option<u32>);

struct Lower<'a> {
    s: Shader,
    x: &'a Parts<'a>,
    bad: &'a HashMap<Value, Why>,
    lane_fail: HashMap<Value, Why>,
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    /// DXIL block per IR block (unreachable: none).
    block: Vec<Option<usize>>,
    cur: usize,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    /// IR phi location by value.
    phi_at: HashMap<Value, (usize, usize)>,
    /// Descriptor dwords with no host value (addresses, formats, all of a constant
    /// buffer's): no program reads them as numbers ([`Self::dead`]).
    stale: HashSet<Value>,
    /// See [`ordered_section`] (pixel programs).
    ordered: HashSet<Site>,
    /// Raw UAV buffers (see [`Lower::entry`]) the program loads from past its
    /// wave's cache (GLC): other groups write what it waits for. On the host
    /// they are globally coherent; a load in a loop that only waits would
    /// be made once otherwise.
    coherent: HashSet<(usize, u32)>,
    /// In the instruction being lowered: the host copy its root view's bytes
    /// are in ([`Lower::root_memory`]).
    root_copy: Option<V>,
    /// Whether the page [`Lower::memory`] last looked for has a copy.
    page_there: Option<V>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    read_phis: HashSet<Value>,
    params: HashMap<Value, (usize, u32)>,
    user_data: Option<V>,
    user_reads: BTreeMap<u32, UserData>,
    samplers: Vec<[u32; 4]>,
    descriptors: HashMap<(Site, bool), &'a Source>,
    scalar: HashMap<Site, Address>,
    exports: HashMap<Site, &'a Export>,
    interps: HashMap<Site, &'a Interp>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    /// Element strides read from the host's table by heap slot
    /// ([`super::shader::SLOT_STRIDES`]), by block and descriptor load.
    strides: HashMap<(usize, Site, u8), V>,
    /// Blocks splitting the edge from one IR block to another.
    edges: HashMap<(usize, usize), usize>,
    /// Per IR block: a `done` export is behind every lane entering it.
    exported: Vec<bool>,
    /// Reverse-postorder index per IR block.
    rpo: Vec<usize>,
    /// DXIL block each IR block ends in (guarded stores split blocks).
    tail: Vec<Option<usize>>,
    /// The program writes UAVs: barriers fence them too.
    writes_uavs: bool,
    /// src0 of the current instruction as DPP fetched it.
    src0: Option<V>,
    /// Compute code that reads other lanes: thread ids follow the host
    /// lanes, so lane n is console lane n.
    console_lanes: bool,
    /// Mesh: the thread index in the group (made in the entry block).
    flat: Option<V>,
    /// 64-bit float wave sums made (their two dwords), by the terms' dwords, mask and the
    /// block made in: a section's result asks for each dword on its own.
    sums64: HashMap<(Value, Value, Value, usize), [V; 2]>,
    /// Mesh: IR blocks whose `s_barrier` is left out.
    no_barrier: HashSet<usize>,
    /// IR blocks whose `s_barrier` not every lane is sure to reach (a lane
    /// branch lies between the entry and the block, or the program has a
    /// loop a lane can be cut out of): the barrier there keeps its fences
    /// and does not wait for the group ([`super::group_sync`]).
    fence_only: HashSet<usize>,
    /// A group barrier before every LDS access (a console wave run as two host waves).
    split_lds: bool,
    /// With `split_lds`, LDS accesses in lane branches: per IR block whether every lane runs
    /// it, and whether the host waves meet at its start and before its exit ([`lds_meetings`]).
    lds_meet: Option<(Vec<bool>, Vec<(bool, bool)>)>,
    /// A console wave64 program run as two host waves of 32 that exchange through LDS: the first
    /// of two exchange dwords, whether the group has no upper half (32 threads or fewer), and per
    /// IR block whether every lane runs it (exchanges need both halves there).
    exchange: Option<(u32, bool, Vec<bool>)>,
    /// With `exchange`: nothing is exchanged, each host wave acts as a wave
    /// of its own ([`with_local_waves`]).
    local: bool,
    /// The instruction being lowered may read a lane mask as a number under
    /// `local` (a bit count, a first set bit, `v_mbcnt`).
    local_ok: bool,
    /// With `local`: every mask read and lane read is taken per host wave
    /// ([`with_local_waves_any`]).
    local_any: bool,
    /// With `local` in a group of one console wave: the IR blocks of loops its two host waves
    /// may go round unequally ([`unequal_loop_blocks`]), where a read across lanes is refused.
    unequal_loops: Vec<bool>,
    /// In a group of several console waves whose halves exchange through group barriers (no
    /// pair meetings): the IR blocks every thread of the group runs as often (the census,
    /// [`super::group_uniform`]; all false with an indirect exit); empty otherwise, and with
    /// [`strict_halves`] off.
    group_every: Vec<bool>,
    /// With `exchange`: VGPR values every lane holds alike ([`lane_uniform`]); a first-lane
    /// read of one needs nothing from the other host wave.
    uniform: LaneUniform,
    /// With `exchange`: the wave ORs that only steer a loop over each lane's own bits, which
    /// a host wave takes over its own lanes wherever they stand ([`super::own_bits`]).
    own_bits: super::own_bits::OwnBits,
    /// The console lane (0..63) of this thread, made in the entry block.
    clane: Option<V>,
    /// The first exchange dword of this thread's console wave ([`Self::exchange_pair`]).
    pair: Option<V>,
    /// A console wave64 program running in host waves of 32.
    split_wave: bool,
    /// LDS dword used to assign disjoint runs of console thread IDs to host waves.
    wave_ticket: Option<u32>,
    console_flat: Option<V>,
    /// A partial final group (`USER_DISPATCH_THREADS_X`) whose console waves are two host
    /// waves: the threads past the count stay for the exchange's group barriers, so they
    /// cannot leave at entry; this says which threads the console launched, and memory,
    /// EXEC's ballots and the wave's reductions leave the others out.
    partial_active: Option<V>,
    /// The host waves of a console wave meet on their own ([`with_pair_meetings`]): the first
    /// of the LDS dwords that count each console wave's arrivals, and the dword of this
    /// thread's console wave (made in the entry block).
    pairs: Option<u32>,
    meeting: Option<V>,
    /// With `pairs`: the LDS accesses that need no meeting ([`LdsOrder`]).
    lds_unordered: HashSet<(usize, usize)>,
    /// LDS atomics in loops that get no meeting ([`LdsOrder::looped`]).
    lds_looped: HashSet<(usize, usize)>,
    /// With `pairs`: the console waves of the group, and the first of this console wave's
    /// exchange dwords ([`Self::exchange_dword`], made in the entry block).
    pair_waves: u32,
    pair_base: Option<V>,
    /// With `pairs`, `VICTORY_PAIR_MEETINGS=barrier` ([`super::pair_meetings_barrier`]): the
    /// host waves meet at one group barrier, only where the census shows every thread of the
    /// group arrives alike ([`Self::census`]); no counter, no polling.
    pair_barriers: bool,
    /// With `pair_barriers`: which of the console wave's two exchange buffers the next exchange
    /// writes (0 or 1), the same in every thread of the group and flipped at every meeting
    /// run, loop turns included; its phi at the start of each IR block, and its value at the
    /// block's end.
    parity: Option<V>,
    parity_in: Vec<Option<V>>,
    parity_out: Vec<Option<V>>,
    /// Every wait for the group the translation emits (a meeting, a group barrier of its own,
    /// the title's `s_barrier` with its wait): IR block and kind ([`Self::census`]).
    waits: Vec<(usize, &'static str)>,
    /// Vertex and mesh outputs holding 16-bit values: row, whether two per
    /// dword, and the row packed after it.
    half_outputs: HashMap<u8, (bool, Option<u8>)>,
    /// How lane masks become data.
    mask_data: MaskData,
    /// The instruction being lowered may read lane masks as data.
    mask_ok: bool,
    /// Ballots of masks read as data, by low dword: (low, high).
    ballots: HashMap<Value, (V, V)>,
    /// Masks whose ballot is being built: a mask whose lane bit needs its
    /// own value as a number (an opaque mask keyed by a dword it shares
    /// with another) would otherwise recurse until the stack overflows.
    balloting: HashSet<Value>,
    /// Block writing each value.
    def_block: HashMap<Value, usize>,
    /// IR block being lowered.
    cur_ir: usize,
    /// Whole-wave sections by block and start index.
    sections: HashMap<usize, std::collections::HashMap<usize, super::wave::Section>>,
    /// Values written in a section that code outside it reads.
    section_out: HashSet<Value>,
    /// The program's constant table (the code from the first byte read
    /// through `s_getpc_b64` on): global, first byte, dwords.
    code_table: Option<(V, u32, u32)>,
    /// Loop headers' iteration counters (see [`LOOP_LIMIT`]): the phi by
    /// IR block, and its incoming (value, DXIL block) pairs.
    counters: HashMap<usize, (V, Vec<(V, usize)>)>,
    /// The block a loop stopped by [`LOOP_LIMIT`] leaves the program from.
    abort: Option<usize>,
    /// Per-SSA-value read summary (`USE_*` bits), avoiding repeated full-program scans.
    value_uses: Vec<u8>,
    /// Move-instruction def chains (`src -> dsts`) for [`Self::computed_with`].
    move_defs: HashMap<Value, Vec<Value>>,
    /// First resource use `(site, first_dword)` per descriptor `s_load_dword*` site.
    load_use: HashMap<Site, (Site, u8)>,
    /// Scalar load sites grouped by traced [`Address`] in `res.scalar` order.
    twin_loads: HashMap<AddrKey, Vec<Site>>,
    /// Descriptor load sites referenced by sampler descriptors.
    sampler_loads: HashSet<Site>,
    /// Fast membership set for `res.lane_copied`.
    lane_copied_sites: HashSet<Site>,
    /// Table entries targeted by 1-channel integer image atomics ([`Self::is_counter`]).
    counter_entries: HashSet<(usize, u32)>,
    /// Linked for one pipeline ([`super::link`]): per input and output element, whether it
    /// is left out (empty when not linking).
    drop_in: Vec<bool>,
    drop_out: Vec<bool>,
    /// The paired form ([`with_paired_lanes`]): LDS slot for multi-wave console numbering
    /// (`paired_wave_base_prologue`) and whether that slot aliases title LDS dword 0.
    paired_ticket: Option<(u32, bool)>,
    paired_base: Option<V>,
    /// The paired form ([`with_paired_lanes`]): what the lowering keeps per lane for the other
    /// console lane of this thread, and whether the lane being lowered is the upper one (its
    /// console lane the host lane plus 32).
    twin: Option<Box<LaneState>>,
    upper: bool,
    /// The paired form: whether the last LDS access of the IR block being lowered wrote (none
    /// at its start), for the fences between accesses ([`Self::paired_inst`]).
    lds_last: Option<bool>,
    /// The paired form: scalars each lane has its own of (a waterfall loop's first-lane reads
    /// and what is computed from them), on which no branch takes both lanes of a thread.
    lane_scalars: HashSet<Value>,
}

/// What the lowering keeps per console lane, for the paired form ([`with_paired_lanes`]): each
/// host thread runs two lanes of one console wave, and what a lane runs is lowered once for
/// each with this state exchanged between them ([`Lower::swap_lanes`]): the values (scalar ones
/// too, the same in both), the lane booleans and their joins, the handles of descriptors a lane
/// may have its own of, the phis still to fill.
#[derive(Default)]
struct LaneState {
    vals: HashMap<Value, Val>,
    floats: HashMap<Value, V>,
    bools: HashMap<(usize, Bool), V>,
    lane_bits: HashMap<Value, V>,
    lane_fail: HashMap<Value, Why>,
    mask_phis: HashMap<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    handles: HashMap<(usize, Site, u8, bool, (u32, u32)), V>,
    strides: HashMap<(usize, Site, u8), V>,
    clane: Option<V>,
}

/// Iterations after which a loop is left (per entry into it), unless
/// [`super::loop_limit`] says otherwise. The console runs a loop as long as
/// its data says; data the host has not mirrored yet (a null view reads
/// zeros) can make that four billion iterations, which hangs the host GPU
/// until the driver resets it. A lane that reaches the limit leaves the
/// program as killed (a pixel discards).
// shortcut: a genuine loop of more iterations than this is cut short too.
pub(super) const LOOP_LIMIT: u32 = 1 << 20;

/// Lane masks read as numbers (`s_bcnt1`, `s_ff1`, `v_mbcnt`, scalar
/// compares, bit tests) are ballots of the lanes' booleans, taken where the
/// mask is written: structurisation's `active` masks hold only lanes that
/// reach that block, so the ballot misses none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskData {
    /// Compute: host lane n is console lane n (the program declares the
    /// console's wave size), so ballots are the console's masks bit for bit
    /// and any use is exact.
    Console,
    /// Pixel and vertex programs: ballots over the host's wave, whatever its
    /// size. Only uses that mean the same on any wave are allowed: counts,
    /// the first lane, the count below a lane, equality (the HLSL wave
    /// operations the console compiler expands). Lane numbers stay host
    /// lanes throughout (`v_mbcnt`, `v_readlane` at a computed lane).
    Host,
    /// Mesh programs: their lanes and waves (LDS per console wave) are the
    /// console's but no host wave size can be declared.
    None,
}

/// What a value holding a lane mask read as a number stops with.
pub(super) const LANE_MASK: Why = "a lane mask read as data";
/// A lane test of a constant mask where host lanes are not the console's.
pub(super) const CONSTANT_MASK: Why = "a constant lane mask";
pub(super) const DIVERGENT_MASK_EXCHANGE: Why = "a lane mask exchanged where not every lane runs";
/// A mask with lanes outside EXEC where it is written, read as a number where the lanes that
/// run that block are not all of the wave.
pub(super) const MASK_ELSEWHERE: Why = "a lane mask holding lanes elsewhere read as data";
/// A descriptor joined from the ways into a block, where one of them brings what a heap index
/// cannot stand for (an immediate sampler, say), or comes from later in the program.
pub(super) const CHOSEN: Why = "a descriptor chosen by control flow";


/// The parameters packing 16-bit rows two per dword and where each lays
/// its elements out: (first row, [(dword, register, column, columns)]).
///
/// The console gives every 16-bit element whole dwords. A parameter leads
/// with the first element of its first row, then the first element of its
/// second row. An element that shares a register behind another one (the
/// signature packs a short element into the free columns of an earlier
/// register) is NOT in that row's halves: it follows in the first
/// parameter, in row order, that has whole dwords left.
/// The title's packed pedestrian shaders show both cases: TEXCOORD7 (register 1,
/// columns 2-3, behind the two columns of TEXCOORD0) is exported in dword 3
/// of parameter 0, after TEXCOORD1's two dwords; TEXCOORD6 (register 4,
/// column 3, behind the three columns of TEXCOORD4) in dword 3 of
/// parameter 3, after TEXCOORD5 and TEXCOORD7, while the high half of
/// TEXCOORD4's second dword stays zero.
type PackedLayout = Vec<(u8, Vec<(u8, u8, u8, u8)>)>;

fn packed_layout(elements: &[SigElement], packs: &[(u8, Option<u8>)]) -> PackedLayout {
    let of_row = |r: u8| {
        let mut of: Vec<&SigElement> = elements
            .iter()
            .filter(|e| e.row == Some(u32::from(r)))
            .collect();
        of.sort_by_key(|e| e.col);
        of
    };
    let mut packs = packs.to_vec();
    packs.sort_unstable();
    packs.dedup_by_key(|p| p.0);
    // Per parameter: its first row, the dwords used, the elements.
    let mut layout: Vec<(u8, u8, Vec<(u8, u8, u8, u8)>)> = Vec::new();
    let mut behind = Vec::new();
    for &(a, b) in &packs {
        let mut placed = Vec::new();
        let mut at = 0u8;
        if !of_row(a).is_empty() {
            for r in [Some(a), b].into_iter().flatten() {
                let of = of_row(r);
                let Some((lead, more)) = of.split_first() else {
                    continue;
                };
                placed.push((at, r, lead.col, lead.cols));
                at += lead.cols.div_ceil(2);
                behind.extend(more.iter().map(|e| (r, e.col, e.cols)));
            }
        }
        layout.push((a, at, placed));
    }
    behind.sort_unstable();
    for (r, col, cols) in behind {
        let need = cols.div_ceil(2);
        if let Some(p) = layout.iter_mut().find(|p| p.1 + need <= 4) {
            p.2.push((p.1, r, col, cols));
            p.1 += need;
        }
    }
    layout.into_iter().map(|(a, _, of)| (a, of)).collect()
}

/// Where half `h` (dword h / 2, the high half when odd) of the parameter
/// whose first 16-bit row is `a` comes from: a register and column of
/// `elements`, none for padding ([`packed_layout`]; `packs` lists every
/// parameter packing two 16-bit rows per dword).
fn packed_half(
    elements: &[SigElement],
    packs: &[(u8, Option<u8>)],
    a: u8,
    h: u8,
) -> Option<(u8, u8)> {
    let layout = packed_layout(elements, packs);
    let (_, of) = layout.iter().find(|p| p.0 == a)?;
    of.iter().find_map(|&(dword, row, col, cols)| {
        let k = h.checked_sub(2 * dword)?;
        (k < cols).then_some((row, col + k))
    })
}

/// The pixel inputs packing two 16-bit rows per dword, as (first row,
/// second row) ([`packed_layout`]).
fn input_packs(io: &StageIo, inputs: &[SigElement]) -> Vec<(u8, Option<u8>)> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return Vec::new();
    };
    let partners = half_input_partners(io, inputs);
    entries
        .iter()
        .filter(|i| i.fp16 && i.pack2)
        .map(|i| {
            let b = if i.row2 != i.row {
                Some(i.row2)
            } else {
                partners.get(&i.row).copied()
            };
            (i.row, b)
        })
        .collect()
}

/// Vertex or mesh outputs of 16-bit values (see [`Lower::half_outputs`]):
/// a packed row's partner is the next 16-bit row of the signature that no
/// output entry names, taken in row order.
fn half_outputs(io: &StageIo, outputs: &[SigElement]) -> HashMap<u8, (bool, Option<u8>)> {
    let entries = match io {
        StageIo::Vs { outputs, .. } => outputs,
        StageIo::Ms(ms) => &ms.outputs,
        _ => return HashMap::default(),
    };
    let per_vertex = || entries.iter().filter(|o| o.param & 0x80 == 0);
    let mut free: Vec<u8> = outputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !per_vertex().any(|o| o.row == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut halves: Vec<_> = per_vertex().filter(|o| o.fp16).collect();
    halves.sort_by_key(|o| o.row);
    halves
        .into_iter()
        .map(|o| {
            let b = o
                .pack2
                .then(|| free.iter().position(|&r| r > o.row))
                .flatten();
            (o.row, (o.pack2, b.map(|i| free.remove(i))))
        })
        .collect()
}

/// Pixel inputs packing two 16-bit rows per dword whose second row the
/// metadata leaves out (`row2` = `row`): as for outputs
/// ([`half_outputs`]), the next 16-bit row of the signature that no input
/// entry names, taken in row order (rows the metadata does give are taken
/// first).
fn half_input_partners(io: &StageIo, inputs: &[SigElement]) -> HashMap<u8, u8> {
    let StageIo::Ps {
        inputs: entries, ..
    } = io
    else {
        return HashMap::default();
    };
    let packed = || entries.iter().filter(|i| i.fp16 && i.pack2);
    let mut free: Vec<u8> = inputs
        .iter()
        .filter(|e| e.half && e.kind == 0)
        .filter_map(|e| u8::try_from(e.row?).ok())
        .filter(|&r| !entries.iter().any(|i| i.row == r))
        .filter(|&r| !packed().any(|i| i.row2 != i.row && i.row2 == r))
        .collect();
    free.sort_unstable();
    free.dedup();
    let mut missing: Vec<_> = packed().filter(|i| i.row2 == i.row).collect();
    missing.sort_by_key(|i| i.row);
    let mut partners = HashMap::default();
    for i in missing {
        if let Some(k) = free.iter().position(|&r| r > i.row) {
            partners.insert(i.row, free.remove(k));
        }
    }
    partners
}

/// The title's barrier retains its memory fences even when group sync
/// would wait for a host wave that never visits it. Explicit overrides
/// keep their old meanings; automatic mode is a targeted compatibility
/// workaround for narrow-wave hosts and is restricted to single-console-wave
/// groups (`group_threads <= console_wave`), so multi-console-wave groups
/// never lose cross-wave synchronization.
fn barrier_mode(
    setting: u8,
    host_wave: u32,
    console_wave: u32,
    group_threads: Option<u32>,
    divergent: bool,
    writes_uavs: bool,
) -> u32 {
    let single_console_wave = group_threads.is_some_and(|t| t <= console_wave);
    let waits = match setting {
        0 => false,
        1 => !divergent,
        2 => true,
        _ => !(host_wave != 0 && host_wave < console_wave && single_console_wave && divergent),
    };
    8 | if writes_uavs { 2 } else { 0 } | u32::from(waits)
}

fn unsupported(offset: usize, what: Why) -> Stop {
    Stop::Fail(ShaderError::Unsupported { offset, what })
}

/// Make the console flat ID before the program or any dispatch guard can leave lanes inactive.
/// Each full wave takes a disjoint run of IDs, even if the host tiles its threads across rows.
/// The one partial wave uses the final run regardless of when it arrives at the counter.
#[cfg(test)]
pub(super) fn wave_ticket_prologue(s: &mut Shader, slot: u32, wave: u32) -> V {
    wave_ticket_prologue_with(s, slot, wave, None)
}

fn wave_ticket_prologue_with(
    s: &mut Shader,
    slot: u32,
    wave: u32,
    pair_counters: Option<(u32, u32)>,
) -> V {
    let (entry, i32t) = (s.entry, s.t.i32);
    let init = s.m.new_block();
    let meet = s.m.new_block();
    let take = s.m.new_block();
    let joined = s.m.new_block();
    let lds = s.lds();
    let index = s.m.i32(slot);
    let ptr = s.m.element(entry, lds, index);
    let flat = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
    let zero = s.m.i32(0);
    if let Some((first, waves)) = pair_counters {
        // Zero each console wave's meeting counter before the prologue's barrier.
        let last = s.m.i32(waves - 1);
        let past = s.m.cmp(entry, pred::IUGT, flat, last);
        let n = s.m.select(entry, past, last, flat);
        let first = s.m.i32(first);
        let at = s.m.bin(entry, Bin::Add, first, n);
        let cptr = s.m.element(entry, lds, at);
        s.m.store(entry, cptr, zero);
    }
    let init_counter = s.m.cmp(entry, pred::EQ, flat, zero);
    s.m.terminate(entry, Term::CondBr(init_counter, init, meet));
    s.m.store(init, ptr, zero);
    s.m.terminate(init, Term::Br(meet));

    let sync = s.m.i32(1 | 8);
    s.op(meet, "barrier", Attr::NoDuplicate, s.t.void, 80, &[sync]);
    let first = s.op(meet, "waveIsFirstLane", Attr::NoUnwind, s.t.i1, 110, &[]);
    let threads = s.threads.expect("compute").iter().product::<u32>();
    let width = s.m.i32(wave);
    let takes = if threads.is_multiple_of(wave) {
        first
    } else {
        let on = s.m.bool(true);
        let live = s.op(meet, "waveAllOp", Attr::NoUnwind, i32t, 135, &[on]);
        let full = s.m.cmp(meet, pred::EQ, live, width);
        s.m.bin(meet, Bin::And, first, full)
    };
    s.m.terminate(meet, Term::CondBr(takes, take, joined));
    let old = s.m.atomic(take, Rmw::Add, ptr, width);
    s.m.terminate(take, Term::Br(joined));

    let last = s.m.i32(threads - threads % wave);
    let ticket = s.m.phi(joined, i32t);
    s.m.set_phi(ticket, vec![(last, meet), (old, take)]);
    let base = s.op(joined, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[ticket]);
    let lane = s.op(joined, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
    s.flags |= flags::WAVE_OPS;
    s.entry = joined;
    s.m.bin(joined, Bin::Add, base, lane)
}

/// Paired-lane multi-wave prologue: numbers each 32-lane host wave in steps of 64 console
/// threads (`0, 64, 128, ...`) using an LDS counter at `slot`. When `reuse_title_lds` is set
/// (program uses the full 32 KiB LDS), inserts a second group barrier so every wave has taken
/// its base before the program touches LDS dword 0.
fn paired_wave_base_prologue(s: &mut Shader, slot: u32, reuse_title_lds: bool) -> V {
    let (e, i32t) = (s.entry, s.t.i32);
    let lds = s.lds();
    let k = s.m.i32(slot);
    let zero = s.m.i32(0);
    let ptr = s.m.element(e, lds, k);
    s.m.store(e, ptr, zero);
    let sync = s.m.i32(meeting_mode());
    let void = s.t.void;
    s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[sync]);
    let lane = s.op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
    let first = s.m.cmp(e, pred::EQ, lane, zero);
    let step = s.m.i32(64);
    let add = s.m.select(e, first, step, zero);
    let ptr = s.m.element(e, lds, k);
    let old = s.m.atomic(e, Rmw::Add, ptr, add);
    let base = s.op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[old]);
    s.flags |= flags::WAVE_OPS;
    if reuse_title_lds {
        s.op(e, "barrier", Attr::NoDuplicate, void, 80, &[sync]);
    }
    base
}

/// Whether a pixel program runs its depth and stencil tests before the
/// shader on the console (`DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER`, bit 12:
/// HLSL `[earlydepthstencil]`), so the host is told too (ShaderFlags
/// ForceEarlyDepthStencil). Not for a program that exports depth, stencil
/// or coverage (bits 0-2 and 8, or such an output), which cannot test
/// before it runs. (myokex c3723f3.)
/// `VICTORY_EARLY_DEPTH=0`: never declared, as before.
#[cfg(test)]
pub(super) fn early_depth(io: &StageIo, outputs: &[SigElement]) -> bool {
    const DEPTH_BEFORE_SHADER: u32 = 1 << 12;
    const EXPORTS: u32 = 0b111 | 1 << 8;
    let StageIo::Ps {
        db_shader_control, ..
    } = io
    else {
        return false;
    };
    // SV_Depth, SV_DepthLessEqual, SV_DepthGreaterEqual, SV_Coverage,
    // SV_StencilRef.
    db_shader_control & DEPTH_BEFORE_SHADER != 0
        && db_shader_control & EXPORTS == 0
        && !outputs
            .iter()
            .any(|o| matches!(o.kind, 14 | 17 | 18 | 19 | 20))
}

/// Where a program's constant table starts in its code: where its
/// instructions end, unless a load at a fixed offset reads below that (then
/// at `lowest`, the lowest offset any load or descriptor names). The
/// program's constants follow its instructions, and a load at a computed
/// offset reads them, not instruction bytes.
fn code_table_start(
    p: &crate::ir::Program,
    addresses: &[&crate::resource::Address],
    lowest: u32,
) -> u32 {
    let code_end = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .map(|i| i.machine.offset + 4 * i.machine.words.len())
        .max()
        .unwrap_or(0) as u32;
    let fixed_below = addresses
        .iter()
        .any(|a| a.dynamic.is_none() && a.offset < code_end);
    if fixed_below {
        lowest
    } else {
        lowest.max(code_end & !3)
    }
}

/// The DXIL interpolation mode of a kind of barycentrics (none for the
/// pull model).
fn interp_mode(kind: Barycentric) -> Option<u8> {
    Some(match kind {
        Barycentric::PerspectiveCenter => 2,
        Barycentric::PerspectiveCentroid => 3,
        Barycentric::PerspectiveSample => 6,
        Barycentric::LinearCenter => 4,
        Barycentric::LinearCentroid => 5,
        Barycentric::LinearSample => 7,
        Barycentric::PerspectivePullModel => return None,
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod f16_nearest_bits_tests;
