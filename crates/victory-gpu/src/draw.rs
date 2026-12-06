//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use victory_shader::resource::RootIndexedView;
use victory_shader::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Shader interface metadata shared by every pipeline variant and draw.
pub(crate) struct TablePlan {
    groups: Vec<TableGroup>,
    // Direct entries can interleave slots. Preserve their declaration order
    // when recording resource reads, writes, and transitions.
    direct: Vec<(usize, usize)>,
}

struct TableGroup {
    slot: u8,
    has_cbv: bool,
    has_uav: bool,
    max_dword: u32,
    entries: Vec<UsedResource>,
    indexed: Vec<RootIndexedView>,
    // Descriptor number -> first declaration, matching the bind-time search.
    by_descriptor: Vec<(u32, usize)>,
}

impl TablePlan {
    pub(crate) fn new(used: &[UsedResource], indexed: &[RootIndexedView]) -> Self {
        let mut slots: Vec<_> = used
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let mut groups: Vec<_> = slots
            .iter()
            .map(|&slot| TableGroup {
                slot,
                has_cbv: false,
                has_uav: false,
                max_dword: 0,
                entries: Vec::new(),
                by_descriptor: Vec::new(),
                indexed: indexed.iter().filter(|v| v.table_slot == slot).copied().collect(),
            })
            .collect();
        let mut direct = Vec::new();
        for &u in used.iter().filter(|u| u.root == RootType::Table) {
            let i = slots
                .binary_search(&u.slot)
                .expect("table slot collected from these declarations");
            let group = &mut groups[i];
            group.has_cbv |= u.kind == ResourceType::Cbv;
            group.has_uav |= u.kind == ResourceType::Uav;
            group.max_dword = group.max_dword.max(u.table_offset_dwords);
            direct.push((i, group.entries.len()));
            group
                .by_descriptor
                .push((u.table_offset_dwords / 8, group.entries.len()));
            group.entries.push(u);
        }
        for group in &mut groups {
            group.by_descriptor.sort_unstable();
            group.by_descriptor.dedup_by_key(|item| item.0);
        }
        Self { groups, direct }
    }
}

impl TableGroup {
    fn entry(&self, descriptor: u32) -> Option<&UsedResource> {
        let i = self
            .by_descriptor
            .binary_search_by_key(&descriptor, |item| item.0)
            .ok()?;
        Some(&self.entries[self.by_descriptor[i].1])
    }

    /// Same lookup as `entry` when descriptors are visited in increasing order.
    fn entry_in_order(&self, remaining: &mut &[(u32, usize)], descriptor: u32) -> Option<&UsedResource> {
        while let Some((&(next, _), rest)) = remaining.split_first()
            && next < descriptor
        {
            *remaining = rest;
        }
        let &(next, index) = remaining.first()?;
        (next == descriptor).then(|| &self.entries[index])
    }

    fn needs_snapshot(&self, heap: &crate::descriptor::Heap, host_count: u32, table: u64) -> bool {
        let index_at = |dword: u32| {
            table
                .checked_add(u64::from(dword) * 4)
                .and_then(|end| heap.index(end))
        };
        match index_at(self.max_dword) {
            Some(i) => i >= host_count,
            None => self
                .entries
                .iter()
                .any(|u| index_at(u.table_offset_dwords).is_some_and(|i| i >= host_count)),
        }
    }
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address.
    View(u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// Host states of a depth target, and of a texture shaders read.
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

thread_local! {
    /// While a draw is prepared (`State::bind`, then its targets' states):
    /// the depth target the draw only tests (0: none, or one it writes),
    /// and whether a view its shaders read is of that same texture.
    static TESTED_DEPTH: std::cell::Cell<(usize, bool)> =
        const { std::cell::Cell::new((0, false)) };
    /// While a stage's tables are walked (`State::tables`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// While `State::early_textures` runs the texture pass: the
    /// milliseconds and the bytes that run may take, in place of the
    /// pass's own per frame.
    static PASS_BUDGET: std::cell::Cell<Option<(u64, u64, bool)>> = const { std::cell::Cell::new(None) };
}

/// The milliseconds of every frame the pass that uploads textures picked
/// by index takes before a shader that picks by index has asked for it
/// (`VICTORY_EARLY_TEXTURES_MS`, 12; 0: never, as before), and the
/// milliseconds it may take just before a draw of the title's decoration
/// bake (`VICTORY_BAKE_TEXTURES_MS`, 1500; 0: nothing special).
///
/// The pass ran only from the first world frame on, where it met some
/// 24,000 slots at once and needed 60-80 frames for them. The title bakes
/// its characters' skin and decorations into textures of its own while it
/// loads, 159-1,165 frames before that (runs 156-174), with a pixel shader
/// that picks its sources by index: whatever was not on the card then was
/// baked as nothing, once, for the run. On the console a texture is there
/// when its bytes are.
fn early_budgets() -> (u64, u64) {
    static MS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        let ms = |name: &str, default: u64| {
            std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(default)
        };
        (ms("VICTORY_EARLY_TEXTURES_MS", 12), ms("VICTORY_BAKE_TEXTURES_MS", 1500))
    })
}

/// Whether a draw of the title's bake finds the textures it picks by index
/// as title memory has them at that moment (`VICTORY_BAKE_EXACT=0`: as the
/// pass leaves them, as before). The pass looks at a slot whose memory was
/// written or mapped a frame or two later, by when the rest of it has
/// landed, and at one uploaded whole a few frames later again, for a title
/// that fills memory unnoticed: a bake in between took the bytes from before
/// (another texture's), and what it bakes stays: coloured specks all over
/// the waitress's face for the whole diner scene (run n01), none in other
/// runs. So the pass ahead of a bake takes those slots too, and its uploads
/// wait for title memory that is being remapped (`crate::texture` `BAKING`).
fn bake_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_EXACT").is_none_or(|v| v != "0"))
}

/// Whether a texture found changed with nothing to tell of it is looked at
/// again in the next frame (`VICTORY_RECHECK_SOON=0`: after four, as
/// before).
fn recheck_soon() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_SOON").is_none_or(|v| v != "0"))
}

/// Frames ahead the pass before a bake takes slots from that are due only
/// then ([`bake_exact`]): those of notices (1 and 2), and the first looks
/// again ([`RECHECK_FRAMES`]), these at the frame's first bake alone (a
/// look reads 48 KiB, and a frame bakes up to sixteen times).
const BAKE_AHEAD: [u64; 2] = [12, 2];

/// What [`crate::descriptor::host::HostHeap::texture_news`] said when the
/// pass before a bake last served all there was, plus one (0: it did not):
/// until something is new, the next bakes of the frame need no pass.
static BAKE_SERVED: AtomicU64 = AtomicU64::new(0);

/// Free-threaded wrapper around a reusable upload-only [`HostList`] protected
/// by [`BAKE_UPLOAD`]. D3D12 command allocators, lists, and retained COM
/// resources are free-threaded when externally synchronized.
struct BakeList(HostList);
// SAFETY: accessed exclusively under `BAKE_UPLOAD`'s mutex.
unsafe impl Send for BakeList {}

/// Serializes synchronous one-shot ped/decoration bake uploads across
/// concurrent `VICTORY_THIN=1` recording threads and owns the reusable
/// upload-only host command list.
static BAKE_UPLOAD: std::sync::Mutex<Option<BakeList>> = std::sync::Mutex::new(None);

/// Pending descriptor publications for a synchronous bake upload pass: slots
/// stay on `neutral()` (or their previous compatible view) until the dedicated
/// upload list has finished executing on the host GPU.
struct BakeSync {
    publish: Vec<(u32, u64, u64)>,
    keep: Vec<std::sync::Arc<crate::resource::HostTexture>>,
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 7] = [
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    "fa455c8a3c32577b",
    "d126bcae5d5d8d26",
    "fcee612943c008e0",
];

/// Geometry stages shared by every ped texture compositor / decoration bake
/// permutation (`vertex 089d6271be6650ef` fullscreen-triangle ped baker and
/// `mesh d4111a6e6ea49d91` decoration projection mesh), catching pixel-shader
/// permutations beyond `BAKE_PIXEL_SHADERS`.
const BAKE_GEOMETRY_SHADERS: [&str; 2] = ["089d6271be6650ef", "d4111a6e6ea49d91"];

/// Maximum staging bytes accumulated on `bake_list` before flushing synchronously
/// and immediately recycling its staging slices back into one 64 MiB pool block.
const BAKE_CHUNK_BYTES: u64 = 48 << 20;

fn flush_bake_chunk(
    gpu: &crate::host::Host,
    bake_list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    sync: &mut BakeSync,
) {
    if bake_list.has_recorded_work() {
        bake_list.close();
        gpu.execute_sync_internal(bake_list);
        crate::pool::with_completed_staging_drop(|| bake_list.reset());
    } else if !sync.publish.is_empty() {
        crate::host::settle_for_fence();
    }
    for (index, handle, key) in sync.publish.drain(..) {
        let _ = host.publish_uploaded_slot(index, handle, key);
    }
    host.texture_views_remade();
    host.texture_slots_flip();
    sync.keep.clear();
}

/// Counts of [`State::bring_bake_sources`] since the start: bakes, sources
/// examined, already current, slot showed another view, no host copy, host
/// written textures published, sources whose memory is not mapped, host
/// copies that held other bytes, uploads that could not be made.
const BAKE_SOURCE_COUNTS: usize = 9;
static BAKE_SOURCES: [AtomicU64; BAKE_SOURCE_COUNTS] = [const { AtomicU64::new(0) }; BAKE_SOURCE_COUNTS];

/// Says why a bake's source could not be brought up to date (the first
/// 64 times): the bake reads it as it stands.
fn bake_source_failed(index: u32, view: &View, why: &str) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 64 {
        let text: String = format!("{view:?}").chars().take(200).collect();
        tracing::warn!(slot = index, frame = crate::frame::current(), "a decoration bake's source was not brought up to date: {why}; {text}");
    }
}

/// Adds one bake's counts to [`BAKE_SOURCES`] and says them: every bake
/// that found a source not up to date (the first 256), and the totals at
/// bakes 1, 2, 4, 8 ...
fn note_bake_sources(frame: u64, n: [u64; BAKE_SOURCE_COUNTS]) {
    static SAID: AtomicU64 = AtomicU64::new(0);
    let all: Vec<u64> = BAKE_SOURCES
        .iter()
        .zip(n)
        .map(|(total, one)| total.fetch_add(one, Ordering::Relaxed) + one)
        .collect();
    let stale = n[3] + n[4] + n[7] + n[5];
    if stale > 0 && SAID.fetch_add(1, Ordering::Relaxed) < 256 {
        tracing::info!(
            frame,
            sources = n[1],
            current = n[2],
            showed_another_view = n[3],
            no_host_copy = n[4],
            other_bytes = n[7],
            host_written_published = n[5],
            not_mapped = n[6],
            failed = n[8],
            "a decoration bake's sources were not what title memory holds: brought up to date before the bake (VICTORY_BAKE_SOURCES=0: not)"
        );
    }
    if all[0].is_power_of_two() {
        tracing::info!(
            bakes = all[0],
            sources = all[1],
            current = all[2],
            showed_another_view = all[3],
            no_host_copy = all[4],
            other_bytes = all[7],
            host_written_published = all[5],
            not_mapped = all[6],
            failed = all[8],
            "decoration bakes' sources, since the start"
        );
    }
}

/// A title texture's width and height.
fn target_size(t: usize) -> Option<(u64, u32)> {
    crate::resource::texture_kind(t as This).map(|(w, h, _)| (w, h))
}

/// Since the start: early runs of the texture pass, and those of them
/// made for a bake draw.
pub(crate) static EARLY_TEXTURE_PASSES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Whether a buffer range a shader names through an unordered access view
/// is given to shaders as written (snapshot before the submission, compare
/// and write back after) only if that shader's code can store to buffers.
/// The title binds buffers its shaders only read through such views, and
/// every range declared costs a snapshot and a compare of its bytes: 3.97
/// GB a frame in 31 submissions, 0.49 s of snapshots and 0.28 s of
/// comparing (run 28). On by default; `VICTORY_WRITE_SKIP=0` declares
/// every such range, as before.
fn write_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WRITE_SKIP").is_none_or(|v| v != "0"))
}

/// A run of indirect records clamped in one pass ([`windows`]): the host
/// copy they came from (its number), their kind and stride, the offset of
/// the first in that copy, how many, and the list's scratch buffer that
/// holds them clamped, record `i` at `i * step`.
#[derive(Clone)]
struct Window {
    copy: u64,
    kind: u32,
    stride: u32,
    /// How far apart the records are in the copy, and in the scratch
    /// buffer: what the title walks them by ([`windows`]).
    step: u32,
    base: u64,
    records: u32,
    scratch: ID3D12Resource,
}

/// The most records clamped in one pass ([`windows`]).
const WINDOW_MOST: u64 = 64;

/// Whether indirect draws that read record after record of one argument
/// buffer are clamped a window at a time (`VICTORY_INDIRECT_WINDOW=1`; off
/// by default).
///
/// The title issues its mesh draws one record per call, each from the next
/// slot of the same argument buffer: 3,460 a frame in gameplay, and before
/// each our clamp ran as a compute dispatch of its own between two waits,
/// so the card went from drawing to compute and back for every record. In
/// the timing run of the lit scene (run 79) a shadow draw of next to
/// nothing cost 14-16 microseconds, 4,126 records a frame.
///
/// With the switch, when a draw asks for a record a short step after the
/// one drawn before, the clamp takes that record and the ones that step
/// apart after it (16, then twice as many each time, [`WINDOW_MOST`] at
/// most, never past the buffer) into
/// the list's scratch buffer in one pass, and the draws that follow read
/// their record there with no pass of ours and no barrier (the scratch
/// buffer stays readable as arguments until the next clamp), until one of
/// these: a compute
/// dispatch, a direct draw, an indirect call with a count buffer or more
/// than one record, a draw whose shaders can store to buffers, a record
/// outside the window, another host list.
///
/// The step is the one the title is seen to take, not the stride its
/// command signature names: it draws one record a call, for which the
/// stride means nothing, and the title names 12 bytes (the three
/// words of a mesh dispatch) for records it keeps 32 bytes apart (2,173 of
/// a frame's 3,349 mesh records in run 87's listed frame; 283 are 16
/// apart, which ends a window). Walked by the named stride the window
/// never opened: run 87, with the switch, still clamped 5,068 records a
/// frame one at a time.
///
/// What it costs the guard against garbage records: nothing against a
/// hang (every record is bounded as before and charged to the list's
/// budget as before), but the budget is charged when a window is clamped,
/// so also for records of the window's tail that are never drawn. Those
/// hold garbage in this title (slots of all ones: run 93 spent lists'
/// budgets on them and emptied the draws after), so in a window a record
/// that asks for more than can run is left empty and charges nothing
/// (`crate::indirect::bound_ahead`); a tail record that looks real is
/// charged what it asks, a few thousand of 2^27. And arguments the title's CPU side changes are seen as
/// before, at the next submission.
fn windows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_WINDOW").is_some_and(|v| v == "1"))
}

/// Whether indirect executions of one record are clamped in batches
/// (`crate::indirect::batch`; `VICTORY_INDIRECT_BATCH=0`: each on its own,
/// or in windows ([`windows`])).
///
/// A frame of gameplay has 4,809 indirect executions (a capture: 3,523 mesh
/// draws, 948 dispatches, 338 draws), and with the windows still 2,355
/// clamps: each a dispatch between two full waits, with the scratch buffer
/// moved twice. The replayed frame's 84.6 ms are 75.3 ms with the clamps in
/// 133 passes, and 77.7 ms in the 980 of this.
///
/// A batch is opened by the first execution after a point where arguments
/// may have changed, and all executions up to the next such point read
/// theirs from it, each exactly the record it asks for (windows guess which
/// are next, and clamp what they do not know). Arguments in buffers change
/// by dispatches and by draws whose shaders store to buffers; those end the
/// batch, so the record an execution reads is clamped after all that was
/// recorded before it, and the pass waits for all of it, exactly as the
/// clamp of its own did. Between two executions of a batch is no wait of
/// ours: there is nothing between them to wait for but draws that store to
/// no buffer.
///
/// `VICTORY_INDIRECT_BATCH=2`: a dispatch does not end the batch before the
/// title waits for it (a barrier, or a pipeline sync) or draws: what a
/// dispatch writes is not there for a later command without a wait, and
/// dispatches the title runs side by side (its tile classes, up to 92 at a
/// time) are not held up by waits of ours. Off: whether the title has ways
/// to wait that do not pass through its lists' methods is not known.
pub(crate) fn batches() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_INDIRECT_BATCH").as_deref() {
        Ok("0") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// The records clamped by the pass opened last ([`batches`]).
struct Batch {
    table: crate::indirect::batch::Table,
    scratch: ID3D12Resource,
    /// Dispatches since, which may have written arguments
    /// (`VICTORY_INDIRECT_BATCH=2`).
    wrote: bool,
}

/// The host copies arguments were read from last: what a batch opens with,
/// as the executions after the first may read theirs from another one.
static ARGUMENT_COPIES: std::sync::Mutex<Vec<std::sync::Weak<crate::shadow::Shadow>>> = std::sync::Mutex::new(Vec::new());

/// [`ARGUMENT_COPIES`] that live, and `first` put in front of them.
fn argument_copies(first: &std::sync::Arc<crate::shadow::Shadow>) -> Vec<(u64, ID3D12Resource)> {
    let mut copies = ARGUMENT_COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let live: Vec<_> = copies.iter().filter_map(std::sync::Weak::upgrade).filter(|s| s.id() != first.id()).collect();
    *copies = std::iter::once(first)
        .chain(&live)
        .take(crate::indirect::batch::SOURCES)
        .map(std::sync::Arc::downgrade)
        .collect();
    live.iter().map(|s| (s.id(), s.buffer.clone())).collect()
}

#[path = "draw/root_state.rs"]
mod root_state;

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// Cached answer of `bake_targets(self.depth, &self.targets, target_size)`,
    /// invalidated whenever `targets` or `depth` changes (`VICTORY_HEAP_SWEEP_FAST=1`).
    bake_targets_cache: std::cell::Cell<Option<bool>>,
    /// The host state the bound depth view needs ([`depth_state`]).
    depth_state: u32,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The bound targets' formats, samples, topology type and whether
    /// rectangles are drawn: what precompiled (`0x1c8`) and target-variant
    /// pipelines are matched or made for (`crate::pipeline::host_pipeline_for`).
    formats: crate::pipeline::Formats,
    /// The last answer of [`State::host`]: pipeline, formats, host pipeline,
    /// and whether any stage matches [`bake_shader`] (`VICTORY_BIND_FAST=1`).
    host_cache: std::cell::Cell<Option<(usize, crate::pipeline::Formats, usize, bool)>>,
    /// The render target views and the depth view the host list has, once
    /// it has any ([`State::set_targets`]): per view the host texture (0:
    /// a null view) and what its descriptor says.
    host_targets: Option<(Vec<TargetKey>, Option<TargetKey>)>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The indirect records clamped last, if later draws may still read
    /// them ([`windows`]).
    window: Option<Window>,
    /// The records clamped in a batch, if later executions may still read
    /// them ([`batches`]).
    batch: Option<Batch>,
    /// The user data bound last, of the last stage that has some (for the
    /// report of a removed device, `crate::host::indirects`).
    #[cfg(feature = "diagnostics")]
    user: Vec<u32>,
    /// The tables the last bind made afresh for a program the stand-in for
    /// the indirect light follows (`crate::ambient`): root parameter, bytes
    /// into the view heap.
    ambient_tables: Vec<(u8, u32)>,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// (`VICTORY_THIN_ROOT_STATE`) The root arguments the host list holds.
    host_root_cache: root_state::Cache,
    host_heaps: [usize; 2],
    host_heaps_set: bool,
    /// Tables made afresh in this list: (table, slot count, contents) ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ first
    /// dynamic slot.
    fresh_tables: crate::fast::Map<(u64, u32, u64), FreshTable>,
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// (`VICTORY_SUBMIT_FAST`) Local bump-allocated dynamic slot slab:
    /// `(title_heap_ptr, next_slot, remaining)` carved in 128-slot chunks to
    /// cut global `HostHeap::dynamic` mutex acquisitions by ~15x.
    dynamic_slab: (usize, u32, u32),
    /// Root SRVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none) ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_srv_slots: crate::fast::Map<(usize, u64), RootSlot>,
    /// Root UAVs bound as one-view tables in this list, likewise.
    root_uav_slots: crate::fast::Map<(usize, u64), RootSlot>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// This recording, for [`crate::descriptor::host::HostHeap::make_listed`]
    /// (0: it has none yet).
    recording: u64,
    /// The views (their records in the title's heap) this list's draws
    /// were made to read as shader resources, with nothing left to do for
    /// another read ([`readable`] said so), and the list's count of what
    /// can change that when they were noted (`HostList::reads_epoch`).
    /// `VICTORY_READ_ONCE=0`: every time, as before.
    read_done: std::cell::RefCell<((u64, u64), crate::fast::Map<[u32; 3], usize>)>,
    /// (`VICTORY_TABLE_MEMO`) Table entries made readable in this list, by
    /// what they are: the epoch the list had after it, whether it read the
    /// tested depth target, what host copy it saw, and the global texture epoch
    /// at validation time ([`State::entry_begin`]).
    entry_memo: crate::fast::Map<EntryKey, (u64, bool, Seen, u64)>,
    /// (`VICTORY_TABLE_MEMO`) Root views brought up to date in this list:
    /// (address, kind) -> (epoch after, host address).
    view_memo: crate::fast::Map<(u64, u8), (u64, Option<u64>)>,
    /// (`VICTORY_LIST_HOLD`) Scratch buffer for host resources held once per
    /// list instead of per dynamic slot.
    hold_keep: Vec<ID3D12Resource>,
    /// (`VICTORY_SUBMIT_FAST`) Reusable per-table scratch buffers for batched
    /// `make_listed_batch` descriptor copies.
    words_scratch: Vec<[u32; 3]>,
    listed_scratch: Vec<crate::descriptor::host::BatchSlot>,
    /// Times the title changed what the next draw or dispatch binds:
    /// root constants ([`CONSTANTS`]) and the rest ([`OTHERS`]), for
    /// `crate::indirect::merge`.
    rebinds: [u64; 2],
    /// (`VICTORY_BIND_FAST=1`) Per-bind-point (graphics `[0]`, compute `[1]`)
    /// shadow of live D3D12 root arguments and fast-path guest bindings.
    bound_roots: [BoundRootArgs; 2],
    /// (`VICTORY_BIND_FAST=1`) Resolved host `ID3D12DescriptorHeap` raw pointers
    /// currently bound via `SetDescriptorHeaps` (`[view, sampler]`).
    host_heap_raws: [usize; 2],
    /// (`VICTORY_BIND_FAST=1`) Host descriptor heap raw pointers already passed
    /// to `list.keep(&h)` in this recording.
    kept_heaps: [usize; 4],
    kept_heaps_len: u8,
    /// (`VICTORY_BIND_FAST=1`) Host PSO raw pointers already passed to
    /// `list.bind_pipeline` in this recording (avoids `list.deferred()` lock).
    bound_psos: crate::fast::Set<usize>,
    /// (`VICTORY_BIND_FAST=1`) Shadow of host IA vertex/index buffers currently
    /// bound on `list.list`.
    bound_ia: BoundIaState,
    /// (`VICTORY_BIND_FAST=1`) Shadow of host dynamic topology/RS/OM state.
    host_dyn: HostDynamicShadow,
    /// (`VICTORY_BIND_FAST=1`) Monotonic per-recording counter incremented on
    /// title-memory writes (`buffer_copy`, `copy_memory`), `reset`, `replay`,
    /// or `tables_done`. Does not bump on texture state transitions.
    buffer_epoch: u64,
    /// Last ordered title write observed by the buffer binding caches.
    title_write_epoch: u64,
    /// (`VICTORY_BIND_FAST=1`) Counter incremented on every compute dispatch so
    /// graphics UAV write caching knows whether `constant_producers` could have
    /// gained a producer since the last write.
    dispatch_seq: u64,
    /// (`VICTORY_BIND_FAST=1`) Cached `(heap_ptr, gpu_va)` for `heap_buffers`,
    /// `heap_strides`, `heap_addresses` after `first_use` ran in this recording.
    heap_aux_cache: [(usize, u64); 3],
    /// (`VICTORY_BIND_FAST=1`) Per-list cache of resolved & refreshed root CBVs
    /// and direct root SRVs: `(guest_addr, is_srv) -> (buf_ep, copies_ep, copies_inv, gpu)`.
    root_cbv_cache: crate::fast::Map<(u64, bool), (u64, u64, u64, u64)>,
    /// (`VICTORY_BIND_FAST=1`) Per-list cache of `USER_VIEW_BIAS`:
    /// `guest_addr -> (copies_ep, copies_inv, bias)`.
    view_bias_cache: crate::fast::Map<u64, (u64, u64, u32)>,
    /// (`VICTORY_BIND_FAST=1`) Per-list fast table for root SRV one-view tables.
    root_srv_fast: crate::fast::Map<(usize, u64), RootTableFast>,
    /// (`VICTORY_BIND_FAST=1`) Per-list fast table for root UAV one-view tables.
    root_uav_fast: crate::fast::Map<(usize, u64), RootTableFast>,
    /// (`VICTORY_BIND_FAST=1`) Per-list cache of resolved & refreshed VB/IB ranges:
    /// `(guest_addr, guest_size) -> (buf_ep, copies_ep, copies_inv, gpu_va, clamped_size)`.
    vb_ib_cache: crate::fast::Map<(u64, u32), (u64, u64, u64, u64, u32)>,
    /// (`VICTORY_BIND_FAST=1`) `(list_epoch, tex_epoch)` at which all current
    /// `self.targets` were ensured in `RENDER_TARGET` state.
    targets_ready: (u64, u64),
    /// (`VICTORY_BIND_FAST=1`) `(depth_res, state, list_epoch, tex_epoch)` at
    /// which `self.depth` had `twin_use` and `ensure_state` applied.
    depth_ready: (usize, u32, u64, u64),
    /// (`VICTORY_BIND_FAST=1`) Sampler descriptors already mirrored to the host
    /// sampler heap in this recording: `handle -> [u32; 3]` header.
    sampler_mirrored: crate::fast::Map<u64, [u32; 3]>,
    /// (`VICTORY_BIND_FAST=1`) Whole-plan cache for `plan.direct` tables.
    direct_memo: crate::fast::Map<(usize, [u64; 4], bool, usize), DirectMemoEntry>,
    /// (`VICTORY_BIND_FAST=1`) Buffer-epoch metadata for `Seen::Nothing` entries
    /// (survives texture transitions without altering `entry_memo`).
    entry_buf_memo: crate::fast::Map<EntryKey, (u64, u64, u64, bool)>,
    /// (`VICTORY_BIND_FAST=1`) Side-table of fast `fresh_hit` ready records
    /// keyed by `(heap_ptr, first_slot)` (leaves `FreshTable` / `fresh_make` untouched).
    fresh_fast_ready: crate::fast::Map<(usize, u32), Vec<FreshReadyFast>>,
}

/// (`VICTORY_BIND_FAST=1`, default off) Eliminates redundant D3D12 command-list
/// binding COM calls, mutex acquisitions, and table/root-view lookups via
/// exact per-list shadow state and buffer-epoch caching.
pub(crate) fn bind_fast() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BIND_FAST").is_some_and(|v| v == "1"))
}

fn declare_once_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_DECLARE_ONCE").is_none_or(|v| v != "0")
            && std::env::var_os("VICTORY_GIVE_ONCE").is_none_or(|v| v != "0")
    })
}

const ROOT_SHADOW_SLOTS: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
enum BoundRootParam {
    #[default]
    Unset,
    Cbv(u64),
    Srv(u64),
    Uav(u64),
    Table(u64),
    Constants(u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
enum FastRootMeta {
    #[default]
    None,
    SrvTable { heap: usize, addr_key: u64, buf_epoch: u64 },
    UavTable { heap: usize, addr: u64, writes: bool, buf_epoch: u64, dispatch_seq: u64 },
    DirectView { addr: u64, srv: bool, buf_epoch: u64, copies_ep: u64, copies_inv: u64 },
}

#[derive(Clone, Debug)]
struct BoundConstBlock {
    param: u32,
    len: u8,
    values: [u32; 64],
}

/// Per-bind-point (graphics or compute) shadow of live D3D12 root arguments.
#[derive(Default)]
struct BoundRootArgs {
    params: [BoundRootParam; ROOT_SHADOW_SLOTS],
    fast: [FastRootMeta; ROOT_SHADOW_SLOTS],
    const_blocks: Vec<BoundConstBlock>,
}

impl BoundRootArgs {
    fn clear(&mut self) {
        self.params = [BoundRootParam::Unset; ROOT_SHADOW_SLOTS];
        self.fast = [FastRootMeta::None; ROOT_SHADOW_SLOTS];
        self.const_blocks.clear();
    }

    fn invalidate_param(&mut self, param: u32) {
        let idx = param as usize;
        if idx < ROOT_SHADOW_SLOTS {
            if let BoundRootParam::Constants(bi) = self.params[idx]
                && let Some(b) = self.const_blocks.get_mut(usize::from(bi))
            {
                b.param = u32::MAX;
            }
            self.params[idx] = BoundRootParam::Unset;
            self.fast[idx] = FastRootMeta::None;
        }
    }

    #[inline]
    fn should_set_param(&mut self, param: u32, next: BoundRootParam) -> bool {
        let idx = param as usize;
        if idx >= ROOT_SHADOW_SLOTS {
            return true;
        }
        if self.params[idx] == next {
            return false;
        }
        if let BoundRootParam::Constants(bi) = self.params[idx]
            && let Some(b) = self.const_blocks.get_mut(usize::from(bi))
        {
            b.param = u32::MAX;
        }
        self.params[idx] = next;
        self.fast[idx] = FastRootMeta::None;
        true
    }

    #[inline]
    fn should_set_cbv(&mut self, param: u32, gpu: u64) -> bool {
        self.should_set_param(param, BoundRootParam::Cbv(gpu))
    }

    #[inline]
    fn should_set_srv(&mut self, param: u32, gpu: u64) -> bool {
        self.should_set_param(param, BoundRootParam::Srv(gpu))
    }

    #[inline]
    fn should_set_uav(&mut self, param: u32, gpu: u64) -> bool {
        self.should_set_param(param, BoundRootParam::Uav(gpu))
    }

    #[inline]
    fn should_set_table(&mut self, param: u32, gpu_handle_ptr: u64) -> bool {
        self.should_set_param(param, BoundRootParam::Table(gpu_handle_ptr))
    }

    fn should_set_constants(&mut self, param: u32, values: &[u32]) -> bool {
        let idx = param as usize;
        if idx >= ROOT_SHADOW_SLOTS || values.len() > 64 {
            self.invalidate_param(param);
            return true;
        }
        let len = values.len();
        if let BoundRootParam::Constants(bi) = self.params[idx]
            && let Some(block) = self.const_blocks.get_mut(usize::from(bi))
            && block.param == param
        {
            if usize::from(block.len) == len && block.values[..len] == *values {
                return false;
            }
            block.len = len as u8;
            block.values[..len].copy_from_slice(values);
            self.fast[idx] = FastRootMeta::None;
            return true;
        }
        // Reuse an invalidated block slot or allocate a new one (at most 2-4 per bind point).
        let bi = if let Some(pos) = self.const_blocks.iter().position(|b| b.param == u32::MAX) {
            let block = &mut self.const_blocks[pos];
            block.param = param;
            block.len = len as u8;
            block.values[..len].copy_from_slice(values);
            pos
        } else if self.const_blocks.len() < u8::MAX as usize {
            let mut buf = [0u32; 64];
            buf[..len].copy_from_slice(values);
            let pos = self.const_blocks.len();
            self.const_blocks.push(BoundConstBlock { param, len: len as u8, values: buf });
            pos
        } else {
            self.invalidate_param(param);
            return true;
        };
        self.params[idx] = BoundRootParam::Constants(bi as u8);
        self.fast[idx] = FastRootMeta::None;
        true
    }

    #[inline]
    fn fast_srv_match(&self, param: u32, heap: usize, addr_key: u64, buf_epoch: u64) -> bool {
        let idx = param as usize;
        idx < ROOT_SHADOW_SLOTS
            && matches!(
                self.fast[idx],
                FastRootMeta::SrvTable { heap: h, addr_key: a, buf_epoch: e }
                    if h == heap && a == addr_key && e == buf_epoch
            )
    }

    #[inline]
    fn record_fast_srv(&mut self, param: u32, heap: usize, addr_key: u64, buf_epoch: u64, gpu_handle_ptr: u64) {
        let idx = param as usize;
        if idx < ROOT_SHADOW_SLOTS {
            self.params[idx] = BoundRootParam::Table(gpu_handle_ptr);
            self.fast[idx] = FastRootMeta::SrvTable { heap, addr_key, buf_epoch };
        }
    }

    #[inline]
    fn fast_uav_match(
        &self,
        param: u32,
        heap: usize,
        addr: u64,
        writes: bool,
        buf_epoch: u64,
        dispatch_seq: u64,
    ) -> bool {
        let idx = param as usize;
        idx < ROOT_SHADOW_SLOTS
            && matches!(
                self.fast[idx],
                FastRootMeta::UavTable { heap: h, addr: a, writes: w, buf_epoch: e, dispatch_seq: d }
                    if h == heap && a == addr && e == buf_epoch && (!writes || (w && d == dispatch_seq))
            )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn record_fast_uav(
        &mut self,
        param: u32,
        heap: usize,
        addr: u64,
        writes: bool,
        buf_epoch: u64,
        dispatch_seq: u64,
        gpu_handle_ptr: u64,
    ) {
        let idx = param as usize;
        if idx < ROOT_SHADOW_SLOTS {
            self.params[idx] = BoundRootParam::Table(gpu_handle_ptr);
            self.fast[idx] = FastRootMeta::UavTable { heap, addr, writes, buf_epoch, dispatch_seq };
        }
    }

    #[inline]
    fn fast_direct_match(
        &self,
        param: u32,
        addr: u64,
        srv: bool,
        buf_epoch: u64,
        copies_ep: u64,
        copies_inv: u64,
    ) -> bool {
        let idx = param as usize;
        idx < ROOT_SHADOW_SLOTS
            && matches!(
                self.fast[idx],
                FastRootMeta::DirectView { addr: a, srv: s, buf_epoch: e, copies_ep: ce, copies_inv: ci }
                    if a == addr && s == srv && e == buf_epoch && ce == copies_ep && ci == copies_inv
            )
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn record_fast_direct(
        &mut self,
        param: u32,
        addr: u64,
        srv: bool,
        buf_epoch: u64,
        copies_ep: u64,
        copies_inv: u64,
        gpu: u64,
    ) {
        let idx = param as usize;
        if idx < ROOT_SHADOW_SLOTS {
            self.params[idx] = if srv { BoundRootParam::Srv(gpu) } else { BoundRootParam::Cbv(gpu) };
            self.fast[idx] = FastRootMeta::DirectView { addr, srv, buf_epoch, copies_ep, copies_inv };
        }
    }
}

/// Shadow of IA vertex/index buffer bindings currently set on `list.list`.
#[derive(Default)]
struct BoundIaState {
    vbs: [Option<(u64, u32, u32)>; 32],
    ib: Option<(u64, u32, i32)>,
}

impl BoundIaState {
    fn clear(&mut self) {
        self.vbs = [None; 32];
        self.ib = None;
    }

    fn invalidate_vb(&mut self, slot: usize) {
        if let Some(entry) = self.vbs.get_mut(slot) {
            *entry = None;
        }
    }

    fn should_set_vbs(&mut self, views: &[D3D12_VERTEX_BUFFER_VIEW]) -> bool {
        let count = views.len().min(32);
        let mut same = true;
        for (i, v) in views.iter().take(count).enumerate() {
            let key = (v.BufferLocation, v.SizeInBytes, v.StrideInBytes);
            if self.vbs[i] != Some(key) {
                same = false;
                self.vbs[i] = Some(key);
            }
        }
        !same
    }

    fn should_set_ib(&mut self, view: &D3D12_INDEX_BUFFER_VIEW) -> bool {
        let key = (view.BufferLocation, view.SizeInBytes, view.Format.0);
        if self.ib == Some(key) {
            return false;
        }
        self.ib = Some(key);
        true
    }
}

/// Shadow of host dynamic topology/RS/OM state currently set on `list.list`.
#[derive(Default)]
struct HostDynamicShadow {
    topology: Option<u32>,
    viewports_set: bool,
    scissors_set: bool,
    blend_set: bool,
    stencil_set: bool,
    depth_bounds_set: bool,
}

impl HostDynamicShadow {
    fn clear(&mut self) {
        *self = Self::default();
    }
}

fn viewports_bit_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

fn blend_bit_eq(a: Option<[f32; 4]>, b: Option<[f32; 4]>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x.iter().zip(y).all(|(u, v)| u.to_bits() == v.to_bits()),
        (None, None) => true,
        _ => false,
    }
}

fn depth_bounds_bit_eq(a: Option<[f32; 2]>, b: Option<[f32; 2]>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x[0].to_bits() == y[0].to_bits() && x[1].to_bits() == y[1].to_bits(),
        (None, None) => true,
        _ => false,
    }
}

struct RootTableFast {
    gpu_handle_ptr: u64,
    refreshed_buf_epoch: u64,
    written_buf_epoch: u64,
    written_dispatch_seq: u64,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
}

#[derive(Clone, Copy, Debug)]
struct DirectMemoEntry {
    h1: u64,
    h2: u64,
    has_textures: bool,
    depth_hit: bool,
    list_epoch: u64,
    tex_epoch: u64,
    buf_epoch: u64,
    copies_ep: u64,
    copies_inv: u64,
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn direct_memo_valid(
    entry: &DirectMemoEntry,
    h1: u64,
    h2: u64,
    buf_epoch: u64,
    copies_ep: u64,
    copies_inv: u64,
    list_epoch: u64,
    tex_epoch: u64,
) -> bool {
    entry.h1 == h1
        && entry.h2 == h2
        && entry.buf_epoch == buf_epoch
        && entry.copies_ep == copies_ep
        && entry.copies_inv == copies_inv
        && (!entry.has_textures || (entry.list_epoch == list_epoch && entry.tex_epoch == tex_epoch))
}

#[inline]
fn mix_u64(acc: u64, v: u64, k: u64) -> u64 {
    let p = u128::from(acc ^ v).wrapping_mul(u128::from(k));
    (p as u64) ^ ((p >> 64) as u64)
}

#[inline]
fn mix_direct_entry(h1: &mut u64, h2: &mut u64, handle: u64, kind: u64, words: [u64; 4]) {
    *h1 = mix_u64(*h1, handle ^ (kind << 56), 0x9e37_79b9_7f4a_7c15);
    *h2 = mix_u64(*h2, handle.rotate_left(17) ^ kind, 0xbf58_476d_1ce4_e5b9);
    for w in words {
        *h1 = mix_u64(*h1, w, 0x94d0_49bb_1331_11eb);
        *h2 = mix_u64(*h2, w.rotate_left(29), 0x2d35_8dcc_aa6c_78a5);
    }
}

#[derive(Clone, Copy, Debug)]
struct FreshReadyFast {
    reader: (usize, usize, bool, usize),
    depth_hit: bool,
    buf_only: bool,
    list_epoch: u64,
    tex_epoch: u64,
    buf_epoch: u64,
    copies_ep: u64,
    copies_inv: u64,
}

#[inline]
fn fresh_ready_fast_valid(
    entry: &FreshReadyFast,
    reader: (usize, usize, bool, usize),
    buf_epoch: u64,
    copies_ep: u64,
    copies_inv: u64,
    list_epoch: u64,
    tex_epoch: u64,
) -> bool {
    entry.reader == reader
        && entry.buf_epoch == buf_epoch
        && entry.copies_ep == copies_ep
        && entry.copies_inv == copies_inv
        && (entry.buf_only || (entry.list_epoch == list_epoch && entry.tex_epoch == tex_epoch))
}

#[inline]
fn entry_buf_memo_valid(
    saved_buf_ep: u64,
    saved_copies_ep: u64,
    saved_copies_inv: u64,
    buf_ep: u64,
    copies_ep: u64,
    copies_inv: u64,
) -> bool {
    saved_buf_ep == buf_ep && saved_copies_ep == copies_ep && saved_copies_inv == copies_inv
}

const CONSTANTS: usize = 0;
const OTHERS: usize = 1;

/// (`VICTORY_TABLE_MEMO`) A table entry as [`readable`] takes it: the
/// descriptor's address and its 32 bytes in title memory, how the shader
/// reads it, whether the shader stores, and the depth target the draw tests.
type EntryKey = (u64, [u64; 4], ResourceType, bool, usize);

/// What [`State::entry_begin`] says: skip the entry, or do it (and tell
/// [`State::entry_end`]).
enum EntryMemo {
    Off,
    Skip,
    Do { key: EntryKey, epoch: u64, verify_steps: Option<usize>, depth_before: (usize, bool), depth_hit: bool },
}

/// (`VICTORY_TABLE_MEMO`) What a remembered entry's work depended on beyond
/// the list: nothing (a buffer: its refresh is the list's); a texture and its
/// host copy as it was; or a texture placed in memory (`placed_texture`) and
/// its copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seen {
    Nothing,
    Texture(usize, usize),
    Placed(usize, usize),
}

fn copy_of(r: usize) -> usize {
    crate::resource::made_copy(r as This).map_or(0, |c| std::sync::Arc::as_ptr(&c) as usize)
}

/// What an entry of `view` is remembered with ([`Seen`]); `None`: not at all.
fn memo_copy(view: &View) -> Option<Seen> {
    let texture = |r: usize| -> Option<(usize, usize)> {
        if crate::resource::buffer_bytes(r as This).is_some() { None } else { Some((r, copy_of(r))) }
    };
    let aliased = |r: usize| crate::resource::is_aliased(r as This);
    if let View::Shader(r, _) | View::Unordered(r, _, _) = view
        && aliased(*r)
    {
        return None;
    }
    if let View::Placed(..) = view
        && let Some(placed) = crate::descriptor::host::placed_texture(view)
        && let View::Shader(r, _) | View::Unordered(r, _, _) = placed.view
        && aliased(r)
    {
        return None;
    }
    match view {
        View::Shader(r, _) | View::Unordered(r, _, _) => Some(texture(*r).map_or(Seen::Nothing, |(r, c)| Seen::Texture(r, c))),
        View::Constant(..) => Some(Seen::Nothing),
        View::Placed(..) => match crate::descriptor::host::placed_texture(view) {
            Some(placed) => match placed.view {
                View::Shader(r, _) | View::Unordered(r, _, _) => Some(texture(r).map_or(Seen::Nothing, |(r, c)| Seen::Placed(r, c))),
                _ => None,
            },
            None => Some(Seen::Nothing),
        },
        _ => None,
    }
}

/// Whether what a remembered entry at `handle` saw still stands.
fn copy_stands(seen: Seen, handle: u64) -> bool {
    match seen {
        Seen::Nothing => true,
        Seen::Texture(r, copy) => copy_of(r) == copy,
        Seen::Placed(r, copy) => crate::descriptor::view(handle).is_some_and(|view| {
            crate::descriptor::host::placed_texture(&view).is_some_and(|placed| {
                matches!(placed.view, View::Shader(p, _) | View::Unordered(p, _, _) if p == r)
            }) && copy_of(r) == copy
        }),
    }
}

/// (`VICTORY_THIN_SPLIT=1`; default off) Lightweight per-phase nanosecond
/// breakdown across `list::thin` worker threads:
/// `[0] tables_direct`, `[1] tables_fresh_hit`, `[2] tables_fresh_make`,
/// `[3] bind_rest`, `[4] prepare_rest`, `[5] fresh_make_count`,
/// `[6] make_dyn_alloc`, `[7] make_listed_batch`, `[8] make_cbv`, `[9] make_slot_read`.
pub(crate) fn thin_split_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_SPLIT").is_some_and(|v| v == "1"))
}

static THIN_SPLIT: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// (`VICTORY_THIN_SPLIT=1`) Sub-breakdown of `bind_rest` & pipeline lookup:
/// `[0] early_tex_ns`, `[1] pso_root_heap_ns`, `[2] user_data_ns`, `[3] root_views_ns`,
/// `[4] memory_ready_ns`, `[5] host_lookup_ns`.
static BIND_SPLIT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
/// (`VICTORY_THIN_SPLIT=1` + `VICTORY_BIND_FAST=1`) Redundant work elided per frame:
/// `[0] root_view_com_skip`, `[1] root_view_com_set`, `[2] root_view_fast_hit`,
/// `[3] user_data_skip`, `[4] user_data_set`, `[5] pso_bind_lock_skip`,
/// `[6] heap_aux_skip`, `[7] vb_ib_skip`, `[8] vb_ib_set`,
/// `[9] target_state_skip`, `[10] direct_memo_hit`, `[11] direct_sampler_skip`,
/// `[12] fresh_hit_buf_skip`, `[13] dyn_state_skip`.
static BIND_FAST_STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

#[inline]
fn bind_fast_stat(slot: usize, n: u64) {
    if thin_split_on() && n > 0 {
        BIND_FAST_STATS[slot].fetch_add(n, Ordering::Relaxed);
    }
}
/// (`VICTORY_THIN_SPLIT=1`) Cross-list & cross-frame `fresh_make` reuse probe:
/// `[0] no_cbv`, `[1] has_cbv`, `[2] same_frame_dup`, `[3] prev_frame_dup`,
/// `[4] same_frame_dup_nocbv`, `[5] prev_frame_dup_nocbv`, `[6] total_slots`.
static FRESH_REUSE: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
static FRESH_PROBE: [AtomicU64; 32768] = [const { AtomicU64::new(0) }; 32768];

fn probe_fresh_reuse(key: (u64, u32, u64), has_cbv: bool) {
    let frame = crate::frame::current() & 0xffff;
    let mut h = key.0.wrapping_mul(0x9e3779b97f4a7c15) ^ (u64::from(key.1) << 32) ^ key.2;
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    let idx = (h as usize) & (FRESH_PROBE.len() - 1);
    let tag = (h & !0xffff) | frame;
    let prev = FRESH_PROBE[idx].swap(tag, Ordering::Relaxed);
    FRESH_REUSE[usize::from(has_cbv)].fetch_add(1, Ordering::Relaxed);
    FRESH_REUSE[6].fetch_add(u64::from(key.1), Ordering::Relaxed);
    if (prev & !0xffff) == (tag & !0xffff) && prev != 0 {
        let prev_f = prev & 0xffff;
        if prev_f == frame {
            FRESH_REUSE[2].fetch_add(1, Ordering::Relaxed);
            if !has_cbv {
                FRESH_REUSE[4].fetch_add(1, Ordering::Relaxed);
            }
        } else if frame.wrapping_sub(prev_f) & 0xffff <= 2 {
            FRESH_REUSE[3].fetch_add(1, Ordering::Relaxed);
            if !has_cbv {
                FRESH_REUSE[5].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// (`VICTORY_THIN_SPLIT=1`) Per-frame `post_loop` non-CBV sub-split:
/// `[0] read_buf_ns`, `[1] read_tex_ns`, `[2] read_other_ns`, `[3] tabled_ns`,
/// `[4] fallback_ns`, `[5] memo_ns`, `[6] read_buf_cnt`, `[7] read_tex_cnt`,
/// `[8] read_other_cnt`, `[9] tabled_cnt`, `[10] fallback_cnt`, `[11] ready_skip_cnt`.
static POST_LOOP_SPLIT: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

/// CBV time is published in THIN_SPLIT alongside the enclosing table timer.
const POST_LOOP_CBV: usize = POST_LOOP_SPLIT.len();

struct PostLoopProfile {
    local: Option<[u64; POST_LOOP_CBV + 1]>,
}

impl PostLoopProfile {
    #[inline]
    fn add(&mut self, bucket: usize, value: u64) {
        if let Some(local) = &mut self.local {
            local[bucket] += value;
        } else {
            Self::publish(bucket, value);
        }
    }

    #[inline]
    fn time(&mut self, bucket: usize, count: Option<usize>, since: Option<std::time::Instant>) {
        if let Some(t) = since {
            self.add(bucket, t.elapsed().as_nanos() as u64);
            if let Some(count) = count {
                self.add(count, 1);
            }
        }
    }

    fn publish(bucket: usize, value: u64) {
        let total = if bucket == POST_LOOP_CBV { &THIN_SPLIT[9] } else { &POST_LOOP_SPLIT[bucket] };
        total.fetch_add(value, Ordering::Relaxed);
    }

    fn flush(self) {
        if let Some(local) = self.local {
            for (bucket, value) in local.into_iter().enumerate().filter(|&(_, value)| value != 0) {
                Self::publish(bucket, value);
            }
        }
    }
}

/// `[0] looked_slots`, `[1] skipped_slots`, `[2] sweep_ns`, `[3] changed_slots`,
/// `[4] scan_ns`, `[5] look_ns`, `[6] spans_ns`, `[7] holes_ns`,
/// `[8] look_made_now`, `[9] look_quick`, `[10] look_none`.
static HEAP_SWEEP_SPLIT: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

pub(crate) fn thin_split_line(frames: f64) {
    if !thin_split_on() || frames <= 0.0 {
        return;
    }
    let ns = |i: usize| THIN_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / (frames * 1_000_000.0);
    let bms = |i: usize| BIND_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / (frames * 1_000_000.0);
    let fr = |i: usize| FRESH_REUSE[i].swap(0, Ordering::Relaxed) as f64 / frames;
    let hs = |i: usize| HEAP_SWEEP_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / frames;
    let fresh_makes = THIN_SPLIT[5].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::info!(
        "thin sub-split per frame (VICTORY_THIN_SPLIT=1, all threads): direct {:.2} ms, fresh_hit {:.2} ms, fresh_make {:.2} ms ({:.0} tables: dyn {:.2}, batch {:.2}, post_loop {:.2} [cbv {:.2}]), bind_rest {:.2} ms, prepare_rest {:.2} ms",
        ns(0),
        ns(1),
        ns(2),
        fresh_makes,
        ns(6),
        ns(7),
        ns(8),
        ns(9),
        ns(3),
        ns(4),
    );
    let chg_src = crate::descriptor::host::buffer_chg_src_take();
    tracing::info!(
        "thin bind/reuse split per frame (VICTORY_THIN_SPLIT=1, all threads): bind(early_tex {:.2}, pso_root_heap {:.2}, user_data {:.2}, root_views {:.2}, mem_ready {:.2}, host_lookup {:.2} ms); fresh_reuse(no_cbv {:.0}, has_cbv {:.0}, slots {:.0}, same_f_dup {:.0} [nocbv {:.0}], prev_f_dup {:.0} [nocbv {:.0}]); heap_sweep(looked {:.0}, skipped {:.0}, changed {:.0}, {:.2} ms [scan {:.2}, look {:.2}, spans {:.2}, holes {:.2}]; look[made {:.0}, quick {:.0}, none {:.0}]; chg_src[sync {:.0}, draw {:.0}, no_echo {:.0}, no_tab {:.0}])",
        bms(0),
        bms(1),
        bms(2),
        bms(3),
        bms(4),
        bms(5),
        fr(0),
        fr(1),
        fr(6),
        fr(2),
        fr(4),
        fr(3),
        fr(5),
        hs(0),
        hs(1),
        hs(3),
        hs(2) / 1_000_000.0,
        hs(4) / 1_000_000.0,
        hs(5) / 1_000_000.0,
        hs(6) / 1_000_000.0,
        hs(7) / 1_000_000.0,
        hs(8),
        hs(9),
        hs(10),
        chg_src[0] as f64 / frames,
        chg_src[1] as f64 / frames,
        chg_src[2] as f64 / frames,
        chg_src[3] as f64 / frames,
    );
    let pl = |i: usize| POST_LOOP_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / frames;
    let (roots_left_out, roots_set) = root_state::take(frames);
    tracing::info!(
        "post_loop sub-split per frame (VICTORY_THIN_SPLIT=1, all threads): buf {:.2} ms ({:.0}), tex {:.2} ms ({:.0}), other {:.2} ms ({:.0}), tabled {:.2} ms ({:.0}), fallback {:.2} ms ({:.0}), memo {:.2} ms, ready_skip {:.0}; root arguments left out {:.0}, set {:.0} (VICTORY_THIN_ROOT_STATE)",
        pl(0) / 1e6, pl(6),
        pl(1) / 1e6, pl(7),
        pl(2) / 1e6, pl(8),
        pl(3) / 1e6, pl(9),
        pl(4) / 1e6, pl(10),
        pl(5) / 1e6,
        pl(11),
        roots_left_out,
        roots_set,
    );
    if bind_fast() {
        let bf = |i: usize| BIND_FAST_STATS[i].swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "bind_fast elisions per frame (VICTORY_BIND_FAST=1, all threads): root_views(com_skip {:.0}, com_set {:.0}, fast_hit {:.0}), user_data(skip {:.0}, set {:.0}), pso_lock_skip {:.0}, heap_aux_skip {:.0}, vb_ib(skip {:.0}, set {:.0}), target_state_skip {:.0}, direct(memo_hit {:.0}, sampler_skip {:.0}), fresh_hit_buf_skip {:.0}, dyn_state_skip {:.0}",
            bf(0), bf(1), bf(2), bf(3), bf(4), bf(5), bf(6), bf(7), bf(8), bf(9), bf(10), bf(11), bf(12), bf(13),
        );
    }
    crate::descriptor::host::list_views_split_line(frames);
    crate::pipeline::precomp_split_line(frames);
    crate::host::reset_close_split_line(frames);
    crate::list::thin::ops_split_line(frames);
}

fn parse_table_memo(value: Option<&str>) -> u8 {
    match value {
        Some("1") => 1,
        Some("verify") => 2,
        _ => 0,
    }
}

/// `VICTORY_TABLE_MEMO`: 0 off (default), 1 on, 2 verify (memo hits are done
/// whole anyway; any that changed something is counted, which must be none).
fn table_memo() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| parse_table_memo(std::env::var("VICTORY_TABLE_MEMO").ok().as_deref()))
}

/// `VICTORY_TABLE_MEMO_SLOTS=1` (with `VICTORY_TABLE_MEMO`): the memo also for
/// the slots of tables made afresh (listed views not known ready, views made
/// from the title's). Not in the presets: with it, a whole frame now and then
/// came out darker (about 1 frame in 40 in the dorm and canteen) and textures
/// blipped, and frames were no faster (docs/findings.md). Its verify mode
/// found no hit that changed the list's epoch or steps.
///
/// Audit (code reading, 2026-12-06; not yet confirmed in game). What a hit
/// skips is [`readable`] for the entry, and [`State::entry_begin`] takes it
/// as done while `list.epoch()` stands (and, for textures, the host copy).
/// Ruled out as the cause:
/// - another list's memo: epochs are unique ([`crate::host::HostList::epoch`]
///   comes from one counter for all lists) and the memo is cleared with the
///   list's tables;
/// - a deferred or refused texture upload remembered as done (the listed
///   path withholds `listed.ready` for it, the memo does not): a second
///   `readable` in the list would not retry it either, as
///   `crate::texture::upload_from` is once per list (`first_use`);
/// - aliased textures: [`memo_copy`] does not remember them.
///
/// The one dependency a hit's test leaves out, found so far: the host copy
/// of a buffer view. A buffer entry is remembered as [`Seen::Nothing`] and
/// stands on `list.epoch()` alone, but which `crate::shadow::Shadow` a view's
/// range resolves to changes for all lists at once when another thread
/// makes a new host copy over it (`crate::host::copies_changed`; no list's
/// epoch moves). `read_seen` (`VICTORY_READ_ONCE`) stands on
/// `list.reads_epoch()`, which counts exactly that; the memo does not. In a
/// fresh table the slot is made (`make_at`, `make_listed`) before the memo is
/// asked, from the copy as it is then, so a hit can pair a descriptor of the
/// new copy with no refresh of it in this list (stale constants or light
/// lists: a darker frame). Against it: verify runs such a hit whole, and the
/// refresh of a new copy is a new step, which verify counts; it counted
/// none. Verify also restores the path's timing (the race needs another
/// thread to make a copy between two draws of one list), so this stays a
/// candidate. To confirm in game: the memo's buffer hits also requiring
/// `reads_epoch().1` unchanged, with `VICTORY_TABLE_MEMO_SLOTS=1`; if the
/// dark frames stay, the cause is outside what `readable` records.
fn table_memo_slots() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    table_memo() != 0
        && *ON.get_or_init(|| table_memo_slots_asked(std::env::var_os("VICTORY_TABLE_MEMO_SLOTS").as_deref()))
}

/// `VICTORY_TABLE_MEMO_SLOTS`: asked for with `=1` alone (off by default).
fn table_memo_slots_asked(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

static MEMO: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

thread_local! {
    static MEMO_LOCAL: std::cell::RefCell<([u64; 13], u32)> = const { std::cell::RefCell::new(([0; 13], 0)) };
}

fn memo_count(i: usize) {
    if crate::framelog::on() {
        // `VICTORY_FRAME_LOG`: counted at once, for each frame's line.
        MEMO[i].fetch_add(1, Ordering::Relaxed);
        return;
    }
    MEMO_LOCAL.with_borrow_mut(|(c, n)| {
        c[i] += 1;
        *n += 1;
        if *n >= 4096 {
            *n = 0;
            for (k, v) in c.iter_mut().enumerate() {
                MEMO[k].fetch_add(std::mem::take(v), Ordering::Relaxed);
            }
        }
    });
}

/// (`VICTORY_FRAME_LOG`) The table-memo counters as they are now, named as
/// in [`table_memo_line`].
pub(crate) fn memo_counts() -> [(&'static str, u64); 13] {
    const NAMES: [&str; 13] = [
        "memo_entries",
        "memo_entry_hits",
        "memo_verify_epoch",
        "memo_verify_steps",
        "memo_verify_depth",
        "memo_root_views",
        "memo_root_hits",
        "memo_root_verify_epoch",
        "memo_root_verify_address",
        "memo_miss_first",
        "memo_miss_epoch",
        "memo_miss_copy",
        "memo_not_kept",
    ];
    std::array::from_fn(|i| (NAMES[i], MEMO[i].load(Ordering::Relaxed)))
}

/// For the frame lines.
pub(crate) fn table_memo_line(frames: f64) {
    if table_memo() == 0 {
        return;
    }
    let v: [u64; 13] = std::array::from_fn(|i| MEMO[i].swap(0, Ordering::Relaxed));
    let f = frames.max(1.0);
    tracing::info!(
        "table memo (VICTORY_TABLE_MEMO={}) per frame: table entries {:.0}, of them done earlier in the list with nothing changed since {:.0} ({:.1} %); \
         root views {:.0}, hits {:.0} ({:.1} %); verify, hits the whole path changed something on: entries epoch {:.1}, steps {:.1}, tested depth {:.1}; \
         root views epoch or steps {:.1}, address {:.1} (all must be 0); entry misses: first in the list {:.0}, epoch changed {:.0}, \
         host copy changed {:.0}, not to be remembered {:.0}",
        if table_memo() == 2 { "verify" } else { "1" },
        v[0] as f64 / f,
        v[1] as f64 / f,
        100.0 * v[1] as f64 / v[0].max(1) as f64,
        v[5] as f64 / f,
        v[6] as f64 / f,
        100.0 * v[6] as f64 / v[5].max(1) as f64,
        v[2] as f64 / f,
        v[3] as f64 / f,
        v[4] as f64 / f,
        v[7] as f64 / f,
        v[8] as f64 / f,
        v[9] as f64 / f,
        v[10] as f64 / f,
        v[11] as f64 / f,
        v[12] as f64 / f,
    );
}

/// `VICTORY_LIST_ALIAS_EXACT=1` (default off): views of new tables known
/// ready in the list (`make_listed`'s `ready`) are made readable again when
/// they show an aliased texture ([`aliased_view`]).
fn list_alias_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_ALIAS_EXACT").is_some_and(|v| v == "1"))
}

static LIST_ALIAS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn aliased_view(view: &View) -> bool {
    let placed;
    let resource = match view {
        View::Shader(r, _) => Some(*r),
        View::Placed(..) => {
            placed = crate::descriptor::host::placed_texture(view);
            match placed.as_ref().map(|p| &p.view) {
                Some(&View::Shader(r, _)) => Some(r),
                _ => None,
            }
        }
        _ => None,
    };
    resource.is_some_and(|r| crate::resource::alias_of(r as This).is_some())
}

fn alias_label(view: &View) -> String {
    let placed;
    let resource = match view {
        View::Shader(r, _) => Some(*r),
        View::Placed(..) => {
            placed = crate::descriptor::host::placed_texture(view);
            match placed.as_ref().map(|p| &p.view) {
                Some(&View::Shader(r, _)) => Some(r),
                _ => None,
            }
        }
        _ => None,
    };
    match resource.and_then(|r| crate::resource::host_resource(r as This)) {
        Some(t) => {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{}x{} format {} levels {}", d.Width, d.Height, d.DepthOrArraySize, d.Format.0, d.MipLevels)
        }
        None => "(no host texture)".into(),
    }
}

/// For the frame lines.
pub(crate) fn list_alias_line(frames: f64) {
    if !list_alias_exact() {
        return;
    }
    let f = frames.max(1.0);
    let [a, b] = [0, 1].map(|i| LIST_ALIAS[i].swap(0, Ordering::Relaxed) as f64 / f);
    tracing::info!(
        "aliased views of new tables (VICTORY_LIST_ALIAS_EXACT=1) per frame: {a:.1} taken as ready made readable again, {b:.1} of them had their copy redone (a stale read without the switch)"
    );
}

/// Whether a view a list's draws read already is not made readable again
/// ([`State::read_done`]): 1 if so, 0 with `VICTORY_READ_ONCE=0`, and 2
/// with `VICTORY_READ_ONCE=verify`, which makes every view readable as
/// before and counts the times that recorded something for a view that
/// would have been left out ([`READ_VERIFIED`]).
fn read_once() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_READ_ONCE").as_deref() {
        Ok("0") => 0,
        Ok("verify") => 2,
        _ => 1,
    })
}

/// With `VICTORY_READ_ONCE=verify`, since the start: views made readable
/// again that would have been left out, and those of them for which that
/// recorded something.
pub(crate) static READ_VERIFIED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Drop for State {
    fn drop(&mut self) {
        crate::descriptor::release_dynamic_many(&self.dynamic);
    }
}

impl State {
    /// Whether the view at `handle` (a slot of the title's heap) is one
    /// this list's draws read as a shader resource already, with nothing
    /// recorded since that could ask more of another read.
    fn read_seen(&self, list: &HostList, kind: ResourceType, handle: u64) -> bool {
        if kind != ResourceType::Srv || read_once() == 0 {
            return false;
        }
        let mut done = self.read_done.borrow_mut();
        let epoch = list.reads_epoch();
        if done.0 != epoch {
            done.0 = epoch;
            done.1.clear();
        }
        // SAFETY: a descriptor slot in title memory.
        let record = unsafe { (handle as *const [u32; 3]).read_unaligned() };
        let seen = done.1.get(&record).is_some_and(|&texture| texture == 0 || texture != TESTED_DEPTH.get().0);
        if seen && read_once() == 2 {
            drop(done);
            let before = list.recorded();
            if let Some(view) = crate::descriptor::view(handle) {
                readable(list, kind, &view);
            }
            READ_VERIFIED[0].fetch_add(1, Ordering::Relaxed);
            let after = list.recorded();
            if after != before && READ_VERIFIED[1].fetch_add(1, Ordering::Relaxed) < 48 {
                let view = crate::descriptor::view(handle);
                let what = match &view {
                    Some(v) if crate::descriptor::host::buffer_copy(v).is_some() => "a buffer view",
                    Some(v) if crate::descriptor::host::placed_texture(v).is_some() => "a view of a placed texture",
                    Some(View::Shader(..)) => "a view of a texture object",
                    Some(_) => "another view",
                    None => "no view",
                };
                tracing::info!(
                    ?before,
                    ?after,
                    frame = crate::frame::current(),
                    "a view read once recorded something when made readable again: {what}"
                );
            }
            return true;
        }
        #[cfg(feature = "diagnostics")]
        if seen {
            crate::copystat::add(crate::copystat::C::ReadSeen, 1);
        }
        seen
    }

    /// Makes the view at `handle` readable for a draw of `list`
    /// ([`readable`]), and notes it if another read needs nothing more.
    fn read(&self, list: &HostList, kind: ResourceType, handle: u64, view: &View) {
        self.note_steady(list, kind, handle, readable(list, kind, view));
    }

    /// As [`State::read`], routing shader table entry `u` through [`readable_entry`].
    fn read_entry(&self, list: &HostList, u: &UsedResource, handle: u64, view: &View) {
        self.note_steady(list, u.kind, handle, readable_entry(list, u, view));
    }

    fn note_steady(&self, list: &HostList, kind: ResourceType, handle: u64, steady: Option<usize>) {
        if let Some(texture) = steady
            && kind == ResourceType::Srv
            && read_once() != 0
        {
            let mut done = self.read_done.borrow_mut();
            let epoch = list.reads_epoch();
            if done.0 != epoch {
                done.0 = epoch;
                done.1.clear();
            }
            // SAFETY: a descriptor slot in title memory.
            done.1.insert(unsafe { (handle as *const [u32; 3]).read_unaligned() }, texture);
        }
    }

    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its tables were made in are given back, not kept
    /// until the title resets the list. A frame of the opening cutscene
    /// asks for 12,500 tables; held until the resets they ran the 131,072
    /// slots out, and up to 4,900 draws a frame went without their tables.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a list ran again after its descriptor tables were given back"));
        }
        crate::descriptor::release_dynamic_many(&self.dynamic);
        self.dynamic.clear();
        self.dynamic_slab = (0, 0, 0);
        self.fresh_tables.clear();
        self.recording = 0;
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.read_done.borrow_mut().1.clear();
        self.entry_memo.clear();
        self.view_memo.clear();
        self.host_cache.set(None);
        self.clear_bind_fast_recording();
        self.tables_gone = true;
    }

    /// Clears all per-recording `VICTORY_BIND_FAST=1` caches and host command-list
    /// shadows, bumping `buffer_epoch` so subsequent uses re-register refreshes.
    fn clear_bind_fast_recording(&mut self) {
        if !bind_fast() {
            return;
        }
        self.bound_roots[0].clear();
        self.bound_roots[1].clear();
        self.host_heap_raws = [0; 2];
        self.kept_heaps = [0; 4];
        self.kept_heaps_len = 0;
        self.bound_psos.clear();
        if self.bound_psos.capacity() > 1024 {
            self.bound_psos.shrink_to(256);
        }
        self.bound_ia.clear();
        self.host_dyn.clear();
        self.buffer_epoch = self.buffer_epoch.wrapping_add(1).max(1);
        self.dispatch_seq = 0;
        self.heap_aux_cache = [(0, 0); 3];
        self.root_cbv_cache.clear();
        if self.root_cbv_cache.capacity() > 4096 {
            self.root_cbv_cache.shrink_to(1024);
        }
        self.view_bias_cache.clear();
        if self.view_bias_cache.capacity() > 2048 {
            self.view_bias_cache.shrink_to(512);
        }
        self.root_srv_fast.clear();
        self.root_uav_fast.clear();
        self.vb_ib_cache.clear();
        if self.vb_ib_cache.capacity() > 4096 {
            self.vb_ib_cache.shrink_to(1024);
        }
        self.targets_ready = (0, 0);
        self.depth_ready = (0, 0, 0, 0);
        self.sampler_mirrored.clear();
        if self.sampler_mirrored.capacity() > 4096 {
            self.sampler_mirrored.shrink_to(1024);
        }
        self.direct_memo.clear();
        if self.direct_memo.capacity() > 4096 {
            self.direct_memo.shrink_to(1024);
        }
        self.entry_buf_memo.clear();
        if self.entry_buf_memo.capacity() > 8192 {
            self.entry_buf_memo.shrink_to(2048);
        }
        self.fresh_fast_ready.clear();
        if self.fresh_fast_ready.capacity() > 4096 {
            self.fresh_fast_ready.shrink_to(1024);
        }
    }
}

/// An experiment on the title's scissor rectangles (`VICTORY_SCISSOR_TEST=full`):
/// they are all widened to the whole target. The title's room at
/// the start of the prologue lost its walls in five runs of seven, and in
/// those runs the player's body and the world outside were cut by one
/// rectangle around the window (run 85, frame 2046): one run with this on
/// says whether the walls are drawn and cut away by such a rectangle, or
/// not drawn at all. Off by default: a rectangle the title sets is part of
/// its picture.
fn scissor_test() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SCISSOR_TEST").as_deref() == Ok("full"))
}

/// An experiment on mesh draws (`VICTORY_MESH_TEST`): 1 for `skip` (none
/// is issued), 2 for `scissor` (each runs its shaders but rasterises one
/// pixel), 0 otherwise. It tells a card hung by a mesh shader from one hung
/// by what the shader's triangles cover.
fn mesh_test() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_MESH_TEST").as_deref() {
        Ok("skip") => 1,
        Ok("scissor") => 2,
        _ => 0,
    })
}

/// `VICTORY_MESH_TEST=keep:<hex digits>[:<hex digits>]`: only the mesh
/// draws whose mesh shader's hash ends in one of the first digits (and
/// whose digit before it is one of the second, if given) are issued: a
/// search for the shaders that stop the card.
fn mesh_kept(pipeline: usize) -> bool {
    static KEEP: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    let Some((last, before)) = KEEP.get_or_init(|| {
        let value = std::env::var("VICTORY_MESH_TEST").ok()?;
        let mut parts = value.strip_prefix("keep:")?.split(':');
        Some((parts.next()?.to_owned(), parts.next().unwrap_or("").to_owned()))
    }) else {
        return true;
    };
    let Some(p) = crate::pipeline::host_pipeline(pipeline as This) else {
        return true;
    };
    let Some(at) = p.name.find("mesh ") else {
        return true;
    };
    let hash = p.name[at + 5..].as_bytes();
    if hash.len() < 16 {
        return true;
    }
    last.as_bytes().contains(&hash[15]) && (before.is_empty() || before.as_bytes().contains(&hash[14]))
}

/// Draws recorded on the host GPU since the last frame line.
static DRAWN: AtomicU64 = AtomicU64::new(0);

/// Draws run on the host so far.
pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// The draws traced since the last present (diagnostics builds, with
/// debug logging for this module): logged when the frame comes out black.
#[cfg(feature = "diagnostics")]
static FRAME: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// The draws traced since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn take_frame() -> Vec<String> {
    std::mem::take(&mut *FRAME.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The draws dropped since [`take_dropped`].
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn dropped_now() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}
/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree; with `VICTORY_VIEW_EXTENT=0` it counts the views that were
/// read stale.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
/// Oversized table CBVs and guest bytes not requested for their deferred copies.
pub(crate) static CBV_COPY_TRIMMED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Of the passes, nanoseconds since the last frame line: looking at slots,
/// the spans and refreshes of their copies, the texture side.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Passes after which every buffer slot of the heap was looked at again.
const HEAP_ROUND: u64 = 16;

/// Whether the slots looked at again for no write are a part of them at
/// every pass, each slot at every sixteenth (`VICTORY_HEAP_SPREAD=0`: all of
/// them at every sixteenth pass, as before).
///
/// All at once was some 115 ms on a thread that records the frame, every
/// sixteenth frame (72,000 slots; run record-1: 11 ms a pass in the lines
/// without such a pass, 22 in those of ten frames with one). A slot is
/// looked at as often as before.
fn heap_spread() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SPREAD").is_none_or(|v| v != "0"))
}

/// The host copy and range the buffer view of each of a heap's slots reads
/// ([`State::heap_buffers`]), by slot.
#[derive(Default)]
struct HeapRanges<T>(Vec<Option<(T, u64, u64)>>);

struct ShadowSpanBucket<T> {
    item: T,
    entries: Vec<(u32, u64, u64)>,
    from: u64,
    to: u64,
    dirty: bool,
}

/// Exact O(1)-per-slot per-shadow span index (`VICTORY_HEAP_SWEEP_FAST=1`).
/// Avoids O(heap_slots) strided rescans of `HeapRanges` when `changed` touches
/// slots across all `HEAP_ROUND` parts every frame.
struct ShadowSpanIndex<T> {
    by_key: crate::host::ByCopy<ShadowSpanBucket<T>>,
    slot_pos: Vec<u32>,
    dirty_keys: Vec<usize>,
    views: u32,
}

impl<T> Default for ShadowSpanIndex<T> {
    fn default() -> Self {
        Self {
            by_key: Default::default(),
            slot_pos: Vec::new(),
            dirty_keys: Vec::new(),
            views: 0,
        }
    }
}

impl<T: Clone> ShadowSpanIndex<T> {
    fn clear(&mut self) {
        self.by_key.clear();
        self.slot_pos.clear();
        self.dirty_keys.clear();
        self.views = 0;
    }

    fn remove(&mut self, slot: u32, old_key: usize, old_from: u64, old_to: u64) {
        let s = slot as usize;
        let pos = self.slot_pos.get(s).copied().unwrap_or(u32::MAX);
        if pos == u32::MAX {
            return;
        }
        self.slot_pos[s] = u32::MAX;
        self.views = self.views.saturating_sub(1);
        if let Some(bucket) = self.by_key.get_mut(&old_key) {
            let pos = pos as usize;
            debug_assert_eq!(bucket.entries[pos].0, slot);
            bucket.entries.swap_remove(pos);
            if pos < bucket.entries.len() {
                let moved = bucket.entries[pos].0 as usize;
                self.slot_pos[moved] = pos as u32;
            }
            if bucket.entries.is_empty() {
                self.by_key.remove(&old_key);
            } else if !bucket.dirty && (old_from == bucket.from || old_to == bucket.to) {
                bucket.dirty = true;
                self.dirty_keys.push(old_key);
            }
        }
    }

    fn insert(&mut self, slot: u32, key: usize, item: T, from: u64, to: u64) {
        let s = slot as usize;
        if s >= self.slot_pos.len() {
            self.slot_pos.resize(s + 1, u32::MAX);
        }
        let bucket = self.by_key.entry(key).or_insert_with(|| ShadowSpanBucket {
            item,
            entries: Vec::new(),
            from,
            to,
            dirty: false,
        });
        let pos = bucket.entries.len() as u32;
        bucket.entries.push((slot, from, to));
        self.slot_pos[s] = pos;
        self.views += 1;
        if !bucket.dirty {
            bucket.from = bucket.from.min(from);
            bucket.to = bucket.to.max(to);
        }
    }

    fn update_same_key(&mut self, slot: u32, key: usize, old_from: u64, old_to: u64, new_from: u64, new_to: u64) {
        if old_from == new_from && old_to == new_to {
            return;
        }
        let pos = self.slot_pos[slot as usize] as usize;
        if let Some(bucket) = self.by_key.get_mut(&key) {
            debug_assert_eq!(bucket.entries[pos].0, slot);
            bucket.entries[pos] = (slot, new_from, new_to);
            if !bucket.dirty {
                if (old_from == bucket.from && new_from > old_from)
                    || (old_to == bucket.to && new_to < old_to)
                {
                    bucket.dirty = true;
                    self.dirty_keys.push(key);
                } else {
                    bucket.from = bucket.from.min(new_from);
                    bucket.to = bucket.to.max(new_to);
                }
            }
        }
    }

    fn flush_dirty(&mut self) {
        for key in self.dirty_keys.drain(..) {
            if let Some(bucket) = self.by_key.get_mut(&key)
                && bucket.dirty
            {
                bucket.dirty = false;
                let mut min_f = u64::MAX;
                let mut max_t = 0u64;
                for &(_, f, t) in &bucket.entries {
                    min_f = min_f.min(f);
                    max_t = max_t.max(t);
                }
                bucket.from = min_f;
                bucket.to = max_t;
            }
        }
    }

    fn spans(&mut self) -> (crate::host::ByCopy<(T, u64, u64)>, u32) {
        self.flush_dirty();
        let mut out: crate::host::ByCopy<(T, u64, u64)> =
            std::collections::HashMap::with_capacity_and_hasher(self.by_key.len(), Default::default());
        for (&key, bucket) in &self.by_key {
            out.insert(key, (bucket.item.clone(), bucket.from, bucket.to));
        }
        (out, self.views)
    }
}

/// Descriptor-derived references belong to the heap that produced them.
pub(crate) struct BufferSweep {
    passes: u64,
    ranges: HeapRanges<std::sync::Arc<crate::shadow::Shadow>>,
    /// Per-slot descriptor record key `(generation << 32) | index` observed when
    /// `ranges[slot]` was last populated (`VICTORY_HEAP_SWEEP_FAST=1`).
    slot_keys: Vec<u64>,
    /// Per-part `(views_forgotten_epoch, loose_overlap_epoch)` at the last full
    /// verification of that part (`VICTORY_HEAP_SWEEP_FAST=1`).
    part_epochs: [(u64, u64); HEAP_ROUND as usize],
    /// Per-part `copies_invalidated_epoch` at the last stale check of that part
    /// (`VICTORY_HEAP_SWEEP_V2=1`).
    part_stale_epoch: [u64; HEAP_ROUND as usize],
    /// Exact O(1)-per-change per-shadow span index (`VICTORY_HEAP_SWEEP_FAST=1`).
    shadow_index: ShadowSpanIndex<std::sync::Arc<crate::shadow::Shadow>>,
    // Per-part (`slot % HEAP_ROUND`) cached spans and view counts, so each
    // frame does not rescan every slot in `ranges`.
    part_spans: [crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>; HEAP_ROUND as usize],
    part_views: [u32; HEAP_ROUND as usize],
    dirty_parts: u16,
    // Last refresh frame and covered interval for throttled, unwatched copies.
    unwatched: std::collections::HashMap<u64, (u64, u64, u64)>,
}

impl Default for BufferSweep {
    fn default() -> Self {
        Self {
            passes: 0,
            ranges: HeapRanges(Vec::new()),
            slot_keys: Vec::new(),
            part_epochs: [(u64::MAX, u64::MAX); HEAP_ROUND as usize],
            part_stale_epoch: [u64::MAX; HEAP_ROUND as usize],
            shadow_index: ShadowSpanIndex::default(),
            part_spans: std::array::from_fn(|_| Default::default()),
            part_views: [0; HEAP_ROUND as usize],
            dirty_parts: 0,
            unwatched: Default::default(),
        }
    }
}

/// Action chosen for a `changed` bindless heap slot during `heap_buffer_pass`
/// when `VICTORY_HEAP_SWEEP_V2=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChangedSlotAction {
    /// Slot already matches its cached buffer range and host descriptor: keep cached.
    SkipKeepCached,
    /// Slot is now cleared or a non-buffer view whose `HostHeap` cleanup already ran:
    /// clear any cached range without calling `mirror_for_buffer_pass`.
    SkipClearCached,
    /// Slot must be inspected via `mirror_for_buffer_pass` + `buffer_copy`.
    Look,
}

/// Pure eligibility predicate for skipping a `changed` slot in `heap_buffer_pass`
/// (`VICTORY_HEAP_SWEEP_V2=1`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn heap_sweep_v2_changed_action(
    copied_tabled: bool,
    live_key: u64,
    cached_key: u64,
    quick_key: u64,
    shows_none: bool,
    sync_nonbuf: bool,
    shadow_stale: bool,
    loose_matches: bool,
    is_live_buffer: Option<bool>,
) -> ChangedSlotAction {
    if copied_tabled {
        return ChangedSlotAction::SkipClearCached;
    }
    if live_key == 0 {
        return if shows_none && sync_nonbuf {
            ChangedSlotAction::SkipClearCached
        } else {
            ChangedSlotAction::Look
        };
    }
    if cached_key == live_key
        && quick_key == live_key
        && loose_matches
        && !shadow_stale
        && is_live_buffer == Some(true)
    {
        return ChangedSlotAction::SkipKeepCached;
    }
    match is_live_buffer {
        Some(true) => ChangedSlotAction::Look,
        Some(false) => {
            if quick_key == live_key || (shows_none && sync_nonbuf) {
                ChangedSlotAction::SkipClearCached
            } else {
                ChangedSlotAction::Look
            }
        }
        None => {
            // Stale / dead table entry.
            if shows_none && sync_nonbuf {
                ChangedSlotAction::SkipClearCached
            } else {
                ChangedSlotAction::Look
            }
        }
    }
}

/// Pure eligibility predicate for skipping a full `mirror` + `buffer_copy`
/// recheck of a bindless heap buffer slot during `heap_buffer_pass`
/// (`VICTORY_HEAP_SWEEP_FAST=1`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn heap_sweep_slot_unchanged(
    has_cached_range: bool,
    shadow_stale: bool,
    cached_key: u64,
    live_key: u64,
    quick_key: u64,
    copied_tabled: bool,
    in_changed: bool,
    epochs_match: bool,
) -> bool {
    has_cached_range
        && !shadow_stale
        && cached_key != 0
        && live_key == cached_key
        && quick_key == live_key
        && !copied_tabled
        && !in_changed
        && epochs_match
}

impl BufferSweep {
    fn clear_all(&mut self) {
        self.ranges.0.clear();
        self.slot_keys.clear();
        self.part_epochs = [(u64::MAX, u64::MAX); HEAP_ROUND as usize];
        self.part_stale_epoch = [u64::MAX; HEAP_ROUND as usize];
        self.shadow_index.clear();
        for spans in &mut self.part_spans {
            spans.clear();
        }
        self.part_views = [0; HEAP_ROUND as usize];
        self.dirty_parts = 0;
    }

    fn set_key(&mut self, slot: u32, key: u64) {
        let s = slot as usize;
        if key == 0 && s >= self.slot_keys.len() {
            return;
        }
        if s >= self.slot_keys.len() {
            self.slot_keys.resize(s + 1, 0);
        }
        self.slot_keys[s] = key;
    }

    #[inline]
    fn key_of(&self, slot: u32) -> u64 {
        self.slot_keys.get(slot as usize).copied().unwrap_or(0)
    }

    fn forget_part(&mut self, part: u32) {
        self.ranges.forget_part(part, HEAP_ROUND as u32);
        self.slot_keys
            .iter_mut()
            .skip(part as usize)
            .step_by(HEAP_ROUND as usize)
            .for_each(|k| *k = 0);
        let p = part as usize;
        self.part_spans[p].clear();
        self.part_views[p] = 0;
        self.dirty_parts &= !(1u16 << p);
    }

    fn forget_part_fast(&mut self, part: u32) {
        let mut idx = part as usize;
        while idx < self.ranges.0.len() {
            if let Some((shadow, from, to)) = self.ranges.0[idx].take() {
                let key = std::sync::Arc::as_ptr(&shadow) as usize;
                self.shadow_index.remove(idx as u32, key, from, to);
            }
            idx += HEAP_ROUND as usize;
        }
        self.slot_keys
            .iter_mut()
            .skip(part as usize)
            .step_by(HEAP_ROUND as usize)
            .for_each(|k| *k = 0);
    }

    fn set_fast(&mut self, slot: u32, range: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>) {
        let existing = self.ranges.0.get(slot as usize).and_then(|o| o.as_ref());
        match (existing, &range) {
            (None, None) => return,
            (Some((os, of, ot)), Some((ns, nf, nt)))
                if std::sync::Arc::as_ptr(os) == std::sync::Arc::as_ptr(ns) && of == nf && ot == nt =>
            {
                return;
            }
            _ => {}
        }
        let old = self.ranges.replace(slot, range.clone());
        match (old, range) {
            (Some((os, of, ot)), Some((ns, nf, nt))) => {
                let old_key = std::sync::Arc::as_ptr(&os) as usize;
                let new_key = std::sync::Arc::as_ptr(&ns) as usize;
                if old_key == new_key {
                    self.shadow_index.update_same_key(slot, old_key, of, ot, nf, nt);
                } else {
                    self.shadow_index.remove(slot, old_key, of, ot);
                    self.shadow_index.insert(slot, new_key, ns, nf, nt);
                }
            }
            (Some((os, of, ot)), None) => {
                let old_key = std::sync::Arc::as_ptr(&os) as usize;
                self.shadow_index.remove(slot, old_key, of, ot);
            }
            (None, Some((ns, nf, nt))) => {
                let new_key = std::sync::Arc::as_ptr(&ns) as usize;
                self.shadow_index.insert(slot, new_key, ns, nf, nt);
            }
            (None, None) => {}
        }
    }

    fn spans_fast(&mut self) -> (crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>, u32) {
        self.shadow_index.spans()
    }

    /// Emits refresh spans directly from `shadow_index` without allocating an
    /// intermediate `HashMap` or cloning every `Arc<Shadow>` twice
    /// (`VICTORY_HEAP_SWEEP_V2=1`).
    fn collect_refreshes_v2(
        &mut self,
        every: u64,
        frame: u64,
    ) -> (Vec<crate::host::aside::Refresh>, u64, usize, u32) {
        self.shadow_index.flush_dirty();
        let views = self.shadow_index.views;
        let copies = self.shadow_index.by_key.len();
        let mut found = Vec::with_capacity(copies);
        let mut bytes = 0u64;
        if every <= 1 {
            if !self.unwatched.is_empty() {
                self.unwatched.clear();
            }
            for bucket in self.shadow_index.by_key.values() {
                let (shadow, from, to) = (&bucket.item, bucket.from, bucket.to);
                bytes += to - from;
                found.push((shadow.clone(), from, to.min(from + shadow.left(from))));
            }
        } else {
            let mut next_unwatched = std::collections::HashMap::new();
            for bucket in self.shadow_index.by_key.values() {
                let (shadow, from, to) = (&bucket.item, bucket.from, bucket.to);
                bytes += to - from;
                if shadow.unwatched() {
                    let id = shadow.id();
                    if let Some(&(last, low, high)) = self.unwatched.get(&id)
                        && frame >= last
                        && frame - last < every
                        && low <= from
                        && to <= high
                    {
                        next_unwatched.insert(id, (last, low, high));
                        continue;
                    }
                    next_unwatched.insert(id, (frame, from, to));
                }
                found.push((shadow.clone(), from, to.min(from + shadow.left(from))));
            }
            self.unwatched = next_unwatched;
        }
        (found, bytes, copies, views)
    }

    fn set(&mut self, slot: u32, range: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>) {
        let p = (slot as usize) % (HEAP_ROUND as usize);
        let old = self.ranges.replace(slot, range.clone());
        match (&old, &range) {
            (None, Some(_)) => self.part_views[p] += 1,
            (Some(_), None) => self.part_views[p] -= 1,
            _ => {}
        }
        if self.dirty_parts & (1u16 << p) != 0 {
            return;
        }
        if let Some((old_shadow, old_from, old_to)) = old {
            let old_key = std::sync::Arc::as_ptr(&old_shadow) as usize;
            if let Some((new_shadow, new_from, new_to)) = &range {
                let new_key = std::sync::Arc::as_ptr(new_shadow) as usize;
                if old_key == new_key && old_from == *new_from && old_to == *new_to {
                    return;
                }
                if old_key == new_key
                    && let Some(span) = self.part_spans[p].get_mut(&old_key)
                    && span.1 < old_from
                    && old_to < span.2
                {
                    span.1 = span.1.min(*new_from);
                    span.2 = span.2.max(*new_to);
                    return;
                }
            }
            self.dirty_parts |= 1u16 << p;
            return;
        }
        if let Some((shadow, from, to)) = range {
            let key = std::sync::Arc::as_ptr(&shadow) as usize;
            let span = self.part_spans[p].entry(key).or_insert_with(|| (shadow, from, to));
            span.1 = span.1.min(from);
            span.2 = span.2.max(to);
        }
    }

    fn spans(&mut self) -> (crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>, u32) {
        let mut dirty = self.dirty_parts;
        self.dirty_parts = 0;
        while dirty != 0 {
            let p = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            let part = &mut self.part_spans[p];
            part.clear();
            let mut count = 0u32;
            for (shadow, from, to) in self.ranges.part_ranges(p as u32, HEAP_ROUND as u32) {
                count += 1;
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let span = part.entry(key).or_insert_with(|| (shadow.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            self.part_views[p] = count;
        }
        let mut spans: crate::host::ByCopy<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = Default::default();
        for part in &self.part_spans {
            for (&key, (shadow, from, to)) in part {
                let span = spans.entry(key).or_insert_with(|| (shadow.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
        }
        let views: u32 = self.part_views.iter().sum();
        (spans, views)
    }
}

impl<T> HeapRanges<T> {
    #[cfg(test)]
    fn set(&mut self, slot: u32, range: Option<(T, u64, u64)>) {
        let _ = self.replace(slot, range);
    }

    fn replace(&mut self, slot: u32, range: Option<(T, u64, u64)>) -> Option<(T, u64, u64)> {
        let slot = slot as usize;
        if range.is_none() && slot >= self.0.len() {
            return None;
        }
        if slot >= self.0.len() {
            self.0.resize_with(slot + 1, || None);
        }
        std::mem::replace(&mut self.0[slot], range)
    }

    /// Forgets the slots of one of `parts` parts
    /// (`HostHeap::buffer_slots_of`).
    fn forget_part(&mut self, part: u32, parts: u32) {
        self.0.iter_mut().skip(part as usize).step_by(parts as usize).for_each(|r| *r = None);
    }

    fn part_ranges(&self, part: u32, parts: u32) -> impl Iterator<Item = &(T, u64, u64)> {
        self.0.iter().skip(part as usize).step_by(parts as usize).flatten()
    }

    #[cfg(test)]
    fn ranges(&self) -> impl Iterator<Item = &(T, u64, u64)> {
        self.0.iter().flatten()
    }
}

#[cfg(test)]
mod heap_range_tests {
    use super::{HEAP_ROUND, HeapRanges, ShadowSpanIndex, heap_sweep_slot_unchanged};

    /// Deterministic matrix covering every lifetime, invalidation and fallback
    /// condition for `VICTORY_HEAP_SWEEP_FAST=1` incremental slot skip.
    #[test]
    fn heap_sweep_fast_skip_and_invalidation_matrix() {
        // Unchanged mirrored slot with live shadow and matching epochs skips recheck.
        assert!(heap_sweep_slot_unchanged(true, false, 0x1000_0007, 0x1000_0007, 0x1000_0007, false, false, true));
        // Previously unbacked (`None`) slot must be rechecked (handles late host-copy arrival).
        assert!(!heap_sweep_slot_unchanged(false, false, 0x1000_0007, 0x1000_0007, 0x1000_0007, false, false, true));
        // Retired / evicted / unregistered shadow must be rechecked.
        assert!(!heap_sweep_slot_unchanged(true, true, 0x1000_0007, 0x1000_0007, 0x1000_0007, false, false, true));
        // Zero cached key or changed live guest descriptor key must be rechecked.
        assert!(!heap_sweep_slot_unchanged(true, false, 0, 0x1000_0007, 0x1000_0007, false, false, true));
        assert!(!heap_sweep_slot_unchanged(true, false, 0x1000_0007, 0x2000_0007, 0x1000_0007, false, false, true));
        // Host heap quick_key mismatch (descriptor not yet mirrored) must be rechecked.
        assert!(!heap_sweep_slot_unchanged(true, false, 0x1000_0007, 0x1000_0007, 0x0, false, false, true));
        // Slot recently tabled by a draw must be rechecked (so its range is dropped).
        assert!(!heap_sweep_slot_unchanged(true, false, 0x1000_0007, 0x1000_0007, 0x1000_0007, true, false, true));
        // Slot explicitly marked written in `host.buffer_changes()` must be rechecked.
        assert!(!heap_sweep_slot_unchanged(true, false, 0x1000_0007, 0x1000_0007, 0x1000_0007, false, true, true));
        // Epoch bump (`views_forgotten_epoch` or `loose_overlap_epoch`) forces recheck.
        assert!(!heap_sweep_slot_unchanged(true, false, 0x1000_0007, 0x1000_0007, 0x1000_0007, false, false, false));
    }

    /// Descriptor record key helper rejects null handles and non-VIEW_TAG memory,
    /// and packs `(generation << 32) | index` identically to `HostHeap::mirror`.
    #[test]
    fn slot_record_key_decodes_tag_and_generation() {
        assert_eq!(crate::descriptor::slot_record_key(0), None);
        let invalid = [0xDEAD_BEEFu32, 42, 7];
        assert_eq!(crate::descriptor::slot_record_key(invalid.as_ptr() as u64), None);
        let valid = [crate::descriptor::VIEW_TAG, 42, 7];
        assert_eq!(
            crate::descriptor::slot_record_key(valid.as_ptr() as u64),
            Some((7u64 << 32) | 42)
        );
        // Out-of-bounds table entry returns false; inline CONSTANT/RAW/PLACED records return true.
        assert!(!crate::descriptor::key_is_live((1u64 << 32) | 0x0fff_ffff));
        crate::descriptor::with_live_check(|live| {
            assert!(!live((1u64 << 32) | 0x0fff_ffff));
            // KIND_SHIFT is 30 -> kind 1 (CONSTANT) in top 2 bits of generation.
            assert!(live((1u64 << 62) | 123));
        });
    }

    /// `State::bake_targets_cache` invalidates whenever targets or depth change.
    #[test]
    fn bake_targets_cache_invalidates_on_reset() {
        let mut s = super::State::default();
        assert_eq!(s.bake_targets_cache.get(), None);
        s.bake_targets_cache.set(Some(true));
        assert_eq!(s.bake_targets_cache.get(), Some(true));
        s.targets.clear();
        s.depth = 0;
        s.bake_targets_cache.set(None);
        assert_eq!(s.bake_targets_cache.get(), None);
    }

    /// Round by round every slot is looked at again once, whatever was
    /// written between, and what a slot holds is what was found last.
    #[test]
    fn every_slot_is_looked_at_again_in_a_round() {
        const SLOTS: u32 = 1000;
        let mut ranges = HeapRanges(Vec::new());
        ranges.set(7, None);
        assert_eq!(ranges.ranges().count(), 0);
        for slot in (0..SLOTS).step_by(3) {
            ranges.set(slot, Some(((), 0, 1)));
        }
        let parts = HEAP_ROUND as u32;
        for pass in 1..=HEAP_ROUND {
            let part = (pass % HEAP_ROUND) as u32;
            ranges.forget_part(part, parts);
            for slot in (0..SLOTS).step_by(3).filter(|slot| slot % parts == part) {
                assert!(ranges.0[slot as usize].is_none(), "slot {slot} not forgotten");
                ranges.set(slot, Some(((), pass, pass)));
            }
            assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize);
        }
        assert!(ranges.ranges().all(|r| r.1 != 0), "a slot not looked at in a round");
        ranges.set(3, None);
        assert_eq!(ranges.ranges().count(), SLOTS.div_ceil(3) as usize - 1);
    }

    /// 5,000-step randomized equivalence test proving `ShadowSpanIndex` matches
    /// a full brute-force scan across insert, update, shrink, shadow switch,
    /// remove, part-forget, and clear operations.
    #[test]
    fn shadow_span_index_matches_full_scan_exactly() {
        const SLOTS: usize = 256;
        const SHADOWS: usize = 16;
        let mut ranges: HeapRanges<usize> = HeapRanges(Vec::new());
        let mut idx: ShadowSpanIndex<usize> = ShadowSpanIndex::default();
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        let check = |ranges: &HeapRanges<usize>, idx: &mut ShadowSpanIndex<usize>| {
            let mut expected: std::collections::HashMap<usize, (u64, u64)> = Default::default();
            let mut exp_views = 0u32;
            for &(key, from, to) in ranges.ranges() {
                exp_views += 1;
                let e = expected.entry(key).or_insert((from, to));
                e.0 = e.0.min(from);
                e.1 = e.1.max(to);
            }
            let (got, got_views) = idx.spans();
            assert_eq!(got_views, exp_views);
            assert_eq!(got.len(), expected.len());
            for (k, (ef, et)) in expected {
                let &(item, gf, gt) = got.get(&k).expect("missing shadow key");
                assert_eq!(item, k);
                assert_eq!((gf, gt), (ef, et));
            }
        };

        for step in 0..5000 {
            let op = next() % 100;
            if op == 0 {
                ranges.0.clear();
                idx.clear();
            } else if op < 5 {
                let part = (next() % HEAP_ROUND) as u32;
                let mut i = part as usize;
                while i < ranges.0.len() {
                    if let Some((k, f, t)) = ranges.0[i].take() {
                        idx.remove(i as u32, k, f, t);
                    }
                    i += HEAP_ROUND as usize;
                }
            } else {
                let slot = (next() as usize % SLOTS) as u32;
                let new_val = if op < 30 {
                    None
                } else {
                    let key = 1 + (next() as usize % SHADOWS);
                    let a = next() % 1000;
                    let b = a + 1 + (next() % 500);
                    Some((key, a, b))
                };
                let old = ranges.replace(slot, new_val);
                match (old, new_val) {
                    (Some((ok, of, ot)), Some((nk, nf, nt))) => {
                        if ok == nk {
                            idx.update_same_key(slot, ok, of, ot, nf, nt);
                        } else {
                            idx.remove(slot, ok, of, ot);
                            idx.insert(slot, nk, nk, nf, nt);
                        }
                    }
                    (Some((ok, of, ot)), None) => idx.remove(slot, ok, of, ot),
                    (None, Some((nk, nf, nt))) => idx.insert(slot, nk, nk, nf, nt),
                    (None, None) => {}
                }
            }
            if step % 17 == 0 {
                check(&ranges, &mut idx);
            }
        }
        check(&ranges, &mut idx);
    }

    /// The spans of 4,400 copies from the ranges of 72,000 slots, as a pass
    /// makes them, by slot and from the table they were in. Run with
    /// `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn spans_of_a_pass() {
        use std::collections::HashMap;
        use std::sync::Arc;
        let copies: Vec<Arc<u64>> = (0..4400).map(Arc::new).collect();
        let (mut table, mut slots) = (HashMap::new(), HeapRanges(Vec::new()));
        for slot in 0..72_000u32 {
            let copy = &copies[slot as usize * 7919 % 4400];
            table.insert(slot, (copy.clone(), u64::from(slot), u64::from(slot) + 64));
            slots.set(slot, Some((copy.clone(), u64::from(slot), u64::from(slot) + 64)));
        }
        fn join<S: std::hash::BuildHasher + Default>(ranges: &mut dyn Iterator<Item = &(Arc<u64>, u64, u64)>) -> usize {
            let mut spans: HashMap<usize, (Arc<u64>, u64, u64), S> = HashMap::default();
            for (copy, from, to) in ranges {
                let span = spans.entry(Arc::as_ptr(copy) as usize).or_insert_with(|| (copy.clone(), *from, *to));
                span.1 = span.1.min(*from);
                span.2 = span.2.max(*to);
            }
            spans.len()
        }
        let best = |f: &mut dyn FnMut() -> usize| {
            (0..30)
                .map(|_| {
                    let t = std::time::Instant::now();
                    assert_eq!(f(), 4400);
                    t.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min)
        };
        println!(
            "{:.2} ms from the table, {:.2} ms by slot",
            best(&mut || join::<std::hash::RandomState>(&mut table.values())),
            best(&mut || join::<std::hash::BuildHasherDefault<crate::host::AddressHash>>(&mut slots.ranges())),
        );
    }
}

/// Textures brought up to date for shaders that pick them by index
/// ([`State::heap_textures`]), the bytes of their memory, and the slots
/// still waiting.
pub(crate) static HEAP_TEXTURES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURE_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_WAITING: AtomicU64 = AtomicU64::new(0);
/// Passes that made no texture because the card had no room
/// (`crate::resource::room`), for the memory line.
pub(crate) static HEAP_TEXTURES_FULL: AtomicU64 = AtomicU64::new(0);

/// Frames after a whole upload of a texture picked by index at which its
/// memory is looked at again, each counted from the look before.
const RECHECK_FRAMES: [u64; 5] = [4, 12, 40, 120, 400];

/// Frames between further looks at a slot found changed after its upload
/// (`most`, the frames of about four seconds, over four; 4 at least).
/// `VICTORY_RECHECK_TAIL=0`: none, it is looked at no more, as before.
fn recheck_tail(most: u64) -> u64 {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("VICTORY_RECHECK_TAIL").is_none_or(|v| v != "0")) { (most / 4).max(4) } else { 0 }
}

/// Bytes a frame's looks again may read whole, past the fingerprint
/// ([`look_again`]): `VICTORY_RECHECK_WHOLE_MB`, 8 MiB by default; 0: none,
/// the fingerprint alone, as before; none either with
/// `VICTORY_TEXTURE_SAME=0` (`crate::texture::same_asked`).
fn whole_look_bytes() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if !crate::texture::same_asked() {
        return 0;
    }
    *MB.get_or_init(|| {
        std::env::var("VICTORY_RECHECK_WHOLE_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8)
    }) << 20
}

/// The frame [`WHOLE_LOOK_SPENT`] counts, and the bytes read and the
/// nanoseconds taken in it by whole looks.
static WHOLE_LOOK_SPENT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Since the start: whole looks made, the bytes they read, their
/// nanoseconds, the changes they found that the fingerprint had not, and
/// looks that read no more than the fingerprint for the frame's budget.
pub(crate) static HEAP_TEXTURES_WHOLE: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`whole_look_fits`] for this frame (`size` 0: asked before the bytes
/// are known); a refusal counted while whole looks are on.
fn whole_look_room(frame: u64, size: u64) -> bool {
    let spent = WHOLE_LOOK_SPENT.each_ref().map(|n| n.load(Ordering::Relaxed));
    let most = whole_look_bytes();
    let room = whole_look_fits(spent, frame, size, most);
    if !room && most > 0 {
        HEAP_TEXTURES_WHOLE[4].fetch_add(1, Ordering::Relaxed);
    }
    room
}

/// A whole look in frame `frame` read `bytes` and took `took`.
fn whole_look_spent(frame: u64, bytes: u64, took: std::time::Duration) {
    let s = &WHOLE_LOOK_SPENT;
    let nanos = took.as_nanos() as u64;
    if s[0].swap(frame, Ordering::Relaxed) != frame {
        s[1].store(0, Ordering::Relaxed);
        s[2].store(0, Ordering::Relaxed);
    }
    s[1].fetch_add(bytes, Ordering::Relaxed);
    s[2].fetch_add(nanos, Ordering::Relaxed);
    for (count, n) in HEAP_TEXTURES_WHOLE.iter().zip([1, bytes, nanos]) {
        count.fetch_add(n, Ordering::Relaxed);
    }
}

/// What the host copy of the texture a slot's view shows was filled from
/// ([`crate::texture::held_digest`]), as the pass finds that texture.
fn held_of(view: &View) -> Option<(*const u8, usize, crate::texture::Digest)> {
    match view {
        View::Placed(false, resource, desc) if resource[0] != 1 => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            let texture = crate::resource::texture_at(address, resource)?;
            crate::texture::held_digest(texture, crate::resource::first_mip_for(resource, desc))
        }
        View::Shader(object, _) => crate::texture::held_digest(*object as This, 0),
        _ => None,
    }
}

/// Looks at a slot uploaded whole again: `None` if nothing changed, `Some` if
/// memory changed, by the fingerprint of `[at, at + len)` against `print`
/// (`false`), or else in any of the bytes its host copy was filled from
/// (`true`), when `whole` names them (memory, bytes, their digest then).
/// The fingerprint reads 48 KiB at three places: a glyph the title writes
/// into the rest of a 5 MB atlas changes none of them.
fn look_again(
    at: u64,
    len: u64,
    print: u64,
    whole: impl FnOnce() -> Option<(*const u8, usize, crate::texture::Digest)>,
) -> Option<bool> {
    if crate::texture::fingerprint(at, len) != print {
        return Some(false);
    }
    let (memory, size, held) = whole()?;
    (crate::texture::holds_still(memory, size, held) == Some(false)).then_some(true)
}

/// Looks at uploaded textures picked by index that found the memory as it
/// was, and that found it changed (uploaded again), since the start.
pub(crate) static HEAP_TEXTURES_RECHECKED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// Uploads of textures already on the card made while it had no room for
/// new ones, since the start.
pub(crate) static HEAP_TEXTURES_REUPLOADED_FULL: AtomicU64 = AtomicU64::new(0);

/// Whether a pass over the textures picked by index on a full card holds
/// back the slots that need a new host copy (`VICTORY_FULL_CARD_PASS=0`:
/// no, as before: they stay due, each pass looks at the same ones again
/// and stops at the 257th). Held back, such a slot is looked at again
/// after about four seconds or as soon as the card has room, and the pass
/// goes on to the slots behind it: the ones whose host copy exists and
/// only wants bringing up to date, and the ones whose memory went (letting
/// their host copies go is what makes room). What is uploaded while the
/// card has room is the same either way.
fn full_card_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FULL_CARD_PASS").is_none_or(|v| v != "0"))
}

/// Whether a texture that has its host copy is still brought up to date
/// while the card has no room for new ones (`VICTORY_REUPLOAD_WHEN_FULL=0`:
/// no).
fn reupload_when_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REUPLOAD_WHEN_FULL").is_none_or(|v| v != "0"))
}

/// Whether textures picked by index are looked at again after their upload
/// (`VICTORY_HEAP_RECHECK=0`: no).
fn heap_recheck() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_RECHECK").is_none_or(|v| v != "0"))
}
/// Times a placed texture's slot was passed over because its memory is not
/// mapped.
pub(crate) static HEAP_TEXTURES_SAME: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_TEXTURES_AWAY: AtomicU64 = AtomicU64::new(0);
/// Slots the pass found up to date already: their texture is uploaded by
/// the draws that read it through a table (it has a staging buffer).
pub(crate) static HEAP_TEXTURES_TABLED: AtomicU64 = AtomicU64::new(0);
/// Frames at most between two looks at a slot uploaded in part
/// (`VICTORY_FAIR_DUE=2`).
const PART_LOOK_FRAMES: u64 = 8;
/// The queue of textures picked by index at the last pass
/// (`TextureQueue::census`): slots in it, due, waiting for their memory,
/// uploaded in part, oldest due wait, plus fresh/shown/partly counts.
pub(crate) static HEAP_TEXTURES_QUEUE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Since the start: looks at a slot uploaded in part that found no more of
/// its memory mapped; uploads of textures not all mapped; and of those,
/// the ones whose first page was not there (asked by the first page alone,
/// as before, they counted as not there at all).
pub(crate) static HEAP_TEXTURES_PARTLY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Nanoseconds in the pass over textures picked by index, since the last
/// 5-second line: looking again, mapped bytes, unchanged check, staging,
/// whole loop, making host copies, making slots' views.
pub(crate) static HEAP_TEXTURE_NANOS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// `f`'s result, its time added to [`HEAP_TEXTURE_NANOS`]' place `slot`.
fn timed<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_NANOS[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Nanoseconds of the rest of the pass over textures picked by index, since
/// the last 5-second line: queue tells, records, fingerprints, copy queue
/// ahead, slots shown, staged whole check, other checks, work before loop.
pub(crate) static HEAP_TEXTURE_REST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place `slot`.
fn rest<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_REST[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Slots taken by the pass over textures picked by index since the last
/// 5-second line, by outcome ([`slot_outcome`]).
pub(crate) static HEAP_TEXTURE_SLOTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Places of [`HEAP_TEXTURE_SLOTS`].
mod slot_outcome {
    pub(super) const TAKEN: usize = 0;
    pub(super) const UNCHANGED: usize = 1;
    pub(super) const AWAY: usize = 2;
    pub(super) const NO_MORE: usize = 3;
    pub(super) const NOTHING: usize = 4;
    pub(super) const HELD: usize = 5;
    pub(super) const SAME: usize = 6;
    pub(super) const AHEAD: usize = 7;
    pub(super) const LISTED: usize = 8;
    pub(super) const TABLED: usize = 9;
}

fn outcome(which: usize) {
    HEAP_TEXTURE_SLOTS[which].fetch_add(1, Ordering::Relaxed);
}

/// Whether the pass over textures picked by index tells the queue what came
/// of its slots a batch at a time ([`Tells`]), and takes what the queue
/// knows of a slot looked at again with the slots due
/// (`HostHeap::texture_slots_due_known`; `VICTORY_QUEUE_BATCH=0`: each told
/// and asked at its turn, a take of the queue's lock each, as before).
fn queue_batch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_BATCH").is_none_or(|v| v != "0"))
}

/// Batches what the pass found of slots it took (`HostHeap::texture_slots_told`).
/// With [`queue_batch`] off, each is told at once.
struct Tells<'a> {
    host: &'a crate::descriptor::host::HostHeap,
    told: Vec<(u32, u64, u64, crate::descriptor::host::Told)>,
}

impl Tells<'_> {
    const BATCH: usize = 16;

    fn tell(&mut self, index: u32, write: u64, what: crate::descriptor::host::Told) {
        use crate::descriptor::host::Told;
        let host = self.host;
        if !queue_batch() {
            rest(0, || match what {
                Told::Done(again) => host.texture_slot_done(index, write, again),
                Told::Recheck(due, at, print, looks, uploaded) => {
                    host.texture_slot_recheck(index, write, due, at, print, looks, uploaded);
                }
                Told::Later(frame, most) => host.texture_slot_later(index, write, frame, most),
                Told::Held(due) => host.texture_slot_held(index, write, due),
            });
            return;
        }
        self.told.push((index, write, crate::frame::current(), what));
        if self.told.len() >= Self::BATCH {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if !self.told.is_empty() {
            let host = self.host;
            rest(0, || host.texture_slots_told(&mut self.told));
        }
    }
}

impl Drop for Tells<'_> {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Of [`HEAP_TEXTURE_REST`]' place 4 (slots shown): [ns made, ns after, ns
/// flipped, made, after, flipped].
pub(crate) static HEAP_TEXTURE_SHOWN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `f`'s result, its time added to [`HEAP_TEXTURE_REST`]' place 4 and to
/// [`HEAP_TEXTURE_SHOWN`]' place `which`.
fn shown<T>(which: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    let ns = started.elapsed().as_nanos() as u64;
    HEAP_TEXTURE_REST[4].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[which].fetch_add(ns, Ordering::Relaxed);
    HEAP_TEXTURE_SHOWN[3 + which].fetch_add(1, Ordering::Relaxed);
    out
}

/// Slots with nothing to bring up to date: host-written objects, no texture,
/// host-owned placed textures, and of all these, the ones made at once.
pub(crate) static HEAP_TEXTURE_NOTHING: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Of [`HEAP_TEXTURE_REST`]' place 7 (work before the passes' loops), in
/// nanoseconds: slots made due, views remade/flipped, taking slots due.
pub(crate) static HEAP_TEXTURE_BEFORE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `f`'s result, its time added to [`HEAP_TEXTURE_BEFORE`]' place `slot`.
fn before<T>(slot: usize, f: impl FnOnce() -> T) -> T {
    let started = std::time::Instant::now();
    let out = f();
    HEAP_TEXTURE_BEFORE[slot].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    out
}

/// Passes since the last 5-second line by kind (frame, early, bake), their
/// loops' nanoseconds by kind, and stops at time / bytes.
pub(crate) static HEAP_TEXTURE_PASSES: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// The frame [`PASS_FRAME_NANOS`] counts for, and the nanoseconds its runs
/// of the pass over textures picked by index took ([`texspk_pass_ms`]).
static PASS_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
static PASS_FRAME_NANOS: AtomicU64 = AtomicU64::new(0);

/// The milliseconds a frame's runs of the pass over textures picked by index
/// may take together (`VICTORY_TEXSPK_PASS_MS`, unset: off).
fn texspk_pass_ms() -> Option<u64> {
    static MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_TEXSPK_PASS_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&ms| ms > 0)
            .map(|ms| ms.min(1000))
    })
}

/// Logs the 5-second timing and outcome breakdown of the bindless texture
/// pass, whole-look rechecks, and descriptor lock waits (`host.rs`).
pub(crate) fn log_heap_texture_stats() {
    let [looks, mapped, same, staged, all, made, views] =
        [0, 1, 2, 3, 4, 5, 6].map(|i| HEAP_TEXTURE_NANOS[i].swap(0, Ordering::Relaxed) / 1_000_000);
    let rest_ms = all.saturating_sub(looks + mapped + same + staged + made + views);
    let parts = HEAP_TEXTURE_REST.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
    let waits = crate::descriptor::LOCK_WAITS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
    let passes = HEAP_TEXTURE_PASSES.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let slots = HEAP_TEXTURE_SLOTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if all > 0 {
        tracing::info!(
            "the pass over textures picked by index, in the last 5 seconds: {all} ms in all, of them {looks} ms looking \
             again at slots uploaded whole, {mapped} ms asking what of a texture's memory is mapped, {same} ms asking \
             whether a host copy holds what memory holds, {made} ms making host copies (creation and residency), \
             {views} ms making the slots' views, {staged} ms staging uploads, {rest_ms} ms the rest; uploaded since the start: \
             {} textures, {} MB",
            HEAP_TEXTURES.load(Ordering::Relaxed),
            HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20
        );
    }
    let [whole, read, nanos, found, past] = HEAP_TEXTURES_WHOLE.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    if whole + past > 0 {
        tracing::info!(
            "whole looks again at textures picked by index in the last 5 seconds: {whole} made, {} MB read in \
             {:.1} ms, {found} changes found that the fingerprint did not see, {past} looks left to the \
             fingerprint by the frame's budget (VICTORY_RECHECK_WHOLE_MB of bytes, and a start budget \
             of 1 ms: a frame spends up to 1 ms plus one look)",
            read >> 20,
            nanos as f64 / 1e6
        );
    }
    if all > 0 || parts[7] > 0 {
        let [queue, records, prints, ahead, shown_ms, whole_ms, checks, before_ms] = parts;
        let [n_frame, n_early, n_bake, t_frame, t_early, t_bake, at_time, at_bytes] = passes;
        tracing::info!(
            "the pass over textures picked by index, its rest in the last 5 seconds: {queue} ms telling the queue \
             what came of each slot, {records} ms reading the slots' records, {prints} ms fingerprints after uploads \
             and looks that found the host copy the same, {ahead} ms handing first uploads to the copy queue ahead, \
             {shown_ms} ms slots shown after their upload, flipped or made at once, {whole_ms} ms asking whether a staged \
             texture's memory is all there, {checks} ms other checks, {} ms not told apart; waited for locks: the \
             queue's {} ms by the pass ({} ms by other threads), the views' {} ms by the pass ({} ms by other threads); \
             {before_ms} ms before the passes' loops (not in the line above); passes: {n_frame} the frame's ({} ms), \
             {n_early} early ({} ms), {n_bake} before bakes ({} ms), {at_time} stopped at their time, {at_bytes} at their \
             bytes; slots taken {}: {} looked at again and unchanged, {} memory not there, {} no more of it there, \
             {} nothing to bring up to date, {} held back for room, {} the same as their host copy, {} uploaded \
             ahead, {} uploaded in the pass's list, {} read through tables",
            rest_ms.saturating_sub(queue + records + prints + ahead + shown_ms + whole_ms + checks),
            waits[0],
            waits[1],
            waits[2],
            waits[3],
            t_frame / 1_000_000,
            t_early / 1_000_000,
            t_bake / 1_000_000,
            slots[0],
            slots[1],
            slots[2],
            slots[3],
            slots[4],
            slots[5],
            slots[6],
            slots[7],
            slots[8],
            slots[9],
        );
    }
    let shown_s = HEAP_TEXTURE_SHOWN.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let nothing = HEAP_TEXTURE_NOTHING.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let ahead_of = HEAP_TEXTURE_BEFORE.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
    if all > 0 || parts[7] > 0 {
        let [made_ns, after_ns, flipped_ns, made_n, after_n, flipped_n] = shown_s;
        let [due_by_memory, remade, due_list] = ahead_of;
        tracing::info!(
            "the pass over textures picked by index, its parts in the last 5 seconds: slots shown: {} ms made at \
             once ({made_n}), {} ms shown after their upload ({after_n}), {} ms flipped ({flipped_n}); nothing to bring \
             up to date: {} views of textures the host writes, {} without a texture, {} the host's own texture, {} of \
             them made at once; before the loops: {due_by_memory} ms making slots due, {remade} ms views made again \
             and slots flipped, {due_list} ms taking the slots due, {} ms the rest",
            made_ns / 1_000_000,
            after_ns / 1_000_000,
            flipped_ns / 1_000_000,
            nothing[0],
            nothing[1],
            nothing[2],
            nothing[3],
            parts[7].saturating_sub(due_by_memory + remade + due_list)
        );
    }
}
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// Marks the last traced draw as not run on the host.
#[cfg(feature = "diagnostics")]
fn dropped(pipeline: usize) {
    crate::pipeline::note_drop(pipeline as This);
    if let Some(last) = FRAME.lock().unwrap_or_else(|e| e.into_inner()).last_mut() {
        last.push_str(" DROPPED");
    }
}

/// Dispatches run on the host so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}

/// What a render target or depth view of the host is made from: the host
/// texture, and [`crate::descriptor::RtvRecord::key`].
type TargetKey = (usize, (usize, [u32; 7]));

/// The host address of a root view: its buffer's host copy, or for a
/// constant buffer not 256-byte aligned there (the console needs 16) a
/// copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end), other views as all that is left of their
/// buffer. (They were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
/// streams of a cutscene frame reach further, and what lay past the first
/// megabyte was never brought up to date - meshes without bodies, exploded
/// triangles. `VICTORY_ROOT_VIEW_MB` sets a limit again.)
fn root_view(list: &HostList, address: u64, srv: bool) -> Option<u64> {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        std::env::var("VICTORY_ROOT_VIEW_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map_or(u64::MAX, |mb| mb << 20)
    });
    let shadow = crate::shadow::find(address, 1)?;
    let len = shadow
        .left(address)
        .min(if srv { limit } else { 1 << 16 });
    let gpu = shadow.gpu(address);
    if srv || gpu % 256 == 0 {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        crate::book::root(gpu, len);
        return Some(gpu);
    }
    list.fill_scratch(address as *const u8, len)
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The pass over the buffer views of `heap` that shaders pick by index
/// ([`State::heap_buffers`]): their host slots are made, and the host copies
/// they show are to be refreshed.
fn heap_buffer_pass(heap: &crate::descriptor::Heap, host: &crate::descriptor::host::HostHeap, frame: u64) -> Vec<crate::host::aside::Refresh> {
    let started = std::time::Instant::now();
    // Per host heap: the host copy and range each slot's buffer view
    // reads, kept from pass to pass. Only the slots written since the
    // last pass are looked at again (83,000 slots a pass otherwise, 0.1 s
    // at best); all of them every 16 passes, because a view of a
    // released resource goes stale without a write, and a slot written
    // before its memory had a host copy is only made then.
    let mut kept = host.buffer_sweep.lock().unwrap_or_else(|e| e.into_inner());
    let changed = host.buffer_changes();
    let changed_len = changed.len() as u64;
    let all = kept.passes == 0 || (kept.passes.is_multiple_of(HEAP_ROUND) && !heap_spread());
    let sweep_v2 = crate::descriptor::heap_sweep_v2() && !crate::picked::on();
    let fast_sweep = (crate::host::heap_sweep_fast() || sweep_v2) && !crate::picked::on();
    let cur_epochs = (
        crate::descriptor::views_forgotten_epoch(),
        crate::host::loose_overlap_epoch(),
    );
    let cur_copies_inv = if sweep_v2 {
        crate::host::copies_invalidated_epoch()
    } else {
        0
    };
    let part = (kept.passes % HEAP_ROUND) as u32;
    let mut incremental_skip = false;
    let mut skipped_slots = 0u64;
    let slots = if all {
        kept.clear_all();
        if fast_sweep {
            kept.part_epochs = [cur_epochs; HEAP_ROUND as usize];
        }
        if sweep_v2 {
            kept.part_stale_epoch = [cur_copies_inv; HEAP_ROUND as usize];
        }
        host.buffer_slots()
    } else if heap_spread() {
        let part_ep = kept.part_epochs[part as usize];
        let loose_ok = fast_sweep && part_ep.1 == cur_epochs.1;
        if loose_ok && sweep_v2 {
            incremental_skip = true;
            let need_live_check = part_ep.0 != cur_epochs.0;
            let need_stale_check = kept.part_stale_epoch[part as usize] != cur_copies_inv;
            let part_slots = host.buffer_slots_of::<{ HEAP_ROUND as u32 }>(part);
            let mut changed_sorted = changed;
            if !changed_sorted.windows(2).all(|w| w[0] < w[1]) {
                changed_sorted.sort_unstable();
                changed_sorted.dedup();
            }
            let layout = heap.layout();
            let slot_handle = |index: u32| -> Option<u64> {
                let (start, step, count) = layout?;
                (index < count).then(|| start + u64::from(index) * step)
            };
            let mut to_look = Vec::with_capacity(changed_sorted.len() + 64);
            let mut tabled_clear = Vec::new();
            let mut table_live_check: Vec<(u32, u64)> = Vec::new();
            let mut table_chg_check: Vec<(u32, u64, u64, u64, bool, bool)> = Vec::new();
            for &index in &part_slots {
                if host.copied_tabled(index, frame) {
                    if kept.key_of(index) != 0 {
                        tabled_clear.push(index);
                    }
                    skipped_slots += 1;
                    continue;
                }
                let cached_key = kept.key_of(index);
                if cached_key == 0 {
                    to_look.push(index);
                    continue;
                }
                if need_stale_check {
                    let stale = kept
                        .ranges
                        .0
                        .get(index as usize)
                        .and_then(|o| o.as_ref())
                        .is_none_or(|(s, _, _)| s.is_stale());
                    if stale {
                        to_look.push(index);
                        continue;
                    }
                }
                if host.quick_key(index) != cached_key {
                    to_look.push(index);
                    continue;
                }
                let live_key = slot_handle(index)
                    .and_then(crate::descriptor::slot_record_key)
                    .unwrap_or(0);
                if live_key != cached_key {
                    to_look.push(index);
                    continue;
                }
                if need_live_check && (live_key >> 62) == 0 {
                    table_live_check.push((index, live_key));
                } else {
                    skipped_slots += 1;
                }
            }
            let mut p_i = 0usize;
            for &index in &changed_sorted {
                if index % (HEAP_ROUND as u32) == part {
                    while p_i < part_slots.len() && part_slots[p_i] < index {
                        p_i += 1;
                    }
                    if p_i < part_slots.len() && part_slots[p_i] == index {
                        continue;
                    }
                }
                let copied_tabled = host.copied_tabled(index, frame);
                let cached_key = kept.key_of(index);
                if copied_tabled {
                    if cached_key != 0 {
                        tabled_clear.push(index);
                    }
                    skipped_slots += 1;
                    continue;
                }
                let live_key = slot_handle(index)
                    .and_then(crate::descriptor::slot_record_key)
                    .unwrap_or(0);
                if live_key == 0 {
                    let action = heap_sweep_v2_changed_action(
                        false,
                        0,
                        cached_key,
                        0,
                        host.shows_none(index),
                        heap.is_sync_nonbuf(index),
                        false,
                        false,
                        None,
                    );
                    match action {
                        ChangedSlotAction::SkipClearCached => {
                            if cached_key != 0 {
                                tabled_clear.push(index);
                            }
                            skipped_slots += 1;
                        }
                        ChangedSlotAction::SkipKeepCached => skipped_slots += 1,
                        ChangedSlotAction::Look => to_look.push(index),
                    }
                    continue;
                }
                let quick_key = host.quick_key(index);
                let slot_part = (index % (HEAP_ROUND as u32)) as usize;
                let slot_ep = kept.part_epochs[slot_part];
                let loose_matches = slot_ep.1 == cur_epochs.1;
                let shadow_stale = if cached_key == live_key
                    && quick_key == live_key
                    && loose_matches
                    && kept.part_stale_epoch[slot_part] != cur_copies_inv
                {
                    kept.ranges
                        .0
                        .get(index as usize)
                        .and_then(|o| o.as_ref())
                        .is_none_or(|(s, _, _)| s.is_stale())
                } else {
                    false
                };
                match crate::descriptor::key_buffer_kind(live_key) {
                    crate::descriptor::KeyBufferKind::Buffer => {
                        let action = heap_sweep_v2_changed_action(
                            false,
                            live_key,
                            cached_key,
                            quick_key,
                            false,
                            false,
                            shadow_stale,
                            loose_matches,
                            Some(true),
                        );
                        match action {
                            ChangedSlotAction::SkipKeepCached => skipped_slots += 1,
                            ChangedSlotAction::SkipClearCached => {
                                if cached_key != 0 {
                                    tabled_clear.push(index);
                                }
                                skipped_slots += 1;
                            }
                            ChangedSlotAction::Look => to_look.push(index),
                        }
                    }
                    crate::descriptor::KeyBufferKind::NonBuffer => {
                        let shows_none = quick_key == 0 && host.shows_none(index);
                        let sync_nonbuf = shows_none && heap.is_sync_nonbuf(index);
                        let action = heap_sweep_v2_changed_action(
                            false,
                            live_key,
                            cached_key,
                            quick_key,
                            shows_none,
                            sync_nonbuf,
                            false,
                            false,
                            Some(false),
                        );
                        match action {
                            ChangedSlotAction::SkipClearCached => {
                                if cached_key != 0 {
                                    tabled_clear.push(index);
                                }
                                skipped_slots += 1;
                            }
                            ChangedSlotAction::SkipKeepCached => skipped_slots += 1,
                            ChangedSlotAction::Look => to_look.push(index),
                        }
                    }
                    crate::descriptor::KeyBufferKind::TableEntry => {
                        if cached_key == live_key
                            && quick_key == live_key
                            && loose_matches
                            && !shadow_stale
                            && slot_ep.0 == cur_epochs.0
                        {
                            skipped_slots += 1;
                        } else {
                            table_chg_check.push((
                                index,
                                live_key,
                                cached_key,
                                quick_key,
                                shadow_stale,
                                loose_matches,
                            ));
                        }
                    }
                }
            }
            if !table_live_check.is_empty() || !table_chg_check.is_empty() {
                crate::descriptor::with_table_entry_check(|check| {
                    for (index, live_key) in table_live_check {
                        if check(live_key) == crate::descriptor::TableEntryState::LiveBuffer {
                            skipped_slots += 1;
                        } else {
                            to_look.push(index);
                        }
                    }
                    for (index, live_key, cached_key, quick_key, shadow_stale, loose_matches) in table_chg_check {
                        let is_live_buffer = match check(live_key) {
                            crate::descriptor::TableEntryState::LiveBuffer => Some(true),
                            crate::descriptor::TableEntryState::LiveNonBuffer => Some(false),
                            crate::descriptor::TableEntryState::Dead => None,
                        };
                        let shows_none =
                            is_live_buffer != Some(true) && quick_key != live_key && host.shows_none(index);
                        let sync_nonbuf = shows_none && heap.is_sync_nonbuf(index);
                        match heap_sweep_v2_changed_action(
                            false,
                            live_key,
                            cached_key,
                            quick_key,
                            shows_none,
                            sync_nonbuf,
                            shadow_stale,
                            loose_matches,
                            is_live_buffer,
                        ) {
                            ChangedSlotAction::SkipKeepCached => skipped_slots += 1,
                            ChangedSlotAction::SkipClearCached => {
                                if cached_key != 0 {
                                    tabled_clear.push(index);
                                }
                                skipped_slots += 1;
                            }
                            ChangedSlotAction::Look => to_look.push(index),
                        }
                    }
                });
            }
            for index in tabled_clear {
                kept.set_fast(index, None);
                kept.set_key(index, 0);
            }
            kept.part_epochs[part as usize] = cur_epochs;
            kept.part_stale_epoch[part as usize] = cur_copies_inv;
            to_look
        } else if loose_ok {
            incremental_skip = true;
            let need_live_check = part_ep.0 != cur_epochs.0;
            let part_slots = host.buffer_slots_of::<{ HEAP_ROUND as u32 }>(part);
            let mut changed_sorted = changed;
            changed_sorted.sort_unstable();
            changed_sorted.dedup();
            let mut to_look = Vec::with_capacity(changed_sorted.len() + 64);
            let mut tabled_clear = Vec::new();
            let mut scan = |is_live: &dyn Fn(u64) -> bool| {
                let mut chg_i = 0usize;
                for &index in &part_slots {
                    while chg_i < changed_sorted.len() && changed_sorted[chg_i] < index {
                        chg_i += 1;
                    }
                    let copied_tabled = host.copied_tabled(index, frame);
                    let cached = kept.ranges.0.get(index as usize).and_then(|o| o.as_ref());
                    if copied_tabled {
                        if cached.is_some() {
                            tabled_clear.push(index);
                        }
                        skipped_slots += 1;
                        continue;
                    }
                    let in_changed = chg_i < changed_sorted.len() && changed_sorted[chg_i] == index;
                    let (has_range, shadow_stale) = match cached {
                        Some((s, _, _)) => (true, s.is_stale()),
                        None => (false, false),
                    };
                    let cached_key = kept.key_of(index);
                    let live_key = heap
                        .handle(index)
                        .and_then(crate::descriptor::slot_record_key)
                        .unwrap_or(0);
                    let quick_key = host.quick_key(index);
                    let view_live = !need_live_check || (live_key != 0 && is_live(live_key));
                    if heap_sweep_slot_unchanged(
                        has_range,
                        shadow_stale,
                        cached_key,
                        live_key,
                        quick_key,
                        copied_tabled,
                        in_changed,
                        view_live,
                    ) {
                        skipped_slots += 1;
                    } else {
                        to_look.push(index);
                    }
                }
            };
            if need_live_check {
                crate::descriptor::with_live_check(|live| scan(live));
            } else {
                scan(&|_| true);
            }
            for &index in &changed_sorted {
                if index % (HEAP_ROUND as u32) != part {
                    if host.copied_tabled(index, frame) {
                        if kept.ranges.0.get(index as usize).is_some_and(|o| o.is_some()) {
                            tabled_clear.push(index);
                        }
                        skipped_slots += 1;
                    } else {
                        to_look.push(index);
                    }
                }
            }
            for index in tabled_clear {
                kept.set_fast(index, None);
                kept.set_key(index, 0);
            }
            kept.part_epochs[part as usize] = cur_epochs;
            to_look
        } else {
            // The written ones, and this pass's part of the others (deduplicated so
            // slots in both `part` and `changed` are not looked up twice).
            if fast_sweep {
                kept.forget_part_fast(part);
                kept.part_epochs[part as usize] = cur_epochs;
                if sweep_v2 {
                    kept.part_stale_epoch[part as usize] = cur_copies_inv;
                }
            } else {
                kept.forget_part(part);
            }
            let mut slots = host.buffer_slots_of::<{ HEAP_ROUND as u32 }>(part);
            if !changed.is_empty() {
                slots.extend(changed);
                slots.sort_unstable();
                slots.dedup();
            }
            slots
        }
    } else {
        changed
    };
    kept.passes += 1;
    let looked_slots = slots.len() as u64;
    let split_on = thin_split_on();
    let after_scan = split_on.then(std::time::Instant::now);
    let look_stats = [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ];
    // Whether the device was there before the pass: a view that removes
    // it is named below.
    static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
    let mut unordered = Vec::new();
    /// The title's heap, for the threads that look.
    struct Shared<'a>(&'a crate::descriptor::Heap);
    // SAFETY: a heap is free-threaded (its methods are called by any thread of
    // the title's), and it lives until all of them have looked.
    unsafe impl Sync for Shared<'_> {}
    impl Shared<'_> {
        fn handle(&self, index: u32) -> Option<u64> {
            self.0.handle(index)
        }
    }
    let heap = Shared(heap);
    // What a slot of the title's shows: its copy and range, whether it is an
    // unordered view, and the exact record key mirrored.
    let look = |index: u32| {
        // A draw's table's: the draw brings what it reads up to date.
        if host.copied_tabled(index, frame) {
            if split_on {
                look_stats[2].fetch_add(1, Ordering::Relaxed);
            }
            return None;
        }
        let Some((view, key, made_now)) = heap
            .handle(index)
            .and_then(|handle| host.mirror_for_buffer_pass(index, handle))
        else {
            if split_on {
                look_stats[2].fetch_add(1, Ordering::Relaxed);
            }
            return None;
        };
        if split_on {
            look_stats[usize::from(!made_now)].fetch_add(1, Ordering::Relaxed);
        }
        // The copy the slot shows (`buffer_copy`), not the one the
        // view's range alone would find.
        let (shadow, address, len) = crate::descriptor::host::buffer_copy(&view)?;
        #[cfg(feature = "diagnostics")]
        if host.shows(index, &shadow.buffer) == Some(false) {
            HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
        }
        let written = crate::picked::on() && view_kind(&view) == Some(ResourceType::Uav);
        Some(((shadow, address, address + len), written, key))
    };
    // Some slots at a time, on several threads.
    const AT_A_TIME: usize = 256;
    if incremental_skip && slots.len() <= AT_A_TIME {
        for &index in &slots {
            let shows = look(index);
            let (range, key) = match shows {
                Some((range, written, key)) => {
                    if written {
                        unordered.push(range.clone());
                    }
                    (Some(range), key)
                }
                None => (None, 0),
            };
            if fast_sweep {
                kept.set_fast(index, range);
                kept.set_key(index, key);
            } else {
                kept.set(index, range);
            }
        }
    } else {
        let parts: Vec<&[u32]> = slots.chunks(AT_A_TIME).collect();
        let found: Vec<std::sync::OnceLock<Vec<_>>> = parts.iter().map(|_| Default::default()).collect();
        crate::land::each_view(false, parts.len(), &|n| {
            let looked: Vec<_> = parts[n]
                .iter()
                .map(|&index| (index, look(index)))
                .collect();
            // (After each piece while the device lives: a cheap query.)
            if alive
                && let Some(why) = crate::descriptor::host::device_removed()
                && !GONE.swap(true, Ordering::Relaxed)
            {
                let last: Vec<String> = parts[n]
                    .iter()
                    .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                    .map(|s| s.chars().take(200).collect())
                    .collect();
                tracing::error!(why, "the host device went while buffer views of the heap were made; perhaps one of: {last:#?}");
                crate::host::log_removal_context();
            }
            let _ = found[n].set(looked);
        });
        for (index, shows) in found.into_iter().filter_map(std::sync::OnceLock::into_inner).flatten() {
            let (range, key) = match shows {
                Some((range, written, key)) => {
                    if written {
                        unordered.push(range.clone());
                    }
                    (Some(range), key)
                }
                None => (None, 0),
            };
            if fast_sweep {
                kept.set_fast(index, range);
                kept.set_key(index, key);
            } else {
                kept.set(index, range);
            }
        }
    }
    let after_look = split_on.then(std::time::Instant::now);
    if crate::picked::on() {
        crate::picked::shown(unordered, all);
    }
    #[cfg(feature = "diagnostics")]
    let looked = std::time::Instant::now();
    static EVERY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| {
        std::env::var("VICTORY_UNWATCHED_FRAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    });
    let (found, bytes, copies, views) = if sweep_v2 {
        kept.collect_refreshes_v2(every, frame)
    } else {
        // Per host copy, the span its picked views cover (merged from the cached
        // per-part spans rather than rescanning every slot in `ranges`).
        let (spans, views) = if fast_sweep { kept.spans_fast() } else { kept.spans() };
        let bytes: u64 = spans.values().map(|s| s.2 - s.1).sum();
        let copies = spans.len();
        let mut found = Vec::with_capacity(copies);
        let mut next_unwatched = std::collections::HashMap::new();
        for (shadow, from, to) in spans.values() {
            if every > 1 && shadow.unwatched() {
                let id = shadow.id();
                if let Some(&(last, low, high)) = kept.unwatched.get(&id)
                    && frame >= last && frame - last < every && low <= *from && *to <= high
                {
                    next_unwatched.insert(id, (last, low, high));
                    continue;
                }
                next_unwatched.insert(id, (frame, *from, *to));
            }
            found.push((shadow.clone(), *from, (*to).min(*from + shadow.left(*from))));
        }
        kept.unwatched = next_unwatched;
        (found, bytes, copies, views)
    };
    drop(kept);
    #[cfg(feature = "diagnostics")]
    let refreshed = std::time::Instant::now();
    let after_spans = split_on.then(std::time::Instant::now);
    crate::watch::look_at_holes();
    if let (Some(t_scan), Some(t_look), Some(t_spans)) = (after_scan, after_look, after_spans) {
        let end = std::time::Instant::now();
        HEAP_SWEEP_SPLIT[0].fetch_add(looked_slots, Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[1].fetch_add(skipped_slots, Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[2].fetch_add((end - started).as_nanos() as u64, Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[3].fetch_add(changed_len, Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[4].fetch_add((t_scan - started).as_nanos() as u64, Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[5].fetch_add((t_look - t_scan).as_nanos() as u64, Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[6].fetch_add((t_spans - t_look).as_nanos() as u64, Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[7].fetch_add((end - t_spans).as_nanos() as u64, Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[8].fetch_add(look_stats[0].load(Ordering::Relaxed), Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[9].fetch_add(look_stats[1].load(Ordering::Relaxed), Ordering::Relaxed);
        HEAP_SWEEP_SPLIT[10].fetch_add(look_stats[2].load(Ordering::Relaxed), Ordering::Relaxed);
    }
    #[cfg(feature = "diagnostics")]
    for (sum, time) in HEAP_SPLIT.iter().zip([looked - started, refreshed - looked]) {
        sum.fetch_add(time.as_nanos() as u64, Ordering::Relaxed);
    }
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    // The first pass and every growth of the set by half.
    let seen = LOGGED.load(Ordering::Relaxed);
    if u64::from(views) > seen + seen / 2 {
        LOGGED.store(u64::from(views), Ordering::Relaxed);
        tracing::info!(
            slots = slots.len(),
            views,
            copies,
            mb = bytes >> 20,
            ms = started.elapsed().as_millis(),
            "buffer views of the heap made ready for shaders that pick them by index"
        );
    }
    found
}

/// The most a shader reads through a constant buffer view: 4,096 vectors of
/// 16 bytes.
const TABLE_CONSTANTS_MOST: u32 = 4096 * 16;

/// The bytes of a table constant buffer that are reserved in list scratch
/// and copied there: its declared size, at most [`TABLE_CONSTANTS_MOST`].
pub(crate) fn table_constants_len(size: u32) -> u32 {
    size.min(TABLE_CONSTANTS_MOST)
}

/// A table constant buffer's dynamic slot `index` of `host`, as a draw makes
/// it: scratch of [`table_constants_len`] bytes, their copy from `address`
/// deferred to the submission (for `slot`, the title heap's address and its
/// slot), and the view made over them. Whether that copy may go on without
/// waiting for flights is still decided on the declared `size`
/// (`host::read_blocked`): only the reservation and the copy are cut. The
/// scratch's CPU address and the length, or `None` without scratch (the
/// caller makes the slot null).
pub(crate) fn table_constant_scratch(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    index: u32,
    address: u64,
    size: u32,
    slot: (usize, u32),
) -> Option<(*mut u8, u32)> {
    let len = table_constants_len(size);
    let (buffer, base_gpu, gpu, to) = if crate::host::submit_fast() {
        let (buffer, buffer_gpu, gpu, to) = list.scratch_held_gpu(u64::from(len))?;
        (buffer, Some(buffer_gpu), gpu, to)
    } else {
        let (buffer, gpu, to) = list.scratch_held(u64::from(len))?;
        (buffer, None, gpu, to)
    };
    list.defer_constants(to, address as *const u8, len as usize, size as usize, slot);
    #[cfg(feature = "diagnostics")]
    {
        // SAFETY: a live buffer.
        let start = base_gpu.unwrap_or_else(|| unsafe { buffer.GetGPUVirtualAddress() });
        crate::capture::note_scratch(&buffer, gpu - start, address, u64::from(size));
    }
    if let Some(base_gpu) = base_gpu {
        host.constant_at_gpu(index, &buffer, base_gpu, gpu, len);
    } else {
        host.constant_at(index, &buffer, gpu, len);
    }
    Some((to, len))
}

/// All probes in the fresh-table loop are in slot order. A CBV may
/// bypass a probe, so advance over earlier metadata as well as exact hits.
#[inline]
fn take_slot<T: Copy>(remaining: &mut &[T], slot: u32, number: impl Fn(T) -> u32) -> Option<T> {
    while let Some((&item, rest)) = remaining.split_first() {
        let index = number(item);
        if index > slot {
            break;
        }
        *remaining = rest;
        if index == slot {
            return Some(item);
        }
    }
    None
}

struct FreshSlotReads<'a> {
    group: &'a TableGroup,
    named: &'a [(u32, usize)],
    selected: &'a [u32],
    walk_entries: bool,
    post_fast: bool,
}

impl<'a> FreshSlotReads<'a> {
    #[inline]
    fn entry(&mut self, slot: u32) -> Option<&'a UsedResource> {
        if self.walk_entries {
            self.group.entry_in_order(&mut self.named, slot)
        } else {
            self.group.entry(slot)
        }
    }

    #[inline]
    fn selected(&mut self, slot: u32) -> bool {
        if self.post_fast {
            take_slot(&mut self.selected, slot, |index| index).is_some()
        } else {
            self.selected.binary_search(&slot).is_ok()
        }
    }
}

#[derive(Clone, Copy)]
enum FreshListedKey {
    Index(u32),
    Words([u32; 3]),
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        if !crate::host::submit_fast() {
            *self = State::default();
            self.pipeline = pipeline as usize;
            return;
        }
        // Release dynamic slots identically to `Drop::drop`, then clear reusable
        // collections in place so 200+ list resets/frame avoid reallocating maps.
        if !self.dynamic.is_empty() {
            crate::descriptor::release_dynamic_many(&self.dynamic);
            self.dynamic.clear();
        }
        self.dynamic_slab = (0, 0, 0);
        self.pipeline = pipeline as usize;
        self.heaps = [0; 2];
        self.graphics.clear();
        self.compute.clear();
        self.vertex = [VertexView::default(); 32];
        self.index = IndexView::default();
        self.targets.clear();
        self.depth = 0;
        self.bake_targets_cache.set(None);
        self.depth_state = 0;
        self.topology = 0;
        self.topology_set = false;
        self.target_handles.clear();
        self.depth_handle = 0;
        self.targets_set = false;
        self.formats = Default::default();
        self.host_cache.set(None);
        self.host_targets = None;
        self.viewports.clear();
        self.scissors.clear();
        self.blend = None;
        self.stencil = None;
        self.depth_bounds = None;
        self.window = None;
        self.batch = None;
        #[cfg(feature = "diagnostics")]
        self.user.clear();
        self.ambient_tables.clear();
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_root_cache.clear();
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.fresh_tables.clear();
        if self.fresh_tables.capacity() > 4096 {
            self.fresh_tables.shrink_to(1024);
        }
        self.root_srv_slots.clear();
        self.root_uav_slots.clear();
        self.tables_gone = false;
        self.recording = 0;
        {
            let mut rd = self.read_done.borrow_mut();
            rd.0 = (0, 0);
            rd.1.clear();
            if rd.1.capacity() > 4096 {
                rd.1.shrink_to(1024);
            }
        }
        self.entry_memo.clear();
        if self.entry_memo.capacity() > 8192 {
            self.entry_memo.shrink_to(2048);
        }
        self.view_memo.clear();
        if self.view_memo.capacity() > 4096 {
            self.view_memo.shrink_to(1024);
        }
        self.hold_keep.clear();
        self.words_scratch.clear();
        self.listed_scratch.clear();
        self.rebinds = [0; 2];
        self.clear_bind_fast_recording();
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        let fast = bind_fast();
        if fast && self.topology_set && self.topology == topology && self.host_dyn.topology.is_some() {
            bind_fast_stat(13, 1);
            return;
        }
        self.topology = topology;
        self.topology_set = true;
        let host = match topology {
            RECTANGLES => 4,
            TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
                once!(topology, "console topology drawn as a triangle list");
                4
            }
            t => t,
        };
        self.formats.topology(host, topology == RECTANGLES);
        if fast && self.host_dyn.topology == Some(host) {
            bind_fast_stat(13, 1);
            return;
        }
        // SAFETY: an open list.
        unsafe {
            list.list
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
        };
        if fast {
            self.host_dyn.topology = Some(host);
        }
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.rebound(OTHERS, self.pipeline != pipeline as usize);
        self.pipeline = pipeline as usize;
        // (A pipeline let go and another made at its address: not this.)
        self.host_cache.set(None);
    }

    fn rebound(&mut self, what: usize, changed: bool) {
        self.rebinds[what] += u64::from(changed);
    }

    pub(crate) fn rebinds(&self) -> [u64; 2] {
        self.rebinds
    }

    /// Allocates `n` consecutive dynamic slots from `host` for `heap`, recording
    /// ownership in `self.dynamic`. With `VICTORY_SUBMIT_FAST=1`, carves 128-slot
    /// slabs so small tables and root views bump-allocate with zero locks.
    fn alloc_dynamic(
        &mut self,
        heap_ptr: usize,
        host: &crate::descriptor::host::HostHeap,
        n: u32,
    ) -> Option<u32> {
        if crate::host::submit_fast() {
            if self.dynamic_slab.0 == heap_ptr && self.dynamic_slab.2 >= n {
                let first = self.dynamic_slab.1;
                self.dynamic_slab.1 += n;
                self.dynamic_slab.2 -= n;
                return Some(first);
            }
            const SLAB: u32 = 128;
            if n < SLAB
                && let Some(base) = host.dynamic(SLAB)
            {
                self.dynamic.push((heap_ptr, base, SLAB));
                self.dynamic_slab = (heap_ptr, base + n, SLAB - n);
                return Some(base);
            }
        }
        let first = host.dynamic(n).or_else(|| {
            crate::host::settle_for_fence();
            host.dynamic(n)
        })?;
        self.dynamic.push((heap_ptr, first, n));
        Some(first)
    }

    /// The bound pipeline's host pipeline for the currently bound targets and
    /// topology ([`crate::pipeline::host_pipeline_for`]). The last answer is
    /// cached per list: a draw queries it multiple times, and a precompiled
    /// pipeline's lookup takes a lock.
    fn host<'a>(&self) -> Option<&'a HostPipeline> {
        if let Some((pipeline, formats, made, _)) = self.host_cache.get()
            && pipeline == self.pipeline
            && formats == self.formats
        {
            // SAFETY: host pipelines live for the lifetime of the process.
            return Some(unsafe { &*(made as *const HostPipeline) });
        }
        let made = crate::pipeline::host_pipeline_for(self.pipeline as This, &self.formats)?;
        let is_bake = bind_fast() && made.stages.iter().any(|s| bake_shader(&s.shader.hash));
        self.host_cache
            .set(Some((self.pipeline, self.formats, std::ptr::from_ref(made) as usize, is_bake)));
        Some(made)
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        let was = std::mem::take(&mut self.heaps);
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
        self.rebound(OTHERS, was != self.heaps);
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        let changed = !matches!(self.roots(compute).get(slot as usize), Some(Root::Table(h)) if *h == handle);
        set(self.roots(compute), slot, Root::Table(handle));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let changed = !matches!(self.roots(compute).get(slot as usize), Some(Root::View(a)) if *a == address);
        set(self.roots(compute), slot, Root::View(address));
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        let mut changed = false;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
            changed = true;
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
                changed = true;
            }
            if c[offset as usize..end] != *values {
                c[offset as usize..end].copy_from_slice(values);
                changed = true;
            }
        }
        self.rebound(CONSTANTS, changed);
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i)
                && (slot.address != v.address || slot.size != v.size || slot.stride != v.stride)
            {
                *slot = *v;
                changed = true;
            }
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            if slot.address != 0 || slot.size != 0 || slot.stride != 0 {
                *slot = VertexView::default();
                changed = true;
            }
        }
        self.rebound(OTHERS, changed);
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        let changed = self.index.address != next.address || self.index.size != next.size || self.index.format != next.format;
        self.index = next;
        self.rebound(OTHERS, changed);
    }

    /// Render targets and depth, set on the host list at once, unless it has
    /// the same ones already: the title sets the same targets again and
    /// again, each time a host view per target and a call of the driver
    /// (25,662 times in a frame of another fork). `VICTORY_BIND_CACHE=0`
    /// sets them every time.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.targets.clear();
        self.bake_targets_cache.set(None);
        let mut views = Vec::with_capacity(handles.len());
        let mut keys = Vec::with_capacity(handles.len());
        for &h in handles
            .iter()
            .take(windows::Win32::Graphics::Direct3D12::D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize)
        {
            let Some(record) = crate::descriptor::rtv_record(h) else {
                once!(
                    handle = format_args!("{h:#x}"),
                    "render target without a recorded view"
                );
                continue;
            };
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    views.push((None, Some(desc)));
                    keys.push((0, record.key()));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            views.push((Some(texture), record.desc()));
            keys.push((texture.as_raw() as usize, record.key()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = crate::descriptor::dsv_record(depth).and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, record.depth_desc().as_ref());
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(record.resource);
            Some((texture, record))
        });
        let now = (keys, dsv.as_ref().map(|(texture, record)| (texture.as_raw() as usize, record.key())));
        static CACHE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *CACHE.get_or_init(|| std::env::var("VICTORY_BIND_CACHE").map_or(true, |v| v != "0"))
            && self.host_targets.as_ref() == Some(&now)
        {
            return;
        }
        self.host_targets = Some(now);
        self.targets_ready = (0, 0);
        self.depth_ready = (0, 0, 0, 0);
        // Only views that changed come here: the same ones keep their formats.
        self.formats.set(
            &views,
            dsv.as_ref()
                .map(|(texture, record)| (*texture, record.depth_desc().map_or(0, |d| d.Format.0))),
        );
        host.output_views(|output| {
            let rtvs: Vec<_> = views
                .iter()
                .map(|(texture, desc)| output.rtv(*texture, desc.as_ref()))
                .collect();
            let dsv = dsv.map(|(texture, record)| output.dsv(texture, record.depth_desc().as_ref()));
            // SAFETY: an open list; the views live through the call.
            unsafe {
                list.list.OMSetRenderTargets(
                    rtvs.len() as u32,
                    (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                    false,
                    dsv.as_ref().map(std::ptr::from_ref),
                )
            };
        });
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        #[cfg(feature = "diagnostics")]
        if let Some(v) = viewports.first() {
            crate::host::spans::viewport(v.Width as u32, v.Height as u32);
        }
        if bind_fast() && self.host_dyn.viewports_set && viewports_bit_eq(&self.viewports, viewports) {
            bind_fast_stat(13, 1);
            return;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        crate::draw::viewports(list, viewports);
        if bind_fast() {
            self.host_dyn.viewports_set = true;
        }
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if bind_fast() && self.host_dyn.scissors_set && self.scissors == rects {
            bind_fast_stat(13, 1);
            return;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        if bind_fast() {
            self.host_dyn.scissors_set = true;
        }
        if scissor_test() {
            // The experiment: every rectangle the title sets is widened to
            // the largest target there is, so nothing is cut by one. What
            // the listing shows (`op_text`) stays the title's own.
            let full = RECT {
                left: 0,
                top: 0,
                right: 16384,
                bottom: 16384,
            };
            crate::draw::scissors(list, &vec![full; rects.len()]);
            return;
        }
        crate::draw::scissors(list, rects);
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        let next = factor.copied();
        if bind_fast() && self.host_dyn.blend_set && blend_bit_eq(self.blend, next) {
            bind_fast_stat(13, 1);
            return;
        }
        self.blend = next;
        crate::draw::blend_factor(list, factor);
        if bind_fast() {
            self.host_dyn.blend_set = true;
        }
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if bind_fast() && self.host_dyn.stencil_set && self.stencil == Some(reference) {
            bind_fast_stat(13, 1);
            return;
        }
        self.stencil = Some(reference);
        crate::draw::stencil_ref(list, reference);
        if bind_fast() {
            self.host_dyn.stencil_set = true;
        }
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        let next = Some([min, max]);
        if bind_fast() && self.host_dyn.depth_bounds_set && depth_bounds_bit_eq(self.depth_bounds, next) {
            bind_fast_stat(13, 1);
            return;
        }
        self.depth_bounds = next;
        crate::draw::depth_bounds(list, min, max);
        if bind_fast() {
            self.host_dyn.depth_bounds_set = true;
        }
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the tables made in
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list is reset. With [`cut_tables`]
    /// (`VICTORY_CUT_TABLES=1`) the part after the cut makes all its
    /// tables again.
    /// shortcut: the render target views are made again from the handles'
    /// descriptors as they are now, not as they were when the title set
    /// the targets (a descriptor rewritten in between names another view).
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.tables_at_cut(cut_tables());
        // A wait can run title work before the next list. Recreate its CBVs
        // so its draws see bytes as of the new submission.
        self.fresh_tables.retain(|_, table| table.constants.is_empty());
        self.restore_command_state(list);
    }

    fn restore_command_state(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_cache.set(None);
        self.host_roots = [0; 2];
        self.host_root_cache.clear();
        self.host_heaps = [0; 2];
        self.host_heaps_set = false;
        self.bound_roots[0].clear();
        self.bound_roots[1].clear();
        self.host_heap_raws = [0; 2];
        self.kept_heaps = [0; 4];
        self.kept_heaps_len = 0;
        self.bound_psos.clear();
        self.bound_ia.clear();
        self.host_dyn.clear();
        // A cut switches to a fresh HostList whose deferred refresh/fill tables
        // are empty, so bump buffer_epoch and clear list-local caches.
        self.buffer_epoch = self.buffer_epoch.wrapping_add(1).max(1);
        self.dispatch_seq = 0;
        self.heap_aux_cache = [(0, 0); 3];
        self.root_cbv_cache.clear();
        self.vb_ib_cache.clear();
        self.targets_ready = (0, 0);
        self.depth_ready = (0, 0, 0, 0);
        self.direct_memo.clear();
        self.entry_buf_memo.clear();
        self.fresh_fast_ready.clear();
        if self.topology_set {
            self.set_topology(list, self.topology);
        }
        self.host_targets = None;
        if self.targets_set {
            let handles = std::mem::take(&mut self.target_handles);
            self.set_targets(list, &handles, self.depth_handle);
        }
        if !self.viewports.is_empty() {
            crate::draw::viewports(list, &self.viewports);
            if bind_fast() {
                self.host_dyn.viewports_set = true;
            }
        }
        if !self.scissors.is_empty() {
            let rects = std::mem::take(&mut self.scissors);
            self.set_scissors(list, &rects);
        }
        if let Some(factor) = self.blend {
            crate::draw::blend_factor(list, Some(&factor));
            if bind_fast() {
                self.host_dyn.blend_set = true;
            }
        }
        if let Some(reference) = self.stencil {
            crate::draw::stencil_ref(list, reference);
            if bind_fast() {
                self.host_dyn.stencil_set = true;
            }
        }
        if let Some([min, max]) = self.depth_bounds {
            crate::draw::depth_bounds(list, min, max);
            if bind_fast() {
                self.host_dyn.depth_bounds_set = true;
            }
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

    /// A user-data dword the host computes for a translated shader
    /// (`victory_shader::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
    ) -> u32 {
        use victory_shader::emit::{USER_MEMORY_BASE, USER_ROOT_ADDRESS, USER_VIEW_ADDRESS, USER_VIEW_BIAS};
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        // All of every group, unless the dispatch says otherwise.
        if kind == victory_shader::emit::USER_DISPATCH_THREADS_X {
            return 0;
        }
        // Set where the user data is bound (`VICTORY_NAN_METER`).
        if kind == victory_shader::emit::USER_NAN_SLOT {
            return 0;
        }
        // The first group of a dispatch run whole; one in parts sets it for
        // each part (`group_base`).
        if kind == victory_shader::emit::USER_GROUP_BASE {
            return 0;
        }
        if kind == USER_ROOT_ADDRESS || kind == USER_ROOT_ADDRESS + 1 {
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) if kind == USER_ROOT_ADDRESS => address as u32,
                Some(&Root::View(address)) => (address >> 32) as u32,
                _ => 0,
            };
        }
        if kind == USER_VIEW_BIAS {
            // The view begins on 16 bytes of the copy the address finds
            // (`root_uav`, `root_srv_table`).
            // shortcut: found again here, not taken from the list's slot.
            return match self.roots_ref(compute).get(usize::from(slot)) {
                Some(&Root::View(address)) => crate::shadow::find(address, 1).map_or(0, |s| {
                    // SAFETY: a live buffer.
                    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                    ((s.gpu(address) - base) & 15) as u32
                }),
                _ => 0,
            };
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "a shader reads a host value this build does not know");
            return 0;
        }
        let address = self.view_address(compute, slot, dword);
        if address == 0 {
            // The first few say what lies there instead.
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                let view = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
                    _ => None,
                };
                tracing::warn!(slot, dword, ?view, "a shader takes the address of a buffer view that is not there: it reads 0");
            }
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// The title address the view at dword `dword` of the table in root
    /// slot `slot` starts at, 0 without one.
    fn view_address(&self, compute: bool, slot: u8, dword: u32) -> u64 {
        match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4)
                .and_then(|view| crate::descriptor::host::view_address(&view))
                .unwrap_or(0),
            _ => 0,
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages made ready of the root views the list has set and of
    /// the views whose addresses it takes (`t`: the ray-tracing structures
    /// it walks).
    fn memory_ready(
        &self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        compute: bool,
        use_: crate::memory::Use,
    ) -> Option<crate::memory::Ready> {
        let title = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        }?;
        let heap = title.host()?;
        let (mut addresses, mut constants) = (Vec::new(), Vec::new());
        // (What it may write: its root views of unordered access.)
        let written: Vec<u64> = t
            .used
            .iter()
            .filter(|u| u.kind == ResourceType::Uav && u.root == RootType::Descriptor)
            .filter_map(|u| match self.roots_ref(compute).get(usize::from(u.slot)) {
                Some(&Root::View(address)) => Some(address),
                _ => None,
            })
            .collect();
        for root in self.roots_ref(compute) {
            match root {
                // (Of a program that only walks structures, the structures'
                // views below: its root views are constants and tables.)
                Root::View(address) if use_ != crate::memory::Use::Reads => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        for u in &t.host.user_data {
            if u.root == RootType::Other(victory_shader::emit::USER_VIEW_ADDRESS) {
                addresses.push(self.view_address(compute, u.slot, u.dword));
            }
        }
        // A shader that picks structure views from the heap by index
        // (`SLOT_ADDRESSES`): make ready the memory every structure view in
        // the heap names, whichever of them its computed index picks.
        if t.host.root_srvs.contains(&victory_shader::emit::SLOT_ADDRESSES) {
            let named = heap
                .structure_slots()
                .into_iter()
                .filter_map(|slot| title.handle(slot))
                .filter_map(crate::descriptor::view)
                .filter_map(|view| crate::descriptor::host::view_address(&view));
            addresses.extend(named);
        }
        crate::memory::ready(list, heap, &addresses, &written, &constants, use_, t.threads)
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        if !crate::host::plane_now() {
            return self.prepare_for_once(list, indexed, mesh);
        }
        self.restore_after_plane(list);
        if !self.prepare_for_once(list, indexed, mesh) { return false; }
        // The first bind can itself discover a stale depth plane. Its internal
        // draw replaced the title's pipeline and heaps after we began binding.
        if self.restore_after_plane(list) && !self.prepare_for_once(list, indexed, mesh) {
            return false;
        }
        list.twins_written();
        true
    }

    fn restore_after_plane(&mut self, list: &HostList) -> bool {
        if !list.take_plane_binding_change() { return false; }
        // A list can have no title viewports, scissors or targets. Bind the
        // empty state in that case instead of inheriting the helper pass's.
        unsafe {
            if self.viewports.is_empty() { list.list.RSSetViewports(&[]); }
            if self.scissors.is_empty() { list.list.RSSetScissorRects(&[]); }
            if !self.targets_set { list.list.OMSetRenderTargets(0, None, false, None); }
        }
        self.restore_command_state(list);
        true
    }

    fn prepare_for_once(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return false;
        }
        let t_host = thin_split_on().then(std::time::Instant::now);
        let Some(p) = self.host() else {
            if let Some(t) = t_host {
                BIND_SPLIT[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            return false;
        };
        if let Some(t) = t_host {
            BIND_SPLIT[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        if !self.bind(list, p, false) {
            return false;
        }
        let t_prep = thin_split_on().then(std::time::Instant::now);
        let l = &list.list;
        let fast = bind_fast();
        let (copies_ep, copies_inv) = if fast && (p.slots != 0 || indexed) {
            (crate::host::copies_epoch(), crate::host::copies_invalidated_epoch())
        } else {
            (0, 0)
        };
        // Vertex buffers the input layout reads.
        let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
        let mut count = 0;
        let mut mask = p.slots;
        while mask != 0 {
            let slot = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            count = slot + 1;
            let v = self.vertex[slot];
            if v.address == 0 || v.size == 0 {
                continue;
            }
            if fast
                && let Some(&(be, ce, ci, gpu, size)) = self.vb_ib_cache.get(&(v.address, v.size))
                && be == self.buffer_epoch
                && ce == copies_ep
                && ci == copies_inv
            {
                views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: gpu,
                    SizeInBytes: size,
                    StrideInBytes: v.stride,
                };
                continue;
            }
            let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                continue;
            };
            shadow.refresh(list, v.address, u64::from(v.size));
            let gpu = shadow.gpu(v.address);
            let size = v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX));
            if fast {
                if self.vb_ib_cache.len() >= 1 << 14 {
                    self.vb_ib_cache.clear();
                }
                self.vb_ib_cache
                    .insert((v.address, v.size), (self.buffer_epoch, copies_ep, copies_inv, gpu, size));
            }
            views[slot] = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: size,
                StrideInBytes: v.stride,
            };
        }
        if count > 0 {
            if !fast || self.bound_ia.should_set_vbs(&views[..count]) {
                // SAFETY: an open list; the views name live host buffers.
                unsafe { l.IASetVertexBuffers(0, Some(&views[..count])) };
                if fast {
                    bind_fast_stat(8, 1);
                }
            } else {
                bind_fast_stat(7, 1);
            }
        }
        if indexed {
            let v = self.index;
            let view = if fast
                && let Some(&(be, ce, ci, gpu, size)) = self.vb_ib_cache.get(&(v.address, v.size))
                && be == self.buffer_epoch
                && ce == copies_ep
                && ci == copies_inv
            {
                D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: gpu,
                    SizeInBytes: size,
                    Format: DXGI_FORMAT(v.format as i32),
                }
            } else {
                let Some(shadow) = crate::shadow::find_any(v.address, u64::from(v.size)) else {
                    return false;
                };
                shadow.refresh(list, v.address, u64::from(v.size));
                let gpu = shadow.gpu(v.address);
                let size = v.size.min(u32::try_from(shadow.left(v.address)).unwrap_or(u32::MAX));
                if fast {
                    if self.vb_ib_cache.len() >= 1 << 14 {
                        self.vb_ib_cache.clear();
                    }
                    self.vb_ib_cache
                        .insert((v.address, v.size), (self.buffer_epoch, copies_ep, copies_inv, gpu, size));
                }
                D3D12_INDEX_BUFFER_VIEW {
                    BufferLocation: gpu,
                    SizeInBytes: size,
                    Format: DXGI_FORMAT(v.format as i32),
                }
            };
            if !fast || self.bound_ia.should_set_ib(&view) {
                // SAFETY: an open list; the view names a live host buffer.
                unsafe { l.IASetIndexBuffer(Some(&view)) };
                if fast {
                    bind_fast_stat(8, 1);
                }
            } else {
                bind_fast_stat(7, 1);
            }
        }
        const RENDER_TARGET: u32 = 0x4;
        if fast {
            let ep = list.epoch();
            let tex_ep = crate::resource::texture_epoch();
            let targets_hit = self.targets.is_empty() || self.targets_ready == (ep, tex_ep);
            let depth_state_needed = if self.depth != 0 {
                if self.depth_state == DEPTH_READ {
                    let (tested, read) = TESTED_DEPTH.get();
                    if read && tested == self.depth {
                        DEPTH_READ | SHADER_RESOURCE
                    } else {
                        DEPTH_READ
                    }
                } else {
                    DEPTH_WRITE
                }
            } else {
                0
            };
            let depth_hit =
                self.depth == 0 || self.depth_ready == (self.depth, depth_state_needed, ep, tex_ep);
            if targets_hit && depth_hit {
                if !self.targets.is_empty() || self.depth != 0 {
                    bind_fast_stat(9, 1);
                }
            } else {
                if !targets_hit {
                    for &t in &self.targets {
                        crate::list::ensure_state(list, t as This, RENDER_TARGET);
                    }
                }
                if !depth_hit {
                    list.twin_use(self.depth as This, false, true);
                    crate::list::ensure_state(list, self.depth as This, depth_state_needed);
                }
                let final_ep = list.epoch();
                if !self.targets.is_empty() {
                    self.targets_ready = (final_ep, tex_ep);
                }
                if self.depth != 0 {
                    self.depth_ready = (self.depth, depth_state_needed, final_ep, tex_ep);
                }
            }
        } else {
            for &t in &self.targets {
                crate::list::ensure_state(list, t as This, RENDER_TARGET);
            }
            if self.depth != 0 {
                // A depth texture shaders also write: what they wrote, first.
                list.twin_use(self.depth as This, false, true);
                // A view that writes neither plane keeps the texture readable:
                // the depth read state, together with the shader read states
                // if this draw's shaders read the same texture (the write state
                // put it out of the state those views need, and a move to it
                // and back for every such draw).
                let state = if self.depth_state == DEPTH_READ {
                    let (tested, read) = TESTED_DEPTH.get();
                    if read && tested == self.depth {
                        DEPTH_READ | SHADER_RESOURCE
                    } else {
                        DEPTH_READ
                    }
                } else {
                    DEPTH_WRITE
                };
                crate::list::ensure_state(list, self.depth as This, state);
            }
        }
        if let Some(t) = t_prep {
            THIN_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        true
    }

    /// (`VICTORY_BIND_FAST=1`) Cached `USER_VIEW_BIAS` using `Shadow::buffer_gpu()`
    /// (zero COM call) and per-list `view_bias_cache`.
    fn view_bias_fast(&mut self, compute: bool, slot: u8, copies_ep: u64, copies_inv: u64) -> u32 {
        let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return 0;
        };
        if let Some(&(ce, ci, bias)) = self.view_bias_cache.get(&address)
            && ce == copies_ep
            && ci == copies_inv
        {
            return bias;
        }
        let Some(s) = crate::shadow::find(address, 1) else {
            return 0;
        };
        let bias = ((s.gpu(address) - s.buffer_gpu()) & 15) as u32;
        if self.view_bias_cache.len() >= 1 << 13 {
            self.view_bias_cache.clear();
        }
        self.view_bias_cache.insert(address, (copies_ep, copies_inv, bias));
        bias
    }

    #[inline]
    fn set_root_cbv(&mut self, l: &ID3D12GraphicsCommandList, compute: bool, param: u32, gpu: u64, fast: bool) {
        let ci = usize::from(compute);
        if fast {
            if !self.bound_roots[ci].should_set_cbv(param, gpu) {
                bind_fast_stat(0, 1);
                return;
            }
        } else if !self.host_root_cache.slot_due(compute, param, root_state::Slot::Cbv(gpu)) {
            return;
        }
        // SAFETY: an open list; the address is in live memory.
        unsafe {
            if compute {
                l.SetComputeRootConstantBufferView(param, gpu);
            } else {
                l.SetGraphicsRootConstantBufferView(param, gpu);
            }
        }
        if fast {
            bind_fast_stat(1, 1);
        }
    }

    #[inline]
    fn set_root_srv(&mut self, l: &ID3D12GraphicsCommandList, compute: bool, param: u32, gpu: u64, fast: bool) {
        let ci = usize::from(compute);
        if fast {
            if !self.bound_roots[ci].should_set_srv(param, gpu) {
                bind_fast_stat(0, 1);
                return;
            }
        } else if !self.host_root_cache.slot_due(compute, param, root_state::Slot::Srv(gpu)) {
            return;
        }
        // SAFETY: an open list; the address is in live memory.
        unsafe {
            if compute {
                l.SetComputeRootShaderResourceView(param, gpu);
            } else {
                l.SetGraphicsRootShaderResourceView(param, gpu);
            }
        }
        if fast {
            bind_fast_stat(1, 1);
        }
    }

    #[inline]
    fn set_root_uav(&mut self, l: &ID3D12GraphicsCommandList, compute: bool, param: u32, gpu: u64, fast: bool) {
        let ci = usize::from(compute);
        if fast {
            if !self.bound_roots[ci].should_set_uav(param, gpu) {
                bind_fast_stat(0, 1);
                return;
            }
        } else if !self.host_root_cache.slot_due(compute, param, root_state::Slot::Uav(gpu)) {
            return;
        }
        // SAFETY: an open list; the address is in live memory.
        unsafe {
            if compute {
                l.SetComputeRootUnorderedAccessView(param, gpu);
            } else {
                l.SetGraphicsRootUnorderedAccessView(param, gpu);
            }
        }
        if fast {
            bind_fast_stat(1, 1);
        }
    }

    #[inline]
    fn set_root_table(
        &mut self,
        l: &ID3D12GraphicsCommandList,
        compute: bool,
        param: u32,
        handle: D3D12_GPU_DESCRIPTOR_HANDLE,
        fast: bool,
    ) {
        let ci = usize::from(compute);
        if fast {
            if !self.bound_roots[ci].should_set_table(param, handle.ptr) {
                bind_fast_stat(0, 1);
                return;
            }
        } else if !self.host_root_cache.slot_due(compute, param, root_state::Slot::Table(handle.ptr)) {
            return;
        }
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe {
            if compute {
                l.SetComputeRootDescriptorTable(param, handle);
            } else {
                l.SetGraphicsRootDescriptorTable(param, handle);
            }
        }
        if fast {
            bind_fast_stat(1, 1);
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let split = thin_split_on();
        let fast = bind_fast();
        if fast {
            let write = list.title_write_epoch();
            if self.buffer_epoch == 0 || self.title_write_epoch != write {
                self.title_write_epoch = write;
                self.buffer_epoch = self.buffer_epoch.wrapping_add(1).max(1);
            }
        }
        let t_bind = split.then(std::time::Instant::now);
        let mut tables_ns = 0u64;
        let l = &list.list;
        let ci = usize::from(compute);
        let t_et = split.then(std::time::Instant::now);
        // Textures picked by index, before anything asks for them.
        self.early_textures(list, p, compute);
        if let Some(t) = t_et {
            BIND_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_prh = split.then(std::time::Instant::now);
        if crate::host::walls_trace() {
            self.walls_census(p, compute);
        }
        // A list without a view heap: one of the title's for the views the
        // host itself puts into heap slots.
        if self.heaps[0] == 0
            && p.stages.iter().any(|s| !s.root_uavs.is_empty() || !s.root_srvs.is_empty())
            && let Some(heap) = crate::descriptor::lent_heap()
        {
            once!("a dispatch without a view heap that needs one gets the title's");
            self.heaps[0] = heap;
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them, with both a view heap and a sampler heap bound.
        if !self.host_heaps_set || self.host_heaps != self.heaps {
            let mut view_heap: Option<ID3D12DescriptorHeap> = None;
            let mut sampler_heap: Option<ID3D12DescriptorHeap> = None;
            for &h in &self.heaps {
                if h == 0 {
                    continue;
                }
                let title_heap = crate::descriptor::heap(h as This);
                if let Some(host_heap) = title_heap.host() {
                    if title_heap.samplers() {
                        sampler_heap = Some(host_heap.heap.clone());
                    } else {
                        view_heap = Some(host_heap.heap.clone());
                    }
                }
            }
            if view_heap.is_none() {
                view_heap = crate::host::host().and_then(|h| h.fallback_view_heap().cloned());
            }
            if sampler_heap.is_none() {
                sampler_heap = crate::host::host().and_then(|h| h.fallback_sampler_heap().cloned());
            }
            let raw = [
                view_heap.as_ref().map_or(0, |h| h.as_raw() as usize),
                sampler_heap.as_ref().map_or(0, |h| h.as_raw() as usize),
            ];
            if !fast || !self.host_heaps_set || self.host_heap_raws != raw {
                let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
                let mut n = 0usize;
                for h in [view_heap, sampler_heap].into_iter().flatten() {
                    let r = h.as_raw() as usize;
                    if !fast || !self.kept_heaps[..usize::from(self.kept_heaps_len)].contains(&r) {
                        list.keep(&h);
                        if fast && usize::from(self.kept_heaps_len) < self.kept_heaps.len() {
                            self.kept_heaps[usize::from(self.kept_heaps_len)] = r;
                            self.kept_heaps_len += 1;
                        }
                    }
                    heaps[n] = Some(h);
                    n += 1;
                }
                if n > 0 {
                    // SAFETY: an open list and shader-visible heaps.
                    unsafe { l.SetDescriptorHeaps(&heaps[..n]) };
                }
                self.host_heap_raws = raw;
                self.host_roots = [0; 2];
                if fast {
                    self.bound_roots[0].clear();
                    self.bound_roots[1].clear();
                }
            }
            self.host_heaps = self.heaps;
            self.host_heaps_set = true;
        }
        // The depth target a draw only tests, for the views of it that the
        // draw's shaders read (`readable`).
        let tested = if !compute && self.depth_state == DEPTH_READ {
            self.depth
        } else {
            0
        };
        TESTED_DEPTH.set((tested, false));
        let root = p.root.as_raw() as usize;
        if self.host_roots[ci] != root {
            // SAFETY: an open list and a live root signature.
            unsafe {
                if compute {
                    l.SetComputeRootSignature(&p.root);
                } else {
                    l.SetGraphicsRootSignature(&p.root);
                }
            }
            self.host_roots[ci] = root;
            self.host_root_cache.clear_domain(compute);
            if fast {
                // D3D12: changing graphics root sig invalidates only graphics
                // root args; compute root sig invalidates only compute root args.
                self.bound_roots[ci].clear();
            }
        }
        // By host object: a title pipeline released and another made at its
        // address is another host pipeline (the list keeps the old one).
        let pso_raw = p.pso.as_raw() as usize;
        if self.host_pipeline != pso_raw {
            // SAFETY: an open list and a live pipeline.
            unsafe { l.SetPipelineState(&p.pso) };
            self.host_pipeline = pso_raw;
            // The title may release the pipeline before it submits the list.
            if !fast || self.bound_psos.insert(pso_raw) {
                list.bind_pipeline(&p.name, &p.pso, &p.root);
            } else {
                bind_fast_stat(5, 1);
            }
            list.events.pipeline(&list.list, compute, &p.name);
        }
        if let Some(t) = t_prh {
            BIND_SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let (copies_ep, copies_inv) = if fast {
            (crate::host::copies_epoch(), crate::host::copies_invalidated_epoch())
        } else {
            (0, 0)
        };
        // The tables made afresh, by stage, for `VICTORY_PC_VIEWS`.
        #[cfg(feature = "diagnostics")]
        let mut pc_made = Vec::new();
        #[cfg(feature = "diagnostics")]
        let _stages = Stages::set(p);
        for stage in &p.stages {
            let t = stage.translated();
            STORES.set(t.stores);
            #[cfg(feature = "diagnostics")]
            if crate::host::no_store::may_pick(&stage.shader, t) {
                crate::host::no_store::picks_in(list);
            }
            if t.stores && crate::picked::on() && crate::picked::picks(&stage.shader, &t.picks) {
                crate::picked::runs_in(list);
            }
            let t_tbl = split.then(std::time::Instant::now);
            let made = self.tables(list, &t.tables, compute);
            if let Some(t) = t_tbl {
                tables_ns += t.elapsed().as_nanos() as u64;
            }
            STORES.set(true);
            if made.iter().any(|m| m.1 == u32::MAX) {
                once!("a draw whose descriptor table found no free slots is dropped");
                return false;
            }
            #[cfg(feature = "diagnostics")]
            crate::pc_views::made(&mut pc_made, p, stage, &made);
            if stage.shader.ambient.is_some() {
                self.ambient_tables.clear();
                self.ambient_tables.extend(made.iter().copied());
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = (t.stores || !write_skip())
                && !crate::pipeline::builder_quarantined(self.pipeline as This);
            // Title memory by address: what the shader finds it by.
            let t_mem = split.then(std::time::Instant::now);
            let memory = if t.host.root_srvs.contains(&victory_shader::emit::SLOT_MEMORY) {
                // Only through a store by address: what it stores through
                // views is declared with them.
                let use_ = if crate::pipeline::is_builder(self.pipeline as This) || writes && t.stores_by_address {
                    crate::memory::Use::Builds { back: writes }
                } else {
                    crate::memory::Use::Reads
                };
                let Some(ready) = self.memory_ready(list, t, compute, use_) else {
                    once!("a shader that reads title memory by address without a view heap to hold its views: the draw is dropped");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            if let Some(t) = t_mem {
                BIND_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let t_ud = split.then(std::time::Instant::now);
            let mut biased_slots = 0u64;
            let mut biased_overflow = false;
            if let Some((param, dwords)) = stage.user_data {
                // (A root signature holds 64 dwords.)
                let mut room = [0u32; 64];
                let mut more = Vec::new();
                let values: &mut [u32] = match room.get_mut(..dwords as usize) {
                    Some(values) => values,
                    None => {
                        more.resize(dwords as usize, 0);
                        &mut more
                    }
                };
                for u in &t.host.user_data {
                    if let RootType::Other(kind) = u.root {
                        // (`VICTORY_NAN_METER`) The pipeline's place in the counts.
                        if kind == victory_shader::emit::USER_NAN_SLOT {
                            values[u.index as usize] =
                                crate::nanmeter::slot(self.pipeline, || p.name.clone());
                            continue;
                        }
                        if fast && kind == victory_shader::emit::USER_VIEW_BIAS {
                            if u.slot < 64 {
                                biased_slots |= 1u64 << u.slot;
                            } else {
                                biased_overflow = true;
                            }
                            values[u.index as usize] =
                                self.view_bias_fast(compute, u.slot, copies_ep, copies_inv);
                            continue;
                        }
                        values[u.index as usize] =
                            self.host_word(compute, kind, u.slot, u.dword, memory.as_ref());
                        continue;
                    }
                    let fresh = if u.root == RootType::Table {
                        made.iter().find(|m| m.0 == u.slot)
                    } else {
                        None
                    };
                    values[u.index as usize] = match fresh {
                        Some(&(_, offset)) => offset,
                        None => self.user_value(compute, u.slot, u.root, u.dword),
                    };
                }
                #[cfg(feature = "diagnostics")]
                {
                    self.user.clear();
                    self.user.extend_from_slice(values);
                }
                let due = if fast {
                    self.bound_roots[ci].should_set_constants(param, values)
                } else {
                    self.host_root_cache.constants_due(compute, param, values)
                };
                if due {
                    // SAFETY: an open list; `values` covers the parameter.
                    unsafe {
                        if compute {
                            l.SetComputeRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        } else {
                            l.SetGraphicsRoot32BitConstants(param, dwords, values.as_ptr().cast(), 0);
                        }
                    }
                    if fast {
                        bind_fast_stat(4, 1);
                    }
                } else {
                    bind_fast_stat(3, 1);
                }
            }
            if let Some(t) = t_ud {
                BIND_SPLIT[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let t_rv = split.then(std::time::Instant::now);
            let bounded_srvs = crate::pipeline::host::bounded_root_srvs();
            for (views, srv) in [(&stage.root_cbvs, false), (&stage.root_srvs, true)] {
                for &(slot, param) in views {
                    if srv && slot == victory_shader::emit::SLOT_MEMORY {
                        // Ours: the directory of title memory by address.
                        if let Some(m) = &memory {
                            self.set_root_srv(l, compute, param, m.directory, fast);
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_STRIDES {
                        // Ours, not the title's: the shader picks buffers
                        // from the view heap by an index it computes.
                        let gpu = if fast && self.heaps[0] != 0 && self.heap_aux_cache[0].0 == self.heaps[0] {
                            bind_fast_stat(6, 1);
                            Some(self.heap_aux_cache[0].1)
                        } else {
                            let gpu = self.heap_buffers(list);
                            if fast && self.heaps[0] != 0
                                && let Some(g) = gpu
                            {
                                self.heap_aux_cache[0] = (self.heaps[0], g);
                            }
                            gpu
                        };
                        match gpu {
                            Some(gpu) => self.set_root_srv(l, compute, param, gpu, fast),
                            None => once!("a shader picks buffers from a view heap that is not set"),
                        }
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_ADDRESSES {
                        // Ours: the title addresses of the views by heap
                        // slot, for a shader that reads only the address out
                        // of a view it picks from the heap.
                        let gpu = if fast && self.heaps[0] != 0 && self.heap_aux_cache[2].0 == self.heaps[0] {
                            bind_fast_stat(6, 1);
                            Some(self.heap_aux_cache[2].1)
                        } else {
                            let gpu = self.heap_addresses(list);
                            if fast && self.heaps[0] != 0
                                && let Some(g) = gpu
                            {
                                self.heap_aux_cache[2] = (self.heaps[0], g);
                            }
                            gpu
                        };
                        let Some(gpu) = gpu else {
                            // Unbound, the shader would read a wild address.
                            once!("a shader takes view addresses by heap slot without a table of them (VICTORY_SLOT_ADDRESSES=1, a view heap set): the dispatch is dropped");
                            return false;
                        };
                        self.set_root_srv(l, compute, param, gpu, fast);
                        continue;
                    }
                    if srv && slot == victory_shader::emit::SLOT_TABLE_STRIDES {
                        // Ours: the shader inspects typed view kinds for its
                        // descriptor tables only (already mirrored by `tables`),
                        // so bind the strides buffer without sweeping the heap.
                        let gpu = if fast && self.heaps[0] != 0 && self.heap_aux_cache[1].0 == self.heaps[0] {
                            bind_fast_stat(6, 1);
                            Some(self.heap_aux_cache[1].1)
                        } else {
                            let gpu = self.heap_strides(list);
                            if fast && self.heaps[0] != 0
                                && let Some(g) = gpu
                            {
                                self.heap_aux_cache[1] = (self.heaps[0], g);
                            }
                            gpu
                        };
                        match gpu {
                            Some(gpu) => self.set_root_srv(l, compute, param, gpu, fast),
                            None => once!("a shader inspects table view kinds without a view heap set"),
                        }
                        continue;
                    }
                    let tabled = srv && bounded_srvs;
                    let Some(&Root::View(address)) = self.roots_ref(compute).get(usize::from(slot))
                    else {
                        once!(slot, "a shader reads a root view the title did not set");
                        // A table left unset is undefined: a null view.
                        if tabled && !self.root_srv_table(list, None, param, compute, false) {
                            return false;
                        }
                        continue;
                    };
                    // The shader adds the bytes a raw view begins early by.
                    let biased = if srv {
                        if fast && stage.user_data.is_some() && !biased_overflow && slot < 64 {
                            (biased_slots & (1u64 << slot)) != 0
                        } else {
                            t.host.user_data.iter().any(|u| {
                                u.slot == slot
                                    && u.root == RootType::Other(victory_shader::emit::USER_VIEW_BIAS)
                            })
                        }
                    } else {
                        false
                    };
                    if tabled {
                        if !self.root_srv_table(list, Some(address), param, compute, biased) {
                            return false;
                        }
                        continue;
                    }
                    if fast
                        && !biased
                        && table_memo() != 2
                        && self.bound_roots[ci].fast_direct_match(
                            param,
                            address,
                            srv,
                            self.buffer_epoch,
                            copies_ep,
                            copies_inv,
                        )
                    {
                        bind_fast_stat(2, 1);
                        bind_fast_stat(0, 1);
                        continue;
                    }
                    let gpu_opt = if fast && table_memo() != 2 {
                        if let Some(&(be, ce, ci_ep, gpu)) = self.root_cbv_cache.get(&(address, srv))
                            && be == self.buffer_epoch
                            && ce == copies_ep
                            && ci_ep == copies_inv
                        {
                            bind_fast_stat(2, 1);
                            Some(gpu)
                        } else {
                            let gpu = root_view(list, address, srv);
                            if let Some(g) = gpu {
                                if self.root_cbv_cache.len() >= 1 << 14 {
                                    self.root_cbv_cache.clear();
                                }
                                self.root_cbv_cache
                                    .insert((address, srv), (self.buffer_epoch, copies_ep, copies_inv, g));
                            }
                            gpu
                        }
                    } else {
                        self.root_view_memo(list, address, srv)
                    };
                    let Some(mut gpu) = gpu_opt else {
                        continue;
                    };
                    if biased {
                        let bias = if fast {
                            self.view_bias_fast(compute, slot, copies_ep, copies_inv)
                        } else {
                            self.host_word(
                                compute,
                                victory_shader::emit::USER_VIEW_BIAS,
                                slot,
                                0,
                                None,
                            )
                        };
                        gpu -= u64::from(bias);
                    }
                    if srv {
                        self.set_root_srv(l, compute, param, gpu, fast);
                    } else {
                        self.set_root_cbv(l, compute, param, gpu, fast);
                    }
                    if fast && !biased && table_memo() != 2 {
                        self.bound_roots[ci].record_fast_direct(
                            param,
                            address,
                            srv,
                            self.buffer_epoch,
                            copies_ep,
                            copies_inv,
                            gpu,
                        );
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if slot == victory_shader::emit::SLOT_NAN {
                    // Ours (`VICTORY_NAN_METER`): where shaders count NaNs.
                    match crate::nanmeter::address() {
                        Some(at) => self.set_root_uav(l, compute, param, at, fast),
                        None => {
                            once!("no NaN meter buffer: the draw is dropped");
                            return false;
                        }
                    }
                    continue;
                }
                if slot == victory_shader::emit::SLOT_FAULTS {
                    // Ours: where shaders note the pages they found empty.
                    if let Some(m) = &memory {
                        self.set_root_uav(l, compute, param, m.faults, fast);
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address)) => Some(address),
                    _ => {
                        once!(slot, "a shader writes through a root view the title did not set");
                        None
                    }
                };
                if !self.root_uav(list, address, param, compute, writes) {
                    return false;
                }
            }
            if let Some(t) = t_rv {
                BIND_SPLIT[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        // Depth textures it writes through unordered access: their colour
        // twins hold what they lack from here on.
        // With an in-list plane resolve a bind may have to be replayed.
        // The twin's writer only takes effect after the final successful bind.
        if !crate::host::plane_now() { list.twins_written(); }
        #[cfg(feature = "diagnostics")]
        self.pc_views(p, compute, &pc_made);
        if let Some(t) = t_bind {
            let rest = (t.elapsed().as_nanos() as u64).saturating_sub(tables_ns);
            THIN_SPLIT[3].fetch_add(rest, Ordering::Relaxed);
        }
        true
    }

    fn bind_dispatch(&mut self, list: &HostList, p: &HostPipeline) -> bool {
        if !crate::host::plane_now() { return self.bind(list, p, true); }
        self.restore_after_plane(list);
        if !self.bind(list, p, true) { return false; }
        if self.restore_after_plane(list) && !self.bind(list, p, true) { return false; }
        list.twins_written();
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes), or as a root descriptor with
    /// `VICTORY_ROOT_SRV_DIRECT=1` (the dispatch is dropped then if there
    /// is nothing to bind). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer
    /// (`VICTORY_ROOT_UAV_MB` sets a limit for all three).
    fn root_uav(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        writes: bool,
    ) -> bool {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("VICTORY_ROOT_UAV_MB")
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .map_or(u64::MAX, |mb| mb << 20)
        });
        let fast = crate::host::submit_fast();
        let find = |a: u64| {
            let s = crate::shadow::find(a, 1)?;
            let allowed = if fast {
                s.uav_allowed()
            } else {
                // SAFETY: a live buffer.
                unsafe { s.buffer.GetDesc() }.Flags.0 & UNORDERED != 0
            };
            if !allowed {
                once!("a root UAV of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        #[cfg(feature = "diagnostics")]
        let pipeline = self.pipeline;
        let ready = |a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a).min(limit);
            if writes && !cfg!(feature = "diagnostics") && crate::host::thin_fast() {
                s.refresh_and_gpu_writes(list, a, len);
                return;
            }
            s.refresh(list, a, len);
            if writes {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(a, len, pipeline);
                s.gpu_writes(list, a, len);
                #[cfg(feature = "diagnostics")]
                crate::host::no_store::root_view(list, s, a);
            }
        };
        if !crate::pipeline::host::bounded_root_srvs() {
            let Some((a, s)) = address.and_then(|a| Some((a, find(a)?))) else {
                once!("a root UAV with nothing to bind: the draw is dropped");
                return false;
            };
            ready(a, &s);
            // From the 16 bytes below: the shader adds the rest.
            let base = if bind_fast() || fast {
                s.buffer_gpu()
            } else {
                // SAFETY: a live buffer.
                unsafe { s.buffer.GetGPUVirtualAddress() }
            };
            let gpu = base + ((s.gpu(a) - base) & !15);
            self.set_root_uav(&list.list, compute, param, gpu, bind_fast());
            return true;
        }
        let bfast = bind_fast();
        if bfast && table_memo() != 2 {
            let ci = usize::from(compute);
            let heap_ptr = self.heaps[0];
            let addr = address.unwrap_or(0);
            let can_skip_write =
                !writes || (!compute && cfg!(not(feature = "diagnostics")) && declare_once_enabled());
            if can_skip_write
                && heap_ptr != 0
                && self.bound_roots[ci].fast_uav_match(
                    param,
                    heap_ptr,
                    addr,
                    writes,
                    self.buffer_epoch,
                    self.dispatch_seq,
                )
            {
                bind_fast_stat(2, 1);
                bind_fast_stat(0, 1);
                return true;
            }
            if heap_ptr != 0
                && let Some(entry) = self.root_uav_fast.get_mut(&(heap_ptr, addr))
            {
                if let (Some(a), Some(s)) = (address, &entry.shadow) {
                    let need_refresh = entry.refreshed_buf_epoch != self.buffer_epoch;
                    let need_write = writes
                        && (!can_skip_write
                            || entry.written_buf_epoch != self.buffer_epoch
                            || entry.written_dispatch_seq != self.dispatch_seq);
                    if need_refresh || need_write {
                        let len = s.left(a).min(limit);
                        #[cfg(feature = "diagnostics")]
                        {
                            if need_refresh {
                                s.refresh(list, a, len);
                            }
                            if need_write {
                                crate::host::wide_write(a, len, pipeline);
                                s.gpu_writes(list, a, len);
                                crate::host::no_store::root_view(list, s, a);
                            }
                        }
                        #[cfg(not(feature = "diagnostics"))]
                        {
                            if need_refresh && need_write {
                                s.refresh_and_gpu_writes(list, a, len);
                            } else if need_refresh {
                                s.refresh(list, a, len);
                            } else if need_write {
                                s.gpu_writes(list, a, len);
                            }
                        }
                        if need_refresh {
                            entry.refreshed_buf_epoch = self.buffer_epoch;
                        }
                        if need_write {
                            entry.written_buf_epoch = self.buffer_epoch;
                            entry.written_dispatch_seq = self.dispatch_seq;
                        }
                    } else {
                        bind_fast_stat(2, 1);
                    }
                } else {
                    bind_fast_stat(2, 1);
                }
                let ptr = entry.gpu_handle_ptr;
                self.set_root_table(
                    &list.list,
                    compute,
                    param,
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr },
                    true,
                );
                if can_skip_write {
                    self.bound_roots[ci].record_fast_uav(
                        param,
                        heap_ptr,
                        addr,
                        writes,
                        self.buffer_epoch,
                        self.dispatch_seq,
                        ptr,
                    );
                }
                return true;
            }
            let heap = match heap_ptr {
                0 => None,
                h => Some(crate::descriptor::heap(h as This)),
            };
            let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
                once!("a root UAV without a bound view heap: the draw is dropped");
                return false;
            };
            let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
            let Some(index) = self.alloc_dynamic(std::ptr::from_ref(heap) as usize, host, 1) else {
                return false;
            };
            if let Some((a, s)) = &shadow {
                let base = s.buffer_gpu();
                let offset = s.gpu(*a) - base;
                let bias = offset & 15;
                if fast {
                    host.raw_uav_at_fast(index, &s.buffer, s.width(), offset - bias, s.left(*a).min(limit) + bias);
                    if crate::descriptor::host::list_hold() {
                        list.keep(&s.buffer);
                    }
                } else {
                    host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                }
                #[cfg(feature = "diagnostics")]
                {
                    ready(*a, s);
                }
                #[cfg(not(feature = "diagnostics"))]
                {
                    let len = s.left(*a).min(limit);
                    if writes {
                        s.refresh_and_gpu_writes(list, *a, len);
                    } else {
                        s.refresh(list, *a, len);
                    }
                }
            } else {
                host.null_raw_uav_at(index);
            }
            let handle = host.gpu_handle(index);
            self.root_uav_fast.insert(
                (heap_ptr, addr),
                RootTableFast {
                    gpu_handle_ptr: handle.ptr,
                    refreshed_buf_epoch: self.buffer_epoch,
                    written_buf_epoch: if writes { self.buffer_epoch } else { 0 },
                    written_dispatch_seq: if writes { self.dispatch_seq } else { 0 },
                    shadow: shadow.map(|(_, s)| s),
                },
            );
            self.set_root_table(&list.list, compute, param, handle, true);
            if can_skip_write {
                self.bound_roots[ci].record_fast_uav(
                    param,
                    heap_ptr,
                    addr,
                    writes,
                    self.buffer_epoch,
                    self.dispatch_seq,
                    handle.ptr,
                );
            }
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root UAV without a bound view heap: the draw is dropped");
            return false;
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0));
        let (index, shadow) = match self.root_uav_slots.get(&key) {
            Some(&(index, ref cached)) => {
                if fast
                    && let Some(a) = address
                    && cached.is_some()
                    && table_memo() == 1
                    && self.view_memo.get(&(a, 3 + u8::from(writes))).is_some_and(|&(e, _)| e == list.epoch())
                {
                    memo_count(5);
                    memo_count(6);
                    let handle = host.gpu_handle(index);
                    if self.host_root_cache.slot_due(compute, param, root_state::Slot::Table(handle.ptr)) {
                        // SAFETY: an open list; the slot is in the bound view heap.
                        unsafe {
                            if compute {
                                list.list.SetComputeRootDescriptorTable(param, handle);
                            } else {
                                list.list.SetGraphicsRootDescriptorTable(param, handle);
                            }
                        }
                    }
                    return true;
                }
                (index, address.zip(cached.clone()))
            }
            None => {
                let shadow = address.and_then(|a| find(a).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(key.0, host, 1) else {
                    return false;
                };
                if let Some((a, s)) = &shadow {
                    let base = if fast {
                        s.buffer_gpu()
                    } else {
                        // SAFETY: a live buffer.
                        unsafe { s.buffer.GetGPUVirtualAddress() }
                    };
                    let offset = s.gpu(*a) - base;
                    // Raw views start on 16 bytes: from the 16 bytes
                    // below, and the shader adds the rest to its offsets
                    // (`victory_shader::emit::USER_VIEW_BIAS`). (An address
                    // not on 16 bytes got a null view at first: the
                    // builder's counters are at such addresses.)
                    let bias = offset & 15;
                    if fast {
                        host.raw_uav_at_fast(index, &s.buffer, s.width(), offset - bias, s.left(*a).min(limit) + bias);
                        if crate::descriptor::host::list_hold() {
                            list.keep(&s.buffer);
                        }
                    } else {
                        host.raw_uav_at(index, &s.buffer, offset - bias, s.left(*a).min(limit) + bias);
                    }
                }
                if shadow.is_none() {
                    host.null_raw_uav_at(index);
                }
                self.root_uav_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                (index, shadow)
            }
        };
        if let Some((a, s)) = &shadow
            && !self.root_ready_memo(list, (*a, 3 + u8::from(writes)), |_| ready(*a, s))
        {
            ready(*a, s);
        }
        let handle = host.gpu_handle(index);
        if self.host_root_cache.slot_due(compute, param, root_state::Slot::Table(handle.ptr)) {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// Binds a root SRV as a one-view table
    /// ([`crate::pipeline::host::bounded_root_srvs`]): a raw view of the
    /// title buffer's host copy from `address` to the copy's end, or a null
    /// view (no address, no host copy, or an address not on 16 bytes). One
    /// dynamic slot per address per list, given back with the list's
    /// others. False if no slot could be had or no view heap is bound.
    fn root_srv_table(
        &mut self,
        list: &HostList,
        address: Option<u64>,
        param: u32,
        compute: bool,
        biased: bool,
    ) -> bool {
        if bind_fast() && table_memo() != 2 {
            let ci = usize::from(compute);
            let heap_ptr = self.heaps[0];
            let addr_key = address.unwrap_or(0) | u64::from(biased) << 63;
            if heap_ptr != 0
                && self.bound_roots[ci].fast_srv_match(param, heap_ptr, addr_key, self.buffer_epoch)
            {
                bind_fast_stat(2, 1);
                bind_fast_stat(0, 1);
                return true;
            }
            if heap_ptr != 0
                && let Some(entry) = self.root_srv_fast.get_mut(&(heap_ptr, addr_key))
            {
                if entry.refreshed_buf_epoch != self.buffer_epoch {
                    if let (Some(a), Some(s)) = (address, &entry.shadow) {
                        s.refresh(list, a, s.left(a));
                    }
                    entry.refreshed_buf_epoch = self.buffer_epoch;
                } else {
                    bind_fast_stat(2, 1);
                }
                let ptr = entry.gpu_handle_ptr;
                self.set_root_table(
                    &list.list,
                    compute,
                    param,
                    D3D12_GPU_DESCRIPTOR_HANDLE { ptr },
                    true,
                );
                self.bound_roots[ci].record_fast_srv(
                    param,
                    heap_ptr,
                    addr_key,
                    self.buffer_epoch,
                    ptr,
                );
                return true;
            }
            let heap = match heap_ptr {
                0 => None,
                h => Some(crate::descriptor::heap(h as This)),
            };
            let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
                once!("a root SRV without a bound view heap: the draw is dropped");
                return false;
            };
            let fast = crate::host::submit_fast();
            let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
            let Some(index) = self.alloc_dynamic(std::ptr::from_ref(heap) as usize, host, 1) else {
                return false;
            };
            match &shadow {
                Some((a, s)) => {
                    let base = s.buffer_gpu();
                    let offset = s.gpu(*a) - base;
                    if biased {
                        let bias = offset & 15;
                        if fast {
                            host.raw_at_fast(index, &s.buffer, s.width(), offset - bias, s.left(*a) + bias);
                            if crate::descriptor::host::list_hold() {
                                list.keep(&s.buffer);
                            }
                        } else {
                            host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                        }
                    } else if offset.is_multiple_of(16) {
                        if fast {
                            host.raw_at_fast(index, &s.buffer, s.width(), offset, s.left(*a));
                            if crate::descriptor::host::list_hold() {
                                list.keep(&s.buffer);
                            }
                        } else {
                            host.raw_at(index, &s.buffer, offset, s.left(*a));
                        }
                    } else {
                        once!(
                            address = format_args!("{a:#x}"),
                            "a root SRV not on 16 bytes reads zeros"
                        );
                        host.null_raw_at(index);
                    }
                    s.refresh(list, *a, s.left(*a));
                }
                None => host.null_raw_at(index),
            }
            let handle = host.gpu_handle(index);
            self.root_srv_fast.insert(
                (heap_ptr, addr_key),
                RootTableFast {
                    gpu_handle_ptr: handle.ptr,
                    refreshed_buf_epoch: self.buffer_epoch,
                    written_buf_epoch: 0,
                    written_dispatch_seq: 0,
                    shadow: shadow.map(|(_, s)| s),
                },
            );
            self.set_root_table(&list.list, compute, param, handle, true);
            self.bound_roots[ci].record_fast_srv(
                param,
                heap_ptr,
                addr_key,
                self.buffer_epoch,
                handle.ptr,
            );
            return true;
        }
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("a root SRV without a bound view heap: the draw is dropped");
            return false;
        };
        // A view that begins early is another view than one that does not
        // (title addresses stay below bit 63).
        let key = (
            std::ptr::from_ref(heap) as usize,
            address.unwrap_or(0) | u64::from(biased) << 63,
        );
        let fast = crate::host::submit_fast();
        let (index, shadow) = match self.root_srv_slots.get(&key) {
            Some(&(index, ref cached)) => {
                if fast
                    && let Some(a) = address
                    && cached.is_some()
                    && table_memo() == 1
                    && self.view_memo.get(&(a, 2)).is_some_and(|&(e, _)| e == list.epoch())
                {
                    memo_count(5);
                    memo_count(6);
                    let handle = host.gpu_handle(index);
                    if self.host_root_cache.slot_due(compute, param, root_state::Slot::Table(handle.ptr)) {
                        // SAFETY: an open list; the slot is in the bound view heap.
                        unsafe {
                            if compute {
                                list.list.SetComputeRootDescriptorTable(param, handle);
                            } else {
                                list.list.SetGraphicsRootDescriptorTable(param, handle);
                            }
                        }
                    }
                    return true;
                }
                (index, address.zip(cached.clone()))
            }
            None => {
                let shadow = address.and_then(|a| crate::shadow::find(a, 1).map(|s| (a, s)));
                let Some(index) = self.alloc_dynamic(key.0, host, 1) else {
                    return false;
                };
                self.root_srv_slots
                    .insert(key, (index, shadow.as_ref().map(|(_, s)| s.clone())));
                match &shadow {
                    Some((a, s)) => {
                        let base = if fast {
                            s.buffer_gpu()
                        } else {
                            // SAFETY: a live buffer.
                            unsafe { s.buffer.GetGPUVirtualAddress() }
                        };
                        let offset = s.gpu(*a) - base;
                        if biased {
                            // From the 16 bytes below; the shader adds the
                            // rest (`victory_shader::emit::USER_VIEW_BIAS`).
                            let bias = offset & 15;
                            if fast {
                                host.raw_at_fast(index, &s.buffer, s.width(), offset - bias, s.left(*a) + bias);
                                if crate::descriptor::host::list_hold() {
                                    list.keep(&s.buffer);
                                }
                            } else {
                                host.raw_at(index, &s.buffer, offset - bias, s.left(*a) + bias);
                            }
                        } else if offset.is_multiple_of(16) {
                            if fast {
                                host.raw_at_fast(index, &s.buffer, s.width(), offset, s.left(*a));
                                if crate::descriptor::host::list_hold() {
                                    list.keep(&s.buffer);
                                }
                            } else {
                                host.raw_at(index, &s.buffer, offset, s.left(*a));
                            }
                        } else {
                            // Raw views start on 16 bytes; one from the
                            // aligned start would shift every read.
                            once!(
                                address = format_args!("{a:#x}"),
                                "a root SRV not on 16 bytes reads zeros"
                            );
                            host.null_raw_at(index);
                        }
                    }
                    None => host.null_raw_at(index),
                }
                (index, shadow)
            }
        };
        // As for root descriptors (`root_view`): all that is left of the
        // buffer is brought up to date. The first 1 MiB only left what lay
        // past it stale (most mesh vertex streams reach further).
        if let Some((a, s)) = &shadow
            && !self.root_ready_memo(list, (*a, 2), |list| s.refresh(list, *a, s.left(*a)))
        {
            s.refresh(list, *a, s.left(*a));
        }
        let handle = host.gpu_handle(index);
        if self.host_root_cache.slot_due(compute, param, root_state::Slot::Table(handle.ptr)) {
            // SAFETY: an open list; the slot is in the bound view heap.
            unsafe {
                if compute {
                    list.list.SetComputeRootDescriptorTable(param, handle);
                } else {
                    list.list.SetGraphicsRootDescriptorTable(param, handle);
                }
            }
        }
        true
    }

    /// For a shader that picks buffers from the view heap by an index it
    /// computes (SM 6.6 dynamic resources): the GPU address of the heap's
    /// table of element strides, with every buffer view of the heap given
    /// its host slot and its memory brought up to date when `list` is
    /// submitted. Tables tell us which views a draw reads; nothing tells
    /// us which of the heap's a computed index names, so all of them are
    /// made ready, once per list.
    /// shortcut: the buffers are read, not written: what such a shader
    /// writes through a picked unordered access view stays in the host
    /// copy. A list refreshes them where it first runs such a shader;
    /// title writes recorded later in the same list are not seen.
    fn heap_buffers(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Stride buffers have aligned GPU addresses. Tag the list key so it
        // is distinct from aligned guest resource pointers.
        if !list.first_use(gpu as usize | 1) {
            return Some(gpu);
        }
        // The list may outlive the title's heap object, which owns the table.
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame (2026-11-24, run 11).
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        let frame = crate::frame::current();
        if host.buffer_frame.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        let mut stage = crate::timeline::span("the heap pass: begun, or done here");
        if crate::host::aside::on() {
            let at = std::ptr::from_ref(heap) as usize;
            list.refreshes_coming(move || {
                crate::descriptor::with_heap(at, |heap| {
                    // The list retains the original stride buffer. A newly
                    // allocated heap at the same CPU address has another one.
                    heap.host().filter(|h| h.strides_gpu() == Some(gpu)).map(|h| heap_buffer_pass(heap, h, frame))
                })
                    .flatten()
                    .unwrap_or_default()
            });
        } else {
            for (shadow, from, to) in heap_buffer_pass(heap, host, frame) {
                shadow.refresh(list, from, to - from);
            }
        }
        #[cfg(feature = "diagnostics")]
        let refreshed = std::time::Instant::now();
        stage.next("the heap pass: textures");
        let _ = self.heap_textures(list, heap, host, None);
        stage.end();
        #[cfg(feature = "diagnostics")]
        HEAP_SPLIT[2].fetch_add(refreshed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        Some(gpu)
    }

    /// The GPU address of the bound view heap's stride/kind table without
    /// running the bindless heap buffer/texture sweep (for shaders that only
    /// inspect descriptors already mirrored via their descriptor tables).
    fn heap_strides(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = host.strides_gpu()?;
        // Tag bit 1 (distinct from `heap_buffers`'s `| 1` and aligned guest pointers).
        if list.first_use(gpu as usize | 2)
            && let Some(buffer) = host.strides_buffer()
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// The GPU address of the bound view heap's table of view addresses by
    /// slot (`victory_shader::emit::SLOT_ADDRESSES`), held by `list`; none
    /// without one.
    fn heap_addresses(&self, list: &HostList) -> Option<u64> {
        let heap = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())?;
        let (gpu, buffer) = heap.host()?.addresses()?;
        // Tag bit 2 (as `heap_strides`'s bit 1).
        if list.first_use(gpu as usize | 4) {
            list.keep(buffer);
        }
        Some(gpu)
    }

    /// Ensures textures claimed by background copy-queue uploads
    /// (`VICTORY_UPLOAD_AHEAD=1`) or deferred behind the `neutral()` gray
    /// stand-in (`VICTORY_SHOW_AFTER=1` / `shows_other`) have finished
    /// uploading and flipped to their real descriptors before a one-shot
    /// decoration bake draw samples them.
    fn flush_for_bake(
        &self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) {
        static RESCUED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
        let drained = crate::texture::ahead::drain();
        let mut settled = false;
        let mut flipped = 0usize;
        for _ in 0..4 {
            let need_settle = host.needs_gpu_settle_for_bake();
            if need_settle {
                settled = true;
                crate::host::settle_for_fence();
            }
            flipped += host.texture_views_remade();
            flipped += host.texture_slots_flip();
            if !need_settle || !host.needs_gpu_settle_for_bake() {
                break;
            }
        }
        let pending = host.take_pending_list_flips();
        let mut promoted = 0usize;
        if !pending.is_empty() {
            let this_list = (std::ptr::from_ref(list) as usize, list.epoch());
            let sampled = UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 0,
                written: false,
            };
            for item in pending {
                let (origin, index, handle, key) = (item.origin, item.index(), item.handle(), item.key());
                if !host.slot_still_at(handle, key) {
                    continue;
                }
                let Some(view) = crate::descriptor::view(handle) else {
                    continue;
                };
                if let View::Placed(_, resource, desc) = &view {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    let len = crate::resource::placed_bytes(resource).unwrap_or(1);
                    if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                        host.restore_pending_list_flip(item);
                        continue;
                    }
                }
                if sync.is_some() || origin != this_list {
                    let placed = crate::descriptor::host::placed_texture(&view);
                    if let Some(&View::Shader(resource, _)) = placed.as_ref().map(|p| &p.view).or(Some(&view)) {
                        let resource = resource as This;
                        let texture = crate::resource::host_resource(resource);
                        let title_fills = texture.is_some_and(crate::texture::title_written);
                        let first = match (&placed, &view) {
                            (Some(_), View::Placed(_, _, desc)) => crate::resource::first_mip(desc),
                            _ => 0,
                        };
                        if let (Some(sync), Some(copy)) = (sync.as_deref_mut(), crate::resource::host_copy(resource)) {
                            sync.keep.push(copy);
                        }
                        if title_fills
                            && !crate::texture::ahead::there(resource)
                            && (sync.is_some() || !crate::texture::unchanged(resource, first))
                        {
                            let was_staged = crate::texture::is_staged(resource);
                            let _ = crate::residency::take_staging_deferred();
                            readable(list, sampled.kind, &view);
                            let failed = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
                            if !was_staged {
                                crate::texture::unstage(resource);
                            }
                            if failed {
                                host.restore_pending_list_flip(item);
                                continue;
                            }
                        }
                    }
                }
                if let Some(sync) = sync.as_deref_mut() {
                    sync.publish.push((index, handle, key));
                } else {
                    let _ = host.mirror(index, handle, true);
                }
                promoted += 1;
            }
        }
        if drained > 0 || settled || flipped > 0 || promoted > 0 {
            let n = RESCUED[0].fetch_add(1, Ordering::Relaxed) + 1;
            let all_drained = RESCUED[1].fetch_add(drained as u64, Ordering::Relaxed) + drained as u64;
            let all_flipped = RESCUED[2].fetch_add(flipped as u64, Ordering::Relaxed) + flipped as u64;
            let all_promoted = RESCUED[3].fetch_add(promoted as u64, Ordering::Relaxed) + promoted as u64;
            if n.is_power_of_two() {
                tracing::info!(
                    frame = crate::frame::current(),
                    flushes = n,
                    drained_ahead = all_drained,
                    flipped = all_flipped,
                    promoted_from_lists = all_promoted,
                    settled,
                    "flushed deferred texture stand-ins before decoration bake"
                );
            }
        }
    }

    /// Whether a graphics draw is a one-shot texture compositor / decoration
    /// bake whose bindless texture inputs must be flushed and up to date
    /// before recording the draw. Matches known bake pixel/geometry shaders
    /// and structurally detects depth-less 4+ MRT square atlas bakes
    /// (`>= 512x512`) so unseen NPC/head/clothing shader permutations never
    /// bake `neutral()` or `null` stand-ins into permanent ped textures.
    fn is_bake_draw(&self, p: &HostPipeline) -> bool {
        let shader_bake = if bind_fast()
            && let Some((_, _, made, is_bake)) = self.host_cache.get()
            && made == std::ptr::from_ref(p) as usize
        {
            is_bake
        } else {
            p.stages.iter().any(|s| bake_shader(&s.shader.hash))
        };
        if shader_bake {
            return true;
        }
        if crate::host::heap_sweep_fast() || bind_fast() {
            if let Some(cached) = self.bake_targets_cache.get() {
                return cached;
            }
            let b = bake_targets(self.depth, &self.targets, target_size);
            self.bake_targets_cache.set(Some(b));
            b
        } else {
            bake_targets(self.depth, &self.targets, target_size)
        }
    }

    /// Before a draw: if it is one of the title's bakes (by its title
    /// pipeline's shaders, or by its targets as [`State::is_bake_draw`]) and
    /// its host pipeline is not made yet, waits for that pipeline
    /// (`crate::pipeline::wait_if_bake`), so the draw is recorded rather than
    /// dropped. `VICTORY_BAKE_WAIT=0`: not (dropped as before).
    fn wait_if_bake(&self) {
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            return;
        }
        crate::pipeline::wait_if_bake(self.pipeline as This, || bake_targets(self.depth, &self.targets, target_size));
    }

    /// Heap slot indices among the words a decoration bake reads from its
    /// constants and pixel-stage buffers, so [`State::bring_bake_sources`]
    /// can verify those textures are uploaded before the bake runs.
    fn bake_sources(&self, p: &HostPipeline, heap: &crate::descriptor::Heap) -> Vec<u32> {
        const MOST_BYTES: u64 = 64 << 10;
        let read = |address: u64, len: u64, words: &mut Vec<u32>| {
            let mut bytes = vec![0u8; (len.min(MOST_BYTES) as usize) & !3];
            if !bytes.is_empty() && crate::host::read_into(address as *const u8, &mut bytes) {
                words.extend(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])));
            }
        };
        let roots = self.roots_ref(false);
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = roots.get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut words = Vec::new();
        // (Vertex or mesh stage, then the pixel stage: the one that samples.)
        let last = p.stages.len().saturating_sub(1);
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            // Constants first: they say which records the buffers' are.
            let mut range = None;
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Cbv) {
                let Some(View::Constant(address, size)) = entry(u.slot, u.table_offset_dwords) else {
                    continue;
                };
                let from = words.len();
                read(address, u64::from(size), &mut words);
                range = bake_record_range(&words[from..]).or(range);
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Constants) {
                if let Some(Root::Constants(constants)) = roots.get(usize::from(u.slot)) {
                    words.extend_from_slice(constants);
                }
            }
            // The pixel stage's buffers alone: a mesh stage's are vertices and
            // meshlets, whose small integers would name slots by the hundred.
            if i != last {
                continue;
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Srv) {
                let Some((address, len)) = entry(u.slot, u.table_offset_dwords)
                    .as_ref()
                    .and_then(crate::descriptor::host::buffer_range)
                else {
                    continue;
                };
                let stride = u64::from(u.stride);
                match range {
                    Some((first, end)) if stride > 0 && u64::from(end) * stride <= len => {
                        let at = u64::from(first) * stride;
                        read(address + at, u64::from(end - first) * stride, &mut words);
                    }
                    _ => read(address, len, &mut words),
                }
            }
        }
        bake_candidates(words, |w| {
            heap.handle(w).and_then(crate::descriptor::view).as_ref().is_some_and(|view| {
                crate::descriptor::host::is_texture_view(view) && !matches!(view, View::Shader(0, _))
            })
        })
    }

    /// Ensures the texture sources named by [`State::bake_sources`] are up to
    /// date on `list` before a decoration bake runs; returns the counts for
    /// [`BAKE_SOURCES`]. `VICTORY_BAKE_SOURCES=0`: off.
    fn bring_bake_sources(
        &self,
        list: &HostList,
        p: &HostPipeline,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        sync: &mut BakeSync,
    ) -> Option<[u64; BAKE_SOURCE_COUNTS]> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_BAKE_SOURCES").is_none_or(|v| v != "0")) {
            return None;
        }
        let mut n = [0u64; BAKE_SOURCE_COUNTS];
        n[0] = 1;
        for index in self.bake_sources(p, heap) {
            let Some(handle) = heap.handle(index) else { continue };
            let Some((view, key)) = host.prepare_bake_slot(index, handle) else { continue };
            n[1] += 1;
            let placed = crate::descriptor::host::placed_texture(&view);
            let resource = match placed.as_ref().map(|p| &p.view).or(Some(&view)) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => continue,
            };
            let mut first = 0;
            if let View::Placed(false, desc_words, desc) = &view {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                first = crate::resource::first_mip_for(desc_words, desc);
                let len = crate::resource::placed_bytes_from(desc_words, first).unwrap_or(1);
                if crate::texture::mapped_bytes(address as *const u8, len as usize) == 0 {
                    n[6] += 1;
                    continue;
                }
            }
            let shown = host.texture_slot_made_from(index, handle);
            let had_copy = crate::resource::made_copy(resource).is_some();
            let Some(texture) = crate::resource::host_resource(resource) else {
                n[8] += 1;
                bake_source_failed(index, &view, "the host has no copy of it (refused)");
                continue;
            };
            if crate::resource::is_aliased(resource) {
                readable(list, ResourceType::Srv, &view);
                n[if shown { 2 } else { 5 }] += 1;
                if !shown {
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            if !crate::texture::title_written(texture) || crate::texture::host_wrote(resource as usize) {
                if shown {
                    n[2] += 1;
                } else {
                    n[5] += 1;
                    sync.publish.push((index, handle, key));
                }
                continue;
            }
            if shown && crate::texture::unchanged(resource, first) {
                n[2] += 1;
                continue;
            }
            n[if !shown { 3 } else if !had_copy { 4 } else { 7 }] += 1;
            if crate::texture::upload_listed(list, resource, first) {
                sync.publish.push((index, handle, key));
                continue;
            }
            let was_staged = crate::texture::is_staged(resource);
            let _ = crate::residency::take_staging_deferred();
            crate::texture::UPLOAD_STAGED.set(false);
            readable(list, ResourceType::Srv, &view);
            let why = if crate::residency::take_staging_deferred() {
                Some("its staging buffer was deferred")
            } else if crate::residency::upload_refused() {
                Some("uploads are refused for a moment after the host ran out of memory")
            } else if !crate::texture::UPLOAD_STAGED.get() {
                Some("no upload was recorded (no console layout, an XOR mode, or no staging buffer)")
            } else {
                None
            };
            if !was_staged {
                crate::texture::unstage(resource);
            }
            if let Some(why) = why {
                n[8] += 1;
                bake_source_failed(index, &view, why);
                continue;
            }
            if let Some(copy) = crate::resource::host_copy(resource) {
                sync.keep.push(copy);
            }
            sync.publish.push((index, handle, key));
        }
        Some(n)
    }

    /// Runs the pass that uploads textures picked by index
    /// ([`State::heap_textures`]) where nothing has asked for it yet
    /// ([`early_budgets`]): once a frame for a few milliseconds, at the
    /// frame's first draw with a view heap set, and with a larger budget
    /// of its own before every draw whose pixel shader is one of the
    /// title's bake programs. For decoration bakes, uploads run synchronously
    /// on a dedicated internal command list and descriptors are published only
    /// after the GPU copy finishes so concurrent `VICTORY_THIN=1` lists can
    /// never submit a bake draw ahead of its texture uploads.
    fn early_textures(&self, list: &HostList, p: &HostPipeline, compute: bool) {
        if compute {
            return;
        }
        let (early_ms, bake_ms) = early_budgets();
        if early_ms == 0 && bake_ms == 0 {
            return;
        }
        // The long budget only while the queue is long (the title's load,
        // where it bakes its characters once for the run: 10,000-15,000
        // slots due at its first bake draws); a bake in play gets at most
        // 1.5 s so a larger `VICTORY_BAKE_TEXTURES_MS` costs no hitches in play.
        let bake_ms = if HEAP_TEXTURES_QUEUE[0].load(Ordering::Relaxed) > 2_000 {
            bake_ms
        } else {
            bake_ms.min(1_500)
        };
        let is_bake = bake_ms > 0 && self.is_bake_draw(p);
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        // The milliseconds this frame's bake draws have taken so far: a
        // frame has several, and together they get `bake_ms`.
        static BAKED_MS: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        let first = if crate::host::heap_sweep_fast() {
            FRAME.load(Ordering::Relaxed) != frame && FRAME.swap(frame, Ordering::Relaxed) != frame
        } else {
            FRAME.swap(frame, Ordering::Relaxed) != frame
        };
        if first {
            BAKED_MS.store(0, Ordering::Relaxed);
        }
        if !is_bake && !(first && early_ms > 0) {
            return;
        }
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return;
        };
        let Some(host) = heap.host() else {
            return;
        };
        if is_bake {
            let began = std::time::Instant::now();
            let mut bake_slot = BAKE_UPLOAD.lock().unwrap_or_else(|e| e.into_inner());
            let gpu = crate::host::host();
            if bake_slot.is_none()
                && let Some(gpu) = gpu
            {
                match gpu.new_list() {
                    Ok(upload_list) => *bake_slot = Some(BakeList(upload_list)),
                    Err(e) => tracing::warn!(error = %e, "no host list for synchronous bake uploads"),
                }
            }
            let exact = bake_exact();
            if let (Some(gpu), Some(BakeList(bake_list))) = (gpu, bake_slot.as_ref()) {
                let mut sync = BakeSync { publish: Vec::new(), keep: Vec::new() };
                crate::texture::BAKING.set(exact);
                self.flush_for_bake(bake_list, host, Some(&mut sync));
                let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
                let run_pass = left > 0
                    && (first
                        || !exact
                        || {
                            let (writes, noted) = host.texture_news();
                            noted || BAKE_SERVED.load(Ordering::Relaxed) != writes + 1
                        });
                let mut served = false;
                if run_pass {
                    let n = EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_power_of_two() {
                        let [slots, due, ..] = HEAP_TEXTURES_QUEUE.each_ref().map(|c| c.load(Ordering::Relaxed));
                        tracing::info!(
                            frame,
                            bakes = n,
                            queued_at_the_last_pass = slots,
                            due_at_the_last_pass = due,
                            uploaded_so_far = HEAP_TEXTURES.load(Ordering::Relaxed),
                            "a draw of the title's decoration bake: textures picked by index are uploaded synchronously first (VICTORY_BAKE_TEXTURES_MS=0: not)"
                        );
                    }
                    BAKE_SERVED.store(0, Ordering::Relaxed);
                    PASS_BUDGET.set(Some((left, 2 << 30, true)));
                    served = self.heap_textures(bake_list, heap, host, Some(&mut sync));
                    PASS_BUDGET.set(None);
                }
                if let Some(n) = self.bring_bake_sources(bake_list, p, heap, host, &mut sync) {
                    note_bake_sources(frame, n);
                }
                crate::texture::BAKING.set(false);
                flush_bake_chunk(gpu, bake_list, host, &mut sync);
                if run_pass && served && exact {
                    BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
                }
                BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
                return;
            }
            // Fallback when no host GPU list can be created (e.g. headless tests).
            crate::texture::BAKING.set(exact);
            self.flush_for_bake(list, host, None);
            crate::texture::BAKING.set(false);
            let left = bake_ms.saturating_sub(BAKED_MS.load(Ordering::Relaxed));
            if left == 0 {
                return;
            }
            if !first && exact {
                let (writes, noted) = host.texture_news();
                if !noted && BAKE_SERVED.load(Ordering::Relaxed) == writes + 1 {
                    return;
                }
            }
            EARLY_TEXTURE_PASSES[1].fetch_add(1, Ordering::Relaxed);
            PASS_BUDGET.set(Some((left, 2 << 30, true)));
            crate::texture::BAKING.set(exact);
            let _ = self.heap_textures(list, heap, host, None);
            crate::texture::BAKING.set(false);
            PASS_BUDGET.set(None);
            BAKED_MS.fetch_add(began.elapsed().as_millis() as u64, Ordering::Relaxed);
            return;
        }
        let budget = if first && early_ms > 0 {
            (early_ms, 64 << 20)
        } else {
            return;
        };
        EARLY_TEXTURE_PASSES[0].fetch_add(1, Ordering::Relaxed);
        PASS_BUDGET.set(Some((budget.0, budget.1, false)));
        let _ = self.heap_textures(list, heap, host, None);
        PASS_BUDGET.set(None);
    }

    /// The queue's side of the card accounting line
    /// (`crate::resource::card_accounting`, which says what the line
    /// holds): the slots that are due, by what their texture has on the
    /// card. Off unless `VICTORY_CARD_ACCOUNTING=1`; then at the first pass
    /// that finds the card without room, and every five seconds after it.
    /// Nothing is made, uploaded or counted as used here. For 18,000 due
    /// slots: 18,000 looks at a title slot and at the texture it views, a
    /// lock each, some milliseconds of the thread that records the frame.
    fn card_accounting(
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        frame: u64,
        room: bool,
    ) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ACCOUNTING").is_some_and(|v| v == "1")) {
            return;
        }
        // When the next line is due (0: none yet, the card has had room).
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms().max(1);
        let next = NEXT.load(Ordering::Relaxed);
        // (With levels on demand the card may never be without room: the
        // lines then start with the first texture made that way.)
        let by_level = crate::tiles::STATS[4].load(Ordering::Relaxed) > 0;
        let due_now = if next == 0 { !room || by_level } else { now >= next };
        if !due_now || NEXT.compare_exchange(next, now + 5000, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            return;
        }
        // Due slots; of them uploaded before; of them viewing nothing the
        // title fills; and the textures (each once) whose host copy is
        // alive, with their bytes on the card.
        let mut due = [0u64; 5];
        // Textures (each once) that never had a host copy, and ones whose
        // host copy was let go: where their memory is, and its bytes.
        let (mut never, mut gone) = (Vec::new(), Vec::new());
        let mut seen = std::collections::BTreeSet::new();
        for (index, uploaded) in host.texture_slots_all_due(frame) {
            due[0] += 1;
            due[1] += u64::from(uploaded);
            let state = match heap.handle(index).and_then(crate::descriptor::view) {
                Some(View::Placed(false, resource, desc)) if resource[0] != 1 => {
                    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                    match crate::resource::placed_known(address, &resource) {
                        Some(texture) => crate::resource::copy_state(texture),
                        // No title texture was made for it: the pass never
                        // got as far as making one.
                        None => Some((0, crate::resource::placed_bytes(&resource).unwrap_or(0), address)),
                    }
                }
                Some(View::Shader(object, _)) if crate::resource::title_fills(object as This) => {
                    crate::resource::copy_state(object as This)
                }
                _ => None,
            };
            let Some((state, bytes, memory)) = state else {
                due[2] += 1;
                continue;
            };
            if !seen.insert(memory) {
                continue;
            }
            match state {
                2 => {
                    due[3] += 1;
                    due[4] += bytes;
                }
                1 => gone.push((memory, bytes)),
                _ => never.push((memory, bytes)),
            }
        }
        crate::resource::card_accounting(room, due, never, gone);
    }

    /// The texture side of [`State::heap_buffers`]: textures the title fills
    /// itself (streamed pages, layout-library copies) whose views sit in the
    /// view heap are created (placed textures have no host texture until
    /// something reads them) and uploaded, as a table read would do, for
    /// shaders that pick them by a computed index. Within a budget of bytes
    /// per frame and in all; the rest waits for later lists and frames.
    /// The most recently written slots first (`TextureQueue::due`); slots
    /// draws read through tables are not in the queue.
    /// shortcut: uploaded once, and again only when the title rewrites the
    /// slot. A placed texture not all mapped yet is uploaded with what is
    /// there and looked at again (1, 2, 4, ... frames later, at most about
    /// a second): uploaded again when its resident ranges or their backing
    /// change. The runtime also makes slots due when mappings or writes are reported.
    /// `VICTORY_HEAP_TEXTURES=0` turns it off.
    fn heap_textures(
        &self,
        list: &HostList,
        heap: &crate::descriptor::Heap,
        host: &crate::descriptor::host::HostHeap,
        mut sync: Option<&mut BakeSync>,
    ) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_TEXTURES").is_none_or(|v| v != "0")) {
            return true;
        }
        /// Marks this thread as the pass's while it runs
        /// (`crate::descriptor::IN_TEXTURE_PASS`).
        struct InPass(bool);
        impl Drop for InPass {
            fn drop(&mut self) {
                crate::descriptor::IN_TEXTURE_PASS.set(self.0);
            }
        }
        let _in_pass = InPass(crate::descriptor::IN_TEXTURE_PASS.replace(true));
        let entered = std::time::Instant::now();
        let memory = crate::host::host().and_then(|h| h.video_memory());
        // `VICTORY_TEXTURE_STAGE_MB` sets it: a backlog of tens of thousands of
        // textures (a scene's first minutes) then drains in fewer frames.
        static PER_FRAME_MB: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let asked = *PER_FRAME_MB.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok())
        });
        let per_frame = match asked {
            Some(mb) => mb << 20,
            None => {
                let base = staging_budget_per_frame(memory.map(|[budget, ..]| budget));
                if crate::residency::limited_host_ram() {
                    base.min(128 << 20)
                } else {
                    base
                }
            }
        };
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        static SPENT: AtomicU64 = AtomicU64::new(0);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) != frame {
            SPENT.store(0, Ordering::Relaxed);
        }
        let mut room = crate::resource::room(memory);
        let mut since_asked = 0u64;
        if !room {
            HEAP_TEXTURES_FULL.fetch_add(1, Ordering::Relaxed);
            once!("textures picked by index: the card has no room for more; they wait");
        }
        let mut refused = 0;
        let baking = crate::texture::BAKING.get();
        before(0, || {
            // Room again: the slots held back while the card was full are due
            // now (`full_card_pass`).
            if room {
                host.texture_slots_room(frame);
            }
            // Slots whose texture's memory the runtime mapped, unmapped or
            // wrote since the last pass are due again.
            host.texture_slots_remapped(frame);
            if baking {
                host.texture_slots_bake_written(frame);
            }
            host.texture_slots_short(frame);
        });
        before(1, || {
            // The slots of textures whose first level with memory (levels on
            // demand), or whose host copy for one with more levels, changed since
            // the last pass are made again from it; those whose new view's upload
            // has run are made from that.
            host.texture_views_remade();
            host.texture_slots_flip();
        });
        // While sparse mip demotion is not active (`vram < Orange && commit < Red`),
        // retry textures whose earlier upload left a held level without tiles.
        if room && crate::residency::can_retry_sparse() {
            before(0, || host.texture_slots_waiting(frame));
        }
        let required = PASS_BUDGET.get().is_some_and(|(_, _, bake)| bake);
        let (mut due, mut known, census) =
            before(2, || host.texture_slots_due_known(frame, if baking { 1 << 16 } else { 4096 }));
        // (Those that are due later after all that are due.)
        let on_time = due.len();
        if baking {
            before(2, || {
                let taken: std::collections::HashSet<u32> = due.iter().map(|&(index, _)| index).collect();
                static AHEAD: AtomicU64 = AtomicU64::new(u64::MAX);
                let again = AHEAD.swap(frame, Ordering::Relaxed) == frame;
                let (ahead, ahead_known, _) = host.texture_slots_due_known(frame + BAKE_AHEAD[usize::from(again)], 1 << 16);
                for (slot, knew) in ahead.into_iter().zip(ahead_known) {
                    if !taken.contains(&slot.0) {
                        due.push(slot);
                        known.push(knew);
                    }
                }
            });
        }
        HEAP_TEXTURES_WAITING.store(census[0], Ordering::Relaxed);
        for (count, now) in HEAP_TEXTURES_QUEUE.iter().zip(census) {
            count.store(now, Ordering::Relaxed);
        }
        Self::card_accounting(heap, host, frame, room);
        static PASSED: AtomicU64 = AtomicU64::new(0);
        let now = crate::host::now_ms();
        let took = now.saturating_sub(PASSED.swap(now, Ordering::Relaxed)).max(1);
        let most = (4000 / took).clamp(16, 256);
        let sampled = UsedResource {
            kind: ResourceType::Srv,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
            written: false,
        };
        static SPAN_MS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        let span_asked = *SPAN_MS.get_or_init(|| {
            std::env::var("VICTORY_TEXTURE_STAGE_MS").ok().and_then(|v| v.trim().parse().ok())
        });
        let span_ms = span_asked.unwrap_or(250);
        let span = std::time::Duration::from_millis(span_ms);
        static CATCHUP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let catchup = *CATCHUP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_CATCHUP").is_none_or(|v| v != "0"));
        let pressured_gameplay = !required && span_asked.is_none() && crate::residency::pressured();
        let (per_frame, span) = if pressured_gameplay {
            let cap_ms = if crate::residency::critical_commit() { 16 } else { 24 };
            (per_frame, std::time::Duration::from_millis(span_ms.min(cap_ms)))
        } else if catchup && on_time >= 1024 {
            (per_frame * 3, span * 3)
        } else {
            (per_frame, span)
        };
        let (span, bytes_at_most) = match PASS_BUDGET.get() {
            Some((ms, bytes, _)) => {
                (std::time::Duration::from_millis(ms), SPENT.load(Ordering::Relaxed).saturating_add(bytes))
            }
            None => (span, per_frame),
        };
        let bytes_at_most = if required || asked.is_some() {
            bytes_at_most
        } else {
            crate::residency::prefetch_limit(
                bytes_at_most,
                crate::residency::pressured(),
                crate::residency::critical_commit(),
                crate::residency::limited_host_ram(),
                crate::texture::live_staging_bytes(),
            )
        };

        let frame_pass = !required && !baking && sync.is_none();
        let span = match texspk_pass_ms() {
            Some(cap) if frame_pass => {
                if PASS_FRAME.swap(frame, Ordering::Relaxed) != frame {
                    PASS_FRAME_NANOS.store(0, Ordering::Relaxed);
                }
                pass_span_left(span, cap, PASS_FRAME_NANOS.load(Ordering::Relaxed))
            }
            _ => span,
        };
        let fair = crate::descriptor::host::fair_due() >= 2;
        let began = std::time::Instant::now();
        HEAP_TEXTURE_REST[7].fetch_add(began.duration_since(entered).as_nanos() as u64, Ordering::Relaxed);
        let kind = match PASS_BUDGET.get() {
            None => 0,
            Some((_, _, false)) => 1,
            Some((_, _, true)) => 2,
        };
        HEAP_TEXTURE_PASSES[kind].fetch_add(1, Ordering::Relaxed);
        if sync.is_none() {
            BAKE_SERVED.store(0, Ordering::Relaxed);
        }
        let mut served = true;
        let mut bake_chunk_bytes = 0u64;
        let mut tells = Tells { host, told: Vec::with_capacity(Tells::BATCH) };
        use crate::descriptor::host::Told;
        for ((index, write), knew) in due.into_iter().zip(known) {
            let at_time = began.elapsed() > span;
            if at_time || SPENT.load(Ordering::Relaxed) >= bytes_at_most {
                HEAP_TEXTURE_PASSES[if at_time { 6 } else { 7 }].fetch_add(1, Ordering::Relaxed);
                served = false;
                break;
            }
            outcome(slot_outcome::TAKEN);
            let mut again_in = RECHECK_FRAMES[0];
            let checked = match knew {
                knew if queue_batch() && host.texture_slot_write(index) == Some(write) => knew,
                _ => rest(0, || host.texture_slot_checked(index)),
            };
            let mut changed_before = checked.map_or(0, |c| c.3 & FOUND_CHANGED);
            if let Some((at, len, print, looks, uploaded)) = checked {
                let mut read = 0;
                let whole = || {
                    if len <= crate::texture::FINGERPRINTED || frame <= uploaded + 1 || !whole_look_room(frame, 0) {
                        return None;
                    }
                    let held = heap.handle(index).and_then(crate::descriptor::view).as_ref().and_then(held_of)?;
                    if !whole_look_room(frame, held.1 as u64) {
                        return None;
                    }
                    read = held.1 as u64;
                    Some(held)
                };
                let started = std::time::Instant::now();
                let found = timed(0, || look_again(at, len, print, whole));
                if read > 0 {
                    whole_look_spent(frame, read, started.elapsed());
                }
                let Some(by_whole) = found else {
                    HEAP_TEXTURES_RECHECKED[0].fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::UNCHANGED);
                    let tail = if looks & FOUND_CHANGED != 0
                        && RECHECK_FRAMES.get(usize::from(looks & !FOUND_CHANGED) + 1).is_none()
                    {
                        let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                            View::Placed(false, resource, desc) => crate::resource::first_mip_for(&resource, &desc),
                            _ => 0,
                        });
                        let aliased = first > 0
                            && crate::inplace::has_aliases(at as usize & !0xffff, (at + len) as usize);
                        tail_for_slot(recheck_tail(most), first, aliased)
                    } else {
                        recheck_tail(most)
                    };
                    tells.tell(index, write, match next_look(looks, tail) {
                        Some((wait, looks)) => Told::Recheck(frame + wait, (at, len), print, looks, uploaded),
                        None => Told::Done(None),
                    });
                    continue;
                };
                HEAP_TEXTURES_WHOLE[3].fetch_add(u64::from(by_whole), Ordering::Relaxed);
                let n = HEAP_TEXTURES_RECHECKED[1].fetch_add(1, Ordering::Relaxed);
                let log_warn = n < 200 || n.is_multiple_of(1000);
                let first = heap.handle(index).and_then(crate::descriptor::view).map_or(0, |view| match view {
                    View::Placed(false, resource, desc) => crate::resource::first_mip_for(&resource, &desc),
                    _ => 0,
                });
                let span_from = at as usize & !0xffff;
                let span_to = (at + len) as usize;
                let elsewhere = if log_warn || first > 0 {
                    crate::inplace::shown_elsewhere(span_from, span_to)
                } else {
                    Vec::new()
                };
                let aliased = !elsewhere.is_empty()
                    || (first > 0 && crate::inplace::has_aliases(span_from, span_to));
                (again_in, changed_before) = recheck_after_change(first, aliased, recheck_soon());
                if log_warn {
                    tracing::warn!(
                        first_level = first,
                        blocks_shown_elsewhere = elsewhere.len(),
                        slot = index,
                        address = format_args!("{at:#x}"),
                        bytes = len,
                        frames_after_upload = frame.saturating_sub(uploaded),
                        looks = looks & !FOUND_CHANGED,
                        found_before = looks & FOUND_CHANGED != 0,
                        whole_look = by_whole,
                        changed = n + 1,
                        "a texture picked by index changed after its upload with nothing to tell of it: uploaded again"
                    );
                }
            }
            let mut partly = None;
            let mut there = None;
            let held = rest(1, || heap.handle(index).and_then(crate::descriptor::view));
            if let Some(View::Placed(false, resource, desc)) = &held {
                let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
                let first = crate::resource::first_mip_for(resource, desc);
                let len = crate::resource::placed_bytes_from(resource, first).unwrap_or(1);
                let coverage = timed(1, || crate::texture::mapped_coverage::<true>(address as *const u8, len as usize));
                let mapped = coverage.bytes;
                if mapped == 0 {
                    HEAP_TEXTURES_AWAY.fetch_add(1, Ordering::Relaxed);
                    outcome(slot_outcome::AWAY);
                    rest(0, || {
                        host.texture_slot_gone(index);
                        host.texture_slot_away(index);
                    });
                    tells.tell(index, write, Told::Later(frame, most));
                    continue;
                }
                rest(0, || host.texture_slot_here(index));
                there = Some(mapped);
                if mapped < len {
                    if coverage == rest(0, || host.texture_slot_mapped(index)) {
                        HEAP_TEXTURES_PARTLY[0].fetch_add(1, Ordering::Relaxed);
                        outcome(slot_outcome::NO_MORE);
                        let most = if fair { most.min(PART_LOOK_FRAMES) } else { most };
                        tells.tell(index, write, Told::Later(frame, most));
                        continue;
                    }
                    if !crate::texture::committed(address as *const u8, 1) {
                        HEAP_TEXTURES_PARTLY[2].fetch_add(1, Ordering::Relaxed);
                    }
                    partly = Some(coverage);
                }
            }
            if let Some(View::Shader(object, _)) = held
                && crate::resource::buffer_bytes(object as This).is_none()
                && !crate::resource::title_fills(object as This)
            {
                outcome(slot_outcome::NOTHING);
                HEAP_TEXTURE_NOTHING[0].fetch_add(1, Ordering::Relaxed);
                tells.tell(index, write, Told::Done(None));
                continue;
            }
            if !room {
                let has_its_texture = reupload_when_full()
                    && rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_made_from(index, handle)));
                if !has_its_texture {
                    refused += 1;
                    outcome(slot_outcome::HELD);
                    if full_card_pass() {
                        tells.tell(index, write, Told::Held(frame + most));
                        if refused > 1024 {
                            break;
                        }
                    } else if refused > 256 {
                        break;
                    }
                    continue;
                }
                let n = HEAP_TEXTURES_REUPLOADED_FULL.fetch_add(1, Ordering::Relaxed) + 1;
                if n == 1 || n.is_multiple_of(500) {
                    tracing::info!(
                        so_far = n,
                        slot = index,
                        "a texture already on the card is brought up to date although the card has no room for new ones"
                    );
                }
            }
            if !rest(6, || crate::residency::admit_texture_pass(required)) {
                served = false;
                break;
            }
            let sync_bake = sync.is_some();
            let shows_other = !baking
                && !sync_bake
                && crate::resource::held_span_only()
                && rest(1, || heap.handle(index).is_some_and(|handle| host.texture_slot_shows_other(index, handle)));
            let late = !shows_other
                && !baking
                && !sync_bake
                && crate::descriptor::host::show_after()
                && rest(1, || heap.handle(index).is_some_and(|handle| !host.texture_slot_made_from(index, handle)));
            let (view, bake_key) = timed(6, || {
                if sync_bake {
                    match heap.handle(index).and_then(|handle| host.prepare_bake_slot(index, handle)) {
                        Some((view, key)) => (Some(view), Some(key)),
                        None => (None, None),
                    }
                } else if shows_other || late {
                    (held.clone(), None)
                } else {
                    (heap.handle(index).and_then(|handle| host.mirror(index, handle, true)), None)
                }
            });
            let at_once = |nothing: bool| {
                if (late || bake_key.is_some()) && let Some(handle) = heap.handle(index) {
                    HEAP_TEXTURE_NOTHING[3].fetch_add(u64::from(nothing), Ordering::Relaxed);
                    shown(0, || {
                        let _ = host.mirror(index, handle, true);
                    });
                }
            };
            let placed = timed(6, || view.as_ref().and_then(crate::descriptor::host::placed_texture));
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            let resource = match placed.as_ref().map(|p| &p.view).or(view.as_ref()) {
                Some(&View::Shader(resource, _)) => resource as This,
                _ => {
                    at_once(true);
                    outcome(slot_outcome::NOTHING);
                    HEAP_TEXTURE_NOTHING[1].fetch_add(1, Ordering::Relaxed);
                    tells.tell(index, write, Told::Done(None));
                    continue;
                }
            };
            let texture = timed(5, || crate::resource::host_resource(resource));
            if crate::residency::upload_refused() {
                served = false;
                break;
            }
            if texture.is_none() && crate::resource::retrying(resource) {
                tells.tell(index, write, Told::Held(frame + 1));
                continue;
            }
            let title_fills = rest(6, || texture.is_some_and(crate::texture::title_written));
            if !title_fills {
                at_once(true);
                outcome(slot_outcome::NOTHING);
                HEAP_TEXTURE_NOTHING[2].fetch_add(1, Ordering::Relaxed);
                tells.tell(index, write, Told::Done(None));
                continue;
            }
            let tabled = rest(6, || crate::texture::is_staged(resource));
            let first = match (&placed, &view) {
                (Some(_), Some(View::Placed(_, resource, desc))) => crate::resource::first_mip_for(resource, desc),
                _ => 0,
            };
            let same = !tabled && timed(2, || crate::texture::unchanged(resource, first));
            if same {
                HEAP_TEXTURES_SAME.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::SAME);
                if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                    if let Some(copy) = crate::resource::host_copy(resource) {
                        sync.keep.push(copy);
                    }
                    sync.publish.push((index, handle, key));
                } else {
                    if shows_other && let Some(handle) = heap.handle(index) {
                        shown(2, || {
                            let _ = host.mirror(index, handle, true);
                        });
                    }
                    if late && texture.is_some_and(crate::pool::fresh) && !crate::texture::ahead::there(resource) {
                        if let Some(handle) = heap.handle(index) {
                            shown(1, || host.texture_slot_show_after(list, index, handle));
                        }
                    } else {
                        at_once(false);
                    }
                }
                let again = partly.map(|mapped| (frame + 1, mapped));
                let memory = rest(2, || {
                    let memory = if again.is_none() && heap_recheck() { crate::texture::title_span(resource, first) } else { None };
                    memory.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
                });
                tells.tell(index, write, match memory {
                    Some((at, len, print)) => Told::Recheck(frame + again_in, (at, len), print, changed_before, frame),
                    None => Told::Done(again),
                });
                continue;
            }
            let ahead = if late && !tabled && texture.is_some_and(crate::pool::fresh) {
                rest(3, || {
                    crate::texture::ahead::take(resource, first, there.filter(|_| partly.is_none()).unwrap_or(u64::MAX))
                })
            } else {
                None
            };
            if let Some(ahead) = &ahead {
                use crate::texture::ahead::Taken;
                let (Taken::New(job) | Taken::Known(job)) = ahead;
                rest(3, || {
                    if let Some(handle) = heap.handle(index) {
                        host.texture_slot_show_ahead(job, index, handle);
                    }
                    if let Taken::New(job) = ahead {
                        crate::texture::ahead::send(job);
                    }
                });
            }
            if ahead.is_none() && crate::residency::upload_refused() {
                served = false;
                break;
            }
            let late = late && ahead.is_none();
            let _ = crate::residency::take_staging_deferred();
            if let Some(view) = &view
                && ahead.is_none()
            {
                crate::texture::PICKING.set(Some(there.filter(|_| partly.is_none()).unwrap_or(u64::MAX)));
                timed(3, || readable(list, sampled.kind, view));
                crate::texture::PICKING.set(None);
            }
            if ahead.is_none()
                && (crate::residency::take_staging_deferred() || crate::residency::upload_refused())
            {
                served = false;
                break;
            }
            if let (Some(sync), Some(key), Some(handle)) = (sync.as_deref_mut(), bake_key, heap.handle(index)) {
                if let Some(copy) = crate::resource::host_copy(resource) {
                    sync.keep.push(copy);
                }
                sync.publish.push((index, handle, key));
            }
            if shows_other && let Some(handle) = heap.handle(index) {
                shown(2, || host.texture_slot_flip(list, index, handle));
            }
            if late && let Some(handle) = heap.handle(index) {
                shown(1, || host.texture_slot_show_after(list, index, handle));
            }
            #[cfg(feature = "diagnostics")]
            if crate::book::on()
                && let Some(texture) = texture.filter(|t| crate::pool::fresh(t))
            {
                use windows::core::Interface;
                let raw = texture.as_raw() as usize;
                let asked = crate::host::submissions();
                list.defer_host(move || {
                    let (started, finished) = crate::host::submissions();
                    crate::book::note(raw, || {
                        format!(
                            "; upload for slot {index} recorded at submissions {asked:?}, sent as submission {started} (finished {finished}) at {:.3} s",
                            crate::host::now_ms() as f64 / 1e3
                        )
                    });
                });
            }
            static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !GONE.load(Ordering::Relaxed)
                && let Some(why) = rest(6, crate::descriptor::host::device_removed)
            {
                GONE.store(true, Ordering::Relaxed);
                let text: String = format!("{view:?}").chars().take(300).collect();
                tracing::error!(why, slot = index, "the host device went while textures picked by index were made ready; last: {text}");
                crate::host::log_removal_context();
                return false;
            }
            let (bytes, whole) = rest(5, || crate::texture::staged(resource, there.is_none())).unwrap_or((0, true));
            let again = match partly {
                Some(mapped) => Some((frame + 1, mapped)),
                None => (!whole).then_some((frame + if fair { most.min(120) } else { 120 }, crate::texture::Coverage::UNKNOWN)),
            };
            if again.is_some() {
                HEAP_TEXTURES_PARTLY[1].fetch_add(1, Ordering::Relaxed);
            }
            if tabled {
                HEAP_TEXTURES_TABLED.fetch_add(1, Ordering::Relaxed);
                outcome(slot_outcome::TABLED);
                tells.tell(index, write, Told::Done(again));
                continue;
            }
            outcome(if ahead.is_some() { slot_outcome::AHEAD } else { slot_outcome::LISTED });
            let memory = rest(2, || {
                let memory = if again.is_none() && heap_recheck() { crate::texture::staged_memory(resource) } else { None };
                memory.map(|(at, len)| (at, len, crate::texture::fingerprint(at, len)))
            });
            rest(6, || crate::texture::unstage(resource));
            SPENT.fetch_add(bytes, Ordering::Relaxed);
            since_asked += bytes;
            if room && since_asked >= 32 << 20 {
                since_asked = 0;
                room = rest(6, || crate::resource::room(crate::host::host().and_then(|h| h.video_memory())));
            }
            HEAP_TEXTURE_BYTES.fetch_add(bytes, Ordering::Relaxed);
            HEAP_TEXTURES.fetch_add(1, Ordering::Relaxed);
            rest(0, || host.texture_slot_uploaded(index));
            tells.tell(index, write, match memory {
                Some((at, len, print)) => Told::Recheck(frame + again_in, (at, len), print, changed_before, frame),
                None => Told::Done(again),
            });
            if let Some(sync) = sync.as_deref_mut() {
                bake_chunk_bytes += bytes;
                if bake_chunk_bytes >= BAKE_CHUNK_BYTES
                    && let Some(gpu) = crate::host::host()
                {
                    flush_bake_chunk(gpu, list, host, sync);
                    bake_chunk_bytes = 0;
                }
            }
        }
        tells.flush();
        if sync.is_none() && baking && served {
            BAKE_SERVED.store(host.texture_news().0 + 1, Ordering::Relaxed);
        }
        let took = began.elapsed().as_nanos() as u64;
        HEAP_TEXTURE_NANOS[4].fetch_add(took, Ordering::Relaxed);
        HEAP_TEXTURE_PASSES[3 + kind].fetch_add(took, Ordering::Relaxed);
        if frame_pass && texspk_pass_ms().is_some() {
            PASS_FRAME_NANOS.fetch_add(took, Ordering::Relaxed);
        }
        served
    }

    /// For the frame listing, after a dropped dispatch's line: its group
    /// counts and the compute root arguments it was recorded with (root
    /// constants as hex dwords, root views with the title buffer they
    /// point into). A program that does not translate has no bindings to
    /// list; these say which memory it would have read and written (the
    /// ray-tracing structure builder passes its buffers this way).
    #[cfg(feature = "diagnostics")]
    fn list_dropped_roots(&self, groups: [u32; 3]) {
        crate::capture::op(0, || {
            use std::fmt::Write;
            let [x, y, z] = groups;
            let mut text = format!("  its roots ({x}x{y}x{z}):");
            for (slot, root) in self.compute.iter().enumerate() {
                match root {
                    Root::None => {}
                    Root::Table(a) => {
                        let _ = write!(text, " {slot}=table {a:#x}");
                    }
                    Root::Constants(v) => {
                        let _ = write!(text, " {slot}=constants {:x?}", &v[..v.len().min(48)]);
                    }
                    Root::View(a) => {
                        let _ = write!(text, " {slot}=view {a:#x}");
                        match crate::shadow::extent(*a) {
                            Some((start, len)) => {
                                let _ = write!(text, " in buffer {start:#x}+{len:#x}");
                            }
                            None => text.push_str(" in no buffer"),
                        }
                    }
                }
            }
            text
        });
    }

    /// Compact pass/draw label for `VICTORY_PIX_MARKERS=1` and `VICTORY_AFTERMATH=1`.
    fn pix_label(&self, op: &str) -> String {
        let shaders = crate::pipeline::graph_shaders(self.pipeline as This);
        if let Some(name) = shaders.primary_name() {
            if let Some(h) = shaders
                .cs
                .as_deref()
                .or(shaders.ps.as_deref())
                .or(shaders.ms.as_deref())
                .or(shaders.vs.as_deref())
            {
                return format!("[{op}:{h}] {name}");
            }
            return format!("[{op}] {name}");
        }
        format!("[{op}] pipe={:#x}", self.pipeline)
    }

    /// Lightweight metadata-only command recorder for `VICTORY_DUMP_GRAPH`
    /// (zero overhead when inactive).
    fn record_graph(
        &self,
        op: &'static str,
        queue: &'static str,
        status: &'static str,
        reason: Option<&str>,
    ) {
        if crate::framelog::draws_on() {
            let shader = crate::pipeline::main_shader(self.pipeline as This);
            let hash = shader.as_ref().map(|s| s.hash.as_str());
            crate::framelog::drew(op, hash, status, reason, || self.watch_text(queue == "compute"));
        }
        if !crate::graph_dump::active() {
            return;
        }
        let compute = queue == "compute";
        let shaders = crate::pipeline::graph_shaders(self.pipeline as This);
        let mut rtvs = Vec::new();
        let mut dsv = None;
        if !compute {
            for (idx, &t) in self.targets.iter().enumerate() {
                if let Some(info) = crate::resource::graph_info(t as This, Some(idx as u32)) {
                    rtvs.push(info);
                }
            }
            if self.depth != 0 {
                dsv = crate::resource::graph_info(self.depth as This, None);
            }
        }
        let mut srvs = Vec::new();
        let mut uavs = Vec::new();
        if let Some(p) = self.host() {
            let roots = self.roots_ref(compute);
            for stage in &p.stages {
                for &(slot, _) in &stage.root_srvs {
                    if let Some(Root::View(addr)) = roots.get(usize::from(slot))
                        && *addr != 0
                    {
                        srvs.push(crate::graph_dump::ResourceRef {
                            slot: Some(format!("root{slot}")),
                            kind: Some("buffer"),
                            resource: format!("{addr:#x}"),
                            va: Some(format!("{addr:#x}")),
                            ..Default::default()
                        });
                    }
                }
                for &(slot, _) in &stage.root_uavs {
                    if let Some(Root::View(addr)) = roots.get(usize::from(slot))
                        && *addr != 0
                    {
                        uavs.push(crate::graph_dump::ResourceRef {
                            slot: Some(format!("root{slot}")),
                            kind: Some("buffer"),
                            resource: format!("{addr:#x}"),
                            va: Some(format!("{addr:#x}")),
                            ..Default::default()
                        });
                    }
                }
            }
            // Also record active view-table bindings (SRVs & UAVs) with exact resource VAs/dims/formats.
            for stage in &p.stages {
                let t = stage.translated();
                for used in &t.used {
                    if !matches!(used.kind, ResourceType::Srv | ResourceType::Uav)
                        || used.root != RootType::Table
                    {
                        continue;
                    }
                    let Some(Root::Table(base)) = roots.get(usize::from(used.slot)) else {
                        continue;
                    };
                    let addr = base.saturating_add(u64::from(used.table_offset_dwords) * 4);
                    let slot_label = format!("s{}+{}", used.slot, used.table_offset_dwords);
                    let entry = match crate::descriptor::view(addr) {
                        Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => {
                            if let Some(mut info) = crate::resource::graph_info(r as This, None) {
                                info.slot = Some(slot_label);
                                info
                            } else {
                                crate::graph_dump::ResourceRef {
                                    slot: Some(slot_label),
                                    kind: Some("texture"),
                                    resource: format!("{r:#x}"),
                                    ..Default::default()
                                }
                            }
                        }
                        _ => crate::graph_dump::ResourceRef {
                            slot: Some(slot_label),
                            kind: Some("buffer"),
                            resource: format!("{addr:#x}"),
                            va: Some(format!("{addr:#x}")),
                            ..Default::default()
                        },
                    };
                    match used.kind {
                        ResourceType::Srv => srvs.push(entry),
                        ResourceType::Uav => uavs.push(entry),
                        _ => {}
                    }
                }
            }
        }
        crate::graph_dump::record_command(crate::graph_dump::CommandRecord {
            pass_name: String::new(),
            queue,
            op,
            status,
            reason: reason.map(str::to_owned),
            shaders,
            rtvs,
            dsv,
            srvs,
            uavs,
        });
    }

    /// Runs a dispatch on the host.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, flags: u32) {
        list.events.count(crate::pass_events::Count::Dispatches, 1);
        // It may write the arguments a window holds clamped.
        self.window = None;
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            crate::pipeline::note_drop(self.pipeline as This);
            self.record_graph("dispatch", "compute", "dropped", Some("pipeline_skipped"));
            return;
        }
        // The ray-tracing structure builder's stages run all or none.
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            self.record_graph("dispatch", "compute", "dropped", Some("bvh_builder_off"));
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_why("a stage of the ray-tracing structure builder, which is off".to_owned());
                self.list_dropped_roots([x, y, z]);
            }
            return;
        }
        let Some(p) = self.host() else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "a dispatch without a host pipeline dropped"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            self.record_graph("dispatch", "compute", "refused", Some("no_host_pipeline"));
            #[cfg(feature = "diagnostics")]
            {
                crate::pipeline::note_drop(self.pipeline as This);
                self.list_dropped_roots([x, y, z]);
            }
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            self.record_graph("dispatch", "compute", "dropped", Some("graphics_pipeline_on_dispatch"));
            return;
        }
        list.begin_constant_dispatch();
        if !self.bind_dispatch(list, p) {
            list.end_constant_dispatch(false);
            DROPPED.fetch_add(1, Ordering::Relaxed);
            self.record_graph("dispatch", "compute", "dropped", Some("bind_dispatch_failed"));
            // A stage of the structure builder that cannot be bound is a
            // dropped stage: the others stop too.
            if crate::pipeline::is_builder(self.pipeline as This) {
                crate::pipeline::builder_rests("one of its dispatches could not be bound");
            }
            return;
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| self.op_text(format!("dispatch {x}x{y}x{z}"), true));
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_builder(self.pipeline as This) {
            crate::capture::op(list as *const _ as usize, || format!("builder {}", p.name));
            self.list_dropped_roots([x, y, z]);
        }
        // Counted in threads: whole groups of them, and the program is told
        // how many of the last one run, where it asks (its `bind` set that to
        // all of them).
        let size = (flags & THREAD_DIMENSIONS != 0 && thread_dimensions())
            .then(|| p.stages.first().and_then(|s| s.translated().threads))
            .flatten();
        let threads = [x, y, z];
        let [x, y, z] = size.map_or(threads, |size| dispatch_groups(threads, size));
        if size.is_some() {
            if !crate::pipeline::is_builder(self.pipeline as This) {
                once!(pipeline = p.name, "a dispatch counted in threads that is not the structure builder's");
            }
            if let Some((param, word)) = compute_word(p, victory_shader::emit::USER_DISPATCH_THREADS_X) {
                // SAFETY: an open list; the root signature has the word.
                unsafe { list.list.SetComputeRoot32BitConstant(param, threads[0], word) };
                self.host_root_cache.clear_param(true, param);
                if bind_fast() {
                    self.bound_roots[1].invalidate_param(param);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        dispatch_log::note(p, || dispatch_log::direct([x, y, z], size.map(|_| threads)));
        let _pix = crate::pix::ScopedListEvent::begin(&list.list, crate::pix::COLOR_COMPUTE, || {
            self.pix_label(&format!("CS {x}x{y}x{z}"))
        });
        list.set_aftermath_marker(|| self.pix_label(&format!("CS {x}x{y}x{z}")));
        match group_base(p) {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More groups in x than the host runs in one dispatch: in
                // parts, each told the number of its first group.
                // SAFETY: an open list with everything set; the parameter
                // and dword are the pipeline's.
                unsafe {
                    let mut first = 0u32;
                    while first < x {
                        list.list.SetComputeRoot32BitConstant(param, first, dword);
                        list.list.Dispatch((x - first).min(crate::indirect::PART), y, z);
                        first = first.saturating_add(crate::indirect::PART);
                    }
                    list.list.SetComputeRoot32BitConstant(param, 0, dword);
                }
                self.host_root_cache.clear_param(true, param);
                if bind_fast() {
                    self.bound_roots[1].invalidate_param(param);
                }
            }
            // SAFETY: an open list with everything set.
            _ => unsafe { list.list.Dispatch(x, y, z) },
        }
        drop(_pix);
        list.end_constant_dispatch(x != 0 && y != 0 && z != 0);
        if bind_fast() {
            self.dispatch_seq = self.dispatch_seq.wrapping_add(1);
        }
        self.buffers_written();
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
        self.record_graph("dispatch", "compute", "executed", None);
        self.after_dispatch(list, p);
    }

    /// What follows a dispatch of `p`, direct or indirect: the stand-in for
    /// indirect light and reflections (`crate::ambient`), plus optional
    /// diagnostics (`VICTORY_AMBIENT_LIST_VIEWS`, `VICTORY_AMBIENT_FIND_CAMERA`).
    fn after_dispatch(&mut self, list: &HostList, p: &HostPipeline) {
        let Some(role) = p.stages.first().and_then(|s| s.shader.ambient) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        if crate::ambient::views::on() {
            self.list_views(p, role);
        }
        #[cfg(feature = "diagnostics")]
        if role == crate::ambient::Role::Resolve
            && crate::ambient::camera::on()
            && crate::ambient::camera::due()
        {
            self.find_camera(list, p);
        }
        if crate::ambient::on() {
            let _pix = crate::pix::ScopedListEvent::begin(
                &list.list,
                crate::pix::COLOR_EMULATOR,
                || format!("Emu::AmbientStandIn_{role:?}"),
            );
            let ran = if role == crate::ambient::Role::Miss || crate::ambient::use_p26() {
                self.ambient_p26(list, p, role)
            } else {
                self.ambient_ours(list, p, role)
            };
            if ran {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.host_root_cache.clear_domain(true);
                if bind_fast() {
                    self.bound_roots[1].clear();
                }
            }
        }
    }

    /// R27 stand-in for indirect light and reflections after a dispatch of `p`.
    fn ambient_ours(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{AIR, DEPTH, OursViews, PARTICLE_LIGHT, RADIANCE, Role};
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()
        else {
            return false;
        };
        let view = |kind: ResourceType, (slot, offset): (u8, u32)| {
            let declared = t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            Some((crate::descriptor::view(table + u64::from(offset) * 4)?,
                heap.gpu_handle((start + offset * 4) / 32), declared.lower_bound))
        };
        let texture_entry = |kind, bound: &View, handle| {
            let placed = crate::descriptor::host::placed_texture(bound);
            let resolved = placed.as_ref().map_or(bound, |placed| &placed.view);
            let (resource, uav, srv) = match (kind, resolved) {
                (ResourceType::Srv, View::Shader(r, desc)) => (*r, None, *desc),
                (ResourceType::Uav, View::Unordered(r, _, desc)) => (*r, *desc, None),
                _ => return None,
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let mut desc = unsafe { host.GetDesc() };
            if let Some(d) = uav {
                if d[0] != 0 {
                    desc.Format.0 = crate::resource::pc_format(d[0]) as i32;
                }
                if matches!(role, Role::Resolve | Role::Reflect) {
                    if d[1] != D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32 || d[2] >= u32::from(desc.MipLevels) {
                        return None;
                    }
                    desc.Width = (desc.Width >> d[2]).max(1);
                    desc.Height = (desc.Height >> d[2]).max(1);
                }
            }
            Some((desc, handle, resource, srv))
        };
        let entry = |kind, at| {
            let (bound, handle, _) = view(kind, at)?;
            let (desc, handle, _, _) = texture_entry(kind, &bound, handle)?;
            Some((desc, handle))
        };
        let mut color = None;
        let mut surface_memory = None;
        let mut probed = false;
        let image = if let Some((at, register, byte)) = crate::ambient::color_settings(role) {
            let packed_at = crate::ambient::color_output(role, true, &t.used);
            let float_at = crate::ambient::color_output(role, false, &t.used);
            let packed_view = packed_at.and_then(|at| entry(ResourceType::Uav, at));
            let float_view = float_at.and_then(|at| entry(ResourceType::Uav, at));
            let settings = match view(ResourceType::Cbv, at) {
                Some((View::Constant(address, size), handle, reg)) if reg == register && size >= byte + 4 => Some((address, handle)),
                _ => None,
            };
            let mode = || {
                let (address, _) = settings?;
                let mut bytes = [0; 4];
                crate::host::read_into((address + u64::from(byte)) as *const u8, &mut bytes)
                    .then(|| u32::from_le_bytes(bytes))
            };
            let frame = crate::frame::current();
            if let Some((_, cbv)) = settings
                && crate::ambient::probe::sample(role, packed_at, frame)
            {
                let identify = |at: Option<(u8, u32)>| at.and_then(|at| match view(ResourceType::Uav, at)? {
                    (View::Unordered(id, _, _), _, _) if id != 0 => Some(id),
                    _ => None,
                });
                let packed_id = identify(packed_at);
                let float_id = identify(float_at);
                let label = format!("frame {frame} shader {} cpu {:?} packed {:?}/fmt{:?} float {:?}/fmt{:?}",
                    p.stages[0].shader.hash, mode(), packed_id, packed_view.map(|v| v.0.Format.0),
                    float_id, float_view.map(|v| v.0.Format.0));
                probed = crate::ambient::probe::record(list, role, cbv, label, [(packed_id, "packed"), (float_id, "float")]);
            }
            use std::sync::atomic::{AtomicU8, Ordering};
            static SAID: AtomicU8 = AtomicU8::new(0);
            let bit = match (role, packed_at) {
                (Role::Resolve, _) => 1,
                (Role::Reflect, Some((1, 144))) => 2,
                _ => 4,
            };
            if SAID.load(Ordering::Relaxed) & bit == 0 && SAID.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
                tracing::info!(shader = %p.stages[0].shader.hash, ?role, packed_word = ?mode(),
                    ?packed_at, ?float_at, packed_format = ?packed_view.map(|v| v.0.Format.0),
                    float_format = ?float_view.map(|v| v.0.Format.0), "first lighting resolve output mode");
            }
            let packed = packed_view.filter(|(d, _)| d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 42);
            let float = float_view.filter(|(d, _)| d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && matches!(d.Format.0, 2 | 10 | 26));
            // Usually only one representation has a compatible bound view.
            // If both do, select from the same constants the title supplied.
            // The injected dispatch rechecks the bound CBV on the GPU.
            let selected = match (packed, float) {
                (Some(p), None) => Some((true, p)),
                (None, Some(f)) => Some((false, f)),
                (Some(p), Some(f)) => mode().map(|v| if v == 0 { (false, f) } else { (true, p) }),
                _ => None,
            };
            settings.zip(selected).map(|((_, settings), (is_packed, image))| {
                color = Some((settings, is_packed));
                if is_packed && crate::ambient::surfaces::on() {
                    surface_memory = packed_at.and_then(|a| view(ResourceType::Uav, a))
                        .and_then(|(v, handle, _)| texture_entry(ResourceType::Uav, &v, handle))
                        .and_then(|(_, _, id, _)| crate::resource::texture_memory(id as This))
                        .map(|(addr, _)| addr as usize);
                }
                image
            })
        } else {
            match role {
                Role::Radiance => entry(ResourceType::Uav, RADIANCE),
                Role::Air => entry(ResourceType::Uav, AIR),
                Role::ParticleLight => entry(ResourceType::Uav, PARTICLE_LIGHT),
                _ => None,
            }
        };
        let depth = match role {
            Role::Resolve => {
                let Some((bound, handle, _)) = view(ResourceType::Srv, DEPTH) else {
                    once!(?role, "no stand-in for the indirect light: missing depth SRV");
                    return probed;
                };
                let Some(preferred) = texture_entry(ResourceType::Srv, &bound, handle) else {
                    return probed;
                };
                let depth_view = |(mut desc, handle, _, srv): (D3D12_RESOURCE_DESC, _, usize, Option<[u32; 10]>)| {
                    let mip = crate::ambient::depth_mip(&desc, srv.as_ref())?;
                    desc.Width = (desc.Width >> mip).max(1);
                    desc.Height = (desc.Height >> mip).max(1);
                    image.is_none_or(|(of, _)| (desc.Width, desc.Height) == (of.Width, of.Height))
                        .then_some((desc, handle))
                };
                let depth = depth_view(preferred).or_else(|| {
                    t.used.iter().filter(|u| u.kind == ResourceType::Srv && u.root == RootType::Table)
                        .find_map(|u| {
                            let at = (u.slot, u.table_offset_dwords);
                            if at == DEPTH { return None; }
                            let (other, handle, _) = view(ResourceType::Srv, at)?;
                            let same = matches!(&other, View::Shader(id, _) if *id == preferred.2)
                                || crate::descriptor::host::same_placed_texture(&bound, &other);
                            if !same { return None; }
                            let result = depth_view(texture_entry(ResourceType::Srv, &other, handle)?)?;
                            once!(?at, "lighting uses another depth-plane view of the same resource");
                            Some(result)
                        })
                });
                let Some(depth) = depth else {
                    once!(?role, "no stand-in for the indirect light: no matching depth plane");
                    return probed;
                };
                Some(depth)
            }
            Role::Radiance | Role::Air | Role::ParticleLight | Role::Reflect | Role::Miss => None,
        };
        // Place/gather only read depth and feed Air and Reflect. They must
        // still run if this resolve has no compatible writable colour image.
        let Some((of, _)) = image.or(depth) else {
            once!(?role, "no stand-in for the indirect light: missing image UAV");
            return probed;
        };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let in_volume = matches!(role, Role::Air | Role::ParticleLight);
        if (matches!(role, Role::Air | Role::ParticleLight | Role::Radiance) && of.Format.0 != 26)
            || volume != in_volume
        {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            return probed;
        }
        crate::ambient::after_ours(list, role, &p.stages[0].shader.hash, &OursViews {
            surface_memory,
            image: image.map(|v| v.1),
            depth: depth.map(|v| v.1),
            color,
            size: [of.Width as u32, of.Height],
            slices: u32::from(of.DepthOrArraySize),
        }) || probed
    }

    /// Opt-in P26 stand-in (title camera/normals, `Role::Miss` reflections,
    /// `VICTORY_AMBIENT_DITHER=frame`, `MEAN_CLEAN`, `ONCE`, wide `NORMALS`).
    fn ambient_p26(&self, list: &HostList, p: &HostPipeline, role: crate::ambient::Role) -> bool {
        use crate::ambient::{
            AIR, Alpha, DEPTH, LIGHT, MISS_DEPTH, MISS_LIGHT, MissNote, MissRoute, PARTICLE_LIGHT,
            RADIANCE, Role, Views,
        };
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return false;
        };
        let layer = match role {
            Role::Miss => t
                .used
                .iter()
                .find(|u| u.root == RootType::Constants)
                .and_then(|u| match self.roots_ref(true).get(usize::from(u.slot)) {
                    Some(Root::Constants(c)) => c.first().copied(),
                    _ => None,
                })
                .unwrap_or(u32::MAX),
            _ => 0,
        };
        let alpha = if role == Role::Miss { crate::ambient::alpha_in_effect() } else { Alpha::Title };
        if role == Role::Miss && crate::ambient::route(layer, false, false, alpha) == MissRoute::Left {
            crate::ambient::note_miss(MissNote::Water);
            return false;
        }
        let Some(heap) = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten()
        else {
            return false;
        };
        let view = |kind: ResourceType, (slot, offset): (u8, u32)| {
            let declared = t.used.iter().find(|u| {
                u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
            })?;
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return None;
            };
            let start = match self.ambient_tables.iter().find(|m| m.0 == slot) {
                Some(m) => m.1,
                None => self.user_value(true, slot, RootType::Table, 0),
            };
            Some((
                crate::descriptor::view(table + u64::from(offset) * 4)?,
                heap.gpu_handle((start + offset * 4) / 32),
                declared.lower_bound,
            ))
        };
        let entry = |kind: ResourceType, at: (u8, u32)| {
            let (bound, handle, _) = view(kind, at)?;
            let resolved = crate::descriptor::host::placed_texture(&bound).map_or(bound, |p| p.view);
            let resource = match resolved {
                View::Shader(r, _) | View::Unordered(r, ..) => r,
                _ => return None,
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let desc = unsafe { host.GetDesc() };
            Some((desc, handle))
        };
        let color_entry = |at: (u8, u32)| {
            let (bound, handle, _) = view(ResourceType::Uav, at)?;
            let resolved = crate::descriptor::host::placed_texture(&bound).map_or(bound, |p| p.view);
            let View::Unordered(resource, _, uav) = resolved else {
                return None;
            };
            let host = crate::resource::host_resource(resource as This)?;
            // SAFETY: a live resource.
            let mut desc = unsafe { host.GetDesc() };
            if let Some(d) = uav {
                if d[0] != 0 {
                    desc.Format.0 = crate::resource::pc_format(d[0]) as i32;
                }
                if d[1] != D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32 || d[2] >= u32::from(desc.MipLevels) {
                    return None;
                }
                desc.Width = (desc.Width >> d[2]).max(1);
                desc.Height = (desc.Height >> d[2]).max(1);
            }
            Some((desc, handle))
        };
        fn stencil_view(view: Option<View>) -> bool {
            let view = view.map(|v| crate::descriptor::host::placed_texture(&v).map_or(v, |p| p.view));
            match view {
                Some(View::Shader(_, Some(d))) => {
                    matches!(crate::resource::pc_format(d[0]), 22 | 47) || (d[1] == 4 && d[6] == 1)
                }
                _ => false,
            }
        }
        fn miss_depth_fits(of: &D3D12_RESOURCE_DESC, seen: &D3D12_RESOURCE_DESC) -> bool {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_FLOAT,
                DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
            };
            matches!(
                seen.Format,
                DXGI_FORMAT_R32_TYPELESS
                    | DXGI_FORMAT_R32_FLOAT
                    | DXGI_FORMAT_D32_FLOAT
                    | DXGI_FORMAT_R32G8X24_TYPELESS
                    | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
            ) && seen.Width >= of.Width
                && seen.Height >= of.Height
                && seen.Width <= of.Width * 4
        }
        let stencil_at = |(slot, offset): (u8, u32)| {
            let Some(Root::Table(table)) = self.roots_ref(true).get(usize::from(slot)) else {
                return false;
            };
            stencil_view(crate::descriptor::view(table + u64::from(offset) * 4))
        };
        let depth_like = |d: &D3D12_RESOURCE_DESC| {
            use windows::Win32::Graphics::Dxgi::Common::{
                DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
                DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32G8X24_TYPELESS,
            };
            d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                && matches!(
                    d.Format,
                    DXGI_FORMAT_R32_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT
                        | DXGI_FORMAT_R32G8X24_TYPELESS
                        | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                        | DXGI_FORMAT_R24G8_TYPELESS
                        | DXGI_FORMAT_D24_UNORM_S8_UINT
                )
        };
        let scan = |kind: ResourceType, fits: &dyn Fn(&D3D12_RESOURCE_DESC) -> bool| {
            t.used
                .iter()
                .filter(|u| u.kind == kind && u.root == RootType::Table)
                .filter(|u| kind != ResourceType::Srv || !stencil_at((u.slot, u.table_offset_dwords)))
                .filter_map(|u| entry(kind, (u.slot, u.table_offset_dwords)))
                .find(|(desc, _)| fits(desc))
        };
        let mut color = None;
        let image = match role {
            Role::Resolve | Role::Reflect => {
                let selected = crate::ambient::color_settings(role).and_then(|(at, register, byte)| {
                    let packed_at = crate::ambient::color_output(role, true, &t.used);
                    let float_at = crate::ambient::color_output(role, false, &t.used);
                    let packed_view = packed_at.and_then(&color_entry);
                    let float_view = float_at.and_then(&color_entry);
                    let settings = match view(ResourceType::Cbv, at) {
                        Some((View::Constant(address, size), handle, reg))
                            if reg == register && size >= byte + 4 =>
                        {
                            Some((address, handle))
                        }
                        _ => None,
                    };
                    let mode = || {
                        let (address, _) = settings?;
                        let mut bytes = [0; 4];
                        crate::host::read_into((address + u64::from(byte)) as *const u8, &mut bytes)
                            .then(|| u32::from_le_bytes(bytes))
                    };
                    let packed = packed_view
                        .filter(|(d, _)| d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 42);
                    let float = float_view.filter(|(d, _)| {
                        d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && matches!(d.Format.0, 2 | 10 | 26)
                    });
                    let chosen = match (packed, float) {
                        (Some(p), None) => Some((true, p)),
                        (None, Some(f)) => Some((false, f)),
                        (Some(p), Some(f)) => mode().map(|v| if v == 0 { (false, f) } else { (true, p) }),
                        _ => None,
                    };
                    settings.zip(chosen).map(|((_, handle), (is_packed, img))| {
                        color = Some((handle, is_packed));
                        img
                    })
                });
                match role {
                    Role::Resolve => selected.or_else(|| entry(ResourceType::Uav, LIGHT)),
                    Role::Reflect => selected,
                    _ => unreachable!(),
                }
            }
            Role::Radiance => entry(ResourceType::Uav, RADIANCE),
            Role::Air => entry(ResourceType::Uav, AIR),
            Role::ParticleLight => entry(ResourceType::Uav, PARTICLE_LIGHT),
            Role::Miss => entry(ResourceType::Uav, MISS_LIGHT).or_else(|| {
                scan(ResourceType::Uav, &|d| {
                    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.Format.0 == 26
                })
            }),
        };
        let usual_depth = |at: (u8, u32)| {
            if stencil_at(at) {
                static STENCIL: AtomicU64 = AtomicU64::new(0);
                if STENCIL.fetch_add(1, Ordering::Relaxed) == 0 {
                    tracing::info!(?role, ?at, "stand-in: the depth place names a stencil plane; another depth view of the tables is taken (counted once)");
                }
                None
            } else {
                entry(ResourceType::Srv, at)
            }
        };
        let depth = match role {
            Role::Resolve => usual_depth(DEPTH).or_else(|| {
                let size = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                scan(ResourceType::Srv, &|d| depth_like(d) && size == Some((d.Width, d.Height)))
            }),
            Role::Miss => usual_depth(MISS_DEPTH)
                .filter(|(d, _)| {
                    image.as_ref().is_some_and(|(i, _)| {
                        d.Width.abs_diff(i.Width * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(i.Height) * 2) <= 1
                    })
                })
                .or_else(|| {
                    let half = image.as_ref().map(|(d, _)| (d.Width, d.Height));
                    scan(ResourceType::Srv, &|d| {
                        use windows::Win32::Graphics::Dxgi::Common::{
                            DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                            DXGI_FORMAT_R32G8X24_TYPELESS,
                        };
                        depth_like(d)
                            && matches!(
                                d.Format,
                                DXGI_FORMAT_R32_TYPELESS
                                    | DXGI_FORMAT_D32_FLOAT
                                    | DXGI_FORMAT_R32G8X24_TYPELESS
                                    | DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                            )
                            && half.is_some_and(|(w, h)| {
                                d.Width.abs_diff(w * 2) <= 1 && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1
                            })
                    })
                })
                .or_else(|| {
                    use windows::Win32::Graphics::Dxgi::Common::{
                        DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_D32_FLOAT_S8X24_UINT, DXGI_FORMAT_R32_TYPELESS,
                        DXGI_FORMAT_R32G8X24_TYPELESS,
                    };
                    let (w, h) = image.as_ref().map(|(d, _)| (d.Width, d.Height))?;
                    let Some(Root::Table(table)) = self.roots_ref(true).first() else { return None };
                    let start = match self.ambient_tables.iter().find(|m| m.0 == 0) {
                        Some(m) => m.1,
                        None => self.user_value(true, 0, RootType::Table, 0),
                    };
                    let mut plain = None;
                    for offset in (0..1600u32).step_by(8) {
                        let Some(view) = crate::descriptor::view(table + u64::from(offset) * 4) else { continue };
                        if stencil_view(Some(view.clone())) {
                            continue;
                        }
                        let view = crate::descriptor::host::placed_texture(&view).map_or(view, |p| p.view);
                        let View::Shader(resource, _) = view else { continue };
                        let Some(host) = crate::resource::host_resource(resource as This) else { continue };
                        // SAFETY: a live resource.
                        let d = unsafe { host.GetDesc() };
                        let fits = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
                            && d.Width.abs_diff(w * 2) <= 1
                            && u64::from(d.Height).abs_diff(u64::from(h) * 2) <= 1;
                        if !fits {
                            continue;
                        }
                        let found = (d, heap.gpu_handle((start + offset * 4) / 32));
                        match d.Format {
                            DXGI_FORMAT_R32G8X24_TYPELESS | DXGI_FORMAT_D32_FLOAT_S8X24_UINT => {
                                static WIDE: AtomicU64 = AtomicU64::new(0);
                                if WIDE.fetch_add(1, Ordering::Relaxed) == 0 {
                                    tracing::info!(offset, "reflections stand-in: the picture's depth taken from the frame's table, a place the miss program does not read (counted once)");
                                }
                                return Some(found);
                            }
                            DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_D32_FLOAT if plain.is_none() => plain = Some(found),
                            _ => {}
                        }
                    }
                    plain
                }),
            Role::Radiance | Role::Air | Role::ParticleLight | Role::Reflect => image,
        };
        let route = match role {
            Role::Miss => {
                let valid = matches!((&image, &depth), (Some((of, _)), Some((seen, _))) if miss_depth_fits(of, seen));
                crate::ambient::route(layer, depth.is_some(), valid, alpha)
            }
            _ => MissRoute::Estimate,
        };
        let bound = match route {
            MissRoute::Bound(k) => Some(k),
            _ => None,
        };
        let depth = if bound.is_some() { image } else { depth };
        let (Some((of, image)), Some((seen, depth))) = (image, depth) else {
            once!(?role, "no stand-in for the indirect light: other tables");
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        };
        let format_ok = color.is_some() || of.Format.0 == if role == Role::Resolve { 42 } else { 26 };
        let volume = of.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let sizes = match role {
            Role::Miss => matches!(route, MissRoute::Estimate | MissRoute::Bound(_)),
            _ => (seen.Width, seen.Height) == (of.Width, of.Height),
        };
        if !format_ok || !sizes || volume != matches!(role, Role::Air | Role::ParticleLight) {
            once!(?role, format = of.Format.0, "no stand-in for the indirect light: another image");
            if role == Role::Miss {
                crate::ambient::note_miss(MissNote::NotReady);
            }
            return false;
        }
        let title = crate::ambient::title::wanted();
        let title = match role {
            Role::Resolve if title.camera => {
                use crate::ambient::title::{CAMERA, CAMERA_BYTES, NORMALS, TitleViews};
                let reads = |kind: ResourceType, (slot, offset): (u8, u32)| {
                    t.used.iter().any(|u| {
                        u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset)
                    })
                };
                let view_at = |(slot, offset): (u8, u32)| match self.roots_ref(true).get(usize::from(slot)) {
                    Some(Root::Table(table)) => crate::descriptor::view(table + u64::from(offset) * 4),
                    _ => None,
                };
                let fresh = self.ambient_tables.iter().find(|m| m.0 == CAMERA.0).map(|m| m.1);
                let camera = match (reads(ResourceType::Cbv, CAMERA), view_at(CAMERA), fresh) {
                    (true, Some(View::Constant(_, size)), Some(start)) if size >= CAMERA_BYTES => {
                        Some(heap.gpu_handle((start + CAMERA.1 * 4) / 32))
                    }
                    _ => None,
                };
                let normals = title
                    .normals
                    .then(|| {
                        let (desc, handle) = entry(ResourceType::Uav, NORMALS)?;
                        let view = view_at(NORMALS).map(|v| crate::descriptor::host::placed_texture(&v).map_or(v, |p| p.view));
                        let format = match view {
                            Some(View::Unordered(_, _, Some(d))) => crate::resource::pc_format(d[0]),
                            _ => 0,
                        };
                        crate::ambient::title::normals_fit(&desc, format, [seen.Width as u32, seen.Height]).then_some(handle)
                    })
                    .flatten();
                let views = TitleViews { camera, normals };
                crate::ambient::title::note_views(&views, title);
                views
            }
            _ => Default::default(),
        };
        let ran = crate::ambient::after_p26_color(
            list,
            role,
            &Views {
                image,
                depth,
                size: [of.Width as u32, of.Height],
                slices: u32::from(of.DepthOrArraySize),
                depth_size: [seen.Width as u32, seen.Height],
                title,
            },
            bound,
            color,
        );
        if ran && role == Role::Miss {
            crate::ambient::note_miss(if bound.is_some() { MissNote::Bounded } else { MissNote::Ran(layer) });
        }
        ran
    }

    #[cfg(feature = "diagnostics")]
    fn list_views(&self, p: &HostPipeline, role: crate::ambient::Role) {
        use crate::ambient::views;
        let Some(t) = p.stages.first().map(|s| s.translated()) else {
            return;
        };
        let lines: Vec<String> = t
            .used
            .iter()
            .filter(|u| u.root == RootType::Table && matches!(u.kind, ResourceType::Srv | ResourceType::Uav))
            .map(|u| {
                let view = match self.roots_ref(true).get(usize::from(u.slot)) {
                    Some(Root::Table(table)) => crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4),
                    _ => None,
                };
                views::line(u.slot, u.table_offset_dwords, u.kind == ResourceType::Uav, &views::found(view))
            })
            .collect();
        views::note(role, &p.name, &lines);
    }

    #[cfg(feature = "diagnostics")]
    fn find_camera(&self, list: &HostList, p: &HostPipeline) {
        use crate::ambient::camera::{self, Bound, ROOT_BYTES};
        use crate::ambient::views::{self, Found};
        let Some(stage) = p.stages.first() else {
            return;
        };
        let t = stage.translated();
        let roots = self.roots_ref(true);
        let view = |slot: u8, offset: u32| match roots.get(usize::from(slot)) {
            Some(Root::Table(table)) => crate::descriptor::view(table + u64::from(offset) * 4),
            _ => None,
        };
        let mut buffers = Vec::new();
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Cbv) {
            if let Some(View::Constant(address, size)) = view(u.slot, u.table_offset_dwords) {
                buffers.push(Bound {
                    label: format!("s{}+{}", u.slot, u.table_offset_dwords),
                    address,
                    len: table_constants_len(size) as usize,
                });
            }
        }
        for &(slot, _) in &stage.root_cbvs {
            if let Some(&Root::View(address)) = roots.get(usize::from(slot)) {
                let left = crate::shadow::extent(address).map_or(ROOT_BYTES, |(start, len)| start + len - address);
                buffers.push(Bound { label: format!("root{slot}"), address, len: left.min(ROOT_BYTES) as usize });
            }
        }
        let sides = |kind: ResourceType, (slot, offset): (u8, u32)| {
            t.used
                .iter()
                .find(|u| u.kind == kind && u.root == RootType::Table && (u.slot, u.table_offset_dwords) == (slot, offset))?;
            match views::found(view(slot, offset)) {
                Found::Texture { desc, .. }
                    if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Width > 0 && desc.Height > 0 =>
                {
                    Some([desc.Width as u32, desc.Height])
                }
                _ => None,
            }
        };
        let target = sides(ResourceType::Uav, crate::ambient::LIGHT).or_else(|| sides(ResourceType::Srv, crate::ambient::DEPTH));
        camera::at_submission(list, crate::frame::current(), &p.name, target, buffers);
    }

    /// Notes what host resources the bind put in every table and root slot
    /// of `p` (`VICTORY_PC_VIEWS`; `made`: fresh tables made by stage, for
    /// `pc_views::made`).
    #[cfg(feature = "diagnostics")]
    fn pc_views(&self, p: &HostPipeline, compute: bool, made: &[(usize, u8, u32)]) {
        use crate::pc_views::{Bound, What};
        use victory_shader::emit::{SLOT_ADDRESSES, SLOT_FAULTS, SLOT_MEMORY, SLOT_STRIDES, SLOT_TABLE_STRIDES};
        if !crate::pc_views::wanted(p) {
            return;
        }
        let title_heap = (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This));
        let host = title_heap.and_then(|h| h.host());
        let heap_key = title_heap.map_or(0, |h| std::ptr::from_ref(h) as usize);
        let bounded = crate::pipeline::host::bounded_root_srvs();
        let copy = |s: &std::sync::Arc<crate::shadow::Shadow>| What::Resource(s.buffer.clone());
        let found = |address: u64| crate::shadow::find(address, 1).map_or(What::Nothing, |s| copy(&s));
        let mut bound = Vec::new();
        for (i, stage) in p.stages.iter().enumerate() {
            let t = stage.translated();
            let mut seen = Vec::new();
            for u in &t.used {
                let kind = match u.kind {
                    ResourceType::Srv => "srv",
                    ResourceType::Uav => "uav",
                    ResourceType::Cbv => "cbv",
                    _ => continue,
                };
                if u.root != RootType::Table || seen.contains(&(u.slot, u.table_offset_dwords)) {
                    continue;
                }
                seen.push((u.slot, u.table_offset_dwords));
                let start = made
                    .iter()
                    .find(|m| m.0 == i && m.1 == u.slot)
                    .map_or_else(|| self.user_value(compute, u.slot, RootType::Table, 0), |m| m.2);
                let index = (start + u.table_offset_dwords * 4) / 32;
                bound.push(Bound {
                    at: format!("{} table {} +{} (heap slot {index}) {kind}", stage.shader.stage, u.slot, u.table_offset_dwords),
                    what: host.and_then(|h| h.kept_in(index)).map_or(What::Nothing, What::Resource),
                });
            }
            let ours = |kind: &str, slot: u8| -> Option<What> {
                let resource = match (kind, slot) {
                    ("srv", SLOT_STRIDES | SLOT_TABLE_STRIDES) => host.and_then(|h| h.strides_buffer().cloned()),
                    ("srv", SLOT_ADDRESSES) => host.and_then(|h| h.addresses()).map(|a| a.1.clone()),
                    ("srv", SLOT_MEMORY) => crate::memory::buffers().map(|b| b.0),
                    ("uav", SLOT_FAULTS) => crate::memory::buffers().map(|b| b.1),
                    _ => return None,
                };
                Some(resource.map_or(What::Nothing, What::Resource))
            };
            for (views, kind) in [(&stage.root_cbvs, "cbv"), (&stage.root_srvs, "srv"), (&stage.root_uavs, "uav")] {
                for &(slot, param) in views {
                    let address = match self.roots_ref(compute).get(usize::from(slot)) {
                        Some(&Root::View(address)) => Some(address),
                        _ => None,
                    };
                    let what = match (ours(kind, slot), address) {
                        (Some(what), _) => what,
                        (None, None) => What::Nothing,
                        (None, Some(a)) if bounded && kind != "cbv" => {
                            let slots = if kind == "srv" { &self.root_srv_slots } else { &self.root_uav_slots };
                            slots
                                .get(&(heap_key, a))
                                .or_else(|| slots.get(&(heap_key, a | 1 << 63)))
                                .and_then(|s| s.1.as_ref())
                                .map_or(What::Nothing, copy)
                        }
                        (None, Some(a)) if kind == "cbv" => match crate::shadow::find(a, 1) {
                            Some(s) if s.gpu(a) % 256 != 0 => What::Scratch(s.left(a).min(1 << 16)),
                            Some(s) => copy(&s),
                            None => What::Nothing,
                        },
                        (None, Some(a)) => found(a),
                    };
                    bound.push(Bound { at: format!("{} root {slot} (parameter {param}) {kind}", stage.shader.stage), what });
                }
            }
        }
        crate::pc_views::note(p, &bound);
    }

    /// What a draw or dispatch runs, for the device-removed report
    /// (diagnostics): the pipeline, then per stage the user data it gets
    /// (with the view at that heap index, if one is), the host addresses
    /// of its root views and the views its tables name.
    #[cfg(feature = "diagnostics")]
    fn op_text(&self, kind: String, compute: bool) -> String {
        use std::fmt::Write;
        let Some(p) = self.host() else {
            return kind;
        };
        let mut text = format!("{kind} {}", p.name);
        // What it draws into (a dispatch writes through its views below).
        if !compute {
            let described = |t: usize| {
                crate::resource::host_made(t as This).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{t:#x} {}x{} f{}", d.Width, d.Height, d.Format.0)
                })
            };
            let targets: Vec<String> = self.targets.iter().filter_map(|&t| described(t)).collect();
            let _ = write!(text, " targets {targets:?} depth {:?} state [{}]", described(self.depth), p.state);
            // The title's scissor and viewport at this draw (the first of
            // each): the title draws what it sees through a
            // portal (a window, from inside a room) under the portal's
            // rectangle, and the listing did not say which draws those are.
            if let Some(r) = self.scissors.first() {
                let _ = write!(text, " scissor [{} {} {} {}]", r.left, r.top, r.right, r.bottom);
            }
            if let Some(v) = self.viewports.first() {
                let _ = write!(
                    text,
                    " viewport [{} {} {} {} depth {}..{}]",
                    v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth
                );
            }
        }
        let views = (self.heaps[0] != 0)
            .then(|| crate::descriptor::heap(self.heaps[0] as This).host())
            .flatten();
        for stage in &p.stages {
            let t = stage.translated();
            let _ = write!(text, " | {}:", stage.shader.hash);
            for u in &t.host.user_data {
                let v = match u.root {
                    RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                    _ => self.user_value(compute, u.slot, u.root, u.dword),
                };
                let _ = write!(text, " u{}={v:#x}", u.index);
                let index = if u.root == RootType::Table { v / 32 } else { v };
                if let Some(slot) = views.and_then(|h| h.describe_slot(index)) {
                    let _ = write!(text, " [heap {index}: {slot}]");
                }
            }
            for &(slot, _) in stage.root_cbvs.iter().chain(&stage.root_srvs).chain(&stage.root_uavs) {
                if let Some(Root::View(address)) = self.roots_ref(compute).get(usize::from(slot)) {
                    let host = crate::shadow::find(*address, 1)
                        .map(|s| (s.gpu(*address), s.left(*address)));
                    let _ = write!(text, " root{slot}={address:#x} host {host:#x?}");
                }
            }
        }
        let _ = write!(text, " tables {:?}", self.reads(compute));
        if !compute && !list_slots().is_empty() {
            text.push_str(&self.slots_text());
        }
        text.push_str(&self.table_slots_text(compute));
        text
    }

    /// `VICTORY_LIST_TABLE=<shader hash prefix>:<user word>:<slot,...>`
    /// (diagnostics): for a draw of that shader, a `~slot` line for each of
    /// those slots past the heap slot the user word names (its value over
    /// 32): what the title and the host hold there.
    #[cfg(feature = "diagnostics")]
    fn table_slots_text(&self, compute: bool) -> String {
        static SPEC: std::sync::OnceLock<Option<(String, u32, Vec<u32>)>> = std::sync::OnceLock::new();
        let Some((hash, word, slots)) = SPEC
            .get_or_init(|| {
                let v = std::env::var("VICTORY_LIST_TABLE").ok()?;
                let mut parts = v.trim().splitn(3, ':');
                let hash = parts.next()?.to_ascii_lowercase();
                let word = parts.next()?.parse().ok()?;
                let slots = parts.next()?.split(',').filter_map(|s| s.trim().parse().ok()).collect();
                Some((hash, word, slots))
            })
            .as_ref()
        else {
            return String::new();
        };
        let Some(p) = self.host() else { return String::new() };
        let Some(stage) = p.stages.iter().find(|s| s.shader.hash.starts_with(hash.as_str())) else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        for u in t.host.user_data.iter().filter(|u| u.index == *word) {
            let v = match u.root {
                RootType::Other(kind) => self.host_word(compute, kind, u.slot, u.dword, None),
                _ => self.user_value(compute, u.slot, u.root, u.dword),
            };
            // What the card is given (a fresh table's place, if one was made).
            let card = self.user.get(*word as usize).copied().unwrap_or(v);
            use std::fmt::Write;
            let _ = write!(text, "\n    ~table u{word} title={v:#x} card={card:#x}");
            for &k in slots {
                text.push_str(&Self::slot_line(heap, &format!("u{word}"), k as usize, v / 32 + k));
                // The card's slot: the resource it keeps, and for a texture
                // whether that is the title texture's host copy now.
                let at = card / 32 + k;
                let kept = heap.host().and_then(|h| h.kept_in(at));
                let title = heap.handle(v / 32 + k).and_then(crate::descriptor::view);
                let current = match &title {
                    Some(View::Shader(r, _)) | Some(View::Unordered(r, _, _)) => {
                        crate::resource::host_copy(*r as This).map(|c| windows::core::Interface::as_raw(&c.texture) as usize)
                    }
                    _ => None,
                };
                let kept_raw = kept.as_ref().map(|k| windows::core::Interface::as_raw(k) as usize);
                let _ = write!(
                    text,
                    "\n    ~card slot {at} kept {kept_raw:#x?} title host copy {current:#x?} same {}",
                    current.is_some() && current == kept_raw
                );
            }
        }
        text
    }

    /// For the frame listing, after a draw whose shader `VICTORY_LIST_SLOTS`
    /// names: the heap slots it will pick textures from by index, and what
    /// the title and the host hold there (one `~slot` line each), with the
    /// words they were read from (`~raw` lines, to decode offline what is
    /// not decoded here).
    ///
    /// Where the slots are, for the title's character shaders
    /// (`PS_DeferredPedTexturedNC`, from their native code): in the small
    /// buffers and constants of the draw's own table (every word of those
    /// that names a texture view gets a line); in the material record, at
    /// the byte offset the draw's constants (table 1, dword 56) hold at
    /// 0x1c, of the buffer at table 0, dword 160; and in the record at the
    /// byte offset the second root constant holds of the buffer at table 0,
    /// dword 688. A word that is a small number by chance and names a
    /// texture gets a line too.
    #[cfg(feature = "diagnostics")]
    fn slots_text(&self) -> String {
        use std::fmt::Write;
        const MATERIALS: u32 = 160;
        const GLOBAL: u32 = 688;
        const DRAW_CONSTANTS: u32 = 56;
        let wanted = list_slots();
        let Some(p) = self.host() else {
            return String::new();
        };
        let Some(stage) = p.stages.iter().find(|s| wanted.iter().any(|w| s.shader.hash.starts_with(w.as_str())))
        else {
            return String::new();
        };
        let Some(heap) = self
            .heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| !h.samplers())
        else {
            return String::new();
        };
        let t = stage.translated();
        let mut text = String::new();
        let entry = |slot: u8, dwords: u32| -> Option<View> {
            let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(slot)) else {
                return None;
            };
            crate::descriptor::view(table + u64::from(dwords) * 4)
        };
        let mut material = None;
        for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler) {
            let label = format!("s{}+{}", u.slot, u.table_offset_dwords);
            let Some(view) = entry(u.slot, u.table_offset_dwords) else {
                let _ = write!(text, "\n    ~table {label} no view");
                continue;
            };
            let range = match &view {
                View::Constant(address, size) => Some((*address, u64::from(*size))),
                other => crate::descriptor::host::buffer_range(other),
            };
            match range {
                // A small buffer or constants: its words.
                Some((address, len)) if len <= 2048 => {
                    Self::slot_words(&mut text, heap, &label, address, len as usize);
                    if u.slot == 1 && u.table_offset_dwords == DRAW_CONSTANTS && len >= 0x20 {
                        let mut word = [0u8; 4];
                        if crate::host::read_into((address + 0x1c) as *const u8, &mut word) {
                            material = Some(u32::from_le_bytes(word));
                        }
                    }
                }
                Some(_) => {}
                // A texture read through the table: the title slot it sits in.
                None => {
                    let Some(Root::Table(table)) = self.roots_ref(false).get(usize::from(u.slot)) else {
                        continue;
                    };
                    match heap.index(table + u64::from(u.table_offset_dwords) * 4) {
                        Some(index) => text.push_str(&Self::slot_line(heap, &format!("table:{label}"), 0, index)),
                        None => {
                            let _ = write!(text, "\n    ~table {label} title=[{}]", view_state(Some(&view)));
                        }
                    }
                }
            }
        }
        let uses = |slot: u8, dwords: u32| {
            t.used.iter().any(|u| u.root == RootType::Table && u.slot == slot && u.table_offset_dwords == dwords)
        };
        if let Some(at) = material
            && uses(0, MATERIALS)
            && let Some((base, len)) = entry(0, MATERIALS).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~material record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "M", base + at, 64);
            }
            if at + 1936 + 512 <= len {
                Self::slot_words(&mut text, heap, "M+1936", base + at + 1936, 512);
            }
        }
        if uses(0, GLOBAL)
            && let Some(slot) = t.used.iter().find(|u| u.root == RootType::Constants).map(|u| u.slot)
            && let Some(Root::Constants(words)) = self.roots_ref(false).get(usize::from(slot))
            && let Some(&at) = words.get(1)
            && let Some((base, len)) = entry(0, GLOBAL).as_ref().and_then(crate::descriptor::host::buffer_range)
        {
            let at = u64::from(at);
            let _ = write!(text, "\n    ~root constants {words:08x?}: record at {at:#x} of the buffer at {base:#x} bytes {len}");
            if at + 64 <= len {
                Self::slot_words(&mut text, heap, "G", base + at, 64);
            }
        }
        text
    }

    /// Up to 512 bytes of title memory at `address` as hex words (a `~raw`
    /// line), and a `~slot` line for every word of them that names a
    /// texture view in `heap`.
    #[cfg(feature = "diagnostics")]
    fn slot_words(text: &mut String, heap: &crate::descriptor::Heap, label: &str, address: u64, len: usize) {
        use std::fmt::Write;
        let mut bytes = vec![0u8; len.min(512) & !3];
        if bytes.is_empty() || !crate::host::read_into(address as *const u8, &mut bytes) {
            let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}: unreadable");
            return;
        }
        let words: Vec<u32> =
            bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let _ = write!(text, "\n    ~raw {label} at {address:#x} bytes {len}:");
        for w in &words {
            let _ = write!(text, " {w:08x}");
        }
        for (i, &index) in words.iter().enumerate() {
            let names = index != 0
                && heap
                    .handle(index)
                    .and_then(crate::descriptor::view)
                    .as_ref()
                    .is_some_and(crate::descriptor::host::is_texture_view);
            if names {
                text.push_str(&Self::slot_line(heap, label, i * 4, index));
            }
        }
    }

    /// One `~slot` line: where the slot number was read (`from`, byte
    /// `at`), what the title's heap holds in slot `index` with the state
    /// of that texture ([`view_state`]), what the host slot was made from,
    /// and what the queue of textures picked by index knows of it.
    #[cfg(feature = "diagnostics")]
    fn slot_line(heap: &crate::descriptor::Heap, from: &str, at: usize, index: u32) -> String {
        let title = heap.handle(index).and_then(crate::descriptor::view);
        let host: String = heap
            .host()
            .and_then(|h| h.describe_slot(index))
            .unwrap_or_else(|| "none".into())
            .chars()
            .take(90)
            .collect();
        let queue = match heap.host() {
            Some(h) => h.texture_slot_state(index, crate::frame::current()),
            None => "no host heap".into(),
        };
        format!(
            "\n    ~slot from={from}+{at:#x} slot={index} title=[{}] host=[{host}] queue=[{queue}]",
            view_state(title.as_ref())
        )
    }

    /// A mesh draw under `VICTORY_MESH_TEST=scissor` rasterises one pixel:
    /// the scissors before it (`on`), the title's after it.
    fn mesh_scissor(&self, list: &HostList, on: bool) {
        if mesh_test() != 2 {
            return;
        }
        if on {
            let one = RECT { left: 0, top: 0, right: 1, bottom: 1 };
            crate::draw::scissors(list, &vec![one; self.scissors.len().max(1)]);
        } else if !self.scissors.is_empty() {
            crate::draw::scissors(list, &self.scissors);
        }
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        list.events.count(crate::pass_events::Count::Draws, 1);
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        if mesh_test() != 1 {
            self.wait_if_bake();
        }
        let ran = mesh_test() != 1
            && mesh_kept(self.pipeline)
            && self.prepare_for(list, false, true)
            && match list.list.cast::<ID3D12GraphicsCommandList6>() {
                Ok(l6) => {
                    #[cfg(feature = "diagnostics")]
                    list.note_op(|| self.op_text(format!("mesh {x}"), false));
                    self.mesh_scissor(list, true);
                    #[cfg(feature = "diagnostics")]
                    if let Some(p) = self.host() {
                        list.ran_indirect(p.pso.as_raw() as usize, &p.name, crate::host::indirects::DIRECT, x, &self.user);
                    }
                    // (The host takes 65,535 groups in a dimension: more is
                    // undefined there.)
                    if x > 65_535 {
                        once!(x, "a mesh dispatch of more groups than the host takes: cut");
                    }
                    let _pix = crate::pix::ScopedListEvent::begin(
                        &list.list,
                        crate::pix::COLOR_MESH,
                        || self.pix_label(&format!("MS {x}")),
                    );
                    list.set_aftermath_marker(|| self.pix_label(&format!("MS {x}")));
                    // SAFETY: an open list with everything set.
                    unsafe { l6.DispatchMesh(x.min(65_535), 1, 1) };
                    drop(_pix);
                    self.drew(self.host());
                    self.mesh_scissor(list, false);
                    DRAWN.fetch_add(1, Ordering::Relaxed);
                    self.record_graph("mesh", "direct", "executed", None);
                    true
                }
                Err(_) => false,
            };
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            self.record_graph(
                "mesh",
                "direct",
                if self.host().is_none() { "refused" } else { "dropped" },
                Some(if self.host().is_none() { "no_host_pipeline" } else { "mesh_prepare_failed" }),
            );
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// The walls trace (`crate::host::walls_trace`): one log line per
    /// frame with the draws of its main pass (four or more colour targets)
    /// by scissor rectangle, and how often each of the title's culling
    /// programs was dispatched. The title clips what it draws
    /// through a window or door to that opening's rectangle while it holds
    /// the camera to be in a room (run 182, frame 1529: 1,386 draws under
    /// `531 0 1789 1337`); in a launch without the room's walls the same
    /// shot has no such rectangle (run 187, frame 1414). The line shows
    /// the frame in which that changes.
    fn walls_census(&self, p: &HostPipeline, compute: bool) {
        const CULL: [(&str, &str); 9] = [
            ("55679a0547649d0b", "tree"),
            ("89d08e561897d4e5", "tree_imposter"),
            ("9209777e8face9dd", "grass"),
            ("17af15c4015cb4b6", "prop"),
            ("fdd56d97a806bcca", "prop_nocull"),
            ("42f717f1b4d18e94", "simple"),
            ("1c4b3c0547e3e6fa", "slod"),
            ("9146291b38ea9ce1", "meshlet_args"),
            ("42683eebec081520", "depth_pyramid_cpu_occlusion"),
        ];
        type Census = (u64, std::collections::BTreeMap<[i32; 4], u32>, [u32; 9]);
        static CENSUS: std::sync::Mutex<Census> =
            std::sync::Mutex::new((u64::MAX, std::collections::BTreeMap::new(), [0; 9]));
        let frame = crate::frame::current();
        let mut census = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
        if census.0 != frame {
            let draws: u32 = census.1.values().sum();
            if draws > 0 {
                let mut rects: Vec<([i32; 4], u32)> = census.1.iter().map(|(r, n)| (*r, *n)).collect();
                rects.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
                let scissors: Vec<String> = rects
                    .iter()
                    .take(5)
                    .map(|(r, n)| format!("{} {} {} {} x{n}", r[0], r[1], r[2], r[3]))
                    .collect();
                let counts = census.2;
                let culling: Vec<String> = CULL
                    .iter()
                    .zip(counts)
                    .filter(|(_, n)| *n > 0)
                    .map(|(c, n)| format!("{}={n}", c.1))
                    .collect();
                tracing::info!(
                    frame = census.0,
                    main_pass_draws = draws,
                    rectangles = rects.len(),
                    scissors = ?scissors,
                    culling = ?culling,
                    "walls trace: the frame's main pass by scissor rectangle, and its culling dispatches"
                );
            }
            census.0 = frame;
            census.1.clear();
            census.2 = [0; 9];
        }
        if compute {
            for (i, c) in CULL.iter().enumerate() {
                if p.stages.iter().any(|s| s.shader.hash.as_str() == c.0) {
                    census.2[i] += 1;
                }
            }
        } else if self.targets.iter().filter(|&&t| t != 0).count() >= 4 {
            let r = self.scissors.first().map_or([0; 4], |r| [r.left, r.top, r.right, r.bottom]);
            *census.1.entry(r).or_insert(0) += 1;
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// (`VICTORY_TABLE_MEMO`) Before a table entry at `handle` read as `kind`
    /// is made readable: skip it if this list made the same entry (same
    /// descriptor bytes, read the same way) readable and nothing changed in
    /// the list since.
    fn entry_begin(&mut self, list: &HostList, handle: u64, kind: ResourceType) -> EntryMemo {
        if table_memo() == 0 {
            return EntryMemo::Off;
        }
        // SAFETY: a descriptor slot in title memory, as `tables` reads it.
        let bytes = unsafe { (handle as *const [u64; 4]).read_unaligned() };
        let tested = TESTED_DEPTH.get();
        let stores = STORES.get();
        let key = (handle, bytes, kind, stores, tested.0);
        let epoch = list.epoch();
        memo_count(0);
        let fast = crate::host::submit_fast();
        let bfast = bind_fast();
        let tex_gen = if fast { crate::resource::texture_epoch() } else { 0 };
        let (hit, depth_hit) = match self.entry_memo.get_mut(&key) {
            None => {
                memo_count(9);
                (false, false)
            }
            Some(&mut (e, depth, seen, _)) if e != epoch => {
                if bfast
                    && table_memo() == 1
                    && seen == Seen::Nothing
                    && (kind != ResourceType::Uav || (!stores && write_skip()))
                    && let Some(&(be, ce, ci, bdepth)) = self.entry_buf_memo.get(&key)
                    && entry_buf_memo_valid(
                        be,
                        ce,
                        ci,
                        self.buffer_epoch,
                        crate::host::copies_epoch(),
                        crate::host::copies_invalidated_epoch(),
                    )
                {
                    (true, bdepth || depth)
                } else {
                    memo_count(10);
                    (false, false)
                }
            }
            Some(&mut (_, depth, seen, ref mut cached_gen)) => {
                if seen == Seen::Nothing || (fast && *cached_gen == tex_gen) {
                    (true, depth)
                } else if copy_stands(seen, handle) {
                    if fast {
                        *cached_gen = tex_gen;
                    }
                    (true, depth)
                } else {
                    memo_count(11);
                    (false, false)
                }
            }
        };
        if hit {
            memo_count(1);
            if table_memo() == 1 {
                if depth_hit {
                    TESTED_DEPTH.set((tested.0, true));
                }
                return EntryMemo::Skip;
            }
        }
        TESTED_DEPTH.set((tested.0, false));
        let verify_steps = hit.then(|| list.deferred_steps());
        EntryMemo::Do { key, epoch, verify_steps, depth_before: tested, depth_hit }
    }

    /// (`VICTORY_TABLE_MEMO`) After the entry of [`State::entry_begin`].
    fn entry_end(&mut self, list: &HostList, memo: EntryMemo, view: Option<&View>) {
        let EntryMemo::Do { key, epoch, verify_steps, depth_before, depth_hit } = memo else {
            return;
        };
        let depth = TESTED_DEPTH.get().1;
        TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
        if let Some(steps) = verify_steps {
            if list.epoch() != epoch {
                memo_count(2);
                static SAID: AtomicU64 = AtomicU64::new(0);
                if SAID.fetch_add(1, Ordering::Relaxed) < 20 {
                    tracing::warn!(
                        handle = format_args!("{:#x}", key.0),
                        kind = ?key.2,
                        stores = key.3,
                        tested = format_args!("{:#x}", key.4),
                        ?view,
                        "table memo (verify): a remembered entry's whole path changed the list"
                    );
                }
            }
            if list.deferred_steps() != steps {
                memo_count(3);
            }
            if depth != depth_hit {
                memo_count(4);
            }
        }
        if self.entry_memo.len() >= 1 << 16 {
            self.entry_memo.clear();
        }
        match view.and_then(memo_copy) {
            Some(seen) => {
                let tex_gen = if crate::host::submit_fast() {
                    crate::resource::texture_epoch()
                } else {
                    0
                };
                self.entry_memo.insert(key, (list.epoch(), depth, seen, tex_gen));
                if bind_fast()
                    && table_memo() == 1
                    && seen == Seen::Nothing
                    && (key.2 != ResourceType::Uav || (!key.3 && write_skip()))
                {
                    if self.entry_buf_memo.len() >= 1 << 16 {
                        self.entry_buf_memo.clear();
                    }
                    self.entry_buf_memo.insert(
                        key,
                        (
                            self.buffer_epoch,
                            crate::host::copies_epoch(),
                            crate::host::copies_invalidated_epoch(),
                            depth,
                        ),
                    );
                }
            }
            None => {
                memo_count(12);
                self.entry_memo.remove(&key);
                if bind_fast() {
                    self.entry_buf_memo.remove(&key);
                }
            }
        }
    }

    /// (`VICTORY_TABLE_MEMO`) [`root_view`], once per list for the same
    /// address and kind while nothing changes in the list.
    fn root_view_memo(&mut self, list: &HostList, address: u64, srv: bool) -> Option<u64> {
        if table_memo() == 0 {
            return root_view(list, address, srv);
        }
        let key = (address, u8::from(srv));
        let epoch = list.epoch();
        memo_count(5);
        let known = self.view_memo.get(&key).copied().filter(|&(e, _)| e == epoch);
        if let Some((_, gpu)) = known {
            memo_count(6);
            if table_memo() == 1 {
                return gpu;
            }
        }
        let verify = known.map(|(_, was)| (was, list.deferred_steps()));
        let gpu = root_view(list, address, srv);
        if let Some((was, steps)) = verify {
            if list.epoch() != epoch || list.deferred_steps() != steps {
                memo_count(7);
            }
            if was != gpu {
                memo_count(8);
            }
        }
        if self.view_memo.len() >= 1 << 14 {
            self.view_memo.clear();
        }
        self.view_memo.insert(key, (list.epoch(), gpu));
        gpu
    }

    /// (`VICTORY_TABLE_MEMO`) A root view's bringing up to date (`key`:
    /// address and kind) done earlier in the list with nothing changed since.
    fn root_ready_memo(&mut self, list: &HostList, key: (u64, u8), whole: impl FnOnce(&HostList)) -> bool {
        if table_memo() == 0 {
            return false;
        }
        let epoch = list.epoch();
        memo_count(5);
        let known = self.view_memo.get(&key).is_some_and(|&(e, _)| e == epoch);
        if !known {
            if self.view_memo.len() >= 1 << 14 {
                self.view_memo.clear();
            }
            self.view_memo.insert(key, (epoch, None));
            return false;
        }
        memo_count(6);
        if table_memo() == 2 {
            let steps = list.deferred_steps();
            whole(list);
            if list.epoch() != epoch || list.deferred_steps() != steps {
                memo_count(7);
            }
        }
        true
    }

    fn table_entry(&mut self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let memo = self.entry_begin(list, handle, u.kind);
        if matches!(memo, EntryMemo::Skip) {
            return;
        }
        let view = self.table_entry_whole(list, u, handle);
        self.entry_end(list, memo, view.as_ref());
    }

    fn table_entry_whole(&self, list: &HostList, u: &UsedResource, handle: u64) -> Option<View> {
        let heap = if bind_fast() && u.kind == ResourceType::Sampler && self.heaps[1] != 0 {
            let s = crate::descriptor::heap(self.heaps[1] as This);
            if s.index(handle).is_some() { Some(s) } else { self.heap_of(handle) }
        } else {
            self.heap_of(handle)
        }?;
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return None;
        };
        let view = host.mirror(index, handle, true)?;
        if !self.read_seen(list, u.kind, handle) {
            self.read_entry(list, u, handle, &view);
        }
        // Up to date by this draw: not the texture pass's to make.
        if crate::descriptor::host::is_texture_view(&view) {
            host.texture_slot_tabled(index, true);
        } else {
            host.slot_tabled(index);
        }
        Some(view)
    }

    /// The fast path reads a complete record from this bound descriptor slot.
    fn direct_slot(&self, handle: u64, kind: ResourceType) -> bool {
        self.heap_of(handle).is_some_and(|heap| {
            heap.samplers() == (kind == ResourceType::Sampler)
                && heap.index(handle).and_then(|index| heap.handle(index)) == Some(handle)
        })
    }

    /// (`VICTORY_BIND_FAST=1`) Direct table entry with sampler caching and
    /// `Seen` classification for whole-plan `direct_memo`.
    fn table_entry_direct_fast(
        &mut self,
        list: &HostList,
        u: &UsedResource,
        handle: u64,
        copies_ep: u64,
        copies_inv: u64,
    ) -> Option<Seen> {
        if !self.direct_slot(handle, u.kind) {
            return None;
        }
        if u.kind == ResourceType::Sampler {
            // SAFETY: a 16-byte sampler slot in a bound heap.
            let rec = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            if self.sampler_mirrored.get(&handle) == Some(&rec) {
                bind_fast_stat(11, 1);
                return Some(Seen::Nothing);
            }
            let view = self.table_entry_whole(list, u, handle);
            if matches!(view, Some(View::Sampler(..))) {
                if self.sampler_mirrored.len() >= 1 << 14 {
                    self.sampler_mirrored.clear();
                }
                self.sampler_mirrored.insert(handle, rec);
                return Some(Seen::Nothing);
            }
            return None;
        }
        let memo = self.entry_begin(list, handle, u.kind);
        if matches!(memo, EntryMemo::Skip) {
            // Look up cached `Seen` so `direct_memo` knows whether textures exist.
            // SAFETY: a descriptor slot in title memory.
            let bytes = unsafe { (handle as *const [u64; 4]).read_unaligned() };
            let key = (handle, bytes, u.kind, STORES.get(), TESTED_DEPTH.get().0);
            return self.entry_memo.get(&key).map(|&(_, _, seen, _)| seen);
        }
        // Also support buffer-epoch memo even if `VICTORY_TABLE_MEMO=0`.
        if matches!(memo, EntryMemo::Off)
            && (u.kind != ResourceType::Uav || (!STORES.get() && write_skip()))
        {
            // SAFETY: a descriptor slot in title memory.
            let bytes = unsafe { (handle as *const [u64; 4]).read_unaligned() };
            let tested = TESTED_DEPTH.get();
            let key = (handle, bytes, u.kind, STORES.get(), tested.0);
            if let Some(&(be, ce, ci, bdepth)) = self.entry_buf_memo.get(&key)
                && entry_buf_memo_valid(be, ce, ci, self.buffer_epoch, copies_ep, copies_inv)
            {
                if bdepth {
                    TESTED_DEPTH.set((tested.0, true));
                }
                return Some(Seen::Nothing);
            }
            let view = self.table_entry_whole(list, u, handle);
            let seen = view.as_ref().and_then(memo_copy);
            if seen == Some(Seen::Nothing) {
                if self.entry_buf_memo.len() >= 1 << 16 {
                    self.entry_buf_memo.clear();
                }
                self.entry_buf_memo
                    .insert(key, (self.buffer_epoch, copies_ep, copies_inv, false));
            }
            return seen;
        }
        let view = self.table_entry_whole(list, u, handle);
        let seen = view.as_ref().and_then(memo_copy);
        self.entry_end(list, memo, view.as_ref());
        seen
    }

    /// The descriptors a shader reads through tables. Tables holding a
    /// constant buffer are made afresh for the draw in dynamic slots, with
    /// the constant data copied to upload memory when the list is
    /// submitted: the host wants constant buffers 256-byte aligned, the
    /// console only 16. Returns those tables' new byte offsets by root
    /// parameter; the other tables' slots are made from the title's.
    ///
    /// Within a list, the same table holding the same descriptors is made
    /// once: its constant data is copied at submission either way, and the
    /// big tables the world binds would otherwise take hundreds of slots per
    /// draw, wrapping the dynamic slots onto lists not yet submitted.
    pub(crate) fn tables(
        &mut self,
        list: &HostList,
        plan: &TablePlan,
        compute: bool,
    ) -> Few<(u8, u32), 16> {
        let mut fresh = [0u64; 4];
        let selected_slot = |mask: &[u64; 4], slot: u8| mask[usize::from(slot / 64)] & (1u64 << (slot % 64)) != 0;
        for group in &plan.groups {
            let slot = group.slot;
            let needs_snapshot = group.has_cbv
                || match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::Table(table)) => self.heap_of(table).is_some_and(|heap| {
                        heap.host()
                            .is_some_and(|host| group.needs_snapshot(heap, host.count(), table))
                    }),
                    _ => false,
                };
            if needs_snapshot {
                fresh[usize::from(slot / 64)] |= 1u64 << (slot % 64);
            }
        }
        let split = thin_split_on();
        let bfast = bind_fast();
        let (copies_ep, copies_inv) = if bfast {
            (crate::host::copies_epoch(), crate::host::copies_invalidated_epoch())
        } else {
            (0, 0)
        };
        let t_direct = split.then(std::time::Instant::now);
        let walk_slots = crate::asked_for!("VICTORY_TABLE_SLOT_WALK");
        let inline_constants = crate::asked_for!("VICTORY_INLINE_CBV_RANGES");
        if bfast && table_memo() != 2 && !plan.direct.is_empty() {
            let stores = STORES.get();
            let uav_writes = stores || !write_skip();
            let mut any_direct = false;
            let mut eligible = true;
            let (mut h1, mut h2) = (0x517c_c1b7_2722_0a95u64, 0x9e37_79b9_7f4a_7c15u64);
            let roots = self.roots_ref(compute);
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                if selected_slot(&fresh, group.slot) {
                    continue;
                }
                any_direct = true;
                let u = &group.entries[e];
                if u.kind == ResourceType::Uav && uav_writes {
                    eligible = false;
                    break;
                }
                match roots.get(usize::from(group.slot)) {
                    Some(&Root::Table(table)) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        if !self.direct_slot(handle, u.kind) {
                            eligible = false;
                            break;
                        }
                        let kind = match u.kind {
                            ResourceType::Srv => 0,
                            ResourceType::Sampler => 1,
                            ResourceType::Cbv => 2,
                            ResourceType::Uav => 3,
                            ResourceType::Other(op) => 4 + u64::from(op),
                        };
                        let words = if u.kind == ResourceType::Sampler {
                            // SAFETY: a 16-byte sampler slot in a bound heap.
                            let [first, second] = unsafe { (handle as *const [u64; 2]).read_unaligned() };
                            [first, second, 0, 0]
                        } else {
                            // SAFETY: a 32-byte view slot in a bound heap.
                            unsafe { (handle as *const [u64; 4]).read_unaligned() }
                        };
                        mix_direct_entry(&mut h1, &mut h2, handle, kind, words);
                    }
                    _ => {
                        mix_direct_entry(&mut h1, &mut h2, (g as u64) << 32 | e as u64, 0xff, [0; 4]);
                    }
                }
            }
            if any_direct {
                let tested = TESTED_DEPTH.get();
                let dm_key = (std::ptr::from_ref(plan) as usize, fresh, stores, tested.0);
                let tex_ep = crate::resource::texture_epoch();
                let list_ep = list.epoch();
                let dm_hit = eligible
                    && self
                        .direct_memo
                        .get(&dm_key)
                        .is_some_and(|entry| {
                            if direct_memo_valid(
                                entry,
                                h1,
                                h2,
                                self.buffer_epoch,
                                copies_ep,
                                copies_inv,
                                list_ep,
                                tex_ep,
                            ) {
                                if entry.depth_hit {
                                    TESTED_DEPTH.set((tested.0, true));
                                }
                                true
                            } else {
                                false
                            }
                        });
                if dm_hit {
                    bind_fast_stat(10, 1);
                } else {
                    if eligible {
                        TESTED_DEPTH.set((tested.0, false));
                    }
                    let mut all_cacheable = eligible;
                    let mut has_textures = false;
                    for &(g, e) in &plan.direct {
                        let group = &plan.groups[g];
                        if selected_slot(&fresh, group.slot) {
                            continue;
                        }
                        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(group.slot)) else {
                            continue;
                        };
                        let u = &group.entries[e];
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        match self.table_entry_direct_fast(list, u, handle, copies_ep, copies_inv) {
                            Some(Seen::Nothing) => {}
                            Some(_) => has_textures = true,
                            None => all_cacheable = false,
                        }
                    }
                    if eligible {
                        let depth_hit = TESTED_DEPTH.get().1;
                        TESTED_DEPTH.set((tested.0, tested.1 || depth_hit));
                        if all_cacheable {
                            if self.direct_memo.len() >= 1 << 14 {
                                self.direct_memo.clear();
                            }
                            self.direct_memo.insert(
                                dm_key,
                                DirectMemoEntry {
                                    h1,
                                    h2,
                                    has_textures,
                                    depth_hit,
                                    list_epoch: list.epoch(),
                                    tex_epoch: tex_ep,
                                    buf_epoch: self.buffer_epoch,
                                    copies_ep,
                                    copies_inv,
                                },
                            );
                        }
                    }
                }
            }
        } else {
            for &(g, e) in &plan.direct {
                let group = &plan.groups[g];
                if !selected_slot(&fresh, group.slot) {
                    self.table_entry(list, &group.entries[e], compute);
                }
            }
        }
        if let Some(t) = t_direct {
            THIN_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let mut made = Few::default();
        let post_fast = crate::asked_for!("VICTORY_POST_LOOP_FAST");
        let memo_slots = post_fast && table_memo_slots();
        let mut post_profile = PostLoopProfile { local: (split && post_fast).then_some([0; POST_LOOP_CBV + 1]) };
        for group in &plan.groups {
            let slot = group.slot;
            if !selected_slot(&fresh, slot) {
                continue;
            }
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            let entries = &group.entries;
            let heap = if bfast && self.heaps[0] != 0 {
                let h = crate::descriptor::heap(self.heaps[0] as This);
                if h.index(table).is_some() { Some(h) } else { self.heap_of(table) }
            } else {
                self.heap_of(table)
            };
            let Some(heap) = heap else {
                continue;
            };
            if heap.samplers() || (table - heap.start) % 32 != 0 {
                continue;
            }
            let Some(host) = heap.host() else {
                continue;
            };
            let mut selected: Vec<u32> = group
                .indexed
                .iter()
                .map(|index| {
                    let constant = self.user_value(
                        compute,
                        index.constant_slot,
                        RootType::Constants,
                        index.constant_dword,
                    );
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                })
                .collect();
            selected.sort_unstable();
            selected.dedup();
            let n = (group.max_dword / 8).max(selected.last().copied().unwrap_or(0)) + 1;
            let last = table.checked_add(u64::from(n - 1) * 32);
            if n > crate::descriptor::host::DYNAMIC
                || last.and_then(|handle| heap.index(handle)).is_none()
            {
                once!(slot, n, "fresh descriptor table exceeds the available span");
                continue;
            }
            // The table and what its entries hold (record words).
            let fast = crate::host::submit_fast();
            let mut words_scratch = std::mem::take(&mut self.words_scratch);
            words_scratch.clear();
            let key = {
                let mut h = RecordHash::default();
                if fast {
                    words_scratch.reserve(n as usize);
                }
                for k in 0..n {
                    let at = table + u64::from(k) * 32;
                    // SAFETY: a descriptor slot in title memory.
                    let w = unsafe { (at as *const [u32; 3]).read_unaligned() };
                    h.add(w);
                    if fast {
                        words_scratch.push(w);
                    }
                }
                (table, n, h.0)
            };
            // Who reads of it, and as what, as far as [`readable`] goes by it.
            let reader = (std::ptr::from_ref(plan) as usize, plan.direct.len(), STORES.get(), TESTED_DEPTH.get().0);
            if let Some(known) = self.fresh_tables.get_mut(&key)
                && list.constants_current(&mut known.captured, &known.constants)
            {
                let t_hit = split.then(std::time::Instant::now);
                self.words_scratch = words_scratch;
                let first = known.first;
                let known_epoch = known.epoch;
                // This reader had it brought up to date, and nothing in the
                // list changed since: nothing to do again.
                let once = ready_once() && selected.is_empty() && !group.has_uav;
                if once
                    && known_epoch == list.epoch()
                    && let Some((_, depth)) = known.ready.iter().find(|(r, _)| *r == reader)
                {
                    if *depth {
                        TESTED_DEPTH.set((reader.3, true));
                    }
                    if let Some(t) = t_hit {
                        THIN_SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let can_fast_once = bfast
                    && table_memo() != 2
                    && ready_once()
                    && selected.is_empty()
                    && (!group.has_uav || (!STORES.get() && write_skip()));
                let heap_ptr = std::ptr::from_ref(heap) as usize;
                let tex_ep = if can_fast_once { crate::resource::texture_epoch() } else { 0 };
                let list_ep = if can_fast_once { list.epoch() } else { 0 };
                if can_fast_once
                    && let Some(entries_fast) = self.fresh_fast_ready.get(&(heap_ptr, first))
                    && let Some(fr) = entries_fast.iter().find(|fr| {
                        fresh_ready_fast_valid(
                            fr,
                            reader,
                            self.buffer_epoch,
                            copies_ep,
                            copies_inv,
                            list_ep,
                            tex_ep,
                        )
                    })
                {
                    if fr.depth_hit {
                        TESTED_DEPTH.set((reader.3, true));
                    }
                    if fr.buf_only && known_epoch != list_ep {
                        bind_fast_stat(12, 1);
                    }
                    if let Some(t) = t_hit {
                        THIN_SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    made.push((slot, first * 32));
                    continue;
                }
                let depth_before = TESTED_DEPTH.get();
                TESTED_DEPTH.set((depth_before.0, false));
                let mut all_buf_only = can_fast_once;
                let mut all_cacheable = can_fast_once;
                for u in entries.iter().filter(|u| u.kind != ResourceType::Cbv) {
                    if bfast && u.kind == ResourceType::Sampler {
                        continue;
                    }
                    let handle = table + u64::from(u.table_offset_dwords) * 4;
                    let memo = self.entry_begin(list, handle, u.kind);
                    if matches!(memo, EntryMemo::Skip) {
                        if can_fast_once && all_buf_only {
                            // SAFETY: a descriptor slot in title memory.
                            let bytes = unsafe { (handle as *const [u64; 4]).read_unaligned() };
                            let ekey = (handle, bytes, u.kind, STORES.get(), depth_before.0);
                            if self.entry_memo.get(&ekey).is_none_or(|&(_, _, seen, _)| seen != Seen::Nothing) {
                                all_buf_only = false;
                            }
                        }
                        continue;
                    }
                    if matches!(memo, EntryMemo::Off) && self.read_seen(list, u.kind, handle) {
                        if can_fast_once {
                            all_buf_only = false;
                        }
                        continue;
                    }
                    let view = crate::descriptor::view(handle);
                    if let Some(view) = &view {
                        self.read_entry(list, u, handle, view);
                    }
                    if can_fast_once {
                        match view.as_ref().and_then(memo_copy) {
                            Some(Seen::Nothing) => {}
                            Some(_) => all_buf_only = false,
                            None => {
                                all_buf_only = false;
                                all_cacheable = false;
                            }
                        }
                    }
                    self.entry_end(list, memo, view.as_ref());
                }
                for k in selected {
                    if group.entry(k).is_some() {
                        continue;
                    }
                    let handle = table + u64::from(k) * 32;
                    if let Some(view) = crate::descriptor::view(handle)
                        && let Some(kind) = view_kind(&view)
                    {
                        if self.read_seen(list, kind, handle) {
                            continue;
                        }
                        self.read(list, kind, handle, &view);
                    }
                }
                let depth = TESTED_DEPTH.get().1;
                TESTED_DEPTH.set((depth_before.0, depth_before.1 || depth));
                if once && let Some(known) = self.fresh_tables.get_mut(&key) {
                    // (The epoch as it is now: what this changed itself it
                    // need not do again.)
                    let epoch = list.epoch();
                    if known.epoch != epoch {
                        known.epoch = epoch;
                        known.ready.clear();
                    }
                    if known.ready.len() < 16 {
                        known.ready.push((reader, depth));
                    }
                }
                if can_fast_once && all_cacheable {
                    let rec = FreshReadyFast {
                        reader,
                        depth_hit: depth,
                        buf_only: all_buf_only,
                        list_epoch: list.epoch(),
                        tex_epoch: tex_ep,
                        buf_epoch: self.buffer_epoch,
                        copies_ep,
                        copies_inv,
                    };
                    let list_vec = self.fresh_fast_ready.entry((heap_ptr, first)).or_default();
                    if let Some(slot_rec) = list_vec.iter_mut().find(|r| r.reader == reader) {
                        *slot_rec = rec;
                    } else if list_vec.len() < 16 {
                        list_vec.push(rec);
                    }
                }
                if let Some(t) = t_hit {
                    THIN_SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                made.push((slot, first * 32));
                continue;
            }
            let t_make = split.then(std::time::Instant::now);
            let t_dyn = split.then(std::time::Instant::now);
            let heap_ptr = std::ptr::from_ref(heap) as usize;
            let Some(first) = self.alloc_dynamic(heap_ptr, host, n) else {
                self.words_scratch = words_scratch;
                // No room: the draw must not run with the title's own
                // offsets (slots never made for it); `bind` drops it.
                made.push((slot, u32::MAX));
                continue;
            };
            if let Some(t) = t_dyn {
                THIN_SPLIT[6].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let mut constants = FreshConstants::new(inline_constants || post_fast);
            // The title's own slots of this table: what the draw reads of
            // them it brings up to date here, in the dynamic slots.
            let title_first = heap.index(table).filter(|first| first + n <= host.count());
            // They are such a table's, whatever they hold. (Of a big one,
            // which may lie over slots shaders pick by index, only the ones
            // the shader names.)
            if let Some(title) = title_first {
                if (walk_slots || post_fast) && n > 64 {
                    for &(k, _) in group.by_descriptor.iter().take_while(|&&(k, _)| k < n) {
                        host.slot_tabled(title + k);
                    }
                } else {
                    for k in (0..n).filter(|&k| n <= 64 || group.entry(k).is_some()) {
                        host.slot_tabled(title + k);
                    }
                }
            }
            let list_views = crate::descriptor::host::list_views();
            let list_hold = crate::descriptor::host::list_hold();
            if self.recording == 0 {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                self.recording = NEXT.fetch_add(1, Ordering::Relaxed);
            }
            let recording = self.recording;
            let mut hold_keep = std::mem::take(&mut self.hold_keep);
            hold_keep.clear();
            let mut listed_scratch = std::mem::take(&mut self.listed_scratch);
            let batched_listed = fast && list_views && list_hold;
            let t_batch = split.then(std::time::Instant::now);
            if batched_listed {
                host.make_listed_batch(recording, first, &words_scratch, &mut hold_keep, &mut listed_scratch);
            }
            if let Some(t) = t_batch {
                THIN_SPLIT[7].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let t_loop = split.then(std::time::Instant::now);
            let mut reads = FreshSlotReads {
                group, named: &group.by_descriptor, selected: &selected, walk_entries: walk_slots || post_fast, post_fast,
            };
            // The whole range: a shader may index past the entries its
            // used-resource list names (descriptor arrays).
            for k in 0..n {
                let index = first + k;
                // A view this list has made before: its descriptor copied,
                // and nothing more if nothing changed in the list since.
                let mut batch_constant: Option<(u64, u32)> = None;
                let listed_hit = if batched_listed {
                    match listed_scratch[k as usize] {
                        crate::descriptor::host::BatchSlot::Listed(view_idx, listed) => {
                            Some((FreshListedKey::Index(view_idx), listed))
                        }
                        crate::descriptor::host::BatchSlot::Null => {
                            if reads.entry(k).is_some() {
                                once!(slot, "a table entry without a view");
                            }
                            continue;
                        }
                        crate::descriptor::host::BatchSlot::Constant(address, size) => {
                            batch_constant = Some((address, size));
                            None
                        }
                        crate::descriptor::host::BatchSlot::Fallback => None,
                    }
                } else if list_views {
                    crate::descriptor::record_at(table + u64::from(k) * 32).and_then(|words| {
                        let listed = if list_hold {
                            host.make_listed_hold(recording, words, index, &mut hold_keep)?
                        } else {
                            host.make_listed(recording, words, index)?
                        };
                        Some((FreshListedKey::Words(words), listed))
                    })
                } else {
                    None
                };
                if let Some((listed_key, mut listed)) = listed_hit {
                    let used = reads.entry(k);
                    let kind = used.map(|u| u.kind).or_else(|| reads.selected(k).then_some(listed.kind).flatten());
                    let was = (listed.ready, listed.tabled);
                    let fetch_view = || match listed_key {
                        FreshListedKey::Index(idx) => crate::descriptor::host::listed_view_idx(recording, idx),
                        FreshListedKey::Words(words) => crate::descriptor::host::listed_view(recording, words),
                    };
                    #[cfg(feature = "diagnostics")]
                    if !listed.texture
                        && let Some(view) = fetch_view()
                    {
                        crate::capture::probe_note(&view, || {
                            format!(
                                "listed k={k} kind={kind:?} ready_this_list={} thin={} memo_slots={memo_slots} post_fast={post_fast}",
                                listed.ready.0 == list.epoch(),
                                crate::host::thin_fast()
                            )
                        });
                    }
                    if let Some(kind) = kind {
                        let tested = TESTED_DEPTH.get();
                        let thin_buffer_srv = crate::host::thin_fast() && kind == ResourceType::Srv && !listed.texture;
                        // (`VICTORY_LIST_ALIAS_EXACT=1`) A view of an aliased
                        // texture is not known ready by the epoch alone: its
                        // copy follows the source's writes (`crate::texture::alias`).
                        // Under `VICTORY_SUBMIT_FAST=1`, `listed.aliased` is
                        // cached per `ListView` (invalidated by `tex_epoch` on
                        // any `TARGETS_AT` change) to skip cloning `View` and
                        // locking `TARGETS_AT` on 99.9% non-aliased hits.
                        let alias_view = (kind == ResourceType::Srv
                            && list_alias_exact()
                            && (!fast || listed.aliased)
                            && listed.ready.0 == list.epoch()
                            && listed.ready.1 == tested.0)
                            .then(fetch_view)
                            .flatten()
                            .filter(|v| fast || aliased_view(v));
                        if let Some(view) = alias_view {
                            let (epoch, steps) = (list.epoch(), list.deferred_steps());
                            TESTED_DEPTH.set((tested.0, false));
                            used.map_or_else(|| readable(list, kind, &view), |u| readable_entry(list, u, &view));
                            let depth = TESTED_DEPTH.get().1;
                            TESTED_DEPTH.set((tested.0, tested.1 || depth));
                            LIST_ALIAS[0].fetch_add(1, Ordering::Relaxed);
                            if list.epoch() != epoch || list.deferred_steps() != steps {
                                LIST_ALIAS[1].fetch_add(1, Ordering::Relaxed);
                                listed.ready = (list.epoch(), tested.0, depth);
                                static SAID: AtomicU64 = AtomicU64::new(0);
                                if SAID.fetch_add(1, Ordering::Relaxed) < 30 {
                                    tracing::warn!(
                                        view = %alias_label(&view),
                                        pipeline = format_args!("{:#x}", self.pipeline),
                                        "an aliased texture's copy redone where the list's views took it as ready (VICTORY_LIST_ALIAS_EXACT)"
                                    );
                                }
                            }
                        } else if kind == ResourceType::Srv
                            && listed.ready.0 == list.epoch()
                            && (thin_buffer_srv || listed.ready.1 == tested.0)
                        {
                            if split {
                                post_profile.add(11, 1);
                            }
                            if listed.ready.2 && !thin_buffer_srv {
                                TESTED_DEPTH.set((tested.0, true));
                            }
                        } else {
                            let handle = table + u64::from(k) * 32;
                            let tm = (split && (!post_fast || memo_slots)).then(std::time::Instant::now);
                            let memo = if !thin_buffer_srv && (memo_slots || (!post_fast && table_memo_slots())) {
                                self.entry_begin(list, handle, kind)
                            } else {
                                EntryMemo::Off
                            };
                            post_profile.time(5, None, tm);
                            if !matches!(memo, EntryMemo::Skip) {
                                let known_unaliased = fast && !listed.aliased;
                                let run_read = |view: &View,
                                                cached_buf: Option<&(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
                                                cached_placed: Option<(usize, u32)>| {
                                    let _ = crate::residency::take_staging_deferred();
                                    let tested = TESTED_DEPTH.get();
                                    // A cached buffer read never changes depth or defers
                                    // texture staging. Keep the initial staging reset.
                                    let reads_depth = !post_fast || cached_buf.is_none();
                                    if reads_depth {
                                        TESTED_DEPTH.set((tested.0, false));
                                    }
                                    let tr = split.then(std::time::Instant::now);
                                    if let Some(buf) = cached_buf {
                                        used.map_or_else(
                                            || readable_buffer(list, kind, buf, post_fast),
                                            |u| readable_entry_buffer(list, u, buf, post_fast),
                                        );
                                        post_profile.time(0, Some(6), tr);
                                    } else if let Some((res, first_mip)) = cached_placed
                                        && kind == ResourceType::Srv
                                    {
                                        readable_srv_texture(list, res, first_mip, known_unaliased);
                                        post_profile.time(1, Some(7), tr);
                                    } else {
                                        used.map_or_else(
                                            || readable_with_alias(list, kind, view, known_unaliased),
                                            |u| readable_entry_with_alias(list, u, view, known_unaliased),
                                        );
                                        post_profile.time(2, Some(8), tr);
                                    }
                                    let depth = reads_depth && TESTED_DEPTH.get().1;
                                    if reads_depth {
                                        TESTED_DEPTH.set((tested.0, tested.1 || depth));
                                    }
                                    if kind == ResourceType::Srv
                                        && (!reads_depth || !crate::residency::take_staging_deferred())
                                    {
                                        listed.ready = (list.epoch(), tested.0, depth);
                                    }
                                    self.entry_end(list, memo, Some(view));
                                };
                                if fast
                                    && let FreshListedKey::Index(idx) = listed_key
                                {
                                    let _ = crate::descriptor::host::with_listed_view_idx(recording, idx, run_read);
                                } else if let Some(view) = fetch_view() {
                                    run_read(&view, None, None);
                                }
                            }
                        }
                    }
                    if let Some(title) = title_first
                        && listed.texture
                        && (listed.tabled != Some((title + k, kind.is_some()))
                            || (crate::descriptor::host::tabled_reread()
                                && kind.is_some()
                                && host.texture_slot_queued(title + k)))
                    {
                        let tt = split.then(std::time::Instant::now);
                        listed.tabled = Some((title + k, kind.is_some()));
                        host.texture_slot_tabled(title + k, kind.is_some());
                        if kind.is_some() {
                            host.mirror_after(list, title + k, table + u64::from(k) * 32);
                        }
                        post_profile.time(3, Some(9), tt);
                    }
                    if was != (listed.ready, listed.tabled) {
                        match listed_key {
                            FreshListedKey::Index(idx) => crate::descriptor::host::note_listed_idx(recording, idx, listed),
                            FreshListedKey::Words(words) => crate::descriptor::host::note_listed(recording, words, listed),
                        }
                    }
                    continue;
                }
                if let Some((address, size)) = batch_constant {
                    let t_cbv = split.then(std::time::Instant::now);
                    let requested = size;
                    let Some(trimmed) = crate::descriptor::host::constant_range(address, size) else {
                        host.make_null(index);
                        post_profile.time(POST_LOOP_CBV, None, t_cbv);
                        continue;
                    };
                    let start = address as usize;
                    let end = start.saturating_add(trimmed as usize);
                    if let Some((buffer, gpu, serial)) = list.produced_constants(start, end) {
                        host.constant_at(index, &buffer, gpu, trimmed);
                        constants.push((start, end, serial));
                        post_profile.time(POST_LOOP_CBV, None, t_cbv);
                        continue;
                    }
                    let slot = (heap_ptr, index);
                    let Some((_, len)) = table_constant_scratch(list, host, index, address, size, slot) else {
                        host.make_null(index);
                        post_profile.time(POST_LOOP_CBV, None, t_cbv);
                        continue;
                    };
                    constants.push((start, start.saturating_add(len as usize), 0));
                    if requested != len {
                        CBV_COPY_TRIMMED[0].fetch_add(1, Ordering::Relaxed);
                        CBV_COPY_TRIMMED[1]
                            .fetch_add(u64::from(requested - len), Ordering::Relaxed);
                    }
                    post_profile.time(POST_LOOP_CBV, None, t_cbv);
                    continue;
                }
                let t_fb = split.then(std::time::Instant::now);
                let used = reads.entry(k);
                let handle = table + u64::from(k) * 32;
                match crate::descriptor::view(handle) {
                    Some(View::Constant(address, size)) => {
                        let requested = size;
                        let Some(trimmed) = crate::descriptor::host::constant_range(address, size) else {
                            host.make_null(index);
                            post_profile.time(4, Some(10), t_fb);
                            continue;
                        };
                        let start = address as usize;
                        let end = start.saturating_add(trimmed as usize);
                        if let Some((buffer, gpu, serial)) = list.produced_constants(start, end) {
                            host.constant_at(index, &buffer, gpu, trimmed);
                            constants.push((start, end, serial));
                            post_profile.time(4, Some(10), t_fb);
                            continue;
                        }
                        let slot = (heap_ptr, index);
                        let Some((_, len)) = table_constant_scratch(list, host, index, address, size, slot) else {
                            host.make_null(index);
                            post_profile.time(4, Some(10), t_fb);
                            continue;
                        };
                        constants.push((start, start.saturating_add(len as usize), 0));
                        if requested != len {
                            CBV_COPY_TRIMMED[0].fetch_add(1, Ordering::Relaxed);
                            CBV_COPY_TRIMMED[1]
                                .fetch_add(u64::from(requested - len), Ordering::Relaxed);
                        }
                    }
                    Some(view) => {
                        host.make_at(index, &view);
                        let kind = used.map(|u| u.kind).or_else(|| {
                            reads.selected(k).then(|| view_kind(&view)).flatten()
                        });
                        if let Some(kind) = kind {
                            let memo = if memo_slots || (!post_fast && table_memo_slots()) {
                                self.entry_begin(list, handle, kind)
                            } else {
                                EntryMemo::Off
                            };
                            if !matches!(memo, EntryMemo::Skip) {
                                if !matches!(memo, EntryMemo::Off) || !self.read_seen(list, kind, handle) {
                                    used.map_or_else(
                                        || self.read(list, kind, handle, &view),
                                        |u| self.read_entry(list, u, handle, &view),
                                    );
                                }
                                self.entry_end(list, memo, Some(&view));
                            }
                        }
                        // The title's slot is a table's: out of the queue
                        // of textures picked by index if the draw read it
                        // (its texture is up to date now), and made in
                        // place as the texture pass would have made it,
                        // for a shader that picks it by index all the same.
                        if let Some(title) = title_first
                            && crate::descriptor::host::is_texture_view(&view)
                        {
                            host.texture_slot_tabled(title + k, kind.is_some());
                            if kind.is_some() {
                                host.mirror_after(list, title + k, handle);
                            }
                        }
                    }
                    None => {
                        host.make_null(index);
                        if used.is_some() {
                            once!(slot, "a table entry without a view");
                        }
                    }
                }
                post_profile.time(4, Some(10), t_fb);
            }
            if let Some(t) = t_loop {
                THIN_SPLIT[8].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if fast {
                list.keep_drain(&mut hold_keep);
            } else {
                for resource in hold_keep.drain(..) {
                    list.keep(&resource);
                }
            }
            self.hold_keep = hold_keep;
            self.words_scratch = words_scratch;
            self.listed_scratch = listed_scratch;
            let captured = if constants.is_empty() { Default::default() } else { list.constant_fill_point() };
            if split {
                probe_fresh_reuse(key, !constants.is_empty());
            }
            self.fresh_tables.insert(key, FreshTable { first, epoch: 0, ready: Vec::new(), constants, captured });
            if let Some(t) = t_make {
                THIN_SPLIT[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                THIN_SPLIT[5].fetch_add(1, Ordering::Relaxed);
            }
            made.push((slot, first * 32));
        }
        post_profile.flush();
        made
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || TRACED.fetch_add(1, Ordering::Relaxed) < 64;
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < 256 {
            frame.push(line);
        }
    }

    /// What a watched draw writes and reads (`VICTORY_FRAME_LOG_SHADERS`):
    /// its targets, then (diagnostics builds) each resource its shaders read.
    fn watch_text(&self, compute: bool) -> Vec<String> {
        let mut out = Vec::new();
        #[cfg(feature = "diagnostics")]
        let target = |t: usize| {
            crate::resource::host_made(t as This).map_or_else(
                || format!("{t:#x} (none)"),
                |r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} of {t:#x}", d.Width, d.Height, d.Format.0)
                },
            )
        };
        #[cfg(not(feature = "diagnostics"))]
        let target = |t: usize| format!("{t:#x}");
        if !compute {
            out.extend(self.targets.iter().enumerate().map(|(i, &t)| format!("target {i}: {}", target(t))));
            if self.depth != 0 {
                out.push(format!("depth: {}", target(self.depth)));
            }
        }
        #[cfg(feature = "diagnostics")]
        out.extend(self.reads(compute));
        out
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = self.host() else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (_, Some(Root::View(address))) => format!("root view {address:#x}"),
                    (_, Some(Root::Constants(c))) => format!("root constants {:08x?}", &c[..c.len().min(8)]),
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    fn mod_draw(&self, args: [u32; 5], indexed: bool) -> crate::mods::Draw {
        use crate::mods::{Draw, Key};
        if !crate::mods::enabled()
            || args[0] < 3
            || args[1] == 0
            || self.depth == 0
            || self.host_targets.as_ref()
                .and_then(|(targets, _)| targets.first())
                .is_none_or(|&(target, _)| target == 0)
        {
            return Draw::Normal;
        }
        let Some(p) = self.host() else { return Draw::Normal };
        let Some(mods) = &p.mods else { return Draw::Normal };
        if self.is_bake_draw(p) || (!indexed && p.slots == 0) {
            return Draw::Normal;
        }
        let index = indexed.then_some((self.index.address, self.index.format));
        let vertices = self.vertex.iter().enumerate().filter_map(|(slot, view)| {
            (p.slots & (1 << slot) != 0).then_some((slot as u32, view.address, view.stride))
        });
        crate::mods::record(Key::draw(mods.key, self.topology, args, index, vertices))
    }

    fn mod_highlight(&self, list: &HostList, draw: impl FnOnce()) {
        let Some(p) = self.host() else { return };
        let Some(highlight) = p.mods.as_ref().and_then(|mods| mods.highlight(p)) else { return };
        list.bind_pipeline("Mods highlight", highlight, &p.root);
        // SAFETY: same root signature, vertex inputs and targets as the title draw.
        unsafe { list.list.SetPipelineState(highlight) };
        draw();
        // Restore the real PSO to match the cached binding.
        unsafe { list.list.SetPipelineState(&p.pso) };
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        list.events.count(crate::pass_events::Count::Draws, 1);
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        self.wait_if_bake();
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, vertices == 3 && instances == 1);
        }
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if ran {
            let mods = self.mod_draw([vertices, instances, first, 0, first_instance], false);
            if mods == crate::mods::Draw::Hidden {
                return;
            }
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            let _pix = crate::pix::ScopedListEvent::begin(
                &list.list,
                crate::pix::COLOR_GRAPHICS,
                || self.pix_label(&format!("Draw {count}x{instances}")),
            );
            list.set_aftermath_marker(|| self.pix_label(&format!("Draw {count}x{instances}")));
            let frontend = if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            let issue = || {
                // SAFETY: an open list with everything set.
                unsafe { list.list.DrawInstanced(count, instances, from, first_instance) };
            };
            issue();
            if mods == crate::mods::Draw::Highlight {
                self.mod_highlight(list, issue);
            }
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            drop(_pix);
            self.drew(self.host());
            DRAWN.fetch_add(1, Ordering::Relaxed);
            self.record_graph("draw", "direct", "executed", None);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            self.record_graph(
                "draw",
                "direct",
                if self.host().is_none() { "refused" } else { "dropped" },
                Some(if self.host().is_none() { "no_host_pipeline" } else { "draw_prepare_failed" }),
            );
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }

    /// With frame generation (`crate::streamline`), before a draw into one
    /// colour target without depth: if the target is one the title presents,
    /// the draw is told there, where the colour without the interface is
    /// copied in front of the title's interface composite. `triangle`: one
    /// triangle, one instance (the composite's shape). Only copies and
    /// barriers are recorded; the target is moved back to a render target by
    /// the draw's own preparation.
    fn before_shown_target(&self, list: &HostList, triangle: bool) {
        if self.depth != 0 {
            return;
        }
        let &[target] = self.targets.as_slice() else {
            return;
        };
        let Some(p) = self.host() else {
            return;
        };
        if p.compute || p.mesh {
            return;
        }
        crate::streamline::before_target_draw(list, target as This, p, triangle);
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        self.host().is_some_and(|p| p.rects)
    }

    /// With a patched output (`patched_output`: 1440p or 1080p, set by the
    /// runner when it patches the image for it): the frontend's last triangle
    /// is drawn in output pixels, but some screens project it against the
    /// legacy 3840x2160 canvas; for that draw the viewport is the canvas, so
    /// that the projection lands on the output-sized target. The scissor and
    /// target stay the output's size. From DexNom's fork
    /// (`State::native_frontend_viewport`, GPL-3.0-or-later), there for 1440p.
    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        static OUTPUT: std::sync::OnceLock<Option<(f32, f32)>> = std::sync::OnceLock::new();
        let one = |var: &str| std::env::var(var).as_deref() == Ok("1");
        let &Some((width, height)) =
            OUTPUT.get_or_init(|| patched_output(one("VICTORY_NATIVE_1440P"), one("VICTORY_OUTPUT_1080P")))
        else {
            return None;
        };
        if self.depth != 0 {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, width, height) {
            return None;
        }
        let pipeline = self.host()?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix
            .as_chunks::<4>()
            .0
            .iter()
            .zip(legacy_projection)
            .all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the {}p target", height as u32));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&mut self, list: &HostList, count: u32, first: u32) -> bool {
        let t_host = thin_split_on().then(std::time::Instant::now);
        let Some(p) = self.host() else {
            if let Some(t) = t_host {
                BIND_SPLIT[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            return false;
        };
        if let Some(t) = t_host {
            BIND_SPLIT[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, rects * 3 * stride).is_none()
            {
                once!(slot, "rectangle vertices outside their buffer");
                return false;
            }
            let Some((gpu, to)) = list.scratch(rects * 6 * stride) else {
                return false;
            };
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from, n * 3 * stride, move || {
                // The vertices are read through the kernel, at submission; in
                // place only if that fails, with no change of mapping under
                // the read (see `crate::watch::title_memory_reading`): while
                // the world streams a change is under way most of the time,
                // and this is the thread that submits.
                let mut read = vec![0u8; n * 3 * stride];
                let held = (!crate::host::read_into(from as *const u8, &mut read)).then(crate::watch::title_memory_reading);
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded) and the scratch memory is the list's.
                let (src, dst) = unsafe {
                    (
                        if held.is_some() { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) } else { &read[..] },
                        std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride),
                    )
                };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: (rects * 6 * stride as u64) as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
            if bind_fast() {
                self.bound_ia.invalidate_vb(slot as usize);
            }
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        list.events.count(crate::pass_events::Count::Draws, 1);
        self.window = None;
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        self.wait_if_bake();
        if crate::streamline::hudless_wanted() {
            self.before_shown_target(list, false);
        }
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {
            let mods = self.mod_draw([indices, instances, first, base as u32, first_instance], true);
            if mods == crate::mods::Draw::Hidden {
                return;
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                self.op_text(
                    format!("indexed {indices}x{instances} from {first} base {base} instance {first_instance}"),
                    false,
                )
            });
            let _pix = crate::pix::ScopedListEvent::begin(
                &list.list,
                crate::pix::COLOR_GRAPHICS,
                || self.pix_label(&format!("DrawIdx {indices}x{instances}")),
            );
            list.set_aftermath_marker(|| self.pix_label(&format!("DrawIdx {indices}x{instances}")));
            #[cfg(feature = "diagnostics")]
            if let Some(p) = self.host() {
                crate::capture::probe_after(list, true, p.stages.iter().map(|s| s.shader.hash.as_str()));
            }
            let issue = || {
                // SAFETY: an open list with everything set.
                unsafe { list.list.DrawIndexedInstanced(indices, instances, first, base, first_instance) };
            };
            issue();
            if mods == crate::mods::Draw::Highlight {
                self.mod_highlight(list, issue);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(p) = self.host() {
                crate::capture::probe_after(list, false, p.stages.iter().map(|s| s.shader.hash.as_str()));
            }
            drop(_pix);
            self.drew(self.host());
            DRAWN.fetch_add(1, Ordering::Relaxed);
            self.record_graph("draw_indexed", "direct", "executed", None);
        }
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            self.record_graph(
                "draw_indexed",
                "direct",
                if self.host().is_none() { "refused" } else { "dropped" },
                Some(if self.host().is_none() { "no_host_pipeline" } else { "draw_indexed_prepare_failed" }),
            );
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}

impl State {
    /// Shaders that can write buffers were recorded: arguments may be others
    /// from here on.
    fn buffers_written(&mut self) {
        match &mut self.batch {
            Some(batch) if batches() == 2 => batch.wrote = true,
            batch => *batch = None,
        }
    }

    /// A draw with the pipeline `p` was recorded (as [`State::buffers_written`]
    /// if its shaders can store to buffers).
    fn drew(&mut self, p: Option<&HostPipeline>) {
        if p.is_none_or(|p| p.stages.iter().any(|stage| stage.translated().stores)) {
            self.batch = None;
        }
    }

    /// A buffer was copied to: what was clamped of it ahead is clamped anew.
    pub(crate) fn copied(&mut self) {
        self.window = None;
        self.batch = None;
    }

    /// The title waits for earlier work (a barrier or a pipeline sync).
    pub(crate) fn synced(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.wrote) {
            self.batch = None;
        }
    }

    /// Where the clamped record of `kind` at `arguments` of the copy `args`
    /// is, from the open batch or a new one ([`batches`]). `None` if it
    /// cannot be clamped in one.
    fn batched(
        &mut self,
        list: &HostList,
        args: &std::sync::Arc<crate::shadow::Shadow>,
        arguments: u64,
        kind: u32,
    ) -> Option<(ID3D12Resource, u64, u32, bool)> {
        const SLOT: u32 = crate::indirect::batch::SLOT;
        const BATCH_USE: usize = usize::MAX - 0x78;
        const DISPATCH: u32 = 2;
        // Another host list, or this one after its reset ([`windows`]).
        if list.first_use(BATCH_USE) {
            self.batch = None;
        }
        // A draw after dispatches waits for them.
        if kind != DISPATCH {
            self.synced();
        }
        let (id, offset) = (args.id(), args.offset(arguments));
        if let Some(b) = &mut self.batch
            && let Some(at) = b.table.place(id, offset, kind)
        {
            return Some((b.scratch.clone(), at, SLOT, false));
        }
        self.batch = None;
        // What is held back runs before the new batch's pass.
        unsettle_indirect(list);
        let (mut table, scratch) = crate::indirect::open_batch(list, (id, &args.buffer), &argument_copies(args))?;
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
        self.host_root_cache.clear_domain(true);
        if bind_fast() {
            self.bound_roots[1].clear();
        }
        let at = table.place(id, offset, kind)?;
        self.batch = Some(Batch { table, scratch: scratch.clone(), wrote: false });
        Some((scratch, at, SLOT, true))
    }

    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        (kind, stride, max): (u32, u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        #[cfg(feature = "diagnostics")]
        if crate::pipeline::is_skipped(self.pipeline as This) {
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        }
        if crate::pipeline::is_builder(self.pipeline as This) && !crate::pipeline::builder_runs() {
            self.record_graph(
                if kind == 2 { "indirect_dispatch" } else if kind == 10 { "indirect_mesh" } else { "indirect_draw" },
                if kind == 2 { "compute" } else { "direct" },
                "dropped",
                Some("bvh_builder_off"),
            );
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        let graph_op = match kind {
            DISPATCH => "indirect_dispatch",
            MESH => "indirect_mesh",
            INDEXED => "indirect_indexed",
            _ => "indirect_draw",
        };
        let graph_queue = if kind == DISPATCH { "compute" } else { "direct" };
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        if indirect_bake_wait(kind, mesh_test()) {
            self.wait_if_bake();
        }
        let Some(p) = self.host() else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            self.record_graph(graph_op, graph_queue, "refused", Some("no_host_pipeline"));
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("indirect rectangles without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let len = u64::from(stride) * u64::from(max.max(1));
        let Some(args) = crate::shadow::find_any(arguments, len) else {
            why("arguments outside title buffers");
            return false;
        };
        #[cfg(feature = "diagnostics")]
        if kind == DISPATCH {
            dispatch_log::note(p, || dispatch_log::indirect(arguments, len));
        }
        let counter = match count {
            Some(at) => match crate::shadow::find_any(at, 4) {
                Some(s) => Some((s, at)),
                None => {
                    why("count outside title buffers");
                    return false;
                }
            },
            None => None,
        };
        let Some(signature) = matches!(kind, DRAW | INDEXED | DISPATCH | MESH)
            .then(|| host_signature(kind, stride))
            .flatten()
        else {
            why("no host signature");
            return false;
        };
        if kind == MESH && (mesh_test() == 1 || !mesh_kept(self.pipeline)) {
            why("mesh draws are switched off (VICTORY_MESH_TEST=skip)");
            return false;
        }
        // A dispatch that may ask for more groups in x than the host runs,
        // by a program that takes the number of its first group: clamped
        // alone into parts (`crate::indirect::bound_split`), not in a batch.
        let mut parts = if kind == DISPATCH && max == 1 && count.is_none() {
            group_base(p)
                .filter(|_| crate::indirect::parts_ready())
                .and_then(|base| Some((base, host_signature(DISPATCH, crate::indirect::PART_BYTES as u32)?)))
        } else {
            None
        };
        // One record without a count: clamped in a batch (`batches`).
        let batch = if parts.is_none() && batches() > 0 && max == 1 && count.is_none() {
            args.refresh(list, arguments, len);
            self.batched(list, &args, arguments, kind)
        } else {
            None
        };
        if batch.is_some() {
            self.window = None;
        }
        // A window of records clamped in one pass (`windows`): for single
        // records without a count buffer, drawn by shaders that store to no
        // buffer. Anything else ends the window: it uses the scratch buffer
        // or may write the arguments.
        const WINDOW_USE: usize = usize::MAX - 0x77;
        let offset = args.offset(arguments);
        let windowed = windows()
            && kind != DISPATCH
            && max == 1
            && count.is_none()
            && !p.stages.iter().any(|stage| stage.translated().stores);
        // Another host list (a new one after a cut, or this one after its
        // reset) has another scratch buffer, or this one's with old bytes.
        if !windowed || list.first_use(WINDOW_USE) {
            self.window = None;
        }
        let same = |w: &Window| w.copy == args.id() && w.kind == kind && w.stride == stride;
        let hit = self
            .window
            .as_ref()
            .filter(|w| same(w) && offset >= w.base)
            .filter(|w| (offset - w.base) % u64::from(w.step) == 0 && (offset - w.base) / u64::from(w.step) < u64::from(w.records))
            .map(|w| (w.scratch.clone(), offset - w.base, w.step, false));
        // The scratch buffer, the record's offset there, the step to the
        // next record there, and whether a clamp pass was recorded for it.
        let (bounded, at, step, clamped) = match batch.or(hit) {
            Some(hit) => hit,
            None => {
                // A record a short step after the last window's last one
                // (the same step as that window's, if it had one): the
                // title walks the buffer, so the ones that step apart
                // after it are clamped with it.
                let (step, records) = match &self.window {
                    Some(w) if windowed && same(w) => {
                        let last = w.base + u64::from(w.records - 1) * u64::from(w.step);
                        let step = offset.saturating_sub(last);
                        let walks = step >= u64::from(stride)
                            && step <= 256
                            && step % 4 == 0
                            && (w.records == 1 || step == u64::from(w.step));
                        if walks {
                            let fit = (args.left(arguments) / step).min(WINDOW_MOST) as u32;
                            (step as u32, (if w.records == 1 { 16 } else { w.records * 2 }).min(fit).max(1))
                        } else {
                            (stride, max)
                        }
                    }
                    _ => (stride, max),
                };
                args.refresh(list, arguments, len.max(u64::from(step) * u64::from(records)));
                if let Some((s, at)) = &counter {
                    s.refresh(list, *at, 4);
                }
                // Bounded first: the clamp binds a compute pipeline of its
                // own and copies clamped active records into a scratch
                // buffer at offset 0. What is held back runs before it.
                unsettle_indirect(list);
                let count_arg = counter.as_ref().map(|(s, at)| (&s.buffer, s.offset(*at)));
                // More than the record asked for: a window clamped ahead,
                // whose unfilled slots must not spend the list's budget.
                let bounded = if parts.is_some() {
                    let (bounded, split) =
                        crate::indirect::bound_split(list, (&args.buffer, offset), (kind, step, records)).unzip();
                    if split != Some(true) {
                        parts = None;
                    }
                    bounded
                } else if windowed && records > 1 {
                    crate::indirect::bound_ahead(list, (&args.buffer, offset), (kind, step, records))
                } else {
                    crate::indirect::bound(list, (&args.buffer, offset), count_arg, (kind, step, records))
                };
                let Some(bounded) = bounded else {
                    self.window = None;
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
                self.host_root_cache.clear_domain(true);
                if bind_fast() {
                    self.bound_roots[1].clear();
                }
                self.window = windowed.then(|| Window {
                    copy: args.id(),
                    kind,
                    stride,
                    step,
                    base: offset,
                    records,
                    scratch: bounded.clone(),
                });
                (bounded, 0, step, true)
            }
        };
        // Joined to the run before it, or weighed for the frame line
        // (`crate::indirect::merge`).
        use crate::indirect::merge;
        let call = merge::Call {
            calls: list.title_calls(),
            rebinds: self.rebinds(),
            kind,
            pipeline: p.pso.as_raw() as usize,
            single: max == 1 && count.is_none(),
            alone: parts.is_some()
                || crate::pipeline::is_builder(self.pipeline as This)
                || kind == MESH && mesh_test() == 2,
            clamped,
            epoch: list.epoch(),
            buffer: bounded.as_raw() as usize,
            at,
            step,
        };
        let joining = merge::on();
        let verdict;
        let joined = {
            let mut run = list.indirect_run();
            verdict = merge::verdict(run.as_ref().map(|(r, _)| r), &call);
            let joined = verdict == merge::Verdict::Joins
                && joining
                && match run.as_mut() {
                    Some((r, Some(held))) => match host_signature(kind, r.step) {
                        Some(signature) => {
                            held.signature = signature;
                            r.join(&call, call.epoch);
                            true
                        }
                        None => false,
                    },
                    _ => false,
                };
            if !joined {
                list.record_held(&mut run);
                if let Some((r, _)) = run.as_mut() {
                    r.settled = false;
                }
            }
            joined
        };
        merge::count(verdict, joined);
        if !joined {
            let ran = match kind {
                DRAW | INDEXED => self.prepare(list, kind == INDEXED),
                MESH => self.prepare_for(list, false, true),
                DISPATCH => self.bind_dispatch(list, p),
                _ => false,
            };
            if !ran {
                why("prepare failed");
                self.record_graph(graph_op, graph_queue, "dropped", Some("indirect_prepare_failed"));
                return false;
            }
            #[cfg(feature = "diagnostics")]
            list.note_op(|| {
                self.op_text(format!("indirect kind {kind} max {max} at {arguments:#x}"), kind == DISPATCH)
            });
            let epoch = list.epoch();
            if joining && call.single && !call.alone {
                // Held back for the next ones to join.
                *list.indirect_run() = Some((
                    merge::Run::of(&call, epoch),
                    Some(merge::Held { signature: signature.clone(), buffer: bounded.clone() }),
                ));
                list.hold_indirect();
            } else {
                if kind == MESH {
                    self.mesh_scissor(list, true);
                }
                let _pix = crate::pix::ScopedListEvent::begin(
                    &list.list,
                    crate::pix::COLOR_INDIRECT,
                    || self.pix_label(&format!("Indirect({graph_op}) max={max}")),
                );
                list.set_aftermath_marker(|| self.pix_label(&format!("Indirect({graph_op}) max={max}")));
                // SAFETY: an open list with everything set; the scratch buffer and
                // host copies are kept alive by the list, and the signature is cached.
                unsafe {
                    match &parts {
                        Some(((param, dword), part_sig)) => {
                            let split = crate::indirect::split();
                            crate::indirect::execute_parts(&list.list, part_sig, &bounded, (*param, *dword), split);
                            if bind_fast() {
                                self.bound_roots[1].invalidate_param(*param);
                            }
                        }
                        None => list.list.ExecuteIndirect(
                            &signature,
                            max,
                            &bounded,
                            at,
                            counter.as_ref().map(|(s, _)| &s.buffer),
                            counter.as_ref().map_or(0, |(s, at)| s.offset(*at)),
                        ),
                    }
                };
                // A command signature can write root arguments.
                self.host_root_cache.clear();
                drop(_pix);
                if kind == MESH {
                    self.mesh_scissor(list, false);
                }
                let mut run = list.indirect_run();
                match run.as_mut() {
                    Some((r, _)) if verdict == merge::Verdict::Joins => r.join(&call, epoch),
                    _ => *run = Some((merge::Run::of(&call, epoch), None)),
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        list.ran_indirect(p.pso.as_raw() as usize, &p.name, kind, max, &self.user);
        self.record_graph(graph_op, graph_queue, "executed", None);
        if kind == DISPATCH {
            self.buffers_written();
        } else {
            self.drew(Some(p));
        }
        // The scratch buffer stays readable as arguments: the next draw of
        // the window reads it with no barrier, and the next clamp moves it
        // back (`crate::indirect`).
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
            // (The reflections' resolve/miss is dispatched indirectly.)
            if !joined && p.stages.first().and_then(|s| s.shader.ambient).is_some() {
                if crate::ambient::on() {
                    unsettle_indirect(list);
                }
                self.after_dispatch(list, p);
            }
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}

/// Before something is recorded into `list` for an indirect execution (a
/// clamp pass or ambient stand-in): flushes any held-back execution so it
/// runs first, and marks the run unsettled so the next call binds anew
/// ([`crate::indirect::merge`]).
fn unsettle_indirect(list: &HostList) {
    list.flush_indirect();
    if let Some((run, _)) = list.indirect_run().as_mut() {
        run.settled = false;
    }
}

/// `DispatchX`: the counts are threads (the console's dispatch initiator bit
/// "use thread dimensions"; DexNom/VIctory bc3cd4b0). Taken for groups, a
/// rehydration stage of the structure builder ran up to 64 times its threads
/// and stored over the structures after its own (runs light-1 to light-9).
const THREAD_DIMENSIONS: u32 = 0x20;

/// `VICTORY_LOG_DISPATCH=<hash>[,<hash>...]` (diagnostics builds; off when unset): logs distinct
/// direct or indirect dispatches of the named compute shaders.
#[cfg(feature = "diagnostics")]
mod dispatch_log {
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};

    pub(super) fn named(list: &str, hash: &str) -> bool {
        !hash.is_empty() && list.split(',').any(|h| h.trim().eq_ignore_ascii_case(hash))
    }

    pub(super) fn direct(groups: [u32; 3], threads: Option<[u32; 3]>) -> String {
        let [x, y, z] = groups;
        match threads {
            Some([a, b, c]) => format!("dispatch groups {x}x{y}x{z} threads {a}x{b}x{c}"),
            None => format!("dispatch groups {x}x{y}x{z}"),
        }
    }

    pub(super) fn indirect(at: u64, len: u64) -> String {
        let mut bytes = [0u8; 12];
        if len < 12 {
            return format!("dispatch indirect at {at:#x}: a record of {len} bytes, not read");
        }
        if !crate::host::read_into(at as *const u8, &mut bytes) {
            return format!("dispatch indirect at {at:#x}: not readable");
        }
        let w = |i: usize| u32::from_le_bytes([bytes[4 * i], bytes[4 * i + 1], bytes[4 * i + 2], bytes[4 * i + 3]]);
        format!("dispatch indirect at {at:#x} groups {}x{}x{} (title memory when recorded)", w(0), w(1), w(2))
    }

    pub(super) fn note(p: &super::HostPipeline, line: impl FnOnce() -> String) {
        static LIST: OnceLock<String> = OnceLock::new();
        static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
        let list = LIST.get_or_init(|| std::env::var("VICTORY_LOG_DISPATCH").unwrap_or_default());
        let Some(hash) = p.stages.first().map(|s| s.shader.hash.as_str()).filter(|h| named(list, h)) else {
            return;
        };
        let line = line();
        let new = SEEN
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashSet::new)
            .insert(format!("{hash} {line}"));
        if new {
            tracing::info!(frame = crate::frame::current(), hash, "{line}");
        }
    }
}

/// `VICTORY_THREAD_DIMENSIONS=0`: such counts are taken for groups, as before.
fn thread_dimensions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THREAD_DIMENSIONS").is_none_or(|v| v != "0"))
}

/// The groups of `size` threads that hold `threads`.
fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|i| threads[i].div_ceil(size[i]))
}

/// Where a compute pipeline's program takes the number of its first thread
/// group (`victory_shader::emit::USER_GROUP_BASE`), while the host runs
/// dispatches in parts (`crate::indirect::splits`): the root parameter and
/// the dword in it. `None` with the switch off.
fn group_base(p: &HostPipeline) -> Option<(u32, u32)> {
    if !crate::indirect::splits() {
        return None;
    }
    compute_word(p, victory_shader::emit::USER_GROUP_BASE)
}

/// Where a compute pipeline's user data has a word the host computes: the
/// root parameter and the dword in it.
fn compute_word(p: &HostPipeline, kind: u32) -> Option<(u32, u32)> {
    let stage = p.stages.first().filter(|_| p.compute)?;
    let (param, _) = stage.user_data?;
    let word = stage.translated().host.user_data.iter().find(|u| u.root == RootType::Other(kind))?;
    Some((param, word.index))
}

#[cfg(test)]
mod thread_tests {
    use super::*;

    #[test]
    fn threads_are_counted_in_the_programs_groups() {
        assert_eq!(dispatch_groups([8847, 1, 1], [64, 1, 1]), [139, 1, 1]);
        assert_eq!(dispatch_groups([74, 1, 1], [64, 1, 1]), [2, 1, 1]);
        assert_eq!(dispatch_groups([32, 1, 1], [32, 1, 1]), [1, 1, 1]);
        assert_eq!(dispatch_groups([0, 12, 9], [64, 4, 4]), [0, 3, 3]);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_named_dispatch_logs_its_groups_and_threads() {
        use super::dispatch_log::{direct, indirect, named};
        assert!(named("b538852f58c99307, 3c689ab2500fde4d", "3C689AB2500FDE4D"));
        assert!(!named("b538852f58c99307", "b538852f58c9930"));
        assert!(!named("", ""));
        let groups = dispatch_groups([160, 90, 1], [8, 8, 1]);
        assert_eq!(direct(groups, Some([160, 90, 1])), "dispatch groups 20x12x1 threads 160x90x1");
        assert_eq!(direct([20, 11, 1], None), "dispatch groups 20x11x1");
        let record: [u32; 4] = [20, 12, 1, 0xDEAD];
        let at = record.as_ptr() as u64;
        assert_eq!(indirect(at, 16), format!("dispatch indirect at {at:#x} groups 20x12x1 (title memory when recorded)"));
        assert_eq!(indirect(at, 8), format!("dispatch indirect at {at:#x}: a record of 8 bytes, not read"));
        assert_eq!(indirect(0x10, 12), "dispatch indirect at 0x10: not readable");
    }
}

/// The host command signature for one argument of `kind` with records
/// `stride` bytes apart (no root arguments, so no root signature), made
/// once.
fn host_signature(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature refused");
        return None;
    }
    let signature = signature?;
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// Gets what a shader reads or writes through a view ready: buffer data
/// copied, textures moved to the state they need.
pub(crate) fn view_kind(view: &View) -> Option<ResourceType> {
    match view {
        View::Shader(..) | View::Placed(false, ..) => Some(ResourceType::Srv),
        View::Unordered(..) | View::Placed(true, ..) => Some(ResourceType::Uav),
        _ => None,
    }
}

/// The host state a depth view needs of its texture: the read state if the
/// view writes no plane the format has (the title's read-only flags), else
/// the write state.
/// shortcut: whole textures have one state, so a view that writes one of
/// two planes counts as writing.
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// A few things, up to `N` of them without memory of the heap: what a draw's
/// tables are gone through with, some six lists a stage.
pub(crate) struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

type FreshConstant = (usize, usize, u64);

/// The single captured CBV range can stay in the table entry. When there are
/// several, keep every range and producer serial in descriptor order.
enum FreshConstants {
    Empty,
    One(FreshConstant),
    Many(Vec<FreshConstant>),
}

impl FreshConstants {
    fn new(inline: bool) -> Self {
        if inline { Self::Empty } else { Self::Many(Vec::new()) }
    }

    fn push(&mut self, range: FreshConstant) {
        match self {
            Self::Empty => *self = Self::One(range),
            Self::One(first) => *self = Self::Many(vec![*first, range]),
            Self::Many(ranges) => ranges.push(range),
        }
    }
}

impl std::ops::Deref for FreshConstants {
    type Target = [FreshConstant];

    fn deref(&self) -> &[FreshConstant] {
        match self {
            Self::Empty => &[],
            Self::One(range) => std::slice::from_ref(range),
            Self::Many(ranges) => ranges,
        }
    }
}

/// A table made afresh in dynamic slots, in a list ([`State::tables`]).
struct FreshTable {
    first: u32,
    /// Guest source ranges of aligned, list-local CBV snapshots.
    constants: FreshConstants,
    captured: crate::host::ConstantFillPoint,
    /// The list's epoch ([`HostList::epoch`]) at which all its entries that
    /// these readers (a stage's list of what it reads, whether it stores, the
    /// tested depth target) read were brought up to date, and whether that read the
    /// tested depth target.
    epoch: u64,
    ready: Vec<((usize, usize, bool, usize), bool)>,
}

/// Whether a list cut at a wait for a memory value makes all its descriptor
/// tables again in the part after the cut ([`State::replay`]) instead of
/// taking those made before it (`VICTORY_CUT_TABLES=1`; off: only tables with
/// constant buffers are remade). The dynamic slots of the old tables stay the
/// list's until it is done, as before.
fn cut_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CUT_TABLES").is_some_and(|v| v == "1"))
}

/// Lists cut and replayed since the start, and the tables made before a
/// cut that [`cut_tables`] let go there.
static CUT_TABLES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl State {
    /// At a cut ([`State::replay`]): with `again` ([`cut_tables`]) all tables
    /// made so far are not taken again. Their dynamic slots stay the list's
    /// until it is done, as before: the parts before the cut read them.
    fn tables_at_cut(&mut self, again: bool) {
        let cuts = CUT_TABLES[0].fetch_add(1, Ordering::Relaxed) + 1;
        if !again {
            return;
        }
        let let_go = CUT_TABLES[1].fetch_add(self.fresh_tables.len() as u64, Ordering::Relaxed)
            + self.fresh_tables.len() as u64;
        self.fresh_tables.clear();
        self.fresh_fast_ready.clear();
        if cuts == 1 || cuts.is_multiple_of(10_000) {
            tracing::info!(
                cuts,
                let_go,
                "lists cut and replayed, tables made before a cut made again after it (VICTORY_CUT_TABLES=1), since the start"
            );
        }
    }
}

/// Whether a table a list reads again, with nothing changed in the list
/// since, is left as it is (`VICTORY_READY_ONCE=0`: every entry is gone
/// through again at every draw).
fn ready_once() -> bool {
    crate::toggled!("VICTORY_READY_ONCE")
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

/// [`readable`] of a table entry `u` of the shader, through [`as_entry`] in
/// diagnostics builds. It is declared as before either way.
fn readable_entry(list: &HostList, u: &UsedResource, view: &View) -> Option<usize> {
    readable_entry_with_alias(list, u, view, false)
}

fn readable_entry_with_alias(list: &HostList, u: &UsedResource, view: &View, known_unaliased: bool) -> Option<usize> {
    #[cfg(feature = "diagnostics")]
    return as_entry(u, || readable_with_alias(list, u.kind, view, known_unaliased));
    #[cfg(not(feature = "diagnostics"))]
    readable_with_alias(list, u.kind, view, known_unaliased)
}

fn readable_entry_buffer(
    list: &HostList,
    u: &UsedResource,
    buf: &(std::sync::Arc<crate::shadow::Shadow>, u64, u64),
    post_fast: bool,
) -> Option<usize> {
    #[cfg(feature = "diagnostics")]
    return as_entry(u, || readable_buffer(list, u.kind, buf, post_fast));
    #[cfg(not(feature = "diagnostics"))]
    readable_buffer(list, u.kind, buf, post_fast)
}

fn readable_buffer(
    list: &HostList,
    kind: ResourceType,
    &(ref shadow, address, len): &(std::sync::Arc<crate::shadow::Shadow>, u64, u64),
    post_fast: bool,
) -> Option<usize> {
    // Keep the separate refresh before wide-write diagnostics. In normal
    // builds the combined helper preserves refresh/write step order.
    let combine = (post_fast || crate::host::thin_fast())
        && !cfg!(feature = "diagnostics")
        && kind == ResourceType::Uav;
    if !combine {
        shadow.refresh(list, address, len);
    }
    #[cfg(feature = "diagnostics")]
    if kind == ResourceType::Srv {
        crate::capture::probe_buffer(list, &shadow.buffer, shadow.gpu(address) - shadow.buffer_gpu(), address, len);
    }
    if kind == ResourceType::Uav {
        if STORES.get() || !write_skip() {
            #[cfg(feature = "diagnostics")]
            crate::host::wide_write(address, len, 0);
            if combine {
                shadow.refresh_and_gpu_writes(list, address, len);
            } else {
                shadow.gpu_writes(list, address, len);
            }
        } else {
            if combine {
                shadow.refresh(list, address, len);
            }
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
            }
        }
    }
    (kind == ResourceType::Srv).then_some(0)
}

/// Runs `declare`, whose declarations of ranges written are noted as through
/// an entry with no store (the no-store rule's shadow count, `host::no_store`) when `u`
/// is an unordered access entry no store or atomic of the pipeline's stages
/// reaches ([`crate::host::no_store::no_store_entry`], over [`Stages`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn as_entry<R>(u: &UsedResource, declare: impl FnOnce() -> R) -> R {
    let no_store = u.kind == ResourceType::Uav
        && !u.written
        && STAGES.with_borrow(|stages| {
            let lists: Vec<&[UsedResource]> = stages.iter().filter_map(|s| s.translated()).map(|t| t.used.as_slice()).collect();
            crate::host::no_store::no_store_entry(u, &lists)
        });
    if no_store { crate::host::no_store::through(declare) } else { declare() }
}

#[cfg(feature = "diagnostics")]
thread_local! {
    /// While the stages of a pipeline with an unordered access entry its
    /// program does not write are bound ([`Stages`]): their shaders.
    static STAGES: std::cell::RefCell<Vec<std::sync::Arc<crate::pipeline::Shader>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The stages of a pipeline being bound, for [`as_entry`]: set only when one
/// of them has an unordered access entry its program does not write (else
/// nothing is looked up); cleared when dropped.
#[cfg(feature = "diagnostics")]
struct Stages;

#[cfg(feature = "diagnostics")]
impl Stages {
    fn set(p: &HostPipeline) -> Option<Stages> {
        let any = p.stages.iter().any(|s| s.translated().used.iter().any(|u| u.kind == ResourceType::Uav && !u.written));
        any.then(|| {
            STAGES.set(p.stages.iter().map(|s| s.shader.clone()).collect());
            Stages
        })
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Stages {
    fn drop(&mut self) {
        STAGES.take();
    }
}

/// Returns `Some` if a second call for the same view and kind would record
/// nothing new while the list's `reads_epoch` stands: `Some(0)` for a buffer
/// SRV; `Some(resource)` for a non-aliased, non-twinned texture SRV that has
/// a host copy and is not the draw's tested depth target.
fn readable(list: &HostList, kind: ResourceType, view: &View) -> Option<usize> {
    readable_with_alias(list, kind, view, false)
}

/// Fast path for cached `View::Placed(..)` texture SRVs from `ListViews`,
/// avoiding `PLACED_TEXTURES`, `TARGETS_AT`, and duplicate `host_copy` lookups.
fn readable_srv_texture(list: &HostList, resource: usize, first: u32, known_unaliased: bool) -> Option<usize> {
    let mut upload_failed = false;
    let (aliased, any_alias) = if known_unaliased {
        (false, false)
    } else {
        let cast = crate::resource::read_cast(resource as This);
        if let Some(source) = cast {
            crate::ambient::probe::consumed(source as usize, resource);
            crate::list::ensure_state(list, source, SHADER_RESOURCE);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::AliasCast, 1);
            (true, true)
        } else if let Some(source) = crate::resource::alias_held(resource as This) {
            (crate::texture::alias(list, resource as This, source.get()), true)
        } else {
            (false, false)
        }
    };
    let copy = crate::resource::host_copy(resource as This);
    if !aliased
        && let Some(ref t) = copy
        && t.flags() & 0x7 == 0
    {
        let _ = crate::residency::take_staging_deferred();
        crate::texture::upload_from(list, resource as This, first);
        upload_failed = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
    }
    let twinned = list.twin_use(resource as This, false, false);
    let (tested, _) = TESTED_DEPTH.get();
    let state = if tested != 0 && tested == resource {
        TESTED_DEPTH.set((tested, true));
        DEPTH_READ | SHADER_RESOURCE
    } else {
        SHADER_RESOURCE
    };
    let steady = (!any_alias
        && !twinned
        && !upload_failed
        && state == SHADER_RESOURCE
        && copy.is_some())
    .then_some(resource);
    crate::list::ensure_state(list, resource as This, state);
    steady
}

fn readable_with_alias(list: &HostList, kind: ResourceType, view: &View, known_unaliased: bool) -> Option<usize> {
    const UNORDERED_ACCESS: u32 = 0x8;
    let mut steady = None;
    let placed = crate::descriptor::host::placed_texture(view);
    let first_placed = match (&placed, view) {
        (Some(_), View::Placed(_, resource, desc)) => Some(crate::resource::first_mip_for(resource, desc)),
        _ => None,
    };
    let view = placed.as_ref().map_or(view, |p| &p.view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    if let Some((shadow, address, len)) = crate::descriptor::host::buffer_copy(view) {
        shadow.refresh(list, address, len);
        #[cfg(feature = "diagnostics")]
        if kind == ResourceType::Srv {
            crate::capture::probe_buffer(list, &shadow.buffer, shadow.gpu(address) - shadow.buffer_gpu(), address, len);
        }
        steady = (kind == ResourceType::Srv).then_some(0);
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() || !write_skip() {
                #[cfg(feature = "diagnostics")]
                crate::host::wide_write(address, len, 0);
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            // Where every descriptor of the view shows that texture itself
            // (`crate::resource::read_cast`), it is read as it is: no copy.
            let (aliased, any_alias) = if known_unaliased {
                (false, false)
            } else {
                let cast = crate::resource::read_cast(*resource as This);
                if let Some(source) = cast {
                    crate::ambient::probe::consumed(source as usize, *resource);
                    crate::list::ensure_state(list, source, SHADER_RESOURCE);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::AliasCast, 1);
                    (true, true)
                } else if let Some(source) = crate::resource::alias_held(*resource as This) {
                    (crate::texture::alias(list, *resource as This, source.get()), true)
                } else {
                    (false, false)
                }
            };
            let mut upload_failed = false;
            let copy = crate::resource::host_copy(*resource as This);
            if !aliased
                && let Some(ref t) = copy
                && t.flags() & 0x7 == 0
            {
                // (A texture the title writes: no target, depth or unordered
                // access, `crate::texture::title_written`.)
                // Of a texture the title placed, the levels the view shows.
                let first = first_placed.unwrap_or_else(|| match (&placed, view) {
                    (Some(_), View::Shader(_, Some(desc))) => crate::resource::first_mip(desc),
                    _ => 0,
                });
                let _ = crate::residency::take_staging_deferred();
                crate::texture::upload_from(list, *resource as This, first);
                upload_failed = crate::residency::take_staging_deferred() || crate::residency::upload_refused();
            }
            // A depth texture shaders also write: what they wrote, first.
            let twinned = list.twin_use(*resource as This, false, false);
            // The depth target the draw only tests is read in both ways at
            // once: both read states, which its preparation asks for too.
            let (tested, _) = TESTED_DEPTH.get();
            let state = if tested != 0 && tested == *resource {
                TESTED_DEPTH.set((tested, true));
                DEPTH_READ | SHADER_RESOURCE
            } else {
                SHADER_RESOURCE
            };
            steady = (!any_alias
                && !twinned
                && !upload_failed
                && state == SHADER_RESOURCE
                && copy.is_some())
            .then_some(*resource);
            crate::list::ensure_state(list, *resource as This, state);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_uav(*resource as This);
            #[cfg(feature = "diagnostics")]
            if tracing::enabled!(tracing::Level::DEBUG)
                && let Some(t) = crate::resource::host_resource(*resource as This)
            {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                if d.Flags.0 & 7 == 0 {
                    tracing::debug!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            #[cfg(feature = "diagnostics")]
            crate::capture::note_uav(*resource as This);
            // Some compute-written textures are also read by the title CPU.
            list.texture_written(*resource as This);
            // Unordered access to a depth texture is its colour twin's.
            if !list.twin_use(*resource as This, true, true) {
                crate::list::ensure_state(list, *resource as This, UNORDERED_ACCESS);
            }
        }
        _ => {}
    }
    steady
}

/// The pixel shaders whose draws get their slots listed
/// ([`State::slots_text`]): `VICTORY_LIST_SLOTS`, hash prefixes separated
/// by commas. None by default.
#[cfg(feature = "diagnostics")]
fn list_slots() -> &'static [String] {
    static LIST: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        std::env::var("VICTORY_LIST_SLOTS")
            .unwrap_or_default()
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect()
    })
}

/// A fingerprint of the 4 KiB of title memory at `at` (FNV-1a, 64 bits; of
/// 4 KiB of zeros it is always the same value, which `slots.py` knows), or
/// "unreadable".
#[cfg(feature = "diagnostics")]
fn print_4k(at: u64) -> String {
    let mut bytes = [0u8; 4096];
    if at == 0 || !crate::host::read_into(at as *const u8, &mut bytes) {
        return "unreadable".into();
    }
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for b in bytes {
        hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The `bytes` of title memory at `at`: how many are mapped, and the
/// fingerprints of the first and the last 4 KiB (a texture's smallest
/// levels lie first, its largest last).
#[cfg(feature = "diagnostics")]
fn memory_state(at: u64, bytes: u64) -> String {
    let mapped = crate::texture::mapped_bytes(at as *const u8, bytes as usize);
    let last = at + bytes.saturating_sub(4096);
    format!("memory={at:#x} mapped={mapped}/{bytes} first4k={} last4k={}", print_4k(at), print_4k(last))
}

/// Title texture `this` for the frame listing: its size, whether it has a
/// host copy (not made here), its staging buffer's state, whether the host
/// copied into it, and its memory ([`memory_state`]).
#[cfg(feature = "diagnostics")]
fn texture_state(this: This) -> String {
    let Some((at, desc)) = crate::resource::texture_memory(this) else {
        return "not a texture".into();
    };
    // SAFETY: 56 bytes in the description's layout.
    let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
    let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
    let staged = match crate::texture::staged_state(this) {
        Some((uploaded, dirty)) => format!("staged=yes uploaded={uploaded} dirty={dirty}"),
        None => "staged=no".into(),
    };
    format!(
        "{}x{} f{} levels={} host_copy={} {staged} host_written={} title_fills={} {}",
        u64::from(words[4]) | u64::from(words[5]) << 32,
        words[6],
        words[8],
        words[7] >> 16,
        crate::resource::host_made(this).is_some(),
        crate::texture::host_wrote(this as usize),
        crate::resource::title_fills(this),
        memory_state(at as u64, bytes)
    )
}

/// A view of the title's heap for the frame listing: a texture with its
/// state ([`texture_state`]; a placed one that has no resource yet with
/// its memory alone), anything else in a few words.
#[cfg(feature = "diagnostics")]
fn view_state(view: Option<&View>) -> String {
    match view {
        None => "no view".into(),
        Some(View::Placed(false, r, d)) if r[0] != 1 => {
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            let state = match crate::resource::texture_at_made(address, r) {
                Some(this) => texture_state(this),
                None => format!(
                    "{}x{} f{} levels={} resource=none {}",
                    u64::from(r[4]) | u64::from(r[5]) << 32,
                    r[6],
                    r[8],
                    r[7] >> 16,
                    memory_state(address, crate::resource::placed_bytes(r).unwrap_or(0))
                ),
            };
            // (Last, so that readers of the older lines still find
            // theirs: the level the view starts at, and how many it shows.)
            format!("placed texture view_format={} {state} view_levels={}+{}", d[0], d[4], d[5] as i32)
        }
        Some(View::Shader(r, d)) if crate::resource::texture_memory(*r as This).is_some() => {
            format!(
                "texture object {r:#x} view_format={} {} view_levels={}",
                d.as_ref().map_or(0, |d| d[0]),
                texture_state(*r as This),
                d.as_ref().map_or("all".to_owned(), |d| format!("{}+{}", d[4], d[5] as i32))
            )
        }
        Some(v) => format!("{v:?}").chars().take(80).collect(),
    }
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => {
            let width = u64::from(r[4]) | u64::from(r[5]) << 32;
            let address = u64::from(d[10]) | u64::from(d[11]) << 32;
            // A small buffer's bytes as the title has them now (when the op
            // is listed): their hash and first words, to set beside what
            // the card read.
            let bytes = if r[0] == 1 && (16..=4096).contains(&width) && crate::texture::committed(address as *const u8, width as usize) {
                // SAFETY: `width` committed bytes of title memory.
                let b = unsafe { std::slice::from_raw_parts(address as *const u8, width as usize) };
                let hash = b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3));
                // (`VICTORY_DESCRIBE_STRIDE=<n>`: every word of buffers of
                // whole records of `n` bytes, up to 64 of them.)
                static STRIDE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let stride = *STRIDE.get_or_init(|| {
                    std::env::var("VICTORY_DESCRIBE_STRIDE").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)
                });
                let records = stride != 0 && width % stride == 0 && width / stride <= 64;
                let shown = if width <= 288 || records { width as usize / 4 } else { 6 };
                let words: Vec<u32> = b.chunks_exact(4).take(shown).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
                format!(" bytes {hash:016x} {words:08x?}")
            } else {
                String::new()
            };
            format!(
                "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}{bytes}{}",
                r[0], width, r[6], r[8], r[11], address,
                view.and_then(crate::descriptor::host::buffer_range).map_or(String::new(), |(a, l)| format!(" range {a:#x}+{l:#x}"))
            )
        }
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // SAFETY: 16 committed bytes of title memory.
            let v = unsafe { (*address as *const [f32; 4]).read_unaligned() };
            // The whole view's hash and its second register, to tell one
            // frame's constants from another's.
            let whole = if *size >= 32 && crate::texture::committed(*address as *const u8, *size as usize) {
                // SAFETY: `size` committed bytes of title memory.
                let b = unsafe { std::slice::from_raw_parts(*address as *const u8, *size as usize) };
                let hash = b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3));
                let r1: Vec<u32> = b[16..32].chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
                format!(" hash {hash:016x} r1 {r1:08x?}")
            } else {
                String::new()
            };
            format!("Constant({address:#x}, {size}) {v:?}{whole}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds())
        && let Ok(l1) = list.list.cast::<ID3D12GraphicsCommandList1>()
    {
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { l1.OMSetDepthBounds(min, max) };
    }
}

/// Per-frame texture staging byte budget scaled from the adapter's local VRAM
/// budget (`None` keeps the 192 MiB 12 GiB baseline).
fn staging_budget_per_frame(vram_budget: Option<u64>) -> u64 {
    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    match vram_budget {
        Some(budget) if budget <= 6 * GIB => 96 * MIB,
        Some(budget) if budget >= 20 * GIB => 384 * MIB,
        Some(budget) if budget > 12 * GIB => 256 * MIB,
        _ => 192 * MIB,
    }
}

#[cfg(test)]
#[path = "draw/constant_tests.rs"]
mod constant_tests;

#[cfg(test)]
mod tests {
    use super::staging_budget_per_frame;

    #[test]
    fn performance_slot_walk_matches_first_declarations() {
        use super::*;
        let view = |offset, kind| UsedResource {
            root: RootType::Table, slot: 1, table_offset_dwords: offset, kind,
            lower_bound: 0, stride: 0, dwords: 8, user_data: 0, written: false,
        };
        let plan = TablePlan::new(&[
            view(80, ResourceType::Uav),
            view(0, ResourceType::Cbv),
            view(83, ResourceType::Srv),
            view(1008, ResourceType::Srv),
        ], &[]);
        let group = &plan.groups[0];
        let mut cursor = group.by_descriptor.as_slice();
        for slot in [0, 1, 9, 10, 10, 11, 125, 126, 127] {
            let old = group.entry(slot).map(std::ptr::from_ref);
            let new = group.entry_in_order(&mut cursor, slot).map(std::ptr::from_ref);
            assert_eq!(old, new, "descriptor {slot}");
        }
        assert_eq!(group.entry(10).unwrap().kind, ResourceType::Uav);
    }

    #[test]
    fn performance_inline_cbv_keeps_ranges_and_serials() {
        use super::FreshConstants;
        let mut old = FreshConstants::new(false);
        let mut new = FreshConstants::new(true);
        assert_eq!(&*old, &*new);
        for range in [(120, 180, 0), (120, 180, 4), (180, 200, 9), (180, 200, 9)] {
            old.push(range);
            new.push(range);
            assert_eq!(&*old, &*new);
        }
    }

    #[test]
    fn post_loop_fast_slot_reads_match_searches() {
        use super::{FreshSlotReads, ResourceType, RootType, TablePlan, UsedResource};

        let entry = |slot: u32, kind| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: slot * 8,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
            user_data: 0,
            slot: 0,
            written: kind == ResourceType::Uav,
        };
        let plan = TablePlan::new(
            &[
                entry(70, ResourceType::Uav),
                entry(3, ResourceType::Srv),
                entry(0, ResourceType::Cbv),
                entry(3, ResourceType::Uav),
                entry(10, ResourceType::Cbv),
            ],
            &[],
        );
        let group = &plan.groups[0];

        for selected in [&[][..], &[0, 2, 3, 9, 10, 11, 63, 70, 85][..]] {
            let mut fast = FreshSlotReads { group, named: &group.by_descriptor, selected, walk_entries: true, post_fast: true };
            let mut base = FreshSlotReads { walk_entries: false, post_fast: false, ..fast };
            for k in 0..100 {
                // A preclassified CBV bypasses both probes.
                if [0, 10].contains(&k) {
                    continue;
                }
                let entry = fast.entry(k);
                assert_eq!(entry, base.entry(k), "declaration for slot {k}");
                if entry.is_none() {
                    assert_eq!(fast.selected(k), base.selected(k), "index for slot {k}");
                }
            }
        }
        assert_eq!(group.entry(3).map(|u| u.kind), Some(ResourceType::Srv));
    }

    #[test]
    fn post_loop_fast_cbv_metadata_keeps_input_order_and_serials() {
        use super::FreshConstants;

        let inputs = [
            (32, 48, 0),
            (16, 64, 9),
            (32, 48, 0),
            (24, 48, 10),
            (usize::MAX - 1, usize::MAX, 0),
        ];
        let mut fast = FreshConstants::new(true);
        let mut base = FreshConstants::new(false);
        assert!(fast.is_empty());
        assert!(matches!(fast, FreshConstants::Empty));
        for (index, input) in inputs.into_iter().enumerate() {
            fast.push(input);
            base.push(input);
            assert_eq!(&*fast, &inputs[..=index]);
            assert_eq!(&*fast, &*base);
            assert_eq!(matches!(fast, FreshConstants::One(_)), index == 0);
        }
    }

    #[test]
    fn a_cut_makes_tables_again_only_when_asked() {
        let mut state = super::State::default();
        let table = |first| super::FreshTable {
            first,
            constants: super::FreshConstants::new(false),
            captured: crate::host::ConstantFillPoint::default(),
            epoch: 0,
            ready: Vec::new(),
        };
        state.fresh_tables.insert((0x1000, 4, 7), table(3));
        state.dynamic.push((0, 3, 4));
        state.tables_at_cut(false);
        assert_eq!(state.fresh_tables.len(), 1, "taken again after the cut, as before");
        state.tables_at_cut(true);
        assert!(state.fresh_tables.is_empty(), "made again after the cut");
        assert_eq!(state.dynamic, [(0, 3, 4)], "the slots stay the list's until it is done");
        state.dynamic.clear();
    }

    #[test]
    fn table_constants_follow_ordered_writes_and_wait_splits() {
        use super::*;
        let Some(host) = crate::host::host() else {
            assert!(std::env::var_os("VICTORY_TEST_NEED_HOST").is_none(), "D3D12 host required");
            return;
        };
        let list = host.new_list().unwrap();
        #[repr(align(256))]
        struct Guest([u8; 1024]);
        let mut guest = Box::new(Guest([1; 1024]));
        let base = guest.0.as_mut_ptr();
        let address = base as u64 + 16;
        crate::shadow::register(base as usize, base as u64, 1024);
        let null = std::ptr::null();
        #[repr(C)]
        struct HeapDesc(D3D12_DESCRIPTOR_HEAP_DESC, [u64; 2]);
        let desc = HeapDesc(D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 3,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
        }, [0; 2]);
        let mut object = null;
        assert_eq!(crate::descriptor::create_heap(null, (&raw const desc).cast(),
            std::ptr::from_ref(&ID3D12DescriptorHeap::IID).cast(), &mut object), 0);
        let table = crate::descriptor::heap(object).start;
        crate::descriptor::create_cbv(null, &[address as u32, (address >> 32) as u32, 480, 0], table);
        let mut state = State::default();
        state.set_heaps(&[object]);
        state.set_table(true, 1, table);
        let used = [UsedResource { root: RootType::Table, slot: 1, table_offset_dwords: 0,
            kind: ResourceType::Cbv, lower_bound: 0, stride: 0, dwords: 8, user_data: 0,
            written: false }];
        let plan = TablePlan::new(&used, &[]);
        let bind = |state: &mut State, list: &HostList| state.tables(list, &plan, true)[0].1;
        let first = bind(&mut state, &list);
        // Each 480-byte CBV has one 512-byte scratch slice. Take a one-byte
        // marker after each new binding to inspect its preceding upload.
        let capture = |l: &HostList| unsafe { l.scratch(1).unwrap().1.sub(512) };
        let old = capture(&list);
        let patch = [2u8; 32];
        // The second copy can extend the first in place across the CBV start.
        list.defer_copy(base, patch.as_ptr(), 16);
        assert_eq!(bind(&mut state, &list), first);
        list.defer_copy(unsafe { base.add(16) }, patch[16..].as_ptr(), 16);
        let second = bind(&mut state, &list);
        assert_ne!(second, first);
        let edited = capture(&list);
        assert_eq!(bind(&mut state, &list), second);

        // Unknown ordered callbacks may write title bytes too.
        let at = address as usize;
        list.defer(move || unsafe { (at as *mut u8).write(7) });
        let third = bind(&mut state, &list);
        assert_ne!(third, second);
        let callback = capture(&list);
        list.close();
        host.execute(&[&list]);
        unsafe {
            assert_eq!(std::slice::from_raw_parts(old, 480), &[1u8; 480]);
            assert_eq!(std::slice::from_raw_parts(edited, 16), &patch[16..]);
            assert_eq!(*edited.add(16), 1);
            assert_eq!(*callback, 7);
        }

        let later = host.new_list().unwrap();
        state.replay(&later);
        assert_ne!(bind(&mut state, &later), third);
        let post_wait = capture(&later);
        guest.0[16] = 9;
        later.close();
        host.execute(&[&later]);
        assert_eq!(unsafe { *post_wait }, 9);
        state.reset(null);
        assert!(state.fresh_tables.is_empty());
        type Release = extern "system" fn(This) -> u32;
        crate::object::slot::<Release>(object, 0x10)(object);
        crate::shadow::unregister(base as usize, base as u64);
    }

    #[test]
    fn staging_budget_scales_with_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        assert_eq!(staging_budget_per_frame(None), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(4 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(6 * GIB)), 96 * MIB);
        assert_eq!(staging_budget_per_frame(Some(8 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(12 * GIB)), 192 * MIB);
        assert_eq!(staging_budget_per_frame(Some(13 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(14 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(16 * GIB)), 256 * MIB);
        assert_eq!(staging_budget_per_frame(Some(20 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(24 * GIB)), 384 * MIB);
        assert_eq!(staging_budget_per_frame(Some(32 * GIB)), 384 * MIB);
    }

    #[test]
    fn table_memo_modes_and_seen_copy_rules() {
        use super::{Seen, copy_stands, memo_copy, parse_table_memo};
        use crate::descriptor::View;
        assert_eq!(parse_table_memo(None), 0);
        assert_eq!(parse_table_memo(Some("0")), 0);
        assert_eq!(parse_table_memo(Some("1")), 1);
        assert_eq!(parse_table_memo(Some("verify")), 2);
        assert_eq!(parse_table_memo(Some("other")), 0);
        // `VICTORY_TABLE_MEMO_SLOTS` (rejected, docs/rejected-experiments.md):
        // only `=1` asks for it, and it is never in effect without the memo.
        assert!(!super::table_memo_slots_asked(None), "off by default");
        for value in ["0", "", "true", " 1", "verify"] {
            assert!(!super::table_memo_slots_asked(Some(std::ffi::OsStr::new(value))), "{value:?}");
        }
        assert!(super::table_memo_slots_asked(Some(std::ffi::OsStr::new("1"))));
        if std::env::var_os("VICTORY_TABLE_MEMO").is_none() {
            assert!(!super::table_memo_slots(), "the memo off: no slots memo");
        }
        // Constant views depend only on the list's epoch (`Seen::Nothing`).
        assert_eq!(memo_copy(&View::Constant(0x1000, 256)), Some(Seen::Nothing));
        assert!(copy_stands(Seen::Nothing, 0));
        // Null texture resource has no made copy (`copy == 0`).
        assert!(copy_stands(Seen::Texture(0, 0), 0));
        assert!(!copy_stands(Seen::Texture(0, 0xdead), 0));
    }
}

#[cfg(test)]
mod record_hash_tests {
    use super::{Few, RecordHash};

    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}

/// Whether a shader of hash `hash` makes its pipeline one of the title's bakes.
pub(crate) fn bake_shader(hash: &str) -> bool {
    BAKE_PIXEL_SHADERS.contains(&hash) || BAKE_GEOMETRY_SHADERS.contains(&hash)
}

fn bake_targets(depth: usize, targets: &[usize], size: impl FnOnce(usize) -> Option<(u64, u32)>) -> bool {
    depth == 0
        && targets.len() >= 4
        && targets
            .first()
            .and_then(|&t| size(t))
            .is_some_and(|(w, h)| w >= 512 && w == u64::from(h))
}

fn indirect_bake_wait(kind: u32, mesh_test: u8) -> bool {
    const DISPATCH: u32 = 2;
    const MESH: u32 = 10;
    kind != DISPATCH && !(kind == MESH && mesh_test == 1)
}

fn bake_record_range(constants: &[u32]) -> Option<(u32, u32)> {
    const RANGE_AT: usize = 0x78 / 4;
    const MOST_RECORDS: u32 = 256;
    match constants.get(RANGE_AT..RANGE_AT + 2) {
        Some(&[first, end]) if end > first && end - first <= MOST_RECORDS => Some((first, end)),
        _ => None,
    }
}

fn bake_candidates(words: Vec<u32>, names_texture: impl Fn(u32) -> bool) -> Vec<u32> {
    const MOST_SOURCES: usize = 1024;
    let mut seen = std::collections::HashSet::new();
    words
        .into_iter()
        .filter(|&w| w != 0 && seen.insert(w) && names_texture(w))
        .take(MOST_SOURCES)
        .collect()
}

const FOUND_CHANGED: u8 = 0x80;

fn next_look(looks: u8, tail: u64) -> Option<(u64, u8)> {
    match RECHECK_FRAMES.get(usize::from(looks & !FOUND_CHANGED) + 1) {
        Some(&wait) => Some((wait, looks + 1)),
        None => (tail > 0 && looks & FOUND_CHANGED != 0).then_some((tail, looks)),
    }
}

/// Recheck interval and `FOUND_CHANGED` flag after a slot uploaded whole was
/// found changed (`FIX-02`): for `first_level > 0` slots whose span overlaps
/// neighbor textures (`aliased`), skip the 1-frame `recheck_soon` loop and
/// clear `FOUND_CHANGED` so neighbor writes cannot drive an endless re-upload
/// storm via `VICTORY_RECHECK_TAIL`.
fn recheck_after_change(first_level: u32, aliased: bool, soon: bool) -> (u64, u8) {
    if first_level > 0 && aliased {
        (RECHECK_FRAMES[0], 0)
    } else {
        (if soon { 1 } else { RECHECK_FRAMES[0] }, FOUND_CHANGED)
    }
}

/// Tail recheck cadence for a slot (`FIX-02`): `0` (stop rechecking after
/// `RECHECK_FRAMES`) for `first_level > 0` slots overlapping neighbor textures.
fn tail_for_slot(tail: u64, first_level: u32, aliased: bool) -> u64 {
    if first_level > 0 && aliased { 0 } else { tail }
}

const WHOLE_LOOK_NANOS: u64 = 1_000_000;

fn whole_look_fits(spent: [u64; 3], frame: u64, size: u64, most: u64) -> bool {
    let [of, bytes, nanos] = spent;
    most > 0 && size <= most && (of != frame || (bytes + size <= most && nanos < WHOLE_LOOK_NANOS))
}

fn pass_span_left(span: std::time::Duration, cap_ms: u64, spent_ns: u64) -> std::time::Duration {
    let cap = std::time::Duration::from_millis(cap_ms);
    span.min(cap.saturating_sub(std::time::Duration::from_nanos(spent_ns)))
}

fn patched_output(native_1440p: bool, output_1080p: bool) -> Option<(f32, f32)> {
    if native_1440p {
        Some((2560.0, 1440.0))
    } else if output_1080p {
        Some((1920.0, 1080.0))
    } else {
        None
    }
}

#[cfg(test)]
mod friend_draw_tests {
    use super::*;

    #[test]
    fn the_frontend_fix_takes_the_patched_outputs_size() {
        assert_eq!(patched_output(false, false), None);
        assert_eq!(patched_output(true, false), Some((2560.0, 1440.0)));
        assert_eq!(patched_output(false, true), Some((1920.0, 1080.0)));
        assert_eq!(patched_output(true, true), Some((2560.0, 1440.0)));
    }

    #[test]
    fn a_frames_pass_runs_share_the_texspk_cap() {
        use std::time::Duration;
        let ms = Duration::from_millis;
        assert_eq!(pass_span_left(ms(16), 8, 0), ms(8));
        assert_eq!(pass_span_left(ms(4), 8, 0), ms(4));
        assert_eq!(pass_span_left(ms(16), 8, 5_000_000), ms(3));
        assert_eq!(pass_span_left(ms(16), 8, 9_000_000), Duration::ZERO);
    }

    #[test]
    fn a_bakes_record_range_is_read_at_0x78() {
        let mut constants = vec![0u32; 0x80 / 4];
        assert_eq!(bake_record_range(&constants), None);
        constants[0x78 / 4] = 3;
        constants[0x7c / 4] = 7;
        assert_eq!(bake_record_range(&constants), Some((3, 7)));
        constants[0x7c / 4] = 3;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 2;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 257;
        assert_eq!(bake_record_range(&constants), None);
        constants[0x7c / 4] = 3 + 256;
        assert_eq!(bake_record_range(&constants), Some((3, 259)));
        assert_eq!(bake_record_range(&constants[..0x78 / 4 + 1]), None);
    }

    fn looks_after_a_change(tail: u64, until: u64) -> Vec<u64> {
        let (mut at, mut looks) = (RECHECK_FRAMES[0] + 1, FOUND_CHANGED);
        let mut seen = Vec::new();
        while at <= until {
            seen.push(at);
            let Some((wait, next)) = next_look(looks, tail) else { break };
            (at, looks) = (at + wait, next);
        }
        seen
    }

    #[test]
    fn a_texture_found_changed_is_looked_at_after_its_looks_are_over() {
        let tail = 16;
        let write = 2_000;
        let seen = looks_after_a_change(tail, 4 * write);
        assert!(
            seen.iter().any(|&at| at > write && at <= write + tail),
            "a write at frame {write} is looked at within {tail} frames; the looks: {seen:?}"
        );
        assert_eq!(next_look(4, tail), None);
        assert_eq!(next_look(FOUND_CHANGED | 4, 0), None);
        assert_eq!(next_look(FOUND_CHANGED | 1, tail), Some((40, FOUND_CHANGED | 2)));
    }

    #[test]
    fn aliased_higher_mip_slot_does_not_loop_recheck_tail() {
        let tail = 16;
        // Normal mip-0 or unaliased textures keep fast recheck + tail.
        assert_eq!(recheck_after_change(0, false, true), (1, FOUND_CHANGED));
        assert_eq!(recheck_after_change(0, true, true), (1, FOUND_CHANGED));
        assert_eq!(recheck_after_change(2, false, true), (1, FOUND_CHANGED));
        assert_eq!(recheck_after_change(0, false, false), (RECHECK_FRAMES[0], FOUND_CHANGED));
        assert_eq!(tail_for_slot(tail, 0, true), tail);
        assert_eq!(tail_for_slot(tail, 2, false), tail);

        // Higher-mip slots (`first_level > 0`) overlapping neighbor views must
        // NOT enter the 1-frame soon loop or infinite tail loop (`FIX-02`).
        let (wait, flag) = recheck_after_change(2, true, true);
        assert_eq!((wait, flag), (RECHECK_FRAMES[0], 0));
        assert_eq!(tail_for_slot(tail, 2, true), 0);
        assert_eq!(next_look(FOUND_CHANGED | 4, tail_for_slot(tail, 2, true)), None);
        assert_eq!(next_look(flag | 4, tail), None);
    }

    #[test]
    fn a_whole_look_is_admitted_by_the_bytes_it_reads() {
        const MIB: u64 = 1 << 20;
        let most = 8 * MIB;
        let spent = [7, 6 * MIB, 0];
        assert!(whole_look_fits(spent, 7, 2 * MIB, most));
        assert!(!whole_look_fits(spent, 7, 3 * MIB, most));
        assert!(!whole_look_fits([0, 0, 0], 7, 9 * MIB, most));
        assert!(whole_look_fits(spent, 8, 8 * MIB, most));
        assert!(!whole_look_fits([7, 0, WHOLE_LOOK_NANOS], 7, MIB, most));
        assert!(whole_look_fits([7, 0, WHOLE_LOOK_NANOS - 1], 7, MIB, most));
        assert!(!whole_look_fits([0, 0, 0], 7, 0, 0));
    }

    /// A write outside the fingerprint's 48 KiB (a glyph in the middle of
    /// a 5,406,720-byte atlas): a look that may read the bytes the host copy
    /// was filled from finds it; the fingerprint alone does not.
    #[test]
    fn a_glyph_written_outside_the_fingerprint_is_found_by_a_whole_look() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        const LEN: usize = 5_406_720;
        // SAFETY: memory of our own, written and read by this thread alone.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
            assert!(!base.is_null());
            for i in 0..LEN {
                base.add(i).write((i * 7 + i / 4093) as u8);
            }
            let at = base as u64;
            let held = crate::texture::digest(std::slice::from_raw_parts(base, LEN));
            let print = crate::texture::fingerprint(at, LEN as u64);
            let whole = || Some((base.cast_const(), LEN, held));
            assert_eq!(super::look_again(at, LEN as u64, print, whole), None, "nothing written");
            base.add(1 << 20).write_bytes(0xff, 4096);
            assert_eq!(crate::texture::fingerprint(at, LEN as u64), print, "the fingerprint does not see it");
            assert_eq!(super::look_again(at, LEN as u64, print, || None), None, "nor a look without the whole");
            assert_eq!(super::look_again(at, LEN as u64, print, whole), Some(true), "a whole look finds the glyph");
            let best = (0..5)
                .map(|_| {
                    let started = std::time::Instant::now();
                    std::hint::black_box(super::look_again(at, LEN as u64, print, whole));
                    started.elapsed().as_secs_f64() * 1e3
                })
                .fold(f64::MAX, f64::min);
            eprintln!("a whole look of {LEN} bytes: {best:.3} ms");
            base.add(16).write_bytes(0, 64);
            assert_eq!(super::look_again(at, LEN as u64, print, whole), Some(false));
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn bake_candidates_are_texture_slots_once() {
        let words = vec![12, 0, 9, 12, 0x3f80_0000, 5, 9, 7];
        assert_eq!(bake_candidates(words, |w| w < 1000 && w != 7), vec![12, 9, 5]);
        let many: Vec<u32> = (1..3000).rev().collect();
        let got = bake_candidates(many, |_| true);
        assert_eq!(got.len(), 1024);
        assert_eq!(got.first(), Some(&2999));
        assert!(bake_candidates(vec![0, 0], |_| true).is_empty());
    }

    #[test]
    fn a_bake_is_known_by_its_targets_or_shaders() {
        let size = |w: u64, h: u32| move |_: usize| Some((w, h));
        let four = [1, 2, 3, 4];
        assert!(bake_targets(0, &four, size(2048, 2048)));
        assert!(bake_targets(0, &[1, 2, 3, 4, 5], size(512, 512)));
        assert!(!bake_targets(7, &four, size(2048, 2048)));
        assert!(!bake_targets(0, &four[..3], size(2048, 2048)));
        assert!(!bake_targets(0, &four, size(2048, 1024)));
        assert!(!bake_targets(0, &four, size(256, 256)));
        assert!(!bake_targets(0, &four, |_| None));
        assert!(!bake_targets(0, &[], size(2048, 2048)));
        assert!(bake_shader("089d6271be6650ef") && bake_shader("d4111a6e6ea49d91"));
        assert!(BAKE_PIXEL_SHADERS.iter().all(|h| bake_shader(h)));
        assert!(!bake_shader("00000000000000a1"));
    }

    #[test]
    fn indirect_draws_that_are_skipped_do_not_wait() {
        assert!(indirect_bake_wait(0, 0) && indirect_bake_wait(1, 1) && indirect_bake_wait(10, 0));
        assert!(indirect_bake_wait(10, 2));
        assert!(!indirect_bake_wait(10, 1));
        assert!(!indirect_bake_wait(2, 0));
    }
}

#[cfg(test)]
mod bake_wait_tests {
    use super::*;

    /// A host pipeline of our own: a triangle into one colour target, the
    /// stand-in for a translated bake (no stages of the title's).
    fn own_pipeline(host: &crate::host::Host) -> HostPipeline {
        const SOURCE: &str = r#"
#define RS "RootFlags(0)"
[RootSignature(RS)]
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.5, 1.0);
}
float4 lit() : SV_Target { return 1.0; }
"#;
        use windows::core::s;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1")).unwrap();
        let ps = crate::host::compile(SOURCE, s!("lit"), s!("ps_5_1")).unwrap();
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].RenderTargetWriteMask = 0xf;
        let mut formats = [DXGI_FORMAT(0); 8];
        formats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
        // SAFETY: plain creation; the description points at live data.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &vs[..]).unwrap();
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blend,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: formats,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let pso: ID3D12PipelineState = host.device.CreateGraphicsPipelineState(&desc).unwrap();
            (root, pso)
        };
        HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: Vec::new(),
            slots: 0,
            inputs: Vec::new(),
            rects: false,
            name: "a bake held back".to_owned(),
            mods: None,
            state: String::new(),
        }
    }

    /// Records a bake draw whose host pipeline is held back for 1.5 s.
    fn held_back_bake_draw(test: &str, frame: u64, bake_wait: Option<bool>) -> Option<bool> {
        if !(cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP")) {
            eprintln!("SKIPPED {test}: the software adapter only (VICTORY_WARP=1 VICTORY_D3D12_WARP=1, diagnostics)");
            return None;
        }
        let Some(host) = crate::host::host() else {
            eprintln!("SKIPPED {test}: no host GPU");
            return None;
        };
        crate::pipeline::test_settings(Some(frame), bake_wait, true);
        let made = own_pipeline(host);
        let pso = made.pso.as_raw() as usize;
        let shaders = vec![
            crate::pipeline::named_shader("vertex", "089d6271be6650ef"),
            crate::pipeline::named_shader("pixel", "00000000000000b1"),
        ];
        let pipeline = crate::pipeline::held_back(shaders, std::time::Duration::from_millis(1500), made);
        let list = host.new_list().unwrap();
        let mut state = State::default();
        state.set_pipeline(pipeline);
        let before = drawn();
        state.draw(&list, 3, 1, 0, 0);
        list.close();
        crate::pipeline::test_settings(None, None, false);
        let recorded = state.host_pipeline == pso;
        assert!(!recorded || drawn() > before, "recorded on the list but not counted as drawn");
        Some(recorded)
    }

    #[test]
    fn a_bake_draw_waits_for_its_pipeline() {
        let test = "a_bake_draw_waits_for_its_pipeline";
        if let Some(recorded) = held_back_bake_draw(test, 0xba4e_0000_0000_0001, None) {
            assert!(recorded, "the bake draw was dropped for want of its pipeline");
        }
    }

    #[test]
    fn without_the_bake_wait_the_held_back_bake_is_dropped() {
        let test = "without_the_bake_wait_the_held_back_bake_is_dropped";
        if let Some(recorded) = held_back_bake_draw(test, 0xba4e_0000_0000_0002, Some(false)) {
            assert!(!recorded, "recorded with neither the bake wait nor an ordinary one");
        }
    }
}
