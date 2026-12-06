//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

pub(crate) mod named;

/// Per-page last-copied askings and whole-range shortcuts for a [`Shadow`],
/// stored together under one `RwLock` so `nothing_new` takes a single shared
/// read lock instead of two mutexes.
/// Result of [`Shadow::nothing_new_prep`], allowing callers to batch
/// `JOURNAL.read()` across a claim block without ever holding `Shadow::copied`
/// while acquiring `JOURNAL`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum NothingNewPrep {
    /// Definitely unchanged (in-place or empty range); no journal check needed.
    Clean,
    /// Definitely needs refresh (unwatched, pending GPU write, or uncopied page).
    Dirty,
    /// Check under shared `JOURNAL` whether all pages in `[from, to)` have `write <= floor`.
    CheckFloor { from: usize, to: usize, floor: u64 },
    /// Large range without a range-wide floor; fall back to exact [`Shadow::nothing_new`].
    Fallback,
}

struct CopiedState {
    pages: Vec<u64>,
    ranged: [(usize, usize, u64); 4],
}

impl CopiedState {
    fn new(pages: usize) -> Self {
        Self { pages: vec![0; pages], ranged: Default::default() }
    }

    fn ranged(&self, from: usize, to: usize) -> u64 {
        let limit = if crate::host::submit_fast() { self.ranged.len() } else { 2 };
        let mut best = 0u64;
        for &(a, b, at) in &self.ranged[..limit] {
            if at > best && a <= from && to <= b {
                best = at;
            }
        }
        best
    }

    fn record_ranged(&mut self, from: usize, to: usize, now: u64) {
        self.ranged[0] = (from, to, now);
        if to - from >= self.ranged[1].1 - self.ranged[1].0 {
            self.ranged[1] = (from, to, now);
        }
        if !crate::host::submit_fast() {
            return;
        }
        // Keep slots 2..8 as a small recent/disjoint range cache so multi-subrange
        // arena buffers hit `ranged()` without evicting each other.
        for slot in &mut self.ranged[2..] {
            if (slot.0 == from && slot.1 == to) || (slot.0 >= from && slot.1 <= to && slot.2 != 0) {
                *slot = (from, to, now);
                return;
            }
        }
        if let Some((idx, _)) = self.ranged[2..].iter().enumerate().min_by_key(|&(_, r)| r.2) {
            self.ranged[2 + idx] = (from, to, now);
        }
    }
}

/// The latest byte range taken as of one asking. Writers are serialized by
/// `Shadow::copied`. Readers give up if a writer intersects their read.
#[derive(Default)]
struct RefreshFloor {
    sequence: AtomicU64,
    from: AtomicUsize,
    to: AtomicUsize,
    floor: AtomicU64,
}

impl RefreshFloor {
    fn record(&self, from: usize, to: usize, floor: u64) {
        // One total order for the range, floor and sequence. A reader that
        // sees the same even sequence twice saw one complete publication.
        self.sequence.fetch_add(1, Ordering::SeqCst);
        self.from.store(from, Ordering::SeqCst);
        self.to.store(to, Ordering::SeqCst);
        self.floor.store(floor, Ordering::SeqCst);
        self.sequence.fetch_add(1, Ordering::SeqCst);
    }

    fn get(&self, from: usize, to: usize) -> Option<(u64, u64)> {
        let sequence = self.sequence.load(Ordering::SeqCst);
        let floor = self.floor.load(Ordering::SeqCst);
        (sequence.is_multiple_of(2)
            && floor != 0
            && self.from.load(Ordering::SeqCst) <= from
            && to <= self.to.load(Ordering::SeqCst)
            && self.unchanged(sequence))
            .then_some((sequence, floor))
    }

    fn unchanged(&self, sequence: u64) -> bool {
        self.sequence.load(Ordering::SeqCst) == sequence
    }
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    /// Cached `buffer.GetGPUVirtualAddress()`, once asked.
    buffer_gpu: std::sync::OnceLock<u64>,
    /// Cached `buffer.GetDesc().Flags & ALLOW_UNORDERED_ACCESS != 0`, once asked.
    uav_ok: std::sync::OnceLock<bool>,
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never), plus two whole-range
    /// shortcuts ([`Shadow::copy_stale`]).
    copied: RwLock<CopiedState>,
    refresh_floor: RefreshFloor,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Lock-free mirror of `!pending.is_empty()` (updated under `pending`).
    has_pending: std::sync::atomic::AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// Whether its title memory is write-combined ([`Shadow::write_combined`]):
    /// 0 not known yet, 1 no, 2 yes.
    wc: AtomicU8,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(windows::Win32::Graphics::Direct3D12::ID3D12Heap, u64)>,
    small_staging: Option<crate::pool::ShadowPiece>,
    /// Power-of-two backing capacity for [`exact`] copies recycled into
    /// `EXACT_POOL` on drop (0 for normal buffers/windows).
    exact_cap: u64,
    /// Bytes of the BAR buffer behind a mapped window ([window_mapped_for]):
    /// the capacity the quarantine pool handed back, which is more than the
    /// window's own bytes when a window of another ask's size was reused
    /// (`VICTORY_BAR_POOL_FIT=1`). The window is charged in
    /// [WINDOW_MAPPED_BYTES] by this, so the budget means the same before and
    /// after reuse. 0 for windows not taken from that pool.
    bar_cap: u64,
    /// True when this shadow is dropped only after its GPU retirement fence has
    /// already completed (or was never exposed to a command list), allowing its
    /// loose shared backing buffer to be reused immediately without double-quarantine.
    retired: std::sync::atomic::AtomicBool,
    /// Set when this shadow is removed from active lookup tables (swept,
    /// unregistered, or replaced) so incremental sweep caches know to re-query.
    stale: std::sync::atomic::AtomicBool,
    /// Number of 64 KiB blocks in this shadow currently owned by Class 2
    /// (`crate::gpu_owned`). Fast lock-free guard so buffers with 0 owned
    /// blocks pay zero shard-lookup cost in `update_free` / `card_steps`.
    owned_blocks: std::sync::atomic::AtomicUsize,
    /// Announcement-driven upload tracker (`VICTORY_ANNOUNCE_UPLOADS=1`, off
    /// by default) for verified write-combined CPU-written buffers.
    announced: AnnouncedWrites,
}

/// Announcement-driven dirty-span tracker for verified CPU-written
/// write-combined buffers (`VICTORY_ANNOUNCE_UPLOADS=1`, off by default).
/// When enrolled, a clean refresh checks a single atomic boolean instead of
/// locking `copied`/the write-watch journal, and a dirty refresh copies only
/// the exact announced byte spans instead of whole 4 KiB / 64 KiB pages.
struct AnnouncedWrites {
    enrolled: std::sync::atomic::AtomicBool,
    dirty: std::sync::atomic::AtomicBool,
    spans: Mutex<Vec<(usize, usize)>>,
}

impl AnnouncedWrites {
    const fn new() -> Self {
        Self {
            enrolled: std::sync::atomic::AtomicBool::new(false),
            dirty: std::sync::atomic::AtomicBool::new(false),
            spans: Mutex::new(Vec::new()),
        }
    }

    #[inline]
    fn is_enrolled(&self) -> bool {
        self.enrolled.load(Ordering::Acquire)
    }

    #[inline]
    fn enroll(&self) {
        self.enrolled.store(true, Ordering::Release);
    }

    #[inline]
    fn disable(&self) {
        if self.enrolled.swap(false, Ordering::AcqRel) {
            self.dirty.store(false, Ordering::Release);
            self.spans.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    #[inline]
    fn has_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    fn announce(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        let mut spans = self.spans.lock().unwrap_or_else(|e| e.into_inner());
        // Insert and coalesce overlapping or adjacent spans in sorted order.
        let mut new_from = from;
        let mut new_to = to;
        let mut insert_at = spans.len();
        let mut remove_end = spans.len();
        for (idx, &(a, b)) in spans.iter().enumerate() {
            if b < new_from {
                continue;
            }
            if a > new_to {
                if insert_at == spans.len() {
                    insert_at = idx;
                    remove_end = idx;
                }
                break;
            }
            if insert_at == spans.len() {
                insert_at = idx;
            }
            new_from = new_from.min(a);
            new_to = new_to.max(b);
            remove_end = idx + 1;
        }
        if insert_at == spans.len() {
            spans.push((new_from, new_to));
        } else {
            spans.splice(insert_at..remove_end, std::iter::once((new_from, new_to)));
        }
        self.dirty.store(true, Ordering::Release);
    }

    /// Extracts and returns every coalesced announced span overlapping
    /// `[from, to)`, leaving non-overlapping remainders queued. Uses binary
    /// search (`O(log N)`) and updates `spans` in place with zero reallocation
    /// on non-overlapping queries.
    fn take_overlapping(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        if from >= to || !self.dirty.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut spans = self.spans.lock().unwrap_or_else(|e| e.into_inner());
        let first = spans.partition_point(|&(_, b)| b <= from);
        if first == spans.len() || spans[first].0 >= to {
            return Vec::new();
        }
        let mut end = first;
        while end < spans.len() && spans[end].0 < to {
            end += 1;
        }
        let mut taken = Vec::with_capacity(end - first);
        let mut replacement = [None, None];
        let mut rep_len = 0usize;
        for &(a, b) in &spans[first..end] {
            let lo = a.max(from);
            let hi = b.min(to);
            if lo < hi {
                taken.push((lo, hi));
            }
            if a < from {
                replacement[rep_len] = Some((a, from));
                rep_len += 1;
            }
            if b > to {
                replacement[rep_len] = Some((to, b));
                rep_len += 1;
            }
        }
        spans.splice(first..end, replacement[..rep_len].iter().flatten().copied());
        self.dirty.store(!spans.is_empty(), Ordering::Release);
        taken
    }
}

/// Whether verified write-combined CPU-written buffers use announcement-driven
/// uploads (`VICTORY_ANNOUNCE_UPLOADS=1`; off by default). Clean refreshes
/// short-circuit in a single atomic load without write-watch/journal locks,
/// and dirty refreshes copy only the exact announced byte spans.
fn announce_uploads() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ANNOUNCE_UPLOADS").is_some_and(|v| v == "1"))
}

/// Whether [`changed_runs`] uses AVX2 32/128-byte comparisons
/// (`VICTORY_SHADOW_SIMD=1`; off by default).
fn shadow_simd() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SHADOW_SIMD").is_some_and(|v| v == "1"))
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission. `None` for a window whose
    /// CPU side is plain memory ([`window_plain`]): `plain` holds it.
    staging: Option<ID3D12Resource>,
    /// The plain memory of such a window's CPU side, freed with it.
    #[allow(dead_code)] // (held for its Drop)
    plain: Option<Plain>,
    /// Phase 2 (R26): GPU tile table for a `CreateReservedResource` sparse window.
    sparse: Option<crate::sparse_buf::SparseBuf>,
    /// Phase 2 (R26): `MEM_RESERVE` + on-demand `64 KiB` `MEM_COMMIT` CPU mirror.
    sparse_mirror: Option<crate::sparse_buf::SparseMirror>,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<crate::host::BeforeHash>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken, and
    /// the copy is listed in [`CARDS_CHANGED`].
    touched: std::sync::atomic::AtomicBool,
    /// Weak self-handle for pushing onto [`CARDS_CHANGED`] on first dirty range.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// True when the local-VRAM backing came from a reused pooled heap slice
    /// and must be zero-filled before shaders read unwritten bytes.
    needs_zero: std::sync::atomic::AtomicBool,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP) or `<= 12 GiB` (8–12 GB cards, whose WDDM
///   budget is below 12 GiB): `(16, 512)` MiB, matching the 12 GB baseline.
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, (budget_mb * 18 / 100).clamp(512, 2048))
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
pub(crate) fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn effective_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    let (mut min_bytes, mut max_bytes) = resolve_card_limits(
        local_vram_budget,
        min_mb_override,
        max_mb_override,
    );
    // Under the intentional 8 GiB VRAM budget goal (`>= 7 GiB`), all ~3,520
    // title buffers (`>= 64 KiB`) fit in ~1.0–1.7 GiB total, whereas pushing
    // `< 1 MiB` buffers into system RAM severely regresses discrete NVIDIA
    // GPUs (`r19-bar6g-min1m`). Keep 64 KiB min and a 2 GiB title-buffer cap
    // unless the user explicitly overrides.
    if let Some(budget) = local_vram_budget
        && budget >= (7u64 << 30)
    {
        if min_mb_override.is_none() {
            min_bytes = 64 << 10;
        }
        if max_mb_override.is_none() {
            max_bytes = max_bytes.max((budget / 4).min(8192 << 20));
        }
    }
    (min_bytes, max_bytes)
}

pub(crate) fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let min_mb_override = env_mb("VICTORY_CARD_BUFFERS_MIN_MB");
        let max_mb_override = env_mb("VICTORY_CARD_BUFFERS_MB");
        let (mut min_bytes, max_bytes) = effective_card_limits(
            vram_budget,
            min_mb_override,
            max_mb_override,
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Bytes of title-memory-by-address (RT BVH) arenas placed in local VRAM.
static BY_ADDRESS_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Local-VRAM buffer breakdown for the HUD: `[card_buffers_and_windows, bvh_arenas]`.
pub(crate) fn vram_breakdown() -> [u64; 2] {
    let bvh = BY_ADDRESS_CARD_BYTES.load(Ordering::Relaxed);
    let win = WINDOW_CARD_BYTES.load(Ordering::Relaxed).saturating_sub(bvh);
    let buf = CARD_BYTES[0].load(Ordering::Relaxed)
        + CARD_BYTES[1].load(Ordering::Relaxed)
        + win
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    [buf, bvh]
}

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// The copies in the card's memory whose CPU side changed since [`card_dirty`]
/// last took them: each pushes itself here under its `dirty` lock when
/// `touched` flips from false to true.
static CARDS_CHANGED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// Registers `shadow`'s weak self-handle on its [`Card`] for [`CARDS_CHANGED`].
fn carded(shadow: &Arc<Shadow>) -> std::sync::Weak<Shadow> {
    let me = Arc::downgrade(shadow);
    if let Some(card) = &shadow.card {
        let _ = card.me.set(me.clone());
    }
    me
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
        + crate::sparse_buf::cpu_commit_bytes()
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
        + crate::sparse_buf::mapped_bytes();
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`). Returns `(buffer, needs_zero)`.
fn card_for(size: u64) -> Option<(ID3D12Resource, bool)> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some((buffer, false))
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<(ID3D12Resource, bool)> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    crate::ahead::want_card();
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 100 * hundredths
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let ahead = || (size == crate::ahead::SIZE).then(crate::ahead::card).flatten().map(|b| (b, false));
    let buffer = crate::pool::card_uav(host, size)
        .or_else(ahead)
        .or_else(|| host.uav_buffer(size).map(|b| (b, false)));
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; unset, follows [`default_window_card_mb`]).
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let asked = std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let budget = || crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let mb = asked.unwrap_or_else(|| default_window_card_mb(budget()));
        tracing::info!(window_card_mb = mb, asked = asked.is_some(), "card room for windows");
        mb << 20
    })
}

/// The default of [`window_card_most`], in MiB, from the card's budget in
/// bytes: none when it is not known; 9% of it, at most 1024 MiB, from 8 GiB on.
fn default_window_card_mb(local_vram_budget: Option<u64>) -> u64 {
    match local_vram_budget.map(|b| b >> 20) {
        Some(mb) if mb >= 8 * 1024 => (mb * 9 / 100).min(1024),
        _ => 0,
    }
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
fn window_card_for(size: u64) -> Option<ID3D12Resource> {
    let there = window_room_for(size);
    if there.is_some() || !windows_own() || !cards() {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_cap_for(asked: u64, vram_cap: Option<u64>) -> u64 {
    if asked == 0 {
        return 0;
    }
    match vram_cap {
        // Under an intentional VRAM ceiling (e.g. 8 GiB), size BAR to a clean
        // 64 MiB slab multiple of cap/10 (768 MiB at 8 GiB, min 512 MiB) so
        // title buffers + RTs + BVH + textures stay well under 8 GiB while
        // keeping extra LOOSE windows out of starved host shared RAM commit.
        Some(cap) => asked.min(((cap / 10) & !((64 << 20) - 1)).max(512 << 20)),
        None => asked,
    }
}

fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let asked = std::env::var("VICTORY_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20;
        let capped = window_mapped_cap_for(asked, crate::host::vram_budget_cap());
        if capped != asked {
            tracing::info!(
                asked_mb = asked >> 20,
                capped_mb = capped >> 20,
                "clamped BAR window budget to fit VICTORY_VRAM_BUDGET_MB"
            );
        }
        capped
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Evicts oldest unreferenced BAR loose windows from [`LOOSE`] until at least
/// `need_bytes` (with a 16 MiB cushion) have been released, avoiding fallback
/// into starved system RAM (`shared_buffer`). Returns total bytes evicted.
fn evict_cold_bar_windows(need_bytes: u64) -> u64 {
    evict_cold_bar_windows_with_idle(need_bytes, 0)
}

/// Evicts oldest unreferenced BAR loose windows idle for at least `idle_ms`
/// (and `IDLE_FRAMES` frames) until `need_bytes` have been released.
pub(crate) fn evict_cold_bar_windows_with_idle(need_bytes: u64, idle_ms: u64) -> u64 {
    const IDLE_FRAMES: u64 = 4;
    let target = need_bytes.max(16 << 20);
    let gone: Vec<Arc<Shadow>> = {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return 0;
        }
        let mut candidates: Vec<((u64, u64), u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                s.mapped
                    && Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(&key, s)| (key, s.used.load(Ordering::Relaxed), s.len))
            .collect();
        if candidates.is_empty() {
            return 0;
        }
        // Oldest `used` moment first (LRU).
        candidates.sort_unstable_by_key(|&(_, used, _)| used);
        let mut freed = 0u64;
        let mut out = Vec::new();
        for (key, _, len) in candidates {
            if let Some(shadow) = map.remove(&key) {
                freed = freed.saturating_add(len);
                out.push(shadow);
                if freed >= target {
                    break;
                }
            }
        }
        out
    };
    if gone.is_empty() {
        return 0;
    }
    crate::host::copies_changed();
    crate::host::copies_invalidated();
    let mut freed = 0u64;
    for shadow in gone {
        freed = freed.saturating_add(shadow.len);
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        shadow.retired.store(true, Ordering::Release);
        shadow.mark_stale();
        crate::host::retire(shadow);
    }
    freed
}

/// Evicts oldest unreferenced sparse `LOOSE` windows (`Arc::strong_count == 1`
/// and `references(&s.buffer) == 1`) idle for at least `idle_ms` until at least
/// `target_bytes` of mapped physical GPU tiles have been queued for reclamation.
/// Returns total mapped GPU bytes released.
pub(crate) fn evict_cold_sparse_windows(target_bytes: u64, idle_ms: u64) -> u64 {
    const IDLE_FRAMES: u64 = 4;
    if target_bytes == 0 {
        return 0;
    }
    let gone: Vec<(Arc<Shadow>, u64)> = {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return 0;
        }
        let mut candidates: Vec<((u64, u64), u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                s.is_sparse()
                    && Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(&key, s)| (key, s.used.load(Ordering::Relaxed), s.sparse_mapped_bytes()))
            .collect();
        if candidates.is_empty() {
            return 0;
        }
        candidates.sort_unstable_by_key(|&(_, used, _)| used);
        let mut freed = 0u64;
        let mut out = Vec::new();
        for (key, _, mapped) in candidates {
            if let Some(shadow) = map.remove(&key) {
                freed = freed.saturating_add(mapped);
                out.push((shadow, mapped));
                if freed >= target_bytes {
                    break;
                }
            }
        }
        out
    };
    if gone.is_empty() {
        return 0;
    }
    crate::host::copies_changed();
    crate::host::copies_invalidated();
    let count = gone.len() as u64;
    let mut freed_mapped = 0u64;
    for (shadow, mapped) in gone {
        freed_mapped = freed_mapped.saturating_add(mapped);
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        shadow.retired.store(true, Ordering::Release);
        shadow.mark_stale();
        crate::host::retire(shadow);
    }
    crate::sparse_buf::note_evicted(count, freed_mapped);
    freed_mapped
}

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]). Reuses a quarantined local-VRAM
/// `GPU_UPLOAD` buffer from [`LOOSE_BAR_POOL`] or a rested slice inside an
/// already-resident `BAR_WINDOWS` heap before checking VRAM headroom to grow a
/// new heap block, preventing unnecessary spill into starved system RAM.
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    if let Some(recycled) = take_loose_bar(size) {
        return Some(recycled);
    }
    let host = host()?;
    let capped = crate::host::vram_budget_cap().is_some();
    if WINDOW_MAPPED_BYTES.load(Ordering::Relaxed).saturating_add(size) > most {
        let evicted = evict_cold_bar_windows(size);
        if evicted > 0
            && let Some(recycled) = take_loose_bar(size)
        {
            return Some(recycled);
        }
    }
    // Reuse a free slice inside an already-resident 64 MiB BAR heap (zero new
    // DXGI VRAM bytes -> safe even near the VRAM ceiling).
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size <= most {
        if let Some((buffer, data)) = crate::pool::bar_window_reuse(host, size) {
            return Some((buffer, data, size));
        }
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    } else {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let vram_pct: u128 = if capped { 93 } else { 88 };
    let over_vram = |h: &crate::host::Host| {
        h.video_memory().is_some_and(|[budget, used, ..]| {
            let eff = used.saturating_sub(crate::pool::bar_window_room());
            budget > 0 && u128::from(eff + size) * 100 > u128::from(budget) * vram_pct
        })
    };
    if over_vram(host) {
        let evicted = evict_cold_bar_windows(size);
        if evicted > 0
            && let Some(recycled) = take_loose_bar(size)
        {
            return Some(recycled);
        }
        if over_vram(host) {
            return None;
        }
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    match crate::pool::bar_window(host, size).or_else(|| host.mapped_card_buffer(size, true)) {
        Some((buffer, data)) => Some((buffer, data, size)),
        None => {
            WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
            None
        }
    }
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let mut out = Vec::new();
    let changed = std::mem::take(&mut *CARDS_CHANGED.lock().unwrap_or_else(|e| e.into_inner()));
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    let mut requeue_changed = Vec::new();
    for weak in changed {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        if shadow.retired.load(Ordering::Acquire) {
            continue;
        }
        let ranges = shadow
            .card
            .as_ref()
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                // Under the lock: a range noted from here on puts the copy in
                // `CARDS_CHANGED` again.
                c.touched.store(false, Ordering::Release);
                let raw_ranges = joined(std::mem::take(&mut *dirty));
                let (ranges, failed) = if c.sparse.is_some() && !raw_ranges.is_empty() {
                    shadow.expand_unmapped_sparse_ranges(raw_ranges)
                } else {
                    (raw_ranges, Vec::new())
                };
                if !failed.is_empty() {
                    *dirty = failed;
                    if !c.touched.swap(true, Ordering::AcqRel)
                        && let Some(me) = c.me.get()
                    {
                        requeue_changed.push(me.clone());
                    }
                }
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, ranges.clone());
                }
                ranges
            })
            .unwrap_or_default();
        let needs_zero = shadow
            .card
            .as_ref()
            .is_some_and(|c| c.needs_zero.load(Ordering::Acquire));
        if !ranges.is_empty() || needs_zero {
            out.push((shadow, ranges));
        }
    }
    if !requeue_changed.is_empty() {
        CARDS_CHANGED.lock().unwrap_or_else(|e| e.into_inner()).extend(requeue_changed);
    }
    // Prune dead weak entries from CARDED periodically instead of scanning every submit.
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if CALLS.fetch_add(1, Ordering::Relaxed).is_multiple_of(1024) {
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| weak.strong_count() > 0);
    }
    out
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.write().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| s.place.is_none() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.read().unwrap_or_else(|e| e.into_inner()).pages.clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let zeros = [0u8; PAGE];
            let held = if shadow.is_sparse_cpu_committed(lo - start, hi - lo) {
                unsafe { std::slice::from_raw_parts(shadow.data.add(lo - start).cast_const(), hi - lo) }
            } else {
                &zeros[..hi - lo]
            };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> = if shadow.has_pending.load(Ordering::Acquire) {
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect()
        } else {
            Vec::new()
        };
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .filter(|s| !s.retired.load(Ordering::Acquire))
        .collect()
}

/// Ranges in order, those that overlap or touch as one.
pub(crate) fn join_offset_ranges(ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    joined(ranges)
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    ranges.sort();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs};

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
pub(crate) fn outside_ranges(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
    outside(from, to, skip.to_vec())
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => Vec::with_capacity(n),
    };
    v.clear();
    v
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    let kept = if crate::residency::limited_host_ram() { 128 << 20 } else { 512 << 20 };
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept_count, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if total > kept {
            break;
        }
        kept_count += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let gone = pool.split_off(kept_count);
    drop(pool);
    drop(gone);
}

pub(crate) fn trim_snapshots() {
    let gone = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// Cut backwards to a piece boundary inside the span being scanned. The
/// first cut of a span that does not start on a piece is the span's start:
/// subtracting its offset into the piece would run below it (and wrap).
#[cfg(test)]
fn scan_boundary(start: usize, from: usize, at: usize) -> usize {
    at.saturating_sub((start + at) % PIECE).max(from)
}

#[cfg(test)]
mod difference_tests {
    use super::{PIECE, first_difference, last_difference, scan_boundary};

    #[test]
    fn unaligned_parallel_scan_covers_the_first_piece() {
        let span = 48 << 20;
        for start in [0, 1, 31, PIECE - 1] {
            for from in [0, 1, 31, PIECE - 1, PIECE + 3] {
                let end = from + span;
                let cuts = [
                    scan_boundary(start, from, from),
                    scan_boundary(start, from, from + span / 3),
                    scan_boundary(start, from, from + 2 * span / 3),
                    end,
                ];
                assert_eq!(cuts[0], from);
                assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));
                assert_eq!((start + cuts[1]) % PIECE, 0);
                assert_eq!((start + cuts[2]) % PIECE, 0);
            }
        }
    }

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
    /// How many [`Hot`] stand: while one does, an idle helper waits awake
    /// ([`passes_hot_us`]).
    hot: AtomicUsize,
    /// [`now_us`] of the last job begun or ended, or of the last [`hot`].
    busy_at: AtomicU64,
}

/// Microseconds since the first call (for [`Workers::busy_at`]).
fn now_us() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

static HOT_US: AtomicU64 = AtomicU64::new(u64::MAX);

/// `VICTORY_PASSES_HOT` (microseconds, `0` by default: off): while a
/// submission is prepared ([`hot`]), the helpers are woken at its start and
/// stay awake up to this long after the last work or start.
pub(crate) fn passes_hot_us() -> u64 {
    let v = HOT_US.load(Ordering::Relaxed);
    if v != u64::MAX {
        return v;
    }
    let v = std::env::var("VICTORY_PASSES_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    HOT_US.store(v, Ordering::Relaxed);
    v
}

/// Tests and benchmarks: [`passes_hot_us`] (`None`: as the environment says).
#[cfg(test)]
pub(crate) fn set_passes_hot(hot: Option<u64>) {
    HOT_US.store(hot.unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// While held, the helpers of [`wide`] are kept awake ([`passes_hot_us`]).
#[allow(dead_code)]
pub(crate) struct Hot(bool);

/// Keeps the helpers awake for a while ([`passes_hot_us`]): taken where a
/// submission's preparing begins, dropped where it ends.
#[allow(dead_code)]
pub(crate) fn hot() -> Hot {
    if passes_hot_us() == 0 {
        return Hot(false);
    }
    let workers = workers();
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    if workers.hot.fetch_add(1, Ordering::AcqRel) == 0 {
        let _queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        workers.more.notify_all();
    }
    Hot(true)
}

impl Drop for Hot {
    fn drop(&mut self) {
        if self.0 {
            workers().hot.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// With [`hot`]: whether an idle helper is to stay awake.
fn stay_awake(workers: &Workers) -> bool {
    let most = passes_hot_us();
    most != 0
        && workers.hot.load(Ordering::Acquire) > 0
        && now_us().saturating_sub(workers.busy_at.load(Ordering::Relaxed)) < most
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (200 on > 8-thread CPUs, 0 on <= 8-thread CPUs unless given; 0: not
/// at all): asleep, a thread is woken in 50 us and more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| {
        std::env::var("VICTORY_WIDE_SPIN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| if crate::cores::spare_cpu_headroom() { 200 } else { 0 })
    });
    #[cfg(feature = "diagnostics")]
    let most = crate::ab::pick("VICTORY_WIDE_SPIN").map_or(most, |on| if on { 200 } else { 0 });
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many threads are kept for [`wide`] (`VICTORY_WIDE_THREADS`; default
/// `n / 4` clamped to `2..=6` — raising to `n / 2` over-subscribed 8-core hosts
/// alongside game, list, and relay threads in R9).
fn wide_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| {
        let asked = std::env::var("VICTORY_WIDE_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok());
        if let Some(n) = asked {
            let n = n.clamp(1, 32);
            tracing::info!(n, "threads kept for refreshes on several threads (VICTORY_WIDE_THREADS)");
            return n;
        }
        std::thread::available_parallelism().map_or(4, |n| n.get() / 4).clamp(2, 6)
    })
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
        hot: AtomicUsize::new(0),
        busy_at: AtomicU64::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let mut priority = crate::cores::Priority::new();
                let workers = WORKERS.get().expect("made above");
                loop {
                    priority.keep();
                    let job = 'found: loop {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0);
                        // While a submission is prepared: awake until work
                        // comes (`passes_hot_us`).
                        let mut turns = 0u32;
                        while workers.there.load(Ordering::Acquire) == 0 && stay_awake(workers) {
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                            turns = turns.wrapping_add(1);
                            if turns.is_multiple_of(16) {
                                std::thread::yield_now();
                            }
                        }
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(job) = jobs.pop_front() {
                            workers.there.fetch_sub(1, Ordering::AcqRel);
                            break 'found job;
                        }
                        if stay_awake(workers) {
                            continue;
                        }
                        jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        if let Some(job) = jobs.pop_front() {
                            workers.there.fetch_sub(1, Ordering::AcqRel);
                            break 'found job;
                        }
                        // (Woken by `hot`, or for a job another took.)
                    };
                    workers.busy_at.store(now_us(), Ordering::Relaxed);
                    let _working = crate::timeline::span("a job for another thread");
                    job();
                    workers.busy_at.store(now_us(), Ordering::Relaxed);
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    let wake = (jobs.len() - 1).min(wide_threads());
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back(Box::new(move || {
                job();
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    loop {
        let job = workers.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match job {
            Some(job) => {
                workers.there.fetch_sub(1, Ordering::AcqRel);
                job()
            }
            None => break,
        }
    }
    let waiting = std::time::Instant::now();
    spin(|| left.0.try_lock().is_ok_and(|n| *n == 0));
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    drop(n);
    WAITED.set(WAITED.get() + waiting.elapsed().as_nanos() as u64);
}

thread_local! {
    /// Nanoseconds this thread waited in [`wide`] for jobs others ran, with
    /// nothing of the pass left to take ([`waited_ns`]).
    static WAITED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// [`WAITED`] so far on this thread: a pass's wait is the difference around
/// it (the count of `crate::host`'s `join`).
#[allow(dead_code)]
pub(crate) fn waited_ns() -> u64 {
    WAITED.get()
}

/// How many threads [`wide`] keeps.
#[allow(dead_code)]
pub(crate) fn helpers() -> usize {
    wide_threads()
}

/// Puts `jobs` on the queue of the threads kept for [`wide`] and wakes as
/// many of them, without waiting and without this thread taking any: a pass
/// joined later (`crate::host`'s `join`, `VICTORY_REFRESH_JOIN=late`).
#[allow(dead_code)]
pub(crate) fn wide_spawn(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    if jobs.is_empty() {
        return;
    }
    let workers = workers();
    let wake = jobs.len().min(wide_threads());
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back(job);
        }
    }
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// Runs `a` on one of the kept [`wide`] worker threads while running `b` on
/// this thread, always waiting for `a` to finish before returning or unwinding.
/// If `wide_threads() == 0`, runs both sequentially.
pub(crate) fn wide_join<A: Send + 'static, B>(a: impl FnOnce() -> A + Send + 'static, b: impl FnOnce() -> B) -> (A, B) {
    if wide_threads() == 0 {
        return (a(), b());
    }
    let out: Arc<(Mutex<Option<std::thread::Result<A>>>, std::sync::Condvar)> =
        Arc::new((Mutex::new(None), std::sync::Condvar::new()));
    let out_w = out.clone();
    // `a` is taken by whichever comes first: a kept thread, or this one once
    // `b` is done (`VICTORY_WIDE_JOIN_INLINE=1`). Either way it runs once.
    let claim = Arc::new(Mutex::new(Some(a)));
    let claim_w = claim.clone();
    let workers = workers();
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        workers.there.fetch_add(1, Ordering::AcqRel);
        queue.push_back(Box::new(move || {
            let Some(a) = claim_w.lock().unwrap_or_else(|e| e.into_inner()).take() else {
                return;
            };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(a));
            let mut slot = out_w.0.lock().unwrap_or_else(|e| e.into_inner());
            *slot = Some(res);
            out_w.1.notify_one();
        }));
    }
    workers.more.notify_one();

    let b_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(b));

    if wide_join_inline() {
        let unclaimed = claim.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(a) = unclaimed {
            // No kept thread had started it: run it here rather than wait
            // for one to wake (the same order as with no kept threads).
            JOIN_INLINE[0].fetch_add(1, Ordering::Relaxed);
            let a_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(a));
            return match (a_res, b_res) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(e), _) | (_, Err(e)) => std::panic::resume_unwind(e),
            };
        }
        JOIN_INLINE[1].fetch_add(1, Ordering::Relaxed);
    }

    let waiting = std::time::Instant::now();
    spin(|| out.0.try_lock().is_ok_and(|s| s.is_some()));
    let mut slot = out.0.lock().unwrap_or_else(|e| e.into_inner());
    while slot.is_none() {
        slot = out.1.wait(slot).unwrap_or_else(|e| e.into_inner());
    }
    let a_res = slot.take().expect("wide_join produced result");
    drop(slot);
    WAITED.set(WAITED.get() + waiting.elapsed().as_nanos() as u64);

    match (a_res, b_res) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(e), _) | (_, Err(e)) => std::panic::resume_unwind(e),
    }
}

/// (`VICTORY_WIDE_JOIN_INLINE=1`, default off) Whether [`wide_join`] runs
/// its kept-thread half itself when no kept thread has started it by the
/// time its own half is done, instead of waiting for one to wake.
fn wide_join_inline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_JOIN_INLINE").is_some_and(|v| v == "1"))
}

/// [`wide_join`]s with `VICTORY_WIDE_JOIN_INLINE=1`: `[0]` run here (no kept
/// thread had started), `[1]` started by a kept thread.
static JOIN_INLINE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Takes [`JOIN_INLINE`]'s counts since the last call: (run here, by a kept thread).
pub(crate) fn wide_join_inline_counts() -> (u64, u64) {
    (JOIN_INLINE[0].swap(0, Ordering::Relaxed), JOIN_INLINE[1].swap(0, Ordering::Relaxed))
}

/// Calls `work` with every number under `n` on the kept [`wide`] threads and
/// this thread, without requiring `'static` on `work`.
pub(crate) fn wide_each_scoped(n: usize, work: &(dyn Fn(usize) + Sync)) {
    if n == 0 {
        return;
    }
    if n == 1 || wide_threads() == 0 {
        for i in 0..n {
            work(i);
        }
        return;
    }
    #[derive(Clone, Copy)]
    struct WorkPtr(*const (dyn Fn(usize) + Sync));
    // SAFETY: `work` is `Sync` and lives on the caller's stack until all worker
    // tasks complete and release `left` to 0 before this function returns.
    unsafe impl Send for WorkPtr {}
    unsafe impl Sync for WorkPtr {}

    // Erase the lifetime of `work`'s fat pointer while keeping its vtable.
    // SAFETY: `wide_each_scoped` waits for all workers before returning/unwinding.
    let ptr: *const (dyn Fn(usize) + Sync + 'static) = unsafe { std::mem::transmute(work as *const (dyn Fn(usize) + Sync)) };
    let ptr = WorkPtr(ptr);
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let panic_slot: Arc<Mutex<Option<Box<dyn std::any::Any + Send>>>> = Arc::new(Mutex::new(None));
    let threads = (wide_threads() + 1).min(n);
    let jobs = (0..threads)
        .map(|_| {
            let (next, panic_slot) = (next.clone(), panic_slot.clone());
            Box::new(move || {
                let p = ptr;
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        // SAFETY: caller stays blocked in `wide` until every job ends.
                        unsafe { (&*p.0)(i) };
                    }
                }));
                if let Err(e) = res {
                    let mut slot = panic_slot.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(e);
                    }
                }
            }) as Job
        })
        .collect();
    wide(jobs);
    if let Some(e) = panic_slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
        std::panic::resume_unwind(e);
    }
}

/// About this many bytes to a piece of work for [`wide`] (256 KiB so typical
/// 1.5-2 MB per-submission snapshots and card-send batches fan out across all workers).
const WIDE_JOB: usize = 256 << 10;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                Some(before) => (shadow.data as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    if unsafe {
                        crate::safecopy::differ(
                            (data + at) as *const u8,
                            (before + at) as *const u8,
                            n,
                        )
                    } {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Waits awake `us` microseconds.
    fn busy(us: u64) {
        let began = std::time::Instant::now();
        while (began.elapsed().as_micros() as u64) < us {
            std::hint::spin_loop();
        }
    }

    #[test]
    #[ignore = "benchmark"]
    fn pass_overhead() {
        const WORK: u64 = 20;
        const PASSES: usize = 400;
        let pieces = super::wide_threads() + 1;
        let load: usize = std::env::var("VICTORY_BENCH_LOAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy_threads: Vec<_> = (0..load)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut x = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for i in 0..10_000u64 {
                            x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(i));
                        }
                    }
                })
            })
            .collect();
        for (name, hot) in [("as before", 0), ("helpers hot", 2000)] {
            super::set_passes_hot(Some(hot));
            let _hot = super::hot();
            let mut took: Vec<f64> = Vec::with_capacity(PASSES);
            for _ in 0..PASSES {
                busy(300);
                let began = std::time::Instant::now();
                super::wide_each(pieces, |_| busy(WORK));
                took.push(began.elapsed().as_secs_f64() * 1e6 - WORK as f64);
            }
            took.sort_by(f64::total_cmp);
            let mean = took.iter().sum::<f64>() / PASSES as f64;
            println!(
                "{name} ({load} threads busy beside): {pieces} pieces of {WORK} us on {} threads and this one: beyond the work \
                 {mean:.1} us a pass in the mean, median {:.1}, p90 {:.1}; for 24 passes {:.2} ms",
                super::wide_threads(),
                took[PASSES / 2],
                took[PASSES * 9 / 10],
                mean * 24.0 / 1000.0
            );
        }
        super::set_passes_hot(None);
        stop.store(true, Ordering::Relaxed);
        busy_threads.into_iter().for_each(|t| t.join().unwrap());
    }

    /// With the helpers kept awake ([`super::hot`]), every job still runs
    /// once, and `wide` returns only when all have.
    #[test]
    fn hot_helpers_run_every_job() {
        super::set_passes_hot(Some(2000));
        let hot = super::hot();
        for n in [2usize, 3, 7, 40, 1000] {
            let done = Arc::new(AtomicUsize::new(0));
            let seen = done.clone();
            super::wide_each(n, move |_| {
                seen.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(done.load(Ordering::Relaxed), n);
        }
        drop(hot);
        super::set_passes_hot(None);
    }

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// Since the last frame-rate line, where [`Shadow::merge_under_writes`]'s
/// time went, in ns: 0 asking which pages were written, 1 finding the stale
/// ones, 2 waiting for the locks, 3 the pages compared (the wall time), 4
/// noting the runs; summed over threads: 5 reading title memory, 6 comparing
/// and putting in. Then 7 (unused), 8 stale pages, 9 calls.
pub(crate) static UNDER_NS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

fn under_ns(i: usize, since: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    UNDER_NS[i].fetch_add((now - since).as_nanos() as u64, Ordering::Relaxed);
    now
}

/// [`UNDER_NS`], taken.
pub(crate) fn under_stats() -> [u64; 10] {
    std::array::from_fn(|i| UNDER_NS[i].swap(0, Ordering::Relaxed))
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// Adds the time since it was made to [`UNDER_NS`]`[6]` when dropped.
struct Compared(std::time::Instant);

impl Drop for Compared {
    fn drop(&mut self) {
        under_ns(6, self.0);
    }
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if shadow_simd() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: processor has AVX2.
        return unsafe { changed_runs_avx2(now, was) };
    }
    changed_runs_scalar(now, was)
}

fn changed_runs_scalar(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// AVX2 byte-run differ (`VICTORY_SHADOW_SIMD=1`): skips equal stretches at
/// 128 bytes/iter and extracts exact differing runs at 32 bytes/iter via
/// `_mm256_cmpeq_epi8` + `_mm256_movemask_epi8` + `trailing_zeros`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn changed_runs_avx2(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let a = now.as_ptr();
    let b = was.as_ptr();
    let mut i = 0usize;
    while i < n {
        // Fast 128-byte equal-block skip (4×32 B vectors combined with AND).
        while i + 128 <= n {
            // SAFETY: `i + 128 <= n <= now.len(), was.len()`.
            let all_eq = unsafe {
                let e0 = _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(a.add(i).cast()),
                    _mm256_loadu_si256(b.add(i).cast()),
                );
                let e1 = _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(a.add(i + 32).cast()),
                    _mm256_loadu_si256(b.add(i + 32).cast()),
                );
                let e2 = _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(a.add(i + 64).cast()),
                    _mm256_loadu_si256(b.add(i + 64).cast()),
                );
                let e3 = _mm256_cmpeq_epi8(
                    _mm256_loadu_si256(a.add(i + 96).cast()),
                    _mm256_loadu_si256(b.add(i + 96).cast()),
                );
                _mm256_movemask_epi8(_mm256_and_si256(_mm256_and_si256(e0, e1), _mm256_and_si256(e2, e3)))
            };
            if all_eq != -1 {
                break;
            }
            i += 128;
        }
        // Locate first differing byte in 32-byte chunks.
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`.
            let eq = unsafe {
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_loadu_si256(a.add(i).cast()),
                    _mm256_loadu_si256(b.add(i).cast()),
                ))
            };
            let diff = !(eq as u32);
            if diff != 0 {
                i += diff.trailing_zeros() as usize;
                break;
            }
            i += 32;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        // Scan across the differing run in 32-byte chunks.
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`.
            let eq = unsafe {
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(
                    _mm256_loadu_si256(a.add(i).cast()),
                    _mm256_loadu_si256(b.add(i).cast()),
                ))
            } as u32;
            if eq != 0 {
                i += eq.trailing_zeros() as usize;
                break;
            }
            i += 32;
        }
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Title memory the title asked for write-combined (the console's 0x400
/// protection bit), as `[start, end)` ([`title_memory_write_combined`]).
static WRITE_COMBINED: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// The title asked for `[at, at + len)` write-combined: its CPU writes the
/// memory and does not read it.
pub fn title_memory_write_combined(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.push((at as u64, (at + len) as u64));
}

/// The title let go of `[at, at + len)` (`len` 0: of the allocation at `at`):
/// write-combined regions in it are forgotten.
pub(crate) fn write_combined_freed(at: usize, len: usize) {
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.retain(|&(from, to)| {
        if len == 0 {
            from != at
        } else {
            to <= at || from >= end
        }
    });
}

/// Whether all of `[start, start + len)` lies in write-combined title memory.
fn is_write_combined(start: u64, len: u64) -> bool {
    let all = WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner());
    all.iter().any(|&(from, to)| from <= start && start + len <= to)
}

#[cfg(test)]
thread_local! {
    static TEST_WC_NO_BACK: std::cell::Cell<Option<(bool, u64)>> = const { std::cell::Cell::new(None) };
}

/// Whether what shaders write into copies in the card's memory of
/// write-combined title memory stays on the card (`VICTORY_WC_NO_BACK=1`; off by default).
fn wc_no_back() -> bool {
    #[cfg(test)]
    if let Some((on, _)) = TEST_WC_NO_BACK.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1"))
}

/// The smallest copy whose shader writes [`wc_no_back`] leaves on the card,
/// in bytes (`VICTORY_WC_NO_BACK_MIN_KB`, 0 unset: all).
fn wc_no_back_min() -> u64 {
    #[cfg(test)]
    if let Some((_, min)) = TEST_WC_NO_BACK.with(std::cell::Cell::get) {
        return min;
    }
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) * 1024
    })
}

/// Bytes shaders were declared to write in write-combined copies and that
/// were left on the card ([`wc_no_back`]), since the last frame-rate line.
#[allow(dead_code)]
pub(crate) static WC_LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether a title buffer in write-combined memory gets one copy, in card
/// memory the CPU maps (`VICTORY_WC_BAR=1`; off by default).
fn wc_bar() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_BAR").is_some_and(|v| v == "1"))
}

/// A buffer of `size` bytes in card memory the CPU maps, for [`wc_bar`],
/// counted with the card sides of copies ([`card_limits`]).
fn wc_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let (_, most) = card_limits();
    if size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether [`Shadow::merge_under_writes`] puts the title's bytes into the
/// CPU's side of a copy in the card's memory as it compares, a block of 32
/// bytes where one of its words differs (`VICTORY_UNDER_FUSED=0`: as before).
fn under_fused() -> bool {
    crate::toggled!("VICTORY_UNDER_FUSED")
}

/// [`word_runs`], and every 32-byte block of `held` in which a word differs
/// takes `title`'s bytes (the words of the tail that differ, one by one):
/// `held` is `title` afterwards.
fn word_runs_put(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_put_avx2(title, held) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
    }
    runs
}

/// Zero-allocation variant of [`word_runs_put`] (`VICTORY_SUBMIT_FAST=1`):
/// appends `(base + from, base + from + len)` directly into `out` (coalescing
/// adjacent spans across page boundaries) and returns `(changed_bytes, runs_added)`.
fn word_runs_put_into(
    at: usize,
    base: usize,
    title: &[u8],
    held: &mut [u8],
    out: &mut Vec<(usize, usize)>,
) -> (u64, u64) {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4)
        && title.len().is_multiple_of(4)
        && title.len() == held.len()
        && std::arch::is_x86_feature_detected!("avx2")
    {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_put_avx2_into(base, title, held, out) };
    }
    let runs = dword_runs(at, title, held, 0);
    let mut bytes = 0u64;
    for &(r, m) in &runs {
        held[r..r + m].copy_from_slice(&title[r..r + m]);
        let (a, b) = (base + r, base + r + m);
        match out.last_mut() {
            Some((_, end)) if *end == a => *end = b,
            _ => out.push((a, b)),
        }
        bytes += m as u64;
    }
    (bytes, runs.len() as u64)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_put_avx2_into(
    base: usize,
    title: &[u8],
    held: &mut [u8],
    out: &mut Vec<(usize, usize)>,
) -> (u64, u64) {
    use std::arch::x86_64::*;
    let mut bytes = 0u64;
    let mut count = 0u64;
    let mut push = |from: usize, len: usize| {
        let (a, b) = (base + from, base + from + len);
        bytes += len as u64;
        match out.last_mut() {
            Some((_, end)) if *end == a => *end = b,
            _ => {
                out.push((a, b));
                count += 1;
            }
        }
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            let at = i + 32 * k;
            // SAFETY: inside both slices (`i + 256 <= n`).
            unsafe {
                let now = _mm256_loadu_si256(title.as_ptr().add(at).cast());
                let old = _mm256_loadu_si256(held.as_ptr().add(at).cast());
                let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
                if block != 0 {
                    _mm256_storeu_si256(held.as_mut_ptr().add(at).cast(), now);
                }
                differ |= u64::from(block) << (8 * k);
            }
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let ones = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * ones as usize);
            if first + ones >= 64 {
                break;
            }
            differ &= u64::MAX << (first + ones);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    (bytes, count)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_put_avx2(title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            let at = i + 32 * k;
            // SAFETY: inside both slices (`i + 256 <= n`).
            unsafe {
                let now = _mm256_loadu_si256(title.as_ptr().add(at).cast());
                let old = _mm256_loadu_si256(held.as_ptr().add(at).cast());
                let block = !_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(now, old))) as u8;
                if block != 0 {
                    _mm256_storeu_si256(held.as_mut_ptr().add(at).cast(), now);
                }
                differ |= u64::from(block) << (8 * k);
            }
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    let put = put_bytes(at, title, merged);
    crate::watch::told(&changed_spans(at, title, merged));
    put
}

/// The stretches of `merged` that differ from `title` (address, bytes), by 4 KiB: what
/// [`put_changed`] changed, for the journal. Nothing unless [`crate::watch::noting`].
fn changed_spans(at: usize, title: &[u8], merged: &[u8]) -> Vec<(usize, usize)> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    if !crate::watch::noting() {
        return spans;
    }
    for (k, (was, now)) in title.chunks(4096).zip(merged.chunks(4096)).enumerate() {
        if was != now {
            let from = at + k * 4096;
            match spans.last_mut() {
                Some(last) if last.0 + last.1 == from => last.1 += now.len(),
                _ => spans.push((from, now.len())),
            }
        }
    }
    spans
}

/// [`put_changed`], without telling the journal.
fn put_bytes(at: usize, title: &[u8], merged: &[u8]) -> usize {
    if crate::gpu_owned::any_owned() {
        crate::gpu_owned::demote_range(at, merged.len(), "put_bytes");
    }
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }

    #[test]
    fn word_runs_put_into_matches_word_runs_put_and_coalesces_pages() {
        let mut title = vec![0x11u8; 4096];
        let mut held_ref = vec![0x11u8; 4096];
        let mut held_new = vec![0x11u8; 4096];
        // Dirty words at start, middle, and across the 2048-byte page boundary.
        for &off in &[0usize, 4, 260, 2044, 2048, 2052, 4092] {
            title[off..off + 4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        }
        let mut expected = Vec::new();
        for page in 0..2 {
            let base = page * 2048;
            let runs = super::word_runs_put(base, &title[base..base + 2048], &mut held_ref[base..base + 2048]);
            for (a, len) in runs {
                let (lo, hi) = (base + a, base + a + len);
                match expected.last_mut() {
                    Some((_, end)) if *end == lo => *end = hi,
                    _ => expected.push((lo, hi)),
                }
            }
        }
        let mut got = Vec::new();
        let mut total_bytes = 0u64;
        for page in 0..2 {
            let base = page * 2048;
            let (b, _) = super::word_runs_put_into(base, base, &title[base..base + 2048], &mut held_new[base..base + 2048], &mut got);
            total_bytes += b;
        }
        assert_eq!(held_new, held_ref);
        assert_eq!(got, expected);
        assert_eq!(total_bytes, 28);
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_put_finds_the_word_runs_and_puts_the_title_in() {
        use super::{PAGE, word_runs_put};
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..300 {
            let n = [PAGE, 4096, 256, 260, 4, 0, 1000][round % 7];
            let held: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let mut title = held.clone();
            let changes = (next() % 600) as usize;
            for _ in 0..changes.min(n) {
                let at = (next() as usize) % n.max(1);
                let len = [1, 3, 4, 40, 300][(next() % 5) as usize].min(n - at);
                for b in &mut title[at..at + len] {
                    *b = b.wrapping_add(1 + (next() % 255) as u8);
                }
            }
            let want = word_runs(0, &title, &held);
            let mut merged = held.clone();
            let runs = word_runs_put(0, &title, &mut merged);
            assert_eq!(runs, want, "round {round}");
            assert_eq!(merged, title, "round {round}");
            assert!(runs.iter().filter(|r| r.1 > 256).count() <= n / 260 + 1, "round {round}");
        }
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        crate::gpu_owned::forget_shadow(self.id, self.start, self.len);
        crate::host::copies_changed();
        crate::host::copies_invalidated();
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        if self.exact_cap > 0 && !self.data.is_null() {
            recycle_exact(self.exact_cap, self.buffer.clone(), self.data, self.gpu);
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped {
            if window {
                // The bytes charged for it were its buffer's capacity, which
                // is more than its own when the pool handed back a bigger one
                // (`bar_cap`, `VICTORY_BAR_POOL_FIT=1`). Reusing it again
                // keeps exactly that charged; letting it go releases it.
                let cap = self.bar_cap.max(self.len);
                if self.data.is_null()
                    || !recycle_loose_bar(
                        cap,
                        self.buffer.clone(),
                        self.data,
                        self.retired.load(Ordering::Acquire),
                    )
                {
                    WINDOW_MAPPED_BYTES.fetch_sub(cap, Ordering::Relaxed);
                }
            } else {
                // A write-combined buffer's (`wc_bar`), counted with card sides.
                CARD_BYTES[0].fetch_sub(self.width(), Ordering::Relaxed);
            }
        }
        if let Some(card) = &mut self.card {
            let ready_now = self.retired.load(Ordering::Acquire);
            if let Some(sparse) = &card.sparse {
                if ready_now {
                    sparse.mark_retired();
                }
            } else if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if let Some(before) = card.before.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
                let hash_bytes = card_hash_bytes(card.size);
                CARD_BYTES[1].fetch_sub(hash_bytes, Ordering::Relaxed);
                crate::host::recycle_before_hash(hash_bytes, before);
            }
            if window
                && !self.mapped
                && !self.data.is_null()
                && let Some(staging) = card.staging.take()
            {
                recycle_loose_shared(self.len, staging, self.data, ready_now);
            }
        } else if window && !self.mapped && self.exact_cap == 0 && !self.data.is_null() {
            recycle_loose_shared(self.len, self.buffer.clone(), self.data, self.retired.load(Ordering::Acquire));
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.read().unwrap_or_else(|e| e.into_inner());
        let pages = copied.pages.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
/// Idle eviction timeout for local-VRAM BAR (`D3D12_HEAP_TYPE_GPU_UPLOAD`)
/// loose windows. Stays warm (`60 s` uncapped / `15 s` capped) while VRAM, BAR,
/// and OS commit have headroom; tightens when VRAM or BAR approaches saturation
/// OR when OS commit enters `Orange`/`Red` (since WDDM backs `GPU_UPLOAD`
/// allocations with Windows commit 1:1).
fn bar_idle_ms(vram: Option<(u64, u64)>, bar_used: u64, bar_most: u64) -> u64 {
    bar_idle_ms_for_tiers(
        vram,
        bar_used,
        bar_most,
        crate::host::vram_budget_cap().is_some(),
        crate::residency::commit_tier(),
    )
}

fn bar_idle_ms_for_tiers(
    vram: Option<(u64, u64)>,
    bar_used: u64,
    bar_most: u64,
    capped: bool,
    commit_tier: crate::residency::ResidencyTier,
) -> u64 {
    use crate::residency::ResidencyTier;
    let base = bar_idle_ms_for(vram, bar_used, bar_most, capped);
    let moderate_ms: u64 = if capped { 3_000 } else { 5_000 };
    let high_ms: u64 = if capped { 1_000 } else { 2_000 };
    match commit_tier {
        ResidencyTier::Red => base.min(high_ms),
        ResidencyTier::Orange => base.min(moderate_ms),
        ResidencyTier::Yellow | ResidencyTier::Green => base,
    }
}

fn bar_idle_ms_for(vram: Option<(u64, u64)>, bar_used: u64, bar_most: u64, capped: bool) -> u64 {
    let warm_ms: u64 = if capped { 15_000 } else { 60_000 };
    let moderate_ms: u64 = if capped { 3_000 } else { 5_000 };
    let high_ms: u64 = if capped { 1_000 } else { 2_000 };
    let vram_high = vram.is_some_and(|(budget, used)| budget > 0 && used.saturating_mul(10) >= budget.saturating_mul(8));
    let bar_high = bar_most > 0 && bar_used.saturating_mul(10) >= bar_most.saturating_mul(9);
    if vram_high || bar_high {
        return high_ms;
    }
    let vram_mod = vram.is_some_and(|(budget, used)| budget > 0 && used.saturating_mul(10) >= budget.saturating_mul(7));
    let bar_mod = bar_most > 0 && bar_used.saturating_mul(4) >= bar_most.saturating_mul(3);
    if vram_mod || bar_mod {
        return moderate_ms;
    }
    warm_ms
}

pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let ram_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let bar_ms = bar_idle_ms(
            host().and_then(|h| h.video_memory()).map(|[budget, used, ..]| (budget, used)),
            WINDOW_MAPPED_BYTES.load(Ordering::Relaxed),
            window_mapped_most(),
        );
        let sparse_ms = match crate::residency::tier() {
            crate::residency::ResidencyTier::Green => 15_000,
            crate::residency::ResidencyTier::Yellow => 5_000,
            crate::residency::ResidencyTier::Orange => 2_000,
            crate::residency::ResidencyTier::Red => 1_000,
        };
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                let idle_ms = if s.is_sparse() {
                    sparse_ms
                } else if s.mapped {
                    bar_ms
                } else {
                    ram_ms
                };
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        idle.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    if !gone.is_empty() {
        crate::host::copies_changed();
        crate::host::copies_invalidated();
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // `retire` waits until every in-flight submission completes before
        // dropping `shadow`, so `Shadow::drop` does not need a second quarantine.
        shadow.retired.store(true, Ordering::Release);
        shadow.mark_stale();
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
#[cfg(feature = "diagnostics")]
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether this copy is a loose window outside a title buffer.
    pub(crate) fn is_window(&self) -> bool {
        self.window
    }

    /// Whether the 64 KiB piece starting at `piece_va` has already been copied
    /// from title RAM to this shadow at least once (so VRAM holds valid initial
    /// bytes before promoting to Class 2 GPU-resident ownership).
    #[cfg(test)]
    pub(crate) fn has_initialized_piece(&self, piece_va: usize) -> bool {
        self.copied_at_piece(piece_va) != 0
    }

    /// Fast lock-free check: whether this shadow currently has any Class 2
    /// GPU-owned 64 KiB blocks.
    #[inline]
    pub(crate) fn has_owned(&self) -> bool {
        self.owned_blocks.load(Ordering::Acquire) != 0
    }

    #[inline]
    pub(crate) fn add_owned_blocks(&self, n: usize) {
        self.owned_blocks.fetch_add(n, Ordering::Release);
    }

    #[inline]
    pub(crate) fn sub_owned_blocks(&self, n: usize) {
        let _ = self.owned_blocks.fetch_update(Ordering::Release, Ordering::Acquire, |cur| {
            Some(cur.saturating_sub(n))
        });
    }

    /// Returns the write-watch asking timestamp at which the 64 KiB piece
    /// containing `piece_va` was last verified/copied from title RAM (`0` if never).
    pub(crate) fn copied_at_piece(&self, piece_va: usize) -> u64 {
        let base = self.start as usize / PAGE;
        let idx = (piece_va / PAGE).saturating_sub(base);
        let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
        let page_at = copied.pages.get(idx).copied().unwrap_or(0);
        page_at.max(copied.ranged(piece_va, piece_va.saturating_add(PAGE)))
    }

    /// Returns the timestamp at which the specific 64 KiB page containing
    /// `piece_va` was last *actually written and copied* from title RAM
    /// (excluding `copied.ranged` whole-range sweep timestamps so quiet blocks
    /// are distinguished from CPU-written blocks during Class 2 warmup).
    pub(crate) fn page_copied_at(&self, piece_va: usize) -> u64 {
        let base = self.start as usize / PAGE;
        let idx = (piece_va / PAGE).saturating_sub(base);
        self.copied
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .pages
            .get(idx)
            .copied()
            .unwrap_or(0)
    }

    /// Calls `f(block, copied_at, page_at)` for each `64 KiB` block in
    /// `[first_block, last_block)` where `!skip(block)` while holding
    /// `self.copied` read lock ONCE.
    pub(crate) fn for_each_copied_piece(
        &self,
        first_block: usize,
        last_block: usize,
        skip: impl Fn(usize) -> bool,
        mut f: impl FnMut(usize, u64, u64),
    ) {
        let base = self.start as usize / PAGE;
        let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
        for block in first_block..last_block {
            if skip(block) {
                continue;
            }
            let va = block * PAGE;
            let idx = block.saturating_sub(base);
            let page_at = copied.pages.get(idx).copied().unwrap_or(0);
            let copied_at = page_at.max(copied.ranged(va, va.saturating_add(PAGE)));
            f(block, copied_at, page_at);
        }
    }

    /// Whether this shadow's title memory is tracked by write-watch or read-only guards.
    pub(crate) fn is_watched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) != NOT_WATCHED
    }

    /// Whether this shadow's title memory uses read-only view guards (`GUARDED`).
    pub(crate) fn is_guarded(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == GUARDED
    }

    /// Whether this shadow is backed by a Phase 2 (`sparse_buf`) reserved buffer.
    #[inline]
    pub(crate) fn is_sparse(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.sparse.is_some())
    }

    /// Physical GPU tile bytes currently mapped for a sparse shadow (0 if not sparse).
    pub(crate) fn sparse_mapped_bytes(&self) -> u64 {
        self.card
            .as_ref()
            .and_then(|c| c.sparse.as_ref())
            .map_or(0, crate::sparse_buf::SparseBuf::mapped_bytes)
    }

    /// Commits any `64 KiB` CPU pages overlapping `[offset, offset + len)` in a
    /// sparse shadow's `SparseMirror`. Immediate no-op (`true`) for non-sparse shadows.
    #[inline]
    fn ensure_sparse_cpu(&self, offset: usize, len: usize) -> bool {
        match self.card.as_ref().and_then(|c| c.sparse_mirror.as_ref()) {
            Some(mirror) => mirror.ensure_committed(offset, len),
            None => true,
        }
    }

    /// Read-only check: whether every `64 KiB` page overlapping `[offset, offset + len)`
    /// is already committed in `SparseMirror` (always `true` for non-sparse shadows).
    #[inline]
    fn is_sparse_cpu_committed(&self, offset: usize, len: usize) -> bool {
        let Some(mirror) = self.card.as_ref().and_then(|c| c.sparse_mirror.as_ref()) else {
            return true;
        };
        if len == 0 {
            return true;
        }
        let end = offset.saturating_add(len).min(self.len as usize);
        if offset >= end {
            return true;
        }
        let first = offset / crate::sparse_buf::TILE_BYTES;
        let last = (end - 1) / crate::sparse_buf::TILE_BYTES;
        (first..=last).all(|t| mirror.is_tile_committed(t))
    }

    /// Splits `ranges` at `64 KiB` tile boundaries into `(committed, uncommitted)`
    /// against `SparseMirror` so `send::take` never dereferences an uncommitted
    /// `PAGE_NOACCESS` sparse mirror page under host OOM.
    pub(crate) fn filter_committed_sparse_ranges(
        &self,
        ranges: Vec<(usize, usize)>,
    ) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let Some(mirror) = self.card.as_ref().and_then(|c| c.sparse_mirror.as_ref()) else {
            return (ranges, Vec::new());
        };
        let tile_bytes = crate::sparse_buf::TILE_BYTES;
        let len = self.len as usize;
        let mut ready = Vec::new();
        let mut failed = Vec::new();
        for (a, b) in ranges {
            let mut pos = a.min(len);
            let end = b.min(len);
            while pos < end {
                let tile = pos / tile_bytes;
                let next = ((tile + 1) * tile_bytes).min(end);
                if mirror.is_tile_committed(tile) {
                    ready.push((pos, next));
                } else {
                    failed.push((pos, next));
                }
                pos = next;
            }
        }
        (joined(ready), joined(failed))
    }

    /// Expands any dirty sub-ranges touching unmapped GPU tiles of a sparse
    /// shadow to full `64 KiB` tile boundaries (and commits their zero-padded
    /// CPU `SparseMirror` pages) so recycled GPU tiles never expose stale bytes.
    /// Returns `(ready_committed, failed_uncommitted)`.
    fn expand_unmapped_sparse_ranges(
        &self,
        mut ranges: Vec<(usize, usize)>,
    ) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let Some(sparse) = self.card.as_ref().and_then(|c| c.sparse.as_ref()) else {
            return (ranges, Vec::new());
        };
        let unmapped = sparse.unmapped_tile_ranges(&ranges, self.len as usize);
        if !unmapped.is_empty() {
            for &(a, b) in &unmapped {
                let _ = self.ensure_sparse_cpu(a, b - a);
            }
            ranges.extend(unmapped);
            ranges = joined(ranges);
        }
        self.filter_committed_sparse_ranges(ranges)
    }

    /// For shader-write ranges declared in title address space on a sparse
    /// shadow: returns full-`64 KiB` shadow-offset ranges for any tiles not yet
    /// mapped on the GPU whose CPU mirror pages committed cleanly so
    /// `card_before()` maps and zero-uploads them before shaders write to them.
    pub(crate) fn unmapped_sparse_declared_ranges(&self, declared: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let Some(sparse) = self.card.as_ref().and_then(|c| c.sparse.as_ref()) else {
            return Vec::new();
        };
        let mut offsets: Vec<(usize, usize)> = Vec::new();
        for &(a, b) in declared {
            let (from, to) = self.inside(a, b.saturating_sub(a));
            if from < to {
                offsets.push((from, to));
            }
        }
        if offsets.is_empty() {
            return Vec::new();
        }
        let unmapped = sparse.unmapped_tile_ranges(&offsets, self.len as usize);
        for &(a, b) in &unmapped {
            let _ = self.ensure_sparse_cpu(a, b - a);
        }
        self.filter_committed_sparse_ranges(unmapped).0
    }

    /// Returns any `64 KiB` tile ranges inside `ranges` that remain unmapped
    /// on the GPU (e.g. after a partial `take_tiles()` failure under VRAM pressure).
    pub(crate) fn unmapped_sparse_in(&self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        match self.card.as_ref().and_then(|c| c.sparse.as_ref()) {
            Some(sparse) => sparse.unmapped_tile_ranges(ranges, self.len as usize),
            None => Vec::new(),
        }
    }

    /// Splits `ranges` at `64 KiB` tile boundaries into `(already_gpu_mapped, unmapped_gpu)`
    /// so `Host::card_before` skips copying unmappable ranges into `send` buffers
    /// when `sparse_buf::can_allocate_tiles()` is false.
    pub(crate) fn split_mapped_sparse_ranges(
        &self,
        ranges: Vec<(usize, usize)>,
    ) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let Some(sparse) = self.card.as_ref().and_then(|c| c.sparse.as_ref()) else {
            return (ranges, Vec::new());
        };
        let tile_bytes = crate::sparse_buf::TILE_BYTES;
        let len = self.len as usize;
        let mut mapped = Vec::new();
        let mut unmapped = Vec::new();
        for (a, b) in ranges {
            let mut pos = a.min(len);
            let end = b.min(len);
            while pos < end {
                let tile = pos / tile_bytes;
                let next = ((tile + 1) * tile_bytes).min(end);
                if sparse.is_tile_mapped(tile) {
                    mapped.push((pos, next));
                } else {
                    unmapped.push((pos, next));
                }
                pos = next;
            }
        }
        (joined(mapped), joined(unmapped))
    }

    /// Re-queues `ranges` into `card.dirty` for retry on the next submission.
    pub(crate) fn requeue_dirty(&self, ranges: Vec<(usize, usize)>) {
        if !ranges.is_empty() {
            self.card_changed_runs(ranges.into_iter());
        }
    }

    /// Records `ranges` as sent at queue sequence `sent_as` under `relay` so
    /// deferred merges never drop newly added sparse-init uploads.
    pub(crate) fn card_note_sent(&self, sent_as: u64, ranges: &[(usize, usize)]) {
        if !relay() || ranges.is_empty() {
            return;
        }
        if let Some(card) = &self.card {
            let fetched = RELAY_FETCHED.load(Ordering::Acquire);
            let mut sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            sent.forget(fetched);
            sent.note_joined(sent_as, ranges.to_vec());
        }
    }

    /// Maps all `64 KiB` GPU tiles overlapping `ranges` on `queue` ahead of
    /// `CopyBufferRegion` / shader execution.
    pub(crate) fn ensure_sparse_gpu_mapped(
        &self,
        queue: &windows::Win32::Graphics::Direct3D12::ID3D12CommandQueue,
        device: &windows::Win32::Graphics::Direct3D12::ID3D12Device,
        ranges: &[(usize, usize)],
    ) -> usize {
        match self.card.as_ref().and_then(|c| c.sparse.as_ref()) {
            Some(sparse) => sparse.ensure_tiles_mapped(queue, device, &self.buffer, ranges),
            None => 0,
        }
    }

    /// Updates the CPU-side mirror (`self.data`) for a demoted 64 KiB Class 2
    /// piece with authoritative bytes pulled from VRAM and marks its `copied`
    /// entry stale so any subsequent CPU write is detected and diff-uploaded.
    pub(crate) fn write_cpu_mirror_and_invalidate(&self, offset: usize, bytes: &[u8]) {
        if !self.data.is_null()
            && offset.saturating_add(bytes.len()) <= self.len as usize
            && self.ensure_sparse_cpu(offset, bytes.len())
        {
            // SAFETY: `offset..offset+bytes.len()` lies inside `self.data`, and
            // `gpu_owned` keeps this 64 KiB block excluded from `Shadow::update`
            // until after this method returns.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(offset), bytes.len());
            }
            self.changed(offset, offset + bytes.len());
            self.note_landing(offset, offset + bytes.len());
        }
        self.invalidate_copied_piece(offset);
    }

    /// Marks the 64 KiB piece at `offset` stale in `self.copied` so the next
    /// refresh inspects title RAM for any CPU writes after Class 2 demotion.
    pub(crate) fn invalidate_copied_piece(&self, offset: usize) {
        let va = (self.start as usize).saturating_add(offset);
        let base = self.start as usize / PAGE;
        let idx = (va / PAGE).saturating_sub(base);
        let mut copied = self.copied.write().unwrap_or_else(|e| e.into_inner());
        if crate::host::fast::refresh_shortcuts() {
            self.refresh_floor.record(0, 0, 0);
        }
        if let Some(slot) = copied.pages.get_mut(idx) {
            *slot = 0;
        }
        for r in &mut copied.ranged {
            if r.0 < va.saturating_add(PAGE) && r.1 > va {
                *r = (0, 0, 0);
            }
        }
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heap, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    /// Cached GPU virtual address of `self.buffer` (avoids repeated COM calls).
    #[inline]
    pub(crate) fn buffer_gpu(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.buffer_gpu.get_or_init(|| unsafe { self.buffer.GetGPUVirtualAddress() })
    }

    /// Whether `self.buffer` was created with `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`.
    #[inline]
    pub(crate) fn uav_allowed(&self) -> bool {
        *self.uav_ok.get_or_init(|| {
            // SAFETY: a live buffer.
            let flags = unsafe { self.buffer.GetDesc() }.Flags;
            flags.0 & windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
        })
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        crate::host::copies_changed();
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer_gpu: Default::default(),
            uav_ok: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copied: RwLock::new(CopiedState::new(pages as usize)),
            refresh_floor: RefreshFloor::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            has_pending: Default::default(),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            wc: AtomicU8::new(0),
            mapped: false,
            place: None,
            small_staging: None,
            exact_cap: 0,
            bar_cap: 0,
            retired: Default::default(),
            stale: Default::default(),
            owned_blocks: std::sync::atomic::AtomicUsize::new(0),
            announced: AnnouncedWrites::new(),
        }
    }

    /// Enrolls this shadow in announcement-driven uploads
    /// (`VICTORY_ANNOUNCE_UPLOADS=1`) if it belongs to the verified
    /// CPU-written write-combined buffer class (not placed in-place and never
    /// declared as a shader write target).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn enroll_announced(&self) -> bool {
        if self.place.is_some()
            || !self.write_combined()
            || self.written.load(Ordering::Relaxed)
            || self.has_pending.load(Ordering::Acquire)
        {
            return false;
        }
        self.announced.enroll();
        true
    }

    /// Announces a CPU write to `[address, address + len)` on an enrolled
    /// write-combined buffer so the next refresh uploads only the exact
    /// announced byte span instead of scanning write-watch pages.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn announce_write(&self, address: usize, len: usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from < to {
            self.announced.announce(from, to);
        }
    }

    /// Marks this shadow as no longer present in active lookup tables, and
    /// bumps `copies_invalidated` AFTER the Release store so any reader that
    /// loads the new `copies_invalidated_epoch()` with Acquire is guaranteed
    /// to observe `is_stale() == true`.
    #[inline]
    pub(crate) fn mark_stale(&self) {
        self.stale.store(true, Ordering::Release);
        crate::host::copies_invalidated();
    }

    /// Whether this shadow has been removed from active lookup tables.
    #[inline]
    pub(crate) fn is_stale(&self) -> bool {
        self.stale.load(Ordering::Acquire)
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            list.forget_constant_producer(address as usize, len.min(self.left(address)) as usize);
            return;
        }
        let len = len.min(self.left(address));
        if len == 0 {
            return;
        }
        // Write-combined title memory (`VICTORY_WC_NO_BACK=1` for card copies,
        // and `VICTORY_WC_BAR` mapped copies): skip only the final CPU readback
        // (`wc_no_readback`) while STILL calling `list.defer_gpu_write()` so
        // same-list compute->CBV `constant_producers` and in-flight `pending`
        // protection against CPU sibling-page clobbering (`copy_stale`) stay
        // intact.
        let wc_skip = self.wc_no_readback();
        // Console GPU-read-only sub-regions (e.g. 0x8404 CPU constant/table ring
        // packed inside a 174 MiB mixed pool) cannot be written by shaders; trim
        // them out so only the GPU-RW sub-ranges enter pending/card_steps/land.
        if crate::gpu_ro::enabled() {
            let from = address as usize;
            let to = from.saturating_add(len as usize);
            if crate::gpu_ro::overlaps(from, to) {
                let mut any = false;
                let mut writable_bytes = 0u64;
                for (a, b) in crate::gpu_ro::writable_parts(from, to) {
                    any = true;
                    writable_bytes += (b - a) as u64;
                    list.defer_gpu_write(self, a, b - a);
                }
                if any {
                    self.written.store(true, Ordering::Relaxed);
                    if wc_skip {
                        WC_LEFT.fetch_add(writable_bytes, Ordering::Relaxed);
                    }
                }
                return;
            }
        }
        self.written.store(true, Ordering::Relaxed);
        if wc_skip {
            WC_LEFT.fetch_add(len, Ordering::Relaxed);
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Combines [`Shadow::refresh`] and [`Shadow::gpu_writes`] under one
    /// `list.deferred()` lock in the common path (`VICTORY_THIN_FAST=1`).
    pub(crate) fn refresh_and_gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let clamped = len.min(self.start + self.len - address);
        if self.place.is_some()
            || clamped == 0
            || (crate::gpu_ro::enabled()
                && crate::gpu_ro::overlaps(address as usize, (address as usize).saturating_add(clamped as usize)))
        {
            self.refresh(list, address, len);
            self.gpu_writes(list, address, len);
            return;
        }
        let wc_skip = self.wc_no_readback();
        self.written.store(true, Ordering::Relaxed);
        self.announced.disable();
        if wc_skip {
            WC_LEFT.fetch_add(clamped, Ordering::Relaxed);
        }
        list.defer_refresh_and_gpu_write(self, address as usize, clamped as usize);
    }

    /// Whether shader writes into this copy stay on the card without being
    /// copied back into CPU title memory (`VICTORY_WC_NO_BACK=1` for large
    /// card copies, or `VICTORY_WC_BAR` mapped non-window copies whose title
    /// memory is write-combined).
    fn wc_no_readback(&self) -> bool {
        (self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min() || self.mapped && !self.window)
            && self.write_combined()
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// ([`title_memory_write_combined`]); found once.
    fn write_combined(&self) -> bool {
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let wc = is_write_combined(self.start, self.len);
                self.wc.store(if wc { 2 } else { 1 }, Ordering::Relaxed);
                if wc {
                    tracing::info!(
                        start = format_args!("{:#x}", self.start),
                        len = format_args!("{:#x}", self.len),
                        "write-combined title memory: what shaders write in its copy is not copied back (VICTORY_WC_NO_BACK)"
                    );
                }
                wc
            }
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        self.announced.disable();
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory (or write-combined no-readback): no snapshot.
        // `pending`/`has_pending`/`flights` still guard against CPU clobbering
        // while the GPU write is in flight.
        if self.card.is_some() || self.wc_no_readback() {
            pending.push(range);
            self.has_pending.store(true, Ordering::Release);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        self.has_pending.store(true, Ordering::Release);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.data.add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.data as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.data.add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() || self.wc_no_readback() {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
            crate::access::census::count(crate::access::census::Looked::Compared, self.start as usize + from, to - from);
        }
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || self.wc_no_readback() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.data as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| parallel_compare_cut(start, from, to, threads, i);
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if pending.is_empty() {
            self.has_pending.store(false, Ordering::Release);
        }
        if !pending.is_empty() || self.card.is_some() || self.wc_no_readback() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.has_pending.load(Ordering::Acquire)
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        if !self.has_pending.load(Ordering::Acquire) {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        // Class 2 GPU-owned 64 KiB pieces stay authoritative in VRAM (CPU RAM
        // is PAGE_NOACCESS), so title RAM cannot be newer there.
        if self.has_owned() && crate::gpu_owned::any_in(from, to) {
            let mut filtered = Vec::new();
            for (a, e) in busy {
                filtered.extend(crate::gpu_owned::unowned_subranges(a, e));
            }
            if filtered.is_empty() {
                return false;
            }
            if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
                return true;
            }
            let base = start / PAGE;
            let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
            return filtered.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
                Some((_, written)) => !stale_pages_in(base, &copied.pages, a, e, &written).is_empty(),
                None => true,
            });
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied.pages, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        if !self.has_pending.load(Ordering::Acquire) {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        // Mirror `stale_under_writes`: skip Class 2 GPU-owned 64 KiB pieces so
        // merging an adjacent CPU-written slice never reads/demotes thousands
        // of GPU-only pieces synchronously via `read_into`.
        let busy = if self.has_owned() && crate::gpu_owned::any_in(from, to) {
            let mut filtered = Vec::with_capacity(busy.len());
            for (a, e) in busy {
                filtered.extend(crate::gpu_owned::unowned_subranges(a, e));
            }
            if filtered.is_empty() {
                return false;
            }
            filtered
        } else {
            busy
        };
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        UNDER_NS[9].fetch_add(1, Ordering::Relaxed);
        for (a, e) in busy {
            let t = std::time::Instant::now();
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. Under `VICTORY_SUBMIT_FAST=1`, try the floor-based
            // `writes_named` fast path first so unchanged ranges return in O(1)
            // via `super_max` without allocating/walking all historical pages.
            let (now, stale) = if crate::host::submit_fast() {
                let ranged = self.copied.read().unwrap_or_else(|e| e.into_inner()).ranged(a, e);
                if ranged > 0 {
                    let Some(ans) = crate::watch::writes_named(a, e, true, ranged, false) else {
                        note_stale(1);
                        return true;
                    };
                    let t = under_ns(0, t);
                    let stale = if let Some(named) = ans.named {
                        if named.is_empty() {
                            Vec::new()
                        } else {
                            let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
                            let r = copied.ranged(a, e);
                            let mut out = Vec::new();
                            for (page, write) in named {
                                if write > copied.pages[page - base].max(r) {
                                    out.push(page);
                                }
                            }
                            out
                        }
                    } else {
                        let written = ans.all.unwrap_or_else(|| crate::watch::writes_known(a, e));
                        let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
                        stale_pages_in(base, &copied.pages, a, e, &written)
                    };
                    UNDER_NS[8].fetch_add(stale.len() as u64, Ordering::Relaxed);
                    let _ = under_ns(1, t);
                    (ans.now, stale)
                } else {
                    let Some((now, written)) = crate::watch::writes(a, e, true) else {
                        note_stale(1);
                        return true;
                    };
                    let t = under_ns(0, t);
                    let stale: Vec<usize> = {
                        let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
                        stale_pages_in(base, &copied.pages, a, e, &written)
                    };
                    UNDER_NS[8].fetch_add(stale.len() as u64, Ordering::Relaxed);
                    let _ = under_ns(1, t);
                    (now, stale)
                }
            } else {
                let Some((now, written)) = crate::watch::writes(a, e, true) else {
                    note_stale(1);
                    return true;
                };
                let t = under_ns(0, t);
                let stale: Vec<usize> = {
                    let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
                    stale_pages_in(base, &copied.pages, a, e, &written)
                };
                UNDER_NS[8].fetch_add(stale.len() as u64, Ordering::Relaxed);
                let _ = under_ns(1, t);
                (now, stale)
            };
            let t = std::time::Instant::now();
            if stale.is_empty() {
                continue;
            }
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                self.data as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            let t = under_ns(2, t);
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            let t = under_ns(3, t);
            *runs_left = left.into_inner().max(0) as usize;
            let mut taken = Vec::new();
            let mut changed: Vec<(usize, usize)> = Vec::new();
            let (mut runs_in, mut bytes_in) = (0u64, 0u64);
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                runs_in += runs.len() as u64;
                bytes_in += runs.iter().map(|r| r.1 as u64).sum::<u64>();
                if self.card.is_some() {
                    changed.extend(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                }
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            MERGED[1].fetch_add(runs_in, Ordering::Relaxed);
            MERGED[2].fetch_add(bytes_in, Ordering::Relaxed);
            self.card_changed_runs(changed.into_iter());
            drop(before);
            drop(merging);
            {
                let mut copied = self.copied.write().unwrap_or_else(|e| e.into_inner());
                for page in taken {
                    if let Some(at) = copied.pages.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
            under_ns(4, t);
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            let t = std::time::Instant::now();
            if !crate::host::read_into(lo as *const u8, title) {
                return Ok(None);
            }
            let t = under_ns(5, t);
            let _compared = Compared(t);
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            if self.card.is_some() && !self.ensure_sparse_cpu(at, n) {
                return Ok(None);
            }
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                let most = (n / 260 + 1) as i64;
                let fused = crate::host::words_under()
                    && under_fused()
                    && !crate::host::upcheck::on()
                    && at.is_multiple_of(4)
                    && lo.is_multiple_of(4)
                    && n.is_multiple_of(4)
                    && {
                        if left.fetch_sub(most, Ordering::Relaxed) >= most {
                            true
                        } else {
                            left.fetch_add(most, Ordering::Relaxed);
                            false
                        }
                    };
                let runs = if fused {
                    word_runs_put(lo, title, held)
                } else if crate::host::words_under() {
                    word_runs(lo, title, held)
                } else {
                    changed_runs(title, held)
                };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if fused {
                    debug_assert!(copies <= most);
                    left.fetch_add(most - copies, Ordering::Relaxed);
                    return Ok(Some(runs));
                }
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.data.add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        self.update_as(address, len, named::mode())
    }

    /// [`Shadow::update`], the pages to look at chosen as `mode` says
    /// (`VICTORY_REFRESH_NAMED`).
    pub(crate) fn update_as(&self, address: usize, len: usize, mode: named::Mode) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        if self.has_pending.load(Ordering::Acquire) {
            let mut busy: Vec<(usize, usize)> = self
                .pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .copied()
                .filter(|&(a, e)| a < to && e > from)
                .collect();
            if !busy.is_empty() {
                busy.sort_unstable();
                let (mut at, mut bytes) = (from, 0);
                for (a, e) in busy {
                    if a > at {
                        bytes += self.update_free(at, a, mode);
                    }
                    at = at.max(e);
                }
                if at < to {
                    bytes += self.update_free(at, to, mode);
                }
                return bytes;
            }
        }
        self.update_free(from, to, mode)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if announce_uploads() && self.announced.is_enrolled() {
            return !self.announced.has_dirty();
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // Around ranges shaders are writing the refresh asks gap by gap.
        let writing = if self.has_pending.load(Ordering::Acquire) {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            crate::host::fast::items::mark(crate::host::fast::items::Mark::PendingTaken);
            pending.iter().any(|&(a, e)| a < to && e > from)
        } else {
            #[cfg(feature = "diagnostics")]
            crate::host::fast::items::mark(crate::host::fast::items::Mark::PendingTaken);
            false
        };
        #[cfg(feature = "diagnostics")]
        crate::host::fast::items::mark(crate::host::fast::items::Mark::PendingLeft);
        if writing {
            return false;
        }
        let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        crate::host::fast::items::mark(crate::host::fast::items::Mark::CopiedTaken);
        #[cfg(feature = "diagnostics")]
        crate::host::fast::items::mark(crate::host::fast::items::Mark::RangedTaken);
        let ranged = copied.ranged(from, to);
        #[cfg(feature = "diagnostics")]
        crate::host::fast::items::mark(crate::host::fast::items::Mark::RangedLeft);
        let same = crate::watch::nothing_new(from, to, start / PAGE, &copied.pages, ranged);
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
            crate::access::census::count(crate::access::census::Looked::Checked, from, to - from);
        }
        same
    }

    /// Lock-order-safe pre-check for batched `nothing_new` (`VICTORY_FAST_PREP=1`).
    /// Acquires and releases `self.copied` before returning so callers can batch
    /// `JOURNAL.read()` across a claim block without ever inverting lock order.
    pub(crate) fn nothing_new_prep(&self, address: usize, len: usize) -> NothingNewPrep {
        if self.place.is_some() {
            return NothingNewPrep::Clean;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return NothingNewPrep::Clean;
        }
        if announce_uploads() && self.announced.is_enrolled() {
            return if self.announced.has_dirty() {
                NothingNewPrep::Dirty
            } else {
                NothingNewPrep::Clean
            };
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return NothingNewPrep::Dirty;
        }
        if self.has_pending.load(Ordering::Acquire) {
            let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if pending.iter().any(|&(a, e)| a < to && e > from) {
                return NothingNewPrep::Dirty;
            }
        }
        let base = start / PAGE;
        let (first, last) = (from / PAGE, to.div_ceil(PAGE));
        let copied = self.copied.read().unwrap_or_else(|e| e.into_inner());
        let Some(taken) = first.checked_sub(base).and_then(|off| copied.pages.get(off..last - base)) else {
            return NothingNewPrep::Dirty;
        };
        let ranged = copied.ranged(from, to);
        if ranged != 0 {
            return NothingNewPrep::CheckFloor { from, to, floor: ranged };
        }
        if taken.len() <= 32 {
            let mut min_at = u64::MAX;
            for &at in taken {
                if at == 0 {
                    return NothingNewPrep::Dirty;
                }
                if at < min_at {
                    min_at = at;
                }
            }
            if min_at != u64::MAX {
                return NothingNewPrep::CheckFloor { from, to, floor: min_at };
            }
        }
        NothingNewPrep::Fallback
    }

    /// Same watch proof as `nothing_new_prep`, with a previously copied byte
    /// span as the floor. A miss leaves all decisions to the usual refresh.
    /// Takes no shadow lock, so callers may hold the journal across a batch.
    pub(crate) fn refresh_floor_clean(&self, from: usize, to: usize, journal: &crate::watch::JournalRead) -> bool {
        let from = from.max(self.start as usize);
        let to = to.min((self.start + self.len) as usize);
        if self.place.is_some() || from >= to {
            return true;
        }
        if announce_uploads() && self.announced.is_enrolled() {
            return !self.announced.has_dirty();
        }
        let Some((sequence, floor)) = self.refresh_floor.get(from, to) else {
            return false;
        };
        matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
            && !self.has_pending.load(Ordering::Acquire)
            && !self.has_owned()
            && crate::watch::nothing_new_floor(journal, from, to, floor)
            && self.refresh_floor.unchanged(sequence)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize, mode: named::Mode) -> usize {
        if announce_uploads() && self.announced.is_enrolled() {
            return self.update_announced(from, to);
        }
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            // A single watch page has at most one journal entry. Take that
            // page's answer directly instead of looking up a copied range
            // floor and searching the process-wide index of newer writes.
            let direct_page = mode == named::Mode::On
                && from / PAGE == (to - 1) / PAGE
                && crate::host::fast::refresh_shortcuts();
            let mode = if direct_page { named::Mode::Off } else { mode };
            let floor = if mode != named::Mode::Off
                && crate::watch::light()
                && !self.is_sparse()
                && (!self.has_owned() || (crate::host::submit_fast() && !crate::gpu_owned::any_in(from, to)))
            {
                self.copied.read().unwrap_or_else(|e| e.into_inner()).ranged(from, to)
            } else {
                0
            };
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            let t_wn = crate::host::submit_split_on().then(std::time::Instant::now);
            let answer = crate::watch::writes_named(from, to, true, floor, mode != named::Mode::On || floor == 0);
            if let Some(t) = t_wn {
                let ns = t.elapsed().as_nanos() as u64;
                crate::host::STEPS_SPLIT[6].fetch_add(ns, Ordering::Relaxed);
                if direct_page {
                    crate::host::fast::note_direct_page(ns);
                }
            }
            #[cfg(feature = "diagnostics")]
            named::asked(answer.as_ref().is_some_and(|a| a.named.is_some()), asking.elapsed());
            if let Some(answer) = answer {
                let guarded = crate::watch::guarded(from, to) || self.watched.load(Ordering::Relaxed) == GUARDED;
                self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                let copied = self.copy_stale(from, to, answer, floor, mode);
                self.refresh_check(from, to);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                    crate::access::census::count(crate::access::census::Looked::Checked, from, to - from);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        // Unwatched whole-copy fallback: split around Class 2 GPU-owned blocks.
        if self.has_owned() && crate::gpu_owned::any_in(from, to) {
            let parts = crate::gpu_owned::unowned_subranges(from, to);
            let kept: usize = parts.iter().map(|&(a, b)| b - a).sum();
            let skipped = (to - from).saturating_sub(kept);
            if skipped > 0 {
                crate::gpu_owned::note_skipped_refresh(skipped as u64);
            }
            let mut copied = 0;
            for (a, b) in parts {
                copied += self.update_free_whole(a, b);
            }
            return copied;
        }
        self.update_free_whole(from, to)
    }

    fn update_announced(&self, from: usize, to: usize) -> usize {
        let spans = self.announced.take_overlapping(from, to);
        let mut copied = 0usize;
        for (a, b) in spans {
            self.copy(a, b);
            copied += b - a;
        }
        copied
    }

    fn update_free_whole(&self, from: usize, to: usize) -> usize {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.copy(from, to);
        // Mark whole 64 KiB pages initialized even on unwatched buffers (e.g.
        // committed resources like `0x2ed10e10000+0x1412200`) so Class 2 can
        // promote their GPU-written pieces cleanly after the initial upload.
        if self.card.is_some() && (cfg!(test) || crate::gpu_owned::enabled()) {
            let base = self.start as usize / PAGE;
            let first = from.div_ceil(PAGE);
            let last = to / PAGE;
            if first < last {
                let mut copied = self.copied.write().unwrap_or_else(|e| e.into_inner());
                for page in first..last {
                    if let Some(slot) = copied.pages.get_mut(page - base)
                        && *slot == 0
                    {
                        *slot = 1;
                    }
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                let zeros = [0u8; SAMPLE];
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping when committed.
                let copy = if self.is_sparse_cpu_committed(at - start, n) {
                    unsafe { std::slice::from_raw_parts(self.data.add(at - start).cast_const(), n) }
                } else {
                    &zeros[..n]
                };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`answer`: this asking's number and the journal's pages, last writes
    /// by page in page order), whole pages within the buffer. Every page of
    /// the range is looked at ([`Shadow::walk`]), or with
    /// `VICTORY_REFRESH_NAMED=1` only those noted after `floor` if the
    /// range is still known taken whole as of it ([`named`]).
    fn copy_stale(&self, from: usize, to: usize, answer: crate::watch::Answer, floor: u64, mode: named::Mode) -> usize {
        let t_walk = crate::host::submit_split_on().then(std::time::Instant::now);
        let now = answer.now;
        let base = self.start as usize / PAGE;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let mut copied = self.copied.write().unwrap_or_else(|e| e.into_inner());
        let ranged = if crate::watch::light() { copied.ranged(from, to) } else { 0 };
        let has_owned = self.has_owned();
        let is_sparse = self.is_sparse();
        let fast = crate::host::submit_fast();
        let has_owned_here = if has_owned && fast {
            crate::gpu_owned::any_in(from, to)
        } else {
            has_owned
        };
        let mut skipped_owned_pages = 0u64;
        let mut skipped_uncommitted_pages = 0u64;
        let mut block_ranged_update = false;
        let (runs, again_at) = if !has_owned_here && !is_sparse {
            let named = answer.named.filter(|_| floor != 0 && ranged >= floor);
            let look = named::Look { from, to, start, end, base, now, ranged };
            match (mode, named) {
                (named::Mode::On, Some(list)) => named::take_named(&mut copied.pages, &look, &list),
                (mode, named) => {
                    if mode == named::Mode::On {
                        named::fell_back();
                    }
                    let written = answer.all.unwrap_or_else(|| crate::watch::writes_known(from, to));
                    let pages = (to - 1) / PAGE + 1 - from / PAGE;
                    let before = (mode == named::Mode::Compare && named.is_some())
                        .then(|| copied.pages[from / PAGE - base..=(to - 1) / PAGE - base].to_vec());
                    #[cfg(feature = "diagnostics")]
                    let walking = std::time::Instant::now();
                    let (runs, again_at) = if fast && ranged > 0 {
                        Self::walk_ranged(&mut copied.pages, base, (from, to), (start, end), now, &written, ranged)
                    } else {
                        Self::walk(&mut copied.pages, base, (from, to), (start, end), now, &written, ranged)
                    };
                    #[cfg(feature = "diagnostics")]
                    named::walked(pages, walking.elapsed());
                    named::visited(named::Path::Walk, pages);
                    if let (Some(before), Some(list)) = (before, named) {
                        named::compare(self.id, &look, &before, &list, (&runs, &again_at));
                    }
                    (runs, again_at)
                }
            }
        } else if fast && has_owned_here && !is_sparse && ranged > 0 {
            // Fast O(|written|) walk when every page has already been copied at
            // least as of `ranged` and only Class 2 GPU-owned blocks need skipping.
            let written = answer.all.unwrap_or_else(|| crate::watch::writes_known(from, to));
            let first = from / PAGE;
            let last = (to - 1) / PAGE;
            let mut runs = Vec::new();
            let mut run: Option<(usize, usize)> = None;
            let mut again_at: Vec<(usize, u64)> = Vec::new();
            let idx = written.partition_point(|&(p, _)| p < first);
            for &(page, write) in &written[idx..] {
                if page > last {
                    break;
                }
                if write <= ranged {
                    continue;
                }
                if crate::gpu_owned::is_owned_block(page) {
                    if let Some((rf, rl)) = run.take() {
                        runs.push(((rf * PAGE).max(from), (rl * PAGE).min(to), true));
                    }
                    skipped_owned_pages += 1;
                    continue;
                }
                let at = &mut copied.pages[page - base];
                let taken = (*at).max(ranged);
                if write > taken {
                    if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                        *at = now;
                    }
                    again_at.push((page, taken));
                    match run {
                        Some((_, ref mut rl)) if *rl == page => *rl = page + 1,
                        Some((rf, rl)) => {
                            runs.push(((rf * PAGE).max(from), (rl * PAGE).min(to), true));
                            run = Some((page, page + 1));
                        }
                        None => run = Some((page, page + 1)),
                    }
                }
            }
            if let Some((rf, rl)) = run {
                runs.push(((rf * PAGE).max(from), (rl * PAGE).min(to), true));
            }
            // Keep `copied.ranged` conservative when `[from, to)` contains owned blocks.
            block_ranged_update = true;
            (runs, again_at)
        } else {
            let written = answer.all.unwrap_or_else(|| crate::watch::writes_known(from, to));
            let mut writes = written.iter().peekable();
            let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
            let mut again_at: Vec<(usize, u64)> = Vec::new();
            let last = (to - 1) / PAGE;
            for page in from / PAGE..=last {
                let write = match writes.peek() {
                    Some(&&(p, w)) if p == page => {
                        writes.next();
                        w
                    }
                    _ => 0,
                };
                if has_owned && crate::gpu_owned::is_owned_block(page) {
                    if let Some((first, known)) = run.take() {
                        runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    }
                    skipped_owned_pages += 1;
                    continue;
                }
                let at = &mut copied.pages[page - base];
                let taken = (*at).max(ranged);
                if taken == 0 || write > taken {
                    let page_lo = (page * PAGE).max(from);
                    let page_hi = ((page + 1) * PAGE).min(to);
                    if is_sparse && !self.ensure_sparse_cpu(page_lo - start, page_hi - page_lo) {
                        if let Some((first, known)) = run.take() {
                            runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                        }
                        skipped_uncommitted_pages += 1;
                        continue;
                    }
                    if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                        *at = now;
                    }
                    let again = taken != 0;
                    if again {
                        again_at.push((page, taken));
                    }
                    if let Some((first, known)) = run
                        && known != again
                    {
                        runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                        run = None;
                    }
                    run.get_or_insert((page, again));
                } else if let Some((first, known)) = run.take() {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                }
            }
            if let Some((first, known)) = run {
                runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
            }
            (runs, again_at)
        };
        if skipped_owned_pages > 0 {
            crate::gpu_owned::note_skipped_refresh(skipped_owned_pages * PAGE as u64);
        }
        let shortcuts = crate::host::fast::refresh_shortcuts();
        let runs = if shortcuts && again_at.is_empty() {
            runs
        } else {
            by_parts(runs, &again_at, &crate::watch::parts_written(&again_at))
        };
        if let Some(t) = t_walk {
            crate::host::STEPS_SPLIT[7].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let bytes = self.take_all(runs);
        if crate::watch::light() && skipped_owned_pages == 0 && skipped_uncommitted_pages == 0 && !block_ranged_update {
            // All of the range is in the copy as of this asking.
            copied.record_ranged(from, to, now);
            if shortcuts && !is_sparse && !has_owned_here {
                self.refresh_floor.record(from, to, now);
            }
        }
        bytes
    }

    /// Of [`Shadow::copy_stale`]: every page of `[from, to)` looked at, and
    /// the runs of those written after their last copy.
    pub(crate) fn walk(
        copied: &mut [u64],
        base: usize,
        (from, to): (usize, usize),
        (start, end): (usize, usize),
        now: u64,
        written: &[(usize, u64)],
        ranged: u64,
    ) -> (Vec<(usize, usize, bool)>, Vec<(usize, u64)>) {
        let mut writes = written.iter().peekable();
        let (mut runs, mut run) = (Vec::new(), None::<(usize, bool)>);
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            let taken = (*at).max(ranged);
            if taken == 0 || write > taken {
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                let again = taken != 0;
                if again {
                    again_at.push((page, taken));
                }
                if let Some((first, known)) = run
                    && known != again
                {
                    runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                    run = None;
                }
                run.get_or_insert((page, again));
            } else if let Some((first, known)) = run.take() {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
            }
        }
        if let Some((first, known)) = run {
            runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
        }
        (runs, again_at)
    }

    /// O(|written|) fast path for [`Shadow::walk`] when `ranged > 0` (every
    /// page in `[from, to)` was already copied at least as of `ranged`, so only
    /// pages in `written` with `write > ranged` can be stale).
    pub(crate) fn walk_ranged(
        copied: &mut [u64],
        base: usize,
        (from, to): (usize, usize),
        (start, end): (usize, usize),
        now: u64,
        written: &[(usize, u64)],
        ranged: u64,
    ) -> (Vec<(usize, usize, bool)>, Vec<(usize, u64)>) {
        debug_assert!(ranged > 0);
        let first = from / PAGE;
        let last = (to - 1) / PAGE;
        let mut runs = Vec::new();
        let mut run: Option<(usize, usize)> = None;
        let mut again_at: Vec<(usize, u64)> = Vec::new();
        let idx = written.partition_point(|&(p, _)| p < first);
        for &(page, write) in &written[idx..] {
            if page > last {
                break;
            }
            if write <= ranged {
                continue;
            }
            let at = &mut copied[page - base];
            let taken = (*at).max(ranged);
            if write > taken {
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                again_at.push((page, taken));
                match run {
                    Some((_, ref mut rl)) if *rl == page => *rl = page + 1,
                    Some((rf, rl)) => {
                        runs.push(((rf * PAGE).max(from), (rl * PAGE).min(to), true));
                        run = Some((page, page + 1));
                    }
                    None => run = Some((page, page + 1)),
                }
            }
        }
        if let Some((rf, rl)) = run {
            runs.push(((rf * PAGE).max(from), (rl * PAGE).min(to), true));
        }
        (runs, again_at)
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: Vec<(usize, usize, bool)>) -> usize {
        const LONG: usize = 1 << 20;
        const PART: usize = 256 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for (from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for (from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        if !self.ensure_sparse_cpu(from - start, to - from) {
            return 0;
        }
        let fast = crate::host::submit_fast();
        let mut echo_same = 0u64;
        let mut echo_diff = 0u64;
        let mut dirty_runs: Vec<(usize, usize)> = Vec::new();
        let mut min_changed = usize::MAX;
        let mut max_changed = 0usize;
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), next - at) };
                    if title == held {
                        if fast {
                            echo_same += (next - at) as u64;
                        } else {
                            ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                        }
                    } else {
                        held.copy_from_slice(title);
                        if fast {
                            echo_diff += (next - at) as u64;
                            let lo = at - start;
                            let hi = next - start;
                            min_changed = min_changed.min(lo);
                            max_changed = max_changed.max(hi);
                            match dirty_runs.last_mut() {
                                Some(last) if last.1 == lo => last.1 = hi,
                                _ => dirty_runs.push((lo, hi)),
                            }
                        } else {
                            ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                            self.changed(at - start, next - start);
                            self.card_changed(at - start, next - start);
                        }
                    }
                    at = next;
                }
            }
        });
        if fast {
            if echo_same > 0 {
                ECHO[0].fetch_add(echo_same, Ordering::Relaxed);
            }
            if echo_diff > 0 {
                ECHO[1].fetch_add(echo_diff, Ordering::Relaxed);
            }
            if !dirty_runs.is_empty() {
                self.changed(min_changed, max_changed);
                self.card_changed_runs(dirty_runs.into_iter());
            }
        }
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                // GPU-read-only sub-regions (e.g., 0x8404 placed descriptor
                // heaps) never hold shader writes/landings, so bypass
                // `take_landed` on those slices while keeping `word_runs()`
                // dword diffing active whenever `send_changed()` is on.
                if crate::gpu_ro::enabled() && crate::gpu_ro::overlaps(from, to) {
                    if crate::gpu_ro::covers_whole(from, to) {
                        return self.copy(from, to);
                    }
                    let mut total = 0;
                    for (a, b, is_ro) in crate::gpu_ro::split_runs(from, to) {
                        total += if is_ro { self.copy(a, b) } else { self.take_landed(a, b) };
                    }
                    return total;
                }
                return self.take_landed(from, to);
            }
            return self.copy(from, to);
        };
        let whole = !known && card.before.lock().unwrap_or_else(|e| e.into_inner()).is_none();
        let start = self.start as usize;
        if !self.ensure_sparse_cpu(from - start, to - from) {
            return 0;
        }
        let fast = crate::host::submit_fast();
        let sub_split = crate::host::submit_split_on();
        let (mut copy_ns, mut diff_ns) = (0u64, 0u64);
        let mut send_tally = [0u64; 4];
        let mut all_dirty: Vec<(usize, usize)> = Vec::new();
        let mut min_changed = usize::MAX;
        let mut max_changed = 0usize;
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                let t_cp = sub_split.then(std::time::Instant::now);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                if let Some(t) = t_cp {
                    copy_ns += t.elapsed().as_nanos() as u64;
                }
                let t_df = sub_split.then(std::time::Instant::now);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at - start), n) };
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                if fast {
                    let before_len = all_dirty.len();
                    let (changed_bytes, changed_runs) = if whole {
                        held.copy_from_slice(title);
                        let (a, b) = (at - start, at - start + n);
                        match all_dirty.last_mut() {
                            Some((_, end)) if *end == a => *end = b,
                            _ => all_dirty.push((a, b)),
                        }
                        (n as u64, 1)
                    } else {
                        word_runs_put_into(at, at - start, title, held, &mut all_dirty)
                    };
                    if changed_bytes > 0 {
                        if let Some(&(first_a, _)) = all_dirty.get(before_len) {
                            min_changed = min_changed.min(first_a);
                        } else if let Some(&(first_a, _)) = all_dirty.last() {
                            min_changed = min_changed.min(first_a);
                        }
                        if let Some(&(_, last_end)) = all_dirty.last() {
                            max_changed = max_changed.max(last_end);
                        }
                    } else {
                        send_tally[1] += n as u64;
                    }
                    send_tally[0] += n as u64;
                    send_tally[2] += changed_bytes;
                    send_tally[3] += changed_runs;
                } else {
                    let runs = if whole {
                        held.copy_from_slice(title);
                        vec![(0, n)]
                    } else {
                        word_runs_put(at, title, held)
                    };
                    if let (Some(&(first_a, _)), Some(&(last_a, last_len))) = (runs.first(), runs.last()) {
                        self.changed(at - start + first_a, at - start + last_a + last_len);
                        self.card_changed_runs(runs.iter().map(|&(a, len)| (at - start + a, at - start + a + len)));
                    }
                    SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                    if runs.is_empty() {
                        SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                    }
                    SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                    SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                if let Some(t) = t_df {
                    diff_ns += t.elapsed().as_nanos() as u64;
                }
                at += n;
            }
        });
        if sub_split {
            if copy_ns > 0 {
                crate::host::STEPS_SPLIT[8].fetch_add(copy_ns, Ordering::Relaxed);
            }
            if diff_ns > 0 {
                crate::host::STEPS_SPLIT[9].fetch_add(diff_ns, Ordering::Relaxed);
            }
        }
        if fast {
            if !all_dirty.is_empty() {
                self.changed(min_changed, max_changed);
                self.card_changed_runs(all_dirty.into_iter());
            }
            for (slot, n) in SEND.iter().zip(send_tally) {
                if n > 0 {
                    slot.fetch_add(n, Ordering::Relaxed);
                }
            }
        }
        to - from
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to || !self.ensure_sparse_cpu(from - start, to - from) {
            return 0;
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.data.add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        if from >= to {
            return;
        }
        if self.is_sparse() && !self.ensure_sparse_cpu(from, to - from) {
            return;
        }
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let most = runs.size_hint().0;
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        dirty.reserve(most);
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: `card_dirty` clears `touched` under the same lock.)
        if !card.touched.swap(true, Ordering::AcqRel)
            && let Some(me) = card.me.get()
        {
            CARDS_CHANGED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            if !self.ensure_sparse_cpu(from, bytes.len()) {
                return;
            }
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        if let Some(mirror) = self.card.as_ref().and_then(|c| c.sparse_mirror.as_ref()) {
            let mut out = vec![0u8; to - at];
            let mut pos = at;
            while pos < to {
                let tile = pos / crate::sparse_buf::TILE_BYTES;
                let next = ((tile + 1) * crate::sparse_buf::TILE_BYTES).min(to);
                if mirror.is_tile_committed(tile) {
                    // SAFETY: tile is committed inside `mirror` and within `self.len`.
                    let src = unsafe { std::slice::from_raw_parts(self.data.add(pos).cast_const(), next - pos) };
                    out[pos - at..next - at].copy_from_slice(src);
                }
                pos = next;
            }
            return out;
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// GPU byte offset of the CPU side within a shared staging allocation.
    pub(crate) fn staging_offset(&self) -> u64 {
        self.small_staging.as_ref().map_or(0, crate::pool::ShadowPiece::offset)
    }

    /// Returns `true` once if this copy's local-VRAM backing came from a
    /// reused pooled heap slice and still requires GPU zeroing of unwritten bytes.
    pub(crate) fn card_take_needs_zero(&self) -> bool {
        self.card
            .as_ref()
            .is_some_and(|c| c.needs_zero.swap(false, Ordering::AcqRel))
    }

    /// Of a copy in the card's memory: its optional before hash and the size
    /// of the independent GPU buffer (works for both D3D12 `staging` and
    /// `Plain` virtual-memory CPU mirrors).
    pub(crate) fn card_meta(&self) -> Option<(Option<crate::host::BeforeHash>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((before, card.size))
    }

    /// Of a copy in the card's memory: its staging resource, optional
    /// before hash, and the size of the independent GPU buffer.
    pub(crate) fn card_sides(&self) -> Option<(&ID3D12Resource, Option<crate::host::BeforeHash>, u64)> {
        let card = self.card.as_ref()?;
        let staging = card.staging.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<crate::host::BeforeHash>) -> bool {
        if self.wc_no_readback() {
            return false;
        }
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        if self.wc_no_readback() {
            return None;
        }
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || self.wc_no_readback() || at + gpu.len() > self.len as usize || !self.ensure_sparse_cpu(at, gpu.len()) {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if self.wc_no_readback() || at + gpu.len() > self.len as usize || !self.ensure_sparse_cpu(at, gpu.len()) {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                staging: Some(none()),
                plain: None,
                sparse: None,
                sparse_mirror: None,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                needs_zero: Default::default(),
                size: len.next_multiple_of(PIECE as u64),
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        if self.wc_no_readback() {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize || !self.ensure_sparse_cpu(lo, hi - lo) {
                continue;
            }
            let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            let parts: Vec<(usize, usize)> = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), &parts, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || self.wc_no_readback() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        unsafe { crate::land::piece(self.start as usize + at, self.data.add(at), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// Class 3 priority fast-lane landing for tiny GPU->CPU control/query
    /// readbacks (e.g. `GetBVHCompactedSize` 8-byte results) fetched on the
    /// independent `COPY` queue ahead of bulk `relay`. Updates both title RAM
    /// and the copy's reference (`self.data` for `Card`, snapshot for `Shared`)
    /// under `self.merging.write()` so a later bulk `relay` landing sees no
    /// remaining diff and cannot clobber newer CPU writes.
    pub(crate) fn land_priority(&self, offset: usize, gpu: &[u8], fetched_after: u64) -> usize {
        let n = gpu.len();
        if n == 0 || offset.saturating_add(n) > self.len as usize {
            return 0;
        }
        let start = self.start as usize;
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        let mut title = vec![0u8; n];
        let mapped = crate::host::read_into((start + offset) as *const u8, &mut title);
        let was = title.clone();
        let mut changed = false;
        if let Some(card) = &self.card {
            if self.data.is_null() || !self.ensure_sparse_cpu(offset, n) {
                return 0;
            }
            let skip: Vec<(usize, usize)> = {
                let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
                let mut skip: Vec<(usize, usize)> =
                    dirty.iter().copied().filter(|&(a, b)| a < offset + n && b > offset).collect();
                sent.near(fetched_after, offset, offset + n, &mut skip);
                skip
            };
            // SAFETY: inside `self.data`, protected exclusively by `self.merging.write()`.
            let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(offset), n) };
            for (a, b) in outside(offset, offset + n, skip) {
                let (a, b) = (a - offset, b - offset);
                changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
            }
            if !mapped || !changed {
                return 0;
            }
            let written = put_changed(start + offset, &was, &title);
            if written > 0 {
                self.note_landing(offset, offset + n);
            }
            written
        } else {
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(snap) = before.as_mut()
                && snap.len() >= offset + n
            {
                let held = &mut snap[offset..offset + n];
                changed = merge_piece(gpu, held, &mut title);
            } else {
                for (g, t) in gpu.iter().zip(title.iter_mut()) {
                    if *g != *t {
                        *t = *g;
                        changed = true;
                    }
                }
            }
            drop(before);
            if !mapped || !changed {
                return 0;
            }
            put_changed(start + offset, &was, &title)
        }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.write().unwrap_or_else(|e| e.into_inner());
        let Some(at) = copied.pages.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && crate::watch::block_published(block);
        if held {
            *at = (*at).max(now);
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        super::CARD_BYTES[0].fetch_add(len as u64, Ordering::Relaxed);
        shadow.card = Some(Card {
            staging: Some(buffer),
            plain: None,
            sparse: None,
            sparse_mirror: None,
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(),
            me: std::sync::OnceLock::new(),
            needs_zero: Default::default(),
            size: len as u64,
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        shadow.has_pending.store(true, Ordering::Release);
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    crate::host::copies_changed();
    let prev = buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
        },
    );
    let prev_had_shadow = if let Some(e) = prev {
        if let Some(s) = e.shadow {
            s.mark_stale();
            true
        } else {
            false
        }
    } else {
        false
    };
    let end = start.saturating_add(len);
    let overlaps_loose = prev_had_shadow || {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        loose
            .range((start.saturating_sub(WINDOW), 0)..(end, 0))
            .any(|(&(k_start, k_len), _)| k_start + k_len > start)
    };
    if overlaps_loose {
        crate::host::copies_invalidated();
        crate::host::loose_overlap_invalidated();
    }
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    crate::host::copies_changed();
    if let Some(s) = buffers().remove(&(start, resource)).and_then(|e| e.shadow) {
        s.mark_stale();
        crate::host::copies_invalidated();
    }
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    crate::host::copies_changed();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    if n > 0 {
        crate::host::copies_invalidated();
    }
    for shadow in gone {
        shadow.mark_stale();
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

#[cfg(test)]
#[path = "shadow/small_tests.rs"]
mod small_tests;

/// Whether a host copy made of title memory in `[address, address + len)`
/// has one side only, in the PC's memory: the card reads the very buffer
/// a submission's refreshes write (no card side, or title memory in place).
pub(crate) fn one_sided_over(address: u64, len: u64) -> bool {
    let Some(end) = address.checked_add(len.max(1)) else {
        return false;
    };
    buffers_read()
        .range(..(end, 0))
        .rev()
        .take(64)
        .any(|(_, e)| e.end > address && e.shadow.as_ref().is_some_and(|s| !s.carded()))
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    let (key, len) = {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((_, Entry { shadow: Some(shadow), .. })) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some((k, e)) => (*k, e.end - k.0),
            None => {
                drop(map);
                return loose(address, end, len <= 1, any);
            }
        }
    };
    // Allocate GPU/CPU backing completely outside `BUFFERS.write()` so concurrent
    // recording threads calling `shadow::find()` never block behind heap creation.
    // Rounded up so that views ending in the buffer's last 256 bytes fit.
    // Shaders write some buffers (unordered access), so not upload memory.
    let size = len.next_multiple_of(1 << 16);
    // In place, if asked for and the memory can be opened
    // (`crate::inplace::place_for`): the buffer is the title's own
    // memory. Not the big ones `cards` puts in the card's memory: those
    // are read too often to stay in the PC's.
    let big = cards() && (size >= card_limits().0 || card_all());
    let (made, card_needs_zero) = if !big
        && let Some(placed) = crate::inplace::place_for(key.0, len, false)
    {
        (Arc::new(Shadow::placed(placed, key.0, len, false)), false)
    } else if wc_bar()
        && is_write_combined(key.0, len)
        && let Some((buffer, data)) = wc_mapped_for(size)
    {
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x} mapped on the card", key.0));
        tracing::info!(
            start = format_args!("{:#x}", key.0),
            len,
            "a write-combined buffer's host copy is in card memory the CPU maps"
        );
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.mapped = true;
        *shadow.wc.get_mut() = 2;
        (Arc::new(shadow), false)
    } else {
        let host = host()?;
        let small = big && len < 64 << 10 && crate::toggled!("VICTORY_SMALL_STAGING");
        // When `send::own()` is on (and `upcheck` is off), the GPU never reads
        // `Card::staging`; backing >= 64 KiB card buffers' CPU diff mirror with
        // plain virtual memory avoids ~1.0–1.5 GiB of D3D12 L0 shared-buffer
        // allocations, `MakeResident` checkpoints, and WDDM non-local pressure.
        let use_plain = big && !small && plain_card_staging();
        let (buffer, data, card, card_needs_zero, small_staging) = if use_plain
            && let Some((on_card, needs_zero)) = card_for(size)
        {
            let Some(plain) = Plain::new(size as usize) else {
                CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
                return None;
            };
            let data = plain.0;
            crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "a buffer's host copy is in the card's memory (plain CPU mirror)"
            );
            let card = Card {
                staging: None,
                plain: Some(plain),
                sparse: None,
                sparse_mirror: None,
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: std::sync::atomic::AtomicBool::new(needs_zero),
                me: Default::default(),
                needs_zero: std::sync::atomic::AtomicBool::new(needs_zero),
                size,
            };
            (on_card, data, Some(card), needs_zero, None)
        } else {
            // Preserve the separate GPU allocation and the ordered send path. A
            // CPU-side slice alone suffices only when the GPU side was allocated.
            let small_card = small.then(|| card_for(size)).flatten();
            let pooled = small_card.as_ref().and_then(|_| crate::pool::shadow_staging(host, len));
            let (buffer, data, small_staging) = match pooled {
                Some((buffer, data, owner)) => (buffer, data, Some(owner)),
                None => {
                    let Some((buffer, data)) = host.shared_buffer(size) else {
                        if small_card.is_some() {
                            CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
                        }
                        return None;
                    };
                    crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
                    (buffer, data, None)
                }
            };
            // A big one, with `cards`: shaders get a buffer in the card's own
            // memory, and the one just made is the CPU's side.
            let (buffer, card, card_needs_zero) = match if small { small_card } else { card_for(size) } {
                Some((on_card, needs_zero)) => {
                    crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                    tracing::debug!(
                        start = format_args!("{:#x}", key.0),
                        len,
                        "a buffer's host copy is in the card's memory"
                    );
                    let card = Card {
                        staging: Some(buffer),
                        plain: None,
                        sparse: None,
                        sparse_mirror: None,
                        before: Mutex::default(),
                        dirty: Mutex::default(),
                        sent: Mutex::default(),
                        touched: std::sync::atomic::AtomicBool::new(needs_zero),
                        me: Default::default(),
                        needs_zero: std::sync::atomic::AtomicBool::new(needs_zero),
                        size,
                    };
                    (on_card, Some(card), needs_zero)
                }
                None => (buffer, None, false),
            };
            (buffer, data, card, card_needs_zero, small_staging)
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        shadow.small_staging = small_staging;
        (Arc::new(shadow), card_needs_zero)
    };
    let (chosen, spare, installed) = {
        let mut map = buffers();
        match map.get_mut(&key) {
            Some(entry) if entry.shadow.is_none() => {
                entry.shadow = Some(made.clone());
                (made, None, true)
            }
            Some(entry) => (entry.shadow.clone()?, Some(made), false),
            None => (made, None, false),
        }
    };
    // Drop any raced allocation outside `BUFFERS.write()`.
    drop(spare);
    if installed && chosen.card.is_some() {
        let weak = carded(&chosen);
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(weak.clone());
        if card_needs_zero {
            CARDS_CHANGED.lock().unwrap_or_else(|e| e.into_inner()).push(weak);
        }
        static CARD_COPIES_LOGGED: AtomicU64 = AtomicU64::new(0);
        let n = CARD_COPIES_LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() {
            tracing::info!(
                card_copies = n,
                card_mb = CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                "title buffers with host copies in the card's memory"
            );
        }
    }
    Some(chosen)
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its [`root_window`] committed reach
/// (extending across 4 MiB cell boundaries up to [`root_window_most`], so
/// multi-MiB root views near a cell boundary are never truncated).
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = root_window(address, end);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's step and reaches the end of its [`root_window`].
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = root_window(address, end);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    let on_card = if room && USED.fetch_add(len, Ordering::Relaxed) + len <= most {
        host.uav_buffer(len).or_else(|| {
            USED.fetch_sub(len, Ordering::Relaxed);
            None
        })
    } else {
        if room {
            USED.fetch_sub(len, Ordering::Relaxed);
        }
        None
    };
    let (buffer, data, staging, plain) = match on_card {
        Some(buffer) if plain_card_staging() => {
            // When `send::own()` uploads dirty ranges directly, the GPU never
            // touches `Card::staging`; backing each 64 MiB BVH arena's CPU side
            // with plain virtual memory saves 640-1,024 MiB of DXGI shared RAM.
            let Some(plain) = Plain::new(len as usize) else {
                USED.fetch_sub(len, Ordering::Relaxed);
                return None;
            };
            let data = plain.0;
            BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
            (buffer, data, None, Some(plain))
        }
        Some(buffer) => {
            let Some((staging, data)) = host.shared_buffer(len) else {
                USED.fetch_sub(len, Ordering::Relaxed);
                return None;
            };
            BY_ADDRESS_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
            crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
            (buffer, data, Some(staging), None)
        }
        None => {
            let (staging, data) = host.shared_buffer(len)?;
            let buffer = host.shared_buffer(len)?.0;
            crate::host::name(&staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
            (buffer, data, Some(staging), None)
        }
    };
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        plain,
        sparse: None,
        sparse_mirror: None,
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        me: Default::default(),
        needs_zero: Default::default(),
        size: len,
    });
    let shadow = Arc::new(shadow);
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(carded(&shadow));
    Some(shadow)
}

/// The most an ask without a length (a root view) is given past its 4 MiB
/// cell, in bytes: `VICTORY_ROOT_WINDOW_MB` (12 on <=32 GiB RAM, 32 otherwise;
/// 4 = the cell alone, as before), in whole cells.
fn root_window_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let default = if crate::residency::limited_host_ram() { 12 } else { 32 };
        let mb = std::env::var("VICTORY_ROOT_WINDOW_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        (mb.unwrap_or(default).clamp(4, 256) << 20) / WINDOW * WINDOW
    })
}

/// The window of an ask without a length at `[address, end)`: its 4 MiB
/// cell, and on past it while the title's memory stays committed, up to
/// [`root_window_most`].
fn root_window(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let most = root_window_most();
    if most <= len {
        return (cell, len);
    }
    root_extent(cell, len, recent_reach(cell + len, cell + most), most)
}

/// How long a [`committed_reach`] answer is used again, in milliseconds
/// (`VICTORY_ROOT_REACH_MS`, 1000; 0: asked every time).
fn root_reach_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_ROOT_REACH_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1000)
    })
}

/// [`committed_reach`], answered from what was found for the same range in
/// the last [`root_reach_ms`].
fn recent_reach(from: u64, limit: u64) -> u64 {
    type Found = std::collections::HashMap<(u64, u64), (u64, std::time::Instant)>;
    static FOUND: std::sync::LazyLock<std::sync::RwLock<Found>> =
        std::sync::LazyLock::new(Default::default);
    let ms = root_reach_ms();
    if ms == 0 {
        return committed_reach(from, limit);
    }
    let fresh = std::time::Duration::from_millis(ms);
    if let Some(&(reach, at)) = FOUND
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(from, limit))
        && at.elapsed() < fresh
    {
        return reach;
    }
    let reach = committed_reach(from, limit);
    let mut found = FOUND.write().unwrap_or_else(|e| e.into_inner());
    if found.len() >= 4096 {
        found.retain(|_, (_, at)| at.elapsed() < fresh);
    }
    found.insert((from, limit), (reach, std::time::Instant::now()));
    reach
}

/// The window from `cell` of at least `len` bytes that reaches `reach`,
/// rounded up to whole cells and held to `most` bytes.
fn root_extent(cell: u64, len: u64, reach: u64, most: u64) -> (u64, u64) {
    let end = reach
        .next_multiple_of(WINDOW)
        .min(cell + most)
        .max(cell + len);
    (cell, end - cell)
}

/// Where the title's committed memory that runs on from `from` ends, looked
/// at no further than `limit` (`from` itself if `from` is not committed).
fn committed_reach(from: u64, limit: u64) -> u64 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut at = from;
    while at < limit {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a query of our own address space into `info`.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State != MEM_COMMIT || info.RegionSize == 0 {
            break;
        }
        at = info.BaseAddress as u64 + info.RegionSize as u64;
    }
    at.min(limit)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

/// Rate-limited 1 Hz retry queue for sparse window tile ranges that could not
/// obtain GPU tiles under VRAM pressure. Drained only inside `residency::tick()`
/// once `sparse_buf::can_allocate_tiles()` becomes true, preventing per-submit
/// infinite `send::take` upload storms.
static SPARSE_RETRY: Mutex<Vec<(std::sync::Weak<Shadow>, Vec<(usize, usize)>)>> = Mutex::new(Vec::new());

pub(crate) fn defer_sparse_retry(shadow: &Arc<Shadow>, ranges: Vec<(usize, usize)>) {
    if ranges.is_empty() || shadow.retired.load(Ordering::Acquire) {
        return;
    }
    let mut q = SPARSE_RETRY.lock().unwrap_or_else(|e| e.into_inner());
    for (weak, existing) in q.iter_mut() {
        if weak.upgrade().is_some_and(|s| Arc::ptr_eq(&s, shadow)) {
            existing.extend(ranges);
            *existing = joined(std::mem::take(existing));
            return;
        }
    }
    q.push((Arc::downgrade(shadow), joined(ranges)));
}

pub(crate) fn flush_sparse_retries() {
    if !crate::sparse_buf::can_allocate_tiles() {
        // Still prune dead weak entries while waiting for VRAM headroom.
        let mut q = SPARSE_RETRY.lock().unwrap_or_else(|e| e.into_inner());
        q.retain(|(w, _)| w.strong_count() > 0);
        return;
    }
    let pending = std::mem::take(&mut *SPARSE_RETRY.lock().unwrap_or_else(|e| e.into_inner()));
    for (weak, ranges) in pending {
        if let Some(shadow) = weak.upgrade()
            && !shadow.retired.load(Ordering::Acquire)
        {
            shadow.requeue_dirty(ranges);
        }
    }
}

/// Creates a Phase 2 (`sparse_buf`) `LOOSE` window backed by a D3D12
/// `CreateReservedResource` UAV buffer (0 bytes VRAM until tiles are touched)
/// and an on-demand `64 KiB` `MEM_RESERVE`/`MEM_COMMIT` `SparseMirror` CPU mirror.
/// Returns `None` once the bounded sparse pool is full so `loose()` falls back
/// cleanly to `shared_buffer()` instead of leaving unmapped `NULL` vertex tiles.
fn make_sparse_window(start: u64, len: u64) -> Option<Arc<Shadow>> {
    if !crate::sparse_buf::admit_window(len) {
        return None;
    }
    let host = host()?;
    let mirror = crate::sparse_buf::SparseMirror::new(len as usize)?;
    let (buffer, sparse) = crate::sparse_buf::SparseBuf::make(&host.device, len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} sparse window"));
    // SAFETY: a live reserved buffer with a valid GPU virtual address.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let data = mirror.ptr();
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = Some(Card {
        staging: None,
        plain: None,
        sparse: Some(sparse),
        sparse_mirror: Some(mirror),
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(),
        me: Default::default(),
        needs_zero: Default::default(),
        size: len.next_multiple_of(PIECE as u64),
    });
    Some(Arc::new(shadow))
}

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = if unsized_ask && !tails() {
        root_window(address, end)
    } else {
        window_of(address, end, if unsized_ask { WINDOW } else { window() })
    };
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        if shadow.used.load(Ordering::Relaxed) != now {
            shadow.used.store(now, Ordering::Relaxed);
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    // Fast path under shared read lock: covers exact hits, tail hits, and fine
    // holder hits without ever contending on `LOOSE.write()`.
    let (start, len) = {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let span = if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
        } else if any && fine() && !unsized_ask {
            // The windows that begin in the ask's cell at or below the ask (one
            // that begins in a cell below and reaches this far is passed over:
            // the ask then makes its own).
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end).unwrap_or(named)
        } else {
            named
        };
        if let Some(shadow) = map.get(&span) {
            note(shadow);
            return Some(shadow.clone());
        }
        span
    };
    // Miss path: allocate GPU/shared buffers completely outside `LOOSE.write()`
    // so `CreateCommittedResource` / `MakeResident` / GPU mapping checkpoints
    // never stall concurrent recording threads.
    let sparse_mode = crate::sparse_buf::mode();
    let made = if let Some(placed) = crate::inplace::place_for(start, len, true) {
        Arc::new(Shadow::placed(placed, start, len, true))
    } else if sparse_mode == crate::sparse_buf::SparseWindowMode::All
        && let Some(shadow) = make_sparse_window(start, len)
    {
        shadow
    } else if let Some((buffer, data, cap)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        shadow.bar_cap = cap;
        Arc::new(shadow)
    } else if sparse_mode == crate::sparse_buf::SparseWindowMode::Overflow
        && let Some(shadow) = make_sparse_window(start, len)
    {
        shadow
    } else {
        // With room for windows on the card (`window_card_most`): shaders get a
        // buffer there, and the CPU's side is either a buffer of the PC's memory
        // shared with the card or, with `window_plain`, plain memory.
        let on_card = window_card_for(len);
        let plain = match &on_card {
            Some(_) if window_plain() => Plain::new(len as usize),
            _ => None,
        };
        let (buffer, data, staging) = match plain.as_ref() {
            Some(plain) => (on_card.clone()?, plain.0, None),
            None => {
                let (buffer, data) = match take_loose_shared(len) {
                    Some(recycled) => recycled,
                    None => host()?.shared_buffer(len)?,
                };
                crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
                (buffer, data, Some(()))
            }
        };
        let (buffer, card) = match on_card {
            Some(on_card) => {
                crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
                let card = Card {
                    staging: staging.map(|()| buffer),
                    plain,
                    sparse: None,
                    sparse_mirror: None,
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    touched: Default::default(),
                    me: Default::default(),
                    needs_zero: Default::default(),
                    size: len,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        tracing::debug!(
            start = format_args!("{start:#x}"),
            len,
            "loose memory copied to the host"
        );
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.card = card;
        Arc::new(shadow)
    };
    // Initialize `Card::me` BEFORE inserting `made` into `LOOSE` so no concurrent
    // reader can refresh `made` before `card_changed()` can register it in `CARDS_CHANGED`.
    let made_weak = made.card.is_some().then(|| carded(&made));
    let (chosen, spare) = {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let existing_span = if unsized_ask && tails() {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            longest_tail(there, address, end)
        } else if any && fine() && !unsized_ask {
            let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
            holder(there, address, end)
        } else {
            None
        };
        if let Some(existing) = existing_span.and_then(|k| map.get(&k)).or_else(|| map.get(&(start, len))) {
            note(existing);
            (existing.clone(), Some(made))
        } else {
            note(&made);
            map.insert((start, len), made.clone());
            (made, None)
        }
    };
    // Drop any raced allocation outside `LOOSE.write()`; it was never exposed
    // to any command list or descriptor slot, so its backing buffer can recycle
    // immediately.
    if spare.is_none()
        && let Some(weak) = made_weak
    {
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).push(weak);
    }
    if let Some(spare) = spare {
        spare.retired.store(true, Ordering::Release);
        drop(spare);
    }
    Some(chosen)
}

/// Copies of single buffer views' own bytes ([`exact`]), by (start, bytes),
/// each with an atomic last-used tick so cache hits take only a shared read
/// lock and never contend across recording threads.
#[allow(clippy::type_complexity)]
static EXACT: std::sync::LazyLock<RwLock<crate::fast::Map<(u64, u64), (Arc<Shadow>, AtomicU64)>>> =
    std::sync::LazyLock::new(|| RwLock::new(crate::fast::Map::default()));

/// Monotonic asking counter for [`EXACT`] LRU aging.
static EXACT_TICK: AtomicU64 = AtomicU64::new(0);

/// Since the last frame line: askings for such copies, copies made fresh, and
/// copies satisfied from [`EXACT_POOL`].
static EXACT_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Quarantined backing buffer awaiting `bury_lag()` completion before reuse
/// (`ToolxMaster` #346 design).
struct ExactRecycled {
    ready_at: u64,
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: D3D12 resources are free-threaded and `data` is the persistent
// mapping of `buffer` kept alive by `buffer`.
unsafe impl Send for ExactRecycled {}

#[derive(Default)]
struct ExactPool {
    buckets: BTreeMap<u64, std::collections::VecDeque<ExactRecycled>>,
    bytes: u64,
}

static EXACT_POOL: Mutex<ExactPool> = Mutex::new(ExactPool {
    buckets: BTreeMap::new(),
    bytes: 0,
});

/// Power-of-two backing bucket size for an [`exact`] view of `len` bytes.
fn exact_bucket(len: u64) -> u64 {
    len.next_multiple_of(256).next_power_of_two()
}

/// Maximum total bytes held in [`EXACT_POOL`] given host memory pressure.
fn exact_pool_cap(keep_freed: bool, limited_ram: bool, emergency_commit: bool) -> u64 {
    if emergency_commit {
        0
    } else if !keep_freed || limited_ram {
        4 << 20
    } else {
        16 << 20
    }
}

fn current_exact_pool_cap() -> u64 {
    exact_pool_cap(
        crate::host::keep_freed(),
        crate::residency::limited_host_ram(),
        crate::residency::emergency_commit(),
    )
}

/// Returns a recycled buffer of `cap` bytes whose fence + `bury_lag()`
/// quarantine has elapsed and that has no other COM holders.
fn take_exact_buffer(cap: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
    let mut pool = EXACT_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let queue = pool.buckets.get_mut(&cap)?;
    let pos = queue
        .iter()
        .position(|entry| crate::host::quarantine_ready(entry.ready_at) && crate::host::references(&entry.buffer) == 1)?;
    let recycled = queue.remove(pos)?;
    let empty = queue.is_empty();
    pool.bytes = pool.bytes.saturating_sub(cap);
    if empty {
        pool.buckets.remove(&cap);
    }
    Some((recycled.buffer, recycled.data as *mut u8, recycled.gpu))
}

/// Places an evicted [`exact`] backing buffer into fence + `bury_lag()`
/// quarantine for reuse if the pool has headroom under [`current_exact_pool_cap`].
fn recycle_exact(cap: u64, buffer: ID3D12Resource, data: *mut u8, gpu: u64) {
    let limit = current_exact_pool_cap();
    if limit == 0 || cap > limit {
        return;
    }
    let ready_at = crate::host::quarantine_until();
    let mut pool = EXACT_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.bytes.saturating_add(cap) > limit {
        return;
    }
    pool.bytes += cap;
    pool.buckets.entry(cap).or_default().push_back(ExactRecycled {
        ready_at,
        buffer,
        data: data as usize,
        gpu,
    });
}

/// Drops all quarantined buffers in [`EXACT_POOL`] outside the lock (called under
/// low commit pressure).
pub(crate) fn exact_trim() {
    let drained = {
        let mut pool = EXACT_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.bytes = 0;
        std::mem::take(&mut pool.buckets)
    };
    drop(drained);
}

/// Quarantined pool of retired `LOOSE` window `shared_buffer` allocations
/// (typically `4–12 MiB` WRITE_BACK buffers) so 2-second idle eviction under
/// moderate commit pressure does not trigger 6–7 fresh `MakeResident` + GPU
/// mapping checkpoints per present. Zeroed before reuse and drained immediately
/// under `very_low_commit()` (`< 512 MiB`) or OOM.
struct LooseSharedRecycled {
    ready_at: u64,
    buffer: ID3D12Resource,
    data: usize,
}

// SAFETY: D3D12 resources are free-threaded; `data` is the persistent mapping of `buffer`.
unsafe impl Send for LooseSharedRecycled {}

#[derive(Default)]
struct LooseSharedPool {
    buckets: BTreeMap<u64, std::collections::VecDeque<LooseSharedRecycled>>,
    bytes: u64,
}

static LOOSE_SHARED_POOL: Mutex<LooseSharedPool> = Mutex::new(LooseSharedPool {
    buckets: BTreeMap::new(),
    bytes: 0,
});

const LOOSE_SHARED_MAX_BYTES: u64 = 128 << 20;
const LOOSE_SHARED_LOW_BYTES: u64 = 96 << 20;
const LOOSE_SHARED_MAX_ITEM: u64 = 16 << 20;

fn loose_shared_limit() -> u64 {
    if crate::residency::emergency_commit() {
        0
    } else if crate::residency::very_low_commit() {
        LOOSE_SHARED_LOW_BYTES
    } else {
        LOOSE_SHARED_MAX_BYTES
    }
}

fn take_loose_shared(len: u64) -> Option<(ID3D12Resource, *mut u8)> {
    // Always attempt pool reuse first regardless of commit headroom: reusing an
    // already-committed buffer never grows commit.
    if len > LOOSE_SHARED_MAX_ITEM {
        return None;
    }
    let recycled = {
        let mut pool = LOOSE_SHARED_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let queue = pool.buckets.get_mut(&len)?;
        let pos = queue
            .iter()
            .position(|entry| crate::host::quarantine_ready(entry.ready_at) && crate::host::references(&entry.buffer) == 1)?;
        let item = queue.remove(pos)?;
        let empty = queue.is_empty();
        pool.bytes = pool.bytes.saturating_sub(len);
        if empty {
            pool.buckets.remove(&len);
        }
        item
    };
    let data = recycled.data as *mut u8;
    // SAFETY: `recycled.buffer` is uniquely owned and `data` maps `len` WRITE_BACK bytes;
    // zeroing matches fresh `CreateCommittedResource` contents for unrefreshed pages.
    unsafe { std::ptr::write_bytes(data, 0, len as usize) };
    Some((recycled.buffer, data))
}

fn recycle_loose_shared(len: u64, buffer: ID3D12Resource, data: *mut u8, ready_now: bool) {
    let limit = loose_shared_limit();
    if limit == 0 || len == 0 || len > LOOSE_SHARED_MAX_ITEM {
        return;
    }
    let ready_at = if ready_now { 0 } else { crate::host::quarantine_until() };
    let mut pool = LOOSE_SHARED_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.bytes.saturating_add(len) > limit {
        return;
    }
    pool.bytes += len;
    pool.buckets.entry(len).or_default().push_back(LooseSharedRecycled {
        ready_at,
        buffer,
        data: data as usize,
    });
}

/// Drops oldest entries from [`LOOSE_SHARED_POOL`] outside the lock until at
/// most `keep` bytes remain idle.
pub(crate) fn loose_shared_trim_to(keep: u64) {
    if keep == 0 {
        loose_shared_trim();
        return;
    }
    let drained: Vec<LooseSharedRecycled> = {
        let mut pool = LOOSE_SHARED_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        while pool.bytes > keep {
            let Some((&len, queue)) = pool.buckets.iter_mut().next_back() else {
                pool.bytes = 0;
                break;
            };
            let item = queue.pop_front();
            let empty = queue.is_empty();
            if let Some(item) = item {
                pool.bytes = pool.bytes.saturating_sub(len);
                out.push(item);
            }
            if empty {
                pool.buckets.remove(&len);
            }
        }
        out
    };
    drop(drained);
}

/// Drops all quarantined buffers in [`LOOSE_SHARED_POOL`] outside the lock
/// (called under emergency `<= 128 MiB` commit or allocation failure).
pub(crate) fn loose_shared_trim() {
    let drained = {
        let mut pool = LOOSE_SHARED_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.bytes = 0;
        std::mem::take(&mut pool.buckets)
    };
    drop(drained);
}

/// Quarantined local-VRAM pool of retired `GPU_UPLOAD` (`VICTORY_WINDOWS_BAR_MB`)
/// loose windows. Consumes zero Windows system RAM commit; zeroed before reuse
/// and trimmed only on VRAM pressure or explicit OOM cleanup.
static LOOSE_BAR_POOL: Mutex<LooseSharedPool> = Mutex::new(LooseSharedPool {
    buckets: BTreeMap::new(),
    bytes: 0,
});

const LOOSE_BAR_MAX_BYTES: u64 = 1024 << 20;
const LOOSE_BAR_MAX_ITEM: u64 = 32 << 20;

/// Whether a mapped window may take a quarantined BAR buffer of a size
/// other than its own (`VICTORY_BAR_POOL_FIT=1`; off, the default: only a
/// window of the same size is reused, as before).
///
/// Windows are cut on a grid ([window_of]): 4 MiB by default, 64 KiB to
/// 4 MiB with `VICTORY_WINDOW_KB`, and every multiple of it the ask's end
/// reaches, so lengths differ (4, 8, 12 MiB...). An exact-length pool
/// therefore misses almost every window, and each miss is a fresh 64 MiB
/// `GPU_UPLOAD` heap block, a placed resource and a `MakeResident` + GPU
/// mapping checkpoint on the thread that records (pool.rs bar_window). The
/// bytes of the misses that stay quarantined are charged to
/// [WINDOW_MAPPED_BYTES] all the same, so a full pool can turn windows
/// away while holding buffers no ask can take. Taken by best fit, a
/// quarantined buffer serves the smallest ask it holds.
fn bar_pool_fit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BAR_POOL_FIT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("quarantined BAR windows are reused by best fit (VICTORY_BAR_POOL_FIT=1)");
        }
        on
    })
}

/// Asks the quarantine pool served with a buffer bigger than they asked for
/// ([`bar_pool_fit`]), and the bytes of capacity they took that way.
static BAR_POOL_FIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Asks served at their own size, and asks made (from which both of the
/// above come; the rest found nothing that would do).
static BAR_POOL_TAKEN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The line of the pool's reuse every ten seconds while [`bar_pool_fit`] is
/// on: what it served and what it held, so that a run with the switch on
/// can be told from one where windows never asked.
fn bar_pool_say() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let [fits, fit_bytes] = [0, 1].map(|i| BAR_POOL_FIT[i].load(Ordering::Relaxed));
    let [own, asks] = [0, 1].map(|i| BAR_POOL_TAKEN[i].load(Ordering::Relaxed));
    let missed = asks.saturating_sub(own + fits);
    let held = LOOSE_BAR_POOL.lock().unwrap_or_else(|e| e.into_inner()).bytes;
    tracing::info!(
        "BAR window pool (VICTORY_BAR_POOL_FIT=1), since the start: {} windows took a bigger buffer ({} MB of capacity for smaller asks), \
         {} took their own size, {} found none; quarantined now {} MB, windows alive {} MB",
        fits,
        fit_bytes >> 20,
        own,
        missed,
        held >> 20,
        WINDOW_MAPPED_BYTES.load(Ordering::Relaxed) >> 20
    );
}

/// A quarantined BAR buffer for a window of `len` bytes: the buffer, its
/// mapping, and the buffer's capacity (the bytes [WINDOW_MAPPED_BYTES]
/// keeps charged for it until it is dropped or trimmed).
fn take_loose_bar(len: u64) -> Option<(ID3D12Resource, *mut u8, u64)> {
    if len == 0 || len > LOOSE_BAR_MAX_ITEM {
        return None;
    }
    BAR_POOL_TAKEN[1].fetch_add(1, Ordering::Relaxed);
    bar_pool_say();
    let (recycled, cap) = {
        let mut pool = LOOSE_BAR_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let ready = |entry: &LooseSharedRecycled| {
            crate::host::quarantine_ready(entry.ready_at) && crate::host::references(&entry.buffer) == 1
        };
        // The bucket of the ask's own length, or with [`bar_pool_fit`] the
        // smallest one that holds the ask.
        let mut cap = len;
        if bar_pool_fit() {
            cap = *pool
                .buckets
                .range(len..)
                .find(|(_, queue)| queue.iter().any(&ready))
                .map(|(cap, _)| cap)?;
        }
        let queue = pool.buckets.get_mut(&cap)?;
        let pos = queue.iter().position(&ready)?;
        let item = queue.remove(pos)?;
        let empty = queue.is_empty();
        pool.bytes = pool.bytes.saturating_sub(cap);
        if empty {
            pool.buckets.remove(&cap);
        }
        (item, cap)
    };
    if cap > len {
        BAR_POOL_FIT[0].fetch_add(1, Ordering::Relaxed);
        BAR_POOL_FIT[1].fetch_add(cap - len, Ordering::Relaxed);
    } else {
        BAR_POOL_TAKEN[0].fetch_add(1, Ordering::Relaxed);
    }
    let data = recycled.data as *mut u8;
    // SAFETY: `recycled.buffer` is uniquely owned and `data` maps `cap` (and so
    // `len`, as `len <= cap`) write-combined `GPU_UPLOAD` bytes; zeroing the
    // window's own bytes matches fresh `CreateCommittedResource` contents. The
    // bytes past `len` are outside the window, which no shader reads.
    unsafe { std::ptr::write_bytes(data, 0, len as usize) };
    Some((recycled.buffer, data, cap))
}

/// Returns `true` if `buffer` was retained in [`LOOSE_BAR_POOL`] (keeping its
/// `WINDOW_MAPPED_BYTES` reservation alive until reused or trimmed).
fn recycle_loose_bar(len: u64, buffer: ID3D12Resource, data: *mut u8, ready_now: bool) -> bool {
    let limit = if crate::host::vram_budget_cap().is_some() {
        (window_mapped_most() / 8).min(64 << 20)
    } else {
        LOOSE_BAR_MAX_BYTES.min(window_mapped_most() / 4)
    };
    if limit == 0 || len == 0 || len > LOOSE_BAR_MAX_ITEM {
        return false;
    }
    let ready_at = if ready_now { 0 } else { crate::host::quarantine_until() };
    let mut pool = LOOSE_BAR_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.bytes.saturating_add(len) > limit {
        return false;
    }
    pool.bytes += len;
    pool.buckets.entry(len).or_default().push_back(LooseSharedRecycled {
        ready_at,
        buffer,
        data: data as usize,
    });
    true
}

/// Drops all quarantined `GPU_UPLOAD` loose windows outside the lock (called on
/// VRAM OOM / full pool cleanup) and releases their `WINDOW_MAPPED_BYTES` budget.
pub(crate) fn loose_bar_trim() {
    let (drained, freed) = {
        let mut pool = LOOSE_BAR_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let freed = pool.bytes;
        pool.bytes = 0;
        (std::mem::take(&mut pool.buckets), freed)
    };
    if freed > 0 {
        WINDOW_MAPPED_BYTES.fetch_sub(freed, Ordering::Relaxed);
    }
    drop(drained);
    crate::pool::trim_bar_windows();
}

/// Prunes idle entries from [`EXACT`] outside the hot path and drops evicted
/// shadows outside the map lock.
fn prune_exact(now: u64, lately: u64) {
    let mut evicted: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = EXACT.write().unwrap_or_else(|e| e.into_inner());
        map.retain(|_, (shadow, used)| {
            let keep = Arc::strong_count(shadow) > 1
                || crate::host::references(&shadow.buffer) > 1
                || used.load(Ordering::Relaxed).saturating_add(lately) > now;
            if !keep {
                evicted.push(shadow.clone());
            }
            keep
        });
    }
    // Drop evicted shadows (recycling or releasing D3D12 resources) outside `EXACT`.
    drop(evicted);
}

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
///
/// Cache hits take only a shared read lock on `EXACT`; misses allocate or pop
/// a fence-quarantined pow-2 buffer from `EXACT_POOL` completely outside the
/// `EXACT` lock, and pruning is throttled to [`exact_line`] (or hard cap).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Hard cap before forcing an off-schedule prune; normal pruning runs in [`exact_line`].
    const HARD_CAP: usize = 4096;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let now = EXACT_TICK.fetch_add(1, Ordering::Relaxed) + 1;
    // Fast path: shared read lock only.
    {
        let map = EXACT.read().unwrap_or_else(|e| e.into_inner());
        if let Some((shadow, used)) = map.get(&(address, len)) {
            used.store(now, Ordering::Relaxed);
            shadow.used.store(crate::host::moment(), Ordering::Relaxed);
            return Some(shadow.clone());
        }
    }
    // Miss path: allocate or recycle completely outside the `EXACT` lock.
    let cap = exact_bucket(len).min(MOST);
    let (buffer, data, gpu, recycled) = match take_exact_buffer(cap) {
        Some((buffer, data, gpu)) => {
            // Fresh D3D12 allocations are zero-initialized; zero recycled
            // buffers so tail padding `[len..cap)` and unread pages never
            // expose stale bytes from prior exact views.
            // SAFETY: `data` is a persistently mapped upload buffer of `cap` bytes
            // exclusively owned by this thread until inserted into `EXACT`.
            unsafe { std::ptr::write_bytes(data, 0, cap as usize) };
            (buffer, data, gpu, true)
        }
        None => {
            let (buffer, data) = host()?.shared_buffer(cap)?;
            crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            (buffer, data, gpu, false)
        }
    };
    let mut made = Shadow::new(buffer, data, gpu, address, len);
    made.exact_cap = cap;
    let made = Arc::new(made);
    let (chosen, spare, need_prune) = {
        let mut map = EXACT.write().unwrap_or_else(|e| e.into_inner());
        match map.entry((address, len)) {
            std::collections::hash_map::Entry::Occupied(o) => {
                let (existing, used) = o.get();
                used.store(now, Ordering::Relaxed);
                existing.used.store(crate::host::moment(), Ordering::Relaxed);
                (existing.clone(), Some(made), false)
            }
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((made.clone(), AtomicU64::new(now)));
                (made, None, map.len() >= HARD_CAP)
            }
        }
    };
    // Drop any raced allocation outside the `EXACT` lock (recycles to `EXACT_POOL`).
    let won = spare.is_none();
    drop(spare);
    if won {
        if recycled {
            EXACT_STATS[2].fetch_add(1, Ordering::Relaxed);
        } else {
            EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
            OWN_MADE.fetch_add(1, Ordering::Relaxed);
        }
    }
    if need_prune {
        prune_exact(now, LATELY);
    }
    Some(chosen)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Also drives throttled idle pruning of [`EXACT`] and low-commit trimming of
/// [`EXACT_POOL`].
pub(crate) fn exact_line(frames: f64) {
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    let kept_now = EXACT.read().unwrap_or_else(|e| e.into_inner()).len();
    if kept_now >= MANY {
        prune_exact(EXACT_TICK.load(Ordering::Relaxed), LATELY);
    }
    if crate::residency::emergency_commit() {
        exact_trim();
    }
    let [asked, made, reused] = [0, 1, 2].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.read().unwrap_or_else(|e| e.into_inner()).len();
    let pooled = EXACT_POOL.lock().unwrap_or_else(|e| e.into_inner()).bytes >> 20;
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} made fresh + {:.1} recycled per frame, {kept} kept ({pooled} MiB pooled)",
        asked as f64 / frames,
        made as f64 / frames,
        reused as f64 / frames
    );
}

#[cfg(test)]
mod write_combined_tests {
    use super::{is_write_combined, title_memory_write_combined, write_combined_freed};

    /// A copy counts as write-combined only inside one such region, and not
    /// after the region is let go (part of it or the whole allocation).
    #[test]
    fn write_combined_regions() {
        let base = 0x7f00_0000_0000usize;
        title_memory_write_combined(base, 0x100_0000);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(!is_write_combined(base as u64 + 0xff_f000, 0x2000), "past its end");
        assert!(!is_write_combined(base as u64 - 0x1000, 0x2000), "before its start");
        write_combined_freed(base + 0x10_0000, 0x1000);
        assert!(!is_write_combined(base as u64, 0x1000), "part of it decommitted");
        let other = base + 0x1000_0000;
        title_memory_write_combined(other, 0x10_0000);
        write_combined_freed(other, 0);
        assert!(!is_write_combined(other as u64, 0x1000), "the allocation released");
    }

    /// Defense-in-depth for `VICTORY_WC_NO_BACK=1` (`FIX-05`): even when WC
    /// no-readback is explicitly enabled, GPU writes must still track
    /// `pending` (blocking `update_as` / `copy_stale` from clobbering in-flight
    /// GPU slices) and register `constant_producers` via `list.defer_gpu_write`,
    /// skipping only the final CPU readback (`card_make_before`, `card_span`,
    /// `card_merge`, `card_merge_relay`, `land_card`).
    #[test]
    fn wc_no_back_preserves_pending_and_constant_producers_while_skipping_readback() {
        use std::sync::atomic::Ordering;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        struct WcNoBackGuard;
        impl Drop for WcNoBackGuard {
            fn drop(&mut self) {
                super::TEST_WC_NO_BACK.with(|c| c.set(None));
            }
        }
        super::TEST_WC_NO_BACK.with(|c| c.set(Some((true, 0))));
        let _wc_guard = WcNoBackGuard;

        const LEN: usize = 8 * super::PIECE; // 512 KiB (> 256 KiB card threshold)
        // SAFETY: private committed test allocation released by RAII guard.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        let base = mem as usize;
        struct AllocGuard(usize);
        impl Drop for AllocGuard {
            fn drop(&mut self) {
                write_combined_freed(self.0, 0);
                // SAFETY: releases the test allocation above.
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _alloc = AllocGuard(base);
        // SAFETY: `LEN` bytes owned exclusively by this test.
        unsafe { std::ptr::write_bytes(base as *mut u8, 0xAA, LEN) };
        title_memory_write_combined(base, LEN);

        // 1) Pure unbacked card shadow: pending blocks `update`, readback is skipped.
        let mut mirror = vec![0x11u8; LEN];
        let shadow = super::Shadow::unbacked(base as u64, mirror.as_mut_ptr(), LEN as u64, true);
        assert!(shadow.wc_no_readback());

        shadow.writing(base, super::PIECE);
        assert!(shadow.has_pending.load(Ordering::Acquire), "WC write must mark pending");
        assert_eq!(shadow.update(base, super::PIECE), 0, "pending GPU slice must not be clobbered by CPU update");
        assert!(mirror[..super::PIECE].iter().all(|&b| b == 0x11));
        assert_eq!(shadow.update(base + super::PIECE, super::PIECE), super::PIECE);
        assert!(mirror[super::PIECE..2 * super::PIECE].iter().all(|&b| b == 0xAA));

        let mut before_called = false;
        assert!(!shadow.card_make_before(|_| {
            before_called = true;
            None
        }));
        assert!(!before_called, "WC no-readback must not allocate before hash");
        assert!(shadow.card_span(base, base + super::PIECE).is_none());
        let gpu_bytes = vec![0x77u8; 256];
        let mut scratch = Vec::new();
        assert_eq!(shadow.card_merge(0, &gpu_bytes, &mut scratch), 0);
        assert_eq!(shadow.card_merge_relay(0, &gpu_bytes, 0, &mut scratch), 0);
        // SAFETY: reading our own committed allocation.
        assert_eq!(unsafe { *(base as *const u8) }, 0xAA, "CPU RAM must stay untouched");

        shadow.copy_back_done(&[(base, base + super::PIECE)]);
        assert!(!shadow.has_pending.load(Ordering::Acquire), "copy_back_done must clear pending");

        // 2) With a host GPU, verify `gpu_writes` still feeds `list.defer_gpu_write()`
        //    so same-list compute->CBV `constant_producers` remain active under WC_NO_BACK=1.
        if let Some(host) = crate::host::host() {
            super::register(base, base as u64, LEN as u64);
            struct RegGuard(usize);
            impl Drop for RegGuard {
                fn drop(&mut self) {
                    super::unregister(self.0, self.0 as u64);
                }
            }
            let _reg = RegGuard(base);
            let live = super::find(base as u64, LEN as u64).expect("registered card shadow");
            if live.carded() {
                assert!(live.wc_no_readback());
                let list = host.new_list().expect("host list");
                list.begin_constant_dispatch();
                live.gpu_writes(&list, base as u64, super::PIECE as u64);
                list.end_constant_dispatch(true);
                list.publish_constant_writes();
                assert!(live.written.load(Ordering::Relaxed));
                if list.accepts_produced_constants() {
                    assert!(
                        list.produced_constants(base, base + 256).is_some(),
                        "WC_NO_BACK=1 must keep same-list compute->CBV constant_producers active"
                    );
                }
                list.close();
            }
        }
    }
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, cover, default_card_limits_mb, exact_bucket, exact_pool_cap, grid, holder,
        longest_tail, resolve_card_limits, tail_of, window_of,
    };

    #[test]
    fn gpu_upload_bar_buffer_writes_and_copies_on_host_gpu() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let supported = host.mapped_card_memory();
        eprintln!("RTX/host D3D12_HEAP_TYPE_GPU_UPLOAD supported = {supported}");
        if !supported {
            return;
        }
        const LEN: usize = 64 << 10;
        let Some((bar, bar_ptr)) = host.mapped_card_buffer(LEN as u64, true) else {
            panic!("mapped_card_memory() reported true, but mapped_card_buffer failed");
        };
        let (readback, rb_ptr) = host.shared_buffer(LEN as u64).unwrap();
        let pattern: Vec<u8> = (0..LEN).map(|i| (i.wrapping_mul(37) ^ (i >> 8)) as u8).collect();
        // SAFETY: `bar_ptr` maps `LEN` bytes of `GPU_UPLOAD` memory.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), bar_ptr, LEN) };
        let list = host.new_list().unwrap();
        // SAFETY: open list, live buffers of `LEN` bytes.
        unsafe { list.list.CopyBufferRegion(&readback, 0, &bar, 0, LEN as u64) };
        list.close();
        host.execute(&[&list]);
        // SAFETY: `rb_ptr` maps `LEN` bytes and GPU execution has finished.
        let got = unsafe { std::slice::from_raw_parts(rb_ptr, LEN) };
        assert_eq!(got, &pattern[..]);
    }

    #[test]
    fn exact_pool_bucket_and_cap_respect_commit_pressure() {
        assert_eq!(exact_bucket(1), 256);
        assert_eq!(exact_bucket(256), 256);
        assert_eq!(exact_bucket(257), 512);
        assert_eq!(exact_bucket(4096), 4096);
        assert_eq!(exact_bucket(4097), 8192);
        assert_eq!(exact_pool_cap(true, false, false), 16 << 20);
        assert_eq!(exact_pool_cap(true, true, false), 4 << 20);
        assert_eq!(exact_pool_cap(false, false, false), 4 << 20);
        assert_eq!(exact_pool_cap(true, false, true), 0);
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure): the old baseline. <= 12 GiB: 18% of
        // the budget, 512 to 2048 MiB.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(2 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 1474));
        assert_eq!(default_card_limits_mb(Some(11229 * MIB)), (16, 2021));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 2048));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    #[test]
    fn window_room_follows_the_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::default_window_card_mb(None), 0);
        assert_eq!(super::default_window_card_mb(Some(6 * GIB)), 0);
        assert_eq!(super::default_window_card_mb(Some(8 * GIB)), 737);
        assert_eq!(super::default_window_card_mb(Some(11229 << 20)), 1010);
        assert_eq!(super::default_window_card_mb(Some(24 * GIB)), 1024);
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// A tail near the end of a committed 4 MiB cell must extend across the
    /// cell boundary into the contiguous committed `root_window` reach instead
    /// of truncating a root view at a single 4 MiB boundary.
    #[test]
    fn tail_of_extends_across_committed_root_window_cells() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let bytes = (3 * WINDOW) as usize;
        // SAFETY: fresh private committed allocation freed before return.
        let base = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        let cell = (base as u64).next_multiple_of(WINDOW);
        let ask = cell + WINDOW - 0x2_0000;
        let (start, len) = tail_of(ask, ask + 1);
        // SAFETY: releasing our own allocation.
        unsafe { VirtualFree(base, 0, MEM_RELEASE) };
        assert_eq!(start, cell + WINDOW - super::TAIL_STEP);
        assert!(
            start + len >= cell + 2 * WINDOW,
            "tail_of truncated at 4 MiB boundary: start={start:#x} len={len:#x} cell={cell:#x}"
        );
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }

    /// A root view's window reaches as far as the memory around it, in
    /// whole cells, never less than its cell and never past the most.
    #[test]
    fn root_windows_reach_the_committed_memory() {
        use super::root_extent;
        let cell = 0xcae4_00000u64;
        let most = 32 << 20;
        assert_eq!(root_extent(cell, WINDOW, cell + WINDOW, most), (cell, WINDOW));
        assert_eq!(root_extent(cell, WINDOW, cell + 0xbfd000 + 1, most), (cell, 12 << 20));
        assert_eq!(root_extent(cell, WINDOW, cell + (12 << 20) + 1, most), (cell, 16 << 20));
        assert_eq!(root_extent(cell, WINDOW, cell + (1 << 30), most), (cell, most));
        assert_eq!(root_extent(cell, 2 * WINDOW, cell + WINDOW, most), (cell, 2 * WINDOW));
    }

    /// The reach of committed memory stops where the commitment does.
    #[test]
    fn committed_reach_stops_at_the_end_of_committed_memory() {
        use super::committed_reach;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a fresh reservation of our own, freed below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 16 << 20, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        // SAFETY: inside the reservation just made.
        let done = unsafe { VirtualAlloc(base as *const _, 12 << 20, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!done.is_null());
        assert_eq!(committed_reach(base, base + (16 << 20)), base + (12 << 20));
        assert_eq!(committed_reach(base, base + (8 << 20)), base + (8 << 20));
        assert_eq!(committed_reach(base + (12 << 20), base + (16 << 20)), base + (12 << 20));
        // SAFETY: our own reservation, nothing else uses it.
        assert_ne!(unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) }, 0);
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

/// Whether a window with a side on the card has its CPU side in plain
/// memory (`VICTORY_WINDOW_PLAIN=1`; off by default). Only while the sends
/// go from memory of their own (`crate::host::send`, on by default), which
/// is then the only source the card copies from.
/// Whether `>= 64 KiB` local-VRAM title buffers use plain virtual memory for
/// their CPU diff mirror instead of a D3D12 L0 `shared_buffer` when
/// `VICTORY_SEND_OWN=1` (default ON; `VICTORY_CARD_PLAIN_STAGING=0` restores
/// D3D12 shared staging).
fn plain_card_staging() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_CARD_PLAIN_STAGING").is_none_or(|v| v != "0")
            && crate::host::sends_own()
            && !crate::host::upcheck::on()
    })
}

fn window_plain() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WINDOW_PLAIN").is_some_and(|v| v == "1") && crate::host::sends_own()
    })
}

/// Plain committed memory for a window's CPU side, released when dropped.
struct Plain(*mut u8);

// SAFETY: plain memory, written and read under the copy's own rules as a
// mapped buffer's would be.
unsafe impl Send for Plain {}
unsafe impl Sync for Plain {}

impl Plain {
    fn new(len: usize) -> Option<Plain> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a fresh allocation of our own, zeroed by the system.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        (!at.is_null()).then_some(Plain(at.cast()))
    }
}

impl Drop for Plain {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: our own allocation, which nothing maps any more (the copy
        // holding it is gone).
        unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
    }
}

/// Piece-aligned thread boundary for [`Shadow::differing`]. Uses saturating
/// subtraction so an unaligned `start` with `from < (start + from) % PIECE`
/// never underflows/wraps and drops the first piece.
#[inline]
fn parallel_compare_cut(start: usize, from: usize, to: usize, threads: usize, i: usize) -> usize {
    if i == threads {
        return to;
    }
    let at = from + (to - from) / threads * i;
    at.saturating_sub((start + at) % PIECE).max(from)
}

#[cfg(test)]
mod parallel_cut_tests {
    use super::{
        PIECE, bar_idle_ms_for, bar_idle_ms_for_tiers, effective_card_limits, parallel_compare_cut,
        window_mapped_cap_for,
    };

    #[test]
    fn bar_idle_ms_stays_warm_under_low_host_ram_until_vram_or_bar_cap_fills() {
        let gib = 1024u64 * 1024 * 1024;
        // Uncapped VRAM budget: stays warm 60 s / 5 s / 2 s.
        assert_eq!(bar_idle_ms_for(Some((32 * gib, 10 * gib)), 3 * gib, 6 * gib, false), 60_000);
        assert_eq!(bar_idle_ms_for(Some((32 * gib, 10 * gib)), 4_608 << 20, 6 * gib, false), 5_000);
        assert_eq!(bar_idle_ms_for(Some((32 * gib, 10 * gib)), 5_600 << 20, 6 * gib, false), 2_000);
        assert_eq!(bar_idle_ms_for(Some((32 * gib, 23 * gib)), gib, 6 * gib, false), 5_000);
        assert_eq!(bar_idle_ms_for(Some((32 * gib, 26 * gib)), gib, 6 * gib, false), 2_000);
        // Capped (8 GiB default): tightens to 15 s / 3 s / 1 s to keep VRAM under ceiling.
        assert_eq!(bar_idle_ms_for(Some((8 * gib, 4 * gib)), gib, 2 * gib, true), 15_000);
        assert_eq!(bar_idle_ms_for(Some((8 * gib, 4 * gib)), 1_600 << 20, 2 * gib, true), 3_000);
        assert_eq!(bar_idle_ms_for(Some((8 * gib, 6_600 << 20)), 512 << 20, 2 * gib, true), 1_000);
    }

    #[test]
    fn bar_idle_ms_tightens_under_commit_orange_and_red_even_when_vram_is_green() {
        use crate::residency::ResidencyTier::*;
        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(
            bar_idle_ms_for_tiers(Some((24 * gib, 10 * gib)), gib, 4 * gib, true, Green),
            15_000
        );
        assert_eq!(
            bar_idle_ms_for_tiers(Some((24 * gib, 10 * gib)), gib, 4 * gib, true, Yellow),
            15_000
        );
        assert_eq!(
            bar_idle_ms_for_tiers(Some((24 * gib, 10 * gib)), gib, 4 * gib, true, Orange),
            3_000
        );
        assert_eq!(
            bar_idle_ms_for_tiers(Some((24 * gib, 10 * gib)), gib, 4 * gib, true, Red),
            1_000
        );
        assert_eq!(
            bar_idle_ms_for_tiers(Some((32 * gib, 10 * gib)), gib, 6 * gib, false, Orange),
            5_000
        );
        assert_eq!(
            bar_idle_ms_for_tiers(Some((32 * gib, 10 * gib)), gib, 6 * gib, false, Red),
            2_000
        );
    }

    #[test]
    fn card_limits_preserves_64k_min_under_8g_vram_cap() {
        let gib = 1024u64 * 1024 * 1024;
        assert_eq!(effective_card_limits(Some(8 * gib), None, None), (64 << 10, 2048 << 20));
        assert_eq!(effective_card_limits(Some(32 * gib), None, None), (64 << 10, 8192 << 20));
        // Explicit overrides still win.
        assert_eq!(effective_card_limits(Some(8 * gib), Some(4), Some(1024)), (4 << 20, 1024 << 20));
        // BAR window budget clamps to a 64 MiB multiple of max(512 MiB, cap/10) under a VRAM cap.
        assert_eq!(window_mapped_cap_for(6 * gib, Some(8 * gib)), 768 << 20);
        assert_eq!(window_mapped_cap_for(6 * gib, Some(16 * gib)), 1_600 << 20);
        assert_eq!(window_mapped_cap_for(6 * gib, Some(2 * gib)), 512 << 20);
        assert_eq!(window_mapped_cap_for(6 * gib, None), 6 * gib);
        assert_eq!(window_mapped_cap_for(0, Some(8 * gib)), 0);
    }

    #[test]
    fn sparse_loose_window_shadow_end_to_end_saves_shared_ram_and_cpu_commit() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = crate::host::host() else {
            return;
        };
        if !crate::sparse_buf::tier2_supported() || !crate::shadow::cards() || !host.card_ready() || !crate::host::sends_own() {
            return;
        }
        let _tier_lock = crate::residency::lock_tiers_for_test();
        let _sparse_lock = crate::sparse_buf::lock_for_test();
        crate::residency::reset_tiers_for_test();
        crate::sparse_buf::reclaim_now_for_test();
        const LEN: usize = 12 << 20;
        const TILE: usize = crate::sparse_buf::TILE_BYTES;
        // SAFETY: private committed title test memory freed before return.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        let start = mem as u64;
        struct Guard(usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                // SAFETY: releases our own test allocation.
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(start as usize);

        // Write unique payloads in only 2 of the 192 tiles (tile 5 and tile 180).
        let off_a = 5 * TILE + 256;
        let off_b = 180 * TILE + 1024;
        // SAFETY: inside our committed test memory.
        unsafe {
            ((start as usize + off_a) as *mut u32).write_volatile(0xCAFE_BABE);
            ((start as usize + off_b) as *mut u32).write_volatile(0xDEAD_BEEF);
        }

        let cpu_before = crate::sparse_buf::cpu_commit_bytes();
        let gpu_before = crate::sparse_buf::mapped_bytes();
        let shadow = super::make_sparse_window(start, LEN as u64).expect("make_sparse_window");
        let _weak = super::carded(&shadow);
        assert!(shadow.is_sparse());
        assert_eq!(shadow.sparse_mapped_bytes(), 0);
        assert_eq!(crate::sparse_buf::cpu_commit_bytes(), cpu_before);

        // Refresh ONLY two small sub-ranges inside tile 5 and tile 180!
        shadow.update(start as usize + off_a, 64);
        shadow.update(start as usize + off_b, 64);
        // CPU mirror committed ONLY 128 KiB (2 × 64 KiB) out of 12 MiB virtual!
        assert_eq!(crate::sparse_buf::cpu_commit_bytes(), cpu_before + (2 * TILE) as u64);

        // Execute a real Host submission referencing the sparse shadow:
        // `card_dirty()` expands unmapped tiles to full 64 KiB, `card_before()` maps
        // ONLY tiles 5 & 180 on the queue and uploads them via `send::take`.
        let (readback, rb_ptr) = host.shared_buffer((2 * TILE) as u64).expect("readback");
        let list = host.new_list().expect("list");
        // SAFETY: open list, live buffers, valid ranges.
        unsafe {
            list.list.CopyBufferRegion(&readback, 0, &shadow.buffer, (5 * TILE) as u64, TILE as u64);
            list.list.CopyBufferRegion(&readback, TILE as u64, &shadow.buffer, (180 * TILE) as u64, TILE as u64);
        }
        list.close();
        host.execute(&[&list]);

        assert_eq!(shadow.sparse_mapped_bytes(), (2 * TILE) as u64);
        assert_eq!(crate::sparse_buf::mapped_bytes(), gpu_before + (2 * TILE) as u64);
        // Verify exact payload AND zero-filled surrounding bytes in both tiles.
        // SAFETY: GPU execution finished; `rb_ptr` maps 128 KiB.
        unsafe {
            let got_a = rb_ptr.add(256).cast::<u32>().read_volatile();
            let got_b = rb_ptr.add(TILE + 1024).cast::<u32>().read_volatile();
            let pad_a = rb_ptr.cast::<u32>().read_volatile();
            let pad_b = rb_ptr.add(TILE).cast::<u32>().read_volatile();
            assert_eq!(got_a, 0xCAFE_BABE);
            assert_eq!(got_b, 0xDEAD_BEEF);
            assert_eq!(pad_a, 0);
            assert_eq!(pad_b, 0);
        }

        // Verify `card_held` safely reads uncommitted tiles as zeros without committing them.
        let uncommitted_sample = shadow.card_held(0, 64);
        assert!(uncommitted_sample.iter().all(|&b| b == 0));
        assert_eq!(crate::sparse_buf::cpu_commit_bytes(), cpu_before + (2 * TILE) as u64);

        // Also verify `evict_cold_sparse_windows` evicts an idle unreferenced sparse window from `LOOSE`.
        let key = (start, LEN as u64);
        shadow.used.store(0, std::sync::atomic::Ordering::Relaxed);
        {
            let mut map = super::LOOSE.write().unwrap_or_else(|e| e.into_inner());
            map.insert(key, shadow);
        }
        // Advance frame counter past `IDLE_FRAMES = 4` so `long_ago(0, 0, 4)` holds even in unit tests.
        crate::frame::advance_for_test(5);
        let evicted = super::evict_cold_sparse_windows(TILE as u64, 0);
        assert_eq!(evicted, (2 * TILE) as u64, "expected cold sparse window mapped bytes to evict");
        assert!(!super::LOOSE.read().unwrap_or_else(|e| e.into_inner()).contains_key(&key));
        // Flush fence-quarantined retirements + sparse tile pool -> 100% clean reclamation.
        crate::host::bury_all_for_test();
        crate::sparse_buf::reclaim_now_for_test();
        assert_eq!(crate::sparse_buf::cpu_commit_bytes(), cpu_before);
        assert_eq!(crate::sparse_buf::mapped_bytes(), gpu_before);
    }

    #[test]
    fn unaligned_start_first_cut_never_underflows_or_drops_first_piece() {
        for start in [1usize, 4096, PIECE - 16, 0x1_0000_1234] {
            for from in [0usize, 16, 4096, PIECE - 1, PIECE + 32] {
                let to = from + 32 * 1024 * 1024 + 137;
                let threads = 4;
                let cuts: Vec<usize> = (0..=threads)
                    .map(|i| parallel_compare_cut(start, from, to, threads, i))
                    .collect();
                assert_eq!(cuts[0], from, "start={start:#x} from={from}");
                assert_eq!(cuts[threads], to, "start={start:#x} from={from}");
                for w in cuts.windows(2) {
                    assert!(w[0] <= w[1], "non-monotonic cuts: {cuts:?}");
                }
                for &c in &cuts[1..threads] {
                    if c > from {
                        assert_eq!((start + c) % PIECE, 0, "cut {c} not piece-aligned for start={start:#x}");
                    }
                }
            }
        }
    }

    #[test]
    fn walk_ranged_matches_walk_exactly() {
        use super::PAGE;
        let base = 100usize;
        let start = base * PAGE + 128;
        let pages = 48usize;
        let end = start + pages * PAGE - 512;
        let cases = [
            (start, end),
            (start + 1024, end - 2048),
            (base * PAGE + 5 * PAGE, base * PAGE + 20 * PAGE),
            (base * PAGE + 5 * PAGE + 77, base * PAGE + 6 * PAGE + 13),
        ];
        let written = vec![
            (base - 1, 50u64),
            (base, 5u64),
            (base + 1, 15u64),
            (base + 2, 25u64),
            (base + 5, 10u64),
            (base + 6, 12u64),
            (base + 7, 30u64),
            (base + 8, 30u64),
            (base + 10, 40u64),
            (base + 19, 11u64),
            (base + 20, 99u64),
            (base + pages + 5, 99u64),
        ];
        for &(from, to) in &cases {
            let first = from / PAGE;
            let last = (to - 1) / PAGE;
            let scoped: Vec<(usize, u64)> = written.iter().copied().filter(|&(p, _)| p >= first && p <= last).collect();
            for ranged in [10u64, 20, 35] {
                let mut a = vec![0u64; pages + 2];
                a[2] = 25;
                a[7] = 35;
                a[10] = 15;
                let mut b = a.clone();
                let res_walk = super::Shadow::walk(&mut a, base, (from, to), (start, end), 100, &scoped, ranged);
                let res_fast = super::Shadow::walk_ranged(&mut b, base, (from, to), (start, end), 100, &scoped, ranged);
                assert_eq!(res_fast, res_walk, "from={from} to={to} ranged={ranged}");
                assert_eq!(b, a, "copied pages mismatch for from={from} to={to} ranged={ranged}");
                // Also verify walk_ranged handles unclipped `written` identically.
                let mut c = vec![0u64; pages + 2];
                c[2] = 25;
                c[7] = 35;
                c[10] = 15;
                let res_unclipped = super::Shadow::walk_ranged(&mut c, base, (from, to), (start, end), 100, &written, ranged);
                assert_eq!(res_unclipped, res_walk);
                assert_eq!(c, a);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_changed_runs_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        // SAFETY: AVX2 detected above.
        let run_avx2 = |a: &[u8], b: &[u8]| unsafe { super::changed_runs_avx2(a, b) };
        for len in [0usize, 1, 7, 15, 31, 32, 33, 63, 64, 127, 128, 129, 255, 512, 4096] {
            let was: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
            // Identical
            assert_eq!(run_avx2(&was, &was), super::changed_runs_scalar(&was, &was));
            // Fully differing
            let inv: Vec<u8> = was.iter().map(|b| !b).collect();
            assert_eq!(run_avx2(&inv, &was), super::changed_runs_scalar(&inv, &was));
            // Alternating bytes
            let alt: Vec<u8> = was
                .iter()
                .enumerate()
                .map(|(i, &b)| if i & 1 == 0 { b ^ 0x55 } else { b })
                .collect();
            assert_eq!(run_avx2(&alt, &was), super::changed_runs_scalar(&alt, &was));
            // Sparse multi-width diffs across 32/128-byte boundaries
            if len >= 64 {
                let mut sparse = was.clone();
                for &at in &[0, 31, 32, 33, len / 2 - 1, len / 2, len / 2 + 1, len - 1] {
                    sparse[at] ^= 0x81;
                }
                assert_eq!(run_avx2(&sparse, &was), super::changed_runs_scalar(&sparse, &was));
            }
        }
    }

    #[test]
    fn announced_uploads_clean_fast_path_and_exact_span_copy() {
        // 1) Pure state-machine test of `AnnouncedWrites`: coalescing, partial
        //    extraction, and clean fast-path reset.
        let aw = super::AnnouncedWrites::new();
        assert!(!aw.is_enrolled());
        assert!(!aw.has_dirty());
        aw.enroll();
        assert!(aw.is_enrolled());
        assert!(aw.take_overlapping(0x1000, 0x2000).is_empty());

        // Adjacent and overlapping spans coalesce into one sorted range.
        aw.announce(0x1100, 0x1200);
        aw.announce(0x1200, 0x1280);
        aw.announce(0x1180, 0x1240);
        aw.announce(0x1800, 0x1900);
        assert!(aw.has_dirty());
        // Partial query [0x1000, 0x1400) extracts only [0x1100, 0x1280), leaving [0x1800, 0x1900) queued.
        assert_eq!(aw.take_overlapping(0x1000, 0x1400), vec![(0x1100, 0x1280)]);
        assert!(aw.has_dirty());
        // Mid-span split [0x1840, 0x1880) leaves [0x1800, 0x1840) and [0x1880, 0x1900).
        assert_eq!(aw.take_overlapping(0x1840, 0x1880), vec![(0x1840, 0x1880)]);
        assert_eq!(aw.take_overlapping(0x1000, 0x2000), vec![(0x1800, 0x1840), (0x1880, 0x1900)]);
        assert!(!aw.has_dirty());

        // 2) Live `Shadow` integration (if D3D12 adapter is present): verify
        //    enrollment requires write-combined memory, exact span copy, and
        //    shader write auto-disables enrollment.
        let Some(host) = crate::host::host() else { return };
        let len = 64 << 10;
        let mut title = vec![0x11u8; len];
        let base = title.as_mut_ptr() as u64;
        let Some((buffer, data)) = host.upload_buffer(len as u64) else { return };
        let shadow = super::Shadow::new(buffer, data, 0, base, len as u64);
        // Not write-combined yet: enrollment is refused.
        assert!(!shadow.enroll_announced());
        // Register as write-combined and reset cached `wc` probe.
        super::title_memory_write_combined(base as usize, len);
        shadow.wc.store(0, super::Ordering::Relaxed);
        assert!(shadow.enroll_announced());
        // Fill destination with sentinel 0x00 and announce a single 256-byte write.
        // SAFETY: `data` maps `len` bytes of the upload buffer.
        unsafe { std::ptr::write_bytes(data, 0x00, len) };
        title[0x1200..0x1300].fill(0xAB);
        shadow.announce_write(base as usize + 0x1200, 0x100);
        let copied = shadow.update_announced(base as usize, base as usize + len);
        assert_eq!(copied, 0x100, "must copy only the exact announced 256-byte span");
        // SAFETY: `data` maps `len` bytes of the upload buffer.
        let got = unsafe { std::slice::from_raw_parts(data, len) };
        assert!(got[..0x1200].iter().all(|&b| b == 0x00));
        assert!(got[0x1200..0x1300].iter().all(|&b| b == 0xAB));
        assert!(got[0x1300..].iter().all(|&b| b == 0x00));
        // Second refresh with no new announcements copies 0 bytes.
        assert_eq!(shadow.update_announced(base as usize, base as usize + len), 0);
        // Declaring a shader write immediately disables announcement mode.
        shadow.writing(base as usize, 0x100);
        assert!(!shadow.announced.is_enrolled());
        super::write_combined_freed(base as usize, len);
    }

    #[test]
    #[ignore = "benchmark"]
    fn traversal_announced_uploads() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_STATE_COMMON, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ID3D12Resource,
        };
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const MEM_WRITE_WATCH: u32 = 0x0020_0000;

        // Part A: Verified write-combined buffer class vs Pluh's current refresh
        // path, calibrated from `victory-pluh-play-20261203-002409`:
        // 5,891 refresh checks/frame across write-combined upload memory,
        // 5,066 clean (86%) and 825 dirty (14%) with 256 B..2 KiB CPU writes.
        // Measures CPU refresh + submission time AND real D3D12 GPU queue wait!
        if let Some(host) = crate::host::host() {
            const TOTAL_BYTES: usize = 32 << 20; // 32 MiB WC upload ring
            const ITEMS: usize = 5_891;
            const DIRTY_ITEMS: usize = 825; // 14% dirty, 86% clean
            // SAFETY: write-watched allocation owned by this benchmark.
            let mem = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    TOTAL_BYTES,
                    MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                    PAGE_READWRITE,
                )
                .cast::<u8>()
            };
            assert!(!mem.is_null());
            let base = mem as usize;
            super::title_memory_write_combined(base, TOTAL_BYTES);
            let _tracked = crate::watch::track(base, TOTAL_BYTES, false);

            let (up_stock, ptr_stock) = host.upload_buffer(TOTAL_BYTES as u64).expect("upload stock");
            let (up_ann, ptr_ann) = host.upload_buffer(TOTAL_BYTES as u64).expect("upload announced");
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: TOTAL_BYTES as u64,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let mut dst_gpu: Option<ID3D12Resource> = None;
            // SAFETY: plain default-heap buffer creation.
            unsafe {
                host.device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COMMON,
                        None,
                        &mut dst_gpu,
                    )
                    .expect("card buffer");
            }
            let dst_gpu = dst_gpu.expect("card buffer");
            let shadow_stock = super::Shadow::new(up_stock.clone(), ptr_stock, 0, base as u64, TOTAL_BYTES as u64);
            let shadow_ann = super::Shadow::new(up_ann.clone(), ptr_ann, 0, base as u64, TOTAL_BYTES as u64);
            assert!(shadow_ann.enroll_announced());

            // Seed initial contents so stock write-watch is primed.
            // SAFETY: `mem` is `TOTAL_BYTES` committed RW memory.
            unsafe { std::ptr::write_bytes(mem, 0x3C, TOTAL_BYTES) };
            let _ = shadow_stock.update(base, TOTAL_BYTES);
            shadow_ann.announce_write(base, TOTAL_BYTES);
            let _ = shadow_ann.update_announced(base, base + TOTAL_BYTES);

            // Precompute 5,891 item descriptors (4 KiB stride slots, 256 B..2 KiB dirty writes).
            let items: Vec<(usize, usize, bool)> = (0..ITEMS)
                .map(|i| {
                    let off = (i * 4096) % (TOTAL_BYTES - 4096);
                    let len = [256usize, 512, 1024, 2048][i & 3];
                    let dirty = (i * DIRTY_ITEMS) / ITEMS != ((i + 1) * DIRTY_ITEMS) / ITEMS;
                    (base + off, len, dirty)
                })
                .collect();

            let runs: usize = std::env::var("VICTORY_BENCH_RUNS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(15);

            // 1) Stock Pluh refresh path: write-watch query + 4 KiB page copy + D3D12 CopyBufferRegion + GPU wait.
            let mut stock_cpu_best = f64::INFINITY;
            let mut stock_gpu_best = f64::INFINITY;
            let mut stock_bytes = 0usize;
            for r in 0..=runs {
                for &(addr, len, dirty) in &items {
                    if dirty {
                        // SAFETY: inside committed `mem`.
                        unsafe { std::ptr::write_bytes(addr as *mut u8, (r as u8).wrapping_add(1), len) };
                    }
                }
                let t_cpu = std::time::Instant::now();
                let mut copied = 0usize;
                let mut gpu_ranges = Vec::with_capacity(DIRTY_ITEMS);
                for &(addr, len, _) in &items {
                    if !shadow_stock.nothing_new(addr, len) {
                        let c = shadow_stock.update(addr, len);
                        copied += c;
                        if c > 0 {
                            gpu_ranges.push(((addr - base) as u64, c as u64));
                        }
                    }
                }
                let list = host.new_list().expect("list");
                list.keep(&up_stock);
                list.keep(&dst_gpu);
                for &(off, sz) in &gpu_ranges {
                    // SAFETY: valid non-overlapping upload -> GPU copy.
                    unsafe { list.list.CopyBufferRegion(&dst_gpu, off, &up_stock, off, sz) };
                }
                list.close();
                let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;
                let t_gpu = std::time::Instant::now();
                host.execute_sync_internal(&list);
                let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
                if r > 0 {
                    stock_cpu_best = stock_cpu_best.min(cpu_ms);
                    stock_gpu_best = stock_gpu_best.min(gpu_ms);
                    stock_bytes = copied;
                }
            }

            // 2) Announcement-driven upload path (`VICTORY_ANNOUNCE_UPLOADS=1`):
            //    1-atomic clean check + exact announced byte-span copy + D3D12 CopyBufferRegion + GPU wait.
            let mut ann_cpu_best = f64::INFINITY;
            let mut ann_gpu_best = f64::INFINITY;
            let mut ann_bytes = 0usize;
            for r in 0..=runs {
                for &(addr, len, dirty) in &items {
                    if dirty {
                        // SAFETY: inside committed `mem`.
                        unsafe { std::ptr::write_bytes(addr as *mut u8, (r as u8).wrapping_add(1), len) };
                        shadow_ann.announce_write(addr, len);
                    }
                }
                let t_cpu = std::time::Instant::now();
                let mut copied = 0usize;
                let mut gpu_ranges = Vec::with_capacity(DIRTY_ITEMS);
                for &(addr, len, _) in &items {
                    if shadow_ann.announced.has_dirty() {
                        let spans = shadow_ann.announced.take_overlapping(addr, addr + len);
                        for (a, b) in spans {
                            shadow_ann.copy(a, b);
                            let sz = b - a;
                            copied += sz;
                            gpu_ranges.push(((a - base) as u64, sz as u64));
                        }
                    }
                }
                let list = host.new_list().expect("list");
                list.keep(&up_ann);
                list.keep(&dst_gpu);
                for &(off, sz) in &gpu_ranges {
                    // SAFETY: valid non-overlapping upload -> GPU copy.
                    unsafe { list.list.CopyBufferRegion(&dst_gpu, off, &up_ann, off, sz) };
                }
                list.close();
                let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;
                let t_gpu = std::time::Instant::now();
                host.execute_sync_internal(&list);
                let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
                if r > 0 {
                    ann_cpu_best = ann_cpu_best.min(cpu_ms);
                    ann_gpu_best = ann_gpu_best.min(gpu_ms);
                    ann_bytes = copied;
                }
            }

            println!(
                "announced uploads ({ITEMS} checks, {DIRTY_ITEMS} dirty WC writes, best of {runs}):"
            );
            println!(
                "  CPU refresh+submit: stock {stock_cpu_best:6.3} ms -> VICTORY_ANNOUNCE_UPLOADS=1 {ann_cpu_best:6.3} ms  cut {:5.1}% ({:.2}x)",
                (1.0 - ann_cpu_best / stock_cpu_best) * 100.0,
                stock_cpu_best / ann_cpu_best,
            );
            println!(
                "  GPU queue wait:     stock {stock_gpu_best:6.3} ms -> VICTORY_ANNOUNCE_UPLOADS=1 {ann_gpu_best:6.3} ms  cut {:5.1}%",
                (1.0 - ann_gpu_best / stock_gpu_best) * 100.0,
            );
            println!(
                "  Bytes uploaded:     stock {:6.1} KiB -> VICTORY_ANNOUNCE_UPLOADS=1 {:6.1} KiB  cut {:5.1}%",
                stock_bytes as f64 / 1024.0,
                ann_bytes as f64 / 1024.0,
                (1.0 - ann_bytes as f64 / stock_bytes as f64) * 100.0,
            );

            super::write_combined_freed(base, TOTAL_BYTES);
            // SAFETY: freeing our VirtualAlloc region after shadows are dropped.
            drop(shadow_stock);
            drop(shadow_ann);
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }

        // Part B: `changed_runs` AVX2 (`VICTORY_SHADOW_SIMD=1`) on 12 MiB/frame
        // of 4 KiB pages (matching `merge_under_writes` / `land` diff volume).
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            const PAGES: usize = 3072; // 12 MiB
            const SZ: usize = 4096;
            let was: Vec<u8> = (0..PAGES * SZ).map(|i| ((i * 29) >> 4) as u8).collect();
            for (label, dirty_every, diff_bytes) in [
                ("12 MiB (5% pages dirty, 64 B diff)", 20usize, 64usize),
                ("12 MiB (50% pages dirty, 256 B diff)", 2usize, 256usize),
            ] {
                let mut now = was.clone();
                for p in (0..PAGES).step_by(dirty_every) {
                    let off = p * SZ + 1024;
                    for b in &mut now[off..off + diff_bytes] {
                        *b ^= 0x5A;
                    }
                }
                let time_diff = |f: fn(&[u8], &[u8]) -> Vec<(usize, usize)>| {
                    let mut best = f64::INFINITY;
                    for r in 0..10 {
                        let t0 = std::time::Instant::now();
                        let mut count = 0usize;
                        for p in 0..PAGES {
                            let s = p * SZ;
                            count += f(&now[s..s + SZ], &was[s..s + SZ]).len();
                        }
                        std::hint::black_box(count);
                        let ms = t0.elapsed().as_secs_f64() * 1e3;
                        if r > 0 {
                            best = best.min(ms);
                        }
                    }
                    best
                };
                let scalar_ms = time_diff(super::changed_runs_scalar);
                let avx2_ms = time_diff(|a, b| {
                    // SAFETY: AVX2 detected above.
                    unsafe { super::changed_runs_avx2(a, b) }
                });
                println!(
                    "changed_runs {label}: scalar {scalar_ms:6.3} ms -> VICTORY_SHADOW_SIMD=1 {avx2_ms:6.3} ms  cut {:5.1}% ({:.2}x)",
                    (1.0 - avx2_ms / scalar_ms) * 100.0,
                    scalar_ms / avx2_ms,
                );
            }
        }
    }
}
