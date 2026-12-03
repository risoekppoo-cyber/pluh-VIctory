//! Phase 2 (R26): 64 KiB Tier-4 Sparse Virtual Buffer Pool for `LOOSE` windows.
//!
//! `LOOSE` windows (`4–12 MiB` root/mesh windows outside explicit title buffers)
//! previously spilled `4.0–5.2 GiB` into DXGI `shared_buffer()` system RAM once
//! the BAR window budget filled, committing 100% of every 4–12 MiB span even
//! when shaders only touched a handful of `64 KiB` pages (and duplicating bytes
//! across overlapping root windows).
//!
//! Here each sparse window pairs:
//! - GPU side ([`SparseBuf`]): a D3D12 `CreateReservedResource` buffer
//!   (`D3D12_RESOURCE_DIMENSION_BUFFER`, `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS`)
//!   starting with **0 bytes** of physical VRAM. `64 KiB` tiles are allocated on
//!   demand from a unified `64 MiB` `D3D12_HEAP_TYPE_DEFAULT` +
//!   `D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS` heap pool and bound via batched
//!   `ID3D12CommandQueue::UpdateTileMappings` immediately ahead of `CopyBufferRegion`.
//! - CPU side ([`SparseMirror`]): a `VirtualAlloc(MEM_RESERVE, PAGE_NOACCESS)`
//!   reservation whose `64 KiB` pages are committed on first touch via
//!   `VirtualAlloc(MEM_COMMIT, PAGE_READWRITE)` (guaranteed zero-filled by Windows),
//!   eliminating ~90–95% of host commit for sparsely touched windows.
//!
//! Zero-stale-bytes invariant for recycled GPU tiles:
//! Whenever a `64 KiB` tile is mapped on the GPU for the first time, the caller
//! expands its dirty upload range to the full `64 KiB` tile from [`SparseMirror`]
//! (title bytes + Windows zero-fill), so `CopyBufferRegion` overwrites all 65,536
//! bytes before any shader reads it.
//!
//! Safety invariant for reclamation:
//! Tiles of a dropped sparse window enter a fence-gated `RESTING` quarantine
//! (`REST_MS` + `host::quarantine_ready`) before returning to `POOL`, and any
//! `64 MiB` heap whose 1,024 tiles are all free is immediately released back to DXGI.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

use crate::host::host;

/// Hardware tile granularity for D3D12 reserved buffers (64 KiB).
pub(crate) const TILE_BYTES: usize = 64 << 10;
const TILE_U64: u64 = TILE_BYTES as u64;

/// Tiles in one pooled `DEFAULT` buffer heap (`64 MiB`).
const HEAP_TILES: u32 = 1024;
const HEAP_BYTES: u64 = HEAP_TILES as u64 * TILE_U64;

/// Minimum rest duration (ms) in addition to the GPU submission quarantine fence
/// before freed sparse buffer tiles return to `POOL`.
const REST_MS: u64 = 500;

/// Routing mode for `LOOSE` windows (`VICTORY_SPARSE_WINDOWS`):
/// - `Off`: disabled (`=0`, or uncapped VRAM without explicit opt-in).
/// - `Overflow`: BAR fast-path first, sparse reserved buffers for all overflow
///   windows instead of spilling into DXGI `shared_buffer()` (default under
///   `VICTORY_VRAM_BUDGET_MB`, or `=1`).
/// - `All`: route every `LOOSE` window through sparse reserved buffers (`=all`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SparseWindowMode {
    Off,
    Overflow,
    All,
}

/// Telemetry counters (`STATS`):
/// 0: live sparse buffers
/// 1: live virtual buffer bytes (sum of reserved widths)
/// 2: live mapped GPU tile bytes
/// 3: live `64 MiB` pool heap bytes
/// 4: live CPU committed mirror bytes
/// 5: cumulative `UpdateTileMappings` calls
/// 6: cumulative `UpdateTileMappings` microseconds
/// 7: cumulative `64 MiB` heaps returned to DXGI
/// 8: cumulative tiles mapped
/// 9: cumulative sparse buffers evicted under pressure
/// 10: cumulative mapped GPU bytes reclaimed via eviction
/// 11: cumulative tile allocation failures (VRAM cap / OOM)
pub(crate) static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];

fn parse_mode(value: Option<&str>, _capped: bool) -> SparseWindowMode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "off" | "false") => SparseWindowMode::Off,
        Some("all" | "2") => SparseWindowMode::All,
        Some("1" | "on" | "true" | "overflow") => SparseWindowMode::Overflow,
        // Live title telemetry showed LOOSE overflow windows touch ~67% of their
        // span (`3,084 / 4,596 MB`), so keeping them in BAR + 1-copy shared_buffer
        // beats duplicating 67% in both local VRAM and SparseMirror under <= 8 GiB
        // caps. Keep Phase 2 opt-in via `VICTORY_SPARSE_WINDOWS=overflow|all`.
        _ => SparseWindowMode::Off,
    }
}

/// Whether the host device supports Tier 2+ tiled resources (reads from NULL
/// tiles return 0 and writes are dropped safely without GPU page faults).
pub(crate) fn tier2_supported() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        let Some(host) = host() else {
            return false;
        };
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: querying D3D12 options into a struct of its exact size.
        let asked = unsafe {
            host.device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        asked.is_ok() && options.TiledResourcesTier.0 >= 2
    })
}

/// Active `LOOSE` sparse window routing mode. Requires card buffers, `send::own`
/// (so `Card::staging` is never read directly by the GPU), `!upcheck`, and
/// `TiledResourcesTier >= 2`.
pub(crate) fn mode() -> SparseWindowMode {
    static MODE: std::sync::OnceLock<SparseWindowMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let env_val = std::env::var("VICTORY_SPARSE_WINDOWS").ok();
        let wanted = parse_mode(env_val.as_deref(), crate::host::vram_budget_cap().is_some());
        if wanted == SparseWindowMode::Off {
            return SparseWindowMode::Off;
        }
        let Some(host) = host() else {
            return SparseWindowMode::Off;
        };
        if !crate::shadow::cards()
            || !host.card_ready()
            || !crate::host::sends_own()
            || crate::host::upcheck::on()
            || !tier2_supported()
        {
            return SparseWindowMode::Off;
        }
        tracing::info!(
            mode = ?wanted,
            cap_mb = effective_pool_cap_bytes() >> 20,
            "64 KiB sparse virtual buffer pool enabled for LOOSE windows (VICTORY_SPARSE_WINDOWS)"
        );
        wanted
    })
}

/// Optional explicit cap on sparse buffer pool heap bytes (`VICTORY_SPARSE_WINDOWS_MB`).
fn pool_cap_bytes() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("VICTORY_SPARSE_WINDOWS_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&mb| mb > 0)
            .map(|mb| mb << 20)
    })
}

/// Bounded local-VRAM heap ceiling for `sparse_buf` (`VICTORY_SPARSE_WINDOWS_MB`,
/// or `cap / 16` clamped `256..=1024 MiB` under a VRAM budget cap, or `4 GiB`
/// uncapped) so sparse `LOOSE` windows can never starve textures or RTs.
pub(crate) fn effective_pool_cap_bytes() -> u64 {
    if let Some(explicit) = pool_cap_bytes() {
        return explicit;
    }
    match crate::host::vram_budget_cap() {
        Some(cap) => (cap / 16).clamp(256 << 20, 1024 << 20),
        None => 4 << 30,
    }
}

/// Admission gate checked before creating a new `CreateReservedResource` sparse
/// window: once the bounded sparse pool is full or local VRAM enters `Orange`,
/// returns `false` so `shadow::loose()` falls back cleanly to `shared_buffer()`
/// instead of stranding unbacked `NULL` vertex tiles.
pub(crate) fn admit_window(len: u64) -> bool {
    if crate::residency::tier() >= crate::residency::ResidencyTier::Orange {
        return false;
    }
    let cap = effective_pool_cap_bytes();
    let heaps = STATS[3].load(Ordering::Relaxed);
    if heaps >= cap {
        return false;
    }
    // Budget assuming ~67% live density (measured on the title's LOOSE windows) so
    // already-admitted windows can finish mapping their touched tiles cleanly.
    let est_demand = (STATS[1].load(Ordering::Relaxed) * 2 / 3).saturating_add(len);
    est_demand <= cap
}

/// Fast check: whether `take_tiles()` currently has free tiles in existing heaps
/// OR headroom to allocate a new `64 MiB` heap. Used by `Host::card_before` to
/// skip unmappable sparse ranges *before* `send::take` copies them.
pub(crate) fn can_allocate_tiles() -> bool {
    if free_bytes() > 0 {
        return true;
    }
    if !crate::residency::commit_has_room() {
        return false;
    }
    if STATS[3].load(Ordering::Relaxed).saturating_add(HEAP_BYTES) > effective_pool_cap_bytes() {
        return false;
    }
    if let Some(host) = host()
        && let Some([budget, used, ..]) = host.video_memory()
        && budget > 0
        && u128::from(used.saturating_add(HEAP_BYTES)) * 100 > u128::from(budget) * 97
    {
        return false;
    }
    true
}

/// Currently mapped physical GPU tile bytes across all live sparse windows.
pub(crate) fn mapped_bytes() -> u64 {
    STATS[2].load(Ordering::Relaxed)
}

/// Currently allocated `64 MiB` `DEFAULT` buffer tile-heap bytes.
pub(crate) fn heap_bytes() -> u64 {
    STATS[3].load(Ordering::Relaxed)
}

/// Free (unassigned) tile bytes inside already-allocated `64 MiB` buffer tile heaps.
pub(crate) fn free_bytes() -> u64 {
    STATS[3].load(Ordering::Relaxed).saturating_sub(STATS[2].load(Ordering::Relaxed))
}

/// Total virtual address space spanned by live sparse reserved buffers.
pub(crate) fn virtual_bytes() -> u64 {
    STATS[1].load(Ordering::Relaxed)
}

/// Total CPU host commit currently backing touched `64 KiB` pages of `SparseMirror`s.
pub(crate) fn cpu_commit_bytes() -> u64 {
    STATS[4].load(Ordering::Relaxed)
}

/// Records cold sparse-window eviction telemetry.
pub(crate) fn note_evicted(count: u64, mapped: u64) {
    STATS[9].fetch_add(count, Ordering::Relaxed);
    STATS[10].fetch_add(mapped, Ordering::Relaxed);
}

/// One `64 MiB` `DEFAULT` `ALLOW_ONLY_BUFFERS` heap and its sorted, coalesced
/// free runs `(first_tile, tile_count)`.
struct Heap {
    heap: ID3D12Heap,
    free: Vec<(u32, u32)>,
}

// SAFETY: `ID3D12Heap` is free-threaded; `free` is plain indices under `POOL`.
unsafe impl Send for Heap {}

impl Heap {
    fn free_tiles(&self) -> u32 {
        self.free.iter().map(|r| r.1).sum()
    }
}

static POOL: Mutex<Vec<Option<Heap>>> = Mutex::new(Vec::new());

/// Freed tile runs resting past GPU submission completion + `REST_MS` before
/// returning to `POOL`: `(ready_ms, quarantine_until, heap_index, runs)`.
static RESTING: Mutex<VecDeque<(u64, u64, usize, Vec<(u32, u32)>)>> = Mutex::new(VecDeque::new());

/// Returns fence-completed resting tile runs to `POOL` and releases 100%-empty
/// `64 MiB` heaps back to DXGI. Returns total heap bytes released to DXGI.
pub(crate) fn reclaim() -> u64 {
    reclaim_inner(crate::host::now_ms(), false, false)
}

/// Reclaims completed tiles and releases ALL 100%-empty heaps (even the last
/// spare heap) under high VRAM pressure (`Orange`/`Red`). Returns heap bytes freed.
pub(crate) fn reclaim_aggressive() -> u64 {
    reclaim_inner(crate::host::now_ms(), false, true)
}

#[cfg(test)]
pub(crate) fn reclaim_now_for_test() -> u64 {
    reclaim_inner(u64::MAX, true, true)
}

/// Serializes unit tests that inspect process-global sparse tile/commit counters
/// (`MAPPED_BYTES`, `POOL`, `STATS`) so parallel test threads cannot race on them.
#[cfg(test)]
pub(crate) fn lock_for_test() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn reclaim_inner(now_ms: u64, force_ready: bool, drop_last_empty: bool) -> u64 {
    let mut ready = Vec::new();
    {
        let mut q = RESTING.lock().unwrap_or_else(|e| e.into_inner());
        let mut kept = VecDeque::with_capacity(q.len());
        while let Some((at_ms, until, index, runs)) = q.pop_front() {
            if force_ready || (at_ms <= now_ms && crate::host::quarantine_ready(until)) {
                ready.push((index, runs));
            } else {
                kept.push_back((at_ms, until, index, runs));
            }
        }
        *q = kept;
    }
    let mut freed_heap_bytes = 0u64;
    if !ready.is_empty() || drop_last_empty {
        let mut dropped_heaps: Vec<ID3D12Heap> = Vec::new();
        {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            for (index, runs) in ready {
                if let Some(Some(h)) = pool.get_mut(index) {
                    coalesce_free(&mut h.free, &runs);
                }
            }
            let mut live_count = pool.iter().flatten().count();
            for slot in &mut *pool {
                let all_free = slot.as_ref().is_some_and(|h| h.free_tiles() == HEAP_TILES);
                if all_free
                    && (drop_last_empty || live_count > 1)
                    && let Some(h) = slot.take()
                {
                    dropped_heaps.push(h.heap);
                    live_count -= 1;
                    freed_heap_bytes += HEAP_BYTES;
                    STATS[3].fetch_sub(HEAP_BYTES, Ordering::Relaxed);
                    STATS[7].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        // Drop COM heaps outside `POOL`.
        drop(dropped_heaps);
    }
    freed_heap_bytes
}

fn coalesce_free(free: &mut Vec<(u32, u32)>, added: &[(u32, u32)]) {
    free.extend_from_slice(added);
    free.sort_unstable();
    let mut joined: Vec<(u32, u32)> = Vec::with_capacity(free.len());
    for &(from, count) in free.iter() {
        if count == 0 {
            continue;
        }
        match joined.last_mut() {
            Some(last) if last.0 + last.1 == from => last.1 += count,
            _ => joined.push((from, count)),
        }
    }
    *free = joined;
}

fn queue_resting(by_heap: BTreeMap<usize, Vec<(u32, u32)>>, ready_now: bool) {
    if by_heap.is_empty() {
        return;
    }
    let ready_ms = if ready_now { 0 } else { crate::host::now_ms().saturating_add(REST_MS) };
    let until = if ready_now { 0 } else { crate::host::quarantine_until() };
    let mut q = RESTING.lock().unwrap_or_else(|e| e.into_inner());
    for (index, runs) in by_heap {
        if !runs.is_empty() {
            q.push_back((ready_ms, until, index, runs));
        }
    }
}

/// Allocates up to `want` `64 KiB` tiles from `POOL`, growing new `64 MiB`
/// `DEFAULT` `ALLOW_ONLY_BUFFERS` heaps when needed and permitted by VRAM headroom.
/// Returns `(heap, heap_index, runs)` chunks whose combined tile count is `<= want`
/// (usually `== want` in a single heap).
fn take_tiles(device: &ID3D12Device, want: u32) -> Vec<(ID3D12Heap, usize, Vec<(u32, u32)>)> {
    if want == 0 {
        return Vec::new();
    }
    reclaim();
    let mut out: Vec<(ID3D12Heap, usize, Vec<(u32, u32)>)> = Vec::new();
    let mut remaining = want;
    // Pass 1: satisfy from already-resident heaps (zero new DXGI VRAM).
    {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        for (index, slot) in pool.iter_mut().enumerate() {
            if remaining == 0 {
                break;
            }
            let Some(h) = slot.as_mut() else {
                continue;
            };
            if h.free.is_empty() {
                continue;
            }
            let runs = take_from_heap(h, &mut remaining);
            if !runs.is_empty() {
                out.push((h.heap.clone(), index, runs));
            }
        }
    }
    // Pass 2: grow fresh 64 MiB heaps completely OUTSIDE `POOL` so `CreateHeap`,
    // `MakeResident`, and GPU mapping checkpoints never block concurrent threads.
    let cap = effective_pool_cap_bytes();
    while remaining > 0 {
        if STATS[3].load(Ordering::Relaxed).saturating_add(HEAP_BYTES) > cap {
            STATS[11].fetch_add(1, Ordering::Relaxed);
            break;
        }
        // Guard against breaching a hard VRAM cap when allocating a new 64 MiB heap.
        if let Some(host) = host()
            && let Some([budget, used, ..]) = host.video_memory()
            && budget > 0
            && u128::from(used.saturating_add(HEAP_BYTES)) * 100 > u128::from(budget) * 97
        {
            STATS[11].fetch_add(1, Ordering::Relaxed);
            break;
        }
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: HEAP_BYTES,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | crate::host::not_resident(),
        };
        let mut made: Option<ID3D12Heap> = None;
        // SAFETY: plain heap creation into our out pointer.
        if let Err(e) = unsafe { device.CreateHeap::<ID3D12Heap>(&raw const desc, &raw mut made) } {
            crate::residency::allocation_error(&e);
            STATS[11].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(error = %e, "sparse_buf: CreateHeap(64 MiB) failed");
            break;
        }
        let Some(heap) = made else {
            break;
        };
        if let Err(e) = crate::host::resident(device, &heap).and_then(|()| crate::host::mapped(device)) {
            crate::residency::allocation_error(&e);
            STATS[11].fetch_add(1, Ordering::Relaxed);
            tracing::warn!(error = %e, "sparse_buf: MakeResident/mapped failed for 64 MiB heap");
            break;
        }
        let fresh = Heap {
            heap,
            free: vec![(0, HEAP_TILES)],
        };
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        STATS[3].fetch_add(HEAP_BYTES, Ordering::Relaxed);
        let index = match pool.iter().position(Option::is_none) {
            Some(i) => {
                pool[i] = Some(fresh);
                i
            }
            None => {
                pool.push(Some(fresh));
                pool.len() - 1
            }
        };
        let h = pool[index].as_mut().expect("just inserted");
        let runs = take_from_heap(h, &mut remaining);
        if !runs.is_empty() {
            out.push((h.heap.clone(), index, runs));
        }
    }
    out
}

fn take_from_heap(h: &mut Heap, remaining: &mut u32) -> Vec<(u32, u32)> {
    let mut runs = Vec::new();
    while *remaining > 0 {
        let Some(&(start, count)) = h.free.first() else {
            break;
        };
        let part = count.min(*remaining);
        runs.push((start, part));
        if part == count {
            h.free.remove(0);
        } else {
            h.free[0] = (start + part, count - part);
        }
        *remaining -= part;
    }
    runs
}

/// On-demand CPU mirror backed by `VirtualAlloc(MEM_RESERVE, PAGE_NOACCESS)`
/// with lock-free `64 KiB` commit tracking (`MEM_COMMIT`, `PAGE_READWRITE`).
pub(crate) struct SparseMirror {
    base: *mut u8,
    reserved: usize,
    tiles: usize,
    /// Per-tile committed bitset (lock-free `Acquire` fast-path; set with `Release`
    /// under `commit_lock` only after `VirtualAlloc(MEM_COMMIT)` succeeds).
    committed: Vec<AtomicU64>,
    commit_lock: Mutex<()>,
    committed_bytes: AtomicU64,
}

// SAFETY: virtual address reservation owned exclusively by `SparseMirror`;
// tile commits are serialized by `commit_lock`, and distinct byte ranges are
// accessed under `Shadow`'s synchronization rules.
unsafe impl Send for SparseMirror {}
unsafe impl Sync for SparseMirror {}

impl SparseMirror {
    pub(crate) fn new(len: usize) -> Option<SparseMirror> {
        let reserved = len.max(TILE_BYTES).next_multiple_of(TILE_BYTES);
        let tiles = reserved / TILE_BYTES;
        // SAFETY: reserving a private virtual range of `reserved` bytes, released on Drop.
        let base = unsafe { VirtualAlloc(std::ptr::null(), reserved, MEM_RESERVE, PAGE_NOACCESS) };
        if base.is_null() {
            return None;
        }
        let words = tiles.div_ceil(64);
        let mut committed = Vec::with_capacity(words);
        for _ in 0..words {
            committed.push(AtomicU64::new(0));
        }
        Some(SparseMirror {
            base: base.cast(),
            reserved,
            tiles,
            committed,
            commit_lock: Mutex::new(()),
            committed_bytes: AtomicU64::new(0),
        })
    }

    #[inline]
    pub(crate) fn ptr(&self) -> *mut u8 {
        self.base
    }

    #[inline]
    pub(crate) fn is_tile_committed(&self, tile: usize) -> bool {
        if tile >= self.tiles {
            return false;
        }
        (self.committed[tile / 64].load(Ordering::Acquire) >> (tile % 64)) & 1 != 0
    }

    #[cfg(test)]
    pub(crate) fn committed_bytes(&self) -> u64 {
        self.committed_bytes.load(Ordering::Relaxed)
    }

    /// Commits every `64 KiB` page overlapping `[offset, offset + len)` if not
    /// already committed. Lock-free on the hot path once pages are committed.
    /// Returns `true` if all pages covering the range are committed and writable.
    pub(crate) fn ensure_committed(&self, offset: usize, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let end = offset.saturating_add(len).min(self.reserved);
        if offset >= end {
            return true;
        }
        let first = offset / TILE_BYTES;
        let last = (end - 1) / TILE_BYTES;
        // Fast lock-free scan: all tiles already committed?
        let mut all_ready = true;
        for tile in first..=last {
            if !self.is_tile_committed(tile) {
                all_ready = false;
                break;
            }
        }
        if all_ready {
            return true;
        }
        // Slow path: serialize commits so concurrent `wide_each` workers never
        // observe a half-committed tile or double-count `committed_bytes`.
        let _guard = self.commit_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut tile = first;
        while tile <= last {
            if self.is_tile_committed(tile) {
                tile += 1;
                continue;
            }
            let run_start = tile;
            while tile <= last && !self.is_tile_committed(tile) {
                tile += 1;
            }
            let run_tiles = tile - run_start;
            let bytes = run_tiles * TILE_BYTES;
            // SAFETY: `[run_start * TILE_BYTES .. +bytes]` lies inside our `MEM_RESERVE` region.
            let ok = unsafe {
                VirtualAlloc(
                    self.base.add(run_start * TILE_BYTES).cast(),
                    bytes,
                    MEM_COMMIT,
                    PAGE_READWRITE,
                )
            };
            if ok.is_null() {
                tracing::warn!(
                    offset = run_start * TILE_BYTES,
                    bytes,
                    "sparse_buf: VirtualAlloc(MEM_COMMIT) failed for SparseMirror"
                );
                return false;
            }
            for t in run_start..tile {
                self.committed[t / 64].fetch_or(1u64 << (t % 64), Ordering::Release);
            }
            self.committed_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
            STATS[4].fetch_add(bytes as u64, Ordering::Relaxed);
        }
        true
    }
}

impl Drop for SparseMirror {
    fn drop(&mut self) {
        let committed = self.committed_bytes.load(Ordering::Relaxed);
        if committed > 0 {
            STATS[4].fetch_sub(committed, Ordering::Relaxed);
        }
        // SAFETY: releasing the entire `MEM_RESERVE` region owned by `self`.
        unsafe { VirtualFree(self.base.cast(), 0, MEM_RELEASE) };
    }
}

/// GPU-side metadata and per-tile mappings for a D3D12 `CreateReservedResource`
/// buffer (`D3D12_RESOURCE_DIMENSION_BUFFER` + `ALLOW_UNORDERED_ACCESS`).
pub(crate) struct SparseBuf {
    size: u64,
    num_tiles: usize,
    /// Lock-free bitset of tiles already mapped on the GPU.
    mapped_bits: Vec<AtomicU64>,
    /// Per resource tile: `Some((heap_index, heap_tile_offset))` once mapped.
    mappings: Mutex<Vec<Option<(usize, u32)>>>,
    mapped_count: AtomicU64,
    /// Set by `Shadow::drop` when the shadow has already completed GPU retirement
    /// (or was never exposed to a command list).
    retired: std::sync::atomic::AtomicBool,
}

impl SparseBuf {
    /// Creates a `CreateReservedResource` UAV buffer of `len` bytes (rounded up
    /// to `64 KiB`) with **0 bytes** of physical VRAM initially mapped.
    pub(crate) fn make(device: &ID3D12Device, len: u64) -> Option<(ID3D12Resource, SparseBuf)> {
        if len == 0 {
            return None;
        }
        let size = len.next_multiple_of(TILE_U64);
        let num_tiles = (size / TILE_U64) as usize;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment: TILE_U64,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_UNKNOWN,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        };
        let mut resource: Option<ID3D12Resource> = None;
        // SAFETY: creating a reserved buffer with valid descriptor and out pointer.
        let res = unsafe {
            device.CreateReservedResource(
                &raw const desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &raw mut resource,
            )
        };
        let resource = match (res, resource) {
            (Ok(()), Some(r)) => r,
            (Err(e), _) => {
                tracing::warn!(len, error = %e, "sparse_buf: CreateReservedResource(BUFFER) failed");
                return None;
            }
            _ => return None,
        };
        let words = num_tiles.div_ceil(64);
        let mut mapped_bits = Vec::with_capacity(words);
        for _ in 0..words {
            mapped_bits.push(AtomicU64::new(0));
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(size, Ordering::Relaxed);
        Some((
            resource,
            SparseBuf {
                size,
                num_tiles,
                mapped_bits,
                mappings: Mutex::new(vec![None; num_tiles]),
                mapped_count: AtomicU64::new(0),
                retired: std::sync::atomic::AtomicBool::new(false),
            },
        ))
    }

    #[inline]
    pub(crate) fn is_tile_mapped(&self, tile: usize) -> bool {
        if tile >= self.num_tiles {
            return false;
        }
        (self.mapped_bits[tile / 64].load(Ordering::Acquire) >> (tile % 64)) & 1 != 0
    }

    #[inline]
    pub(crate) fn mapped_bytes(&self) -> u64 {
        self.mapped_count.load(Ordering::Relaxed) * TILE_U64
    }

    pub(crate) fn mark_retired(&self) {
        self.retired.store(true, Ordering::Release);
    }

    /// Returns sorted, coalesced full-tile byte ranges `(lo, hi)` (clamped to `limit`)
    /// for every `64 KiB` tile overlapping `ranges` that is NOT yet mapped on GPU.
    /// Safe for unsorted or overlapping input `ranges` (e.g. `declared_writes`).
    pub(crate) fn unmapped_tile_ranges(&self, ranges: &[(usize, usize)], limit: usize) -> Vec<(usize, usize)> {
        let mut tiles: Vec<usize> = Vec::new();
        for &(a, b) in ranges {
            let b = b.min(limit);
            if a >= b {
                continue;
            }
            let first = a / TILE_BYTES;
            let last = ((b - 1) / TILE_BYTES).min(self.num_tiles.saturating_sub(1));
            for tile in first..=last {
                if !self.is_tile_mapped(tile) {
                    tiles.push(tile);
                }
            }
        }
        if tiles.is_empty() {
            return Vec::new();
        }
        tiles.sort_unstable();
        tiles.dedup();
        let mut out: Vec<(usize, usize)> = Vec::new();
        for tile in tiles {
            let lo = tile * TILE_BYTES;
            let hi = ((tile + 1) * TILE_BYTES).min(limit);
            match out.last_mut() {
                Some(last_r) if lo <= last_r.1 => last_r.1 = last_r.1.max(hi),
                _ => out.push((lo, hi)),
            }
        }
        out
    }

    /// Ensures every `64 KiB` tile overlapping `ranges` is mapped on `queue`
    /// ahead of subsequent `CopyBufferRegion` / shader commands. Lock-free fast
    /// path when all touched tiles are already mapped. Returns count of newly
    /// mapped tiles.
    pub(crate) fn ensure_tiles_mapped(
        &self,
        queue: &ID3D12CommandQueue,
        device: &ID3D12Device,
        resource: &ID3D12Resource,
        ranges: &[(usize, usize)],
    ) -> usize {
        if ranges.is_empty() {
            return 0;
        }
        // Fast lock-free check: any unmapped tile in `ranges`?
        let mut any_missing = false;
        'scan: for &(a, b) in ranges {
            if a >= b {
                continue;
            }
            let first = a / TILE_BYTES;
            let last = ((b - 1) / TILE_BYTES).min(self.num_tiles.saturating_sub(1));
            for tile in first..=last {
                if !self.is_tile_mapped(tile) {
                    any_missing = true;
                    break 'scan;
                }
            }
        }
        if !any_missing {
            return 0;
        }

        let mut mappings = self.mappings.lock().unwrap_or_else(|e| e.into_inner());
        let mut missing: Vec<u32> = Vec::new();
        for &(a, b) in ranges {
            if a >= b {
                continue;
            }
            let first = a / TILE_BYTES;
            let last = ((b - 1) / TILE_BYTES).min(self.num_tiles.saturating_sub(1));
            for tile in first..=last {
                if mappings[tile].is_none() {
                    missing.push(tile as u32);
                }
            }
        }
        if missing.is_empty() {
            return 0;
        }
        missing.sort_unstable();
        missing.dedup();

        let chunks = take_tiles(device, missing.len() as u32);
        if chunks.is_empty() {
            return 0;
        }

        let mut cursor = 0usize;
        let mut newly_mapped = 0usize;
        for (heap, heap_idx, heap_runs) in chunks {
            let chunk_tiles: usize = heap_runs.iter().map(|r| r.1 as usize).sum();
            let slice = &missing[cursor..cursor + chunk_tiles];
            cursor += chunk_tiles;

            // Group contiguous resource tiles into D3D12 regions.
            let mut coords: Vec<D3D12_TILED_RESOURCE_COORDINATE> = Vec::new();
            let mut sizes: Vec<D3D12_TILE_REGION_SIZE> = Vec::new();
            let mut i = 0;
            while i < slice.len() {
                let start_tile = slice[i];
                let mut len = 1u32;
                while i + (len as usize) < slice.len() && slice[i + (len as usize)] == start_tile + len {
                    len += 1;
                }
                coords.push(D3D12_TILED_RESOURCE_COORDINATE {
                    X: start_tile,
                    Y: 0,
                    Z: 0,
                    Subresource: 0,
                });
                sizes.push(D3D12_TILE_REGION_SIZE {
                    NumTiles: len,
                    ..Default::default()
                });
                i += len as usize;
            }

            let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; heap_runs.len()];
            let starts: Vec<u32> = heap_runs.iter().map(|r| r.0).collect();
            let counts: Vec<u32> = heap_runs.iter().map(|r| r.1).collect();

            let began = std::time::Instant::now();
            // SAFETY: live reserved buffer + live DEFAULT heap; sum of region
            // `NumTiles` equals sum of range `counts` (`chunk_tiles`), and all
            // slice pointers stay valid for the duration of the call.
            unsafe {
                queue.UpdateTileMappings(
                    resource,
                    coords.len() as u32,
                    Some(coords.as_ptr()),
                    Some(sizes.as_ptr()),
                    &heap,
                    heap_runs.len() as u32,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
            STATS[5].fetch_add(1, Ordering::Relaxed);
            STATS[6].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);

            // Record exact per-tile heap ownership for deterministic Drop reclamation.
            let mut slice_pos = 0usize;
            for &(heap_start, run_len) in &heap_runs {
                for off in 0..run_len {
                    let res_tile = slice[slice_pos] as usize;
                    mappings[res_tile] = Some((heap_idx, heap_start + off));
                    self.mapped_bits[res_tile / 64].fetch_or(1u64 << (res_tile % 64), Ordering::Release);
                    slice_pos += 1;
                }
            }
            newly_mapped += chunk_tiles;
        }
        if newly_mapped > 0 {
            let bytes = newly_mapped as u64 * TILE_U64;
            self.mapped_count.fetch_add(newly_mapped as u64, Ordering::Relaxed);
            STATS[2].fetch_add(bytes, Ordering::Relaxed);
            STATS[8].fetch_add(newly_mapped as u64, Ordering::Relaxed);
        }
        newly_mapped
    }
}

impl Drop for SparseBuf {
    fn drop(&mut self) {
        let mappings = self.mappings.get_mut().unwrap_or_else(|e| e.into_inner());
        let mut by_heap: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
        let mut tiles = 0u64;
        for entry in mappings.iter_mut() {
            if let Some((heap_idx, heap_tile)) = entry.take() {
                by_heap.entry(heap_idx).or_default().push((heap_tile, 1));
                tiles += 1;
            }
        }
        // Coalesce per-heap runs before queuing so `RESTING` entries stay tiny.
        for runs in by_heap.values_mut() {
            let mut merged: Vec<(u32, u32)> = Vec::new();
            coalesce_free(&mut merged, runs);
            *runs = merged;
        }
        let ready_now = self.retired.load(Ordering::Acquire);
        queue_resting(by_heap, ready_now);
        STATS[0].fetch_sub(1, Ordering::Relaxed);
        STATS[1].fetch_sub(self.size, Ordering::Relaxed);
        if tiles > 0 {
            STATS[2].fetch_sub(tiles * TILE_U64, Ordering::Relaxed);
        }
    }
}

/// Logs sparse virtual buffer pool telemetry alongside `tiles::status()`.
pub(crate) fn status() {
    let live = STATS[0].load(Ordering::Relaxed);
    let calls = STATS[5].load(Ordering::Relaxed);
    if live == 0 && calls == 0 {
        return;
    }
    let virt_mb = STATS[1].load(Ordering::Relaxed) >> 20;
    let mapped_mb = STATS[2].load(Ordering::Relaxed) >> 20;
    let heap_mb = STATS[3].load(Ordering::Relaxed) >> 20;
    let cpu_mb = STATS[4].load(Ordering::Relaxed) >> 20;
    let us = STATS[6].load(Ordering::Relaxed);
    let heaps_returned = STATS[7].load(Ordering::Relaxed);
    let tiles_mapped = STATS[8].load(Ordering::Relaxed);
    let evicted = STATS[9].load(Ordering::Relaxed);
    let evicted_mb = STATS[10].load(Ordering::Relaxed) >> 20;
    let oom = STATS[11].load(Ordering::Relaxed);
    tracing::info!(
        "sparse buffers (VICTORY_SPARSE_WINDOWS={:?}): {live} alive ({virt_mb} MB virtual -> {mapped_mb} MB GPU mapped in {heap_mb} MB heaps, \
         {cpu_mb} MB CPU committed); {tiles_mapped} tiles mapped in {calls} UpdateTileMappings ({:.1} ms total, {:.1} us/call); \
         {heaps_returned} heaps returned to card; {evicted} evicted ({evicted_mb} MB reclaimed); {oom} alloc refusals",
        mode(),
        us as f64 / 1000.0,
        us as f64 / calls.max(1) as f64,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;

    #[test]
    fn sparse_window_mode_parses_env_and_cap_defaults() {
        assert_eq!(parse_mode(None, false), SparseWindowMode::Off);
        assert_eq!(parse_mode(None, true), SparseWindowMode::Off);
        assert_eq!(parse_mode(Some("0"), true), SparseWindowMode::Off);
        assert_eq!(parse_mode(Some("off"), true), SparseWindowMode::Off);
        assert_eq!(parse_mode(Some("1"), false), SparseWindowMode::Overflow);
        assert_eq!(parse_mode(Some("overflow"), false), SparseWindowMode::Overflow);
        assert_eq!(parse_mode(Some("all"), false), SparseWindowMode::All);
        assert_eq!(parse_mode(Some("ALL"), true), SparseWindowMode::All);
    }

    #[test]
    fn sparse_mirror_commits_only_touched_64k_pages_and_zero_initializes() {
        let _sparse_lock = lock_for_test();
        let before = cpu_commit_bytes();
        let mirror = SparseMirror::new(12 << 20).expect("reserve 12 MiB");
        assert_eq!(mirror.committed_bytes(), 0);
        assert!(!mirror.is_tile_committed(0));
        assert!(!mirror.is_tile_committed(100));

        // Touch 16 bytes inside tile 3 and 8 bytes crossing tile 50..51.
        assert!(mirror.ensure_committed(3 * TILE_BYTES + 123, 16));
        assert_eq!(mirror.committed_bytes(), TILE_U64);
        assert!(mirror.is_tile_committed(3));
        assert!(!mirror.is_tile_committed(2));
        assert!(!mirror.is_tile_committed(4));

        // All 65,536 bytes of tile 3 must be zero-initialized by Windows.
        // SAFETY: tile 3 is committed and owned by `mirror`.
        let tile3 = unsafe { std::slice::from_raw_parts(mirror.ptr().add(3 * TILE_BYTES), TILE_BYTES) };
        assert!(tile3.iter().all(|&b| b == 0));

        // Cross-boundary commit touches tiles 50 and 51.
        assert!(mirror.ensure_committed(50 * TILE_BYTES + TILE_BYTES - 4, 8));
        assert_eq!(mirror.committed_bytes(), 3 * TILE_U64);
        assert!(mirror.is_tile_committed(50));
        assert!(mirror.is_tile_committed(51));
        assert_eq!(cpu_commit_bytes(), before + 3 * TILE_U64);

        drop(mirror);
        assert_eq!(cpu_commit_bytes(), before);
    }

    #[test]
    fn reserved_buffer_maps_64k_tiles_copies_reads_in_compute_and_returns_heap() {
        let _sparse_lock = lock_for_test();
        let Some(host) = host() else {
            eprintln!("no D3D12 device; skipping hardware sparse buffer test");
            return;
        };
        if !tier2_supported() {
            eprintln!("adapter lacks TiledResourcesTier >= 2; skipping");
            return;
        }
        reclaim_now_for_test();
        let mapped_before = mapped_bytes();
        let heaps_returned_before = STATS[7].load(Ordering::Relaxed);

        // Create a 12 MiB reserved UAV buffer (0 bytes VRAM mapped initially).
        const LEN: u64 = 12 << 20;
        let (res, sbuf) = SparseBuf::make(&host.device, LEN).expect("CreateReservedResource(BUFFER)");
        // SAFETY: live D3D12 resource.
        let gpu_va = unsafe { res.GetGPUVirtualAddress() };
        assert_ne!(gpu_va, 0, "reserved buffer must have a valid GPU virtual address");
        assert_eq!(sbuf.mapped_bytes(), 0);

        // Map only tiles 2 and 150 (128 KiB physical out of 12 MiB virtual!).
        let ranges = [(2 * TILE_BYTES, 3 * TILE_BYTES), (150 * TILE_BYTES, 151 * TILE_BYTES)];
        let newly = sbuf.ensure_tiles_mapped(host.queue(), &host.device, &res, &ranges);
        assert_eq!(newly, 2);
        assert_eq!(sbuf.mapped_bytes(), 2 * TILE_U64);
        assert!(sbuf.is_tile_mapped(2));
        assert!(sbuf.is_tile_mapped(150));
        assert!(!sbuf.is_tile_mapped(0));

        // Upload known u32 words into tiles 2 and 150, then run a compute shader
        // that reads tile 2, tile 150, AND unmapped tile 0 (must read 0 on Tier 2+)
        // and writes the results to tile 150+4096 (UAV store!).
        let (upload, up_ptr) = host.upload_buffer(2 * TILE_U64).expect("upload");
        let (readback, rb_ptr) = host.shared_buffer(TILE_U64).expect("readback");
        // SAFETY: mapped upload buffer of 2 * 64 KiB.
        unsafe {
            std::ptr::write_bytes(up_ptr, 0, 2 * TILE_BYTES);
            up_ptr.cast::<u32>().write_volatile(0x1122_3344);
            up_ptr.add(TILE_BYTES).cast::<u32>().write_volatile(0x5566_7788);
        }

        const HLSL: &str = r#"
        #define RS "UAV(u0)"
        RWByteAddressBuffer buf : register(u0);
        [RootSignature(RS)]
        [numthreads(1, 1, 1)]
        void main() {
            uint a = buf.Load(2 * 65536);
            uint b = buf.Load(150 * 65536);
            uint z = buf.Load(0); // unmapped NULL tile -> must read 0
            buf.Store(150 * 65536 + 256, a ^ b);
            buf.Store(150 * 65536 + 260, z);
        }
        "#;
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: compiling static HLSL into our blob.
        unsafe {
            D3DCompile(
                HLSL.as_ptr().cast(),
                HLSL.len(),
                windows::core::s!("sparse_buf_test"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut blob,
                None,
            )
            .expect("D3DCompile");
        }
        let blob = blob.expect("blob");
        // SAFETY: valid compiled DXBC bytecode.
        let (root, pso) = unsafe {
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).expect("root");
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .expect("pso");
            (root, pso)
        };

        let list = host.new_list().expect("list");
        // SAFETY: open command list, live resources, valid ranges.
        unsafe {
            list.list.CopyBufferRegion(&res, 2 * TILE_U64, &upload, 0, TILE_U64);
            list.list.CopyBufferRegion(&res, 150 * TILE_U64, &upload, TILE_U64, TILE_U64);
            list.list.ResourceBarrier(&[crate::host::transition(
                &res,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.list.SetComputeRootSignature(&root);
            list.list.SetPipelineState(&pso);
            list.list.SetComputeRootUnorderedAccessView(0, gpu_va);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[crate::host::transition(
                &res,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.list.CopyBufferRegion(&readback, 0, &res, 150 * TILE_U64, TILE_U64);
        }
        list.close();
        host.execute(&[&list]);

        // SAFETY: GPU execution finished; `rb_ptr` maps 64 KiB.
        let (got_orig, got_xor, got_unmapped) = unsafe {
            (
                rb_ptr.cast::<u32>().read_volatile(),
                rb_ptr.add(256).cast::<u32>().read_volatile(),
                rb_ptr.add(260).cast::<u32>().read_volatile(),
            )
        };
        assert_eq!(got_orig, 0x5566_7788);
        assert_eq!(got_xor, 0x1122_3344 ^ 0x5566_7788);
        assert_eq!(got_unmapped, 0, "unmapped NULL tile must read as 0 on Tier 2+");
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        // Drop buffer + metadata, force reclaim, and verify mapped bytes return
        // to baseline and empty 64 MiB heaps return to DXGI.
        sbuf.mark_retired();
        drop(sbuf);
        drop(res);
        let freed_bytes = reclaim_now_for_test();
        assert_eq!(mapped_bytes(), mapped_before);
        if mapped_before == 0 {
            assert!(
                freed_bytes >= HEAP_BYTES || STATS[7].load(Ordering::Relaxed) > heaps_returned_before,
                "expected empty 64 MiB heap returned to DXGI (freed={freed_bytes})"
            );
        } else {
            // An earlier test in the same process holds a tile in POOL[0]; allocate
            // a full 64 MiB (1024-tile) buffer so a fresh 100%-owned heap is guaranteed
            // to be created and returned cleanly on drop.
            let (big_res, big_sbuf) = SparseBuf::make(&host.device, HEAP_BYTES).expect("big sparse");
            assert_eq!(
                big_sbuf.ensure_tiles_mapped(host.queue(), &host.device, &big_res, &[(0, HEAP_BYTES as usize)]),
                HEAP_TILES as usize
            );
            big_sbuf.mark_retired();
            drop(big_sbuf);
            drop(big_res);
            let freed_big = reclaim_now_for_test();
            assert!(
                freed_big >= HEAP_BYTES || STATS[7].load(Ordering::Relaxed) > heaps_returned_before,
                "expected fresh 64 MiB heap returned to DXGI (freed={freed_big})"
            );
        }
    }

    #[test]
    fn newly_mapped_recycled_tile_uploads_full_64k_zero_padded_mirror_with_no_stale_bytes() {
        let _sparse_lock = lock_for_test();
        let Some(host) = host() else {
            return;
        };
        if !tier2_supported() {
            return;
        }
        reclaim_now_for_test();

        // Step 1: Poison tile 0 of a sparse buffer with 0xAA across all 65,536 bytes,
        // then drop + reclaim so that exact physical tile returns to POOL.
        {
            let (res1, sbuf1) = SparseBuf::make(&host.device, 4 * TILE_U64).expect("buf1");
            assert_eq!(sbuf1.ensure_tiles_mapped(host.queue(), &host.device, &res1, &[(0, TILE_BYTES)]), 1);
            let (upload, up_ptr) = host.upload_buffer(TILE_U64).expect("upload");
            // SAFETY: 64 KiB mapped upload buffer.
            unsafe { std::ptr::write_bytes(up_ptr, 0xAA, TILE_BYTES) };
            let list = host.new_list().expect("list");
            // SAFETY: open list, live resources.
            unsafe { list.list.CopyBufferRegion(&res1, 0, &upload, 0, TILE_U64) };
            list.close();
            host.execute(&[&list]);
            sbuf1.mark_retired();
            drop(sbuf1);
            drop(res1);
        }
        // Return tile to POOL without releasing the sole heap (use normal force_ready=true, drop_last_empty=false).
        reclaim_inner(u64::MAX, true, false);

        // Step 2: Allocate a brand-new SparseBuf + SparseMirror, touch ONLY 16 bytes at offset 4096.
        let (res2, sbuf2) = SparseBuf::make(&host.device, 4 * TILE_U64).expect("buf2");
        let mirror2 = SparseMirror::new(4 * TILE_BYTES).expect("mirror2");
        let small_dirty = [(4096usize, 4096 + 16)];
        assert!(mirror2.ensure_committed(4096, 16));
        // SAFETY: tile 0 of mirror2 is committed; write non-zero 16-byte payload.
        unsafe { std::ptr::write_bytes(mirror2.ptr().add(4096), 0x5A, 16) };

        // Expand unmapped tile range -> full 64 KiB [0, 65536).
        let expanded = sbuf2.unmapped_tile_ranges(&small_dirty, 4 * TILE_BYTES);
        assert_eq!(expanded, vec![(0, TILE_BYTES)]);
        assert_eq!(sbuf2.ensure_tiles_mapped(host.queue(), &host.device, &res2, &expanded), 1);

        // Upload the expanded full-64 KiB range from `mirror2` -> `res2`, then read back.
        let (upload, up_ptr) = host.upload_buffer(TILE_U64).expect("upload2");
        let (readback, rb_ptr) = host.shared_buffer(TILE_U64).expect("readback2");
        // SAFETY: `mirror2` tile 0 is committed (64 KiB), `up_ptr` is 64 KiB.
        unsafe { std::ptr::copy_nonoverlapping(mirror2.ptr(), up_ptr, TILE_BYTES) };
        let list = host.new_list().expect("list2");
        // SAFETY: open list, live resources.
        unsafe {
            list.list.CopyBufferRegion(&res2, 0, &upload, 0, TILE_U64);
            list.list.ResourceBarrier(&[crate::host::transition(
                &res2,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.list.CopyBufferRegion(&readback, 0, &res2, 0, TILE_U64);
        }
        list.close();
        host.execute(&[&list]);

        // SAFETY: GPU completed; read back all 65,536 bytes.
        let got = unsafe { std::slice::from_raw_parts(rb_ptr, TILE_BYTES) };
        assert!(got[..4096].iter().all(|&b| b == 0), "stale 0xAA leaked before payload!");
        assert!(got[4096..4096 + 16].iter().all(|&b| b == 0x5A), "payload mismatch!");
        assert!(got[4096 + 16..].iter().all(|&b| b == 0), "stale 0xAA leaked after payload!");
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        sbuf2.mark_retired();
        drop(sbuf2);
        drop(res2);
        drop(mirror2);
        reclaim_now_for_test();
    }
}
