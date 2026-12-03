//! Phase 3 (R26): Unified Watermarked Residency Manager.
//!
//! Replaces scattered ad-hoc VRAM and host-commit thresholds across `host.rs`,
//! `pool.rs`, `shadow.rs`, `tiles.rs`, `sparse_buf.rs`, and `resource.rs` with
//! a single hysteresis-stabilized 4-tier state machine (`Green` / `Yellow` /
//! `Orange` / `Red`) and a strict cheapest-first reclamation cascade:
//!
//! - **Stage 0 (0 visual cost):** Reclaim fence-completed resting tiles & slabs
//!   (`tiles::reclaim`, `sparse_buf::reclaim`, `pool::room_for_tier`).
//! - **Stage 1 (0 visual cost):** Trim host staging/scratch/indirect pools, trim
//!   `LOOSE_BAR_POOL`, evict cold unreferenced BAR & sparse `LOOSE` windows, and
//!   sweep idle shadows/staging/pipeline library.
//! - **Stage 2 (near-0 visual cost):** Active sparse texture top-mip demotion
//!   (`D3D12_TILE_RANGE_FLAG_NULL` on `mip 0` in `Orange`, `mip 0..2` in `Red`),
//!   reclaiming ~75–93% of idle texture VRAM while keeping every bindless texture
//!   visible at coarser mips.
//! - **Stage 3 (last resort):** Whole-texture eviction only if effective local
//!   VRAM usage after Stages 0–2 remains over target.

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Four-tier hysteresis-stabilized residency pressure state.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ResidencyTier {
    Green = 0,
    Yellow = 1,
    Orange = 2,
    Red = 3,
}

impl ResidencyTier {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Green,
            1 => Self::Yellow,
            2 => Self::Orange,
            _ => Self::Red,
        }
    }

    #[inline]
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Green => "Green",
            Self::Yellow => "Yellow",
            Self::Orange => "Orange",
            Self::Red => "Red",
        }
    }
}

/// Unified once-per-tick snapshot of local VRAM, shared memory, host commit,
/// and active hysteresis tiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResidencySnapshot {
    pub(crate) vram_budget: u64,
    pub(crate) vram_used: u64,
    pub(crate) shared_budget: u64,
    pub(crate) shared_used: u64,
    pub(crate) avail_phys: u64,
    pub(crate) avail_commit: u64,
    pub(crate) vram_tier: ResidencyTier,
    pub(crate) commit_tier: ResidencyTier,
    pub(crate) tier: ResidencyTier,
    pub(crate) emergency: bool,
}

/// Pure cascade action plan derived from a [`ResidencySnapshot`] so every
/// threshold and escalation step is directly unit-testable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CascadePlan {
    pub(crate) aggressive_tile_heaps: bool,
    pub(crate) trim_host_pools: bool,
    pub(crate) trim_bar_pool: bool,
    pub(crate) evict_windows_goal: u64,
    pub(crate) evict_windows_idle_ms: u64,
    pub(crate) sparse_mip_target_first: Option<u32>,
    pub(crate) sparse_mip_goal: u64,
    pub(crate) sparse_mip_idle_ms: u64,
}

static PRESSURED: AtomicBool = AtomicBool::new(false);
static HEADROOM: AtomicU64 = AtomicU64::new(u64::MAX);
static VRAM_TIER: AtomicU8 = AtomicU8::new(ResidencyTier::Green as u8);
static COMMIT_TIER: AtomicU8 = AtomicU8::new(ResidencyTier::Green as u8);
static OVERALL_TIER: AtomicU8 = AtomicU8::new(ResidencyTier::Green as u8);
static TRANSITIONS: AtomicU64 = AtomicU64::new(0);

/// Cumulative bytes reclaimed since launch per cascade stage:
/// 0: empty 64 MiB tile/sparse-buf heaps returned to DXGI
/// 1: cold BAR windows evicted
/// 2: cold sparse windows evicted (mapped GPU tile bytes)
/// 3: sparse texture top mips demoted via `NULL` tiles
/// 4: whole textures evicted (last resort)
static RECLAIMED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static LAST_SNAPSHOT: Mutex<Option<ResidencySnapshot>> = Mutex::new(None);

fn memory_status() -> Option<MEMORYSTATUSEX> {
    // SAFETY: the API initializes the fields of a correctly sized structure.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

// The texture sweep may run for seconds inside a single submitted frame.
static NEXT_COMMIT_SAMPLE: AtomicU64 = AtomicU64::new(0);
static AVAILABLE_COMMIT: AtomicU64 = AtomicU64::new(u64::MAX);
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        RETRY_UPLOAD_AT.fetch_max(crate::host::coarse_ms().saturating_add(500), Ordering::Relaxed);
        OUT_OF_MEMORY.set(true);
        crate::host::drop_spare_indirect();
    }
}

/// Test-only helper for synthetic `FAIL_NEXT` injection so a single test
/// checking thread-local OOM retry does not poison process-global
/// `RETRY_UPLOAD_AT` for concurrent tests.
#[cfg(test)]
pub(crate) fn note_out_of_memory_for_test(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        OUT_OF_MEMORY.set(true);
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static OUT_OF_MEMORY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this thread was refused memory ([`allocation_error`]) since the
/// last call.
pub(crate) fn take_out_of_memory() -> bool {
    OUT_OF_MEMORY.replace(false)
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

fn sample_commit(now: u64) -> u64 {
    let next = NEXT_COMMIT_SAMPLE.load(Ordering::Relaxed);
    if now >= next
        && NEXT_COMMIT_SAMPLE
            .compare_exchange(next, now.saturating_add(32), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        && let Some(status) = memory_status()
    {
        AVAILABLE_COMMIT.store(status.ullAvailPageFile, Ordering::Relaxed);
    }
    AVAILABLE_COMMIT.load(Ordering::Relaxed)
}

fn has_upload_reserve(commit: u64, bake: bool) -> bool {
    // Keep a protective floor against Rust/game OOM aborts without starving
    // bindless world textures or one-shot ped decoration bakes when steady-state
    // commit headroom sits in the 1-4 GiB range on 32 GiB hosts.
    commit >= if bake { 256 * MIB } else { 512 * MIB }
}

fn has_growth_reserve(commit: u64, bake: bool) -> bool {
    // Growing a fresh 64 MiB upload block for speculative bindless prefetch
    // requires more headroom than reusing slices already committed inside the
    // staging pool.
    commit >= if bake { 256 * MIB } else { 1024 * MIB }
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_upload_reserve(sample_commit(now), bake)
}

/// Whether the staging allocator may commit a brand-new OS upload buffer
/// (reusing existing free ranges in already-committed pool blocks stays open
/// whenever `admit_texture_pass` is true).
pub(crate) fn allow_staging_growth(bake: bool) -> bool {
    let now = crate::host::coarse_ms();
    if now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) {
        return false;
    }
    has_growth_reserve(sample_commit(now), bake)
}

pub(crate) fn limited_host_ram() -> bool {
    static LIMITED: OnceLock<bool> = OnceLock::new();
    *LIMITED.get_or_init(|| memory_status().is_some_and(|s| s.ullTotalPhys <= 32 * GIB))
}

/// Hysteresis-stabilized VRAM tier transition:
/// - Enter `Yellow >= 78%`, exit `< 74%`
/// - Enter `Orange >= 86%`, exit `< 82%`
/// - Enter `Red    >= 92%`, exit `< 88%`
pub(crate) fn next_vram_tier(was: ResidencyTier, budget: u64, used: u64) -> ResidencyTier {
    if budget == 0 {
        return ResidencyTier::Green;
    }
    let pct_x10 = (u128::from(used) * 1000 / u128::from(budget)).min(u128::from(u64::MAX)) as u64;
    let enter = if pct_x10 >= 920 {
        ResidencyTier::Red
    } else if pct_x10 >= 860 {
        ResidencyTier::Orange
    } else if pct_x10 >= 780 {
        ResidencyTier::Yellow
    } else {
        ResidencyTier::Green
    };
    if enter >= was {
        return enter;
    }
    let exit_floor = if pct_x10 >= 880 {
        ResidencyTier::Red
    } else if pct_x10 >= 820 {
        ResidencyTier::Orange
    } else if pct_x10 >= 740 {
        ResidencyTier::Yellow
    } else {
        ResidencyTier::Green
    };
    was.min(exit_floor)
}

/// Hysteresis-stabilized host physical + commit tier transition:
/// - Enter `Yellow`: `commit <= 4 GiB || (physical <= 1 GiB && commit < 8 GiB)`
///   Exit: `commit >= 6 GiB && (physical >= 2 GiB || commit >= 8 GiB)`
///   (Windows fills Standby RAM aggressively so `physical <= 3 GiB` while
///   `commit >= 8 GiB` is healthy and must not trip 64 MiB/frame throttling.)
/// - Enter `Orange`: `commit < 1.5 GiB`, exit: `commit >= 2.25 GiB`
/// - Enter `Red`: `commit < 512 MiB || upload_refused`, exit: `commit >= 1 GiB && !upload_refused`
pub(crate) fn next_commit_tier(
    was: ResidencyTier,
    physical: u64,
    commit: u64,
    refused: bool,
) -> ResidencyTier {
    if refused {
        return ResidencyTier::Red;
    }
    let enter = if commit < 512 * MIB {
        ResidencyTier::Red
    } else if commit < 1536 * MIB {
        ResidencyTier::Orange
    } else if commit <= 4 * GIB || (physical <= GIB && commit < 8 * GIB) {
        ResidencyTier::Yellow
    } else {
        ResidencyTier::Green
    };
    if enter >= was {
        return enter;
    }
    let exit_floor = if commit < 1024 * MIB {
        ResidencyTier::Red
    } else if commit < 2304 * MIB {
        ResidencyTier::Orange
    } else if commit < 6 * GIB || (physical < 2 * GIB && commit < 8 * GIB) {
        ResidencyTier::Yellow
    } else {
        ResidencyTier::Green
    };
    was.min(exit_floor)
}

/// Computes the cheapest-first reclamation cascade plan for `snap`.
///
/// On Windows WDDM, every `DEFAULT`, `GPU_UPLOAD` (BAR), and `UPLOAD`/`READBACK`
/// allocation also charges process commit 1:1. Consequently, `commit_tier`
/// `Orange`/`Red` and `emergency` engage the same cheapest-first stages even
/// when a large `VICTORY_VRAM_BUDGET_MB` keeps `vram_tier == Green`:
/// - `commit_tier >= Orange`: drop empty `64 MiB` tile/sparse-buf heaps and trim
///   idle `LOOSE_BAR_POOL` buffers (`0` visual cost), plus gently evict cold
///   unreferenced BAR/sparse windows (`5 s` idle).
/// - `commit_tier == Red` / `emergency`: tighten cold window eviction (`2 s` /
///   `1 s`) and engage Stage 2 sparse texture top-mip demotion (`mip 0` in
///   `Red` at `3 s` idle; `mip 0..2` in `emergency` at `1.5 s` idle) so full
///   `64 MiB` tile heaps return to DXGI and OS commit.
pub(crate) fn plan_cascade(snap: ResidencySnapshot) -> CascadePlan {
    let vram_high = snap.vram_tier >= ResidencyTier::Orange;
    let vram_red = snap.vram_tier == ResidencyTier::Red;
    let commit_high = snap.commit_tier >= ResidencyTier::Orange || snap.emergency;
    let commit_red = snap.commit_tier == ResidencyTier::Red || snap.emergency;

    let (vram_win_goal, vram_win_idle) = if vram_red {
        let soft = snap.vram_budget / 100 * 82;
        (snap.vram_used.saturating_sub(soft).clamp(128 * MIB, 512 * MIB), 1_000)
    } else if vram_high {
        let soft = snap.vram_budget / 100 * 84;
        (snap.vram_used.saturating_sub(soft).clamp(64 * MIB, 256 * MIB), 3_000)
    } else {
        (0, 15_000)
    };
    let (commit_win_goal, commit_win_idle) = if snap.emergency {
        ((1024 * MIB).saturating_sub(snap.avail_commit).clamp(128 * MIB, 512 * MIB), 1_000)
    } else if commit_red {
        ((1024 * MIB).saturating_sub(snap.avail_commit).clamp(128 * MIB, 512 * MIB), 2_000)
    } else if commit_high {
        ((2048 * MIB).saturating_sub(snap.avail_commit).clamp(64 * MIB, 256 * MIB), 5_000)
    } else {
        (0, 15_000)
    };
    let evict_windows_goal = vram_win_goal.max(commit_win_goal);
    let evict_windows_idle_ms = match (vram_win_goal > 0, commit_win_goal > 0) {
        (true, true) => vram_win_idle.min(commit_win_idle),
        (true, false) => vram_win_idle,
        (false, true) => commit_win_idle,
        (false, false) => 15_000,
    };

    let (vram_mip_first, vram_mip_goal, vram_mip_idle) = if vram_red {
        let soft = snap.vram_budget / 100 * 82;
        (Some(2), snap.vram_used.saturating_sub(soft).max(256 * MIB), 1_000)
    } else if vram_high {
        let soft = snap.vram_budget / 100 * 84;
        (Some(1), snap.vram_used.saturating_sub(soft).max(128 * MIB), 3_000)
    } else {
        (None, 0, 10_000)
    };
    let (commit_mip_first, commit_mip_goal, commit_mip_idle) = if snap.emergency {
        (Some(2), (1024 * MIB).saturating_sub(snap.avail_commit).max(256 * MIB), 1_500)
    } else if commit_red {
        (Some(1), (1024 * MIB).saturating_sub(snap.avail_commit).clamp(128 * MIB, 512 * MIB), 3_000)
    } else {
        (None, 0, 10_000)
    };
    let sparse_mip_target_first = vram_mip_first.max(commit_mip_first);
    let sparse_mip_goal = vram_mip_goal.max(commit_mip_goal);
    let sparse_mip_idle_ms = match (vram_mip_first.is_some(), commit_mip_first.is_some()) {
        (true, true) => vram_mip_idle.min(commit_mip_idle),
        (true, false) => vram_mip_idle,
        (false, true) => commit_mip_idle,
        (false, false) => 10_000,
    };

    CascadePlan {
        aggressive_tile_heaps: vram_high || commit_high,
        trim_host_pools: snap.commit_tier >= ResidencyTier::Yellow || snap.emergency,
        trim_bar_pool: vram_high || commit_high,
        evict_windows_goal,
        evict_windows_idle_ms,
        sparse_mip_target_first,
        sparse_mip_goal,
        sparse_mip_idle_ms,
    }
}

/// Stage 3 (last resort) whole-texture eviction budget driven by OS commit
/// pressure (`commit_tier == Red` or `emergency`) after Stages 0–2 have already
/// reclaimed `pre_reclaimed_bytes`.
///
/// Returns `Some((idle_ms, max_bytes))` only while commit needs relief below
/// `768 MiB` (`Red`) or `1 GiB` (`emergency`), preventing unbounded `TEXTURES`
/// / `tiles` WDDM commit growth when `VICTORY_VRAM_BUDGET_MB` keeps `vram_tier`
/// `Green` on a 32 GiB RAM host.
pub(crate) fn commit_whole_eviction(
    snap: ResidencySnapshot,
    pre_reclaimed_bytes: u64,
) -> Option<(u64, u64)> {
    let (idle_ms, raw_goal) = if snap.emergency {
        (1_500, (1024 * MIB).saturating_sub(snap.avail_commit).clamp(256 * MIB, 512 * MIB))
    } else if snap.commit_tier == ResidencyTier::Red && snap.avail_commit < 768 * MIB {
        (5_000, (768 * MIB).saturating_sub(snap.avail_commit).clamp(128 * MIB, 256 * MIB))
    } else {
        return None;
    };
    let remaining = raw_goal.saturating_sub(pre_reclaimed_bytes);
    (remaining > 0).then_some((idle_ms, remaining))
}

fn commit_room_ok(avail_commit: u64, refused: bool) -> bool {
    !refused && avail_commit >= 512 * MIB
}

/// Whether OS commit has enough headroom (`>= 512 MiB` and no active OOM
/// backoff) for `resource::room()` to admit new texture/tile heap growth.
pub(crate) fn commit_has_room() -> bool {
    let now = crate::host::coarse_ms();
    commit_room_ok(sample_commit(now), now < RETRY_UPLOAD_AT.load(Ordering::Relaxed))
}

/// Current hysteresis-stabilized local VRAM pressure tier.
#[inline]
pub(crate) fn vram_tier() -> ResidencyTier {
    ResidencyTier::from_u8(VRAM_TIER.load(Ordering::Relaxed))
}

/// Current hysteresis-stabilized host RAM/commit pressure tier.
#[inline]
pub(crate) fn commit_tier() -> ResidencyTier {
    ResidencyTier::from_u8(COMMIT_TIER.load(Ordering::Relaxed))
}

/// Current combined residency tier (`max(vram_tier, commit_tier)`).
#[inline]
pub(crate) fn tier() -> ResidencyTier {
    ResidencyTier::from_u8(OVERALL_TIER.load(Ordering::Relaxed))
}

/// Whether sparse `waiting` textures may retry mapping tiles without fighting
/// active `demote_sparse_mips` reclamation (which runs only at `vram >= Orange`
/// or `commit >= Red`). Keeping retries enabled during `commit == Orange` with
/// `vram <= Yellow` prevents transient Red spikes from leaving textures
/// permanently unmapped/black.
#[inline]
pub(crate) fn can_retry_sparse() -> bool {
    vram_tier() < ResidencyTier::Orange && commit_tier() < ResidencyTier::Red
}

/// Updates the residency snapshot + tiers without running reclamation side
/// effects (also usable in tests to drive deterministic transitions).
pub(crate) fn sample_and_update(vram: Option<[u64; 4]>) -> ResidencySnapshot {
    let status = memory_status();
    let (avail_phys, avail_commit) = match status {
        Some(s) => {
            AVAILABLE_COMMIT.store(s.ullAvailPageFile, Ordering::Relaxed);
            HEADROOM.store(s.ullAvailPhys.min(s.ullAvailPageFile), Ordering::Relaxed);
            (s.ullAvailPhys, s.ullAvailPageFile)
        }
        None => {
            let c = AVAILABLE_COMMIT.load(Ordering::Relaxed);
            (HEADROOM.load(Ordering::Relaxed), c)
        }
    };
    let [vram_budget, vram_used, shared_budget, shared_used] = vram.unwrap_or([0; 4]);
    let refused = upload_refused();
    let emergency = refused || avail_commit <= 128 * MIB;

    let prev_vram = vram_tier();
    let prev_commit = commit_tier();
    let prev_overall = ResidencyTier::from_u8(OVERALL_TIER.load(Ordering::Relaxed));

    let next_vram = next_vram_tier(prev_vram, vram_budget, vram_used);
    let next_commit = next_commit_tier(prev_commit, avail_phys, avail_commit, refused);
    let next_overall = next_vram.max(next_commit);

    VRAM_TIER.store(next_vram as u8, Ordering::Relaxed);
    COMMIT_TIER.store(next_commit as u8, Ordering::Relaxed);
    OVERALL_TIER.store(next_overall as u8, Ordering::Relaxed);

    let was_pressured = PRESSURED.swap(next_commit >= ResidencyTier::Yellow, Ordering::Relaxed);
    let now_pressured = next_commit >= ResidencyTier::Yellow;
    if now_pressured != was_pressured {
        if now_pressured {
            tracing::warn!(
                pid = std::process::id(),
                frame = crate::frame::current(),
                physical_free_mib = avail_phys >> 20,
                available_commit_mib = avail_commit >> 20,
                buffer_mirror_span_mib = crate::shadow::live_span_bytes() >> 20,
                texture_staging_mib = crate::texture::live_staging_bytes() >> 20,
                spare_scratch_mib = crate::host::ALIVE[4].load(Ordering::Relaxed) >> 20,
                game_filled_gpu_texture_mib = crate::resource::KINDS[1].load(Ordering::Relaxed) >> 20,
                "host memory pressure: limiting texture prefetch and idle upload storage"
            );
        } else {
            tracing::info!(
                physical_free_mib = avail_phys >> 20,
                available_commit_mib = avail_commit >> 20,
                "host memory pressure cleared"
            );
        }
    }

    if next_overall != prev_overall || next_vram != prev_vram || next_commit != prev_commit {
        TRANSITIONS.fetch_add(1, Ordering::Relaxed);
        let pct = if vram_budget > 0 {
            vram_used as f64 * 100.0 / vram_budget as f64
        } else {
            0.0
        };
        let escalated = next_overall > prev_overall
            || (next_overall == prev_overall && (next_vram > prev_vram || next_commit > prev_commit));
        if escalated {
            tracing::warn!(
                frame = crate::frame::current(),
                from = prev_overall.as_str(),
                to = next_overall.as_str(),
                vram_tier = next_vram.as_str(),
                vram_used_mb = vram_used >> 20,
                vram_budget_mb = vram_budget >> 20,
                vram_pct = format_args!("{pct:.1}%"),
                commit_tier = next_commit.as_str(),
                commit_free_mb = avail_commit >> 20,
                "residency tier escalated"
            );
        } else {
            tracing::info!(
                frame = crate::frame::current(),
                from = prev_overall.as_str(),
                to = next_overall.as_str(),
                vram_tier = next_vram.as_str(),
                vram_used_mb = vram_used >> 20,
                vram_budget_mb = vram_budget >> 20,
                vram_pct = format_args!("{pct:.1}%"),
                commit_tier = next_commit.as_str(),
                commit_free_mb = avail_commit >> 20,
                "residency tier recovered"
            );
        }
    }

    let snap = ResidencySnapshot {
        vram_budget,
        vram_used,
        shared_budget,
        shared_used,
        avail_phys,
        avail_commit,
        vram_tier: next_vram,
        commit_tier: next_commit,
        tier: next_overall,
        emergency,
    };
    *LAST_SNAPSHOT.lock().unwrap_or_else(|e| e.into_inner()) = Some(snap);
    snap
}

/// Unified once-per-second tick called from `host::sweep()`. Samples DXGI VRAM
/// and OS commit once, updates hysteresis tiers, and executes the strict 4-stage
/// cheapest-first reclamation cascade.
pub(crate) fn tick(vram: Option<[u64; 4]>) -> ResidencySnapshot {
    let snap = sample_and_update(vram);
    let plan = plan_cascade(snap);

    // Stage 0 (0 visual cost): reclaim completed resting tiles & trim empty pool slabs.
    let heaps_freed = crate::pool::room_for_tier(vram, snap.vram_tier, snap.commit_tier, snap.emergency);
    if heaps_freed > 0 {
        RECLAIMED[0].fetch_add(heaps_freed, Ordering::Relaxed);
    }

    // Stage 1 (0 visual cost): trim host pools, BAR pool, and evict cold unreferenced
    // BAR + sparse LOOSE windows before touching any live textures.
    if plan.trim_host_pools {
        crate::host::trim_host_pools(snap.commit_tier, snap.emergency);
    }
    if plan.trim_bar_pool {
        crate::shadow::loose_bar_trim();
    }
    let mut stage1_vram_reclaimed = heaps_freed;
    if plan.evict_windows_goal > 0 {
        let sparse_freed = crate::shadow::evict_cold_sparse_windows(
            plan.evict_windows_goal,
            plan.evict_windows_idle_ms,
        );
        if sparse_freed > 0 {
            RECLAIMED[2].fetch_add(sparse_freed, Ordering::Relaxed);
            stage1_vram_reclaimed = stage1_vram_reclaimed.saturating_add(sparse_freed);
        }
        let remaining = plan.evict_windows_goal.saturating_sub(sparse_freed);
        if remaining > 0 {
            let bar_freed = crate::shadow::evict_cold_bar_windows_with_idle(
                remaining,
                plan.evict_windows_idle_ms,
            );
            if bar_freed > 0 {
                RECLAIMED[1].fetch_add(bar_freed, Ordering::Relaxed);
                stage1_vram_reclaimed = stage1_vram_reclaimed.saturating_add(bar_freed);
            }
        }
    }
    crate::pipeline::trim_library();
    crate::shadow::let_go_idle();
    crate::texture::let_go_idle();

    // Stage 2 (near-0 visual cost): Active Sparse Texture Mip-Demotion (`NULL` tiles).
    let mut stage2_demoted = 0u64;
    if let Some(target_first) = plan.sparse_mip_target_first {
        let goal = plan.sparse_mip_goal.saturating_sub(stage1_vram_reclaimed);
        if goal > 0 {
            stage2_demoted = crate::resource::demote_sparse_mips(target_first, goal, plan.sparse_mip_idle_ms);
            if stage2_demoted > 0 {
                RECLAIMED[3].fetch_add(stage2_demoted, Ordering::Relaxed);
            }
        }
    }

    // Stage 3 (last resort): Whole-texture eviction only for remaining over-target bytes.
    let pre_reclaimed = stage1_vram_reclaimed.saturating_add(stage2_demoted);
    let commit_whole = commit_whole_eviction(snap, pre_reclaimed);
    let whole_evicted = crate::resource::evict_idle_whole(vram, pre_reclaimed, commit_whole);
    if whole_evicted > 0 {
        RECLAIMED[4].fetch_add(whole_evicted, Ordering::Relaxed);
    }

    // Rate-limited 1 Hz retry for any sparse buffer tiles deferred under VRAM pressure.
    crate::shadow::flush_sparse_retries();

    snap
}

/// Unified 5-second `residency:` telemetry line logged alongside `vram budget:`.
pub(crate) fn report(vram: Option<[u64; 4]>) {
    let snap = *LAST_SNAPSHOT.lock().unwrap_or_else(|e| e.into_inner());
    let [budget, used, _, _] = vram.unwrap_or_else(|| {
        snap.map_or([0; 4], |s| [s.vram_budget, s.vram_used, s.shared_budget, s.shared_used])
    });
    let pct = if budget > 0 { used as f64 * 100.0 / budget as f64 } else { 0.0 };
    let commit_free_mb = snap.map_or_else(
        || AVAILABLE_COMMIT.load(Ordering::Relaxed) >> 20,
        |s| s.avail_commit >> 20,
    );
    let [heaps, bar, sparse_buf, sparse_mip, whole_tex] =
        [0, 1, 2, 3, 4].map(|i| RECLAIMED[i].load(Ordering::Relaxed) >> 20);
    let transitions = TRANSITIONS.load(Ordering::Relaxed);
    tracing::info!(
        "residency: tier={} (vram={} {:.1}% [{} / {} MB], commit={} {} MB free, transitions={}); \
         dxgi-heaps-freed={} MB; evicted/demoted since start: bar={} MB, sparse-buf={} MB, sparse-mip={} MB, whole-tex={} MB",
        tier().as_str(),
        vram_tier().as_str(),
        pct,
        used >> 20,
        budget >> 20,
        commit_tier().as_str(),
        commit_free_mb,
        transitions,
        heaps,
        bar,
        sparse_buf,
        sparse_mip,
        whole_tex,
    );
}

#[cfg(test)]
pub(crate) fn reclaimed_snapshot() -> [u64; 5] {
    [0, 1, 2, 3, 4].map(|i| RECLAIMED[i].load(Ordering::Relaxed))
}

#[cfg(test)]
pub(crate) fn lock_tiers_for_test() -> std::sync::MutexGuard<'static, ()> {
    static TEST_LOCK: Mutex<()> = Mutex::new(());
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
pub(crate) fn reset_tiers_for_test() {
    VRAM_TIER.store(ResidencyTier::Green as u8, Ordering::Relaxed);
    COMMIT_TIER.store(ResidencyTier::Green as u8, Ordering::Relaxed);
    OVERALL_TIER.store(ResidencyTier::Green as u8, Ordering::Relaxed);
    PRESSURED.store(false, Ordering::Relaxed);
}

pub(crate) fn headroom() -> Option<u64> {
    let bytes = HEADROOM.load(Ordering::Relaxed);
    (bytes != u64::MAX).then_some(bytes)
}

pub(crate) fn pressured() -> bool {
    PRESSURED.load(Ordering::Relaxed)
}

/// True when OS commit headroom is critically low (< 1.5 GiB) or an allocation
/// just failed with `E_OUTOFMEMORY`, requiring emergency throttling.
pub(crate) fn critical_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 1536 * MIB
}

/// True when OS commit headroom is below 512 MiB or an allocation recently
/// failed with `E_OUTOFMEMORY`, requiring pools to shrink to compact working-set
/// caps (while still avoiding per-frame reallocation churn on Windows'
/// auto-pagefile plateau).
pub(crate) fn very_low_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) < 512 * MIB
}

/// True when OS commit headroom has hit the emergency floor (`<= 128 MiB`) or
/// an allocation recently failed with `E_OUTOFMEMORY`, requiring all reusable
/// pools to drain to zero.
pub(crate) fn emergency_commit() -> bool {
    let now = crate::host::coarse_ms();
    now < RETRY_UPLOAD_AT.load(Ordering::Relaxed) || sample_commit(now) <= 128 * MIB
}

/// Maximum number of already-committed indirect resources retained per pool.
pub(crate) fn completed_indirect_limit(usual: usize) -> usize {
    if !crate::list::pools() || upload_refused() {
        return 0;
    }
    completed_spares_for_commit(usual, sample_commit(crate::host::coarse_ms()))
}

/// Maximum number of local-VRAM (`D3D12_HEAP_TYPE_DEFAULT`) indirect batch
/// scratch buffers retained in `SPARE_BATCH`. These live in GPU VRAM rather
/// than host commit, so they stay pooled unless host commit hits the
/// emergency floor (`<= 128 MiB`) or an allocation failed.
pub(crate) fn completed_vram_indirect_limit(usual: usize) -> usize {
    if !crate::list::pools() || upload_refused() {
        return 0;
    }
    completed_vram_spares_for_commit(usual, sample_commit(crate::host::coarse_ms()))
}

fn completed_vram_spares_for_commit(usual: usize, commit: u64) -> usize {
    if commit <= 128 * MIB {
        0
    } else {
        usual
    }
}

fn completed_spares_for_commit(usual: usize, commit: u64) -> usize {
    // At 193 MiB free the two pools together hold at most 3 MiB:
    // eight 256 KiB batches and eight pairs of 64 KiB committed budgets.
    if commit <= 128 * MIB {
        0
    } else if commit < 256 * MIB {
        usual.min(8)
    } else if commit < 1536 * MIB {
        usual.min(16)
    } else {
        usual
    }
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, pressure: bool, critical: bool, limited: bool, staging: u64) -> u64 {
    if critical {
        bytes.min(16 << 20)
    } else if pressure || (limited && staging >= GIB) {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_and_lookahead_leave_room_for_live_game_allocations() {
        for (commit, bake, lookahead, growth) in [
            (128 * MIB, false, false, false),
            (256 * MIB, true, false, false),
            (512 * MIB, true, true, false),
            (768 * MIB, true, true, false),
            (1024 * MIB, true, true, true),
        ] {
            assert_eq!(has_upload_reserve(commit, true), bake);
            assert_eq!(has_upload_reserve(commit, false), lookahead);
            assert_eq!(has_growth_reserve(commit, false), growth);
        }
    }

    #[test]
    fn completed_indirect_storage_has_a_small_reuse_window_before_emergency_release() {
        assert_eq!(completed_spares_for_commit(64, 128 * MIB), 0);
        assert_eq!(completed_spares_for_commit(64, 193 * MIB), 8);
        assert_eq!(completed_spares_for_commit(32, 256 * MIB), 16);
        assert_eq!(completed_spares_for_commit(32, 1536 * MIB), 32);
        assert_eq!(completed_spares_for_commit(4, 193 * MIB), 4);
        assert_eq!(completed_spares_for_commit(0, 2048 * MIB), 0);
        assert_eq!(completed_vram_spares_for_commit(64, 128 * MIB), 0);
        assert_eq!(completed_vram_spares_for_commit(64, 193 * MIB), 64);
        assert_eq!(completed_vram_spares_for_commit(64, 256 * MIB), 64);
        assert_eq!(completed_vram_spares_for_commit(64, 1200 * MIB), 64);
    }

    #[test]
    fn vram_tier_hysteresis_escalates_and_recovers_without_oscillation() {
        use ResidencyTier::*;
        let b = 8 * GIB;
        let pct = |p: u64| (b * p).div_ceil(100);

        // Escalate step by step.
        assert_eq!(next_vram_tier(Green, b, pct(77)), Green);
        assert_eq!(next_vram_tier(Green, b, pct(78)), Yellow);
        // Inside hysteresis band (74..78%) stays Yellow.
        assert_eq!(next_vram_tier(Yellow, b, pct(76)), Yellow);
        assert_eq!(next_vram_tier(Yellow, b, pct(74)), Yellow);
        assert_eq!(next_vram_tier(Yellow, b, pct(73)), Green);

        assert_eq!(next_vram_tier(Yellow, b, pct(85)), Yellow);
        assert_eq!(next_vram_tier(Yellow, b, pct(86)), Orange);
        assert_eq!(next_vram_tier(Orange, b, pct(84)), Orange);
        assert_eq!(next_vram_tier(Orange, b, pct(82)), Orange);
        assert_eq!(next_vram_tier(Orange, b, pct(81)), Yellow);

        assert_eq!(next_vram_tier(Orange, b, pct(91)), Orange);
        assert_eq!(next_vram_tier(Orange, b, pct(92)), Red);
        assert_eq!(next_vram_tier(Red, b, pct(90)), Red);
        assert_eq!(next_vram_tier(Red, b, pct(88)), Red);
        assert_eq!(next_vram_tier(Red, b, pct(87)), Orange);

        // Multi-tier jumps in both directions work immediately.
        assert_eq!(next_vram_tier(Green, b, pct(95)), Red);
        assert_eq!(next_vram_tier(Red, b, pct(70)), Green);
        assert_eq!(next_vram_tier(Red, 0, 100), Green);
    }

    #[test]
    fn commit_tier_hysteresis_covers_both_physical_and_commit_and_oom() {
        use ResidencyTier::*;
        // Low physical RAM alone with ample commit (>= 8 GiB) must NOT trip Yellow
        // (Windows Standby cache routinely leaves ~2.3 GiB free physical RAM).
        assert_eq!(next_commit_tier(Green, 3 * GIB, 16 * GIB, false), Green);
        assert_eq!(next_commit_tier(Green, 2364 * MIB, 16320 * MIB, false), Green);
        assert_eq!(next_commit_tier(Green, GIB, 8 * GIB, false), Green);
        // Tight physical (<= 1 GiB) paired with < 8 GiB commit enters Yellow.
        assert_eq!(next_commit_tier(Green, GIB, 7 * GIB, false), Yellow);
        assert_eq!(next_commit_tier(Yellow, 1536 * MIB, 7 * GIB, false), Yellow);
        assert_eq!(next_commit_tier(Yellow, 2 * GIB, 6 * GIB, false), Green);
        assert_eq!(next_commit_tier(Yellow, 1536 * MIB, 8 * GIB, false), Green);
        // Commit watermark hysteresis.
        assert_eq!(next_commit_tier(Green, 12 * GIB, 4 * GIB, false), Yellow);
        assert_eq!(next_commit_tier(Yellow, 6 * GIB, 5 * GIB, false), Yellow);
        assert_eq!(next_commit_tier(Yellow, 5 * GIB, 6 * GIB, false), Green);
        assert_eq!(next_commit_tier(Green, 4 * GIB, 5 * GIB, false), Green);

        // Orange & Red commit watermarks with hysteresis.
        assert_eq!(next_commit_tier(Yellow, 8 * GIB, 1500 * MIB, false), Orange);
        assert_eq!(next_commit_tier(Orange, 8 * GIB, 2000 * MIB, false), Orange);
        assert_eq!(next_commit_tier(Orange, 8 * GIB, 2400 * MIB, false), Yellow);
        assert_eq!(next_commit_tier(Orange, 8 * GIB, 400 * MIB, false), Red);
        assert_eq!(next_commit_tier(Red, 8 * GIB, 800 * MIB, false), Red);
        assert_eq!(next_commit_tier(Red, 8 * GIB, 1100 * MIB, false), Orange);

        // Allocation refusal forces Red regardless of reported commit.
        assert_eq!(next_commit_tier(Green, 32 * GIB, 32 * GIB, true), Red);
    }

    #[test]
    fn cascade_plan_escalates_cheapest_first_by_tier() {
        use ResidencyTier::*;
        let make = |vram_tier, commit_tier, used_mb: u64| ResidencySnapshot {
            vram_budget: 8192 * MIB,
            vram_used: used_mb * MIB,
            shared_budget: 16384 * MIB,
            shared_used: 2048 * MIB,
            avail_phys: 16 * GIB,
            avail_commit: 16 * GIB,
            vram_tier,
            commit_tier,
            tier: vram_tier.max(commit_tier),
            emergency: false,
        };
        let green = plan_cascade(make(Green, Green, 5000));
        assert!(!green.aggressive_tile_heaps);
        assert!(!green.trim_host_pools);
        assert!(!green.trim_bar_pool);
        assert_eq!(green.evict_windows_goal, 0);
        assert_eq!(green.sparse_mip_target_first, None);

        let orange = plan_cascade(make(Orange, Green, 7200));
        assert!(orange.aggressive_tile_heaps);
        assert!(!orange.trim_host_pools);
        assert!(orange.trim_bar_pool);
        assert!(orange.evict_windows_goal >= 64 * MIB);
        assert_eq!(orange.sparse_mip_target_first, Some(1));
        assert_eq!(orange.sparse_mip_idle_ms, 3_000);

        let red = plan_cascade(make(Red, Yellow, 7800));
        assert!(red.aggressive_tile_heaps);
        assert!(red.trim_host_pools);
        assert!(red.trim_bar_pool);
        assert!(red.evict_windows_goal >= 128 * MIB);
        assert_eq!(red.sparse_mip_target_first, Some(2));
        assert_eq!(red.sparse_mip_idle_ms, 1_000);
    }

    #[test]
    fn cascade_plan_reclaims_wddm_commit_when_vram_is_green() {
        use ResidencyTier::*;
        let make = |commit_tier, avail_commit_mb: u64, emergency: bool| ResidencySnapshot {
            vram_budget: 24576 * MIB,
            vram_used: 12000 * MIB,
            shared_budget: 16384 * MIB,
            shared_used: 4000 * MIB,
            avail_phys: 2 * GIB,
            avail_commit: avail_commit_mb * MIB,
            vram_tier: Green,
            commit_tier,
            tier: commit_tier,
            emergency,
        };

        // Commit Yellow trims host pools only (no window eviction or mip demotion).
        let yellow = plan_cascade(make(Yellow, 3000, false));
        assert!(!yellow.aggressive_tile_heaps);
        assert!(yellow.trim_host_pools);
        assert!(!yellow.trim_bar_pool);
        assert_eq!(yellow.evict_windows_goal, 0);
        assert_eq!(yellow.sparse_mip_target_first, None);

        // Commit Orange frees empty 64 MiB heaps, trims BAR pool, and gently evicts
        // cold windows (5 s), while leaving sparse texture mips untouched.
        let orange = plan_cascade(make(Orange, 1200, false));
        assert!(orange.aggressive_tile_heaps);
        assert!(orange.trim_host_pools);
        assert!(orange.trim_bar_pool);
        assert!(orange.evict_windows_goal >= 64 * MIB);
        assert_eq!(orange.evict_windows_idle_ms, 5_000);
        assert_eq!(orange.sparse_mip_target_first, None);

        // Commit Red tightens cold window eviction (2 s) and engages Stage 2 mip-0 demotion (3 s).
        let red = plan_cascade(make(Red, 300, false));
        assert!(red.aggressive_tile_heaps);
        assert!(red.trim_host_pools);
        assert!(red.trim_bar_pool);
        assert!(red.evict_windows_goal >= 128 * MIB);
        assert_eq!(red.evict_windows_idle_ms, 2_000);
        assert_eq!(red.sparse_mip_target_first, Some(1));
        assert!(red.sparse_mip_goal >= 128 * MIB);
        assert_eq!(red.sparse_mip_idle_ms, 3_000);

        // Emergency (<= 128 MiB commit or OOM) escalates to mip 0..2 demotion (1.5 s) and 1 s windows.
        let emg = plan_cascade(make(Red, 64, true));
        assert!(emg.aggressive_tile_heaps);
        assert!(emg.trim_bar_pool);
        assert_eq!(emg.evict_windows_idle_ms, 1_000);
        assert_eq!(emg.sparse_mip_target_first, Some(2));
        assert!(emg.sparse_mip_goal >= 256 * MIB);
        assert_eq!(emg.sparse_mip_idle_ms, 1_500);
    }

    #[test]
    fn commit_whole_eviction_targets_only_red_and_emergency_after_pre_reclaimed() {
        use ResidencyTier::*;
        let make = |commit_tier, avail_commit_mb: u64, emergency: bool| ResidencySnapshot {
            vram_budget: 24576 * MIB,
            vram_used: 12000 * MIB,
            shared_budget: 16384 * MIB,
            shared_used: 4000 * MIB,
            avail_phys: 2 * GIB,
            avail_commit: avail_commit_mb * MIB,
            vram_tier: Green,
            commit_tier,
            tier: commit_tier,
            emergency,
        };
        assert_eq!(commit_whole_eviction(make(Green, 8192, false), 0), None);
        assert_eq!(commit_whole_eviction(make(Orange, 1000, false), 0), None);
        // Hysteresis recovery zone (768..1024 MiB) stops whole-texture eviction.
        assert_eq!(commit_whole_eviction(make(Red, 800, false), 0), None);
        // Red below 768 MiB asks for bounded whole-texture eviction at 5 s idle.
        assert_eq!(commit_whole_eviction(make(Red, 300, false), 0), Some((5_000, 256 * MIB)));
        // Stages 0-2 already reclaiming 200 MiB leaves only 56 MiB for Stage 3.
        assert_eq!(
            commit_whole_eviction(make(Red, 300, false), 200 * MIB),
            Some((5_000, 56 * MIB))
        );
        // Stages 0-2 reclaiming >= goal skips Stage 3 completely.
        assert_eq!(commit_whole_eviction(make(Red, 300, false), 256 * MIB), None);
        // Emergency (64 MiB free) asks for up to 512 MiB at 1.5 s idle.
        assert_eq!(commit_whole_eviction(make(Red, 64, true), 0), Some((1_500, 512 * MIB)));
        assert_eq!(
            commit_whole_eviction(make(Red, 64, true), 128 * MIB),
            Some((1_500, 384 * MIB))
        );
    }

    #[test]
    fn commit_room_ok_enforces_512_mib_floor_and_oom_backoff() {
        assert!(!commit_room_ok(511 * MIB, false));
        assert!(commit_room_ok(512 * MIB, false));
        assert!(!commit_room_ok(4 * GIB, true));
    }

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, false, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(0, true, true, false, 0), 0);
        assert_eq!(prefetch_limit(8 << 20, true, true, false, 0), 8 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, false, false, 0), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, true, false, 0), 16 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, false, false, 0), 192 << 20);
    }

    /// Integrated Phase 1 + Phase 2 + Phase 3 hardware stress test and benchmark
    /// on the live RTX GPU: verifies sparse `LOOSE` window VRAM/commit savings,
    /// active sparse 2D texture mip-demotion + 64 MiB heap return to DXGI,
    /// `ResidencyManager` hysteresis transitions, and `FastCopy` batch readback.
    #[test]
    fn r26_hardware_benchmark_sparse_windows_and_mip_demotion_under_8g_budget() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};

        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device; skipping R26 hardware benchmark");
            return;
        };
        if !crate::sparse_buf::tier2_supported() {
            eprintln!("adapter lacks TiledResourcesTier >= 2; skipping R26 hardware benchmark");
            return;
        }
        let _tier_lock = lock_tiers_for_test();
        let _sparse_lock = crate::sparse_buf::lock_for_test();
        reset_tiers_for_test();
        struct ResetTiersOnDrop;
        impl Drop for ResetTiersOnDrop {
            fn drop(&mut self) {
                reset_tiers_for_test();
            }
        }
        let _reset_tiers = ResetTiersOnDrop;
        crate::sparse_buf::reclaim_now_for_test();
        crate::tiles::reclaim_now_for_test();

        // === Benchmark A: 128 x 12 MiB (1,536 MiB virtual) Sparse LOOSE Windows ===
        const WIN_COUNT: usize = 128;
        const WIN_LEN: u64 = 12 << 20;
        const TILE: usize = crate::sparse_buf::TILE_BYTES;
        let dxgi_a0 = host.video_memory();
        let mapped_before = crate::sparse_buf::mapped_bytes();
        let cpu_before = crate::sparse_buf::cpu_commit_bytes();
        let map_calls_before = crate::sparse_buf::STATS[5].load(Ordering::Relaxed);
        let map_us_before = crate::sparse_buf::STATS[6].load(Ordering::Relaxed);
        let heaps_ret_before = crate::sparse_buf::STATS[7].load(Ordering::Relaxed);

        let mut windows = Vec::with_capacity(WIN_COUNT);
        let t_a_start = std::time::Instant::now();
        let mut total_touched_tiles = 0usize;
        for w in 0..WIN_COUNT {
            let (res, sbuf) = crate::sparse_buf::SparseBuf::make(&host.device, WIN_LEN).expect("sparse win");
            let mirror = crate::sparse_buf::SparseMirror::new(WIN_LEN as usize).expect("sparse mirror");
            // Touch 8..=12 non-contiguous tiles per 12 MiB window (avg 10 tiles = 640 KiB / 12 MiB = 5.2%,
            // allocating > 64 MiB so at least one full 64 MiB heap always returns cleanly even if an
            // earlier test in the same process left a live tile in POOL[0]).
            let count = 8 + (w % 5);
            let mut ranges = Vec::with_capacity(count);
            for k in 0..count {
                let tile_idx = (k * 17 + w) % ((WIN_LEN as usize) / TILE);
                let off = tile_idx * TILE;
                assert!(mirror.ensure_committed(off, TILE));
                // SAFETY: `off` tile is committed and owned by `mirror`.
                unsafe { mirror.ptr().add(off).cast::<u32>().write_volatile(((w as u32) << 16) | tile_idx as u32) };
                ranges.push((off, off + TILE));
            }
            ranges.sort_unstable();
            ranges.dedup();
            let newly = sbuf.ensure_tiles_mapped(host.queue(), &host.device, &res, &ranges);
            assert_eq!(newly, ranges.len());
            total_touched_tiles += newly;
            windows.push((res, sbuf, mirror, ranges));
        }
        let t_a_ms = t_a_start.elapsed().as_secs_f64() * 1e3;
        let dxgi_a1 = host.video_memory();
        let virt_mb = (WIN_COUNT as u64 * WIN_LEN) >> 20;
        let mapped_delta = crate::sparse_buf::mapped_bytes() - mapped_before;
        let cpu_delta = crate::sparse_buf::cpu_commit_bytes() - cpu_before;
        let mapped_mb = mapped_delta >> 20;
        let heap_mb = crate::sparse_buf::heap_bytes() >> 20;
        let cpu_mb = cpu_delta >> 20;
        let map_calls = crate::sparse_buf::STATS[5].load(Ordering::Relaxed) - map_calls_before;
        let map_us = crate::sparse_buf::STATS[6].load(Ordering::Relaxed) - map_us_before;
        assert_eq!(mapped_delta, total_touched_tiles as u64 * TILE as u64);
        assert_eq!(cpu_delta, total_touched_tiles as u64 * TILE as u64);
        assert!(mapped_mb * 15 < virt_mb, "expected >93% physical VRAM savings ({mapped_mb} vs {virt_mb} MiB)");

        // Upload first touched tile of windows 0, 63, 127 and read back to verify zero corruption.
        let (up, up_ptr) = host.upload_buffer(3 * TILE as u64).expect("up");
        let (rb, rb_ptr) = host.shared_buffer(3 * TILE as u64).expect("rb");
        let list = host.new_list().expect("list");
        for (slot, &idx) in [0usize, 63, 127].iter().enumerate() {
            let (res, _, mirror, ranges) = &windows[idx];
            let off = ranges[0].0;
            // SAFETY: committed mirror tile -> upload -> reserved buffer -> readback.
            unsafe {
                std::ptr::copy_nonoverlapping(mirror.ptr().add(off), up_ptr.add(slot * TILE), TILE);
                list.list.CopyBufferRegion(res, off as u64, &up, (slot * TILE) as u64, TILE as u64);
                list.list.ResourceBarrier(&[crate::host::transition(
                    res,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.list.CopyBufferRegion(&rb, (slot * TILE) as u64, res, off as u64, TILE as u64);
            }
        }
        list.close();
        host.execute(&[&list]);
        for (slot, &idx) in [0usize, 63, 127].iter().enumerate() {
            let expected = ((idx as u32) << 16) | (windows[idx].3[0].0 / TILE) as u32;
            // SAFETY: GPU completed; read back first u32 of each slot.
            let got = unsafe { rb_ptr.add(slot * TILE).cast::<u32>().read_volatile() };
            assert_eq!(got, expected, "window {idx} sparse readback mismatch");
        }

        // Release all 128 windows and reclaim heaps back to DXGI.
        for (_, sbuf, _, _) in &windows {
            sbuf.mark_retired();
        }
        drop(windows);
        let freed_win_heaps = crate::sparse_buf::reclaim_now_for_test();
        let heaps_ret_after = crate::sparse_buf::STATS[7].load(Ordering::Relaxed);
        assert!(heaps_ret_after > heaps_ret_before && freed_win_heaps >= (64 << 20));
        assert_eq!(crate::sparse_buf::mapped_bytes(), mapped_before);
        assert_eq!(crate::sparse_buf::cpu_commit_bytes(), cpu_before);
        let dxgi_a2 = host.video_memory();

        // === Benchmark B: 64 x 1024x1024 RGBA8 (11-mip, ~341 MiB) Sparse Texture Demotion + Residency Tiers ===
        const TEX_COUNT: usize = 64;
        let tex_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 11,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let mut textures = Vec::with_capacity(TEX_COUNT);
        let tiles_before = crate::tiles::given_total();
        let tile_heaps_before = crate::tiles::STATS[3].load(Ordering::Relaxed);
        let dxgi_b0 = host.video_memory();
        let t_b_map = std::time::Instant::now();
        for _ in 0..TEX_COUNT {
            let mut tex: Option<ID3D12Resource> = None;
            // SAFETY: reserved 2D texture creation on live host device.
            unsafe {
                host.device
                    .CreateReservedResource(&tex_desc, D3D12_RESOURCE_STATE_COMMON, None, &mut tex)
                    .expect("CreateReservedResource(TEX2D)");
            }
            let tex = tex.expect("tex");
            let tiled = crate::tiles::Tiled::make(&host.device, &tex, 11).expect("Tiled::make");
            let all = tiled.every_level();
            let (changed, missing) = tiled.uploaded_on(host.queue(), &host.device, &tex, all, true);
            assert!(changed && !missing);
            assert_eq!(tiled.first_shown(), Some(0));
            textures.push((tex, tiled));
        }
        let b_map_ms = t_b_map.elapsed().as_secs_f64() * 1e3;
        let full_tex_bytes = crate::tiles::given_total() - tiles_before;
        let full_tex_heaps = crate::tiles::STATS[3].load(Ordering::Relaxed) - tile_heaps_before;
        let dxgi_b1 = host.video_memory();

        // Drive ResidencyManager through 8 GiB budget pressure tiers.
        let cap = 8 * GIB;
        let s_green = sample_and_update(Some([cap, cap * 70 / 100, 16 * GIB, GIB]));
        assert_eq!(s_green.vram_tier, ResidencyTier::Green);
        let s_yellow = sample_and_update(Some([cap, cap * 80 / 100, 16 * GIB, GIB]));
        assert_eq!(s_yellow.vram_tier, ResidencyTier::Yellow);
        let s_hold = sample_and_update(Some([cap, cap * 76 / 100, 16 * GIB, GIB]));
        assert_eq!(s_hold.vram_tier, ResidencyTier::Yellow, "hysteresis must hold Yellow at 76%");
        let s_orange = sample_and_update(Some([cap, cap * 87 / 100, 16 * GIB, GIB]));
        assert_eq!(s_orange.vram_tier, ResidencyTier::Orange);
        let p_orange = plan_cascade(s_orange);
        assert_eq!(p_orange.sparse_mip_target_first, Some(1));

        // Execute Stage 2 Orange mip-0 NULL demotion across all 64 textures!
        let t_demote1 = std::time::Instant::now();
        let mut demoted1_bytes = 0u64;
        for (tex, tiled) in &textures {
            let (changed, freed) = tiled.demote_top_mips_on(host.queue(), tex, 1);
            assert!(changed && freed > 0);
            assert_eq!(tiled.first_shown(), Some(1));
            demoted1_bytes += freed;
        }
        let demote1_ms = t_demote1.elapsed().as_secs_f64() * 1e3;
        let heaps_freed_mip1 = crate::tiles::reclaim_now_for_test();
        let after_mip1_bytes = crate::tiles::given_total() - tiles_before;
        let after_mip1_heaps = crate::tiles::STATS[3].load(Ordering::Relaxed) - tile_heaps_before;
        let dxgi_b2 = host.video_memory();
        // Mip 0 of a 1024x1024 texture is ~74% on hardware (1 packed tail tile)
        // and ~69% on WARP (separate packed mip tiles).
        assert!(
            demoted1_bytes * 100 / full_tex_bytes >= 65,
            "expected >= 65% mip-0 demotion savings, got {}%",
            demoted1_bytes * 100 / full_tex_bytes
        );
        assert!(heaps_freed_mip1 >= (192 << 20), "expected >= 3 x 64 MiB heaps returned to DXGI, got {} MiB", heaps_freed_mip1 >> 20);

        // Escalate to Red (93%) -> demote mip 0..2!
        let s_red = sample_and_update(Some([cap, cap * 93 / 100, 16 * GIB, GIB]));
        assert_eq!(s_red.vram_tier, ResidencyTier::Red);
        assert_eq!(plan_cascade(s_red).sparse_mip_target_first, Some(2));
        let mut demoted2_bytes = 0u64;
        for (tex, tiled) in &textures {
            let (changed, freed) = tiled.demote_top_mips_on(host.queue(), tex, 2);
            assert!(changed && freed > 0);
            assert_eq!(tiled.first_shown(), Some(2));
            demoted2_bytes += freed;
        }
        let heaps_freed_mip2 = crate::tiles::reclaim_now_for_test();
        let after_mip2_bytes = crate::tiles::given_total() - tiles_before;

        // Re-promote first 16 textures back to mip 0 cleanly.
        for (tex, tiled) in &textures[..16] {
            let (changed, missing) = tiled.uploaded_on(host.queue(), &host.device, tex, tiled.every_level(), true);
            assert!(changed && !missing);
            assert_eq!(tiled.first_shown(), Some(0));
        }

        // Cleanup textures & verify 100% return to DXGI.
        drop(textures);
        let _ = crate::tiles::reclaim_now_for_test();
        assert_eq!(crate::tiles::given_total(), tiles_before);
        assert_eq!(crate::tiles::STATS[3].load(Ordering::Relaxed), tile_heaps_before);

        // === Benchmark C: Class 2 FastCopy Batch Readback (64 x 64 KiB = 4 MiB in 1 submit) ===
        const BATCH_BLOCKS: usize = 64;
        const BATCH_BYTES: u64 = (BATCH_BLOCKS * TILE) as u64;
        let uav = host.uav_buffer(BATCH_BYTES).expect("uav");
        let (src_up, src_ptr) = host.upload_buffer(BATCH_BYTES).expect("src_up");
        // SAFETY: mapped upload buffer of 4 MiB.
        unsafe {
            for b in 0..BATCH_BLOCKS {
                let p = src_ptr.add(b * TILE);
                std::ptr::write_bytes(p, (b as u8).wrapping_mul(13).wrapping_add(7), TILE);
                p.cast::<u32>().write_volatile(0xA500_0000 | b as u32);
            }
        }
        let prep = host.new_list().expect("prep");
        // SAFETY: open list, valid 4 MiB copy into DEFAULT UAV buffer.
        unsafe { prep.list.CopyBufferRegion(&uav, 0, &src_up, 0, BATCH_BYTES) };
        prep.close();
        host.execute(&[&prep]);

        let offsets: Vec<u64> = (0..BATCH_BLOCKS).map(|b| (b * TILE) as u64).collect();
        let t_fc_cold = std::time::Instant::now();
        let dst = host
            .readback_buffer_batch_now(&uav, &offsets, TILE)
            .expect("FastCopy batch readback (cold)");
        let fc_cold_us = t_fc_cold.elapsed().as_micros() as f64;
        assert_eq!(dst.len(), BATCH_BYTES as usize);
        let t_fc_warm = std::time::Instant::now();
        let dst_warm = host
            .readback_buffer_batch_now(&uav, &offsets, TILE)
            .expect("FastCopy batch readback (warm)");
        let fc_warm_us = t_fc_warm.elapsed().as_micros() as f64;
        assert_eq!(dst_warm.len(), BATCH_BYTES as usize);
        for b in 0..BATCH_BLOCKS {
            let word = u32::from_le_bytes(dst_warm[b * TILE..b * TILE + 4].try_into().unwrap());
            assert_eq!(word, 0xA500_0000 | b as u32);
        }
        assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok());

        // Also smoke-test live `ResidencyManager::tick()` + `report()` path without panicking.
        let live_snap = tick(host.video_memory());
        report(host.video_memory());
        let _ = live_snap;

        // Recover tier cleanly back to Green.
        let s_back = sample_and_update(Some([cap, cap * 65 / 100, 16 * GIB, GIB]));
        assert_eq!(s_back.vram_tier, ResidencyTier::Green);
        let _ = reclaimed_snapshot();

        eprintln!(
            "\n=== R26 RTX HARDWARE BENCHMARK ===\n\
             [A] Sparse LOOSE Windows: {WIN_COUNT} x 12 MiB ({virt_mb} MiB virtual) -> {mapped_mb} MiB GPU mapped ({heap_mb} MiB heaps, {cpu_mb} MiB CPU commit) = {:.1}% savings\n\
                 UpdateTileMappings: {map_calls} calls, {:.2} ms total ({:.1} us/call), wall={t_a_ms:.2} ms | reclaimed {} MiB heaps\n\
                 DXGI local MiB: before={} -> peak={} -> after_reclaim={} | shared MiB: before={} -> peak={}\n\
             [B] Sparse 2D Textures: {TEX_COUNT} x 1024x1024 RGBA8 (11 mips) -> full {} MiB ({} MiB heaps) in {b_map_ms:.2} ms\n\
                 Orange mip-0 NULL demote: -{} MiB ({:.1}%) in {demote1_ms:.2} ms ({:.1} us/tex) -> {} MiB live ({} MiB heaps, {} MiB returned to DXGI)\n\
                 Red mip-0..2 NULL demote: -{} MiB total -> {} MiB live (+{} MiB heaps returned)\n\
                 DXGI local MiB: before={} -> full={} -> after_mip1={}\n\
             [C] Class 2 FastCopy Batch Readback: {BATCH_BLOCKS} x 64 KiB (4.0 MiB in 1 COPY submit) = cold {fc_cold_us:.1} us, warm {fc_warm_us:.1} us ({:.2} GB/s warm)\n\
             ==================================",
            (1.0 - (mapped_mb as f64 / virt_mb as f64)) * 100.0,
            map_us as f64 / 1000.0,
            map_us as f64 / map_calls.max(1) as f64,
            freed_win_heaps >> 20,
            dxgi_a0.map_or(0, |m| m[1] >> 20),
            dxgi_a1.map_or(0, |m| m[1] >> 20),
            dxgi_a2.map_or(0, |m| m[1] >> 20),
            dxgi_a0.map_or(0, |m| m[3] >> 20),
            dxgi_a1.map_or(0, |m| m[3] >> 20),
            full_tex_bytes >> 20,
            full_tex_heaps >> 20,
            demoted1_bytes >> 20,
            demoted1_bytes as f64 * 100.0 / full_tex_bytes as f64,
            demote1_ms * 1000.0 / TEX_COUNT as f64,
            after_mip1_bytes >> 20,
            after_mip1_heaps >> 20,
            heaps_freed_mip1 >> 20,
            (demoted1_bytes + demoted2_bytes) >> 20,
            after_mip2_bytes >> 20,
            heaps_freed_mip2 >> 20,
            dxgi_b0.map_or(0, |m| m[1] >> 20),
            dxgi_b1.map_or(0, |m| m[1] >> 20),
            dxgi_b2.map_or(0, |m| m[1] >> 20),
            (BATCH_BYTES as f64 / 1e9) / (fc_warm_us / 1e6),
        );
    }
}
