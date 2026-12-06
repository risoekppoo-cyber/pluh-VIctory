//! Residency and memory pressure: card and system memory budgets, idle times, mapping and residency calls, sweeps.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// How long host copies of textures the title fills must have been idle to
/// be let go, in milliseconds, and how many bytes of them go at most (the
/// longest idle first): none but those of ten minutes while what is in use
/// of the card (`used`: without what our own blocks have free, with what is
/// kept free for others) is under 88 % of its budget, else enough to come
/// down to 85 %. `VICTORY_TEXTURE_KEEP=0`: [`vram_idle_ms`]' older rule,
/// all that are idle; `=1`: that rule with its two longer times.
///
/// (By those times everything idle for 2.5 s went from 75 % of the budget
/// on: 61,000 of them in the first 300 s of session play-1125-0203, at 78 to
/// 80 %, of which 13,000 were made and uploaded again.)
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn vram_keep(budget: u64, used: u64) -> (u64, u64) {
    vram_keep_below(budget, used, budget / 100 * 90)
}

/// [`vram_keep`] around the texture queue's line `line` (`crate::resource::room_line`)
/// instead of 90 % of the budget: none go while `used` is 2 % of the budget
/// under it or more, those idle 5 s go down to 5 % under it while it is
/// under 5 % over it, those idle 1.5 s above that.
pub(crate) fn vram_keep_below(budget: u64, used: u64, line: u64) -> (u64, u64) {
    const KEPT_MS: u64 = 600_000;
    const IDLE_MS: u64 = 5_000;
    const SHORT_MS: u64 = 1_500;
    if budget == 0 {
        return (IDLE_MS, u64::MAX);
    }
    let step = budget / 100;
    let aim = line.saturating_sub(5 * step);
    if used < line.saturating_sub(2 * step) {
        (KEPT_MS, u64::MAX)
    } else if used < line + 5 * step {
        (IDLE_MS, used.saturating_sub(aim))
    } else {
        (SHORT_MS, used.saturating_sub(aim))
    }
}

/// Effective idle timeout (in milliseconds) for VRAM-backed host textures,
/// scaled down under VRAM pressure. Never returns less than 1,000 ms so
/// handles not yet recorded into a list or slot remain protected.
///
/// With room on the card nothing has to go: in session play-1125-0127 88,000
/// of them (31 GB) went after 5 s with 7 GB of the card free, and 24,700
/// (12 GB) had to be made and uploaded again.
/// `VICTORY_TEXTURE_KEEP=0`: 5 s there too, as before.
pub(crate) fn vram_idle_ms(video_memory: Option<[u64; 4]>) -> u64 {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| std::env::var_os("VICTORY_TEXTURE_KEEP").is_none_or(|v| v != "0"));
    vram_idle_for(video_memory, keep)
}

pub(super) fn vram_idle_for(video_memory: Option<[u64; 4]>, keep: bool) -> u64 {
    const KEPT_MS: u64 = 600_000;
    const LONG_MS: u64 = 30_000;
    const NORMAL_MS: u64 = 5_000;
    const MODERATE_MS: u64 = 2_500;
    const HIGH_MS: u64 = 1_000;
    let Some([budget, used, ..]) = video_memory else {
        return NORMAL_MS;
    };
    if budget == 0 {
        return NORMAL_MS;
    }
    let used_pct = (u128::from(used) * 100) / u128::from(budget);
    if used_pct >= 85 {
        HIGH_MS
    } else if used_pct >= 75 {
        MODERATE_MS
    } else if !keep {
        NORMAL_MS
    } else if used_pct >= 68 {
        LONG_MS
    } else {
        KEPT_MS
    }
}

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
pub(super) fn wait_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() { D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT } else { D3D12_HEAP_FLAG_NONE }
}

/// Whether pooled indirect scratch buffers, smaller send-upload buckets, and
/// fast mapping-fence spinning are active (`VICTORY_RESIDENCY_POOL=1`, off by default).
pub(crate) fn residency_pool() -> bool {
    crate::asked_for!("VICTORY_RESIDENCY_POOL")
}

/// Whether focused submitting-thread optimisations are enabled
/// (`VICTORY_SUBMIT_FAST=1`, off by default): surgical `title_written_range`,
/// inline `declared_writes`, O(|written|) `Shadow::walk_ranged`, and unified
/// parallel `send::take`.
pub(crate) fn submit_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_FAST").is_some_and(|v| v == "1"))
}

/// Whether fine-grained submitting-thread sub-split logging is enabled
/// (`VICTORY_SUBMIT_SPLIT=1`, off by default).
pub(crate) fn submit_split_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMIT_SPLIT").is_some_and(|v| v == "1"))
}

/// (`VICTORY_HEAP_SWEEP_FAST=1`, default off) Enables incremental
/// `heap_buffer_pass` skip for unchanged mirrored slots, deferred
/// `HostList::take_coming` (so `HostList::close` never blocks a `list::thin`
/// worker waiting for the heap buffer sweep), cached `bake_targets` per
/// `OMSetRenderTargets`, and lock-free `pipeline::bound` fast path.
pub(crate) fn heap_sweep_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_SWEEP_FAST").is_some_and(|v| v == "1"))
}

/// (`VICTORY_LIST_REUSE_FAST=1`, default OFF) Enables dirty-bitmask fast paths
/// in `HostList::reset` and `HostList::close` (skipping untouched mutexes,
/// consolidating `Deferred` close checks, preserving scratch/upload Vec
/// capacities, bounding oversized hash tables, and deduplicating `HostList::keep`).
pub(crate) fn list_reuse_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_REUSE_FAST").is_some_and(|v| v == "1"))
}

/// Nanosecond sub-split counters when `VICTORY_SUBMIT_SPLIT=1`:
/// 0: card_dirty, 1: send::take, 2: card sync record+exec, 3: card check plan+record,
/// 4: refresh_front planning, 5: batch.fill total, 6: Step::Copy/Placed/Run/Host,
/// 7: promote_declared, 8: fast_prep clean checks (all threads), 9: fast_prep Shadow::update (all threads),
/// 10: fast_prep texture refresh (all threads), 11: pin_bop.
pub(crate) static CARD_SUB_SPLIT: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// Additional nanosecond sub-split counters when `VICTORY_SUBMIT_SPLIT=1`:
/// 0: count_kept_under_flights, 1: Step::Refresh (batch.add), 2: Step::GpuWrite (flush_one+writing),
/// 3: Step::Fill/Texture/Plane, 4: prelude_uploads+cast, 5: post-loop (last_flush/ask_once_end/heap_writes),
/// 6: Shadow::update_free writes_named (all threads), 7: Shadow::copy_stale walk+parts (all threads),
/// 8: Shadow::take copy_mapped (all threads), 9: Shadow::take word_runs_put+dirty (all threads).
pub(crate) static STEPS_SPLIT: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// A queue of its own that new memory is waited for with ([`mapped`]).
pub(super) struct Aside {
    pub(super) device: ID3D12Device,
    pub(super) queue: ID3D12CommandQueue,
    pub(super) list: ID3D12CommandList,
    pub(super) fence: ID3D12Fence,
    pub(super) progress: MappingProgress,
    pub(super) _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}

#[derive(Default)]
pub(super) struct MappingProgress {
    pub(super) submitted: u64,
    pub(super) completed: u64,
}

impl MappingProgress {
    /// A marker covers only requests registered before its copy is submitted.
    /// Retry a failed fence wait before reusing the same command list.
    pub(super) fn cover<E>(
        &mut self,
        ticket: u64,
        requested: &AtomicU64,
        submit: impl FnOnce(),
        mut wait: impl FnMut(u64) -> Result<(), E>,
    ) -> Result<bool, E> {
        if self.submitted > self.completed {
            wait(self.submitted)?;
            self.completed = self.submitted;
        }
        if ticket <= self.completed {
            return Ok(false);
        }
        let through = requested.load(Ordering::Acquire);
        submit();
        self.submitted = through;
        wait(through)?;
        self.completed = through;
        Ok(true)
    }
}

pub(super) struct MappingQueue {
    pub(super) requested: AtomicU64,
    pub(super) devices: Mutex<Vec<Aside>>,
}

impl MappingQueue {
    pub(super) const fn new() -> Self {
        Self { requested: AtomicU64::new(0), devices: Mutex::new(Vec::new()) }
    }

    pub(super) fn register(&self) -> u64 {
        self.requested.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub(super) fn wait(&self, device: &ID3D12Device, ticket: u64) -> windows::core::Result<bool> {
        let mut devices = self.devices.lock().unwrap_or_else(|e| e.into_inner());
        let a = match devices.iter_mut().find(|a| &a.device == device) {
            Some(a) => a,
            None => {
                devices.push(Aside::new(device)?);
                devices.last_mut().unwrap()
            }
        };
        // SAFETY: the queue is serialized. The list and both buffers live through
        // completion. A null event makes SetEventOnCompletion wait synchronously.
        unsafe {
            a.progress.cover(
                ticket,
                &self.requested,
                || a.queue.ExecuteCommandLists(&[Some(a.list.clone())]),
                |value| {
                    a.queue.Signal(&a.fence, value)?;
                    let mut done = a.fence.GetCompletedValue();
                    if done < value && residency_pool() {
                        for _ in 0..64 {
                            std::hint::spin_loop();
                            done = a.fence.GetCompletedValue();
                            if done >= value {
                                break;
                            }
                        }
                    }
                    if done < value {
                        a.fence.SetEventOnCompletion(value, HANDLE::default())?;
                        done = a.fence.GetCompletedValue();
                    }
                    if done == u64::MAX {
                        return Err(device.GetDeviceRemovedReason().err().unwrap_or_else(|| DXGI_ERROR_DEVICE_REMOVED.into()));
                    }
                    if done < value {
                        return Err(windows::Win32::Foundation::E_UNEXPECTED.into());
                    }
                    Ok(())
                },
            )
        }
    }
}

impl Aside {
    pub(super) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        // SAFETY: plain object creation; the objects the list names are kept.
        unsafe {
            let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close()?;
            Ok(Self {
                device: device.clone(),
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                progress: MappingProgress::default(),
                _keep: (allocator, [from, to]),
            })
        }
    }
}

/// Wait for a copy submitted after this allocation before a descriptor can
/// expose it. MakeResident alone returned early in runs n08 and n11. Already
/// registered requests on this device can share the completed copy.
#[track_caller]
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    mapped_from(device, "heap/texture", None, std::panic::Location::caller())
}

pub(super) fn mapped_from(device: &ID3D12Device, kind: &'static str, bytes: Option<u64>, caller: &'static std::panic::Location<'static>) -> windows::core::Result<()> {
    static QUEUE: MappingQueue = MappingQueue::new();
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let sample = mapping_sites::on();
    let ticket = QUEUE.register();
    let submitted = QUEUE.wait(device, ticket)?;
    let us = started.elapsed().as_micros() as u64;
    if sample {
        mapping_sites::sample(kind, caller, bytes, mapping_sites::Operation::Mapping(submitted), us);
    }
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    MAPPED[3].fetch_add(u64::from(submitted), Ordering::Relaxed);
    let n = MAPPED[0].fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms, {} GPU checkpoints",
            MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[3].load(Ordering::Relaxed)
        );
    }
    Ok(())
}

/// Successful waits, total and maximum microseconds, and native checkpoints.
pub(super) static MAPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// New memory (made with [`not_resident`]) is resident when this returns.
#[track_caller]
pub(crate) fn resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    resident_from(device, object, "heap/texture", None, std::panic::Location::caller())
}

pub(super) fn resident_from(device: &ID3D12Device, object: &impl Interface, kind: &'static str, bytes: Option<u64>, caller: &'static std::panic::Location<'static>) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let sample = mapping_sites::on();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    if sample {
        mapping_sites::sample(kind, caller, bytes, mapping_sites::Operation::Resident, us);
    }
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

/// Times, microseconds and the longest of [`resident`].
pub(super) static RESIDENT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether memory the card was given stays with it while there is room (on
/// by default; `VICTORY_KEEP_FREED=0`: it is given back as before). A shader
/// that reads past a view (a raw load through a typed, structured or
/// constant buffer view has no end on AMD: `indirect::tests::raw_loads_past_views`)
/// or through a slot that shows wrong data reads whatever lies there, and
/// nothing happens; where memory was given back it is a page fault, and the
/// device is lost. Both losses of 2026-11-25 were reads in memory given back
/// seconds before (a block of textures; a list's scratch and a window of
/// title memory). Kept are: empty blocks of textures ([`crate::pool`]) below
/// 85 % of the card's budget, windows of title memory and staging buffers
/// for five minutes with 12 GiB of the PC's memory free, and 1 GiB of
/// scratch chunks.
pub(crate) fn keep_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
/// With plenty of it five minutes ([`keep_freed`]), unless this process
/// is already near the PC's commit limit ([`near_commit_limit`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    let effective = match (avail_phys, crate::residency::headroom()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let keep = keep_freed() && !crate::residency::limited_host_ram() && !near_commit_limit();
    ram_idle_for(effective, keep)
}

/// Whether this process's private bytes have reached 70 % of the smaller
/// of the PC's RAM and its commit limit (RAM plus page files).
pub(crate) fn near_commit_limit() -> bool {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data filled in by the call.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return false;
    }
    private_near_limit(private_bytes(), m.ullTotalPhys, m.ullTotalPageFile)
}

pub(super) fn private_near_limit(private: u64, total_physical: u64, commit_limit: u64) -> bool {
    let room = match (total_physical, commit_limit) {
        (0, 0) => return false,
        (0, b) | (b, 0) => b,
        (a, b) => a.min(b),
    };
    private.saturating_mul(10) >= room.saturating_mul(7)
}

pub(super) fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Stage 1 host-RAM pool trimming driven by the unified [`crate::residency`]
/// state machine.
///
/// R27: retains 1-frame active working sets (`send::SPARE`, `SPARE` scratch
/// chunks, `list::IDLE`, `thin::BACKS`, `EXACT_POOL`, `LOOSE_SHARED_POOL`)
/// during `Yellow`/`Orange`/`Red` external-commit plateaus so steady-state
/// frames do not recreate ~91 D3D12 command lists + upload buffers every second,
/// draining to compact/zero caps only on true `emergency` (`<= 128 MiB` or OOM).
pub(crate) fn trim_host_pools(commit_tier: crate::residency::ResidencyTier, emergency: bool) {
    use crate::residency::ResidencyTier;
    let low = commit_tier >= ResidencyTier::Red || crate::residency::very_low_commit();
    budget::SPARE.trim(budget::limit());
    trim_spare_chunks_to(if emergency {
        0
    } else if low {
        96 << 20
    } else {
        128 << 20
    });
    SPARE_BATCH.trim(batch_limit());
    SPARE_INDIRECT.trim(batch_limit());
    crate::texback::trim_spare();
    send::trim_to(if emergency {
        0
    } else if low {
        128 << 20
    } else if residency_pool() {
        256 << 20
    } else {
        192 << 20
    });
    if emergency {
        card_steps::trim();
        crate::shadow::trim_snapshots();
        crate::shadow::loose_shared_trim();
        crate::shadow::exact_trim();
        trim_before_hash_pool();
        trim_upload_pool();
        budget::SLABS.trim_empty();
    } else if low {
        crate::shadow::loose_shared_trim_to(96 << 20);
    }
    crate::list::trim_idle(if emergency { 32 } else if low { 192 } else { 256 });
    crate::list::thin::trim_backs(if emergency { 32 } else if low { 192 } else { 256 });
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory, staging buffers,
/// host copies of textures the title fills).
/// `VICTORY_SWEEP=0` keeps everything, as before.
pub(super) fn async_sweep() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASYNC_SWEEP").is_some_and(|v| v == "1"))
}

pub(super) fn kick_async_sweep() {
    struct SweepSignal {
        pending: Mutex<bool>,
        cv: std::sync::Condvar,
    }
    static SIGNAL: OnceLock<std::sync::Arc<SweepSignal>> = OnceLock::new();
    let sig = SIGNAL.get_or_init(|| {
        let sig = std::sync::Arc::new(SweepSignal {
            pending: Mutex::new(false),
            cv: std::sync::Condvar::new(),
        });
        let w = sig.clone();
        let _ = std::thread::Builder::new().name("victory-sweep".into()).spawn(move || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
            loop {
                {
                    let mut p = w.pending.lock().unwrap_or_else(|e| e.into_inner());
                    while !*p {
                        p = w.cv.wait(p).unwrap_or_else(|e| e.into_inner());
                    }
                    *p = false;
                }
                #[cfg(feature = "diagnostics")]
                crate::book::check();
                let vram = host().and_then(|h| h.video_memory());
                let _ = crate::residency::tick(vram);
            }
        });
        sig
    });
    let mut p = sig.pending.lock().unwrap_or_else(|e| e.into_inner());
    *p = true;
    drop(p);
    sig.cv.notify_one();
}

pub(super) fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    if async_sweep() {
        kick_async_sweep();
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    let vram = host().and_then(|h| h.video_memory());
    let _ = crate::residency::tick(vram);
}

/// (`VICTORY_THIN_FAST=1`, default off) Combined CPU fast paths for recording
/// (`post_loop` buffer SRV readiness + coalesced UAV refresh/gpu_write +
/// lock-free `mirror_after` fast-exit) and submit (`flush_all` 64-span chunked
/// `JOURNAL.read()` batching).
#[inline]
pub(crate) fn thin_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_FAST").is_some_and(|v| v == "1"))
}

/// (`VICTORY_RELAY_WAKE_EARLY=1`, default off) In `relay_land`, executes
/// guest-visible read-backs + `Late::Write` + `Late::Signal` and wakes
/// `victory-submit` (`crate::queue::line_moved()`) BEFORE host-only
/// `card_done()` / `release_tables()` cleanup; in `late_helping`, releases
/// held queues before `land()`; and trims `Ask::Value` poll timeout in
/// `Lane::serve`.
#[inline]
pub(crate) fn relay_wake_early() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_WAKE_EARLY").is_some_and(|v| v == "1"))
}

/// (`VICTORY_THIN_PRIO=1`, default off) Prioritizes already-submitted
/// `list::thin` recordings to the front of `READY` so `victory-submit` does
/// not stall behind future-frame recordings.
#[inline]
pub(crate) fn thin_prio() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN_PRIO").is_some_and(|v| v == "1"))
}

/// The PC's commit in bytes: the limit (memory plus page files as they
/// are now) and what is left of it.
pub(super) fn system_commit() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullTotalPageFile, m.ullAvailPageFile)
}

/// Logs the PC commit breakdown (ours private + page-pool sections vs rest of
/// system) and warns at most once per minute while `< 1.5 GiB` commit remains.
pub(crate) fn commit_line(private: u64) {
    let mb = |b: u64| b >> 20;
    let (limit, left) = system_commit();
    let committed = limit.saturating_sub(left);
    let pool = [0, 1].map(|i| TITLE_PAGES[i].load(Ordering::Relaxed));
    let ours = private.saturating_add(pool[1]);
    tracing::info!(
        "commit: the PC has {} of {} MB committed ({} MB left); ours {} MB ({} MB private and {} MB of the title's page pool, \
         {} MB of sections made); everything else {} MB",
        mb(committed),
        mb(limit),
        mb(left),
        mb(ours),
        mb(private),
        mb(pool[1]),
        mb(pool[0]),
        mb(committed.saturating_sub(ours)),
    );
    const LOW: u64 = 1536 << 20;
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if left < LOW && SAID.fetch_add(1, Ordering::Relaxed).is_multiple_of(12) {
        tracing::warn!(
            "commit: only {} MB left to commit on this PC (limit {} MB, of it {} MB ours, {} MB everything else): \
             allocations may start to fail. Close other programs or give Windows a bigger page file",
            mb(left),
            mb(limit),
            mb(ours),
            mb(committed.saturating_sub(ours)),
        );
    } else if left >= LOW {
        SAID.store(0, Ordering::Relaxed);
    }
}

/// The process's private bytes (commit charged to this process).
pub(super) fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// Optional local VRAM budget ceiling in bytes (`VICTORY_VRAM_BUDGET_MB`,
/// default `8192` MiB = 8 GiB; `"0"` or `"off"` restores uncapped DXGI budget).
/// Enforces an intentional 8 GiB VRAM target across texture eviction, pool
/// heap reclamation, card buffer limits, and BAR window budgets.
pub(crate) fn vram_budget_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        const DEFAULT_MB: u64 = 8192;
        const MIN_MB: u64 = 1024;
        let parsed = match std::env::var("VICTORY_VRAM_BUDGET_MB") {
            Ok(raw) => {
                let s = raw.trim();
                if s == "0" || s.eq_ignore_ascii_case("off") {
                    None
                } else {
                    s.parse::<u64>().ok().map(|mb| mb.max(MIN_MB) << 20).or(Some(DEFAULT_MB << 20))
                }
            }
            Err(_) => Some(DEFAULT_MB << 20),
        };
        tracing::info!(
            vram_budget_cap_mb = parsed.map(|b| b >> 20),
            "local VRAM budget ceiling (VICTORY_VRAM_BUDGET_MB)"
        );
        parsed
    })
}

/// Applies an optional local VRAM ceiling to the DXGI-reported budget.
pub(crate) fn effective_local_budget(raw_budget: u64, cap: Option<u64>) -> u64 {
    match cap {
        Some(limit) if limit > 0 => raw_budget.min(limit),
        _ => raw_budget,
    }
}
impl Host {

    /// The card's memory as the system accounts it to this process, in
    /// bytes: the effective budget (clamped by [`vram_budget_cap`]) and the
    /// use of the card's own memory, then of the PC's memory shared with the
    /// card (where the system moves what does not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let [own, shared] = self.sample_video_memory();
        let (own, shared) = (own?, shared?);
        let budget = effective_local_budget(own.Budget, vram_budget_cap());
        Some([budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Sample the local and non-local segments independently for the panel.
    pub(super) fn sample_video_memory(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
        let groups = self.query_video_memory_groups();
        let [Some(own), Some(shared)] = groups else { return groups };
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] =
            [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        groups
    }

    pub(super) fn query_video_memory_groups(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
        [DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL].map(|segment| {
            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
            // SAFETY: DXGI writes the result to the live structure.
            unsafe { self.adapter.as_ref()?.QueryVideoMemoryInfo(0, segment, &mut info) }.ok()?;
            Some(info)
        })
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let [own, shared] = self.query_video_memory_groups();
        let (own, shared) = (own?, shared?);
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }
}
