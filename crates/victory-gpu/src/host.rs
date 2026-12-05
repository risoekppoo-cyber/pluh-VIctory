//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WAIT_OBJECT_0, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

use crate::memory::BuilderMemoryUse;

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// The card's part of the caption when `VICTORY_CAPTION_STATS=1`
    /// ([`caption::card`]); `None` without an adapter or with the switch off.
    card: Option<String>,
    /// 1-descriptor shader-visible fallback heaps bound when a command list
    /// omits a view or sampler heap while using directly-indexed root signatures.
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
    /// Immutable copy source shared by lists clearing fresh texture memory.
    texture_zeros: Mutex<Option<(u64, ID3D12Resource)>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<std::collections::VecDeque<(u64, Retired)>> = Mutex::new(std::collections::VecDeque::new());
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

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

fn vram_idle_for(video_memory: Option<[u64; 4]>, keep: bool) -> u64 {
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
fn wait_resident() -> bool {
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
pub(super) static CARD_SUB_SPLIT: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];

/// Additional nanosecond sub-split counters when `VICTORY_SUBMIT_SPLIT=1`:
/// 0: count_kept_under_flights, 1: Step::Refresh (batch.add), 2: Step::GpuWrite (flush_one+writing),
/// 3: Step::Fill/Texture/Plane, 4: prelude_uploads+cast, 5: post-loop (last_flush/ask_once_end/heap_writes),
/// 6: Shadow::update_free writes_named (all threads), 7: Shadow::copy_stale walk+parts (all threads),
/// 8: Shadow::take copy_mapped (all threads), 9: Shadow::take word_runs_put+dirty (all threads).
pub(crate) static STEPS_SPLIT: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// A queue of its own that new memory is waited for with ([`mapped`]).
struct Aside {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    progress: MappingProgress,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}

#[derive(Default)]
struct MappingProgress {
    submitted: u64,
    completed: u64,
}

impl MappingProgress {
    /// A marker covers only requests registered before its copy is submitted.
    /// Retry a failed fence wait before reusing the same command list.
    fn cover<E>(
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

struct MappingQueue {
    requested: AtomicU64,
    devices: Mutex<Vec<Aside>>,
}

impl MappingQueue {
    const fn new() -> Self {
        Self { requested: AtomicU64::new(0), devices: Mutex::new(Vec::new()) }
    }

    fn register(&self) -> u64 {
        self.requested.fetch_add(1, Ordering::AcqRel) + 1
    }

    fn wait(&self, device: &ID3D12Device, ticket: u64) -> windows::core::Result<bool> {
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
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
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

mod mapping_sites;

fn mapped_from(device: &ID3D12Device, kind: &'static str, bytes: Option<u64>, caller: &'static std::panic::Location<'static>) -> windows::core::Result<()> {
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
static MAPPED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// New memory (made with [`not_resident`]) is resident when this returns.
#[track_caller]
pub(crate) fn resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    resident_from(device, object, "heap/texture", None, std::panic::Location::caller())
}

fn resident_from(device: &ID3D12Device, object: &impl Interface, kind: &'static str, bytes: Option<u64>, caller: &'static std::panic::Location<'static>) -> windows::core::Result<()> {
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
static RESIDENT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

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

fn private_near_limit(private: u64, total_physical: u64, commit_limit: u64) -> bool {
    let room = match (total_physical, commit_limit) {
        (0, 0) => return false,
        (0, b) | (b, 0) => b,
        (a, b) => a.min(b),
    };
    private.saturating_mul(10) >= room.saturating_mul(7)
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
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
fn async_sweep() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASYNC_SWEEP").is_some_and(|v| v == "1"))
}

fn kick_async_sweep() {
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

fn sweep() {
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

/// (`VICTORY_SWAP_BUFFERS=N`, default 2, clamped 2..=4) DXGI flip-discard
/// swap-chain back-buffer count.
#[inline]
fn swap_buffers() -> u32 {
    static N: OnceLock<u32> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_SWAP_BUFFERS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .map_or(BUFFERS, |n| n.clamp(2, 4))
    })
}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// The submission number at which an object retired with `started` submissions
/// begun and `queued` the title made and the host has not begun may be reused:
/// the last of those, [`bury_lag`] submissions later. Pure, so a test can pin
/// both sides of the boundary without a card ([`quarantine_met`]).
pub(crate) fn quarantine_at(started: u64, queued: u64, lag: u64) -> u64 {
    started + queued + lag
}

/// The submission number at which an object retired now may be reused safely,
/// accounting for queued submissions and [`bury_lag`].
pub(crate) fn quarantine_until() -> u64 {
    quarantine_at(STARTED.load(Ordering::Acquire), crate::queue::queued(), bury_lag())
}

/// The newest submission the host has seen finish ([`FINISHED`]): the
/// completion observation every reuse waits for.
pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// Whether the GPU has completed submissions through `until` (returned by
/// [`quarantine_until`]).
pub(crate) fn quarantine_ready(until: u64) -> bool {
    quarantine_met(finished(), until)
}

/// Whether a completion observation of `finished` covers `until`, the
/// submission [`quarantine_at`] named: inclusive, so an object is reusable
/// once the last submission that could still name it has finished, and not one
/// submission earlier. Pure, for the test that pins the boundary.
pub(crate) fn quarantine_met(finished: u64, until: u64) -> bool {
    finished >= until
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    // (Those the title made and the host has not begun get the next numbers.)
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((started, Retired::Any(Box::new(object))));
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    let queued = crate::queue::queued();
    let started = STARTED.load(Ordering::Acquire) + queued;
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push_back((started, Retired::Resource(object)));
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset, about two frames: the device losses of the night of 2026-11-25
/// were page faults in memory nothing of ours named any more, at no command
/// in particular. Objects let go while nothing runs wait as well: lists
/// recorded and not yet sent may name them. `VICTORY_BURY_LAG=0`: not.
fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        let default = if crate::residency::limited_host_ram() { 16 } else { 64 };
        std::env::var("VICTORY_BURY_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    })
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]). The
/// numbers come in order, but for threads that overtake each other: one of
/// those is dropped a little later than it could be.
fn bury(finished: u64) {
    let finished = finished.saturating_sub(bury_lag());
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
        if n == 0 {
            return;
        }
        retired.drain(..n).collect()
    };
    drop(done);
}

#[cfg(test)]
pub(crate) fn bury_all_for_test() {
    bury(u64::MAX);
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    crate::aftermath::wait_for_crash_dump();
    if !(trail_on() || dred_any()) || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
    if dred_any() {
        let data = host().map(|h| h.removal_data(&[])).unwrap_or_default();
        tracing::error!("device-removed data{}", if data.is_empty() { "; none" } else { &data });
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
/// (`VICTORY_SUBMIT_SPLIT=1`) GPU idle bubble breakdown:
/// `[0] stretches`, `[1] max_stretch_us`, `[2] first_after_present_us`, `[3] first_after_present_count`.
static CARD_CLOCK_SPLIT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
static CARD_AFTER_PRESENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        unsafe {
            if clock.fence.SetEventOnCompletion(target, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The title's page pool (the runtime's sections of physical pages): the
/// bytes of the sections made, and the bytes of their pages committed so
/// far. A section's commit is charged to the PC, not to "private".
pub static TITLE_PAGES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The PC's commit in bytes: the limit (memory plus page files as they
/// are now) and what is left of it.
fn system_commit() -> (u64, u64) {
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
fn private_bytes() -> u64 {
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

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
            if dred_light() && !text.contains("breadcrumbs") {
                text.push_str(&host.removal_data(&[]));
            }
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// The host GPU if it is made already.
#[cfg(feature = "diagnostics")]
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => {
            crate::upload::keep_room();
            Some(host)
        }
        Err(e) => {
            #[cfg(test)]
            if std::env::var_os("VICTORY_TEST_NEED_HOST").is_some_and(|v| v == "1") {
                panic!("VICTORY_TEST_NEED_HOST=1: no host D3D12 device ({e})");
            }
            tracing::warn!(error = %e, "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

fn create() -> windows::core::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!("crash tracing asked for and not there: no device-removed data settings");
            }
        }
        // Opt-in NVIDIA Nsight Aftermath must arm strictly BEFORE D3D12CreateDevice.
        crate::aftermath::enable_before_device();
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter()?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            device = Some(victory_shader::emit::host::create_preferred_device()?);
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device.ok_or_else(windows::core::Error::empty)?;
        require_direct_heaps(&device);
        // Opt-in NVIDIA Nsight Aftermath DX12 init immediately after device creation.
        crate::aftermath::init_dx12(&device);
        crate::pipeline::static_samplers::init(&device);
        // Before anything is made with it (`VICTORY_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            let amd = crate::indirect::amd(&device);
            victory_shader::emit::set_host_rdna(amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
        }
        // Every translated shader is SM 6.6: below it each pipeline is refused (E_INVALIDARG).
        match crate::streamline::device_shader_model(&device) {
            Some(sm) if sm >= crate::streamline::SHADER_MODEL_NEEDED => {
                let runtime = crate::streamline::d3d12_core_path().map(|p| p.display().to_string());
                tracing::info!(model = %format!("{}.{}", sm.0, sm.1), ?runtime, "host shader model");
            }
            sm => tracing::error!(
                model = %sm.map_or("unknown".to_owned(), |sm| format!("{}.{}", sm.0, sm.1)),
                "host shader model below 6.6: no translated shader can run here. On Windows 10, \
                 put Microsoft's newer Direct3D 12 runtime (D3D12Core.dll of the D3D12 Agility SDK) \
                 into a D3D12 folder beside victory.exe; otherwise update the graphics driver"
            ),
        }
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        // Streamline is given the device (DLSS, `VICTORY_DLSS`); for frame
        // generation (`VICTORY_FRAMEGEN`) the direct queue is made through
        // its device proxy.
        let queue: ID3D12CommandQueue = match crate::streamline::device_made(&device) {
            Some(queue) => queue,
            None => device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?,
        };
        name(&queue, || "QUEUE_DIRECT_0".to_owned());
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        let card = caption::card(caption::on(), adapter.as_ref());
        if let Some(desc) = adapter.as_ref().and_then(|a| a.GetDesc1().ok()) {
            let name = String::from_utf16_lossy(&desc.Description);
            tracing::info!(
                adapter = name.trim_end_matches('\0'),
                vendor = format_args!("{:#06x}", desc.VendorId),
                device = format_args!("{:#06x}", desc.DeviceId),
                vram_mb = desc.DedicatedVideoMemory >> 20,
                "host D3D12 adapter"
            );
        }
        tracing::info!("host D3D12 device ready");
        crate::upload::reserve_early();
        Ok(Host {
            device,
            queue,
            fence,
            submitted: Mutex::new(0),
            event,
            messages,
            presenter: Mutex::new(None),
            adapter,
            card,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
            texture_zeros: Mutex::new(None),
        })
    }
}

impl Host {
    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        let adapter = self.adapter.as_ref();
        // SAFETY: a plain query.
        adapter.map_or(0, |a| unsafe { a.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0))
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    mod mapping {
        use super::super::{MappingProgress, MappingQueue, host, not_resident, resident};
        use std::sync::atomic::{AtomicU64, Ordering};
        use windows::Win32::Graphics::Direct3D12::*;

        #[test]
        fn an_allocation_registered_during_submission_needs_a_later_checkpoint() {
            let requests = AtomicU64::new(2);
            let mut first_device = MappingProgress::default();
            let mut second_device = MappingProgress::default();
            let mut waits = Vec::new();
            let mut record_wait = |value| {
                waits.push(value);
                Ok::<_, ()>(())
            };
            let register_late = || {
                requests.fetch_add(1, Ordering::AcqRel);
            };
            assert!(first_device.cover(1, &requests, register_late, &mut record_wait).unwrap());
            assert_eq!(first_device.cover(2, &requests, || panic!(), |_| Err(())), Ok(false));
            assert!(first_device.cover(3, &requests, || {}, &mut record_wait).unwrap());
            assert!(second_device.cover(2, &requests, || {}, &mut record_wait).unwrap());
            assert_eq!(waits, [2, 3, 3]);
        }

        #[test]
        fn failed_mapping_wait_cannot_publish_memory_or_resubmit_the_list_early() {
            let requests = AtomicU64::new(1);
            let mut progress = MappingProgress::default();
            assert_eq!(progress.cover(1, &requests, || {}, |_| Err("first")), Err("first"));
            requests.store(2, Ordering::Release);
            let failed_retry = progress.cover(2, &requests, || panic!(), |v| {
                assert_eq!(v, 1);
                Err("retry")
            });
            assert_eq!(failed_retry, Err("retry"));
            assert_eq!(progress.completed, 0);
            let mut waits = Vec::new();
            let record_wait = |value| {
                waits.push(value);
                Ok::<_, ()>(())
            };
            assert!(progress.cover(2, &requests, || {}, record_wait).unwrap());
            assert_eq!(waits, [1, 2]);
            assert_eq!(progress.cover(1, &requests, || panic!(), |_| Err(())), Ok(false));
        }

        #[test]
        fn eight_ready_device_heaps_share_one_completed_native_copy() {
            let Some(host) = host() else { return };
            let device = &host.device;
            let queue = MappingQueue::new();
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: 65536,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | not_resident(),
                ..Default::default()
            };
            let mut heaps = Vec::new();
            let mut tickets = Vec::new();
            for _ in 0..8 {
                let mut heap: Option<ID3D12Heap> = None;
                // SAFETY: the driver creates a real 64 KiB heap. Keep it through the fence.
                unsafe { device.CreateHeap(&desc, &mut heap) }.unwrap();
                let heap = heap.unwrap();
                resident(device, &heap).unwrap();
                tickets.push(queue.register());
                heaps.push(heap);
            }
            let queue = &queue;
            let checkpoints = std::thread::scope(|scope| {
                let workers: Vec<_> = tickets.into_iter()
                    .map(|ticket| scope.spawn(move || queue.wait(device, ticket).unwrap()))
                    .collect();
                workers.into_iter().map(|w| usize::from(w.join().unwrap())).sum::<usize>()
            });
            assert_eq!(checkpoints, 1);
            assert!(queue.wait(device, queue.register()).unwrap());
            // SAFETY: fence completion and device status are plain queries.
            unsafe {
                assert_eq!(queue.devices.lock().unwrap()[0].fence.GetCompletedValue(), 9);
                device.GetDeviceRemovedReason().unwrap();
            }
            drop(heaps);
        }
    }

    #[test]
    fn texture_clears_share_an_immutable_source_across_lists() {
        use super::*;
        let Some(host) = host() else {
            assert!(std::env::var_os("VICTORY_TEST_NEED_HOST").is_none());
            return;
        };
        let first = host.texture_zero_source(65536).unwrap();
        let second = host.texture_zero_source(4096).unwrap();
        assert_eq!(first.as_raw(), second.as_raw());
        let larger = host.texture_zero_source(131073).unwrap();
        let readback = host.read_back_buffer(512).unwrap();
        let mut data = std::ptr::null_mut();
        // SAFETY: the readback resource has 512 bytes and has not been submitted yet.
        unsafe {
            readback.Map(0, None, Some(&mut data)).unwrap();
            data.write_bytes(0xa5, 512);
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 512 }));
        }
        let lists = [host.new_list().unwrap(), host.new_list().unwrap()];
        for (i, (list, source)) in lists.iter().zip([first, larger]).enumerate() {
            list.keep(&source);
            // SAFETY: source and destination ranges fit their buffers.
            unsafe { list.list.CopyBufferRegion(&readback, i as u64 * 256, &source, 32768, 256) };
            list.close();
        }
        host.execute(&[&lists[0], &lists[1]]);
        // SAFETY: both copies have finished, and the read covers the mapped resource.
        unsafe {
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 512 }), Some(&mut data)).unwrap();
            let cleared = std::slice::from_raw_parts(data.cast::<u8>(), 512).iter().all(|&b| b == 0);
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            assert!(cleared);
        }
    }

    #[test]
    fn card_sync_keeps_distinct_zero_sources_until_the_plan_drops() {
        use super::*;
        let Some(host) = host() else {
            assert!(std::env::var_os("VICTORY_TEST_NEED_HOST").is_none());
            return;
        };
        // These sizes go past the texture cache so it can't keep either alive.
        let first = host.texture_zero_source((4 << 20) + 1).unwrap();
        let second = host.texture_zero_source((4 << 20) + 2).unwrap();
        let (first_ptr, second_ptr) = (first.as_raw(), second.as_raw());
        let mut kept = CardZeroSources::default();
        kept.remember(first.clone(), true);
        kept.remember(second, true);
        kept.remember(first, true);
        assert_eq!(kept.last.as_ref().unwrap().as_raw(), second_ptr);
        assert_eq!(kept.earlier.len(), 1);
        assert_eq!(kept.earlier[0].as_raw(), first_ptr);
    }

    #[test]
    fn sparse_texture_reads_skip_reserved_spans_and_recover_partial_reads() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const PAGE: usize = 4096;
        const SIZE: usize = 8 << 20;
        // SAFETY: this test owns the reservation and both end regions until the final release.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let last = base.add(SIZE - PAGE);
            assert_eq!(VirtualAlloc(base.cast(), PAGE * 2, MEM_COMMIT, PAGE_READWRITE), base.cast());
            assert_eq!(VirtualAlloc(last.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE), last.cast());
            base.write_bytes(0x31, PAGE * 2);
            last.write_bytes(0x72, PAGE);
            let start = base as usize + 7;
            let mut bytes = vec![0xff; SIZE - 14];
            let mut calls = 0;
            let got = super::read_sparse_into(start, &mut bytes, |at, dest| {
                calls += 1;
                if at == start && dest.len() > PAGE || at == base as usize + PAGE {
                    // A short/failed read is allowed to overwrite part of its destination.
                    dest[0] = 0xee;
                    false
                } else {
                    super::read_into(at as *const u8, dest)
                }
            });
            assert_eq!(got, 2 * (PAGE - 7));
            assert_eq!(calls, 4);
            assert!(bytes[..PAGE - 7].iter().all(|&v| v == 0x31));
            assert!(bytes[PAGE - 7..SIZE - PAGE - 7].iter().all(|&v| v == 0));
            assert!(bytes[SIZE - PAGE - 7..].iter().all(|&v| v == 0x72));
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    mod builder_memory {
        use super::super::Deferred;
        use crate::memory::BuilderMemoryUse::{Back, Write};

        const A: u64 = 0x1_0001_0000;
        const B: u64 = 0x3_0001_0000;

        #[test]
        fn admits_writes_eight_gib_apart() {
            let mut recording = Deferred::default();
            assert!(recording.first_builder_memory_use(Write(A)));
            assert!(
                recording.first_builder_memory_use(Write(B)),
                "write at {B:#x} after {A:#x}"
            );
        }

        #[test]
        fn admits_copy_backs_eight_gib_apart() {
            let mut recording = Deferred::default();
            assert!(recording.first_builder_memory_use(Back(A)));
            assert!(
                recording.first_builder_memory_use(Back(B)),
                "copy-back at {B:#x} after {A:#x}"
            );
        }

        #[test]
        fn deduplicates_exact_repeats_per_operation() {
            let mut recording = Deferred::default();
            assert!(recording.first_builder_memory_use(Write(A)));
            assert!(recording.first_builder_memory_use(Back(A)));
            assert!(!recording.first_builder_memory_use(Write(A)));
            assert!(!recording.first_builder_memory_use(Back(A)));
        }

        #[test]
        fn keeps_byte_offsets_within_a_dword() {
            let mut recording = Deferred::default();
            for at in A..A + 4 {
                let write = recording.first_builder_memory_use(Write(at));
                let back = recording.first_builder_memory_use(Back(at));
                assert_eq!((write, back), (true, true), "write and copy-back at {at:#x}");
            }
        }

        #[test]
        fn scopes_uses_to_each_recording_and_reset() {
            let mut first = Deferred::default();
            let mut second = Deferred::default();
            for key in [Write(A), Back(A)] {
                assert!(first.first_builder_memory_use(key));
                assert!(second.first_builder_memory_use(key));
            }
            // HostList::reset replaces its Deferred after the list finishes.
            first = Deferred::default();
            for key in [Write(A), Back(A)] {
                assert!(first.first_builder_memory_use(key));
                assert!(!second.first_builder_memory_use(key));
            }
        }
    }

    /// A list of ours is found by its name, with the debug layer's note or not.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_list_is_found_by_the_number_in_its_name() {
        assert_eq!(super::list_number("victory host list 7"), Some(7));
        assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
        assert_eq!(super::list_number("victory host list 7x"), None);
        assert_eq!(super::list_number("victory host list 7 x"), None);
        assert_eq!(super::list_number("another list 7"), None);
        assert_eq!(super::list_number(""), None);
    }

    /// What a shader can read through a table constant buffer's view is the
    /// same at every declared size: the view is cut at 64 KiB whatever it is
    /// made from, and every byte of the title's buffer the view shows is
    /// copied (the rest of a short view's last 256 is scratch, as before).
    #[test]
    fn a_table_constant_buffer_copies_what_its_view_shows_and_no_more() {
        use crate::descriptor::host::constant_bytes;
        use crate::draw::table_constants_len;
        for size in [0u32, 1, 200, 256, 4000, 65_280, 65_281, 65_535, 65_536, 65_537, 1 << 20, 1_306_368, u32::MAX] {
            let len = table_constants_len(size);
            assert!(len <= 65_536, "{size} bytes declared: {len} copied");
            assert_eq!(constant_bytes(len), constant_bytes(size), "{size} bytes declared: the view");
            assert_eq!(len, size.min(constant_bytes(size)), "{size} bytes declared: what the view shows of them");
        }
    }

    /// A table constant buffer of 1 MiB, made as a draw makes it: 64 KiB of
    /// scratch are reserved and 64 KiB copied, not the declared size, and the
    /// bytes the view shows reach the scratch.
    #[test]
    fn a_table_constant_buffer_is_copied_at_most_64_kib() {
        use crate::draw::table_constant_scratch;
        let draw = include_str!("draw.rs");
        let arm = draw.split("Some(View::Constant(address, size)) => {").nth(1).expect("the draw's constant view arm");
        let arm = &arm[..arm.find("Some(view) =>").expect("the arm's end")];
        assert!(arm.contains("table_constant_scratch(list, host, index, address, size, slot)"), "the draw bypasses the function");
        assert_eq!(draw.matches("defer_constants(").count(), 1, "a constant copy deferred outside the function");
        assert_eq!(draw.matches(".scratch_held(").count(), 1, "constant scratch reserved outside the function");
        let Some((host, heap)) = constant_rig("a_table_constant_buffer_is_copied_at_most_64_kib") else {
            return;
        };
        const SIZE: usize = 1 << 20;
        let mut src: Vec<u8> = (0..SIZE).map(|i| (i ^ (i >> 8)) as u8).collect();
        for (k, b) in src[65_520..65_536].iter_mut().enumerate() {
            *b = 0xa0 + k as u8;
        }
        let list = host.new_list().unwrap();
        let (to, len) = table_constant_scratch(&list, &heap, 0, src.as_ptr() as u64, SIZE as u32, (0, 0))
            .expect("the table slot is made");
        assert_eq!(len, 65_536, "the length asked for");
        let filled: Vec<usize> = list
            .deferred()
            .copies
            .iter()
            .filter_map(|step| match step {
                &super::Step::Fill(dst, _, len, _, _) if dst == to as usize => Some(len),
                _ => None,
            })
            .collect();
        assert_eq!(filled, [65_536], "the copies deferred");
        let (_, next) = list.scratch(256).unwrap();
        assert_eq!(next as usize - to as usize, 65_536, "the scratch reserved");
        list.close();
        host.execute(&[&list]);
        // SAFETY: the scratch piece, written by the submission's fill; the
        // list holds it until it is reset.
        let copied = unsafe { std::slice::from_raw_parts(to, len as usize) };
        assert_eq!(copied, &src[..65_536], "the bytes the view shows");
    }

    /// The host and a host heap of two slots for a table constant fixture,
    /// or `None` with a loud line (no host GPU or device here).
    fn constant_rig(test: &str) -> Option<(&'static super::Host, crate::descriptor::host::HostHeap)> {
        let Some(host) = super::host() else {
            eprintln!("SKIPPED {test}: no host GPU (run with VICTORY_WARP=1 VICTORY_D3D12_WARP=1)");
            return None;
        };
        let Some(heap) = crate::descriptor::host::HostHeap::new(false, 2) else {
            eprintln!("SKIPPED {test}: no host descriptor heap");
            return None;
        };
        Some((host, heap))
    }

    /// With `VICTORY_FILL_TITLE=1`, a fill of title memory goes on without
    /// waiting for flights only if it is small (64 KiB at most).
    #[test]
    fn a_large_table_constant_buffer_waits_for_a_write_to_what_it_copies() {
        use crate::draw::table_constant_scratch;
        let Some((host, heap)) = constant_rig("a_large_table_constant_buffer_waits_for_a_write_to_what_it_copies") else {
            return;
        };
        let src = vec![0x5au8; 1 << 20];
        let at = src.as_ptr() as usize;
        let written = [(at, at + 4096)];
        let blocked = |declared: u32, on: bool| {
            let list = host.new_list().unwrap();
            table_constant_scratch(&list, &heap, 0, at as u64, declared, (0, 0)).expect("the table slot is made");
            super::FILL_TITLE_HERE.set(Some(on));
            let blocked = super::blocked_by(&written, &[&list], false);
            super::FILL_TITLE_HERE.set(None);
            list.close();
            blocked
        };
        assert_eq!(blocked(1 << 20, false), Some(super::WHY_READ), "1 MiB declared, VICTORY_FILL_TITLE off");
        assert_eq!(blocked(4096, true), None, "4 KiB declared, VICTORY_FILL_TITLE=1: goes on");
        assert_eq!(blocked(1 << 20, true), Some(super::WHY_READ), "1 MiB declared, VICTORY_FILL_TITLE=1: waits");
    }

    /// What is there of a range some of whose pages are not: those bytes,
    /// counted, and zeros for the rest, whatever the buffer held.
    #[test]
    fn what_is_there_is_read_and_the_rest_is_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 0x8_0000;
        // SAFETY: a reservation of ours; only committed pages are written.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
            for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
                assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.add(from).write_bytes(0x5a, len);
            }
            // From an address inside a page, as textures are packed.
            let mut out = vec![0x77u8; SIZE - 0x300];
            assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
            for (i, &b) in out.iter().enumerate() {
                let from = i + 0x300;
                let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
                assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
            }
            // All there: one read.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
            assert!(out.iter().all(|&b| b == 0x5a));
            // Nothing there.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
            assert!(out.iter().all(|&b| b == 0));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    /// placeholders to the host: their bytes are read from their pages,
    /// beside memory read as before and memory that is not there (zeros),
    /// and they count as committed.
    #[test]
    fn views_in_the_books_alone_are_read_from_their_pages() {
        use crate::watch::test_books::{IN_BOOKS, books};
        use windows_sys::Win32::System::Memory::*;
        const K: usize = 64 << 10;
        books();
        let (pages, more) = (vec![0x22u8; K], vec![0x33u8; K]);
        // SAFETY: a reservation of ours, of which the first block is
        // committed and written; the second and the fourth are views in the
        // books, the third is not there.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 4 * K, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            assert!(!VirtualAlloc(at.cast(), K, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(0x11, K);
            let views = [(at as usize + K, K, pages.as_ptr() as usize), (at as usize + 3 * K, K, more.as_ptr() as usize)];
            IN_BOOKS.lock().unwrap().extend(views);
            let expected = |from: usize| match from / K {
                0 => 0x11,
                1 => 0x22,
                3 => 0x33,
                _ => 0,
            };
            let mut out = vec![0xeeu8; 2 * K - 0x300];
            assert!(super::read_into(at.add(0x300), &mut out));
            assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i + 0x300)));
            let mut out = vec![0xeeu8; 4 * K];
            assert!(!super::read_into(at, &mut out));
            let mut out = vec![0xeeu8; 4 * K - 54];
            super::copy_mapped(out.as_mut_ptr(), at.add(27), 4 * K - 54, false);
            for (i, &b) in out.iter().enumerate() {
                assert_eq!(b, expected(i + 27), "byte {:#x}", i + 27);
            }
            let mut out = vec![0xeeu8; 4 * K];
            assert_eq!(super::read_there(at, &mut out), 3 * K);
            assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i)));
            assert!(crate::texture::committed(at, 2 * K));
            assert!(crate::texture::committed(at.add(K + 5), K - 5));
            assert!(!crate::texture::committed(at, 3 * K));
            assert!(crate::texture::committed(at.add(3 * K), K));
            IN_BOOKS.lock().unwrap().retain(|view| !views.contains(view));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Zeros for a title destination that went meanwhile are no fault.
    #[test]
    fn zeros_where_nothing_is_are_lost() {
        use windows_sys::Win32::System::Memory::*;
        // SAFETY: a reservation of ours, its first page committed.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(7, 4096);
            super::zero(at, 4096);
            assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
            super::zero(at.add(4096), 4096);
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn another_worker_cannot_retarget_a_pending_clear() {
        let Some(host) = host() else {
            eprintln!("no D3D12 device; pending output clear test skipped");
            return;
        };
        let make = |format, flags, state| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: flags,
                ..Default::default()
            };
            let mut texture = None;
            // SAFETY: a valid texture description and a live output pointer.
            unsafe {
                host.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut texture,
                )
            }
            .unwrap();
            texture.unwrap()
        };
        let color = || {
            make(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
            )
        };
        let depth = || {
            make(
                DXGI_FORMAT_D32_FLOAT,
                D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                D3D12_RESOURCE_STATE_DEPTH_WRITE,
            )
        };
        let [first_color, second_color] = [color(), color()];
        let [first_depth, second_depth] = [depth(), depth()];
        let list = host.new_list().unwrap();
        for (color, depth) in [(&first_color, &first_depth), (&second_color, &second_depth)] {
            host.output_views(|views| {
                let rtv = views.rtv(Some(color), None);
                let dsv = views.dsv(depth, None);
                // SAFETY: the list is open and the textures are in their clear states.
                unsafe {
                    list.list.ClearRenderTargetView(rtv, &[0.0; 4], None);
                    list.list
                        .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0, 0, None);
                }
            });
        }
        host.output_views(|views| {
            let rtv = views.rtv(Some(&first_color), None);
            let dsv = views.dsv(&first_depth, None);
            // Hold this worker between descriptor creation and recording while
            // the other worker allocates an entire old process-wide ring.
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        for _ in 0..1024 {
                            host.output_views(|views| {
                                views.rtv(Some(&second_color), None);
                                views.dsv(&second_depth, None);
                            });
                        }
                    })
                    .join()
                    .unwrap();
            });
            // SAFETY: the list is open and both pairs of textures are still alive.
            unsafe {
                list.list
                    .ClearRenderTargetView(rtv, &[1.0, 0.0, 0.0, 0.0], None);
                list.list
                    .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.25, 0, None);
            }
        });

        let readback = host.read_back_buffer(2048).unwrap();
        let textures = [
            (&first_color, D3D12_RESOURCE_STATE_RENDER_TARGET),
            (&second_color, D3D12_RESOURCE_STATE_RENDER_TARGET),
            (&first_depth, D3D12_RESOURCE_STATE_DEPTH_WRITE),
            (&second_depth, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        ];
        for (i, (texture, before)) in textures.into_iter().enumerate() {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            // SAFETY: an open list, live textures, and disjoint readback footprints.
            unsafe {
                host.device.GetCopyableFootprints(
                    &texture.GetDesc(),
                    0,
                    1,
                    512 * i as u64,
                    Some(&mut footprint),
                    None,
                    None,
                    None,
                );
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&readback),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: footprint,
                    },
                };
                list.list.ResourceBarrier(&[transition(
                    texture,
                    before,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
        }
        list.close();
        host.execute(&[&list]);
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the GPU finished writing the 2048-byte readback buffer.
        let pixels: [u32; 4] = unsafe {
            readback
                .Map(0, Some(&D3D12_RANGE { Begin: 0, End: 2048 }), Some(&mut mapped))
                .unwrap();
            let values = std::array::from_fn(|i| mapped.cast::<u32>().add(128 * i).read());
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            values
        };
        assert_eq!(
            pixels,
            [255, 0, 0.25f32.to_bits(), 1.0f32.to_bits()],
            "pending clears reached the wrong textures"
        );
    }

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }

    #[test]
    fn adapter_selection_matches_index_name_and_model_number() {
        use victory_shader::emit::host::{Listed, pick_adapter};
        let adapters = vec![
            Listed { index: 0, name: "AMD Radeon(TM) Graphics".into(), software: false },
            Listed { index: 1, name: "NVIDIA GeForce RTX 5090".into(), software: false },
            Listed { index: 2, name: "Microsoft Basic Render Driver".into(), software: true },
        ];
        assert_eq!(pick_adapter("1", &adapters), Some(1));
        assert_eq!(pick_adapter("5090", &adapters), Some(1));
        assert_eq!(pick_adapter("rtx 5090", &adapters), Some(1));
        assert_eq!(pick_adapter("2", &adapters), None);
        assert_eq!(pick_adapter("basic render", &adapters), None);
        assert_eq!(pick_adapter("4090", &adapters), None);
    }

    #[test]
    fn frame_times_summary_computes_percentiles_and_spikes() {
        assert!(super::frame_times_summary(&mut []).is_none());
        let mut samples = vec![16.0, 20.0, 120.0, 18.0, 55.0, 17.0, 19.0, 16.5, 21.0, 60.0];
        let (n, median, p95, p99, longest, over50, over100) =
            super::frame_times_summary(&mut samples).unwrap();
        assert_eq!(n, 10);
        assert!((median - 20.0).abs() < 0.01);
        assert!((p95 - 120.0).abs() < 0.01);
        assert!((p99 - 120.0).abs() < 0.01);
        assert!((longest - 120.0).abs() < 0.01);
        assert_eq!((over50, over100), (3, 1));
    }
}

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]).
const BATCHES: u32 = 32;

/// Pooled indirect-batch UAV buffer in `D3D12_RESOURCE_STATE_COMMON`, shared
/// across all `HostList`s so idle lists never retain duplicate VRAM buffers.
struct BatchBuf(ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded; buffers enter the pool only after
// their owning list's last GPU submission has completed and transitioned them
// back to COMMON.
unsafe impl Send for BatchBuf {}

static SPARE_BATCH: budget::Pool<BatchBuf, SPARE_BATCH_MAX> = budget::Pool::new();
static SPARE_INDIRECT: budget::Pool<BatchBuf, SPARE_BATCH_MAX> = budget::Pool::new();
const SPARE_BATCH_MAX: usize = 256;

fn take_batch_buffer(size: u64) -> Option<ID3D12Resource> {
    if let Some(BatchBuf(buf)) = SPARE_BATCH.take() {
        return Some(buf);
    }
    let host = host()?;
    let made = crate::pool::card_uav(host, size)
        .map(|(b, _)| b)
        .or_else(|| host.uav_buffer(size))?;
    name(&made, || format!("indirect batches {size:#x}"));
    Some(made)
}

fn batch_limit() -> usize {
    let usual = if keep_freed() { SPARE_BATCH_MAX } else { 16 };
    crate::residency::completed_vram_indirect_limit(usual)
}

/// Quarantined `Card::before` piece-hash UAV buffers (local VRAM, power-of-two
/// bucketed) so short-lived card buffers do not trigger per-frame serial
/// `CreateCommittedResource` + `MakeResident` + GPU mapping checkpoints on
/// `victory-submit`.
struct BeforeHashPool {
    buckets: std::collections::BTreeMap<u64, std::collections::VecDeque<(u64, ID3D12Resource)>>,
    count: usize,
    bytes: u64,
}

// SAFETY: D3D12 resources are free-threaded; entries are only reused after
// `quarantine_ready(ready_at)` and `references(&buf) == 1`.
unsafe impl Send for BeforeHashPool {}

static BEFORE_HASH_POOL: Mutex<BeforeHashPool> = Mutex::new(BeforeHashPool {
    buckets: std::collections::BTreeMap::new(),
    count: 0,
    bytes: 0,
});

const BEFORE_HASH_MAX_COUNT: usize = 64;
const BEFORE_HASH_MAX_BYTES: u64 = 4 << 20;
const BEFORE_HASH_SLAB_BYTES: u64 = 64 << 10;
const BEFORE_HASH_SLAB_BLOCK: u64 = 256;
const BEFORE_HASH_SLAB_MAX: u64 = 8192;

#[derive(Default)]
struct BeforeSlabState {
    used: [u64; 4],
    quarantine: std::collections::VecDeque<(u64, u16, u16)>,
}

impl BeforeSlabState {
    fn mask(blocks: u16) -> u64 {
        debug_assert!((1..=32).contains(&blocks) && blocks.is_power_of_two());
        (1u64 << blocks) - 1
    }

    fn drain_ready(&mut self) {
        while let Some(&(ready_at, first, blocks)) = self.quarantine.front() {
            if !quarantine_ready(ready_at) {
                break;
            }
            self.quarantine.pop_front();
            let word = (first / 64) as usize;
            let bit = first % 64;
            self.used[word] &= !(Self::mask(blocks) << bit);
        }
    }

    fn try_alloc(&mut self, blocks: u16) -> Option<u16> {
        self.drain_ready();
        let mask = Self::mask(blocks);
        let step = blocks as usize;
        for (w, bits) in self.used.iter_mut().enumerate() {
            let mut bit = 0usize;
            while bit + step <= 64 {
                let shifted = mask << bit;
                if *bits & shifted == 0 {
                    *bits |= shifted;
                    return Some((w * 64 + bit) as u16);
                }
                bit += step;
            }
        }
        None
    }

    fn release(&mut self, ready_at: u64, first: u16, blocks: u16) {
        if quarantine_ready(ready_at) {
            let word = (first / 64) as usize;
            let bit = first % 64;
            self.used[word] &= !(Self::mask(blocks) << bit);
        } else {
            self.quarantine.push_back((ready_at, first, blocks));
        }
    }

    fn is_empty(&mut self) -> bool {
        self.drain_ready();
        self.used == [0; 4] && self.quarantine.is_empty()
    }
}

struct BeforeHashSlab {
    buffer: ID3D12Resource,
    base_gpu: u64,
    state: Mutex<BeforeSlabState>,
}

// SAFETY: D3D12 resources are free-threaded; mutable state sits behind `Mutex`.
unsafe impl Send for BeforeHashSlab {}
// SAFETY: as above.
unsafe impl Sync for BeforeHashSlab {}

/// GPU UAV slice holding a card buffer's 128-bit piece hashes. Small slices
/// (`256..=8192 B`) are suballocated from persistent 64 KiB UAV slabs so
/// `victory-submit` does not incur a `MakeResident` + GPU mapping checkpoint
/// per buffer; larger buffers fall back to standalone pooled UAV buffers.
#[derive(Clone)]
pub(crate) struct BeforeHash {
    buffer: ID3D12Resource,
    gpu: u64,
    slab: Option<(std::sync::Arc<BeforeHashSlab>, u16, u16)>,
}

// SAFETY: D3D12 resources and `Arc<BeforeHashSlab>` are free-threaded.
unsafe impl Send for BeforeHash {}
// SAFETY: as above.
unsafe impl Sync for BeforeHash {}

impl BeforeHash {
    pub(crate) fn gpu_address(&self) -> u64 {
        self.gpu
    }
}

static BEFORE_HASH_SLABS: Mutex<Vec<std::sync::Arc<BeforeHashSlab>>> = Mutex::new(Vec::new());

fn before_hash_bucket(bytes: u64) -> u64 {
    bytes.max(BEFORE_HASH_SLAB_BLOCK).next_power_of_two()
}

fn take_before_hash(host: &Host, bytes: u64) -> Option<BeforeHash> {
    let cap = before_hash_bucket(bytes);
    if cap <= BEFORE_HASH_SLAB_MAX {
        let blocks = (cap / BEFORE_HASH_SLAB_BLOCK) as u16;
        {
            let slabs = BEFORE_HASH_SLABS.lock().unwrap_or_else(|e| e.into_inner());
            for slab in slabs.iter() {
                if let Some(first) = slab.state.lock().unwrap_or_else(|e| e.into_inner()).try_alloc(blocks) {
                    return Some(BeforeHash {
                        buffer: slab.buffer.clone(),
                        gpu: slab.base_gpu + u64::from(first) * BEFORE_HASH_SLAB_BLOCK,
                        slab: Some((slab.clone(), first, blocks)),
                    });
                }
            }
        }
        let buffer = host.uav_buffer(BEFORE_HASH_SLAB_BYTES)?;
        name(&buffer, || "title buffers on the card, hashes slab".into());
        // SAFETY: live committed UAV buffer.
        let base_gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut init = BeforeSlabState::default();
        let first = init.try_alloc(blocks).expect("empty 64 KiB slab holds <= 8 KiB slice");
        let slab = std::sync::Arc::new(BeforeHashSlab {
            buffer: buffer.clone(),
            base_gpu,
            state: Mutex::new(init),
        });
        BEFORE_HASH_SLABS.lock().unwrap_or_else(|e| e.into_inner()).push(slab.clone());
        return Some(BeforeHash {
            buffer,
            gpu: base_gpu + u64::from(first) * BEFORE_HASH_SLAB_BLOCK,
            slab: Some((slab, first, blocks)),
        });
    }
    if !crate::residency::upload_refused() {
        let mut pool = BEFORE_HASH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(queue) = pool.buckets.get_mut(&cap)
            && let Some((ready_at, buf)) = queue.front()
            && quarantine_ready(*ready_at)
            && references(buf) == 1
        {
            let (_, buf) = queue.pop_front().unwrap();
            let empty = queue.is_empty();
            pool.count = pool.count.saturating_sub(1);
            pool.bytes = pool.bytes.saturating_sub(cap);
            if empty {
                pool.buckets.remove(&cap);
            }
            // SAFETY: live committed UAV buffer.
            let gpu = unsafe { buf.GetGPUVirtualAddress() };
            return Some(BeforeHash { buffer: buf, gpu, slab: None });
        }
    }
    let before = host.uav_buffer(cap)?;
    name(&before, || "title buffer on the card, hashes of its pieces".into());
    // SAFETY: live committed UAV buffer.
    let gpu = unsafe { before.GetGPUVirtualAddress() };
    Some(BeforeHash { buffer: before, gpu, slab: None })
}

/// Recycles a retired `Card::before` hash UAV buffer or slab slice behind `bury_lag()` quarantine.
pub(crate) fn recycle_before_hash(bytes: u64, before: BeforeHash) {
    if let Some((slab, first, blocks)) = before.slab {
        let ready_at = quarantine_until();
        slab.state.lock().unwrap_or_else(|e| e.into_inner()).release(ready_at, first, blocks);
        return;
    }
    let cap = before_hash_bucket(bytes);
    if crate::residency::upload_refused() || cap > BEFORE_HASH_MAX_BYTES {
        return;
    }
    let ready_at = quarantine_until();
    let mut pool = BEFORE_HASH_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.count >= BEFORE_HASH_MAX_COUNT || pool.bytes.saturating_add(cap) > BEFORE_HASH_MAX_BYTES {
        return;
    }
    pool.count += 1;
    pool.bytes += cap;
    pool.buckets.entry(cap).or_default().push_back((ready_at, before.buffer));
}

fn trim_before_hash_pool() {
    let dropped = {
        let mut pool = BEFORE_HASH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.count = 0;
        pool.bytes = 0;
        std::mem::take(&mut pool.buckets)
    };
    drop(dropped);
    let dropped_slabs: Vec<std::sync::Arc<BeforeHashSlab>> = {
        let mut slabs = BEFORE_HASH_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let mut keep = Vec::with_capacity(slabs.len());
        let mut out = Vec::new();
        for slab in slabs.drain(..) {
            let empty = std::sync::Arc::strong_count(&slab) == 1
                && slab.state.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
            if empty {
                out.push(slab);
            } else {
                keep.push(slab);
            }
        }
        *slabs = keep;
        out
    };
    drop(dropped_slabs);
}

/// Quarantined power-of-two staging buffers for `HostList::upload` (`CopyTextureRegion`
/// footprints), eliminating per-frame `shared_buffer` allocations on list workers.
struct PooledUpload {
    ready_at: u64,
    buffer: ID3D12Resource,
    data: usize,
    cap: u64,
    shared: bool,
}

// SAFETY: D3D12 resources are free-threaded; persistent mapping lives with `buffer`.
unsafe impl Send for PooledUpload {}

struct UploadPool {
    buckets: std::collections::BTreeMap<(u64, bool), std::collections::VecDeque<PooledUpload>>,
    bytes: u64,
}

static UPLOAD_POOL: Mutex<UploadPool> = Mutex::new(UploadPool {
    buckets: std::collections::BTreeMap::new(),
    bytes: 0,
});

const UPLOAD_POOL_MAX_ITEM: u64 = 1 << 20;
const UPLOAD_POOL_MAX_BYTES: u64 = 16 << 20;

fn upload_bucket(size: u64) -> u64 {
    size.max(4096).next_power_of_two()
}

fn take_pooled_upload(host: &Host, size: u64, shared: bool) -> Option<(ID3D12Resource, usize, u64, bool)> {
    let cap = upload_bucket(size);
    // Always attempt pool reuse first regardless of commit headroom: reusing an
    // already-committed buffer never grows commit and prevents per-frame
    // CreateCommittedResource + MakeResident churn on Windows' auto-pagefile plateau.
    {
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(queue) = pool.buckets.get_mut(&(cap, shared))
            && let Some(pos) = queue
                .iter()
                .position(|entry| quarantine_ready(entry.ready_at) && references(&entry.buffer) == 1)
        {
            let item = queue.remove(pos).unwrap();
            let empty = queue.is_empty();
            pool.bytes = pool.bytes.saturating_sub(item.cap);
            if empty {
                pool.buckets.remove(&(cap, shared));
            }
            return Some((item.buffer, item.data, item.cap, item.shared));
        }
    }
    let (buffer, data) = if shared { host.shared_buffer(cap)? } else { host.upload_buffer(cap)? };
    name(&buffer, || format!("list upload {cap:#x}"));
    Some((buffer, data as usize, cap, shared))
}

fn recycle_pooled_uploads(mut items: Vec<(ID3D12Resource, usize, u64, bool)>) {
    recycle_pooled_uploads_from(&mut items);
}

fn recycle_pooled_uploads_from(items: &mut Vec<(ID3D12Resource, usize, u64, bool)>) {
    if items.is_empty() {
        return;
    }
    if crate::residency::emergency_commit() {
        items.clear();
        return;
    }
    // `Deferred::drop` only runs after `HostList::reset()` (post-GPU fence) or
    // list drop, matching `give_chunks()`, and `take_pooled_upload` still verifies
    // unique COM ownership (`references == 1`).
    let ready_at = 0;
    let mut overflow = Vec::new();
    {
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        for (buffer, data, cap, shared) in items.drain(..) {
            if cap <= UPLOAD_POOL_MAX_ITEM && pool.bytes.saturating_add(cap) <= UPLOAD_POOL_MAX_BYTES {
                pool.bytes += cap;
                pool.buckets.entry((cap, shared)).or_default().push_back(PooledUpload {
                    ready_at,
                    buffer,
                    data,
                    cap,
                    shared,
                });
            } else {
                overflow.push(buffer);
            }
        }
    }
    drop(overflow);
}

fn trim_upload_pool() {
    let dropped = {
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.bytes = 0;
        std::mem::take(&mut pool.buckets)
    };
    drop(dropped);
}

/// Release idle committed resources immediately on allocation failure.
pub(crate) fn drop_spare_indirect() {
    budget::SPARE.trim(0);
    budget::SLABS.trim_empty();
    SPARE_BATCH.trim(0);
    trim_before_hash_pool();
    trim_upload_pool();
    crate::shadow::loose_shared_trim();
    crate::shadow::loose_bar_trim();
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    /// Its command allocator and when it was made ([`now_ms`]): with
    /// [`allocator_trim`] a reset now and then takes a new one, and the old
    /// one, which keeps the most memory its list ever recorded into it, goes.
    allocator: Mutex<(ID3D12CommandAllocator, u64)>,
    pub(crate) list: ID3D12GraphicsCommandList,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    light_marked: std::sync::atomic::AtomicBool,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// Counts what changes what a draw must do before it reads a view in
    /// this list ([`HostList::reads_epoch`]).
    reads: std::sync::atomic::AtomicU64,
    /// Ordered guest writes that can make a descriptor table's constant copies stale.
    constant_writes: std::sync::atomic::AtomicU64,
    /// Atomic fast-skip flag for `produced_constants` when this list has recorded
    /// no constant-producing compute dispatches.
    has_constant_producers: std::sync::atomic::AtomicBool,
    constant_commands: Option<ID3D12GraphicsCommandList7>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// Atomic fast-skip flag for [`HostList::twins_written`] when no twin is
    /// currently pending a write finish (99.9% of draws/dispatches).
    has_writing_twins: std::sync::atomic::AtomicBool,
    /// An in-list depth plane pass replaced the title's GPU bindings.
    plane_changed_bindings: std::sync::atomic::AtomicBool,
    /// The list that runs those transitions just before this one: taken
    /// from [`PRELUDES`] when a submission of the list first needs one, given
    /// back when the list is reset (every submission of it has run).
    /// With it, when its allocator was made ([`allocator_trim`]).
    prelude: Mutex<Option<(Prelude, u64)>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceLock<Option<budget::Budget>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<(usize, std::sync::Arc<aside::Coming>)>>,
    /// Lock-free flag indicating `coming` holds pending async refreshes.
    has_coming: std::sync::atomic::AtomicBool,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    /// The title calls that may record into the list ([`HostList::title_call`]).
    title_calls: std::sync::atomic::AtomicU64,
    /// The run of indirect executions the list's last one belongs to
    /// ([`crate::indirect::merge`]), and its execution if it is held back.
    indirect_run: Mutex<Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>>,
    /// Whether an execution is held back.
    holding: std::sync::atomic::AtomicBool,
    /// The upscaling (`crate::streamline`) recorded in the list, noted for
    /// the present after its submission; 0 for none.
    upscale: std::sync::atomic::AtomicU64,
    /// The copy of the colour without the interface (`crate::streamline`)
    /// recorded in the list, noted likewise; 0 for none.
    hudless: std::sync::atomic::AtomicU64,
    /// Left open and empty, as made or reset, for the title's next reset
    /// ([`HostList::leave_open`]): that reset finds nothing to undo. The
    /// list's title calls and epoch then, each plus one (0: not left open).
    left_open: [std::sync::atomic::AtomicU64; 2],
    /// The title's event in the list (`crate::pass_events`).
    pub(crate) events: crate::pass_events::ListEvents,
    /// Number of times this host list's command allocators have been reset;
    /// retired once it reaches 256 so drivers release peak allocator growth.
    resets: std::sync::atomic::AtomicU32,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
    /// Opt-in NVIDIA Nsight Aftermath context handle (`VICTORY_AFTERMATH=1`).
    aftermath: Option<crate::aftermath::ListContext>,
    /// Bitmask of optional per-list subsystems touched since the last reset
    /// (`VICTORY_LIST_REUSE_FAST=1`): lets `close()` and `reset()` skip locking
    /// mutexes for untouched subsystems.
    dirty_bits: std::sync::atomic::AtomicU32,
}

const DIRTY_STATES: u32 = 1 << 0;
const DIRTY_TWINS: u32 = 1 << 1;
const DIRTY_PIPELINES: u32 = 1 << 2;
const DIRTY_SCRATCH: u32 = 1 << 3;
const DIRTY_INDIRECT_RUN: u32 = 1 << 4;
const DIRTY_BATCH_ARGS: u32 = 1 << 5;
const DIRTY_PRELUDE: u32 = 1 << 6;
const DIRTY_OPEN_BATCHES: u32 = 1 << 7;

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// Preludes no list holds (`VICTORY_PRELUDE_POOL=0`: each list keeps its own).
static PRELUDES: Mutex<Vec<(Prelude, u64)>> = Mutex::new(Vec::new());

impl Drop for HostList {
    fn drop(&mut self) {
        if self.prelude.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// The most preludes [`PRELUDES`] keeps.
const PRELUDES_KEPT: usize = 256;

fn prelude_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_POOL").is_none_or(|v| v != "0"))
}

/// Preludes alive (held by a list or kept), for the memory line.
pub(crate) static PRELUDES_ALIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the new host list each of the title's lists gets when it is
/// submitted is left open for the title's next reset ([`HostList::leave_open`];
/// `VICTORY_FRESH_OPEN=0`: closed at once and reset again, as before).
#[allow(dead_code)] // Stage-3 glue: called by HostList::leave_open (Wave-8 list.rs)
fn fresh_open() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRESH_OPEN").is_none_or(|v| v != "0"))
}

/// Since the last frame line: host lists left open ([`fresh_open`]), the
/// title's resets that found one so and did nothing to it, and those closed
/// after all.
static FRESH_OPEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`FRESH_OPEN`], for the frame-rate line.
fn fresh_open_line(frames: f64) {
    let [open, kept, closed] = [0, 1, 2].map(|i| FRESH_OPEN[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if open + kept + closed > 0.0 {
        tracing::info!(
            "new host lists for the title's lists left open per frame (VICTORY_FRESH_OPEN=0: closed at once): {open:.1}, \
             {kept:.1} resets of the title found them so and had nothing to undo, {closed:.2} closed after all"
        );
    }
}

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

/// Whether host command allocators are taken anew now and then
/// (`VICTORY_ALLOCATOR_TRIM=1`; off by default), and after how many seconds.
pub(crate) fn allocator_trim() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var_os("VICTORY_ALLOCATOR_TRIM").is_some_and(|v| v == "1").then(|| {
            std::env::var("VICTORY_ALLOCATOR_TRIM_S")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(30u64)
                .clamp(5, 3600)
        })
    })
}

/// Since the start: host list allocators and prelude allocators taken anew
/// ([`allocator_trim`]).
pub(crate) static ALLOCATOR_TRIMS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With [`allocator_trim`]: `allocator`, made at `made`, is replaced by a
/// new one if it is old enough, and the old one is retired.
fn allocator_refresh(allocator: &mut ID3D12CommandAllocator, made: &mut u64, count: &std::sync::atomic::AtomicU64) -> bool {
    let Some(secs) = allocator_trim() else {
        return false;
    };
    let now = now_ms();
    if now.saturating_sub(*made) < secs * 1000 {
        return false;
    }
    let Some(host) = host() else {
        return false;
    };
    // SAFETY: plain object creation.
    let fresh: windows::core::Result<ID3D12CommandAllocator> =
        unsafe { host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) };
    match fresh {
        Ok(fresh) => {
            retire(std::mem::replace(allocator, fresh));
            *made = now;
            count.fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(_) => {
            *made = now;
            false
        }
    }
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
/// Sequential state-tracking plan produced by [`HostList::prelude_plan`] and
/// recorded into the list's D3D12 prelude command list by [`HostList::record_prelude`].
struct PreludePlan {
    aliasing: Vec<D3D12_RESOURCE_BARRIER>,
    to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    syncs: Vec<(std::sync::Arc<crate::resource::HostTexture>, std::sync::Arc<crate::resource::Twin>, bool)>,
    uploads: Vec<(crate::texture::PreludeUpload, bool)>,
    barriers: Vec<D3D12_RESOURCE_BARRIER>,
}

struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with one or two
/// passes a frame the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("victory"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("a shader of ours: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: it is for a list that
/// records nothing of the title's after it unless bindings are restored.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) -> bool {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return false;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return false;
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                host.output_views(|views| {
                    let dsv = views.dsv(depth, Some(&target));
                    list.OMSetRenderTargets(0, None, false, Some(&dsv));
                });
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    true
}

/// Resolve the GPU-written depth plane before the same command list reads it.
pub(crate) fn plane_now() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| crate::switch::on("VICTORY_PLANE_NOW"))
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        unsafe { list.CopyResource(to, from) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light())
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played.
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        cfg!(feature = "diagnostics") && std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults")
    })
}

/// With `VICTORY_DRED_SUMMARY`: the report says first how much of the graph
/// the card stopped in, then names only the first few stopped lists
/// (`VICTORY_DRED_LISTS`, 16 by default) instead of every one of them. A
/// removal that caught 250 stopped lists says nothing a reader can use after
/// the first: the frontier is the first one, and the rest are command lists
/// that never started.
fn dred_summary() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_DRED_SUMMARY"))
}

/// How many stopped lists `VICTORY_DRED_SUMMARY` prints.
fn dred_lists() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_DRED_LISTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16)
            .min(256)
    })
}

/// What the runtime's breadcrumb opcode numbers mean, for the few a frontier
/// is worth naming. Any other stays a number: a wrong name is worse than none.
/// The numbers are `D3D12_AUTO_BREADCRUMB_OP_*` (`windows` 0.62).
fn op_name(op: i32) -> Option<&'static str> {
    match op {
        0 => Some("SetMarker"),
        3 => Some("DrawInstanced"),
        4 => Some("DrawIndexedInstanced"),
        5 => Some("ExecuteIndirect"),
        6 => Some("Dispatch"),
        7 => Some("CopyBufferRegion"),
        8 => Some("CopyTextureRegion"),
        9 => Some("CopyResource"),
        15 => Some("ResourceBarrier"),
        17 => Some("Present"),
        33 => Some("CopyRaytracingAccelerationStructure"),
        34 => Some("DispatchRays"),
        42 => Some("DispatchMesh"),
        45 => Some("Barrier"),
        46 => Some("BeginCommandList"),
        47 => Some("DispatchGraph"),
        _ => None,
    }
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
            std::sync::Weak<Mutex<indirects::Indirects>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
#[cfg(feature = "diagnostics")]
fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" (")).then(|| digits.parse().ok()).flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands (`VICTORY_GPU_TIMING`, diagnostics
/// builds; the commands are noted with `VICTORY_D3D12_DRED` on).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), or for
/// the frame recorder (`VICTORY_RECORD`).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    let text = crate::pc_views::keep_name(object, text);
    #[cfg(feature = "diagnostics")]
    if crate::book::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::book::made(&resource, || text.clone());
        return name_it(object, || text);
    }
    name_it(object, text);
}

fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    let want_host_name = dred_any() || crate::pix::on();
    #[cfg(feature = "diagnostics")]
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        if want_host_name
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if want_host_name
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// cached base GPU virtual address, and its CPU mapping.
struct Chunk {
    buffer: ID3D12Resource,
    gpu: u64,
    data: usize,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;
/// The same with [`keep_freed`].
const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
    /// The fewest bytes kept since the last [`Spare::trim`]: kept all that
    /// while and never asked for.
    low: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0, low: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        self.low = self.low.min(self.bytes);
        Some(self.kept.remove(at).0)
    }

    /// With [`allocator_trim`]: takes out the oldest things kept, up to the
    /// fewest bytes kept since the last trim (none of those was asked for in
    /// all that time), to be freed.
    fn trim(&mut self) -> Vec<(T, u64)> {
        self.trim_idle_above(0)
    }

    /// Keep the recent working set and at least `floor` bytes when available.
    fn trim_idle_above(&mut self, floor: u64) -> Vec<(T, u64)> {
        let mut out = Vec::new();
        let mut left = self.low.min(self.bytes.saturating_sub(floor));
        while let Some(at) = self.kept.iter().position(|(_, s)| *s <= left) {
            let (thing, size) = self.kept.remove(at);
            left -= size;
            self.bytes -= size;
            out.push((thing, size));
        }
        self.low = self.bytes;
        out
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

fn warm_scratch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WARM_SCRATCH").is_some_and(|v| v == "1"))
}

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if scratch_pool()
        && let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data) = host.upload_buffer(size)?;
    name(&buffer, || "list scratch".into());
    // SAFETY: newly created live upload buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        gpu,
        data: data as usize,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(mut chunks: Vec<(Chunk, u64)>) {
    give_chunks_from(&mut chunks);
}

fn give_chunks_from(chunks: &mut Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks.drain(..) {
            let back = if scratch_pool() {
                let limit = if keep_freed() && !crate::residency::limited_host_ram() {
                    SPARE_KEPT
                } else {
                    SPARE_MOST
                };
                spare.give(chunk, size, limit)
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // With `VICTORY_ALLOCATOR_TRIM=1`, every ten seconds: the chunks kept all
    // that while and never taken go too. No list holds them.
    if allocator_trim().is_some()
        && !(warm_scratch() && crate::residency::commit_tier() >= crate::residency::ResidencyTier::Yellow)
    {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = now_ms();
        let last = LAST.load(Ordering::Relaxed);
        if now >= last + 10_000 && LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            let trimmed = SPARE.lock().unwrap_or_else(|e| e.into_inner()).trim();
            for (chunk, size) in trimmed {
                ALIVE[3].fetch_sub(1, Ordering::Relaxed);
                ALIVE[4].fetch_sub(size, Ordering::Relaxed);
                ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                SPARE_TRIMMED.fetch_add(size, Ordering::Relaxed);
                freed.push(chunk);
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Bytes of spare scratch chunks freed by the trim ([`allocator_trim`])
/// since the start.
pub(crate) static SPARE_TRIMMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Drops excess spare scratch chunks until at most `keep` bytes remain idle.
fn trim_spare_chunks_to(keep: u64) {
    let freed: Vec<(Chunk, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if keep != 0 && warm_scratch() {
            // Stas / VIctory-NVIDIA #3381: keep recently borrowed scratch during
            // routine pressure sweeps. Emergency trimming still empties the pool.
            spare.trim_idle_above(keep)
        } else if spare.bytes <= keep {
            return;
        } else if keep == 0 {
            spare.bytes = 0;
            spare.low = 0;
            std::mem::take(&mut spare.kept)
        } else {
            let mut out = Vec::new();
            // Drop oldest entries from the front while retaining up to `keep` bytes of warm chunks.
            let mut i = 0;
            while spare.bytes > keep && i < spare.kept.len() {
                let item = spare.kept.remove(i);
                spare.bytes -= item.1;
                out.push(item);
                let _ = &mut i;
            }
            spare.low = spare.low.min(spare.bytes);
            out
        }
    };
    let count = freed.len() as u64;
    let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    drop(freed);
}

/// Whether GPU hardware timestamp profiling of card_sync / title / card_check
/// phases is enabled (`VICTORY_GPU_PHASE_TIME=1`, off by default, works with
/// `late()` and `relay()` active).
fn gpu_phase_time_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_PHASE_TIME").is_some_and(|v| v == "1"))
}

/// Accumulated GPU timestamp ticks when `VICTORY_GPU_PHASE_TIME=1`:
/// 0: card_sync copies, 1: card_sync rehash, 2: title_lists (sync_end..check_start),
/// 3: card_check, 4: flights with sync, 5: flights with title gap, 6: flights with check.
static GPU_PHASE_TICKS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];
static GPU_PHASE_FREQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct GpuPhaseTimer {
    heap: ID3D12QueryHeap,
    readback: ID3D12Resource,
    data: usize,
    next: u32,
}

const GPU_PHASE_RING: u32 = 64;
const GPU_PHASE_STRIDE: u32 = 8;

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    batch_compare: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// Optional GPU phase timestamp ring (`VICTORY_GPU_PHASE_TIME=1`).
    phase: Option<GpuPhaseTimer>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#ifdef PLUH_BATCH
#define RS "RootConstants(num32BitConstants=52, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Batch : register(b0) {
    uint size;
    uint skew;
    uint compare;
    uint count;
    uint4 jobs[12]; // first piece, length, result dword, end group
};
#else
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
#endif
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
#ifdef PLUH_WIDE
groupshared uint4 parts[256];
[RootSignature(RS)]
[numthreads(256, 1, 1)]
#else
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
#endif
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint group = id.x;
#ifdef PLUH_BATCH
    uint n = 0;
    uint begin = 0;
    [loop]
    while (n < count && group >= jobs[n].w) {
        begin = jobs[n].w;
        ++n;
    }
    if (n >= count) return;
    group -= begin;
    uint first = jobs[n].x;
    uint out_at = jobs[n].z * 4u;
#endif
    uint piece = first + group;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    // Eight loads at once: one after the other, each waits for memory.
#ifdef PLUH_WIDE
    [loop]
    for (; at + 28672u < hi; at += 32768u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 4096u);
        uint4 v2 = now.Load4(at + 8192u);
        uint4 v3 = now.Load4(at + 12288u);
        uint4 v4 = now.Load4(at + 16384u);
        uint4 v5 = now.Load4(at + 20480u);
        uint4 v6 = now.Load4(at + 24576u);
        uint4 v7 = now.Load4(at + 28672u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 4096u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (thread < s) {
            uint4 x = (parts[thread] ^ parts[thread + s]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            parts[thread] = x.yzwx ^ (x >> 15);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread != 0u) return;
    h = parts[0];
#else
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
#ifdef PLUH_TREE
    [unroll]
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (thread < s) {
            uint4 x = (parts[thread] ^ parts[thread + s]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
            parts[thread] = x.yzwx ^ (x >> 15);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread != 0u) return;
    h = parts[0];
#else
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
#endif
#endif
    if (compare != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + group * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
unsafe fn card_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
#[derive(Clone)]
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    picked: bool,
}

impl CardPlan {
    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    fn picked_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }
}

/// What a submission does for copies in the card's memory.
/// (`VICTORY_SYNC_JOIN=1`; default off) Appends a `-> COMMON` barrier at the
/// end of `card_sync` and prepends it to the submission's `ExecuteCommandLists`
/// batch (when `VICTORY_RELAY_COPY=1` and `!upcheck::on()`), removing ~16
/// separate `ExecuteCommandLists` calls per frame.
fn sync_join_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SYNC_JOIN").is_some_and(|v| v == "1"))
}

/// (`VICTORY_ECL_JOIN=1`, default OFF) Merges a `late` submission's joined
/// part `cuts` and trailing `card_check` (`compare`) list into one single
/// `ExecuteCommandLists(&lists)` call instead of issuing a separate WDDM
/// submission packet per cut and for `compare`.
fn ecl_join_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ECL_JOIN").is_some_and(|v| v == "1"))
}

/// (`VICTORY_ASYNC_SEND=1`, default OFF) Offloads `late` `ExecuteCommandLists`,
/// `Signal`, `card_sent` and post-submit Class-2 promotion to a dedicated
/// single-thread FIFO sender (`victory-queue-send`) so WDDM submission overhead
/// (~1.8 ms/frame) overlaps with the next submission's CPU preparation.
fn async_send_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASYNC_SEND").is_some_and(|v| v == "1"))
}

struct AsyncSendJob {
    lists: Vec<Option<ID3D12CommandList>>,
    cuts: Vec<usize>,
    compare_at: Option<usize>,
    ecl_join: bool,
    target: u64,
    gpu_owned: Option<(
        Vec<(usize, usize)>,
        Vec<(usize, usize)>,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>,
    )>,
    /// (`VICTORY_CARD_RECORD_SENDER=1`) The sync and compare lists of copies
    /// in the card's memory, to be recorded by the sender into their reserved
    /// slots of `lists` before anything of this job goes to the queue.
    card: Option<FrozenCard>,
}

// SAFETY: `ID3D12CommandList` COM interfaces are free-threaded and closed;
// ownership of these refs transfers to the single FIFO `victory-queue-send`
// thread and all underlying allocators/resources stay alive in `Late::Run`
// until after `fence >= target`.
unsafe impl Send for AsyncSendJob {}

struct AsyncSendState {
    queue: std::collections::VecDeque<AsyncSendJob>,
    in_flight: usize,
}

static ASYNC_SEND_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static ASYNC_SENDER: OnceLock<std::sync::Arc<(Mutex<AsyncSendState>, std::sync::Condvar)>> = OnceLock::new();

fn async_sender() -> &'static std::sync::Arc<(Mutex<AsyncSendState>, std::sync::Condvar)> {
    ASYNC_SENDER.get_or_init(|| {
        let state = std::sync::Arc::new((
            Mutex::new(AsyncSendState {
                queue: std::collections::VecDeque::with_capacity(8),
                in_flight: 0,
            }),
            std::sync::Condvar::new(),
        ));
        let worker_state = state.clone();
        let _ = std::thread::Builder::new().name("victory-queue-send".into()).spawn(move || {
            loop {
                let mut job = {
                    let mut s = worker_state.0.lock().unwrap_or_else(|e| e.into_inner());
                    while s.queue.is_empty() {
                        s = worker_state.1.wait(s).unwrap_or_else(|e| e.into_inner());
                    }
                    s.queue.pop_front().unwrap()
                };
                if let Some(host) = host() {
                    // (`VICTORY_CARD_RECORD_SENDER=1`) The card's lists first,
                    // both of them, then the job as it always went: nothing
                    // of it reaches the queue unless both were recorded. The
                    // recording's references go before the signal; the plan
                    // keeps the allocators until the flight has landed.
                    if let Some(card) = job.card.take() {
                        let recording = std::time::Instant::now();
                        if let Err(e) = card.record_into(host, &mut job.lists) {
                            fail(format_args!("{e}"));
                        }
                        drop(card);
                        CARD_SENDER[1].fetch_add(recording.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    let (lists, compare) = job.lists.split_at(job.compare_at.unwrap_or(job.lists.len()));
                    // SAFETY: closed lists; single FIFO sender owns `self.queue`
                    // between `flush_async_send()` barriers.
                    let signalled = unsafe {
                        if job.ecl_join {
                            host.queue.ExecuteCommandLists(&job.lists);
                        } else {
                            let mut from = 0;
                            for to in job.cuts.into_iter().chain([lists.len()]) {
                                host.queue.ExecuteCommandLists(&lists[from..to]);
                                from = to;
                            }
                            if !compare.is_empty() {
                                host.queue.ExecuteCommandLists(compare);
                            }
                        }
                        let sig = host.queue.Signal(&host.fence, job.target);
                        if sig.is_ok() {
                            SUBMITTED_FENCE.fetch_max(job.target, Ordering::Release);
                        }
                        sig
                    };
                    awake::sent(&host.device);
                    host.card_sent();
                    if let Err(e) = signalled {
                        fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                    }
                    if let Some((bop_pins, air, back)) = job.gpu_owned {
                        let split = submit_split_on();
                        let t_pin = split.then(std::time::Instant::now);
                        for (at, bytes) in bop_pins {
                            crate::gpu_owned::pin_class4_range(at, bytes, "submit_bop_write");
                        }
                        if let Some(t) = t_pin {
                            CARD_SUB_SPLIT[11].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        let t_prom = split.then(std::time::Instant::now);
                        for (shadow, ranges) in &back {
                            if !shadow.carded() || shadow.is_window() {
                                continue;
                            }
                            for &(from, to) in ranges {
                                if !touches(&air, from, to) {
                                    crate::gpu_owned::promote_declared(shadow, from, to);
                                }
                            }
                        }
                        if let Some(t) = t_prom {
                            CARD_SUB_SPLIT[7].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                }
                let mut s = worker_state.0.lock().unwrap_or_else(|e| e.into_inner());
                s.in_flight -= 1;
                let left = s.in_flight;
                ASYNC_SEND_IN_FLIGHT.store(left, Ordering::Release);
                if left == 0 {
                    worker_state.1.notify_all();
                }
            }
        });
        state
    })
}

fn enqueue_async_send(job: AsyncSendJob) {
    let sender = async_sender();
    let mut s = sender.0.lock().unwrap_or_else(|e| e.into_inner());
    s.in_flight += 1;
    ASYNC_SEND_IN_FLIGHT.store(s.in_flight, Ordering::Release);
    s.queue.push_back(job);
    drop(s);
    sender.1.notify_one();
}

/// Waits until any in-flight `VICTORY_ASYNC_SEND=1` submissions have finished
/// calling `ExecuteCommandLists` + `Signal` on `self.queue`. Fast-path atomic
/// load (no lock) when idle or disabled.
fn flush_async_send() {
    if ASYNC_SEND_IN_FLIGHT.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(sender) = ASYNC_SENDER.get() else {
        return;
    };
    let mut s = sender.0.lock().unwrap_or_else(|e| e.into_inner());
    while s.in_flight > 0 {
        s = sender.1.wait(s).unwrap_or_else(|e| e.into_inner());
    }
}

/// (`VICTORY_CARD_RECORD_SENDER=1`, default off) The sync and compare lists of
/// copies in the card's memory are recorded by the sender
/// (`victory-queue-send`, [`async_send_on`]) just before it sends their
/// submission, not by the submitting thread in `Host::card_before`'s wave.
///
/// Everything up to the reservation of the compare's results stays where it
/// was: what changed, first hashes, the zero flags, the bytes copied into the
/// submission's own memory (final before the job is queued). The sender gets
/// that as owned data ([`FrozenCard`]) and records the two lists into
/// allocators the plan took and keeps until the flight has landed. Any
/// submission that does not meet [`sender_admit`] goes the way it went.
fn card_record_sender_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_RECORD_SENDER").is_some_and(|v| v == "1"))
}

/// Why a submission's card lists were recorded on the submitting thread with
/// [`card_record_sender_on`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SenderFallback {
    /// Not sent ahead through the sender (or a diagnostics build).
    NotAsync = 0,
    /// Without `VICTORY_SUBMIT_FAST=1`, whose recording the sender's is.
    NotFast,
    /// `VICTORY_UPCOPY_CHECK=1`: its look is recorded into the sync list.
    Upcheck,
    /// `VICTORY_ASYNC_QUEUE`.
    TwoQueues,
    /// `VICTORY_GPU_PHASE_TIME=1`: its timestamps are in both lists.
    Phase,
    /// A copy with sparse tiles in the submission.
    Sparse,
    /// A sync not joined to the submission's lists (`VICTORY_SYNC_JOIN`,
    /// `VICTORY_RELAY_COPY`, or nothing sent from its own memory): it goes to
    /// the queue at once, from the submitting thread.
    NoJoin,
}

const SENDER_FALLBACKS: usize = 7;

impl SenderFallback {
    const ALL: [SenderFallback; SENDER_FALLBACKS] = [
        Self::NotAsync,
        Self::NotFast,
        Self::Upcheck,
        Self::TwoQueues,
        Self::Phase,
        Self::Sparse,
        Self::NoJoin,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::NotAsync => "not sent ahead",
            Self::NotFast => "not fast",
            Self::Upcheck => "upcheck",
            Self::TwoQueues => "two queues",
            Self::Phase => "phase timing",
            Self::Sparse => "sparse",
            Self::NoJoin => "sync not joined",
        }
    }
}

/// What decides whether the sender records a submission's card lists.
#[derive(Clone, Copy, Debug)]
struct SenderAdmit {
    /// Sent ahead through the sender: `late && async_send_on()`, not a
    /// diagnostics build (the predicate the enqueue in `Host::submit` uses).
    eligible: bool,
    fast: bool,
    upcheck: bool,
    two_queues: bool,
    phase: bool,
    sparse: bool,
    has_sync: bool,
    /// The sync would be joined to the submission's lists.
    join_sync: bool,
}

/// Whether the sender may record the card lists of a submission, else the
/// first reason it may not.
fn sender_admit(a: &SenderAdmit) -> Result<(), SenderFallback> {
    if !a.eligible {
        Err(SenderFallback::NotAsync)
    } else if !a.fast {
        Err(SenderFallback::NotFast)
    } else if a.upcheck {
        Err(SenderFallback::Upcheck)
    } else if a.two_queues {
        Err(SenderFallback::TwoQueues)
    } else if a.phase {
        Err(SenderFallback::Phase)
    } else if a.sparse {
        Err(SenderFallback::Sparse)
    } else if a.has_sync && !a.join_sync {
        Err(SenderFallback::NoJoin)
    } else {
        Ok(())
    }
}

/// Since the last frame-rate line, with [`card_record_sender_on`]: 0,
/// submissions whose card lists the sender recorded; 1, nanoseconds it spent
/// recording them; then the submissions that fell back, by
/// [`SenderFallback`].
static CARD_SENDER: [std::sync::atomic::AtomicU64; 2 + SENDER_FALLBACKS] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2 + SENDER_FALLBACKS];

fn note_sender(admit: Result<(), SenderFallback>) {
    let i = match admit {
        Ok(()) => 0,
        Err(why) => 2 + why as usize,
    };
    CARD_SENDER[i].fetch_add(1, Ordering::Relaxed);
}

/// The frame-rate line's words for [`CARD_SENDER`], which it empties.
fn card_sender_line(frames: f64) -> String {
    let taken: [u64; 2 + SENDER_FALLBACKS] = std::array::from_fn(|i| CARD_SENDER[i].swap(0, Ordering::Relaxed));
    let mut text = format!(
        "card lists recorded on the sender per frame (VICTORY_CARD_RECORD_SENDER=1): {:.1} submissions, {:.3} ms recording there | \
         recorded here:",
        taken[0] as f64 / frames,
        taken[1] as f64 / 1e6 / frames
    );
    for why in SenderFallback::ALL {
        text.push_str(&format!(" {} {:.1},", why.name(), taken[2 + why as usize] as f64 / frames));
    }
    text.pop();
    text
}

/// One dirty copy and the offsets of it that go up.
type CardDirty = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// The compare's pipelines and its results' buffer, as the card's lists bind
/// them.
#[derive(Clone, Copy)]
struct CardBind<'a> {
    root: &'a ID3D12RootSignature,
    pso: &'a ID3D12PipelineState,
    batch: Option<&'a (ID3D12RootSignature, ID3D12PipelineState)>,
    differs: &'a ID3D12Resource,
}

impl CardWork {
    fn bind(&self) -> CardBind<'_> {
        CardBind {
            root: &self.root,
            pso: &self.pso,
            batch: self.batch_compare.as_ref(),
            differs: &self.differs.0,
        }
    }
}

/// [`CardBind`], owned: for the sender, which takes no lock of `CARD_WORK`.
struct CardBindings {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    batch: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    differs: ID3D12Resource,
}

impl CardBindings {
    fn of(bind: CardBind<'_>) -> Self {
        Self {
            root: bind.root.clone(),
            pso: bind.pso.clone(),
            batch: bind.batch.cloned(),
            differs: bind.differs.clone(),
        }
    }

    fn bind(&self) -> CardBind<'_> {
        CardBind {
            root: &self.root,
            pso: &self.pso,
            batch: self.batch.as_ref(),
            differs: &self.differs,
        }
    }
}

/// What recording the sync list reads of each dirty copy (by its index in
/// the dirty list): read from the copies as it records ([`LiveSync`]), or as
/// the submitting thread read them before ([`FrozenSync`]).
trait SyncInputs {
    /// The offsets of a copy on reused card memory to be zeroed and the
    /// source of the zeros; this takes the copy's one-shot flag.
    fn zero(&self, i: usize) -> Option<(Vec<(usize, usize)>, ID3D12Resource)>;
    /// `Shadow::card_meta`.
    fn meta(&self, i: usize) -> Option<(Option<BeforeHash>, u64)>;
    /// `Shadow::card_hash_size`.
    fn hash_size(&self, i: usize) -> u64;
}

/// The zeroing a copy on reused card memory needs, if its flag says so:
/// what of it is not sent up and a source of zeros for that. Takes the flag.
fn card_zero_plan(host: &Host, shadow: &crate::shadow::Shadow, ranges: &[(usize, usize)]) -> Option<(Vec<(usize, usize)>, ID3D12Resource)> {
    if !shadow.card_take_needs_zero() {
        return None;
    }
    let (_, card_size) = shadow.card_meta()?;
    let gaps = crate::shadow::outside_ranges(0, card_size as usize, ranges);
    if gaps.is_empty() {
        return None;
    }
    let max_gap = gaps.iter().map(|&(a, b)| (b - a) as u64).max().unwrap_or(0);
    let zeros = host.texture_zero_source(max_gap)?;
    Some((gaps, zeros))
}

/// The sync list references every zero source until its submission retires.
/// Typically one cached buffer serves all clears, with no heap allocation here.
#[derive(Default)]
struct CardZeroSources {
    last: Option<ID3D12Resource>,
    earlier: Vec<ID3D12Resource>,
}

impl CardZeroSources {
    fn remember(&mut self, source: ID3D12Resource, keep_earlier: bool) {
        if !keep_earlier {
            self.last = Some(source);
            return;
        }
        let ptr = source.as_raw();
        if self.last.as_ref().is_some_and(|last| last.as_raw() == ptr)
            || self.earlier.iter().any(|old| old.as_raw() == ptr)
        {
            return;
        }
        if let Some(last) = self.last.replace(source) {
            self.earlier.push(last);
        }
    }
}

/// Keep prior sources if a clear used an uncached allocation or grew the cache.
fn keep_card_zero_sources() -> bool {
    crate::asked_for!("VICTORY_KEEP_CARD_ZERO_SOURCES")
}

/// [`SyncInputs`] read from the copies while the list is recorded.
struct LiveSync<'a> {
    host: &'a Host,
    dirty: &'a [CardDirty],
}

impl SyncInputs for LiveSync<'_> {
    fn zero(&self, i: usize) -> Option<(Vec<(usize, usize)>, ID3D12Resource)> {
        card_zero_plan(self.host, &self.dirty[i].0, &self.dirty[i].1)
    }

    fn meta(&self, i: usize) -> Option<(Option<BeforeHash>, u64)> {
        self.dirty[i].0.card_meta()
    }

    fn hash_size(&self, i: usize) -> u64 {
        self.dirty[i].0.card_hash_size()
    }
}

/// Records the sync of copies in the card's memory (`VICTORY_SUBMIT_FAST=1`'s
/// recording): zeroing of reused card memory, the sends, the rehash passes,
/// and with `join_sync` the transitions back to the common state. The list,
/// and the last source of zeros it copies from.
///
/// # Safety
/// The pair's last run has finished and nothing else records into it; live
/// buffers; `dirty` and `own` are the same submission's.
#[allow(clippy::too_many_arguments)]
unsafe fn record_card_sync(
    host: &Host,
    (allocator, list): &Prelude,
    bind: CardBind<'_>,
    phase: Option<(&GpuPhaseTimer, u32)>,
    dirty: &[CardDirty],
    whole: &[std::sync::Arc<crate::shadow::Shadow>],
    own: Option<send::Sends<'_>>,
    join_sync: bool,
    inputs: &impl SyncInputs,
) -> windows::core::Result<(ID3D12CommandList, CardZeroSources)> {
    use std::sync::Arc;
    let mut zero_sources = CardZeroSources::default();
    let keep_earlier = keep_card_zero_sources();
    // SAFETY: the caller's.
    let cmd = unsafe {
        allocator.Reset()?;
        list.Reset(allocator, None)?;
        if let Some((p, slot)) = phase {
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE);
        }
        let mut sent = Vec::new();
        let mut transitioned = Vec::new();
        let mut zeroed: Vec<*mut std::ffi::c_void> = Vec::new();
        for (i, (shadow, _)) in dirty.iter().enumerate() {
            let Some((gaps, zeros)) = inputs.zero(i) else {
                continue;
            };
            for &(a, b) in &gaps {
                list.CopyBufferRegion(&shadow.buffer, a as u64, &zeros, 0, (b - a) as u64);
            }
            zero_sources.remember(zeros, keep_earlier);
            zeroed.push(shadow.buffer.as_raw());
        }
        let hashed = |i: usize| inputs.meta(i).is_some_and(|(before, _)| before.is_some());
        if let Some(own) = own {
            own.record(host, list, dirty, |shadow| zeroed.contains(&shadow.buffer.as_raw()), hashed);
        }
        for (i, (shadow, ranges)) in dirty.iter().enumerate() {
            let Some((before, _)) = inputs.meta(i) else {
                continue;
            };
            let was_zeroed = zeroed.contains(&shadow.buffer.as_raw());
            if own.is_none() {
                let Some((staging, _, _)) = shadow.card_sides() else {
                    continue;
                };
                for &(a, b) in ranges {
                    list.CopyBufferRegion(&shadow.buffer, a as u64, staging, shadow.staging_offset() + a as u64, (b - a) as u64);
                }
            }
            let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
            crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
            crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
            let need_read_transition = before.is_some()
                && ((own.is_none() && (!ranges.is_empty() || was_zeroed)) || (own.is_some() && ranges.is_empty() && was_zeroed));
            if need_read_transition {
                let raw = shadow.buffer.as_raw();
                if !transitioned.contains(&raw) {
                    transitioned.push(raw);
                    sent.push(transition(
                        &shadow.buffer,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ));
                }
            }
        }
        if !sent.is_empty() {
            list.ResourceBarrier(&sent);
        }
        if let Some((p, slot)) = phase {
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE + 1);
        }
        let batch_rehash = bind.batch.is_some();
        let mut batching: Option<bool> = None;
        if !batch_rehash {
            list.SetComputeRootSignature(bind.root);
            list.SetPipelineState(bind.pso);
            list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
        }
        let reuse = upcheck::reuse_card_recording();
        let mut spans = upcheck::RehashSpans::default();
        for (i, (shadow, ranges)) in dirty.iter().enumerate() {
            let whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
            if reuse && ranges.is_empty() && !whole {
                continue;
            }
            let (Some((Some(before), _)), size) = (inputs.meta(i), inputs.hash_size(i)) else {
                continue;
            };
            let joins = rehash_runs() || own.is_some();
            let runs = spans.build(reuse, whole, ranges, joins, true, |a, b| shadow.card_run(a, b));
            if runs.is_empty() {
                continue;
            }
            let pieces_sum: u64 = runs.iter().map(|r| u64::from(r.pieces)).sum();
            CARD_PASSES[1].fetch_add(pieces_sum, Ordering::Relaxed);
            if batch_rehash {
                let (batch_root, batch_pso) = bind.batch.unwrap();
                if batching != Some(true) {
                    list.SetComputeRootSignature(batch_root);
                    list.SetPipelineState(batch_pso);
                    list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
                    batching = Some(true);
                }
                list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                let mut idx = 0usize;
                let mut dispatches = 0u64;
                while idx < runs.len() {
                    let skew = runs[idx].skew;
                    let mut b = compare_batch::Batch::new(size as u32, skew, 0);
                    let mut pushed = 0usize;
                    while idx < runs.len() && runs[idx].skew == skew && b.push(runs[idx].first, runs[idx].pieces, 0) {
                        idx += 1;
                        pushed += 1;
                    }
                    if pushed > 0 {
                        let dwords = 4 + 4 * b.words[3];
                        list.SetComputeRoot32BitConstants(0, dwords, b.words.as_ptr().cast(), 0);
                        list.Dispatch(b.groups, 1, 1);
                        dispatches += 1;
                    } else {
                        // Oversized single run (> 65535 groups): a plain pass.
                        list.SetComputeRootSignature(bind.root);
                        list.SetPipelineState(bind.pso);
                        list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
                        list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                        list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                        batching = Some(false);
                        card_pass(list, &runs[idx], size as u32, 0, 0);
                        dispatches += 1;
                        idx += 1;
                        if idx < runs.len() {
                            list.SetComputeRootSignature(batch_root);
                            list.SetPipelineState(batch_pso);
                            list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
                            list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                            list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                            batching = Some(true);
                        }
                    }
                }
                CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
            } else {
                list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                for run in runs {
                    card_pass(list, run, size as u32, 0, 0);
                }
            }
        }
        if join_sync && let Some(own) = own {
            own.finish_to_common(list, dirty, &zeroed, hashed);
        }
        if let Some((p, slot)) = phase {
            let base = slot * GPU_PHASE_STRIDE;
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 2);
            list.ResolveQueryData(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base, 3, &p.readback, u64::from(base) * 8);
        }
        list.Close()?;
        list.cast()?
    };
    Ok((cmd, zero_sources))
}

/// What the compare of a range reads of its copy: `Shadow::card_meta` and
/// `Shadow::card_hash_size`.
type CardCheckMeta = (Option<(Option<BeforeHash>, u64)>, u64);

/// Records the compare of the compared ones of `ranges`, in their order
/// (`VICTORY_SUBMIT_FAST=1`'s recording). `meta` is what each range's copy
/// holds for it; `flown`: the compare stores the hashes it made.
///
/// # Safety
/// The pair's last run has finished and nothing else records into it; live
/// buffers; the ranges' results are reserved for this plan.
unsafe fn record_card_check(
    (allocator, list): &Prelude,
    bind: CardBind<'_>,
    phase: Option<(&GpuPhaseTimer, u32)>,
    ranges: &[CardRange],
    flown: bool,
    meta: impl Fn(&CardRange) -> CardCheckMeta,
) -> windows::core::Result<ID3D12CommandList> {
    // SAFETY: the caller's.
    unsafe {
        allocator.Reset()?;
        list.Reset(allocator, None)?;
        if let Some((p, slot)) = phase {
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE + 3);
        }
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        }]);
        let mut ranges = ranges.iter().filter(|r| r.compared).peekable();
        let mut batching = None;
        let reuse = upcheck::reuse_card_recording();
        let mut bindings = upcheck::CheckBindings::default();
        while let Some(r) = ranges.next() {
            let Some((card, before, size)) = bindings.meta(reuse, card_key(&r.shadow), || {
                let (Some((Some(before), _)), size) = meta(r) else {
                    return None;
                };
                Some((r.shadow.buffer_gpu(), before.gpu_address(), size as u32))
            }) else {
                continue;
            };
            let mode = if flown && !r.picked { 2 } else { 1 };
            let batch = bind.batch.map(|_| compare_batch::take(r, &mut ranges, size, mode));
            let use_batch = batch.as_ref().is_some_and(|batch| batch.words[3] >= 1);
            if batching != Some(use_batch) {
                let (root, pso) = if use_batch {
                    let (root, pso) = bind.batch.unwrap();
                    (root, pso)
                } else {
                    (bind.root, bind.pso)
                };
                list.SetComputeRootSignature(root);
                list.SetPipelineState(pso);
                list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
                batching = Some(use_batch);
                bindings.new_root();
            }
            let (bind_card, bind_before) = bindings.bind(reuse, card, before);
            if bind_card {
                list.SetComputeRootShaderResourceView(1, card);
            }
            if bind_before {
                list.SetComputeRootUnorderedAccessView(2, before);
            }
            if let Some(batch) = batch.filter(|_| use_batch) {
                let dwords = 4 + 4 * batch.words[3];
                list.SetComputeRoot32BitConstants(0, dwords, batch.words.as_ptr().cast(), 0);
                list.Dispatch(batch.groups, 1, 1);
            } else {
                card_pass(list, &r.span, size, r.at, mode);
            }
            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
        }
        if let Some((p, slot)) = phase {
            let base = slot * GPU_PHASE_STRIDE + 3;
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1);
            list.ResolveQueryData(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base, 2, &p.readback, u64::from(base) * 8);
        }
        list.Close()?;
        list.cast()
    }
}

/// [`SyncInputs`] as they were read once, in order: what the sender's
/// recording of the sync reads instead of the copies.
#[derive(Default)]
struct FrozenInputs {
    zeros: Vec<Option<(Vec<(usize, usize)>, ID3D12Resource)>>,
    metas: Vec<Option<(Option<BeforeHash>, u64)>>,
    hash_sizes: Vec<u64>,
}

impl FrozenInputs {
    /// Reads `live` for `n` copies as the wave's recording does: every
    /// zeroing first (each one-shot flag taken exactly once), then what each
    /// copy holds.
    fn read(live: &impl SyncInputs, n: usize) -> Self {
        Self {
            zeros: (0..n).map(|i| live.zero(i)).collect(),
            metas: (0..n).map(|i| live.meta(i)).collect(),
            hash_sizes: (0..n).map(|i| live.hash_size(i)).collect(),
        }
    }

    /// Keep the distinct sources that the sender's list may copy from.
    fn zero_sources(&self) -> CardZeroSources {
        let mut sources = CardZeroSources::default();
        for (_, zeros) in self.zeros.iter().flatten() {
            sources.remember(zeros.clone(), true);
        }
        sources
    }
}

impl SyncInputs for FrozenInputs {
    fn zero(&self, i: usize) -> Option<(Vec<(usize, usize)>, ID3D12Resource)> {
        self.zeros.get(i).cloned().flatten()
    }

    fn meta(&self, i: usize) -> Option<(Option<BeforeHash>, u64)> {
        self.metas.get(i).cloned().flatten()
    }

    fn hash_size(&self, i: usize) -> u64 {
        self.hash_sizes.get(i).copied().unwrap_or(0)
    }
}

/// A copy's key in [`StagedCard::check_metas`]: its address, which no other
/// copy has while the frozen ranges hold it.
fn card_key(shadow: &std::sync::Arc<crate::shadow::Shadow>) -> usize {
    std::sync::Arc::as_ptr(shadow) as usize
}

/// `read` of the first item with each distinct key, once, by key.
fn read_once<K: std::hash::Hash + Eq, T, V>(items: impl Iterator<Item = (K, T)>, mut read: impl FnMut(T) -> V) -> std::collections::HashMap<K, V> {
    let mut out = std::collections::HashMap::new();
    for (key, item) in items {
        out.entry(key).or_insert_with(|| read(item));
    }
    out
}

/// What the submitting thread takes for the sender's recording before the
/// wave ([`card_record_sender_on`]): what only it may read or take now.
struct StagedCard {
    /// By dirty index.
    sync: FrozenInputs,
    /// The compared ranges, in their order, and what their copies hold for
    /// the compare (by copy).
    checks: Vec<CardRange>,
    check_metas: std::collections::HashMap<usize, CardCheckMeta>,
}

impl StagedCard {
    /// Read as the wave's recording reads them; the zero flags are taken
    /// here instead of there.
    fn take(host: &Host, dirty: &[CardDirty], ranges: &[CardRange]) -> Self {
        let sync = FrozenInputs::read(&LiveSync { host, dirty }, dirty.len());
        let checks: Vec<CardRange> = ranges.iter().filter(|r| r.compared).cloned().collect();
        let check_metas = read_once(checks.iter().map(|r| (card_key(&r.shadow), r)), |r: &CardRange| {
            (r.shadow.card_meta(), r.shadow.card_hash_size())
        });
        Self { sync, checks, check_metas }
    }
}

/// The sync list the sender records: everything it reads, owned.
struct FrozenSync {
    pair: Prelude,
    dirty: Vec<CardDirty>,
    whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    sends: send::Layout,
    inputs: FrozenInputs,
}

/// The compare list the sender records: everything it reads, owned.
struct FrozenCheck {
    pair: Prelude,
    ranges: Vec<CardRange>,
    metas: std::collections::HashMap<usize, CardCheckMeta>,
    flown: bool,
}

/// A submission's card lists for the sender to record
/// ([`card_record_sender_on`]). The pairs are clones of those the plan holds
/// (`CardPlan::lists`), which go back to their pools only in
/// `Host::card_done`, after the flight has landed.
struct FrozenCard {
    bind: CardBindings,
    sync: Option<FrozenSync>,
    check: Option<FrozenCheck>,
    /// The slots of the submission's lists reserved for them (`Host::submit`).
    sync_at: Option<usize>,
    check_at: Option<usize>,
}

// SAFETY: D3D12 objects (free-threaded) and copies kept alive by their `Arc`s;
// the pairs are recorded by one thread, the one that owns this.
unsafe impl Send for FrozenCard {}

/// Puts a submission's sync of copies in the card's memory first in `lists`
/// (`VICTORY_SYNC_JOIN=1`: it runs strictly before `card_steps` and the
/// title's lists without an `ExecuteCommandLists` boundary of its own),
/// moving `firsts` behind it, and its compare last. `Some(None)`: a slot
/// reserved for the list the sender records ([`FrozenCard`]). Where the two
/// went.
fn place_card_lists<T>(
    lists: &mut Vec<Option<T>>,
    firsts: &mut [usize],
    sync: Option<Option<T>>,
    check: Option<Option<T>>,
) -> (Option<usize>, Option<usize>) {
    let sync_at = sync.map(|sync| {
        lists.insert(0, sync);
        firsts.iter_mut().for_each(|first| *first += 1);
        0
    });
    let compare_at = check.map(|check| {
        let at = lists.len();
        lists.push(check);
        at
    });
    (sync_at, compare_at)
}

/// Whether `at` is a reserved, still empty slot of `lists`.
fn free_slot<T>(lists: &[Option<T>], at: Option<usize>) -> Result<usize, &'static str> {
    let at = at.ok_or("no slot was reserved for it")?;
    match lists.get(at) {
        None => Err("its slot is past the lists"),
        Some(Some(_)) => Err("its slot holds a list already"),
        Some(None) => Ok(at),
    }
}

/// Checks both slots before anything is recorded: each recorder planned has
/// a slot of its own, empty.
fn card_slots_ok<T>(lists: &[Option<T>], sync: Option<Option<usize>>, check: Option<Option<usize>>) -> Result<(), String> {
    let sync = sync.map(|at| free_slot(lists, at)).transpose().map_err(|e| format!("the sync of copies in the card's memory: {e}"))?;
    let check = check
        .map(|at| free_slot(lists, at))
        .transpose()
        .map_err(|e| format!("the compare of copies in the card's memory: {e}"))?;
    if sync.is_some() && sync == check {
        return Err("the sync and the compare of copies in the card's memory were given one slot".into());
    }
    Ok(())
}

impl FrozenCard {
    /// Records the sync, then the compare, into their slots of `lists`. An
    /// error leaves the lists unfit to send: the caller ends the run.
    fn record_into(&self, host: &Host, lists: &mut [Option<ID3D12CommandList>]) -> Result<(), String> {
        card_slots_ok(lists, self.sync.as_ref().map(|_| self.sync_at), self.check.as_ref().map(|_| self.check_at))?;
        let bind = self.bind.bind();
        if let Some(sync) = &self.sync {
            // SAFETY: the plan took the pair from its pool and gives it back
            // only after the flight has landed; this thread alone records it.
            // The buffers are held by the plan and by `sync`.
            let (cmd, _) = unsafe {
                record_card_sync(host, &sync.pair, bind, None, &sync.dirty, &sync.whole, Some(sync.sends.sends()), true, &sync.inputs)
            }
            .map_err(|e| format!("host copies in the card's memory could not be brought up to date (on the sender, {e})"))?;
            lists[self.sync_at.unwrap_or_default()] = Some(cmd);
        }
        if let Some(check) = &self.check {
            let meta = |r: &CardRange| check.metas.get(&card_key(&r.shadow)).cloned().unwrap_or((None, 0));
            // SAFETY: as for the sync; the results were reserved by the plan.
            let cmd = unsafe { record_card_check(&check.pair, bind, None, &check.ranges, check.flown, meta) }
                .map_err(|e| format!("the compare of host copies in the card's memory could not be recorded (on the sender, {e})"))?;
            lists[self.check_at.unwrap_or_default()] = Some(cmd);
        }
        Ok(())
    }
}

/// The copies a plan keeps alive, and with `keep` the dirty list itself, for
/// the sender's recording ([`FrozenSync`]).
fn card_synced(dirty: Vec<CardDirty>, keep: bool) -> (Vec<std::sync::Arc<crate::shadow::Shadow>>, Vec<CardDirty>) {
    if keep {
        (dirty.iter().map(|(shadow, _)| shadow.clone()).collect(), dirty)
    } else {
        (dirty.into_iter().map(|(shadow, _)| shadow).collect(), Vec::new())
    }
}

/// The memory a plan keeps, and with `split` where the sends lie in it, for
/// the sender's recording ([`FrozenSync`]).
fn card_sends(own: Option<send::Own>, split: bool) -> (Option<send::Memory>, Option<send::Layout>) {
    match own {
        Some(own) if split => {
            let (memory, layout) = own.into_parts();
            (Some(memory), Some(layout))
        }
        own => (own.map(send::Own::memory), None),
    }
}

struct CardPlan {
    /// (`VICTORY_CARD_RECORD_SENDER=1`) The lists the sender records, until
    /// `Host::submit` gives them to it.
    frozen: Option<FrozenCard>,
    ranges: Vec<CardRange>,
    /// (`VICTORY_SYNC_JOIN=1`) `card_sync` list prepended to the submission's
    /// `ExecuteCommandLists` instead of submitted separately.
    sync: Option<ID3D12CommandList>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    sends: Option<send::Memory>,
    /// Zero sources kept alive while the GPU clears reused pooled card buffers.
    _zeros: CardZeroSources,
    /// (`VICTORY_GPU_PHASE_TIME=1`) `(ring_slot, has_sync, has_check)`.
    phase_slot: Option<(u32, bool, bool)>,
    #[cfg(feature = "diagnostics")]
    no_store: no_store::Predicted,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory
    /// (destination, source, bytes), how the card could bring the bytes
    /// instead, and the bytes the title declared (more than are copied for
    /// a table constant buffer cut at 64 KiB): whether the fill may go on
    /// without waiting for flights is decided on those ([`read_blocked`]).
    Fill(usize, usize, usize, Option<card_steps::FillTo>, usize),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

#[derive(Default)]
pub(crate) struct ConstantFillPoint {
    serial: u64,
    guest_serial: u64,
    next_step: usize,
    tail_len: usize,
}

impl ConstantFillPoint {
    fn at(serial: u64, d: &Deferred) -> Self {
        let steps = &d.copies;
        let guest_serial = d.constant_guest_writes;
        // defer_copy can extend the last step after the table was checked.
        match steps.last() {
            Some(Step::Copy(_, _, len)) => Self { serial, guest_serial, next_step: steps.len() - 1, tail_len: *len },
            _ => Self { serial, guest_serial, next_step: steps.len(), tail_len: 0 },
        }
    }
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    constant_producers: constants::Producers,
    constant_guest_writes: u64,
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Front refreshes gathered when this recording was closed.
    closed_front: Option<(usize, std::sync::Arc<ListFront>)>,
    uploads: Vec<ID3D12Resource>,
    /// Power-of-two upload buffers returned to `UPLOAD_POOL` on list reset/drop.
    pooled_uploads: Vec<(ID3D12Resource, usize, u64, bool)>,
    /// Standalone upload footprints kept through this list's fence (movie planes).
    plane_uploads: Vec<(Chunk, u64)>,
    /// Title textures whose upload the list's prelude records if the check at
    /// submission finds it due (`crate::texture::prelude_uploads`).
    prelude_uploads: Vec<crate::texture::PreludeUpload>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// Deduplication set of raw COM pointers already pushed via `HostList::keep`
    /// (`VICTORY_LIST_REUSE_FAST=1`).
    kept_ptrs: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    gpu_written: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Every range declared written since the reset, with whether through an entry with no store.
    #[cfg(feature = "diagnostics")]
    no_store: no_store::Notes,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    textures: crate::fast::Set<usize>,
    /// Builder writes and small-buffer copy-backs requested since the last reset.
    builder_memory: std::collections::HashSet<BuilderMemoryUse>,
    /// Last GPU source copied into each aliased host texture in this list.
    texture_aliases: crate::fast::Map<usize, usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    lighting_probes: Vec<crate::ambient::probe::Report>,
    light_serials: Vec<crate::ambient::surfaces::Stamp>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Class 3 priority fast-lane readback targets (`GetBVHCompactedSize`, etc.):
    /// `(shadow, offset, len)` fetched on `FastCopy` ahead of bulk `relay`.
    priority_readbacks: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
    /// The title memory the `Step::Run`s of `copy_memory` write (address,
    /// bytes), noted for [`count_kept_under_flights`] alone.
    memory_copies: Vec<(usize, usize)>,
}

impl Deferred {
    fn first_builder_memory_use(&mut self, key: BuilderMemoryUse) -> bool {
        self.builder_memory.insert(key)
    }

    /// Title memory updated when these texture readbacks land.
    fn readback_ranges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.backs
            .iter()
            .map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row))
            .chain(self.texture_backs.iter().map(crate::texback::Back::range))
    }

    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    fn title_written(&mut self) {
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
    }

    /// (`VICTORY_SUBMIT_FAST=1`) Resets all deferred state in place while
    /// preserving Vec/HashSet/HashMap capacities across list resets (~205/frame).
    fn clear_reuse(&mut self) {
        self.constant_producers = Default::default();
        self.constant_guest_writes = 0;
        self.copies.clear();
        self.closed_front = None;
        if self.copies.capacity() > 4096 {
            self.copies.shrink_to(1024);
        }
        if !self.uploads.is_empty() {
            ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
            ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
            self.uploads.clear();
            self.upload_bytes = 0;
        }
        if !self.pooled_uploads.is_empty() {
            recycle_pooled_uploads(std::mem::take(&mut self.pooled_uploads));
        }
        if !self.plane_uploads.is_empty() {
            give_chunks(std::mem::take(&mut self.plane_uploads));
        }
        self.prelude_uploads.clear();
        self.kept.clear();
        if self.kept.capacity() > 2048 {
            self.kept.shrink_to(512);
        }
        self.kept_ptrs.clear();
        self.bound.clear();
        self.refreshed.clear();
        self.gpu_written.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.no_store = Default::default();
        }
        self.filled.clear();
        self.textures.clear();
        self.builder_memory.clear();
        self.texture_aliases.clear();
        self.writes.clear();
        self.backs.clear();
        self.lighting_probes.clear();
        self.light_serials.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        self.priority_readbacks.clear();
        self.budget_zeroed = false;
        self.indirect_readable = 0;
        self.memory_copies.clear();
    }

    /// (`VICTORY_LIST_REUSE_FAST=1`) Resets deferred state in place, skipping
    /// `constant_producers` teardown when unused, preserving upload/plane Vec
    /// capacities, and bounding oversized hash tables so small lists do not
    /// repeatedly memset huge bucket tables.
    fn clear_reuse_v2(&mut self, had_constant_producers: bool) {
        if had_constant_producers {
            self.constant_producers = Default::default();
        }
        self.constant_guest_writes = 0;
        self.copies.clear();
        self.closed_front = None;
        if self.copies.capacity() > 4096 {
            self.copies.shrink_to(1024);
        }
        if !self.uploads.is_empty() {
            ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
            ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
            self.uploads.clear();
            self.upload_bytes = 0;
        }
        if !self.pooled_uploads.is_empty() {
            recycle_pooled_uploads_from(&mut self.pooled_uploads);
        }
        if !self.plane_uploads.is_empty() {
            give_chunks_from(&mut self.plane_uploads);
        }
        self.prelude_uploads.clear();
        self.kept.clear();
        if self.kept.capacity() > 2048 {
            self.kept.shrink_to(512);
        }
        Self::clear_bounded_set(&mut self.kept_ptrs);
        Self::clear_bounded_set(&mut self.bound);
        Self::clear_bounded_set(&mut self.refreshed);
        Self::clear_bounded_set(&mut self.gpu_written);
        #[cfg(feature = "diagnostics")]
        {
            self.no_store = Default::default();
        }
        Self::clear_bounded_map(&mut self.filled);
        Self::clear_bounded_set(&mut self.textures);
        Self::clear_bounded_set(&mut self.builder_memory);
        Self::clear_bounded_map(&mut self.texture_aliases);
        self.writes.clear();
        self.backs.clear();
        self.lighting_probes.clear();
        self.light_serials.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        self.priority_readbacks.clear();
        self.budget_zeroed = false;
        self.indirect_readable = 0;
        self.memory_copies.clear();
    }

    #[inline]
    fn clear_bounded_set<T: Eq + std::hash::Hash, S: std::hash::BuildHasher>(set: &mut std::collections::HashSet<T, S>) {
        if !set.is_empty() {
            set.clear();
        }
        if set.capacity() > 1024 {
            set.shrink_to(256);
        }
    }

    #[inline]
    fn clear_bounded_map<K: Eq + std::hash::Hash, V, S: std::hash::BuildHasher>(map: &mut std::collections::HashMap<K, V, S>) {
        if !map.is_empty() {
            map.clear();
        }
        if map.capacity() > 1024 {
            map.shrink_to(256);
        }
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.plane_uploads));
        recycle_pooled_uploads(std::mem::take(&mut self.pooled_uploads));
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1`; off by default, and off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The relay's first stage (`VICTORY_RELAY=1`; off by default; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// Whether the pieces the relay fetches from the card's memory come over the
/// card's copy queue (`VICTORY_RELAY_COPY=1`) and not over the queue that
/// draws.
///
/// On the drawing queue a fetch runs behind whatever was sent meanwhile,
/// and with the relay that is most of a frame: the thread that lands flights
/// stood 48 ms of a 120 ms frame waiting for seven fetches of 94 MB in all,
/// a few milliseconds of copying, and everything that waits for a landing
/// (the title's fences, reads of memory flights may write) waited with it.
///
/// What changes: the fetch runs when its flights are done and beside later
/// submissions, so of the sends of title bytes it is only known to have run
/// behind those its own flights ran behind (`CardPlan::sent_as`). Bytes sent
/// later are left out of the merge (`Shadow::card_merge_relay`): they are
/// the title's, newer than what the flights wrote. A later flight's bytes
/// may be in what is fetched, as before.
fn relay_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_COPY").is_some_and(|v| v == "1"))
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Of the line's things in order (a flight: the value signalled on the
/// host's fence behind it; a write or a signal behind a flight: `None`):
/// how many, from the front, can be landed when the card has reached
/// `completed`: everything ahead of the first flight it has not run. A
/// later flight never lands before an earlier one, and what follows a
/// flight (its bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<u64>], completed: u64) -> usize {
    // D3D12 returns `u64::MAX` from `ID3D12Fence::GetCompletedValue()` on
    // device removal; never treat a removed device as having completed flights.
    if completed == u64::MAX {
        return 0;
    }
    line.iter().position(|f| f.is_some_and(|f| f > completed)).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range, in order: all
/// of them flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> Vec<(usize, u32)> {
    let mut pieces: Vec<(usize, u32)> = flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    pieces
}

#[cfg(test)]
mod relay_tests {
    use super::{flagged_pieces, landable};

    /// Two flights and what follows each: nothing of the second lands
    /// before the card has run it, and nothing behind a flight lands
    /// before the flight.
    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        // Flight (fence 5), its write, a signal, flight (fence 6), its write.
        let line = [Some(5), None, None, Some(6), None];
        assert_eq!(landable(&line, 4), 0);
        assert_eq!(landable(&line, 5), 3);
        assert_eq!(landable(&line, 6), 5);
        assert_eq!(landable(&line, u64::MAX - 1), 5);
        assert_eq!(landable(&line, u64::MAX), 0);
        // Signals with no flight ahead land at once; behind one they wait.
        assert_eq!(landable(&[None, None], 0), 2);
        assert_eq!(landable(&[None, Some(9), None], 8), 1);
        assert_eq!(landable(&[], 3), 0);
        // After the first three landed, the rest when its turn comes.
        assert_eq!(landable(&line[3..], 5), 0);
        assert_eq!(landable(&line[3..], 6), 2);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
    })
}

/// Whether a submission with bottom-of-pipe writes may fly
/// (`VICTORY_LATE_WAIT_WRITES=0`: it is settled as soon as it is sent, so
/// the title is told at once, as before; for telling a title that polls
/// such a value from one that does not).
fn late_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LATE_WAIT_WRITES").is_none_or(|v| v != "0"))
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    own: Option<card_steps::Taken>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
}

/// A submission on the card that has not been waited for ([`late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    texture_back_ranges: Vec<(usize, usize)>,
}

/// One thing in the line of what waits for the card, in order.
// A flight is far larger than the other variants; boxing it would add an
// allocation per flight on the submission path, so it stays inline.
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what, bytes.
    Write(usize, crate::queue::Written, usize),
    /// A fence (its address) signalled behind the flights before it.
    Signal(usize, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`relay`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
    /// With [`relay`]: how the thread that lands flights died, once it has
    /// ([`relay_died`]).
    relay_gone: Option<String>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line {
    line: Vec::new(),
    written: Vec::new(),
    lists: 0,
    target: 0,
    settling: false,
    poke: false,
    landed: Vec::new(),
    in_hand: Vec::new(),
    landing: Vec::new(),
    relay_gone: None,
});
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(crate) const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_WRITES: usize = 9;
const WHY_FENCE: usize = 10;

/// The reason a settle was waited for, in words: the `WHY_` places above, as a
/// crash report needs them. A number there helps nobody: `why 6` is a read of
/// title memory, and that is the thing to say.
fn why_name(why: usize) -> &'static str {
    match why {
        WHY_SYNC => "a synchronous submission, a present or the sweep",
        WHY_CARD_DONE => "the card was done",
        WHY_VALUE => "a memory value",
        WHY_STALE => "title memory changed under shader writes",
        WHY_READ => "title memory read",
        WHY_RUN => "a step of ours",
        WHY_MOST => "lists in the air",
        WHY_WRITES => "title memory written",
        WHY_FENCE => "a blocking fence wait",
        _ => "another reason",
    }
}

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    if submit_fast() || crate::asked_for!("VICTORY_RANGE_COMPACT") {
        compact_sorted_ranges(ranges);
        return;
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Fuse sorted intervals in their existing allocation.
fn compact_sorted_ranges(ranges: &mut Vec<(usize, usize)>) {
    ranges.dedup_by(|next, kept| {
        if next.0 > kept.1 {
            return false;
        }
        kept.1 = kept.1.max(next.1);
        true
    });
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let (written, copies) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), card_steps::copies(&line))
    };
    blocked_by(&written, runs, true).or_else(|| card_steps::copied_read(&copies, runs).then_some(WHY_READ))
}

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`VICTORY_FILL_TITLE=1`; off by default).
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    fill_title() && len <= SMALL && (crate::watch::written_since_taken(src, len) || !crate::watch::landed_lately(src, len, 600))
}

/// `VICTORY_FILL_TITLE=1` ([`fill_is_titles`]); in tests, a thread's own
/// setting ([`FILL_TITLE_HERE`]) when it has one.
fn fill_title() -> bool {
    #[cfg(test)]
    if let Some(on) = FILL_TITLE_HERE.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_TITLE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`fill_title`] on this thread, as `VICTORY_FILL_TITLE` would set it.
    static FILL_TITLE_HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Diagnostics: the waits for flights, by what waited, why it was not done
/// on the card ([`card_steps`]), its bytes, and the declared write it lies
/// in (start, bytes).
#[cfg(feature = "diagnostics")]
type Blamed = (&'static str, &'static str, usize, usize, usize);
/// How often and how long, and the address the last one read.
#[cfg(feature = "diagnostics")]
static BLAME: Mutex<Option<std::collections::HashMap<Blamed, (u64, u64, usize)>>> = Mutex::new(None);
/// What the wait that comes next is for, and why not on the card.
#[cfg(feature = "diagnostics")]
static BLAMED: Mutex<(Option<(Blamed, usize)>, &'static str)> = Mutex::new((None, ""));

/// Diagnostics: shader writes declared over a megabyte or more: the range
/// (from, to) and what declares it ([`wide_write`]): how often, and its
/// shaders.
#[cfg(feature = "diagnostics")]
static WIDE_WRITES: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, String)>>> = Mutex::new(None);

/// Diagnostics: a draw or dispatch declares that it writes `len` bytes at
/// `address`, through a root view of `pipeline`, a view in a table (0) or a
/// raw address (1).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_write(address: u64, len: u64, pipeline: usize) {
    if len < 1 << 20 {
        return;
    }
    let mut all = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry((address as usize, (address + len) as usize, pipeline))
        .or_insert_with(|| {
            let shaders = match pipeline {
                0 => "a view in a table".into(),
                1 => "a raw address".into(),
                p => crate::pipeline::host_pipeline(p as crate::object::This).map_or_else(String::new, |p| {
                    p.stages.iter().map(|s| s.shader.hash.to_string()).collect::<Vec<_>>().join("+")
                }),
            };
            (0, shaders)
        });
    e.0 += 1;
}

#[cfg(feature = "diagnostics")]
fn blame(kind: &'static str, written: &[(usize, usize)], at: usize, len: usize) {
    let i = written.partition_point(|r| r.1 <= at);
    let (from, to) = written.get(i).copied().unwrap_or((0, 0));
    let mut blamed = BLAMED.lock().unwrap_or_else(|e| e.into_inner());
    let why = blamed.1;
    blamed.0 = Some(((kind, why, len, from, to - from), at));
}

/// Why [`card_steps`] left the submission to the wait that comes next.
#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *BLAMED.lock().unwrap_or_else(|e| e.into_inner()) = (None, why);
}

/// The wait that comes next is for these ranges ([`stale_under_flights`]).
#[cfg(feature = "diagnostics")]
fn blame_stale(stale: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)]) {
    if let Some((shadow, from, _)) = stale.first() {
        let (start, len) = shadow.span();
        let key = ("title memory changed under shader writes", crate::shadow::stale_why(), 0, start as usize, len as usize);
        BLAMED.lock().unwrap_or_else(|e| e.into_inner()).0 = Some((key, *from));
    }
}

/// The wait for what [`blame`] last named, or a wait of another reason than
/// title memory read, took `us`.
#[cfg(feature = "diagnostics")]
fn blamed(why: usize, us: u64) {
    let (named, refused) = std::mem::take(&mut *BLAMED.lock().unwrap_or_else(|e| e.into_inner()));
    let (key, at) = match (why, named) {
        (WHY_READ | WHY_STALE, Some(named)) => named,
        (WHY_READ, None) => (("a host copy of what a copy done on the card wrote", refused, 0, 0, 0), 0),
        _ => {
            let kind = match why {
                WHY_SYNC => "a synchronous submission, a present or the sweep",
                WHY_VALUE => "a memory value",
                WHY_STALE => "title memory changed under shader writes",
                WHY_RUN => "a step of ours",
                WHY_MOST => "lists in the air",
                WHY_FENCE => "a blocking fence wait",
                _ => "another reason",
            };
            ((kind, "", 0, 0, 0), 0)
        }
    };
    let mut all = BLAME.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry(key).or_default();
    *e = (e.0 + 1, e.1 + us, at);
}

/// For the frame-rate line: the five that waited longest.
#[cfg(feature = "diagnostics")]
fn log_blame(frames: f64) {
    let all = BLAME.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let wide = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, (_, us, _))| std::cmp::Reverse(*us));
    for ((kind, why, len, from, size), (n, us, at)) in all.into_iter().take(5) {
        // The passes that declare it written, the ones that do so most.
        let mut passes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for ((a, b, _), (n, shaders)) in &wide {
            if *a < at + len && at < *b {
                *passes.entry(shaders).or_default() += n;
            }
        }
        let mut passes: Vec<(&str, u64)> = passes.into_iter().collect();
        passes.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        let passes: Vec<String> =
            passes.into_iter().take(5).map(|(shaders, n)| format!("{shaders} {:.1}x", n as f64 / frames)).collect();
        tracing::info!(
            "waited for flights, per frame: {:.1} ms in {:.2} waits for {kind} +{len:#x} (last at {at:#x}), in shader writes declared \
             over {from:#x}+{size:#x} (declared per frame over a megabyte or more there, by shader: {}){}{why}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            passes.join(", "),
            match (why.is_empty(), kind) {
                (true, _) => "",
                (_, "title memory changed under shader writes") => "; not put in under them: ",
                _ => "; not done on the card: ",
            },
        );
    }
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`,
/// of a range the title declared `declared` bytes long: what is read decides
/// whether a flight touches it, the declared length whether it may go on
/// all the same ([`fill_is_titles`]).
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize, declared: usize) -> bool {
    touches(written, src, src + len) && !fill_is_titles(src, declared)
}

/// Whether they stop a title buffer copy, and if so whether by its source.
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> Option<bool> {
    let read = read_blocked(written, src, len, len);
    (read || touches(written, dst, dst + len)).then_some(read)
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    // Destinations of copies at their place, if a step reads them.
    let mut placed: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a buffer copy's source", written, src, len);
                            } else {
                                blame("a buffer copy's destination", written, dst, len);
                            }
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len, _, declared) => {
                    if read_blocked(written, src, len, declared) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a fill of upload memory", written, src, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a texture", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                &Step::Plane((at, len), _) => {
                    if touches(written, at, at.saturating_add(len)) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a movie plane", written, at, len);
                        }
                        return Some(WHY_READ);
                    }
                }
                Step::Run(_) => return Some(WHY_RUN),
                Step::Placed(p) => match p.waits(written) {
                    place::Waits::No => {}
                    place::Waits::ForReaders => placed.push((p.dst, p.dst + p.len)),
                    place::Waits::Yes => {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a buffer copy at its place", written, p.src, p.len);
                        }
                        return Some(WHY_READ);
                    }
                },
                Step::Refresh(..) | Step::GpuWrite(..) | Step::Host(..) => {}
            }
        }
    }
    (!placed.is_empty() && place::read_by(runs, placed)).then_some(WHY_READ)
}

/// Counts the times the host copy that title memory or a title texture has
/// may have become another one: a copy of a buffer or a window made or let
/// go, a title buffer registered or released, a texture's host copy made
/// or let go ([`HostList::reads_epoch`]).
static COPIES_CHANGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The host copy some view shows may be another one from here on.
pub(crate) fn copies_changed() {
    COPIES_CHANGED.fetch_add(1, Ordering::Release);
}

/// Monotonic generation bumped whenever host buffer copies are created or dropped.
#[allow(dead_code)]
pub(crate) fn copies_epoch() -> u64 {
    COPIES_CHANGED.load(Ordering::Acquire)
}

/// Monotonic generation bumped ONLY when an existing host buffer `Shadow` copy
/// is dropped, removed, swept, or overwritten — used by `ListViews` so creating
/// unrelated new buffers/textures does not wipe cached descriptors (`VICTORY_SUBMIT_FAST=1`).
static COPIES_INVALIDATED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static LOOSE_OVERLAP_EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn copies_invalidated() {
    COPIES_INVALIDATED.fetch_add(1, Ordering::Release);
}

pub(crate) fn copies_invalidated_epoch() -> u64 {
    COPIES_INVALIDATED.load(Ordering::Acquire)
}

pub(crate) fn loose_overlap_invalidated() {
    LOOSE_OVERLAP_EPOCH.fetch_add(1, Ordering::Release);
}

pub(crate) fn loose_overlap_epoch() -> u64 {
    LOOSE_OVERLAP_EPOCH.load(Ordering::Acquire)
}

/// Since the last frame-rate line, ns of [`stale_under_flights`] looking
/// through the lists' refreshes for copies shaders may be writing.
static UNDER_SCAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    // Where each copy is in it, if shaders may be writing it (none begins to
    // while this runs): a frame has 20,000 refreshes of some 4,500 copies.
    let mut places: ByCopy<Option<usize>> = ByCopy::default();
    let scanning = std::time::Instant::now();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::Refresh(shadow, address, len) = step {
                let place = places.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| {
                    shadow.writes_pending().then(|| {
                        spans.push((shadow.clone(), *address, *address + *len));
                        spans.len() - 1
                    })
                });
                if let Some(i) = *place {
                    let s = &mut spans[i];
                    (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len));
                }
            }
        }
    }
    UNDER_SCAN.fetch_add(scanning.elapsed().as_nanos() as u64, Ordering::Relaxed);
    stale_of(spans)
}

/// Of `spans` (a copy shaders may be writing, and the span of what a
/// submission refreshes of it), those [`stale_under_flights`] answers.
fn stale_of(
    mut spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
    if late_exact() {
        // The title's bytes are put in beside the flights' writes; a
        // settle is still due where that could not be done. At most this
        // many changed runs go up to copies in the card's memory, each a
        // copy of its own there. With [`card_steps`] the pages of the
        // title's ring of constants come here too, which were waited for
        // before: hundreds of short runs each, at about 1.5 us a run.
        let mut runs_left = if card_steps::stage() > 0 { 4096 } else { 512 };
        spans.retain(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left));
        return spans;
    }
    spans.retain(|(shadow, from, to)| shadow.stale_under_writes(*from, *to - *from));
    spans
}

/// How many parts of submissions, and lists, the line's thread gives to the
/// host as one (`VICTORY_JOIN_PARTS=<n>`; off by default, 1; `VICTORY_JOIN_LISTS`,
/// 48).
///
/// The idea is fxceless/victory-fork's, commit 39731795 (GPL-3.0-or-later, as
/// this): the title's lists wait for memory values, which cuts a frame into
/// some 29 parts, each prepared on its own: the write watch asked, the heaps'
/// records, the title's bytes under the flights' writes, a list that sends
/// what changed and one that compares. (Run submit-1, the dorm, 12 of 28 parts
/// joined, eight at most: the thread works 51.4 ms a frame instead of 54.8, the
/// frame is 0.6 to 3 ms shorter.) What differs here: the parts are taken
/// off one queue's entries of the line (`crate::queue`), still go to the queue
/// in calls of their own, and everything they refresh is brought up to date in
/// front of the first ([`refresh_front`], without which a later part's title
/// bytes under an earlier part's declared writes would go missing).
pub(crate) fn joins() -> (usize, usize) {
    if ahead_of_writes() { joins_asked() } else { (1, 1) }
}

fn joins_asked() -> (usize, usize) {
    static MOST: OnceLock<(usize, usize)> = OnceLock::new();
    let of = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let (parts, lists) = *MOST.get_or_init(|| (of("VICTORY_JOIN_PARTS").unwrap_or(1).max(1), of("VICTORY_JOIN_LISTS").unwrap_or(48).max(1)));
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_JOIN_PARTS") {
        return (if on { 8 } else { 1 }, lists);
    }
    // (`VICTORY_AB` naming `VICTORY_JOIN_MORE`: 32 parts and 128 lists in
    // turn with what is set.)
    #[cfg(feature = "diagnostics")]
    if crate::ab::pick("VICTORY_JOIN_MORE") == Some(true) {
        return (32, 128);
    }
    (parts, lists)
}

/// Whether the part `next` can be prepared together with `ahead`, which goes
/// before it and has not been sent: nothing done on the CPU for it reads what
/// those give their shaders, write back or write when they are done, and it
/// changes no title memory that they read ([`Step::Copy`], [`Step::Run`]).
pub(crate) fn joinable<'a>(ahead: impl Iterator<Item = &'a HostList>, next: &[&HostList]) -> bool {
    if next.iter().any(|l| l.deferred().copies.iter().any(|s| matches!(s, Step::Copy(..) | Step::Run(_)))) {
        return false;
    }
    let ahead: Vec<&HostList> = ahead.collect();
    let mut written: Vec<(usize, usize)> = declared_writes(&ahead).into_iter().flat_map(|(_, ranges)| ranges).collect();
    for list in &ahead {
        let deferred = list.deferred();
        written.extend(deferred.writes.iter().map(|&(at, _, bytes)| (at, at + bytes)));
        written.extend(deferred.readback_ranges());
    }
    let mut joined = Vec::new();
    join_ranges(&mut joined, written);
    blocked_by(&joined, next, false).is_none()
}

/// Whether a bottom-of-pipe write of `list` meets `wait`.
pub(crate) fn will_meet(list: &HostList, wait: &crate::list::ValueWait) -> bool {
    let (address, bytes) = wait.place();
    // The last write there says.
    let deferred = list.deferred();
    let last = deferred.writes.iter().rev().find(|(at, _, n)| *at < address + bytes && address < *at + *n);
    matches!(last, Some((at, crate::queue::Written::Value(v), n)) if *at == address && *n >= bytes && wait.holds_for(*v))
}

/// Lists and the order they run in.
type Run<T> = (Vec<T>, Vec<usize>);

/// `order`'s first `cut` places and the rest, each with the lists they name;
/// as it was if a list is named on both sides.
fn split<T>(lists: Vec<T>, order: Vec<usize>, cut: usize) -> Result<[Run<T>; 2], Run<T>> {
    let (first, second) = order.split_at(cut);
    if first.is_empty() || second.is_empty() || first.iter().any(|i| second.contains(i)) {
        return Err((lists, order));
    }
    let behind: Vec<bool> = (0..lists.len()).map(|i| second.contains(&i)).collect();
    let place = |i: usize| behind[..i].iter().filter(|&&b| b == behind[i]).count();
    let orders = [first, second].map(|half| half.iter().map(|&i| place(i)).collect::<Vec<_>>());
    let mut halves: [Vec<T>; 2] = [Vec::new(), Vec::new()];
    for (list, behind) in lists.into_iter().zip(&behind) {
        halves[usize::from(*behind)].push(list);
    }
    let [a, b] = halves;
    let [x, y] = orders;
    Ok([(a, x), (b, y)])
}

/// A fence signal on a queue ([`late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: usize, value: u64) -> bool {
    if !late() {
        return false;
    }
    let mut line = line();
    if line.line.is_empty() && !line.settling {
        return false;
    }
    line.line.push(Late::Signal(fence, value));
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait`, which memory does not meet now ([`late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind that
/// flight, which is the order the wait asks for. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again.
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> bool {
    if let Some(met) = late_met_known(wait) {
        return met;
    }
    settle_now(WHY_VALUE);
    wait.met()
}

/// [`late_met`] without a wait for the card; `None`: it has to be waited for.
pub(crate) fn late_met_known(wait: &crate::list::ValueWait) -> Option<bool> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return Some(false);
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed.)
        let writes = line.in_hand.iter().map(|(at, what, n)| (at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Write(at, what, n) => Some((at, what, n)),
            _ => None,
        }));
        for (at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        return Some(true);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return Some(false);
        }
    }
    None
}

/// The number of the flight in the air whose bottom-of-pipe write meets
/// `wait` ([`late_met_known`]), for `two_queues`.
pub(crate) fn late_met_by(wait: &crate::list::ValueWait) -> Option<u64> {
    if !late() || wait.met() {
        return None;
    }
    let (address, bytes) = wait.place();
    let line = line();
    let mut flight = None;
    for item in &line.line {
        match item {
            Late::Run(f) => flight = Some(f.number),
            Late::Write(at, crate::queue::Written::Value(v), n) if *at == address && *n >= bytes && wait.holds_for(*v) => {
                return flight;
            }
            _ => {}
        }
    }
    None
}

/// Tiles were mapped on `queue`: counted for `two_queues` if it is the
/// host's direct queue.
pub(crate) fn tiles_mapped_on(queue: &ID3D12CommandQueue) {
    if two_queues::on() && host().is_some_and(|h| h.queue.as_raw() == queue.as_raw()) {
        two_queues::tiles_mapped();
    }
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    let landed: Vec<_> = {
        let mut line = line();
        let n = line.landed.len().saturating_sub(bury_lag() as usize);
        line.landed.drain(..n).collect()
    };
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

#[cfg(test)]
#[test]
fn host_fence_completion_rejects_removed_device() {
    assert!(!fence_reached(u64::MAX, 1));
    assert!(!fence_reached(6, 7));
    assert!(fence_reached(7, 7));
    assert!(fence_reached(8, 7));
}

/// Whether a fence's completed value shows `target` run. `u64::MAX` is not
/// a value the card reaches: it is what `GetCompletedValue` answers when the
/// device is gone.
fn fence_reached(completed: u64, target: u64) -> bool {
    completed != u64::MAX && completed >= target
}

/// Waits for `target` on `fence` and reports what went wrong instead of
/// carrying on.
///
/// # Safety
///
/// `event` is the calling thread's own, never closed while it waits.
unsafe fn wait_host_fence(fence: &ID3D12Fence, target: u64, event: HANDLE, context: &str) {
    // SAFETY: the caller's fence and event, alive for the whole wait.
    if let Err(e) = unsafe { fence.SetEventOnCompletion(target, event) } {
        fail(format_args!(
            "{context}: SetEventOnCompletion({target}) failed: {e}"
        ));
    }
    let status = unsafe { WaitForSingleObject(event, INFINITE) };
    if status != WAIT_OBJECT_0 {
        fail(format_args!("{context}: fence wait failed: {status:?}"));
    }
    let completed = unsafe { fence.GetCompletedValue() };
    if !fence_reached(completed, target) {
        fail(format_args!(
            "{context}: fence {completed} did not reach {target}"
        ));
    }
}

/// Tests: [`late_helper`] panics the next time it wakes with work (its
/// fixture, `host/alive_tests.rs`).
#[cfg(test)]
static HELPER_PANICS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The thread that settles the flights once the card has run them all
/// ([`late`]).
fn late_helper() {
    crate::cores::keep_late_on_fast_cores("victory-late-wait");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    let mut doing = Helping::Waiting;
    let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| late_helping(host, event, &mut doing)))
    else {
        return;
    };
    fail(format_args!(
        "the late helper thread, which settles submissions sent ahead (VICTORY_LATE_WAIT), died: it panicked: {}; it was \
         {doing}",
        panic_text(payload.as_ref())
    ));
}

/// What [`late_helper`] is doing, for the report if it dies.
#[derive(Clone, Copy)]
enum Helping {
    Waiting,
    Settling { flights: usize, target: u64 },
    Poked,
}

impl std::fmt::Display for Helping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Helping::Waiting => write!(f, "waiting for work"),
            Helping::Settling { flights, target } => {
                write!(f, "settling {flights} flight(s) in the air, the card to reach {target} on the host's fence")
            }
            Helping::Poked => write!(f, "answering a poke (the landed lists reset, what queues hold looked at)"),
        }
    }
}

/// [`late_helper`]'s loop, `doing` kept up to date; it never returns.
fn late_helping(host: &Host, event: HANDLE, doing: &mut Helping) {
    loop {
        *doing = Helping::Waiting;
        let target = {
            let mut line = line();
            loop {
                if line.poke {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    let flights = line.line.iter().filter(|l| matches!(l, Late::Run(_))).count();
                    break Some((line.target, flights));
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        *doing = match target {
            None => Helping::Poked,
            Some((target, flights)) => Helping::Settling { flights, target },
        };
        #[cfg(test)]
        if HELPER_PANICS.swap(false, Ordering::SeqCst) {
            panic!("test: the late helper panics, woken with work: {doing}");
        }
        let Some((target, _)) = target else {
            if relay_wake_early() {
                let mut helping = crate::timeline::span("helper: looking at what queues hold");
                crate::queue::release_held(false);
                helping.next("helper: landed lists reset and given back");
                land();
            } else {
                let mut helping = crate::timeline::span("helper: landed lists reset and given back");
                land();
                helping.next("helper: looking at what queues hold");
                crate::queue::release_held(false);
            }
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        #[cfg(feature = "diagnostics")]
        let _card = crate::timeline::card_wait(Some(target));
        // SAFETY: our fence and event.
        unsafe { wait_host_fence(&host.fence, target, event, "late helper") };
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
        crate::queue::release_held(false);
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            writes = late_writes(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    while !done(&line) {
        if let Some(text) =
            line.relay_gone.as_ref().map(|gone| {
                format!("{gone}; a wait for its landings (why {why}: {}) cannot end", why_name(why))
            })
        {
            drop(line);
            fail(format_args!("{text}"));
        }
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    /// With [`relay_copy`]: the card's copy queue, which `list` is for.
    queue: Option<ID3D12CommandQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// Pieces caught while a later flight was writing them.
    suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    had: crate::land::Had,
}

/// Tests: [`relay_worker`] panics the next time it takes things from the
/// line, before it lands them (the fixture in `host/alive_tests.rs`).
#[cfg(test)]
static RELAY_PANICS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The thread that lands flights ([`relay`]). However it ends, unwound by a
/// panic or returned, the run ends ([`relay_died`]).
fn relay_worker() {
    crate::cores::keep_late_on_fast_cores("victory-relay");
    let mut held = (0usize, 0u64, 0u64);
    let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| relay_lands(&mut held)));
    let how = match &ended {
        Ok(()) => "it returned: no host device or device removed".to_string(),
        Err(payload) => format!("it panicked: {}", panic_text(payload.as_ref())),
    };
    relay_died(&how, held);
}

/// A panic's message, if it has one.
fn panic_text(payload: &(dyn std::any::Any + Send)) -> &str {
    payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("(a panic with no text)")
}

/// Tests: [`relay_died`] marks the death and wakes the waiters, and then
/// the thread just ends, without `fail`.
#[cfg(test)]
static RELAY_DIES_QUIETLY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The thread that lands flights has ended: its death is marked in the line
/// under the line's lock, so a waiter ([`relay_wait`]) sees it before it
/// waits, or is waiting and woken here; then the run ends, nothing more
/// landed.
fn relay_died(how: &str, (items, first, last): (usize, u64, u64)) {
    let text = {
        let mut line = line();
        let flights: Vec<u64> = line
            .line
            .iter()
            .filter_map(|l| match l {
                Late::Run(flight) => Some(flight.number),
                _ => None,
            })
            .collect();
        let text = format!(
            "the relay thread, which lands submissions sent ahead (VICTORY_RELAY), died: {how}; in hand {items} of the \
             line's items (flights {first}..={last}), in the line {} more ({} flights, {}..={})",
            line.line.len(),
            flights.len(),
            flights.first().copied().unwrap_or(0),
            flights.last().copied().unwrap_or(0)
        );
        line.relay_gone = Some(text.clone());
        text
    };
    LINE_LANDED.notify_all();
    LINE_MOVED.notify_all();
    RELAY_MOVED.notify_all();
    #[cfg(test)]
    if RELAY_DIES_QUIETLY.load(Ordering::SeqCst) {
        return;
    }
    fail(format_args!("{text}"));
}

/// [`relay_worker`]'s loop, `held` kept up to date.
fn relay_lands(held: &mut (usize, u64, u64)) {
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<u64>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some(flight.fence),
                        _ => None,
                    })
                    .collect();
                // SAFETY: a plain query.
                let completed = unsafe { host.fence.GetCompletedValue() };
                if completed == u64::MAX {
                    tracing::error!("relay: host GPU fence returned u64::MAX (device removed); stopping relay");
                    return;
                }
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or(0));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => {
                let mut flights = items.iter().filter_map(|l| match l {
                    Late::Run(flight) => Some(flight.number),
                    _ => None,
                });
                let first = flights.next().unwrap_or(0);
                *held = (items.len(), first, flights.next_back().unwrap_or(first));
                #[cfg(test)]
                if RELAY_PANICS.swap(false, Ordering::SeqCst) {
                    panic!("test: the thread that lands flights panics, holding {} of the line's items", items.len());
                }
                host.relay_land(items, &mut fetch);
                *held = (0, 0, 0);
            }
            Err(target) => {
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host's fence and this thread's event.
                unsafe { wait_host_fence(&host.fence, target, event, "relay") };
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// [`relay`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards). In two steps:
/// what is to be looked through and what of it differs ([`RelayBack::look`],
/// which needs nothing that the fetch from the card's memory brings), and
/// the merge.
struct RelayBack {
    work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    found: Option<Vec<Vec<(usize, usize)>>>,
}

fn relay_hand_back(back: &[Declared]) -> RelayBack {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    RelayBack { work, found: None }
}

impl RelayBack {
    /// Looks the ranges through, once; its time counts as `stat`.
    fn look(&mut self, stat: usize) {
        if self.work.is_empty() || self.found.is_some() {
            return;
        }
        let scanning = std::time::Instant::now();
        // Looked through without a lock: a piece that changes meanwhile (a
        // later flight writing, the title's bytes going in) is found now or
        // by that flight's landing, and the merge looks again under the
        // lock.
        self.found = Some(crate::shadow::find_all(&self.work));
        crate::land::spent(stat, scanning);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    }

    /// What differs goes into title memory.
    fn merge(mut self) {
        use crate::land;
        self.look(land::stat::SCAN);
        let Some(found) = self.found else {
            return;
        };
        let merging = std::time::Instant::now();
        let mut written: Vec<u64> = Vec::new();
        if land::on() {
            // Pieces in the same block of title memory in one job, in order.
            let pieces: Vec<(usize, usize, usize)> =
                found.iter().enumerate().flat_map(|(i, found)| found.iter().map(move |&(at, n)| (i, at, n))).collect();
            let start = |i: usize| self.work[i].0.span().0 as usize;
            let mut order: Vec<usize> = (0..pieces.len()).collect();
            order.sort_by_key(|&p| (start(pieces[p].0) + pieces[p].1) / crate::land::BLOCK);
            let cut: Vec<(usize, usize)> = order.iter().map(|&p| (start(pieces[p].0) + pieces[p].1, pieces[p].2)).collect();
            let jobs = land::jobs(&cut);
            let put: Vec<std::sync::atomic::AtomicU64> = self.work.iter().map(|_| Default::default()).collect();
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                let mut notes = land::Notes::default();
                for &p in &order[jobs[j].clone()] {
                    let (i, at, n) = pieces[p];
                    put[i].fetch_add(self.work[i].0.land_back(at, n, &mut notes), Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::BACK_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written.extend(put.iter().map(|p| p.load(Ordering::Relaxed)));
        } else {
            let (mut now, mut title) = (Vec::new(), Vec::new());
            for ((shadow, ..), found) in self.work.iter().zip(found) {
                let merge = |(at, n)| shadow.relay_merge(at, n, &mut now, &mut title) as u64;
                written.push(found.into_iter().map(merge).sum());
            }
        }
        land::spent(land::stat::BACK, merging);
        for ((_, from, to), written) in self.work.iter().zip(written) {
            COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written as usize);
            let _ = (from, to);
        }
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), a step of ours {:.1}, {} lists in the air {:.1}, \
         bottom-of-pipe writes (VICTORY_LATE_WAIT_WRITES=0) {:.1}, a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        late_most(),
        s[WHY_MOST],
        s[WHY_WRITES],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, bottom-of-pipe writes {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_WRITES],
            w[WHY_FENCE],
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        if send::own() {
            let t: Vec<f64> = send::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters; {:.2} ms \
                 taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[3] / 1000.0,
            );
        }
        let t: Vec<f64> = torn::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    if place::on() {
        let t: Vec<f64> = place::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): {:.1} of {:.1} KB, {:.1} of them out              of what shaders wrote; {:.2} copies into textures out of what shaders wrote",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
        );
    }
    card_steps::log(frames);
    crate::watch::port_guard_line(frames);
    crate::port_journal::line(frames);
    crate::picked::log(frames);
    #[cfg(feature = "diagnostics")]
    log_blame(frames);
    if late_exact() {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
        let u = crate::shadow::under_stats().map(|n| n as f64 / frames);
        let ms = |i: usize| u[i] / 1e6;
        tracing::info!(
            "of those, ms a frame: {:.2} finding copies in the lists' refreshes, {:.0} calls: {:.2} asking what was written, {:.2} finding the pages, {:.2} waiting for the locks, {:.2} comparing pages (threads together: {:.2} reading title memory, {:.2} comparing and putting in), {:.2} noting the runs; {:.0} stale pages",
            UNDER_SCAN.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames,
            u[9],
            ms(0),
            ms(1),
            ms(2),
            ms(3),
            ms(5),
            ms(6),
            ms(4),
            u[8],
        );
    }
}

pub(crate) mod aside;
pub(crate) mod awake;
mod card_steps;
mod budget;
mod constants;
pub(crate) mod indirects;
/// The refreshes waited for at once, counted; joined later with
/// `VICTORY_REFRESH_JOIN=late`.
mod join;
/// A cheaper front pass, with `VICTORY_FRONT_FAST=1`.
pub(crate) mod fast;
/// The no-store rule counted in shadow mode: compare pieces only views with no store reach.
#[cfg(feature = "diagnostics")]
pub(crate) mod no_store;
#[cfg(test)]
mod alive_tests;
mod bootvideo;
#[cfg(test)]
mod card_sender_tests;
mod caption;
mod font;
mod menu;
pub(crate) use menu::settings_file;
#[cfg(test)]
mod order_tests;
mod panel;
mod picture;
mod place;
mod qoi;
mod send;
/// Whether what goes up to copies in the card's memory goes from memory of
/// its own (`send::own`).
pub(crate) fn sends_own() -> bool {
    send::own()
}
pub(crate) use send::{goes_as_words, words_under};
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
pub(crate) mod compare_batch;
mod readback_batch;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod two_queues;
pub(crate) mod upcheck;
#[cfg(feature = "diagnostics")]
mod stamps;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    #[test]
    fn a_late_texture_readback_blocks_a_following_cpu_copy() {
        use super::{INFINITE, WHY_READ, WaitForSingleObject, blocked_by, host, read_backs};

        let Some(host) = host() else {
            eprintln!("no D3D12 device; texture readback dependency not tested");
            return;
        };
        let mut title = [0u8; 64];
        let producer = host.new_list().unwrap();
        let (upload, upload_bytes) = host.upload_buffer(512).unwrap();
        let readback = host.read_back_buffer(512).unwrap();
        // SAFETY: the live upload mapping holds 512 bytes; the producer is
        // open and both buffers hold the full transfer range.
        unsafe {
            upload_bytes.write_bytes(0x5a, 512);
            producer.list.CopyBufferRegion(&readback, 0, &upload, 0, 512);
        }
        producer.defer_read_back(readback, title.as_mut_ptr(), [16, 2, 32]);
        producer.close();

        let (submitted, sent) = host.submit(&[&producer], &[], true).unwrap();
        // SAFETY: the submission lock is held and the event and fence are
        // ours. The test keeps the producer, upload and destination alive.
        unsafe {
            host.fence.SetEventOnCompletion(*submitted, host.event).unwrap();
            WaitForSingleObject(host.event, INFINITE);
        }
        if let Some(plan) = sent.card {
            host.card_done(plan);
        }
        if let Some(own) = sent.own {
            own.landed();
        }
        drop(submitted);

        let consumer = host.new_list().unwrap();
        let mut taken = [0u8; 16];
        consumer.defer_copy(taken.as_mut_ptr(), title[32..].as_ptr(), taken.len());
        assert_eq!(blocked_by(&sent.texture_back_ranges, &[&consumer], false), Some(WHY_READ));
        assert_eq!(
            sent.texture_back_ranges,
            [(title.as_ptr() as usize, title.as_ptr() as usize + 48)]
        );
        read_backs(&producer);
        assert_eq!(title[..16], [0x5a; 16]);
        assert_eq!(title[16..32], [0; 16]);
        assert_eq!(title[32..48], [0x5a; 16]);
        consumer.close();
    }

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the start (counted only: nothing waits for it): title
/// copies done on the CPU at submission (`Step::Copy`, and `copy_memory`'s
/// `Step::Run`) into a host copy with one side, in the PC's memory, while a
/// submission sent earlier was still in the air and declared no shader
/// write there; their bytes; those of over 8 MiB.
static KEPT_UNDER_FLIGHTS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`KEPT_UNDER_FLIGHTS`]: copies, bytes, copies over 8 MiB.
fn kept_under_flights() -> [u64; 3] {
    [0, 1, 2].map(|i| KEPT_UNDER_FLIGHTS[i].load(Ordering::Relaxed))
}

/// In [`Host::submit`], after its waits and with a submission in the air
/// (`air`: what those may write): counts into [`KEPT_UNDER_FLIGHTS`] the
/// copies of `runs` that will be done on the CPU (not `taken` to the card)
/// into a one-sided host copy, outside `air`.
fn count_kept_under_flights(runs: &[&HostList], air: &[(usize, usize)], taken: impl Fn(&HostList, usize) -> bool) {
    let mut kept: Vec<(usize, usize)> = Vec::new();
    for list in runs {
        let deferred = list.deferred();
        for (i, step) in deferred.copies.iter().enumerate() {
            if let &Step::Copy(dst, _, len) = step
                && !taken(list, i)
            {
                kept.push((dst, len));
            }
        }
        kept.extend(deferred.memory_copies.iter().copied());
    }
    for (dst, len) in kept {
        if len == 0 || touches(air, dst, dst.saturating_add(len)) || !crate::shadow::one_sided_over(dst as u64, len as u64) {
            continue;
        }
        KEPT_UNDER_FLIGHTS[0].fetch_add(1, Ordering::Relaxed);
        KEPT_UNDER_FLIGHTS[1].fetch_add(len as u64, Ordering::Relaxed);
        KEPT_UNDER_FLIGHTS[2].fetch_add(u64::from(len > 8 << 20), Ordering::Relaxed);
    }
}

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// See [`HostList::defer_gpu_write`].
fn declare_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_DECLARE_ONCE").is_none_or(|v| v != "0")
            && std::env::var_os("VICTORY_GIVE_ONCE").is_none_or(|v| v != "0")
    })
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    // Where each copy is in it, and the ranges seen: dispatches declare the
    // same ranges thousands of times a frame.
    let mut places: ByCopy<usize> = ByCopy::default();
    let mut seen = std::collections::HashSet::<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>::default();
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                if !seen.insert((key, *address, *len)) {
                    continue;
                }
                let i = *places.entry(key).or_insert_with(|| {
                    back.push((shadow.clone(), Vec::new()));
                    back.len() - 1
                });
                back[i].1.push((*address, *address + *len));
            }
        }
    }
    back
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    use crate::land::{count, spent, stat};
    let started = std::time::Instant::now();
    // Textures shaders wrote that the title reads on the CPU
    // ([`crate::texback`]).
    {
        let deferred = list.deferred();
        let texture_backs: Vec<&crate::texback::Back> = deferred.texture_backs.iter().collect();
        count(stat::RB_TEXTURE_COUNT, texture_backs.len() as u64);
        crate::texback::land_many(&texture_backs);
    }
    let textures_done = spent(stat::RB_TEXTURES, started);
    read_backs_buffers(list);
    spent(stat::RB_BUFFERS, textures_done);
}

fn read_backs_buffers(list: &HostList) {
    use crate::land::{count, stat};
    if crate::ambient::probe::on() {
        for probe in std::mem::take(&mut list.deferred().lighting_probes) {
            probe.finish();
        }
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        count(stat::RB_BUFFER_COUNT, 1);
        count(stat::RB_BUFFER_BYTES, (*row * *rows) as u64);
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                if *rows > 0 && *row > 0 {
                    let span = (*rows - 1).saturating_mul(*pitch).saturating_add(*row);
                    crate::watch::told(&[(*at, span)]);
                }
                // The walls trace: what the title is handed (one row of at
                // most 24 values: its 5x1 and 1x1 float targets).
                if walls_trace() && *rows == 1 && *row <= 96 {
                    let mut values = [0f32; 24];
                    std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                    tracing::info!(
                        frame = crate::frame::current(),
                        to = format_args!("{:#x}", *at),
                        bytes = *row,
                        values = ?&values[..*row / 4],
                        "walls trace: a read-back lands in title memory"
                    );
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    if crate::shadow::wide_back() {
        // Every range first (the pieces that differ, found on several
        // threads), then the merges, in order, as below.
        let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
        for (shadow, declared) in back {
            if shadow.carded() {
                continue;
            }
            let mut sorted = declared.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
        }
        #[cfg(feature = "diagnostics")]
        let scanning = std::time::Instant::now();
        let found = crate::shadow::find_all(&work);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
        for ((shadow, from, to), found) in work.iter().zip(found) {
            let written = shadow.copy_back_with(*from, to - from, Some(found));
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(*from, to - from, written);
        }
        for (shadow, declared) in back {
            shadow.copy_back_done(declared);
        }
        return;
    }
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            shadow.copy_back_done(declared);
            continue;
        }
        // Each byte compared once: the world declares dozens of views
        // of its 174 MB heap that overlap almost entirely, and comparing
        // every one whole was gigabytes a frame (0.3-0.5 s) for the few
        // MB shaders wrote. Only ranges that overlap or touch are
        // joined: what lies between two was not given to shaders (the
        // snapshot does not hold it).
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        for (from, to) in spans {
            let written = shadow.copy_back(from, to - from);
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
        }
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list();
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => {
                PRELUDES_ALIVE.fetch_add(1, Ordering::Relaxed);
                Some(prelude)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    pub(crate) fn direct_queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    fn make_list(&self) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None,
            )?;
            let prelude = Mutex::new(None);
            if !lazy_prelude() {
                *prelude.lock().unwrap_or_else(|e| e.into_inner()) = self.make_prelude().map(|p| (p, now_ms()));
            }
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            static PIX_LIST_ID: AtomicU32 = AtomicU32::new(0);
            if crate::pix::on() {
                let id = PIX_LIST_ID.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("CMD_DIRECT_{id:04}"));
            }
            let aftermath = crate::aftermath::ListContext::new(&list);
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            Ok(HostList {
                allocator: Mutex::new((allocator, now_ms())),
                constant_commands: if place::enhanced(self) { list.cast().ok() } else { None },
                list,
                deferred: Mutex::default(),
                light_marked: false.into(),
                scratch: Mutex::default(),
                states: Mutex::default(),
                reads: std::sync::atomic::AtomicU64::new(0),
                constant_writes: std::sync::atomic::AtomicU64::new(0),
                has_constant_producers: std::sync::atomic::AtomicBool::new(false),
                twins: Mutex::default(),
                has_writing_twins: std::sync::atomic::AtomicBool::new(false),
                plane_changed_bindings: std::sync::atomic::AtomicBool::new(false),
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                coming: Mutex::default(),
                has_coming: std::sync::atomic::AtomicBool::new(false),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                title_calls: std::sync::atomic::AtomicU64::new(0),
                indirect_run: Mutex::default(),
                holding: std::sync::atomic::AtomicBool::new(false),
                upscale: std::sync::atomic::AtomicU64::new(0),
                hudless: std::sync::atomic::AtomicU64::new(0),
                left_open: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
                events: crate::pass_events::ListEvents::default(),
                resets: std::sync::atomic::AtomicU32::new(0),
                _alive: Counted::new(),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
                aftermath,
                dirty_bits: std::sync::atomic::AtomicU32::new(if !lazy_prelude() { DIRTY_PRELUDE } else { 0 }),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            let idle_us = since.elapsed().as_micros() as u64;
            let worked_us = worked().saturating_sub(worked_then);
            CARD_CLOCK_US[0].fetch_add(idle_us, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked_us, Ordering::Relaxed);
            if submit_split_on() {
                CARD_CLOCK_SPLIT[0].fetch_add(1, Ordering::Relaxed);
                CARD_CLOCK_SPLIT[1].fetch_max(idle_us, Ordering::Relaxed);
                let after_present = CARD_AFTER_PRESENT.swap(false, Ordering::Relaxed);
                if after_present {
                    CARD_CLOCK_SPLIT[2].fetch_add(idle_us, Ordering::Relaxed);
                    CARD_CLOCK_SPLIT[3].fetch_add(1, Ordering::Relaxed);
                }
                if idle_us > 5000 && crate::frame::current() > 2500 {
                    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if LOGGED.fetch_add(1, Ordering::Relaxed) < 12 {
                        tracing::info!(
                            "big GPU idle bubble: {:.2} ms (worked_behind={:.2} ms, after_present={}, frame={})",
                            idle_us as f64 / 1000.0,
                            worked_us as f64 / 1000.0,
                            after_present,
                            crate::frame::current(),
                        );
                    }
                }
            }
        } else if submit_split_on() {
            CARD_AFTER_PRESENT.store(false, Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    fn card_pipeline(&self, source: &str) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok((root, pso))
        }
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        let tree_def = if submit_fast() { "#define PLUH_WIDE 1\n#define PLUH_TREE 1\n" } else { "" };
        let (root, pso) = if tree_def.is_empty() {
            self.card_pipeline(CARD_COMPARE)?
        } else {
            self.card_pipeline(&format!("{tree_def}{CARD_COMPARE}"))?
        };
        #[cfg(feature = "diagnostics")]
        name(&pso, || crate::replay::play::COMPARE.into());
        let batch_compare = if crate::switch::on("VICTORY_PLUH_COMPARE_BATCH") {
            match self.card_pipeline(&format!("#define PLUH_BATCH 1\n{tree_def}{CARD_COMPARE}")) {
                Ok(pipeline) => {
                    tracing::info!("Pluh batched GPU compare pipeline ready");
                    Some(pipeline)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Pluh batched GPU compare pipeline unavailable");
                    None
                }
            }
        } else {
            None
        };
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        let phase = if gpu_phase_time_on() {
            let mut heap: Option<ID3D12QueryHeap> = None;
            let count = GPU_PHASE_RING * GPU_PHASE_STRIDE;
            // SAFETY: valid D3D12 device and query heap descriptor.
            let ok = unsafe {
                self.device.CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: count,
                        NodeMask: 0,
                    },
                    &mut heap,
                )
            };
            let freq = unsafe { self.queue.GetTimestampFrequency().unwrap_or(0) };
            GPU_PHASE_FREQ.store(freq, Ordering::Relaxed);
            match (ok, heap, self.shared_buffer(u64::from(count) * 8)) {
                (Ok(()), Some(heap), Some((readback, rb_data))) if freq > 0 => {
                    name(&readback, || "gpu phase timestamps".into());
                    Some(GpuPhaseTimer {
                        heap,
                        readback,
                        data: rb_data as usize,
                        next: 0,
                    })
                }
                _ => None,
            }
        } else {
            None
        };
        Ok(CardWork {
            sync: vec![list()?],
            check: vec![list()?],
            fetch: list()?,
            root,
            pso,
            batch_compare,
            differs: (differs, data as usize, RESULTS),
            fetched: None,
            phase,
            taken: 0,
            out: 0,
        })
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    fn card_before(
        &self,
        declared: &[Declared],
        picked: &crate::picked::Ranges,
        flown: bool,
        prelude_jobs: &mut Vec<(usize, usize, PreludePlan)>,
        lists: &mut [Option<ID3D12CommandList>],
        sender_ok: bool,
    ) -> Option<CardPlan> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<&crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).collect();
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let sub_split = submit_split_on();
        let t_dirty = sub_split.then(std::time::Instant::now);
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let mut dirty = crate::shadow::card_dirty(sent_as);
        gathering.end();
        if let Some(t) = t_dirty {
            CARD_SUB_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if shadow.card_make_before(|size| take_before_hash(self, crate::shadow::card_hash_bytes(size))) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut looks = None;
        let mut keep_zeros = CardZeroSources::default();
        // Phase 2 (R26): ensure any declared shader-write ranges on sparse windows
        // have their unmapped 64 KiB tiles committed + added to `dirty` (and noted
        // in `Card::sent` under `relay`), then filter for committed CPU pages before
        // `send::take`, and map GPU tiles ONLY after `send::take` succeeds so no
        // recycled GPU tile is ever exposed unwritten if `send::take` returns `None`.
        for (shadow, dec_ranges) in &declared {
            if !shadow.is_sparse() {
                continue;
            }
            let unmapped = shadow.unmapped_sparse_declared_ranges(dec_ranges);
            if unmapped.is_empty() {
                continue;
            }
            shadow.card_note_sent(sent_as, &unmapped);
            if let Some((_, existing)) = dirty.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                existing.extend(unmapped);
                *existing = crate::shadow::join_offset_ranges(std::mem::take(existing));
            } else {
                dirty.push((shadow.clone(), unmapped));
            }
        }
        let sparse_can_map = crate::sparse_buf::can_allocate_tiles();
        for (shadow, ranges) in &mut dirty {
            if shadow.is_sparse() && !ranges.is_empty() {
                let (ready, failed) = shadow.filter_committed_sparse_ranges(std::mem::take(ranges));
                if !failed.is_empty() {
                    crate::shadow::defer_sparse_retry(shadow, failed);
                }
                if sparse_can_map || ready.is_empty() {
                    *ranges = ready;
                } else {
                    // Pool has no free tiles or VRAM room right now: upload only
                    // already-mapped tiles and defer unmapped ones to the 1 Hz
                    // residency tick instead of copying them through `send::take`.
                    let (mapped, unmapped) = shadow.split_mapped_sparse_ranges(ready);
                    *ranges = mapped;
                    if !unmapped.is_empty() {
                        crate::shadow::defer_sparse_retry(shadow, unmapped);
                    }
                }
            }
        }
        // The bytes as they are now, whatever later submissions put there.
        // Under `submit_fast()` + `!upcheck::on()`, defer the actual CPU->BAR
        // memcpy/scatter (`send_work`) into the unified `wide_each` wave below
        // so it overlaps with `card_sync`, `card_check`, and `prelude` D3D12
        // command recording (which only read offsets & D3D12 handles, never
        // `memory.data` bytes).
        let t_take = sub_split.then(std::time::Instant::now);
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let defer_send = submit_fast() && !upcheck::on() && send::own();
        let (own, mut send_work) = if defer_send {
            match send::plan(self, &dirty) {
                Some((own, work)) => (Some(own), Some(work)),
                None => (None, None),
            }
        } else if send::own() {
            (send::take(self, &dirty), None)
        } else {
            (None, None)
        };
        taking.end();
        if let Some(t) = t_take {
            CARD_SUB_SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if own.is_some() {
            for (shadow, ranges) in &dirty {
                if shadow.is_sparse() && !ranges.is_empty() {
                    flush_async_send();
                    shadow.ensure_sparse_gpu_mapped(&self.queue, &self.device, ranges);
                    let still_unmapped = shadow.unmapped_sparse_in(ranges);
                    if !still_unmapped.is_empty() {
                        crate::shadow::defer_sparse_retry(shadow, still_unmapped);
                    }
                }
            }
        } else {
            for (shadow, ranges) in &mut dirty {
                if shadow.is_sparse() && !ranges.is_empty() {
                    crate::shadow::defer_sparse_retry(shadow, std::mem::take(ranges));
                }
            }
        }
        let t_sync = sub_split.then(std::time::Instant::now);
        let join_sync = sync_join_on() && relay_copy() && !upcheck::on() && own.is_some();
        let mut joined_sync: Option<ID3D12CommandList> = None;
        let phase_slot_idx = work.phase.as_mut().map(|p| {
            let slot = p.next;
            p.next = (p.next + 1) % GPU_PHASE_RING;
            slot
        });
        let mut phase_has_sync = false;
        // Pre-plan `card_check` ranges (pure CPU, ~0.04 ms) BEFORE recording
        // `card_sync`, so under `submit_fast()` we can record `card_sync`,
        // `card_check`, and all per-list `prelude_jobs` simultaneously in ONE
        // parallel `wide_each` wave across completely disjoint D3D12 allocators/lists.
        let reuse = upcheck::reuse_card_recording();
        let mut check_ranges: Vec<CardRange> = Vec::new();
        let mut at = work.taken;
        for (shadow, ranges) in &declared {
            let mut single_buf = [(0usize, 0usize); 1];
            let mut merged_buf: Vec<(usize, usize)> = Vec::new();
            let spans: &[(usize, usize)] = if submit_fast() && ranges.len() == 1 {
                single_buf[0] = ranges[0];
                &single_buf
            } else {
                let mut sorted = ranges.clone();
                sorted.sort_unstable();
                for (from, to) in sorted {
                    match merged_buf.last_mut() {
                        Some(last) if from <= last.1 => last.1 = last.1.max(to),
                        _ => merged_buf.push((from, to)),
                    }
                }
                &merged_buf
            };
            let twin = shadow.card_meta().is_some_and(|(before, _)| before.is_some());
            for &(from, to) in spans {
                let single = [(from, to)];
                let allocated;
                let sub_spans = if shadow.has_owned() && crate::gpu_owned::any_in(from, to) {
                    let unowned = crate::gpu_owned::unowned_subranges(from, to);
                    let total_pieces = shadow.card_span(from, to).map_or(0, |s| u64::from(s.pieces));
                    let unowned_pieces: u64 = unowned
                        .iter()
                        .filter_map(|&(a, b)| shadow.card_span(a, b))
                        .map(|s| u64::from(s.pieces))
                        .sum();
                    if total_pieces > unowned_pieces {
                        crate::gpu_owned::note_skipped_compare(total_pieces - unowned_pieces);
                    }
                    allocated = unowned;
                    &allocated[..]
                } else if reuse {
                    &single[..]
                } else {
                    allocated = single.to_vec();
                    &allocated[..]
                };
                for &(sub_from, sub_to) in sub_spans {
                    let Some(span) = shadow.card_span(sub_from, sub_to) else {
                        continue;
                    };
                    let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                    check_ranges.push(CardRange {
                        shadow: shadow.clone(),
                        declared: (sub_from, sub_to),
                        span,
                        at,
                        compared,
                        picked: false,
                    });
                    if compared {
                        at += span.pieces;
                    }
                }
            }
        }
        for (shadow, from, len) in looked {
            let twin = shadow.card_meta().is_some_and(|(before, _)| before.is_some());
            if let Some(span) = shadow.card_span(*from, from + len)
                && twin
                && u64::from(at + span.pieces) * 4 <= work.differs.2
            {
                check_ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (*from, from + len),
                    span,
                    at,
                    compared: true,
                    picked: true,
                });
                at += span.pieces;
            }
        }
        work.taken = at;
        let has_sync = !dirty.is_empty();
        let has_check = check_ranges.iter().any(|r| r.compared);
        // (`VICTORY_CARD_RECORD_SENDER=1`) Whether the sender records this
        // submission's sync and compare lists; if so, what only this thread
        // may read or take for them (the zero flags), now, before the wave.
        let mut staged: Option<StagedCard> = None;
        if card_record_sender_on() && (has_sync || has_check) {
            let admit = sender_admit(&SenderAdmit {
                eligible: sender_ok,
                fast: submit_fast(),
                upcheck: upcheck::on(),
                two_queues: two_queues::on(),
                phase: work.phase.is_some(),
                sparse: dirty.iter().any(|(s, _)| s.is_sparse()) || check_ranges.iter().any(|r| r.shadow.is_sparse()),
                has_sync,
                join_sync,
            });
            note_sender(admit);
            if admit.is_ok() {
                staged = Some(StagedCard::take(self, &dirty, &check_ranges));
            }
        }
        // What is recorded here.
        let rec_sync = has_sync && staged.is_none();
        let rec_check = has_check && staged.is_none();
        let n_send = send_work.as_ref().map_or(0, send::SendWork::jobs);
        let n_preludes = prelude_jobs.len();
        let unique_preludes = !(0..n_preludes).any(|i| (i + 1..n_preludes).any(|j| prelude_jobs[i].1 == prelude_jobs[j].1));
        let parallel_wave = submit_fast()
            && !upcheck::on()
            && unique_preludes
            && (usize::from(rec_sync) + usize::from(rec_check) + n_send + n_preludes) >= 2;
        if parallel_wave {
            let sync_list = rec_sync.then(|| {
                work.sync.pop().or_else(|| self.make_prelude()).unwrap_or_else(|| {
                    fail(format_args!("no host list to bring host copies in the card's memory up to date"))
                })
            });
            let check_list = rec_check.then(|| {
                work.check.pop().or_else(|| self.make_prelude()).unwrap_or_else(|| {
                    fail(format_args!("no host list for the compare of host copies in the card's memory"))
                })
            });
            let pre_taken = std::mem::take(prelude_jobs);
            let pre_slots: Vec<usize> = pre_taken.iter().map(|j| j.0).collect();
            let pre_ptrs: Vec<usize> = pre_taken.iter().map(|j| j.1).collect();
            struct CellBox<T>(std::cell::UnsafeCell<T>);
            // SAFETY: each worker accesses only its own exclusive index/slot,
            // and `wide_each` joins all workers before any result or borrowed
            // state is read or dropped.
            unsafe impl<T> Sync for CellBox<T> {}
            let pre_plans: std::sync::Arc<Vec<CellBox<Option<PreludePlan>>>> = std::sync::Arc::new(
                pre_taken.into_iter().map(|(_, _, p)| CellBox(std::cell::UnsafeCell::new(Some(p)))).collect(),
            );
            let pre_out: std::sync::Arc<Vec<CellBox<Option<ID3D12CommandList>>>> = std::sync::Arc::new(
                (0..n_preludes).map(|_| CellBox(std::cell::UnsafeCell::new(None))).collect(),
            );
            let sync_out: std::sync::Arc<CellBox<Option<windows::core::Result<(ID3D12CommandList, CardZeroSources)>>>> =
                std::sync::Arc::new(CellBox(std::cell::UnsafeCell::new(None)));
            let check_out: std::sync::Arc<CellBox<Option<windows::core::Result<ID3D12CommandList>>>> =
                std::sync::Arc::new(CellBox(std::cell::UnsafeCell::new(None)));

            let sync_job_idx = rec_sync.then_some(0usize);
            let check_job_idx = rec_check.then_some(usize::from(rec_sync));
            let send_base = usize::from(rec_sync) + usize::from(rec_check);
            let pre_base = send_base + n_send;
            let total_jobs = pre_base + n_preludes;

            // Raw pointers to read-only state that outlives `wide_each`.
            let self_ptr = std::ptr::from_ref(self) as usize;
            let work_ptr = std::ptr::from_ref(&*work) as usize;
            let dirty_ptr = std::ptr::from_ref(&dirty) as usize;
            let whole_ptr = std::ptr::from_ref(&whole) as usize;
            let own_ptr = std::ptr::from_ref(&own) as usize;
            let send_work_ptr = send_work.as_ref().map_or(0usize, |sw| std::ptr::from_ref(sw) as usize);
            let ranges_ptr = std::ptr::from_ref(&check_ranges) as usize;
            let sync_list_ptr = sync_list.as_ref().map_or(0usize, |p| std::ptr::from_ref(p) as usize);
            let check_list_ptr = check_list.as_ref().map_or(0usize, |p| std::ptr::from_ref(p) as usize);

            let pre_plans_w = pre_plans.clone();
            let pre_out_w = pre_out.clone();
            let sync_out_w = sync_out.clone();
            let check_out_w = check_out.clone();
            crate::shadow::wide_each(total_jobs, move |job_idx| {
                if Some(job_idx) == sync_job_idx {
                    let t_s = sub_split.then(std::time::Instant::now);
                    // SAFETY: all referenced objects live on the submitting thread stack until `wide_each` returns.
                    let this = unsafe { &*(self_ptr as *const Host) };
                    let work = unsafe { &*(work_ptr as *const CardWork) };
                    let dirty = unsafe { &*(dirty_ptr as *const Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>) };
                    let whole = unsafe { &*(whole_ptr as *const Vec<Arc<crate::shadow::Shadow>>) };
                    let own = unsafe { &*(own_ptr as *const Option<send::Own>) };
                    let pair = unsafe { &*(sync_list_ptr as *const Prelude) };
                    let recorded = unsafe {
                        record_card_sync(
                            this,
                            pair,
                            work.bind(),
                            work.phase.as_ref().zip(phase_slot_idx),
                            dirty,
                            whole,
                            own.as_ref().map(send::Own::sends),
                            join_sync,
                            &LiveSync { host: this, dirty },
                        )
                    };
                    unsafe { *sync_out_w.0.get() = Some(recorded) };
                    if let Some(t) = t_s {
                        CARD_SUB_SPLIT[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                } else if Some(job_idx) == check_job_idx {
                    let t_c = sub_split.then(std::time::Instant::now);
                    // SAFETY: all referenced objects outlive `wide_each`.
                    let work = unsafe { &*(work_ptr as *const CardWork) };
                    let check_ranges = unsafe { &*(ranges_ptr as *const Vec<CardRange>) };
                    let pair = unsafe { &*(check_list_ptr as *const Prelude) };
                    let recorded = unsafe {
                        record_card_check(
                            pair,
                            work.bind(),
                            work.phase.as_ref().zip(phase_slot_idx),
                            check_ranges,
                            flown,
                            |r| (r.shadow.card_meta(), r.shadow.card_hash_size()),
                        )
                    };
                    unsafe { *check_out_w.0.get() = Some(recorded) };
                    if let Some(t) = t_c {
                        CARD_SUB_SPLIT[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                } else if job_idx < pre_base {
                    // SAFETY: `send_work` and `dirty` live on the submitting thread stack until `wide_each` joins.
                    let sw = unsafe { &*(send_work_ptr as *const send::SendWork) };
                    let dirty = unsafe { &*(dirty_ptr as *const Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>) };
                    sw.run_job(job_idx - send_base, dirty);
                } else {
                    let pi = job_idx - pre_base;
                    // SAFETY: `pre_ptrs[pi]` is a unique `HostList` in `runs`, alive until after `wide_each` joins.
                    let list = unsafe { &*(pre_ptrs[pi] as *const HostList) };
                    let plan = unsafe { (*pre_plans_w[pi].0.get()).take() };
                    if let Some(plan) = plan {
                        let cmd = list.record_prelude(&plan);
                        unsafe { *pre_out_w[pi].0.get() = cmd };
                    }
                }
            });
            if let Some(sw) = send_work.take() {
                sw.finish();
            }
            for (i, slot) in pre_slots.into_iter().enumerate() {
                // SAFETY: `wide_each` joined all workers.
                lists[slot] = unsafe { (*pre_out[i].0.get()).take() };
            }
            if let Some(sync) = sync_list {
                // SAFETY: `wide_each` joined all workers.
                let res = unsafe { (*sync_out.0.get()).take() }.unwrap();
                match res {
                    Ok((cmd, sources)) => {
                        keep_zeros = sources;
                        if join_sync {
                            joined_sync = Some(cmd);
                        } else {
                            flush_async_send();
                            // SAFETY: live command list submitted under `QUEUE_ORDER`.
                            unsafe { self.queue.ExecuteCommandLists(&[Some(cmd)]) };
                        }
                        phase_has_sync = true;
                    }
                    Err(e) => fail(format_args!("host copies in the card's memory could not be brought up to date ({e})")),
                }
                used.push((false, sync));
            }
            drop(order);
            let (synced, kept_dirty) = card_synced(dirty, staged.is_some());
            let (sends, layout) = card_sends(own, staged.is_some());
            let mut plan = CardPlan {
                frozen: None,
                ranges: check_ranges,
                sync: joined_sync,
                check: None,
                _synced: synced,
                lists: used,
                sent_as,
                looks,
                sends,
                _zeros: keep_zeros,
                phase_slot: phase_slot_idx.map(|s| (s, phase_has_sync, false)),
                #[cfg(feature = "diagnostics")]
                no_store: Default::default(),
            };
            if let Some(check) = check_list {
                // SAFETY: `wide_each` joined all workers.
                match unsafe { (*check_out.0.get()).take() }.unwrap() {
                    Ok(cmd) => {
                        plan.check = Some(cmd);
                        if let Some(ps) = plan.phase_slot.as_mut() {
                            ps.2 = true;
                        }
                    }
                    Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
                }
                plan.lists.push((true, check));
            }
            if let Some(staged) = staged {
                plan.frozen = Some(self.card_freeze(work, &mut plan, staged, kept_dirty, whole, layout, flown, has_sync, has_check));
            }
            work.out += 1;
            return Some(plan);
        }
        if let Some(sw) = send_work.take() {
            sw.run_all(&dirty);
        }
        if rec_sync {
            let Some(sync) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<Option<ID3D12CommandList>> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE);
                    }
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    let mut zeroed: Vec<*mut std::ffi::c_void> = Vec::new();
                    let keep_earlier = keep_card_zero_sources();
                    for (shadow, ranges) in &dirty {
                        if !shadow.card_take_needs_zero() {
                            continue;
                        }
                        let Some((_, card_size)) = shadow.card_meta() else {
                            continue;
                        };
                        let gaps = crate::shadow::outside_ranges(0, card_size as usize, ranges);
                        if gaps.is_empty() {
                            continue;
                        }
                        let max_gap = gaps.iter().map(|&(a, b)| (b - a) as u64).max().unwrap_or(0);
                        if let Some(zeros) = self.texture_zero_source(max_gap) {
                            for &(a, b) in &gaps {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, &zeros, 0, (b - a) as u64);
                            }
                            keep_zeros.remember(zeros, keep_earlier);
                            zeroed.push(shadow.buffer.as_raw());
                        }
                    }
                    if let Some(own) = &own {
                        own.record(self, list, &dirty, |shadow| {
                            looks.as_ref().is_some_and(|l| l.hold(shadow))
                                || zeroed.contains(&shadow.buffer.as_raw())
                        });
                    }
                    for (shadow, ranges) in &dirty {
                        let Some((before, _)) = shadow.card_meta() else {
                            continue;
                        };
                        let was_zeroed = zeroed.contains(&shadow.buffer.as_raw());
                        if own.is_none() {
                            let Some((staging, _, _)) = shadow.card_sides() else {
                                continue;
                            };
                            for &(a, b) in ranges {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, staging, shadow.staging_offset() + a as u64, (b - a) as u64);
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        let need_read_transition = before.is_some()
                            && ((own.is_none() && (!ranges.is_empty() || was_zeroed))
                                || (own.is_some() && ranges.is_empty() && was_zeroed));
                        if need_read_transition {
                            let raw = shadow.buffer.as_raw();
                            if !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        list.ResourceBarrier(&sent);
                    }
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE + 1);
                    }
                    let batch_rehash = submit_fast() && work.batch_compare.is_some();
                    let mut batching: Option<bool> = None;
                    if !batch_rehash {
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    }
                    let mut spans = upcheck::RehashSpans::default();
                    for (shadow, ranges) in &dirty {
                        let whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
                        if reuse && ranges.is_empty() && !whole {
                            continue;
                        }
                        let (Some((Some(before), _)), size) = (shadow.card_meta(), shadow.card_hash_size()) else {
                            continue;
                        };
                        let joins = rehash_runs() || own.is_some();
                        let runs = spans.build(reuse, whole, ranges, joins, submit_fast(), |a, b| shadow.card_run(a, b));
                        if runs.is_empty() {
                            continue;
                        }
                        let pieces_sum: u64 = runs.iter().map(|r| u64::from(r.pieces)).sum();
                        CARD_PASSES[1].fetch_add(pieces_sum, Ordering::Relaxed);
                        if batch_rehash {
                            if batching != Some(true) {
                                let (root, pso) = work.batch_compare.as_ref().unwrap();
                                list.SetComputeRootSignature(root);
                                list.SetPipelineState(pso);
                                list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                                batching = Some(true);
                            }
                            list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                            list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                            let mut idx = 0usize;
                            let mut dispatches = 0u64;
                            while idx < runs.len() {
                                let skew = runs[idx].skew;
                                let mut b = compare_batch::Batch::new(size as u32, skew, 0);
                                let mut pushed = 0usize;
                                while idx < runs.len()
                                    && runs[idx].skew == skew
                                    && b.push(runs[idx].first, runs[idx].pieces, 0)
                                {
                                    idx += 1;
                                    pushed += 1;
                                }
                                if pushed > 0 {
                                    let dwords = 4 + 4 * b.words[3];
                                    list.SetComputeRoot32BitConstants(0, dwords, b.words.as_ptr().cast(), 0);
                                    list.Dispatch(b.groups, 1, 1);
                                    dispatches += 1;
                                } else {
                                    // Oversized single run (> 65535 groups): fall back to plain card_pass.
                                    list.SetComputeRootSignature(&work.root);
                                    list.SetPipelineState(&work.pso);
                                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                                    list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                                    list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                                    batching = Some(false);
                                    card_pass(list, &runs[idx], size as u32, 0, 0);
                                    dispatches += 1;
                                    idx += 1;
                                    if idx < runs.len() {
                                        let (root, pso) = work.batch_compare.as_ref().unwrap();
                                        list.SetComputeRootSignature(root);
                                        list.SetPipelineState(pso);
                                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                                        list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                                        batching = Some(true);
                                    }
                                }
                            }
                            CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
                        } else {
                            if batch_rehash && batching != Some(false) {
                                list.SetComputeRootSignature(&work.root);
                                list.SetPipelineState(&work.pso);
                                list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                                batching = Some(false);
                            }
                            list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                            list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                            CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                            for run in runs {
                                card_pass(list, run, size as u32, 0, 0);
                            }
                        }
                    }
                    if join_sync
                        && let Some(own) = &own
                    {
                        own.finish_to_common(list, &dirty, &zeroed);
                    }
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        let base = slot * GPU_PHASE_STRIDE;
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 2);
                        list.ResolveQueryData(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base, 3, &p.readback, u64::from(base) * 8);
                    }
                    list.Close()?;
                    let cmd: ID3D12CommandList = list.cast()?;
                    if join_sync {
                        Ok(Some(cmd))
                    } else {
                        flush_async_send();
                        self.queue.ExecuteCommandLists(&[Some(cmd)]);
                        Ok(None)
                    }
                })()
            };
            match recorded {
                Ok(cmd) => {
                    joined_sync = cmd;
                    phase_has_sync = true;
                }
                Err(e) => fail(format_args!("host copies in the card's memory could not be brought up to date ({e})")),
            }
            used.push((false, sync));
        }
        if let Some(t) = t_sync {
            CARD_SUB_SPLIT[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_check = sub_split.then(std::time::Instant::now);
        drop(order);
        let (synced, kept_dirty) = card_synced(dirty, staged.is_some());
        let (sends, layout) = card_sends(own, staged.is_some());
        let mut plan = CardPlan {
            frozen: None,
            ranges: check_ranges,
            sync: joined_sync,
            check: None,
            _synced: synced,
            lists: used,
            sent_as,
            looks,
            sends,
            _zeros: keep_zeros,
            phase_slot: phase_slot_idx.map(|s| (s, phase_has_sync, false)),
            #[cfg(feature = "diagnostics")]
            no_store: Default::default(),
        };
        if rec_check {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE + 3);
                    }
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    let mut ranges = plan.ranges.iter().filter(|r| r.compared).peekable();
                    let mut batching = None;
                    let mut bindings = upcheck::CheckBindings::default();
                    let always_batch = submit_fast();
                    while let Some(r) = ranges.next() {
                        let copy = Arc::as_ptr(&r.shadow) as usize;
                        let Some((card, before, size)) = bindings.meta(reuse, copy, || {
                            let (Some((Some(before), _)), size) = (r.shadow.card_meta(), r.shadow.card_hash_size()) else {
                                return None;
                            };
                            Some((r.shadow.buffer.GetGPUVirtualAddress(), before.gpu_address(), size as u32))
                        }) else {
                            continue;
                        };
                        let mode = if flown && !r.picked { 2 } else { 1 };
                        let batch = work.batch_compare.as_ref().map(|_| compare_batch::take(r, &mut ranges, size, mode));
                        let use_batch = batch.as_ref().is_some_and(|batch| {
                            if always_batch { batch.words[3] >= 1 } else { batch.words[3] > 1 }
                        });
                        if batching != Some(use_batch) {
                            let (root, pso) = if use_batch { { let (root, pso) = work.batch_compare.as_ref().unwrap(); (root, pso) } } else { (&work.root, &work.pso) };
                            list.SetComputeRootSignature(root);
                            list.SetPipelineState(pso);
                            list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                            batching = Some(use_batch);
                            bindings.new_root();
                        }
                        let (bind_card, bind_before) = bindings.bind(reuse, card, before);
                        if bind_card {
                            list.SetComputeRootShaderResourceView(1, card);
                        }
                        if bind_before {
                            list.SetComputeRootUnorderedAccessView(2, before);
                        }
                        if let Some(batch) = batch.filter(|_| use_batch) {
                            let dwords = if always_batch { 4 + 4 * batch.words[3] } else { compare_batch::WORDS as u32 };
                            list.SetComputeRoot32BitConstants(0, dwords, batch.words.as_ptr().cast(), 0);
                            list.Dispatch(batch.groups, 1, 1);
                        } else {
                            card_pass(list, &r.span, size, r.at, mode);
                        }
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        let base = slot * GPU_PHASE_STRIDE + 3;
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1);
                        list.ResolveQueryData(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base, 2, &p.readback, u64::from(base) * 8);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => {
                    plan.check = Some(list);
                    if let Some(ps) = plan.phase_slot.as_mut() {
                        ps.2 = true;
                    }
                }
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        if let Some(staged) = staged {
            plan.frozen = Some(self.card_freeze(work, &mut plan, staged, kept_dirty, whole, layout, flown, has_sync, has_check));
        }
        work.out += 1;
        if let Some(t) = t_check {
            CARD_SUB_SPLIT[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Some(plan)
    }

    /// (`VICTORY_CARD_RECORD_SENDER=1`) What the sender records of `plan`:
    /// the pairs are taken from their pools here and held by the plan as
    /// those of a recording here are (`CardPlan::lists`), back only through
    /// `Host::card_done`; the zero sources are held by the plan too.
    #[allow(clippy::too_many_arguments)]
    fn card_freeze(
        &self,
        work: &mut CardWork,
        plan: &mut CardPlan,
        staged: StagedCard,
        dirty: Vec<CardDirty>,
        whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
        layout: Option<send::Layout>,
        flown: bool,
        has_sync: bool,
        has_check: bool,
    ) -> FrozenCard {
        let StagedCard {
            sync: inputs,
            checks,
            check_metas,
        } = staged;
        plan._zeros = inputs.zero_sources();
        let sync = if has_sync {
            let Some(pair) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let Some(sends) = layout else {
                fail(format_args!("host copies in the card's memory: a sync for the sender without memory of its own"));
            };
            plan.lists.push((false, pair.clone()));
            Some(FrozenSync {
                pair,
                dirty,
                whole,
                sends,
                inputs,
            })
        } else {
            None
        };
        let check = if has_check {
            let Some(pair) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            plan.lists.push((true, pair.clone()));
            Some(FrozenCheck {
                pair,
                ranges: checks,
                metas: check_metas,
                flown,
            })
        } else {
            None
        };
        FrozenCard {
            bind: CardBindings::of(work.bind()),
            sync,
            check,
            sync_at: None,
            check_at: None,
        }
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        if let (Some(p), Some((slot, has_sync, has_check))) = (&work.phase, plan.phase_slot) {
            // SAFETY: flight has completed on GPU and `p.readback` is persistently mapped.
            let base = (slot * GPU_PHASE_STRIDE) as usize;
            let stamps = unsafe { std::slice::from_raw_parts((p.data as *const u64).add(base), 5) };
            if has_sync {
                GPU_PHASE_TICKS[0].fetch_add(stamps[1].saturating_sub(stamps[0]), Ordering::Relaxed);
                GPU_PHASE_TICKS[1].fetch_add(stamps[2].saturating_sub(stamps[1]), Ordering::Relaxed);
                GPU_PHASE_TICKS[4].fetch_add(1, Ordering::Relaxed);
            }
            if has_sync && has_check && stamps[3] >= stamps[2] {
                GPU_PHASE_TICKS[2].fetch_add(stamps[3] - stamps[2], Ordering::Relaxed);
                GPU_PHASE_TICKS[5].fetch_add(1, Ordering::Relaxed);
            }
            if has_check {
                GPU_PHASE_TICKS[3].fetch_add(stamps[4].saturating_sub(stamps[3]), Ordering::Relaxed);
                GPU_PHASE_TICKS[6].fetch_add(1, Ordering::Relaxed);
            }
        }
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        // SAFETY: plain object creation.
        let copying = relay_copy().then(|| unsafe {
            (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                list.Close()?;
                let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                    ..Default::default()
                })?;
                Ok(((allocator, list), queue))
            })()
        });
        let (list, queue) = match copying {
            Some(Ok((list, queue))) => (list, Some(queue)),
            Some(Err(e)) => {
                tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                (self.make_prelude()?, None)
            }
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight. `meanwhile` is called while the fetch is on its way, if
    /// there is one.
    fn relay_card_back(&self, plans: &[(&CardPlan, u64)], fetch: &mut Option<RelayFetch>, meanwhile: &mut dyn FnMut()) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        let differs = differs.map(|(differs, dwords)| unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) });
        if let Some(differs) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let mut seen = std::collections::HashSet::new();
            for &(plan, behind) in plans {
                plan.picked_found(differs);
                #[cfg(feature = "diagnostics")]
                plan.no_store_found(differs);
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .filter(|r| !r.picked)
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| torn::flagged(d));
                            let wanted = suspects.map_or(flagged, |s| s.wanted((r.shadow.id(), r.span.first + p), flagged));
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, wanted)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck::on() {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    let mut include = |p| {
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !seen.contains(&(copy, lo, hi)) {
                            let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                            if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                land::count(land::stat::HAD, 1);
                                land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                if land::skip_on() {
                                    return;
                                }
                            }
                            if upcheck::on() {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            seen.insert((copy, lo, hi));
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    };
                    if readback_batch::enabled() {
                        readback_batch::selected(&fetched, copy, r.span.first, r.span.pieces).for_each(include);
                    } else {
                        for p in 0..r.span.pieces {
                            if fetched.binary_search(&(copy, r.span.first + p)).is_ok() {
                                include(p);
                            }
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let check = (torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some()))
            .then(|| torn::Check::new(plans.iter().map(|p| p.0), differs.unwrap_or_default(), &mut pieces));
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        let ahead = match copy_queue {
            Some(_) => 0,
            None => line().target,
        };
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                let copies = check.as_ref().map_or(&pieces, |c| &c.copies);
                if readback_batch::enabled() {
                    readback_batch::record(copies, |shadow, lo, hi, at| {
                        list.CopyBufferRegion(&buffer, at, &shadow.buffer, lo as u64, (hi - lo) as u64);
                    });
                } else {
                    for (shadow, lo, hi, at) in copies {
                        list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                    }
                }
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let _fetching = crate::timeline::span("landing: fetching pieces");
                if let Some(queue) = &copy_queue {
                    queue.ExecuteCommandLists(&lists);
                    queue.Signal(&fence, sent)?;
                    meanwhile();
                    fence.SetEventOnCompletion(sent, event)?;
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(None);
                    WaitForSingleObject(event, INFINITE);
                    return Ok(behind);
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                flush_async_send();
                self.queue.ExecuteCommandLists(&lists);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                meanwhile();
                fence.SetEventOnCompletion(sent, event)?;
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(None);
                WaitForSingleObject(event, INFINITE);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let mut written = 0;
        if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs(&titles);
            let put = std::sync::atomic::AtomicU64::new(0);
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                if let Some(check) = &check {
                    for i in jobs[j].clone() {
                        // SAFETY: as below.
                        unsafe { check.look(i, data) };
                    }
                }
                let mut notes = land::Notes::default();
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                    let addressed: Vec<(usize, usize, usize)> =
                        run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)).collect();
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run, and the next waits
                    // for this call.
                    put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::CARD_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
        } else {
            let mut title = Vec::new();
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = &check {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                let plans: Vec<(&CardPlan, u64)> = flights.iter().filter_map(|f| Some((f.card.as_ref()?, f.fence))).collect();
                // (Each byte once: the ranges are joined.)
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in flight.back.iter().filter(|(shadow, _)| !shadow.carded()) {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => all.extend_from_slice(ranges),
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                let mut hand_back = relay_hand_back(&back);
                stage.next("landing: copies in the card's memory");
                self.relay_card_back(&plans, fetch, &mut || {
                    if crate::land::on() {
                        let _looking = crate::timeline::span("landing: looking through copies, beside the fetch");
                        hand_back.look(crate::land::stat::SCAN_BESIDE);
                    }
                });
                stage.next("landing: copies in the PC's memory");
                hand_back.merge();
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        stage.next("landing: read-backs, telling the title");
        let mut last = 0;
        let mut landed = Vec::new();
        let mut telling = std::time::Instant::now();
        if relay_wake_early() {
            // Pass 1: guest-visible read-backs, bottom-of-pipe writes, and
            // fence signals strictly in `items` order, then wake
            // `victory-submit` immediately before host-only table/card cleanup.
            let mut runs = Vec::new();
            let mut woke_guest = false;
            for item in items {
                telling = match item {
                    Late::Run(flight) => {
                        last = flight.number;
                        let rb_start = std::time::Instant::now();
                        {
                            let guards: Vec<_> = flight.lists.iter().map(|l| l.host().deferred()).collect();
                            let texture_backs: Vec<&crate::texback::Back> =
                                flight.order.iter().flat_map(|&i| guards[i].texture_backs.iter()).collect();
                            crate::land::count(crate::land::stat::RB_TEXTURE_COUNT, texture_backs.len() as u64);
                            crate::texback::land_many(&texture_backs);
                        }
                        let textures_done = crate::land::spent(crate::land::stat::RB_TEXTURES, rb_start);
                        for &i in &flight.order {
                            read_backs_buffers(flight.lists[i].host());
                        }
                        let done_from = crate::land::spent(crate::land::stat::RB_BUFFERS, textures_done);
                        runs.push(flight);
                        crate::land::spent(crate::land::stat::READ_BACKS, done_from)
                    }
                    Late::Write(at, what, bytes) => {
                        what.write(at as *mut u8, bytes);
                        woke_guest = true;
                        crate::land::spent(crate::land::stat::TOLD, telling)
                    }
                    Late::Signal(fence, value) => {
                        crate::fence::set(fence as crate::object::This, value);
                        woke_guest = true;
                        crate::land::spent(crate::land::stat::TOLD, telling)
                    }
                };
            }
            if woke_guest {
                crate::queue::line_moved();
            }
            // Pass 2: host-only resource cleanup (card slots, dynamic tables).
            for mut flight in runs {
                let done_from = std::time::Instant::now();
                if let Some(card) = flight.card {
                    self.card_done(card);
                }
                if let Some(own) = flight.own {
                    own.landed();
                }
                crate::land::spent(crate::land::stat::RB_DONE, done_from);
                for detached in &mut flight.lists {
                    detached.release_tables();
                }
                landed.push((flight.lists, flight.order));
                telling = crate::land::spent(crate::land::stat::READ_BACKS, done_from);
            }
        } else {
            for item in items {
                telling = match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        let rb_start = std::time::Instant::now();
                        {
                            let guards: Vec<_> = flight.lists.iter().map(|l| l.host().deferred()).collect();
                            let texture_backs: Vec<&crate::texback::Back> =
                                flight.order.iter().flat_map(|&i| guards[i].texture_backs.iter()).collect();
                            crate::land::count(crate::land::stat::RB_TEXTURE_COUNT, texture_backs.len() as u64);
                            crate::texback::land_many(&texture_backs);
                        }
                        let textures_done = crate::land::spent(crate::land::stat::RB_TEXTURES, rb_start);
                        for &i in &flight.order {
                            read_backs_buffers(flight.lists[i].host());
                        }
                        let done_from = crate::land::spent(crate::land::stat::RB_BUFFERS, textures_done);
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        if let Some(own) = flight.own {
                            own.landed();
                        }
                        crate::land::spent(crate::land::stat::RB_DONE, done_from);
                        for detached in &mut flight.lists {
                            detached.release_tables();
                        }
                        landed.push((flight.lists, flight.order));
                        crate::land::spent(crate::land::stat::READ_BACKS, telling)
                    }
                    Late::Write(at, what, bytes) => {
                        what.write(at as *mut u8, bytes);
                        crate::land::spent(crate::land::stat::TOLD, telling)
                    }
                    Late::Signal(fence, value) => {
                        crate::fence::set(fence as crate::object::This, value);
                        crate::land::spent(crate::land::stat::TOLD, telling)
                    }
                };
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            bury(last);
        }
        stage.next("landing: the rest");
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                landing,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            landing.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                    ranges.extend(flight.texture_back_ranges.iter().copied());
                }
            }
            join_ranges(written, ranges);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        #[cfg(feature = "diagnostics")]
        plan.no_store_found(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    list.Close()?;
                    flush_async_send();
                    self.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                    self.card_sent();
                    *submitted += 1;
                    self.queue.Signal(&self.fence, *submitted)?;
                    SUBMITTED_FENCE.fetch_max(*submitted, Ordering::Release);
                    self.fence.SetEventOnCompletion(*submitted, self.event)?;
                    let was_working = working(false);
                    WaitForSingleObject(self.event, INFINITE);
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        // Behind what the title's queues were given before it.
        crate::queue::before_sync();
        let _ = self.submit(runs, &[], false);
    }

    /// Runs a closed internal upload-only host list synchronously without
    /// draining title queues (`queue::before_sync`), so it is deadlock-safe
    /// when invoked from `VICTORY_THIN=1` worker threads. Settles in-flight
    /// GPU work and waits for the upload list's fence before returning.
    pub(crate) fn execute_sync_internal(&self, list: &HostList) {
        let _ = self.submit(&[list], &[], false);
    }

    /// No GPU wait: a diagnostic worker only snapshots while a new
    /// submission cannot reuse that recorded list's readback slot.
    pub(crate) fn try_surface_snapshot<T>(&self, read: impl FnOnce() -> T) -> Option<T> {
        let _submitting = self.submitted.try_lock().ok()?;
        Some(read())
    }

    /// A queue's submission with [`late`]: the host lists `lists`, taken
    /// from the title's, go to the card in `order` and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// ([`late`] lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>) {
        self.execute_parts(lists, order, &[]);
    }

    /// [`Host::execute_late`] of parts of submissions in one: another begins
    /// at each place of `order` in `parts` ([`joins`]).
    pub(crate) fn execute_parts(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        if let Some(cut) = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            card_steps::cut_for(&runs)
        } {
            match split(lists, order, cut) {
                Ok([(lists, order), (more, behind)]) => {
                    let first: Vec<usize> = parts.iter().copied().filter(|&p| p < cut).collect();
                    let second: Vec<usize> = parts.iter().filter(|&&p| p > cut).map(|p| p - cut).collect();
                    self.execute_parts(lists, order, &first);
                    self.execute_parts(more, behind, &second);
                }
                Err((lists, order)) => self.send_late(lists, order, parts),
            }
            return;
        }
        self.send_late(lists, order, parts);
    }

    fn send_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, parts, true)
        };
        let Some((mut submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let after = std::time::Instant::now();
        let told = !sent.writes.is_empty();
        let sizes = crate::memory::asked_sizes(order.iter().map(|&i| lists[i].host()));
        let priority = if priority_readback_on() {
            let mut items = Vec::new();
            for &i in &order {
                let d = lists[i].host().deferred();
                if !d.priority_readbacks.is_empty() {
                    items.extend(d.priority_readbacks.iter().cloned());
                }
            }
            items
        } else {
            Vec::new()
        };
        let priority_fence = *submitted;
        let priority_after = sent
            .card
            .as_ref()
            .map_or_else(|| *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()), |c| c.sent_as);
        let most = {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += order.len();
            *target = *submitted;
            items.push(Late::Run(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            *flying >= late_most()
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        if !priority.is_empty() {
            enqueue_priority_readbacks(priority_fence, priority_after, priority);
        }
        if told && !late_writes() {
            self.settle(&mut submitted, WHY_WRITES);
        } else if sizes {
            self.settle(&mut submitted, WHY_READ);
        } else if most && relay_exact() {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        } else if most {
            self.settle(&mut submitted, WHY_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        // With the relay active, `relay_land` wakes `victory-late-wait` to
        // reset and recycle landed lists off the submit thread; only help
        // inline if the helper falls far behind.
        let land_inline = !relay() || line().landed.len() > bury_lag() as usize + 8;
        if land_inline {
            let _landing = crate::timeline::span("landed lists reset and given back");
            land();
        }
        AFTER_SEND.fetch_add(after.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]); 0 if
    /// it ran and was waited for after all.
    fn execute_own(&self, list: &HostList) -> u64 {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], &[], true) else {
            return 0;
        };
        let number = sent.number;
        {
            let mut line = line();
            let Line { line: items, written, lists: flying, target, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.texture_back_ranges.iter().copied()),
            );
            *flying += 1;
            *target = *submitted;
            items.push(Late::Run(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their bottom-of-pipe writes and the fence
    /// signals behind them. `submitted` is the submission lock's value;
    /// `why` one of the `WHY_` places. Nothing happens if nothing flies.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    fn settle(&self, submitted: &mut u64, why: usize) {
        flush_async_send();
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.iter().filter(|i| matches!(i, Late::Run(_))).count();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                // SAFETY: the fence and event are ours, under the
                // submission lock; `submitted` is the last value signalled.
                unsafe {
                    match self.fence.SetEventOnCompletion(*submitted, self.event) {
                        Ok(()) => {
                            working(false);
                            #[cfg(feature = "diagnostics")]
                            let _card = crate::timeline::card_wait(Some(*submitted));
                            WaitForSingleObject(self.event, INFINITE);
                            stood(waiting);
                            working(true);
                        }
                        Err(e) => tracing::warn!(error = %e, "submissions sent ahead not waited for"),
                    }
                }
                let gpu = waiting.elapsed();
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .filter_map(|i| match i {
                            Late::Run(f) => Some(f),
                            _ => None,
                        })
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for item in &items {
                    let Late::Run(flight) = item else {
                        continue;
                    };
                    if let Some(card) = &flight.card {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for item in items {
                match item {
                    Late::Run(mut flight) => {
                        last = flight.number;
                        let rb_start = std::time::Instant::now();
                        {
                            let guards: Vec<_> = flight.lists.iter().map(|l| l.host().deferred()).collect();
                            let texture_backs: Vec<&crate::texback::Back> =
                                flight.order.iter().flat_map(|&i| guards[i].texture_backs.iter()).collect();
                            crate::land::count(crate::land::stat::RB_TEXTURE_COUNT, texture_backs.len() as u64);
                            crate::texback::land_many(&texture_backs);
                        }
                        let textures_done = crate::land::spent(crate::land::stat::RB_TEXTURES, rb_start);
                        for &i in &flight.order {
                            read_backs_buffers(flight.lists[i].host());
                        }
                        let done_from = crate::land::spent(crate::land::stat::RB_BUFFERS, textures_done);
                        if let Some(card) = flight.card {
                            self.card_done(card);
                        }
                        crate::land::spent(crate::land::stat::RB_DONE, done_from);
                        for detached in &mut flight.lists {
                            detached.release_tables();
                        }
                        landed.push((flight.lists, flight.order));
                    }
                    Late::Write(at, what, bytes) => what.write(at as *mut u8, bytes),
                    Late::Signal(fence, value) => crate::fence::set(fence as crate::object::This, value),
                }
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// For a submission of `runs` that refreshes the ranges `stale` of host
    /// copies, which flights may be writing and the title wrote too
    /// ([`stale_under_flights`]): the flights land first. `ranges` are
    /// those of the submission's one asking, which is made again.
    ///
    /// With [`card_steps`] only the flights that declared them: a range of
    /// a copy nobody declared any more is refreshed like any other. What
    /// they landed is title memory written, so everything is asked and
    /// looked at again; what is left after three times waits as before.
    fn settle_stale(
        &self,
        submitted: &mut u64,
        runs: &[&HostList],
        mut stale: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        ranges: &[(usize, usize)],
    ) {
        if relay_exact() && card_steps::stage() > 0 {
            for _ in 0..3 {
                #[cfg(feature = "diagnostics")]
                blame_stale(&stale);
                relay_wait(WHY_STALE, |_| stale.iter().all(|(shadow, from, to)| !shadow.writes_pending_in(*from, *to)));
                crate::watch::ask_once(ranges);
                stale = stale_under_flights(runs);
                if stale.is_empty() {
                    return;
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        blame_stale(&stale);
        self.settle(submitted, WHY_STALE);
        crate::watch::ask_once(ranges);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    fn submit<'a>(&'a self, runs: &[&HostList], parts: &[usize], late: bool) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // Upscalings these lists recorded, in submission order: the next
        // present tags the latest (frame generation).
        for run in runs {
            run.take_coming_if_pending();
            let id = run.take_upscale();
            if id != 0 {
                crate::streamline::submitted(id);
            }
            let id = run.take_hudless();
            if id != 0 {
                crate::streamline::hudless_submitted(id);
            }
        }
        let was_working = working(true);
        submitting(1, runs.len());
        let heaps_on = crate::port_journal::on();
        // The round of the heaps' records asked for when the title submitted
        // these lists, if that is known (`crate::heap_marks`, 0: not).
        let heaps_mark = if late && !heaps_on { crate::heap_marks::needed() } else { 0 };
        let first_heaps = (late && !heaps_on && heaps_mark == 0 && heap_sync_first()).then(crate::descriptor::begin_sync_heaps);
        let ahead = Split::begin();
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        stage.next("submit: steps given to the card");
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let mut batch = Batch::reused();
        // Overlap `card_steps(runs)` (~1.15 ms) with `copy_spans_and_front` +
        // `watch::ask_once` (~2.80 ms) on `VICTORY_SUBMIT_FAST=1`: `card_steps`
        // only reads `runs` and uses `land::each_under`, never `watch::*` or
        // `shadow::wide*`, so running it on one hot `wide` worker hides its
        // entire wall time behind `ask_once`.
        let overlap_card_steps = late
            && submit_fast()
            && crate::watch::once()
            && refresh_front()
            && !wide_plan()
            && !upcheck::on()
            && card_steps::stage() > 0
            && relay_exact()
            && !line().written.is_empty();
        let _hot = crate::shadow::hot();
        let mut pre_asked = false;
        let mut pre_find_ns = 0u64;
        let mut pre_ask_ns = 0u64;
        let own = if overlap_card_steps {
            // Drain any Class 2 retired buffers before `ask_once` so any
            // materialization writes land before `GetWriteWatch` resets pages.
            crate::gpu_owned::drain_retired_buffers();
            struct SendRuns(*const & 'static HostList, usize);
            // SAFETY: `runs` outlives `wide_join`, `card_steps` only reads
            // `runs` through each list's `Mutex<Deferred>`, and D3D12 COM
            // handles are free-threaded.
            unsafe impl Send for SendRuns {}
            struct SendHost(*const Host);
            // SAFETY: `self` outlives `wide_join` and `card_steps` only uses
            // thread-safe pools and D3D12 device/list methods.
            unsafe impl Send for SendHost {}
            struct SendTaken(Option<card_steps::Taken>);
            // SAFETY: `Taken` owns a newly recorded `HostList` and buffer
            // transferred exclusively back to the submitting thread.
            unsafe impl Send for SendTaken {}
            // SAFETY: lifetime erased only for the duration of `wide_join`.
            let send_runs = SendRuns(runs.as_ptr().cast(), runs.len());
            let send_host = SendHost(self as *const Host);
            let (SendTaken(own), (find_ns, ask_ns)) = crate::shadow::wide_join(
                move || {
                    let send_runs = send_runs;
                    let send_host = send_host;
                    // SAFETY: `self` and `runs` remain alive until `wide_join` returns.
                    let (host, slice): (&Host, &[&HostList]) = unsafe {
                        (&*send_host.0, std::slice::from_raw_parts(send_runs.0.cast(), send_runs.1))
                    };
                    SendTaken(host.card_steps(slice))
                },
                || {
                    let t0 = std::time::Instant::now();
                    batch.copy_spans_and_front(runs, parts);
                    let Batch { spans, ranges, .. } = &mut batch;
                    ranges.clear();
                    ranges.extend(spans.iter().filter(|s| s.1 < s.2 && s.0.asked_ahead()).map(|s| (s.1, s.2)));
                    let find_ns = t0.elapsed().as_nanos() as u64;
                    let t1 = std::time::Instant::now();
                    crate::watch::ask_once(&batch.ranges);
                    let ask_ns = t1.elapsed().as_nanos() as u64;
                    (find_ns, ask_ns)
                },
            );
            pre_asked = true;
            pre_find_ns = find_ns;
            pre_ask_ns = ask_ns;
            let now = std::time::Instant::now();
            let total = (now - ahead.0.replace(now)).as_nanos() as u64;
            // Credit only the residual wait beyond `find_ns + ask_ns` to
            // `SPLIT[12]` so `SPLIT[0]` + `SPLIT[12]` never double-count.
            SPLIT[12].fetch_add(total.saturating_sub(find_ns.saturating_add(ask_ns)), Ordering::Relaxed);
            own
        } else {
            let own = if late { self.card_steps(runs) } else { None };
            ahead.part(12);
            own
        };
        stage.next("submit: waiting for flights it reads from");
        let mut waited_for_flights = false;
        // The card took steps, and a copy at its place needs flights' bytes all the same: only
        // until those flights have landed (`VICTORY_PLACED_WAIT=1`).
        if let Some(taken) = &own
            && !taken.placed_wait().is_empty()
        {
            card_steps::wait_for_placed(taken.placed_wait());
            waited_for_flights = true;
        }
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && let Some(why) = late_blocked(runs)
        {
            waited_for_flights = true;
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none() && !card_steps::copied_read(&card_steps::copies(line), runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted.
        // Renderer port #7 (`crate::port_journal`) when enabled, else `crate::heap_marks` / `heap_sync_first`.
        let heaps_synced = if heaps_on {
            match crate::port_journal::needed() {
                0 => crate::descriptor::begin_sync_heaps(),
                mark => crate::descriptor::begin_sync_heaps_after(mark),
            }
        } else {
            match first_heaps {
                Some(first) if !waited_for_flights => {
                    HEAP_SYNC_FIRST[0].fetch_add(1, Ordering::Relaxed);
                    first
                }
                first => {
                    if let Some(first) = first {
                        HEAP_SYNC_FIRST[1].fetch_add(1, Ordering::Relaxed);
                        std::mem::forget(first);
                    }
                    if heaps_mark != 0 && !waited_for_flights {
                        crate::descriptor::begin_sync_heaps_after(heaps_mark)
                    } else {
                        crate::descriptor::begin_sync_heaps()
                    }
                }
            }
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        // The plan for two queues: the textures' states before the preludes move them.
        let probe = two_queues::on().then(|| two_queues::probe(runs));
        stage.next("submit: the sweep");
        // Batch-demote any Class 2 buffer that tripped its VEH circuit-breaker
        // on one FastCopy submit before the next submission reads/refreshes it.
        if !pre_asked {
            crate::gpu_owned::drain_retired_buffers();
        }
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500 {
            // `sweep()` only trims completed/idle pools and retires idle
            // resources through `retire()`, so it does not need a full-GPU
            // pipeline drain unless diagnostic `upcheck::at_rest` is enabled.
            if upcheck::on() {
                self.settle(&mut submitted, WHY_SYNC);
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let behind = late && flying();
        stage.next("submit: gathering what to ask about");
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if crate::watch::once() {
            if pre_asked {
                SPLIT[8].fetch_add(pre_find_ns, Ordering::Relaxed);
                SPLIT[0].fetch_add(pre_find_ns.saturating_add(pre_ask_ns), Ordering::Relaxed);
                if waited_for_flights {
                    // Flights landed while waiting, copying shader writes into
                    // title memory; re-run `ask_once` over the current ranges.
                    // (The card's list is among them only with `VICTORY_PLACED_WAIT=1`.)
                    if let Some(own) = &own {
                        let mut extra = Vec::new();
                        batch.merge_own_list(own.list(), &mut extra);
                        batch.ranges.extend_from_slice(&extra);
                    }
                    crate::watch::ask_once(&batch.ranges);
                    split.part(0);
                } else {
                    if let Some(own) = &own {
                        let mut extra = Vec::new();
                        batch.merge_own_list(own.list(), &mut extra);
                        if !extra.is_empty() {
                            batch.ranges.extend_from_slice(&extra);
                            crate::watch::ask_once_more(&extra);
                        }
                    }
                    split.part(0);
                }
            } else {
                if submit_fast() && refresh_front() && !wide_plan() {
                    batch.copy_spans_and_front(runs, &parts);
                } else {
                    batch.copy_spans(runs);
                }
                let Batch { spans, ranges, .. } = &mut batch;
                ranges.clear();
                ranges.extend(spans.iter().filter(|s| s.1 < s.2 && s.0.asked_ahead()).map(|s| (s.1, s.2)));
                SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
                stage.next("submit: asking the write watch");
                crate::watch::ask_once(&batch.ranges);
                split.part(0);
            }
            stage.next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = if behind { batch.stale_under_flights() } else { Vec::new() };
            if !stale.is_empty() {
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &batch.ranges);
                settled += settling.elapsed();
            }
        } else if behind && !stale_under_flights(runs).is_empty() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            settled += settling.elapsed();
        }
        split.part(1);
        // What flights in the air may write, and whether one is.
        let (air, in_air) = {
            let line = line();
            (line.written.clone(), line.line.iter().any(|l| matches!(l, Late::Run(_))))
        };
        if in_air && (cfg!(feature = "diagnostics") || !submit_fast()) {
            let t_kept = submit_split_on().then(std::time::Instant::now);
            count_kept_under_flights(runs, &air, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
            if let Some(t) = t_kept {
                STEPS_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        stage.next("submit: refreshes ahead of writes");
        if refresh_front() {
            batch.refresh_front(runs, &parts);
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
        }
        stage.next("submit: the lists' steps");
        let sub_split = submit_split_on();
        let fast = submit_fast();
        let mut prelude_ns = 0u64;
        let mut prelude_jobs: Vec<(usize, usize, PreludePlan)> = Vec::new();
        for list in runs {
            list.run_deferred(&mut batch, &air, |i| own.as_ref().is_some_and(|own| own.takes(list, i)));
            let t_pre = sub_split.then(std::time::Instant::now);
            firsts.push(lists.len());
            // (None unless `VICTORY_PRELUDE_UPLOADS=1`.)
            let uploads = list.prelude_uploads(&mut batch);
            if fast {
                if let Some(plan) = list.prelude_plan(uploads) {
                    let slot = lists.len();
                    lists.push(None);
                    prelude_jobs.push((slot, std::ptr::from_ref(*list) as usize, plan));
                }
            } else if let Some(prelude) = list.prelude(&uploads) {
                lists.push(Some(prelude));
            }
            lists.push(list.list.cast().ok());
            if let Some(t) = t_pre {
                prelude_ns += t.elapsed().as_nanos() as u64;
            }
        }
        if sub_split && prelude_ns > 0 {
            STEPS_SPLIT[4].fetch_add(prelude_ns, Ordering::Relaxed);
        }
        batch.fill();
        let t_post = sub_split.then(std::time::Instant::now);
        batch.need(join::Need::End);
        stage.next("submit: the last refreshes");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        let snapshots = || {
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
            snapshots.elapsed().as_nanos() as u64
        };
        let heaps_after_writes = if join::late() {
            batch.finish_late(
                || {
                    split.part(2);
                    stage.next("submit: snapshots");
                    snapshots();
                },
                crate::watch::ask_once_end,
            );
            batch.note_room();
            batch.heap_writes.finish(heaps_on)
        } else {
            batch.last_flush();
            batch.note_room();
            crate::watch::ask_once_end();
            let heaps_after = batch.heap_writes.finish(heaps_on);
            if let Some(t) = t_post {
                STEPS_SPLIT[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            split.part(2);
            stage.next("submit: snapshots");
            let took = snapshots();
            batch.snapshots_took(took);
            heaps_after
        };
        split.part(3);
        stage.next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let picked = crate::picked::declare(runs);
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = if submit_fast() {
            std::mem::take(&mut batch.declared)
        } else {
            declared_writes(runs)
        };
        // Sent ahead through the sender: the predicate of the enqueue below.
        let sender_ok = late && async_send_on() && !cfg!(feature = "diagnostics");
        let card = self.card_before(&declared, &picked, flown, &mut prelude_jobs, &mut lists, sender_ok);
        if !prelude_jobs.is_empty() {
            let t_pre = sub_split.then(std::time::Instant::now);
            let n_jobs = prelude_jobs.len();
            let unique_lists = n_jobs >= 4
                && !(0..n_jobs).any(|i| (i + 1..n_jobs).any(|j| prelude_jobs[i].1 == prelude_jobs[j].1));
            if unique_lists {
                struct JobSlot(std::cell::UnsafeCell<Option<PreludePlan>>);
                unsafe impl Sync for JobSlot {}
                struct OutSlot(std::cell::UnsafeCell<Option<ID3D12CommandList>>);
                unsafe impl Sync for OutSlot {}
                let list_ptrs: Vec<usize> = prelude_jobs.iter().map(|j| j.1).collect();
                let list_slots: Vec<usize> = prelude_jobs.iter().map(|j| j.0).collect();
                let plans: std::sync::Arc<Vec<JobSlot>> = std::sync::Arc::new(
                    prelude_jobs
                        .into_iter()
                        .map(|(_, _, p)| JobSlot(std::cell::UnsafeCell::new(Some(p))))
                        .collect(),
                );
                let out: std::sync::Arc<Vec<OutSlot>> = std::sync::Arc::new(
                    (0..n_jobs)
                        .map(|_| OutSlot(std::cell::UnsafeCell::new(None)))
                        .collect(),
                );
                let plans_w = plans.clone();
                let out_w = out.clone();
                crate::shadow::wide_each(n_jobs, move |i| {
                    let list = unsafe { &*(list_ptrs[i] as *const HostList) };
                    let plan = unsafe { (*plans_w[i].0.get()).take() };
                    if let Some(plan) = plan {
                        let cmd = list.record_prelude(&plan);
                        unsafe { *out_w[i].0.get() = cmd };
                    }
                });
                for (i, slot) in list_slots.into_iter().enumerate() {
                    lists[slot] = unsafe { (*out[i].0.get()).take() };
                }
            } else {
                for (slot, list_ptr, plan) in prelude_jobs {
                    let list = unsafe { &*(list_ptr as *const HostList) };
                    lists[slot] = list.record_prelude(&plan);
                }
            }
            if let Some(t) = t_pre {
                STEPS_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        let card = no_store::predicted(card, runs, &picked);
        if let Some(probe) = probe {
            let finished = FINISHED.load(Ordering::Acquire);
            two_queues::place(probe, this_submission, card.is_some(), own.is_some(), runs.len(), finished);
        }
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        // (`VICTORY_SYNC_JOIN=1`) Prepend `card_sync` to the submission's batch
        // so it runs strictly before `card_steps` and title lists without a
        // separate `ExecuteCommandLists` submission boundary.
        // (`VICTORY_CARD_RECORD_SENDER=1`) Lists the sender records: their
        // slots are reserved here, where the recorded ones would go, empty.
        let mut card = card;
        let mut frozen = card.as_mut().and_then(|c| c.frozen.take());
        let sync_slot = card.as_ref().and_then(|c| c.sync.clone()).map(Some).or_else(|| {
            frozen.as_ref().is_some_and(|f| f.sync.is_some()).then_some(None)
        });
        // A title list can leave a buffer promoted to COPY_DEST. Buffers
        // decay to COMMON between ExecuteCommandLists calls, so submit
        // the compare separately before signalling this submission's fence
        // (D3D12 Error 538 fix; cc34409). Keep it in `lists`
        // so diagnostic end markers still follow it.
        let check_slot = card.as_ref().and_then(|c| c.check.clone()).map(Some).or_else(|| {
            frozen.as_ref().is_some_and(|f| f.check.is_some()).then_some(None)
        });
        let (sync_at, compare_at) = place_card_lists(&mut lists, &mut firsts, sync_slot, check_slot);
        if let Some(frozen) = frozen.as_mut() {
            if frozen.sync.is_some() {
                frozen.sync_at = sync_at;
            }
            if frozen.check.is_some() {
                frozen.check_at = compare_at;
            }
        }
        // Not going through the sender after all: recorded here, now, before
        // anything can move the slots.
        if !sender_ok
            && let Some(frozen) = frozen.take()
            && let Err(e) = frozen.record_into(self, &mut lists)
        {
            fail(format_args!("{e}"));
        }
        split.part(4);
        stage.next("submit: waiting for the heaps' records");
        let heaps_began = std::time::Instant::now();
        drop(heaps_synced);
        drop(heaps_after_writes);
        let heaps_wait_ns = heaps_began.elapsed().as_nanos() as u64;
        crate::port_journal::heaps_waited(heaps_wait_ns, heaps_on);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_wait_ns);
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        split.part(15);
        let prepared = std::time::Instant::now();
        stage.next("submit: sending");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        let compare_at = if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
            compare_at.map(|at| at + 1)
        } else {
            compare_at
        };
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            let compare_at = if let Some([front, behind]) = self.span_lists_for_target(*submitted) {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
                compare_at.map(|at| at + 1)
            } else {
                compare_at
            };
            let ecl_join = ecl_join_on();
            let cuts: Vec<usize> = if ecl_join {
                Vec::new()
            } else {
                parts.iter().filter_map(|&n| firsts.get(n).copied()).collect()
            };
            let async_send = async_send_on() && !cfg!(feature = "diagnostics");
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(list.deferred().readback_ranges());
            }
            let writes: Vec<(usize, crate::queue::Written, usize)> =
                runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            if async_send {
                let gpu_owned = crate::gpu_owned::enabled().then(|| {
                    let bop_pins: Vec<(usize, usize)> = writes.iter().map(|&(at, _, bytes)| (at, bytes)).collect();
                    (bop_pins, air, back.clone())
                });
                enqueue_async_send(AsyncSendJob {
                    lists,
                    cuts,
                    compare_at,
                    ecl_join,
                    target: *submitted,
                    gpu_owned,
                    card: frozen.take(),
                });
                if crate::ambient::surfaces::on() {
                    for run in runs {
                        run.submit_light_stamps(&self.fence, *submitted);
                    }
                }
                split.part(5);
            } else {
                let (lists_slice, compare) = lists.split_at(compare_at.unwrap_or(lists.len()));
                // SAFETY: closed lists; the fence is ours.
                let signalled = unsafe {
                    if ecl_join {
                        self.queue.ExecuteCommandLists(&lists);
                    } else {
                        let mut from = 0;
                        for to in cuts.into_iter().chain([lists_slice.len()]) {
                            self.queue.ExecuteCommandLists(&lists_slice[from..to]);
                            from = to;
                        }
                        if !compare.is_empty() {
                            self.queue.ExecuteCommandLists(compare);
                        }
                    }
                    let sig = self.queue.Signal(&self.fence, *submitted);
                    if sig.is_ok() {
                        SUBMITTED_FENCE.fetch_max(*submitted, Ordering::Release);
                    }
                    sig
                };
                awake::sent(&self.device);
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent_on(
                    sending,
                    *submitted,
                    stamp,
                    two_queues::title_kind() == Some(two_queues::COMPUTE),
                );
                self.card_sent();
                stage.next("submit: noting what is in the air");
                if let Err(e) = signalled {
                    fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                } else if crate::ambient::surfaces::on() {
                    for run in runs {
                        run.submit_light_stamps(&self.fence, *submitted);
                    }
                }
                split.part(5);
                // Promote eligible 64 KiB GPU-written pieces to Class 2 ONLY AFTER
                // `ExecuteCommandLists` + `Signal` + `SUBMITTED_FENCE` have completed,
                // excluding any range still in `air` (waiting for `relay` to land) or
                // targeted by bottom-of-pipe writes so `relay`/`land` never hit PAGE_NOACCESS.
                if crate::gpu_owned::enabled() {
                    let split = submit_split_on();
                    let t_pin = split.then(std::time::Instant::now);
                    for &(at, _, bytes) in &writes {
                        crate::gpu_owned::pin_class4_range(at, bytes, "submit_bop_write");
                    }
                    if let Some(t) = t_pin {
                        CARD_SUB_SPLIT[11].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    let t_prom = split.then(std::time::Instant::now);
                    for (shadow, ranges) in &back {
                        if !shadow.carded() || shadow.is_window() {
                            continue;
                        }
                        for &(from, to) in ranges {
                            if !touches(&air, from, to) {
                                crate::gpu_owned::promote_declared(shadow, from, to);
                            }
                        }
                    }
                    if let Some(t) = t_prom {
                        CARD_SUB_SPLIT[7].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }
            }
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                own,
                texture_back_ranges,
                writes,
            };
            batch.give_back();
            working(was_working);
            return Some((submitted, sent));
        }
        let (lists, compare) = lists.split_at(compare_at.unwrap_or(lists.len()));
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            firsts
                .iter()
                .enumerate()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                // Include any leading timeline marker in the first timed group.
                .map(|((i, &a), &b)| &lists[if i == 0 { 0 } else { a }..b])
                .collect()
        } else {
            vec![lists]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [lists];
        submitting(2, runs.len());
        flush_async_send();
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                if i + 1 == groups.len() && !compare.is_empty() {
                    self.queue.ExecuteCommandLists(compare);
                }
                self.card_sent();
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent_on(
                    sending,
                    *submitted,
                    stamp,
                    two_queues::title_kind() == Some(two_queues::COMPUTE),
                );
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _card = crate::timeline::card_wait(Some(*submitted));
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        if crate::ambient::surfaces::on() {
            for run in runs {
                run.submit_light_stamps(&self.fence, *submitted);
            }
        }
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        stage.next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        batch.give_back();
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            if dred_summary() {
                // VICTORY_DRED_SUMMARY: the shape of the stop first, then the
                // few lists it is worth reading, then stop.
                let detail = dred_lists();
                let mut node = crumbs.pHeadAutoBreadcrumbNode;
                let (mut total, mut complete, mut part, mut never) = (0usize, 0usize, 0usize, 0usize);
                while let Some(p) = node.as_ref() {
                    let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                    total += 1;
                    if done == 0 {
                        never += 1;
                    } else if done >= p.BreadcrumbCount {
                        complete += 1;
                    } else {
                        part += 1;
                    }
                    node = p.pNext;
                }
                text.push_str(&format!(
                    "; {total} lists: {complete} complete, {part} stopped part way, {never} never started"
                ));
                let mut node = crumbs.pHeadAutoBreadcrumbNode;
                let (mut shown, mut more) = (0usize, 0usize);
                while let Some(p) = node.as_ref() {
                    let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                    if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                        if shown < detail {
                            let history = std::slice::from_raw_parts(
                                p.pCommandHistory,
                                p.BreadcrumbCount as usize,
                            );
                            let op = history[done as usize].0;
                            let named = [
                                (!p.pCommandListDebugNameW.is_null())
                                    .then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                                (!p.pCommandListDebugNameA.is_null()).then(|| {
                                    std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast())
                                        .to_string_lossy()
                                        .into_owned()
                                }),
                            ]
                            .into_iter()
                            .flatten()
                            .next()
                            .unwrap_or_default();
                            text.push_str(&match op_name(op) {
                                Some(name) => format!(
                                    "; a list stopped at command {done} of {} (op {op} {name}) of \"{named}\"",
                                    p.BreadcrumbCount
                                ),
                                None => format!(
                                    "; a list stopped at command {done} of {} (op {op}) of \"{named}\"",
                                    p.BreadcrumbCount
                                ),
                            });
                            shown += 1;
                        } else {
                            more += 1;
                        }
                    }
                    node = p.pNext;
                }
                if more > 0 {
                    text.push_str(&format!(
                        "; {more} more stopped lists not shown (VICTORY_DRED_LISTS={detail})"
                    ));
                }
                return text;
            }
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&n)?.2.upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> = None;
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// Prepare and record the CPU descriptors for one output-merger call or clear.
    /// D3D12 copies these descriptors during recording. Each thread owns its
    /// scratch heaps through the call, even if it is preempted before recording.
    pub(crate) fn output_views(&self, record: impl FnOnce(&mut OutputViews<'_>)) {
        thread_local! {
            static HEAPS: std::cell::RefCell<Option<OutputHeaps>> = const { std::cell::RefCell::new(None) };
        }
        HEAPS.with(|heaps| {
            let mut heaps = heaps.borrow_mut();
            let heaps = heaps.get_or_insert_with(|| OutputHeaps {
                colors: OutputHeap::new(
                    &self.device,
                    D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT,
                ),
                depth: OutputHeap::new(&self.device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
            });
            record(&mut OutputViews {
                device: &self.device,
                heaps,
                next_rtv: 0,
                has_dsv: false,
            });
        });
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }
}

struct OutputHeaps {
    colors: OutputHeap,
    depth: OutputHeap,
}

struct OutputHeap {
    _heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
}

impl OutputHeap {
    fn new(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, slots: u32) -> Self {
        // SAFETY: a CPU-only heap description and a live device.
        unsafe {
            let heap: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: slots,
                    ..Default::default()
                })
                .unwrap_or_else(|e| fail(format_args!("output descriptor heap: {e}")));
            Self {
                start: heap.GetCPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind) as usize,
                _heap: heap,
            }
        }
    }

    fn slot(&self, index: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.start + index as usize * self.step,
        }
    }
}

pub(crate) struct OutputViews<'a> {
    device: &'a ID3D12Device,
    heaps: &'a OutputHeaps,
    next_rtv: u32,
    has_dsv: bool,
}

impl OutputViews<'_> {
    /// A host render target view, valid within the recording scope.
    pub(crate) fn rtv(
        &mut self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        assert!(self.next_rtv < D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT);
        let slot = self.heaps.colors.slot(self.next_rtv);
        self.next_rtv += 1;
        // SAFETY: this thread owns the slot and the resource is live, or the
        // description supplies the type of a null view.
        unsafe {
            self.device
                .CreateRenderTargetView(resource, desc.map(std::ptr::from_ref), slot)
        };
        slot
    }

    /// A host depth view, valid within the recording scope.
    pub(crate) fn dsv(
        &mut self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        assert!(!std::mem::replace(&mut self.has_dsv, true));
        let slot = self.heaps.depth.slot(0);
        // SAFETY: this thread owns the slot and the resource is live.
        unsafe {
            self.device
                .CreateDepthStencilView(resource, desc.map(std::ptr::from_ref), slot)
        };
        slot
    }
}

/// (`VICTORY_THIN_SPLIT=1`) Per-frame `HostList::reset` & `close` split:
/// `[0] reset_book_ns`, `[1] reset_d3d12_ns`, `[2] close_book_ns`, `[3] close_d3d12_ns`,
/// `[4] reset_calls`, `[5] close_calls`, `[6] close_coming_ns`.
static RESET_CLOSE_SPLIT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn reset_close_split_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let ms = |i: usize| RESET_CLOSE_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / (frames * 1_000_000.0);
    let cnt = |i: usize| RESET_CLOSE_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::info!(
        "HostList reset/close split per frame (VICTORY_THIN_SPLIT=1, all threads): reset(book {:.2}, d3d12 {:.2} ms, {:.0} calls), close(book {:.2} [coming {:.2}], d3d12 {:.2} ms, {:.0} calls)",
        ms(0),
        ms(1),
        cnt(4),
        ms(2),
        ms(6),
        ms(3),
        cnt(5),
    );
}

impl HostList {
    #[inline]
    fn mark_dirty(&self, mask: u32) {
        if list_reuse_fast() && self.dirty_bits.load(Ordering::Relaxed) & mask != mask {
            self.dirty_bits.fetch_or(mask, Ordering::Release);
        }
    }
    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// The list (open) is the title's to record into: its event begins.
    pub(crate) fn title_event(&self) {
        self.events.begin_title(&self.list);
    }

    /// The list (open) records work of ours: its event `name` begins.
    pub(crate) fn ours_event(&self, name: &str) {
        self.events.begin_ours(&self.list, name);
    }

    /// The title's `BeginEvent` on its list, recorded here, its metadata
    /// and data as given (`crate::title_events`).
    pub(crate) fn title_begin(&self, metadata: u32, data: &[u8]) {
        self.events.title_begin(&self.list, metadata, data);
    }

    /// The title's `EndEvent` on its list, recorded here if one of its
    /// events is open (`crate::title_events`).
    pub(crate) fn title_end(&self) {
        self.events.title_end(&self.list);
    }

    /// The title's `SetMarker` on its list, recorded here as given
    /// (`crate::title_events`). With device-removed data kept, a note of
    /// ours stands for it: the report pairs the k-th marker command of the
    /// list with its k-th note. The title's text is not kept.
    pub(crate) fn title_marker(&self, metadata: u32, data: &[u8]) {
        #[cfg(feature = "diagnostics")]
        if dred_on() {
            self.stand_in_note();
        }
        self.events.title_marker(&self.list, metadata, data);
    }

    /// A note for a marker of the title's: as [`HostList::note`] keeps one,
    /// its timestamp included, with a text of ours.
    #[cfg(feature = "diagnostics")]
    fn stand_in_note(&self) {
        let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
        if let Some((heap, _)) = self.stamps()
            && at < STAMPS - 1
        {
            // SAFETY: an open list and our query heap.
            unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
        }
        self.notes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(("a marker of the title's (VICTORY_TITLE_EVENTS; its text is not kept)".to_owned(), None));
    }

    /// How many notes the list keeps.
    #[cfg(all(test, feature = "diagnostics"))]
    pub(crate) fn notes_kept(&self) -> usize {
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// [`HostList::stand_in_note`], for a test.
    #[cfg(all(test, feature = "diagnostics"))]
    pub(crate) fn stand_in_note_for_test(&self) {
        self.stand_in_note();
    }

    pub(crate) fn close(&self) {
        let split_on = crate::draw::thin_split_on();
        let t_close = split_on.then(std::time::Instant::now);
        if split_on {
            RESET_CLOSE_SPLIT[5].fetch_add(1, Ordering::Relaxed);
        }
        let _closing = crate::timeline::span("closing a host list");
        self.left_open[0].store(0, Ordering::Release);
        self.flush_indirect();
        self.events.end_list(&self.list);
        let ours = crate::pass_events::begin(&self.list, "ours: list end");
        if list_reuse_fast() {
            let bits = self.dirty_bits.load(Ordering::Acquire);
            if bits & DIRTY_TWINS != 0 {
                self.twins_to_depth();
            }
            let (wanted, need_indirect, need_budget) = {
                let mut deferred = self.deferred();
                let wanted = if deferred.back_wanted.is_empty() {
                    Vec::new()
                } else {
                    std::mem::take(&mut deferred.back_wanted)
                };
                (wanted, deferred.indirect_readable != 0, deferred.budget_zeroed)
            };
            if !wanted.is_empty() {
                self.textures_back_wanted(wanted);
            }
            if need_indirect {
                let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if let Some((scratch, _)) = scratch {
                    self.indirect_common(&scratch);
                }
            }
            if bits & DIRTY_OPEN_BATCHES != 0 {
                self.batches_common();
                self.dirty_bits.fetch_and(!DIRTY_OPEN_BATCHES, Ordering::Release);
            }
            if need_budget {
                self.card_budget_out();
            }
            if self.has_coming.load(Ordering::Acquire) {
                let t_coming = split_on.then(std::time::Instant::now);
                self.take_coming();
                if let Some(t) = t_coming {
                    RESET_CLOSE_SPLIT[6].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
        } else {
            self.twins_to_depth();
            self.textures_back();
            let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some((scratch, _)) = scratch {
                self.indirect_common(&scratch);
            }
            self.batches_common();
            self.card_budget_out();
            let t_coming = split_on.then(std::time::Instant::now);
            self.take_coming();
            if let Some(t) = t_coming {
                RESET_CLOSE_SPLIT[6].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        if closed_front_enabled() && refresh_front() && !self.has_coming.load(Ordering::Acquire) {
            let started = std::time::Instant::now();
            self.deferred().seal_front(wide_textures());
            CLOSED_FRONT[0].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        ours.end();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        let t_d3d = t_close.map(|t| {
            RESET_CLOSE_SPLIT[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            std::time::Instant::now()
        });
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        if let Some(t) = t_d3d {
            RESET_CLOSE_SPLIT[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = {
            let mut deferred = self.deferred();
            deferred.closed_front = None;
            deferred.copies.len()
        };
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
        self.has_coming.store(true, Ordering::Release);
    }

    /// Collects pending async heap-buffer refreshes if present (lock-free when
    /// none are pending). Called at submit entry when `VICTORY_HEAP_SWEEP_FAST=1`
    /// defers `take_coming` out of `HostList::close`.
    #[inline]
    pub(crate) fn take_coming_if_pending(&self) {
        if self.has_coming.load(Ordering::Acquire) {
            self.take_coming();
        }
    }

    /// The refreshes that were still to come are put among the steps.
    fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            self.has_coming.store(false, Ordering::Release);
            return;
        };
        self.has_coming.store(false, Ordering::Release);
        let found = coming.wait();
        let mut deferred = self.deferred();
        deferred.closed_front = None;
        let at = at.min(deferred.copies.len());
        deferred
            .copies
            .splice(at..at, found.into_iter().map(|(shadow, from, to)| Step::Refresh(shadow, from as usize, (to - from) as usize)));
    }

    pub(crate) fn should_retire(&self) -> bool {
        let cap = if crate::residency::emergency_commit() { 128 } else { 256 };
        self.resets.load(Ordering::Relaxed) >= cap
    }

    /// A new host list for one of the title's lists, left open for the title's
    /// next reset ([`fresh_open`]), or closed now.
    #[cfg(test)]
    pub(crate) fn leave_open(&self) {
        if !fresh_open() {
            self.close();
            return;
        }
        self.left_open[1].store(self.epoch() + 1, Ordering::Relaxed);
        self.left_open[0].store(self.title_calls() + 1, Ordering::Release);
        FRESH_OPEN[0].fetch_add(1, Ordering::Relaxed);
    }

    /// Closed first if left open ([`HostList::leave_open`]).
    pub(crate) fn close_if_left_open(&self) {
        if self.left_open[0].load(Ordering::Acquire) != 0 {
            FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
            self.close();
        }
    }

    /// Whether the list is as [`HostList::leave_open`] left it.
    fn still_left_open(&self) -> bool {
        let calls = self.left_open[0].swap(0, Ordering::AcqRel);
        let epoch = self.left_open[1].swap(0, Ordering::Relaxed);
        if calls == 0 {
            return false;
        }
        if calls == self.title_calls() + 1 && epoch == self.epoch() + 1 {
            return true;
        }
        FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
        self.events.end_list(&self.list);
        // SAFETY: our list, open; what went into it goes with the reset.
        let _ = unsafe { self.list.Close() };
        false
    }

    /// Its prelude to [`PRELUDES`] (or gone, past [`PRELUDES_KEPT`]). Only
    /// after the list's last submission finished.
    pub(crate) fn give_prelude(&self) {
        if !prelude_pool() {
            return;
        }
        let Some(prelude) = self.prelude.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let mut kept = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < PRELUDES_KEPT {
            kept.push(prelude);
        } else {
            drop(kept);
            drop(prelude);
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        let split_on = crate::draw::thin_split_on();
        let t_reset = split_on.then(std::time::Instant::now);
        if split_on {
            RESET_CLOSE_SPLIT[4].fetch_add(1, Ordering::Relaxed);
        }
        let left_open = self.still_left_open();
        self.resets.fetch_add(1, Ordering::Relaxed);
        self.changed_something();
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self._alive.used();
        if list_reuse_fast() {
            let bits = self.dirty_bits.swap(0, Ordering::AcqRel);
            if self.has_coming.swap(false, Ordering::AcqRel) {
                *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            if bits & DIRTY_INDIRECT_RUN != 0 {
                *self.indirect_run.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            self.holding.store(false, Ordering::Relaxed);
            self.upscale.store(0, Ordering::Relaxed);
            self.hudless.store(0, Ordering::Relaxed);
            let had_cp = self.has_constant_producers.swap(false, Ordering::Relaxed);
            self.deferred().clear_reuse_v2(had_cp);
            self.light_marked.store(false, Ordering::Relaxed);
            if bits & DIRTY_STATES != 0 {
                let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
                states.clear();
                if states.capacity() > 512 {
                    states.shrink_to(128);
                }
            }
            self.reads_changed();
            if bits & DIRTY_TWINS != 0 {
                let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
                twins.clear();
                if twins.capacity() > 128 {
                    twins.shrink_to(32);
                }
            }
            self.has_writing_twins.store(false, Ordering::Relaxed);
            self.plane_changed_bindings.store(false, Ordering::Relaxed);
            if bits & DIRTY_PIPELINES != 0 {
                self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
            #[cfg(feature = "diagnostics")]
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
            #[cfg(feature = "diagnostics")]
            self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
            if bits & DIRTY_SCRATCH != 0 {
                let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
                (scratch.current, scratch.used) = (0, 0);
                // Every submission of the list has run: nothing reads its
                // scratch memory any more, and the next list to ask takes it.
                if scratch_pool() {
                    if !scratch.chunks.is_empty() {
                        give_chunks_from(&mut scratch.chunks);
                    }
                } else if !scratch.chunks.is_empty() {
                    self.mark_dirty(DIRTY_SCRATCH);
                }
            }
            if bits & (DIRTY_BATCH_ARGS | DIRTY_OPEN_BATCHES) != 0 {
                self.trim_excess_batches(&SPARE_BATCH, batch_limit);
            }
            if bits & DIRTY_PRELUDE != 0 {
                self.give_prelude();
            }
        } else {
            self.dirty_bits.store(0, Ordering::Release);
            self.has_coming.store(false, Ordering::Release);
            *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
            *self.indirect_run.lock().unwrap_or_else(|e| e.into_inner()) = None;
            self.holding.store(false, Ordering::Relaxed);
            self.upscale.store(0, Ordering::Relaxed);
            self.hudless.store(0, Ordering::Relaxed);
            self.has_constant_producers.store(false, Ordering::Relaxed);
            if submit_fast() {
                self.deferred().clear_reuse();
            } else {
                *self.deferred() = Deferred::default();
            }
            self.light_marked.store(false, Ordering::Relaxed);
            self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.reads_changed();
            self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.has_writing_twins.store(false, Ordering::Relaxed);
            self.plane_changed_bindings.store(false, Ordering::Relaxed);
            self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
            #[cfg(feature = "diagnostics")]
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
            #[cfg(feature = "diagnostics")]
            self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
            {
                let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
                (scratch.current, scratch.used) = (0, 0);
                // Every submission of the list has run: nothing reads its
                // scratch memory any more, and the next list to ask takes it.
                if scratch_pool() {
                    give_chunks(std::mem::take(&mut scratch.chunks));
                }
            }
            self.trim_excess_batches(&SPARE_BATCH, batch_limit);
            self.give_prelude();
        }
        if left_open {
            if let Some(t) = t_reset {
                RESET_CLOSE_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            FRESH_OPEN[1].fetch_add(1, Ordering::Relaxed);
        } else {
            let t_d3d = t_reset.map(|t| {
                RESET_CLOSE_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                std::time::Instant::now()
            });
            let mut allocator = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
            let (allocator, made) = &mut *allocator;
            let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[0]);
            // SAFETY: the list is not executing; a fresh allocator is new and empty.
            let reset = unsafe {
                (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| self.list.Reset(&*allocator, None))
            };
            if let Some(t) = t_d3d {
                RESET_CLOSE_SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if let Err(e) = reset {
                fail(format_args!("a host command list did not reset ({e})"));
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// A title call that may record into the list: flushes any held indirect execution first.
    pub(crate) fn title_call(&self) {
        self.title_calls.fetch_add(1, Ordering::Relaxed);
        self.flush_indirect();
    }

    /// The title calls recorded into the list so far.
    pub(crate) fn title_calls(&self) -> u64 {
        self.title_calls.load(Ordering::Relaxed)
    }

    /// Records the indirect execution held back, if one is: before
    /// anything else is recorded into the list.
    pub(crate) fn flush_indirect(&self) {
        if self.holding.load(Ordering::Relaxed) {
            self.record_held(&mut self.indirect_run());
        }
    }

    /// As [`HostList::flush_indirect`], with the list's run in hand.
    pub(crate) fn record_held(
        &self,
        run: &mut Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>,
    ) {
        if let Some((run, held)) = run.as_mut()
            && let Some(held) = held.take()
        {
            self.holding.store(false, Ordering::Relaxed);
            held.record(&self.list, run);
        }
    }

    /// The list's run of indirect executions ([`crate::indirect::merge`]).
    pub(crate) fn indirect_run(
        &self,
    ) -> std::sync::MutexGuard<'_, Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>> {
        self.mark_dirty(DIRTY_INDIRECT_RUN);
        self.indirect_run.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The list's run holds its execution back from here on.
    pub(crate) fn hold_indirect(&self) {
        self.holding.store(true, Ordering::Relaxed);
    }

    /// The list recorded upscaling `id` (`crate::streamline`).
    pub(crate) fn mark_upscale(&self, id: u64) {
        self.upscale.store(id, Ordering::Relaxed);
    }

    /// The upscaling the list recorded, taken (0 for none).
    pub(crate) fn take_upscale(&self) -> u64 {
        self.upscale.swap(0, Ordering::Relaxed)
    }

    /// The list recorded copy `id` of the colour without the interface
    /// (`crate::streamline`, frame generation).
    pub(crate) fn mark_hudless(&self, id: u64) {
        self.hudless.store(id, Ordering::Relaxed);
    }

    /// The copy the list recorded (0 for none).
    pub(crate) fn hudless(&self) -> u64 {
        self.hudless.load(Ordering::Relaxed)
    }

    /// As [`HostList::hudless`], taken.
    pub(crate) fn take_hudless(&self) -> u64 {
        self.hudless.swap(0, Ordering::Relaxed)
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Number of deferred submission-time steps queued on this list so far
    /// (`VICTORY_TABLE_MEMO=verify` and `VICTORY_LIST_ALIAS_EXACT`).
    pub(crate) fn deferred_steps(&self) -> usize {
        self.deferred().copies.len()
    }

    /// Two numbers, one of which changes whenever something is recorded
    /// in the list that can change what a draw must do before it reads a
    /// view (a texture moved to another state, a step that writes title
    /// memory, after which a refresh copies again, a reset) or, for all
    /// lists, the host copy a view shows may be another one
    /// ([`copies_changed`]). While they stand, making a
    /// view readable a second time records nothing new, if doing it once
    /// did all there is to do for it (`crate::draw`'s `readable`).
    pub(crate) fn reads_epoch(&self) -> (u64, u64) {
        (self.reads.load(Ordering::Relaxed), COPIES_CHANGED.load(Ordering::Relaxed))
    }

    /// Advances when this list records a write that can invalidate buffered reads.
    pub(crate) fn title_write_epoch(&self) -> u64 {
        self.constant_writes.load(Ordering::Relaxed)
    }

    fn reads_changed(&self) {
        self.reads.fetch_add(1, Ordering::Relaxed);
    }

    /// What making a view readable can add to the list, counted: the
    /// moves of textures to other states and the steps that write title
    /// memory ([`HostList::reads_epoch`]), the steps for its submission,
    /// the textures it brings up to date, the textures it has a state for.
    /// For the check that a view read once needs nothing at a second read
    /// (`VICTORY_READ_ONCE=verify`).
    pub(crate) fn recorded(&self) -> (u64, usize, usize, usize) {
        let (steps, textures) = {
            let deferred = self.deferred();
            (deferred.copies.len(), deferred.textures.len())
        };
        // (The list's own count only: other threads move the one for all lists.)
        (self.reads.load(Ordering::Relaxed), steps, textures, self.states.lock().unwrap_or_else(|e| e.into_inner()).len())
    }

    /// Whether any deferred steps or texture state transitions have been
    /// recorded into this list since creation or its last [`HostList::reset`].
    pub(crate) fn has_recorded_work(&self) -> bool {
        !self.deferred().copies.is_empty()
            || !self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32)> {
        let copy = crate::resource::host_copy(resource)?;
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.mark_dirty(DIRTY_STATES);
                self.changed_something();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                    self.reads_changed();
                }
                (before != wanted).then_some((texture, before))
            }
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let wanted = legal_for(copy.flags(), wanted);
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                self.mark_dirty(DIRTY_STATES);
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            self.reads_changed();
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        // Asked for every texture a draw reads: most have no twin.
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        self.mark_dirty(DIRTY_TWINS);
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let was = (u.needs, u.behind, u.writing);
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => {
                u.writing = true;
                self.has_writing_twins.store(true, Ordering::Relaxed);
            }
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        if was != (u.needs, u.behind, u.writing) || copy || colour {
            self.changed_something();
        }
        let plane_due = copy && !colour && twin.plane.is_some();
        if plane_due {
            u.late = true;
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
            if plane_due {
                if plane_now() && self.pass_plane(&depth, &twin) {
                    if let Some(u) = self.twins.lock().unwrap_or_else(|e| e.into_inner())
                        .get_mut(&(std::sync::Arc::as_ptr(&twin) as usize)) {
                        u.late = false;
                    }
                    self.plane_changed_bindings.store(true, Ordering::Relaxed);
                    self.changed_something();
                } else {
                    crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
                }
            }
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// Records the pass that draws the twin of the depth plane of `depth`
    /// into the plane, if `twin` has one, with the moves to the states the
    /// pass needs; the twin is left in the unordered access state. Only
    /// for a list that subsequently restores its title bindings or closes.
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return false };
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        let recorded = record_plane_pass(&self.list, &depth.texture, &plane.texture);
        self.settle(plane, UNORDERED_ACCESS);
        recorded
    }

    pub(crate) fn take_plane_binding_change(&self) -> bool {
        self.plane_changed_bindings.swap(false, Ordering::Relaxed)
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Before the list closes: the depth textures whose twins it wrote last
    /// are given what was written, and left readable by shaders. Shaders
    /// that pick a view from the heap by a computed index are not seen by
    /// `twin_use` and read the depth texture in lists that never name it
    /// (in a captured frame of the title no table names a shadow
    /// map for reading but the pass that fills the next one).
    fn twins_to_depth(&self) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .values_mut()
            .filter(|u| u.behind[0] == Some(true) || u.late)
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            // Nothing of the title's is recorded after this: the pass may
            // leave its own pipeline and target set.
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        if !deferred.back_wanted.iter().any(|target| target.owner() == resource as usize)
            && let Some(target) = crate::texback::Target::new(resource)
        {
            deferred.back_wanted.push(target);
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        self.textures_back_wanted(wanted);
    }

    fn textures_back_wanted(&self, wanted: Vec<crate::texback::Target>) {
        const COPY_SOURCE: u32 = 0x800;
        for target in wanted {
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(&self.list, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// The draw or dispatch just prepared is recorded: the twins it writes
    /// now hold what their depth textures lack.
    pub(crate) fn twins_written(&self) {
        if submit_fast() && !self.has_writing_twins.load(Ordering::Relaxed) {
            return;
        }
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        self.has_writing_twins.store(false, Ordering::Relaxed);
        for u in twins.values_mut().filter(|u| u.writing) {
            u.writing = false;
            u.behind[0] = Some(true);
            self.changed_something();
        }
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. Title
    /// textures whose upload is decided at submission (`uploads`,
    /// `crate::texture::prelude_uploads`) are copied into their host copies
    /// here, right before the list runs.
    fn prelude(&self, uploads: &[(crate::texture::PreludeUpload, bool)]) -> Option<ID3D12CommandList> {
        let plan = self.prelude_plan(uploads.to_vec())?;
        self.record_prelude(&plan)
    }

    /// Sequential state-tracking half of [`HostList::prelude`]: updates each
    /// texture's real state and depth/colour twin flags in exact submission
    /// order, returning the barriers and copies to record (or `None` if empty).
    fn prelude_plan(&self, uploads: Vec<(crate::texture::PreludeUpload, bool)>) -> Option<PreludePlan> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        {
            let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
            if !twins.is_empty() {
                for u in twins.values() {
                    let real = u.twin.behind.load(Ordering::Relaxed);
                    let mut behind = [real & 1 != 0, real & 2 != 0];
                    for side in [0, 1] {
                        if u.needs[side] && behind[side] {
                            syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                            behind = [false; 2];
                        }
                    }
                    let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
                    let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
                    u.twin.behind.store(left, Ordering::Relaxed);
                }
            }
        }
        if syncs.is_empty() && uploads.is_empty() {
            if states.is_empty() {
                return None;
            }
            let mut barriers = Vec::new();
            for (first, last, copy) in states.values() {
                let real = copy.state.swap(*last, Ordering::Relaxed);
                if real != *first {
                    barriers.push(transition(&copy.texture, host_state(real), host_state(*first)));
                }
            }
            if barriers.is_empty() {
                return None;
            }
            return Some(PreludePlan {
                aliasing: Vec::new(),
                to_copy: Vec::new(),
                syncs,
                uploads,
                barriers,
            });
        }
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        // The uploads decided at submission: each host copy to COPY_DEST,
        // and from there to the state the list starts with.
        let mut aliasing = Vec::new();
        for (upload, first_upload) in &uploads {
            let copy = &upload.copy;
            let key = std::sync::Arc::as_ptr(copy) as usize;
            if crate::pool::on() && *first_upload {
                aliasing.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            // SAFETY: a borrowed pointer the barrier never releases.
                            pResourceAfter: unsafe { std::mem::transmute_copy(&copy.texture) },
                        }),
                    },
                });
            }
            let real = copying.get(&key).copied().unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
            if real != COPY_DEST {
                to_copy.push(transition(&copy.texture, host_state(real), host_state(COPY_DEST)));
                if !states.contains_key(&key) {
                    barriers.push(transition(&copy.texture, host_state(COPY_DEST), host_state(real)));
                }
            }
            copying.insert(key, COPY_DEST);
        }
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let real = copy.state.swap(*last, Ordering::Relaxed);
            let real = copying.get(key).copied().unwrap_or(real);
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        if barriers.is_empty() && syncs.is_empty() && uploads.is_empty() {
            return None;
        }
        Some(PreludePlan {
            aliasing,
            to_copy,
            syncs,
            uploads,
            barriers,
        })
    }

    /// Parallelizable D3D12 command-recording half of [`HostList::prelude`].
    fn record_prelude(&self, plan: &PreludePlan) -> Option<ID3D12CommandList> {
        let mut held = self.prelude.lock().unwrap_or_else(|e| e.into_inner());
        if held.is_none() {
            let kept = if prelude_pool() { PRELUDES.lock().unwrap_or_else(|e| e.into_inner()).pop() } else { None };
            *held = kept.or_else(|| host().and_then(|h| h.make_prelude()).map(|p| (p, now_ms())));
            if held.is_some() {
                self.mark_dirty(DIRTY_PRELUDE);
            }
        }
        let Some(((allocator, list), made)) = held.as_mut() else {
            fail(format_args!("no host list for a state prelude"));
        };
        let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[1]);
        let (allocator, list) = (&*allocator, &*list);
        // SAFETY: the prelude is not executing (every submission is waited
        // for); the textures are live. A fresh allocator is new and empty.
        let recorded = unsafe {
            (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| {
                list.Reset(allocator, None)?;
                if !plan.aliasing.is_empty() {
                    list.ResourceBarrier(&plan.aliasing);
                }
                if !plan.to_copy.is_empty() {
                    list.ResourceBarrier(&plan.to_copy);
                }
                for (depth, twin, colour) in &plan.syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
                for (upload, _) in &plan.uploads {
                    upload.record(list);
                }
                if !plan.barriers.is_empty() {
                    list.ResourceBarrier(&plan.barriers);
                }
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host state prelude did not record ({e})"));
        }
        list.cast().ok()
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Injects a lightweight Aftermath marker token on this host command list
    /// when `VICTORY_AFTERMATH=1` (zero cost when off).
    #[inline]
    pub(crate) fn set_aftermath_marker(&self, label: impl FnOnce() -> String) {
        if let Some(ctx) = &self.aftermath {
            ctx.set_marker(&label());
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.builder_memory.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(&self, pipeline: usize, name: &str, kind: u32, count: u32, user: &[u32]) {
        if dred_on() || dred_light() {
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
            self.mark_dirty(DIRTY_PIPELINES);
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(&self, name: &str, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                self.mark_title_write(&mut deferred);
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        self.mark_title_write(&mut deferred);
    }

    fn mark_title_write(&self, deferred: &mut Deferred) {
        deferred.constant_guest_writes += 1;
        match deferred.copies.last() {
            Some(Step::Copy(dst, _, len)) => { deferred.constant_producers.erase(*dst, dst.saturating_add(*len)); }
            Some(Step::Placed(p)) => { deferred.constant_producers.erase(p.dst, p.dst.saturating_add(p.len)); }
            Some(Step::Run(_)) => deferred.constant_producers.clear(),
            _ => {}
        }
        deferred.title_written();
        self.constant_writes.fetch_add(1, Ordering::Relaxed);
        self.changed_something();
        self.reads_changed();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None, len));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows, with the title's declared
    /// constant buffer length (`declared`).
    pub(crate) fn defer_constants(&self, dst: *mut u8, src: *const u8, len: usize, declared: usize, slot: (usize, u32)) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, Some(card_steps::FillTo::Slot(slot.0, slot.1)), declared));
    }

    pub(crate) fn constant_fill_point(&self) -> ConstantFillPoint {
        let deferred = self.deferred();
        ConstantFillPoint::at(self.constant_writes.load(Ordering::Relaxed), &deferred)
    }

    /// Only overlapping guest writes change a captured CBV. Unknown callbacks
    /// can write any guest address. GPU-only and host-only steps are separate.
    pub(crate) fn constants_current(&self, point: &mut ConstantFillPoint, inputs: &[(usize, usize, u64)]) -> bool {
        if inputs.is_empty() || self.constant_writes.load(Ordering::Relaxed) == point.serial {
            return true;
        }
        let deferred = self.deferred();
        if inputs.iter().any(|&(a, b, serial)| deferred.constant_producers.source(a, b).map_or(0, |s| s.0) != serial) {
            return false;
        }
        let start = if point.guest_serial == deferred.constant_guest_writes { deferred.copies.len() } else { point.next_step };
        let writes = &deferred.copies[start..];
        for (i, step) in writes.iter().enumerate() {
            let (first, end) = match step {
                &Step::Copy(dst, _, len) => {
                    let seen = if i == 0 { point.tail_len } else { 0 };
                    (dst.saturating_add(seen), dst.saturating_add(len))
                }
                Step::Placed(copy) => (copy.dst, copy.dst.saturating_add(copy.len)),
                Step::Run(_) => return false,
                _ => continue,
            };
            if first < end && inputs.iter().any(|&(a, b, _)| a < end && first < b) {
                return false;
            }
        }
        *point = ConstantFillPoint::at(self.constant_writes.load(Ordering::Relaxed), &deferred);
        true
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to, len));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        #[cfg(feature = "diagnostics")]
        deferred.no_store.note(key.0, address, len);
        if self.constant_commands.is_some() && deferred.constant_producers.declares(shadow, address, len) {
            self.constant_writes.fetch_add(1, Ordering::Relaxed);
        }
        if !deferred.gpu_written.insert(key) && declare_once() {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GpuWritesAgain, 1);
            return;
        }
        deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
    }

    /// Combines [`HostList::defer_refresh`] and [`HostList::defer_gpu_write`]
    /// under one `deferred` mutex acquisition (`VICTORY_THIN_FAST=1`).
    pub(crate) fn defer_refresh_and_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
        #[cfg(feature = "diagnostics")]
        deferred.no_store.note(key.0, address, len);
        if self.constant_commands.is_some() && deferred.constant_producers.declares(shadow, address, len) {
            self.constant_writes.fetch_add(1, Ordering::Relaxed);
        }
        if !deferred.gpu_written.insert(key) && declare_once() {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GpuWritesAgain, 1);
            return;
        }
        deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    pub(crate) fn lighting_probe(&self, report: crate::ambient::probe::Report) {
        self.deferred().lighting_probes.push(report);
    }

    pub(crate) fn light_stamp(&self, stamp: crate::ambient::surfaces::Stamp) {
        self.deferred().light_serials.push(stamp);
        self.light_marked.store(true, Ordering::Release);
    }

    fn submit_light_stamps(&self, fence: &ID3D12Fence, serial: u64) {
        if self.light_marked.load(Ordering::Acquire) {
            let mut d = self.deferred();
            crate::ambient::surfaces::submit(fence, serial, &mut d.light_serials);
            self.light_marked.store(!d.light_serials.is_empty(), Ordering::Relaxed);
        }
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    pub(crate) fn alias_source_changed(
        &self,
        view: &ID3D12Resource,
        source: &ID3D12Resource,
    ) -> bool {
        let view = view.as_raw() as usize;
        let source = source.as_raw() as usize;
        self.deferred().texture_aliases.insert(view, source) != Some(source)
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset. Sizes up to 1 MiB are served from `UPLOAD_POOL` to avoid
    /// per-frame `MakeResident` and GPU mapping checkpoints on list workers.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        let shared = card_steps::stage() > 1;
        if size <= UPLOAD_POOL_MAX_ITEM {
            let (buffer, data, cap, shared) = take_pooled_upload(host, size, shared)?;
            self.deferred().pooled_uploads.push((buffer.clone(), data, cap, shared));
            return Some((buffer, data as *mut u8));
        }
        let (buffer, data) = if shared { host.shared_buffer(size)? } else { host.upload_buffer(size)? };
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (_, base_gpu, at, data) = self.scratch_at(len)?;
        Some((base_gpu + at, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, base_gpu, at, data) = self.scratch_at(len)?;
        Some((buffer, base_gpu + at, data))
    }

    /// Like [`HostList::scratch_held`], also returning the buffer's cached base
    /// GPU virtual address so callers can build CBV + raw-buffer twin descriptors
    /// with zero `GetGPUVirtualAddress()` COM calls.
    pub(crate) fn scratch_held_gpu(&self, len: u64) -> Option<(ID3D12Resource, u64, u64, *mut u8)> {
        let (buffer, base_gpu, at, data) = self.scratch_at(len)?;
        Some((buffer, base_gpu, base_gpu + at, data))
    }

    /// [`HostList::scratch`]: the buffer, its base GPU VA, the offset in it, and
    /// the CPU pointer.
    fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: live upload buffer.
            let base_gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred().hold_upload(buffer.clone(), len);
            return Some((buffer, base_gpu, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let chunk = &s.chunks[s.current].0;
        let (data, base_gpu, buffer) = (chunk.data, chunk.gpu, chunk.buffer.clone());
        let at = s.used;
        s.used += len;
        self.mark_dirty(DIRTY_SCRATCH);
        Some((buffer, base_gpu, at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        if list_reuse_fast() && self.dirty_bits.load(Ordering::Acquire) & DIRTY_SCRATCH == 0 {
            return 0;
        }
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let budget = self.indirect_budget_from(&budget::SPARE, Some(&budget::SLABS))?;
        let (buffer, data, offset, card) = (&budget.shared, budget.data, budget.offset, budget.card.as_ref());
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            let notes = Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                for k in 0..5 {
                    words.add(k).write_volatile(0);
                }
            });
            deferred.copies.push(Step::Host(notes, (0, 0)));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card, offset);
            }
        }
        // SAFETY: a live buffer; `offset` is a 256-byte aligned slot inside it.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() } + offset)
    }

    fn indirect_budget_from(&self, spare: &budget::Pool, slabs: Option<&budget::Slabs>) -> Option<&budget::Budget> {
        self.budget.get_or_init(|| {
            if let Some(slabs) = slabs {
                let want_card = card_budget() && self.list.cast::<ID3D12GraphicsCommandList2>().is_ok();
                if let Some(memory) = slabs.take(host()?, want_card) {
                    return Some(memory);
                }
            }
            let mut memory = match spare.take() {
                Some(memory) => memory,
                None => {
                    let (shared, data) = host()?.shared_buffer(256)?;
                    budget::Budget::standalone(shared, data as usize, None)
                }
            };
            // A previous lease may have fallen back to the shared allocation
            // under pressure. Give the new owner the original chance to use VRAM.
            if memory.card.is_none() {
                memory.card = self.make_card_budget();
            }
            Some(memory)
        }).as_ref()
    }

    /// The list is being discarded after GPU completion. Its closing copy
    /// returns the card buffer to COMMON. Lists still recording or in flight
    /// keep exclusive ownership of both resources.
    pub(crate) fn give_completed_indirect(&mut self) {
        if let Some(Some(budget)) = self.budget.take() {
            budget.return_completed();
        }
        self.give_completed_batches(&SPARE_BATCH, batch_limit);
        if residency_pool() {
            let taken = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some((buf, cap)) = taken {
                if cap == (64 << 10) && self.deferred().indirect_readable == 0 {
                    SPARE_INDIRECT.give(BatchBuf(buf), batch_limit());
                } else {
                    retire_resource(buf);
                }
            }
        }
    }

    /// Keeps the list's first already-COMMON batch buffer across `reset()` so
    /// reused lists skip `SPARE_BATCH` churn, returning any additional buffers.
    fn trim_excess_batches(&self, pool: &budget::Pool<BatchBuf, SPARE_BATCH_MAX>, limit: impl FnOnce() -> usize) {
        let (extra, open_batches) = {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            let open = std::mem::take(&mut args.1);
            if open != 0 {
                (std::mem::take(&mut args.0), open)
            } else if args.0.len() > 1 {
                (args.0.drain(1..).collect(), 0)
            } else {
                return;
            }
        };
        if open_batches == 0 {
            let limit = limit();
            for buffer in extra {
                pool.give(BatchBuf(buffer), limit);
            }
        } else {
            for buffer in extra {
                retire_resource(buffer);
            }
        }
    }

    fn give_completed_batches(&self, pool: &budget::Pool<BatchBuf, SPARE_BATCH_MAX>, limit: impl FnOnce() -> usize) {
        let (buffers, open_batches) = {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *args)
        };
        if buffers.is_empty() {
            return;
        }
        if open_batches == 0 {
            // batches_common recorded the return to COMMON before close.
            let limit = limit();
            for buffer in buffers {
                pool.give(BatchBuf(buffer), limit);
            }
        } else {
            for buffer in buffers {
                retire_resource(buffer);
            }
        }
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource, offset: u64) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() } + offset;
        let zeros = [0u64, 4, 8, 12, 16].map(|word| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + word,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is in COMMON at the start of every
        // recording that executes on the single Direct queue.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let Some(Some(budget::Budget { shared: mapped, offset, card: Some(card), .. })) = self.budget.get() else {
            return;
        };
        // SAFETY: an open list; both buffers are live and `offset` is this
        // list's exclusive 256-byte slot. The mapped one promotes from COMMON
        // to COPY_DEST and decays back after ExecuteCommandLists.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, offset + 4, card, offset + 4, 16);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let buffer = if residency_pool() {
            if alloc == (64 << 10)
                && let Some(BatchBuf(buf)) = SPARE_INDIRECT.take()
            {
                buf
            } else {
                let h = host()?;
                crate::pool::card_uav(h, alloc)
                    .map(|(b, _)| b)
                    .or_else(|| h.uav_buffer(alloc))?
            }
        } else {
            host()?.uav_buffer(alloc)?
        };
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list keeps from recording to recording, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, i) = ((args.1 / BATCHES) as usize, args.1 % BATCHES);
        if buffer == args.0.len() {
            let size = u64::from(BATCHES * JOBS * SLOT);
            let made = take_batch_buffer(size)?;
            args.0.push(made);
        }
        args.1 += 1;
        self.mark_dirty(DIRTY_BATCH_ARGS | DIRTY_OPEN_BATCHES);
        // (Its first batch finds it as the recording before left it:
        // `batches_common`.)
        let state = if i == 0 { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT };
        Some((args.0[buffer].clone(), i * JOBS * SLOT, state))
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(BATCHES) as usize;
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if list_reuse_fast() {
            let mut deferred = self.deferred();
            if deferred.kept_ptrs.insert(object.as_raw() as usize)
                && let Ok(object) = object.cast::<windows::core::IUnknown>()
            {
                deferred.kept.push(object);
            }
            return;
        }
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Moves all `ID3D12Resource` handles from `resources` into `deferred.kept`
    /// under one lock with zero `QueryInterface`/`AddRef`/`Release` overhead.
    pub(crate) fn keep_drain(&self, resources: &mut Vec<ID3D12Resource>) {
        if resources.is_empty() {
            return;
        }
        let mut deferred = self.deferred();
        deferred.kept.reserve(resources.len());
        for resource in resources.drain(..) {
            deferred.kept.push(resource.into());
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether this recording first requests this builder operation and byte address.
    pub(crate) fn first_builder_memory_use(&self, key: BuilderMemoryUse) -> bool {
        self.deferred().first_builder_memory_use(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        self.mark_title_write(&mut deferred);
    }

    /// As [`HostList::defer`], for `copy_memory`'s work, which writes title
    /// memory only in `[at, at + len)`: the range is noted for
    /// [`count_kept_under_flights`], nothing else reads it.
    pub(crate) fn defer_writing(&self, at: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.defer(work);
        self.deferred().memory_copies.push((at, len));
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Class 3 priority fast-lane: records a tiny (`<= 64 KiB`) GPU->CPU control
    /// or query readback (e.g. `GetBVHCompactedSize`) to be fetched on the
    /// independent `COPY` queue ahead of bulk `relay`.
    pub(crate) fn defer_priority_readback(
        &self,
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        offset: usize,
        len: usize,
    ) {
        if len == 0 || len > (64 << 10) {
            return;
        }
        let mut deferred = self.deferred();
        let key = std::sync::Arc::as_ptr(&shadow) as usize;
        if deferred
            .priority_readbacks
            .iter()
            .any(|(s, o, l)| std::sync::Arc::as_ptr(s) as usize == key && *o <= offset && offset + len <= *o + *l)
        {
            return;
        }
        deferred.priority_readbacks.push((shadow, offset, len));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// [`HostList::defer_texture`] of a texture whose upload the list's
    /// prelude records if the check finds it due
    /// (`crate::texture::prelude_uploads`; [`HostList::prelude_uploads`]).
    pub(crate) fn defer_prelude_upload(&self, upload: crate::texture::PreludeUpload) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Texture(upload.staging()));
        deferred.prelude_uploads.push(upload);
    }

    /// At submission, after the list's steps: the textures whose upload its
    /// prelude records, each with whether it is the first upload into its
    /// host copy.
    fn prelude_uploads(&self, batch: &mut Batch) -> Vec<(crate::texture::PreludeUpload, bool)> {
        let waiting = self.deferred().prelude_uploads.clone();
        if waiting.is_empty() {
            return Vec::new();
        }
        batch.need(join::Need::Prelude);
        batch.refresh_textures();
        waiting
            .into_iter()
            .filter_map(|upload| upload.finish_refresh().map(|first| (upload, first)))
            .collect()
    }

    /// A copy source owned exclusively by this list until reset after its
    /// last execution. A different list can prepare its movie plane concurrently.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let chunk = take_chunk(host()?, size)?;
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.copies.push(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]).
    fn run_deferred(&self, batch: &mut Batch, air: &[(usize, usize)], taken: impl Fn(usize) -> bool) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let fine = fine_timers();
        let sub_split = submit_split_on();
        let fast = submit_fast();
        let coarse = (!fine).then(std::time::Instant::now);
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        let (mut copy_run_ns, mut refresh_ns, mut gpuwrite_ns, mut other_ns) = (0u64, 0u64, 0u64, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        for (i, step) in self.deferred().copies.iter().enumerate() {
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let t_cr = sub_split.then(std::time::Instant::now);
                    let started = fine.then(std::time::Instant::now);
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    if fast {
                        batch.fill_overlapping(dst, len);
                    } else {
                        batch.fill();
                    }
                    batch.need(join::Need::Title);
                    batch.title_written_range(dst, len);
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(dst, len) {
                        crate::heap_marks::prep_wrote();
                    }
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    batch.heap_writes.range(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    if let Some(t) = t_cr {
                        copy_run_ns += t.elapsed().as_nanos() as u64;
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _, _declared) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                        crate::capture::probe_fill(src, _declared);
                    }
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let started = fine.then(std::time::Instant::now);
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    (started, len)
                }
                Step::Placed(p) => {
                    let t_cr = sub_split.then(std::time::Instant::now);
                    let started = fine.then(std::time::Instant::now);
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(p.dst, p.len) {
                        crate::heap_marks::prep_wrote();
                    }
                    let free = !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    if fast {
                        if free {
                            batch.fill_overlapping(p.dst, p.len);
                        }
                    } else {
                        batch.fill();
                    }
                    if free {
                        batch.need(join::Need::Title);
                        batch.title_written_range(p.dst, p.len);
                    }
                    if let Some(bytes) = p.prepare(free) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    if free {
                        // prepare can change part of title memory even when it returns None.
                        batch.heap_writes.range(p.dst, p.len);
                    }
                    if let Some(t) = t_cr {
                        copy_run_ns += t.elapsed().as_nanos() as u64;
                    }
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    let t_r = sub_split.then(std::time::Instant::now);
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    batch.add(shadow, *address, *len);
                    if let Some(t) = t_r {
                        refresh_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
                Step::Run(work) | Step::Host(work, _) => {
                    let t_cr = sub_split.then(std::time::Instant::now);
                    let is_run = matches!(step, Step::Run(_));
                    if is_run || !fast {
                        batch.fill();
                    }
                    batch.need(if is_run { join::Need::Title } else { join::Need::Host });
                    #[cfg(feature = "diagnostics")]
                    let started = fine.then(std::time::Instant::now);
                    if is_run {
                        batch.title_written();
                        if crate::heap_marks::on() {
                            crate::heap_marks::prep_wrote();
                        }
                    }
                    let _step = crate::timeline::span("a step of ours");
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if is_run {
                        crate::watch::ask_once_end();
                        batch.heap_writes.unknown();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        if let Some(started) = started {
                            add(C::RunUs, started.elapsed().as_micros() as u64);
                        }
                    }
                    if let Some(t) = t_cr {
                        copy_run_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    let t_gw = sub_split.then(std::time::Instant::now);
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    if !fast || !batch.index.is_empty() || !batch.front || join::late() {
                        batch.flush_one(shadow);
                    }
                    #[cfg(feature = "diagnostics")]
                    let snapshot = fine.then(std::time::Instant::now);
                    if !fast || batch.note_declared(shadow, *address, *len) {
                        shadow.writing(*address, *len);
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        if let Some(snapshot) = snapshot {
                            add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                        }
                    }
                    if let Some(t) = t_gw {
                        gpuwrite_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    let t_o = sub_split.then(std::time::Instant::now);
                    if batch.texture_due_staging(staging) {
                        batch.due.push(staging.clone());
                        if !wide_textures() {
                            batch.refresh_textures();
                        }
                    }
                    if let Some(t) = t_o {
                        other_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let t_o = sub_split.then(std::time::Instant::now);
                    let started = std::time::Instant::now();
                    fill();
                    PREPARING[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    if let Some(t) = t_o {
                        other_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
            };
            if let Some(started) = started {
                us += started.elapsed();
            }
            bytes += copied as u64;
        }
        if sub_split {
            if copy_run_ns > 0 {
                CARD_SUB_SPLIT[6].fetch_add(copy_run_ns, Ordering::Relaxed);
            }
            if refresh_ns > 0 {
                STEPS_SPLIT[1].fetch_add(refresh_ns, Ordering::Relaxed);
            }
            if gpuwrite_ns > 0 {
                STEPS_SPLIT[2].fetch_add(gpuwrite_ns, Ordering::Relaxed);
            }
            if other_ns > 0 {
                STEPS_SPLIT[3].fetch_add(other_ns, Ordering::Relaxed);
            }
        }
        let elapsed = coarse.map_or(us, |s| s.elapsed());
        PREPARING[0].fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        SPLIT[7].fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
        }
    }
}

/// The numbers of [`HostList::epoch`].
fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records.
static SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
static FLUSHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, nanoseconds of the submitting thread
/// around its submissions ([`Host::send_late`]).
static AFTER_SEND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a submission sent ahead begins the round of the heaps' records
/// (`crate::descriptor::begin_sync_heaps`) as soon as it holds the
/// submission lock (`VICTORY_HEAP_SYNC_FIRST=1`; off by default).
fn heap_sync_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HEAP_SYNC_FIRST"))
}

/// Since the last frame line, with [`heap_sync_first`]: submissions whose
/// round of the heaps' records was begun first, and those that began
/// another after a wait for flights.
static HEAP_SYNC_FIRST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Counts into [`SPLIT`].
struct Split(std::cell::Cell<std::time::Instant>);

impl Split {
    fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()))
    }

    /// Nanoseconds since the last part.
    fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        SPLIT[i].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The split of the submitting thread's work, per frame, for the frame-rate
/// line, in every build.
fn submit_split_line(frames: f64) {
    let ms: [f64; 16] = std::array::from_fn(|i| SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
    let f: [f64; 4] = std::array::from_fn(|i| FLUSHES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let after = AFTER_SEND.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
    let all: f64 = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15].iter().map(|&i| ms[i]).sum();
    if all + after <= 0.0 {
        return;
    }
    tracing::info!(
        "preparing per frame, the submitting thread: {all:.1} ms in its submissions: {:.1} asking the write watch ({:.1} of them \
         finding what to ask), {:.1} putting the title's bytes under flights' writes, {:.1} in the lists' steps (refreshes {:.1} \
         in {:.0} flushes of {:.0}, {:.0} of them dropped unrun: the copy already holds what they would bring, {:.0} on several \
         threads, {:.1} one at a time in {:.0} before shader writes; copies and fills {:.1}, the refreshes before copies \
         among them), {:.1} snapshots, {:.1} for copies \
         in the card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} waiting for the \
         submission lock, {:.1} planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is \
         swept; at the end {:.1} waiting for the heaps' records; after the sending {after:.1} (the flight noted, landed lists \
         reset and given back)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
    );
    join::line(frames);
    fast::line(frames);
    if closed_front_enabled() {
        let [close_ns, hits, misses, join_ns] =
            std::array::from_fn(|i| CLOSED_FRONT[i].swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "closed-list refresh plans per frame (VICTORY_CLOSED_FRONT=1): {:.3} ms building at close, \
             {hits:.1} submissions reused, {misses:.1} fell back, {:.3} ms gathering and joining hits",
            close_ns / 1e6,
            join_ns / 1e6
        );
    }
    let (inline, kept) = crate::shadow::wide_join_inline_counts();
    if inline + kept > 0 {
        tracing::info!(
            "joined pairs per frame (VICTORY_WIDE_JOIN_INLINE=1): {:.1} run by the submitting thread (no kept thread had \
             started), {:.1} started by a kept thread",
            inline as f64 / frames,
            kept as f64 / frames
        );
    }
    let [first, again] = [0, 1].map(|i| HEAP_SYNC_FIRST[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if first + again > 0.0 {
        tracing::info!(
            "the heaps' records begun as a submission took the lock, per frame (VICTORY_HEAP_SYNC_FIRST=1): {first:.1}, and \
             {again:.1} begun again after a wait for flights"
        );
    }
    if card_record_sender_on() {
        tracing::info!("{}", card_sender_line(frames));
    }
    if submit_split_on() {
        let s: [f64; 12] = std::array::from_fn(|i| CARD_SUB_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
        let st: [f64; 10] = std::array::from_fn(|i| STEPS_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
        tracing::info!(
            "submit sub-split per frame (VICTORY_SUBMIT_SPLIT=1): card_dirty {:.2} ms, send_take {:.2} ms, card_sync {:.2} ms, \
             card_check {:.2} ms, front_plan {:.2} ms, fill {:.2} ms, copy_run {:.2} ms, pin_bop {:.2} ms, promote {:.2} ms | front_cpu(all threads): \
             clean {:.2}, update {:.2}, tex {:.2} ms",
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[11],
            s[7],
            s[8],
            s[9],
            s[10],
        );
        tracing::info!(
            "steps/update sub-split per frame (VICTORY_SUBMIT_SPLIT=1): kept_cnt {:.2}, step_ref {:.2}, step_gw {:.2}, step_oth {:.2}, \
             prelude {:.2}, post_steps {:.2} ms | update_cpu(all threads): writes_named {:.2}, walk_parts {:.2}, copy_map {:.2}, word_diff {:.2} ms",
            st[0],
            st[1],
            st[2],
            st[3],
            st[4],
            st[5],
            st[6],
            st[7],
            st[8],
            st[9],
        );
        fast::refresh_split_line(frames);
        crate::watch::ask_split_line(frames);
        let cs = [0, 1, 2, 3].map(|i| CARD_CLOCK_SPLIT[i].swap(0, Ordering::Relaxed));
        tracing::info!(
            "card idle bubbles (VICTORY_SUBMIT_SPLIT=1): {:.1} stretches/f, max {:.2} ms, after_present {:.2} ms ({:.2}/f)",
            cs[0] as f64 / frames,
            cs[1] as f64 / 1000.0,
            cs[2] as f64 / (1000.0 * frames),
            cs[3] as f64 / frames,
        );
    }
    if gpu_phase_time_on() {
        let freq = GPU_PHASE_FREQ.load(Ordering::Relaxed);
        if freq > 0 {
            let ms = |i: usize| GPU_PHASE_TICKS[i].swap(0, Ordering::Relaxed) as f64 * 1000.0 / (freq as f64 * frames);
            let n_sync = GPU_PHASE_TICKS[4].swap(0, Ordering::Relaxed) as f64 / frames;
            let n_gap = GPU_PHASE_TICKS[5].swap(0, Ordering::Relaxed) as f64 / frames;
            let n_chk = GPU_PHASE_TICKS[6].swap(0, Ordering::Relaxed) as f64 / frames;
            tracing::info!(
                "GPU phase timestamps per frame (VICTORY_GPU_PHASE_TIME=1): sync_copy {:.2} ms, sync_rehash {:.2} ms ({:.1}/f), title_between {:.2} ms ({:.1}/f), card_check {:.2} ms ({:.1}/f)",
                ms(0),
                ms(1),
                n_sync,
                ms(2),
                n_gap,
                ms(3),
                n_chk,
            );
        }
    }
}

/// More of the preparing, per frame, for the frame-rate line (diagnostics).
#[cfg(feature = "diagnostics")]
fn split_line(frames: f64) {
    let e: Vec<f64> = crate::watch::early_asks().iter().map(|&n| n as f64 / frames).collect();
    let a: Vec<f64> = crate::watch::asks().iter().map(|&n| n as f64 / frames).collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let s: Vec<f64> = crate::shadow::send_stats().iter().map(|&n| n as f64 / frames).collect();
    if e[0] > 0.0 {
        tracing::info!(
            "asked early by a thread of its own per frame: {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
            e[0],
            e[1] / 1e3
        );
    }
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

#[cfg(test)]
mod wide_refresh_tests {
    use super::wide_refresh_enabled;

    #[test]
    fn parallel_refresh_is_default_on_multicore_and_can_be_overridden() {
        assert!(wide_refresh_enabled(None, Some(4)));
        assert!(wide_refresh_enabled(None, Some(16)));
        assert!(!wide_refresh_enabled(None, Some(2)));
        assert!(!wide_refresh_enabled(None, None));
        assert!(wide_refresh_enabled(Some("1"), Some(1)));
        assert!(!wide_refresh_enabled(Some("0"), Some(16)));
        assert!(wide_refresh_enabled(Some("auto"), Some(4)));
    }
}

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    heap_writes: crate::port_journal::PrepWrites,
    refreshes: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: ByCopy<usize>,
    /// Staging buffers (by address) refreshed since the last title write,
    /// or due to be.
    textures: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Title memory spans `(start, end)` of entries in `textures`, used by
    /// surgical `title_written_range` (`VICTORY_SUBMIT_FAST=1`).
    texture_spans: ByCopy<(usize, usize)>,
    /// Declared shader writes collected inline during `run_deferred`
    /// (`VICTORY_SUBMIT_FAST=1`), avoiding a second scan of all deferred steps.
    declared: Vec<Declared>,
    declared_places: ByCopy<usize>,
    declared_seen: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Those due ([`Batch::refresh_textures`]).
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    fills: Vec<(usize, usize, usize)>,
    /// Copies (by address) brought up to date ahead of the steps, and the
    /// range (from, to) ([`Batch::refresh_ahead`]).
    ahead: ByCopy<(usize, usize)>,
    /// Single-entry cache for the most recent `ahead` hit (`(key, from, to)`),
    /// plus a 32-slot direct-mapped cache for alternating hot buffers.
    last_ahead: (usize, usize, usize),
    ahead_cache: [(usize, usize, usize); 32],
    /// `ahead` holds everything the submission refreshes
    /// ([`Batch::refresh_front`]).
    front: bool,
    /// Per copy the submission refreshes, the span of all its refreshes, in
    /// the order the copies first come ([`Batch::copy_spans`]); where each
    /// copy (by address) is in it.
    spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    spans_at: ByCopy<usize>,
    /// Single-pass front spans (`(from, to, given_part)`) parallel to `spans`
    /// and due textures gathered in [`Batch::copy_spans_and_front`].
    front_spans_buf: Vec<(usize, usize, u32)>,
    front_due: Vec<std::sync::Arc<crate::texture::Staging>>,
    front_ready: bool,
    /// Room for the submission's one asking's ranges, and for
    /// [`Batch::refresh_front`]'s walk over the steps.
    ranges: Vec<(usize, usize)>,
    touches: Vec<Touch>,
    /// The refreshes the steps wait for ([`join`]).
    join: join::State,
}

thread_local! {
    /// The last submission's [`Batch`] on this thread, emptied, with the
    /// room its tables and lists grew to.
    static SPARE_REFRESH_BATCH: std::cell::Cell<Option<Batch>> = const { std::cell::Cell::new(None) };
}

/// Removes spans proven unchanged (`nothing_new`). With `VICTORY_FAST_PREP=1`,
/// amortizes `JOURNAL.read()` across the whole batch via `nothing_new_prep` +
/// `nothing_new_floor` without ever holding `Shadow::copied` under `JOURNAL`.
fn retain_dirty_spans(spans: &mut Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>) {
    if !crate::watch::fast_prep() || cfg!(feature = "diagnostics") || spans.len() < 4 {
        spans.retain(|(shadow, from, to)| !shadow.nothing_new(*from, *to - *from));
        return;
    }
    use crate::shadow::NothingNewPrep;
    // 0 = drop (clean), 1 = keep (dirty), 2 = fallback to exact nothing_new
    let mut state = vec![1u8; spans.len()];
    let mut floor_checks = Vec::new();
    for (i, (shadow, from, to)) in spans.iter().enumerate() {
        match shadow.nothing_new_prep(*from, *to - *from) {
            NothingNewPrep::Clean => state[i] = 0,
            NothingNewPrep::Dirty => state[i] = 1,
            NothingNewPrep::CheckFloor { from, to, floor } => {
                floor_checks.push((i, from, to, floor));
                state[i] = 2;
            }
            NothingNewPrep::Fallback => state[i] = 2,
        }
    }
    if !floor_checks.is_empty() {
        let j = crate::watch::journal_read();
        for &(i, from, to, floor) in &floor_checks {
            if crate::watch::nothing_new_floor(&j, from, to, floor) {
                state[i] = 0;
            }
        }
    }
    for (i, (shadow, from, to)) in spans.iter().enumerate() {
        if state[i] == 2 && shadow.nothing_new(*from, *to - *from) {
            state[i] = 0;
        }
    }
    let mut idx = 0usize;
    spans.retain(|_| {
        let keep = state[idx] != 0;
        idx += 1;
        keep
    });
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && (joins_asked().0 > 1 || *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT")))
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders in each part of the submission (`Touch::Part`: another begins).
/// What a part refreshes of a copy it has given to its shaders stays where it
/// stands: around what they write. What a later part refreshes is the
/// title's bytes of before either.
fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (Room for as many copies as the last submission's: `Batch::sized`.)
    let room = BATCH_ROOM[0].load(Ordering::Relaxed);
    let mut at: ByCopy<usize> = ByCopy::with_capacity_and_hasher(room, Default::default());
    // (Copy, from, to), in the order they come, and the part that gave it to
    // shaders last.
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let (mut part, mut last) = (1, usize::MAX);
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(0);
                        spans.len() - 1
                    })
                };
                last = i;
                if given[i] != part {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(0);
                    spans.len() - 1
                });
                given[i] = part;
            }
            Touch::Part => part += 1,
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// Steps of a submission's lists from which [`Batch::refresh_front`] makes
/// each list's part beside the submitting thread (renderer port #6).
const WIDE_PLAN_STEPS: usize = 1024;

/// One list's part of [`front_spans`] (renderer port #6, [`list_front`]).
#[derive(Default)]
struct ListFront {
    /// The copies it touches, in the order of their first touch, each with
    /// the span its refreshes cover before the list's first write of it by
    /// shaders (`usize::MAX, 0`: none) and whether it writes it: what
    /// [`join_fronts`] takes.
    copies: Vec<(usize, usize, usize, bool)>,
    /// A copy the list refreshes, by address.
    shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)>,
    /// The textures to bring up to date, in order.
    textures: Vec<std::sync::Arc<crate::texture::Staging>>,
}

fn closed_front_enabled() -> bool {
    crate::asked_for!("VICTORY_CLOSED_FRONT")
}

static CLOSED_FRONT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

impl Deferred {
    fn seal_front(&mut self, textures: bool) {
        static EMPTY: OnceLock<std::sync::Arc<ListFront>> = OnceLock::new();
        let plan = if self.copies.is_empty() {
            EMPTY.get_or_init(Default::default).clone()
        } else {
            std::sync::Arc::new(list_front(&self.copies, textures, true))
        };
        self.closed_front = Some((self.copies.len(), plan));
    }

    /// New steps append or splice into this recording. The only in-place
    /// edit extends a Step::Copy, which has no front refreshes. A changed
    /// length needs the original scan.
    fn closed_plan(&self) -> Option<std::sync::Arc<ListFront>> {
        let (count, plan) = self.closed_front.as_ref()?;
        (*count == self.copies.len()).then(|| plan.clone())
    }
}

/// A list's steps as [`front_spans`] takes them, folded per copy
/// ([`ListFront`]).
fn list_front(steps: &[Step], textures: bool, collect_shadows: bool) -> ListFront {
    let mut shadows: Vec<(usize, std::sync::Arc<crate::shadow::Shadow>)> = Vec::new();
    let mut staged: Vec<std::sync::Arc<crate::texture::Staging>> = Vec::new();
    let mut refreshed: ByCopy<()> = ByCopy::default();
    let touches = steps.iter().filter_map(|step| match step {
        Step::Refresh(shadow, from, len) => {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if collect_shadows && refreshed.insert(key, ()).is_none() {
                shadows.push((key, shadow.clone()));
            }
            Some(Touch::Refresh(key, *from, *from + *len))
        }
        Step::GpuWrite(shadow, ..) => Some(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
        Step::Texture(staging) if textures => {
            staged.push(staging.clone());
            None
        }
        _ => None,
    });
    let copies = fold_touches(touches);
    ListFront { copies, shadows, textures: staged }
}

/// Touches of one list, per copy in the order of their first touch: the span
/// of its refreshes before its first write, and whether it is written.
fn fold_touches(touches: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize, bool)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut copies: Vec<(usize, usize, usize, bool)> = Vec::new();
    let mut last = usize::MAX;
    for touch in touches {
        let (key, range) = match touch {
            Touch::Refresh(key, from, to) => (key, Some((from, to))),
            Touch::Write(key) => (key, None),
            _ => continue,
        };
        // (Most come several times on end.)
        let i = if copies.get(last).is_some_and(|c| c.0 == key) {
            last
        } else {
            *at.entry(key).or_insert_with(|| {
                copies.push((key, usize::MAX, 0, false));
                copies.len() - 1
            })
        };
        last = i;
        let c = &mut copies[i];
        match range {
            Some((from, to)) if !c.3 => (c.1, c.2) = (c.1.min(from), c.2.max(to)),
            Some(_) => {}
            None => c.3 = true,
        }
    }
    copies
}

/// [`front_spans`] of the lists whose parts are `lists` ([`fold_touches`]), a
/// new part of the submission beginning at each of `parts`: the same spans,
/// in the same order (`front_tests`).
fn join_keys<'a>(lists: impl Iterator<Item = &'a [(usize, usize, usize, bool)]>, parts: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<u32> = Vec::new();
    let mut part = 1;
    for (n, copies) in lists.enumerate() {
        if parts.contains(&n) {
            part += 1;
        }
        for &(key, from, to, written) in copies {
            let i = *at.entry(key).or_insert_with(|| {
                spans.push((key, usize::MAX, 0));
                given.push(0);
                spans.len() - 1
            });
            // What the list refreshes before it writes the copy counts unless
            // an earlier list of this part gave the copy to shaders.
            if given[i] != part && from <= to {
                (spans[i].1, spans[i].2) = (spans[i].1.min(from), spans[i].2.max(to));
            }
            if written {
                given[i] = part;
            }
        }
    }
    spans.retain(|s| s.1 < s.2);
    spans
}

/// [`join_keys`] of the lists' parts, with their copies.
fn join_fronts<F: std::borrow::Borrow<ListFront>>(fronts: &[F], parts: &[usize]) -> Vec<fast::Span> {
    let mut shadows: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
    for front in fronts {
        for (key, shadow) in &front.borrow().shadows {
            shadows.entry(*key).or_insert_with(|| shadow.clone());
        }
    }
    join_keys(fronts.iter().map(|f| f.borrow().copies.as_slice()), parts)
        .into_iter()
        .filter_map(|(key, from, to)| Some((shadows.remove(&key)?, from, to)))
        .collect()
}

#[cfg(test)]
mod front_tests {
    use super::{Deferred, Step, Touch, fold_touches, front_spans, join_keys};
    use std::sync::Arc;

    #[test]
    fn cache_belongs_to_one_recording_and_rejects_appends() {
        let mut d = Deferred::default();
        assert!(d.closed_plan().is_none());
        d.seal_front(true);
        assert!(d.closed_plan().unwrap().copies.is_empty());
        d.copies.push(Step::Copy(10, 20, 4));
        assert!(d.closed_plan().is_none());

        d.seal_front(true);
        let first = d.closed_plan().unwrap();
        assert!(Arc::ptr_eq(&first, &d.closed_plan().unwrap()));
        // Extending the tail copy changes no refresh or texture.
        if let Some(Step::Copy(_, _, len)) = d.copies.last_mut() {
            *len += 4;
        }
        assert!(Arc::ptr_eq(&first, &d.closed_plan().unwrap()));

        d.copies.insert(0, Step::Copy(100, 200, 4));
        assert!(d.closed_plan().is_none());
        d.seal_front(true);
        assert!(!Arc::ptr_eq(&first, &d.closed_plan().unwrap()));

        d.clear_reuse();
        d.copies.extend([Step::Copy(1, 2, 4), Step::Copy(3, 4, 4)]);
        assert!(d.closed_plan().is_none());
        d.seal_front(true);
        d.clear_reuse_v2(false);
        d.copies.extend([Step::Copy(1, 2, 4), Step::Copy(3, 4, 4)]);
        assert!(d.closed_plan().is_none());
    }

    /// Random submissions of lists (refreshes and shaders' writes of a few
    /// copies, new parts now and then): each list folded on its own and the
    /// folds joined in order give what the whole submission's touches give,
    /// span for span, in the same order (renderer port #6's planning).
    #[test]
    fn lists_folded_apart_and_joined_give_the_submissions_spans() {
        let mut seed = 0x9e37_79b9_u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            let lists = 1 + next(8);
            let copies = 1 + next(6);
            let mut parts = Vec::new();
            let mut whole: Vec<Touch> = Vec::new();
            let mut folds = Vec::new();
            for n in 0..lists {
                if n > 0 && next(4) == 0 {
                    parts.push(n);
                    whole.push(Touch::Part);
                }
                let mut mine: Vec<Touch> = Vec::new();
                for _ in 0..next(12) {
                    let key = 0x1000 * (1 + next(copies));
                    if next(5) == 0 {
                        mine.push(Touch::Write(key));
                        whole.push(Touch::Write(key));
                    } else {
                        let from = next(100);
                        let to = from + next(50);
                        mine.push(Touch::Refresh(key, from, to));
                        whole.push(Touch::Refresh(key, from, to));
                    }
                }
                folds.push(fold_touches(mine.into_iter()));
            }
            let want = front_spans(whole.into_iter());
            let got = join_keys(folds.iter().map(|f| f.as_slice()), &parts);
            assert_eq!(got, want, "parts {parts:?}");
        }
    }
}

/// What a step is to the copies' refreshes, for [`written_spans`].
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written. The callers stop their walk there instead
    /// (`refresh_ahead`); the tests of [`written_spans`] use it.
    #[cfg_attr(not(test), allow(dead_code))]
    Title,
    Nothing,
    /// Another part of the submission begins.
    Part,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing | Touch::Part => {}
        }
    }
    spans.into_iter().filter(|(_, s)| s.2).map(|(copy, (from, to, _))| (copy, from, to)).collect()
}

#[cfg(test)]
mod written_spans_tests {
    use super::{Touch, front_spans, split, written_spans};

    #[test]
    fn everything_is_refreshed_in_front_but_what_a_part_gave_its_shaders() {
        use Touch::{Nothing, Part, Refresh, Title, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                // (Around what the part's own shaders write.)
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Part,
                // The next part's bytes under the first one's writes.
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 40), (2, 0, 5), (4, 7, 9)]);
    }

    #[test]
    fn a_submission_is_cut_between_its_lists() {
        // Lists c and e are in neither half's order: they go with the first.
        let Ok([first, second]) = split(vec!['a', 'b', 'c', 'd', 'e'], vec![1, 3, 0], 1) else {
            panic!("no list is named twice");
        };
        let run = |(lists, order): &(Vec<char>, Vec<usize>)| order.iter().map(|&i| lists[i]).collect::<String>();
        assert_eq!((run(&first), run(&second)), ("b".into(), "da".into()));
        assert_eq!(first.0.len() + second.0.len(), 5);
        assert!(split(vec!['a', 'b'], vec![0, 1, 0], 2).is_err());
        assert!(split(vec!['a', 'b'], vec![0, 1], 0).is_err());
    }

    #[test]
    fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
        use Touch::{Nothing, Refresh, Title, Write};
        let mut found = written_spans(
            [
                Refresh(1, 10, 20),
                Refresh(2, 0, 5),
                Nothing,
                Refresh(1, 30, 40),
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Refresh(4, 7, 9),
                Write(4),
                Title,
                Write(2),
            ]
            .into_iter(),
        );
        found.sort_unstable();
        assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
    }
}

/// Whether `Batch::refresh_front` and `flush_all` run `list_front` and
/// `nothing_new` checks on the wide worker pool beside `victory-submit`
/// (`VICTORY_WIDE_PLAN=1` opts in without `VICTORY_PORT_GUARD`; default off on
/// 8-core hosts where extra small-span worker wakeups regressed R9).
fn wide_plan() -> bool {
    if std::env::var_os("VICTORY_PORT_GUARD_PLAN").is_some_and(|v| v == "0") {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_PLAN").is_some_and(|v| v == "1") && wide_refresh())
}

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether per-step / per-copy fine timers run (`VICTORY_FINE_TIMERS=1`, off
/// by default).
fn fine_timers() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::fine()
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_FINE_TIMERS").is_some_and(|v| v == "1"))
    }
}

/// The sizes the last submission's [`Batch`] grew to (copies by address,
/// copies ahead): the next is made with room for as many, not grown to them
/// one doubling at a time (some 4,100 copies a submission, a dozen
/// doublings each time: 0.6 ms a frame of the submitting thread rehashing).
static BATCH_ROOM: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];

impl Batch {
    /// This thread's last one, emptied ([`SPARE_REFRESH_BATCH`]), or a new sized one.
    fn reused() -> Batch {
        SPARE_REFRESH_BATCH.take().unwrap_or_else(Self::sized)
    }

    /// Emptied (the room kept) for the thread's next submission.
    fn give_back(mut self) {
        self.heap_writes = Default::default();
        self.refreshes.clear();
        self.index.clear();
        self.textures.clear();
        self.texture_spans.clear();
        self.declared.clear();
        self.declared_places.clear();
        self.declared_seen.clear();
        self.due.clear();
        self.placed.clear();
        self.fills.clear();
        self.ahead.clear();
        self.last_ahead = (0, 0, 0);
        self.ahead_cache = [(0, 0, 0); 32];
        self.front = false;
        self.spans.clear();
        self.spans_at.clear();
        self.front_spans_buf.clear();
        self.front_due.clear();
        self.front_ready = false;
        self.ranges.clear();
        self.touches.clear();
        self.join.reset();
        SPARE_REFRESH_BATCH.set(Some(self));
    }

    /// A batch with room for what the last one held (`VICTORY_BATCH_ROOM=0`:
    /// empty, as before).
    fn sized() -> Batch {
        if !crate::toggled!("VICTORY_BATCH_ROOM") {
            return Batch::default();
        }
        let [index, ahead] = [0, 1].map(|i| BATCH_ROOM[i].load(Ordering::Relaxed));
        Batch {
            index: ByCopy::with_capacity_and_hasher(index, Default::default()),
            ahead: ByCopy::with_capacity_and_hasher(ahead, Default::default()),
            ..Batch::default()
        }
    }

    /// What this batch grew to, for the next ([`Batch::sized`]).
    fn note_room(&self) {
        BATCH_ROOM[0].store(self.index.capacity(), Ordering::Relaxed);
        BATCH_ROOM[1].store(self.ahead.capacity(), Ordering::Relaxed);
    }

    /// Per copy that `runs` refresh, the span of all its refreshes, into
    /// [`Batch::spans`].
    fn copy_spans(&mut self, runs: &[&HostList]) {
        self.spans.clear();
        self.spans_at.clear();
        self.front_spans_buf.clear();
        self.front_due.clear();
        self.front_ready = false;
        let mut last = (0, 0);
        for list in runs {
            for step in &list.deferred().copies {
                let Step::Refresh(shadow, address, len) = step else {
                    continue;
                };
                let (from, to) = (*address, *address + *len);
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let at = if last.0 == key && key != 0 {
                    last.1
                } else {
                    match self.spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                        std::collections::hash_map::Entry::Vacant(place) => {
                            place.insert(self.spans.len());
                            self.spans.push((shadow.clone(), from, to));
                            self.spans.len() - 1
                        }
                    }
                };
                last = (key, at);
                let span = &mut self.spans[at];
                (span.1, span.2) = (span.1.min(from), span.2.max(to));
            }
        }
    }

    /// Single-pass gather of both [`Batch::copy_spans`] and [`Batch::refresh_front`]
    /// (`VICTORY_SUBMIT_FAST=1`), eliminating the second walk over all deferred steps,
    /// the temporary `touches` Vec, and the second `ByCopy` hash table in `front_spans`.
    fn copy_spans_and_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        self.spans.clear();
        self.spans_at.clear();
        self.front_spans_buf.clear();
        self.front_due.clear();
        self.front_ready = true;
        let do_textures = wide_textures();
        let mut part = 1u32;
        let mut last = (0usize, 0usize);
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                part += 1;
            }
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, address, len) => {
                        let (from, to) = (*address, *address + *len);
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let at = if last.0 == key && key != 0 {
                            last.1
                        } else {
                            match self.spans_at.entry(key) {
                                std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                                std::collections::hash_map::Entry::Vacant(place) => {
                                    let idx = self.spans.len();
                                    place.insert(idx);
                                    self.spans.push((shadow.clone(), usize::MAX, 0));
                                    self.front_spans_buf.push((usize::MAX, 0, 0));
                                    idx
                                }
                            }
                        };
                        last = (key, at);
                        let span = &mut self.spans[at];
                        (span.1, span.2) = (span.1.min(from), span.2.max(to));
                        let f = &mut self.front_spans_buf[at];
                        if f.2 != part {
                            (f.0, f.1) = (f.0.min(from), f.1.max(to));
                        }
                    }
                    Step::GpuWrite(shadow, ..) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let at = if last.0 == key && key != 0 {
                            last.1
                        } else {
                            match self.spans_at.entry(key) {
                                std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                                std::collections::hash_map::Entry::Vacant(place) => {
                                    let idx = self.spans.len();
                                    place.insert(idx);
                                    self.spans.push((shadow.clone(), usize::MAX, 0));
                                    self.front_spans_buf.push((usize::MAX, 0, 0));
                                    idx
                                }
                            }
                        };
                        last = (key, at);
                        self.front_spans_buf[at].2 = part;
                    }
                    Step::Texture(staging) if do_textures => {
                        if self.texture_due_staging(staging) {
                            self.front_due.push(staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Merges the deferred steps of `card_steps`'s prepended `own` list into
    /// `self` after `copy_spans_and_front` + `ask_once` already ran in parallel
    /// on `runs`. Any `Step::Refresh` extending beyond already-asked spans is
    /// pushed to `extra_ranges` for [`crate::watch::ask_once_more`].
    fn merge_own_list(&mut self, own: &HostList, extra_ranges: &mut Vec<(usize, usize)>) {
        let mut has_gpu_write = false;
        for step in &own.deferred().copies {
            match step {
                Step::Refresh(shadow, address, len) => {
                    let (from, to) = (*address, *address + *len);
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    match self.spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(at) => {
                            let idx = *at.get();
                            let span = &mut self.spans[idx];
                            if from < span.1 || to > span.2 {
                                if shadow.asked_ahead() {
                                    extra_ranges.push((from, to));
                                }
                                (span.1, span.2) = (span.1.min(from), span.2.max(to));
                            }
                            // `own` runs before all of `runs`, so its refresh
                            // precedes any `Step::GpuWrite` in `runs`.
                            let f = &mut self.front_spans_buf[idx];
                            (f.0, f.1) = (f.0.min(from), f.1.max(to));
                        }
                        std::collections::hash_map::Entry::Vacant(place) => {
                            let idx = self.spans.len();
                            place.insert(idx);
                            self.spans.push((shadow.clone(), from, to));
                            self.front_spans_buf.push((from, to, 0));
                            if shadow.asked_ahead() {
                                extra_ranges.push((from, to));
                            }
                        }
                    }
                }
                Step::GpuWrite(..) => {
                    has_gpu_write = true;
                }
                _ => {}
            }
        }
        if has_gpu_write {
            // `own` writes to a shadow in part 1 before `runs[0]`; fall back to
            // full `refresh_front` planning (rare: 0.00 buffer copies/frame).
            self.front_ready = false;
            self.front_due.clear();
            self.textures.clear();
            self.texture_spans.clear();
        }
    }

    /// [`stale_under_flights`] of the submission's refreshes, from
    /// [`Batch::copy_spans`].
    fn stale_under_flights(&self) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
        stale_of(self.spans.iter().filter(|s| s.1 < s.2 && s.0.writes_pending()).cloned().collect())
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.last_ahead.0 == key && self.last_ahead.1 <= address && end <= self.last_ahead.2 {
            return;
        }
        let slot = ((key >> 6) ^ (key >> 12)) & 31;
        let cached = self.ahead_cache[slot];
        if cached.0 == key && cached.1 <= address && end <= cached.2 {
            self.last_ahead = cached;
            return;
        }
        if let Some(&(from, to)) = self.ahead.get(&key) {
            self.last_ahead = (key, from, to);
            self.ahead_cache[slot] = (key, from, to);
            if from <= address && end <= to {
                return;
            }
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        self.need_copy(shadow);
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            self.ahead.remove(&key);
            if self.last_ahead.0 == key {
                self.last_ahead = (0, 0, 0);
            }
            let slot = ((key >> 6) ^ (key >> 12)) & 31;
            if self.ahead_cache[slot].0 == key {
                self.ahead_cache[slot] = (0, 0, 0);
            }
        }
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        let started = std::time::Instant::now();
        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
            Self::update(&shadow, from, to);
        }
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        SPLIT[10].fetch_add(1, Ordering::Relaxed);
    }

    /// Brings `[from, to)` of a copy up to date, timed when fine timers are on.
    fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        Self::update_us(shadow, from, to);
    }

    /// [`Batch::update`], with the microseconds it added to `PREPARING[0]`.
    fn update_us(shadow: &crate::shadow::Shadow, from: usize, to: usize) -> u64 {
        let started = fine_timers().then(std::time::Instant::now);
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        let us = if let Some(started) = started {
            let us = started.elapsed().as_micros() as u64;
            #[cfg(feature = "diagnostics")]
            crate::copystat::range(from, to - from, us, 0);
            PREPARING[0].fetch_add(us, Ordering::Relaxed);
            us
        } else {
            0
        };
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        us
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    #[cfg(test)]
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// [`Batch::texture_due`] for [`crate::texture::Staging`], recording its
    /// title-memory span so surgical `title_written_range` only invalidates
    /// overlapping textures.
    fn texture_due_staging(&mut self, staging: &std::sync::Arc<crate::texture::Staging>) -> bool {
        let key = std::sync::Arc::as_ptr(staging) as usize;
        let added = self.textures.insert(key);
        if added {
            let (at, len) = staging.memory();
            self.texture_spans.insert(key, (at, at.saturating_add(len)));
        }
        added
    }

    /// Records a `Step::GpuWrite` into `self.declared` with the same deduplication
    /// as `declared_writes(runs)`, reusing the batch's hash tables. Returns `true`
    /// if `(shadow, address, len)` had not been seen yet in this submission.
    fn note_declared(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if !self.declared_seen.insert((key, address, len)) {
            return false;
        }
        let i = *self.declared_places.entry(key).or_insert_with(|| {
            self.declared.push((shadow.clone(), Vec::new()));
            self.declared.len() - 1
        });
        self.declared[i].1.push((address, address + len));
        true
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.flush();
        self.ahead.clear();
        self.last_ahead = (0, 0, 0);
        self.ahead_cache = [(0, 0, 0); 32];
        self.textures.clear();
        self.texture_spans.clear();
    }

    /// Surgical invalidation for a title-memory write to `[dst, dst + len)`
    /// (`VICTORY_SUBMIT_FAST=1`): only flushes/invalidates entries overlapping
    /// `[dst, dst + len)` when that range has no aliased views, avoiding full
    /// `self.ahead` clears and redundant multi-threaded flushes.
    fn title_written_range(&mut self, dst: usize, len: usize) {
        if !submit_fast() {
            self.title_written();
            return;
        }
        self.title_written_range_inner(dst, len);
    }

    fn title_written_range_inner(&mut self, dst: usize, len: usize) {
        if len == 0 {
            return;
        }
        if crate::watch::has_alias(dst, len) {
            self.title_written();
            return;
        }
        let end = dst.saturating_add(len);
        self.join_front();
        if self.due.iter().any(|s| {
            let (a, n) = s.memory();
            n == 0 || (a < end && a.saturating_add(n) > dst)
        }) {
            self.refresh_textures();
        }
        if !self.refreshes.is_empty() {
            let mut overlapping = Vec::new();
            for (shadow, from, to) in &self.refreshes {
                if *from < end && *to > dst {
                    overlapping.push(std::sync::Arc::as_ptr(shadow) as usize);
                }
            }
            if !overlapping.is_empty() {
                let began = std::time::Instant::now();
                for key in overlapping {
                    if let Some(at) = self.index.remove(&key) {
                        let (shadow, from, to) = self.refreshes.swap_remove(at);
                        if let Some(moved) = self.refreshes.get(at) {
                            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
                        }
                        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
                            Self::update(&shadow, from, to);
                        }
                    }
                }
                SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        self.ahead.retain(|_, &mut (from, to)| !(from < end && to > dst));
        if self.last_ahead.0 != 0 && self.last_ahead.1 < end && self.last_ahead.2 > dst {
            self.last_ahead = (0, 0, 0);
        }
        for entry in &mut self.ahead_cache {
            if entry.0 != 0 && entry.1 < end && entry.2 > dst {
                *entry = (0, 0, 0);
            }
        }
        if !self.texture_spans.is_empty() {
            let textures = &mut self.textures;
            self.texture_spans.retain(|&key, &mut (a, b)| {
                let hit = a == b || (a < end && b > dst);
                if hit {
                    textures.remove(&key);
                }
                !hit
            });
        }
    }

    /// Join each list's summary in submission order. Texture scheduling
    /// and the retained spans still belong to this submission.
    fn joined_front<F: std::borrow::Borrow<ListFront>>(
        &mut self,
        fronts: &[F],
        parts: &[usize],
        reuse_spans: bool,
        due: &mut Vec<std::sync::Arc<crate::texture::Staging>>,
    ) -> Vec<fast::Span> {
        for staging in fronts.iter().flat_map(|front| &front.borrow().textures) {
            if self.texture_due_staging(staging) {
                due.push(staging.clone());
            }
        }
        if !reuse_spans {
            return join_fronts(fronts, parts);
        }
        join_keys(fronts.iter().map(|front| front.borrow().copies.as_slice()), parts)
            .into_iter()
            .filter_map(|(key, from, to)| Some((self.spans[*self.spans_at.get(&key)?].0.clone(), from, to)))
            .collect()
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        let t_plan = submit_split_on().then(std::time::Instant::now);
        let mut planning = crate::timeline::span("refreshes in front: the steps gathered");
        if self.front_ready {
            self.front_ready = false;
            let mut spans = Vec::with_capacity(self.front_spans_buf.len());
            for (i, &(from, to, _)) in self.front_spans_buf.iter().enumerate() {
                if from < to {
                    spans.push((self.spans[i].0.clone(), from, to));
                }
            }
            let due = std::mem::take(&mut self.front_due);
            if let Some(t) = t_plan {
                CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.refresh_spans(spans, due, planning);
            return;
        }
        let mut due = Vec::new();
        // Renderer port #6: each list's part made on the threads beside, and
        // joined here in order (`list_front`, `join_fronts`): one submission
        // a frame has most of the frame's steps, 3-6 ms of this alone (run
        // guard-4).
        let fast_prep = crate::watch::fast_prep();
        let reuse_spans = fast_prep && !self.spans_at.is_empty();
        if closed_front_enabled() {
            let started = std::time::Instant::now();
            // Release each list's lock before the next lookup, since the
            // same list may run twice. A miss leaves the batch untouched.
            let fronts: Option<Vec<_>> = runs.iter().map(|list| list.deferred().closed_plan()).collect();
            if let Some(fronts) = fronts {
                planning.next("refreshes in front: the spans");
                let spans = self.joined_front(&fronts, parts, reuse_spans, &mut due);
                CLOSED_FRONT[1].fetch_add(1, Ordering::Relaxed);
                CLOSED_FRONT[3].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if let Some(t) = t_plan {
                    CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                self.refresh_spans(spans, due, planning);
                return;
            }
            CLOSED_FRONT[2].fetch_add(1, Ordering::Relaxed);
        }
        let steps: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
        if (wide_plan() || crate::watch::port_guard_plan()) && runs.len() >= 2 && steps >= WIDE_PLAN_STEPS {
            #[derive(Clone, Copy)]
            struct Lists(*const *const HostList, usize);
            // SAFETY: the lists outlive the call, which waits for every job.
            unsafe impl Send for Lists {}
            unsafe impl Sync for Lists {}
            let lists: Vec<*const HostList> = runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
            let at = Lists(lists.as_ptr(), lists.len());
            let fronts: std::sync::Arc<Vec<std::sync::Mutex<Option<ListFront>>>> =
                std::sync::Arc::new((0..runs.len()).map(|_| std::sync::Mutex::new(None)).collect());
            let out = fronts.clone();
            let textures = wide_textures();
            let collect_shadows = !reuse_spans;
            crate::shadow::wide_each(runs.len(), move |n| {
                let at = at;
                // SAFETY: as above; a list's deferred steps are behind its lock.
                let list = unsafe { &**at.0.add(n) };
                debug_assert!(n < at.1);
                let front = list_front(&list.deferred().copies, textures, collect_shadows);
                *out[n].lock().unwrap_or_else(|e| e.into_inner()) = Some(front);
            });
            drop(lists);
            planning.next("refreshes in front: the spans");
            let fronts: Vec<ListFront> = fronts.iter().map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()).collect();
            let spans = self.joined_front(&fronts, parts, reuse_spans, &mut due);
            if let Some(t) = t_plan {
                CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.refresh_spans(spans, due, planning);
            return;
        }
        if reuse_spans {
            self.touches.clear();
            self.touches.reserve(steps + parts.len());
            let mut touches = std::mem::take(&mut self.touches);
            for (n, list) in runs.iter().enumerate() {
                if parts.contains(&n) {
                    touches.push(Touch::Part);
                }
                for step in &list.deferred().copies {
                    match step {
                        Step::Refresh(shadow, at, len) => {
                            let key = std::sync::Arc::as_ptr(shadow) as usize;
                            touches.push(Touch::Refresh(key, *at, *at + *len));
                        }
                        Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                        Step::Texture(staging) if wide_textures() => {
                            if self.texture_due_staging(staging) {
                                due.push(staging.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
            planning.next("refreshes in front: the spans");
            let spans: Vec<_> = front_spans(touches.drain(..))
                .into_iter()
                .filter_map(|(key, from, to)| Some((self.spans[*self.spans_at.get(&key)?].0.clone(), from, to)))
                .collect();
            self.touches = touches;
            if let Some(t) = t_plan {
                CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.refresh_spans(spans, due, planning);
            return;
        }
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> =
            ByCopy::with_capacity_and_hasher(BATCH_ROOM[0].load(Ordering::Relaxed), Default::default());
        let mut touches = Vec::with_capacity(steps + parts.len());
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                touches.push(Touch::Part);
            }
            let mut last = 0;
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        if key != last {
                            copies.entry(key).or_insert_with(|| shadow.clone());
                            last = key;
                        }
                        touches.push(Touch::Refresh(key, *at, *at + *len));
                    }
                    Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                    Step::Texture(staging) if wide_textures() => {
                        if self.texture_due_staging(staging) {
                            due.push(staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        planning.next("refreshes in front: the spans");
        let spans: Vec<_> = front_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.remove(&key)?, from, to)))
            .collect();
        if let Some(t) = t_plan {
            CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        self.refresh_spans(spans, due, planning);
    }

    /// The rest of [`Batch::refresh_front`]: `spans` brought up to date in
    /// front, and the textures `due`.
    fn refresh_spans(
        &mut self,
        spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
        planning: crate::timeline::Span,
    ) {
        planning.end();
        self.front = true;
        self.ahead.reserve(spans.len());
        for (shadow, from, to) in &spans {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        FLUSHES[0].fetch_add(1, Ordering::Relaxed);
        FLUSHES[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
        // Those known to copy nothing are said so here, unless they are very
        // many: then beside the others.
        const FEW: usize = 256;
        let mut spans = spans;
        // (Renderer port #6: offload `nothing_new` checks only when the batch is
        // large enough to amortize worker wakeups on 8-core CPUs.)
        let many = spans.len() > FEW || (wide_plan() || crate::watch::port_guard_plan()) && spans.len() + due.len() >= 64;
        if fast::refresh_shortcuts() && !join::late() && crate::watch::light() {
            let skipped = fast::prefilter(&mut spans);
            FLUSHES[2].fetch_add(skipped as u64, Ordering::Relaxed);
        }
        if !many {
            let _known = crate::timeline::span("refreshes in front: those known to copy nothing");
            let all = spans.len();
            retain_dirty_spans(&mut spans);
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        }
        let fast_on = fast::on();
        let ahead = spans.len() > 1 && (!crate::watch::ask_once_active() || fast_on);
        if ahead {
            fast::ask_ahead(fast_on, &spans);
        }
        FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
        let items = spans.len() + due.len();
        // Joined where the steps first need it ([`join`]).
        if join::late() {
            // The copies dispatched, by address, with their items ([`join`]).
            self.join.items.clear();
            for (i, (shadow, ..)) in spans.iter().enumerate() {
                self.join.items.insert(std::sync::Arc::as_ptr(shadow) as usize, due.len() + i);
            }
            self.front_late(spans, due, many, ahead.then_some(crate::watch::ask_ahead_done as fn()));
            return;
        }
        if !crate::watch::fast_prep() {
            self.join.items.clear();
            for (i, (shadow, ..)) in spans.iter().enumerate() {
                self.join.items.insert(std::sync::Arc::as_ptr(shadow) as usize, due.len() + i);
            }
        }
        let waited = crate::shadow::waited_ns();
        let claims = fast::at_once(fast_on, spans, due, many);
        if items > 0 {
            let (took, waited) = (started.elapsed().as_nanos() as u64, crate::shadow::waited_ns() - waited);
            self.front_waited(took, waited);
            fast::count(fast_on, items, claims, took, waited);
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed)).iter().zip(before).map(|(now, was)| now.saturating_sub(was)).collect::<Vec<_>>();
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed[0], Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    fn refresh_ahead(&mut self, runs: &[&HostList], taken: impl Fn(&HostList, usize) -> bool) {
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => Touch::Write(std::sync::Arc::as_ptr(shadow) as usize),
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        for (shadow, from, to) in &due {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        crate::shadow::wide_each(due.len(), move |i| {
            let (shadow, from, to) = &due[i];
            if !shadow.nothing_new(*from, *to - *from) {
                Self::update(shadow, *from, *to);
            }
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
    }

    /// Flushes pending `self.fills` only if any fill reads from `[dst, dst + len)`
    /// (or `[dst, dst + len)` has an aliased view), allowing non-overlapping fills
    /// to coalesce into one multi-threaded `batch.fill()` at the end of `submit`.
    fn fill_overlapping(&mut self, dst: usize, len: usize) {
        if self.fills.is_empty() || len == 0 {
            return;
        }
        let end = dst.saturating_add(len);
        if crate::watch::has_alias(dst, len)
            || self.fills.iter().any(|&(_, f_src, f_len)| f_src < end && f_src.saturating_add(f_len) > dst)
        {
            self.fill();
        }
    }

    /// The fills noted are done.
    fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            let fills = std::mem::take(&mut self.fills);
            crate::shadow::wide_each(fills.len().div_ceil(PART), move |i| {
                for &(dst, src, len) in fills.iter().skip(i * PART).take(PART) {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        let took = started.elapsed();
        let ns = took.as_nanos() as u64;
        if submit_split_on() {
            CARD_SUB_SPLIT[5].fetch_add(ns, Ordering::Relaxed);
        }
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        SPLIT[7].fetch_add(ns, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    fn refresh_textures(&mut self) {
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let due = std::mem::take(&mut self.due);
        let waited = crate::shadow::waited_ns();
        crate::shadow::wide_each(due.len(), move |i| due[i].refresh());
        self.textures_waited(crate::shadow::waited_ns() - waited);
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    fn flush(&mut self) {
        self.join_front();
        self.refresh_textures();
        self.flush_buffers();
    }

    /// [`Batch::flush`] of the copies' refreshes alone.
    fn flush_buffers(&mut self) {
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _flush = crate::timeline::span("refreshes of copies");
        self.flush_all();
        SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        FLUSHES[0].fetch_add(1, Ordering::Relaxed);
        FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
    }

    fn flush_all(&mut self) {
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 256;
        let light = crate::watch::light();
        if light && fast::refresh_shortcuts() {
            let skipped = fast::prefilter(&mut self.refreshes);
            FLUSHES[2].fetch_add(skipped as u64, Ordering::Relaxed);
        }
        // Renderer port #6: looked at on the threads beside when large enough to
        // amortize worker wakeups on 8-core CPUs.
        let beside = light && (wide_plan() || crate::watch::port_guard_plan()) && wide_refresh() && self.refreshes.len() >= 64;
        if light && self.refreshes.len() <= FEW && !beside {
            let started = std::time::Instant::now();
            let all = self.refreshes.len();
            retain_dirty_spans(&mut self.refreshes);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1 && !crate::watch::ask_once_active();
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            if light {
                // A number to a free thread, not a job to each copy.
                let refreshes = std::mem::take(&mut self.refreshes);
                if thin_fast() && !cfg!(feature = "diagnostics") && refreshes.len() >= 64 && (refreshes.len() > FEW || beside) {
                    const CHUNK: usize = 64;
                    let chunks = refreshes.len().div_ceil(CHUNK);
                    crate::shadow::wide_each(chunks, move |c| {
                        use crate::shadow::NothingNewPrep;
                        let slice = &refreshes[c * CHUNK..(c * CHUNK + CHUNK).min(refreshes.len())];
                        let mut state = [1u8; CHUNK];
                        let mut floor_checks = [(0usize, 0usize, 0usize, 0u64); CHUNK];
                        let mut n_floor = 0usize;
                        for (j, (shadow, from, to)) in slice.iter().enumerate() {
                            match shadow.nothing_new_prep(*from, *to - *from) {
                                NothingNewPrep::Clean => state[j] = 0,
                                NothingNewPrep::Dirty => state[j] = 1,
                                NothingNewPrep::CheckFloor { from, to, floor } => {
                                    floor_checks[n_floor] = (j, from, to, floor);
                                    n_floor += 1;
                                    state[j] = 2;
                                }
                                NothingNewPrep::Fallback => state[j] = 2,
                            }
                        }
                        if n_floor > 0 {
                            let j_guard = crate::watch::journal_read();
                            for &(idx, from, to, floor) in &floor_checks[..n_floor] {
                                if crate::watch::nothing_new_floor(&j_guard, from, to, floor) {
                                    state[idx] = 0;
                                }
                            }
                        }
                        let mut dropped = 0u64;
                        for (j, (shadow, from, to)) in slice.iter().enumerate() {
                            if state[j] == 0 {
                                dropped += 1;
                                continue;
                            }
                            if state[j] == 2 && shadow.nothing_new(*from, *to - *from) {
                                dropped += 1;
                                continue;
                            }
                            Self::update(shadow, *from, *to);
                        }
                        if dropped > 0 {
                            FLUSHES[2].fetch_add(dropped, Ordering::Relaxed);
                        }
                    });
                } else {
                    crate::shadow::wide_each(refreshes.len(), move |i| {
                        let (shadow, from, to) = &refreshes[i];
                        if (refreshes.len() > FEW || beside) && shadow.nothing_new(*from, *to - *from) {
                            FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                        Self::update(shadow, *from, *to);
                    });
                }
            } else {
                let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                    .refreshes
                    .drain(..)
                    .map(|(shadow, from, to)| Box::new(move || Self::update(&shadow, from, to)) as Box<dyn FnOnce() + Send>)
                    .collect();
                crate::shadow::wide_run(jobs);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return;
        }
        2 => return,
        _ => {}
    }
    if len == 0 {
        return;
    }
    if crate::gpu_owned::any_owned() {
        crate::gpu_owned::demote_range(src as usize, len, "copy_mapped_src");
        if title_dst {
            crate::gpu_owned::demote_range(dst as usize, len, "copy_mapped_dst");
        }
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded, and it
        // must be a mapping of the host's.
        crate::watch::materialize(dst as usize, len);
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = crate::copystat::fine().then(std::time::Instant::now);
    let since = crate::watch::changes();
    // (A title destination that is away only while the runtime changes a
    // mapping beside it is written when that is done.)
    let whole = read(src, dst, len) || title_dst && crate::watch::again_after_change(since, || read(src, dst, len));
    #[cfg(feature = "diagnostics")]
    if let Some(moved) = moved {
        crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    }
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        crate::watch::lost("a copy of the title's", dst as usize, len);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        let mut plain = remaining;
        if let Some(soft) = crate::watch::soft() {
            let (from_pages, n) = (soft.read)(at as usize, to, remaining);
            if from_pages && n != 0 {
                offset += n;
                continue;
            }
            if n != 0 {
                plain = n;
            }
        }
        let Some((n, readable)) = readable_span(at as usize, plain) else {
            read_pieces(at, to, remaining);
            break;
        };
        if !readable {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    zero(to, n);
                }
            });
        }
    });
}

/// Zeros at `to`, in one 4 KiB page or two. It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this.
fn zero(to: *mut u8, n: usize) {
    if crate::gpu_owned::any_owned() {
        crate::gpu_owned::demote_range(to as usize, n, "zero");
    }
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination that is not there fails the copy.
        if !unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) } {
            crate::watch::lost("zeros", to as usize, n);
        }
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    if crate::gpu_owned::any_owned() {
        crate::gpu_owned::demote_range(src as usize, dst.len(), "read_into");
    }
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads what is there of the `dst.len()` bytes of title memory at `src`,
/// zeros for the rest; returns how many bytes were there. Safe while the
/// runtime remaps title memory (the kernel, or a copy that takes the fault,
/// reads). What the runtime's record says is mapped is read in one go each,
/// and by pieces where that fails; memory it has no record of by pieces.
pub(crate) fn read_there(src: *const u8, dst: &mut [u8]) -> usize {
    let (start, len) = (src as usize, dst.len());
    if len == 0 {
        return 0;
    }
    if crate::gpu_owned::any_owned() {
        crate::gpu_owned::demote_range(start, len, "read_there");
    }
    let mut got = 0;
    let runs = crate::inplace::shown_runs(start, len);
    let mut end = 0;
    for (at, n) in runs.iter().copied().chain(runs.is_empty().then_some((start, len))) {
        let begin = at - start;
        dst[end..begin].fill(0);
        end = begin + n;
        let piece = &mut dst[begin..end];
        if read_into(at as *const u8, piece) {
            got += n;
            continue;
        }
        // (What failed may have written its first pages.)
        got += read_sparse_into(at, piece, |from, bytes| read_into(from as *const u8, bytes));
    }
    dst[end..].fill(0);
    got
}

/// Recover a failed bulk read. A streaming allocation may have MiBs of reserved
/// address space between two small committed mip ranges. Query each region once
/// so a hole does not raise one exception per 4 KiB on the submitting thread.
/// Mappings can change after the query, so even committed runs use checked reads.
fn read_sparse_into(start: usize, dst: &mut [u8], mut copy: impl FnMut(usize, &mut [u8]) -> bool) -> usize {
    let mut offset = 0;
    let mut got = 0;
    while offset < dst.len() {
        let at = start + offset;
        let remaining = dst.len() - offset;
        let mut plain = remaining;
        if let Some(soft) = crate::watch::soft() {
            let (from_pages, n) = (soft.read)(at, dst[offset..].as_mut_ptr(), remaining);
            if from_pages && n != 0 {
                got += n;
                offset += n;
                continue;
            }
            if n != 0 {
                plain = n;
            }
        }
        let region = readable_span(at, plain);
        let len = region.map_or(plain, |(n, _)| n);
        let bytes = &mut dst[offset..offset + len];
        if matches!(region, Some((_, false))) {
            bytes.fill(0);
        } else if region.is_some() && copy(at, bytes) {
            got += len;
        } else {
            // A concurrent unmap can invalidate part of a reported committed run.
            for_pieces(at, len, 4096, |page, count| {
                let part = &mut bytes[page - at..page - at + count];
                if copy(page, part) {
                    got += count;
                } else {
                    part.fill(0);
                }
            });
        }
        offset += len;
    }
    got
}

pub(crate) fn readable_span(at: usize, limit: usize) -> Option<(usize, bool)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    // SAFETY: VirtualQuery inspects this process and fills the supplied structure.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    let span = (info.BaseAddress as usize).saturating_add(info.RegionSize).saturating_sub(at).min(limit);
    let readable = info.State == MEM_COMMIT && info.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0;
    (size == size_of_val(&info) && span != 0).then_some((span, readable))
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    if let Some(soft) = crate::watch::soft() {
        let mut done = 0;
        while done < len {
            let (at, to) = (src.wrapping_add(done), dst.wrapping_add(done));
            let (mut from_pages, mut n) = (soft.read)(at as usize, to, len - done);
            if !from_pages && n != 0 && !read_plain(at, to, n) {
                (from_pages, n) = (soft.read)(at as usize, to, len - done);
                if !from_pages {
                    return false;
                }
            }
            if n == 0 {
                return false;
            }
            done += n;
        }
        return true;
    }
    crate::watch::materialize(src as usize, len);
    read_plain(src, dst, len)
}

/// [`read`] of memory the host has mapped, or has not.
fn read_plain(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes;
        // a source page that is not there fails the copy.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    if crate::gpu_owned::any_owned() {
        crate::gpu_owned::demote_range(dst as usize, len, "write_mapped");
    }
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    crate::watch::materialize(dst as usize, len);
    let direct = direct_writes();
    let since = crate::watch::changes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is ours; a destination page that is not
            // there, or not writable, fails the copy.
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if write(at, n) {
                    return;
                }
                // The kernel's write (`VICTORY_SAFE_COPY=0`) fails where a
                // refresh guarded the block again since the caller opened
                // it; and any where the runtime was changing a mapping.
                crate::watch::writing(at, n);
                if !write(at, n) && !crate::watch::again_after_change(since, || write(at, n)) {
                    crate::watch::lost("a host copy's bytes", at, n);
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        flush_async_send();
        &self.queue
    }

    /// A buffer in the upload heap, mapped for writing.
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    /// Every copy reads from offset zero. Growing or replacing the cached
    /// source is safe because recording lists hold their own references.
    pub(crate) fn texture_zero_source(&self, bytes: u64) -> Option<ID3D12Resource> {
        const MAX_CACHED: u64 = 4 << 20;
        let make = |size: u64| {
            let len = usize::try_from(size).ok().filter(|&n| n <= isize::MAX as usize && n != 0)?;
            let (buffer, ptr) = self.upload_buffer(size)?;
            name(&buffer, || format!("zero upload buffer ({size} bytes)"));
            // SAFETY: the newly mapped buffer holds len bytes and has no readers yet.
            unsafe {
                std::ptr::write_bytes(ptr, 0, len);
                buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: len }));
            }
            Some(buffer)
        };
        if bytes > MAX_CACHED || bytes == 0 {
            return make(bytes);
        }
        let mut cached = self.texture_zeros.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((size, buffer)) = &*cached && *size >= bytes {
            return Some(buffer.clone());
        }
        let size = bytes.next_power_of_two().max(64 << 10);
        let Some(buffer) = make(size) else {
            return (size != bytes).then(|| make(bytes)).flatten();
        };
        *cached = Some((size, buffer.clone()));
        Some(buffer)
    }

    #[track_caller]
    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let caller = std::panic::Location::caller();
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    resident_from(&self.device, b, "upload buffer", Some(size), caller)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "an upload buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 2;

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    last_present_status: Option<windows::core::HRESULT>,
    meter: Meter,
    composer: Option<crate::compose::Composer>,
    overlay_blend: picture::Blend,
    panel: panel::Panel,
    notice: panel::Notice,
    menu: menu::Menu,
    tearing: bool,
    presents_tearing: bool,
    present_refused: bool,
}

/// Whether the swap chain lets a frame be shown as soon as it is presented,
/// not at the screen's next refresh (`VICTORY_TEARING=0`: not).
fn tearing(factory: &IDXGIFactory2) -> bool {
    if std::env::var("VICTORY_TEARING").is_ok_and(|v| v.trim() == "0") {
        return false;
    }
    let Ok(factory) = factory.cast::<IDXGIFactory5>() else { return false };
    let mut allowed = windows::core::BOOL(0);
    // SAFETY: a BOOL-sized answer for this feature.
    let asked = unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            (&raw mut allowed).cast(),
            size_of_val(&allowed) as u32,
        )
    };
    asked.is_ok() && allowed.as_bool()
}

/// The swap chain's flags for [`tearing`].
fn chain_flags(tearing: bool) -> DXGI_SWAP_CHAIN_FLAG {
    if tearing { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING } else { DXGI_SWAP_CHAIN_FLAG(0) }
}

/// The caption's text after the window's own, with `VICTORY_CAPTION_STATS` off.
fn meter_text(fps: f64, ms: f64, draws: f64, shown_per_frame: u32) -> String {
    match shown_per_frame {
        1 => format!(" | VIctory-NVIDIA {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame"),
        per => format!(
            " | VIctory-NVIDIA {fps:.0} fps (frame gen {:.0} fps) {ms:.1} ms/frame {draws:.0} draws/frame",
            fps * f64::from(per)
        ),
    }
}

/// Summary statistics for a window of frame-to-frame intervals (ms):
/// `(count, median, p95, p99, longest, over_50ms, over_100ms)`.
fn frame_times_summary(ms: &mut [f32]) -> Option<(usize, f32, f32, f32, f32, usize, usize)> {
    if ms.is_empty() {
        return None;
    }
    ms.sort_by(f32::total_cmp);
    let at = |q: f32| ms[((ms.len() - 1) as f32 * q).round() as usize];
    let over = |limit: f32| ms.iter().filter(|&&m| m > limit).count();
    Some((ms.len(), at(0.5), at(0.95), at(0.99), ms[ms.len() - 1], over(50.0), over(100.0)))
}

/// The times between presents over the last 5 s: their median, 95th and
/// 99th percentiles, the longest, and how many were over 50 and 100 ms (a
/// frame rate's steadiness, which the averages of the frame-rate line hide).
fn frame_times_line(mut ms: Vec<f32>) {
    let Some((count, median, p95, p99, longest, over50, over100)) = frame_times_summary(&mut ms)
    else {
        return;
    };
    tracing::info!(
        "frame times over the last 5 s: {count} frames, median {median:.1} ms, p95 {p95:.1}, p99 {p99:.1}, longest {longest:.1}; {over50} over 50 ms, {over100} over 100 ms",
    );
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
/// The frame rate the meter last counted, in tenths of a frame a second (0: none yet): for the
/// line at the top of the picture (`menu.rs`).
pub(crate) static METER_FPS_TENTHS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
struct Meter {
    since: std::time::Instant,
    frames: u32,
    composite_frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    drawn: u64,
    logged: std::time::Instant,
    /// The caption the window had, once read.
    caption: Option<Vec<u16>>,
    /// The last present, and the times between presents since the last
    /// 5 s line (ms), for [`frame_times_line`].
    last_frame: std::time::Instant,
    intervals: Vec<f32>,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            composite_frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            caption: None,
            last_frame: now,
            intervals: Vec::with_capacity(512),
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND, composed: bool) {
        match mapping_sites::presented() {
            mapping_sites::Present::Armed => tracing::info!(frame = crate::frame::current(), "armed per-present GPU residency accounting"),
            mapping_sites::Present::Frame(n, summary) => tracing::info!(
                present_in_capture = n, frame = crate::frame::current(), %summary, "GPU residency by allocation site in this present interval"
            ),
            mapping_sites::Present::None => {}
        }
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        self.composite_frames += u32::from(composed);
        let now = std::time::Instant::now();
        self.intervals.push((now - self.last_frame).as_secs_f32() * 1000.0);
        self.last_frame = now;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let window_frames = self.frames;
        let composite_frames = std::mem::take(&mut self.composite_frames);
        let frames = f64::from(window_frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        METER_FPS_TENTHS.store((fps * 10.0).round() as u32, Ordering::Relaxed);
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let left_out = crate::pipeline::take_left_out() as f64 / frames;
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let refused = BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        let biggest = BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
        tracing::info!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22)"
        );
        crate::shadow::exact_line(frames);
        crate::descriptor::sync_line(frames);
        late_line(frames);
        crate::queue::behind_line(frames);
        card_clock_line(frames, ms);
        two_queues::line(frames);
        crate::streamline::line(frames);
        crate::title_events::line(frames);
        crate::indirect::merge::line(frames);
        #[cfg(feature = "diagnostics")]
        spans::line(frames);
        crate::shadow::back_line(frames);
        submit_split_line(frames);
        fresh_open_line(frames);
        crate::heap_marks::line(frames);
        #[cfg(feature = "diagnostics")]
        split_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let wc_left = crate::shadow::WC_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            if passes + compares + wc_left > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes; \
                     {wc_left:.1} MB declared written in write-combined memory left on the card (VICTORY_WC_NO_BACK)",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        {
            let [own, asking, still, all] =
                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            let [through, left, filled, short] =
                [0, 1, 2, 3].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left + filled > 0.0 {
                tracing::info!(
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                     {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                     with less than was mapped (looked at again)"
                );
            }
            let [read, waited] =
                [0, 1].map(|i| crate::texture::EXACT_UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if read + waited > 0.0 {
                tracing::info!(
                    "exact texture refreshes (uploads before a bake) that found title memory being remapped, per frame: \
                     {read:.1} read whole through the kernel without waiting, {waited:.1} waited (a page was not there) \
                     (VICTORY_EXACT_NO_WAIT=0: all wait)"
                );
            }
        }
        {
            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            frame_times_line(std::mem::take(&mut self.intervals));
            #[cfg(not(feature = "diagnostics"))]
            commit_line(private_bytes());
            let [views, bytes] = crate::draw::CBV_COPY_TRIMMED
                .each_ref()
                .map(|c| c.load(Ordering::Relaxed));
            if views > 0 {
                tracing::info!(views, bytes, "oversized table CBV copies trimmed since launch");
            }
            {
                let [again, recorded] = [0, 1].map(|i| crate::draw::READ_VERIFIED[i].load(Ordering::Relaxed));
                if again > 0 {
                    tracing::info!(
                        "views read once and made readable again all the same (VICTORY_READ_ONCE=verify), since the start: {again}; \
                         for {recorded} of them that recorded something"
                    );
                }
            }
            crate::draw::table_memo_line(frames);
            crate::draw::list_alias_line(frames);
            let variants = crate::pipeline::variants_made();
            if variants > 0 {
                tracing::info!(
                    variants,
                    "graphics pipeline target-format variants compiled since launch (VICTORY_TARGET_VARIANTS=1)"
                );
            }
            {
                let [n, bytes, big] = kept_under_flights();
                tracing::info!(
                    "title copies done on the CPU at submission into a host copy in the PC's memory while an earlier submission \
                     was still on the card and declared no write there, since the start: {n} ({} MB, {big} of them over 8 MiB); \
                     each may have changed bytes that earlier submission was still reading, and nothing waits for it; \
                     0 means the case never happened",
                    bytes >> 20
                );
            }
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            crate::tiles::status();
            crate::sparse_buf::status();
            {
                let [queued, due, away, partly, oldest, fresh, fresh_waited, short, short_waited, part_frames] =
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue (VICTORY_FAIR_DUE={}): {queued} slots, {due} of them due \
                     ({fresh} never looked at, oldest {fresh_waited} frames; {short} showing less than title holds, \
                     oldest {short_waited} frames; oldest written {oldest} frames ago), \
                     {away} waiting for their memory, {partly} uploaded in part (longest {part_frames} frames); since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::descriptor::host::fair_due(),
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
            }
            tracing::info!(
                "slots of textures made while lists sent before them ran, shown once those had run (VICTORY_SHOW_NEW_LATER={}), since the start: {}",
                u8::from(crate::descriptor::host::show_new_later()),
                crate::descriptor::host::NEW_LATER.load(Ordering::Relaxed)
            );
            if let Some([budget, used, blocks, buffers, targets, line]) =
                crate::resource::room_terms(host().and_then(|h| h.video_memory()))
            {
                let weighed = used.saturating_sub(blocks) + buffers + targets;
                tracing::info!(
                    "the texture queue's room: {used} MB in use - {blocks} MB free in texture blocks + {buffers} MB kept for \
                     card copies of title buffers + {targets} MB kept for render targets = {weighed} MB against a line of \
                     {line} MB ({:.1} % of a budget of {budget} MB): {}",
                    line as f64 * 100.0 / budget.max(1) as f64,
                    if weighed < line { "room" } else { "no room, new textures wait" }
                );
            }
            {
                crate::draw::log_heap_texture_stats();
                let served = crate::descriptor::host::SERVED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                if served[0] + served[3] > 0 {
                    tracing::info!(
                        "textures picked by index served for the first time in the last 5 seconds: {} at their first look, \
                         {:.1} frames after they were due ({} at most), {} after their memory was found not there, {:.1} frames after their write ({} at most)",
                        served[0],
                        served[1] as f64 / served[0].max(1) as f64,
                        served[2],
                        served[3],
                        served[4] as f64 / served[3].max(1) as f64,
                        served[5]
                    );
                }
                let lock = crate::descriptor::QUEUE_LOCK.each_ref().map(|row| row.each_ref().map(|n| n.swap(0, Ordering::Relaxed)));
                let [taken, waited, held, skipped] = lock;
                if taken.iter().sum::<u64>() + skipped.iter().sum::<u64>() > 0 {
                    let ms = |ns: u64| ns / 1_000_000;
                    tracing::info!(
                        "the texture queue's lock in the last 5 seconds: taken {} times ({} pass, {} due, {} mark-due, {} record, {} tabled, {} stale, {} else); waited {} ms; held {}/{}/{} ms; skipped {} ({}/{}/{}); tabled_reread={}, host_tex_left_out={}",
                        taken.iter().sum::<u64>(), taken[0], taken[1], taken[2], taken[3], taken[4], taken[5], taken[6],
                        ms(waited.iter().sum::<u64>()), ms(held[1]), ms(held[2]), ms(held[5]),
                        skipped.iter().sum::<u64>(), skipped[3], skipped[4], skipped[5],
                        crate::descriptor::host::TABLED_WRITES[2].load(Ordering::Relaxed),
                        crate::descriptor::host::HOST_TEXTURES_LEFT_OUT.load(Ordering::Relaxed),
                    );
                }
            }
            if crate::resource::held_only() {
                let [copies, bytes, grown, whole] = [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                let [flipped, missed] = [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                     {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                     out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                     {} looks for textures to let go, {:.2} ms each, the longest {:.1}",
                    bytes >> 20,
                    whole >> 20,
                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                    crate::pool::texture_room() >> 20,
                    crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                    crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                        / 1e3
                        / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                    crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] =
                    [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            crate::gpu_owned::report(frames);
            priority_readback_report(frames);
            crate::nanmeter::line(frames);
            if let Some(mem @ [budget, used, shared_budget, shared_used]) = host().and_then(|h| h.video_memory()) {
                let [card_buf_and_win, bvh_arenas] = crate::shadow::vram_breakdown();
                let [tex_blocks_mb, stage_blocks_mb] = crate::pool::memory();
                let tex_free_mb = crate::pool::texture_room() >> 20;
                let tiled_mb = crate::tiles::given_total() >> 20;
                let tiled_free_mb = crate::tiles::free_bytes() >> 20;
                let sparse_mb = crate::sparse_buf::mapped_bytes() >> 20;
                let sparse_heap_mb = crate::sparse_buf::heap_bytes() >> 20;
                let sparse_virt_mb = crate::sparse_buf::virtual_bytes() >> 20;
                let sparse_cpu_mb = crate::sparse_buf::cpu_commit_bytes() >> 20;
                let rts_mb = crate::resource::targets_bytes() >> 20;
                let card_kept_mb = crate::shadow::card_room_kept() >> 20;
                let rts_kept_mb = crate::resource::targets_room_kept_for(budget) >> 20;
                let room_now = crate::resource::room(Some(mem));
                tracing::info!(
                    "vram budget: local {} / {} MB (cap {:?} MB; card+bar {} MB, bvh {} MB, sparse-buf {} MB [heaps {} MB, virt {} MB, cpu {} MB], \
                     tex-pool {} MB [free {} MB], tiled {} MB [free {} MB], rts {} MB; kept card {} + rts {} MB, room={}); \
                     shared {} / {} MB (stage-pool {} MB)",
                    used >> 20,
                    budget >> 20,
                    vram_budget_cap().map(|c| c >> 20),
                    card_buf_and_win >> 20,
                    bvh_arenas >> 20,
                    sparse_mb,
                    sparse_heap_mb,
                    sparse_virt_mb,
                    sparse_cpu_mb,
                    tex_blocks_mb,
                    tex_free_mb,
                    tiled_mb,
                    tiled_free_mb,
                    rts_mb,
                    card_kept_mb,
                    rts_kept_mb,
                    room_now,
                    shared_used >> 20,
                    shared_budget >> 20,
                    stage_blocks_mb
                );
                crate::residency::report(Some(mem));
                let [raw_srv, raw_uav] = crate::descriptor::host::raw_view_counts();
                tracing::info!(
                    "raw view clamp (past end, shortened, sub-dword, unaligned) since start: SRV {raw_srv:?}, UAV {raw_uav:?}"
                );
            }
            let [raw_srv, raw_uav] = crate::descriptor::host::raw_view_counts();
            tracing::info!(
                window_frames,
                composite_frames,
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made, {left_out:.0} left out) and \
                 {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}; \
                 raw view clamp (past end, shortened, sub-dword, unaligned) since start: SRV {raw_srv:?}, UAV {raw_uav:?}",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            #[cfg(feature = "diagnostics")]
            caption::slow_sets_line();
            #[cfg(feature = "diagnostics")]
            {
                let put = [0, 1, 2, 3].map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                    put[0],
                    put[1],
                    put[2] / 1e6,
                    put[3]
                );
                traffic::line(self.copy_stats_frames as f64);
                no_store::line(self.copy_stats_frames as f64);
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(own) = &self.caption else { return };
        let with_status: Vec<u16>;
        let caption = match menu::status::line() {
            Some(words) => {
                with_status = own.iter().copied().chain(format!(" | {words}").encode_utf16()).collect();
                &with_status
            }
            None => own,
        };
        let figures = caption::Figures { fps, ms, preparing: cpu, waits: gpu, draws };
        let text = caption::posted(caption::on(), caption, figures, || {
            meter_text(fps, ms, draws, crate::streamline::shown_per_frame())
        });
        static PENDING: caption::Mailbox<(usize, caption::Posted)> = caption::Mailbox::new();
        static SETTER: std::sync::Once = std::sync::Once::new();
        PENDING.post((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    let mut sampler = caption::Sampler::new();
                    loop {
                        let next = if caption::on() { Some(PENDING.wait()) } else { PENDING.take() };
                        match next {
                            Some((hwnd, posted)) => {
                                let text = caption::finish(posted, || sampler.sample());
                                caption::time_set(|| {
                                    // SAFETY: a window handle and a NUL-terminated text.
                                    unsafe {
                                        let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                                    }
                                });
                            }
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black.
    #[allow(dead_code)]
    pub(crate) fn present(&self, texture: &ID3D12Resource, state: u32, frame: u64) -> Option<bool> {
        self.present_planes(texture, state, None, frame)
    }

    /// Shows `texture`, optionally alpha-compositing a second `overlay` plane
    /// over it (Series S two-plane presentation), and returns them to their states.
    pub(crate) fn present_planes(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
    ) -> Option<bool> {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let planes = overlay.and_then(|(over, over_state)| {
            // SAFETY: a live overlay resource.
            let over_desc = unsafe { over.GetDesc() };
            Some((
                over,
                D3D12_RESOURCE_STATES(over_state as i32),
                crate::compose::view(&desc)?,
                crate::compose::view(&over_desc)?,
            ))
        });
        let format = if planes.is_some() {
            DXGI_FORMAT_R8G8B8A8_UNORM
        } else {
            let Some(format) = swap_format(desc.Format) else {
                tracing::warn!(format = desc.Format.0, "cannot present this format");
                return None;
            };
            format
        };
        let (width, height) = (desc.Width as u32, desc.Height);
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "no swap chain");
                    return None;
                }
            };
        }
        let state_u32 = state;
        let p = presenter.as_mut()?;
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made; showing base plane only");
                    drop(presenter);
                    return self.present_planes(texture, state_u32, None, frame);
                }
            }
        }
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            crate::streamline::resizing();
            crate::streamline::fsr::resizing();
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(swap_buffers(), width, height, format, chain_flags(p.tearing))
            };
            match resized {
                Ok(()) => {
                    if p.format != format {
                        p.composer = None;
                        p.overlay_blend = picture::Blend::default();
                    }
                    (p.width, p.height, p.format) = (width, height, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made after resize; showing base plane only");
                    drop(presenter);
                    return self.present_planes(texture, state_u32, None, frame);
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state_u32 as i32);
        // SAFETY: our swap chain, list and live source texture(s).
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = crate::capture::wanted(frame) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.ours_event("ours: present");
            copy.keep(texture);
            let list = &copy.list;
            let composed = if let Some((over, over_state, base_fmt, over_fmt)) = planes {
                copy.keep(over);
                if let Some(composer) = p.composer.as_mut() {
                    let mut pre = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(texture, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(over, over_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    pre.push(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
                    list.ResourceBarrier(&pre);
                    let compose_slot = slot.map_or(0, |i| i + 1);
                    if let Err(err) = composer.record(
                        self,
                        compose_slot,
                        list,
                        [(texture, base_fmt), (over, over_fmt)],
                        &back,
                        (width, height),
                    ) {
                        copy.close();
                        drop(back);
                        drop(presenter);
                        tracing::warn!(%err, "could not record display composite; presenting the base plane");
                        return self.present_planes(texture, state_u32, None, frame);
                    }
                    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            frame,
                            width,
                            height,
                            base_format = base_fmt.0,
                            overlay_format = over_fmt.0,
                            "display output: compositing two planes (overlay active)"
                        );
                    }
                    let mut post = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, state));
                    }
                    if over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(over, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, over_state));
                    }
                    post.push(transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ));
                    list.ResourceBarrier(&post);
                    true
                } else {
                    false
                }
            } else {
                false
            };
            if !composed {
                let mut pre = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    pre.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                }
                pre.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_PRESENT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                list.ResourceBarrier(&pre);
                list.CopyResource(&back, texture);
            }
            #[cfg(feature = "diagnostics")]
            let capture = crate::capture::wanted(frame)
                .then(|| {
                    if composed {
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let res = crate::capture::read_back(&self.device, list, &back);
                        list.ResourceBarrier(&[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        res
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() || composed {
                None
            } else {
                crate::capture::probe(&self.device, list, texture)
            };
            // (With two planes composed, the composite is what is read.)
            #[cfg(feature = "diagnostics")]
            let watched = if composed {
                if crate::popwatch::on() {
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    let taken = crate::popwatch::take(&self.device, list, &back);
                    list.ResourceBarrier(&[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                    taken
                } else {
                    None
                }
            } else {
                crate::popwatch::take(&self.device, list, texture)
            };
            bootvideo::draw(self, copy, &back, (width, height), format);
            p.panel.draw(self, copy, &back, (width, height), format);
            p.notice.draw(self, copy, &back, (width, height), format);
            p.menu.draw(&mut p.overlay_blend, self, copy, &back, (width, height), format);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            if composed {
                list.ResourceBarrier(&[transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                )]);
            } else {
                let mut post = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    post.push(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
                }
                post.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ));
                list.ResourceBarrier(&post);
            }
            crate::streamline::fsr::before_present(
                &self.device,
                &p.swap_chain,
                list,
                [width, height],
                format,
                (texture, state_u32),
                composed && overlay.is_some(),
            );
            copy.close();
            if crate::ambient::surfaces::active() {
                copy.light_stamp(crate::ambient::surfaces::Stamp::Display(frame));
            }
            let flown = match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            #[cfg(feature = "diagnostics")]
            if let Some(taken) = watched {
                crate::popwatch::sent(taken, flown, frame);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = flown;
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            crate::replay::record::present(texture, state);
            flush_async_send();
            let mut showing = crate::timeline::span("the host's Present");
            let presenting = crate::streamline::present_begins(
                frame,
                crate::streamline::Planes {
                    base: (texture, state_u32),
                    overlay: overlay.filter(|_| composed),
                    size: [width, height],
                },
            );
            let called = crate::streamline::present_called(&presenting);
            let mut status = p.swap_chain.Present(
                0,
                if p.presents_tearing { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) },
            );
            if status.is_err() && p.presents_tearing {
                tracing::warn!(code = %status, frame, "a present shown at once was refused; presenting at the next refresh for the rest of the run");
                p.presents_tearing = false;
                status = p.swap_chain.Present(0, DXGI_PRESENT(0));
            } else if status.is_err() && !p.present_refused {
                p.present_refused = true;
                tracing::warn!(code = %status, frame, "a present was refused (logged once)");
            }
            crate::streamline::present_returned(called);
            crate::streamline::present_ends(presenting);
            if crate::ambient::surfaces::active() {
                let mut stats = windows::Win32::Graphics::Dxgi::DXGI_FRAME_STATISTICS::default();
                let stats = p.swap_chain.GetFrameStatistics(&mut stats).ok().map(|()| stats);
                crate::ambient::surfaces::shown(frame, p.swap_chain.GetLastPresentCount().ok(), status.0, stats);
            }
            showing.next("the frame meter");
            let accepted = status == windows::Win32::Foundation::S_OK;
            if p.last_present_status.replace(status) != Some(status) {
                if accepted {
                    tracing::info!(frame, hwnd = ?p.hwnd, composed, "window swap chain accepted a frame");
                } else {
                    tracing::warn!(frame, hwnd = ?p.hwnd, ?status, composed, "window swap chain did not confirm presentation");
                }
            }
            if !accepted {
                showing.end();
                return None;
            }
            p.panel.frame(p.meter.line_due());
            p.menu.frame();
            p.meter.frame(p.hwnd, composed);
            if submit_split_on() {
                CARD_AFTER_PRESENT.store(true, Ordering::Relaxed);
            }
            showing.end();
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Lets the swap chain and what presents with it go, once everything sent has run.
    pub(crate) fn drop_presenter(&self) {
        settle_now(WHY_SYNC);
        *self.presenter.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let tearing = tearing(&factory);
            tracing::info!(tearing, "swap chain: frames shown as soon as presented (VICTORY_TEARING=0: at the next refresh)");
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: swap_buffers(),
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: chain_flags(tearing).0 as u32,
                ..Default::default()
            };
            let fsr = crate::streamline::fsr::swap_chain(&factory, &self.queue, hwnd, &desc);
            let proxied = if fsr.is_some() { None } else { crate::streamline::swap_chain_factory(&factory) }.map(|(proxy, queue)| {
                proxy
                    .CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None)
                    .and_then(|s| s.cast::<IDXGISwapChain3>())
            });
            let swap_chain = if let Some(swap_chain) = fsr {
                swap_chain
            } else {
                match proxied {
                    Some(Ok(swap_chain)) => {
                        crate::streamline::swap_chain_made(true, None);
                        if let Ok(parent) = swap_chain.GetParent::<IDXGIFactory1>() {
                            let _ = parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
                        }
                        swap_chain
                    }
                    Some(Err(e)) => {
                        crate::streamline::swap_chain_made(false, Some(&e));
                        factory
                            .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                            .cast::<IDXGISwapChain3>()?
                    }
                    None => crate::streamline::present_hooked(
                        factory
                            .CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?
                            .cast::<IDXGISwapChain3>()?,
                    ),
                }
            };
            // Keep the presenter windowed when the user presses Alt+Enter.
            let _ = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, format = format.0, "presenting to a window");
            self.log_video_memory("right after the swap chain is made");
            bootvideo::cover::title_window_is(hwnd);
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                last_present_status: None,
                meter: Meter::new(),
                composer: None,
                overlay_blend: picture::Blend::default(),
                panel: panel::Panel::new(),
                notice: panel::Notice::new_with_warmup(
                    menu::warmup_seconds().map(menu::warmup_notice).unwrap_or_default(),
                ),
                menu: menu::Menu::new(),
                tearing,
                presents_tearing: tearing,
                present_refused: false,
            })
        }
    }
}

/// The property our hook of the title's window procedure puts on the
/// windows the title makes (`TITLE_PROC` in `victory_hle::modules::lifecycle`).
const TITLE_HOOK: PCWSTR = w!("victory.wndproc");

/// A visible top-level window of this process, as [`title_window`] finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    hwnd: usize,
    hooked: bool,
    sized: bool,
}

/// Which of `candidates` (in z-order, topmost first) is the title's: the
/// one our hook marked, else the first with a client area. Pure, for testing.
fn pick_title_window(candidates: &[Candidate]) -> Option<usize> {
    candidates
        .iter()
        .find(|c| c.hooked)
        .or_else(|| candidates.iter().find(|c| c.sized))
        .map(|c| c.hwnd)
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
                && !bootvideo::cover::is_cover(hwnd)
            {
                let mut area = RECT::default();
                let sized = GetClientRect(hwnd, &mut area).is_ok() && area.right > area.left && area.bottom > area.top;
                let hooked = !GetPropW(hwnd, TITLE_HOOK).0.is_null();
                (*(found.0 as *mut Vec<Candidate>)).push(Candidate { hwnd: hwnd.0 as usize, hooked, sized });
            }
        }
        true.into()
    }
    let mut found: Vec<Candidate> = Vec::new();
    // SAFETY: the callback only adds to `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    let picked = pick_title_window(&found);
    if !found.iter().any(|c| c.hooked) {
        tracing::info!(
            windows = found.len(),
            "no window of the title's among ours: presenting to the first with a client area, if any"
        );
    }
    picked.map(|hwnd| HWND(hwnd as *mut _))
}

#[cfg(test)]
mod title_window_tests {
    use super::{Candidate, pick_title_window};

    fn window(hwnd: usize, hooked: bool, sized: bool) -> Candidate {
        Candidate { hwnd, hooked, sized }
    }

    #[test]
    fn the_titles_window_wins_over_a_pseudo_console_above_it() {
        let found = [window(1, false, false), window(2, true, true)];
        assert_eq!(pick_title_window(&found), Some(2));
    }

    #[test]
    fn the_titles_window_counts_even_while_its_client_area_is_empty() {
        let found = [window(1, false, true), window(2, true, false)];
        assert_eq!(pick_title_window(&found), Some(2));
    }

    #[test]
    fn without_one_of_the_titles_the_first_with_a_client_area() {
        let found = [window(1, false, false), window(2, false, true), window(3, false, true)];
        assert_eq!(pick_title_window(&found), Some(2));
    }

    #[test]
    fn a_pseudo_console_alone_is_no_window_to_present_to() {
        assert_eq!(pick_title_window(&[window(1, false, false)]), None);
        assert_eq!(pick_title_window(&[]), None);
    }
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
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

/// Highest value signalled on `Host::fence` (direct queue), readable lock-free
/// by the independent `FastCopy` queue for Class 2 VEH demotions and Class 3
/// priority readbacks without acquiring `Host::submitted`.
static SUBMITTED_FENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether Class 3 priority fast-lane readbacks (`GetBVHCompactedSize`, etc.)
/// are fetched asynchronously on `FastCopy` ahead of bulk `relay`
/// (`VICTORY_PRIORITY_READBACK=0` disables; default ON).
pub(crate) fn priority_readback_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRIORITY_READBACK").is_none_or(|v| v != "0"))
}

struct PriorityJob {
    wait_fence: u64,
    fetched_after: u64,
    items: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
}

static PRIORITY_QUEUE: Mutex<std::collections::VecDeque<PriorityJob>> =
    Mutex::new(std::collections::VecDeque::new());
static PRIORITY_CV: std::sync::Condvar = std::sync::Condvar::new();
static PRIORITY_THREAD: OnceLock<()> = OnceLock::new();
/// Telemetry counters: 0 batches, 1 items, 2 bytes written to title RAM,
/// 3 direct-fence wait us (outside `FAST_COPY` lock), 4 FastCopy DMA us.
static PRIORITY_RB_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn enqueue_priority_readbacks(
    wait_fence: u64,
    fetched_after: u64,
    items: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
) {
    PRIORITY_THREAD.get_or_init(|| {
        let _ = std::thread::Builder::new()
            .name("victory-priority-rb".into())
            .spawn(priority_readback_loop);
    });
    {
        let mut q = PRIORITY_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back(PriorityJob { wait_fence, fetched_after, items });
    }
    PRIORITY_CV.notify_one();
}

fn priority_readback_loop() {
    loop {
        let job = {
            let mut q = PRIORITY_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
            while q.is_empty() {
                q = PRIORITY_CV.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            // Coalesce any already-queued priority jobs into a single FastCopy submit
            // waiting on the highest fence so back-to-back asks land in one DMA.
            let mut merged = q.pop_front().unwrap();
            while let Some(next) = q.pop_front() {
                merged.wait_fence = merged.wait_fence.max(next.wait_fence);
                merged.fetched_after = merged.fetched_after.max(next.fetched_after);
                merged.items.extend(next.items);
            }
            merged
        };
        if let Some(host) = host() {
            host.priority_readback_batch(&job.items, job.wait_fence, job.fetched_after);
        }
    }
}

fn priority_readback_report(frames: f64) {
    let batches = PRIORITY_RB_STATS[0].swap(0, Ordering::Relaxed);
    let items = PRIORITY_RB_STATS[1].swap(0, Ordering::Relaxed);
    let bytes = PRIORITY_RB_STATS[2].swap(0, Ordering::Relaxed);
    let fence_us = PRIORITY_RB_STATS[3].swap(0, Ordering::Relaxed);
    let dma_us = PRIORITY_RB_STATS[4].swap(0, Ordering::Relaxed);
    if batches == 0 {
        return;
    }
    let f = frames.max(1.0);
    tracing::info!(
        "Class 3 priority readbacks (VICTORY_PRIORITY_READBACK): per frame {:.1} batches, {:.1} items, {:.0} B landed, {:.2} ms fence wait + {:.2} ms FastCopy DMA",
        batches as f64 / f,
        items as f64 / f,
        bytes as f64 / f,
        fence_us as f64 / 1000.0 / f,
        dma_us as f64 / 1000.0 / f,
    );
}

/// Independent `D3D12_COMMAND_LIST_TYPE_COPY` queue + tiny reusable readback
/// buffer used by Class 2 on-demand VEH piece materialization and Class 3
/// priority readbacks (`GetBVHCompactedSize`) without contending on the direct
/// queue or bulk `relay`.
struct FastCopy {
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    event: HANDLE,
    seq: u64,
    readback: Option<(ID3D12Resource, *mut u8, u64)>,
}

// SAFETY: accessed exclusively under `FAST_COPY`'s mutex; COM handles and
// mapped readback pointer are owned by `FastCopy`.
unsafe impl Send for FastCopy {}

static FAST_COPY: OnceLock<Mutex<Option<FastCopy>>> = OnceLock::new();

impl Host {
    fn fast_copy_mutex(&self) -> &Mutex<Option<FastCopy>> {
        FAST_COPY.get_or_init(|| {
            let made = (|| -> windows::core::Result<FastCopy> {
                let desc = D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY,
                    Priority: D3D12_COMMAND_QUEUE_PRIORITY_NORMAL.0,
                    Flags: D3D12_COMMAND_QUEUE_FLAG_NONE,
                    NodeMask: 0,
                };
                // SAFETY: plain D3D12 object creation on a live device.
                unsafe {
                    let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&desc)?;
                    let allocator: ID3D12CommandAllocator =
                        self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                    let list: ID3D12GraphicsCommandList =
                        self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                    list.Close()?;
                    let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                    let event = CreateEventW(None, false, false, None)?;
                    name(&queue, || "victory: fast copy readback queue".into());
                    Ok(FastCopy { queue, allocator, list, fence, event, seq: 0, readback: None })
                }
            })();
            match made {
                Ok(fc) => Mutex::new(Some(fc)),
                Err(e) => {
                    tracing::warn!(error = %e, "could not create fast copy readback queue");
                    Mutex::new(None)
                }
            }
        })
    }

    /// Reads `[offset, offset + dst.len())` from a GPU `buffer` synchronously on
    /// the independent `COPY` queue after waiting on the latest submitted direct
    /// fence. Never acquires `Host::submitted`, preventing VEH deadlocks.
    pub(crate) fn readback_buffer_now(&self, buffer: &ID3D12Resource, offset: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        let wait_fence = SUBMITTED_FENCE.load(Ordering::Acquire);
        let mut guard = self.fast_copy_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let Some(fc) = guard.as_mut() else {
            return false;
        };
        let need = (dst.len() as u64).next_multiple_of(64 << 10).max(256 << 10);
        if fc.readback.as_ref().is_none_or(|b| b.2 < need) {
            fc.readback = self.readback_buffer(need).map(|(b, p)| (b, p, need));
        }
        let Some((ref rb, rb_ptr, _)) = fc.readback else {
            return false;
        };
        // SAFETY: serialized under `FAST_COPY`; buffers are live and sized >= `dst.len()`.
        let ok = unsafe {
            (|| -> windows::core::Result<()> {
                if wait_fence > 0 && self.fence.GetCompletedValue() < wait_fence {
                    fc.queue.Wait(&self.fence, wait_fence)?;
                }
                fc.allocator.Reset()?;
                fc.list.Reset(&fc.allocator, None)?;
                fc.list.CopyBufferRegion(rb, 0, buffer, offset, dst.len() as u64);
                fc.list.Close()?;
                fc.queue.ExecuteCommandLists(&[Some(fc.list.cast()?)]);
                fc.seq += 1;
                fc.queue.Signal(&fc.fence, fc.seq)?;
                if fc.fence.GetCompletedValue() < fc.seq {
                    fc.fence.SetEventOnCompletion(fc.seq, fc.event)?;
                    WaitForSingleObject(fc.event, INFINITE);
                }
                std::ptr::copy_nonoverlapping(rb_ptr, dst.as_mut_ptr(), dst.len());
                Ok(())
            })()
        };
        if let Err(e) = ok {
            tracing::warn!(error = %e, offset, len = dst.len(), "fast copy readback failed");
            return false;
        }
        true
    }

    /// Reads multiple `piece_len`-byte slices at `offsets` from a GPU `buffer`
    /// in chunked single-fence `FastCopy` batches (used by Class 2 buffer
    /// circuit-breaker demotion so retiring an entire mixed arena takes one GPU
    /// wait instead of hundreds of per-block VEH drains).
    pub(crate) fn readback_buffer_batch_now(
        &self,
        buffer: &ID3D12Resource,
        offsets: &[u64],
        piece_len: usize,
    ) -> Option<Vec<u8>> {
        if offsets.is_empty() || piece_len == 0 {
            return Some(Vec::new());
        }
        const MAX_CHUNK_BYTES: usize = 8 << 20;
        let per_chunk = (MAX_CHUNK_BYTES / piece_len).max(1);
        let wait_fence = SUBMITTED_FENCE.load(Ordering::Acquire);
        let mut out = vec![0u8; offsets.len().checked_mul(piece_len)?];
        let mut guard = self.fast_copy_mutex().lock().unwrap_or_else(|e| e.into_inner());
        let fc = guard.as_mut()?;
        for (chunk_idx, chunk) in offsets.chunks(per_chunk).enumerate() {
            let chunk_bytes = chunk.len() * piece_len;
            let need = (chunk_bytes as u64).next_multiple_of(64 << 10).max(256 << 10);
            if fc.readback.as_ref().is_none_or(|b| b.2 < need) {
                fc.readback = self.readback_buffer(need).map(|(b, p)| (b, p, need));
            }
            let (ref rb, rb_ptr, _) = *fc.readback.as_ref()?;
            // SAFETY: serialized under `FAST_COPY`; `rb` is sized >= `chunk_bytes`.
            let ok = unsafe {
                (|| -> windows::core::Result<()> {
                    if chunk_idx == 0 && wait_fence > 0 && self.fence.GetCompletedValue() < wait_fence {
                        fc.queue.Wait(&self.fence, wait_fence)?;
                    }
                    fc.allocator.Reset()?;
                    fc.list.Reset(&fc.allocator, None)?;
                    for (i, &off) in chunk.iter().enumerate() {
                        fc.list.CopyBufferRegion(
                            rb,
                            (i * piece_len) as u64,
                            buffer,
                            off,
                            piece_len as u64,
                        );
                    }
                    fc.list.Close()?;
                    fc.queue.ExecuteCommandLists(&[Some(fc.list.cast()?)]);
                    fc.seq += 1;
                    fc.queue.Signal(&fc.fence, fc.seq)?;
                    if fc.fence.GetCompletedValue() < fc.seq {
                        fc.fence.SetEventOnCompletion(fc.seq, fc.event)?;
                        WaitForSingleObject(fc.event, INFINITE);
                    }
                    let dst_off = chunk_idx * per_chunk * piece_len;
                    std::ptr::copy_nonoverlapping(rb_ptr, out.as_mut_ptr().add(dst_off), chunk_bytes);
                    Ok(())
                })()
            };
            if let Err(e) = ok {
                tracing::warn!(error = %e, pieces = chunk.len(), "fast copy batch readback failed");
                return None;
            }
        }
        Some(out)
    }

    /// Class 3 priority fast-lane: copies a batch of tiny `(shadow, offset, len)`
    /// ranges on the independent `COPY` queue once `wait_fence` completes on the
    /// direct queue, then lands each changed dword into title RAM + shadow mirror.
    /// Returns `(items_processed, bytes_written_to_title)`.
    pub(crate) fn priority_readback_batch(
        &self,
        items: &[(std::sync::Arc<crate::shadow::Shadow>, usize, usize)],
        wait_fence: u64,
        fetched_after: u64,
    ) -> (usize, usize) {
        if items.is_empty() {
            return (0, 0);
        }
        let started = std::time::Instant::now();
        // Wait for the direct queue fence *before* acquiring `FAST_COPY` so
        // Class 2 on-demand VEH demotions never block behind a 30-100 ms frame
        // fence wait on the background Class 3 thread.
        if wait_fence > 0 && unsafe { self.fence.GetCompletedValue() } < wait_fence {
            thread_local! {
                static WAIT_EVENT: std::cell::Cell<isize> = const { std::cell::Cell::new(0) };
            }
            let event_raw = WAIT_EVENT.with(|cell| {
                let cur = cell.get();
                if cur != 0 {
                    cur
                } else {
                    // SAFETY: creating a thread-owned Win32 auto-reset event.
                    let h = unsafe { CreateEventW(None, false, false, None) }.map_or(0, |h| h.0 as isize);
                    cell.set(h);
                    h
                }
            });
            if event_raw != 0 {
                let ev = HANDLE(event_raw as *mut _);
                // SAFETY: valid D3D12 fence and thread-local Win32 event handle.
                unsafe {
                    if self.fence.GetCompletedValue() < wait_fence
                        && self.fence.SetEventOnCompletion(wait_fence, ev).is_ok()
                    {
                        WaitForSingleObject(ev, INFINITE);
                    }
                }
            }
        }
        let fence_wait_us = started.elapsed().as_micros() as u64;
        // Pack valid entries into 64-byte-aligned slots inside `FastCopy.readback`.
        let mut plan: Vec<(usize, usize, usize)> = Vec::with_capacity(items.len());
        let mut total = 0usize;
        for (i, (shadow, offset, len)) in items.iter().enumerate() {
            let slen = shadow.span().1 as usize;
            if *len == 0 || offset.saturating_add(*len) > slen {
                continue;
            }
            let slot = total;
            total = total.saturating_add(len.next_multiple_of(64));
            plan.push((i, slot, *len));
        }
        if plan.is_empty() {
            return (0, 0);
        }
        let dma_started = std::time::Instant::now();
        let mut copied = vec![0u8; total];
        let ok = {
            let mut guard = self.fast_copy_mutex().lock().unwrap_or_else(|e| e.into_inner());
            let Some(fc) = guard.as_mut() else {
                return (0, 0);
            };
            let need = (total as u64).next_multiple_of(64 << 10).max(256 << 10);
            if fc.readback.as_ref().is_none_or(|b| b.2 < need) {
                fc.readback = self.readback_buffer(need).map(|(b, p)| (b, p, need));
            }
            let Some((ref rb, rb_ptr, _)) = fc.readback else {
                return (0, 0);
            };
            // SAFETY: serialized under `FAST_COPY`; all source shadows are held alive
            // by `items` and bounds-checked above; `rb` is sized >= `total`.
            unsafe {
                (|| -> windows::core::Result<()> {
                    if wait_fence > 0 && self.fence.GetCompletedValue() < wait_fence {
                        fc.queue.Wait(&self.fence, wait_fence)?;
                    }
                    fc.allocator.Reset()?;
                    fc.list.Reset(&fc.allocator, None)?;
                    for &(idx, slot, len) in &plan {
                        let (ref shadow, offset, _) = items[idx];
                        fc.list.CopyBufferRegion(rb, slot as u64, &shadow.buffer, offset as u64, len as u64);
                    }
                    fc.list.Close()?;
                    fc.queue.ExecuteCommandLists(&[Some(fc.list.cast()?)]);
                    fc.seq += 1;
                    fc.queue.Signal(&fc.fence, fc.seq)?;
                    if fc.fence.GetCompletedValue() < fc.seq {
                        fc.fence.SetEventOnCompletion(fc.seq, fc.event)?;
                        WaitForSingleObject(fc.event, INFINITE);
                    }
                    std::ptr::copy_nonoverlapping(rb_ptr, copied.as_mut_ptr(), total);
                    Ok(())
                })()
            }
        };
        let dma_us = dma_started.elapsed().as_micros() as u64;
        if let Err(e) = ok {
            tracing::warn!(error = %e, items = plan.len(), "Class 3 priority readback batch failed");
            return (0, 0);
        }
        let mut bytes_written = 0usize;
        for &(idx, slot, len) in &plan {
            let (ref shadow, offset, _) = items[idx];
            bytes_written += shadow.land_priority(offset, &copied[slot..slot + len], fetched_after);
        }
        PRIORITY_RB_STATS[0].fetch_add(1, Ordering::Relaxed);
        PRIORITY_RB_STATS[1].fetch_add(plan.len() as u64, Ordering::Relaxed);
        PRIORITY_RB_STATS[2].fetch_add(bytes_written as u64, Ordering::Relaxed);
        PRIORITY_RB_STATS[3].fetch_add(fence_wait_us, Ordering::Relaxed);
        PRIORITY_RB_STATS[4].fetch_add(dma_us, Ordering::Relaxed);
        (plan.len(), bytes_written)
    }

    fn readback_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(256),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: plain readback buffer creation + persistent CPU mapping.
        unsafe {
            self.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut buffer)
                .ok()?;
            let buffer = buffer?;
            buffer.Map(0, None, Some(&mut ptr)).ok()?;
            name(&buffer, || "victory: fast copy readback buffer".into());
            Some((buffer, ptr.cast::<u8>()))
        }
    }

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
    fn sample_video_memory(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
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

    fn query_video_memory_groups(&self) -> [Option<DXGI_QUERY_VIDEO_MEMORY_INFO>; 2] {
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

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    #[track_caller]
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (one made ahead, if it is of that size and one is in store: `crate::ahead`)
        if size == crate::ahead::SIZE
            && let Some(made) = crate::ahead::shared()
        {
            return Some(made);
        }
        self.shared_buffer_now(size)
    }

    /// [`Host::shared_buffer`], made now.
    #[track_caller]
    pub(crate) fn shared_buffer_now(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let caller = std::panic::Location::caller();
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    resident_from(&self.device, b, "shared buffer", Some(size), caller)?;
                    mapped_from(&self.device, "shared buffer", Some(size), caller)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::book::made(b, || "a shared buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS16,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.GPUUploadHeapSupported.as_bool();
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    #[track_caller]
    pub(crate) fn mapped_card_buffer(&self, size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
        let caller = std::panic::Location::caller();
        if !self.mapped_card_memory() {
            return None;
        }
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    resident_from(&self.device, b, "mapped card buffer", Some(size), caller)?;
                    mapped_from(&self.device, "mapped card buffer", Some(size), caller)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    #[track_caller]
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let caller = std::panic::Location::caller();
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                not_resident(),
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        #[cfg(feature = "diagnostics")]
        if let Some(b) = &buffer {
            crate::book::made(b, || "an unordered access buffer".into());
        }
        let made = made.and_then(|()| buffer.as_ref().map_or(Ok(()), |b| resident_from(&self.device, b, "card buffer", Some(size), caller))).and_then(|()| mapped_from(&self.device, "card buffer", Some(size), caller));
        match made {
            Ok(()) => buffer,
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
/// For a list that stopped at command `done`: what the indirect executions
/// there ran, from the one before it to the next barrier (four at most), and
/// what the heap slots their user data names hold now.
#[cfg(feature = "diagnostics")]
fn indirects_around(history: &[D3D12_AUTO_BREADCRUMB_OP], done: usize, all: &indirects::Shared) -> String {
    let indirect = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
    let all = all.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let mut shown = 0;
    let mesh = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH;
    for (at, op) in history.iter().enumerate().skip(done.saturating_sub(1)) {
        if shown == 4 || (at > done && *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER) {
            break;
        }
        if !indirect(op) && !mesh(op) {
            continue;
        }
        shown += 1;
        let direct = mesh(op);
        let nth = if direct { indirects::before(history, at, mesh) } else { indirects::before(history, at, indirect) };
        let Some((what, words)) = all.nth(nth, direct) else {
            continue;
        };
        text.push_str(&format!("; command {at} ran {what}"));
        for (word, slot, what) in crate::descriptor::host::describe_slots(words) {
            text.push_str(&format!(", word {word} slot {slot}: {what}"));
        }
    }
    text
}

fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Every translated shader indexes the descriptor heaps directly (Shader
/// Model 6.6).
fn require_direct_heaps(device: &ID3D12Device) {
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    // SAFETY: the feature query writes the structure of the given size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
    };
    let model_ok = asked.is_ok() && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
    let root_ok = root_with_direct_heaps(device);
    if model_ok && root_ok {
        return;
    }
    let text = format!(
        "Error: this PC's Direct3D 12 cannot run the translated shaders: they need Shader Model 6.6 with directly indexed descriptor heaps (highest shader model here {:#x}; such a root signature was {}). Windows 10's built-in Direct3D 12 does not have it, Windows 11 does; a current graphics driver is needed too.",
        model.HighestShaderModel.0,
        if root_ok { "made" } else { "refused" }
    );
    tracing::error!("{text}");
    println!("{text}");
    std::process::exit(3);
}

fn root_with_direct_heaps(device: &ID3D12Device) -> bool {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            },
        },
    };
    // SAFETY: the description lives through the calls; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        if D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).is_err() {
            return false;
        }
        let Some(blob) = blob else { return false };
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature::<ID3D12RootSignature>(0, bytes).is_ok()
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let display = borderless().then(primary_display).flatten();
        let place = window_place(width, height, display)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("VIctory"),
            place.style | WS_VISIBLE,
            place.x,
            place.y,
            place.width,
            place.height,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

/// `VICTORY_BORDERLESS=1`: the window covers the primary display with no border or title bar
/// (windowed borderless, not exclusive full screen: the swap chain stretches the picture to it,
/// the title's render size is unchanged, alt-tab and other windows work as before).
fn borderless() -> bool {
    std::env::var("VICTORY_BORDERLESS").is_ok_and(|v| v.trim() == "1")
}

/// The primary display's rectangle on the desktop; `None` when it cannot be asked.
fn primary_display() -> Option<RECT> {
    use windows::Win32::Foundation::POINT;
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromPoint,
    };
    let mut info = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: the primary display's handle, and a MONITORINFO of the size it declares.
    let asked = unsafe {
        let monitor = MonitorFromPoint(POINT { x: 0, y: 0 }, MONITOR_DEFAULTTOPRIMARY);
        GetMonitorInfoW(monitor, &mut info).as_bool()
    };
    asked.then_some(info.rcMonitor)
}

/// Where the window goes and how it looks.
#[derive(Debug, PartialEq, Eq)]
struct WindowPlace {
    style: WINDOW_STYLE,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
}

/// A bordered window whose client area is `width` x `height` where the system puts it, or with a
/// display given, a borderless window that covers exactly that display.
fn window_place(
    width: u32,
    height: u32,
    display: Option<RECT>,
) -> windows::core::Result<WindowPlace> {
    if let Some(d) = display {
        return Ok(WindowPlace {
            style: WS_POPUP,
            x: d.left,
            y: d.top,
            width: d.right - d.left,
            height: d.bottom - d.top,
        });
    }
    let mut rect = RECT {
        left: 0,
        top: 0,
        right: width as i32,
        bottom: height as i32,
    };
    // SAFETY: adjusts a rectangle we own.
    unsafe { AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)? };
    Ok(WindowPlace {
        style: WS_OVERLAPPEDWINDOW,
        x: CW_USEDEFAULT,
        y: CW_USEDEFAULT,
        width: rect.right - rect.left,
        height: rect.bottom - rect.top,
    })
}

#[cfg(test)]
mod window_place_tests {
    use super::*;

    #[test]
    fn a_display_given_makes_a_borderless_window_that_covers_it() {
        // A secondary display left of the primary one: negative desktop coordinates.
        let display = RECT {
            left: -2560,
            top: 0,
            right: 0,
            bottom: 1440,
        };
        let place = window_place(3840, 2160, Some(display)).unwrap();
        assert_eq!(
            place,
            WindowPlace {
                style: WS_POPUP,
                x: -2560,
                y: 0,
                width: 2560,
                height: 1440,
            }
        );
    }

    #[test]
    fn without_a_display_the_window_is_bordered_around_the_client_size() {
        let place = window_place(1920, 1080, None).unwrap();
        assert_eq!(place.style, WS_OVERLAPPEDWINDOW);
        assert_eq!((place.x, place.y), (CW_USEDEFAULT, CW_USEDEFAULT));
        // The border and title bar are added around the client area.
        assert!(place.width > 1920 && place.height > 1080);
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod spare {
    use super::Spare;

    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }

    #[test]
    fn a_trim_frees_only_what_was_never_asked_for_since_the_last() {
        let mut spare: Spare<u32> = Spare::new();
        for (thing, size) in [(1, 4), (2, 4), (3, 4)] {
            assert_eq!(spare.give(thing, size, 100), None);
        }
        assert!(spare.trim().is_empty());
        assert_eq!(spare.bytes, 12);
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.give(3, 4, 100), None);
        let gone = spare.trim();
        assert_eq!(gone.iter().map(|g| g.1).sum::<u64>(), 8);
        assert_eq!(gone.iter().map(|g| g.0).collect::<Vec<_>>(), vec![1, 2], "the oldest go");
        assert_eq!(spare.bytes, 4);
        assert_eq!(spare.take(4), Some(3));
    }

    #[test]
    fn pressure_trim_keeps_the_working_set_and_the_floor() {
        let mut spare = Spare::new();
        for thing in 1..=4 {
            assert_eq!(spare.give(thing, 4, 16), None);
        }
        assert!(spare.trim_idle_above(8).is_empty());
        for thing in [4, 3, 2] {
            assert_eq!(spare.take(4), Some(thing));
        }
        for thing in [2, 3, 4] {
            assert_eq!(spare.give(thing, 4, 16), None);
        }
        assert_eq!(spare.trim_idle_above(8), vec![(1, 4)]);
        assert_eq!(spare.trim_idle_above(8), vec![(2, 4)]);
        assert!(spare.trim_idle_above(8).is_empty());
    }
}

#[cfg(test)]
mod refresh_tests {
    use super::Batch;
    use crate::shadow::Shadow;
    use std::sync::Arc;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_RESERVE, MapViewOfFile, PAGE_READWRITE,
        VirtualAlloc,
    };

    const PAGE: usize = 64 << 10;
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// Title memory for the tests (never given back: copies of it stay in
    /// the guards): write-watched, or a view of a section.
    fn title(len: usize, view: bool) -> usize {
        // SAFETY: plain allocations.
        let at = unsafe {
            if view {
                let section =
                    CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, len as u32, std::ptr::null());
                let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize;
                // As the runtime tells of it.
                crate::title_memory_section(section as usize, len as u64, true);
                crate::title_memory_remapped(at, len);
                crate::title_memory_view(at, len, section as usize, 0);
                at
            } else {
                VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) as usize
            }
        };
        assert_ne!(at, 0);
        at
    }

    /// Title memory of `blocks` pages in a placeholder, one view to a page,
    /// and every fourth page not there: as a title that streams has it.
    fn with_holes(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS,
            VirtualAlloc2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a placeholder and a section of our own.
        unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(at, 0);
            let len = blocks * PAGE;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, (len >> 32) as u32, len as u32, std::ptr::null());
            for block in (0..blocks).filter(|b| b % 4 != 3) {
                let to = at + block * PAGE;
                VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    to as *const _,
                    (block * PAGE) as u64,
                    PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, to);
                crate::title_memory_remapped(to, PAGE);
            }
            at
        }
    }

    fn memory(len: usize) -> *mut u8 {
        // SAFETY: a plain allocation.
        unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast() }
    }

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    /// Prepares as a submission does: one asking for all the ranges, the
    /// refreshes in several flushes, the asking's end.
    fn submission(ranges: &[(Arc<Shadow>, usize, usize)], flushes: usize) {
        // One at a time, as submissions are.
        let _one = crate::watch::lock_standing_asking();
        let asked: Vec<(usize, usize)> = ranges.iter().filter(|r| !r.0.unwatched()).map(|r| (r.1, r.1 + r.2)).collect();
        crate::watch::ask_once(&asked);
        let mut batch = Batch::default();
        for part in ranges.chunks(ranges.len().div_ceil(flushes).max(1)) {
            for (shadow, at, len) in part {
                batch.add(shadow, *at, *len);
            }
            batch.flush();
        }
        crate::watch::ask_once_end();
    }

    fn refresh_fast_test_copy(start: usize, len: usize) -> (Arc<Shadow>, *mut u8) {
        let data = memory(len);
        assert!(!data.is_null());
        (Shadow::unbacked(start as u64, data, len as u64, false), data)
    }

    fn refresh_fast_test_write(at: usize, value: u8) {
        // SAFETY: each caller writes its own allocated title bytes on this thread.
        unsafe { (at as *mut u8).write_volatile(value) };
    }

    fn refresh_fast_test_byte(at: *const u8) -> u8 {
        // SAFETY: a byte in the test's copy, read after its refresh has joined.
        unsafe { at.read_volatile() }
    }

    fn refresh_fast_test_skips() -> usize {
        usize::from(super::fast::refresh_shortcuts() && crate::watch::light() && crate::watch::once())
    }

    #[test]
    fn submit_refresh_fast_rechecks_after_clean_within_and_across_submissions() {
        let _one = crate::watch::lock_standing_asking();
        let start = title(PAGE, false);
        let (shadow, data) = refresh_fast_test_copy(start, PAGE);
        let span = (shadow.clone(), start, start + PAGE);
        let ranges = [(start, start + PAGE)];
        let mut batch = Batch::default();
        refresh_fast_test_write(start, 11);
        crate::watch::ask_once(&ranges);
        assert_eq!(super::fast::prefilter(&mut vec![span.clone()]), 0);
        batch.refresh_spans(vec![span.clone()], Vec::new(), crate::timeline::span("test front refresh"));
        batch.join_front();
        assert_eq!(refresh_fast_test_byte(data), 11);
        assert_eq!(super::fast::prefilter(&mut vec![span.clone()]), refresh_fast_test_skips());
        assert!(!batch.ahead.is_empty());

        // A submission step may write after a clean check. It invalidates
        // the batch's plan and reports the new write to the standing journal.
        batch.title_written_range(start, 1);
        assert!(batch.ahead.is_empty());
        refresh_fast_test_write(start, 22);
        crate::watch::wrote(start, 1);
        assert_eq!(super::fast::prefilter(&mut vec![span.clone()]), 0);
        batch.add(&shadow, start, PAGE);
        batch.flush();
        assert_eq!(refresh_fast_test_byte(data), 22);
        crate::watch::ask_once_end();

        // A title store between submissions need not call `watch::wrote`.
        refresh_fast_test_write(start, 33);
        crate::watch::ask_once(&ranges);
        assert_eq!(super::fast::prefilter(&mut vec![span]), 0);
        batch.add(&shadow, start, PAGE);
        batch.flush();
        crate::watch::ask_once_end();
        assert_eq!(refresh_fast_test_byte(data), 33);
    }

    #[test]
    fn submit_refresh_fast_partial_repeat_keeps_uncovered_overlap_dirty() {
        let _one = crate::watch::lock_standing_asking();
        let start = title(PAGE, false);
        let (shadow, data) = refresh_fast_test_copy(start, PAGE);
        let left = (shadow.clone(), start + 100, start + 300);
        let overlap = (shadow.clone(), start + 240, start + 420);
        let named = crate::shadow::named::Mode::On;
        let ranges = [(start, start + PAGE)];
        refresh_fast_test_write(start + 150, 1);
        refresh_fast_test_write(start + 400, 2);
        crate::watch::ask_once(&ranges);
        shadow.update_as(left.1, left.2 - left.1, named);
        assert_eq!(super::fast::prefilter(&mut vec![left.clone()]), refresh_fast_test_skips());
        assert_eq!(super::fast::prefilter(&mut vec![overlap.clone()]), 0);
        assert_eq!(refresh_fast_test_byte(data.wrapping_add(150)), 1);
        assert_eq!(refresh_fast_test_byte(data.wrapping_add(400)), 0);
        shadow.update_as(overlap.1, overlap.2 - overlap.1, named);
        assert_eq!(refresh_fast_test_byte(data.wrapping_add(400)), 2);
        crate::watch::ask_once_end();

        // Two stores in different 4 KiB parts of the same watch page. A
        // partial refresh must leave the second store for its overlapping span.
        let right = (shadow.clone(), start + 200, start + 9000);
        refresh_fast_test_write(start + 250, 3);
        refresh_fast_test_write(start + 8192, 4);
        crate::watch::ask_once(&ranges);
        assert_eq!(super::fast::prefilter(&mut vec![left.clone()]), 0);
        shadow.update_as(left.1, left.2 - left.1, named);
        assert_eq!(super::fast::prefilter(&mut vec![right.clone()]), 0);
        shadow.update_as(right.1, right.2 - right.1, named);
        crate::watch::ask_once_end();
        assert_eq!(refresh_fast_test_byte(data.wrapping_add(250)), 3);
        assert_eq!(refresh_fast_test_byte(data.wrapping_add(8192)), 4);
    }

    #[test]
    fn submit_refresh_fast_floor_is_per_copy_and_invalidated_with_copy_notes() {
        let _one = crate::watch::lock_standing_asking();
        let start = title(3 * PAGE, false);
        let (primed, _) = refresh_fast_test_copy(start, PAGE);
        let (overlap, overlap_data) = refresh_fast_test_copy(start, PAGE);
        let (other, _) = refresh_fast_test_copy(start + PAGE, PAGE);
        let (uncopied, _) = refresh_fast_test_copy(start + 2 * PAGE, PAGE);
        let full = |shadow: &Arc<Shadow>, from| (shadow.clone(), from, from + PAGE);
        refresh_fast_test_write(start, 7);
        crate::watch::ask_once(&[(start, start + 3 * PAGE)]);
        primed.update(start, PAGE);
        other.update(start + PAGE, PAGE);
        let mut spans = vec![
            full(&primed, start),
            full(&overlap, start),
            full(&other, start + PAGE),
            full(&uncopied, start + 2 * PAGE),
        ];
        let skipped = refresh_fast_test_skips();
        assert_eq!(super::fast::prefilter(&mut spans), skipped * 2);
        if skipped > 0 {
            assert!(Arc::ptr_eq(&spans[0].0, &overlap));
            assert!(Arc::ptr_eq(&spans[1].0, &uncopied));
        }
        overlap.update(start, PAGE);
        assert_eq!(refresh_fast_test_byte(overlap_data), 7);

        primed.invalidate_copied_piece(0);
        assert_eq!(super::fast::prefilter(&mut vec![full(&primed, start)]), 0);
        crate::watch::ask_once_end();
    }

    /// Whatever is written where, by the title or by us, and whichever
    /// copies (of both kinds of memory, over one another, none on a page
    /// line) are refreshed in which ranges: a refreshed range holds what
    /// title memory holds.
    #[test]
    fn refreshed_ranges_hold_title_memory() {
        // SAFETY (all blocks): title memory and copies of the test's own,
        // written by this thread and, in `Batch::flush`, by the threads that
        // refresh, which are done when it returns.
        let mut random = Random(0x1234_5678_9ABC_DEF1);
        const LEN: usize = 24 * PAGE;
        let regions = [title(LEN, false), title(LEN, true)];
        let mut copies = Vec::new();
        for &region in &regions {
            for (from, to) in [(0, LEN), (100, LEN - 5000), (3 * PAGE + 777, 9 * PAGE + 10), (8 * PAGE, 8 * PAGE + 300), (PAGE, 20 * PAGE)] {
                let data = memory(to - from);
                copies.push((Shadow::unbacked((region + from) as u64, data, (to - from) as u64, false), data));
            }
        }
        let byte = |at: usize| unsafe { (at as *const u8).read_volatile() };
        for round in 0..600 {
            for _ in 0..random.below(4) {
                let at = regions[random.below(2)] + random.below(LEN - 64);
                let n = 1 + random.below(60);
                if random.below(3) == 0 {
                    // What shaders wrote.
                    let was: Vec<u8> = (0..n).map(|i| byte(at + i)).collect();
                    let now: Vec<u8> = was.iter().map(|b| if random.below(2) == 0 { *b } else { random.below(256) as u8 }).collect();
                    Shadow::put(at, &was, &now);
                    assert!(now.iter().enumerate().all(|(i, &b)| byte(at + i) == b), "not put");
                    continue;
                }
                for i in 0..n {
                    unsafe { ((at + i) as *mut u8).write_volatile(random.below(256) as u8) };
                }
            }
            let mut ranges = Vec::new();
            for (shadow, _) in &copies {
                if random.below(3) == 0 {
                    continue;
                }
                let (start, len) = shadow.span();
                let (start, len) = (start as usize, len as usize);
                // Often the range of the time before, as a list's is.
                let from = if random.below(2) == 0 { 0 } else { random.below(len) };
                let n = if random.below(2) == 0 { len - from } else { 1 + random.below(len - from) };
                ranges.push((shadow.clone(), start + from, n));
            }
            if ranges.is_empty() {
                continue;
            }
            let flushes = 1 + random.below(3);
            submission(&ranges, flushes);
            for (shadow, at, n) in &ranges {
                let data = copies.iter().find(|c| Arc::ptr_eq(&c.0, shadow)).unwrap().1;
                let start = shadow.span().0 as usize;
                let same = unsafe {
                    std::slice::from_raw_parts(*at as *const u8, *n) == std::slice::from_raw_parts(data.add(at - start), *n)
                };
                assert!(same, "round {round}: {at:#x}+{n:#x} of a copy at {start:#x}; first byte {}", byte(*at));
            }
        }
    }

    /// A copy in the card's memory, with the card's side and the sends to it
    /// played by the test.
    struct Carded {
        shadow: Arc<Shadow>,
        data: usize,
        start: usize,
        len: usize,
        /// The last send, the last send every fetch to come is behind, and
        /// the card's bytes: the queue's order is the order it is locked in.
        card: std::sync::Mutex<(u64, u64, Vec<u8>)>,
        /// Whether a flight that writes it has not landed.
        flying: std::sync::atomic::AtomicBool,
        /// The dword of each eight its shaders write.
        class: usize,
    }

    impl Carded {
        fn new(start: usize, len: usize, class: usize) -> Carded {
            let data = memory(len);
            Carded {
                shadow: Shadow::unbacked(start as u64, data, len as u64, true),
                data: data as usize,
                start,
                len,
                card: std::sync::Mutex::new((0, 0, vec![0; len])),
                flying: std::sync::atomic::AtomicBool::new(false),
                class,
            }
        }

        /// What changed on the CPU's side goes up.
        fn send(&self) {
            let mut card = self.card.lock().unwrap();
            card.0 += 1;
            let (number, merged) = (card.0, card.1);
            for (a, b) in self.shadow.send_up(number, merged) {
                // SAFETY: the copy's bytes; nothing writes those that are to
                // go up.
                unsafe { std::ptr::copy_nonoverlapping((self.data + a) as *const u8, card.2[a..b].as_mut_ptr(), b - a) };
            }
        }
    }

    /// Everything at once: the title writes its memory on two threads, the
    /// submitting thread puts its bytes in under shader writes
    /// (`Shadow::merge_under_writes`), refreshes copies that overlap (two in
    /// the card's memory, one not), sends up what changed and declares what
    /// the next flight's shaders write, and what flights wrote is landed
    /// meanwhile (`crate::land`, beside the guards). When all of it stands
    /// still and the copies are refreshed once more, each of them, and the
    /// card's side of those that have one, hold what title memory holds, and
    /// title memory what was written last.
    ///
    /// Into the first copy shaders write besides through a view nobody
    /// declared, words the title does not write: nothing that goes up ever
    /// puts an older value over those.
    ///
    /// (It fails in the first rounds if `landed_beside` notes nothing, or
    /// only takes the block out of the guards' clean ones and leaves its bit,
    /// or if a fault leaves the bit; in some thousand rounds,
    /// `VICTORY_TEST_ROUNDS`, if what is landed is noted before it is in.)
    #[test]
    fn landings_title_writes_and_light_refreshes_at_once() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        assert!(crate::safecopy::on());
        const LEN: usize = 24 * PAGE;
        let rounds: usize = std::env::var("VICTORY_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
        let region = title(LEN, true);
        let dword = |at: usize| unsafe { &*((region + at) as *const AtomicU32) };
        let carded = [Carded::new(region, LEN, 3), Carded::new(region + 4 * PAGE + 1000, LEN - 6 * PAGE - 4, 5)];
        let plain = {
            let (start, len) = (region + 700, LEN - 9000);
            let data = memory(len);
            (Shadow::unbacked(start as u64, data, len as u64, false), start, len, data as usize)
        };
        // What was last written so, by offset.
        let mut undeclared = std::collections::HashMap::new();
        let exact = std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0");
        let stop = AtomicBool::new(false);
        // Also when an assertion fails on one of the threads.
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        // Held shared by who writes title memory, alone while it is looked at.
        let still = std::sync::RwLock::new(());
        let (fly, flights) = std::sync::mpsc::channel::<(usize, Vec<(usize, usize)>, u32)>();
        std::thread::scope(|s| {
            for t in 0..2usize {
                let (stop, still) = (&stop, &still);
                s.spawn(move || {
                    let mut random = Random(0x7777_1234_0000_0001 + t as u64 * 0x1111);
                    let mut value = 0u32;
                    while !stop.load(Ordering::Relaxed) {
                        {
                            let _moving = still.read().unwrap();
                            for _ in 0..3 {
                                value += 1;
                                // Of each eight dwords, one a thread.
                                let at = random.below(LEN / 32) * 32 + 4 * (1 + t);
                                dword(at).store(value, Ordering::Relaxed);
                            }
                        }
                        std::thread::sleep(std::time::Duration::from_micros(20));
                    }
                });
            }
            // Lands flights.
            {
                let (carded, stop) = (&carded, &stop);
                s.spawn(move || {
                    let _stop = Stop(stop);
                    while let Ok((which, ranges, value)) = flights.recv() {
                        let c = &carded[which];
                        // Fetched: the card's bytes, behind every send so far.
                        let (after, now) = {
                            let card = c.card.lock().unwrap();
                            (card.0, card.2.clone())
                        };
                        // By piece: 64 KiB of title memory.
                        let mut pieces = Vec::new();
                        for &(from, to) in &ranges {
                            let mut at = from;
                            while at < to {
                                let next = ((c.start + at) / PAGE * PAGE + PAGE - c.start).min(to);
                                pieces.push((at, next, now.as_ptr() as usize + at));
                                at = next;
                            }
                        }
                        let parts: Vec<_> = pieces.chunks(3).collect();
                        crate::land::each(parts.len(), &|i| {
                            let mut notes = crate::land::Notes::default();
                            // SAFETY: the bytes of `now`; each piece once.
                            unsafe { c.shadow.land_card(parts[i], after, &mut notes) };
                            notes.flush();
                        });
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                // (The next fetch may have brought more.)
                                assert!(dword(c.start - region + at).load(Ordering::Relaxed) >= value, "not landed");
                            }
                        }
                        let done: Vec<_> = ranges.iter().map(|&(a, b)| (c.start + a, c.start + b)).collect();
                        c.shadow.copy_back_done(&done);
                        c.card.lock().unwrap().1 = after;
                        c.flying.store(false, Ordering::Release);
                    }
                });
            }
            let _stop = Stop(&stop);
            let mut random = Random(0xABCD_EF01_2345_6789);
            let check = |round: usize, random: &mut Random, quiet: bool| {
                for c in &carded {
                    if c.shadow.writes_pending() {
                        let mut runs = usize::MAX;
                        assert!(!c.shadow.merge_under_writes(c.start, c.len, &mut runs), "round {round}");
                    }
                }
                let mut ranges = Vec::new();
                for (shadow, start, len) in
                    carded.iter().map(|c| (&c.shadow, c.start, c.len)).chain([(&plain.0, plain.1, plain.2)])
                {
                    // All of it, or a part; often the same part.
                    let (from, n) = match random.below(3) {
                        _ if quiet => (0, len),
                        0 => (0, len),
                        1 => (len / 3 / 4 * 4, len / 2 / 4 * 4),
                        _ => {
                            let from = random.below(len / 4) * 4;
                            (from, (4 + random.below((len - from) / 4) * 4).min(len - from))
                        }
                    };
                    ranges.push((shadow.clone(), start + from, n));
                }
                submission(&ranges, 1 + random.below(3));
                carded.iter().for_each(Carded::send);
            };
            let mut value = 1u32;
            for round in 0..rounds {
                check(round, &mut random, false);
                if exact {
                    let c = &carded[0];
                    let mut card = c.card.lock().unwrap();
                    for _ in 0..40 {
                        value += 1;
                        let at = random.below(LEN / 32) * 32 + 4 * 6;
                        card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                        undeclared.insert(at, value);
                    }
                }
                // The flight of this submission: its shaders' writes.
                for (which, c) in carded.iter().enumerate() {
                    if c.flying.swap(true, Ordering::Acquire) {
                        continue;
                    }
                    value += 1;
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    let first = random.below(6) * PAGE / 2;
                    for k in 0..2 {
                        let from = first + k * 9 * PAGE + 4 * random.below(9000);
                        let to = (from + 4 * (1 + random.below(7 * PAGE / 4))).min(c.len);
                        if from < to {
                            ranges.push((from, to));
                        }
                    }
                    for &(from, to) in &ranges {
                        c.shadow.writing(c.start + from, to - from);
                    }
                    {
                        let mut card = c.card.lock().unwrap();
                        for &(from, to) in &ranges {
                            for at in (from..to).filter(|at| (c.start - region + at) % 32 == 4 * c.class) {
                                card.2[at..at + 4].copy_from_slice(&value.to_le_bytes());
                            }
                        }
                    }
                    fly.send((which, ranges, value)).unwrap();
                }
                if round % 20 != 19 {
                    continue;
                }
                // Still: no flight in the air, no title write.
                let _still = still.write().unwrap();
                while carded.iter().any(|c| c.flying.load(Ordering::Acquire)) {
                    assert!(!stop.load(Ordering::Relaxed), "the landing thread failed");
                    std::thread::yield_now();
                }
                check(round, &mut random, true);
                // SAFETY: the test's own memory, written by nobody now.
                let bytes = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(at as *const u8, len) };
                let first = |a: &[u8], b: &[u8]| a.iter().zip(b).position(|(x, y)| x != y);
                for c in &carded {
                    let (held, there) = (bytes(c.data, c.len), bytes(c.start, c.len));
                    assert_eq!(first(held, there), None, "round {round}: a card copy's CPU side (class {})", c.class);
                    let card = c.card.lock().unwrap();
                    let mut side = card.2.clone();
                    if c.class == carded[0].class {
                        // (They may have been landed meanwhile, by a flight
                        // that declared their range, and may not.)
                        for (&at, &value) in &undeclared {
                            let on_card = u32::from_le_bytes(side[at..at + 4].try_into().unwrap());
                            assert_eq!(on_card, value, "round {round}: an older value at {at:#x}");
                            side[at..at + 4].copy_from_slice(&there[at..at + 4]);
                        }
                    }
                    assert_eq!(first(&side, there), None, "round {round}: a card copy's card side (class {})", c.class);
                }
                assert_eq!(first(bytes(plain.3, plain.2), bytes(plain.1, plain.2)), None, "round {round}: the other copy");
            }
            drop(fly);
        });
    }

    /// The title's bytes put in under shader writes, for a copy of 174 MB
    /// whose shader writes were declared as 40 ranges that overlap, with 12
    /// pages written since. Run with `--ignored --nocapture`, and with
    /// `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn bytes_under_overlapping_ranges() {
        const BIG: usize = 174 << 20;
        let big = title(BIG, true);
        // SAFETY (both): the test's own memory.
        unsafe { std::ptr::write_bytes(big as *mut u8, 1, BIG) };
        let copy = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        copy.update(big, BIG);
        copy.take_dirty();
        for i in 0..40 {
            copy.writing(big + i * 5920, BIG - i * 5920);
        }
        let mut best = f64::MAX;
        for round in 0..30 {
            for i in 0..12 {
                unsafe { ((big + (i * 211 + round) % 2700 * PAGE + 64) as *mut u8).write_volatile(round as u8) };
            }
            let started = std::time::Instant::now();
            let mut runs = usize::MAX;
            assert!(!copy.merge_under_writes(big, BIG, &mut runs));
            best = best.min(started.elapsed().as_secs_f64() * 1e3);
            copy.take_dirty();
        }
        println!("VICTORY_LIGHT_REFRESH {}: best {best:.3} ms", crate::watch::light());
    }

    /// A range nothing wrote is known to be as it was, at its ends too, and
    /// is so no more once something wrote it.
    #[test]
    fn unchanged_ranges_are_known() {
        for view in [false, true] {
            let region = title(8 * PAGE, view);
            // (A page read for the first time counts as written.)
            // SAFETY: the test's own memory.
            unsafe { std::ptr::write_bytes(region as *mut u8, 1, 8 * PAGE) };
            let data = memory(8 * PAGE);
            let copy = Shadow::unbacked(region as u64, data, (8 * PAGE) as u64, false);
            // Ends in the middle of pages.
            let (at, len) = (region + 500, 5 * PAGE);
            let look = |expected: bool, what: &str| {
                let _one = crate::watch::lock_standing_asking();
                // The submission's one asking, which takes two ranges. (Again
                // if a submission of another test ended it.)
                let mut known = false;
                for _ in 0..100 {
                    crate::watch::ask_once(&[(at, at + len), (region + 7 * PAGE, region + 8 * PAGE)]);
                    known = copy.nothing_new(at, len);
                    if known || !expected {
                        break;
                    }
                }
                assert_eq!(known, expected, "view {view}: {what}");
                let copied = copy.update(at, len);
                crate::watch::ask_once_end();
                copied
            };
            assert_eq!(look(false, "never taken"), len);
            assert_eq!(look(true, "taken"), 0);
            assert_eq!(look(true, "taken"), 0);
            // SAFETY: the test's own memory.
            unsafe { ((region + 600) as *mut u8).write_volatile(1) };
            // (The kernel names the 4 KiB, the guards only the block.)
            assert_eq!(look(false, "written at its end"), if view { PAGE } else { 4096 } - 500);
            assert_eq!(look(true, "taken again"), 0);
            // Outside the range, on its last page.
            // SAFETY: as above.
            unsafe { ((region + 5 * PAGE + 600) as *mut u8).write_volatile(1) };
            assert_eq!(look(false, "written on its last page"), 500);
            // A longer range was never taken whole.
            assert!(!copy.nothing_new(region, 6 * PAGE));
        }
    }

    /// Of a copy in the card's memory only the dwords title memory changed go
    /// up, and none beside them, not even between two in 64 bytes; a page
    /// never taken goes up whole.
    #[test]
    fn only_what_differs_goes_up() {
        let region = title(4 * PAGE, true);
        let data = memory(4 * PAGE);
        let copy = Shadow::unbacked(region as u64, data, (4 * PAGE) as u64, true);
        copy.update(region, 4 * PAGE);
        assert_eq!(copy.take_dirty(), [(0, 4 * PAGE)], "all of it, though zeros are no change");
        // What the relay does: shader writes into title memory, and into the
        // CPU's side.
        crate::watch::landing(region + PAGE + 640, 64);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes((region + PAGE + 640) as *mut u8, 7, 64);
            std::ptr::write_bytes(data.add(PAGE + 640), 7, 64);
        }
        copy.update(region, 4 * PAGE);
        let again = copy.take_dirty();
        // SAFETY: as above.
        unsafe {
            ((region + 2 * PAGE + 129) as *mut u8).write_volatile(9);
            ((region + 2 * PAGE + 136) as *mut u32).write_volatile(9);
            ((region + 2 * PAGE + 140) as *mut u32).write_volatile(9);
            // The value that was there.
            ((region + 2 * PAGE + 132) as *mut u32).write_volatile(0);
        }
        copy.update(region, 4 * PAGE);
        let written = copy.take_dirty();
        if std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0") {
            assert_eq!(again, []);
            assert_eq!(written, [(2 * PAGE + 128, 2 * PAGE + 132), (2 * PAGE + 136, 2 * PAGE + 144)]);
        } else {
            assert_eq!(again, [(PAGE, 2 * PAGE)]);
            assert_eq!(written, [(2 * PAGE, 3 * PAGE)]);
        }
        // SAFETY: as above.
        assert_eq!(unsafe { data.add(2 * PAGE + 129).read() }, 9);
    }

    /// The refreshes of a frame as run record-1 had them: 30 submissions, the
    /// first with a copy for each of 4,400 ranges, the others with 60 and a
    /// big copy that 55 landed pieces and 9 title writes opened, while a
    /// thread lands what shaders wrote. Run with `--ignored --nocapture`,
    /// and with `VICTORY_LIGHT_REFRESH=0` for the way it was.
    #[test]
    #[ignore]
    fn frame_of_refreshes() {
        let mut random = Random(0x9876_5432_1234_5671);
        const EACH: usize = 224 << 10;
        const BIG: usize = 174 << 20;
        let watched = title(3000 * EACH, false);
        // `VICTORY_BENCH_HOLES=0`: views without holes.
        let holes = std::env::var_os("VICTORY_BENCH_HOLES").is_none_or(|v| v != "0");
        let views = if holes { with_holes(1400 * EACH / PAGE) } else { title(1400 * EACH, true) };
        let there = |at: usize| !holes || (at - views) / PAGE % 4 != 3;
        let big = title(BIG, true);
        // SAFETY: the test's own memory.
        unsafe {
            std::ptr::write_bytes(watched as *mut u8, 1, 3000 * EACH);
            for at in (views..views + 1400 * EACH).step_by(PAGE).filter(|&at| there(at)) {
                std::ptr::write_bytes(at as *mut u8, 1, PAGE);
            }
            std::ptr::write_bytes(big as *mut u8, 1, BIG);
        }
        let mut small = Vec::new();
        for i in 0..4400 {
            let (start, at) = if i < 3000 { (watched, i * EACH) } else { (views, (i - 3000) * EACH) };
            let data = memory(EACH);
            // The range views read, not all of the copy.
            small.push((Shadow::unbacked((start + at) as u64, data, EACH as u64, false), start + at + 4000, EACH - 9000));
        }
        let heap = (Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true), big, BIG);
        // The same memory, as another copy: what is landed is landed through
        // it, and the refreshes are of the first.
        let lands = Shadow::unbacked(big as u64, memory(BIG), BIG as u64, true);
        let (mut best, mut asking) = ([f64::MAX; 2], [0f64; 2]);
        let (mut sum, mut landing) = (0.0, 0.0);
        const FRAMES: usize = 12;
        for frame in 0..FRAMES {
            let mut took = [0f64; 2];
            for i in 0..30 {
                // The title's writes, and the relay's beside the submission.
                for _ in 0..9 {
                    let at = views + random.below(1400 * EACH / 8) * 8;
                    if there(at) {
                        // SAFETY: the test's own memory.
                        unsafe { (at as *mut u64).write_volatile(frame as u64) };
                    }
                }
                for _ in 0..60 {
                    let at = watched + random.below(3000 * EACH / 8) * 8;
                    // SAFETY: the test's own memory.
                    unsafe { (at as *mut u64).write_volatile(frame as u64) };
                }
                let first = random.below(BIG / PAGE - 60);
                let lands = lands.clone();
                let land = std::thread::spawn(move || {
                    let now = vec![frame as u8 ^ i as u8 ^ 0x55; PAGE];
                    let started = std::time::Instant::now();
                    for pieces in (first..first + 55).collect::<Vec<_>>().chunks(4) {
                        let pieces: Vec<_> =
                            pieces.iter().map(|p| (p * PAGE + 8, (p + 1) * PAGE - 8, now.as_ptr() as usize)).collect();
                        let mut notes = crate::land::Notes::default();
                        // SAFETY: the bytes of `now`; nothing else lands here.
                        unsafe { lands.land_card(&pieces, 0, &mut notes) };
                        notes.flush();
                    }
                    started.elapsed().as_secs_f64() * 1e3
                });
                let ranges: Vec<(Arc<Shadow>, usize, usize)> = if i == 0 {
                    small.iter().cloned().chain([heap.clone()]).collect()
                } else {
                    (0..60).map(|_| small[random.below(4400)].clone()).chain([heap.clone()]).collect()
                };
                let started = std::time::Instant::now();
                submission(&ranges, 3);
                took[usize::from(i != 0)] += started.elapsed().as_secs_f64() * 1e3;
                let put = land.join().unwrap();
                if frame >= 2 {
                    landing += put;
                }
                heap.0.take_dirty();
            }
            if frame >= 2 {
                sum += took[0] + took[1];
                for k in 0..2 {
                    best[k] = best[k].min(took[k]);
                    asking[k] += took[k];
                }
            }
        }
        println!(
            "VICTORY_LIGHT_REFRESH {}: a frame's refreshes {:.2} ms in the mean; the submission of all copies {:.2} (best {:.2}), the 29 \
             others {:.2} (best {:.2}); the landing thread's puts {:.2}",
            crate::watch::light(),
            sum / (FRAMES - 2) as f64,
            asking[0] / (FRAMES - 2) as f64,
            best[0],
            asking[1] / (FRAMES - 2) as f64,
            best[1],
            landing / (FRAMES - 2) as f64,
        );
        #[cfg(feature = "diagnostics")]
        println!("per frame, as `crate::watch::asks`: {:?}", crate::watch::asks().map(|n| n / FRAMES as u64));
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::Batch;
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    #[test]
    fn title_written_range_invalidates_only_overlapping_entries() {
        let mut batch = Batch::default();
        batch.ahead.insert(1, (0x1000, 0x2000));
        batch.ahead.insert(2, (0x3000, 0x4000));
        batch.ahead.insert(3, (0x5000, 0x6000));
        batch.last_ahead = (2, 0x3000, 0x4000);
        batch.textures.insert(10);
        batch.texture_spans.insert(10, (0x1000, 0x2000));
        batch.textures.insert(20);
        batch.texture_spans.insert(20, (0x3000, 0x4000));
        batch.textures.insert(30);
        batch.texture_spans.insert(30, (0x5000, 0x6000));

        // Write overlapping only [0x3800, 0x3900) -> invalidates key 2 / texture 20 only.
        batch.title_written_range_inner(0x3800, 0x100);
        assert!(batch.ahead.contains_key(&1));
        assert!(!batch.ahead.contains_key(&2));
        assert!(batch.ahead.contains_key(&3));
        assert_eq!(batch.last_ahead, (0, 0, 0));
        assert!(batch.textures.contains(&10));
        assert!(!batch.textures.contains(&20));
        assert!(batch.textures.contains(&30));

        // Write completely disjoint -> preserves remaining entries.
        batch.last_ahead = (1, 0x1000, 0x2000);
        batch.title_written_range_inner(0x9000, 0x100);
        assert!(batch.ahead.contains_key(&1));
        assert!(batch.ahead.contains_key(&3));
        assert_eq!(batch.last_ahead, (1, 0x1000, 0x2000));
        assert!(batch.textures.contains(&10));
        assert!(batch.textures.contains(&30));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }

    #[test]
    fn vram_idle_ms_scales_with_pressure() {
        let vram_idle_ms = |memory| super::vram_idle_for(memory, false);
        let keeps = |memory| super::vram_idle_for(memory, true);
        let gib = 1024 * 1024 * 1024;
        assert_eq!(keeps(Some([100, 67, 0, 0])), 600_000);
        assert_eq!(keeps(Some([100, 68, 0, 0])), 30_000);
        assert_eq!(keeps(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(keeps(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(keeps(None), 5_000);
        // Normal (< 75%)
        assert_eq!(vram_idle_ms(Some([10 * gib, 0, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 7 * gib, 0, 0])), 5_000);
        assert_eq!(vram_idle_ms(Some([100, 74, 0, 0])), 5_000);
        // Moderate (75%..85%)
        assert_eq!(vram_idle_ms(Some([100, 75, 0, 0])), 2_500);
        assert_eq!(vram_idle_ms(Some([100, 84, 0, 0])), 2_500);
        // High (>= 85%, including over-budget)
        assert_eq!(vram_idle_ms(Some([100, 85, 0, 0])), 1_000);
        assert_eq!(vram_idle_ms(Some([10 * gib, 12 * gib, 0, 0])), 1_000);
        // Missing or zero budget falls back to normal
        assert_eq!(vram_idle_ms(None), 5_000);
        assert_eq!(vram_idle_ms(Some([0, 100, 0, 0])), 5_000);
    }

    #[test]
    fn textures_are_kept_while_the_card_has_room() {
        use super::vram_keep;
        let gib = 1 << 30;
        assert_eq!(vram_keep(100 * gib, 87 * gib).0, 600_000);
        // Past it: the longest idle ones, enough to come down to 85 %.
        let (ms, bytes) = vram_keep(100 * gib, 90 * gib);
        assert_eq!((ms, bytes), (5_000, 5 * gib));
        assert_eq!(vram_keep(100 * gib, 120 * gib), (1_500, 35 * gib));
        assert_eq!(vram_keep(0, 7).0, 5_000);
        use super::vram_keep_below;
        assert_eq!(vram_keep_below(100 * gib, 90 * gib, 93 * gib).0, 600_000);
        assert_eq!(vram_keep_below(100 * gib, 92 * gib, 93 * gib), (5_000, 4 * gib));
        assert_eq!(vram_keep_below(100 * gib, 99 * gib, 93 * gib), (1_500, 11 * gib));
    }

    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
        assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
        assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
        assert_eq!(super::ram_idle_for(None, true), 10_000);
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }

    #[test]
    fn freed_copies_not_kept_near_the_commit_limit() {
        use super::private_near_limit;
        let gib = 1u64 << 30;
        // 70 % exactly of the smaller one is near, a byte under it is not.
        assert!(private_near_limit(7 * gib, 10 * gib, 20 * gib));
        assert!(!private_near_limit(7 * gib - 1, 10 * gib, 20 * gib));
        assert!(private_near_limit(7 * gib, 20 * gib, 10 * gib));
        // A 32 GB PC with a 48 GB page file (an 80 GB commit limit): RAM
        // sets the mark, about 22.4 GB, not 56 GB.
        assert!(!private_near_limit(20 * gib, 32 * gib, 80 * gib));
        assert!(private_near_limit(23 * gib, 32 * gib, 80 * gib));
        assert!(private_near_limit(40 * gib, 32 * gib, 80 * gib));
        // A 64 GB PC at 30 GB keeps its copies as before.
        assert!(!private_near_limit(30 * gib, 64 * gib, 80 * gib));
        // One unknown number: the other one; both unknown: never near.
        assert!(private_near_limit(23 * gib, 0, 32 * gib));
        assert!(private_near_limit(23 * gib, 32 * gib, 0));
        assert!(!private_near_limit(u64::MAX, 0, 0));
        // No overflow on huge values.
        assert!(private_near_limit(u64::MAX, u64::MAX, u64::MAX));
    }

    #[test]
    fn before_hash_slab_suballocates_disjoint_slices_and_recycles() {
        use std::sync::atomic::Ordering;
        use windows::core::Interface;
        let mut st = super::BeforeSlabState::default();
        let a = st.try_alloc(1).expect("256 B slice");
        let b = st.try_alloc(2).expect("512 B aligned slice");
        assert_eq!(a, 0);
        assert_eq!(b, 2);
        // Immediate release when ready_at == 0 (quarantine_ready(0) is true).
        st.release(0, a, 1);
        assert_eq!(st.try_alloc(1), Some(0));
        // Future quarantine keeps slice occupied until FINISHED advances.
        let future = super::FINISHED.load(Ordering::Acquire).saturating_add(1000);
        st.release(future, 0, 1);
        assert_eq!(st.try_alloc(1), Some(1));
        assert!(!st.is_empty());

        let Some(host) = super::host() else {
            return;
        };
        let s1 = super::take_before_hash(host, 256).expect("first slab slice");
        let s2 = super::take_before_hash(host, 512).expect("second slab slice");
        assert_eq!(s1.gpu_address() % 256, 0);
        assert_eq!(s2.gpu_address() % 512, 0);
        assert!(s1.gpu_address() + 256 <= s2.gpu_address() || s2.gpu_address() + 512 <= s1.gpu_address());
        assert_eq!(s1.buffer.as_raw(), s2.buffer.as_raw(), "small before-hash slices must share one 64 KiB UAV slab");
        super::recycle_before_hash(256, s1);
        super::recycle_before_hash(512, s2);
    }

    #[test]
    fn vram_budget_cap_clamps_dxgi_budget() {
        let gib = 1u64 << 30;
        assert_eq!(super::effective_local_budget(31_419 << 20, Some(8 * gib)), 8 * gib);
        assert_eq!(super::effective_local_budget(4 * gib, Some(8 * gib)), 4 * gib);
        assert_eq!(super::effective_local_budget(31_419 << 20, None), 31_419 << 20);
        assert_eq!(super::effective_local_budget(31_419 << 20, Some(0)), 31_419 << 20);
    }

    #[test]
    fn priority_readback_batch_lands_gpu_write_on_fast_copy() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let Some(host) = super::host() else {
            eprintln!("no D3D12 device; priority readback not tested");
            return;
        };
        const LEN: usize = 64 << 10;
        // SAFETY: private committed test memory freed before return.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!mem.is_null());
        let va = mem as usize;
        struct Guard(usize);
        impl Drop for Guard {
            fn drop(&mut self) {
                crate::shadow::unregister(self.0, self.0 as u64);
                // SAFETY: releases our own test allocation.
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
            }
        }
        let _guard = Guard(va);

        // Seed title RAM with an older stale compacted size (like BUG-019).
        let stale: u64 = 0x0000_0000_0015_bb80;
        let fresh: u64 = 0x0000_0000_0033_4800;
        unsafe { (va as *mut u64).write_volatile(stale) };
        crate::shadow::register(va, va as u64, LEN as u64);
        let shadow = crate::shadow::find(va as u64, LEN as u64).expect("host shadow");
        shadow.update(va, LEN);
        shadow.writing(va, 64);

        // Simulate a GPU builder shader writing `fresh` into `shadow.buffer[0..8]`
        // on the direct queue without letting bulk `relay` land it.
        let (upload, upload_ptr) = host.upload_buffer(256).expect("upload buffer");
        unsafe {
            std::ptr::write_bytes(upload_ptr, 0, 64);
            upload_ptr.cast::<u64>().write_volatile(fresh);
        }
        let producer = host.new_list().expect("host list");
        unsafe {
            producer.list.CopyBufferRegion(&shadow.buffer, 0, &upload, 0, 64);
        }
        producer.close();
        let (submitted, sent) = host.submit(&[&producer], &[], true).expect("late submit");
        let wait_fence = *submitted;
        let sent_as = sent.card.as_ref().map_or(0, |c| c.sent_as);
        drop(submitted);

        // Class 3 FastCopy priority batch lands the 8 changed bytes directly.
        let (processed, written) = host.priority_readback_batch(&[(shadow.clone(), 0, 64)], wait_fence, sent_as);
        assert_eq!(processed, 1);
        assert!(written >= 3, "expected compacted size bytes to land, got {written}");
        assert_eq!(unsafe { (va as *const u64).read_volatile() }, fresh);

        // Repeat with unchanged GPU data: idempotent (must not overwrite newer CPU writes).
        let cpu_next: u64 = 0xDEAD_BEEF_1234_5678;
        unsafe { (va as *mut u64).write_volatile(cpu_next) };
        let (_, written_again) = host.priority_readback_batch(&[(shadow.clone(), 0, 64)], wait_fence, sent_as);
        assert_eq!(written_again, 0);
        assert_eq!(unsafe { (va as *const u64).read_volatile() }, cpu_next);

        if let Some(plan) = sent.card {
            host.card_done(plan);
        }
        if let Some(own) = sent.own {
            own.landed();
        }
        shadow.copy_back_done(&[(va, va + 64)]);
    }
}

