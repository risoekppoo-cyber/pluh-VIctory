//! Bounded lighting samples for the opening storefront. All reads and
//! reduction run off the submission thread. The capture consists of three
//! events: producer fence, display-copy fence, and real DXGI Present count.
use super::{OursViews, Role};
use crate::host::{HostList, host, transition};
use std::sync::{
    OnceLock, atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
    mpsc::{self, Sender},
};
use std::time::{Duration, Instant, SystemTime};
use windows::Win32::Graphics::Direct3D12::*;

const PHASE: u64 = 96 * 4;
const PAIR: u64 = PHASE * 2;
const LIMIT: usize = 1024;
const DIFFUSE: &str = "34fb51b8a0312e82";
const OPAQUE: &str = "71883e40620a567a";
static START: OnceLock<Instant> = OnceLock::new();
static NEXT: AtomicUsize = AtomicUsize::new(0);
static LAST_WRITE: [AtomicU64; LIMIT] = [const { AtomicU64::new(0) }; LIMIT];
// present_planes holds the presenter lock across both display copy and DXGI
// present. Validate its game serial even for an unexpected host entry point.
static DISPLAY_GAME: AtomicU64 = AtomicU64::new(0);
static DISPLAY_FENCE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCENE33_SURFACES").is_some_and(|s| s == "1"))
}

pub(crate) fn active() -> bool {
    on() && START.get().is_some_and(|t| t.elapsed() < Duration::from_secs(48))
}

struct Buffers { scratch: ID3D12Resource, readback: ID3D12Resource }
fn buffers() -> Option<&'static Buffers> {
    static BUFFERS: OnceLock<Option<Buffers>> = OnceLock::new();
    BUFFERS.get_or_init(|| {
        let host = host()?;
        Some(Buffers {
            scratch: host.uav_buffer(PAIR)?,
            // A distinct destination for every recording. Allocation stays
            // alive even if the list is recycled before the sampling worker.
            readback: host.read_back_buffer(PAIR * LIMIT as u64)?,
        })
    }).as_ref()
}

#[derive(Clone, Copy)]
pub(crate) struct Sample {
    slot: usize, role: Role, size: [u32; 2], memory: Option<usize>, game: u64,
}
pub(crate) enum Stamp { Producer(Sample), Display(u64) }

pub(super) struct Tap<'a> { pso: &'a ID3D12PipelineState, buffer: &'static Buffers, info: Sample }
pub(super) fn begin<'a>(
    psos: &'a [ID3D12PipelineState; 2], role: Role, shader: &str, view: &OursViews,
) -> Option<Tap<'a>> {
    let index = match (role, shader) {
        (Role::Resolve, DIFFUSE) => 0,
        (Role::Reflect, OPAQUE) => 1,
        _ => return None,
    };
    if !view.color.is_some_and(|(_, packed)| packed) || view.image.is_none() { return None; }
    // The two retained runs reach the entrance about 15 seconds after the
    // first diffuse resolve. Start before that shot; never wait for its
    // display callback to request an additional frame.
    if index == 0 { START.get_or_init(Instant::now); }
    let elapsed = START.get()?.elapsed();
    if !(Duration::from_secs(5)..Duration::from_secs(33)).contains(&elapsed) { return None; }
    let buffer = buffers()?;
    let slot = NEXT.fetch_update(Relaxed, Relaxed, |i| (i < LIMIT).then_some(i + 1)).ok()?;
    let info = Sample { slot, role, size: view.size, memory: view.surface_memory, game: crate::frame::current() };
    Some(Tap { pso: &psos[index], buffer, info })
}

impl Tap<'_> {
    pub(super) fn sample(&self, list: &HostList, after: bool) {
        // SAFETY: root 2 already names the real R32_UINT UAV, and root 5
        // the matching title CBV. Root 3 points at a private aligned range.
        unsafe {
            list.list.SetComputeRootUnorderedAccessView(3, self.buffer.scratch.GetGPUVirtualAddress() + u64::from(after) * PHASE);
            list.list.SetPipelineState(self.pso);
            list.list.Dispatch(1, 1, 1);
        }
    }
    pub(super) fn copy(self, list: &HostList) {
        // All host compute uses the same physical direct queue. Each complete
        // pre/post pair restores the shared scratch to UAV within that list.
        unsafe {
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
            list.list.ResourceBarrier(&[transition(&self.buffer.scratch, uav, src)]);
            list.list.CopyBufferRegion(&self.buffer.readback, self.info.slot as u64 * PAIR, &self.buffer.scratch, 0, PAIR);
            list.list.ResourceBarrier(&[transition(&self.buffer.scratch, src, uav)]);
        }
        list.light_stamp(Stamp::Producer(self.info));
    }
}

type Work = (ID3D12Fence, u64, Sample);
fn sender() -> Option<&'static Sender<Work>> {
    static SENDER: OnceLock<Option<Sender<Work>>> = OnceLock::new();
    SENDER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Work>();
        std::thread::Builder::new().name("scene-light-read".into()).spawn(move || {
            for (fence, number, sample) in rx {
                let start = Instant::now();
                loop {
                    // SAFETY: the captured fence stays alive on this worker.
                    let done = unsafe { fence.GetCompletedValue() };
                    if done == u64::MAX || start.elapsed() > Duration::from_secs(2) { break; }
                    if LAST_WRITE[sample.slot].load(Relaxed) != number { break; }
                    if done >= number
                        && let Some(snapshot) = host().and_then(|h| h.try_surface_snapshot(|| {
                            (LAST_WRITE[sample.slot].load(Relaxed) == number).then(|| snapshot(sample)).flatten()
                        }))
                    {
                        if let Some(words) = snapshot { report(number, sample, &words); }
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }).ok()?;
        Some(tx)
    }).as_ref()
}

/// Called under the existing direct queue submission lock, after its signal.
pub(crate) fn submit(fence: &ID3D12Fence, number: u64, stamps: &mut Vec<Stamp>) {
    stamps.retain(|stamp| {
        match stamp {
            Stamp::Producer(sample) => {
                // A title can submit one closed recording more than once.
                // Track every write. Suppress overwritten data instead of
                // attaching the second execution's colors to the first one.
                if LAST_WRITE[sample.slot].swap(number, Relaxed) == 0
                    && let Some(sender) = sender() { let _ = sender.send((fence.clone(), number, *sample)); }
                true
            }
            Stamp::Display(frame) => {
                DISPLAY_FENCE.store(number, Relaxed);
                DISPLAY_GAME.store(*frame, std::sync::atomic::Ordering::Release);
                false
            }
        }
    });
}

pub(crate) fn shown(frame: u64, dxgi_count: Option<u32>, status: i32,
    stats: Option<windows::Win32::Graphics::Dxgi::DXGI_FRAME_STATISTICS>) {
    static FREQUENCY: OnceLock<i64> = OnceLock::new();
    let frequency = *FREQUENCY.get_or_init(|| {
        let mut freq = 0;
        // SAFETY: an out parameter of the correct size.
        unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut freq) };
        freq
    });
    // WGC SystemRelativeTime uses 100ns units on the QPC clock. A queued
    // present count alone cannot tell which frame the compositor displayed.
    let stats = stats.filter(|_| frequency > 0).map(|s| (s.PresentCount, s.PresentRefreshCount,
        s.SyncRefreshCount, (i128::from(s.SyncQPCTime) * 10_000_000 / i128::from(frequency)) as i64));
    let copy_fence = (DISPLAY_GAME.load(std::sync::atomic::Ordering::Acquire) == frame)
        .then(|| DISPLAY_FENCE.load(Relaxed));
    let unix_us = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_micros() as u64;
    tracing::info!(frame, ?copy_fence, ?dxgi_count, ?stats, status, unix_us, "scene light DXGI present");
}

fn luma(word: u32) -> f32 {
    let mantissa = (word & 511) as f32 * 0.2126 + ((word >> 9) & 511) as f32 * 0.7152
        + ((word >> 18) & 511) as f32 * 0.0722;
    mantissa * 2_f32.powi((word >> 27) as i32 - 24)
}

fn regions(words: &[u32]) -> [f32; 10] {
    std::array::from_fn(|i| {
        let mut nine: [f32; 9] = std::array::from_fn(|j| luma(words[1 + 9 * i + j]));
        nine.sort_unstable_by(f32::total_cmp);
        nine[4]
    })
}

fn snapshot(s: Sample) -> Option<[u32; PAIR as usize / 4]> {
    let buffers = buffers()?;
    let offset = s.slot * PAIR as usize;
    let mut ptr = std::ptr::null_mut();
    // SAFETY: only the signalled slot is read. No other slot's contents
    // are accessed, and every slot has exactly one writer.
    unsafe {
        if buffers.readback.Map(0, Some(&D3D12_RANGE { Begin: offset, End: offset + PAIR as usize }), Some(&mut ptr)).is_err() || ptr.is_null() { return None; }
        let both = ptr.cast::<u8>().add(offset).cast::<[u32; PAIR as usize / 4]>().read_unaligned();
        buffers.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        Some(both)
    }
}

fn report(fence: u64, s: Sample, words: &[u32]) {
    let (before, after) = words.split_at(PHASE as usize / 4);
    let mode = [before[0], after[0]];
    let before = regions(before);
    let after = regions(after);
    tracing::info!(fence, slot = s.slot, game = s.game, role = ?s.role, size = ?s.size, memory = ?s.memory,
        ?mode, ?before, ?after, "scene light linear region medians");
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn landmarks_keep_regions_and_color_exponents_separate() {
        let mut phase = [0; 96]; phase[0] = 1;
        for i in 0..10 {
            let value = (i + 1) as u32;
            for j in 0..9 {
                let gray = if j == 4 { 511 } else { value };
                phase[1 + i * 9 + j] = (24 << 27) | (gray << 18) | (gray << 9) | gray;
            }
        }
        for (i, l) in regions(&phase).into_iter().enumerate() { assert!((l - (i+1) as f32).abs() < 1e-5); }
        assert!((luma(25 << 27 | 255) - 510.0 * 0.2126).abs() < 1e-5);
    }

    #[test]
    fn gpu_samples_both_sides_of_the_texture_write_with_the_bound_selector() {
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = host() else { return };
        let pass = super::super::make_ours(&host.device, |n| host.uav_buffer(n), true).expect("ambient pipelines");
        let psos = pass.surface_taps.as_ref().expect("both surface sampling shaders");
        let (constants, cpu) = host.upload_buffer(1024).expect("CBV upload");
        let list = host.new_list().expect("command list");
        let readback = host.read_back_buffer(2 * PAIR).expect("readback");
        let scratch = host.uav_buffer(PAIR).expect("UAV scratch");
        let mut texture: Option<ID3D12Resource> = None;
        let heap_desc = |flags| D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 2, Flags: flags, ..Default::default()
        };
        const ONE: u32 = (24 << 27) | (1 << 18) | (1 << 9) | 1;
        const TWO: u32 = (25 << 27) | (1 << 18) | (1 << 9) | 1;
        // SAFETY: all descriptors and backing resources stay alive until the
        // test's ordinary fence wait; the GPU never accesses an unbound root.
        unsafe {
            std::ptr::write_bytes(cpu, 0, 1024);
            // Enable diffuse, deliberately disable opaque reflection.
            cpu.add(2 * 16 + 12).cast::<u32>().write_unaligned(1);
            let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 128, Height: 72,
                DepthOrArraySize: 1, MipLevels: 1, Format: DXGI_FORMAT_R32_UINT,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            host.device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut texture).unwrap();
            let texture = texture.as_ref().unwrap();
            let heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&heap_desc(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE)).unwrap();
            let cpu_heap: ID3D12DescriptorHeap = host.device.CreateDescriptorHeap(&heap_desc(D3D12_DESCRIPTOR_HEAP_FLAG_NONE)).unwrap();
            let cpu_view = cpu_heap.GetCPUDescriptorHandleForHeapStart();
            let h = heap.GetCPUDescriptorHandleForHeapStart();
            let g = heap.GetGPUDescriptorHandleForHeapStart();
            let stride = host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            host.device.CreateUnorderedAccessView(texture, None::<&ID3D12Resource>, None, cpu_view);
            host.device.CopyDescriptorsSimple(1, h, cpu_view, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: constants.GetGPUVirtualAddress(), SizeInBytes: 1024 };
            host.device.CreateConstantBufferView(Some(&cbv), D3D12_CPU_DESCRIPTOR_HANDLE { ptr: h.ptr + stride as usize });
            let l = &list.list;
            l.SetDescriptorHeaps(&[Some(heap.clone())]);
            l.SetComputeRootSignature(&pass.root);
            l.SetComputeRootDescriptorTable(2, g);
            l.SetComputeRootDescriptorTable(5, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: g.ptr + u64::from(stride) });
            for (i, pso) in psos.iter().enumerate() {
                l.SetPipelineState(pso);
                for (j, word) in [ONE, TWO].into_iter().enumerate() {
                    l.ClearUnorderedAccessViewUint(g, cpu_view, texture, &[word; 4], &[]);
                    super::super::uav_barrier(l);
                    l.SetComputeRootUnorderedAccessView(3, scratch.GetGPUVirtualAddress() + j as u64 * PHASE);
                    l.Dispatch(1, 1, 1);
                    super::super::uav_barrier(l);
                }
                let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
                l.ResourceBarrier(&[transition(&scratch, uav, src)]);
                l.CopyBufferRegion(&readback, i as u64 * PAIR, &scratch, 0, PAIR);
                l.ResourceBarrier(&[transition(&scratch, src, uav)]);
            }
            list.close(); host.execute_sync_internal(&list);
            let mut ptr = std::ptr::null_mut();
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 2 * PAIR as usize }), Some(&mut ptr)).unwrap();
            let data = std::slice::from_raw_parts(ptr.cast::<u32>(), 2 * PAIR as usize / 4);
            for (k, phase) in data.chunks_exact(PHASE as usize / 4).enumerate() {
                assert_eq!(phase[0], u32::from(k < 2), "phase {k} GPU selector");
                let want = [ONE, TWO, 0, 0][k];
                assert!(phase[1..91].iter().all(|&v| v == want), "phase {k} packed samples");
            }
            readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        }
    }
}
