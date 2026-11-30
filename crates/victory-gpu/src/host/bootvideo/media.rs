//! The boot video from a compressed file: `video.json` naming `"video":
//! "video.mp4"` plays that file instead of the QOI frames (a folder without
//! the key plays its frames as before). The 4K intro's frames held about
//! 199 MB of the PC's memory while they played; here the frames are
//! decoded on the card and kept there.
//!
//! Media Foundation's source reader decodes it, with hardware transforms
//! on and a DXGI device manager given our own Direct3D 12 device
//! (`IMFDXGIDeviceManager::ResetDevice` takes an `ID3D12Device` on Windows
//! 11): no second device, no shared textures. Its decoded frames are NV12
//! textures on the card, made ready and given back through the sample's
//! `IMFD3D12SynchronizationObjectCommands` on a queue of ours. A decoder
//! without the card (Media Foundation's own, in software) gives frames in
//! the PC's memory instead: they go through one upload buffer.
//!
//! One thread of ours reads the frames in order and copies each due one
//! into a ring of [`SLOTS`] NV12 buffers on the card (frames already past
//! due are read and passed over: the skip rule as for the QOI frames). A
//! present takes the newest frame due whose copy has run (the wall clock,
//! [`frame_at`]), and draws it onto the back buffer in its format: NV12 to
//! RGB (BT.709, limited range), scaled to fit (nearest pixel), black
//! around it ([`fit`]), as the QOI path writes it.
//!
//! The presents signal a fence of ours on the host's queue: a frame
//! shown until a present is written over only once what the host's queue
//! had before that present has run. Nothing waits on the card for the
//! other: each side looks at the other's fence.
//!
//! Media Foundation is looked up when a video file is first played, not
//! linked: a system without it still starts, and the video ends with one
//! warning.

use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE, RECT, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Media::MediaFoundation::*;
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx, CoUninitialize};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::{HRESULT, HSTRING, Interface, PCSTR, PCWSTR, s, w};

use super::memory::Private;
use super::{Fit, Plan, fit, frame_at};
use crate::host::{Host, HostList, transition};

/// Decoded frames kept on the card: the one shown and two ahead.
pub(super) const SLOTS: usize = 3;
/// Presents an ending waits at most for the card and the decoder before
/// what it holds is left alone for the life of the process.
const ENDING_PRESENTS: u32 = 600;
/// How long the decoder waits for its own copies at the end.
const STOP_WAIT: Duration = Duration::from_secs(2);

// ---- Media Foundation, looked up ----

type Startup = unsafe extern "system" fn(u32, u32) -> HRESULT;
type Shutdown = unsafe extern "system" fn() -> HRESULT;
type MakeAttributes = unsafe extern "system" fn(*mut *mut c_void, u32) -> HRESULT;
type MakeOne = unsafe extern "system" fn(*mut *mut c_void) -> HRESULT;
type MakeManager = unsafe extern "system" fn(*mut u32, *mut *mut c_void) -> HRESULT;
type MakeReader = unsafe extern "system" fn(PCWSTR, *mut c_void, *mut *mut c_void) -> HRESULT;
#[cfg(test)]
type MakeWriter = unsafe extern "system" fn(PCWSTR, *mut c_void, *mut c_void, *mut *mut c_void) -> HRESULT;
#[cfg(test)]
type MakeBuffer = unsafe extern "system" fn(u32, *mut *mut c_void) -> HRESULT;

/// Media Foundation's entry points (`mfplat.dll`, `mfreadwrite.dll`).
pub(super) struct Mf {
    startup: Startup,
    shutdown: Shutdown,
    attributes: MakeAttributes,
    media_type: MakeOne,
    manager: MakeManager,
    reader: MakeReader,
    #[cfg(test)]
    pub(super) writer: MakeWriter,
    #[cfg(test)]
    pub(super) sample: MakeOne,
    #[cfg(test)]
    pub(super) buffer: MakeBuffer,
}

/// The entry point `name` of the system's `dll`, as `T`.
///
/// # Safety
/// `T` must be the entry point's own function type.
unsafe fn entry<T: Copy>(dll: PCWSTR, name: PCSTR) -> Result<T, String> {
    // SAFETY: a library of the system's folder only; the name is ours.
    let module = unsafe { LoadLibraryExW(dll, None, LOAD_LIBRARY_SEARCH_SYSTEM32) }.map_err(|e| format!("no Media Foundation ({e})"))?;
    // SAFETY: as above.
    let found = unsafe { GetProcAddress(module, name) }.ok_or_else(|| "Media Foundation without an entry point it needs".to_owned())?;
    // SAFETY: the caller names the function's type; a function pointer either way.
    Ok(unsafe { std::mem::transmute_copy(&found) })
}

/// Media Foundation, looked up once.
pub(super) fn mf() -> Result<&'static Mf, String> {
    static MF: OnceLock<Result<Mf, String>> = OnceLock::new();
    MF.get_or_init(|| {
        let (plat, rw) = (w!("mfplat.dll"), w!("mfreadwrite.dll"));
        // SAFETY: each type is that of the entry point named (mfapi.h, mfreadwrite.h).
        unsafe {
            Ok(Mf {
                startup: entry(plat, s!("MFStartup"))?,
                shutdown: entry(plat, s!("MFShutdown"))?,
                attributes: entry(plat, s!("MFCreateAttributes"))?,
                media_type: entry(plat, s!("MFCreateMediaType"))?,
                manager: entry(plat, s!("MFCreateDXGIDeviceManager"))?,
                reader: entry(rw, s!("MFCreateSourceReaderFromURL"))?,
                #[cfg(test)]
                writer: entry(rw, s!("MFCreateSinkWriterFromURL"))?,
                #[cfg(test)]
                sample: entry(plat, s!("MFCreateSample"))?,
                #[cfg(test)]
                buffer: entry(plat, s!("MFCreateMemoryBuffer"))?,
            })
        }
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// Media Foundation started on this thread (COM too, if this call
/// started it), until dropped.
pub(super) struct Started(&'static Mf, bool);

impl Started {
    pub(super) fn new() -> Result<Started, String> {
        let mf = mf()?;
        // SAFETY: plain calls; COM on a thread of ours (already started: fine).
        unsafe {
            let com = CoInitializeEx(None, COINIT_MULTITHREADED).is_ok();
            if let Err(e) = (mf.startup)(MF_VERSION, MFSTARTUP_NOSOCKET).ok() {
                if com {
                    CoUninitialize();
                }
                return Err(format!("Media Foundation did not start ({e})"));
            }
            Ok(Started(mf, com))
        }
    }

    pub(super) fn attributes(&self, n: u32) -> Result<IMFAttributes, String> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: an out pointer of ours; the object is ours once made.
        unsafe { (self.0.attributes)(&mut raw, n).ok().map(|()| IMFAttributes::from_raw(raw)) }.map_err(|e| e.to_string())
    }

    pub(super) fn media_type(&self) -> Result<IMFMediaType, String> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: as above.
        unsafe { (self.0.media_type)(&mut raw).ok().map(|()| IMFMediaType::from_raw(raw)) }.map_err(|e| e.to_string())
    }

    #[cfg(test)]
    pub(super) fn mf(&self) -> &'static Mf {
        self.0
    }
}

impl Drop for Started {
    fn drop(&mut self) {
        // SAFETY: once for each start.
        unsafe {
            let _ = (self.0.shutdown)();
            if self.1 {
                CoUninitialize();
            }
        }
    }
}

/// A device manager holding `device`.
fn manager(mf: &Started, device: &ID3D12Device) -> Result<IMFDXGIDeviceManager, String> {
    let (mut token, mut raw) = (0u32, std::ptr::null_mut());
    // SAFETY: out pointers of ours; the manager is ours once made.
    let manager = unsafe { (mf.0.manager)(&mut token, &mut raw).ok().map(|()| IMFDXGIDeviceManager::from_raw(raw)) }
        .map_err(|e| format!("no device manager ({e})"))?;
    // SAFETY: a live device; the token of this manager.
    unsafe { manager.ResetDevice(device, token) }.map_err(|e| format!("the device manager did not take our Direct3D 12 device ({e})"))?;
    Ok(manager)
}

const VIDEO_STREAM: u32 = MF_SOURCE_READER_FIRST_VIDEO_STREAM.0 as u32;

/// A source reader of `path` decoding to NV12: on the card with `manager`,
/// else in software.
fn open(mf: &Started, path: &Path, manager: Option<&IMFDXGIDeviceManager>) -> Result<IMFSourceReader, String> {
    let attributes = mf.attributes(2)?;
    // Whole, with the system's separators: `E:/…` could read as a URL's scheme.
    let path = std::path::absolute(path).map_err(|e| e.to_string())?;
    let url = HSTRING::from(path.as_os_str());
    // SAFETY: live objects and a string of ours through the calls.
    unsafe {
        if let Some(manager) = manager {
            attributes.SetUnknown(&MF_SOURCE_READER_D3D_MANAGER, manager).map_err(|e| e.to_string())?;
            attributes.SetUINT32(&MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, 1).map_err(|e| e.to_string())?;
        }
        let mut raw = std::ptr::null_mut();
        (mf.0.reader)(PCWSTR(url.as_ptr()), attributes.as_raw(), &mut raw).ok().map_err(|e| e.to_string())?;
        let reader = IMFSourceReader::from_raw(raw);
        let _ = reader.SetStreamSelection(MF_SOURCE_READER_ALL_STREAMS.0 as u32, false);
        reader.SetStreamSelection(VIDEO_STREAM, true).map_err(|e| format!("no video in it ({e})"))?;
        let nv12 = mf.media_type()?;
        nv12.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video).map_err(|e| e.to_string())?;
        nv12.SetGUID(&MF_MT_SUBTYPE, &MFVideoFormat_NV12).map_err(|e| e.to_string())?;
        reader.SetCurrentMediaType(VIDEO_STREAM, None, &nv12).map_err(|e| format!("not decoded to NV12 ({e})"))?;
        Ok(reader)
    }
}

/// What the reader gives: the picture's size, and in the PC's memory the
/// rows' stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    size: (u32, u32),
    stride: u32,
}

fn shape(reader: &IMFSourceReader) -> Result<Shape, String> {
    // SAFETY: plain queries of a live reader.
    unsafe {
        let ty = reader.GetCurrentMediaType(VIDEO_STREAM).map_err(|e| e.to_string())?;
        let packed = ty.GetUINT64(&MF_MT_FRAME_SIZE).map_err(|e| format!("no frame size ({e})"))?;
        let coded = ((packed >> 32) as u32, packed as u32);
        let stride = ty.GetUINT32(&MF_MT_DEFAULT_STRIDE).map_or(coded.0, |s| (s as i32).unsigned_abs()).max(coded.0);
        // The picture within the frame (a 2160-row picture is decoded in 2176 rows).
        let mut area = [0u8; 16];
        let shown = match ty.GetBlob(&MF_MT_MINIMUM_DISPLAY_APERTURE, &mut area, None) {
            Ok(()) => {
                let at = |i: usize| i32::from_le_bytes([area[i], area[i + 1], area[i + 2], area[i + 3]]);
                (at(8) > 0 && at(12) > 0).then(|| (at(8) as u32, at(12) as u32))
            }
            Err(_) => None,
        };
        Ok(Shape { size: shown.unwrap_or(coded), stride })
    }
}

// ---- the ring on the card ----

/// Where an NV12 frame's planes lie in a slot: luma, then chroma.
#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub(super) size: (u32, u32),
    pub(super) planes: [D3D12_PLACED_SUBRESOURCE_FOOTPRINT; 2],
    pub(super) bytes: u64,
}

impl Layout {
    fn of(device: &ID3D12Device, size: (u32, u32)) -> Result<Layout, String> {
        if !size.0.is_multiple_of(2) || !size.1.is_multiple_of(2) {
            return Err(format!("{} x {}: NV12 needs an even size", size.0, size.1));
        }
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size.0),
            Height: size.1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_NV12,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let mut planes = [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); 2];
        let mut bytes = 0u64;
        // SAFETY: a description and out arrays of two.
        unsafe { device.GetCopyableFootprints(&desc, 0, 2, 0, Some(planes.as_mut_ptr()), None, None, Some(&mut bytes)) };
        if bytes == 0 || bytes == u64::MAX || planes[1].Footprint.Width * 2 < size.0 {
            return Err(format!("no NV12 layout for {} x {}", size.0, size.1));
        }
        Ok(Layout { size, planes, bytes })
    }
}

/// What both sides hold on the card (free-threaded objects).
pub(super) struct Card {
    pub(super) device: ID3D12Device,
    /// The ring: NV12 frames as buffers ([`Layout`]), in the common state between uses.
    pub(super) slots: Vec<ID3D12Resource>,
    pub(super) layout: Layout,
    /// The decoder's queue's fence: a frame's copy has run once it reaches the frame's value.
    copied: ID3D12Fence,
    /// The last value the decoder signalled on it.
    sent: AtomicU64,
    /// Signalled on the host's queue at each present.
    released: ID3D12Fence,
}

// SAFETY: D3D12 devices, resources and fences are free-threaded.
unsafe impl Send for Card {}
// SAFETY: as above.
unsafe impl Sync for Card {}

fn fence(device: &ID3D12Device) -> Result<ID3D12Fence, String> {
    // SAFETY: plain creation.
    unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.map_err(|e| e.to_string())
}

impl Card {
    pub(super) fn new(device: &ID3D12Device, size: (u32, u32)) -> Result<Card, String> {
        let layout = Layout::of(device, size)?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: layout.bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let slots = (0..SLOTS)
            .map(|i| {
                let mut slot: Option<ID3D12Resource> = None;
                // SAFETY: plain creation of a buffer.
                unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut slot) }
                    .map_err(|e| format!("no room on the card for the frames ({e})"))?;
                let slot = slot.ok_or_else(|| "no room on the card for the frames".to_owned())?;
                let name = HSTRING::from(format!("victory boot video frame {i}"));
                // SAFETY: a live object and a name of ours.
                let _ = unsafe { slot.SetName(&name) };
                Ok(slot)
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Card { device: device.clone(), slots, layout, copied: fence(device)?, sent: AtomicU64::new(0), released: fence(device)? })
    }

    /// The bytes it holds on the card.
    pub(super) fn bytes(&self) -> u64 {
        self.layout.bytes * self.slots.len() as u64
    }

    fn copied_now(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.copied.GetCompletedValue() }
    }

    fn released_now(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.released.GetCompletedValue() }
    }

    /// Everything either side sent that uses it has run.
    fn idle(&self, released: u64) -> bool {
        self.copied_now() >= self.sent.load(Ordering::Acquire) && self.released_now() >= released
    }
}

/// A slot of the ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    Free,
    /// The decoder has it.
    Filling,
    /// Frame `n`, its copy sent: on the card once the copy fence reaches `value`.
    Ready { n: u64, value: u64 },
    /// Frame `n`, drawn at every present.
    Shown { n: u64 },
    /// Shown until the present whose release value is `after`.
    Leaving { after: u64 },
}

/// How the decoded frames came.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Route {
    /// Textures on the card, from a decoder on it.
    Card,
    /// The PC's memory (a decoder in software), through an upload buffer.
    Memory,
}

impl Route {
    pub(super) fn text(self) -> &'static str {
        match self {
            Route::Card => "decoded on the card",
            Route::Memory => "decoded in software, uploaded",
        }
    }
}

struct Ring {
    slots: [Slot; SLOTS],
    /// The frame the last present was due to show.
    due: u64,
    stop: bool,
    /// The first frame that could not be read, and why.
    failed: Option<(u64, String)>,
    decoded: u64,
    passed_over: u64,
    slowest_decode_ms: f64,
    route: Option<Route>,
}

pub(super) struct Shared {
    ring: Mutex<Ring>,
    wake: Condvar,
}

impl Shared {
    fn ring(&self) -> std::sync::MutexGuard<'_, Ring> {
        self.ring.lock().unwrap_or_else(|e| e.into_inner())
    }
}

// ---- the decoder's thread ----

/// The decoder's queue and what it records with.
struct Copier {
    card: Arc<Card>,
    queue: ID3D12CommandQueue,
    allocators: [(ID3D12CommandAllocator, u64); 2],
    turn: usize,
    list: ID3D12GraphicsCommandList,
    /// For frames in the PC's memory: the buffer and its mapping, and the copy out of it.
    upload: Option<(ID3D12Resource, *mut u8, u64)>,
    event: HANDLE,
}

impl Copier {
    fn new(card: Arc<Card>) -> Result<Copier, String> {
        let device = &card.device;
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        // SAFETY: plain creation; the list is closed until used.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }).map_err(|e| e.to_string())?;
            let _ = queue.SetName(w!("victory boot video copies"));
            let a: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).map_err(|e| e.to_string())?;
            let b: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).map_err(|e| e.to_string())?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &a, None).map_err(|e| e.to_string())?;
            list.Close().map_err(|e| e.to_string())?;
            let event = CreateEventW(None, false, false, None).map_err(|e| e.to_string())?;
            Ok(Copier { card, queue, allocators: [(a, 0), (b, 0)], turn: 0, list, upload: None, event })
        }
    }

    /// Waits until the copy fence reaches `value`, at most `wait`.
    fn wait(&self, value: u64, wait: Duration) -> bool {
        if self.card.copied_now() >= value {
            return true;
        }
        // SAFETY: our fence and event.
        unsafe {
            self.card.copied.SetEventOnCompletion(value, self.event).is_ok()
                && WaitForSingleObject(self.event, wait.as_millis() as u32) == WAIT_OBJECT_0
        }
    }

    /// The list, open on an allocator whose last list has run.
    fn begin(&mut self) -> Result<&ID3D12GraphicsCommandList, String> {
        self.turn = (self.turn + 1) % self.allocators.len();
        let (allocator, value) = &self.allocators[self.turn];
        if !self.wait(*value, STOP_WAIT) {
            return Err("a copy on the card did not finish".to_owned());
        }
        // SAFETY: the allocator's last list has run.
        unsafe {
            allocator.Reset().map_err(|e| e.to_string())?;
            self.list.Reset(allocator, None).map_err(|e| e.to_string())?;
        }
        Ok(&self.list)
    }

    /// Closes and sends the list (the decoder's frame made ready before it
    /// and given back after it, with `sync`): the copy fence's value for it.
    fn send(&mut self, sync: Option<&IMFD3D12SynchronizationObjectCommands>) -> Result<u64, String> {
        let value = self.card.sent.load(Ordering::Acquire) + 1;
        // SAFETY: our closed list, queue and fence; the decoder's object for its frame.
        unsafe {
            self.list.Close().map_err(|e| e.to_string())?;
            if let Some(sync) = sync {
                sync.EnqueueResourceReadyWait(&self.queue).map_err(|e| format!("the decoded frame was not made ready ({e})"))?;
            }
            let list: ID3D12CommandList = self.list.cast().map_err(|e| e.to_string())?;
            self.queue.ExecuteCommandLists(&[Some(list)]);
            self.queue.Signal(&self.card.copied, value).map_err(|e| e.to_string())?;
            self.card.sent.store(value, Ordering::Release);
            self.allocators[self.turn].1 = value;
            if let Some(sync) = sync {
                sync.EnqueueResourceRelease(&self.queue).map_err(|e| format!("the decoded frame was not given back ({e})"))?;
            }
        }
        Ok(value)
    }

    /// Copies the frame in `sample` into slot `slot`: the copy fence's value for it.
    fn copy(&mut self, sample: &IMFSample, slot: usize, shape: Shape) -> Result<(u64, Route), String> {
        // SAFETY: a live sample.
        let buffer = unsafe { sample.GetBufferByIndex(0) }.map_err(|e| e.to_string())?;
        match buffer.cast::<IMFDXGIBuffer>() {
            Ok(dxgi) => self.copy_texture(sample, &dxgi, slot).map(|v| (v, Route::Card)),
            Err(_) => self.copy_memory(&buffer, slot, shape).map(|v| (v, Route::Memory)),
        }
    }

    fn copy_texture(&mut self, sample: &IMFSample, dxgi: &IMFDXGIBuffer, slot: usize) -> Result<u64, String> {
        // SAFETY: plain queries of live objects; the texture is ours to read once made ready.
        let (texture, index, sync) = unsafe {
            let mut raw = std::ptr::null_mut();
            dxgi.GetResource(&ID3D12Resource::IID, &mut raw).map_err(|e| format!("a decoded frame not on our device ({e})"))?;
            let texture = ID3D12Resource::from_raw(raw);
            let index = dxgi.GetSubresourceIndex().map_err(|e| e.to_string())?;
            let mut raw = std::ptr::null_mut();
            let sync = match dxgi.GetUnknown(&MF_D3D12_SYNCHRONIZATION_OBJECT, &IMFD3D12SynchronizationObjectCommands::IID, &mut raw) {
                Ok(()) => Some(IMFD3D12SynchronizationObjectCommands::from_raw(raw)),
                Err(_) => sample.GetUnknown::<IMFD3D12SynchronizationObjectCommands>(&MF_D3D12_SYNCHRONIZATION_OBJECT).ok(),
            };
            (texture, index, sync)
        };
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        if desc.Format != DXGI_FORMAT_NV12 {
            return Err(format!("a decoded frame of format {}, not NV12", desc.Format.0));
        }
        let (size, planes) = (self.card.layout.size, self.card.layout.planes);
        if desc.Width < u64::from(size.0) || desc.Height < size.1 {
            return Err(format!("a decoded frame of {} x {}, smaller than the picture", desc.Width, desc.Height));
        }
        let per_plane = u32::from(desc.MipLevels) * u32::from(desc.DepthOrArraySize);
        let to = self.card.slots[slot].clone();
        let list = self.begin()?;
        // SAFETY: an open list; the boxes lie within both resources.
        unsafe {
            for (plane, footprint) in planes.iter().enumerate() {
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index + plane as u32 * per_plane },
                };
                let into = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&to),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                };
                let part = D3D12_BOX { left: 0, top: 0, front: 0, right: footprint.Footprint.Width, bottom: footprint.Footprint.Height, back: 1 };
                list.CopyTextureRegion(&into, 0, 0, 0, &from, Some(&part));
            }
        }
        self.send(sync.as_ref())
    }

    fn copy_memory(&mut self, buffer: &IMFMediaBuffer, slot: usize, shape: Shape) -> Result<u64, String> {
        let layout = self.card.layout;
        if self.upload.is_none() {
            self.upload = Some(upload(&self.card.device, layout.bytes)?);
        }
        let Some((up, data, last)) = &self.upload else { return Err("no upload buffer".to_owned()) };
        let (up, data) = (up.clone(), *data);
        if !self.wait(*last, STOP_WAIT) {
            return Err("a copy on the card did not finish".to_owned());
        }
        let (w, h) = (layout.size.0 as usize, layout.size.1 as usize);
        let stride = shape.stride as usize;
        // SAFETY: the buffer locked while read, within its length; the upload buffer mapped, its last copy run.
        unsafe {
            let (mut from, mut length) = (std::ptr::null_mut(), 0u32);
            buffer.Lock(&mut from, None, Some(&raw mut length)).map_err(|e| e.to_string())?;
            let length = length as usize;
            // Luma rows, then chroma rows (half as many): the rows in all from the length.
            let rows = if stride == 0 { 0 } else { length * 2 / (3 * stride) };
            if stride < w || rows < h || rows * stride + rows / 2 * stride > length {
                let _ = buffer.Unlock();
                return Err(format!("a decoded frame of {length} bytes, {stride} a row: not {w} x {h} NV12"));
            }
            let from = std::slice::from_raw_parts(from, length);
            let out = std::slice::from_raw_parts_mut(data, layout.bytes as usize);
            for (plane, (start, count)) in [(0, h), (rows * stride, h / 2)].into_iter().enumerate() {
                let footprint = &layout.planes[plane];
                let pitch = footprint.Footprint.RowPitch as usize;
                for y in 0..count {
                    let at = footprint.Offset as usize + y * pitch;
                    out[at..at + w].copy_from_slice(&from[start + y * stride..start + y * stride + w]);
                }
            }
            let _ = buffer.Unlock();
        }
        let to = self.card.slots[slot].clone();
        let list = self.begin()?;
        // SAFETY: an open list and two buffers of this length.
        unsafe { list.CopyBufferRegion(&to, 0, &up, 0, layout.bytes) };
        let value = self.send(None)?;
        if let Some(upload) = &mut self.upload {
            upload.2 = value;
        }
        Ok(value)
    }
}

impl Drop for Copier {
    fn drop(&mut self) {
        // What it sent must have run before its queue and buffers go; if not, they are left alone.
        if !self.wait(self.card.sent.load(Ordering::Acquire), STOP_WAIT) {
            tracing::warn!("boot video: the copies on the card did not finish; their objects are left alone");
            std::mem::forget(self.queue.clone());
            std::mem::forget(self.list.clone());
            for (a, _) in &self.allocators {
                std::mem::forget(a.clone());
            }
            if let Some((up, ..)) = &self.upload {
                std::mem::forget(up.clone());
            }
        }
        // SAFETY: our own event.
        unsafe {
            let _ = CloseHandle(self.event);
        }
    }
}

/// An upload buffer of `bytes`, mapped.
fn upload(device: &ID3D12Device, bytes: u64) -> Result<(ID3D12Resource, *mut u8, u64), String> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation and a whole mapping.
    unsafe {
        device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buffer)
            .map_err(|e| e.to_string())?;
        let buffer = buffer.ok_or_else(|| "no upload buffer".to_owned())?;
        let mut data = std::ptr::null_mut();
        buffer.Map(0, None, Some(&mut data)).map_err(|e| e.to_string())?;
        Ok((buffer, data.cast(), 0))
    }
}

/// The decoder: frames read in order, each due one copied into a free slot.
struct Decoder {
    plan: Plan,
    shared: Arc<Shared>,
    copier: Copier,
}

impl Decoder {
    /// A free slot (a shown one is free once the host's queue has passed its
    /// present); `None` once asked to stop.
    fn take(&self) -> Option<usize> {
        let mut ring = self.shared.ring();
        loop {
            if ring.stop {
                return None;
            }
            let released = self.copier.card.released_now();
            for slot in &mut ring.slots {
                if matches!(*slot, Slot::Leaving { after } if released >= after) {
                    *slot = Slot::Free;
                }
            }
            if let Some(i) = ring.slots.iter().position(|s| *s == Slot::Free) {
                ring.slots[i] = Slot::Filling;
                return Some(i);
            }
            ring = self.shared.wake.wait_timeout(ring, Duration::from_millis(2)).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    fn give_back(&self, slot: usize) {
        self.shared.ring().slots[slot] = Slot::Free;
    }

    /// Media Foundation started, the frames read; then the copies waited
    /// for, before Media Foundation goes (they give its frames back).
    fn run(&mut self) -> Result<(), (u64, String)> {
        let file = self.plan.video.clone().unwrap_or_default();
        let name = Path::new(&file).file_name().map_or_else(|| file.clone(), |n| n.to_string_lossy().into_owned());
        let mf = Started::new().map_err(|e| (0, format!("{name}: {e}")))?;
        let manager = manager(&mf, &self.copier.card.device).map_err(|e| (0, format!("{name}: {e}")))?;
        let read = self.read(&mf, &manager, &self.plan.dir.join(&file), &name);
        self.copier.wait(self.copier.card.sent.load(Ordering::Acquire), STOP_WAIT);
        read
    }

    fn read(&mut self, mf: &Started, manager: &IMFDXGIDeviceManager, path: &Path, name: &str) -> Result<(), (u64, String)> {
        let frames = u64::from(self.plan.frames);
        // The card's decoder, until it refuses the file's first frame (WARP has none).
        let mut on_card = true;
        for lap in 0..u64::from(self.plan.loops) {
            let first = lap * frames;
            let fail = |n: u64, e: String| (n, format!("{name}: {e}"));
            // (Each loop reads the file again from its start.)
            let mut reader = open(mf, path, on_card.then_some(manager)).map_err(|e| fail(first, e))?;
            let wanted = self.plan.size;
            let size_is = |form: &Shape| {
                (form.size == wanted)
                    .then_some(())
                    .ok_or_else(|| format!("{} x {}, video.json has {} x {}", form.size.0, form.size.1, wanted.0, wanted.1))
            };
            let mut form = shape(&reader).map_err(|e| fail(first, e))?;
            size_is(&form).map_err(|e| fail(first, e))?;
            let mut i = 0;
            while i < frames {
                let Some(slot) = self.take() else { return Ok(()) };
                let n = first + i;
                let began = Instant::now();
                let (mut flags, mut sample) = (0u32, None);
                // SAFETY: a live reader; out pointers of ours.
                let read = unsafe { reader.ReadSample(VIDEO_STREAM, 0, None, Some(&raw mut flags), None, Some(&raw mut sample)) };
                let ms = began.elapsed().as_secs_f64() * 1e3;
                if let Err(e) = read {
                    self.give_back(slot);
                    if i == 0 && on_card {
                        tracing::info!(video = %name, why = %e, "boot video: the decoder on the card refused the file; decoding it in software");
                        on_card = false;
                        reader = open(mf, path, None).map_err(|e| fail(n, e))?;
                        form = shape(&reader).map_err(|e| fail(n, e))?;
                        size_is(&form).map_err(|e| fail(n, e))?;
                        continue;
                    }
                    return Err(fail(n, format!("frame {i}: {e}")));
                }
                let flags = MF_SOURCE_READER_FLAG(flags as i32);
                if flags.0 & MF_SOURCE_READERF_ERROR.0 != 0 {
                    self.give_back(slot);
                    return Err(fail(n, format!("frame {i} could not be read")));
                }
                if flags.0 & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED.0 != 0 {
                    form = shape(&reader).map_err(|e| fail(n, e))?;
                    size_is(&form).map_err(|e| fail(n, e))?;
                }
                let end = flags.0 & MF_SOURCE_READERF_ENDOFSTREAM.0 != 0;
                let Some(sample) = sample else {
                    self.give_back(slot);
                    if end {
                        break;
                    }
                    continue;
                };
                i += 1;
                let due = {
                    let mut ring = self.shared.ring();
                    ring.decoded += 1;
                    ring.slowest_decode_ms = ring.slowest_decode_ms.max(ms);
                    ring.due
                };
                if n < due {
                    // Past due already: read (the frames after it need it), not kept.
                    self.shared.ring().passed_over += 1;
                    self.give_back(slot);
                    continue;
                }
                let copied = self.copier.copy(&sample, slot, form);
                let (value, route) = match copied {
                    Ok(done) => done,
                    Err(e) => {
                        self.give_back(slot);
                        return Err(fail(n, format!("frame {i}: {e}")));
                    }
                };
                drop(sample);
                {
                    let mut ring = self.shared.ring();
                    ring.slots[slot] = Slot::Ready { n, value };
                    ring.route.get_or_insert(route);
                }
                self.shared.wake.notify_all();
                if end {
                    break;
                }
            }
        }
        Ok(())
    }
}

fn decode(plan: Plan, card: Arc<Card>, shared: Arc<Shared>) {
    let copier = match Copier::new(card) {
        Ok(c) => c,
        Err(e) => {
            shared.ring().failed = Some((0, format!("no queue for the copies ({e})")));
            return;
        }
    };
    let mut decoder = Decoder { plan, shared: Arc::clone(&shared), copier };
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decoder.run()));
    let failed = match ran {
        Ok(Ok(())) => None,
        Ok(Err(failed)) => Some(failed),
        Err(_) => Some((0, "the decoder panicked".to_owned())),
    };
    if let Some(failed) = failed {
        let mut ring = shared.ring();
        if ring.failed.as_ref().is_none_or(|(n, _)| failed.0 < *n) {
            ring.failed = Some(failed);
        }
    }
    shared.wake.notify_all();
}

// ---- the presents' side ----

const SHADER: &str = r#"
#define RS "RootConstants(num32BitConstants=10, b0, visibility=SHADER_VISIBILITY_PIXEL), SRV(t0, visibility=SHADER_VISIBILITY_PIXEL)"
cbuffer Frame : register(b0) { uint2 at; uint2 size; uint2 src; uint pitch; uint chroma; uint chromaPitch; uint linearOut; };
ByteAddressBuffer frame : register(t0);

float4 vertex(uint i : SV_VertexID) : SV_Position {
    return float4(i == 1 ? 3.0 : -1.0, i == 2 ? -3.0 : 1.0, 0.0, 1.0);
}

float light(float v) {
    return v <= 0.04045 ? v / 12.92 : pow((v + 0.055) / 1.055, 2.4);
}

[RootSignature(RS)]
float4 pixel(float4 position : SV_Position) : SV_Target {
    uint2 p = uint2(position.xy);
    if (any(p < at) || any(p >= at + size)) return float4(0.0, 0.0, 0.0, 1.0);
    uint2 s = min((2 * (p - at) + 1) * src / (2 * size), src - 1);
    uint ya = s.y * pitch + s.x;
    float y = float((frame.Load(ya & ~3u) >> ((ya & 3u) * 8u)) & 255u);
    uint ca = chroma + (s.y / 2u) * chromaPitch + (s.x / 2u) * 2u;
    uint uv = frame.Load(ca & ~3u) >> ((ca & 2u) * 8u);
    float l = (y - 16.0) / 219.0;
    float cb = (float(uv & 255u) - 128.0) / 224.0;
    float cr = (float((uv >> 8) & 255u) - 128.0) / 224.0;
    float3 rgb = saturate(float3(l + 1.5748 * cr, l - 0.1873 * cb - 0.4681 * cr, l + 1.8556 * cb));
    if (linearOut != 0) rgb = float3(light(rgb.r), light(rgb.g), light(rgb.b));
    return float4(rgb, 1.0);
}
"#;

/// NV12 from a slot onto a back buffer of one format.
pub(super) struct Pipeline {
    root: ID3D12RootSignature,
    state: ID3D12PipelineState,
    format: DXGI_FORMAT,
}

impl Pipeline {
    pub(super) fn new(host: &Host, format: DXGI_FORMAT) -> Result<Pipeline, String> {
        if crate::host::picture::pixel_bytes(format).is_none() {
            return Err(format!("a back buffer of format {}", format.0));
        }
        let vs = crate::host::compile(SHADER, s!("vertex"), s!("vs_5_1")).map_err(|e| e.to_string())?;
        let ps = crate::host::compile(SHADER, s!("pixel"), s!("ps_5_1")).map_err(|e| e.to_string())?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        // SAFETY: shader data and the borrowed root signature live through creation.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &ps).map_err(|e| e.to_string())?;
            let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs),
                PS: code(&ps),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            desc.RTVFormats[0] = format;
            desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
            let state = host.device.CreateGraphicsPipelineState(&desc).map_err(|e| e.to_string())?;
            Ok(Pipeline { root, state, format })
        }
    }

    /// Records the draw of `frame` (a slot of `layout`) onto `back` (`out`,
    /// in the copy-destination state, and left in it), at `fit`.
    pub(super) fn draw(&self, host: &Host, list: &HostList, frame: &ID3D12Resource, layout: &Layout, back: &ID3D12Resource, fit: &Fit) {
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        list.keep(frame);
        let [luma, chroma] = layout.planes;
        let constants = [
            fit.at.0,
            fit.at.1,
            fit.size.0,
            fit.size.1,
            layout.size.0,
            layout.size.1,
            luma.Footprint.RowPitch,
            chroma.Offset as u32,
            chroma.Footprint.RowPitch,
            u32::from(self.format == DXGI_FORMAT_R16G16B16A16_FLOAT),
        ];
        let viewport = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: fit.out.0 as f32, Height: fit.out.1 as f32, MinDepth: 0.0, MaxDepth: 1.0 };
        let scissor = RECT { left: 0, top: 0, right: fit.out.0 as i32, bottom: fit.out.1 as i32 };
        let list = &list.list;
        host.output_views(|views| {
            let rtv = views.rtv(Some(back), None);
            // SAFETY: an open list; the slot's copy has run and the list keeps it.
            unsafe {
                list.ResourceBarrier(&[
                    transition(frame, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RENDER_TARGET),
                ]);
                list.SetGraphicsRootSignature(&self.root);
                list.SetPipelineState(&self.state);
                list.SetGraphicsRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                list.SetGraphicsRootShaderResourceView(1, frame.GetGPUVirtualAddress());
                list.RSSetViewports(&[viewport]);
                list.RSSetScissorRects(&[scissor]);
                list.OMSetRenderTargets(1, Some(&rtv), false, None);
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                list.DrawInstanced(3, 1, 0, 0);
                list.ResourceBarrier(&[
                    transition(back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST),
                    transition(frame, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
                ]);
            }
        });
    }
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pipeline {}

/// What a present does.
#[derive(Debug, PartialEq)]
pub(super) enum Step {
    /// Shows frame `n` (in slot `slot`).
    Show { n: u64, slot: usize },
    /// Keeps what is up.
    Keep,
    /// Over: played through, or failed (why).
    End(Option<String>),
}

/// The video file while it plays.
pub(super) struct Media {
    pub(super) plan: Plan,
    pub(super) card: Arc<Card>,
    shared: Arc<Shared>,
    decoder: Option<JoinHandle<()>>,
    /// When its first frame was shown: its clock starts there.
    began: Option<Instant>,
    /// Made at the first frame shown, for the back buffer then.
    pipeline: Option<(Pipeline, Fit)>,
    /// The slot drawn at each present.
    showing: Option<usize>,
    shown: u64,
    due: u64,
    /// The last value signalled on the host's queue.
    release: u64,
    private: Private,
}

// SAFETY: its D3D12 objects are free-threaded; the rest is plain or shared through locks.
unsafe impl Send for Media {}

impl Media {
    /// The card's ring made and the decoder started (`private`: the bytes just before).
    pub(super) fn start(host: &Host, plan: Plan, private: Private) -> Result<Media, String> {
        let card = Arc::new(Card::new(&host.device, plan.size)?);
        let shared = Arc::new(Shared {
            ring: Mutex::new(Ring {
                slots: [Slot::Free; SLOTS],
                due: 0,
                stop: false,
                failed: None,
                decoded: 0,
                passed_over: 0,
                slowest_decode_ms: 0.0,
                route: None,
            }),
            wake: Condvar::new(),
        });
        let (of_plan, of_card, of_shared) = (plan.clone(), Arc::clone(&card), Arc::clone(&shared));
        let decoder = std::thread::Builder::new()
            .name("boot video decoder".into())
            .spawn(move || decode(of_plan, of_card, of_shared))
            .map_err(|e| format!("no decoder thread ({e})"))?;
        Ok(Media { plan, card, shared, decoder: Some(decoder), began: None, pipeline: None, showing: None, shown: 0, due: 0, release: 0, private })
    }

    /// A present begins: a signal on the host's queue behind everything it
    /// was given before (the last present's list too); its value.
    pub(super) fn signal(&mut self, host: &Host) -> u64 {
        self.release += 1;
        // SAFETY: the host's queue and our fence.
        let _ = unsafe { host.queue.Signal(&self.card.released, self.release) };
        self.release
    }

    /// A present `elapsed` seconds after the first frame, whose release
    /// value is `release`: the newest frame due whose copy has run, if
    /// newer than the one up.
    pub(super) fn step(&mut self, elapsed: f64, release: u64) -> Step {
        let Some(due) = frame_at(elapsed, self.plan.fps, self.plan.total()) else {
            return Step::End(None);
        };
        self.due = due;
        let copied = self.card.copied_now();
        let mut ring = self.shared.ring();
        ring.due = due;
        if let Some((failed, _)) = &ring.failed
            && due >= *failed
        {
            return Step::End(ring.failed.take().map(|(_, why)| why));
        }
        let newest = ring
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| match *s {
                Slot::Ready { n, value } if n <= due && value <= copied => Some((n, i)),
                _ => None,
            })
            .max();
        let Some((n, slot)) = newest else { return Step::Keep };
        for (i, s) in ring.slots.iter_mut().enumerate() {
            *s = match *s {
                _ if i == slot => Slot::Shown { n },
                // Older ones on the card, never drawn: free at once.
                Slot::Ready { n: older, value } if older < n && value <= copied => Slot::Free,
                // Drawn by the presents before this one.
                Slot::Shown { .. } => Slot::Leaving { after: release },
                other => other,
            };
        }
        drop(ring);
        self.shared.wake.notify_all();
        self.showing = Some(slot);
        self.shown += 1;
        Step::Show { n, slot }
    }

    /// A present into `back` (`out` of `format`, in the copy-destination
    /// state): the frame due drawn, or the last one again. `Err`: over.
    pub(super) fn present(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, out: (u32, u32), format: DXGI_FORMAT) -> Result<(), Option<String>> {
        self.private.look();
        let release = self.signal(host);
        let elapsed = self.began.map_or(0.0, |b| b.elapsed().as_secs_f64());
        match self.step(elapsed, release) {
            Step::End(why) => return Err(why),
            Step::Keep => {}
            Step::Show { n, .. } => {
                if self.pipeline.as_ref().is_some_and(|(p, f)| (p.format, f.out) != (format, out)) {
                    return Err(Some(format!("the window changed to {} x {}", out.0, out.1)));
                }
                if self.pipeline.is_none() {
                    let pipeline = Pipeline::new(host, format).map_err(|e| Some(format!("no pipeline for it ({e})")))?;
                    self.pipeline = Some((pipeline, fit(self.plan.size, out)));
                    let route = self.shared.ring().route.map_or("?", Route::text);
                    tracing::debug!(frame = n, after_ms = elapsed * 1e3, card_bytes = self.card.bytes(), route, "boot video: first frame up");
                }
                self.began.get_or_insert_with(Instant::now);
            }
        }
        if let (Some(slot), Some((pipeline, fit))) = (self.showing, &self.pipeline) {
            pipeline.draw(host, list, &self.card.slots[slot], &self.card.layout, back, fit);
        }
        Ok(())
    }

    /// Frames shown, frames skipped (due and never shown), the slowest read and decode, the route.
    pub(super) fn counts(&self) -> (u64, u64, f64, Option<Route>) {
        let ring = self.shared.ring();
        let reached = (self.due + 1).min(self.plan.total());
        (self.shown, reached.saturating_sub(self.shown), ring.slowest_decode_ms, ring.route)
    }

    fn stop(&self) {
        self.shared.ring().stop = true;
        self.shared.wake.notify_all();
    }

    /// Over: the decoder asked to stop, one line said, and what is left to let go.
    pub(super) fn end(mut self, why: Option<String>) -> Ending {
        self.stop();
        let (shown, skipped, decode_ms, route) = self.counts();
        let passed_over = self.shared.ring().passed_over;
        let name = self.plan.name();
        let route = route.map_or("no frame decoded", Route::text);
        let card_bytes = self.card.bytes();
        match &why {
            None => {
                tracing::info!(video = %name, shown, skipped, passed_over, slowest_decode_ms = decode_ms, card_bytes, route, "boot video: played");
                super::cover::boot_ended(true);
            }
            Some(why) => {
                tracing::warn!(video = %name, shown, skipped, passed_over, slowest_decode_ms = decode_ms, card_bytes, route, why = %why, "boot video: ended early");
                super::cover::boot_ended(false);
            }
        }
        self.private.say(&name, "video file");
        Ending {
            decoder: self.decoder.take(),
            card: Some(Arc::clone(&self.card)),
            pipeline: self.pipeline.take().map(|(p, _)| p),
            after: self.release,
            left: ENDING_PRESENTS,
        }
    }
}

impl Drop for Media {
    /// The decoder stops however the video goes.
    fn drop(&mut self) {
        self.stop();
    }
}

/// The video over: kept until the decoder has stopped and the card is done with the ring.
pub(super) struct Ending {
    decoder: Option<JoinHandle<()>>,
    card: Option<Arc<Card>>,
    pipeline: Option<Pipeline>,
    /// The last release value signalled: the host's queue has passed every present that drew a frame.
    after: u64,
    left: u32,
}

// SAFETY: as `Media`.
unsafe impl Send for Ending {}

impl Ending {
    /// A present: true once everything is let go.
    pub(super) fn tick(&mut self) -> bool {
        if self.decoder.as_ref().is_some_and(JoinHandle::is_finished)
            && let Some(decoder) = self.decoder.take()
        {
            let _ = decoder.join();
        }
        self.left = self.left.saturating_sub(1);
        let idle = self.card.as_ref().is_none_or(|c| c.idle(self.after));
        if self.decoder.is_none() && idle {
            self.card = None;
            self.pipeline = None;
        } else if self.left == 0 {
            tracing::warn!("boot video: the card or the decoder did not finish; what it holds is left alone");
            std::mem::forget(self.card.take());
            std::mem::forget(self.pipeline.take());
            std::mem::forget(self.decoder.take());
        }
        self.card.is_none() && self.decoder.is_none()
    }
}

#[cfg(test)]
mod tests;
