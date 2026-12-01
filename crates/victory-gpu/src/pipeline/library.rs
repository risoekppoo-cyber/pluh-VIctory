//! Compiled host pipelines kept on disk, and the title pipelines worth
//! starting early (decision 0007, "Pipeline cache").
//!
//! 1. Every host pipeline goes into the host's pipeline library, named by
//!    a hash of all that its host description holds (the translated
//!    shaders' code, which changes when a translation does, our root
//!    signature, the graphics state). The library is saved under the cache
//!    folder; the host refuses a library of another adapter or driver, and
//!    an entry whose description differs, so neither is ever used.
//! 2. The title pipelines a run drew or dispatched with are listed by a key
//!    known when the title creates them (their shader containers and
//!    graphics state); the next run hands those to the workers at
//!    creation, during loading.
//!
//! Library calls overlap: the host documents the library as safe to use
//! from several threads ("The pipeline library is thread-safe to use, and
//! will internally synchronize as necessary", `CreatePipelineLibrary`,
//! Thread Safety), with one exception kept here: two loads of the same
//! pipeline are made one after the other ([`same_name`]). Under one lock of
//! ours for every call, the eight workers made pipelines one at a time:
//! 87 to 96 of 110 looks at each worker found it waiting for that lock
//! (run 49), and an earlier run's 2,300 pipelines, all in the library, were
//! still being loaded 46 s into the opening cutscene.
//! `VICTORY_LIBRARY_LOCK=1`: one call at a time, as before.
//!
//! The library's file is mapped, not read into memory ([`Blob`]): the host
//! keeps pointing into the bytes it was made from for as long as it lives,
//! and read into a buffer they were 1,352 MB of the process's own memory
//! for the whole run (run 60), all of it in physical memory. Mapped, the
//! pages are the file's: only those the host reads are in memory, and the
//! system can drop them without writing them anywhere. A save writes the
//! new library through a mapping of the new file in the same way (a buffer
//! of the library's size was made, filled and written out at each save).
//! `VICTORY_LIBRARY_MAP=0`: read and written through buffers, as before.
//!
//! The mapped file's handle stays open for as long as the mapping lives
//! ([`holds`]). A save renames the new library over the file this run has
//! mapped, and with the handle closed Windows then gives up the old file's
//! contents: every page of the mapping that is not in memory at that
//! moment, or leaves memory later (the trim below, or Windows taking pages
//! back), reads as zeros from then on. The host's library reads such pages
//! as stored pipelines; the driver, handed a pipeline of zeros, removes the
//! device with DXGI_ERROR_DRIVER_INTERNAL_ERROR (runs 72, 73 and 82, each
//! within 5 ms of the first library call after a save and a trim; and the
//! library run 77 saved from such pages was refused by run 78). Measured
//! with a 64 MB file written past the system's cache, mapped and replaced:
//! 16,352 of 16,384 pages read zeros with the handle closed, none with it
//! open (the test below). `VICTORY_LIBRARY_HANDLE=0`: closed, as before.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, MutexGuard, OnceLock, RwLock, TryLockError};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{HSTRING, Interface, PCWSTR};

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the pipeline library and the early list in `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder the library is kept in.
pub(super) fn folder() -> Option<PathBuf> {
    DIR.get().cloned()
}

/// Host pipelines created, loaded from the library, and title pipelines
/// started at creation, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);
pub(crate) static EARLY: AtomicU64 = AtomicU64::new(0);
/// For the memory lines: the bytes of the library's file, kept in memory
/// while the library lives, and the bytes the last save wrote (a buffer of
/// that size is made, filled and written every time pipelines were added,
/// at most every 20 s).
pub(crate) static BLOB: AtomicU64 = AtomicU64::new(0);
pub(crate) static SAVED: AtomicU64 = AtomicU64::new(0);

/// Whether the library's file is mapped ([`Blob`]) and saved through a
/// mapping. On by default; `VICTORY_LIBRARY_MAP=0` uses buffers, as before.
fn mapped() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_MAP").is_none_or(|v| v != "0"))
}

/// Whether the mapped library file's handle is kept open while it is
/// mapped (see the module's notes: without it a save in the same run turns
/// the mapping's pages into zeros as they leave memory). On by default;
/// `VICTORY_LIBRARY_HANDLE=0` closes it after mapping, as before.
fn holds() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_HANDLE").is_none_or(|v| v != "0"))
}

/// A whole file mapped into memory: read-only (the library's file) or
/// writable (the file a save fills). Unmapped when dropped.
struct Mapped {
    at: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    /// The file, for a mapping made by [`Mapped::open`] ([`holds`]): open
    /// until after the view is unmapped, so that the file a rename took
    /// the name from keeps its contents for the view.
    _file: Option<std::fs::File>,
}

impl Mapped {
    /// Maps `file` (`len` bytes, not zero) for reading, or for reading and
    /// writing.
    fn map(file: &std::fs::File, len: usize, write: bool) -> Option<Mapped> {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, FILE_MAP_WRITE, MapViewOfFile, PAGE_READONLY, PAGE_READWRITE,
        };
        if len == 0 {
            return None;
        }
        // SAFETY: a file we hold open; the view keeps the file's pages
        // after the mapping object and the file are closed.
        let at = unsafe {
            let mapping = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                if write { PAGE_READWRITE } else { PAGE_READONLY },
                0,
                0,
                std::ptr::null(),
            );
            if mapping.is_null() {
                return None;
            }
            let at = MapViewOfFile(mapping, if write { FILE_MAP_WRITE } else { FILE_MAP_READ }, 0, 0, 0);
            CloseHandle(mapping);
            at
        };
        (!at.Value.is_null()).then_some(Mapped { at, len, _file: None })
    }

    /// The file at `path`, mapped for reading; `None` if it is not there,
    /// is empty or cannot be mapped.
    fn open(path: &std::path::Path) -> Option<Mapped> {
        Mapped::open_holding(path, holds())
    }

    /// As [`Mapped::open`]; `hold` says whether the file stays open with
    /// the mapping.
    fn open_holding(path: &std::path::Path, hold: bool) -> Option<Mapped> {
        // Opened as the standard library opens a file to read: others may
        // read, write, rename and delete it meanwhile, so a save still
        // renames the new library over this one.
        let file = std::fs::File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        let mut mapped = Mapped::map(&file, len, false)?;
        if hold {
            mapped._file = Some(file);
        }
        Some(mapped)
    }

    /// A new file of `len` bytes at `path` (replacing what is there),
    /// mapped for writing.
    fn create(path: &std::path::Path, len: usize) -> Option<Mapped> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .ok()?;
        file.set_len(len as u64).ok()?;
        Mapped::map(&file, len, true)
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the view holds `len` readable bytes until dropped.
        unsafe { std::slice::from_raw_parts(self.at.Value.cast(), self.len) }
    }

    /// Only for a view made by [`Mapped::create`].
    fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: a writable view of `len` bytes, ours alone.
        unsafe { std::slice::from_raw_parts_mut(self.at.Value.cast(), self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        // SAFETY: our view.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.at) };
    }
}

/// The bytes a library is made from: the host reads them for as long as
/// the library lives, so they are kept beside it.
enum Blob {
    /// No file (an empty library).
    None,
    /// The file read into memory (`VICTORY_LIBRARY_MAP=0`, tests, or a file
    /// that could not be mapped).
    Held(Vec<u8>),
    /// The file itself, mapped.
    Mapped(Mapped),
}

impl Blob {
    /// The library file in `dir`: a library a save left beside it
    /// ([`NEXT_FILE`]) takes its place first.
    fn of(dir: &std::path::Path) -> Blob {
        let path = dir.join(LIBRARY_FILE);
        let next = dir.join(NEXT_FILE);
        if next.exists() && std::fs::rename(&next, &path).is_err() {
            tracing::warn!("the host pipeline library saved last could not take the old one's place");
        }
        if mapped()
            && let Some(file) = Mapped::open(&path)
        {
            return Blob::Mapped(file);
        }
        match std::fs::read(&path) {
            Ok(bytes) if !bytes.is_empty() => Blob::Held(bytes),
            _ => Blob::None,
        }
    }

    fn bytes(&self) -> &[u8] {
        match self {
            Blob::None => &[],
            Blob::Held(bytes) => bytes,
            Blob::Mapped(file) => file.bytes(),
        }
    }
}

/// The mapped library file's view (address, bytes; 0: not mapped), when a
/// pipeline was last loaded from the library (`crate::host::now_ms`), and
/// whether the view's pages were let go since ([`trim`]).
static VIEW: [std::sync::atomic::AtomicUsize; 2] = [const { std::sync::atomic::AtomicUsize::new(0) }; 2];
static LOADED_AT: AtomicU64 = AtomicU64::new(0);
static TRIMMED: AtomicBool = AtomicBool::new(false);
/// The bytes of the view let go so far, for the memory line.
pub(crate) static TRIMMED_BYTES: AtomicU64 = AtomicU64::new(0);
/// When the view's pages were last let go (`crate::host::now_ms`), and how
/// often and when a save of this run last renamed a new library over the
/// mapped file: for [`removal_note`].
static TRIMMED_AT: AtomicU64 = AtomicU64::new(0);
static REPLACED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The library calls running now: thread, what (load, make, store,
/// serialise), the pipeline, and since when (`crate::host::now_us`).
static CALLS: Mutex<Vec<(u32, &'static str, String, u64)>> = Mutex::new(Vec::new());

thread_local! {
    /// The pipeline this thread is making (its shaders), for [`CALLS`].
    static LABEL: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// Whether the pipeline this thread makes skips the library due to
    /// unordered static samplers ([`with_static_samplers`]).
    static STATIC_SAMPLERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While the guard lives, pipelines made on this thread skip the library when
/// `samplers` is true unless `VICTORY_LIBRARY_STATIC_SAMPLERS=1`.
///
/// With deterministic static-sampler ordering on (`VICTORY_SAMPLER_ORDER`
/// default ON), PSOs are keyed by their `(epoch, slots)` hash in
/// `static_samplers` and stored safely unless `VICTORY_LIBRARY_STATIC_SAMPLERS=0`
/// or `VICTORY_STATIC_SAMPLER_TABLE=bypass`.
pub(crate) fn with_static_samplers(samplers: bool) -> StaticSamplers {
    StaticSamplers(STATIC_SAMPLERS.replace(samplers && !static_samplers_kept()))
}

/// Restores the thread-local static-sampler library skip flag on drop.
pub(crate) struct StaticSamplers(bool);

impl Drop for StaticSamplers {
    fn drop(&mut self) {
        STATIC_SAMPLERS.set(self.0);
    }
}

/// `VICTORY_LIBRARY_STATIC_SAMPLERS=1`: keep static-sampler pipelines in the
/// library even when ordered priming is disabled.
fn static_samplers_kept() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_LIBRARY_STATIC_SAMPLERS").is_some_and(|v| v == "1")
    })
}

/// `VICTORY_LIBRARY_STATIC_SAMPLERS=0`: skip the pipeline library for
/// static-sampler pipelines even when ordered priming is enabled (still primed
/// for NVIDIA's driver disk cache).
pub(super) fn static_samplers_excluded() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        std::env::var_os("VICTORY_LIBRARY_STATIC_SAMPLERS").is_some_and(|v| v == "0")
    })
}

/// Names the pipeline this thread makes next.
pub(crate) fn label(text: String) {
    LABEL.with(|l| *l.borrow_mut() = text);
}

/// A library call of this thread, listed in [`CALLS`] until dropped.
struct Call(u32, u64);

fn call(what: &'static str, name: &str) -> Call {
    let (thread, since) = (crate::host::thread_id(), crate::host::now_us());
    let label = LABEL.with(|l| l.borrow().clone());
    CALLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((thread, what, format!("{name} {label}"), since));
    Call(thread, since)
}

impl Drop for Call {
    fn drop(&mut self) {
        CALLS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|c| (c.0, c.3) != (self.0, self.1));
    }
}

/// For the report when the host device is removed: the library calls
/// running at that moment, whether this run replaced the mapped file and
/// let its pages go, and how many pages of the mapping read as zeros now.
/// A library holds no page of zeros (the 259 MB one of run 83 has no run of
/// 2,048 zero bytes): each such page is one whose contents were lost (see
/// the module's notes), and a pipeline stored there is what the driver was
/// handed.
pub(crate) fn removal_note() -> String {
    use std::fmt::Write;
    let now = crate::host::now_us();
    let mut text = String::from("pipeline library: ");
    {
        let calls = CALLS.lock().unwrap_or_else(|e| e.into_inner());
        if calls.is_empty() {
            text.push_str("no call running");
        }
        for (i, (thread, what, name, since)) in calls.iter().enumerate() {
            let _ = write!(
                text,
                "{}{what} of {name} running for {:.1} ms on thread {thread}",
                if i == 0 { "" } else { ", " },
                now.saturating_sub(*since) as f64 / 1000.0
            );
        }
    }
    let Some(lib) = library() else {
        text.push_str("; no pipeline library");
        return text;
    };
    let Ok(inner) = lib.inner.try_read() else {
        text.push_str("; its file is being saved or compacted");
        return text;
    };
    let Blob::Mapped(file) = &inner._blob else {
        text.push_str("; its file is not mapped");
        return text;
    };
    let len = file.len;
    let ago = |ms: u64| crate::host::now_ms().saturating_sub(ms) as f64 / 1000.0;
    let _ = write!(
        text,
        "; its file is mapped ({len} bytes), the handle {}",
        if holds() { "kept open" } else { "closed (VICTORY_LIBRARY_HANDLE=0)" }
    );
    match REPLACED[0].load(Ordering::Relaxed) {
        0 => text.push_str("; this run has not replaced the file"),
        n => {
            let _ = write!(
                text,
                "; this run replaced the file under the mapping {n} times, last {:.1} s ago",
                ago(REPLACED[1].load(Ordering::Relaxed))
            );
        }
    }
    if TRIMMED_BYTES.load(Ordering::Relaxed) > 0 {
        let _ = write!(text, "; its pages were last let go {:.1} s ago", ago(TRIMMED_AT.load(Ordering::Relaxed)));
    }
    // Within two seconds: pages not in memory come from the disk.
    let started = std::time::Instant::now();
    let bytes = file.bytes();
    let (mut zero, mut looked, mut first) = (0u64, 0u64, None);
    for (n, page) in bytes.chunks(4096).enumerate() {
        if n % 4096 == 0 && started.elapsed() > std::time::Duration::from_secs(2) {
            break;
        }
        looked += 1;
        if page.iter().all(|&b| b == 0) {
            zero += 1;
            if first.is_none() {
                first = Some(n);
            }
        }
    }
    let _ = write!(text, "; {zero} of the {looked} pages looked at read as zeros now");
    if let Some(first) = first {
        let _ = write!(text, " (the first is page {first}): the library's contents were lost there");
    }
    text
}

/// Lets the mapped library file's pages go from the process's memory once
/// no pipeline has been loaded for ten seconds. The host reads nearly the
/// whole file while the early pipelines load (run 65: all 1,490 MB of it
/// were in the process's memory a minute in, and 1,300 MB still at the
/// end, on a PC with 2 GB free); after that it reads the file again only
/// when a new pipeline loads. Pages let go stay in Windows' file cache
/// while nothing else wants the memory, and come back on the next read.
/// Called once a second by the sweep; does its work on a thread of its own
/// (hundreds of thousands of pages), once after each burst of loads.
/// `VICTORY_LIBRARY_TRIM=0`: the pages stay until Windows takes them.
pub(crate) fn trim() {
    static ON: OnceLock<bool> = OnceLock::new();
    let at = VIEW[0].load(Ordering::Relaxed);
    if at == 0
        || TRIMMED.load(Ordering::Relaxed)
        || !*ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_TRIM").is_none_or(|v| v != "0"))
    {
        return;
    }
    let quiet_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
    if crate::host::now_ms() < LOADED_AT.load(Ordering::Relaxed) + quiet_ms
        || TRIMMED.swap(true, Ordering::Relaxed)
    {
        return;
    }
    let Some(lib) = library() else {
        TRIMMED.store(false, Ordering::Relaxed);
        return;
    };
    let work = move || {
        // Hold a read lock so compaction cannot unmap the view during VirtualUnlock.
        let Ok(inner) = lib.inner.try_read() else {
            TRIMMED.store(false, Ordering::Relaxed);
            return;
        };
        let Blob::Mapped(file) = &inner._blob else {
            return;
        };
        let len = file.len;
        // SAFETY: `inner` keeps the mapping alive for the duration of the call.
        // Unlocking pages that are not locked fails, as expected, and takes
        // them out of the working set: the documented way to let pages of a
        // mapped file go.
        unsafe { windows_sys::Win32::System::Memory::VirtualUnlock(file.at.Value, len) };
        TRIMMED_BYTES.fetch_add(len as u64, Ordering::Relaxed);
        TRIMMED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
        crate::host::trail(|| format!("pipeline library: the mapped file's pages let go from memory ({len} bytes)"));
    };
    if std::thread::Builder::new().name("victory-library-trim".into()).spawn(work).is_err() {
        TRIMMED.store(false, Ordering::Relaxed);
    }
}

struct Inner {
    library: ID3D12PipelineLibrary1,
    /// The blob the library was made from: declared after `library` so the
    /// COM object drops before the backing buffer/mapping.
    _blob: Blob,
}

struct Library {
    /// Loads and stores share a read lock; serialising and compaction take
    /// the write lock alone so the size the library asks for matches when it
    /// is written out and compaction can safely replace the mapped blob.
    inner: RwLock<Inner>,
    /// Pipelines stored since the last save.
    added: AtomicU64,
}

// Pipelines made while a snapshot holds the write lock. The next save
// stores them before serializing. LIVE already holds these same objects.
static DEFERRED: LazyLock<Mutex<HashMap<String, (HSTRING, ID3D12PipelineState)>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn defer_pipeline_store() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_DEFER_STORE").is_some_and(|v| v == "1"))
        && !serialize_calls()
}

fn new_pipelines(library: &Library) -> bool {
    library.added.load(Ordering::Relaxed) != 0
        || defer_pipeline_store() && !DEFERRED.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

// SAFETY: D3D12 objects are free-threaded, and the library synchronises
// its own calls (see the module's notes); what it does not, two loads of
// one name, is serialised by `same_name`.
unsafe impl Send for Library {}
// SAFETY: as above; the other fields are an atomic and a lock.
unsafe impl Sync for Library {}

/// Every unique pipeline this run loaded or made, by name: what a library
/// grown past its limit keeps ([`compact_with`]).
static LIVE: LazyLock<Mutex<HashMap<String, (HSTRING, ID3D12PipelineState)>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Keeps `pso` for a bounded compaction.
fn live(name: &str, wide: HSTRING, pso: &ID3D12PipelineState) {
    let mut map = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(name.to_owned()).or_insert_with(|| (wide, pso.clone()));
}

/// Held by a load of the pipeline named `name`: loads of the same name
/// wait for each other (the host's one exception to the library's thread
/// safety: such a load may change that pipeline's entry). Names share 64
/// locks, so two different names seldom wait.
fn same_name(name: &str) -> MutexGuard<'static, ()> {
    static LOADING: [Mutex<()>; 64] = [const { Mutex::new(()) }; 64];
    let at = name.bytes().fold(0usize, |h, b| h.wrapping_mul(31).wrapping_add(usize::from(b)));
    LOADING[at % LOADING.len()].lock().unwrap_or_else(|e| e.into_inner())
}

fn serialize_calls() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIBRARY_LOCK").is_some_and(|v| v == "1"))
}

/// With `VICTORY_LIBRARY_LOCK=1`: held by every library call, as before.
fn one_call() -> Option<MutexGuard<'static, ()>> {
    static CALLING: Mutex<()> = Mutex::new(());
    serialize_calls().then(|| CALLING.lock().unwrap_or_else(|e| e.into_inner()))
}

const LIBRARY_FILE: &str = "host-pipelines.bin";
/// A saved library that could not replace [`LIBRARY_FILE`] while this run
/// had it mapped (a system that refuses to replace a mapped file): the next
/// start renames it over the library first ([`Blob::of`]).
const NEXT_FILE: &str = "host-pipelines.next";
const EARLY_FILE: &str = "early-pipelines.txt";
/// Title pipelines listed for an early start, at most.
const EARLY_MAX: usize = 100_000;

fn library() -> Option<&'static Library> {
    static LIBRARY: OnceLock<Option<Library>> = OnceLock::new();
    LIBRARY
        .get_or_init(|| {
            // To measure what the library saves over the driver's own cache.
            if std::env::var_os("VICTORY_NO_PIPELINE_LIBRARY").is_some_and(|v| v != "0") {
                tracing::warn!("VICTORY_NO_PIPELINE_LIBRARY: host pipelines are created, not loaded");
                return None;
            }
            let device = crate::host::host()?.device.cast::<ID3D12Device1>().ok()?;
            let blob = DIR.get().map_or(Blob::None, |d| Blob::of(d));
            let library = open(&device, blob);
            if library.is_none() {
                tracing::warn!("no host pipeline library: pipelines are not kept");
            } else if DIR.get().is_some() {
                keep_saving();
            }
            library
        })
        .as_ref()
}

/// An empty pipeline library: `CreatePipelineLibrary` with a null blob of
/// length 0. Through the vtable, because `CreatePipelineLibrary(&[])` passes a
/// non-null pointer with length 0, which vkd3d-proton refuses.
fn empty(device: &ID3D12Device1) -> windows::core::Result<ID3D12PipelineLibrary1> {
    let mut out = std::ptr::null_mut();
    // SAFETY: the method's own arguments; a null blob of length 0 makes an
    // empty library.
    unsafe {
        (Interface::vtable(device).CreatePipelineLibrary)(
            Interface::as_raw(device),
            std::ptr::null(),
            0,
            &ID3D12PipelineLibrary::IID,
            &mut out,
        )
        .ok()?;
        ID3D12PipelineLibrary::from_raw(out).cast()
    }
}

/// The library in `blob`, or an empty one if the host rejects the blob (an
/// adapter or driver change, damage).
fn open(device: &ID3D12Device1, blob: Blob) -> Option<Library> {
    let make = |bytes: &[u8]| -> windows::core::Result<ID3D12PipelineLibrary1> {
        // SAFETY: the bytes outlive the library (kept beside it).
        unsafe {
            device.CreatePipelineLibrary::<ID3D12PipelineLibrary>(bytes)?.cast()
        }
    };
    if !blob.bytes().is_empty() {
        match make(blob.bytes()) {
            Ok(library) => {
                let bytes = blob.bytes().len();
                BLOB.store(bytes as u64, Ordering::Relaxed);
                tracing::info!(bytes, mapped = matches!(blob, Blob::Mapped(_)), "host pipeline library loaded");
                if let Blob::Mapped(file) = &blob {
                    VIEW[1].store(file.len, Ordering::Relaxed);
                    VIEW[0].store(file.at.Value as usize, Ordering::Relaxed);
                    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
                }
                return Some(Library {
                    inner: RwLock::new(Inner { library, _blob: blob }),
                    added: AtomicU64::new(0),
                });
            }
            Err(e) => tracing::info!(error = %e, "host pipeline library rejected; starting an empty one"),
        }
    } else {
        tracing::info!("no host pipeline library yet; starting an empty one");
    }
    // The rejected bytes are let go (a mapped file is unmapped) before the
    // empty library is made: nothing reads them any more.
    drop(blob);
    // An empty library is asked for with a null blob: an empty Rust slice has
    // a dangling, non-null pointer, and vkd3d-proton refuses a non-null blob
    // of length 0 with E_INVALIDARG (Marvisak/VIctory#1722).
    let library = match empty(device) {
        Ok(library) => library,
        Err(e) => {
            tracing::info!(error = %e, "empty host pipeline library refused");
            return None;
        }
    };
    Some(Library {
        inner: RwLock::new(Inner { library, _blob: Blob::None }),
        added: AtomicU64::new(0),
    })
}

/// The library file's size limit without `VICTORY_PIPELINE_LIBRARY_MB`:
/// about three times what ~2,700 bound pipelines take (~90 KB each).
const DEFAULT_LIMIT_MB: usize = 768;

/// Parses `VICTORY_PIPELINE_LIBRARY_MB`: `0` disables the limit (`None`),
/// unset or unparseable falls back to [`DEFAULT_LIMIT_MB`], positive values
/// scale to bytes.
fn parse_limit_mb(value: Option<&str>) -> Option<usize> {
    match value.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(0) => None,
        Some(mb) => mb.checked_shl(20),
        None => Some(DEFAULT_LIMIT_MB << 20),
    }
}

fn limit_bytes() -> Option<usize> {
    static LIMIT: OnceLock<Option<usize>> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let limit = parse_limit_mb(std::env::var("VICTORY_PIPELINE_LIBRARY_MB").ok().as_deref());
        if let Some(bytes) = limit {
            tracing::info!(
                limit_mb = bytes >> 20,
                "host pipeline library size limit (VICTORY_PIPELINE_LIBRARY_MB=0: none)"
            );
        } else {
            tracing::info!("host pipeline library size limit disabled (VICTORY_PIPELINE_LIBRARY_MB=0)");
        }
        limit
    })
}

/// Replaces a library grown past `limit` (entries from older translators,
/// builds, or checkouts sharing the cache folder accumulate because D3D12
/// never removes entries) by a fresh library holding only `live`.
/// Returns `Some(kept)` when compacted, `None` if untouched or empty.
fn compact_with(
    device: &ID3D12Device1,
    inner: &mut Inner,
    limit: usize,
    live: &[(HSTRING, ID3D12PipelineState)],
    update_global_view: bool,
) -> Option<u64> {
    // SAFETY: a plain query on a live library.
    let before = unsafe { inner.library.GetSerializedSize() };
    if before <= limit || live.is_empty() {
        return None;
    }
    let fresh = match empty(device) {
        Ok(fresh) => fresh,
        Err(e) => {
            tracing::warn!(error = %e, "host pipeline library not compacted");
            return None;
        }
    };
    let kept = live
        .iter()
        // SAFETY: live pipelines under names of their own.
        .filter(|(name, pso)| unsafe { fresh.StorePipeline(PCWSTR(name.as_ptr()), pso) }.is_ok())
        .count();
    // Drop the old library COM object BEFORE dropping `_blob` so the backing
    // mapping outlives every library call on it.
    inner.library = fresh;
    if update_global_view {
        VIEW[0].store(0, Ordering::Relaxed);
        VIEW[1].store(0, Ordering::Relaxed);
        TRIMMED.store(false, Ordering::Relaxed);
    }
    inner._blob = Blob::None;
    // SAFETY: a plain query on a live library.
    let after = unsafe { inner.library.GetSerializedSize() };
    if update_global_view {
        BLOB.store(after as u64, Ordering::Relaxed);
    }
    tracing::info!(
        before,
        after,
        kept,
        of = live.len(),
        limit,
        "host pipeline library over its limit: only this run's pipelines kept"
    );
    Some(kept as u64)
}

/// A pipeline's name in the library: the hash of what its host
/// description holds.
pub(crate) fn name(kind: &str, root: &[u8], code: &[&[u8]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().copied()).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    if let super::static_samplers::Cache::Ordered(id) = super::static_samplers::current() {
        h.update(b"static sampler slots v1");
        h.update(&id);
    }
    h.finalize().to_hex()[..32].to_owned()
}

fn store_pipeline(library: &Library, inner: &Inner, name: &str, wide: &HSTRING, pso: &ID3D12PipelineState) {
    let _call = call("store", name);
    // SAFETY: a live pipeline. A duplicate name is refused by D3D12.
    if unsafe { inner.library.StorePipeline(PCWSTR(wide.as_ptr()), pso) }.is_ok() {
        library.added.fetch_add(1, Ordering::Relaxed);
    }
}

/// The pipeline named `name`: loaded from the library by `load` if it is
/// there with the same description, else made by `create` and stored.
pub(crate) fn pipeline(
    name: &str,
    load: impl FnOnce(&ID3D12PipelineLibrary1, PCWSTR) -> windows::core::Result<ID3D12PipelineState>,
    create: impl FnOnce() -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    let create = || {
        let began = std::time::Instant::now();
        let result = create();
        if result.is_ok() {
            COMPILE_TIME.set(Some(COMPILE_TIME.get().unwrap_or_default() + began.elapsed()));
        }
        result
    };
    let wide = HSTRING::from(name);
    let eligible = !STATIC_SAMPLERS.get()
        && super::static_samplers::current() != super::static_samplers::Cache::Bypass;
    let Some(library) = eligible.then(library).flatten() else {
        MADE.fetch_add(1, Ordering::Relaxed);
        return create();
    };
    let began = std::time::Instant::now();
    let loaded = {
        let _all = one_call();
        let _one = same_name(name);
        let inner = library.inner.read().unwrap_or_else(|e| e.into_inner());
        let _call = call("load", name);
        load(&inner.library, PCWSTR(wide.as_ptr()))
    };
    // The load read the library's file (see `trim`).
    LOADED_AT.store(crate::host::now_ms(), Ordering::Relaxed);
    TRIMMED.store(false, Ordering::Relaxed);
    let refused = match loaded {
        Ok(pso) => {
            LOADED.fetch_add(1, Ordering::Relaxed);
            live(name, wide, &pso);
            crate::host::trail(|| {
                let label = LABEL.with(|l| l.borrow().clone());
                format!("pipeline library: loaded {label} in {:.1} ms", began.elapsed().as_secs_f64() * 1e3)
            });
            return Ok(pso);
        }
        Err(e) => e,
    };
    // Compiled outside any lock: compiles take up to seconds.
    let pso = {
        let _call = call("make", name);
        create()?
    };
    MADE.fetch_add(1, Ordering::Relaxed);
    crate::host::trail(|| {
        let label = LABEL.with(|l| l.borrow().clone());
        format!(
            "pipeline library: made {label} in {:.1} ms (the library did not load it: {refused})",
            began.elapsed().as_secs_f64() * 1e3
        )
    });
    if defer_pipeline_store() {
        // Based on Vilocity's deferred PSO saves. Interrupted compiles can
        // return the usable pipeline immediately while the snapshot finishes.
        let inner = match library.inner.try_read() {
            Ok(inner) => inner,
            Err(TryLockError::Poisoned(inner)) => inner.into_inner(),
            Err(TryLockError::WouldBlock) => {
                live(name, wide.clone(), &pso);
                DEFERRED.lock().unwrap_or_else(|e| e.into_inner())
                    .entry(name.to_owned()).or_insert_with(|| (wide, pso.clone()));
                return Ok(pso);
            }
        };
        store_pipeline(library, &inner, name, &wide, &pso);
    } else {
        let _all = one_call();
        let inner = library.inner.read().unwrap_or_else(|e| e.into_inner());
        store_pipeline(library, &inner, name, &wide, &pso);
    }
    live(name, wide, &pso);
    Ok(pso)
}

/// Minimum newly added host pipelines that justify a periodic checkpoint even
/// while background compilation is still active (e.g. cold BVH/RT warming), so
/// a timed-out or stopped session does not lose hundreds of compiled PSOs.
const PERIODIC_SAVE_MIN_ADDED: u64 = 64;

fn should_periodic_save(waiting: u64, pending_added: u64) -> bool {
    waiting == 0 || pending_added >= PERIODIC_SAVE_MIN_ADDED
}

/// Saves while no pipeline is waiting to be made — or once at least
/// [`PERIODIC_SAVE_MIN_ADDED`] new pipelines have been stored during a long
/// compile wave — at most every [`SAVE_EVERY`] (a thread of its own, started
/// with the library), so that pipelines made in play are kept even if the run
/// is killed before clean shutdown.
fn keep_saving() {
    let _ = std::thread::Builder::new()
        .name("victory-pipeline-saver".into())
        .spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(10));
            let pending_added = library().map_or(0, |l| l.added.load(Ordering::Relaxed));
            if should_periodic_save(super::make::waiting(), pending_added) {
                save(false);
            }
        });
}

/// The least time between two non-forced saves.
const SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(45);

/// Whether non-forced pipeline library saves run on a dedicated background
/// thread (`VICTORY_ASYNC_PSO_SAVE=1`; off by default). Forced shutdown saves
/// (`save(true)`) always stay synchronous.
fn async_save() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASYNC_PSO_SAVE").is_some_and(|v| v == "1"))
}

/// Writes the library and the early list if either changed and [`SAVE_EVERY`]
/// has passed (or `now`). Forced saves (`now == true`, e.g. shutdown) always
/// run synchronously before returning.
pub(crate) fn save(now: bool) {
    save_inner(now, now);
}

/// The synchronous idle saver checkpoints a completed batch immediately.
/// The background saver coalesces bursts into one snapshot per interval.
/// Serializing takes an exclusive library lock even on a background thread.
pub(crate) fn save_idle(immediate: bool) {
    save_inner(immediate && !async_save(), false);
}

fn save_inner(force_now: bool, sync_only: bool) {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static BUSY: AtomicBool = AtomicBool::new(false);
    let (Some(dir), Some(library)) = (DIR.get(), library()) else { return };
    let background = async_save() && !sync_only;
    if !USED_CHANGED.load(Ordering::Relaxed) && !new_pipelines(library) {
        return;
    }
    if background && BUSY.load(Ordering::Acquire) {
        return;
    }
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        if !force_now && last.is_some_and(|t| t.elapsed() < SAVE_EVERY) {
            return;
        }
        *last = Some(std::time::Instant::now());
    }
    // One bounded background writer; forced shutdown saves stay synchronous.
    if background {
        if BUSY.swap(true, Ordering::AcqRel) {
            return;
        }
        if std::thread::Builder::new()
            .name("victory-pso-save".into())
            .spawn(move || {
                struct Done;
                impl Drop for Done {
                    fn drop(&mut self) {
                        BUSY.store(false, Ordering::Release);
                    }
                }
                let _done = Done;
                save_files(dir, library);
            })
            .is_ok()
        {
            return;
        }
        BUSY.store(false, Ordering::Release);
    }
    save_files(dir, library);
}

fn save_files(dir: &std::path::Path, library: &Library) {
    static SAVE_IO: Mutex<()> = Mutex::new(());
    // Serialize through serialize, rename and list writes so concurrent saver,
    // async, and shutdown saves never race on the staging file or overwrite a
    // newer snapshot with an older one.
    let _io = SAVE_IO.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(error = %e, "host pipeline library not saved");
        return;
    }
    // Per-process staging file so checkouts sharing the cache folder do not collide.
    let tmp = dir.join(format!("{LIBRARY_FILE}.tmp-{}", std::process::id()));
    // The bytes of the library written to `tmp`; 0 when no pipeline was
    // added: the library on disk is then what it was, and only the early
    // list is written (a title pipeline first drawn with wrote all 1,352 MB
    // of the library again: run 60's second save).
    let bytes = {
        let _all = one_call();
        // Exclusive lock during compaction and serialise: no store or load
        // runs while the library is compacted or its size is queried and written.
        let mut inner = library.inner.write().unwrap_or_else(|e| e.into_inner());
        if defer_pipeline_store() {
            let deferred = std::mem::take(&mut *DEFERRED.lock().unwrap_or_else(|e| e.into_inner()));
            for (name, (wide, pso)) in deferred {
                store_pipeline(library, &inner, &name, &wide, &pso);
            }
        }
        let added = library.added.load(Ordering::Relaxed);
        if !USED_CHANGED.swap(false, Ordering::Relaxed) && added == 0 {
            return;
        }
        if added == 0 {
            0
        } else {
            if let Some(limit) = limit_bytes()
                && let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok())
            {
                let live: Vec<_> = LIVE
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .values()
                    .cloned()
                    .collect();
                let _ = compact_with(&device, &mut inner, limit, &live, true);
            }
            // SAFETY: a plain query.
            let size = unsafe { inner.library.GetSerializedSize() };
            let _call = call("serialise", "the whole library");
            if let Err(e) = serialise(&inner.library, &tmp, size) {
                tracing::warn!(error = %e, "host pipeline library not serialised");
                let _ = std::fs::remove_file(&tmp);
                return;
            }
            library.added.store(0, Ordering::Relaxed);
            SAVED.store(size as u64, Ordering::Relaxed);
            size
        }
    };
    // Through `used`: a process that asked for none yet (`victory shaders`)
    // must not write the earlier runs' list over with nothing.
    let used: Vec<String> = used().iter().flatten().cloned().collect();
    let library_written = if bytes > 0 { replace_library(dir, &tmp) } else { Ok(()) };
    if bytes > 0 && library_written.is_ok() {
        // In place unless the system refused and the new one waits beside it.
        let in_place = !dir.join(NEXT_FILE).exists();
        if in_place && VIEW[0].load(Ordering::Relaxed) != 0 {
            REPLACED[1].store(crate::host::now_ms(), Ordering::Relaxed);
            REPLACED[0].fetch_add(1, Ordering::Relaxed);
        }
        crate::host::trail(|| {
            format!(
                "pipeline library: saved {bytes} bytes, {}",
                if in_place { "renamed over the library's file" } else { "left beside the library's file for the next start" }
            )
        });
    }
    let slow: Vec<String> = slow_ones().iter().flatten().map(|(key, ms)| format!("{key} {ms}")).collect();
    let written = library_written
        .and_then(|()| write_atomically(&dir.join(SLOW_FILE), slow.join("\n").as_bytes()))
        .and_then(|()| write_atomically(&dir.join(EARLY_FILE), used.join("\n").as_bytes()));
    match written {
        Ok(()) => tracing::info!(
            bytes,
            background_writer = std::thread::current().name() == Some("victory-pso-save"),
            early = used.len(),
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipeline library saved"
        ),
        Err(e) => tracing::warn!(error = %e, "host pipeline library not saved"),
    }
}

/// Writes the library's `size` serialised bytes to the file `tmp`: through
/// a mapping of that file, so that the bytes are the file's pages and not
/// 1.3 GB more of the process's own memory for the seconds a save takes;
/// through a buffer where the file cannot be mapped (and with
/// `VICTORY_LIBRARY_MAP=0`).
fn serialise(library: &ID3D12PipelineLibrary1, tmp: &std::path::Path, size: usize) -> std::io::Result<()> {
    let failed = |e: windows::core::Error| std::io::Error::other(e.to_string());
    if mapped()
        && let Some(mut file) = Mapped::create(tmp, size)
    {
        // SAFETY: a buffer of the size the library asks for.
        return unsafe { library.Serialize(file.bytes_mut()) }.map_err(failed);
    }
    let mut bytes = vec![0u8; size];
    // SAFETY: a buffer of the size the library asks for.
    unsafe { library.Serialize(&mut bytes) }.map_err(failed)?;
    std::fs::write(tmp, &bytes)
}

/// Renames the written library `tmp` over the library's file in `dir`. This
/// run may have that file mapped: Windows 11 replaces a mapped file, and
/// the mapping goes on reading the old one for as long as a handle on it
/// is open ([`holds`]; with none, only the pages in memory at that moment
/// stay: the rest read as zeros). Where a system refuses, the new library
/// is left beside it as [`NEXT_FILE`] for the next start.
fn replace_library(dir: &std::path::Path, tmp: &std::path::Path) -> std::io::Result<()> {
    std::fs::rename(tmp, dir.join(LIBRARY_FILE)).or_else(|_| std::fs::rename(tmp, dir.join(NEXT_FILE)))
}

/// Writes `bytes` to a temporary file beside `path`, then renames it over
/// `path`: a reader never sees a part. Serialised so concurrent worker and
/// shutdown saves do not race on the same staging file or target rename.
pub(super) fn write_atomically(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::sync::atomic::AtomicU64;
    static WRITING: Mutex<()> = Mutex::new(());
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let _guard = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(format!(".tmp-{}-{n}", std::process::id()));
    let tmp = path.with_file_name(name);
    let res = std::fs::write(&tmp, bytes).and_then(|()| std::fs::rename(&tmp, path));
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// How long each title pipeline that took long to make took, in ms (beside
/// the early list; a key may be there more than once).
const SLOW_FILE: &str = "slow-pipelines.txt";
/// A pipeline that takes this long is one ([`slow`]).
pub(crate) const SLOW_MS: u64 = 1000;
thread_local! {
    static COMPILE_TIME: std::cell::Cell<Option<std::time::Duration>> = const { std::cell::Cell::new(None) };
}

/// Isolate the driver's successful creates for one make, including when one make nests another.
pub(crate) fn measure_compile<T>(make: impl FnOnce() -> T) -> (T, Option<std::time::Duration>) {
    struct Restore(Option<std::time::Duration>);
    impl Drop for Restore {
        fn drop(&mut self) {
            COMPILE_TIME.set(self.0);
        }
    }
    let _scope = Restore(COMPILE_TIME.take());
    (make(), COMPILE_TIME.take())
}
static SLOW: Mutex<Option<std::collections::HashMap<String, u64>>> = Mutex::new(None);

fn slow_ones() -> std::sync::MutexGuard<'static, Option<std::collections::HashMap<String, u64>>> {
    let mut slow = SLOW.lock().unwrap_or_else(|e| e.into_inner());
    if slow.is_none() {
        let listed = DIR.get().and_then(|d| std::fs::read_to_string(d.join(SLOW_FILE)).ok()).unwrap_or_default();
        *slow = Some(
            listed
                .lines()
                .filter_map(|l| l.split_once(' '))
                .filter_map(|(key, ms)| Some((key.to_owned(), ms.parse().ok()?)))
                .collect(),
        );
    }
    slow
}

/// Whether making the title pipeline with `key` took [`SLOW_MS`] in this or
/// an earlier run.
pub(crate) fn slow(key: &str) -> bool {
    slow_ones().as_ref().is_some_and(|s| s.contains_key(key))
}

/// The title pipeline with `key` took `ms` to make.
pub(crate) fn note_time(key: &str, ms: u64) {
    let mut slow = slow_ones();
    let known = slow.get_or_insert_default();
    if ms < SLOW_MS {
        if known.remove(key).is_some() {
            USED_CHANGED.store(true, Ordering::Relaxed);
        }
        return;
    }
    let known = known.entry(key.to_owned()).or_insert(0);
    if ms > *known {
        *known = ms;
        // With the next save of the early list.
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

/// Title pipeline keys requested by draws or dispatches (this run and the last).
static USED: Mutex<Option<HashSet<String>>> = Mutex::new(None);
static USED_CHANGED: AtomicBool = AtomicBool::new(false);

fn used() -> std::sync::MutexGuard<'static, Option<HashSet<String>>> {
    let mut used = USED.lock().unwrap_or_else(|e| e.into_inner());
    if used.is_none() {
        let listed = DIR
            .get()
            .and_then(|d| std::fs::read_to_string(d.join(EARLY_FILE)).ok())
            .unwrap_or_default();
        let set: HashSet<String> = listed.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
        tracing::info!(pipelines = set.len(), "title pipelines to start early");
        *used = Some(set);
    }
    used
}

/// Whether the title pipeline with `key` was requested in this or an earlier run.
///
/// `VICTORY_EARLY_ALL=1`: every title pipeline is started at creation,
/// requested before or not, so that the driver's own cache holds it for
/// later runs.
pub(crate) fn wanted_early(key: &str) -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    if *ALL.get_or_init(|| std::env::var_os("VICTORY_EARLY_ALL").is_some_and(|v| v == "1")) {
        return true;
    }
    used().as_ref().is_some_and(|s| s.contains(key))
}

/// A draw or dispatch requested the title pipeline with `key`.
pub(crate) fn note_used(key: &str) {
    let mut used = used();
    let set = used.get_or_insert_with(HashSet::new);
    if set.len() < EARLY_MAX && set.insert(key.to_owned()) {
        USED_CHANGED.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_hits_do_not_count_against_driver_compile_time() {
        use std::time::Duration;
        let ((), outer) = measure_compile(|| {
            COMPILE_TIME.set(Some(Duration::from_millis(17)));
            assert_eq!(measure_compile(|| ()).1, None);
            let (_, nested) = measure_compile(|| COMPILE_TIME.set(Some(Duration::from_secs(2))));
            assert_eq!(nested, Some(Duration::from_secs(2)));
        });
        assert_eq!(outer, Some(Duration::from_millis(17)));
        let key = "test-only-fast-recompile";
        note_time(key, SLOW_MS);
        assert!(slow(key));
        note_time(key, 17);
        assert!(!slow(key));
    }

    #[test]
    fn names_change_with_what_goes_into_the_pipeline() {
        let a = name("graphics", b"root", &[b"vs", b"ps"], "state");
        assert_eq!(a, name("graphics", b"root", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps2"], "state"));
        assert_ne!(a, name("graphics", b"root", &[b"vs", b"ps"], "state2"));
        assert_ne!(a, name("graphics", b"root2", &[b"vs", b"ps"], "state"));
        assert_ne!(a, name("mesh", b"root", &[b"vs", b"ps"], "state"));
        // Parts do not run into each other.
        assert_ne!(a, name("graphics", b"root", &[b"vsp", b"s"], "state"));
    }

    /// A pipeline with static samplers is made, not looked up in the library
    /// (with or without a host); the guard gives the setting back.
    #[test]
    fn pipelines_with_static_samplers_skip_the_library() {
        let looked = std::cell::Cell::new(false);
        {
            let _guard = with_static_samplers(true);
            let made = pipeline(
                "with static samplers",
                |_, _| {
                    looked.set(true);
                    Err(windows::core::Error::empty())
                },
                || Err(windows::core::Error::empty()),
            );
            assert!(made.is_err());
            assert!(!looked.get(), "the library was asked");
            {
                let _inner = with_static_samplers(false);
                assert!(!STATIC_SAMPLERS.get());
            }
            assert!(STATIC_SAMPLERS.get());
        }
        assert!(!STATIC_SAMPLERS.get());
    }

    #[test]
    fn a_rejected_blob_gives_an_empty_library() {
        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let library = open(&device, Blob::Held(b"not a pipeline library".repeat(16))).expect("an empty library");
        let inner = library.inner.read().unwrap();
        // SAFETY: a plain query on a live library.
        assert!(unsafe { inner.library.GetSerializedSize() } > 0);
        assert!(matches!(inner._blob, Blob::None));
    }

    #[test]
    fn library_limit_mb_parses_default_zero_and_override() {
        assert_eq!(parse_limit_mb(None), Some(DEFAULT_LIMIT_MB << 20));
        assert_eq!(parse_limit_mb(Some("")), Some(DEFAULT_LIMIT_MB << 20));
        assert_eq!(parse_limit_mb(Some("0")), None);
        assert_eq!(parse_limit_mb(Some(" 0 ")), None);
        assert_eq!(parse_limit_mb(Some("512")), Some(512 << 20));
        assert_eq!(parse_limit_mb(Some("bad")), Some(DEFAULT_LIMIT_MB << 20));
    }

    #[test]
    fn compact_rebuilds_library_with_live_pipelines_when_over_limit() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        let Some(device) = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
            return; // no host GPU here
        };
        let src = b"[numthreads(1,1,1)] void main() {}";
        let mut blob = None;
        // SAFETY: valid HLSL source and entry point.
        unsafe {
            D3DCompile(
                src.as_ptr().cast(),
                src.len(),
                None,
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_0"),
                0,
                0,
                &mut blob,
                None,
            )
            .expect("compile minimal cs_5_0");
        }
        let blob = blob.expect("cs bytecode");
        let rs_desc = D3D12_ROOT_SIGNATURE_DESC::default();
        let mut rs_blob = None;
        // SAFETY: empty root signature description.
        unsafe {
            D3D12SerializeRootSignature(&rs_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut rs_blob, None)
                .expect("serialize empty root signature");
        }
        let rs_blob = rs_blob.expect("root sig blob");
        // SAFETY: valid serialized root signature blob.
        let root: ID3D12RootSignature = unsafe {
            let bytes = std::slice::from_raw_parts(rs_blob.GetBufferPointer().cast::<u8>(), rs_blob.GetBufferSize());
            device.CreateRootSignature(0, bytes).expect("create root signature")
        };
        let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            // SAFETY: borrowed COM pointer for the duration of the call.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: unsafe { blob.GetBufferPointer() },
                BytecodeLength: unsafe { blob.GetBufferSize() },
            },
            ..Default::default()
        };
        // SAFETY: valid compute pipeline description.
        let pso: ID3D12PipelineState = unsafe { device.CreateComputePipelineState(&desc).expect("create compute PSO") };

        let mut inner = Inner {
            library: empty(&device).expect("empty library"),
            _blob: Blob::Held(vec![1, 2, 3, 4]),
        };
        let keep_name = HSTRING::from("keep_pso");
        let drop_name = HSTRING::from("drop_pso");
        // SAFETY: live PSO stored under two distinct names.
        unsafe {
            inner.library.StorePipeline(PCWSTR(keep_name.as_ptr()), &pso).expect("store keep");
            inner.library.StorePipeline(PCWSTR(drop_name.as_ptr()), &pso).expect("store drop");
        }
        // Under limit: untouched.
        assert_eq!(compact_with(&device, &mut inner, usize::MAX, &[(keep_name.clone(), pso.clone())], false), None);
        // Empty live set: untouched (never wipes library to empty).
        assert_eq!(compact_with(&device, &mut inner, 1, &[], false), None);
        // Over limit: rebuilt keeping only `keep_pso`, releasing `_blob`.
        assert_eq!(compact_with(&device, &mut inner, 1, &[(keep_name.clone(), pso.clone())], false), Some(1));
        assert!(matches!(inner._blob, Blob::None));
        // SAFETY: valid load queries against the compacted library.
        unsafe {
            assert!(inner.library.LoadComputePipeline::<_, ID3D12PipelineState>(PCWSTR(keep_name.as_ptr()), &desc).is_ok());
            assert!(inner.library.LoadComputePipeline::<_, ID3D12PipelineState>(PCWSTR(drop_name.as_ptr()), &desc).is_err());
        }
    }

    /// A mapped file reads as the file's bytes, a file written through a
    /// mapping holds what was written, and the library's file can be
    /// replaced while it is mapped (or the new one waits as the next).
    #[test]
    fn the_library_file_is_mapped_and_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        assert!(matches!(Blob::of(dir.path()), Blob::None), "no file yet");
        std::fs::write(&path, b"").unwrap();
        assert!(matches!(Blob::of(dir.path()), Blob::None), "an empty file");
        let old: Vec<u8> = (0..200_000u32).map(|i| i as u8).collect();
        std::fs::write(&path, &old).unwrap();
        let blob = Blob::of(dir.path());
        assert!(matches!(blob, Blob::Mapped(_)) || !mapped());
        assert_eq!(blob.bytes(), &old[..]);
        // A save while the old file is mapped.
        let tmp = path.with_extension("tmp");
        let new: Vec<u8> = (0..300_000u32).map(|i| (i * 7) as u8).collect();
        {
            let mut file = Mapped::create(&tmp, new.len()).expect("a new file, mapped");
            file.bytes_mut().copy_from_slice(&new);
        }
        assert_eq!(std::fs::read(&tmp).unwrap(), new);
        replace_library(dir.path(), &tmp).unwrap();
        assert!(!tmp.exists());
        // The mapping still reads the old library.
        assert_eq!(blob.bytes(), &old[..]);
        drop(blob);
        // The next start reads the new one, wherever the save left it.
        assert_eq!(Blob::of(dir.path()).bytes(), &new[..]);
        assert!(!dir.path().join(NEXT_FILE).exists());
    }

    /// The bytes at `at` of the pattern the test below writes.
    fn pattern(at: usize, out: &mut [u8]) {
        for (i, word) in out.chunks_exact_mut(4).enumerate() {
            let v = ((at / 4 + i) as u32).wrapping_mul(2_654_435_761).wrapping_add(1);
            word.copy_from_slice(&v.to_le_bytes());
        }
    }

    /// A file of `len` bytes (whole MiB) of [`pattern`], written past the
    /// system's cache: none of its pages is in memory afterwards. False
    /// where the folder's file system does not take such writes.
    fn write_uncached(path: &std::path::Path, len: usize) -> bool {
        use std::io::Write;
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH
        const UNCACHED: u32 = 0x2000_0000 | 0x8000_0000;
        const CHUNK: usize = 1 << 20;
        let Ok(mut file) = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(UNCACHED)
            .open(path)
        else {
            return false;
        };
        // Such writes want a buffer on a sector boundary.
        let mut store = vec![0u8; CHUNK + 4096];
        let start = store.as_ptr().align_offset(4096);
        for at in (0..len).step_by(CHUNK) {
            let chunk = &mut store[start..start + CHUNK];
            pattern(at, chunk);
            if file.write_all(chunk).is_err() {
                return false;
            }
        }
        true
    }

    /// The device loss of runs 72, 73 and 82: the library's file is
    /// replaced while it is mapped, and pages of the mapping that were not
    /// in memory then are read afterwards (in the runs: pages the trim let
    /// go and Windows gave to something else). With the file's handle kept
    /// open they still read as the old file. (With it closed, as before,
    /// all but the first few read as zeros on the PC this was found on.)
    #[test]
    fn a_replaced_library_file_still_reads_from_the_disk() {
        const LEN: usize = 8 << 20;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(LIBRARY_FILE);
        if !write_uncached(&path, LEN) {
            return; // no uncached writes here: nothing to show
        }
        let mapped = Mapped::open_holding(&path, true).expect("the file, mapped");
        // A save: the new library, renamed over the mapped one.
        let tmp = path.with_extension("tmp");
        {
            let mut file = Mapped::create(&tmp, LEN).expect("a new file, mapped");
            file.bytes_mut().fill(0xEE);
        }
        replace_library(dir.path(), &tmp).unwrap();
        // Every page of the old mapping, read for the first time now.
        let mut expected = vec![0u8; 4096];
        for (page, bytes) in mapped.bytes().chunks(4096).enumerate() {
            pattern(page * 4096, &mut expected);
            assert!(bytes == &expected[..], "page {page} of the replaced library no longer reads as the old file");
        }
    }

    #[test]
    fn concurrent_write_atomically_never_fails_or_truncates() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("host-pipelines.bin");
        let threads: Vec<_> = (0..4)
            .map(|t| {
                let target = target.clone();
                std::thread::spawn(move || {
                    let payload = vec![b'a' + t as u8; 4096];
                    for _ in 0..30 {
                        write_atomically(&target, &payload).unwrap();
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        let final_bytes = std::fs::read(&target).unwrap();
        assert_eq!(final_bytes.len(), 4096);
        assert!(final_bytes.iter().all(|&b| b == final_bytes[0]));
    }

    #[test]
    fn periodic_save_triggers_on_idle_or_batch_threshold() {
        assert!(should_periodic_save(0, 0));
        assert!(should_periodic_save(0, 1));
        assert!(!should_periodic_save(1, 0));
        assert!(!should_periodic_save(12, PERIODIC_SAVE_MIN_ADDED - 1));
        assert!(should_periodic_save(12, PERIODIC_SAVE_MIN_ADDED));
        assert!(should_periodic_save(200, PERIODIC_SAVE_MIN_ADDED + 50));
    }
}
