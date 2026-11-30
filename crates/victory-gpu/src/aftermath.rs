//! Opt-in dynamic NVIDIA Nsight Aftermath GPU crash dump integration (`VICTORY_AFTERMATH=1`).
//!
//! Zero overhead when off. GPL-clean: loads `GFSDK_Aftermath_Lib.x64.dll` dynamically via
//! `LoadLibraryW` with zero compile-time/static SDK linking.
//!
//! Verified against local NVIDIA Nsight Aftermath SDK `2026.3.0.26197` (`v2.27`):
//! - `GFSDK_Aftermath_Version_API = 0x0000_021B`
//! - `GFSDK_Aftermath_CrashDump_Status`:
//!   `0=NotStarted, 1=CollectingData, 2=CollectingDataFailed, 3=InvokingCallback, 4=Finished, 5=Unknown`.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12GraphicsCommandList};
use windows::core::Interface;

pub(crate) const GFSDK_AFTERMATH_VERSION_API: u32 = 0x0000_021B;
const WATCHED_API_DX12: u32 = 0x0001;
const CRASH_FLAGS_DEFAULT: u32 = 0x0000_0000;

const FF_ENABLE_MARKERS: u32 = 0x0000_0001;
const FF_ENABLE_RESOURCE_TRACKING: u32 = 0x0000_0002;
const FF_GENERATE_SHADER_DEBUG: u32 = 0x0000_0008;
const FF_CALL_STACK_CAPTURING: u32 = 0x4000_0000;

const STATUS_NOT_STARTED: u32 = 0;
const STATUS_COLLECTING_FAILED: u32 = 2;
const STATUS_FINISHED: u32 = 4;
const STATUS_UNKNOWN: u32 = 5;

const AF_SUCCESS: u32 = 1;

const MARKER_RING_LEN: usize = 4096;

type ContextHandle = *mut c_void;
type GpuCrashDumpCb = unsafe extern "system" fn(*const c_void, u32, *mut c_void);
type ShaderDebugInfoCb = unsafe extern "system" fn(*const c_void, u32, *mut c_void);
type DescriptionCb = unsafe extern "system" fn(*const c_void, *mut c_void);
type ResolveMarkerCb =
    unsafe extern "system" fn(*const c_void, u32, *mut c_void, *mut *mut c_void, *mut u32);

type FnEnableGpuCrashDumps = unsafe extern "system" fn(
    u32,
    u32,
    u32,
    GpuCrashDumpCb,
    Option<ShaderDebugInfoCb>,
    Option<DescriptionCb>,
    Option<ResolveMarkerCb>,
    *mut c_void,
) -> u32;
type FnDx12Initialize = unsafe extern "system" fn(u32, u32, *mut c_void) -> u32;
type FnDx12CreateContextHandle =
    unsafe extern "system" fn(*mut c_void, *mut ContextHandle) -> u32;
type FnReleaseContextHandle = unsafe extern "system" fn(ContextHandle) -> u32;
type FnSetEventMarker = unsafe extern "system" fn(ContextHandle, *const c_void, u32) -> u32;
type FnGetCrashDumpStatus = unsafe extern "system" fn(*mut u32) -> u32;

struct AftermathApi {
    enable_crash_dumps: FnEnableGpuCrashDumps,
    dx12_initialize: FnDx12Initialize,
    dx12_create_context: FnDx12CreateContextHandle,
    release_context: FnReleaseContextHandle,
    set_event_marker: FnSetEventMarker,
    get_crash_dump_status: FnGetCrashDumpStatus,
}

// SAFETY: loaded DLL function pointers live for process lifetime and are thread-safe.
unsafe impl Send for AftermathApi {}
unsafe impl Sync for AftermathApi {}

/// Whether `VICTORY_AFTERMATH` is enabled (`1`, `true`, `yes`, `on`).
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_AFTERMATH").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    })
}

fn api() -> Option<&'static AftermathApi> {
    static API: OnceLock<Option<AftermathApi>> = OnceLock::new();
    API.get_or_init(|| {
        if !on() {
            return None;
        }
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = std::env::var_os("VICTORY_AFTERMATH_DLL")
            && !p.is_empty()
        {
            candidates.push(PathBuf::from(p));
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            candidates.push(dir.join("GFSDK_Aftermath_Lib.x64.dll"));
        }
        candidates.push(PathBuf::from("GFSDK_Aftermath_Lib.x64.dll"));
        if let Some(root) = std::env::var_os("TOOLKIT_ROOT")
            && !root.is_empty()
        {
            candidates.push(
                PathBuf::from(root).join(r"sdk\NsightAftermath\lib\x64\GFSDK_Aftermath_Lib.x64.dll"),
            );
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA")
            && !local.is_empty()
        {
            candidates.push(
                PathBuf::from(local)
                    .join(r"VIctory\sdk\NsightAftermath\lib\x64\GFSDK_Aftermath_Lib.x64.dll"),
            );
        }

        for path in candidates {
            let wide: Vec<u16> = path
                .as_os_str()
                .to_string_lossy()
                .encode_utf16()
                .chain([0])
                .collect();
            // SAFETY: NUL-terminated UTF-16 path.
            let module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if module.is_null() {
                continue;
            }
            // SAFETY: resolving documented NVIDIA Nsight Aftermath C exports.
            let loaded = unsafe {
                let enable = GetProcAddress(
                    module,
                    c"GFSDK_Aftermath_EnableGpuCrashDumps".as_ptr().cast(),
                );
                let init = GetProcAddress(
                    module,
                    c"GFSDK_Aftermath_DX12_Initialize".as_ptr().cast(),
                );
                let create_ctx = GetProcAddress(
                    module,
                    c"GFSDK_Aftermath_DX12_CreateContextHandle".as_ptr().cast(),
                );
                let rel_ctx = GetProcAddress(
                    module,
                    c"GFSDK_Aftermath_ReleaseContextHandle".as_ptr().cast(),
                );
                let marker = GetProcAddress(
                    module,
                    c"GFSDK_Aftermath_SetEventMarker".as_ptr().cast(),
                );
                let status = GetProcAddress(
                    module,
                    c"GFSDK_Aftermath_GetCrashDumpStatus".as_ptr().cast(),
                );
                type FarProc = unsafe extern "system" fn() -> isize;
                match (enable, init, create_ctx, rel_ctx, marker, status) {
                    (Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)) => Some(AftermathApi {
                        enable_crash_dumps: std::mem::transmute::<FarProc, FnEnableGpuCrashDumps>(a),
                        dx12_initialize: std::mem::transmute::<FarProc, FnDx12Initialize>(b),
                        dx12_create_context: std::mem::transmute::<FarProc, FnDx12CreateContextHandle>(c),
                        release_context: std::mem::transmute::<FarProc, FnReleaseContextHandle>(d),
                        set_event_marker: std::mem::transmute::<FarProc, FnSetEventMarker>(e),
                        get_crash_dump_status: std::mem::transmute::<FarProc, FnGetCrashDumpStatus>(f),
                    }),
                    _ => None,
                }
            };
            if loaded.is_some() {
                tracing::info!(
                    dll = %path.display(),
                    api_version = format_args!("{GFSDK_AFTERMATH_VERSION_API:#x}"),
                    "VICTORY_AFTERMATH: loaded GFSDK_Aftermath_Lib.x64.dll"
                );
                return loaded;
            }
        }
        tracing::warn!("VICTORY_AFTERMATH=1 set, but GFSDK_Aftermath_Lib.x64.dll was not found");
        None
    })
    .as_ref()
}

fn dump_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("VICTORY_AFTERMATH_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA")
        && !local.is_empty()
    {
        return PathBuf::from(local).join("VIctory").join("aftermath");
    }
    std::env::temp_dir().join("victory-aftermath")
}

struct MarkerRing {
    slots: Vec<(u64, String)>,
    next_id: u64,
}

impl MarkerRing {
    fn new() -> Self {
        Self {
            slots: vec![(0, String::new()); MARKER_RING_LEN],
            next_id: 1,
        }
    }

    fn insert(&mut self, label: &str) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let idx = (id as usize) % MARKER_RING_LEN;
        self.slots[idx].0 = id;
        self.slots[idx].1.clear();
        self.slots[idx].1.push_str(label);
        id
    }

    fn lookup(&self, id: u64) -> Option<&str> {
        if id == 0 {
            return None;
        }
        let idx = (id as usize) % MARKER_RING_LEN;
        let (stored_id, ref text) = self.slots[idx];
        (stored_id == id && !text.is_empty()).then_some(text.as_str())
    }
}

fn marker_ring() -> &'static Mutex<MarkerRing> {
    static RING: OnceLock<Mutex<MarkerRing>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(MarkerRing::new()))
}

static DUMP_SEQ: AtomicU64 = AtomicU64::new(0);
static SHADER_DBG_SEQ: AtomicU64 = AtomicU64::new(0);
static INITIALIZED: AtomicU32 = AtomicU32::new(0);

fn unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

unsafe extern "system" fn on_crash_dump(p_dump: *const c_void, size: u32, _user: *mut c_void) {
    if p_dump.is_null() || size == 0 {
        return;
    }
    // SAFETY: Aftermath hands a valid byte buffer of `size` bytes for the callback duration.
    let bytes = unsafe { std::slice::from_raw_parts(p_dump.cast::<u8>(), size as usize) };
    let dir = dump_dir();
    let _ = std::fs::create_dir_all(&dir);
    let seq = DUMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("crash_{}_{seq}.nv-gpudmp", unix_ms()));
    match std::fs::write(&path, bytes) {
        Ok(()) => tracing::error!(path = %path.display(), bytes = size, "Aftermath GPU crash dump written"),
        Err(e) => tracing::error!(path = %path.display(), error = %e, "failed to write Aftermath GPU crash dump"),
    }
}

unsafe extern "system" fn on_shader_debug_info(
    p_info: *const c_void,
    size: u32,
    _user: *mut c_void,
) {
    if p_info.is_null() || size == 0 {
        return;
    }
    // SAFETY: Aftermath hands a valid byte buffer of `size` bytes for the callback duration.
    let bytes = unsafe { std::slice::from_raw_parts(p_info.cast::<u8>(), size as usize) };
    let dir = dump_dir();
    let _ = std::fs::create_dir_all(&dir);
    let seq = SHADER_DBG_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("shader_{}_{seq}.nvdbg", unix_ms()));
    let _ = std::fs::write(&path, bytes);
}

unsafe extern "system" fn on_resolve_marker(
    p_marker_data: *const c_void,
    marker_size: u32,
    _user: *mut c_void,
    pp_resolved: *mut *mut c_void,
    p_resolved_size: *mut u32,
) {
    if pp_resolved.is_null() || p_resolved_size.is_null() {
        return;
    }
    let token = if marker_size == 8 && !p_marker_data.is_null() {
        // SAFETY: Aftermath hands back the 8-byte copied u64 marker payload.
        unsafe { p_marker_data.cast::<u64>().read_unaligned() }
    } else if marker_size == 0 {
        p_marker_data as u64
    } else {
        return;
    };
    let resolved = marker_ring()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .lookup(token)
        .map(str::to_owned);
    if let Some(text) = resolved {
        // Keep resolved string alive in a small crash-time leak pool so Aftermath's pointer
        // stays valid until the dump finishes writing.
        static RESOLVED_POOL: OnceLock<Mutex<Vec<Box<str>>>> = OnceLock::new();
        let mut pool = RESOLVED_POOL
            .get_or_init(|| Mutex::new(Vec::new()))
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let boxed: Box<str> = text.into_boxed_str();
        let ptr = boxed.as_ptr() as *mut c_void;
        let len = boxed.len() as u32;
        pool.push(boxed);
        // SAFETY: out pointers checked non-null; Aftermath reads `len` bytes from `ptr`.
        unsafe {
            *pp_resolved = ptr;
            *p_resolved_size = len;
        }
    }
}

/// Must be called strictly BEFORE `D3D12CreateDevice` when `VICTORY_AFTERMATH=1`.
pub(crate) fn enable_before_device() {
    let Some(api) = api() else { return };
    // SAFETY: documented Aftermath initialization call before D3D12CreateDevice.
    let rc = unsafe {
        (api.enable_crash_dumps)(
            GFSDK_AFTERMATH_VERSION_API,
            WATCHED_API_DX12,
            CRASH_FLAGS_DEFAULT,
            on_crash_dump,
            Some(on_shader_debug_info),
            None,
            Some(on_resolve_marker),
            std::ptr::null_mut(),
        )
    };
    if rc == AF_SUCCESS {
        tracing::info!(dir = %dump_dir().display(), "Aftermath GPU crash dumps armed");
    } else {
        tracing::warn!(rc = format_args!("{rc:#x}"), "GFSDK_Aftermath_EnableGpuCrashDumps failed");
    }
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Whether per-draw/dispatch Aftermath markers are enabled (`VICTORY_AFTERMATH_DRAW_MARKERS=1`).
/// Default OFF: 16k+ per-draw DDI marker calls/frame add heavy recording overhead;
/// GPU crash dumps + resource tracking remain active without per-draw markers.
#[inline]
fn draw_markers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| env_flag("VICTORY_AFTERMATH_DRAW_MARKERS"))
}

/// Must be called immediately AFTER `D3D12CreateDevice`, before creating queues/lists/PSOs.
pub(crate) fn init_dx12(device: &ID3D12Device) {
    let Some(api) = api() else { return };
    // `FF_GENERATE_SHADER_DEBUG` slows cold PSO compiles and `FF_CALL_STACK_CAPTURING`
    // captures a full CPU stack walk on every D3D12 draw/dispatch/copy (~10x list::thin
    // blowup). Keep both opt-in while crash dumps + markers + resource tracking stay on.
    let shader_debug = env_flag("VICTORY_AFTERMATH_SHADER_DEBUG");
    let call_stacks = env_flag("VICTORY_AFTERMATH_CALLSTACKS");
    let mut flags = FF_ENABLE_MARKERS | FF_ENABLE_RESOURCE_TRACKING;
    if shader_debug {
        flags |= FF_GENERATE_SHADER_DEBUG;
    }
    if call_stacks {
        flags |= FF_CALL_STACK_CAPTURING;
    }
    // SAFETY: live ID3D12Device created after `enable_before_device`.
    let rc = unsafe { (api.dx12_initialize)(GFSDK_AFTERMATH_VERSION_API, flags, device.as_raw()) };
    if rc == AF_SUCCESS {
        INITIALIZED.store(1, Ordering::Release);
        tracing::info!(
            shader_debug,
            call_stacks,
            draw_markers = draw_markers_on(),
            "Aftermath DX12 initialized (markers + resource tracking)"
        );
    } else {
        tracing::warn!(rc = format_args!("{rc:#x}"), "GFSDK_Aftermath_DX12_Initialize failed");
    }
}

/// Wrapper for a per-command-list Aftermath context handle.
pub(crate) struct ListContext(ContextHandle);

// SAFETY: Aftermath context handles are bound to their `HostList` (protected by list ownership).
unsafe impl Send for ListContext {}
unsafe impl Sync for ListContext {}

impl ListContext {
    pub(crate) fn new(list: &ID3D12GraphicsCommandList) -> Option<Self> {
        if INITIALIZED.load(Ordering::Acquire) == 0 {
            return None;
        }
        let api = api()?;
        let mut handle: ContextHandle = std::ptr::null_mut();
        // SAFETY: live command list and initialized Aftermath device.
        let rc = unsafe { (api.dx12_create_context)(list.as_raw(), &mut handle) };
        if rc == AF_SUCCESS && !handle.is_null() {
            Some(Self(handle))
        } else {
            None
        }
    }

    /// Injects a `u64` ring-buffer marker token copied by value (`markerDataSize = 8`)
    /// so Aftermath never dereferences a fake integer pointer inside `nvwgf2umx.dll`.
    pub(crate) fn set_marker(&self, label: &str) {
        if !draw_markers_on() {
            return;
        }
        let Some(api) = api() else { return };
        let token = marker_ring()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(label);
        // SAFETY: valid context handle and 8-byte stack `u64` copied internally by Aftermath.
        let _ = unsafe { (api.set_event_marker)(self.0, (&raw const token).cast::<c_void>(), 8) };
    }
}

impl Drop for ListContext {
    fn drop(&mut self) {
        if !self.0.is_null()
            && let Some(api) = api()
        {
            // SAFETY: owned context handle.
            let _ = unsafe { (api.release_context)(self.0) };
            self.0 = std::ptr::null_mut();
        }
    }
}

#[inline]
fn is_terminal_status(status: u32) -> bool {
    matches!(
        status,
        STATUS_FINISHED | STATUS_COLLECTING_FAILED | STATUS_UNKNOWN
    )
}

/// On `DXGI_ERROR_DEVICE_REMOVED`, wait up to 3 seconds for Aftermath to finish
/// flushing `.nv-gpudmp` / `.nvdbg` files before process exit.
pub(crate) fn wait_for_crash_dump() {
    if INITIALIZED.load(Ordering::Acquire) == 0 {
        return;
    }
    let Some(api) = api() else { return };
    let start = Instant::now();
    let deadline = Duration::from_secs(3);
    let mut last_status = STATUS_NOT_STARTED;
    while start.elapsed() < deadline {
        let mut status = STATUS_UNKNOWN;
        // SAFETY: plain status query.
        let rc = unsafe { (api.get_crash_dump_status)(&mut status) };
        if rc != AF_SUCCESS {
            break;
        }
        last_status = status;
        if is_terminal_status(status) {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    tracing::info!(
        status = last_status,
        waited_ms = start.elapsed().as_millis() as u64,
        dir = %dump_dir().display(),
        "Aftermath crash dump wait finished"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_ring_round_trips_and_evicts_old_tokens() {
        let mut ring = MarkerRing::new();
        let t1 = ring.insert("P001 CS_GenerateShadowMasks_HairOnly [0a5ecfee6b79e13b]");
        assert_eq!(
            ring.lookup(t1),
            Some("P001 CS_GenerateShadowMasks_HairOnly [0a5ecfee6b79e13b]")
        );
        // Fill past ring capacity and verify t1 is evicted cleanly (no stale match).
        let mut last = t1;
        for i in 0..MARKER_RING_LEN {
            last = ring.insert(&format!("pass_{i}"));
        }
        assert_eq!(ring.lookup(t1), None);
        assert_eq!(ring.lookup(last), Some("pass_4095"));
    }

    #[test]
    fn terminal_status_codes_match_sdk_header() {
        assert!(!is_terminal_status(STATUS_NOT_STARTED));
        assert!(!is_terminal_status(1)); // CollectingData
        assert!(is_terminal_status(STATUS_COLLECTING_FAILED));
        assert!(!is_terminal_status(3)); // InvokingCallback
        assert!(is_terminal_status(STATUS_FINISHED));
        assert!(is_terminal_status(STATUS_UNKNOWN));
    }
}
