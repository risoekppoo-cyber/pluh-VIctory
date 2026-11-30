//! Opt-in PIX on Windows / Nsight / RenderDoc object naming and GPU event markers
//! (`VICTORY_PIX_MARKERS=1`).
//!
//! Zero overhead when disabled (one `OnceLock` check). Available in release builds
//! without requiring the `diagnostics` feature.
//!
//! GPL-clean: loads `WinPixEventRuntime.dll` dynamically via `LoadLibraryW` if
//! present (for colored PIX v2 events), and falls back cleanly to standard D3D12
//! `WINPIX_EVENT_UNICODE_VERSION` (`0`) events readable by PIX, Nsight Graphics,
//! RenderDoc, and DRED auto-breadcrumbs.

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12CommandQueue, ID3D12GraphicsCommandList, ID3D12Object,
};
use windows::core::Interface;

/// Verified constants from `sdk/PixEvents/include/pix3_win.h`.
pub(crate) const WINPIX_EVENT_UNICODE_VERSION: u32 = 0;
pub(crate) const WINPIX_EVENT_ANSI_VERSION: u32 = 1;
pub(crate) const WINPIX_EVENT_PIX3BLOB_VERSION: u32 = 2;
pub(crate) const WINPIX_EVENT_PIX3BLOB_V2: u32 = 6_345_127;

/// Distinct ARGB colors for synthetic emulator pass markers.
pub(crate) const COLOR_COMPUTE: u64 = 0xFF3A_96DD;
pub(crate) const COLOR_GRAPHICS: u64 = 0xFF56_B6C2;
pub(crate) const COLOR_MESH: u64 = 0xFF98_C379;
pub(crate) const COLOR_INDIRECT: u64 = 0xFFE5_C07B;
pub(crate) const COLOR_EMULATOR: u64 = 0xFFC6_78DD;
pub(crate) const COLOR_GUEST: u64 = 0xFF61_AFEF;

/// Whether `VICTORY_PIX_MARKERS` is enabled (`1`, `true`, `yes`, `on`).
#[inline]
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_PIX_MARKERS").is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    })
}

type FnBeginList = unsafe extern "system" fn(*mut c_void, u64, *const i8);
type FnEndList = unsafe extern "system" fn(*mut c_void);
type FnMarkerList = unsafe extern "system" fn(*mut c_void, u64, *const i8);
type FnBeginQueue = unsafe extern "system" fn(*mut c_void, u64, *const i8);
type FnEndQueue = unsafe extern "system" fn(*mut c_void);
type FnMarkerQueue = unsafe extern "system" fn(*mut c_void, u64, *const i8);

struct PixRuntime {
    begin_list: FnBeginList,
    end_list: FnEndList,
    marker_list: FnMarkerList,
    begin_queue: FnBeginQueue,
    end_queue: FnEndQueue,
    marker_queue: FnMarkerQueue,
}

// SAFETY: loaded DLL function pointers live for process lifetime and are thread-safe.
unsafe impl Send for PixRuntime {}
unsafe impl Sync for PixRuntime {}

fn runtime() -> Option<&'static PixRuntime> {
    static RT: OnceLock<Option<PixRuntime>> = OnceLock::new();
    RT.get_or_init(|| {
        if !on() {
            return None;
        }
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = std::env::var_os("VICTORY_PIX_DLL")
            && !p.is_empty()
        {
            candidates.push(PathBuf::from(p));
        }
        if let Ok(exe) = std::env::current_exe()
            && let Some(dir) = exe.parent()
        {
            candidates.push(dir.join("WinPixEventRuntime.dll"));
        }
        candidates.push(PathBuf::from("WinPixEventRuntime.dll"));
        if let Some(root) = std::env::var_os("TOOLKIT_ROOT")
            && !root.is_empty()
        {
            candidates.push(
                PathBuf::from(root).join(r"sdk\WinPixEventRuntime\bin\x64\WinPixEventRuntime.dll"),
            );
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA")
            && !local.is_empty()
        {
            candidates.push(
                PathBuf::from(local)
                    .join(r"VIctory\sdk\WinPixEventRuntime\bin\x64\WinPixEventRuntime.dll"),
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
            // SAFETY: resolving documented WinPixEventRuntime C exports.
            let loaded = unsafe {
                let b_l = GetProcAddress(module, c"PIXBeginEventOnCommandList".as_ptr().cast());
                let e_l = GetProcAddress(module, c"PIXEndEventOnCommandList".as_ptr().cast());
                let m_l = GetProcAddress(module, c"PIXSetMarkerOnCommandList".as_ptr().cast());
                let b_q = GetProcAddress(module, c"PIXBeginEventOnCommandQueue".as_ptr().cast());
                let e_q = GetProcAddress(module, c"PIXEndEventOnCommandQueue".as_ptr().cast());
                let m_q = GetProcAddress(module, c"PIXSetMarkerOnCommandQueue".as_ptr().cast());
                type FarProc = unsafe extern "system" fn() -> isize;
                match (b_l, e_l, m_l, b_q, e_q, m_q) {
                    (Some(b_l), Some(e_l), Some(m_l), Some(b_q), Some(e_q), Some(m_q)) => {
                        Some(PixRuntime {
                            begin_list: std::mem::transmute::<FarProc, FnBeginList>(b_l),
                            end_list: std::mem::transmute::<FarProc, FnEndList>(e_l),
                            marker_list: std::mem::transmute::<FarProc, FnMarkerList>(m_l),
                            begin_queue: std::mem::transmute::<FarProc, FnBeginQueue>(b_q),
                            end_queue: std::mem::transmute::<FarProc, FnEndQueue>(e_q),
                            marker_queue: std::mem::transmute::<FarProc, FnMarkerQueue>(m_q),
                        })
                    }
                    _ => None,
                }
            };
            if loaded.is_some() {
                tracing::info!(dll = %path.display(), "VICTORY_PIX_MARKERS: loaded WinPixEventRuntime.dll");
                return loaded;
            }
        }
        tracing::info!("VICTORY_PIX_MARKERS: WinPixEventRuntime.dll not found; using UTF-16 D3D12 event fallback");
        None
    })
    .as_ref()
}

/// Optional hash -> archive name table loaded from `VICTORY_SHADER_CATALOG`
/// (zero-dependency fast scanner over `shader_catalog.json`).
fn catalog_names() -> &'static HashMap<String, String> {
    static MAP: OnceLock<HashMap<String, String>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = HashMap::new();
        let path = match std::env::var_os("VICTORY_SHADER_CATALOG") {
            Some(p) if !p.is_empty() => PathBuf::from(p),
            _ => return map,
        };
        let Ok(bytes) = std::fs::read(&path) else {
            tracing::warn!(path = %path.display(), "VICTORY_SHADER_CATALOG could not be read");
            return map;
        };
        parse_catalog_names(&bytes, &mut map);
        tracing::info!(
            path = %path.display(),
            entries = map.len(),
            "loaded shader names from VICTORY_SHADER_CATALOG"
        );
        map
    })
}

/// Lightweight zero-dependency extractor of `"victory_hash"` -> `"name"` pairs
/// from `shader_catalog.json` (handles both minified single-line and pretty JSON).
fn parse_catalog_names(data: &[u8], out: &mut HashMap<String, String>) {
    let mut i = 0usize;
    let n = data.len();
    let mut depth = 0usize;
    let mut name_at: Option<(usize, String)> = None;
    let mut hash_at: Option<(usize, String)> = None;

    fn read_json_string(data: &[u8], start_quote: usize) -> Option<(String, usize)> {
        let mut i = start_quote + 1;
        let mut buf = Vec::new();
        while i < data.len() {
            let b = data[i];
            if b == b'"' {
                return Some((String::from_utf8_lossy(&buf).into_owned(), i + 1));
            }
            if b == b'\\' && i + 1 < data.len() {
                let next = data[i + 1];
                match next {
                    b'"' | b'\\' | b'/' => buf.push(next),
                    b'n' => buf.push(b'\n'),
                    b'r' => buf.push(b'\r'),
                    b't' => buf.push(b'\t'),
                    other => buf.push(other),
                }
                i += 2;
                continue;
            }
            buf.push(b);
            i += 1;
        }
        None
    }

    fn try_commit(
        name_at: &mut Option<(usize, String)>,
        hash_at: &mut Option<(usize, String)>,
        out: &mut HashMap<String, String>,
    ) {
        if let (Some((dn, _)), Some((dh, _))) = (name_at.as_ref(), hash_at.as_ref())
            && dn == dh
        {
            let (_, name) = name_at.take().unwrap();
            let (_, hash) = hash_at.take().unwrap();
            if hash.len() == 16
                && hash.bytes().all(|b| b.is_ascii_hexdigit())
                && !name.is_empty()
            {
                out.entry(hash.to_ascii_lowercase()).or_insert(name);
            }
        }
    }

    while i < n {
        match data[i] {
            b'{' => {
                depth += 1;
                i += 1;
            }
            b'}' => {
                try_commit(&mut name_at, &mut hash_at, out);
                if name_at.as_ref().is_some_and(|(d, _)| *d >= depth) {
                    name_at = None;
                }
                if hash_at.as_ref().is_some_and(|(d, _)| *d >= depth) {
                    hash_at = None;
                }
                depth = depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let is_name = data[i..].starts_with(b"\"name\"");
                let is_hash = !is_name && data[i..].starts_with(b"\"victory_hash\"");
                if is_name || is_hash {
                    let key_end = i + if is_name { 6 } else { 14 };
                    let mut j = key_end;
                    while j < n && data[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < n && data[j] == b':' {
                        j += 1;
                        while j < n && data[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if j < n
                            && data[j] == b'"'
                            && let Some((val, next)) = read_json_string(data, j)
                        {
                            if is_name {
                                name_at = Some((depth, val));
                            } else {
                                hash_at = Some((depth, val));
                            }
                            try_commit(&mut name_at, &mut hash_at, out);
                            i = next;
                            continue;
                        }
                    }
                    i = key_end;
                    continue;
                }
                i += 1;
                while i < n {
                    if data[i] == b'\\' {
                        i += 2;
                    } else if data[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
            }
            _ => i += 1,
        }
    }
    try_commit(&mut name_at, &mut hash_at, out);
}

/// Extracts a human-readable shader name directly from a raw Xbox DXBC container
/// (`ILDN` PDB basename for `XboxBvhBuilder.dll`, or embedded ASCII symbol string
/// in `PSV0`/container bytes), without needing external files.
pub(crate) fn extract_container_name(bytes: &[u8]) -> Option<String> {
    if bytes.len() >= 32 && &bytes[0..4] == b"DXBC" {
        let parts = u32::from_le_bytes(bytes[28..32].try_into().ok()?) as usize;
        let table_end = 32usize.checked_add(parts.checked_mul(4)?)?;
        if table_end <= bytes.len() {
            for i in 0..parts {
                let off = u32::from_le_bytes(
                    bytes[32 + i * 4..36 + i * 4].try_into().ok()?,
                ) as usize;
                if off + 8 > bytes.len() {
                    continue;
                }
                let fourcc = &bytes[off..off + 4];
                let size = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?) as usize;
                let end = off.saturating_add(8).saturating_add(size).min(bytes.len());
                let body = &bytes[off + 8..end];
                if fourcc == b"ILDN" && body.len() > 4 {
                    let s = &body[4..];
                    let nul = s.iter().position(|&b| b == 0).unwrap_or(s.len());
                    if let Ok(raw) = std::str::from_utf8(&s[..nul]) {
                        let base = raw
                            .rsplit(['\\', '/'])
                            .next()
                            .unwrap_or(raw)
                            .strip_suffix(".pdb")
                            .unwrap_or(raw);
                        if !base.is_empty() {
                            return Some(base.to_owned());
                        }
                    }
                }
                if fourcc == b"PSV0"
                    && let Some(found) = scan_shader_symbol(body)
                {
                    return Some(found);
                }
            }
        }
    }
    scan_shader_symbol(bytes)
}

fn scan_shader_symbol(bytes: &[u8]) -> Option<String> {
    const PREFIXES: [&[u8]; 14] = [
        b"CS_",
        b"PS_",
        b"VS_",
        b"MS_",
        b"MSNC_",
        b"MSR_",
        b"GS_",
        b"VTex",
        b"FTex",
        b"LightMix",
        b"ptfx_",
        b"TextVS",
        b"TextPS",
        b"ps_",
    ];
    let mut i = 0;
    while i < bytes.len() {
        let mut matched = false;
        for p in PREFIXES {
            if bytes[i..].starts_with(p) {
                // Must start on a non-identifier boundary.
                if i > 0 && is_ident(bytes[i - 1]) {
                    continue;
                }
                let mut end = i + p.len();
                while end < bytes.len() && is_ident(bytes[end]) {
                    end += 1;
                }
                let len = end - i;
                if (6..=128).contains(&len)
                    && let Ok(s) = std::str::from_utf8(&bytes[i..end])
                {
                    return Some(s.to_owned());
                }
                i = end;
                matched = true;
                break;
            }
        }
        if !matched {
            i += 1;
        }
    }
    None
}

#[inline]
fn is_ident(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Resolves the best available shader name for `(hash16, raw_container)`.
pub(crate) fn shader_name(hash16: &str, container: &[u8]) -> Option<String> {
    if let Some(name) = catalog_names().get(hash16) {
        return Some(name.clone());
    }
    extract_container_name(container)
}

/// Formats a deterministic PSO name matching the toolkit naming contract:
/// `PSO_{stage}_{hash16}[+{ps_hash16}] {rage_name}`.
pub(crate) fn format_pso_name(stages: &[(&str, &str, Option<&str>)]) -> String {
    if stages.is_empty() {
        return "PSO_UNKNOWN".to_owned();
    }
    fn short_stage(s: &str) -> &str {
        match s {
            "compute" => "CS",
            "vertex" => "VS",
            "pixel" => "PS",
            "mesh" => "MS",
            "geometry" => "GS",
            other => other,
        }
    }
    let mut key = String::from("PSO_");
    let mut names = Vec::new();
    for (idx, &(stage, hash, name)) in stages.iter().enumerate() {
        if idx > 0 {
            key.push('+');
        }
        key.push_str(short_stage(stage));
        key.push('_');
        key.push_str(hash);
        if let Some(n) = name
            && !n.is_empty()
        {
            names.push(n);
        }
    }
    if !names.is_empty() {
        key.push(' ');
        key.push_str(&names.join(" + "));
    }
    key
}

/// Guest object name cache (`guest_ptr -> UTF-8 name`), active only when
/// `VICTORY_PIX_MARKERS=1` or `VICTORY_DUMP_GRAPH` is enabled.
fn guest_names() -> &'static Mutex<HashMap<usize, String>> {
    static MAP: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn remember_guest_name(guest: usize, name: &str) {
    if !(on() || crate::graph_dump::on()) || guest == 0 {
        return;
    }
    let mut map = guest_names().lock().unwrap_or_else(|e| e.into_inner());
    if name.is_empty() {
        map.remove(&guest);
    } else {
        map.insert(guest, name.to_owned());
    }
}

pub(crate) fn guest_name(guest: usize) -> Option<String> {
    if !(on() || crate::graph_dump::on()) || guest == 0 {
        return None;
    }
    guest_names()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&guest)
        .cloned()
}

#[allow(dead_code)]
pub(crate) fn forget_guest_name(guest: usize) {
    if !(on() || crate::graph_dump::on()) || guest == 0 {
        return;
    }
    guest_names()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&guest);
}

/// Sets `ID3D12Object::SetName` directly on a host COM object when `VICTORY_PIX_MARKERS=1`.
pub(crate) fn set_host_name(object: &impl Interface, label: &str) {
    if !on() || label.is_empty() {
        return;
    }
    if let Ok(obj) = object.cast::<ID3D12Object>() {
        // SAFETY: live D3D12 COM object.
        let _ = unsafe { obj.SetName(&windows::core::HSTRING::from(label)) };
    }
}

/// Escapes NUL and `%` so `WinPixEventRuntime.dll` `formatString` exports never
/// interpret guest/shader labels as printf specifiers.
fn pix_cstr(label: &str) -> Option<CString> {
    CString::new(label.replace('\0', " ").replace('%', "%%")).ok()
}

/// Begins a hierarchical PIX event on a host D3D12 command list.
pub(crate) fn begin_list_event(list: &ID3D12GraphicsCommandList, color: u64, label: &str) {
    if !on() {
        return;
    }
    if let Some(rt) = runtime()
        && let Some(cstr) = pix_cstr(label)
    {
        // SAFETY: valid open command list and NUL-terminated ASCII/UTF-8 string.
        unsafe { (rt.begin_list)(list.as_raw(), color, cstr.as_ptr()) };
        return;
    }
    let wide: Vec<u16> = label.encode_utf16().chain([0]).collect();
    // SAFETY: valid open command list and NUL-terminated UTF-16LE buffer.
    unsafe {
        list.BeginEvent(
            WINPIX_EVENT_UNICODE_VERSION,
            Some(wide.as_ptr().cast()),
            (wide.len() * 2) as u32,
        );
    }
}

/// Ends a hierarchical PIX event on a host D3D12 command list.
pub(crate) fn end_list_event(list: &ID3D12GraphicsCommandList) {
    if !on() {
        return;
    }
    if let Some(rt) = runtime() {
        // SAFETY: valid open command list.
        unsafe { (rt.end_list)(list.as_raw()) };
        return;
    }
    // SAFETY: valid open command list.
    unsafe { list.EndEvent() };
}

/// Emits a point-in-time PIX marker on a host D3D12 command list.
pub(crate) fn set_list_marker(list: &ID3D12GraphicsCommandList, color: u64, label: &str) {
    if !on() {
        return;
    }
    if let Some(rt) = runtime()
        && let Some(cstr) = pix_cstr(label)
    {
        // SAFETY: valid open command list and NUL-terminated string.
        unsafe { (rt.marker_list)(list.as_raw(), color, cstr.as_ptr()) };
        return;
    }
    let wide: Vec<u16> = label.encode_utf16().chain([0]).collect();
    // SAFETY: valid open command list and NUL-terminated UTF-16LE buffer.
    unsafe {
        list.SetMarker(
            WINPIX_EVENT_UNICODE_VERSION,
            Some(wide.as_ptr().cast()),
            (wide.len() * 2) as u32,
        );
    }
}

/// RAII scoped event for a host D3D12 command list (zero cost when `VICTORY_PIX_MARKERS` is off).
pub(crate) struct ScopedListEvent<'a> {
    list: Option<&'a ID3D12GraphicsCommandList>,
}

impl<'a> ScopedListEvent<'a> {
    #[inline]
    pub(crate) fn begin(
        list: &'a ID3D12GraphicsCommandList,
        color: u64,
        label: impl FnOnce() -> String,
    ) -> Self {
        if !on() {
            return Self { list: None };
        }
        let text = label();
        begin_list_event(list, color, &text);
        Self { list: Some(list) }
    }
}

impl Drop for ScopedListEvent<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(list) = self.list {
            end_list_event(list);
        }
    }
}

/// Best-effort decode of a guest Xbox `BeginEvent` / `SetMarker` payload into a UTF-8 string
/// (for graph dumps and `WinPixEventRuntime.dll` forwarding).
pub(crate) fn decode_guest_event_label(metadata: u32, bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    match metadata {
        WINPIX_EVENT_UNICODE_VERSION => {
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .take_while(|&u| u != 0)
                .collect();
            let s = String::from_utf16_lossy(&units);
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        WINPIX_EVENT_ANSI_VERSION => {
            let nul = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            let s = String::from_utf8_lossy(&bytes[..nul]);
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        WINPIX_EVENT_PIX3BLOB_VERSION | WINPIX_EVENT_PIX3BLOB_V2 => {
            // PIX3 binary event blobs store header qwords followed by the format string
            // (ANSI or UTF-16). Extract the first printable ASCII run >= 3 chars if present.
            extract_printable_label(bytes)
        }
        _ => extract_printable_label(bytes),
    }
}

fn extract_printable_label(bytes: &[u8]) -> Option<String> {
    // Check ASCII runs first (starting after header bytes if long enough).
    let start_scan = if bytes.len() >= 16 { 8 } else { 0 };
    let mut best: Option<&[u8]> = None;
    let mut i = start_scan;
    while i < bytes.len() {
        if bytes[i].is_ascii_graphic() || bytes[i] == b' ' {
            let s = i;
            while i < bytes.len() && (bytes[i].is_ascii_graphic() || bytes[i] == b' ') {
                i += 1;
            }
            let run = &bytes[s..i];
            if run.len() >= 3 && best.is_none_or(|b| run.len() > b.len()) {
                best = Some(run);
            }
        } else {
            i += 1;
        }
    }
    if let Some(run) = best {
        let s = String::from_utf8_lossy(run).trim().to_owned();
        if s.len() >= 3 {
            return Some(s);
        }
    }
    // Fallback: UTF-16LE scan.
    let mut units = Vec::new();
    for chunk in bytes[start_scan..].chunks_exact(2) {
        let u = u16::from_le_bytes([chunk[0], chunk[1]]);
        if (0x20..=0x7e).contains(&u) {
            units.push(u);
        } else if units.len() >= 3 {
            break;
        } else {
            units.clear();
        }
    }
    if units.len() >= 3 {
        let s = String::from_utf16_lossy(&units).trim().to_owned();
        if s.len() >= 3 {
            return Some(s);
        }
    }
    None
}

/// Forwards a guest command-list `BeginEvent` / `SetMarker` onto the host command list.
pub(crate) fn forward_list_event(
    list: &ID3D12GraphicsCommandList,
    is_begin: bool,
    metadata: u32,
    bytes: &[u8],
) {
    if let Some(label) = decode_guest_event_label(metadata, bytes) {
        if crate::graph_dump::active() && is_begin {
            crate::graph_dump::push_event_scope(&label);
        }
        if on() {
            if is_begin {
                begin_list_event(list, COLOR_GUEST, &label);
            } else {
                set_list_marker(list, COLOR_GUEST, &label);
            }
            return;
        }
    }
    if !on() {
        return;
    }
    let ptr = if bytes.is_empty() {
        None
    } else {
        Some(bytes.as_ptr().cast())
    };
    // SAFETY: valid open host list; D3D12 copies the payload on record.
    unsafe {
        if is_begin {
            list.BeginEvent(metadata, ptr, bytes.len() as u32);
        } else {
            list.SetMarker(metadata, ptr, bytes.len() as u32);
        }
    }
}

/// Forwards a guest command-list `EndEvent`.
pub(crate) fn forward_list_end(list: &ID3D12GraphicsCommandList) {
    if crate::graph_dump::active() {
        crate::graph_dump::pop_event_scope();
    }
    if on() {
        end_list_event(list);
    }
}

/// Forwards a guest command-queue `BeginEvent` / `SetMarker` onto the host direct queue.
pub(crate) fn forward_queue_event(
    queue: &ID3D12CommandQueue,
    is_begin: bool,
    metadata: u32,
    bytes: &[u8],
) {
    if let Some(label) = decode_guest_event_label(metadata, bytes) {
        if crate::graph_dump::active() && is_begin {
            crate::graph_dump::push_event_scope(&label);
        }
        if on() {
            if let Some(rt) = runtime()
                && let Some(cstr) = pix_cstr(&label)
            {
                // SAFETY: live host command queue and NUL-terminated string.
                unsafe {
                    if is_begin {
                        (rt.begin_queue)(queue.as_raw(), COLOR_GUEST, cstr.as_ptr());
                    } else {
                        (rt.marker_queue)(queue.as_raw(), COLOR_GUEST, cstr.as_ptr());
                    }
                }
                return;
            }
            let wide: Vec<u16> = label.encode_utf16().chain([0]).collect();
            // SAFETY: live host command queue and UTF-16LE buffer.
            unsafe {
                if is_begin {
                    queue.BeginEvent(
                        WINPIX_EVENT_UNICODE_VERSION,
                        Some(wide.as_ptr().cast()),
                        (wide.len() * 2) as u32,
                    );
                } else {
                    queue.SetMarker(
                        WINPIX_EVENT_UNICODE_VERSION,
                        Some(wide.as_ptr().cast()),
                        (wide.len() * 2) as u32,
                    );
                }
            }
            return;
        }
    }
    if !on() {
        return;
    }
    let ptr = if bytes.is_empty() {
        None
    } else {
        Some(bytes.as_ptr().cast())
    };
    // SAFETY: live host command queue.
    unsafe {
        if is_begin {
            queue.BeginEvent(metadata, ptr, bytes.len() as u32);
        } else {
            queue.SetMarker(metadata, ptr, bytes.len() as u32);
        }
    }
}

/// Forwards a guest command-queue `EndEvent`.
pub(crate) fn forward_queue_end(queue: &ID3D12CommandQueue) {
    if crate::graph_dump::active() {
        crate::graph_dump::pop_event_scope();
    }
    if !on() {
        return;
    }
    if let Some(rt) = runtime() {
        // SAFETY: live host command queue.
        unsafe { (rt.end_queue)(queue.as_raw()) };
        return;
    }
    // SAFETY: live host command queue.
    unsafe { queue.EndEvent() };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_ildn_and_psv0_shader_names() {
        // Synthetic DXBC with an ILDN chunk.
        let pdb = b"X:\\americas\\XboxBvhBuilder\\CopyAndCompactBVH.pdb\0";
        let mut blob = Vec::new();
        blob.extend_from_slice(b"DXBC");
        blob.extend_from_slice(&[0u8; 24]);
        blob.extend_from_slice(&1u32.to_le_bytes()); // part count
        blob.extend_from_slice(&36u32.to_le_bytes()); // part offset
        blob.extend_from_slice(b"ILDN");
        blob.extend_from_slice(&((4 + pdb.len()) as u32).to_le_bytes());
        blob.extend_from_slice(&[0u8; 4]);
        blob.extend_from_slice(pdb);
        assert_eq!(
            extract_container_name(&blob).as_deref(),
            Some("CopyAndCompactBVH")
        );

        // Embedded engine symbol in raw container bytes.
        let raw = b"\x00\x00CS_GenerateShadowMasks_HairOnly_13d14336_Wrapped\x00";
        assert_eq!(
            extract_container_name(raw).as_deref(),
            Some("CS_GenerateShadowMasks_HairOnly_13d14336_Wrapped")
        );
    }

    #[test]
    fn formats_deterministic_pso_names() {
        assert_eq!(
            format_pso_name(&[(
                "compute",
                "0a5ecfee6b79e13b",
                Some("shadowmask:CS_GenerateShadowMasks_HairOnly")
            )]),
            "PSO_CS_0a5ecfee6b79e13b shadowmask:CS_GenerateShadowMasks_HairOnly"
        );
        assert_eq!(
            format_pso_name(&[
                ("mesh", "d4111a6e6ea49d91", Some("MSNC_VS_BakeDecorations")),
                ("pixel", "c0a7fe77b1862e10", Some("PS_BakeDecorations_0000")),
            ]),
            "PSO_MS_d4111a6e6ea49d91+PS_c0a7fe77b1862e10 MSNC_VS_BakeDecorations + PS_BakeDecorations_0000"
        );
    }

    #[test]
    fn decodes_guest_pix_event_payloads() {
        let wide: Vec<u8> = "GBufferPass\0"
            .encode_utf16()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(
            decode_guest_event_label(WINPIX_EVENT_UNICODE_VERSION, &wide).as_deref(),
            Some("GBufferPass")
        );
        assert_eq!(
            decode_guest_event_label(WINPIX_EVENT_ANSI_VERSION, b"ShadowCascades\0").as_deref(),
            Some("ShadowCascades")
        );
        let mut blob = vec![0u8; 16];
        blob.extend_from_slice(b"ScreenProbes_Resolve\0");
        assert_eq!(
            decode_guest_event_label(WINPIX_EVENT_PIX3BLOB_V2, &blob).as_deref(),
            Some("ScreenProbes_Resolve")
        );
    }

    #[test]
    fn parses_catalog_name_pairs() {
        let sample = r#"{
  "shaders": [
    {
      "name": "shadowmask:CS_GenerateShadowMasks_HairOnly_13d14336_Wrapped",
      "victory_hash": "0a5ecfee6b79e13b"
    }
  ]
}"#;
        let mut map = HashMap::new();
        parse_catalog_names(sample.as_bytes(), &mut map);
        assert_eq!(
            map.get("0a5ecfee6b79e13b").map(String::as_str),
            Some("shadowmask:CS_GenerateShadowMasks_HairOnly_13d14336_Wrapped")
        );

        // Minified single-line JSON with nested objects and both field orders.
        let minified = concat!(
            r#"{"pe_embedded_shaders":{"XboxBvhBuilder.dll":[{"offset":"0x24b00","name":"CopyAndCompactBVH","victory_hash":"b0fc38d36f25b863","isa":{"inst_count":54}}]},"#,
            r#""xcl_intro_lighting_32":[{"xcl_hash":"9152d4be5adb2b25","victory_hash":"9c15f00bc28065f6","name":"CS_GatherRaymarched"}]}"#
        );
        let mut min_map = HashMap::new();
        parse_catalog_names(minified.as_bytes(), &mut min_map);
        assert_eq!(min_map.get("b0fc38d36f25b863").map(String::as_str), Some("CopyAndCompactBVH"));
        assert_eq!(min_map.get("9c15f00bc28065f6").map(String::as_str), Some("CS_GatherRaymarched"));

        // Verify printf `%` escaping for WinPixEventRuntime formatString exports.
        assert_eq!(pix_cstr("Pass 100% OK\0tail").unwrap().to_str().unwrap(), "Pass 100%% OK tail");

        // If a shader catalog is configured via VICTORY_SHADER_CATALOG or TOOLKIT_ROOT,
        // verify real minified parsing speed & count.
        let real_catalog = std::env::var_os("VICTORY_SHADER_CATALOG")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| {
                std::env::var_os("TOOLKIT_ROOT")
                    .filter(|v| !v.is_empty())
                    .map(|r| PathBuf::from(r).join(r"catalogs\shader_catalog.json"))
            });
        if let Some(path) = real_catalog
            && let Ok(bytes) = std::fs::read(&path)
        {
            let mut real_map = HashMap::new();
            parse_catalog_names(&bytes, &mut real_map);
            assert!(real_map.len() >= 25_000, "expected >= 25k entries, got {}", real_map.len());
            assert!(
                real_map
                    .get("0a5ecfee6b79e13b")
                    .is_some_and(|n| n.contains("CS_GenerateShadowMasks_HairOnly"))
            );
            assert!(
                real_map
                    .get("7168dd781ca7efb9")
                    .is_some_and(|n| n.contains("CS_RayPrePass_Opaque_SSR"))
            );
        }
    }
}
