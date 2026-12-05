//! Deterministic driver static-sampler slots for NVIDIA pipeline-library and
//! driver-cache PSOs.
//!
//! Unifies persistent cache-dir ordered priming (`VICTORY_SAMPLER_ORDER`,
//! default ON, exclusive cross-process append) with slot-keyed pipeline-library
//! caching and the `VICTORY_STATIC_SAMPLER_TABLE=bypass` escape hatch
//! (adapted from NewtonMiles `8d7300da0`).
//!
//! The NVIDIA D3D12 driver keeps static samplers in a per-process table in the
//! order they are first created, and embeds those table indices in compiled
//! pipelines. Every distinct static sampler is persisted in `static-samplers.txt`
//! beside the pipeline library, primed in that order right after device creation
//! ([`init`] / [`prime`]), and held in pinned root signatures for the lifetime
//! of the process. Newly encountered samplers ([`know`] / [`prepare`]) are
//! appended under an exclusive file lock so parallel processes (`victory warm`,
//! live runs) agree on slot indices.

use std::collections::HashSet;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use victory_shader::emit::StaticSampler;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    Table,
    Bypass,
}

fn mode_from(table: Option<&str>, order: Option<&str>) -> Mode {
    match table {
        Some("1" | "table") => Mode::Table,
        Some("bypass") => Mode::Bypass,
        Some("0" | "off") => Mode::Off,
        _ => match order {
            Some("0") => Mode::Off,
            _ => Mode::Table,
        },
    }
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        mode_from(
            std::env::var("VICTORY_STATIC_SAMPLER_TABLE").ok().as_deref(),
            std::env::var("VICTORY_SAMPLER_ORDER").ok().as_deref(),
        )
    })
}

static DIR: OnceLock<PathBuf> = OnceLock::new();
static READ_ONLY: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the sampler list in `dir` (the cache's `pipelines` folder) from now on.
pub(crate) fn use_folder(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// Supplies a read-only folder containing `static-samplers.txt` (used by
/// `victory warm` when no writable library folder is configured).
pub(super) fn read_only(dir: PathBuf) {
    let _ = READ_ONLY.set(dir);
}

fn writable_folder() -> Option<PathBuf> {
    super::library::folder().or_else(|| DIR.get().cloned())
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) enum Cache {
    Usual,
    Bypass,
    Ordered([u8; 16]),
}

thread_local! {
    static CURRENT: std::cell::Cell<Cache> = const { std::cell::Cell::new(Cache::Usual) };
}

pub(super) fn current() -> Cache {
    CURRENT.get()
}

pub(super) struct Scope(Cache);
impl Scope {
    pub(super) fn enter(cache: Cache) -> Self {
        Self(CURRENT.replace(cache))
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

/// The persisted sampler list, beside the pipeline library.
const SAMPLERS_FILE: &str = "static-samplers.txt";
const EPOCH_PREFIX: &str = "# epoch ";
/// Safety cap well below the NVIDIA driver's internal static-sampler limit
/// (~2,032); the full shader set uses ~28 distinct static samplers.
const MAX_STATIC_SAMPLERS: usize = 1024;

/// A static sampler as the host receives it: filter, the three address modes,
/// LOD bias bits, max anisotropy, comparison func, border color, min/max LOD bits.
type SamplerKey = [u32; 10];

fn sampler_key(s: &D3D12_STATIC_SAMPLER_DESC) -> SamplerKey {
    [
        s.Filter.0 as u32,
        s.AddressU.0 as u32,
        s.AddressV.0 as u32,
        s.AddressW.0 as u32,
        s.MipLODBias.to_bits(),
        s.MaxAnisotropy,
        s.ComparisonFunc.0 as u32,
        s.BorderColor.0 as u32,
        s.MinLOD.to_bits(),
        s.MaxLOD.to_bits(),
    ]
}

fn static_sampler_key(s: &StaticSampler, aniso_point_mip_supported: bool) -> SamplerKey {
    [
        s.filter_for_host(aniso_point_mip_supported),
        crate::sampler::address_mode(s.address[0]).0 as u32,
        crate::sampler::address_mode(s.address[1]).0 as u32,
        crate::sampler::address_mode(s.address[2]).0 as u32,
        s.mip_lod_bias.to_bits(),
        s.max_anisotropy,
        s.comparison,
        s.border,
        s.min_lod.to_bits(),
        s.max_lod.to_bits(),
    ]
}

fn key_to_desc(k: SamplerKey, register: u32) -> D3D12_STATIC_SAMPLER_DESC {
    D3D12_STATIC_SAMPLER_DESC {
        Filter: D3D12_FILTER(k[0] as i32),
        AddressU: D3D12_TEXTURE_ADDRESS_MODE(k[1] as i32),
        AddressV: D3D12_TEXTURE_ADDRESS_MODE(k[2] as i32),
        AddressW: D3D12_TEXTURE_ADDRESS_MODE(k[3] as i32),
        MipLODBias: f32::from_bits(k[4]),
        MaxAnisotropy: k[5],
        ComparisonFunc: D3D12_COMPARISON_FUNC(k[6] as i32),
        BorderColor: D3D12_STATIC_BORDER_COLOR(k[7] as i32),
        MinLOD: f32::from_bits(k[8]),
        MaxLOD: f32::from_bits(k[9]),
        ShaderRegister: register,
        RegisterSpace: 0,
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

fn line(w: &SamplerKey) -> String {
    w.iter().map(|v| format!("{v:x}")).collect::<Vec<_>>().join(" ")
}

fn parse_line(text: &str) -> Option<SamplerKey> {
    let mut words = [0u32; 10];
    let mut given = text.split_ascii_whitespace();
    for w in &mut words {
        *w = u32::from_str_radix(given.next()?, 16).ok()?;
    }
    given.next().is_none().then_some(words)
}

fn parse_samplers_text(text: &str) -> Option<(u64, Vec<SamplerKey>)> {
    let mut epoch: Option<u64> = None;
    let mut order = Vec::new();
    let mut seen = HashSet::new();
    let mut saw_any_line = false;
    for raw in text.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        saw_any_line = true;
        if let Some(rest) = trimmed.strip_prefix(EPOCH_PREFIX) {
            if epoch.is_some() || !order.is_empty() {
                return None;
            }
            let parsed = u64::from_str_radix(rest.trim(), 16).ok().filter(|&e| e != 0)?;
            epoch = Some(parsed);
            continue;
        }
        let key = parse_line(trimmed)?;
        if !seen.insert(key) || order.len() >= MAX_STATIC_SAMPLERS {
            return None;
        }
        order.push(key);
    }
    if !saw_any_line {
        return None;
    }
    // Headerless text lists (one sampler per line) use deterministic epoch 1.
    Some((epoch.unwrap_or(1), order))
}

fn read_samplers_file(dir: &Path) -> Option<(u64, Vec<SamplerKey>)> {
    let file = std::fs::File::open(dir.join(SAMPLERS_FILE)).ok()?;
    let mut text = String::new();
    // Bounded read well above 1,024 lines (~96 bytes each).
    file.take(128 * 1024).read_to_string(&mut text).ok()?;
    parse_samplers_text(&text)
}

#[cfg(test)]
fn write_samplers_file(dir: &Path, epoch: u64, order: &[SamplerKey]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let mut out = format!("{EPOCH_PREFIX}{epoch:x}\n");
    for key in order {
        out.push_str(&line(key));
        out.push('\n');
    }
    super::library::write_atomically(&dir.join(SAMPLERS_FILE), out.as_bytes())
}

fn register_dummy_samplers(
    device: &ID3D12Device,
    keys: &[SamplerKey],
) -> windows::core::Result<ID3D12RootSignature> {
    let descs: Vec<D3D12_STATIC_SAMPLER_DESC> = keys
        .iter()
        .enumerate()
        .map(|(i, &k)| key_to_desc(k, i as u32))
        .collect();
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 0,
                pParameters: std::ptr::null(),
                NumStaticSamplers: descs.len() as u32,
                pStaticSamplers: descs.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    // SAFETY: `descs` is live through serialization and root signature creation.
    unsafe {
        let mut blob: Option<ID3DBlob> = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

/// Opens `static-samplers.txt` exclusively for this process (others wait up to
/// 10 seconds), preventing concurrent `victory warm` workers or runs from
/// interleaving their sampler order.
fn open_alone(dir: &Path) -> std::io::Result<std::fs::File> {
    use std::os::windows::fs::OpenOptionsExt;
    std::fs::create_dir_all(dir)?;
    let path = dir.join(SAMPLERS_FILE);
    let began = Instant::now();
    loop {
        match std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(0)
            .open(&path)
        {
            Ok(file) => return Ok(file),
            Err(e) if began.elapsed() < Duration::from_secs(10) => {
                let _ = e;
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => return Err(e),
        }
    }
}

fn new_epoch() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64);
    let pid = u64::from(std::process::id());
    (nanos ^ pid.wrapping_mul(0x9e37_79b9_7f4a_7c15)).max(1)
}

pub(crate) fn aniso_point_mip(device: &ID3D12Device) -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS19::default();
        // SAFETY: the feature query writes the structure of the given size.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS19,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        }
        .is_ok()
            && options.AnisoFilterWithPointMipSupported.as_bool()
    })
}

struct Table {
    device: ID3D12Device,
    epoch: u64,
    order: Vec<SamplerKey>,
    roots: Vec<ID3D12RootSignature>,
    writable: Option<PathBuf>,
    usable: bool,
}

// SAFETY: D3D12 device and root signatures are free-threaded.
unsafe impl Send for Table {}

static TABLE: OnceLock<Mutex<Table>> = OnceLock::new();
/// Samplers already registered in this process, for [`know`]'s lock-free read fast path.
static SEEN: RwLock<Option<HashSet<SamplerKey>>> = RwLock::new(None);

/// What `victory warm` folds into its fingerprint: pipelines compiled under a
/// different static-sampler order will miss the driver cache.
pub(crate) fn order() -> Vec<u8> {
    if mode() != Mode::Table {
        return Vec::new();
    }
    let mut bytes = b"static samplers in one order, made first\n".to_vec();
    let folder = writable_folder().or_else(|| READ_ONLY.get().cloned());
    if let Some(listed) = folder.and_then(|d| std::fs::read(d.join(SAMPLERS_FILE)).ok()) {
        bytes.extend(listed);
    }
    bytes
}

/// Primes the persisted static samplers in exact file order on device creation,
/// before any pipeline or external library creates a root signature.
/// Idempotent: calling [`init`] or [`prime`] more than once is a no-op.
pub(crate) fn init(device: &ID3D12Device) {
    if mode() != Mode::Table {
        return;
    }
    TABLE.get_or_init(|| {
        let writable = writable_folder();
        let existing = writable
            .as_ref()
            .or_else(|| READ_ONLY.get())
            .and_then(|p| read_samplers_file(p));
        let (epoch, order) = existing.unwrap_or_else(|| (new_epoch(), Vec::new()));
        let mut roots = Vec::new();
        let usable = order.is_empty()
            || match register_dummy_samplers(device, &order) {
                Ok(root) => {
                    roots.push(root);
                    true
                }
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "static sampler registration failed; making affected PSOs fresh"
                    );
                    false
                }
            };
        if usable && !order.is_empty() {
            let mut seen = SEEN.write().unwrap_or_else(|e| e.into_inner());
            seen.get_or_insert_default().extend(order.iter().copied());
        }
        tracing::info!(
            count = order.len(),
            epoch,
            usable,
            "static sampler table initialized"
        );
        Mutex::new(Table {
            device: device.clone(),
            epoch,
            order,
            roots,
            writable,
            usable,
        })
    });
}

/// Alias for [`init`] used by device-creation priming sites.
#[allow(dead_code)]
pub(crate) fn prime(device: &ID3D12Device) {
    init(device);
}

// Different processes may extend the same table in a different order if unsynced.
// Include the slots of this root's samplers in the key; appending other slots
// does not invalidate earlier PSOs.
fn cache_id(epoch: u64, slots: impl Iterator<Item = usize>) -> Cache {
    let mut h = blake3::Hasher::new();
    h.update(&epoch.to_le_bytes());
    for slot in slots {
        h.update(&(slot as u32).to_le_bytes());
    }
    Cache::Ordered(h.finalize().as_bytes()[..16].try_into().unwrap())
}

fn sync_keys(table: &mut Table, device: &ID3D12Device, keys: &[SamplerKey]) -> bool {
    if !table.usable {
        return false;
    }
    if keys.iter().all(|k| table.order.contains(k)) {
        return true;
    }
    let mut file = match table.writable.as_deref() {
        Some(dir) => match open_alone(dir) {
            Ok(f) => Some(f),
            Err(error) => {
                tracing::warn!(
                    %error,
                    "static sampler table could not be locked; making affected PSOs fresh"
                );
                table.usable = false;
                return false;
            }
        },
        None => None,
    };

    // Merge any entries written by another process since our last sync first so
    // driver slot indices match the on-disk file across processes.
    let mut from_disk = Vec::new();
    let mut file_was_empty = true;
    let mut needs_newline = false;
    let mut rewrite_whole = false;
    if let Some(f) = &mut file {
        let mut text = String::new();
        let _ = f.read_to_string(&mut text);
        if !text.trim().is_empty() {
            file_was_empty = false;
            needs_newline = !text.ends_with('\n');
            match parse_samplers_text(&text) {
                Some((disk_epoch, disk_order)) => {
                    if table.order.is_empty() {
                        table.epoch = disk_epoch;
                    }
                    for k in disk_order {
                        if !table.order.contains(&k) && !from_disk.contains(&k) {
                            from_disk.push(k);
                        }
                    }
                }
                None => {
                    // Corrupt file on disk: rewrite cleanly from our known table.
                    rewrite_whole = true;
                }
            }
        }
    }

    let mut mine = Vec::new();
    for k in keys {
        if !table.order.contains(k) && !from_disk.contains(k) && !mine.contains(k) {
            mine.push(*k);
        }
    }

    let mut to_register = Vec::with_capacity(from_disk.len() + mine.len());
    to_register.extend_from_slice(&from_disk);
    to_register.extend_from_slice(&mine);

    if to_register.is_empty() {
        return true;
    }
    if table.order.len() + to_register.len() > MAX_STATIC_SAMPLERS {
        table.usable = false;
        return false;
    }
    match register_dummy_samplers(device, &to_register) {
        Ok(root) => table.roots.push(root),
        Err(error) => {
            tracing::warn!(
                %error,
                "new static sampler registration failed; making affected PSOs fresh"
            );
            table.usable = false;
            return false;
        }
    }
    table.order.extend_from_slice(&to_register);

    if let Some(f) = &mut file {
        let write_result = if file_was_empty || rewrite_whole {
            let mut out = format!("{EPOCH_PREFIX}{:x}\n", table.epoch);
            for k in &table.order {
                out.push_str(&line(k));
                out.push('\n');
            }
            f.set_len(0)
                .and_then(|()| f.seek(SeekFrom::Start(0)))
                .and_then(|_| f.write_all(out.as_bytes()))
        } else if !mine.is_empty() {
            let mut append = String::new();
            if needs_newline {
                append.push('\n');
            }
            for k in &mine {
                append.push_str(&line(k));
                append.push('\n');
            }
            f.seek(SeekFrom::End(0))
                .and_then(|_| f.write_all(append.as_bytes()))
        } else {
            Ok(())
        };
        if let Err(error) = write_result {
            tracing::warn!(
                %error,
                "static sampler table could not be saved; making affected PSOs fresh"
            );
            table.usable = false;
            return false;
        }
    }
    drop(file);

    let mut seen = SEEN.write().unwrap_or_else(|e| e.into_inner());
    seen.get_or_insert_default().extend(to_register);
    true
}

/// Ensures translated shader static samplers are registered in deterministic
/// order when a host device has already been initialized (never opens a device
/// during offline translation).
pub(crate) fn know(samplers: &[StaticSampler]) {
    if samplers.is_empty() || mode() != Mode::Table {
        return;
    }
    let Some(lock) = TABLE.get() else {
        return;
    };
    let device = {
        let table = lock.lock().unwrap_or_else(|e| e.into_inner());
        if !table.usable {
            return;
        }
        table.device.clone()
    };
    let supported = aniso_point_mip(&device);
    let keys: Vec<SamplerKey> = samplers
        .iter()
        .map(|s| static_sampler_key(s, supported))
        .collect();
    {
        let seen = SEEN.read().unwrap_or_else(|e| e.into_inner());
        if seen.as_ref().is_some_and(|s| keys.iter().all(|k| s.contains(k))) {
            return;
        }
    }
    let mut table = lock.lock().unwrap_or_else(|e| e.into_inner());
    let _ = sync_keys(&mut table, &device, &keys);
}

/// Registers any unseen D3D12 static samplers in deterministic order and
/// returns the pipeline-library caching mode for this root signature.
pub(crate) fn prepare(device: &ID3D12Device, descs: &[D3D12_STATIC_SAMPLER_DESC]) -> Cache {
    if descs.is_empty() {
        return Cache::Usual;
    }
    match mode() {
        Mode::Off => return Cache::Usual,
        Mode::Bypass => return Cache::Bypass,
        Mode::Table => {}
    }
    let Some(lock) = TABLE.get() else {
        return Cache::Bypass;
    };
    let mut table = lock.lock().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<_> = descs.iter().map(sampler_key).collect();
    if !sync_keys(&mut table, device, &keys) {
        return Cache::Bypass;
    }
    cache_id(
        table.epoch,
        keys.iter()
            .map(|key| table.order.iter().position(|k| k == key).unwrap()),
    )
}

#[cfg(test)]
mod tests;
