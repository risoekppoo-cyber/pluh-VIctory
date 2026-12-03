//! Textures shaders write that the title's own code then reads on the CPU.
//! On the console the CPU and the GPU share memory, so what a compute pass
//! stores into a texture is in title memory for the CPU to read. Here it stays
//! in the texture's host copy. The title's ocean is one: its wave passes write
//! a 256x256 height map (R32_FLOAT) and a displacement map (R32G32_FLOAT), and
//! its CPU code samples both, which is what boats float on; it read memory
//! nothing had written (run rw1, `VICTORY_READ_WATCH=1`: about 30 places in
//! the title read those two kinds), and boats sank.
//!
//! For textures of the kinds in `VICTORY_TEXTURE_BACK` (comma-separated
//! `<width>x<height>f<format>`; unset or `1`: the four water formats found by
//! the upstream trace; `0`: none), a list in which shaders write one copies it
//! into a read-back buffer of ours when it closes, and once the list has run
//! the texels are tiled into the texture's title memory in the console's
//! layout, as the console's GPU would have left them.
//!
//! shortcut: by kind, not by texture: textures of those kinds the title never
//! reads are copied back too (about a megabyte per such list). The copy shows
//! what the list's last write left; a title read in between sees the frame
//! before, as it would before the console's GPU has run.
//!
//! A texture of one of those kinds whose console layout this fork cannot
//! address (`Layout::addressable`: the pipe and bank XOR modes have no table
//! but the one `configure_render_xor` fits) is not copied back at all: the
//! copy could only be dropped, and its bytes are named once
//! ([`unaddressable`]) instead.
//!
//! Read-back buffers up to 16 MiB are kept in a power-of-two spare pool
//! ([`read_back_buffer`]), capped at 64 MiB on 32 GiB hosts (256 MiB otherwise,
//! `VICTORY_READBACK_POOL_MB`) and trimmed under host memory pressure
//! ([`trim_spare`]). Tiling and writing run off the relay thread by default
//! (`VICTORY_TEXBACK_ASYNC=0` disables), coalescing multiple copies of the same
//! allocation, reusing a per-thread scratch buffer, and holding `TICKETS` only
//! across the final validity check and write.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use crate::object::This;

/// The kinds copied back: (width, height, format).
fn kinds() -> &'static [(u64, u32, u32)] {
    static KINDS: OnceLock<Vec<(u64, u32, u32)>> = OnceLock::new();
    KINDS.get_or_init(|| {
        const DEFAULT: &str = "256x256f41,256x256f16,64x64f16,128x128f36";
        let list = match std::env::var("VICTORY_TEXTURE_BACK").as_deref() {
            Ok("1") | Err(_) => DEFAULT.to_owned(),
            Ok(spec) => spec.to_owned(),
        };
        let kinds: Vec<(u64, u32, u32)> = list
            .split(',')
            .filter_map(|k| {
                let (size, format) = k.trim().split_once('f')?;
                let (w, h) = size.split_once('x')?;
                Some((w.parse().ok()?, h.parse().ok()?, format.parse().ok()?))
            })
            .collect();
        if !kinds.is_empty() {
            tracing::info!(?kinds, "textures of these kinds that shaders write are copied back into title memory (VICTORY_TEXTURE_BACK)");
        }
        kinds
    })
}

/// Whether title texture `resource` is of a kind copied back.
pub(crate) fn wanted(resource: This) -> bool {
    let kinds = kinds();
    !kinds.is_empty()
        && crate::resource::texture_kind(resource).is_some_and(|k| kinds.contains(&k))
}

/// An outstanding write to a specific allocation. Mapping and resource
/// changes invalidate only the writes that could touch the replaced memory.
struct Ticket {
    owner: usize,
    at: usize,
    end: usize,
    valid: AtomicBool,
}

static TICKETS: Mutex<Vec<Weak<Ticket>>> = Mutex::new(Vec::new());
static TRACKING: AtomicBool = AtomicBool::new(false);

fn track(owner: usize, at: usize, end: usize) -> Arc<Ticket> {
    let ticket = Arc::new(Ticket { owner, at, end, valid: AtomicBool::new(true) });
    let mut tickets = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
    tickets.retain(|weak| weak.strong_count() != 0);
    tickets.push(Arc::downgrade(&ticket));
    TRACKING.store(true, Ordering::Relaxed);
    ticket
}

fn invalidate(matches: impl Fn(&Ticket) -> bool) {
    if !TRACKING.load(Ordering::Relaxed) {
        return;
    }
    TICKETS.lock().unwrap_or_else(|e| e.into_inner()).retain(|weak| {
        let Some(ticket) = weak.upgrade() else { return false };
        if matches(&ticket) {
            ticket.valid.store(false, Ordering::Release);
        }
        true
    });
}

pub(crate) fn released(owner: usize) {
    invalidate(|ticket| ticket.owner == owner);
}

pub(crate) fn replaced(at: usize) {
    invalidate(|ticket| ticket.at == at);
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    invalidate(|ticket| at < ticket.end && ticket.at < end);
}

pub(crate) struct Target {
    pub(crate) copy: Arc<crate::resource::HostTexture>,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Target {
    pub(crate) fn new(resource: This) -> Option<Self> {
        // (Not held across the copy below: `title_memory_reading` says it is
        // not to be taken twice by one thread, and a making reads title
        // memory too.)
        let (layout, at, size) = {
            let _mapping = crate::watch::title_memory_reading();
            crate::resource::title_texture(resource)?
        };
        // A layout no addressing is known for cannot be tiled back: `walk`
        // refuses exactly what `addressable` refuses, so a copy would only
        // buy a read-back, a stall to map it, and a read of the whole
        // allocation that the tiling throws away. Nothing is copied back
        // instead, and the kind is named once ([unaddressable]).
        if !layout.addressable() {
            unaddressable(&layout);
            return None;
        }
        // Keep the host copy independently of the title's resource lifetime.
        let copy = crate::resource::host_copy(resource)?;
        let end = at.checked_add(size).filter(|&end| at != 0 && end > at)?;
        let ticket = track(resource as usize, at, end);
        Some(Self { copy, layout, ticket })
    }

    pub(crate) fn owner(&self) -> usize { self.ticket.owner }
}

/// Says once per kind that a texture shaders write cannot be copied back:
/// its console layout is one no addressing is written for here (the pipe and
/// bank XOR modes `_X` and `_T`, or MSAA), so `Layout::offset` refuses
/// every texel and nothing this code tiles could ever reach title memory.
///
/// Named rather than silent because this is where a missing layout shows
/// itself, and the title's own CPU reads of such a texture see stale memory.
/// Only the console's 256x256 32-bit `_X` plane is addressed today
/// (`Layout::configure_render_xor`): the other kinds `VICTORY_TEXTURE_BACK`
/// names have no table of their own here, so this line is what names one of
/// them rather than dropping its bytes in silence.
fn unaddressable(layout: &victory_formats::texture::Layout) {
    /// Kinds said so far: enough to cover the handful `VICTORY_TEXTURE_BACK`
    /// names, and a bound on a title with many.
    static SAID: Mutex<Vec<(u32, u32, u32, u32, u32, u32, u64)>> = Mutex::new(Vec::new());
    let d = &layout.desc;
    let kind = (d.width, d.height, d.element_bytes, d.block, d.samples, d.swizzle.0, layout.size);
    let first = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.contains(&kind) || said.len() >= 16 {
            false
        } else {
            said.push(kind);
            true
        }
    };
    if first {
        tracing::warn!(
            width = d.width,
            height = d.height,
            element_bytes = d.element_bytes,
            swizzle = d.swizzle.0,
            samples = d.samples,
            bytes = layout.size,
            "a texture shaders write has a console layout this build cannot address: its bytes cannot be copied back into title memory"
        );
    }
}

/// A read-back buffer nothing holds.
struct Spare(ID3D12Resource);

// SAFETY: a D3D12 buffer (free-threaded), touched by nobody while it is spare.
unsafe impl Send for Spare {}

/// Spare read-back buffers by power-of-two size, and their total bytes.
static SPARE: Mutex<(BTreeMap<u64, Vec<Spare>>, u64)> = Mutex::new((BTreeMap::new(), 0));
/// Default spare byte caps (64 MiB on 32 GiB hosts, 256 MiB otherwise) and
/// largest single pooled buffer (16 MiB).
const SPARE_CAP_LIMITED: u64 = 64 << 20;
const SPARE_CAP_DEFAULT: u64 = 256 << 20;
const SPARE_MAX_BUFFER: u64 = 16 << 20;
/// Read-back buffers reused from the spare pool, and newly created, since start.
static SPARE_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether read-back buffers are kept and reused (on unless `VICTORY_READBACK_POOL=0`).
fn pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_READBACK_POOL").is_none_or(|v| v != "0"))
}

fn spare_cap_for(limited_ram: bool) -> u64 {
    if limited_ram { SPARE_CAP_LIMITED } else { SPARE_CAP_DEFAULT }
}

/// The most bytes of read-back buffers kept spare (`VICTORY_READBACK_POOL_MB`;
/// defaults to 64 MiB on 32 GiB hosts, 256 MiB otherwise).
fn spare_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_READBACK_POOL_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map_or_else(|| spare_cap_for(crate::residency::limited_host_ram()), |mb| mb << 20)
    })
}

/// The recurring water copies need small readbacks even under pressure.
/// Keep at most four per small size class (under 8 MiB combined), one
/// per class under critical commit (under 2 MiB), and none after an OOM.
fn pressure_keep(size: u64, critical: bool, refused: bool) -> usize {
    if refused || size > 1 << 20 { 0 } else if critical { 1 } else { 4 }
}

/// Releases idle readbacks beyond the working set outside the pool lock.
pub(crate) fn trim_spare() {
    let critical = crate::residency::critical_commit();
    let refused = crate::residency::upload_refused();
    let mut gone = Vec::new();
    {
        let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let mut freed = 0;
        for (&size, buffers) in &mut all.0 {
            let keep = pressure_keep(size, critical, refused);
            if buffers.len() > keep {
                freed += (buffers.len() - keep) as u64 * size;
                gone.extend(buffers.drain(keep..));
            }
        }
        all.1 -= freed;
    }
    drop(gone);
}

/// The size a buffer of `total` bytes is pooled at; 0: not pooled.
fn pool_size(total: u64, on: bool) -> u64 {
    let size = total.max(64 << 10).next_power_of_two();
    if on && size <= SPARE_MAX_BUFFER { size } else { 0 }
}

/// A read-back buffer of at least `total` bytes in COPY_DEST, and its pool
/// size (0: not pooled).
fn read_back_buffer(host: &crate::host::Host, total: u64) -> Option<(ID3D12Resource, u64)> {
    let size = pool_size(total, pool_on());
    if size != 0 {
        let spare = {
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            let taken = all.0.get_mut(&size).and_then(Vec::pop);
            if taken.is_some() {
                all.1 -= size;
            }
            taken
        };
        if let Some(Spare(buffer)) = spare {
            SPARE_STATS[0].fetch_add(1, Ordering::Relaxed);
            return Some((buffer, size));
        }
    }
    let made = if size != 0 { size } else { total };
    let buffer = host.read_back_buffer(made)?;
    SPARE_STATS[1].fetch_add(1, Ordering::Relaxed);
    crate::host::name(&buffer, || format!("texback read-back buffer of {made} bytes"));
    Some((buffer, size))
}

/// Shared ownership of a read-back D3D12 resource so the relay thread can hand
/// it directly to the async writer without mapping or copying on the relay
/// thread, returning the resource to [`SPARE`] only when both the command list
/// and the writer have released it.
struct ReadbackBuffer {
    buffer: ID3D12Resource,
    /// The buffer's pool size ([`read_back_buffer`]); 0: unpooled.
    pooled: u64,
}

// SAFETY: a D3D12 readback buffer is free-threaded; once the GPU fence for its
// recording list completes, only the single async writer thread (or synchronous
// `land`) maps and reads it before dropping its `Arc`.
unsafe impl Send for ReadbackBuffer {}
unsafe impl Sync for ReadbackBuffer {}

/// Returns a pooled buffer to [`SPARE`] once both the command list (after reset)
/// and any queued async [`Landing`] have released it.
impl Drop for ReadbackBuffer {
    fn drop(&mut self) {
        if self.pooled != 0 {
            let max_count = if crate::residency::pressured() {
                pressure_keep(self.pooled, crate::residency::critical_commit(), crate::residency::upload_refused())
            } else if crate::residency::upload_refused() {
                0
            } else {
                usize::MAX
            };
            let mut all = SPARE.lock().unwrap_or_else(|e| e.into_inner());
            if all.0.get(&self.pooled).map_or(0, Vec::len) < max_count && all.1 + self.pooled <= spare_most() {
                all.1 += self.pooled;
                all.0.entry(self.pooled).or_default().push(Spare(self.buffer.clone()));
            }
        }
    }
}

/// The readback resources and the allocation the pixels belong to.
pub(crate) struct Back {
    buffer: Arc<ReadbackBuffer>,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
}

impl Back {
    pub(crate) fn range(&self) -> (usize, usize) {
        (self.ticket.at, self.ticket.end)
    }
}

/// Records a host copy from a texture already in COPY_SOURCE.
pub(crate) fn record(list: &ID3D12GraphicsCommandList, target: Target) -> Option<Back> {
    if !target.ticket.valid.load(Ordering::Acquire) {
        return None;
    }
    let host = crate::host::host()?;
    let texture = &target.copy.texture;
    // SAFETY: a live texture kept through the command list's state tracking.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels.max(1));
    let subresources = mips * u32::from(desc.DepthOrArraySize.max(1));
    let n = subresources as usize;
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n];
    let mut rows = vec![0u32; n];
    let mut total = 0u64;
    // SAFETY: out arrays of `n` entries.
    unsafe {
        host.device.GetCopyableFootprints(
            &desc,
            0,
            subresources,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        )
    };
    // The last footprint's advertised extent can omit row-end padding.
    // The tiler reads a pitched slice, so the mapped buffer must include it.
    for (footprint, &rows) in footprints.iter().zip(&rows) {
        let format = footprint.Footprint;
        let pitched = u64::from(format.RowPitch)
            .checked_mul(u64::from(rows))?
            .checked_mul(u64::from(format.Depth))?;
        total = total.max(footprint.Offset.checked_add(pitched)?);
    }
    let (buffer, pooled) = read_back_buffer(host, total)?;
    for (i, footprint) in footprints.iter().enumerate() {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
        };
        // SAFETY: an open list; the texture is in the copy-source state.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    }
    Some(Back {
        buffer: Arc::new(ReadbackBuffer { buffer, pooled }),
        footprints,
        rows,
        mips,
        layout: target.layout,
        ticket: target.ticket,
    })
}

/// Whether texture read-backs are written into title memory on a dedicated
/// worker thread (`VICTORY_TEXBACK_ASYNC`; on unless `0`).
fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TEXBACK_ASYNC").is_none_or(|v| v != "0"))
}

/// A read-back handed to the async writer thread by `Arc`, so `Map`/`Unmap`
/// and tiling happen completely off the relay thread without an intermediate
/// heap copy.
struct Landing {
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    mips: u32,
    layout: victory_formats::texture::Layout,
    ticket: Arc<Ticket>,
    buffer: Arc<ReadbackBuffer>,
    len: usize,
}

fn stale() {
    static STALE: AtomicU64 = AtomicU64::new(0);
    let skipped = STALE.fetch_add(1, Ordering::Relaxed) + 1;
    if skipped.is_power_of_two() {
        tracing::info!(skipped, "skipping texture readbacks whose title allocation changed");
    }
}

fn log_landed(size: usize) {
    static COPIED: AtomicU64 = AtomicU64::new(0);
    let copied = COPIED.fetch_add(1, Ordering::Relaxed) + 1;
    if copied == 1 || copied.is_multiple_of(128) {
        tracing::info!(
            copied,
            bytes = size,
            buffers_reused = SPARE_STATS[0].load(Ordering::Relaxed),
            buffers_made = SPARE_STATS[1].load(Ordering::Relaxed),
            "texture readback landed"
        );
    }
}

thread_local! {
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Tiles a read-back's linear bytes (`linear_bytes`) into its title allocation
/// using per-thread `SCRATCH` and holding `TICKETS` only across the final
/// validity check and `copy_mapped`.
fn write_bytes(
    ticket: &Ticket,
    footprints: &[D3D12_PLACED_SUBRESOURCE_FOOTPRINT],
    rows: &[u32],
    mips: u32,
    layout: &victory_formats::texture::Layout,
    linear_bytes: &[u8],
) {
    use crate::land::{count, spent, stat};
    let asked = std::time::Instant::now();
    if !ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let _mapping = crate::watch::title_memory_reading();
    let working = spent(stat::TB_WAIT, asked);
    let (at, end) = (ticket.at, ticket.end);
    let size = end - at;
    SCRATCH.with_borrow_mut(|tiled| {
        tiled.resize(size, 0);
        // Keep title bytes the subresources do not cover.
        if !crate::host::read_into(at as *const u8, &mut tiled[..size]) {
            return;
        }
        for (i, (footprint, &sub_rows)) in footprints.iter().zip(rows).enumerate() {
            let (mip, slice) = (i as u32 % mips, i as u32 / mips);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let from = footprint.Offset as usize;
            let len = pitch * sub_rows as usize * f.Depth as usize;
            let Some(linear) = linear_bytes.get(from..from + len) else {
                return;
            };
            if let Err(e) = layout.tile(&mut tiled[..size], mip, slice, linear, pitch, pitch * sub_rows as usize) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(?e, mip, slice, "a texture copied back could not be tiled"));
                return;
            }
        }
        let ticket_guard = TICKETS.lock().unwrap_or_else(|e| e.into_inner());
        if !ticket.valid.load(Ordering::Acquire) {
            drop(ticket_guard);
            stale();
            return;
        }
        crate::host::copy_mapped(at as *mut u8, tiled.as_ptr(), size, true);
        drop(ticket_guard);
        crate::watch::told(&[(at, size)]);
        spent(stat::TB_WORK, working);
        count(stat::TB_WRITTEN, 1);
        log_landed(size);
    });
}

fn write_landing(landing: &Landing) {
    if !landing.ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let mut mapped = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run; `len`
    // ends with its last subresource, which it holds, and `Arc<ReadbackBuffer>`
    // prevents return to `SPARE` until after `Unmap` and drop.
    unsafe {
        if landing.buffer.buffer.Map(0, None, Some(&mut mapped)).is_err() || mapped.is_null() {
            return;
        }
        let linear = std::slice::from_raw_parts(mapped.cast::<u8>().cast_const(), landing.len);
        write_bytes(
            &landing.ticket,
            &landing.footprints,
            &landing.rows,
            landing.mips,
            &landing.layout,
            linear,
        );
        landing.buffer.buffer.Unmap(0, None);
    }
}

/// The thread that writes read-backs into title memory, coalescing multiple
/// queued landings for the same title allocation to keep only the newest.
struct Writer {
    waiting: Mutex<HashMap<usize, Landing>>,
    more: Condvar,
}

impl Writer {
    fn send(&self, landing: Landing) {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        if waiting.insert(landing.ticket.at, landing).is_some() {
            crate::land::count(crate::land::stat::TB_REPLACED, 1);
        }
        drop(waiting);
        self.more.notify_one();
    }

    fn send_many(&self, landings: impl IntoIterator<Item = Landing>) {
        let mut waiting = self.waiting.lock().unwrap_or_else(|e| e.into_inner());
        let mut pushed = false;
        for landing in landings {
            pushed = true;
            if waiting.insert(landing.ticket.at, landing).is_some() {
                crate::land::count(crate::land::stat::TB_REPLACED, 1);
            }
        }
        drop(waiting);
        if pushed {
            self.more.notify_one();
        }
    }
}

/// The async writer, if its thread could be started.
fn writer() -> Option<&'static Writer> {
    static WRITER: OnceLock<Option<&'static Writer>> = OnceLock::new();
    *WRITER.get_or_init(|| {
        let writer: &'static Writer =
            Box::leak(Box::new(Writer { waiting: Mutex::new(HashMap::new()), more: Condvar::new() }));
        let started = std::thread::Builder::new().name("texture read-backs".into()).spawn(move || loop {
            let batch: Vec<Landing> = {
                let mut waiting = writer.waiting.lock().unwrap_or_else(|e| e.into_inner());
                while waiting.is_empty() {
                    waiting = writer.more.wait(waiting).unwrap_or_else(|e| e.into_inner());
                }
                waiting.drain().map(|(_, landing)| landing).collect()
            };
            for landing in &batch {
                write_landing(landing);
            }
        });
        match started {
            Ok(_) => Some(writer),
            Err(e) => {
                tracing::warn!(error = %e, "no thread for texture read-backs: they are written where they land");
                None
            }
        }
    })
}

fn back_len(back: &Back) -> usize {
    back.footprints
        .iter()
        .zip(&back.rows)
        .map(|(f, &rows)| f.Offset as usize + f.Footprint.RowPitch as usize * rows as usize * f.Footprint.Depth as usize)
        .max()
        .unwrap_or(0)
}

fn prepare_landing(back: &Back) -> Option<Landing> {
    if !back.ticket.valid.load(Ordering::Acquire) {
        stale();
        return None;
    }
    Some(Landing {
        footprints: back.footprints.clone(),
        rows: back.rows.clone(),
        mips: back.mips,
        layout: back.layout.clone(),
        ticket: back.ticket.clone(),
        buffer: Arc::clone(&back.buffer),
        len: back_len(back),
    })
}

/// Once the list has run, tile its texels back into the same title allocation
/// (on [`writer`]'s thread when [`asynchronous`]).
pub(crate) fn land(back: &Back) {
    if let Some(writer) = asynchronous().then(writer).flatten() {
        if let Some(landing) = prepare_landing(back) {
            writer.send(landing);
        }
        return;
    }
    if !back.ticket.valid.load(Ordering::Acquire) {
        stale();
        return;
    }
    let len = back_len(back);
    let mut mapped = std::ptr::null_mut();
    // SAFETY: our read-back buffer, written by the list that has run.
    unsafe {
        if back.buffer.buffer.Map(0, None, Some(&mut mapped)).is_err() || mapped.is_null() {
            return;
        }
        let linear = std::slice::from_raw_parts(mapped.cast::<u8>().cast_const(), len);
        write_bytes(&back.ticket, &back.footprints, &back.rows, back.mips, &back.layout, linear);
        back.buffer.buffer.Unmap(0, None);
    }
}

/// Lands a flight's texture readbacks in order, skipping earlier readbacks to
/// the exact same allocation and landing non-overlapping textures in parallel.
pub(crate) fn land_many(backs: &[&Back]) {
    if backs.is_empty() {
        return;
    }
    if backs.len() == 1 {
        land(backs[0]);
        return;
    }
    // Keep only the last readback for any identical `(at, end)` range since
    // `record` copies all subresources of the texture.
    let mut active: Vec<&Back> = Vec::with_capacity(backs.len());
    for (i, &back) in backs.iter().enumerate() {
        let range = back.range();
        if backs[i + 1..].iter().any(|later| later.range() == range) {
            continue;
        }
        active.push(back);
    }
    if active.len() <= 1 {
        if let Some(&back) = active.first() {
            land(back);
        }
        return;
    }
    if let Some(writer) = asynchronous().then(writer).flatten() {
        writer.send_many(active.into_iter().filter_map(prepare_landing));
        return;
    }
    // If any two distinct ranges overlap, fall back to sequential order.
    let mut sorted: Vec<(usize, usize)> = active.iter().map(|b| b.range()).collect();
    sorted.sort_unstable();
    let overlaps = sorted.windows(2).any(|w| w[0].1 > w[1].0);
    if overlaps {
        for back in active {
            land(back);
        }
    } else {
        crate::land::each_view(false, active.len(), &|i| land(active[i]));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_readbacks_for_changed_allocations_are_invalidated() {
        let first = track(91, 0x1000, 0x2000);
        let next = track(92, 0x2000, 0x3000);
        let far = track(93, 0x4000, 0x5000);

        remapped(0x0f00, 0x200);
        assert!(!first.valid.load(Ordering::Acquire));
        assert!(next.valid.load(Ordering::Acquire));
        replaced(0x2000);
        assert!(!next.valid.load(Ordering::Acquire));
        assert!(far.valid.load(Ordering::Acquire));

        released(93);
        assert!(!far.valid.load(Ordering::Acquire));
        assert!(track(94, 0x2000, 0x3000).valid.load(Ordering::Acquire));
    }

    #[test]
    fn readback_buffers_pool_by_power_of_two_up_to_16_mib() {
        // The water kinds: a 256x256 R32 map with its levels, and smaller.
        assert_eq!(pool_size(1, true), 64 << 10);
        assert_eq!(pool_size(64 << 10, true), 64 << 10);
        assert_eq!(pool_size((256 * 256 * 4) * 4 / 3, true), 512 << 10);
        assert_eq!(pool_size(16 << 20, true), 16 << 20);
        assert_eq!(pool_size((16 << 20) + 1, true), 0);
        assert_eq!(pool_size(1, false), 0);
        assert_eq!(spare_cap_for(true), 64 << 20);
        assert_eq!(spare_cap_for(false), 256 << 20);
    }

    #[test]
    fn pressure_preserves_a_bounded_readback_working_set() {
        let mut regular = 0;
        let mut critical = 0;
        for power in 16..=24 {
            let size = 1 << power;
            regular += size * pressure_keep(size, false, false) as u64;
            critical += size * pressure_keep(size, true, false) as u64;
            assert_eq!(pressure_keep(size, true, true), 0);
        }
        assert_eq!(regular, 31 * 4 * (64 << 10));
        assert_eq!(critical, 31 * (64 << 10));
        assert_eq!(pressure_keep(2 << 20, false, false), 0);
    }
}
