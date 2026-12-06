//! Presented frames written to PNG files, to see what reaches the screen:
//! with `VICTORY_CAPTURE=<folder>`, every frame whose number is a power of
//! two (the frames the log reports) is saved as `frame-<n>.png`, at half
//! size. Only in builds with diagnostics.

use std::path::PathBuf;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

pub(crate) mod ops_ring;
pub(crate) mod trigger;

/// The folder frames go to, if capturing.
pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    FOLDER
        .get_or_init(|| {
            victory_pipeline::derived_path_from_env("VICTORY_CAPTURE").unwrap_or_else(|e| {
                tracing::warn!("VICTORY_CAPTURE ignored: {e}");
                None
            })
        })
        .as_ref()
}

/// Frames listed in `VICTORY_CAPTURE_FRAMES` (comma-separated): saved
/// too, and their draws traced at debug level. Also those asked for while
/// the title runs ([`trigger`]).
pub(crate) fn listed(n: u64) -> bool {
    static LIST: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let named = LIST.get_or_init(|| {
        let list = std::env::var("VICTORY_CAPTURE_FRAMES").unwrap_or_default();
        list.split(',')
            .filter_map(|f| f.trim().parse().ok())
            .collect()
    });
    // `VICTORY_CAPTURE_WORLD`: also the 2nd and the 6th frame after the first
    // one that ran 500 draws or more (a title's first 3D frames: their
    // numbers depend on how long the menus were shown), and the 30th and
    // the 80th (the title opens with a cutscene made in the
    // engine: later shots of it, in case the first is dark by design).
    //
    // `VICTORY_CAPTURE_WORLD_ALSO` (comma-separated): more frames counted
    // from that first one (the title's blue patches show from
    // about the 118th frame on, when the window's model has arrived and
    // the reflections hold values: none of the four above has them).
    static ALSO: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    let also = ALSO.get_or_init(|| {
        let list = std::env::var("VICTORY_CAPTURE_WORLD_ALSO").unwrap_or_default();
        list.split(',')
            .filter_map(|f| f.trim().parse().ok())
            .collect()
    });
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    listed_by(n, named, also, first, trigger::trigger())
}

/// Whether frame `n` is [`listed`], by the lists it reads: `named` frames,
/// frames 2, 6, 30, 80 and `also` after the `first` world frame (`u64::MAX`:
/// not yet), and the frames `trigger` asked for.
fn listed_by(
    n: u64,
    named: &[u64],
    also: &[u64],
    first: u64,
    trigger: Option<&trigger::Trigger>,
) -> bool {
    let after = n.wrapping_sub(first);
    named.contains(&n)
        || first != u64::MAX && ([2, 6, 30, 80].contains(&after) || also.contains(&after))
        || trigger.is_some_and(|t| t.asked(n))
        || burst_ops(n)
}

/// With a capture folder, for the frames [`listed`]: `what` is added to
/// the frame's `frame-<n>-ops.txt`, one line per draw, dispatch, copy or
/// drop in the order recorded (the title records on several threads, so
/// lines of different lists interleave; each names its list). The file
/// says which pass writes which target, to find the pass whose output
/// stays empty.
///
/// With `VICTORY_OPS_ASYNC_CAPTURE=1` every line also goes into the ring of
/// the last frames ([`ops_ring`]), whatever the frame: nothing is listed for
/// it, so no present waits.
#[cfg(feature = "diagnostics")]
pub(crate) fn op(list: usize, what: impl FnOnce() -> String) {
    let frame = crate::queue::presented() + 1;
    if ops_ring::on() {
        let what = what();
        ops_ring::record(frame, list, &what);
        return op_of(frame, list, move || what);
    }
    op_of(frame, list, what);
}

/// [`op`] for `frame`, the frame being recorded.
#[cfg(feature = "diagnostics")]
fn op_of(frame: u64, list: usize, what: impl FnOnce() -> String) {
    use std::io::Write;
    if !listed(frame) {
        // Before the world: the last lines are kept, and written out when
        // it starts (`before-world-ops.txt`): what the title drew just
        // before (the title shows a title card there, whose text
        // did not show).
        if world_on() && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX {
            // At most 300 lines of a frame: the world's first frame alone
            // (thousands of operations, recorded before it is known to be
            // the world's) pushed everything before it out.
            static IN_FRAME: std::sync::Mutex<(u64, u32)> = std::sync::Mutex::new((0, 0));
            {
                let mut in_frame = IN_FRAME.lock().unwrap_or_else(|e| e.into_inner());
                if in_frame.0 != frame {
                    *in_frame = (frame, 0);
                }
                in_frame.1 += 1;
                if in_frame.1 > 300 {
                    return;
                }
            }
            let what = what();
            let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
            if ring.len() >= RING_LINES {
                ring.pop_front();
            }
            ring.push_back(format!("frame {frame} list {list:#x} {what}"));
        }
        return;
    }
    let Some(folder) = folder() else {
        return;
    };
    static FILE: std::sync::Mutex<Option<(u64, u64, std::fs::File)>> = std::sync::Mutex::new(None);
    let what = what();
    let mut file = FILE.lock().unwrap_or_else(|e| e.into_inner());
    if file.as_ref().is_none_or(|f| f.0 != frame) {
        let Ok(made) = std::fs::File::create(folder.join(format!("frame-{frame}-ops.txt"))) else {
            return;
        };
        *file = Some((frame, 0, made));
    }
    if let Some((_, n, f)) = file.as_mut() {
        *n += 1;
        let _ = writeln!(f, "{n} list {list:#x} {what}");
    }
}

/// The last lines of [`op`] before the world.
#[cfg(feature = "diagnostics")]
static RING: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
#[cfg(feature = "diagnostics")]
const RING_LINES: usize = 6000;

/// Whether `VICTORY_CAPTURE_WORLD` is set.
fn world_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CAPTURE_WORLD").is_some())
}

/// The first frame that ran 500 draws or more (`VICTORY_CAPTURE_WORLD`).
static WORLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);

/// At the present of `frame`: the draws run on the host so far.
pub(crate) fn frame_drew(frame: u64, drawn: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let before = LAST.swap(drawn, Relaxed);
    if world_on()
        && drawn.saturating_sub(before) >= 500
        && WORLD.compare_exchange(u64::MAX, frame, Relaxed, Relaxed).is_ok()
    {
        tracing::info!(frame, "the first frame of 500 draws or more: frames {} and {} are captured", frame + 2, frame + 6);
        #[cfg(feature = "diagnostics")]
        if let Some(folder) = folder() {
            let lines: Vec<String> = std::mem::take(&mut *RING.lock().unwrap_or_else(|e| e.into_inner())).into();
            let _ = std::fs::write(folder.join("before-world-ops.txt"), lines.join("
"));
        }
    }
}

/// Whether frame `n` is saved.
pub(crate) fn wanted(n: u64) -> bool {
    // Before the world, with `VICTORY_CAPTURE_WORLD`: every 16th frame too
    // (small pictures of menus, loading screens and title cards).
    let before_world = world_on() && n.is_multiple_of(16) && WORLD.load(std::sync::atomic::Ordering::Relaxed) == u64::MAX;
    // In the world: every 8th frame's picture, a timeline of the opening
    // cutscene (its shots do not fall on the same frame numbers from run to
    // run, so single frames cannot be compared between runs).
    let first = WORLD.load(std::sync::atomic::Ordering::Relaxed);
    let in_world = world_on() && first != u64::MAX && n > first && (n - first).is_multiple_of(8);
    folder().is_some() && (n.is_power_of_two() || listed(n) || before_world || in_world || burst(n))
}

/// The last frame of a burst, and the first whose ops a burst records (0:
/// none).
static BURST_UNTIL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BURST_OPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether frame `n` is in a burst that records ops.
fn burst_ops(n: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let from = BURST_OPS.load(Relaxed);
    from != 0 && (from..=BURST_UNTIL.load(Relaxed)).contains(&n)
}

/// `VICTORY_CAPTURE_BURST=<path>`: making the file at `<path>` (looked for
/// at most once a second) saves the pictures of the next frames one after
/// another, as many as the file's first number says (60 if it says none),
/// without their ops unless its second word is `ops` (then they are
/// [`listed`] too). Flicker that alternates frame by frame falls between
/// the 8th frames `VICTORY_CAPTURE_WORLD` takes. The file is removed when it
/// is taken. Unset: nothing is looked for.
fn burst(n: u64) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    static PATH: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    static LOOKED: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let Some(path) = PATH
        .get_or_init(|| std::env::var_os("VICTORY_CAPTURE_BURST").filter(|v| !v.is_empty()).map(PathBuf::from))
        .as_ref()
    else {
        return false;
    };
    if n <= BURST_UNTIL.load(Relaxed) {
        return true;
    }
    {
        let mut looked = LOOKED.lock().unwrap_or_else(|e| e.into_inner());
        if looked.is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(1)) {
            return false;
        }
        *looked = Some(std::time::Instant::now());
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    if std::fs::remove_file(path).is_err() {
        return false;
    }
    let mut words = text.split_whitespace();
    let count = words.next().and_then(|t| t.parse::<u64>().ok()).unwrap_or(60);
    BURST_OPS.store(if words.next() == Some("ops") { n + 1 } else { 0 }, Relaxed);
    BURST_UNTIL.store(n + count, Relaxed);
    tracing::info!(from = n, count, "VICTORY_CAPTURE_BURST: frames saved one after another");
    true
}

/// Saves 8-bit RGBA or BGRA rows (`pitch` bytes apart) as frame `n`.
pub(crate) fn save(n: u64, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    save_as(&format!("frame-{n}"), width, height, pitch, bgra, rows);
}

/// Saves 8-bit RGBA or BGRA rows as `<name>.png`, at half size.
fn save_as(name: &str, width: u32, height: u32, pitch: usize, bgra: bool, rows: &[u8]) {
    let Some(folder) = folder() else { return };
    let (w, h) = ((width / 2).max(1), (height / 2).max(1));
    // Filter byte 0 per row, then RGB of every other pixel of every other row.
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for y in 0..h as usize {
        raw.push(0);
        let row = &rows[(2 * y).min(height as usize - 1) * pitch..];
        for x in 0..w as usize {
            let p = &row[(2 * x).min(width as usize - 1) * 4..][..3];
            if bgra {
                raw.extend([p[2], p[1], p[0]]);
            } else {
                raw.extend_from_slice(p);
            }
        }
    }
    let png = encode(w, h, &raw);
    let path = folder.join(format!("{name}.png"));
    match std::fs::write(&path, png) {
        Ok(()) => tracing::info!(path = %path.display(), "frame saved"),
        Err(e) => tracing::warn!(error = %e, path = %path.display(), "frame not saved"),
    }
}

/// A PNG of `width * height` pixels of 8-bit RGB.
pub(crate) fn png(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let row = width as usize * 3;
    let mut raw = Vec::with_capacity((row + 1) * height as usize);
    for line in rgb.chunks_exact(row.max(1)) {
        raw.push(0);
        raw.extend_from_slice(line);
    }
    encode(width, height, &raw)
}

/// A PNG of rows of RGB, each behind its filter byte.
fn encode(w: u32, h: u32, raw: &[u8]) -> Vec<u8> {
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]); // 8-bit RGB
    chunk(&mut png, b"IHDR", &header);
    let mut compressed = vec![0u8; zlib_rs::compress_bound(raw.len())];
    let (idat, rc) = zlib_rs::compress_slice(&mut compressed, raw, zlib_rs::DeflateConfig::new(3));
    debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
    chunk(&mut png, b"IDAT", idat);
    chunk(&mut png, b"IEND", &[]);
    png
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    let start = png.len();
    png.extend(kind);
    png.extend(data);
    let crc = crc32(&png[start..]);
    png.extend(crc.to_be_bytes());
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// Records a copy of `texture` (in the copy-source state) into a
/// readback buffer.
pub(crate) fn read_back(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    read_back_of(device, list, texture, 0)
}

/// As [`read_back`], of subresource `sub` (the stencil plane of a
/// one-level, one-slice depth-stencil texture is subresource 1).
fn read_back_of(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
    sub: u32,
) -> Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> {
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut total = 0;
    // SAFETY: a live texture; outputs for one subresource.
    unsafe {
        let desc = texture.GetDesc();
        device.GetCopyableFootprints(
            &desc,
            sub,
            1,
            0,
            Some(&mut footprint),
            None,
            None,
            Some(&mut total),
        );
    }
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: total,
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
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: footprint,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: sub,
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        Some((buffer, footprint))
    }
}

/// Saves a frame read back by [`read_back`] (8-bit color only).
pub(crate) fn save_read_back(
    frame: u64,
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) {
    let f = footprint.Footprint;
    let bgra = match f.Format {
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => false,
        DXGI_FORMAT_B8G8R8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => true,
        other => {
            tracing::warn!(format = other.0, "frame not saved: not 8-bit color");
            return;
        }
    };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished (every submission is waited for); the
    // mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let len = f.RowPitch as usize * f.Height as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), len);
        save(frame, f.Width, f.Height, f.RowPitch as usize, bgra, rows);
        buffer.Unmap(0, None);
    }
}

/// With `VICTORY_DUMP_TARGETS` set: title textures the frames listed in
/// `VICTORY_CAPTURE_FRAMES` render to or write, in first-use order, saved
/// at that frame's present as `frame-<n>-<i>-<resource>-<w>x<h>-f<format>.png`
/// (what each holds at the end of the frame; formats normalized to show
/// structure: floats scaled by their largest value, depth by its range).
/// The host copies are held: the title may release a target before the
/// frame is presented.
static TARGETS: std::sync::Mutex<Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)>> =
    std::sync::Mutex::new(Vec::new());

fn dump_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| folder().is_some() && crate::switch::on("VICTORY_DUMP_TARGETS"))
}

/// Notes a title texture the frame being built renders to or writes.
pub(crate) fn note_target(resource: crate::object::This) {
    if resource.is_null() || !dump_on() || !listed(crate::queue::presented() + 1) {
        return;
    }
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if !targets.iter().any(|&(r, _)| r == resource as usize)
        && let Some(copy) = crate::resource::host_copy(resource)
    {
        targets.push((resource as usize, copy));
    }
}

/// At the present of frame `frame`: saves the noted targets.
pub(crate) fn dump_targets(frame: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let targets = std::mem::take(&mut *TARGETS.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(host) = crate::host::host() else { return };
    for (i, (resource, copy)) in targets.iter().enumerate() {
        let texture = &copy.texture;
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        if d.SampleDesc.Count > 1 || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            continue;
        }
        // Every submission has run; the dump's list moves it there and back.
        let state = copy.state.load(Relaxed);
        dump_one(host, texture, state, frame, i, *resource as crate::object::This, &d);
    }
}

fn dump_one(
    host: &crate::host::Host,
    texture: &ID3D12Resource,
    state: u32,
    frame: u64,
    i: usize,
    resource: crate::object::This,
    d: &D3D12_RESOURCE_DESC,
) {
    let Ok(list) = host.new_list() else { return };
    let state = D3D12_RESOURCE_STATES(crate::host::legal_state(texture, state) as i32);
    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
    // SAFETY: an open list of ours and a live texture.
    let read = unsafe {
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, state, copy)]);
        }
        let read = read_back(&host.device, &list.list, texture);
        // The stencil plane of a depth-stencil target, which the title's
        // lighting reads (material class in the low bits; 0x08 "inside a
        // room", which the lamps of a room are multiplied by): the plane
        // after the depth plane of a one-level, one-slice texture.
        let stencil = (matches!(d.Format.0, 19..=22 | 44..=47)
            && d.MipLevels == 1
            && d.DepthOrArraySize == 1)
            .then(|| read_back_of(&host.device, &list.list, texture, 1))
            .flatten();
        if state != copy {
            list.list
                .ResourceBarrier(&[crate::host::transition(texture, copy, state)]);
        }
        (read, stencil)
    };
    let (read, stencil) = read;
    list.close();
    host.execute(&[&list]);
    if let Some((buffer, footprint)) = stencil {
        stencil_values(&buffer, &footprint, frame, resource);
    }
    let Some((buffer, footprint)) = read else { return };
    let f = footprint.Footprint;
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows.
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let pitch = f.RowPitch as usize;
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * f.Height as usize);
        // A 24-bit depth plane comes back as 32-bit words: which depth values
        // (low 24 bits) and which top bytes it holds, the most common first.
        if matches!(d.Format.0, 44..=47) {
            let mut depths = std::collections::HashMap::<u32, u32>::new();
            let mut tops = std::collections::HashMap::<u32, u32>::new();
            for y in 0..f.Height as usize {
                for x in 0..f.Width as usize {
                    let at = y * pitch + x * 4;
                    let w = u32::from_le_bytes(rows[at..at + 4].try_into().unwrap_or([0; 4]));
                    *depths.entry(w & 0xff_ffff).or_default() += 1;
                    *tops.entry(w >> 24).or_default() += 1;
                }
            }
            let most = |m: std::collections::HashMap<u32, u32>| {
                let mut v: Vec<(u32, u32)> = m.into_iter().collect();
                v.sort_by_key(|e| std::cmp::Reverse(e.1));
                (v.len(), v.into_iter().take(12).collect::<Vec<_>>())
            };
            tracing::info!(?resource, depths = ?most(depths), top_bytes = ?most(tops), "24-bit depth plane values (value, texels)");
        }
        if let Some(rgba) = to_rgba(f.Format.0 as u32, f.Width as usize, f.Height as usize, pitch, rows) {
            let name = format!(
                "frame-{frame}-{i:02}-{resource:?}-{}x{}-f{}",
                d.Width, d.Height, d.Format.0
            );
            save_as(&name, f.Width, f.Height, f.Width as usize * 4, false, &rgba);
        } else {
            tracing::info!(format = f.Format.0, ?resource, "target not dumped: format");
        }
        buffer.Unmap(0, None);
    }
}

/// Logs which values a stencil plane read back by [`read_back_of`] holds
/// (the most common first), how many texels have each of its bits, and the
/// box of the texels with bit 3 (0x08).
fn stencil_values(
    buffer: &ID3D12Resource,
    footprint: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    frame: u64,
    resource: crate::object::This,
) {
    let f = footprint.Footprint;
    let (w, h, pitch) = (f.Width as usize, f.Height as usize, f.RowPitch as usize);
    let mut data = std::ptr::null_mut();
    // SAFETY: the copy finished; the mapping spans the footprint's rows of
    // one byte a texel, the last row without its padding.
    unsafe {
        if h == 0 || w == 0 || buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let rows = std::slice::from_raw_parts(data.cast::<u8>(), pitch * (h - 1) + w);
        let mut values = [0u32; 256];
        let mut bits = [0u32; 8];
        // Left, top, right, bottom of the texels with bit 3.
        let mut inside = [u32::MAX, u32::MAX, 0, 0];
        for y in 0..h {
            for (x, &v) in rows[y * pitch..y * pitch + w].iter().enumerate() {
                values[usize::from(v)] += 1;
                for (bit, count) in bits.iter_mut().enumerate() {
                    *count += u32::from(v >> bit & 1);
                }
                if v & 8 != 0 {
                    inside = [
                        inside[0].min(x as u32),
                        inside[1].min(y as u32),
                        inside[2].max(x as u32),
                        inside[3].max(y as u32),
                    ];
                }
            }
        }
        let mut most: Vec<(usize, u32)> = values
            .iter()
            .copied()
            .enumerate()
            .filter(|v| v.1 != 0)
            .collect();
        most.sort_by_key(|v| std::cmp::Reverse(v.1));
        most.truncate(16);
        tracing::info!(
            frame,
            ?resource,
            width = w,
            height = h,
            values = ?most,
            texels_with_bit = ?bits,
            bit3_box = ?inside,
            "stencil plane values (value, texels)"
        );
        buffer.Unmap(0, None);
    }
}

fn half(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as i32, (h & 0x3ff) as f32);
    let v = match exp {
        0 => man * 2f32.powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + man / 1024.0) * 2f32.powi(e - 15),
    };
    if sign == 1 { -v } else { v }
}

/// A float packed in `bits` with a 5-bit exponent and `man` mantissa bits
/// (the 11- and 10-bit floats of R11G11B10).
fn small_float(bits: u32, man: u32) -> f32 {
    let (exp, m) = ((bits >> man) & 0x1f, (bits & ((1 << man) - 1)) as f32);
    match exp {
        0 => m / (1 << man) as f32 * 2f32.powi(-14),
        31 => f32::INFINITY,
        e => (1.0 + m / (1 << man) as f32) * 2f32.powi(e as i32 - 15),
    }
}

/// Rows of a host format as 8-bit RGBA: 8-bit color as is, everything else
/// as channel values scaled so the largest finite one is white (single
/// channels: lowest black, highest white, as grey). `None` for formats not
/// handled.
fn to_rgba(format: u32, w: usize, h: usize, pitch: usize, rows: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(w * h * 4);
    let px = |x: usize, y: usize, n: usize| &rows[y * pitch + x * n..][..n];
    let u16_at = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);
    let u32_at = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap_or([0; 4]));
    // Channel values as floats, then scaled.
    type Decode = Box<dyn Fn(&[u8]) -> [f32; 3]>;
    let (n, decode): (usize, Decode) = match format {
        27..=32 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[0], p[1], p[2], 255]);
                }
            }
            return Some(out);
        }
        // B8G8R8A8 and B8G8R8X8 (89 is R10G10B10_XR_BIAS_A2, below).
        87 | 88 | 90..=93 => {
            for y in 0..h {
                for x in 0..w {
                    let p = px(x, y, 4);
                    out.extend([p[2], p[1], p[0], 255]);
                }
            }
            return Some(out);
        }
        23..=25 | 89 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [(v & 0x3ff) as f32, (v >> 10 & 0x3ff) as f32, (v >> 20 & 0x3ff) as f32]
        })),
        26 => (4, Box::new(move |b| {
            let v = u32_at(b, 0);
            [small_float(v & 0x7ff, 6), small_float(v >> 11 & 0x7ff, 6), small_float(v >> 22, 5)]
        })),
        9..=10 => (8, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), half(u16_at(b, 2))])),
        11..=14 => (8, Box::new(move |b| [0, 1, 2].map(|i| f32::from(u16_at(b, i))))),
        33..=34 => (4, Box::new(move |b| [half(u16_at(b, 0)), half(u16_at(b, 1)), 0.0])),
        1..=2 => (16, Box::new(move |b| {
            [0, 1, 2].map(|i| f32::from_bits(u32_at(b, i)))
        })),
        15..=16 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)), f32::from_bits(u32_at(b, 1)), 0.0])),
        35..=38 => (4, Box::new(move |b| [f32::from(u16_at(b, 0)), f32::from(u16_at(b, 1)), 0.0])),
        48..=52 => (2, Box::new(move |b| [f32::from(b[0]), f32::from(b[1]), 0.0])),
        // Single channels (and depth planes): shown as grey.
        39..=43 => (4, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        19..=22 => (8, Box::new(move |b| [f32::from_bits(u32_at(b, 0)); 3])),
        44..=47 => (4, Box::new(move |b| [(u32_at(b, 0) & 0xff_ffff) as f32; 3])),
        53..=54 => (2, Box::new(move |b| [half(u16_at(b, 0)); 3])),
        55..=59 => (2, Box::new(move |b| [f32::from(u16_at(b, 0)); 3])),
        60..=65 => (1, Box::new(move |b| [f32::from(b[0]); 3])),
        _ => return None,
    };
    let values: Vec<[f32; 3]> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| decode(px(x, y, n)))
        .collect();
    let grey = matches!(format, 19..=22 | 39..=47 | 53..=65);
    let finite = values.iter().flatten().copied().filter(|v| v.is_finite());
    let (low, high) = if grey {
        finite.fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)))
    } else {
        (0.0, finite.fold(0.0f32, f32::max))
    };
    let range = (high - low).max(1e-20);
    // How much of the target holds anything: a lit scene and one bright
    // lamp on black have the same highest value.
    let above = values.iter().filter(|v| v.iter().any(|c| c.is_finite() && *c > low)).count();
    let nonzero_percent = above as f32 * 100.0 / values.len().max(1) as f32;
    tracing::info!(format, low, high, nonzero_percent, "target values");
    // Small float colour targets (the 1x1 luminance and exposure targets):
    // every texel's four channels as numbers. The picture has no alpha and
    // eight bits a channel.
    if matches!(format, 1..=2 | 9..=10) && w * h <= 16 {
        for y in 0..h {
            for x in 0..w {
                let b = px(x, y, n);
                let texel: [f32; 4] = if n == 16 {
                    [0, 1, 2, 3].map(|i| f32::from_bits(u32_at(b, i)))
                } else {
                    [0, 1, 2, 3].map(|i| half(u16_at(b, i)))
                };
                tracing::info!(format, x, y, ?texel, "target texel");
            }
        }
    }
    // R32_UINT targets hold packed light (the title reads them back as
    // R9G9B9E5): as floats their low, high and share above the lowest say
    // nothing. How many texels hold any bit, and the highest channel value
    // of the packed reading.
    if format == 42 {
        let (mut set, mut packed_high) = (0usize, 0f32);
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                set += usize::from(v != 0);
                let scale = 2f32.powi((v >> 27) as i32 - 24);
                for k in 0..3 {
                    packed_high = packed_high.max((v >> (9 * k) & 0x1ff) as f32 * scale);
                }
            }
        }
        let nonzero_bits_percent = set as f32 * 100.0 / (w * h).max(1) as f32;
        tracing::info!(format, nonzero_bits_percent, packed_high, "target values as packed light");
        // The same words as plain numbers, by class. Tables of indices and
        // masks say nothing as floats or as packed light: in the title's
        // shadow-mask table 0 is a block in full shadow, a word up to 255
        // one value for the block, above that a block of the atlas, and all
        // ones a texel never written.
        let mut classes = [0usize; 6];
        let mut highest_below_ones = 0u32;
        for y in 0..h {
            for x in 0..w {
                let v = u32_at(px(x, y, 4), 0);
                classes[match v {
                    0 => 0,
                    1..=15 => 1,
                    16..=255 => 2,
                    256..=0x00ff_ffff => 3,
                    u32::MAX => 5,
                    _ => 4,
                }] += 1;
                if v != u32::MAX {
                    highest_below_ones = highest_below_ones.max(v);
                }
            }
        }
        tracing::info!(
            format,
            width = w,
            height = h,
            zero = classes[0],
            one_to_15 = classes[1],
            to_255 = classes[2],
            to_24_bits = classes[3],
            larger = classes[4],
            all_ones = classes[5],
            highest_below_ones,
            "target values as words"
        );
    }
    // Float colours (scene light) go through a cube root: scaled linearly,
    // a night scene under one lamp of 50 units came out all black.
    let curved = matches!(format, 1..=2 | 9..=10 | 26);
    for v in values {
        let c = v.map(|c| {
            let t = ((c - low) / range).clamp(0.0, 1.0);
            ((if curved { t.cbrt() } else { t }) * 255.0) as u8
        });
        out.extend([c[0], c[1], c[2], 255]);
    }
    Some(out)
}

/// Pixels per side of the grid [`probe`] reads.
const GRID: u32 = 4;
/// Bytes between the grid's pixels in the readback buffer (placement
/// alignment).
const SLOT: u64 = 512;

/// Records copies of a grid of pixels of `texture` (8-bit color, in the
/// copy-source state) into a readback buffer, to tell black frames.
pub(crate) fn probe(
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    texture: &ID3D12Resource,
) -> Option<ID3D12Resource> {
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !matches!(d.Format.0, 27..=29 | 87 | 90 | 91) {
        return None;
    }
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: SLOT * u64::from(GRID * GRID),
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
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_READBACK,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; locations naming live resources.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
            .ok()?;
        let buffer = buffer?;
        for i in 0..GRID * GRID {
            let (x, y) = (
                (2 * (i % GRID) + 1) * d.Width as u32 / (2 * GRID),
                (2 * (i / GRID) + 1) * d.Height / (2 * GRID),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * u64::from(i),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: 0,
                },
            };
            let pixel = D3D12_BOX {
                left: x,
                top: y,
                front: 0,
                right: x + 1,
                bottom: y + 1,
                back: 1,
            };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        Some(buffer)
    }
}

/// Whether every pixel [`probe`] read is (near) black.
pub(crate) fn black(buffer: &ID3D12Resource) -> bool {
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished (every submission is waited for).
    unsafe {
        if buffer.Map(0, None, Some(&mut data)).is_err() {
            return false;
        }
        let bytes =
            std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * u64::from(GRID * GRID)) as usize);
        let level = bytes
            .chunks(SLOT as usize)
            .flat_map(|pixel| pixel[..3].iter().copied())
            .max()
            .unwrap_or(0);
        buffer.Unmap(0, None);
        let mut levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
        if levels.len() == 12 {
            levels.pop_front();
        }
        levels.push_back(level);
        level < 8
    }
}

/// The brightest probed channel of the last frames, oldest first: a fade
/// darkens over several, a glitch drops at once.
static LEVELS: std::sync::Mutex<std::collections::VecDeque<u8>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());

pub(crate) fn recent_levels() -> Vec<u8> {
    let levels = LEVELS.lock().unwrap_or_else(|e| e.into_inner());
    levels.iter().copied().collect()
}

/// A buffer view's host copy as the card had it when a draw read it, beside
/// the title's bytes when the draw was recorded ([`probe_buffer`]).
struct Probe {
    frame: u64,
    address: u64,
    title: Vec<u8>,
    readback: ID3D12Resource,
}

static PROBES: std::sync::Mutex<Vec<Probe>> = std::sync::Mutex::new(Vec::new());

/// `VICTORY_PROBE_STRIDE=<n>` (diagnostics; unset: nothing): buffer views
/// that draws of the frames listed for capture read, whose length is a
/// multiple of `n` of 2 to 64 elements, are copied from their host copy into
/// a read-back buffer right where the draw reads them ([`probe_buffer`]). At the next listed
/// frame's present (every submission run) each is saved beside the title's
/// bytes of when the draw was recorded, and `probes.txt` says whether the
/// card read what the title had written.
fn probe_stride() -> Option<u64> {
    static STRIDE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *STRIDE.get_or_init(|| {
        folder()?;
        std::env::var("VICTORY_PROBE_STRIDE").ok()?.trim().parse::<u64>().ok().filter(|&n| n > 0)
    })
}

/// Whether a buffer view of `len` bytes at `address` is probed: a multiple
/// of `stride` of 2 to 64 elements, or (`VICTORY_PROBE_WINDOW=<lo>-<hi>`,
/// hexadecimal title addresses) one that begins in that window and is no
/// longer than 1 MiB.
fn probed(stride: u64, address: u64, len: u64) -> bool {
    static WINDOW: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    let window = *WINDOW.get_or_init(|| {
        let v = std::env::var("VICTORY_PROBE_WINDOW").ok()?;
        let (lo, hi) = v.trim().split_once('-')?;
        let hex = |t: &str| u64::from_str_radix(t.trim().trim_start_matches("0x"), 16).ok();
        Some((hex(lo)?, hex(hi)?))
    });
    (len.is_multiple_of(stride) && (2..=64).contains(&(len / stride)))
        || window.is_some_and(|(lo, hi)| (lo..hi).contains(&address) && len <= 1 << 20)
}

/// [`probe_stride`]: notes in `probes.txt` how a draw of a listed frame took
/// a buffer view of the probed size (`what`, made only then).
pub(crate) fn probe_note(view: &crate::descriptor::View, what: impl FnOnce() -> String) {
    use std::io::Write;
    let Some(stride) = probe_stride() else { return };
    let Some((address, len)) = crate::descriptor::host::buffer_range(view) else { return };
    if !probed(stride, address, len) {
        return;
    }
    let frame = crate::queue::presented() + 1;
    if !listed(frame) {
        return;
    }
    let Some(dir) = folder() else { return };
    let line = format!("{frame} {address:#x} {len} note {}\n", what());
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("probes.txt")) {
        let _ = f.write_all(line.as_bytes());
    }
}

/// `VICTORY_PROBE_AFTER=<pixel shader hash>:<w>x<h>` (diagnostics; unset:
/// nothing): right after each indexed draw of that pixel shader in a frame
/// listed for capture, every texture shaders have written through an
/// unordered view whose top level is `w` by `h` is copied to a read-back
/// buffer in the draw's own list, and at the next listed present
/// `probes.txt` says how many of its bytes are not zero: whether the draw
/// wrote it.
fn probe_after_on() -> Option<&'static (String, u64, u32)> {
    static ON: std::sync::OnceLock<Option<(String, u64, u32)>> = std::sync::OnceLock::new();
    ON.get_or_init(|| {
        folder()?;
        let v = std::env::var("VICTORY_PROBE_AFTER").ok()?;
        let (hash, size) = v.trim().split_once(':')?;
        let (w, h) = size.split_once('x')?;
        Some((hash.to_owned(), w.parse().ok()?, h.parse().ok()?))
    })
    .as_ref()
}

/// The frame's textures written through unordered views, with their host
/// copies held (the title may release one meanwhile).
static UAVS: std::sync::Mutex<Vec<(u64, usize, std::sync::Arc<crate::resource::HostTexture>)>> =
    std::sync::Mutex::new(Vec::new());

struct After {
    frame: u64,
    before: bool,
    seq: usize,
    resource: usize,
    readback: ID3D12Resource,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
}

static AFTERS: std::sync::Mutex<Vec<After>> = std::sync::Mutex::new(Vec::new());

/// [`probe_after_on`]: a texture a shader writes through an unordered view.
pub(crate) fn note_uav(resource: crate::object::This) {
    if probe_after_on().is_none() {
        return;
    }
    let frame = crate::queue::presented() + 1;
    if !listed(frame) {
        return;
    }
    let mut uavs = UAVS.lock().unwrap_or_else(|e| e.into_inner());
    uavs.retain(|&(f, _, _)| f == frame);
    if !uavs.iter().any(|&(_, r, _)| r == resource as usize)
        && let Some(copy) = crate::resource::host_copy(resource)
    {
        uavs.push((frame, resource as usize, copy));
    }
}

thread_local! {
    /// [`probe_after_on`]: the scratch copies of table constant buffers the
    /// draw being prepared on this thread made (buffer, offset, title
    /// address, length).
    static SCRATCH: std::cell::RefCell<Vec<(ID3D12Resource, u64, u64, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`probe_after_on`]: a table constant buffer's scratch copy a draw made.
pub(crate) fn note_scratch(buffer: &ID3D12Resource, offset: u64, address: u64, len: u64) {
    if probe_after_on().is_some() {
        SCRATCH.with_borrow_mut(|s| s.push((buffer.clone(), offset, address, len)));
    }
}

/// [`probe_after_on`]: after a draw of `list` by the shaders `hashes`.
pub(crate) fn probe_after<'a>(list: &crate::host::HostList, before: bool, mut hashes: impl Iterator<Item = &'a str>) {
    let Some((hash, w, h)) = probe_after_on() else { return };
    let scratch = if before { Vec::new() } else { SCRATCH.with_borrow_mut(std::mem::take) };
    if !hashes.any(|s| s == hash) {
        return;
    }
    // The card's copies of the draw's table constants, as it ran.
    for (buffer, offset, address, len) in &scratch {
        probe_buffer(list, buffer, *offset, *address, *len);
    }
    let frame = crate::queue::presented() + 1;
    if !listed(frame) {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    let uavs: Vec<(usize, std::sync::Arc<crate::resource::HostTexture>)> = UAVS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .filter(|&&(f, _, _)| f == frame)
        .map(|(_, r, c)| (*r, c.clone()))
        .collect();
    for (resource, copy) in uavs {
        let texture = &copy.texture;
        // SAFETY: a live resource.
        let d = unsafe { texture.GetDesc() };
        // One-slice 2D textures only: the volume textures of that size are
        // others' (compute queues write them meanwhile).
        if d.Width != *w || d.Height != *h || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || d.DepthOrArraySize != 1 {
            continue;
        }
        // To a copy's source and back to the state the list had it in.
        use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
        let moved = list.transition(resource as crate::object::This, 0x800);
        let read = {
            if let Some((t, was)) = moved {
                let barrier = crate::host::transition(t, State(was as i32), State(0x800));
                // SAFETY: an open list and a live texture.
                unsafe { list.list.ResourceBarrier(&[barrier]) };
            }
            let read = read_back(&host.device, &list.list, texture);
            if let Some((t, was)) = moved {
                let _ = list.transition(resource as crate::object::This, was);
                let barrier = crate::host::transition(t, State(0x800), State(was as i32));
                // SAFETY: as above.
                unsafe { list.list.ResourceBarrier(&[barrier]) };
            }
            read
        };
        if let Some((readback, footprint)) = read {
            let mut afters = AFTERS.lock().unwrap_or_else(|e| e.into_inner());
            let seq = afters.len();
            afters.push(After { frame, before, seq, resource, readback, footprint });
        }
    }
}

/// [`probe_after_on`]: the read-backs of frames before `frame`, to `probes.txt`.
fn afters_flush(frame: u64, dir: &std::path::Path) {
    use std::io::Write;
    let done: Vec<After> = {
        let mut afters = AFTERS.lock().unwrap_or_else(|e| e.into_inner());
        let (done, left) = std::mem::take(&mut *afters).into_iter().partition(|a| a.frame < frame);
        *afters = left;
        done
    };
    let mut lines = String::new();
    for a in done {
        let f = a.footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let row = (f.Width as usize * 4).min(pitch);
        let rows = f.Height as usize * f.Depth.max(1) as usize;
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of the footprint's rows whose copy has run.
        let nonzero = unsafe {
            if a.readback.Map(0, None, Some(&mut data)).is_err() {
                continue;
            }
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            let n: usize = (0..rows).map(|y| bytes[y * pitch..y * pitch + row].iter().filter(|&&b| b != 0).count()).sum();
            // The rows themselves, packed, to look at.
            let packed: Vec<u8> = (0..rows).flat_map(|y| bytes[y * pitch..y * pitch + pitch.min(f.Width as usize * 16)].iter().copied()).collect();
            let when = if a.before { "before" } else { "after" };
            let _ = std::fs::write(dir.join(format!("{when}-{}-{:#x}-{}-{}x{}-f{}.bin", a.frame, a.resource, a.seq, f.Width, f.Height, f.Format.0)), packed);
            a.readback.Unmap(0, None);
            n
        };
        lines.push_str(&format!(
            "{} {} {:#x} {}x{}x{} f{} nonzero {nonzero} seq {}\n",
            a.frame,
            if a.before { "before" } else { "after" },
            a.resource,
            f.Width,
            f.Height,
            f.Depth,
            f.Format.0,
            a.seq
        ));
    }
    if !lines.is_empty()
        && let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("probes.txt"))
    {
        let _ = file.write_all(lines.as_bytes());
    }
}

/// `VICTORY_PROBE_FILL=<n>` (diagnostics; unset: nothing): at a submission's
/// deferred fill of a table constant buffer the title declared as `n` bytes,
/// in a frame listed for capture, `probes.txt` gets the hash of the title's
/// bytes as they are copied, to set beside the ops log's hash of when the
/// draw was recorded.
pub(crate) fn probe_fill(src: usize, declared: usize) {
    use std::io::Write;
    static SIZE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let Some(size) = *SIZE.get_or_init(|| {
        folder()?;
        std::env::var("VICTORY_PROBE_FILL").ok()?.trim().parse::<usize>().ok()
    }) else {
        return;
    };
    let frame = crate::queue::presented() + 1;
    if declared != size || !listed(frame) || !crate::texture::committed(src as *const u8, declared) {
        return;
    }
    // SAFETY: `declared` committed bytes of title memory.
    let b = unsafe { std::slice::from_raw_parts(src as *const u8, declared) };
    let hash = b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3));
    let Some(dir) = folder() else { return };
    let line = format!("{frame} {src:#x} {declared} fill hash {hash:016x}\n");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("probes.txt")) {
        let _ = f.write_all(line.as_bytes());
    }
}

/// [`probe_stride`]: copies `len` bytes at `offset` of `buffer`, the host copy
/// of title memory at `address`, as `list` runs.
pub(crate) fn probe_buffer(list: &crate::host::HostList, buffer: &ID3D12Resource, offset: u64, address: u64, len: u64) {
    let Some(stride) = probe_stride() else { return };
    if !probed(stride, address, len) {
        return;
    }
    let frame = crate::queue::presented() + 1;
    if !listed(frame) || !crate::texture::committed(address as *const u8, len as usize) {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut readback: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; `buffer` holds `offset + len`
    // bytes (the view's range of its host copy).
    unsafe {
        if host
            .device
            .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback)
            .is_err()
        {
            return;
        }
        let Some(readback) = readback else { return };
        list.list.CopyBufferRegion(&readback, 0, buffer, offset, len);
        // SAFETY: `len` committed bytes of title memory.
        let title = std::slice::from_raw_parts(address as *const u8, len as usize).to_vec();
        PROBES.lock().unwrap_or_else(|e| e.into_inner()).push(Probe { frame, address, title, readback });
    }
}

/// At a listed frame's present, every submission run: saves the probes of
/// earlier frames ([`probe_stride`]).
pub(crate) fn probes_flush(frame: u64) {
    use std::io::Write;
    let Some(dir) = folder() else { return };
    afters_flush(frame, dir);
    let done: Vec<Probe> = {
        let mut probes = PROBES.lock().unwrap_or_else(|e| e.into_inner());
        let (done, left) = std::mem::take(&mut *probes).into_iter().partition(|p| p.frame < frame);
        *probes = left;
        done
    };
    if done.is_empty() {
        return;
    }
    let hash = |b: &[u8]| b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3));
    let mut lines = String::new();
    for p in done {
        let len = p.title.len();
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of `len` bytes whose copy has run.
        let card = unsafe {
            if p.readback.Map(0, None, Some(&mut data)).is_err() {
                continue;
            }
            let card = std::slice::from_raw_parts(data.cast::<u8>(), len).to_vec();
            p.readback.Unmap(0, None);
            card
        };
        // SAFETY: as when probed; title memory stays committed.
        let now = unsafe { std::slice::from_raw_parts(p.address as *const u8, len) };
        let differ = card.iter().zip(&p.title).filter(|(a, b)| a != b).count();
        lines.push_str(&format!(
            "{} {:#x} {} title {:016x} card {:016x} now {:016x} bytes differing {differ}\n",
            p.frame,
            p.address,
            len,
            hash(&p.title),
            hash(&card),
            hash(now)
        ));
        if differ != 0 {
            let _ = std::fs::write(dir.join(format!("probe-{}-{:#x}-card.bin", p.frame, p.address)), &card);
            let _ = std::fs::write(dir.join(format!("probe-{}-{:#x}-title.bin", p.frame, p.address)), &p.title);
        }
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("probes.txt")) {
        let _ = f.write_all(lines.as_bytes());
    }
}

#[cfg(test)]
mod tests {
    /// `VICTORY_OPS_ASYNC_CAPTURE` unset: an op of a frame nobody listed is
    /// not even formatted, nothing is kept, and no frame becomes listed.
    #[test]
    fn ops_cost_nothing_with_the_ring_off() {
        let set = [
            "VICTORY_OPS_ASYNC_CAPTURE",
            "VICTORY_CAPTURE",
            "VICTORY_CAPTURE_FRAMES",
            "VICTORY_CAPTURE_WORLD",
            "VICTORY_CAPTURE_BURST",
            "VICTORY_DUMP_TRIGGER",
        ];
        if set.iter().any(|v| std::env::var_os(v).is_some()) {
            return;
        }
        assert!(!super::ops_ring::on());
        super::op(0x10, || panic!("formatted with nothing to keep it"));
        super::ops_ring::at_present(1);
        super::ops_ring::pulse(crate::framelog::Pulse { frame: 1, cells: 1, d_in: None, d_out: None });
        assert!((0..64).all(|n| !super::listed(n)));
    }

    #[test]
    fn crc_matches_the_png_check_value() {
        assert_eq!(super::crc32(b"IEND"), 0xae42_6082);
    }

    /// R16G16B16A16_UNORM is integers, not half floats; 89 is 10:10:10:2,
    /// not B8G8R8A8.
    #[test]
    fn unorm16_and_xr_bias_targets_decode_as_their_formats() {
        // Red 0x8000 (a half-float -0), green 0x4000, blue 0.
        let unorm16 = [0x00, 0x80, 0x00, 0x40, 0, 0, 0xff, 0xff];
        assert_eq!(super::to_rgba(11, 1, 1, 8, &unorm16), Some(vec![255, 127, 0, 255]));
        // Red 0x3ff, green 0x1ff, blue 0, alpha 3.
        let xr = (0x3ffu32 | 0x1ff << 10 | 3 << 30).to_le_bytes();
        assert_eq!(super::to_rgba(89, 1, 1, 4, &xr), Some(vec![255, 127, 0, 255]));
        // B8G8R8A8 still swaps to RGBA.
        assert_eq!(super::to_rgba(87, 1, 1, 4, &[1, 2, 3, 4]), Some(vec![3, 2, 1, 255]));
    }
}
