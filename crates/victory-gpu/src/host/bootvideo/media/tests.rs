use std::path::PathBuf;

use windows::core::GUID;

use super::*;

/// The host device, on WARP only: these tests never draw on the real card
/// (`VICTORY_WARP=1 VICTORY_D3D12_WARP=1`, which a build without
/// diagnostics ignores), and never show a window.
fn warp() -> Option<&'static Host> {
    if !cfg!(feature = "diagnostics") || !crate::switch::on("VICTORY_WARP") || !crate::switch::on("VICTORY_D3D12_WARP") {
        eprintln!("skipped: not on WARP");
        return None;
    }
    Some(crate::host::host().expect("WARP device"))
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("victory-boot-video-file-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a folder for the test");
    dir
}

const FPS: u32 = 24;
const SIZE: (u32, u32) = (160, 96);
/// The luma of each frame of the file made here (grey: chroma 128).
const LUMAS: [u8; 6] = [40, 70, 100, 130, 160, 190];

/// An H.264 file of `lumas.len()` grey frames `size`, at [`FPS`], made by Media Foundation's own encoder.
fn write_mp4(path: &Path, size: (u32, u32), lumas: &[u8]) -> Result<(), String> {
    let mf = Started::new()?;
    let url = HSTRING::from(path.as_os_str());
    let e = |e: windows::core::Error| e.to_string();
    let (w, h) = size;
    // SAFETY: objects of ours, used on this thread while they live; buffers locked while written.
    unsafe {
        let mut raw = std::ptr::null_mut();
        (mf.mf().writer)(PCWSTR(url.as_ptr()), std::ptr::null_mut(), std::ptr::null_mut(), &mut raw).ok().map_err(e)?;
        let writer = IMFSinkWriter::from_raw(raw);
        let video = |subtype: &GUID| -> Result<IMFMediaType, String> {
            let ty = mf.media_type()?;
            ty.SetGUID(&MF_MT_MAJOR_TYPE, &MFMediaType_Video).map_err(e)?;
            ty.SetGUID(&MF_MT_SUBTYPE, subtype).map_err(e)?;
            ty.SetUINT32(&MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive.0 as u32).map_err(e)?;
            ty.SetUINT64(&MF_MT_FRAME_SIZE, u64::from(w) << 32 | u64::from(h)).map_err(e)?;
            ty.SetUINT64(&MF_MT_FRAME_RATE, u64::from(FPS) << 32 | 1).map_err(e)?;
            ty.SetUINT64(&MF_MT_PIXEL_ASPECT_RATIO, 1 << 32 | 1).map_err(e)?;
            Ok(ty)
        };
        let out = video(&MFVideoFormat_H264)?;
        out.SetUINT32(&MF_MT_AVG_BITRATE, 2_000_000).map_err(e)?;
        let stream = writer.AddStream(&out).map_err(e)?;
        writer.SetInputMediaType(stream, &video(&MFVideoFormat_NV12)?, None).map_err(e)?;
        writer.BeginWriting().map_err(e)?;
        let (luma, bytes) = ((w * h) as usize, (w * h * 3 / 2) as usize);
        let tick = 10_000_000 / i64::from(FPS);
        for (i, &y) in lumas.iter().enumerate() {
            let mut raw = std::ptr::null_mut();
            (mf.mf().buffer)(bytes as u32, &mut raw).ok().map_err(e)?;
            let buffer = IMFMediaBuffer::from_raw(raw);
            let mut data = std::ptr::null_mut();
            buffer.Lock(&mut data, None, None).map_err(e)?;
            let frame = std::slice::from_raw_parts_mut(data, bytes);
            frame[..luma].fill(y);
            frame[luma..].fill(128);
            buffer.Unlock().map_err(e)?;
            buffer.SetCurrentLength(bytes as u32).map_err(e)?;
            let mut raw = std::ptr::null_mut();
            (mf.mf().sample)(&mut raw).ok().map_err(e)?;
            let sample = IMFSample::from_raw(raw);
            sample.AddBuffer(&buffer).map_err(e)?;
            sample.SetSampleTime(i as i64 * tick).map_err(e)?;
            sample.SetSampleDuration(tick).map_err(e)?;
            writer.WriteSample(stream, &sample).map_err(e)?;
        }
        writer.Finalize().map_err(e)?;
    }
    Ok(())
}

/// A folder with a `video.json` naming `video.mp4`, and the file made here.
fn file_folder(name: &str) -> PathBuf {
    let dir = folder(name);
    write_mp4(&dir.join("video.mp4"), SIZE, &LUMAS).expect("Media Foundation's encoder wrote a file");
    let json = format!("{{\"frames\": {}, \"fps\": {FPS}, \"width\": {}, \"height\": {}, \"video\": \"video.mp4\"}}", LUMAS.len(), SIZE.0, SIZE.1);
    std::fs::write(dir.join("video.json"), json).expect("video.json");
    dir
}

/// Signals and steps until a frame is shown or the video ends (the decoder is a thread of its own).
fn shown_at(media: &mut Media, host: &Host, elapsed: f64) -> Step {
    let began = Instant::now();
    loop {
        let release = media.signal(host);
        match media.step(elapsed, release) {
            Step::Keep if began.elapsed() < Duration::from_secs(20) => std::thread::sleep(Duration::from_millis(1)),
            step => return step,
        }
    }
}

/// The video over, and everything it held let go.
fn finish(media: Media, why: Option<String>) {
    let mut ending = media.end(why);
    let began = Instant::now();
    while !ending.tick() {
        assert!(began.elapsed() < Duration::from_secs(20), "not let go");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// `bytes` of `buffer` (in the common state), read back.
fn read_buffer(host: &Host, buffer: &ID3D12Resource, bytes: u64) -> Vec<u8> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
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
    let mut read: Option<ID3D12Resource> = None;
    let list = host.new_list().expect("a list");
    // SAFETY: plain creation; the copy has run before the map.
    unsafe {
        host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut read).expect("a readback buffer");
        let read = read.expect("a readback buffer");
        list.list.CopyBufferRegion(&read, 0, buffer, 0, bytes);
        list.close();
        host.execute_sync_internal(&list);
        let mut data = std::ptr::null_mut();
        read.Map(0, None, Some(&mut data)).expect("mapped");
        let out = std::slice::from_raw_parts(data.cast::<u8>(), bytes as usize).to_vec();
        read.Unmap(0, None);
        out
    }
}

#[test]
fn a_video_key_is_parsed() {
    let dir = Path::new("v");
    // With a file, the frames' pattern is not needed (and kept for the cover when given).
    let plan = Plan::parse(dir, "{\"frames\": 241, \"fps\": 24, \"width\": 3840, \"height\": 2160, \"video\": \"video.mp4\"}", 1).expect("a plan");
    assert_eq!(plan.video.as_deref(), Some("video.mp4"));
    assert!(!plan.has_frames());
    assert_eq!(plan.total(), 241);
    let both = Plan::parse(dir, "{\"frames\": 4, \"fps\": 24, \"width\": 8, \"height\": 8, \"pattern\": \"frames/%04d.qoi\", \"video\": \"v.mp4\", \"first\": 1}", 2)
        .expect("a plan");
    assert_eq!((both.video.as_deref(), both.has_frames(), both.loops), (Some("v.mp4"), true, 2));
    // Without it, as before: the frames are named, or there is nothing to play.
    let frames = Plan::parse(dir, "{\"frames\": 4, \"fps\": 24, \"width\": 8, \"height\": 8, \"pattern\": \"%d.qoi\"}", 1).expect("a plan");
    assert_eq!(frames.video, None);
    assert!(Plan::parse(dir, "{\"frames\": 4, \"fps\": 24, \"width\": 8, \"height\": 8}", 1).is_err());
    assert!(Plan::parse(dir, "{\"frames\": 4, \"fps\": 24, \"width\": 8, \"height\": 8, \"video\": \"\"}", 1).is_err());
}

#[test]
fn the_ring_s_layout_is_nv12_in_buffers() {
    let Some(host) = warp() else { return };
    assert!(Layout::of(&host.device, (7, 4)).is_err(), "an odd size is not NV12");
    let layout = Layout::of(&host.device, (3840, 2160)).expect("a layout");
    let [luma, chroma] = layout.planes;
    assert_eq!((luma.Footprint.Width, luma.Footprint.Height, chroma.Footprint.Width, chroma.Footprint.Height), (3840, 2160, 1920, 1080));
    assert!(chroma.Offset >= u64::from(luma.Footprint.RowPitch) * 2160 && chroma.Offset.is_multiple_of(512));
    // Three frames of 3840 by 2160 on the card (rows padded as the device lays them out): about 40 MB, none of it the PC's.
    let card = Card::new(&host.device, (3840, 2160)).expect("the ring");
    assert_eq!(card.bytes(), 3 * layout.bytes);
    assert!(layout.bytes >= 3840 * 2160 * 3 / 2 && layout.bytes < 14 << 20, "{} bytes a frame", layout.bytes);
}

#[test]
fn a_missing_file_ends_the_video_with_its_warning() {
    let Some(host) = warp() else { return };
    let dir = folder("missing");
    let json = "{\"frames\": 4, \"fps\": 24, \"width\": 160, \"height\": 96, \"video\": \"missing.mp4\"}";
    std::fs::write(dir.join("video.json"), json).expect("video.json");
    let plan = Plan::read(&dir, 1).expect("the plan");
    let mut media = Media::start(host, plan, Private::before()).expect("started");
    match shown_at(&mut media, host, 0.0) {
        Step::End(Some(why)) => assert!(why.starts_with("missing.mp4: "), "{why}"),
        other => panic!("not ended with why: {other:?}"),
    }
    let ended = media.decoder.as_ref().map(JoinHandle::is_finished);
    finish(media, Some("missing".to_owned()));
    assert!(ended.is_some());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_file_made_here_decodes_into_the_ring_and_plays_in_order() {
    let Some(host) = warp() else { return };
    let dir = file_folder("order");
    // Named with forward slashes, as a shell names it.
    let named = PathBuf::from(dir.to_string_lossy().replace('\\', "/"));
    let mut media = Media::start(host, Plan::read(&named, 1).expect("the plan"), Private::before()).expect("started");
    for (i, &luma) in LUMAS.iter().enumerate() {
        let i = i as u64;
        let step = shown_at(&mut media, host, (i as f64 + 0.5) / f64::from(FPS));
        let Step::Show { n, slot } = step else { panic!("frame {i} was not shown: {step:?}") };
        assert_eq!(n, i);
        // The frame is on the card, in the ring: its luma and chroma as written (lossily).
        let read = read_buffer(host, &media.card.slots[slot], media.card.layout.bytes);
        let [y, uv] = media.card.layout.planes.map(|p| p.Offset as usize);
        let centre = y + (SIZE.1 / 2) as usize * media.card.layout.planes[0].Footprint.RowPitch as usize + (SIZE.0 / 2) as usize;
        assert!(read[centre].abs_diff(luma) <= 6, "frame {i}: luma {} for {luma}", read[centre]);
        assert!(read[uv].abs_diff(128) <= 6 && read[uv + 1].abs_diff(128) <= 6, "frame {i}: chroma {:?}", &read[uv..uv + 2]);
    }
    assert_eq!(media.step(6.5 / f64::from(FPS), media.release), Step::End(None));
    let (shown, skipped, _, route) = media.counts();
    assert_eq!((shown, skipped), (6, 0));
    let route = route.expect("a route");
    eprintln!("on WARP the frames came {}", route.text());
    finish(media, None);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn frames_late_are_skipped_never_queued() {
    let Some(host) = warp() else { return };
    let dir = file_folder("late");
    let mut media = Media::start(host, Plan::read(&dir, 1).expect("the plan"), Private::before()).expect("started");
    let first = shown_at(&mut media, host, 0.5 / f64::from(FPS));
    assert!(matches!(first, Step::Show { n: 0, .. }), "{first:?}");
    // A present four frames later: the newest decoded at or before it, until frame 4 itself.
    let began = Instant::now();
    loop {
        match shown_at(&mut media, host, 4.5 / f64::from(FPS)) {
            Step::Show { n: 4, .. } => break,
            Step::Show { n, .. } => assert!(n < 4, "frame {n} is not due"),
            other => panic!("{other:?}"),
        }
        assert!(began.elapsed() < Duration::from_secs(20));
    }
    let (shown, skipped, ..) = media.counts();
    assert!(shown <= 4 && skipped >= 1 && shown + skipped == 5, "{shown} shown, {skipped} skipped");
    assert!(matches!(shown_at(&mut media, host, 5.5 / f64::from(FPS)), Step::Show { n: 5, .. }));
    finish(media, None);
    let _ = std::fs::remove_dir_all(dir);
}

/// BT.709 limited-range NV12 of a colour.
fn yuv([r, g, b]: [u8; 3]) -> [u8; 3] {
    let [r, g, b] = [r, g, b].map(|v| f64::from(v) / 255.0);
    let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let (cb, cr) = ((b - y) / 1.8556, (r - y) / 1.5748);
    [16.0 + 219.0 * y, 128.0 + 224.0 * cb, 128.0 + 224.0 * cr].map(|v| v.round() as u8)
}

fn half(bits: u16) -> f32 {
    let (exp, mantissa) = (i32::from((bits >> 10) & 31), f32::from(bits & 1023));
    if exp == 0 { mantissa / 1024.0 * 2f32.powi(-14) } else { (1.0 + mantissa / 1024.0) * 2f32.powi(exp - 15) }
}

/// The pixel `bytes` of `format` as red, green, blue from 0 to 1 (the light undone for the float one).
fn colour(format: DXGI_FORMAT, bytes: &[u8]) -> [f32; 3] {
    let word = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    let unlight = |v: f32| if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    match format {
        DXGI_FORMAT_R8G8B8A8_UNORM => [0, 1, 2].map(|i| f32::from(bytes[i]) / 255.0),
        DXGI_FORMAT_B8G8R8A8_UNORM => [2, 1, 0].map(|i| f32::from(bytes[i]) / 255.0),
        DXGI_FORMAT_R10G10B10A2_UNORM => [0, 10, 20].map(|s| ((word(0) >> s) & 1023) as f32 / 1023.0),
        _ => [0, 2, 4].map(|i| unlight(half(u16::from_le_bytes([bytes[i], bytes[i + 1]])))),
    }
}

#[test]
fn a_frame_is_drawn_in_each_format_scaled_and_letterboxed() {
    let Some(host) = warp() else { return };
    let (src, out) = ((8, 4), (16, 12));
    let card = Card::new(&host.device, src).expect("the ring");
    let layout = card.layout;
    let rgb = [200u8, 100, 50];
    let [y, u, v] = yuv(rgb);
    // Slot 0: the colour, through an upload buffer.
    let (up, data) = host.upload_buffer(layout.bytes).expect("an upload buffer");
    // SAFETY: a mapped buffer of this length.
    let frame = unsafe { std::slice::from_raw_parts_mut(data, layout.bytes as usize) };
    let [luma, chroma] = layout.planes;
    for row in 0..src.1 as usize {
        let at = luma.Offset as usize + row * luma.Footprint.RowPitch as usize;
        frame[at..at + src.0 as usize].fill(y);
    }
    for row in 0..(src.1 / 2) as usize {
        let at = chroma.Offset as usize + row * chroma.Footprint.RowPitch as usize;
        for x in 0..(src.0 / 2) as usize {
            frame[at + 2 * x..at + 2 * x + 2].copy_from_slice(&[u, v]);
        }
    }
    let list = host.new_list().expect("a list");
    // SAFETY: an open list and two buffers of this length.
    unsafe { list.list.CopyBufferRegion(&card.slots[0], 0, &up, 0, layout.bytes) };
    list.close();
    host.execute_sync_internal(&list);
    let placed = fit(src, out);
    assert_eq!(placed, Fit { out, at: (0, 2), size: (16, 8) });
    for format in [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R10G10B10A2_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT] {
        let pipeline = Pipeline::new(host, format).expect("a pipeline");
        let target = render_target(host, format, out);
        let list = host.new_list().expect("a list");
        pipeline.draw(host, &list, &card.slots[0], &layout, &target, &placed);
        let bytes = crate::host::picture::pixel_bytes(format).expect("a format drawn") as usize;
        let (read, pitch) = read_texture(host, &list, &target, format, out);
        let px = |x: usize, y: usize| colour(format, &read[y * pitch + x * bytes..y * pitch + (x + 1) * bytes]);
        for (x, y) in [(0, 0), (15, 1), (7, 10), (15, 11)] {
            assert!(px(x, y).iter().all(|c| c.abs() < 0.01), "{format:?}: black around it at {x}, {y}: {:?}", px(x, y));
        }
        for (x, y) in [(0, 2), (8, 6), (15, 9)] {
            let got = px(x, y);
            for (c, want) in got.iter().zip(rgb) {
                assert!((c - f32::from(want) / 255.0).abs() < 0.025, "{format:?} at {x}, {y}: {got:?} for {rgb:?}");
            }
        }
    }
}

fn render_target(host: &Host, format: DXGI_FORMAT, (w, h): (u32, u32)) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(w),
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut texture = None;
    // SAFETY: valid descriptions; it starts as a back buffer does at the video's draw.
    unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut texture) }
        .expect("a target");
    texture.expect("a target")
}

/// `texture` (in the copy-destination state) read back after what `list` recorded: its bytes and row pitch.
fn read_texture(host: &Host, list: &HostList, texture: &ID3D12Resource, format: DXGI_FORMAT, (w, h): (u32, u32)) -> (Vec<u8>, usize) {
    let pitch = (w * crate::host::picture::pixel_bytes(format).expect("a format")).next_multiple_of(256);
    let bytes = u64::from(pitch) * u64::from(h);
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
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
    let mut read: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; an open list; the copy has run before the map.
    unsafe {
        host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut read).expect("a readback buffer");
        let read = read.expect("a readback buffer");
        list.list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&read),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: w, Height: h, Depth: 1, RowPitch: pitch },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.close();
        host.execute_sync_internal(list);
        let mut data = std::ptr::null_mut();
        read.Map(0, None, Some(&mut data)).expect("mapped");
        let out = std::slice::from_raw_parts(data.cast::<u8>(), bytes as usize).to_vec();
        read.Unmap(0, None);
        (out, pitch as usize)
    }
}
