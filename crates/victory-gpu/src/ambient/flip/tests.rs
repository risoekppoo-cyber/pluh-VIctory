//! The flip: its switch, what it is made for, its schedule by time and by
//! frame, its twin as the base's passes, and (on WARP) both sets made and
//! recorded in turn as the schedule says.

use super::*;
use crate::ambient::tests::{warp, without_block};
use crate::ambient::title::{CAMERA_SLOT, CAMERA_SLOTS, PROJECTION_AT, ROTATION_AT, TitleViews, defines};
use crate::ambient::{CELLS, Role, SOURCE, Views, make as make_passes, record, source};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT};
use windows::core::{Interface, s};

const BOTH: Title = Title { camera: true, normals: true };
const CAMERA_ONLY: Title = Title { camera: true, normals: false };
const NORMALS_ALONE: Title = Title { camera: false, normals: true };
const UNORDERED: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

#[test]
fn the_switch() {
    for off in ["", " ", "0", "off", " off "] {
        assert_eq!(parse(off), Asked::Off, "{off:?}");
    }
    assert_eq!(parse("5"), Asked::Every(5.0));
    assert_eq!(parse(" 2.5 "), Asked::Every(2.5));
    assert_eq!(parse("1"), Asked::Every(1.0));
    assert_eq!(parse("600"), Asked::Every(600.0));
    for bad in ["0.5", "0.99", "-5", "nan", "inf", "5s", "five", "on", "1,2", "Off", "title"] {
        assert_eq!(parse(bad), Asked::Bad, "{bad:?}");
    }
}

/// Unset (or none of its forms) there is no second set, whatever the
/// title's switches are; set, one only with something to flip.
#[test]
fn unset_there_is_no_second_set() {
    for title in [Title::default(), NORMALS_ALONE, CAMERA_ONLY, BOTH] {
        assert_eq!(wanted(Asked::Off, title), None, "{title:?}");
        assert_eq!(wanted(Asked::Bad, title), None, "{title:?}");
    }
    assert_eq!(wanted(Asked::Every(5.0), Title::default()), None, "neither title switch");
    assert_eq!(wanted(Asked::Every(5.0), NORMALS_ALONE), None, "the normals alone are not taken");
    assert_eq!(wanted(Asked::Every(5.0), CAMERA_ONLY), Some(5.0));
    assert_eq!(wanted(Asked::Every(5.0), BOTH), Some(5.0));
}

/// On for the first period, off for the next, and so on, by the time since
/// the start.
#[test]
fn the_schedule_by_time() {
    let on = |seconds: f64, at: f64| on_at(seconds, Duration::from_secs_f64(at));
    for (at, want) in [
        (0.0, true),
        (4.999, true),
        (5.0, false),
        (9.999, false),
        (10.0, true),
        (14.9, true),
        (15.0, false),
        (62.5, true),
        (67.0, false),
        (3600.0, true),
    ] {
        assert_eq!(on(5.0, at), want, "every 5 s, at {at} s");
    }
    assert!(on(2.5, 2.4) && !on(2.5, 2.5) && !on(2.5, 4.9) && on(2.5, 5.0));
}

/// By frame: a frame's set is decided by its first stand-in and kept to the
/// frame's end; a change comes at the first stand-in of the next frame. A
/// line for the first frame and for each change, none for the others.
#[test]
fn a_frame_is_one_set_and_a_flip_comes_at_the_next() {
    let start = Instant::now();
    let at = |s: f64| start + Duration::from_secs_f64(s);
    let decided = |on, flipped| Decided { on, flipped };
    let mut latch = Latch::new();
    for (frame, seconds, want) in [
        (100, 0.0, decided(true, true)),
        (100, 0.5, decided(true, false)),
        (101, 4.9, decided(true, false)),
        // Past the period, in a frame decided on.
        (101, 5.2, decided(true, false)),
        (102, 5.3, decided(false, true)),
        (102, 10.1, decided(false, false)),
        (103, 10.2, decided(true, true)),
        (104, 12.0, decided(true, false)),
        // A frame after a long one (a load) two periods on: on as before,
        // nothing to say.
        (105, 21.0, decided(true, false)),
        (106, 25.0, decided(false, true)),
        (107, 25.1, decided(false, false)),
    ] {
        assert_eq!(latch.at(5.0, frame, at(seconds)), want, "frame {frame} at {seconds} s");
    }
}

#[test]
fn the_twin_is_the_run_without_the_title() {
    for title in [CAMERA_ONLY, BOTH] {
        for (span, bound, occluded, dither, clean) in
            [(0, false, false, false, false), (8, true, true, true, true), (4, true, false, true, false)]
        {
            let run = Switches { span, bound, occluded, dither, clean, title };
            assert_eq!(untitled(run), Switches { title: Title::default(), ..run }, "{run:?}");
            assert_eq!(defines(untitled(run).title), "", "{run:?}: no title define");
        }
    }
}

/// As `off_the_passes_are_the_bases` has it for the dither and the title:
/// the twin's passes, for every set of defines the passes are made with,
/// the dither on or off, a span or none, compile to the same bytes as the
/// source without the title's blocks (the base's). The flip's off side is
/// the base's passes for the run's other switches; and the source has
/// nothing of the flip, so unset the passes are made from it as before.
#[test]
fn off_the_flips_twin_is_the_bases() {
    assert!(!SOURCE.contains("FLIP"), "nothing of the flip in the passes' source");
    let base = ["TITLE_CAMERA", "TITLE_NORMALS", "CAMERA_CHECK"].iter().fold(SOURCE.to_owned(), |s, b| without_block(&s, b));
    assert_ne!(base, SOURCE, "the title's blocks are in the source");
    let passes = [
        ("KEEP", "", s!("keep")),
        ("KEEP", "#define MEAN_CLEAN\n", s!("keep")),
        ("KEEP", "#define GEO_MEAN\n", s!("mean")),
        ("PLACE", "", s!("place")),
        ("GATHER", "", s!("gather")),
        ("RAISE", "", s!("raise")),
        ("AIR", "", s!("clear_air")),
        ("REFLECT", "", s!("reflect_light")),
        ("REFLECT", "#define OCCLUDED\n", s!("reflect_light")),
        ("BOUND", "", s!("bound_sky")),
    ];
    let compile = |text: &str, entry| crate::host::compile(text, entry, s!("cs_5_1")).expect("the pass compiles");
    let mut compared = 0;
    for dither in [false, true] {
        let d = if dither { "#define DITHER_FRAME\n" } else { "" };
        for span in [0, 8] {
            let twin = untitled(Switches { span, dither, title: BOTH, ..Default::default() });
            for (part, more, entry) in passes {
                let off = compile(&source(part, twin.span, &format!("{more}{}", defines(twin.title)), twin.dither), entry);
                let was = compile(&format!("#define {part}\n#define NORMAL_SPAN {span}\n{more}{d}{base}"), entry);
                assert!(off == was, "{part} {more:?} span {span} dither {dither}: the twin is not the base's bytes");
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 40);
}

/// Unset, none of its forms, or with nothing to flip: no twin, and the
/// stand-in records with the run's set.
#[test]
fn warp_unset_makes_no_second_set() {
    let Some(rig) = warp::Rig::new() else {
        return;
    };
    let run = Switches { title: BOTH, ..Default::default() };
    let titled = build(&rig.device, |b| rig.mapped(b), run).expect("the run's passes");
    assert!(twin_for(Asked::Off, &rig.device, &titled, run).is_none(), "unset");
    assert!(twin_for(Asked::Bad, &rig.device, &titled, run).is_none(), "none of its forms");
    let plain = Switches::default();
    let base = build(&rig.device, |b| rig.mapped(b), plain).expect("the base's passes");
    assert!(twin_for(Asked::Every(5.0), &rig.device, &base, plain).is_none(), "nothing to flip");
    // Nothing made it: the stand-in takes the run's set, the latch untouched.
    assert!(TWIN.get().is_none());
    let titled: &'static Pass = Box::leak(Box::new(titled));
    assert!(std::ptr::eq(recording(titled), titled));
}

/// The resolve's constant buffer with a camera that passes the check: a
/// block that does not turn (the camera's axes the world's) and a reversed
/// projection taking rows, w = -z.
fn camera_buffer(tan_y: f32, aspect: f32, near: f32) -> Vec<u8> {
    let mut words = [0.0f32; 32];
    let r = ROTATION_AT as usize / 4;
    for i in 0..4 {
        words[r + 5 * i] = 1.0;
    }
    let p = PROJECTION_AT as usize / 4;
    words[p] = 1.0 / tan_y / aspect;
    words[p + 5] = 1.0 / tan_y;
    words[p + 11] = -1.0;
    words[p + 14] = near;
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A direction of the upper half (z not below 0) in the octahedral form of
/// the title's normals, two 8-bit channels (red the low byte).
fn octahedral(n: [f32; 3]) -> u16 {
    assert!(n[2] >= 0.0, "the upper half");
    let sum = n[0].abs() + n[1].abs() + n[2].abs();
    let unorm = |v: f32| ((v / sum * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u16;
    unorm(n[0]) | unorm(n[1]) << 8
}

/// With the flip on both sets exist: the run's with the camera's passes and
/// `raise` with the normals, the twin with neither (12 constants, as the
/// base's), over the run's own cells and points. The resolve's stand-in then
/// records, frame by frame and two dispatches a frame, with the set the
/// schedule gives: in each frame on, the camera is taken (counted) and the
/// wall lit as the run's set lights it alone; in each frame off, nothing is
/// counted and the wall is lit bit for bit as the base's passes light it.
/// The lines fall where the schedule flips, at a frame's first dispatch.
#[test]
fn warp_the_flip_records_each_set_in_turn() {
    let Some(mut rig) = warp::Rig::new() else {
        return;
    };
    let run = Switches { title: BOTH, ..Default::default() };
    let titled = build(&rig.device, |b| rig.mapped(b), run).expect("the run's passes");
    let twin = twin_for(Asked::Every(1.0), &rig.device, &titled, run).expect("the twin");
    assert_eq!((twin.seconds, twin.what), (1.0, "camera and normals"));
    assert!(titled.camera.is_some() && titled.raise_titled.is_some() && titled.constants() == 13, "the run's set");
    let off = &twin.pass;
    assert!(off.camera.is_none() && off.raise_titled.is_none() && off.constants() == 12, "the twin");
    assert_eq!(off.cells.as_raw(), titled.cells.as_raw(), "one history: the run's cells");
    assert_eq!(off.points.as_raw(), titled.points.as_raw(), "and its points");
    let base = make_passes(&rig.device, |b| rig.mapped(b), 0, false, false, false, false).expect("the base's passes");

    let size = [160u32, 90];
    let (w, h) = (size[0] as usize, size[1] as usize);
    let (near, tan_y) = (0.05f32, 0.3f32);
    // A wall 4 m away; the title's normals 40 degrees towards x.
    let depth = vec![(near / 4.0f32).to_bits(); w * h];
    let (sin, cos) = 40f32.to_radians().sin_cos();
    let normals = vec![octahedral([sin, 0.0, cos]); w * h];
    let buffer = camera_buffer(tan_y, size[0] as f32 / size[1] as f32, near);
    // The cells' light, dark on the left and bright on the right, and the
    // room's mean, the same for the run's set and the base's.
    let light: Vec<[f32; 4]> = (0..CELLS).map(|i| if i % 64 < 32 { [0.2, 0.2, 0.2, 1.0] } else { [2.0, 2.0, 2.0, 1.0] }).collect();
    for pass in [&titled, &base] {
        warp::put_float4s(&pass.cells, 0, &light);
        warp::put_float4s(&pass.cells, CELLS, &[[1.0; 4]]);
    }
    warp::put_float4s(&titled.cells, CAMERA_SLOT, &[[0.0; 4]; CAMERA_SLOTS as usize]);
    // As `after` lays them out: level 1, no creases' shade, the guesses.
    let mut words = [0u32; 13];
    for (to, v) in words.iter_mut().zip([1.0f32, 0.0, 0.0, 0.6, 0.1, 0.45]) {
        *to = v.to_bits();
    }
    (words[6], words[7]) = (size[0], size[1]);
    (words[8], words[9]) = (0.04f32.to_bits(), 4.0f32.to_bits());
    // A dispatch of the resolve's stand-in, with the title's views as the
    // runtime gives them whichever set records.
    let resolve = |rig: &mut warp::Rig, pass: &Pass| -> Vec<u32> {
        let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, size, &depth, false, READ);
        let image = rig.texture(DXGI_FORMAT_R32_UINT, size, &vec![0; w * h], true, UNORDERED);
        let texture = rig.texture16(DXGI_FORMAT_R8G8_UNORM, size, &normals, true, UNORDERED);
        let (_held, camera) = rig.cbv(3, &buffer);
        let views = Views {
            image: rig.uav(0, &image, DXGI_FORMAT_R32_UINT),
            depth: rig.srv(1, &seen, DXGI_FORMAT_R32_FLOAT),
            size,
            slices: 1,
            depth_size: size,
            title: TitleViews { camera: Some(camera), normals: Some(rig.uav(2, &texture, DXGI_FORMAT_R8G8_UNORM)) },
        };
        assert!(record(&rig.list, pass, Role::Resolve, &words[..pass.constants()], &views, 0.0, false));
        rig.read(&image, size, UNORDERED)
    };
    let counts = || {
        let c = warp::float4s(&titled.cells, CAMERA_SLOT + 4, 1)[0];
        [c[0], c[1]]
    };
    let alone = resolve(&mut rig, &titled);
    assert_eq!(counts(), [1.0, 0.0], "the run's set takes the camera");
    let as_base = resolve(&mut rig, &base);
    assert!(alone != as_base, "the two sides light the wall differently");

    let start = Instant::now();
    let mut latch = Latch::new();
    let mut said = Vec::new();
    let mut taken = counts()[0];
    // Frames 0.4 s apart, every 1 s: on for frames 0 to 2 (the second
    // dispatch of frame 2 is past the second), off for 3 and 4, on for 5 to
    // 7, off from 8.
    for frame in 0..10u64 {
        let begun = f64::from(frame as u32) * 0.4;
        let want = on_at(1.0, Duration::from_secs_f64(begun));
        for later in [0.0, 0.3] {
            let decided = latch.at(1.0, frame, start + Duration::from_secs_f64(begun + later));
            assert_eq!(decided.on, want, "frame {frame}, {later} s in");
            if decided.flipped {
                said.push((frame, decided.on));
            }
            let lit = resolve(&mut rig, pick(&titled, off, decided));
            let [now_taken, fell] = counts();
            assert_eq!(fell, 0.0, "frame {frame}: no fall back");
            if want {
                assert_eq!(now_taken, taken + 1.0, "frame {frame}: the run's set counts its camera");
                assert!(lit == alone, "frame {frame}: lit as the run's set lights it");
            } else {
                assert_eq!(now_taken, taken, "frame {frame}: the twin has no camera pass");
                assert!(lit == as_base, "frame {frame}: lit bit for bit as the base's passes");
            }
            taken = now_taken;
        }
    }
    assert_eq!(said, [(0, true), (3, false), (5, true), (8, false)]);
    eprintln!("on WARP, the flips (frame, the title's on): {said:?}; {taken} cameras taken");
}
