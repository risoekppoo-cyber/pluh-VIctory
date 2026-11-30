//! The title's camera and normals: the switches, the camera pass's check and
//! counts, the octahedral decode, `raise` over a faceted cylinder and at
//! edges (on WARP), and the passes with both unset as the base's.

use super::*;
use crate::ambient::tests::{warp, without_block};
use crate::ambient::{CELL_BYTES, CELLS, POINT_BYTES, Pass, Role, SOURCE, Switches, Views, build, make, record, source, uav_barrier};
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8_UNORM, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT};
use windows::core::s;

const UNORDERED: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const BOTH: Title = Title { camera: true, normals: true };
const CAMERA_ONLY: Title = Title { camera: true, normals: false };

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalized(v: [f32; 3]) -> [f32; 3] {
    let l = dot(v, v).sqrt();
    v.map(|c| c / l)
}

fn degrees_between(a: [f32; 3], b: [f32; 3]) -> f32 {
    (dot(normalized(a), normalized(b)).clamp(-1.0, 1.0)).acos().to_degrees()
}

/// A rotation with no symmetry: `yaw` about z, then `pitch` about x and
/// `roll` about y (radians); as the block's rows lie.
fn turned(yaw: f64, pitch: f64, roll: f64) -> [[f32; 3]; 3] {
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    let (sr, cr) = roll.sin_cos();
    let z = [[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]];
    let x = [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]];
    let y = [[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]];
    let times = |a: [[f64; 3]; 3], b: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
        std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
    };
    let m = times(times(z, x), y);
    std::array::from_fn(|r| std::array::from_fn(|c| m[r][c] as f32))
}

/// The block of a level camera looking along `heading` (radians from the
/// world's x, z up), as the rows lie: its columns the camera's right, up and
/// back in the world (the form a run's log shows: the middle column stays
/// (0, 0, 1) through a level turn while the others follow the heading).
fn level(heading: f64) -> [[f32; 3]; 3] {
    let (s, c) = heading.sin_cos();
    let (s, c) = (s as f32, c as f32);
    let (right, up, back) = ([s, -c, 0.0], [0.0, 0.0, 1.0], [-c, -s, 0.0]);
    std::array::from_fn(|j| [right[j], up[j], back[j]])
}

/// The resolve's constant buffer as a run found it (480 bytes): at
/// [`ROTATION_AT`] a 4x4 with `block` (rows as they lie; then a translation,
/// which nothing reads), at [`PROJECTION_AT`] a reversed projection with the
/// far plane at infinity, taking rows, w = -z.
fn camera_words(block: &[[f32; 3]; 3], tan_y: f32, aspect: f32, near: f32) -> Vec<f32> {
    let mut words = vec![0.0f32; 120];
    let r = ROTATION_AT as usize / 4;
    for (j, row) in block.iter().enumerate() {
        words[r + 4 * j..r + 4 * j + 3].copy_from_slice(row);
    }
    words[r + 12..r + 16].copy_from_slice(&[3.0, -2.0, 7.5, 1.0]);
    let p = PROJECTION_AT as usize / 4;
    let sy = 1.0 / tan_y;
    // P[r][c] at p + 4r + c.
    words[p] = sy / aspect;
    words[p + 5] = sy;
    words[p + 11] = -1.0;
    words[p + 14] = near;
    words
}

fn bytes(words: &[f32]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A world direction in the stand-in's view (x right, y up, z away) for a
/// camera whose block is `block`.
fn to_view(block: &[[f32; 3]; 3], w: [f32; 3]) -> [f32; 3] {
    let column = |i: usize| [block[0][i], block[1][i], block[2][i]];
    [dot(column(0), w), dot(column(1), w), -dot(column(2), w)]
}

/// The other way.
fn to_world(block: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    let t = [v[0], v[1], -v[2]];
    std::array::from_fn(|j| (0..3).map(|i| block[j][i] * t[i]).sum())
}

/// `n` in the octahedral form, two 8-bit channels (red the low byte): the
/// form the indoor dump's two-channel target matched.
fn encode(n: [f32; 3]) -> u16 {
    let sign = |v: f32| if v >= 0.0 { 1.0 } else { -1.0 };
    let s = n[0].abs() + n[1].abs() + n[2].abs();
    let (mut x, mut y) = (n[0] / s, n[1] / s);
    if n[2] < 0.0 {
        (x, y) = ((1.0 - y.abs()) * sign(x), (1.0 - x.abs()) * sign(y));
    }
    let unorm = |v: f32| ((v * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u16;
    unorm(x) | unorm(y) << 8
}

/// `raise`'s packed light.
fn unpack(v: u32) -> [f32; 3] {
    let scale = 2f32.powi((v >> 27) as i32 - 24);
    [v & 511, (v >> 9) & 511, (v >> 18) & 511].map(|m| m as f32 * scale)
}

/// The passes' constants as `after` lays them out with the camera (13):
/// the guesses for near and `tan_y`, no creases' shade, level 1.
fn words(size: [u32; 2]) -> [u32; 13] {
    let mut words = [0u32; 13];
    for (to, v) in words.iter_mut().zip([1.0f32, 0.0, 0.0, 0.6, 0.1, 0.45]) {
        *to = v.to_bits();
    }
    words[6] = size[0];
    words[7] = size[1];
    words[8] = 0.04f32.to_bits();
    words[9] = 4.0f32.to_bits();
    words
}

fn titled(title: Title, rig: &warp::Rig) -> Pass {
    build(&rig.device, |b| rig.mapped(b), Switches { title, ..Default::default() }).expect("the passes, with the title")
}

/// What a dispatch binds, in the rig's heap.
struct Bound {
    depth: D3D12_GPU_DESCRIPTOR_HANDLE,
    light: D3D12_GPU_DESCRIPTOR_HANDLE,
    camera: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
    normals: Option<D3D12_GPU_DESCRIPTOR_HANDLE>,
}

/// The camera pass (if `pass` has one and a buffer is bound), then `raise`,
/// with `pass`'s root signature, as `record` lays them out. The camera's and
/// the normals' tables only where the root signature has them (with the
/// camera).
fn camera_and(rig: &warp::Rig, pass: &Pass, raise: &ID3D12PipelineState, size: [u32; 2], bound: &Bound) {
    let w = words(size);
    // SAFETY: our open list with the rig's heap set; the views are of that heap.
    unsafe {
        let l = &rig.list;
        l.SetComputeRootSignature(&pass.root);
        l.SetComputeRoot32BitConstants(0, pass.constants() as u32, w.as_ptr().cast(), 0);
        l.SetComputeRootDescriptorTable(1, bound.depth);
        l.SetComputeRootDescriptorTable(2, bound.light);
        l.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        if let (Some((check, _)), Some(camera)) = (&pass.camera, bound.camera) {
            l.SetComputeRootDescriptorTable(5, camera);
            l.SetPipelineState(check);
            l.Dispatch(1, 1, 1);
            uav_barrier(l);
        }
        if let (Some(_), Some(normals)) = (&pass.camera, bound.normals) {
            l.SetComputeRootDescriptorTable(6, normals);
        }
        l.SetPipelineState(raise);
        l.Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
}

/// The light from the points around: each the same, a mean of 1 and a first
/// moment `m` a channel; the room's mean 1; the camera's places cleared
/// (mapped memory is not promised to start at zero).
fn even_light(pass: &Pass, m: [f32; 3]) {
    warp::put_float4s(&pass.points, 0, &vec![[m[0], m[1], m[2], 1.0]; (POINT_BYTES / 16) as usize]);
    warp::put_float4s(&pass.cells, CELLS, &[[1.0, 1.0, 1.0, 1.0]]);
    if pass.camera.is_some() {
        warp::put_float4s(&pass.cells, CAMERA_SLOT, &[[0.0; 4]; CAMERA_SLOTS as usize]);
    }
}

/// What `raise` makes of [`even_light`] where the direction is `n`: the
/// gathered light `1 + 1.2 m.n`, a fifth of it the room's mean (1).
fn lit(m: [f32; 3], n: [f32; 3]) -> f32 {
    0.8 * (1.0 + 1.2 * dot(m, n)).clamp(0.2, 2.5) + 0.2
}

/// A scene in the stand-in's view as the title would give it: the depth
/// (near / distance) and the normals (world, octahedral) of each texel, and
/// for the checks which face each texel is on (-1: none), the direction the
/// normals hold and the face's own.
struct Scene {
    depth: Vec<u32>,
    normals: Vec<u16>,
    face: Vec<i32>,
    smooth: Vec<[f32; 3]>,
    flat: Vec<[f32; 3]>,
}

/// The ray through texel (x, y), z 1 (as `seen` takes it).
fn ray(size: [u32; 2], tan_y: f32, x: u32, y: u32) -> [f64; 3] {
    let aspect = f64::from(size[0]) / f64::from(size[1]);
    let ndc = [(f64::from(x) + 0.5) / f64::from(size[0]) * 2.0 - 1.0, (f64::from(y) + 0.5) / f64::from(size[1]) * 2.0 - 1.0];
    [ndc[0] * f64::from(tan_y) * aspect, -ndc[1] * f64::from(tan_y), 1.0]
}

/// A cylinder of radius 1 standing 3 m ahead, made of 12 flat faces, before
/// a wall 8 m away; its normals those of the smooth cylinder, in the world
/// of a camera whose block is `block`.
fn cylinder(size: [u32; 2], near: f32, tan_y: f32, block: &[[f32; 3]; 3]) -> Scene {
    const FACES: usize = 12;
    let (centre, radius) = ([0.0f64, 0.0, 3.0], 1.0f64);
    let apothem = radius * (std::f64::consts::PI / FACES as f64).cos();
    let normal = |k: usize| {
        let a = std::f64::consts::TAU * k as f64 / FACES as f64 + 0.1;
        [a.sin(), 0.0, -a.cos()]
    };
    let d = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut scene = Scene { depth: Vec::new(), normals: Vec::new(), face: Vec::new(), smooth: Vec::new(), flat: Vec::new() };
    for y in 0..size[1] {
        for x in 0..size[0] {
            let dir = ray(size, tan_y, x, y);
            let (mut enter, mut leave, mut face) = (f64::NEG_INFINITY, f64::INFINITY, -1i32);
            for k in 0..FACES {
                let m = normal(k);
                let along = d(m, dir);
                let t = (apothem + d(m, centre)) / along;
                if along < 0.0 && t > enter {
                    (enter, face) = (t, k as i32);
                } else if along > 0.0 {
                    leave = leave.min(t);
                }
            }
            let hit = face >= 0 && enter <= leave && enter > 0.0;
            let (z, smooth, flat) = if hit {
                let p = dir.map(|c| c * enter);
                let out = [p[0] - centre[0], 0.0, p[2] - centre[2]];
                let l = d(out, out).sqrt();
                (enter, out.map(|c| (c / l) as f32), normal(face as usize).map(|c| c as f32))
            } else {
                (8.0, [0.0, 0.0, -1.0], [0.0, 0.0, -1.0])
            };
            scene.depth.push((near / z as f32).to_bits());
            scene.normals.push(encode(to_world(block, smooth)));
            scene.face.push(if hit { face } else { -1 });
            scene.smooth.push(smooth);
            scene.flat.push(flat);
        }
    }
    scene
}

#[test]
fn the_switches() {
    assert_eq!(parse_camera(""), Some(false), "unset");
    for off in ["0", "off", " off "] {
        assert_eq!(parse_camera(off), Some(false), "{off:?}");
    }
    assert_eq!(parse_camera("title"), Some(true));
    assert_eq!(parse_camera(" title "), Some(true));
    for other in ["1", "on", "Title", "titles", "guess", "title:1"] {
        assert_eq!(parse_camera(other), None, "{other:?}");
    }
    assert!(parse_normals("title") && parse_normals(" title "));
    for other in ["", "0", "1", "8", "Title", "on"] {
        assert!(!parse_normals(other), "{other:?}");
    }
    // `title` is no span of the depth's direction.
    assert_eq!(crate::ambient::parse_span("title"), 0);
    assert_eq!(defines(Title::default()), "", "unset: no define, the base's source");
    assert_eq!(defines(Title { camera: false, normals: true }), "", "the normals alone are nothing");
    assert_eq!(
        defines(CAMERA_ONLY),
        "#define TITLE_CAMERA\n#define CAMERA_ROTATION 0\n#define CAMERA_PROJECTION 4\n#define CAMERA_ROWS 8\n"
    );
}

/// With the camera the cells hold its places after the geometric mean's;
/// without, the base's buffer (with or without a bound).
#[test]
fn the_cells_grow_only_with_the_camera() {
    assert_eq!(cell_bytes(false, false), crate::ambient::cell_bytes(false));
    assert_eq!(cell_bytes(true, false), crate::ambient::cell_bytes(true));
    for geo in [false, true] {
        assert_eq!(cell_bytes(geo, true), CELL_BYTES + 16 + CAMERA_SLOTS * 16);
    }
    assert_eq!((CAMERA_SLOT + CAMERA_SLOTS) * 16, cell_bytes(false, true), "the camera's places end the buffer");
}

#[test]
fn the_normals_view_must_fit() {
    use windows::Win32::Graphics::Dxgi::Common::*;
    let texture = |format: DXGI_FORMAT, w: u64, h: u32| D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: w,
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let depth = [2560, 1440];
    let unorm = texture(DXGI_FORMAT_R8G8_UNORM, 2560, 1440);
    assert!(normals_fit(&unorm, 0, depth));
    assert!(normals_fit(&unorm, 49, depth));
    let typeless = texture(DXGI_FORMAT_R8G8_TYPELESS, 2560, 1440);
    assert!(normals_fit(&typeless, 49, depth), "a typeless texture seen as R8G8_UNORM");
    assert!(!normals_fit(&typeless, 0, depth), "a typeless texture as itself");
    assert!(!normals_fit(&typeless, 51, depth), "seen as R8G8_SNORM");
    assert!(!normals_fit(&texture(DXGI_FORMAT_R8G8_SNORM, 2560, 1440), 0, depth));
    assert!(!normals_fit(&texture(DXGI_FORMAT_R10G10B10A2_UNORM, 2560, 1440), 0, depth));
    assert!(!normals_fit(&unorm, 0, [1280, 720]), "not the depth's size");
    let mut volume = unorm;
    volume.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    assert!(!normals_fit(&volume, 0, depth));
}

/// The counts the camera pass keeps, as `note` says them: the first take
/// once (with the camera it gave), the first fall back once, then more fall
/// backs every ten seconds at most.
#[test]
fn the_counts_are_said_once_then_every_ten_seconds() {
    let start = Instant::now();
    let at = |s: u64| start + Duration::from_secs(s);
    let slots = |status: [f32; 3], taken: f32, fell: f32| {
        [[status[0], status[1], status[2], 0.0], [0.0; 4], [0.0; 4], [0.0; 4], [taken, fell, 0.0, 0.0]]
    };
    let (guesses, camera) = ([0.1, 0.45, 0.0], [0.05, 0.294, 1.0]);
    let mut tally = Tally::new();
    assert_eq!(tally.read(&slots([0.0; 3], 0.0, 0.0), at(0)), [], "the first read-back: nothing yet");
    assert_eq!(tally.read(&slots(guesses, 3.0, 0.0), at(1)), [], "taken before, but not by the last dispatch");
    assert_eq!(
        tally.read(&slots(camera, 30.0, 0.0), at(2)),
        [Said::Taken { near: 0.05, tan_y: 0.294, taken: 30.0, fell: 0.0 }]
    );
    assert_eq!(tally.read(&slots(camera, 60.0, 0.0), at(3)), []);
    assert_eq!(tally.read(&slots(guesses, 61.0, 1.0), at(4)), [Said::FellBack { taken: 61.0, fell: 1.0 }]);
    assert_eq!(tally.read(&slots(camera, 62.0, 2.0), at(5)), [], "within ten seconds of the last line");
    assert_eq!(tally.read(&slots(camera, 90.0, 2.0), at(14)), [Said::Counts { taken: 90.0, fell: 2.0 }]);
    assert_eq!(tally.read(&slots(camera, 120.0, 2.0), at(30)), [], "no more fall backs");
    assert_eq!(tally.read(&slots(guesses, 121.0, 3.0), at(31)), [Said::Counts { taken: 121.0, fell: 3.0 }]);
}

/// The test buffer is laid out as a run's log read the title's: the
/// finder takes the block at 0 as a 4x4 of determinant +1 whose middle
/// column is (0, 0, 1) at every heading of a level camera, the others
/// turning with it, and the projection at 64 in rows, w = -z, reversed.
#[cfg(feature = "diagnostics")]
#[test]
fn the_buffer_is_as_the_finder_read_the_titles() {
    use crate::ambient::camera::{Layout, Order, line, projections, rotations};
    let aspect = 2560.0 / 1440.0;
    for heading in [0.3, 1.2, 2.5, -2.0] {
        let block = level(heading);
        let words = camera_words(&block, 0.294, aspect, 0.05);
        let found = rotations(&words);
        let first = found.iter().find(|r| !r.axis()).expect("a block");
        assert_eq!((first.offset, first.layout, first.sign, first.rows), (0, Layout::Rows4, 1, block));
        let at = projections(&words, Some(aspect));
        assert_eq!(at.len(), 1, "{at:?}");
        assert_eq!((at[0].offset, at[0].order, at[0].w, at[0].reversed), (PROJECTION_AT as usize, Order::Rows, -1, true));
        assert!((at[0].tan_y - 0.294).abs() < 1e-4 && (at[0].near - 0.05).abs() < 1e-6, "{:?}", at[0]);
        let text = line("s1+216", 480, 480, &found, &at);
        let rows = text.split("at 0: ").nth(1).expect("the block's numbers");
        let middle: Vec<&str> = rows.split(" / ").map(|r| r.split(' ').nth(1).expect("three numbers")).collect();
        assert_eq!(middle, ["0.000", "0.000", "1.000"], "{text}");
    }
}

/// The camera pass: a camera like the title's is taken (its near plane,
/// `tan_y` and the rotation into the stand-in's view: the camera's right,
/// up and forward become x, y and z), one off by more than the check allows
/// falls back to the guesses, and each dispatch is counted as one or the
/// other; the guess pass counts as a fall back.
#[test]
fn warp_the_camera_is_checked_and_counted() {
    let Some(mut rig) = warp::Rig::new() else {
        return;
    };
    let pass = titled(CAMERA_ONLY, &rig);
    let (check, guess) = pass.camera.as_ref().expect("the camera's passes");
    assert_eq!(pass.constants(), 13, "the 13th constant with the camera");
    warp::put_float4s(&pass.cells, CAMERA_SLOT, &[[0.0; 4]; CAMERA_SLOTS as usize]);
    let aspect = 2560.0 / 1440.0;
    let run = |rig: &mut warp::Rig, pso: &ID3D12PipelineState, buffer: Option<&[f32]>| -> Vec<[f32; 4]> {
        let w = words([2560, 1440]);
        let held = buffer.map(|buffer| rig.cbv(0, &bytes(buffer)));
        // SAFETY: our open list with the rig's heap set; the view is of that heap.
        unsafe {
            rig.list.SetComputeRootSignature(&pass.root);
            rig.list.SetComputeRoot32BitConstants(0, 13, w.as_ptr().cast(), 0);
            rig.list.SetComputeRootUnorderedAccessView(3, pass.cells.GetGPUVirtualAddress());
            rig.list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
            if let Some((_, view)) = &held {
                rig.list.SetComputeRootDescriptorTable(5, *view);
            }
            rig.list.SetPipelineState(pso);
            rig.list.Dispatch(1, 1, 1);
        }
        rig.submit();
        drop(held);
        warp::float4s(&pass.cells, CAMERA_SLOT, CAMERA_SLOTS as usize)
    };
    // A level camera and an asymmetric one, as the title gives them.
    let heading = 0.8f64;
    let forward = [heading.cos() as f32, heading.sin() as f32, 0.0];
    let right = [heading.sin() as f32, -heading.cos() as f32, 0.0];
    let mut counts = [0.0f32; 2];
    for (name, block) in [("level", level(heading)), ("turned", turned(0.6, -0.25, 0.1))] {
        let got = run(&mut rig, check, Some(&camera_words(&block, 0.294, aspect, 0.05)));
        counts[0] += 1.0;
        assert_eq!(got[0][2], 1.0, "{name}: taken");
        assert!((got[0][0] - 0.05).abs() < 1e-6 && (got[0][1] - 0.294).abs() < 1e-5, "{name}: {:?}", got[0]);
        assert_eq!([got[4][0], got[4][1]], counts, "{name}: counted");
        // The rows into the stand-in's view are the block's columns, the third turned.
        let rows = [got[1], got[2], got[3]].map(|r| [r[0], r[1], r[2]]);
        for (i, axis) in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into_iter().enumerate() {
            let world = to_world(&block, axis);
            let view = rows.map(|r| dot(r, world));
            assert!(degrees_between(view, axis) < 0.01, "{name}: view axis {i} comes back as {view:?}");
        }
        let any = normalized([0.3, -0.7, 0.2]);
        let view = rows.map(|r| dot(r, any));
        assert!(degrees_between(view, to_view(&block, any)) < 0.01, "{name}: {view:?}");
        if name == "level" {
            let view = |w: [f32; 3]| rows.map(|r| dot(r, w));
            assert!(degrees_between(view(forward), [0.0, 0.0, 1.0]) < 0.01, "forward is away");
            assert!(degrees_between(view([0.0, 0.0, 1.0]), [0.0, 1.0, 0.0]) < 0.01, "the world's up is up");
            assert!(degrees_between(view(right), [1.0, 0.0, 0.0]) < 0.01, "right is right");
        }
    }
    // Within the check: rows 1.005 long.
    let block = turned(0.6, -0.25, 0.1);
    let mut near_enough = camera_words(&block, 0.294, aspect, 0.05);
    near_enough[..3].iter_mut().for_each(|v| *v *= 1.005);
    let got = run(&mut rig, check, Some(&near_enough));
    counts[0] += 1.0;
    assert_eq!((got[0][2], [got[4][0], got[4][1]]), (1.0, counts), "a row 1.005 long is taken");
    // Off by more: each falls back to the guesses, counted.
    let good = camera_words(&block, 0.294, aspect, 0.05);
    let p = PROJECTION_AT as usize / 4;
    let changed = |f: &dyn Fn(&mut Vec<f32>)| {
        let mut words = good.clone();
        f(&mut words);
        words
    };
    let bent: [f32; 3] = std::array::from_fn(|c| block[2][c] + 0.02 * block[1][c]);
    let bent = normalized(bent);
    let broken: Vec<(&str, Vec<f32>)> = vec![
        ("a row 1.02 long", changed(&|w| w[..3].iter_mut().for_each(|v| *v *= 1.02))),
        ("rows 0.02 off orthogonal", changed(&|w| w[8..11].copy_from_slice(&bent))),
        ("a mirrored block", changed(&|w| w[8..11].iter_mut().for_each(|v| *v = -*v))),
        ("not a number in the block", changed(&|w| w[4] = f32::NAN)),
        ("tan_y 0", changed(&|w| w[p + 5] = f32::INFINITY)),
        ("tan_y infinite", changed(&|w| w[p + 5] = 0.0)),
        ("tan_y 3", changed(&|w| w[p + 5] = 1.0 / 3.0)),
        ("w = +z", changed(&|w| w[p + 11] = 1.0)),
        ("no near plane", changed(&|w| w[p + 14] = 0.0)),
        ("all zeros", vec![0.0; 120]),
    ];
    for (name, words) in &broken {
        let got = run(&mut rig, check, Some(words));
        counts[1] += 1.0;
        assert_eq!(got[0], [0.1, 0.45, 0.0, 0.0], "{name}: the guesses");
        assert_eq!([got[4][0], got[4][1]], counts, "{name}: counted as a fall back");
    }
    // No buffer: the guesses, counted.
    let got = run(&mut rig, guess, None);
    counts[1] += 1.0;
    assert_eq!((got[0], [got[4][0], got[4][1]]), ([0.1, 0.45, 0.0, 0.0], counts), "the guess pass");
    // And taken again after.
    let got = run(&mut rig, check, Some(&good));
    counts[0] += 1.0;
    assert_eq!((got[0][2], [got[4][0], got[4][1]]), (1.0, counts));
    eprintln!("taken {}, fell back {}", counts[0], counts[1]);
}

/// The decode `raise` uses, on known directions through two 8-bit channels:
/// the axes, the diagonals, both sides of the fold's seam (z = 0) and the
/// lower half, each within the channels' steps (about a degree at most;
/// 0.95 the worst of these); a texel of zeros is straight down (which
/// `titled` takes as no normal).
#[test]
fn warp_the_octahedral_decode_gives_known_normals() {
    let Some(mut rig) = warp::Rig::new() else {
        return;
    };
    let pass = titled(BOTH, &rig);
    let entry = "\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid decoded(uint3 at : SV_DispatchThreadID) {\n    \
                 points[at.x] = float4(octahedral(title_normals[uint2(at.x, 0)]), 0.0);\n}\n";
    let text = format!("{}{entry}", source("RAISE", 0, &format!("{NORMALS_DEFINE}{}", defines(BOTH)), false));
    let code = crate::host::compile(&text, s!("decoded"), s!("cs_5_1")).expect("the decode compiles");
    // SAFETY: the pass's root signature, borrowed for the call; plain creation.
    let decoded: ID3D12PipelineState = unsafe {
        rig.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&pass.root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })
    }
    .expect("the decode");
    let r = std::f32::consts::FRAC_1_SQRT_2;
    let mut known: Vec<[f32; 3]> = vec![
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
        [r, r, 0.0],
        [-r, r, 0.0],
        [0.0, r, -r],
        [r, 0.0, r],
    ];
    for sx in [1.0, -1.0] {
        for sy in [1.0, -1.0] {
            for sz in [1.0, -1.0] {
                known.push(normalized([sx, sy, sz]));
                // Both sides of the seam, and well into the lower half.
                known.push(normalized([0.6 * sx, 0.8 * sy, 0.01 * sz]));
                known.push(normalized([0.3 * sx, 0.4 * sy, 0.866 * sz]));
            }
        }
    }
    let n = known.len() as u32;
    let mut texels: Vec<u16> = known.iter().map(|&k| encode(k)).collect();
    texels.push(0);
    let normals = rig.texture16(DXGI_FORMAT_R8G8_UNORM, [n + 1, 1], &texels, true, UNORDERED);
    let view = rig.uav(0, &normals, DXGI_FORMAT_R8G8_UNORM);
    // SAFETY: our open list with the rig's heap set; the view is of that heap.
    unsafe {
        rig.list.SetComputeRootSignature(&pass.root);
        rig.list.SetComputeRootUnorderedAccessView(4, pass.points.GetGPUVirtualAddress());
        rig.list.SetComputeRootDescriptorTable(6, view);
        rig.list.SetPipelineState(&decoded);
        rig.list.Dispatch(n + 1, 1, 1);
    }
    rig.submit();
    let got = warp::float4s(&pass.points, 0, (n + 1) as usize);
    let mut worst = 0.0f32;
    for (k, (want, got)) in known.iter().zip(&got).enumerate() {
        let got = [got[0], got[1], got[2]];
        let off = degrees_between(got, *want);
        worst = worst.max(off);
        assert!(off < 1.1, "{k}: {want:?} decodes as {got:?}, {off} degrees off");
        assert!((dot(got, got).sqrt() - 1.0).abs() < 1e-4, "{k}: unit length");
    }
    let zero = got[n as usize];
    assert!(degrees_between([zero[0], zero[1], zero[2]], [0.0, 0.0, -1.0]) < 1e-3, "zeros: {zero:?}");
    eprintln!("{n} directions, the worst {worst:.3} degrees off");
}

/// The shirt in shade: a cylinder of 12 flat faces in the depth,
/// with the smooth cylinder's normals (octahedral, in the world of a camera
/// at an asymmetric rotation, `tan_y` 0.3) where the resolve writes them.
/// `raise` gathers a light that comes from one side (each point the same).
/// Off (the base's passes, the guessed camera) and with the camera alone,
/// the light is flat across each face and jumps at its edges (with the
/// camera, as the faces' own directions light it); with both switches on it
/// follows the smooth cylinder, the jump at the edges well under today's.
#[test]
fn warp_the_title_normals_smooth_the_facets() {
    let Some(mut rig) = warp::Rig::new() else {
        return;
    };
    let size = [320u32, 180];
    let (near, tan_y) = (0.05f32, 0.3f32);
    let block = turned(0.6, -0.25, 0.1);
    let scene = cylinder(size, near, tan_y, &block);
    let buffer = bytes(&camera_words(&block, tan_y, size[0] as f32 / size[1] as f32, near));
    let m = [0.35f32, 0.2, -0.3];
    let base = make(&rig.device, |b| rig.mapped(b), 0, false, false, false, false).expect("the passes");
    let camera = titled(CAMERA_ONLY, &rig);
    let both = titled(BOTH, &rig);
    let run = |rig: &mut warp::Rig, pass: &Pass, raise: &ID3D12PipelineState| -> Vec<f32> {
        even_light(pass, m);
        let texels = (size[0] * size[1]) as usize;
        let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, size, &scene.depth, false, READ);
        let light = rig.texture(DXGI_FORMAT_R32_UINT, size, &vec![0; texels], true, UNORDERED);
        let normals = rig.texture16(DXGI_FORMAT_R8G8_UNORM, size, &scene.normals, true, UNORDERED);
        let (_held, view) = rig.cbv(3, &buffer);
        let bound = Bound {
            depth: rig.srv(1, &seen, DXGI_FORMAT_R32_FLOAT),
            light: rig.uav(0, &light, DXGI_FORMAT_R32_UINT),
            camera: Some(view),
            normals: Some(rig.uav(2, &normals, DXGI_FORMAT_R8G8_UNORM)),
        };
        camera_and(rig, pass, raise, size, &bound);
        rig.read(&light, size, UNORDERED).into_iter().map(|v| warp::luma(unpack(v))).collect()
    };
    let off = run(&mut rig, &base, &base.raise);
    let alone = run(&mut rig, &camera, &camera.raise);
    let on = run(&mut rig, &both, both.raise_titled.as_ref().unwrap_or(&both.raise));
    // Rows through the middle; texels of the cylinder away from its outline.
    let w = size[0] as usize;
    let inner = |i: usize| scene.face[i] >= 0 && scene.smooth[i][0].abs() < 0.8;
    let (mut edges, mut faces) = (Vec::new(), Vec::new());
    for y in (60..120).step_by(10) {
        for x in 2..w - 3 {
            let i = y * w + x;
            if !(inner(i) && inner(i + 1)) {
                continue;
            }
            let close = &scene.face[i - 1..=i + 2];
            let wide = &scene.face[i - 2..=i + 3];
            if close.iter().any(|&f| f != close[0]) {
                edges.push(i);
            } else if wide.iter().all(|&f| f == wide[0]) {
                faces.push(i);
            }
        }
    }
    assert!(edges.len() >= 20 && faces.len() >= 200, "{} pairs at edges, {} within faces", edges.len(), faces.len());
    let most_step = |l: &[f32], pairs: &[usize]| pairs.iter().map(|&i| (l[i + 1] - l[i]).abs()).fold(0.0f32, f32::max);
    let worst = |l: &[f32], at: &dyn Fn(usize) -> [f32; 3], pairs: &[usize]| {
        pairs.iter().map(|&i| (l[i] - lit(m, at(i))).abs()).fold(0.0f32, f32::max)
    };
    let jumps = [most_step(&off, &edges), most_step(&alone, &edges), most_step(&on, &edges)];
    let within = [most_step(&off, &faces), most_step(&alone, &faces), most_step(&on, &faces)];
    let smooth = |i: usize| scene.smooth[i];
    let flat = |i: usize| scene.flat[i];
    let all: Vec<usize> = edges.iter().chain(&faces).copied().collect();
    let (alone_faces, on_smooth) = (worst(&alone, &flat, &faces), worst(&on, &smooth, &all));
    eprintln!(
        "largest step at the faces' edges: off {:.4}, camera {:.4}, camera and normals {:.4}; within a face: {:.4}, {:.4}, \
         {:.4}; camera against the faces' light {alone_faces:.4}; both against the smooth cylinder's {on_smooth:.4}",
        jumps[0], jumps[1], jumps[2], within[0], within[1], within[2]
    );
    // Off and with the camera alone: stepwise.
    for (name, k) in [("off", 0), ("the camera alone", 1)] {
        assert!(within[k] < 0.01, "{name}: flat across a face ({})", within[k]);
        assert!(jumps[k] > 0.05 && jumps[k] > 5.0 * within[k], "{name}: a jump at the edges ({})", jumps[k]);
    }
    // With the camera, the faces' own light (the guessed camera gets it wrong).
    assert!(alone_faces < 0.02, "the camera alone against the faces' light: {alone_faces}");
    assert!(worst(&off, &flat, &faces) > 0.05, "the guessed camera lights the faces as they are");
    // With both: smooth, and the smooth cylinder's light (not a blur of the faces').
    assert!(jumps[2] < 0.25 * jumps[0] && jumps[2] < 0.25 * jumps[1], "the jump at the edges: {:?}", jumps);
    assert!(on_smooth < 0.02, "against the smooth cylinder's light: {on_smooth}");
}

/// Where `raise` keeps the depth's direction with the title's normals on:
/// at a step in the depth (a box 2 m away before a wall 6 m away: the two
/// columns at its edge), where the title's lies more than 75 degrees from
/// it (80), and where the texel holds zeros. Elsewhere the title's (40
/// degrees from the depth's) is taken. The depth's, as `raise` with the
/// camera alone has it.
#[test]
fn warp_the_title_normals_fall_back_at_edges() {
    let Some(mut rig) = warp::Rig::new() else {
        return;
    };
    let size = [160u32, 90];
    let (near, tan_y) = (0.05f32, 0.3f32);
    let block = turned(-1.1, 0.4, -0.2);
    let tilted = |degrees: f32| {
        let (s, c) = degrees.to_radians().sin_cos();
        [s, 0.0, -c]
    };
    let (w, h) = (size[0] as usize, size[1] as usize);
    let mut depth = Vec::new();
    let mut normals = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let z = if x < w / 2 { 2.0f32 } else { 6.0 };
            depth.push((near / z).to_bits());
            normals.push(match y {
                0..20 => encode(to_world(&block, tilted(80.0))),
                20..30 => 0,
                _ => encode(to_world(&block, tilted(40.0))),
            });
        }
    }
    let buffer = bytes(&camera_words(&block, tan_y, size[0] as f32 / size[1] as f32, near));
    let pass = titled(BOTH, &rig);
    let titled_raise = pass.raise_titled.as_ref().expect("raise with the normals");
    let m = [0.35f32, 0.2, -0.3];
    let run = |rig: &mut warp::Rig, raise: &ID3D12PipelineState| -> Vec<f32> {
        even_light(&pass, m);
        let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, size, &depth, false, READ);
        let light = rig.texture(DXGI_FORMAT_R32_UINT, size, &vec![0; w * h], true, UNORDERED);
        let normals = rig.texture16(DXGI_FORMAT_R8G8_UNORM, size, &normals, true, UNORDERED);
        let (_held, view) = rig.cbv(3, &buffer);
        let bound = Bound {
            depth: rig.srv(1, &seen, DXGI_FORMAT_R32_FLOAT),
            light: rig.uav(0, &light, DXGI_FORMAT_R32_UINT),
            camera: Some(view),
            normals: Some(rig.uav(2, &normals, DXGI_FORMAT_R8G8_UNORM)),
        };
        camera_and(rig, &pass, raise, size, &bound);
        rig.read(&light, size, UNORDERED).into_iter().map(|v| warp::luma(unpack(v))).collect()
    };
    let depths = run(&mut rig, &pass.raise);
    let taken = run(&mut rig, titled_raise);
    // The steps as `facing` finds them: a neighbour more than 8 texels' widths away in depth.
    let z = |x: usize, y: usize| near / f32::from_bits(depth[y.min(h - 1) * w + x.min(w - 1)]);
    let step = |x: usize, y: usize| {
        let c = z(x, y);
        let around = [z(x.saturating_sub(1), y), z(x + 1, y), z(x, y.saturating_sub(1)), z(x, y + 1)];
        around.iter().map(|n| (n - c).abs()).fold(0.0f32, f32::max) > 16.0 * tan_y * c / size[1] as f32
    };
    let (mut kept, mut took) = (0, 0);
    for y in 0..h {
        let steps: Vec<usize> = (0..w).filter(|&x| step(x, y)).collect();
        assert_eq!(steps, [w / 2 - 1, w / 2], "row {y}: the box's edge");
        for x in 0..w {
            let i = y * w + x;
            let (want, got) = (depths[i], taken[i]);
            if y < 30 || step(x, y) {
                assert!((got - want).abs() < 1e-3, "({x}, {y}): the depth's direction, {got} against {want}");
                kept += 1;
            } else {
                // 40 degrees towards x: m.n is 0.455 against 0.3.
                assert!((got - lit(m, tilted(40.0))).abs() < 0.02, "({x}, {y}): the title's direction, {got}");
                assert!((got - want).abs() > 0.1, "({x}, {y}): not the depth's, {got} against {want}");
                took += 1;
            }
        }
    }
    eprintln!("{kept} texels kept the depth's direction, {took} took the title's");
}

/// `record` with the title's views: the camera pass first (taken, counted),
/// then `raise` with the normals when they are given; without the camera's
/// buffer, the guess pass (a counted fall back).
#[test]
fn warp_record_takes_the_titles_views() {
    let Some(mut rig) = warp::Rig::new() else {
        return;
    };
    let size = [160u32, 90];
    let (near, tan_y) = (0.05f32, 0.3f32);
    let block = turned(0.2, 0.3, 0.5);
    let (w, h) = (size[0] as usize, size[1] as usize);
    // A wall 4 m away; normals 40 degrees towards x.
    let depth = vec![(near / 4.0f32).to_bits(); w * h];
    let (s, c) = 40f32.to_radians().sin_cos();
    let normals = vec![encode(to_world(&block, [s, 0.0, -c])); w * h];
    let buffer = bytes(&camera_words(&block, tan_y, size[0] as f32 / size[1] as f32, near));
    let pass = titled(BOTH, &rig);
    // The cells' light: dark on the left, bright on the right.
    let cells: Vec<[f32; 4]> = (0..CELLS).map(|i| if i % 64 < 32 { [0.2, 0.2, 0.2, 1.0] } else { [2.0, 2.0, 2.0, 1.0] }).collect();
    warp::put_float4s(&pass.cells, 0, &cells);
    warp::put_float4s(&pass.cells, CELLS, &[[1.0, 1.0, 1.0, 1.0]]);
    warp::put_float4s(&pass.cells, CAMERA_SLOT, &[[0.0; 4]; CAMERA_SLOTS as usize]);
    let run = |rig: &mut warp::Rig, camera: bool, with_normals: bool| -> (Vec<u32>, Vec<[f32; 4]>) {
        let seen = rig.texture(DXGI_FORMAT_R32_FLOAT, size, &depth, false, READ);
        let light = rig.texture(DXGI_FORMAT_R32_UINT, size, &vec![0; w * h], true, UNORDERED);
        let texture = rig.texture16(DXGI_FORMAT_R8G8_UNORM, size, &normals, true, UNORDERED);
        let (_held, view) = rig.cbv(3, &buffer);
        let views = Views {
            image: rig.uav(0, &light, DXGI_FORMAT_R32_UINT),
            depth: rig.srv(1, &seen, DXGI_FORMAT_R32_FLOAT),
            size,
            slices: 1,
            depth_size: size,
            title: TitleViews {
                camera: camera.then_some(view),
                normals: with_normals.then(|| rig.uav(2, &texture, DXGI_FORMAT_R8G8_UNORM)),
            },
        };
        assert!(record(&rig.list, &pass, Role::Resolve, &words(size), &views, 0.0, false));
        let out = rig.read(&light, size, UNORDERED);
        (out, warp::float4s(&pass.cells, CAMERA_SLOT, CAMERA_SLOTS as usize))
    };
    let (with, slots) = run(&mut rig, true, true);
    assert_eq!((slots[0][2], [slots[4][0], slots[4][1]]), (1.0, [1.0, 0.0]), "taken: {slots:?}");
    assert!((slots[0][0] - near).abs() < 1e-6 && (slots[0][1] - tan_y).abs() < 1e-6, "{:?}", slots[0]);
    let (without, slots) = run(&mut rig, true, false);
    assert_eq!([slots[4][0], slots[4][1]], [2.0, 0.0]);
    let differ = with.iter().zip(&without).filter(|(a, b)| a != b).count();
    assert!(differ > w * h / 2, "raise took the normals: {differ} of {} texels differ", w * h);
    let (_, slots) = run(&mut rig, false, false);
    assert_eq!((slots[0], [slots[4][0], slots[4][1]]), ([0.1, 0.45, 0.0, 0.0], [2.0, 1.0]), "the guess pass");
    eprintln!("{differ} of {} texels differ with the normals", w * h);
}

/// With both switches unset every pass compiles to the same bytes as the
/// source without the title's blocks (the base's), for every set of defines
/// the passes are made with, the dither on or off, a span or none; with the
/// camera every pass differs (its root signature), and `raise` with the
/// normals differs from `raise` with the camera alone.
#[test]
fn off_the_passes_are_the_bases_with_the_title_unset() {
    let base = ["TITLE_CAMERA", "TITLE_NORMALS", "CAMERA_CHECK"].iter().fold(SOURCE.to_owned(), |s, b| without_block(&s, b));
    assert_ne!(base, SOURCE, "the title's blocks are in the source");
    for word in ["camera", "CAMERA", "TITLE", "title_normals", "octahedral", "b1", "u3"] {
        assert!(!base.contains(word), "{word:?} is left outside the title's blocks");
    }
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
            for (part, more, entry) in passes {
                let off = compile(&source(part, span, &format!("{more}{}", defines(Title::default())), dither), entry);
                let was = compile(&format!("#define {part}\n#define NORMAL_SPAN {span}\n{more}{d}{base}"), entry);
                assert!(off == was, "{part} {more:?} span {span} dither {dither}: off is not the base's bytes");
                let on = compile(&source(part, span, &format!("{more}{}", defines(CAMERA_ONLY)), dither), entry);
                assert!(on != off, "{part} {more:?} span {span} dither {dither}: the camera changes nothing");
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 40);
    let camera = compile(&source("RAISE", 0, &defines(CAMERA_ONLY), false), s!("raise"));
    let normals = compile(&source("RAISE", 0, &format!("{NORMALS_DEFINE}{}", defines(BOTH)), false), s!("raise"));
    assert!(camera != normals, "the normals change raise");
}

/// The passes build with the title's camera and normals beside every other
/// switch, and without them are as `make` has them.
#[test]
fn warp_the_title_passes_build() {
    let Some(rig) = warp::Rig::new() else {
        return;
    };
    let made = |switches: Switches| build(&rig.device, |b| rig.mapped(b), switches).expect("the passes");
    let off = made(Switches::default());
    assert!(off.camera.is_none() && off.raise_titled.is_none() && off.constants() == 12);
    // SAFETY: a live buffer.
    assert_eq!(unsafe { off.cells.GetDesc() }.Width, CELL_BYTES, "the base's cells");
    for title in [CAMERA_ONLY, BOTH] {
        for (span, bound, occluded, dither, clean) in [(0, false, false, false, false), (8, true, true, true, true)] {
            let pass = made(Switches { span, bound, occluded, dither, clean, title });
            assert!(pass.camera.is_some() && pass.constants() == 13, "{title:?}");
            assert_eq!(pass.raise_titled.is_some(), title.normals, "{title:?}");
            assert_eq!(pass.bound.is_some(), bound);
            // SAFETY: a live buffer.
            assert_eq!(unsafe { pass.cells.GetDesc() }.Width, cell_bytes(bound, true));
        }
    }
    // The normals alone are not taken.
    let alone = made(Switches { title: Title { camera: false, normals: true }, ..Default::default() });
    assert!(alone.camera.is_none() && alone.raise_titled.is_none());
}
