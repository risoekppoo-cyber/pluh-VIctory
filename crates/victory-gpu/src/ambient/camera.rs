//! `VICTORY_AMBIENT_FIND_CAMERA=1` (diagnostics builds): the camera in the
//! resolve's constants, found by its numbers alone.
//!
//! The stand-in makes its view-space points from depth with a guessed near
//! plane and field of view (0.1 and a `tan_y` of 0.45, [`super::after`]) and
//! has no rotation of the camera. To take the title's world-space normals it
//! needs the world-to-view rotation, and better the real projection. They
//! are looked for here without reading the title's program: a view matrix's
//! rotation is orthonormal, and a perspective projection has a pattern of
//! its own.
//!
//! At a dispatch of the resolve ([`super::Role::Resolve`]), once a second,
//! every constant buffer it binds (the views in its tables and its root
//! views) is read as its host copy is made: the title memory the copy is
//! filled from, at the submission, in the list's order of steps. Each is
//! scanned at every 16-byte offset for
//! - rotation blocks ([`rotations`]): three rows of a 4x4 (or of a 3x4),
//!   16 bytes apart, or of a 4x3, packed 12 bytes apart; rows (or columns)
//!   of unit length and orthogonal within 1e-3, the determinant +1 or -1;
//! - perspective projections ([`projections`]): a 4x4 in either order, with
//!   the zeros a perspective has, a 1 or -1 that makes w of view z, the near
//!   plane at depth 0 or (reversed) 1, and the two scales positive and in the
//!   ratio of the target's sides.
//!
//! Each buffer gets a line ([`line`]): where the blocks and projections are,
//! and the nine numbers of the first block that is not an identity or a swap
//! of axes, to three places (camera numbers, not the title's data).
//!
//! Off (unset, anything but `1`): nothing is read, logged or allocated.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::host::HostList;

fn parse(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// Whether the search is on.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var_os("VICTORY_AMBIENT_FIND_CAMERA").as_deref()))
}

/// How far a rotation block's rows may be from unit length, and from
/// orthogonal (their dot products).
const UNIT: f32 = 1e-3;
const ORTHOGONAL: f32 = 1e-3;
/// How far its determinant may be from +1 or -1 (rows orthonormal within
/// the two above keep it within some 3e-3).
const DETERMINANT: f32 = 1e-2;
/// A projection's zeros, and its 1 or -1.
const ZERO: f32 = 1e-4;
const ONE: f32 = 1e-3;
/// How far the ratio of its scales may be from the target's sides', as a
/// share of that.
const ASPECT: f32 = 0.02;
/// The most its off-centre terms may be: a temporal jitter is a pixel or
/// so, some 2/1440 of the picture.
const JITTER: f32 = 0.1;
/// The vertical scale it may have (`tan_y` from 0.05 to 20: fields of view
/// of 6 to 177 degrees).
const SCALE: std::ops::RangeInclusive<f32> = 0.05..=20.0;
/// The ratio of the scales allowed when the target is not known.
const ANY_ASPECT: std::ops::RangeInclusive<f32> = 0.25..=4.0;
/// The most entries of each kind on a line.
const LISTED: usize = 8;
/// What is read of a root view: as its host binding, 64 KiB at most, cut at
/// its buffer's end (`crate::draw`'s `root_view`).
pub(crate) const ROOT_BYTES: u64 = 1 << 16;

/// How a rotation block's three rows lie.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Layout {
    /// Rows of a 4x4 or a 3x4: four floats each, 16 bytes apart.
    Rows4,
    /// Rows of a 4x3: three floats each, packed 12 bytes apart.
    Rows3,
}

impl Layout {
    fn stride(self) -> usize {
        match self {
            Layout::Rows4 => 4,
            Layout::Rows3 => 3,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Layout::Rows4 => "4x4",
            Layout::Rows3 => "4x3",
        }
    }
}

/// A rotation block found in a buffer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Rotation {
    /// Bytes into the buffer.
    pub(crate) offset: usize,
    pub(crate) layout: Layout,
    /// The determinant's: -1 for a mirrored basis.
    pub(crate) sign: i8,
    /// Its rows as they lie.
    pub(crate) rows: [[f32; 3]; 3],
}

impl Rotation {
    /// Every number 0, 1 or -1: an identity or a swap of axes, which
    /// buffers hold for much else than a camera.
    pub(crate) fn axis(&self) -> bool {
        self.rows.iter().flatten().all(|v| v.abs() <= UNIT || (v.abs() - 1.0).abs() <= UNIT)
    }
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn transposed(m: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| m[c][r]))
}

/// Rows of unit length and orthogonal, within [`UNIT`] and [`ORTHOGONAL`].
fn orthonormal(m: &[[f32; 3]; 3]) -> bool {
    m.iter().all(|&r| (dot(r, r).sqrt() - 1.0).abs() <= UNIT)
        && [(0, 1), (0, 2), (1, 2)].iter().all(|&(i, j)| dot(m[i], m[j]).abs() <= ORTHOGONAL)
}

fn determinant(m: &[[f32; 3]; 3]) -> f32 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// The sign of `m`'s determinant if it is a rotation (or a mirrored one):
/// its rows, or its columns, orthonormal.
pub(crate) fn rotation_sign(m: &[[f32; 3]; 3]) -> Option<i8> {
    if !m.iter().flatten().all(|v| v.is_finite()) || !(orthonormal(m) || orthonormal(&transposed(m))) {
        return None;
    }
    let d = determinant(m);
    ((d.abs() - 1.0).abs() <= DETERMINANT).then_some(if d > 0.0 { 1 } else { -1 })
}

/// The rotation blocks in `words` (a buffer's floats), at every 16-byte
/// offset, in both layouts: by offset, a 4x4's before a 4x3's.
pub(crate) fn rotations(words: &[f32]) -> Vec<Rotation> {
    let mut found = Vec::new();
    for start in (0..words.len()).step_by(4) {
        for layout in [Layout::Rows4, Layout::Rows3] {
            let s = layout.stride();
            let Some(block) = words.get(start..start + 2 * s + 3) else {
                continue;
            };
            let rows: [[f32; 3]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| block[r * s + c]));
            if let Some(sign) = rotation_sign(&rows) {
                found.push(Rotation { offset: start * 4, layout, sign, rows });
            }
        }
    }
    found
}

/// The order a projection takes points in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Order {
    /// As rows, `p * P`: w is the third row's last number times view z.
    Rows,
    /// As columns, `P * p`: the transpose.
    Columns,
}

/// A perspective projection found in a buffer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Projection {
    /// Bytes into the buffer.
    pub(crate) offset: usize,
    pub(crate) order: Order,
    /// w is `w` times view z: 1 for a view that looks down +z, -1 down -z.
    pub(crate) w: i8,
    /// Depth 1 at the near plane and 0 far (else 0 near and 1 far).
    pub(crate) reversed: bool,
    /// 1 / P[1][1]: the tangent of half the vertical field of view.
    pub(crate) tan_y: f32,
    /// The near plane's distance.
    pub(crate) near: f32,
    /// P[1][1] / P[0][0]: the width over the height.
    pub(crate) aspect: f32,
}

/// The perspective projections in `words`, at every 16-byte offset, in
/// either order (rows first); `aspect`: the target's width over its height
/// (`None`: not known, any ratio from 1/4 to 4).
pub(crate) fn projections(words: &[f32], aspect: Option<f32>) -> Vec<Projection> {
    let mut found = Vec::new();
    for start in (0..words.len()).step_by(4) {
        let Some(m) = words.get(start..start + 16) else {
            break;
        };
        if let Some(p) = perspective(m, Order::Rows, aspect).or_else(|| perspective(m, Order::Columns, aspect)) {
            found.push(Projection { offset: start * 4, ..p });
        }
    }
    found
}

/// `m` (16 floats as they lie) as a perspective projection that takes
/// points in `order` (its offset left 0).
fn perspective(m: &[f32], order: Order, aspect: Option<f32>) -> Option<Projection> {
    /// Where a perspective has zeros, in rows' order: all but the two
    /// scales, the off-centre terms (2, 0) and (2, 1), and the depth's (2, 2)
    /// and (3, 2) and w's (2, 3).
    const ZEROS: [(usize, usize); 9] = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3), (3, 0), (3, 1), (3, 3)];
    if m.len() != 16 || !m.iter().all(|v| v.is_finite()) {
        return None;
    }
    // P[r][c] in rows' order.
    let p = |r: usize, c: usize| match order {
        Order::Rows => m[r * 4 + c],
        Order::Columns => m[c * 4 + r],
    };
    if ZEROS.iter().any(|&(r, c)| p(r, c).abs() > ZERO) || p(2, 0).abs() > JITTER || p(2, 1).abs() > JITTER {
        return None;
    }
    // What w takes of view z.
    let one = p(2, 3);
    if (one.abs() - 1.0).abs() > ONE {
        return None;
    }
    let (sx, sy) = (p(0, 0), p(1, 1));
    if sx <= 0.0 || !SCALE.contains(&sy) {
        return None;
    }
    let ratio = sy / sx;
    let fits = match aspect {
        Some(aspect) => (ratio / aspect - 1.0).abs() <= ASPECT,
        None => ANY_ASPECT.contains(&ratio),
    };
    if !fits {
        return None;
    }
    // Depth is (a z + b) / (w z): with b < 0 the near plane is at 0 and a
    // has w's sign; with b > 0 it is at 1 and a has the other sign, or is 0
    // (the far plane at infinity).
    let (a, b) = (p(2, 2), p(3, 2));
    let w: i8 = if one > 0.0 { 1 } else { -1 };
    let along = a * f32::from(w);
    let (reversed, near) = if b < -ZERO && along > 0.0 {
        (false, -b / along)
    } else if b > ZERO && along <= ZERO {
        (true, b / (1.0 + a.abs()))
    } else {
        return None;
    };
    (near.is_finite() && near > 0.0).then_some(Projection {
        offset: 0,
        order,
        w,
        reversed,
        tan_y: 1.0 / sy,
        near,
        aspect: ratio,
    })
}

/// A buffer's bytes as floats (a last partial word left out).
pub(crate) fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

/// `v` to three places, with no "-0.000" for a number just under zero.
fn three(v: f32) -> String {
    let v = (v * 1000.0).round() / 1000.0;
    format!("{:.3}", if v == 0.0 { 0.0 } else { v })
}

/// A buffer's line: its place (`label`) and size (`got` of its `len` bytes
/// read), then what was found in it: the rotation blocks (`rot`: offset in
/// bytes, layout, the determinant's sign), those that are an identity or a
/// swap of axes on their own (`axis`, so that a buffer of identities does
/// not push a camera off the line), the projections (`proj`: offset, order,
/// w's sign of view z, reversed or standard depth, `tan_y`, near plane,
/// width over height), and the nine numbers of the first `rot` block (else
/// of the first `axis` one), as its rows lie.
pub(crate) fn line(label: &str, len: usize, got: usize, rotations: &[Rotation], projections: &[Projection]) -> String {
    use std::fmt::Write;
    let more = |n: usize| if n > LISTED { format!(", +{} more", n - LISTED) } else { String::new() };
    let sign = |s: i8| if s > 0 { "+" } else { "-" };
    let mut parts = Vec::new();
    for (name, axis) in [("rot", false), ("axis", true)] {
        let of: Vec<&Rotation> = rotations.iter().filter(|r| r.axis() == axis).collect();
        if of.is_empty() {
            continue;
        }
        let listed: Vec<String> =
            of.iter().take(LISTED).map(|r| format!("{} {} {}", r.offset, r.layout.name(), sign(r.sign))).collect();
        parts.push(format!("{name} {}{}", listed.join(", "), more(of.len())));
    }
    if !projections.is_empty() {
        let listed: Vec<String> = projections
            .iter()
            .take(LISTED)
            .map(|p| {
                format!(
                    "{} {} w{}z {} tan_y {} near {} aspect {}",
                    p.offset,
                    match p.order {
                        Order::Rows => "rows",
                        Order::Columns => "cols",
                    },
                    sign(p.w),
                    if p.reversed { "rev" } else { "std" },
                    three(p.tan_y),
                    three(p.near),
                    three(p.aspect)
                )
            })
            .collect();
        parts.push(format!("proj {}{}", listed.join(", "), more(projections.len())));
    }
    if let Some(r) = rotations.iter().find(|r| !r.axis()).or(rotations.first()) {
        let rows = r.rows.map(|row| row.map(three).join(" "));
        parts.push(format!("at {}: {}", r.offset, rows.join(" / ")));
    }
    if parts.is_empty() {
        parts.push("nothing".to_owned());
    }
    let mut text = format!("{label} {len} B");
    if got < len {
        let _ = write!(text, " ({got} read)");
    }
    let _ = write!(text, ": {}", parts.join("; "));
    text
}

/// Whether a second has gone since this last said yes (at `last`).
fn due_at(last: &mut Option<Instant>, now: Instant) -> bool {
    if last.is_some_and(|then| now.saturating_duration_since(then) < Duration::from_secs(1)) {
        return false;
    }
    *last = Some(now);
    true
}

/// Whether a second has gone since the buffers were last read: once a
/// second, the next dispatch of the resolve has them read.
pub(crate) fn due() -> bool {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    due_at(&mut LAST.lock().unwrap_or_else(|e| e.into_inner()), Instant::now())
}

/// A constant buffer a dispatch binds: its place (`s<slot>+<dwords>` in a
/// table, `root<slot>`), its title address and the bytes its host copy
/// holds.
pub(crate) struct Bound {
    pub(crate) label: String,
    pub(crate) address: u64,
    pub(crate) len: usize,
}

/// One dispatch's lines, made at the submission.
struct Lines {
    lines: Mutex<Vec<Option<String>>>,
    /// Said: a list submitted again reads and says nothing more.
    said: AtomicBool,
}

/// Has `buffers` (of a dispatch of `program` in `frame`, whose target is
/// `target` pixels) read and scanned at the submission of `list`, each
/// where it stands in the list's steps (where the fill of its host copy
/// reads the same bytes), and a line said for each after them.
pub(crate) fn at_submission(list: &HostList, frame: u64, program: &str, target: Option<[u32; 2]>, buffers: Vec<Bound>) {
    let aspect = target.filter(|&[w, h]| w > 0 && h > 0).map(|[w, h]| w as f32 / h as f32);
    let count = buffers.len();
    let lines = Arc::new(Lines { lines: Mutex::new(vec![None; count]), said: AtomicBool::new(false) });
    for (i, bound) in buffers.into_iter().enumerate() {
        let lines = lines.clone();
        list.defer_host_read(bound.address as usize, bound.len, move || {
            if lines.said.load(Ordering::Relaxed) {
                return;
            }
            let mut bytes = vec![0u8; bound.len];
            let got = crate::host::read_there(bound.address as *const u8, &mut bytes);
            let words = floats(&bytes);
            let text = line(&bound.label, bound.len, got, &rotations(&words), &projections(&words, aspect));
            if let Some(at) = lines.lines.lock().unwrap_or_else(|e| e.into_inner()).get_mut(i) {
                *at = Some(text);
            }
        });
    }
    let program = program.to_owned();
    let target = target.map_or_else(|| "?".to_owned(), |[w, h]| format!("{w}x{h}"));
    list.defer_host(move || {
        if lines.said.swap(true, Ordering::Relaxed) {
            return;
        }
        tracing::info!(frame, program = %program, target = %target, buffers = count, "find camera: the resolve's constant buffers");
        for text in lines.lines.lock().unwrap_or_else(|e| e.into_inner()).iter().flatten() {
            tracing::info!(frame, "find camera {text}");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The next of a sequence of numbers (xorshift), the same every run.
    fn next(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    /// `n` floats from -1 to 1.
    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed;
        (0..n).map(|_| (next(&mut x) >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect()
    }

    /// A rotation with no symmetry: `yaw` about z, then `pitch` about x and
    /// `roll` about y (radians).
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

    #[test]
    fn the_switch() {
        assert!(!parse(None));
        assert!(!parse(Some("".as_ref())));
        assert!(!parse(Some("0".as_ref())));
        assert!(!parse(Some("yes".as_ref())));
        assert!(parse(Some("1".as_ref())));
    }

    #[test]
    fn a_rotation_is_found_where_it_lies_in_both_layouts() {
        let r = turned(0.6, -0.25, 0.1);
        let mirrored = [r[0], r[1], r[2].map(|v| -v)];
        let moved = [3.0, -2.0, 7.5];
        let mut words = noise(128, 7);
        // A 4x4 at byte 48, the translation in its last row.
        for (i, row) in r.iter().enumerate() {
            words[12 + 4 * i..15 + 4 * i].copy_from_slice(row);
            words[15 + 4 * i] = 0.0;
        }
        words[24..28].copy_from_slice(&[moved[0], moved[1], moved[2], 1.0]);
        // A 4x3 at byte 160: four rows of three, packed.
        for (i, row) in r.iter().enumerate() {
            words[40 + 3 * i..43 + 3 * i].copy_from_slice(row);
        }
        words[49..52].copy_from_slice(&moved);
        // A mirrored basis at byte 320, as a 3x4 (the translation in its last column).
        for (i, row) in mirrored.iter().enumerate() {
            words[80 + 4 * i..83 + 4 * i].copy_from_slice(row);
            words[83 + 4 * i] = moved[i];
        }
        let found = rotations(&words);
        let at: Vec<(usize, Layout, i8)> = found.iter().map(|f| (f.offset, f.layout, f.sign)).collect();
        assert_eq!(at, [(48, Layout::Rows4, 1), (160, Layout::Rows3, 1), (320, Layout::Rows4, -1)]);
        assert_eq!((found[0].rows, found[1].rows, found[2].rows), (r, r, mirrored));
        assert!(found.iter().all(|f| !f.axis()));
        // The same as bytes.
        let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(rotations(&floats(&bytes)), found);
    }

    #[test]
    fn a_near_rotation_is_not_found() {
        let r = turned(0.6, -0.25, 0.1);
        assert_eq!(rotation_sign(&r), Some(1));
        assert_eq!(rotation_sign(&[r[0].map(|v| v * 1.0005), r[1], r[2]]), Some(1), "within 1e-3");
        let long = [r[0].map(|v| v * 1.01), r[1], r[2]];
        assert_eq!(rotation_sign(&long), None, "a row 1.01 long");
        // Rows of unit length, one some 0.01 off orthogonal to another.
        let bent: [f32; 3] = std::array::from_fn(|c| r[2][c] + 0.01 * r[1][c]);
        let length = bent.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert_eq!(rotation_sign(&[r[0], r[1], bent.map(|v| v / length)]), None, "rows 0.01 off orthogonal");
        let mut words = noise(64, 11);
        for (i, row) in long.iter().enumerate() {
            words[16 + 4 * i..19 + 4 * i].copy_from_slice(row);
            words[19 + 4 * i] = 0.0;
        }
        assert_eq!(rotations(&words), []);
    }

    /// A projection in rows' order that looks down +z, with reversed depth
    /// and the far plane at infinity, and a jitter.
    #[rustfmt::skip]
    fn reversed_infinite(tan_y: f32, aspect: f32, near: f32, jitter: [f32; 2]) -> [f32; 16] {
        let sy = 1.0 / tan_y;
        let sx = sy / aspect;
        [
            sx, 0.0, 0.0, 0.0,
            0.0, sy, 0.0, 0.0,
            jitter[0], jitter[1], 0.0, 1.0,
            0.0, 0.0, near, 0.0,
        ]
    }

    /// A projection in rows' order that looks down -z, depth 0 near and 1 far.
    #[rustfmt::skip]
    fn standard_down_minus_z(tan_y: f32, aspect: f32, near: f32, far: f32) -> [f32; 16] {
        let sy = 1.0 / tan_y;
        let sx = sy / aspect;
        let a = far / (near - far);
        let b = near * far / (near - far);
        [
            sx, 0.0, 0.0, 0.0,
            0.0, sy, 0.0, 0.0,
            0.0, 0.0, a, -1.0,
            0.0, 0.0, b, 0.0,
        ]
    }

    /// A 4x4's transpose: the same projection for points as columns.
    fn in_columns(m: &[f32; 16]) -> [f32; 16] {
        std::array::from_fn(|i| m[(i % 4) * 4 + i / 4])
    }

    #[test]
    fn a_perspective_is_found_with_its_tan_y() {
        let aspect = 2560.0 / 1440.0;
        let mut words = noise(128, 13);
        words[16..32].copy_from_slice(&reversed_infinite(0.45, aspect, 0.15, [0.0004, -0.0003]));
        words[64..80].copy_from_slice(&in_columns(&standard_down_minus_z(0.6, aspect, 0.1, 1000.0)));
        let found = projections(&words, Some(aspect));
        assert_eq!(found.len(), 2, "{found:?}");
        let [a, b] = [found[0], found[1]];
        assert_eq!((a.offset, a.order, a.w, a.reversed), (64, Order::Rows, 1, true));
        assert!((a.tan_y - 0.45).abs() < 1e-5, "{a:?}");
        assert!((a.near - 0.15).abs() < 1e-5, "{a:?}");
        assert!((a.aspect - aspect).abs() < 1e-4, "{a:?}");
        assert_eq!((b.offset, b.order, b.w, b.reversed), (256, Order::Columns, -1, false));
        assert!((b.tan_y - 0.6).abs() < 1e-5, "{b:?}");
        assert!((b.near - 0.1).abs() < 1e-4, "{b:?}");
        // Not for a target of other sides.
        assert_eq!(projections(&words, Some(4.0 / 3.0)), []);
        // Nor an identity, an orthographic projection or the first one's inverse.
        let mut identity = [0.0f32; 16];
        for i in 0..4 {
            identity[i * 5] = 1.0;
        }
        #[rustfmt::skip]
        let orthographic = [
            0.01, 0.0, 0.0, 0.0,
            0.0, 0.0178, 0.0, 0.0,
            0.0, 0.0, 0.001, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let sy = 1.0 / 0.45;
        #[rustfmt::skip]
        let inverse = [
            aspect / sy, 0.0, 0.0, 0.0,
            0.0, 1.0 / sy, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0 / 0.15,
            0.0, 0.0, 1.0, 0.0,
        ];
        for m in [identity, orthographic, inverse] {
            assert_eq!(projections(&m, Some(aspect)), [], "{m:?}");
        }
    }

    #[test]
    fn random_floats_find_nothing() {
        let aspect = 2560.0 / 1440.0;
        let uniform = noise(16384, 17);
        let mut x = 23u64;
        let bits: Vec<f32> = (0..16384).map(|_| f32::from_bits((next(&mut x) >> 32) as u32)).collect();
        for words in [&uniform, &bits, &vec![0.0; 4096]] {
            assert_eq!(rotations(words), []);
            assert_eq!(projections(words, Some(aspect)), []);
            assert_eq!(projections(words, None), []);
        }
    }

    #[test]
    fn floats_as_they_lie() {
        let bytes: Vec<u8> = [1.0f32, -0.5, 2.25].iter().flat_map(|v| v.to_le_bytes()).chain([1, 2]).collect();
        assert_eq!(floats(&bytes), [1.0, -0.5, 2.25]);
    }

    #[test]
    fn a_buffers_line() {
        let (s, c) = (0.5, 0.866_025_4);
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let rotations = [
            Rotation { offset: 0, layout: Layout::Rows4, sign: 1, rows: identity },
            Rotation { offset: 64, layout: Layout::Rows3, sign: -1, rows: [[c, -s, -0.0001], [s, c, 0.0], [0.0, 0.0, -1.0]] },
        ];
        let projections = [Projection {
            offset: 128,
            order: Order::Rows,
            w: 1,
            reversed: true,
            tan_y: 0.45,
            near: 0.15,
            aspect: 2560.0 / 1440.0,
        }];
        assert!(rotations[0].axis() && !rotations[1].axis());
        // The numbers are the first block's that is not an identity or a swap of axes.
        assert_eq!(
            line("s1+8", 512, 512, &rotations, &projections),
            "s1+8 512 B: rot 64 4x3 -; axis 0 4x4 +; proj 128 rows w+z rev tan_y 0.450 near 0.150 aspect 1.778; \
             at 64: 0.866 -0.500 0.000 / 0.500 0.866 0.000 / 0.000 0.000 -1.000"
        );
        let down = Projection { order: Order::Columns, w: -1, reversed: false, ..projections[0] };
        assert_eq!(
            line("root2", 4096, 1024, &[], &[down]),
            "root2 4096 B (1024 read): proj 128 cols w-z std tan_y 0.450 near 0.150 aspect 1.778"
        );
        assert_eq!(line("s0+12", 256, 256, &[], &[]), "s0+12 256 B: nothing");
        // Only identities: their numbers all the same.
        assert_eq!(
            line("s0+4", 64, 64, &rotations[..1], &[]),
            "s0+4 64 B: axis 0 4x4 +; at 0: 1.000 0.000 0.000 / 0.000 1.000 0.000 / 0.000 0.000 1.000"
        );
        // At most eight of a kind, so that identities ahead of a camera do
        // not push it off the line.
        let mut many: Vec<Rotation> = (0..11).map(|i| Rotation { offset: 64 * i, ..rotations[0] }).collect();
        many.push(Rotation { offset: 1024, ..rotations[1] });
        let text = line("s1+0", 2048, 2048, &many, &[]);
        assert!(text.starts_with("s1+0 2048 B: rot 1024 4x3 -; axis 0 4x4 +, 64 4x4 +,"), "{text}");
        assert!(text.contains(", 448 4x4 +, +3 more; at 1024: 0.866 -0.500 0.000 /"), "{text}");
    }

    #[test]
    fn once_a_second() {
        let start = Instant::now();
        let mut last = None;
        assert!(due_at(&mut last, start));
        assert!(!due_at(&mut last, start + Duration::from_millis(400)));
        assert!(!due_at(&mut last, start + Duration::from_millis(999)));
        assert!(due_at(&mut last, start + Duration::from_millis(1000)));
        assert!(!due_at(&mut last, start + Duration::from_millis(1500)));
        assert!(due_at(&mut last, start + Duration::from_millis(2100)));
    }
}
