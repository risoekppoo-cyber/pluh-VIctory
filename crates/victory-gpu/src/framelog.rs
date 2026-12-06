//! `VICTORY_FRAME_LOG=<file>` (default off): one JSON line per presented
//! frame, so a flickering or late frame can be matched with what the runtime
//! did in it. Each line holds the frame's number and time, how long since the
//! last one, the frame waits, every cache epoch (textures, targets, host
//! copies) and how far it moved, the descriptor and table-memo work (hits,
//! misses, remade views, wipes), events counted at their source ([`E`]), the
//! upscaler's inputs when they change and, in the diagnostics build, every
//! copy/refresh/upload counter that moved. Counters are the frame's own (the
//! change since the last line); zero ones are left out. Lines are written by
//! the thread that presents, each flushed at once.
//!
//! What the picture and the passes did, for lighting and texture glitches
//! (each off by default, and only with `VICTORY_FRAME_LOG`):
//! - `VICTORY_FRAME_LOG_PICTURE=1` (diagnostics builds): every presented
//!   frame is read back small ([`crate::popwatch`]) and gets a line of its own,
//!   `{"picture":<frame>,...}`: its mean brightness, the brightness of an 8x6
//!   grid of the screen, how far each moved since the frame before, the
//!   cells whose brightness pulsed for one frame (the frames either side
//!   agree), and the blips, steps and lone blocks found around it.
//! - `VICTORY_FRAME_LOG_DRAWS=1`: a line per title frame (the frame begun when
//!   the draws were made), `{"draws_of":<title frame>,...}`: the draws and
//!   dispatches that ran and those dropped (and why), per main shader, and
//!   every shader whose count moved from the title frame before (a lighting
//!   pass that ran one frame and not the next). A frame's line has `begun`,
//!   the title frame begun when it was presented.
//! - `VICTORY_FRAME_LOG_SHADERS=<hash>[,<hash>..]` (diagnostics builds): every
//!   draw or dispatch of those shaders (pixel or compute hash, as logged)
//!   is set beside the same shader's same draw of the frame before: what it
//!   reads (each view: the texture or buffer, constants' hash), its targets
//!   and its outcome; a line `{"watch":<hash>,...}` names what changed.

use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The file lines go to; `None`: off. Read once.
fn path() -> Option<&'static std::path::Path> {
    static PATH: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        std::env::var_os("VICTORY_FRAME_LOG")
            .filter(|v| !v.is_empty() && v != "0")
            .map(std::path::PathBuf::from)
    })
    .as_deref()
}

/// Whether the frame log is on.
#[inline]
pub(crate) fn on() -> bool {
    path().is_some()
}

/// The folder the frame log is in (`VICTORY_OPS_ASYNC_CAPTURE` writes there
/// without a `VICTORY_CAPTURE` folder).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn folder() -> Option<std::path::PathBuf> {
    let parent = path()?.parent()?;
    Some(if parent.as_os_str().is_empty() { std::path::PathBuf::from(".") } else { parent.to_path_buf() })
}

/// Events counted where they happen, reported per frame.
#[derive(Clone, Copy)]
pub(crate) enum E {
    /// A frame wait found its tick already passed (the frame was late).
    LateWait,
    /// (`VICTORY_PACE_STEADY`) The ticks started again after a late frame.
    PaceRestart,
    /// Microseconds the title's frame waits slept.
    WaitUs,
    /// Frame waits.
    Waits,
    /// A kept list view found another host copy covering it (`VICTORY_LIST_VIEWS_COPIES`).
    KeptCopyMoved,
    /// A kept list view made again in place (`VICTORY_LIST_VIEWS_KEEP`).
    KeptRemade,
    /// List views wiped whole.
    ListViewsWiped,
    /// List-view lookups that hit and that missed.
    ListViewHits,
    ListViewMisses,
    /// Upscaler evaluations, and those that failed.
    Upscales,
    UpscaleFailures,
    /// Upscaler history resets the title asked for.
    UpscaleResets,
}

const EVENTS: usize = E::UpscaleResets as usize + 1;
const EVENT_NAMES: [&str; EVENTS] = [
    "late_waits",
    "pace_restarts",
    "wait_us",
    "waits",
    "kept_copy_moved",
    "kept_remade",
    "list_views_wiped",
    "list_view_hits",
    "list_view_misses",
    "upscales",
    "upscale_failures",
    "upscale_resets",
];

static COUNTS: [AtomicU64; EVENTS] = [const { AtomicU64::new(0) }; EVENTS];

/// Counts `n` of `e` for this frame's line (nothing when the log is off).
#[inline]
pub(crate) fn ev(e: E, n: u64) {
    if on() {
        COUNTS[e as usize].fetch_add(n, Relaxed);
    }
}

/// The upscaler's inputs as last set, and whether they changed since the last line.
static UPSCALE: Mutex<(String, bool)> = Mutex::new((String::new(), false));

/// The upscaler's inputs this frame (render and output size, mode, jitter,
/// motion scale, reset...), logged on the next line when they differ from
/// the last ones. `text` is only made when the log is on.
pub(crate) fn upscale(text: impl FnOnce() -> String) {
    if !on() {
        return;
    }
    let text = text();
    let mut u = UPSCALE.lock().unwrap_or_else(|e| e.into_inner());
    if u.0 != text {
        u.0 = text;
        u.1 = true;
    }
}

/// A switch read once: `name` set to `1`.
fn switch(cell: &'static std::sync::OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| std::env::var_os(name).is_some_and(|v| v == "1"))
}

/// `VICTORY_FRAME_LOG_PICTURE=1`: a line per presented picture (with the log on).
#[cfg(feature = "diagnostics")]
pub(crate) fn picture_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on() && switch(&ON, "VICTORY_FRAME_LOG_PICTURE")
}

/// `VICTORY_FRAME_LOG_SHADERS`: the shaders whose draws are compared frame
/// to frame.
fn watched() -> &'static [String] {
    static WATCHED: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    WATCHED.get_or_init(|| {
        std::env::var("VICTORY_FRAME_LOG_SHADERS")
            .map(|v| {
                v.split(',')
                    .map(|h| h.trim().to_ascii_lowercase())
                    .filter(|h| !h.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// Whether draws are counted (`VICTORY_FRAME_LOG_DRAWS=1` or watched shaders).
pub(crate) fn draws_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    on() && (switch(&ON, "VICTORY_FRAME_LOG_DRAWS") || !watched().is_empty())
}

/// Whether `shader`'s draws are compared frame to frame.
pub(crate) fn is_watched(shader: &str) -> bool {
    on() && watched().iter().any(|w| w == shader)
}

/// Draws as counted since the last line.
#[derive(Default)]
struct Draws {
    /// Per title frame (the frame begun, [`crate::frame::current`], when the
    /// draw was made): per main shader, draws that ran and that were dropped,
    /// and why draws were dropped.
    by_frame: std::collections::BTreeMap<u64, Counts>,
    /// The last title frame's counts written.
    last: std::collections::BTreeMap<String, (u32, u32)>,
    /// Per watched shader: its draws so far this frame.
    nth: std::collections::HashMap<String, u32>,
    /// Per watched shader's draw: what it was last frame.
    seen: std::collections::HashMap<(String, u32), Vec<String>>,
    /// Lines of watched draws that changed, for after the frame's line.
    lines: Vec<String>,
}

#[derive(Default)]
struct Counts {
    shaders: std::collections::BTreeMap<String, (u32, u32)>,
    reasons: std::collections::BTreeMap<String, u32>,
}

static DRAWS: Mutex<Option<Draws>> = Mutex::new(None);

/// Most watch lines a frame.
const WATCH_LINES: usize = 64;

/// A draw or dispatch, `status` "executed", "dropped" or "refused"
/// (`reason`: why), of a pipeline with `shader` as its main shader. For a
/// watched shader, `what` (the draw's reads and targets, made only then) is
/// compared with the same draw of the frame before.
pub(crate) fn drew(
    op: &str,
    shader: Option<&str>,
    status: &str,
    reason: Option<&str>,
    what: impl FnOnce() -> Vec<String>,
) {
    if !draws_on() {
        return;
    }
    let shader = shader.unwrap_or("none");
    let mut d = DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    let d = d.get_or_insert_with(Default::default);
    let ran = status == "executed";
    let bucket = d.by_frame.entry(crate::frame::current()).or_default();
    let c = bucket.shaders.entry(shader.to_owned()).or_default();
    if ran {
        c.0 += 1;
    } else {
        c.1 += 1;
        *bucket
            .reasons
            .entry(format!("{op} {}", reason.unwrap_or(status)))
            .or_default() += 1;
    }
    if !is_watched(shader) {
        return;
    }
    let nth = d.nth.entry(shader.to_owned()).or_default();
    let n = *nth;
    *nth += 1;
    let mut now = what();
    now.insert(
        0,
        format!(
            "{op} {status}{}",
            reason.map_or(String::new(), |r| format!(" ({r})"))
        ),
    );
    let key = (shader.to_owned(), n);
    let before = d.seen.get(&key);
    if before == Some(&now) || d.lines.len() >= WATCH_LINES {
        d.seen.insert(key, now);
        return;
    }
    let mut line = Line(format!("{{\"watch\":\"{shader}\""));
    line.num("nth", n);
    match before {
        None => line.list("new", &now),
        Some(before) => {
            let changed: Vec<String> = (0..before.len().max(now.len()))
                .filter(|&i| before.get(i) != now.get(i))
                .map(|i| {
                    format!(
                        "{} -> {}",
                        before.get(i).map_or("-", String::as_str),
                        now.get(i).map_or("-", String::as_str)
                    )
                })
                .collect();
            line.list("changed", &changed);
        }
    }
    d.lines.push(line.0);
    d.seen.insert(key, now);
}

/// The lines to follow frame `frame`'s: the watch lines, and one per title
/// frame whose draws are all made (two frames before the one begun now),
/// `{"draws_of":<title frame>,...}`: draws that ran and were dropped, the
/// dropped ones by shader and reason, and every shader that ran a different
/// number of times than in the title frame before.
fn draws_lines(frame: u64) -> Vec<String> {
    let mut d = DRAWS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(d) = d.as_mut() else {
        return Vec::new();
    };
    let mut out: Vec<String> = std::mem::take(&mut d.lines)
        .into_iter()
        .map(|mut l| {
            use std::fmt::Write as _;
            let _ = write!(l, ",\"frame\":{frame}}}");
            l
        })
        .collect();
    d.nth.clear();
    let done = crate::frame::current().saturating_sub(1);
    while let Some(entry) = d.by_frame.first_entry() {
        if *entry.key() >= done {
            break;
        }
        let (of, now) = entry.remove_entry();
        let mut line = Line(format!("{{\"draws_of\":{of}"));
        let (ran, dropped) = now
            .shaders
            .values()
            .fold((0, 0), |(r, x), c| (r + c.0, x + c.1));
        line.num("draws", ran);
        if dropped != 0 {
            line.num("draws_dropped", dropped);
            let by: Vec<String> = now
                .shaders
                .iter()
                .filter(|(_, c)| c.1 != 0)
                .map(|(s, c)| format!("{s} {}", c.1))
                .collect();
            line.list("dropped_by", &by);
            let why: Vec<String> = now
                .reasons
                .into_iter()
                .map(|(r, n)| format!("{r} {n}"))
                .collect();
            line.list("drop_reasons", &why);
        }
        let mut moved = Vec::new();
        for s in now
            .shaders
            .keys()
            .chain(d.last.keys().filter(|s| !now.shaders.contains_key(*s)))
        {
            let (a, b) = (
                d.last.get(s).map_or(0, |c| c.0),
                now.shaders.get(s).map_or(0, |c| c.0),
            );
            if a != b {
                moved.push(format!("{s} {a}->{b}"));
            }
        }
        if !moved.is_empty() {
            line.num("shaders_moved", moved.len());
            line.list("draws_moved", &moved);
        }
        line.0.push('}');
        out.push(line.0);
        d.last = now.shaders;
    }
    out
}

/// A picture read back (`VICTORY_FRAME_LOG_PICTURE`), from the thread that
/// looks at them.
#[cfg(feature = "diagnostics")]
pub(crate) struct Picture {
    pub(crate) frame: u64,
    /// Mean brightness, 0-255.
    pub(crate) luma: f32,
    /// Brightness of an 8x6 grid, row by row.
    pub(crate) grid: Vec<u8>,
    /// Change of the mean and the largest change of a cell since the frame before.
    pub(crate) d_luma: Option<f32>,
    pub(crate) d_cell: Option<u8>,
    /// Blocks of 16x16 changed since the frame before.
    pub(crate) changed: Option<usize>,
    /// For the frame before this one (the middle of three): its number, the
    /// cells whose brightness pulsed, and its blips, steps and lone blocks.
    pub(crate) judged: Option<(u64, Vec<usize>, usize, Option<usize>, usize)>,
}

/// Writes a picture's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn picture(p: &Picture) {
    let mut line = Line(format!("{{\"picture\":{}", p.frame));
    line.num("luma", format_args!("{:.2}", p.luma));
    if let Some(d) = p.d_luma {
        line.num("d_luma", format_args!("{d:.2}"));
    }
    if let Some(d) = p.d_cell {
        line.num("d_cell", d);
    }
    if let Some(c) = p.changed {
        line.num("blocks_changed", c);
    }
    line.raw("grid", &format!("{:?}", p.grid));
    if let Some((frame, pulsed, blips, steps, lone)) = &p.judged {
        line.num("judged", frame);
        if !pulsed.is_empty() {
            line.raw("pulsed_cells", &format!("{pulsed:?}"));
        }
        if *blips != 0 {
            line.num("blips", blips);
        }
        if let Some(s) = steps.filter(|&s| s != 0) {
            line.num("steps", s);
        }
        if *lone != 0 {
            line.num("lone", lone);
        }
    }
    line.0.push('}');
    write_lines(&[line.0]);
    // `VICTORY_OPS_ASYNC_CAPTURE=1`: the ops around a pulsed frame written
    // out on a thread of their own ([`crate::capture::ops_ring`]). Off: one
    // `OnceLock` read.
    #[cfg(windows)]
    if crate::capture::ops_ring::on() {
        static LAST: Mutex<Option<(u64, f32)>> = Mutex::new(None);
        let found = {
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            let found = pulse_of(p, *last);
            *last = p.d_luma.map(|d| (p.frame, d));
            found
        };
        if let Some(pulse) = found {
            crate::capture::ops_ring::pulse(pulse);
        }
    }
}

/// A frame whose brightness pulsed for one frame: cells brighter or darker
/// than in the frames either side, which agree.
#[cfg(feature = "diagnostics")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Pulse {
    pub(crate) frame: u64,
    /// Cells of the grid that pulsed.
    pub(crate) cells: usize,
    /// Change of the mean brightness into the frame and out of it.
    pub(crate) d_in: Option<f32>,
    pub(crate) d_out: Option<f32>,
}

#[cfg(feature = "diagnostics")]
impl Pulse {
    /// `bright` (dim, bright, dim), `dark` (bright, dim, bright) or `mixed`
    /// (by the mean; the cells may differ).
    pub(crate) fn kind(&self) -> &'static str {
        match (self.d_in, self.d_out) {
            (Some(i), Some(o)) if i > 0.0 && o < 0.0 => "bright",
            (Some(i), Some(o)) if i < 0.0 && o > 0.0 => "dark",
            _ => "mixed",
        }
    }
}

/// The pulse judged with picture `p` (the middle of the three it closes), if
/// any; `last`: the frame and mean change of the picture before `p`.
#[cfg(feature = "diagnostics")]
fn pulse_of(p: &Picture, last: Option<(u64, f32)>) -> Option<Pulse> {
    let (frame, pulsed, ..) = p.judged.as_ref()?;
    if pulsed.is_empty() {
        return None;
    }
    Some(Pulse {
        frame: *frame,
        cells: pulsed.len(),
        d_in: last.filter(|&(f, _)| f == *frame).map(|(_, d)| d),
        d_out: p.d_luma.filter(|_| p.frame == frame + 1),
    })
}

/// Writes lines after the frame lines (nothing before the first frame's).
#[cfg(feature = "diagnostics")]
fn write_lines(lines: &[String]) {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = state.as_mut() else {
        return;
    };
    for l in lines {
        let _ = writeln!(s.out, "{l}");
    }
    let _ = s.out.flush();
}

struct State {
    out: std::io::BufWriter<std::fs::File>,
    start: Instant,
    last: Instant,
    /// Last values of the cumulative counters read here (epochs, memo, list-view
    /// counters, copy counters), by name.
    seen: std::collections::HashMap<&'static str, u64>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// What a cumulative counter moved by since it was last read (a counter that
/// went back, as the 5 s log lines reset some, counts from zero).
fn moved(
    seen: &mut std::collections::HashMap<&'static str, u64>,
    name: &'static str,
    now: u64,
) -> u64 {
    let before = seen.insert(name, now).unwrap_or(now);
    if now >= before { now - before } else { now }
}

/// A JSON line's fields, numbers only, in order.
struct Line(String);

impl Line {
    fn num(&mut self, name: &str, v: impl std::fmt::Display) {
        use std::fmt::Write as _;
        let _ = write!(self.0, ",\"{name}\":{v}");
    }
    fn text(&mut self, name: &str, v: &str) {
        use std::fmt::Write as _;
        let _ = write!(self.0, ",\"{name}\":\"{}\"", escaped(v));
    }
    /// A field as JSON already.
    fn raw(&mut self, name: &str, json: &str) {
        use std::fmt::Write as _;
        let _ = write!(self.0, ",\"{name}\":{json}");
    }
    /// A list of strings.
    fn list(&mut self, name: &str, v: &[String]) {
        let items: Vec<String> = v.iter().map(|s| format!("\"{}\"", escaped(s))).collect();
        self.raw(name, &format!("[{}]", items.join(",")));
    }
}

/// `v` for inside a JSON string.
fn escaped(v: &str) -> String {
    let mut out = String::with_capacity(v.len());
    for c in v.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// At each present: writes frame `frame`'s line.
pub(crate) fn frame_end(frame: u64) {
    let Some(path) = path() else {
        return;
    };
    let now = Instant::now();
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if state.is_none() {
        let file = match std::fs::File::create(path) {
            Ok(file) => file,
            Err(error) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(%error, path = %path.display(), "VICTORY_FRAME_LOG: cannot write the file"));
                return;
            }
        };
        tracing::info!(path = %path.display(), "VICTORY_FRAME_LOG: a line per frame");
        *state = Some(State {
            out: std::io::BufWriter::new(file),
            start: now,
            last: now,
            seen: Default::default(),
        });
    }
    let Some(s) = state.as_mut() else {
        return;
    };
    let mut line = Line(format!("{{\"frame\":{frame}"));
    line.num(
        "t_ms",
        format_args!("{:.3}", (now - s.start).as_secs_f64() * 1e3),
    );
    line.num(
        "dt_ms",
        format_args!("{:.3}", (now - s.last).as_secs_f64() * 1e3),
    );
    line.num("begun", crate::frame::current());
    s.last = now;
    for (i, name) in EVENT_NAMES.iter().enumerate() {
        let v = COUNTS[i].swap(0, Relaxed);
        if v != 0 {
            line.num(name, v);
        }
    }
    #[cfg(windows)]
    {
        let epochs: [(&'static str, u64); 7] = [
            ("texture_epoch", crate::resource::texture_epoch()),
            (
                "texture_invalidated",
                crate::resource::texture_invalidated_epoch(),
            ),
            ("targets_epoch", crate::resource::targets_epoch()),
            ("copies_changed", crate::host::copies_epoch()),
            (
                "copies_invalidated",
                crate::host::copies_invalidated_epoch(),
            ),
            ("loose_overlap", crate::host::loose_overlap_epoch()),
            (
                "views_forgotten",
                crate::descriptor::views_forgotten_epoch(),
            ),
        ];
        for (name, v) in epochs {
            let d = moved(&mut s.seen, name, v);
            if d != 0 {
                line.num(&format!("d_{name}"), d);
            }
        }
        for (name, v) in crate::draw::memo_counts() {
            let d = moved(&mut s.seen, name, v);
            if d != 0 {
                line.num(name, d);
            }
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        let (resident, private) = crate::copystat::process_memory();
        line.num("resident_mb", resident >> 20);
        line.num("private_mb", private >> 20);
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    for (i, name) in crate::copystat::NAMES.iter().enumerate() {
        let d = moved(&mut s.seen, name, crate::copystat::peek_index(i));
        if d != 0 {
            line.num(name, d);
        }
    }
    {
        let mut u = UPSCALE.lock().unwrap_or_else(|e| e.into_inner());
        if std::mem::take(&mut u.1) {
            line.text("upscale", &u.0);
        }
    }
    let watch = if draws_on() {
        draws_lines(frame)
    } else {
        Vec::new()
    };
    line.0.push('}');
    let _ = writeln!(s.out, "{}", line.0);
    for l in watch {
        let _ = writeln!(s.out, "{l}");
    }
    // Every line out at once: a crash or a killed process loses none.
    let _ = s.out.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_report_what_moved_and_restart_after_a_reset() {
        let mut seen = std::collections::HashMap::new();
        assert_eq!(moved(&mut seen, "a", 10), 0);
        assert_eq!(moved(&mut seen, "a", 15), 5);
        assert_eq!(moved(&mut seen, "a", 3), 3);
        assert_eq!(EVENT_NAMES.len(), EVENTS);
    }

    #[test]
    fn lines_are_json() {
        let mut line = Line(String::from("{\"frame\":1"));
        line.num("dt_ms", 33.3);
        line.text("upscale", "render [1280, 720] \"q\"");
        line.0.push('}');
        assert_eq!(
            line.0,
            r#"{"frame":1,"dt_ms":33.3,"upscale":"render [1280, 720] \"q\""}"#
        );
        let mut line = Line(String::from("{\"watch\":\"ab\""));
        line.list("changed", &["a\\b \"c\"\n".to_owned()]);
        line.0.push('}');
        assert_eq!(line.0, r#"{"watch":"ab","changed":["a\\b \"c\"\u000a"]}"#);
    }

    #[cfg(feature = "diagnostics")]
    fn picture_closing(frame: u64, d_luma: f32, pulsed: Vec<usize>) -> Picture {
        Picture {
            frame,
            luma: 40.0,
            grid: vec![40; 48],
            d_luma: Some(d_luma),
            d_cell: Some(9),
            changed: Some(3),
            judged: Some((frame - 1, pulsed, 0, None, 0)),
        }
    }

    /// `VICTORY_OPS_ASYNC_CAPTURE`: only a picture that judged pulsed cells
    /// names a pulse, and its direction comes from the means either side.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_luma_pulse_is_named_with_its_direction() {
        assert_eq!(pulse_of(&picture_closing(11, 6.0, vec![]), Some((10, -6.0))), None);
        let p = picture_closing(11, 6.0, vec![4, 5]);
        assert_eq!(p.judged.as_ref().map(|j| j.0), Some(10));
        let dark = pulse_of(&p, Some((10, -6.5))).expect("pulse");
        assert_eq!(dark, Pulse { frame: 10, cells: 2, d_in: Some(-6.5), d_out: Some(6.0) });
        assert_eq!(dark.kind(), "dark");
        let bright = pulse_of(&picture_closing(11, -4.0, vec![1]), Some((10, 5.0))).expect("pulse");
        assert_eq!(bright.kind(), "bright");
        // The picture before was not the pulsed frame's: no direction in.
        let unknown = pulse_of(&p, Some((8, -6.5))).expect("pulse");
        assert_eq!((unknown.d_in, unknown.kind()), (None, "mixed"));
        let mut gap = picture_closing(11, 6.0, vec![4]);
        gap.judged = None;
        assert_eq!(pulse_of(&gap, None), None);
    }
}
