//! `VICTORY_AMBIENT_FLIP=<seconds>` (diagnostics builds): one run shows the
//! stand-in both with and without the title's camera and normals (to
//! compare the looks). The scripted camera turn follows the frame rate, so runs
//! made one after another end at other angles; here the same view is seen
//! with each side a few seconds apart.
//!
//! Both title switches are defines the passes are compiled with, read once
//! (`super::title`). With this set and one of them on, the passes are made
//! twice at the start: as the run has them, and without the title's (the
//! twin: the base's passes for the run's other switches). From the first
//! frame the stand-in records in, it records `<seconds>` with the run's set,
//! `<seconds>` with the twin, and so on. Which set a frame records with is
//! decided at its first stand-in (the frame is `crate::frame::current`, the
//! one the dither moves with), so all of a frame's passes are of one set.
//! The first frame and each change are logged: `ambient flip: title camera
//! and normals on|off from frame N` (with the frames presented so far).
//!
//! What goes on across a flip: the twin works on the run's set's own cells
//! and points, so the slow mean, the cells' light and the shares `once`
//! keeps go on from one set to the other (a few seconds of settling, as
//! after a turn). The cells' places and the points are made afresh by each
//! dispatch that reads them. The camera's places at the end of the cells are
//! the run's set's alone: the twin neither writes nor reads them, so in the
//! first frame back on, the reflections' stand-in (which comes before the
//! resolve in a frame) takes the near plane and `tan_y` of the run's set's
//! last resolve, seconds before, as it takes the frame before's otherwise;
//! the rotation is read only by `raise`, after that frame's camera pass.
//! Nothing is reset.
//!
//! It flips only what the run turned on (the camera alone, or the camera and
//! the normals); with neither on it warns once and does nothing. Unset, `0`
//! or `off`: nothing is made or decided, the stand-in as without it. Not a
//! number of seconds from 1 up: as unset, with a warning.

use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::ID3D12Device;

use super::title::Title;
use super::{CELL_BYTES, POINT_BYTES, Pass, Switches, build};

/// The twin takes the run's set's buffers by the sizes it asks for: the
/// points' is never a size the cells can be.
const _: () = assert!(POINT_BYTES < CELL_BYTES, "the points and the cells are told apart by their sizes");

/// What `VICTORY_AMBIENT_FLIP` asks for.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Asked {
    /// Unset, empty, `0` or `off`.
    Off,
    /// A flip every so many seconds.
    Every(f64),
    /// None of its forms: as off, with a warning.
    Bad,
}

/// The shortest time between flips.
const SHORTEST: f64 = 1.0;

fn parse(set: &str) -> Asked {
    match set.trim() {
        "" | "0" | "off" => Asked::Off,
        t => t.parse::<f64>().ok().filter(|s| s.is_finite() && *s >= SHORTEST).map_or(Asked::Bad, Asked::Every),
    }
}

fn asked() -> Asked {
    static SET: OnceLock<Asked> = OnceLock::new();
    *SET.get_or_init(|| {
        let set = std::env::var("VICTORY_AMBIENT_FLIP").unwrap_or_default();
        let asked = parse(&set);
        if asked == Asked::Bad {
            tracing::warn!(
                value = %set,
                "VICTORY_AMBIENT_FLIP is none of unset, 0, off, a number of seconds from {SHORTEST} up: no flip"
            );
        }
        asked
    })
}

/// The seconds between flips, if there is anything to flip: the flip asked
/// for and the title's camera on (the normals are only ever on with it,
/// `super::title::wanted`).
fn wanted(asked: Asked, title: Title) -> Option<f64> {
    match asked {
        Asked::Every(seconds) if title.camera => Some(seconds),
        _ => None,
    }
}

/// The twin's switches: the run's without the title's.
fn untitled(switches: Switches) -> Switches {
    Switches { title: Title::default(), ..switches }
}

/// The set the stand-in records with while the title's switches are off,
/// how often it changes, and what of the title it changes (for the lines).
struct Twin {
    pass: Pass,
    seconds: f64,
    what: &'static str,
}

/// The twin of `titled`, the run's set (made with `switches`): with the flip
/// `asked` for and a title switch on, the passes [`untitled`] makes, over
/// `titled`'s own cells and points. None (with a warning, but for nothing
/// asked) if it cannot be made, or if it would not have the alpha layer's
/// bound as `titled` has: the two sides would differ in more than the title.
fn twin_for(asked: Asked, device: &ID3D12Device, titled: &Pass, switches: Switches) -> Option<Twin> {
    let seconds = match (asked, wanted(asked, switches.title)) {
        (_, Some(seconds)) => seconds,
        (Asked::Every(_), None) => {
            tracing::warn!(
                "VICTORY_AMBIENT_FLIP: neither VICTORY_AMBIENT_CAMERA=title nor VICTORY_AMBIENT_NORMALS=title is on, \
                 nothing to flip: the stand-in as set"
            );
            return None;
        }
        _ => return None,
    };
    // SAFETY: a live buffer.
    let cells = unsafe { titled.cells.GetDesc() }.Width;
    let shared = |bytes: u64| match bytes {
        POINT_BYTES => Some(titled.points.clone()),
        bytes if bytes <= cells => Some(titled.cells.clone()),
        _ => None,
    };
    let pass = build(device, shared, untitled(switches))
        .inspect_err(|e| tracing::warn!(error = %e, "VICTORY_AMBIENT_FLIP: no passes without the title's switches, no flip"))
        .ok()?;
    if pass.bound.is_some() != titled.bound.is_some() {
        tracing::warn!(
            "VICTORY_AMBIENT_FLIP: the passes with and without the title's switches differ in the alpha layer's bound \
             (one could not be made), no flip"
        );
        return None;
    }
    let what = if titled.raise_titled.is_some() { "camera and normals" } else { "camera" };
    Some(Twin { pass, seconds, what })
}

/// The twin, once made ([`make`]).
static TWIN: OnceLock<Twin> = OnceLock::new();

/// At the start, beside `titled`, the run's set (made with `switches`): the
/// twin, if the flip is asked for and there is something to flip.
pub(super) fn make(device: &ID3D12Device, titled: &Pass, switches: Switches) {
    let Some(twin) = twin_for(asked(), device, titled, switches) else {
        return;
    };
    tracing::info!(
        every = twin.seconds,
        "ambient flip: the stand-in's passes made with and without the title's {} (VICTORY_AMBIENT_FLIP): \
         on from the first frame it records in, then off and on in turn every {} s",
        twin.what,
        twin.seconds
    );
    let _ = TWIN.set(twin);
}

/// Whether the run's title switches are on `elapsed` after the schedule's
/// start: on for the first `seconds`, off for the next, and so on.
fn on_at(seconds: f64, elapsed: Duration) -> bool {
    ((elapsed.as_secs_f64() / seconds) as u64).is_multiple_of(2)
}

/// The flip's decisions, a frame at a time.
#[derive(Debug)]
struct Latch {
    /// When the first frame was decided: the schedule's start.
    start: Option<Instant>,
    /// The frame decided last, and whether the run's switches are on in it.
    frame: u64,
    on: bool,
}

/// What [`Latch::at`] decided for a stand-in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Decided {
    /// The run's switches on (else the twin).
    on: bool,
    /// The first stand-in of the first frame, or of a frame whose set is not
    /// the one before's: a line to log.
    flipped: bool,
}

impl Latch {
    const fn new() -> Self {
        Self { start: None, frame: 0, on: true }
    }

    /// The set for a stand-in in `frame` at `now`: a frame's first decides
    /// it by the time since the start ([`on_at`]; the first frame is the
    /// start, on), the frame's others take it.
    fn at(&mut self, seconds: f64, frame: u64, now: Instant) -> Decided {
        let Some(start) = self.start else {
            (self.start, self.frame, self.on) = (Some(now), frame, true);
            return Decided { on: true, flipped: true };
        };
        if frame == self.frame {
            return Decided { on: self.on, flipped: false };
        }
        let on = on_at(seconds, now.saturating_duration_since(start));
        let flipped = on != self.on;
        (self.frame, self.on) = (frame, on);
        Decided { on, flipped }
    }
}

/// The set a stand-in records with now: `titled` (the run's) when there is
/// no twin; with one, `titled` or the twin as [`Latch`] decides the frame,
/// each line logged.
pub(super) fn recording(titled: &'static Pass) -> &'static Pass {
    let Some(twin) = TWIN.get() else {
        return titled;
    };
    static LATCH: Mutex<Latch> = Mutex::new(Latch::new());
    let frame = crate::frame::current();
    let decided = LATCH.lock().unwrap_or_else(|e| e.into_inner()).at(twin.seconds, frame, Instant::now());
    if decided.flipped {
        tracing::info!(
            presented = crate::queue::presented(),
            every = twin.seconds,
            "ambient flip: title {} {} from frame {frame}",
            twin.what,
            if decided.on { "on" } else { "off" }
        );
    }
    pick(titled, &twin.pass, decided)
}

fn pick<'a>(titled: &'a Pass, twin: &'a Pass, decided: Decided) -> &'a Pass {
    if decided.on { titled } else { twin }
}

#[cfg(test)]
mod tests;
