//! `VICTORY_OPS_ASYNC_CAPTURE=1` (diagnostics builds, default off): the ops of
//! the last frames kept in memory, and written out around a frame whose
//! picture pulsed, without a present ever waiting for the card.
//!
//! The ops dump of [`super::listed`] frames (`frame-<n>-ops.txt`) settles the
//! line and reads the frame back at its present: the frames it was asked for
//! came out unlike the ones around them (all four in the dim haze, none
//! bright), so a bright frame could not be set beside a dim one. Here nothing
//! is listed and nothing waits:
//! - every line [`super::op`] would write (draws, dispatches, copies,
//!   submissions, waits) goes into the open frame of a ring held in memory,
//!   at most [`FRAME_BYTES`] a frame (the rest counted as dropped);
//! - at each present the frame is sealed with what the present knew (draws and
//!   dispatches run on the host since the last one, submissions begun and
//!   finished, those not begun yet) and the oldest frame beyond
//!   `VICTORY_OPS_RING_FRAMES=<n>` (default 8, 3 to 120) is let go;
//! - with `VICTORY_FRAME_LOG_PICTURE=1` ([`crate::framelog`]), a frame whose
//!   brightness pulsed for one frame (cells brighter, or darker, than the
//!   frames either side, which agree) hands the frames before it, it and
//!   after it to a thread of their own that writes `ops-pulse-<frame>.txt`
//!   (into the `VICTORY_CAPTURE` folder, else beside the frame log). The
//!   hand-over never waits: with the writer behind ([`QUEUE`] windows
//!   pending) the pulse is counted and skipped. At most
//!   `VICTORY_OPS_RING_DUMPS=<n>` files (default 16) are written, so no more
//!   than 16 x 3 x 4 MiB reach the disk.
//!
//! The picture is judged a few frames after its present (it is read back on
//! the pop-watch thread), so the ring must hold those frames: a frame no
//! longer held is named missing in the file.
//!
//! Unset or `0`: nothing is recorded, nothing is spawned, and [`super::op`]
//! and the present do what they did; one `OnceLock` read each.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, mpsc};

/// Frames held by default (`VICTORY_OPS_RING_FRAMES`).
pub(crate) const DEFAULT_FRAMES: usize = 8;
/// Frames held at least (before, pulse, after) and at most.
const MIN_FRAMES: usize = 3;
const MAX_FRAMES: usize = 120;
/// Files written by default (`VICTORY_OPS_RING_DUMPS`).
pub(crate) const DEFAULT_DUMPS: u32 = 16;
/// Bytes of op lines kept of one frame.
pub(crate) const FRAME_BYTES: usize = 4 << 20;
/// Windows waiting for the writer at most.
const QUEUE: usize = 4;

/// What the switches ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Config {
    pub(crate) frames: usize,
    pub(crate) dumps: u32,
}

impl Config {
    /// From the values of `VICTORY_OPS_ASYNC_CAPTURE`, `VICTORY_OPS_RING_FRAMES`
    /// and `VICTORY_OPS_RING_DUMPS`; `None`: off.
    pub(crate) fn parse(on: Option<&str>, frames: Option<&str>, dumps: Option<&str>) -> Option<Config> {
        if on.map(str::trim) != Some("1") {
            return None;
        }
        let frames = frames
            .and_then(|f| f.trim().parse::<usize>().ok())
            .map_or(DEFAULT_FRAMES, |f| f.clamp(MIN_FRAMES, MAX_FRAMES));
        let dumps = dumps.and_then(|d| d.trim().parse::<u32>().ok()).unwrap_or(DEFAULT_DUMPS);
        Some(Config { frames, dumps })
    }
}

/// The switches, read once.
fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let var = |name: &str| std::env::var(name).ok();
            let config = Config::parse(
                var("VICTORY_OPS_ASYNC_CAPTURE").as_deref(),
                var("VICTORY_OPS_RING_FRAMES").as_deref(),
                var("VICTORY_OPS_RING_DUMPS").as_deref(),
            );
            if let Some(c) = config {
                tracing::info!(
                    frames = c.frames,
                    dumps = c.dumps,
                    "VICTORY_OPS_ASYNC_CAPTURE: the last frames' ops kept in memory, written around a frame whose picture pulsed (VICTORY_FRAME_LOG_PICTURE=1), presents never wait"
                );
            }
            config
        })
        .as_ref()
}

/// Whether ops are kept (`VICTORY_OPS_ASYNC_CAPTURE=1`).
pub(crate) fn on() -> bool {
    config().is_some()
}

/// What the present of a frame knew.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Meta {
    /// Milliseconds since the start.
    pub(crate) ms: u64,
    /// Draws and dispatches run on the host since the present before.
    pub(crate) drawn: u64,
    pub(crate) dispatched: u64,
    /// Submissions to the card begun and finished so far.
    pub(crate) started: u64,
    pub(crate) finished: u64,
    /// Submissions the title made that the host has not begun.
    pub(crate) queued: u64,
}

/// One frame's op lines, in the order recorded.
#[derive(Debug, Default)]
pub(crate) struct FrameOps {
    pub(crate) frame: u64,
    pub(crate) lines: Vec<String>,
    pub(crate) bytes: usize,
    /// Lines past [`FRAME_BYTES`], not kept.
    pub(crate) dropped: u64,
    /// Lines of an earlier frame recorded after it was sealed (kept here).
    pub(crate) late: u64,
    /// `None`: sealed without its present seen.
    pub(crate) meta: Option<Meta>,
}

impl FrameOps {
    fn new(frame: u64) -> FrameOps {
        FrameOps { frame, ..FrameOps::default() }
    }

    fn push(&mut self, line: String, limit: usize) {
        if self.bytes + line.len() > limit {
            self.dropped += 1;
            return;
        }
        self.bytes += line.len();
        self.lines.push(line);
    }
}

/// The last frames' ops: the open one and up to `cap` sealed ones.
pub(crate) struct Ring {
    cap: usize,
    frame_bytes: usize,
    open: Option<FrameOps>,
    sealed: VecDeque<Arc<FrameOps>>,
}

impl Ring {
    pub(crate) fn new(cap: usize, frame_bytes: usize) -> Ring {
        Ring { cap: cap.max(1), frame_bytes, open: None, sealed: VecDeque::with_capacity(cap.max(1) + 1) }
    }

    /// An op of `frame` (the one being recorded, the presents so far + 1).
    pub(crate) fn record(&mut self, frame: u64, list: usize, what: &str) {
        let limit = self.frame_bytes;
        match &mut self.open {
            Some(open) if open.frame == frame => open.push(format!("list {list:#x} {what}"), limit),
            Some(open) if open.frame > frame => {
                // Recorded on another thread as the present went by.
                open.late += 1;
                open.push(format!("late {frame} list {list:#x} {what}"), limit);
            }
            _ => {
                if let Some(old) = self.open.take() {
                    self.keep(old);
                }
                let mut open = FrameOps::new(frame);
                open.push(format!("list {list:#x} {what}"), limit);
                self.open = Some(open);
            }
        }
    }

    /// The present of `frame`: its ops are sealed with `meta`.
    pub(crate) fn seal(&mut self, frame: u64, meta: Meta) {
        match self.open.take() {
            Some(mut open) if open.frame == frame => {
                open.meta = Some(meta);
                self.keep(open);
            }
            Some(open) if open.frame > frame => {
                // The next frame's ops came first: this one had none.
                self.keep(FrameOps { meta: Some(meta), ..FrameOps::new(frame) });
                self.open = Some(open);
            }
            older => {
                if let Some(old) = older {
                    self.keep(old);
                }
                self.keep(FrameOps { meta: Some(meta), ..FrameOps::new(frame) });
            }
        }
    }

    fn keep(&mut self, frame: FrameOps) {
        self.sealed.push_back(Arc::new(frame));
        while self.sealed.len() > self.cap {
            self.sealed.pop_front();
        }
    }

    /// The sealed frames' numbers, oldest first.
    #[cfg(test)]
    pub(crate) fn frames(&self) -> Vec<u64> {
        self.sealed.iter().map(|f| f.frame).collect()
    }

    /// Bytes of op lines held.
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.sealed.iter().map(|f| f.bytes).sum::<usize>() + self.open.as_ref().map_or(0, |f| f.bytes)
    }

    /// The sealed frames before `pulse`, it and after it (no copy: shared).
    pub(crate) fn window(&self, pulse: u64) -> [(u64, Option<Arc<FrameOps>>); 3] {
        let find = |n: u64| self.sealed.iter().rev().find(|f| f.frame == n).cloned();
        let before = pulse.saturating_sub(1);
        [(before, find(before)), (pulse, find(pulse)), (pulse + 1, find(pulse + 1))]
    }
}

/// A frame whose brightness pulsed ([`crate::framelog`]).
pub(crate) use crate::framelog::Pulse;

/// What is handed to the writer.
pub(crate) struct Job {
    pub(crate) pulse: Pulse,
    pub(crate) window: [(u64, Option<Arc<FrameOps>>); 3],
}

/// What became of a window handed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Sent {
    Queued,
    /// The writer was behind: skipped, not counted against the cap.
    Busy,
    /// As many as allowed have been written.
    Capped,
    /// The writer is gone.
    Gone,
}

/// The thread that writes windows out, and how many more it may write.
pub(crate) struct Writer {
    to: mpsc::SyncSender<Job>,
    left: AtomicU32,
    busy: AtomicU64,
}

impl Writer {
    /// A thread taking up to `depth` pending windows, `dumps` in all, each
    /// given to `sink`.
    pub(crate) fn spawn(dumps: u32, depth: usize, mut sink: impl FnMut(Job) + Send + 'static) -> Option<Writer> {
        let (to, from) = mpsc::sync_channel::<Job>(depth);
        std::thread::Builder::new()
            .name("ops ring writer".into())
            .spawn(move || {
                while let Ok(job) = from.recv() {
                    sink(job);
                }
            })
            .ok()?;
        Some(Writer { to, left: AtomicU32::new(dumps), busy: AtomicU64::new(0) })
    }

    /// Hands `job` over; never waits.
    pub(crate) fn send(&self, job: Job) -> Sent {
        if self.left.fetch_update(Relaxed, Relaxed, |n| n.checked_sub(1)).is_err() {
            return Sent::Capped;
        }
        match self.to.try_send(job) {
            Ok(()) => Sent::Queued,
            Err(e) => {
                self.left.fetch_add(1, Relaxed);
                match e {
                    mpsc::TrySendError::Full(_) => {
                        self.busy.fetch_add(1, Relaxed);
                        Sent::Busy
                    }
                    mpsc::TrySendError::Disconnected(_) => Sent::Gone,
                }
            }
        }
    }

    /// Pulses skipped while the writer was behind.
    pub(crate) fn busy(&self) -> u64 {
        self.busy.load(Relaxed)
    }
}

/// The ring, once on.
fn ring() -> &'static Mutex<Ring> {
    static RING: OnceLock<Mutex<Ring>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(Ring::new(config().map_or(DEFAULT_FRAMES, |c| c.frames), FRAME_BYTES)))
}

/// From [`super::op`], when [`on`]: an op of `frame`.
pub(crate) fn record(frame: u64, list: usize, what: &str) {
    ring().lock().unwrap_or_else(|e| e.into_inner()).record(frame, list, what);
}

/// At the present of `frame`: its ops sealed. Nothing when off.
pub(crate) fn at_present(frame: u64) {
    if !on() {
        return;
    }
    static LAST: Mutex<(u64, u64)> = Mutex::new((0, 0));
    let (drawn_now, dispatched_now) = (crate::draw::drawn(), crate::draw::dispatched());
    let (drawn, dispatched) = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let since = (drawn_now.saturating_sub(last.0), dispatched_now.saturating_sub(last.1));
        *last = (drawn_now, dispatched_now);
        since
    };
    let (started, finished) = crate::host::submissions();
    let meta = Meta { ms: crate::host::now_ms(), drawn, dispatched, started, finished, queued: crate::queue::queued() };
    ring().lock().unwrap_or_else(|e| e.into_inner()).seal(frame, meta);
}

/// From the thread that judges pictures: `pulse` and the frames either side
/// handed to the writer. Never waits for the disk.
pub(crate) fn pulse(pulse: Pulse) {
    let Some(config) = config() else {
        return;
    };
    static WRITER: OnceLock<Option<Writer>> = OnceLock::new();
    let Some(writer) = WRITER.get_or_init(|| Writer::spawn(config.dumps, QUEUE, write)) else {
        return;
    };
    let window = ring().lock().unwrap_or_else(|e| e.into_inner()).window(pulse.frame);
    let frame = pulse.frame;
    match writer.send(Job { pulse, window }) {
        Sent::Queued | Sent::Gone => {}
        Sent::Busy => tracing::debug!(frame, skipped = writer.busy(), "VICTORY_OPS_ASYNC_CAPTURE: the writer is behind, pulse skipped"),
        Sent::Capped => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::info!(dumps = config.dumps, "VICTORY_OPS_ASYNC_CAPTURE: as many pulses written as VICTORY_OPS_RING_DUMPS allows"));
        }
    }
}

/// The folder files go to.
fn folder() -> Option<PathBuf> {
    super::folder().cloned().or_else(crate::framelog::folder)
}

/// On the writer's thread: `ops-pulse-<frame>.txt`.
fn write(job: Job) {
    let Some(folder) = folder() else {
        return;
    };
    let path = folder.join(format!("ops-pulse-{}.txt", job.pulse.frame));
    let written = std::fs::File::create(&path).and_then(|f| {
        let mut out = std::io::BufWriter::new(f);
        render(&job, &mut out)?;
        std::io::Write::flush(&mut out)
    });
    match written {
        Ok(()) => tracing::info!(path = %path.display(), "VICTORY_OPS_ASYNC_CAPTURE: ops around a pulsed frame written"),
        Err(e) => tracing::warn!(error = %e, path = %path.display(), "VICTORY_OPS_ASYNC_CAPTURE: not written"),
    }
}

/// A window as text: a header per frame, then each frame's lines.
pub(crate) fn render(job: &Job, out: &mut impl std::io::Write) -> std::io::Result<()> {
    let p = &job.pulse;
    let fmt = |d: Option<f32>| d.map_or_else(|| "?".to_owned(), |d| format!("{d:+.2}"));
    writeln!(
        out,
        "# VICTORY_OPS_ASYNC_CAPTURE: frame {} pulsed {} ({} cells; mean brightness {} into it, {} out of it)",
        p.frame,
        p.kind(),
        p.cells,
        fmt(p.d_in),
        fmt(p.d_out)
    )?;
    const NAMES: [&str; 3] = ["before", "pulse", "after"];
    for (name, (n, f)) in NAMES.iter().zip(&job.window) {
        match f {
            None => writeln!(out, "# {name} {n}: missing (no longer held, or not presented)")?,
            Some(f) => {
                write!(out, "# {name} {n}: {} ops ({} dropped, {} late)", f.lines.len(), f.dropped, f.late)?;
                match f.meta {
                    Some(m) => writeln!(
                        out,
                        "; at {} ms, {} drawn, {} dispatched on the host; submissions begun {}, finished {}, not begun {}",
                        m.ms, m.drawn, m.dispatched, m.started, m.finished, m.queued
                    )?,
                    None => writeln!(out, "; its present not seen")?,
                }
            }
        }
    }
    for (name, (n, f)) in NAMES.iter().zip(&job.window) {
        writeln!(out, "== {name} frame {n} ==")?;
        for (i, line) in f.iter().flat_map(|f| f.lines.iter()).enumerate() {
            writeln!(out, "{} {line}", i + 1)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn pulse(frame: u64) -> Pulse {
        Pulse { frame, cells: 2, d_in: Some(-6.0), d_out: Some(5.5) }
    }

    #[test]
    fn off_unless_asked() {
        assert_eq!(Config::parse(None, Some("12"), Some("3")), None);
        assert_eq!(Config::parse(Some("0"), None, None), None);
        assert_eq!(Config::parse(Some(""), None, None), None);
        assert_eq!(Config::parse(Some("1"), None, None), Some(Config { frames: DEFAULT_FRAMES, dumps: DEFAULT_DUMPS }));
        assert_eq!(Config::parse(Some("1"), Some("12"), Some("3")), Some(Config { frames: 12, dumps: 3 }));
        assert_eq!(Config::parse(Some("1"), Some("1"), None).map(|c| c.frames), Some(MIN_FRAMES));
        assert_eq!(Config::parse(Some("1"), Some("100000"), None).map(|c| c.frames), Some(MAX_FRAMES));
        assert_eq!(Config::parse(Some("1"), Some("x"), Some("y")), Some(Config { frames: DEFAULT_FRAMES, dumps: DEFAULT_DUMPS }));
    }

    #[test]
    fn keeps_the_latest_frames_in_order_within_bounds() {
        let mut ring = Ring::new(8, 64);
        for frame in 1..=20u64 {
            for op in 0..3 {
                ring.record(frame, 0x10, &format!("op {frame}.{op}"));
            }
            ring.seal(frame, Meta { ms: frame, ..Meta::default() });
        }
        assert_eq!(ring.frames(), (13..=20).collect::<Vec<_>>());
        let [_, (n, f), _] = ring.window(17);
        let f = f.expect("held");
        assert_eq!(n, 17);
        assert_eq!(f.lines, ["list 0x10 op 17.0", "list 0x10 op 17.1", "list 0x10 op 17.2"]);
        assert_eq!(f.meta.map(|m| m.ms), Some(17));
        assert!(ring.window(5).iter().all(|(_, f)| f.is_none()));

        // A frame's lines stop at its byte budget; the rest are counted.
        for op in 0..100 {
            ring.record(21, 0x10, &format!("op {op}"));
        }
        ring.seal(21, Meta::default());
        let [_, (_, f), _] = ring.window(21);
        let f = f.expect("held");
        assert!(f.bytes <= 64);
        assert_eq!(f.lines.len() as u64 + f.dropped, 100);
        assert!(ring.bytes() <= 8 * 64);
    }

    #[test]
    fn frames_without_ops_and_late_ops_keep_their_place() {
        let mut ring = Ring::new(4, 1 << 10);
        ring.record(1, 1, "a");
        ring.seal(1, Meta::default());
        // Frame 2 has no ops; frame 3's begin before its present.
        ring.seal(2, Meta::default());
        ring.record(3, 1, "b");
        ring.record(2, 1, "late");
        ring.seal(3, Meta::default());
        assert_eq!(ring.frames(), [1, 2, 3]);
        let [(_, two), (_, three), (_, four)] = ring.window(3);
        assert!(two.is_some_and(|f| f.lines.is_empty() && f.meta.is_some()));
        let three = three.expect("held");
        assert_eq!(three.lines, ["list 0x1 b", "late 2 list 0x1 late"]);
        assert_eq!(three.late, 1);
        assert!(four.is_none());
    }

    #[test]
    fn a_pulse_is_written_off_the_callers_thread() {
        let mut ring = Ring::new(8, 1 << 10);
        for frame in 1..=6u64 {
            ring.record(frame, 2, &format!("draw of {frame}"));
            ring.seal(frame, Meta { ms: frame * 33, ..Meta::default() });
        }
        let (gate_to, gate) = mpsc::channel::<()>();
        let (done_to, done) = mpsc::channel::<Vec<u8>>();
        let writer = Writer::spawn(4, 2, move |job| {
            // The disk is slow: the caller must not see it.
            let _ = gate.recv();
            let mut out = Vec::new();
            render(&job, &mut out).expect("rendered");
            let _ = done_to.send(out);
        })
        .expect("spawned");
        assert_eq!(writer.send(Job { pulse: pulse(4), window: ring.window(4) }), Sent::Queued);
        // Returned while the writer is still held at the gate.
        assert!(done.recv_timeout(Duration::from_millis(50)).is_err());
        gate_to.send(()).expect("open");
        let text = String::from_utf8(done.recv_timeout(Duration::from_secs(5)).expect("written")).expect("text");
        let at = |s: &str| text.find(s).unwrap_or_else(|| panic!("{s} in {text}"));
        assert!(at("frame 4 pulsed dark") < at("== before frame 3 =="));
        assert!(at("== before frame 3 ==") < at("1 list 0x2 draw of 3"));
        assert!(at("1 list 0x2 draw of 3") < at("== pulse frame 4 =="));
        assert!(at("== pulse frame 4 ==") < at("1 list 0x2 draw of 4"));
        assert!(at("1 list 0x2 draw of 4") < at("== after frame 5 =="));
        assert!(at("== after frame 5 ==") < at("1 list 0x2 draw of 5"));
        assert!(!text.contains("draw of 6") && !text.contains("draw of 2"));
        assert!(text.contains("# after 5: 1 ops (0 dropped, 0 late); at 165 ms"));
    }

    #[test]
    fn pulses_beyond_the_cap_or_a_full_queue_are_skipped() {
        let ring = Ring::new(8, 1 << 10);
        let (got_to, got) = mpsc::channel::<u64>();
        let writer = Writer::spawn(2, 8, move |job| {
            let _ = got_to.send(job.pulse.frame);
        })
        .expect("spawned");
        let sent: Vec<Sent> = (10..15).map(|n| writer.send(Job { pulse: pulse(n), window: ring.window(n) })).collect();
        assert_eq!(sent, [Sent::Queued, Sent::Queued, Sent::Capped, Sent::Capped, Sent::Capped]);
        assert_eq!(got.recv_timeout(Duration::from_secs(5)).ok(), Some(10));
        assert_eq!(got.recv_timeout(Duration::from_secs(5)).ok(), Some(11));
        assert!(got.recv_timeout(Duration::from_millis(100)).is_err());

        // A writer behind: the window is skipped at once and the cap kept.
        let (gate_to, gate) = mpsc::channel::<()>();
        let (started_to, started) = mpsc::channel::<()>();
        let writer = Writer::spawn(3, 1, move |_| {
            let _ = started_to.send(());
            let _ = gate.recv();
        })
        .expect("spawned");
        assert_eq!(writer.send(Job { pulse: pulse(1), window: ring.window(1) }), Sent::Queued);
        started.recv_timeout(Duration::from_secs(5)).expect("taken");
        assert_eq!(writer.send(Job { pulse: pulse(2), window: ring.window(2) }), Sent::Queued);
        assert_eq!(writer.send(Job { pulse: pulse(3), window: ring.window(3) }), Sent::Busy);
        assert_eq!(writer.busy(), 1);
        gate_to.send(()).expect("open");
        started.recv_timeout(Duration::from_secs(5)).expect("taken");
        assert_eq!(writer.send(Job { pulse: pulse(4), window: ring.window(4) }), Sent::Queued);
        assert_eq!(writer.send(Job { pulse: pulse(5), window: ring.window(5) }), Sent::Capped);
        gate_to.send(()).expect("open");
        gate_to.send(()).expect("open");
    }
}
