//! The wide helpers' refreshes that the submitting thread waits for
//! at once, counted in every build ([`line`], on the frame-rate line), and
//! with `VICTORY_REFRESH_JOIN=late` ([`late`]) joined where the steps first
//! need them.
//!
//! The front pass ([`Batch::refresh_front`]) refreshes everything a
//! submission refreshes on the threads kept for it, and the submitting thread
//! waits for its last item before the lists' steps begin; the textures of the
//! last flush likewise before the snapshots. Per pass the count says how long
//! this thread waited for the helpers (with nothing of the pass left to take,
//! `crate::shadow::waited_ns`), and how long after the pass the steps first
//! needed what it refreshed: what a later join could overlap is the smaller of
//! the two.
//!
//! Joined late, the rules (each with its test in `late_tests`):
//! - a copy the front pass refreshes is joined (its item) before its
//!   [`Batch::flush_one`], so before any range of it is given to shaders
//!   (`Shadow::writing` marks the range, which a refresh then leaves alone);
//! - the whole pass is joined after the fills noted, before the first title
//!   write, step of ours, prelude upload or full flush ([`Batch::need`],
//!   [`Batch::flush`]); fills, planes, placed copies not done on the CPU and
//!   steps the pass already covers go on beside it;
//! - an asking the pass made (`crate::watch::ask_ahead`) stands until its
//!   last item is done;
//! - at the end the buffers are refreshed first, the textures begun after
//!   (no asking is opened or closed beside them), the snapshots taken, and
//!   the textures joined before the submission's asking ends
//!   ([`Batch::finish_late`]).

mod pass;

use super::{Batch, ByCopy, FLUSHES, PREPARING, SPLIT};
use pass::Pass;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// What first needs the front pass's refreshes after it ([`Batch::need`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Need {
    /// A range of a copy the pass refreshed is given to shaders.
    Shader = 0,
    /// Title memory is written (a copy of the title's, a step of ours that
    /// may write anywhere, a placed copy done on the CPU).
    Title = 1,
    /// A step of ours that writes host memory only.
    Host = 2,
    /// The textures a list's prelude uploads are decided.
    Prelude = 3,
    /// The steps are done: the last flush.
    End = 4,
}

/// Whether the front pass and the last textures are joined where the steps
/// first need them (`VICTORY_REFRESH_JOIN=late`; off by default, and off with
/// `VICTORY_PRELUDE_UPLOADS=1`, whose upload decisions read the staging state
/// the front pass's items change: there the pass stays as it is).
pub(super) fn late() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = late_enabled(std::env::var("VICTORY_REFRESH_JOIN").ok().as_deref(), crate::texture::prelude_uploads());
        if on {
            tracing::info!("the front pass's refreshes joined where the steps first need them (VICTORY_REFRESH_JOIN=late)");
        }
        on
    })
}

fn late_enabled(setting: Option<&str>, prelude_uploads: bool) -> bool {
    setting.is_some_and(|v| v.trim() == "late") && !prelude_uploads
}

/// A submission's part of the count and of a late join, in its [`Batch`].
#[derive(Default)]
pub(super) struct State {
    /// From the end of the front pass (its beginning, joined late): when,
    /// and how long this thread waited in it. Taken at the first need.
    window: Option<(std::time::Instant, u64)>,
    /// The copies (by address) the front pass refreshed, each with its item
    /// (the textures' items first): the set dispatched, not those found
    /// unchanged on this thread.
    pub(super) items: ByCopy<usize>,
    /// The last flush is under way ([`Batch::last_flush`]).
    last: bool,
    /// How long its textures' pass waited for the helpers, if it had one.
    last_waited: Option<u64>,
    /// Joined late: the front pass, while it is open.
    front: Pass,
    /// What ends with it: the asking it made (`crate::watch::ask_ahead_done`).
    asking_end: Option<fn()>,
    /// The microseconds its items added to `PREPARING[0]` (buffers) and
    /// `PREPARING[2]` (textures), taken back at the join: the time counted
    /// is the time this thread spent, not the threads' sum.
    counted: Option<Arc<[AtomicU64; 2]>>,
    /// Tests: textures' work for [`Batch::finish_late`].
    #[cfg(test)]
    test_textures: Vec<Arc<dyn Fn() + Send + Sync>>,
}

impl State {
    /// Emptied for the thread's next submission (the room kept); a pass
    /// still open is joined.
    pub(super) fn reset(&mut self) {
        self.join_front();
        self.window = None;
        self.items.clear();
        self.last = false;
        self.last_waited = None;
    }

    /// Joined late: the front pass, whole, and what ends with it.
    fn join_front(&mut self) {
        if !self.front.open() {
            return;
        }
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.front.join()));
        if let Some(end) = self.asking_end.take() {
            end();
        }
        let front = std::mem::take(&mut self.front);
        joined(&front, self.counted.take(), 0);
        if let Err(panic) = ended {
            std::panic::resume_unwind(panic);
        }
    }
}

/// A late pass joined whole: its time and its joins counted, and what its
/// items added to `PREPARING` (the slot `textures` adds to `PREPARING[2]`
/// for the last textures: 0 for the front pass, which counts both) taken
/// back for this thread's time.
fn joined(pass: &Pass, counted: Option<Arc<[AtomicU64; 2]>>, textures: usize) {
    let here = pass.ran_ns + pass.waited_ns;
    add(14, pass.joins);
    add(15, pass.waited_ns);
    add(16, pass.ran_ns);
    SPLIT[6].fetch_add(here, Ordering::Relaxed);
    if let Some(counted) = counted {
        for (i, slot) in [0, 2].into_iter().enumerate() {
            let us = counted[i].load(Ordering::Relaxed);
            let _ = PREPARING[slot].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v.saturating_sub(us)));
        }
    }
    PREPARING[if textures == 0 { 0 } else { 2 }].fetch_add(here / 1000, Ordering::Relaxed);
}

/// Since the last frame-rate line, of the front passes: how many, their time
/// at once and the waiting in it (ns), the time from their end to the first
/// need and the part of the waiting it could hold (ns), the first need by
/// kind ([`Need`]); of the last flushes' texture passes: how many, their
/// waiting, the snapshots after them and the part of the waiting those could
/// hold (ns); joined late: the joins, the waiting in them and the items run
/// in them (ns).
static COUNT: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];

fn add(i: usize, n: u64) {
    COUNT[i].fetch_add(n, Ordering::Relaxed);
}

impl Batch {
    /// The front pass ended: it took `took_ns` here, `waited_ns` of them
    /// waiting for the helpers.
    pub(super) fn front_waited(&mut self, took_ns: u64, waited_ns: u64) {
        add(0, 1);
        add(1, took_ns);
        add(2, waited_ns);
        self.join.window = Some((std::time::Instant::now(), waited_ns));
    }

    /// Joined late: the front pass begun on the kept threads ([`late`]),
    /// for `due` (textures, first) and `spans` (copies, from, to; checked
    /// for nothing new there if `many`). `asking_end` is called once its last
    /// item is done.
    pub(super) fn front_late(
        &mut self,
        spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)>,
        due: Vec<Arc<crate::texture::Staging>>,
        many: bool,
        asking_end: Option<fn()>,
    ) {
        let began = std::time::Instant::now();
        self.join.join_front();
        let counted: Arc<[AtomicU64; 2]> = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let items = counted.clone();
        let textures = due.len();
        self.join.front = Pass::begin(textures + spans.len(), move |i| {
            let Some(i) = i.checked_sub(textures) else {
                let started = std::time::Instant::now();
                super::fast::texture_item(&due[i], |t| t.refresh_read());
                items[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                return;
            };
            #[cfg(test)]
            gate::at(Arc::as_ptr(&spans[i].0) as usize);
            super::fast::copy_item(
                many,
                &spans[i],
                || {
                    FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                },
                |(shadow, from, to)| {
                    items[0].fetch_add(Batch::update_us(shadow, *from, *to), Ordering::Relaxed);
                },
            );
        });
        self.join.counted = Some(counted);
        // (Nothing to wait for: an asking made for it ends at once.)
        if self.join.front.open() {
            self.join.asking_end = asking_end;
        } else if let Some(end) = asking_end {
            end();
        }
        let took = began.elapsed();
        SPLIT[6].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        if self.join.front.open() {
            self.join.window = Some((std::time::Instant::now(), 0));
        }
    }

    /// A step needs what the front pass refreshed: the first closes the
    /// window it could have run in, and joined late the pass is joined whole.
    pub(super) fn need(&mut self, need: Need) {
        if let Some((since, waited)) = self.join.window.take() {
            let window = since.elapsed().as_nanos() as u64;
            add(3, window);
            add(4, window.min(waited));
            add(5 + need as usize, 1);
        }
        self.join.join_front();
    }

    /// A range of `shadow`'s copy is about to be given to shaders
    /// ([`Batch::flush_one`]): a need if the front pass refreshed it, and
    /// joined late its item is joined.
    pub(super) fn need_copy(&mut self, shadow: &Arc<crate::shadow::Shadow>) {
        let Some(&item) = self.join.items.get(&(Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        if let Some((since, waited)) = self.join.window.take() {
            let window = since.elapsed().as_nanos() as u64;
            add(3, window);
            add(4, window.min(waited));
            add(5 + Need::Shader as usize, 1);
        }
        self.join.front.join_item(item);
    }

    /// Joined late, before a full flush: the front pass, whole.
    pub(super) fn join_front(&mut self) {
        self.join.join_front();
    }

    /// The submission's last flush ([`Batch::flush`]), its textures' wait
    /// noted for [`Batch::snapshots_took`].
    pub(super) fn last_flush(&mut self) {
        self.join.last = true;
        self.flush();
        self.join.last = false;
    }

    /// In [`Batch::refresh_textures`]: its pass waited `waited_ns` for the
    /// helpers.
    pub(super) fn textures_waited(&mut self, waited_ns: u64) {
        if self.join.last {
            self.join.last_waited = Some(waited_ns);
        }
    }

    /// The snapshots after the last flush took `ns`.
    pub(super) fn snapshots_took(&mut self, ns: u64) {
        if let Some(waited) = self.join.last_waited.take() {
            add(10, 1);
            add(11, waited);
            add(12, ns);
            add(13, ns.min(waited));
        }
    }

    /// Joined late, the end of the steps: the front pass joined; the buffers'
    /// refreshes left done; the textures due begun, `snapshots` taken beside
    /// them and the textures joined; then `ask_end` (the submission's asking
    /// ends). Nothing between the textures' beginning and their join opens or
    /// closes an asking: each sees the submission's, or none and asks itself.
    pub(super) fn finish_late(&mut self, snapshots: impl FnOnce(), ask_end: impl FnOnce()) {
        self.join.join_front();
        self.flush_buffers();
        let due = std::mem::take(&mut self.due);
        #[cfg(test)]
        let extra = std::mem::take(&mut self.join.test_textures);
        #[cfg(not(test))]
        let extra: Vec<Arc<dyn Fn() + Send + Sync>> = Vec::new();
        let n = due.len() + extra.len();
        if n < 2 || !super::wide_textures() {
            due.iter().for_each(|staging| staging.refresh());
            extra.iter().for_each(|work| work());
            snapshots();
            ask_end();
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        let counted: Arc<[AtomicU64; 2]> = Arc::new([AtomicU64::new(0), AtomicU64::new(0)]);
        let items = counted.clone();
        let mut pass = Pass::begin(n, move |i| {
            let started = std::time::Instant::now();
            match due.get(i) {
                Some(staging) => staging.refresh(),
                None => extra[i - due.len()](),
            }
            items[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        });
        snapshots();
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pass.join()));
        joined(&pass, Some(counted), 2);
        if let Err(panic) = ended {
            std::panic::resume_unwind(panic);
        }
        ask_end();
    }
}

/// The count's line, per frame, with the frame-rate line.
pub(super) fn line(frames: f64) {
    let n: [u64; 17] = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed));
    if n[0] + n[10] + n[14] == 0 {
        return;
    }
    let ms = |i: usize| n[i] as f64 / 1e6 / frames;
    let per = |i: usize| n[i] as f64 / frames;
    tracing::info!(
        "refreshes the submitting thread waits for at once, per frame (a count): in front of the lists' steps {:.1} passes, \
         {:.2} ms, {:.2} of them waiting for the helpers; the steps first needed them {:.2} ms after (at a shader write {:.1}, a \
         title write {:.1}, a step of ours {:.1}, prelude uploads {:.1}, the end {:.1}), so {:.2} ms of the waiting could be \
         overlapped; the last textures {:.1} passes, {:.2} ms waiting, then {:.2} ms of snapshots, {:.2} ms of it could be \
         overlapped; joined late (VICTORY_REFRESH_JOIN={}): {:.1} joins, {:.2} ms waiting in them, {:.2} ms of items run in them",
        per(0),
        ms(1),
        ms(2),
        ms(3),
        per(5),
        per(6),
        per(7),
        per(8),
        per(9),
        ms(4),
        per(10),
        ms(11),
        ms(12),
        ms(13),
        if late() { "late" } else { "off" },
        per(14),
        ms(15),
        ms(16),
    );
}

/// Tests: a front item of a copy held here waits at its start until let go.
#[cfg(test)]
pub(super) mod gate {
    use std::sync::{Condvar, Mutex};

    /// Copies (by address) held, and whether an item of one is waiting.
    static HELD: Mutex<Vec<(usize, bool)>> = Mutex::new(Vec::new());
    static MOVED: Condvar = Condvar::new();

    /// Holds `key` until [`release`], or until what this returns is dropped:
    /// a test that fails while it holds an item lets it go, so the pass's
    /// `Drop` (which waits for the items running) does not wait for ever.
    pub(in crate::host) fn hold(key: usize) -> Held {
        HELD.lock().unwrap_or_else(|e| e.into_inner()).push((key, false));
        Held(key)
    }

    pub(in crate::host) struct Held(usize);

    impl Drop for Held {
        fn drop(&mut self) {
            release(self.0);
        }
    }

    pub(in crate::host) fn release(key: usize) {
        HELD.lock().unwrap_or_else(|e| e.into_inner()).retain(|h| h.0 != key);
        MOVED.notify_all();
    }

    /// In an item: waits while `key` is held.
    pub(in crate::host) fn at(key: usize) {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(h) = held.iter_mut().find(|h| h.0 == key) {
            h.1 = true;
            MOVED.notify_all();
        }
        while held.iter().any(|h| h.0 == key) {
            held = MOVED.wait(held).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Returns once an item of `key` waits at [`at`].
    pub(in crate::host) fn entered(key: usize) {
        let mut held = HELD.lock().unwrap_or_else(|e| e.into_inner());
        while !held.iter().any(|h| h.0 == key && h.1) {
            held = MOVED.wait(held).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// `release(key)` from another thread, `ms` from now.
    pub(in crate::host) fn release_in(key: usize, ms: u64) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(ms));
            release(key);
        })
    }
}

#[cfg(test)]
mod late_tests;
