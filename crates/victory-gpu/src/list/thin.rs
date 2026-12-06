//! List calls that only write down their arguments (`VICTORY_THIN=1`); what
//! they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title makes 45,000 to 60,000 list calls a frame. Each was
//! translated inside the call, 3.5 us of it, 160 to 190 ms of processor time a
//! frame on the title's five recording threads; its own code between the calls
//! is a tenth of that. Nothing else of the title's frame could go on
//! meanwhile: recording took 55 of 65 ms, and behind it the card stood idle
//! for half the frame (timeline waits-3). On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a list
//! of ours ([`Recording::back`]) that the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), several
//! lists at a time. A submission goes into the line of submissions
//! (`crate::queue::behind`) as it was made, by the recordings' names; the
//! thread that serves the line goes on with it when they are translated.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the card of the console looks at when the list runs (descriptor heaps,
//! constants, upload memory, indirect arguments): it must stay as it is until
//! the list has run, and no fence behind the list is set before. What D3D12
//! reads at the call is copied at the call: the arrays and structures passed,
//! and the render target and depth views, whose slots may be written again
//! right after. Objects named (pipelines, resources) must live until the list
//! has run; a recording the title resets or releases without submitting it is
//! not run any further.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::descriptor::RtvRecord;
use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads.
const CHUNK: usize = 1024;

/// Whether list calls are only written down (`VICTORY_THIN=1`; needs the line
/// of submissions, which it turns on).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wanted() && crate::host::host().is_some() && crate::queue::line_on() && {
            start();
            true
        }
    })
}

/// Whether it is asked for.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_THIN").is_some_and(|v| v == "1"))
}

/// What a title list keeps: the recording being written and the words of it
/// not handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    closed: bool,
    submitted: bool,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Lets go of the recording there is: one never submitted is not run any
    /// further.
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        self.words.clear();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        self.recording = Some(Arc::new(Recording::new(kind)));
        self.closed = false;
        self.submitted = false;
        self.put(RESET, &[pipeline as u64]);
    }

    #[inline]
    fn put(&mut self, op: u64, args: &[u64]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        push_call(&mut self.words, op, args);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        push_call_with(&mut self.words, op, args, blobs);
        if self.words.len() >= CHUNK {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        let fresh = held(&WORDS).pop().unwrap_or_else(|| Vec::with_capacity(CHUNK + 256));
        let words = std::mem::replace(&mut self.words, fresh);
        CHUNKS.fetch_add(1, Relaxed);
        if schedule(&READY, recording, words) {
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        if self.closed {
            return;
        }
        self.put(CLOSE, &[]);
        self.closed = true;
        self.hand_over();
    }
}

/// Appends a call to `words`: its first word `op` with the number of words
/// after it from bit 16, then `args`.
#[inline]
fn push_call(words: &mut Vec<u64>, op: u64, args: &[u64]) {
    words.push(op | (args.len() as u64) << 16);
    words.extend_from_slice(args);
}

/// [`push_call`] of some words and then the bytes of some things.
fn push_call_with(words: &mut Vec<u64>, op: u64, args: &[u64], blobs: &[&[u8]]) {
    let at = words.len();
    words.push(0);
    words.extend_from_slice(args);
    for blob in blobs {
        let from = words.len();
        words.resize(from + blob.len().div_ceil(8), 0);
        // SAFETY: the words just made hold the bytes; plain data.
        unsafe { std::ptr::copy_nonoverlapping(blob.as_ptr(), words.as_mut_ptr().add(from).cast(), blob.len()) };
    }
    let len = (words.len() - at - 1) as u64;
    words[at] = op | len << 16;
}

/// Puts `words` behind what `recording` has; whether that gave it its one
/// ticket in `ready` (it had none: it is neither there nor being
/// translated). Under `inner`, so a thread that finds no more words and gives
/// the ticket back ([`take_chunk`]) cannot miss these.
fn schedule(ready: &Mutex<Ready>, recording: &Arc<Recording>, words: Vec<u64>) -> bool {
    let schedule = {
        let mut inner = held(&recording.inner);
        inner.chunks.push_back(words);
        !std::mem::replace(&mut inner.scheduled, true)
    };
    if schedule {
        let mut ready = held(ready);
        if recording.priority.load(Acquire) {
            ready.fifo.push_front(recording.clone());
        } else {
            ready.fifo.push_back(recording.clone());
        }
    }
    schedule
}

/// The next words of a recording to translate; none left: its ticket is
/// given back (under `inner`, as [`schedule`] takes it).
fn take_chunk(inner: &mut Inner) -> Option<Vec<u64>> {
    let chunk = inner.chunks.pop_front();
    if chunk.is_none() {
        inner.scheduled = false;
    }
    chunk
}

/// Streams' memory to use again.
static WORDS: Mutex<Vec<Vec<u64>>> = Mutex::new(Vec::new());
/// Recordings with words to translate.
static READY: Mutex<Ready> = Mutex::new(Ready::new());
static WORK: Condvar = Condvar::new();

/// (`VICTORY_THIN_HEAD_FIRST=1`, default off) Whether a free translating
/// thread takes a recording that the oldest submission of the line waits for
/// before the others that are ready (see [`Ready::take`]).
pub(crate) fn head_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = wanted() && std::env::var_os("VICTORY_THIN_HEAD_FIRST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("recordings the line's oldest submission waits for are translated first (VICTORY_THIN_HEAD_FIRST=1)");
        }
        on
    })
}

/// (`VICTORY_THIN_HEAD_BOOST=1` with [`head_first`], default off) Whether a
/// thread translating such a recording does so at the highest priority, until
/// it has translated what there is of it.
fn head_boost() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = head_first() && std::env::var_os("VICTORY_THIN_HEAD_BOOST").is_some_and(|v| v == "1");
        if on {
            tracing::info!("and at the highest priority (VICTORY_THIN_HEAD_BOOST=1)");
        }
        on
    })
}

/// The most recordings a hint names.
const HINT_MOST: usize = 16;

/// Recordings with words to translate, each once ([`Inner::scheduled`] is its
/// ticket), and which of them the line waits for first.
struct Ready {
    fifo: VecDeque<Arc<Recording>>,
    hint: Hint,
}

/// (`VICTORY_THIN_HEAD_FIRST`) Recordings, by address, of the oldest
/// submission of the line whose lists are not translated yet, as the line's
/// thread saw them last. Only an order of preference: an address is never
/// looked through, and one that is stale (translated, gone, or used again by
/// another recording) at worst has a recording taken a little early.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Hint {
    /// What it was made of ([`hint_key`]; 0: no hint).
    key: u64,
    ids: [usize; HINT_MOST],
    len: usize,
}

impl Hint {
    const NONE: Hint = Hint { key: 0, ids: [0; HINT_MOST], len: 0 };

    fn names(&self, recording: &Arc<Recording>) -> bool {
        self.ids[..self.len].contains(&(Arc::as_ptr(recording) as usize))
    }
}

/// How a recording was taken out of [`Ready`] (its place in [`HEAD_STATS`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Took {
    /// The first in line, not one the hint names.
    Fifo,
    /// One the hint names, which was first in line anyway.
    HintedFirst,
    /// One the hint names, before others in line.
    HintedAhead,
}

impl Took {
    fn counted(self) {
        HEAD_STATS[self as usize].fetch_add(1, Relaxed);
    }
}

impl Ready {
    const fn new() -> Self {
        Ready { fifo: VecDeque::new(), hint: Hint::NONE }
    }

    /// The recording a free thread translates next: with `head_first`, the
    /// first in line that the hint names, else the first in line. Nothing
    /// but the order changes: each recording is here once, and whoever takes
    /// it translates it alone until it gives its ticket back.
    fn take(&mut self, head_first: bool) -> Option<(Arc<Recording>, Took)> {
        if head_first && self.hint.len > 0 {
            let hint = &self.hint;
            if let Some(at) = self.fifo.iter().position(|r| hint.names(r)) {
                let took = if at == 0 { Took::HintedFirst } else { Took::HintedAhead };
                return self.fifo.remove(at).map(|r| (r, took));
            }
        }
        self.fifo.pop_front().map(|r| (r, Took::Fifo))
    }
}

/// What a hint of the recordings of the line's entry `number` is made of: the
/// entry and how many of them are not translated yet (a hint is made again
/// when either changes).
fn hint_key(number: u64, left: usize) -> u64 {
    (number.wrapping_add(1) << 16) | left.min(0xffff) as u64
}

/// The hint made of `recordings` not translated yet (the first
/// [`HINT_MOST`]), for the line's entry `number`.
fn hint_of(number: u64, recordings: &[Arc<Recording>]) -> Hint {
    let mut hint = Hint::NONE;
    let mut left = 0;
    for r in recordings.iter().filter(|r| !r.done()) {
        if hint.len < HINT_MOST {
            hint.ids[hint.len] = Arc::as_ptr(r) as usize;
            hint.len += 1;
        }
        left += 1;
    }
    if hint.len > 0 {
        hint.key = hint_key(number, left);
    }
    hint
}

/// The key of the hint in [`READY`] (only the line's thread changes it).
static HINTED: AtomicU64 = AtomicU64::new(0);

/// (`VICTORY_THIN_HEAD_FIRST`) The line's oldest submission whose lists are
/// not translated, entry `number`, waits for `recordings` (`None`: no
/// submission waits for lists). By the line's thread, with no lock of the
/// line held; it takes [`READY`]'s lock only when the hint changes, and calls
/// nothing while it holds it.
pub(crate) fn hint_head(head: Option<(u64, &[Arc<Recording>])>) {
    let hint = match head {
        Some((number, recordings)) => {
            let left = recordings.iter().filter(|r| !r.done()).count();
            if left == 0 {
                Hint::NONE
            } else if HINTED.load(Relaxed) == hint_key(number, left) {
                return;
            } else {
                hint_of(number, recordings)
            }
        }
        None => Hint::NONE,
    };
    if HINTED.load(Relaxed) == hint.key {
        return;
    }
    held(&READY).hint = hint;
    HINTED.store(hint.key, Relaxed);
    if hint.key != 0 {
        HEAD_STATS[HINTS].fetch_add(1, Relaxed);
    }
}

/// (`VICTORY_THIN_HEAD_FIRST`) Since the last line of the log: recordings
/// taken ([`Took`]: first in line and not hinted, hinted and first in line,
/// hinted ahead of others); hints made; recordings translated at the highest
/// priority (`VICTORY_THIN_HEAD_BOOST`).
static HEAD_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const HINTS: usize = 3;
const BOOSTED: usize = 4;

/// (`VICTORY_THIN_HEAD_BOOST`) This thread at the highest priority while it
/// is held; at its priority before again when it is dropped (unwinding too).
struct Boost(Option<i32>);

impl Boost {
    fn new() -> Self {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
        };
        /// `THREAD_PRIORITY_ERROR_RETURN` (`MAXLONG`).
        const UNKNOWN: i32 = i32::MAX;
        // SAFETY: this thread's own priority.
        let was = unsafe { GetThreadPriority(GetCurrentThread()) };
        if was != UNKNOWN
            && was < THREAD_PRIORITY_HIGHEST
            // SAFETY: as above.
            && unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) } != 0
        {
            HEAD_STATS[BOOSTED].fetch_add(1, Relaxed);
            return Boost(Some(was));
        }
        Boost(None)
    }
}

impl Drop for Boost {
    fn drop(&mut self) {
        if let Some(was) = self.0 {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
            // SAFETY: this thread's own priority, as it was.
            unsafe { SetThreadPriority(GetCurrentThread(), was) };
        }
    }
}
/// Lists of ours nobody uses, closed (matches 1+ frame working set of ~200–220 lists).
static BACKS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
const BACKS_MOST: usize = 256;

pub(crate) fn trim_backs(keep: usize) {
    let gone: Vec<usize> = {
        let mut backs = held(&BACKS);
        let n = backs.len().saturating_sub(keep);
        backs.drain(..n).collect()
    };
    for ptr in gone {
        // SAFETY: `BACKS` owns these boxed lists while spare.
        unsafe { drop(Box::from_raw(ptr as *mut List)) };
    }
}
/// Since the last line of the log: streams handed over; calls translated and
/// the microseconds that took (all threads), recordings translated, and
/// recordings let go of in the middle.
static CHUNKS: AtomicU64 = AtomicU64::new(0);
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// One recording of a title list: what was written of it and not translated
/// yet, and the list of ours it goes to.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    moved: Condvar,
    abandoned: AtomicBool,
    /// An already-submitted recording may move up in the FIFO with THIN_PRIO.
    priority: AtomicBool,
}

#[derive(Default)]
struct Inner {
    chunks: VecDeque<Vec<u64>>,
    /// Streams translated (commands may name places in them until the end).
    kept: Vec<Vec<u64>>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// That list was closed by the stream.
    closed: bool,
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::default(),
            done: AtomicBool::new(false),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            priority: AtomicBool::new(false),
        }
    }

    pub(crate) fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Waits until it is translated.
    pub(crate) fn wait(&self) {
        let mut inner = held(&self.inner);
        while !self.done() {
            inner = self.moved.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The list of ours it went to (null: it was never begun).
    pub(crate) fn back(&self) -> This {
        held(&self.inner).back as This
    }

    /// Translates what there is.
    fn run(&self, worker_id: usize) {
        let rec_began = crate::draw::thin_split_on().then(std::time::Instant::now);
        let mut rec_us = 0u64;
        loop {
            let (chunk, back) = {
                let mut inner = held(&self.inner);
                let Some(chunk) = take_chunk(&mut inner) else {
                    if rec_began.is_some() && rec_us > 0 {
                        WORKER_US[worker_id.min(7)].fetch_add(rec_us, Relaxed);
                        MAX_REC_US.fetch_max(rec_us, Relaxed);
                    }
                    return;
                };
                if inner.back == 0 {
                    inner.back = back_list(self.kind) as usize;
                }
                (chunk, inner.back as This)
            };
            let began = std::time::Instant::now();
            let (calls, closed) = translate(back, &chunk, || self.abandoned.load(Acquire));
            let dt_us = began.elapsed().as_micros() as u64;
            STATS[0].fetch_add(calls, Relaxed);
            STATS[1].fetch_add(dt_us, Relaxed);
            rec_us += dt_us;
            let mut inner = held(&self.inner);
            inner.kept.push(chunk);
            if closed {
                inner.closed = true;
                let kept = std::mem::take(&mut inner.kept);
                self.done.store(true, Release);
                self.moved.notify_all();
                drop(inner);
                give_back(kept);
                STATS[2].fetch_add(1, Relaxed);
                crate::queue::line_moved();
            }
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        give_back(inner.chunks.drain(..).chain(std::mem::take(&mut inner.kept)).collect());
        if inner.back != 0 {
            if !inner.closed {
                // Left in the middle.
                STATS[3].fetch_add(1, Relaxed);
                super::close(inner.back as This);
            }
            let mut backs = held(&BACKS);
            if backs.len() < BACKS_MOST {
                backs.push(inner.back);
            } else {
                drop(backs);
                // SAFETY: `inner.back` is owned by this recording once dropped.
                unsafe { drop(Box::from_raw(inner.back as *mut List)) };
            }
        }
    }
}

fn give_back(streams: Vec<Vec<u64>>) {
    let mut words = held(&WORDS);
    for mut s in streams {
        if words.len() < 1024 && s.capacity() <= 16 * CHUNK {
            s.clear();
            words.push(s);
        }
    }
}

/// A list of ours, closed.
fn back_list(kind: u32) -> This {
    if let Some(back) = held(&BACKS).pop() {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    let list: This = Box::into_raw(super::boxed(kind, std::ptr::null(), false)).cast_const().cast();
    super::close(list);
    list
}

fn start() {
    let default_threads = std::thread::available_parallelism()
        .map_or(4, |n| (n.get() / 2).clamp(3, 8));
    let threads = std::env::var("VICTORY_THIN_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default_threads)
        .clamp(1, 32);
    for i in 0..threads {
        let worker = move || {
            crate::cores::keep_many_on_fast_cores("victory-list");
            crate::queue::no_drain_here();
            let (head_first, boost) = (head_first(), head_boost());
            loop {
                let (recording, took) = {
                    let mut ready = held(&READY);
                    loop {
                        match ready.take(head_first) {
                            Some(r) => break r,
                            None => ready = WORK.wait(ready).unwrap_or_else(|e| e.into_inner()),
                        }
                    }
                };
                if head_first {
                    took.counted();
                }
                // (Dropped once the recording is left, also when it panics.)
                let _boost = (boost && took != Took::Fifo).then(Boost::new);
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| recording.run(i))).is_err() {
                    crate::host::fail(format_args!("a thread that translates lists panicked"));
                }
            }
        };
        if let Err(e) = std::thread::Builder::new().name(format!("victory-list-{i}")).spawn(worker) {
            tracing::warn!(error = %e, "a thread less to translate lists");
        }
    }
    tracing::info!(threads, "list calls are written down and translated by threads of ours (VICTORY_THIN=1)");
}

/// With THIN_PRIO, move submitted recordings ahead of unsubmitted work.
/// HEAD_FIRST can still select an older lane head ahead of this FIFO order.
fn prioritize_ready(ready: &mut Ready, recordings: &[Arc<Recording>]) {
    for recording in recordings {
        recording.priority.store(true, Release);
    }
    for recording in recordings.iter().rev() {
        if recording.done() {
            continue;
        }
        if let Some(at) = ready.fifo.iter().position(|item| Arc::ptr_eq(item, recording))
            && at > 0
            && let Some(item) = ready.fifo.remove(at)
        {
            ready.fifo.push_front(item);
        }
    }
}

/// The recordings of submitted lists, in order (one that was not begun is left
/// out).
pub(crate) fn submitted(lists: &[This]) -> Arc<[Arc<Recording>]> {
    let recordings: Arc<[Arc<Recording>]> = lists
        .iter()
        .filter(|l| !l.is_null())
        .filter_map(|&l| {
            // SAFETY: the title passes its lists, which nobody records into now.
            let front = unsafe { &mut (*l.cast_mut().cast::<List>()).thin };
            front.close();
            front.submitted = true;
            front.recording.clone()
        })
        .collect();
    if crate::host::thin_prio() && !recordings.is_empty() {
        prioritize_ready(&mut held(&READY), &recordings);
    }
    recordings
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !wanted() || !on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64 / frames).collect();
    tracing::info!(
        "list calls translated by threads of ours per frame (VICTORY_THIN): {:.0} in {:.1} ms (all threads), {:.1} lists, {:.1} pieces; left in the middle {:.2}",
        s[0],
        s[1] / 1000.0,
        s[2],
        CHUNKS.swap(0, Relaxed) as f64 / frames,
        s[3]
    );
    if head_first() {
        let h = HEAD_STATS.each_ref().map(|s| s.swap(0, Relaxed) as f64 / frames);
        tracing::info!(
            "recordings taken by threads of ours per frame (VICTORY_THIN_HEAD_FIRST): {:.1} the line's oldest submission waits for ({:.1} of them ahead of others in line), {:.1} in the line's order; {:.1} hints; {:.1} at the highest priority (VICTORY_THIN_HEAD_BOOST)",
            h[Took::HintedFirst as usize] + h[Took::HintedAhead as usize],
            h[Took::HintedAhead as usize],
            h[Took::Fifo as usize],
            h[HINTS],
            h[BOOSTED],
        );
    }
    crate::draw::thin_split_line(frames);
}

#[inline]
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time.
    unsafe { &mut (*this.cast_mut().cast::<List>()).thin }
}

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64, This);
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title calls,
/// and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            front(this).put(Plain::$op as u64, &[$(Word::word($a)),*]);
        })*
        /// Whether `op` was one of them; done on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(n if n == Plain::$op as u64 => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    COMPUTE_TABLE compute_table = state::compute_table, (slot: u32, handle: u64);
    GRAPHICS_TABLE graphics_table = state::graphics_table, (slot: u32, handle: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64, flags: u32);
    SYNC sync = super::sync, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
/// Work of ours (`super::external`), boxed.
const EXTERNAL: u64 = after(17);
const SET_MARKER: u64 = after(18);
const BEGIN_EVENT: u64 = after(19);
const END_EVENT: u64 = after(20);

/// Writes down work of ours at this place of a title list's stream
/// ([`super::external`]); gives it back if the list is not written down.
pub(super) fn put_external(this: This, work: super::External) -> Result<(), super::External> {
    if !wanted() || !on() {
        return Err(work);
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return Err(work);
    }
    front.put(EXTERNAL, &[Box::into_raw(Box::new(work)) as u64]);
    Ok(())
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A view's record as it is now (zeros for no view), so that its slot may be
/// written again: the copy stands for the handle.
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a descriptor slot the title passes (they are larger).
        unsafe {
            std::ptr::copy_nonoverlapping(handle as *const u8, words.as_mut_ptr().cast(), size_of::<RtvRecord>())
        };
    }
    words
}
const RECORD: usize = size_of::<RtvRecord>().div_ceil(8);

extern "system" fn list_close(this: This) -> HRESULT {
    front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}
/// `UINT` size and alignment, as in `super::allocate_upload`.
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let front = front(this);
    if front.closed || front.recording.is_none() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    front.put(UPLOAD, &[Box::into_raw(Box::new(block)) as u64]);
    place
}
/// The title's marker or event begin, with `VICTORY_TITLE_EVENTS=1`,
/// `VICTORY_PIX_MARKERS=1`, or `VICTORY_DUMP_GRAPH` active: its metadata and
/// its data, copied now.
fn event(this: This, op: u64, metadata: u32, data: *const u8, size: u32) {
    if crate::title_events::on() {
        let (metadata, data) = crate::title_events::given(metadata, data, size);
        front(this).put_with(op, &[u64::from(metadata), data.len() as u64], &[&*data]);
    } else if crate::pix::on() || crate::graph_dump::on() {
        let len = if data.is_null() { 0 } else { (size as usize).min(64 * 1024) };
        front(this).put_with(op, &[u64::from(metadata), len as u64], &[bytes_of(data, len)]);
    }
}
extern "system" fn set_marker(this: This, metadata: u32, data: *const u8, size: u32) {
    event(this, SET_MARKER, metadata, data, size);
}
extern "system" fn begin_event(this: This, metadata: u32, data: *const u8, size: u32) {
    event(this, BEGIN_EVENT, metadata, data, size);
}
extern "system" fn end_event(this: This) {
    if crate::title_events::on() || crate::pix::on() || crate::graph_dump::on() {
        front(this).put(END_EVENT, &[]);
    }
}

/// The `len` bytes a stream holds from word `from` on (fewer if it ends).
fn bytes_at(w: &[u64], from: usize, len: usize) -> &[u8] {
    let words = w.get(from..).unwrap_or(&[]);
    // SAFETY: inside the stream's words; plain data.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), len.min(words.len() * 8)) }
}
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        front(this).put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}
extern "system" fn barrier_groups(this: This, count: u32, _groups: *const u8) {
    front(this).put(BARRIER_GROUPS, &[u64::from(count)]);
}
extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}
extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, count as usize)],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views of 128 bytes.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let boxed = !source_box.is_null();
    front(this).put_with(
        COPY_TEXTURE,
        &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

/// (`VICTORY_THIN_SPLIT=1`) Per-category nanosecond breakdown inside `list::thin::translate`:
/// `[0] run_plain`, `[1] barrier`, `[2] state (vp/sc/blend/heaps/const/ib/vb/rt)`,
/// `[3] reset_close`, `[4] clear_copy`, `[5] other (upload/ext/events)`.
static OPS_SPLIT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static WORKER_US: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
static MAX_REC_US: AtomicU64 = AtomicU64::new(0);

pub(crate) fn ops_split_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let ms = |i: usize| OPS_SPLIT[i].swap(0, Relaxed) as f64 / (frames * 1_000_000.0);
    let wms = |i: usize| WORKER_US[i].swap(0, Relaxed) as f64 / (frames * 1_000.0);
    let max_rec = MAX_REC_US.swap(0, Relaxed) as f64 / 1_000.0;
    tracing::info!(
        "thin ops per frame (VICTORY_THIN_SPLIT=1, all threads): run_plain {:.2} ms, barrier {:.2} ms, state {:.2} ms, reset_close {:.2} ms, clear_copy {:.2} ms, other {:.2} ms; workers [{:.1}, {:.1}, {:.1}, {:.1}] ms, max_rec {:.2} ms",
        ms(0),
        ms(1),
        ms(2),
        ms(3),
        ms(4),
        ms(5),
        wms(0),
        wms(1),
        wms(2),
        wms(3),
        max_rec,
    );
}

/// Makes the calls of a stream on `list`: how many, and whether the last one
/// closed it. Once `left` says so only what must not be lost is done.
fn translate(list: This, stream: &[u64], left: impl Fn() -> bool) -> (u64, bool) {
    let (mut i, mut calls, mut closed) = (0, 0, false);
    let mut skip = left();
    let split = crate::draw::thin_split_on();
    let mut ops_ns = [0u64; 6];
    while i < stream.len() {
        let t_op = split.then(std::time::Instant::now);
        let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
        let w = &stream[i + 1..i + 1 + len];
        i += 1 + len;
        calls += 1;
        if calls % 64 == 0 {
            skip = left();
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let block = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            // SAFETY: a list of ours.
            let uploads = unsafe { &(*list.cast::<List>()).uploads };
            held(uploads).push(block);
            if let Some(t) = t_op {
                ops_ns[5] += t.elapsed().as_nanos() as u64;
            }
            continue;
        }
        if op == EXTERNAL {
            // SAFETY: made by `put_external`, named once.
            let work = *unsafe { Box::from_raw(w[0] as *mut super::External) };
            // (A recording let go of drops it unrun.)
            if !skip {
                super::run_external(list, work);
            }
            if let Some(t) = t_op {
                ops_ns[5] += t.elapsed().as_nanos() as u64;
            }
            continue;
        }
        if skip && op != CLOSE && op != RESET {
            continue;
        }
        if run_plain(op, list, w) {
            if let Some(t) = t_op {
                ops_ns[0] += t.elapsed().as_nanos() as u64;
            }
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        let cat = match op {
            RESET => {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
                3
            }
            CLOSE => {
                super::close(list);
                closed = true;
                3
            }
            BARRIER => {
                super::barrier(list, n as u32, at_or(w, 1));
                1
            }
            BARRIER_GROUPS => {
                super::barrier_groups(list, n as u32, std::ptr::null());
                1
            }
            VIEWPORTS => {
                state::viewports(list, n as u32, at(w, 1, n));
                2
            }
            SCISSORS => {
                state::scissors(list, n as u32, at(w, 1, n));
                2
            }
            BLEND_FACTOR => {
                state::blend_factor(list, at(w, 1, n));
                2
            }
            HEAPS => {
                state::heaps(list, n as u32, at(w, 1, n));
                2
            }
            COMPUTE_CONSTANTS => {
                state::compute_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32);
                2
            }
            GRAPHICS_CONSTANTS => {
                state::graphics_constants(list, w[0] as u32, w[1] as u32, at(w, 2, w[1] as usize), (w[0] >> 32) as u32);
                2
            }
            INDEX_BUFFER => {
                state::index_buffer(list, at(w, 1, n));
                2
            }
            VERTEX_BUFFERS => {
                let views = if w[1] != 0 { at_or(w, 2) } else { std::ptr::null() };
                state::vertex_buffers(list, w[0] as u32, (w[0] >> 32) as u32, views);
                2
            }
            TARGETS => {
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(n) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(n) } else { 0 };
                state::targets(list, n as u32, handles.as_ptr(), 0, &depth);
                2
            }
            CLEAR_RTV => {
                super::clear_rtv(
                    list,
                    w[1..].as_ptr() as u64,
                    at_or(w, 1 + RECORD),
                    n as u32,
                    at(w, 1 + RECORD + 2, n),
                );
                4
            }
            CLEAR_DSV => {
                super::clear_dsv(
                    list,
                    w[3..].as_ptr() as u64,
                    w[1] as u32,
                    Word::unword(w[2]),
                    (w[1] >> 32) as u8,
                    n as u32,
                    at(w, 3 + RECORD, n),
                );
                4
            }
            COPY_TEXTURE => {
                let step = size_of::<CopyLocation>().div_ceil(8);
                let boxed = (w[1] >> 32) as usize;
                super::copy_texture_region(
                    list,
                    at_or(w, 2),
                    w[0] as u32,
                    (w[0] >> 32) as u32,
                    w[1] as u32,
                    at_or(w, 2 + step),
                    at(w, 2 + 2 * step, boxed),
                );
                4
            }
            SET_MARKER => {
                super::title_marker(list, w[0] as u32, bytes_at(w, 2, w[1] as usize));
                5
            }
            BEGIN_EVENT => {
                super::title_begin(list, w[0] as u32, bytes_at(w, 2, w[1] as usize));
                5
            }
            END_EVENT => {
                super::end_event(list);
                5
            }
            _ => 5,
        };
        if let Some(t) = t_op {
            ops_ns[cat] += t.elapsed().as_nanos() as u64;
        }
    }
    if split {
        for (slot, ns) in OPS_SPLIT.iter().zip(ops_ns) {
            if ns > 0 {
                slot.fetch_add(ns, Relaxed);
            }
        }
    }
    (calls, closed)
}

/// The table of a list whose calls are written down: that of the others with
/// the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 53] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_view as *const ()),
    (44, graphics_view as *const ()),
    (45, compute_view as *const ()),
    (46, graphics_view as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (56, set_marker as *const ()),
    (57, begin_event as *const ()),
    (58, end_event as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, list_reset_x as *const ()),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thin_prio_hoists_submitted_recordings_without_overriding_the_lane_head() {
        let oldest = Arc::new(Recording::new(0));
        let submitted_first = Arc::new(Recording::new(0));
        let submitted_second = Arc::new(Recording::new(0));
        let finished = Arc::new(Recording::new(0));
        finished.done.store(true, Release);

        let mut ready = Ready::new();
        ready.fifo.extend([oldest.clone(), submitted_second.clone(), finished.clone(), submitted_first.clone()]);
        prioritize_ready(&mut ready, &[submitted_first.clone(), finished.clone(), submitted_second.clone()]);
        assert!(submitted_first.priority.load(Acquire));
        assert!(submitted_second.priority.load(Acquire));
        assert!(!oldest.priority.load(Acquire));
        assert!(Arc::ptr_eq(&ready.fifo[0], &submitted_first));
        assert!(Arc::ptr_eq(&ready.fifo[1], &submitted_second));
        assert!(Arc::ptr_eq(&ready.fifo[3], &finished));

        ready.hint = hint_of(0, std::slice::from_ref(&oldest));
        let (recording, took) = ready.take(true).unwrap();
        assert!(Arc::ptr_eq(&recording, &oldest));
        assert_eq!(took, Took::HintedAhead);
        assert!(Arc::ptr_eq(&ready.take(false).unwrap().0, &submitted_first));
    }

    /// Every method of the tables that records is written down too: what is
    /// left in both tables alike records nothing.
    #[test]
    fn every_recording_method_is_written_down() {
        const NOTHING: [usize; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 28, 29, 33, 34, 73, 99, 124];
        let mine: Vec<usize> = MINE.iter().map(|m| m.0).collect();
        for (slot, _) in METHODS.iter().chain(MORE_METHODS.iter()) {
            assert!(mine.contains(slot) != NOTHING.contains(slot), "slot {slot}");
        }
        for &slot in &mine {
            assert!(
                METHODS.iter().chain(MORE_METHODS.iter()).any(|m| m.0 == slot),
                "slot {slot} is written down and not there"
            );
        }
    }

    /// Arguments come out of a stream as they went in.
    #[test]
    fn a_stream_gives_back_what_was_written() {
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, Word::word(-7i32), 5]);
        let viewport = [1.0f32, 2.0, 3.0, 4.0, 0.0, 1.0];
        f.put_with(VIEWPORTS, &[1], &[bytes_of(viewport.as_ptr(), 6)]);
        f.put_with(COMPUTE_CONSTANTS, &[4 | 2 << 32, 3], &[bytes_of([7u32, 8, 9].as_ptr(), 3)]);
        let s = std::mem::take(&mut f.words);
        assert_eq!((s[0] & 0xffff, s[0] >> 16), (Plain::DRAW_INDEXED as u64, 5));
        assert_eq!(<i32 as Word>::unword(s[4]), -7);
        let w = &s[6..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16, w[1]), (VIEWPORTS, 4, 1));
        // SAFETY: what was written just now.
        assert_eq!(unsafe { *at::<[f32; 6]>(&w[1..], 1, 1) }, viewport);
        let w = &w[5..];
        assert_eq!((w[0] & 0xffff, w[0] >> 16), (COMPUTE_CONSTANTS, 4));
        // SAFETY: as above.
        assert_eq!(unsafe { *at::<[u32; 3]>(&w[1..], 2, 3) }, [7, 8, 9]);
        assert!(at::<u32>(&w[1..], 2, 0).is_null());
    }

    /// Work of ours written down in a stream is taken out of it once: run
    /// on the list the stream is translated on, or dropped unrun when the
    /// recording was let go of (or there is no host list).
    #[test]
    fn external_work_is_taken_out_once() {
        use std::sync::atomic::AtomicUsize;
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Relaxed);
            }
        }
        let dropped = Arc::new(AtomicUsize::new(0));
        let ran = Arc::new(AtomicUsize::new(0));
        let make = || -> super::super::External {
            let guard = Counted(dropped.clone());
            let ran = ran.clone();
            Box::new(move |_| {
                let _kept = &guard;
                ran.fetch_add(1, Relaxed);
                true
            })
        };
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        f.put(Plain::TOPOLOGY as u64, &[4]);
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        let (calls, closed) = translate(std::ptr::null(), &s, || true);
        assert_eq!((calls, closed), (3, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 2));
        // Not let go of, but without a host list behind it: dropped unrun.
        f.put(EXTERNAL, &[Box::into_raw(Box::new(make())) as u64]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(std::ptr::null(), &s, || false), (1, false));
        assert_eq!((ran.load(Relaxed), dropped.load(Relaxed)), (0, 3));
        f.recording = None;
    }

    /// With `VICTORY_PASS_EVENTS=1` (`crate::pass_events`): the list of ours
    /// a recording is translated on has the title's event from the stream's
    /// reset to its close, and to the close a recording let go of in the
    /// middle gets; every event begun is ended.
    #[test]
    fn a_translated_recording_pairs_the_titles_event() {
        if crate::host::host().is_none() {
            eprintln!("SKIPPED a_translated_recording_pairs_the_titles_event: no host GPU (run with VICTORY_WARP=1 VICTORY_D3D12_WARP=1)");
            return;
        }
        let _on = crate::pass_events::tests::force(1);
        let back = back_list(0);
        let open = || super::super::host_list_held(back).expect("a host list").events.is_open();
        assert!(!open(), "a list of ours, closed");
        let [begun, ended] = crate::pass_events::tests::counted();
        assert_eq!(begun, ended, "made and closed");
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(RESET, &[0]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(back, &s, || false), (1, false));
        assert!(open(), "the title's event after the reset");
        f.put(CLOSE, &[]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(back, &s, || false), (1, true));
        assert!(!open(), "the title's event after the close");
        let [begun, ended] = crate::pass_events::tests::counted();
        assert!(begun >= 1 && begun == ended, "a recording: {begun} begun, {ended} ended");
        f.put(RESET, &[0]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(back, &s, || true), (1, false));
        assert!(open(), "the title's event after a reset let go of");
        let _ = super::super::close(back);
        assert!(!open(), "the title's event after the close of one let go of");
        let [begun, ended] = crate::pass_events::tests::counted();
        assert!(begun >= 1 && begun == ended, "a recording let go of: {begun} begun, {ended} ended");
        f.recording = None;
        held(&BACKS).push(back as usize);
    }

    /// With `VICTORY_PASS_EVENTS=2`: a translated recording's counts are its
    /// calls, and a run under a pipeline ends with the list, closed by the
    /// stream or let go of in the middle.
    #[test]
    fn a_translated_recording_counts_its_calls_and_ends_its_run() {
        if crate::host::host().is_none() {
            eprintln!("SKIPPED a_translated_recording_counts_its_calls_and_ends_its_run: no host GPU (run with VICTORY_WARP=1 VICTORY_D3D12_WARP=1)");
            return;
        }
        let _level = crate::pass_events::tests::force(2);
        let back = back_list(0);
        let host = || super::super::host_list_held(back).expect("a host list");
        crate::pass_events::tests::begun();
        let mut f = Front::default();
        f.recording = Some(Arc::new(Recording::new(0)));
        f.put(RESET, &[0]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(back, &s, || false), (1, false));
        host().events.pipeline(&host().list, false, "[vs 0123456789abcdef]");
        let uav = || super::super::Barrier { kind: 1, flags: 0, first: std::ptr::null(), second: 0, last: 0 };
        let barriers = [uav(), uav()];
        f.put(Plain::DRAW as u64, &[3, 1, 0, 0]);
        f.put(Plain::DRAW_INDEXED as u64, &[3, 1, 0, 0, 0]);
        f.put(Plain::DISPATCH as u64, &[1, 1, 1]);
        f.put_with(BARRIER, &[2], &[bytes_of(barriers.as_ptr(), 2)]);
        f.put(Plain::EXECUTE_INDIRECT as u64, &[0, 1, 0, 0, 0, 0]);
        f.put(CLOSE, &[]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(back, &s, || false), (6, true));
        let names = crate::pass_events::tests::begun();
        assert!(names.iter().any(|n| n == "draw pso vs 0123456789abcdef"), "{names:?}");
        assert!(
            names.iter().any(|n| n.ends_with("counts: 2 draws, 1 dispatches, 1 indirect, 0 clamp passes, 2 barriers (0 ours), first draw vs 0123456789abcdef")),
            "{names:?}"
        );
        f.put(RESET, &[0]);
        let s = std::mem::take(&mut f.words);
        assert_eq!(translate(back, &s, || false), (1, false));
        host().events.pipeline(&host().list, true, "[cs fedcba9876543210]");
        let _ = super::super::close(back);
        assert!(!host().events.is_open() && !host().events.run_open(), "after the close of one let go of");
        let names = crate::pass_events::tests::begun();
        assert!(names.iter().any(|n| n.ends_with("first dispatch cs fedcba9876543210")), "{names:?}");
        f.recording = None;
        held(&BACKS).push(back as usize);
    }

    type Event = extern "system" fn(This, u32, *const u8, u32);

    /// A list's `SetMarker`, `BeginEvent` and `EndEvent` from its table
    /// (0x1c0, 0x1c8, 0x1d0 in both layouts).
    fn titles_slots(list: This) -> (Event, Event, extern "system" fn(This)) {
        use crate::object::slot;
        (slot::<Event>(list, 0x1c0), slot::<Event>(list, 0x1c8), slot::<extern "system" fn(This)>(list, 0x1d0))
    }

    /// With `VICTORY_TITLE_EVENTS=1` (`crate::title_events`): the title's
    /// marker and events go into its list's stream with their data as it was
    /// at the call, and reach the list of ours the stream is translated on
    /// in order, inside the title list's own event.
    #[test]
    fn the_titles_events_are_written_down_and_translated_in_order() {
        use crate::title_events::Tally;
        use crate::title_events::tests::{of, tallies, wide};
        if crate::host::host().is_none() {
            eprintln!("SKIPPED the_titles_events_are_written_down_and_translated_in_order: no host GPU (run with VICTORY_WARP=1 VICTORY_D3D12_WARP=1)");
            return;
        }
        let _pass = crate::pass_events::tests::force(1);
        let _title = crate::title_events::tests::force(true);
        let back = back_list(0);
        crate::pass_events::tests::begun();
        let mut title = super::super::boxed(0, std::ptr::null(), true);
        title.thin.begin(0, std::ptr::null());
        let this: This = std::ptr::from_mut(&mut *title).cast_const().cast();
        let (marker_at, begin_at, end_at) = titles_slots(this);
        let mut pass = wide("pass");
        begin_at(this, 0, pass.as_ptr(), pass.len() as u32);
        pass.fill(0xff);
        let marker = wide("mark");
        marker_at(this, 0, marker.as_ptr(), marker.len() as u32);
        end_at(this);
        end_at(this);
        let left = wide("left open");
        begin_at(this, 0, left.as_ptr(), left.len() as u32);
        title.thin.put(CLOSE, &[]);
        let s = std::mem::take(&mut title.thin.words);
        assert_eq!(translate(back, &s, || false), (7, true), "the reset, five calls and the close");
        let names = crate::pass_events::tests::begun();
        assert!(names.len() == 4 && names[0].starts_with("title: list "), "{names:?}");
        assert_eq!(names[1..], ["title's pass", "title's left open", "ours: list end"], "{names:?}");
        assert_eq!(
            crate::pass_events::tests::marks(),
            [(vec![names[0].clone(), "title's pass".to_owned()], "title's mark".to_owned())],
            "the marker, where it was called"
        );
        let t = tallies();
        assert_eq!(
            [Tally::Begun, Tally::Ended, Tally::Marked, Tally::Dropped, Tally::Closed].map(|w| of(t, w)),
            [2, 1, 1, 1, 1],
            "begun, ended, marked, dropped, closed"
        );
        title.thin.recording = None;
        held(&BACKS).push(back as usize);
    }

    /// With the switch off a list whose calls are written down writes none
    /// of the three down, as the stubs did.
    #[test]
    fn with_the_switch_off_the_titles_events_are_not_written_down() {
        let _title = crate::title_events::tests::force(false);
        let mut title = super::super::boxed(0, std::ptr::null(), true);
        title.thin.begin(0, std::ptr::null());
        let words = title.thin.words.len();
        let this: This = std::ptr::from_mut(&mut *title).cast_const().cast();
        let (marker_at, begin_at, end_at) = titles_slots(this);
        let data = crate::title_events::tests::wide("pass");
        begin_at(this, 0, data.as_ptr(), data.len() as u32);
        marker_at(this, 0, data.as_ptr(), data.len() as u32);
        end_at(this);
        assert_eq!(title.thin.words.len(), words, "only the reset");
        assert_eq!(crate::title_events::tests::tallies(), [0; 8], "counted");
        title.thin.recording = None;
    }

    /// A view's record is the one at the call, also if its slot is written
    /// again right after.
    #[test]
    fn a_target_is_the_one_at_the_call() {
        let mut slot = [0x5256_5476u64, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let kept = record(slot.as_ptr() as u64);
        std::hint::black_box(&mut slot)[1] = 99;
        assert_eq!(kept[1], 2);
        assert_eq!(record(0), [0; RECORD]);
    }

    /// (`VICTORY_THIN_HEAD_FIRST`) A hint names the recordings not translated
    /// yet, at most [`HINT_MOST`], and is made again when fewer are left; a
    /// free thread takes the first in line that it names, else the first in
    /// line; a recording is in line once whatever is handed over.
    #[test]
    fn a_hint_names_what_is_left_and_only_changes_the_order() {
        let recs: Vec<Arc<Recording>> = (0..20).map(|_| Arc::new(Recording::new(0))).collect();
        recs[1].done.store(true, Release);
        let hint = hint_of(5, &recs);
        assert_eq!(hint.len, HINT_MOST);
        assert!(!hint.names(&recs[1]), "translated");
        assert!(hint.names(&recs[0]) && hint.names(&recs[16]) && !hint.names(&recs[17]), "the first sixteen left");
        assert_eq!(hint.key, hint_key(5, 19));
        assert!(hint_key(5, 19) != hint_key(5, 18) && hint_key(5, 1) != hint_key(6, 1) && hint_key(0, 1) != 0);
        assert_eq!(hint_of(5, &recs[1..2]), Hint::NONE, "nothing left: no hint");

        let ready = Mutex::new(Ready::new());
        for r in &recs[..4] {
            assert!(schedule(&ready, r, vec![0]), "its ticket");
        }
        assert!(!schedule(&ready, &recs[2], vec![1]), "it has its ticket already");
        let mut ready = held(&ready);
        assert_eq!(ready.fifo.len(), 4);
        let mut hint = hint_of(9, &recs[2..3]);
        // A stale address (of nothing in line) is only passed over.
        hint.ids[hint.len] = 0x10;
        hint.len += 1;
        ready.hint = hint;
        let took = |ready: &mut Ready, head_first| ready.take(head_first).map(|(r, t)| (recs.iter().position(|x| Arc::ptr_eq(x, &r)), t));
        assert_eq!(took(&mut ready, false), Some((Some(0), Took::Fifo)), "the switch off: the line's order");
        assert_eq!(took(&mut ready, true), Some((Some(2), Took::HintedAhead)));
        assert_eq!(took(&mut ready, true), Some((Some(1), Took::Fifo)), "nothing hinted is left in line");
        ready.hint = hint_of(10, &recs[3..4]);
        assert_eq!(took(&mut ready, true), Some((Some(3), Took::HintedFirst)));
        assert_eq!(took(&mut ready, true), None);
        drop(ready);
        for r in &recs[..4] {
            held(&r.inner).chunks.clear();
        }
    }

    /// (`VICTORY_THIN_HEAD_FIRST`) With one thread, a recording it is
    /// translating is translated to what there is of it (never left half
    /// way), and then the one the line waits for comes before one ahead of it
    /// in line: done in fewer turns, with every chunk translated once, in
    /// order.
    #[test]
    fn what_the_line_waits_for_is_translated_next_and_nothing_is_left_half_way() {
        let run = |head_first: bool| -> Vec<(usize, u64)> {
            let ready = Mutex::new(Ready::new());
            let recs: Vec<Arc<Recording>> = (0..3).map(|_| Arc::new(Recording::new(0))).collect();
            for (i, n) in [(0, 3), (1, 4), (2, 1)] {
                for k in 0..n {
                    schedule(&ready, &recs[i], vec![k]);
                }
            }
            let (mut current, took) = held(&ready).take(head_first).expect("in line");
            assert!(Arc::ptr_eq(&current, &recs[0]) && took == Took::Fifo, "no hint yet");
            // The line now waits for recording 2.
            held(&ready).hint = hint_of(7, &recs[2..]);
            let mut done = Vec::new();
            loop {
                let i = recs.iter().position(|r| Arc::ptr_eq(r, &current)).expect("ours");
                while let Some(chunk) = take_chunk(&mut held(&current.inner)) {
                    done.push((i, chunk[0]));
                }
                match held(&ready).take(head_first) {
                    Some((next, _)) => current = next,
                    None => break,
                }
            }
            done
        };
        let first = run(true);
        let fifo = run(false);
        assert_eq!(first, [(0, 0), (0, 1), (0, 2), (2, 0), (1, 0), (1, 1), (1, 2), (1, 3)]);
        assert_eq!(fifo, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (1, 3), (2, 0)]);
        let at = |d: &[(usize, u64)]| d.iter().position(|c| c.0 == 2).expect("translated");
        assert!(at(&first) < at(&fifo));
    }

    /// (`VICTORY_THIN_HEAD_FIRST`) Fronts handing over, the line's thread
    /// making hints (some stale), and threads taking and translating, in
    /// orders of a seeded generator: each recording has one ticket, in line
    /// or with one thread, never two; words handed over always have one; and
    /// in the end every chunk is translated once, in the order it was handed
    /// over, with the switch on or off.
    #[test]
    fn hints_keep_one_translator_per_recording_and_every_chunk_in_order() {
        const RECS: usize = 6;
        const TOTAL: u64 = 5;
        for seed in 0..64u64 {
            for workers in 1..=4 {
                for head_first in [false, true] {
                    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ workers as u64;
                    let mut next = |n: usize| {
                        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                        ((x >> 33) % n as u64) as usize
                    };
                    let ready = Mutex::new(Ready::new());
                    let recs: Vec<Arc<Recording>> = (0..RECS).map(|_| Arc::new(Recording::new(0))).collect();
                    let index = |r: &Arc<Recording>| recs.iter().position(|x| Arc::ptr_eq(x, r)).expect("ours");
                    let mut written = [0u64; RECS];
                    let mut translated: Vec<Vec<u64>> = vec![Vec::new(); RECS];
                    let mut owner: Vec<Option<usize>> = vec![None; workers];
                    let mut ticks = 0;
                    loop {
                        let all_written = written.iter().all(|&n| n == TOTAL);
                        if all_written && owner.iter().all(Option::is_none) && held(&ready).fifo.is_empty() {
                            break;
                        }
                        ticks += 1;
                        assert!(ticks < 100_000, "it ends");
                        match next(5) {
                            0 | 1 if !all_written => {
                                let r = loop {
                                    let r = next(RECS);
                                    if written[r] < TOTAL {
                                        break r;
                                    }
                                };
                                schedule(&ready, &recs[r], vec![((r as u64) << 32) | written[r]]);
                                written[r] += 1;
                            }
                            2 => {
                                let some: Vec<Arc<Recording>> = recs.iter().filter(|_| next(3) == 0).cloned().collect();
                                let mut hint = if next(4) == 0 { Hint::NONE } else { hint_of(ticks, &some) };
                                if hint.len < HINT_MOST && next(2) == 0 {
                                    hint.ids[hint.len] = 0x10 + 8 * next(1000);
                                    hint.len += 1;
                                }
                                held(&ready).hint = hint;
                            }
                            _ => {
                                let w = next(workers);
                                match owner[w] {
                                    None => {
                                        let taken = held(&ready).take(head_first);
                                        if let Some((r, took)) = taken {
                                            let i = index(&r);
                                            assert!(!owner.contains(&Some(i)), "one translator per recording");
                                            assert!(head_first || took == Took::Fifo);
                                            owner[w] = Some(i);
                                        }
                                    }
                                    Some(i) => match take_chunk(&mut held(&recs[i].inner)) {
                                        Some(chunk) => {
                                            assert_eq!(chunk[0] >> 32, i as u64);
                                            translated[i].push(chunk[0] & 0xffff_ffff);
                                        }
                                        None => owner[w] = None,
                                    },
                                }
                            }
                        }
                        let fifo: Vec<usize> = held(&ready).fifo.iter().map(index).collect();
                        for i in 0..RECS {
                            let tickets = fifo.iter().filter(|&&f| f == i).count() + owner.iter().filter(|&&o| o == Some(i)).count();
                            let inner = held(&recs[i].inner);
                            assert!(tickets <= 1, "one ticket");
                            assert_eq!(inner.scheduled, tickets == 1, "the ticket is where it is");
                            assert!(inner.chunks.is_empty() || inner.scheduled, "words handed over will be translated");
                        }
                    }
                    for (i, t) in translated.iter().enumerate() {
                        assert_eq!(*t, (0..TOTAL).collect::<Vec<_>>(), "recording {i}: each once, in order");
                    }
                }
            }
        }
    }
}

/// The stream's words as `crate::microbench` times them: written as a title
/// list's calls write them, and walked call by call as [`translate`] walks
/// them, without running anything. Nothing calls it at run time.
pub(crate) mod bench {
    use super::{Plain, Word};

    pub(crate) const RESET: u64 = super::RESET;
    pub(crate) const CLOSE: u64 = super::CLOSE;
    pub(crate) const VIEWPORTS: u64 = super::VIEWPORTS;
    pub(crate) const DRAW_INDEXED: u64 = Plain::DRAW_INDEXED as u64;
    pub(crate) const GRAPHICS_TABLE: u64 = Plain::GRAPHICS_TABLE as u64;
    pub(crate) const GRAPHICS_VIEW: u64 = Plain::GRAPHICS_VIEW as u64;
    pub(crate) const DEPTH_BOUNDS: u64 = Plain::DEPTH_BOUNDS as u64;

    /// A call of plain arguments, as `Front::put` writes it.
    #[inline]
    pub(crate) fn put(words: &mut Vec<u64>, op: u64, args: &[u64]) {
        super::push_call(words, op, args);
    }

    /// A call with the bytes of things, as `Front::put_with` writes it.
    pub(crate) fn put_with(words: &mut Vec<u64>, op: u64, args: &[u64], blobs: &[&[u8]]) {
        super::push_call_with(words, op, args, blobs);
    }

    /// A float argument as its word, and back.
    pub(crate) fn float_word(v: f32) -> u64 {
        v.word()
    }
    pub(crate) fn word_float(w: u64) -> f32 {
        f32::unword(w)
    }

    /// Walks `stream` call by call as [`super::translate`] does: the calls,
    /// their argument words, and the ops and arguments folded together (so
    /// that nothing is optimized away); `None` if a call runs past the end.
    pub(crate) fn walk(stream: &[u64]) -> Option<(u64, u64, u64)> {
        let (mut i, mut calls, mut args, mut fold) = (0usize, 0u64, 0u64, 0u64);
        while i < stream.len() {
            let (op, len) = (stream[i] & 0xffff, (stream[i] >> 16) as usize);
            let w = stream.get(i + 1..i + 1 + len)?;
            i += 1 + len;
            calls += 1;
            args += len as u64;
            fold = fold.rotate_left(5) ^ op;
            for &x in w {
                fold = fold.wrapping_mul(0x100_0000_01b3) ^ x;
            }
        }
        Some((calls, args, fold))
    }
}
