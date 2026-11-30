//! The title's own markers and events on its lists, recorded on the host
//! list at the same point of the recording (`VICTORY_TITLE_EVENTS=1`; off by
//! default), so that a GPU trace names the title's passes as the title does.
//! A diagnostic.
//!
//! The list's `SetMarker`, `BeginEvent` and `EndEvent` (slots 0x1c0, 0x1c8
//! and 0x1d0 of both list layouts, `crate::list`) were stubs: each logged
//! once that it was not written and recorded nothing; a thin list's table
//! (`VICTORY_THIN=1`, `crate::list::thin`) had the same stubs. With the
//! switch:
//!
//! - each reaches the host list where the title called it, its metadata and
//!   data as given (PIX's encoded form, metadata 2, as well as text); with
//!   `VICTORY_THIN=1` it travels in the list's stream, its data copied at the
//!   call as the other calls' arrays are. Data that is not there, longer
//!   than [`MOST`] bytes or not readable is given a name of ours (metadata
//!   0) in its place, so that every begin still has its event.
//! - balance, in each host list ([`Stack`]): an end with none of the title's
//!   events open there is dropped (counted); events still open when the list
//!   closes are ended there (counted). A list cut into host lists (at a
//!   wait for a memory value, `crate::queue::cuts`, or behind a value it
//!   writes, `VICTORY_CUT_WRITES=1`; `crate::list`) ends the events open at
//!   the cut in the part before it and begins them again in the next part,
//!   as the title's list goes on (counted).
//! - beside `VICTORY_PASS_EVENTS` (`crate::pass_events`): the title's events
//!   are inside the list's own (`title: list <n>`); a run under one pipeline
//!   (`=2`) that is open at a begin or an end of the title's is ended before
//!   it and begun again after it, so a run sits inside or beside the title's
//!   events and never across one of their ends.
//! - with device-removed data kept (diagnostics, `VICTORY_D3D12_DRED=1`), a
//!   note of ours stands for each marker of the title's: the report pairs
//!   the k-th marker command of a list with its k-th note
//!   (`crate::host::HostList::title_marker`).
//! - the queue's own `SetMarker`, `BeginEvent` and `EndEvent` (slots 11 to
//!   13) are counted and dropped: the title's queues all run on one host
//!   queue, and what they are given goes there late (behind waits for fences
//!   and memory values, in parts, or through the line of submissions,
//!   `crate::queue`), so an event of one queue would cross the other queues'
//!   work and its begin and end could land on either side of another's.
//!
//! The title's text reaches the card's event stream only: nothing here or
//! in the methods that call it logs it, and the line of counts once a second
//! ([`line`]) has numbers alone.
//!
//! Unset, the methods record nothing, as before, at one read of the switch
//! per call (the once-only warning of the stub is gone).
#![allow(dead_code)] // Cross-wave entrypoints wired into host.rs/list.rs/queue.rs by @integrator.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// What `VICTORY_TITLE_EVENTS` says: on for `1` alone.
fn parse(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| v == "1")
}

/// Whether the title's markers and events are recorded
/// (`VICTORY_TITLE_EVENTS=1`), read once.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(forced) = tests::FORCED.with(std::cell::Cell::get) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse(std::env::var_os("VICTORY_TITLE_EVENTS").as_deref()))
}

/// The most bytes of data a marker or event of the title's records (an
/// encoded event of PIX's on PC is at most 512).
pub(crate) const MOST: usize = 4096;

/// What is counted ([`tally`], [`line`]).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Tally {
    /// The title's begins recorded on its lists.
    Begun,
    /// Its ends recorded.
    Ended,
    /// Its markers recorded.
    Marked,
    /// Its ends with none of its events open in the list: dropped.
    Dropped,
    /// Its events open when a list closed: ended there.
    Closed,
    /// Its events open where a list was cut at a wait: ended there and begun
    /// again in the next part.
    Carried,
    /// Its markers and events given a name of ours: no data, more than
    /// [`MOST`] bytes, or not readable.
    Named,
    /// Its queues' markers and events: dropped.
    Queue,
}

/// By [`Tally`], since the last [`line`].
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// `n` more of `what`.
pub(crate) fn tally(what: Tally, n: u64) {
    if n == 0 {
        return;
    }
    COUNTS[what as usize].fetch_add(n, Ordering::Relaxed);
    #[cfg(test)]
    tests::tallied(what, n);
}

/// The counts per frame, for the frame-rate line (with the switch on).
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let [begun, ended, marked, dropped, closed, carried, named, queue] =
        std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!(
        "the title's markers and events per frame (VICTORY_TITLE_EVENTS=1): on its lists {begun:.1} begun, {ended:.1} \
         ended, {marked:.1} markers; {dropped:.2} ends with none of its events open dropped, {closed:.2} events left open \
         at a list's close ended there, {carried:.2} begun again after a cut at a wait, {named:.2} named by us (no data, \
         over {MOST} bytes, or not readable); {queue:.1} of its queues' dropped"
    );
}

/// A marker or event of one of the title's queues (slots 11 to 13): with
/// the switch on, counted and dropped (see the module's notes).
pub(crate) fn queue_call() {
    if on() {
        tally(Tally::Queue, 1);
    }
}

/// D3D12's metadata for UTF-16 text with its terminating zero.
pub(crate) const UNICODE: u32 = 0;

/// `text` (ASCII) as UTF-16 bytes; `M` is twice the length of `N`.
const fn wide<const N: usize, const M: usize>(text: &[u8; N]) -> [u8; M] {
    assert!(M == 2 * N);
    let mut out = [0; M];
    let mut i = 0;
    while i < N {
        out[2 * i] = text[i];
        i += 1;
    }
    out
}

/// Names of ours for a marker or event whose data is not there, too long
/// or not readable.
static NO_DATA: [u8; 72] = wide(b"title: event or marker without data\0");
static TOO_LONG: [u8; 84] = wide(b"title: event or marker with too much data\0");
static UNREADABLE: [u8; 88] = wide(b"title: event or marker with unreadable data\0");

/// What one of the title's markers or events records: its metadata and the
/// `size` bytes at `data`, copied now; or, if there are none, more than
/// [`MOST`], or they cannot be read, a name of ours in their place (counted).
/// The copy reads as a read of title memory does, so that a page that is
/// not there costs the call its data and not the process.
#[cfg(windows)]
pub(crate) fn given(metadata: u32, data: *const u8, size: u32) -> (u32, std::borrow::Cow<'static, [u8]>) {
    use std::borrow::Cow;
    let ours = |name: &'static [u8]| {
        tally(Tally::Named, 1);
        (UNICODE, Cow::Borrowed(name))
    };
    let size = size as usize;
    if data.is_null() || size == 0 {
        return ours(&NO_DATA);
    }
    if size > MOST {
        return ours(&TOO_LONG);
    }
    let mut copy = vec![0; size];
    if !crate::host::read_into(data, &mut copy) {
        return ours(&UNREADABLE);
    }
    (metadata, Cow::Owned(copy))
}

/// One of the title's events open in a host list: its metadata and data as
/// recorded, kept to begin it again in the next part of a list cut at a
/// wait.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Open {
    pub(crate) metadata: u32,
    pub(crate) data: Box<[u8]>,
}

/// The title's events open in one host list, innermost last: the balance
/// rules (each counted). The recording follows what these say.
#[derive(Default, Debug)]
pub(crate) struct Stack(Vec<Open>);

impl Stack {
    /// A begin is recorded: its event is the innermost open one.
    pub(crate) fn begin(&mut self, open: Open) {
        self.0.push(open);
        tally(Tally::Begun, 1);
    }

    /// An end: the innermost event open, which it ends; with none open, none,
    /// and the end is dropped (counted).
    pub(crate) fn end(&mut self) -> Option<Open> {
        let ended = self.0.pop();
        tally(if ended.is_some() { Tally::Ended } else { Tally::Dropped }, 1);
        ended
    }

    /// The list closes: the events left open, outermost first, each to be
    /// ended there, innermost first (counted).
    pub(crate) fn close(&mut self) -> Vec<Open> {
        let left = std::mem::take(&mut self.0);
        tally(Tally::Closed, left.len() as u64);
        left
    }

    /// The list is cut at a wait: the events open, outermost first, to be
    /// ended here, innermost first, and begun again in the next part
    /// ([`Stack::again`], counted there).
    pub(crate) fn carry(&mut self) -> Vec<Open> {
        std::mem::take(&mut self.0)
    }

    /// One carried from the part before ([`Stack::carry`]) is begun again,
    /// outermost first.
    pub(crate) fn again(&mut self, open: Open) {
        self.0.push(open);
        tally(Tally::Carried, 1);
    }

    /// How many are open.
    #[cfg(test)]
    pub(crate) fn depth(&self) -> usize {
        self.0.len()
    }
}

#[cfg(test)]
pub(crate) mod tests;
