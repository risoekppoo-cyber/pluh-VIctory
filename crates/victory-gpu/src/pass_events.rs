//! Begin and end events around the work we put on the card, and around each
//! of the title's lists (`VICTORY_PASS_EVENTS=1`; off by default), so that
//! a GPU trace splits the card's time between the title's passes and ours.
//!
//! Ours are named `ours: <kind>` (`ours: hash`, `ours: compare`, `ours:
//! upload`, `ours: card steps`, `ours: ambient keep`, ...); a title's list is
//! `title: list <n>`, `n` the host list it records into (host lists are used
//! again, by other title lists). Work of ours recorded into a title's list
//! (the ambient passes, `ours: clamp`) is an event inside the title's;
//! what a list does of ours at its close (depth twins and textures back, the
//! indirect clamps' scratch, the budget words) is `ours: list end`, after
//! the title's event.
//!
//! `VICTORY_PASS_EVENTS=2` adds, inside each title list, an event for each
//! run of work under one pipeline, from the list's setting of it to the next
//! change or the list's close: `draw pso <stages>` or `dispatch pso
//! <stages>`, the stages as the log names the host pipeline (each stage with
//! the first 8 bytes of its container's BLAKE3: our own identifier). Just
//! before the list's event ends, an event gives what the list held, around
//! one wait for earlier shader writes (an event with no command is left out
//! of a trace's export):
//! `title: list <n> counts: <d> draws, <c> dispatches, <i> indirect, <k>
//! clamp passes, <b> barriers (<kb> ours), first <kind> <stages>`: of the
//! title's calls on the list, draws (a mesh dispatch is one), dispatches,
//! indirect executions and barriers (a barrier call counts its barriers);
//! of ours, the clamp passes over indirect arguments (single or batched) and
//! the barriers they record.
//!
//! An event begins and ends in one list, while it is open, and events nest:
//! [`begin`] gives a guard that ends the event when dropped (on every way
//! out of a recording, early returns included), [`ListEvents`] ends a list's
//! events before each close, and a pipeline set inside work of ours in a
//! title list ([`ListEvents::inline`]) begins its run after that work. With
//! the switch off nothing is recorded: one load of a flag. In the plain
//! build as in diagnostics builds.
//!
//! The title's own events (`VICTORY_TITLE_EVENTS=1`, `crate::title_events`)
//! are kept here too, by host list ([`ListEvents::title_begin`]): inside the
//! list's event, ended before its counts; a run open at one of their begins
//! or ends is ended before it and begun again after it, so that runs and the
//! title's events nest whichever switches are on.
#![allow(dead_code)] // Cross-wave entrypoints wired into host.rs/list.rs/draw.rs by @integrator.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0, D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_UAV,
    D3D12_RESOURCE_UAV_BARRIER, ID3D12GraphicsCommandList,
};

use crate::title_events::{Open, Stack, Tally};

/// What `VICTORY_PASS_EVENTS` says: `1` the lists and our passes, `2` also
/// the runs under one pipeline, anything else (or unset) nothing.
fn parse(value: Option<&std::ffi::OsStr>) -> u8 {
    match value.and_then(|v| v.to_str()) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// `VICTORY_PASS_EVENTS`, read once (see [`parse`]).
fn level() -> u8 {
    #[cfg(test)]
    if let Some(forced) = tests::FORCED.with(std::cell::Cell::get) {
        return forced;
    }
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| parse(std::env::var_os("VICTORY_PASS_EVENTS").as_deref()))
}

/// Whether events are recorded (`VICTORY_PASS_EVENTS=1` or `2`).
pub(crate) fn on() -> bool {
    level() >= 1
}

/// Whether the runs under one pipeline are events too, and the lists'
/// counts made (`VICTORY_PASS_EVENTS=2`).
fn runs() -> bool {
    level() >= 2
}

/// What a title list's counts count ([`ListEvents::count`]).
#[derive(Clone, Copy)]
pub(crate) enum Count {
    Draws,
    Dispatches,
    Indirect,
    /// Our clamp passes over indirect arguments (single or batched).
    ClampPasses,
    /// The title's barriers.
    Barriers,
    /// The barriers of our clamp passes.
    OurBarriers,
}

/// An event begun in a list: ended when dropped, or by [`Event::end`].
#[must_use = "the event ends when this is dropped"]
pub(crate) struct Event<'a>(Option<(&'a ID3D12GraphicsCommandList, &'a str)>);

impl Event<'_> {
    /// Ends the event here (before the list is closed).
    pub(crate) fn end(self) {}
}

impl Drop for Event<'_> {
    fn drop(&mut self) {
        if let Some((list, name)) = self.0.take() {
            end_raw(list, name);
        }
    }
}

/// Begins the event `name` in `list`, which is open and stays so until the
/// event ends (as a marker of `HostList::note_op` needs); with the switch
/// off, nothing.
pub(crate) fn begin<'a>(list: &'a ID3D12GraphicsCommandList, name: &'a str) -> Event<'a> {
    if !on() {
        return Event(None);
    }
    begin_raw(list, name);
    Event(Some((list, name)))
}

/// The event of a host list, kept by it: a title's, begun when the title
/// gets the list to record into, or one of ours (a present); ended before
/// the list closes. With [`runs`], a title list's run under one pipeline
/// and its counts.
#[derive(Default)]
pub(crate) struct ListEvents {
    /// Whether the list's event is open in it.
    open: AtomicBool,
    /// The host list's number in the events' names (0: none yet).
    number: AtomicU32,
    /// Work of ours inside the list ([`ListEvents::inline`]) now.
    inline: AtomicU8,
    /// With the switch on.
    more: Mutex<More>,
    /// The title's own events open in the list (`crate::title_events`;
    /// empty unless that switch is on).
    titles: Mutex<Stack>,
}

/// What [`ListEvents`] keeps with the switch on.
#[derive(Default)]
struct More {
    /// The list's event is a title's; its label.
    title: bool,
    label: String,
    /// The run whose event is open (its label).
    run: Option<String>,
    /// The pipeline set last (a run's label), and the first (`<kind>
    /// <stages>`).
    current: Option<String>,
    first: Option<String>,
    /// By [`Count`].
    counts: [u64; 6],
}

impl ListEvents {
    fn more(&self) -> std::sync::MutexGuard<'_, More> {
        self.more.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Begins `title: list <n>` in `list` (open) unless it is begun already.
    pub(crate) fn begin_title(&self, list: &ID3D12GraphicsCommandList) {
        if !on() || self.open.swap(true, Ordering::AcqRel) {
            return;
        }
        static NEXT: AtomicU32 = AtomicU32::new(1);
        let mut number = self.number.load(Ordering::Relaxed);
        if number == 0 {
            number = NEXT.fetch_add(1, Ordering::Relaxed);
            self.number.store(number, Ordering::Relaxed);
        }
        let label = format!("title: list {number}");
        begin_raw(list, &label);
        *self.more() = More { title: true, label, ..More::default() };
    }

    /// For a host list of ours: begins `name` in `list` (open) as the list's
    /// event, which its close ends, unless one is begun already.
    pub(crate) fn begin_ours(&self, list: &ID3D12GraphicsCommandList, name: &str) {
        if on() && !self.open.swap(true, Ordering::AcqRel) {
            *self.more() = More { label: name.to_owned(), ..More::default() };
            begin_raw(list, name);
        }
    }

    /// The title's list (open) sets a host pipeline, of a dispatch
    /// (`compute`) or draws, that the log names `stages` (`[cs 0123...]`):
    /// with [`runs`], the run under the last one ends and this one's begins
    /// (after the work of ours the list is in, if it is in some).
    pub(crate) fn pipeline(&self, list: &ID3D12GraphicsCommandList, compute: bool, stages: &str) {
        if !runs() || !self.open.load(Ordering::Acquire) {
            return;
        }
        let mut more = self.more();
        if !more.title {
            return;
        }
        let kind = if compute { "dispatch" } else { "draw" };
        let stages = stages.trim_start_matches('[').trim_end_matches(']');
        more.first.get_or_insert_with(|| format!("{kind} {stages}"));
        more.current = Some(format!("{kind} pso {stages}"));
        if self.inline.load(Ordering::Acquire) == 0 {
            Self::run_to_current(&mut more, list);
        }
    }

    /// Ends the run whose event is open, if the pipeline set last is
    /// another, and begins that one's.
    fn run_to_current(more: &mut More, list: &ID3D12GraphicsCommandList) {
        if more.run == more.current {
            return;
        }
        if let Some(run) = more.run.take() {
            end_raw(list, &run);
        }
        if let Some(label) = more.current.clone() {
            begin_raw(list, &label);
            more.run = Some(label);
        }
    }

    /// `n` more of `what` among the title's calls on the list (with [`runs`]).
    pub(crate) fn count(&self, what: Count, n: u64) {
        if !runs() || !self.open.load(Ordering::Acquire) {
            return;
        }
        let mut more = self.more();
        if more.title {
            more.counts[what as usize] += n;
        }
    }

    /// Work of ours inside the list (open), as the event `name`, until the
    /// guard is dropped: a pipeline set meanwhile begins its run after it.
    pub(crate) fn inline<'a>(&'a self, list: &'a ID3D12GraphicsCommandList, name: &'a str) -> Inline<'a> {
        if !on() {
            return Inline(None);
        }
        self.inline.fetch_add(1, Ordering::AcqRel);
        begin_raw(list, name);
        Inline(Some((self, list, name)))
    }

    /// Ends the list's events in `list` (still open), if they are open: the
    /// run's, the title's own left open (`crate::title_events`, counted),
    /// the counts (a title's, with [`runs`]), the list's. Before every close
    /// of the list.
    pub(crate) fn end_list(&self, list: &ID3D12GraphicsCommandList) {
        // (Off: one load; never set. And one read of the title's switch.)
        let open = self.open.load(Ordering::Acquire) && self.open.swap(false, Ordering::AcqRel);
        let more = if open { std::mem::take(&mut *self.more()) } else { More::default() };
        if let Some(run) = &more.run {
            end_raw(list, run);
        }
        if crate::title_events::on() {
            let left = self.titles().close();
            for event in left.iter().rev() {
                title_end_raw(list, event);
            }
        }
        if !open {
            return;
        }
        if more.title && runs() {
            let [d, c, i, k, b, kb] = more.counts;
            let first = more.first.as_deref().unwrap_or("none");
            let number = self.number.load(Ordering::Relaxed);
            let counts = format!("title: list {number} counts: {d} draws, {c} dispatches, {i} indirect, {k} clamp passes, {b} barriers ({kb} ours), first {first}");
            begin_raw(list, &counts);
            // A command of its own: a trace's export leaves out an event
            // with none (`VICTORY_PASS_EVENTS=2` alone, a diagnostic).
            hold(list);
            end_raw(list, &counts);
        }
        end_raw(list, &more.label);
    }

    fn titles(&self) -> std::sync::MutexGuard<'_, Stack> {
        self.titles.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The title's `BeginEvent` in `list` (open), its metadata and data as
    /// given (`crate::title_events`): its event is begun, inside a run's
    /// event if one is open (that run's is ended before it and begun again
    /// after it, so as not to cross its end).
    pub(crate) fn title_begin(&self, list: &ID3D12GraphicsCommandList, metadata: u32, data: &[u8]) {
        let event = Open { metadata, data: data.into() };
        let run = self.pause_run(list);
        title_begin_raw(list, &event);
        self.titles().begin(event);
        self.resume_run(list, run);
    }

    /// The title's `EndEvent` in `list` (open): the innermost of the title's
    /// events open there ends (a run's event open now is ended before it and
    /// begun again after it); with none open, nothing is recorded, and the
    /// end is counted as dropped.
    pub(crate) fn title_end(&self, list: &ID3D12GraphicsCommandList) {
        let Some(event) = self.titles().end() else {
            return;
        };
        let run = self.pause_run(list);
        title_end_raw(list, &event);
        self.resume_run(list, run);
    }

    /// The title's `SetMarker` in `list` (open), its metadata and data as
    /// given.
    pub(crate) fn title_marker(&self, list: &ID3D12GraphicsCommandList, metadata: u32, data: &[u8]) {
        title_marker_raw(list, metadata, data);
        crate::title_events::tally(Tally::Marked, 1);
    }

    /// `list` (open) is cut at a wait, and is about to close (`crate::list`):
    /// the title's events open in it end here (a run's event first, which
    /// the close then does not end again), and are given back, outermost
    /// first, to begin again in the next part ([`ListEvents::title_again`]).
    pub(crate) fn title_carry(&self, list: &ID3D12GraphicsCommandList) -> Vec<Open> {
        let carried = self.titles().carry();
        if !carried.is_empty() {
            drop(self.pause_run(list));
            for event in carried.iter().rev() {
                title_end_raw(list, event);
            }
        }
        carried
    }

    /// The next part of a list cut at a wait, `list` (open): the title's
    /// events `carried` from the part before begin again, outermost first.
    pub(crate) fn title_again(&self, list: &ID3D12GraphicsCommandList, carried: Vec<Open>) {
        if carried.is_empty() {
            return;
        }
        let run = self.pause_run(list);
        for event in carried {
            title_begin_raw(list, &event);
            self.titles().again(event);
        }
        self.resume_run(list, run);
    }

    /// Ends the run whose event is open (with [`runs`]), for one of the
    /// title's events to begin or end beside it: its label, to begin it
    /// again ([`ListEvents::resume_run`]).
    fn pause_run(&self, list: &ID3D12GraphicsCommandList) -> Option<String> {
        if !runs() || !self.open.load(Ordering::Acquire) {
            return None;
        }
        let run = self.more().run.take()?;
        end_raw(list, &run);
        Some(run)
    }

    /// Begins again the run [`ListEvents::pause_run`] ended.
    fn resume_run(&self, list: &ID3D12GraphicsCommandList, run: Option<String>) {
        if let Some(run) = run {
            begin_raw(list, &run);
            self.more().run = Some(run);
        }
    }

    /// How many of the title's events are open in the list.
    #[cfg(test)]
    pub(crate) fn titles_open(&self) -> usize {
        self.titles().depth()
    }

    /// Whether the list's event is open.
    #[cfg(test)]
    pub(crate) fn is_open(&self) -> bool {
        self.open.load(Ordering::Acquire)
    }

    /// Whether a run's event is open.
    #[cfg(test)]
    pub(crate) fn run_open(&self) -> bool {
        self.more().run.is_some()
    }
}

/// Work of ours inside a list ([`ListEvents::inline`]): its event ends when
/// this is dropped.
#[must_use = "the event ends when this is dropped"]
pub(crate) struct Inline<'a>(Option<(&'a ListEvents, &'a ID3D12GraphicsCommandList, &'a str)>);

impl Drop for Inline<'_> {
    fn drop(&mut self) {
        let Some((events, list, name)) = self.0.take() else {
            return;
        };
        end_raw(list, name);
        if events.inline.fetch_sub(1, Ordering::AcqRel) == 1 && runs() && events.open.load(Ordering::Acquire) {
            let mut more = events.more();
            if more.title {
                ListEvents::run_to_current(&mut more, list);
            }
        }
    }
}

fn begin_raw(list: &ID3D12GraphicsCommandList, name: &str) {
    // As the markers: UTF-16 with its terminating zero, metadata 0.
    let text: Vec<u16> = name.encode_utf16().chain([0]).collect();
    const UNICODE: u32 = 0;
    // SAFETY: an open list (the callers'); the text is copied when recorded.
    unsafe { list.BeginEvent(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32) };
    #[cfg(test)]
    tests::count(0, name);
}

/// The command a list's counts event holds: a wait for every earlier
/// shader write, as the list ends (the next list's work waits for those
/// anyway, but for work on other queues).
fn hold(list: &ID3D12GraphicsCommandList) {
    let wait = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    };
    // SAFETY: an open list; the barrier names no resource.
    unsafe { list.ResourceBarrier(&[wait]) };
    #[cfg(test)]
    tests::command();
}

/// Ends the event `name` (the innermost open in `list`, still open).
fn end_raw(list: &ID3D12GraphicsCommandList, name: &str) {
    // SAFETY: an open list in which this event began.
    unsafe { list.EndEvent() };
    #[cfg(test)]
    tests::count(1, name);
    #[cfg(not(test))]
    let _ = name;
}

/// The data of one of the title's events or markers as D3D12 takes it.
fn raw_data(data: &[u8]) -> (Option<*const std::ffi::c_void>, u32) {
    if data.is_empty() { (None, 0) } else { (Some(data.as_ptr().cast()), data.len() as u32) }
}

/// Begins one of the title's events in `list` (open), as given.
fn title_begin_raw(list: &ID3D12GraphicsCommandList, event: &Open) {
    let (data, size) = raw_data(&event.data);
    // SAFETY: an open list; the data is copied when recorded.
    unsafe { list.BeginEvent(event.metadata, data, size) };
    #[cfg(test)]
    tests::count(0, &tests::title_name(event.metadata, &event.data));
}

/// Ends one of the title's events, the innermost open in `list` (open).
fn title_end_raw(list: &ID3D12GraphicsCommandList, event: &Open) {
    // SAFETY: an open list in which this event began.
    unsafe { list.EndEvent() };
    #[cfg(test)]
    tests::count(1, &tests::title_name(event.metadata, &event.data));
    #[cfg(not(test))]
    let _ = event;
}

/// One of the title's markers in `list` (open), as given.
fn title_marker_raw(list: &ID3D12GraphicsCommandList, metadata: u32, data: &[u8]) {
    let (data_at, size) = raw_data(data);
    // SAFETY: an open list; the data is copied when recorded.
    unsafe { list.SetMarker(metadata, data_at, size) };
    #[cfg(test)]
    tests::marked(tests::title_name(metadata, data));
}

#[cfg(test)]
pub(crate) mod tests;
