//! `crate::pass_events`: off records nothing; events pair in every list, on
//! the normal path and an early return, and at every close of a host list.
//!
//! The count through the helpers is the check, not the debug layer: on the
//! software adapter (2026-11-28) it said nothing of a list closed and run
//! with an event left open, nor of an end without a begin; and turned on
//! here it is on for every later device of the process, which eight other
//! tests of the crate (pipelines, twins, title-like memory) then fail.

use std::cell::{Cell, RefCell};

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;

use super::{Count, ListEvents, begin, on, parse};

thread_local! {
    /// The switch's level as a test sets it on its own thread (`None`: as
    /// the environment says).
    pub(super) static FORCED: Cell<Option<u8>> = const { Cell::new(None) };
    /// Events begun and ended on this thread.
    static COUNTED: Cell<[u64; 2]> = const { Cell::new([0; 2]) };
    /// The events open on this thread, innermost last; the names of those
    /// begun; ends that were not of the innermost open event.
    static OPEN: RefCell<(Vec<String>, Vec<String>, Vec<String>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    /// For each command an event of ours records for itself, the innermost
    /// event open then.
    static COMMANDS: RefCell<Vec<Option<String>>> = const { RefCell::new(Vec::new()) };
    /// For each marker of the title's recorded (`crate::title_events`), the
    /// events open then (innermost last), and its name ([`title_name`]).
    static MARKS: RefCell<Vec<(Vec<String>, String)>> = const { RefCell::new(Vec::new()) };
}

/// The name of one of the title's events or markers in these tests: the
/// text of a UTF-16 one (metadata 0, the tests' own), otherwise its metadata
/// and length.
pub(crate) fn title_name(metadata: u32, data: &[u8]) -> String {
    if metadata == crate::title_events::UNICODE {
        let text: Vec<u16> = data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .take_while(|&u| u != 0)
            .collect();
        format!("title's {}", String::from_utf16_lossy(&text))
    } else {
        format!("title's metadata {metadata}, {} bytes", data.len())
    }
}

/// A marker of the title's recorded on this thread.
pub(super) fn marked(name: String) {
    let open = open_now();
    MARKS.with(|m| m.borrow_mut().push((open, name)));
}

/// The title's markers recorded on this thread since the last call, each
/// with the events open then (innermost last).
pub(crate) fn marks() -> Vec<(Vec<String>, String)> {
    MARKS.with(|m| std::mem::take(&mut *m.borrow_mut()))
}

/// An event `name` begun (0) or ended (1) on this thread.
pub(super) fn count(which: usize, name: &str) {
    COUNTED.with(|c| {
        let mut n = c.get();
        n[which] += 1;
        c.set(n);
    });
    OPEN.with(|o| {
        let (open, begun, wrong) = &mut *o.borrow_mut();
        if which == 0 {
            open.push(name.to_owned());
            begun.push(name.to_owned());
        } else if open.last().map(String::as_str) == Some(name) {
            open.pop();
        } else {
            wrong.push(format!("{name} ended with {:?} innermost", open.last()));
            open.pop();
        }
    });
}

/// A command recorded for an event of ours.
pub(super) fn command() {
    let innermost = OPEN.with(|o| o.borrow().0.last().cloned());
    COMMANDS.with(|c| c.borrow_mut().push(innermost));
}

/// For each such command since the last call, the innermost event open.
pub(crate) fn commands() -> Vec<Option<String>> {
    COMMANDS.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

/// The events open on this thread now, innermost last.
pub(crate) fn open_now() -> Vec<String> {
    OPEN.with(|o| o.borrow().0.clone())
}

/// Begun and ended on this thread since the last call.
pub(crate) fn counted() -> [u64; 2] {
    COUNTED.with(|c| c.replace([0; 2]))
}

/// The names begun on this thread since the last call, and the ends that
/// did not nest; asserted none open.
pub(crate) fn begun() -> Vec<String> {
    OPEN.with(|o| {
        let (open, begun, wrong) = &mut *o.borrow_mut();
        assert_eq!(std::mem::take(wrong), Vec::<String>::new(), "events that did not nest");
        assert_eq!(std::mem::take(open), Vec::<String>::new(), "events left open");
        std::mem::take(begun)
    })
}

/// The switch set on this thread until dropped.
pub(crate) struct Forced;

pub(crate) fn force(level: u8) -> Forced {
    FORCED.with(|f| f.set(Some(level)));
    counted();
    OPEN.with(|o| *o.borrow_mut() = Default::default());
    commands();
    marks();
    Forced
}

impl Drop for Forced {
    fn drop(&mut self) {
        FORCED.with(|f| f.set(None));
    }
}

/// A device of our own on the software adapter and an open list.
struct Rig {
    _device: ID3D12Device,
    _allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
}

fn rig(test: &str) -> Option<Rig> {
    // SAFETY: plain object creation on a device of our own.
    unsafe {
        let Ok(adapter) = crate::host::warp_adapter() else {
            eprintln!("SKIPPED {test}: no software adapter");
            return None;
        };
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
        let device = device?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
        Some(Rig {
            _device: device,
            _allocator: allocator,
            list,
        })
    }
}

impl Rig {
    /// Closes the list.
    fn close(&self) -> windows::core::Result<()> {
        // SAFETY: our list.
        unsafe { self.list.Close() }
    }
}

/// A recording of ours with an event in an event, that stops early with an
/// error when `stop` says so.
fn record(list: &ID3D12GraphicsCommandList, stop: bool) -> windows::core::Result<()> {
    let _outer = begin(list, "ours: test outer");
    let inner = begin(list, "ours: test inner");
    if stop {
        return Err(windows::core::Error::empty());
    }
    inner.end();
    let _last = begin(list, "ours: test last");
    Ok(())
}

#[test]
fn the_switch_is_on_for_1_and_2_alone() {
    assert_eq!(parse(None), 0, "unset");
    assert_eq!(parse(Some("0".as_ref())), 0, "0");
    assert_eq!(parse(Some("".as_ref())), 0, "empty");
    assert_eq!(parse(Some("on".as_ref())), 0, "on");
    assert_eq!(parse(Some("3".as_ref())), 0, "3");
    assert_eq!(parse(Some("1".as_ref())), 1, "1");
    assert_eq!(parse(Some("2".as_ref())), 2, "2");
    if std::env::var_os("VICTORY_PASS_EVENTS").is_none() {
        assert!(!on(), "the switch unset reads off");
    }
}

#[test]
fn off_records_nothing() {
    let Some(rig) = rig("off_records_nothing") else {
        return;
    };
    let _off = force(0);
    assert!(record(&rig.list, false).is_ok());
    assert!(record(&rig.list, true).is_err());
    let events = ListEvents::default();
    events.begin_title(&rig.list);
    events.begin_ours(&rig.list, "ours: test list");
    assert!(!events.is_open(), "a list's event with the switch off");
    events.end_list(&rig.list);
    assert_eq!(counted(), [0, 0], "events begun and ended with the switch off");
    rig.close().expect("the list closes");
}

#[test]
fn events_pair_on_the_normal_path_and_an_early_return() {
    let Some(rig) = rig("events_pair_on_the_normal_path_and_an_early_return") else {
        return;
    };
    let _on = force(1);
    let events = ListEvents::default();
    events.begin_title(&rig.list);
    events.begin_title(&rig.list);
    events.begin_ours(&rig.list, "ours: test list");
    assert!(events.is_open(), "the title's event");
    assert!(record(&rig.list, false).is_ok());
    assert_eq!(counted(), [4, 3], "the title's event once, and three of ours ended");
    assert!(record(&rig.list, true).is_err());
    assert_eq!(counted(), [2, 2], "both events of the early return ended");
    events.end_list(&rig.list);
    events.end_list(&rig.list);
    assert!(!events.is_open(), "the title's event ended");
    assert_eq!(counted(), [0, 1], "the title's event ended once");
    rig.close().expect("the list closes");
}

/// A host list: its event is begun when the title gets it (or by work of
/// ours) and ended before each close, the close a reset of a list left open
/// makes included; nothing of it is open after, and `ours: list end` pairs.
#[test]
fn a_host_list_ends_its_event_at_every_close() {
    let Some(host) = crate::host::host() else {
        eprintln!("SKIPPED a_host_list_ends_its_event_at_every_close: no host GPU (run with VICTORY_WARP=1 VICTORY_D3D12_WARP=1)");
        return;
    };
    let _on = force(1);
    let list = host.new_list().expect("a host list");
    list.title_event();
    list.close();
    assert!(!list.events.is_open(), "the event after the close");
    assert_eq!(counted(), [2, 2], "the title's event and the list's end");
    host.execute(&[&list]);
    list.reset();
    list.title_event();
    list.leave_open();
    list.changed_something();
    list.reset();
    assert!(!list.events.is_open(), "the event after the reset's close");
    let [begun, ended] = counted();
    assert!(begun >= 1 && begun == ended, "the title's event, ended by the reset: {begun} begun, {ended} ended");
    list.ours_event("ours: test list");
    list.close();
    assert_eq!(counted(), [2, 2], "an event of ours and the list's end");
    host.execute(&[&list]);
    if let Some(error) = host.log_messages() {
        panic!("the debug layer: {error}");
    }
}

/// Stages as the log names a host pipeline (made up here).
const DRAWN: &str = "[vs 0123456789abcdef, ps 89abcdef01234567]";
const DISPATCHED: &str = "[cs fedcba9876543210]";
const DRAWN_TOO: &str = "[vs 1111111111111111, ps 2222222222222222]";

/// Work of ours inside a list, that sets a pipeline and stops early with
/// an error when `stop` says so.
fn indirect(events: &ListEvents, list: &ID3D12GraphicsCommandList, stop: bool) -> windows::core::Result<()> {
    let _ours = events.inline(list, "ours: clamp");
    events.count(Count::Indirect, 1);
    events.count(Count::ClampPasses, 1);
    events.count(Count::OurBarriers, 4);
    events.pipeline(list, false, DRAWN_TOO);
    if stop {
        return Err(windows::core::Error::empty());
    }
    Ok(())
}

/// Off and at 1: no event of a run under a pipeline, no counts (at 1 the
/// title's list and our indirect work alone).
#[test]
fn runs_and_counts_are_made_at_2_alone() {
    let Some(rig) = rig("runs_and_counts_are_made_at_2_alone") else {
        return;
    };
    for level in [0, 1] {
        let _level = force(level);
        let events = ListEvents::default();
        events.begin_title(&rig.list);
        events.pipeline(&rig.list, false, DRAWN);
        events.count(Count::Draws, 3);
        assert!(!events.run_open(), "a run at {level}");
        assert!(indirect(&events, &rig.list, false).is_ok());
        assert!(indirect(&events, &rig.list, true).is_err());
        events.pipeline(&rig.list, true, DISPATCHED);
        events.end_list(&rig.list);
        assert_eq!(commands(), Vec::<Option<String>>::new(), "no counts' command at {level}");
        let names = begun();
        match level {
            0 => assert_eq!(names, Vec::<String>::new(), "off"),
            _ => {
                assert_eq!(names.len(), 3, "at 1: {names:?}");
                assert!(names[0].starts_with("title: list ") && !names[0].contains("counts"), "{names:?}");
                assert_eq!(names[1..], ["ours: clamp", "ours: clamp"], "at 1");
            }
        }
    }
    rig.close().expect("the list closes");
}

/// At 2: a run's event from each change of pipeline to the next, a
/// pipeline set inside our indirect work begun after it (on its normal path
/// and an early return), every event paired and nested, and the counts
/// those given, just before the list's event ends.
#[test]
fn at_2_every_run_pairs_and_the_counts_are_the_calls() {
    let Some(rig) = rig("at_2_every_run_pairs_and_the_counts_are_the_calls") else {
        return;
    };
    let _level = force(2);
    let events = ListEvents::default();
    events.begin_title(&rig.list);
    events.count(Count::Barriers, 2);
    events.pipeline(&rig.list, false, DRAWN);
    events.count(Count::Draws, 1);
    events.pipeline(&rig.list, false, DRAWN);
    events.count(Count::Draws, 1);
    events.count(Count::Barriers, 1);
    events.pipeline(&rig.list, true, DISPATCHED);
    events.count(Count::Dispatches, 1);
    assert!(indirect(&events, &rig.list, false).is_ok());
    assert!(indirect(&events, &rig.list, true).is_err());
    events.count(Count::Draws, 1);
    assert!(events.run_open(), "the run after our work");
    events.end_list(&rig.list);
    assert!(!events.is_open() && !events.run_open(), "after the close");
    let names = begun();
    let title = names[0].clone();
    assert!(title.starts_with("title: list "), "{names:?}");
    assert_eq!(
        names[1..],
        [
            "draw pso vs 0123456789abcdef, ps 89abcdef01234567".to_owned(),
            "dispatch pso cs fedcba9876543210".to_owned(),
            "ours: clamp".to_owned(),
            "draw pso vs 1111111111111111, ps 2222222222222222".to_owned(),
            "ours: clamp".to_owned(),
            format!(
                "{title} counts: 3 draws, 1 dispatches, 2 indirect, 2 clamp passes, 3 barriers (8 ours), first draw vs 0123456789abcdef, ps 89abcdef01234567"
            ),
        ],
        "the events at 2"
    );
    rig.close().expect("the list closes");
}

/// At 2, a list closed straight after a pipeline is set, and one with no
/// pipeline: every event pairs.
#[test]
fn at_2_a_list_closed_after_a_pipeline_pairs() {
    let Some(rig) = rig("at_2_a_list_closed_after_a_pipeline_pairs") else {
        return;
    };
    let _level = force(2);
    let events = ListEvents::default();
    events.begin_title(&rig.list);
    events.pipeline(&rig.list, true, DISPATCHED);
    events.end_list(&rig.list);
    let names = begun();
    assert_eq!(names.len(), 3, "{names:?}");
    assert_eq!(names[1], "dispatch pso cs fedcba9876543210");
    assert!(names[2].ends_with("counts: 0 draws, 0 dispatches, 0 indirect, 0 clamp passes, 0 barriers (0 ours), first dispatch cs fedcba9876543210"), "{names:?}");
    events.begin_title(&rig.list);
    events.end_list(&rig.list);
    let names = begun();
    assert!(names.len() == 2 && names[1].ends_with("first none"), "{names:?}");
    // Each counts event held a command of its own (a trace's export leaves
    // out one with none), and nothing else did.
    let held = commands();
    assert_eq!(held.len(), 2, "{held:?}");
    assert!(held.iter().all(|c| c.as_deref().is_some_and(|c| c.contains(" counts: "))), "{held:?}");
    // A list of ours has no runs and no counts.
    events.begin_ours(&rig.list, "ours: test list");
    events.pipeline(&rig.list, false, DRAWN);
    events.end_list(&rig.list);
    assert_eq!(begun(), ["ours: test list"]);
    assert_eq!(commands(), Vec::<Option<String>>::new(), "at the end of a list of ours");
    rig.close().expect("the list closes");
}

/// At 2, a host list: a run open when the list closes, or when the reset of
/// a list left open closes it, ends with the list's events.
#[test]
fn at_2_a_host_list_ends_its_run_at_every_close() {
    let Some(host) = crate::host::host() else {
        eprintln!("SKIPPED at_2_a_host_list_ends_its_run_at_every_close: no host GPU (run with VICTORY_WARP=1 VICTORY_D3D12_WARP=1)");
        return;
    };
    let _level = force(2);
    let list = host.new_list().expect("a host list");
    list.title_event();
    list.events.pipeline(&list.list, false, DRAWN);
    list.close();
    let names = begun();
    assert_eq!(names.last().map(String::as_str), Some("ours: list end"), "{names:?}");
    host.execute(&[&list]);
    list.reset();
    list.title_event();
    list.leave_open();
    list.events.pipeline(&list.list, true, DISPATCHED);
    list.changed_something();
    list.reset();
    assert!(!list.events.is_open() && !list.events.run_open(), "after the reset's close");
    begun();
    list.close();
    host.execute(&[&list]);
}
