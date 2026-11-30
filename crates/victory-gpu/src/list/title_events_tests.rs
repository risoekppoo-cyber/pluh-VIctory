//! The title's markers and events through its list's table, recorded on a
//! host list on the software adapter (`crate::title_events`): in order and
//! where they were called, beside `VICTORY_PASS_EVENTS`, across a cut at a
//! wait; with the switch off, nothing. (A list whose calls are written down:
//! `thin`'s tests.)
//!
//! The check is the count of `crate::pass_events`' test helpers (every end
//! of the innermost open event, none left open), not the debug layer, which
//! says nothing of unbalanced events on this adapter.

use windows::core::Interface;

use super::*;
use crate::object::slot;
use crate::pass_events::tests::{begun, marks};
use crate::title_events::Tally;
use crate::title_events::tests::{force, of, tallies, wide};

/// The slots of `SetMarker`, `BeginEvent` and `EndEvent` (the same in both
/// layouts).
const SET_MARKER: usize = 0x1c0;
const BEGIN_EVENT: usize = 0x1c8;
const END_EVENT: usize = 0x1d0;

type Event = extern "system" fn(This, u32, *const u8, u32);

/// A title list with a host list, and its allocator (none: no host GPU, or
/// the list's calls are written down).
fn title_list(test: &str) -> Option<(This, This)> {
    if crate::host::host().is_none() {
        eprintln!("SKIPPED {test}: no host GPU (run with VICTORY_WARP=1 VICTORY_D3D12_WARP=1)");
        return None;
    }
    let null = std::ptr::null();
    let mut allocator = null;
    assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
    let mut list = null;
    assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
    if host_list_held(list).is_none() {
        eprintln!("SKIPPED {test}: the list has no host list (its calls are written down)");
        release(list);
        release(allocator);
        return None;
    }
    Some((allocator, list))
}

fn release(object: This) -> u32 {
    slot::<extern "system" fn(This) -> u32>(object, 0x10)(object)
}

/// The title's `BeginEvent` of a text event.
fn begin(list: This, text: &str) {
    let data = wide(text);
    slot::<Event>(list, BEGIN_EVENT)(list, crate::title_events::UNICODE, data.as_ptr(), data.len() as u32);
}

/// The title's `SetMarker`.
fn mark(list: This, metadata: u32, data: &[u8]) {
    slot::<Event>(list, SET_MARKER)(list, metadata, data.as_ptr(), data.len() as u32);
}

/// The title's `EndEvent`.
fn end(list: This) {
    slot::<extern "system" fn(This)>(list, END_EVENT)(list);
}

fn close(list: This) {
    assert_eq!(slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list), S_OK);
}

/// Runs the closed list's host list on the software adapter; the debug
/// layer has nothing to say of it.
fn run(list: This) {
    let host = crate::host::host().expect("a host GPU");
    host.execute(&[host_list_held(list).expect("a host list")]);
    if let Some(error) = host.log_messages() {
        panic!("the debug layer: {error}");
    }
}

/// Stages as the log names a host pipeline (made up here), and the run's
/// event under it.
const DRAWN: &str = "[vs 0123456789abcdef, ps 89abcdef01234567]";
const RUN: &str = "draw pso vs 0123456789abcdef, ps 89abcdef01234567";

/// With both switches (`VICTORY_PASS_EVENTS=2`): the title's events and
/// markers reach the host list where it called them, inside the list's own
/// event; a run under one pipeline is ended before each of their begins and
/// ends and begun again after it, so it sits inside or beside them; an end
/// with none open is dropped; an event left open ends at the close, before
/// the list's counts. PIX's encoded form (metadata 2) goes through as given.
#[test]
fn the_titles_events_reach_the_host_list_in_order_beside_ours() {
    let _pass = crate::pass_events::tests::force(2);
    let _title = force(true);
    let Some((allocator, list)) = title_list("the_titles_events_reach_the_host_list_in_order_beside_ours") else {
        return;
    };
    let host = host_list_held(list).expect("a host list");
    begin(list, "frame");
    // As the draw state names a pipeline it sets.
    host.events.pipeline(&host.list, false, DRAWN);
    mark(list, crate::title_events::UNICODE, &wide("inside"));
    begin(list, "shadows");
    // Made up, in the shape of an encoded marker.
    mark(list, 2, &[0x02, 0, 0, 0, 0, 0, 0, 0x80]);
    end(list);
    end(list);
    end(list);
    begin(list, "left open");
    assert_eq!(host.events.titles_open(), 1, "the title's events open before the close");
    close(list);
    assert_eq!(host.events.titles_open(), 0, "after the close");
    let names = begun();
    let title = names[0].clone();
    assert!(title.starts_with("title: list ") && !title.contains("counts"), "{names:?}");
    let expected = [
        "title's frame",
        RUN,
        "title's shadows",
        RUN,
        RUN,
        RUN,
        "title's left open",
        RUN,
    ];
    assert_eq!(names[1..9], expected, "{names:?}");
    assert!(names[9].starts_with(&format!("{title} counts: ")), "{names:?}");
    assert_eq!(names[10..], ["ours: list end"], "{names:?}");
    let open = |inner: &[&str]| -> Vec<String> {
        std::iter::once(title.as_str()).chain(inner.iter().copied()).map(str::to_owned).collect()
    };
    assert_eq!(
        marks(),
        [
            (open(&["title's frame", RUN]), "title's inside".to_owned()),
            (open(&["title's frame", "title's shadows", RUN]), "title's metadata 2, 8 bytes".to_owned()),
        ],
        "the markers, where they were called"
    );
    let t = tallies();
    assert_eq!(
        [Tally::Begun, Tally::Ended, Tally::Marked, Tally::Dropped, Tally::Closed, Tally::Named].map(|w| of(t, w)),
        [3, 2, 2, 1, 1, 0],
        "begun, ended, marked, dropped, closed, named by us"
    );
    run(list);
    assert_eq!(release(list), 0);
    assert_eq!(release(allocator), 0);
}

/// With the switch off the three methods do what the stubs did: nothing
/// is recorded or counted, and the host list does not see a title call
/// (an indirect execution held back stays held).
#[test]
fn with_the_switch_off_the_titles_events_record_nothing() {
    let _pass = crate::pass_events::tests::force(1);
    let _title = force(false);
    let Some((allocator, list)) = title_list("with_the_switch_off_the_titles_events_record_nothing") else {
        return;
    };
    let host = host_list_held(list).expect("a host list");
    let calls = host.title_calls();
    begin(list, "frame");
    mark(list, crate::title_events::UNICODE, &wide("inside"));
    end(list);
    end(list);
    assert_eq!(host.title_calls(), calls, "no title call counted");
    close(list);
    let names = begun();
    assert!(names.len() == 2 && names[0].starts_with("title: list ") && names[1] == "ours: list end", "{names:?}");
    assert_eq!(marks(), Vec::new(), "markers");
    assert_eq!(tallies(), [0; 8], "counted");
    run(list);
    assert_eq!(release(list), 0);
    assert_eq!(release(allocator), 0);
}

/// A list cut at a wait for a memory value: the title's event open there
/// ends with the part before and begins again in the next part, around what
/// the title records after the wait; nothing is left open in either part,
/// and nothing counts as left open. (Our own events are off here: the
/// helpers count one stack per thread, and the next part's event begins
/// before the part before it closes.)
#[test]
fn a_cut_at_a_wait_carries_the_titles_events_into_the_next_part() {
    let _pass = crate::pass_events::tests::force(0);
    let _title = force(true);
    let Some((allocator, list)) = title_list("a_cut_at_a_wait_carries_the_titles_events_into_the_next_part") else {
        return;
    };
    let mut word = 0u64;
    let at = std::ptr::from_mut(&mut word) as u64;
    begin(list, "outer");
    begin(list, "inner");
    end(list);
    // Work in the part, so that the wait cuts: a bottom-of-pipe write.
    write32(list, at, 1, 0, 0);
    // (The title list keeps its host list in place: the D3D12 list tells.)
    let before = host_list_held(list).expect("a host list").list.as_raw();
    cut(list, ValueWait { address: at, comparison: 8, reference: 0, wide: false });
    let after = host_list_held(list).expect("a host list");
    assert_ne!(after.list.as_raw(), before, "the list was cut: a new host list");
    assert_eq!(after.events.titles_open(), 1, "the open event, in the next part");
    mark(list, crate::title_events::UNICODE, &wide("after the wait"));
    end(list);
    close(list);
    assert_eq!(after.events.titles_open(), 0, "after the close");
    assert_eq!(begun(), ["title's outer", "title's inner", "title's outer"], "begun, the next part's again");
    assert_eq!(
        marks(),
        [(vec!["title's outer".to_owned()], "title's after the wait".to_owned())],
        "the marker, in the event begun again"
    );
    let t = tallies();
    assert_eq!(
        [Tally::Begun, Tally::Ended, Tally::Carried, Tally::Closed, Tally::Dropped].map(|w| of(t, w)),
        [2, 2, 1, 0, 0],
        "begun, ended, carried, closed, dropped"
    );
    // SAFETY: one of our lists, which nobody records into now.
    assert_eq!(unsafe { &(*list.cast::<List>()).earlier }.len(), 1, "one part before the wait");
    assert_eq!(release(list), 0);
    assert_eq!(release(allocator), 0);
}

/// With device-removed data kept, a note of ours stands for each marker of
/// the title's, so that the k-th marker command stays the k-th note.
#[cfg(feature = "diagnostics")]
#[test]
fn a_note_of_ours_stands_for_a_marker_of_the_titles() {
    let Some(host) = crate::host::host() else {
        eprintln!("SKIPPED a_note_of_ours_stands_for_a_marker_of_the_titles: no host GPU (run with VICTORY_WARP=1 VICTORY_D3D12_WARP=1)");
        return;
    };
    let list = host.new_list().expect("a host list");
    let kept = list.notes_kept();
    list.stand_in_note_for_test();
    assert_eq!(list.notes_kept(), kept + 1);
    list.close();
}
