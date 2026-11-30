//! `crate::title_events`: the switch, the balance rules and the data a call
//! records, without a card. The recording on a host list is tested with the
//! lists (`crate::list`'s `title_events_tests`, and the thin path in
//! `crate::list::thin`).

use std::cell::Cell;

use super::{MOST, Open, Stack, Tally, UNICODE, parse};

thread_local! {
    /// The switch as a test sets it on its own thread (`None`: as the
    /// environment says).
    pub(super) static FORCED: Cell<Option<bool>> = const { Cell::new(None) };
    /// [`super::tally`] on this thread, by [`Tally`].
    static TALLIES: Cell<[u64; 8]> = const { Cell::new([0; 8]) };
}

pub(super) fn tallied(what: Tally, n: u64) {
    TALLIES.with(|t| {
        let mut all = t.get();
        all[what as usize] += n;
        t.set(all);
    });
}

/// Counted on this thread since the last call, by [`Tally`].
pub(crate) fn tallies() -> [u64; 8] {
    TALLIES.with(|t| t.replace([0; 8]))
}

/// What [`tallies`] gave of `what`.
pub(crate) fn of(tallies: [u64; 8], what: Tally) -> u64 {
    tallies[what as usize]
}

/// The switch set on this thread until dropped.
pub(crate) struct Forced;

pub(crate) fn force(on: bool) -> Forced {
    FORCED.with(|f| f.set(Some(on)));
    tallies();
    Forced
}

impl Drop for Forced {
    fn drop(&mut self) {
        FORCED.with(|f| f.set(None));
    }
}

/// `text` as a title's text event carries it: UTF-16 with its terminating
/// zero.
pub(crate) fn wide(text: &str) -> Vec<u8> {
    text.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect()
}

fn event(text: &str) -> Open {
    Open { metadata: UNICODE, data: wide(text).into() }
}

#[test]
fn the_switch_is_on_for_1_alone() {
    assert!(!parse(None), "unset");
    for off in ["0", "", "on", "2", "true", " 1"] {
        assert!(!parse(Some(off.as_ref())), "{off:?}");
    }
    assert!(parse(Some("1".as_ref())), "1");
    if std::env::var_os("VICTORY_TITLE_EVENTS").is_none() {
        assert!(!super::on(), "the switch unset reads off");
    }
}

/// An end with none of the title's events open is dropped and counted; an
/// end ends the innermost open; events left open at the list's close are
/// given back to be ended there, outermost first, and counted.
#[test]
fn an_end_with_none_open_is_dropped_and_what_is_left_open_ends_at_the_close() {
    tallies();
    let mut s = Stack::default();
    assert_eq!(s.end(), None, "an end with none open");
    s.begin(event("a"));
    s.begin(event("b"));
    assert_eq!(s.end(), Some(event("b")), "the innermost ends");
    s.begin(event("c"));
    assert_eq!(s.depth(), 2);
    assert_eq!(s.close(), [event("a"), event("c")], "left open, outermost first");
    assert_eq!(s.depth(), 0, "after the close");
    assert_eq!(s.end(), None, "an end after the close");
    assert_eq!(s.close(), [], "a second close");
    let t = tallies();
    assert_eq!(
        [Tally::Begun, Tally::Ended, Tally::Dropped, Tally::Closed, Tally::Carried].map(|w| of(t, w)),
        [3, 1, 2, 2, 0],
        "begun, ended, dropped, closed, carried"
    );
}

/// A list cut at a wait: the events open at the cut leave the part before
/// (whose close then has none left), and the next part has them again, in
/// the same nesting; they are counted as carried, not as left open.
#[test]
fn a_cut_carries_the_open_events_into_the_next_part() {
    tallies();
    let mut before = Stack::default();
    before.begin(event("outer"));
    before.begin(event("inner"));
    let carried = before.carry();
    assert_eq!(carried, [event("outer"), event("inner")], "outermost first");
    assert_eq!(before.close(), [], "nothing left at the part's close");
    let mut next = Stack::default();
    for e in carried {
        next.again(e);
    }
    assert_eq!(next.end(), Some(event("inner")));
    assert_eq!(next.end(), Some(event("outer")));
    assert_eq!(next.end(), None);
    let t = tallies();
    assert_eq!(
        [Tally::Begun, Tally::Ended, Tally::Dropped, Tally::Closed, Tally::Carried].map(|w| of(t, w)),
        [2, 2, 1, 0, 2],
        "begun, ended, dropped, closed, carried"
    );
}

/// A call's data is copied as given, PIX's encoded form (metadata 2)
/// included; none, more than [`MOST`] bytes, or bytes that cannot be read
/// get a name of ours (UTF-16, metadata 0), counted.
#[cfg(windows)]
#[test]
fn data_is_copied_as_given_or_named_by_us() {
    use super::given;
    tallies();
    // Made up, in the shape of an encoded event: words, not text.
    let blob = [0x02u8, 0, 0, 0, 0, 0, 0, 0x80, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    let (metadata, data) = given(2, blob.as_ptr(), blob.len() as u32);
    assert_eq!((metadata, &*data), (2, &blob[..]), "as given");
    let text = wide("a pass");
    let (metadata, data) = given(UNICODE, text.as_ptr(), text.len() as u32);
    assert_eq!((metadata, &*data), (UNICODE, &text[..]), "text as given");
    let most = vec![7u8; MOST];
    let (metadata, data) = given(2, most.as_ptr(), MOST as u32);
    assert_eq!((metadata, data.len()), (2, MOST), "the most there may be");
    assert_eq!(of(tallies(), Tally::Named), 0, "none of those named by us");
    let over = vec![7u8; MOST + 1];
    let ours = |(metadata, data): (u32, std::borrow::Cow<'static, [u8]>)| {
        metadata == UNICODE && data.len() >= 4 && data.len() % 2 == 0 && data.ends_with(&[0, 0])
    };
    assert!(ours(given(2, std::ptr::null(), 8)), "no data");
    assert!(ours(given(2, blob.as_ptr(), 0)), "no bytes");
    assert!(ours(given(2, over.as_ptr(), over.len() as u32)), "too much");
    // A page that is not there (the first of the address space).
    assert!(ours(given(2, std::ptr::without_provenance(0x10), 8)), "not readable");
    assert_eq!(of(tallies(), Tally::Named), 4, "named by us");
}

/// The queues' markers and events are counted with the switch on, and
/// nothing is done with them either way.
#[test]
fn the_queues_calls_are_counted_with_the_switch_on_alone() {
    {
        let _off = force(false);
        super::queue_call();
        assert_eq!(tallies(), [0; 8], "off");
    }
    let _on = force(true);
    super::queue_call();
    super::queue_call();
    assert_eq!(of(tallies(), Tally::Queue), 2, "on");
}
