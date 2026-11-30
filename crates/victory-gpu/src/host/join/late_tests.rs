//! The rules of the late join (`super`'s list), each with a test that fails
//! if the rule is broken, and where the race is real a control that breaks
//! it on purpose (the join left out) and finds the wrong bytes. Device-free:
//! host copies of plain write-watched memory (`Shadow::unbacked`).

use super::super::Batch;
use super::pass::Pass;
use super::{COUNT, Need, gate, late, late_enabled};
use crate::shadow::Shadow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

const LEN: usize = 4 << 16;
const MEM_WRITE_WATCH: u32 = 0x20_0000;

fn alloc(len: usize, flags: u32) -> usize {
    // SAFETY: a plain allocation (never given back: copies of it stay in the
    // write watch's books).
    let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT | flags, PAGE_READWRITE) } as usize;
    assert_ne!(at, 0);
    at
}

fn put(at: usize, len: usize, byte: u8) {
    // SAFETY: the test's own memory.
    unsafe { std::ptr::write_bytes(at as *mut u8, byte, len) };
}

fn holds(at: usize, from: usize, to: usize, byte: u8) -> bool {
    // SAFETY: the test's own memory, written by threads that are done.
    (from..to).all(|i| unsafe { ((at + i) as *const u8).read_volatile() } == byte)
}

/// Title memory of [`LEN`] bytes holding `byte`, and a copy of it that holds
/// zeros: (title, copy's bytes, copy, its key).
fn copy(byte: u8) -> (usize, usize, Arc<Shadow>, usize) {
    let title = alloc(LEN, MEM_WRITE_WATCH);
    put(title, LEN, byte);
    let data = alloc(LEN, 0);
    let copy = Shadow::unbacked(title as u64, data as *mut u8, LEN as u64, false);
    let key = Arc::as_ptr(&copy) as usize;
    (title, data, copy, key)
}

/// A batch whose front pass, joined late, refreshes all of `copy`, its one
/// item held at its start on a helper until the test lets it go.
fn held_front(copy: &Arc<Shadow>, title: usize, key: usize, asking_end: Option<fn()>) -> (Batch, gate::Held) {
    let mut batch = Batch { front: true, ..Batch::default() };
    batch.ahead.insert(key, (title, title + LEN));
    batch.join.items.insert(key, 0);
    let held = gate::hold(key);
    batch.front_late(vec![(copy.clone(), title, title + LEN)], Vec::new(), false, asking_end);
    gate::entered(key);
    (batch, held)
}

/// Rule 1: a range of a copy given to shaders comes after the copy's
/// refresh. The shaders start from the title's bytes.
#[test]
fn a_shader_write_joins_its_copy() {
    let (title, data, copy, key) = copy(7);
    let (mut batch, _held) = held_front(&copy, title, key, None);
    let release = gate::release_in(key, 30);
    batch.flush_one(&copy);
    copy.writing(title + 100, 64);
    release.join().unwrap();
    batch.join_front();
    assert!(holds(data, 0, LEN, 7), "the copy holds the title's bytes, under the shaders' range too");
}

/// Control for rule 1: the range given before the refresh (no join) is left
/// old by it.
#[test]
fn unjoined_a_shader_write_leaves_its_range_old() {
    let (title, data, copy, key) = copy(7);
    let (mut batch, _held) = held_front(&copy, title, key, None);
    copy.writing(title + 100, 64);
    gate::release(key);
    batch.join_front();
    assert!(holds(data, 0, 100, 7) && holds(data, 164, LEN, 7), "refreshed around the range");
    assert!(holds(data, 100, 164, 0), "the range the shaders start from stays old: the race is real");
}

/// Rule 1 again: a refresh of the same copy outside the front's span waits
/// for the front's item, then brings the rest.
#[test]
fn a_refresh_beside_the_front_joins_its_item() {
    let (title, data, copy, key) = copy(7);
    let mut batch = Batch { front: true, ..Batch::default() };
    batch.ahead.insert(key, (title, title + LEN / 2));
    batch.join.items.insert(key, 0);
    let _held = gate::hold(key);
    batch.front_late(vec![(copy.clone(), title, title + LEN / 2)], Vec::new(), false, None);
    gate::entered(key);
    let release = gate::release_in(key, 30);
    batch.add(&copy, title + LEN / 2, LEN / 2);
    batch.flush_one(&copy);
    assert!(batch.join.front.done(0), "the item is done before the copy is refreshed again");
    release.join().unwrap();
    batch.join_front();
    assert!(holds(data, 0, LEN, 7));
}

/// Rule 2: a title write comes after the whole pass, which holds the bytes
/// from before it.
#[test]
fn a_title_write_joins_the_pass() {
    let (title, data, copy, key) = copy(7);
    let (mut batch, _held) = held_front(&copy, title, key, None);
    let release = gate::release_in(key, 30);
    batch.need(Need::Title);
    assert!(!batch.join.front.open(), "joined whole");
    // What a copy of the title's then writes.
    put(title, LEN, 9);
    release.join().unwrap();
    assert!(holds(data, 0, LEN, 7), "the front holds the bytes from before the write");
}

/// Control for rule 2: written while the pass runs, the front brings the
/// bytes from after.
#[test]
fn unjoined_a_title_write_reaches_the_pass() {
    let (title, data, copy, key) = copy(7);
    let (mut batch, _held) = held_front(&copy, title, key, None);
    put(title, LEN, 9);
    gate::release(key);
    batch.join_front();
    assert!(holds(data, 0, LEN, 9), "the race is real: the front saw the write");
}

/// Rule 2: a step of ours (host memory) joins the pass too.
#[test]
fn a_step_of_ours_joins_the_pass() {
    let (title, data, copy, key) = copy(7);
    let (mut batch, _held) = held_front(&copy, title, key, None);
    let release = gate::release_in(key, 30);
    batch.need(Need::Host);
    assert!(!batch.join.front.open());
    assert!(holds(data, 0, LEN, 7));
    release.join().unwrap();
}

/// Rule 2: fills go on beside the pass: the item is still held after them.
#[test]
fn a_fill_goes_on_beside_the_pass() {
    let (title, data, copy, key) = copy(7);
    let (mut batch, _held) = held_front(&copy, title, key, None);
    let (src, dst) = (alloc(4096, 0), alloc(4096, 0));
    put(src, 4096, 5);
    batch.fills.push((dst, src, 4096));
    batch.fill();
    assert!(holds(dst, 0, 4096, 5), "filled");
    assert!(batch.join.front.open() && !batch.join.front.done(0), "a fill does not join the pass");
    gate::release(key);
    batch.join_front();
    assert!(holds(data, 0, LEN, 7));
}

/// Rule 3: an asking the pass made ends after its last item, not when it is
/// begun.
#[test]
fn the_passes_asking_ends_after_its_last_item() {
    static DATA: AtomicUsize = AtomicUsize::new(0);
    // 0: not ended; 1: ended with the item not done; 2: ended after it.
    static ENDED: AtomicUsize = AtomicUsize::new(0);
    fn end() {
        let data = DATA.load(Ordering::Acquire);
        ENDED.store(if holds(data, 0, LEN, 7) { 2 } else { 1 }, Ordering::Release);
    }
    let (title, data, copy, key) = copy(7);
    DATA.store(data, Ordering::Release);
    let (mut batch, _held) = held_front(&copy, title, key, Some(end));
    assert_eq!(ENDED.load(Ordering::Acquire), 0, "not ended while the pass is begun");
    gate::release(key);
    batch.join_front();
    assert_eq!(ENDED.load(Ordering::Acquire), 2, "ended once the item was done");
}

/// Rule 4: at the end, the buffers are done before the snapshots, a texture
/// may still run beside them, and the textures are done (the snapshots
/// taken) before the submission's asking ends.
#[test]
fn the_last_textures_go_beside_the_snapshots_and_end_before_the_asking() {
    if !super::super::wide_textures() {
        // One thread for textures here: nothing goes beside anything.
        return;
    }
    let (title, data, copy, _) = copy(7);
    let mut batch = Batch::default();
    batch.add(&copy, title, LEN);
    let texture = Box::into_raw(Box::new(0u8)) as usize;
    let _held = gate::hold(texture);
    let done = Arc::new(AtomicUsize::new(0));
    let (a, b) = (done.clone(), done.clone());
    batch.join.test_textures = vec![
        Arc::new(move || {
            gate::at(texture);
            a.fetch_add(1, Ordering::AcqRel);
        }),
        Arc::new(move || {
            b.fetch_add(1, Ordering::AcqRel);
        }),
    ];
    let snapped = AtomicBool::new(false);
    let ended = AtomicBool::new(false);
    let mut release = None;
    batch.finish_late(
        || {
            assert!(holds(data, 0, LEN, 7), "the buffers are refreshed before the snapshots");
            assert!(done.load(Ordering::Acquire) < 2, "a texture still runs beside the snapshots");
            snapped.store(true, Ordering::Release);
            release = Some(gate::release_in(texture, 30));
        },
        || {
            assert_eq!(done.load(Ordering::Acquire), 2, "the textures are done before the asking ends");
            assert!(snapped.load(Ordering::Acquire), "after the snapshots");
            ended.store(true, Ordering::Release);
        },
    );
    assert!(ended.load(Ordering::Acquire));
    release.unwrap().join().unwrap();
}

/// Rule 5 (completion): every item runs once, for none, one and many; an
/// item joined is done and what it wrote is seen.
#[test]
fn every_item_runs_once_and_a_joined_item_is_seen() {
    for n in [0usize, 1, 2, 7, 1000] {
        let runs: Arc<Vec<AtomicUsize>> = Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
        let seen = runs.clone();
        let mut pass = Pass::begin(n, move |i| {
            seen[i].fetch_add(1, Ordering::Relaxed);
        });
        for i in (0..n).rev().step_by(3) {
            pass.join_item(i);
            assert!(pass.done(i));
            assert_eq!(runs[i].load(Ordering::Relaxed), 1, "item {i} of {n} joined, its work seen");
        }
        pass.join();
        assert!(runs.iter().all(|r| r.load(Ordering::Relaxed) == 1), "{n} items, each once");
    }
}

/// Rule 6 (progress): items that spread work of their own
/// (`crate::shadow::wide`, as a long refresh does) finish, on helpers or on
/// the joining thread.
#[test]
fn items_that_spread_work_of_their_own_finish() {
    let total = Arc::new(AtomicU64::new(0));
    let count = total.clone();
    let mut pass = Pass::begin(9, move |_| {
        let count = count.clone();
        crate::shadow::wide_each(4, move |_| {
            count.fetch_add(1, Ordering::Relaxed);
        });
    });
    pass.join();
    assert_eq!(total.load(Ordering::Relaxed), 36, "every item, and its own spread work, done");
}

/// Rule 6 (progress): with every helper held by other work, the join runs
/// the pass's items itself and nothing else: a job queued behind the held
/// ones does not run on the joining thread.
#[test]
fn a_waiter_runs_only_its_own_items() {
    let latch = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let foreign: Arc<std::sync::Mutex<Option<std::thread::ThreadId>>> = Arc::default();
    let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
    for _ in 0..crate::shadow::helpers() {
        let latch = latch.clone();
        jobs.push(Box::new(move || {
            let mut open = latch.0.lock().unwrap();
            while !*open {
                open = latch.1.wait(open).unwrap();
            }
        }));
    }
    let on = foreign.clone();
    jobs.push(Box::new(move || *on.lock().unwrap() = Some(std::thread::current().id())));
    crate::shadow::wide_spawn(jobs);
    let me = std::thread::current().id();
    let total = Arc::new(AtomicU64::new(0));
    let count = total.clone();
    let mut pass = Pass::begin(5, move |_| {
        count.fetch_add(1, Ordering::Relaxed);
    });
    pass.join();
    assert_eq!(total.load(Ordering::Relaxed), 5, "every item done with the helpers held");
    assert_ne!(*foreign.lock().unwrap(), Some(me), "the joiner ran nothing of another's");
    *latch.0.lock().unwrap() = true;
    latch.1.notify_all();
}

/// Rule 7 (failure): an item that panics ends the pass, the join panics on
/// the joining thread once nothing of it runs, and a later pass still runs.
#[test]
fn a_panicking_item_ends_the_pass_and_the_join_panics() {
    let mut pass = Pass::begin(64, |i| {
        if i == 5 {
            panic!("item 5 of the test fails");
        }
    });
    let joined = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pass.join()));
    assert!(joined.is_err(), "the join panics");
    assert!(!pass.open());
    let runs = Arc::new(AtomicUsize::new(0));
    let seen = runs.clone();
    let mut later = Pass::begin(16, move |_| {
        seen.fetch_add(1, Ordering::Relaxed);
    });
    later.join();
    assert_eq!(runs.load(Ordering::Relaxed), 16, "the helpers live on");
}

/// Rule 8: off unless asked, and off with prelude uploads.
#[test]
fn the_switch() {
    assert!(!late_enabled(None, false));
    assert!(!late_enabled(Some("1"), false));
    assert!(late_enabled(Some("late"), false));
    assert!(!late_enabled(Some("late"), true), "the prelude's upload decisions keep the pass as it is");
    if std::env::var_os("VICTORY_REFRESH_JOIN").is_none() {
        assert!(!late(), "off by default");
    }
}

/// The count: a front pass then a need is one window, of that kind, no
/// longer than the time between; a second need adds nothing. (The statics are
/// the process's: other tests may add to them, never take away.)
#[test]
fn a_need_closes_the_front_window() {
    let mut batch = Batch::default();
    let before: Vec<u64> = COUNT.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    batch.front_waited(5_000_000, 4_000_000);
    std::thread::sleep(std::time::Duration::from_millis(2));
    batch.need(Need::Title);
    batch.need(Need::Shader);
    let now: Vec<u64> = COUNT.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    assert!(now[0] > before[0]);
    assert!(now[2] - before[2] >= 4_000_000);
    assert!(now[3] - before[3] >= 2_000_000, "the window is the time to the need");
    assert!(now[4] - before[4] >= 2_000_000);
    assert!(now[6] > before[6], "counted as a title write");
    assert!(batch.join.window.is_none());
}

/// The count: the last textures' wait is counted only in the last flush,
/// with the snapshots after it.
#[test]
fn the_last_textures_are_counted_with_the_snapshots() {
    let mut batch = Batch::default();
    batch.textures_waited(1_000);
    assert!(batch.join.last_waited.is_none(), "not the last flush");
    batch.join.last = true;
    batch.textures_waited(3_000_000);
    batch.join.last = false;
    let before = COUNT[13].load(Ordering::Relaxed);
    batch.snapshots_took(1_000_000);
    assert!(COUNT[13].load(Ordering::Relaxed) - before >= 1_000_000);
    assert!(batch.join.last_waited.is_none());
}
