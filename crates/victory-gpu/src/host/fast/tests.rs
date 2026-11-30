//! `VICTORY_FRONT_FAST`: off, today's pass; on, every item once, the long
//! ones claimed first, the rest in blocks, and the copies as off leaves
//! them. Device-free: host copies of plain write-watched memory
//! (`Shadow::unbacked`).

use super::{BLOCK, Claims, LONG, Plan, Span, at_once, block_for, on, run, trace};
use crate::shadow::Shadow;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::ThreadId;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

const LEN: usize = 1 << 16;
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

fn bytes(at: usize, len: usize) -> Vec<u8> {
    // SAFETY: the test's own memory, written by threads that are done.
    (0..len).map(|i| unsafe { ((at + i) as *const u8).read_volatile() }).collect()
}

/// A copy of `len` bytes of title memory holding `byte` (the copy zeros):
/// (title, copy's bytes, the span of all of it).
fn copy(len: usize, byte: u8) -> (usize, usize, Span) {
    let title = alloc(len, MEM_WRITE_WATCH);
    put(title, len, byte);
    let data = alloc(len, 0);
    let shadow = Shadow::unbacked(title as u64, data as *mut u8, len as u64, false);
    (title, data, (shadow, title, title + len))
}

fn key(span: &Span) -> usize {
    Arc::as_ptr(&span.0) as usize
}

/// The items each thread ran, by their place in `spans`, in the order it
/// ran them.
fn by_thread(seen: &[(usize, ThreadId)], spans: &[Span]) -> HashMap<ThreadId, Vec<usize>> {
    let place: HashMap<usize, usize> = spans.iter().enumerate().map(|(i, s)| (key(s), i)).collect();
    let mut threads: HashMap<ThreadId, Vec<usize>> = HashMap::new();
    for (k, thread) in seen {
        threads.entry(*thread).or_default().push(place[k]);
    }
    threads
}

/// A pass of `spans` (no textures) on `fast`, every item watched: the
/// claims, and per thread what it ran.
fn traced(fast: bool, spans: &[Span], many: bool) -> (Claims, HashMap<ThreadId, Vec<usize>>) {
    let keys: Vec<usize> = spans.iter().map(key).collect();
    trace::watch(&keys);
    let claims = at_once(fast, spans.to_vec(), Vec::new(), many);
    let seen = trace::take(&keys);
    assert_eq!(seen.len(), spans.len(), "every item ran once");
    let mut once: Vec<usize> = seen.iter().map(|s| s.0).collect();
    once.sort_unstable();
    once.dedup();
    assert_eq!(once.len(), spans.len(), "no item ran twice");
    (claims, by_thread(&seen, spans))
}

#[test]
fn off_by_default() {
    if std::env::var_os("VICTORY_FRONT_FAST").is_none() && std::env::var_os("VICTORY_AB").is_none() {
        assert!(!on());
    }
}

/// Off: every item once, claimed one at a time in their order (each
/// thread's items in increasing order), and the copies refreshed.
#[test]
fn off_is_the_pass_as_it_was() {
    let made: Vec<_> = (0..70).map(|i| copy(LEN, i as u8 + 1)).collect();
    let spans: Vec<Span> = made.iter().map(|m| m.2.clone()).collect();
    let (claims, threads) = traced(false, &spans, true);
    assert_eq!(claims, Claims { claims: 70, long: 0 }, "one claim an item");
    for (thread, items) in &threads {
        assert!(items.windows(2).all(|w| w[0] < w[1]), "{thread:?} took items in their order: {items:?}");
    }
    for (i, (_, data, _)) in made.iter().enumerate() {
        assert!(bytes(*data, LEN).iter().all(|&b| b == i as u8 + 1), "copy {i} refreshed");
    }
}

/// On: a long copy among short ones is claimed first, alone; the rest in
/// blocks, each thread's in their order.
#[test]
fn on_claims_the_long_copy_first() {
    let mut made: Vec<_> = (0..40).map(|i| copy(LEN, i as u8 + 1)).collect();
    made.insert(17, copy(2 * LONG, 99));
    let spans: Vec<Span> = made.iter().map(|m| m.2.clone()).collect();
    let (claims, threads) = traced(true, &spans, true);
    let block = block_for(40, crate::shadow::helpers() + 1);
    assert_eq!(claims, Claims { claims: 1 + 40usize.div_ceil(block), long: 1 });
    // The plan's places: the long copy first, then the rest in order.
    let place = |i: usize| match i {
        17 => 0,
        i if i < 17 => i + 1,
        i => i,
    };
    let mut first_on = None;
    for (thread, items) in &threads {
        let places: Vec<usize> = items.iter().map(|&i| place(i)).collect();
        assert!(places.windows(2).all(|w| w[0] < w[1]), "{thread:?} took claims in order: {items:?}");
        if items.contains(&17) {
            first_on = Some(items[0]);
        }
    }
    assert_eq!(first_on, Some(17), "the long copy is the first its thread ran");
    for (i, (_, data, (_, from, to))) in made.iter().enumerate() {
        let want = if i == 17 { 99 } else if i < 17 { i as u8 + 1 } else { i as u8 };
        assert!(bytes(*data, to - from).iter().all(|&b| b == want), "copy {i} refreshed");
    }
}

/// On and off, the same input, the same copies after: brought up to date,
/// then some titles written, then refreshed again (checks in the items).
#[test]
fn on_leaves_the_copies_as_off_does() {
    let sets: Vec<Vec<_>> = (0..2).map(|_| (0..300).map(|i| copy(LEN, (i % 251) as u8)).collect()).collect();
    let spans = |set: &Vec<(usize, usize, Span)>| set.iter().map(|m| m.2.clone()).collect::<Vec<Span>>();
    for (set, fast) in sets.iter().zip([false, true]) {
        at_once(fast, spans(set), Vec::new(), true);
        for (i, (title, ..)) in set.iter().enumerate().filter(|(i, _)| i % 7 == 3) {
            put(title + (i % 13) * 4096, 4096, 0xEE);
        }
        at_once(fast, spans(set), Vec::new(), true);
    }
    for (i, (off, on)) in sets[0].iter().zip(&sets[1]).enumerate() {
        let (a, b) = (bytes(off.1, LEN), bytes(on.1, LEN));
        assert_eq!(a, bytes(off.0, LEN), "off: copy {i} holds its title's bytes");
        assert!(a == b, "copy {i}: on as off");
    }
}

/// On: every item once, for passes of 1, 63, 64, 65 and 1,000 items, in
/// blocks of 64 and of the size a pass that small is given, long items
/// among them or not.
#[test]
fn on_runs_every_item_once() {
    for n in [1usize, 63, 64, 65, 1000] {
        for long_every in [0usize, 10] {
            let weights = |i: usize| if long_every != 0 && i.is_multiple_of(long_every) { (i as u64 + 1) * 7 } else { 0 };
            let plans = [
                Plan::new((0..n).map(weights), crate::shadow::helpers() + 1),
                {
                    let p = Plan::new((0..n).map(weights), 1);
                    Plan::with_block(p.order[..p.long].to_vec(), p.order[p.long..].to_vec(), BLOCK)
                },
            ];
            for plan in plans {
                let block = plan.block;
                let long = plan.long;
                let claims = plan.claims();
                let runs: Arc<Vec<AtomicUsize>> = Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
                let seen = runs.clone();
                run(plan, move |i, _| {
                    seen[i].fetch_add(1, Ordering::Relaxed);
                });
                assert!(
                    runs.iter().all(|r| r.load(Ordering::Relaxed) == 1),
                    "{n} items ({long} long, blocks of {block}, {claims} claims): each once"
                );
            }
        }
    }
}

/// The plan: long items first, longest first (equal ones in their order),
/// one a claim; the rest in their order, a block a claim, the last block
/// what is left.
#[test]
fn the_plan_puts_long_items_first() {
    let weights = [0, 5, 0, 9, 5, 0, 0];
    let plan = Plan::new(weights.into_iter(), 1);
    assert_eq!(plan.order, [3, 1, 4, 0, 2, 5, 6]);
    assert_eq!(plan.long, 3);
    assert_eq!((0..plan.long).map(|c| plan.claim(c)).collect::<Vec<_>>(), [[3], [1], [4]]);
    for n in [1usize, 63, 64, 65, 1000] {
        let plan = Plan::with_block(vec![], (0..n).collect(), BLOCK);
        assert_eq!(plan.claims(), n.div_ceil(BLOCK), "{n} items");
        let all: Vec<usize> = (0..plan.claims()).flat_map(|c| plan.claim(c).to_vec()).collect();
        assert_eq!(all, (0..n).collect::<Vec<_>>(), "{n} items: each once, in order");
        assert!((0..plan.claims()).all(|c| plan.claim(c).len() <= BLOCK));
    }
    assert_eq!(block_for(6455, 9), BLOCK, "a world pass: blocks of 64");
    assert_eq!(block_for(100, 9), 1, "a small pass: one at a time, every thread busy");
    assert_eq!(block_for(0, 9), 1);
}
