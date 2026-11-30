//! A pass of items on the threads kept for refreshes, joined later
//! (`VICTORY_REFRESH_JOIN=late`): per item, or all of it.
//!
//! - An item's end is published by a `Release` store of [`DONE`], then the
//!   pass's mutex and a wake of every waiter; every join that returns has
//!   made an `Acquire` load of it (the item's state, or the count of items
//!   left under the mutex), the path that finds it done already included.
//! - A waiter runs only items of its own pass that nobody took. It never
//!   takes jobs off the helpers' queue, so a joiner that holds a lock (a
//!   list's steps) runs nothing but this pass's items, which take none of
//!   its locks.
//! - Helpers never wait for a pass; an item's own spread work
//!   (`crate::shadow::wide`, nested) makes progress as it does today.
//! - An item that panics ends the pass: the item counts as done, those not
//!   begun are ended unrun, and the next join panics on the joining thread
//!   once nothing of the pass runs any more. A pass dropped unjoined is
//!   joined in `Drop` (quietly while the thread unwinds).
//! - The work owns what it reads: no list, nor its steps, is locked by it.

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

const TODO: u8 = 0;
const RUNNING: u8 = 1;
const DONE: u8 = 2;

struct Shared {
    state: Box<[AtomicU8]>,
    /// The next item to look at, for those that take the rest.
    next: AtomicUsize,
    /// Items not done.
    left: Mutex<usize>,
    ended: Condvar,
    failed: AtomicBool,
    work: Box<dyn Fn(usize) + Send + Sync>,
}

impl Shared {
    fn claim(&self, i: usize) -> bool {
        self.state[i].compare_exchange(TODO, RUNNING, Ordering::Acquire, Ordering::Relaxed).is_ok()
    }

    /// Item `i`, claimed by this thread.
    fn run(&self, i: usize) {
        // After a failure nothing more is begun.
        if !self.failed.load(Ordering::Acquire)
            && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| (self.work)(i))).is_err()
        {
            self.failed.store(true, Ordering::Release);
        }
        self.state[i].store(DONE, Ordering::Release);
        let mut left = self.left.lock().unwrap_or_else(|e| e.into_inner());
        *left -= 1;
        drop(left);
        self.ended.notify_all();
    }

    /// Takes the items nobody took, one at a time.
    fn drain(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.state.len() {
                return;
            }
            if self.claim(i) {
                self.run(i);
            }
        }
    }
}

/// A pass begun with [`Pass::begin`].
#[derive(Default)]
pub(in crate::host) struct Pass {
    shared: Option<Arc<Shared>>,
    /// Nanoseconds this thread spent in its joins running items, and
    /// waiting.
    pub(in crate::host) ran_ns: u64,
    pub(in crate::host) waited_ns: u64,
    pub(in crate::host) joins: u64,
}

impl Pass {
    /// `work` of every number under `n`, begun on the kept threads, as many
    /// of them as there are items; this thread takes none now.
    pub(in crate::host) fn begin(n: usize, work: impl Fn(usize) + Send + Sync + 'static) -> Pass {
        if n == 0 {
            return Pass::default();
        }
        let shared = Arc::new(Shared {
            state: (0..n).map(|_| AtomicU8::new(TODO)).collect(),
            next: AtomicUsize::new(0),
            left: Mutex::new(n),
            ended: Condvar::new(),
            failed: AtomicBool::new(false),
            work: Box::new(work),
        });
        let jobs = (0..n.min(crate::shadow::helpers()))
            .map(|_| {
                let shared = shared.clone();
                Box::new(move || shared.drain()) as Box<dyn FnOnce() + Send>
            })
            .collect();
        crate::shadow::wide_spawn(jobs);
        Pass { shared: Some(shared), ..Pass::default() }
    }

    /// Whether the pass is open (begun and not joined whole).
    pub(in crate::host) fn open(&self) -> bool {
        self.shared.is_some()
    }

    /// Whether item `i` is done (an `Acquire` load); `true` once joined.
    #[cfg(test)]
    pub(in crate::host) fn done(&self, i: usize) -> bool {
        self.shared.as_ref().is_none_or(|s| s.state[i].load(Ordering::Acquire) == DONE)
    }

    /// Returns when item `i` is done: run here if nobody took it, else
    /// waited for.
    pub(in crate::host) fn join_item(&mut self, i: usize) {
        let Some(shared) = self.shared.clone() else {
            return;
        };
        if shared.state[i].load(Ordering::Acquire) != DONE {
            self.joins += 1;
            let began = std::time::Instant::now();
            if shared.claim(i) {
                shared.run(i);
                self.ran_ns += began.elapsed().as_nanos() as u64;
            } else {
                let mut left = shared.left.lock().unwrap_or_else(|e| e.into_inner());
                while shared.state[i].load(Ordering::Acquire) != DONE {
                    left = shared.ended.wait(left).unwrap_or_else(|e| e.into_inner());
                }
                drop(left);
                self.waited_ns += began.elapsed().as_nanos() as u64;
            }
        }
        if shared.failed.load(Ordering::Acquire) {
            self.join();
        }
    }

    /// Returns when every item is done: those nobody took are run here, the
    /// others waited for. Panics if an item did.
    pub(in crate::host) fn join(&mut self) {
        let failed = self.end(true);
        if failed && !std::thread::panicking() {
            panic!("a refresh on another thread panicked (VICTORY_REFRESH_JOIN=late)");
        }
    }

    /// Ends the pass: runs what is left here if `help`, else ends it unrun;
    /// waits for the rest. Whether an item failed.
    fn end(&mut self, help: bool) -> bool {
        let Some(shared) = self.shared.take() else {
            return false;
        };
        self.joins += 1;
        let began = std::time::Instant::now();
        if help {
            shared.drain();
        } else {
            shared.failed.store(true, Ordering::Release);
            shared.drain();
        }
        let ran = began.elapsed().as_nanos() as u64;
        let mut left = shared.left.lock().unwrap_or_else(|e| e.into_inner());
        while *left > 0 {
            left = shared.ended.wait(left).unwrap_or_else(|e| e.into_inner());
        }
        drop(left);
        self.ran_ns += ran;
        self.waited_ns += (began.elapsed().as_nanos() as u64).saturating_sub(ran);
        shared.failed.load(Ordering::Acquire)
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.end(false);
        } else {
            self.join();
        }
    }
}
