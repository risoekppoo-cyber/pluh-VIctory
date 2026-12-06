//! Fewer and shorter holds of the guards' lock with the protocol as it is
//! (`VICTORY_GUARDS_LEAN=1`, [`on`]), and what the lock is held for in
//! [`super::guard`] and the write fault handler, counted (diagnostics
//! builds): the line beside the guards' account ([`line`]).
//!
//! The account (`VICTORY_GUARDS_ACCOUNT=1`) says how long each site holds
//! the lock; the asking line's "changing protections" sums every change of
//! protection on every thread. Neither says how much of `guard()`'s holds is
//! the calls that make blocks read-only, how much of that is other views'
//! blocks (alias protects, a call a block), and how much is the walk and the
//! notes around them; nor how many of the fault handler's takes opened
//! nothing (146 a frame of 654 in a measured run).
//!
//! The levers move no change of protection out of the lock and add no edge
//! to the order of locks: every one of them is a take of the guards' lock
//! that today's code makes and that they leave out, or a hold that does the
//! same work with less around it. Each lever's argument is at its function.

#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicU64;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::Ordering::Relaxed;
#[cfg(test)]
use crate::watch::HookKey as _;

/// Whether the levers are on (`VICTORY_GUARDS_LEAN=1`; off unless asked
/// for, or flipped while the title runs by `VICTORY_AB`): [`one_hold`],
/// [`look`], [`open_one`] and [`prune`].
/// Read once a call of [`super::guard`] and once a write fault, so a flip
/// takes effect between them.
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = ON_IN_TEST.get() {
        return on;
    }
    asked_for!("VICTORY_GUARDS_LEAN")
}

#[cfg(test)]
thread_local! {
    /// [`on`], for this thread (`None`: the switch).
    pub(super) static ON_IN_TEST: crate::watch::Hook<Option<bool>> = const { crate::watch::Hook::new(None) };
    /// This thread's takes of the guards' lock.
    pub(super) static TAKES_IN_TEST: crate::watch::Hook<u32> = const { crate::watch::Hook::new(0) };
}

/// Lever (a), one take of the lock when [`super::guard`] has nothing to ask
/// Windows: whether the hold that found the range not all clean is kept for
/// the walk, with [`super::rest`] read before it was taken. With nothing to
/// ask (no hole that an ordinary commit may have filled), the walk is taken
/// at once in a hold of its own today.
///
/// Correctness: the lock is let go between the two only so that Windows is
/// asked about the holes with it free (an asking holds its range, `ASKING`,
/// so no other thread asks about the same pages meanwhile). With no
/// question, what the kept hold does is what today's code does in the
/// interleaving where its second take comes before any other thread's:
/// the same notes, read and changed under the same lock, in the same order,
/// and every change of protection still made under it. Nothing new is held
/// across anything: the hold is the two holds with the hand-over left out.
///
/// What it takes back: a take and a hand-over a call, and the wait for the
/// second take (38 waits a frame at that site in that run; some of that wait
/// moves to other sites). The work held is the same.
pub(super) fn one_hold(lean: bool, unsure: &[usize]) -> bool {
    let kept = lean && unsure.is_empty();
    #[cfg(test)]
    if kept {
        ran(KEPT);
    }
    kept
}

/// What [`look`] found.
pub(super) enum Look {
    /// The block is open: the store is made again, with no take.
    Open,
    /// The lock came free, and is taken (as today's take would have it).
    Taken(super::GuardsHeld),
    /// Not known: today's take, waiting for the lock.
    Undecided,
}

/// How long [`look`] looks at most.
pub(super) const LOOK: std::time::Duration = std::time::Duration::from_micros(50);

/// Lever (b), the fault handler's bounded look before it waits for the
/// lock. A write fault on a guarded block that finds it still read-only
/// takes the lock to open it; if another thread holds the lock, this looks
/// again, for [`LOOK`] at most, at the handler's own test (the block no
/// longer ours read-only, `PROTECTED`, and writable), and takes the lock
/// the moment it is free.
///
/// Why: a second thread faulting on a block a first is opening under the
/// lock finds `PROTECTED` still set (it is cleared after the read-write
/// call, in `unguard`), queues for the lock behind the opener and whoever
/// else waits, takes it, finds nothing to open and goes round: 146 of 654
/// takes a frame in that run, each a place in the queue the others waited
/// behind.
///
/// Correctness:
/// - The return without a take is on exactly today's condition, the one
///   the handler tests at the top of each round: `PROTECTED` clear and the
///   address committed read-write. A block guarded again between (its bit is
///   set before it is made read-only) fails it as it does today, and goes on
///   to the lock.
/// - While it looks, the thread holds nothing: no lock, no bit, no record,
///   and has changed nothing. It allocates nothing and waits on nothing but
///   time, and the time is bounded.
/// - Whenever the look cannot decide (the block still ours, or no longer
///   ours and not writable, or the time up) the take is today's, waiting
///   for the lock, and what follows is unchanged. If the lock comes free
///   first, it is taken without the wait: today's take, which tries for it
///   first too.
/// - If no one holds the lock at the start, it is taken at once, as today:
///   the first fault on a block waits for nothing new.
#[cfg_attr(feature = "diagnostics", track_caller)]
pub(super) fn look(block: usize, at: usize) -> Look {
    if let Some(g) = super::guards_free() {
        return Look::Taken(g);
    }
    #[cfg(test)]
    {
        ran(LOOKED);
        fault_stage(FAULT_LOOKING);
    }
    #[cfg(feature = "diagnostics")]
    add(N::Looks, 1);
    let (began, most) = (std::time::Instant::now(), bound());
    loop {
        if !super::PROTECTED.any(block, block + 1) {
            let open = super::writable(at);
            #[cfg(feature = "diagnostics")]
            add(if open { N::LookOpen } else { N::LookUndecided }, 1);
            return if open { Look::Open } else { Look::Undecided };
        }
        if let Some(g) = super::guards_free() {
            #[cfg(feature = "diagnostics")]
            add(N::LookFree, 1);
            return Look::Taken(g);
        }
        if began.elapsed() >= most {
            #[cfg(feature = "diagnostics")]
            add(N::LookUndecided, 1);
            return Look::Undecided;
        }
        for _ in 0..64 {
            std::hint::spin_loop();
        }
    }
}

/// Lever (c), a write fault's open of its one block with no list made: what
/// [`super::open`] does for the range `[at, at + 1)` under the lock. Today
/// that collects the block's guarded blocks and its blocks marked as views
/// of one page into two lists, a `Vec` each, though there is one block:
/// the handler allocated under the lock, which a vectored handler is better
/// without, and a few hundred nanoseconds of
/// the fault's hold. A block marked as a view of a page shown elsewhere
/// goes today's way, whole, through [`super::open`]: its other views are
/// looked up and told, and that open still makes its lists (it allocates);
/// only a block with no such mark is opened with none.
///
/// Correctness: for a block not so marked, today's `open` has an empty list
/// of marks, tells nothing and takes no mark away, and gives back the one
/// block if it is ours read-only (`unguard` of it, or of nothing). This does
/// exactly that, in the same order (the notes and bits first, then the
/// read-write call, then `PROTECTED`), and answers the same number. The
/// mark is read under the lock as today, and it is set under the lock only
/// (`cover`, `protect_alias`), so it cannot appear between the look and
/// the open. The order of a store beside a locked open is untouched: the marked case is today's code.
pub(super) fn open_one(g: &mut super::Guards, at: usize) -> usize {
    #[cfg(test)]
    ran(OPEN_ONE);
    let block = at / super::BLOCK;
    if g.aliased.contains(block) {
        return super::open(g, at, at + 1);
    }
    let here = g.protected.contains(block);
    #[cfg(test)]
    {
        ONE_BLOCK_IN_TEST.set(ONE_BLOCK_IN_TEST.get() + 1);
        super::open_stage(super::OPEN_GIVING);
    }
    super::unguard(g, if here { std::slice::from_ref(&block) } else { &[] });
    #[cfg(test)]
    super::open_stage(super::OPEN_TOLD);
    #[cfg(feature = "diagnostics")]
    add(N::OneBlock, 1);
    usize::from(here)
}

/// Lever (c)'s other half: the prune of the blocks opened by faults (when
/// 8,192 are noted) reads the clock once, not once an entry. An entry is
/// kept if it was opened less than its time ago at that one reading, at
/// most the prune's own few microseconds longer than today's; a block kept
/// longer only rests longer (it counts as written at each asking meanwhile,
/// as entries older than that are kept between prunes today), so nothing
/// is missed.
pub(super) fn prune(opened: &mut super::Opens, keep: impl Fn(std::time::Duration, std::time::Duration) -> bool) {
    #[cfg(test)]
    ran(PRUNED);
    let now = std::time::Instant::now();
    opened.retain(|_, (at, hot)| keep(now.saturating_duration_since(*at), *hot));
}

/// The lean paths that ran, of every thread: a guard's kept hold
/// ([`one_hold`]), a fault's look with the lock held ([`look`]), a fault's
/// open by [`open_one`] (either way), a prune by [`prune`]. Read by the
/// tests here, one at a time, to tell the switch did something.
#[cfg(test)]
pub(super) static RAN_IN_TEST: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
#[cfg(test)]
pub(super) const KEPT: usize = 0;
#[cfg(test)]
pub(super) const LOOKED: usize = 1;
#[cfg(test)]
pub(super) const OPEN_ONE: usize = 2;
#[cfg(test)]
pub(super) const PRUNED: usize = 3;

#[cfg(test)]
fn ran(what: usize) {
    RAN_IN_TEST[what].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

fn bound() -> std::time::Duration {
    #[cfg(test)]
    if let Some(most) = LOOK_IN_TEST.get() {
        return most;
    }
    LOOK
}

/// The handler's stages, for tests that put another thread's work between:
/// it is about to take the lock (or, on, to [`look`]); it looks, the lock
/// held by another.
#[cfg(test)]
pub(super) const FAULT_TAKING: u8 = 0;
#[cfg(test)]
pub(super) const FAULT_LOOKING: u8 = 1;

#[cfg(test)]
thread_local! {
    /// Called by this thread's write faults at their stages.
    pub(super) static FAULT_PAUSE: std::cell::RefCell<Option<Box<dyn FnMut(u8)>>> = const { std::cell::RefCell::new(None) };
    /// [`LOOK`], for this thread's faults.
    pub(super) static LOOK_IN_TEST: crate::watch::Hook<Option<std::time::Duration>> = const { crate::watch::Hook::new(None) };
    /// This thread's opens by [`open_one`] with no list.
    pub(super) static ONE_BLOCK_IN_TEST: crate::watch::Hook<u32> = const { crate::watch::Hook::new(0) };
}

#[cfg(test)]
pub(super) fn fault_stage(stage: u8) {
    FAULT_PAUSE.with(|pause| {
        if let Some(pause) = pause.borrow_mut().as_mut() {
            pause(stage);
        }
    });
}

/// What is counted, since the last line.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
#[repr(usize)]
pub(super) enum N {
    /// `guard()`'s holds of the lock, and their nanoseconds.
    Holds,
    HeldNs,
    /// In them: calls making a range's own blocks read-only, their
    /// nanoseconds, and of the calls those made block by block (a run that
    /// failed whole, or spans views in the runtime's books).
    Primary,
    PrimaryNs,
    BlockByBlock,
    /// Calls making another view's block read-only (`protect_alias`), and
    /// their nanoseconds.
    Alias,
    AliasNs,
    /// `guard()` calls past the all-clean answer with nothing to ask Windows
    /// (no hole to look at), and of those the ones done in one hold
    /// ([`one_hold`]).
    NothingToAsk,
    OneHold,
    /// The fault handler's takes of the lock, and those that opened nothing.
    FaultTakes,
    FaultTakesEmpty,
    /// Its looks with the lock held by another ([`look`]), and how they
    /// ended: the block open, the lock come free, today's wait.
    Looks,
    LookOpen,
    LookFree,
    LookUndecided,
    /// Faults' opens of their one block with no list ([`open_one`]).
    OneBlock,
    Fields,
}

#[cfg(feature = "diagnostics")]
static COUNTS: [AtomicU64; N::Fields as usize] = [const { AtomicU64::new(0) }; N::Fields as usize];

/// Whether the counts are kept: with the guards' account
/// (`VICTORY_GUARDS_ACCOUNT=1`) or the switch on. With both off nothing is
/// counted or timed, and the holds are today's.
#[cfg(feature = "diagnostics")]
pub(super) fn counting() -> bool {
    super::account::on() || on()
}

#[cfg(feature = "diagnostics")]
pub(super) fn add(what: N, n: u64) {
    if counting() {
        COUNTS[what as usize].fetch_add(n, Relaxed);
    }
}

/// The counts since the last line (`take`: and from zero again).
#[cfg(feature = "diagnostics")]
pub(super) fn counts(take: bool) -> [u64; N::Fields as usize] {
    std::array::from_fn(|i| if take { COUNTS[i].swap(0, Relaxed) } else { COUNTS[i].load(Relaxed) })
}

/// The line, per frame: numbers per frame and milliseconds per frame.
/// "Bookkeeping" is the holds less the calls in them (the settle, the word
/// walk, the notes, the census lookups of `cover`). `None` when nothing is
/// counted ([`counting`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn line(frames: f64) -> Option<String> {
    if !counting() {
        return None;
    }
    let n = counts(true);
    let each = |what: N| n[what as usize] as f64 / frames;
    let ms = |what: N| n[what as usize] as f64 / 1e6 / frames;
    let kept = n[N::HeldNs as usize].saturating_sub(n[N::PrimaryNs as usize]).saturating_sub(n[N::AliasNs as usize]);
    Some(format!(
        "guard()'s holds of the guards' lock per frame (VICTORY_GUARDS_LEAN {}): {:.0} holds {:.2} ms, of it {:.0} read-only \
         calls of the range's own blocks {:.2} ms ({:.0} of them block by block), {:.0} of other views' blocks {:.2} ms, \
         bookkeeping {:.2} ms; {:.0} guard() calls with nothing to ask Windows, {:.0} of them in one hold; the fault \
         handler's takes {:.0}, {:.0} opening nothing; its looks with the lock held {:.0}: the block open {:.0}, the lock \
         free {:.0}, waited for {:.0}; one-block opens with no list {:.0}",
        if on() { "on" } else { "off" },
        each(N::Holds),
        ms(N::HeldNs),
        each(N::Primary),
        ms(N::PrimaryNs),
        each(N::BlockByBlock),
        each(N::Alias),
        ms(N::AliasNs),
        kept as f64 / 1e6 / frames,
        each(N::NothingToAsk),
        each(N::OneHold),
        each(N::FaultTakes),
        each(N::FaultTakesEmpty),
        each(N::Looks),
        each(N::LookOpen),
        each(N::LookFree),
        each(N::LookUndecided),
        each(N::OneBlock),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::tests::drop_views;
    #[cfg(feature = "diagnostics")]
    use super::super::tests::two_views;
    use super::super::{BLOCK, PAGE, guard};
    use super::{ON_IN_TEST, TAKES_IN_TEST};
    use crate::watch::HookKey as _;
    #[cfg(feature = "diagnostics")]
    use super::{N, counts};

    /// The tests here that turn the switch on, one at a time: the counts of
    /// the lean paths that ran ([`super::RAN_IN_TEST`]) are then the
    /// running test's alone (no other test turns it on).
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
        ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// How often each lean path ran while `f` ran ([`super::RAN_IN_TEST`]).
    fn ran<T>(f: impl FnOnce() -> T) -> ([u64; 4], T) {
        let now = || std::array::from_fn(|i| super::RAN_IN_TEST[i].load(std::sync::atomic::Ordering::Relaxed));
        let before: [u64; 4] = now();
        let got = f();
        let after = now();
        (std::array::from_fn(|i| after[i] - before[i]), got)
    }

    /// Blocks `[at, at + n)` not noted opened: another test's memory may
    /// have been at the address, and a block it left resting would not be
    /// guarded again here (as `a_block_written_again_and_again_rests_longer`
    /// does).
    fn unnoted(at: usize, n: usize) {
        let g = super::super::guards();
        let mut opened = g.opened.lock().unwrap_or_else(|e| e.into_inner());
        for block in at / BLOCK..at / BLOCK + n {
            opened.remove(&block);
        }
    }

    /// This thread's takes of the guards' lock while `f` runs, and what it
    /// gave.
    fn takes<T>(f: impl FnOnce() -> T) -> (u32, T) {
        let before = TAKES_IN_TEST.get();
        let got = f();
        (TAKES_IN_TEST.get() - before, got)
    }

    /// A guard of a two-block range shown at two views, then a store through
    /// the other view: one call for the range's own blocks, one a block for
    /// the other view's, inside `guard()`'s holds; the store's fault takes
    /// the lock once and opens. In a child process (no other test's counts
    /// beside it), the switch off and the guards' account on. With the
    /// account off too, nothing is counted and there is no line.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn what_guard_holds_the_lock_for_is_counted() {
        const NAME: &str = "watch::lean::tests::what_guard_holds_the_lock_for_is_counted";
        if std::env::var_os("VICTORY_LEAN_CHILD").is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture", "--test-threads", "1"])
                .env("VICTORY_LEAN_CHILD", "1")
                .env("VICTORY_GUARDS_ACCOUNT", "1")
                .output()
                .expect("the test binary again");
            let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
            assert!(out.status.success() && stdout.contains("1 passed"), "the child:\n{stdout}\n{stderr}");
            return;
        }
        let (section, one, two) = two_views(2 * BLOCK);
        counts(true);
        assert_eq!(guard(one, one + 2 * BLOCK), Some(vec![one / PAGE, one / PAGE + 1]));
        let n = counts(true);
        let of = |what: N| n[what as usize];
        // The first look at the range's first block, the look at its holes,
        // and the walk.
        assert_eq!(of(N::Holds), 3);
        assert_eq!((of(N::Primary), of(N::BlockByBlock), of(N::Alias)), (1, 0, 2), "one call here, one a block there");
        assert!(of(N::HeldNs) >= of(N::PrimaryNs) + of(N::AliasNs), "the calls are inside the holds");
        assert!(of(N::PrimaryNs) > 0 && of(N::AliasNs) > 0);
        assert_eq!((of(N::NothingToAsk), of(N::OneHold)), (1, 0));
        assert_eq!((of(N::FaultTakes), of(N::FaultTakesEmpty)), (0, 0));
        // SAFETY: the other view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write_volatile(1) };
        let n = counts(true);
        assert_eq!((n[N::FaultTakes as usize], n[N::FaultTakesEmpty as usize]), (1, 0), "one take, and it opened");
        assert_eq!(n[N::Holds as usize], 0, "a fault's hold is not guard()'s");
        let line = super::line(1.0).expect("a line with the account on");
        assert!(line.contains("0 holds"), "{line}");
        // The account off as well: guards that re-arm the written block and
        // the next store's fault count nothing.
        super::super::account::ON_IN_TEST.set(Some(false));
        assert!(!super::counting());
        assert!(guard(one, one + 2 * BLOCK).is_some_and(|written| !written.is_empty()), "the store is told");
        assert!(guard(two, two + 2 * BLOCK).is_some());
        // SAFETY: the other view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write_volatile(2) };
        assert!(guard(one, one + 2 * BLOCK).is_some_and(|written| !written.is_empty()), "the store is told");
        assert_eq!(counts(true), [0; N::Fields as usize], "nothing counted with both off");
        assert!(super::line(1.0).is_none());
        super::super::account::ON_IN_TEST.set(None);
        drop_views(section, &[one, two], 2 * BLOCK);
    }

    /// Lever (a), on a constructed sequence of a three-block view: a first
    /// guard, stores into its first and last block, a guard that re-arms
    /// them in two runs, and one that finds it all clean. The switch off,
    /// today's takes: the first look, the look at the holes and the walk;
    /// a take a fault; those, and the walk's retake between the runs; the
    /// look at the holes alone. On, one take fewer at each guard that had
    /// nothing to ask Windows, and the same answers and protections.
    #[test]
    fn a_guard_with_nothing_to_ask_windows_takes_the_lock_once() {
        let _one = one_at_a_time();
        let run = |lean: bool| {
            ON_IN_TEST.set(Some(lean));
            let (section, [v]) = super::super::tests::views_of::<1>(3 * BLOCK);
            unnoted(v, 3);
            let page = v / PAGE;
            let (first, all) = takes(|| guard(v, v + 3 * BLOCK));
            assert_eq!(all, Some(vec![page, page + 1, page + 2]), "lean {lean}");
            let (stores, ()) = takes(|| {
                // SAFETY: the view's first and last blocks, opened by the
                // handler.
                unsafe {
                    ((v + 8) as *mut u64).write_volatile(1);
                    ((v + 2 * BLOCK + 8) as *mut u64).write_volatile(2);
                }
            });
            let (again, written) = takes(|| guard(v, v + 3 * BLOCK));
            assert_eq!(written, Some(vec![page, page + 2]), "lean {lean}");
            assert!((0..3).all(|b| !super::super::writable(v + b * BLOCK)), "lean {lean}: read-only again");
            let (clean, nothing) = takes(|| guard(v, v + 3 * BLOCK));
            assert_eq!(nothing, Some(Vec::new()), "lean {lean}");
            drop_views(section, &[v], 3 * BLOCK);
            ON_IN_TEST.set(None);
            [first, stores, again, clean]
        };
        assert_eq!(run(false), [3, 2, 4, 1], "the switch off: today's takes");
        assert_eq!(run(true), [2, 2, 3, 1], "on: one take fewer at each guard with nothing to ask");
    }

    /// Lever (a) leaves a guard with a hole to ask Windows about as it is:
    /// a view block and a reserved block beside it. The second guard asks
    /// about the hole, with the lock let go, in both.
    #[test]
    fn a_guard_with_a_hole_to_ask_about_lets_the_lock_go() {
        let _one = one_at_a_time();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_DECOMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER,
            MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, PAGE_READWRITE, UnmapViewOfFile2, VirtualFree,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let run = |lean: bool| {
            ON_IN_TEST.set(Some(lean));
            let p = super::super::tests::placeholder(2);
            unnoted(p, 2);
            // SAFETY: a pagefile section of one block, shown in the first
            // block of our placeholder; private memory in the second, given
            // back to reserved.
            let section = unsafe {
                let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
                assert!(!section.is_null());
                let view =
                    MapViewOfFile3(section, GetCurrentProcess(), p as *const _, 0, BLOCK, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
                assert_eq!(view.Value as usize, p);
                super::super::tests::private_at(p + BLOCK, PAGE_READWRITE);
                assert_ne!(VirtualFree((p + BLOCK) as *mut _, BLOCK, MEM_DECOMMIT), 0);
                section
            };
            super::super::title_memory_remapped(p, 2 * BLOCK);
            let (first, all) = takes(|| guard(p, p + 2 * BLOCK));
            assert_eq!(all, Some(vec![p / PAGE, p / PAGE + 1]), "lean {lean}");
            let (asked, nothing) = takes(|| guard(p, p + 2 * BLOCK));
            assert_eq!(nothing, Some(Vec::new()), "lean {lean}: the view clean, the hole known");
            super::super::title_memory_unmapping(p, 2 * BLOCK);
            // SAFETY: our view, placeholder and reservation.
            unsafe {
                UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: p as *mut _ }, MEM_PRESERVE_PLACEHOLDER);
                VirtualFree(p as *mut _, 0, MEM_RELEASE);
                VirtualFree((p + BLOCK) as *mut _, 0, MEM_RELEASE);
                windows_sys::Win32::Foundation::CloseHandle(section);
            }
            ON_IN_TEST.set(None);
            [first, asked]
        };
        assert_eq!(run(false), [3, 2], "the switch off: today's takes");
        assert_eq!(run(true), [2, 2], "on: the guard that asks Windows takes the lock twice, as today");
    }

    /// Lever (b). A block of a view, guarded and clean; a thread opens it as
    /// our own writes do (`writing`), stopping with the lock held before
    /// its read-write call and again after it. Another thread's store
    /// faults on the block before the call. `look`: the store's thread with
    /// the switch on and that bound on its look (`None`: off). Whether the
    /// store was done while the opener held the lock after its call, the
    /// storing thread's takes, and its faults' opens (without the lock,
    /// with it). Either way the store's bytes are there and told.
    fn a_store_behind_an_opener(look: Option<std::time::Duration>) -> (bool, u32, [u32; 2]) {
        use super::super::{FAULT_OPENS_IN_TEST, OPEN_GIVING, OPEN_PAUSE, OPEN_TOLD, writable, writing};
        use super::{FAULT_PAUSE, FAULT_TAKING, LOOK_IN_TEST};
        use std::sync::mpsc;
        use std::time::Duration;
        let (section, [v]) = super::super::tests::views_of::<1>(BLOCK);
        unnoted(v, 1);
        assert_eq!(guard(v, v + BLOCK), Some(vec![v / PAGE]));
        assert_eq!(guard(v, v + BLOCK), Some(Vec::new()));
        assert!(!writable(v));
        let (paused, at_pause) = mpsc::channel::<u8>();
        let (go, wait_go) = mpsc::channel::<()>();
        let opener = std::thread::spawn(move || {
            OPEN_PAUSE.with(|pause| {
                *pause.borrow_mut() = Some(Box::new(move |at| {
                    if at == OPEN_GIVING || at == OPEN_TOLD {
                        paused.send(at).unwrap();
                        wait_go.recv().unwrap();
                    }
                }));
            });
            writing(v + 64, 8);
            OPEN_PAUSE.with(|pause| *pause.borrow_mut() = None);
        });
        let wait = Duration::from_secs(10);
        assert_eq!(at_pause.recv_timeout(wait), Ok(OPEN_GIVING), "the opener holds the lock");
        let (stage, at_stage) = mpsc::channel::<u8>();
        let (stored, store_done) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            ON_IN_TEST.set(Some(look.is_some()));
            LOOK_IN_TEST.set(look);
            FAULT_OPENS_IN_TEST.set([0; 2]);
            FAULT_PAUSE.with(|pause| *pause.borrow_mut() = Some(Box::new(move |at| {
                let _ = stage.send(at);
            })));
            let before = TAKES_IN_TEST.get();
            // SAFETY: the view, opened by the handler or the opener.
            unsafe { ((v + 8) as *mut u64).write_volatile(0x2b) };
            let takes = TAKES_IN_TEST.get() - before;
            FAULT_PAUSE.with(|pause| *pause.borrow_mut() = None);
            stored.send((takes, FAULT_OPENS_IN_TEST.get())).unwrap();
        });
        // The store faulted, found the block read-only, and is about to wait
        // for the lock (or, on, to look, the lock held).
        while at_stage.recv_timeout(wait).expect("the store faulted") != FAULT_TAKING {}
        // (Into its wait for the lock, or its look, or its look's bound
        // past and into the wait.)
        std::thread::sleep(Duration::from_millis(50));
        go.send(()).unwrap();
        assert_eq!(at_pause.recv_timeout(wait), Ok(OPEN_TOLD), "the opener made it writable");
        let during = store_done.recv_timeout(Duration::from_millis(500)).ok();
        go.send(()).unwrap();
        opener.join().unwrap();
        let (takes, opens) = during.unwrap_or_else(|| store_done.recv().unwrap());
        writer.join().unwrap();
        // SAFETY: the view, readable.
        assert_eq!(unsafe { ((v + 8) as *const u64).read_volatile() }, 0x2b, "the store's bytes");
        assert_eq!(guard(v, v + BLOCK), Some(vec![v / PAGE]), "the store is told");
        drop_views(section, &[v], BLOCK);
        (during.is_some(), takes, opens)
    }

    /// Lever (b): a fault on a block another thread is opening under the
    /// lock is done once that one has made it writable, with no take, while
    /// the opener still holds the lock. The switch off, today's: the fault
    /// waits for the lock, takes it, opens nothing and goes on.
    #[test]
    fn a_fault_behind_the_opener_of_its_block_takes_no_lock() {
        let _one = one_at_a_time();
        use std::time::Duration;
        assert_eq!(a_store_behind_an_opener(None), (false, 1, [0, 0]), "the switch off: today's empty take");
        assert_eq!(a_store_behind_an_opener(Some(Duration::from_secs(10))), (true, 0, [0, 0]), "on: no take");
    }

    /// Lever (b), the look that cannot decide: its bound past while the
    /// opener holds the lock (the block still read-only), the fault takes
    /// today's way, waiting for the lock and opening nothing.
    #[test]
    fn a_fault_whose_look_cannot_decide_waits_for_the_lock() {
        let _one = one_at_a_time();
        use std::time::Duration;
        assert_eq!(a_store_behind_an_opener(Some(Duration::from_millis(1))), (false, 1, [0, 0]));
    }

    /// Lever (b): a block guarded again between its opening and the look of
    /// a fault behind the opener is ours read-only again, and the look does
    /// not take it for open: the fault takes the lock once it is free and
    /// opens the block under it, and the store is told.
    #[test]
    fn a_block_guarded_again_before_the_look_opens_under_the_lock() {
        let _one = one_at_a_time();
        use super::super::{FAULT_OPENS_IN_TEST, OPEN_GIVING, OPEN_PAUSE, writable, writing};
        use super::{FAULT_LOOKING, FAULT_PAUSE, LOOK_IN_TEST};
        use std::sync::mpsc;
        use std::time::Duration;
        let (section, [v]) = super::super::tests::views_of::<1>(BLOCK);
        unnoted(v, 1);
        assert_eq!(guard(v, v + BLOCK), Some(vec![v / PAGE]));
        assert_eq!(guard(v, v + BLOCK), Some(Vec::new()));
        let (paused, at_pause) = mpsc::channel::<()>();
        let (go, wait_go) = mpsc::channel::<()>();
        let opener = std::thread::spawn(move || {
            let mut once = Some((paused, wait_go));
            OPEN_PAUSE.with(|pause| {
                *pause.borrow_mut() = Some(Box::new(move |at| {
                    if at == OPEN_GIVING
                        && let Some((paused, wait_go)) = once.take()
                    {
                        paused.send(()).unwrap();
                        wait_go.recv().unwrap();
                    }
                }));
            });
            writing(v + 64, 8);
            OPEN_PAUSE.with(|pause| *pause.borrow_mut() = None);
        });
        let wait = Duration::from_secs(10);
        at_pause.recv_timeout(wait).expect("the opener holds the lock");
        let (looking, at_look) = mpsc::channel::<()>();
        let (look_on, wait_look) = mpsc::channel::<()>();
        let (stored, store_done) = mpsc::channel();
        let writer = std::thread::spawn(move || {
            ON_IN_TEST.set(Some(true));
            LOOK_IN_TEST.set(Some(Duration::from_secs(10)));
            FAULT_OPENS_IN_TEST.set([0; 2]);
            let mut once = Some((looking, wait_look));
            FAULT_PAUSE.with(|pause| {
                *pause.borrow_mut() = Some(Box::new(move |at| {
                    if at == FAULT_LOOKING
                        && let Some((looking, wait_look)) = once.take()
                    {
                        looking.send(()).unwrap();
                        wait_look.recv().unwrap();
                    }
                }));
            });
            let before = TAKES_IN_TEST.get();
            // SAFETY: the view, opened by the handler.
            unsafe { ((v + 8) as *mut u64).write_volatile(0x2c) };
            let takes = TAKES_IN_TEST.get() - before;
            FAULT_PAUSE.with(|pause| *pause.borrow_mut() = None);
            stored.send((takes, FAULT_OPENS_IN_TEST.get())).unwrap();
        });
        at_look.recv_timeout(wait).expect("the fault looks, the lock held");
        // The opener goes on and lets go; the block is guarded again.
        go.send(()).unwrap();
        opener.join().unwrap();
        assert!(writable(v), "opened by the opener");
        assert_eq!(guard(v, v + BLOCK), Some(vec![v / PAGE]));
        assert!(!writable(v), "read-only again");
        look_on.send(()).unwrap();
        let (takes, opens) = store_done.recv_timeout(wait).expect("the store done");
        writer.join().unwrap();
        assert_eq!((takes, opens), (1, [0, 1]), "one take, and the block opened under the lock");
        // SAFETY: the view, readable.
        assert_eq!(unsafe { ((v + 8) as *const u64).read_volatile() }, 0x2c);
        assert_eq!(guard(v, v + BLOCK), Some(vec![v / PAGE]), "the store is told");
        drop_views(section, &[v], BLOCK);
    }

    /// The fixture of a store beside a locked open, with the switch on, every case: a store
    /// beside a locked open, through the opened view or a third, its fault
    /// taking the lock or not, one view opened or every view, is told at
    /// every view and its bytes are there.
    #[test]
    fn a_store_beside_a_locked_open_is_told_at_every_view_with_lean_holds() {
        let _one = one_at_a_time();
        use super::super::tests::a_store_beside_a_locked_open_is_told_at_every_view;
        use super::super::{OPEN_TELLING, OPEN_TOLD};
        let mut failed = Vec::new();
        let (paths, ()) = ran(|| {
            for stage in [OPEN_TELLING, OPEN_TOLD] {
                for open_all in [false, true] {
                    for through_c in [false, true] {
                        for unlocked in [true, false] {
                            let case = std::panic::catch_unwind(|| {
                                a_store_beside_a_locked_open_is_told_at_every_view(stage, open_all, through_c, unlocked, true)
                            });
                            if case.is_err() {
                                failed.push(format!("(stage {stage}, open all {open_all}, through c {through_c}, unlocked {unlocked})"));
                            }
                        }
                    }
                }
            }
        });
        assert!(failed.is_empty(), "{} of 16 cases failed: {}", failed.len(), failed.join(", "));
        // The faults that took the lock behind the stopped opener looked
        // first, and opened by the lean way.
        assert!(paths[super::LOOKED] > 0 && paths[super::OPEN_ONE] > 0, "the lean paths ran: {paths:?}");
    }

    /// Eight threads write the same guarded blocks at once through both
    /// views of their pages, every fault taking the lock with the switch on:
    /// one opens a block, the others go on behind it (by the look or the
    /// lock), and the asking at each view after the writes tells them.
    #[test]
    fn faults_at_once_on_one_block_all_go_on_with_lean_holds() {
        let _one = one_at_a_time();
        let (paths, ()) = ran(|| super::super::tests::faults_at_once(true));
        assert!(paths[super::OPEN_ONE] > 0, "faults opened by the lean way: {paths:?}");
    }

    /// Lever (c): a fault on a block of a view shown nowhere else opens it
    /// by the one-block way, and leaves what today's open leaves: the block
    /// writable, no longer ours read-only, clean or published, noted opened
    /// (it rests), and told at the next asking. Every view of a page shown
    /// twice goes today's way. The switch off, the same with no one-block
    /// open.
    #[test]
    fn a_fault_opens_its_one_block_as_open_does() {
        let _one = one_at_a_time();
        use super::super::{FAULT_OPENS_IN_TEST, PROTECTED, REST_IN_TEST, guards, published, writable, writes};
        use super::ONE_BLOCK_IN_TEST;
        let run = |lean: bool| {
            ON_IN_TEST.set(Some(lean));
            let (section, [v]) = super::super::tests::views_of::<1>(2 * BLOCK);
            unnoted(v, 2);
            let block = v / BLOCK;
            for _ in 0..2 {
                assert!(writes(v, v + 2 * BLOCK, true).is_some());
            }
            assert!(published(v, v + 2 * BLOCK));
            let (ones, opens) = (ONE_BLOCK_IN_TEST.get(), FAULT_OPENS_IN_TEST.replace([0; 2]));
            // SAFETY: the view's first block, opened by the handler.
            unsafe { ((v + 8) as *mut u64).write_volatile(7) };
            let done = (ONE_BLOCK_IN_TEST.get() - ones, FAULT_OPENS_IN_TEST.replace(opens));
            let state = {
                let g = guards();
                (
                    writable(v),
                    g.protected.contains(block),
                    g.clean.contains(block),
                    PROTECTED.any(block, block + 1),
                    published(v, v + BLOCK),
                    g.rests(block, std::time::Duration::from_secs(3600)),
                    g.protected.contains(block + 1) && g.clean.contains(block + 1) && published(v + BLOCK, v + 2 * BLOCK),
                )
            };
            REST_IN_TEST.set(std::time::Duration::ZERO);
            assert_eq!(guard(v, v + 2 * BLOCK), Some(vec![v / PAGE]), "lean {lean}: told");
            assert!(!writable(v), "lean {lean}: read-only again");
            drop_views(section, &[v], 2 * BLOCK);
            ON_IN_TEST.set(None);
            (done, state)
        };
        let opened = (true, false, false, false, false, true, true);
        assert_eq!(run(false), ((0, [0, 1]), opened), "the switch off: today's open");
        assert_eq!(run(true), ((1, [0, 1]), opened), "on: the one-block way, the same notes");
    }

    /// Lever (c): with 8,192 blocks noted opened, all long ago, a fresh
    /// fault's open under the lock prunes them (reading the clock once) and
    /// the fresh block still rests; so with the switch off.
    #[test]
    fn a_fresh_block_still_rests_with_the_map_full() {
        let _one = one_at_a_time();
        use super::super::{guards, writable};
        use super::open_one;
        use std::time::{Duration, Instant};
        let run = |lean: bool| {
            ON_IN_TEST.set(Some(lean));
            let (section, [v]) = super::super::tests::views_of::<1>(BLOCK);
            unnoted(v, 1);
            let block = v / BLOCK;
            assert_eq!(guard(v, v + BLOCK), Some(vec![v / PAGE]));
            let pruned = super::RAN_IN_TEST[super::PRUNED].load(std::sync::atomic::Ordering::Relaxed);
            let long_ago = Instant::now().checked_sub(Duration::from_secs(1)).expect("a second since the start");
            let (opened, left, rests) = {
                let mut g = guards();
                // Other tests' blocks noted opened: the prune this causes
                // would take those noted more than 50 ms ago, which tests
                // of resting blocks beside it count on
                // (`a_block_written_again_and_again_rests_longer` failed so
                // once). They are put back below, in this hold.
                let theirs: Vec<_> = {
                    let mut opened_map = g.opened.lock().unwrap_or_else(|e| e.into_inner());
                    let theirs: Vec<_> = opened_map.iter().map(|(&block, &noted)| (block, noted)).collect();
                    // Blocks of no memory (past 128 TiB), as a fault notes them.
                    let far = 1usize << 40;
                    for k in 0..(1 << 13) {
                        opened_map.insert(far + k, (long_ago, Duration::ZERO));
                    }
                    theirs
                };
                // As the handler does with the lock.
                let opened = if lean { open_one(&mut g, v + 8) } else { super::super::open(&g, v + 8, v + 9) };
                g.opened(block);
                let far = 1usize << 40;
                let left = {
                    let opened_map = g.opened.lock().unwrap_or_else(|e| e.into_inner());
                    (0..1 << 13).filter(|k| opened_map.contains_key(&(far + k))).count()
                };
                // Check that the fresh entry survived pruning, independent of runner timing.
                let rests = g.rests(block, Duration::from_secs(3600));
                {
                    let mut opened_map = g.opened.lock().unwrap_or_else(|e| e.into_inner());
                    for (theirs, noted) in theirs {
                        opened_map.entry(theirs).or_insert(noted);
                    }
                }
                (opened, left, rests)
            };
            let pruned = super::RAN_IN_TEST[super::PRUNED].load(std::sync::atomic::Ordering::Relaxed) - pruned;
            assert_eq!(pruned, u64::from(lean), "lean {lean}: pruned by the lean way");
            assert!(writable(v), "lean {lean}");
            drop_views(section, &[v], BLOCK);
            ON_IN_TEST.set(None);
            (opened, left, rests)
        };
        assert_eq!(run(false), (1, 0, true), "the switch off");
        assert_eq!(run(true), (1, 0, true), "on");
    }

    /// The faults of the single-thread fixtures of views shown twice, with
    /// the switch on (as `faults_that_take_no_lock_tell_the_same` runs them
    /// with faults that take no lock).
    #[test]
    fn faults_with_lean_holds_tell_the_same() {
        let _one = one_at_a_time();
        use super::super::tests as t;
        ON_IN_TEST.set(Some(true));
        let (paths, ()) = ran(|| {
            t::a_write_through_another_view_is_reported_at_the_guarded_one();
            t::a_write_is_reported_at_every_checked_view();
            t::a_write_opens_the_view_it_goes_through();
            t::a_block_just_written_rests();
            t::bits_go_at_every_view();
            t::a_page_of_many_views_is_guarded_one_view_at_a_time();
        });
        ON_IN_TEST.set(None);
        assert!(paths[super::KEPT] > 0 && paths[super::OPEN_ONE] > 0, "the lean paths ran: {paths:?}");
    }

    /// The tests of many askers with the switch on, every thread: views
    /// asked about through guard() while others write them, through another
    /// view, resting, with faults that take no lock on half the threads.
    #[test]
    fn no_write_is_lost_between_askers_with_lean_holds() {
        let _one = one_at_a_time();
        use super::super::many_askers_tests::writes_to_views_are_not_lost;
        const HALF: u32 = 0x5555_5555;
        let (paths, ()) = ran(|| {
            writes_to_views_are_not_lost::<1>(0, 0, true);
            writes_to_views_are_not_lost::<3>(0, 0, true);
            writes_to_views_are_not_lost::<3>(50, 0, true);
            writes_to_views_are_not_lost::<3>(0, HALF, true);
        });
        assert!(paths[super::KEPT] > 0 && paths[super::OPEN_ONE] > 0, "the lean paths ran: {paths:?}");
    }
}
