//! A bound on how deep the translator's analyses recurse.
//!
//! Several of them walk the program by recursion: lane masks through the
//! instructions and joins that made them ([`crate::structure`]), boolean
//! diagrams, addresses and spilled lanes through their definitions
//! ([`crate::resource`]), lane booleans and per-lane descriptors in
//! lowering. Their depth grows with the program (the length of a chain of
//! definitions, the conditions a mask is made of), and a program large or
//! odd enough ran the pipeline workers out of stack during the title's world
//! load: "thread 'victory-pipelines-7' has overflowed its stack", four to
//! seven workers at once, with 32 MB stacks (`RUST_MIN_STACK`). A stack
//! overflow ends the process, so it cannot be caught where it happens.
//!
//! So [`crate::emit::translate`] runs [`guarded`]: it notes how far down
//! this thread's stack may go (all of it but [`HEADROOM`]), and each of
//! those recursive walks asks [`too_deep`] before it recurses. Past the
//! floor the walk returns a stand-in at once without recursing, every later
//! check says the same so the whole analysis unwinds quickly, and the
//! translation is refused with [`crate::ShaderError::TooDeep`] instead of
//! the title dying (and distinct from [`crate::ShaderError::Unsupported`] so
//! disk refusal caches never poison entries when stack size changes).
//!
//! Outside [`guarded`] (tests, tools) nothing is checked.

use std::cell::Cell;

/// The refusal of a program whose analysis reached the floor.
pub const TOO_DEEP: &str = "a program whose analysis recursed past the stack guard";

/// Stack left untouched below the floor (a quarter of a smaller stack):
/// room for the frames between two checks, what runs after the walk gives
/// up, and the guard page.
pub const HEADROOM: usize = 1 << 20;

/// Where the thread's stack limits are not known (not Windows): how far
/// below [`guarded`]'s own frame the walks may go. Below the 2 MiB of a
/// spawned thread's default stack.
#[cfg(not(windows))]
const BUDGET: usize = 1536 << 10;

thread_local! {
    /// The lowest stack address the walks may reach (0: not guarded).
    static FLOOR: Cell<usize> = const { Cell::new(0) };
    /// A walk reached [`FLOOR`] in this guarded run.
    static TRIPPED: Cell<bool> = const { Cell::new(false) };
}

/// An address in the caller's frame (the stack grows down on every host
/// this runs on).
#[inline(always)]
fn here() -> usize {
    let marker = 0u8;
    std::hint::black_box(&marker) as *const u8 as usize
}

#[cfg(windows)]
fn floor() -> usize {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize);
    }
    let (mut low, mut high) = (0usize, 0usize);
    // SAFETY: writes the two limits of this thread's stack.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    if low == 0 || high <= low {
        return here().saturating_sub(1536 << 10);
    }
    // (on a small stack, a title thread's, a quarter of it)
    low.saturating_add(HEADROOM.min((high - low) / 4))
}

#[cfg(not(windows))]
fn floor() -> usize {
    here().saturating_sub(BUDGET)
}

/// Runs `f` with the walks bounded; whether one reached the floor. Nested
/// calls share the outermost one's floor and outcome.
pub fn guarded<R>(f: impl FnOnce() -> R) -> (R, bool) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            FLOOR.set(0);
            TRIPPED.set(false);
        }
    }
    if FLOOR.get() != 0 {
        let r = f();
        return (r, TRIPPED.get());
    }
    FLOOR.set(floor());
    TRIPPED.set(false);
    // (reset on the way out, by a panic too)
    let _reset = Reset;
    let r = f();
    (r, TRIPPED.get())
}

/// Whether a recursive walk must stop here: the stack is at the floor, or
/// a walk already reached it in this guarded run. The caller returns a
/// stand-in without recursing; the translation is refused afterwards.
#[inline]
pub fn too_deep() -> bool {
    let floor = FLOOR.get();
    if floor == 0 {
        return false;
    }
    if TRIPPED.get() {
        return true;
    }
    if here() < floor {
        TRIPPED.set(true);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ShaderError;

    fn down(n: u64) -> u64 {
        if too_deep() {
            return 0;
        }
        // A frame of some size, alive across the call (so that the
        // recursion is not made a loop).
        let pad = [n; 64];
        let deeper = down(n + 1);
        std::hint::black_box(&pad);
        1 + deeper
    }

    #[test]
    fn unbounded_recursion_stops_at_the_floor() {
        // On a thread whose stack is bigger than the budget, so that the
        // floor and not the end of the stack stops it.
        let r = std::thread::Builder::new()
            .stack_size(16 << 20)
            .spawn(|| guarded(|| down(0)))
            .unwrap()
            .join()
            .unwrap();
        assert!(r.1, "the floor was reached");
        assert!(r.0 > 100);
        assert!(!too_deep(), "nothing is checked outside `guarded`");
    }

    #[test]
    fn shallow_work_is_not_refused() {
        assert_eq!(guarded(|| 1 + 1), (2, false));
        assert_eq!(FLOOR.get(), 0);
    }

    #[test]
    fn too_deep_error_is_distinct_from_unsupported() {
        assert!(ShaderError::TooDeep.is_too_deep());
        assert_eq!(ShaderError::TooDeep.to_string(), TOO_DEEP);
        assert!(
            !ShaderError::Unsupported {
                offset: 0,
                what: TOO_DEEP,
            }
            .is_too_deep()
        );
        assert!(!ShaderError::NotDxbc.is_too_deep());
    }
}
