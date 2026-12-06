//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

mod access;
#[cfg(windows)]
mod aftermath;
#[cfg(windows)]
mod ahead;
#[cfg(windows)]
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
mod fast;
#[cfg(windows)]
mod graph_dump;
#[cfg(windows)]
mod pix;

/// Which allocator our own blocks come from when built with `mimalloc`:
/// mimalloc, whose threads each keep free blocks of their own (the default),
/// or the system's process heap (`VICTORY_HEAP=system`). Decided once at the
/// first allocation without allocating by reading the environment into the
/// stack, so every block always returns to the allocator that made it.
#[cfg(feature = "mimalloc")]
#[inline]
fn use_mimalloc() -> bool {
    #[cfg(windows)]
    {
        use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
        static WHICH: AtomicU8 = AtomicU8::new(0);
        match WHICH.load(Relaxed) {
            1 => false,
            2 => true,
            _ => {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetEnvironmentVariableW(
                        name: *const u16,
                        buffer: *mut u16,
                        size: u32,
                    ) -> u32;
                }
                const NAME: [u16; 13] = {
                    let text = b"VICTORY_HEAP\0";
                    let mut wide = [0u16; 13];
                    let mut i = 0;
                    while i < text.len() {
                        wide[i] = text[i] as u16;
                        i += 1;
                    }
                    wide
                };
                let mut value = [0u16; 16];
                // SAFETY: a NUL-terminated name, a stack buffer of ours and its length.
                let n = unsafe {
                    GetEnvironmentVariableW(NAME.as_ptr(), value.as_mut_ptr(), value.len() as u32)
                } as usize;
                let system = n == 6
                    && value[..6]
                        .iter()
                        .zip(b"system")
                        .all(|(&w, &b)| w == u16::from(b));
                // Threads racing here read the same process environment.
                WHICH.store(if system { 1 } else { 2 }, Relaxed);
                !system
            }
        }
    }
    #[cfg(not(windows))]
    {
        true
    }
}

/// Allocator delegating permanently to `mimalloc::MiMalloc` or
/// `std::alloc::System` based on [`use_mimalloc`].
#[cfg(feature = "mimalloc")]
pub(crate) struct SwitchAlloc;

// SAFETY: every call forwards unchanged to one fixed allocator chosen once for
// the lifetime of the process by `use_mimalloc()`.
#[cfg(feature = "mimalloc")]
unsafe impl std::alloc::GlobalAlloc for SwitchAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        if use_mimalloc() {
            // SAFETY: caller's contract passed on.
            unsafe { mimalloc::MiMalloc.alloc(layout) }
        } else {
            // SAFETY: caller's contract passed on.
            unsafe { std::alloc::System.alloc(layout) }
        }
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        if use_mimalloc() {
            // SAFETY: caller's contract passed on.
            unsafe { mimalloc::MiMalloc.alloc_zeroed(layout) }
        } else {
            // SAFETY: caller's contract passed on.
            unsafe { std::alloc::System.alloc_zeroed(layout) }
        }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        if use_mimalloc() {
            // SAFETY: caller's contract passed on.
            unsafe { mimalloc::MiMalloc.dealloc(ptr, layout) };
        } else {
            // SAFETY: caller's contract passed on.
            unsafe { std::alloc::System.dealloc(ptr, layout) };
        }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new_size: usize) -> *mut u8 {
        if use_mimalloc() {
            // SAFETY: caller's contract passed on.
            unsafe { mimalloc::MiMalloc.realloc(ptr, layout, new_size) }
        } else {
            // SAFETY: caller's contract passed on.
            unsafe { std::alloc::System.realloc(ptr, layout, new_size) }
        }
    }
}

/// Release builds with the `mimalloc` feature: the Rust side allocates through
/// mimalloc by default (`VICTORY_HEAP=system` restores the process heap).
/// Diagnostics builds count every block through `copystat`'s allocator, which
/// wraps `SwitchAlloc` too.
#[cfg(all(feature = "mimalloc", not(all(windows, feature = "diagnostics"))))]
#[global_allocator]
static HEAP: SwitchAlloc = SwitchAlloc;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
pub mod dxgi;
#[cfg(windows)]
mod external;
pub mod fence;
pub mod frame;
mod framelog;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod heap_marks;
#[cfg(windows)]
mod host;
/// The F1 settings menu is shown (`host/menu.rs`): the title gets no keyboard meanwhile
/// (read by the input module).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// F1 presses seen by the settings menu's key thread, latched as it sees them (the loading cover ends on one).
pub static F1_PRESSES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(windows)]
mod indirect;
// VICTORY_NAN_METER=1: NaNs and infinities counted per program where they are stored
#[cfg(windows)]
mod nanmeter;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port_journal;
#[cfg(windows)]
mod land;
pub mod list;
#[cfg(windows)]
mod mods;
pub mod object;
#[cfg(windows)]
mod pass_events;
#[cfg(all(windows, feature = "diagnostics"))]
mod pc_views;
pub mod pipeline;
pub mod precompiled;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
pub mod query;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(windows)]
mod residency;
/// The CPU hot paths `tests/cpu_microbench.rs` times; not an interface.
#[cfg(windows)]
#[doc(hidden)]
pub mod microbench;
pub mod resource;
pub mod save_share;
pub mod root;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod sparse_buf;
#[cfg(windows)]
mod tiles;
pub mod signature;
#[cfg(windows)]
pub mod streamline;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
mod title_events;
#[cfg(windows)]
pub mod titlewrite;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod gpu_owned;
#[cfg(windows)]
mod gpu_ro;
#[cfg(windows)]
mod watch;
#[cfg(any(windows, test))]
mod ahead_ranges;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::{TITLE_PAGES, on_failure};
/// What the title declared of its memory's access when it asked for it.
pub use access::{
    CARD_BITS, CARD_READS_WRITES, CpuReach, Declared, census_on_for_tests, declared,
    title_memory_declared, title_memory_joined, title_memory_split, title_memory_undeclared,
};
/// Reserves the address space for memory shaders read by address; call it
/// first thing, before the process's other allocations can fill [4 GiB, 2^37).
#[cfg(windows)]
pub use upload::reserve_space as reserve_upload_space;

/// The number of frames begun so far (`frame::current`).
pub fn frames_begun() -> u64 {
    frame::current()
}

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    copystat::phase()
}
#[cfg(windows)]
pub use inplace::{
    set_capture_safe_uploads, title_memory_freeing, title_memory_section,
    title_memory_section_gone, title_memory_view,
};
#[cfg(windows)]
pub use gpu_ro::set_range as title_memory_gpu_readonly;
#[cfg(windows)]
pub use shadow::title_memory_write_combined;
#[cfg(windows)]
pub use watch::{
    SoftViews, kernel_writing, soft_view_guards, title_memory_allocated, title_memory_freed, title_memory_made_real,
    title_memory_reading, title_memory_remapped, title_memory_remapping, title_memory_splitting, title_memory_unmapping,
    title_memory_written, use_lazy_views, use_soft_views, writing as kernel_will_write,
};
