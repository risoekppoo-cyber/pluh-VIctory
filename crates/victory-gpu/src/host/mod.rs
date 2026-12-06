//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WAIT_OBJECT_0, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

use crate::memory::BuilderMemoryUse;

// Topic modules split out of this file; each sees the rest through
// `use super::*`, and what they hold is reachable here as before.
mod retire;
pub(crate) use retire::*;
mod clock;
pub(crate) use clock::*;
mod pressure;
pub(crate) use pressure::*;
mod diag;
pub use diag::{TITLE_PAGES, on_failure};
pub(crate) use diag::*;
mod device;
pub(crate) use device::*;
mod pools;
pub(crate) use pools::*;
mod host_list;
pub(crate) use host_list::*;
mod plane;
pub(crate) use plane::*;
mod scratch;
pub(crate) use scratch::*;
mod card_work;
pub(crate) use card_work::*;
mod card_send;
use card_send::*;
mod card_sync;
use card_sync::*;
mod deferred;
pub(crate) use deferred::*;
mod late_rules;
pub(crate) use late_rules::*;
mod blames;
use blames::*;
#[cfg(feature = "diagnostics")]
pub(crate) use blames::wide_write;
mod copies;
pub(crate) use copies::*;
mod landing;
pub(crate) use landing::*;
mod relay_line;
use relay_line::*;
mod flights;
pub(crate) use flights::*;
mod card_host;
mod relay_host;
mod execute;
mod submit;
mod removal;
use removal::*;
mod output;
pub(crate) use output::*;
mod list_notes;
mod list_close;
mod list_twins;
mod list_defer;
mod list_budget;
mod split_stats;
pub(crate) use split_stats::*;
mod front;
use front::*;
mod batches;
mod mapped_io;
pub(crate) use mapped_io::*;
mod buffers;
pub(crate) use buffers::*;
mod present;
pub(crate) use present::*;
mod meter;
pub(crate) use meter::*;
mod windowing;
use windowing::*;
mod readback;
pub(crate) use readback::*;

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last value signalled on `fence`, behind the submission lock.
    submitted: Mutex<u64>,
    event: HANDLE,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// The card's part of the caption when `VICTORY_CAPTION_STATS=1`
    /// ([`caption::card`]); `None` without an adapter or with the switch off.
    card: Option<String>,
    /// 1-descriptor shader-visible fallback heaps bound when a command list
    /// omits a view or sampler heap while using directly-indexed root signatures.
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
    /// Immutable copy source shared by lists clearing fresh texture memory.
    texture_zeros: Mutex<Option<(u64, ID3D12Resource)>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

mod mapping_sites;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod relay_tests;

pub(crate) mod aside;
pub(crate) mod awake;
mod card_steps;
mod budget;
mod constants;
pub(crate) mod indirects;
/// The refreshes waited for at once, counted; joined later with
/// `VICTORY_REFRESH_JOIN=late`.
mod join;
/// A cheaper front pass, with `VICTORY_FRONT_FAST=1`.
pub(crate) mod fast;
/// The no-store rule counted in shadow mode: compare pieces only views with no store reach.
#[cfg(feature = "diagnostics")]
pub(crate) mod no_store;
#[cfg(test)]
mod alive_tests;
mod bootvideo;
#[cfg(test)]
mod card_sender_tests;
mod caption;
mod font;
mod menu;
pub(crate) use menu::settings_file;
#[cfg(test)]
mod order_tests;
mod panel;
mod picture;
mod place;
mod qoi;
mod send;
/// Whether what goes up to copies in the card's memory goes from memory of
/// its own (`send::own`).
pub(crate) fn sends_own() -> bool {
    send::own()
}
pub(crate) use send::{goes_as_words, words_under};
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
pub(crate) mod compare_batch;
mod readback_batch;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod two_queues;
pub(crate) mod upcheck;
#[cfg(feature = "diagnostics")]
mod stamps;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

#[cfg(test)]
mod late_tests;

#[cfg(test)]
mod wide_refresh_tests;

#[cfg(test)]
mod front_tests;

#[cfg(test)]
mod written_spans_tests;

#[cfg(test)]
mod title_window_tests;

#[cfg(test)]
mod window_place_tests;

#[cfg(test)]
mod trail;

#[cfg(test)]
mod spare;

#[cfg(test)]
mod refresh_tests;

#[cfg(test)]
mod batch;   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
