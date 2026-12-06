//! Deferred steps ([`Deferred`]) a host list runs at submission.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// One piece of submission-time work, in recorded order.
pub(super) enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory
    /// (destination, source, bytes), how the card could bring the bytes
    /// instead, and the bytes the title declared (more than are copied for
    /// a table constant buffer cut at 64 KiB): whether the fill may go on
    /// without waiting for flights is decided on those ([`read_blocked`]).
    Fill(usize, usize, usize, Option<card_steps::FillTo>, usize),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` or `Run` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

#[derive(Default)]
pub(crate) struct ConstantFillPoint {
    pub(super) serial: u64,
    pub(super) guest_serial: u64,
    pub(super) next_step: usize,
    pub(super) tail_len: usize,
}

impl ConstantFillPoint {
    pub(super) fn at(serial: u64, d: &Deferred) -> Self {
        let steps = &d.copies;
        let guest_serial = d.constant_guest_writes;
        // defer_copy can extend the last step after the table was checked.
        match steps.last() {
            Some(Step::Copy(_, _, len)) => Self { serial, guest_serial, next_step: steps.len() - 1, tail_len: *len },
            _ => Self { serial, guest_serial, next_step: steps.len(), tail_len: 0 },
        }
    }
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
pub(super) struct Deferred {
    pub(super) constant_producers: constants::Producers,
    pub(super) constant_guest_writes: u64,
    /// Destination, source, bytes.
    pub(super) copies: Vec<Step>,
    /// Front refreshes gathered when this recording was closed.
    pub(super) closed_front: Option<(usize, std::sync::Arc<ListFront>)>,
    pub(super) uploads: Vec<ID3D12Resource>,
    /// Power-of-two upload buffers returned to `UPLOAD_POOL` on list reset/drop.
    pub(super) pooled_uploads: Vec<(ID3D12Resource, usize, u64, bool)>,
    /// Standalone upload footprints kept through this list's fence (movie planes).
    pub(super) plane_uploads: Vec<(Chunk, u64)>,
    /// Title textures whose upload the list's prelude records if the check at
    /// submission finds it due (`crate::texture::prelude_uploads`).
    pub(super) prelude_uploads: Vec<crate::texture::PreludeUpload>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    pub(super) upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    pub(super) kept: Vec<windows::core::IUnknown>,
    /// Deduplication set of raw COM pointers already pushed via `HostList::keep`
    /// (`VICTORY_LIST_REUSE_FAST=1`).
    pub(super) kept_ptrs: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// The pipelines [`HostList::bind_pipeline`] kept, by address.
    pub(super) bound: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    pub(super) refreshed: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    pub(super) gpu_written: std::collections::HashSet<(usize, usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    /// Every range declared written since the reset, with whether through an entry with no store.
    #[cfg(feature = "diagnostics")]
    pub(super) no_store: no_store::Notes,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    pub(super) filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    pub(super) textures: crate::fast::Set<usize>,
    /// Builder writes and small-buffer copy-backs requested since the last reset.
    pub(super) builder_memory: std::collections::HashSet<BuilderMemoryUse>,
    /// Last GPU source copied into each aliased host texture in this list.
    pub(super) texture_aliases: crate::fast::Map<usize, usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    pub(super) backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    pub(super) lighting_probes: Vec<crate::ambient::probe::Report>,
    pub(super) light_serials: Vec<crate::ambient::surfaces::Stamp>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    pub(super) back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    pub(super) texture_backs: Vec<crate::texback::Back>,
    /// Class 3 priority fast-lane readback targets (`GetBVHCompactedSize`, etc.):
    /// `(shadow, offset, len)` fetched on `FastCopy` ahead of bulk `relay`.
    pub(super) priority_readbacks: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    pub(super) budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    pub(super) indirect_readable: usize,
    /// The title memory the `Step::Run`s of `copy_memory` write (address,
    /// bytes), noted for [`count_kept_under_flights`] alone.
    pub(super) memory_copies: Vec<(usize, usize)>,
}

impl Deferred {
    pub(super) fn first_builder_memory_use(&mut self, key: BuilderMemoryUse) -> bool {
        self.builder_memory.insert(key)
    }

    /// Title memory updated when these texture readbacks land.
    pub(super) fn readback_ranges(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.backs
            .iter()
            .map(|&(_, at, [row, rows, pitch])| (at, at + rows.saturating_sub(1) * pitch + row))
            .chain(self.texture_backs.iter().map(crate::texback::Back::range))
    }

    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    pub(super) fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    pub(super) fn title_written(&mut self) {
        self.refreshed.clear();
        self.gpu_written.clear();
        self.filled.clear();
    }

    /// (`VICTORY_SUBMIT_FAST=1`) Resets all deferred state in place while
    /// preserving Vec/HashSet/HashMap capacities across list resets (~205/frame).
    pub(super) fn clear_reuse(&mut self) {
        self.constant_producers = Default::default();
        self.constant_guest_writes = 0;
        self.copies.clear();
        self.closed_front = None;
        if self.copies.capacity() > 4096 {
            self.copies.shrink_to(1024);
        }
        if !self.uploads.is_empty() {
            ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
            ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
            self.uploads.clear();
            self.upload_bytes = 0;
        }
        if !self.pooled_uploads.is_empty() {
            recycle_pooled_uploads(std::mem::take(&mut self.pooled_uploads));
        }
        if !self.plane_uploads.is_empty() {
            give_chunks(std::mem::take(&mut self.plane_uploads));
        }
        self.prelude_uploads.clear();
        self.kept.clear();
        if self.kept.capacity() > 2048 {
            self.kept.shrink_to(512);
        }
        self.kept_ptrs.clear();
        self.bound.clear();
        self.refreshed.clear();
        self.gpu_written.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.no_store = Default::default();
        }
        self.filled.clear();
        self.textures.clear();
        self.builder_memory.clear();
        self.texture_aliases.clear();
        self.writes.clear();
        self.backs.clear();
        self.lighting_probes.clear();
        self.light_serials.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        self.priority_readbacks.clear();
        self.budget_zeroed = false;
        self.indirect_readable = 0;
        self.memory_copies.clear();
    }

    /// (`VICTORY_LIST_REUSE_FAST=1`) Resets deferred state in place, skipping
    /// `constant_producers` teardown when unused, preserving upload/plane Vec
    /// capacities, and bounding oversized hash tables so small lists do not
    /// repeatedly memset huge bucket tables.
    pub(super) fn clear_reuse_v2(&mut self, had_constant_producers: bool) {
        if had_constant_producers {
            self.constant_producers = Default::default();
        }
        self.constant_guest_writes = 0;
        self.copies.clear();
        self.closed_front = None;
        if self.copies.capacity() > 4096 {
            self.copies.shrink_to(1024);
        }
        if !self.uploads.is_empty() {
            ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
            ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
            self.uploads.clear();
            self.upload_bytes = 0;
        }
        if !self.pooled_uploads.is_empty() {
            recycle_pooled_uploads_from(&mut self.pooled_uploads);
        }
        if !self.plane_uploads.is_empty() {
            give_chunks_from(&mut self.plane_uploads);
        }
        self.prelude_uploads.clear();
        self.kept.clear();
        if self.kept.capacity() > 2048 {
            self.kept.shrink_to(512);
        }
        Self::clear_bounded_set(&mut self.kept_ptrs);
        Self::clear_bounded_set(&mut self.bound);
        Self::clear_bounded_set(&mut self.refreshed);
        Self::clear_bounded_set(&mut self.gpu_written);
        #[cfg(feature = "diagnostics")]
        {
            self.no_store = Default::default();
        }
        Self::clear_bounded_map(&mut self.filled);
        Self::clear_bounded_set(&mut self.textures);
        Self::clear_bounded_set(&mut self.builder_memory);
        Self::clear_bounded_map(&mut self.texture_aliases);
        self.writes.clear();
        self.backs.clear();
        self.lighting_probes.clear();
        self.light_serials.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        self.priority_readbacks.clear();
        self.budget_zeroed = false;
        self.indirect_readable = 0;
        self.memory_copies.clear();
    }

    #[inline]
    pub(super) fn clear_bounded_set<T: Eq + std::hash::Hash, S: std::hash::BuildHasher>(set: &mut std::collections::HashSet<T, S>) {
        if !set.is_empty() {
            set.clear();
        }
        if set.capacity() > 1024 {
            set.shrink_to(256);
        }
    }

    #[inline]
    pub(super) fn clear_bounded_map<K: Eq + std::hash::Hash, V, S: std::hash::BuildHasher>(map: &mut std::collections::HashMap<K, V, S>) {
        if !map.is_empty() {
            map.clear();
        }
        if map.capacity() > 1024 {
            map.shrink_to(256);
        }
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.plane_uploads));
        recycle_pooled_uploads(std::mem::take(&mut self.pooled_uploads));
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}
