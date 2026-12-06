//! Host list budgets, indirect and batch buffers, keeping objects and deferred host work.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

impl HostList {

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let budget = self.indirect_budget_from(&budget::SPARE, Some(&budget::SLABS))?;
        let (buffer, data, offset, card) = (&budget.shared, budget.data, budget.offset, budget.card.as_ref());
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            let notes = Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                for k in 0..5 {
                    words.add(k).write_volatile(0);
                }
            });
            deferred.copies.push(Step::Host(notes, (0, 0)));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card, offset);
            }
        }
        // SAFETY: a live buffer; `offset` is a 256-byte aligned slot inside it.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() } + offset)
    }

    pub(super) fn indirect_budget_from(&self, spare: &budget::Pool, slabs: Option<&budget::Slabs>) -> Option<&budget::Budget> {
        self.budget.get_or_init(|| {
            if let Some(slabs) = slabs {
                let want_card = card_budget() && self.list.cast::<ID3D12GraphicsCommandList2>().is_ok();
                if let Some(memory) = slabs.take(host()?, want_card) {
                    return Some(memory);
                }
            }
            let mut memory = match spare.take() {
                Some(memory) => memory,
                None => {
                    let (shared, data) = host()?.shared_buffer(256)?;
                    budget::Budget::standalone(shared, data as usize, None)
                }
            };
            // A previous lease may have fallen back to the shared allocation
            // under pressure. Give the new owner the original chance to use VRAM.
            if memory.card.is_none() {
                memory.card = self.make_card_budget();
            }
            Some(memory)
        }).as_ref()
    }

    /// The list is being discarded after GPU completion. Its closing copy
    /// returns the card buffer to COMMON. Lists still recording or in flight
    /// keep exclusive ownership of both resources.
    pub(crate) fn give_completed_indirect(&mut self) {
        if let Some(Some(budget)) = self.budget.take() {
            budget.return_completed();
        }
        self.give_completed_batches(&SPARE_BATCH, batch_limit);
        if residency_pool() {
            let taken = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some((buf, cap)) = taken {
                if cap == (64 << 10) && self.deferred().indirect_readable == 0 {
                    SPARE_INDIRECT.give(BatchBuf(buf), batch_limit());
                } else {
                    retire_resource(buf);
                }
            }
        }
    }

    /// Keeps the list's first already-COMMON batch buffer across `reset()` so
    /// reused lists skip `SPARE_BATCH` churn, returning any additional buffers.
    pub(super) fn trim_excess_batches(&self, pool: &budget::Pool<BatchBuf, SPARE_BATCH_MAX>, limit: impl FnOnce() -> usize) {
        let (extra, open_batches) = {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            let open = std::mem::take(&mut args.1);
            if open != 0 {
                (std::mem::take(&mut args.0), open)
            } else if args.0.len() > 1 {
                (args.0.drain(1..).collect(), 0)
            } else {
                return;
            }
        };
        if open_batches == 0 {
            let limit = limit();
            for buffer in extra {
                pool.give(BatchBuf(buffer), limit);
            }
        } else {
            for buffer in extra {
                retire_resource(buffer);
            }
        }
    }

    pub(super) fn give_completed_batches(&self, pool: &budget::Pool<BatchBuf, SPARE_BATCH_MAX>, limit: impl FnOnce() -> usize) {
        let (buffers, open_batches) = {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *args)
        };
        if buffers.is_empty() {
            return;
        }
        if open_batches == 0 {
            // batches_common recorded the return to COMMON before close.
            let limit = limit();
            for buffer in buffers {
                pool.give(BatchBuf(buffer), limit);
            }
        } else {
            for buffer in buffers {
                retire_resource(buffer);
            }
        }
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    pub(super) fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    pub(super) fn zero_card_budget(&self, card: &ID3D12Resource, offset: u64) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() } + offset;
        let zeros = [0u64, 4, 8, 12, 16].map(|word| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + word,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is in COMMON at the start of every
        // recording that executes on the single Direct queue.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    pub(super) fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let Some(Some(budget::Budget { shared: mapped, offset, card: Some(card), .. })) = self.budget.get() else {
            return;
        };
        // SAFETY: an open list; both buffers are live and `offset` is this
        // list's exclusive 256-byte slot. The mapped one promotes from COMMON
        // to COPY_DEST and decays back after ExecuteCommandLists.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            self.list.CopyBufferRegion(mapped, offset + 4, card, offset + 4, 16);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        let buffer = if residency_pool() {
            if alloc == (64 << 10)
                && let Some(BatchBuf(buf)) = SPARE_INDIRECT.take()
            {
                buf
            } else {
                let h = host()?;
                crate::pool::card_uav(h, alloc)
                    .map(|(b, _)| b)
                    .or_else(|| h.uav_buffer(alloc))?
            }
        } else {
            host()?.uav_buffer(alloc)?
        };
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list keeps from recording to recording, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, i) = ((args.1 / BATCHES) as usize, args.1 % BATCHES);
        if buffer == args.0.len() {
            let size = u64::from(BATCHES * JOBS * SLOT);
            let made = take_batch_buffer(size)?;
            args.0.push(made);
        }
        args.1 += 1;
        self.mark_dirty(DIRTY_BATCH_ARGS | DIRTY_OPEN_BATCHES);
        // (Its first batch finds it as the recording before left it:
        // `batches_common`.)
        let state = if i == 0 { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT };
        Some((args.0[buffer].clone(), i * JOBS * SLOT, state))
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    pub(super) fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(BATCHES) as usize;
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    pub(super) fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { self.list.ResourceBarrier(&[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if list_reuse_fast() {
            let mut deferred = self.deferred();
            if deferred.kept_ptrs.insert(object.as_raw() as usize)
                && let Ok(object) = object.cast::<windows::core::IUnknown>()
            {
                deferred.kept.push(object);
            }
            return;
        }
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    /// Moves all `ID3D12Resource` handles from `resources` into `deferred.kept`
    /// under one lock with zero `QueryInterface`/`AddRef`/`Release` overhead.
    pub(crate) fn keep_drain(&self, resources: &mut Vec<ID3D12Resource>) {
        if resources.is_empty() {
            return;
        }
        let mut deferred = self.deferred();
        deferred.kept.reserve(resources.len());
        for resource in resources.drain(..) {
            deferred.kept.push(resource.into());
        }
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether this recording first requests this builder operation and byte address.
    pub(crate) fn first_builder_memory_use(&self, key: BuilderMemoryUse) -> bool {
        self.deferred().first_builder_memory_use(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        self.mark_title_write(&mut deferred);
    }

    /// As [`HostList::defer`], for `copy_memory`'s work, which writes title
    /// memory only in `[at, at + len)`: the range is noted for
    /// [`count_kept_under_flights`], nothing else reads it.
    pub(crate) fn defer_writing(&self, at: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.defer(work);
        self.deferred().memory_copies.push((at, len));
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Class 3 priority fast-lane: records a tiny (`<= 64 KiB`) GPU->CPU control
    /// or query readback (e.g. `GetBVHCompactedSize`) to be fetched on the
    /// independent `COPY` queue ahead of bulk `relay`.
    pub(crate) fn defer_priority_readback(
        &self,
        shadow: std::sync::Arc<crate::shadow::Shadow>,
        offset: usize,
        len: usize,
    ) {
        if len == 0 || len > (64 << 10) {
            return;
        }
        let mut deferred = self.deferred();
        let key = std::sync::Arc::as_ptr(&shadow) as usize;
        if deferred
            .priority_readbacks
            .iter()
            .any(|(s, o, l)| std::sync::Arc::as_ptr(s) as usize == key && *o <= offset && offset + len <= *o + *l)
        {
            return;
        }
        deferred.priority_readbacks.push((shadow, offset, len));
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// [`HostList::defer_texture`] of a texture whose upload the list's
    /// prelude records if the check finds it due
    /// (`crate::texture::prelude_uploads`; [`HostList::prelude_uploads`]).
    pub(crate) fn defer_prelude_upload(&self, upload: crate::texture::PreludeUpload) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Texture(upload.staging()));
        deferred.prelude_uploads.push(upload);
    }

    /// At submission, after the list's steps: the textures whose upload its
    /// prelude records, each with whether it is the first upload into its
    /// host copy.
    pub(super) fn prelude_uploads(&self, batch: &mut Batch) -> Vec<(crate::texture::PreludeUpload, bool)> {
        let waiting = self.deferred().prelude_uploads.clone();
        if waiting.is_empty() {
            return Vec::new();
        }
        batch.need(join::Need::Prelude);
        batch.refresh_textures();
        waiting
            .into_iter()
            .filter_map(|upload| upload.finish_refresh().map(|first| (upload, first)))
            .collect()
    }

    /// A copy source owned exclusively by this list until reset after its
    /// last execution. A different list can prepare its movie plane concurrently.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let chunk = take_chunk(host()?, size)?;
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.copies.push(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }
}
