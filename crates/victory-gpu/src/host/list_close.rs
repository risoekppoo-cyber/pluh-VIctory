//! Closing and resetting host lists, and their epochs.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

impl HostList {

    pub(crate) fn close(&self) {
        let split_on = crate::draw::thin_split_on();
        let t_close = split_on.then(std::time::Instant::now);
        if split_on {
            RESET_CLOSE_SPLIT[5].fetch_add(1, Ordering::Relaxed);
        }
        let _closing = crate::timeline::span("closing a host list");
        self.left_open[0].store(0, Ordering::Release);
        self.flush_indirect();
        self.events.end_list(&self.list);
        let ours = crate::pass_events::begin(&self.list, "ours: list end");
        if list_reuse_fast() {
            let bits = self.dirty_bits.load(Ordering::Acquire);
            if bits & DIRTY_TWINS != 0 {
                self.twins_to_depth();
            }
            let (wanted, need_indirect, need_budget) = {
                let mut deferred = self.deferred();
                let wanted = if deferred.back_wanted.is_empty() {
                    Vec::new()
                } else {
                    std::mem::take(&mut deferred.back_wanted)
                };
                (wanted, deferred.indirect_readable != 0, deferred.budget_zeroed)
            };
            if !wanted.is_empty() {
                self.textures_back_wanted(wanted);
            }
            if need_indirect {
                let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if let Some((scratch, _)) = scratch {
                    self.indirect_common(&scratch);
                }
            }
            if bits & DIRTY_OPEN_BATCHES != 0 {
                self.batches_common();
                self.dirty_bits.fetch_and(!DIRTY_OPEN_BATCHES, Ordering::Release);
            }
            if need_budget {
                self.card_budget_out();
            }
            if self.has_coming.load(Ordering::Acquire) {
                let t_coming = split_on.then(std::time::Instant::now);
                self.take_coming();
                if let Some(t) = t_coming {
                    RESET_CLOSE_SPLIT[6].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
        } else {
            self.twins_to_depth();
            self.textures_back();
            let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
            if let Some((scratch, _)) = scratch {
                self.indirect_common(&scratch);
            }
            self.batches_common();
            self.card_budget_out();
            let t_coming = split_on.then(std::time::Instant::now);
            self.take_coming();
            if let Some(t) = t_coming {
                RESET_CLOSE_SPLIT[6].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        if closed_front_enabled() && refresh_front() && !self.has_coming.load(Ordering::Acquire) {
            let started = std::time::Instant::now();
            self.deferred().seal_front(wide_textures());
            CLOSED_FRONT[0].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        ours.end();
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                self.list.ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0);
            }
        }
        let t_d3d = t_close.map(|t| {
            RESET_CLOSE_SPLIT[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            std::time::Instant::now()
        });
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        if let Some(t) = t_d3d {
            RESET_CLOSE_SPLIT[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    /// `work` finds, on a thread of ours, refreshes that belong at this
    /// place among the list's steps; they are there when the list is closed.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        let at = {
            let mut deferred = self.deferred();
            deferred.closed_front = None;
            deferred.copies.len()
        };
        let coming = aside::begin(work);
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some((at, coming));
        self.has_coming.store(true, Ordering::Release);
    }

    /// Collects pending async heap-buffer refreshes if present (lock-free when
    /// none are pending). Called at submit entry when `VICTORY_HEAP_SWEEP_FAST=1`
    /// defers `take_coming` out of `HostList::close`.
    #[inline]
    pub(crate) fn take_coming_if_pending(&self) {
        if self.has_coming.load(Ordering::Acquire) {
            self.take_coming();
        }
    }

    /// The refreshes that were still to come are put among the steps.
    pub(super) fn take_coming(&self) {
        let Some((at, coming)) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            self.has_coming.store(false, Ordering::Release);
            return;
        };
        self.has_coming.store(false, Ordering::Release);
        let found = coming.wait();
        let mut deferred = self.deferred();
        deferred.closed_front = None;
        let at = at.min(deferred.copies.len());
        deferred
            .copies
            .splice(at..at, found.into_iter().map(|(shadow, from, to)| Step::Refresh(shadow, from as usize, (to - from) as usize)));
    }

    pub(crate) fn should_retire(&self) -> bool {
        let cap = if crate::residency::emergency_commit() { 128 } else { 256 };
        self.resets.load(Ordering::Relaxed) >= cap
    }

    /// A new host list for one of the title's lists, left open for the title's
    /// next reset ([`fresh_open`]), or closed now.
    #[cfg(test)]
    pub(crate) fn leave_open(&self) {
        if !fresh_open() {
            self.close();
            return;
        }
        self.left_open[1].store(self.epoch() + 1, Ordering::Relaxed);
        self.left_open[0].store(self.title_calls() + 1, Ordering::Release);
        FRESH_OPEN[0].fetch_add(1, Ordering::Relaxed);
    }

    /// Closed first if left open ([`HostList::leave_open`]).
    pub(crate) fn close_if_left_open(&self) {
        if self.left_open[0].load(Ordering::Acquire) != 0 {
            FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
            self.close();
        }
    }

    /// Whether the list is as [`HostList::leave_open`] left it.
    pub(super) fn still_left_open(&self) -> bool {
        let calls = self.left_open[0].swap(0, Ordering::AcqRel);
        let epoch = self.left_open[1].swap(0, Ordering::Relaxed);
        if calls == 0 {
            return false;
        }
        if calls == self.title_calls() + 1 && epoch == self.epoch() + 1 {
            return true;
        }
        FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
        self.events.end_list(&self.list);
        // SAFETY: our list, open; what went into it goes with the reset.
        let _ = unsafe { self.list.Close() };
        false
    }

    /// Its prelude to [`PRELUDES`] (or gone, past [`PRELUDES_KEPT`]). Only
    /// after the list's last submission finished.
    pub(crate) fn give_prelude(&self) {
        if !prelude_pool() {
            return;
        }
        let Some(prelude) = self.prelude.lock().unwrap_or_else(|e| e.into_inner()).take() else {
            return;
        };
        let mut kept = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < PRELUDES_KEPT {
            kept.push(prelude);
        } else {
            drop(kept);
            drop(prelude);
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        let split_on = crate::draw::thin_split_on();
        let t_reset = split_on.then(std::time::Instant::now);
        if split_on {
            RESET_CLOSE_SPLIT[4].fetch_add(1, Ordering::Relaxed);
        }
        let left_open = self.still_left_open();
        self.resets.fetch_add(1, Ordering::Relaxed);
        self.changed_something();
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self._alive.used();
        if list_reuse_fast() {
            let bits = self.dirty_bits.swap(0, Ordering::AcqRel);
            if self.has_coming.swap(false, Ordering::AcqRel) {
                *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            if bits & DIRTY_INDIRECT_RUN != 0 {
                *self.indirect_run.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            self.holding.store(false, Ordering::Relaxed);
            self.upscale.store(0, Ordering::Relaxed);
            self.hudless.store(0, Ordering::Relaxed);
            let had_cp = self.has_constant_producers.swap(false, Ordering::Relaxed);
            self.deferred().clear_reuse_v2(had_cp);
            self.light_marked.store(false, Ordering::Relaxed);
            if bits & DIRTY_STATES != 0 {
                let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
                states.clear();
                if states.capacity() > 512 {
                    states.shrink_to(128);
                }
            }
            self.reads_changed();
            if bits & DIRTY_TWINS != 0 {
                let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
                twins.clear();
                if twins.capacity() > 128 {
                    twins.shrink_to(32);
                }
            }
            self.has_writing_twins.store(false, Ordering::Relaxed);
            self.plane_changed_bindings.store(false, Ordering::Relaxed);
            if bits & DIRTY_PIPELINES != 0 {
                self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
            #[cfg(feature = "diagnostics")]
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
            #[cfg(feature = "diagnostics")]
            self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
            if bits & DIRTY_SCRATCH != 0 {
                let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
                (scratch.current, scratch.used) = (0, 0);
                // Every submission of the list has run: nothing reads its
                // scratch memory any more, and the next list to ask takes it.
                if scratch_pool() {
                    if !scratch.chunks.is_empty() {
                        give_chunks_from(&mut scratch.chunks);
                    }
                } else if !scratch.chunks.is_empty() {
                    self.mark_dirty(DIRTY_SCRATCH);
                }
            }
            if bits & (DIRTY_BATCH_ARGS | DIRTY_OPEN_BATCHES) != 0 {
                self.trim_excess_batches(&SPARE_BATCH, batch_limit);
            }
            if bits & DIRTY_PRELUDE != 0 {
                self.give_prelude();
            }
        } else {
            self.dirty_bits.store(0, Ordering::Release);
            self.has_coming.store(false, Ordering::Release);
            *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = None;
            *self.indirect_run.lock().unwrap_or_else(|e| e.into_inner()) = None;
            self.holding.store(false, Ordering::Relaxed);
            self.upscale.store(0, Ordering::Relaxed);
            self.hudless.store(0, Ordering::Relaxed);
            self.has_constant_producers.store(false, Ordering::Relaxed);
            if submit_fast() {
                self.deferred().clear_reuse();
            } else {
                *self.deferred() = Deferred::default();
            }
            self.light_marked.store(false, Ordering::Relaxed);
            self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.reads_changed();
            self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
            self.has_writing_twins.store(false, Ordering::Relaxed);
            self.plane_changed_bindings.store(false, Ordering::Relaxed);
            self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
            #[cfg(feature = "diagnostics")]
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
            #[cfg(feature = "diagnostics")]
            self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
            {
                let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
                (scratch.current, scratch.used) = (0, 0);
                // Every submission of the list has run: nothing reads its
                // scratch memory any more, and the next list to ask takes it.
                if scratch_pool() {
                    give_chunks(std::mem::take(&mut scratch.chunks));
                }
            }
            self.trim_excess_batches(&SPARE_BATCH, batch_limit);
            self.give_prelude();
        }
        if left_open {
            if let Some(t) = t_reset {
                RESET_CLOSE_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            FRESH_OPEN[1].fetch_add(1, Ordering::Relaxed);
        } else {
            let t_d3d = t_reset.map(|t| {
                RESET_CLOSE_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                std::time::Instant::now()
            });
            let mut allocator = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
            let (allocator, made) = &mut *allocator;
            let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[0]);
            // SAFETY: the list is not executing; a fresh allocator is new and empty.
            let reset = unsafe {
                (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| self.list.Reset(&*allocator, None))
            };
            if let Some(t) = t_d3d {
                RESET_CLOSE_SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            if let Err(e) = reset {
                fail(format_args!("a host command list did not reset ({e})"));
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// A title call that may record into the list: flushes any held indirect execution first.
    pub(crate) fn title_call(&self) {
        self.title_calls.fetch_add(1, Ordering::Relaxed);
        self.flush_indirect();
    }

    /// The title calls recorded into the list so far.
    pub(crate) fn title_calls(&self) -> u64 {
        self.title_calls.load(Ordering::Relaxed)
    }

    /// Records the indirect execution held back, if one is: before
    /// anything else is recorded into the list.
    pub(crate) fn flush_indirect(&self) {
        if self.holding.load(Ordering::Relaxed) {
            self.record_held(&mut self.indirect_run());
        }
    }

    /// As [`HostList::flush_indirect`], with the list's run in hand.
    pub(crate) fn record_held(
        &self,
        run: &mut Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>,
    ) {
        if let Some((run, held)) = run.as_mut()
            && let Some(held) = held.take()
        {
            self.holding.store(false, Ordering::Relaxed);
            held.record(&self.list, run);
        }
    }

    /// The list's run of indirect executions ([`crate::indirect::merge`]).
    pub(crate) fn indirect_run(
        &self,
    ) -> std::sync::MutexGuard<'_, Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>> {
        self.mark_dirty(DIRTY_INDIRECT_RUN);
        self.indirect_run.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The list's run holds its execution back from here on.
    pub(crate) fn hold_indirect(&self) {
        self.holding.store(true, Ordering::Relaxed);
    }

    /// The list recorded upscaling `id` (`crate::streamline`).
    pub(crate) fn mark_upscale(&self, id: u64) {
        self.upscale.store(id, Ordering::Relaxed);
    }

    /// The upscaling the list recorded, taken (0 for none).
    pub(crate) fn take_upscale(&self) -> u64 {
        self.upscale.swap(0, Ordering::Relaxed)
    }

    /// The list recorded copy `id` of the colour without the interface
    /// (`crate::streamline`, frame generation).
    pub(crate) fn mark_hudless(&self, id: u64) {
        self.hudless.store(id, Ordering::Relaxed);
    }

    /// The copy the list recorded (0 for none).
    pub(crate) fn hudless(&self) -> u64 {
        self.hudless.load(Ordering::Relaxed)
    }

    /// As [`HostList::hudless`], taken.
    pub(crate) fn take_hudless(&self) -> u64 {
        self.hudless.swap(0, Ordering::Relaxed)
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Number of deferred submission-time steps queued on this list so far
    /// (`VICTORY_TABLE_MEMO=verify` and `VICTORY_LIST_ALIAS_EXACT`).
    pub(crate) fn deferred_steps(&self) -> usize {
        self.deferred().copies.len()
    }

    /// Two numbers, one of which changes whenever something is recorded
    /// in the list that can change what a draw must do before it reads a
    /// view (a texture moved to another state, a step that writes title
    /// memory, after which a refresh copies again, a reset) or, for all
    /// lists, the host copy a view shows may be another one
    /// ([`copies_changed`]). While they stand, making a
    /// view readable a second time records nothing new, if doing it once
    /// did all there is to do for it (`crate::draw`'s `readable`).
    pub(crate) fn reads_epoch(&self) -> (u64, u64) {
        (self.reads.load(Ordering::Relaxed), COPIES_CHANGED.load(Ordering::Relaxed))
    }

    /// Advances when this list records a write that can invalidate buffered reads.
    pub(crate) fn title_write_epoch(&self) -> u64 {
        self.constant_writes.load(Ordering::Relaxed)
    }

    pub(super) fn reads_changed(&self) {
        self.reads.fetch_add(1, Ordering::Relaxed);
    }

    /// What making a view readable can add to the list, counted: the
    /// moves of textures to other states and the steps that write title
    /// memory ([`HostList::reads_epoch`]), the steps for its submission,
    /// the textures it brings up to date, the textures it has a state for.
    /// For the check that a view read once needs nothing at a second read
    /// (`VICTORY_READ_ONCE=verify`).
    pub(crate) fn recorded(&self) -> (u64, usize, usize, usize) {
        let (steps, textures) = {
            let deferred = self.deferred();
            (deferred.copies.len(), deferred.textures.len())
        };
        // (The list's own count only: other threads move the one for all lists.)
        (self.reads.load(Ordering::Relaxed), steps, textures, self.states.lock().unwrap_or_else(|e| e.into_inner()).len())
    }

    /// Whether any deferred steps or texture state transitions have been
    /// recorded into this list since creation or its last [`HostList::reset`].
    pub(crate) fn has_recorded_work(&self) -> bool {
        !self.deferred().copies.is_empty()
            || !self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }
}
