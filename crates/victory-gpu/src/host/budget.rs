//! Suballocated 256-byte indirect budgets backed by persistent 64 KiB slabs
//! (256 slots per slab = 128 KiB total across shared + card VRAM), plus fixed-capacity
//! pools for completed indirect batch buffers.
//!
//! All host command lists execute sequentially on one Direct command queue.
//! Each list using a card budget slot starts and ends that slab's card resource
//! in `COMMON` (`zero_card_budget` / `card_budget_out`), while CPU reads/writes
//! touch disjoint 256-byte cache lines in the shared buffer.

use super::*;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Stride of each indirect-budget slot inside a slab (256 bytes = 1 CBV/cache-aligned slot).
pub(super) const SLOT_BYTES: u64 = 256;
const SLAB_SLOTS: usize = 256;
const SLAB_BYTES: u64 = SLOT_BYTES * SLAB_SLOTS as u64;

struct SlabSlots {
    free: Vec<u16>,
    quarantined: VecDeque<(u64, u16)>,
}

impl SlabSlots {
    fn new_taking_first() -> Self {
        Self {
            free: (1..SLAB_SLOTS as u16).rev().collect(),
            quarantined: VecDeque::new(),
        }
    }

    fn reclaim_ready(&mut self) {
        self.reclaim_completed(crate::host::finished());
    }

    /// Frees every slot whose quarantine the completion observation `finished`
    /// covers, from the front: the card finished the submissions before the ones
    /// behind them, so a slot behind one not yet finished waits. Takes the
    /// observation as an argument, so a test can pin the boundary without a card.
    fn reclaim_completed(&mut self, finished: u64) {
        while let Some(&(ready_at, slot)) = self.quarantined.front() {
            if !crate::host::quarantine_met(finished, ready_at) {
                break;
            }
            self.quarantined.pop_front();
            self.free.push(slot);
        }
    }

    /// Returns `slot`, retired at `ready_at` ([`crate::host::quarantine_until`]):
    /// free at once when the completion observation `finished` already covers
    /// it, else to the back of the quarantine queue.
    fn release(&mut self, finished: u64, ready_at: u64, slot: u16) {
        if crate::host::quarantine_met(finished, ready_at) {
            self.free.push(slot);
        } else {
            self.quarantined.push_back((ready_at, slot));
        }
    }

    fn take(&mut self) -> Option<u16> {
        if self.free.is_empty() {
            self.reclaim_ready();
        }
        self.free.pop()
    }

    fn is_completely_free(&mut self) -> bool {
        self.reclaim_ready();
        self.free.len() == SLAB_SLOTS && self.quarantined.is_empty()
    }
}

pub(super) struct Slab {
    shared: ID3D12Resource,
    data: usize,
    card: Option<ID3D12Resource>,
    slots: Mutex<SlabSlots>,
}

// SAFETY: D3D12 resources are free-threaded; each leased slot gives exclusive
// ownership of its 256-byte slice in `shared` and `card` until returned after
// GPU completion.
unsafe impl Send for Slab {}
// SAFETY: slot allocation and quarantine are synchronized by `slots`.
unsafe impl Sync for Slab {}

impl Slab {
    fn lease(self: &Arc<Self>, slot: u16) -> Budget {
        let offset = u64::from(slot) * SLOT_BYTES;
        Budget {
            shared: self.shared.clone(),
            data: self.data + offset as usize,
            offset,
            card: self.card.clone(),
            lease: Some((self.clone(), slot)),
        }
    }

    fn return_now(&self, slot: u16) {
        self.slots.lock().unwrap_or_else(|e| e.into_inner()).free.push(slot);
    }

    fn return_quarantined(&self, slot: u16) {
        let ready_at = crate::host::quarantine_until();
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        slots.release(crate::host::finished(), ready_at, slot);
    }
}

pub(super) struct Slabs {
    with_card: Mutex<Vec<Arc<Slab>>>,
    shared_only: Mutex<Vec<Arc<Slab>>>,
}

impl Slabs {
    pub(super) const fn new() -> Self {
        Self {
            with_card: Mutex::new(Vec::new()),
            shared_only: Mutex::new(Vec::new()),
        }
    }

    fn take_from(list: &Mutex<Vec<Arc<Slab>>>) -> Option<Budget> {
        let slabs = list.lock().unwrap_or_else(|e| e.into_inner());
        for slab in slabs.iter() {
            if let Some(slot) = slab.slots.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return Some(slab.lease(slot));
            }
        }
        None
    }

    /// Leases a 256-byte indirect budget slot from an existing slab, or creates
    /// one 64 KiB slab (256 slots) outside the slab-list lock. Card-backed and
    /// shared-only slabs are never mixed so D3D12 resource states stay uniform.
    pub(super) fn take(&self, host: &Host, want_card: bool) -> Option<Budget> {
        if want_card && let Some(b) = Self::take_from(&self.with_card) {
            return Some(b);
        }
        if !want_card && let Some(b) = Self::take_from(&self.shared_only) {
            return Some(b);
        }
        let card = if want_card {
            let made = host.uav_buffer(SLAB_BYTES);
            if let Some(ref buf) = made {
                name(buf, || "indirect budget slab".to_owned());
            }
            made
        } else {
            None
        };
        if want_card && card.is_none() && let Some(b) = Self::take_from(&self.shared_only) {
            return Some(b);
        }
        let (shared, data) = host.shared_buffer(SLAB_BYTES)?;
        name(&shared, || "indirect budget slab shared".to_owned());
        let has_card = card.is_some();
        let slab = Arc::new(Slab {
            shared,
            data: data as usize,
            card,
            slots: Mutex::new(SlabSlots::new_taking_first()),
        });
        let budget = slab.lease(0);
        let target = if has_card { &self.with_card } else { &self.shared_only };
        target.lock().unwrap_or_else(|e| e.into_inner()).push(slab);
        Some(budget)
    }

    /// Releases completely idle slabs on OOM or emergency trim.
    pub(super) fn trim_empty(&self) {
        for list in [&self.with_card, &self.shared_only] {
            let mut dropped = Vec::new();
            {
                let mut slabs = list.lock().unwrap_or_else(|e| e.into_inner());
                let mut i = 0;
                while i < slabs.len() {
                    let empty = slabs[i].slots.lock().unwrap_or_else(|e| e.into_inner()).is_completely_free();
                    if empty {
                        dropped.push(slabs.swap_remove(i));
                    } else {
                        i += 1;
                    }
                }
            }
            drop(dropped);
        }
    }
}

pub(super) static SLABS: Slabs = Slabs::new();

pub(super) struct Budget {
    pub(super) shared: ID3D12Resource,
    pub(super) data: usize,
    pub(super) offset: u64,
    pub(super) card: Option<ID3D12Resource>,
    lease: Option<(Arc<Slab>, u16)>,
}

// SAFETY: D3D12 resources are free-threaded. A budget has one owner; its
// mapped slice is used only by that owner.
unsafe impl Send for Budget {}

impl Budget {
    pub(super) fn standalone(shared: ID3D12Resource, data: usize, card: Option<ID3D12Resource>) -> Self {
        Self { shared, data, offset: 0, card, lease: None }
    }

    /// Returns this budget after its list's GPU work has completed.
    pub(super) fn return_completed(mut self) {
        if let Some((slab, slot)) = self.lease.take() {
            slab.return_now(slot);
        } else {
            SPARE.give(self, limit());
        }
    }
}

impl Drop for Budget {
    fn drop(&mut self) {
        if let Some((slab, slot)) = self.lease.take() {
            slab.return_quarantined(slot);
        }
    }
}

/// Fixed storage for completed resources. Returning or draining a resource
/// must not allocate, especially during an E_OUTOFMEMORY retry.
pub(super) struct Pool<T = Budget, const N: usize = 32>(Mutex<[Option<T>; N]>);

impl<T, const N: usize> Pool<T, N> {
    pub(super) const fn new() -> Self {
        Self(Mutex::new([const { None }; N]))
    }

    pub(super) fn take(&self) -> Option<T> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).iter_mut().rev().find_map(Option::take)
    }

    pub(super) fn give(&self, item: T, limit: usize) {
        if limit != 0 {
            let mut spare = self.0.lock().unwrap_or_else(|e| e.into_inner());
            // An allocation on another thread can fail after the caller sized
            // its pool. Recheck under the same mutex used by the OOM drain.
            if !crate::residency::upload_refused()
                && let Some(slot) = spare.iter_mut().take(limit).find(|slot| slot.is_none())
            {
                *slot = Some(item);
            }
        }
    }

    pub(super) fn trim(&self, keep: usize) {
        if keep >= N {
            return;
        }
        let mut discarded = [const { None }; N];
        let mut spare = self.0.lock().unwrap_or_else(|e| e.into_inner());
        for (out, slot) in discarded.iter_mut().zip(spare.iter_mut().skip(keep)) {
            *out = slot.take();
        }
        drop(spare);
        drop(discarded);
    }
}

pub(super) static SPARE: Pool = Pool::new();

/// At standard 64 KiB committed-buffer alignment, 32 pairs retain four MiB
/// and 16 pairs retain two MiB. Tight headroom limits legacy standalone spares.
pub(super) fn limit() -> usize {
    crate::residency::completed_indirect_limit(if crate::residency::pressured() { 16 } else { 32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_indirect_pool_enforces_fixed_capacity_and_emergency_trim() {
        let pool = Pool::<u32, 4>::new();
        for value in 0..6 {
            pool.give(value, 8);
        }
        assert_eq!(pool.take(), Some(3));
        pool.trim(1);
        pool.give(8, 1);
        assert_eq!(pool.take(), Some(0));
        pool.give(7, 0);
        assert_eq!(pool.take(), None);
        pool.give(9, 1);
        pool.trim(0);
        assert_eq!(pool.take(), None);
    }

    #[test]
    fn completed_indirect_batches_survive_list_retirement_without_an_allocator_reset() {
        let Some(host) = host() else { return };
        let pool = Pool::new();
        let first = host.new_list().unwrap();
        let (scratch, _, state) = first.batch_place().unwrap();
        // SAFETY: the first batch returned its live scratch in COMMON. End in
        // the same state as an actual indirect clamp before the close barrier.
        unsafe { first.list.ResourceBarrier(&[transition(&scratch, state, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT)]) };
        first.close();
        assert!(pool.take().is_none());
        host.execute_sync_internal(&first);
        first.give_completed_batches(&pool, || 1);
        drop(first);
        let BatchBuf(reused) = pool.take().unwrap();
        assert_eq!(reused, scratch);
        assert!(pool.take().is_none());
        let next = host.new_list().unwrap();
        // SAFETY: the completed list returned this buffer to COMMON.
        unsafe {
            next.list.ResourceBarrier(&[
                transition(&reused, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST),
                transition(&reused, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON),
            ]);
        }
        next.close();
        host.execute_sync_internal(&next);
        assert!(crate::descriptor::host::device_removed().is_none());
    }

    #[test]
    fn completed_indirect_budgets_reuse_the_original_resources_under_the_pool_cap() {
        let Some(host) = host() else { return };
        let pool = Pool::new();
        let mut first = host.new_list().unwrap();
        let mut other = host.new_list().unwrap();
        let first_set = first.indirect_budget_from(&pool, None).unwrap();
        let original = (first_set.shared.clone(), first_set.data, first_set.card.clone());
        let other_set = other.indirect_budget_from(&pool, None).unwrap();
        assert_ne!(other_set.shared, original.0);
        assert!(pool.take().is_none());
        first.budget().unwrap();
        other.budget().unwrap();
        first.close();
        other.close();
        host.execute_sync_internal(&first);
        host.execute_sync_internal(&other);
        pool.give(first.budget.take().unwrap().unwrap(), 1);
        pool.give(other.budget.take().unwrap().unwrap(), 1);
        let mut reused = host.new_list().unwrap();
        let recovered = reused.indirect_budget_from(&pool, None).unwrap();
        assert_eq!((&recovered.shared, recovered.data, &recovered.card), (&original.0, original.1, &original.2));
        assert!(pool.take().is_none());
        pool.give(reused.budget.take().unwrap().unwrap(), 1);
        pool.trim(0);
        assert!(pool.take().is_none());
    }

    #[test]
    fn slab_indirect_budgets_share_one_allocation_across_lists_in_one_submission() {
        let Some(host) = host() else { return };
        let slabs = Slabs::new();
        let mut first = host.new_list().unwrap();
        let mut second = host.new_list().unwrap();
        let b1 = first.indirect_budget_from(&SPARE, Some(&slabs)).unwrap();
        let b2 = second.indirect_budget_from(&SPARE, Some(&slabs)).unwrap();
        assert_eq!(b1.shared, b2.shared);
        assert_eq!(b1.card, b2.card);
        assert_ne!(b1.offset, b2.offset);
        assert_eq!((b1.offset % SLOT_BYTES, b2.offset % SLOT_BYTES), (0, 0));
        let (addr1, addr2) = (first.budget().unwrap(), second.budget().unwrap());
        assert_ne!(addr1, addr2);
        // Write distinct markers into the two slots' mapped words before submission.
        let (d1, d2) = (b1.data, b2.data);
        unsafe {
            (d1 as *mut u32).add(1).write_volatile(0x11);
            (d2 as *mut u32).add(1).write_volatile(0x22);
        }
        first.close();
        second.close();
        // Execute both lists together in a single submission to verify shared slab transitions.
        host.execute(&[&first, &second]);
        assert!(crate::descriptor::host::device_removed().is_none());
        // After card_budget_out copies zeroed words back, both slots are 0.
        unsafe {
            assert_eq!((d1 as *const u32).add(1).read_volatile(), 0);
            assert_eq!((d2 as *const u32).add(1).read_volatile(), 0);
        }
        let recycled_offset = b1.offset;
        first.budget.take().unwrap().unwrap().return_completed();
        let third = host.new_list().unwrap();
        let b3 = third.indirect_budget_from(&SPARE, Some(&slabs)).unwrap();
        assert_eq!(b3.shared, b2.shared);
        assert_eq!(b3.offset, recycled_offset);
        drop(third);
        second.budget.take().unwrap().unwrap().return_completed();
        slabs.trim_empty();
    }

    #[test]
    fn slab_slot_reuse_waits_for_the_submission_that_used_it_to_finish() {
        // What `Slab::return_quarantined` does when a list is dropped before its
        // submission was observed finishing: the slot waits in the quarantine
        // queue until the card reaches the submission the list was sent in, and
        // only then is it leased again. `SlabSlots` is the decision and the
        // queue, so this runs without a card.
        let mut slots = SlabSlots::new_taking_first();
        let used = slots.take().expect("first slot");
        let next = slots.take().expect("second slot");
        assert_ne!(used, next);
        // Retired while submission 8, the last that may still name it, runs.
        slots.release(7, 8, used);
        // One observation short: still quarantined, so a list recorded now
        // cannot lease the words the card may still read.
        slots.reclaim_completed(7);
        assert!(!slots.free.contains(&used));
        assert!(slots.quarantined.iter().any(|&(until, slot)| until == 8 && slot == used));
        // At the observation: reusable, and the next lease is the same slot.
        slots.reclaim_completed(8);
        assert!(slots.quarantined.is_empty());
        assert!(slots.free.contains(&used));
        assert_eq!(slots.take(), Some(used));
    }

    #[test]
    fn slab_slot_release_frees_at_the_completion_observation_and_not_before() {
        let mut slots = SlabSlots::new_taking_first();
        let now = slots.take().expect("first slot");
        let later = slots.take().expect("second slot");
        assert_ne!(now, later);
        // A slot retired at the submission just seen finished is free at once:
        // a strict `>` would keep every retirement for one more submission,
        // counting the pool down a submission longer than the card takes.
        slots.release(20, 20, now);
        assert!(slots.quarantined.is_empty());
        assert!(slots.free.contains(&now));
        // One submission before it is not: freeing it early would hand a list
        // the words the card may still read.
        slots.release(19, 20, later);
        assert!(!slots.free.contains(&later));
        assert!(slots.quarantined.iter().any(|&(until, slot)| until == 20 && slot == later));
        // The queue's own drain takes the same boundary: inclusive.
        slots.reclaim_completed(19);
        assert!(slots.quarantined.iter().any(|&(_, slot)| slot == later));
        slots.reclaim_completed(20);
        assert!(slots.quarantined.is_empty());
        assert!(slots.free.contains(&later));
    }

    #[test]
    fn slab_slot_quarantine_never_frees_a_slot_before_its_own_observation() {
        let mut slots = SlabSlots::new_taking_first();
        let first = slots.take().expect("first slot");
        let second = slots.take().expect("second slot");
        let third = slots.take().expect("third slot");
        let fourth = slots.take().expect("fourth slot");
        slots.release(40, 41, first);
        slots.release(41, 42, second);
        // 41 met the first slot's wait only: a drain that pops without checking
        // would hand out the second while its submission may still run.
        slots.reclaim_completed(41);
        assert!(slots.free.contains(&first));
        assert!(!slots.free.contains(&second));
        assert!(slots.quarantined.iter().any(|&(until, slot)| until == 42 && slot == second));
        slots.reclaim_completed(42);
        assert!(slots.quarantined.is_empty());
        assert!(slots.free.contains(&second));
        // Threads that overtake each other leave the queue out of order: a slot
        // whose wait is met waits behind one whose is not, a little longer than
        // it could but never early. A scan for ready slots would free it now.
        slots.release(43, 44, third);
        slots.release(42, 43, fourth);
        slots.reclaim_completed(43);
        assert!(!slots.free.contains(&fourth));
        assert!(slots.quarantined.iter().any(|&(until, slot)| until == 43 && slot == fourth));
        slots.reclaim_completed(44);
        assert!(slots.quarantined.is_empty());
        assert!(slots.free.contains(&third));
        assert!(slots.free.contains(&fourth));
    }

    #[test]
    fn quarantine_counts_queued_submissions_and_the_bury_lag() {
        // `Slab::return_quarantined` names its wait with `quarantine_until`: the
        // newest submission the host began, plus what the title queued and the
        // host has not begun, plus `bury_lag`. Ten begun and three queued, no
        // lag: the last submission that may still name a resource retired now is
        // 13, because the queued lists get the numbers after the begun ones.
        assert_eq!(crate::host::quarantine_at(10, 3, 0), 13);
        // Everything begun having finished is not enough while what the title
        // queued has not been begun, let alone finished.
        assert!(!crate::host::quarantine_met(10, 13));
        assert!(!crate::host::quarantine_met(12, 13));
        // It finishing too is: the boundary is inclusive.
        assert!(crate::host::quarantine_met(13, 13));
        // The bury lag is counted the same way: nothing queued, sixty-four.
        assert_eq!(crate::host::quarantine_at(10, 0, 64), 74);
        assert!(!crate::host::quarantine_met(73, 74));
        assert!(crate::host::quarantine_met(74, 74));
        // Nothing begun, nothing queued, no lag: reusable at once, which is the
        // `ready_at == 0` immediate release `release` takes.
        let ready_at = crate::host::quarantine_at(0, 0, 0);
        assert_eq!(ready_at, 0);
        assert!(crate::host::quarantine_met(0, ready_at));
    }
}
