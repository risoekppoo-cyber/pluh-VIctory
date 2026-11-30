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
        while let Some(&(ready_at, slot)) = self.quarantined.front() {
            if !crate::host::quarantine_ready(ready_at) {
                break;
            }
            self.quarantined.pop_front();
            self.free.push(slot);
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
        if crate::host::quarantine_ready(ready_at) {
            slots.free.push(slot);
        } else {
            slots.quarantined.push_back((ready_at, slot));
        }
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
}
