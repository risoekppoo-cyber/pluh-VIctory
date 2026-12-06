//! Batch, before-hash and upload buffer pools.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]).
pub(super) const BATCHES: u32 = 32;

/// Pooled indirect-batch UAV buffer in `D3D12_RESOURCE_STATE_COMMON`, shared
/// across all `HostList`s so idle lists never retain duplicate VRAM buffers.
pub(super) struct BatchBuf(pub(super) ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded; buffers enter the pool only after
// their owning list's last GPU submission has completed and transitioned them
// back to COMMON.
unsafe impl Send for BatchBuf {}

pub(super) static SPARE_BATCH: budget::Pool<BatchBuf, SPARE_BATCH_MAX> = budget::Pool::new();
pub(super) static SPARE_INDIRECT: budget::Pool<BatchBuf, SPARE_BATCH_MAX> = budget::Pool::new();
pub(super) const SPARE_BATCH_MAX: usize = 256;

pub(super) fn take_batch_buffer(size: u64) -> Option<ID3D12Resource> {
    if let Some(BatchBuf(buf)) = SPARE_BATCH.take() {
        return Some(buf);
    }
    let host = host()?;
    let made = crate::pool::card_uav(host, size)
        .map(|(b, _)| b)
        .or_else(|| host.uav_buffer(size))?;
    name(&made, || format!("indirect batches {size:#x}"));
    Some(made)
}

pub(super) fn batch_limit() -> usize {
    let usual = if keep_freed() { SPARE_BATCH_MAX } else { 16 };
    crate::residency::completed_vram_indirect_limit(usual)
}

/// Quarantined `Card::before` piece-hash UAV buffers (local VRAM, power-of-two
/// bucketed) so short-lived card buffers do not trigger per-frame serial
/// `CreateCommittedResource` + `MakeResident` + GPU mapping checkpoints on
/// `victory-submit`.
pub(super) struct BeforeHashPool {
    pub(super) buckets: std::collections::BTreeMap<u64, std::collections::VecDeque<(u64, ID3D12Resource)>>,
    pub(super) count: usize,
    pub(super) bytes: u64,
}

// SAFETY: D3D12 resources are free-threaded; entries are only reused after
// `quarantine_ready(ready_at)` and `references(&buf) == 1`.
unsafe impl Send for BeforeHashPool {}

pub(super) static BEFORE_HASH_POOL: Mutex<BeforeHashPool> = Mutex::new(BeforeHashPool {
    buckets: std::collections::BTreeMap::new(),
    count: 0,
    bytes: 0,
});

pub(super) const BEFORE_HASH_MAX_COUNT: usize = 64;
pub(super) const BEFORE_HASH_MAX_BYTES: u64 = 4 << 20;
pub(super) const BEFORE_HASH_SLAB_BYTES: u64 = 64 << 10;
pub(super) const BEFORE_HASH_SLAB_BLOCK: u64 = 256;
pub(super) const BEFORE_HASH_SLAB_MAX: u64 = 8192;

#[derive(Default)]
pub(super) struct BeforeSlabState {
    pub(super) used: [u64; 4],
    pub(super) quarantine: std::collections::VecDeque<(u64, u16, u16)>,
}

impl BeforeSlabState {
    pub(super) fn mask(blocks: u16) -> u64 {
        debug_assert!((1..=32).contains(&blocks) && blocks.is_power_of_two());
        (1u64 << blocks) - 1
    }

    pub(super) fn drain_ready(&mut self) {
        while let Some(&(ready_at, first, blocks)) = self.quarantine.front() {
            if !quarantine_ready(ready_at) {
                break;
            }
            self.quarantine.pop_front();
            let word = (first / 64) as usize;
            let bit = first % 64;
            self.used[word] &= !(Self::mask(blocks) << bit);
        }
    }

    pub(super) fn try_alloc(&mut self, blocks: u16) -> Option<u16> {
        self.drain_ready();
        let mask = Self::mask(blocks);
        let step = blocks as usize;
        for (w, bits) in self.used.iter_mut().enumerate() {
            let mut bit = 0usize;
            while bit + step <= 64 {
                let shifted = mask << bit;
                if *bits & shifted == 0 {
                    *bits |= shifted;
                    return Some((w * 64 + bit) as u16);
                }
                bit += step;
            }
        }
        None
    }

    pub(super) fn release(&mut self, ready_at: u64, first: u16, blocks: u16) {
        if quarantine_ready(ready_at) {
            let word = (first / 64) as usize;
            let bit = first % 64;
            self.used[word] &= !(Self::mask(blocks) << bit);
        } else {
            self.quarantine.push_back((ready_at, first, blocks));
        }
    }

    pub(super) fn is_empty(&mut self) -> bool {
        self.drain_ready();
        self.used == [0; 4] && self.quarantine.is_empty()
    }
}

pub(super) struct BeforeHashSlab {
    pub(super) buffer: ID3D12Resource,
    pub(super) base_gpu: u64,
    pub(super) state: Mutex<BeforeSlabState>,
}

// SAFETY: D3D12 resources are free-threaded; mutable state sits behind `Mutex`.
unsafe impl Send for BeforeHashSlab {}
// SAFETY: as above.
unsafe impl Sync for BeforeHashSlab {}

/// GPU UAV slice holding a card buffer's 128-bit piece hashes. Small slices
/// (`256..=8192 B`) are suballocated from persistent 64 KiB UAV slabs so
/// `victory-submit` does not incur a `MakeResident` + GPU mapping checkpoint
/// per buffer; larger buffers fall back to standalone pooled UAV buffers.
#[derive(Clone)]
pub(crate) struct BeforeHash {
    pub(super) buffer: ID3D12Resource,
    pub(super) gpu: u64,
    pub(super) slab: Option<(std::sync::Arc<BeforeHashSlab>, u16, u16)>,
}

// SAFETY: D3D12 resources and `Arc<BeforeHashSlab>` are free-threaded.
unsafe impl Send for BeforeHash {}
// SAFETY: as above.
unsafe impl Sync for BeforeHash {}

impl BeforeHash {
    pub(crate) fn gpu_address(&self) -> u64 {
        self.gpu
    }
}

pub(super) static BEFORE_HASH_SLABS: Mutex<Vec<std::sync::Arc<BeforeHashSlab>>> = Mutex::new(Vec::new());

pub(super) fn before_hash_bucket(bytes: u64) -> u64 {
    bytes.max(BEFORE_HASH_SLAB_BLOCK).next_power_of_two()
}

pub(super) fn take_before_hash(host: &Host, bytes: u64) -> Option<BeforeHash> {
    let cap = before_hash_bucket(bytes);
    if cap <= BEFORE_HASH_SLAB_MAX {
        let blocks = (cap / BEFORE_HASH_SLAB_BLOCK) as u16;
        {
            let slabs = BEFORE_HASH_SLABS.lock().unwrap_or_else(|e| e.into_inner());
            for slab in slabs.iter() {
                if let Some(first) = slab.state.lock().unwrap_or_else(|e| e.into_inner()).try_alloc(blocks) {
                    return Some(BeforeHash {
                        buffer: slab.buffer.clone(),
                        gpu: slab.base_gpu + u64::from(first) * BEFORE_HASH_SLAB_BLOCK,
                        slab: Some((slab.clone(), first, blocks)),
                    });
                }
            }
        }
        let buffer = host.uav_buffer(BEFORE_HASH_SLAB_BYTES)?;
        name(&buffer, || "title buffers on the card, hashes slab".into());
        // SAFETY: live committed UAV buffer.
        let base_gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut init = BeforeSlabState::default();
        let first = init.try_alloc(blocks).expect("empty 64 KiB slab holds <= 8 KiB slice");
        let slab = std::sync::Arc::new(BeforeHashSlab {
            buffer: buffer.clone(),
            base_gpu,
            state: Mutex::new(init),
        });
        BEFORE_HASH_SLABS.lock().unwrap_or_else(|e| e.into_inner()).push(slab.clone());
        return Some(BeforeHash {
            buffer,
            gpu: base_gpu + u64::from(first) * BEFORE_HASH_SLAB_BLOCK,
            slab: Some((slab, first, blocks)),
        });
    }
    if !crate::residency::upload_refused() {
        let mut pool = BEFORE_HASH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(queue) = pool.buckets.get_mut(&cap)
            && let Some((ready_at, buf)) = queue.front()
            && quarantine_ready(*ready_at)
            && references(buf) == 1
        {
            let (_, buf) = queue.pop_front().unwrap();
            let empty = queue.is_empty();
            pool.count = pool.count.saturating_sub(1);
            pool.bytes = pool.bytes.saturating_sub(cap);
            if empty {
                pool.buckets.remove(&cap);
            }
            // SAFETY: live committed UAV buffer.
            let gpu = unsafe { buf.GetGPUVirtualAddress() };
            return Some(BeforeHash { buffer: buf, gpu, slab: None });
        }
    }
    let before = host.uav_buffer(cap)?;
    name(&before, || "title buffer on the card, hashes of its pieces".into());
    // SAFETY: live committed UAV buffer.
    let gpu = unsafe { before.GetGPUVirtualAddress() };
    Some(BeforeHash { buffer: before, gpu, slab: None })
}

/// Recycles a retired `Card::before` hash UAV buffer or slab slice behind `bury_lag()` quarantine.
pub(crate) fn recycle_before_hash(bytes: u64, before: BeforeHash) {
    if let Some((slab, first, blocks)) = before.slab {
        let ready_at = quarantine_until();
        slab.state.lock().unwrap_or_else(|e| e.into_inner()).release(ready_at, first, blocks);
        return;
    }
    let cap = before_hash_bucket(bytes);
    if crate::residency::upload_refused() || cap > BEFORE_HASH_MAX_BYTES {
        return;
    }
    let ready_at = quarantine_until();
    let mut pool = BEFORE_HASH_POOL.lock().unwrap_or_else(|e| e.into_inner());
    if pool.count >= BEFORE_HASH_MAX_COUNT || pool.bytes.saturating_add(cap) > BEFORE_HASH_MAX_BYTES {
        return;
    }
    pool.count += 1;
    pool.bytes += cap;
    pool.buckets.entry(cap).or_default().push_back((ready_at, before.buffer));
}

pub(super) fn trim_before_hash_pool() {
    let dropped = {
        let mut pool = BEFORE_HASH_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.count = 0;
        pool.bytes = 0;
        std::mem::take(&mut pool.buckets)
    };
    drop(dropped);
    let dropped_slabs: Vec<std::sync::Arc<BeforeHashSlab>> = {
        let mut slabs = BEFORE_HASH_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let mut keep = Vec::with_capacity(slabs.len());
        let mut out = Vec::new();
        for slab in slabs.drain(..) {
            let empty = std::sync::Arc::strong_count(&slab) == 1
                && slab.state.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
            if empty {
                out.push(slab);
            } else {
                keep.push(slab);
            }
        }
        *slabs = keep;
        out
    };
    drop(dropped_slabs);
}

/// Quarantined power-of-two staging buffers for `HostList::upload` (`CopyTextureRegion`
/// footprints), eliminating per-frame `shared_buffer` allocations on list workers.
pub(super) struct PooledUpload {
    pub(super) ready_at: u64,
    pub(super) buffer: ID3D12Resource,
    pub(super) data: usize,
    pub(super) cap: u64,
    pub(super) shared: bool,
}

// SAFETY: D3D12 resources are free-threaded; persistent mapping lives with `buffer`.
unsafe impl Send for PooledUpload {}

pub(super) struct UploadPool {
    pub(super) buckets: std::collections::BTreeMap<(u64, bool), std::collections::VecDeque<PooledUpload>>,
    pub(super) bytes: u64,
}

pub(super) static UPLOAD_POOL: Mutex<UploadPool> = Mutex::new(UploadPool {
    buckets: std::collections::BTreeMap::new(),
    bytes: 0,
});

pub(super) const UPLOAD_POOL_MAX_ITEM: u64 = 1 << 20;
pub(super) const UPLOAD_POOL_MAX_BYTES: u64 = 16 << 20;

pub(super) fn upload_bucket(size: u64) -> u64 {
    size.max(4096).next_power_of_two()
}

pub(super) fn take_pooled_upload(host: &Host, size: u64, shared: bool) -> Option<(ID3D12Resource, usize, u64, bool)> {
    let cap = upload_bucket(size);
    // Always attempt pool reuse first regardless of commit headroom: reusing an
    // already-committed buffer never grows commit and prevents per-frame
    // CreateCommittedResource + MakeResident churn on Windows' auto-pagefile plateau.
    {
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(queue) = pool.buckets.get_mut(&(cap, shared))
            && let Some(pos) = queue
                .iter()
                .position(|entry| quarantine_ready(entry.ready_at) && references(&entry.buffer) == 1)
        {
            let item = queue.remove(pos).unwrap();
            let empty = queue.is_empty();
            pool.bytes = pool.bytes.saturating_sub(item.cap);
            if empty {
                pool.buckets.remove(&(cap, shared));
            }
            return Some((item.buffer, item.data, item.cap, item.shared));
        }
    }
    let (buffer, data) = if shared { host.shared_buffer(cap)? } else { host.upload_buffer(cap)? };
    name(&buffer, || format!("list upload {cap:#x}"));
    Some((buffer, data as usize, cap, shared))
}

pub(super) fn recycle_pooled_uploads(mut items: Vec<(ID3D12Resource, usize, u64, bool)>) {
    recycle_pooled_uploads_from(&mut items);
}

pub(super) fn recycle_pooled_uploads_from(items: &mut Vec<(ID3D12Resource, usize, u64, bool)>) {
    if items.is_empty() {
        return;
    }
    if crate::residency::emergency_commit() {
        items.clear();
        return;
    }
    // `Deferred::drop` only runs after `HostList::reset()` (post-GPU fence) or
    // list drop, matching `give_chunks()`, and `take_pooled_upload` still verifies
    // unique COM ownership (`references == 1`).
    let ready_at = 0;
    let mut overflow = Vec::new();
    {
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        for (buffer, data, cap, shared) in items.drain(..) {
            if cap <= UPLOAD_POOL_MAX_ITEM && pool.bytes.saturating_add(cap) <= UPLOAD_POOL_MAX_BYTES {
                pool.bytes += cap;
                pool.buckets.entry((cap, shared)).or_default().push_back(PooledUpload {
                    ready_at,
                    buffer,
                    data,
                    cap,
                    shared,
                });
            } else {
                overflow.push(buffer);
            }
        }
    }
    drop(overflow);
}

pub(super) fn trim_upload_pool() {
    let dropped = {
        let mut pool = UPLOAD_POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.bytes = 0;
        std::mem::take(&mut pool.buckets)
    };
    drop(dropped);
}

/// Release idle committed resources immediately on allocation failure.
pub(crate) fn drop_spare_indirect() {
    budget::SPARE.trim(0);
    budget::SLABS.trim_empty();
    SPARE_BATCH.trim(0);
    trim_before_hash_pool();
    trim_upload_pool();
    crate::shadow::loose_shared_trim();
    crate::shadow::loose_bar_trim();
}
