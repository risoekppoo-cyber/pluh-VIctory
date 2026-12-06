//! Card sync and check recording, frozen inputs and card slots.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// One dirty copy and the offsets of it that go up.
pub(super) type CardDirty = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// The compare's pipelines and its results' buffer, as the card's lists bind
/// them.
#[derive(Clone, Copy)]
pub(super) struct CardBind<'a> {
    pub(super) root: &'a ID3D12RootSignature,
    pub(super) pso: &'a ID3D12PipelineState,
    pub(super) batch: Option<&'a (ID3D12RootSignature, ID3D12PipelineState)>,
    pub(super) differs: &'a ID3D12Resource,
}

impl CardWork {
    pub(super) fn bind(&self) -> CardBind<'_> {
        CardBind {
            root: &self.root,
            pso: &self.pso,
            batch: self.batch_compare.as_ref(),
            differs: &self.differs.0,
        }
    }
}

/// [`CardBind`], owned: for the sender, which takes no lock of `CARD_WORK`.
pub(super) struct CardBindings {
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
    pub(super) batch: Option<(ID3D12RootSignature, ID3D12PipelineState)>,
    pub(super) differs: ID3D12Resource,
}

impl CardBindings {
    pub(super) fn of(bind: CardBind<'_>) -> Self {
        Self {
            root: bind.root.clone(),
            pso: bind.pso.clone(),
            batch: bind.batch.cloned(),
            differs: bind.differs.clone(),
        }
    }

    pub(super) fn bind(&self) -> CardBind<'_> {
        CardBind {
            root: &self.root,
            pso: &self.pso,
            batch: self.batch.as_ref(),
            differs: &self.differs,
        }
    }
}

/// What recording the sync list reads of each dirty copy (by its index in
/// the dirty list): read from the copies as it records ([`LiveSync`]), or as
/// the submitting thread read them before ([`FrozenSync`]).
pub(super) trait SyncInputs {
    /// The offsets of a copy on reused card memory to be zeroed and the
    /// source of the zeros; this takes the copy's one-shot flag.
    fn zero(&self, i: usize) -> Option<(Vec<(usize, usize)>, ID3D12Resource)>;
    /// `Shadow::card_meta`.
    fn meta(&self, i: usize) -> Option<(Option<BeforeHash>, u64)>;
    /// `Shadow::card_hash_size`.
    fn hash_size(&self, i: usize) -> u64;
}

/// The zeroing a copy on reused card memory needs, if its flag says so:
/// what of it is not sent up and a source of zeros for that. Takes the flag.
pub(super) fn card_zero_plan(host: &Host, shadow: &crate::shadow::Shadow, ranges: &[(usize, usize)]) -> Option<(Vec<(usize, usize)>, ID3D12Resource)> {
    if !shadow.card_take_needs_zero() {
        return None;
    }
    let (_, card_size) = shadow.card_meta()?;
    let gaps = crate::shadow::outside_ranges(0, card_size as usize, ranges);
    if gaps.is_empty() {
        return None;
    }
    let max_gap = gaps.iter().map(|&(a, b)| (b - a) as u64).max().unwrap_or(0);
    let zeros = host.texture_zero_source(max_gap)?;
    Some((gaps, zeros))
}

/// The sync list references every zero source until its submission retires.
/// Typically one cached buffer serves all clears, with no heap allocation here.
#[derive(Default)]
pub(super) struct CardZeroSources {
    pub(super) last: Option<ID3D12Resource>,
    pub(super) earlier: Vec<ID3D12Resource>,
}

impl CardZeroSources {
    pub(super) fn remember(&mut self, source: ID3D12Resource, keep_earlier: bool) {
        if !keep_earlier {
            self.last = Some(source);
            return;
        }
        let ptr = source.as_raw();
        if self.last.as_ref().is_some_and(|last| last.as_raw() == ptr)
            || self.earlier.iter().any(|old| old.as_raw() == ptr)
        {
            return;
        }
        if let Some(last) = self.last.replace(source) {
            self.earlier.push(last);
        }
    }
}

/// Keep prior sources if a clear used an uncached allocation or grew the cache.
pub(super) fn keep_card_zero_sources() -> bool {
    crate::asked_for!("VICTORY_KEEP_CARD_ZERO_SOURCES")
}

/// [`SyncInputs`] read from the copies while the list is recorded.
pub(super) struct LiveSync<'a> {
    pub(super) host: &'a Host,
    pub(super) dirty: &'a [CardDirty],
}

impl SyncInputs for LiveSync<'_> {
    fn zero(&self, i: usize) -> Option<(Vec<(usize, usize)>, ID3D12Resource)> {
        card_zero_plan(self.host, &self.dirty[i].0, &self.dirty[i].1)
    }

    fn meta(&self, i: usize) -> Option<(Option<BeforeHash>, u64)> {
        self.dirty[i].0.card_meta()
    }

    fn hash_size(&self, i: usize) -> u64 {
        self.dirty[i].0.card_hash_size()
    }
}

/// Records the sync of copies in the card's memory (`VICTORY_SUBMIT_FAST=1`'s
/// recording): zeroing of reused card memory, the sends, the rehash passes,
/// and with `join_sync` the transitions back to the common state. The list,
/// and the last source of zeros it copies from.
///
/// # Safety
/// The pair's last run has finished and nothing else records into it; live
/// buffers; `dirty` and `own` are the same submission's.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn record_card_sync(
    host: &Host,
    (allocator, list): &Prelude,
    bind: CardBind<'_>,
    phase: Option<(&GpuPhaseTimer, u32)>,
    dirty: &[CardDirty],
    whole: &[std::sync::Arc<crate::shadow::Shadow>],
    own: Option<send::Sends<'_>>,
    join_sync: bool,
    inputs: &impl SyncInputs,
) -> windows::core::Result<(ID3D12CommandList, CardZeroSources)> {
    use std::sync::Arc;
    let mut zero_sources = CardZeroSources::default();
    let keep_earlier = keep_card_zero_sources();
    // SAFETY: the caller's.
    let cmd = unsafe {
        allocator.Reset()?;
        list.Reset(allocator, None)?;
        if let Some((p, slot)) = phase {
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE);
        }
        let mut sent = Vec::new();
        let mut transitioned = Vec::new();
        let mut zeroed: Vec<*mut std::ffi::c_void> = Vec::new();
        for (i, (shadow, _)) in dirty.iter().enumerate() {
            let Some((gaps, zeros)) = inputs.zero(i) else {
                continue;
            };
            for &(a, b) in &gaps {
                list.CopyBufferRegion(&shadow.buffer, a as u64, &zeros, 0, (b - a) as u64);
            }
            zero_sources.remember(zeros, keep_earlier);
            zeroed.push(shadow.buffer.as_raw());
        }
        let hashed = |i: usize| inputs.meta(i).is_some_and(|(before, _)| before.is_some());
        if let Some(own) = own {
            own.record(host, list, dirty, |shadow| zeroed.contains(&shadow.buffer.as_raw()), hashed);
        }
        for (i, (shadow, ranges)) in dirty.iter().enumerate() {
            let Some((before, _)) = inputs.meta(i) else {
                continue;
            };
            let was_zeroed = zeroed.contains(&shadow.buffer.as_raw());
            if own.is_none() {
                let Some((staging, _, _)) = shadow.card_sides() else {
                    continue;
                };
                for &(a, b) in ranges {
                    list.CopyBufferRegion(&shadow.buffer, a as u64, staging, shadow.staging_offset() + a as u64, (b - a) as u64);
                }
            }
            let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
            crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
            crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
            let need_read_transition = before.is_some()
                && ((own.is_none() && (!ranges.is_empty() || was_zeroed)) || (own.is_some() && ranges.is_empty() && was_zeroed));
            if need_read_transition {
                let raw = shadow.buffer.as_raw();
                if !transitioned.contains(&raw) {
                    transitioned.push(raw);
                    sent.push(transition(
                        &shadow.buffer,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    ));
                }
            }
        }
        if !sent.is_empty() {
            list.ResourceBarrier(&sent);
        }
        if let Some((p, slot)) = phase {
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE + 1);
        }
        let batch_rehash = bind.batch.is_some();
        let mut batching: Option<bool> = None;
        if !batch_rehash {
            list.SetComputeRootSignature(bind.root);
            list.SetPipelineState(bind.pso);
            list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
        }
        let reuse = upcheck::reuse_card_recording();
        let mut spans = upcheck::RehashSpans::default();
        for (i, (shadow, ranges)) in dirty.iter().enumerate() {
            let whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
            if reuse && ranges.is_empty() && !whole {
                continue;
            }
            let (Some((Some(before), _)), size) = (inputs.meta(i), inputs.hash_size(i)) else {
                continue;
            };
            let joins = rehash_runs() || own.is_some();
            let runs = spans.build(reuse, whole, ranges, joins, true, |a, b| shadow.card_run(a, b));
            if runs.is_empty() {
                continue;
            }
            let pieces_sum: u64 = runs.iter().map(|r| u64::from(r.pieces)).sum();
            CARD_PASSES[1].fetch_add(pieces_sum, Ordering::Relaxed);
            if batch_rehash {
                let (batch_root, batch_pso) = bind.batch.unwrap();
                if batching != Some(true) {
                    list.SetComputeRootSignature(batch_root);
                    list.SetPipelineState(batch_pso);
                    list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
                    batching = Some(true);
                }
                list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                let mut idx = 0usize;
                let mut dispatches = 0u64;
                while idx < runs.len() {
                    let skew = runs[idx].skew;
                    let mut b = compare_batch::Batch::new(size as u32, skew, 0);
                    let mut pushed = 0usize;
                    while idx < runs.len() && runs[idx].skew == skew && b.push(runs[idx].first, runs[idx].pieces, 0) {
                        idx += 1;
                        pushed += 1;
                    }
                    if pushed > 0 {
                        let dwords = 4 + 4 * b.words[3];
                        list.SetComputeRoot32BitConstants(0, dwords, b.words.as_ptr().cast(), 0);
                        list.Dispatch(b.groups, 1, 1);
                        dispatches += 1;
                    } else {
                        // Oversized single run (> 65535 groups): a plain pass.
                        list.SetComputeRootSignature(bind.root);
                        list.SetPipelineState(bind.pso);
                        list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
                        list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                        list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                        batching = Some(false);
                        card_pass(list, &runs[idx], size as u32, 0, 0);
                        dispatches += 1;
                        idx += 1;
                        if idx < runs.len() {
                            list.SetComputeRootSignature(batch_root);
                            list.SetPipelineState(batch_pso);
                            list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
                            list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                            list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                            batching = Some(true);
                        }
                    }
                }
                CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
            } else {
                list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                for run in runs {
                    card_pass(list, run, size as u32, 0, 0);
                }
            }
        }
        if join_sync && let Some(own) = own {
            own.finish_to_common(list, dirty, &zeroed, hashed);
        }
        if let Some((p, slot)) = phase {
            let base = slot * GPU_PHASE_STRIDE;
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 2);
            list.ResolveQueryData(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base, 3, &p.readback, u64::from(base) * 8);
        }
        list.Close()?;
        list.cast()?
    };
    Ok((cmd, zero_sources))
}

/// What the compare of a range reads of its copy: `Shadow::card_meta` and
/// `Shadow::card_hash_size`.
pub(super) type CardCheckMeta = (Option<(Option<BeforeHash>, u64)>, u64);

/// Records the compare of the compared ones of `ranges`, in their order
/// (`VICTORY_SUBMIT_FAST=1`'s recording). `meta` is what each range's copy
/// holds for it; `flown`: the compare stores the hashes it made.
///
/// # Safety
/// The pair's last run has finished and nothing else records into it; live
/// buffers; the ranges' results are reserved for this plan.
pub(super) unsafe fn record_card_check(
    (allocator, list): &Prelude,
    bind: CardBind<'_>,
    phase: Option<(&GpuPhaseTimer, u32)>,
    ranges: &[CardRange],
    flown: bool,
    meta: impl Fn(&CardRange) -> CardCheckMeta,
) -> windows::core::Result<ID3D12CommandList> {
    // SAFETY: the caller's.
    unsafe {
        allocator.Reset()?;
        list.Reset(allocator, None)?;
        if let Some((p, slot)) = phase {
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE + 3);
        }
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        }]);
        let mut ranges = ranges.iter().filter(|r| r.compared).peekable();
        let mut batching = None;
        let reuse = upcheck::reuse_card_recording();
        let mut bindings = upcheck::CheckBindings::default();
        while let Some(r) = ranges.next() {
            let Some((card, before, size)) = bindings.meta(reuse, card_key(&r.shadow), || {
                let (Some((Some(before), _)), size) = meta(r) else {
                    return None;
                };
                Some((r.shadow.buffer_gpu(), before.gpu_address(), size as u32))
            }) else {
                continue;
            };
            let mode = if flown && !r.picked { 2 } else { 1 };
            let batch = bind.batch.map(|_| compare_batch::take(r, &mut ranges, size, mode));
            let use_batch = batch.as_ref().is_some_and(|batch| batch.words[3] >= 1);
            if batching != Some(use_batch) {
                let (root, pso) = if use_batch {
                    let (root, pso) = bind.batch.unwrap();
                    (root, pso)
                } else {
                    (bind.root, bind.pso)
                };
                list.SetComputeRootSignature(root);
                list.SetPipelineState(pso);
                list.SetComputeRootUnorderedAccessView(3, bind.differs.GetGPUVirtualAddress());
                batching = Some(use_batch);
                bindings.new_root();
            }
            let (bind_card, bind_before) = bindings.bind(reuse, card, before);
            if bind_card {
                list.SetComputeRootShaderResourceView(1, card);
            }
            if bind_before {
                list.SetComputeRootUnorderedAccessView(2, before);
            }
            if let Some(batch) = batch.filter(|_| use_batch) {
                let dwords = 4 + 4 * batch.words[3];
                list.SetComputeRoot32BitConstants(0, dwords, batch.words.as_ptr().cast(), 0);
                list.Dispatch(batch.groups, 1, 1);
            } else {
                card_pass(list, &r.span, size, r.at, mode);
            }
            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
        }
        if let Some((p, slot)) = phase {
            let base = slot * GPU_PHASE_STRIDE + 3;
            list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1);
            list.ResolveQueryData(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base, 2, &p.readback, u64::from(base) * 8);
        }
        list.Close()?;
        list.cast()
    }
}

/// [`SyncInputs`] as they were read once, in order: what the sender's
/// recording of the sync reads instead of the copies.
#[derive(Default)]
pub(super) struct FrozenInputs {
    pub(super) zeros: Vec<Option<(Vec<(usize, usize)>, ID3D12Resource)>>,
    pub(super) metas: Vec<Option<(Option<BeforeHash>, u64)>>,
    pub(super) hash_sizes: Vec<u64>,
}

impl FrozenInputs {
    /// Reads `live` for `n` copies as the wave's recording does: every
    /// zeroing first (each one-shot flag taken exactly once), then what each
    /// copy holds.
    pub(super) fn read(live: &impl SyncInputs, n: usize) -> Self {
        Self {
            zeros: (0..n).map(|i| live.zero(i)).collect(),
            metas: (0..n).map(|i| live.meta(i)).collect(),
            hash_sizes: (0..n).map(|i| live.hash_size(i)).collect(),
        }
    }

    /// Keep the distinct sources that the sender's list may copy from.
    pub(super) fn zero_sources(&self) -> CardZeroSources {
        let mut sources = CardZeroSources::default();
        for (_, zeros) in self.zeros.iter().flatten() {
            sources.remember(zeros.clone(), true);
        }
        sources
    }
}

impl SyncInputs for FrozenInputs {
    fn zero(&self, i: usize) -> Option<(Vec<(usize, usize)>, ID3D12Resource)> {
        self.zeros.get(i).cloned().flatten()
    }

    fn meta(&self, i: usize) -> Option<(Option<BeforeHash>, u64)> {
        self.metas.get(i).cloned().flatten()
    }

    fn hash_size(&self, i: usize) -> u64 {
        self.hash_sizes.get(i).copied().unwrap_or(0)
    }
}

/// A copy's key in [`StagedCard::check_metas`]: its address, which no other
/// copy has while the frozen ranges hold it.
pub(super) fn card_key(shadow: &std::sync::Arc<crate::shadow::Shadow>) -> usize {
    std::sync::Arc::as_ptr(shadow) as usize
}

/// `read` of the first item with each distinct key, once, by key.
pub(super) fn read_once<K: std::hash::Hash + Eq, T, V>(items: impl Iterator<Item = (K, T)>, mut read: impl FnMut(T) -> V) -> std::collections::HashMap<K, V> {
    let mut out = std::collections::HashMap::new();
    for (key, item) in items {
        out.entry(key).or_insert_with(|| read(item));
    }
    out
}

/// What the submitting thread takes for the sender's recording before the
/// wave ([`card_record_sender_on`]): what only it may read or take now.
pub(super) struct StagedCard {
    /// By dirty index.
    pub(super) sync: FrozenInputs,
    /// The compared ranges, in their order, and what their copies hold for
    /// the compare (by copy).
    pub(super) checks: Vec<CardRange>,
    pub(super) check_metas: std::collections::HashMap<usize, CardCheckMeta>,
}

impl StagedCard {
    /// Read as the wave's recording reads them; the zero flags are taken
    /// here instead of there.
    pub(super) fn take(host: &Host, dirty: &[CardDirty], ranges: &[CardRange]) -> Self {
        let sync = FrozenInputs::read(&LiveSync { host, dirty }, dirty.len());
        let checks: Vec<CardRange> = ranges.iter().filter(|r| r.compared).cloned().collect();
        let check_metas = read_once(checks.iter().map(|r| (card_key(&r.shadow), r)), |r: &CardRange| {
            (r.shadow.card_meta(), r.shadow.card_hash_size())
        });
        Self { sync, checks, check_metas }
    }
}

/// The sync list the sender records: everything it reads, owned.
pub(super) struct FrozenSync {
    pub(super) pair: Prelude,
    pub(super) dirty: Vec<CardDirty>,
    pub(super) whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    pub(super) sends: send::Layout,
    pub(super) inputs: FrozenInputs,
}

/// The compare list the sender records: everything it reads, owned.
pub(super) struct FrozenCheck {
    pub(super) pair: Prelude,
    pub(super) ranges: Vec<CardRange>,
    pub(super) metas: std::collections::HashMap<usize, CardCheckMeta>,
    pub(super) flown: bool,
}

/// A submission's card lists for the sender to record
/// ([`card_record_sender_on`]). The pairs are clones of those the plan holds
/// (`CardPlan::lists`), which go back to their pools only in
/// `Host::card_done`, after the flight has landed.
pub(super) struct FrozenCard {
    pub(super) bind: CardBindings,
    pub(super) sync: Option<FrozenSync>,
    pub(super) check: Option<FrozenCheck>,
    /// The slots of the submission's lists reserved for them (`Host::submit`).
    pub(super) sync_at: Option<usize>,
    pub(super) check_at: Option<usize>,
}

// SAFETY: D3D12 objects (free-threaded) and copies kept alive by their `Arc`s;
// the pairs are recorded by one thread, the one that owns this.
unsafe impl Send for FrozenCard {}

/// Puts a submission's sync of copies in the card's memory first in `lists`
/// (`VICTORY_SYNC_JOIN=1`: it runs strictly before `card_steps` and the
/// title's lists without an `ExecuteCommandLists` boundary of its own),
/// moving `firsts` behind it, and its compare last. `Some(None)`: a slot
/// reserved for the list the sender records ([`FrozenCard`]). Where the two
/// went.
pub(super) fn place_card_lists<T>(
    lists: &mut Vec<Option<T>>,
    firsts: &mut [usize],
    sync: Option<Option<T>>,
    check: Option<Option<T>>,
) -> (Option<usize>, Option<usize>) {
    let sync_at = sync.map(|sync| {
        lists.insert(0, sync);
        firsts.iter_mut().for_each(|first| *first += 1);
        0
    });
    let compare_at = check.map(|check| {
        let at = lists.len();
        lists.push(check);
        at
    });
    (sync_at, compare_at)
}

/// Whether `at` is a reserved, still empty slot of `lists`.
pub(super) fn free_slot<T>(lists: &[Option<T>], at: Option<usize>) -> Result<usize, &'static str> {
    let at = at.ok_or("no slot was reserved for it")?;
    match lists.get(at) {
        None => Err("its slot is past the lists"),
        Some(Some(_)) => Err("its slot holds a list already"),
        Some(None) => Ok(at),
    }
}

/// Checks both slots before anything is recorded: each recorder planned has
/// a slot of its own, empty.
pub(super) fn card_slots_ok<T>(lists: &[Option<T>], sync: Option<Option<usize>>, check: Option<Option<usize>>) -> Result<(), String> {
    let sync = sync.map(|at| free_slot(lists, at)).transpose().map_err(|e| format!("the sync of copies in the card's memory: {e}"))?;
    let check = check
        .map(|at| free_slot(lists, at))
        .transpose()
        .map_err(|e| format!("the compare of copies in the card's memory: {e}"))?;
    if sync.is_some() && sync == check {
        return Err("the sync and the compare of copies in the card's memory were given one slot".into());
    }
    Ok(())
}

impl FrozenCard {
    /// Records the sync, then the compare, into their slots of `lists`. An
    /// error leaves the lists unfit to send: the caller ends the run.
    pub(super) fn record_into(&self, host: &Host, lists: &mut [Option<ID3D12CommandList>]) -> Result<(), String> {
        card_slots_ok(lists, self.sync.as_ref().map(|_| self.sync_at), self.check.as_ref().map(|_| self.check_at))?;
        let bind = self.bind.bind();
        if let Some(sync) = &self.sync {
            // SAFETY: the plan took the pair from its pool and gives it back
            // only after the flight has landed; this thread alone records it.
            // The buffers are held by the plan and by `sync`.
            let (cmd, _) = unsafe {
                record_card_sync(host, &sync.pair, bind, None, &sync.dirty, &sync.whole, Some(sync.sends.sends()), true, &sync.inputs)
            }
            .map_err(|e| format!("host copies in the card's memory could not be brought up to date (on the sender, {e})"))?;
            lists[self.sync_at.unwrap_or_default()] = Some(cmd);
        }
        if let Some(check) = &self.check {
            let meta = |r: &CardRange| check.metas.get(&card_key(&r.shadow)).cloned().unwrap_or((None, 0));
            // SAFETY: as for the sync; the results were reserved by the plan.
            let cmd = unsafe { record_card_check(&check.pair, bind, None, &check.ranges, check.flown, meta) }
                .map_err(|e| format!("the compare of host copies in the card's memory could not be recorded (on the sender, {e})"))?;
            lists[self.check_at.unwrap_or_default()] = Some(cmd);
        }
        Ok(())
    }
}

/// The copies a plan keeps alive, and with `keep` the dirty list itself, for
/// the sender's recording ([`FrozenSync`]).
pub(super) fn card_synced(dirty: Vec<CardDirty>, keep: bool) -> (Vec<std::sync::Arc<crate::shadow::Shadow>>, Vec<CardDirty>) {
    if keep {
        (dirty.iter().map(|(shadow, _)| shadow.clone()).collect(), dirty)
    } else {
        (dirty.into_iter().map(|(shadow, _)| shadow).collect(), Vec::new())
    }
}

/// The memory a plan keeps, and with `split` where the sends lie in it, for
/// the sender's recording ([`FrozenSync`]).
pub(super) fn card_sends(own: Option<send::Own>, split: bool) -> (Option<send::Memory>, Option<send::Layout>) {
    match own {
        Some(own) if split => {
            let (memory, layout) = own.into_parts();
            (Some(memory), Some(layout))
        }
        own => (own.map(send::Own::memory), None),
    }
}

pub(super) struct CardPlan {
    /// (`VICTORY_CARD_RECORD_SENDER=1`) The lists the sender records, until
    /// `Host::submit` gives them to it.
    pub(super) frozen: Option<FrozenCard>,
    pub(super) ranges: Vec<CardRange>,
    /// (`VICTORY_SYNC_JOIN=1`) `card_sync` list prepended to the submission's
    /// `ExecuteCommandLists` instead of submitted separately.
    pub(super) sync: Option<ID3D12CommandList>,
    /// The compare, run after the submission's lists.
    pub(super) check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    pub(super) _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    pub(super) lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    pub(super) sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    pub(super) looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    pub(super) sends: Option<send::Memory>,
    /// Zero sources kept alive while the GPU clears reused pooled card buffers.
    pub(super) _zeros: CardZeroSources,
    /// (`VICTORY_GPU_PHASE_TIME=1`) `(ring_slot, has_sync, has_check)`.
    pub(super) phase_slot: Option<(u32, bool, bool)>,
    #[cfg(feature = "diagnostics")]
    pub(super) no_store: no_store::Predicted,
}
