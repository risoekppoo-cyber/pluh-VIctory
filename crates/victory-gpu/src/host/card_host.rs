//! The host's card work: pipelines, the card pass before submission, freezing and finishing.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

impl Host {

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    pub(super) fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    pub(super) fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        state.0 += 1;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, state.0) };
        if let Some((since, worked_then)) = state.1.take() {
            let idle_us = since.elapsed().as_micros() as u64;
            let worked_us = worked().saturating_sub(worked_then);
            CARD_CLOCK_US[0].fetch_add(idle_us, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked_us, Ordering::Relaxed);
            if submit_split_on() {
                CARD_CLOCK_SPLIT[0].fetch_add(1, Ordering::Relaxed);
                CARD_CLOCK_SPLIT[1].fetch_max(idle_us, Ordering::Relaxed);
                let after_present = CARD_AFTER_PRESENT.swap(false, Ordering::Relaxed);
                if after_present {
                    CARD_CLOCK_SPLIT[2].fetch_add(idle_us, Ordering::Relaxed);
                    CARD_CLOCK_SPLIT[3].fetch_add(1, Ordering::Relaxed);
                }
                if idle_us > 5000 && crate::frame::current() > 2500 {
                    static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                    if LOGGED.fetch_add(1, Ordering::Relaxed) < 12 {
                        tracing::info!(
                            "big GPU idle bubble: {:.2} ms (worked_behind={:.2} ms, after_present={}, frame={})",
                            idle_us as f64 / 1000.0,
                            worked_us as f64 / 1000.0,
                            after_present,
                            crate::frame::current(),
                        );
                    }
                }
            }
        } else if submit_split_on() {
            CARD_AFTER_PRESENT.store(false, Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                false
            }
        })
    }

    pub(super) fn card_pipeline(&self, source: &str) -> windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )?;
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        // SAFETY: the blob's own bytes; the root signature is inside the
        // shader.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok((root, pso))
        }
    }

    pub(super) fn make_card_work(&self) -> windows::core::Result<CardWork> {
        let tree_def = if submit_fast() { "#define PLUH_WIDE 1\n#define PLUH_TREE 1\n" } else { "" };
        let (root, pso) = if tree_def.is_empty() {
            self.card_pipeline(CARD_COMPARE)?
        } else {
            self.card_pipeline(&format!("{tree_def}{CARD_COMPARE}"))?
        };
        #[cfg(feature = "diagnostics")]
        name(&pso, || crate::replay::play::COMPARE.into());
        let batch_compare = if crate::switch::on("VICTORY_PLUH_COMPARE_BATCH") {
            match self.card_pipeline(&format!("#define PLUH_BATCH 1\n{tree_def}{CARD_COMPARE}")) {
                Ok(pipeline) => {
                    tracing::info!("Pluh batched GPU compare pipeline ready");
                    Some(pipeline)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Pluh batched GPU compare pipeline unavailable");
                    None
                }
            }
        } else {
            None
        };
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        let phase = if gpu_phase_time_on() {
            let mut heap: Option<ID3D12QueryHeap> = None;
            let count = GPU_PHASE_RING * GPU_PHASE_STRIDE;
            // SAFETY: valid D3D12 device and query heap descriptor.
            let ok = unsafe {
                self.device.CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: count,
                        NodeMask: 0,
                    },
                    &mut heap,
                )
            };
            let freq = unsafe { self.queue.GetTimestampFrequency().unwrap_or(0) };
            GPU_PHASE_FREQ.store(freq, Ordering::Relaxed);
            match (ok, heap, self.shared_buffer(u64::from(count) * 8)) {
                (Ok(()), Some(heap), Some((readback, rb_data))) if freq > 0 => {
                    name(&readback, || "gpu phase timestamps".into());
                    Some(GpuPhaseTimer {
                        heap,
                        readback,
                        data: rb_data as usize,
                        next: 0,
                    })
                }
                _ => None,
            }
        } else {
            None
        };
        Ok(CardWork {
            sync: vec![list()?],
            check: vec![list()?],
            fetch: list()?,
            root,
            pso,
            batch_compare,
            differs: (differs, data as usize, RESULTS),
            fetched: None,
            phase,
            taken: 0,
            out: 0,
        })
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    pub(super) fn card_before(
        &self,
        declared: &[Declared],
        picked: &crate::picked::Ranges,
        flown: bool,
        prelude_jobs: &mut Vec<(usize, usize, PreludePlan)>,
        lists: &mut [Option<ID3D12CommandList>],
        sender_ok: bool,
    ) -> Option<CardPlan> {
        use std::sync::Arc;
        if !crate::shadow::cards() {
            return None;
        }
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<&crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).collect();
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let sent_as = match order.as_mut() {
            Some(order) => {
                **order += 1;
                **order
            }
            None => 0,
        };
        let sub_split = submit_split_on();
        let t_dirty = sub_split.then(std::time::Instant::now);
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let mut dirty = crate::shadow::card_dirty(sent_as);
        gathering.end();
        if let Some(t) = t_dirty {
            CARD_SUB_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if shadow.card_make_before(|size| take_before_hash(self, crate::shadow::card_hash_bytes(size))) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut looks = None;
        let mut keep_zeros = CardZeroSources::default();
        // Phase 2 (R26): ensure any declared shader-write ranges on sparse windows
        // have their unmapped 64 KiB tiles committed + added to `dirty` (and noted
        // in `Card::sent` under `relay`), then filter for committed CPU pages before
        // `send::take`, and map GPU tiles ONLY after `send::take` succeeds so no
        // recycled GPU tile is ever exposed unwritten if `send::take` returns `None`.
        for (shadow, dec_ranges) in &declared {
            if !shadow.is_sparse() {
                continue;
            }
            let unmapped = shadow.unmapped_sparse_declared_ranges(dec_ranges);
            if unmapped.is_empty() {
                continue;
            }
            shadow.card_note_sent(sent_as, &unmapped);
            if let Some((_, existing)) = dirty.iter_mut().find(|(s, _)| Arc::ptr_eq(s, shadow)) {
                existing.extend(unmapped);
                *existing = crate::shadow::join_offset_ranges(std::mem::take(existing));
            } else {
                dirty.push((shadow.clone(), unmapped));
            }
        }
        let sparse_can_map = crate::sparse_buf::can_allocate_tiles();
        for (shadow, ranges) in &mut dirty {
            if shadow.is_sparse() && !ranges.is_empty() {
                let (ready, failed) = shadow.filter_committed_sparse_ranges(std::mem::take(ranges));
                if !failed.is_empty() {
                    crate::shadow::defer_sparse_retry(shadow, failed);
                }
                if sparse_can_map || ready.is_empty() {
                    *ranges = ready;
                } else {
                    // Pool has no free tiles or VRAM room right now: upload only
                    // already-mapped tiles and defer unmapped ones to the 1 Hz
                    // residency tick instead of copying them through `send::take`.
                    let (mapped, unmapped) = shadow.split_mapped_sparse_ranges(ready);
                    *ranges = mapped;
                    if !unmapped.is_empty() {
                        crate::shadow::defer_sparse_retry(shadow, unmapped);
                    }
                }
            }
        }
        // The bytes as they are now, whatever later submissions put there.
        // Under `submit_fast()` + `!upcheck::on()`, defer the actual CPU->BAR
        // memcpy/scatter (`send_work`) into the unified `wide_each` wave below
        // so it overlaps with `card_sync`, `card_check`, and `prelude` D3D12
        // command recording (which only read offsets & D3D12 handles, never
        // `memory.data` bytes).
        let t_take = sub_split.then(std::time::Instant::now);
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let defer_send = submit_fast() && !upcheck::on() && send::own();
        let (own, mut send_work) = if defer_send {
            match send::plan(self, &dirty) {
                Some((own, work)) => (Some(own), Some(work)),
                None => (None, None),
            }
        } else if send::own() {
            (send::take(self, &dirty), None)
        } else {
            (None, None)
        };
        taking.end();
        if let Some(t) = t_take {
            CARD_SUB_SPLIT[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        if own.is_some() {
            for (shadow, ranges) in &dirty {
                if shadow.is_sparse() && !ranges.is_empty() {
                    flush_async_send();
                    shadow.ensure_sparse_gpu_mapped(&self.queue, &self.device, ranges);
                    let still_unmapped = shadow.unmapped_sparse_in(ranges);
                    if !still_unmapped.is_empty() {
                        crate::shadow::defer_sparse_retry(shadow, still_unmapped);
                    }
                }
            }
        } else {
            for (shadow, ranges) in &mut dirty {
                if shadow.is_sparse() && !ranges.is_empty() {
                    crate::shadow::defer_sparse_retry(shadow, std::mem::take(ranges));
                }
            }
        }
        let t_sync = sub_split.then(std::time::Instant::now);
        let join_sync = sync_join_on() && relay_copy() && !upcheck::on() && own.is_some();
        let mut joined_sync: Option<ID3D12CommandList> = None;
        let phase_slot_idx = work.phase.as_mut().map(|p| {
            let slot = p.next;
            p.next = (p.next + 1) % GPU_PHASE_RING;
            slot
        });
        let mut phase_has_sync = false;
        // Pre-plan `card_check` ranges (pure CPU, ~0.04 ms) BEFORE recording
        // `card_sync`, so under `submit_fast()` we can record `card_sync`,
        // `card_check`, and all per-list `prelude_jobs` simultaneously in ONE
        // parallel `wide_each` wave across completely disjoint D3D12 allocators/lists.
        let reuse = upcheck::reuse_card_recording();
        let mut check_ranges: Vec<CardRange> = Vec::new();
        let mut at = work.taken;
        for (shadow, ranges) in &declared {
            let mut single_buf = [(0usize, 0usize); 1];
            let mut merged_buf: Vec<(usize, usize)> = Vec::new();
            let spans: &[(usize, usize)] = if submit_fast() && ranges.len() == 1 {
                single_buf[0] = ranges[0];
                &single_buf
            } else {
                let mut sorted = ranges.clone();
                sorted.sort_unstable();
                for (from, to) in sorted {
                    match merged_buf.last_mut() {
                        Some(last) if from <= last.1 => last.1 = last.1.max(to),
                        _ => merged_buf.push((from, to)),
                    }
                }
                &merged_buf
            };
            let twin = shadow.card_meta().is_some_and(|(before, _)| before.is_some());
            for &(from, to) in spans {
                let single = [(from, to)];
                let allocated;
                let sub_spans = if shadow.has_owned() && crate::gpu_owned::any_in(from, to) {
                    let unowned = crate::gpu_owned::unowned_subranges(from, to);
                    let total_pieces = shadow.card_span(from, to).map_or(0, |s| u64::from(s.pieces));
                    let unowned_pieces: u64 = unowned
                        .iter()
                        .filter_map(|&(a, b)| shadow.card_span(a, b))
                        .map(|s| u64::from(s.pieces))
                        .sum();
                    if total_pieces > unowned_pieces {
                        crate::gpu_owned::note_skipped_compare(total_pieces - unowned_pieces);
                    }
                    allocated = unowned;
                    &allocated[..]
                } else if reuse {
                    &single[..]
                } else {
                    allocated = single.to_vec();
                    &allocated[..]
                };
                for &(sub_from, sub_to) in sub_spans {
                    let Some(span) = shadow.card_span(sub_from, sub_to) else {
                        continue;
                    };
                    let compared = twin && u64::from(at + span.pieces) * 4 <= work.differs.2;
                    check_ranges.push(CardRange {
                        shadow: shadow.clone(),
                        declared: (sub_from, sub_to),
                        span,
                        at,
                        compared,
                        picked: false,
                    });
                    if compared {
                        at += span.pieces;
                    }
                }
            }
        }
        for (shadow, from, len) in looked {
            let twin = shadow.card_meta().is_some_and(|(before, _)| before.is_some());
            if let Some(span) = shadow.card_span(*from, from + len)
                && twin
                && u64::from(at + span.pieces) * 4 <= work.differs.2
            {
                check_ranges.push(CardRange {
                    shadow: shadow.clone(),
                    declared: (*from, from + len),
                    span,
                    at,
                    compared: true,
                    picked: true,
                });
                at += span.pieces;
            }
        }
        work.taken = at;
        let has_sync = !dirty.is_empty();
        let has_check = check_ranges.iter().any(|r| r.compared);
        // (`VICTORY_CARD_RECORD_SENDER=1`) Whether the sender records this
        // submission's sync and compare lists; if so, what only this thread
        // may read or take for them (the zero flags), now, before the wave.
        let mut staged: Option<StagedCard> = None;
        if card_record_sender_on() && (has_sync || has_check) {
            let admit = sender_admit(&SenderAdmit {
                eligible: sender_ok,
                fast: submit_fast(),
                upcheck: upcheck::on(),
                two_queues: two_queues::on(),
                phase: work.phase.is_some(),
                sparse: dirty.iter().any(|(s, _)| s.is_sparse()) || check_ranges.iter().any(|r| r.shadow.is_sparse()),
                has_sync,
                join_sync,
            });
            note_sender(admit);
            if admit.is_ok() {
                staged = Some(StagedCard::take(self, &dirty, &check_ranges));
            }
        }
        // What is recorded here.
        let rec_sync = has_sync && staged.is_none();
        let rec_check = has_check && staged.is_none();
        let n_send = send_work.as_ref().map_or(0, send::SendWork::jobs);
        let n_preludes = prelude_jobs.len();
        let unique_preludes = !(0..n_preludes).any(|i| (i + 1..n_preludes).any(|j| prelude_jobs[i].1 == prelude_jobs[j].1));
        let parallel_wave = submit_fast()
            && !upcheck::on()
            && unique_preludes
            && (usize::from(rec_sync) + usize::from(rec_check) + n_send + n_preludes) >= 2;
        if parallel_wave {
            let sync_list = rec_sync.then(|| {
                work.sync.pop().or_else(|| self.make_prelude()).unwrap_or_else(|| {
                    fail(format_args!("no host list to bring host copies in the card's memory up to date"))
                })
            });
            let check_list = rec_check.then(|| {
                work.check.pop().or_else(|| self.make_prelude()).unwrap_or_else(|| {
                    fail(format_args!("no host list for the compare of host copies in the card's memory"))
                })
            });
            let pre_taken = std::mem::take(prelude_jobs);
            let pre_slots: Vec<usize> = pre_taken.iter().map(|j| j.0).collect();
            let pre_ptrs: Vec<usize> = pre_taken.iter().map(|j| j.1).collect();
            struct CellBox<T>(std::cell::UnsafeCell<T>);
            // SAFETY: each worker accesses only its own exclusive index/slot,
            // and `wide_each` joins all workers before any result or borrowed
            // state is read or dropped.
            unsafe impl<T> Sync for CellBox<T> {}
            let pre_plans: std::sync::Arc<Vec<CellBox<Option<PreludePlan>>>> = std::sync::Arc::new(
                pre_taken.into_iter().map(|(_, _, p)| CellBox(std::cell::UnsafeCell::new(Some(p)))).collect(),
            );
            let pre_out: std::sync::Arc<Vec<CellBox<Option<ID3D12CommandList>>>> = std::sync::Arc::new(
                (0..n_preludes).map(|_| CellBox(std::cell::UnsafeCell::new(None))).collect(),
            );
            let sync_out: std::sync::Arc<CellBox<Option<windows::core::Result<(ID3D12CommandList, CardZeroSources)>>>> =
                std::sync::Arc::new(CellBox(std::cell::UnsafeCell::new(None)));
            let check_out: std::sync::Arc<CellBox<Option<windows::core::Result<ID3D12CommandList>>>> =
                std::sync::Arc::new(CellBox(std::cell::UnsafeCell::new(None)));

            let sync_job_idx = rec_sync.then_some(0usize);
            let check_job_idx = rec_check.then_some(usize::from(rec_sync));
            let send_base = usize::from(rec_sync) + usize::from(rec_check);
            let pre_base = send_base + n_send;
            let total_jobs = pre_base + n_preludes;

            // Raw pointers to read-only state that outlives `wide_each`.
            let self_ptr = std::ptr::from_ref(self) as usize;
            let work_ptr = std::ptr::from_ref(&*work) as usize;
            let dirty_ptr = std::ptr::from_ref(&dirty) as usize;
            let whole_ptr = std::ptr::from_ref(&whole) as usize;
            let own_ptr = std::ptr::from_ref(&own) as usize;
            let send_work_ptr = send_work.as_ref().map_or(0usize, |sw| std::ptr::from_ref(sw) as usize);
            let ranges_ptr = std::ptr::from_ref(&check_ranges) as usize;
            let sync_list_ptr = sync_list.as_ref().map_or(0usize, |p| std::ptr::from_ref(p) as usize);
            let check_list_ptr = check_list.as_ref().map_or(0usize, |p| std::ptr::from_ref(p) as usize);

            let pre_plans_w = pre_plans.clone();
            let pre_out_w = pre_out.clone();
            let sync_out_w = sync_out.clone();
            let check_out_w = check_out.clone();
            crate::shadow::wide_each(total_jobs, move |job_idx| {
                if Some(job_idx) == sync_job_idx {
                    let t_s = sub_split.then(std::time::Instant::now);
                    // SAFETY: all referenced objects live on the submitting thread stack until `wide_each` returns.
                    let this = unsafe { &*(self_ptr as *const Host) };
                    let work = unsafe { &*(work_ptr as *const CardWork) };
                    let dirty = unsafe { &*(dirty_ptr as *const Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>) };
                    let whole = unsafe { &*(whole_ptr as *const Vec<Arc<crate::shadow::Shadow>>) };
                    let own = unsafe { &*(own_ptr as *const Option<send::Own>) };
                    let pair = unsafe { &*(sync_list_ptr as *const Prelude) };
                    let recorded = unsafe {
                        record_card_sync(
                            this,
                            pair,
                            work.bind(),
                            work.phase.as_ref().zip(phase_slot_idx),
                            dirty,
                            whole,
                            own.as_ref().map(send::Own::sends),
                            join_sync,
                            &LiveSync { host: this, dirty },
                        )
                    };
                    unsafe { *sync_out_w.0.get() = Some(recorded) };
                    if let Some(t) = t_s {
                        CARD_SUB_SPLIT[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                } else if Some(job_idx) == check_job_idx {
                    let t_c = sub_split.then(std::time::Instant::now);
                    // SAFETY: all referenced objects outlive `wide_each`.
                    let work = unsafe { &*(work_ptr as *const CardWork) };
                    let check_ranges = unsafe { &*(ranges_ptr as *const Vec<CardRange>) };
                    let pair = unsafe { &*(check_list_ptr as *const Prelude) };
                    let recorded = unsafe {
                        record_card_check(
                            pair,
                            work.bind(),
                            work.phase.as_ref().zip(phase_slot_idx),
                            check_ranges,
                            flown,
                            |r| (r.shadow.card_meta(), r.shadow.card_hash_size()),
                        )
                    };
                    unsafe { *check_out_w.0.get() = Some(recorded) };
                    if let Some(t) = t_c {
                        CARD_SUB_SPLIT[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                } else if job_idx < pre_base {
                    // SAFETY: `send_work` and `dirty` live on the submitting thread stack until `wide_each` joins.
                    let sw = unsafe { &*(send_work_ptr as *const send::SendWork) };
                    let dirty = unsafe { &*(dirty_ptr as *const Vec<(Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>) };
                    sw.run_job(job_idx - send_base, dirty);
                } else {
                    let pi = job_idx - pre_base;
                    // SAFETY: `pre_ptrs[pi]` is a unique `HostList` in `runs`, alive until after `wide_each` joins.
                    let list = unsafe { &*(pre_ptrs[pi] as *const HostList) };
                    let plan = unsafe { (*pre_plans_w[pi].0.get()).take() };
                    if let Some(plan) = plan {
                        let cmd = list.record_prelude(&plan);
                        unsafe { *pre_out_w[pi].0.get() = cmd };
                    }
                }
            });
            if let Some(sw) = send_work.take() {
                sw.finish();
            }
            for (i, slot) in pre_slots.into_iter().enumerate() {
                // SAFETY: `wide_each` joined all workers.
                lists[slot] = unsafe { (*pre_out[i].0.get()).take() };
            }
            if let Some(sync) = sync_list {
                // SAFETY: `wide_each` joined all workers.
                let res = unsafe { (*sync_out.0.get()).take() }.unwrap();
                match res {
                    Ok((cmd, sources)) => {
                        keep_zeros = sources;
                        if join_sync {
                            joined_sync = Some(cmd);
                        } else {
                            flush_async_send();
                            // SAFETY: live command list submitted under `QUEUE_ORDER`.
                            unsafe { self.queue.ExecuteCommandLists(&[Some(cmd)]) };
                        }
                        phase_has_sync = true;
                    }
                    Err(e) => fail(format_args!("host copies in the card's memory could not be brought up to date ({e})")),
                }
                used.push((false, sync));
            }
            drop(order);
            let (synced, kept_dirty) = card_synced(dirty, staged.is_some());
            let (sends, layout) = card_sends(own, staged.is_some());
            let mut plan = CardPlan {
                frozen: None,
                ranges: check_ranges,
                sync: joined_sync,
                check: None,
                _synced: synced,
                lists: used,
                sent_as,
                looks,
                sends,
                _zeros: keep_zeros,
                phase_slot: phase_slot_idx.map(|s| (s, phase_has_sync, false)),
                #[cfg(feature = "diagnostics")]
                no_store: Default::default(),
            };
            if let Some(check) = check_list {
                // SAFETY: `wide_each` joined all workers.
                match unsafe { (*check_out.0.get()).take() }.unwrap() {
                    Ok(cmd) => {
                        plan.check = Some(cmd);
                        if let Some(ps) = plan.phase_slot.as_mut() {
                            ps.2 = true;
                        }
                    }
                    Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
                }
                plan.lists.push((true, check));
            }
            if let Some(staged) = staged {
                plan.frozen = Some(self.card_freeze(work, &mut plan, staged, kept_dirty, whole, layout, flown, has_sync, has_check));
            }
            work.out += 1;
            return Some(plan);
        }
        if let Some(sw) = send_work.take() {
            sw.run_all(&dirty);
        }
        if rec_sync {
            let Some(sync) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<Option<ID3D12CommandList>> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE);
                    }
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    let mut zeroed: Vec<*mut std::ffi::c_void> = Vec::new();
                    let keep_earlier = keep_card_zero_sources();
                    for (shadow, ranges) in &dirty {
                        if !shadow.card_take_needs_zero() {
                            continue;
                        }
                        let Some((_, card_size)) = shadow.card_meta() else {
                            continue;
                        };
                        let gaps = crate::shadow::outside_ranges(0, card_size as usize, ranges);
                        if gaps.is_empty() {
                            continue;
                        }
                        let max_gap = gaps.iter().map(|&(a, b)| (b - a) as u64).max().unwrap_or(0);
                        if let Some(zeros) = self.texture_zero_source(max_gap) {
                            for &(a, b) in &gaps {
                                list.CopyBufferRegion(&shadow.buffer, a as u64, &zeros, 0, (b - a) as u64);
                            }
                            keep_zeros.remember(zeros, keep_earlier);
                            zeroed.push(shadow.buffer.as_raw());
                        }
                    }
                    if let Some(own) = &own {
                        own.record(self, list, &dirty, |shadow| {
                            looks.as_ref().is_some_and(|l| l.hold(shadow))
                                || zeroed.contains(&shadow.buffer.as_raw())
                        });
                    }
                    for (shadow, ranges) in &dirty {
                        let Some((before, _)) = shadow.card_meta() else {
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
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        let need_read_transition = before.is_some()
                            && ((own.is_none() && (!ranges.is_empty() || was_zeroed))
                                || (own.is_some() && ranges.is_empty() && was_zeroed));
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
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE + 1);
                    }
                    let batch_rehash = submit_fast() && work.batch_compare.is_some();
                    let mut batching: Option<bool> = None;
                    if !batch_rehash {
                        list.SetComputeRootSignature(&work.root);
                        list.SetPipelineState(&work.pso);
                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    }
                    let mut spans = upcheck::RehashSpans::default();
                    for (shadow, ranges) in &dirty {
                        let whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
                        if reuse && ranges.is_empty() && !whole {
                            continue;
                        }
                        let (Some((Some(before), _)), size) = (shadow.card_meta(), shadow.card_hash_size()) else {
                            continue;
                        };
                        let joins = rehash_runs() || own.is_some();
                        let runs = spans.build(reuse, whole, ranges, joins, submit_fast(), |a, b| shadow.card_run(a, b));
                        if runs.is_empty() {
                            continue;
                        }
                        let pieces_sum: u64 = runs.iter().map(|r| u64::from(r.pieces)).sum();
                        CARD_PASSES[1].fetch_add(pieces_sum, Ordering::Relaxed);
                        if batch_rehash {
                            if batching != Some(true) {
                                let (root, pso) = work.batch_compare.as_ref().unwrap();
                                list.SetComputeRootSignature(root);
                                list.SetPipelineState(pso);
                                list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                                batching = Some(true);
                            }
                            list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                            list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                            let mut idx = 0usize;
                            let mut dispatches = 0u64;
                            while idx < runs.len() {
                                let skew = runs[idx].skew;
                                let mut b = compare_batch::Batch::new(size as u32, skew, 0);
                                let mut pushed = 0usize;
                                while idx < runs.len()
                                    && runs[idx].skew == skew
                                    && b.push(runs[idx].first, runs[idx].pieces, 0)
                                {
                                    idx += 1;
                                    pushed += 1;
                                }
                                if pushed > 0 {
                                    let dwords = 4 + 4 * b.words[3];
                                    list.SetComputeRoot32BitConstants(0, dwords, b.words.as_ptr().cast(), 0);
                                    list.Dispatch(b.groups, 1, 1);
                                    dispatches += 1;
                                } else {
                                    // Oversized single run (> 65535 groups): fall back to plain card_pass.
                                    list.SetComputeRootSignature(&work.root);
                                    list.SetPipelineState(&work.pso);
                                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                                    list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                                    list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                                    batching = Some(false);
                                    card_pass(list, &runs[idx], size as u32, 0, 0);
                                    dispatches += 1;
                                    idx += 1;
                                    if idx < runs.len() {
                                        let (root, pso) = work.batch_compare.as_ref().unwrap();
                                        list.SetComputeRootSignature(root);
                                        list.SetPipelineState(pso);
                                        list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                                        list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                                        batching = Some(true);
                                    }
                                }
                            }
                            CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
                        } else {
                            if batch_rehash && batching != Some(false) {
                                list.SetComputeRootSignature(&work.root);
                                list.SetPipelineState(&work.pso);
                                list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                                batching = Some(false);
                            }
                            list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                            list.SetComputeRootUnorderedAccessView(2, before.gpu_address());
                            CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                            for run in runs {
                                card_pass(list, run, size as u32, 0, 0);
                            }
                        }
                    }
                    if join_sync
                        && let Some(own) = &own
                    {
                        own.finish_to_common(list, &dirty, &zeroed);
                    }
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        let base = slot * GPU_PHASE_STRIDE;
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 2);
                        list.ResolveQueryData(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base, 3, &p.readback, u64::from(base) * 8);
                    }
                    list.Close()?;
                    let cmd: ID3D12CommandList = list.cast()?;
                    if join_sync {
                        Ok(Some(cmd))
                    } else {
                        flush_async_send();
                        self.queue.ExecuteCommandLists(&[Some(cmd)]);
                        Ok(None)
                    }
                })()
            };
            match recorded {
                Ok(cmd) => {
                    joined_sync = cmd;
                    phase_has_sync = true;
                }
                Err(e) => fail(format_args!("host copies in the card's memory could not be brought up to date ({e})")),
            }
            used.push((false, sync));
        }
        if let Some(t) = t_sync {
            CARD_SUB_SPLIT[2].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_check = sub_split.then(std::time::Instant::now);
        drop(order);
        let (synced, kept_dirty) = card_synced(dirty, staged.is_some());
        let (sends, layout) = card_sends(own, staged.is_some());
        let mut plan = CardPlan {
            frozen: None,
            ranges: check_ranges,
            sync: joined_sync,
            check: None,
            _synced: synced,
            lists: used,
            sent_as,
            looks,
            sends,
            _zeros: keep_zeros,
            phase_slot: phase_slot_idx.map(|s| (s, phase_has_sync, false)),
            #[cfg(feature = "diagnostics")]
            no_store: Default::default(),
        };
        if rec_check {
            let Some(check) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * GPU_PHASE_STRIDE + 3);
                    }
                    // What the submission's shaders wrote, first.
                    list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    let mut ranges = plan.ranges.iter().filter(|r| r.compared).peekable();
                    let mut batching = None;
                    let mut bindings = upcheck::CheckBindings::default();
                    let always_batch = submit_fast();
                    while let Some(r) = ranges.next() {
                        let copy = Arc::as_ptr(&r.shadow) as usize;
                        let Some((card, before, size)) = bindings.meta(reuse, copy, || {
                            let (Some((Some(before), _)), size) = (r.shadow.card_meta(), r.shadow.card_hash_size()) else {
                                return None;
                            };
                            Some((r.shadow.buffer.GetGPUVirtualAddress(), before.gpu_address(), size as u32))
                        }) else {
                            continue;
                        };
                        let mode = if flown && !r.picked { 2 } else { 1 };
                        let batch = work.batch_compare.as_ref().map(|_| compare_batch::take(r, &mut ranges, size, mode));
                        let use_batch = batch.as_ref().is_some_and(|batch| {
                            if always_batch { batch.words[3] >= 1 } else { batch.words[3] > 1 }
                        });
                        if batching != Some(use_batch) {
                            let (root, pso) = if use_batch { { let (root, pso) = work.batch_compare.as_ref().unwrap(); (root, pso) } } else { (&work.root, &work.pso) };
                            list.SetComputeRootSignature(root);
                            list.SetPipelineState(pso);
                            list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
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
                            let dwords = if always_batch { 4 + 4 * batch.words[3] } else { compare_batch::WORDS as u32 };
                            list.SetComputeRoot32BitConstants(0, dwords, batch.words.as_ptr().cast(), 0);
                            list.Dispatch(batch.groups, 1, 1);
                        } else {
                            card_pass(list, &r.span, size, r.at, mode);
                        }
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    if let (Some(p), Some(slot)) = (&work.phase, phase_slot_idx) {
                        let base = slot * GPU_PHASE_STRIDE + 3;
                        list.EndQuery(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base + 1);
                        list.ResolveQueryData(&p.heap, D3D12_QUERY_TYPE_TIMESTAMP, base, 2, &p.readback, u64::from(base) * 8);
                    }
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => {
                    plan.check = Some(list);
                    if let Some(ps) = plan.phase_slot.as_mut() {
                        ps.2 = true;
                    }
                }
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        if let Some(staged) = staged {
            plan.frozen = Some(self.card_freeze(work, &mut plan, staged, kept_dirty, whole, layout, flown, has_sync, has_check));
        }
        work.out += 1;
        if let Some(t) = t_check {
            CARD_SUB_SPLIT[3].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        Some(plan)
    }

    /// (`VICTORY_CARD_RECORD_SENDER=1`) What the sender records of `plan`:
    /// the pairs are taken from their pools here and held by the plan as
    /// those of a recording here are (`CardPlan::lists`), back only through
    /// `Host::card_done`; the zero sources are held by the plan too.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn card_freeze(
        &self,
        work: &mut CardWork,
        plan: &mut CardPlan,
        staged: StagedCard,
        dirty: Vec<CardDirty>,
        whole: Vec<std::sync::Arc<crate::shadow::Shadow>>,
        layout: Option<send::Layout>,
        flown: bool,
        has_sync: bool,
        has_check: bool,
    ) -> FrozenCard {
        let StagedCard {
            sync: inputs,
            checks,
            check_metas,
        } = staged;
        plan._zeros = inputs.zero_sources();
        let sync = if has_sync {
            let Some(pair) = work.sync.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let Some(sends) = layout else {
                fail(format_args!("host copies in the card's memory: a sync for the sender without memory of its own"));
            };
            plan.lists.push((false, pair.clone()));
            Some(FrozenSync {
                pair,
                dirty,
                whole,
                sends,
                inputs,
            })
        } else {
            None
        };
        let check = if has_check {
            let Some(pair) = work.check.pop().or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            plan.lists.push((true, pair.clone()));
            Some(FrozenCheck {
                pair,
                ranges: checks,
                metas: check_metas,
                flown,
            })
        } else {
            None
        };
        FrozenCard {
            bind: CardBindings::of(work.bind()),
            sync,
            check,
            sync_at: None,
            check_at: None,
        }
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    pub(super) fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > work.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    pub(super) fn card_done(&self, plan: CardPlan) {
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        if let (Some(p), Some((slot, has_sync, has_check))) = (&work.phase, plan.phase_slot) {
            // SAFETY: flight has completed on GPU and `p.readback` is persistently mapped.
            let base = (slot * GPU_PHASE_STRIDE) as usize;
            let stamps = unsafe { std::slice::from_raw_parts((p.data as *const u64).add(base), 5) };
            if has_sync {
                GPU_PHASE_TICKS[0].fetch_add(stamps[1].saturating_sub(stamps[0]), Ordering::Relaxed);
                GPU_PHASE_TICKS[1].fetch_add(stamps[2].saturating_sub(stamps[1]), Ordering::Relaxed);
                GPU_PHASE_TICKS[4].fetch_add(1, Ordering::Relaxed);
            }
            if has_sync && has_check && stamps[3] >= stamps[2] {
                GPU_PHASE_TICKS[2].fetch_add(stamps[3] - stamps[2], Ordering::Relaxed);
                GPU_PHASE_TICKS[5].fetch_add(1, Ordering::Relaxed);
            }
            if has_check {
                GPU_PHASE_TICKS[3].fetch_add(stamps[4].saturating_sub(stamps[3]), Ordering::Relaxed);
                GPU_PHASE_TICKS[6].fetch_add(1, Ordering::Relaxed);
            }
        }
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
        }
    }
}
