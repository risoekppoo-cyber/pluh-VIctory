//! Submitting runs of host lists.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

impl Host {

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent, and what is
    /// to be done once they have run comes back with the submission lock
    /// still held.
    ///
    /// `parts`: the lists of `runs` at which another part begins
    /// ([`joins`]): those go to the queue in calls of their own, one after the
    /// other, as they would have.
    pub(super) fn submit<'a>(&'a self, runs: &[&HostList], parts: &[usize], late: bool) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // Upscalings these lists recorded, in submission order: the next
        // present tags the latest (frame generation).
        for run in runs {
            run.take_coming_if_pending();
            let id = run.take_upscale();
            if id != 0 {
                crate::streamline::submitted(id);
            }
            let id = run.take_hudless();
            if id != 0 {
                crate::streamline::hudless_submitted(id);
            }
        }
        let was_working = working(true);
        submitting(1, runs.len());
        let heaps_on = crate::port_journal::on();
        // The round of the heaps' records asked for when the title submitted
        // these lists, if that is known (`crate::heap_marks`, 0: not).
        let heaps_mark = if late && !heaps_on { crate::heap_marks::needed() } else { 0 };
        let first_heaps = (late && !heaps_on && heaps_mark == 0 && heap_sync_first()).then(crate::descriptor::begin_sync_heaps);
        let ahead = Split::begin();
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        stage.next("submit: steps given to the card");
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        let mut batch = Batch::reused();
        // Overlap `card_steps(runs)` (~1.15 ms) with `copy_spans_and_front` +
        // `watch::ask_once` (~2.80 ms) on `VICTORY_SUBMIT_FAST=1`: `card_steps`
        // only reads `runs` and uses `land::each_under`, never `watch::*` or
        // `shadow::wide*`, so running it on one hot `wide` worker hides its
        // entire wall time behind `ask_once`.
        let overlap_card_steps = late
            && submit_fast()
            && crate::watch::once()
            && refresh_front()
            && !wide_plan()
            && !upcheck::on()
            && card_steps::stage() > 0
            && relay_exact()
            && !line().written.is_empty();
        let _hot = crate::shadow::hot();
        let mut pre_asked = false;
        let mut pre_find_ns = 0u64;
        let mut pre_ask_ns = 0u64;
        let own = if overlap_card_steps {
            // Drain any Class 2 retired buffers before `ask_once` so any
            // materialization writes land before `GetWriteWatch` resets pages.
            crate::gpu_owned::drain_retired_buffers();
            struct SendRuns(*const & 'static HostList, usize);
            // SAFETY: `runs` outlives `wide_join`, `card_steps` only reads
            // `runs` through each list's `Mutex<Deferred>`, and D3D12 COM
            // handles are free-threaded.
            unsafe impl Send for SendRuns {}
            struct SendHost(*const Host);
            // SAFETY: `self` outlives `wide_join` and `card_steps` only uses
            // thread-safe pools and D3D12 device/list methods.
            unsafe impl Send for SendHost {}
            struct SendTaken(Option<card_steps::Taken>);
            // SAFETY: `Taken` owns a newly recorded `HostList` and buffer
            // transferred exclusively back to the submitting thread.
            unsafe impl Send for SendTaken {}
            // SAFETY: lifetime erased only for the duration of `wide_join`.
            let send_runs = SendRuns(runs.as_ptr().cast(), runs.len());
            let send_host = SendHost(self as *const Host);
            let (SendTaken(own), (find_ns, ask_ns)) = crate::shadow::wide_join(
                move || {
                    let send_runs = send_runs;
                    let send_host = send_host;
                    // SAFETY: `self` and `runs` remain alive until `wide_join` returns.
                    let (host, slice): (&Host, &[&HostList]) = unsafe {
                        (&*send_host.0, std::slice::from_raw_parts(send_runs.0.cast(), send_runs.1))
                    };
                    SendTaken(host.card_steps(slice))
                },
                || {
                    let t0 = std::time::Instant::now();
                    batch.copy_spans_and_front(runs, parts);
                    let Batch { spans, ranges, .. } = &mut batch;
                    ranges.clear();
                    ranges.extend(spans.iter().filter(|s| s.1 < s.2 && s.0.asked_ahead()).map(|s| (s.1, s.2)));
                    let find_ns = t0.elapsed().as_nanos() as u64;
                    let t1 = std::time::Instant::now();
                    crate::watch::ask_once(&batch.ranges);
                    let ask_ns = t1.elapsed().as_nanos() as u64;
                    (find_ns, ask_ns)
                },
            );
            pre_asked = true;
            pre_find_ns = find_ns;
            pre_ask_ns = ask_ns;
            let now = std::time::Instant::now();
            let total = (now - ahead.0.replace(now)).as_nanos() as u64;
            // Credit only the residual wait beyond `find_ns + ask_ns` to
            // `SPLIT[12]` so `SPLIT[0]` + `SPLIT[12]` never double-count.
            SPLIT[12].fetch_add(total.saturating_sub(find_ns.saturating_add(ask_ns)), Ordering::Relaxed);
            own
        } else {
            let own = if late { self.card_steps(runs) } else { None };
            ahead.part(12);
            own
        };
        stage.next("submit: waiting for flights it reads from");
        let mut waited_for_flights = false;
        // The card took steps, and a copy at its place needs flights' bytes all the same: only
        // until those flights have landed (`VICTORY_PLACED_WAIT=1`).
        if let Some(taken) = &own
            && !taken.placed_wait().is_empty()
        {
            card_steps::wait_for_placed(taken.placed_wait());
            waited_for_flights = true;
        }
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if own.is_none()
            && let Some(why) = late_blocked(runs)
        {
            waited_for_flights = true;
            if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(&line.written, runs, false).is_none() && !card_steps::copied_read(&card_steps::copies(line), runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
        }
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted.
        // Renderer port #7 (`crate::port_journal`) when enabled, else `crate::heap_marks` / `heap_sync_first`.
        let heaps_synced = if heaps_on {
            match crate::port_journal::needed() {
                0 => crate::descriptor::begin_sync_heaps(),
                mark => crate::descriptor::begin_sync_heaps_after(mark),
            }
        } else {
            match first_heaps {
                Some(first) if !waited_for_flights => {
                    HEAP_SYNC_FIRST[0].fetch_add(1, Ordering::Relaxed);
                    first
                }
                first => {
                    if let Some(first) = first {
                        HEAP_SYNC_FIRST[1].fetch_add(1, Ordering::Relaxed);
                        std::mem::forget(first);
                    }
                    if heaps_mark != 0 && !waited_for_flights {
                        crate::descriptor::begin_sync_heaps_after(heaps_mark)
                    } else {
                        crate::descriptor::begin_sync_heaps()
                    }
                }
            }
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        let parts: Vec<usize> = parts.iter().map(|&n| n + usize::from(own.is_some())).collect();
        // The plan for two queues: the textures' states before the preludes move them.
        let probe = two_queues::on().then(|| two_queues::probe(runs));
        stage.next("submit: the sweep");
        // Batch-demote any Class 2 buffer that tripped its VEH circuit-breaker
        // on one FastCopy submit before the next submission reads/refreshes it.
        if !pre_asked {
            crate::gpu_owned::drain_retired_buffers();
        }
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + 1500 {
            // `sweep()` only trims completed/idle pools and retires idle
            // resources through `retire()`, so it does not need a full-GPU
            // pipeline drain unless diagnostic `upcheck::at_rest` is enabled.
            if upcheck::on() {
                self.settle(&mut submitted, WHY_SYNC);
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let behind = late && flying();
        stage.next("submit: gathering what to ask about");
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut lists: Vec<Option<ID3D12CommandList>> = Vec::with_capacity(2 * runs.len());
        // Where each run's lists start in `lists`.
        let mut firsts = Vec::with_capacity(runs.len());
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // One write-watch asking for everything the submission refreshes
        // (`VICTORY_ASK_ONCE`): per copy, the span of its refreshed ranges.
        if crate::watch::once() {
            if pre_asked {
                SPLIT[8].fetch_add(pre_find_ns, Ordering::Relaxed);
                SPLIT[0].fetch_add(pre_find_ns.saturating_add(pre_ask_ns), Ordering::Relaxed);
                if waited_for_flights {
                    // Flights landed while waiting, copying shader writes into
                    // title memory; re-run `ask_once` over the current ranges.
                    // (The card's list is among them only with `VICTORY_PLACED_WAIT=1`.)
                    if let Some(own) = &own {
                        let mut extra = Vec::new();
                        batch.merge_own_list(own.list(), &mut extra);
                        batch.ranges.extend_from_slice(&extra);
                    }
                    crate::watch::ask_once(&batch.ranges);
                    split.part(0);
                } else {
                    if let Some(own) = &own {
                        let mut extra = Vec::new();
                        batch.merge_own_list(own.list(), &mut extra);
                        if !extra.is_empty() {
                            batch.ranges.extend_from_slice(&extra);
                            crate::watch::ask_once_more(&extra);
                        }
                    }
                    split.part(0);
                }
            } else {
                if submit_fast() && refresh_front() && !wide_plan() {
                    batch.copy_spans_and_front(runs, &parts);
                } else {
                    batch.copy_spans(runs);
                }
                let Batch { spans, ranges, .. } = &mut batch;
                ranges.clear();
                ranges.extend(spans.iter().filter(|s| s.1 < s.2 && s.0.asked_ahead()).map(|s| (s.1, s.2)));
                SPLIT[8].fetch_add(split.so_far(), Ordering::Relaxed);
                stage.next("submit: asking the write watch");
                crate::watch::ask_once(&batch.ranges);
                split.part(0);
            }
            stage.next("submit: title bytes under flights' writes");
            // Behind flights: the title wrote memory that a flight's shaders
            // may write too, and this submission refreshes it. The flights
            // are settled, and the asking made again: the copy-back wrote
            // title memory, which other copies of it must see.
            if upcheck::on() {
                upcheck::order(runs);
                if behind {
                    upcheck::reads(runs);
                }
            }
            let stale = if behind { batch.stale_under_flights() } else { Vec::new() };
            if !stale.is_empty() {
                let settling = std::time::Instant::now();
                self.settle_stale(&mut submitted, runs, stale, &batch.ranges);
                settled += settling.elapsed();
            }
        } else if behind && !stale_under_flights(runs).is_empty() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_STALE);
            settled += settling.elapsed();
        }
        split.part(1);
        // What flights in the air may write, and whether one is.
        let (air, in_air) = {
            let line = line();
            (line.written.clone(), line.line.iter().any(|l| matches!(l, Late::Run(_))))
        };
        if in_air && (cfg!(feature = "diagnostics") || !submit_fast()) {
            let t_kept = submit_split_on().then(std::time::Instant::now);
            count_kept_under_flights(runs, &air, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
            if let Some(t) = t_kept {
                STEPS_SPLIT[0].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        stage.next("submit: refreshes ahead of writes");
        if refresh_front() {
            batch.refresh_front(runs, &parts);
        } else if ahead_of_writes() {
            batch.refresh_ahead(runs, |list, i| own.as_ref().is_some_and(|own| own.takes(list, i)));
        }
        stage.next("submit: the lists' steps");
        let sub_split = submit_split_on();
        let fast = submit_fast();
        let mut prelude_ns = 0u64;
        let mut prelude_jobs: Vec<(usize, usize, PreludePlan)> = Vec::new();
        for list in runs {
            list.run_deferred(&mut batch, &air, |i| own.as_ref().is_some_and(|own| own.takes(list, i)));
            let t_pre = sub_split.then(std::time::Instant::now);
            firsts.push(lists.len());
            // (None unless `VICTORY_PRELUDE_UPLOADS=1`.)
            let uploads = list.prelude_uploads(&mut batch);
            if fast {
                if let Some(plan) = list.prelude_plan(uploads) {
                    let slot = lists.len();
                    lists.push(None);
                    prelude_jobs.push((slot, std::ptr::from_ref(*list) as usize, plan));
                }
            } else if let Some(prelude) = list.prelude(&uploads) {
                lists.push(Some(prelude));
            }
            lists.push(list.list.cast().ok());
            if let Some(t) = t_pre {
                prelude_ns += t.elapsed().as_nanos() as u64;
            }
        }
        if sub_split && prelude_ns > 0 {
            STEPS_SPLIT[4].fetch_add(prelude_ns, Ordering::Relaxed);
        }
        batch.fill();
        let t_post = sub_split.then(std::time::Instant::now);
        batch.need(join::Need::End);
        stage.next("submit: the last refreshes");
        // The snapshots of the ranges shaders may write, if they were left
        // for now (`crate::shadow::wide_back`): the refreshes are done, the
        // lists have not gone to the card.
        let snapshots = || {
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
            snapshots.elapsed().as_nanos() as u64
        };
        let heaps_after_writes = if join::late() {
            batch.finish_late(
                || {
                    split.part(2);
                    stage.next("submit: snapshots");
                    snapshots();
                },
                crate::watch::ask_once_end,
            );
            batch.note_room();
            batch.heap_writes.finish(heaps_on)
        } else {
            batch.last_flush();
            batch.note_room();
            crate::watch::ask_once_end();
            let heaps_after = batch.heap_writes.finish(heaps_on);
            if let Some(t) = t_post {
                STEPS_SPLIT[5].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            split.part(2);
            stage.next("submit: snapshots");
            let took = snapshots();
            batch.snapshots_took(took);
            heaps_after
        };
        split.part(3);
        stage.next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let picked = crate::picked::declare(runs);
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
        }
        let declared = if submit_fast() {
            std::mem::take(&mut batch.declared)
        } else {
            declared_writes(runs)
        };
        // Sent ahead through the sender: the predicate of the enqueue below.
        let sender_ok = late && async_send_on() && !cfg!(feature = "diagnostics");
        let card = self.card_before(&declared, &picked, flown, &mut prelude_jobs, &mut lists, sender_ok);
        if !prelude_jobs.is_empty() {
            let t_pre = sub_split.then(std::time::Instant::now);
            let n_jobs = prelude_jobs.len();
            let unique_lists = n_jobs >= 4
                && !(0..n_jobs).any(|i| (i + 1..n_jobs).any(|j| prelude_jobs[i].1 == prelude_jobs[j].1));
            if unique_lists {
                struct JobSlot(std::cell::UnsafeCell<Option<PreludePlan>>);
                unsafe impl Sync for JobSlot {}
                struct OutSlot(std::cell::UnsafeCell<Option<ID3D12CommandList>>);
                unsafe impl Sync for OutSlot {}
                let list_ptrs: Vec<usize> = prelude_jobs.iter().map(|j| j.1).collect();
                let list_slots: Vec<usize> = prelude_jobs.iter().map(|j| j.0).collect();
                let plans: std::sync::Arc<Vec<JobSlot>> = std::sync::Arc::new(
                    prelude_jobs
                        .into_iter()
                        .map(|(_, _, p)| JobSlot(std::cell::UnsafeCell::new(Some(p))))
                        .collect(),
                );
                let out: std::sync::Arc<Vec<OutSlot>> = std::sync::Arc::new(
                    (0..n_jobs)
                        .map(|_| OutSlot(std::cell::UnsafeCell::new(None)))
                        .collect(),
                );
                let plans_w = plans.clone();
                let out_w = out.clone();
                crate::shadow::wide_each(n_jobs, move |i| {
                    let list = unsafe { &*(list_ptrs[i] as *const HostList) };
                    let plan = unsafe { (*plans_w[i].0.get()).take() };
                    if let Some(plan) = plan {
                        let cmd = list.record_prelude(&plan);
                        unsafe { *out_w[i].0.get() = cmd };
                    }
                });
                for (i, slot) in list_slots.into_iter().enumerate() {
                    lists[slot] = unsafe { (*out[i].0.get()).take() };
                }
            } else {
                for (slot, list_ptr, plan) in prelude_jobs {
                    let list = unsafe { &*(list_ptr as *const HostList) };
                    lists[slot] = list.record_prelude(&plan);
                }
            }
            if let Some(t) = t_pre {
                STEPS_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        #[cfg(feature = "diagnostics")]
        let card = no_store::predicted(card, runs, &picked);
        if let Some(probe) = probe {
            let finished = FINISHED.load(Ordering::Acquire);
            two_queues::place(probe, this_submission, card.is_some(), own.is_some(), runs.len(), finished);
        }
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        // (`VICTORY_SYNC_JOIN=1`) Prepend `card_sync` to the submission's batch
        // so it runs strictly before `card_steps` and title lists without a
        // separate `ExecuteCommandLists` submission boundary.
        // (`VICTORY_CARD_RECORD_SENDER=1`) Lists the sender records: their
        // slots are reserved here, where the recorded ones would go, empty.
        let mut card = card;
        let mut frozen = card.as_mut().and_then(|c| c.frozen.take());
        let sync_slot = card.as_ref().and_then(|c| c.sync.clone()).map(Some).or_else(|| {
            frozen.as_ref().is_some_and(|f| f.sync.is_some()).then_some(None)
        });
        // A title list can leave a buffer promoted to COPY_DEST. Buffers
        // decay to COMMON between ExecuteCommandLists calls, so submit
        // the compare separately before signalling this submission's fence
        // (D3D12 Error 538 fix; cc34409). Keep it in `lists`
        // so diagnostic end markers still follow it.
        let check_slot = card.as_ref().and_then(|c| c.check.clone()).map(Some).or_else(|| {
            frozen.as_ref().is_some_and(|f| f.check.is_some()).then_some(None)
        });
        let (sync_at, compare_at) = place_card_lists(&mut lists, &mut firsts, sync_slot, check_slot);
        if let Some(frozen) = frozen.as_mut() {
            if frozen.sync.is_some() {
                frozen.sync_at = sync_at;
            }
            if frozen.check.is_some() {
                frozen.check_at = compare_at;
            }
        }
        // Not going through the sender after all: recorded here, now, before
        // anything can move the slots.
        if !sender_ok
            && let Some(frozen) = frozen.take()
            && let Err(e) = frozen.record_into(self, &mut lists)
        {
            fail(format_args!("{e}"));
        }
        split.part(4);
        stage.next("submit: waiting for the heaps' records");
        let heaps_began = std::time::Instant::now();
        drop(heaps_synced);
        drop(heaps_after_writes);
        let heaps_wait_ns = heaps_began.elapsed().as_nanos() as u64;
        crate::port_journal::heaps_waited(heaps_wait_ns, heaps_on);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_wait_ns);
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        split.part(15);
        let prepared = std::time::Instant::now();
        stage.next("submit: sending");
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        let compare_at = if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
            compare_at.map(|at| at + 1)
        } else {
            compare_at
        };
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            let compare_at = if let Some([front, behind]) = self.span_lists_for_target(*submitted) {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
                compare_at.map(|at| at + 1)
            } else {
                compare_at
            };
            let ecl_join = ecl_join_on();
            let cuts: Vec<usize> = if ecl_join {
                Vec::new()
            } else {
                parts.iter().filter_map(|&n| firsts.get(n).copied()).collect()
            };
            let async_send = async_send_on() && !cfg!(feature = "diagnostics");
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                texture_back_ranges.extend(list.deferred().readback_ranges());
            }
            let writes: Vec<(usize, crate::queue::Written, usize)> =
                runs.iter().flat_map(|l| l.deferred().writes.clone()).collect();
            if async_send {
                let gpu_owned = crate::gpu_owned::enabled().then(|| {
                    let bop_pins: Vec<(usize, usize)> = writes.iter().map(|&(at, _, bytes)| (at, bytes)).collect();
                    (bop_pins, air, back.clone())
                });
                enqueue_async_send(AsyncSendJob {
                    lists,
                    cuts,
                    compare_at,
                    ecl_join,
                    target: *submitted,
                    gpu_owned,
                    card: frozen.take(),
                });
                if crate::ambient::surfaces::on() {
                    for run in runs {
                        run.submit_light_stamps(&self.fence, *submitted);
                    }
                }
                split.part(5);
            } else {
                let (lists_slice, compare) = lists.split_at(compare_at.unwrap_or(lists.len()));
                // SAFETY: closed lists; the fence is ours.
                let signalled = unsafe {
                    if ecl_join {
                        self.queue.ExecuteCommandLists(&lists);
                    } else {
                        let mut from = 0;
                        for to in cuts.into_iter().chain([lists_slice.len()]) {
                            self.queue.ExecuteCommandLists(&lists_slice[from..to]);
                            from = to;
                        }
                        if !compare.is_empty() {
                            self.queue.ExecuteCommandLists(compare);
                        }
                    }
                    let sig = self.queue.Signal(&self.fence, *submitted);
                    if sig.is_ok() {
                        SUBMITTED_FENCE.fetch_max(*submitted, Ordering::Release);
                    }
                    sig
                };
                awake::sent(&self.device);
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent_on(
                    sending,
                    *submitted,
                    stamp,
                    two_queues::title_kind() == Some(two_queues::COMPUTE),
                );
                self.card_sent();
                stage.next("submit: noting what is in the air");
                if let Err(e) = signalled {
                    fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
                } else if crate::ambient::surfaces::on() {
                    for run in runs {
                        run.submit_light_stamps(&self.fence, *submitted);
                    }
                }
                split.part(5);
                // Promote eligible 64 KiB GPU-written pieces to Class 2 ONLY AFTER
                // `ExecuteCommandLists` + `Signal` + `SUBMITTED_FENCE` have completed,
                // excluding any range still in `air` (waiting for `relay` to land) or
                // targeted by bottom-of-pipe writes so `relay`/`land` never hit PAGE_NOACCESS.
                if crate::gpu_owned::enabled() {
                    let split = submit_split_on();
                    let t_pin = split.then(std::time::Instant::now);
                    for &(at, _, bytes) in &writes {
                        crate::gpu_owned::pin_class4_range(at, bytes, "submit_bop_write");
                    }
                    if let Some(t) = t_pin {
                        CARD_SUB_SPLIT[11].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    let t_prom = split.then(std::time::Instant::now);
                    for (shadow, ranges) in &back {
                        if !shadow.carded() || shadow.is_window() {
                            continue;
                        }
                        for &(from, to) in ranges {
                            if !touches(&air, from, to) {
                                crate::gpu_owned::promote_declared(shadow, from, to);
                            }
                        }
                    }
                    if let Some(t) = t_prom {
                        CARD_SUB_SPLIT[7].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                }
            }
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                card,
                back,
                own,
                texture_back_ranges,
                writes,
            };
            batch.give_back();
            working(was_working);
            return Some((submitted, sent));
        }
        let (lists, compare) = lists.split_at(compare_at.unwrap_or(lists.len()));
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if timing() {
            firsts
                .iter()
                .enumerate()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                // Include any leading timeline marker in the first timed group.
                .map(|((i, &a), &b)| &lists[if i == 0 { 0 } else { a }..b])
                .collect()
        } else {
            vec![lists]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [lists];
        submitting(2, runs.len());
        flush_async_send();
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                self.queue.ExecuteCommandLists(group);
                if i + 1 == groups.len() && !compare.is_empty() {
                    self.queue.ExecuteCommandLists(compare);
                }
                self.card_sent();
                let waited = self
                    .queue
                    .Signal(&self.fence, *submitted)
                    .and_then(|()| self.fence.SetEventOnCompletion(*submitted, self.event));
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent_on(
                    sending,
                    *submitted,
                    stamp,
                    two_queues::title_kind() == Some(two_queues::COMPUTE),
                );
                match waited {
                    Ok(()) => {
                        working(false);
                        #[cfg(feature = "diagnostics")]
                        let _card = crate::timeline::card_wait(Some(*submitted));
                        WaitForSingleObject(self.event, INFINITE);
                        stood(started);
                        working(true);
                    }
                    Err(e) => tracing::warn!(error = %e, "host submission not waited for"),
                }
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        if crate::ambient::surfaces::on() {
            for run in runs {
                run.submit_light_stamps(&self.fence, *submitted);
            }
        }
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        stage.next("submit: copying back");
        // What shaders wrote goes back before the bottom-of-pipe writes,
        // which tell the title the GPU is done; each range once per
        // submission, however many dispatches declared it (the world's
        // passes declare the same big ranges dozens of times).
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes, no value written when it is done. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() && runs.iter().all(|l| l.deferred().writes.is_empty()) {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        batch.give_back();
        working(was_working);
        None
    }
}
