//! What a [`Batch`] does.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

impl Batch {
    /// This thread's last one, emptied ([`SPARE_REFRESH_BATCH`]), or a new sized one.
    pub(super) fn reused() -> Batch {
        SPARE_REFRESH_BATCH.take().unwrap_or_else(Self::sized)
    }

    /// Emptied (the room kept) for the thread's next submission.
    pub(super) fn give_back(mut self) {
        self.heap_writes = Default::default();
        self.refreshes.clear();
        self.index.clear();
        self.textures.clear();
        self.texture_spans.clear();
        self.declared.clear();
        self.declared_places.clear();
        self.declared_seen.clear();
        self.due.clear();
        self.placed.clear();
        self.fills.clear();
        self.ahead.clear();
        self.last_ahead = (0, 0, 0);
        self.ahead_cache = [(0, 0, 0); 32];
        self.front = false;
        self.spans.clear();
        self.spans_at.clear();
        self.front_spans_buf.clear();
        self.front_due.clear();
        self.front_ready = false;
        self.ranges.clear();
        self.touches.clear();
        self.join.reset();
        SPARE_REFRESH_BATCH.set(Some(self));
    }

    /// A batch with room for what the last one held (`VICTORY_BATCH_ROOM=0`:
    /// empty, as before).
    pub(super) fn sized() -> Batch {
        if !crate::toggled!("VICTORY_BATCH_ROOM") {
            return Batch::default();
        }
        let [index, ahead] = [0, 1].map(|i| BATCH_ROOM[i].load(Ordering::Relaxed));
        Batch {
            index: ByCopy::with_capacity_and_hasher(index, Default::default()),
            ahead: ByCopy::with_capacity_and_hasher(ahead, Default::default()),
            ..Batch::default()
        }
    }

    /// What this batch grew to, for the next ([`Batch::sized`]).
    pub(super) fn note_room(&self) {
        BATCH_ROOM[0].store(self.index.capacity(), Ordering::Relaxed);
        BATCH_ROOM[1].store(self.ahead.capacity(), Ordering::Relaxed);
    }

    /// Per copy that `runs` refresh, the span of all its refreshes, into
    /// [`Batch::spans`].
    pub(super) fn copy_spans(&mut self, runs: &[&HostList]) {
        self.spans.clear();
        self.spans_at.clear();
        self.front_spans_buf.clear();
        self.front_due.clear();
        self.front_ready = false;
        let mut last = (0, 0);
        for list in runs {
            for step in &list.deferred().copies {
                let Step::Refresh(shadow, address, len) = step else {
                    continue;
                };
                let (from, to) = (*address, *address + *len);
                let key = std::sync::Arc::as_ptr(shadow) as usize;
                let at = if last.0 == key && key != 0 {
                    last.1
                } else {
                    match self.spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                        std::collections::hash_map::Entry::Vacant(place) => {
                            place.insert(self.spans.len());
                            self.spans.push((shadow.clone(), from, to));
                            self.spans.len() - 1
                        }
                    }
                };
                last = (key, at);
                let span = &mut self.spans[at];
                (span.1, span.2) = (span.1.min(from), span.2.max(to));
            }
        }
    }

    /// Single-pass gather of both [`Batch::copy_spans`] and [`Batch::refresh_front`]
    /// (`VICTORY_SUBMIT_FAST=1`), eliminating the second walk over all deferred steps,
    /// the temporary `touches` Vec, and the second `ByCopy` hash table in `front_spans`.
    pub(super) fn copy_spans_and_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        self.spans.clear();
        self.spans_at.clear();
        self.front_spans_buf.clear();
        self.front_due.clear();
        self.front_ready = true;
        let do_textures = wide_textures();
        let mut part = 1u32;
        let mut last = (0usize, 0usize);
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                part += 1;
            }
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, address, len) => {
                        let (from, to) = (*address, *address + *len);
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let at = if last.0 == key && key != 0 {
                            last.1
                        } else {
                            match self.spans_at.entry(key) {
                                std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                                std::collections::hash_map::Entry::Vacant(place) => {
                                    let idx = self.spans.len();
                                    place.insert(idx);
                                    self.spans.push((shadow.clone(), usize::MAX, 0));
                                    self.front_spans_buf.push((usize::MAX, 0, 0));
                                    idx
                                }
                            }
                        };
                        last = (key, at);
                        let span = &mut self.spans[at];
                        (span.1, span.2) = (span.1.min(from), span.2.max(to));
                        let f = &mut self.front_spans_buf[at];
                        if f.2 != part {
                            (f.0, f.1) = (f.0.min(from), f.1.max(to));
                        }
                    }
                    Step::GpuWrite(shadow, ..) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        let at = if last.0 == key && key != 0 {
                            last.1
                        } else {
                            match self.spans_at.entry(key) {
                                std::collections::hash_map::Entry::Occupied(at) => *at.get(),
                                std::collections::hash_map::Entry::Vacant(place) => {
                                    let idx = self.spans.len();
                                    place.insert(idx);
                                    self.spans.push((shadow.clone(), usize::MAX, 0));
                                    self.front_spans_buf.push((usize::MAX, 0, 0));
                                    idx
                                }
                            }
                        };
                        last = (key, at);
                        self.front_spans_buf[at].2 = part;
                    }
                    Step::Texture(staging) if do_textures => {
                        if self.texture_due_staging(staging) {
                            self.front_due.push(staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Merges the deferred steps of `card_steps`'s prepended `own` list into
    /// `self` after `copy_spans_and_front` + `ask_once` already ran in parallel
    /// on `runs`. Any `Step::Refresh` extending beyond already-asked spans is
    /// pushed to `extra_ranges` for [`crate::watch::ask_once_more`].
    pub(super) fn merge_own_list(&mut self, own: &HostList, extra_ranges: &mut Vec<(usize, usize)>) {
        let mut has_gpu_write = false;
        for step in &own.deferred().copies {
            match step {
                Step::Refresh(shadow, address, len) => {
                    let (from, to) = (*address, *address + *len);
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    match self.spans_at.entry(key) {
                        std::collections::hash_map::Entry::Occupied(at) => {
                            let idx = *at.get();
                            let span = &mut self.spans[idx];
                            if from < span.1 || to > span.2 {
                                if shadow.asked_ahead() {
                                    extra_ranges.push((from, to));
                                }
                                (span.1, span.2) = (span.1.min(from), span.2.max(to));
                            }
                            // `own` runs before all of `runs`, so its refresh
                            // precedes any `Step::GpuWrite` in `runs`.
                            let f = &mut self.front_spans_buf[idx];
                            (f.0, f.1) = (f.0.min(from), f.1.max(to));
                        }
                        std::collections::hash_map::Entry::Vacant(place) => {
                            let idx = self.spans.len();
                            place.insert(idx);
                            self.spans.push((shadow.clone(), from, to));
                            self.front_spans_buf.push((from, to, 0));
                            if shadow.asked_ahead() {
                                extra_ranges.push((from, to));
                            }
                        }
                    }
                }
                Step::GpuWrite(..) => {
                    has_gpu_write = true;
                }
                _ => {}
            }
        }
        if has_gpu_write {
            // `own` writes to a shadow in part 1 before `runs[0]`; fall back to
            // full `refresh_front` planning (rare: 0.00 buffer copies/frame).
            self.front_ready = false;
            self.front_due.clear();
            self.textures.clear();
            self.texture_spans.clear();
        }
    }

    /// [`stale_under_flights`] of the submission's refreshes, from
    /// [`Batch::copy_spans`].
    pub(super) fn stale_under_flights(&self) -> Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> {
        stale_of(self.spans.iter().filter(|s| s.1 < s.2 && s.0.writes_pending()).cloned().collect())
    }

    pub(super) fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if self.last_ahead.0 == key && self.last_ahead.1 <= address && end <= self.last_ahead.2 {
            return;
        }
        let slot = ((key >> 6) ^ (key >> 12)) & 31;
        let cached = self.ahead_cache[slot];
        if cached.0 == key && cached.1 <= address && end <= cached.2 {
            self.last_ahead = cached;
            return;
        }
        if let Some(&(from, to)) = self.ahead.get(&key) {
            self.last_ahead = (key, from, to);
            self.ahead_cache[slot] = (key, from, to);
            if from <= address && end <= to {
                return;
            }
        }
        match self.index.get(&key) {
            Some(&at) => {
                let r = &mut self.refreshes[at];
                (r.1, r.2) = (r.1.min(address), r.2.max(end));
            }
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push((shadow.clone(), address, end));
            }
        }
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    pub(super) fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        self.need_copy(shadow);
        // From here on it is refreshed around what the shaders write. (What
        // is in front of all the steps was, up to here.)
        if !self.front {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            self.ahead.remove(&key);
            if self.last_ahead.0 == key {
                self.last_ahead = (0, 0, 0);
            }
            let slot = ((key >> 6) ^ (key >> 12)) & 31;
            if self.ahead_cache[slot].0 == key {
                self.ahead_cache[slot] = (0, 0, 0);
            }
        }
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let (shadow, from, to) = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
        }
        let started = std::time::Instant::now();
        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
            Self::update(&shadow, from, to);
        }
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
        SPLIT[10].fetch_add(1, Ordering::Relaxed);
    }

    /// Brings `[from, to)` of a copy up to date, timed when fine timers are on.
    pub(super) fn update(shadow: &crate::shadow::Shadow, from: usize, to: usize) {
        Self::update_us(shadow, from, to);
    }

    /// [`Batch::update`], with the microseconds it added to `PREPARING[0]`.
    pub(super) fn update_us(shadow: &crate::shadow::Shadow, from: usize, to: usize) -> u64 {
        let started = fine_timers().then(std::time::Instant::now);
        let _one = crate::timeline::span("a copy's refresh");
        let copied = shadow.update(from, to - from);
        let us = if let Some(started) = started {
            let us = started.elapsed().as_micros() as u64;
            #[cfg(feature = "diagnostics")]
            crate::copystat::range(from, to - from, us, 0);
            PREPARING[0].fetch_add(us, Ordering::Relaxed);
            us
        } else {
            0
        };
        PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        us
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    #[cfg(test)]
    pub(super) fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// [`Batch::texture_due`] for [`crate::texture::Staging`], recording its
    /// title-memory span so surgical `title_written_range` only invalidates
    /// overlapping textures.
    pub(super) fn texture_due_staging(&mut self, staging: &std::sync::Arc<crate::texture::Staging>) -> bool {
        let key = std::sync::Arc::as_ptr(staging) as usize;
        let added = self.textures.insert(key);
        if added {
            let (at, len) = staging.memory();
            self.texture_spans.insert(key, (at, at.saturating_add(len)));
        }
        added
    }

    /// Records a `Step::GpuWrite` into `self.declared` with the same deduplication
    /// as `declared_writes(runs)`, reusing the batch's hash tables. Returns `true`
    /// if `(shadow, address, len)` had not been seen yet in this submission.
    pub(super) fn note_declared(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if !self.declared_seen.insert((key, address, len)) {
            return false;
        }
        let i = *self.declared_places.entry(key).or_insert_with(|| {
            self.declared.push((shadow.clone(), Vec::new()));
            self.declared.len() - 1
        });
        self.declared[i].1.push((address, address + len));
        true
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    pub(super) fn title_written(&mut self) {
        self.flush();
        self.ahead.clear();
        self.last_ahead = (0, 0, 0);
        self.ahead_cache = [(0, 0, 0); 32];
        self.textures.clear();
        self.texture_spans.clear();
    }

    /// Surgical invalidation for a title-memory write to `[dst, dst + len)`
    /// (`VICTORY_SUBMIT_FAST=1`): only flushes/invalidates entries overlapping
    /// `[dst, dst + len)` when that range has no aliased views, avoiding full
    /// `self.ahead` clears and redundant multi-threaded flushes.
    pub(super) fn title_written_range(&mut self, dst: usize, len: usize) {
        if !submit_fast() {
            self.title_written();
            return;
        }
        self.title_written_range_inner(dst, len);
    }

    pub(super) fn title_written_range_inner(&mut self, dst: usize, len: usize) {
        if len == 0 {
            return;
        }
        if crate::watch::has_alias(dst, len) {
            self.title_written();
            return;
        }
        let end = dst.saturating_add(len);
        self.join_front();
        if self.due.iter().any(|s| {
            let (a, n) = s.memory();
            n == 0 || (a < end && a.saturating_add(n) > dst)
        }) {
            self.refresh_textures();
        }
        if !self.refreshes.is_empty() {
            let mut overlapping = Vec::new();
            for (shadow, from, to) in &self.refreshes {
                if *from < end && *to > dst {
                    overlapping.push(std::sync::Arc::as_ptr(shadow) as usize);
                }
            }
            if !overlapping.is_empty() {
                let began = std::time::Instant::now();
                for key in overlapping {
                    if let Some(at) = self.index.remove(&key) {
                        let (shadow, from, to) = self.refreshes.swap_remove(at);
                        if let Some(moved) = self.refreshes.get(at) {
                            self.index.insert(std::sync::Arc::as_ptr(&moved.0) as usize, at);
                        }
                        if !(crate::watch::light() && shadow.nothing_new(from, to - from)) {
                            Self::update(&shadow, from, to);
                        }
                    }
                }
                SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        }
        self.ahead.retain(|_, &mut (from, to)| !(from < end && to > dst));
        if self.last_ahead.0 != 0 && self.last_ahead.1 < end && self.last_ahead.2 > dst {
            self.last_ahead = (0, 0, 0);
        }
        for entry in &mut self.ahead_cache {
            if entry.0 != 0 && entry.1 < end && entry.2 > dst {
                *entry = (0, 0, 0);
            }
        }
        if !self.texture_spans.is_empty() {
            let textures = &mut self.textures;
            self.texture_spans.retain(|&key, &mut (a, b)| {
                let hit = a == b || (a < end && b > dst);
                if hit {
                    textures.remove(&key);
                }
                !hit
            });
        }
    }

    /// Join each list's summary in submission order. Texture scheduling
    /// and the retained spans still belong to this submission.
    pub(super) fn joined_front<F: std::borrow::Borrow<ListFront>>(
        &mut self,
        fronts: &[F],
        parts: &[usize],
        reuse_spans: bool,
        due: &mut Vec<std::sync::Arc<crate::texture::Staging>>,
    ) -> Vec<fast::Span> {
        for staging in fronts.iter().flat_map(|front| &front.borrow().textures) {
            if self.texture_due_staging(staging) {
                due.push(staging.clone());
            }
        }
        if !reuse_spans {
            return join_fronts(fronts, parts);
        }
        join_keys(fronts.iter().map(|front| front.borrow().copies.as_slice()), parts)
            .into_iter()
            .filter_map(|(key, from, to)| Some((self.spans[*self.spans_at.get(&key)?].0.clone(), from, to)))
            .collect()
    }

    /// Before the steps of `runs` ([`refresh_front`]), a new part of the
    /// submission beginning at each of `parts`.
    pub(super) fn refresh_front(&mut self, runs: &[&HostList], parts: &[usize]) {
        let t_plan = submit_split_on().then(std::time::Instant::now);
        let mut planning = crate::timeline::span("refreshes in front: the steps gathered");
        if self.front_ready {
            self.front_ready = false;
            let mut spans = Vec::with_capacity(self.front_spans_buf.len());
            for (i, &(from, to, _)) in self.front_spans_buf.iter().enumerate() {
                if from < to {
                    spans.push((self.spans[i].0.clone(), from, to));
                }
            }
            let due = std::mem::take(&mut self.front_due);
            if let Some(t) = t_plan {
                CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.refresh_spans(spans, due, planning);
            return;
        }
        let mut due = Vec::new();
        // Renderer port #6: each list's part made on the threads beside, and
        // joined here in order (`list_front`, `join_fronts`): one submission
        // a frame has most of the frame's steps, 3-6 ms of this alone (run
        // guard-4).
        let fast_prep = crate::watch::fast_prep();
        let reuse_spans = fast_prep && !self.spans_at.is_empty();
        if closed_front_enabled() {
            let started = std::time::Instant::now();
            // Release each list's lock before the next lookup, since the
            // same list may run twice. A miss leaves the batch untouched.
            let fronts: Option<Vec<_>> = runs.iter().map(|list| list.deferred().closed_plan()).collect();
            if let Some(fronts) = fronts {
                planning.next("refreshes in front: the spans");
                let spans = self.joined_front(&fronts, parts, reuse_spans, &mut due);
                CLOSED_FRONT[1].fetch_add(1, Ordering::Relaxed);
                CLOSED_FRONT[3].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if let Some(t) = t_plan {
                    CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                self.refresh_spans(spans, due, planning);
                return;
            }
            CLOSED_FRONT[2].fetch_add(1, Ordering::Relaxed);
        }
        let steps: usize = runs.iter().map(|list| list.deferred().copies.len()).sum();
        if (wide_plan() || crate::watch::port_guard_plan()) && runs.len() >= 2 && steps >= WIDE_PLAN_STEPS {
            #[derive(Clone, Copy)]
            struct Lists(*const *const HostList, usize);
            // SAFETY: the lists outlive the call, which waits for every job.
            unsafe impl Send for Lists {}
            unsafe impl Sync for Lists {}
            let lists: Vec<*const HostList> = runs.iter().map(|&list| std::ptr::from_ref(list)).collect();
            let at = Lists(lists.as_ptr(), lists.len());
            let fronts: std::sync::Arc<Vec<std::sync::Mutex<Option<ListFront>>>> =
                std::sync::Arc::new((0..runs.len()).map(|_| std::sync::Mutex::new(None)).collect());
            let out = fronts.clone();
            let textures = wide_textures();
            let collect_shadows = !reuse_spans;
            crate::shadow::wide_each(runs.len(), move |n| {
                let at = at;
                // SAFETY: as above; a list's deferred steps are behind its lock.
                let list = unsafe { &**at.0.add(n) };
                debug_assert!(n < at.1);
                let front = list_front(&list.deferred().copies, textures, collect_shadows);
                *out[n].lock().unwrap_or_else(|e| e.into_inner()) = Some(front);
            });
            drop(lists);
            planning.next("refreshes in front: the spans");
            let fronts: Vec<ListFront> = fronts.iter().map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()).collect();
            let spans = self.joined_front(&fronts, parts, reuse_spans, &mut due);
            if let Some(t) = t_plan {
                CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.refresh_spans(spans, due, planning);
            return;
        }
        if reuse_spans {
            self.touches.clear();
            self.touches.reserve(steps + parts.len());
            let mut touches = std::mem::take(&mut self.touches);
            for (n, list) in runs.iter().enumerate() {
                if parts.contains(&n) {
                    touches.push(Touch::Part);
                }
                for step in &list.deferred().copies {
                    match step {
                        Step::Refresh(shadow, at, len) => {
                            let key = std::sync::Arc::as_ptr(shadow) as usize;
                            touches.push(Touch::Refresh(key, *at, *at + *len));
                        }
                        Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                        Step::Texture(staging) if wide_textures() => {
                            if self.texture_due_staging(staging) {
                                due.push(staging.clone());
                            }
                        }
                        _ => {}
                    }
                }
            }
            planning.next("refreshes in front: the spans");
            let spans: Vec<_> = front_spans(touches.drain(..))
                .into_iter()
                .filter_map(|(key, from, to)| Some((self.spans[*self.spans_at.get(&key)?].0.clone(), from, to)))
                .collect();
            self.touches = touches;
            if let Some(t) = t_plan {
                CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            self.refresh_spans(spans, due, planning);
            return;
        }
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> =
            ByCopy::with_capacity_and_hasher(BATCH_ROOM[0].load(Ordering::Relaxed), Default::default());
        let mut touches = Vec::with_capacity(steps + parts.len());
        for (n, list) in runs.iter().enumerate() {
            if parts.contains(&n) {
                touches.push(Touch::Part);
            }
            let mut last = 0;
            for step in &list.deferred().copies {
                match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        if key != last {
                            copies.entry(key).or_insert_with(|| shadow.clone());
                            last = key;
                        }
                        touches.push(Touch::Refresh(key, *at, *at + *len));
                    }
                    Step::GpuWrite(shadow, ..) => touches.push(Touch::Write(std::sync::Arc::as_ptr(shadow) as usize)),
                    Step::Texture(staging) if wide_textures() => {
                        if self.texture_due_staging(staging) {
                            due.push(staging.clone());
                        }
                    }
                    _ => {}
                }
            }
        }
        planning.next("refreshes in front: the spans");
        let spans: Vec<_> = front_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.remove(&key)?, from, to)))
            .collect();
        if let Some(t) = t_plan {
            CARD_SUB_SPLIT[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        self.refresh_spans(spans, due, planning);
    }

    /// The rest of [`Batch::refresh_front`]: `spans` brought up to date in
    /// front, and the textures `due`.
    pub(super) fn refresh_spans(
        &mut self,
        spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
        due: Vec<std::sync::Arc<crate::texture::Staging>>,
        planning: crate::timeline::Span,
    ) {
        planning.end();
        self.front = true;
        self.ahead.reserve(spans.len());
        for (shadow, from, to) in &spans {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        FLUSHES[0].fetch_add(1, Ordering::Relaxed);
        FLUSHES[1].fetch_add(spans.len() as u64, Ordering::Relaxed);
        let _flush = crate::timeline::span("refreshes of copies");
        let started = std::time::Instant::now();
        let before = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed));
        // Those known to copy nothing are said so here, unless they are very
        // many: then beside the others.
        const FEW: usize = 256;
        let mut spans = spans;
        // (Renderer port #6: offload `nothing_new` checks only when the batch is
        // large enough to amortize worker wakeups on 8-core CPUs.)
        let many = spans.len() > FEW || (wide_plan() || crate::watch::port_guard_plan()) && spans.len() + due.len() >= 64;
        if fast::refresh_shortcuts() && !join::late() && crate::watch::light() {
            let skipped = fast::prefilter(&mut spans);
            FLUSHES[2].fetch_add(skipped as u64, Ordering::Relaxed);
        }
        if !many {
            let _known = crate::timeline::span("refreshes in front: those known to copy nothing");
            let all = spans.len();
            retain_dirty_spans(&mut spans);
            FLUSHES[2].fetch_add((all - spans.len()) as u64, Ordering::Relaxed);
        }
        let fast_on = fast::on();
        let ahead = spans.len() > 1 && (!crate::watch::ask_once_active() || fast_on);
        if ahead {
            fast::ask_ahead(fast_on, &spans);
        }
        FLUSHES[3].fetch_add(spans.len() as u64, Ordering::Relaxed);
        let items = spans.len() + due.len();
        // Joined where the steps first need it ([`join`]).
        if join::late() {
            // The copies dispatched, by address, with their items ([`join`]).
            self.join.items.clear();
            for (i, (shadow, ..)) in spans.iter().enumerate() {
                self.join.items.insert(std::sync::Arc::as_ptr(shadow) as usize, due.len() + i);
            }
            self.front_late(spans, due, many, ahead.then_some(crate::watch::ask_ahead_done as fn()));
            return;
        }
        if !crate::watch::fast_prep() {
            self.join.items.clear();
            for (i, (shadow, ..)) in spans.iter().enumerate() {
                self.join.items.insert(std::sync::Arc::as_ptr(shadow) as usize, due.len() + i);
            }
        }
        let waited = crate::shadow::waited_ns();
        let claims = fast::at_once(fast_on, spans, due, many);
        if items > 0 {
            let (took, waited) = (started.elapsed().as_nanos() as u64, crate::shadow::waited_ns() - waited);
            self.front_waited(took, waited);
            fast::count(fast_on, items, claims, took, waited);
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
        // The time counted is the time it took, not the threads' sum.
        let took = started.elapsed().as_micros() as u64;
        let summed = [0, 2].map(|i| PREPARING[i].load(Ordering::Relaxed)).iter().zip(before).map(|(now, was)| now.saturating_sub(was)).collect::<Vec<_>>();
        PREPARING[2].fetch_sub(summed[1], Ordering::Relaxed);
        PREPARING[0].fetch_sub(summed[0], Ordering::Relaxed);
        PREPARING[0].fetch_add(took, Ordering::Relaxed);
        SPLIT[6].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// Before the steps of `runs` ([`ahead_of_writes`]); copies and fills
    /// that `taken` names are not done on the CPU.
    pub(super) fn refresh_ahead(&mut self, runs: &[&HostList], taken: impl Fn(&HostList, usize) -> bool) {
        let mut copies: ByCopy<std::sync::Arc<crate::shadow::Shadow>> = ByCopy::default();
        let mut touches = Vec::new();
        'steps: for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                touches.push(match step {
                    Step::Refresh(shadow, at, len) => {
                        let key = std::sync::Arc::as_ptr(shadow) as usize;
                        copies.entry(key).or_insert_with(|| shadow.clone());
                        Touch::Refresh(key, *at, *at + *len)
                    }
                    Step::GpuWrite(shadow, ..) => Touch::Write(std::sync::Arc::as_ptr(shadow) as usize),
                    Step::Copy(..) if taken(list, i) => Touch::Nothing,
                    Step::Copy(..) | Step::Run(_) | Step::Placed(_) => break 'steps,
                    _ => Touch::Nothing,
                });
            }
        }
        let due: Vec<_> = written_spans(touches.into_iter())
            .into_iter()
            .filter_map(|(key, from, to)| Some((copies.get(&key)?.clone(), from, to)))
            .collect();
        for (shadow, from, to) in &due {
            self.ahead.insert(std::sync::Arc::as_ptr(shadow) as usize, (*from, *to));
        }
        let started = std::time::Instant::now();
        let before = PREPARING[0].load(Ordering::Relaxed);
        crate::shadow::wide_each(due.len(), move |i| {
            let (shadow, from, to) = &due[i];
            if !shadow.nothing_new(*from, *to - *from) {
                Self::update(shadow, *from, *to);
            }
        });
        // The time counted is the time it took, not the threads' sum.
        let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        let ns = started.elapsed().as_nanos() as u64;
        SPLIT[6].fetch_add(ns, Ordering::Relaxed);
        SPLIT[9].fetch_add(ns, Ordering::Relaxed);
    }

    /// Flushes pending `self.fills` only if any fill reads from `[dst, dst + len)`
    /// (or `[dst, dst + len)` has an aliased view), allowing non-overlapping fills
    /// to coalesce into one multi-threaded `batch.fill()` at the end of `submit`.
    pub(super) fn fill_overlapping(&mut self, dst: usize, len: usize) {
        if self.fills.is_empty() || len == 0 {
            return;
        }
        let end = dst.saturating_add(len);
        if crate::watch::has_alias(dst, len)
            || self.fills.iter().any(|&(_, f_src, f_len)| f_src < end && f_src.saturating_add(f_len) > dst)
        {
            self.fill();
        }
    }

    /// The fills noted are done.
    pub(super) fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                copy_mapped(dst as *mut u8, src as *const u8, len, false);
            }
        } else {
            let fills = std::mem::take(&mut self.fills);
            crate::shadow::wide_each(fills.len().div_ceil(PART), move |i| {
                for &(dst, src, len) in fills.iter().skip(i * PART).take(PART) {
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            });
        }
        let took = started.elapsed();
        let ns = took.as_nanos() as u64;
        if submit_split_on() {
            CARD_SUB_SPLIT[5].fetch_add(ns, Ordering::Relaxed);
        }
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        SPLIT[7].fetch_add(ns, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    pub(super) fn refresh_textures(&mut self) {
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        let due = std::mem::take(&mut self.due);
        let waited = crate::shadow::waited_ns();
        crate::shadow::wide_each(due.len(), move |i| due[i].refresh());
        self.textures_waited(crate::shadow::waited_ns() - waited);
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        PREPARING[2].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
    }

    pub(super) fn flush(&mut self) {
        self.join_front();
        self.refresh_textures();
        self.flush_buffers();
    }

    /// [`Batch::flush`] of the copies' refreshes alone.
    pub(super) fn flush_buffers(&mut self) {
        self.index.clear();
        if self.refreshes.is_empty() {
            return;
        }
        let (began, all) = (std::time::Instant::now(), self.refreshes.len());
        let _flush = crate::timeline::span("refreshes of copies");
        self.flush_all();
        SPLIT[6].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        FLUSHES[0].fetch_add(1, Ordering::Relaxed);
        FLUSHES[1].fetch_add(all as u64, Ordering::Relaxed);
    }

    pub(super) fn flush_all(&mut self) {
        // Most of a flush's copies are as they were: they are told so here,
        // from what the submission's asking found, before anything is asked
        // and any thread woken. (Thousands of them, the heap's buffer views
        // once a frame: on the threads, below.)
        const FEW: usize = 256;
        let light = crate::watch::light();
        if light && fast::refresh_shortcuts() {
            let skipped = fast::prefilter(&mut self.refreshes);
            FLUSHES[2].fetch_add(skipped as u64, Ordering::Relaxed);
        }
        // Renderer port #6: looked at on the threads beside when large enough to
        // amortize worker wakeups on 8-core CPUs.
        let beside = light && (wide_plan() || crate::watch::port_guard_plan()) && wide_refresh() && self.refreshes.len() >= 64;
        if light && self.refreshes.len() <= FEW && !beside {
            let started = std::time::Instant::now();
            let all = self.refreshes.len();
            retain_dirty_spans(&mut self.refreshes);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            FLUSHES[2].fetch_add((all - self.refreshes.len()) as u64, Ordering::Relaxed);
        }
        // One write-watch asking for the copies that lie close together,
        // not one per copy.
        let ahead = self.refreshes.len() > 1 && !crate::watch::ask_once_active();
        if ahead {
            let started = std::time::Instant::now();
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.0.asked_ahead())
                .map(|r| (r.1, r.2))
                .collect();
            crate::watch::ask_ahead(&ranges);
            PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        if wide_refresh() && self.refreshes.len() >= 4 {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let started = std::time::Instant::now();
            let before = PREPARING[0].load(Ordering::Relaxed);
            FLUSHES[3].fetch_add(self.refreshes.len() as u64, Ordering::Relaxed);
            if light {
                // A number to a free thread, not a job to each copy.
                let refreshes = std::mem::take(&mut self.refreshes);
                if thin_fast() && !cfg!(feature = "diagnostics") && refreshes.len() >= 64 && (refreshes.len() > FEW || beside) {
                    const CHUNK: usize = 64;
                    let chunks = refreshes.len().div_ceil(CHUNK);
                    crate::shadow::wide_each(chunks, move |c| {
                        use crate::shadow::NothingNewPrep;
                        let slice = &refreshes[c * CHUNK..(c * CHUNK + CHUNK).min(refreshes.len())];
                        let mut state = [1u8; CHUNK];
                        let mut floor_checks = [(0usize, 0usize, 0usize, 0u64); CHUNK];
                        let mut n_floor = 0usize;
                        for (j, (shadow, from, to)) in slice.iter().enumerate() {
                            match shadow.nothing_new_prep(*from, *to - *from) {
                                NothingNewPrep::Clean => state[j] = 0,
                                NothingNewPrep::Dirty => state[j] = 1,
                                NothingNewPrep::CheckFloor { from, to, floor } => {
                                    floor_checks[n_floor] = (j, from, to, floor);
                                    n_floor += 1;
                                    state[j] = 2;
                                }
                                NothingNewPrep::Fallback => state[j] = 2,
                            }
                        }
                        if n_floor > 0 {
                            let j_guard = crate::watch::journal_read();
                            for &(idx, from, to, floor) in &floor_checks[..n_floor] {
                                if crate::watch::nothing_new_floor(&j_guard, from, to, floor) {
                                    state[idx] = 0;
                                }
                            }
                        }
                        let mut dropped = 0u64;
                        for (j, (shadow, from, to)) in slice.iter().enumerate() {
                            if state[j] == 0 {
                                dropped += 1;
                                continue;
                            }
                            if state[j] == 2 && shadow.nothing_new(*from, *to - *from) {
                                dropped += 1;
                                continue;
                            }
                            Self::update(shadow, *from, *to);
                        }
                        if dropped > 0 {
                            FLUSHES[2].fetch_add(dropped, Ordering::Relaxed);
                        }
                    });
                } else {
                    crate::shadow::wide_each(refreshes.len(), move |i| {
                        let (shadow, from, to) = &refreshes[i];
                        if (refreshes.len() > FEW || beside) && shadow.nothing_new(*from, *to - *from) {
                            FLUSHES[2].fetch_add(1, Ordering::Relaxed);
                            return;
                        }
                        Self::update(shadow, *from, *to);
                    });
                }
            } else {
                let jobs: Vec<Box<dyn FnOnce() + Send>> = self
                    .refreshes
                    .drain(..)
                    .map(|(shadow, from, to)| Box::new(move || Self::update(&shadow, from, to)) as Box<dyn FnOnce() + Send>)
                    .collect();
                crate::shadow::wide_run(jobs);
            }
            let summed = PREPARING[0].load(Ordering::Relaxed).saturating_sub(before);
            PREPARING[0].fetch_sub(summed.saturating_sub(started.elapsed().as_micros() as u64), Ordering::Relaxed);
        } else {
            for (shadow, from, to) in self.refreshes.drain(..) {
                Self::update(&shadow, from, to);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}
