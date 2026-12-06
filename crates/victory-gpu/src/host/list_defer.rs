//! Deferring work on host lists, scratch, and running it.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

impl HostList {

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        if !dred_on() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
            const UNICODE: u32 = 0;
            // SAFETY: an open list; the marker is copied when recorded.
            unsafe {
                self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
            };
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Injects a lightweight Aftermath marker token on this host command list
    /// when `VICTORY_AFTERMATH=1` (zero cost when off).
    #[inline]
    pub(crate) fn set_aftermath_marker(&self, label: impl FnOnce() -> String) {
        if let Some(ctx) = &self.aftermath {
            ctx.set_marker(&label());
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.textures.is_empty()
                && deferred.builder_memory.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(&self, pipeline: usize, name: &str, kind: u32, count: u32, user: &[u32]) {
        if dred_on() || dred_light() {
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if !pipelines.contains(name) {
            pipelines.insert(name.to_owned());
            self.mark_dirty(DIRTY_PIPELINES);
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// pipeline's address names no other).
    pub(crate) fn bind_pipeline(&self, name: &str, pso: &ID3D12PipelineState, root: &ID3D12RootSignature) {
        {
            let mut deferred = self.deferred();
            if !deferred.bound.insert(pso.as_raw() as usize) {
                return;
            }
            deferred.kept.push(pso.clone().into());
            deferred.kept.push(root.clone().into());
        }
        self.used_pipeline(name);
    }

    pub(super) fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                self.mark_title_write(&mut deferred);
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        self.mark_title_write(&mut deferred);
    }

    pub(super) fn mark_title_write(&self, deferred: &mut Deferred) {
        deferred.constant_guest_writes += 1;
        match deferred.copies.last() {
            Some(Step::Copy(dst, _, len)) => { deferred.constant_producers.erase(*dst, dst.saturating_add(*len)); }
            Some(Step::Placed(p)) => { deferred.constant_producers.erase(p.dst, p.dst.saturating_add(p.len)); }
            Some(Step::Run(_)) => deferred.constant_producers.clear(),
            _ => {}
        }
        deferred.title_written();
        self.constant_writes.fetch_add(1, Ordering::Relaxed);
        self.changed_something();
        self.reads_changed();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None, len));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows, with the title's declared
    /// constant buffer length (`declared`).
    pub(crate) fn defer_constants(&self, dst: *mut u8, src: *const u8, len: usize, declared: usize, slot: (usize, u32)) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, Some(card_steps::FillTo::Slot(slot.0, slot.1)), declared));
    }

    pub(crate) fn constant_fill_point(&self) -> ConstantFillPoint {
        let deferred = self.deferred();
        ConstantFillPoint::at(self.constant_writes.load(Ordering::Relaxed), &deferred)
    }

    /// Only overlapping guest writes change a captured CBV. Unknown callbacks
    /// can write any guest address. GPU-only and host-only steps are separate.
    pub(crate) fn constants_current(&self, point: &mut ConstantFillPoint, inputs: &[(usize, usize, u64)]) -> bool {
        if inputs.is_empty() || self.constant_writes.load(Ordering::Relaxed) == point.serial {
            return true;
        }
        let deferred = self.deferred();
        if inputs.iter().any(|&(a, b, serial)| deferred.constant_producers.source(a, b).map_or(0, |s| s.0) != serial) {
            return false;
        }
        let start = if point.guest_serial == deferred.constant_guest_writes { deferred.copies.len() } else { point.next_step };
        let writes = &deferred.copies[start..];
        for (i, step) in writes.iter().enumerate() {
            let (first, end) = match step {
                &Step::Copy(dst, _, len) => {
                    let seen = if i == 0 { point.tail_len } else { 0 };
                    (dst.saturating_add(seen), dst.saturating_add(len))
                }
                Step::Placed(copy) => (copy.dst, copy.dst.saturating_add(copy.len)),
                Step::Run(_) => return false,
                _ => continue,
            };
            if first < end && inputs.iter().any(|&(a, b, _)| a < end && first < b) {
                return false;
            }
        }
        *point = ConstantFillPoint::at(self.constant_writes.load(Ordering::Relaxed), &deferred);
        true
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone()));
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to, len));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    /// Declared once until the list next writes title memory (but with
    /// `VICTORY_DECLARE_ONCE=0`): the dispatches of a frame declared the
    /// same ranges thousands of times, each a step of its own.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        #[cfg(feature = "diagnostics")]
        deferred.no_store.note(key.0, address, len);
        if self.constant_commands.is_some() && deferred.constant_producers.declares(shadow, address, len) {
            self.constant_writes.fetch_add(1, Ordering::Relaxed);
        }
        if !deferred.gpu_written.insert(key) && declare_once() {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GpuWritesAgain, 1);
            return;
        }
        deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
    }

    /// Combines [`HostList::defer_refresh`] and [`HostList::defer_gpu_write`]
    /// under one `deferred` mutex acquisition (`VICTORY_THIN_FAST=1`).
    pub(crate) fn defer_refresh_and_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
        #[cfg(feature = "diagnostics")]
        deferred.no_store.note(key.0, address, len);
        if self.constant_commands.is_some() && deferred.constant_producers.declares(shadow, address, len) {
            self.constant_writes.fetch_add(1, Ordering::Relaxed);
        }
        if !deferred.gpu_written.insert(key) && declare_once() {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GpuWritesAgain, 1);
            return;
        }
        deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    pub(crate) fn lighting_probe(&self, report: crate::ambient::probe::Report) {
        self.deferred().lighting_probes.push(report);
    }

    pub(crate) fn light_stamp(&self, stamp: crate::ambient::surfaces::Stamp) {
        self.deferred().light_serials.push(stamp);
        self.light_marked.store(true, Ordering::Release);
    }

    pub(super) fn submit_light_stamps(&self, fence: &ID3D12Fence, serial: u64) {
        if self.light_marked.load(Ordering::Acquire) {
            let mut d = self.deferred();
            crate::ambient::surfaces::submit(fence, serial, &mut d.light_serials);
            self.light_marked.store(!d.light_serials.is_empty(), Ordering::Relaxed);
        }
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    pub(crate) fn alias_source_changed(
        &self,
        view: &ID3D12Resource,
        source: &ID3D12Resource,
    ) -> bool {
        let view = view.as_raw() as usize;
        let source = source.as_raw() as usize;
        self.deferred().texture_aliases.insert(view, source) != Some(source)
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset. Sizes up to 1 MiB are served from `UPLOAD_POOL` to avoid
    /// per-frame `MakeResident` and GPU mapping checkpoints on list workers.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        let shared = card_steps::stage() > 1;
        if size <= UPLOAD_POOL_MAX_ITEM {
            let (buffer, data, cap, shared) = take_pooled_upload(host, size, shared)?;
            self.deferred().pooled_uploads.push((buffer.clone(), data, cap, shared));
            return Some((buffer, data as *mut u8));
        }
        let (buffer, data) = if shared { host.shared_buffer(size)? } else { host.upload_buffer(size)? };
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (_, base_gpu, at, data) = self.scratch_at(len)?;
        Some((base_gpu + at, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, base_gpu, at, data) = self.scratch_at(len)?;
        Some((buffer, base_gpu + at, data))
    }

    /// Like [`HostList::scratch_held`], also returning the buffer's cached base
    /// GPU virtual address so callers can build CBV + raw-buffer twin descriptors
    /// with zero `GetGPUVirtualAddress()` COM calls.
    pub(crate) fn scratch_held_gpu(&self, len: u64) -> Option<(ID3D12Resource, u64, u64, *mut u8)> {
        let (buffer, base_gpu, at, data) = self.scratch_at(len)?;
        Some((buffer, base_gpu, base_gpu + at, data))
    }

    /// [`HostList::scratch`]: the buffer, its base GPU VA, the offset in it, and
    /// the CPU pointer.
    pub(super) fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, u64, *mut u8)> {
        let host = host()?;
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data) = host.upload_buffer(len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: live upload buffer.
            let base_gpu = unsafe { buffer.GetGPUVirtualAddress() };
            self.deferred().hold_upload(buffer.clone(), len);
            return Some((buffer, base_gpu, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let chunk = &s.chunks[s.current].0;
        let (data, base_gpu, buffer) = (chunk.data, chunk.gpu, chunk.buffer.clone());
        let at = s.used;
        s.used += len;
        self.mark_dirty(DIRTY_SCRATCH);
        Some((buffer, base_gpu, at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        if list_reuse_fast() && self.dirty_bits.load(Ordering::Acquire) & DIRTY_SCRATCH == 0 {
            return 0;
        }
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }
}
impl HostList {

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]).
    pub(super) fn run_deferred(&self, batch: &mut Batch, air: &[(usize, usize)], taken: impl Fn(usize) -> bool) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let fine = fine_timers();
        let sub_split = submit_split_on();
        let fast = submit_fast();
        let coarse = (!fine).then(std::time::Instant::now);
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        let (mut copy_run_ns, mut refresh_ns, mut gpuwrite_ns, mut other_ns) = (0u64, 0u64, 0u64, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        for (i, step) in self.deferred().copies.iter().enumerate() {
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let t_cr = sub_split.then(std::time::Instant::now);
                    let started = fine.then(std::time::Instant::now);
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    if fast {
                        batch.fill_overlapping(dst, len);
                    } else {
                        batch.fill();
                    }
                    batch.need(join::Need::Title);
                    batch.title_written_range(dst, len);
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(dst, len) {
                        crate::heap_marks::prep_wrote();
                    }
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    batch.heap_writes.range(dst, len);
                    // What the card holds there may be another value although
                    // ours did not change.
                    if send::own() {
                        crate::shadow::send_copied(dst, len);
                    }
                    if let Some(t) = t_cr {
                        copy_run_ns += t.elapsed().as_nanos() as u64;
                    }
                    (started, len)
                }
                &Step::Fill(dst, src, len, _, _declared) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                        crate::capture::probe_fill(src, _declared);
                    }
                    if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    }
                    let started = fine.then(std::time::Instant::now);
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    (started, len)
                }
                Step::Placed(p) => {
                    let t_cr = sub_split.then(std::time::Instant::now);
                    let started = fine.then(std::time::Instant::now);
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(p.dst, p.len) {
                        crate::heap_marks::prep_wrote();
                    }
                    let free = !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    if fast {
                        if free {
                            batch.fill_overlapping(p.dst, p.len);
                        }
                    } else {
                        batch.fill();
                    }
                    if free {
                        batch.need(join::Need::Title);
                        batch.title_written_range(p.dst, p.len);
                    }
                    if let Some(bytes) = p.prepare(free) {
                        batch.placed.push((p.shadow.clone(), p.dst, bytes));
                    }
                    if free {
                        // prepare can change part of title memory even when it returns None.
                        batch.heap_writes.range(p.dst, p.len);
                    }
                    if let Some(t) = t_cr {
                        copy_run_ns += t.elapsed().as_nanos() as u64;
                    }
                    (started, p.len)
                }
                Step::Refresh(shadow, address, len) => {
                    let t_r = sub_split.then(std::time::Instant::now);
                    #[cfg(feature = "diagnostics")]
                    {
                        refreshes += 1;
                        refreshed += *len as u64;
                    }
                    batch.add(shadow, *address, *len);
                    if let Some(t) = t_r {
                        refresh_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
                Step::Run(work) | Step::Host(work, _) => {
                    let t_cr = sub_split.then(std::time::Instant::now);
                    let is_run = matches!(step, Step::Run(_));
                    if is_run || !fast {
                        batch.fill();
                    }
                    batch.need(if is_run { join::Need::Title } else { join::Need::Host });
                    #[cfg(feature = "diagnostics")]
                    let started = fine.then(std::time::Instant::now);
                    if is_run {
                        batch.title_written();
                        if crate::heap_marks::on() {
                            crate::heap_marks::prep_wrote();
                        }
                    }
                    let _step = crate::timeline::span("a step of ours");
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if is_run {
                        crate::watch::ask_once_end();
                        batch.heap_writes.unknown();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        if let Some(started) = started {
                            add(C::RunUs, started.elapsed().as_micros() as u64);
                        }
                    }
                    if let Some(t) = t_cr {
                        copy_run_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    let t_gw = sub_split.then(std::time::Instant::now);
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    if !fast || !batch.index.is_empty() || !batch.front || join::late() {
                        batch.flush_one(shadow);
                    }
                    #[cfg(feature = "diagnostics")]
                    let snapshot = fine.then(std::time::Instant::now);
                    if !fast || batch.note_declared(shadow, *address, *len) {
                        shadow.writing(*address, *len);
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::GpuWrites, 1);
                        if let Some(snapshot) = snapshot {
                            add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                        }
                    }
                    if let Some(t) = t_gw {
                        gpuwrite_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    let t_o = sub_split.then(std::time::Instant::now);
                    if batch.texture_due_staging(staging) {
                        batch.due.push(staging.clone());
                        if !wide_textures() {
                            batch.refresh_textures();
                        }
                    }
                    if let Some(t) = t_o {
                        other_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let t_o = sub_split.then(std::time::Instant::now);
                    let started = std::time::Instant::now();
                    fill();
                    PREPARING[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    if let Some(t) = t_o {
                        other_ns += t.elapsed().as_nanos() as u64;
                    }
                    continue;
                }
            };
            if let Some(started) = started {
                us += started.elapsed();
            }
            bytes += copied as u64;
        }
        if sub_split {
            if copy_run_ns > 0 {
                CARD_SUB_SPLIT[6].fetch_add(copy_run_ns, Ordering::Relaxed);
            }
            if refresh_ns > 0 {
                STEPS_SPLIT[1].fetch_add(refresh_ns, Ordering::Relaxed);
            }
            if gpuwrite_ns > 0 {
                STEPS_SPLIT[2].fetch_add(gpuwrite_ns, Ordering::Relaxed);
            }
            if other_ns > 0 {
                STEPS_SPLIT[3].fetch_add(other_ns, Ordering::Relaxed);
            }
        }
        let elapsed = coarse.map_or(us, |s| s.elapsed());
        PREPARING[0].fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        SPLIT[7].fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
        }
    }
}
