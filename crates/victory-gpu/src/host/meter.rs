//! The frame meter and frame-time summaries.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// The caption's text after the window's own, with `VICTORY_CAPTION_STATS` off.
pub(super) fn meter_text(fps: f64, ms: f64, draws: f64, shown_per_frame: u32) -> String {
    match shown_per_frame {
        1 => format!(" | VIctory-NVIDIA {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame"),
        per => format!(
            " | VIctory-NVIDIA {fps:.0} fps (frame gen {:.0} fps) {ms:.1} ms/frame {draws:.0} draws/frame",
            fps * f64::from(per)
        ),
    }
}

/// Summary statistics for a window of frame-to-frame intervals (ms):
/// `(count, median, p95, p99, longest, over_50ms, over_100ms)`.
pub(super) fn frame_times_summary(ms: &mut [f32]) -> Option<(usize, f32, f32, f32, f32, usize, usize)> {
    if ms.is_empty() {
        return None;
    }
    ms.sort_by(f32::total_cmp);
    let at = |q: f32| ms[((ms.len() - 1) as f32 * q).round() as usize];
    let over = |limit: f32| ms.iter().filter(|&&m| m > limit).count();
    Some((ms.len(), at(0.5), at(0.95), at(0.99), ms[ms.len() - 1], over(50.0), over(100.0)))
}

/// The times between presents over the last 5 s: their median, 95th and
/// 99th percentiles, the longest, and how many were over 50 and 100 ms (a
/// frame rate's steadiness, which the averages of the frame-rate line hide).
pub(super) fn frame_times_line(mut ms: Vec<f32>) {
    let Some((count, median, p95, p99, longest, over50, over100)) = frame_times_summary(&mut ms)
    else {
        return;
    };
    tracing::info!(
        "frame times over the last 5 s: {count} frames, median {median:.1} ms, p95 {p95:.1}, p99 {p99:.1}, longest {longest:.1}; {over50} over 50 ms, {over100} over 100 ms",
    );
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
/// The frame rate the meter last counted, in tenths of a frame a second (0: none yet): for the
/// line at the top of the picture (`menu.rs`).
pub(crate) static METER_FPS_TENTHS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub(super) struct Meter {
    pub(super) since: std::time::Instant,
    pub(super) frames: u32,
    pub(super) composite_frames: u32,
    #[cfg(feature = "diagnostics")]
    pub(super) copy_stats_frames: u64,
    pub(super) drawn: u64,
    pub(super) logged: std::time::Instant,
    /// The caption the window had, once read.
    pub(super) caption: Option<Vec<u16>>,
    /// The last present, and the times between presents since the last
    /// 5 s line (ms), for [`frame_times_line`].
    pub(super) last_frame: std::time::Instant,
    pub(super) intervals: Vec<f32>,
}

impl Meter {
    pub(super) fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            composite_frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            drawn: crate::draw::drawn(),
            logged: now,
            caption: None,
            last_frame: now,
            intervals: Vec::with_capacity(512),
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    pub(super) fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Counts a presented frame.
    pub(super) fn frame(&mut self, hwnd: HWND, composed: bool) {
        match mapping_sites::presented() {
            mapping_sites::Present::Armed => tracing::info!(frame = crate::frame::current(), "armed per-present GPU residency accounting"),
            mapping_sites::Present::Frame(n, summary) => tracing::info!(
                present_in_capture = n, frame = crate::frame::current(), %summary, "GPU residency by allocation site in this present interval"
            ),
            mapping_sites::Present::None => {}
        }
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        self.composite_frames += u32::from(composed);
        let now = std::time::Instant::now();
        self.intervals.push((now - self.last_frame).as_secs_f32() * 1000.0);
        self.last_frame = now;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let window_frames = self.frames;
        let composite_frames = std::mem::take(&mut self.composite_frames);
        let frames = f64::from(window_frames);
        let fps = frames / elapsed.as_secs_f64();
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        METER_FPS_TENTHS.store((fps * 10.0).round() as u32, Ordering::Relaxed);
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let left_out = crate::pipeline::take_left_out() as f64 / frames;
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let refused = BUDGET_NOTES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        let biggest = BUDGET_NOTES[1].swap(0, Ordering::Relaxed);
        tracing::info!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame; {refused:.2} indirect records a frame ran empty for want of their list's budget (2^27), the largest cost of one {biggest} (0: under 2^22)"
        );
        crate::shadow::exact_line(frames);
        crate::descriptor::sync_line(frames);
        late_line(frames);
        crate::queue::behind_line(frames);
        card_clock_line(frames, ms);
        two_queues::line(frames);
        crate::streamline::line(frames);
        crate::title_events::line(frames);
        crate::indirect::merge::line(frames);
        #[cfg(feature = "diagnostics")]
        spans::line(frames);
        crate::shadow::back_line(frames);
        submit_split_line(frames);
        fresh_open_line(frames);
        crate::heap_marks::line(frames);
        #[cfg(feature = "diagnostics")]
        split_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let wc_left = crate::shadow::WC_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            if passes + compares + wc_left > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes; \
                     {wc_left:.1} MB declared written in write-combined memory left on the card (VICTORY_WC_NO_BACK)",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        {
            let [own, asking, still, all] =
                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            let [through, left, filled, short] =
                [0, 1, 2, 3].map(|i| crate::texture::UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if through + left + filled > 0.0 {
                tracing::info!(
                    "texture refreshes that did not wait for title memory to hold still, per frame (VICTORY_TEXTURE_NO_WAIT=1): \
                     {through:.1} read through the kernel, {left:.1} left for the next refresh (a page was not there), \
                     {filled:.1} first fillings from the pages there (VICTORY_TEXTURE_FILL=0: left empty), {short:.1} of them \
                     with less than was mapped (looked at again)"
                );
            }
            let [read, waited] =
                [0, 1].map(|i| crate::texture::EXACT_UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if read + waited > 0.0 {
                tracing::info!(
                    "exact texture refreshes (uploads before a bake) that found title memory being remapped, per frame: \
                     {read:.1} read whole through the kernel without waiting, {waited:.1} waited (a page was not there) \
                     (VICTORY_EXACT_NO_WAIT=0: all wait)"
                );
            }
        }
        {
            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            frame_times_line(std::mem::take(&mut self.intervals));
            #[cfg(not(feature = "diagnostics"))]
            commit_line(private_bytes());
            let [views, bytes] = crate::draw::CBV_COPY_TRIMMED
                .each_ref()
                .map(|c| c.load(Ordering::Relaxed));
            if views > 0 {
                tracing::info!(views, bytes, "oversized table CBV copies trimmed since launch");
            }
            {
                let [again, recorded] = [0, 1].map(|i| crate::draw::READ_VERIFIED[i].load(Ordering::Relaxed));
                if again > 0 {
                    tracing::info!(
                        "views read once and made readable again all the same (VICTORY_READ_ONCE=verify), since the start: {again}; \
                         for {recorded} of them that recorded something"
                    );
                }
            }
            crate::draw::table_memo_line(frames);
            crate::draw::list_alias_line(frames);
            let variants = crate::pipeline::variants_made();
            if variants > 0 {
                tracing::info!(
                    variants,
                    "graphics pipeline target-format variants compiled since launch (VICTORY_TARGET_VARIANTS=1)"
                );
            }
            {
                let [n, bytes, big] = kept_under_flights();
                tracing::info!(
                    "title copies done on the CPU at submission into a host copy in the PC's memory while an earlier submission \
                     was still on the card and declared no write there, since the start: {n} ({} MB, {big} of them over 8 MiB); \
                     each may have changed bytes that earlier submission was still reading, and nothing waits for it; \
                     0 means the case never happened",
                    bytes >> 20
                );
            }
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            crate::tiles::status();
            crate::sparse_buf::status();
            {
                let [queued, due, away, partly, oldest, fresh, fresh_waited, short, short_waited, part_frames] =
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue (VICTORY_FAIR_DUE={}): {queued} slots, {due} of them due \
                     ({fresh} never looked at, oldest {fresh_waited} frames; {short} showing less than title holds, \
                     oldest {short_waited} frames; oldest written {oldest} frames ago), \
                     {away} waiting for their memory, {partly} uploaded in part (longest {part_frames} frames); since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} dropped), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::descriptor::host::fair_due(),
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
            }
            tracing::info!(
                "slots of textures made while lists sent before them ran, shown once those had run (VICTORY_SHOW_NEW_LATER={}), since the start: {}",
                u8::from(crate::descriptor::host::show_new_later()),
                crate::descriptor::host::NEW_LATER.load(Ordering::Relaxed)
            );
            if let Some([budget, used, blocks, buffers, targets, line]) =
                crate::resource::room_terms(host().and_then(|h| h.video_memory()))
            {
                let weighed = used.saturating_sub(blocks) + buffers + targets;
                tracing::info!(
                    "the texture queue's room: {used} MB in use - {blocks} MB free in texture blocks + {buffers} MB kept for \
                     card copies of title buffers + {targets} MB kept for render targets = {weighed} MB against a line of \
                     {line} MB ({:.1} % of a budget of {budget} MB): {}",
                    line as f64 * 100.0 / budget.max(1) as f64,
                    if weighed < line { "room" } else { "no room, new textures wait" }
                );
            }
            {
                crate::draw::log_heap_texture_stats();
                let served = crate::descriptor::host::SERVED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                if served[0] + served[3] > 0 {
                    tracing::info!(
                        "textures picked by index served for the first time in the last 5 seconds: {} at their first look, \
                         {:.1} frames after they were due ({} at most), {} after their memory was found not there, {:.1} frames after their write ({} at most)",
                        served[0],
                        served[1] as f64 / served[0].max(1) as f64,
                        served[2],
                        served[3],
                        served[4] as f64 / served[3].max(1) as f64,
                        served[5]
                    );
                }
                let lock = crate::descriptor::QUEUE_LOCK.each_ref().map(|row| row.each_ref().map(|n| n.swap(0, Ordering::Relaxed)));
                let [taken, waited, held, skipped] = lock;
                if taken.iter().sum::<u64>() + skipped.iter().sum::<u64>() > 0 {
                    let ms = |ns: u64| ns / 1_000_000;
                    tracing::info!(
                        "the texture queue's lock in the last 5 seconds: taken {} times ({} pass, {} due, {} mark-due, {} record, {} tabled, {} stale, {} else); waited {} ms; held {}/{}/{} ms; skipped {} ({}/{}/{}); tabled_reread={}, host_tex_left_out={}",
                        taken.iter().sum::<u64>(), taken[0], taken[1], taken[2], taken[3], taken[4], taken[5], taken[6],
                        ms(waited.iter().sum::<u64>()), ms(held[1]), ms(held[2]), ms(held[5]),
                        skipped.iter().sum::<u64>(), skipped[3], skipped[4], skipped[5],
                        crate::descriptor::host::TABLED_WRITES[2].load(Ordering::Relaxed),
                        crate::descriptor::host::HOST_TEXTURES_LEFT_OUT.load(Ordering::Relaxed),
                    );
                }
            }
            if crate::resource::held_only() {
                let [copies, bytes, grown, whole] = [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                let [flipped, missed] = [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                     {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                     out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free; \
                     {} looks for textures to let go, {:.2} ms each, the longest {:.1}",
                    bytes >> 20,
                    whole >> 20,
                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                    crate::pool::texture_room() >> 20,
                    crate::resource::SWEPT_US[0].load(Ordering::Relaxed),
                    crate::resource::SWEPT_US[1].load(Ordering::Relaxed) as f64
                        / 1e3
                        / crate::resource::SWEPT_US[0].load(Ordering::Relaxed).max(1) as f64,
                    crate::resource::SWEPT_US[2].load(Ordering::Relaxed) as f64 / 1e3
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] =
                    [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            crate::gpu_owned::report(frames);
            priority_readback_report(frames);
            crate::nanmeter::line(frames);
            if let Some(mem @ [budget, used, shared_budget, shared_used]) = host().and_then(|h| h.video_memory()) {
                let [card_buf_and_win, bvh_arenas] = crate::shadow::vram_breakdown();
                let [tex_blocks_mb, stage_blocks_mb] = crate::pool::memory();
                let tex_free_mb = crate::pool::texture_room() >> 20;
                let tiled_mb = crate::tiles::given_total() >> 20;
                let tiled_free_mb = crate::tiles::free_bytes() >> 20;
                let sparse_mb = crate::sparse_buf::mapped_bytes() >> 20;
                let sparse_heap_mb = crate::sparse_buf::heap_bytes() >> 20;
                let sparse_virt_mb = crate::sparse_buf::virtual_bytes() >> 20;
                let sparse_cpu_mb = crate::sparse_buf::cpu_commit_bytes() >> 20;
                let rts_mb = crate::resource::targets_bytes() >> 20;
                let card_kept_mb = crate::shadow::card_room_kept() >> 20;
                let rts_kept_mb = crate::resource::targets_room_kept_for(budget) >> 20;
                let room_now = crate::resource::room(Some(mem));
                tracing::info!(
                    "vram budget: local {} / {} MB (cap {:?} MB; card+bar {} MB, bvh {} MB, sparse-buf {} MB [heaps {} MB, virt {} MB, cpu {} MB], \
                     tex-pool {} MB [free {} MB], tiled {} MB [free {} MB], rts {} MB; kept card {} + rts {} MB, room={}); \
                     shared {} / {} MB (stage-pool {} MB)",
                    used >> 20,
                    budget >> 20,
                    vram_budget_cap().map(|c| c >> 20),
                    card_buf_and_win >> 20,
                    bvh_arenas >> 20,
                    sparse_mb,
                    sparse_heap_mb,
                    sparse_virt_mb,
                    sparse_cpu_mb,
                    tex_blocks_mb,
                    tex_free_mb,
                    tiled_mb,
                    tiled_free_mb,
                    rts_mb,
                    card_kept_mb,
                    rts_kept_mb,
                    room_now,
                    shared_used >> 20,
                    shared_budget >> 20,
                    stage_blocks_mb
                );
                crate::residency::report(Some(mem));
                let [raw_srv, raw_uav] = crate::descriptor::host::raw_view_counts();
                tracing::info!(
                    "raw view clamp (past end, shortened, sub-dword, unaligned) since start: SRV {raw_srv:?}, UAV {raw_uav:?}"
                );
            }
            let [raw_srv, raw_uav] = crate::descriptor::host::raw_view_counts();
            tracing::info!(
                window_frames,
                composite_frames,
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} without a host pipeline ({making} being made, {left_out:.0} left out) and \
                 {indirect:.0} indirect; heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}; \
                 raw view clamp (past end, shortened, sub-dword, unaligned) since start: SRV {raw_srv:?}, UAV {raw_uav:?}",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{} ({} copies made of views off their buffer's elements); depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::shadow::OWN_MADE.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            #[cfg(feature = "diagnostics")]
            caption::slow_sets_line();
            #[cfg(feature = "diagnostics")]
            {
                let put = [0, 1, 2, 3].map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                    put[0],
                    put[1],
                    put[2] / 1e6,
                    put[3]
                );
                traffic::line(self.copy_stats_frames as f64);
                no_store::line(self.copy_stats_frames as f64);
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        if self.caption.is_none() {
            // The window's own text, read without a message.
            let mut buffer = vec![0u16; 512];
            // SAFETY: a window handle and a buffer of that length.
            let n = unsafe { InternalGetWindowText(hwnd, &mut buffer) };
            buffer.truncate(n.max(0) as usize);
            self.caption = Some(buffer);
        }
        let Some(own) = &self.caption else { return };
        let with_status: Vec<u16>;
        let caption = match menu::status::line() {
            Some(words) => {
                with_status = own.iter().copied().chain(format!(" | {words}").encode_utf16()).collect();
                &with_status
            }
            None => own,
        };
        let figures = caption::Figures { fps, ms, preparing: cpu, waits: gpu, draws };
        let text = caption::posted(caption::on(), caption, figures, || {
            meter_text(fps, ms, draws, crate::streamline::shown_per_frame())
        });
        static PENDING: caption::Mailbox<(usize, caption::Posted)> = caption::Mailbox::new();
        static SETTER: std::sync::Once = std::sync::Once::new();
        PENDING.post((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    let mut sampler = caption::Sampler::new();
                    loop {
                        let next = if caption::on() { Some(PENDING.wait()) } else { PENDING.take() };
                        match next {
                            Some((hwnd, posted)) => {
                                let text = caption::finish(posted, || sampler.sample());
                                caption::time_set(|| {
                                    // SAFETY: a window handle and a NUL-terminated text.
                                    unsafe {
                                        let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                                    }
                                });
                            }
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}
