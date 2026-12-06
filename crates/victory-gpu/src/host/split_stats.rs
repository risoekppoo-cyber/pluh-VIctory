//! Copy hashing, submission split timings and the wide refresh switch.
//!
//! Moved out of `host.rs` as it was; see the module there.

use super::*;

/// The numbers of [`HostList::epoch`].
pub(super) fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(pub(super) u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records.
pub(super) static SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
pub(super) static FLUSHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, nanoseconds of the submitting thread
/// around its submissions ([`Host::send_late`]).
pub(super) static AFTER_SEND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a submission sent ahead begins the round of the heaps' records
/// (`crate::descriptor::begin_sync_heaps`) as soon as it holds the
/// submission lock (`VICTORY_HEAP_SYNC_FIRST=1`; off by default).
pub(super) fn heap_sync_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HEAP_SYNC_FIRST"))
}

/// Since the last frame line, with [`heap_sync_first`]: submissions whose
/// round of the heaps' records was begun first, and those that began
/// another after a wait for flights.
pub(super) static HEAP_SYNC_FIRST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Counts into [`SPLIT`].
pub(super) struct Split(pub(super) std::cell::Cell<std::time::Instant>);

impl Split {
    pub(super) fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()))
    }

    /// Nanoseconds since the last part.
    pub(super) fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    pub(super) fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        SPLIT[i].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The split of the submitting thread's work, per frame, for the frame-rate
/// line, in every build.
pub(super) fn submit_split_line(frames: f64) {
    let ms: [f64; 16] = std::array::from_fn(|i| SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
    let f: [f64; 4] = std::array::from_fn(|i| FLUSHES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let after = AFTER_SEND.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
    let all: f64 = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15].iter().map(|&i| ms[i]).sum();
    if all + after <= 0.0 {
        return;
    }
    tracing::info!(
        "preparing per frame, the submitting thread: {all:.1} ms in its submissions: {:.1} asking the write watch ({:.1} of them \
         finding what to ask), {:.1} putting the title's bytes under flights' writes, {:.1} in the lists' steps (refreshes {:.1} \
         in {:.0} flushes of {:.0}, {:.0} of them dropped unrun: the copy already holds what they would bring, {:.0} on several \
         threads, {:.1} one at a time in {:.0} before shader writes; copies and fills {:.1}, the refreshes before copies \
         among them), {:.1} snapshots, {:.1} for copies \
         in the card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} waiting for the \
         submission lock, {:.1} planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is \
         swept; at the end {:.1} waiting for the heaps' records; after the sending {after:.1} (the flight noted, landed lists \
         reset and given back)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
    );
    join::line(frames);
    fast::line(frames);
    if closed_front_enabled() {
        let [close_ns, hits, misses, join_ns] =
            std::array::from_fn(|i| CLOSED_FRONT[i].swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::info!(
            "closed-list refresh plans per frame (VICTORY_CLOSED_FRONT=1): {:.3} ms building at close, \
             {hits:.1} submissions reused, {misses:.1} fell back, {:.3} ms gathering and joining hits",
            close_ns / 1e6,
            join_ns / 1e6
        );
    }
    let (inline, kept) = crate::shadow::wide_join_inline_counts();
    if inline + kept > 0 {
        tracing::info!(
            "joined pairs per frame (VICTORY_WIDE_JOIN_INLINE=1): {:.1} run by the submitting thread (no kept thread had \
             started), {:.1} started by a kept thread",
            inline as f64 / frames,
            kept as f64 / frames
        );
    }
    let [first, again] = [0, 1].map(|i| HEAP_SYNC_FIRST[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if first + again > 0.0 {
        tracing::info!(
            "the heaps' records begun as a submission took the lock, per frame (VICTORY_HEAP_SYNC_FIRST=1): {first:.1}, and \
             {again:.1} begun again after a wait for flights"
        );
    }
    if card_record_sender_on() {
        tracing::info!("{}", card_sender_line(frames));
    }
    if submit_split_on() {
        let s: [f64; 12] = std::array::from_fn(|i| CARD_SUB_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
        let st: [f64; 10] = std::array::from_fn(|i| STEPS_SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
        tracing::info!(
            "submit sub-split per frame (VICTORY_SUBMIT_SPLIT=1): card_dirty {:.2} ms, send_take {:.2} ms, card_sync {:.2} ms, \
             card_check {:.2} ms, front_plan {:.2} ms, fill {:.2} ms, copy_run {:.2} ms, pin_bop {:.2} ms, promote {:.2} ms | front_cpu(all threads): \
             clean {:.2}, update {:.2}, tex {:.2} ms",
            s[0],
            s[1],
            s[2],
            s[3],
            s[4],
            s[5],
            s[6],
            s[11],
            s[7],
            s[8],
            s[9],
            s[10],
        );
        tracing::info!(
            "steps/update sub-split per frame (VICTORY_SUBMIT_SPLIT=1): kept_cnt {:.2}, step_ref {:.2}, step_gw {:.2}, step_oth {:.2}, \
             prelude {:.2}, post_steps {:.2} ms | update_cpu(all threads): writes_named {:.2}, walk_parts {:.2}, copy_map {:.2}, word_diff {:.2} ms",
            st[0],
            st[1],
            st[2],
            st[3],
            st[4],
            st[5],
            st[6],
            st[7],
            st[8],
            st[9],
        );
        fast::refresh_split_line(frames);
        crate::watch::ask_split_line(frames);
        let cs = [0, 1, 2, 3].map(|i| CARD_CLOCK_SPLIT[i].swap(0, Ordering::Relaxed));
        tracing::info!(
            "card idle bubbles (VICTORY_SUBMIT_SPLIT=1): {:.1} stretches/f, max {:.2} ms, after_present {:.2} ms ({:.2}/f)",
            cs[0] as f64 / frames,
            cs[1] as f64 / 1000.0,
            cs[2] as f64 / (1000.0 * frames),
            cs[3] as f64 / frames,
        );
    }
    if gpu_phase_time_on() {
        let freq = GPU_PHASE_FREQ.load(Ordering::Relaxed);
        if freq > 0 {
            let ms = |i: usize| GPU_PHASE_TICKS[i].swap(0, Ordering::Relaxed) as f64 * 1000.0 / (freq as f64 * frames);
            let n_sync = GPU_PHASE_TICKS[4].swap(0, Ordering::Relaxed) as f64 / frames;
            let n_gap = GPU_PHASE_TICKS[5].swap(0, Ordering::Relaxed) as f64 / frames;
            let n_chk = GPU_PHASE_TICKS[6].swap(0, Ordering::Relaxed) as f64 / frames;
            tracing::info!(
                "GPU phase timestamps per frame (VICTORY_GPU_PHASE_TIME=1): sync_copy {:.2} ms, sync_rehash {:.2} ms ({:.1}/f), title_between {:.2} ms ({:.1}/f), card_check {:.2} ms ({:.1}/f)",
                ms(0),
                ms(1),
                n_sync,
                ms(2),
                n_gap,
                ms(3),
                n_chk,
            );
        }
    }
}

/// More of the preparing, per frame, for the frame-rate line (diagnostics).
#[cfg(feature = "diagnostics")]
pub(super) fn split_line(frames: f64) {
    let e: Vec<f64> = crate::watch::early_asks().iter().map(|&n| n as f64 / frames).collect();
    let a: Vec<f64> = crate::watch::asks().iter().map(|&n| n as f64 / frames).collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let s: Vec<f64> = crate::shadow::send_stats().iter().map(|&n| n as f64 / frames).collect();
    if e[0] > 0.0 {
        tracing::info!(
            "asked early by a thread of its own per frame: {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
            e[0],
            e[1] / 1e3
        );
    }
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
pub(super) fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

pub(super) fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}
