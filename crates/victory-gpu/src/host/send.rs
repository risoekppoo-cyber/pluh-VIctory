//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if on_card() {
        256 << 20
    } else if crate::residency::limited_host_ram() {
        if super::residency_pool() && !crate::residency::critical_commit() {
            256 << 20
        } else {
            192 << 20
        }
    } else {
        512 << 20
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

/// Rounds a submission upload buffer request: powers of two up to 16 MiB
/// (minimum 8 MiB so 1–8 MiB submissions share one reusable bucket without
/// fragmenting), then 8 MiB steps above 16 MiB so a 33 MiB frame allocates
/// 40 MiB instead of jumping to 64 MiB.
fn round_send_size_for(size: u64, pooled: bool) -> u64 {
    let min = if pooled { 4 << 20 } else { 8 << 20 };
    const STEP_THRESHOLD: u64 = 16 << 20;
    const STEP: u64 = 8 << 20;
    if size <= STEP_THRESHOLD {
        size.max(min).next_power_of_two()
    } else {
        size.next_multiple_of(STEP)
    }
}

fn round_send_size(size: u64) -> u64 {
    round_send_size_for(size, super::residency_pool())
}

/// Returns indices (in descending order for safe `swap_remove`) to drop from a
/// spare pool of `sizes` so total kept bytes stay `<= keep` while retaining the
/// largest working-set buffers that fit within `keep`.
fn trim_drop_indices(sizes: &[u64], keep: u64) -> Vec<usize> {
    if keep == 0 {
        return (0..sizes.len()).rev().collect();
    }
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by(|&a, &b| sizes[b].cmp(&sizes[a]).then_with(|| a.cmp(&b)));
    let mut kept_bytes = 0u64;
    let mut drop_indices = Vec::new();
    for idx in order {
        let s = sizes[idx];
        if kept_bytes + s <= keep {
            kept_bytes += s;
        } else {
            drop_indices.push(idx);
        }
    }
    drop_indices.sort_unstable_by(|a, b| b.cmp(a));
    drop_indices
}

/// MRU eviction for `VICTORY_RESIDENCY_POOL=1`: keeps the most recently returned
/// working-set buffers (at the back of `spare`) up to `keep` bytes and caps
/// oversized (> 24 MiB) spike buffers at 1 so loading-screen spikes cannot starve
/// the 17+ per-frame steady-state buffers.
fn trim_drop_indices_mru(sizes: &[u64], keep: u64) -> Vec<usize> {
    if keep == 0 {
        return (0..sizes.len()).rev().collect();
    }
    const SPIKE: u64 = 24 << 20;
    let mut kept_bytes = 0u64;
    let mut kept_spikes = 0usize;
    let mut drop_indices = Vec::new();
    // Walk from newest (back) to oldest (front) so active working-set buffers stay warm.
    for idx in (0..sizes.len()).rev() {
        let s = sizes[idx];
        let is_spike = s > SPIKE;
        if (!is_spike || kept_spikes == 0) && kept_bytes + s <= keep {
            kept_bytes += s;
            if is_spike {
                kept_spikes += 1;
            }
        } else {
            drop_indices.push(idx);
        }
    }
    // Already in descending order because we iterated `rev()`.
    drop_indices
}

fn trim_spare_vec(spare: &mut Vec<Memory>, keep: u64) -> Vec<Memory> {
    if keep == 0 {
        return std::mem::take(spare);
    }
    let total: u64 = spare.iter().map(|m| m.size).sum();
    if total <= keep {
        return Vec::new();
    }
    let sizes: Vec<u64> = spare.iter().map(|m| m.size).collect();
    let indices = if super::residency_pool() {
        trim_drop_indices_mru(&sizes, keep)
    } else {
        trim_drop_indices(&sizes, keep)
    };
    let mut dropped = Vec::new();
    for idx in indices {
        dropped.push(spare.swap_remove(idx));
    }
    dropped
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    let size = round_send_size(size);
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let dropped = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(memory);
        trim_spare_vec(&mut spare, kept())
    };
    drop(dropped);
}

/// Drops excess spare upload buffers until at most `keep` bytes remain,
/// retaining the largest working-set buffers that fit within `keep`.
pub(super) fn trim_to(keep: u64) {
    let dropped = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        trim_spare_vec(&mut spare, keep)
    };
    drop(dropped);
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Deferred byte-copy & scatter-word work planned by [`plan`] so `card_before`
/// can overlap `send` CPU->BAR copies with `card_sync`, `card_check`, and
/// `HostList::record_prelude` D3D12 command recording in a single parallel wave.
pub(super) struct SendWork {
    began: std::time::Instant,
    /// `(copy_idx, range_start, range_end, from_base, dst_ptr)` for scatter-word chunks.
    scatter: Vec<(usize, usize, usize, usize, usize)>,
    /// Flat list of `(src, dst, len)` byte-copy slices.
    slices: Vec<(usize, usize, usize)>,
    /// Index ranges into `slices`, ~256 KiB per group.
    groups: Vec<(usize, usize)>,
    total_move_bytes: usize,
    total_moves: u64,
    total_words: u64,
}

impl SendWork {
    pub(super) fn jobs(&self) -> usize {
        self.scatter.len() + self.groups.len()
    }

    pub(super) fn run_job(&self, i: usize, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) {
        if i < self.scatter.len() {
            let (ci, r0, r1, from, to) = self.scatter[i];
            let ranges = &dirty[ci].1[r0..r1];
            let mut to = to as *mut [u32; 2];
            for &(a, b) in ranges.iter().filter(|r| short(r.0, r.1 - r.0)) {
                for offset in (a..b).step_by(4) {
                    // SAFETY: inside `shadow.card_data()` and disjoint slice of `memory.data`.
                    unsafe {
                        let word = ((from + offset) as *const u32).read_unaligned();
                        to.write([offset as u32, word]);
                        to = to.add(1);
                    }
                }
            }
        } else {
            let (a, b) = self.groups[i - self.scatter.len()];
            for &(src, dst, len) in &self.slices[a..b] {
                // SAFETY: disjoint CPU shadow -> send buffer slices.
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
            }
        }
    }

    pub(super) fn run_all(&self, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) {
        let n = self.jobs();
        if n == 1 {
            self.run_job(0, dirty);
        } else if n > 1 {
            crate::land::each_under(n, &|i| self.run_job(i, dirty));
        }
        self.finish();
    }

    pub(super) fn finish(&self) {
        STATS[0].fetch_add(self.total_move_bytes as u64, Ordering::Relaxed);
        STATS[1].fetch_add(self.total_moves, Ordering::Relaxed);
        STATS[2].fetch_add(self.total_words, Ordering::Relaxed);
        STATS[3].fetch_add(self.began.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Plans all send-buffer offsets and copy/scatter jobs WITHOUT executing the
/// byte copies yet (`VICTORY_SUBMIT_FAST=1`), allowing callers to overlap CPU
/// copies into `Own::memory.data` with D3D12 command-list recording (which only
/// reads `Own::copies` and `Own::memory.buffer`).
pub(super) fn plan(
    host: &Host,
    dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
) -> Option<(Own, SendWork)> {
    let began = std::time::Instant::now();
    pass(host)?;
    let is_short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let mut work_plan: Vec<(usize, usize, usize, u64)> = Vec::new();
    for (ci, (_, ranges)) in dirty.iter().enumerate() {
        let mut runs = Vec::new();
        let mut words = 0usize;
        const FAST_RUNS_AT_A_TIME: usize = 512;
        if ranges.len() > FAST_RUNS_AT_A_TIME {
            let mut chunk_start = 0usize;
            let mut chunk_words = 0usize;
            let mut chunk_word_off = 0usize;
            for (ri, &(a, b)) in ranges.iter().enumerate() {
                let len = b - a;
                if is_short(&(a, b)) {
                    let w = len / 4;
                    words += w;
                    chunk_words += w;
                } else {
                    runs.push((a, at, len));
                    at += (len as u64).next_multiple_of(16);
                }
                if ri + 1 - chunk_start == FAST_RUNS_AT_A_TIME || ri + 1 == ranges.len() {
                    if chunk_words > 0 {
                        work_plan.push((ci, chunk_start, ri + 1, (chunk_word_off * 8) as u64));
                        chunk_word_off += chunk_words;
                        chunk_words = 0;
                    }
                    chunk_start = ri + 1;
                }
            }
        } else {
            for &(a, b) in ranges {
                let len = b - a;
                if is_short(&(a, b)) {
                    words += len / 4;
                } else {
                    runs.push((a, at, len));
                    at += (len as u64).next_multiple_of(16);
                }
            }
            if words > 0 {
                work_plan.push((ci, 0, ranges.len(), 0));
            }
        }
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    const COPY_PART: usize = 256 << 10;
    let mut slices: Vec<(usize, usize, usize)> = Vec::new();
    let mut groups: Vec<(usize, usize)> = Vec::new();
    let mut total_move_bytes = 0usize;
    let mut total_moves = 0u64;
    let mut group_start = 0usize;
    let mut group_bytes = 0usize;
    for ((shadow, _), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        total_moves += copy.runs.len() as u64;
        for &(a, to_off, len) in &copy.runs {
            total_move_bytes += len;
            let src = from + a;
            let dst = memory.data + to_off as usize;
            let mut off = 0usize;
            while off < len {
                let n = (COPY_PART - group_bytes).min(len - off);
                slices.push((src + off, dst + off, n));
                off += n;
                group_bytes += n;
                if group_bytes >= COPY_PART {
                    groups.push((group_start, slices.len()));
                    group_start = slices.len();
                    group_bytes = 0;
                }
            }
        }
    }
    if group_start < slices.len() {
        groups.push((group_start, slices.len()));
    }
    let mut scatter = Vec::with_capacity(work_plan.len());
    for (ci, r0, r1, rel_off) in work_plan {
        let (shadow, _) = &dirty[ci];
        let copy = &copies[ci];
        let from = shadow.card_data() as usize;
        let to = memory.data + copy.pairs.0 as usize + rel_off as usize;
        scatter.push((ci, r0, r1, from, to));
    }
    let total_words: u64 = copies.iter().map(|c| u64::from(c.pairs.1)).sum();
    Some((
        Own { memory, copies },
        SendWork {
            began,
            scatter,
            slices,
            groups,
            total_move_bytes,
            total_moves,
            total_words,
        },
    ))
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    let fast = super::submit_fast();
    // Under `submit_fast()`, record `(copy_idx, range_start, range_end, pair_byte_offset)`
    // during the first pass so large scatter arrays are never rescanned just to split chunks.
    let mut work_plan: Vec<(usize, usize, usize, u64)> = Vec::new();
    for (ci, (_, ranges)) in dirty.iter().enumerate() {
        let mut runs = Vec::new();
        let mut words = 0usize;
        if fast && ranges.len() > RUNS_AT_A_TIME {
            let mut chunk_start = 0usize;
            let mut chunk_words = 0usize;
            let mut chunk_word_off = 0usize;
            for (ri, &(a, b)) in ranges.iter().enumerate() {
                let len = b - a;
                if short(&(a, b)) {
                    let w = len / 4;
                    words += w;
                    chunk_words += w;
                } else {
                    runs.push((a, at, len));
                    at += (len as u64).next_multiple_of(16);
                }
                if ri + 1 - chunk_start == RUNS_AT_A_TIME || ri + 1 == ranges.len() {
                    if chunk_words > 0 {
                        work_plan.push((ci, chunk_start, ri + 1, (chunk_word_off * 8) as u64));
                        chunk_word_off += chunk_words;
                        chunk_words = 0;
                    }
                    chunk_start = ri + 1;
                }
            }
        } else {
            for &(a, b) in ranges {
                let len = b - a;
                if short(&(a, b)) {
                    words += len / 4;
                } else {
                    runs.push((a, at, len));
                    at += (len as u64).next_multiple_of(16);
                }
            }
            if fast && words > 0 {
                work_plan.push((ci, 0, ranges.len(), 0));
            }
        }
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::with_capacity(if fast { work_plan.len() } else { dirty.len() });
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        if fast || copy.pairs.1 == 0 {
            continue;
        }
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        if ranges.len() <= RUNS_AT_A_TIME {
            work.push((from, ranges, to));
        } else {
            for chunk in ranges.chunks(RUNS_AT_A_TIME) {
                let words: usize = chunk.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
                if words > 0 {
                    work.push((from, chunk, to));
                    to += words * 8;
                }
            }
        }
    }
    if fast {
        for (ci, r0, r1, rel_off) in work_plan {
            let (shadow, ranges) = &dirty[ci];
            let copy = &copies[ci];
            let from = shadow.card_data() as usize;
            let to = memory.data + copy.pairs.0 as usize + rel_off as usize;
            work.push((from, &ranges[r0..r1], to));
        }
    }
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    let total_move_bytes: usize = moves.iter().map(|m| m.2).sum();
    let total_moves = moves.len() as u64;
    let total_words: u64 = copies.iter().map(|c| u64::from(c.pairs.1)).sum();
    if super::submit_fast() {
        const COPY_PART: usize = 256 << 10;
        let mut slices: Vec<(usize, usize, usize)> = Vec::with_capacity(moves.len());
        let mut groups: Vec<(usize, usize)> = Vec::new();
        if total_move_bytes >= COPY_PART || (!work.is_empty() && !moves.is_empty()) {
            let mut group_start = 0usize;
            let mut group_bytes = 0usize;
            for (src, dst, len) in moves {
                let mut off = 0usize;
                while off < len {
                    let n = (COPY_PART - group_bytes).min(len - off);
                    slices.push((src + off, dst + off, n));
                    off += n;
                    group_bytes += n;
                    if group_bytes >= COPY_PART {
                        groups.push((group_start, slices.len()));
                        group_start = slices.len();
                        group_bytes = 0;
                    }
                }
            }
            if group_start < slices.len() {
                groups.push((group_start, slices.len()));
            }
            let n_work = work.len();
            let total_jobs = n_work + groups.len();
            let job = |i: usize| {
                if i < n_work {
                    one(i);
                } else {
                    let (a, b) = groups[i - n_work];
                    for &(src, dst, len) in &slices[a..b] {
                        // SAFETY: caller's disjoint CPU side -> send buffer ranges.
                        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                    }
                }
            };
            if total_jobs <= 1 {
                if total_jobs == 1 {
                    job(0);
                }
            } else {
                crate::land::each_under(total_jobs, &job);
            }
        } else {
            if work.len() <= 1 {
                if work.len() == 1 {
                    one(0);
                }
            } else {
                crate::land::each_under(work.len(), &one);
            }
            for (src, dst, len) in moves {
                // SAFETY: caller's disjoint CPU side -> send buffer ranges.
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
            }
        }
    } else {
        crate::land::each_under(work.len(), &one);
        crate::shadow::copy_all(moves);
    }
    STATS[0].fetch_add(total_move_bytes as u64, Ordering::Relaxed);
    STATS[1].fetch_add(total_moves, Ordering::Relaxed);
    STATS[2].fetch_add(total_words, Ordering::Relaxed);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies })
}

impl Own {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let hashed = |i: usize| dirty[i].0.card_meta().is_some_and(|(before, _)| before.is_some());
        // SAFETY: the caller's.
        unsafe { self.sends().record(host, list, dirty, looked, hashed) }
    }

    /// [`Sends::finish_to_common`], with whether each copy has a "before"
    /// read from it now.
    ///
    /// # Safety
    /// An open command list right after [`Own::record`] and its rehash passes.
    pub(super) unsafe fn finish_to_common(
        &self,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        zeroed: &[*mut std::ffi::c_void],
    ) {
        let hashed = |i: usize| dirty[i].0.card_meta().is_some_and(|(before, _)| before.is_some());
        // SAFETY: the caller's.
        unsafe { self.sends().finish_to_common(list, dirty, zeroed, hashed) }
    }

    /// What recording the sends takes: the memory's buffer and where in it
    /// each copy's sends lie.
    pub(super) fn sends(&self) -> Sends<'_> {
        Sends {
            buffer: &self.memory.buffer,
            copies: &self.copies,
        }
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }

    /// The memory, to be kept until the submission has run, and what
    /// recording its sends takes, for another thread
    /// (`VICTORY_CARD_RECORD_SENDER=1`): the bytes are in the memory already
    /// when this is called, the layout only says where.
    pub(super) fn into_parts(self) -> (Memory, Layout) {
        let layout = Layout {
            buffer: self.memory.buffer.clone(),
            copies: self.copies,
        };
        (self.memory, layout)
    }
}

/// Where a submission's sends lie in its memory ([`Own::into_parts`]), owned:
/// no mapping, nothing to write. The memory itself stays with the plan.
pub(super) struct Layout {
    buffer: ID3D12Resource,
    copies: Vec<Copy>,
}

// SAFETY: a D3D12 object (free-threaded) and plain offsets.
unsafe impl Send for Layout {}

impl Layout {
    pub(super) fn sends(&self) -> Sends<'_> {
        Sends {
            buffer: &self.buffer,
            copies: &self.copies,
        }
    }
}

/// What recording a submission's sends takes, borrowed from an [`Own`] or a
/// [`Layout`].
#[derive(Clone, Copy)]
pub(super) struct Sends<'a> {
    buffer: &'a ID3D12Resource,
    copies: &'a [Copy],
}

impl Sends<'_> {
    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those `hashed` says have
    /// a "before" (by their index in `dirty`) are left readable by compute
    /// shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
        hashed: impl Fn(usize) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        for (i, ((shadow, _), copy)) in dirty.iter().zip(self.copies).enumerate() {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, self.buffer, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = hashed(i);
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.buffer.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer_gpu());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// Transitions every buffer touched by [`Sends::record`] (or `zeroed`)
    /// back to `D3D12_RESOURCE_STATE_COMMON` so `card_sync` can be submitted
    /// in the same `ExecuteCommandLists` batch as the submission's lists
    /// (`VICTORY_SYNC_JOIN=1`). `hashed` as for [`Sends::record`].
    ///
    /// # Safety
    /// An open command list right after [`Sends::record`] and its rehash passes.
    pub(super) unsafe fn finish_to_common(
        self,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        zeroed: &[*mut std::ffi::c_void],
        hashed: impl Fn(usize) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let common = D3D12_RESOURCE_STATE_COMMON;
        let mut to_common = Vec::new();
        let mut seen: Vec<*mut std::ffi::c_void> = Vec::new();
        for (i, ((shadow, _), copy)) in dirty.iter().zip(self.copies).enumerate() {
            let raw = shadow.buffer.as_raw();
            if seen.contains(&raw) {
                continue;
            }
            let was_zeroed = zeroed.contains(&raw);
            let mut state = (was_zeroed || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                state = Some(write);
            }
            let hashed = hashed(i);
            if hashed && (!copy.runs.is_empty() || copy.pairs.1 > 0 || was_zeroed) {
                state = Some(read);
            }
            if let Some(s) = state {
                seen.push(raw);
                to_common.push(transition(&shadow.buffer, s, common));
            }
        }
        if !to_common.is_empty() {
            // SAFETY: open list; every buffer is in its exact tracked end state `s`.
            unsafe { list.ResourceBarrier(&to_common) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn send_buffer_size_rounds_by_8_mib_above_16_mib() {
        assert_eq!(round_send_size(0), 8 << 20);
        assert_eq!(round_send_size(256 << 10), 8 << 20);
        assert_eq!(round_send_size(5 << 20), 8 << 20);
        assert_eq!(round_send_size(8 << 20), 8 << 20);
        assert_eq!(round_send_size((8 << 20) + 1), 16 << 20);
        assert_eq!(round_send_size(16 << 20), 16 << 20);
        assert_eq!(round_send_size((16 << 20) + 1), 24 << 20);
        assert_eq!(round_send_size(32 << 20), 32 << 20);
        assert_eq!(round_send_size(33 << 20), 40 << 20);
        assert_eq!(round_send_size(48 << 20), 48 << 20);
        assert_eq!(round_send_size(49 << 20), 56 << 20);
        assert_eq!(round_send_size(64 << 20), 64 << 20);
        // Pooled mode (VICTORY_RESIDENCY_POOL=1): 4 MiB minimum bucket.
        assert_eq!(round_send_size_for(0, true), 4 << 20);
        assert_eq!(round_send_size_for(256 << 10, true), 4 << 20);
        assert_eq!(round_send_size_for((4 << 20) + 1, true), 8 << 20);
        assert_eq!(round_send_size_for(8 << 20, true), 8 << 20);
        assert_eq!(round_send_size_for((16 << 20) + 1, true), 24 << 20);
    }

    #[test]
    fn trim_mru_drops_stale_spike_buffers_and_keeps_active_working_set() {
        let mib = 1u64 << 20;
        // Oldest entries (front): four 64 MiB loading spikes. Newest (back): active 4/8/16 MiB buffers.
        let mut sizes = vec![64 * mib, 64 * mib, 64 * mib, 64 * mib, 16 * mib, 8 * mib, 4 * mib, 4 * mib];
        let drops = trim_drop_indices_mru(&sizes, 128 * mib);
        for idx in drops {
            sizes.swap_remove(idx);
        }
        sizes.sort_unstable();
        // Keeps all four active working-set buffers (32 MiB) plus at most one 64 MiB spike (total 96 MiB <= 128 MiB).
        assert_eq!(sizes, vec![4 * mib, 4 * mib, 8 * mib, 16 * mib, 64 * mib]);
    }

    #[test]
    fn trim_to_retains_largest_buffer_within_budget() {
        let mib = 1u64 << 20;
        let apply = |sizes: &[u64], keep: u64| -> Vec<u64> {
            let mut v = sizes.to_vec();
            for idx in trim_drop_indices(&v, keep) {
                v.swap_remove(idx);
            }
            v.sort_unstable();
            v
        };

        // Warm 40 MiB + 8 MiB survive a 48 MiB budget; only 16 MiB is dropped.
        assert_eq!(
            apply(&[8 * mib, 16 * mib, 40 * mib], 48 * mib),
            vec![8 * mib, 40 * mib]
        );
        // Oversized 64 MiB spike buffer is dropped while 40 MiB + 8 MiB survive.
        assert_eq!(
            apply(&[64 * mib, 40 * mib, 16 * mib, 8 * mib], 48 * mib),
            vec![8 * mib, 40 * mib]
        );
        // Two relay frames (32 + 16 MiB) fit in 48 MiB; extra 16 + 8 MiB drop.
        assert_eq!(
            apply(&[32 * mib, 16 * mib, 16 * mib, 8 * mib], 48 * mib),
            vec![16 * mib, 32 * mib]
        );
        // Emergency trim (keep == 0) drops everything.
        assert!(apply(&[40 * mib, 16 * mib, 8 * mib], 0).is_empty());
    }
}
