//! Tracks guest virtual address ranges allocated with console GPU-read-only
//! protection (e.g., `0x8404`: `PAGE_READWRITE | PAGE_WRITECOMBINE |
//! GRAPHICS_EXECUTE_READ`, without any GPU-write bit).
//!
//! Because console hardware prevents shaders from writing these pages, mixed
//! host buffers that pack a GPU-read-only prefix (such as the title's placed
//! shader-visible descriptor heap at `0x10000..0x2610000`) alongside GPU-RW
//! skinning/dynamic pools can trim GPU-read-only sub-regions out of
//! `Shadow::gpu_writes` and skip `take_landed()` in `Shadow::take()`, while
//! keeping `word_runs()` dword-diff uploads and `descriptor::sync_heaps`
//! CPU-side mirroring fully active and keeping the GPU-RW tail fully tracked
//! in local VRAM.
//!
//! Controlled by `VICTORY_GPU_READONLY_SPLIT` (on by default; `=0` disables).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

static RANGES: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());
static NON_EMPTY: AtomicBool = AtomicBool::new(false);
static LOGGED: AtomicU64 = AtomicU64::new(0);

/// Whether GPU-read-only sub-region isolation is enabled
/// (`VICTORY_GPU_READONLY_SPLIT=0` disables).
#[inline]
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_READONLY_SPLIT").is_none_or(|v| v != "0"))
}

/// Marks `[start, start + len)` as GPU-read-only (`readonly == true`) or clears
/// any GPU-read-only marking over that range (`readonly == false`).
pub fn set_range(start: usize, len: usize, readonly: bool) {
    if len == 0 {
        return;
    }
    let end = start.saturating_add(len);
    if end <= start {
        return;
    }
    // Fast path: clearing when no GPU-RO ranges have ever been recorded.
    if !readonly && !NON_EMPTY.load(Ordering::Acquire) {
        return;
    }
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    if readonly {
        insert_merged(&mut ranges, start, end);
        NON_EMPTY.store(!ranges.is_empty(), Ordering::Release);
        let n = LOGGED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            let total_mb: usize = ranges.iter().map(|&(a, b)| b - a).sum::<usize>() >> 20;
            tracing::info!(
                start = format_args!("{start:#x}"),
                len_kb = len >> 10,
                regions = ranges.len(),
                total_mb,
                split_enabled = enabled(),
                "title memory marked GPU read-only (hybrid CPU-RO split)"
            );
        }
    } else {
        subtract_range(&mut ranges, start, end);
        NON_EMPTY.store(!ranges.is_empty(), Ordering::Release);
    }
}

fn insert_merged(ranges: &mut Vec<(usize, usize)>, mut start: usize, mut end: usize) {
    let mut out = Vec::with_capacity(ranges.len() + 1);
    let mut inserted = false;
    for &(a, b) in ranges.iter() {
        if b < start {
            out.push((a, b));
        } else if end < a {
            if !inserted {
                out.push((start, end));
                inserted = true;
            }
            out.push((a, b));
        } else {
            start = start.min(a);
            end = end.max(b);
        }
    }
    if !inserted {
        out.push((start, end));
    }
    *ranges = out;
}

fn subtract_range(ranges: &mut Vec<(usize, usize)>, start: usize, end: usize) {
    if ranges.is_empty() {
        return;
    }
    let mut out = Vec::with_capacity(ranges.len() + 1);
    for &(a, b) in ranges.iter() {
        if b <= start || a >= end {
            out.push((a, b));
        } else {
            if a < start {
                out.push((a, start));
            }
            if b > end {
                out.push((end, b));
            }
        }
    }
    *ranges = out;
}

/// Returns `true` if `[from, to)` overlaps any tracked GPU-read-only range.
#[inline]
pub(crate) fn overlaps(from: usize, to: usize) -> bool {
    if from >= to || !NON_EMPTY.load(Ordering::Acquire) {
        return false;
    }
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    let idx = ranges.partition_point(|&(_, b)| b <= from);
    ranges.get(idx).is_some_and(|&(a, _)| a < to)
}

/// Returns `true` if `[from, to)` lies completely inside a single tracked
/// GPU-read-only range.
#[inline]
pub(crate) fn covers_whole(from: usize, to: usize) -> bool {
    if from >= to || !NON_EMPTY.load(Ordering::Acquire) {
        return false;
    }
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    let idx = ranges.partition_point(|&(_, b)| b <= from);
    ranges.get(idx).is_some_and(|&(a, b)| a <= from && b >= to)
}

/// Returns the sub-ranges of `[from, to)` that are NOT GPU-read-only (i.e.
/// potentially GPU-writable), in ascending address order.
pub(crate) fn writable_parts(from: usize, to: usize) -> Vec<(usize, usize)> {
    if from >= to {
        return Vec::new();
    }
    if !NON_EMPTY.load(Ordering::Acquire) {
        return vec![(from, to)];
    }
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    writable_parts_in(&ranges, from, to)
}

fn writable_parts_in(ranges: &[(usize, usize)], from: usize, to: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut cur = from;
    let mut idx = ranges.partition_point(|&(_, b)| b <= from);
    while cur < to {
        let Some(&(a, b)) = ranges.get(idx) else {
            out.push((cur, to));
            break;
        };
        if a >= to {
            out.push((cur, to));
            break;
        }
        if a > cur {
            out.push((cur, a));
        }
        cur = b.max(cur);
        idx += 1;
    }
    out
}

/// Splits `[from, to)` into contiguous `(start, end, is_gpu_readonly)` runs in
/// ascending address order.
pub(crate) fn split_runs(from: usize, to: usize) -> Vec<(usize, usize, bool)> {
    if from >= to {
        return Vec::new();
    }
    if !NON_EMPTY.load(Ordering::Acquire) {
        return vec![(from, to, false)];
    }
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    split_runs_in(&ranges, from, to)
}

fn split_runs_in(ranges: &[(usize, usize)], from: usize, to: usize) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::new();
    let mut cur = from;
    let mut idx = ranges.partition_point(|&(_, b)| b <= from);
    while cur < to {
        let Some(&(a, b)) = ranges.get(idx) else {
            out.push((cur, to, false));
            break;
        };
        if a >= to {
            out.push((cur, to, false));
            break;
        }
        if a > cur {
            out.push((cur, a, false));
        }
        let ro_start = cur.max(a);
        let ro_end = to.min(b);
        if ro_start < ro_end {
            out.push((ro_start, ro_end, true));
        }
        cur = ro_end;
        idx += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_subtract_and_split_mixed_pool_ranges() {
        let mut ranges = Vec::new();
        // Simulated 174 MiB pool at 0x00b1_0000..0x0b91_0000 with a 27 MiB
        // GPU-read-only constant ring at the front.
        let pool_start = 0x00b1_0000usize;
        let ro_len = 27 << 20;
        let rw_len = 147 << 20;
        let pool_end = pool_start + ro_len + rw_len;

        insert_merged(&mut ranges, pool_start, pool_start + (16 << 20));
        insert_merged(&mut ranges, pool_start + (16 << 20), pool_start + ro_len);
        assert_eq!(ranges, vec![(pool_start, pool_start + ro_len)]);

        // Trimming GPU writes across the full 174 MiB pool keeps only the 147 MiB GPU-RW tail.
        assert_eq!(
            writable_parts_in(&ranges, pool_start, pool_end),
            vec![(pool_start + ro_len, pool_end)]
        );
        // A range wholly inside the 27 MiB constant ring produces zero GPU-writable parts.
        assert!(writable_parts_in(&ranges, pool_start + 0x1000, pool_start + 0x8000).is_empty());

        // Splitting a refresh spanning the 27 MiB / 147 MiB boundary separates RO and RW halves.
        assert_eq!(
            split_runs_in(&ranges, pool_start + ro_len - 0x4000, pool_start + ro_len + 0x4000),
            vec![
                (pool_start + ro_len - 0x4000, pool_start + ro_len, true),
                (pool_start + ro_len, pool_start + ro_len + 0x4000, false),
            ]
        );

        // Re-protecting a sub-range as GPU-RW carves a hole cleanly.
        subtract_range(&mut ranges, pool_start + (8 << 20), pool_start + (12 << 20));
        assert_eq!(
            ranges,
            vec![
                (pool_start, pool_start + (8 << 20)),
                (pool_start + (12 << 20), pool_start + ro_len),
            ]
        );
        assert_eq!(
            writable_parts_in(&ranges, pool_start, pool_start + ro_len),
            vec![(pool_start + (8 << 20), pool_start + (12 << 20))]
        );
    }

    #[test]
    fn global_range_lifecycle_tracks_and_clears() {
        // Use a dedicated high dummy address outside any test allocations.
        let base = 0x7a00_0000_0000usize;
        set_range(base, 0x20_0000, true);
        assert!(overlaps(base, base + 0x40_0000));
        assert!(covers_whole(base + 0x1000, base + 0x10_0000));
        assert!(!covers_whole(base, base + 0x30_0000));
        assert_eq!(writable_parts(base, base + 0x30_0000), vec![(base + 0x20_0000, base + 0x30_0000)]);

        set_range(base, 0x20_0000, false);
        assert!(!overlaps(base, base + 0x40_0000));
        assert!(!covers_whole(base + 0x1000, base + 0x10_0000));
        assert_eq!(writable_parts(base, base + 0x30_0000), vec![(base, base + 0x30_0000)]);
    }
}
