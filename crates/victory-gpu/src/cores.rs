//! Which processors our own threads run on, where a processor has two kinds
//! of cores. `cpu_sets` and `keep_on_fast_cores` are fxceless/victory-fork's
//! (`framelog.rs`, commit 0b0074e0, GPL-3.0-or-later, as this).

/// The system's processor sets of group 0: each one's id and its efficiency
/// class (higher is faster).
fn cpu_sets() -> Vec<(u32, u8)> {
    use windows_sys::Win32::System::SystemInformation::{GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0) };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes, aligned for the records.
    let ok = unsafe { GetSystemCpuSetInformation(buffer.as_mut_ptr().cast(), bytes, &mut bytes, GetCurrentProcess(), 0) };
    let mut sets = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe { &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>()) };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0 {
            sets.push((set.Id, set.EfficiencyClass));
        }
        at += info.Size as usize;
    }
    sets
}

/// The bytes of the last-level cache each processor set of group 0 shares,
/// by set id (none known: empty).
fn l3_of_sets() -> Vec<(u32, u32)> {
    use windows_sys::Win32::System::SystemInformation::{
        GetLogicalProcessorInformationEx, GetSystemCpuSetInformation, RelationCache,
        SYSTEM_CPU_SET_INFORMATION,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut bytes = 0u32;
    // SAFETY: a size query, then the call into a buffer of that size.
    unsafe { GetLogicalProcessorInformationEx(RelationCache, std::ptr::null_mut(), &mut bytes) };
    let mut buffer = vec![0u8; (bytes as usize).max(1)];
    // SAFETY: as above; the buffer holds `bytes` bytes.
    let ok = unsafe {
        GetLogicalProcessorInformationEx(RelationCache, buffer.as_mut_ptr().cast(), &mut bytes)
    };
    let by_processor = if ok != 0 {
        largest_caches(&buffer[..(bytes as usize).min(buffer.len())])
    } else {
        [0; 64]
    };
    // Processor indices to set ids.
    let mut bytes = 0u32;
    // SAFETY: as for `cpu_sets`.
    unsafe {
        GetSystemCpuSetInformation(std::ptr::null_mut(), 0, &mut bytes, GetCurrentProcess(), 0)
    };
    let mut buffer = vec![0u64; (bytes as usize).div_ceil(8).max(1)];
    // SAFETY: as above.
    let ok = unsafe {
        GetSystemCpuSetInformation(
            buffer.as_mut_ptr().cast(),
            bytes,
            &mut bytes,
            GetCurrentProcess(),
            0,
        )
    };
    let mut sizes = Vec::new();
    let mut at = 0usize;
    while ok != 0 && at + size_of::<SYSTEM_CPU_SET_INFORMATION>() <= bytes as usize {
        // SAFETY: a record inside the buffer; each says its own size.
        let info = unsafe {
            &*(buffer.as_ptr().cast::<u8>().add(at).cast::<SYSTEM_CPU_SET_INFORMATION>())
        };
        if info.Size == 0 {
            break;
        }
        // SAFETY: the record's type is CpuSet (the only one there is).
        let set = unsafe { &info.Anonymous.CpuSet };
        if set.Group == 0
            && let Some(&size) = by_processor.get(set.LogicalProcessorIndex as usize)
        {
            sizes.push((set.Id, size));
        }
        at += info.Size as usize;
    }
    sizes
}

/// The largest cache of each logical processor of group 0, by its index, of
/// the cache records `GetLogicalProcessorInformationEx` wrote. Each says its
/// own size, less than the structure's (whose union is as large as its
/// largest member): the last one, left out where a whole structure was
/// asked for (an L3 listed last with it), is read too.
fn largest_caches(records: &[u8]) -> [u32; 64] {
    use windows_sys::Win32::System::SystemInformation::{
        RelationCache, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };
    let mut by_processor = [0u32; 64];
    let mut at = 0usize;
    while let Some(rest) = records.get(at..).filter(|r| r.len() >= 8) {
        let size = u32::from_ne_bytes([rest[4], rest[5], rest[6], rest[7]]) as usize;
        if size == 0 || size > rest.len() {
            break;
        }
        // SAFETY: plain data, of which zeroes are a value.
        let mut info: SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX = unsafe { std::mem::zeroed() };
        // The record's own bytes; the rest of the structure stays zero.
        let n = size.min(size_of_val(&info));
        // SAFETY: `n` bytes inside both.
        unsafe { std::ptr::copy_nonoverlapping(rest.as_ptr(), (&raw mut info).cast::<u8>(), n) };
        if info.Relationship == RelationCache {
            // SAFETY: a cache record (asked for), with at least its first group mask.
            let cache = unsafe { &info.Anonymous.Cache };
            let mask = unsafe { cache.Anonymous.GroupMask };
            if mask.Group == 0 {
                for (p, size) in by_processor.iter_mut().enumerate() {
                    if mask.Mask >> p & 1 != 0 {
                        *size = (*size).max(cache.CacheSize);
                    }
                }
            }
        }
        at += size;
    }
    by_processor
}

/// Whether the cores of the largest last-level cache count as the fast
/// ones where all cores are of one class (`VICTORY_CACHE_CORES=0`: not).
/// On a processor with two core complexes of which one has the stacked cache
/// (Ryzen 7900X3D, 7950X3D, 9900X3D, 9950X3D) every core reports the same
/// efficiency class, so nothing was asked for: our threads ran on either
/// complex. Their work (compares, hashes, copies of tens of megabytes a
/// frame) is the kind the larger cache serves. Nothing changes on a processor
/// whose caches are all alike, or with two kinds of cores.
fn cache_cores() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CACHE_CORES").is_none_or(|v| v != "0"))
}

/// The sets of the fastest class, if there are slower ones too.
fn fast_by_class(sets: &[(u32, u8)]) -> Vec<u32> {
    let best = sets.iter().map(|c| c.1).max().unwrap_or(0);
    let fast: Vec<u32> = sets.iter().filter(|c| c.1 == best).map(|c| c.0).collect();
    if fast.len() == sets.len() { Vec::new() } else { fast }
}

/// The sets on the largest last-level cache (`l3`: bytes by set id), if
/// another one is smaller and the largest serves at least eight sets.
fn fast_by_cache(sets: &[(u32, u8)], l3: &[(u32, u32)]) -> Vec<u32> {
    let size = |id: u32| l3.iter().find(|s| s.0 == id).map_or(0, |s| s.1);
    let sizes: Vec<u32> = sets.iter().map(|s| size(s.0)).collect();
    let (Some(&most), Some(&least)) = (sizes.iter().max(), sizes.iter().min()) else {
        return Vec::new();
    };
    if least == 0 || least == most {
        return Vec::new();
    }
    let fast: Vec<u32> = sets.iter().filter(|s| size(s.0) == most).map(|s| s.0).collect();
    if fast.len() < 8 { Vec::new() } else { fast }
}

/// The fast sets: those of the fastest class if there are slower ones, else
/// those of the largest cache ([`cache_cores`]).
fn fast_of(sets: &[(u32, u8)]) -> Vec<u32> {
    let by_class = fast_by_class(sets);
    if !by_class.is_empty() || !cache_cores() {
        return by_class;
    }
    static L3: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    fast_by_cache(sets, L3.get_or_init(l3_of_sets))
}

/// `VICTORY_FAST_CORES`: 0: no thread asks; 1: the threads a frame waits for
/// one by one; 2 (the default): the threads they share their work with too;
/// 3: those that work beside the rest as well (lists translated, descriptors
/// made): more threads by then than the fast cores run at a time, while the
/// slow ones stood idle.
fn stage() -> u32 {
    static STAGE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *STAGE.get_or_init(|| std::env::var("VICTORY_FAST_CORES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2))
}

/// Asks the system to run the calling thread, which a frame waits for, on
/// the fast cores only, where the processor has two kinds. That fork's submit
/// thread was found on a slow one in 1,529 looks of 24,021. (A selection of
/// processors is a preference the scheduler keeps unless nothing of it is
/// free.) The title's threads are not asked for.
pub(crate) fn keep_on_fast_cores(what: &str) {
    ask(what, 1);
}

/// [`keep_on_fast_cores`] for one of the threads a submission's preparing or
/// a landing shares its work with.
pub(crate) fn keep_helper_on_fast_cores(what: &str) {
    ask(what, 2);
}

/// [`keep_on_fast_cores`] for the relay (`victory-relay`) and the late helper
/// (`victory-late-wait`), as each starts; with [`relay_raised`] they then take
/// the helpers' priority ([`Priority`]), else they stay as made.
pub(crate) fn keep_late_on_fast_cores(what: &str) {
    keep_on_fast_cores(what);
    if relay_raised() {
        let _ = Priority::new();
        tracing::info!(what, "the thread runs at the helpers' priority (VICTORY_RELAY_PRIORITY=1)");
    }
}

/// Whether the relay and the late helper take the helpers' priority as they
/// start (`VICTORY_RELAY_PRIORITY=1`; off by default), read once.
fn relay_raised() -> bool {
    #[cfg(test)]
    if let Some(forced) = tests::RELAY_FORCED.with(std::cell::Cell::get) {
        return forced;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RELAY_PRIORITY").is_some_and(|v| v == "1"))
}

/// [`keep_on_fast_cores`] for one of many threads whose work is ahead of what
/// a frame waits for.
pub(crate) fn keep_many_on_fast_cores(what: &str) {
    ask(what, 3);
}

/// A priority ladder by stage, over [`helper_priority`] (both default off,
/// `<n>` clamped to `-2..=2`): `VICTORY_LANE_PRIORITY=<n>` for the
/// submitting lane (`victory-submit`), the one serial thread a frame waits
/// on; `VICTORY_THIN_PRIORITY=<n>` for the list translators (`victory-list`),
/// whose work is ahead of the lane's. Returns the switch and the priority.
fn stage_priority(what: &str) -> Option<(&'static str, i32)> {
    fn read(switch: &str) -> Option<i32> {
        std::env::var(switch).ok()?.trim().parse::<i32>().ok().map(|p| p.clamp(-2, 2))
    }
    static LANE: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    static THIN: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    match what {
        "victory-submit" => LANE.get_or_init(|| read("VICTORY_LANE_PRIORITY")).map(|p| ("VICTORY_LANE_PRIORITY", p)),
        "victory-list" => THIN.get_or_init(|| read("VICTORY_THIN_PRIORITY")).map(|p| ("VICTORY_THIN_PRIORITY", p)),
        _ => None,
    }
}

/// Optional numeric priority override (`VICTORY_HELPER_PRIORITY=<n>`, clamped
/// to `-2..=2`) applied in [`ask`] when a thread registers its affinity.
fn helper_priority() -> Option<i32> {
    static PRIORITY: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *PRIORITY.get_or_init(|| {
        std::env::var("VICTORY_HELPER_PRIORITY")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .map(|p| p.clamp(-2, 2))
    })
}

fn ask(what: &str, from: u32) {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, SetThreadSelectedCpuSets};
    if let Some(priority) = helper_priority() {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::debug!(what, priority, set, "the thread's priority (VICTORY_HELPER_PRIORITY)");
    }
    if let Some((switch, priority)) = stage_priority(what) {
        // SAFETY: this thread's own priority.
        let set = unsafe { SetThreadPriority(GetCurrentThread(), priority) } != 0;
        tracing::info!(what, priority, set, switch, "the thread's own priority");
    }
    if stage() < from {
        return;
    }
    static FAST: std::sync::OnceLock<(Vec<u32>, usize)> = std::sync::OnceLock::new();
    let (fast, of) = FAST.get_or_init(|| {
        let sets = cpu_sets();
        (fast_of(&sets), sets.len())
    });
    // All alike (or nothing known): nothing to ask for.
    if fast.is_empty() {
        return;
    }
    // SAFETY: our own thread and a list of the system's own set ids.
    let ok = unsafe { SetThreadSelectedCpuSets(GetCurrentThread(), fast.as_ptr(), fast.len() as u32) };
    if ok == 0 {
        tracing::warn!(what, error = %std::io::Error::last_os_error(), "the thread could not be kept on the fast cores");
    } else {
        tracing::info!(what, fast = fast.len(), of, "the thread is kept on the fast cores (VICTORY_FAST_CORES=0: not)");
    }
}

/// Whether the threads the submitting thread waits for run at its priority
/// (`VICTORY_HELPER_PRIORITY`, on unless `0`; `VICTORY_AB` can flip it while
/// the title runs).
fn helpers_raised() -> bool {
    crate::toggled!("VICTORY_HELPER_PRIORITY")
}

/// A helper's priority ([`helpers_raised`]). [`Self::keep`] is called before
/// each piece of work; it asks the system only when the switch has changed.
pub(crate) struct Priority {
    applied: Option<bool>,
}

impl Priority {
    pub(crate) fn new() -> Self {
        let mut priority = Self { applied: None };
        priority.keep();
        priority
    }

    pub(crate) fn keep(&mut self) {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
        };
        let on = helpers_raised();
        if self.applied == Some(on) {
            return;
        }
        let priority = if on { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
        // SAFETY: our own thread.
        unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        self.applied = Some(on);
    }
}

/// Whether the machine has enough logical processors (> 8) to run busy-spin
/// helper waits and above-normal helper priorities without starving title
/// threads and Windows audio/input on 8-thread (e.g. 1-CCD SMT-off) CPUs.
pub(crate) fn spare_cpu_headroom() -> bool {
    static ROOM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ROOM.get_or_init(|| std::thread::available_parallelism().is_ok_and(|n| n.get() > 8))
}

/// Whether threads of ours whose work the submitting thread waits for run
/// above the title's threads (`VICTORY_HELPERS_HIGH=0/1`; defaults on with
/// more than 8 logical processors, off on 8 or fewer to avoid starving
/// title/OS threads): the refreshes' helpers, the pools of landing and of
/// the heaps' records, the thread of the heaps' records.
fn helpers_high() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_HELPERS_HIGH") {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_HELPERS_HIGH")
            .map_or_else(spare_cpu_headroom, |v| v != "0")
    })
}

/// Gives the calling thread, one of those [`helpers_high`] names, the
/// priority it says now (once, and again when `VICTORY_AB` changes it).
pub(crate) fn mind_helper_priority() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL,
    };
    thread_local! {
        static SET: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }
    let want = helpers_high();
    SET.with(|set| {
        if set.get() != Some(want) {
            set.set(Some(want));
            let priority = if want { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), priority) };
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority};

    thread_local! {
        /// [`relay_raised`] as a test sets it on its own thread (`None`: as
        /// the environment says).
        pub(super) static RELAY_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    /// The priority of a new thread after `start`, the relay's switch set as
    /// `on` on it.
    fn priority_after(on: bool, start: fn()) -> i32 {
        std::thread::spawn(move || {
            RELAY_FORCED.with(|f| f.set(Some(on)));
            start();
            // SAFETY: this thread's own priority.
            unsafe { GetThreadPriority(GetCurrentThread()) }
        })
        .join()
        .unwrap()
    }

    /// Off, a thread started as the relay and the late helper are keeps what
    /// [`keep_on_fast_cores`] alone leaves it at (normal, unless
    /// `VICTORY_HELPER_PRIORITY` names one); on, it has a helper's priority
    /// (above normal while the helpers are raised).
    #[test]
    fn the_relay_takes_the_helpers_priority_only_with_its_switch() {
        use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL};
        let relay = || keep_late_on_fast_cores("test-relay");
        let as_today = priority_after(false, || keep_on_fast_cores("test-relay"));
        let helper = priority_after(false, || {
            keep_on_fast_cores("test-helper");
            let _ = Priority::new();
        });
        assert_eq!(priority_after(false, relay), as_today, "off: as today");
        assert_eq!(priority_after(true, relay), helper, "on: the helpers' priority");
        if std::env::var_os("VICTORY_HELPER_PRIORITY").is_none() && std::env::var_os("VICTORY_AB").is_none() {
            assert_eq!(as_today, THREAD_PRIORITY_NORMAL);
            assert_eq!(helper, THREAD_PRIORITY_ABOVE_NORMAL);
        }
    }

    #[test]
    fn the_fast_cores_are_those_of_the_best_class_if_there_is_a_worse_one() {
        assert_eq!(fast_by_class(&[(256, 1), (257, 1), (258, 0)]), [256, 257]);
        assert!(fast_by_class(&[(256, 0), (257, 0)]).is_empty());
        assert!(fast_by_class(&[]).is_empty());
        assert!(!cpu_sets().is_empty());
        std::thread::spawn(|| keep_on_fast_cores("test")).join().unwrap();
    }

    const MB: u32 = 1 << 20;

    /// A cache record as the system writes it: as many bytes as it says.
    fn cache_record(level: u8, bytes: u32, mask: usize) -> Vec<u8> {
        use windows_sys::Win32::System::SystemInformation::{
            CACHE_RELATIONSHIP, RelationCache, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        };
        // SAFETY: plain data.
        let mut info: SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX = unsafe { std::mem::zeroed() };
        let size = std::mem::offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous)
            + size_of::<CACHE_RELATIONSHIP>();
        info.Relationship = RelationCache;
        info.Size = size as u32;
        info.Anonymous.Cache.Level = level;
        info.Anonymous.Cache.CacheSize = bytes;
        info.Anonymous.Cache.Anonymous.GroupMask.Mask = mask;
        // SAFETY: the structure's first `size` bytes.
        unsafe { std::slice::from_raw_parts((&raw const info).cast::<u8>(), size) }.to_vec()
    }

    #[test]
    fn the_last_cache_record_is_read_too() {
        // Two complexes of eight processors, two to a core; the second
        // one's L3, the stacked one, listed last.
        let l2 = |core: usize| cache_record(2, MB, 0x3 << (2 * core));
        let records: Vec<u8> = (0..4)
            .map(l2)
            .chain([cache_record(3, 32 * MB, 0xff)])
            .chain((4..8).map(l2))
            .chain([cache_record(3, 96 * MB, 0xff00)])
            .collect::<Vec<_>>()
            .concat();
        // (Shorter than the structure: the last one holds no whole one.)
        let whole = size_of::<
            windows_sys::Win32::System::SystemInformation::SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
        >();
        assert!(cache_record(3, 0, 0).len() < whole);
        let by_processor = largest_caches(&records);
        assert_eq!(by_processor[..16], [[32 * MB; 8], [96 * MB; 8]].concat()[..]);
        assert!(by_processor[16..].iter().all(|&s| s == 0));
        // The stacked complex is the fast one (with the last record left
        // out, its processors had their L2s and the other one was).
        let sets: Vec<(u32, u8)> = (0..16).map(|i| (i, 0)).collect();
        let l3: Vec<(u32, u32)> = (0..16).map(|i| (i, by_processor[i as usize])).collect();
        assert_eq!(fast_by_cache(&sets, &l3), (8..16).collect::<Vec<_>>());
        // A record cut short, or one of no size: nothing of it, nor after.
        assert_eq!(largest_caches(&records[..records.len() - 1])[8], MB);
        let mut none = cache_record(3, 64 * MB, 0xffff);
        none[4..8].fill(0);
        assert_eq!(largest_caches(&[none, records].concat()), [0; 64]);
        assert_eq!(largest_caches(&[]), [0; 64]);
    }

    /// `n` sets of one class, from id 256.
    fn alike(n: u32) -> Vec<(u32, u8)> {
        (0..n).map(|i| (256 + i, 0)).collect()
    }

    #[test]
    fn the_largest_cache_is_fast_only_where_the_caches_differ() {
        // Two complexes, one with the stacked cache (9950X3D: 16 sets each).
        let sets = alike(32);
        let l3: Vec<(u32, u32)> =
            (0..32).map(|i| (256 + i, if i < 16 { 96 * MB } else { 32 * MB })).collect();
        assert_eq!(fast_by_cache(&sets, &l3), (256..272).collect::<Vec<_>>());
        // The stacked cache on the second complex: that one.
        let flipped: Vec<(u32, u32)> =
            (0..32).map(|i| (256 + i, if i < 16 { 32 * MB } else { 96 * MB })).collect();
        assert_eq!(fast_by_cache(&sets, &flipped), (272..288).collect::<Vec<_>>());
        // Two complexes alike (9950X): nothing.
        let even: Vec<(u32, u32)> = (0..32).map(|i| (256 + i, 32 * MB)).collect();
        assert!(fast_by_cache(&sets, &even).is_empty());
        // One complex (7800X3D, 9800X3D): nothing.
        let one: Vec<(u32, u32)> = (0..16).map(|i| (256 + i, 96 * MB)).collect();
        assert!(fast_by_cache(&alike(16), &one).is_empty());
        // Caches not known: nothing.
        assert!(fast_by_cache(&sets, &[]).is_empty());
        assert!(fast_by_cache(&sets, &l3[..16]).is_empty());
        // A larger cache of under eight sets: nothing.
        let few: Vec<(u32, u32)> =
            (0..32).map(|i| (256 + i, if i < 4 { 64 * MB } else { 32 * MB })).collect();
        assert!(fast_by_cache(&sets, &few).is_empty());
    }

    #[test]
    fn two_kinds_of_cores_still_go_by_their_class() {
        // Eight fast cores (two sets each) and eight slow ones: the class
        // decides, whatever the caches say.
        let sets: Vec<(u32, u8)> =
            (0..16).map(|n| (n, 1)).chain((16..24).map(|n| (n, 0))).collect();
        assert_eq!(fast_of(&sets), (0..16).collect::<Vec<_>>());
    }
}
