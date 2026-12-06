//! What the translator is told of the host (wave width, RDNA) and the per-thread forms
//! and `VICTORY_*` codegen switches the lowering reads, with their cache key
//! ([`host_settings`]).

use super::*;

/// The widest wave the host GPU runs (0: not known – no host-specific forms); see
/// [`set_host_max_wave`].
pub(super) static HOST_MAX_WAVE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The host GPU's `WaveLaneCountMax`: 32 lets console wave64 compute programs whose cross-lane
/// code stays inside 32-lane halves run in waves of 32 instead of being refused.
pub fn set_host_max_wave(lanes: u32) {
    HOST_MAX_WAVE.store(lanes, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// See [`take_needs`].
    pub(super) static NEEDS: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// See [`with_local_waves`].
    pub(super) static LOCAL_WAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_local_waves_any`].
    pub(super) static LOCAL_ANY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_loose_lds`].
    pub(super) static LDS_LOOSE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// See [`with_paired_lanes`].
    pub(super) static PAIRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with LDS reads and writes inside one lane-branch region accepted
/// ([`lds_meetings`]): the two host waves of a console wave meet only where
/// such a region is entered and left. APPROXIMATE: a value one half writes and
/// the other half reads inside the region may be read stale. Opt-in only
/// (`VICTORY_WAVE_LDS_LOOSE=1`, OFF by default).
pub(in crate::emit) fn with_loose_lds<R>(f: impl FnOnce() -> R) -> R {
    super::super::with_flag(&LDS_LOOSE, true, f)
}

/// Whether this thread is lowering in the paired form ([`with_paired_lanes`]).
pub(in crate::emit) fn is_paired() -> bool {
    PAIRED.get()
}

/// Runs `f` with console wave64 compute programs on 32-lane hosts lowered in the paired form:
/// each console wave is one host wave of 32 lanes, and host lane n runs console lanes n and
/// n + 32. The group has half the console's threads; each thread runs what a lane does twice,
/// once for each of its lanes, in the order of the console's instructions, so the wave's lanes
/// stay together as on the console: what one writes to LDS, the next instruction of another
/// reads (a fence between the accesses keeps the host compiler from reordering them; no thread
/// waits for another). Cross-lane operations reach any of the 64 lanes through the host wave's
/// own operations on either half (lane n + 32 is lane n's upper half), and a lane mask is the
/// two ballots. The caller makes every per-lane branch one the wave takes together, as the
/// console does (`structure::structure_wide`): the wave goes where some lane has to, and EXEC
/// stays each lane's guard. So control flow is the same in every thread of a host wave, and
/// the program's barriers are reached as on the console.
pub(in crate::emit) fn with_paired_lanes<R>(f: impl FnOnce() -> R) -> R {
    super::super::with_flag(&PAIRED, true, f)
}

/// As [`with_local_waves`], with every other use of a lane mask as a number
/// and every lane read and write taken per host wave too: the program runs
/// as it would on a console of 32-lane waves, lanes numbered 0..31 or
/// 32..63 by half. Right for code that only relies on what HLSL's wave
/// operations promise; a program that takes one wave to be its whole
/// thread group gets per-half results. The last resort for programs that
/// do not translate otherwise.
pub(in crate::emit) fn with_local_waves_any<R>(f: impl FnOnce() -> R) -> R {
    super::super::with_flag(&LOCAL_ANY, true, || with_local_waves(f))
}

/// Runs `f` with console wave64 programs on 32-lane hosts lowered with each
/// host wave as a wave of its own ("local"): no exchange between the two
/// halves of a console wave, so no barriers and no need for every lane to
/// reach the code. What HLSL's wave operations promise holds for any
/// division of the threads into waves, and the idiom the title's compute
/// programs use them for does not care which wave a thread is in: count or
/// sum over the wave, the first lane reserves that many slots with an atomic
/// add, every lane takes the base (`WaveReadLaneFirst`) plus its prefix.
/// Each lane still gets a slot of its own; only the order differs.
/// Only that idiom's operations are lowered this way: a lane mask read as
/// a number by anything but a bit count, a first-set-bit or `v_mbcnt`, and
/// lane reads and writes outside whole-wave sections, stop the translation.
/// shortcut: where a count or sum goes is not checked. A program that uses
/// a wave-wide result as data for the whole console wave (a tile's maximum,
/// say, with one wave per thread group) gets its half's result. It is used
/// only for programs that do not translate otherwise.
pub(in crate::emit) fn with_local_waves<R>(f: impl FnOnce() -> R) -> R {
    super::super::with_flag(&LOCAL_WAVES, true, f)
}

/// Whether float compares (`v_cmp_*_f32`, `_f16`) tell NaN by its bits, so a host driver
/// that compiles under fast math cannot fold their NaN case away: on unless
/// `VICTORY_NAN_EXACT=0`.
pub(super) fn nan_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NAN_EXACT").is_none_or(|v| v != "0"))
}

/// `VICTORY_F16_NEAREST=1`: the results of 16-bit float operations (`v_add_f16`,
/// `v_mul_f16`, `v_cvt_f16_f32` ...) are rounded to nearest as the console rounds them
/// ([`Lower::f16_nearest`]) instead of as the host's `f32tof16` does (toward zero on NVIDIA:
/// the last place of a result that is not exact is then one lower than the console's).
/// Off by default: it is exact but untried in a game run, and adds instructions to every
/// such operation. The wave sum of 16-bit floats ([`Lower::half_sum`]) is always exact.
pub(super) fn f16_nearest_on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_F16_NEAREST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_F16_NEAREST").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`f16_nearest_on`], for its thread only.
    pub(in crate::emit) static TEST_F16_NEAREST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_PACKED_HALF_FULL_SIG=1`: a packed-half pixel input finds its partner rows and
/// its layout in the console's whole input signature (`x.inputs`), as Foxhound 465a1e95
/// does. Off: the pruned list (`s.inputs`), which with a linked mesh stage holds only what
/// that stage writes and can pair rows unlike the console. Part of the translation.
pub(super) fn packed_half_full_sig() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PACKED_HALF_FULL_SIG.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PACKED_HALF_FULL_SIG").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`packed_half_full_sig`], for its thread only.
    pub(in crate::emit) static TEST_PACKED_HALF_FULL_SIG: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// The signature a packed-half pixel input's partners and layout come from
/// ([`packed_half_full_sig`]).
pub(super) fn packed_half_sig<'s>(full: &'s [SigElement], pruned: &'s [SigElement]) -> &'s [SigElement] {
    if packed_half_full_sig() { full } else { pruned }
}

/// `VICTORY_WAVE_OWN_BITS=0`: a wave OR where not every lane runs is refused as before
/// ([`super::super::own_bits`]).
pub(super) fn own_bits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAVE_OWN_BITS").is_none_or(|v| v != "0"))
}

/// Deterministic 64-bit FNV-1a digest of all codegen switches listed in `switches`,
/// split into two `u32` words for [`host_settings`]. Pure, for testing.
pub(in crate::emit) fn switch_settings_hash(
    switches: &[&str],
    read: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> [u32; 2] {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let feed = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for &name in switches {
        feed(&mut h, name.as_bytes());
        if let Some(val) = read(name) {
            feed(&mut h, b"=");
            feed(&mut h, val.as_encoded_bytes());
        }
        feed(&mut h, &[0]);
    }
    [h as u32, (h >> 32) as u32]
}

/// What the translator was told of the host and every `VICTORY_*` codegen switch
/// (`VICTORY_SHADER_SWITCHES`), for a cache's key: the widest wave, the view heap's
/// limit, where the raw twins of its views start, what it writes for the console's own
/// hardware, and the 64-bit digest of all active codegen environment switches.
pub fn host_settings() -> [u32; 6] {
    let [sw_lo, sw_hi] = switch_settings_hash(crate::VICTORY_SHADER_SWITCHES, |n| std::env::var_os(n));
    [
        host_max_wave(),
        super::super::shader::view_heap_limit(),
        super::super::shader::raw_views(),
        host_rdna(),
        sw_lo,
        sw_hi,
    ]
}

pub(super) static HOST_RDNA: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tells the translator that the host's shaders run on AMD RDNA hardware
/// ([`super::super::rdna_float`]).
pub fn set_host_rdna(on: bool) {
    HOST_RDNA.store(on, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
thread_local! {
    /// A test's choice for [`host_rdna`], for its thread only.
    pub(in crate::emit) static TEST_RDNA: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The bits of [`super::super::rdna`] that count on this host.
pub(in crate::emit) fn host_rdna() -> u32 {
    #[cfg(test)]
    if let Some(bits) = TEST_RDNA.get() {
        return bits;
    }
    if HOST_RDNA.load(std::sync::atomic::Ordering::Relaxed) { super::super::rdna_float() } else { 0 }
}

/// The refusal of a first half of an interpolation whose result is read
/// as data ([`Lower::interp`]).
pub(in crate::emit) const FIRST_HALF: &str = "the first half of an interpolation";

thread_local! {
    /// Whether first halves of interpolations are evaluated as the pair
    /// they start ([`with_first_half_pairs`]).
    pub(super) static FIRST_HALF_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with first halves of interpolations evaluated as the
/// pair they start: the translation of a program refused with
/// [`FIRST_HALF`] (`VICTORY_FIRST_HALF=0`: refused again, as before).
pub(in crate::emit) fn with_first_half_pairs<R>(translate: impl FnOnce() -> R) -> R {
    super::super::with_flag(&FIRST_HALF_PAIRS, true, translate)
}

thread_local! {
    /// Whether a mask operation on numbers read as data is the number it
    /// computes ([`with_mask_ops_on_numbers`]).
    pub(super) static MASK_OPS_ON_NUMBERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `translate` with 32-bit scalar bit operations that structurisation
/// took for lane masks, but whose operands are numbers, read as data as the
/// numbers they compute (`Lower::mask_op_on_numbers`): the translation of a
/// program refused with [`MASK_ELSEWHERE`] and only of such a program, so
/// no program that translated without it changes.
pub(in crate::emit) fn with_mask_ops_on_numbers<R>(translate: impl FnOnce() -> R) -> R {
    super::super::with_flag(&MASK_OPS_ON_NUMBERS, true, translate)
}

pub(in crate::emit) fn host_max_wave() -> u32 {
    THREAD_MAX_WAVE
        .get()
        .unwrap_or_else(|| HOST_MAX_WAVE.load(std::sync::atomic::Ordering::Relaxed))
}

thread_local! {
    /// Per-thread host wave width override (`set_thread_max_wave` and tests).
    pub(in crate::emit) static THREAD_MAX_WAVE: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// Override the detected wave width for the current translation worker.
/// `None` follows the host, including an adapter first opened by that worker.
pub fn set_thread_max_wave(lanes: Option<u32>) {
    THREAD_MAX_WAVE.set(lanes);
}
