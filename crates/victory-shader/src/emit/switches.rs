//! Switches of the translator that change what it emits and that are off
//! unless set: each is part of the key of cached translations only when it
//! is set ([`keyed`], `victory-gpu`'s `shader_cache`), so that with all of
//! them unset the key, and every translation, is what it was before they
//! existed. A switch added here must be read through [`value`] (tests set
//! it with [`with_switches`]).

/// Every switch of this module, as the environment names it.
pub const KEYED: &[&str] = &[
    "VICTORY_NAN_METER",
    "VICTORY_NAN_ORIGIN",
    "VICTORY_NAN_GUARD",
    "VICTORY_WAVE_PAIRS_ONE",
    "VICTORY_WAVE_LOCAL_ORDER",
];

#[cfg(test)]
thread_local! {
    /// A test's values, for its thread only ([`with_switches`]).
    static TEST: std::cell::RefCell<Vec<(&'static str, &'static str)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Runs `f` with the switches `set` given these values on this thread
/// (tests: the environment is read once per process).
#[cfg(test)]
pub(crate) fn with_switches<R>(set: &[(&'static str, &'static str)], f: impl FnOnce() -> R) -> R {
    let was = TEST.replace(set.to_vec());
    let r = f();
    TEST.set(was);
    r
}

/// The value of switch `name` (one of [`KEYED`]), trimmed; `None` when it
/// is unset or empty.
pub(crate) fn value(name: &'static str) -> Option<&'static str> {
    debug_assert!(KEYED.contains(&name), "{name} is not a keyed switch");
    #[cfg(test)]
    {
        TEST.with_borrow(|t| t.iter().rev().find(|e| e.0 == name).map(|e| e.1)).filter(|v| !v.is_empty())
    }
    #[cfg(not(test))]
    {
        static VALUES: std::sync::OnceLock<Vec<(&'static str, Option<String>)>> = std::sync::OnceLock::new();
        let values = VALUES.get_or_init(|| {
            KEYED
                .iter()
                .map(|&n| (n, std::env::var(n).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty())))
                .collect()
        });
        values.iter().find(|e| e.0 == name).and_then(|e| e.1.as_deref())
    }
}

/// Whether switch `name` is `1`.
pub(crate) fn on(name: &'static str) -> bool {
    value(name) == Some("1")
}

/// The switches of [`KEYED`] that are set, with their values: what a key of
/// translations adds (nothing with all of them unset).
pub fn keyed() -> Vec<(&'static str, String)> {
    KEYED
        .iter()
        .filter_map(|&n| std::env::var(n).ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty()).map(|v| (n, v)))
        .collect()
}

/// `VICTORY_NAN_METER=1` (a meter; unset: off): every float a pixel program
/// exports to a float colour target, and every float a program stores
/// through a typed view (images, typed buffers), is looked at before any
/// guard ([`nan_guard`]); a NaN or an infinity adds 1 to the program's
/// count in the [`super::SLOT_NAN`] buffer, whose place the host gives the
/// program ([`super::USER_NAN_SLOT`]). An atomic only where one is found:
/// what the program computes is unchanged. Mesh programs are not counted.
pub fn nan_meter() -> bool {
    on("VICTORY_NAN_METER")
}

/// `VICTORY_NAN_ORIGIN=<hash>[,<hash>...]` (with [`nan_meter`]; programs by
/// their 16-hex-digit hash as the log names them, at most
/// [`super::NAN_ORIGINS`]): in those programs every float result of a
/// vector ALU instruction that is NaN counts itself at the instruction's
/// dword in the [`super::SLOT_NAN`] buffer, after the programs' counts. The
/// first instruction in the code with a count is where the NaN is made
/// (from operands that were numbers) or first read. The number of the
/// program being translated among those named.
pub(crate) fn nan_origin() -> Option<u32> {
    if !nan_meter() {
        return None;
    }
    let named = parse_hashes(value("VICTORY_NAN_ORIGIN"));
    let program = super::program();
    named.iter().take(super::NAN_ORIGINS as usize).position(|&h| h == program && h != 0).map(|k| k as u32)
}

/// Hashes of 16 hex digits, by commas or blanks. Pure, for testing.
pub(crate) fn parse_hashes(value: Option<&str>) -> Vec<u64> {
    value
        .unwrap_or("")
        .split([',', ' ', ';'])
        .map(|h| h.trim().trim_start_matches("0x"))
        .filter(|h| h.len() == 16)
        .filter_map(|h| u64::from_str_radix(h, 16).ok())
        .collect()
}

/// `VICTORY_NAN_GUARD` (unset or `0`: off, as before; proposed `1`): a
/// float a pixel program exports to a float colour target leaves with a
/// NaN made 0 and an infinity made +-65504 (the largest half), so that one
/// bad pixel does not stay in a history the title blends into each frame
/// and spread from there. `1`: colour exports only. `2`: also every float a
/// program stores through a typed view (images, typed buffers), there only
/// the NaNs cards make (0x7FC00000 of either sign, the console's, and
/// 0x7FFFFFFF, what an NVIDIA card makes) and infinities, since a typed
/// store may carry an integer's bits that other NaN patterns are. (Even so
/// the integers 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000 and
/// 0x7FFFFFFF stored through a float view are changed by `2`.) Part of the translation.
pub(crate) fn nan_guard() -> u8 {
    match value("VICTORY_NAN_GUARD") {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// `VICTORY_WAVE_LOCAL_ORDER=1` (unset: off, as before): a console wave64
/// compute program on a host of 32-lane waves that only the local-wave form
/// takes as the allocation idiom (`lower::with_local_waves`: the first asking
/// lane adds the wave's count to a counter with an atomic, every asking lane
/// takes the old value plus `v_mbcnt` of the lanes below it) is first tried in
/// the forms that keep the console wave whole: the paired form, then the
/// wave-wide branches. In the local form each 32-lane half reserves its own
/// slots with an atomic of its own, so which half gets the lower slots is
/// whichever reaches the counter first: every lane still gets a slot of its
/// own, but not the console's (lane t's slot is base + t only when the lower
/// half wins). The local form stays the fallback where neither exact form
/// translates the program. Part of the translation.
pub fn wave_local_order() -> bool {
    on("VICTORY_WAVE_LOCAL_ORDER")
}
