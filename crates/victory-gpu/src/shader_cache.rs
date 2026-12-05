//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! An entry holds either a [`HostShader`] (`VSH1`) or a deterministic
//! refusal (`VSR1`) for constructs the translator cannot lower under the
//! keyed settings. Transient or stack-depth refusals ([`ShaderError::TooDeep`])
//! are never cached on disk. Add new shader fields to both `encode` and
//! `decode`; which used-resource entries the program writes
//! (`HostShader::written`) is the last part (an entry ending before it reads
//! as not analysed, every entry written).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType, ShaderError};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Codegen switches read directly inside `victory-shader` that are explicitly
/// folded into the cache key (alongside `host_settings()` which hashes all
/// `VICTORY_SHADER_SWITCHES`). Tested by `every_translator_switch_is_keyed`.
const KEYED_SWITCHES: &[&str] = &[
    "VICTORY_WAVE_WIDE",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_LIGHT_ATLAS_LOCAL",
    "VICTORY_F16_NEAREST",
    "VICTORY_FILTER_3D",
    "VICTORY_HELPER_OWN",
    "VICTORY_FIRSTLANE_OWN",
    "VICTORY_FIRST_HALF",
    "VICTORY_STRICT_JOINS",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_BVH_FENCES",
    "VICTORY_BVH_BOUNDS",
    "VICTORY_THREAD_TICKET",
    "VICTORY_STRICT_HALVES",
    "VICTORY_SLOT_ADDRESSES",
    "VICTORY_PAIR_MEETINGS",
    "VICTORY_LDS_LOOP_ATOMICS",
    "VICTORY_LDS_BOUNDS",
    "VICTORY_LOOPS_WAVE",
    "VICTORY_LDS_FIRST_INIT",
    "VICTORY_NAN_EXACT",
    "VICTORY_LIVE_QUADS",
    "VICTORY_KILL_QUADS",
    "VICTORY_PACKED_HALF_FULL_SIG",
    "VICTORY_WAVE32_PIXEL_LANES",
    "VICTORY_D16_BITS",
    "VICTORY_LDS_FLAGS",
    "VICTORY_EARLY_DEPTH",
    "VICTORY_SPLIT_DISPATCH",
    "VICTORY_WAVE_PAIRS",
    "VICTORY_PAIRED_ONLY",
    "VICTORY_WAVE_WIDE_ONLY",
    "VICTORY_WAVE_LDS_LOOSE",
    "VICTORY_WAVE_PAIRS_FIRST",
];

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// (`VICTORY_SHADER_SINGLE_FLIGHT=1`) Lookups that waited for another
/// thread's translation of the same shader since the start.
pub(crate) fn flight_waits() -> u64 {
    single_flight::WAITS.load(Ordering::Relaxed)
}

/// `VICTORY_SHADER_SINGLE_FLIGHT=1` (default off): one translation in flight
/// per cache key.
///
/// The disk cache publishes an entry only once it is translated, so two
/// threads that miss on the same program at once both translate it. With
/// the switch on, the first one translates; the others wait for it and then
/// look the program up as usual, which finds the entry it published. If the
/// first one failed without publishing anything (an error that is not
/// cached, or a write failure), each waiter tries again on its own, as all
/// would have without the switch.
mod single_flight {
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Condvar, Mutex};

    pub(super) static WAITS: AtomicU64 = AtomicU64::new(0);

    pub(super) fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            let on = crate::switch::on("VICTORY_SHADER_SINGLE_FLIGHT");
            if on {
                tracing::info!("one translation in flight per shader cache key (VICTORY_SHADER_SINGLE_FLIGHT=1)");
            }
            on
        })
    }

    #[derive(Default)]
    struct Flight {
        landed: Mutex<bool>,
        cv: Condvar,
    }

    static FLIGHTS: Mutex<Option<HashMap<[u8; 32], Arc<Flight>>>> = Mutex::new(None);

    fn flights() -> std::sync::MutexGuard<'static, Option<HashMap<[u8; 32], Arc<Flight>>>> {
        FLIGHTS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Lands the flight however `run` ends (a panic too), so no waiter is
    /// left waiting.
    struct Landing {
        id: [u8; 32],
        flight: Arc<Flight>,
    }

    impl Drop for Landing {
        fn drop(&mut self) {
            if let Some(map) = flights().as_mut() {
                map.remove(&self.id);
            }
            *self.flight.landed.lock().unwrap_or_else(|e| e.into_inner()) = true;
            self.flight.cv.notify_all();
        }
    }

    /// `run` for `id`, once any run of it already in flight has landed.
    pub(super) fn one<T>(id: [u8; 32], run: impl FnOnce() -> T) -> T {
        let (flight, first) = {
            let mut held = flights();
            let map = held.get_or_insert_with(HashMap::new);
            match map.get(&id) {
                Some(f) => (f.clone(), false),
                None => {
                    let f = Arc::new(Flight::default());
                    map.insert(id, f.clone());
                    (f, true)
                }
            }
        };
        if !first {
            WAITS.fetch_add(1, Ordering::Relaxed);
            let mut landed = flight.landed.lock().unwrap_or_else(|e| e.into_inner());
            while !*landed {
                landed = flight.cv.wait(landed).unwrap_or_else(|e| e.into_inner());
            }
            drop(landed);
            return run();
        }
        let _landing = Landing { id, flight };
        run()
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::sync::atomic::AtomicUsize;

        /// Eight threads ask for one id at once: one runs while the others
        /// wait, and each waiter runs after it (finding its result).
        #[test]
        fn waiters_run_after_the_first_lands() {
            let published = Arc::new(AtomicUsize::new(0));
            let translations = Arc::new(AtomicUsize::new(0));
            let start = Arc::new(std::sync::Barrier::new(8));
            let threads: Vec<_> = (0..8)
                .map(|_| {
                    let (published, translations, start) = (published.clone(), translations.clone(), start.clone());
                    std::thread::spawn(move || {
                        start.wait();
                        one([7; 32], || {
                            if published.load(Ordering::SeqCst) == 0 {
                                translations.fetch_add(1, Ordering::SeqCst);
                                std::thread::sleep(std::time::Duration::from_millis(50));
                                published.store(1, Ordering::SeqCst);
                            }
                        })
                    })
                })
                .collect();
            for t in threads {
                t.join().unwrap();
            }
            assert_eq!(translations.load(Ordering::SeqCst), 1, "translated once");
            assert!(flights().as_ref().is_none_or(|m| !m.contains_key(&[7; 32])), "landed");
        }

        /// A first run that publishes nothing leaves each waiter to try on
        /// its own; other ids never wait on it.
        #[test]
        fn a_failed_flight_lets_the_waiters_try() {
            let tries = Arc::new(AtomicUsize::new(0));
            let start = Arc::new(std::sync::Barrier::new(4));
            let threads: Vec<_> = (0..4)
                .map(|_| {
                    let (tries, start) = (tries.clone(), start.clone());
                    std::thread::spawn(move || {
                        start.wait();
                        one([9; 32], || {
                            tries.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(10));
                            Err::<(), _>("not cached")
                        })
                    })
                })
                .collect();
            let other = one([10; 32], || 5);
            assert_eq!(other, 5);
            for t in threads {
                assert!(t.join().unwrap().is_err());
            }
            assert_eq!(tries.load(Ordering::SeqCst), 4, "every caller tried");
        }

        /// A panicking first run still lands its flight.
        #[test]
        fn a_panic_lands_the_flight() {
            let r = std::panic::catch_unwind(|| one([11; 32], || panic!("translator")));
            assert!(r.is_err());
            assert_eq!(one([11; 32], || 3), 3);
        }
    }
}

/// Appends `name` and its optional value to `bytes`, distinguishing an unset
/// switch from one set to an empty string (`VICTORY_STRICT_JOINS=""`).
fn append_switch(bytes: &mut Vec<u8>, name: &str, value: Option<&std::ffi::OsStr>) {
    bytes.extend_from_slice(name.as_bytes());
    if let Some(value) = value {
        bytes.push(b'=');
        bytes.extend_from_slice(value.as_encoded_bytes());
    }
    bytes.push(0);
}

/// [`KEYED_SWITCHES`] with their values as `get` gives them, in the key's bytes.
fn switches(get: impl Fn(&str) -> Option<std::ffi::OsString>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for name in KEYED_SWITCHES {
        append_switch(&mut bytes, name, get(name).as_deref());
    }
    bytes
}

/// RAII guard that sets `victory_shader::emit::set_container_hash` for the
/// current translation call and clears it on exit (including panics).
pub(crate) struct ContainerHashGuard;

impl ContainerHashGuard {
    pub(crate) fn set(hash: &str) -> Self {
        victory_shader::emit::set_container_hash(hash);
        Self
    }
}

impl Drop for ContainerHashGuard {
    fn drop(&mut self) {
        victory_shader::emit::set_container_hash("");
    }
}

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        bytes.extend(switches(|name| std::env::var_os(name)));
        // Switches that change the translation only when they are set
        // (`victory_shader::emit::switches`): in the key only then, so that
        // with all of them unset it is the key of before and the
        // translations cached then are served.
        for (name, value) in victory_shader::emit::switches::keyed() {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            bytes.extend_from_slice(value.as_bytes());
            bytes.push(0);
        }
        if victory_shader::emit::early_depth() {
            tracing::info!(
                "VICTORY_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    // Hash all 6 u32s of `host_settings()` (max_wave, view_limit, raw_views,
    // host_rdna, and the 64-bit switch digest over `VICTORY_SHADER_SWITCHES`).
    let settings: [u32; 6] = victory_shader::emit::host_settings();
    for value in settings {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    host_shader_with_hit(container).map(|(_, hit)| hit)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    host_shader_with_hit(container).map(|(shader, _)| shader)
}

// Op-lite's empty-probe path (183ac80f), scoped to the recorded request producer
// and its Mixed/WithFar traversal. Other ray families have independent inputs.
pub(crate) const PROBE_REQUESTS: &str = "39f0e9aeb156a61c";
const PROBE_TRACE: &str = "f22a76fcb967ee59";

pub(crate) fn empty_probes_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        empty_probes(
            std::env::var_os("VICTORY_PROBE_RAYS").is_some_and(|v| v == "1"),
            std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"),
            std::env::var_os("VICTORY_ACTIVATE_RAYS").is_some_and(|v| v == "0"),
        )
    })
}

fn empty_probes(requested: bool, real_builder: bool, skip_requests: bool) -> bool {
    requested && !real_builder && !skip_requests
}

/// Selects the same screen-probe specialization for live and offline translations.
pub fn screen_probe_bvh(hash: &str) -> victory_shader::emit::EmptyProbeBvh {
    victory_shader::emit::EmptyProbeBvh::for_translation(hash == PROBE_TRACE && empty_probes_enabled())
}

fn probe_cache_key(base: [u8; 32], hash: &str, enabled: bool) -> [u8; 32] {
    if enabled && hash == PROBE_TRACE {
        *blake3::hash(&[&base[..], b"empty screen-probe traversal v1"].concat()).as_bytes()
    } else {
        base
    }
}

fn host_shader_with_hit(container: &[u8]) -> Result<(HostShader, bool), String> {
    let hash = blake3::hash(container).to_hex();
    let hash16 = &hash[..16];
    // (`VICTORY_STRICT_HALVES=<hash>,...`: the strict forms for the programs it names, by the
    // hash a run's log gives them)
    let translate = |c: &[u8]| {
        let _guard = ContainerHashGuard::set(hash16);
        let _probe = screen_probe_bvh(hash16);
        let _ = victory_shader::emit::take_no_room();
        let shader = victory_shader::emit::with_program_strict(hash16, || {
            victory_shader::emit::translate(c)
        });
        // Said once a program: it is translated once.
        if victory_shader::emit::take_no_room() {
            tracing::warn!(
                program = hash16,
                "VICTORY_SPLIT_DISPATCH: the program's root signature has no room for the number of its first group; \
                 its dispatches of more than 65,535 groups in x are cut, as without the switch"
            );
        }
        shader
    };
    let (shader, hit) = match CACHE.get() {
        Some(cache) => {
            let base = build();
            let key = if victory_shader::emit::wave_wide_listed(hash16) {
                *blake3::hash(&[&base[..], b"VICTORY_WAVE_WIDE_ONLY"].concat()).as_bytes()
            } else {
                base
            };
            let key = probe_cache_key(key, hash16, empty_probes_enabled());
            if single_flight::on() {
                let id = *blake3::hash(&[&key[..], hash.as_bytes()].concat()).as_bytes();
                single_flight::one(id, || cached_with_hit(cache, &key, container, translate))
            } else {
                cached_with_hit(cache, &key, container, translate)
            }
        }
        None => translate(container)
            .map(|shader| (shader, false))
            .map_err(|e| e.to_string()),
    }?;
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&shader.static_samplers);
    Ok((shader, hit))
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation or deterministic refusal out. `ran` tells a miss
/// from a hit; `outcome` keeps the result so a cache disk write failure
/// falls back to the direct translation without discarding the shader (T10).
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
    outcome: Mutex<Option<Result<HostShader, ShaderError>>>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, ShaderError> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning; 2 since the
        // entry ends with `HostShader::written`.
        2
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        match (self.translate)(&input[32..]) {
            Ok(shader) => {
                let encoded = encode(&shader);
                *self.outcome.lock().unwrap_or_else(|e| e.into_inner()) = Some(Ok(shader));
                Ok(encoded)
            }
            // Cache deterministic unsupported-construct refusals (`VSR1`), but
            // explicitly EXCLUDE `ShaderError::TooDeep` (`e.is_too_deep()`) so
            // stack-guard refusals are never permanently poisoned on disk if
            // `VICTORY_PIPELINE_STACK_MB` is raised.
            Err(e @ ShaderError::Unsupported { .. }) if !e.is_too_deep() => {
                let reason = e.to_string();
                let mut entry = REFUSAL_MAGIC.to_vec();
                entry.extend(u32::try_from(reason.len())?.to_le_bytes());
                entry.extend_from_slice(reason.as_bytes());
                *self.outcome.lock().unwrap_or_else(|e| e.into_inner()) = Some(Err(e));
                Ok(entry)
            }
            Err(e) => {
                let msg = e.to_string();
                *self.outcome.lock().unwrap_or_else(|e| e.into_inner()) = Some(Err(e));
                Err(anyhow::Error::msg(msg))
            }
        }
    }
}

#[cfg(test)]
fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, ShaderError> + Send + Sync,
) -> Result<HostShader, String> {
    cached_with_hit(cache, build, container, translate).map(|(shader, _)| shader)
}

fn cached_with_hit(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, ShaderError> + Send + Sync,
) -> Result<(HostShader, bool), String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
        outcome: Mutex::new(None),
    };
    for _ in 0..2 {
        converter.ran.store(false, Ordering::Relaxed);
        *converter.outcome.lock().unwrap_or_else(|e| e.into_inner()) = None;
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            Err(e) => {
                let outcome = converter.outcome.lock().unwrap_or_else(|e| e.into_inner()).take();
                match outcome {
                    Some(Ok(shader)) => {
                        // T10: translation succeeded, only publishing to disk failed.
                        // Log the I/O error and return the valid translation instead
                        // of discarding the shader for the whole run.
                        MISSES.fetch_add(1, Ordering::Relaxed);
                        tracing::warn!(
                            error = %format!("{e:#}"),
                            "shader cache write failed; using direct translation"
                        );
                        return Ok((shader, false));
                    }
                    Some(Err(ShaderError::Unsupported { .. })) => {
                        MISSES.fetch_add(1, Ordering::Relaxed);
                        tracing::warn!(
                            error = %format!("{e:#}"),
                            "shader refusal cache write failed"
                        );
                        return Err(format!("{e:#}"));
                    }
                    Some(Err(err)) => {
                        // Non-cached translator error (TooDeep, Malformed, Isa, NotDxbc).
                        MISSES.fetch_add(1, Ordering::Relaxed);
                        return Err(err.to_string());
                    }
                    None => {
                        tracing::warn!(
                            error = %format!("{e:#}"),
                            "shader cache error; falling back to direct translation"
                        );
                        break;
                    }
                }
            }
        };
        if let Some(result) = std::fs::read(&path).ok().and_then(|b| decode_entry(&b)) {
            let from_cache = !converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if from_cache {
                (&HITS, "from the cache")
            } else {
                (&MISSES, "result cached")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return result.map(|shader| (shader, from_cache));
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
        .map(|shader| (shader, false))
        .map_err(|e| e.to_string())
}

const MAGIC: &[u8; 4] = b"VSH1";
const REFUSAL_MAGIC: &[u8; 4] = b"VSR1";

/// A damaged record is a miss. An intact refusal is a hit that returns an error.
fn decode_entry(bytes: &[u8]) -> Option<Result<HostShader, String>> {
    if let Some(record) = bytes.strip_prefix(REFUSAL_MAGIC) {
        let (len, reason) = record.split_first_chunk::<4>()?;
        if reason.is_empty() || reason.len() != u32::from_le_bytes(*len) as usize {
            return None;
        }
        return Some(Err(std::str::from_utf8(reason).ok()?.to_owned()));
    }
    decode(bytes).map(Ok)
}
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    // 0: not analysed; else 1, then the list.
    match &s.written {
        None => word(&mut out, 0),
        Some(written) => {
            word(&mut out, 1);
            word(&mut out, written.len() as u32);
            out.extend(written.iter().map(|&w| u8::from(w)));
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    // (Ends here: an entry of a build before the part, not analysed.)
    let written = if r.0.is_empty() {
        None
    } else {
        match r.word()? {
            0 => None,
            1 => Some(r.list()?.iter().map(|&w| w != 0).collect()),
            _ => return None,
        }
    };
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        written,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
            written: Some(vec![false, true]),
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn unsupported_is_cached_while_too_deep_is_not_cached() {
        let dir = tempfile::tempdir().unwrap();
        // Deterministic Unsupported refusal survives cache reopen.
        let unsupported_runs = AtomicU64::new(0);
        let translate_unsupported = |_: &[u8]| {
            unsupported_runs.fetch_add(1, Ordering::Relaxed);
            Err(ShaderError::Unsupported {
                offset: 4,
                what: "test opcode",
            })
        };
        let cache = Cache::open(dir.path()).unwrap();
        let first = cached(&cache, &[7; 32], b"abc", translate_unsupported).unwrap_err();
        drop(cache);

        let cache = Cache::open(dir.path()).unwrap();
        let second = cached(&cache, &[7; 32], b"abc", translate_unsupported).unwrap_err();
        assert_eq!(second, first);
        assert_eq!(unsupported_runs.load(Ordering::Relaxed), 1);
        assert_eq!(first, "GFX10 code at 0x4: test opcode is not supported");

        // Either part of the key changing gets a fresh attempt.
        assert_eq!(
            cached(&cache, &[7; 32], b"xyz", translate_unsupported),
            Err(first.clone())
        );
        assert_eq!(unsupported_runs.load(Ordering::Relaxed), 2);
        assert_eq!(
            cached(&cache, &[8; 32], b"abc", translate_unsupported),
            Err(first)
        );
        assert_eq!(unsupported_runs.load(Ordering::Relaxed), 3);

        // Mandatory Correction #1: ShaderError::TooDeep MUST NOT be cached on disk
        // so raising VICTORY_PIPELINE_STACK_MB can translate the same shader cleanly.
        let deep_runs = AtomicU64::new(0);
        let translate_deep = |_: &[u8]| match deep_runs.fetch_add(1, Ordering::Relaxed) {
            0 => {
                let err = ShaderError::TooDeep;
                assert!(err.is_too_deep());
                Err(err)
            }
            _ => Ok(shader()),
        };
        let err = cached(&cache, &[9; 32], b"deep-shader", translate_deep).unwrap_err();
        assert!(err.contains("stack guard"), "unexpected error: {err}");
        assert_eq!(deep_runs.load(Ordering::Relaxed), 1);
        // Second call retries instead of hitting a poisoned VSR1 entry.
        assert_eq!(
            cached(&cache, &[9; 32], b"deep-shader", translate_deep),
            Ok(shader())
        );
        assert_eq!(deep_runs.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn other_translation_errors_can_be_retried() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| match runs.fetch_add(1, Ordering::Relaxed) {
            0 => Err(ShaderError::Malformed("unsupported test input")),
            _ => Ok(shader()),
        };
        let error = cached(&cache, &[7; 32], b"abc", translate).unwrap_err();
        assert!(error.contains("malformed shader: unsupported test input"));
        assert_eq!(cached(&cache, &[7; 32], b"abc", translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn cache_write_failure_falls_back_to_direct_translation_and_later_caches() {
        // T10: a cache write error logs and returns the valid translation rather
        // than discarding the shader for the whole run.
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("cache");
        let cache = Cache::open(&root).unwrap();
        let build = [9u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        // A directory in place of the entry file forces atomic rename publication to fail.
        let probe = Translate {
            translate,
            ran: AtomicBool::new(false),
            outcome: Mutex::new(None),
        };
        let input = [&build[..], container].concat();
        let entry = cache.path_for(&victory_pipeline::CacheKey::new(&probe, &input));
        std::fs::create_dir_all(&entry).unwrap();

        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);

        // Once the directory blocking publication is removed, the next call caches it.
        std::fs::remove_dir(&entry).unwrap();
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2, "now served from disk");
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        assert_eq!(decode_entry(b"VSR1\x04\0\0\0cut"), None);
        assert_eq!(decode_entry(b"VSR1\x01\0\0\0\xff"), None);
        // Not analysed, and an entry of a build before the part: every entry written.
        let none = HostShader { written: None, ..shader() };
        assert_eq!(decode(&encode(&none)), Some(none.clone()));
        let old = &bytes[..bytes.len() - 4 - 4 - 2];
        assert_eq!(decode(old), Some(none));
        assert_eq!(decode(&[old, &5u32.to_le_bytes()].concat()), None);
    }

    /// A container cached with the loop step or the first thread's set-up of shared memory as
    /// one run had them is translated again (cold) when the next run has them otherwise: both
    /// change what is emitted (`victory_shader::emit::loops_wave`, `first_thread_init`).
    #[test]
    fn a_change_of_the_loop_step_or_the_first_threads_set_up_translates_again() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let key = |set: Option<(&str, &str)>| -> [u8; 32] {
            let bytes = switches(|name| set.filter(|(n, _)| *n == name).map(|(_, v)| v.into()));
            *blake3::hash(&bytes).as_bytes()
        };
        let container = b"a console compute container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &key(None), container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &key(None), container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "unchanged: from the cache");
        for (n, name) in ["VICTORY_LOOPS_WAVE", "VICTORY_LDS_FIRST_INIT"].into_iter().enumerate() {
            assert_eq!(cached(&cache, &key(Some((name, "0"))), container, translate), Ok(shader()));
            assert_eq!(
                runs.load(Ordering::Relaxed),
                2 + n as u64,
                "{name}=0: translated again, not served the unset one's"
            );
        }
    }

    #[test]
    fn empty_strict_switch_differs_from_unset() {
        let mut unset = Vec::new();
        let mut empty = Vec::new();
        append_switch(&mut unset, "VICTORY_STRICT_JOINS", None);
        append_switch(&mut empty, "VICTORY_STRICT_JOINS", Some("".as_ref()));
        assert_ne!(empty, unset);
    }

    /// T11: every `VICTORY_*` switch read by `victory-shader` must either be in
    /// `KEYED_SWITCHES` / `COVERED` (hashed by `build()` and `host_settings()`)
    /// or explicitly allowlisted as non-codegen/diagnostic-only in `NOT_OUTPUT`.
    #[test]
    fn empty_probe_uses_one_distinct_shader_cache_key_only_with_no_builder() {
        let key = [41; 32];
        assert!(!empty_probes(false, false, false));
        assert!(!empty_probes(true, true, false));
        assert!(!empty_probes(true, false, true));
        let enabled = empty_probes(true, false, false);
        assert!(enabled);
        assert_eq!(probe_cache_key(key, PROBE_TRACE, false), key);
        assert_eq!(probe_cache_key(key, PROBE_REQUESTS, enabled), key);
        assert_eq!(probe_cache_key(key, "34fb51b8a0312e82", enabled), key);
        assert_ne!(probe_cache_key(key, PROBE_TRACE, enabled), key);
    }

    #[test]
    fn every_translator_switch_is_keyed() {
        assert_eq!(victory_shader::emit::host_settings().len(), 6);
        const COVERED: &[&str] = &[
            "VICTORY_SHADER_LOOP_LIMIT",
            "VICTORY_GROUP_SYNC",
            "VICTORY_SHADER_OPT",
            "VICTORY_RDNA_FLOAT",
        ];
        const NOT_OUTPUT: &[&str] = &[
            "VICTORY_ADAPTER",
            "VICTORY_WAVE_WHY",
            "VICTORY_DESC_WHY",
            "VICTORY_WAVE_DUMP",
            "VICTORY_DXIL",
            "VICTORY_WARP",
            "VICTORY_D3D12_DEBUG",
            "VICTORY_D3D12_ADAPTER",
            "VICTORY_SHADER_CENSUS",
            "VICTORY_PC_DXC",
            "VICTORY_CONSOLE_DXC",
            "VICTORY_REF_PS",
            "VICTORY_REF_VS",
            "VICTORY_PROBE",
            "VICTORY_DIFF_ONLY",
            "VICTORY_EMIT_DUMP",
            "VICTORY_SHADER_SWITCHES",
            "VICTORY_SHADER_SOURCE_HASH",
        ];
        let missing: Vec<&str> = victory_shader::VICTORY_SHADER_SWITCHES
            .iter()
            .copied()
            .filter(|n| {
                !KEYED_SWITCHES.contains(n)
                    && !victory_shader::emit::switches::KEYED.contains(n)
                    && !COVERED.contains(n)
                    && !NOT_OUTPUT.contains(n)
            })
            .collect();
        assert!(
            missing.is_empty(),
            "add to KEYED_SWITCHES (or NOT_OUTPUT if diagnostic-only): {missing:?}"
        );
    }
}
