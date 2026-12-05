//! Host pipelines are made by workers, not by the title thread that first
//! records a draw with them. Translating a shader and the host driver's
//! compile take from milliseconds to seconds each (structurisation of the
//! biggest compute programs ~0.4 s, some driver compiles 3.4 s), and
//! the title's first world frame wants over 1,200 new pipelines: made
//! on its recording threads, that frame took more than 30 s and the
//! title's GPU watchdog ended the run (decision 0007, "Pipelines made off
//! the title's threads").
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//!
//! The default budget is half a second per title frame. A pass the title
//! runs only once and whose pipeline takes longer is lost. Passes over the
//! screen (no vertex input, no depth) have workers and a longer budget of
//! their own ([`screen_budget`]): the title fills its lighting tables with
//! such draws once, at the world's first frame, and behind a world's worth of
//! pipelines they were dropped; that run had no lamps and no diffuse light to
//! its end (run textures-d2, the first after a new translation; Belobug
//! 18e57db8 found the same).
//!
//! Each pipeline has a budget of its own as well, over all frames
//! ([`each_budget`]): one whose build outlasts the frame's budget, or that is
//! never made, no longer takes it again in every frame that binds it (#73).
//!
//! Opt-in worker scheduling modes (both off by default):
//! - `VICTORY_PIPELINE_LOW_MEMORY=1`: pipelines known to take long count
//!   against [`slow_limit`] at first use and on screen passes too, keeping
//!   memory-heavy driver compiles bounded while quick pipelines proceed (#164).
//! - `VICTORY_PIPELINE_SMALL_FIRST=1`: requested small pipelines run before
//!   big compute programs (`VICTORY_PIPELINE_BIG_KB`, default 16 KiB), which
//!   are capped at `VICTORY_PIPELINE_BIG_WORKERS` (all workers minus 3, min 1).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline, TargetFormats};

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    queue_state: AtomicU8,
    /// Taken by a worker from [`Queue::slow`] / `slow_screen` / `slow_requested`.
    was_slow: AtomicBool,
    /// Taken by a worker under the [`small_first`] big-compute worker cap.
    was_big: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw or dispatch has requested it yet.
    key: String,
    used: AtomicBool,
    /// A compute program big enough that the host driver takes seconds to
    /// compile it ([`big_bytes`]).
    big: bool,
    /// A pass over the screen ([`GraphicsState::screen_pass`]) or a confirmed
    /// opening-scene / bake producer that must never sit behind cold RT shaders.
    screen: bool,
    /// Confirmed first-scene / bake producer prepared early even on a cold cache.
    scene_input: bool,
    /// Why this pipeline is intentionally skipped (e.g. RT resolve without BVH).
    left_out: Option<&'static str>,
    /// The formats its state declares for what a draw draws into (zeros
    /// without a graphics state), and the same shaders and state for other
    /// formats bound at a draw ([`for_formats`]): a chain, one link per set
    /// of formats met.
    pub(crate) formats: TargetFormats,
    variant: OnceLock<Arc<Pending>>,
    /// Microseconds draws have waited for it, over all frames
    /// ([`each_budget`]).
    waited_us: AtomicU64,
    /// What a bake draw's wait for it has logged ([`BAKE_SAID`] ...).
    bake: AtomicU8,
    /// The milliseconds bake draws have waited for it, in all.
    bake_waited: AtomicU64,
    /// Tests: what its making gives instead of [`HostPipeline::new`], once
    /// the delay has passed on the worker making it ([`Pending::held_back`]).
    #[cfg(test)]
    held: Mutex<Option<(Duration, Option<HostPipeline>)>>,
}

fn named(shaders: &[Arc<Shader>], name: &[u8]) -> bool {
    shaders
        .iter()
        .any(|s| s.stage == "compute" && s.container.windows(name.len()).any(|w| w == name))
}

/// Shader hashes whose pipelines are left out in every build
/// (`VICTORY_LEAVE_OUT=<16 hex digits>[,..]`; `VICTORY_SKIP_PIPELINES` does
/// the same in diagnostics builds only).
fn leave_out() -> &'static [String] {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    HASHES.get_or_init(|| {
        std::env::var("VICTORY_LEAVE_OUT")
            .unwrap_or_default()
            .split(',')
            .map(|h| h.trim().to_ascii_lowercase())
            .filter(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    })
}

/// The light in the water's volume, in tiles (`water_shading:CS_TransmissionVolumetrics_Tiled`
/// and `_Tiled_LocalLights`): runs by default, or left out on 32-lane hosts when
/// `VICTORY_WATER_LIGHT=0`.
const WATER_LIGHT: [&str; 2] = ["5dc3b25986622949", "6f225b641c5b0708"];

/// Whether this start leaves the water's tiled light out ([`WATER_LIGHT`]; the F1 menu asks too).
pub(super) fn water_light_left_out_here() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_WATER_LIGHT").is_some_and(|v| v == "0"))
        && victory_shader::emit::host_settings()[0] == 32
}

fn water_light_left_out(shaders: &[Arc<Shader>]) -> bool {
    water_light_left_out_here() && shaders.iter().any(|s| WATER_LIGHT.contains(&s.hash.as_str()))
}

/// The title's motion-blur downsample (`CS_MotionBlurDownSampleWithVBD`): left out, no tile
/// is classified as moving and nothing is blurred, while the motion vectors DLSS reads stay.
/// From voidopcode/vilocity a0aa988 (docs/progress.md), which left out the other blur programs
/// in turn: `CS_GenBlurArgs` turned a shirt black and `CS_MainBlur` left tiles of old frames.
const MOTION_BLUR: &str = "51e19585b4753814";

/// Whether this start leaves the title's motion blur out ([`MOTION_BLUR`]): off unless
/// `VICTORY_NO_MOTION_BLUR=1`.
fn motion_blur_left_out_here() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("VICTORY_NO_MOTION_BLUR").is_some_and(|v| v == "1"))
}

/// Whether `shaders` are the motion-blur downsample, by its hash or its program's name.
fn is_motion_blur(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| s.hash == MOTION_BLUR)
        || named(shaders, b"CS_MotionBlurDownSampleWithVBD")
}

/// Whether this start leaves the ray-tracing resolve out (the F1 menu asks too).
pub(super) fn rt_resolve_left_out() -> bool {
    static SKIP_RT_RESOLVE: OnceLock<bool> = OnceLock::new();
    *SKIP_RT_RESOLVE.get_or_init(|| {
        let builder = std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1");
        if builder {
            return false;
        }
        // Without BVH, ~1,000 CS_RaytracingResolve shaders shade no hits while
        // clogging the cold compiler queue; skip unless VICTORY_RT_RESOLVE=1.
        std::env::var_os("VICTORY_RT_RESOLVE").is_none_or(|v| v == "0")
    })
}

fn left_out(shaders: &[Arc<Shader>]) -> Option<&'static str> {
    if !leave_out().is_empty() && shaders.iter().any(|s| leave_out().contains(&s.hash)) {
        return Some("named in VICTORY_LEAVE_OUT, left out");
    }
    if water_light_left_out(shaders) {
        return Some("the water's tiled light on a host of 32-lane waves, left out (VICTORY_WATER_LIGHT=0)");
    }
    if motion_blur_left_out_here() && is_motion_blur(shaders) {
        return Some("the title's motion-blur downsample, left out (VICTORY_NO_MOTION_BLUR=1)");
    }
    if rt_resolve_left_out() && named(shaders, b"CS_RaytracingResolve") {
        return Some("shades ray-tracing hits without BVH, left out");
    }
    // Screen probe ray activation runs unless explicitly disabled via
    // `VICTORY_ACTIVATE_RAYS=0` (avoiding stale magenta/violet probes without BVH).
    static SKIP_ACTIVATE_RAYS: OnceLock<bool> = OnceLock::new();
    let skip_activate = *SKIP_ACTIVATE_RAYS
        .get_or_init(|| std::env::var_os("VICTORY_ACTIVATE_RAYS").is_some_and(|v| v == "0"));
    if skip_activate && named(shaders, b"CS_ScreenProbes_ActivateRays") {
        if let [shader] = shaders
            && shader.hash == crate::shader_cache::PROBE_REQUESTS
            && crate::shader_cache::empty_probes_enabled()
        {
            return None;
        }
        return Some("ray activation shader without BVH, left out");
    }
    None
}

/// Geometry stages shared by every ped texture compositor / decoration bake
/// permutation (`vertex 089d6271be6650ef` fullscreen-triangle ped baker and
/// `mesh d4111a6e6ea49d91` decoration projection mesh), catching pixel-shader
/// permutations beyond `crate::draw::BAKE_PIXEL_SHADERS`.
const BAKE_GEOMETRY_SHADERS: [&str; 2] = ["089d6271be6650ef", "d4111a6e6ea49d91"];

/// Whether a pipeline of `shaders` is one of the title's character or
/// decoration bakes by its shaders: known before its host pipeline is made.
fn is_bake(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| {
        let h = s.hash.as_str();
        crate::draw::BAKE_PIXEL_SHADERS.contains(&h) || BAKE_GEOMETRY_SHADERS.contains(&h)
    })
}

/// Whether `VICTORY_BAKE_WAIT`'s value leaves it on: on unless `0`.
fn bake_wait_from(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

/// Whether a bake draw waits for its own pipeline ([`wait_if_bake`]) and
/// every bake starts at creation ([`scene_input`]). On by default;
/// `VICTORY_BAKE_WAIT=0`: dropped as before.
fn bake_wait() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_BAKE_WAIT.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| bake_wait_from(std::env::var_os("VICTORY_BAKE_WAIT").as_deref()))
}

/// How long the bake waits of one frame take at most, all together: the
/// frame's deadline is this long after its first bake wait began
/// ([`bake_deadline`]), and the ordinary waits after it in that frame end
/// there too ([`wait`]).
const BAKE_CEILING: Duration = Duration::from_secs(10);

/// The frame of the latest bake wait and its deadline ([`BAKE_CEILING`]).
static BAKE_DEADLINE: Mutex<Option<(u64, Instant)>> = Mutex::new(None);

/// The deadline of frame `frame`'s bake waits in `slot`: set by the first,
/// `ceiling` from now.
fn deadline_in(slot: &Mutex<Option<(u64, Instant)>>, frame: u64, ceiling: Duration) -> Instant {
    let mut deadline = slot.lock().unwrap_or_else(|e| e.into_inner());
    match *deadline {
        Some((f, until)) if f == frame => until,
        _ => {
            let until = Instant::now() + ceiling;
            *deadline = Some((frame, until));
            until
        }
    }
}

/// The deadline of frame `frame` in `slot`, if a bake wait of it set one.
fn deadline_of(slot: &Mutex<Option<(u64, Instant)>>, frame: u64) -> Option<Instant> {
    match *slot.lock().unwrap_or_else(|e| e.into_inner()) {
        Some((f, until)) if f == frame => Some(until),
        _ => None,
    }
}

/// [`deadline_in`] of the title's present frame.
fn bake_deadline() -> Instant {
    deadline_in(&BAKE_DEADLINE, this_frame(), BAKE_CEILING)
}

/// The title's frame waits are counted by.
fn this_frame() -> u64 {
    #[cfg(test)]
    if let Some(frame) = TEST_FRAME.get() {
        return frame;
    }
    crate::frame::current()
}

#[cfg(test)]
thread_local! {
    /// Tests, on their own thread: the frame waits count by, so a test's
    /// deadline is its own; `VICTORY_BAKE_WAIT` as if set; no ordinary wait
    /// (both budgets zero), so only the bake wait can find a pipeline made.
    static TEST_FRAME: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
    static TEST_BAKE_WAIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_NO_BUDGET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Tests: this thread's frame, `VICTORY_BAKE_WAIT` (`None`: the variable's),
/// and whether ordinary waits are none ([`TEST_FRAME`] ...).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn test_settings(frame: Option<u64>, bake_wait: Option<bool>, no_ordinary_wait: bool) {
    TEST_FRAME.set(frame);
    TEST_BAKE_WAIT.set(bake_wait);
    TEST_NO_BUDGET.set(no_ordinary_wait);
}

/// [`Pending::bake`]: the wait was logged; it was waited for [`BAKE_CEILING`]
/// in all (later draws do not wait again); its failure was logged; a frame's
/// deadline passed before it was made.
const BAKE_SAID: u8 = 1;
const BAKE_CAPPED: u8 = 2;
const BAKE_FAILED: u8 = 4;
const BAKE_LATE: u8 = 8;

/// Confirmed first-scene producers. Prepare these at creation even on a cold
/// launch so cutscene lighting, tiling, and bakes never miss their first frame.
/// Every bake is one ([`is_bake`]): its bake geometry stage too, not only the
/// seven known pixel shaders (`VICTORY_BAKE_WAIT=0`: those alone, as before).
fn scene_input(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|s| {
        matches!(
            s.hash.as_str(),
            "970c4fbb3b017c0e" // ped_standard_head_cs:CS_BlendshapeTranslationsHSSGraphOutputExtract
                | "068c90badc86f1fd" // ped_standard_head_cs:CS_ComputeStickyLips
                | "e4a7e088c7780ce8" // ped_standard_head_cs:CS_ReconstructBlendshapeNormals
                | "ebe4e53f031f5249" // ped_skinning_cs:CS_PedStandardSkinning_9
                | "2cc4c197ee29e291" // sr_tracing:CS_Tiling_Generate_Opaque (digest 581dab2c)
                | "369cbe906ea72764" // GpuParticleUpdate:CS_Visibility (digest 2431bbe7)
        ) || crate::draw::BAKE_PIXEL_SHADERS.contains(&s.hash.as_str())
    }) || (bake_wait() && is_bake(shaders))
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(shaders: Vec<Arc<Shader>>, graphics: Option<Box<GraphicsState>>) -> Pending {
        let mut key = blake3::Hasher::new();
        for s in &shaders {
            key.update(s.stage.as_bytes());
            key.update(s.hash.as_bytes());
        }
        key.update(graphics.as_ref().map(|g| g.describe()).unwrap_or_default().as_bytes());
        let scene_input = scene_input(&shaders);
        let screen = (graphics.as_ref().is_some_and(|g| g.screen_pass())
            && shaders.iter().all(|s| s.stage != "mesh"))
            || scene_input;
        let big = matches!(&shaders[..], [s] if s.stage == "compute" && s.container.len() >= big_bytes());
        let left_out = left_out(&shaders);
        let formats = graphics.as_ref().map_or([0; 9], |g| g.formats());
        Pending {
            screen,
            scene_input,
            left_out,
            shaders,
            graphics,
            queue_state: AtomicU8::new(NOT_QUEUED),
            was_slow: AtomicBool::new(false),
            was_big: AtomicBool::new(false),
            made: OnceLock::new(),
            key: key.finalize().to_hex()[..32].to_owned(),
            used: AtomicBool::new(false),
            big,
            formats,
            variant: OnceLock::new(),
            waited_us: AtomicU64::new(0),
            bake: AtomicU8::new(0),
            bake_waited: AtomicU64::new(0),
            #[cfg(test)]
            held: Mutex::new(None),
        }
    }

    /// Tests: a pending pipeline of `shaders` whose making takes `delay` and
    /// gives `made`, a host pipeline made by the test itself.
    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn held_back(shaders: Vec<Arc<Shader>>, delay: Duration, made: HostPipeline) -> Pending {
        let p = Pending::new(shaders, None);
        *p.held.lock().unwrap() = Some((delay, Some(made)));
        p
    }

    pub(super) fn key(&self) -> &str {
        &self.key
    }

    /// Makes the host pipeline once (on this thread, or waits for the
    /// thread making it). Never takes the thread down: a pipeline that
    /// panics, or would be made inside the making of
    /// [`MAKING_DEPTH`] others on this thread, gets no host pipeline and is
    /// warned about by name; one whose translation reached the stack guard
    /// is refused and named too.
    fn make(&self) {
        thread_local! {
            /// How many pipelines are being made on this thread, one inside the other.
            static MAKING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        self.make_with(|| {
            // Tests: held back, then the test's own pipeline (inside the catch, as a real build).
            #[cfg(test)]
            if let Some((delay, made)) = self.held.lock().unwrap_or_else(|e| e.into_inner()).take() {
                std::thread::sleep(delay);
                return made;
            }
            if known_bad(&self.key) {
                return None;
            }
            let depth = MAKING.get();
            if depth >= MAKING_DEPTH {
                tracing::warn!(
                    pipeline = %hashes(self),
                    key = %self.key,
                    depth,
                    "host pipeline not made: made inside the making of other pipelines; it gets none"
                );
                return None;
            }
            MAKING.set(depth + 1);
            let pipeline = hashes(self);
            let (made, compile) = super::library::measure_compile(|| {
                refused_on_panic(&pipeline, &self.key, || {
                    HostPipeline::new(&self.shaders, self.graphics.as_deref())
                })
            });
            MAKING.set(depth);
            if made.is_some()
                && let Some(duration) = compile
            {
                super::library::note_time(&self.key, duration.as_millis() as u64);
            }
            if made.is_none() && self.shaders.iter().any(|s| s.too_deep()) {
                tracing::warn!(
                    pipeline = %pipeline,
                    key = %self.key,
                    "host pipeline not made: a shader's translation recursed past the stack guard; its draws are dropped"
                );
            }
            made
        });
    }

    fn make_with(&self, build: impl FnOnce() -> Option<HostPipeline>) {
        self.made.get_or_init(|| {
            let pipeline = hashes(self);
            refused_on_panic(&pipeline, &self.key, build)
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Runs `make()`, taking any panic as a refusal (#73, revocx@f87ae8fc).
/// Unwound past the worker, a panic would end it with `made` never set: the
/// pipeline would stay MAKING for good (never queued again), its place in
/// [`WAITING`] and a slow slot ([`Queue::slow_now`]) would never be given back,
/// and every frame that binds it would wait for it again.
fn refused_on_panic(
    pipeline: &str,
    key: &str,
    make: impl FnOnce() -> Option<HostPipeline>,
) -> Option<HostPipeline> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(make)) {
        Ok(made) => made,
        Err(panic) => {
            let what = panic
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            tracing::warn!(
                pipeline,
                key,
                panic = %what,
                "host pipeline not made: making it panicked; its draws are dropped"
            );
            None
        }
    }
}

/// Why a pipeline has no host pipeline (diagnostics): left out on purpose
/// ([`left_out`]), its shaders that do not translate, else "refused" or
/// "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    if let Some(why) = p.left_out {
        return Some(format!("left out on purpose: {why}"));
    }
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// The hashes of the shaders `p` is made of.
pub(crate) fn hashes(p: &Pending) -> String {
    let hashes: Vec<&str> = p.shaders.iter().map(|s| s.hash.as_str()).collect();
    hashes.join("+")
}

/// Whether `victory warm` listed this pipeline in `warm-bad.txt` for the
/// current translator/driver fingerprint (`avatarmanz#170` + `belobug#294` / T12).
/// `VICTORY_WARM_BAD=0` ignores the list.
fn known_bad(key: &str) -> bool {
    static BAD: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    let bad = BAD.get_or_init(|| {
        if super::known::bad_list_disabled() {
            return Default::default();
        }
        let Some(dir) = super::library::folder() else {
            return Default::default();
        };
        let text = std::fs::read_to_string(dir.join(super::known::WARM_BAD_FILE)).unwrap_or_default();
        if text.is_empty() {
            return Default::default();
        }
        let bad = super::known::parse_bad_keys(&text, &super::known::fingerprint());
        if !bad.is_empty() {
            tracing::info!(
                pipelines = bad.len(),
                "warm-bad.txt: these pipelines are not made (VICTORY_WARM_BAD=0 makes them)"
            );
        }
        bad
    });
    let listed = bad.contains(key);
    if listed {
        tracing::warn!(key, "pipeline listed in warm-bad.txt not made; its draws are dropped");
    }
    listed
}

/// The most pipelines being made at once on one thread, one inside the
/// other. Making a pipeline never needs another today; a path that comes
/// back into [`Pending::make`] from inside it (a fallback that asks for a
/// pipeline again) would otherwise recurse until the thread's stack runs
/// out, and a stack overflow ends the process.
const MAKING_DEPTH: usize = 4;

/// Default stack size reserved for each pipeline worker (reserved virtual
/// address space, committed on demand). Large shader translations and host
/// driver compiles take deep stacks; override with `VICTORY_PIPELINE_STACK_MB`
/// (minimum 8 MiB).
const WORKER_STACK: usize = 32 << 20;

/// `VICTORY_PIPELINE_STACK_MB`: the stack each worker is given (reserved, not
/// committed; default 32 MiB, minimum 8 MiB).
fn worker_stack() -> usize {
    std::env::var("VICTORY_PIPELINE_STACK_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|mb| *mb >= 8)
        .map_or(WORKER_STACK, |mb| mb << 20)
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
fn wait_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_MS")
            .ok()
            .and_then(|value| value.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per frame");
        Duration::from_millis(millis)
    })
}

/// As [`wait_budget`], for passes over the screen (`VICTORY_SCREEN_WAIT_MS`,
/// 10 s; 0: like the others). Below the title's 30 s watchdog.
fn screen_budget() -> Duration {
    static BUDGET: OnceLock<Duration> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let millis = std::env::var("VICTORY_SCREEN_WAIT_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(10_000);
        Duration::from_millis(millis)
    })
}

/// Waiting allowed for one pipeline over all frames, `None` for no limit
/// (#73). The frame's budget alone let a pipeline whose build outlasts it,
/// or that is never made, take the whole budget again in every frame that
/// binds it. Past it a draw is dropped at once, as one past the frame's
/// budget, and finds the pipeline when a worker has made it.
/// `VICTORY_PIPELINE_WAIT_EACH_MS` (500 by default; 0: no limit, as before).
/// Passes over the screen are allowed their own budget ([`screen_budget`]),
/// once in all instead of in every frame.
fn each_budget(screen: bool) -> Option<Duration> {
    static EACH: OnceLock<Option<Duration>> = OnceLock::new();
    let each = *EACH.get_or_init(|| {
        let millis = std::env::var("VICTORY_PIPELINE_WAIT_EACH_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(500);
        tracing::info!(millis, "host pipeline wait budget per pipeline (0: none)");
        (millis != 0).then(|| Duration::from_millis(millis))
    });
    each.map(|each| if screen { screen_budget() } else { each })
}

/// What is left of a pipeline's own budget (`each`) once `waited` was
/// waited for it.
fn pipeline_left(each: Option<Duration>, waited: Duration) -> Duration {
    each.map_or(Duration::MAX, |each| each.saturating_sub(waited))
}

/// Whether passes over the screen go before the others.
fn screens_first() -> bool {
    !screen_budget().is_zero()
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Draws and dispatches (direct and indirect) asked of a pipeline left out on
/// purpose ([`left_out`]), since the last [`take_left_out`].
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

/// See [`LEFT_OUT`] (for the frame line).
pub(crate) fn take_left_out() -> u64 {
    LEFT_OUT.swap(0, Ordering::Relaxed)
}

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Pipelines made again for the formats bound at a draw, since the start.
pub(crate) static VARIANTS: AtomicU64 = AtomicU64::new(0);

/// Whether a draw into views of other formats than its pipeline declares gets
/// a host pipeline for those formats ([`for_formats`]); `VICTORY_TARGET_VARIANTS=0`
/// sends such a draw with the title's pipeline, as before.
fn variants_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TARGET_VARIANTS").is_none_or(|v| v != "0"))
}

/// The host pipeline for a draw with `p` into views of the formats `bound`,
/// which `p` does not declare (`host::formats_differ`): that of the same
/// shaders and state for those formats.
#[cold]
pub(crate) fn for_formats<'a>(p: &'a Arc<Pending>, bound: &TargetFormats) -> Option<&'a HostPipeline> {
    match p.graphics.as_deref() {
        Some(g) if variants_on() => ready(variant(p, g, &super::host::formats_for(&p.formats, bound))),
        _ => ready(p),
    }
}

/// The pipeline of `p`'s shaders and its state `g` for the formats `bound`:
/// found in the chain that starts at `p`, or added to it.
fn variant<'a>(p: &'a Arc<Pending>, g: &GraphicsState, bound: &TargetFormats) -> &'a Arc<Pending> {
    let mut at = p;
    for _ in 0..64 {
        let next = at.variant.get_or_init(|| {
            let so_far = VARIANTS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::info!(
                pipeline = ?p.shaders.iter().map(|s| s.hash.as_str()).collect::<Vec<_>>(),
                declared = ?p.formats,
                bound = ?bound,
                so_far,
                "a pipeline is made again for the render target formats bound at its draw (eight render targets, then depth; VICTORY_TARGET_VARIANTS=0: off)"
            );
            Arc::new(Pending::new(p.shaders.clone(), Some(Box::new(g.with_formats(bound)))))
        });
        if next.formats == *bound {
            return next;
        }
        at = next;
    }
    p
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    if p.left_out.is_some() {
        LEFT_OUT.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    // A still-pending pipeline was requested by the title too. Prewarm it
    // on the next launch, even if this run never got to use it.
    if !p.used.load(Ordering::Relaxed) && !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
    }
    if p.made.get().is_none() {
        start(p, REQUESTED);
        wait(p, this_frame());
    }
    p.made.get()?.as_ref()
}

/// Makes `p` on this thread if it is not made yet (waiting for a worker
/// that is making it); whether it has a host pipeline.
pub(crate) fn now(p: &Arc<Pending>) -> bool {
    if p.left_out.is_some() {
        return false;
    }
    p.make();
    p.made.get().is_some_and(|made| made.is_some())
}

/// At the title's creation of a pipeline: starts it at once if an earlier
/// run drew with it (during loading, so the world's first frames find it),
/// or if it is a confirmed opening-scene / bake producer.
pub(crate) fn early(p: &Arc<Pending>) {
    if p.left_out.is_some() {
        return;
    }
    if !p.shaders.is_empty() && (p.scene_input || super::library::wanted_early(&p.key)) {
        super::library::EARLY.fetch_add(1, Ordering::Relaxed);
        start(p, if p.scene_input { REQUESTED } else { EARLY });
    }
}

/// Whether the frame's budget is one for all threads together: a thread
/// that waits takes what is left of it and gives back what it did not
/// use. Counted only when a wait had ended, the budget was one per thread:
/// each of the title's five recording threads began its first wait of a
/// frame with nothing counted yet and waited the whole half second, 2.5 s
/// of waiting in every frame in which pipelines were being made (runs
/// 34-49: "2504 ms waiting for pipelines" in each such frame).
/// On by default; `VICTORY_PIPELINE_WAIT_SHARED=0` counts as before.
fn shared_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_WAIT_SHARED").is_none_or(|v| v != "0"))
}

/// Waits for `p` while frame `frame` and `p` itself ([`each_budget`]) have
/// budget left, and not past the deadline of the frame's bake waits if one
/// began ([`BAKE_CEILING`]).
fn wait(p: &Pending, frame: u64) {
    wait_in(p, frame, &BAKE_DEADLINE);
}

/// [`wait`], with the bake deadlines in `deadlines`.
fn wait_in(p: &Pending, frame: u64, deadlines: &Mutex<Option<(u64, Instant)>>) {
    #[cfg(test)]
    if TEST_NO_BUDGET.get() {
        return;
    }
    let screen = p.screen && screens_first();
    let budget = if screen { screen_budget() } else { wait_budget() };
    if budget.is_zero() {
        return;
    }
    let own = pipeline_left(
        each_budget(screen),
        Duration::from_micros(p.waited_us.load(Ordering::Relaxed)),
    );
    if own.is_zero() {
        return;
    }
    let until_deadline =
        deadline_of(deadlines, frame).map(|until| until.saturating_duration_since(Instant::now()));
    // The frame the budget belongs to, and what was waited of it (or is
    // taken by a thread waiting now); of the passes over the screen too.
    static SPENT: [Mutex<(u64, Duration)>; 2] = [const { Mutex::new((u64::MAX, Duration::ZERO)) }; 2];
    let spent_of = &SPENT[usize::from(screen)];
    let shared = shared_budget();
    let left = {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        if spent.0 != frame {
            *spent = (frame, Duration::ZERO);
        }
        let left = budget
            .saturating_sub(spent.1)
            .min(own)
            .min(until_deadline.unwrap_or(Duration::MAX));
        if shared {
            spent.1 += left;
        }
        left
    };
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(held);
    let waited = started.elapsed().min(left);
    p.waited_us.fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    if screen && waited > Duration::from_millis(500) {
        tracing::info!(
            ms = waited.as_millis() as u64,
            made = p.made.get().is_some(),
            shaders = ?p.shaders,
            "a pass over the screen was waited for (VICTORY_SCREEN_WAIT_MS=0: dropped past half a second a frame)"
        );
    }
    {
        let mut spent = spent_of.lock().unwrap_or_else(|e| e.into_inner());
        // A frame that began meanwhile has its own budget.
        if spent.0 == frame {
            if shared {
                spent.1 = spent.1.saturating_sub(left - waited);
            } else {
                spent.1 += waited;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        crate::copystat::C::PipelineWaitUs,
        started.elapsed().as_micros() as u64,
    );
}

/// Before a draw with `p`: if it is not made yet and the draw is one of the
/// title's bakes (by `p`'s shaders, [`is_bake`], else `by_targets`), waits
/// for it ([`wait_for_bake`]); a bake whose pipeline failed to make is
/// named once. Nothing with `VICTORY_BAKE_WAIT=0` ([`bake_wait`]).
pub(crate) fn wait_if_bake(p: &Arc<Pending>, by_targets: impl FnOnce() -> bool) {
    if matches!(p.made.get(), Some(Some(_))) || p.left_out.is_some() || !bake_wait() {
        return;
    }
    if !is_bake(&p.shaders) && !by_targets() {
        return;
    }
    wait_for_bake(p, bake_deadline, BAKE_CEILING);
}

/// Waits for `p`, a bake's pipeline, to be made, until `deadline` (the
/// frame's, shared by all its bake waits: [`BAKE_CEILING`]), with no budget
/// of the frame's: a bake the title draws once and that is dropped stays
/// missing for the run. Moves `p` to the front of the queue first. A pipeline
/// waited for `cap` in all is not waited for again.
fn wait_for_bake(p: &Arc<Pending>, deadline: impl FnOnce() -> Instant, cap: Duration) {
    if p.made.get().is_none() && p.bake.load(Ordering::Relaxed) & BAKE_CAPPED == 0 {
        let until = deadline();
        let started = Instant::now();
        hurry(p);
        let (lock, done) = &DONE;
        let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
        while p.made.get().is_none() {
            let rest = until.saturating_duration_since(Instant::now());
            if rest.is_zero() {
                break;
            }
            held = done.wait_timeout(held, rest).unwrap_or_else(|e| e.into_inner()).0;
        }
        drop(held);
        let ms = started.elapsed().as_millis() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::PipelineWaitUs, started.elapsed().as_micros() as u64);
        if p.made.get().is_none() {
            let all = p.bake_waited.fetch_add(ms, Ordering::Relaxed) + ms;
            if all >= cap.as_millis() as u64 {
                if p.bake.fetch_or(BAKE_CAPPED, Ordering::Relaxed) & BAKE_CAPPED == 0 {
                    tracing::warn!(
                        ms = all,
                        shaders = %hashes(p),
                        "a character bake's pipeline was not made in {all} ms of waits: its draws are dropped and not waited for again"
                    );
                }
            } else if p.bake.fetch_or(BAKE_LATE, Ordering::Relaxed) & BAKE_LATE == 0 {
                tracing::warn!(
                    ms,
                    shaders = %hashes(p),
                    "a character bake's pipeline was not made by the frame's deadline ({} ms for all bake waits of a frame): this draw is dropped",
                    cap.as_millis()
                );
            }
            return;
        }
        if matches!(p.made.get(), Some(Some(_))) && p.bake.fetch_or(BAKE_SAID, Ordering::Relaxed) & BAKE_SAID == 0 {
            tracing::info!(
                ms,
                shaders = %hashes(p),
                "a character bake waited {ms} ms for its pipeline (VICTORY_BAKE_WAIT=0: dropped)"
            );
        }
    }
    if matches!(p.made.get(), Some(None)) && p.bake.fetch_or(BAKE_FAILED, Ordering::Relaxed) & BAKE_FAILED == 0 {
        tracing::warn!(shaders = %hashes(p), "a character bake's pipeline could not be made: its draws are dropped");
    }
}

/// Moves `p` to the front of the queue, before every other, if no worker is
/// making it yet. With no workers (none of their threads started) it makes
/// it here, on the title's recording thread, as before.
fn hurry(p: &Arc<Pending>) {
    if !workers() {
        start(p, REQUESTED);
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.put_first(p) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        AVAILABLE.notify_all();
    }
}

const NOT_QUEUED: u8 = 0;
const EARLY: u8 = 1;
const REQUESTED: u8 = 2;
const MAKING: u8 = 3;

/// How many workers may make pipelines at once that are known to take long
/// and that no draw has asked for (asked for too, with [`low_memory`]): a
/// quarter of them ([`slow_limit_of`]). On a fresh cache (a change of the
/// translator or the driver) the early list begins with programs that take
/// tens of seconds each: all 16 workers were in them through the whole of
/// the title's loading, 97 pipelines made in 20 s, and the first minute and
/// a half of the world ran at 0.5 to 1.6 s a frame, dropping up to 2,900
/// draws a frame (run shaders-1).
/// `VICTORY_PIPELINE_SLOW=0`: in the order the title creates them, as before.
fn slow_limit() -> usize {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        if std::env::var_os("VICTORY_PIPELINE_SLOW").is_some_and(|v| v == "0") {
            usize::MAX
        } else {
            slow_limit_of(configured_workers())
        }
    })
}

/// A quarter of `workers`, at least one: of the workers there are
/// ([`configured_workers`], `VICTORY_PIPELINE_WORKERS` included), not of the
/// default for the processors (with 4 workers asked on 32 processors, 4 of
/// them could be in long ones at once).
fn slow_limit_of(workers: usize) -> usize {
    (workers / 4).max(1)
}

/// Whether pipelines known to take long count against [`slow_limit`] when a
/// draw or a pass over the screen asks for them too, not only when they were
/// started early (`VICTORY_PIPELINE_LOW_MEMORY=1`; off by default). Those
/// keep their place ahead of the early ones and take the next free slot,
/// and quick ones go on beside them while they wait; a pipeline asked for
/// can then wait behind a long one that is being made. For runs short of
/// memory: each long driver compile holds hundreds of MB while it runs, and
/// unbounded, first uses could start one on every worker (#164). Known is
/// all there is to go on: a pipeline the library holds is counted too.
fn low_memory() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_PIPELINE_LOW_MEMORY").is_some_and(|v| v == "1");
        if on {
            tracing::info!(slow_limit = slow_limit(), "pipelines known to take long are limited at first use too");
        }
        on
    })
}

/// Small pipelines before big compute programs, and the big ones on at most
/// [`big_workers`] workers (`VICTORY_PIPELINE_SMALL_FIRST=1`; off by default).
fn small_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_SMALL_FIRST").is_some_and(|v| v == "1"))
}

/// The size of a compute program's container from which it counts as big
/// ([`small_first`]): 16 KiB, or `VICTORY_PIPELINE_BIG_KB`.
fn big_bytes() -> usize {
    static KB: OnceLock<usize> = OnceLock::new();
    *KB.get_or_init(|| {
        std::env::var("VICTORY_PIPELINE_BIG_KB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(16)
    }) << 10
}

/// The workers that may make big ones at once ([`small_first`]): all but 3
/// (at least 1), or `VICTORY_PIPELINE_BIG_WORKERS`.
fn big_workers() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_PIPELINE_BIG_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| configured_workers().saturating_sub(3))
            .max(1)
    })
}

struct Queue {
    /// Requested passes over the screen: before all others, and the only ones
    /// [`SCREEN_WORKERS`] take.
    screen: VecDeque<Arc<Pending>>,
    early: VecDeque<Arc<Pending>>,
    /// Those of the early ones known to take long, and how many of them are
    /// being made ([`slow_limit`]).
    slow: VecDeque<Arc<Pending>>,
    slow_now: usize,
    requested: VecDeque<Arc<Pending>>,
    /// Requested ones known to take long, passes over the screen and others
    /// ([`low_memory`]; else they are in `screen` and `requested`): counted
    /// in `slow_now`, and before the early ones known to take long.
    slow_screen: VecDeque<Arc<Pending>>,
    slow_requested: VecDeque<Arc<Pending>>,
    /// With [`small_first`]: big compute programs ([`big_bytes`]), taken after
    /// smaller pipelines of the same priority and capped at [`big_workers`].
    requested_big: VecDeque<Arc<Pending>>,
    early_big: VecDeque<Arc<Pending>>,
    big_making: usize,
}

impl Queue {
    const fn new() -> Self {
        Self {
            screen: VecDeque::new(),
            early: VecDeque::new(),
            slow: VecDeque::new(),
            slow_now: 0,
            requested: VecDeque::new(),
            slow_screen: VecDeque::new(),
            slow_requested: VecDeque::new(),
            requested_big: VecDeque::new(),
            early_big: VecDeque::new(),
            big_making: 0,
        }
    }

    /// Queues an unrequested pipeline or promotes one queued at creation.
    /// Returns whether it is new to the queue, or `None` if nothing changed.
    fn push(&mut self, p: &Arc<Pending>, priority: u8) -> Option<bool> {
        let slow = slow_limit() != usize::MAX && super::library::slow(&p.key);
        self.push_with(p, priority, slow, low_memory(), small_first())
    }

    /// As [`Queue::push`], with `low_memory` and `small_first` off.
    #[cfg(test)]
    fn push_as(&mut self, p: &Arc<Pending>, priority: u8, slow: bool) -> Option<bool> {
        self.push_with(p, priority, slow, false, false)
    }

    /// As [`Queue::push`], selecting `low_memory` explicitly (`small_first` off).
    #[cfg(test)]
    fn push_in(&mut self, p: &Arc<Pending>, priority: u8, slow: bool, low_memory: bool) -> Option<bool> {
        self.push_with(p, priority, slow, low_memory, false)
    }

    /// As [`Queue::push`], selecting `small_first` split explicitly (`slow` / `low_memory` off).
    #[cfg(test)]
    fn push_split(&mut self, p: &Arc<Pending>, priority: u8, split: bool) -> Option<bool> {
        self.push_with(p, priority, false, false, split)
    }

    fn push_with(
        &mut self,
        p: &Arc<Pending>,
        priority: u8,
        slow: bool,
        low_memory: bool,
        split_big: bool,
    ) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev >= priority {
            return None;
        }
        p.queue_state.store(priority, Ordering::Relaxed);
        let limited = slow && (priority != REQUESTED || low_memory);
        let big = split_big && p.big;
        let list = match (priority == REQUESTED, p.screen && screens_first(), limited, big) {
            (true, true, false, _) => &mut self.screen,
            (true, true, true, _) => &mut self.slow_screen,
            (true, false, true, _) => &mut self.slow_requested,
            (true, false, false, true) => &mut self.requested_big,
            (true, false, false, false) => &mut self.requested,
            (false, _, true, _) => &mut self.slow,
            (false, _, false, true) => &mut self.early_big,
            (false, _, false, false) => &mut self.early,
        };
        list.push_back(p.clone());
        Some(prev == NOT_QUEUED)
    }

    /// Puts `p` before every other pipeline, out of whichever list held it
    /// (requested, on the list workers take first; once only, so it is made
    /// and counted once). Returns whether it is new to the queue, or `None`
    /// if a worker is making it already.
    fn put_first(&mut self, p: &Arc<Pending>) -> Option<bool> {
        let prev = p.queue_state.load(Ordering::Relaxed);
        if prev == MAKING {
            return None;
        }
        if prev != NOT_QUEUED {
            for list in [
                &mut self.screen,
                &mut self.slow_screen,
                &mut self.requested,
                &mut self.slow_requested,
                &mut self.requested_big,
                &mut self.early,
                &mut self.slow,
                &mut self.early_big,
            ] {
                list.retain(|q| !Arc::ptr_eq(q, p));
            }
        }
        p.queue_state.store(REQUESTED, Ordering::Relaxed);
        if screens_first() {
            self.screen.push_front(p.clone());
        } else {
            self.requested.push_front(p.clone());
        }
        Some(prev == NOT_QUEUED)
    }

    #[cfg(test)]
    fn pop(&mut self, screens_only: bool, slow_limit: usize) -> Option<Arc<Pending>> {
        self.pop_with(screens_only, slow_limit, None)
    }

    /// The next pipeline to make: passes over the screen, then requested
    /// ones (small before big when `big_cap` is set), then early ones; of
    /// each, one known to take long only while fewer than `slow_limit` such
    /// are being made, and big compute programs only while fewer than
    /// `big_cap` such are being made. Workers that make passes over the
    /// screen alone (`screens_only`) take nothing else.
    fn pop_with(&mut self, screens_only: bool, slow_limit: usize, big_cap: Option<usize>) -> Option<Arc<Pending>> {
        // An entry can have been promoted and claimed already: an early one
        // is then in a requested list too.
        let unclaimed = |list: &mut VecDeque<Arc<Pending>>, state: u8| {
            std::iter::from_fn(|| list.pop_front()).find(|p| p.queue_state.load(Ordering::Relaxed) == state)
        };
        let free = self.slow_now < slow_limit;
        let big_ok = big_cap.is_some_and(|cap| self.big_making < cap);
        let mut slow = false;
        let mut big = false;
        let mut p = unclaimed(&mut self.screen, REQUESTED);
        if p.is_none() && free {
            p = unclaimed(&mut self.slow_screen, REQUESTED);
            slow = p.is_some();
        }
        if p.is_none() && !screens_only {
            p = unclaimed(&mut self.requested, REQUESTED);
            if p.is_none() && free {
                p = unclaimed(&mut self.slow_requested, REQUESTED);
                slow = p.is_some();
            }
            if p.is_none() && big_ok {
                p = unclaimed(&mut self.requested_big, REQUESTED);
                big = p.is_some();
            }
            if p.is_none() {
                p = unclaimed(&mut self.early, EARLY);
            }
            if p.is_none() && free {
                p = unclaimed(&mut self.slow, EARLY);
                slow = p.is_some();
            }
            if p.is_none() && big_ok {
                p = unclaimed(&mut self.early_big, EARLY);
                big = p.is_some();
            }
        }
        let p = p?;
        if slow {
            p.was_slow.store(true, Ordering::Relaxed);
            self.slow_now += 1;
        }
        if big {
            p.was_big.store(true, Ordering::Relaxed);
            self.big_making += 1;
        }
        p.queue_state.store(MAKING, Ordering::Relaxed);
        Some(p)
    }

    /// A big one ([`Queue::pop_with`] with a cap) is made: room for the next.
    fn big_done(&mut self) {
        self.big_making = self.big_making.saturating_sub(1);
    }
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue::new());
static AVAILABLE: Condvar = Condvar::new();

/// Start or promote work for a draw without waiting behind the entire early
/// list. Queue changes and worker claims happen under the same lock.
fn start(p: &Arc<Pending>, priority: u8) {
    if p.queue_state.load(Ordering::Relaxed) >= priority {
        return;
    }
    if !workers() {
        if p.queue_state.swap(MAKING, Ordering::Relaxed) == NOT_QUEUED {
            p.make();
        }
        return;
    }
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(new) = queue.push(p, priority) {
        if new {
            PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        // (One woken could be a worker that takes passes over the screen
        // alone: it would leave the pipeline to nobody.)
        AVAILABLE.notify_all();
    }
}

/// Workers that make passes over the screen alone, besides the others.
const SCREEN_WORKERS: usize = 2;

/// Number of dedicated screen-pass workers: 1 on `<= 8`-thread CPUs so
/// cold shader compilation leaves core headroom for Windows/audio threads,
/// 2 on wider CPUs.
fn screen_workers_for(processors: usize) -> usize {
    if processors <= 8 { 1 } else { SCREEN_WORKERS }
}

/// Thread priority for a pipeline compiler worker. Because `victory-hle` runs
/// the process at `ABOVE_NORMAL_PRIORITY_CLASS` (base priority 10), Win32
/// `THREAD_PRIORITY_BELOW_NORMAL` resolves to priority 9 (above Windows DWM,
/// audio, and input at priority 8), while `THREAD_PRIORITY_LOWEST` resolves
/// to priority 8 (strictly below title threads without preempting Windows).
/// On `<= 8`-thread CPUs (`!spare_cpu`), keep screen workers at
/// `THREAD_PRIORITY_LOWEST` too so compiler threads never preempt Windows.
fn worker_priority_for(screens_only: bool, lowest_enabled: bool, spare_cpu: bool) -> i32 {
    use windows::Win32::System::Threading::{
        THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_LOWEST,
    };
    if !spare_cpu || (!screens_only && lowest_enabled) {
        THREAD_PRIORITY_LOWEST.0
    } else {
        THREAD_PRIORITY_BELOW_NORMAL.0
    }
}

fn next(screens_only: bool) -> Arc<Pending> {
    let big_cap = small_first().then(big_workers);
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some(p) = queue.pop_with(screens_only, slow_limit(), big_cap) {
            return p;
        }
        queue = AVAILABLE.wait(queue).unwrap_or_else(|e| e.into_inner());
    }
}

/// Bytes left for Windows commit, or `u64::MAX` if unavailable.
fn available_commit_bytes() -> u64 {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    if ok { m.ullAvailPageFile } else { u64::MAX }
}

/// Caps pipeline workers under low Windows commit headroom so concurrent
/// driver shader compiles do not trigger immediate OOM. Explicit
/// `VICTORY_PIPELINE_WORKERS` stays bounded under severe commit pressure.
fn worker_count_for_commit(workers: usize, available_commit: u64) -> usize {
    let mib = 1024 * 1024;
    let cap = if available_commit < 512 * mib {
        1
    } else if available_commit < 1536 * mib {
        2
    } else if available_commit < 3072 * mib {
        4
    } else {
        workers
    };
    workers.min(cap).max(1)
}

/// How many workers make pipelines: `asked` (`VICTORY_PIPELINE_WORKERS`, 1 to
/// 64), else two thirds of the logical processors, 2 to 16 (2 to 8 on <=32 GiB
/// RAM), capped further under low Windows commit headroom.
#[cfg(test)]
fn worker_count(asked: Option<usize>, processors: usize) -> usize {
    worker_count_for(asked, processors, false, u64::MAX)
}

fn worker_count_for(
    asked: Option<usize>,
    processors: usize,
    limited_ram: bool,
    available_commit: u64,
) -> usize {
    let base = match asked {
        Some(n) => n.clamp(1, 64),
        None if limited_ram => (processors * 3 / 4).clamp(2, 8),
        None => (processors * 2 / 3).clamp(2, 16),
    };
    worker_count_for_commit(base, available_commit)
}

/// [`worker_count_for`] of this machine, `VICTORY_PIPELINE_WORKERS`, host RAM
/// tier, and the given Windows commit headroom.
fn configured_workers_with(available_commit: u64) -> usize {
    worker_count_for(
        std::env::var("VICTORY_PIPELINE_WORKERS")
            .ok()
            .and_then(|v| v.trim().parse().ok()),
        std::thread::available_parallelism().map_or(2, |n| n.get()),
        crate::residency::limited_host_ram(),
        available_commit,
    )
}

/// [`configured_workers_with`] for current Windows commit headroom.
fn configured_workers() -> usize {
    configured_workers_with(available_commit_bytes())
}

/// Starts the workers ([`configured_workers_with`]) on first use.
fn workers() -> bool {
    static RUNNING: OnceLock<bool> = OnceLock::new();
    *RUNNING.get_or_init(|| {
        let mut running = false;
        let available_commit = available_commit_bytes();
        let workers = configured_workers_with(available_commit);
        tracing::info!(
            workers,
            available_commit_mib = available_commit / (1024 * 1024),
            "pipeline workers"
        );
        if small_first() {
            tracing::info!(
                workers,
                big_workers = big_workers(),
                big_kb = big_bytes() >> 10,
                "host pipelines: small ones first, big compute programs on at most big_workers workers"
            );
        }
        let processors = std::thread::available_parallelism().map_or(2, |n| n.get());
        let spare_cpu = crate::cores::spare_cpu_headroom();
        let screens = if screens_first() { screen_workers_for(processors) } else { 0 };
        for i in 0..workers + screens {
            let screens_only = i >= workers;
            let spawned = std::thread::Builder::new()
                .name(format!("victory-pipelines-{i}"))
                .stack_size(worker_stack())
                .spawn(move || {
                    // Below the title's own threads (loading, recording),
                    // and the streaming one, which is below normal itself
                    // (`VICTORY_PIPELINE_LOWEST=0`: level with it, as before).
                    let lowest_enabled = std::env::var_os("VICTORY_PIPELINE_LOWEST").is_none_or(|v| v != "0");
                    let priority = worker_priority_for(screens_only, lowest_enabled, spare_cpu);
                    // SAFETY: a plain call on our own thread.
                    unsafe {
                        use windows::Win32::System::Threading::*;
                        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY(priority));
                    }
                    loop {
                        let p = next(screens_only);
                        let started = Instant::now();
                        p.make();
                        let was_slow = p.was_slow.load(Ordering::Relaxed);
                        let was_big = p.was_big.load(Ordering::Relaxed);
                        if was_slow || was_big {
                            {
                                let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                                if was_slow {
                                    queue.slow_now -= 1;
                                }
                                if was_big {
                                    queue.big_done();
                                }
                            }
                            AVAILABLE.notify_all();
                        }
                        if small_first() && p.big {
                            tracing::info!(
                                shaders = ?p.shaders,
                                ms = started.elapsed().as_millis() as u64,
                                "big host pipeline made"
                            );
                        }
                        // Save only once the queue drains to idle (never
                        // mid-batch; the idle saver thread handles trickles).
                        if WAITING.fetch_sub(1, Ordering::Relaxed) == 1 {
                            drained();
                        }
                    }
                });
            if let Err(e) = spawned {
                tracing::warn!(error = %e, "no pipeline worker");
            } else {
                running = true;
            }
        }
        running
    })
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (after such a batch at once, else at most every minute).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    let batch = PEAK.swap(0, Ordering::Relaxed) >= 10;
    if batch {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            "host pipelines all made"
        );
    }
    super::library::save_idle(batch);
}

/// The queue with [`low_memory`] on (#164), driven as the workers drive it:
/// no threads, no host device, no title data.
#[cfg(test)]
mod low_memory_tests {
    use super::*;

    fn job(screen: bool) -> Arc<Pending> {
        let mut p = Pending::new(Vec::new(), None);
        p.screen = screen;
        Arc::new(p)
    }

    /// What a worker does once it has made `p`.
    fn finish(queue: &mut Queue, p: &Pending) {
        if p.was_slow.load(Ordering::Relaxed) {
            queue.slow_now -= 1;
        }
    }

    fn pops(queue: &mut Queue, screens_only: bool, limit: usize, p: &Arc<Pending>) -> bool {
        queue.pop(screens_only, limit).is_some_and(|got| Arc::ptr_eq(&got, p))
    }

    /// One slot, held by an early long one: a long first use and a long pass
    /// over the screen wait, quick ones go on (one of them queued after the
    /// long first use, which heads its queue); then the slot goes to the
    /// pass over the screen, then to the first use, each once.
    #[test]
    fn requested_long_ones_wait_for_a_slot_while_quick_ones_go_on() {
        let (held, first_use, screen) = (job(false), job(false), job(true));
        let (quick_use, quick_early) = (job(false), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, EARLY, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.slow_now, 1);

        assert_eq!(queue.push_in(&first_use, REQUESTED, true, true), Some(true));
        assert_eq!(queue.push_in(&screen, REQUESTED, true, true), Some(true));
        assert_eq!(queue.push_in(&quick_use, REQUESTED, false, true), Some(true));
        assert_eq!(queue.push_in(&quick_early, EARLY, false, true), Some(true));

        assert!(pops(&mut queue, false, 1, &quick_use));
        assert!(pops(&mut queue, false, 1, &quick_early));
        assert!(queue.pop(false, 1).is_none());
        assert!(queue.pop(true, 1).is_none());
        for quick in [&quick_use, &quick_early] {
            assert!(!quick.was_slow.load(Ordering::Relaxed));
            finish(&mut queue, quick);
        }
        assert_eq!(queue.slow_now, 1, "quick ones hold no slot");

        finish(&mut queue, &held);
        assert!(pops(&mut queue, false, 1, &screen));
        assert!(screen.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        finish(&mut queue, &screen);
        assert!(pops(&mut queue, false, 1, &first_use));
        assert!(first_use.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        finish(&mut queue, &first_use);
        assert_eq!(queue.slow_now, 0);
        assert!(queue.pop(false, 1).is_none());
    }

    /// A long one queued early and then drawn with is in two lists; the
    /// freed slot goes to it as a first use, ahead of an earlier early
    /// one, and it is made once.
    #[test]
    fn a_promoted_long_one_goes_before_the_early_ones_and_is_made_once() {
        let (held, early, promoted) = (job(false), job(false), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, EARLY, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.push_in(&early, EARLY, true, true), Some(true));
        assert_eq!(queue.push_in(&promoted, EARLY, true, true), Some(true));
        assert_eq!(queue.push_in(&promoted, REQUESTED, true, true), Some(false));
        assert_eq!(queue.push_in(&promoted, REQUESTED, true, true), None);
        assert!(queue.pop(false, 1).is_none());

        finish(&mut queue, &held);
        assert!(pops(&mut queue, false, 1, &promoted));
        finish(&mut queue, &promoted);
        assert!(pops(&mut queue, false, 1, &early));
        finish(&mut queue, &early);
        // The stale early entry of the promoted one is not made again.
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.slow_now, 0);
    }

    /// Workers that make passes over the screen alone take a long one too
    /// once a slot is free, and still nothing else.
    #[test]
    fn screen_workers_wait_for_a_slot_too() {
        let (held, screen, world) = (job(false), job(true), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, REQUESTED, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.push_in(&screen, REQUESTED, true, true), Some(true));
        assert_eq!(queue.push_in(&world, REQUESTED, true, true), Some(true));
        assert!(queue.pop(true, 1).is_none());
        finish(&mut queue, &held);
        assert!(pops(&mut queue, true, 1, &screen));
        finish(&mut queue, &screen);
        assert!(queue.pop(true, 1).is_none());
        assert!(pops(&mut queue, false, 1, &world));
    }

    /// A cache hit: a pipeline made already is not queued at all, and one
    /// not known to take long (the library loads it in milliseconds) holds
    /// no slot. A miss known to take long waits for one.
    #[test]
    fn cache_hits_go_on_while_a_miss_waits() {
        let made = job(false);
        assert!(made.made.set(None).is_ok());
        assert!(ready(&made).is_none());
        assert_eq!(made.queue_state.load(Ordering::Relaxed), NOT_QUEUED);

        let (held, hit, miss) = (job(false), job(false), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, REQUESTED, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.push_in(&miss, REQUESTED, true, true), Some(true));
        assert_eq!(queue.push_in(&hit, REQUESTED, false, true), Some(true));
        assert!(pops(&mut queue, false, 1, &hit));
        assert!(!hit.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        finish(&mut queue, &held);
        assert!(pops(&mut queue, false, 1, &miss));
    }

    /// Without a pipeline library nothing is loaded, and a pipeline that took
    /// long in this run is known to: a later request for the same key is limited.
    #[test]
    fn without_a_library_a_pipeline_that_took_long_is_limited() {
        let held = job(false);
        // A key of its own: every pipeline of no shaders has the same one,
        // and the others' tests must not find it known to take long.
        let mut again = Pending::new(Vec::new(), None);
        again.key = "low-memory-test-took-long".to_owned();
        let again = Arc::new(again);
        super::super::library::note_time(&again.key, super::super::library::SLOW_MS);
        assert!(super::super::library::slow(&again.key));
        assert!(!super::super::library::slow(&held.key));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, REQUESTED, true, true), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        let slow = super::super::library::slow(&again.key);
        assert_eq!(queue.push_in(&again, REQUESTED, slow, true), Some(true));
        assert!(queue.pop(false, 1).is_none());
        finish(&mut queue, &held);
        assert!(pops(&mut queue, false, 1, &again));
    }

    /// The limit is a quarter of the workers there are, the switch's count
    /// included, and that many long first uses are made at once.
    #[test]
    fn the_limit_follows_the_worker_count_asked_for() {
        assert_eq!(slow_limit_of(worker_count(None, 24)), 4);
        assert_eq!(slow_limit_of(worker_count(Some(4), 32)), 1);
        assert_eq!(slow_limit_of(worker_count(Some(1), 32)), 1);
        assert_eq!(slow_limit_of(worker_count(Some(20), 4)), 5);
        assert_eq!(slow_limit_of(worker_count(Some(200), 4)), 16);

        let limit = slow_limit_of(worker_count(Some(8), 32));
        assert_eq!(limit, 2);
        let jobs: Vec<_> = (0..3).map(|_| job(false)).collect();
        let mut queue = Queue::new();
        for p in &jobs {
            assert_eq!(queue.push_in(p, REQUESTED, true, true), Some(true));
        }
        assert!(pops(&mut queue, false, limit, &jobs[0]));
        assert!(pops(&mut queue, false, limit, &jobs[1]));
        assert!(queue.pop(false, limit).is_none());
        finish(&mut queue, &jobs[0]);
        assert!(pops(&mut queue, false, limit, &jobs[2]));
    }

    /// With the switch off, a requested one known to take long is made at
    /// once, as before: over the screen or not, slot held or not.
    #[test]
    fn off_requested_long_ones_take_no_slot() {
        let (held, screen, world) = (job(false), job(true), job(false));
        let mut queue = Queue::new();
        assert_eq!(queue.push_in(&held, EARLY, true, false), Some(true));
        assert!(pops(&mut queue, false, 1, &held));
        assert_eq!(queue.push_in(&screen, REQUESTED, true, false), Some(true));
        assert_eq!(queue.push_in(&world, REQUESTED, true, false), Some(true));
        assert!(pops(&mut queue, true, 1, &screen));
        assert!(pops(&mut queue, false, 1, &world));
        assert!(!screen.was_slow.load(Ordering::Relaxed));
        assert!(!world.was_slow.load(Ordering::Relaxed));
        assert_eq!(queue.slow_now, 1);
        assert!(queue.slow_screen.is_empty() && queue.slow_requested.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warm_bad_lines_match_pending_keys_and_expire_on_fingerprint_change() {
        let p = Pending::new(Vec::new(), None);
        let fp = "0123456789abcdef";
        let line = super::super::known::format_bad_entry(p.key(), fp, "hung for 180 s");
        assert!(super::super::known::parse_bad_keys(&line, fp).contains(p.key()));
        assert!(!super::super::known::parse_bad_keys(&line, "fedcba9876543210").contains(p.key()));
    }

    #[test]
    fn worker_count_follows_the_processors_and_the_switch() {
        let plenty = u64::MAX;
        assert_eq!(worker_count(None, 1), 2);
        assert_eq!(worker_count(None, 24), 16);
        assert_eq!(worker_count(None, 64), 16);
        assert_eq!(worker_count(Some(0), 24), 1);
        assert_eq!(worker_count(Some(20), 24), 20);
        assert_eq!(worker_count_for(None, 8, true, plenty), 6);
        assert_eq!(worker_count_for(None, 16, true, plenty), 8);
        assert_eq!(worker_count_for(None, 24, true, plenty), 8);
        assert_eq!(worker_count_for(Some(12), 8, true, plenty), 12);
        assert_eq!(screen_workers_for(8), 1);
        assert_eq!(screen_workers_for(16), 2);
    }

    #[test]
    fn worker_priority_and_console_rect_screen_passes() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_PRIMITIVE_TOPOLOGY_TYPE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        };
        use windows::Win32::System::Threading::{
            THREAD_PRIORITY_BELOW_NORMAL, THREAD_PRIORITY_LOWEST,
        };

        assert_eq!(worker_priority_for(false, true, false), THREAD_PRIORITY_LOWEST.0);
        assert_eq!(worker_priority_for(true, true, false), THREAD_PRIORITY_LOWEST.0);
        assert_eq!(worker_priority_for(false, false, false), THREAD_PRIORITY_LOWEST.0);
        assert_eq!(worker_priority_for(false, true, true), THREAD_PRIORITY_LOWEST.0);
        assert_eq!(worker_priority_for(true, true, true), THREAD_PRIORITY_BELOW_NORMAL.0);

        let mut rect_screen = GraphicsState::default();
        rect_screen.depth.DepthEnable = false.into();
        rect_screen.depth.StencilEnable = false.into();
        rect_screen.targets.NumRenderTargets = 1;
        rect_screen.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        assert!(rect_screen.screen_pass());
        rect_screen.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(19);
        assert!(rect_screen.screen_pass());
        rect_screen.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(2);
        assert!(!rect_screen.screen_pass());
    }

    #[test]
    fn worker_count_is_capped_under_low_commit_headroom() {
        let mib = 1024 * 1024;
        assert_eq!(worker_count_for_commit(16, 256 * mib), 1);
        assert_eq!(worker_count_for_commit(16, 1024 * mib), 2);
        assert_eq!(worker_count_for_commit(16, 2048 * mib), 4);
        assert_eq!(worker_count_for_commit(16, 4096 * mib), 16);
        // Explicit ask is still bounded by severe pressure to avoid immediate OOM.
        assert_eq!(worker_count_for(Some(8), 24, true, 256 * mib), 1);
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(Vec::new(), None));
        assert!(ready(&p).is_none());
        assert_ne!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn a_pipelines_own_budget_is_what_was_not_waited_of_it() {
        let ms = Duration::from_millis;
        assert_eq!(pipeline_left(Some(ms(500)), ms(200)), ms(300));
        assert_eq!(pipeline_left(Some(ms(500)), ms(600)), Duration::ZERO);
        assert_eq!(pipeline_left(None, ms(60_000)), Duration::MAX);
    }

    /// A pipeline that is never made is waited for until its own budget is
    /// spent, then no more, frame after frame (#73).
    #[test]
    fn a_pipeline_that_stays_being_made_stops_taking_the_frame_budget() {
        let Some(each) = each_budget(false) else { return };
        if wait_budget().is_zero() {
            return;
        }
        let p = Pending::new(Vec::new(), None);
        // Never queued, so never made; 20 ms of its own budget left.
        let nearly = each.saturating_sub(Duration::from_millis(20));
        p.waited_us.store(nearly.as_micros() as u64, Ordering::Relaxed);

        let started = Instant::now();
        wait(&p, u64::MAX - 73);
        assert!(started.elapsed() >= Duration::from_millis(15));
        assert!(Duration::from_micros(p.waited_us.load(Ordering::Relaxed)) >= each - Duration::from_millis(1));

        // Later frames have their whole budget, the pipeline none.
        for frame in [u64::MAX - 72, u64::MAX - 71] {
            let started = Instant::now();
            wait(&p, frame);
            assert!(started.elapsed() < Duration::from_millis(10), "waited again in frame {frame}");
        }
    }

    /// A panic while making a pipeline is a refusal, not a worker that ends
    /// with the pipeline left "being made" for good (#73).
    #[test]
    fn a_panic_while_making_is_a_refusal() {
        assert!(refused_on_panic("test", "key", || panic!("(expected)")).is_none());
        let p = Pending::new(Vec::new(), None);
        p.made.get_or_init(|| refused_on_panic("test", &p.key, || panic!("(expected)")));
        assert!(matches!(p.made.get(), Some(None)));
    }

    #[test]
    fn pending_pipeline_is_recorded_for_the_next_launch() {
        let mut p = Pending::new(Vec::new(), None);
        p.key = "pending-pipeline-test".to_owned();
        // Simulate a worker that has taken the job but cannot finish it yet.
        p.queue_state.store(MAKING, Ordering::Relaxed);
        let p = Arc::new(p);

        assert!(!super::super::library::wanted_early(&p.key));
        assert!(ready(&p).is_none());
        assert!(p.made.get().is_none());
        assert!(super::super::library::wanted_early(&p.key));
    }

    #[test]
    fn draws_promote_early_pipelines_without_claiming_them_twice() {
        let earlier = Arc::new(Pending::new(Vec::new(), None));
        let promoted = Arc::new(Pending::new(Vec::new(), None));
        let requested = Arc::new(Pending::new(Vec::new(), None));
        let mut queue = Queue::new();

        assert_eq!(queue.push(&earlier, EARLY), Some(true));
        assert_eq!(queue.push(&promoted, EARLY), Some(true));
        assert_eq!(queue.push(&requested, REQUESTED), Some(true));
        assert_eq!(queue.push(&promoted, REQUESTED), Some(false));
        assert_eq!(queue.push(&promoted, REQUESTED), None);

        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &requested));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &promoted));
        assert_eq!(queue.push(&promoted, REQUESTED), None);
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &earlier));
        assert!(queue.pop(false, 1).is_none());
    }

    #[test]
    fn pipelines_known_to_take_long_leave_workers_for_the_others() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (long, longer, asked, quick) = (new(), new(), new(), new());
        let mut queue = Queue::new();
        for p in [&long, &longer, &asked] {
            assert_eq!(queue.push_as(p, EARLY, true), Some(true));
        }
        assert_eq!(queue.push_as(&quick, EARLY, false), Some(true));
        // The quick one first, then one long one at a time; one a draw asks
        // for waits for nobody.
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &quick));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &long));
        assert!(queue.pop(false, 1).is_none());
        assert_eq!(queue.push_as(&asked, REQUESTED, true), Some(false));
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &asked));
        assert!(!asked.was_slow.load(Ordering::Relaxed));
        assert!(queue.pop(false, 1).is_none());
        queue.slow_now -= 1;
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &longer));
        assert!(queue.pop(false, 1).is_none());
    }

    /// Passes over the screen go before all others, and workers of their own
    /// take nothing else.
    #[test]
    fn passes_over_the_screen_go_first() {
        let of = |screen| {
            let mut p = Pending::new(Vec::new(), None);
            p.screen = screen;
            Arc::new(p)
        };
        let (world, screen) = (of(false), of(true));
        let mut queue = Queue::new();
        assert_eq!(queue.push(&world, REQUESTED), Some(true));
        assert_eq!(queue.push(&screen, REQUESTED), Some(true));
        assert!(Arc::ptr_eq(&queue.pop(true, 1).unwrap(), &screen));
        assert!(queue.pop(true, 1).is_none());
        assert!(Arc::ptr_eq(&queue.pop(false, 1).unwrap(), &world));
    }

    /// A compute pipeline of a container of `kb` KiB.
    fn compute(kb: usize, fill: u8) -> Arc<Pending> {
        Arc::new(Pending::new(vec![super::super::shader("compute", &vec![fill; kb << 10])], None))
    }

    #[test]
    fn big_compute_programs_are_told_apart_by_size() {
        assert!(compute(64, 1).big);
        assert!(compute(16, 2).big);
        assert!(!compute(15, 3).big);
        assert!(!Arc::new(Pending::new(Vec::new(), None)).big);
    }

    /// With the split, requested small ones come before requested big ones,
    /// those before early ones, and no more big ones than the cap are made
    /// at once; without it, the order is the queue's.
    #[test]
    fn small_ones_go_first_and_big_ones_stay_within_the_cap() {
        let (big_a, big_c) = (compute(64, 4), compute(32, 5));
        let small_b = compute(1, 6);
        let small_early = compute(2, 7);
        let big_early = compute(20, 8);
        let mut queue = Queue::new();
        assert_eq!(queue.push_split(&big_a, REQUESTED, true), Some(true));
        assert_eq!(queue.push_split(&small_b, REQUESTED, true), Some(true));
        assert_eq!(queue.push_split(&big_c, REQUESTED, true), Some(true));
        assert_eq!(queue.push_split(&small_early, EARLY, true), Some(true));
        assert_eq!(queue.push_split(&big_early, EARLY, true), Some(true));

        let cap = Some(1);
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, cap).unwrap(), &small_b), "the requested small one first");
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, cap).unwrap(), &big_a), "then a requested big one");
        assert!(big_a.was_big.load(Ordering::Relaxed));
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, cap).unwrap(), &small_early), "the cap is reached: an early small one");
        assert!(queue.pop_with(false, 1, cap).is_none(), "only big ones left, and one is being made");
        queue.big_done();
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, cap).unwrap(), &big_c), "room again: the next requested big one");
        queue.big_done();
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, cap).unwrap(), &big_early));
        assert!(queue.pop_with(false, 1, cap).is_none());

        // Promoted from early to requested, a big one is taken once.
        let promoted = compute(48, 9);
        assert_eq!(queue.push_split(&promoted, EARLY, true), Some(true));
        assert_eq!(queue.push_split(&promoted, REQUESTED, true), Some(false));
        queue.big_done();
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, cap).unwrap(), &promoted));
        queue.big_done();
        assert!(queue.pop_with(false, 1, cap).is_none(), "its stale early entry is skipped");

        // Without the split: as queued.
        let (x, y) = (compute(64, 10), compute(1, 11));
        let mut queue = Queue::new();
        queue.push_split(&x, REQUESTED, false);
        queue.push_split(&y, REQUESTED, false);
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, None).unwrap(), &x));
        assert!(Arc::ptr_eq(&queue.pop_with(false, 1, None).unwrap(), &y));
        assert_eq!(queue.big_making, 0, "nothing counted without a cap");
    }

    /// A panic inside a build must not take the worker thread with it, nor
    /// leave the queue entry open for ever.
    #[test]
    fn a_panicking_pipeline_is_refused_and_the_worker_continues() {
        let bad = Arc::new(Pending::new(Vec::new(), None));
        let good = Arc::new(Pending::new(Vec::new(), None));
        let failed = bad.clone();
        let next = good.clone();
        let worker = std::thread::spawn(move || {
            failed.make_with(|| panic!("synthetic pipeline build panic"));
            next.make_with(|| None);
        });

        worker.join().expect("the pipeline worker should survive");
        assert!(matches!(bad.made.get(), Some(None)));
        assert!(matches!(good.made.get(), Some(None)));

        bad.make_with(|| panic!("the refused pipeline should stay complete"));
        assert!(matches!(bad.made.get(), Some(None)));
    }

    /// A pipeline left out on purpose is never queued, so never made: it is
    /// counted as left out, and named so, not as "being made".
    #[test]
    fn pipelines_left_out_are_counted_and_never_queued() {
        let mut p = Pending::new(Vec::new(), None);
        p.left_out = Some("shades ray-tracing hits without BVH, left out");
        let p = Arc::new(p);
        let before = LEFT_OUT.load(Ordering::Relaxed);
        assert!(ready(&p).is_none());
        assert!(ready(&p).is_none());
        assert!(!now(&p));
        assert_eq!(p.queue_state.load(Ordering::Relaxed), NOT_QUEUED);
        assert!(p.made.get().is_none());
        assert!(LEFT_OUT.load(Ordering::Relaxed) >= before + 2);
        #[cfg(feature = "diagnostics")]
        assert_eq!(
            missing(&p).as_deref(),
            Some("left out on purpose: shades ray-tracing hits without BVH, left out")
        );
    }

    /// Every permutation of the title's character bake is started at the
    /// title's creation of it, not only those of the seven known pixel shaders.
    #[test]
    fn every_bake_starts_early() {
        use super::super::named_shader;
        let of = |stage, hash| {
            Pending::new(
                vec![named_shader(stage, hash), named_shader("pixel", "00000000000000b1")],
                None,
            )
        };
        assert!(of("vertex", "089d6271be6650ef").scene_input, "the ped baker's vertex stage");
        assert!(of("mesh", "d4111a6e6ea49d91").scene_input, "the decoration projection's mesh stage");
        assert!(!of("vertex", "00000000000000a1").scene_input, "a plain pipeline");
    }

    /// A pending pipeline is a bake by its shaders, before its host pipeline exists.
    #[test]
    fn a_pending_bake_is_known_by_its_shaders() {
        use super::super::named_shader;
        let with = |stage, hash| [named_shader(stage, hash), named_shader("pixel", "00000000000000b1")];
        assert!(is_bake(&with("vertex", "089d6271be6650ef")));
        assert!(is_bake(&with("mesh", "d4111a6e6ea49d91")));
        assert!(is_bake(&[
            named_shader("vertex", "00000000000000a1"),
            named_shader("pixel", "c0a7fe77b1862e10"),
        ]));
        assert!(!is_bake(&with("vertex", "00000000000000a1")));
        assert!(!is_bake(&[]));
    }

    /// `VICTORY_NO_MOTION_BLUR` names the motion-blur downsample by its hash or its name, and
    /// nothing else.
    #[test]
    fn the_motion_blur_downsample_is_known_by_hash_or_name() {
        use super::super::named_shader;
        assert!(is_motion_blur(&[named_shader("compute", MOTION_BLUR)]));
        let by_name = Arc::new(Shader {
            stage: "compute",
            hash: "00000000000000c1".to_owned(),
            container: b"..motion_blur:CS_MotionBlurDownSampleWithVBD_1234abcd_Wrapped..".to_vec(),
            ambient: None,
            translated: OnceLock::new(),
        });
        assert!(is_motion_blur(&[by_name]));
        assert!(!is_motion_blur(&[named_shader(
            "compute",
            "00000000000000c1"
        )]));
        assert!(!is_motion_blur(&[]));
    }

    #[test]
    fn the_bake_wait_is_on_unless_zero() {
        use std::ffi::OsStr;
        assert!(bake_wait_from(None));
        for on in ["1", "", "yes", "00", " 0"] {
            assert!(bake_wait_from(Some(OsStr::new(on))), "{on:?}");
        }
        assert!(!bake_wait_from(Some(OsStr::new("0"))));
    }

    /// A bake waited for goes before every other pipeline, out of whichever
    /// list held it, and once only; one being made stays where it is.
    #[test]
    fn a_bake_waited_for_goes_to_the_front_once() {
        let new = || Arc::new(Pending::new(Vec::new(), None));
        let (asked, early, bake, slow, making) = (new(), new(), new(), new(), new());
        let mut queue = Queue::new();
        assert_eq!(queue.push_as(&asked, REQUESTED, false), Some(true));
        assert_eq!(queue.push_as(&early, EARLY, false), Some(true));
        assert_eq!(queue.push_as(&bake, EARLY, false), Some(true));
        assert_eq!(queue.push_as(&slow, EARLY, true), Some(true));
        assert_eq!(queue.put_first(&bake), Some(false));
        assert_eq!(queue.put_first(&slow), Some(false));
        let fresh = new();
        assert_eq!(queue.put_first(&fresh), Some(true));
        making.queue_state.store(MAKING, Ordering::Relaxed);
        assert_eq!(queue.put_first(&making), None);
        let order: Vec<Arc<Pending>> = std::iter::from_fn(|| queue.pop(false, 0)).collect();
        let expected = [&fresh, &slow, &bake, &asked, &early];
        assert_eq!(order.len(), expected.len(), "each once");
        for (got, want) in order.iter().zip(expected) {
            assert!(Arc::ptr_eq(got, want));
        }
        assert!(!slow.was_slow.load(Ordering::Relaxed));
    }

    /// A pipeline a worker has and will not finish (for the waits below).
    fn never_made() -> Arc<Pending> {
        let mut p = Pending::new(Vec::new(), None);
        p.queue_state = AtomicU8::new(MAKING);
        Arc::new(p)
    }

    /// A bake whose pipeline is waited for the cap in all, over waits, is not
    /// waited for again: its later draws do not stop the title's thread.
    #[test]
    fn a_bake_past_the_cap_is_not_waited_for_again() {
        let p = never_made();
        let cap = Duration::from_millis(100);
        let started = Instant::now();
        wait_for_bake(&p, || Instant::now() + Duration::from_millis(60), cap);
        assert_eq!(p.bake.load(Ordering::Relaxed) & BAKE_CAPPED, 0, "60 of 100 ms");
        wait_for_bake(&p, || Instant::now() + Duration::from_millis(60), cap);
        assert!(started.elapsed() >= Duration::from_millis(120));
        assert_ne!(p.bake.load(Ordering::Relaxed) & BAKE_CAPPED, 0);
        let again = Instant::now();
        wait_for_bake(&p, || Instant::now() + Duration::from_secs(5), cap);
        assert!(again.elapsed() < Duration::from_secs(1));
        assert!(p.made.get().is_none());
    }

    /// One frame has one deadline for its bake waits, set by the first;
    /// the next frame gets its own.
    #[test]
    fn a_frames_bake_waits_share_one_deadline() {
        let slot = Mutex::new(None);
        assert!(deadline_of(&slot, 7).is_none());
        let first = deadline_in(&slot, 7, Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(deadline_in(&slot, 7, Duration::from_secs(10)), first);
        assert_eq!(deadline_of(&slot, 7), Some(first));
        assert!(deadline_of(&slot, 8).is_none());
        let next = deadline_in(&slot, 8, Duration::from_secs(10));
        assert!(next > first);
        assert!(deadline_of(&slot, 7).is_none());
    }

    /// Two bakes in one frame wait until its deadline together, not each for
    /// as long: the second finds the deadline the first used up.
    #[test]
    fn two_bakes_of_a_frame_wait_one_deadline() {
        let slot = Mutex::new(None);
        let (a, b) = (never_made(), never_made());
        let started = Instant::now();
        for p in [&a, &b] {
            wait_for_bake(
                p,
                || deadline_in(&slot, 3, Duration::from_millis(300)),
                Duration::from_secs(10),
            );
        }
        let took = started.elapsed();
        assert!(took >= Duration::from_millis(300), "{took:?}");
        assert!(took < Duration::from_millis(550), "each waited its own 300 ms: {took:?}");
        assert_eq!(b.bake.load(Ordering::Relaxed) & BAKE_CAPPED, 0);
        assert_ne!(b.bake.load(Ordering::Relaxed) & BAKE_LATE, 0);
    }

    /// The ordinary wait after a frame's bake deadline ends there: a pass over
    /// the screen (10 s of budget a frame) waits for no more than is left.
    #[test]
    fn the_ordinary_wait_honours_the_frames_bake_deadline() {
        let mut p = Pending::new(Vec::new(), None);
        p.queue_state = AtomicU8::new(MAKING);
        p.screen = true;
        let frame = 0xba4e_0000_0000_0003;
        let slot = Mutex::new(Some((frame, Instant::now() + Duration::from_millis(100))));
        let started = Instant::now();
        wait_in(&p, frame, &slot);
        assert!(started.elapsed() < Duration::from_secs(2), "{:?}", started.elapsed());
    }
}
