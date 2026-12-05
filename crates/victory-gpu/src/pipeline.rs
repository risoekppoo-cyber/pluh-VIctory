//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, E_NOTIMPL, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    intern_shader(stage, blake3::hash(bytes), std::borrow::Cow::Borrowed(bytes))
}

fn intern_shader(stage: &'static str, full: blake3::Hash, bytes: std::borrow::Cow<'_, [u8]>) -> Arc<Shader> {
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                #[cfg(windows)]
                ambient: (stage == "compute").then(|| crate::ambient::role(&bytes)).flatten(),
                container: bytes.into_owned(),
                #[cfg(windows)]
                translated: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: victory_shader::emit::HostShader,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<victory_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
    /// Whether it stores through a view it picks from the heap by an index,
    /// once asked (`crate::picked`).
    pub(crate) picks: std::sync::atomic::AtomicU8,
    /// Whether a program of it has the view heap among its root parameters
    /// (the no-store rule's shadow count, `host::no_store::may_pick`).
    #[cfg(feature = "diagnostics")]
    #[allow(dead_code)]
    pub(crate) heap: bool,
}

#[cfg(windows)]
impl Shader {
    /// Best-effort engine / PDB shader name extracted from the container or optional
    /// `VICTORY_SHADER_CATALOG`.
    pub(crate) fn display_name(&self) -> Option<String> {
        crate::pix::shader_name(&self.hash, &self.container)
    }

    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = translate(&self.container);
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                static SAVE: std::sync::OnceLock<Option<std::path::PathBuf>> =
                    std::sync::OnceLock::new();
                let save = SAVE.get_or_init(|| {
                    victory_pipeline::derived_path_from_env("VICTORY_SHADER_SAVE").unwrap_or_else(
                        |e| {
                            tracing::warn!("VICTORY_SHADER_SAVE ignored: {e}");
                            None
                        },
                    )
                });
                if let Some(dir) = save {
                    let _ = std::fs::create_dir_all(dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(t.host.dxil.len() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => {
                        if e.contains("stack guard") {
                            TOO_DEEP
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .insert(self.hash.clone());
                        }
                        tracing::warn!(
                            stage = self.stage,
                            hash = %self.hash,
                            error = %e,
                            "shader does not translate; its pipelines' draws are dropped"
                        )
                    }
                }
                done.ok()
            })
            .as_ref()
    }
}

/// The shaders refused because their translation reached the stack guard,
/// by hash (revocx@f87ae8fc).
#[cfg(windows)]
static TOO_DEEP: Mutex<std::collections::BTreeSet<String>> = Mutex::new(std::collections::BTreeSet::new());

#[cfg(windows)]
impl Shader {
    /// Whether its translation was refused at the stack guard rather than
    /// overflowing the stack.
    pub(crate) fn too_deep(&self) -> bool {
        TOO_DEEP
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&self.hash)
    }

    /// The console programs of the container; `None` if they are not known.
    pub(crate) fn programs(&self) -> Option<Vec<victory_shader::NativeProgram>> {
        use victory_shader::{Container, FourCC};
        let c = Container::parse(&self.container).ok()?;
        let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC))?;
        victory_shader::native_programs(part.data).ok()
    }

    fn from_translated(source: &Shader, host: victory_shader::emit::HostShader, orig: &Translated) -> Arc<Shader> {
        let tables = crate::draw::TablePlan::new(&orig.used, &host.root_indexed_views);
        let cell = OnceLock::new();
        let _ = cell.set(Some(Translated {
            host,
            threads: orig.threads,
            used: orig.used.clone(),
            tables,
            stores: orig.stores,
            stores_by_address: orig.stores_by_address,
            picks: Default::default(),
            #[cfg(feature = "diagnostics")]
            heap: orig.heap,
        }));
        Arc::new(Shader {
            stage: source.stage,
            hash: source.hash.clone(),
            container: source.container.clone(),
            ambient: source.ambient,
            translated: cell,
        })
    }
}

#[cfg(windows)]
struct LinkedPair {
    mesh: Arc<Shader>,
    pixel: Option<Arc<Shader>>,
}

#[cfg(windows)]
type LinkedKey = ([u8; 32], Option<[u8; 32]>);

/// Re-translates an over-32-KiB mesh shader together with its paired pixel
/// shader (or depth-only when `ps` is `None`), pruning arbitrary mesh outputs
/// unread by the pixel shader under D3D12's 32 KiB limit (`belobug#138` +
/// `scarlett-fox` `emit/link.rs`). Memoized per `(ms, ps)` container pair.
#[cfg(windows)]
pub(crate) fn translate_linked(
    ms: &Shader,
    ps: Option<&Shader>,
) -> Option<(Arc<Shader>, Option<Arc<Shader>>)> {
    static LINKED: Mutex<Option<HashMap<LinkedKey, Option<LinkedPair>>>> = Mutex::new(None);
    let key: LinkedKey = (
        *blake3::hash(&ms.container).as_bytes(),
        ps.map(|p| *blake3::hash(&p.container).as_bytes()),
    );
    if let Some(hit) = LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&key))
    {
        return hit
            .as_ref()
            .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    }
    let ms_orig = ms.translated()?;
    let _guard = crate::shader_cache::ContainerHashGuard::set(&ms.hash);
    let result = match ps {
        Some(p) => {
            let ps_orig = p.translated()?;
            match victory_shader::emit::link_mesh(
                &ms.container,
                &ms_orig.host,
                &p.container,
                &ps_orig.host,
            ) {
                Ok(Some((linked_ms, linked_ps))) => {
                    let bytes = victory_shader::emit::mesh_output_bytes(&linked_ms.dxil);
                    let mesh = Shader::from_translated(ms, linked_ms, ms_orig);
                    let pixel = Some(Shader::from_translated(p, linked_ps, ps_orig));
                    tracing::info!(
                        mesh = %ms.hash,
                        pixel = %p.hash,
                        bytes,
                        "mesh and pixel linked under 32 KiB output budget"
                    );
                    Some(LinkedPair { mesh, pixel })
                }
                Ok(None) => {
                    tracing::warn!(
                        mesh = %ms.hash,
                        pixel = %p.hash,
                        "mesh outputs exceed 32 KiB after linking; pipeline refused"
                    );
                    None
                }
                Err(e) => {
                    tracing::warn!(
                        mesh = %ms.hash,
                        pixel = %p.hash,
                        error = %e,
                        "linked mesh/pixel translation failed; pipeline refused"
                    );
                    None
                }
            }
        }
        None => match victory_shader::emit::link_mesh_depth_only(&ms.container, &ms_orig.host) {
            Ok(Some(linked_ms)) => {
                let bytes = victory_shader::emit::mesh_output_bytes(&linked_ms.dxil);
                let mesh = Shader::from_translated(ms, linked_ms, ms_orig);
                tracing::info!(
                    mesh = %ms.hash,
                    pixel = "none",
                    bytes,
                    "depth-only mesh linked under 32 KiB output budget"
                );
                Some(LinkedPair { mesh, pixel: None })
            }
            Ok(None) => {
                tracing::warn!(
                    mesh = %ms.hash,
                    pixel = "none",
                    "depth-only mesh outputs exceed 32 KiB after linking; pipeline refused"
                );
                None
            }
            Err(e) => {
                tracing::warn!(
                    mesh = %ms.hash,
                    pixel = "none",
                    error = %e,
                    "depth-only linked mesh translation failed; pipeline refused"
                );
                None
            }
        },
    };
    let out = result
        .as_ref()
        .map(|pair| (pair.mesh.clone(), pair.pixel.clone()));
    LINKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(key, result);
    out
}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use victory_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => victory_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = crate::shader_cache::host_shader(container)?;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        victory_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    #[cfg(feature = "diagnostics")]
    let heap = programs.is_empty()
        || programs.iter().any(|p| {
            p.layout
                .iter()
                .any(|r| r.root == victory_shader::native::RootType::ResourceHeap)
        });
    let mut used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    // Which entries the program can write (the program the translation is
    // of: the same choice); all of them where that was not analysed.
    victory_shader::written::apply(&mut used, host.written.as_deref());
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    Ok(Translated {
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
        picks: Default::default(),
        #[cfg(feature = "diagnostics")]
        heap,
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// Whether `shaders` are a pipeline of the structure builder.
#[cfg(windows)]
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use victory_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| victory_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(victory_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this) && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    if !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")) {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b.pipelines.iter().filter(|p| !make::now(p)).map(|p| make::hashes(p)).collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &victory_shader::NativeProgram) -> bool {
    use victory_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name()
                .is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch"))
    })
}

#[cfg(windows)]
/// The bound pipeline's main shader, as logged: its pixel or compute
/// stage's hash, else its first stage's (`VICTORY_FRAME_LOG_DRAWS`).
pub(crate) fn main_shader(this: This) -> Option<Arc<Shader>> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our pipelines.
    let p = unsafe { &*this.cast::<Pipeline>() };
    p.shaders
        .iter()
        .find(|s| matches!(s.stage, "pixel" | "compute"))
        .or_else(|| p.shaders.first())
        .cloned()
}

pub(crate) fn graph_shaders(this: This) -> crate::graph_dump::ShadersRef {
    let mut out = crate::graph_dump::ShadersRef::default();
    if this.is_null() {
        return out;
    }
    // SAFETY: the title passes one of our pipelines.
    let p = unsafe { &*this.cast::<Pipeline>() };
    for s in &p.shaders {
        let key: Option<&'static str> = match s.stage {
            "vertex" => {
                out.vs = Some(s.hash.clone());
                Some("vs")
            }
            "mesh" => {
                out.ms = Some(s.hash.clone());
                Some("ms")
            }
            "pixel" => {
                out.ps = Some(s.hash.clone());
                Some("ps")
            }
            "compute" => {
                out.cs = Some(s.hash.clone());
                Some("cs")
            }
            "geometry" => {
                out.gs = Some(s.hash.clone());
                Some("gs")
            }
            _ => None,
        };
        if let Some(k) = key {
            let name = s
                .display_name()
                .unwrap_or_else(|| format!("{k}_{}", s.hash));
            out.names.insert(k, name);
        }
    }
    out
}

#[cfg(windows)]
pub(crate) fn format_host_pso_name(shaders: &[Arc<Shader>]) -> String {
    if !crate::pix::on() {
        return format!("{shaders:?}");
    }
    let resolved: Vec<(&str, &str, Option<String>)> = shaders
        .iter()
        .map(|s| (s.stage, s.hash.as_str(), s.display_name()))
        .collect();
    let borrowed: Vec<(&str, &str, Option<&str>)> = resolved
        .iter()
        .map(|(st, h, n)| (*st, *h, n.as_deref()))
        .collect();
    crate::pix::format_pso_name(&borrowed)
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    #[cfg(windows)]
    builder: bool,
    /// A precompiled graphics pipeline (device method 0x1c8): host
    /// pipelines made per set of bound target formats, as it names none.
    #[cfg(windows)]
    variants: Option<Box<Variants>>,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// A render target's or depth target's format as a pipeline names it:
/// typed. A target bound without a view description has its texture's
/// format, which may be typeless, and the host refuses a pipeline with a
/// typeless target format (AntoninMichelq@8fe58c9a).
#[cfg(windows)]
fn typed_target(format: i32, depth: bool) -> i32 {
    match (format, depth) {
        (1, _) => 2,      // R32G32B32A32 -> FLOAT
        (5, _) => 6,      // R32G32B32 -> FLOAT
        (9, _) => 10,     // R16G16B16A16 -> FLOAT
        (15, _) => 16,    // R32G32 -> FLOAT
        (19, _) => 20,    // R32G8X24 -> D32_FLOAT_S8X24_UINT
        (23, _) => 24,    // R10G10B10A2 -> UNORM
        (27, _) => 28,    // R8G8B8A8 -> UNORM
        (33, _) => 34,    // R16G16 -> FLOAT
        (39, true) => 40, // R32 -> D32_FLOAT
        (39, false) => 41, // R32 -> R32_FLOAT
        (44, _) => 45,    // R24G8 -> D24_UNORM_S8_UINT
        (48, _) => 49,    // R8G8 -> UNORM
        (53, true) => 55, // R16 -> D16_UNORM
        (53, false) => 54, // R16 -> R16_FLOAT
        (60, _) => 61,    // R8 -> UNORM
        (87 | 90, _) => 87, // B8G8R8A8_TYPELESS -> UNORM
        (92, _) => 88,      // B8G8R8X8_TYPELESS -> UNORM (91 is B8G8R8A8_UNORM_SRGB!)
        (f, _) => f,
    }
}

/// The bound render target and depth formats (host formats), the samples,
/// the topology type and whether the draw is of rectangles: what a precompiled
/// graphics pipeline's host pipeline is made for, and what stream target-format
/// variants (`VICTORY_TARGET_VARIANTS`) match against.
#[cfg(windows)]
#[derive(Default, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Formats {
    targets: [i32; 8],
    count: u32,
    depth: i32,
    samples: u32,
    /// The host topology type of the draw (D3D12's: 1 points, 2 lines, 3
    /// triangles): a pipeline must be made for the one it draws.
    kind: i32,
    /// Drawn as rectangles: a precompiled pipeline names no topology, and
    /// one drawn with rectangles needs the geometry stage that completes
    /// them (`HostPipeline::rects`).
    rects: bool,
}

#[cfg(windows)]
impl Formats {
    /// The bound targets and depth: the formats of their host views, else
    /// of their textures (typed); a typed null view keeps its slot.
    pub(crate) fn set(
        &mut self,
        targets: &[(
            Option<&windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
            Option<windows::Win32::Graphics::Direct3D12::D3D12_RENDER_TARGET_VIEW_DESC>,
        )],
        depth: Option<(&windows::Win32::Graphics::Direct3D12::ID3D12Resource, i32)>,
    ) {
        *self = Formats {
            kind: self.kind,
            rects: self.rects,
            samples: 1,
            ..Formats::default()
        };
        let mut sampled = false;
        let mut of = |texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
                      view: i32,
                      is_depth: bool| {
            // SAFETY: a live resource.
            let desc = unsafe { texture.GetDesc() };
            if !sampled {
                self.samples = desc.SampleDesc.Count.max(1);
                sampled = true;
            }
            typed_target(if view != 0 { view } else { desc.Format.0 }, is_depth)
        };
        let mut formats = [0; 8];
        for (i, (texture, view)) in targets.iter().take(8).enumerate() {
            let view = view.map_or(0, |d| d.Format.0);
            formats[i] = match texture {
                Some(t) => of(t, view, false),
                None => typed_target(view, false),
            };
        }
        let depth = depth.map_or(0, |(t, view)| of(t, view, true));
        self.targets = formats;
        self.count = targets.len().min(8) as u32;
        self.depth = depth;
    }

    /// The draw's host topology (D3D's numbering), and whether it is of the
    /// console's rectangles.
    pub(crate) fn topology(&mut self, host: u32, rects: bool) {
        self.kind = match host {
            1 => 1,
            2 | 3 | 10 | 11 => 2,
            _ => 3,
        };
        self.rects = rects;
    }

    // Mesh programs in the translator emit triangles and bypass the input assembler.
    // A leftover vertex topology must not split host variants or request rectangle expansion.
    fn for_precompiled(mut self, first_stage: &str) -> Self {
        if first_stage == "mesh" {
            self.kind = 3;
            self.rects = false;
        }
        self
    }

    /// The bound render target and depth formats as [`host::TargetFormats`]
    /// for stream-pipeline format matching (`VICTORY_TARGET_VARIANTS`).
    pub(crate) fn target_formats(&self) -> host::TargetFormats {
        let mut formats = [0u32; 9];
        let n = (self.count as usize).min(8);
        for (to, &from) in formats.iter_mut().zip(&self.targets[..n]) {
            *to = from as u32;
        }
        formats[8] = self.depth as u32;
        formats
    }
}

/// What a precompiled graphics pipeline's host pipelines are made from:
/// its register and input layout blocks, optional 0x1b8 state overrides,
/// and those made so far by bound formats.
#[cfg(windows)]
struct Variants {
    regs: Vec<u8>,
    layout: Vec<u8>,
    depth: Option<windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_STENCIL_DESC>,
    rasterizer: Option<windows::Win32::Graphics::Direct3D12::D3D12_RASTERIZER_DESC>,
    blend: Option<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>,
    /// Boxed: [`host_pipeline_for`] hands out references into them, which
    /// must not move when the map grows.
    #[allow(clippy::redundant_allocation)]
    made: Mutex<HashMap<Formats, Box<Arc<make::Pending>>>>,
}

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if crate::host::heap_sweep_fast() && p.bound.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    #[cfg(windows)]
    if p.variants.is_some() && p.shaders.first().is_some_and(|s| s.stage == "mesh") {
        note_native_mesh(true, &p.shaders);
    }
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
/// A precompiled graphics pipeline has none without the bound targets
/// ([`host_pipeline_for`]).
#[cfg(windows)]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if p.variants.is_some() {
        return None;
    }
    make::ready(&p.host)
}

/// The host pipeline of a title pipeline for draws into targets of `formats`:
/// - For precompiled graphics pipelines (`0x1c8` and `0x1b8` derived from them):
///   looks up or builds the host pipeline variant for `formats`.
/// - For stream graphics pipelines: if a bound view has another format than the
///   pipeline declares for its slot (`host::formats_differ`), returns the host
///   pipeline made for the bound formats (`VICTORY_TARGET_VARIANTS`).
#[cfg(windows)]
static PRECOMP_LOCK: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(windows)]
pub(crate) fn precomp_split_line(frames: f64) {
    if frames <= 0.0 {
        return;
    }
    let calls = PRECOMP_LOCK[0].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames;
    let ms = PRECOMP_LOCK[1].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / (frames * 1_000_000.0);
    tracing::info!(
        "pipeline precomp lock per frame (VICTORY_THIN_SPLIT=1, all threads): {:.0} calls in {:.2} ms",
        calls,
        ms
    );
}

#[cfg(windows)]
pub(crate) fn host_pipeline_for<'a>(this: This, formats: &Formats) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if let Some(v) = p.variants.as_ref() {
        let formats = formats.for_precompiled(p.shaders.first()?.stage);
        let t_lock = crate::draw::thin_split_on().then(std::time::Instant::now);
        let pending: *const Arc<make::Pending> = {
            let mut made = v.made.lock().unwrap_or_else(|e| e.into_inner());
            let entry = made.entry(formats).or_insert_with(|| {
                use windows::Win32::Graphics::Direct3D12::{
                    D3D12_PRIMITIVE_TOPOLOGY_TYPE, D3D12_RT_FORMAT_ARRAY,
                };
                use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
                let mut targets = D3D12_RT_FORMAT_ARRAY {
                    NumRenderTargets: formats.count,
                    ..Default::default()
                };
                for (t, &f) in targets.RTFormats.iter_mut().zip(&formats.targets) {
                    *t = DXGI_FORMAT(f);
                }
                let mut state = host::GraphicsState::precompiled(
                    &v.regs,
                    &v.layout,
                    targets,
                    DXGI_FORMAT(formats.depth),
                    formats.samples,
                );
                if let Some(depth) = v.depth {
                    state.depth = depth;
                    state.depth_bounds = false;
                }
                if let Some(rasterizer) = v.rasterizer {
                    state.rasterizer = rasterizer;
                }
                if let Some(blend) = v.blend {
                    state.blend = blend;
                }
                if formats.kind != 0 {
                    state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(formats.kind);
                }
                if formats.rects {
                    state.rectangles();
                }
                Box::new(Arc::new(make::Pending::new(
                    p.shaders.clone(),
                    Some(Box::new(state)),
                )))
            });
            &**entry
        };
        if let Some(t) = t_lock {
            PRECOMP_LOCK[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            PRECOMP_LOCK[1].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        // SAFETY: the box is kept, unmoved, for as long as the title pipeline
        // lives (entries are never removed), as the pipeline itself is.
        return make::ready(unsafe { &*pending });
    }
    let bound = formats.target_formats();
    if p.host.formats != bound && host::formats_differ(&p.host.formats, &bound) {
        return make::for_formats(&p.host, &bound);
    }
    make::ready(&p.host)
}

/// Pipelines made again for the formats bound at their draw, since the start.
#[cfg(windows)]
pub(crate) fn variants_made() -> u64 {
    make::VARIANTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Before a draw with `this`: if its host pipeline is not made yet and the
/// draw is one of the title's bakes (by the pipeline's shaders, else by
/// `by_targets`, the draw's targets), waits for it ([`make::wait_if_bake`]).
#[cfg(windows)]
pub(crate) fn wait_if_bake(this: This, by_targets: impl FnOnce() -> bool) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.variants.is_some() {
        return;
    }
    make::wait_if_bake(&p.host, by_targets);
}

/// Draws and dispatches asked of pipelines left out on purpose since the last
/// call (ray-tracing passes without the structure builder, `VICTORY_LEAVE_OUT`,
/// or `VICTORY_WATER_LIGHT=0`).
#[cfg(windows)]
pub(crate) fn take_left_out() -> u64 {
    make::take_left_out()
}

#[cfg(all(test, windows))]
pub(crate) use make::test_settings;

/// Tests: a shader of `stage` whose hash, as logged, is `hash` (its
/// container is empty and does not translate).
#[cfg(all(test, windows))]
pub(crate) fn named_shader(stage: &'static str, hash: &str) -> Arc<Shader> {
    Arc::new(Shader {
        stage,
        hash: hash.to_owned(),
        container: Vec::new(),
        ambient: None,
        translated: OnceLock::new(),
    })
}

/// Tests: a title pipeline of `shaders` whose host pipeline is `made`, given
/// by its making only `delay` after a worker takes it up
/// ([`make::Pending::held_back`]). Never released.
#[cfg(all(test, windows))]
pub(crate) fn held_back(
    shaders: Vec<Arc<Shader>>,
    delay: std::time::Duration,
    made: host::HostPipeline,
) -> This {
    let host = Arc::new(make::Pending::held_back(shaders.clone(), delay, made));
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
        host,
        builder: false,
        variants: None,
    });
    Box::into_raw(pipeline).cast()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value).into_iter().collect()
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    hand_out_with(
        shaders,
        #[cfg(windows)]
        graphics,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// [`hand_out`], for a precompiled graphics pipeline too (`variants`): its
/// host pipelines wait for the targets of a draw, so none is started early
/// or kept in the book.
fn hand_out_with(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    #[cfg(windows)] variants: Option<Box<Variants>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    if variants.is_none() {
        known::note(host.key(), &shaders, host.graphics.as_deref());
        make::early(&host);
    }
    #[cfg(windows)]
    let builder = of_builder(&shaders);
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        #[cfg(windows)]
        builder,
        #[cfg(windows)]
        variants,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// Device method 0x1b8: a pipeline made from another one with some of its
/// state replaced, `(base, count, overrides, iid, out)`, handed out as
/// `ID3D12PipelineState`. Each override record is 0x14c bytes: tag + D3D12
/// description (tag 0: depth-stencil, tag 1: rasterizer, tag 2: blend).
/// Works on both stream pipelines and precompiled (`0x1c8`) bases.
/// `VICTORY_DEVICE_1B8=0` answers every call `E_NOTIMPL`.
pub(crate) extern "system" fn create_derived(
    _: This,
    base: This,
    count: u32,
    overrides: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_DEVICE_1B8").is_none_or(|v| v != "0")) {
        return E_NOTIMPL;
    }
    // The title passes at most four (tags 0, 1, 2 and 5).
    if base.is_null() || count > 8 || (count > 0 && overrides.is_null()) {
        derived_missed("arguments out of range");
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    {
        // Confirm `base` is one of our pipelines before dereferencing it.
        let mut head = [0u8; 8];
        if !crate::host::read_into(base.cast(), &mut head)
            || u64::from_le_bytes(head) as usize != FUNCTIONS.0.as_ptr() as usize
        {
            derived_missed("base is not a pipeline");
            return E_NOTIMPL;
        }
        let mut records = Vec::with_capacity(count as usize);
        for i in 0..count as usize {
            let mut rec = [0u8; host::OVERRIDE_RECORD];
            // SAFETY: pointer arithmetic within the caller's override array; read safely via kernel.
            if !crate::host::read_into(unsafe { overrides.add(i * host::OVERRIDE_RECORD) }, &mut rec) {
                derived_missed("override record unreadable");
                return E_INVALIDARG;
            }
            records.push(rec);
        }
        let p = pipeline(base);
        if let Some(v) = p.variants.as_ref() {
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_BLEND_DESC, D3D12_DEPTH_STENCIL_DESC, D3D12_RASTERIZER_DESC,
            };
            let mut depth = v.depth;
            let mut rasterizer = v.rasterizer;
            let mut blend = v.blend;
            for rec in &records {
                let tag = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
                let data = rec[4..].as_ptr();
                // SAFETY: `rec` is `OVERRIDE_RECORD` bytes, larger than all three D3D12 descs.
                unsafe {
                    match tag {
                        0 => depth = Some(data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned()),
                        1 => rasterizer = Some(data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned()),
                        2 => blend = Some(data.cast::<D3D12_BLEND_DESC>().read_unaligned()),
                        other => derived_tag_ignored(other),
                    }
                }
            }
            let variants = Variants {
                regs: v.regs.clone(),
                layout: v.layout.clone(),
                depth,
                rasterizer,
                blend,
                made: Mutex::new(HashMap::new()),
            };
            return hand_out_with(p.shaders.clone(), None, Some(Box::new(variants)), iid, out);
        }
        let Some(graphics) = p.host.graphics.as_deref() else {
            derived_missed("base has no graphics state");
            return E_NOTIMPL;
        };
        let mut graphics = graphics.clone();
        for rec in &records {
            // SAFETY: `rec` is a whole `OVERRIDE_RECORD`.
            if let Err(tag) = unsafe { graphics.override_with(rec.as_ptr()) } {
                derived_tag_ignored(tag);
            }
        }
        hand_out(p.shaders.clone(), Some(Box::new(graphics)), iid, out)
    }
    #[cfg(not(windows))]
    {
        let _ = iid;
        E_NOTIMPL
    }
}

#[cfg(windows)]
fn derived_tag_ignored(tag: u32) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static CALLS: AtomicU32 = AtomicU32::new(0);
    if CALLS.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::debug!(tag, "slot 0x1b8 override tag ignored; base state kept");
    }
}

/// A pipeline device method 0x1b8 does not make: the title goes without it.
fn derived_missed(why: &str) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static CALLS: AtomicU32 = AtomicU32::new(0);
    if CALLS.fetch_add(1, Ordering::Relaxed) < 4 {
        tracing::warn!(
            why,
            "a pipeline with overridden state is not made: the title goes without it"
        );
    }
}

/// The description's first `N` words, read through the kernel: the title's
/// pointer is not known to be mapped.
#[cfg(windows)]
fn words<const N: usize>(desc: *const u8) -> Option<[u64; N]> {
    let mut bytes = vec![0u8; N * 8];
    (!desc.is_null() && crate::host::read_into(desc, &mut bytes)).then_some(())?;
    Some(std::array::from_fn(|i| {
        let mut word = [0u8; 8];
        word.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
        u64::from_le_bytes(word)
    }))
}

/// The container of the console code a precompiled pipeline method hands
/// over at word `at` (address) and `at + 1` (size) of its description, and
/// its stage (`crate::precompiled`).
#[cfg(windows)]
fn precompiled(words: &[u64], at: usize, stages: &[&str]) -> Option<(&'static str, blake3::Hash)> {
    let (address, size) = (*words.get(at)?, *words.get(at + 1)?);
    if address < 0x10000 || (size as usize) < crate::precompiled::HEAD {
        return None;
    }
    let mut head = [0u8; crate::precompiled::HEAD];
    crate::host::read_into(address as *const u8, &mut head).then_some(())?;
    crate::precompiled::lookup(&head, stages)
}

/// The title references the same program from many native pipeline variants.
/// Reuse containers already held by conventional creation or a prior lookup.
#[cfg(any(windows, test))]
fn indexed_shader(stage: &'static str, full: blake3::Hash, read: impl FnOnce() -> Option<Vec<u8>>) -> Option<Arc<Shader>> {
    if let Some(shader) = SHADERS.lock().unwrap_or_else(|e| e.into_inner())
        .as_ref().and_then(|shaders| shaders.get(full.as_bytes())).cloned()
    {
        return Some(shader);
    }
    let bytes = read()?;
    if blake3::hash(&bytes) != full {
        return None;
    }
    Some(intern_shader(stage, full, std::borrow::Cow::Owned(bytes)))
}

/// A precompiled pipeline that is not made: the title goes without it.
#[cfg_attr(not(windows), allow(dead_code))]
fn missed(slot: usize, why: &str) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static CALLS: [AtomicU32; 2] = [const { AtomicU32::new(0) }; 2];
    let calls = CALLS[usize::from(slot == 0x218)].fetch_add(1, Ordering::Relaxed) + 1;
    if calls <= 4 || calls.is_power_of_two() {
        tracing::warn!(
            slot = format_args!("{slot:#x}"),
            calls,
            why,
            "a precompiled pipeline is not made: the title goes without it"
        );
    }
}

/// First uses include derived variants. Counts are separate from title requests
/// so a large menu of unused pipeline descriptions doesn't resemble a frame loss.
#[cfg(windows)]
fn note_native_mesh(bound: bool, shaders: &[Arc<Shader>]) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static COUNTS: [[AtomicU32; 2]; 2] = [const { [const { AtomicU32::new(0) }; 2] }; 2];
    let pixel = shaders.get(1).map(|s| s.hash.as_str());
    let count = COUNTS[usize::from(bound)][usize::from(pixel.is_some())].fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 4 || count.is_power_of_two() {
        tracing::info!(event = if bound { "first bind" } else { "created" }, count,
            mesh = %shaders[0].hash, pixel = pixel.unwrap_or("none"), "native mesh graphics pipeline");
    }
}

/// Device method 0x218: a compute pipeline from precompiled console code,
/// `(desc, iid, out)`. The code at description words 5 and 6 is looked up
/// among the title's containers (`crate::precompiled`) and made as
/// `CreateComputePipelineState` would.
pub(crate) extern "system" fn create_precompiled_compute(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    #[cfg(windows)]
    {
        if !crate::precompiled::on(0x218) {
            missed(0x218, "VICTORY_PRECOMPILED");
            return E_NOTIMPL;
        }
        let Some(w) = words::<12>(desc) else {
            missed(0x218, "description unreadable");
            return E_INVALIDARG;
        };
        match precompiled(&w, 5, &["Cs"]) {
            Some(("Cs", hash)) => {
                if let Some(shader) = indexed_shader("compute", hash, || crate::precompiled::read_container(hash)) {
                    return hand_out(vec![shader], None, iid, out);
                }
                missed(0x218, "indexed container missing or corrupt");
            }
            Some((stage, _)) => missed(0x218, &format!("code found in a container of stage {stage}")),
            None => missed(0x218, "code not in the precompiled index"),
        }
    }
    #[cfg(not(windows))]
    let _ = (desc, iid);
    E_NOTIMPL
}

/// Whether a graphics description whose 13-word prefix pairs no geometry
/// stage may be completed from the producer's extended record layout.
/// Default off: a caller that supplies only the short prefix keeps its
/// refusal.
#[cfg(windows)]
fn recover_geometry_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_NATIVE_GRAPHICS_RECOVER_GEOMETRY").is_some_and(|v| v == "1")
    })
}

/// Whether a refused graphics description logs the producer's extended words
/// and the stage each record resolves to. Default off: no behaviour change.
#[cfg(windows)]
fn record_scan_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_NATIVE_GRAPHICS_RECORD_SCAN").is_some_and(|v| v == "1"))
}

/// Whether `w` holds all its stages in the short prefix and none of them is a
/// geometry stage. `false` when a record is present but its stage cannot be
/// established: the short read must not guess past an unresolved record.
#[cfg(windows)]
fn prefix_without_geometry(
    w: &[u64],
    resolve: &impl Fn(&[u64], usize, &[&str]) -> Option<(&'static str, blake3::Hash)>,
) -> bool {
    for (i, record) in w[5..].chunks_exact(4).enumerate() {
        if record.iter().all(|&word| word == 0) {
            continue;
        }
        match resolve(w, 5 + 4 * i, &["Vs", "Ms", "Ps"]) {
            Some(("Ps", _)) => continue,
            Some(_) | None => return false,
        }
    }
    true
}

/// The geometry record of the producer's extended layout: record 0 is empty
/// or the pixel record the short read resolved, records 1-4 and 6 are empty,
/// and record 5 is a complete extended record whose code the precompiled
/// index resolves to a vertex or mesh stage. Anything else stays refused.
#[cfg(windows)]
fn producer_geometry(
    short: &[u64; 13],
    full: &[u64; 33],
    resolve: impl Fn(&[u64], usize, &[&str]) -> Option<(&'static str, blake3::Hash)>,
) -> bool {
    if full[..13] != short[..] {
        return false;
    }
    for at in [9, 13, 17, 21, 29] {
        if full[at..at + 4].iter().any(|&word| word != 0) {
            return false;
        }
    }
    match resolve(full, 5, &["Ps"]) {
        Some(("Ps", pixel)) => match resolve(short, 5, &["Ps"]) {
            Some(("Ps", short)) if short == pixel => {}
            _ => return false,
        },
        None if full[5..9].iter().all(|&word| word == 0) => {}
        _ => return false,
    }
    let (address, size, map, map_size) = (full[25], full[26], full[27], full[28]);
    if address < 0x10000
        || !(crate::precompiled::HEAD as u64..=8 << 20).contains(&size)
        || map < 0x10000
        || !(4..=8 << 20).contains(&map_size)
    {
        return false;
    }
    let mut marker = [0u8; 4];
    if !crate::host::read_into(map as *const u8, &mut marker) {
        return false;
    }
    matches!(resolve(full, 25, &["Vs", "Ms"]), Some(("Vs" | "Ms", _)))
}

/// The description words a 0x1c8 call should hand native_graphics: the
/// 33-word producer layout when the prefix pairs no geometry and the extended
/// record completes it with a vertex or mesh program, else the unchanged
/// 13-word read. `allow` is the default-off switch.
#[cfg(windows)]
fn recovered_graphics(
    short: &[u64; 13],
    full: [u64; 33],
    allow: bool,
    resolve: impl Fn(&[u64], usize, &[&str]) -> Option<(&'static str, blake3::Hash)>,
) -> Option<[u64; 33]> {
    (allow && prefix_without_geometry(short, &resolve) && producer_geometry(short, &full, resolve))
        .then_some(full)
}

/// The producer's seven fixed records with the stage each code resolves to.
#[cfg(windows)]
fn record_summary(
    full: &[u64; 33],
    resolve: impl Fn(&[u64], usize, &[&str]) -> Option<(&'static str, blake3::Hash)>,
) -> String {
    let mut out = String::new();
    for (i, record) in full[5..].chunks_exact(4).enumerate() {
        if record.iter().all(|&word| word == 0) {
            continue;
        }
        let at = 5 + 4 * i;
        if !out.is_empty() {
            out.push_str(", ");
        }
        match resolve(full, at, &["Vs", "Ms", "Ps"]) {
            Some((stage, hash)) => out.push_str(&format!("{i}:{at}:{stage}:{}", &hash.to_hex()[..16])),
            None => out.push_str(&format!("{i}:{at}:unresolved")),
        }
    }
    if out.is_empty() {
        out.push_str("none");
    }
    out
}

/// Log the extended words of a description whose short prefix has no
/// geometry: the one capture that tells an omitted stage from an unread
/// producer record. Bounded to eight samples, no behaviour change.
#[cfg(windows)]
fn log_record_scan(
    short: &[u64; 13],
    full: Option<&[u64; 33]>,
    resolve: &impl Fn(&[u64], usize, &[&str]) -> Option<(&'static str, blake3::Hash)>,
) {
    use std::sync::atomic::{AtomicU32, Ordering};
    static SAMPLES: AtomicU32 = AtomicU32::new(0);
    let sample = SAMPLES.fetch_add(1, Ordering::Relaxed) + 1;
    if sample > 8 {
        return;
    }
    match full {
        Some(full) => tracing::warn!(
            sample,
            short = ?short,
            extended = ?full,
            records = %record_summary(full, resolve),
            "a graphics description pairs no geometry in its short prefix: the producer's extended words (VICTORY_NATIVE_GRAPHICS_RECORD_SCAN)"
        ),
        None => tracing::warn!(
            sample,
            short = ?short,
            "a graphics description pairs no geometry in its short prefix: its extended words are unreadable (VICTORY_NATIVE_GRAPHICS_RECORD_SCAN)"
        ),
    }
}

/// Device method 0x1c8: a graphics pipeline from precompiled console code,
/// `(desc, iid, out)`. Words 1/2 are the register block, 3/4 the input layout
/// block, followed by (code, length, map, length) records. The short layout
/// carries two records. The opted-in 33-word layout carries seven. Host pipelines are made per set of
/// bound target formats ([`host_pipeline_for`]). A native mesh and pixel
/// pair uses the mesh path and its own vertex fetch.
pub(crate) extern "system" fn create_precompiled_graphics(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: the title's out pointer.
        unsafe { *out = std::ptr::null() };
    }
    #[cfg(windows)]
    {
        if !crate::precompiled::on(0x1c8) {
            missed(0x1c8, "VICTORY_PRECOMPILED");
            return E_NOTIMPL;
        }
        // The title's producer copies exactly 0x108 bytes into each graphics node.
        // Other callers can supply only the usual 13-word prefix.
        static EXTENDED: OnceLock<bool> = OnceLock::new();
        if *EXTENDED.get_or_init(|| std::env::var_os("VICTORY_NATIVE_GRAPHICS_WORDS").is_some_and(|v| v == "33")) {
            let Some(w) = words::<33>(desc) else {
                missed(0x1c8, "33-word graphics description unreadable");
                return E_INVALIDARG;
            };
            return native_graphics(&w, iid, out, precompiled);
        }
        let Some(w) = words::<13>(desc) else {
            missed(0x1c8, "description unreadable");
            return E_INVALIDARG;
        };
        let recover = recover_geometry_on();
        let scan = record_scan_on();
        if (recover || scan) && prefix_without_geometry(&w, &precompiled) {
            let full = words::<33>(desc);
            if scan {
                log_record_scan(&w, full.as_ref(), &precompiled);
            }
            if let Some(recovered) = full.and_then(|full| recovered_graphics(&w, full, recover, precompiled)) {
                use std::sync::atomic::{AtomicU32, Ordering};
                static RECOVERED: AtomicU32 = AtomicU32::new(0);
                let calls = RECOVERED.fetch_add(1, Ordering::Relaxed) + 1;
                if calls <= 4 || calls.is_power_of_two() {
                    tracing::warn!(
                        calls,
                        prefix = ?w,
                        geometry = ?recovered[25..29],
                        "a graphics description paired no geometry in its short prefix; its producer's extended record was used (VICTORY_NATIVE_GRAPHICS_RECOVER_GEOMETRY)"
                    );
                }
                return native_graphics(&recovered, iid, out, precompiled);
            }
        }
        native_graphics(&w, iid, out, precompiled)
    }
    #[cfg(not(windows))]
    {
        let _ = (desc, iid);
        E_NOTIMPL
    }
}

// Captured cable, terrain and character mesh PSOs have different register
// block lengths but the same 21-dword prefix before the common state.
#[cfg(windows)]
fn native_register_offset(descriptor_words: usize, stage: &str, regs: &[u8]) -> usize {
    if descriptor_words != 33 || stage != "mesh" || !matches!(regs.len(), 0x1e0 | 0x1e8 | 0x1f0) {
        return 0;
    }
    let word = |i: usize| u32::from_le_bytes(regs[i * 4..i * 4 + 4].try_into().unwrap());
    if word(60) == 0x0008_0000 && (word(61) & !3) == 0x0020_1a40 && word(93) == 0x0010_0000 {
        21 * 4
    } else {
        0
    }
}

#[cfg(windows)]
fn native_graphics(
    w: &[u64],
    iid: *const Iid,
    out: *mut This,
    resolve: impl Fn(&[u64], usize, &[&str]) -> Option<(&'static str, blake3::Hash)>,
) -> HRESULT {
    let block = |at: usize, most: u64| -> Option<Vec<u8>> {
        let (address, size) = (w[at], w[at + 1]);
        if address < 0x10000 || size == 0 || size > most {
            return None;
        }
        let mut bytes = vec![0u8; size as usize];
        crate::host::read_into(address as *const u8, &mut bytes).then_some(bytes)
    };
    let Some(mut regs) = block(1, 0x1000) else {
        missed(0x1c8, "register block unreadable");
        return E_INVALIDARG;
    };
    let mut geometry = None;
    let mut pixel = None;
    let mut found = Vec::new();
    for (i, record) in w[5..].chunks_exact(4).enumerate() {
        let at = 5 + 4 * i;
        if record.iter().all(|&word| word == 0) {
            continue;
        }
        if at >= 13 {
            // Both sections are produced by the same native tuple routine.
            // Reject incomplete records and unreadable maps before using their code.
            let mut marker = [0; 4];
            if record[0] < 0x10000 || !(crate::precompiled::HEAD as u64..=8 << 20).contains(&record[1])
                || record[2] < 0x10000 || !(4..=8 << 20).contains(&record[3])
                || !crate::host::read_into(record[2] as *const u8, &mut marker)
            {
                missed(0x1c8, "invalid extended native shader record");
                return E_NOTIMPL;
            }
        } else if record[0] == 0 {
            continue;
        }
        match resolve(w, at, &["Vs", "Ms", "Ps"]) {
            Some((stage @ ("Vs" | "Ms" | "Ps"), hash)) => {
                let role = match stage {
                    "Vs" => "vertex",
                    "Ms" => "mesh",
                    _ => "pixel",
                };
                let Some(c) = indexed_shader(role, hash, || crate::precompiled::read_container(hash)) else {
                    missed(0x1c8, "indexed container missing or corrupt");
                    return E_NOTIMPL;
                };
                found.push((at, stage, c.hash.clone()));
                let slot = if stage == "Ps" { &mut pixel } else { &mut geometry };
                if slot.replace(c).is_some() {
                    missed(0x1c8, "duplicate or conflicting native graphics stages");
                    return E_NOTIMPL;
                }
            }
            Some((stage, _)) => {
                missed(0x1c8, &format!("code found in a container of stage {stage}"));
                return E_NOTIMPL;
            }
            None => {
                missed(0x1c8, "code not in the precompiled index");
                return E_NOTIMPL;
            }
        }
    }
    let Some(geometry) = geometry else {
        let stages: Vec<&str> = found.iter().map(|(_, s, _)| *s).collect();
        let same = found.len() == 2 && found[0].2 == found[1].2;
        missed(
            0x1c8,
            &format!(
                "no vertex or mesh program (found {}{})",
                if stages.is_empty() {
                    "none".to_owned()
                } else {
                    stages.join("+")
                },
                if same { ", one container" } else { "" }
            ),
        );
        static SHOWN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SHOWN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
            tracing::warn!(
                description = ?w,
                ?found,
                "precompiled pipeline without a geometry-producing program: what its program pairs (word, stage, container) are"
            );
        }
        return E_NOTIMPL;
    };
    let offset = native_register_offset(w.len(), geometry.stage, &regs);
    if offset != 0 {
        regs.drain(..offset);
    }
    let layout = if geometry.stage == "mesh" {
        if pixel.is_none() && w.len() != 33 {
            missed(0x1c8, "native mesh description has unread pixel-stage slots");
            return E_NOTIMPL;
        }
        // A complete descriptor can omit PS for a depth-only draw. The host
        // mesh stream already supports an empty PS as well as a color shader.
        Vec::new()
    } else {
        block(3, 0x4000).unwrap_or_default()
    };
    let mut shaders = vec![geometry];
    shaders.extend(pixel);
    let variants = Variants {
        regs,
        layout,
        depth: None,
        rasterizer: None,
        blend: None,
        made: Mutex::new(HashMap::new()),
    };
    let mesh = shaders[0].stage == "mesh";
    let hr = hand_out_with(shaders, None, Some(Box::new(variants)), iid, out);
    if mesh && hr == crate::object::S_OK {
        // SAFETY: successful handout initialized the caller's result.
        note_native_mesh(false, &pipeline(unsafe { *out }).shaders);
    }
    hr
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        at += size;
    }
    hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    )
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
pub(crate) mod static_samplers;
#[cfg(windows)]
pub(crate) use static_samplers as samplers;
#[cfg(windows)]
mod make;

/// For the F1 menu: whether this start runs the title's ray-tracing resolve (the bounce light).
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn bounce_light_runs() -> bool {
    !make::rt_resolve_left_out()
}

/// For the F1 menu: whether this start runs the water's tiled light.
#[cfg(windows)]
#[allow(dead_code)]
pub(crate) fn water_light_runs() -> bool {
    !make::water_light_left_out_here()
}

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
}

#[cfg(test)]
mod tests {
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn native_program_lookup_checks_content_and_reuses_the_interned_shader() {
        let data = b"shader intern test: native variant shared with a regular pipeline";
        let hash = blake3::hash(data);
        assert!(super::indexed_shader("pixel", hash, || Some(vec![1, 2])).is_none());
        let native = super::indexed_shader("pixel", hash, || Some(data.to_vec())).unwrap();
        let regular = super::shader("pixel", data);
        let repeat = super::indexed_shader("pixel", hash, || panic!("read the same file twice")).unwrap();
        assert!(std::sync::Arc::ptr_eq(&native, &regular));
        assert!(std::sync::Arc::ptr_eq(&regular, &repeat));
    }

    #[cfg(windows)]
    #[test]
    fn native_cable_mesh_registers_restore_color_depth_and_blend_without_shifting_classic_state() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        // Values shared by two captured 0x1e8-byte cable register descriptions.
        let mut regs = [0u8; 0x1e8];
        for (i, value) in [(28usize, 0x2004_0080u32), (30, 0x80), (46, 1), (47, 0x50),
            (48, 0x10), (49, 4), (51, 0xf), (52, 0xcc0010), (60, 0x80000), (61, 0x201a42),
            (67, 0x7007e2), (69, 0x100ff00), (70, 0x100ff00), (72, u32::MAX),
            (73, 0xe5040504), (93, 0x100000)] {
            regs[4*i..4*i+4].copy_from_slice(&value.to_le_bytes());
        }
        let decode = |regs: &[u8]| host::GraphicsState::precompiled(
            regs, &[], Default::default(), DXGI_FORMAT(40), 1);
        let offset = native_register_offset(33, "mesh", &regs);
        assert_eq!(offset, 84);
        let state = decode(&regs[offset..]);
        let rt = state.blend.RenderTarget[0];
        assert_eq!(rt.RenderTargetWriteMask, 0xf);
        assert!(rt.BlendEnable.as_bool());
        assert_eq!(rt.SrcBlend, D3D12_BLEND_SRC_ALPHA);
        assert_eq!(rt.DestBlend, D3D12_BLEND_INV_SRC_ALPHA);
        assert!(state.depth.DepthEnable.as_bool());
        assert_eq!(state.depth.DepthWriteMask, D3D12_DEPTH_WRITE_MASK_ZERO);
        assert!(!state.depth.StencilEnable.as_bool());
        assert_eq!((state.depth.StencilReadMask, state.depth.StencilWriteMask), (255, 0));
        assert_eq!(native_register_offset(13, "mesh", &regs), 0);
        assert_eq!(native_register_offset(33, "vertex", &regs), 0);
        assert_eq!(native_register_offset(33, "mesh", &regs[..0x184]), 0);
        let unshifted = decode(&regs);
        assert_eq!(unshifted.blend.RenderTarget[0].RenderTargetWriteMask, 0);
        assert!(!unshifted.depth.DepthEnable.as_bool());
        regs[4 * 60] = 1;
        assert_eq!(native_register_offset(33, "mesh", &regs), 0);
    }

    #[cfg(windows)]
    #[test]
    fn native_mesh_gbuffer_lengths_share_color_and_depth_register_positions() {
        use windows::Win32::Graphics::Direct3D12::D3D12_DEPTH_WRITE_MASK_ALL;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        // Distinct observed states: three exports in df4b2c77 (0x1e0)
        // and 89a62261 (0x1f0), five in 9e3584ab (0x1f0).
        for (len, exports, mask, depth, targets) in [
            (0x1e0, 0x444, 0xfff, 0x5005e7, 3),
            (0x1f0, 0x444, 0xfff, 0x5005e7, 3),
            (0x1f0, 0x44444, 0xfffff, 0x7007e7, 5),
        ] {
            let mut regs = vec![0u8; len];
            for (i, val) in [(28, 0x2004_0080u32), (30, 0x80), (46, 1),
                    (49, exports), (51, mask), (60, 0x80000), (61, 0x201a40),
                    (67, depth), (72, mask), (93, 0x100000)] {
                regs[4*i..4*i+4].copy_from_slice(&val.to_le_bytes());
            }
            let offset = native_register_offset(33, "mesh", &regs);
            assert_eq!(offset, 21 * 4);
            let state = host::GraphicsState::precompiled(
                &regs[offset..], &[], Default::default(), DXGI_FORMAT(45), 1);
            for (slot, rt) in state.blend.RenderTarget.iter().enumerate() {
                assert_eq!(rt.RenderTargetWriteMask, if slot < targets { 15 } else { 0 });
            }
            assert!(state.depth.DepthEnable.as_bool());
            assert_eq!(state.depth.DepthWriteMask, D3D12_DEPTH_WRITE_MASK_ALL);
        }
    }

    #[cfg(windows)]
    #[test]
    fn native_mesh_pixel_pairs_use_mesh_variants_and_require_real_geometry() {
        let ps = b"native-pipeline-test-pixel-container";
        let ms = b"native-pipeline-test-mesh-container";
        let _keep = (shader("pixel", ps), shader("mesh", ms));
        let regs = [0u8; 0x1e8];
        let info = [0u8; 0x50];
        // Console 0x1c8: register block, info block and two (code, map) records.
        let mut desc = [0u64; 33];
        desc[1..7].copy_from_slice(&[regs.as_ptr() as u64, regs.len() as u64,
            info.as_ptr() as u64, info.len() as u64, ps.as_ptr() as u64, ps.len() as u64]);
        let resolve = |words: &[u64], at, allowed: &[&str]| {
            let (stage, bytes): (&str, &[u8]) = if words[at] == ps.as_ptr() as u64 {
                ("Ps", ps)
            } else if words[at] == ms.as_ptr() as u64 {
                ("Ms", ms)
            } else {
                return None;
            };
            assert!(allowed.contains(&stage));
            Some((stage, blake3::hash(bytes)))
        };
        let mut p = std::ptr::null();
        assert_eq!(native_graphics(&desc[..13], &PIPELINE_IIDS[0], &mut p, resolve), E_NOTIMPL);
        assert!(p.is_null());
        // A short reader misses the later code/map. In the full producer ABI
        // all seven fixed slots use this exact four-word record.
        let map = [0u32; 3];
        desc[25..29].copy_from_slice(&[ms.as_ptr() as u64, ms.len() as u64, 0, 0]);
        assert_eq!(native_graphics(&desc, &PIPELINE_IIDS[0], &mut p, resolve), E_NOTIMPL);
        assert!(p.is_null());
        desc[27..29].copy_from_slice(&[map.as_ptr() as u64, std::mem::size_of_val(&map) as u64]);
        assert_eq!(native_graphics(&desc, &PIPELINE_IIDS[0], &mut p, resolve), S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        let variants = pipeline(p).variants.as_ref().expect("per-target variants");
        assert!(variants.layout.is_empty());
        assert_eq!(variants.regs.len(), regs.len());
        let mut f = Formats { depth: 40, count: 1, samples: 2, ..Default::default() };
        f.targets[0] = 28;
        f.topology(2, true);
        let mesh = f.for_precompiled(pipeline(p).shaders[0].stage);
        assert_eq!((mesh.kind, mesh.rects, mesh.target_formats(), mesh.samples),
                   (3, false, f.target_formats(), 2));
        let vertex = f.for_precompiled("vertex");
        assert_eq!((vertex.kind, vertex.rects), (2, true));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
        // A depth pass supplies only MS. A short read cannot establish
        // that later program slots are empty.
        desc.copy_within(25..29, 5);
        desc[25..29].fill(0);
        p = std::ptr::null();
        assert_eq!(native_graphics(&desc[..13], &PIPELINE_IIDS[0], &mut p, resolve), E_NOTIMPL);
        assert!(p.is_null());
        assert_eq!(native_graphics(&desc, &PIPELINE_IIDS[0], &mut p, resolve), S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec())]);
        note_native_mesh(true, &pipeline(p).shaders);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "system" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }

    #[cfg(windows)]
    #[test]
    fn derived_pipeline_applies_depth_rasterizer_blend_and_ignores_unknown_tag() {
        use windows::Win32::Graphics::Direct3D12::*;
        let mut base = std::ptr::null();
        let (vs, ps) = ([1u8; 8], [2u8; 8]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 1),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, vs.as_ptr() as u64);
        put(0x20, vs.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        let desc = StreamDesc { size: stream.len(), stream: stream.as_ptr() };
        assert_eq!(create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut base), S_OK);

        let mut records = [[0u8; host::OVERRIDE_RECORD]; 4];
        // Tag 0: DepthStencil (DepthEnable = false)
        records[0][0..4].copy_from_slice(&0u32.to_le_bytes());
        let depth = D3D12_DEPTH_STENCIL_DESC { DepthEnable: false.into(), ..Default::default() };
        unsafe { std::ptr::write_unaligned(records[0][4..].as_mut_ptr().cast(), depth) };
        // Tag 1: Rasterizer (CullMode = NONE)
        records[1][0..4].copy_from_slice(&1u32.to_le_bytes());
        let raster = D3D12_RASTERIZER_DESC { CullMode: D3D12_CULL_MODE_NONE, ..Default::default() };
        unsafe { std::ptr::write_unaligned(records[1][4..].as_mut_ptr().cast(), raster) };
        // Tag 2: Blend (RT0 BlendEnable = true)
        records[2][0..4].copy_from_slice(&2u32.to_le_bytes());
        let mut blend = D3D12_BLEND_DESC::default();
        blend.RenderTarget[0].BlendEnable = true.into();
        unsafe { std::ptr::write_unaligned(records[2][4..].as_mut_ptr().cast(), blend) };
        // Tag 5: unknown tag -> ignored without error
        records[3][0..4].copy_from_slice(&5u32.to_le_bytes());

        let mut derived = std::ptr::null();
        let hr = create_derived(
            std::ptr::null(),
            base,
            records.len() as u32,
            records.as_ptr().cast(),
            &PIPELINE_IIDS[0],
            &mut derived,
        );
        assert_eq!(hr, S_OK);
        let g = pipeline(derived).host.graphics.as_deref().unwrap();
        assert!(!g.depth.DepthEnable.as_bool());
        assert_eq!(g.rasterizer.CullMode, D3D12_CULL_MODE_NONE);
        assert!(g.blend.RenderTarget[0].BlendEnable.as_bool());
        assert_eq!(typed_target(39, true), 40);
        assert_eq!(typed_target(39, false), 41);
        assert_eq!(typed_target(27, false), 28);
        assert_eq!(typed_target(29, false), 29);
        assert_eq!(typed_target(90, false), 87);
        assert_eq!(typed_target(91, false), 91);
        assert_eq!(typed_target(92, false), 88);
    }
}


#[cfg(all(test, windows))]
mod recover_tests {
    use super::*;
    use crate::object::S_OK;

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    static VS: &[u8] = b"native-recover-test-vertex-container";
    static PS: &[u8] = b"native-recover-test-pixel-container";
    static MS: &[u8] = b"native-recover-test-mesh-container";

    fn resolve(words: &[u64], at: usize, allowed: &[&str]) -> Option<(&'static str, blake3::Hash)> {
        let (stage, bytes) = if words[at] == VS.as_ptr() as u64 {
            ("Vs", VS)
        } else if words[at] == PS.as_ptr() as u64 {
            ("Ps", PS)
        } else if words[at] == MS.as_ptr() as u64 {
            ("Ms", MS)
        } else {
            return None;
        };
        allowed.contains(&stage).then(|| (stage, blake3::hash(bytes)))
    }

    /// The pixel-first short prefix every startup refusal shows.
    fn base() -> [u64; 33] {
        static REGS: [u8; 0x1e8] = [0; 0x1e8];
        static INFO: [u8; 0x50] = [0; 0x50];
        let mut desc = [0u64; 33];
        desc[1..7].copy_from_slice(&[
            REGS.as_ptr() as u64,
            REGS.len() as u64,
            INFO.as_ptr() as u64,
            INFO.len() as u64,
            PS.as_ptr() as u64,
            PS.len() as u64,
        ]);
        desc
    }

    fn with_geometry(mut desc: [u64; 33], code: &'static [u8]) -> [u64; 33] {
        static MAP: [u32; 3] = [0; 3];
        desc[25..29].copy_from_slice(&[
            code.as_ptr() as u64,
            code.len() as u64,
            MAP.as_ptr() as u64,
            std::mem::size_of_val(&MAP) as u64,
        ]);
        desc
    }

    #[test]
    fn short_graphics_prefix_recovers_the_producers_geometry_record() {
        let _keep = (shader("vertex", VS), shader("pixel", PS), shader("mesh", MS));
        let desc = with_geometry(base(), MS);
        let short: &[u64; 13] = desc[..13].try_into().unwrap();
        assert!(prefix_without_geometry(short, &resolve));
        assert!(producer_geometry(short, &desc, resolve));
        let summary = record_summary(&desc, resolve);
        assert!(summary.contains("0:5:Ps:"), "{summary}");
        assert!(summary.contains("5:25:Ms:"), "{summary}");
        // Off by default: the short refusal stays.
        assert_eq!(recovered_graphics(short, desc, false, resolve), None);
        let recovered = recovered_graphics(short, desc, true, resolve).expect("recovered record");
        let mut p = std::ptr::null();
        assert_eq!(native_graphics(&recovered, &PIPELINE_IIDS[0], &mut p, resolve), S_OK);
        assert_eq!(shaders(p), [("mesh", MS.to_vec()), ("pixel", PS.to_vec())]);
    }

    #[test]
    fn a_short_graphics_prefix_with_its_own_geometry_keeps_the_short_read() {
        let _keep = (shader("vertex", VS), shader("pixel", PS), shader("mesh", MS));
        static REGS: [u8; 0x1e8] = [0; 0x1e8];
        static INFO: [u8; 0x50] = [0; 0x50];
        let mut short = [0u64; 13];
        short[1..7].copy_from_slice(&[
            REGS.as_ptr() as u64,
            REGS.len() as u64,
            INFO.as_ptr() as u64,
            INFO.len() as u64,
            VS.as_ptr() as u64,
            VS.len() as u64,
        ]);
        short[9..13].copy_from_slice(&[PS.as_ptr() as u64, PS.len() as u64, 0, 0]);
        assert!(!prefix_without_geometry(&short, &resolve));
        // A complete short pair must win even when extended words carry a
        // geometry record.
        let mut full = [0u64; 33];
        full[..5].copy_from_slice(&short[..5]);
        full[5..9].copy_from_slice(&[VS.as_ptr() as u64, VS.len() as u64, 0, 0]);
        full[9..13].copy_from_slice(&[PS.as_ptr() as u64, PS.len() as u64, 0, 0]);
        let full = with_geometry(full, MS);
        assert_eq!(recovered_graphics(&short, full, true, resolve), None);
        let mut p = std::ptr::null();
        assert_eq!(native_graphics(&short, &PIPELINE_IIDS[0], &mut p, resolve), S_OK);
        assert_eq!(shaders(p), [("vertex", VS.to_vec()), ("pixel", PS.to_vec())]);
    }

    #[test]
    fn malformed_extended_records_keep_the_graphics_refusal() {
        let _keep = (shader("pixel", PS), shader("mesh", MS));
        let desc = with_geometry(base(), MS);
        let short: &[u64; 13] = desc[..13].try_into().unwrap();
        // No map on the geometry record: the extended validation refuses.
        let mut missing_map = desc;
        missing_map[27] = 0;
        missing_map[28] = 0;
        assert!(!producer_geometry(short, &missing_map, resolve));
        let mut p = std::ptr::null();
        assert_eq!(native_graphics(&missing_map, &PIPELINE_IIDS[0], &mut p, resolve), E_NOTIMPL);
        assert!(p.is_null());
        // A stage in a slot the producer never writes.
        let mut stray = desc;
        stray[17..21].copy_from_slice(&[
            MS.as_ptr() as u64,
            MS.len() as u64,
            missing_map[27],
            missing_map[28],
        ]);
        assert!(!producer_geometry(short, &stray, resolve));
        // An unresolved nonzero record in the short prefix: the trigger must
        // not read past what the short call could not establish.
        let mut bad = *short;
        bad[5] = 0x1234_5678;
        assert!(!prefix_without_geometry(&bad, &resolve));
        assert!(!producer_geometry(&bad, &desc, resolve));
    }

    #[test]
    fn ambiguous_extended_records_keep_the_graphics_refusal() {
        let _keep = (shader("pixel", PS), shader("mesh", MS));
        let desc = with_geometry(base(), MS);
        // Two pixel records: the extended record 1 must not paper over the
        // duplicate the short path refuses.
        let mut duplicate = desc;
        duplicate[9..13].copy_from_slice(&[PS.as_ptr() as u64, PS.len() as u64, 0, 0]);
        let short: &[u64; 13] = duplicate[..13].try_into().unwrap();
        assert!(prefix_without_geometry(short, &resolve));
        assert!(!producer_geometry(short, &duplicate, resolve));
        let mut p = std::ptr::null();
        assert_eq!(native_graphics(short, &PIPELINE_IIDS[0], &mut p, resolve), E_NOTIMPL);
        assert!(p.is_null());
        // Record 5 resolving to a pixel stage cannot complete a geometryless
        // prefix.
        let short: &[u64; 13] = desc[..13].try_into().unwrap();
        let mut pixel = desc;
        pixel[25..27].copy_from_slice(&[PS.as_ptr() as u64, PS.len() as u64]);
        assert!(!producer_geometry(short, &pixel, resolve));
    }

    #[test]
    fn geometryless_short_prefix_recovers_a_depth_only_mesh() {
        let _keep = shader("mesh", MS);
        let mut desc = base();
        desc[5..13].fill(0);
        let desc = with_geometry(desc, MS);
        let short: &[u64; 13] = desc[..13].try_into().unwrap();
        // This is the (found none) refusal: no stage at all in the prefix.
        assert!(prefix_without_geometry(short, &resolve));
        assert!(producer_geometry(short, &desc, resolve));
        assert_eq!(recovered_graphics(short, desc, false, resolve), None);
        let mut p = std::ptr::null();
        assert_eq!(native_graphics(short, &PIPELINE_IIDS[0], &mut p, resolve), E_NOTIMPL);
        assert!(p.is_null());
        let recovered = recovered_graphics(short, desc, true, resolve).expect("depth-only mesh");
        assert_eq!(native_graphics(&recovered, &PIPELINE_IIDS[0], &mut p, resolve), S_OK);
        assert_eq!(shaders(p), [("mesh", MS.to_vec())]);
    }
}
