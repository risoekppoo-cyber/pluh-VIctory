//! `victory play`, and `victory` started with no command at all (a double
//! click): the title with the settings this fork plays with, so that the
//! program alone, put beside the title's executable (the one its
//! `MicrosoftGame.config` names), is all there is to start: the launcher,
//! built in.
//!
//! Nothing is written beside the program or into the title's folder: the
//! settings the F1 menu saves (`victory-settings.txt`), the logs and NVIDIA's
//! files are kept under `%LOCALAPPDATA%\victory`, where the caches and the
//! saves already are.
//!
//! This build downloads nothing. NVIDIA's DLSS and frame generation files,
//! AMD's FSR 3 frame generation files and Microsoft's newer Direct3D 12
//! runtime are not part of this program: each is used where it was put
//! (`nvidia-sdk` and `amd-fidelityfx` under `%LOCALAPPDATA%\victory`, `D3D12`
//! beside the program), and a start without one says where it goes. MFG
//! Unlocker, someone else's mod that unlocks DLSS Frame Generation on RTX 20
//! and 30 cards, is not in this build.

use std::collections::BTreeMap;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// The title's executable in `dir`, as the manifest there
/// (`MicrosoftGame.config`) names it; `None` without a manifest, a name, or
/// that file.
fn manifest_executable(dir: &Path) -> Option<PathBuf> {
    let manifest = std::fs::read_to_string(dir.join("MicrosoftGame.config")).ok()?;
    let exe = dir.join(executable_named(&manifest)?);
    exe.is_file().then_some(exe)
}

/// The `Name` of a manifest's first `<Executable ...>` element: a plain file
/// name (no folder in it), or `None`.
fn executable_named(manifest: &str) -> Option<&str> {
    let (at, _) = manifest
        .match_indices("<Executable")
        .find(|(at, m)| manifest[at + m.len()..].starts_with(char::is_whitespace))?;
    let tag = &manifest[at..];
    let tag = &tag[..tag.find('>')?];
    let name = tag.split_once(" Name=\"").or_else(|| tag.split_once("\tName=\""))?.1;
    let name = name.split_once('"')?.0.trim();
    (!name.is_empty() && !name.contains(['/', '\\', ':']) && name != "." && name != "..").then_some(name)
}

/// The two AMD files FSR 3 frame generation loads (the layer's list).
const FSR_FILES: [&str; 2] = victory_hle::streamline::FSR_FILES;

/// The settings the title is started with.
const SETTINGS: &[(&str, &str)] = &[
    // Submission and copy machinery
    ("VICTORY_THIN", "1"),
    ("VICTORY_JOIN_PARTS", "8"),
    ("VICTORY_RELAY", "2"),
    ("VICTORY_RELAY_COPY", "1"),
    ("VICTORY_WIDE_BACK", "1"),
    ("VICTORY_CARD_REHASH_RUNS", "1"),
    ("VICTORY_JOIN_COPIES", "1"),
    ("VICTORY_CARD_STEPS", "2"),
    ("VICTORY_CARD_BUFFERS_MIN_KB", "64"),
    ("VICTORY_INDIRECT_WINDOW", "1"),
    ("VICTORY_INDIRECT_BATCH", "2"),
    ("VICTORY_UPLOAD_AHEAD", "1"),
    ("VICTORY_SHOW_AFTER", "1"),
    ("VICTORY_MAP_THREADS", "1"),
    // A frame's texture passes within 8 ms together; helpers woken at each submission's start
    // (foxhound 0.2.0-pre.4, from its PR #13; its launcher sets 8 and 1)
    ("VICTORY_TEXSPK_PASS_MS", "8"),
    ("VICTORY_PASSES_HOT", "1"),
    // Keep helper threads at normal priority so 8-core CPUs do not starve render/game threads
    ("VICTORY_HELPER_PRIORITY", "0"),
    // Shader writes into write-combined copies keep full GPU->CPU coherence by default (FIX-05)
    ("VICTORY_WC_NO_BACK", "0"),
    ("VICTORY_WC_NO_BACK_MIN_KB", "1024"),
    // Rebuild descriptor tables after cut lists and track aliased-texture copies exactly (FIX-06A/06E)
    ("VICTORY_CUT_TABLES", "1"),
    ("VICTORY_LIST_ALIAS_EXACT", "1"),
    // Class-2 GPU-resident buffers and 4-part split dispatches (FIX-08/09)
    ("VICTORY_GPU_RESIDENT", "1"),
    ("VICTORY_SPLIT_DISPATCH", "1"),
    ("VICTORY_ASYNC_PSO_SAVE", "1"),
    // Auto-adapt to each GPU's real DXGI VRAM budget while keeping pool spares bounded
    ("VICTORY_VRAM_BUDGET_MB", "0"),
    ("VICTORY_SPARES_BY_HEADROOM", "1"),
    // The title's page-mapping copies kept without Windows views
    ("VICTORY_SOFT_VIEWS", "copies"),
    // Textures
    ("VICTORY_TEXTURE_POOL", "1"),
    ("VICTORY_RIPE_BLOCKS", "0"),
    ("VICTORY_TEXTURE_NO_WAIT", "1"),
    ("VICTORY_TEXTURE_CATCHUP", "1"),
    ("VICTORY_TEXTURE_STAGE_MS", "16"),
    ("VICTORY_TEXTURE_RETRY", "1"),
    ("VICTORY_SWEEP_WRAP", "1"),
    ("VICTORY_LEVELS_ON_DEMAND", "1"),
    ("VICTORY_PRELUDE_UPLOADS", "1"),
    ("VICTORY_SHOW_NEW_LATER", "1"),
    ("VICTORY_POOL_SMALL", "0"),
    ("VICTORY_TABLED_REREAD", "1"),
    ("VICTORY_QUEUE_HOST_TEXTURES", "0"),
    // Descriptor heaps' records
    ("VICTORY_HEAP_SYNC_FIRST", "1"),
    ("VICTORY_SYNC_IN_PLACE", "1"),
    ("VICTORY_SPANS_QUICK", "1"),
    ("VICTORY_SYNC_FINE", "1"),
    ("VICTORY_HEAP_SYNC_AT_SUBMIT", "1"),
    // Light without the title's ray tracing (FIX-04 R27-guarded P26 + title camera/normals)
    ("VICTORY_AMBIENT", "0.8"),
    ("VICTORY_AMBIENT_AIR", "1.5"),
    ("VICTORY_AMBIENT_SPECULAR", "1"),
    ("VICTORY_AMBIENT_CAMERA", "title"),
    ("VICTORY_AMBIENT_NORMALS", "title"),
    // Pixel programs keep the console's early depth test
    ("VICTORY_EARLY_DEPTH", "1"),
    // Curated paired-lane Wave32 allowlist (includes BUG-017 face/hair fix & tree culling)
    (
        "VICTORY_PAIRED_ONLY",
        "0a5ecfee6b79e13b,71883e40620a567a,55679a0547649d0b,89d08e561897d4e5,21f7ad7863620328,7c9a6a83826cdfac,5dc3b25986622949,6f225b641c5b0708,b22a16a178976e1b",
    ),
    // Left out: the decal heap's defragmentation and the heat-haze pass
    ("VICTORY_LEAVE_OUT", "02384a60fda6f2d0,731a39171b568298"),
    // Pipelines the title makes are written down, for `victory warm`
    ("VICTORY_PIPELINE_BOOK", "1"),
    // Memory stack (skornuta): texture slots left unused are given back, old command allocators
    // are taken anew, small buffers share card memory (off since .8; on again 2026-11-28)
    ("VICTORY_SLOT_EVICT", "1"),
    ("VICTORY_ALLOCATOR_TRIM", "1"),
    ("VICTORY_BUDGET_PACK", "1"),
];

/// Path settings a start keeps from its surroundings; every other
/// `VICTORY_...` variable is cleared before the settings are put in (a
/// restart from the menu inherits the last run's).
///
/// `VICTORY_HOME` and `VICTORY_ADAPTER` are read again after the clearing:
/// the cache and save folders (`Config::load` in `run`), the restart the F1
/// menu or the warm-up starts (which inherits this environment), and the
/// card the host device is made on. Cleared, the caches and saves went to
/// `%LOCALAPPDATA%` with `VICTORY_HOME` set (#472), and a named card was
/// passed over for the one with the most memory.
const KEPT: &[&str] = &[
    "VICTORY_HOME",
    "VICTORY_ADAPTER",
    "VICTORY_D3D12_ADAPTER",
    "VICTORY_HEAP",
    "VICTORY_CONFIG",
    "VICTORY_GAME_DIR",
    "VICTORY_CACHE_DIR",
    "VICTORY_DATA_DIR",
    "VICTORY_STREAMLINE_DIR",
    "VICTORY_FIDELITYFX_DIR",
    "VICTORY_LOG",
];

const FG_TYPES: [&str; 3] = ["auto", "dlss", "fsr"];

const RESOLUTIONS: [&str; 1] = ["4k"];
/// Resolutions an older menu file may hold that this launcher does not offer
/// (executable output-size patching is omitted in this build): such a saved
/// choice gives way to the option's (`4k`).
const RETIRED_RESOLUTIONS: [&str; 3] = ["1080", "1440", "1080to1440"];
const DLSS_MODES: [&str; 5] = ["off", "dlaa", "quality", "balanced", "performance"];
const RTX5080_SETTINGS: &[(&str, &str)] = &[
    ("VICTORY_KEEP_CARD_ZERO_SOURCES", "1"),
    ("VICTORY_LIGHT_ATLAS_LOCAL", "1"),
    ("VICTORY_TEXTURE_CHANGE_CHECK", "1"),
    ("VICTORY_WARM_SCRATCH", "1"),
    ("VICTORY_LIBRARY_DEFER_STORE", "1"),
];
/// The Series S scene heights the F1 menu offers and the DLSS mode of each: the picture
/// is 1920x1080, the scene that mode's share of it (720: the game's own size, and what
/// it stays at without DLSS: the title's own FidelityFX path from 540 stopped it at the
/// start, 0xc0000094, a division by zero in the title, 2026-11-28).
const S_SIZES: [(&str, &str); 4] = [("1080", "dlaa"), ("720", "quality"), ("626", "balanced"), ("540", "performance")];

#[derive(clap::Args, Clone, Debug)]
pub(crate) struct Play {
    /// The title's executable or game folder. Without it: the one the
    /// `MicrosoftGame.config` beside this program names, else the one in the current folder.
    exe: Option<PathBuf>,
    /// The Series S profile (1280x720 inside: faster, softer).
    #[arg(long)]
    series_s: bool,
    /// 4k: the stock 3840x2160 Series X output (executable output-size
    /// patching is omitted in this build; use `--series-s` for 1080p output).
    #[arg(long, default_value = "4k", value_parser = RESOLUTIONS)]
    res: String,
    /// DLSS in place of the title's upscaling (needs NVIDIA's files).
    #[arg(long, default_value = "quality", value_parser = DLSS_MODES)]
    dlss: String,
    /// DLSS frame generation on from the start: frames shown for each one
    /// rendered, 2 to 6. Without it, it is off (see `--framegen-ready`).
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..=6))]
    framegen: Option<u32>,
    /// Frame generation made ready but off at the start, so that the F1 menu
    /// switches it while playing. Not by default: ready but off, frames go
    /// through Streamline's swap chain, which held an RTX 5070 Ti's first
    /// playable part at 14 a second (20 without).
    #[arg(long)]
    framegen_ready: bool,
    /// (The default now; still taken.)
    #[arg(long)]
    no_framegen_ready: bool,
    /// Which frame generation: auto (DLSS frame generation where the card has
    /// it, RTX 40 and later, else AMD FSR 3), dlss, or fsr (2X at most). FSR 3
    /// needs AMD's FidelityFX DLLs (`VICTORY_FIDELITYFX_DIR`, else a
    /// `fidelityfx` folder beside this program) and, on Series X, DLSS.
    #[arg(long, default_value = "auto", value_parser = FG_TYPES)]
    fg_type: String,
    /// Frames a second at most (30: the title's own rate; 1000: no cap).
    #[arg(long, default_value_t = 1000, value_parser = clap::value_parser!(u32).range(1..=1000))]
    fps: u32,
    /// Enable the RTX 5080 source changes. Each can be disabled with --set.
    #[arg(long)]
    rtx5080: bool,
    /// Use the current launch options for repeatable benchmarks.
    #[arg(long)]
    ignore_saved_settings: bool,
    /// Add or override a switch, as often as needed: `--set VICTORY_X=1`.
    #[arg(long = "set", value_name = "NAME=VALUE")]
    more: Vec<String>,
    /// Load overrides from a flat JSON object (`{"VICTORY_X":"1"}`) or
    /// `NAME=VALUE` lines file (immune to shell comma splitting).
    #[arg(long = "set-file", value_name = "PATH")]
    set_file: Vec<PathBuf>,
    /// Remove a switch from the preset/defaults: `--drop VICTORY_TABLE_MEMO_SLOTS`.
    #[arg(long = "drop", value_name = "NAME")]
    drops: Vec<String>,
    /// Print the resolved effective `VICTORY_*` switches as sorted JSON and exit
    /// without starting the title.
    #[arg(long)]
    pub(crate) print_effective_switches: bool,
    /// Make every shader before the title starts (`whiplash-nvidia preload`, as the
    /// F1 menu's "PRELOAD SHADERS" does): a while, maybe long.
    #[arg(long)]
    pub(crate) preload: bool,
}

/// What a preload is, said before it begins.
pub(crate) fn explain_preload() {
    println!();
    println!("Preloading shaders: every shader of the title is translated, then the pipelines the game");
    println!("made in earlier runs are built, and those it needs while loading are stored where it loads");
    println!("them from at the start, so it does not stop to make them while you play.");
    println!("This takes a while, and possibly a long time, depending on your hardware (CPU above all).");
    println!("What is done is kept: stopped (close this window), the next preload goes on from there.");
    println!("A later update of this build, or a new graphics driver, may need a new preload.");
    println!();
}

/// Runs `victory preload` over the title's folder with this start's settings
/// (the translations depend on them), then lets the start go on, whatever came of it.
pub(crate) fn preload(exe: &Path) {
    let folder = exe.parent().map(Path::to_path_buf).unwrap_or_default();
    let began = std::time::Instant::now();
    let done = std::env::current_exe().and_then(|program| {
        std::process::Command::new(program)
            .arg("preload")
            .arg(&folder)
            // Its own lines in this window; the start's log is the title's.
            .env_remove("VICTORY_LOG_FILE")
            .status()
    });
    let minutes = began.elapsed().as_secs_f64() / 60.0;
    match done {
        Ok(s) if s.success() => println!("Shaders preloaded in {minutes:.1} min. Starting the game."),
        Ok(s) => println!("The preload stopped ({s}) after {minutes:.1} min; what it did is kept. Starting the game."),
        Err(e) => println!("The preload did not start ({e}). Starting the game."),
    }
}

/// `%LOCALAPPDATA%\victory`, or the folder `VICTORY_HOME` names.
fn home() -> Result<PathBuf> {
    if let Some(home) = victory_core::config::home_override() {
        return Ok(home);
    }
    let base = std::env::var_os("LOCALAPPDATA").context("no %LOCALAPPDATA% to keep settings and logs in")?;
    Ok(PathBuf::from(base).join("victory"))
}

/// Where `play` looks for NVIDIA's files first.
fn nvidia_home() -> Result<PathBuf> {
    Ok(home()?.join("nvidia-sdk"))
}

fn has_streamline(dir: &Path) -> bool {
    dir.join("sl.interposer.dll").is_file()
}

/// The folder with NVIDIA's files: the one `VICTORY_STREAMLINE_DIR` names,
/// `nvidia-sdk` under our folder, or beside this program (a repository's
/// `nvidia-sdk`, or the files themselves).
fn streamline_dir(here: &Path) -> Option<PathBuf> {
    let named = std::env::var_os("VICTORY_STREAMLINE_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let ours = nvidia_home().ok().map(|d| d.join("Streamline").join("bin").join("x64"));
    let beside = [here.join("nvidia-sdk").join("Streamline").join("bin").join("x64"), here.to_path_buf()];
    named.into_iter().chain(ours).chain(beside).find(|d| has_streamline(d))
}

/// Where `play` looks for AMD's files first.
fn amd_home() -> Result<PathBuf> {
    Ok(home()?.join("amd-fidelityfx"))
}

fn has_fsr(dir: &Path) -> bool {
    FSR_FILES.iter().all(|f| dir.join(f).is_file())
}

/// The folder with AMD's FSR 3 files: the one `VICTORY_FIDELITYFX_DIR` names,
/// `amd-fidelityfx` under our folder, or beside this program (a `fidelityfx` folder,
/// a repository's `amd-sdk`, or the files themselves).
fn fidelityfx_dir(here: &Path) -> Option<PathBuf> {
    fidelityfx_dirs(here).into_iter().find(|d| has_fsr(d))
}

/// What the start says of frame generation before the title starts: why it was
/// left unasked (`FgOff::SWITCH`, which the layer's notice and F1's row say too), and which
/// files of those DLSS frame generation loads are not in NVIDIA's folder (the folder is found
/// by `sl.interposer.dll` alone; Streamline then refused frame generation in the log only).
fn framegen_said(s: &BTreeMap<String, String>, streamline: Option<&Path>) -> Vec<String> {
    use victory_hle::streamline::{DLSS_G_FILES, FgOff, missing};
    let mut said = Vec::new();
    if let Some(why) = s.get(FgOff::SWITCH).and_then(|v| FgOff::from_switch(v)) {
        let because = match why {
            FgOff::DlssOff => "frame generation runs only with DLSS upscaling on (F1, DLSS Super Resolution)".to_owned(),
            _ => format!(
                "no folder with NVIDIA's Streamline files in it was found (VICTORY_STREAMLINE_DIR, {}, \
                 or nvidia-sdk\\Streamline\\bin\\x64 beside victory.exe)",
                nvidia_home().map_or_else(|_| "nvidia-sdk".to_owned(), |h| h.join("Streamline").join("bin").join("x64").display().to_string())
            ),
        };
        said.push(format!("frame gen      {}: {because}", why.words()));
    }
    if s.get("VICTORY_FRAMEGEN").is_some_and(|v| v == "1")
        && let Some(dir) = streamline
    {
        let gone = missing(dir, &DLSS_G_FILES);
        if let Some(first) = gone.first().copied() {
            said.push(format!(
                "frame gen      {}: {} not in {}, and DLSS frame generation loads {} from there",
                FgOff::NvidiaFiles(first).words(),
                gone.join(", "),
                dir.display(),
                if gone.len() == 1 { "it" } else { "them" }
            ));
        }
    }
    said
}

/// The folders AMD's files are looked for in, in order ([`fidelityfx_dir`]).
fn fidelityfx_dirs(here: &Path) -> Vec<PathBuf> {
    let named = std::env::var_os("VICTORY_FIDELITYFX_DIR").filter(|v| !v.is_empty()).map(PathBuf::from);
    let ours = amd_home().ok();
    let beside = [here.join("fidelityfx"), here.join("amd-sdk").join("FidelityFX").join("bin"), here.to_path_buf()];
    named.into_iter().chain(ours).chain(beside).collect()
}

/// Where none of `dirs` has both of AMD's files: which are missing, in the first folder that
/// has one of them, else in all of them. `None`: a folder has both.
fn fsr_missing_said(dirs: &[PathBuf]) -> Option<String> {
    use victory_hle::streamline::{FgOff, missing};
    if dirs.iter().any(|d| has_fsr(d)) {
        return None;
    }
    Some(match dirs.iter().find(|d| missing(d, &FSR_FILES).len() < FSR_FILES.len()) {
        Some(dir) => {
            let gone = missing(dir, &FSR_FILES);
            format!(
                "frame gen      {}: {} has the other of AMD's two files and not {}, which FSR 3 frame generation loads too",
                FgOff::AmdFiles(gone.first().copied()).words(),
                dir.display(),
                gone.join(", ")
            )
        }
        None => format!(
            "frame gen      {}: {} are in none of {}",
            FgOff::AmdFiles(None).words(),
            FSR_FILES.join(" and "),
            dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")
        ),
    })
}

/// The lines `NAME=value` of the menu's file.
fn parse_menu(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .filter(|(k, _)| {
            k.starts_with("VICTORY_") && k.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        })
        .collect()
}

/// The settings of a start and whether it is the Series S profile: the
/// options, what the menu saved over them (`menu`), `--set` over both.
/// `streamline`: the folder with NVIDIA's files, if there is one.
fn settings(o: &Play, menu: &[(String, String)], streamline: Option<&Path>) -> (BTreeMap<String, String>, bool) {
    let saved = |k: &str| menu.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    let series_s = saved("VICTORY_MENU_CONSOLE").map_or(o.series_s, |c| c == "series-s");
    let saved_res = saved("VICTORY_MENU_RES");
    if let Some(r) = saved_res.filter(|r| RETIRED_RESOLUTIONS.contains(r)) {
        println!("resolution     the saved {r} is not offered in this build: {} instead", o.res);
    }
    let res = saved_res.filter(|r| RESOLUTIONS.contains(r)).unwrap_or(&o.res);
    let mut dlss = saved("VICTORY_MENU_DLSS").filter(|d| DLSS_MODES.contains(d)).unwrap_or(&o.dlss);
    // Series S picture: the scene's size, which with DLSS on is its mode (the menu keeps the
    // two matched); not saved yet, it is the DLSS mode's.
    let s_res = saved("VICTORY_MENU_S_RES")
        .and_then(|r| S_SIZES.iter().find(|(h, _)| *h == r))
        .or_else(|| S_SIZES.iter().find(|(_, m)| *m == dlss))
        .map_or("720", |(h, _)| *h);
    if series_s
        && dlss != "off"
        && let Some((_, mode)) = S_SIZES.iter().find(|(h, _)| *h == s_res)
    {
        dlss = *mode;
    }
    // 0: off; 2 to 6: that many frames shown for each one rendered (1, from an older file: 2).
    let (mut framegen, mut times) = (o.framegen.is_some(), o.framegen.unwrap_or(2));
    if let Some(saved) = saved("VICTORY_MENU_FRAMEGEN") {
        let n = saved.parse::<u32>().ok().filter(|n| (1..=6).contains(n));
        framegen = n.is_some();
        if let Some(n) = n.filter(|n| *n >= 2) {
            times = n;
        }
    }
    let fg_type = saved("VICTORY_MENU_FG_TYPE").filter(|t| FG_TYPES.contains(t)).unwrap_or(&o.fg_type);
    let fps = saved("VICTORY_MENU_FPS")
        .and_then(|f| f.parse::<u32>().ok())
        .filter(|f| (1..=1000).contains(f))
        .unwrap_or(o.fps);

    let mut s: BTreeMap<String, String> = SETTINGS.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
    if o.rtx5080 {
        s.extend(RTX5080_SETTINGS.iter().map(|(key, value)| ((*key).to_owned(), (*value).to_owned())));
    }
    let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
    let (mut dlss_on, mut framegen_x) = (false, None);
    if dlss != "off"
        && let Some(dir) = streamline
    {
        dlss_on = true;
        set("VICTORY_DLSS", "1");
        set("VICTORY_DLSS_MODE", dlss);
        set("VICTORY_STREAMLINE_DIR", &dir.to_string_lossy());
        if framegen {
            framegen_x = Some(times);
        } else if o.framegen_ready && !o.no_framegen_ready {
            framegen_x = Some(0); // ready, off
        }
        if let Some(x) = framegen_x {
            set("VICTORY_FRAMEGEN", "1");
            set("VICTORY_FRAMEGEN_X", &x.to_string());
            // Frame generation takes 1.5 to 2 GB of the card's memory, which the layer
            // otherwise fills with textures: on from the start it is left a fifth of the
            // budget; ready but off, a little less is held back.
            set("VICTORY_TEXTURE_ROOM_PERCENT", if framegen { "80" } else { "86" });
        }
    }
    // Frame generation chosen (on, or made ready) and DLSS not running, which both kinds need
    // here: neither is asked for, as before, and the layer is told why, for its notice and F1's
    // row, as the start says it (`framegen_said`). It was dropped with no word before.
    if (framegen || o.framegen_ready && !o.no_framegen_ready) && !dlss_on {
        use victory_hle::streamline::{DLSS_G_FILES, FgOff};
        let why = if dlss == "off" { FgOff::DlssOff } else { FgOff::NvidiaFiles(DLSS_G_FILES[0]) };
        set(FgOff::SWITCH, &why.switch_value());
    }
    // AMD FSR 3 frame generation, made ready as DLSS frame generation is: auto, the layer uses
    // it only where DLSS frame generation does not run; fsr, DLSS frame generation is not asked.
    // The layer checks the files and the card and says at the start what runs and why not.
    // Only with DLSS on: it never runs without DLSS's upscaling, and made ready without it (the
    // title's FidelityFX then left with AMD's files) the title stopped during the boot screens
    // (a check, 0x80000003, or exit code 3; #331, #459: --no-framegen-ready avoided it).
    if dlss_on && fg_type != "dlss" && (framegen || o.framegen_ready && !o.no_framegen_ready) {
        set("VICTORY_FSR_FRAMEGEN", "1");
        if fg_type == "fsr" {
            s.remove("VICTORY_FRAMEGEN");
        }
        let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
        let x = *framegen_x.get_or_insert(if framegen { times } else { 0 });
        set("VICTORY_FRAMEGEN_X", &x.to_string());
        if !s.contains_key("VICTORY_TEXTURE_ROOM_PERCENT") {
            s.insert("VICTORY_TEXTURE_ROOM_PERCENT".to_owned(), if framegen { "80" } else { "86" }.to_owned());
        }
    }
    let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
    set("VICTORY_FRAME_INTERVAL_US", &(1_000_000.0 / f64::from(fps)).round().to_string());
    for (k, v) in menu.iter().filter(|(k, _)| !k.starts_with("VICTORY_MENU_")) {
        if v.is_empty() {
            s.remove(k);
        } else {
            s.insert(k.clone(), v.clone());
        }
    }
    for (k, v) in o.more.iter().filter_map(|m| m.split_once('=')) {
        s.insert(k.trim().to_owned(), v.trim().to_owned());
    }
    for drop_name in &o.drops {
        let key = drop_name.trim();
        if !key.is_empty() {
            s.remove(key);
        }
    }
    with_paired_water(&mut s);
    // For the menu: what it shows as the current choices.
    let mut set = |k: &str, v: &str| drop(s.insert(k.to_owned(), v.to_owned()));
    set("VICTORY_MENU_CONSOLE", if series_s { "series-s" } else { "series-x" });
    set("VICTORY_MENU_RES", res);
    set("VICTORY_MENU_S_RES", if dlss_on { s_res } else { "720" });
    set("VICTORY_MENU_DLSS", if dlss_on { dlss } else { "off" });
    set("VICTORY_MENU_FRAMEGEN", &framegen_x.unwrap_or(0).to_string());
    set("VICTORY_MENU_FG_TYPE", fg_type);
    set("VICTORY_MENU_FPS", &fps.to_string());
    (s, series_s)
}

/// The 44 programs ItsYusei99/whiplash-nvidia fc05f1c7 added to `VICTORY_PAIRED_ONLY` for clearer
/// far water (RTX 4070, Series X with ray tracing; the near water not confirmed): the list that
/// fixed the water in ProjectLeonida/mandy, among them the water's tile list
/// `CS_TransmissionVolumetrics_GenerateTiles` (`1aa247ed3653b616`, mandy#2617) and four compute
/// programs that did not translate on 32-lane hosts.
const PAIRED_WATER: &str = "1aa247ed3653b616,1f1fbd86759b3da2,b96880482a17f632,d2b169b82f67ec5b,7168dd781ca7efb9,\
6b82bc7d22016cb5,11276d0c8bbe180a,5e3dd99e0f067aee,57f1b81de55c2842,339d476c267c03c7,39998898c90889b2,c042a10ed3428758,\
c85cb6bc1cd8e2ad,c80d02ddc38ef279,be6ce5d849d51127,922e1d0ee1e19a85,0ffd3b911e35e7d0,3c9d23fa83d63d43,4031c6c05fa7ec48,\
bc76c37f9fa3672b,d3e5b737ea7cc150,55d2bce91ec9abcc,f8f712930c606707,40bc5fd052acfdf4,294e7cdd91ebd1f1,b7953a05b189dfc1,\
a53a7977fe762268,be14e72d86362031,0a5d4f9047b3dce4,8dd8d739047fe557,12b0005a30bc18a9,2620618869072a85,eb9a057a81d18c42,\
89ed0b981f99573c,b2711644ca5566cc,0903802745985664,ce2378e5e8711aad,136986812880cead,3c196d81eca7ff15,acf14a70f37fb012,\
f79824724d8e2daf,f0aa2b1e79275592,c4183d3cbee28e8e,2e92491c2ae5472b";

/// `VICTORY_PAIRED_WATER=1` (off by default): [`PAIRED_WATER`] joins `VICTORY_PAIRED_ONLY`, after
/// the menu's and `--set`'s choices (those already there are not named twice). The shader cache
/// keys on `VICTORY_PAIRED_ONLY`'s value, so the list's translations are kept apart.
fn with_paired_water(s: &mut BTreeMap<String, String>) {
    if s.get("VICTORY_PAIRED_WATER").is_none_or(|v| v != "1") {
        return;
    }
    let only = s.entry("VICTORY_PAIRED_ONLY".to_owned()).or_default();
    for hash in PAIRED_WATER.split(',') {
        if !only
            .split([',', ';', ' '])
            .any(|h| h.trim().eq_ignore_ascii_case(hash))
        {
            if !only.is_empty() {
                only.push(',');
            }
            only.push_str(hash);
        }
    }
}

/// `year-month-day-hour-minute-second` (UTC) of `seconds` since 1970.
fn stamp(seconds: u64) -> String {
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    // (Howard Hinnant's civil-from-days.)
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}{month:02}{day:02}-{:02}{:02}{:02}", rest / 3600, rest % 3600 / 60, rest % 60)
}

/// A new log file's name under `logs`, the ten newest of ours kept. The
/// process id is part of it: two starts in one second (a test beside a
/// player's own start, 2026-11-26) had the same name, and one of them was
/// left without a log.
fn log_file(logs: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(logs).with_context(|| format!("creating {}", logs.display()))?;
    let mut old: Vec<PathBuf> = std::fs::read_dir(logs)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name().is_some_and(|n| {
                let s = n.to_string_lossy();
                s.starts_with(LOG_PREFIX)
            })
        })
        .collect();
    old.sort();
    for gone in old.iter().rev().skip(9) {
        let _ = std::fs::remove_file(gone);
    }
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    Ok(logs.join(format!("{LOG_PREFIX}{}-{}.log", stamp(now), std::process::id())))
}

/// The start of the built-in launcher's log names.
const LOG_PREFIX: &str = "victory-pluh-play-";

/// At a start without NVIDIA's files: says where to put them (this build
/// downloads nothing). `picked`: DLSS was turned on in the F1 menu, which
/// needs them.
fn offer_dlss(picked: bool) {
    let folder = nvidia_home().map_or_else(|_| "nvidia-sdk under %LOCALAPPDATA%\\victory".to_owned(), |to| to.display().to_string());
    if picked {
        println!("DLSS was picked in the F1 menu, and NVIDIA's DLSS and frame generation files are not on this PC.");
    } else {
        println!("No NVIDIA files: running without DLSS and frame generation (this build does not download them).");
    }
    println!("They are NVIDIA's own (the Streamline SDK, from NVIDIA): put its Streamline folder into {folder},");
    println!("so that Streamline\\bin\\x64\\sl.interposer.dll is there, and start again.");
}

/// At a start that would use FSR 3 without AMD's files: says where to put
/// them (this build downloads nothing).
fn offer_fsr(_card: &str) {
    let folder = amd_home().map_or_else(|_| "amd-fidelityfx under %LOCALAPPDATA%\\victory".to_owned(), |to| to.display().to_string());
    println!("No AMD FSR 3 files: frame generation stays off on this card (this build does not download them).");
    println!("They are AMD's own (the FidelityFX SDK, from AMD): put {} into {folder} and start again.", FSR_FILES.join(" and "));
}

/// A GeForce RTX of the 20 or 30 series ("NVIDIA GeForce RTX 3080", "... RTX 2060 SUPER"): DLSS
/// runs, DLSS Frame Generation only with MFG Unlocker.
fn older_rtx(name: &str) -> bool {
    let name = name.to_ascii_uppercase();
    let Some(at) = name.find("RTX") else { return false };
    let model: String = name[at + 3..].trim_start().chars().take_while(char::is_ascii_digit).collect();
    model.len() == 4 && (model.starts_with("20") || model.starts_with("30"))
}

/// With MFG Unlocker on: the DLL. Always `None`, said: the unlocker is not
/// in this build.
fn mfg_dll() -> Option<PathBuf> {
    println!("MFG UNLOCKER is on, and the unlocker for older cards is not in this build: running without it.");
    None
}

/// Loads MFG Unlocker (`VICTORY_MFG_UNLOCKER_DLL`, set by [`prepare`] with the option on) into
/// this process, before the layer makes its device or loads Streamline: it wraps NVIDIA's frame
/// generation from there, as it would loaded by Windows in place of `winmm.dll`. It writes its
/// own logs and settings (`RTXMFG-...`) beside the program; Backspace opens its menu.
pub(crate) fn load_mfg() {
    let Some(dll) = std::env::var_os("VICTORY_MFG_UNLOCKER_DLL").filter(|v| !v.is_empty()).map(PathBuf::from) else {
        return;
    };
    match victory_hle::streamline::load_mod("MFG Unlocker (F1, MFG UNLOCKER)", &dll) {
        Ok(()) => println!("MFG Unlocker loaded ({}). Backspace opens its menu.", dll.display()),
        Err(code) => println!("MFG Unlocker did not load (Windows error {code}): running without it."),
    }
}

/// `D3D12` beside this program: where Windows looks for Microsoft's newer
/// Direct3D 12 runtime (main.rs's `D3D12SDKPath`).
fn d3d12_dir() -> Result<PathBuf> {
    let program = std::env::current_exe().context("this program's own path")?;
    Ok(program.parent().map(Path::to_path_buf).unwrap_or_default().join("D3D12"))
}

/// The highest shader model the default GPU runs, asked by a process of our
/// own (`victory shader-model`: a process keeps the first Direct3D 12 runtime
/// it loads, and this one is yet to choose). `None`: no answer.
fn shader_model() -> Option<(u32, u32)> {
    let program = std::env::current_exe().ok()?;
    let out = std::process::Command::new(program)
        .arg("shader-model")
        .env_remove("VICTORY_LOG_FILE")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let (major, minor) = text.lines().rev().find_map(|l| l.trim().split_once('.'))?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

/// Makes sure the GPU runs the translated shaders' model (6.6) before the
/// title starts. Below 6.6 every pipeline is refused and the title closes
/// within seconds, so such a start stops here, saying why. Where Windows'
/// own Direct3D 12 does not run it (Windows 10), Microsoft's newer runtime
/// in `D3D12` beside this program does; this build does not download it,
/// and says where it goes.
///
/// On Windows 10 the runtime is needed even where its own reports 6.6 or
/// more (an up-to-date driver says 6.8): Windows 10's own Direct3D 12
/// refuses the root signatures the translated shaders need (descriptor
/// heaps indexed directly), and the title closed a second after its first
/// frame (2026-11-27, Windows 10 21H2 LTSC with an RTX 4060, issue #290;
/// #123 and discussion #186 found the same refusal).
fn check_shader_model() -> Result<()> {
    let needed = victory_hle::streamline::SHADER_MODEL_NEEDED;
    let Some(found) = shader_model() else { return Ok(()) };
    let to = d3d12_dir()?;
    let had = to.join("D3D12Core.dll").is_file();
    let windows_10 = !had && crate::windows_build().is_some_and(|build| build < 22000);
    if found >= needed && !windows_10 {
        return Ok(());
    }
    if !had {
        if found < needed {
            println!("This PC's Direct3D 12 runs shader model {}.{}, and the game's translated shaders need 6.6.", found.0, found.1);
            println!("Windows 10's own Direct3D 12 stops at 6.5; Microsoft's newer runtime (the D3D12 Agility SDK)");
            println!("runs 6.6.");
        } else {
            println!("This is Windows 10: its own Direct3D 12 refuses root signatures the game's translated shaders");
            println!("need, and the game would close at the start. Microsoft's newer runtime (the D3D12 Agility SDK)");
            println!("takes them.");
        }
        println!("It is Microsoft's own, under Microsoft's licence; this build does not download it. Put the");
        println!("D3D12Core.dll of its package into {} and start again.", to.display());
    }
    if found >= needed {
        println!("Starting with Windows 10's own Direct3D 12: the game may close at the start.");
        return Ok(());
    }
    anyhow::bail!(
        "this PC's Direct3D 12 runs shader model {}.{}, and the game needs 6.6: every shader would be \
         refused and the game would close at once. {}",
        found.0,
        found.1,
        if to.join("D3D12Core.dll").is_file() {
            "Microsoft's newer runtime is in place (D3D12 beside victory.exe), so it is the graphics \
             driver: update it, or use Windows 11".to_owned()
        } else {
            format!(
                "Microsoft's newer runtime (D3D12Core.dll of the D3D12 Agility SDK, which this build does not \
                 download) goes into {}; or use Windows 11",
                to.display()
            )
        }
    )
}

/// DLLs beside this program under the names of Windows' own that it loads (a
/// mod's proxy: MFG Unlocker as `winmm.dll` unlocks DLSS Frame Generation on
/// RTX 20 and 30 cards), for the log: a report then says what else ran.
fn mod_dlls(here: &Path) -> Vec<String> {
    const NAMES: [&str; 7] = ["winmm.dll", "version.dll", "dxgi.dll", "d3d12.dll", "xinput1_4.dll", "dinput8.dll", "winhttp.dll"];
    NAMES.iter().filter(|n| here.join(n).is_file()).map(|n| (*n).to_owned()).collect()
}

/// How long the first start of a new victory.exe plays before it restarts,
/// counted from the first frame of the game's world (100 draws or more).
const WARMUP_SECONDS: u32 = 10;

/// The file that says this victory.exe (its bytes) had its warm-up start:
/// `%LOCALAPPDATA%\victory\warmed\<hash>`. `None`: the exe could not be read.
fn warmup_mark(home: &Path, program: &Path) -> Option<PathBuf> {
    let bytes = std::fs::read(program).ok()?;
    let hash = blake3::hash(&bytes).to_hex();
    Some(home.join("warmed").join(&hash.as_str()[..16]))
}

/// What a start needs once its settings are in the environment.
pub(crate) struct Ready {
    pub(crate) exe: PathBuf,
    pub(crate) series_s: bool,
}

/// Resolves the title executable from an explicit executable path, a game
/// folder (`MicrosoftGame.config` or `game_scarlett_master.exe`), or the
/// manifest beside this program / in the current folder.
fn resolve_exe(target: Option<&Path>, here: &Path) -> Result<PathBuf> {
    match target {
        Some(path) if path.is_dir() => manifest_executable(path)
            .or_else(|| {
                let fallback = path.join("game_scarlett_master.exe");
                fallback.is_file().then_some(fallback)
            })
            .with_context(|| {
                format!(
                    "no title executable found in {} (expected MicrosoftGame.config or game_scarlett_master.exe)",
                    path.display()
                )
            }),
        Some(path) => Ok(path.to_path_buf()),
        None => [here, Path::new(".")].iter().find_map(|dir| manifest_executable(dir)).with_context(|| {
            format!(
                "no title beside this program ({}): put the program into your own dump's folder, beside \
                 its MicrosoftGame.config, or pass the game folder/executable (`whiplash-nvidia play <path>`)",
                here.display()
            )
        }),
    }
}

/// Validates a `NAME=VALUE` switch entry from `--set` or `--set-file`.
/// Rejects malformed syntax, double-prefixed `VICTORY_VICTORY_*` keys,
/// comma-smashed key names (PowerShell `-File` pitfalls), and known-invalid
/// empty values such as `VICTORY_DLSS_PRESET=`.
fn validate_switch_kv(key: &str, value: &str) -> Result<(String, String)> {
    let k = key.trim();
    let v = value.trim();
    anyhow::ensure!(!k.is_empty(), "empty switch name in --set/--set-file");
    anyhow::ensure!(
        !k.contains([',', ';', ' ', '\t']),
        "invalid switch name `{k}`: contains separator/whitespace (pass one switch per --set or use --set-file)"
    );
    anyhow::ensure!(
        !k.starts_with("VICTORY_VICTORY_"),
        "invalid double-prefixed switch `{k}`"
    );
    anyhow::ensure!(
        k.starts_with("VICTORY_")
            && k.bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
        "invalid switch name `{k}`: expected VICTORY_[A-Z0-9_]+"
    );
    if k == "VICTORY_DLSS_PRESET" {
        anyhow::ensure!(
            !v.is_empty(),
            "VICTORY_DLSS_PRESET cannot be empty (use `default` or `--drop VICTORY_DLSS_PRESET`)"
        );
    }
    Ok((k.to_owned(), v.to_owned()))
}

/// Validates a switch name passed to `--drop`.
fn validate_drop_name(raw: &str) -> Result<String> {
    let k = raw.trim();
    anyhow::ensure!(!k.is_empty(), "empty switch name in --drop");
    anyhow::ensure!(
        !k.contains([',', ';', ' ', '\t']),
        "invalid --drop switch name `{k}`: contains separator/whitespace (repeat --drop per switch)"
    );
    anyhow::ensure!(
        !k.starts_with("VICTORY_VICTORY_"),
        "invalid double-prefixed --drop switch `{k}`"
    );
    anyhow::ensure!(
        k.starts_with("VICTORY_")
            && k.bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'),
        "invalid --drop switch name `{k}`: expected VICTORY_[A-Z0-9_]+"
    );
    Ok(k.to_owned())
}

/// Unescapes a JSON string starting right after the opening `"` and returns
/// `(decoded, rest_after_closing_quote)`.
fn parse_json_string(mut input: &str) -> Result<(String, &str)> {
    let mut out = String::new();
    let mut chars = input.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Ok((out, chars.as_str())),
            '\\' => {
                let esc = chars.next().context("unterminated escape in JSON string")?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let hex: String = chars.by_ref().take(4).collect();
                        anyhow::ensure!(hex.len() == 4, "short \\u escape in JSON string");
                        let cp = u32::from_str_radix(&hex, 16)
                            .with_context(|| format!("invalid \\u{hex} escape in JSON string"))?;
                        let ch = char::from_u32(cp)
                            .with_context(|| format!("invalid Unicode scalar U+{cp:04X}"))?;
                        out.push(ch);
                    }
                    other => anyhow::bail!("unsupported JSON escape `\\{other}`"),
                }
            }
            other => out.push(other),
        }
    }
    input = "";
    let _ = input;
    anyhow::bail!("unterminated JSON string")
}

/// Parses a flat JSON object `{"VICTORY_A": "1", "VICTORY_B": 2}` or
/// `NAME=VALUE` lines into validated `(key, value)` pairs.
fn parse_set_file_text(text: &str) -> Result<Vec<(String, String)>> {
    let trimmed = text.trim_start_matches('\u{feff}').trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(mut rest) = trimmed.strip_prefix('{') {
        let mut out = Vec::new();
        loop {
            rest = rest.trim_start();
            if let Some(after) = rest.strip_prefix('}') {
                anyhow::ensure!(after.trim().is_empty(), "trailing content after JSON object");
                return Ok(out);
            }
            rest = rest
                .strip_prefix('"')
                .context("expected quoted key in JSON --set-file")?;
            let (key, after_key) = parse_json_string(rest)?;
            rest = after_key.trim_start();
            rest = rest
                .strip_prefix(':')
                .context("expected `:` after key in JSON --set-file")?
                .trim_start();
            let (value, after_val) = if let Some(str_body) = rest.strip_prefix('"') {
                parse_json_string(str_body)?
            } else {
                let end = rest.find([',', '}', '\r', '\n']).unwrap_or(rest.len());
                let raw = rest[..end].trim();
                anyhow::ensure!(!raw.is_empty(), "missing value for `{key}` in JSON --set-file");
                anyhow::ensure!(
                    !raw.starts_with('{') && !raw.starts_with('['),
                    "nested JSON values are not supported for `{key}` in --set-file"
                );
                (raw.to_owned(), &rest[end..])
            };
            out.push(validate_switch_kv(&key, &value)?);
            rest = after_val.trim_start();
            if let Some(after_comma) = rest.strip_prefix(',') {
                rest = after_comma;
            } else if let Some(after_brace) = rest.strip_prefix('}') {
                anyhow::ensure!(
                    after_brace.trim().is_empty(),
                    "trailing content after JSON object"
                );
                return Ok(out);
            } else {
                anyhow::bail!("expected `,` or `}}` in JSON --set-file near `{rest}`");
            }
        }
    }
    let mut out = Vec::new();
    for (idx, raw) in trimmed.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (k, v) = line.split_once('=').with_context(|| {
            format!("line {}: expected NAME=VALUE in --set-file, got `{line}`", idx + 1)
        })?;
        out.push(validate_switch_kv(k, v)?);
    }
    Ok(out)
}

/// Encodes a sorted `BTreeMap<String, String>` as a single-line JSON object.
fn switches_json(s: &BTreeMap<String, String>) -> String {
    fn escape(text: &str, out: &mut String) {
        out.push('"');
        for c in text.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                c => out.push(c),
            }
        }
        out.push('"');
    }
    let mut out = String::from("{");
    for (i, (k, v)) in s.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        escape(k, &mut out);
        out.push(':');
        escape(v, &mut out);
    }
    out.push('}');
    out
}

/// Resolves `--set-file`, `--set`, and `--drop` into a validated copy of `Play`.
fn resolve_overrides(o: &Play) -> Result<Play> {
    let mut resolved = o.clone();
    let mut merged = Vec::new();
    for path in &o.set_file {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading --set-file {}", path.display()))?;
        for (k, v) in parse_set_file_text(&text)
            .with_context(|| format!("parsing --set-file {}", path.display()))?
        {
            merged.push(format!("{k}={v}"));
        }
    }
    for raw in &o.more {
        let (k, v) = raw
            .split_once('=')
            .with_context(|| format!("invalid --set `{raw}`: expected NAME=VALUE"))?;
        let (k, v) = validate_switch_kv(k, v)?;
        merged.push(format!("{k}={v}"));
    }
    let mut drops = Vec::new();
    for raw in &o.drops {
        drops.push(validate_drop_name(raw)?);
    }
    resolved.more = merged;
    resolved.drops = drops;
    resolved.set_file.clear();
    Ok(resolved)
}

/// Prints the resolved effective `VICTORY_*` switches as a single-line sorted
/// JSON object without launching the title or modifying logs/environment.
pub(crate) fn print_effective_switches(o: &Play) -> Result<()> {
    let resolved = resolve_overrides(o)?;
    let program = std::env::current_exe().context("this program's own path")?;
    let here = program.parent().map(Path::to_path_buf).unwrap_or_default();
    let menu = if resolved.ignore_saved_settings {
        Vec::new()
    } else {
        home()
            .ok()
            .and_then(|h| std::fs::read_to_string(h.join("victory-settings.txt")).ok())
            .map(|text| parse_menu(&text))
            .unwrap_or_default()
    };
    let streamline = streamline_dir(&here);
    let (s, _) = settings(&resolved, &menu, streamline.as_deref());
    println!("{}", switches_json(&s));
    Ok(())
}

/// Finds the title, puts the settings into the environment and names the
/// log file (`VICTORY_LOG_FILE`). Called first thing, before any thread of
/// ours is started and before logging is set up.
pub(crate) fn prepare(o: &Play) -> Result<Ready> {
    let resolved = resolve_overrides(o)?;
    let o = &resolved;
    let program = std::env::current_exe().context("this program's own path")?;
    let here = program.parent().map(Path::to_path_buf).unwrap_or_default();
    let exe = resolve_exe(o.exe.as_deref(), &here)?;
    anyhow::ensure!(exe.is_file(), "no {}", exe.display());
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
    // (Windows' own long form `\\?\C:\...` back to the plain one.)
    let exe = PathBuf::from(exe.to_string_lossy().trim_start_matches(r"\\?\").to_owned());

    check_shader_model()?;

    let home = home()?;
    std::fs::create_dir_all(&home).with_context(|| format!("creating {}", home.display()))?;
    let menu_file = home.join("victory-settings.txt");
    let menu = if o.ignore_saved_settings {
        Vec::new()
    } else {
        parse_menu(&std::fs::read_to_string(&menu_file).unwrap_or_default())
    };
    let picked = menu.iter().rev().find(|(k, _)| k == "VICTORY_MENU_DLSS").map(|(_, v)| v.as_str());
    if picked.unwrap_or(o.dlss.as_str()) != "off" && streamline_dir(&here).is_none() {
        offer_dlss(picked.is_some_and(|d| DLSS_MODES.contains(&d)));
    }
    let streamline = streamline_dir(&here);
    let (mut s, series_s) = settings(o, &menu, streamline.as_deref());
    use victory_hle::modules::lifecycle::{SHUTDOWN_DEADLINE_ENV, shutdown_deadline};
    s.remove(SHUTDOWN_DEADLINE_ENV);
    if let Some(deadline) = s.get("VICTORY_SHUTDOWN_SECONDS").and_then(|seconds| shutdown_deadline(seconds)) {
        s.insert(SHUTDOWN_DEADLINE_ENV.to_owned(), deadline.to_string());
    }
    for line in framegen_said(&s, streamline.as_deref()) {
        println!("{line}");
    }
    // FSR 3 made ready: AMD's files, asked for only where they would be used (FSR 3 chosen,
    // or a card without DLSS Frame Generation).
    if s.contains_key("VICTORY_FSR_FRAMEGEN") {
        let mut used = false;
        if fidelityfx_dir(&here).is_none() {
            let chosen = s.get("VICTORY_MENU_FG_TYPE").is_some_and(|t| t == "fsr");
            let card = victory_hle::streamline::adapter_name().unwrap_or_default();
            used = chosen || !victory_hle::streamline::dlss_framegen_card(&card);
            if used {
                offer_fsr(if chosen { "" } else { &card });
            }
        }
        match fidelityfx_dir(&here) {
            Some(dir) => drop(s.insert("VICTORY_FIDELITYFX_DIR".to_owned(), dir.to_string_lossy().into_owned())),
            // Where it would be used: which of the two is missing, and where (the layer's
            // notice names it too).
            None if used => {
                if let Some(line) = fsr_missing_said(&fidelityfx_dirs(&here)) {
                    println!("{line}");
                }
            }
            None => {}
        }
    }
    // MFG Unlocker (F1, MFG UNLOCKER): DLSS frame generation on RTX 20 and 30 cards. Said once a
    // start on such a card with DLSS on, where the choice was never made and no mod DLL is beside
    // us: the unlocker is not in this build.
    let mods = mod_dlls(&here);
    if s.contains_key("VICTORY_DLSS")
        && !menu.iter().any(|(k, _)| k == "VICTORY_MFG_UNLOCKER")
        && !s.contains_key("VICTORY_MFG_UNLOCKER")
        && mods.is_empty()
        && let Some(card) = victory_hle::streamline::adapter_name().filter(|c| older_rtx(c))
    {
        println!(
            "This card ({card}) runs DLSS, but NVIDIA's DLSS frame generation only on RTX 40 and later; the \
             unlocker for older cards is not in this build."
        );
    }
    if s.get("VICTORY_MFG_UNLOCKER").is_some_and(|v| v == "1")
        && let Some(dll) = mfg_dll()
    {
        s.insert("VICTORY_MFG_UNLOCKER_DLL".to_owned(), dll.to_string_lossy().into_owned());
    }
    // The first start of this victory.exe (no mark for its bytes yet): the game plays a little
    // and starts again by itself (crates\victory-gpu\src\host\menu.rs, `warmup`), since a new
    // exe's first run stays at about 14 fps. `--set VICTORY_WARMUP_RESTART=0`: not done.
    // Only with DLSS Frame Generation ready or on: its swap chain (Streamline's) is what held
    // a first run at 14 fps (#515, #574); without it a first run plays at full speed.
    if !s.contains_key("VICTORY_WARMUP_RESTART")
        && s.get("VICTORY_FRAMEGEN").is_some_and(|v| v == "1")
        && let Some(mark) = warmup_mark(&home, &program)
        && !mark.exists()
    {
        println!("First start of this version of VIctory-Pluh: the game restarts by itself {WARMUP_SECONDS} seconds after it");
        println!("loads into the game (press A at the title screen), once (a new version's first run otherwise stays at about 14 fps).");
        s.insert("VICTORY_WARMUP_RESTART".to_owned(), WARMUP_SECONDS.to_string());
        s.insert("VICTORY_WARMUP_MARK".to_owned(), mark.to_string_lossy().into_owned());
    }
    // Ensure VICTORY_GAME_DIR defaults to the resolved executable's folder when not explicitly set.
    if std::env::var_os("VICTORY_GAME_DIR").filter(|v| !v.is_empty()).is_none()
        && let Some(dir) = exe.parent()
        && !dir.as_os_str().is_empty()
    {
        s.insert("VICTORY_GAME_DIR".to_owned(), dir.to_string_lossy().into_owned());
    }
    // Where the menu saves, and how it starts the title again: with this start's options.
    s.insert("VICTORY_MENU_FILE".to_owned(), menu_file.to_string_lossy().into_owned());
    s.insert("VICTORY_MENU_PLAY".to_owned(), program.to_string_lossy().into_owned());
    s.insert("VICTORY_MENU_ARGS".to_owned(), restart_args(o, &exe));
    let log = log_file(&home.join("logs"))?;
    let console = if series_s { "series-s" } else { "series-x" };
    let line: Vec<String> = s.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mods_line = if mods.is_empty() {
        String::new()
    } else {
        println!("Beside this program, loaded in its place by Windows: {} (a mod, e.g. MFG Unlocker).", mods.join(", "));
        format!("# beside victory.exe (mods, loaded instead of Windows' own): {}\n", mods.join(" "))
    };
    let switches_echo = switches_json(&s);
    std::fs::write(
        &log,
        format!(
            "# console={console} build=release switches: {}\n# EFFECTIVE_SWITCHES_JSON={switches_echo}\n{mods_line}",
            line.join(" ")
        ),
    )
    .with_context(|| format!("writing {}", log.display()))?;
    println!("Log: {}", log.display());
    s.insert("VICTORY_LOG_FILE".to_owned(), log.to_string_lossy().into_owned());

    let leftover: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| k.starts_with("VICTORY_") && !KEPT.contains(&k.as_str()))
        .collect();
    // SAFETY: the first thing this process does: no other thread of ours runs yet.
    unsafe {
        for k in leftover {
            std::env::remove_var(k);
        }
        for (k, v) in &s {
            std::env::set_var(k, v);
        }
    }
    Ok(Ready { exe, series_s })
}

/// A PowerShell word holding `text` as it is.
fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

/// The arguments the warm-up and the F1 menu's restarts start the title
/// again with (`VICTORY_MENU_ARGS`, after `& '<victory.exe>'` in PowerShell):
/// this start's own options, so those given on the command line (`--series-s`,
/// `--dlss`, `--framegen`, `--set` ...) are kept. Values saved in the F1 menu
/// still apply unless the launch ignored them. A preload is not asked again.
fn restart_args(o: &Play, exe: &Path) -> String {
    let mut args = vec!["play".to_owned(), quoted(&exe.to_string_lossy())];
    if o.series_s {
        args.push("--series-s".to_owned());
    }
    args.extend(["--res".to_owned(), quoted(&o.res), "--dlss".to_owned(), quoted(&o.dlss)]);
    if let Some(x) = o.framegen {
        args.extend(["--framegen".to_owned(), x.to_string()]);
    }
    if o.framegen_ready && !o.no_framegen_ready {
        args.push("--framegen-ready".to_owned());
    }
    args.extend(["--fg-type".to_owned(), quoted(&o.fg_type), "--fps".to_owned(), o.fps.to_string()]);
    if o.rtx5080 {
        args.push("--rtx5080".to_owned());
    }
    if o.ignore_saved_settings {
        args.push("--ignore-saved-settings".to_owned());
    }
    for more in &o.more {
        args.extend(["--set".to_owned(), quoted(more)]);
    }
    for drop_name in &o.drops {
        args.extend(["--drop".to_owned(), quoted(drop_name)]);
    }
    args.join(" ")
}

/// After a start that went wrong in a window of its own (a double click):
/// the text stays until a key is pressed.
pub(crate) fn hold_window() {
    if std::io::stdin().is_terminal() {
        print!("Press Enter to close this window.");
        let _ = std::io::stdout().flush();
        let _ = std::io::stdin().read_line(&mut String::new());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> Play {
        Play {
            exe: None,
            series_s: false,
            res: "4k".to_owned(),
            dlss: "quality".to_owned(),
            framegen: None,
            framegen_ready: false,
            no_framegen_ready: false,
            fg_type: "auto".to_owned(),
            fps: 1000,
            rtx5080: false,
            ignore_saved_settings: false,
            more: Vec::new(),
            set_file: Vec::new(),
            drops: Vec::new(),
            print_effective_switches: false,
            preload: false,
        }
    }

    #[test]
    fn switch_validation_and_set_file_catch_harness_bugs() {
        // Double-prefixed and comma-smashed names are rejected.
        assert!(validate_switch_kv("VICTORY_VICTORY_JOIN_PARTS", "8").is_err());
        assert!(validate_switch_kv("VICTORY_A,VICTORY_B", "1").is_err());
        assert!(validate_switch_kv("VICTORY_DLSS_PRESET", "").is_err());
        assert!(validate_drop_name("VICTORY_A,VICTORY_B").is_err());
        assert!(validate_drop_name("VICTORY_VICTORY_X").is_err());

        // Valid JSON and KEY=VALUE set-files parse cleanly.
        let json_pairs = parse_set_file_text(
            r#"{"VICTORY_SPLIT_DISPATCH": "1", "VICTORY_FRAME_LOG_PICTURE": 1, "VICTORY_DLSS_PRESET": "K"}"#,
        )
        .unwrap();
        assert_eq!(json_pairs.len(), 3);
        assert_eq!(json_pairs[0], ("VICTORY_SPLIT_DISPATCH".into(), "1".into()));
        assert_eq!(json_pairs[2], ("VICTORY_DLSS_PRESET".into(), "K".into()));

        let kv_pairs = parse_set_file_text("# comment\nVICTORY_HIDDEN_WINDOW=1\nVICTORY_FPS=30\n").unwrap();
        assert_eq!(kv_pairs.len(), 2);

        // --drop removes a preset switch and switches_json round-trips cleanly.
        let mut o = options();
        o.drops.push("VICTORY_SPLIT_DISPATCH".to_owned());
        let (s, _) = settings(&o, &[], None);
        assert!(!s.contains_key("VICTORY_SPLIT_DISPATCH"));
        let encoded = switches_json(&s);
        let decoded = parse_set_file_text(&encoded).unwrap();
        assert_eq!(decoded.len(), s.len());
    }

    #[test]
    fn rtx5080_profile_requires_opt_in_and_individual_settings_can_override_it() {
        let mut o = options();
        let (base, _) = settings(&o, &[], None);
        assert!(!base.contains_key("VICTORY_WARM_SCRATCH"));
        o.rtx5080 = true;
        o.more.push("VICTORY_WARM_SCRATCH=0".to_owned());
        let (tuned, _) = settings(&o, &[], None);
        assert_eq!(tuned["VICTORY_WARM_SCRATCH"], "0");
        for &(key, _) in RTX5080_SETTINGS.iter().filter(|&&(key, _)| key != "VICTORY_WARM_SCRATCH") {
            assert_eq!(tuned[key], "1");
        }
        assert_eq!(tuned["VICTORY_WC_NO_BACK"], base["VICTORY_WC_NO_BACK"]);
    }

    #[test]
    fn a_restart_keeps_the_options_of_the_command_line() {
        use clap::Parser;
        #[derive(clap::Parser)]
        struct Line {
            #[command(flatten)]
            play: Play,
        }
        let exe = Path::new(r"D:\Titles\The Title's\title.exe");
        let first = [
            "x", "--series-s", "--dlss", "performance", "--framegen", "2", "--fg-type", "dlss", "--set", "VICTORY_MFG_UNLOCKER=1", "--set",
            "VICTORY_X=a b", "--preload", "--rtx5080", "--ignore-saved-settings",
        ];
        let o = Line::try_parse_from(first).unwrap().play;
        let args = restart_args(&o, exe);
        assert_eq!(
            args,
            r"play 'D:\Titles\The Title''s\title.exe' --series-s --res '4k' --dlss 'performance' --framegen 2 --fg-type 'dlss' --fps 1000 --rtx5080 --ignore-saved-settings --set 'VICTORY_MFG_UNLOCKER=1' --set 'VICTORY_X=a b'"
        );
        // Read back as PowerShell reads it: the same options again, and no preload.
        let mut words: Vec<String> = Vec::new();
        let (mut word, mut open, mut chars) = (String::new(), false, args.chars().peekable());
        while let Some(c) = chars.next() {
            match c {
                '\'' if open && chars.peek() == Some(&'\'') => {
                    word.push('\'');
                    chars.next();
                }
                '\'' => open = !open,
                ' ' if !open => words.push(std::mem::take(&mut word)),
                _ => word.push(c),
            }
        }
        words.push(word);
        assert_eq!(words[1], exe.to_string_lossy());
        let again = Line::try_parse_from(std::iter::once("x".to_owned()).chain(words.into_iter().skip(2))).unwrap().play;
        assert_eq!(restart_args(&again, exe), args);
        assert!(o.preload && !again.preload);
        let plain = Line::try_parse_from(["x"]).unwrap().play;
        assert_eq!(
            restart_args(&plain, exe),
            r"play 'D:\Titles\The Title''s\title.exe' --res '4k' --dlss 'quality' --fg-type 'auto' --fps 1000"
        );
    }

    /// `VICTORY_PAIRED_WATER=1` adds the 44 water programs to the paired list, once each and
    /// after the usual ones; without it the list is the launcher's.
    #[test]
    fn the_paired_water_list_joins_only_with_its_switch() {
        let usual = SETTINGS
            .iter()
            .find(|(k, _)| *k == "VICTORY_PAIRED_ONLY")
            .unwrap()
            .1;
        let (s, _) = settings(&options(), &[], None);
        assert_eq!(
            s.get("VICTORY_PAIRED_ONLY").map(String::as_str),
            Some(usual)
        );
        assert_eq!(PAIRED_WATER.split(',').count(), 44);
        let mut o = options();
        o.more = vec!["VICTORY_PAIRED_WATER=1".to_owned()];
        let (s, _) = settings(&o, &[], None);
        let only = s.get("VICTORY_PAIRED_ONLY").unwrap();
        assert!(only.starts_with(usual));
        let hashes: Vec<&str> = only.split(',').collect();
        assert_eq!(hashes.len(), usual.split(',').count() + 44);
        for h in PAIRED_WATER.split(',') {
            assert_eq!(hashes.iter().filter(|x| **x == h).count(), 1, "{h}");
        }
        // Already named: not named twice; and alone, the water list.
        let mut s = BTreeMap::from([
            ("VICTORY_PAIRED_WATER".to_owned(), "1".to_owned()),
            (
                "VICTORY_PAIRED_ONLY".to_owned(),
                "1AA247ED3653B616".to_owned(),
            ),
        ]);
        with_paired_water(&mut s);
        assert_eq!(s["VICTORY_PAIRED_ONLY"].split(',').count(), 44);
        let mut s = BTreeMap::from([("VICTORY_PAIRED_WATER".to_owned(), "1".to_owned())]);
        with_paired_water(&mut s);
        assert_eq!(s["VICTORY_PAIRED_ONLY"], PAIRED_WATER);
        let mut s = BTreeMap::from([("VICTORY_PAIRED_WATER".to_owned(), "0".to_owned())]);
        with_paired_water(&mut s);
        assert!(!s.contains_key("VICTORY_PAIRED_ONLY"));
    }

    #[test]
    fn a_plain_start_is_the_launchers() {
        let dir = Path::new(r"C:\nvidia");
        let (s, series_s) = settings(&options(), &[], Some(dir));
        assert!(!series_s);
        for (k, v) in SETTINGS {
            assert_eq!(s.get(*k).map(String::as_str), Some(*v), "{k}");
        }
        let get = |k: &str| s.get(k).map(String::as_str);
        // VICTORY_CARD_AWAKE is intentionally omitted from defaults, and output patching switches are not emitted.
        assert_eq!(get("VICTORY_CARD_AWAKE"), None);
        // The executable patches (run.rs, `upscaler_patch`) are asked for only with `--set`.
        assert_eq!((get("VICTORY_OUTPUT_PATCH"), get("VICTORY_SERIESX_DLSS")), (None, None));
        // Shader-keying NaN switches stay unset by default so warmed shader caches remain valid.
        assert_eq!(get("VICTORY_NAN_GUARD"), None);
        assert_eq!(get("VICTORY_NAN_METER"), None);
        assert_eq!(get("VICTORY_WC_NO_BACK"), Some("0"));
        assert_eq!(get("VICTORY_HELPER_PRIORITY"), Some("0"));
        assert_eq!(get("VICTORY_VRAM_BUDGET_MB"), Some("0"));
        assert_eq!(get("VICTORY_SPARES_BY_HEADROOM"), Some("1"));
        assert_eq!(get("VICTORY_LEVELS_ON_DEMAND"), Some("1"));
        assert_eq!(get("VICTORY_GPU_RESIDENT"), Some("1"));
        assert_eq!(get("VICTORY_SPLIT_DISPATCH"), Some("1"));
        assert_eq!(get("VICTORY_ASYNC_PSO_SAVE"), Some("1"));
        assert_eq!(get("VICTORY_AMBIENT_CAMERA"), Some("title"));
        assert_eq!(get("VICTORY_AMBIENT_NORMALS"), Some("title"));
        assert!(get("VICTORY_PAIRED_ONLY").is_some_and(|v| v.contains("0a5ecfee6b79e13b")));
        assert_eq!(get("VICTORY_TEXTURE_CATCHUP"), Some("1"));
        assert_eq!(get("VICTORY_CUT_TABLES"), Some("1"));
        assert_eq!(get("VICTORY_TEXTURE_RETRY"), Some("1"));
        assert_eq!(get("VICTORY_SWEEP_WRAP"), Some("1"));
        assert_eq!(get("VICTORY_LIST_ALIAS_EXACT"), Some("1"));
        assert_eq!(get("VICTORY_NATIVE_1440P"), None);
        assert_eq!(get("VICTORY_RENDER_1080P"), None);
        assert_eq!(get("VICTORY_OUTPUT_1080P"), None);
        assert_eq!((get("VICTORY_DLSS"), get("VICTORY_DLSS_MODE")), (Some("1"), Some("quality")));
        assert_eq!(get("VICTORY_STREAMLINE_DIR"), Some(r"C:\nvidia"));
        // frame generation off and not made ready: no swap chain of Streamline's, no memory held back
        assert!(!s.contains_key("VICTORY_FRAMEGEN") && !s.contains_key("VICTORY_FRAMEGEN_X"));
        assert!(!s.contains_key("VICTORY_FSR_FRAMEGEN") && !s.contains_key("VICTORY_TEXTURE_ROOM_PERCENT"));
        // ready, off, with a little memory held back for it, when asked
        let mut o = options();
        o.framegen_ready = true;
        let (s, _) = settings(&o, &[], Some(dir));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_FRAMEGEN"), get("VICTORY_FRAMEGEN_X")), (Some("1"), Some("0")));
        assert_eq!(get("VICTORY_TEXTURE_ROOM_PERCENT"), Some("86"));
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("1000"));
        assert_eq!((get("VICTORY_MENU_DLSS"), get("VICTORY_MENU_FRAMEGEN")), (Some("quality"), Some("0")));
        assert_eq!((get("VICTORY_MENU_CONSOLE"), get("VICTORY_MENU_FPS")), (Some("series-x"), Some("1000")));
    }

    #[test]
    fn without_nvidias_files_there_is_no_dlss() {
        let (s, _) = settings(&options(), &[], None);
        let get = |k: &str| s.get(k).map(String::as_str);
        assert!(!s.contains_key("VICTORY_DLSS") && !s.contains_key("VICTORY_FRAMEGEN"));
        assert_eq!(get("VICTORY_MENU_DLSS"), Some("off"));
        // nor FSR 3 frame generation, off and not made ready
        assert!(!s.contains_key("VICTORY_FSR_FRAMEGEN") && !s.contains_key("VICTORY_FRAMEGEN_X"));
        assert!(!s.contains_key("VICTORY_TEXTURE_ROOM_PERCENT"));
        assert_eq!(get("VICTORY_MENU_FG_TYPE"), Some("auto"));
        // nor when asked: made ready without DLSS, the title's own FidelityFX check stopped the
        // game (#331, #459)
        let mut o = options();
        o.framegen_ready = true;
        let (s, _) = settings(&o, &[], None);
        assert!(!s.contains_key("VICTORY_FSR_FRAMEGEN") && !s.contains_key("VICTORY_FRAMEGEN_X"));
    }

    /// Frame generation saved on, and DLSS off (or no NVIDIA folder): it was dropped
    /// with no word anywhere, F1 showed Off and asked for a restart that changed nothing. Now
    /// the reason goes to the layer (its notice, F1's row) and is said here.
    #[test]
    fn frame_generation_left_off_says_why() {
        use victory_hle::streamline::FgOff;
        let dir = Path::new(r"C:\nvidia");
        let mut o = options();
        o.framegen = Some(2);
        let (s, _) = settings(&o, &parse_menu("VICTORY_MENU_DLSS=off\r\n"), Some(dir));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_FRAMEGEN"), get("VICTORY_FSR_FRAMEGEN")), (None, None));
        assert_eq!(get(FgOff::SWITCH), Some("dlss-off"));
        assert_eq!(FgOff::from_switch(&s[FgOff::SWITCH]).map(FgOff::words).as_deref(), Some("OFF: DLSS IS OFF"));
        let said = framegen_said(&s, Some(dir)).join("\n");
        assert!(said.contains("OFF: DLSS IS OFF"), "{said}");
        // Saved in F1, no folder of NVIDIA's: the file it looked for.
        let (s, _) = settings(&options(), &parse_menu("VICTORY_MENU_FRAMEGEN=3\r\n"), None);
        assert_eq!(s.get(FgOff::SWITCH).map(String::as_str), Some("nvidia-files:sl.interposer.dll"));
        let said = framegen_said(&s, None).join("\n");
        assert!(said.contains("OFF: NVIDIA FILES NOT FOUND (sl.interposer.dll)"), "{said}");
        // Made ready but off, the same.
        let mut o = options();
        o.framegen_ready = true;
        let (s, _) = settings(&o, &parse_menu("VICTORY_MENU_DLSS=off\r\n"), Some(dir));
        assert_eq!(s.get(FgOff::SWITCH).map(String::as_str), Some("dlss-off"));
        // Not asked for: nothing passed, nothing said.
        let (s, _) = settings(&options(), &parse_menu("VICTORY_MENU_DLSS=off\r\n"), Some(dir));
        assert!(!s.contains_key(FgOff::SWITCH) && framegen_said(&s, Some(dir)).is_empty());
        // Asked and on: nothing left off.
        let mut o = options();
        o.framegen = Some(2);
        let (s, _) = settings(&o, &[], Some(dir));
        assert!(!s.contains_key(FgOff::SWITCH));
    }

    /// A folder of their own under the system's temporary one, with `files` in it (empty).
    struct Folder(PathBuf);

    impl Folder {
        fn with(name: &str, files: &[&str]) -> Folder {
            let dir = std::env::temp_dir().join(format!("victory-play-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            for file in files {
                std::fs::write(dir.join(file), b"").unwrap();
            }
            Folder(dir)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The launcher checked only `sl.interposer.dll`: a folder without NVIDIA's frame generation
    /// DLL started with nothing said, and Streamline refused it in the log alone. Every file
    /// frame generation loads is checked, and the one missing named.
    #[test]
    fn a_missing_frame_generation_file_is_named() {
        use victory_hle::streamline::DLSS_G_FILES;
        let all_but = |gone: &str| DLSS_G_FILES.iter().copied().filter(|f| *f != gone).collect::<Vec<_>>();
        let nvidia = Folder::with("nvidia", &all_but("nvngx_dlssg.dll"));
        assert!(has_streamline(&nvidia.0));
        let mut o = options();
        o.framegen = Some(2);
        let (s, _) = settings(&o, &[], Some(&nvidia.0));
        // Still asked: the layer tries, and its notice names the file too.
        assert_eq!(s.get("VICTORY_FRAMEGEN").map(String::as_str), Some("1"));
        let said = framegen_said(&s, Some(&nvidia.0)).join("\n");
        assert!(said.contains("nvngx_dlssg.dll") && !said.contains("sl.dlss_g.dll"), "{said}");
        // All there: nothing to say.
        let full = Folder::with("nvidia-full", &DLSS_G_FILES);
        assert!(framegen_said(&s, Some(&full.0)).is_empty());
        // AMD's two: the one missing where the other is.
        let amd = Folder::with("amd", &[FSR_FILES[0]]);
        let said = fsr_missing_said(std::slice::from_ref(&amd.0)).unwrap_or_default();
        assert!(said.contains(FSR_FILES[1]) && said.contains(&amd.0.display().to_string()), "{said}");
        let none = Folder::with("amd-none", &[]);
        let said = fsr_missing_said(std::slice::from_ref(&none.0)).unwrap_or_default();
        assert!(said.contains(FSR_FILES[0]) && said.contains(FSR_FILES[1]), "{said}");
        let both = Folder::with("amd-both", &FSR_FILES);
        assert_eq!(fsr_missing_said(&[none.0.clone(), both.0.clone()]), None);
    }

    #[test]
    fn fsr_chosen_leaves_dlss_frame_generation_unasked() {
        let mut o = options();
        o.framegen = Some(3);
        let menu = parse_menu("VICTORY_MENU_FG_TYPE=fsr\r\n");
        let (s, _) = settings(&o, &menu, Some(Path::new("x")));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_DLSS"), get("VICTORY_FRAMEGEN")), (Some("1"), None));
        assert_eq!((get("VICTORY_FSR_FRAMEGEN"), get("VICTORY_FRAMEGEN_X")), (Some("1"), Some("3")));
        assert_eq!((get("VICTORY_MENU_FG_TYPE"), get("VICTORY_MENU_FRAMEGEN")), (Some("fsr"), Some("3")));
        // dlss: no FSR 3
        o.fg_type = "dlss".to_owned();
        let (s, _) = settings(&o, &[], Some(Path::new("x")));
        assert_eq!((s.get("VICTORY_FRAMEGEN").map(String::as_str), s.get("VICTORY_FSR_FRAMEGEN")), (Some("1"), None));
    }

    #[test]
    fn what_the_menu_saved_goes_over_the_options() {
        let menu = parse_menu(
            "# Saved by the F1 menu\r\nVICTORY_MENU_FRAMEGEN=6\r\nVICTORY_MENU_CONSOLE=series-s\r\n\
             VICTORY_MENU_DLSS=performance\r\nVICTORY_MENU_FPS=60\r\nVICTORY_BVH_BUILDER=\r\n\
             VICTORY_AMBIENT=0.5\r\nVICTORY_EARLY_DEPTH=\r\nnot a setting=1\r\n",
        );
        let (s, series_s) = settings(&options(), &menu, Some(Path::new("x")));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert!(series_s);
        // the Series S profile has no picture size of its own
        assert_eq!(get("VICTORY_NATIVE_1440P"), None);
        assert_eq!((get("VICTORY_DLSS_MODE"), get("VICTORY_FRAMEGEN_X")), (Some("performance"), Some("6")));
        assert_eq!(get("VICTORY_TEXTURE_ROOM_PERCENT"), Some("80"));
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("16667"));
        // a switch with a value is set, an empty one unset; the menu's own choices are not switches
        assert_eq!((get("VICTORY_AMBIENT"), get("VICTORY_EARLY_DEPTH")), (Some("0.5"), None));
        assert_eq!(get("VICTORY_BVH_BUILDER"), None);
        assert_eq!(get("VICTORY_MENU_FRAMEGEN"), Some("6"));
    }

    #[test]
    fn the_series_s_picture_sets_the_scene() {
        let get = |s: &BTreeMap<String, String>, k: &str| s.get(k).cloned();
        let s_menu = |more: &str| parse_menu(&format!("VICTORY_MENU_CONSOLE=series-s\r\n{more}"));
        // not saved yet: the DLSS mode's size, and the mode as it was
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=balanced\r\n"), Some(Path::new("x")));
        assert_eq!(get(&s, "VICTORY_MENU_S_RES").as_deref(), Some("626"));
        assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("balanced"));
        // 540 with DLSS: its performance mode, whatever the DLSS line held
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=quality\r\nVICTORY_MENU_S_RES=540\r\n"), Some(Path::new("x")));
        assert_eq!(get(&s, "VICTORY_DLSS_MODE").as_deref(), Some("performance"));
        assert_eq!(get(&s, "VICTORY_MENU_DLSS").as_deref(), Some("performance"));
        assert_eq!(get(&s, "VICTORY_FSR_PATH"), None);
        // DLAA is 1080
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=dlaa\r\n"), Some(Path::new("x")));
        assert_eq!((get(&s, "VICTORY_DLSS_MODE").as_deref(), get(&s, "VICTORY_MENU_S_RES").as_deref()), (Some("dlaa"), Some("1080")));
        // without DLSS (off, or no NVIDIA files): the game's 720, never the title's FidelityFX path
        for (more, dir) in [("VICTORY_MENU_DLSS=off\r\nVICTORY_MENU_S_RES=540\r\n", Some(Path::new("x"))), ("VICTORY_MENU_S_RES=540\r\n", None)] {
            let (s, _) = settings(&options(), &s_menu(more), dir);
            assert_eq!((get(&s, "VICTORY_DLSS"), get(&s, "VICTORY_FSR_PATH"), get(&s, "VICTORY_DLSS_MODE")), (None, None, None));
            assert_eq!(get(&s, "VICTORY_MENU_S_RES").as_deref(), Some("720"));
        }
        // 720 without DLSS: the game as it is
        let (s, _) = settings(&options(), &s_menu("VICTORY_MENU_DLSS=off\r\nVICTORY_MENU_S_RES=720\r\n"), None);
        assert_eq!((get(&s, "VICTORY_FSR_PATH"), get(&s, "VICTORY_DLSS_MODE")), (None, None));
        // Series X: the Series S size changes nothing
        let (s, series_s) = settings(&options(), &parse_menu("VICTORY_MENU_S_RES=540\r\n"), Some(Path::new("x")));
        assert!(!series_s);
        assert_eq!((get(&s, "VICTORY_DLSS_MODE").as_deref(), get(&s, "VICTORY_FSR_PATH")), (Some("quality"), None));
    }

    #[test]
    fn options_and_set_are_applied() {
        let mut o = options();
        (o.res, o.dlss, o.framegen, o.fps) = ("4k".to_owned(), "off".to_owned(), Some(4), 30);
        o.more = vec!["VICTORY_AMBIENT=0".to_owned(), "VICTORY_NEW = 2".to_owned()];
        let (s, _) = settings(&o, &[], Some(Path::new("x")));
        let get = |k: &str| s.get(k).map(String::as_str);
        assert_eq!((get("VICTORY_RENDER_1080P"), get("VICTORY_NATIVE_1440P")), (None, None));
        // no DLSS, so no frame generation either
        assert_eq!((get("VICTORY_DLSS"), get("VICTORY_FRAMEGEN")), (None, None));
        assert_eq!(get("VICTORY_FRAME_INTERVAL_US"), Some("33333"));
        assert_eq!((get("VICTORY_AMBIENT"), get("VICTORY_NEW")), (Some("0"), Some("2")));
    }

    /// Stock 4k output sets no binary-patch resolution switches, and retired saved
    /// resolutions (1080, 1440, 1080to1440) fall back cleanly to 4k.
    #[test]
    fn each_resolution_sets_its_switch() {
        const SWITCHES: [&str; 3] = ["VICTORY_OUTPUT_1080P", "VICTORY_NATIVE_1440P", "VICTORY_RENDER_1080P"];
        let on = |s: &BTreeMap<String, String>| SWITCHES.iter().filter(|k| s.get(**k).is_some_and(|v| v == "1")).copied().collect::<Vec<_>>();
        assert_eq!(RESOLUTIONS, ["4k"]);
        let (s, _) = settings(&options(), &[], Some(Path::new("x")));
        assert!(on(&s).is_empty());
        assert_eq!(s.get("VICTORY_MENU_RES").map(String::as_str), Some("4k"));
        for retired in RETIRED_RESOLUTIONS {
            assert!(!RESOLUTIONS.contains(&retired));
            let saved = parse_menu(&format!("VICTORY_MENU_RES={retired}\n"));
            let (s, _) = settings(&options(), &saved, Some(Path::new("x")));
            assert!(on(&s).is_empty(), "retired {retired}");
            assert_eq!(s.get("VICTORY_MENU_RES").map(String::as_str), Some("4k"), "retired {retired}");
        }
    }

    /// AMD's files are offered only to cards without DLSS Frame Generation (or FSR 3 chosen).
    #[test]
    fn cards_with_dlss_frame_generation() {
        use victory_hle::streamline::dlss_framegen_card as fg;
        assert!(fg("NVIDIA GeForce RTX 5070") && fg("NVIDIA GeForce RTX 4070 SUPER") && fg("NVIDIA GeForce RTX 5090 Laptop GPU"));
        assert!(!fg("NVIDIA GeForce RTX 3080 Ti") && !fg("NVIDIA GeForce RTX 2060") && !fg("NVIDIA GeForce GTX 1080"));
        assert!(!fg("AMD Radeon RX 7900 XTX") && !fg("Intel(R) Arc(TM) A770 Graphics") && !fg(""));
        // Workstation cards (#312): Ada and Blackwell have it, Turing and Ampere not.
        assert!(fg("NVIDIA RTX PRO 4000 Blackwell SFF Edition") && fg("NVIDIA RTX 2000 Ada Generation") && fg("NVIDIA RTX 6000 Ada Generation"));
        assert!(!fg("Quadro RTX 5000") && !fg("NVIDIA Quadro RTX 4000") && !fg("NVIDIA RTX A4500") && !fg("NVIDIA RTX A2000 12GB"));
    }

    /// MFG Unlocker is offered only to RTX 20 and 30 cards.
    #[test]
    fn cards_offered_mfg_unlocker() {
        assert!(older_rtx("NVIDIA GeForce RTX 3080 Ti") && older_rtx("NVIDIA GeForce RTX 2060 SUPER") && older_rtx("NVIDIA GeForce RTX 3050 Laptop GPU"));
        assert!(!older_rtx("NVIDIA GeForce RTX 5070") && !older_rtx("NVIDIA GeForce RTX 4090") && !older_rtx("NVIDIA GeForce GTX 1080"));
        assert!(!older_rtx("NVIDIA RTX A2000") && !older_rtx("AMD Radeon RX 7900 XTX") && !older_rtx(""));
    }

    /// The title is found by the name its manifest gives its executable.
    #[test]
    fn the_manifest_names_the_title() {
        let manifest = "<?xml version=\"1.0\"?>\r\n<Game configVersion=\"1\">\r\n  <ExecutableList>\r\n    \
                        <Executable Name=\"title.exe\" Id=\"Game\" OverrideDisplayName=\"other.exe\"/>\r\n    \
                        <Executable Name=\"second.exe\" Id=\"Tool\"/>\r\n  </ExecutableList>\r\n</Game>\r\n";
        assert_eq!(executable_named(manifest), Some("title.exe"));
        assert_eq!(executable_named("<Executable\tName=\"tab.exe\"/>"), Some("tab.exe"));
        // Only the attribute called Name, and only a plain file name.
        assert_eq!(executable_named("<Executable OverrideDisplayName=\"x.exe\"/>"), None);
        assert_eq!(executable_named("<Executable Name=\"..\\up.exe\"/>"), None);
        assert_eq!(executable_named("<Executable Name=\"\"/>"), None);
        assert_eq!(executable_named("<ExecutableList></ExecutableList>"), None);
    }

    /// Settings read again after `prepare` clears the others survive it.
    #[test]
    fn paths_and_the_named_card_are_kept() {
        for k in ["VICTORY_HOME", "VICTORY_ADAPTER", "VICTORY_CACHE_DIR", "VICTORY_DATA_DIR"] {
            assert!(KEPT.contains(&k), "{k}");
        }
    }

    #[test]
    fn stamps_are_dates() {
        assert_eq!(stamp(0), "19700101-000000");
        assert_eq!(stamp(1_795_753_200), "20261127-042000");
        assert_eq!(stamp(951_782_400), "20000229-000000");
    }

    #[test]
    fn resolve_exe_accepts_game_folder_or_executable() {
        let base = std::env::temp_dir().join(format!("victory-play-resolve-{}", std::process::id()));
        let manifest_dir = base.join("with-manifest");
        let fallback_dir = base.join("with-fallback");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&manifest_dir).unwrap();
        std::fs::create_dir_all(&fallback_dir).unwrap();

        let manifest_exe = manifest_dir.join("custom_title.exe");
        std::fs::write(&manifest_exe, b"MZ").unwrap();
        std::fs::write(
            manifest_dir.join("MicrosoftGame.config"),
            "<Game><ExecutableList><Executable Name=\"custom_title.exe\"/></ExecutableList></Game>",
        )
        .unwrap();
        assert_eq!(resolve_exe(Some(&manifest_dir), Path::new(".")).unwrap(), manifest_exe);
        assert_eq!(resolve_exe(Some(&manifest_exe), Path::new(".")).unwrap(), manifest_exe);

        let fallback_exe = fallback_dir.join("game_scarlett_master.exe");
        std::fs::write(&fallback_exe, b"MZ").unwrap();
        assert_eq!(resolve_exe(Some(&fallback_dir), Path::new(".")).unwrap(), fallback_exe);

        let _ = std::fs::remove_dir_all(&base);
    }
}
