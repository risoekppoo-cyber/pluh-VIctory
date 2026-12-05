use std::path::Path;

use anyhow::{Context, Result};

use crate::{Console, Unimplemented};

#[cfg(windows)]
#[path = "upscaler_patch.rs"]
mod upscaler_patch;

/// Refuses a writable folder of ours (`what`) inside the title's folder.
#[cfg(any(windows, test))]
fn ensure_outside_title(dir: &Path, title_dir: &Path, what: &str) -> Result<()> {
    let key = |p: &Path| {
        let p = if p.as_os_str().is_empty() {
            Path::new(".")
        } else {
            p
        };
        let raw = p.to_string_lossy();
        let stripped = if let Some(unc) = raw.strip_prefix(r"\\?\UNC\") {
            format!(r"\\{unc}")
        } else {
            raw.strip_prefix(r"\\?\").unwrap_or(&raw).to_owned()
        };
        let normalized = stripped.replace('/', "\\");
        let mut s = std::path::absolute(Path::new(&normalized))
            .map(|abs| abs.to_string_lossy().into_owned())
            .unwrap_or(normalized)
            .replace('/', "\\")
            .to_lowercase();
        while s.len() > 3 && s.ends_with('\\') {
            s.pop();
        }
        s
    };
    let (dir_key, title_key) = (key(dir), key(title_dir));
    if dir_key == title_key
        || dir_key
            .strip_prefix(title_key.as_str())
            .is_some_and(|rest| rest.starts_with('\\') || title_key.ends_with('\\'))
    {
        anyhow::bail!(
            "{what} {} is inside the game folder {}; keep it outside so the game files stay untouched",
            dir.display(),
            title_dir.display()
        );
    }
    Ok(())
}

#[cfg(any(windows, test))]
const SKIP_CPU_CHECK_ENV: &str = "VICTORY_SKIP_CPU_CHECK";

#[cfg(any(windows, test))]
fn skip_cpu_check(value: Option<&str>) -> bool {
    value == Some("1")
}

#[cfg(any(windows, test))]
fn check_cpu_features_with(has_avx2: bool, skip_env: Option<&str>) -> Result<()> {
    if has_avx2 || skip_cpu_check(skip_env) {
        return Ok(());
    }
    anyhow::bail!(
        "this CPU does not support AVX2, which Xbox Series titles require; \
         set {SKIP_CPU_CHECK_ENV}=1 to bypass this check (for example under CPU emulation such as Intel SDE)"
    );
}

/// Pre-flight check before executing title code: Xbox Series binaries are
/// compiled for Zen 2 and require AVX2.
#[cfg(windows)]
fn check_cpu_features() -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = true;
    let skip = std::env::var(SKIP_CPU_CHECK_ENV).ok();
    check_cpu_features_with(has_avx2, skip.as_deref())
}

/// The executable a run was pointed at: the file itself, or, given a folder, the one
/// executable in it (of several, the one whose name begins with `game`).
#[cfg(windows)]
fn title_executable(given: &Path) -> Result<std::path::PathBuf> {
    if !given.is_dir() {
        anyhow::ensure!(
            given.exists(),
            "{} does not exist: give the title's executable, or the folder it is in",
            given.display()
        );
        return Ok(given.to_path_buf());
    }
    let mut exes: Vec<std::path::PathBuf> = std::fs::read_dir(given)
        .with_context(|| format!("listing {}", given.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe")))
        .collect();
    exes.sort();
    let game = |p: &std::path::PathBuf| {
        p.file_name()
            .is_some_and(|n| n.to_string_lossy().to_ascii_lowercase().starts_with("game"))
    };
    if exes.len() > 1 && exes.iter().filter(|p| game(p)).count() == 1 {
        exes.retain(game);
    }
    match exes.as_slice() {
        [one] => Ok(one.clone()),
        [] => anyhow::bail!(
            "{} is a folder with no executable in it: give the title's executable, or the folder it is in",
            given.display()
        ),
        _ => anyhow::bail!(
            "{} is a folder with {} executables in it: give the title's own",
            given.display(),
            exes.len()
        ),
    }
}

#[cfg(windows)]
pub fn run(
    exe: &Path,
    unimplemented: Unimplemented,
    strict: bool,
    execute: bool,
    console: Console,
) -> Result<()> {
    use std::sync::Arc;
    use victory_hle::{HleResolver, HostPolicy};
    use victory_loader::{BindReport, UnimplementedPolicy, WithTitleDlls};

    if execute {
        check_cpu_features()?;
    }
    // A title that relaunched itself: the old process must be gone first.
    victory_hle::modules::lifecycle::wait_for_previous();
    if execute {
        // Before the host's own memory (the image read below, the GPU
        // device, the caches) takes the space the title's 32-bit memory needs.
        victory_hle::modules::xmem::low_guards::install();
    }
    let cfg = victory_core::Config::load()?;
    // DLSS and frame generation (`VICTORY_DLSS`, `VICTORY_FRAMEGEN`): Streamline
    // is loaded before anything of the title or the host GPU, and fails soft.
    let mut asked = victory_hle::streamline::Asked::from_env().map_err(anyhow::Error::msg)?;
    asked.series_s = matches!(console, Console::SeriesS);
    let available = victory_hle::streamline::init(&asked);
    // `VICTORY_FSR_PATH=1`: the title's FidelityFX path at VICTORY_DLSS_MODE's
    // scale with its own FidelityFX upscaling (no Streamline).
    let fsr_path = std::env::var_os("VICTORY_FSR_PATH").is_some_and(|v| v == "1");
    let upscaler = (available.dlss || available.framegen || available.fsr_framegen || fsr_path)
        .then_some(asked.mode);
    // What this card does for frame generation (also on the picture for the first seconds).
    for (i, line) in victory_hle::streamline::notice_at_start().iter().enumerate() {
        println!("{}{line}", if i == 0 { "frame gen      " } else { "               " });
    }
    if fsr_path && !asked.any() {
        println!(
            "upscaling      the title's own FidelityFX at the {} scale (VICTORY_FSR_PATH=1)",
            asked.mode.name()
        );
    }
    if asked.any() {
        println!(
            "upscaling      DLSS {}, frame generation {}{}",
            if available.dlss {
                "on"
            } else if asked.dlss {
                "asked, not available"
            } else {
                "off"
            },
            // (Loaded and kept off, by the line of submissions for one: not "on".)
            match (available.framegen, victory_hle::streamline::off_at_start()) {
                (true, None) => "on".to_owned(),
                (true, Some(why)) => format!("loaded, {}", why.words().to_ascii_lowercase()),
                (false, _) if asked.framegen => "asked, not available".to_owned(),
                (false, _) => "off".to_owned(),
            },
            upscaler
                .map(|m| format!(", scene at the {} scale ({})", m.name(), m.scale()))
                .unwrap_or_default()
        );
    }
    // A folder in place of the executable: the title's executable in it (reading a folder
    // as a file fails with "Access is denied", which says nothing of the mistake).
    let found = title_executable(exe)?;
    let exe = found.as_path();
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let mut prepared = victory_loader::prepare(&original)?;
    let hash = prepared.original_hash.to_hex();
    match victory_game::identify(&hash) {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    // The game folder is the user's own copy: nothing of ours goes in it.
    let title_dir = exe.parent().unwrap_or(Path::new("."));
    ensure_outside_title(&cfg.cache_dir, title_dir, "cache_dir")?;
    ensure_outside_title(&cfg.data_dir, title_dir, "data_dir")?;
    // Executable output-size and Series X upscaler-path patching (`upscaler_patch`), each off
    // unless asked for, read once here before anything else runs. Both patch the prepared copy
    // in memory only (which `load` below writes to the cache, as every run does); the game's own
    // files are never written. From fxceless/victory-fork 5dbf5ce (after DexNom's fork):
    // - `VICTORY_OUTPUT_PATCH=1`: `VICTORY_NATIVE_1440P=1` (or `VICTORY_RENDER_1080P=1`, a
    //   1920x1080 scene) makes a 2560x1440 Series X output. Off: those are unset, as before.
    // - `VICTORY_SERIESX_DLSS=1`: with DLSS (or frame generation) on, the Series X title renders
    //   through its FidelityFX path at VICTORY_DLSS_MODE's scale, which DLSS takes over
    //   (quality at the stock 4K output: a 2560x1440 scene, DLSS to 3840x2160).
    let one = |var: &str| std::env::var(var).as_deref() == Ok("1");
    let series_x = matches!(console, Console::SeriesX);
    let render_1080p = one("VICTORY_RENDER_1080P");
    let native_1440p =
        one("VICTORY_OUTPUT_PATCH") && series_x && (render_1080p || one("VICTORY_NATIVE_1440P"));
    let patched_upscaler = upscaler.filter(|_| series_x && one("VICTORY_SERIESX_DLSS"));
    // Output switches asked for and not patched in.
    let unpatched: &[&str] = if native_1440p {
        &["VICTORY_OUTPUT_1080P"]
    } else {
        &["VICTORY_NATIVE_1440P", "VICTORY_RENDER_1080P", "VICTORY_OUTPUT_1080P"]
    };
    if unpatched.iter().any(|var| one(var)) {
        println!(
            "display        executable output-size patching is omitted in this build; running the unpatched output"
        );
        // SAFETY: no title or GPU worker threads are running yet; unset so GPU/menu stay accurate.
        unsafe {
            for var in unpatched {
                std::env::remove_var(var);
            }
        }
    }
    let mut images = "images".to_owned();
    let mut output = [3840, 2160];
    if native_1440p {
        if patched_upscaler.is_some() && render_1080p {
            println!("display        VICTORY_RENDER_1080P is left out: VICTORY_DLSS_MODE sets the scene's size");
        }
        let render_1080p = render_1080p && patched_upscaler.is_none();
        match upscaler_patch::prepare_1440p(&mut prepared, render_1080p) {
            Ok((w, h)) => {
                output = [upscaler_patch::WIDTH, upscaler_patch::HEIGHT];
                // SAFETY: nothing else runs yet; the title's display mode list, the F1 menu
                // and the frontend viewport fix read these later.
                unsafe {
                    std::env::set_var("VICTORY_DISPLAY_MODE", format!("{}x{}", output[0], output[1]));
                    std::env::set_var("VICTORY_NATIVE_1440P", "1");
                }
                println!("display        {}x{} SDR, scene {w}x{h} (VICTORY_OUTPUT_PATCH=1)", output[0], output[1]);
                images = (if render_1080p { "images/1080p-to-1440p-sdr" } else { "images/native-1440p-sdr" }).to_owned();
            }
            Err(e) => {
                println!("display        the 1440p output was not patched in: {e:#}; running the unpatched output");
                // SAFETY: as above.
                unsafe {
                    std::env::remove_var("VICTORY_NATIVE_1440P");
                    std::env::remove_var("VICTORY_RENDER_1080P");
                }
            }
        }
    }
    if let Some(mode) = patched_upscaler {
        match upscaler_patch::prepare_upscaler(&mut prepared, mode) {
            Ok(()) => {
                let [rw, rh] = mode.render_size(output);
                println!(
                    "upscaling      Series X: scene {rw}x{rh} through the title's FidelityFX path to {}x{} ({}, VICTORY_SERIESX_DLSS=1)",
                    output[0],
                    output[1],
                    mode.name()
                );
                images = format!("{images}/upscaler-{}", mode.name());
            }
            Err(e) => {
                println!("upscaling      the title's FidelityFX path was not patched in: {e:#}");
                victory_hle::streamline::upscaler_not_patched();
            }
        }
    } else if upscaler.is_some() && !matches!(console, Console::SeriesS) {
        println!(
            "upscaling      Series X executable upscaler patching is omitted in this build; use --console series-s for native FidelityFX interposition"
        );
        victory_hle::streamline::upscaler_not_patched();
    }
    let images = cfg.cache_subdir(&images)?;
    victory_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
    let image = victory_loader::load(&prepared, &images)?;
    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: run 65's memory map).
    let image_name = prepared.file_name();
    drop(prepared);
    drop(original);
    victory_hle::runtime::set_main_image(image.base());
    victory_hle::runtime::set_image_path(image.base(), exe);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = victory_hle::runtime::Title::from_manifest(&manifest);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    victory_hle::modules::files::mount_at('G', title_dir);
    // As on the console, the package cannot be written.
    victory_hle::modules::files::protect(title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    victory_hle::modules::files::mount_at('T', &temp);
    // The F1 menu's save sharing, and an import it staged put in place before the title runs.
    if let Some(data) = storage.parent()
        && let Some(line) = victory_hle::save_share::start(data, title_dir)
    {
        println!("saves          {line}");
    }
    victory_hle::runtime::set_title(victory_hle::runtime::Title { storage, ..title });
    victory_hle::console::set(match console {
        Console::SeriesX => victory_hle::console::Console::SeriesX,
        Console::SeriesS => victory_hle::console::Console::SeriesS,
    });
    println!("console        {}", victory_hle::console::current().name());
    let dlls = victory_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        victory_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }
    let imported: Vec<&str> = image
        .info()
        .imports
        .iter()
        .map(|m| m.dll.as_str())
        .collect();
    let mapped: Vec<&str> = dlls.iter().map(|(name, _)| name.as_str()).collect();
    let absent = absent_title_dlls(&imported, &mapped, &wanted);
    if !absent.is_empty() {
        let message = format!(
            "{} not in {}, and neither the host nor VIctory provides {}: the package is \
             incomplete; copy every file of the package next to the executable",
            absent.join(", "),
            title_dir.display(),
            if absent.len() == 1 { "it" } else { "them" },
        );
        println!("missing dlls   {message}");
        // None of their imports can be bound, so the title stops at its first
        // call into one (during
        // System Init, #930) with nothing saying why. Stubs only if asked for.
        if execute && matches!(unimplemented, Unimplemented::Trap) {
            anyhow::bail!(
                "the title's own DLLs are missing: {message} (`--unimplemented zero` runs it anyway)"
            );
        }
    }

    let policy = match unimplemented {
        Unimplemented::Trap => UnimplementedPolicy::Trap,
        Unimplemented::Zero => UnimplementedPolicy::ReturnZero,
    };
    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // The title's Bink exports go through the movie skipper when
    // VICTORY_SKIP_BINK asks for it (bound as before otherwise); beneath
    // the FidelityFX interposer, which only looks at its own DLL.
    let with_dlls = victory_hle::modules::bink::SkipMovies { inner: &with_dlls };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls, policy)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    // The title's FidelityFX calls go through ours when DLSS or frame
    // generation is on (bound as before otherwise).
    let interposed = victory_hle::modules::fidelityfx::Interpose { inner: &with_dlls };
    show(&exe_name, image.bind_imports(&interposed, policy)?);
    if execute {
        let size = image.info().size_of_image as usize;
        // SAFETY: the image stays mapped, and nothing of it has run yet.
        unsafe { victory_loader::write_sites::apply_asked(&image_name, image.base(), size) };
    }
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    victory_loader::report_crashes();
    victory_loader::log_crashes_to(temp.with_file_name("crashes.log"));
    victory_hle::runtime::use_console_timers();
    #[cfg(feature = "diagnostics")]
    diagnostics(&image, &cfg);
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        policy,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    victory_hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { Arc::new(image).spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The debugging aids (README): scheduled stack dumps, watched values and
/// memory saved on a crash.
#[cfg(all(windows, feature = "diagnostics"))]
fn diagnostics(image: &victory_loader::LoadedImage, cfg: &victory_core::Config) {
    victory_loader::dump_stacks_on_schedule();
    victory_loader::profile_on_schedule(victory_hle::frame_phase);
    victory_hle::modules::audio::capture::start();
    watch(image.base(), image.info().size_of_image as usize);
    poke(image.base(), image.info().size_of_image as usize);
    // Debugging aid: `VICTORY_CRASH_SAVE=<rva>:<len>,...` (hex) writes those
    // title ranges to `crash-<rva>.bin` in the cache dir on a crash.
    let size = image.info().size_of_image as usize;
    let ranges = std::env::var("VICTORY_CRASH_SAVE").unwrap_or_default();
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    victory_loader::save_on_crash(
        ranges
            .split(',')
            .filter_map(|r| r.split_once(':'))
            .filter_map(|(rva, len)| Some((hex(rva)?, hex(len)?)))
            .filter(|&(rva, len)| rva.checked_add(len).is_some_and(|end| end <= size))
            .map(|(rva, len)| {
                let file = cfg.cache_dir.join(format!("crash-{rva:x}.bin"));
                (image.base() + rva, len, file)
            })
            .collect(),
    );
}

/// Debugging aid: `VICTORY_WATCH=<rva>,...` (hex) logs the u32 at each
/// title+rva whenever it changes, polled every 5 ms (an engine's state, say).
#[cfg(all(windows, feature = "diagnostics"))]
fn watch(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_WATCH") else {
        return;
    };
    let rvas: Vec<usize> = list
        .split(',')
        .filter_map(|r| usize::from_str_radix(r.trim().trim_start_matches("0x"), 16).ok())
        .filter(|&rva| rva.checked_add(4).is_some_and(|end| end <= size))
        .collect();
    std::thread::spawn(move || {
        let mut seen = vec![None; rvas.len()];
        loop {
            for (&rva, seen) in rvas.iter().zip(&mut seen) {
                // SAFETY: four bytes inside the mapped image, checked above.
                let value = unsafe { ((base + rva) as *const u32).read_volatile() };
                if *seen != Some(value) {
                    eprintln!("VIctory: title+{rva:#x} = {value:#x}");
                    *seen = Some(value);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    });
}

/// Debugging aid: `VICTORY_POKE=<rva>:<byte>,...` (hex) writes the byte at
/// each title+rva twice a second. A title that ends itself when its main
/// loop has not ticked for a while (the game: 30 s) runs on
/// through slower frames with its tick flag poked. The address must be
/// writable title data.
#[cfg(all(windows, feature = "diagnostics"))]
fn poke(base: usize, size: usize) {
    let Ok(list) = std::env::var("VICTORY_POKE") else {
        return;
    };
    let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
    let pokes: Vec<(usize, u8)> = list
        .split(',')
        .filter_map(|p| p.split_once(':'))
        .filter_map(|(rva, byte)| Some((hex(rva)?, u8::try_from(hex(byte)?).ok()?)))
        .filter(|&(rva, _)| rva < size)
        .collect();
    std::thread::spawn(move || {
        loop {
            for &(rva, byte) in &pokes {
                // SAFETY: a byte inside the mapped image, checked above.
                unsafe { ((base + rva) as *mut u8).write_volatile(byte) };
            }
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

/// DLLs the host or our runtime provide are never taken from the title.
#[cfg(windows)]
fn title_dll(host: &victory_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !victory_hle::registry().iter().any(|m| m.serves(dll))
}

/// The DLLs among `imported` (the main image's static imports) that must
/// come from the title's folder (`wanted`) but were not mapped from it:
/// none of their imports can be bound. Each named once, case ignored.
#[cfg(any(windows, test))]
fn absent_title_dlls(
    imported: &[&str],
    mapped: &[&str],
    wanted: &dyn Fn(&str) -> bool,
) -> Vec<String> {
    let mut absent: Vec<String> = Vec::new();
    for &dll in imported {
        let known = |list: &[&str]| list.iter().any(|m| m.eq_ignore_ascii_case(dll));
        if wanted(dll) && !known(mapped) && !absent.iter().any(|a| a.eq_ignore_ascii_case(dll)) {
            absent.push(dll.to_owned());
        }
    }
    absent
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
#[cfg(windows)]
struct LateDlls {
    host: victory_hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    policy: victory_loader::UnimplementedPolicy,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, victory_loader::LoadedImage)>>,
    lock: LoaderLock,
}

#[cfg(windows)]
impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, victory_loader::BindReport),
    ) -> Result<Option<usize>> {
        use victory_hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = victory_loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = victory_hle::HleResolver::new(self.host.clone());
                let old = victory_loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = victory_loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                // As at startup: Bink imports of DLLs loaded later too
                // (VICTORY_SKIP_BINK; bound as before otherwise).
                let resolver = victory_hle::modules::bink::SkipMovies { inner: &resolver };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver, self.policy)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[cfg(windows)]
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

#[cfg(windows)]
impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        let result = f();
        let mut owner = lock();
        owner.1 -= 1;
        if owner.1 == 0 {
            owner.0 = None;
            self.free.notify_one();
        }
        result
    }
}

#[cfg(test)]
mod absent_tests {
    use super::absent_title_dlls;

    #[test]
    fn title_dlls_missing_from_the_folder_are_named_once() {
        // The host provides kernel32, our runtime d3d12_xs; the rest are the
        // title's own (#930: the four DLLs beside the executable missing).
        let wanted = |dll: &str| {
            !["KERNEL32.dll", "d3d12_xs.dll"]
                .iter()
                .any(|h| h.eq_ignore_ascii_case(dll))
        };
        let imported = [
            "KERNEL32.dll",
            "d3d12_xs.dll",
            "XboxBvhBuilder.dll",
            "MSVCP140.dll",
            "Bink2Scarlett.dll",
            "xboxbvhbuilder.dll",
        ];
        let mapped = ["msvcp140.dll"];
        assert_eq!(
            absent_title_dlls(&imported, &mapped, &wanted),
            ["XboxBvhBuilder.dll", "Bink2Scarlett.dll"]
        );
    }

    #[test]
    fn a_complete_package_has_nothing_absent() {
        let wanted = |dll: &str| dll.starts_with("Title");
        assert!(absent_title_dlls(&["Title.dll", "Host.dll"], &["TITLE.DLL"], &wanted).is_empty());
        assert!(absent_title_dlls(&[], &[], &wanted).is_empty());
    }
}

#[cfg(all(test, windows))]
mod tests {
    use std::sync::{Arc, Mutex};

    #[test]
    fn loader_lock_is_reentrant_and_exclusive() {
        let lock = Arc::new(super::LoaderLock::default());
        assert_eq!(lock.hold(|| lock.hold(|| 7)), 7);
        let order = Arc::new(Mutex::new(Vec::new()));
        let other = lock.hold(|| {
            let (theirs, their_order) = (lock.clone(), order.clone());
            let other = std::thread::spawn(move || {
                theirs.hold(|| their_order.lock().unwrap().push(2));
            });
            std::thread::sleep(std::time::Duration::from_millis(50));
            order.lock().unwrap().push(1);
            other
        });
        other.join().unwrap();
        assert_eq!(*order.lock().unwrap(), [1, 2]);
    }

    #[test]
    fn cpu_feature_check_matches_host() {
        let skip = std::env::var(super::SKIP_CPU_CHECK_ENV).ok();
        #[cfg(target_arch = "x86_64")]
        let expected_ok =
            std::arch::is_x86_feature_detected!("avx2") || skip.as_deref() == Some("1");
        #[cfg(not(target_arch = "x86_64"))]
        let expected_ok = true;
        assert_eq!(super::check_cpu_features().is_ok(), expected_ok);
    }
}

#[cfg(test)]
mod cpu_check_tests {
    use super::{SKIP_CPU_CHECK_ENV, check_cpu_features_with};

    #[test]
    fn avx2_present_passes() {
        assert!(check_cpu_features_with(true, None).is_ok());
        assert!(check_cpu_features_with(true, Some("0")).is_ok());
        assert!(check_cpu_features_with(true, Some("1")).is_ok());
    }

    #[test]
    fn avx2_missing_fails_with_clear_error() {
        for skip in [None, Some(""), Some("0"), Some("true")] {
            let err = check_cpu_features_with(false, skip).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("AVX2"), "unexpected error: {msg}");
            assert!(msg.contains("Xbox Series"), "unexpected error: {msg}");
            assert!(msg.contains(SKIP_CPU_CHECK_ENV), "unexpected error: {msg}");
        }
    }

    #[test]
    fn skip_env_var_bypasses_missing_avx2() {
        assert!(check_cpu_features_with(false, Some("1")).is_ok());
    }

    #[test]
    fn writable_dirs_cannot_lie_inside_title_dir() {
        let title = std::path::Path::new(r"C:\Games\Title");
        assert!(super::ensure_outside_title(title, title, "data_dir").is_err());
        assert!(super::ensure_outside_title(
            std::path::Path::new(r"C:\Games\Title\cache"),
            title,
            "cache_dir"
        )
        .is_err());
        assert!(super::ensure_outside_title(
            std::path::Path::new(r"C:\Games\Title2\cache"),
            title,
            "cache_dir"
        )
        .is_ok());
    }
}

#[cfg(not(windows))]
pub fn run(_: &Path, _: Unimplemented, _: bool, _: bool, _: Console) -> Result<()> {
    anyhow::bail!("running titles requires Windows")
}
