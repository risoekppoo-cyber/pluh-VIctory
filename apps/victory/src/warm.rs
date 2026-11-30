//! `victory warm`: host pipelines made ahead of a run (`known_pipelines`), in
//! processes of their own: a compiler that crashes or hangs costs one pipeline.

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use victory_hle::known_pipelines as known;

/// Pipelines a process makes before another takes its place: the compiler's
/// and the translations' memory goes with it.
const AT_ONCE: usize = 40;
/// A pipeline that takes longer is taken for one the compiler hangs on.
const LONGEST: Duration = Duration::from_secs(180);

/// As the runs count one that takes long.
const SLOW_MS: f64 = 1000.0;

fn folder() -> Result<PathBuf> {
    let cfg = victory_core::Config::load()?;
    Ok(cfg.cache_subdir("shaders")?.with_file_name("pipelines"))
}

fn select_pipelines(
    keys: &[String],
    history: &HashMap<&str, (bool, usize)>,
    bad: &HashSet<String>,
    early: &HashSet<&str>,
    again: bool,
    used: bool,
    limit: Option<usize>,
) -> Vec<usize> {
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            (again || !matches!(history.get(key), Some((true, _))))
                && (again || !bad.contains(key))
                && (!used || early.contains(key))
        })
        .collect();
    // Untried keys first (used ones first among those), then the oldest
    // attempts. Even repeated --limit 1 runs reach every persistent refusal.
    all.sort_by_key(|&n| {
        let key = keys[n].as_str();
        (history.get(key).map(|&(_, attempt)| attempt), !early.contains(key), key)
    });
    all.truncate(limit.unwrap_or(usize::MAX));
    all
}

fn warm_fingerprint() -> (String, String) {
    // The driver keeps what is made here by program path and card: made by
    // another copy of this program, or on the other card of a PC with two, a
    // pipeline is not made for this one.
    let program = std::env::current_exe()
        .map(|p| p.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let card = victory_shader::emit::host::hardware_adapter()
        .map(|(_, name, _)| name)
        .unwrap_or_default();
    let mut h = blake3::Hasher::new();
    h.update(known::fingerprint().as_bytes());
    h.update(program.as_bytes());
    h.update(card.as_bytes());
    (h.finalize().to_hex()[..16].to_owned(), card)
}

pub fn run(
    jobs: Option<usize>,
    limit: Option<usize>,
    again: bool,
    used: bool,
    these: Option<String>,
) -> Result<()> {
    let dir = folder()?;
    if let Some(these) = these {
        return make(&dir, &these);
    }
    // (A first preload on a PC no run has written pipelines down on yet: none known.)
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    known::use_translations(dir.with_file_name("shaders"));
    let (fingerprint, card) = warm_fingerprint();
    let log_file = dir.join("warm-log.txt");
    let log = std::fs::OpenOptions::new().create(true).append(true).open(&log_file)?;
    warm(&dir, (&fingerprint, &card), jobs, limit, again, used, |these| start_worker(these, &log))
}

fn warm(
    dir: &Path,
    (fingerprint, card): (&str, &str),
    jobs: Option<usize>,
    limit: Option<usize>,
    again: bool,
    used: bool,
    start_worker: impl Fn(&[usize]) -> Result<Child> + Sync,
) -> Result<()> {
    let began = Instant::now();
    let done_file = dir.join("warm-done.txt");
    let bad_file = dir.join(known::WARM_BAD_FILE);
    let log_file = dir.join("warm-log.txt");
    let keys = known::keys(dir);
    let listed = std::fs::read_to_string(&done_file).unwrap_or_default();
    // Old "<fingerprint> <key>" records included refusals. Only explicit
    // outcomes count, and a later --again attempt supersedes an earlier one.
    let mut history: HashMap<&str, (bool, usize)> = HashMap::new();
    for (attempt, line) in listed.lines().enumerate() {
        let mut fields = line.split(' ');
        if fields.next() == Some(fingerprint)
            && let (Some(status @ ("made" | "refused")), Some(key), None) =
                (fields.next(), fields.next(), fields.next())
        {
            history.insert(key, (status == "made", attempt));
        }
    }
    let bad: HashSet<String> = if known::bad_list_disabled() {
        HashSet::new()
    } else {
        let text = std::fs::read_to_string(&bad_file).unwrap_or_default();
        known::parse_bad_keys(&text, fingerprint)
    };
    let early = std::fs::read_to_string(dir.join("early-pipelines.txt")).unwrap_or_default();
    let early: HashSet<&str> = early.lines().collect();
    let all = select_pipelines(&keys, &history, &bad, &early, again, used, limit);
    let made_before = history.values().filter(|(made, _)| *made).count();
    let stale_done = history.is_empty() && !listed.is_empty();
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let jobs = jobs.unwrap_or(cores * 2 / 3).max(1);
    let on_card = if card.is_empty() { String::new() } else { format!(" on {card}") };
    println!(
        "{} pipelines known, {made_before} made before ({fingerprint}), {} bad; {} to make, {jobs} processes{on_card}",
        keys.len(),
        bad.len(),
        all.len()
    );
    let state = Mutex::new((Vec::<f64>::new(), 0usize, 0usize));
    // T17.8: prune stale fingerprints from warm-done.txt when no line matches
    // the current fingerprint.
    let done_handle = if stale_done {
        std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(&done_file)?
    } else {
        std::fs::OpenOptions::new().create(true).append(true).open(&done_file)?
    };
    let done_out = Mutex::new(done_handle);
    // (Read back by the runs: these are made beside the others, not before.)
    let slow_out = Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("slow-pipelines.txt"))?,
    );
    let bad_out =
        Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&bad_file)?);
    run_batches(
        &all,
        jobs,
        start_worker,
        |n, ms, there| {
            if ms >= SLOW_MS {
                let _ = writeln!(lock(&slow_out), "\n{} {ms:.0}", keys[n]);
            }
            let mut state = lock(&state);
            state.0.push(ms);
            if !there {
                if state.1 == 0 {
                    println!(
                        "pipeline {n} {} has no host pipeline. Rerun `victory warm --these {n}` for worker diagnostics.",
                        keys[n]
                    );
                }
                state.1 += 1;
            }
            let count = state.0.len();
            if count.is_multiple_of(1000) {
                println!("{count} of {}, {:.0} s", all.len(), began.elapsed().as_secs_f64());
            }
            drop(state);
            let status = if there { "made" } else { "refused" };
            let _ = writeln!(lock(&done_out), "{fingerprint} {status} {}", keys[n]);
        },
        |n, why| {
            println!("pipeline {n} {}: {why}", keys[n]);
            let _ = writeln!(lock(&bad_out), "{}", known::format_bad_entry(&keys[n], fingerprint, &why));
            lock(&state).2 += 1;
        },
    )?;
    let (mut times, refused, crashed) = state.into_inner().unwrap_or_else(|e| e.into_inner());
    times.sort_by(f64::total_cmp);
    let at = |q: f64| times.get((times.len() as f64 * q) as usize).copied().unwrap_or(0.0);
    println!(
        "{} made in {:.0} s, {refused} have no host pipeline, {crashed} ended their process; ms per reported attempt: median {:.1}, p90 {:.1}, p99 {:.1}, most {:.0}, sum {:.0} s",
        times.len() - refused,
        began.elapsed().as_secs_f64(),
        at(0.5),
        at(0.9),
        at(0.99),
        times.last().copied().unwrap_or(0.0),
        times.iter().sum::<f64>() / 1e3
    );
    if refused > 0 {
        println!("why: {}", log_file.display());
    }
    Ok(())
}

/// `victory preload`'s last step: the pipelines a run makes while it loads
/// (the early list) and those that take a second or more, made again in this
/// process and stored in the host pipeline library the runs load at their
/// start. `run` made them in processes of their own first, so the driver has
/// them and they come quickly; those that ended a process are left out. Not
/// all the known ones: one process holding the compiler's memory for 88,000
/// pipelines is what `AT_ONCE` keeps `run` from.
pub fn into_library(jobs: Option<usize>) -> Result<()> {
    let dir = folder()?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    let cfg = victory_core::Config::load()?;
    known::use_library(cfg.cache_subdir("shaders")?);
    let (fingerprint, _) = warm_fingerprint();
    let keys = known::keys(&dir);
    let read = |file: &str| std::fs::read_to_string(dir.join(file)).unwrap_or_default();
    let bad: HashSet<String> = if known::bad_list_disabled() {
        HashSet::new()
    } else {
        known::parse_bad_keys(&read(known::WARM_BAD_FILE), &fingerprint)
    };
    let (early, slow) = (read("early-pipelines.txt"), read("slow-pipelines.txt"));
    let early: HashSet<&str> = early.lines().collect();
    let slow: HashSet<&str> = slow
        .lines()
        .filter_map(|l| l.split(' ').next())
        .filter(|k| !k.is_empty())
        .collect();
    let mut all: Vec<usize> = (0..keys.len())
        .filter(|&n| {
            let key = keys[n].as_str();
            !bad.contains(key) && (early.contains(key) || slow.contains(key))
        })
        .collect();
    all.sort_by_key(|&n| (!early.contains(keys[n].as_str()), &keys[n]));
    let threads = jobs
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()) * 2 / 3)
        .max(1);
    println!(
        "into the pipeline library: {} pipelines (loading and slow ones), {threads} threads",
        all.len()
    );
    let began = Instant::now();
    let (count, made) = (AtomicUsize::new(0), AtomicUsize::new(0));
    std::thread::scope(|s| {
        for t in 0..threads {
            let these: Vec<usize> = all.iter().copied().skip(t).step_by(threads).collect();
            let (count, made, total, dir) = (&count, &made, all.len(), &dir);
            s.spawn(move || {
                known::make(dir, &these, |_, came| {
                    let Some((_, there)) = came else { return };
                    made.fetch_add(usize::from(there), Ordering::Relaxed);
                    let n = count.fetch_add(1, Ordering::Relaxed) + 1;
                    if n.is_multiple_of(500) {
                        println!("{n} of {total} in the library, {:.0} s", began.elapsed().as_secs_f64());
                    }
                });
            });
        }
    });
    known::keep_library();
    println!(
        "{} of {} in the pipeline library in {:.0} s",
        made.load(Ordering::Relaxed),
        all.len(),
        began.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_batches(
    all: &[usize],
    jobs: usize,
    start_worker: impl Fn(&[usize]) -> Result<Child> + Sync,
    on_made: impl Fn(usize, f64, bool) + Sync,
    on_bad: impl Fn(usize, String) + Sync,
) -> Result<()> {
    let chunks: Vec<&[usize]> = all.chunks(AT_ONCE).collect();
    let next = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let first_error: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..jobs.min(chunks.len()) {
            s.spawn(|| {
                while !abort.load(Ordering::Relaxed) {
                    let Some(&chunk) = chunks.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        break;
                    };
                    let mut rest = chunk;
                    while !rest.is_empty() && !abort.load(Ordering::Relaxed) {
                        let process = match start_worker(rest) {
                            Ok(p) => p,
                            Err(e) => {
                                abort.store(true, Ordering::Relaxed);
                                let mut slot = lock(&first_error);
                                if slot.is_none() {
                                    *slot = Some(e);
                                }
                                return;
                            }
                        };
                        let outcome = match child(process, &on_made) {
                            Ok(o) => o,
                            Err(e) => {
                                abort.store(true, Ordering::Relaxed);
                                let mut slot = lock(&first_error);
                                if slot.is_none() {
                                    *slot = Some(e);
                                }
                                return;
                            }
                        };
                        let (made, ended) = match outcome {
                            Some(x) => x,
                            None => (rest.len(), None),
                        };
                        rest = &rest[made.min(rest.len())..];
                        match (ended, rest.split_first()) {
                            (Some(why), Some((&n, after))) => {
                                on_bad(n, why);
                                rest = after;
                            }
                            _ => break,
                        }
                    }
                }
            });
        }
    });
    if let Some(err) = first_error.into_inner().unwrap_or_else(|e| e.into_inner()) {
        return Err(err);
    }
    Ok(())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A worker for `these`; what it logs goes to the end of `log`.
fn start_worker(these: &[usize], log: &std::fs::File) -> Result<Child> {
    use std::os::windows::process::CommandExt;
    const IDLE_PRIORITY_CLASS: u32 = 0x40;
    let exe = std::env::current_exe().context("could not locate the warm worker executable")?;
    let list: Vec<String> = these.iter().map(usize::to_string).collect();
    let mut command = Command::new(&exe);
    // Warnings only (every pipeline made is an info line), unless asked for more.
    if std::env::var_os("VICTORY_LOG").is_none() {
        command.env("VICTORY_LOG", "warn");
    }
    command
        .args(["warm", "--these", &list.join(",")])
        .env("NO_COLOR", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(log.try_clone().context("could not share the warm log")?)
        .creation_flags(IDLE_PRIORITY_CLASS)
        .spawn()
        .with_context(|| format!("could not spawn {}", exe.display()))
}

/// Runs a spawned worker process and streams its completed pipelines; returns
/// `Ok(None)` if the batch succeeded, or `Ok(Some((made, Some(why))))` on crash/hang.
fn child(
    mut process: Child,
    mut each: impl FnMut(usize, f64, bool),
) -> Result<Option<(usize, Option<String>)>> {
    let Some(out) = process.stdout.take() else {
        anyhow::bail!("warm worker stdout unavailable");
    };
    let process = Mutex::new(process);
    let heard = Mutex::new(Instant::now());
    let hung = AtomicBool::new(false);
    let mut made = 0;
    std::thread::scope(|s| {
        // A completed batch must not wait for the watchdog's next poll.
        // Dropping the sender also wakes it if the reader unwinds.
        let (finished, wake) = std::sync::mpsc::channel::<()>();
        let (watch_heard, watch_hung, watch_process) = (&heard, &hung, &process);
        s.spawn(move || {
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) =
                wake.recv_timeout(Duration::from_millis(500))
            {
                if lock(watch_heard).elapsed() > LONGEST {
                    watch_hung.store(true, Ordering::Relaxed);
                    let _ = lock(watch_process).kill();
                    return;
                }
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            *lock(&heard) = Instant::now();
            let mut words = line.split(' ');
            if words.next() == Some("made")
                && let (Some(n), Some(ms), Some(there)) = (words.next(), words.next(), words.next())
                && let (Ok(n), Ok(ms)) = (n.parse(), ms.parse())
            {
                made += 1;
                each(n, ms, there == "1");
            }
        }
        drop(finished);
    });
    let status = lock(&process).wait();
    let well = status.as_ref().is_ok_and(|s| s.success());
    if well {
        return Ok(None);
    }
    let why = if hung.load(Ordering::Relaxed) {
        format!("hung for {} s", LONGEST.as_secs())
    } else {
        status.map_or_else(|e| e.to_string(), |s| format!("{s}"))
    };
    Ok(Some((made, Some(why))))
}

/// What such a process does.
fn make(dir: &Path, these: &str) -> Result<()> {
    let these: Vec<usize> =
        these.split(',').map(|n| n.parse().context("--these")).collect::<Result<_>>()?;
    let cfg = victory_core::Config::load()?;
    victory_hle::known_pipelines::use_translations(cfg.cache_subdir("shaders")?);
    let mut out = std::io::stdout();
    known::make(dir, &these, |n, came| {
        if let Some((_, false)) = came {
            // (In the warm log, after what the host or the translator said of it.)
            eprintln!("WARN no host pipeline made pipeline={n}");
        }
        let told = match came {
            None => writeln!(out, "at {n}"),
            Some((ms, there)) => writeln!(out, "made {n} {ms:.2} {}", u8::from(there)),
        };
        if told.and_then(|()| out.flush()).is_err() {
            // Whoever asked is gone.
            std::process::exit(1);
        }
    });
    // Without what a run's end does (nothing to save, the host's threads).
    let _ = out.flush();
    std::process::exit(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_child(cmd: &str, stdout: Stdio) -> Result<Child> {
        Ok(Command::new("cmd")
            .args(["/C", cmd])
            .stdin(Stdio::null())
            .stdout(stdout)
            .stderr(Stdio::null())
            .spawn()?)
    }

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Result<Self> {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().join(format!(
                "victory-warm-test-{tag}-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir)?;
            Ok(TempDir(dir))
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn used_refusals_are_retried_until_a_host_pipeline_is_made() -> Result<()> {
        let tmp = TempDir::new("used-refusals")?;
        let dir = tmp.path();
        let entries: Vec<u8> = [0x11, 0x22, 0x33]
            .into_iter()
            .flat_map(|byte| 16u32.to_le_bytes().into_iter().chain([byte; 16]))
            .collect();
        std::fs::write(dir.join("known-pipelines.bin"), entries)?;
        let keys = known::keys(dir);
        std::fs::write(dir.join("early-pipelines.txt"), keys[..2].join("\n"))?;
        std::fs::write(
            dir.join("warm-done.txt"),
            format!("fp {}\nother made {}\n", keys[0], keys[1]),
        )?;

        // Both keys refuse at first. A second refusal of key 0 must still
        // give key 1 its turn, and once key 1 succeeds only key 0 remains.
        for (key, made) in [(0, 0), (1, 0), (0, 0), (1, 1), (0, 1)] {
            warm(dir, ("fp", ""), Some(1), Some(1), false, true, |batch| {
                assert_eq!(batch, [key]);
                fake_child(&format!("echo made {key} 1 {made}"), Stdio::piped())
            })?;
        }
        let records = std::fs::read_to_string(dir.join("warm-done.txt"))?;
        assert_eq!(records.lines().filter(|l| l.starts_with("fp made ")).count(), 2);
        // Stale "other made ..." line was pruned when starting a new fingerprint (T17.8).
        assert!(!records.contains("other made "));
        warm(dir, ("fp", ""), Some(1), None, false, true, |_| panic!("both used pipelines were made"))
    }

    #[test]
    fn missing_executable_leaves_the_batch_pending() {
        let missing =
            std::env::temp_dir().join(format!("victory-missing-worker-{}.exe", std::process::id()));
        let error = run_batches(
            &[0],
            1,
            |_| Command::new(&missing).spawn().context("worker unavailable"),
            |_, _, _| panic!("no pipeline was made"),
            |_, _| panic!("spawn failure is not a bad pipeline"),
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("worker unavailable"));
    }

    #[test]
    fn select_pipelines_skips_current_bad_and_retries_on_again_or_new_fingerprint() {
        let hex_key = |c: char| c.to_string().repeat(32);
        let (k_done, k_bad_current, k_bad_old, k_legacy_bad, k_fresh) =
            (hex_key('0'), hex_key('1'), hex_key('2'), hex_key('3'), hex_key('4'));
        let keys = vec![
            k_done.clone(),
            k_bad_current.clone(),
            k_bad_old.clone(),
            k_legacy_bad.clone(),
            k_fresh.clone(),
        ];
        let history = HashMap::from([(k_done.as_str(), (true, 0usize))]);
        let early = HashSet::from([k_bad_current.as_str(), k_fresh.as_str()]);
        let current_entry =
            known::format_bad_entry(&k_bad_current, "1111111111111111", "exit code: 0xc0000005");
        assert_eq!(current_entry.split(' ').next(), Some(k_bad_current.as_str()));
        let old_entry = known::format_bad_entry(&k_bad_old, "0000000000000000", "hung for 180 s");
        let bad_text = format!(
            "# comment\n\
             {current_entry}\n\
             {old_entry}\n\
             {k_legacy_bad} legacy crash\n"
        );
        let bad = known::parse_bad_keys(&bad_text, "1111111111111111");
        assert_eq!(bad, HashSet::from([k_bad_current.clone(), k_legacy_bad]));

        // Early non-done/non-bad first (k_fresh = 4), then stale-fingerprint k_bad_old (2).
        assert_eq!(select_pipelines(&keys, &history, &bad, &early, false, false, None), vec![4, 2]);
        // --again retries untried early (1, 4), untried non-early (2, 3), then already-attempted (0).
        assert_eq!(
            select_pipelines(&keys, &history, &bad, &early, true, false, None),
            vec![1, 4, 2, 3, 0]
        );
        assert_eq!(select_pipelines(&keys, &history, &bad, &early, true, true, None), vec![1, 4]);
        // Simulating VICTORY_WARM_BAD=0 clears bad while still honoring done.
        assert_eq!(
            select_pipelines(&keys, &history, &HashSet::new(), &early, false, false, None),
            vec![1, 4, 2, 3]
        );
    }
}
