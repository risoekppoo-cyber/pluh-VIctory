//! Offline CPU microbenchmark of the host layer's per-frame hot paths: no
//! GPU, no title, no capture. Deterministic frame-sized synthetic workloads
//! (a fixed seed), each checked for correctness on every sample before it is
//! timed into median / p95 microseconds.
//!
//!     cargo test --profile dev-iter -p victory-gpu --test cpu_microbench -- --nocapture
//!
//! Plain `cargo test` takes few samples (fast); for numbers worth comparing
//! use `--profile dev-iter` (or `diag`) and more samples:
//!
//! | variable | meaning |
//! |---|---|
//! | `VICTORY_BENCH_ITERS=<n>` | timed samples per workload (default 5; 30-200 for comparisons) |
//! | `VICTORY_BENCH_OUT=<file>` | also write the JSON report there |
//! | `VICTORY_BENCH_BASELINE=<file>` | an earlier report: fail if a workload's median is slower by more than the limit below |
//! | `VICTORY_BENCH_MAX_REGRESS_PCT=<p>` | that limit (default 10) |
//! | `VICTORY_BENCH_STRICT=1` | also fail if a workload's noise (median absolute deviation over median) is above `VICTORY_BENCH_NOISE_PCT` (default 2) |
//!
//! What is timed (`victory_gpu::microbench`, the code the frame runs):
//! - `front_plan_new` / `front_plan_by_cost`: a fast front pass's claims
//!   over 4,096 refresh items (`host/fast.rs`);
//! - `card_plan_frame`: the card-step plan with every dependency over 2,800
//!   fills, 640 copies and 400 reads (`host/card_steps.rs`);
//!   `card_plan_frame_fast` the same with `VICTORY_CARD_PLAN_FAST=1`'s planner;
//! - `card_independent_fills`: its short way over 2,800 fills;
//! - `thin_encode` / `thin_walk`: 50,000 list calls written into a thin
//!   list's stream of words and walked call by call (`list/thin.rs`);
//! - `descriptor_constant_records` / `descriptor_changed_slots`: 100,000
//!   constant views named whole in their records and read back, and 100,000
//!   changed heap ranges turned into slots (`descriptor.rs`).

#![cfg(windows)]

use std::hint::black_box;
use std::time::Instant;
use victory_gpu::microbench::{self as mb, CardStep, CardSteps};

/// The fixed seed of every workload.
const SEED: u64 = 0x5eed_f00d_cafe_d00d;

/// xorshift64*: deterministic, no dependencies.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

fn env_num(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// One workload's samples, in microseconds.
struct Measured {
    name: &'static str,
    items: usize,
    samples: Vec<f64>,
}

impl Measured {
    fn sorted(&self) -> Vec<f64> {
        let mut s = self.samples.clone();
        s.sort_by(f64::total_cmp);
        s
    }
    fn median(&self) -> f64 {
        percentile(&self.sorted(), 50.0)
    }
    fn p95(&self) -> f64 {
        percentile(&self.sorted(), 95.0)
    }
    fn min(&self) -> f64 {
        self.sorted()[0]
    }
    fn mean(&self) -> f64 {
        self.samples.iter().sum::<f64>() / self.samples.len() as f64
    }
    /// Median absolute deviation over the median, percent.
    fn noise_pct(&self) -> f64 {
        let med = self.median();
        let mut dev: Vec<f64> = self.samples.iter().map(|x| (x - med).abs()).collect();
        dev.sort_by(f64::total_cmp);
        if med > 0.0 { percentile(&dev, 50.0) / med * 100.0 } else { 0.0 }
    }
    fn ns_per_item(&self) -> f64 {
        self.median() * 1000.0 / self.items.max(1) as f64
    }
}

/// Nearest-rank percentile of sorted values.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    sorted[rank.clamp(1, sorted.len()) - 1]
}

/// Runs `work` once untimed and then `iters` times timed; `check` sees every
/// result (correctness is asserted on each sample, not only the first).
fn bench<T>(name: &'static str, items: usize, iters: usize, mut work: impl FnMut() -> T, mut check: impl FnMut(&T)) -> Measured {
    let warm = work();
    check(&warm);
    drop(warm);
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        let out = black_box(work());
        samples.push(t.elapsed().as_nanos() as f64 / 1000.0);
        check(&out);
    }
    Measured { name, items, samples }
}

// ---- front pass claims (host/fast.rs) ----

/// 4,096 refresh items of a frame: ~4% long copies (1-174 MiB), the rest 0.
fn front_weights(rng: &mut Rng) -> Vec<u64> {
    (0..4096)
        .map(|_| if rng.chance(4) { (1 << 20) + rng.below(173 << 20) } else { 0 })
        .collect()
}

/// Estimated ns per item: mostly short checks, a heavy tail.
fn front_costs(rng: &mut Rng) -> Vec<u64> {
    (0..4096)
        .map(|_| match rng.below(100) {
            0..=1 => 200_000 + rng.below(300_000),
            2..=9 => 10_000 + rng.below(40_000),
            _ => 200 + rng.below(3_000),
        })
        .collect()
}

fn assert_permutation(order: &[usize], n: usize) {
    assert_eq!(order.len(), n, "every item is claimed once");
    let mut seen = vec![false; n];
    for &i in order {
        assert!(i < n && !seen[i], "item {i} claimed twice or out of range");
        seen[i] = true;
    }
}

// ---- card steps (host/card_steps.rs) ----

/// Ranges in title memory of a frame's submission: fills read from their
/// sources (region A), copies write region B from region C, textures read
/// region D. A fifth of the fills read where copies write (dependencies).
fn card_frame(rng: &mut Rng) -> Vec<CardStep> {
    const A: usize = 0x1_0000_0000;
    const B: usize = 0x2_0000_0000;
    const C: usize = 0x3_0000_0000;
    const D: usize = 0x4_0000_0000;
    let mut steps = Vec::new();
    let mut copy_dsts = Vec::new();
    for i in 0..640usize {
        let len = 256 << rng.below(8);
        let dst = B + i * (64 << 10) + (rng.below(16) as usize) * 256;
        let src = C + (rng.below(1 << 16) as usize) * 256;
        copy_dsts.push((dst, len));
        steps.push(CardStep::Copy { dst, src, len, asked: rng.chance(30) });
    }
    for _ in 0..2800usize {
        let len = 64 << rng.below(6);
        let src = if rng.chance(20) {
            let (dst, dlen) = copy_dsts[rng.below(copy_dsts.len() as u64) as usize];
            dst + (rng.below(dlen as u64) as usize & !63)
        } else {
            A + (rng.below(1 << 20) as usize) * 64
        };
        steps.push(CardStep::Fill { src, len, asked: rng.chance(90), to: true });
    }
    for _ in 0..400usize {
        let from = D + (rng.below(1 << 18) as usize) * 4096;
        steps.push(CardStep::Read { from, to: from + 4096 * (1 + rng.below(16) as usize), asked: false });
    }
    // Interleave as lists do: a deterministic shuffle.
    for i in (1..steps.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        steps.swap(i, j);
    }
    steps
}

/// (reads, writes) of a copy or fill; empty ranges for what it does not.
fn reads_writes(s: &CardStep) -> Option<((usize, usize), (usize, usize))> {
    match *s {
        CardStep::Copy { dst, src, len, .. } => Some(((src, src + len), (dst, dst + len))),
        CardStep::Fill { src, len, .. } => Some(((src, src + len), (0, 0))),
        _ => None,
    }
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The plan's promises, checked by brute force: steps by place in order,
/// once each; every step asked for is taken; nothing but copies and fills;
/// and a step that writes what an earlier one reads or writes, or reads what
/// it writes, is at a higher level.
fn check_card_plan(steps: &[CardStep], out: &[(usize, u32)]) {
    assert!(out.windows(2).all(|w| w[0].0 < w[1].0), "steps in order, once each");
    let mut taken = vec![false; steps.len()];
    for &(i, _) in out {
        taken[i] = true;
        assert!(reads_writes(&steps[i]).is_some(), "only copies and fills are taken");
    }
    for (i, s) in steps.iter().enumerate() {
        if matches!(s, CardStep::Copy { asked: true, .. } | CardStep::Fill { asked: true, .. }) {
            assert!(taken[i], "step {i} was asked for but not taken");
        }
    }
    let rw: Vec<_> = out.iter().map(|&(i, l)| (reads_writes(&steps[i]).unwrap_or_default(), l)).collect();
    for b in 0..rw.len() {
        let ((rb, wb), lb) = rw[b];
        for &((ra, wa), la) in &rw[..b] {
            if (meet(wa, rb) || meet(wa, wb) || meet(ra, wb)) && lb <= la {
                panic!("a step at level {lb} depends on one at level {la}");
            }
        }
    }
}

// ---- thin list stream (list/thin.rs) ----

/// The calls of a frame's lists: per draw two tables, a root view and the
/// draw; every 64 draws viewports (24 bytes) and depth bounds. 50,000 calls.
struct ThinFrame {
    draws: usize,
}

impl ThinFrame {
    const CALLS: usize = 50_000;

    fn new() -> ThinFrame {
        // 4 calls a draw, 2 more every 64 draws, a reset and a close.
        let mut draws = 0usize;
        while 4 * (draws + 1) + 2 * (draws + 1).div_ceil(64) + 2 <= Self::CALLS {
            draws += 1;
        }
        ThinFrame { draws }
    }

    fn calls(&self) -> u64 {
        (4 * self.draws + 2 * self.draws.div_ceil(64) + 2) as u64
    }

    fn arg_words(&self) -> u64 {
        // reset 1, close 0; table 2+2, view 2, draw 5; viewports 1 + 24/8, bounds 2.
        (1 + 11 * self.draws + 6 * self.draws.div_ceil(64)) as u64
    }

    fn encode(&self, words: &mut Vec<u64>) {
        use mb::thin::*;
        words.clear();
        put(words, RESET, &[0x7000_1000]);
        let viewport: [f32; 6] = [0.0, 0.0, 2560.0, 1440.0, 0.0, 1.0];
        // SAFETY: plain floats.
        let bytes = unsafe { std::slice::from_raw_parts(viewport.as_ptr().cast::<u8>(), 24) };
        for d in 0..self.draws {
            if d % 64 == 0 {
                put_with(words, VIEWPORTS, &[1], &[bytes]);
                put(words, DEPTH_BOUNDS, &[float_word(0.0), float_word(1.0)]);
            }
            let d64 = d as u64;
            put(words, GRAPHICS_TABLE, &[1, 0x8000_0000 + d64 * 32]);
            put(words, GRAPHICS_TABLE, &[2, 0x9000_0000 + d64 * 64]);
            put(words, GRAPHICS_VIEW, &[0, 0x1_0000_0000 + d64 * 256]);
            put(words, DRAW_INDEXED, &[36 + d64 % 3000, 1, d64 * 36, -(d as i64 % 7) as u32 as u64, 0]);
        }
        put(words, CLOSE, &[]);
    }
}

// ---- descriptor records (descriptor.rs) ----

/// 100,000 constant buffer views: addresses below 2^47, 256-aligned; sizes
/// below 16 KiB, multiples of 256 up to 4 MiB, and a few that can be neither
/// (which stay table entries).
fn constant_views(rng: &mut Rng) -> Vec<(u64, u32, bool)> {
    (0..100_000)
        .map(|_| {
            let address = (rng.below(1 << 39)) << 8;
            match rng.below(100) {
                0..=69 => (address, (16 + rng.below((1 << 14) - 16)) as u32, true),
                70..=94 => (address, ((64 + rng.below((1 << 14) - 64)) << 8) as u32, true),
                _ => (address, ((1 << 14) + 1 + rng.below(1 << 16) * 256) as u32, false),
            }
        })
        .collect()
}

/// Changed byte ranges of a heap at `START` of `COUNT` slots of `STEP` bytes.
const START: usize = 0x7_0000_0000;
const STEP: u64 = 32;
const COUNT: u32 = 1_000_000;

fn changed_ranges(rng: &mut Rng) -> Vec<(usize, usize)> {
    (0..100_000)
        .map(|_| {
            let from = START + rng.below(u64::from(COUNT) * STEP + 4096) as usize;
            (from, from + 1 + rng.below(4096) as usize)
        })
        .collect()
}

// ---- report ----

fn json(ms: &[Measured], iters: usize) -> String {
    let profile = if cfg!(debug_assertions) { "debug" } else { "optimized" };
    let mut s = format!(
        "{{\"bench\":\"victory-gpu cpu_microbench\",\"seed\":{SEED},\"iters\":{iters},\"profile\":\"{profile}\",\"workloads\":[\n"
    );
    for (n, m) in ms.iter().enumerate() {
        s += &format!(
            "{{\"name\":\"{}\",\"items\":{},\"median_us\":{:.2},\"p95_us\":{:.2},\"min_us\":{:.2},\"mean_us\":{:.2},\"noise_pct\":{:.2},\"ns_per_item\":{:.2}}}{}\n",
            m.name,
            m.items,
            m.median(),
            m.p95(),
            m.min(),
            m.mean(),
            m.noise_pct(),
            m.ns_per_item(),
            if n + 1 < ms.len() { "," } else { "" }
        );
    }
    s + "]}"
}

/// `median_us` of workload `name` in a report [`json`] wrote.
fn baseline_median(report: &str, name: &str) -> Option<f64> {
    let at = report.find(&format!("\"name\":\"{name}\""))?;
    let rest = &report[at..];
    let rest = &rest[rest.find("\"median_us\":")? + "\"median_us\":".len()..];
    let end = rest.find([',', '}'])?;
    rest[..end].trim().parse().ok()
}

#[test]
fn baseline_parser_reads_its_own_report() {
    let m = Measured { name: "x_y", items: 10, samples: vec![3.0, 1.0, 2.0, 2.0, 50.0] };
    let report = json(&[m], 5);
    assert_eq!(baseline_median(&report, "x_y"), Some(2.0));
    assert_eq!(baseline_median(&report, "missing"), None);
    let m = Measured { name: "p", items: 1, samples: (1..=100).map(f64::from).collect() };
    assert_eq!((m.median(), m.p95(), m.min()), (50.0, 95.0, 1.0));
}

#[test]
fn cpu_microbench() {
    let started = Instant::now();
    let iters = env_num("VICTORY_BENCH_ITERS", 5.0).max(1.0) as usize;
    let mut out = Vec::new();

    // Front pass claims.
    let mut rng = Rng::new(SEED);
    let weights = front_weights(&mut rng);
    let costs = front_costs(&mut rng);
    let long_expected = weights.iter().filter(|&&w| w > 0).count();
    let first = mb::front_plan(&weights, 8, false);
    out.push(bench("front_plan_new", weights.len(), iters, || mb::front_plan(&weights, 8, false), |r| {
        let (order, long, claims) = r;
        assert_permutation(order, weights.len());
        assert_eq!(*long, long_expected, "every weighted item is long");
        assert!(order[..*long].windows(2).all(|w| weights[w[0]] >= weights[w[1]]), "longest first");
        assert!(order[*long..].windows(2).all(|w| w[0] < w[1]), "the rest in their order");
        assert!(*claims > *long && *claims <= weights.len());
        assert_eq!(r, &first, "deterministic");
    }));
    let first = mb::front_plan(&costs, 8, true);
    out.push(bench("front_plan_by_cost", costs.len(), iters, || mb::front_plan(&costs, 8, true), |r| {
        let (order, long, claims) = r;
        assert_permutation(order, costs.len());
        assert!(order.windows(2).all(|w| costs[w[0]] >= costs[w[1]]), "costliest first");
        assert!(*long <= *claims && *claims <= costs.len());
        assert_eq!(r, &first, "deterministic");
    }));

    // Card steps.
    let frame = card_frame(&mut rng);
    let prepared = CardSteps::new(&frame);
    let first = mb::card_plan(&prepared, 2, true).expect("the frame's steps can be planned");
    check_card_plan(&frame, &first);
    assert!(first.iter().any(|&(_, l)| l > 0), "the frame has dependencies");
    out.push(bench("card_plan_frame", frame.len(), iters, || mb::card_plan(&prepared, 2, true), |r| {
        assert_eq!(r.as_deref(), Ok(&first[..]), "deterministic");
    }));
    assert_eq!(mb::card_plan_fast(&prepared, 2, true).as_deref(), Ok(&first[..]), "the fast plan is the same plan");
    out.push(bench("card_plan_frame_fast", frame.len(), iters, || mb::card_plan_fast(&prepared, 2, true), |r| {
        assert_eq!(r.as_deref(), Ok(&first[..]), "the same plan as card_plan_frame");
    }));
    let fills: Vec<CardStep> = (0..2800usize)
        .map(|i| CardStep::Fill { src: 0x1_0000_0000 + i * 4096, len: 256, asked: true, to: true })
        .collect();
    let fills_ready = CardSteps::new(&fills);
    out.push(bench("card_independent_fills", fills.len(), iters, || mb::independent_fills(&fills_ready, false), |r| {
        let r = r.as_ref().expect("fills apart from all else take the short way");
        assert_eq!(r.len(), fills.len());
        assert!(r.iter().enumerate().all(|(k, &(i, l))| i == k && l == 0), "all at level 0, in order");
    }));
    assert_eq!(mb::independent_fills(&prepared, false), None, "copies leave it to the full plan");

    // Thin list stream.
    let thin = ThinFrame::new();
    let mut words = Vec::with_capacity(1 << 18);
    thin.encode(&mut words);
    let walked = mb::thin::walk(&words).expect("the stream walks to its end");
    assert_eq!((walked.0, walked.1), (thin.calls(), thin.arg_words()));
    assert_eq!(mb::thin::word_float(mb::thin::float_word(-1440.25)), -1440.25);
    let encoded_len = words.len();
    out.push(bench("thin_encode", thin.calls() as usize, iters, || {
        thin.encode(&mut words);
        words.len()
    }, |&n| assert_eq!(n, encoded_len)));
    out.push(bench("thin_walk", thin.calls() as usize, iters, || mb::thin::walk(&words), |r| {
        assert_eq!(r.as_ref(), Some(&walked), "deterministic");
    }));
    assert_eq!(mb::thin::walk(&words[..words.len() - 2]), None, "a stream cut inside a call is caught");

    // Descriptor records.
    let views = constant_views(&mut rng);
    let whole = views.iter().filter(|v| v.2).count();
    out.push(bench("descriptor_constant_records", views.len(), iters, || {
        let mut n = 0usize;
        for &(address, size, fits) in &views {
            match mb::constant_round_trip(black_box(address), black_box(size)) {
                Some(back) => {
                    assert!(fits && back == (address, size), "{address:#x} {size} came back as {back:?}");
                    n += 1;
                }
                None => assert!(!fits, "{address:#x} {size} should be named whole"),
            }
        }
        n
    }, |&n| assert_eq!(n, whole)));
    let ranges = changed_ranges(&mut rng);
    let expected: u64 = ranges
        .iter()
        .map(|&(from, end)| {
            let first = (from - START) as u64 / STEP;
            let last = ((end - START) as u64).div_ceil(STEP).min(u64::from(COUNT));
            last.saturating_sub(first)
        })
        .sum();
    out.push(bench("descriptor_changed_slots", ranges.len(), iters, || {
        ranges
            .iter()
            .map(|&(from, end)| {
                let r = mb::changed_slots(black_box(from), end, START, STEP, COUNT);
                r.end - r.start
            })
            .sum::<u64>()
    }, |&n| assert_eq!(n, expected)));

    // Report.
    println!("\nvictory-gpu cpu_microbench: {iters} samples each, {} build", if cfg!(debug_assertions) { "debug" } else { "optimized" });
    println!("{:<30} {:>8} {:>12} {:>12} {:>12} {:>8} {:>10}", "workload", "items", "median us", "p95 us", "min us", "noise%", "ns/item");
    for m in &out {
        println!(
            "{:<30} {:>8} {:>12.1} {:>12.1} {:>12.1} {:>8.2} {:>10.2}",
            m.name,
            m.items,
            m.median(),
            m.p95(),
            m.min(),
            m.noise_pct(),
            m.ns_per_item()
        );
    }
    let report = json(&out, iters);
    println!("CPU_MICROBENCH_JSON {}", report.replace('\n', ""));
    if let Ok(path) = std::env::var("VICTORY_BENCH_OUT") {
        std::fs::write(&path, &report).unwrap_or_else(|e| panic!("VICTORY_BENCH_OUT={path}: {e}"));
        println!("report written to {path}");
    }

    let mut failures = Vec::new();
    if let Ok(path) = std::env::var("VICTORY_BENCH_BASELINE") {
        let baseline = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("VICTORY_BENCH_BASELINE={path}: {e}"));
        let limit = env_num("VICTORY_BENCH_MAX_REGRESS_PCT", 10.0);
        for m in &out {
            let Some(was) = baseline_median(&baseline, m.name) else {
                println!("  {}: not in the baseline", m.name);
                continue;
            };
            let change = (m.median() / was - 1.0) * 100.0;
            println!("  {:<30} {:>10.1} -> {:>10.1} us ({change:+.1}%)", m.name, was, m.median());
            if change > limit {
                failures.push(format!("{} is {change:.1}% slower than the baseline (limit {limit}%)", m.name));
            }
        }
    }
    if std::env::var("VICTORY_BENCH_STRICT").is_ok_and(|v| v == "1") {
        let limit = env_num("VICTORY_BENCH_NOISE_PCT", 2.0);
        for m in out.iter().filter(|m| m.noise_pct() > limit) {
            failures.push(format!("{} is noisy: {:.2}% (limit {limit}%)", m.name, m.noise_pct()));
        }
    }
    println!("total {:.0} ms", started.elapsed().as_secs_f64() * 1000.0);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
