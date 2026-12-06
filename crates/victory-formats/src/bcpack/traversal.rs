//! The world-traversal streaming benchmark: the BCPack unpacking a frame of
//! walking asks for, at the rate the gameplay logs measured, on the kinds of
//! processor a slow PC has.
//!
//! `cargo test --release -p victory-formats traversal_streaming -- --ignored --nocapture --test-threads 1`
//!
//! What it takes from the logs (Fidelity preset, a walk in
//! `victory-pluh-play-20261203-002409`): textures picked by index uploaded
//! 717 to 1,459 MB in a five-second window while walking (the
//! `uploaded since the start` counter of `victory_gpu::draw`), so a frame at
//! 30 fps streams up to 1,459 / 5 / 30 = 9.7 MB of BC blocks
//! (`VICTORY_BENCH_MB`). Requests are 64 KiB of blocks, a tile of a texture
//! with levels on demand. The streams are synthetic (no game data) against
//! the shipped tables, whose models give them the title's symbol statistics.
//! The logs do not say which BC formats stream, so each is timed alone and
//! the frame's figure takes an assumed mix by bytes ([`MIX`]).
//!
//! Regimes (the dstorage helpers are a quarter of the processors, 1 to 4):
//! - `slow PC`: no AVX-512 (lanes one step at a time, as before), 4 cores,
//!   so one helper;
//! - `slow PC, VICTORY_BCPACK_FAST=1`: the same with the switch on (AVX2
//!   lanes, quick BC7 blocks);
//! - `one core`: no helper, both ways;
//! - `AVX-512`: the way processors that have it take, for reference.

use super::fast::{Way, unpack_with};
use super::*;

/// The assumed share of each format in a frame's bytes: colour (BC7, BC1),
/// normals (BC5), masks and heights (BC4, BC3), sky and emissive (BC6H).
const MIX: [(u8, f64); 6] = [
    (7, 0.35),
    (1, 0.20),
    (5, 0.20),
    (4, 0.10),
    (3, 0.10),
    (6, 0.05),
];

/// Bytes of BC blocks a request unpacks.
const REQUEST: usize = 64 << 10;

struct Request {
    bc: u8,
    src: Vec<u8>,
    out: usize,
}

/// Requests of format `bc` holding `bytes` of blocks between them.
fn requests(t: &Tables, bc: u8, bytes: f64, seed: u64) -> Vec<Request> {
    let (_, _, block) = synth::layout(bc);
    let n = (bytes / REQUEST as f64).ceil().max(1.0) as usize;
    (0..n)
        .map(|k| {
            let (src, _) = synth::stream(t, bc, REQUEST / block, seed + k as u64);
            Request {
                bc,
                src,
                out: REQUEST,
            }
        })
        .collect()
}

/// The best of `runs` timings of unpacking every request, in ms.
fn time(
    t: &Tables,
    list: &[Request],
    (way, quick): (Way, bool),
    pool: Option<&Pool>,
    runs: usize,
) -> f64 {
    let mut dst = vec![0u8; REQUEST];
    let mut once = || {
        let started = std::time::Instant::now();
        for r in list {
            unpack_with(
                r.bc,
                std::hint::black_box(&r.src),
                &mut dst[..r.out],
                t,
                pool,
                way,
                quick,
            )
            .unwrap();
        }
        started.elapsed().as_secs_f64() * 1e3
    };
    once();
    let times: Vec<f64> = (0..runs).map(|_| once()).collect();
    times.into_iter().fold(f64::INFINITY, f64::min)
}

/// The best of `runs` timings of the lanes alone of every request, in ms.
fn time_lanes(t: &Tables, list: &[Request], way: Way, runs: usize) -> f64 {
    let once = || {
        let started = std::time::Instant::now();
        for r in list {
            let (widths, per, block) = synth::layout(r.bc);
            let blocks = r.out / block;
            let mut records = vec![0u8; blocks * widths.len() * per];
            let src = std::hint::black_box(&r.src);
            match way {
                Way::Avx2 => super::avx2::lanes(t, widths, per, blocks, src, &mut records)
                    .unwrap()
                    .unwrap(),
                _ => {
                    let mut next = src.iter().copied();
                    lanes(t, widths, per, blocks, |_| next.next(), &mut records).unwrap();
                }
            }
        }
        started.elapsed().as_secs_f64() * 1e3
    };
    once();
    let times: Vec<f64> = (0..runs).map(|_| once()).collect();
    times.into_iter().fold(f64::INFINITY, f64::min)
}

#[test]
#[ignore = "benchmark"]
fn traversal_streaming() {
    let mb: f64 = std::env::var("VICTORY_BENCH_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1459.0 / 5.0 / 30.0);
    let runs: usize = std::env::var("VICTORY_BENCH_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9);
    let t = Tables::builtin().unwrap();
    let helper = Pool::new(1, "traversal bench", || {});
    let before = (Way::One, false);
    let after = (Way::Avx2, true);
    let regimes: [(&str, (Way, bool), Option<&Pool>); 6] = [
        ("slow PC (4 cores, no AVX-512)", before, Some(&helper)),
        ("slow PC, VICTORY_BCPACK_FAST=1", after, Some(&helper)),
        ("one core, no AVX-512", before, None),
        ("one core, VICTORY_BCPACK_FAST=1", after, None),
        ("AVX-512", (Way::Wide, false), Some(&helper)),
        (
            "AVX-512, VICTORY_BCPACK_FAST=1",
            (Way::Wide, true),
            Some(&helper),
        ),
    ];
    let bytes = mb * 1e6;
    println!(
        "a frame of walking: {mb:.2} MB of BC blocks in requests of {} KiB, best of {runs} runs (other programs share the processor)",
        REQUEST >> 10
    );
    let mut frame = [0f64; 6];
    let mut stages = [0f64; 4];
    for (bc, share) in MIX {
        let list = requests(&t, bc, bytes * share, 0x7a5e + u64::from(bc) * 1000);
        let one = time_lanes(&t, &list, Way::One, runs);
        let avx2 = time_lanes(&t, &list, Way::Avx2, runs);
        let whole = time(&t, &list, before, None, runs);
        let quick = time(&t, &list, (Way::One, true), None, runs);
        stages[0] += one;
        stages[1] += avx2;
        stages[2] += whole - one;
        stages[3] += quick - one;
        println!(
            "BC{bc} stages on one core: lanes {one:.2} ms one at a time, {avx2:.2} ms on AVX2; blocks {:.2} ms, {:.2} ms quick",
            whole - one,
            quick - one
        );
        let mut line = format!(
            "BC{bc} ({:>2.0} %, {:>3} requests):",
            share * 100.0,
            list.len()
        );
        for (i, &(_, way, pool)) in regimes.iter().enumerate() {
            let ms = time(&t, &list, way, pool, runs);
            frame[i] += ms;
            line += &format!(" {ms:7.2} ms");
        }
        println!("{line}");
    }
    println!("the frame, per regime (ms of unpacking for 33.3 ms of walking):");
    for (i, (name, _, _)) in regimes.iter().enumerate() {
        println!(
            "  {name:<34} {:7.2} ms ({:5.1} MB/s)",
            frame[i],
            mb / frame[i] * 1e3
        );
    }
    println!(
        "stages on one core: lanes one at a time {:.2} ms, on AVX2 {:.2} ms; blocks (resolving and packing) {:.2} ms, quick {:.2} ms",
        stages[0], stages[1], stages[2], stages[3]
    );
    let cut = |before: f64, after: f64| (1.0 - after / before) * 100.0;
    println!(
        "cut with VICTORY_BCPACK_FAST=1: slow PC {:.1} %, one core {:.1} %",
        cut(frame[0], frame[1]),
        cut(frame[2], frame[3])
    );
}
