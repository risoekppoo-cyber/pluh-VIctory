//! Which programs make NaNs and infinities (`VICTORY_NAN_METER=1`, a
//! meter; `victory_shader::emit::switches::nan_meter`). The translator makes
//! every float a pixel program exports to a float colour target, and every
//! float a program stores through a typed view, count itself before any
//! guard when it is a NaN or an infinity: an atomic add to the program's
//! four dwords in a buffer of ours the CPU maps
//! (`victory_shader::emit::SLOT_NAN`). Each title pipeline gets its place on
//! first use (`victory_shader::emit::USER_NAN_SLOT`); the frame lines read
//! and clear the counts. With `VICTORY_NAN_ORIGIN=<hash>[,...]` the programs
//! named also count, per instruction, the NaNs their vector ALU makes. What
//! the programs compute is unchanged.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use victory_shader::emit::{NAN_BYTES, NAN_ORIGIN_DWORDS, NAN_ORIGINS, NAN_SLOTS};
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

/// `VICTORY_NAN_METER=1` (the translator reads the same switch).
pub(crate) fn on() -> bool {
    victory_shader::emit::switches::nan_meter()
}

struct Counts {
    _buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: a free-threaded object and its mapping.
unsafe impl Send for Counts {}
// SAFETY: as above.
unsafe impl Sync for Counts {}

fn counts() -> Option<&'static Counts> {
    static MADE: OnceLock<Option<Counts>> = OnceLock::new();
    MADE.get_or_init(|| {
        if !on() {
            return None;
        }
        let host = crate::host::host()?;
        let (buffer, data) = host.shared_buffer(u64::from(NAN_BYTES))?;
        // SAFETY: a fresh mapping of that many bytes.
        unsafe { std::ptr::write_bytes(data, 0, NAN_BYTES as usize) };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        tracing::info!("NaN meter on (VICTORY_NAN_METER=1): NaNs and infinities counted per program where they are stored");
        Some(Counts { _buffer: buffer, data: data as usize, gpu })
    })
    .as_ref()
}

/// Where the programs count (its GPU address), for the root UAV.
pub(crate) fn address() -> Option<u64> {
    counts().map(|c| c.gpu)
}

/// Places by title pipeline, and their names.
static PLACES: Mutex<Option<(HashMap<usize, u32>, Vec<String>)>> = Mutex::new(None);

/// The place of title pipeline `pipeline` (named by `name`). Past the
/// places there are, every pipeline counts in the last one.
pub(crate) fn slot(pipeline: usize, name: impl FnOnce() -> String) -> u32 {
    let mut places = PLACES.lock().unwrap_or_else(|e| e.into_inner());
    let (by, names) = places.get_or_insert_with(|| (HashMap::new(), Vec::new()));
    if let Some(&at) = by.get(&pipeline) {
        return at;
    }
    let at = place(names.len());
    if names.len() < NAN_SLOTS as usize - 1 {
        names.push(name());
    } else if names.len() == NAN_SLOTS as usize - 1 {
        names.push("(the pipelines past the meter's places)".into());
    }
    by.insert(pipeline, at);
    at
}

/// The place of the pipeline met `n`-th. Pure, for testing.
fn place(n: usize) -> u32 {
    (n as u32).min(NAN_SLOTS - 1)
}

/// A program's four counts as a line, `None` when all are 0. Pure, for
/// testing.
fn row(name: &str, v: [u32; 4], frames: f64) -> Option<(u64, String)> {
    if v == [0; 4] {
        return None;
    }
    let f = frames.max(1.0);
    Some((
        u64::from(v[0]) + u64::from(v[1]) + u64::from(v[3]),
        format!(
            "{} (stores of float results: NaN {:.1} inf {:.1}; stores of integer or unknown-origin values with such bits {:.1}; colour exports {:.1})",
            name.chars().take(140).collect::<String>(),
            f64::from(v[0]) / f,
            f64::from(v[1]) / f,
            f64::from(v[2]) / f,
            f64::from(v[3]) / f
        ),
    ))
}

/// For the frame lines: the programs with counts since the last line.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let Some(c) = counts() else { return };
    let names: Vec<String> = PLACES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|p| p.1.clone()).unwrap_or_default();
    let mut rows = Vec::new();
    let mut all = [0u64; 4];
    for (i, name) in names.iter().enumerate() {
        // SAFETY: inside the mapping; the card may add while this reads and
        // clears (a count lost to the race goes to the next line or nowhere).
        let v: [u32; 4] = unsafe {
            let at = (c.data as *mut u32).add(i * 4);
            let v = [at.read_volatile(), at.add(1).read_volatile(), at.add(2).read_volatile(), at.add(3).read_volatile()];
            if v != [0; 4] {
                std::ptr::write_bytes(at, 0, 4);
            }
            v
        };
        for (a, x) in all.iter_mut().zip(v) {
            *a += u64::from(x);
        }
        rows.extend(row(name, v, frames));
    }
    origins(c, frames);
    if rows.is_empty() {
        return;
    }
    rows.sort_by_key(|a| std::cmp::Reverse(a.0));
    let f = frames.max(1.0);
    tracing::info!(
        "NaNs and infinities per frame (VICTORY_NAN_METER): stores of float results NaN {:.1} inf {:.1}; stores of integer or unknown-origin values with such bits {:.1}; colour exports {:.1}; by {} pipelines; the most: {}",
        all[0] as f64 / f,
        all[1] as f64 / f,
        all[2] as f64 / f,
        all[3] as f64 / f,
        rows.len(),
        rows.iter().take(12).map(|r| r.1.as_str()).collect::<Vec<_>>().join("; ")
    );
}

/// (`VICTORY_NAN_ORIGIN`) Per program named there: the instructions whose
/// float results were NaN, by byte offset in its code, the first first.
fn origins(c: &Counts, frames: f64) {
    for k in 0..NAN_ORIGINS as usize {
        let mut hits = Vec::new();
        for d in 0..NAN_ORIGIN_DWORDS as usize {
            // SAFETY: inside the mapping (after the programs' counts).
            let n = unsafe {
                let at = (c.data as *mut u32).add(NAN_SLOTS as usize * 4 + k * NAN_ORIGIN_DWORDS as usize + d);
                let n = at.read_volatile();
                if n != 0 {
                    at.write_volatile(0);
                }
                n
            };
            if n != 0 {
                hits.push((d * 4, n));
            }
        }
        if hits.is_empty() {
            continue;
        }
        let text: Vec<String> = hits.iter().take(24).map(|(at, n)| format!("{at:#06x}: {:.1}", f64::from(*n) / frames.max(1.0))).collect();
        tracing::info!(
            "NaN origins per frame of the program VICTORY_NAN_ORIGIN names {k}-th (byte offset in its code: NaN results; the first is where they start): {}",
            text.join(", ")
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn places_end_at_the_last_and_rows_say_the_counts_per_frame() {
        assert_eq!(super::place(0), 0);
        assert_eq!(super::place(usize::MAX), super::NAN_SLOTS - 1);
        assert_eq!(super::row("p", [0; 4], 2.0), None);
        let (sum, text) = super::row("p", [4, 2, 6, 8], 2.0).unwrap();
        assert_eq!(sum, 14);
        assert!(text.starts_with("p (stores of float results: NaN 2.0 inf 1.0;"), "{text}");
        assert!(text.ends_with("with such bits 3.0; colour exports 4.0)"), "{text}");
    }
}
