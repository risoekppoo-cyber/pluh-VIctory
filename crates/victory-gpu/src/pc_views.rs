//! Which resources a named pipeline's draws and dispatches read from the PC's
//! memory (diagnostics): `VICTORY_PC_VIEWS=<hash>[,<hash>...]`, the hashes
//! the log names a host pipeline's stages by (`[compute 0123456789abcdef]`:
//! the first 8 bytes of each container's BLAKE3, our own identifier). Unset,
//! nothing is done but one load of a flag.
//!
//! At the first draw or dispatch of such a pipeline that binds (`draw.rs`
//! `State::bind`, its end), once per pipeline per run, by the name the log
//! gives it: one line for each resource bound at an entry of a descriptor
//! table its shaders read, or at a root view, that lies in a heap of the PC's
//! memory; then one line of counts, in which those and the ones in the card's
//! memory add up to all that is bound:
//!
//! ```text
//! pc view: [compute 0123456789abcdef] compute table 2 +8 (heap slot 1032) srv: window, 4194304 bytes, custom heap, pool L0: "title memory 0x2a0000000+0x400000"
//! pc views: [compute 0123456789abcdef]: 9 bound: 2 in the PC's memory (the lines before), 6 in the card's, 0 reserved (no heap told), 1 with nothing bound
//! ```
//!
//! Where a resource lies is D3D12's own answer (`GetHeapProperties`): upload
//! and read-back heaps, and custom heaps of pool L0 (those opened over title
//! memory too), are the PC's memory; default heaps, custom heaps of pool L1
//! and GPU upload heaps the card's. A reserved resource has no heap of its own
//! to tell (ours are tiled textures in default heaps): counted apart.
//!
//! What a resource is, its kind, is told by the name its maker gives it
//! (`crate::host::name`), kept on it as private data while the switch is set
//! ([`keep_name`]):
//! - `window`: `title memory <start>+<len>` (`shadow.rs`: a window of title
//!   memory outside buffers, or a copy found by address). In the PC's memory
//!   it has no card side: past `VICTORY_CARD_WINDOWS_MB` (1024 by default),
//!   or for a copy by address past `VICTORY_MEMORY_CARD_MB`.
//! - `staging`: `staging of textures` (`pool.rs`).
//! - `scratch`: `list scratch` (a list's scratch chunks), and a root constant
//!   buffer the host copied into scratch for its alignment (`draw.rs`
//!   `root_view`), which has no resource to ask: told by that.
//! - `strides table`: `element strides by view heap slot` (`descriptor/host.rs`).
//! - `other`: any other name, shown with it (a title buffer's copy without a
//!   card side, a view's own copy, title memory in place, our tables of
//!   memory by address), or none.
//!
//! Not looked at: vertex and index buffers, targets, and the views a shader
//! picks from the heap by an index it computes (the strides table being bound
//! says that it does).
#![allow(dead_code)] // `wanted`/`made`/`note` wired in Wave 8 draw.rs by @integrator

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{GUID, Interface};

use crate::pipeline::host::{HostPipeline, Stage};

/// The private data a resource's name is kept as.
const NAME: GUID = GUID::from_u128(0x5e2a_91c4_7d3b_4f06_8a1e_c4b7_0d29_6f53);

/// The hashes of the switch, in lower case.
fn parse(value: Option<&str>) -> Vec<String> {
    value
        .unwrap_or_default()
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect()
}

fn list() -> &'static [String] {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    LIST.get_or_init(|| parse(std::env::var("VICTORY_PC_VIEWS").ok().as_deref()))
}

/// Tests that keep names.
#[cfg(test)]
static FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the switch names any pipeline.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if FORCED.load(std::sync::atomic::Ordering::Relaxed) {
        return true;
    }
    !list().is_empty()
}

/// For [`crate::host::name`]: with the switch set, `object`'s name (if it is
/// a resource) is kept on it; the name, for the naming that follows.
pub(crate) fn keep_name<I: Interface, F: FnOnce() -> String>(object: &I, text: F) -> impl FnOnce() -> String + use<I, F> {
    keep_name_when(on(), object, text)
}

fn keep_name_when<I: Interface, F: FnOnce() -> String>(on: bool, object: &I, text: F) -> impl FnOnce() -> String + use<I, F> {
    let mut later = Some(text);
    let mut now = None;
    if on && let Ok(resource) = object.cast::<ID3D12Resource>() {
        let text = later.take().map(|f| f()).unwrap_or_default();
        // SAFETY: a live resource; the data is copied.
        let _ = unsafe { resource.SetPrivateData(&NAME, text.len() as u32, Some(text.as_ptr().cast())) };
        now = Some(text);
    }
    move || match (now, later) {
        (Some(text), _) => text,
        (None, Some(f)) => f(),
        (None, None) => String::new(),
    }
}

/// The name kept on `resource`, if one is.
fn name_of(resource: &ID3D12Resource) -> Option<String> {
    let mut size = 0u32;
    // SAFETY: a live resource; without a buffer the call gives the size.
    unsafe { resource.GetPrivateData(&NAME, &mut size, None) }.ok()?;
    let mut bytes = vec![0u8; size as usize];
    // SAFETY: as above, into a buffer of that size.
    unsafe { resource.GetPrivateData(&NAME, &mut size, Some(bytes.as_mut_ptr().cast())) }.ok()?;
    bytes.truncate(size as usize);
    String::from_utf8(bytes).ok()
}

/// The kind of a resource of ours by its name (see the module's).
fn kind(name: Option<&str>) -> &'static str {
    let Some(name) = name else {
        return "other";
    };
    if name.starts_with("list scratch") {
        "scratch"
    } else if name.starts_with("staging of textures") {
        "staging"
    } else if name.starts_with("element strides by view heap slot") {
        "strides table"
    } else if name.starts_with("title memory 0x") && !name.ends_with(" in place") {
        "window"
    } else {
        "other"
    }
}

/// Where a resource lies.
#[derive(Debug, PartialEq, Eq)]
enum Lies {
    /// In the PC's memory, in a heap of this description.
    Pc(&'static str),
    Card,
    /// A reserved resource: no heap of its own.
    Reserved,
}

fn lies(resource: &ID3D12Resource) -> Lies {
    let mut props = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: a live resource; the call writes the properties.
    if unsafe { resource.GetHeapProperties(Some(&mut props), None) }.is_err() {
        return Lies::Reserved;
    }
    match props.Type {
        D3D12_HEAP_TYPE_UPLOAD => Lies::Pc("upload heap"),
        D3D12_HEAP_TYPE_READBACK => Lies::Pc("read-back heap"),
        D3D12_HEAP_TYPE_CUSTOM if props.MemoryPoolPreference == D3D12_MEMORY_POOL_L0 => Lies::Pc("custom heap, pool L0"),
        _ => Lies::Card,
    }
}

/// What a draw or dispatch has bound at a place.
pub(crate) enum What {
    Resource(ID3D12Resource),
    /// A root constant buffer copied into the list's scratch (upload memory)
    /// for its alignment: so many bytes.
    Scratch(u64),
    /// A null view, a slot not made, or a root argument not set.
    Nothing,
}

/// A binding: where (`compute table 2 +8 (heap slot 1032) srv`, `pixel root
/// 3 (parameter 5) cbv`), and what.
pub(crate) struct Bound {
    pub(crate) at: String,
    pub(crate) what: What,
}

/// Whether `list` names one of the stages' `hashes`.
fn names<'a>(list: &[String], mut hashes: impl Iterator<Item = &'a str>) -> bool {
    hashes.any(|hash| list.iter().any(|h| h.eq_ignore_ascii_case(hash)))
}

/// The pipelines reported, by the name the log gives them.
static DONE: Mutex<Option<HashSet<String>>> = Mutex::new(None);

fn done(name: &str) -> bool {
    DONE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|d| d.contains(name))
}

/// Whether `p`'s bindings are to be reported: the switch names it and it was
/// not yet.
pub(crate) fn wanted(p: &HostPipeline) -> bool {
    on() && names(list(), p.stages.iter().map(|s| s.shader.hash.as_str())) && !done(&p.name)
}

/// For [`wanted`] pipelines, in `State::bind`: the descriptor tables `bind`
/// made afresh for `stage` of `p` (root parameter, bytes into the view heap),
/// by the stage's number.
pub(crate) fn made(out: &mut Vec<(usize, u8, u32)>, p: &HostPipeline, stage: &Stage, made: &[(u8, u32)]) {
    if !on() {
        return;
    }
    let i = p.stages.iter().position(|s| std::ptr::eq(s, stage)).unwrap_or(usize::MAX);
    out.extend(made.iter().map(|&(slot, start)| (i, slot, start)));
}

/// Logs the lines of `bound` for `p` ([`report`]).
pub(crate) fn note(p: &HostPipeline, bound: &[Bound]) {
    report(&p.name, bound);
}

/// The lines for the pipeline the log names `pipeline`, logged; `None` if it
/// was reported already.
fn report(pipeline: &str, bound: &[Bound]) -> Option<Vec<String>> {
    if !DONE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashSet::new).insert(pipeline.to_owned()) {
        return None;
    }
    let mut lines = Vec::new();
    let [mut card, mut reserved, mut nothing] = [0usize; 3];
    for b in bound {
        let (kind, bytes, heap, name) = match &b.what {
            What::Nothing => {
                nothing += 1;
                continue;
            }
            What::Scratch(len) => (
                "scratch",
                format!("{len} bytes"),
                "upload heap",
                Some("a root constant buffer copied for its alignment".to_owned()),
            ),
            What::Resource(r) => {
                let heap = match lies(r) {
                    Lies::Pc(heap) => heap,
                    Lies::Card => {
                        card += 1;
                        continue;
                    }
                    Lies::Reserved => {
                        reserved += 1;
                        continue;
                    }
                };
                let name = name_of(r);
                // SAFETY: a live resource.
                let d = unsafe { r.GetDesc() };
                let bytes = if d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                    format!("{} bytes", d.Width)
                } else {
                    format!("a {}x{}x{} texture", d.Width, d.Height, d.DepthOrArraySize)
                };
                (kind(name.as_deref()), bytes, heap, name)
            }
        };
        let name = name.map(|n| format!(": \"{n}\"")).unwrap_or_default();
        lines.push(format!("pc view: {pipeline} {}: {kind}, {bytes}, {heap}{name}", b.at));
    }
    let pc = lines.len();
    lines.push(format!(
        "pc views: {pipeline}: {} bound: {pc} in the PC's memory (the lines before), {card} in the card's, \
         {reserved} reserved (no heap told), {nothing} with nothing bound",
        bound.len()
    ));
    let frame = crate::frame::current();
    for line in &lines {
        tracing::info!(frame, "{line}");
    }
    Some(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without the switch (or with nothing in it) no pipeline is wanted, and a
    /// name is neither made nor kept: nothing is logged.
    #[test]
    fn off_nothing_is_wanted_or_kept() {
        for value in [None, Some(""), Some(" , ,")] {
            assert!(parse(value).is_empty(), "{value:?}");
        }
        assert_eq!(parse(Some(" 0123456789ABCDEF ,fedcba9876543210")), ["0123456789abcdef", "fedcba9876543210"]);
        if std::env::var_os("VICTORY_PC_VIEWS").is_none() {
            assert!(list().is_empty());
        }
        let hash = || ["0123456789abcdef"].into_iter();
        assert!(!names(&[], hash()));
        assert!(names(&parse(Some("0123456789ABCDEF")), hash()));
        assert!(!names(&parse(Some("fedcba9876543210")), hash()));
        if !(cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP")) {
            eprintln!("SKIPPED the name half of off_nothing_is_wanted_or_kept: the software adapter only");
            return;
        }
        let Some(host) = crate::host::host() else {
            eprintln!("SKIPPED the name half of off_nothing_is_wanted_or_kept: no host GPU");
            return;
        };
        let (buffer, _) = host.upload_buffer(4096).expect("an upload buffer");
        let asked = std::cell::Cell::new(0);
        let text = keep_name_when(false, &buffer, || {
            asked.set(asked.get() + 1);
            "list scratch".to_owned()
        });
        assert_eq!(asked.get(), 0, "the name was made with the switch off");
        assert_eq!(text(), "list scratch");
        assert_eq!(name_of(&buffer), None, "a name was kept with the switch off");
    }

    /// The kinds by the names our makers give.
    #[test]
    fn kinds_by_the_makers_names() {
        assert_eq!(kind(Some("list scratch")), "scratch");
        assert_eq!(kind(Some("list scratch 0x401000")), "scratch");
        assert_eq!(kind(Some("staging of textures (a block)")), "staging");
        assert_eq!(kind(Some("element strides by view heap slot")), "strides table");
        assert_eq!(kind(Some("title memory 0x2a0000000+0x400000")), "window");
        assert_eq!(kind(Some("title memory 0x2a0000000+0x10000 by address")), "window");
        assert_eq!(kind(Some("title memory 0x2a0000000+0x10000 in place")), "other");
        assert_eq!(kind(Some("title memory by address: directory")), "other");
        assert_eq!(kind(Some("title buffer 0x2a0000000+0x10000")), "other");
        assert_eq!(kind(None), "other");
    }

    /// On: a dispatch's bindings, one resource in each kind of heap (made by
    /// our makers, or named as they name them), are each named with their
    /// kind, size and heap, where they are bound, once; those in the card's
    /// memory, the reserved and the empty places are counted, and the counts
    /// add up to all that is bound.
    #[test]
    fn on_each_kind_is_named_once() {
        if !(cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP")) {
            eprintln!("SKIPPED on_each_kind_is_named_once: the software adapter only (VICTORY_WARP=1 VICTORY_D3D12_WARP=1, diagnostics)");
            return;
        }
        let Some(host) = crate::host::host() else {
            eprintln!("SKIPPED on_each_kind_is_named_once: no host GPU");
            return;
        };
        FORCED.store(true, std::sync::atomic::Ordering::Relaxed);
        // Past a chunk's size: a buffer of its own, which the list makes and names.
        let list = host.new_list().expect("a host list");
        let scratch_len = (4u64 << 20) + 4096;
        let (scratch, _, _) = list.scratch_held(scratch_len).expect("list scratch");
        list.close();
        let heap = crate::descriptor::host::HostHeap::new(false, 4).expect("a view heap");
        let strides = heap.strides_buffer().expect("its strides table").clone();
        // SAFETY: a live buffer.
        let strides_len = unsafe { strides.GetDesc() }.Width;
        let named = |(buffer, _): (ID3D12Resource, *mut u8), name: &'static str| {
            crate::host::name(&buffer, || name.to_owned());
            buffer
        };
        let staging = named(host.upload_buffer(1 << 16).expect("upload"), "staging of textures (a block)");
        let window = named(host.shared_buffer_now(4 << 20).expect("shared"), "title memory 0x2a0000000+0x400000");
        let copy = named(host.shared_buffer_now(1 << 16).expect("shared"), "title buffer 0x2b0000000+0x10000");
        let read_back = host.read_back_buffer(256).expect("read-back");
        let card = host.uav_buffer(1 << 16).expect("default");
        let at = |at: &str, what: What| Bound { at: at.to_owned(), what };
        let bound = [
            at("compute table 0 +0 (heap slot 0) srv", What::Resource(window)),
            at("compute table 0 +8 (heap slot 1) srv", What::Resource(staging)),
            at("compute table 1 +0 (heap slot 2) cbv", What::Resource(scratch)),
            at("compute root 3 (parameter 1) cbv", What::Scratch(256)),
            at("compute root 255 (parameter 2) srv", What::Resource(strides)),
            at("compute root 4 (parameter 3) uav", What::Resource(copy)),
            at("compute table 0 +16 (heap slot 3) uav", What::Resource(read_back)),
            at("compute table 0 +24 (heap slot 4) uav", What::Resource(card)),
            at("compute table 0 +32 (heap slot 5) srv", What::Nothing),
        ];
        let name = "[compute pc-views-test-0001]";
        let lines = report(name, &bound).expect("the first report");
        let p = |rest: &str| format!("pc view: {name} {rest}");
        let expected = [
            p("compute table 0 +0 (heap slot 0) srv: window, 4194304 bytes, custom heap, pool L0: \"title memory 0x2a0000000+0x400000\""),
            p("compute table 0 +8 (heap slot 1) srv: staging, 65536 bytes, upload heap: \"staging of textures (a block)\""),
            p(&format!("compute table 1 +0 (heap slot 2) cbv: scratch, {scratch_len} bytes, upload heap: \"list scratch {scratch_len:#x}\"")),
            p("compute root 3 (parameter 1) cbv: scratch, 256 bytes, upload heap: \"a root constant buffer copied for its alignment\""),
            p(&format!(
                "compute root 255 (parameter 2) srv: strides table, {strides_len} bytes, upload heap: \"element strides by view heap slot\""
            )),
            p("compute root 4 (parameter 3) uav: other, 65536 bytes, custom heap, pool L0: \"title buffer 0x2b0000000+0x10000\""),
            p("compute table 0 +16 (heap slot 3) uav: other, 256 bytes, read-back heap"),
            format!(
                "pc views: {name}: 9 bound: 7 in the PC's memory (the lines before), 1 in the card's, 0 reserved (no heap told), \
                 1 with nothing bound"
            ),
        ];
        assert_eq!(lines, expected);
        assert!(report(name, &bound).is_none(), "a pipeline is reported once");
    }
}
