//! Opt-in 1-frame metadata-only pass-graph JSON dumper (`VICTORY_DUMP_GRAPH=<path>`).
//!
//! Emits exact `schema_version: 1` JSON consumed directly by external
//! pass-graph viewers (`frame_graph_viewer.py`)
//! with zero GPU readbacks (< 50 ms CPU overhead) and zero overhead when disabled.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Configuration parsed once from `VICTORY_DUMP_GRAPH`, `VICTORY_DUMP_GRAPH_FRAME`,
/// `VICTORY_DUMP_GRAPH_ARM_FILE`, and `VICTORY_DUMP_GRAPH_MIN_CMDS`.
struct Config {
    path: PathBuf,
    /// Optional 1-indexed Present frame number to flush on (exact frame mode).
    target_frame: Option<u64>,
    /// Optional arm-file path: stay zero-cost until the harness creates this file,
    /// then capture the next frame with at least `min_cmds` recorded commands.
    arm_file: Option<PathBuf>,
    /// Minimum recorded commands required before flushing an auto/armed capture
    /// (default `200` when `VICTORY_DUMP_GRAPH_FRAME` is unset so boot frames are skipped).
    min_cmds: usize,
}

fn config() -> Option<&'static Config> {
    static CFG: OnceLock<Option<Config>> = OnceLock::new();
    CFG.get_or_init(|| {
        let raw = std::env::var_os("VICTORY_DUMP_GRAPH")?;
        if raw.is_empty() {
            return None;
        }
        let target_frame = std::env::var("VICTORY_DUMP_GRAPH_FRAME")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .map(|n| n.max(1));
        let arm_file = std::env::var_os("VICTORY_DUMP_GRAPH_ARM_FILE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let default_min = if target_frame.is_some() { 0 } else { 200 };
        let min_cmds = std::env::var("VICTORY_DUMP_GRAPH_MIN_CMDS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(default_min);
        if arm_file.is_none() && (target_frame.is_none() || target_frame == Some(1)) {
            CAPTURING.store(true, Ordering::Release);
        }
        let path = PathBuf::from(raw);
        tracing::info!(
            path = %path.display(),
            ?target_frame,
            arm_file = arm_file.as_ref().map(|p| p.display().to_string()),
            min_cmds,
            "VICTORY_DUMP_GRAPH armed (metadata-only schema_version=1)"
        );
        Some(Config {
            path,
            target_frame,
            arm_file,
            min_cmds,
        })
    })
    .as_ref()
}

static CAPTURING: AtomicBool = AtomicBool::new(false);
static WRITTEN: AtomicBool = AtomicBool::new(false);

/// Whether `VICTORY_DUMP_GRAPH` was configured at startup.
#[inline]
pub(crate) fn on() -> bool {
    config().is_some()
}

/// Fast-path check for hot draw/dispatch sites: true only during the single target frame.
#[inline]
pub(crate) fn active() -> bool {
    let _ = config();
    CAPTURING.load(Ordering::Relaxed)
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ResourceRef {
    pub(crate) slot: Option<String>,
    pub(crate) slot_index: Option<u32>,
    pub(crate) kind: Option<&'static str>,
    pub(crate) resource: String,
    pub(crate) va: Option<String>,
    pub(crate) name: Option<String>,
    pub(crate) dimensions: Option<String>,
    pub(crate) dxgi_format: Option<u32>,
    pub(crate) size_bytes: Option<u64>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ShadersRef {
    pub(crate) vs: Option<String>,
    pub(crate) ms: Option<String>,
    pub(crate) ps: Option<String>,
    pub(crate) cs: Option<String>,
    pub(crate) gs: Option<String>,
    pub(crate) names: BTreeMap<&'static str, String>,
}

impl ShadersRef {
    pub(crate) fn primary_name(&self) -> Option<&str> {
        for k in ["cs", "ps", "ms", "vs", "gs"] {
            if let Some(n) = self.names.get(k)
                && !n.is_empty()
            {
                return Some(n.as_str());
            }
        }
        if let Some(s) = [&self.cs, &self.ps, &self.ms, &self.vs, &self.gs]
            .into_iter()
            .flatten()
            .next()
        {
            return Some(s.as_str());
        }
        None
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CommandRecord {
    pub(crate) pass_name: String,
    pub(crate) queue: &'static str,
    pub(crate) op: &'static str,
    pub(crate) status: &'static str,
    pub(crate) reason: Option<String>,
    pub(crate) shaders: ShadersRef,
    pub(crate) rtvs: Vec<ResourceRef>,
    pub(crate) dsv: Option<ResourceRef>,
    pub(crate) srvs: Vec<ResourceRef>,
    pub(crate) uavs: Vec<ResourceRef>,
}

struct PassBuilder {
    name: String,
    queue: &'static str,
    commands: Vec<CommandRecord>,
}

#[derive(Default)]
struct FrameBuilder {
    passes: Vec<PassBuilder>,
}

impl FrameBuilder {
    fn command_count(&self) -> usize {
        self.passes.iter().map(|p| p.commands.len()).sum()
    }

    fn push(&mut self, cmd: CommandRecord) {
        let same_pass = self
            .passes
            .last()
            .is_some_and(|p| p.name == cmd.pass_name && p.queue == cmd.queue);
        if same_pass {
            if let Some(last) = self.passes.last_mut() {
                last.commands.push(cmd);
            }
        } else {
            let name = cmd.pass_name.clone();
            let queue = cmd.queue;
            self.passes.push(PassBuilder {
                name,
                queue,
                commands: vec![cmd],
            });
        }
    }

    fn to_json(&self, frame_index: u64) -> String {
        let mut out = String::with_capacity(64 * 1024);
        out.push_str("{\n");
        out.push_str("  \"schema_version\": 1,\n");
        out.push_str("  \"source\": \"victory\",\n");
        out.push_str(&format!("  \"frame_index\": {frame_index},\n"));
        out.push_str("  \"passes\": [\n");
        let mut cmd_index = 0usize;
        for (pi, pass) in self.passes.iter().enumerate() {
            if pi > 0 {
                out.push_str(",\n");
            }
            out.push_str("    {\n");
            out.push_str(&format!("      \"pass_index\": {pi},\n"));
            out.push_str("      \"name\": ");
            push_json_str(&mut out, &pass.name);
            out.push_str(",\n");
            out.push_str("      \"queue\": ");
            push_json_str(&mut out, pass.queue);
            out.push_str(",\n");
            out.push_str("      \"commands\": [\n");
            for (ci, cmd) in pass.commands.iter().enumerate() {
                if ci > 0 {
                    out.push_str(",\n");
                }
                write_command(&mut out, cmd_index, cmd);
                cmd_index += 1;
            }
            out.push_str("\n      ]\n");
            out.push_str("    }");
        }
        out.push_str("\n  ]\n}\n");
        out
    }
}

fn builder() -> &'static Mutex<FrameBuilder> {
    static B: OnceLock<Mutex<FrameBuilder>> = OnceLock::new();
    B.get_or_init(|| Mutex::new(FrameBuilder::default()))
}

thread_local! {
    static EVENT_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn push_event_scope(label: &str) {
    if !active() || label.is_empty() {
        return;
    }
    EVENT_STACK.with(|s| {
        let mut stack = s.borrow_mut();
        if stack.len() < 64 {
            stack.push(label.to_owned());
        }
    });
}

pub(crate) fn pop_event_scope() {
    if !active() {
        return;
    }
    EVENT_STACK.with(|s| {
        s.borrow_mut().pop();
    });
}

pub(crate) fn current_event_scope() -> Option<String> {
    EVENT_STACK.with(|s| {
        let stack = s.borrow();
        if stack.is_empty() {
            None
        } else {
            Some(stack.join(" / "))
        }
    })
}

/// Records a single command into the active capture frame.
pub(crate) fn record_command(mut cmd: CommandRecord) {
    if !active() {
        return;
    }
    if cmd.pass_name.is_empty() {
        cmd.pass_name = current_event_scope()
            .or_else(|| cmd.shaders.primary_name().map(str::to_owned))
            .unwrap_or_else(|| cmd.op.to_owned());
    }
    builder()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(cmd);
}

/// Called once per `PresentX` with the 1-indexed `frame` counter.
pub(crate) fn on_present(frame: u64) {
    let Some(cfg) = config() else { return };
    if WRITTEN.load(Ordering::Acquire) {
        return;
    }
    if let Some(target_frame) = cfg.target_frame {
        if frame == target_frame && CAPTURING.swap(false, Ordering::AcqRel) {
            flush_frame(cfg, frame);
        } else if frame + 1 == target_frame {
            builder()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .passes
                .clear();
            CAPTURING.store(true, Ordering::Release);
        }
        return;
    }
    // Dynamic capture mode (arm-file or first heavy world frame >= `min_cmds`).
    if !CAPTURING.load(Ordering::Acquire) {
        if let Some(arm) = &cfg.arm_file
            && arm.exists()
        {
            builder()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .passes
                .clear();
            CAPTURING.store(true, Ordering::Release);
            tracing::info!(
                frame,
                arm = %arm.display(),
                min_cmds = cfg.min_cmds,
                "VICTORY_DUMP_GRAPH triggered by arm file; capturing next rendered frame"
            );
        }
        return;
    }
    let cmds = builder()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .command_count();
    if cmds >= cfg.min_cmds {
        if CAPTURING.swap(false, Ordering::AcqRel) {
            flush_frame(cfg, frame);
        }
    } else {
        // Still on boot/loading/empty frame: discard and keep armed for the next Present.
        builder()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .passes
            .clear();
    }
}

fn flush_frame(cfg: &Config, frame: u64) {
    WRITTEN.store(true, Ordering::Release);
    let (json, passes, cmds) = {
        let mut b = builder().lock().unwrap_or_else(|e| e.into_inner());
        let passes = b.passes.len();
        let cmds = b.command_count();
        let text = b.to_json(frame);
        b.passes.clear();
        (text, passes, cmds)
    };
    if let Err(e) = write_atomic(&cfg.path, json.as_bytes()) {
        tracing::warn!(
            path = %cfg.path.display(),
            error = %e,
            "VICTORY_DUMP_GRAPH write failed"
        );
    } else {
        tracing::info!(
            path = %cfg.path.display(),
            frame,
            passes,
            cmds,
            bytes = json.len(),
            "VICTORY_DUMP_GRAPH wrote frame graph JSON"
        );
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, bytes)?;
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp, path)
}

fn write_command(out: &mut String, cmd_index: usize, cmd: &CommandRecord) {
    out.push_str("        {\n");
    out.push_str(&format!("          \"cmd_index\": {cmd_index},\n"));
    out.push_str("          \"op\": ");
    push_json_str(out, cmd.op);
    out.push_str(",\n");
    out.push_str("          \"status\": ");
    push_json_str(out, cmd.status);
    out.push_str(",\n");
    out.push_str("          \"reason\": ");
    match &cmd.reason {
        Some(r) => push_json_str(out, r),
        None => out.push_str("null"),
    }
    out.push_str(",\n");
    out.push_str("          \"shaders\": {\n");
    for (k, v) in [
        ("vs", &cmd.shaders.vs),
        ("ms", &cmd.shaders.ms),
        ("ps", &cmd.shaders.ps),
        ("cs", &cmd.shaders.cs),
        ("gs", &cmd.shaders.gs),
    ] {
        out.push_str(&format!("            \"{k}\": "));
        match v {
            Some(s) => push_json_str(out, s),
            None => out.push_str("null"),
        }
        out.push_str(",\n");
    }
    out.push_str("            \"names\": {");
    for (i, (k, v)) in cmd.shaders.names.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_json_str(out, k);
        out.push_str(": ");
        push_json_str(out, v);
    }
    out.push_str("}\n          },\n");
    out.push_str("          \"rtvs\": [");
    for (i, r) in cmd.rtvs.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_resource(out, r);
    }
    out.push_str("],\n");
    out.push_str("          \"dsv\": ");
    match &cmd.dsv {
        Some(d) => write_resource(out, d),
        None => out.push_str("null"),
    }
    out.push_str(",\n");
    out.push_str("          \"srvs\": [");
    for (i, r) in cmd.srvs.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_resource(out, r);
    }
    out.push_str("],\n");
    out.push_str("          \"uavs\": [");
    for (i, r) in cmd.uavs.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write_resource(out, r);
    }
    out.push_str("]\n        }");
}

fn write_resource(out: &mut String, r: &ResourceRef) {
    out.push('{');
    let mut first = true;
    let mut sep = |out: &mut String| {
        if !first {
            out.push_str(", ");
        }
        first = false;
    };
    if let Some(slot) = &r.slot {
        sep(out);
        out.push_str("\"slot\": ");
        push_json_str(out, slot);
    } else if let Some(idx) = r.slot_index {
        sep(out);
        out.push_str(&format!("\"slot\": {idx}"));
    }
    if let Some(kind) = r.kind {
        sep(out);
        out.push_str("\"kind\": ");
        push_json_str(out, kind);
    }
    sep(out);
    out.push_str("\"resource\": ");
    push_json_str(out, &r.resource);
    if let Some(va) = &r.va {
        sep(out);
        out.push_str("\"va\": ");
        push_json_str(out, va);
    }
    if let Some(name) = &r.name {
        sep(out);
        out.push_str("\"name\": ");
        push_json_str(out, name);
    }
    if let Some(dims) = &r.dimensions {
        sep(out);
        out.push_str("\"dimensions\": ");
        push_json_str(out, dims);
    }
    if let Some(fmt) = r.dxgi_format {
        sep(out);
        out.push_str(&format!("\"dxgi_format\": {fmt}, \"dxgi_format_name\": "));
        push_json_str(out, dxgi_format_name(fmt));
    }
    if let Some(bytes) = r.size_bytes {
        sep(out);
        out.push_str(&format!("\"size_bytes\": {bytes}"));
    }
    out.push('}');
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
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

/// Human-readable DXGI format name matching `tools/texture/frame_graph_viewer.py`.
pub(crate) fn dxgi_format_name(fmt: u32) -> &'static str {
    match fmt {
        0 => "UNKNOWN",
        2 => "R32G32B32A32_FLOAT",
        3 => "R32G32B32A32_UINT",
        10 => "R16G16B16A16_FLOAT",
        16 => "R32G32_FLOAT",
        17 => "R32G32_UINT",
        19 => "R32G8X24_TYPELESS",
        20 => "D32_FLOAT_S8X24_UINT",
        24 => "R10G10B10A2_UNORM",
        26 => "R11G11B10_FLOAT",
        27 => "R8G8B8A8_TYPELESS",
        28 => "R8G8B8A8_UNORM",
        29 => "R8G8B8A8_UNORM_SRGB",
        34 => "R16G16_FLOAT",
        35 => "R16G16_UNORM",
        36 => "R16G16_UINT",
        39 => "R32_TYPELESS",
        40 => "D32_FLOAT",
        41 => "R32_FLOAT",
        42 => "R32_UINT",
        44 => "R24G8_TYPELESS",
        45 => "D24_UNORM_S8_UINT",
        49 => "R8G8_UNORM",
        53 => "R16_TYPELESS",
        54 => "R16_FLOAT",
        55 => "D16_UNORM",
        56 => "R16_UNORM",
        57 => "R16_UINT",
        61 => "R8_UNORM",
        62 => "R8_UINT",
        65 => "A8_UNORM",
        67 => "R9G9B9E5_SHAREDEXP",
        71 => "BC1_UNORM",
        77 => "BC3_UNORM",
        80 => "BC4_UNORM",
        83 => "BC5_UNORM",
        86 => "B5G5R5A1_UNORM",
        87 => "B8G8R8A8_UNORM",
        95 => "BC6H_UF16",
        98 => "BC7_UNORM",
        99 => "BC7_UNORM_SRGB",
        115 => "B4G4R4A4_UNORM",
        118 => "XBOX_D16_UNORM_S8_UINT",
        _ => "DXGI_OTHER",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_schema_v1_json_with_executed_and_refused_commands() {
        let mut fb = FrameBuilder::default();
        let mut sh1 = ShadersRef {
            cs: Some("0a5ecfee6b79e13b".into()),
            ..Default::default()
        };
        sh1.names.insert(
            "cs",
            "shadowmask:CS_GenerateShadowMasks_HairOnly_13d14336_Wrapped".into(),
        );
        fb.push(CommandRecord {
            pass_name: "ShadowMasks".into(),
            queue: "compute",
            op: "dispatch",
            status: "refused",
            reason: Some("no_wave32_lowering".into()),
            shaders: sh1,
            rtvs: Vec::new(),
            dsv: None,
            srvs: vec![ResourceRef {
                slot: Some("s0+464".into()),
                kind: Some("texture"),
                resource: "0x18a400000".into(),
                va: Some("0x18a400000".into()),
                dimensions: Some("1280x720".into()),
                dxgi_format: Some(39),
                ..Default::default()
            }],
            uavs: vec![ResourceRef {
                slot: Some("s1+176".into()),
                kind: Some("texture"),
                resource: "0x18c200000".into(),
                va: Some("0x18c200000".into()),
                dimensions: Some("1280x720".into()),
                dxgi_format: Some(42),
                ..Default::default()
            }],
        });

        let mut sh2 = ShadersRef {
            ms: Some("d4111a6e6ea49d91".into()),
            ps: Some("c0a7fe77b1862e10".into()),
            ..Default::default()
        };
        sh2.names.insert("ms", "MSNC_VS_BakeDecorations".into());
        sh2.names.insert("ps", "PS_BakeDecorations_0000".into());
        fb.push(CommandRecord {
            pass_name: "GBuffer".into(),
            queue: "direct",
            op: "mesh",
            status: "executed",
            reason: None,
            shaders: sh2,
            rtvs: vec![ResourceRef {
                slot_index: Some(0),
                kind: Some("texture"),
                resource: "0x190000000".into(),
                va: Some("0x190000000".into()),
                dimensions: Some("1280x720".into()),
                dxgi_format: Some(28),
                ..Default::default()
            }],
            dsv: Some(ResourceRef {
                kind: Some("texture"),
                resource: "0x18a400000".into(),
                va: Some("0x18a400000".into()),
                dimensions: Some("1280x720".into()),
                dxgi_format: Some(19),
                ..Default::default()
            }),
            srvs: vec![ResourceRef {
                slot: Some("s0+16".into()),
                kind: Some("texture"),
                resource: "0x18c200000".into(),
                va: Some("0x18c200000".into()),
                dimensions: Some("1280x720".into()),
                dxgi_format: Some(42),
                ..Default::default()
            }],
            uavs: Vec::new(),
        });

        let json = fb.to_json(1456);
        assert_eq!(fb.command_count(), 2);
        assert!(json.contains("\"schema_version\": 1"));
        assert!(json.contains("\"source\": \"victory\""));
        assert!(json.contains("\"frame_index\": 1456"));
        assert!(json.contains("\"status\": \"refused\""));
        assert!(json.contains("\"reason\": \"no_wave32_lowering\""));
        assert!(json.contains("\"dxgi_format_name\": \"R32_UINT\""));
        assert!(json.contains("\"dxgi_format_name\": \"R8G8B8A8_UNORM\""));
        assert!(json.contains("\"dxgi_format_name\": \"R32G8X24_TYPELESS\""));
    }
}
