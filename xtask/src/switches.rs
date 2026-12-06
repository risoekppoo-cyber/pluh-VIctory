//! Workspace-wide `VICTORY_*` switch catalog generator and auditor.
//!
//! Run `cargo xtask switches --write` to regenerate `docs/switches-catalog.md`
//! and `docs/switches-catalog.json` so agents never have to guess switch
//! defaults (e.g. `VICTORY_TEXTURE_ROOM_PERCENT` defaulting to 90, not 80) or
//! overlook already-implemented switches (e.g. `VICTORY_SPLIT_DISPATCH`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, bail};

#[derive(Debug, Default)]
pub struct SwitchEntry {
    pub name: String,
    pub locations: Vec<String>,
    pub summary: Option<String>,
    pub default_hint: Option<String>,
    pub in_play_defaults: bool,
    pub in_fidelity_script: bool,
}

/// Scans `crates/`, `apps/`, and `scripts/` for every `VICTORY_*` switch.
pub fn scan(root: &Path) -> Result<(BTreeMap<String, SwitchEntry>, Vec<String>)> {
    let mut entries: BTreeMap<String, SwitchEntry> = BTreeMap::new();
    let mut double_prefix_hits = Vec::new();

    let mut scan_dirs = vec![root.join("crates"), root.join("apps")];
    scan_dirs.retain(|d| d.is_dir());

    for dir in scan_dirs {
        for entry in walkdir::WalkDir::new(dir)
            .sort_by_file_name()
            .into_iter()
            .filter_map(Result::ok)
            .filter(|e| e.file_type().is_file())
        {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let rel = path
                .strip_prefix(root)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("reading {}", path.display()))?;
            let lines: Vec<&str> = text.lines().collect();
            let is_play = rel == "apps/victory/src/play.rs";

            for (idx, line) in lines.iter().enumerate() {
                let mut rest = *line;
                while let Some(at) = rest.find("\"VICTORY_") {
                    let tail = &rest[at + 1..];
                    let end = tail
                        .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                        .unwrap_or(tail.len());
                    if tail[end..].starts_with('"') && end > "VICTORY_".len() {
                        let name = &tail[..end];
                        // Skip test-only fake double-prefix validation literals.
                        if name.starts_with("VICTORY_VICTORY_") {
                            if !rel.ends_with("play.rs") && !rel.ends_with("switches.rs") {
                                double_prefix_hits.push(format!("{rel}:{}: {name}", idx + 1));
                            }
                            rest = &tail[end..];
                            continue;
                        }
                        let loc = format!("{rel}:{}", idx + 1);
                        let rec = entries
                            .entry(name.to_owned())
                            .or_insert_with(|| SwitchEntry {
                                name: name.to_owned(),
                                ..Default::default()
                            });
                        if rec.locations.len() < 8 && !rec.locations.contains(&loc) {
                            rec.locations.push(loc);
                        }
                        if is_play && line.contains("(\"VICTORY_") {
                            rec.in_play_defaults = true;
                        }
                        if rec.summary.is_none() {
                            rec.summary = extract_doc_summary(&lines, idx, name);
                        }
                        if rec.default_hint.is_none() {
                            rec.default_hint = extract_default_hint(&lines, idx);
                        }
                    }
                    rest = &tail[end..];
                }
            }
        }
    }

    // Mark switches set by scripts/Play-SeriesX-Fidelity.ps1.
    let fidelity = root.join("scripts/Play-SeriesX-Fidelity.ps1");
    if let Ok(text) = std::fs::read_to_string(&fidelity) {
        for line in text.lines() {
            let t = line.trim().trim_matches(|c| c == '\'' || c == ',' || c == '"');
            if let Some((k, _)) = t.split_once('=') {
                let full = if k.starts_with("VICTORY_") {
                    k.to_owned()
                } else {
                    format!("VICTORY_{k}")
                };
                if let Some(rec) = entries.get_mut(&full) {
                    rec.in_fidelity_script = true;
                }
            }
        }
    }

    Ok((entries, double_prefix_hits))
}

fn extract_doc_summary(lines: &[&str], line_idx: usize, name: &str) -> Option<String> {
    // Look up to 14 lines above for `///` or `//` comments mentioning the switch or explaining the fn.
    let start = line_idx.saturating_sub(14);
    let mut doc_lines = Vec::new();
    for i in (start..line_idx).rev() {
        let t = lines[i].trim();
        if let Some(c) = t.strip_prefix("///").or_else(|| t.strip_prefix("//")) {
            let clean = c.trim();
            if !clean.is_empty() && !clean.starts_with("SAFETY:") {
                doc_lines.push(clean);
            }
        } else if t.is_empty()
            || t.starts_with("#[")
            || t.starts_with("pub")
            || t.starts_with("fn ")
            || t.starts_with("static ")
            || t.starts_with("const ")
        {
            continue;
        } else {
            break;
        }
    }
    doc_lines.reverse();
    let preferred = doc_lines
        .iter()
        .find(|l| l.contains(name))
        .copied()
        .or_else(|| doc_lines.first().copied())?;
    let mut s = preferred.replace('|', "/");
    if s.len() > 140 {
        s.truncate(137);
        s.push_str("...");
    }
    Some(s)
}

fn extract_default_hint(lines: &[&str], line_idx: usize) -> Option<String> {
    let end = (line_idx + 6).min(lines.len());
    let snippet = lines[line_idx..end].join(" ");
    for pat in ["unwrap_or(", "unwrap_or_else(|| ", "map_or("] {
        if let Some(pos) = snippet.find(pat) {
            let tail = &snippet[pos + pat.len()..];
            let stop = tail.find([')', ',', ';']).unwrap_or(tail.len());
            let val = tail[..stop].trim();
            if !val.is_empty() && val.len() <= 32 {
                return Some(val.to_owned());
            }
        }
    }
    if snippet.contains("is_ok_and") && snippet.contains("\"1\"") {
        return Some("off (1=on)".to_owned());
    }
    if snippet.contains("!= \"0\"") || snippet.contains("!= Ok(\"0\")") {
        return Some("on (0=off)".to_owned());
    }
    None
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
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
    out
}

pub fn render_markdown(entries: &BTreeMap<String, SwitchEntry>) -> String {
    let mut out = String::new();
    out.push_str("# `VICTORY_*` Switch Catalog\n\n");
    out.push_str("Auto-generated by `cargo xtask switches --write`. Do not edit by hand.\n\n");
    out.push_str(&format!("Total switches discovered: **{}**.\n\n", entries.len()));
    out.push_str("| Switch | Play Default | Fidelity Script | Default Hint | Primary Location | Summary |\n");
    out.push_str("|---|---|---|---|---|---|\n");
    for e in entries.values() {
        let loc = e.locations.first().map(String::as_str).unwrap_or("-");
        let hint = e.default_hint.as_deref().unwrap_or("-");
        let summary = e.summary.as_deref().unwrap_or("-");
        let play = if e.in_play_defaults { "yes" } else { "" };
        let fid = if e.in_fidelity_script { "yes" } else { "" };
        out.push_str(&format!(
            "| `{}` | {} | {} | `{}` | `{}` | {} |\n",
            e.name, play, fid, hint, loc, summary
        ));
    }
    out
}

pub fn render_json(entries: &BTreeMap<String, SwitchEntry>) -> String {
    let mut out = String::from("{\n  \"version\": 1,\n  \"switches\": [\n");
    let total = entries.len();
    for (idx, e) in entries.values().enumerate() {
        let locs: Vec<String> = e.locations.iter().map(|l| json_escape(l)).collect();
        let hint = e
            .default_hint
            .as_deref()
            .map(json_escape)
            .unwrap_or_else(|| "null".to_owned());
        let summary = e
            .summary
            .as_deref()
            .map(json_escape)
            .unwrap_or_else(|| "null".to_owned());
        out.push_str(&format!(
            "    {{\"name\": {}, \"in_play_defaults\": {}, \"in_fidelity_script\": {}, \"default_hint\": {}, \"locations\": [{}], \"summary\": {}}}{}\n",
            json_escape(&e.name),
            e.in_play_defaults,
            e.in_fidelity_script,
            hint,
            locs.join(", "),
            summary,
            if idx + 1 < total { "," } else { "" }
        ));
    }
    out.push_str("  ]\n}\n");
    out
}

pub fn run(root: &Path, write: bool, check: bool) -> Result<()> {
    let (entries, bad_double) = scan(root)?;
    if !bad_double.is_empty() {
        bail!(
            "found double-prefixed VICTORY_VICTORY_* switch literal(s):\n  {}",
            bad_double.join("\n  ")
        );
    }
    let md = render_markdown(&entries);
    let json = render_json(&entries);
    let md_path = root.join("docs/switches-catalog.md");
    let json_path = root.join("docs/switches-catalog.json");

    if write {
        std::fs::write(&md_path, &md).with_context(|| format!("writing {}", md_path.display()))?;
        std::fs::write(&json_path, &json)
            .with_context(|| format!("writing {}", json_path.display()))?;
        println!(
            "wrote {} switches to {} and {}",
            entries.len(),
            md_path.display(),
            json_path.display()
        );
        return Ok(());
    }

    if check {
        let cur_md = std::fs::read_to_string(&md_path).unwrap_or_default();
        let cur_json = std::fs::read_to_string(&json_path).unwrap_or_default();
        if cur_md.replace("\r\n", "\n") != md || cur_json.replace("\r\n", "\n") != json {
            bail!(
                "docs/switches-catalog.{{md,json}} is out of date ({} switches scanned); run `cargo xtask switches --write`",
                entries.len()
            );
        }
        println!("switch catalog ok: {} switches up to date", entries.len());
        return Ok(());
    }

    println!("discovered {} VICTORY_* switches (pass --write to generate docs/switches-catalog.{{md,json}})", entries.len());
    Ok(())
}

/// Validates `docs/rejected-experiments.json` has well-formed entries.
pub fn validate_rejected_ledger(root: &Path) -> Result<usize> {
    let path = root.join("docs/rejected-experiments.json");
    let text = std::fs::read_to_string(&path)
        .with_context(|| format!("reading {}", path.display()))?;
    let trimmed = text.trim();
    anyhow::ensure!(
        trimmed.starts_with('{') && trimmed.ends_with('}'),
        "{} is not a JSON object",
        path.display()
    );
    let mut seen = BTreeSet::new();
    for line in trimmed.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("\"switch\":") {
            let val = rest.trim().trim_end_matches(',').trim_matches('"');
            anyhow::ensure!(
                val.starts_with("VICTORY_"),
                "invalid switch `{val}` in {}",
                path.display()
            );
            seen.insert(val.to_owned());
        }
    }
    anyhow::ensure!(
        !seen.is_empty(),
        "no rejected experiment entries found in {}",
        path.display()
    );
    Ok(seen.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scans_workspace_switches_without_double_prefix_typos() {
        let root = crate::workspace_root();
        let (entries, bad) = scan(&root).unwrap();
        assert!(bad.is_empty(), "double-prefix typos: {bad:?}");
        assert!(entries.contains_key("VICTORY_SPLIT_DISPATCH"));
        assert!(entries.contains_key("VICTORY_HIDDEN_WINDOW"));
        assert!(entries.contains_key("VICTORY_FRAME_LOG_PICTURE"));
        assert!(validate_rejected_ledger(&root).unwrap() >= 5);
    }
}
