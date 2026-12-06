//! Repository maintenance. Run with `cargo xtask <command>`.

mod policy;
mod switches;

use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "xtask")]
struct Cli {
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Enforce the asset policy: the repository holds only small text files
    /// we wrote. Checks tracked and untracked-but-not-ignored files.
    Policy {
        /// Check only what is staged for commit (used by the pre-commit hook).
        #[arg(long)]
        staged: bool,
    },
    /// Scan the workspace for every `VICTORY_*` switch and optionally write or
    /// check `docs/switches-catalog.{md,json}`.
    Switches {
        /// Write `docs/switches-catalog.md` and `docs/switches-catalog.json`.
        #[arg(long)]
        write: bool,
        /// Fail if `docs/switches-catalog.{md,json}` is out of date.
        #[arg(long)]
        check: bool,
    },
    /// Run the fast repository hygiene & CI verification gate (asset policy,
    /// switch double-prefix audit, rejected-experiments ledger check, and
    /// optionally `--full` workspace tests).
    Verify {
        /// Also run workspace unit tests (`cargo test --workspace --locked`).
        #[arg(long)]
        full: bool,
    },
    /// Point git at .githooks/ so every commit runs the policy check.
    InstallHooks,
}

fn main() -> Result<()> {
    let root = workspace_root();
    match Cli::parse().command {
        Cmd::Policy { staged } => policy::run(&root, staged),
        Cmd::Switches { write, check } => switches::run(&root, write, check),
        Cmd::Verify { full } => {
            policy::run(&root, false)?;
            let (entries, bad) = switches::scan(&root)?;
            anyhow::ensure!(
                bad.is_empty(),
                "double-prefixed VICTORY_VICTORY_* switches found: {bad:?}"
            );
            let rejected = switches::validate_rejected_ledger(&root)?;
            println!(
                "hygiene ok: {} VICTORY_* switches scanned, {} rejected-experiment rules valid",
                entries.len(),
                rejected
            );
            if full {
                let status = Command::new("cargo")
                    .args(["test", "--workspace", "--locked"])
                    .current_dir(&root)
                    .status()
                    .context("running cargo test --workspace --locked")?;
                anyhow::ensure!(status.success(), "workspace tests failed");
            }
            Ok(())
        }
        Cmd::InstallHooks => {
            let status = Command::new("git")
                .args(["config", "core.hooksPath", ".githooks"])
                .current_dir(&root)
                .status()
                .context("running git")?;
            anyhow::ensure!(
                status.success(),
                "git config failed (is this a git repository?)"
            );
            println!("hooks installed: commits now run `cargo xtask policy --staged`");
            Ok(())
        }
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask lives in the workspace")
        .into()
}
