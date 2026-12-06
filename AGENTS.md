# AGENTS.md

VIctory-Pluh is a Windows x64 Rust compatibility layer (GFX10→DXIL SM 6.6 shader translator, D3D12 backend, HLE runtime, and WinForms launcher) tuned for NVIDIA Ada/Blackwell GPUs.
**Priorities:** correctness and stability first, measurable FPS/frame-pacing and visual gains second, zero game assets in git always.

## Commands

Run from repo root in PowerShell (`rust-toolchain.toml` pins Rust `1.98.1` MSVC; always pass `--locked`):

```powershell
# Fast incremental iteration build (opt-level 2, 64 codegen units, diagnostics on)
cargo build --profile dev-iter --locked -p victory --features diagnostics

# Full diagnostics build / Release build / Launcher
cargo build --profile diag --locked --bin victory-pluh-runtime --features diagnostics
cargo build --release --locked --bin victory-pluh-runtime
.\launcher\build.ps1

# Fast hygiene gate (asset policy, double-prefix switch audit, rejected-experiments ledger)
cargo run --locked -p xtask -- verify
cargo run --locked -p xtask -- switches --check

# Full CI gate before finishing a change
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --all-features --locked -- --test-threads=1

# Offline CPU microbench (<1s) & D3D12 frame-replay A/B diff
$env:VICTORY_BENCH_ITERS='40'; cargo test --profile dev-iter --locked -p victory-gpu --test cpu_microbench -- --nocapture
python tools/run_replay_ab.py

# Live game runs (always go through the hardened harness, never ad-hoc invocations)
.\scripts\Test-Victory.ps1 -GameExe '<path-to-title.exe>' -Label '<name>' -Mode timing -NonIntrusive
python tools/bisect_switches.py --game-exe '<path-to-title.exe>' --predicate flicker|errors|fps
```

## Hard boundaries

- **Rule #1 — Zero game/proprietary assets in git:** Never store game files, executables, shaders, textures, audio, screenshots, dumps, SDK DLLs, or >512-char hex/base64 runs anywhere in the repo. `xtask policy` enforces an extension allowlist and a 1 MiB file cap. Keep all game/cache/data dirs outside the repo (`victory_core::ensure_outside_repo`).
- **Gate new runtime behavior:** Put every new runtime/renderer change behind an opt-in `VICTORY_*` switch, off by default. Never double-prefix (`VICTORY_VICTORY_*`). After adding or changing a switch, run `cargo run --locked -p xtask -- switches --write`.
- **Host & process safety:** Never run wildcard process kills (`Stop-Process -Name`, `taskkill /IM`, `pkill -f`)—they can kill the agent harness or unrelated dev tools. Only terminate PIDs you explicitly spawned.
- **No concurrent heavy workloads:** Never launch two live game instances at once (use `scripts/Test-Victory.ps1`, which holds a machine-wide OS mutex), and never run Ghidra concurrently with the ~26 GB game runtime (triggers host OOM).

## Repo gotchas

- **No `cargo xtask` alias:** `.cargo/config.toml` does not define one. Always run `cargo run --locked -p xtask -- <verify|switches|policy|install-hooks>`.
- **Package vs. binary name:** The CLI crate is `-p victory`, while the executable is `--bin victory-pluh-runtime`.
- **Check ledgers before experimenting:** Read `docs/rejected-experiments.md` and `docs/switches-catalog.md` first so you don't re-test known dead ends or assume wrong defaults (e.g. `VICTORY_TEXTURE_ROOM_PERCENT` defaults to `90`, not `80`; `VICTORY_SPLIT_DISPATCH` must stay `1` on Series X; DLAA crashes Series X boot).
- **Avoid PowerShell `-File` comma-string overrides:** Pass multiple switch overrides to `scripts/Test-Victory.ps1` via `-SetFile <file>` and removals via `-Drop`, then verify line 1 of the runtime log (`# EFFECTIVE_SWITCHES_JSON=`) matches what you asked for.
- **Keep timing and visual runs separate:** Use `-Mode timing` (zero PNG I/O, `VICTORY_FRAME_LOG_PICTURE=1`) for FPS/stutter/flicker checks and `-Mode visual` for captures. Never benchmark with `VICTORY_SUBMIT_SPLIT=1` (`+2.1 ms/frame` overhead) or synchronous ops dumps (use `VICTORY_OPS_ASYNC_CAPTURE=1`).
- **Feature-test serialization:** `cargo test --workspace --all-features --locked` mutates shared process state; always pass `-- --test-threads=1`.
- **Proving perf/visual claims:** Unit tests alone do not prove "fixed", "faster", or "sharper"—verify with offline replay or a controlled live run on the same machine with frame gen off.

## Pointers (read only when relevant)

- `docs/architecture.md` — crate boundaries (`victory-core`..`victory-game`), import resolution, shader pipeline
- `docs/switches-catalog.md` — every `VICTORY_*` switch and its real default
- `docs/rejected-experiments.md` — dead-end switches/hypotheses and why they failed
- `docs/asset-policy.md` — Rule #1 details and `bcpack-tables.bin` exception
- `docs/replay.md` — offline frame capture and A/B pixel/luma replay
- `docs/victory-pluh.md` — launcher presets and RTX 5080 measurements
- `docs/windows-memory.md` — OS commit charge, paging, and VRAM residency
- `docs/agents/testing.md` — full live-game test protocol and result templates

## Keeping this file useful

Treat this file as a living list of failure modes, not a codebase tour. When an agent hits a new repo-specific footgun, add one concise trigger rule here (or log a failed experiment in `docs/rejected-experiments.md`). Remove any rule that stops preventing real mistakes.
