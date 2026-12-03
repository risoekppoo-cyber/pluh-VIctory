# Whiplash NVIDIA (`dev`)

A compatibility layer that runs an Xbox Series title natively on Windows from
files the user supplies, tuned for NVIDIA GeForce (Ada / Blackwell Wave32)
cards. It runs the title's own x86-64 code directly on your processor, stands in
for the console's system software underneath it, and translates the title's
GFX10 shaders to Direct3D 12 Shader Model 6.6 DXIL.

**This repository contains no game files, code, or assets.** You need your own
copy of the title, from your own console, on your own disk. This project is
not affiliated with or endorsed by the title's developer or publisher.

---

## Requirements

- **OS:** Windows 11 x64 (or Windows 10 x64 with Microsoft's D3D12 Agility SDK `D3D12Core.dll` placed in `D3D12\` beside `whiplash-nvidia.exe` so SM 6.6 root signatures are supported; see also [docs/linux-proton.md](docs/linux-proton.md) for experimental Linux/Proton notes).
- **CPU:** x86-64 with **AVX2**.
- **GPU:** Direct3D 12 GPU with **Shader Model 6.6** and **Mesh Shader** support (tuned for NVIDIA Ada/Blackwell Wave32 cards).
- **Memory:** 32 GiB system RAM supported with automatic Windows paging and OS-commit-aware residency management (see [docs/windows-memory.md](docs/windows-memory.md)).
- **Build tools:** The Rust toolchain pinned in `rust-toolchain.toml`, MSVC C++ build tools, and a Windows 10/11 SDK.

---

## Build

```powershell
# Release build (uses mimalloc by default; set WHIPLASH_HEAP=system to fall back to the Windows heap)
cargo build --release --locked --bin whiplash-nvidia

# Diagnostics build (enables frame replay, crash/stack dumps, D3D12 debug hooks, and extra profilers)
cargo build --profile diag --locked --bin whiplash-nvidia --features diagnostics
```

---

## VIctory-Pluh fidelity profile

Run `Play-SeriesX-Fidelity.ps1 -GameExe <path-to-title.exe>` from PowerShell.
The launcher uses stock Series X 4K output and the RTX 5080 settings from the
previous 4K test. That run measured 32.2 rendered FPS in the steady hotel scene
with frame generation off and no logged device errors. The log recorded zero
DLSS upscale evaluations and ambient lighting. The current launcher preserves
saved F1 choices unless you pass `-IgnoreSavedSettings` for a controlled run.
`-DryRun` prints the launch command.

- `-RestoreWave64Shaders` enables `VICTORY_WAVE_PAIRS_ONE=1`. On 32-lane GPUs
  this retries five identified reflection and projected decal compute programs
  if their usual translation fails and their thread group is exactly 64
  threads. The Windows SDK validator accepts all five translated shaders.
  The changed translator creates a new cache namespace.
- `VICTORY_DLSS_ORDERED_PLANES=1` gives DLSS Super Resolution the physical
  camera planes and uses FidelityFX's finite or infinite depth convention.
  Test it on the Series S upscaler path by adding
  `--set VICTORY_DLSS_ORDERED_PLANES=1` to a Series S launch. Confirm the
  effective mode and the camera planes in the DLSS evaluation log.

Both renderer switches default off. Measure them independently on the same
scene with frame generation off. Use `python tools/compare_fidelity_runs.py
<baseline-run-directory> <candidate-run-directory>` with existing benchmark
logs to compare rendered FPS, per-window frame-time tails, VRAM, device errors,
and observed DLSS operation. Use `--after-sec <baseline> <candidate>` to exclude
startup compilation, with cutoffs measured from each process launch.

On the RTX 5080 diagnostic build, the warmed 4K control ran at 30.2 median
rendered FPS across ten comparable hotel samples with no logged device errors.
The shader-enabled run reached D3D12 pipeline creation for all five recovered
shaders before it ended during startup. Matched gameplay frame times and
visual comparisons are still pending.

## Configure & Run

Set `WHIPLASH_GAME_DIR`, `WHIPLASH_CACHE_DIR`, and `WHIPLASH_DATA_DIR` (or point
`WHIPLASH_CONFIG` at a TOML config file) to folders **outside** this repository
(caches and saves are also prevented from living inside your game dump). Inspect
resolved paths with:

```powershell
target\release\whiplash-nvidia.exe config
```

### Quick Start (`whiplash-nvidia play`)

`whiplash-nvidia.exe play` applies the verified `dev` runtime defaults
automatically (per-GPU DXGI VRAM auto-budget, on-demand mip levels, GPU-resident
tracking, async PSO library save, split indirect dispatch, paired-lane allowlist,
title camera/normals for ambient lighting, and helper-thread priority tuning).

Place `target\release\whiplash-nvidia.exe` beside the title's
`MicrosoftGame.config` and run it directly (double-click or from a terminal), or
pass either the game folder or executable path:

```powershell
# Series X profile (stock 4K output; accepts a game folder or executable path)
target\release\whiplash-nvidia.exe play "<path-to-game-folder-or-exe>"

# Series S profile (1080p output, lower VRAM/commit footprint, native FidelityFX interposition)
target\release\whiplash-nvidia.exe play "<path-to-game-folder-or-exe>" --series-s

# Preload shaders and pipelines ahead of first launch (resumable if interrupted)
target\release\whiplash-nvidia.exe preload "<path-to-title-folder>"
```

### Direct Runner & Offline Tools

```powershell
# Run directly with explicit switches
target\release\whiplash-nvidia.exe run "<path-to-title.exe>" --execute --console series-s

# Pre-translate shaders into the cache (or --index-only for precompiled 0x1c8/0x218 lookup)
target\release\whiplash-nvidia.exe shaders "<path-to-title-folder>"
target\release\whiplash-nvidia.exe shaders --index-only "<path-to-title-folder>"

# Pre-warm host driver pipelines recorded by earlier runs
target\release\whiplash-nvidia.exe warm --used

# Offline shader translation census / DXIL validation
target\release\whiplash-nvidia.exe translate --validate "<path-to-title-folder>"

# Verify optional Streamline DLSS / Frame Generation DLLs without launching the title
target\release\whiplash-nvidia.exe upscaler-check --device
```

This build downloads nothing. Optional vendor libraries are placed manually by
the user (and `whiplash-nvidia play` prints the exact destination if enabled
without them):
- **D3D12 Agility SDK (Windows 10):** `D3D12\D3D12Core.dll` beside `whiplash-nvidia.exe`.
- **NVIDIA Streamline / DLSS:** Set `WHIPLASH_STREAMLINE_DIR` (or place `sl.interposer.dll` in the default per-user `nvidia-sdk\Streamline\bin\x64\` directory printed by `whiplash-nvidia play`).
- **AMD FidelityFX FSR 3 Frame Generation:** Set `WHIPLASH_FIDELITYFX_DIR` (or place the DLLs in the default per-user `amd-fidelityfx\` directory printed by `whiplash-nvidia play`).

Executable binary patching for non-stock output sizes or Series X upscaler
injection is omitted in this build. Use `--console series-s` / `--series-s` for
1080p output and native FidelityFX interposition.

---

## In-Game Controls & Overlays

- **F1:** Open the in-game settings menu (saves under `WHIPLASH_HOME` or the default local app-data folder, including `EXPORT SAVE` / `IMPORT SAVE` sharing).
- **F3:** Toggle the release performance HUD (frame pacing percentiles, VRAM local/budget/shared usage, Windows commit headroom, BVH/pipeline counters).
- **Title Bar:** Displays live frame rate, frame time, draws, and memory telemetry.
- **Input:** Native XInput + DualSense controller support, plus opt-in PC keyboard/mouse bindings.
- **Offline by design:** No online play and no network features (`rpcrt4` / networking stubs keep all title traffic offline).

---

## Key Capabilities

- **Unified GFX10 -> DXIL Shader Compiler:** Blackwell/Ada Wave32 lowering, 32 KiB mesh+pixel signature linking, native `f64` lowering, sound mod-256 LDS ordering proof (`lds_order.rs`), O(N) structuring with recursion depth guards (`depth.rs`), CPU 64-lane Wave64 reference model (`wave_model.rs`), written-resource analysis (`written.rs`), split-dispatch first-group lowering (`first_group.rs`), 3D LUT linear-clamp filtering, strict-halves/pair-meetings checks, and automatic BLAKE3 cache invalidation.
- **32 GiB Residency & GPU Memory Architecture:** Unified OS-commit-aware and VRAM-watermarked residency manager, Class 2 GPU-resident tracking (`gpu_owned.rs`), 64 KiB Tier-4 sparse virtual buffer pools (`sparse_buf.rs`), 1,000,000-slot NVIDIA shader-visible heap (`737,855` bindless + `262,144` L1-resident `DynamicBits`), fence-gated pool rest & deferred retirement (`bury_lag()`), deterministic static-sampler ordering (`pipeline/samplers.rs`), bounded/async PSO library checkpointing, indirect `>65,535`-group dispatch splitting, and hybrid `mimalloc` allocator (`WHIPLASH_HEAP=system` escape hatch).
- **Lighting, Upscaling & UX:** Ambient indirect-light estimator with indoor reflections, EMA settle, and opt-in title camera/normals; opt-in RT indirect lighting; NVIDIA Streamline DLSS/FG & AMD FSR 3 FG interposition; F1 menu, F3 HUD, borderless window mode, and Bink movie skip.
- **Diagnostics & Replay:** Frame capture & offline replay ([docs/replay.md](docs/replay.md)), native D3D12 `BeginEvent`/`EndEvent` pass & title markers, PIX markers, Aftermath crash dumps, graph dumps, live target-dump trigger, and `--capture-safe-uploads`.

---

## Launcher Environment Variables

`whiplash-nvidia.exe` maps launcher-facing `WHIPLASH_*` environment variables
before any worker thread starts (additional per-feature runtime switches are
documented in the source where each switch is read and in `whiplash-nvidia.exe
play --help`):

| Variable | Effect |
|---|---|
| `WHIPLASH_HOME` | Override the root directory for settings, logs, and caches |
| `WHIPLASH_CONFIG` | Path to a custom TOML configuration file |
| `WHIPLASH_GAME_DIR` | Path to the read-only game installation folder |
| `WHIPLASH_CACHE_DIR` | Path to the shader and pipeline cache folder |
| `WHIPLASH_DATA_DIR` | Path to the saves and runtime data folder |
| `WHIPLASH_ADAPTER` / `WHIPLASH_D3D12_ADAPTER` | Select a specific GPU adapter by index or name substring |
| `WHIPLASH_HEAP=system` | Bypass `mimalloc` and use the Windows process heap |
| `WHIPLASH_STREAMLINE_DIR` | Directory containing NVIDIA Streamline / DLSS DLLs |
| `WHIPLASH_FIDELITYFX_DIR` | Directory containing AMD FidelityFX FSR 3 DLLs |
| `WHIPLASH_LOG` | Logging filter level (e.g. `info`, `debug`) |
| `WHIPLASH_PRELOAD=1` | Run shader and pipeline preloading before launching |

---

## Documentation

- [AGENTS.md](AGENTS.md) — Org-wide rules and setup commands
- [docs/agents/workflow.md](docs/agents/workflow.md) — Claiming, branches, pull requests, and reviews
- [docs/agents/testing.md](docs/agents/testing.md) — Local CI gates and standard game test protocol
- [docs/agents/safety.md](docs/agents/safety.md) — Tokens, destructive commands, and posting rules
- [docs/architecture.md](docs/architecture.md) — Workspace crate boundaries and data flow
- [docs/asset-policy.md](docs/asset-policy.md) — Strict zero-game-asset repository policy
- [docs/windows-memory.md](docs/windows-memory.md) — Windows commit charge, paging, and 32 GiB / 8 GiB VRAM troubleshooting
- [docs/replay.md](docs/replay.md) — Frame capture and offline replay workflow
- [docs/fork-ray-tracing.md](docs/fork-ray-tracing.md) — Ray tracing and BVH architecture notes
- [docs/findings.md](docs/findings.md) — Performance investigation notes
- [docs/native-graphics-proposal.md](docs/native-graphics-proposal.md) — Native Graphics settings integration proposal
- [docs/linux-proton.md](docs/linux-proton.md) — Experimental Linux / Proton notes
- [docs/external-rd-roadmap.md](docs/external-rd-roadmap.md) — External R&D roadmap

---

## Checks & Testing

Run all local checks before opening a pull request (see
[docs/agents/testing.md](docs/agents/testing.md)):

```powershell
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --all-features --locked -- --test-threads=1
cargo run --locked -p xtask -- policy
```

---

## Credits

Whiplash NVIDIA is built by the Whiplash team and contributors across the
shader-compiler, D3D12-backend, HLE, testing, and research communities.
Contributor credits are maintained through the team credits process (`#23`), and
detailed technical attributions are kept in the team repository's history.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE); the sole non-source data file is
documented in [docs/asset-policy.md](docs/asset-policy.md).
