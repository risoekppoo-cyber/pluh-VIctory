# VIctory-Pluh

A tuned fork of [Whiplash NVIDIA](https://github.com/ItsYusei99/whiplash-nvidia),
a compatibility layer that runs an Xbox Series title natively on Windows from
files you supply. It runs the title's own x86-64 code directly on your
processor and stands in for the console's system software. It also translates
the title's GFX10 shaders to Direct3D 12 Shader Model 6.6 DXIL. VIctory-Pluh
adds a preset launcher, RTX 5080 (Blackwell) tuning, GPU submit-path
optimisations and fidelity fixes. Each runtime change is behind a
`VICTORY_...` switch.

**This repository contains no game files, code or assets.** You need your own
copy of the title, from your own console, on your own disk. This project isn't
affiliated with or endorsed by the title's developer or publisher.

---

## Repository layout

| Path | Contents |
| --- | --- |
| [`apps/victory`](apps/victory) | The runtime binary, `victory-pluh-runtime` (CLI: `play`, `run`, `preload`, `shaders`, …) |
| [`crates/`](crates) | Loader, HLE system layer, GFX10→DXIL shader translator, D3D12 GPU backend, formats |
| [`launcher/`](launcher) | `VIctory-Pluh.exe` preset launcher (WinForms) and its build script |
| [`scripts/`](scripts) | `Play-SeriesX-Fidelity.ps1`, a command-line launch profile |
| [`tools/`](tools) | Benchmark comparison (`compare_fidelity_runs.py`) and a Vulkan host-memory probe |
| [`docs/`](docs) | Architecture, memory, replay, research notes and [VIctory-Pluh presets & measurements](docs/victory-pluh.md) |
| [`xtask/`](xtask) | Repository checks (`cargo xtask policy`) |

## Requirements

- **OS:** Windows 11 x64. Windows 10 x64 also works if Microsoft's D3D12 Agility
  SDK `D3D12Core.dll` is placed in `D3D12\` beside `victory-pluh-runtime.exe`,
  so that SM 6.6 root signatures are supported. Experimental Linux/Proton notes
  are in [docs/linux-proton.md](docs/linux-proton.md).
- **CPU:** x86-64 with **AVX2**.
- **GPU:** Direct3D 12 GPU with **Shader Model 6.6** and **mesh shader** support.
  It's tuned for NVIDIA Ada/Blackwell Wave32 cards.
- **Memory:** 32 GiB system RAM works with automatic Windows paging and
  OS-commit-aware residency management
  (see [docs/windows-memory.md](docs/windows-memory.md)).
- **Build tools:** the Rust toolchain pinned in `rust-toolchain.toml`, MSVC C++
  build tools and a Windows 10/11 SDK. The launcher uses the .NET Framework 4.x
  C# compiler that ships with Windows.

---

## Build

```powershell
# Runtime, release build. Uses mimalloc by default; set WHIPLASH_HEAP=system to use the Windows heap instead.
cargo build --release --locked --bin victory-pluh-runtime

# Runtime, diagnostics build: frame replay, crash/stack dumps, D3D12 debug hooks and extra profilers
cargo build --profile diag --locked --bin victory-pluh-runtime --features diagnostics

# Launcher. Writes dist\VIctory-Pluh\VIctory-Pluh.exe and copies the release runtime beside it.
.\launcher\build.ps1
```

## Run

### Launcher

Run `dist\VIctory-Pluh\VIctory-Pluh.exe`, choose the game executable and
(optionally) the x64 Streamline folder, then pick a preset. The presets and
their measurements are described in [docs/victory-pluh.md](docs/victory-pluh.md).

### Fidelity profile from PowerShell

```powershell
.\scripts\Play-SeriesX-Fidelity.ps1 -GameExe <path-to-title.exe>
```

The script uses stock Series X 4K output and the RTX 5080 settings from the
earlier 4K test. That run measured 32.2 rendered FPS in the steady hotel scene,
with frame generation off and no logged device errors. The log recorded zero
DLSS upscale evaluations and ambient lighting. The script keeps saved F1
choices unless you pass `-IgnoreSavedSettings` for a controlled run.
`-DryRun` prints the launch command.

- `-RestoreWave64Shaders` enables `VICTORY_WAVE_PAIRS_ONE=1`. On 32-lane GPUs this
  retries five identified reflection and projected-decal compute programs if
  their usual translation fails and their thread group is exactly 64 threads.
  The Windows SDK validator accepts all five translated shaders. The changed
  translator creates a new cache namespace.
- `VICTORY_DLSS_ORDERED_PLANES=1` gives DLSS Super Resolution the physical camera
  planes and uses FidelityFX's finite or infinite depth convention. To test it
  on the Series S upscaler path, add `--set VICTORY_DLSS_ORDERED_PLANES=1` to a
  Series S launch, then confirm the effective mode and camera planes in the
  DLSS evaluation log.

Both renderer switches default off. Measure each one separately on the same
scene with frame generation off. To compare rendered FPS, per-window frame-time
tails, VRAM, device errors and observed DLSS operation in existing benchmark
logs, run `python tools/compare_fidelity_runs.py <baseline-run-dir> <candidate-run-dir>`.
Add `--after-sec <baseline> <candidate>` to leave out startup compilation; the
cutoffs are measured from each process launch.

On the RTX 5080 diagnostic build, the warmed 4K control ran at 30.2 median
rendered FPS across ten comparable hotel samples with no logged device errors.
The shader-enabled run reached D3D12 pipeline creation for all five recovered
shaders, then ended during startup. Matched gameplay frame times and visual
comparisons are still pending.

### Runtime CLI

Set `WHIPLASH_GAME_DIR`, `WHIPLASH_CACHE_DIR` and `WHIPLASH_DATA_DIR`, or point
`WHIPLASH_CONFIG` at a TOML file (see [victory.example.toml](victory.example.toml)).
These folders must be **outside** this repository. Caches and saves are also
kept out of your game dump. To inspect the resolved paths, run
`victory-pluh-runtime.exe config`.

```powershell
# Series X profile (stock 4K output; accepts a game folder or executable path)
target\release\victory-pluh-runtime.exe play "<path-to-game-folder-or-exe>"

# Series S profile (1080p output, lower VRAM/commit footprint, native FidelityFX interposition)
target\release\victory-pluh-runtime.exe play "<path-to-game-folder-or-exe>" --series-s

# Preload shaders and pipelines ahead of the first launch (resumable)
target\release\victory-pluh-runtime.exe preload "<path-to-title-folder>"

# Run directly with explicit switches
target\release\victory-pluh-runtime.exe run "<path-to-title.exe>" --execute --console series-s

# Pre-translate shaders into the cache (or --index-only for the precompiled 0x1c8/0x218 lookup)
target\release\victory-pluh-runtime.exe shaders "<path-to-title-folder>"

# Pre-warm host driver pipelines recorded by earlier runs
target\release\victory-pluh-runtime.exe warm --used

# Offline shader translation census / DXIL validation
target\release\victory-pluh-runtime.exe translate --validate "<path-to-title-folder>"

# Verify the optional Streamline DLSS / Frame Generation DLLs without launching the title
target\release\victory-pluh-runtime.exe upscaler-check --device
```

`play` applies the verified runtime defaults automatically: per-GPU DXGI VRAM
auto-budget, on-demand mip levels, GPU-resident tracking, async PSO library
save, split indirect dispatch, the paired-lane allowlist, title camera/normals
for ambient lighting, and helper-thread priority tuning. Runtime switches can
be overridden with `--set VICTORY_<NAME>=<value>`. Each switch is documented in
the source where it's read.

This build downloads nothing. If you enable an optional vendor library without
installing it, `play` prints where to place it:

- **D3D12 Agility SDK (Windows 10):** `D3D12\D3D12Core.dll` beside the runtime.
- **NVIDIA Streamline / DLSS:** set `WHIPLASH_STREAMLINE_DIR`, or use the per-user
  `nvidia-sdk\Streamline\bin\x64\` folder printed by `play`.
- **AMD FidelityFX FSR 3 Frame Generation:** set `WHIPLASH_FIDELITYFX_DIR`, or use
  the per-user `amd-fidelityfx\` folder printed by `play`.

### Environment variables

| Variable | Effect |
|---|---|
| `WHIPLASH_HOME` | Root folder for settings, logs and caches |
| `WHIPLASH_CONFIG` | Path to a TOML configuration file |
| `WHIPLASH_GAME_DIR` | Read-only game installation folder |
| `WHIPLASH_CACHE_DIR` | Shader and pipeline cache folder |
| `WHIPLASH_DATA_DIR` | Saves and runtime data folder |
| `WHIPLASH_ADAPTER` / `WHIPLASH_D3D12_ADAPTER` | GPU adapter by index or name substring |
| `WHIPLASH_HEAP=system` | Use the Windows process heap instead of `mimalloc` |
| `WHIPLASH_STREAMLINE_DIR` | NVIDIA Streamline / DLSS DLL folder |
| `WHIPLASH_FIDELITYFX_DIR` | AMD FidelityFX FSR 3 DLL folder |
| `WHIPLASH_LOG` | Log filter (for example `info`, `debug`) |
| `WHIPLASH_PRELOAD=1` | Preload shaders and pipelines before launching |

## In-game controls

- **F1:** settings menu (saved under `WHIPLASH_HOME`, including `EXPORT SAVE` / `IMPORT SAVE`).
- **F3:** performance HUD (frame-pacing percentiles, VRAM, Windows commit headroom, BVH/pipeline counters).
- **Title bar:** live frame rate, frame time, draws and memory telemetry.
- **Input:** native XInput and DualSense, plus opt-in keyboard/mouse bindings.
- **Offline by design:** no online play or network features.

## Key capabilities

- **GFX10 → DXIL shader compiler:** Blackwell/Ada Wave32 lowering, 32 KiB mesh+pixel
  signature linking, native `f64` lowering, LDS ordering proof, structuring
  with recursion-depth guards, a CPU Wave64 reference model, written-resource
  analysis, split-dispatch lowering and BLAKE3 cache invalidation.
- **Residency and GPU memory:** OS-commit-aware, VRAM-watermarked residency
  manager, GPU-resident tracking, 64 KiB Tier-4 sparse buffer pools, a
  1,000,000-slot shader-visible heap, fence-gated pool retirement, async PSO
  library checkpointing and `>65,535`-group indirect dispatch splitting.
- **Lighting, upscaling and UX:** ambient indirect-light estimator, opt-in RT
  indirect lighting, NVIDIA Streamline DLSS/FG and AMD FSR 3 FG interposition,
  borderless window and Bink movie skip.
- **Diagnostics and replay:** frame capture and offline replay
  ([docs/replay.md](docs/replay.md)), D3D12/PIX markers, Aftermath crash
  dumps, DRED breadcrumbs (`--set VICTORY_D3D12_DRED=light`) and graph dumps.

## Checks and testing

Run these before opening a pull request (see [docs/agents/testing.md](docs/agents/testing.md)):

```powershell
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --all-features --locked -- --test-threads=1
cargo run --locked -p xtask -- policy
```

CI runs repository hygiene checks, clippy, unit tests, and packages a portable
Windows x86_64 build artifact on every push to `master`/`main` and on pull
requests ([.github/workflows/ci.yml](.github/workflows/ci.yml)).

## Automated Windows builds and nightlies

- **CI autobuilds** ([.github/workflows/ci.yml](.github/workflows/ci.yml)):
  runs checks, tests, and uploads a portable `victory-pluh-*-windows-x86_64-ci.zip`
  artifact with `SHA256SUMS.txt` on every passing push and pull request.
- **Nightly prereleases** ([.github/workflows/nightly.yml](.github/workflows/nightly.yml)):
  runs daily at `05:00 UTC` (or manually via `workflow_dispatch`), skips unchanged
  commits unless `force` is enabled, runs verification checks and offline smoke
  tests, attests build provenance, publishes a GitHub prerelease
  (`v<version>-nightly.<YYYYMMDD>.<run_id>.<attempt>.g<sha12>`) containing
  `victory-pluh-<version>-windows-x86_64-nightly.zip`, `SHA256SUMS.txt`, and
  `NIGHTLY.json`, and retains the 7 newest nightlies.
- **Tagged releases** ([.github/workflows/release.yml](.github/workflows/release.yml)):
  triggers on `v*` tags (excluding `v*-nightly*`) or manual dispatch to publish a
  Windows portable zip, `SHA256SUMS.txt`, and build provenance attestation.
- **Optional Authenticode signing:** set `WINDOWS_CERTIFICATE` (base64 PFX) and
  `WINDOWS_CERTIFICATE_PASSWORD` repository secrets to automatically sign
  `VIctory-Pluh.exe` and `victory-pluh-runtime.exe` during nightly and tagged
  releases; without them, workflows publish unsigned builds cleanly.
- **Local packaging:** run `.\scripts\Package-WindowsRelease.ps1 -BuildRuntime`
  to reproduce the portable Windows zip locally.

## Branches

`main` holds everything that is finished and builds, with each new
behaviour behind a `VICTORY_*` switch. Unfinished or superseded work is
kept on `experiments/*` branches so it isn't lost:

| Branch | Contents |
| --- | --- |
| `experiments/22-postloop` | Fresh descriptor-table finalisation (`VICTORY_POST_LOOP_FAST`), superseded by the inline CBV ranges on `main` |
| `experiments/wip-10-coordinator` | Unfinished thin-list root-state, priority and relay-wake work (exp33/34) |
| `experiments/wip-23-bind` | Unfinished bind-cache fast path (`VICTORY_BIND_CACHE`, `VICTORY_BIND_FAST`) |
| `experiments/wip-26-sweep-and-close` | Unfinished heap sweep v2 and list reuse (`VICTORY_HEAP_SWEEP_V2`, `VICTORY_LIST_REUSE_FAST`) |
| `experiments/rejected-round2-24-25` | Submit-thread patches from workers 24/25 plus the round-two micro-optimisations; rejected after GPU device hangs in A/B runs on 3 December |

## Documentation

- [docs/victory-pluh.md](docs/victory-pluh.md): launcher presets, credits and RTX 5080 measurements
- [docs/architecture.md](docs/architecture.md): crate boundaries and data flow
- [docs/asset-policy.md](docs/asset-policy.md): zero-game-asset repository policy
- [docs/windows-memory.md](docs/windows-memory.md): commit charge, paging and VRAM troubleshooting
- [docs/replay.md](docs/replay.md): frame capture and offline replay
- [docs/fork-ray-tracing.md](docs/fork-ray-tracing.md): ray tracing and BVH notes
- [docs/findings.md](docs/findings.md): performance investigation notes
- [docs/nvidia-alternatives.md](docs/nvidia-alternatives.md), [docs/xmem-linux-nvidia.md](docs/xmem-linux-nvidia.md): NVIDIA and xmem research
- [docs/native-graphics-proposal.md](docs/native-graphics-proposal.md), [docs/external-rd-roadmap.md](docs/external-rd-roadmap.md): proposals and roadmap
- [docs/linux-proton.md](docs/linux-proton.md): experimental Linux / Proton notes
- [AGENTS.md](AGENTS.md) and [docs/agents/](docs/agents): rules for coding agents working in this repository

## Credits

The runtime is [Whiplash NVIDIA](https://github.com/ItsYusei99/whiplash-nvidia)
by the Whiplash team and contributors from the shader-compiler, D3D12-backend,
HLE, testing and research communities. Its original history is kept as this
repository's root commit. VIctory-Pluh also builds on work from Foxhound,
VIctory-Stas, Vilocity and VIctory-xmem; see
[docs/victory-pluh.md](docs/victory-pluh.md#runtime-changes-and-credits).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE). The only non-source data file is
documented in [docs/asset-policy.md](docs/asset-policy.md).
