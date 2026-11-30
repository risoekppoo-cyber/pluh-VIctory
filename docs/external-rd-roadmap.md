# VIctory External & Cross-Domain R&D Roadmap (Post-Core v1)

- **Baseline Audited (Read-Only):** Core v1 pre-integration baseline (Rust Edition 2024, `windows = "0.62.2"`, `windows-sys = "0.61.2"`)
- **Workspace License:** `GPL-3.0-or-later` (`Cargo.toml:11`)
- **Target Hardware & Profile:** Windows 11 x64 (24H2+) · **NVIDIA GeForce RTX 5090** (Blackwell GB202, SM 12.0, Wave32, 32 GiB GDDR7 VRAM) · **32 GiB System RAM** · `--console series-s`
- **Status:** Post-Core v1 External & Cross-Domain R&D Consolidation (ready for Wave E commit as `docs/external-rd-roadmap.md`)

---

## 1. Executive Overview, Hardware Baseline & Hard Guardrails

### 1.1 Hardware, Workload & Core v1 Baseline

VIctory's Phase 2 Core v1 integration (`Waves A–E`) harvests the strongest fixes inside the VIctory fork ecosystem (allocator drop-in, `DynamicBits`, Renderer Ports 1/6/7, `belobug#23/#35/#226/#295`, `avatarmanz#248/#268/#269/#334/#336`, `VICTORY_SHOW_NEW_LATER`, `af42cbe` fence-gated pool rest, and save/XMem safety). This roadmap captures the **next wave of architectural breakthroughs sourced strictly beyond the VIctory fork ecosystem**—drawing from Mesa ACO/NIR, LLVM AMDGPU/NVPTX, Cranelift `aegraph`, `vkd3d-proton`, `shadPS4`, RPCS3/Ryujinx, SOSP '23 S3-FIFO, JVM G1GC / V8 Oilpan, HFT Rust concurrency, Windows 11 WDDM VidMm, D3D12 Agility SDK 1.613–1.620, Special K/RTSS pacing, 8 kHz Raw Input DSP, and Blackwell RTX 5090 microarchitecture.

| Parameter | Verified Baseline / Physical Limit | Architectural Implication for R&D Spikes |
| :--- | :--- | :--- |
| **GPU Silicon** | **NVIDIA RTX 5090** (Blackwell GB202, **SM 12.0**, Wave32) | `65,536` 32-bit regs/SM (`255` max/thread), **`48` max warps/SM** (not SM 10.0's 64), `128 KiB` L1/SMEM per SM (D3D12 `32 KiB` TGSM cap), dedicated scalar **Uniform Datapath (`UR`/`UIADD3`/`ULDC`)**, `HFMA2` FP16x2, 5th-gen Tensor Cores + Optical Flow. |
| **Shader-Visible View Heap** | **`1,000,000`** cap (`737,855` bindless + `262,144` dynamic; peak observed `721,745 / 737,855`) | Hard NVIDIA D3D12 ceiling. Never widen total heap; any dynamic sharding must carve strictly inside the existing `262,144` dynamic slice. |
| **Host Memory & WDDM Law** | **32 GiB Windows 11 RAM**; baseline peak commit **`34.42 GiB`**, lowest commit headroom **`1.30 GiB`** (and `277 MiB` with `7,648 MiB` free physical RAM); `bury_lag() = 16` | **WDDM 1:1 VRAM-to-Commit Invariant (`R² = 0.9997–1.000`):** Windows WDDM charges every local VRAM allocation **1:1 against Windows System Commit Charge (`ullAvailPageFile`)**. Preventing `ERROR_COMMITMENT_LIMIT (1455)` requires actual resource destruction or `MEM_DECOMMIT`—never `ID3D12Device::Evict()` or `OfferVirtualMemory` alone. |
| **Console Profile** | **`--console series-s`** (`7,776 MiB` unified guest ceiling, `console.rs:25`; two-plane `compose.rs`, 72-byte `RetailPlane`) | Higher guest pool turnover amplifies hot-page fault heat & texture eviction thrash. Bonus: `compose.rs` natively splits **Plane 0 (HUD-less 3D scene)** from **Plane 1 (2D HUD/UI)**—providing DLSS-G's `kBufferTypeHUDLessColor` for free. |
| **Baseline Frame Profile** | Opening / prison median **`~54.3 ms/frame`** (target `<= 35–40 ms`, heavily CPU-bound on RTX 5090) | Sequence **CPU concurrency, dirty-tracking, commit safety, and async residency first** to pull CPU time below GPU time; then unlock Blackwell Wave32 coverage, `UR` occupancy, Enhanced Barriers, and optional MFG frame multiplication. |
| **Core v1 Non-Contamination Rule** | All R&D prototypes land on feature branches **after** Core v1 Waves A–E | Zero overlap with or mutation of Core v1 deliverables (basic `mimalloc` wiring, `DynamicBits`, `belobug#23/#35/#295`, `avatarmanz#248`, Ports 1/6/7). Every prototype is flag-gated, A/B testable (`VICTORY_AB`), and independently reversible. |

### 1.2 The 8 Hard Guardrails (Mandatory Compliance Matrix)

Every proposal in this roadmap is verified against all 8 non-negotiable VIctory guardrails:

| # | Guardrail | Non-Negotiable Requirement |
| :-: | :--- | :--- |
| **G#1** | **No Wave64 Loop Widening / Spin-Waits** | Never emit `GroupMemoryBarrierWithGroupSync` (`BAR.SYNC`) in divergent branches/loops and never emit inter-warp volatile spin-waits (provable Blackwell SM 12.0 TDR deadlock). |
| **G#2** | **1M NVIDIA View Heap Cap** | Strictly preserve `737,855` bindless + `262,144` dynamic slots (`<= 1,000,000` total); never drop a texture while `host::references > 1`. |
| **G#3** | **Deferred Retirement (`bury_lag`)** | Strictly preserve `bury_lag() = 16` submissions on 32 GiB RAM before COM `Release`, `MEM_DECOMMIT`, or scratch/staging reuse. |
| **G#4** | **No `REMAPPED` Alias Flood / Unbounded Bake** | Dirty-tracking and sub-card diffs feed ONLY `Journal::note()`, never `REMAPPED` or `descriptor::host::remapped()`. |
| **G#5** | **`d16` Typed Buffer Isolation (`t252`)** | Keep `f4b48ad`'s `d16` `SLOT_TABLE_STRIDES = 252` lowering untouched; restrict algebraic rewrites to exact integer ops and native `half` strictly to `VALU` ops. |
| **G#6** | **32 GiB RAM / RTX 5090 / `--console series-s`** | Zero AMD/64 GiB assumptions; every cache/pool/arena enforces hard commit-aware caps and preserves Series S two-plane presentation. |
| **G#7** | **Shader Cache Key Hygiene** | Any `victory-shader` change invalidates `VICTORY_SHADER_SOURCE_HASH` (`build.rs:42-55`), and every runtime compiler flag MUST be hashed in `shader_cache.rs:65-87`. |
| **G#8** | **GPL-3.0 Hygiene & Verification Discipline** | Zero proprietary static linking or SDK binary/header commits (`D3D12Core.dll`, `sl.interposer.dll`, `nvngx_dlss.dll`, `nvCOMP`); zero writes to game folders; unit + differential + A/B verification gates. |

### 1.3 Verified Empirical Traps & Legal Boundaries Avoided

| Trap / Boundary | Verified Reality | Mandatory Engineering Rule in This Roadmap |
| :--- | :--- | :--- |
| **WDDM `Evict()` & `OfferVirtualMemory` Commit Illusion** | Neither `ID3D12Device::Evict()`, `OfferVirtualMemory`, nor `DiscardVirtualMemory` reduces Windows Commit Charge (`ullAvailPageFile`); all leave memory in `MEM_COMMIT`. | Use **S3-FIFO actual destruction (`host::retire`)** + **`VirtualFree(..., MEM_DECOMMIT)`** + **`mimalloc` `MI_PURGE_DECOMMITS=1`** to recover commit; use `OfferVirtualMemory` strictly for physical-RAM working-set relief when commit is healthy. |
| **Trap T4a — ReBAR `GPU_UPLOAD` UAV Catastrophe** | Placing UAVs on `D3D12_HEAP_TYPE_GPU_UPLOAD` triggered `26.9 GB` uncached PCIe Write-Combining readbacks & vanishing hair. Latent bug exists in `f4b48ad` at `shadow.rs:519` (`mapped_card_buffer(size, true)`). | **Compile-time forbid UAVs on `GPU_UPLOAD`** (remove `written: bool` from `host.rs:9541`); restrict `GPU_UPLOAD` strictly to write-only non-UAV `HostList::scratch` (`<= 128 MiB`) using non-temporal `_mm256_stream_si256` stores. |
| **Trap T5 — `VICTORY_HOT_PAGES` 64 KiB Re-Copy Penalty** | Leaving hot 64 KiB view blocks unguarded halved VEH faults but regressed RTX 5090 median `57.2 -> 60.9 ms` by reporting `WHOLE` (`u16::MAX`) dirty every frame. | Pair HOT `PAGE_READWRITE` blocks with **16 × 4 KiB sub-card XXH3/AVX2 diffing** (Proposal `1.1`) so a 64-byte write reports 1 of 16 sub-cards (`0x0001`), never `WHOLE`. |
| **Trap T6b — Incomplete Binary Descriptor Hooks** | Replacing page guards with static binary hooks missed `427,634` writes (dropped geometry/skin). | Any load-time binary write-barrier patching (`1.4`) MUST retain **`PAGE_READONLY` guards as a permanent 100% sound catch-all net**. |
| **`mimalloc` v3 `1000 ms` Purge & Large-Page Trap** | `mimalloc3` raised default `MI_PURGE_DELAY` to `1000 ms`, and `allow_large_os_pages=1` pins non-decommittable 2 MiB pages—both risk 32 GiB `ERROR_COMMITMENT_LIMIT`. | Explicitly call `mi_option_set` at startup: `purge_decommits=1`, `purge_delay=25` ms, `allow_large_os_pages=0`, `arena_eager_commit=0`, plus `mi_collect()` in `residency::refresh()`. |
| **Xbox Series RFC 1950 `ZLIB` vs DirectStorage 1.2 GDeflate** | Xbox Series archives (`dstorage.rs:1028, 1393`) are serial RFC 1950 `ZLIB` + `BCPack`, NOT 32-stream GDeflate. Offline transcoding breaks read-only game folder policy; `nvCOMP` is proprietary (GPL-incompatible) and slow on small chunks. | Use **`libdeflater 1.25.0`** whole-buffer CPU inflate (`+20–45%`/core) + zero-alloc TLS scratch; reserve future GPU compute offload for GPL-clean HLSL `BCPack` unpacking only. |
| **Streamline / DLSS 4 GPL-3.0 Combined-Work Boundary** | Under FSF GPL-3.0 interpretation, even `LoadLibraryW("sl.interposer.dll")` in-process forms a Combined Work with proprietary `sl.dlss_g.dll`/`nvngx_dlss.dll` (third-party SDK DLLs do NOT qualify for §1 System Library). | Isolate Streamline inside an **out-of-process MIT-licensed presenter sidecar** communicating over generic DXGI shared handles (`CreateSharedHandle` + shared `ID3D12Fence` + Named Pipe), OR use driver-only `System32\nvapi64.dll` for Reflex only, OR require an upstream GPL §7 Linking Exception. |
| **Agility SDK `D3D12Core.dll` Redistribution** | Windows 11 24H2 inbox `d3d12core.dll` ALREADY provides `OPTIONS12` Enhanced Barriers, `OPTIONS16` `GPU_UPLOAD`, `ID3D12Device3::EnqueueMakeResident`, and `ID3D12Device9::CreateShaderCacheSession` (GPL §1 System Library). | **Never commit proprietary Microsoft `D3D12Core.dll`** into the GPL repo. Use Win11 24H2 inbox APIs by default; support opt-in user-placed `.\D3D12\D3D12Core.dll` only for future Agility 1.618–1.620 features. |

---

## 2. Unified Ranked Top-5 High-ROI Prototypes (Compounding Sequence)

Synthesizing all 23 technical proposals across Domains #1–#5 yields **5 high-ROI prototype bundles**, strictly ordered by **(impact ÷ effort & risk)** and engineered so each prototype establishes shared primitives (`bumpalo`, lock-free `JOURNAL`, `twox-hash`, `mi_collect`, async paging fence, high-res waitable timers, shrunk DXIL) that accelerate the prototypes after it.

> **Free Hygiene Fixes (<10 LOC, fold immediately into Core v1 / Prototype #2 & #4):**
> 1. Remove `written: bool` from `host.rs:9541` (`mapped_card_buffer`) and fix latent Trap T4a UAV flag at `shadow.rs:519` (`D3D12_RESOURCE_FLAG_NONE` always).
> 2. Hoist per-PSO `OPTIONS19` query (`pipeline/host.rs:457-468`) to a one-time `OnceLock<bool>` on `Host`.
> 3. Activate existing `word_runs_avx2` at `shadow.rs:4050` (1-line switch from scalar `dword_runs`).

### 2.1 Top-5 Summary & Compounding Dependency Table

| Rank | Prototype Bundle | Domains & Catalog IDs | New Crates (All GPL-3.0 Clean) | Est. Impact (RTX 5090 + 32 GiB) | Effort / Risk | Compounds Into |
| :-: | :--- | :---: | :--- | :--- | :---: | :--- |
| **#1** | **CPU Hot-Path Concurrency, 32 GiB `mimalloc` Hardening & SIMD Dirty-Hash/Diff** | #3 + #1 (`3.1`, `3.2`, `1.2`) | `parking_lot 0.13.0`, `arc-swap 1.9.5`, `papaya 0.2.5`, `rtrb 0.4.1`, `bumpalo 3.20.4`, `twox-hash 2.1.5`, `foldhash 0.2.0` *(or `rustc-hash 2.1.3`)* | **-7.0 to -15.0 ms/f CPU** on top of Core v1; **5–10×** faster `texture::digest`; **-100 to -400 MiB** heap commit spikes; **-6 to -12 MiB** lock RAM | 3–4 days (2 PRs) / **Low** | Gives #2 `mi_collect` hook; gives #4 shared `bumpalo` + map hasher; gives `1.1` lock-free `JOURNAL` + `twox-hash` |
| **#2** | **Async WDDM Paging (`EnqueueMakeResident`), Event Budget Monitor & S3-FIFO + `MEM_DECOMMIT` Commit Defense** | #4 + #1 (`4.2`, `4.1`, `1.3`) | **ZERO new crates** (Win11 inbox `windows 0.62.2` / `windows-sys 0.61.2`) | **Eliminates 50–300 ms residency stalls** (replaces ~212k sync `MakeResident`+`Aside` waits = ~60.8 s/session); **-2 to -8 ms/f avg**; **-1.5 to -4.0 GiB peak 32 GiB commit**; **-50–75%** texture re-upload thrash | 3–4 days / **Low** | Permanently removes 32 GiB OOM cliffs & streaming hitches before pacing (#3) and compiler/GPU pushes (#4, #5) |
| **#3** | **Zero-Crate Playability & Pacing Polish Trio** *(Waitable Flip-Model Pacer, 8 kHz Raw Input + `1€` Filter, XMA MMCSS + Cosine Concealment)* | #5 (`5.1`, `5.2`, `5.3`) | **ZERO new crates** (Win32/DXGI/Avrt System Libraries) | **<0.05 ms** paced frame-time jitter; **-16 to -33 ms** latency (true G-Sync/VRR Independent Flip); **~90% fewer** audio dropouts + **zero audible pops**; native 1–8 kHz mouse feel | 2–3 days / **Low** | Insulates XMA audio from #4/#5 cold shader compiles; lays 3-buffer tearing swapchain required by Moonshot `5.4` |
| **#4** | **Shader Compiler Arena, Cranelift `aegraph` + `KnownBits` DXIL Shrinkage & Inbox `CreateShaderCacheSession`** | #2 (`2.6`, `2.7`, `2.8-S1`) | `smallvec 1.16.6` *(in `Cargo.lock`)*, `fixedbitset 0.5.9` (+ shared `bumpalo` & map hasher from #1; `egg 0.11.0` dev-only) | **-50–65%** shader translate CPU; **-15–30%** DXIL insts → **-15–35%** cold `nvwgf2umx.dll` PSO compile time; **-150–300 MiB** translate RSS; kills **`1.35 GiB`** `host-pipelines.bin` `Serialize()` hitches & RAM spike | 3–4 days / **Very Low–Low** | Every #5 shader iteration translates 2× faster, links cleaner DXIL, and persists incrementally with 16 MiB RAM cap |
| **#5** | **Blackwell Wave64→Wave32 Coverage & SM 12.0 Occupancy Breakthrough** *(Half-Wave `ds_bpermute_b32`, 1-Barrier Ping-Pong LDS, Paired-Lane Uniform Dedup & `UR` Promotion)* | #2 (`2.1`, `2.2`, `2.3`) | **ZERO new crates** (pure Rust in `victory-shader`) | Unblocks **100%** of RDNA2 Wave64 `ds_bpermute_b32` (0 LDS, 0 barriers); **-50–75% `BAR.SYNC`**; **-25–40%** paired-lane VGPRs (safely recovers `water_shading`, `GpuParticleEmit`, `DefragHeap`, `CollectTriangles_Meshlets` with 0 TDRs); **-15–30%** VGPRs / **+1.5–4.0 ms/f GPU** via Blackwell `UR` pipe | 4–5 days / **Low–Med** | Maximizes RTX 5090 compute/mesh/deferred GPU efficiency once #1–#2 clear CPU bottlenecks |

```mermaid
flowchart LR
    CoreV1["Core v1 Waves A-E (mimalloc base, Ports 1/6/7, DynamicBits, XMA/Save)"]
    P1["#1 CPU Concurrency + 32G mimalloc + SIMD Hash (-7..15 ms CPU)"]
    P2["#2 Async EnqueueMakeResident + S3-FIFO + MEM_DECOMMIT (-1.5..4 GiB commit)"]
    P3["#3 Playability Trio (Waitable Pacer, 8kHz Input, XMA MMCSS/Cosine)"]
    P4["#4 Shader Arena + aegraph DXIL + CreateShaderCacheSession (-50..65% translate)"]
    P5["#5 Wave64-to-32 + Paired Opt + Blackwell UR Promotion (+1.5..4 ms GPU)"]
    T2["Tier-2 Fast-Follows (1.1 Hot Sub-Cards, 3.3 libdeflater, 4.3 Barriers, 4.4 ReBAR)"]
    M["Moonshot 5.4 (Out-of-Process MIT Streamline: Reflex -> DLSS 4 MFG 3x/4x)"]

    CoreV1 --> P1
    P1 --> P2
    P1 --> P4
    P2 --> P3
    P4 --> P5
    P2 --> T2
    P5 --> T2
    P3 --> M
```

### 2.2 Tier-2 Fast-Follows & Moonshot Staging (Post-Top-5)

| Tier / Priority | Proposal(s) | Trigger Condition to Pull In | Est. Impact | Effort / Risk |
| :---: | :--- | :--- | :--- | :---: |
| **Tier-2 #6** | **`3.3` DirectStorage `libdeflater 1.25.0` + Idle-Shrinking TLS Scratch** | Anytime (1-day drop-in win for driving/world streaming loads) | **+20–45%** ZLIB inflate/core; **-30–60%** streaming alloc churn | 1 day / **Very Low** |
| **Tier-2 #7** | **`1.1` Generational 4 KiB Sub-Card Hot-Block Stratification** | If VEH write faults remain `> 2 ms/f` after Core v1 Port 6 + Prototype #1 | Cuts **60–80%** of ~586/f VEH faults & 880 IPIs (`-2 to -5 ms/f`) with **0 Trap T5** amplification | 2–3 days / **Low–Med** |
| **Tier-2 #8** | **`4.3` Scoped D3D12 Enhanced Barriers (Phase 1 Buffer/Global → Phase 2 `barrier_groups`)** | Once Prototypes #1–#2 pull RTX 5090 CPU time near GPU time | **-1 to -4 ms GPU** by replacing blanket NULL `UAV_BARRIER` drains | 1–3 days / **Low (P1) / Med (P2)** |
| **Tier-2 #9** | **`4.4` Write-Only ReBAR `GPU_UPLOAD` `HostList::scratch` (`<= 128 MiB`)** | Once recording threads clear lock contention (after #1; bugfix `shadow.rs:519` already landed) | **-1 to -3 ms GPU** (CBV/VBV reads in GDDR7), **0 MiB net commit** | 1 day / **Low** |
| **Tier-2 #10** | **`2.4` Native DXIL `f16` (`HFMA2`), `2.5` Spill-to-LDS, `2.8-S2` Generic Programs, `1.4` `iced-x86` Write Barriers** | Pull individually ONLY if post-#5 Nsight Compute / profiling confirms FP16 ALU bottleneck, paired `STL`/`LDL` spills, state-variant PSO bottleneck, or `> 2 ms/f` residual VEH faults | Targeted heavy-shader / residual-VEH rescues | 3–5 days each / **Med–High** |
| **Moonshot** | **`5.4` Out-of-Process MIT Streamline Sidecar (Phase A Reflex → Phase B DLSS 4 MFG 3x/4x → Phase C SR)** | After Prototype #3 locks in 3-buffer waitable tearing swapchain + Series S two-plane polish | **-15–35 ms** latency (Reflex); **110–160 fps** display fluidity via Blackwell 3x/4x MFG on free Series S HUD-less plane | 2 days (Phase A) + 5–8 days (Phase B) / **Med–High** |

---

## 3. Master External Crate & System API License Verification Matrix

All crate versions and SPDX identifiers below were verified against `crates.io` (2026-11-26) for one-way compatibility with VIctory's `GPL-3.0-or-later` workspace (`Cargo.toml:11`). Note that unlike GPL-2.0, **GPL-3.0-or-later is explicitly compatible with `Apache-2.0`** per the FSF license matrix, as well as `MIT`, `BSD-3-Clause`, `Zlib`, `BSL-1.0`, and `CC0-1.0`.

> **Workspace Consolidation Rule:** Standardize on **ONE** fast non-cryptographic `HashMap` hasher across `victory-gpu` and `victory-shader`—either **`foldhash 0.2.0`** (`Zlib`) or **`rustc-hash 2.1.3`** (`Apache-2.0 OR MIT`)—rather than adding both. Remember that offline Cargo environments require vendoring newly added crates into the local Cargo cache prior to building.

| Crate / System API | Verified Version | SPDX License | GPL-3.0-or-Later OK? | Toolchain / Runtime Notes | Roadmap Role |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`bumpalo`** | `3.20.4` | `MIT OR Apache-2.0` | **YES** | Pure Rust, zero C deps | Shared: per-command-list `list/thin.rs` arena (`3.1`) + per-shader IR/structure arena (`2.6`) |
| **`smallvec`** | `1.16.6` | `MIT OR Apache-2.0` | **YES** | Pure Rust *(already in `Cargo.lock:438`)* | Inline `Inst::reads/writes`, `Phi::args`, `Op::Call`/`Gep` (`2.6`) |
| **`tinyvec`** *(alt)* | `1.13.3` | `Zlib OR Apache-2.0 OR MIT` | **YES** | Pure safe Rust (`Default` required) | Optional `unsafe`-free alternative to `smallvec` (`2.6`) |
| **`foldhash`** *(primary map)* | `0.2.0` | `Zlib` | **YES** | Pure Rust; fastest 8–64B keys | Unified drop-in replacing SipHash across `victory-gpu` & `victory-shader` (`1.2`, `2.6`) |
| **`rustc-hash`** *(alt map)* | `2.1.3` | `Apache-2.0 OR MIT` | **YES** | Pure Rust; 64-bit avalanche finalizer | Unified alternative to `foldhash` (`2.6`) |
| **`rapidhash`** *(alt)* | `4.5.1` | `MIT OR Apache-2.0` | **YES** | Pure Rust; SMHasher3 pass | Portable scalar fallback / map hasher (`1.2`) |
| **`fixedbitset`** | `0.5.9` | `MIT OR Apache-2.0` | **YES** | Pure Rust (`u64` words) | Compact `reached`/`live`/`uniform_ssa` bitsets in `victory-shader` (`2.6`) |
| **`indexmap`** | `2.14.2` | `Apache-2.0 OR MIT` | **YES** | Pure Rust *(already in `Cargo.lock:224`)* | Deterministic `func_ids`/`type_ids`/`const_ids` maps (`2.6`) |
| **`twox-hash`** | `2.1.5` | `MIT` | **YES** | **Automatic runtime** AVX2/AVX-512 dispatch | Primary `XxHash3_128`/`XxHash3_64` for `texture::digest` & 4 KiB sub-cards (`1.1`, `1.2`) |
| **`xxhash-rust`** | `0.8.21` | `BSL-1.0` | **YES** *(FSF-approved)* | **Compile-time SIMD only** (`+avx2`) | Avoid for portable binaries; prefer `twox-hash` (`1.2`) |
| **`gxhash`** | `3.3.2` | `MIT` | **YES** | Compile-time `+aes,+sse2` (60–100 GB/s) | Optional native-target ceiling build (`1.2`) |
| **`crc32fast`** | `1.5.5` | `MIT OR Apache-2.0` | **YES** | Runtime `pclmulqdq`/`vpclmulqdq` | **REJECT for `texture::Digest`** (32-bit birthday collisions); wire checksums only (`1.2`) |
| **`blake3`** *(existing)* | `1.8.7` | `CC0-1.0 OR Apache-2.0 OR Apache-2.0 WITH LLVM-exception` | **YES** | Already in `Cargo.toml:38` | Disk shader/PSO cache keys ONLY; too slow (`0.27 ms/MB`) for per-frame hashing (`1.2`) |
| **`parking_lot`** | `0.13.0` | `MIT OR Apache-2.0` | **YES** | Pure Rust; 1-byte lock, adaptive spin, no poison | `CachePadded` `Made::locks`, `HostHeap::kept`, sharded `GUARDS`, `behind.rs` (`3.2`) |
| **`arc-swap`** | `1.9.5` | `MIT OR Apache-2.0` | **YES** | Pure Rust; wait-free RCU `load()` | `shadow::BUFFERS` (kills `SeqCst` `mfence`) + `watch::JOURNAL.ahead` (`3.2`) |
| **`papaya`** + **`seize`** | `0.2.5` / `0.5.1` | `MIT` / `MIT` | **YES** | Pure Rust; wait-free concurrent hash map + EBR | `shadow::LOOSE`/`EXACT`, optional wait-free `HostHeap::kept` (`3.2`) |
| **`crossbeam-epoch`** *(alt)* | `0.9.21` | `MIT OR Apache-2.0` | **YES** | Pure Rust; slightly higher pin cost than `seize` | Evaluated; prefer `seize` (`3.2`) |
| **`rtrb`** | `0.4.1` | `MIT OR Apache-2.0` | **YES** | Pure Rust; cache-padded wait-free SPSC ring | `list/thin.rs` `Front -> Recording` chunk ring (`3.2`) + optional `audio.rs` PCM ring (`5.3`) |
| **`mimalloc`** (`libmimalloc-sys`) | `0.1.52` (`0.1.49`) | `MIT` | **YES** | MSVC `cl.exe`; v2.x (`MI_PURGE_DELAY` 10 ms) | **Primary** global allocator + startup 32 GiB `mi_option_set` & `mi_collect` hook (`3.1`) |
| **`mimalloc3`** *(opt)* | `0.1.60` | `MIT` | **YES** | v3.x (`MI_PURGE_DELAY` default **1000 ms!**) | Only with explicit `mi_option_purge_delay = 25` override (`3.1`) |
| **`rpmalloc`** / **`snmalloc-rs`** | `0.2.0` / `0.7.6` | `MIT OR Apache-2.0` / `MIT` | **YES** | `snmalloc` needs CMake+C++20; 16+ MiB slabs | **REJECTED** vs tuned `mimalloc` for 32 GiB Windows commit control (`3.1`) |
| **`libdeflater`** | `1.25.0` | `Apache-2.0` (C: `MIT`) | **YES** | MSVC `cl.exe`; runtime AVX2/AVX-512/BMI2 | Primary whole-buffer RFC 1950 ZLIB inflate in `dstorage.rs` (`3.3`) |
| **`zune-inflate`** / **`isal-rs`** | `0.2.54` / `0.5.3` | `MIT OR Apache-2.0 OR Zlib` / `BSD-3-Clause` | **YES** | `isal-rs` needs `nasm`/`yasm` on Windows | `zune-inflate`: pure-Rust runner-up; `isal-rs`: rejected for build friction (`3.3`) |
| **`rubato`** | `5.1.0` | `MIT OR Apache-2.0` | **YES** | Pure Rust; runtime AVX/SSE3 SIMD, zero-alloc | Scoped for SHAPE SRC array 0 / optional WASAPI clock-drift nudging (`5.3`) |
| **`iced-x86`** | `1.22.0` | `MIT` | **YES** | Zero-alloc x86-64 decoder/encoder | Tier-2 upgrade for `victory-loader/src/write_sites.rs` (`1.4`) |
| **`egg`** / **`egglog`** | `0.11.0` / `1.0.0` | `MIT` / `MIT` | **YES** | **`dev-dependency` / offline `xtask` ONLY** | Offline algebraic rule synthesis/verification; NEVER runtime JIT (`2.7`) |
| **`quick_cache`** / **`s3-fifo`** / **`moka`** / **`foyer`** | `0.7.0` / `0.1.8` / `0.12.16` / `0.22.6` | `MIT` / `MIT OR Apache-2.0` / `Apache-2.0` | **YES** | Design references only | Intrusive ~250 LOC S3-FIFO preferred over external cache wrapper (`4.1`) |
| **Win32 / DXGI / D3D12 / Avrt Inbox APIs** | `windows 0.62.2` / `windows-sys 0.61.2` | `MIT OR Apache-2.0` + OS System Libs | **YES** (GPL §1) | Already in `Cargo.toml:35-36`; Win11 24H2 inbox | `EnqueueMakeResident`, `SetResidencyPriority`, `RegisterVideoMemoryBudgetChangeNotificationEvent`, `ID3D12Device9`, `OPTIONS12/16`, `VirtualAlloc2`, `GetRawInputBuffer`, `Avrt.dll` |
| **D3D12 Agility SDK (`D3D12Core.dll`)** | `1.614`–`1.620` | Microsoft Proprietary Redist | **Conditional** | **Do NOT commit into GPL repo** | Optional user-placed `.\D3D12\D3D12Core.dll` only for future 1.618–1.620 features (`2.8`, `4.3`) |
| **NVIDIA Streamline / DLSS 4** | SDK `2.7–2.9+` | Headers: `MIT`; Feature DLLs: **Proprietary** | **NO in-process; YES via out-of-process MIT sidecar** | Never bundle headers/DLLs in GPL repo | Out-of-process MIT presenter sidecar via DXGI shared handles (`5.4`) |
| **NVIDIA `nvCOMP`** | `4.x` | **Proprietary NVIDIA** | **NO** | Closed-source binary | **HARD REJECT** (GPL-incompatible + poor serial ZLIB fit) (`3.3`) |

---

## 4. Complete 5-Domain Reference Catalog (Topics #1–#5)

---

### Topic #1 — Memory Coherence & Dirty-Tracking Alternatives

#### Proposal 1.1 — Generational Hot/Warm/Cold Card-Table Stratification + 4 KiB Sub-Card Diffing & Flat Lock-Free Journal

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/watch.rs:121-151, 756`: Global `JOURNAL: RwLock<Journal>` stores dirty timestamps in pointer-chasing `written: BTreeMap<usize, u64>` and sub-page stamps in `parts: HashMap<usize, [u64; 16]>`.
  - `crates/victory-gpu/src/watch.rs:697, 1329-1414, 1696-1739, 2565-2646`: Flat `rest() = 3000 µs` timer causes ~586 write faults/frame opening ~880 64 KiB view blocks (220 recurring within 3 ms), serializing title threads on `GUARDS: Mutex` (`watch.rs:1416`) + Windows IPI TLB shootdowns (`~5 µs/block`). Returning `WHOLE = u16::MAX` (`watch.rs:697`) for unguarded blocks triggered Trap T5 (`57.2 -> 60.9 ms` regression on `VICTORY_HOT_PAGES`).
  - `crates/victory-gpu/src/shadow.rs:3846-3908, 4023-4069`: `Shadow::copy_stale`/`take` already consume 4 KiB `parts_written` bitmasks (`by_parts`, line 3897), but guarded view memory never supplies them.
- **(b) Algorithm, Crate & GPL-3.0 Compatibility:**
  - Cross-domain design from **JVM HotSpot G1GC / V8 Oilpan Hot Card Cache** + **Ryujinx `MultiRegionHandle` / RPCS3 `surface_cache`** (`VICTORY_CARD_STRATA=1`, pure Rust + `twox-hash 2.1.5` `MIT`, **GPL-3.0 compatible**):
    1. **Tier 0 — COLD (>95% of views):** `PAGE_READONLY` + lock-free `PUBLISHED` bitmap (`watch.rs:951`, ~5 ns clean check).
    2. **Tier 1 — WARM (1–3 faults in 8 frames):** Adaptive rest `3 -> 8 ms`; promotes to HOT at `>= 4` faults in 16 frames; cools to COLD after 32 clean frames.
    3. **Tier 2 — HOT (bounded cap `<= 512` blocks = `32 MiB`, `64 KiB` L2-resident metadata):** Stays `PAGE_READWRITE` (**0 VEH faults, 0 `VirtualProtect` IPIs**). Holds `[u64; 16]` 4 KiB sub-card digests (128 B/block). At submission asking, worker hashes all 16 × 4 KiB sub-cards via SIMD `XxHash3_64` (~1.3 µs/64 KiB at 50 GB/s) — or diffs directly against `Shadow.data` via AVX2 `safecopy::differ` + `word_runs_avx2` — emitting an exact `u16` 4 KiB `parts` bitmask instead of `WHOLE`! Cools back to COLD after 60 consecutive clean frames (~2 s).
    4. **Flat 2-Level Lock-Free Journal:** Mirror `LANDED` (`watch.rs:1441-1496`, `AtomicPtr<[AtomicU64; 65536]>` per 4 GiB slice) for `written` timestamps (unified with Proposal `3.2`).
- **(c) Guardrails (#1–#8) & Traps Avoided:**
  - **PASS all G#1–#8.** Defeats **Trap T5** (cuts hot-block copy amplification 8–16× vs `VICTORY_HOT_PAGES`). Feeds strictly into `Journal::note(page, parts_u16, now)`, never `REMAPPED` (G#4). **Soundness invariant:** All aliased views (`inplace::shown_elsewhere`) of a HOT physical page MUST share HOT state (no sibling holds `PUBLISHED=1`), and `title_memory_remapped`/`title_memory_freed` (`watch.rs:2442, 2476`) MUST clear HOT entries immediately.
- **(d) Impact vs Risk:** Eliminates **60–80%** of ~586/f VEH faults & ~880/f `VirtualProtect` IPIs (**-2 to -5 ms/f** CPU, `<= 64 KiB` hot metadata + `~2–4 MiB` lazy journal). Medium (~350 LOC) / **Low–Med Risk**.
- **(e) Spike Verification Criteria:** Gate behind `VICTORY_CARD_STRATA=1` (`VICTORY_AB`). Pass `cargo test -p victory-gpu --lib watch::` + new unit test proving 1-dword write inside a HOT 64 KiB block reports `parts == 0x0001` (not `WHOLE`) with `0` VEH faults and `0` `VirtualProtect` calls; verify `0` stale pages under `VICTORY_REFRESH_CHECK=1` (`shadow.rs:3795`, `stale_pages()` at `shadow.rs:655`).

---

#### Proposal 1.2 — Runtime-Dispatched SIMD Hashing & Diffing (`twox-hash` XXH3-128, `word_runs_avx2`, Fast Map Hasher)

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/texture.rs:684-726, 1288-1477, 1578, 1618-1646`: Scalar 4-lane `u128` `digest(&[u8])` (~3–5 GB/s) hashes up to **229 MB / 51 ms per frame** in view memory (`texture.rs:1289`).
  - `crates/victory-gpu/src/shadow.rs:4050`: `Shadow::take()` calls scalar `dword_runs(at, held, title, 0)` even though AVX2 `word_runs_avx2` already exists at `shadow.rs:2116-2168`!
  - `crates/victory-gpu/src/shadow.rs:1982-2008` (`changed_runs`): Scalar 512B/8B/1B slice compare; `safecopy.rs:251-280` (`differ()`) is AVX2-only (candidate for AVX-512 4×64B runtime path).
  - `crates/victory-gpu/src/watch.rs:1498-1517`, `texture.rs:142, 166`, `xmem.rs:511, 531, 540`, `host.rs:6663`: SipHash-1-3 (`15–25 ns/lookup`) on hot internal maps.
- **(b) Crates, Versions & GPL-3.0 Compatibility:**
  - **`twox-hash 2.1.5`** (`MIT`, GPL-3.0 OK): **Primary winner** for `texture::digest()` — automatic runtime AVX2/AVX-512 dispatch (`XxHash3_128`, 25–50+ GB/s, 128-bit collision safety, single portable binary). *Beats `xxhash-rust 0.8.21` (`BSL-1.0`, compile-time SIMD only), `crc32fast 1.5.5` (REJECTED: 32-bit birthday bound `2^16` risks collisions over 20k+ textures), and `blake3 1.8.7` (existing, `0.27 ms/MB` — keep for disk shader caches only). `gxhash 3.3.2` (`MIT`, 60–100+ GB/s) is optional for native `+aes,+avx2` builds.*
  - **`foldhash 0.2.0`** (`Zlib`) or **`rustc-hash 2.1.3`** (`Apache-2.0 OR MIT`) (alt: `rapidhash 4.5.1`): Drop-in replacement for SipHash (~2–4 ns/lookup).
  - Vectorize `shadow.rs:1982` `changed_runs` via `_mm256_cmpeq_epi8` + `_mm256_movemask_epi8` and switch `shadow.rs:4050` to `word_runs()`.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** `texture::Digest(u128)` (`texture.rs:730`) is strictly ephemeral in-memory (zero disk cache invalidation, `0 MiB` RAM overhead).
- **(d) Impact vs Risk:** **5–10× faster `texture::digest()`** (`-2 to -6 ms/f` on view-texture bursts) + **-1 to -3 ms/f** from `word_runs_avx2` + vectorized `changed_runs` + `foldhash`. Very Low (~80–120 LOC) / **Negligible Risk**.
- **(e) Spike Verification Criteria:** Toggleable via `VICTORY_HASH_SIMD=0|1`. Pass `cargo test -p victory-gpu --lib -- a_digest_tells_bytes_apart word_runs` (`texture.rs:2152`) and run ignored `cold_texture_costs` (`texture.rs:2186`) verifying `>= 5×` speedup over scalar baseline.

---

#### Proposal 1.3 — Windows Virtual Memory Lifecycle (`VirtualAlloc2`/`MEM_DECOMMIT` vs `OfferVirtualMemory` Commit Reality + `xmem` Slabs)

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/shadow.rs:64, 2863-2866` (`Shadow.before` + `POOL: Vec<Vec<u8>>`) and `texture.rs:432` (`READ` thread-local 16–32 MiB/thread buffers): Retain hundreds of MiB of heap-committed RAM indefinitely between bursts.
  - `crates/victory-hle/src/modules/xmem.rs:24, 449, 478, 635-725, 1671-1687`: `6.1 GiB` `SEC_RESERVE` pagefile sections cannot be partially decommitted (`VirtualFree(MEM_DECOMMIT)` fails on `MEM_MAPPED` views), so `XMemFreePhysicalPages` keeps pages committed until the entire section drops.
  - `crates/victory-gpu/src/residency.rs:98-147`: 32 GiB Windows 11 OOMs on **Commit Charge (`ullAvailPageFile < 1.5 GiB`, `ERROR_COMMITMENT_LIMIT = 1455`)** even with `7,648 MiB` free physical RAM.
- **(b) Windows APIs & GPL-3.0 Compatibility:**
  - Win32 System Libraries (`windows-sys 0.61.2`, `Win32_System_Memory`, **GPL-3.0 §1 clean, zero new crates**):
    1. **`VirtualAlloc2` + `VirtualFree(ptr, len, MEM_DECOMMIT)` (TRUE Commit Reclamation):** Back `shadow::POOL` (`shadow.rs:2864`) and cold CPU mirrors with a `DecommittableSlab` VA arena committed in 64 KiB chunks; decommit idle slabs `> 2 s` old inside `sweep()` (`host.rs:444`) on `residency::pressured()` — immediately returns 100% of bytes to `ullAvailPageFile` (~10 µs re-commit).
    2. **`OfferVirtualMemory` / `ReclaimVirtualMemory` (Physical-RAM Pressure ONLY):** Apply strictly to reconstructible read caches (`texture.rs::READ`, warm detile scratch) ONLY when `ullAvailPhys <= 4 GiB && ullAvailPageFile >= 4 GiB` — avoids NVMe pagefile writeback stalls without falsely expecting commit relief.
    3. **Slabbed `xmem.rs` Sections (16–64 MiB sub-sections):** Allows `XMemFreePhysicalPages` (`xmem.rs:713`) to drop whole sub-section handles (`Section::drop`, line 478) and actually free commit, **strictly exempting the `< 4 GiB` 32-bit graphics pool** so it stays one contiguous section for Renderer Port 1 (`OpenExistingHeapFromAddress1`).
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Explicitly avoids the `OfferVirtualMemory`/`DiscardVirtualMemory` commit-charge trap. **G#3 safety:** Never decommit or offer any buffer owned by an in-flight submission; apply only to idle unowned `shadow::POOL` vectors or `Arc::strong_count == 1` objects past `bury_lag()`.
- **(d) Impact vs Risk:** **-256 to -768 MiB** immediate commit drop (`shadow::POOL` + mirrors) + **-0.5 to -2.0 GiB** long-session commit recovery from slabbed `xmem` sections + eliminates 10–100 ms swap hitches. Low (~150 LOC for `DecommittableSlab`) / **Low Risk**.
- **(e) Spike Verification Criteria:** Gate behind `VICTORY_POOL_DECOMMIT=1`. Unit test checking `K32GetPerformanceInfo().CommitTotal` and `PROCESS_MEMORY_COUNTERS.PagefileUsage` drop by `>= 95%` of slab size after `decommit()` (and do NOT drop after `DiscardVirtualMemory`), with clean zeroed re-commit.

---

#### Proposal 1.4 — Sound Hybrid Load-Time Binary Write-Barrier Patching (`iced-x86` + Guard Safety Net)

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-loader/src/write_sites.rs:1-297`, `apps/victory/src/run.rs:169`: Load-time `VICTORY_WRITE_SITES` patches only 3 narrow no-op store patterns; mutating stores still trap into Windows VEH (`crates/victory-gpu/src/titlewrite.rs:256-398` + hand-rolled `titlewrite/decode.rs`, `~5 µs` exception roundtrip).
- **(b) Crate, Technique & GPL-3.0 Compatibility:**
  - **`iced-x86 1.22.0`** (`MIT`, **GPL-3.0 compatible**, zero-alloc full x86-64 decoder/encoder).
  - Record both no-op and top ~30–50 sparse-mutating RIPs (70–85% of write faults) in `titlewrite::LEARNED` (`titlewrite.rs:256`). At load time (before title threads start — zero XMC race!), patch each `>= 5`-byte RIP to a near trampoline: (1) unguarded fast path (~2 cycles checking `PROTECTED` bitmap), (2) guarded no-op skip (~4 cycles), (3) guarded mutating path (~35 cycles calling leaf thunk `victory_write_beside` -> `watch::put_beside()` via `inplace::beside_page`, clearing `PUBLISHED`). **All unpatched sites still hit active `PAGE_READONLY` guards -> 100% sound!**
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Eliminates **Trap T6b** (`427,634` missed writes) by never removing `PAGE_READONLY` guards; patch file keyed by `(image_name, RVA)` (`write_sites.rs:235`) in `%LOCALAPPDATA%\victory\` (never touches saves/game files); `< 64 KiB` trampoline slab.
- **(d) Impact vs Risk:** Cuts **70–85%** of residual VEH faults (**-1 to -3 ms/f** post-`1.1` + Port 6). High (~600–800 LOC) / **Medium Risk** (x86-64 register/flag clobber hazard). **Defer to Tier-2 #10** unless residual VEH exceeds `> 2 ms/f`.
- **(e) Spike Verification Criteria:** Gate behind `VICTORY_WRITE_BARRIERS=1` (default off). Exhaustive `iced-x86` relocation tests across GPR/XMM/YMM/RIP-relative/SIB stores asserting zero flag/register clobbers + `0` stale pages under `VICTORY_REFRESH_CHECK=1`.

---

### Topic #2 — Wave64→Wave32 Translation, Register Pressure & PSO Compile Throughput

#### Proposal 2.1 — Convergence-Safe Two-Tier Wave64→Wave32 Architecture: Ballot-Guarded Half-Wave `ds_bpermute_b32` + 1-Barrier Ping-Pong LDS Exchange

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-shader/src/emit/mod.rs` retains a Wave64 exclusion for DXBC digest `581dab2cd8bcf22e5c964b98e90348d1` after an observed dark-slab regression. The embedded program name identifies the excluded pass as `sr_tracing:CS_Tiling_Generate_Opaque`, BLAKE3 prefix `2cc4c197ee29e291`. The Rust constant still has the historical name `TRANSMISSION_VOLUMETRICS_DIGEST`. The two bound tiled water-transmission variants have BLAKE3 prefixes `5dc3b25986622949` and `6f225b641c5b0708`.
  - `crates/victory-shader/src/emit/lower.rs:1447-1455, 4964-4999`: Marks `ds_bpermute` as `crosses = true` and unconditionally refuses it on Wave32 split-wave (`4975-4979`), masks by `63` instead of `31` (`4986`), and omits `WaveActiveBallot` inactive-lane zeroing (`4971-4973, 4988-4995`).
  - `crates/victory-shader/src/emit/lower.rs:1492-1497, 2200-2201, 4161-4198, 8766-8779, 8857-8867` & `emit/wave.rs:153-209, 304-697`: Single-slot `exchange_halves` emits **2 `BAR.SYNC`** barriers per exchange — and **4 `BAR.SYNC`** for guarded `v_readfirstlane_b32` (`8859-8860`) and `active_f64_sum` (`2200-2201`)!
- **(b) External ISA Proof, Techniques & GPL-3.0 Compatibility:**
  - Pure clean-room Rust in `crates/victory-shader/` (**zero new crates, 100% GPL-3.0 compatible**), synthesizing **AMD RDNA 2 ISA §10.4.4**, **Mesa ACO** (`emit_gfx10_wave64_bpermute`), **LLVM `GenericUniformityAnalysis`**, and **CUB/ACO ping-pong barriers**:
    1. **4-Way Forward-Progress Proof (Blackwell SM 12.0):** Inter-warp volatile spin-waits (`half_meet_at`) are **HARD REJECTED** (no D3D12/NVIDIA inter-warp forward progress -> guaranteed TDR on 48-warp/SM contention).
    2. **Half-Wave Ballot-Guarded `ds_bpermute_b32` (35 LOC):** On GFX10.3 (Xbox Series X|S RDNA 2), `ds_bpermute_b32` in Wave64 executes strictly within **two independent 32-lane halves** (`(lane & 32) | (((addr + offset) >> 2) & 31)`). In split-wave Wave32, every source lane lies inside the caller's own Wave32 warp! Remove `ds_bpermute` from `crosses` (keeping forward-scatter `ds_permute` distinct), mask `src_lane = ((addr + offset) >> 2) & 31`, ballot active/guarded lanes via `dx.op.waveActiveBallot` (op 116), redirect inactive `src_lane` to `waveGetLaneIndex` (op 111, avoiding NVIDIA `SHFL.IDX` UB), and `select(active, raw, 0)`. (**0 LDS, 0 barriers, 100% divergent-safe!** Preserve half-base `(me & !31) | src_lane` on AMD Wave64 hosts.)
    3. **Coalesced + 2-Slot Ping-Pong LDS Exchange (80 LOC, Tier 1 uniform `all_lanes(b)` only):** Add `exchange_halves_n` (`MAX_BATCH = 2`, fusing `(has, mine)` and `(r_lo, r_hi)` from 4 → 2 barriers) + alternate a 2-slot ping-pong LDS ring (`32 B/wave`, loop-safe via 1-bit `i1` loop-phase phi or conservative 2-barrier loop latch) to drop **2 → 1** and **4 → 1 `BAR.SYNC`**! Guard with `s.lds_dwords + extra <= 8192` (32 KiB TGSM cap). Divergent cross-half sites route strictly to Tier 2 Paired-Lane (`2.3`, 0 barriers, 0 spin-waits).
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Eliminates hardcoded `scene_kernel` widen digests (G#1), prevents `belobug#206`'s inactive-lane zeroing bug & `ds_permute` conflation, respects 32 KiB TGSM cap (G#6), keys `VICTORY_EXCHANGE_PINGPONG` in `shader_cache.rs` (G#7).
- **(d) Impact vs Risk:** Unblocks **100% of Wave64 `ds_bpermute_b32` shaders** with 0 LDS/0 barriers; cuts split-wave `BAR.SYNC` stalls **50–75%** (**-0.3 to -1.2 ms/f** compute); removes all spin-wait TDRs. Low (~115 LOC for `ds_bpermute` + ping-pong) / **Low Risk**.
- **(e) Spike Verification Criteria:** Unit + RTX 5090 GPU differential tests in `wave64_tests.rs` (testing `ds_bpermute_b32` with branch-diverged inactive source lanes in `0..31` & `32..63`, plus 100-iteration loop `exchange_halves` race test). Validate `audit_vfx` (154) + `audit_ptx` (300) via `victory.exe translate --jobs 1 --validate --pipelines`; verify `CS_AlphTransmissionPrefilterMip_610a2fad` remains `1/1`.

---

#### Proposal 2.2 — Provenance-Driven NVIDIA Uniform Datapath (`UR`) Promotion via `WaveReadLaneFirst`

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-shader/src/emit/lower.rs:2540-2605, 5654-5997, 6096-6291, 6310, 6742`: RDNA2 explicitly separates warp-uniform `SGPR`/`SMEM`/`SALU` from vector `VGPR`, yet `lower.rs` lowers `s_buffer_load_dword*` SRVs (`rawBufferLoad.f32`, lines 6214/6273), `raw_dwords` (`6096-6119`), and `SGPR` phis (`2540-2605`) as unanchored SSA `i32`s. `nvwgf2umx.dll` conservatively allocates 32-lane `R` vector registers instead of Blackwell SM 12.0's dedicated scalar `UR`/`UIADD3`/`ULDC` Uniform Datapath.
  - `crates/victory-shader/src/emit/shader.rs:557-574, 908-910`, `bitcode/opt.rs:912-922, 1095`, `victory-gpu/src/shader_cache.rs:65-78`: Infrastructure already tracks `flags::WAVE_OPS` (`SFI0` `0x4000`) and block-CSEs `Effect::Lanes`.
- **(b) Technique & GPL-3.0 Compatibility:**
  - Pure Rust **RDNA2 Scalar Uniformity Provenance Filter** (~140 LOC, **zero new crates, GPL-3.0 compatible**), modeled on LLVM `GenericUniformityAnalysis` + Mesa `nir_divergence_analysis` (`VICTORY_NV_UNIFORM_PROMOTE` bitmask: `1=CS`, `2=+MS/VS`, `4=+PS`, active on `host_max_wave() == 32 && !host_rdna()`):
    - Anchor provably wave-uniform non-`cbufferLoadLegacy` `s_buffer_load_dword*` / `memory_smem` roots (`lower.rs:6206, 6224, 6263, 6288`) and uniform-dominated `SGPR` loop-header phis with **`dx.op.waveReadLaneFirst.i32` (opcode 118)**, triggering NVIDIA `R2UR` propagation across all downstream `SALU` arithmetic & addressing.
    - **Strict Soundness Exclusions (beyond `AntoninMichelq` `HOT_SHADERS`):** Exclude `waterfall.loads`, `waterfall.reads`, `lane_copied`, paired `lane_scalars`, `cbufferLoadLegacy` (already `ULDC`), and any `SGPR` escaping a temporally divergent natural loop (`avatarmanz#184` lesson). On `Ps` (bit 4), restrict strictly to uniform-address root/CBV scalar loads where 2×2 quad helper lanes share identical uniform inputs.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Never touches `d16` vector `MUBUF` (G#5); checks `OPTIONS1::WaveOps` (G#6); keeps MS gated behind bit `2` until `audit_vfx`/`audit_ptx` mesh PSO validation passes; adds `VICTORY_NV_UNIFORM_PROMOTE` to `shader_cache.rs:65-78` (G#7).
- **(d) Impact vs Risk:** **-15–30% VGPRs** on SGPR-heavy CS/MS/PS (+1–2 occupancy tiers on SM 12.0's 48-warp SM), **+1.5–4.0 ms/f GPU gain**, and compounds directly with Paired-Lane VGPR relief (`2.3`). Low (~140 LOC) / **Low Risk**.
- **(e) Spike Verification Criteria:** Run `victory.exe translate --jobs 1 --validate --pipelines` across `audit_vfx` (154) + `audit_ptx` (300) for `VICTORY_NV_UNIFORM_PROMOTE=1,3,7` (`0` validator/PSO failures, `0` diff regressions); verify `>= 10%` VGPR reduction on top 5 heavy compute shaders via Nsight Compute / SASS dump.

---

#### Proposal 2.3 — Paired-Lane Register-Pressure Relief: Half-Scalarization, Rematerialization & Liveness Splitting

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-shader/src/emit/lower.rs:1633-1645, 2540-2605, 4139-4150` + paired-lane `twin` lowering: Running 2 console lanes/thread eliminates all inter-wave barriers, but doubles 128+ VGPR console compute shaders (`water_shading`, `GpuParticleEmit`, `CS_DefragHeap_ComputeRelocations`, `CS_CollectTriangles_Meshlets`) past Blackwell SM 12.0's hard **`255` regs/thread** ceiling into off-chip DRAM `STL`/`LDL` spills (and 8-warp = 16.7% occupancy). Hoisting `clane`/`thread_id` to `self.s.entry` (`lower.rs:4142-4149`) permanently burns 2 regs/value across the entire shader.
- **(b) Technique & GPL-3.0 Compatibility:**
  - Pure Rust compiler pass (~350 LOC, **zero new crates, GPL-3.0 compatible**, inspired by Mesa ACO + LLVM `LiveRangeEdit`/`MachineSink`, gated by `VICTORY_PAIRED_OPT`):
    1. **Half-Lane Uniform Deduplication (`uniform_ssa: FixedBitSet`):** Seed from non-`lane_scalars` `SGPR`s, `WaveActiveOp`/`v_readfirstlane`/`s_bcnt1` results, and transitive closure over unguarded/uniform-guarded `VALU` ops. Emit **1 DXIL instruction & 1 Phi** bound to both `lo` and `hi` (combined with `2.2`, drops cost from **2 VGPRs → 0 VGPRs + 1 `UR`**!).
    2. **Post-Lowering `remat_and_sink()` (`bitcode/opt.rs`):** For shaders with `> 80` live SSA values across block boundaries, re-emit cheap ops (`threadId`, `waveGetLaneIndex`, `gep`, `bitcast`, 1-op const-RHS `Add`/`And`/`Or`/`Shl`/`LShr`) right before uses separated by `> 16` instructions or barriers/loops (`use_count <= 3`).
    3. **Intra-Block Sequential Half-Execution (Liveness Splitting):** In straight-line runs with no cross-lane ops, barriers, or aliasing memory writes, emit all `lo` ops to completion before `hi` ops — cutting intra-block temporary VGPR peaks **30–50%**.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Zero barriers, zero loop widening (G#1); SSA-exact transformations; key `VICTORY_PAIRED_OPT` in `shader_cache.rs` (G#7).
- **(d) Impact vs Risk:** **-25–40% paired-lane VGPRs** (pulling 140-VGPR console shaders from ~280 regs [DRAM spill] down to ~170–200 regs [0 DRAM spill]). Medium (~350 LOC) / **Low–Med Risk**.
- **(e) Spike Verification Criteria:** Fuzz-verify `remat_and_sink()` with `opt.rs` randomized differential interpreter (`opt.rs:2176`); verify recovered paired-lane compute shaders on `audit_vfx` + `audit_ptx` with `0` TDRs and reduced live-value census / Nsight Compute register count.

---

#### Proposal 2.4 — Native DXIL 16-Bit Packing (`half` / `i16`, SM 6.2+ `NATIVE_16BIT_OPS`) for `v_pk_*` & `valu16`

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-shader/src/emit/lower.rs:2222-2233, 8471-8525, 9160-9549, 9659-9772`: Each `v_pk_fma_f16`/`v_pk_add_f16`/`valu16` instruction explodes into **14–22 DXIL ops** (`And 0xFFFF` → `legacyF16ToF32` → `f32` op → `legacyF32ToF16` × 2 + pack).
  - `crates/victory-shader/src/emit/bitcode.rs:28-39, 613` (`-f16:32-` already in datalayout, `TypeDef::Half` missing) and `shader.rs:104-119, 892-929` (`flags::NATIVE_16BIT_OPS = 1 << 23` / `SFI0` `0x0080_0000` missing).
- **(b) Technique & GPL-3.0 Compatibility:**
  - Pure Rust (~400 LOC, **zero new crates, GPL-3.0 compatible**, `VICTORY_NATIVE_F16=1`): Emit `TypeDef::Half` (bitcode record `10`) + `fadd/fmul half`, `dx.op.tertiary.f16` (`FMad`, op 46), `dx.op.binary.f16` (`FMax`/`FMin`, ops 35/36) via lazy `Lower::halves: HashMap<Value, (V, V)>` (mirroring `Lower::floats` at `lower.rs:1634`), packing to `i32` only on raw-bit reads. Enables Blackwell **`HFMA2`/`HADD2`/`HMUL2`** (2× FP16 ops/cycle, 2 `half` values per 32-bit register).
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS G#1–#8 with strict G#5 scoping:** NEVER touch `d16` typed buffer loads (`bufferLoad.i32` / `t252`); restrict strictly to `VALU` ops; disable when `VICTORY_F16_NEAREST=1` is requested; preserve integer-bit `is_nan` checks (`VICTORY_NAN_EXACT`) against NVIDIA fast-math NaN folding; key `VICTORY_NATIVE_F16` in `shader_cache.rs`.
- **(d) Impact vs Risk:** **-40–60% DXIL size** on f16-heavy deferred/volumetric shaders + up to 2× FP16 math & halved f16 VGPRs. Med–High (~400 LOC) / **Medium Risk** (validator 1.6 16-bit overload & FP16 NaN/denormal quirks). **Tier-2 #10.**
- **(e) Spike Verification Criteria:** Pass `dxil.dll` validator 1.6 + RTX 5090 PSO build on `audit_vfx` + `audit_ptx`, plus `valu_tests.rs` differential tests within `<= 1 ULP` in f16 vs widened reference.

---

#### Proposal 2.5 — Bank-Conflict-Free Explicit Spill-to-LDS for Extreme Paired-Lane Shaders (`> 210` Live Values)

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-shader/src/emit/shader.rs:295-303`, `lower.rs:1418-1420` (`s.lds_dwords`): Worst-case 150–190 VGPR paired-lane compute kernels still risk >255 regs/thread DRAM spills (~350 cycles) despite using `< 8 KiB` of D3D12's 32 KiB TGSM (and SM 12.0's 128 KiB SMEM).
- **(b) Technique & GPL-3.0 Compatibility:**
  - Pure Rust (~300–400 LOC, **zero new crates, GPL-3.0 compatible**, inspired by CUDA 13 `.pragma enable_smem_spilling` + Mesa ACO LDS spilling, `VICTORY_LDS_SPILL=1`): Linear-scan live-value pressure estimator in `bitcode/opt.rs` triggers ONLY when peak live 32-bit values `> 210` and LDS fits. Uses **0-bank-conflict thread-private layout** (`spill_base + slot * group_threads_paired + flat_host_thread_id` -> consecutive lanes `0..31` hit banks `0..31`, **0 barriers**, ~28 cycles vs ~350 cycles DRAM), spilling only cold values outside inner loops.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS G#1–#8.** Enforce hard `(s.lds_dwords + spill_dwords) * 4 <= 24576` (`24 KiB`, preserving >=4–5 CTAs in SM 12.0's 128 KiB SMEM); execute strictly *after* `#336`'s `lds_title_dwords` OOB clamping so title OOB writes cannot corrupt spill slots.
- **(d) Impact vs Risk:** **1.5–3× speedup** on the worst 5–10 spilling paired compute kernels. High (~350 LOC) / **Medium Risk** (verify `nvwgf2umx.dll` doesn't re-hoist LDS loads into registers). **Tier-2 #10** — only build if Nsight Compute still shows `lmem_store/load > 0` after Prototype #5.
- **(e) Spike Verification Criteria:** Nsight Compute `lmem_store`/`lmem_load` drops to `0` on target paired-lane kernels with `0` visual/numerical diffs and `<= 24 KiB` TGSM.

---

#### Proposal 2.6 — Per-Shader Arena Allocation (`bumpalo`, `smallvec`, Fast Map Hasher, `fixedbitset`)

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-shader/src/ir.rs:85-111`: `Exit::successors` allocates a `Vec` per CFG edge; `Inst` (`reads`/`writes`) and `Phi::args` perform 2–3 heap allocs per RDNA2 instruction (10,000+ allocs for a 5K-inst shader, multiplied 2–4× when `emit/mod.rs:524-570` clones `Program`).
  - `crates/victory-shader/src/structure.rs:57-159, 411-446`: `Meets::none: Map<Box<[u32]>, usize>` allocates up to `262,144` individual boxed slices; `Bools::vars` does O(N²) linear scans; `Structured` uses SipHash maps and unfinalized `Fx` (`77-78`).
  - `crates/victory-shader/src/emit/bitcode.rs:148-165, 215-229`, `emit/bitcode/opt.rs:93-138, 257-273, 746-846, 1015-1168`, `emit/lower.rs`: `Op::Call`/`Phi`/`Gep` heap-allocate `Vec`s that `opt.rs:746-747` **clones on every CSE lookup** across 4 rounds; 60+ SipHash maps (`lower.rs` alone has 49); `Vec<bool>` instead of bitsets.
- **(b) Crates, Versions & GPL-3.0 Compatibility:**
  - **`bumpalo 3.20.4`** (`MIT OR Apache-2.0`), **`smallvec 1.16.6`** (`MIT OR Apache-2.0`, already in `Cargo.lock:438`; alt `tinyvec 1.13.3`), **`foldhash 0.2.0`** (`Zlib`) or **`rustc-hash 2.1.3`** (`Apache-2.0 OR MIT`), **`fixedbitset 0.5.9`** (`MIT OR Apache-2.0`), **`indexmap 2.14.2`** (`Apache-2.0 OR MIT`, already in `Cargo.lock:224`) — **100% GPL-3.0 compatible**.
  - Use one per-translation `Bump` arena for `Meets::none` slices & scratch, flat operand pool (`operands: Vec<V>` with `Copy` `Range32` on `Op::Call`/`Gep`, eliminating `opt.rs:746` `Vec::clone`) or `SmallVec`, unified fast hash maps, and `FixedBitSet` for `reached`/`live`/`Bools::vars`.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Strictly **bit-identical DXIL output** (zero semantic change); slashes multi-worker heap fragmentation on 32 GiB RAM.
- **(d) Impact vs Risk:** **-50–65% cold translation CPU time** (compounding with `belobug#226` & `avatarmanz#268/#269/#334`; 25K-shader corpus ~128 s → ~45–55 s), **>85% fewer per-shader allocs**, **-150–300 MiB** multi-worker RSS churn. Low (~300–450 LOC) / **Very Low Risk**.
- **(e) Spike Verification Criteria:** Pass `bitcode.rs:1249` (`written_bytes_unchanged`) and verify **0 byte diffs** (SHA-256 bit-identical DXIL) across all `audit_vfx` (154) + `audit_ptx` (300) shaders while measuring batch translate time & peak RSS reduction.

---

#### Proposal 2.7 — Targeted Algebraic Peephole & Cranelift-Style Acyclic E-Graph (`aegraph`) + `KnownBits` DXIL Shrinkage

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-shader/src/emit/bitcode/opt.rs:231-249, 499-695, 755-956` & `victory-gpu/src/pipeline/make.rs:4`: `nvwgf2umx.dll` PSO compiles take up to **3.4 s/shader** (scaling superlinearly $O(N^{1.4\text{–}1.8})$ with DXIL inst count $N$). `opt.rs::simplify()` misses high-frequency RDNA2-emulation idioms emitted by `lower.rs:5009-6326, 9625-9766` and `shader.rs:494, 505`:
    - Offset reassociation `(base + C1) + C2` and `((x << 2) + C1) >> 2`
    - `valu16`/`packed16`/`sdwa` unpack-of-pack (`(((x & 0xFFFF) | (y << 16)) & 0xFFFF) -> x & 0xFFFF`), nested masks `(x & M1) & M2`, `((x & 0xFFFF) << 16) >> 16`
    - Redundant `UMin(UMin(x, K1), K2)` and `UMin(x & M, K)` heap-limit clamps
    - Inverted-guard `select(xor(c, true), t, f) -> select(c, f, t)`, `bitcast(select(c, bitcast(a), bitcast(b))) -> select(c, a, b)`, `x ^ x -> 0`, `x - x -> 0`, `(x + C) - C -> x`, `icmp ne (xor a, b), 0 -> icmp ne a, b`
    - Missing forward 32-bit `KnownBits { zeros: u32, ones: u32 }`.
- **(b) Technique, Crates & GPL-3.0 Compatibility:**
  - **Runtime:** Pure Rust bounded **Cranelift-style Acyclic E-Graph (`aegraph`)** single-pass GVN + `KnownBits` inside `opt.rs::merge` (`< 1%` compile overhead, guaranteed $O(N)$ termination, zero phase-ordering traps). **NEVER run full equality saturation (`egg`/`egglog`) in the runtime JIT** (exponential e-class blowup).
  - **Offline Rule Synthesis Only:** `egg 0.11.0` (`MIT`) / `egglog 1.0.0` (`MIT`) strictly as a `dev-dependency` / `xtask` to empirically mine the top 25–40 highest-shrinkage rules from `audit_vfx`/`audit_ptx`, then compile them into zero-alloc `match` arms. **100% GPL-3.0 compatible.**
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** **Strict integer-only rule (G#5 & float safety):** NEVER reassociate or rewrite FP ops (`fadd`/`fmul`/`fcmp`), preserving exact NaN/`VICTORY_NAN_EXACT`/`f16_nearest_bits`/`d16` bits. Gate under new `VICTORY_SHADER_OPT` bit `128` (`ALGEBRA`, already hashed in `shader_cache.rs:87` — G#7).
- **(d) Impact vs Risk:** **-15–30% DXIL instructions** → **-15–35% cold `nvwgf2umx.dll` PSO compile time** (3.4 s worst-case → ~2.2–2.6 s), lower driver compiler RAM, leaner SASS across 100% of stages. Low (~250 LOC) / **Very Low Risk**.
- **(e) Spike Verification Criteria:** Fuzz-verify 10,000+ random programs via `opt.rs:2176` (`every_pass_leaves_what_random_programs_store`); measure DXIL instruction drop via `VICTORY_SHADER_CENSUS=1` (`emit/bitcode/census.rs`) and `nvwgf2umx.dll` PSO creation wall-clock speedup on `audit_vfx` + `audit_ptx`.

---

#### Proposal 2.8 — D3D12 Pipeline Caching & State Objects Modernization (`ID3D12Device9::CreateShaderCacheSession` + Stage 2 Generic Programs)

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/pipeline/library.rs:26-49, 362-670, 882-910`: Monolithic `ID3D12PipelineLibrary1` (`host-pipelines.bin`) bloats to **`1.35–1.49 GiB`**, causing multi-second stop-the-world `Serialize()` stalls every 20 s (`597-616`), `1.35 GiB` working-set spikes on 32 GiB RAM (requiring background `VirtualUnlock` trimming, `370-398`), mapped-file zero-page `DXGI_ERROR_DRIVER_INTERNAL_ERROR` hazards (`holds()`, `36-48, 882-910`), and total invalidation on driver updates (`487`).
  - `crates/victory-gpu/src/pipeline/host.rs:457-468, 611-1009`: Calls `CheckFeatureSupport(OPTIONS19)` per PSO; compiles ~60,000 monolithic blend/depth/RT-format variants (`0x1b8` overrides) over a few thousand unique DXIL shaders.
- **(b) D3D12 APIs & GPL-3.0 Compatibility:**
  - **Stage 1 (Win11 Inbox — Zero New Crates, 100% GPL-3.0 §1 Clean, already in `windows 0.62.2`):**
    - Replace/augment `ID3D12PipelineLibrary1` with free-threaded **`ID3D12Device9::CreateShaderCacheSession`** (`D3D12_SHADER_CACHE_MODE_DISK | D3D12_SHADER_CACHE_FLAG_DRIVER_VERSIONED`, `MaximumInMemoryCacheSizeBytes = 16 MiB`, `MaximumValueFileSizeBytes = 768 MiB`) + `ID3D12PipelineState::GetCachedBlob()` + `D3D12_CACHED_PIPELINE_STATE` keyed by `library::name(...)` (32-byte BLAKE3). O(1) incremental persistence, zero `1.35 GiB` `Serialize()` pauses, zero mapped-file zero-page risk. Hoist `OPTIONS19` to `OnceLock<bool>`.
  - **Stage 2 (Deferred — Agility SDK 1.618–1.620 Generic Programs / Collections / Partial Graphics Programs):** `D3D12_STATE_OBJECT_TYPE_COLLECTION` + `D3D12_GENERIC_PROGRAM_DESC` + `ID3D12GraphicsCommandList10::SetProgram` (and 1.620 Partial Graphics Programs) to compile each VS/MS/PS once and fast-link state variants. **Never commit Microsoft `D3D12Core.dll` into the GPL repo**; support optional user-placed `.\D3D12\D3D12Core.dll` with inbox fallback.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Major 32 GiB RAM win (`16 MiB` RAM / `768 MiB` disk caps vs `1.49 GiB` mapped file); keeps `VICTORY_PSO_CACHE=session|library` selectable while empirically comparing warm-load speed on `nvwgf2umx.dll`.
- **(d) Impact vs Risk:** Stage 1 eliminates multi-second `Serialize()` hitches, **`~1.0–1.35 GiB`** working-set bloat, and mapped-file crashes (Medium ~220 LOC / **Low Risk**). Stage 2 is High / **Med–High Risk** (touches `list/thin.rs`, `draw.rs`, requires empirical RTX 5090 driver benchmark first — **Tier-2 #10**).
- **(e) Spike Verification Criteria:** Benchmark cold + warm reload of `audit_vfx` (154) + `audit_ptx` (300) under `VICTORY_PSO_CACHE=session` vs `library`, measuring warm-load ms, save latency, and peak working set on RTX 5090. Run a standalone 50-variant microbenchmark before considering Stage 2.

---

### Topic #3 — CPU Recording, Concurrency, Allocators & Decompression Architecture

#### Proposal 3.1 — 32 GiB Commit-Safe `mimalloc` Tuning & Per-Command-List `bumpalo` Recording Arenas

- **(a) Bottleneck & Exact Source Locations:**
  - `apps/victory/src/main.rs:1-280`, `crates/victory-gpu/src/copystat.rs:384-430`, `crates/victory-gpu/src/residency.rs:23, 45-147`: Core v1 adopts `mimalloc 0.1.52` (`-8.8 ms` standing), but lacks explicit 32 GiB Windows commit tuning or pressure coordination with `residency::refresh()` (`107-131`) / `allocation_error()` (`23`).
  - `crates/victory-gpu/src/list/thin.rs:66, 90-96, 111-163, 249-288, 483-491, 535-542, 595-666, 694-701`: Every command-list reset allocates `Arc::new(Recording)` (~100–250 lists/frame); 1024-word chunks contend on global `WORDS: Mutex<Vec<Vec<u64>>>` (`163`, retaining up to 1024 vectors even under `critical_commit()`); `put_with` (`120`) zero-fills bytes immediately overwritten by `copy_nonoverlapping` (`123`); `allocate_upload` (`541`) calls `Box::into_raw(Box::new(block))` on the title thread and `Box::from_raw` (`696`) on a worker thread.
- **(b) Crates, Allocator Tuning & GPL-3.0 Compatibility:**
  - **`mimalloc 0.1.52`** (`libmimalloc-sys 0.1.49`, `MIT`, **GPL-3.0 OK**) — beats `rpmalloc 0.2.0` (lacks granular `MEM_DECOMMIT` purge delay) and `snmalloc-rs 0.7.6` (CMake+C++20 friction, 16+ MiB super-slabs). If ever upgrading to `mimalloc3 0.1.60` (`MIT`), MUST override its `1000 ms` purge default.
  - **Mandatory Startup `mi_option_set` Profile (`limited_host_ram() <= 32 GiB`):**
    - `mi_option_purge_decommits = 1` (`VirtualFree(..., MEM_DECOMMIT)` returns real commit to `ullAvailPageFile`)
    - `mi_option_purge_delay = 25` ms (keeps hot 40 fps frame buffers warm without `0 ms` syscall thrash or `1000 ms` spike retention; aligns under `residency::sample_commit`'s 32 ms tick)
    - `mi_option_allow_large_os_pages = 0` & `mi_option_arena_eager_commit = 0` (prevents non-decommittable 2 MiB pinned pages & eager 1 GiB arena pre-commit)
    - Hook `mi_collect(false)` into `residency::refresh()` on pressure transition and `mi_collect(true)` into `residency::allocation_error()` (`E_OUTOFMEMORY`).
  - **`bumpalo 3.20.4`** (`MIT OR Apache-2.0`, **GPL-3.0 OK**): Pool `Recording` + pre-warmed `Bump::with_capacity(16 KiB)` (capped `<= 256 KiB` on recycle; cap pool at `<= 32` under `residency::pressured()`); replace `Box::into_raw(Box::new(Upload))` with an inline chunk `Vec<Upload>`; allocate `put_with` blobs uninitialized inside `Bump` (eliminating `resize(..., 0)` zero-fill).
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Actively prevents the `mimalloc` v3 `1000 ms` / large-page 32 GiB commit trap; preserves `bury_lag()` (`Recording` recycles strictly after `Recording::run()` hands ownership to `Detached`) and `VICTORY_HEAP=system` escape hatch.
- **(d) Impact vs Risk:** Retains full **-8.8 ms** `mimalloc` win while preventing **100–400 MiB** burst commit bloat, plus **-1.0 to -2.5 ms/f** CPU from `list/thin.rs` arena & inline `Upload`. Low–Med (~290 LOC) / **Low Risk**.
- **(e) Spike Verification Criteria:** Gate `thin.rs` refactor behind `VICTORY_THIN_ARENA=1` and log startup `VICTORY_HEAP_PURGE_MS` (default `25`). Pass `cargo test -p victory-gpu --lib` + 60,000-call MT recording microbench checking ns/call and peak `GetProcessMemoryInfo::PagefileUsage`.

---

#### Proposal 3.2 — Lock-Free, RCU & Cache-Aligned Concurrency Overhaul (`descriptor/host.rs`, `shadow.rs`, `watch.rs`, `list/thin.rs`, `queue/behind.rs`)

- **(a) Bottleneck & Exact Source Locations:**
  1. `crates/victory-gpu/src/descriptor/host.rs:83-100`: `Made::locks: [Mutex<()>; 512]` packs 4–8 locks per 64-byte L1 cache line while striping adjacent slots (`index % 512`), triggering MESI false-sharing storms across all 8 `victory-list-*` threads.
  2. `crates/victory-gpu/src/descriptor/host.rs:159, 162, 1721-1775, 2780-2792, 2912-2924`: `HostHeap::kept` allocates 737,855 `std::sync::Mutex` structs (~18–24 MiB); `HostHeap::dynamic` (`next: Mutex`) serializes all 8 recording threads + GPU release even with Core v1's `DynamicBits`.
  3. `crates/victory-gpu/src/shadow.rs:4759-4824, 5237-5267, 5346-5403`: `found()` executes **two `SeqCst` loads + `fence(SeqCst)` (`mfence`, ~25–40 cycles)** on **every single cache hit** (100k+/frame!); `LOOSE` (`RwLock<BTreeMap>`) lacks a TLS cache; `EXACT` (`Mutex<BTreeMap>`) exclusively locks every unaligned view lookup.
  4. `crates/victory-gpu/src/watch.rs:123-165, 647-757, 1416-1433, 1866-2020, 2565-2645`: Global `JOURNAL: RwLock` bounces reader cache lines during `nothing_new()`/`writes()`; single global `GUARDS: Mutex` is acquired inside Windows VEH (`on_write`, line 2620) AND held across `VirtualProtect` syscalls!
  5. `crates/victory-gpu/src/list/thin.rs:133-169, 232-262, 309-317`: Triple-mutex chunk handoff (`WORDS` + `recording.inner` + `READY`) per 1024 words.
  6. `crates/victory-gpu/src/queue/behind.rs:113-373`: `Lane::step()` locks/unlocks `self.state` 5–7× per step (`275–365`) and waits on `wait_timeout(1 ms)` (`234`, coarse 15.6 ms OS tick).
- **(b) Crates, Versions, Algorithms & GPL-3.0 Compatibility (All `MIT` / `Apache-2.0`, 100% GPL-3.0 OK):**
  - **`parking_lot 0.13.0`**: Wrap `Made::locks` in `#[repr(align(64))] struct PaddedLock(parking_lot::Mutex<()>)`; replace `HostHeap::kept` locks (**-6 to -12 MiB RAM**, or upgrade to wait-free `seize 0.5.1`); shard `watch::GUARDS` into **64 cache-padded shards** by `block >> 10` (64 MiB VA stripe, ascending shard-index lock order for aliases, wait-path allocation-free for VEH safety); coalesce `Lane::step()` locks from 6 → 2.
  - **Per-Worker Sharded Dynamic Descriptor Slabs (pure Rust):** 8 × 4096-slot private slabs carved strictly inside the `262,144` dynamic ring, falling back to global `DynamicBits` on overflow (zero mutex on common 1–64-slot allocations; preserves G#2 exact split).
  - **`arc-swap 1.9.5`**: Replace `shadow::BUFFERS` + TLS `SeqCst` `mfence` with wait-free `ArcSwap<Vec<BufferSpan>>` (L1/L2-resident sorted binary search over ~100–500 buffers, 3–5× faster than `BTreeMap`!) and snapshot `watch::JOURNAL.ahead`.
  - **`papaya 0.2.5` + `seize 0.5.1`**: Lock-free/wait-free concurrent hash maps for `shadow::LOOSE` & `EXACT` fast-path lookups (`!fine()`).
  - **Lock-Free 2-Level `watch::JOURNAL.written` Piece Table (pure Rust, mirroring `LANDED` at `watch.rs:1441`):** Wait-free `nothing_new()`/`asked()`, ~1–2 MiB for 8–16 GiB VA space.
  - **`rtrb 0.4.1`**: Wait-free cache-padded SPSC chunk ring per active `Recording` (`Front` → `Recording`), notifying `READY` only on `scheduled: false -> true` CAS.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Strictly preserves `737,855 / 262,144` heap (G#2), `bury_lag() = 16` (G#3), `REMAPPED` semantics (G#4), and is memory-negative (**-6 to -12 MiB** net RAM, G#6).
- **(d) Impact vs Risk:** **-4.0 to -9.0 ms/frame CPU** (`-1.0..2.5 ms` Tier A `CachePadded`+`parking_lot`, `-1.5..3.0 ms` `arc-swap`+`papaya`, `-1.5..3.5 ms` `JOURNAL`+`GUARDS`+`rtrb`+dynamic slabs) + **-6 to -12 MiB RAM**. Phased into Low-risk Tier A (~200 LOC) and Low–Med-risk Tier B (~600 LOC; carefully enforce ascending shard-index lock order in `watch.rs` aliases).
- **(e) Spike Verification Criteria:** Pass all `victory-gpu` concurrency/residency/dynamic/watch tests + new 8-thread stress suite hammering `HostHeap::mirror`, `HostHeap::dynamic`, `shadow::find`, and `watch::nothing_new` under `VICTORY_THIN=1` with zero deadlocks/races.

---

#### Proposal 3.3 — DirectStorage Fast Whole-Buffer Inflate (`libdeflater`) + Idle-Shrinking TLS Scratch Pool

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-hle/src/modules/dstorage.rs:1028, 1393, 1411-1480`: Xbox Series assets are complete single-buffer **RFC 1950 `ZLIB`** (`const ZLIB = 1`) and/or **`BCPack`** (`0xf << 1`). `inflate()` (`1438-1480`) runs streaming `zlib_rs::Inflate` (`0.6.8`) in an `InflateFlush::NoFlush` loop, leaving **20–45%** single-core throughput on the table.
  - `crates/victory-hle/src/modules/dstorage.rs:632, 776-782, 1413, 1531, 1659`: `read_source()`, `execute()`, and `into_pages()` allocate and **zero-fill** up to 3 fresh multi-MiB `vec![0; len]` buffers per request across 16–32 workers, thrashing memory bandwidth and Windows commit headroom.
- **(b) Crates, DirectStorage 1.2 GDeflate Reality & GPL-3.0 Compatibility:**
  - **`libdeflater 1.25.0`** (`Apache-2.0` wrapper + `MIT` C lib, **GPL-3.0 compatible**, MSVC `cl.exe` via `cc` already required by `mimalloc`, runtime AVX2/AVX-512/BMI2): **~1.05–1.35 GB/s/core (+20–45% over `zlib-rs 0.6.8`)** via single-call `Decompressor::zlib_decompress(&src, &mut dst)`. *Preferred over `zune-inflate 0.2.54` (+5–15%, pure-Rust runner-up) and `isal-rs 0.5.3` (rejected: requires `nasm`/`yasm` on Windows).*
  - **DirectStorage 1.2 GDeflate / `nvCOMP` Rejection Proof:** Xbox archives are serial RFC 1950 `ZLIB`, NOT 32-stream GDeflate; offline transcoding violates read-only game folder rules (+100 GB SSD bloat); `nvCOMP` is proprietary (GPL-incompatible) and under-utilizes GPU SMs on 64 KiB–1 MiB serial Huffman chunks vs 16 CPU cores running `libdeflate` at 15–20 GB/s aggregate. *(Future GPL-clean GPU offload opportunity: HLSL compute shader for parallel **`BCPack`** texture block unpacking if `bcpack_workers` at `dstorage.rs:811-814` ever saturate CPU.)*
  - **Bounded Idle-Shrinking TLS Scratch:** Per-worker `RefCell<Scratch { src, mid, dst }>` reusing capacity without repeated zero-fill; calls `shrink_to(0)` on any buffer `> 4 MiB`, on `residency::pressured()`, or after 2 s worker idle (`dstorage.rs:780`) so idle workers hold **0 MiB** commit!
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Zero game-folder writes; lowers peak commit spikes on 32 GiB RAM; keeps `VICTORY_INFLATE=libdeflate|zlib` fallback.
- **(d) Impact vs Risk:** **+20–45% ZLIB inflate/core**, **-30–60% streaming alloc/page-fault churn**, faster world/cutscene loads with less CPU stealing from `victory-list-*`. Low (~120 LOC) / **Very Low Risk**.
- **(e) Spike Verification Criteria:** Pass `cargo test -p victory-hle --lib -- dstorage` (`dstorage.rs:1904` bit-exact roundtrip vs `zlib-rs`, mapping `InsufficientSpace` to `INVALID_DATA`) + 512 MiB 16-thread mixed-chunk inflate bench verifying `>= 20%` speedup and `0 MiB` idle scratch retention.

---

### Topic #4 — 32 GiB Commit & VRAM Residency Intelligence

#### Proposal 4.1 — Byte-Weighted Intrusive Scan-Resistant S3-FIFO Eviction (vs W-TinyLFU / CLOCK-Pro / DuckDB)

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/resource.rs:2016-2138`, `host.rs:149-207, 374-401`, `texture.rs:517-546`, `shadow.rs:2811-2845, 5045`, `pool.rs:51-64, 311-336`: All eviction sweeps use **pure time-since-last-use age thresholds** (`vram_keep` up to `600 s` < 88% VRAM; `ram_idle_ms` `10 s/5 s/2 s`). During driving/cutscene scans, transient one-hit-wonder textures and 4 MiB loose windows (`3.3 GiB` across 803 windows at `shadow.rs:5045`; `4,241 MiB` live staging at the `277 MiB` commit cliff) stay alive until VRAM hits 88% or commit hits `< 1.5 GiB`, triggering violent sweeps of `61k–88k` textures (`31 GiB`)—evicting **`13k–24.7k` (`12 GiB`!) recurring hot textures** that must immediately re-detile and re-upload!
- **(b) Algorithm Showdown & GPL-3.0 Compatibility:**
  - **SOSP '23 S3-FIFO (Winner)** — implemented as **~250 LOC original intrusive Rust (`crates/victory-gpu/src/evict.rs`, zero external crates, 100% GPL-3.0 compatible; ref `quick_cache 0.7.0` `MIT`, `s3-fifo 0.1.8` `MIT OR Apache-2.0`)**:
    - Outperforms **W-TinyLFU (`moka 0.12.16`)** (higher hit-path ring/sketch/SLRU lock cost; awkward with ref-counted COM objects), **CLOCK-Pro / RocksDB `HyperClockCache`** (scan dilution + distorted hands on variable 4 KiB–32 MiB textures), and **DuckDB** (no Ghost re-admission).
    - **Lock-Free Hit Path (~2 ns):** 1-byte `cache_freq: AtomicU8` (`0..=3`, incremented at most once per frame/moment window so 50 draws in 1 cutscene frame count as 1 hit, not 3!).
    - **Commit-Coupled $S / M / G$ Queues (`VICTORY_EVICT_S3FIFO=1`):** Dynamic VRAM target `T_vram = min(vram_budget * 0.85 - card_kept - targets_kept, commit_safe_cap)` where `commit_safe_cap` shrinks proactively when `ullAvailPageFile < 4 GiB` (honoring WDDM 1:1 VRAM-to-commit!). New textures enter Small FIFO $S$ (`15%` of `T_vram`, or tightened to `64 MiB` under commit `< 3 GiB`) unless in Ghost FIFO $G$ (max 65,536 keys = 1 MiB RAM -> direct to $M$). Evicting $S$ tail promotes `freq >= 1` to Main $M$ (`85%`) and destroys `freq == 0` one-hit wonders via `host::retire()`! Pinned objects (`strong_count > 1 || host::references > 1 || !long_ago(used, 1000, 4)`) skip safely. Apply matching tight $S$ caps (`128 MiB` staging, `256 MiB` loose windows) to `texture.rs` & `shadow.rs`.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Never drops bindless-referenced textures (`host::references == 1`, avoiding `nv-corgansm` R5 blank slots, G#2); every eviction routes through `host::retire()` respecting `bury_lag() = 16` (G#3); directly fights WDDM 1:1 commit pressure on 32 GiB RAM + Series S (G#6).
- **(d) Impact vs Risk:** **-1.5 to -4.0 GiB peak 32 GiB Windows Commit Charge** (eliminating the `34.42 GiB / 1.30 GiB headroom` OOM cliff); cuts **`12 GiB` texture re-upload thrash by 50–75%** (**-5 to -20 ms** traversal spikes). Medium (~250–350 LOC) / **Low Risk**.
- **(e) Spike Verification Criteria:** Deterministic unit tests on `S3Fifo<K>` proving: (i) 10,000 one-shot scan textures cannot evict 500 hot recurring textures from $M$ (>50% miss-ratio drop vs pure-age), (ii) pinned objects (`refcount > 1`) never evict, (iii) Ghost hit promotes directly to $M$, (iv) 100% of evictions exit via `host::retire()`.

---

#### Proposal 4.2 — Async `EnqueueMakeResident` Paging + Event-Driven OS Budget Watcher + `SetResidencyPriority` Tiers

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/host.rs:209-351, 8608, 9495, 9584, 9637`, `pool.rs:96, 122-124, 180, 525-545`, `resource.rs:496, 512, 560, 573, 2542`: Every heap/resource creation calls blocking `ID3D12Device::MakeResident()` (`host.rs:332`) PLUS `mapped()` (`247-319`), acquiring global `ASIDE: Mutex`, executing a 16-byte dummy copy on an aside Copy queue, and blocking in `WaitForSingleObject(INFINITE)` (`303`) — causing up to **212,000 synchronous CPU stalls (~60.8 s/session)** to work around `run n08`/`n11` GPU VA page-table races.
  - `crates/victory-gpu/src/host.rs:424-452, 9375-9409`, `resource.rs:1742-1755`, `shadow.rs:400, 510, 546, 5203`, `residency.rs:45-56`: Blind 100–1000 ms `QueryVideoMemoryInfo` polling misses sudden `> 1 GiB` WDDM budget drops; zero `SetResidencyPriority` tiering anywhere in the repo.
- **(b) Windows/D3D12 APIs & GPL-3.0 Compatibility:**
  - **100% Inbox Win11 APIs (`windows 0.62.2` / `windows-sys 0.61.2`, ZERO new crates, GPL-3.0 §1 clean):**
    1. **`ID3D12Device3::EnqueueMakeResident` (`VICTORY_ASYNC_RESIDENT=1`):** Non-blocking CPU submission to the WDDM Paging Queue signaling `PAGING_FENCE` **after** physical allocation AND GPU VA page-table updates complete — **eliminates `Aside` dummy Copy queue completely!**
       - *Pooled 64 MiB heaps (`pool.rs:180, 534`):* Store `block.resident_fence = v`; extend `Ripe::is()` (`pool.rs:122-124`) with `paging_fence.GetCompletedValue() >= block.resident_fence` (**0.0 ms CPU wait**, guaranteed GPU VA visibility!).
       - *Committed textures/buffers (`resource.rs`, `host.rs`):* Batch multiple pageables; insert single GPU-side `direct_queue.Wait(&paging_fence, pending)` before `ExecuteCommandLists`; gate live bindless slot publication (`VICTORY_SHOW_NEW_LATER`) on `paging_fence >= resident_fence` to preserve `n08`/`n11` safety!
    2. **Event-Driven Budget Watcher (`IDXGIAdapter3::RegisterVideoMemoryBudgetChangeNotificationEvent` + `CreateMemoryResourceNotification(LowMemoryResourceNotification)`):** One 0%-CPU sleeping watcher thread updates lock-free budget/commit atomics in **< 1 ms** (eliminating `QueryVideoMemoryInfo` syscalls from `room_lately()` & `shadow.rs`) and triggers immediate S3-FIFO / `pool::room()` trims.
    3. **`ID3D12Device1::SetResidencyPriority` Tiers:** `MAXIMUM` (`0xC8000000`) for 1M view/sampler heaps & command allocators; `HIGH` (`0xA0000000`) for RTs, depth twins, and card-side UAV/BVH buffers; `NORMAL` (`0x78000000`) for active S3-FIFO $M$ pool heaps; `LOW` (`0x50000000`) for probationary $S$ / resting heaps & cold `LOOSE` windows.
    4. **Explicit `ID3D12Device::Evict()` Caveat:** `Evict()` keeps WDDM Commit Charge 1:1 unchanged — **never use `Evict()` to fight 32 GiB commit pressure** (use S3-FIFO destruction `4.1`).
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Strengthens 1M heap residency (`MAXIMUM`, G#2) and `n08`/`n11` GPU VA safety; strictly preserves `bury_lag()` (G#3).
- **(d) Impact vs Risk:** **Eliminates 50–300 ms loading/streaming hitches** (~212k blocking waits → 0.0 ms async fence waits), **-2 to -8 ms/f average**, **< 1 ms** WDDM budget reaction, `0 MiB` RAM/VRAM cost. Low–Med (~280–350 LOC) / **Low Risk** (if any driver lags on GPU VA visibility, GPU-queue `Wait` + `VICTORY_SHOW_NEW_LATER` fallback remains 100% CPU-non-blocking).
- **(e) Spike Verification Criteria:** Pass `cargo test -p victory-gpu --lib -- pool:: residency` + new RTX 5090 hardware stress test (modeled on `indirect::tests::new_blocks_under_readers`, `pool.rs:96`) allocating 256 × 64 MiB heaps via `EnqueueMakeResident` under active Direct-Queue bindless compute reads: assert `GetDeviceRemovedReason() == S_OK`, `SetResidencyPriority == S_OK`, and `> 10×` lower CPU allocation latency.

---

#### Proposal 4.3 — Scoped D3D12 Enhanced Barriers (`ID3D12GraphicsCommandList7::Barrier`) + Win11 24H2 Inbox Strategy

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/list.rs:2136-2163` (`barrier_groups`): **Console title already emits D3D12 Enhanced Barrier groups**, yet VIctory ignores `_groups` and emits a blanket pipeline-wide legacy **NULL `UAV_BARRIER`** (`pResource = None`), draining all Blackwell SMs!
  - `crates/victory-gpu/src/list.rs:789-801` (`barrier`), `1559-1589` (`sync`), `host.rs:4471-4479` (`card_before` before `CARD_COMPARE` piece hashing), `host/send.rs:280-322`, `host.rs:6635-6727`, `texture.rs:896-910`: Repeated pipeline-wide NULL UAV drains & legacy promotion/decay tracking.
- **(b) D3D12 APIs & GPL-3.0 Compatibility:**
  - **Win11 24H2 Inbox `OPTIONS12.EnhancedBarriersSupported` + `ID3D12GraphicsCommandList7::Barrier` (`windows 0.62.2`, ZERO new crates, ZERO proprietary DLLs, GPL-3.0 §1 clean; `VICTORY_ENHANCED_BARRIERS=1`):**
    - *Spec Interop Law:* `D3D12_BUFFER_BARRIER` (no layouts) and `D3D12_GLOBAL_BARRIER` interoperate cleanly on legacy command lists without touching legacy texture subresource state tracking!
    - **Phase 1 (Zero-RE, ~120 LOC):** Replace NULL `UAV_BARRIER` at `host.rs:4471` & `host/send.rs:280` with exact `D3D12_BUFFER_BARRIER`s scoped to `plan.ranges` (`ALL_SHADING/UAV -> COMPUTE_SHADING/SRV`); replace `list.rs:795, 1559` with stage-scoped `D3D12_GLOBAL_BARRIER` (e.g., CS→CS letting Pixel/Vertex/Copy overlap). Add one-shot diagnostics hex-logger for `_groups` at `list.rs:2141`.
    - **Phase 2 (~250 LOC):** Once 1-frame diagnostics capture confirms Xbox GDK `D3D12X_BARRIER_GROUP` bitfields, forward `GLOBAL` and `BUFFER` groups directly to `ID3D12GraphicsCommandList7::Barrier(...)`, keeping `TEXTURE` groups on `ensure_state()` until an optional Phase 3 full texture-layout migration (avoiding mixed legacy+enhanced texture subresource overhead).
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Runtime-gated on `OPTIONS12.EnhancedBarriersSupported` with clean legacy fallback; `0 MiB` RAM/VRAM cost; never commits Agility SDK DLLs into GPL repo.
- **(d) Impact vs Risk:** **-1 to -4 ms GPU time** on RTX 5090 (recovering Blackwell SM occupancy & compute/graphics overlap; scales upward once Prototypes #1–#2 clear CPU bottlenecks). Phase 1: Low / **Low Risk**; Phase 2: Medium / **Medium Risk** (under-synchronization verification). **Tier-2 #8.**
- **(e) Spike Verification Criteria:** D3D12 Debug Layer (`VICTORY_D3D12_DEBUG=1`) compute+graphics unit test proving `0` validation errors combining `D3D12_BUFFER_BARRIER`/`D3D12_GLOBAL_BARRIER` with legacy texture transitions, plus RTX 5090 GPU timing delta & visual check.

---

#### Proposal 4.4 — Write-Only ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` for `HostList::scratch` + Hard Anti-UAV Guard

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/host.rs:9518-9596` (`mapped_card_buffer`) & **Latent Bug at `crates/victory-gpu/src/shadow.rs:519`**: Calls `host.mapped_card_buffer(size, true)` requesting `D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS` on `GPU_UPLOAD` — the exact **Trap T4a** anti-pattern!
  - `crates/victory-gpu/src/host.rs:1846-1978, 3251, 6956-7002`: `HostList::scratch` (`SPARE_MOST = 128 MiB` on 32 GiB) allocates write-only dynamic CBVs/VBVs/IBVs in system-RAM `D3D12_HEAP_TYPE_UPLOAD`, forcing RTX 5090 shaders to read constants/vertices across PCIe instead of 1.8 TB/s GDDR7. (`host/send.rs:126-160` previously showed `-5.0 ms` GPU copy gain from `GPU_UPLOAD` but regressed CPU `3 -> 8–9 ms` because it ran single-threaded on submit without NT stores.)
- **(b) D3D12 APIs, Microarchitecture & GPL-3.0 Compatibility:**
  - Win11 24H2 inbox `OPTIONS16.GPUUploadHeapSupported` (`windows 0.62.2`) + `std::arch::x86_64::_mm256_stream_si256` (**zero new crates, GPL-3.0 clean**):
    1. **Hard Compile-Time Anti-UAV Guard (Immediate Free Fix):** Remove `written: bool` from `host.rs:9541` (hard-code `D3D12_RESOURCE_FLAG_NONE`) and fix `shadow.rs:519` + assert `!shadow.written()`.
    2. **Bounded Write-Only `HostList::scratch` (`VICTORY_SCRATCH_BAR=1`):** Place multi-thread-recorded, 100% write-only `HostList::scratch` chunks in `GPU_UPLOAD` up to `128 MiB` (`ALIVE[2] < 128 MiB`, auto-falling back to `UPLOAD` when `residency::pressured()` or VRAM `> 80%`, per `vkd3d-proton` HVV budget discipline). Write `>= 256`-byte chunks via aligned AVX2 non-temporal stores (`_mm256_stream_si256` + `_mm_sfence()` at flush) to emit full 64-byte PCIe Gen5 Write-Combining bursts off the submit thread.
    3. **Secondary Follow-Up:** Parallelize `send::take` (`host/send.rs:251`) onto `wide()` workers with `_mm256_stream_si256` to unlock `VICTORY_SEND_BAR=1`'s proven `-5.0 ms` GPU copy win once CPU-unblocked.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Eliminates **Trap T4a** at compile time; **0 MiB net 32 GiB commit delta** (shifts `<= 128 MiB` from `UPLOAD` to `GPU_UPLOAD` under 1:1 WDDM commit); `HostList::reset()` already enforces `bury_lag() = 16` (G#3).
- **(d) Impact vs Risk:** **-1 to -3 ms GPU time** (`0 MiB` net commit) + fixes latent UAV bug. Very Low (~80 LOC) / **Low Risk**. **Tier-2 #9** (post-CPU unlock; land 5-line anti-UAV fix immediately!).
- **(e) Spike Verification Criteria:** RTX 5090 unit test verifying `GPU_UPLOAD` + `D3D12_RESOURCE_FLAG_NONE` CBV/VBV byte-exact reads and compile-time impossibility of `ALLOW_UNORDERED_ACCESS`; live `VICTORY_AB=VICTORY_SCRATCH_BAR` verifying `0` recording-thread CPU regression.

---

### Topic #5 — Playability, Frame Pacing, Audio & Blackwell RTX 5090 Features

#### Proposal 5.1 — Microstutter-Free Frame Pacing (Waitable Tearing Flip SwapChain + Hybrid Spin-Sleep Pacer)

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/host.rs:8641-8643, 8986, 9043, 9079, 9108-9159, 9258-9305`: `BUFFERS = 2` under `FLIP_DISCARD` with `Flags: 0` (missing `FRAME_LATENCY_WAITABLE_OBJECT` & `ALLOW_TEARING`), never calls `SetMaximumFrameLatency`, and calls `Present(0, 0)` — preventing G-Sync/VRR Hardware Independent Flip while letting DXGI queue 3 frames of hidden latency; `ResizeBuffers` (`9043`) hard-codes `Flags(0)`.
  - `crates/victory-gpu/src/queue/behind.rs:234`: `wait_timeout(1 ms)` wakes on Windows' coarse 15.6 ms timer tick, injecting erratic submission jitter.
- **(b) Windows/DXGI APIs & GPL-3.0 Compatibility:**
  - **100% Inbox Win32/DXGI (`windows 0.62.2` / `windows-sys 0.61.2`, ZERO new crates, GPL-3.0 §1 clean)**, modeled on **Special K & RTSS Front-Edge Sync**:
    1. Under `VICTORY_WAITABLE_SWAPCHAIN=1` + `VICTORY_ALLOW_TEARING=1`: query `IDXGIFactory5::CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING)`, create swap chain with `BufferCount = 3`, `Flags = FRAME_LATENCY_WAITABLE_OBJECT | ALLOW_TEARING`, call `SetMaximumFrameLatency(1)` (`VICTORY_MAX_FRAME_LATENCY=1..2`), and pass exact `flags` to `ResizeBuffers` (`host.rs:9043`).
    2. Wait on `WaitForSingleObjectEx(p.waitable, 1000, false)` immediately before `GetCurrentBackBufferIndex()` (`host.rs:9079`), keeping render-queue depth at **1 frame** without stalling on single late frames.
    3. **Hybrid High-Res Waitable Timer + QPC Spin-Sleep Pacer (`VICTORY_PACE_FPS=<f64>`):** Persistent `CreateWaitableTimerExW(..., CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, ...)` (0.5 ms sleep granularity without global `timeBeginPeriod(1)`) sleeps until `0.8 ms` before `next_deadline_qpc`, then spins with `std::hint::spin_loop()` (`_mm_pause`) to QPC target; resets deadline cleanly on hitches (no burst catch-up!). Reuse the same high-res timer for `queue/behind.rs:234` (`0.5 ms` wakeup).
    4. Pass `Present(0, DXGI_PRESENT_ALLOW_TEARING)` when `VICTORY_VSYNC=0` (windowed/borderless -> true G-Sync/VRR Independent Flip!) and `Present(1, 0)` when `VICTORY_VSYNC=1` (never combine `ALLOW_TEARING` with `SyncInterval > 0`).
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** 3rd back buffer adds only `~15–32 MiB` VRAM/commit; preserves Series S `compose.rs` two-plane presenter (`host.rs:9108-9159`, G#6); properly `CloseHandle`s waitable/timer handles in `Drop for Presenter` (G#8).
- **(d) Impact vs Risk:** Paced frame-time variance drops from **±3–8 ms → `< 0.05 ms`**; display latency drops **-16 to -33 ms** (`< 1.5%` of 1 core for 0.5 ms spin). Low (~130 LOC) / **Low Risk**.
- **(e) Spike Verification Criteria:** Unit tests for `Pacer` QPC deadline convergence & hitch-reset; validate on RTX 5090 with Core v1's p95/p99 `Meter` (`avatarmanz#272`) and F3 frame-time graph (`belobug e942896`) plus clean window resize (`ResizeBuffers` `S_OK`).

---

#### Proposal 5.2 — High-Polling-Rate (1000–8000 Hz) Win32 Raw Input (`GetRawInputBuffer`) + `1€` Filter for `VICTORY_KBM_PC`

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-hle/src/modules/gameinput.rs:62, 418-423`, `host.rs:9325, 9788-9845` + Core v1's `belobug#295` (`MouseLook` / `Host::mouse_pad`): `POLL = 8 ms` via `std::thread::sleep` effectively polls at ~64 Hz (15.6 ms OS tick); `GetCursorPos` + `SetCursorPos` loses deltas between calls, inherits Windows mouse acceleration/DPI scaling, truncates sub-pixel micro-aim, and escapes unclipped windows; constant `45 ms` exponential decay (`HALF_LIFE_SECS = 0.045`) adds floaty overshoot on fast flicks.
- **(b) Win32 APIs, DSP Algorithm & GPL-3.0 Compatibility:**
  - **100% Win32 System APIs + Pure Rust Math (~180 LOC, ZERO new crates, GPL-3.0 §1 clean; add `Win32_UI_Input` feature to existing `windows-sys`):**
    1. Dedicated `THREAD_PRIORITY_HIGHEST` thread owning a hidden `HWND_MESSAGE` window registered with `RegisterRawInputDevices` (`RIDEV_INPUTSINK`, mouse page `0x01`/`0x02`) — never hooks/stalls the title's WndProc; uses RAII **`ClipCursor(&client_rect)`** while mouse-look is active.
    2. **Batched `GetRawInputBuffer` Drain (8000 Hz Stutter-Proof):** Drains all queued `RAWINPUT` packets per syscall into a stack `[u64; 1024]` buffer via `NEXTRAWINPUTBLOCK` (reducing 8,000 syscalls/sec → `<= 500`/sec, matching VALORANT's Raw Input Buffer); detects `MOUSE_MOVE_ABSOLUTE` for automatic RDP/Parsec fallback.
    3. **Sub-Pixel `f64` Accumulator + One Euro (`1€`) Filter (Casiez et al., 35 LOC):** Adapts cutoff $f_c = f_{c,\min} + \beta \cdot |\hat{\dot{v}}|$ — smooths 8 kHz micro-tremor at low speed (`1.5–3.0 Hz`) while opening to `> 100 Hz` on fast flicks (**zero 45 ms floaty tail!**), followed by deadzone remapping (`[eps, 1.0] -> [0.14, 1.0]`, configurable `VICTORY_MOUSE_CURVE = 0.85`).
    4. Replace 8 ms `thread::sleep` (`gameinput.rs:420`) with a **2 ms (500 Hz)** `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` loop.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Zero per-poll heap allocs (`< 64 KiB` stack, G#6); opt-in under `VICTORY_KBM_PC=1` with `VICTORY_RAW_MOUSE=0` escape hatch and panic-safe RAII `ClipCursor(null)` release on focus loss / `Esc` / `Drop` (G#8).
- **(d) Impact vs Risk:** Native PC-shooter camera feel at 1000–8000 Hz, **-10 to -14 ms** polling latency, zero dropped flicks or Windows accel distortion. Low (~180 LOC) / **Low Risk**.
- **(e) Spike Verification Criteria:** Unit tests verifying `OneEuroFilter` step/impulse/jitter response & deadzone curve across synthetic 125/1000/8000 Hz streams, `MOUSE_MOVE_ABSOLUTE` fallback, and RAII `ClipCursor` release on focus loss.

---

#### Proposal 5.3 — XMA Audio Real-Time Scheduling (MMCSS), Raised-Cosine Underrun Concealment & Scoped `rubato` Resampling

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-hle/src/modules/audio.rs:687-703, 1224`: `"victory XMA decoder"` runs at normal OS priority and parks with `park_timeout(2 ms)` (effectively 15.6 ms OS tick!) feeding a 4-block ring with only **5.3–10.7 ms** headroom (`1.33 ms/block` @ 48 kHz stereo) — starved whenever shader/PSO compiler threads saturate CPU cores!
  - `crates/victory-hle/src/modules/audio.rs:305-311, 539-543, 562-589` & `crates/victory-formats/src/xma.rs:657-667`: Ring starvation (`unwrap_or(0)`), `INPUT_INVALID`, ignored context word-8 overlap tail (`309-311`), and XMA frame errors (`xma.rs:657` zeroing the valid previous overlap-add tail!) write instantaneous non-zero→zero PCM steps (**loud clicks/pops**).
  - `crates/victory-hle/src/modules/audio.rs:326-360, 477, 615`: Allocates fresh `Vec::with_capacity(512 * ch)` on every decoded frame (~3,000–6,000 allocs/sec) and locks per-voice `Mutex` against FMOD's time-critical mixer thread (priority inversion!).
  - `crates/victory-hle/src/modules/audio.rs:10-15, 240-242, 612, 1386`: FMOD reads native-rate PCM (`24/32/44.1/48 kHz`) and resamples itself — **never blindly resample XMA rings** (would pitch-shift audio!).
- **(b) Win32 APIs, DSP & Crates (GPL-3.0 Compatibility):**
  - **Layer 1 & Layer 2 (ZERO New Crates, ~110 LOC, GPL-3.0 §1 clean):**
    1. Load `AvSetMmThreadCharacteristicsW(L"Pro Audio")` from `System32\avrt.dll` (`LOAD_LIBRARY_SEARCH_SYSTEM32`) for `"victory XMA decoder"` + replace `park_timeout(2 ms)` with a **1 ms** `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` timer (preserving `belobug#23`'s infinite `park()` when `active == 0`).
    2. Apply a **64-sample (`1.33 ms`) Half-Hann Raised-Cosine Fade-Out/In** $w[n] = \frac{1}{2}(1 + \cos(\pi n / N))$ strictly on `xma.rs:657` decode errors (preserving `out[0..256]` valid overlap tail!) and `audio.rs:539-589` starvation/recovery transitions (keeping clean frames 100% bit-exact!). Save/restore 256-sample MDCT overlap tail in context word 8 (`audio.rs:305`); reuse persistent `voice.scratch_pcm` (0 per-frame allocs).
  - **Layer 3 (Optional Follow-Up — `rtrb 0.4.1` + `rubato 5.1.0`, both `MIT OR Apache-2.0`, GPL-3.0 OK):** Wait-free `rtrb` SPSC PCM ring eliminating FMOD mutex priority inversion; reserve `rubato 5.1.0` (runtime AVX/SSE3 zero-alloc SIMD) strictly for SHAPE SRC contexts (`audio.rs:1386`, array 0) or optional WASAPI-layer `±1–2%` adaptive buffer-rate nudging.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Eliminates ~5,000 allocs/sec (`< 256 KiB` persistent voice scratch, G#6); stacks cleanly with Core v1 `avatarmanz#248` (UAF fix) and `belobug#23/#35`; clean frames remain bit-exact for all `xma.rs:1408-1827` & `audio.rs:1013-1342` tests (G#8).
- **(d) Impact vs Risk:** **~90% fewer shader-hitch audio dropouts** (MMCSS `Pro Audio` + 1 ms timer) + **eliminates harsh pops/clicks** on bad frames/underruns. Layer 1+2: Low (~110 LOC) / **Very Low Risk**; Layer 3: Medium.
- **(e) Spike Verification Criteria:** Pass `cargo test -p victory-formats --lib` and `cargo test -p victory-hle --lib -- audio` + new unit tests asserting bounded sample-to-sample step `|s[i] - s[i-1]|` across simulated corrupted XMA frames and ring underrun/recovery boundaries.

---

#### Proposal 5.4 — Blackwell RTX 5090 NVIDIA Reflex + DLSS 4 (MFG 3x/4x & Transformer SR) via GPL-Clean Out-of-Process Sidecar

- **(a) Bottleneck & Exact Source Locations:**
  - `crates/victory-gpu/src/queue.rs:895-1006`, `queue/behind.rs:385-399, 543-589, 629-632`, `host.rs:895, 8995-9160, 9259`, `gameinput.rs:432`: Under `VICTORY_THIN=1` + `VICTORY_ASYNC_SUBMIT=1` + `VICTORY_RELAY=2`, unthrottled title recording queues multiple flights ahead of GPU scanout (**30–70 ms** added click-to-photon latency), while RTX 5090 sits heavily CPU-bound (~35–45 fps native despite idle Blackwell Tensor Cores + Optical Flow hardware).
  - **Series S Free HUD-less Advantage (`queue.rs:989-1000`, `compose.rs:13-32`):** The title on `--console series-s` already submits **Plane 0 (clean 3D scene)** and **Plane 1 (2D HUD/UI)** separately—delivering artifact-free `sl::kBufferTypeHUDLessColor` out of the box!
- **(b) External Architecture & Strict GPL-3.0 Legal Compliance:**
  - **Why In-Process `LoadLibraryW("sl.interposer.dll")` Is Rejected:** Streamline headers/interposer are `MIT`, but `sl.dlss.dll`/`sl.dlss_g.dll`/`sl.reflex.dll`/`nvngx_dlss*.dll` are **proprietary NVIDIA binaries**. FSF treats dynamic loading sharing intimate in-process memory structs (`ID3D12Resource*`, `sl::Constants`) as a **Combined Work**, and third-party SDK DLLs do NOT qualify under GPL-3.0 §1 "System Libraries".
  - **Legally Airtight Solution — Out-of-Process MIT Presenter Sidecar (Zero GPL Contamination):**
    - VIctory (`GPL-3.0-or-later`) contains **zero** Streamline headers, structs, or DLLs, exposing a vendor-agnostic **External Presenter IPC Seam** (`VICTORY_EXT_PRESENTER=<exe>`, also compatible with AMD FSR/Intel XeSS sidecars): creates presented Plane 0 + Plane 1 (+ optional intercepted Depth/MV) textures with `D3D12_HEAP_FLAG_SHARED` and transfers NT handles (`ID3D12Device::CreateSharedHandle` + shared `ID3D12Fence` + `frame_id`) over a Named Pipe (`\\.\pipe\victory-present-<pid>`).
    - Separate **MIT-licensed** sidecar process (`victory-streamline-sidecar.exe`) loads user-supplied NVIDIA Streamline `2.7–2.9+` / DLSS 4 runtime, opens shared handles, runs Reflex/MFG, and presents to the HWND. *(Alternative for Reflex-only with zero sidecar: `LoadLibraryExW(L"nvapi64.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)` using strictly the OS-installed GPU driver library; in-process Streamline requires an explicit upstream GPL §7 Additional Permission.)*
  - **3 Incremental Phases (`VICTORY_THIN=1`-Safe Token Plumbing):**
    - **Phase A (Reflex Low Latency, ~250 LOC):** Zero game buffers needed! Allocate monotonic `frame_id` in `queue/behind.rs::present()`, call `ReflexSleep(frame_id)` right *before* `wait_presents()` (so CPU sleeps before input sampling), tag `InputSample(frame_id)` in `gameinput.rs:432`, propagate `frame_id` through `Job::Run`/`Job::Present` (`behind.rs:385-399`) so `victory-submit` emits matching `RenderSubmit`/`Present` markers.
    - **Phase B (Blackwell DLSS 4 MFG 3x/4x, `numFramesToGenerate = 2..3`):** Uses `compose.rs` Plane 0 (`HUDLessColor`) + Plane 1 (`UIColorAndAlpha` or post-MFG blend) + Depth/Motion Vectors/Camera Matrices captured via opt-in shader-hash resource tagger in `draw.rs` (matching the title's TAA/FSR pass). Requires Prototype #3 (`BUFFERS >= 3` + `ALLOW_TEARING`).
    - **Phase C (DLSS 4 Transformer SR):** Intercept & replace the title's internal FSR pass in `draw.rs` with `slEvaluateFeature(kFeatureDLSS)`.
- **(c) Guardrails (#1–#8) & Traps Avoided:** **PASS all G#1–#8.** Sidecar owns private descriptor heaps (G#2); shared handles hold lifetime until shared fence completes (G#3); DLSS-G uses `~300–600 MiB` VRAM + `~100–200 MiB` sidecar host commit — auto-disable if `residency::critical_commit()` triggers (G#6); **zero** proprietary files in GPL repo (G#8).
- **(d) Impact vs Risk:** Phase A: **-15 to -35 ms** click-to-photon latency (Medium ~2 days); Phase B: **3×–4× display FPS** (38 fps → **114–152 fps** on RTX 5090 with 0 extra CPU load; High / Med–High risk on MV/Depth polarity capture); Phase C: sharper IQ (Very High / title-specific). **Moonshot Track.**
- **(e) Spike Verification Criteria:** Phase A: Verify `< 0.2 ms` Named Pipe + `CreateSharedHandle` cross-process overhead and matched `frame_id` Reflex markers with a 250-LOC standalone MIT sidecar. Phase B: Capture Series S TAA pass via `VICTORY_DUMP_TAA_PASS=1`, verify MV polarity/jitter alignment and artifact-free HUD separation at 3x/4x MFG on RTX 5090.

---

## 5. Master Cross-Domain Traceability & Guardrail Summary

| ID | Proposal | Top-5 / Tier | Primary `f4b48ad` Files | G#1–G#5 | G#6 (5090/32G/XSS) | G#7–G#8 (Cache/GPL) | Headline Impact |
| :-: | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **1.1** | Generational 4 KiB Hot-Block Stratification | Tier-2 #7 | `watch.rs`, `shadow.rs` | PASS (No T5) | `<= 64 KiB` meta | PASS (`MIT`) | -60–80% VEH/IPIs (`-2..5 ms/f`) |
| **1.2** | SIMD `twox-hash` XXH3-128 + `word_runs_avx2` | **#1** | `texture.rs`, `shadow.rs`, `watch.rs` | PASS | `0 MiB` RAM | PASS (`MIT`/`Zlib`) | 5–10× hash (`-3..9 ms/f`) |
| **1.3** | `VirtualAlloc2`/`MEM_DECOMMIT` + `xmem` Slabs | **#2** | `shadow.rs`, `xmem.rs`, `residency.rs` | PASS | **-0.25..2.7 GiB** commit | PASS (Win32 §1) | Real commit reclamation |
| **1.4** | Hybrid `iced-x86` Write Barriers (+ Guard Net) | Tier-2 #10 | `write_sites.rs`, `titlewrite.rs` | PASS (No T6b) | `< 64 KiB` slab | PASS (`MIT`) | -70–85% residual VEH |
| **2.1** | Half-Wave `ds_bpermute` + Ping-Pong LDS | **#5** | `emit/mod.rs`, `lower.rs`, `wave.rs` | PASS (0 spin) | `<= 32 KiB` TGSM | PASS (pure Rust) | 100% bpermute; -50–75% `BAR.SYNC` |
| **2.2** | Blackwell `UR` Promotion (`WaveReadLaneFirst`) | **#5** | `emit/lower.rs`, `shader_cache.rs` | PASS | **+1.5..4 ms GPU** | PASS (cache-keyed) | -15–30% VGPRs (+1–2 occ tiers) |
| **2.3** | Paired-Lane Uniform Dedup + Remat + Split | **#5** | `emit/lower.rs`, `bitcode/opt.rs` | PASS (0 bar) | Beats 255-reg cliff | PASS (cache-keyed) | -25–40% paired VGPRs (0 spills) |
| **2.4** | Native DXIL `half` (`f16` `HFMA2`/`HADD2`) | Tier-2 #10 | `lower.rs`, `bitcode.rs`, `shader.rs` | PASS (`VALU` only) | 2× FP16, ½ regs | PASS (cache-keyed) | -40–60% f16 DXIL size |
| **2.5** | Bank-Conflict-Free Explicit Spill-to-LDS | Tier-2 #10 | `bitcode/opt.rs`, `lower.rs` | PASS (0 bar) | `<= 24 KiB` cap | PASS (cache-keyed) | 1.5–3× on >210-reg kernels |
| **2.6** | Per-Shader Arena + `smallvec` + Fast Hash + Bitset | **#4** | `ir.rs`, `structure.rs`, `bitcode.rs`, `opt.rs` | PASS (bit-exact) | **-150..300 MiB** RSS | PASS (`MIT`/`Apache-2.0`) | -50–65% shader translate CPU |
| **2.7** | Cranelift `aegraph` + `KnownBits` DXIL Shrink | **#4** | `emit/bitcode/opt.rs`, `shader_cache.rs` | PASS (int-only) | Smaller `nvwgf2umx` | PASS (`OPT` bit 128) | -15–30% DXIL; -15–35% PSO time |
| **2.8** | Inbox `CreateShaderCacheSession` (+ S2 Generic) | **#4** (S1) | `pipeline/library.rs`, `pipeline/host.rs` | PASS | **-1.35 GiB** RAM | PASS (Win11 §1) | Kills 1.35 GiB `Serialize()` stalls |
| **3.1** | 32 GiB `mimalloc` Tuning + `thin.rs` `bumpalo` | **#1** | `main.rs`, `residency.rs`, `list/thin.rs` | PASS | **-100..400 MiB** burst | PASS (`MIT`/`Apache-2.0`) | -1..2.5 ms/f + commit safety |
| **3.2** | Lock-Free/RCU/Cache-Padded Concurrency | **#1** | `descriptor/host.rs`, `shadow.rs`, `watch.rs`, `thin.rs`, `behind.rs` | PASS | **-6..12 MiB** RAM | PASS (`MIT`/`Apache-2.0`) | **-4..9 ms/f CPU** (no `mfence`/FS) |
| **3.3** | DirectStorage `libdeflater` + Idle TLS Scratch | Tier-2 #6 | `victory-hle/src/modules/dstorage.rs` | PASS | `0 MiB` idle scratch | PASS (`Apache-2.0`/`MIT`) | +20–45% ZLIB inflate; -30–60% allocs |
| **4.1** | Intrusive Byte-Weighted S3-FIFO Eviction | **#2** | `resource.rs`, `texture.rs`, `shadow.rs`, `pool.rs` | PASS (`ref==1`) | **-1.5..4 GiB** commit | PASS (pure Rust) | -50–75% texture re-upload thrash |
| **4.2** | Async `EnqueueMakeResident` + Event Budget + Priority | **#2** | `host.rs`, `pool.rs`, `resource.rs`, `residency.rs` | PASS (No `Evict`) | `< 1 ms` reaction | PASS (Win11 §1) | Kills 50–300 ms stalls (`-2..8 ms/f`) |
| **4.3** | Scoped D3D12 Enhanced Barriers (P1/P2) | Tier-2 #8 | `list.rs:2141`, `host.rs:4471`, `send.rs` | PASS | `0 MiB` cost | PASS (Win11 §1) | -1..4 ms GPU (no NULL UAV drain) |
| **4.4** | Write-Only ReBAR `GPU_UPLOAD` Scratch + Anti-UAV | Tier-2 #9 | `host.rs:1904, 9541`, `shadow.rs:519` | PASS (No T4a) | `0 MiB` net commit | PASS (Win11 §1) | -1..3 ms GPU + fixes `shadow.rs:519` |
| **5.1** | 3-Buffer Waitable Tearing SwapChain + Spin-Sleep | **#3** | `host.rs:8641-9305`, `queue/behind.rs:234` | PASS | `+15..32 MiB` VRAM | PASS (Win32 §1) | `< 0.05 ms` jitter; `-16..33 ms` lat |
| **5.2** | 8 kHz `GetRawInputBuffer` + `1€` Filter (`KBM_PC`) | **#3** | `gameinput.rs`, `host.rs:9788` | PASS | `< 64 KiB` stack | PASS (Win32 §1) | Silky 8 kHz mouse; `-10..14 ms` poll |
| **5.3** | XMA MMCSS `Pro Audio` + Cosine Conceal + `rubato` | **#3** | `audio.rs`, `victory-formats/xma.rs` | PASS (clean exact) | `< 256 KiB` scratch | PASS (Win32 / `MIT`) | -90% dropouts; 0 audible pops |
| **5.4** | Out-of-Process MIT Streamline (Reflex → DLSS 4 MFG) | Moonshot | `host.rs`, `queue.rs`, `behind.rs`, `compose.rs`, `draw.rs` | PASS | Uses Series S Plane 0 | PASS (**IPC Sidecar**) | -15–35 ms Reflex; 3x–4x MFG FPS |
