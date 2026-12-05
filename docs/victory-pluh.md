# VIctory-Pluh launcher, presets and measurements

## Launcher

Open `VIctory-Pluh.exe` (built from [`launcher/`](../launcher)). It uses the local
game executable and the Streamline folder shown in the launcher.

| Preset | Output | DLSS | Notes |
| --- | --- | --- | --- |
| Performance / 1080p | Series S profile | Performance | |
| Balanced / 1080p | Series S profile | Balanced | |
| Quality / 4K | Series X profile | Quality | |
| RTX 5080 / 1080p | Series S profile | Performance | 768 MiB CPU-mapped VRAM windows, fast title-memory refresh |
| RTX 5080 Extreme / 1080p | Series S profile | Performance | Experimental. Adds GPU hash batching and early UAV views |
| Fidelity / 1080p (default) | Series S profile | Quality, preset K | RTX 5080 tuning, reflection/decal shader recovery and the DLSS camera-depth fix |

The FPS setting limits rendered frames. Frame generation starts off. The FPS
cap and frame-generation controls apply to every preset. The first Fidelity
launch may need to rebuild shaders.

**Open logs** shows the runtime sessions, and **F3** shows timing in game. Existing
VIctory saves and caches are reused. **Preload shaders** runs the existing shader
preparation before play starts.

Every preset uses `victory-pluh-runtime.exe` beside the launcher. The Fidelity
preset passes its renderer and performance switches to that runtime.

## Draw picker

Set `VICTORY_MODS=1` before launching. In the game, open **F1**, then select **Draw picker** under **Mods**.
Left and Right cycle through a snapshot of up to 64 recent
draws and any saved hidden entries. Enter toggles hiding the selected draw
and saves the change. Press F1 to view the scene with the selection active
and F1 again to return to the picker. Esc exits the picker and ends the
highlight. Reopen the picker to collect a fresh snapshot.

Hidden draws are saved in `victory-mods.txt` beside the F1 settings file.
Set `VICTORY_MODS_FILE` to choose a different path. Keys match the same
shaders, graphics state, draw arguments and title buffer addresses. A reload,
LOD change or buffer reallocation can change a key. Instanced draws affect
the whole batch and objects spread across passes can have several keys.

The picker covers eligible direct triangle draws with colour and depth.
Indirect and mesh draws are outside its scope. The black wireframe is drawn
into the first colour target and can be obscured by later passes. Hidden
draws can still cast shadows or appear in reflections.

## Runtime changes and credits

This build continues the local Whiplash RTX 5080 fork based on
[ItsYusei99/whiplash-nvidia](https://github.com/ItsYusei99/whiplash-nvidia)
`feb4b5f`. It includes the earlier Foxhound texture change checks, Stas scratch
reuse, Vilocity deferred pipeline stores and NVIDIA particle lighting
translation. GPU readback batching visits flagged pieces directly. It combines
adjacent regions only when both the resource offsets and the destination
offsets agree. A launcher switch allows a matched comparison.

The ocean height-map layout uses Foxhound PR 71 by kibagami-nc and Yoshi-233,
derived from DoubleGhosty/cool_fox and the GFX10 addressing equations. It covers
the aligned 256 by 256 `R32_FLOAT` layout on Series S and X. The upstream test
checks every texel against an independent reference hash for each console.

The Windows path uses D3D12. VIctory-xmem's direct memory mapping depends on
patched Mesa RADV on Linux and AMD hardware. Pluh uses ordered readback on the
graphics queue and requests Streamline presentation notifications for DLSS
cleanup. Passing `--set VICTORY_D3D12_DRED=light` to the runtime enables driver
breadcrumbs during crash investigation.

- https://github.com/readmet3xt-lab/foxhound/pull/71
- https://github.com/readmet3xt-lab/foxhound/pull/296
- https://github.com/skornuta/victory-stas
- https://github.com/voidopcode/vilocity
- https://github.com/lobomfz/VIctory-xmem

## RTX 5080 tuning

**RTX 5080 / 1080p** tries a 768 MiB budget for CPU-mapped VRAM windows and
the faster scheduling path for refreshing title memory. These windows stay
subject to the runtime's VRAM budget and allocation fallback, and they remove a
staging copy for eligible windows.

**RTX 5080 Extreme** also batches disjoint hash ranges of the same buffer on the
GPU, inspired by Foxhound commit 40b7f157 (from Ethan Anderson's VIctory-NVIDIA
work). It also creates small unordered-access texture views early, adapted from
Foxhound commit 86ed7372 (seabed-dev). The hash shader keeps the original hash
and result positions. Overlapping hash ranges stay in separate dispatches.

- https://github.com/readmet3xt-lab/foxhound/commit/40b7f157b4f2acdd199cb7d676712b110e81cd4e
- https://github.com/readmet3xt-lab/foxhound/commit/86ed7372083f2c837dee11b5947ada5d7a45dc12

### Vulkan host-memory experiment

The RTX 5080 driver 616.56 exposes `VK_EXT_external_memory_host` with 4,096-byte
minimum alignment. The probe in [`tools/probe-host-memory.cpp`](../tools/probe-host-memory.cpp)
imports a 64 KiB allocation and checks that a GPU copy reads the bytes the CPU
wrote and that the CPU sees the result. It also verified a nonzero GPU device
address for the imported storage buffer. The probe tests one committed
allocation with a transfer round trip. It doesn't implement a Vulkan renderer
or residency system.

xmem also needs GPU virtual addresses and residency management for title
memory across Wine, vkd3d-proton and the Linux driver, and its patches target AMD
RADV. Mesa NVK supports consumer Blackwell, but this use would need a separate
implementation and native Linux testing
(https://docs.mesa3d.org/drivers/nvk.html).

## Measurements

### Readback batching, 1 December 2026

Both runs completed 125 seconds after the opening scene reached 4,000 draws per
frame. Settings were Series S, DLSS Performance, frame generation off,
graphics-queue readback and DRED light. Streamline confirmed it saw each
presentation, and neither run logged a GPU device hang.

| Readback batching | Comparable samples | Median rendered FPS | Median readback ms per frame |
| --- | ---: | ---: | ---: |
| On | 24 | 18.75 | 22.05 |
| Off | 14 | 18.55 | 22.35 |

Comparable samples had 4,400 to 5,200 draws per frame. The runs shared the
driver cache but warmed at different rates, so the small FPS gap is
inconclusive and batching defaults to off.

### RTX 5080 presets, 2 December 2026

These Series S, DLSS Performance comparisons used a scratch copy of the saves
and one runtime at a time. Samples were taken every 5 seconds with 4,400 to
5,200 rendered draws per frame. Each test stopped 80 seconds after the first
sample at 4,000 draws per frame.

| Settings | Median rendered FPS | Comparable samples | Result |
| --- | ---: | ---: | --- |
| Previous validated profile, 1 December | 18.55 | 14 | Completed 125 seconds in 3D |
| Untuned control, 2 December | 19.30 | 3 | D3D12 device hang before end |
| RTX 5080 | 24.70 | 5 | Completed |
| RTX 5080 Extreme | 25.00 | 13 | Completed |
| RTX 5080 Extreme with DLSS 2x | 23.50 | 7 | Completed |

DLSS 2x also reported a median 44.94 total output FPS over the final 30
reporting intervals, from 22.47 rendered presents per second, and the SDK
reported status 0. The two tuned presets are close in this short comparison.
New launcher settings default to RTX 5080 with frame generation off, and
Extreme remains experimental. About 21 ms per frame still went to readback in
steady samples on Extreme, with parts of that work overlapping the submitting
thread.

### Fidelity profile, 3 December 2026

See the *VIctory-Pluh fidelity profile* section of the [README](../README.md) and
`tools/compare_fidelity_runs.py` for the Series X 4K baseline (about 30–32
rendered FPS in the hotel scene) and how to compare runs.

The 1080p launcher preset keeps `VICTORY_JOIN_PARTS=8`, `VICTORY_JOIN_LISTS=64`
and `VICTORY_DLSS_PRESET=k`. The join comparison on the RTX 5080 used Series S
with DLSS Quality upscaling 1280×720 to 1920×1080 and frame generation off.
Measurements use the draw-count range shared by each pair.

| Run pair | 4 parts / 32 lists | 8 parts / 64 lists |
| --- | ---: | ---: |
| `p1-lo` and `p1-j1` | 39.90 FPS | 41.90 FPS |
| `p1-lo` and `p1-j2` | 39.25 FPS | 42.85 FPS |

Both candidates completed with no logged device errors. Per-frame p99 was
mixed across the pairs. A separate run confirmed Streamline received DLSS
preset K (ID 11).

The consolidated runtime (`1ecbe09`) completed the timed hotel run at
**41.1 median rendered FPS** over nine steady samples. It logged 4,239
successful DLSS Quality evaluations at 1280×720 to 1920×1080 and no device
errors. A comparison with the earlier `n-a1` run over 4,486–4,816 draws per
frame gave 42.3 FPS on the earlier runtime and 41.1 on the consolidated one.
Competing CPU use was 8.3% and 10.7%, respectively. The median of the 5-second
frame-time p99 windows moved from 45.8 to 44.5 ms.

A short same-build smoke run enabled `VICTORY_THIN_HEAD_FIRST`,
`VICTORY_CARD_RECORD_SENDER`, `VICTORY_SUBMIT_REFRESH_FAST`,
`VICTORY_SUBMIT_WATCH_MERGE`, `VICTORY_SUBMIT_GUARD_RECHECK` and
`VICTORY_SUBMIT_CARD_RECORD`. Queue and sender counters confirmed both paths
did work. Both runs completed without device errors. Over the shared draw
range, median FPS was 38.2 with preset defaults and 37.3 with the bundle,
with three samples each. The launcher leaves these switches off.
