# What was learned on the RX 7900 XTX (2026-11-23 to 2026-11-25)

One PC: i9-12900K (8 fast cores, 8 slow ones, 24 threads), 64 GB, Radeon RX 7900 XTX
24 GB, Windows 11, 1440p, Series X profile. Figures are of diagnostics builds with a
screenshot a second. Scenes are not the same from run to run, so read differences
under about 5 % as nothing. What a switch does is in the comment where it is read.

## Where a frame goes

Median of whole runs, same part of the prologue: 280 ms, then 124, 103, 75, now 46-65.
On the water (first boat mission) 46-53 ms.

The title needs 33 ms. Of a 55 ms frame on the water:

- **The thread that prepares submissions: 48 ms.** It is the wall. Steps of the lists
  18 (refreshes of host copies 10), steps done on the card 7, waiting for descriptor
  records 6, asking the write watch 5, copies in the card's memory 4, the title's bytes
  under shader writes 4.
- **The card: about 41 ms busy**, the next wall.
- **List calls: 36,000 a frame, 230 ms of work** spread over eight threads. In a street
  chase 67,000 calls and 430 ms.
- Descriptor records copied as plain bytes: 400,000 slots looked at, 40,000 mirrored a
  frame, most of them empty.
- Landing what shaders wrote: 16 MB a frame put as dwords, on a thread of its own.

## The one idea behind most of it

On the console the CPU and the graphics processor share memory. Here they do not, so
everything one writes and the other reads must be noticed and moved. Every large cost
is one of four: **noticing** writes of the title (write watch, guards), **noticing**
writes of shaders (hashes on the card, compares on the CPU), **moving** them, and
**waiting** until an order is safe. Gains came from making each of them narrower
(dwords, not pages), wider (threads, AVX2) or later (on the card, behind the frame),
in that order of size:

| What | Frame before | after |
|---|---|---|
| Descriptor records of draws' tables left to the draws | 280 ms | about 124 |
| Our hash passes over card copies, 64 threads a piece | card 79 ms | 66 |
| Preparing on a thread of its own, refreshes and records spread | 103 | 75 |
| List calls written down and translated by eight threads (`VICTORY_THIN`) | 75 | 68 |
| Submissions joined, card steps, textures sent ahead | 68 | about 63 |
| Title bytes under shader writes compared with AVX2 on six threads | 14 ms of it | 4-7 |
| Stores into guarded memory looked at first, fewer guards reset | 69 ms of threads' time | about 6 |

(Each figure is from the run in which it was measured; they overlap and do not add up.)

## Faults found, and what they were

- **Boats sank, the sea plane went under.** The ocean's height and displacement maps are
  textures that compute passes write and the title's physics sample on the CPU. They were
  never brought back to title memory. Fixed by Geckomacabre's read-back as merged in
  fxceless/victory-fork f5c03f3b; on by default here (`VICTORY_TEXTURE_BACK=0`: off).
  With it the boat stays up through a whole run; without it sank in every one.
- **A device loss about every 16 minutes**: a page fault inside a texture made in the same
  tenth of a second. A slot showed it before its upload had run.
  `VICTORY_SHOW_AFTER=1`; none in the sessions since (likely fixed, not proven).
- **A rare lost write** (6 of 200 runs of a stress test): a view was mapped between our
  look at its guards and our lock, and views were opened one after another. None in 603
  runs after.
- **Blocky patches**: indirect dispatches cut at 65,535 groups.
- **Square holes and dashed edges in shadows**: pixel shaders that read their quad's
  neighbours with wave reads; on AMD helper lanes take no part in them.
- **Cube reflections too blurred, wrong materials**: DXIL's `Log` is base 2, and
  normalized buffer codes were one step off.
- **Every ray missed**: the dispatch flag that says counts are threads, not groups.

## Measured and not worth it

- Unordered early pipelines for everything (AMD's compiler crashed).
- Series S profile, smaller textures, a second drawing queue, `ASYNC_SUBMIT` off.
- Mapping pages on sixteen threads: no more pages mapped, frames longer.
- Scalar buffer loads four dwords a call (`VICTORY_SHADER_OPT=127`): no gain on this card.
- Wave sizes, fused multiply-adds, fast reciprocals, raw picked buffers, leaving out
  barriers: nothing to 0.1 ms each. Exact RDNA float rules (`VICTORY_RDNA_FLOAT`): 0.8 ms.
- Running the console's shader code natively on the card: the Windows driver takes no raw
  code, the two generations differ, and a Vulkan host layer ends at the same compiler. What
  is left to gain from shader code was guessed at under 1 ms.
- An on-screen panel of numbers (`VICTORY_PANEL`): it helps finding where a frame goes but
  costs some, so it is off and F3 shows it.

## What is next

1. The preparing thread: split what one submission does over two threads in a row; ask
   for the next submission while this one is sent; view the card's own buffers where fills
   copy them now.
2. The card: small buffers' copies in its own memory (`VICTORY_CARD_BUFFERS_MIN_KB=64`,
   after fxceless c36971b2; not measured here yet), and the passes that run for nothing
   without rays.
3. Stalls: 270-660 s of a session were full of frames over 200 ms, almost all while new
   pipelines were made. `victory warm`, and a quarter of the workers for the slow ones.
4. Outdoor flicker: suspected to be one bad indirect record that uses up its list's
   budget, so that every later draw of it is empty. The log's frame line counts them;
   `VICTORY_INDIRECT_REST=0` is the experiment.
5. Memory, 40-46 GB private: lists' allocators 9 GB, windows 7, uploads 4
   (`VICTORY_MEMORY_MAP=1` lists it).

## The other repositories, compared

Read up to 2026-11-25: Marvisak/VIctory, fxceless/victory-fork, DexNom/VIctory,
Belobug/VIctory-Belobug-AMD, FQY55kai/ZJOU-VICTORY. What was taken is in the history,
each commit naming its source. In short:

- Marvisak's commits hardly apply any more; nearly all of what they fix is here, often
  another way. Taken: nearest normalized codes, d16 views, shader model flags.
- fxceless: the base. Newest taken: texture read-back, small buffers on the card, hashes
  over a buffer's own bytes.
- DexNom: thread counts of ray dispatches, cube gradients, joined sparse ranges.
- Belobug: pipeline workers for screen passes, the ambient stand-in's idea, pipeline and
  constant buffer bookkeeping (romainhedouin).
- ZJOU: render targets not set again; some shader corrections are being looked at.

## RGB9E5 alias views on the Windows 11 23H2 inbox runtime (issue #25)

On an RTX 5070 Ti with driver 617.42, inbox D3D12 10.0.22621.5415 reported
relaxed format casting and exposed Device10, but reported no enhanced barriers.
A standalone debug-layer probe created a committed, single-sample `R32_UINT`
texture with `R9G9B9E5_SHAREDEXP` in the cast list. Creation succeeded, then the
RGB9E5 SRV raised ID 28 and removed the probe's device with `DXGI_ERROR_INVALID_CALL`.
Including both formats, using an `R32_TYPELESS` base, or leaving off the UAV flag
still produced ID 28. Creating RGB9E5 as the base with an R32_UINT UAV cast failed
at resource creation. An equal-width cast to `R8G8B8A8_UNORM` also raised ID 28.
Unmodified `dev` at `5d5cc96` reproduced the RGB9E5 error during startup.

The relaxed-casting flag and successful allocation alone are insufficient for
this cross-family view. This pair now also requires enhanced-barrier support.
Where the feature check fails, the existing alias copy transfers the packed
texels into an RGB9E5 texture. `VICTORY_ALIAS_CAST` still defaults to on. The
earlier tearing-off and DLSS-off trials both lost the device at startup.

## Opening sequence on RTX 5080 at 1080p

Moving Lucia at the first playable moment reproduced device removal on the
original Extreme preset. DRED reported a freed resource and a command list
stopped at `CopyBufferRegion`, including a run with frame generation off.
The card synchronization list held only its last zero-fill source, even
though earlier sources could be replaced in the cache or allocated separately.
`VICTORY_KEEP_CARD_ZERO_SOURCES=1` keeps each distinct source until the GPU
finishes the list. The revised build passed the first movement and reached the
prison corridor on this machine.

The reflection and decal shader recovery reduced wave64 translation refusals
from six to one. The waitress's arms rendered correctly in the diner capture.
The older diagnostic run still showed a stretched sleeve and corrupted skin
and clothing before frame generation, so the reflection changes alone were
insufficient. The tuned run with ordinary command lists and asynchronous
submission showed clean sleeves, guard materials, and corridor wall decals.
Keeping thin lists and restoring write-combined readbacks still produced
stretched geometry at the guard's doorway. Extreme uses ordinary command
lists with asynchronous submission, which kept 2× DLSS Frame Generation
active during the corridor run.

## Follow-up shader fixes

An Extreme run with only `731a39171b568298` left out dispatched
`02384a60fda6f2d0`, as Sixmoon's face-mesh launch option does. The diner
capture again showed black arms. Keep both entries in the preset while the
pass and its inputs are investigated.

Foxhound `465a1e95` supplies the packed half-input layout and partner lookup
from the full pixel signature (`VICTORY_PACKED_HALF_FULL_SIG=1`). Longroad
`84f08fb8` supplies the whole-quad kill transformation for glass derivatives
(`VICTORY_KILL_QUADS=1`). Both switches are opt-in and part of the shader
cache key.

## Water texture copy on Ryzen 7 9800X3D

`VICTORY_WATER_BLOCK_COPY=1` reuses each row's XOR bits while copying a
256×256 R32 water plane between linear rows and the four console tiles.
It defaults off and applies to the layout enabled by
`VICTORY_PLUH_WATER_LAYOUT=1`.

The Series S and Series X fixtures matched every byte in both directions,
including the untouched row padding. For a synthetic 256 KiB plane in a
release build, the medians across 1,000-copy batches ranged from 15 to 28 µs
with the original path and 4 to 9 µs with the block copy. These timings cover
the CPU layout conversion. Gameplay frame times and rendered frames still
need comparison.

## Lighting flicker in the Fidelity and Extreme presets (RTX 5080)

The flicker was whole frames coming out darker for one frame: about 7 %
darker on Series S, up to 25 % on Series X (1440p to 4K). The dark level
moves with the right one, so a part of the light is missing in those
frames, not a stale exposure. It came with texture blips.

`VICTORY_FRAME_LOG_PICTURE=1` measured it. The same walk through the dorm,
corridor and canteen, Series S, Fidelity preset, one switch group off at a
time (frames with a pulse of four or more grid cells; any pulse; blips):

| Run | Big pulses | Any pulse | Blips | Mean frame |
|---|---|---|---|---|
| Preset | 2.3 % | 9.9 % | 6.4 % | 39.5 ms |
| Six cache switches off | 0.0 % | 2.0 % | 1.7 % | 42.8 ms |
| `TABLE_MEMO` and `TABLE_MEMO_SLOTS` off | 0.0 % | 1.5 % | 1.7 % | 39.5 ms |
| `TABLE_MEMO_SLOTS` off | 0.0 % | 1.4 % | 1.5 % | 38.5 ms |
| `FAST_PREP`, `REFRESH_NAMED`, `SUBMIT_FAST` off | 0.2 % | 8.2 % | 5.9 % | 42.6 ms |
| `LIST_VIEWS_KEEP` off | 1.5 % | 9.4 % | 6.8 % | 38.9 ms |
| `TABLE_MEMO=verify` | 0.0 % | 1.8 % | 1.6 % | 39.9 ms |

`TABLE_MEMO_SLOTS` alone caused it and gained nothing, so both presets
leave it out. Its verify mode found no hit that changed the list's epoch or
its steps, and limiting it to buffers or to textures flickered as much, so
what a hit leaves out is still to be found. The 1.5 % that stays is the
camera and particles.

## Series X bottom band and blue patches (RTX 5080, 1440p scene to 4K)

Series X shows a static band along the bottom of the dorm window scene:
smeared blocks, solid blue patches and a squashed copy of the wall photo.
It shows at native 4K with DLSS off as well as with `VICTORY_SERIESX_DLSS`,
so the patch does not cause it. Series S, in the same scene, has no band.

A target dump of a window frame (`VICTORY_CAPTURE_FRAMES`,
`VICTORY_DUMP_TARGETS=1`) traces it to the compute pass
`2dc364df5d3278b8`. It runs as an indirect dispatch (its arguments at title
memory `0xd9358ffc0`) and writes six full-size targets. The first of them
(2560x1440 R8) is zero in exactly its bottom 64 rows (1376 to 1440) except
under one object; depth and normals are whole there. The passes that read
these targets give the band, and the blue patches come from the same
region.

`VICTORY_LOG_DISPATCH` showed why. That pass and its twin (`940c2635dc1312f4`)
always share 115,200 groups a frame (2560x1440 over 32), but the pass alone
asks for 76,000 to 111,000 groups in x. The card runs at most 65,535, so the
rest of its list never ran. Series S stays under the limit. With
`VICTORY_SPLIT_DISPATCH=1` (the dispatch runs in parts) the band and the blue
patches are gone, and the flicker stays as low as before (0.0 % big pulses,
1.9 % any). Both presets now set it.

`VICTORY_SERIESX_DLSS` with `VICTORY_DLSS_MODE=dlaa` stopped the title at
its own assert during boot: DLAA has no FidelityFX mode the title knows.
The patch now refuses DLAA and the run goes on unpatched.

## Microstutter at Series X 1440p to 4K (RTX 5080)

A walk around the dorm, Fidelity preset with `VICTORY_SERIESX_DLSS=1` (DLSS
quality), no capture (capture saves every eighth world frame and looks like
a stall every eight frames):

| Cap | Mean | p99 | Spread | Frame-to-frame jumps over 8 ms | Over 50 ms |
|---|---|---|---|---|---|
| None (`--fps 60`) | 29.5 ms | 52.0 ms | 7.9 ms | 30.7 % | 1.2 % |
| 30 | 33.9 ms | 47.4 ms | 3.1 ms | 5.7 % | 0.8 % |
| 30 and `VICTORY_PACE_STEADY=1` | 35.9 ms | 56.6 ms | 6.3 ms | 11.2 % | 2.9 % |

Uncapped, frames take 16 to 40 ms one after another, which shows as
microstutter at about 34 fps. The launcher's 30 cap evens them out;
`VICTORY_PACE_STEADY` makes it worse. The few frames over 50 ms come with new
textures streaming in.

## World-traversal CPU and VRAM bottlenecks (offline & D3D12 microbenchmarks)

Measured on Ryzen 7 9800X3D (8C/16T) + RTX 5080 (16 GB) using workloads
calibrated from `victory-pluh-play-20261203-002409` (717–1,459 MB of texture
uploads per 5 s window -> up to 9.73 MB/frame at 30 fps; 5,891 buffer refresh
checks/frame, 86 % clean; up to 229 MiB/frame view-texture hashing). Full live
Boat Scene gameplay runs are not shown here yet; every optimization is gated
behind an opt-in `VICTORY_...` switch (off by default):

- **`VICTORY_BCPACK_FAST=1`** (`victory_formats::bcpack::traversal::traversal_streaming`):
  16-lane AVX2 rANS decoder (single-register `packus`-order bucket search,
  exact 16-bit reciprocal division via `mulhi_epu16` + 1-step remainder
  correction, compact `__m128i` `latch`/`out_b`/`row_b`, zero-alloc TLS
  scratch) + SWAR BC1/BC3/BC4/BC5 and SSE2/mode-specialized BC6H/BC7 resolvers
  and packers (`CHUNK_QUICK = 512`, `PIECE_QUICK = 128`). Cuts a slow-PC
  (4-core, no AVX-512) frame of walking from **194.97 ms to 38.62 ms (-80.2 %,
  5.05×)**, 1-core from **195.52 ms to 40.30 ms (-79.4 %)**, and AVX-512 from
  **63.16 ms to 36.30 ms (-42.5 %)**.
  *What did not work:* `ceil(65536 / f)` alone overestimates the 16-bit
  quotient for 65,488 values of `f` (floor reciprocal + 1-step `min_epu16`
  correction has 0 mismatches across the entire `u16` domain); adding branches
  on `complete` or a nested `r5` bucket test regressed AVX2 lanes by ~1.6 ms
  due to branch mispredictions and was reverted.
- **`VICTORY_DETILE_FAST=1`** (`victory_formats::texture::tests::traversal_detiling`):
  Zero-alloc tile-major detiling in 4-row micro-tile strips for non-tail thin
  2D mips. Cuts `14.68 MB` of BC7/BC5/BC1/BC4/BC3 detiling from **0.432 ms to
  0.251 ms (-41.9 %, 1.72×)**, reaching ~60 GB/s (up to **-57.6 %** on
  `SW_64KB_S` BC7).
- **`VICTORY_HASH_SIMD=1`** (`victory_gpu::texture::allocation_costs::traversal_texture_digest`):
  4-accumulator 128-byte/iter AVX2 128-bit digest. Cuts view-texture hashing
  from **1.58 ms to 0.78 ms (-50.7 %, 67.3 GB/s)** at 50 MiB/frame and from
  **7.81 ms to 4.42 ms (-43.5 %, 54.4 GB/s)** at the 229 MiB/frame peak.
- **`VICTORY_POOL_FENCE_REUSE=1`** (`victory_gpu::pool::tests::traversal_pool_reuse`):
  Drops the extra 2,500 ms post-fence wall-clock `REST` delay while keeping the
  GPU submission fence gate (`begun <= finished`) intact. At 143–292 MB/s
  streaming churn (2-frame GPU fence lag, 256 MiB working set), the 2.5 s delay
  kept **600–805 MiB avg (606–811 MiB peak)** of already-finished VRAM tied up;
  fence-only reuse drops dead post-fence VRAM to **0.0 MiB** and cuts peak pool
  VRAM from **896–1,152 MiB to 320 MiB (-64.3 % to -72.2 %)**.
- **`VICTORY_ANNOUNCE_UPLOADS=1`** & **`VICTORY_SHADOW_SIMD=1`**
  (`victory_gpu::shadow::parallel_cut_tests::traversal_announced_uploads`):
  For verified write-combined CPU-written buffers (`5,891` checks/frame, `825`
  dirty 256 B–2 KiB writes on real D3D12 hardware), announcement-driven uploads
  cut CPU refresh + submission from **4.526 ms to 0.455 ms (-89.9 %, 9.94×)**
  and GPU queue wait from **0.121 ms to 0.095 ms (-21.2 %)**; AVX2
  `changed_runs` cuts `12 MiB` 50%-dirty page diffing from **0.344 ms to
  0.205 ms (-40.5 %, 1.68×)**.
- **Water shader replacement note:** External LARP shader sources are not
  present in this repository (existing water optimizations here are
  `VICTORY_PAIRED_WATER=1` for paired water shaders and
  `VICTORY_WATER_BLOCK_COPY=1` for water height-map detiling).
