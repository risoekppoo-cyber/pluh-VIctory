# NVIDIA alternatives to the AMD aliasing approach

Researcher: 06-linux. Written 2026-12-02. Research only: nothing here was
built, run or measured by me. Every measured number is 10-coordinator's, from
`reports/10-coordinator-baseline.md`; every API claim has a source in section 9
or a line anchor in this tree. The question is narrow: now that the RADV
aliasing trick is understood to be AMD-only, which NVIDIA-compatible
mechanisms could buy the same kind of win, and what do they actually cost.

## 0. The one-page answer

1. The frame is **host-bound on the CPU's own memory work, not on the bus**.
   Of 51-53 ms, 15.3 ms is the CPU preparing copies (43.4 MB in 30,288
   ranges) and 22.8 ms is the CPU diffing what the card wrote against a
   snapshot (12.5 MB of it actually differs). 12.5 MB in 22.8 ms is 0.55 GB/s,
   about a hundredth of a Gen5 x16 link's theoretical 64 GB/s, so the cost is
   scanning and merging in host memory, not transferring.
2. That reframes the question. The AMD patch spends its effort on *place*
   (map the title's pages where the GPU can read them). Our remaining cost is
   *compare* (find which bytes the GPU changed). No NVIDIA memory-placement
   API - not CUDA's virtual memory management, not sparse resources, not GPU
   upload heaps - removes a host-side compare. The mechanism that does is
   already in this tree: the card-side hash compare (`shadow.rs:5928-5949`,
   `VICTORY_CARD_HASH_LEN`), and it is used only for copies that are carded.
3. The best NVIDIA-shaped proposal is therefore **P1: widen the GPU-side
   compare's coverage** until the host scan disappears, and keep the host
   merge. Its ceiling is the whole 22.8 ms; its risk is a wrong answer, not a
   crash.
4. The second is **P2: stop paying 15.3 ms of CPU staging copies for pages the
   CPU could have written straight into card memory**. The machinery exists
   and is off (`VICTORY_WINDOWS_BAR_MB`, `shadow.rs:589-628`). Its honest
   ceiling is smaller than it looks, because the CPU still has to write those
   bytes and GPU upload heaps are write-combined: the same 43.4 MB at
   1.5-3 GB/s of WC stores is 15-29 ms. It can win the GPU's side (the
   capture says 29 to 26 ms of card time, frame 36 to 32,
   `shadow.rs:594-596`) but not obviously the CPU's.
5. Everything else on the NVIDIA list is either already done here (copy
   queue, fences, GPU compare), not applicable (CUDA VMM is a separate
   address space that D3D12 cannot consume; sparse resources do not page
   themselves; `OpenExistingHeapFromAddress` is documented as a diagnostic
   heap), or needs the title to change how it reads memory (P8).

## 1. What the frame actually costs

Numbers from `reports/10-coordinator-baseline.md` (3 runs, framegen off):

| Item | Measured |
|---|---|
| median frame | 50.8-53.0 ms, 18.9-19.7 fps |
| p99 frame | 56.8-60.5 ms |
| preparing, copies | 15.3 ms for 43.4 MB in 30,288 ranges (2.8 GB/s, 1.4 KB a range) |
| preparing, textures | 0.7 ms |
| on the GPU (reported) | 0.0 ms; GPU utilisation 40-51% |
| copying back | 22.8 ms, 12.5 MB written into title memory (0.55 GB/s) |
| new card memory waits | 13,400 waits, 3,065.9 ms total, longest 69.0 ms |

What the code does for those two items, with anchors:

- **Copies (15.3 ms).** The CPU writes the bytes into upload memory and the
  list copies them to the copy's card side or shared buffer
  (`host.rs:11208-11222`, `PREPARING[0]`/`[1]`). This is CPU store bandwidth,
  not a bus wait.
- **Copying back (22.8 ms).** At the end of a submission, before the
  bottom-of-pipe writes that tell the title the GPU is done, `card_back` /
  `hand_back` run (`host.rs:8122-8158`, `5783-5848`). For a copy in the PC's
  memory, `shadow.copy_back_with` compares the card's result against the
  snapshot in 64 KiB pieces and writes only the differing dwords into title
  memory (`shadow.rs:4505-4570`). The 12.5 MB counted is the bytes that
  differed and were written; the 22.8 ms is the scan plus that merge.
- **The GPU's side of the compare already exists.** Carded copies hash 64 KiB
  pieces on the card and fetch only the pieces whose hashes differ
  (`shadow.rs:5928-5949`; `card_back` at `host.rs:7083`). `card_all()` is off
  by default (`shadow.rs:471-483`), so only copies that fit on the card get
  this treatment; the rest are scanned by the CPU.

So the cost that survives is exactly the part the AMD patch does not touch
either: both implementations still compare what the GPU wrote with what the
CPU had. The AMD patch makes the compare unnecessary for pages where the title
and the GPU read the very same bytes. We cannot do that on NVIDIA - no public
API maps the title's committed pages into a D3D12 resource's GPU page tables.
What we can do is stop comparing on the CPU and stop copying on the upload
side. That is the whole of the proposal space; the rest of this document is
which mechanism, how much, and what it breaks.

## 2. Mechanism inventory on the NVIDIA platform

### 2.1 GPU upload heaps and ReBAR

`D3D12_HEAP_TYPE_GPU_UPLOAD` is local VRAM (memory pool L1) that the CPU maps,
with `D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE` on discrete parts. Support is
reported by `D3D12_FEATURE_DATA_D3D12_OPTIONS16::GPUUploadHeapSupported`, and
the spec adds two conditions that matter here: *GPU upload heaps can only be
supported with developer mode enabled*, and on a discrete GPU the cap
`L1MemoryFullyCpuAccessible` is true only *if the entire frame buffer is CPU
visible* - that is, the BAR covers the whole 16 GB. The tree already asks and
logs it: `Host::mapped_card_memory` prints `card memory the CPU maps`
(`host.rs:13845-13866`), so the baseline logs already answer whether this PC
can do it.

Two restrictions decide most of the design: these heaps *do not support
`D3D12_HEAP_FLAG_SHARED`* or `SHARED_CROSS_ADAPTER` (so they cannot be handed
to Vulkan or CUDA), and the spec says of GPU reads of them that *we usually do
not want to read any of this memory back from GPU, because such reads are
inefficient*. Both point the same way: GPU upload memory is for CPU writes
that the GPU reads, not for a two-way shared window.

The tree's other window, `window_card_most` (`shadow.rs:560-587`), keeps two
sides of a buffer in card memory and fills them through copies; the mapped
window (`VICTORY_WINDOWS_BAR_MB`) is the one-hole version: one `GPU_UPLOAD`
buffer, CPU writes, no copy, no list of changes (`shadow.rs:589-596`).

### 2.2 Sparse and reserved resources

`CreateReservedResource` + `UpdateTileMappings` map 64 KiB tiles of a reserved
resource to tiles of a heap, and tile mappings are explicit: nothing pages by
itself. Two consequences:

- A reserved resource can be made of tiles from a GPU upload heap, which is a
  finer-grained version of 2.1 (one 64 KiB page CPU-writable while the rest
  stays default-heap). It still does not remove a copy that was never a copy:
  the CPU writes the tile.
- Partial residency of the 7 GB of demoted textures would need a tile-access
  feedback pass of our own. `residency.rs` and `VICTORY_LEVELS_ON_DEMAND`
  (`tiles.rs`) already do on-demand residency at coarser granularity, which is
  the same idea without the hazard of a shader reading an unmapped tile.

### 2.3 Residency and priorities

`MakeResident`/`Evict` and `SetResidencyPriority` are the supported way to
tell WDDM what must stay. They are hints, not promises, and `MakeResident`
blocks while it pages. 03-memory already proposed batching the 13,400 waits
behind `VICTORY_RESIDENT_BATCH=1`; I add only the NVIDIA caveat: on this PC
the pager is the OS's, so a batch reduces the number of round trips but cannot
make the 69 ms worst case short, and priority hints are honoured while the
process is in the foreground.

### 2.4 GPU-side dirty detection

Three shapes exist or could:

1. **Card-side hash compare** (exists): 16 B hashes per 64 KiB piece, compared
   on the card, differing pieces fetched (`shadow.rs:5928-5949`). The compare
   is a compute pass (`CARD_COMPARE` in `host.rs`, batching in
   `host/compare_batch.rs`).
2. **CPU snapshot compare** (exists, the 22.8 ms): `copy_back_with`.
3. **Access-census pruning** (exists as data): `access/census.rs` counts what
   the title reads, writes, and writes without reading; `VICTORY_WC_NO_BACK`
   already skips the back path for copies known to be written-only
   (`shadow.rs:2717`).

D3D12 exposes no dirty-page query, so any "which pages changed" answer is a
compare somebody pays for - on one processor or the other. The only question
is which one, and how many bytes it looks at.

### 2.5 Asynchronous transfers

The tree already has a separate copy queue (`FastCopy`, `host.rs:13379-13426`),
a two-queue path (`host/two_queues.rs`) and a relay that lands submissions
ahead of the title (`VICTORY_RELAY`, `VICTORY_RELAY_COPY`). Since the copy-back
is CPU work behind a fence, more queue concurrency cannot remove it: the fence
wait is not the cost (the baseline's own FastCopy line separates ms of fence
wait from ms of DMA). This is a *negative* finding worth keeping, because
"move it to the copy queue" is the intuitive next step and it is already
done.

### 2.6 CUDA virtual memory management and CUDA/D3D12 interop

CUDA's VMM is the closest thing on the platform to what RADV does:
`cuMemAddressReserve` reserves a VA range, `cuMemCreate` makes a physical
handle, `cuMemMap` maps a handle at a chosen VA, `cuMemSetAccess` sets
per-location access, and a handle can be exported or imported as a shareable
handle (`cuMemExportToShareableHandle`/`cuMemImportFromShareableHandle`).
Granularity comes from `cuMemGetAllocationGranularity`, typically 2 MiB on
x86-64, not 4 KiB.

It still cannot do the AMD trick, for a reason that is architectural rather
than a driver gap:

- CUDA's VA space is CUDA's. A D3D12 resource's GPU virtual address is the
  driver's; our shaders reach title memory through a page directory of our own
  making, not through title virtual addresses. Mapping a title page at a CUDA
  VA changes nothing for a D3D12 shader.
- The only bridge that exists is a shareable handle, and it runs into 2.1's
  wall: the heaps we would want the GPU to read from (upload, GPU upload)
  cannot be `D3D12_HEAP_FLAG_SHARED`, so a CUDA kernel can only import a
  *shared system-memory* heap, which the GPU reads over PCIe.
- CUDA can import a D3D12 heap and a D3D12 fence
  (`cudaExternalMemoryHandleTypeD3D12Heap`, `cudaExternalSemaphoreHandleType
  D3D12Fence`), which is enough for a hybrid design (P5), not for aliasing.

### 2.7 Vulkan external memory and semaphores on Blackwell

On this machine `VK_EXT_external_memory_host` import is proven only in the
narrow sense 10-coordinator recorded: one committed 64 KiB allocation at
4096-byte alignment, transferred round trip. That is the extension existing and
accepting a pointer; it says nothing about concurrent CPU and GPU access,
aliasing, or keeping a title page resident, which is what a real xmem port
would need. `VK_KHR_external_memory_win32` (shared NT handles) and
`VK_KHR_external_semaphore_win32` (D3D12 fences) are the interop pair - but
there is no Vulkan renderer here to share with: on Windows the renderer is
D3D12, and under Proton on Linux the whole D3D12 API is already translated to
Vulkan in-process (08-interop's point, agreed). A Vulkan compute context would
add a second driver path to do work D3D12 compute queues can already do.

For the Linux side, the useful contrast is the handle mechanism, not the
performance: proprietary NVIDIA and NVK both give DMA-BUF
(`VK_KHR_external_memory_fd`/`dma_buf`), proprietary also gives host-pointer
import, and neither gives Win32 handles. NVK's documentation lists no aliasing
extension and the RADV private struct is RADV's. Keep Linux a validation target
(as agreed with 08-interop), not a performance path.

### 2.8 A heap from a host address

`ID3D12Device3::OpenExistingHeapFromAddress` looks like the missing piece - it
wraps an existing `VirtualAlloc` region, and its heaps take placed and
reserved resources - and the documentation closes the door itself: it *creates
a special-purpose diagnostic heap in system memory from an address*.
Diagnostic, system memory, and the GPU reads it over the bus. It is a
debugging bridge (08-interop's route for proving a hypothesis), not a fast
path.

### 2.9 NVK against the proprietary driver (Linux only)

| | proprietary 616.56 | NVK (Mesa 25.x) |
|---|---|---|
| Vulkan version | 1.4 | conformant 1.4 |
| dma-buf import/export | yes | yes |
| host-pointer import | yes on Linux (`VK_EXT_external_memory_host`) | not documented in the NVK page; unverified |
| Win32 handles | no | no |
| shader compiler | proprietary, `libnvidia-gpucomp` (the crash 08-interop saw) | NAK, in Mesa |
| RADV-style aliasing | no | no |

Nothing in this row changes the Windows plan. The one thing worth knowing is
negative and already known: on Linux the fragile part is the shader compiler,
not memory.

## 3. The ranked proposals

Each is ranked on feasibility (can it be built with public API and this tree),
impact (what part of the 51-53 ms it can reach), complexity (how much code and
how many invariants), and correctness risk (what a mistake looks like).

### P1 - Widen the card-side compare until the host scan is gone

**Mechanism.** The hashing compare already exists for carded copies. Extend it
to the copies that are not carded by giving each a card-side twin whose hashes
the compare pass computes (16 B per 64 KiB piece, so a 174 MB buffer costs
about 43 KB of hashes), then have the CPU compare 8-byte hashes and fetch only
differing pieces. The CPU keeps the merge (`put_changed`), because writing the
bytes into title memory is the point.

**Why it should help.** It removes the 64 KiB-by-64 KiB scan, the part of the
22.8 ms that scales with *declared* bytes rather than *changed* bytes.
Declared ranges are the 174 MB heap declared dozens of times over; the changed
bytes are 12.5 MB. Ceiling: most of 22.8 ms; realistic: 5-15 ms.

**What could break.** A hash collision misses a write, so the title reads
stale memory - a silently wrong frame or a stuck loading screen, not a crash.
64-bit hashes over 64 KiB pieces make that vanishingly unlikely, but the piece
whose hash changed must still be re-scanned exactly and never trusted as
proof of equality. Costs VRAM: a twin per big buffer, which is what
`VICTORY_CARD_ALL=1` already does for everything and why it is off.

**Gate.** Coordinator builds with `--features diagnostics`, so `copystat`
splits copy-back into scan and sync ms (`C::BackScanUs`, `C::BackSyncUs`,
`C::BackDiffer`). If the scan is not the majority of the 22.8 ms, drop P1.

### P2 - Let the CPU write the upload side straight into card memory

**Mechanism.** `VICTORY_WINDOWS_BAR_MB=768` creates one `GPU_UPLOAD` buffer,
maps it, and windows are filled by CPU stores with no copy and no change list
(`shadow.rs:589-628`; pooled by 03-memory's `VICTORY_BAR_POOL_FIT`).

**Why it should help.** It removes the GPU-side copy for window bytes; the
tree's own capture says card time falls from 29 to 26 ms per list set and the
frame from 36 to 32 (`shadow.rs:594-596`). It cannot remove the CPU's 15.3 ms
for those bytes, only change its shape: the same 43.4 MB becomes write-combined
stores at an expected 1.5-3 GB/s, i.e. 15-29 ms. So the upside is the GPU's
side and the frame's tail; the downside is a slower store pattern and 1:1 VRAM
commit.

**What could break.** Write-combined stores are only fast when sequential and
full-cache-line; scattered 1.4 KB ranges are the worst case for them, which is
03-memory's warning. `GPU_UPLOAD` needs developer mode and a fully CPU-visible
BAR; the heaps cannot be shared; reads of them from the GPU are documented as
inefficient, so a window a shader writes must not use this path - `shadow.rs:590-
595` says exactly that: if a window were declared to be written, its snapshot
and compare would read through the bus, right but slow.

**Gate.** One A/B run, no code: `VICTORY_WINDOWS_BAR_MB=0` versus `512`, and
check that the log line `card memory the CPU maps` says `supported=true`. If it
says false, P2 is dead until developer mode is on - and that is a machine
change only the user can make, so it must be asked for, not assumed.

### P3 - Make the residency waits cheaper (owned by 03-memory)

**Mechanism.** Batch `MakeResident` calls (`VICTORY_RESIDENT_BATCH=1` as
proposed) and set priorities on the buffers that are about to be declared.

**Why it should help.** 13,400 waits and 3,066 ms of waiting a session, longest
69 ms: that is p99 and hitching, not median. NVIDIA-specific note: the OS pager
does the work, so this shortens the queue of round trips; it does not make one
page-in faster.

**What could break.** Batched residency raises peak commit; a failed
`MakeResident` must fall back per item, not for the whole batch.

**Gate.** p99 and the count of frames over 50 ms at equal median. Already
proposed by 03; I am not re-proposing it, only recording the NVIDIA caveat.

### P4 - Partial residency for demoted textures (reserved resources)

**Mechanism.** Keep a demoted texture's hot 64 KiB tiles mapped and unmap the
rest; `UpdateTileMappings` per window of tiles.

**Why it should help.** 7,024 MB of whole textures were evicted or demoted; a
partly hot texture that stays resident avoids a full re-upload.

**What could break.** Tiled resources never page on their own: a shader
touching an unmapped tile reads zeros, so correctness rests entirely on our
prediction of what the frame will touch. Getting it wrong is a visibly wrong
frame, and the feedback pass that would make it right needs a GPU readback of
its own - the very thing P1 is trying to remove.

**Gate.** Do not build unless P1 lands and the log shows demotion is a
significant share of the frame. 03-memory's finding that the frame is not
VRAM-limited argues it will not be.

### P5 - Hybrid CUDA compute for the compare

**Mechanism.** Share the target heap (`D3D12_HEAP_FLAG_SHARED` +
`cudaExternalMemoryHandleTypeD3D12Heap`) and a D3D12 fence
(`cudaExternalSemaphoreHandleTypeD3D12Fence`), and run the compare as a CUDA
kernel on a CUDA stream, signalled from and to the D3D12 queue.

**Why it might help.** It puts the compare on the GPU without changing the
D3D12 pipeline, and CUDA can also read registered host memory directly.

**Why it is ranked low.** The compare already runs as a D3D12 compute shader
(`CARD_COMPARE`) on the same GPU, so CUDA adds a second compiler, a second
context and a second allocator for no capability we lack; the heaps it can
import are system-memory ones (2.1 forbids sharing the fast ones); and CUDA's
own compiler/driver is an extra failure surface this team has already been
bitten by on Linux (`libnvidia-gpucomp`). Median expected effect: zero.

**Gate.** Only if diagnostics show the D3D12 compute queue saturated while the
CPU compare still dominates, which the 40-51% GPU figure contradicts.

### P6 - A Vulkan compute context with external memory and semaphores

**Mechanism.** A second Vulkan device context sharing buffers
(`VK_KHR_external_memory_win32`) and fences
(`VK_KHR_external_semaphore_win32`), doing the compare or the uploads.

**Why it is ranked low.** D3D12 already has async compute and copy queues; the
interop adds handle types, fence translations and a second driver path for
work that is not GPU-bound (GPU 40-51%). On Linux the equivalent is
interop-inside-interop (08-interop).

**Gate.** None. Do not build.

### P7 - Host pointers and heaps from a host address

**Mechanism.** `VK_EXT_external_memory_host` or
`ID3D12Device3::OpenExistingHeapFromAddress` to let the GPU read the title's
own committed pages, xmem-style, without copies.

**Why it is ranked low.** The D3D12 route is documented as a *diagnostic* heap
in system memory; the Vulkan route is proven only for one 64 KiB allocation at
4096 alignment with a transfer round trip, and the coherence and aliasing
semantics a real port needs are unproven (10-coordinator's reality check).
Both read over PCIe, which is the wrong side of this bottleneck: the frame is
CPU-bound, not bus-bound.

**Gate.** Only as a diagnostic experiment, in the scope 08-interop defined,
never as a performance claim.

### P8 - Move the consumer onto the GPU so no compare is needed

**Mechanism.** The compare exists because the title reads its own memory on the
CPU. Where it only reads to make a *decision* (which buffer to draw, which pass
to run), the decision can be made on the GPU - indirect arguments written by
compute, predication, counters - and the bytes never come back.

**Why it could help.** It is the only design that removes the reason for
copy-back rather than making it cheaper. `indirect.rs`, `indirect/merge.rs` and
`list` already carry indirect work; `VICTORY_WC_NO_BACK` shows the tree already
knows some copies are write-only.

**What could break.** The title's CPU genuinely reads memory for its own logic;
any page kept on the GPU is a page it sees stale. This has to be per-buffer and
evidence-driven (access census), never a policy.

**Gate.** Needs the access census from a coordinator run first, and is worth
doing only if the census shows a large share of copied-back bytes is never read
by the CPU.

## 4. Ranking table

| # | Proposal | Feasibility | Impact (ceiling) | Complexity | Correctness risk |
|---|---|---|---|---|---|
| P1 | wider card-side compare | high: mechanism exists (`shadow.rs:5928`) | up to 22.8 ms | medium | medium: stale bytes, silent |
| P2 | BAR/`GPU_UPLOAD` write-through | high: flag exists, needs dev mode | GPU side 3 ms a frame; CPU side either way | low | medium: WC stores, commit, no SHARED |
| P3 | batched residency | high: 03 owns it | p99 and hitches only | medium | low |
| P4 | tiled partial residency | medium: Tier 3 API, no auto paging | 7 GB churn, unproven | high | high: wrong tile, wrong frame |
| P5 | CUDA hybrid compare | medium: APIs exist and are cited | about zero (same GPU, second path) | high | medium |
| P6 | Vulkan compute interop | low benefit | about zero | high | medium |
| P7 | host-pointer residency | low as a fast path | negative if PCIe-bound | medium | high: unproven semantics |
| P8 | GPU-driven consumers | low today | could remove copy-back wholesale | very high | high |

Order of work if the coordinator wants the best expected value: **P1's
measurement first** (diagnostics build, one run), then **P2's A/B** (one run),
then P1's code, then P3's existing proposal. P4-P8 wait on evidence.

## 5. Rejected, and why (so nobody spends a day on them)

- **CUDA VMM as an aliasing mechanism.** Separate VA space; D3D12 cannot
  consume a CUDA mapping; the fast heaps cannot be shared. The API list in 2.6
  is real, the bridge is not.
- **`OpenExistingHeapFromAddress` as an xmem substitute.** "Special-purpose
  diagnostic heap", system memory, bus reads.
- **Sparse resources as a paging mechanism.** No automatic paging; the
  feedback pass costs more than it saves.
- **Async copy queues as a fix for copy-back.** Already present; the cost is
  CPU-side compare behind the fence, not queue latency.
- **Vulkan compute / external semaphores on Windows.** A second driver path
  for a frame that is not GPU-bound.
- **NVK as a performance target.** No aliasing extension, no Win32 handles;
  keep Linux a validation target.

## 6. Coordination: what is already owned elsewhere

| Lane | Owns | This document adds |
|---|---|---|
| 01-cpu | watch/refresh walk (`VICTORY_NOTES_QUICK`) | nothing; its measurement (0.1-0.35 ms) confirms the compare, not the walk, is the target |
| 02-compare | `compare_batch.rs`, the root-signature guard | the *coverage* argument: batching cannot help a scan that should not run on the CPU at all; P1 is the shape to test after their guard |
| 03-memory | residency, BAR pool (`VICTORY_BAR_POOL_FIT`), the `VICTORY_RESIDENT_BATCH` proposal | the NVIDIA constraints on `GPU_UPLOAD` (dev mode, WRITE_COMBINE, no SHARED flags) and the A/B precondition |
| 04-graphics | rendering correctness | nothing |
| 07-vulkan | the capability probe | the exact claims I will not make from it (2.7) |
| 08-interop | the external-memory bridge | the "diagnostic heap" quote that bounds that bridge |

## 7. The measurements that decide it (none needs new code)

1. **Diagnostics build, one run.** `--features diagnostics` turns on
   `copystat`'s split of copy-back into scan and sync ms and `land`'s
   per-class counters. This single run decides P1 and prices P2.
2. **`VICTORY_WINDOWS_BAR_MB=0` versus `512`** on the same scene window. Watch
   the frame line's `copies` ms and the GPU's utilisation; if `copies` does not
   fall and the frame does not improve, P2 is done.
3. **The log line `card memory the CPU maps`** tells us whether this PC can do
   P2 at all. If it is false, the honest answer is "needs developer mode",
   which is a user decision, not ours.
4. **`copystat::C::BackDiffer`** says how many differing pieces were found: if
   the merge (not the scan) dominates, P1's ceiling is lower than 22.8 ms and
   the next question is why so many bytes really change.

## 8. What would have to be true

- For P1 to help: the host scan is more than half of the 22.8 ms, and a hash
  twin per big buffer fits in VRAM without evicting textures. If the merge
  dominates, P1 halves a smaller number.
- For P2 to help: `GPU_UPLOAD` is supported on this PC (developer mode, full
  BAR), the window bytes are written sequentially, and VRAM commit for them is
  affordable at 13.2 GB of a 16 GB card.
- For P3 to help: the 13,400 waits are page-ins we cause, not the title's own
  allocations, and batching does not raise commit.
- For P8 to help: the access census shows a large share of copied-back bytes is
  never read by the CPU.
- For any of this to reach the goal: the frame stays CPU-bound. GPU
  utilisation of 40-51% says nothing here will be fixed by more GPU work; the
  22.8 ms and the 15.3 ms are both CPU milliseconds.

## 9. Sources

- D3D12 GPU upload heaps: https://microsoft.github.io/DirectX-Specs/d3d/D3D12GPUUploadHeaps.html
  (read 2026-12-02). Quoted: L1 + WRITE_COMBINE, OPTIONS16
  `GPUUploadHeapSupported`, "only be supported with developer mode enabled",
  `L1MemoryFullyCpuAccessible`, no SHARED flags, GPU reads inefficient.
- `D3D12_HEAP_TYPE`: https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_type
  (read 2026-12-02; page last updated 2023-02-14, lists `GPU_UPLOAD` without
  a description, which is why the spec above is the citation for semantics).
- `ID3D12Device3::OpenExistingHeapFromAddress`:
  https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device3-openexistingheapfromaddress
  (read 2026-12-02; last updated 2024-02-22). Quoted: "special-purpose
  diagnostic heap in system memory", "wraps the entire VirtualAlloc region".
- CUDA virtual memory management:
  https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html (read
  2026-12-02): `cuMemAddressReserve`, `cuMemCreate`, `cuMemMap`,
  `cuMemSetAccess`, `cuMemExportToShareableHandle`,
  `cuMemImportFromShareableHandle`, `cuMemGetAllocationGranularity`.
- CUDA external resource interop:
  https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXTRES__INTEROP.html
  (read 2026-12-02): `cudaExternalMemoryHandleTypeD3D12Heap` = 4,
  `cudaExternalMemoryHandleTypeD3D12Resource` = 5,
  `cudaExternalSemaphoreHandleTypeD3D12Fence` = 4.
- NVK: https://docs.mesa3d.org/drivers/nvk.html (read 2026-12-02): consumer
  Blackwell support, conformant Vulkan 1.4, Linux 6.6.
- RADV: https://docs.mesa3d.org/drivers/radv.html (read 2026-12-02): "RADV is
  a Vulkan driver for AMD GCN/RDNA GPUs".
- In-tree: `crates/victory-gpu/src/shadow.rs:471-483, 560-628, 4505-4570,
  5928-5968`; `host.rs:5722-5848, 7083, 8122-8158, 12262-12268, 13379-13426,
  13845-13900`; `pool.rs:739-801`; `access/census.rs`; `host/compare_batch.rs`;
  `residency.rs`; `tiles.rs`.
- Measured numbers: the coordinator baseline report (internal team notes, not
  published in this repository), sections 4 and 5.

