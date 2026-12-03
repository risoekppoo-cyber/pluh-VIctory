# xmem on Linux, and what reaches a 5080

This is research into the public [VIctory-xmem](https://github.com/lobomfz/VIctory-xmem)
project (GPL-3.0-or-later, no game files) against the primary sources it patches,
and an account of which parts of it could matter on this project's Windows/NVIDIA
path and which cannot. It is a reading of source, not a measurement: nothing here
was built or run by this reader. Numbers quoted from the project are its own.

## What the public project is

A fork of this project for Linux with an AMD card, whose patched RADV maps the
title's memory into the GPU's page tables, so the GPU reads and writes title
memory where the title keeps it instead of through copies. One machine, as the
project states: Ryzen 9 5950X, 32 GiB, RX 9070 XT, Arch, Wine 11.22, about
44 FPS at 1080p, Series X profile, ray tracing off. It is not an A/B against
unpatched RADV or vkd3d-proton and no profile is published, so the figure is a
lead, not an established gain.

It builds the whole stack itself (`setup.sh`):

| Component | Revision the project pins |
|---|---|
| Mesa (RADV only, AMD GPUs) | tag `mesa-26.3.1` from gitlab.freedesktop.org |
| vkd3d-proton | `71cae091b06571e51446cf2a937f0b04c237c04d` |
| dxil-spirv | the vkd3d-proton submodule, patched |
| Wine | gitlab.winehq.org master; skipped when Proton is used |
| DXVK (dxgi only) | 3.1.1 |
| DXC | 1.9.2609 (`dxc_2026_09_29`) |
| FSR 4 | FidelityFX SDK 2.4.0 signed DLLs |
| `victory.exe` | built by `cargo xwin` for `x86_64-pc-windows-msvc` |

So the title still runs as a Windows binary; what changes is what the driver
under Wine lets that binary do with the title's address space.

## The patches, file by file

### Mesa: a private aliasing API in `vkMapMemory2`

`src/amd/vulkan/radv_um.h` (new, 29 lines) declares one chain struct and eight
bits, which together are the whole interface:

```c
#define VK_STRUCTURE_TYPE_MEMORY_ALIAS_INFO_RADV ((VkStructureType)1000999001)

typedef struct VkMemoryAliasInfoRADV {
   VkStructureType sType;
   const void *pNext;
   void *pAddress;
   VkDeviceSize size;
   uint32_t protection;
} VkMemoryAliasInfoRADV;
```

`protection` is really an operation word: `SPACE` 0x80000000, `HIDDEN`
0x40000000, `REVEAL` 0x20000000, `BVH64` 0x10000000 (`NODE_TEST` on the Rust
side), `POOL` 0x08000000, `PLACE` 0x04000000, `CARD` 0x02000000, `USAGE`
0x01000000. The driver finds it with a plain walk of `pNext` in
`radv_MapMemory2` / `radv_UnmapMemory2` (`radv_device_memory.c`), and hands it
to two new winsys calls, `buffer_alias_map` / `buffer_alias_unmap`
(`radv_radeon_winsys.h`). Six operations come out of that:

| Op | `pAddress` | `size` | What the driver does |
|---|---|---|---|
| `SPACE` | first and end of the title's address range | - | takes the range as a VA arena; its page tables become the driver's to rewrite |
| `POOL` | - | bytes | allocates a window of 64 KiB pages, each its own GEM handle, in RAM or VRAM as `CARD` asks |
| `REVEAL` / `HIDDEN` | an address in the range, else the window | length | a CPU-only span becomes visible to the GPU, or stops being |
| `PLACE` | the window a page belongs to | length | moves pages between GTT and VRAM |
| `BVH64` | - | - | success, or `VK_ERROR_FEATURE_NOT_PRESENT`; nothing else |
| `USAGE` | four `u64` out | - | written and resident bytes |

### Mesa: the winsys aliasing (`radv_amdgpu_bo.c`, about 1400 added lines)

- An rb-tree of aliases over the title's address range. Each alias holds a
  start, a length, the BO that backs it, the BO offset, and whether it is CPU-
  or card-visible. `um->keep` keeps a page shown once shown; a second tree
  (`shown`) holds what may be mapped.
- Remapping is `AMDGPU_VA_OP_REPLACE` / `_MAP` / `_CLEAR` on a reserved VA
  arena (`ac_drm_va_range_alloc`, `AMDGPU_VA_RANGE_HIGH`), in 2 GiB strides
  with a 4 KiB pad. The GPU's page table entry for a title address is pointed
  at whichever BO currently backs it, or at a 32 MiB zero BO. No copy is made.
- Dirty ranges are collected and merged (`radv_amdgpu_um_flush_locked` sorts
  and coalesces them) and flushed once per submit from `radv_amdgpu_cs.c`, so
  one batch of remaps per submission instead of one per store.
- Every aliased BO is added to the winsys' global BO list, so each submission
  keeps the pages it may touch resident.
- A pool page is a separate GEM handle exported as a dma-buf and mapped into
  the arena; `AMDGPU_GEM_OP` placement moves it between GTT and VRAM, and a
  small IB (the kick) is submitted so the migration has taken effect before
  the title's next submission.
- `RADV_VUM_AUDIT=1` gates an audit path; a 10 s line reports ranges written,
  already-there, unmaps left alone, and maps not shown (then shown on read).
- `radv_amdgpu_um.h` also fixes `can_skip_buffer_l2_flushes` to take a const
  pointer and adds `RADV_LAZY_L2_WRITEBACK` (on unless set to 0): a
  buffer-only source flush sets a pending bit instead of `AC_BARRIER_INV_L2`,
  a destination access that is not served through L2 emits `AC_BARRIER_WB_L2`,
  and `radv_EndCommandBuffer` forces it. This is the one patch hunk that is
  pure Vulkan-semantics bookkeeping and has nothing to do with AMD's page
  tables.

### Mesa: shader side

- `vtn_amd.c`, `spirv_to_nir.c`, `vtn_private.h`: a handler for the
  non-semantic `RADV.bvh64` extension instruction, producing the NIR intrinsic
  for AMD's 64-bit BVH traversal.
- `radv_shader.c`: when the GPU does not have that instruction
  (`compiler_info->ac->has_image_bvh_intersect_ray` false), every such
  intrinsic is replaced with `(-1,-1,-1,-1)`, a miss, rather than failing to
  compile.
- `nir_lower_memory_model.c`: a small addition so the extra memory-model
  handling accepts what the new instructions produce.

### vkd3d-proton

Two changes in `libs/vkd3d/`.

1. `device.c`, the 64-bit embedded descriptor copy. `CopyDescriptorsSimple`
   may read the source descriptors from a shader-visible heap address. That
   address does not carry `VKD3D_RESOURCE_EMBEDDED_CACHED_MASK`, whose low
   bits are used as a tag for CPU-side descriptor memory; the old code
   subtracted the masked form unconditionally, so a source in a heap was read
   from 4 GiB too high. The patch subtracts only when the source carries the
   tag. This is a correctness fix, not a speed-up, and it exists because the
   project's memory model puts descriptor memory where it likes.
2. `d3d12_device_get_max_descriptor_heap_size`: the ceiling no longer depends
   on `has_gpu_upload_heap()` (resizable BAR). Without it, a machine without
   ReBAR could not make the large descriptor heap the title asks for, and the
   fallback path is slow.

Neither changes the API the title sees, and both are AMD-independent.

### dxil-spirv

`dxil_spv_parsed_blob` gains a case for DXIL opcode `0x56424836`, spelled
`VBH6` in the patch, emitting `OpExtInstImport RADV.bvh64` and an
`OpExtInst` whose operands are a descriptor `uint4`, a node `uint2`, an extent,
an origin, a direction and an inverse direction, with a `uint4` result. That is
the title's own traversal call translated to AMD's hardware traversal, so it
runs at all only on an AMD GPU with the instruction. There is no standard
DXIL or SPIR-V form of it.

### Wine (`server/mapping.c`)

The wineserver keeps, per process, a list of views of the same mapping. Every
64-bit app that maps at an address, unmaps, or is checked by
`is_valid_view_addr` walks that list. The patch replaces the walks with an
rb-tree keyed by base address and leaves the list for iteration order, so
lookup is logarithmic in the number of views. It keeps an A/B switch in tree,
`VICTORY_WINE_VIEW_PROFILE=1` (32 calls sampled), which prints microseconds
per tree and per list lookup and any difference in the answers.

Nothing in it is AMD-specific, and nothing in it is Windows: there is no
wineserver on Windows. It is interesting as a shape, not as a file to port.

## The split: public API, driver-specific, unproven

| Piece | Source of the mechanism | On a 5080 with Windows | Evidence |
|---|---|---|---|
| `VkMemoryAliasInfoRADV`, page tables rewritten under a title address | RADV private chain struct, sType 1000999001, plus `amdgpu` VM ops | **No.** No public API on any NVIDIA driver; `UpdateTileMappings` remaps only a reserved resource's tiles | `radv_um.h`; `radv_device_memory.c`; MS `UpdateTileMappings` |
| 64 KiB paging with a policy on top | app-side | **Yes, as policy.** Every driver already moves memory; the policy is ours | this repo's `residency.rs`, `tiles.rs`, `memory.rs` |
| Card memory the CPU writes | resizable BAR, public in principle | **Yes**, `D3D12_HEAP_TYPE_GPU_UPLOAD`, already used by `shadow.rs` | this repo; MS `D3D12_HEAP_TYPE` |
| Our memory given a chosen address | app-side, `VirtualAlloc2` with `MEM_ADDRESS_REQUIREMENTS` | **Yes**, the API exists on Windows; nothing needs the driver | `port_heap.rs`; Win32 |
| `RADV.bvh64` and the `VBH6` DXIL opcode | AMD instruction set, MESA private extension | **No.** No equivalent instruction; a miss is substituted when the hardware lacks it | `radv_shader.c`; `dxil-spirv` patch |
| Deferred L2 writeback | RADV knows when it must write back | **No.** Idea only; in our code it would be a dropped barrier | `radv_amdgpu_um.h` patch |
| `CopyDescriptorsSimple` source masking | vkd3d-proton bug, public | Not applicable to our D3D12 path; the shape of the bug is worth one grep | vkd3d patch |
| Descriptor heap ceiling without ReBAR | vkd3d-proton, public | Not applicable unless we run under Proton | vkd3d patch |
| wineserver view lookups | public Wine | Not applicable; transferable as a shape | wine patch |
| `OPAQUE_WIN32` export of our memory for D3D12 | public extension, both drivers implement it on Windows | **Unproven on NVIDIA**; needs the probe | `um.rs` `memory_of` |
| The whole of it on NVK | NVK has no such extension and no Win32 handles | **No**, without an equivalent NVK patch | Mesa NVK docs |

Anything marked *unproven* here is unproven: the project's own runs, on AMD
under Wine, are the only evidence that these paths work at all.

### The application side (`port_heap.rs`)

The fork also replaces the process's global allocator. `PortHeap` reserves 8 GiB
arenas with `VirtualAlloc2` and `MEM_ADDRESS_REQUIREMENTS`, asking for
addresses above the title's space (floor `um::SPACE.1`, ceiling 1 TiB), hands
them to mimalloc with `mi_manage_os_memory_ex`, and keeps sixteen of them
before it gives up and warns (`port heap: no room above the title's address
space`). Single allocations over 1 GiB, or with an alignment over 64 KiB,
bypass mimalloc and are reserved whole, inside those bounds when possible.

The point is not speed. It is that every byte of our own memory gets a stable
address the driver may be asked to alias, and never one that collides with the
title's. That half is available on Windows as it stands: `VirtualAlloc2` with
`MEM_ADDRESS_REQUIREMENTS` is in the API surface this project already uses. The
half that is missing is the driver that would honour such an address.

## Why it should be faster, and what the project has not shown

Three mechanisms, in the order they are likely to matter:

1. **No copy.** Title memory is reachable by the GPU at the address the title
   uses, so a read of a page that is in VRAM costs a VRAM read, and a write
   costs a VRAM write. In the unpatched stack each of those is a copy through
   PCIe. The code refuses to put pages on the card unless the device heap that
   is CPU-reachable is at least 4 GiB (`um.rs` `probe`: a warn line and no
   paging if the driver does not show card memory at an address of ours).
2. **A page budget that is measured, not assumed.** The base policy moves at
   most 512 pages (32 MiB) per 400 ms pass with a 200 ms tick; the adaptive
   policy recomputes the pass budget from measured move time and the present
   interval (`next_budget`), which is the mechanism most likely to matter for
   frame pacing even when nothing else is transplanted.
3. **Cheaper bookkeeping.** Deferred L2 writeback, one remap batch per
   submission, a GPU-side page diff (`memory/card.rs`, a 64 KiB-page compute
   kernel) instead of a host read of each page, and descriptor heaps that do
   not need ReBAR.

What is not shown: any A/B against the same stack without the patches; which
of the run's figures is render- or present-limited; correctness beyond a
short run; whether the deferred writeback is observable at all on the titles
that were tried. The 44 FPS also comes from a different GPU, a different
driver and a different OS from ours, so it cannot be used to predict our
result.

## Portability, mechanism by mechanism

| Mechanism | AMD RADV (Linux) | NVK on a 5080 (Linux) | D3D12 on a 5080 (Windows) |
|---|---|---|---|
| Private chain struct accepted in `vkMapMemory2` | yes, by patch | not present; would need an equivalent NVK patch | not applicable, no such call |
| Rewriting GPU page tables for a title address | yes, `amdgpu` VM ops at 64 KiB | a patched NVK would have to drive `nouveau` VM_BIND the same way; no public API, unproven for Blackwell | not offered. `UpdateTileMappings` remaps a *reserved resource's* tiles, never an arbitrary CPU address |
| CPU writes to card memory | resizable BAR, mapped VRAM | BAR1 is not exposed as host-visible device memory | `D3D12_HEAP_TYPE_GPU_UPLOAD`, which this project already uses (`shadow.rs` windows) |
| Sharing an allocation between Vulkan and D3D12 | `OPAQUE_WIN32` handles | DMA-BUF only, no Win32 handles | `OPAQUE_WIN32` handles, both ways |
| 64-bit hardware BVH traversal | GFX12-class only | no equivalent instruction | no equivalent; needs our own BVH or Vulkan ray tracing |

The two mechanisms worth separating are *aliasing* and *residency*. Aliasing is
the private API and the page-table rewrite, and it exists on no NVIDIA driver.
Residency is the policy and the bookkeeping around it, and that part is a
program on top of memory movement that every driver already offers.

## Blackwell against the official Mesa documentation

`docs.mesa3d.org/drivers/nvk.html` (read 2026-12-02) says, of hardware
support: *NVK currently supports Kepler (GeForce 600 and 700 series) and later
GPUs up to and including Ada (RTX 4000 series), as well as consumer Blackwell
GPUs (RTX 5000 series)*, and that it is a conformant Vulkan 1.4 implementation
for all officially supported GPUs. It requires a Linux 6.6 kernel or newer, and
from Mesa 25.1 these cards use NVK with Zink for OpenGL as well. An RTX 5080 is
GB203, a consumer Blackwell part, so it is inside the documented support set.
`NVK_DEBUG` takes `gart`, `vm` and `no_compression`; `NVK_EXPERIMENTAL` takes
`dlss` and `video`.

`docs.mesa3d.org/drivers/radv.html` says, in its first line, that RADV is a
Vulkan driver for AMD GCN/RDNA GPUs. The private extension in the fork is
therefore not a feature NVK could be expected to grow: it is an AMD winsys
capability exposed through RADV, and its doc comment and audit switches live
in AMD sources.

So: an RTX 5080 is supported by NVK, and none of that support includes any part
of what the fork patches. On Windows the driver is NVIDIA's own Vulkan/OpenGL
and D3D12 driver, where even the notion of a Vulkan private chain struct
reaching the driver is not something the project can control.

## What the project has that Windows can use now

Ordered by expected value against the difficulty, each behind a switch that is
off by default, each with an owner in this team:

1. **A measured page budget (03).** The arena and tile reclaim paths today
   work in fixed units. The fork's `next_budget` derives a pass budget from the
   time the last pass took against the present interval, so a slow pass shrinks
   itself before it becomes a frame-time spike and a fast one expands. Port
   the policy, not the units: measure the current page cost first.
2. **A GPU-side page diff (03, 04).** `memory/card.rs` compares and updates
   pages in a compute shader on the card, so the host never reads page bytes
   back. This project's `memory.rs` reads a fault list back per frame; the
   difference is a dispatch over pairs of pages, which needs `uav_buffer`
   access to both sides, already possible.
3. **Arena pages in a BAR heap (03).** `shadow.rs` already places loose
   windows in `D3D12_HEAP_TYPE_GPU_UPLOAD` heaps that the CPU writes over the
   bus (`VICTORY_WINDOWS_BAR_MB`, off by default). Extending the same idea to
   the paging arena would remove the directory copy for pages the builder
   writes. Unproven on NVIDIA: cost of GPU stores into a `GPU_UPLOAD` heap, and
   commit charge for the same bytes twice. Measure before writing it.
4. **Range lookups that do not walk a list (01, 03).** The wineserver change is
   the same shape as our per-access address lookups. `um/cpu_reservation.rs`
   already answers membership with a cell bitmap, which is the right shape; if
   a hot path in `xmem.rs` still walks spans per access, that is worth a
   counter before it is worth a rewrite.
5. **Descriptor copy assumption (04).** The vkd3d bug is an unconditional
   offset subtraction where two kinds of address can arrive. Our D3D12 path
   has no equivalent, but the shape is worth a grep in the copy and translation
   paths.

6. **An interop probe (07, 08).** The fork's device is created with only
   `VK_KHR_external_memory_win32`, and its memory is allocated with
   `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` and exported, so D3D12 can
   open it. If that path is to be explored on Windows, the probe should report
   which handle types and which exportable memory types a 5080 accepts, and
   whether an unknown `pNext` struct at `vkMapMemory2` is rejected or ignored.

None of the six needs a driver change, and none changes behaviour while its
switch is off.

## Staged plan

The order is chosen so that no step depends on an unmeasured one above it, and
so that every step can be dropped without leaving a half-working path.

| Step | What | Switch | Pass looks like | Fallback |
|---|---|---|---|---|
| E0 | Capability report from the machine: Vulkan version and driver, extension list, ReBAR-visible size, `GPU_UPLOAD` heap support, whether a private `pNext` at `vkMapMemory2` is refused | none, a tool | a table the coordinator can paste into the report | nothing to fall back from |
| E1 | Instrument the current arena and tile paths: pages moved per pass, cost per page, present interval, faults | `VICTORY_PAGE_STATS` | numbers on a captured frame, no behaviour change | remove the switch |
| E2 | Adaptive pass budget from E1's numbers | `VICTORY_PAGE_ADAPTIVE` | at the same image, p95 frame time better by 5%, or page faults down 30%, at the same VRAM ceiling | fixed budget, which is today's path |
| E3 | GPU-side page diff | `VICTORY_CARD_DIFF` | no image difference on the compare tool, host reads gone from the log, no removal in ten minutes | host-side compare |
| E4 | Arena pages in a BAR heap | `VICTORY_ARENA_BAR` | image equal, frame time better at the cap, commit charge still inside budget | shared memory arena |
| L1 | NVK branch, only if the team wants a Linux row | none yet | `nouveau` VM_BIND plus host-visible VRAM demonstrably able to alias a page, on this card | not on the Windows critical path |

E1 is the gate for E2 and E3: without its numbers a budget change is a guess.
E0 is the gate for E4 and for 07/08's probes.

### What would have to be true for each step to help

- **E2.** Page movement has to be a visible share of the frame, and the
  present interval has to be longer than the move cost at least sometimes.
  If movement is already under a few per cent of the frame, the loop has
  nothing to tune and the step should be dropped rather than tuned.
- **E3.** The host has to be spending time reading page bytes or the fault
  list back. If few pages change per frame, the dispatch costs more than it
  saves.
- **E4.** GPU stores into a `GPU_UPLOAD` heap have to be close to a store
  into `DEFAULT`, and the commit charge for those bytes must fit under the
  ceiling the launcher already imposes. Neither is measured.
- **The whole transplant.** The title's hot page set has to be stable over
  seconds. If it churns every frame, no paging policy helps and the answer is
  to stop paging, not to page better.

## Scope of a code patch, if one is approved

Nothing in this note is a code change, and this reader does not build. For
sizing only:

| Item | Files | Rough size | Risk |
|---|---|---|---|
| E1 counters | `victory-gpu/src/memory.rs`, `residency.rs` | 60-100 lines | none, logging only |
| E2 budget | `victory-gpu/src/memory.rs`, `crates/victory-gpu/src/tiles.rs` caller | 80-150 lines | pacing regression if measured wrong; needs E1 |
| E3 diff kernel | new `victory-gpu/src/memory/diff.rs`, one compute pipeline | 250-400 lines | device removal on a bad barrier; image wrongness is visible and testable |
| E4 BAR arena | `memory.rs` heap selection, `shadow.rs` reuse | 150-250 lines | commit charge, slower GPU stores than assumed |

The driver-side designs (RADV aliasing, `RADV.bvh64`) are not on this list
because they cannot be built for a 5080 on Windows at all.

## What could break, and how the coordinator can tell

- **Pacing.** A larger pass budget can turn one long pass into a visible
  stutter. E2 must be judged on p95 and on the worst frame, not on the mean.
- **Removal.** A compute kernel that writes a page while the GPU reads it, or a
  BAR heap used as a UAV without a barrier, is a `0x887A0006` candidate, which
  this project has seen before. Every E3/E4 run must watch for it.
- **Commit charge.** `GPU_UPLOAD` heaps count against WDDM commit as VRAM. The
  launcher's 768 MiB BAR budget exists because of that; E4 must not grow it
  silently.
- **Image.** Any page-level change must be checked with the compare tool on a
  captured frame, not only by eye.
- Do not port the deferred L2 writeback idea to Windows. It is correct only
  with a driver that knows when it must write back; in our code the equivalent
  would be dropping a barrier, which is a correctness bug with a frame or two
  of latency before it shows.

## Unverified, and worth one check each

- Whether a private `pNext` struct survives Wine's `winevulkan` conversion at
  `vkMapMemory2` on the Wine version the fork pins. The fork's runs imply it
  does; the Wine source is large enough that this reader could not confirm the
  chain walk in a fetched excerpt. One run with `WINEDEBUG=+winevulkan` settles
  it, and it matters for any future Windows-side probe.
- Whether `RADV_VUM_KEEP` is still read. The Rust side's message names it, but
  the pinned Mesa patch hardcodes the equivalent flag and never calls
  `getenv` for it, so the message is stale. No behaviour depends on it.
- The fork's own FPS figure, as above.
- Whether NVIDIA's driver accepts GPU stores into a `GPU_UPLOAD` heap at
  near-VRAM bandwidth. Not measured here.
- Whether `nouveau` on a 5080 can alias a GEM object at an address of the
  app's choosing through VM_BIND, and whether NVK maps VRAM host-visibly.
- What the existing Windows probe does and does not show. It shows
  `VK_EXT_external_memory_host` importing one committed 64 KiB allocation at
  4096-byte alignment, and a transfer round trip through it. It does not show
  compute coherence, aliasing of title memory, or residency. Nothing in this
  note should be read as evidence for any of those.

## Sources

- The project: <https://github.com/lobomfz/VIctory-xmem> (its `README.md`,
  `env.sh`, `run.sh`, `setup.sh`, and the four patches under `patches/`), read
  2026-12-02. The Mesa patch is against tag `mesa-26.3.1`; the vkd3d-proton one
  against `71cae09`; the Wine one against Wine's master, which the project does
  not pin (it clones `gitlab.winehq.org/wine/wine` at setup time), so its
  context will drift.
- RADV: <https://docs.mesa3d.org/drivers/radv.html>
- NVK: <https://docs.mesa3d.org/drivers/nvk.html>
- `ID3D12CommandQueue::UpdateTileMappings`:
  <https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12commandqueue-updatetilemappings>
- `D3D12_HEAP_TYPE`:
  <https://learn.microsoft.com/en-us/windows/win32/api/d3d12/ne-d3d12-d3d12_heap_type>
