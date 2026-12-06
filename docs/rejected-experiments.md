# Rejected Experiments Ledger

Do **not** re-test these switches, presets, or hypotheses without a concrete architectural change that invalidates the recorded failure mode. `scripts/Test-Victory.ps1` checks `docs/rejected-experiments.json` before launching and warns/blocks on known dead ends unless `-AllowRejected` is passed.

| Switch / Experiment | Date | Hardware / Profile | Observed Result | Why Rejected |
|---|---|---|---|---|
| `VICTORY_TABLE_MEMO_SLOTS=1` | 2026-12-05 | RTX 5080 (Series S & Series X) | Big brightness pulses `2.3% -> 0.0%` (Series S), `10.2% -> 0.1%` (Series X) when disabled; `39.5 ms -> 38.5 ms` | Directly caused whole-frame lighting flicker and texture blips with zero FPS gain. Removed from Fidelity & Extreme presets. |
| `VICTORY_PACE_STEADY=1` | 2026-12-05 | RTX 5080 (Series X 1440p->4K, 30 cap) | Mean `33.9 -> 35.9 ms`, p99 `47.4 -> 56.6 ms`, >8ms jumps `5.7% -> 11.2%` | Made microstutter worse than the standard 30 FPS launcher cap. |
| `VICTORY_ASK_SPREAD=1` | 2026-12-02 & 12-03 | Ryzen 7 9800X3D + RTX 5080 | `+1.1 ms` (`exp4`); re-tested on `exp30` (`3.0 -> 4.0-4.4 ms`, `44.1 -> 43.2 FPS`) | Windows `GetWriteWatch` serializes in the kernel; spreading across threads adds contention. Tested and rejected twice. |
| `VICTORY_ASK_WIDE=1` | 2026-12-03 | Ryzen 7 9800X3D + RTX 5080 | Watch cost `2.7 -> 3.5 ms` (`exp17`) | Same Windows `GetWriteWatch` kernel lock serialization. |
| `VICTORY_AHEAD_GAP_KB=65536` (`64 MiB`) | 2026-12-03 | Ryzen 7 9800X3D + RTX 5080 | Swept pages `1,468 -> 3,895`; FPS crashed `38.1 -> 31.2-34.3` (`exp9`) | Over-wide ahead gap sweeps untouched memory and thrashes bandwidth. Keep `512` KiB (`AHEAD_GAP_KB=512`). |
| `VICTORY_LIST_VIEWS_SHARED=1` | 2026-12-03 | Ryzen 7 9800X3D + RTX 5080 | `+2.7 ms` regression (`exp31`: 780 hits vs 7,942 misses) | Low hit rate; synchronization/lookup cost exceeds savings. |
| `VICTORY_WINDOWS_BAR_MB=1472` | 2026-12-02 | RTX 5080 (16 GB VRAM) | `0x887A0006` (`DXGI_ERROR_DEVICE_HUNG`) at `99.5 s` | Exceeds safe VRAM headroom on 16 GB cards; use `512` (Series X 4K) or `1024` (Series S). |
| `VICTORY_DLSS_MODE=dlaa` + `VICTORY_SERIESX_DLSS=1` | 2026-12-05 | RTX 5080 (Series X) | Boot assert crash in title | Title has no FidelityFX mode for DLAA (1.0x); patch now refuses DLAA. |
| `VICTORY_SPLIT_DISPATCH=0` (Series X) | 2026-12-05 | RTX 5080 (Series X 1440p->4K) | Static bottom 64-row smeared band & solid blue patches | Indirect compute pass `2dc364df5d3278b8` requests `76,000-111,000` groups in X, exceeding D3D12's 65,535 limit. Keep `VICTORY_SPLIT_DISPATCH=1`. |
| `VICTORY_TEXTURE_ROOM_PERCENT=87` (as "increase") | 2026-12-04 | RTX 5080 | Made VRAM throttling worse | Default in `resource.rs` is `90`, not `80`. Setting `87` lowered the ceiling. |
| `VICTORY_SUBMIT_SPLIT=1` (as perf/default profiler) | 2026-12-02 | Ryzen 7 9800X3D + RTX 5080 | `+2.1 ms/frame` overhead (`exp5`) | `Instant::now()` inside 40k-step loop perturbs timings; use only for targeted breakdown runs, never in A/B speed tests. |
| `VICTORY_LIST_VIEWS_TARGETS=1` / `VICTORY_LIST_VIEWS_COPIES=1` | 2026-12-04 | RTX 5080 | Did not fix lighting flicker | Built from scene-drifted bisects before `VICTORY_FRAME_LOG_PICTURE=1` isolated `TABLE_MEMO_SLOTS`; reverted. |
| Smallest-first `SPARE` residency eviction (`exp2`) | 2026-12-02 | RTX 5080 | `send.rs` stalls doubled (`482 -> 1,153`) | Evicts hot small allocations; MRU eviction (`exp3`) fixed it. |
| `Lane::serve` 150 us spin loop (`exp23`) | 2026-12-03 | Ryzen 7 9800X3D | Regressed CPU saturation; reverted in `exp24` | Starves game/render threads on 8-core CPUs. |
| `long_min` 8 MiB -> 2 MiB (`exp16`) | 2026-12-03 | Ryzen 7 9800X3D | Front-pass claims exploded (`95 -> >700`); reverted in `exp17` | Fragments batching and increases lock/claim overhead. |
| Moving `take_coming()` onto `victory-submit` (`exp26`) | 2026-12-03 | Ryzen 7 9800X3D | Added `+3.1 ms` to critical `victory-submit` thread; reverted in `exp27` | Moves work onto the primary CPU bottleneck thread. |
| Unsymbolized Ghidra + live heap scan for script-VM natives | 2026-12-05 | 31 GB RAM host | 72.9 min active runtime, 0 leads, triggered Windows OOM black screen | Running 2 Ghidra JVMs alongside a 26 GB game exceeds 31 GB host RAM; never run Ghidra concurrently with the game. |
