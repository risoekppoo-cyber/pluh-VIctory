# Testing and templates

## Checks before every pull request (no CI server: run them, fix what you broke, paste the results)
```
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --all-features --locked -- --test-threads=1
cargo run -p xtask -- policy
```
Add tests for logic you change. If a check already fails on `dev`, say so in the pull request;
don't fix unrelated code in the same branch.

## Game test
"Fixed", "faster" or "sharper" needs a run in the game on a real card; unit tests alone don't count.
1. Build `dev` with the change. Series X, 1440p to 4K, ray tracing on.
2. The team's Boat Scene save, from the spot where it loads,
   before and after. Runs on other saves (a house interior, city street) are welcome as extras, named
   on the Scene line.
3. 270 s: stand still 0-150 s (median of 80-150 s), then walk and turn 150-270 s (median of
   150-270 s).
4. A screenshot every second, compared with a run without the change: textures, far objects,
   shadows, light. Note peak RAM and VRAM, and any crash, device loss, hang or refused pipeline.
5. One change per comparison; under about 2 ms difference, run both twice. Compare only runs from
   the same PC.

## Test result (on the pull request; each tester's approval starts with it)
```
Test PC:            <handle>: link to your "Test PCs" comment
Build:              <repository> @ <commit> (dev + this branch)   switches: <VICTORY_...=...>
Launch:             <the full command and every VICTORY_ value>
Settings:           Series X, 1440p -> 4K, ray tracing on
Scene:              Boat Scene | other (which save, where)
Standing (80-150s): <ms> median, <ms> p90   before: <ms>
Walking (150-270s): <ms> median, <ms> p90   before: <ms>
Textures:           same | better | worse (what, where, screenshot times)
Shadows / light:    same | better | worse (what, where, screenshot times)
Peak memory:        <GB> RAM, <GB> VRAM   before: <GB>, <GB>
Crashes:            none | <what>
Local CI:           fmt, clippy (both), tests (both), policy: pass/fail each
```

## Your PC (once, on the pinned "Test PCs" issue; update when hardware or drivers change)
```
Handle:             <handle>
Card:               <model>, <VRAM> GB
Graphics driver:    <version>
CPU:                <model>, <cores>/<threads>
RAM:                <GB>, <speed> MT/s
Storage (game):     <NVMe / SATA SSD / HDD>, <model>
OS:                 Windows 10 / 11 (build) | Linux + Proton (distro, version)
Monitor:            <resolution> @ <Hz>
Resizable BAR/SAM:  on / off
Agent(s) used:      Claude Code / Codex / Gemini / other
```

## Bug reports
Testers press "Export log" in Whiplash-Launcher (personal data removed) and send the file to the
report bot in a private message on Fluxer, never a shared channel. The bot stores it privately, a
triage agent drafts the issue, and the area lead approves it as `ready`. Until the bot exists,
testers send the log privately to the area lead. The report carries:
```
Build:        build-YYYY-MM-DD   switches: <VICTORY_...=... or none>
Card / PC:    <handle>
Scene:        which save, where
What I saw:   what happened, and what should have happened
When:         seconds after world load / screenshot times
Since:        worked in build-<earlier> | always | first time tested
Log:          the exported log; never game files, saves or minidumps
```
