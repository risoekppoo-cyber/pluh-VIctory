"""Compare existing VIctory-Pluh benchmark runs without starting the game."""

import argparse
import json
from pathlib import Path
import re
from statistics import median


ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
DLSS_EVALUATION = re.compile(
    r"DLSS: upscaling recorded .*?render=\[(\d+), (\d+)\] "
    r'output=\[(\d+), (\d+)\] mode="([^"]+)"'
)
DLSS_TOTAL = re.compile(r"\((\d+) by DLSS so far\)")
SWAP_CHAIN = re.compile(r"presenting to a window width=(\d+) height=(\d+)")
WINDOW_ALIGNMENT_SECONDS = 1.0
BVH_LOGS = {
    "the ray-tracing structure builder runs:": "ready",
    "the ray-tracing structure builder stays off:": "stayed off",
    "the ray-tracing structure builder rests for this frame": "paused",
    "a stage of the ray-tracing structure builder, which is off": "skipped",
}


def read_run(directory, after):
    measurement = json.loads((directory / "measurement.json").read_text(encoding="utf-8-sig"))
    measurement["steady"] = [sample for sample in measurement.get("steady", []) if sample[0] >= after]
    if not measurement["steady"]:
        raise ValueError(f"{directory} contains no steady samples at or after {after:g} seconds")
    evidence = {"dlss": set(), "dlss_total": None, "dlss_driver_fallback": False, "swap_chain": set(), "bvh": set()}
    with (directory / "stderr.txt").open(encoding="utf-8", errors="replace") as log:
        for raw in log:
            line = ANSI.sub("", raw)
            if found := DLSS_EVALUATION.search(line):
                width, height, output_width, output_height, mode = found.groups()
                evidence["dlss"].add(f"{mode} {width}x{height} to {output_width}x{output_height}")
            if found := DLSS_TOTAL.search(line):
                evidence["dlss_total"] = int(found[1])
            if "DLSS: the driver refused nearly every upscaling" in line:
                evidence["dlss_driver_fallback"] = True
            if found := SWAP_CHAIN.search(line):
                evidence["swap_chain"].add(f"{found[1]}x{found[2]}")
            for message, state in BVH_LOGS.items():
                if message in line:
                    evidence["bvh"].add(state)
    stdout = directory / "stdout.txt"
    evidence["series_x_unpatched"] = stdout.is_file() and "Series X executable upscaler patching is omitted" in (
        stdout.read_text(encoding="utf-8", errors="replace")
    )
    return measurement, evidence


def match_draws(runs, lower, upper):
    bounds = [
        (min(sample[4] for sample in run["steady"]), max(sample[4] for sample in run["steady"]))
        for run, _ in runs
    ]
    start = max(lower, *(span[0] for span in bounds))
    end = min(upper, *(span[1] for span in bounds))
    samples = [[sample for sample in run["steady"] if start <= sample[4] <= end] for run, _ in runs]
    if not all(samples):
        raise ValueError(f"no steady samples from both runs in a common draw range (observed {bounds})")
    return start, end, samples


def aligned_windows(steady, selected, summaries):
    """Attach each frame-time summary to its nearest draw sample, within one second."""
    matched_times = {sample[0] for sample in selected}
    windows = {}
    for window in summaries:
        closest = min(steady, key=lambda sample: abs(sample[0] - window["t"]))[0]
        if closest in matched_times and abs(closest - window["t"]) <= WINDOW_ALIGNMENT_SECONDS:
            if closest not in windows or abs(closest - window["t"]) < abs(closest - windows[closest]["t"]):
                windows[closest] = window
    return list(windows.values())


def option(args, name, default):
    return args[args.index(name) + 1] if name in args[:-1] else default


def format_run(run, evidence, selected):
    args = run["args"]
    switches = run.get("switches", {})
    windows = aligned_windows(run["steady"], selected, run.get("frame_summaries", []))
    p99 = [window["p99"] for window in windows]
    total = evidence["dlss_total"]
    dlss = ", ".join(sorted(evidence["dlss"])) or ("Inactive" if total == 0 else "Effective mode unobserved")
    if evidence["series_x_unpatched"]:
        dlss += " (Series X upscaler path omitted)"
    if total is not None:
        dlss += f". {total:,} evaluations recorded as successful by last report"
    if evidence["dlss_driver_fallback"]:
        dlss += ". The driver rejected DLSS and the runtime fell back to FidelityFX"
    console = "Series S" if "--series-s" in args else "Series X"
    bvh = ", ".join(sorted(evidence["bvh"])) or "Unobserved"
    return {
        "Completion": run["reason"],
        "Console and requested DLSS": f"{console}, {option(args, '--dlss', 'unspecified')}",
        "Observed swap-chain size": ", ".join(sorted(evidence["swap_chain"])) or "Unobserved",
        "Observed DLSS": dlss,
        "Frame generation request": option(args, "--framegen", "off"),
        "BVH builder request": switches.get("BVH_BUILDER", "unset"),
        "BVH builder log": bvh,
        "Bounce resolve request": switches.get("RT_RESOLVE", "unset"),
        "Median rendered FPS": f"{median(sample[1] for sample in selected):.2f} ({len(selected)} samples)",
        "5 s windows' frame p99 (median / max)": (
            f"{median(p99):.1f} / {max(p99):.1f} ms ({len(windows)} windows)" if p99 else "Unavailable"
        ),
        "Final logged VRAM used / budget": (
            " / ".join(f"{mb:,}" for mb in run["vram_mb"]) + " MiB" if run.get("vram_mb") else "Unobserved"
        ),
        "Device errors": ", ".join(run.get("device_codes", [])) or "None logged",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="run directory containing measurement.json and stderr.txt")
    parser.add_argument("candidate", type=Path, help="run directory containing measurement.json and stderr.txt")
    parser.add_argument("--draws-min", type=int, default=0)
    parser.add_argument("--draws-max", type=int, default=100_000)
    parser.add_argument(
        "--after-sec", nargs=2, type=float, default=(0, 0), metavar=("BASELINE", "CANDIDATE"),
        help="exclude early samples in each run while shaders are compiling",
    )
    args = parser.parse_args()
    try:
        runs = [read_run(directory, after) for directory, after in zip((args.baseline, args.candidate), args.after_sec)]
        start, end, selected = match_draws(runs, args.draws_min, args.draws_max)
        baseline, candidate = [format_run(*run, samples) for run, samples in zip(runs, selected)]
    except (OSError, ValueError, KeyError) as err:
        parser.error(str(err))
    print(f"Common steady range: {start:,} to {end:,} draws/frame. Use the same scene for both runs.\n")
    if any(args.after_sec):
        baseline_after, candidate_after = args.after_sec
        print(f"Samples start {baseline_after:g}s after baseline launch and {candidate_after:g}s after candidate launch.\n")
    print(f"| Metric | {runs[0][0]['label']} | {runs[1][0]['label']} |")
    print("| --- | --- | --- |")
    for metric, value in baseline.items():
        print(f"| {metric} | {value} | {candidate[metric]} |")


if __name__ == "__main__":
    main()
