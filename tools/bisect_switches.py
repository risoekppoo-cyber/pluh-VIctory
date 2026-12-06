"""Automated validated binary-search (ddmin) bisector over VICTORY_* switches.

Drives `scripts/Test-Victory.ps1` with `-NonIntrusive`, `--set-file`, `--drop`,
live switch-echo verification, and scene-fingerprint gating so any regression
(lighting flicker pulses, device errors, or FPS drop) isolates the minimal
culprit switch subset in O(log N) runs instead of dozens of manual trials.

Resumable across quota pauses/reboots via `<out-dir>/bisect_state.json`.
"""

import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile


REPO_ROOT = Path(__file__).resolve().parent.parent
TEST_SCRIPT = REPO_ROOT / "scripts" / "Test-Victory.ps1"
FIDELITY_SCRIPT = REPO_ROOT / "scripts" / "Play-SeriesX-Fidelity.ps1"


def load_preset_switches(preset: str, switches_file: Path | None) -> list[str]:
    if switches_file is not None:
        raw = switches_file.read_text(encoding="utf-8-sig").strip()
        if raw.startswith("{"):
            return sorted(json.loads(raw).keys())
        if raw.startswith("["):
            return sorted(str(x).strip() for x in json.loads(raw) if str(x).strip())
        names = []
        for line in raw.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            names.append(s.split("=", 1)[0].strip())
        return sorted(set(names))

    if preset == "fidelity":
        text = FIDELITY_SCRIPT.read_text(encoding="utf-8-sig")
        found = re.findall(r"'([A-Z0-9_]+)=([^']*)'", text)
        return sorted(
            {
                (k if k.startswith("VICTORY_") else f"VICTORY_{k}")
                for k, _ in found
                if k != "BUILD_NAME"
            }
        )
    if preset == "play":
        play_rs = REPO_ROOT / "apps" / "victory" / "src" / "play.rs"
        text = play_rs.read_text(encoding="utf-8-sig")
        found = re.findall(r'\("(VICTORY_[A-Z0-9_]+)",\s*"[^"]*"\)', text)
        return sorted(set(found))
    raise ValueError(f"Unknown preset: {preset}")


def parse_flicker_rate(log_path: Path) -> float:
    """Extracts big-pulse percentage from framelog output (0.0..100.0)."""
    if not log_path.is_file():
        return 0.0
    text = log_path.read_text(encoding="utf-8", errors="replace")
    # Matches framelog summary or per-frame pulse markers.
    big = len(re.findall(r"big_pulse=true|picture pulse \(big\)", text))
    total = len(re.findall(r"framelog:|frame_log|draws=\d+", text))
    if total == 0:
        return 0.0
    return 100.0 * big / total


def evaluate_trial_result(
    result: dict, predicate: str, threshold: float
) -> tuple[str, str]:
    """Returns ('bad' | 'good' | 'invalid', detail)."""
    if not result.get("liveSwitchVerified", False):
        return "invalid", "live switch echo not verified"
    if not result.get("sceneReached", True):
        return "invalid", f"scene drift (maxDraws={result.get('maxObservedDraws')})"

    errors = result.get("deviceErrors") or []
    if predicate == "errors":
        if errors or result.get("exitCode", 0) != 0:
            return "bad", f"errors={errors} exit={result.get('exitCode')}"
        return "good", "no device errors"

    if predicate == "flicker":
        log_path = Path(result["logPath"]) if result.get("logPath") else Path()
        rate = result.get("bigPulsePct")
        if rate is None:
            rate = parse_flicker_rate(log_path)
        verdict = "bad" if rate >= threshold else "good"
        return verdict, f"bigPulsePct={rate:.2f}% (threshold={threshold:.2f}%)"

    if predicate == "fps":
        fps = result.get("medianFps")
        if fps is None:
            return "invalid", "medianFps unavailable"
        verdict = "bad" if fps < threshold else "good"
        return verdict, f"medianFps={fps:.2f} (threshold={threshold:.2f})"

    raise ValueError(f"Unknown predicate: {predicate}")


def ddmin_bisect(
    candidates: list[str],
    run_fn,
    state: dict,
    state_path: Path | None = None,
    max_retries_on_invalid: int = 1,
) -> dict:
    """Delta-debugging / binary-search minimal failing subset of `candidates`.

    `run_fn(active_subset: list[str], trial_id: str) -> (verdict, detail)` where
    `verdict` is 'bad' (bug reproduces with `active_subset` enabled), 'good'
    (bug gone), or 'invalid' (scene drift / contention).
    """
    cache: dict[tuple[str, ...], tuple[str, str]] = {
        tuple(entry["active"]): (entry["verdict"], entry["detail"])
        for entry in state.get("trials", [])
        if entry["verdict"] in ("bad", "good")
    }

    def save():
        if state_path is not None:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def test(subset: list[str], label: str) -> str:
        key = tuple(sorted(subset))
        if key in cache:
            return cache[key][0]
        for attempt in range(max_retries_on_invalid + 1):
            trial_no = len(state["trials"]) + 1
            verdict, detail = run_fn(list(key), f"t{trial_no:02d}-{label}-a{attempt}")
            state["trials"].append(
                {
                    "trial": trial_no,
                    "label": label,
                    "attempt": attempt,
                    "active": list(key),
                    "dropped": sorted(set(candidates) - set(key)),
                    "verdict": verdict,
                    "detail": detail,
                }
            )
            save()
            if verdict in ("bad", "good"):
                cache[key] = (verdict, detail)
                return verdict
        return "invalid"

    all_sorted = sorted(candidates)
    base_verdict = test(all_sorted, "baseline-all-on")
    if base_verdict != "bad":
        return {
            "status": "baseline_not_bad",
            "verdict": base_verdict,
            "culprits": [],
            "trials": len(state["trials"]),
        }

    none_verdict = test([], "control-all-dropped")
    if none_verdict != "good":
        return {
            "status": "bug_in_base_path",
            "verdict": none_verdict,
            "culprits": [],
            "trials": len(state["trials"]),
        }

    # Standard ddmin loop (binary search when culprit is single switch,
    # generalizes cleanly to 2-switch interactions).
    subset = list(all_sorted)
    n = 2
    while len(subset) >= 2:
        chunk_size = math.ceil(len(subset) / n)
        chunks = [subset[i : i + chunk_size] for i in range(0, len(subset), chunk_size)]
        reduced = False

        # 1. Try each chunk alone (fast binary search for single culprit).
        for idx, chunk in enumerate(chunks):
            if test(chunk, f"chunk-{n}-{idx}") == "bad":
                subset = chunk
                n = 2
                reduced = True
                break
        if reduced:
            continue

        # 2. Try complements (needed for multi-switch interactions).
        if n > 2:
            for idx, chunk in enumerate(chunks):
                complement = [x for x in subset if x not in chunk]
                if complement and test(complement, f"compl-{n}-{idx}") == "bad":
                    subset = complement
                    n = max(n - 1, 2)
                    reduced = True
                    break
        if reduced:
            continue

        if n >= len(subset):
            break
        n = min(len(subset), n * 2)

    return {
        "status": "isolated",
        "culprits": subset,
        "trials": len(state["trials"]),
    }


def make_live_runner(args, all_candidates: list[str]):
    def run_trial(active_subset: list[str], trial_id: str) -> tuple[str, str]:
        dropped = sorted(set(all_candidates) - set(active_subset))
        run_dir = args.out_dir / trial_id
        cmd = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(TEST_SCRIPT),
            "-GameExe",
            str(args.game_exe),
            "-Label",
            trial_id,
            "-Mode",
            args.mode,
            "-Console",
            args.console,
            "-ShutdownSeconds",
            str(args.shutdown_seconds),
            "-OutDir",
            str(run_dir),
            "-NonIntrusive",
        ]
        if args.runtime_exe:
            cmd += ["-RuntimeExe", str(args.runtime_exe)]
        if args.keys_file:
            cmd += ["-KeysFile", str(args.keys_file)]
        if args.min_expected_draws > 0:
            cmd += ["-MinExpectedDraws", str(args.min_expected_draws)]
        if dropped:
            # Write a temp helper? PowerShell -File cannot take string[] cleanly,
            # so invoke via -Command with properly single-quoted Drop array.
            quoted_drops = ",".join("'" + d.replace("'", "''") + "'" for d in dropped)
            ps_args = " ".join(
                [
                    f"& '{str(TEST_SCRIPT).replace(chr(39), chr(39)*2)}'",
                    f"-GameExe '{str(args.game_exe).replace(chr(39), chr(39)*2)}'",
                    f"-Label '{trial_id}'",
                    f"-Mode '{args.mode}'",
                    f"-Console '{args.console}'",
                    f"-ShutdownSeconds {args.shutdown_seconds}",
                    f"-OutDir '{str(run_dir).replace(chr(39), chr(39)*2)}'",
                    "-NonIntrusive",
                    f"-Drop @({quoted_drops})",
                ]
                + (
                    [f"-RuntimeExe '{str(args.runtime_exe).replace(chr(39), chr(39)*2)}'"]
                    if args.runtime_exe
                    else []
                )
                + (
                    [f"-KeysFile '{str(args.keys_file).replace(chr(39), chr(39)*2)}'"]
                    if args.keys_file
                    else []
                )
                + (
                    [f"-MinExpectedDraws {args.min_expected_draws}"]
                    if args.min_expected_draws > 0
                    else []
                )
            )
            cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_args]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        result_path = run_dir / "result.json"
        if not result_path.is_file():
            return "invalid", f"no result.json (rc={proc.returncode}): {proc.stderr.strip()[:200]}"
        result = json.loads(result_path.read_text(encoding="utf-8-sig"))
        return evaluate_trial_result(result, args.predicate, args.threshold)

    return run_trial


def self_test() -> int:
    # 1. Single culprit out of 32 switches (like TABLE_MEMO_SLOTS): must isolate in <= 12 trials.
    switches = [f"VICTORY_SW_{i:02d}" for i in range(32)]
    culprit = "VICTORY_SW_19"
    state = {"trials": []}
    res = ddmin_bisect(
        switches,
        lambda active, _: ("bad" if culprit in active else "good", "mock"),
        state,
    )
    assert res["status"] == "isolated", res
    assert res["culprits"] == [culprit], res
    assert res["trials"] <= 12, f"too many trials: {res['trials']}"

    # 2. Two-switch interaction culprit (A AND B together cause flicker).
    small = [f"VICTORY_S{i}" for i in range(8)]
    state2 = {"trials": []}
    res2 = ddmin_bisect(
        small,
        lambda active, _: (
            "bad" if ("VICTORY_S2" in active and "VICTORY_S6" in active) else "good",
            "mock-pair",
        ),
        state2,
    )
    assert res2["status"] == "isolated" and res2["culprits"] == ["VICTORY_S2", "VICTORY_S6"], res2

    # 3. Scene-drift invalid trial automatically retried and recovered.
    calls = {"n": 0}
    state3 = {"trials": []}

    def flaky_scene(active, _):
        calls["n"] += 1
        if calls["n"] == 3:
            return "invalid", "scene drift"
        return ("bad" if "VICTORY_S5" in active else "good", "ok")

    res3 = ddmin_bisect(small, flaky_scene, state3)
    assert res3["status"] == "isolated" and res3["culprits"] == ["VICTORY_S5"], res3

    # 4. Resume from saved bisect_state.json skips already-completed trials.
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "bisect_state.json"
        s4 = {"trials": []}
        ddmin_bisect(small, lambda a, _: ("bad" if "VICTORY_S1" in a else "good", "ok"), s4, sp)
        saved_count = len(s4["trials"])
        loaded = json.loads(sp.read_text(encoding="utf-8"))
        res4 = ddmin_bisect(
            small,
            lambda _a, _l: (_ for _ in ()).throw(AssertionError("should have used cache")),
            loaded,
            sp,
        )
        assert res4["culprits"] == ["VICTORY_S1"] and res4["trials"] == saved_count

    # 5. Preset parser loads real repo switches.
    fid = load_preset_switches("fidelity", None)
    play = load_preset_switches("play", None)
    assert "VICTORY_SPLIT_DISPATCH" in fid and "VICTORY_SPLIT_DISPATCH" in play

    print(
        f"bisect_switches.py self-test OK "
        f"(32-switch single culprit isolated in {res['trials']} trials; "
        f"pair isolated in {res2['trials']} trials; "
        f"fidelity={len(fid)} switches, play={len(play)} switches)"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run offline unit tests and exit")
    parser.add_argument("--game-exe", type=Path)
    parser.add_argument("--runtime-exe", type=Path)
    parser.add_argument("--preset", choices=("fidelity", "play"), default="fidelity")
    parser.add_argument("--switches-file", type=Path, help="Optional JSON/KEY=VALUE candidate list")
    parser.add_argument("--mode", choices=("timing", "visual"), default="timing")
    parser.add_argument("--console", choices=("series-x", "series-s"), default="series-x")
    parser.add_argument("--predicate", choices=("flicker", "errors", "fps"), default="flicker")
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--shutdown-seconds", type=int, default=120)
    parser.add_argument("--min-expected-draws", type=int, default=0)
    parser.add_argument("--keys-file", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("bisect-runs"))
    args = parser.parse_args()

    if args.self_test:
        return self_test()
    if not args.game_exe:
        parser.error("--game-exe is required unless --self-test is passed")

    candidates = load_preset_switches(args.preset, args.switches_file)
    state_path = args.out_dir / "bisect_state.json"
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {"preset": args.preset, "predicate": args.predicate, "trials": []}
    )
    summary = ddmin_bisect(candidates, make_live_runner(args, candidates), state, state_path)
    print(json.dumps(summary, indent=2))
    return 0 if summary["status"] == "isolated" else 2


if __name__ == "__main__":
    sys.exit(main())
