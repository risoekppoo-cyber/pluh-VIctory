#!/usr/bin/env python3
"""A/B a change on a recorded frame with `victory replay`, without the game.

Runs the capture with baseline and candidate settings (extra `victory replay`
switches, or two shader folders), times both on the card with
`--timing detailed`, saves each run's picture and diffs the two pictures:
max channel difference, share of pixels changed beyond a threshold, RMSE,
PSNR and the frame log's 8x6 grid of Rec. 709 brightness (as
`crates/victory-gpu/src/popwatch.rs` computes it for `framelog.rs`).

    python tools/run_replay_ab.py <capture> --candidate "--merge-barriers"
    python tools/run_replay_ab.py <capture> --shaders <a> --shaders-b <b>
    python tools/run_replay_ab.py --diff a.png b.png
    python tools/run_replay_ab.py --self-test

Pure standard library (PNG reading included); Pillow is used only for PNGs
the built-in reader does not handle (interlaced), and numpy, if present, only
to diff large pictures faster. See docs/replay.md.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys
import tempfile
import time
import zlib

REPO = Path(__file__).resolve().parent.parent
GRID = (8, 6)
LUMA = (0.2126, 0.7152, 0.0722)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------- PNG reading


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _unfilter(raw, width, height, bpp, row_bytes):
    out = bytearray(height * row_bytes)
    prev = bytearray(row_bytes)
    at = 0
    for y in range(height):
        kind = raw[at]
        line = bytearray(raw[at + 1 : at + 1 + row_bytes])
        at += 1 + row_bytes
        if kind == 1:
            for i in range(bpp, row_bytes):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif kind == 2:
            for i in range(row_bytes):
                line[i] = (line[i] + prev[i]) & 0xFF
        elif kind == 3:
            for i in range(row_bytes):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif kind == 4:
            for i in range(row_bytes):
                left = line[i - bpp] if i >= bpp else 0
                upleft = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(left, prev[i], upleft)) & 0xFF
        elif kind != 0:
            raise ValueError(f"PNG row {y}: unknown filter {kind}")
        out[y * row_bytes : (y + 1) * row_bytes] = line
        prev = line
    return out


def read_png_stdlib(data):
    """(width, height, rgb bytes) of an 8- or 16-bit, non-interlaced PNG."""
    if data[:8] != PNG_SIGNATURE:
        raise ValueError("not a PNG")
    at, idat, palette, header = 8, [], None, None
    while at + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[at : at + 8])
        body = data[at + 8 : at + 8 + length]
        at += 12 + length
        if kind == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif kind == b"PLTE":
            palette = body
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
    if header is None:
        raise ValueError("PNG without IHDR")
    width, height, depth, color, _, _, interlace = header
    if interlace:
        raise NotImplementedError("interlaced PNG")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color)
    if channels is None or depth not in (8, 16) or (color == 3 and depth != 8):
        raise NotImplementedError(f"PNG color type {color}, depth {depth}")
    sample = depth // 8
    bpp = channels * sample
    pixels = _unfilter(zlib.decompress(b"".join(idat)), width, height, bpp, width * bpp)
    if sample == 2:
        pixels = pixels[0::2]  # high bytes
    n = width * height
    if color == 2:
        return width, height, bytes(pixels)
    rgb = bytearray(n * 3)
    if color == 6:
        for c in range(3):
            rgb[c::3] = pixels[c::4]
    elif color == 0:
        for c in range(3):
            rgb[c::3] = pixels
    elif color == 4:
        for c in range(3):
            rgb[c::3] = pixels[0::2]
    else:  # palette
        if palette is None:
            raise ValueError("palette PNG without PLTE")
        for i, p in enumerate(pixels):
            rgb[i * 3 : i * 3 + 3] = palette[p * 3 : p * 3 + 3]
    return width, height, bytes(rgb)


def read_png(path):
    """(width, height, rgb bytes); Pillow for what the built-in reader skips."""
    data = Path(path).read_bytes()
    try:
        return read_png_stdlib(data)
    except NotImplementedError as why:
        try:
            from PIL import Image  # optional
        except ImportError:
            raise SystemExit(f"{path}: {why}; install Pillow to read it") from None
        with Image.open(path) as image:
            image = image.convert("RGB")
            return image.width, image.height, image.tobytes()


def write_png(path, width, height, rgb, filters=(0,)):
    """An 8-bit RGB PNG, each row with the next of `filters` (self-test)."""
    bpp, row_bytes = 3, width * 3
    raw, prev = bytearray(), bytes(row_bytes)
    for y in range(height):
        line = rgb[y * row_bytes : (y + 1) * row_bytes]
        kind = filters[y % len(filters)]
        out = bytearray(row_bytes)
        for i in range(row_bytes):
            left = line[i - bpp] if i >= bpp else 0
            upleft = prev[i - bpp] if i >= bpp else 0
            pred = (0, left, prev[i], (left + prev[i]) >> 1, _paeth(left, prev[i], upleft))[kind]
            out[i] = (line[i] - pred) & 0xFF
        raw += bytes([kind]) + out
        prev = line

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    Path(path).write_bytes(
        PNG_SIGNATURE + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------- diffing


def grid_luma(width, height, rgb):
    """Mean Rec. 709 brightness of each cell of an 8x6 grid, row by row."""
    across, down = GRID
    w, h = width // across, height // down
    if w == 0 or h == 0:
        raise ValueError(f"a {width}x{height} picture is smaller than the {across}x{down} grid")
    cells = []
    for n in range(across * down):
        cx, cy = n % across * w, n // across * h
        sums = [0, 0, 0]
        for y in range(cy, cy + h):
            row = rgb[(y * width + cx) * 3 : (y * width + cx + w) * 3]
            for c in range(3):
                sums[c] += sum(row[c::3])
        cells.append(sum(k * s for k, s in zip(LUMA, sums)) / (w * h))
    return cells


def _pixel_stats_numpy(a, b, width, height, threshold):
    import numpy as np  # optional

    x = np.frombuffer(a, dtype=np.uint8).reshape(height * width, 3).astype(np.int16)
    y = np.frombuffer(b, dtype=np.uint8).reshape(height * width, 3).astype(np.int16)
    d = np.abs(x - y)
    per_pixel = d.max(axis=1)
    return int(d.max(initial=0)), int((per_pixel > threshold).sum()), int((d.astype(np.int64) ** 2).sum())


def _pixel_stats_pure(a, b, width, height, threshold):
    row_bytes = width * 3
    peak = changed = sq = 0
    for y in range(height):
        ra, rb = a[y * row_bytes : (y + 1) * row_bytes], b[y * row_bytes : (y + 1) * row_bytes]
        if ra == rb:
            continue
        for i in range(0, row_bytes, 3):
            d0, d1, d2 = abs(ra[i] - rb[i]), abs(ra[i + 1] - rb[i + 1]), abs(ra[i + 2] - rb[i + 2])
            m = max(d0, d1, d2)
            if m:
                peak = max(peak, m)
                changed += m > threshold
                sq += d0 * d0 + d1 * d1 + d2 * d2
    return peak, changed, sq


def diff_images(first, second, threshold=8):
    """Metrics between two (width, height, rgb) pictures of one size."""
    (wa, ha, a), (wb, hb, b) = first, second
    if (wa, ha) != (wb, hb):
        raise ValueError(f"pictures differ in size: {wa}x{ha} and {wb}x{hb}")
    try:
        stats = _pixel_stats_numpy(a, b, wa, ha, threshold)
    except ImportError:
        stats = _pixel_stats_pure(a, b, wa, ha, threshold)
    peak, changed, sq = stats
    pixels = wa * ha
    mse = sq / (pixels * 3)
    rmse = math.sqrt(mse)
    ga, gb = grid_luma(wa, ha, a), grid_luma(wb, hb, b)
    delta = [round(y - x, 3) for x, y in zip(ga, gb)]
    return {
        "width": wa,
        "height": ha,
        "identical": a == b,
        "max_channel_diff": peak,
        "threshold": threshold,
        "changed_pixels": changed,
        "changed_pct": round(changed * 100.0 / pixels, 4),
        "rmse": round(rmse, 4),
        "psnr_db": None if mse == 0 else round(10 * math.log10(255 * 255 / mse), 2),
        "luma_a": round(sum(ga) / len(ga), 3),
        "luma_b": round(sum(gb) / len(gb), 3),
        "grid_delta": delta,
        "grid_max_abs_delta": round(max(abs(d) for d in delta), 3),
        "grid_mean_abs_delta": round(sum(abs(d) for d in delta) / len(delta), 3),
    }


# ---------------------------------------------------------------- replay


HEADER = re.compile(r"^(\S.*?): ([\d.]+) ms on the card \(median of (\d+)\)\s*$")
LOOPS = re.compile(r"^\s+loops, ms: (.*)$")
BUSY = re.compile(r"^\s+submissions busy ([\d.]+) ms, copies standing for CPU writes ([\d.]+) ms, between submissions ([\d.]+) ms")
ROW = re.compile(r"^\s{4}\s*([\d.]+)\s+(\d+)\s+(.+?)\s*$")
PICTURE = re.compile(r"^\s+picture: (?:(the same bytes as presented)|differs from the presented one, PSNR ([\d.inf]+) dB)")
DELTA = re.compile(r"^([+-][\d.]+) ms\s*$")


def parse_replay(text):
    """The runs of a `victory replay` report: median ms, loops, busy/copy/idle
    ms, commands by kind, costliest pipelines, picture vs presented, notes;
    and the `--compare` difference."""
    runs, run, table, delta = [], None, None, None
    for line in text.splitlines():
        if m := HEADER.match(line):
            run = {"what": m[1], "median_ms": float(m[2]), "loops": int(m[3]), "loop_ms": [], "kinds": [], "pipelines": [], "notes": []}
            runs.append(run)
            table = None
        elif m := DELTA.match(line):
            delta = float(m[1])
        elif run is None:
            continue
        elif m := LOOPS.match(line):
            run["loop_ms"] = [float(x) for x in m[1].split()]
        elif m := BUSY.match(line):
            run["busy_ms"], run["cpu_copies_ms"], run["idle_ms"] = (float(m[1]), float(m[2]), float(m[3]))
        elif "by kind of command" in line:
            table = "kinds"
        elif "costliest pipelines" in line:
            table = "pipelines"
        elif m := PICTURE.match(line):
            run["picture_same"] = bool(m[1])
            run["picture_psnr_db"] = None if m[1] else float(m[2])
            table = None
        elif line.strip().startswith("note: "):
            run["notes"].append(line.strip()[6:])
            table = None
        elif table and (m := ROW.match(line)):
            run[table].append({"ms": float(m[1]), "count": int(m[2]), "name": m[3]})
        else:
            table = None
    return {"runs": runs, "delta_ms": delta}


def split_flags(text):
    """Switches given as one string ("--buffers vram --no-barriers")."""
    if not text:
        return []
    if os.name == "nt":  # keep backslashes in paths
        return [p[1:-1] if len(p) > 1 and p[0] == p[-1] == '"' else p for p in shlex.split(text, posix=False)]
    return shlex.split(text)


def find_victory(given):
    if given:
        return Path(given)
    if os.environ.get("VICTORY_EXE"):
        return Path(os.environ["VICTORY_EXE"])
    exe = "victory.exe" if os.name == "nt" else "victory"
    for profile in ("diag", "dev-iter", "release"):
        if (REPO / "target" / profile / exe).exists():
            return REPO / "target" / profile / exe
    raise SystemExit("victory not found: build it (cargo build --locked --profile diag -p victory "
                     "--features diagnostics), or pass --victory / set VICTORY_EXE")


def commands(victory, capture, out, args):
    """The `victory replay` runs: the timing run(s) and the two picture runs."""
    base, cand = split_flags(args.baseline), split_flags(args.candidate)
    shaders_a = ["--shaders", str(args.shaders)] if args.shaders else []
    shaders_b = ["--shaders", str(args.shaders_b)] if args.shaders_b else shaders_a
    replay = [str(victory), "replay", str(capture)]
    timing = ["--timing", "detailed", "--loops", str(args.loops)]
    runs = {}
    if not args.no_timing:
        if base:  # --compare has no baseline switches of its own: two runs
            runs["timing_baseline"] = replay + timing + shaders_a + base + ["--image", str(out / "timing-baseline.png")]
            runs["timing_candidate"] = replay + timing + shaders_b + cand + ["--image", str(out / "timing-candidate.png")]
        else:
            b = ["--shaders-b", str(args.shaders_b)] if args.shaders_b else []
            runs["timing_compare"] = replay + ["--compare"] + timing + shaders_a + b + cand + ["--image", str(out / "timing-compare.png")]
    if not args.no_images:
        runs["image_baseline"] = replay + ["--loops", "1"] + shaders_a + base + ["--image", str(out / "baseline.png")]
        runs["image_candidate"] = replay + ["--loops", "1"] + shaders_b + cand + ["--image", str(out / "candidate.png")]
    return runs


def run_ab(args):
    capture = Path(args.capture)
    if not capture.exists():
        raise SystemExit(f"{capture}: no such capture folder")
    if args.shaders_b and not args.shaders:
        raise SystemExit("--shaders-b needs --shaders (the baseline's shaders)")
    out = Path(args.out) if args.out else capture / f"ab-{time.strftime('%Y%m%d-%H%M%S')}"
    victory = find_victory(args.victory)
    runs = commands(victory, capture, out, args)
    if args.dry_run:
        for name, cmd in runs.items():
            print(f"{name}: {subprocess.list2cmdline(cmd)}")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    result = {"capture": str(capture), "victory": str(victory), "baseline": args.baseline, "candidate": args.candidate,
              "shaders": args.shaders, "shaders_b": args.shaders_b, "commands": {}, "timing": {}}
    for name, cmd in runs.items():
        print(f"[{name}] {subprocess.list2cmdline(cmd)}", flush=True)
        started = time.monotonic()
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        (out / f"{name}.txt").write_text(done.stdout + ("\n--- stderr ---\n" + done.stderr if done.stderr else ""), encoding="utf-8")
        result["commands"][name] = {"cmd": cmd, "exit": done.returncode, "seconds": round(time.monotonic() - started, 1)}
        if done.returncode != 0:
            print(done.stdout[-2000:], done.stderr[-2000:], sep="\n")
            raise SystemExit(f"{name} failed with exit code {done.returncode}; see {out / (name + '.txt')}")
        if name.startswith("timing"):
            result["timing"][name] = parse_replay(done.stdout)
    report_timing(result)
    gate = 0
    if not args.no_images:
        result["image"] = diff_images(read_png(out / "baseline.png"), read_png(out / "candidate.png"), args.threshold)
        report_image(result["image"])
        gate = check_gates(result["image"], args)
    (out / "ab.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"results in {out}")
    return gate


def report_timing(result):
    runs = [r for t in result["timing"].values() for r in t["runs"]]
    if len(runs) < 2:
        return
    a, b = runs[0], runs[-1]
    change = (b["median_ms"] / a["median_ms"] - 1) * 100 if a["median_ms"] else 0.0
    result["timing_summary"] = {"baseline_ms": a["median_ms"], "candidate_ms": b["median_ms"],
                                "delta_ms": round(b["median_ms"] - a["median_ms"], 3), "delta_pct": round(change, 2)}
    print(f"card frame: {a['median_ms']:.2f} -> {b['median_ms']:.2f} ms ({b['median_ms'] - a['median_ms']:+.2f} ms, {change:+.1f}%)")
    kinds_a = {k["name"]: k["ms"] for k in a.get("kinds", [])}
    moved = sorted(((k["ms"] - kinds_a.get(k["name"], 0.0), k["name"]) for k in b.get("kinds", [])), key=lambda x: -abs(x[0]))
    for d, name in moved[:5]:
        if abs(d) >= 0.01:
            print(f"  {d:+8.2f} ms  {name}")


def report_image(m):
    psnr = "inf" if m["psnr_db"] is None else f"{m['psnr_db']:.2f}"
    print(f"picture {m['width']}x{m['height']}: {'identical' if m['identical'] else 'differs'}; max channel diff {m['max_channel_diff']}, "
          f"{m['changed_pct']:.3f}% pixels > {m['threshold']}, RMSE {m['rmse']:.3f}, PSNR {psnr} dB")
    print(f"  brightness {m['luma_a']:.2f} -> {m['luma_b']:.2f}; 8x6 grid delta max {m['grid_max_abs_delta']:.2f}, mean {m['grid_mean_abs_delta']:.2f}")
    across = GRID[0]
    for r in range(GRID[1]):
        print("   " + " ".join(f"{d:+6.1f}" for d in m["grid_delta"][r * across : (r + 1) * across]))


def check_gates(m, args):
    failed = []
    if args.max_changed_pct is not None and m["changed_pct"] > args.max_changed_pct:
        failed.append(f"{m['changed_pct']}% pixels changed > {args.max_changed_pct}%")
    if args.min_psnr is not None and m["psnr_db"] is not None and m["psnr_db"] < args.min_psnr:
        failed.append(f"PSNR {m['psnr_db']} dB < {args.min_psnr} dB")
    if args.max_grid_delta is not None and m["grid_max_abs_delta"] > args.max_grid_delta:
        failed.append(f"grid delta {m['grid_max_abs_delta']} > {args.max_grid_delta}")
    for f in failed:
        print(f"GATE FAILED: {f}")
    return 1 if failed else 0


# ---------------------------------------------------------------- self-test


SAMPLE_REPORT = """\
unchanged: 41.37 ms on the card (median of 5)
  loops, ms: 43.10 41.37 41.20 41.55 41.30
  submissions busy 38.20 ms, copies standing for CPU writes 1.10 ms, between submissions 2.07 ms
  by submission (lists: ms): 0 (12): 10.20, 1 (30): 28.00
  by kind of command, ms (commands):
       20.50    1200  draw
       12.25     310  dispatch
  costliest pipelines, ms (commands):
        6.10      40  gbuffer_opaque 1a2b3c4d
  picture: differs from the presented one, PSNR 48.2 dB
  note: waits of the drawing queue: 3

with the experiments: 39.87 ms on the card (median of 5)
  loops, ms: 41.00 39.87 39.80 39.95 39.90
  submissions busy 36.70 ms, copies standing for CPU writes 1.10 ms, between submissions 2.07 ms
  by kind of command, ms (commands):
       19.00    1200  draw
       12.25     310  dispatch
  picture: the same bytes as presented

-1.50 ms
"""


def self_test():
    checks = 0

    def check(cond, what):
        nonlocal checks
        checks += 1
        if not cond:
            raise AssertionError(what)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        w, h = 64, 48
        rgb = bytearray()
        for y in range(h):
            for x in range(w):
                rgb += bytes(((x * 4) & 255, (y * 5) & 255, (x * y) & 255))
        rgb = bytes(rgb)
        write_png(tmp / "a.png", w, h, rgb, filters=(0, 1, 2, 3, 4))
        check(read_png(tmp / "a.png") == (w, h, rgb), "PNG round trip through all five filters")

        # Other layouts the built-in reader takes: RGBA, gray, 16-bit RGB.
        def chunk(kind, body):
            return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

        def png(color, depth, rows):
            return PNG_SIGNATURE + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 1, depth, color, 0, 0, 0)) + \
                chunk(b"IDAT", zlib.compress(b"".join(b"\0" + r for r in rows))) + chunk(b"IEND", b"")

        check(read_png_stdlib(png(6, 8, [bytes([1, 2, 3, 255, 4, 5, 6, 0])]))[2] == bytes([1, 2, 3, 4, 5, 6]), "RGBA")
        check(read_png_stdlib(png(0, 8, [bytes([7, 9])]))[2] == bytes([7, 7, 7, 9, 9, 9]), "gray")
        check(read_png_stdlib(png(2, 16, [bytes([1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0])]))[2] == bytes([1, 2, 3, 4, 5, 6]), "16-bit")

        a = read_png(tmp / "a.png")
        same = diff_images(a, a)
        check(same["identical"] and same["max_channel_diff"] == 0 and same["rmse"] == 0 and same["psnr_db"] is None, "identical")
        check(same["changed_pixels"] == 0 and same["grid_max_abs_delta"] == 0, "identical grid")

        # +40 red over grid cell (0, 0) exactly (cells are 8x8 here).
        changed = bytearray(rgb)
        for y in range(8):
            for x in range(8):
                i = (y * w + x) * 3
                changed[i] = min(255, changed[i] + 40)
        write_png(tmp / "b.png", w, h, bytes(changed), filters=(4, 3, 2, 1, 0))
        b = read_png(tmp / "b.png")
        m = diff_images(a, b, threshold=8)
        check(m["max_channel_diff"] == 40, f"max diff {m['max_channel_diff']}")
        check(m["changed_pixels"] == 64 and abs(m["changed_pct"] - 64 * 100 / (w * h)) < 1e-3, f"changed {m['changed_pixels']}")
        check(abs(m["rmse"] - math.sqrt(64 * 1600 / (w * h * 3))) < 1e-3, f"rmse {m['rmse']}")
        check(abs(m["psnr_db"] - 10 * math.log10(255 * 255 / (64 * 1600 / (w * h * 3)))) < 0.01, f"psnr {m['psnr_db']}")
        check(abs(m["grid_delta"][0] - 0.2126 * 40) < 1e-3 and all(d == 0 for d in m["grid_delta"][1:]), f"grid {m['grid_delta'][:3]}")
        check(diff_images(a, b, threshold=40)["changed_pixels"] == 0, "threshold is exclusive")
        # The pure path agrees with numpy (when numpy is there, the default).
        check(_pixel_stats_pure(a[2], b[2], w, h, 8) == (40, 64, 64 * 1600), "pure pixel stats")
        try:
            check(_pixel_stats_numpy(a[2], b[2], w, h, 8) == (40, 64, 64 * 1600), "numpy pixel stats")
        except ImportError:
            pass
        try:
            diff_images(a, (w, h - 1, a[2][: w * (h - 1) * 3]))
            check(False, "size mismatch is refused")
        except ValueError:
            checks += 1
        try:
            from PIL import Image  # optional cross-check

            with Image.open(tmp / "b.png") as im:
                check(im.convert("RGB").tobytes() == bytes(changed), "Pillow reads what we wrote")
        except ImportError:
            pass

        r = parse_replay(SAMPLE_REPORT)
        check([x["what"] for x in r["runs"]] == ["unchanged", "with the experiments"], "report runs")
        u, e = r["runs"]
        check(u["median_ms"] == 41.37 and u["loops"] == 5 and u["loop_ms"][0] == 43.10, "report medians")
        check(u["busy_ms"] == 38.20 and u["idle_ms"] == 2.07, "report busy")
        check(u["kinds"][0] == {"ms": 20.5, "count": 1200, "name": "draw"} and len(u["kinds"]) == 2, "report kinds")
        check(u["pipelines"] == [{"ms": 6.1, "count": 40, "name": "gbuffer_opaque 1a2b3c4d"}], "report pipelines")
        check(u["picture_psnr_db"] == 48.2 and e["picture_same"] and u["notes"] == ["waits of the drawing queue: 3"], "report picture")
        check(r["delta_ms"] == -1.5, "report delta")

        ns = argparse.Namespace(baseline="", candidate="--merge-barriers --buffers vram", shaders=None, shaders_b=None,
                                loops=3, no_timing=False, no_images=False)
        cmds = commands(Path("victory.exe"), Path("cap"), Path("out"), ns)
        check(list(cmds) == ["timing_compare", "image_baseline", "image_candidate"], "runs with --compare")
        check(cmds["timing_compare"][3:7] == ["--compare", "--timing", "detailed", "--loops"], "compare switches")
        check("--merge-barriers" in cmds["image_candidate"] and "--merge-barriers" not in cmds["image_baseline"], "candidate switches")
        ns.shaders, ns.shaders_b, ns.candidate = "sa", "sb", ""
        cmds = commands(Path("victory.exe"), Path("cap"), Path("out"), ns)
        check(cmds["timing_compare"][-4:-2] == ["--shaders-b", "sb"], "--shaders-b with --compare")
        check("sa" in cmds["image_baseline"] and "sb" in cmds["image_candidate"], "a shader set per picture")
        ns.baseline = "--no-merge"
        check(list(commands(Path("v"), Path("c"), Path("o"), ns))[:2] == ["timing_baseline", "timing_candidate"], "baseline switches: two timing runs")
        check(split_flags('--only-buffers "name=a b" --loops 2') == ["--only-buffers", "name=a b", "--loops", "2"], "flag split")

    print(f"self-test: {checks} checks passed")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("capture", nargs="?", help="the capture folder (or the VICTORY_RECORD folder)")
    p.add_argument("--baseline", default="", help='replay switches of the baseline (one string, e.g. "--no-merge")')
    p.add_argument("--candidate", default="", help='replay switches of the candidate (e.g. "--merge-barriers")')
    p.add_argument("--shaders", help="the baseline's shader folder (replay --shaders)")
    p.add_argument("--shaders-b", help="the candidate's shader folder (replay --shaders-b)")
    p.add_argument("--loops", type=int, default=5, help="loops of the timing run (default 5)")
    p.add_argument("--victory", help="victory.exe (default: VICTORY_EXE, else target/diag, dev-iter, release)")
    p.add_argument("--out", help="output folder (default: <capture>/ab-<time>)")
    p.add_argument("--threshold", type=int, default=8, help="a pixel changed if a channel moved more than this (default 8)")
    p.add_argument("--no-timing", action="store_true", help="pictures only")
    p.add_argument("--no-images", action="store_true", help="timing only")
    p.add_argument("--dry-run", action="store_true", help="print the replay commands only")
    p.add_argument("--json", help="also write the results here")
    p.add_argument("--max-changed-pct", type=float, help="exit 1 if more pixels changed (percent)")
    p.add_argument("--min-psnr", type=float, help="exit 1 below this PSNR (dB)")
    p.add_argument("--max-grid-delta", type=float, help="exit 1 if an 8x6 grid cell's brightness moved more")
    p.add_argument("--diff", nargs=2, metavar=("A_PNG", "B_PNG"), help="only diff two pictures")
    p.add_argument("--self-test", action="store_true", help="check the PNG reader, diff and report parser; no capture needed")
    # `--candidate --merge-barriers` reads as two options to argparse: join
    # the value to its switch first.
    argv = list(sys.argv[1:] if argv is None else argv)
    for i in range(len(argv) - 2, -1, -1):
        if argv[i] in ("--baseline", "--candidate"):
            argv[i : i + 2] = [f"{argv[i]}={argv[i + 1]}"]
    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.diff:
        m = diff_images(read_png(args.diff[0]), read_png(args.diff[1]), args.threshold)
        report_image(m)
        if args.json:
            Path(args.json).write_text(json.dumps(m, indent=1), encoding="utf-8")
        return check_gates(m, args)
    if not args.capture:
        p.error("a capture folder, --diff or --self-test")
    if args.no_timing and args.no_images:
        p.error("--no-timing and --no-images leave nothing to do")
    return run_ab(args)


if __name__ == "__main__":
    sys.exit(main())
