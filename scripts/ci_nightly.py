#!/usr/bin/env python3
"""Windows nightly release planning, manifest generation, verification, and pruning.

Uses only the Python standard library so CI runners need no extra packages.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import http.client
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

SCHEMA = "victory-nightly/v1"
APP_SLUG = "victory-pluh"
APP_TITLE = "VIctory-Pluh"
META_PREFIX = "<!-- victory-nightly-meta/v1:"
META_SUFFIX = " -->"

SEMVER_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
FULL_SHA_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
NIGHTLY_TAG_RE = re.compile(
    r"^v(?P<base>(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*))"
    r"-nightly\.(?P<date>\d{8})\.(?P<run_id>[1-9][0-9]*)\.(?P<attempt>[1-9][0-9]*)"
    r"\.g(?P<short_sha>[0-9a-f]{12})$"
)

MAX_API_PAGES = 10
MAX_PRUNE_PER_RUN = 20
MAX_CHANGELOG_COMMITS = 30


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_workspace_version(cargo_toml: Path) -> str:
    in_workspace_pkg = False
    for raw_line in cargo_toml.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("[") and line.endswith("]"):
            in_workspace_pkg = line == "[workspace.package]"
            continue
        if in_workspace_pkg:
            match = re.match(r'^version\s*=\s*"([^"]+)"', line)
            if match:
                version = match.group(1)
                if not SEMVER_RE.fullmatch(version):
                    raise ValueError(f"Non-SemVer workspace version in {cargo_toml}: {version!r}")
                return version
    raise ValueError(f"Could not locate [workspace.package].version in {cargo_toml}")


def parse_nightly_tag(tag: str) -> tuple[int, int, int, str] | None:
    """Return (yyyymmdd, run_id, attempt, short_sha) for a valid nightly tag, else None."""
    if not isinstance(tag, str):
        return None
    match = NIGHTLY_TAG_RE.fullmatch(tag)
    if not match:
        return None
    date_str = match.group("date")
    try:
        dt.datetime.strptime(date_str, "%Y%m%d")
    except ValueError:
        return None
    return (
        int(date_str),
        int(match.group("run_id")),
        int(match.group("attempt")),
        match.group("short_sha"),
    )


def extract_release_meta(body: str | None) -> dict[str, Any] | None:
    if not isinstance(body, str) or META_PREFIX not in body:
        return None
    _, rest = body.split(META_PREFIX, 1)
    if META_SUFFIX not in rest:
        return None
    payload, _ = rest.split(META_SUFFIX, 1)
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def format_release_meta(meta: dict[str, Any]) -> str:
    encoded = json.dumps(meta, sort_keys=True, separators=(",", ":")).replace(">", "\\u003e")
    return f"{META_PREFIX}{encoded}{META_SUFFIX}"


def extract_release_commit(release: dict[str, Any]) -> str | None:
    meta = extract_release_meta(release.get("body"))
    if meta:
        commit = meta.get("source_commit")
        if isinstance(commit, str) and FULL_SHA_RE.fullmatch(commit):
            return commit
    target = release.get("target_commitish")
    if isinstance(target, str) and FULL_SHA_RE.fullmatch(target):
        return target
    return None


def nightly_sort_key(release: dict[str, Any]) -> tuple[int, int, int, int]:
    parsed = parse_nightly_tag(release.get("tag_name", ""))
    if parsed is None:
        return (0, 0, 0, 0)
    date_int, run_id, attempt, _ = parsed
    release_id = int(release.get("id") or 0)
    return (date_int, run_id, attempt, release_id)


def filter_nightly_releases(releases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    nightlies = [
        rel
        for rel in releases
        if rel.get("prerelease") is True
        and rel.get("draft") is False
        and parse_nightly_tag(rel.get("tag_name", "")) is not None
    ]
    nightlies.sort(key=nightly_sort_key, reverse=True)
    return nightlies


def write_github_outputs(values: dict[str, str]) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    with Path(output_path).open("a", encoding="utf-8", newline="\n") as handle:
        for key, value in values.items():
            if "\n" in value or "\r" in value:
                raise ValueError(f"Output {key!r} must be single-line")
            handle.write(f"{key}={value}\n")


class GitHubAPI:
    def __init__(self, repository: str, token: str | None) -> None:
        if "/" not in repository or "\n" in repository or "\r" in repository:
            raise ValueError(f"Invalid repository: {repository!r}")
        self.repository = repository
        self.prefix = f"/repos/{repository}"
        self.token = token or ""

    def request(
        self,
        method: str,
        suffix: str,
        *,
        allow_404: bool = False,
    ) -> Any:
        path = f"{self.prefix}{suffix}"
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "victory-pluh-nightly-ci/1",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        conn = http.client.HTTPSConnection("api.github.com", timeout=30)
        try:
            conn.request(method, path, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(16 * 1024 * 1024)
            if allow_404 and resp.status == 404:
                return None
            if not 200 <= resp.status < 300:
                detail = raw.decode("utf-8", errors="replace")[:300]
                raise RuntimeError(f"GitHub API {method} {path} returned {resp.status}: {detail}")
            if resp.status == 204 or not raw:
                return None
            return json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    def list_releases(self, max_pages: int = MAX_API_PAGES) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            batch = self.request("GET", f"/releases?per_page=100&page={page}")
            if not isinstance(batch, list) or not batch:
                break
            results.extend(batch)
            if len(batch) < 100:
                break
        return results

    def delete_release(self, release_id: int) -> None:
        self.request("DELETE", f"/releases/{release_id}")

    def delete_tag(self, tag: str) -> None:
        self.request("DELETE", f"/git/refs/tags/{quote(tag, safe='')}", allow_404=True)


def build_plan(
    *,
    base_version: str,
    repository: str,
    source_commit: str,
    run_id: int,
    run_attempt: int,
    now_utc: dt.datetime,
    existing_releases: list[dict[str, Any]],
    force: bool,
) -> dict[str, Any]:
    if not SEMVER_RE.fullmatch(base_version):
        raise ValueError(f"Invalid base version: {base_version!r}")
    if not FULL_SHA_RE.fullmatch(source_commit):
        raise ValueError(f"Expected 40- or 64-char lowercase hex commit SHA, got: {source_commit!r}")
    if run_id <= 0 or run_attempt <= 0:
        raise ValueError("run_id and run_attempt must be positive integers")

    date_stamp = now_utc.strftime("%Y%m%d")
    short_sha = source_commit[:12]
    version = f"{base_version}-nightly.{date_stamp}.{run_id}.{run_attempt}.g{short_sha}"
    tag = f"v{version}"
    asset = f"{APP_SLUG}-{version}-windows-x86_64-nightly.zip"
    release_name = f"{APP_TITLE} Nightly {tag}"

    nightlies = filter_nightly_releases(existing_releases)
    prev_tag = ""
    prev_commit = ""
    should_build = True
    reason = "new commits available"

    if nightlies:
        latest = nightlies[0]
        prev_tag = str(latest.get("tag_name") or "")
        prev_commit = extract_release_commit(latest) or ""
        if prev_commit == source_commit:
            if force:
                reason = f"forced rebuild of {short_sha} (matches {prev_tag})"
            else:
                should_build = False
                reason = f"no new commits since {prev_tag} ({short_sha})"
    else:
        reason = "no prior nightly release found"

    return {
        "schema": SCHEMA,
        "app": APP_SLUG,
        "channel": "nightly",
        "repository": repository,
        "base_version": base_version,
        "version": version,
        "tag": tag,
        "asset": asset,
        "release_name": release_name,
        "source_commit": source_commit,
        "short_sha": short_sha,
        "date_utc": now_utc.strftime("%Y-%m-%d"),
        "published_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "published_epoch": int(now_utc.timestamp()),
        "run_id": run_id,
        "run_attempt": run_attempt,
        "prev_tag": prev_tag,
        "prev_commit": prev_commit,
        "should_build": should_build,
        "reason": reason,
    }


def collect_changelog(repo_root: Path, prev_commit: str, source_commit: str) -> list[str]:
    if not prev_commit or prev_commit == source_commit:
        return []
    check = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", f"{prev_commit}^{{commit}}"],
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        return []
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "log",
            "--no-merges",
            f"--max-count={MAX_CHANGELOG_COMMITS}",
            "--pretty=format:- `%h` %s",
            f"{prev_commit}..{source_commit}",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def render_release_notes(
    plan: dict[str, Any],
    *,
    zip_name: str,
    zip_sha256: str,
    zip_size: int,
    signed: bool,
    run_url: str,
    changelog: list[str],
) -> str:
    repo = plan["repository"]
    commit = plan["source_commit"]
    short_sha = plan["short_sha"]
    size_mib = zip_size / (1024 * 1024)
    sign_label = "Authenticode signed" if signed else "Unsigned CI build"

    lines = [
        f"Automated Windows x86_64 nightly build of **{APP_TITLE}** from `{short_sha}`.",
        "",
        "| Field | Value |",
        "| --- | --- |",
        f"| Version | `{plan['version']}` |",
        f"| Target | `windows-x86_64` (portable zip) |",
        f"| Commit | [`{short_sha}`](https://github.com/{repo}/commit/{commit}) |",
        f"| Built (UTC) | `{plan['published_at']}` |",
        f"| Archive | `{zip_name}` ({size_mib:.2f} MiB) |",
        f"| SHA-256 | `{zip_sha256}` |",
        f"| Signing | {sign_label} |",
    ]
    if run_url:
        lines.append(f"| Workflow run | [Actions run #{plan['run_id']}]({run_url}) |")

    lines.extend(
        [
            "",
            "## Quick start",
            "",
            f"1. Download and extract `{zip_name}`.",
            "2. Run `VIctory-Pluh.exe` from the extracted `VIctory-Pluh` folder.",
            "3. Point the launcher at your own title executable on disk (this release contains no game files).",
            "",
            "## Verify download (PowerShell)",
            "",
            "```powershell",
            f"(Get-FileHash .\\{zip_name} -Algorithm SHA256).Hash.ToLowerInvariant() -eq '{zip_sha256}'",
            "```",
        ]
    )

    if changelog:
        prev_tag = plan.get("prev_tag")
        heading = f"## Changes since `{prev_tag}`" if prev_tag else "## Recent changes"
        lines.extend(["", heading, ""])
        lines.extend(changelog)
        if prev_tag:
            lines.extend(
                [
                    "",
                    f"Full diff: https://github.com/{repo}/compare/{prev_tag}...{plan['tag']}",
                ]
            )

    meta = {
        "schema": SCHEMA,
        "app": APP_SLUG,
        "channel": "nightly",
        "version": plan["version"],
        "tag": plan["tag"],
        "source_commit": commit,
        "zip_asset": zip_name,
        "zip_sha256": zip_sha256,
        "signed": signed,
        "run_id": plan["run_id"],
        "run_attempt": plan["run_attempt"],
    }
    lines.extend(["", format_release_meta(meta), ""])
    return "\n".join(lines)


def plan_prune(
    releases: list[dict[str, Any]],
    *,
    keep: int,
    keep_tag: str | None = None,
) -> list[dict[str, Any]]:
    if keep < 1:
        raise ValueError("keep must be at least 1")
    nightlies = filter_nightly_releases(releases)
    to_remove: list[dict[str, Any]] = []
    kept = 0
    for rel in nightlies:
        tag = str(rel.get("tag_name") or "")
        if keep_tag and tag == keep_tag:
            kept += 1
            continue
        if kept < keep:
            kept += 1
            continue
        to_remove.append(rel)
    return to_remove[:MAX_PRUNE_PER_RUN]


def cmd_version(args: argparse.Namespace) -> int:
    print(read_workspace_version(Path(args.cargo_toml)))
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    cargo_toml = Path(args.cargo_toml)
    base_version = read_workspace_version(cargo_toml)
    source_commit = args.commit.lower()
    now_utc = dt.datetime.now(dt.timezone.utc)

    existing: list[dict[str, Any]] = []
    if not args.offline:
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        api = GitHubAPI(args.repository, token)
        existing = api.list_releases(max_pages=2)

    plan = build_plan(
        base_version=base_version,
        repository=args.repository,
        source_commit=source_commit,
        run_id=args.run_id,
        run_attempt=args.run_attempt,
        now_utc=now_utc,
        existing_releases=existing,
        force=args.force,
    )

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    write_github_outputs(
        {
            "should_build": "true" if plan["should_build"] else "false",
            "reason": plan["reason"],
            "base_version": plan["base_version"],
            "version": plan["version"],
            "tag": plan["tag"],
            "asset": plan["asset"],
            "release_name": plan["release_name"],
            "source_commit": plan["source_commit"],
            "prev_tag": plan["prev_tag"],
            "prev_commit": plan["prev_commit"],
        }
    )

    print(
        f"Nightly plan: should_build={plan['should_build']} "
        f"tag={plan['tag']} reason={plan['reason']}"
    )
    return 0


def cmd_manifest(args: argparse.Namespace) -> int:
    plan = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
    zip_path = Path(args.zip_path)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Packaged zip not found: {zip_path}")

    zip_name = zip_path.name
    zip_size = zip_path.stat().st_size
    zip_sha256 = sha256_file(zip_path)
    signed = args.signed.lower() == "true"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_url = args.run_url or ""
    manifest = {
        "schema": SCHEMA,
        "app": APP_SLUG,
        "title": APP_TITLE,
        "channel": "nightly",
        "repository": plan["repository"],
        "version": plan["version"],
        "tag": plan["tag"],
        "source_commit": plan["source_commit"],
        "published_at": plan["published_at"],
        "published_epoch": plan["published_epoch"],
        "target": {
            "os": "windows",
            "arch": "x86_64",
            "format": "portable_zip",
        },
        "signed": signed,
        "run": {
            "id": plan["run_id"],
            "attempt": plan["run_attempt"],
            "event": args.event_name or "",
            "url": run_url,
        },
        "assets": {
            zip_name: {
                "sha256": zip_sha256,
                "size": zip_size,
            }
        },
    }

    manifest_path = out_dir / "NIGHTLY.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_sha256 = sha256_file(manifest_path)

    checksum_rows = sorted(
        [
            (zip_name, zip_sha256),
            ("NIGHTLY.json", manifest_sha256),
        ],
        key=lambda item: item[0],
    )
    checksums_text = "".join(f"{digest}  {name}\n" for name, digest in checksum_rows)
    checksums_path = out_dir / "SHA256SUMS.txt"
    checksums_path.write_text(checksums_text, encoding="utf-8", newline="\n")
    checksums_sha256 = sha256_file(checksums_path)

    changelog = collect_changelog(
        Path(args.repo_root),
        str(plan.get("prev_commit") or ""),
        str(plan["source_commit"]),
    )
    notes = render_release_notes(
        plan,
        zip_name=zip_name,
        zip_sha256=zip_sha256,
        zip_size=zip_size,
        signed=signed,
        run_url=run_url,
        changelog=changelog,
    )
    notes_path = out_dir / "RELEASE_NOTES.md"
    notes_path.write_text(notes, encoding="utf-8", newline="\n")

    write_github_outputs(
        {
            "zip_sha256": zip_sha256,
            "manifest_sha256": manifest_sha256,
            "checksums_sha256": checksums_sha256,
        }
    )

    print(
        f"Generated NIGHTLY.json, SHA256SUMS.txt, RELEASE_NOTES.md for {plan['tag']} "
        f"(zip sha256={zip_sha256})"
    )
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    zip_path = Path(args.zip_path)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Asset not found: {zip_path}")
    actual = sha256_file(zip_path)
    expected = args.expected_sha256.strip().lower()
    if actual != expected:
        raise RuntimeError(
            f"SHA-256 mismatch for {zip_path.name}: expected {expected}, got {actual}"
        )
    print(f"Verified {zip_path.name} sha256={actual}")
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        raise RuntimeError("GH_TOKEN or GITHUB_TOKEN is required for pruning")
    api = GitHubAPI(args.repository, token)
    releases = api.list_releases()
    removals = plan_prune(releases, keep=args.keep, keep_tag=args.keep_tag)

    if not removals:
        print(f"Prune: nothing to remove (keep={args.keep}).")
        return 0

    for rel in removals:
        tag = str(rel["tag_name"])
        rel_id = int(rel["id"])
        if args.dry_run:
            print(f"[dry-run] Would delete nightly release {rel_id} and tag {tag}")
            continue
        print(f"Deleting old nightly release {rel_id} ({tag})...")
        api.delete_release(rel_id)
        api.delete_tag(tag)
    print(f"Pruned {len(removals)} old nightly release(s).")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VIctory-Pluh Windows nightly CI helper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_version = sub.add_parser("version", help="Print workspace version from Cargo.toml")
    p_version.add_argument("--cargo-toml", default="Cargo.toml")
    p_version.set_defaults(func=cmd_version)

    p_plan = sub.add_parser("plan", help="Plan a nightly release and check for new commits")
    p_plan.add_argument("--cargo-toml", default="Cargo.toml")
    p_plan.add_argument("--repository", required=True)
    p_plan.add_argument("--commit", required=True)
    p_plan.add_argument("--run-id", type=int, required=True)
    p_plan.add_argument("--run-attempt", type=int, default=1)
    p_plan.add_argument("--force", action="store_true")
    p_plan.add_argument("--offline", action="store_true")
    p_plan.add_argument("--output-json", default="")
    p_plan.set_defaults(func=cmd_plan)

    p_manifest = sub.add_parser("manifest", help="Write NIGHTLY.json, SHA256SUMS.txt, and release notes")
    p_manifest.add_argument("--plan-json", required=True)
    p_manifest.add_argument("--zip-path", required=True)
    p_manifest.add_argument("--out-dir", required=True)
    p_manifest.add_argument("--repo-root", default=".")
    p_manifest.add_argument("--signed", default="false")
    p_manifest.add_argument("--event-name", default="")
    p_manifest.add_argument("--run-url", default="")
    p_manifest.set_defaults(func=cmd_manifest)

    p_verify = sub.add_parser("verify", help="Verify an artifact SHA-256 digest before publishing")
    p_verify.add_argument("--zip-path", required=True)
    p_verify.add_argument("--expected-sha256", required=True)
    p_verify.set_defaults(func=cmd_verify)

    p_prune = sub.add_parser("prune", help="Keep only the newest N nightly prereleases")
    p_prune.add_argument("--repository", required=True)
    p_prune.add_argument("--keep", type=int, default=7)
    p_prune.add_argument("--keep-tag", default="")
    p_prune.add_argument("--dry-run", action="store_true")
    p_prune.set_defaults(func=cmd_prune)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
