#!/usr/bin/env python3
"""Unit tests for scripts/ci_nightly.py (no network access required)."""

from __future__ import annotations

import datetime as dt
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_nightly as n


SHA_A = "a" * 40
SHA_B = "b" * 40
SHA256_C = "c" * 64


class NightlyHelperTests(unittest.TestCase):
    def test_read_workspace_version(self) -> None:
        root_cargo = Path(__file__).resolve().parent.parent / "Cargo.toml"
        version = n.read_workspace_version(root_cargo)
        self.assertRegex(version, r"^\d+\.\d+\.\d+$")

    def test_parse_nightly_tag_valid_and_invalid(self) -> None:
        tag = f"v0.1.0-nightly.20261206.42.1.g{SHA_A[:12]}"
        self.assertEqual(n.parse_nightly_tag(tag), (20261206, 42, 1, SHA_A[:12]))
        self.assertIsNone(n.parse_nightly_tag("v0.1.0"))
        self.assertIsNone(n.parse_nightly_tag("v0.1.0-pluh"))
        self.assertIsNone(n.parse_nightly_tag(f"v0.1.0-nightly.20260230.42.1.g{SHA_A[:12]}"))
        self.assertIsNone(n.parse_nightly_tag(f"v0.1.0-nightly.20261206.0.1.g{SHA_A[:12]}"))

    def test_build_plan_skips_unchanged_commit_unless_forced(self) -> None:
        now = dt.datetime(2026, 12, 6, 5, 0, 0, tzinfo=dt.timezone.utc)
        prev_tag = f"v0.1.0-nightly.20261205.10.1.g{SHA_A[:12]}"
        prev_body = "Notes\n" + n.format_release_meta({"source_commit": SHA_A})
        existing = [
            {
                "id": 100,
                "tag_name": prev_tag,
                "prerelease": True,
                "draft": False,
                "body": prev_body,
                "target_commitish": "master",
            }
        ]

        skipped = n.build_plan(
            base_version="0.1.0",
            repository="owner/repo",
            source_commit=SHA_A,
            run_id=11,
            run_attempt=1,
            now_utc=now,
            existing_releases=existing,
            force=False,
        )
        self.assertFalse(skipped["should_build"])
        self.assertEqual(skipped["prev_tag"], prev_tag)
        self.assertEqual(skipped["prev_commit"], SHA_A)

        forced = n.build_plan(
            base_version="0.1.0",
            repository="owner/repo",
            source_commit=SHA_A,
            run_id=11,
            run_attempt=1,
            now_utc=now,
            existing_releases=existing,
            force=True,
        )
        self.assertTrue(forced["should_build"])

        changed = n.build_plan(
            base_version="0.1.0",
            repository="owner/repo",
            source_commit=SHA_B,
            run_id=12,
            run_attempt=1,
            now_utc=now,
            existing_releases=existing,
            force=False,
        )
        self.assertTrue(changed["should_build"])
        self.assertEqual(
            changed["asset"],
            f"victory-pluh-0.1.0-nightly.20261206.12.1.g{SHA_B[:12]}-windows-x86_64-nightly.zip",
        )

        sha256_plan = n.build_plan(
            base_version="0.1.0",
            repository="owner/repo",
            source_commit=SHA256_C,
            run_id=13,
            run_attempt=1,
            now_utc=now,
            existing_releases=[],
            force=False,
        )
        self.assertTrue(sha256_plan["should_build"])
        self.assertEqual(sha256_plan["short_sha"], SHA256_C[:12])

    def test_plan_prune_keeps_newest_and_never_touches_stable(self) -> None:
        releases = [
            {"id": 1, "tag_name": "v0.1.0-pluh", "prerelease": False, "draft": False},
            {"id": 2, "tag_name": "v0.2.0", "prerelease": False, "draft": False},
            {"id": 3, "tag_name": f"v0.1.0-nightly.20261201.1.1.g{SHA_A[:12]}", "prerelease": True, "draft": True},
        ]
        for day in range(1, 11):
            releases.append(
                {
                    "id": 100 + day,
                    "tag_name": f"v0.1.0-nightly.202612{day:02d}.{day}.1.g{SHA_A[:12]}",
                    "prerelease": True,
                    "draft": False,
                }
            )

        removals = n.plan_prune(
            releases,
            keep=7,
            keep_tag=f"v0.1.0-nightly.20261210.10.1.g{SHA_A[:12]}",
        )
        removed_tags = [r["tag_name"] for r in removals]
        self.assertEqual(
            removed_tags,
            [
                f"v0.1.0-nightly.20261203.3.1.g{SHA_A[:12]}",
                f"v0.1.0-nightly.20261202.2.1.g{SHA_A[:12]}",
                f"v0.1.0-nightly.20261201.1.1.g{SHA_A[:12]}",
            ],
        )

    def test_manifest_and_verify_roundtrip(self) -> None:
        now = dt.datetime(2026, 12, 6, 5, 0, 0, tzinfo=dt.timezone.utc)
        plan = n.build_plan(
            base_version="0.1.0",
            repository="owner/repo",
            source_commit=SHA_B,
            run_id=77,
            run_attempt=1,
            now_utc=now,
            existing_releases=[],
            force=False,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan_json = root / "plan.json"
            plan_json.write_text(json.dumps(plan), encoding="utf-8")
            zip_path = root / plan["asset"]
            zip_path.write_bytes(b"PK\x03\x04fake-zip-payload")
            out_dir = root / "out"

            rc = n.main(
                [
                    "manifest",
                    "--plan-json",
                    str(plan_json),
                    "--zip-path",
                    str(zip_path),
                    "--out-dir",
                    str(out_dir),
                    "--repo-root",
                    str(root),
                    "--signed",
                    "false",
                    "--event-name",
                    "workflow_dispatch",
                    "--run-url",
                    "https://github.com/owner/repo/actions/runs/77",
                ]
            )
            self.assertEqual(rc, 0)

            manifest = json.loads((out_dir / "NIGHTLY.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["tag"], plan["tag"])
            self.assertEqual(manifest["target"]["os"], "windows")
            self.assertFalse(manifest["signed"])
            expected_sha = manifest["assets"][plan["asset"]]["sha256"]

            self.assertEqual(
                n.main(["verify", "--zip-path", str(zip_path), "--expected-sha256", expected_sha]),
                0,
            )

            notes = (out_dir / "RELEASE_NOTES.md").read_text(encoding="utf-8")
            parsed_meta = n.extract_release_meta(notes)
            self.assertIsNotNone(parsed_meta)
            assert parsed_meta is not None
            self.assertEqual(parsed_meta["source_commit"], SHA_B)

            checksums = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
            self.assertIn(f"{expected_sha}  {plan['asset']}\n", checksums)
            self.assertIn("  NIGHTLY.json\n", checksums)


if __name__ == "__main__":
    unittest.main()
