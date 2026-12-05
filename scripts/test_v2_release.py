import json
import gzip
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from verify_v2_release import GATES, contained, verify, sha


class V2ReleaseTests(unittest.TestCase):
    def test_exact_gate_artifacts_and_serialized_source_tuples_are_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "gate.log").write_text("synthetic test-only gate artifact")
            commit, fingerprint = "a" * 40, "b" * 64
            gates = {name: {"status": "pass", "source_commit": commit, "source_sha256": fingerprint,
                            "artifact": "gate.log", "artifact_sha256": sha(root / "gate.log")} for name in GATES}
            (root / "gates.json").write_text(json.dumps({"schema_version": 1, "workspace_version": "2.0.0", "gates": gates}))
            (root / "corpus-manifest.json").write_text("{}")
            results = []
            for architecture in ("x86_64", "aarch64"):
                directory = root / f"performance-{architecture}"
                directory.mkdir()
                raw = directory / "test-v1-0.json.gz"
                with gzip.open(raw, "wt") as stream: json.dump({"implementation": "v1"}, stream)
                recomputed = {"verdict": "pass", "architecture": architecture, "sources": {"v2": (commit, fingerprint)}}
                results.append(recomputed)
                (directory / "summary.json").write_text(json.dumps(dict(recomputed, raw_artifacts={raw.name: sha(raw)})))
            with patch("verify_v2_release.summarize", side_effect=results):
                self.assertEqual(verify(root, commit, fingerprint)["status"], "evidence_verified_not_published")
            (root / "gate.log").write_text("changed bytes")
            with self.assertRaises(ValueError): verify(root, commit, fingerprint)

    def test_incomplete_release_cannot_be_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "gates.json").write_text(json.dumps({"schema_version": 1, "workspace_version": "2.0.0", "gates": {}}))
            with self.assertRaises(ValueError): verify(root, "a" * 40, "b" * 64)
            (root / "gates.json").write_text(json.dumps({"schema_version": 1, "workspace_version": "2.0.0", "gates": {name: {"status": "inconclusive", "source_commit": "a" * 40, "source_sha256": "b" * 64} for name in GATES}}))
            with self.assertRaises(ValueError): verify(root, "a" * 40, "b" * 64)

    def test_evidence_cannot_escape_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError): contained(root, "../outside")
            with self.assertRaises(ValueError): contained(root, str(root.resolve()))
            self.assertEqual(contained(root, "native/report.json"), (root / "native/report.json").resolve())


if __name__ == "__main__":
    unittest.main()
