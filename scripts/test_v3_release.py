import json
import gzip
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from verify_v3_release import REQUIRED_GATES, contained, verify, sha


def ledger(gates, version="3.0.0"):
    return {"schema_version": 1, "workspace_version": version, "gates": gates}


class V3ReleaseTests(unittest.TestCase):
    def evidence(self, root, commit, fingerprint, status="pass", reason=None):
        (root / "gate.log").write_text("synthetic test-only gate artifact")
        gates = {}
        for name in REQUIRED_GATES:
            if status == "not_run":
                gates[name] = {"status": "not_run", "reason": reason}
            else:
                gates[name] = {"status": "pass", "source_commit": commit,
                               "source_sha256": fingerprint, "artifact": "gate.log",
                               "artifact_sha256": sha(root / "gate.log")}
        (root / "gates.json").write_text(json.dumps(ledger(gates)))
        (root / "corpus-manifest.json").write_text("{}")
        return gates

    def performance(self, root, commit, fingerprint, name="test-v3-0.json.gz"):
        results = []
        for architecture in ("x86_64", "aarch64"):
            directory = root / f"performance-{architecture}"
            directory.mkdir()
            raw = directory / name
            with gzip.open(raw, "wt") as stream:
                json.dump({"implementation": "v3"}, stream)
            recomputed = {"verdict": "pass", "architecture": architecture,
                          "sources": {"v3": (commit, fingerprint)}}
            results.append(recomputed)
            (directory / "summary.json").write_text(
                json.dumps(dict(recomputed, raw_artifacts={raw.name: sha(raw)})))
        return results

    def test_exact_evidence_and_v3_reports_verify(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commit, fingerprint = "a" * 40, "b" * 64
            self.evidence(root, commit, fingerprint)
            results = self.performance(root, commit, fingerprint)
            with patch("verify_v3_release.summarize", side_effect=results):
                report = verify(root, commit, fingerprint)
            # A v3-named performance report must not be rejected as unrecognised;
            # the V2 regex would have ignored it entirely.
            self.assertEqual(report["status"], "evidence_verified_not_published")
            self.assertEqual(report["version"], "3.0.0")
            self.assertEqual(report["not_run_gates"], [])

    def test_version_is_shape_checked_not_pinned(self):
        # The 2.x-vs-3.0.0 choice belongs to the reviewed API diff, so the
        # verifier must accept a valid version and carry it through rather than
        # hard-coding one and inviting the number to be edited under pressure.
        for version in ("2.1.0", "2.0.0", "3.0.0", "3.2.1"):
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                commit, fingerprint = "a" * 40, "b" * 64
                gates = self.evidence(root, commit, fingerprint)
                (root / "gates.json").write_text(json.dumps(ledger(gates, version)))
                results = self.performance(root, commit, fingerprint)
                with patch("verify_v3_release.summarize", side_effect=results):
                    self.assertEqual(verify(root, commit, fingerprint)["version"], version)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commit, fingerprint = "a" * 40, "b" * 64
            gates = self.evidence(root, commit, fingerprint)
            for bad in ("3.0", "3.0.0-rc1", "v3.0.0", "", None):
                (root / "gates.json").write_text(json.dumps(ledger(gates, bad)))
                with self.assertRaises(ValueError):
                    verify(root, commit, fingerprint)

    def test_not_run_requires_a_reason_and_never_becomes_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commit, fingerprint = "a" * 40, "b" * 64
            # Without a reason, not_run is indistinguishable from a forgotten gate.
            self.evidence(root, commit, fingerprint, status="not_run", reason=None)
            with self.assertRaises(ValueError):
                verify(root, commit, fingerprint)
            self.evidence(root, commit, fingerprint, status="not_run", reason="   ")
            with self.assertRaises(ValueError):
                verify(root, commit, fingerprint)
            # Every gate is not_run, so no platform has a performance bundle and
            # none is fabricated. Reaching the verdict at all is the point: gate
            # status must be decided before evidence is read, or an honest
            # not_run becomes a FileNotFoundError.
            self.evidence(root, commit, fingerprint, status="not_run",
                          reason="no qualification host available")
            report = verify(root, commit, fingerprint)
            # The gap is reported, and the verdict is explicitly not a pass.
            self.assertEqual(report["status"], "verified_with_unrun_gates")
            self.assertEqual(report["platforms"], [])
            for gate in REQUIRED_GATES:
                self.assertIn(gate, report["not_run_gates"])
            for architecture in ("x86_64", "aarch64"):
                self.assertIn(f"performance_{architecture}", report["not_run_gates"])

    def test_not_run_platform_does_not_require_a_performance_bundle(self):
        # The regression this pins: reading performance evidence before deciding
        # gate status raised FileNotFoundError for a legitimately absent
        # platform, replacing an honest not_run with a crash.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commit, fingerprint = "a" * 40, "b" * 64
            gates = self.evidence(root, commit, fingerprint)
            gates["native_aarch64"] = {"status": "not_run", "reason": "no aarch64 host"}
            (root / "gates.json").write_text(json.dumps(ledger(gates)))
            # Only x86_64 evidence exists, as it would in reality.
            results = []
            directory = root / "performance-x86_64"
            directory.mkdir()
            raw = directory / "test-v3-0.json.gz"
            with gzip.open(raw, "wt") as stream:
                json.dump({"implementation": "v3"}, stream)
            recomputed = {"verdict": "pass", "architecture": "x86_64",
                          "sources": {"v3": (commit, fingerprint)}}
            results.append(recomputed)
            directory.joinpath("summary.json").write_text(
                json.dumps(dict(recomputed, raw_artifacts={raw.name: sha(raw)})))
            with patch("verify_v3_release.summarize", side_effect=results):
                report = verify(root, commit, fingerprint)
            self.assertEqual(report["status"], "verified_with_unrun_gates")
            self.assertEqual(report["platforms"], ["x86_64"])
            self.assertIn("native_aarch64", report["not_run_gates"])
            # A not_run platform must not also ship a bundle; that combination is
            # a contradiction rather than a harmless extra file, and it is caught
            # before any evidence is read.
            (root / "performance-aarch64").mkdir()
            with patch("verify_v3_release.summarize", side_effect=results):
                with self.assertRaises(ValueError):
                    verify(root, commit, fingerprint)

    def test_incomplete_inventory_and_unqualified_gates_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commit, fingerprint = "a" * 40, "b" * 64
            (root / "gates.json").write_text(json.dumps(ledger({})))
            with self.assertRaises(ValueError):
                verify(root, commit, fingerprint)
            # A ledger may add gates, but not omit required ones.
            gates = self.evidence(root, commit, fingerprint)
            partial = {name: gates[name] for name in list(REQUIRED_GATES)[:-1]}
            (root / "gates.json").write_text(json.dumps(ledger(partial)))
            with self.assertRaises(ValueError):
                verify(root, commit, fingerprint)
            # Extra gates are allowed by V3.md's "at least" wording.
            extra = dict(gates, extra_gate={"status": "not_run", "reason": "added in v3"})
            (root / "gates.json").write_text(json.dumps(ledger(extra)))
            results = self.performance(root, commit, fingerprint)
            with patch("verify_v3_release.summarize", side_effect=results):
                report = verify(root, commit, fingerprint)
            self.assertIn("extra_gate", report["not_run_gates"])
            # A stale source or an inconclusive status cannot pass.
            (root / "gates.json").write_text(json.dumps(ledger(
                {name: dict(record, source_commit="c" * 40) for name, record in gates.items()})))
            with self.assertRaises(ValueError):
                verify(root, commit, fingerprint)
            (root / "gates.json").write_text(json.dumps(ledger(
                {name: dict(record, status="inconclusive") for name, record in gates.items()})))
            with self.assertRaises(ValueError):
                verify(root, commit, fingerprint)

    def test_changed_evidence_and_escape_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            commit, fingerprint = "a" * 40, "b" * 64
            self.evidence(root, commit, fingerprint)
            results = self.performance(root, commit, fingerprint)
            with patch("verify_v3_release.summarize", side_effect=results):
                self.assertEqual(verify(root, commit, fingerprint)["status"],
                                 "evidence_verified_not_published")
            (root / "gate.log").write_text("changed bytes")
            with self.assertRaises(ValueError):
                verify(root, commit, fingerprint)
            for name in ("../escape.log", "/absolute.log", ""):
                with self.assertRaises((ValueError, TypeError)):
                    contained(root, name)


if __name__ == "__main__":
    unittest.main()
