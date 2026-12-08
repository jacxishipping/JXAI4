"""The API gate must reject removed and added files, not only changed lines."""
import json
from pathlib import Path
import tempfile
import unittest

from public_api_snapshot import (compare, compare_identities, compare_report,
                                 checkpoint_identities)


class ApiComparisonTests(unittest.TestCase):
    def test_existing_ids_cannot_be_removed_or_retargeted(self):
        old = {"a": {"sha256": "original", "architecture": "llama"}}
        compare_identities(old, dict(old, b={"sha256": "new"}))
        for new in ({}, {"a": {"sha256": "replacement", "architecture": "llama"}}):
            with self.assertRaises(ValueError):
                compare_identities(old, new)
        with self.assertRaises(ValueError):
            checkpoint_identities({"checkpoints": [{"id": "a"}, {"id": "a"}]})

    def test_closed_inventory_and_exact_signatures(self):
        with tempfile.TemporaryDirectory() as directory:
            old, new = Path(directory) / "old", Path(directory) / "new"
            old.mkdir()
            new.mkdir()
            with self.assertRaises(ValueError):
                compare(old, new)
            (old / "crate.txt").write_text("pub mod crate\n")
            with self.assertRaises(ValueError):
                compare(old, new)
            (new / "crate.txt").write_text("pub mod crate\n")
            compare(old, new)
            (new / "crate.txt").write_text("pub mod crate\npub fn crate::added()\n")
            with self.assertRaises(ValueError):
                compare(old, new)
            (new / "crate.txt").write_text("pub mod crate\n")
            (new / "extra.txt").write_text("pub mod extra\n")
            with self.assertRaises(ValueError):
                compare(old, new)


class ApiReportProvenanceTests(unittest.TestCase):
    """The signature gate alone did not verify the recorded provenance.

    That gap was found by mutation, not by reading the code: pointing `--check`
    at a baseline whose `rust_source_sha256` was all zeros exited 0, because only
    `*.txt` files were compared. These tests pin the assertion that closes it.
    """

    def prepare(self, directory):
        expected = Path(directory) / "expected"
        actual = Path(directory) / "actual"
        expected.mkdir()
        actual.mkdir()
        return expected, actual

    def write_report(self, root, fingerprint, records=None):
        (root / "report.json").write_text(json.dumps({
            "schema_version": 1,
            "toolchain": "nightly-2025-03-01",
            "renderer": "cargo-public-api 0.44.2",
            "rust_source_sha256": fingerprint,
            "records": records or [{"package": "rci-quant", "target": "x86_64"}],
        }, indent=2) + "\n")

    def test_matching_provenance_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, actual = self.prepare(directory)
            for root in (expected, actual):
                self.write_report(root, "a" * 64)
            compare_report(expected, actual)

    def test_zeroed_source_fingerprint_is_rejected(self):
        # The exact mutation that previously passed: an all-zero fingerprint.
        with tempfile.TemporaryDirectory() as directory:
            expected, actual = self.prepare(directory)
            self.write_report(expected, "0" * 64)
            self.write_report(actual, "a" * 64)
            with self.assertRaises(ValueError) as caught:
                compare_report(expected, actual)
            self.assertIn("rust_source_sha256", str(caught.exception))

    def test_changed_records_are_rejected_even_with_equal_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, actual = self.prepare(directory)
            self.write_report(expected, "a" * 64, [{"package": "rci-quant"}])
            self.write_report(actual, "a" * 64, [{"package": "rci-quant"},
                                                 {"package": "rci-kernels"}])
            with self.assertRaises(ValueError) as caught:
                compare_report(expected, actual)
            self.assertIn("records", str(caught.exception))

    def test_empty_baseline_report_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            expected, actual = self.prepare(directory)
            self.write_report(actual, "a" * 64)
            with self.assertRaises(ValueError):
                compare_report(expected, actual)


if __name__ == "__main__":
    unittest.main()
