import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prepare_v2_corpus import prepare
from qualify_v2_performance import validate_manifest
import prepare_v2_baseline


class V2PreparationTests(unittest.TestCase):
    def test_baseline_adapter_preserves_source_lock_and_checks_clean_revision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = root / "baseline"
            baseline.mkdir()
            original = 'version = 4\n\n[[package]]\nname = "test-registry-dependency"\nversion = "1.0.0"\nsource = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "pinned"\n'
            (baseline / "Cargo.lock").write_text(original)
            with patch.object(prepare_v2_baseline.subprocess, "check_output", side_effect=[prepare_v2_baseline.BASELINE + "\n", ""]), patch.object(prepare_v2_baseline.subprocess, "run"):
                prepare_v2_baseline.prepare(baseline, root / "adapter")
            self.assertEqual((baseline / "Cargo.lock").read_text(), original)
            self.assertTrue((root / "adapter/src/v2-prefill.rs").is_file())
            with patch.object(prepare_v2_baseline.subprocess, "check_output", side_effect=[prepare_v2_baseline.BASELINE + "\n", " M Cargo.lock"]):
                with self.assertRaises(ValueError): prepare_v2_baseline.prepare(baseline, root / "dirty")
            self.assertFalse((root / "dirty").exists())

    def test_preparation_retains_provenance_and_never_overwrites_freeze(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name in ("small.gguf", "large.gguf", "quantizer"):
                (root / name).write_bytes(name.encode())
            from argparse import Namespace
            args = Namespace(small_f32=root / "small.gguf", large_f32=root / "large.gguf",
                             small_revision="a" * 40, large_revision="b" * 40,
                             reference_revision="c" * 40, quantizer=root / "quantizer",
                             output_directory=root / "frozen")
            def quantize(command, **kwargs):
                Path(command[3]).write_bytes((command[2] + command[4]).encode())
                return Namespace(stdout="synthetic test-only quantizer", stderr="")
            with patch("prepare_v2_corpus.subprocess.run", side_effect=quantize): prepare(args)
            manifest = json.loads((args.output_directory / "manifest.json").read_text())
            self.assertEqual(len(validate_manifest(manifest)), 4)
            self.assertEqual(manifest["qualification_status"], "pending")
            self.assertEqual(len(manifest["prompts"]), 2)
            self.assertEqual(manifest["checkpoints"][0]["source_repository"], "Qwen/Qwen2.5-1.5B-Instruct")
            with self.assertRaises(FileExistsError): prepare(args)


if __name__ == "__main__":
    unittest.main()
