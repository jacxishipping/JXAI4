"""Qualification report validation must not convert empty/failing logs to passes."""
import json
from pathlib import Path
import re
import unittest

from qualify_memory_safety import counts

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "docs/qualification/unsafe-review.json"


class SafetyReportCounts(unittest.TestCase):
    def test_sum_native_and_documentation_harnesses(self):
        log = ('test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured\n'
               'test result: ok. 2 passed; 0 failed; 0 ignored; 10 filtered out\n')
        self.assertEqual(counts(log), dict(passed=9, failed=0, ignored=0))

    def test_reject_missing_failed_ignored_and_sanitizer_errors(self):
        okay = 'test result: ok. 2 passed; 0 failed; 0 ignored;'
        for log in ['', 'compiler error', okay+'\ntest result: FAILED.',
                    'test result: ok. 2 passed; 1 failed; 0 ignored;',
                    'test result: ok. 2 passed; 0 failed; 1 ignored;',
                    okay+'\nERROR: AddressSanitizer', okay+'\nERROR: LeakSanitizer',
                    okay+'\nWARNING: ThreadSanitizer: data race',
                    okay+'\nFATAL: ThreadSanitizer: unexpected memory mapping']:
            with self.subTest(log=log), self.assertRaises(ValueError):
                counts(log)


class UnsafeInventoryAccuracy(unittest.TestCase):
    """The inventory must match the tree, because nothing checked it before.

    `unsafe-review.json` published 17 blocks and 11 functions while the tree held
    23 and 15, and `MEMORY_SAFETY.md` repeated the stale numbers. Six sites had
    been added by the packed-tile GEMM and the quantized row-dot dispatch. No
    test compared the recorded inventory to reality, so the drift was silent in
    the one document that claims to "inventory all currently explicit production
    unsafe sites". These assertions make such a gap a test failure.
    """

    def setUp(self):
        self.review = json.loads(REVIEW.read_text())

    def test_recorded_totals_equal_the_sum_of_modules(self):
        modules = self.review["modules"]
        self.assertEqual(self.review["production_unsafe_blocks"],
                         sum(module["unsafe_blocks"] for module in modules))
        self.assertEqual(self.review["production_unsafe_functions"],
                         sum(module["unsafe_functions"] for module in modules))

    def test_each_module_hash_and_count_match_the_tree(self):
        for module in self.review["modules"]:
            path = ROOT / module["path"]
            with self.subTest(module=module["path"]):
                source = path.read_text()
                self.assertEqual(module["unsafe_blocks"],
                                 len(re.findall(r"unsafe\s*\{", source)),
                                 "recorded unsafe block count is stale")
                self.assertEqual(module["unsafe_functions"],
                                 len(re.findall(r"unsafe fn ", source)),
                                 "recorded unsafe function count is stale")
                import hashlib
                self.assertEqual(module["sha256"],
                                 hashlib.sha256(path.read_bytes()).hexdigest(),
                                 "recorded module hash is stale")

    def test_no_production_unsafe_site_is_outside_the_inventory(self):
        recorded = {module["path"] for module in self.review["modules"]}
        for path in (ROOT / "crates").rglob("*.rs"):
            if "/tests/" in path.as_posix():
                continue
            source = path.read_text()
            if re.search(r"unsafe\s*\{", source) or "unsafe fn " in source:
                relative = path.relative_to(ROOT).as_posix()
                self.assertIn(relative, recorded,
                              "production unsafe site missing from inventory")

    def test_published_counts_match_the_inventory(self):
        # The prose is what a reader trusts, so it must not drift from the JSON.
        text = (ROOT / "docs/MEMORY_SAFETY.md").read_text()
        blocks = self.review["production_unsafe_blocks"]
        functions = self.review["production_unsafe_functions"]
        self.assertIn(f"{blocks} unsafe blocks", text)
        self.assertIn(f"{functions} unsafe function declarations", text)


if __name__ == '__main__':
    unittest.main()
