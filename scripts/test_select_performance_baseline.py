"""Keep imported root commits and explicit performance baselines reproducible."""
import unittest

from select_performance_baseline import select_baseline


class BaselineSelectionTests(unittest.TestCase):
    def select(self, requested="", parent="", requested_repository=""):
        return select_baseline(requested, requested_repository, "owner/candidate",
                               parent, "b" * 40, "owner/historical")

    def test_imported_root_uses_explicit_historical_repository(self):
        for requested in ("", "0" * 40):
            result = self.select(requested)
            self.assertEqual(result["sha"], "b" * 40)
            self.assertEqual(result["repository"], "owner/historical")
            self.assertEqual(result["qualified_bootstrap"], "b" * 40)

    def test_normal_push_and_manual_default_use_parent(self):
        result = self.select(parent="a" * 40)
        self.assertEqual(result["sha"], "a" * 40)
        self.assertEqual(result["repository"], "owner/candidate")
        self.assertEqual(result["qualified_bootstrap"], "")

    def test_explicit_baseline_is_never_silently_replaced(self):
        result = self.select("c" * 40, parent="a" * 40)
        self.assertEqual(result["sha"], "c" * 40)
        self.assertEqual(result["repository"], "owner/candidate")
        result = self.select("c" * 40, requested_repository="owner/other")
        self.assertEqual(result["repository"], "owner/other")

    def test_invalid_inputs_fail_instead_of_choosing_favorable_baseline(self):
        for requested in ("main", "a" * 39, "A" * 40, "bad\nsha"):
            with self.subTest(requested=requested), self.assertRaises(ValueError):
                self.select(requested)
        for repository in ("../other", "owner/repo\nsha=bad", "owner/repo/extra"):
            with self.subTest(repository=repository), self.assertRaises(ValueError):
                self.select("c" * 40, requested_repository=repository)
        with self.assertRaises(ValueError):
            self.select(requested_repository="owner/other")


if __name__ == "__main__":
    unittest.main()
