import copy
import unittest

from prepare_v2_corpus import BASELINE, PATTERN
from qualify_v2_performance import summarize, validate_manifest
import hashlib


def fixture(speedup=2.5):
    checkpoints = [{"id": f"qwen2.5-{size}-instruct-v2-{format_name.lower()}", "size": size, "format": format_name,
                    "sha256": "a" * 64, "file_len": 123, "file_name": f"qwen2.5-{size}-instruct-v2-{format_name.lower()}.gguf"}
                   for size in ("1.5b", "7b") for format_name in ("Q4_0", "Q8_0")]
    manifest = {"schema_version": 1, "baseline_commit": BASELINE,
                "numerical_tolerance": {"absolute": 3e-5, "relative": 3e-5}, "checkpoints": checkpoints}
    hardware = {"os": "linux", "architecture": "x86_64", "online_physical_cores": 8,
                "available_parallelism": 8, "memory": {"host_total_bytes": 64 * 1024 ** 3},
                "model": "test-only-host", "vendor": "test", "kernel_release": "test",
                "features": [], "caches": [], "numa_nodes": []}
    environment = {"cpu_affinity_list": "0-7", "governor_cpu0": "performance",
                   "cpu_identity_details": {}, "linux_distribution": "test-only"}
    reports = []
    for record in checkpoints:
        for round_number in range(4):
            for implementation in ("v1", "v2"):
                elapsed = 1000 if implementation == "v1" else 1000 / speedup
                cases = []
                for count in (512, 2048):
                    ids = [PATTERN[index % len(PATTERN)] for index in range(count)]
                    digest = hashlib.sha256(b"".join(token.to_bytes(4, "little") for token in ids)).hexdigest()
                    cases.append({"tokens": count, "prompt_ids": ids, "prompt_sha256": digest,
                                  "selected_kernel_ids": [f"scalar.{record['format'].lower()}.gemm"],
                                  "samples_ns": [elapsed] * 5, "decode_samples_ns": [1000] * 3,
                                  "last_logits": [0.] * 151936, "generated_ids": [1] * 16})
                build = {"profile": "release", "opt_level": "3", "debug_assertions": False,
                         "git_dirty": False, "git_commit": BASELINE if implementation == "v1" else "b" * 40,
                         "source_sha256": ("c" if implementation == "v1" else "d") * 64,
                         "rustc_verbose": "1.85.0", "target": "x86_64-unknown-linux-gnu",
                         "encoded_rustflags": "", "debug_information": "0", "profile_environment_overrides": []}
                report = {"schema_version": 2, "suite": "v2_prefill", "implementation": implementation,
                          "checkpoint_id": record["id"], "model_sha256": record["sha256"], "model_file_len": 123,
                          "requested_threads": 1, "logits_mode": "last", "kernel_policy": "auto",
                          "context_tokens": 4096, "chunk_tokens": 256, "block_tokens": 256,
                          "warmup_runs": 2, "measured_runs": 5, "decode_steps": 16, "decode_measured_runs": 3,
                          "timing_scope": "warm_token_ids_to_next_token_logits_including_output_construction_excluding_reset_validation_checksum_drop_load",
                          "harness_sha256": "e" * 64, "build": build, "hardware": copy.deepcopy(hardware),
                          "environment": copy.deepcopy(environment), "cases": cases}
                reports.append({"round": round_number, "report": report})
    return manifest, reports


class V2PerformanceTests(unittest.TestCase):
    def test_full_matrix_and_speed_gate(self):
        manifest, reports = fixture()
        result = summarize(manifest, reports)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(len(result["cases"]), 16)
        manifest, reports = fixture(1.9)
        self.assertEqual(summarize(manifest, reports)["verdict"], "not_qualified")

    def test_missing_duplicate_and_wrong_baseline_are_rejected(self):
        manifest, reports = fixture()
        with self.assertRaises(ValueError): summarize(manifest, reports[:-1])
        reports[-1] = reports[0]
        with self.assertRaises(ValueError): summarize(manifest, reports)
        manifest["baseline_commit"] = "b" * 40
        with self.assertRaises(ValueError): validate_manifest(manifest)

    def test_noise_and_decode_regression_cannot_pass(self):
        manifest, reports = fixture()
        for item in reports:
            if item["report"]["implementation"] == "v2":
                for case in item["report"]["cases"]: case["decode_samples_ns"] = [1200] * 3
        self.assertEqual(summarize(manifest, reports)["verdict"], "not_qualified")
        for item in reports:
            if item["report"]["implementation"] == "v2" and item["round"] == 3:
                for case in item["report"]["cases"]: case["samples_ns"] = [900] * 5
        self.assertTrue(any(case["result"] == "inconclusive_noise" for case in summarize(manifest, reports)["cases"]))

    def test_host_model_harness_and_numerical_mismatches_fail_closed(self):
        for key, value in (("harness_sha256", "f" * 64), ("model_sha256", "f" * 64)):
            manifest, reports = fixture()
            reports[1]["report"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): summarize(manifest, reports)
        manifest, reports = fixture()
        reports[1]["report"]["hardware"]["os"] = "windows"
        with self.assertRaises(ValueError): summarize(manifest, reports)
        manifest, reports = fixture()
        reports[1]["report"]["cases"][0]["last_logits"][0] = 1.
        with self.assertRaises(ValueError): summarize(manifest, reports)


if __name__ == "__main__":
    unittest.main()
