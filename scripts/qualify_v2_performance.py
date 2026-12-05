"""Collect alternating same-host v1/v2 rounds and fail closed on v2 release gates."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess

from prepare_v2_corpus import BASELINE, PATTERN
from track_performance import source_sha

ROUNDS = 4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_manifest(manifest):
    require(manifest["schema_version"] == 1 and manifest["baseline_commit"] == BASELINE, "Wrong frozen baseline")
    require(manifest["numerical_tolerance"] == {"absolute": 3e-5, "relative": 3e-5}, "Numerical gates cannot be relaxed")
    records = manifest["checkpoints"]
    expected = {(size, format_name) for size in ("1.5b", "7b") for format_name in ("Q4_0", "Q8_0")}
    require(len(records) == 4 and {(record["size"], record["format"]) for record in records} == expected, "Incomplete checkpoint matrix")
    require(len({record["id"] for record in records}) == 4, "Duplicate checkpoint ID")
    for record in records:
        require(record["id"] == f"qwen2.5-{record['size']}-instruct-v2-{record['format'].lower()}", "Unexpected checkpoint ID")
        require(record["file_name"] == record["id"] + ".gguf", "Unexpected corpus filename")
        require(re.fullmatch("[0-9a-f]{64}", record["sha256"]) is not None and type(record["file_len"]) is int and record["file_len"] > 0, "Invalid model identity")
        require(Path(record["file_name"]).name == record["file_name"] and not any(separator in record["file_name"] for separator in ("/", "\\")), "Unsafe corpus filename")
    return {record["id"]: record for record in records}


def host_identity(report):
    build, hardware, environment = report["build"], report["hardware"], report["environment"]
    require(build["profile"] == "release" and build["opt_level"] == "3" and build["debug_assertions"] is False, "Optimized release build required")
    require(build["git_dirty"] is False and re.fullmatch("[0-9a-f]{40}", build["git_commit"]) is not None, "Clean exact source checkout required")
    require(re.fullmatch("[0-9a-f]{64}", build["source_sha256"]) is not None, "Missing source fingerprint")
    require(hardware["os"] == "linux" and hardware["architecture"] in ("x86_64", "aarch64"), "Native Linux host required")
    require((hardware["online_physical_cores"] or 0) >= 8 and (hardware["available_parallelism"] or 0) >= 8, "Eight physical and available cores required")
    require((hardware["memory"]["host_total_bytes"] or 0) >= 64 * 1024 ** 3, "64 GiB native host required")
    require(bool(environment["cpu_affinity_list"]) and bool(environment["governor_cpu0"]), "Observable affinity/frequency policy required")
    return {"build": {key: build[key] for key in ("rustc_verbose", "target", "profile", "opt_level", "encoded_rustflags", "debug_information", "profile_environment_overrides")},
            "hardware": {key: hardware[key] for key in ("architecture", "model", "vendor", "kernel_release", "features", "caches", "numa_nodes", "online_physical_cores", "available_parallelism")},
            "environment": {key: environment[key] for key in ("cpu_affinity_list", "cpu_identity_details", "linux_distribution", "governor_cpu0")}}


def validate_report(report, records):
    require(report["schema_version"] == 2 and report["suite"] == "v2_prefill", "Wrong benchmark schema")
    require(report["implementation"] in ("v1", "v2"), "Unknown implementation")
    require(report["requested_threads"] == 1 and report["logits_mode"] == "last" and report["kernel_policy"] == "auto", "Headline requires one-thread automatic next-token workload")
    require((report["context_tokens"], report["chunk_tokens"], report["block_tokens"], report["warmup_runs"], report["measured_runs"], report["decode_steps"], report["decode_measured_runs"]) == (4096, 256, 256, 2, 5, 16, 3), "Measurement configuration changed")
    require(report["timing_scope"] == "warm_token_ids_to_next_token_logits_including_output_construction_excluding_reset_validation_checksum_drop_load", "Timing scope changed")
    record = records[report["checkpoint_id"]]
    require(report["model_sha256"] == record["sha256"] and report["model_file_len"] == record["file_len"], "Model identity changed")
    if report["implementation"] == "v1":
        require(report["build"]["git_commit"] == BASELINE, "Wrong v1 release source")
    require(len(report["cases"]) == 2 and {case["tokens"] for case in report["cases"]} == {512, 2048}, "Missing or duplicate prompt cases")
    for case in report["cases"]:
        require(any(f".{record['format'].lower()}." in name for name in case["selected_kernel_ids"]), "Expected retained format did not execute")
        expected = [PATTERN[index % len(PATTERN)] for index in range(case["tokens"])]
        require(case["prompt_ids"] == expected, "Prompt IDs changed")
        digest = hashlib.sha256(b"".join(token.to_bytes(4, "little") for token in expected)).hexdigest()
        require(case["prompt_sha256"] == digest, "Prompt hash changed")
        for field, count in (("samples_ns", 5), ("decode_samples_ns", 3)):
            values = case[field]
            require(len(values) == count and all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in values), "Invalid timing samples")
        require(len(case["generated_ids"]) == 16 and all(type(token) is int and 0 <= token < 151936 for token in case["generated_ids"]), "Invalid greedy continuation")
        require(len(case["last_logits"]) == 151936 and all(type(value) in (int, float) and math.isfinite(value) for value in case["last_logits"]), "Invalid full-vocabulary logits")
    return host_identity(report)


def dispersion(values):
    median = statistics.median(values)
    return max((max(values) - min(values)) / median,
               statistics.median(abs(value - median) for value in values) / median)


def summarize(manifest, reports):
    records = validate_manifest(manifest)
    require(len(reports) == 4 * ROUNDS * 2, "Four paired rounds per checkpoint are required")
    common_host = None
    harness = None
    fingerprints = {}
    repeated_logits = {}
    cases = {}
    for item in reports:
        report, round_number = item["report"], item["round"]
        require(type(round_number) is int and 0 <= round_number < ROUNDS, "Invalid process round")
        host = validate_report(report, records)
        if common_host is None:
            common_host, harness = host, report["harness_sha256"]
        require(host == common_host and report["harness_sha256"] == harness, "Host, compiler, affinity or harness mismatch")
        implementation = report["implementation"]
        fingerprint = (report["build"]["git_commit"], report["build"]["source_sha256"])
        require(fingerprints.setdefault(implementation, fingerprint) == fingerprint, "Source changed across rounds")
        for case in report["cases"]:
            repeat_key = (report["checkpoint_id"], case["tokens"], implementation)
            require(repeated_logits.setdefault(repeat_key, case["last_logits"]) == case["last_logits"], "Same-binary logits changed across process rounds")
            key = (report["checkpoint_id"], case["tokens"], round_number, implementation)
            require(key not in cases, "Duplicate measurement")
            cases[key] = case
    outcomes = []
    speedups = []
    for checkpoint in records:
        for tokens in (512, 2048):
            paired = [(cases[(checkpoint, tokens, round_number, "v1")], cases[(checkpoint, tokens, round_number, "v2")]) for round_number in range(ROUNDS)]
            for baseline, candidate in paired:
                require(baseline["generated_ids"] == candidate["generated_ids"], "Greedy continuation differs")
                require(all(abs(left - right) <= 3e-5 * (1 + abs(left)) for left, right in zip(baseline["last_logits"], candidate["last_logits"])), "Numerical tolerance exceeded")
            for scope, field in (("prefill", "samples_ns"), ("decode", "decode_samples_ns")):
                baseline = [statistics.median(left[field]) for left, _ in paired]
                candidate = [statistics.median(right[field]) for _, right in paired]
                ratio = statistics.median(candidate) / statistics.median(baseline)
                noisy = max(dispersion(baseline), dispersion(candidate), *(statistics.median(abs(value - statistics.median(case[field])) for value in case[field]) / statistics.median(case[field]) for pair in paired for case in pair)) > 0.05
                round_ratios = [right / left for left, right in zip(baseline, candidate)]
                result = "inconclusive_noise" if noisy else "investigate_regression" if ratio > 1.05 and all(value > 1.05 for value in round_ratios) else "inconclusive_rounds" if ratio > 1.05 else "no_regression_observed"
                outcomes.append({"checkpoint_id": checkpoint, "tokens": tokens, "scope": scope, "candidate_over_baseline": ratio, "round_ratios": round_ratios, "result": result})
                if scope == "prefill": speedups.append(1 / ratio)
    geometric_mean = math.exp(sum(math.log(value) for value in speedups) / len(speedups))
    passed = geometric_mean >= 2 and all(outcome["result"] == "no_regression_observed" for outcome in outcomes)
    return {"schema_version": 2, "architecture": common_host["hardware"]["architecture"], "verdict": "pass" if passed else "not_qualified", "prefill_geometric_mean_speedup": geometric_mean, "sources": fingerprints, "cases": outcomes}


def collect(args):
    manifest = json.loads(args.corpus_manifest.read_text())
    records = validate_manifest(manifest)
    frozen_manifest_sha256 = sha(args.corpus_manifest)
    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=False)
    roots = {"v1": args.baseline_root.resolve(), "v2": args.candidate_root.resolve()}
    binaries = {"v1": args.baseline_binary.resolve(), "v2": args.candidate_binary.resolve()}
    sources = {name: source_sha(root) for name, root in roots.items()}
    binary_hashes = {name: sha(binary) for name, binary in binaries.items()}
    reports = []
    for round_number in range(ROUNDS):
        for checkpoint, record in records.items():
            model = args.corpus_manifest.resolve().parent / record["file_name"]
            require(model.stat().st_size == record["file_len"] and sha(model) == record["sha256"], "Corpus model does not match frozen identity")
            for implementation in (("v1", "v2") if round_number % 2 == 0 else ("v2", "v1")):
                command = [str(binaries[implementation]), str(model), checkpoint, "1", "last", "auto"]
                completed = subprocess.run(command, cwd=roots[implementation], capture_output=True, check=False)
                stem = f"{checkpoint}-{implementation}-{round_number}"
                (output / f"{stem}.stderr").write_bytes(completed.stderr)
                with gzip.open(output / f"{stem}.json.gz", "wb") as stream: stream.write(completed.stdout)
                require(completed.returncode == 0, f"Benchmark failed: {stem}")
                report = json.loads(completed.stdout)
                require(report["implementation"] == implementation and report["build"]["source_sha256"] == sources[implementation], "Binary/source identity mismatch")
                validate_report(report, records)
                reports.append({"round": round_number, "report": report})
    for implementation, root in roots.items():
        require(source_sha(root) == sources[implementation] and sha(binaries[implementation]) == binary_hashes[implementation], "Source or binary changed during collection")
    require(sha(args.corpus_manifest) == frozen_manifest_sha256, "Frozen corpus manifest changed during collection")
    for record in records.values():
        model = args.corpus_manifest.resolve().parent / record["file_name"]
        require(model.stat().st_size == record["file_len"] and sha(model) == record["sha256"], "Corpus model changed during collection")
    summary = summarize(manifest, reports)
    summary["binary_sha256"] = binary_hashes
    summary["raw_artifacts"] = {path.name: sha(path) for path in sorted(output.iterdir()) if path.is_file()}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["verdict"] == "pass" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline-root", "candidate-root", "baseline-binary", "candidate-binary", "corpus-manifest", "output-directory"):
        parser.add_argument("--" + name, type=Path, required=True)
    raise SystemExit(collect(parser.parse_args()))
