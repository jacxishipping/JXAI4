"""Verify exact-source v2 evidence; never tag or publish based on missing gates."""
import argparse
import gzip
import json
from pathlib import Path
import re
import subprocess

from qualify_v2_performance import require, sha, summarize
from track_performance import source_sha

GATES = {"native_x86_64", "native_aarch64", "memory_safety", "parser_fuzz",
         "dependency_audit", "api_review", "checkpoint_qualification", "quality",
         "source_reproduction", "llama_cpp_comparison", "thread_scaling"}


def contained(root, name):
    require(isinstance(name, str) and name and not Path(name).is_absolute(), "Invalid evidence path")
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()), "Evidence escapes its directory")
    return path


def verify(root, commit, fingerprint):
    ledger = json.loads((root / "gates.json").read_text())
    require(ledger["schema_version"] == 1 and ledger["workspace_version"] == "2.0.0", "Wrong release ledger")
    require(set(ledger["gates"]) == GATES, "Incomplete or unexpected release gate inventory")
    for name, record in ledger["gates"].items():
        require(record["status"] == "pass" and record["source_commit"] == commit
                and record["source_sha256"] == fingerprint, f"Unqualified or stale gate: {name}")
        require(sha(contained(root, record["artifact"])) == record["artifact_sha256"], f"Changed evidence: {name}")
    corpus = json.loads((root / "corpus-manifest.json").read_text())
    platforms = []
    for architecture in ("x86_64", "aarch64"):
        directory = root / f"performance-{architecture}"
        summary = json.loads((directory / "summary.json").read_text())
        reports = []
        for name, expected_hash in summary["raw_artifacts"].items():
            path = contained(directory, name)
            require(sha(path) == expected_hash, "Changed raw performance evidence")
            match = re.search(r"-(v1|v2)-([0-3])\.json\.gz$", name)
            if match:
                with gzip.open(path, "rt") as stream:
                    report = json.load(stream)
                require(report["implementation"] == match[1], "Report name and implementation differ")
                reports.append({"round": int(match[2]), "report": report})
        recomputed = summarize(corpus, reports)
        serialized = json.loads(json.dumps(recomputed))
        require(all(summary.get(key) == value for key, value in serialized.items()), "Summary differs from raw observations")
        require(recomputed["verdict"] == "pass" and recomputed["architecture"] == architecture, "Native performance not qualified")
        require(recomputed["sources"]["v2"] == (commit, fingerprint), "Performance is not from this candidate")
        platforms.append(architecture)
    return {"schema_version": 1, "version": "2.0.0", "source_commit": commit,
            "source_sha256": fingerprint, "platforms": platforms,
            "status": "evidence_verified_not_published"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--evidence-directory", type=Path, required=True)
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "-C", str(args.candidate_root), "rev-parse", "HEAD"], text=True).strip()
    require(not subprocess.check_output(["git", "-C", str(args.candidate_root), "status", "--porcelain"], text=True).strip(), "Clean candidate checkout required")
    print(json.dumps(verify(args.evidence_directory.resolve(), commit, source_sha(args.candidate_root.resolve())), indent=2))
