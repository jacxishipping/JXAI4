"""Verify exact-source v3 evidence; never tag or publish based on missing gates.

V3 inherits the V2 ledger schema and extends it. This verifier differs from
`verify_v2_release.py` only where V3.md requires it, and each difference is
deliberate rather than a copied constant:

  * The workspace version is checked for shape, not pinned to a literal. V3.md
    leaves 2.x vs 3.0.0 to the reviewed API diff at release time, so a verifier
    that hard-codes "2.0.0" would reject a correct 3.0.0 release or, worse,
    invite someone to edit the number to make the gate pass.
  * The gate inventory is a superset check. V3.md:310 says "at least" these
    gates; V2 required exact equality. Exact equality would reject a release that
    added gates, which is the safe direction to be wrong in for coverage but the
    wrong direction for a ledger that is expected to grow.
  * `not_run` is a first-class status with a mandatory reason. V2 had no such
    path, so an unavailable platform could only be represented by a missing gate
    or a lie. A `not_run` gate is still never `pass`: it is reported separately
    and it prevents the "passing ledger" claim.
  * Raw performance reports are matched by a version-agnostic pattern, and the
    recomputed source tuple is read from the "v3" key.

The verifier proves evidence matches a candidate commit. It never creates a tag,
never publishes, and never treats absence as success.
"""
import argparse
import gzip
import json
from pathlib import Path
import re
import subprocess

from qualify_v2_performance import require, sha, summarize
from track_performance import source_sha

# V3.md:311-317. A ledger may add gates; it may not omit these.
REQUIRED_GATES = {
    "native_x86_64", "native_aarch64", "memory_safety", "parser_fuzz",
    "tokenizer_fuzz", "quant_decode_fuzz", "dependency_audit", "unsafe_audit",
    "api_review", "checkpoint_qualification", "moe_qualification", "quality",
    "source_reproduction", "llama_cpp_comparison", "thread_scaling",
    "batched_latency",
}

# A V3 workspace version is a 2.x or 3.x release. The choice between them is the
# reviewed API diff's decision, not this verifier's, so both are accepted and the
# value is carried through to the result rather than discarded.
VERSION_PATTERN = re.compile(r"^(2|3)\.\d+\.\d+$")


def contained(root, name):
    require(isinstance(name, str) and name and not Path(name).is_absolute(), "Invalid evidence path")
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()), "Evidence escapes its directory")
    return path


def verify_gate(name, record, root, commit, fingerprint):
    """Validate one gate record and return its status.

    A `pass` gate must name the exact candidate source and point at unchanged
    evidence. A `not_run` gate must give a reason; it is returned so the caller
    can report it, but it never satisfies the passing-ledger requirement.
    """
    status = record.get("status")
    if status == "pass":
        require(record.get("source_commit") == commit and record.get("source_sha256") == fingerprint,
                f"Unqualified or stale gate: {name}")
        require(sha(contained(root, record["artifact"])) == record["artifact_sha256"],
                f"Changed evidence: {name}")
        return "pass"
    if status == "not_run":
        # The reason is the whole point of the status. Without it, `not_run`
        # would be indistinguishable from a forgotten gate.
        reason = record.get("reason")
        require(isinstance(reason, str) and reason.strip(), f"not_run gate has no reason: {name}")
        return "not_run"
    raise ValueError(f"Gate is neither pass nor not_run: {name} ({status!r})")


def verify(root, commit, fingerprint):
    ledger = json.loads((root / "gates.json").read_text())
    require(ledger["schema_version"] == 1, "Wrong release ledger schema")
    version = ledger["workspace_version"]
    require(isinstance(version, str) and VERSION_PATTERN.match(version),
            f"Release ledger does not carry a releasable workspace version: {version!r}")
    present = set(ledger["gates"])
    missing = REQUIRED_GATES - present
    require(not missing, f"Release ledger is missing required gates: {sorted(missing)}")

    statuses = {name: verify_gate(name, record, root, commit, fingerprint)
                for name, record in ledger["gates"].items()}
    not_run = sorted(name for name, status in statuses.items() if status == "not_run")

    corpus = json.loads((root / "corpus-manifest.json").read_text())
    platforms = []
    for architecture in ("x86_64", "aarch64"):
        directory = root / f"performance-{architecture}"
        # Gate status is decided before evidence is recomputed, not after. A
        # platform whose gate is legitimately not_run has no performance bundle,
        # so reading one first would raise FileNotFoundError and turn an honest
        # not_run into a crash - the opposite of what the status is for.
        if statuses.get(f"native_{architecture}") == "not_run":
            require(not directory.exists(),
                    f"not_run platform still has performance evidence: {architecture}")
            not_run.append(f"performance_{architecture}")
            continue
        summary = json.loads((directory / "summary.json").read_text())
        reports = []
        for name, expected_hash in summary["raw_artifacts"].items():
            path = contained(directory, name)
            require(sha(path) == expected_hash, "Changed raw performance evidence")
            # Version-agnostic: V3 reports must not be rejected for saying so.
            match = re.search(r"-(v1|v2|v3)-([0-3])\.json\.gz$", name)
            if match:
                with gzip.open(path, "rt") as stream:
                    report = json.load(stream)
                require(report["implementation"] == match[1], "Report name and implementation differ")
                reports.append({"round": int(match[2]), "report": report})
        recomputed = summarize(corpus, reports)
        serialized = json.loads(json.dumps(recomputed))
        require(all(summary.get(key) == value for key, value in serialized.items()),
                "Summary differs from raw observations")
        require(recomputed["verdict"] == "pass" and recomputed["architecture"] == architecture,
                "Native performance not qualified")
        require(recomputed["sources"]["v3"] == (commit, fingerprint),
                "Performance is not from this candidate")
        platforms.append(architecture)

    # A ledger with unrun gates has not passed. V3.md:320-321 forbids turning an
    # unavailable platform into a pass by omission, so the status states the gap
    # rather than rounding it away.
    status = "evidence_verified_not_published" if not not_run else "verified_with_unrun_gates"
    return {"schema_version": 1, "version": version, "source_commit": commit,
            "source_sha256": fingerprint, "platforms": platforms,
            "not_run_gates": not_run, "status": status}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--evidence-directory", type=Path, required=True)
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "-C", str(args.candidate_root), "rev-parse", "HEAD"], text=True).strip()
    require(not subprocess.check_output(["git", "-C", str(args.candidate_root), "status", "--porcelain"], text=True).strip(), "Clean candidate checkout required")
    print(json.dumps(verify(args.evidence_directory.resolve(), commit, source_sha(args.candidate_root.resolve())), indent=2))
