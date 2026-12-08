"""Produce reviewable Rust source API snapshots using pinned Rustdoc tooling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from track_performance import source_sha

ROOT = Path(__file__).resolve().parents[1]
TOOLCHAIN = "nightly-2025-03-01"
RENDERER = "0.44.2"
TARGETS = ("x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu")
IDENTITY_FIELDS = ("sha256", "file_len", "architecture", "tokenizer_profile",
                   # A declared sidecar is part of identity: swapping it changes
                   # which tokenizer bytes a profile would read, so a changed or
                   # newly added sidecar must fail the gate, not pass silently.
                   "tokenizer_sidecar",
                   "matrix_formats", "activation_dtype", "normalization_dtype",
                   "dimensions", "bos_token", "eos_token", "attention_policy",
                   # smoke_first_id is gated because a tokenizer mode change
                   # alters it without touching any other identity field: the
                   # first decoded id is the cheapest observable proof that the
                   # prompt was tokenized the same way. The prompt itself is
                   # gated too, since the id is only meaningful for that input.
                   "smoke_prompt", "smoke_first_id",
                   "policy_authority")


def checkpoint_identities(catalogue):
    names = [checkpoint["id"] for checkpoint in catalogue["checkpoints"]]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate checkpoint ID")
    result = {}
    for checkpoint in catalogue["checkpoints"]:
        name = checkpoint["id"]
        result[name] = {key: checkpoint[key] for key in IDENTITY_FIELDS}
    return result


def compare_identities(old, new):
    changed = sorted(key for key, value in old.items() if new.get(key) != value)
    if not old or changed:
        raise ValueError(f"Immutable checkpoint identity changed/removed: {changed}")


def run(command, env, log=None):
    result = subprocess.run(command, cwd=ROOT, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if log is not None:
        log.write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"{command!r} failed:\n{result.stderr[-6000:]}")
    return result.stdout


def compare(expected, actual):
    """Fail on additions/removals as well as changed signatures."""
    def files(root):
        return {str(path.relative_to(root)): path.read_bytes()
                for path in root.rglob("*.txt")}
    old, new = files(expected), files(actual)
    changed = sorted(key for key in old.keys() | new.keys()
                     if old.get(key) != new.get(key))
    if not old or changed:
        raise ValueError(f"Public API review required: {changed or ['empty baseline']}")


def compare_report(expected, actual):
    """Fail when the recorded provenance no longer matches what was produced.

    Signature comparison alone is not enough, and the gap was demonstrated rather
    than assumed: with `rust_source_sha256` replaced by all zeros, `--check`
    previously exited 0, because only `*.txt` files were compared and `report.json`
    was written and then ignored. A stale or hand-edited fingerprint would
    therefore survive review silently, defeating the point of recording one.

    `report.json` is byte-reproducible for unchanged sources, so this is a strict
    comparison rather than a subset check.
    """
    former_path, current_path = expected / "report.json", actual / "report.json"
    missing = [str(path.name) for path in (former_path, current_path)
               if not path.is_file()]
    if missing:
        # A baseline without a report is not a compatible baseline: it records no
        # provenance at all, so it must be rejected as a review failure rather
        # than surfacing as a missing-file error.
        raise ValueError(
            "API report provenance missing: report.json absent. "
            "Regenerate the baseline deliberately and record the reason in docs/API_REVIEW.md."
        )
    old = former_path.read_bytes()
    new = current_path.read_bytes()
    if old == new:
        return
    # Report the specific provenance fields that drifted, because "report.json
    # differs" is not actionable on its own.
    former, current = json.loads(old), json.loads(new)
    fields = ["rust_source_sha256", "toolchain", "renderer", "compiler", "omitted",
              "schema_version", "scope"]
    changed = sorted(field for field in fields
                     if former.get(field) != current.get(field))
    records_changed = former.get("records") != current.get("records")
    if records_changed:
        changed.append("records")
    raise ValueError(
        "API report provenance changed: "
        f"{changed or ['report.json differs outside known fields']}. "
        "Regenerate the baseline deliberately and record the reason in docs/API_REVIEW.md."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renderer", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    source_before = source_sha(ROOT)
    env = dict(os.environ, RUSTUP_TOOLCHAIN=TOOLCHAIN,
               CARGO_INCREMENTAL="0", CARGO_PROFILE_DEV_DEBUG="0")
    for name in ("RUSTFLAGS", "RUSTDOCFLAGS", "CARGO_ENCODED_RUSTFLAGS",
                 "CARGO_ENCODED_RUSTDOCFLAGS"):
        if env.get(name):
            raise ValueError(f"Unset {name} before producing the API baseline")
    renderer = str(args.renderer.resolve())
    version = run([renderer, "public-api", "--version"], env).strip()
    if version != f"cargo-public-api {RENDERER}":
        raise ValueError(f"Wrong renderer: {version}")
    compiler = run(["rustc", "--version", "--verbose"], env)
    metadata = json.loads(run(["cargo", "metadata", "--no-deps", "--locked",
                               "--format-version", "1"], env))
    packages = sorted((p for p in metadata["packages"]
                       if p["id"] in metadata["workspace_members"]),
                      key=lambda p: p["name"])
    out = args.output_directory.resolve()
    out.mkdir(parents=True, exist_ok=False)
    build = Path(env.get("CARGO_TARGET_DIR", ROOT / "target/api-snapshot-build")).resolve()
    env["CARGO_TARGET_DIR"] = str(build)
    records = []
    for target in TARGETS:
        (out / target).mkdir()
        for package in packages:
            libraries = [t for t in package["targets"] if "lib" in t["kind"]]
            if len(libraries) != 1:
                raise ValueError(f"Expected one public library: {package['name']}")
            name = package["name"]
            command = ["cargo", "rustdoc", "--locked", "--lib", "--package", name,
                       "--target", target, "--", "-Z", "unstable-options",
                       "--output-format", "json"]
            run(command, env, out / target / f"{name}.build.log")
            raw = build / target / "doc" / f"{libraries[0]['name']}.json"
            text = run([renderer, "public-api", "--rustdoc-json", str(raw),
                        "--omit", "blanket-impls", "--color", "never"], env)
            if not text.startswith("pub mod "):
                raise ValueError(f"Missing public crate root: {name}")
            snapshot = out / target / f"{name}.txt"
            snapshot.write_text(text)
            records.append({"package": name, "version": package["version"],
                            "target": target, "command": command,
                            "rustdoc_json_sha256": hashlib.sha256(raw.read_bytes()).hexdigest(),
                            "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest()})
            print(f"{target}: {name}", flush=True)
    identities = checkpoint_identities(json.loads((ROOT / "docs/compatibility.json").read_text()))
    compare_identities(json.loads((ROOT / "docs/api/checkpoint-identities.json").read_text()), identities)
    (out / "checkpoint-identities.json").write_text(json.dumps(identities, indent=2, sort_keys=True) + "\n")
    if source_sha(ROOT) != source_before:
        raise ValueError("Rust sources changed during API generation")
    report = {"schema_version": 1, "toolchain": TOOLCHAIN, "compiler": compiler,
              "renderer": version, "omitted": ["blanket-impls"],
              "rust_source_sha256": source_before,
              "records": records,
              "scope": "Default-feature public Rust source API; auto traits and derived impls retained. Semantic contracts require separate review."}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.check:
        compare(args.check, out)
        compare_report(args.check, out)
        compare_identities(json.loads((args.check / "checkpoint-identities.json").read_text()),
                           identities)


if __name__ == "__main__":
    main()
