"""Prepare deterministic v2 assets only after exact-source evidence verification."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib

from qualify_v2_performance import require
from track_performance import source_sha
from verify_v2_release import verify

VERSION = "2.0.0"
QUALIFICATION = "JXAI4-2.0.0-qualification.tar.gz"
API_DOCS = "JXAI4-2.0.0-api-docs.tar.gz"


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_tree(source, destination, prefix):
    source, destination = source.resolve(), destination.resolve()
    require(source.is_dir() and not destination.is_relative_to(source), "Invalid archive paths")
    files = []
    for path in sorted(source.rglob("*"), key=lambda value: value.relative_to(source).parts):
        require(not path.is_symlink(), "Release archive may not contain symlinks")
        if not path.is_dir():
            require(path.is_file(), "Release archive contains a special file")
            files.append(path)
    require(bool(files), "Empty release archive")
    with destination.open("xb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for path in files:
                    info = tarfile.TarInfo(prefix + "/" + path.relative_to(source).as_posix())
                    info.size, info.mode, info.mtime = path.stat().st_size, 0o644, 0
                    with path.open("rb") as stream:
                        archive.addfile(info, stream)


def validate_assets(directory, commit):
    require(bool(re.fullmatch(r"[0-9a-f]{40}", commit)), "Exact candidate SHA required")
    require(directory.is_dir(), "Missing assets directory")
    entries = {path.name: path for path in directory.iterdir()}
    require(all(path.is_file() and not path.is_symlink() for path in entries.values()),
            "Only regular release asset files are permitted")
    expected = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9][A-Za-z0-9_.-]*)", line)
        require(match is not None, "Invalid release checksum line")
        digest, name = match.groups()
        require(name not in expected and name != "SHA256SUMS", "Duplicate or recursive checksum")
        expected[name] = digest
    require(set(entries) == set(expected) | {"SHA256SUMS"}, "Incomplete or unexpected release assets")
    for name, digest in expected.items():
        require(digest_file(entries[name]) == digest, f"Changed release asset: {name}")
    manifest = json.loads(entries["manifest.json"].read_text())
    qualification = json.loads(entries["qualification.json"].read_text())
    require(set(expected) == {manifest["archive"], "manifest.json", "qualification.json",
                              QUALIFICATION, API_DOCS}, "Wrong release asset inventory")
    require(manifest["workspace_version"] == VERSION and manifest["commit"] == commit
            and manifest["publishing_enabled"] is False, "Wrong source SDK identity")
    require(qualification["version"] == VERSION and qualification["source_commit"] == commit
            and qualification["status"] == "evidence_verified_not_published"
            and sorted(qualification["platforms"]) == ["aarch64", "x86_64"],
            "Missing exact-candidate platform qualification")
    require(manifest["rust_source_sha256"] == qualification["source_sha256"]
            and bool(re.fullmatch(r"[0-9a-f]{64}", qualification["source_sha256"]))
            and manifest["archive_sha256"] == expected[manifest["archive"]],
            "Source archive and evidence identities differ")
    expected["SHA256SUMS"] = digest_file(entries["SHA256SUMS"])
    return expected


def prepare(root, evidence, api_docs, output):
    root, evidence, api_docs, output = (path.resolve() for path in (root, evidence, api_docs, output))
    require(not subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"],
                                        text=True).strip(), "Clean candidate checkout required")
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    require(not output.exists() and not output.is_relative_to(evidence)
            and not output.is_relative_to(api_docs), "A new independent output directory is required")
    verification = verify(evidence, commit, source_sha(root))
    for package in (root / "crates").glob("*/Cargo.toml"):
        name = tomllib.loads(package.read_text())["package"]["name"].replace("-", "_")
        require((api_docs / name / "index.html").is_file(), f"Missing generated API documentation: {name}")
    output.mkdir(parents=True)
    source_output, assets = output / "source", output / "assets"
    subprocess.run([sys.executable, str(root / "scripts/package_snapshot.py"), "--revision", commit,
                    "--output-directory", str(source_output)], cwd=root, check=True,
                   stdout=subprocess.PIPE, text=True)
    manifest = json.loads((source_output / "manifest.json").read_text())
    require(manifest["rust_source_sha256"] == verification["source_sha256"], "Source packaging changed identity")
    assets.mkdir()
    for name in (manifest["archive"], "manifest.json"):
        shutil.copyfile(source_output / name, assets / name)
    archive_tree(evidence, assets / QUALIFICATION, "qualification")
    archive_tree(api_docs, assets / API_DOCS, "api-docs")
    require(verify(evidence, commit, source_sha(root)) == verification, "Evidence changed while packaging")
    (assets / "qualification.json").write_text(json.dumps(verification, indent=2) + "\n", newline="\n")
    checksums = "".join(f"{digest_file(path)}  {path.name}\n" for path in sorted(assets.iterdir()))
    (assets / "SHA256SUMS").write_text(checksums, newline="\n")
    validate_assets(assets, commit)
    notes = (f"# Native Rust CPU Inference v{VERSION}\n\nExact source: `{commit}`.\n\n"
             "All source-bound v2 gates and the independent x86-64/ARM64 performance matrices were verified. "
             "The qualification archive retains the corpus, raw observations, limits and gate evidence. "
             "Support remains restricted to qualified checkpoint identities. "
             "The source archive includes v1-to-v2 migration guidance in docs/V2.md. "
             "All thirteen crates remain a Rust 1.85 source-workspace SDK; no model weights are bundled.\n")
    (output / "RELEASE_NOTES.md").write_text(notes, newline="\n")
    return verification


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--evidence-directory", type=Path, required=True)
    parser.add_argument("--api-docs-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.candidate_root, args.evidence_directory,
                             args.api_docs_directory, args.output_directory), indent=2))
