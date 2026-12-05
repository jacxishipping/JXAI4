"""Publish verified v2 assets without replacing tags, releases, or uploaded bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

from prepare_v2_release import validate_assets
from qualify_v2_performance import require
from track_performance import source_sha

TAG = "v2.0.0"


def validate_tag(reference, tag, commit):
    require(reference["object"]["type"] == "tag" and reference["object"]["sha"] == tag["sha"]
            and tag["object"]["type"] == "commit" and tag["object"]["sha"] == commit,
            "Existing v2 tag is not an annotated tag for this candidate; it will not be replaced")


def validate_release(release, commit, published=False):
    require(release["tag_name"] == TAG and release["target_commitish"] == commit
            and not release["prerelease"], "Release identity differs from the qualified candidate")
    if published:
        require(not release["draft"] and bool(release["published_at"]), "Release is not publicly published")


def validate_environment(environment):
    require(any(rule.get("type") == "required_reviewers" and rule.get("reviewers")
                for rule in environment.get("protection_rules", [])),
            "Configure required reviewers on the v2-release environment before publication")
    policy = environment.get("deployment_branch_policy") or {}
    require(policy.get("protected_branches") or policy.get("custom_branch_policies"),
            "Configure release-branch restrictions on the v2-release environment")


def api(repository, path, body=None, optional=False):
    endpoint = f"repos/{repository}" + ("/" + path if path else "")
    command = ["gh", "api", "-H", "X-GitHub-Api-Version: 2022-11-28", endpoint]
    if body is not None:
        command += ["--method", "PATCH" if path.startswith("releases/") else "POST", "--input", "-"]
    result = subprocess.run(command, input=json.dumps(body) if body is not None else None,
                            capture_output=True, text=True)
    if result.returncode:
        if optional and "(HTTP 404)" in result.stderr:
            return None
        raise RuntimeError(f"GitHub operation failed for {path}: {result.stderr.strip()}")
    return json.loads(result.stdout)


def verify_uploaded(repository, release, assets, expected, allow_missing=False, public=False):
    uploaded = release["assets"]
    names = [asset["name"] for asset in uploaded]
    require(len(names) == len(set(names)) and set(names) <= set(expected), "Unexpected uploaded assets")
    if not allow_missing:
        require(set(names) == set(expected), "Missing uploaded release assets")
    records = []
    for asset in uploaded:
        name = asset["name"]
        require(asset["state"] == "uploaded" and asset["size"] == (assets / name).stat().st_size,
                f"Incomplete or changed uploaded asset: {name}")
        with tempfile.TemporaryFile() as stream:
            if public:
                url = f"https://github.com/{repository}/releases/download/{TAG}/{name}"
                require(asset["browser_download_url"] == url, "Unexpected public download destination")
                with urlopen(url, timeout=120) as response:
                    shutil.copyfileobj(response, stream)
            else:
                subprocess.run(["gh", "api", "-H", "Accept: application/octet-stream",
                                f"repos/{repository}/releases/assets/{asset['id']}"], stdout=stream, check=True)
            require(stream.tell() == asset["size"], f"Downloaded size differs: {name}")
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        require(digest == expected[name], f"Downloaded asset bytes differ: {name}")
        if asset.get("digest"):
            require(asset["digest"] == "sha256:" + digest, f"GitHub asset digest differs: {name}")
        records.append({"name": name, "bytes": asset["size"], "sha256": digest,
                        "url": asset["browser_download_url"]})
    return records


def publish(root, prepared, repository):
    require(bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_.-]+", repository)),
            "Invalid publication repository")
    require(not subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"],
                                        text=True).strip(), "Clean candidate checkout required")
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    assets = prepared / "assets"
    expected = validate_assets(assets, commit)
    qualification = json.loads((assets / "qualification.json").read_text())
    require(qualification["source_sha256"] == source_sha(root), "Candidate source fingerprint changed")
    require(api(repository, "")["private"] is False, "Public source publication requires a public repository")
    validate_environment(api(repository, "environments/v2-release"))
    reference = api(repository, "git/ref/tags/" + TAG, optional=True)
    if reference is None:
        tag = api(repository, "git/tags", {"tag": TAG, "message": "Qualified native source SDK " + TAG,
                                           "object": commit, "type": "commit"})
        reference = api(repository, "git/refs", {"ref": "refs/tags/" + TAG, "sha": tag["sha"]})
    else:
        require(reference["object"]["type"] == "tag", "Existing tag will not be replaced")
        tag = api(repository, "git/tags/" + reference["object"]["sha"])
    validate_tag(reference, tag, commit)
    release = api(repository, "releases/tags/" + TAG, optional=True)
    if release is None:
        release = api(repository, "releases", {"tag_name": TAG, "target_commitish": commit,
                                               "name": "Native Rust CPU Inference " + TAG,
                                               "body": (prepared / "RELEASE_NOTES.md").read_text(),
                                               "draft": True, "prerelease": False})
    validate_release(release, commit)
    verify_uploaded(repository, release, assets, expected, allow_missing=release["draft"])
    if release["draft"]:
        existing = {asset["name"] for asset in release["assets"]}
        missing = [str(assets / name) for name in sorted(expected.keys() - existing)]
        if missing:
            subprocess.run(["gh", "release", "upload", TAG, *missing, "--repo", repository], check=True)
        release = api(repository, f"releases/{release['id']}")
        validate_release(release, commit)
        verify_uploaded(repository, release, assets, expected)
        release = api(repository, f"releases/{release['id']}", {"draft": False, "make_latest": "true"})
    release = api(repository, f"releases/{release['id']}")
    validate_release(release, commit, published=True)
    records = verify_uploaded(repository, release, assets, expected, public=True)
    return {"schema_version": 1, "version": "2.0.0", "source_commit": commit,
            "source_sha256": qualification["source_sha256"], "repository": repository,
            "tag": TAG, "release_url": release["html_url"], "published_at": release["published_at"],
            "all_asset_bytes_verified": True, "public_downloads_verified": True, "assets": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--prepared-directory", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    args = parser.parse_args()
    record = publish(args.candidate_root.resolve(), args.prepared_directory.resolve(), args.repository)
    (args.prepared_directory / "publication-verification.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
