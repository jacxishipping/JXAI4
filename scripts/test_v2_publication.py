"""Exercise deterministic packaging and fail-closed publication without GitHub writes."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import publish_v2_release as publisher
from prepare_v2_release import archive_tree, prepare, validate_assets
from publish_v2_release import api, publish, validate_release, validate_tag, verify_uploaded


class V2PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.commit = "a" * 40

    def environment(self):
        return {"protection_rules": [{"type": "required_reviewers", "reviewers": [{"type": "User"}]}],
                "deployment_branch_policy": {"custom_branch_policies": True, "protected_branches": False}}

    def assets(self):
        directory = self.root / "assets"
        directory.mkdir()
        payloads = {"source.tar.gz": b"source", "JXAI4-2.0.0-qualification.tar.gz": b"evidence",
                    "JXAI4-2.0.0-api-docs.tar.gz": b"documentation"}
        manifest = {"workspace_version": "2.0.0", "commit": self.commit,
                    "publishing_enabled": False, "rust_source_sha256": "b" * 64,
                    "archive": "source.tar.gz",
                    "archive_sha256": hashlib.sha256(payloads["source.tar.gz"]).hexdigest()}
        qualification = {"version": "2.0.0", "source_commit": self.commit,
                         "source_sha256": "b" * 64, "platforms": ["x86_64", "aarch64"],
                         "status": "evidence_verified_not_published"}
        payloads["manifest.json"] = json.dumps(manifest).encode()
        payloads["qualification.json"] = json.dumps(qualification).encode()
        for name, data in payloads.items():
            (directory / name).write_bytes(data)
        checksums = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                            for name, data in sorted(payloads.items()))
        (directory / "SHA256SUMS").write_text(checksums)
        return directory

    def test_accepts_complete_exact_source_assets(self):
        self.assertEqual(len(validate_assets(self.assets(), self.commit)), 6)

    def test_rejects_changed_missing_extra_or_escaping_assets(self):
        for alteration in ("changed", "missing", "extra", "escape", "duplicate"):
            with self.subTest(alteration=alteration), tempfile.TemporaryDirectory() as temporary:
                previous, self.root = self.root, Path(temporary)
                directory = self.assets()
                self.root = previous
                if alteration == "changed":
                    (directory / "source.tar.gz").write_bytes(b"changed")
                elif alteration == "missing":
                    (directory / "source.tar.gz").unlink()
                elif alteration == "extra":
                    (directory / "extra").write_bytes(b"unexpected")
                else:
                    path = directory / "SHA256SUMS"
                    line = path.read_text().splitlines()[0]
                    if alteration == "escape":
                        line = "c" * 64 + "  ../outside"
                    path.write_text(path.read_text() + line + "\n")
                with self.assertRaises((ValueError, FileNotFoundError)):
                    validate_assets(directory, self.commit)

    def test_rejects_different_commit_even_with_valid_checksums(self):
        with self.assertRaises(ValueError):
            validate_assets(self.assets(), "c" * 40)

    def test_archives_are_reproducible_and_preserve_nested_files(self):
        source = self.root / "tree"
        (source / "nested").mkdir(parents=True)
        (source / "nested/data.json").write_bytes(b"evidence")
        first, second = self.root / "first.tar.gz", self.root / "second.tar.gz"
        archive_tree(source, first, "qualification")
        (source / "nested/data.json").touch()
        archive_tree(source, second, "qualification")
        self.assertEqual(first.read_bytes(), second.read_bytes())
        with tarfile.open(first) as archive:
            self.assertEqual(archive.getnames(), ["qualification/nested/data.json"])
            self.assertEqual(archive.extractfile(archive.getmembers()[0]).read(), b"evidence")

    def test_rejects_wrong_or_lightweight_tag(self):
        reference = {"object": {"type": "tag", "sha": "d" * 40}}
        tag = {"sha": "d" * 40, "object": {"type": "commit", "sha": self.commit}}
        validate_tag(reference, tag, self.commit)
        with self.assertRaises(ValueError):
            validate_tag(reference, tag, "e" * 40)
        with self.assertRaises(ValueError):
            validate_tag({"object": {"type": "commit", "sha": self.commit}}, tag, self.commit)

    def test_release_identity_and_published_state_are_required(self):
        release = {"tag_name": "v2.0.0", "target_commitish": self.commit,
                   "prerelease": False, "draft": True, "published_at": None}
        validate_release(release, self.commit)
        with self.assertRaises(ValueError):
            validate_release(release, self.commit, published=True)
        with self.assertRaises(ValueError):
            validate_release(release, "e" * 40)
        release.update(draft=False, published_at="2026-12-05T00:00:00Z")
        validate_release(release, self.commit, published=True)

    def test_public_download_is_unauthenticated_and_byte_verified(self):
        assets = self.assets()
        expected = validate_assets(assets, self.commit)
        url = "https://github.com/owner/repository/releases/download/v2.0.0/source.tar.gz"
        release = {"assets": [{"name": "source.tar.gz", "id": 1, "state": "uploaded",
                               "size": 6, "browser_download_url": url}]}
        with patch("publish_v2_release.urlopen", return_value=io.BytesIO(b"source")) as download:
            with patch("publish_v2_release.subprocess.run") as authenticated:
                records = verify_uploaded("owner/repository", release, assets, expected,
                                           allow_missing=True, public=True)
                authenticated.assert_not_called()
        self.assertEqual(download.call_args.args[0], url)
        self.assertEqual(records[0]["sha256"], expected["source.tar.gz"])
        with patch("publish_v2_release.urlopen", return_value=io.BytesIO(b"broken")):
            with self.assertRaises(ValueError):
                verify_uploaded("owner/repository", release, assets, expected,
                                allow_missing=True, public=True)

    def test_public_download_rejects_unexpected_destination_before_network(self):
        assets = self.assets()
        expected = validate_assets(assets, self.commit)
        release = {"assets": [{"name": "source.tar.gz", "id": 1, "state": "uploaded",
                               "size": 6, "browser_download_url": "https://example.invalid/payload"}]}
        with patch("publish_v2_release.urlopen") as download:
            with self.assertRaises(ValueError):
                verify_uploaded("owner/repository", release, assets, expected,
                                allow_missing=True, public=True)
            download.assert_not_called()

    def test_github_failures_are_not_treated_as_missing_releases(self):
        for error in ("Forbidden (HTTP 403)", "Connection failure"):
            with self.subTest(error=error), patch("publish_v2_release.subprocess.run") as execute:
                execute.return_value.returncode = 1
                execute.return_value.stderr = error
                with self.assertRaises(RuntimeError):
                    api("owner/repository", "releases/tags/v2.0.0", optional=True)

    def test_repository_metadata_endpoint_has_no_trailing_slash(self):
        with patch("publish_v2_release.subprocess.run") as execute:
            execute.return_value.returncode = 0
            execute.return_value.stdout = '{"private": false}'
            api("owner/repository", "")
            self.assertEqual(execute.call_args.args[0][-1], "repos/owner/repository")

    def test_publication_requires_reviewers_and_branch_restrictions(self):
        publisher.validate_environment(self.environment())
        for environment in ({}, {"protection_rules": [], "deployment_branch_policy": {}},
                            dict(self.environment(), deployment_branch_policy=None)):
            with self.subTest(environment=environment), self.assertRaises(ValueError):
                publisher.validate_environment(environment)

    def test_conflicting_tag_never_reaches_upload_or_publication(self):
        self.assets()
        reference = {"object": {"type": "tag", "sha": "d" * 40}}
        tag = {"sha": "d" * 40, "object": {"type": "commit", "sha": "e" * 40}}
        with patch("publish_v2_release.subprocess.check_output", side_effect=["", self.commit]):
            with patch("publish_v2_release.source_sha", return_value="b" * 64):
                with patch("publish_v2_release.api", side_effect=[{"private": False}, self.environment(), reference, tag]) as remote:
                    with self.assertRaises(ValueError):
                        publish(self.root, self.root, "owner/repository")
                    self.assertTrue(all(len(call.args) == 2 for call in remote.call_args_list))

    def test_missing_gates_cannot_produce_prepared_assets(self):
        evidence, output = self.root / "evidence", self.root / "prepared"
        evidence.mkdir()
        (evidence / "gates.json").write_text(json.dumps(
            {"schema_version": 1, "workspace_version": "2.0.0", "gates": {}}))
        with patch("prepare_v2_release.subprocess.check_output", side_effect=["", self.commit]):
            with patch("prepare_v2_release.source_sha", return_value="b" * 64):
                with self.assertRaises(ValueError):
                    prepare(self.root, evidence, self.root / "api", output)
        self.assertFalse(output.exists())

    def test_publication_verifies_before_promotion_and_after_publication(self):
        self.assets()
        (self.root / "RELEASE_NOTES.md").write_text("Synthetic publication-policy test only")
        reference = {"object": {"type": "tag", "sha": "d" * 40}}
        tag = {"sha": "d" * 40, "object": {"type": "commit", "sha": self.commit}}
        draft = {"tag_name": "v2.0.0", "target_commitish": self.commit, "prerelease": False,
                 "draft": True, "published_at": None, "id": 1, "assets": []}
        published = dict(draft, draft=False, published_at="2026-12-05T00:00:00Z",
                         html_url="https://github.com/owner/repository/releases/tag/v2.0.0")
        responses = [{"private": False}, self.environment(), None, tag, reference, None, draft, draft, published, published]
        with patch("publish_v2_release.subprocess.check_output", side_effect=["", self.commit]):
            with patch("publish_v2_release.source_sha", return_value="b" * 64):
                with patch("publish_v2_release.api", side_effect=responses) as remote:
                    with patch("publish_v2_release.subprocess.run") as upload:
                        with patch("publish_v2_release.verify_uploaded", return_value=[]) as verify_remote:
                            record = publish(self.root, self.root, "owner/repository")
        self.assertTrue(record["public_downloads_verified"])
        self.assertEqual(verify_remote.call_count, 3)
        self.assertTrue(verify_remote.call_args.kwargs["public"])
        self.assertNotIn("--clobber", upload.call_args.args[0])
        self.assertEqual(remote.call_args_list[-2].args[2], {"draft": False, "make_latest": "true"})

    def test_failed_prepublication_download_prevents_promotion(self):
        self.assets()
        reference = {"object": {"type": "tag", "sha": "d" * 40}}
        tag = {"sha": "d" * 40, "object": {"type": "commit", "sha": self.commit}}
        draft = {"tag_name": "v2.0.0", "target_commitish": self.commit, "prerelease": False,
                 "draft": True, "published_at": None, "id": 1, "assets": []}
        with patch("publish_v2_release.subprocess.check_output", side_effect=["", self.commit]):
            with patch("publish_v2_release.source_sha", return_value="b" * 64):
                with patch("publish_v2_release.api", side_effect=[{"private": False}, self.environment(), reference, tag, draft, draft]) as remote:
                    with patch("publish_v2_release.subprocess.run"):
                        with patch("publish_v2_release.verify_uploaded", side_effect=[[], ValueError("changed bytes")]):
                            with self.assertRaises(ValueError):
                                publish(self.root, self.root, "owner/repository")
                    self.assertTrue(all(len(call.args) == 2 for call in remote.call_args_list))


if __name__ == "__main__":
    unittest.main()
