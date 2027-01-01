import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import release_manifest as rm


class ReleaseManifestTest(unittest.TestCase):
    tag = "v0.1.0-preview.6"
    commit = "a" * 40
    fingerprint = "b" * 40

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.asset = self.root / rm.release_name(self.tag)
        self.asset.write_bytes(b"archive fixture")
        self.manifest = self.root / "release.json"
        self.signature = self.root / "release.json.asc"
        self.signature.write_bytes(b"detached signature fixture (not a real signature)")
        self.gpg = self.root / "trusted-gpg.exe"
        self.gpg.touch()  # Mocked process; no actual executable or key needed.
        self.record = {"schema": rm.SCHEMA, "repository": rm.REPOSITORY, "tag": self.tag,
                       "source_commit": self.commit, "asset": rm.asset_record(self.asset, self.tag),
                       "build": "Windows fixture; CMake flags recorded"}
        rm.write_manifest(self.manifest, self.record)

    def verify(self, **overrides):
        args = dict(manifest=self.manifest, signature=self.signature, asset=self.asset,
                    tag=self.tag, commit=self.commit, fingerprint=self.fingerprint, gpg=self.gpg)
        rm.verify_release(**(args | overrides))

    def test_gpg_invocation_pins_signer_and_checks_original_bytes(self):
        signed = self.signature.read_bytes()

        def check_signature(args, **opts):
            snapshot = Path(args[-2])
            self.assertEqual(snapshot.parent, Path(opts["cwd"]))
            self.assertNotEqual(snapshot, self.signature.resolve())
            self.assertEqual(snapshot.read_bytes(), signed)

        with patch.object(rm.subprocess, "run", side_effect=check_signature) as run:
            self.verify()
            args = run.call_args.args[0]
            opts = run.call_args.kwargs
            self.assertEqual(args[0], str(self.gpg.resolve()))
            self.assertIn("--no-options", args)
            self.assertIn("--no-auto-key-retrieve", args)
            self.assertIn("--no-auto-key-import", args)
            self.assertEqual(args[args.index("--assert-signer") + 1], self.fingerprint.upper())
            self.assertEqual(args[-3], "--verify")
            self.assertEqual(args[-1], "-")
            self.assertTrue(opts["check"])
            self.assertEqual(opts["input"], self.manifest.read_bytes())
            self.assertNotEqual(Path(opts["cwd"]), self.root)
            self.assertFalse(Path(args[-2]).exists())

    def test_signature_snapshot_survives_source_replacement(self):
        signed = self.signature.read_bytes()

        def replace_signature(args, **kwargs):
            self.signature.write_bytes(b"Different signature fixture")
            self.assertEqual(Path(args[-2]).read_bytes(), signed)

        with patch.object(rm.subprocess, "run", side_effect=replace_signature):
            self.verify()

    def test_reject_wrong_archive_size_before_hashing(self):
        with self.asset.open("ab") as stream:
            stream.write(b"additional bytes")
        with patch.object(rm.subprocess, "run"), patch.object(rm.hashlib, "sha256") as hash_asset:
            with self.assertRaisesRegex(ValueError, "byte count"):
                self.verify()
            hash_asset.assert_not_called()

    def test_reject_wrong_archive_name_before_hashing(self):
        clone = self.root / "other.zip"
        clone.write_bytes(self.asset.read_bytes())
        with patch.object(rm.subprocess, "run"), patch.object(rm.hashlib, "sha256") as hash_asset:
            with self.assertRaisesRegex(ValueError, "Expected the release file"):
                self.verify(asset=clone)
            hash_asset.assert_not_called()
            self.manifest.write_text(json.dumps(self.record | {"asset": self.record["asset"] | {"name": clone.name}}),
                                     encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid archive record"):
                self.verify()
            hash_asset.assert_not_called()

    def test_archive_growth_after_size_check_is_bounded(self):
        # A benign append after the initial checks must not expand the
        # amount of the downloaded file that we hash.
        def append_after_open():
            with self.asset.open("ab") as stream:
                stream.write(b"Appended data")
            return digest

        with patch.object(rm.subprocess, "run"), patch.object(rm.hashlib, "sha256") as factory:
            digest = factory.return_value
            factory.side_effect = append_after_open
            with self.assertRaisesRegex(ValueError, "byte count"):
                self.verify()
            factory.assert_called_once()
            digest.update.assert_not_called()

    def test_reject_tampered_archive_after_signature_verification(self):
        self.asset.write_bytes(b"Archive fixture")  # Same size, different bytes.
        with patch.object(rm.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                self.verify()
            run.assert_called_once()

    def test_reject_signature_failure_without_digest_fallback(self):
        with patch.object(rm.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["gpg"])):
            with patch.object(rm, "asset_record") as hash_asset:
                with self.assertRaises(subprocess.CalledProcessError):
                    self.verify()
                hash_asset.assert_not_called()

    def test_missing_or_empty_signature(self):
        self.signature.unlink()
        with patch.object(rm.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "Missing"):
                self.verify()
            self.signature.touch()
            with self.assertRaisesRegex(ValueError, "Missing"):
                self.verify()
            run.assert_not_called()

    def test_signature_bounds_and_regular_file_checks(self):
        with patch.object(rm.subprocess, "run") as run:
            self.signature.write_bytes(b"x" * (rm.SIGNATURE_LIMIT + 1))
            with self.assertRaisesRegex(ValueError, "oversized"):
                self.verify()
            with self.assertRaisesRegex(ValueError, "Missing"):
                self.verify(signature=self.root)
            with self.assertRaisesRegex(ValueError, "file type"):
                self.verify(manifest=self.root)
            run.assert_not_called()

    def test_bad_fingerprint_is_not_file_or_short_id(self):
        with patch.object(rm.subprocess, "run") as run:
            for fp in ("12345678", "trusted-key.txt", "x" * 40, ""):
                with self.subTest(fp=fp), self.assertRaises(ValueError):
                    self.verify(fingerprint=fp)
            run.assert_not_called()

    def test_gpg_must_be_explicit_trusted_absolute_path(self):
        with patch.object(rm.subprocess, "run") as run:
            for path in (Path("gpg.exe"), self.root / "missing-gpg.exe"):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "absolute path"):
                    self.verify(gpg=path)
            run.assert_not_called()

    def test_bad_release_identity(self):
        with patch.object(rm.subprocess, "run"):
            for field in ("schema", "repository", "tag", "source_commit"):
                record = self.record | {field: "unexpected"}
                self.manifest.write_text(json.dumps(record), encoding="utf-8")
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "identity"):
                    self.verify()

    def test_expected_tag_commit_and_filename_cannot_be_substituted(self):
        with patch.object(rm.subprocess, "run"):
            with self.assertRaisesRegex(ValueError, "identity"):
                self.verify(tag="v0.1.0-preview.5")
            with self.assertRaisesRegex(ValueError, "identity"):
                self.verify(commit="d" * 40)
            clone = self.root / "unrelated.zip"
            clone.write_bytes(self.asset.read_bytes())
            with self.assertRaisesRegex(ValueError, "Expected the release file"):
                self.verify(asset=clone)

    def test_malformed_records_and_duplicate_keys(self):
        with patch.object(rm.subprocess, "run"):
            bad = [b"{", b'{"schema":"one","schema":"two"}', b"[]"]
            for record in ({"bytes": True}, {"sha256": "garbage"}, {"name": "../archive.zip"}):
                bad.append(json.dumps(self.record | {"asset": self.record["asset"] | record}).encode())
            for payload in bad:
                self.manifest.write_bytes(payload)
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    self.verify()

    def test_manifest_replacement_during_gpg_does_not_change_verified_record(self):
        def replace_manifest(*args, **kwargs):
            changed = self.record | {"source_commit": "d" * 40}
            self.manifest.write_text(json.dumps(changed), encoding="utf-8")
        with patch.object(rm.subprocess, "run", side_effect=replace_manifest):
            self.verify()  # Validates the bytes passed to mocked GPG, not replacement contents.

    def test_manifest_size_and_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            rm.write_manifest(self.manifest, self.record)
        self.manifest.write_bytes(b"x" * (rm.MANIFEST_LIMIT + 1))
        with patch.object(rm.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "length"):
                self.verify()
            run.assert_not_called()

    def test_prepare_requires_exact_clean_tag(self):
        repo = self.root / "source"
        repo.mkdir()
        def git(*args):
            return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                                  text=True, env=os.environ.copy()).stdout.strip()

        git("init", "--template=")
        hooks = self.root / "empty-hooks"
        hooks.mkdir()
        git("config", "core.hooksPath", str(hooks))
        git("config", "user.name", "Release test")
        git("config", "user.email", "release-test@example.invalid")
        git("config", "commit.gpgsign", "false")
        git("config", "tag.gpgsign", "false")
        git("config", "core.autocrlf", "false")
        tracked = repo / "file.txt"
        tracked.write_text("one\n", encoding="utf-8")
        git("add", "file.txt")
        git("commit", "-m", "fixture")
        expected = git("rev-parse", "HEAD")
        git("tag", self.tag)
        generated = rm.create_manifest(repo, self.tag, self.asset, "fixture toolchain")
        self.assertEqual(generated["source_commit"], expected)
        self.assertEqual(generated["asset"], self.record["asset"])
        tracked.write_text("two\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "clean"):
            rm.create_manifest(repo, self.tag, self.asset, "fixture")
        git("add", "file.txt")
        git("commit", "-m", "another fixture")
        with self.assertRaisesRegex(ValueError, "exact"):
            rm.create_manifest(repo, self.tag, self.asset, "fixture")
        git("checkout", "--detach", self.tag)
        (repo / "untracked.txt").write_text("extra", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "clean"):
            rm.create_manifest(repo, self.tag, self.asset, "fixture")


if __name__ == "__main__":
    unittest.main()
