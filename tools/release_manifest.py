"""Prepare and verify manually signed Windows release manifests; never run the ZIP."""
import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "ae.release/1"
REPOSITORY = "keqinjian/Anti-Entropy"
MANIFEST_LIMIT = 16 * 1024
SIGNATURE_LIMIT = 64 * 1024


def release_name(tag):
    if not re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*)?", tag):
        raise ValueError("Expected a version tag such as v0.1.0-preview.6")
    return f"Anti-Entropy-{tag}-windows-x64.zip"


def commit_id(value):
    if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value):
        raise ValueError("Expected a complete lowercase Git commit ID")
    return value


def fingerprint_id(value):
    if not re.fullmatch(r"[0-9A-Fa-f]{40}|[0-9A-Fa-f]{64}", value):
        raise ValueError("Expected the complete independently trusted signing-key fingerprint")
    return value.upper()


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, text=True, env=os.environ.copy(),
                          encoding="utf-8", stdout=subprocess.PIPE).stdout.strip()


def release_commit(root, tag):
    release_name(tag)
    head = commit_id(git(root, "rev-parse", "--verify", "HEAD^{commit}"))
    target = commit_id(git(root, "rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}"))
    if head != target or git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Prepare from a clean checkout of the exact reviewed release tag")
    return head


def asset_record(asset, tag, expected_size=None):
    name = release_name(tag)
    if asset.name != name or not asset.is_file():
        raise ValueError(f"Expected the release file {name}")
    if expected_size is not None and asset.stat().st_size != expected_size:
        raise ValueError("Archive byte count disagrees with signed manifest")
    size = 0
    with asset.open("rb", buffering=0) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Expected the release file {name}")
        if expected_size is not None and info.st_size != expected_size:
            raise ValueError("Archive byte count disagrees with signed manifest")
        sha = hashlib.sha256()
        while True:
            chunk = 1024 * 1024
            if expected_size is not None:
                # Read at most one byte beyond the signed size, even if
                # the file grows after opening.
                chunk = min(chunk, expected_size - size + 1)
            block = stream.read(chunk)
            if not block:
                break
            size += len(block)
            if expected_size is not None and size > expected_size:
                raise ValueError("Archive byte count disagrees with signed manifest")
            sha.update(block)
    if expected_size is not None and size != expected_size:
        raise ValueError("Archive byte count disagrees with signed manifest")
    if not size:
        raise ValueError("Release archive is empty")
    return {"name": name, "bytes": size, "sha256": sha.hexdigest()}


def build_text(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 2000:
        raise ValueError("Describe the actual toolchain/build options in 1-2000 characters")
    if any(ord(char) < 32 and char not in "\t\n" for char in value):
        raise ValueError("Build description contains a control character")
    return value


def create_manifest(root, tag, asset, build):
    return {"schema": SCHEMA, "repository": REPOSITORY, "tag": tag,
            "source_commit": release_commit(root, tag),
            "asset": asset_record(asset, tag), "build": build_text(build)}


def write_manifest(path, manifest):
    payload = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if len(payload) > MANIFEST_LIMIT:
        raise ValueError("Manifest is too large")
    with path.open("xb") as stream:
        stream.write(payload)


def read_bounded_file(path, limit, message):
    if not path.is_file():
        raise ValueError(message)
    with path.open("rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(message)
        payload = stream.read(limit + 1)
    if not payload or len(payload) > limit:
        raise ValueError(message)
    return payload


def read_manifest(path):
    return read_bounded_file(path, MANIFEST_LIMIT, "Invalid manifest length or file type")


def unique_fields(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate manifest field")
        result[key] = value
    return result


def verify_signature(payload, signature, fingerprint, gpg):
    # Use the original bytes for signature and parsing, not a re-read file.
    # GnuPG >= 2.4.6 pins the asserted signing/primary fingerprint itself.
    # A neutral directory also keeps verifier options away from downloaded files.
    fingerprint = fingerprint_id(fingerprint)
    if not gpg.is_absolute() or not gpg.is_file():
        raise ValueError("Set --gpg to an absolute path to the trusted GnuPG executable")
    signed = read_bounded_file(signature, SIGNATURE_LIMIT, "Missing or oversized detached release signature")
    with tempfile.TemporaryDirectory(prefix="ae-release-verify-") as work:
        # Verify a private snapshot so the detached signature is bounded
        # and not re-read from the original download path.
        snapshot = Path(work) / "release.sig"
        snapshot.write_bytes(signed)
        subprocess.run([str(gpg.resolve()), "--no-options", "--batch", "--no-auto-key-retrieve",
                        "--no-auto-key-import", "--no-auto-key-locate", "--disable-signer-uid",
                        "--assert-signer", fingerprint, "--verify", str(snapshot), "-"],
                       cwd=work, input=payload, capture_output=True, check=True, timeout=60)


def verify_manifest(payload, asset, tag, commit):
    name = release_name(tag)
    commit_id(commit)
    manifest = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_fields)
    if not isinstance(manifest, dict) or set(manifest) != {
            "schema", "repository", "tag", "source_commit", "asset", "build"}:
        raise ValueError("Unsupported manifest fields")
    if (manifest["schema"] != SCHEMA or manifest["repository"] != REPOSITORY
            or manifest["tag"] != tag or manifest["source_commit"] != commit):
        raise ValueError("Manifest identity does not match the intended release")
    build_text(manifest["build"])
    record = manifest["asset"]
    if (not isinstance(record, dict) or set(record) != {"name", "bytes", "sha256"}
            or record["name"] != name
            or type(record["bytes"]) is not int or record["bytes"] <= 0
            or not isinstance(record["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"])):
        raise ValueError("Invalid archive record")
    if record != asset_record(asset, tag, expected_size=record["bytes"]):
        raise ValueError("Archive filename, byte count or SHA-256 disagrees with signed manifest")


def verify_release(manifest, signature, asset, tag, commit, fingerprint, gpg):
    payload = read_manifest(manifest)
    verify_signature(payload, signature, fingerprint, gpg)
    verify_manifest(payload, asset, tag, commit)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Create an unsigned manifest outside source control")
    prepare.add_argument("--tag", required=True)
    prepare.add_argument("--asset", required=True, type=Path)
    prepare.add_argument("--build", required=True, help="Actual compiler/CUDA/build flags (no private details)")
    prepare.add_argument("--out", required=True, type=Path)
    verify = sub.add_parser("verify", help="Verify the pinned GPG signer, release identity and archive")
    for name in ("manifest", "signature", "asset"):
        verify.add_argument("--" + name, required=True, type=Path)
    verify.add_argument("--tag", required=True, help="Expected release tag, not copied from the manifest")
    verify.add_argument("--commit", required=True, help="Expected release tag's full commit from trusted source")
    verify.add_argument("--fingerprint", required=True, help="Independently confirmed full signing-key fingerprint")
    verify.add_argument("--gpg", required=True, type=Path, help="Absolute path to trusted GnuPG 2.4.6+ executable")
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            write_manifest(args.out, create_manifest(ROOT, args.tag, args.asset, args.build))
            print("Unsigned manifest prepared. Review and sign it separately.")
        else:
            verify_release(args.manifest, args.signature, args.asset, args.tag,
                           args.commit, args.fingerprint, args.gpg)
            print(f"Verified signer, release identity and archive SHA-256: {args.tag}")
    except subprocess.CalledProcessError:
        message = ("Pinned GPG signature verification failed; check trusted public key and GnuPG 2.4.6+"
                   if args.command == "verify" else "Git release-tag check failed")
        parser.exit(2, f"Release check failed: {message}.\n")
    except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired) as exc:
        parser.exit(2, f"Release check failed: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
