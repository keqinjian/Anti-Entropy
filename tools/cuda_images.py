"""Verify native CUDA images in built artifacts without loading a GPU.

This checks image presence, not kernel execution, numerical results, or
coverage of every kernel in a linked binary. Pass individual CUDA objects
as well as linked executables to check each translation unit.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

IMAGE = re.compile(r"^\s*(ELF|PTX)\s+file\s+\d+:\s+.*\.sm_(\d{2,3}[af]?)\.(cubin|ptx)\s*$",
                   re.MULTILINE)


def images(output, kind):
    """Count generic/architecture-specific targets separately."""
    extension = "cubin" if kind == "ELF" else "ptx"
    return dict(sorted(Counter(sm for tag, sm, suffix in IMAGE.findall(output)
                               if tag == kind and suffix == extension).items()))


def inspect(path, cuobjdump, expected, *, ptx=False, run=subprocess.run):
    if not path.is_file():
        raise ValueError(f"Artifact not found: {path}")
    before = path.stat()
    result = {}
    for kind, flag in (("ELF", "--list-elf"), ("PTX", "--list-ptx")):
        if kind == "PTX" and not ptx:
            continue
        command = [cuobjdump, flag, str(path.resolve())]
        inspected = run(command, check=True, capture_output=True, text=True,
                        encoding="utf-8", errors="replace", timeout=120)
        counts = images(inspected.stdout, kind)
        missing = sorted(set(expected) - counts.keys(), key=int)
        if missing:
            raise ValueError(f"{path}: missing {kind} targets " + ", ".join(f"sm_{sm}" for sm in missing))
        result["cubin" if kind == "ELF" else "ptx"] = counts
    # Bind the report to the inspected file, without publishing local paths.
    # Build outputs should not change under the offline verifier.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError(f"{path}: artifact changed during verification")
    return dict(artifact=path.name, size_bytes=after.st_size, sha256=digest.hexdigest(), **result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path, help="linked binaries or individual CUDA object files")
    parser.add_argument("--sm", action="append", required=True, metavar="NN",
                        help="required generic SM target; repeat for multiple targets")
    parser.add_argument("--cuobjdump", default="cuobjdump", help="toolkit cuobjdump executable")
    parser.add_argument("--require-ptx", action="store_true", help="also require PTX for every requested SM")
    args = parser.parse_args(argv)
    if any(not re.fullmatch(r"[0-9]{2,3}", sm) for sm in args.sm):
        parser.error("--sm requires a generic numeric target (e.g. 120)")
    try:
        rows = [inspect(path, args.cuobjdump, args.sm, ptx=args.require_ptx) for path in args.artifacts]
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"CUDA image check failed: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError):
            detail = error.stderr or error.stdout
            if detail:
                print(detail.strip()[:1024], file=sys.stderr)
            print("Use --cuobjdump to select the tool from the CUDA toolkit used for this build.", file=sys.stderr)
        return 1
    print(json.dumps(dict(schema="ae.cuda.images/1", required=sorted(set(args.sm), key=int),
                          require_ptx=args.require_ptx, artifacts=rows), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
