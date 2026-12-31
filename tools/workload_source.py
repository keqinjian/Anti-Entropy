"""Opt in to a particular Git commit for historical benchmark inputs."""
import argparse
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def revision(name):
    # A source archive can be unpacked inside an unrelated Git checkout.
    if not (ROOT / '.git').exists():
        raise argparse.ArgumentTypeError(
            'Historical inputs require a Git checkout of this project. Omit revision flags for local sources.')
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--verify', '--end-of-options', name + '^{commit}'],
            cwd=ROOT, stderr=subprocess.PIPE, text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise argparse.ArgumentTypeError(f'Cannot resolve Git commit {name!r} in this checkout') from exc
