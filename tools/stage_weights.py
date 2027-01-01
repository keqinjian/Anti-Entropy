"""Stage a published GGUF set between a shared cache and a local disk."""
import argparse
import hashlib
from pathlib import Path
import shutil

if __package__:
    from .local_lock import exclusive
    from .studio_weights import VARIANTS, folder_name, shards
else:
    from local_lock import exclusive
    from studio_weights import VARIANTS, folder_name, shards


def stage(source, target, files):
    """Resume a private partial copy. Publish each shard only after SHA-256."""
    with exclusive(target, ".stage.lock"):
        for name, size, digest in files:
            final = target / name
            temp = target / (name + ".stage")
            existing = final if final.exists() else temp
            sha = hashlib.sha256()
            pos = 0
            if existing.exists():
                with existing.open("rb") as stream:
                    while block := stream.read(8 << 20):
                        sha.update(block)
                        pos += len(block)
            if existing == temp and pos < size:
                if (source / name).stat().st_size != size:
                    raise ValueError(f"Wrong source size: {source / name}")
                if shutil.disk_usage(target).free < size - pos:
                    raise OSError(f"Not enough space for {name} on {target}")
                print(f"Copying {name} from byte {pos}", flush=True)
                with (source / name).open("rb") as src, temp.open("ab") as dst:
                    src.seek(pos)
                    while block := src.read(8 << 20):
                        dst.write(block)
                        sha.update(block)
                        pos += len(block)
            if pos != size or sha.hexdigest() != digest:
                raise ValueError(f"Check failed: {existing}. Move it aside before retrying.")
            if existing == temp:
                temp.rename(final)
            print(f"Verified {final}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="directory with shards or a staged model folder")
    parser.add_argument("destination", type=Path, help="existing parent on the destination volume")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args = parser.parse_args()
    if not args.destination.is_dir():
        parser.error("Mount the destination volume first.")
    folder = folder_name(args.variant)
    nested = args.source / folder
    stage(nested if nested.is_dir() else args.source, args.destination / folder, shards(args.variant))
