"""GGUF inputs used in plan identities and benchmark receipts."""
from pathlib import Path
import re


def gguf_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() == ".gguf" and p.is_file())
    # Match read_model's single-path expansion. Ignore unrelated quants in the same folder.
    split = re.fullmatch(r"(.+)-([0-9]{5})-of-([0-9]{5})(\.(?i:gguf))", path.name)
    if not split:
        return [path]
    base, index, total, ext = split.groups()
    if not 1 <= int(index) <= int(total):
        raise ValueError(f"无效的分片编号：{path.name}")
    parts = []
    for i in range(1, int(total)+1):
        part = path.with_name(f"{base}-{i:05d}-of-{total}{ext}")
        if not part.is_file():
            raise ValueError(f"缺少 GGUF 分片 {part.name}")
        parts.append(part)
    return parts
