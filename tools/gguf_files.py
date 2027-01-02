"""GGUF inputs used in plan identities and benchmark receipts."""
from pathlib import Path
import re

SPLIT = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})(\.(?i:gguf))")


def gguf_files(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() == ".gguf" and p.is_file())
    # Match read_model's single-path expansion. Ignore unrelated quants in the same folder.
    split = SPLIT.fullmatch(path.name)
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


class SelectionError(ValueError):
    """Path-free advice for a portable diagnostic."""


def model_files(path: Path) -> list[Path]:
    """Resolve a single Studio/Bunny deployment before binding a saved plan to it."""
    if not path.is_dir():
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise SelectionError("权重路径不存在，或文件不是 GGUF。")
        return gguf_files(path)

    # read_model gives an index precedence over GGUF and also picks up loose
    # safetensors. Never stamp a different set of files than it will consume.
    weights = sorted(p for p in path.iterdir() if p.suffix.lower() in (".gguf", ".safetensors") and p.is_file())
    if (path / "model.safetensors.index.json").is_file() or any(p.suffix.lower() != ".gguf" for p in weights):
        raise SelectionError("目录中有 Safetensors 权重或索引，请直接选择目标 GGUF 文件。")
    if not weights:
        raise SelectionError("没有完整 GGUF 文件。若仍有 .part 文件，请在原目录继续下载。")
    if weights != gguf_files(weights[0]):
        raise SelectionError("目录混有多组权重，请直接指定目标模型的一片 GGUF。")
    return weights
