"""Local CUDA pause and the direct source of a side-by-side update.

The record links only a named sibling installation. It is not a machine-wide
registry and never clears a pause or infers recovery from a missing source.
"""
import ntpath
import re
import stat
from pathlib import PureWindowsPath


MARKER = ".local/PAUSE-CUDA"
SOURCE = ".local/UPDATE-SOURCE"
MAX_SOURCE = 1024
UNRESOLVED = ("无法确认升级来源的 CUDA 暂停状态。仅在手工确认主机正常、旧安装确实已不存在或已核实来源后，"
              "才可手动移走 .local/UPDATE-SOURCE 关联文件；不要自动清除 PAUSE-CUDA。")


def _entry(path):
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _reparse(entry):
    return stat.S_ISLNK(entry.st_mode) or bool(
        getattr(entry, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def plain_directory(path, *, required=True):
    entry = _entry(path)
    if entry is None and not required:
        return False
    if entry is None or not stat.S_ISDIR(entry.st_mode) or _reparse(entry):
        raise ValueError(UNRESOLVED)
    return True


def present(path):
    """Treat every kind of existing marker as a pause, including a dangling link."""
    return _entry(path) is not None


def validate_source(name, root_name):
    # A literal Windows basename, not a path, device name, or self reference.
    reserved = ntpath.isreserved(name) if hasattr(ntpath, "isreserved") else PureWindowsPath(name).is_reserved()
    if (not name or name.endswith((" ", ".")) or re.search(r'[<>:"/\\|?*\x00-\x1f\x7f]', name)
            or name.casefold() == root_name.casefold() or reserved
            or len(name.encode("utf-8")) > MAX_SOURCE):
        raise ValueError(UNRESOLVED)
    return name


def source_name(root, *, root_name=None):
    record = root / SOURCE
    entry = _entry(record)
    if entry is None:
        return None
    plain_directory(root)
    plain_directory(root / ".local")
    if not stat.S_ISREG(entry.st_mode) or _reparse(entry) or entry.st_size > MAX_SOURCE:
        raise ValueError(UNRESOLVED)
    with record.open("rb") as stream:
        data = stream.read(MAX_SOURCE + 1)
    if len(data) > MAX_SOURCE:
        raise ValueError(UNRESOLVED)
    return validate_source(data.decode("utf-8"), root_name or root.name)


def block_reason(root):
    """Inspect this installation and its recorded direct predecessor only."""
    try:
        # With no record, retain the existing local marker semantics.
        if present(root / MARKER):
            return f"本机已暂停 CUDA。请先检查主机状态和 {root / MARKER}"
        name = source_name(root)
        if name is None:
            return None
        previous = root.parent / name
        plain_directory(previous)
        plain_directory(previous / ".local", required=False)
        if present(previous / MARKER):
            return f"升级来源已暂停 CUDA。请先检查主机状态和 {previous / MARKER}"
        # An empty directory recreated at the old name is not evidence of
        # recovery. Require the expected entry points to remain in place.
        plain_directory(previous / "tools")
        for path in (previous / "Install.cmd", previous / "tools/studio_update.py"):
            entry = _entry(path)
            if entry is None or not stat.S_ISREG(entry.st_mode) or _reparse(entry):
                return UNRESOLVED
    except (OSError, ValueError, UnicodeError):
        return UNRESOLVED
    return None
