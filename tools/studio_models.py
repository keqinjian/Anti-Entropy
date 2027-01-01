"""Local GGUF inventory. Only the user's directory list persists between sessions."""
from collections import deque
import json
import os
from pathlib import Path
import re
import stat
from threading import Lock, Thread

if __package__:
    from . import doctor, studio_weights
    from .gguf_files import gguf_files
else:
    import doctor
    import studio_weights
    from gguf_files import gguf_files


# Keep both the walk and the inventory carried by /state bounded.
MAX_ROOTS, MAX_ENTRIES, MAX_MODELS = 32, 50000, 256
SPLIT = re.compile(r"(.+)-([0-9]{5})-of-([0-9]{5})(\.(?i:gguf))")


def local_folder(value):
    if not isinstance(value, str) or "\0" in value or "://" in value or value.replace("\\", "/").startswith("//"):
        raise ValueError("请指定本机模型文件夹。")
    path = Path(value)
    if not path.is_absolute() or not path.name:
        raise ValueError("请选择本机模型文件夹，不能使用磁盘根目录或网络路径。")
    return path


def directory(value):
    path = local_folder(value).resolve()
    if not local_folder(str(path)).is_dir() or os.path.ismount(path):
        raise ValueError("找不到模型文件夹，或所选位置是磁盘根目录。")
    return path


def walk(root, groups):
    pending = deque([root])
    visited = 0
    issue = ""
    while pending:
        folder = pending.popleft()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    visited += 1
                    if visited > MAX_ENTRIES:
                        return "已达扫描上限，请选择更具体的模型目录。"
                    if entry.is_symlink() or (os.name == "nt" and
                            entry.stat(follow_symlinks=False).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
                    elif entry.name.lower().endswith(".gguf") and entry.is_file(follow_symlinks=False):
                        if not add_file(groups, Path(entry.path)):
                            issue = f"仅列出前 {MAX_MODELS} 个模型，请缩小扫描范围。"
        except OSError:
            issue = "部分目录无法读取，请检查权限。"
    return issue


def add_file(groups, path):
    # Match gguf_files() and the engine. A directory may contain several quantizations.
    match = SPLIT.fullmatch(path.name)
    first, index = path, 1
    if match:
        name, index, count, ext = match.groups()
        first = path.with_name(f"{name}-00001-of-{count}{ext}")
    # Continue collecting shards for groups already inside the limit.
    if len(groups) >= MAX_MODELS and first not in groups:
        return False
    groups.setdefault(first, {})[int(index)] = path
    return True


def inspect(first, files, downloaded):
    split = SPLIT.fullmatch(first.name)
    name, total = (split[1], int(split[3])) if split else (first.stem, 1)
    parts = len(files)
    item = dict(name=name, weights=str(first), folder=str(first.parent), parts=parts, total=total,
                bytes=0, downloaded=downloaded, model_id=None, variant=None, quantization=None)
    issue = ""
    try:
        item["bytes"] = sum(path.stat().st_size for path in files.values())
        if not 1 <= min(files) <= max(files) <= total:
            issue = "分片编号超出范围，请检查文件名。"
        elif parts < total:
            missing = next(i for i in range(1, total+1) if i not in files)
            issue = f"缺少第 {missing} 片。" if total-parts == 1 else f"共缺 {total-parts} 片，从第 {missing} 片开始核对。"
        else:
            result = doctor.weights_check(first)
            if result["status"] != "ok":
                issue = result["message"]
            else:
                for key in ("model_id", "variant", "quantization"):
                    item[key] = result.get(key)
    except OSError:
        issue = "无法读取文件，请检查位置和权限。"
    except (ValueError, TypeError):
        issue = "无法识别 GGUF 元数据，请检查文件。"
    return dict(item, ready=not issue, issue=issue)


def inventory(paths, downloads, initial=None):
    groups, roots, downloaded = {}, [], set()
    # --weights identifies one input. Never register its parent as a search root.
    initial_first = None
    if initial:
        try:
            path = local_folder(str(initial)).resolve()
            if not path.name:
                raise ValueError("请选择本机模型目录。")
            files = gguf_files(path)
            if files and set(files) == set(gguf_files(files[0])):
                initial_first = files[0]
                for file in files:
                    add_file(groups, file)
        except (OSError, ValueError, RuntimeError):
            pass
    # Receipts authorize only the named files, never a walk of the download parent.
    for folder, variant in downloads:
        try:
            folder = directory(folder)
            shards = studio_weights.shards(variant)
            for name, _, _ in shards:
                path = folder / name
                if path.is_file() and not path.is_symlink():
                    add_file(groups, path)
            downloaded.add(folder / shards[0][0])
        except (OSError, ValueError, RuntimeError):
            continue
    for path in paths:
        try:
            issue = walk(directory(path), groups)
        except (OSError, ValueError, RuntimeError):
            issue = "目录不可用，请重新定位。"
        roots.append(dict(path=path, issue=issue))
    items = []
    for first, files in groups.items():
        item = inspect(first, files, first in downloaded)
        if first == initial_first:
            item["initial"] = str(initial)
        items.append(item)
    items.sort(key=lambda m: (not m["ready"], not m["downloaded"], m["name"].casefold(), m["folder"]))
    return dict(roots=roots, items=items, scanning=False)


class Library:
    def __init__(self, state):
        self.initial = None
        self.record = state / "model-folders.json"
        self.lock = Lock()
        self.downloads = ()
        self.worker = None
        self.revision = 0
        self.paths = []
        self.view = dict(roots=[], items=[], scanning=False)
        try:
            paths = json.loads(self.record.read_text(encoding="utf-8"))
            if not isinstance(paths, list) or len(paths) > MAX_ROOTS:
                raise ValueError
            self.paths = [str(local_folder(path)) for path in paths]
        except FileNotFoundError:
            pass
        except (ValueError, OSError):
            self.view["issue"] = "未能读取模型目录列表，请重新添加。"

    def open(self, initial):
        # Only an interactive session needs a catalog. Calibration and CLI
        # recommendations must not open unrelated model files on startup.
        with self.lock:
            self.initial = initial
            if self.paths or initial:
                self._schedule()

    def snapshot(self, download):
        ready = tuple((v["folder"], v["variant"]) for v in download["variants"] if v["status"] == "ready")
        with self.lock:
            if ready != self.downloads:
                self.downloads = ready
                self._schedule()
            return self.view

    def control(self, data):
        # Studio serializes actions. Directory checks and persistence do not hold the poll lock.
        mode = data.get("mode")
        paths = self.paths.copy()
        index = len(paths)
        if mode in ("remove", "relocate"):
            previous = data.get("previous")
            if previous not in paths:
                raise ValueError("目录列表已变化，请重新选择。")
            index = paths.index(previous)
            paths.pop(index)
        elif mode not in ("add", "scan"):
            raise ValueError("未知的模型库操作。")
        if mode in ("add", "relocate"):
            path = str(directory(data.get("path")))
            if any(Path(path) == Path(other) for other in paths):
                raise ValueError("此目录已在模型库中。")
            if len(paths) >= MAX_ROOTS:
                raise ValueError(f"最多可添加 {MAX_ROOTS} 个模型目录。")
            paths.insert(index, path)
        if mode != "scan":
            self.record.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.record.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(paths, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.record)
        with self.lock:
            self.paths = paths
            self._schedule()
        return dict(directories=len(paths))

    def _schedule(self):
        self.revision += 1
        self.view = dict(roots=[dict(path=p, issue="") for p in self.paths], items=[], scanning=True)
        if self.worker is None:
            self.worker = Thread(target=self._run, daemon=True)
            self.worker.start()

    def _run(self):
        while True:
            with self.lock:
                revision, paths, downloads = self.revision, self.paths, self.downloads
            try:
                view = inventory(paths, downloads, self.initial)
            except Exception:
                view = dict(roots=[dict(path=p, issue="") for p in paths], items=[], scanning=False,
                            issue="扫描未完成，请检查目录后重试。")
            with self.lock:
                if revision == self.revision:
                    self.view = view
                    self.worker = None
                    return
