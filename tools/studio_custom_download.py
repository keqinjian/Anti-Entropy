"""Download a user-selected public repository without granting it deployment capability.

Only server-resolved, immutable metadata is accepted. The download directory is
scoped to the source revisions, so distinct repositories/revisions cannot share
partial files by accident. The fixed preview downloader keeps its own receipts.
"""
from collections import OrderedDict
from copy import deepcopy
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import stat
from threading import Event, Lock, Thread
from urllib.error import HTTPError, URLError

if __package__:
    from . import studio_catalog as catalog, studio_weights as weights
    from .local_lock import exclusive
else:
    import studio_catalog as catalog
    import studio_weights as weights
    from local_lock import exclusive

SOURCES = ("huggingface", "modelscope")
MAX_FILES = 1024
MAX_LOOKUPS = 4
MAX_RECORD = 2 << 20
REVISION = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
DIGEST = {"sha256": re.compile(r"[0-9a-f]{64}"), "git-sha1": re.compile(r"[0-9a-f]{40}")}


def frozen_plan(plan):
    """Validate persisted metadata again; never persist or accept download URLs."""
    repo = catalog.valid_repo(plan["repo"])
    source = plan["source"]
    revisions = plan["revisions"]
    if not isinstance(revisions, dict) or source not in (*SOURCES, "auto"):
        raise ValueError("下载来源无效。")
    expected = set(SOURCES if source == "auto" else (source,))
    if set(revisions) != expected or any(
            not isinstance(rev, str) or not REVISION.fullmatch(rev) for rev in revisions.values()):
        raise ValueError("固定版本无效，请重新查询模型。")
    entries = plan["files"]
    if not isinstance(entries, list) or not 0 < len(entries) <= MAX_FILES:
        raise ValueError(f"请选择 1 – {MAX_FILES} 个文件。")
    files = []
    for entry in entries:
        path = catalog.valid_path(entry["path"])
        size, algorithm, digest = entry["size"], entry["algorithm"], entry["digest"]
        if (type(size) is not int or not 0 <= size <= (1 << 50)
                or algorithm not in DIGEST or not isinstance(digest, str)
                or not DIGEST[algorithm].fullmatch(digest)
                or (source == "auto" and algorithm != "sha256")):
            raise ValueError("文件完整性元数据不足或无效，请重新选择来源。")
        if any(part.casefold().startswith(".ae-") for part in path.split("/")):
            raise ValueError("所选文件名冲突，请重新选择。")
        files.append(dict(path=path, size=size, algorithm=algorithm, digest=digest))
    catalog.validate_paths(entry["path"] for entry in files)
    if sum(entry["size"] for entry in files) > catalog.MAX_TOTAL_SIZE:
        raise ValueError("所选文件总大小超出支持范围。")
    return dict(repo=repo, source=source, revisions={k: revisions[k] for k in SOURCES if k in revisions},
                files=files)


def parent_path(parent):
    if (not isinstance(parent, str) or "\0" in parent or "://" in parent
            or parent.replace("\\", "/").startswith("//") or not Path(parent).is_absolute()):
        raise ValueError("请选择本机绝对目录。")
    try:
        return Path(parent).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("无法打开保存目录，请重新选择本机目录。") from exc


def model_folder(root, plan):
    # Source revisions, not a model name or the selection order, identify this
    # directory. Selecting more files later can reuse the same immutable snapshot.
    identity = json.dumps(plan["revisions"], sort_keys=True, separators=(",", ":"))
    stamp = hashlib.sha256(identity.encode()).hexdigest()[:20]
    return root.joinpath(*plan["repo"].split("/"), plan["source"] + "-" + stamp)


def destination(parent, plan):
    return model_folder(parent_path(parent), plan)


def checked(path, directory=False):
    """Do not follow links or reparse points inside the model's private subtree."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) &
            getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
        raise ValueError("模型下载目录含链接，请更换目录。")
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
        raise ValueError("模型下载路径与已有文件冲突，请更换目录。")
    return info


def ensure_directory(root, path):
    # Parent was explicitly selected; every directory below it must be ordinary.
    root.mkdir(parents=True, exist_ok=True)
    for component in path.relative_to(root).parts:
        root /= component
        if checked(root, True) is None:
            root.mkdir(exist_ok=True)
            checked(root, True)


def file_paths(folder, entry):
    final = folder.joinpath(*entry["path"].split("/"))
    # A separate hashed partial namespace avoids collision with repository names
    # such as model.bin.part or folder names shared by multiple files.
    identity = "\0".join((entry["path"], entry["algorithm"], entry["digest"]))
    key = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return final, folder / ".ae-parts" / (key + ".part")


def inspect(parent, plan):
    root = parent_path(parent)
    folder = model_folder(root, plan)
    for directory in reversed((folder, *folder.parents)):
        if directory == root or directory.is_relative_to(root):
            checked(directory, True)
    total = present = 0
    missing_empty = False
    retained = {}
    for entry in plan["files"]:
        name, size = entry["path"], entry["size"]
        final, part = file_paths(folder, entry)
        for directory in reversed((final.parent, *final.parent.parents)):
            if directory.is_relative_to(folder):
                checked(directory, True)
        have = checked(final)
        if have:
            if have.st_size != size:
                raise ValueError(f"已有文件大小不符，已保留：{name}")
            # A crash between link and unlink can leave a complete final file
            # and its old partial alias. Only the final file needs validation.
            count = have.st_size
        else:
            checked(part.parent, True)
            temporary = checked(part)
            if temporary and (temporary.st_nlink != 1 or temporary.st_size > size):
                raise ValueError(f"临时文件异常，已保留：{name}")
            # The complete partial can be verified and published locally,
            # including an empty file. Zero retained bytes by themselves
            # cannot tell whether a zero-length file actually exists.
            missing_empty |= size == 0 and temporary is None
            count = temporary.st_size if temporary else 0
        retained[name] = count
        total += size
        present += count
    nearest = next((p for p in (folder, *folder.parents) if p.exists()), None)
    if nearest is None or not nearest.is_dir():
        raise ValueError("请选择文件夹。")
    return dict(folder=str(folder), total=total, done=present, required=total-present,
                free=shutil.disk_usage(nearest).free, missing_empty=missing_empty), retained


def _incomplete(info):
    return info["required"] != 0 or info["missing_empty"]


def stamps(folder, plan):
    result = {}
    for entry in plan["files"]:
        # Same canonical path/handle fingerprint as the transport, especially
        # on Windows where stat(path) and fstat(fd) can disagree on ctime.
        info = weights.file_stamp(file_paths(folder, entry)[0])
        if info is None or info.st_size != entry["size"]:
            raise ValueError("有文件缺失，请继续下载。")
        result[entry["path"]] = [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_dev, info.st_ino]
    return result


class CustomDownload:
    """One custom job, independent of engine/model registry and fixed receipts."""
    def __init__(self, root):
        self.root = root
        self.record = root / "custom-model-download.json"
        self.lock, self.stop = Lock(), Event()
        self.lookup_lock = Lock()
        self.lookups = OrderedDict()
        self.worker = None
        self.plan = None
        self.state = dict(status="idle", job_id=None, parent=str(Path.home() / "Models"), repo="", folder="",
                          source="", active_source="", phase="", phase_kind="", done=0, total=0,
                          verified=0, hashed=0, bytes_s=0, network_bytes_s=0, eta_seconds=None,
                          retained_known=True, error="", files=[])
        self.restore()

    def snapshot(self):
        with self.lock:
            return deepcopy(self.state)

    def restore(self):
        try:
            with self.record.open("rb") as stream:
                raw = stream.read(MAX_RECORD + 1)
            if len(raw) > MAX_RECORD:
                raise ValueError("下载记录过大。")
            record = json.loads(raw)
            if record["version"] != 1:
                raise ValueError("下载记录版本不支持。")
            plan = frozen_plan(record["plan"])
            parent = record["parent"]
            self.plan = plan
            self.state.update(repo=plan["repo"], parent=parent, source=plan["source"],
                              job_id=secrets.token_urlsafe(12), folder="", total=sum(f["size"] for f in plan["files"]),
                              revisions=plan["revisions"], files=plan["files"], status="paused")
            try:
                info, _ = inspect(parent, plan)
                self.state.update(info, retained_known=True)
            except (OSError, ValueError):
                self.state.update(status="error", retained_known=False,
                                  error="保存目录或文件已改变，请重新检查或更换目录。")
                return
            # Remain paused unless the entire verified set has its original
            # identity. A changed or missing file is not marked ready.
            try:
                ready = (not _incomplete(info) and record.get("stamps") is not None
                         and record["stamps"] == stamps(Path(info["folder"]), plan))
            except (OSError, ValueError):
                ready = False
            if ready:
                self.state.update(status="ready", verified=info["total"], hashed=info["total"])
        except (ValueError, TypeError, KeyError, OSError, RecursionError):
            # A missing or conflicting saved file should not prevent Studio startup.
            pass

    def search(self, query):
        if not self.lookup_lock.acquire(blocking=False):
            raise ValueError("正在查询其他模型，请稍候。")
        try:
            return dict(results=catalog.search(query))
        finally:
            self.lookup_lock.release()

    def lookup(self, repo):
        # Do not hold the Studio/Python job locks during network metadata lookup.
        if not self.lookup_lock.acquire(blocking=False):
            raise ValueError("正在查询其他模型，请稍候。")
        try:
            result = catalog.lookup(repo)
            ident = secrets.token_urlsafe(18)
            with self.lock:
                self.lookups[ident] = result
                while len(self.lookups) > MAX_LOOKUPS:
                    self.lookups.popitem(last=False)
            return dict(result, lookup_id=ident)
        finally:
            self.lookup_lock.release()

    def selection(self, data):
        key, paths, source = data.get("lookup_id"), data.get("paths"), data.get("source")
        if not isinstance(key, str):
            raise ValueError("请先查询模型。")
        with self.lock:
            result = self.lookups.get(key)
        if result is None:
            raise ValueError("查询已过期，请重新查询模型。")
        if not isinstance(paths, list) or not 0 < len(paths) <= MAX_FILES:
            raise ValueError(f"请选择 1 – {MAX_FILES} 个文件。")
        if any(not isinstance(path, str) for path in paths) or len(set(paths)) != len(paths):
            raise ValueError("请选择不重复的文件。")
        chosen = catalog.comparison(result, paths)
        if source == "auto" and chosen["status"] != "equal":
            return chosen, None
        plan = frozen_plan(catalog.plan(result, paths, source))
        return chosen, plan

    def preview(self, data):
        comparison, plan = self.selection(data)
        if plan is None:
            return dict(comparison=comparison, files=[])
        info, _ = inspect(data.get("parent"), plan)
        return dict(info, comparison=comparison, files=plan["files"], revisions=plan["revisions"])

    def current_job(self, data):
        """Caller holds the job lock."""
        key = data.get("job_id")
        if not isinstance(key, str) or key != self.state["job_id"]:
            raise ValueError("下载任务已改变，请刷新后操作。")
        return key

    def control(self, data):
        mode = data.get("mode")
        if mode == "search":
            return self.search(data.get("query"))
        if mode == "lookup":
            return self.lookup(data.get("repo"))
        if mode == "inspect":
            return self.preview(data)
        if mode == "pause":
            with self.lock:
                self.current_job(data)
                if self.worker and self.worker.is_alive() and self.state["status"] == "running":
                    self.stop.set()
                    self.state.update(status="pausing")
                return deepcopy(self.state)
        expected = None
        verify_only = mode in ("verify", "verify_selection")
        if mode in ("start", "verify_selection"):
            comparison, plan = self.selection(data)
            if plan is None:
                raise ValueError("镜像文件未证实一致，请手动选择下载来源。")
            parent = data.get("parent")
        elif mode in ("resume", "verify"):
            with self.lock:
                expected = self.current_job(data)
                plan, parent = self.plan, self.state["parent"]
            if plan is None:
                raise ValueError("没有可继续的下载任务。")
        else:
            raise ValueError("未知模型下载操作。")
        # Studio serializes starts across its two job types. Standalone callers
        # also serialize here; the directory lease prevents other processes writing.
        with self.lock:
            if expected is not None and expected != self.state["job_id"]:
                raise ValueError("下载任务已改变，请刷新后操作。")
            if self.worker and self.worker.is_alive():
                raise ValueError("已有模型下载任务。")
            # Keep the resolved directory selected at start, not a mutable alias.
            try:
                parent = str(parent_path(parent))
                info, _ = inspect(parent, plan)
            except (OSError, ValueError):
                if mode == "verify":
                    self.state.update(status="error", retained_known=False, verified=0, hashed=0,
                                      error="保存目录或文件已改变，请重新检查。")
                    return deepcopy(self.state)
                raise
            if verify_only and _incomplete(info):
                if mode == "verify_selection":
                    raise ValueError("已有文件已改变，请重新检查保存目录后选择继续下载。")
                self.state.update(info, status="error", retained_known=True, verified=0, hashed=0,
                                  error="有文件缺失，请选择继续下载。")
                return deepcopy(self.state)
            if info["required"] > info["free"]:
                raise ValueError("磁盘空间不足，请更换保存位置。")
            self.plan = plan
            self.stop.clear()
            self.state.update(info, status="running", job_id=secrets.token_urlsafe(12), retained_known=True,
                              parent=parent, repo=plan["repo"],
                              source=plan["source"], active_source="", revisions=plan["revisions"],
                              files=plan["files"], phase="准备下载", phase_kind="connect", verified=0, hashed=0,
                              bytes_s=0, network_bytes_s=0, verify_bytes_s=0, eta_seconds=None,
                              error="", probes=[], file_name="", file_index=0, file_count=len(plan["files"]))
            self.worker = Thread(target=self.run, args=(parent, plan, verify_only), daemon=True)
            self.worker.start()
            return deepcopy(self.state)

    def save(self, parent, plan, folder, finished=False, expected_stamps=None):
        record = dict(version=1, parent=parent, plan=plan)
        if finished:
            if expected_stamps is None or stamps(folder, plan) != expected_stamps:
                raise ValueError("下载期间文件已改变，请重新校验。")
            record["stamps"] = expected_stamps
        data = json.dumps(record, ensure_ascii=False).encode("utf-8")
        if len(data) > MAX_RECORD:
            raise ValueError("下载记录过大，请减少单次文件数量。")
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.record.with_suffix(f".{os.getpid()}.{secrets.token_hex(4)}.tmp")
        try:
            with tmp.open("xb") as stream:
                stream.write(data)
            tmp.replace(self.record)
        finally:
            tmp.unlink(missing_ok=True)
        return record.get("stamps")

    def run(self, parent, plan, verify_only=False):
        outcome = {"status": "paused"}
        tracker = None
        confirmed = None
        verified_stamps = {}
        entry = None
        try:
            root = parent_path(parent)
            folder = model_folder(root, plan)
            with exclusive(self.root, ".ae-custom-download.lock"):
                ensure_directory(root, folder)
                checked(folder / ".ae-download.lock")
                with exclusive(folder, ".ae-download.lock"):
                    # The preflight may have happened before another process
                    # released its lease. Recheck under the lease.
                    info, retained = inspect(parent, plan)
                    if verify_only and _incomplete(info):
                        raise ValueError("有文件缺失，请选择继续下载。")
                    if info["required"] > info["free"]:
                        raise ValueError("磁盘空间不足，请更换保存位置。")
                    tracker = weights.Progress(self.state, self.lock, info["total"], info["done"], len(plan["files"]))
                    self.save(parent, plan, folder)
                    ranked = list(plan["revisions"])
                    probed = False
                    for index, entry in enumerate(plan["files"], 1):
                        if self.stop.is_set():
                            break
                        final, part = file_paths(folder, entry)
                        ensure_directory(root, final.parent)
                        if checked(final) is None:
                            ensure_directory(root, part.parent)
                        urls = {source: catalog.file_url(source, plan["repo"],
                                    plan["revisions"][source], entry["path"]) for source in ranked}
                        tracker.begin(index, entry["path"], entry["size"], retained[entry["path"]],
                                      keep_probes=probed)
                        # Measure only the first missing large file; other files
                        # reuse the ranking and still fall back on transient errors.
                        if (not verify_only and len(urls) > 1 and not probed and retained[entry["path"]] < entry["size"]
                                and entry["size"] >= (1 << 20)):
                            urls = weights.rank_sources(entry["size"], entry["digest"], self.stop, urls, event=tracker.event)
                            # A protocol mismatch is evidence about this file,
                            # not every file at that provider's pinned revision.
                            # Keep all proven-equivalent providers eligible for
                            # later files, placing the probed survivors first.
                            ranked = list(urls) + [source for source in ranked if source not in urls]
                            probed = True
                        if self.stop.is_set():
                            break
                        verified_stamp = weights.transfer(final, entry["size"], entry["digest"], self.stop,
                                                          tracker.progress, urls, algorithm=entry["algorithm"],
                                                          event=tracker.event, partial_path=part, local_only=verify_only)
                        if self.stop.is_set():
                            break
                        if verified_stamp is None:
                            raise ValueError("没有得到已校验文件的完整状态，请重试。")
                        verified_stamps[entry["path"]] = verified_stamp
                        tracker.finish()
                    else:
                        confirmed = self.save(parent, plan, folder, finished=True, expected_stamps=verified_stamps)
                        outcome = dict(status="ready")
        except HTTPError as exc:
            outcome = dict(status="error", error=f"下载来源返回 HTTP {exc.code}，请稍后继续。")
        except (URLError, HTTPException, TimeoutError, ConnectionError, weights.TransferInterrupted):
            outcome = dict(status="error", error="网络下载中断，已保留进度，请稍后继续。")
        except OSError:
            outcome = dict(status="error", error="请检查磁盘、目录权限或其他下载任务。")
        except ValueError as exc:
            prefix = f"{entry['path']}： " if entry is not None else ""
            outcome = dict(status="error", error=(prefix + str(exc))[:500])
        except Exception:
            # An unexpected transport error must not leave a phantom running job.
            outcome = dict(status="error", error="下载发生意外错误，请重新检查模型和来源。")
        try:
            info, _ = inspect(parent, plan)
            info.update(retained_known=True, present=info["done"])
            if outcome["status"] == "ready" and (_incomplete(info) or confirmed != stamps(Path(info["folder"]), plan)):
                outcome = dict(status="error", error="保存目录或文件已改变，请重新核对。")
        except (OSError, ValueError):
            info = dict(retained_known=False)
            if outcome["status"] == "ready":
                outcome = dict(status="error", error="保存目录或文件已改变，请重新核对。")
        verified = tracker.verified if tracker is not None else 0
        if not info["retained_known"] or (tracker and verified == tracker.total and outcome["status"] == "error"):
            # No complete-set confirmation survives an uncertain post-save check.
            verified = 0
        with self.lock:
            self.state.update(info, **outcome, verified=verified, hashed=verified, bytes_s=0, network_bytes_s=0,
                              verify_bytes_s=0, eta_seconds=None, retry_in_seconds=0)
