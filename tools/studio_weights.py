"""Install the two GGUF shards used for the Qwen4 preview. No Hub client required."""
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import shutil
from threading import Event, Lock, Thread
from time import monotonic, time_ns
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

if __package__:
    from .local_lock import exclusive
else:
    from local_lock import exclusive

REPO = "unsloth/Qwen4-35B-A3B-GGUF"
REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
DEFAULT_SOURCE = "huggingface"
# Both revisions contain identical shards. Upstream replaced shard 1 without renaming it.
SOURCES = {
    "huggingface": ("Hugging Face", REVISION),
    "modelscope": ("ModelScope", "0cf55b45d14d0748b18b60b317acef3f8acf6091"),
}
FOLDER = "Qwen4-35B-A3B-UD-Q6_K_XL"
SHARDS = (
    (FOLDER + "-00001-of-00002.gguf", 30450999392, "078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d"),
    (FOLDER + "-00002-of-00002.gguf", 21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
)
BLOCK = 1 << 20


def selected_source(data):
    source = data.get("source", DEFAULT_SOURCE)
    if not isinstance(source, str) or source not in SOURCES:
        raise ValueError("请选择有效的下载来源。")
    return source


def shard_url(source, name):
    _, revision = SOURCES[source]
    path = f"UD-Q6_K_XL/{name}"
    if source == "modelscope":
        query = urlencode({"Revision": revision, "FilePath": path})
        return f"https://modelscope.cn/api/v1/models/{REPO}/repo?{query}"
    return f"https://huggingface.co/{REPO}/resolve/{revision}/{path}"


def target(parent):
    if not isinstance(parent, str) or not Path(parent).is_absolute() or parent.replace("\\", "/").startswith("//"):
        raise ValueError("请指定本机的绝对目录。")
    base = Path(parent).resolve()
    return base if base.name == FOLDER else base / FOLDER


def partial(path):
    return path.with_suffix(".gguf.part")


def inspect(folder):
    present = 0
    for name, size, _ in SHARDS:
        final = folder / name
        tmp = partial(final)
        if final.is_symlink() or tmp.is_symlink():
            raise ValueError("目标文件是链接，请改选其他目录。")
        if final.exists():
            if not final.is_file() or final.stat().st_size != size:
                raise ValueError(f"已有同名文件大小不符，已保留。请换一个目录。{name}")
            present += size
        elif tmp.exists():
            if not tmp.is_file() or tmp.stat().st_size > size or tmp.stat().st_nlink > 1:
                raise ValueError(f"临时文件异常，请检查 {tmp.name}。")
            present += tmp.stat().st_size
    root = next((p for p in (folder, *folder.parents) if p.exists()), None)
    if root is None or not root.is_dir():
        raise ValueError("请选择文件夹。")
    total = sum(size for _, size, _ in SHARDS)
    return dict(folder=str(folder), free=shutil.disk_usage(root).free, required=total-present, total=total)


def fetch(path, size, digest, stop, progress, source=DEFAULT_SOURCE):
    tmp = partial(path)
    local = path if path.exists() else tmp
    sha = hashlib.sha256()
    done = 0
    if local.exists():
        with local.open("rb") as stream:
            while not stop.is_set() and (chunk := stream.read(BLOCK)):
                sha.update(chunk)
                done += len(chunk)
                progress("校验本地数据", done)
    if done < size and not stop.is_set():
        if local == path:
            raise ValueError("校验期间本机文件已改变，请重试。")
        progress("正在连接", done)
        url = shard_url(source, path.name)
        headers = {"Range": f"bytes={done}-"} if done else {}
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            expected = f"bytes {done}-{size-1}/{size}"
            if response.status == 206:
                if response.headers.get("Content-Range") != expected:
                    raise ValueError("续传位置不匹配，已保留下载进度。")
            elif done or response.status != 200:
                raise ValueError("当前网络未返回所需文件片段，请切换网络后继续。")
            if int(response.headers.get("Content-Length", size-done)) != size-done:
                raise ValueError("服务器返回的文件大小与固定版本不符。")
            linked = response.headers.get("X-Linked-ETag")
            if source == "modelscope" and linked and linked.strip('"') != digest:
                raise ValueError("ModelScope 返回的 SHA-256 与固定版本不符，已保留下载进度。")
            with tmp.open("ab" if done else "wb") as out:
                if out.tell() != done:
                    raise ValueError("临时文件已被其他任务更新，请停止重复下载后继续。")
                while done < size and not stop.is_set():
                    chunk = response.read(min(BLOCK, size-done))
                    if not chunk:
                        raise OSError("下载中断，可继续下载。")
                    out.write(chunk)
                    sha.update(chunk)
                    done += len(chunk)
                    progress("下载并校验", done)
    if stop.is_set():
        return
    if done != size or sha.hexdigest() != digest:
        if local == tmp:
            damaged = tmp.with_suffix(".bad")
            if damaged.exists():
                damaged = tmp.with_suffix(f".{time_ns()}.bad")
            tmp.rename(damaged)
            raise ValueError(f"SHA-256 不匹配，已隔离为 {damaged.name}。请检查磁盘和网络后重试。")
        raise ValueError(f"SHA-256 不匹配，未覆盖 {local.name}。请另选目录。")
    if local == tmp:
        if os.name == "nt":
            tmp.rename(path)  # Windows refuses to replace another writer's final file.
        else:
            os.link(tmp, path)
            tmp.unlink()


class Download:
    def __init__(self, root):
        self.record = root / "qwen4-download.json"
        self.lock, self.stop = Lock(), Event()
        self.worker = None
        self.state = dict(status="idle", source=DEFAULT_SOURCE, parent=str(Path.home() / "Models"),
                          total=sum(s for _, s, _ in SHARDS))
        try:
            saved = json.loads(self.record.read_text(encoding="utf-8"))
            folder = target(saved["parent"])
            source = selected_source(saved)
            self.state.update(status="paused", source=source, parent=saved["parent"], folder=str(folder))
            if (saved.get("revision") == SOURCES[source][1] and saved.get("stamps")
                    and saved["stamps"] == self.stamps(folder)):
                self.state.update(status="ready")
        except (OSError, TypeError, KeyError, ValueError):
            pass

    @staticmethod
    def stamps(folder):
        entries = [(folder / name).stat() for name, _, _ in SHARDS]
        return [[s.st_size, s.st_mtime_ns] for s in entries]

    def _snapshot(self):
        return dict(self.state, sources={key: label for key, (label, _) in SOURCES.items()})

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def control(self, data):
        source = selected_source(data)
        if data.get("mode") == "inspect":
            return inspect(target(data.get("parent")))
        with self.lock:
            running = self.worker and self.worker.is_alive()
            if data.get("mode") == "pause":
                if running and self.state["status"] == "running":
                    self.stop.set()
                    self.state.update(status="pausing")
            elif data.get("mode") == "start":
                if running:
                    raise ValueError("已有下载任务。")
                parent = data.get("parent")
                folder = target(parent)
                info = inspect(folder)
                if info["required"] > info["free"]:
                    raise ValueError("磁盘可用空间不足，请更换下载目录。")
                self.stop.clear()
                self.state = dict(info, status="running", source=source, parent=parent, done=0, phase="准备下载")
                self.worker = Thread(target=self.run, args=(folder,), daemon=True)
                self.worker.start()
            else:
                raise ValueError("未知下载操作。")
            return self._snapshot()

    def save(self, folder, finished=False):
        source = self.state["source"]
        receipt = dict(parent=self.state["parent"], source=source, revision=SOURCES[source][1])
        if finished:
            receipt["stamps"] = self.stamps(folder)
        self.record.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.record.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(receipt, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.record)

    def run(self, folder):
        source = self.state["source"]
        base = 0
        last = speed = 0
        sample = None

        def progress(phase, count):
            nonlocal last, sample, speed
            now = monotonic()
            if now-last < 0.2 and count != size:
                return
            if sample is None or sample[0] != phase:
                speed = 0
                sample = (phase, now, count)
            elif now-sample[1] >= 1:
                speed = (count-sample[2]) / (now-sample[1])
                sample = (phase, now, count)
            with self.lock:
                self.state.update(done=base+count, phase=f"{phase} · {index}/{len(SHARDS)}", bytes_s=speed)
            last = now

        try:
            with exclusive(folder, ".ae-download.lock"):
                self.save(folder)
                for index, (name, size, digest) in enumerate(SHARDS, 1):
                    sample = None
                    fetch(folder / name, size, digest, self.stop, progress, source)
                    if self.stop.is_set():
                        break
                    base += size
                else:
                    self.save(folder, True)
            outcome = dict(status="ready" if base == self.state["total"] else "paused")
        except HTTPError as exc:
            outcome = dict(status="error", error=f"{SOURCES[source][0]} 返回 HTTP {exc.code}，请稍后继续或切换来源。")
        except (URLError, HTTPException, TimeoutError, ConnectionError) as exc:
            outcome = dict(status="error", error=f"下载中断，请检查网络后继续。{exc}")
        except OSError as exc:
            busy = isinstance(exc, BlockingIOError) or getattr(exc, "winerror", None) == 33
            message = "另一工作台正在使用这个下载目录。" if busy else f"请检查目录权限、磁盘空间和其他下载任务。{exc}"
            outcome = dict(status="error", error=message)
        except ValueError as exc:
            outcome = dict(status="error", error=str(exc))
        with self.lock:
            self.state.update(outcome)
