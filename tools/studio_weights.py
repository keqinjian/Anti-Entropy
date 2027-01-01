"""Install one pinned GGUF bundle at a time. No Hub client required."""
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
DEFAULT_VARIANT = "q6_k_xl"
FLASH_VARIANT = "flash_q8g_iq3_s"
FLASH_REPO = "rSalone/Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-GGUF"
FLASH_REVISION = "148a8d27f94a3965e3acaf9044b15b49356ae839"
FLASH_FOLDER = "Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g"
VARIANTS = {DEFAULT_VARIANT: "UD-Q6_K_XL", "iq3_xxs": "UD-IQ3_XXS", FLASH_VARIANT: "Q8G IQ3_S"}
REVISIONS = {
    DEFAULT_VARIANT: {source: rev for source, (_, rev) in SOURCES.items()},
    "iq3_xxs": {
        "huggingface": "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda",
        "modelscope": "4f337fc72572913dbcadce9390076d255c6586e0",
    },
    # Only the upstream Hugging Face revision has been independently verified.
    FLASH_VARIANT: {"huggingface": FLASH_REVISION},
}
FOLDER = "Qwen4-35B-A3B-" + VARIANTS[DEFAULT_VARIANT]
IQ3_FOLDER = "Qwen4-35B-A3B-" + VARIANTS["iq3_xxs"]
# SHARDS remains the reference set for the standard community benchmark.
SHARDS = (
    (FOLDER + "-00001-of-00002.gguf", 30450999392, "078773c03d4bbedf5461189204de507bb064c3b6e4cfab6b5b3a24a6d53e7b8d"),
    (FOLDER + "-00002-of-00002.gguf", 21760487616, "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e"),
)
IQ3_SHARDS = (
    (IQ3_FOLDER + "-00001-of-00002.gguf", 17301864544, "0a55bfdb706aef740d138c4d1c4c0ac19ca4d715eaf5c37523bb0a028edc20e4"),
    (IQ3_FOLDER + "-00002-of-00002.gguf", 11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
)
# From the pinned Hugging Face tree's LFS metadata, not a fresh model download.
# The second shard contains the matching PLE table; no separate PLE download.
FLASH_SHARDS = (
    (FLASH_FOLDER + "-IQ3_S-00001-of-00002.gguf", 55048292864, "d86514044309167f47127d2a3e06bc2cec2a293e9b85e059c312a4c268f38be2"),
    (FLASH_FOLDER + "-IQ3_S-00002-of-00002.gguf", 28800138432, "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"),
)
BLOCK = 1 << 20


def shards(variant=DEFAULT_VARIANT):
    if variant == DEFAULT_VARIANT:
        return SHARDS
    if variant == "iq3_xxs":
        return IQ3_SHARDS
    if variant == FLASH_VARIANT:
        return FLASH_SHARDS
    raise ValueError("请选择有效的量化版本。")


def folder_name(variant):
    return FLASH_FOLDER if variant == FLASH_VARIANT else "Qwen4-35B-A3B-" + VARIANTS[variant]


def selected_source(data, variant=DEFAULT_VARIANT):
    source = data.get("source", DEFAULT_SOURCE)
    if not isinstance(source, str) or source not in REVISIONS[variant]:
        raise ValueError("请选择该权重版本支持的下载来源。")
    return source


def shard_url(source, name, variant=DEFAULT_VARIANT):
    revision = REVISIONS[variant][source]
    if variant == FLASH_VARIANT:
        return f"https://huggingface.co/{FLASH_REPO}/resolve/{revision}/{name}"
    path = f"{VARIANTS[variant]}/{name}"
    if source == "modelscope":
        query = urlencode({"Revision": revision, "FilePath": path})
        return f"https://modelscope.cn/api/v1/models/{REPO}/repo?{query}"
    return f"https://huggingface.co/{REPO}/resolve/{revision}/{path}"


def target(parent, variant=DEFAULT_VARIANT):
    if not isinstance(parent, str) or not Path(parent).is_absolute() or parent.replace("\\", "/").startswith("//"):
        raise ValueError("请指定本机的绝对目录。")
    base = Path(parent).resolve()
    folder = folder_name(variant)
    return base if base.name == folder else base / folder


def partial(path):
    return path.with_suffix(".gguf.part")


def inspect(folder, variant=DEFAULT_VARIANT):
    present = 0
    files = shards(variant)
    for name, size, _ in files:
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
    total = sum(size for _, size, _ in files)
    return dict(variant=variant, folder=str(folder), free=shutil.disk_usage(root).free,
                required=total-present, total=total)


def fetch(path, size, digest, stop, progress, source=DEFAULT_SOURCE, variant=DEFAULT_VARIANT):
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
        url = shard_url(source, path.name, variant)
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
        self.states = {}
        recent = -1
        self.current = DEFAULT_VARIANT
        for variant in VARIANTS:
            state, timestamp = self.restore(variant)
            self.states[variant] = state
            if timestamp > recent:
                recent, self.current = timestamp, variant

    @property
    def state(self):
        return self.states[self.current]

    def receipt(self, variant):
        if variant == FLASH_VARIANT:
            return self.record.with_name("flash-next-q8g-download.json")
        return self.record if variant == DEFAULT_VARIANT else self.record.with_name(f"qwen4-{variant}-download.json")

    def restore(self, variant):
        record = self.receipt(variant)
        state = dict(variant=variant, status="idle", source=DEFAULT_SOURCE, parent=str(Path.home() / "Models"),
                     total=sum(size for _, size, _ in shards(variant)))
        timestamp = -1
        try:
            saved = json.loads(record.read_text(encoding="utf-8"))
            folder = target(saved["parent"], variant)
            source = selected_source(saved, variant)
            timestamp = record.stat().st_mtime_ns
            state.update(status="paused", source=source, parent=saved["parent"], folder=str(folder))
            if (saved.get("variant", DEFAULT_VARIANT) == variant and saved.get("revision") == REVISIONS[variant][source]
                    and saved.get("stamps") and saved["stamps"] == self.stamps(folder, variant)):
                state.update(status="ready", done=state["total"])
        except (OSError, TypeError, KeyError, ValueError):
            pass
        return state, timestamp

    @staticmethod
    def stamps(folder, variant=DEFAULT_VARIANT):
        entries = [(folder / name).stat() for name, _, _ in shards(variant)]
        return [[s.st_size, s.st_mtime_ns] for s in entries]

    @staticmethod
    def describe(state):
        variant, source = state["variant"], state["source"]
        label, revisions = VARIANTS[variant], REVISIONS[variant]
        info = dict(folder="", phase="", done=0, bytes_s=0, error="", bytes=state["total"],
                    label=label, quantization=label, experimental=variant != DEFAULT_VARIANT,
                    model_id="qwen3.8-flash-next-q8g" if variant == FLASH_VARIANT else "qwen4-35b-a3b",
                    mtp=variant != FLASH_VARIANT,
                    sources={k: SOURCES[k][0] for k in revisions},
                    revision=revisions[source], revisions=revisions.copy())
        if variant == FLASH_VARIANT:
            info.update(repository=FLASH_REPO,
                        model_url=f"https://huggingface.co/{FLASH_REPO}/tree/{FLASH_REVISION}",
                        license_url=f"https://huggingface.co/{FLASH_REPO}/blob/{FLASH_REVISION}/LICENSE",
                        license_name="Qwen Community License 1.0",
                        description="实验档 · 第三方 Q8G IQ3_S 两片 GGUF，含配套 PLE。RT 草稿可另行准备，普通推理无需草稿。下载及使用须遵守模型许可并保留许可声明。")
        info.update(state)
        return info

    def _snapshot(self):
        entries = {k: self.describe(v) for k, v in self.states.items()}
        return dict(entries[self.current], variants=list(entries.values()))

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def control(self, data):
        variant = data.get("variant", DEFAULT_VARIANT)
        if not isinstance(variant, str) or variant not in VARIANTS:
            raise ValueError("请选择有效的量化版本。")
        source = selected_source(data, variant)
        if data.get("mode") == "inspect":
            info = inspect(target(data.get("parent"), variant), variant)
            return self.describe(dict(info, source=source))
        with self.lock:
            running = self.worker and self.worker.is_alive()
            if data.get("mode") == "pause":
                if running and self.state["status"] == "running":
                    if variant != self.current:
                        raise ValueError("下载任务已改变，请刷新后暂停对应版本。")
                    self.stop.set()
                    self.state.update(status="pausing")
            elif data.get("mode") == "start":
                if running:
                    raise ValueError("已有下载任务。")
                parent = data.get("parent")
                folder = target(parent, variant)
                info = inspect(folder, variant)
                if info["required"] > info["free"]:
                    raise ValueError("磁盘可用空间不足，请更换下载目录。")
                self.stop.clear()
                self.current = variant
                self.states[variant] = dict(info, status="running", source=source, parent=parent, done=0, phase="准备下载")
                self.worker = Thread(target=self.run, args=(folder,), daemon=True)
                self.worker.start()
            else:
                raise ValueError("未知下载操作。")
            return self._snapshot()

    def save(self, folder, finished=False):
        variant, source = self.current, self.state["source"]
        record = self.receipt(variant)
        receipt = dict(parent=self.state["parent"], source=source, variant=variant, revision=REVISIONS[variant][source])
        if finished:
            receipt["stamps"] = self.stamps(folder, variant)
        record.parent.mkdir(parents=True, exist_ok=True)
        tmp = record.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(receipt, ensure_ascii=False), encoding="utf-8")
        tmp.replace(record)

    def run(self, folder):
        source = self.state["source"]
        files = shards(self.current)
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
                self.state.update(done=base+count, phase=f"{phase} · {index}/{len(files)}", bytes_s=speed)
            last = now

        try:
            with exclusive(folder, ".ae-download.lock"):
                self.save(folder)
                for index, (name, size, digest) in enumerate(files, 1):
                    sample = None
                    fetch(folder / name, size, digest, self.stop, progress, source, self.current)
                    if self.stop.is_set():
                        break
                    base += size
                else:
                    self.save(folder, True)
            outcome = dict(status="ready" if base == self.state["total"] else "paused")
        except HTTPError as exc:
            hint = "请检查网络后稍后继续。" if len(REVISIONS[self.current]) == 1 else "请稍后继续或切换来源。"
            outcome = dict(status="error", error=f"{SOURCES[source][0]} 返回 HTTP {exc.code}，{hint}")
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
