"""Install one pinned GGUF bundle at a time. No Hub client required."""
from email.utils import parsedate_to_datetime
import hashlib
from http.client import HTTPException
import json
import os
import re
from pathlib import Path
import shutil
import stat
from threading import Event, Lock, Thread
from time import monotonic, time, time_ns
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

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
AUTO_SOURCE = "auto"
PROBE_BYTES = 1 << 20
PROBE_TIMEOUT = 8
TRANSFER_TIMEOUT = 10
ATTEMPTS = 3
_WINDOWS_FILE_STAMPS = os.name == "nt"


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
    if not isinstance(source, str) or (source not in REVISIONS[variant] and
                                      not (source == AUTO_SOURCE and len(REVISIONS[variant]) > 1)):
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
    if (not isinstance(parent, str) or "\0" in parent or not Path(parent).is_absolute()
            or parent.replace("\\", "/").startswith("//")):
        raise ValueError("请指定本机的绝对目录。")
    try:
        base = Path(parent).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError("无法解析保存目录，请重新选择。") from exc
    folder = folder_name(variant)
    return base if base.name == folder else base / folder


def partial(path):
    return path.with_name(path.name + ".part")


def inspect(folder, variant=DEFAULT_VARIANT):
    present = 0
    files = shards(variant)
    for name, size, _ in files:
        final = folder / name
        _, count = _existing_size(final, partial(final), size)
        present += count
    root = next((p for p in (folder, *folder.parents) if p.exists()), None)
    if root is None or not root.is_dir():
        raise ValueError("请选择文件夹。")
    total = sum(size for _, size, _ in files)
    return dict(variant=variant, folder=str(folder), free=shutil.disk_usage(root).free,
                required=total-present, total=total, present=present, retained_known=True)


class ResponseMismatch(ValueError):
    """The response cannot safely contribute bytes to this file."""


class TransferInterrupted(OSError):
    """Only a network read failure is retryable; disk errors are not."""


# Hugging Face documents its download CDN domain suffixes at
# https://huggingface.co/docs/hub/en/models-downloading (including HF Xet).
# ModelScope serves file redirects under its own modelscope.cn CDN domain.
_DOWNLOAD_DOMAINS = {
    "huggingface.co": ("huggingface.co", "hf.co"),
    "modelscope.cn": ("modelscope.cn",),
}


def _trusted_download_url(url, domains):
    try:
        parts = urlsplit(url)
        host = parts.hostname
        return (parts.scheme == "https" and host is not None and
                parts.username is None and parts.password is None and parts.port in (None, 443) and
                any(host == domain or host.endswith("." + domain) for domain in domains))
    except ValueError:
        return False


class _DownloadRedirect(HTTPRedirectHandler):
    def __init__(self, domains):
        self.domains = domains

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _trusted_download_url(newurl, self.domains):
            if fp is not None:
                fp.close()
            raise ResponseMismatch("下载源返回了不受信任的重定向，已保留下载进度。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def urlopen(request, timeout):
    """Only public Hub origins may initiate transfers; HTTPS CDN redirects
    stay within the chosen provider. Tests inject their own loopback opener.
    """
    try:
        origin = urlsplit(request.full_url).hostname
    except ValueError:
        origin = None
    domains = _DOWNLOAD_DOMAINS.get(origin)
    if not domains or not _trusted_download_url(request.full_url, (origin,)):
        raise ResponseMismatch("请选择受支持的 HTTPS 下载来源。")
    return build_opener(_DownloadRedirect(domains)).open(request, timeout=timeout)


def _emit(event, **fields):
    if event is not None:
        event(fields)


def _validate_digest(digest, algorithm, sources):
    length = {"sha256": 64, "git-sha1": 40}.get(algorithm)
    if length is None or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{%d}" % length, digest):
        raise ValueError("需要有效的文件完整性校验值。")
    if not sources or (len(sources) > 1 and algorithm != "sha256"):
        raise ValueError("只有具有相同 SHA-256 的来源才可自动切换。")


def _response_range(response, start, end, size, digest, source, algorithm):
    if response.status == 206:
        expected = f"bytes {start}-{end}/{size}"
        if response.headers.get("Content-Range") != expected:
            raise ResponseMismatch("续传位置不匹配，已保留下载进度。")
    elif start != 0 or end != size - 1 or response.status != 200:
        raise ResponseMismatch("当前网络未返回所需文件片段，请切换网络后继续。")
    if response.headers.get("Content-Encoding", "identity").lower() != "identity":
        raise ResponseMismatch("服务器返回了编码后的数据，无法安全续传。")
    length = response.headers.get("Content-Length")
    try:
        if length is not None and int(length) != end - start + 1:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ResponseMismatch("服务器返回的文件大小与固定版本不符。") from exc
    linked = response.headers.get("X-Linked-ETag")
    if linked and algorithm == "sha256":
        # CDN ETags need not be a content hash. Only a recognizable linked
        # SHA-256 is evidence of an identity conflict; the complete content
        # is always checked against the pinned digest before publication.
        value = linked.strip('"').lower()
        if re.fullmatch(r"[0-9a-f]{64}", value) and value != digest:
            raise ResponseMismatch("服务器返回的 SHA-256 与固定版本不符，已保留下载进度。")


def _read(response, amount):
    # read1 returns already available bytes rather than waiting for an entire
    # large block. This keeps pause/progress responsive on slow connections.
    try:
        return getattr(response, "read1", response.read)(amount)
    except (HTTPException, OSError) as exc:
        raise TransferInterrupted("网络读取失败，可继续下载。") from exc


def rank_sources(size, digest, stop, sources, event=None):
    """Rank already-known identical sources using bounded prefix transfers.

    Failed probes do not prove unavailability: keep those sources as fallback,
    except an explicit mismatched identity/range. Never persist probe bytes.
    """
    _validate_digest(digest, "sha256", sources)
    if stop.is_set():
        return {}
    if len(sources) == 1 or size <= 0:
        return dict(sources)
    count = min(size, PROBE_BYTES)
    probes = []
    ranked = []
    for source, url in sources.items():
        if stop.is_set():
            break
        start = monotonic()
        _emit(event, phase_kind="probe", active_source=source, probes=list(probes))
        got, status = 0, "unavailable"
        try:
            request = Request(url, headers={"Range": f"bytes=0-{count-1}", "Accept-Encoding": "identity"})
            with urlopen(request, timeout=PROBE_TIMEOUT) as response:
                # A server ignoring Range can still provide a fresh file. It
                # ranks behind a real range-capable server, and the actual
                # transfer will refuse to append an ignored Range response.
                ignored_range = response.status == 200 and count < size
                _response_range(response, 0, size - 1 if ignored_range else count - 1, size, digest, source, "sha256")
                while got < count and not stop.is_set() and monotonic() - start < PROBE_TIMEOUT:
                    chunk = _read(response, min(BLOCK, count - got))
                    if not chunk:
                        break
                    if len(chunk) > count-got:
                        raise ResponseMismatch("测速响应的文件范围不符。")
                    got += len(chunk)
                if ignored_range:
                    status = "no_range"
                elif got == count:
                    status = "ok"
                elif got:
                    status = "partial"
        except ResponseMismatch:
            status = "mismatch"
        except HTTPError as exc:
            exc.close()
        except (URLError, HTTPException, OSError):
            pass
        elapsed = max(monotonic() - start, 0.001)
        speed = got / elapsed
        probes.append(dict(source=source, status=status, bytes_s=speed, elapsed_seconds=elapsed))
        _emit(event, phase_kind="probe", active_source=source, probes=list(probes))
        if status != "mismatch":
            priority = {"ok": 3, "partial": 2, "no_range": 1, "unavailable": 0}[status]
            ranked.append((priority, speed, source))
    if stop.is_set():
        return {}
    if not ranked:
        raise ResponseMismatch("可用镜像均未返回正确的文件片段，请手动选择来源后重试。")
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    best_priority, best_rate, best_source = ranked[0]
    _emit(event, phase_kind="probe", active_source=best_source, probes=list(probes),
          probe_reason=("按测速结果排序" if best_priority >= 2 and best_rate > 0
                        else "未取得可用的范围测速结果，按候选来源尝试"))
    return {source: sources[source] for _, _, source in ranked}


def _path_file_info(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) &
            getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)):
        raise ValueError("目标文件是链接，请改选其他目录。")
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"目标不是普通文件：{path.name}")
    return info


def file_stamp(path):
    """Canonical ordinary-file identity, with Windows ctime from a handle.

    Windows Python can expose creation time in stat(path)/lstat(path) and
    change time in fstat(fd) (CPython #157671). Check the pathname for links
    and type, then compare handle stamps with other handle stamps; do not drop
    ctime from receipt or transfer integrity checks.
    """
    info = _path_file_info(path)
    if info is None or not _WINDOWS_FILE_STAMPS:
        return info
    changed = "校验期间本机文件已改变，已保留。请重新校验。"
    try:
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            # Preserve the pathname's ordinary-file checks and check fields
            # that do not use different Windows ctime definitions. Some
            # filesystems return zero for unavailable identity fields.
            if (not stat.S_ISREG(opened.st_mode) or
                    (info.st_size, info.st_mtime_ns) != (opened.st_size, opened.st_mtime_ns) or
                    any(getattr(info, field) and getattr(opened, field) and
                        getattr(info, field) != getattr(opened, field)
                        for field in ("st_dev", "st_ino", "st_nlink")) or
                    _fingerprint(_path_file_info(path)) != _fingerprint(info)):
                raise ValueError(changed)
            return opened
    except FileNotFoundError as exc:
        raise ValueError(changed) from exc


def _fingerprint(stamp):
    return None if stamp is None else (
        stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_dev, stamp.st_ino, stamp.st_nlink)


def _existing_size(path, tmp, size):
    final = file_stamp(path)
    if final is not None:
        if final.st_size != size:
            raise ValueError(f"已有同名文件大小不符，已保留。{path.name}")
        # A crash between link() and unlink() can leave a second name for the
        # published file. Never access an irrelevant partial when final exists.
        return path, final.st_size
    staged = file_stamp(tmp)
    if staged is not None and (staged.st_nlink != 1 or staged.st_size > size):
        raise ValueError(f"临时文件异常，请检查 {tmp.name}。")
    return tmp, staged.st_size if staged is not None else 0


def _retryable(exc):
    return not isinstance(exc, HTTPError) or exc.code in (408, 429, 500, 502, 503, 504)


def _retry_delay(exc, attempt):
    if isinstance(exc, ResponseMismatch) or not _retryable(exc):
        return None
    delay = 0.5 * 2**(attempt - 1)
    if isinstance(exc, HTTPError):
        header = exc.headers.get("Retry-After", "").strip() if exc.headers else ""
        if header.isdigit():
            seconds = header.lstrip("0") or "0"
            # Do not sleep indefinitely or retry earlier than instructed.
            if len(seconds) > 2:
                return None
            delay = max(delay, int(seconds))
        elif header:
            try:
                wait = parsedate_to_datetime(header).timestamp() - time()
                delay = max(delay, wait)
            except (ValueError, OverflowError, TypeError, OSError):
                pass
    return delay if delay <= 30 else None


def _retry_reason(exc):
    if isinstance(exc, HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, ResponseMismatch):
        return str(exc)
    return "网络中断"


def transfer(path, size, digest, stop, progress, sources, *, algorithm="sha256",
             attempts=None, event=None, partial_path=None, local_only=False):
    """Download and verify one immutable file from preapproved URL candidates.

    The caller owns the directory lease and source/manifest validation.
    An explicit one-source selection never switches sites. Retry only
    connection/read errors; protocol mismatches may skip to a verified mirror.
    No file is published until its content matches the supplied digest.
    Return the verified final file stamp, or None on pause. Bundle receipts
    must compare these stamps, not resample file identities after other files
    have downloaded. local_only requires a complete existing file and will
    never request network bytes.
    """
    if attempts is None:
        attempts = 2 if len(sources) > 1 else ATTEMPTS
    if type(size) is not int or size < 0 or type(attempts) is not int or not 1 <= attempts <= 5:
        raise ValueError("无效的文件大小或重试次数。")
    _validate_digest(digest, algorithm, sources)
    tmp = partial_path if partial_path is not None else partial(path)
    if tmp == path:
        raise ValueError("临时文件不能与正式文件同名。")
    local, initial = _existing_size(path, tmp, size)
    expected_stamp = _fingerprint(file_stamp(local))
    changed = "校验期间本机文件已改变，已保留。请重新校验。"
    if local_only and (initial != size or expected_stamp is None):
        raise ValueError("文件缺失，请继续下载。")
    if expected_stamp is None and (local == path or initial):
        raise ValueError(changed)
    done = initial

    def report(kind, phase, count=None, **fields):
        _emit(event, phase_kind=kind, **fields)
        progress(phase, done if count is None else count)

    def partial_unchanged():
        found = file_stamp(tmp)
        if file_stamp(path) is not None or _fingerprint(found) != expected_stamp:
            raise ValueError(changed)
        return found

    def request_once(source, url, attempt):
        nonlocal done, expected_stamp
        partial_unchanged()
        report("connect", "正在连接", active_source=source, attempt=attempt,
               max_attempts=attempts, retry_in_seconds=0, retry_reason="")
        headers = {"Accept-Encoding": "identity"}
        if done:
            headers["Range"] = f"bytes={done}-"
        try:
            response = urlopen(Request(url, headers=headers), timeout=TRANSFER_TIMEOUT)
        except (HTTPError, URLError, HTTPException, OSError, ResponseMismatch) as exc:
            return exc
        with response:
            try:
                _response_range(response, done, size-1, size, digest, source, algorithm)
            except ResponseMismatch as exc:
                return exc
            if stop.is_set():
                return None
            # Opening/writing are deliberately outside network retry handlers:
            # a full disk or bad destination must not trigger a network retry.
            listed = partial_unchanged()
            failure = None
            with tmp.open("ab" if listed is not None else "xb") as out:
                opened = os.fstat(out.fileno())
                if (out.tell() != done or opened.st_size != done or opened.st_nlink != 1 or
                        not stat.S_ISREG(opened.st_mode) or
                        (listed is not None and _fingerprint(opened) != expected_stamp) or
                        _fingerprint(file_stamp(tmp)) != _fingerprint(opened)):
                    raise ValueError(changed)
                report("download", "正在下载", active_source=source,
                       attempt=attempt, max_attempts=attempts)
                while done < size and not stop.is_set():
                    try:
                        chunk = _read(response, min(BLOCK, size-done))
                    except TransferInterrupted as exc:
                        failure = exc
                        break
                    if not chunk:
                        failure = TransferInterrupted("下载中断，可继续下载。")
                        break
                    if len(chunk) > size-done:
                        raise ResponseMismatch("服务器返回的文件大小与固定版本不符。")
                    out.write(chunk)
                    done += len(chunk)
                    progress("正在下载", done)
                # Without Content-Length, inspect a potential overlong body.
                # Never append beyond the manifest size.
                if done == size and not stop.is_set() and response.headers.get("Content-Length") is None:
                    try:
                        extra = _read(response, 1)
                    except TransferInterrupted:
                        extra = b""  # expected bytes still require final digest verification
                    if extra:
                        raise ResponseMismatch("服务器返回了额外数据，已保留下载进度。")
            # Track the exact retained file across network retries. Do not
            # append to a local file that changed outside this download.
            actual = file_stamp(tmp)
            if (actual is None or (actual.st_dev, actual.st_ino) != (opened.st_dev, opened.st_ino)
                    or actual.st_size != done or actual.st_nlink != 1):
                raise ValueError(changed)
            expected_stamp = _fingerprint(actual)
        return failure

    if done < size and not stop.is_set():
        if local == path:
            raise ValueError("校验期间本机文件已改变，请重试。")
        failure = None
        for source_index, (source, url) in enumerate(sources.items()):
            if stop.is_set() or done == size:
                break
            for attempt in range(1, attempts + 1):
                if stop.is_set() or done == size:
                    break
                network_failure = request_once(source, url, attempt)
                if stop.is_set():
                    if isinstance(network_failure, HTTPError):
                        network_failure.close()
                    return
                if done == size:
                    break
                failure = network_failure or TransferInterrupted("下载中断，可继续下载。")
                # Close HTTPError bodies as well as successful response streams.
                if isinstance(failure, HTTPError):
                    failure.close()
                delay = _retry_delay(failure, attempt)
                if attempt < attempts and delay is not None:
                    report("retry", "等待重试", active_source=source, attempt=attempt,
                           max_attempts=attempts, retry_in_seconds=delay, retry_reason=_retry_reason(failure))
                    if stop.wait(delay):
                        return
                    continue
                if source_index + 1 < len(sources):
                    report("retry", "切换下载源", active_source=source, attempt=attempt,
                           max_attempts=attempts, retry_in_seconds=0, retry_reason=_retry_reason(failure))
                break
        if done != size and not stop.is_set():
            raise failure or TransferInterrupted("下载中断，可继续下载。")
    if stop.is_set():
        return
    # Empty files still require the manifest hash and an ordinary local file.
    if size == 0 and expected_stamp is None:
        with tmp.open("xb"):
            pass
        expected_stamp = _fingerprint(file_stamp(tmp))
    # Hash the actual file on disk once, after all bytes have been retained.
    # This catches disk/other-writer changes to any part of the file, unlike
    # hashing only received network chunks. A resumed partial can start its
    # network request immediately and never needs a redundant prefix pass.
    verified_file = file_stamp(local)
    if (_fingerprint(verified_file) != expected_stamp or verified_file is None
            or verified_file.st_size != size):
        raise ValueError(changed)
    sha = hashlib.sha256() if algorithm == "sha256" else hashlib.sha1(usedforsecurity=False)
    if algorithm == "git-sha1":
        sha.update(f"blob {size}\0".encode("ascii"))
    hashed = 0
    report("verify", "校验本地数据", 0)
    if stop.is_set():
        return
    with local.open("rb") as stream:
        if _fingerprint(os.fstat(stream.fileno())) != expected_stamp:
            raise ValueError(changed)
        while not stop.is_set() and (chunk := stream.read(BLOCK)):
            if len(chunk) > size-hashed:
                raise ValueError(changed)
            sha.update(chunk)
            hashed += len(chunk)
            progress("校验本地数据", hashed)
        if stop.is_set():
            return
        if (hashed != size or _fingerprint(os.fstat(stream.fileno())) != expected_stamp or
                _fingerprint(file_stamp(local)) != expected_stamp):
            raise ValueError(changed)
    # A complete local partial is still unpublished until its digest succeeds.
    if _fingerprint(file_stamp(local)) != expected_stamp:
        raise ValueError(changed)
    if hashed != size or sha.hexdigest() != digest:
        label = "SHA-256" if algorithm == "sha256" else "Git SHA-1"
        if local == tmp:
            damaged = tmp.with_suffix(".bad")
            if damaged.exists() or damaged.is_symlink():
                damaged = tmp.with_suffix(f".{time_ns()}.bad")
            tmp.rename(damaged)
            raise ValueError(f"{label} 不匹配，已隔离为 {damaged.name}。请检查磁盘和网络后重试。")
        raise ValueError(f"{label} 不匹配，未覆盖 {local.name}。请另选目录。")
    if local == tmp:
        if os.name == "nt":
            tmp.rename(path)  # Windows refuses to replace another writer's final file.
        else:
            os.link(tmp, path)
            tmp.unlink()
        final = file_stamp(path)
        # Publication may legitimately update ctime/link count. Its content
        # identity, size and modification time must still be the hashed file.
        if (final is None or (final.st_dev, final.st_ino, final.st_size, final.st_mtime_ns) !=
                (verified_file.st_dev, verified_file.st_ino, verified_file.st_size, verified_file.st_mtime_ns)):
            raise ValueError(changed)
    else:
        final = file_stamp(path)
        if _fingerprint(final) != expected_stamp:
            raise ValueError(changed)
    return list(_fingerprint(final)[:5])


def fetch(path, size, digest, stop, progress, source=DEFAULT_SOURCE, variant=DEFAULT_VARIANT):
    """Compatibility entry point: fetch from exactly the specified source."""
    transfer(path, size, digest, stop, progress,
             {source: shard_url(source, path.name, variant)}, attempts=1)


class Progress:
    """Single-worker progress tracker shared by curated and custom bundles.

    Retained bytes include pre-existing later files. Hashed bytes are not
    digest-confirmed until finish(), which the caller invokes only after the
    transfer has published or validated a complete file. The UI reads state
    under the supplied lock; no transfer or disk operations take that lock.
    """
    def __init__(self, state, lock, total, present, file_count):
        self.state, self.lock = state, lock
        self.total, self.available, self.file_count = total, present, file_count
        self.verified = 0
        self.kind = ""
        self.sample = self.last = None
        self.speed = 0
        with lock:
            state.update(done=present, present=present, required=total-present, retained_known=True,
                         verified=0, hashed=0, file_count=file_count)

    def _reset_rate(self):
        self.sample = self.last = None
        self.speed = 0
        self.state.update(bytes_s=0, network_bytes_s=0, verify_bytes_s=0, eta_seconds=None)

    def begin(self, index, name, size, initial, keep_probes=False):
        self.index, self.name, self.size, self.initial = index, name, size, initial
        self.file_done = initial
        self.kind = "connect"
        with self.lock:
            self._reset_rate()
            if not keep_probes:
                self.state.update(probes=[], probe_reason="")
            self.state.update(file_index=index, file_name=name, file_total=size, file_done=initial,
                              file_verified=0, file_hashed=0, phase_kind="connect", phase="准备文件",
                              attempt=0, max_attempts=0, retry_in_seconds=0, retry_reason="")

    def event(self, fields):
        kind = fields.get("phase_kind", self.kind)
        title = {"probe": "正在测速", "verify": "校验本地数据", "connect": "正在连接",
                 "download": "正在下载", "retry": "等待重试"}.get(kind)
        with self.lock:
            if kind != self.kind:
                self._reset_rate()
            self.kind = kind
            self.state.update(fields)
            if title:
                self.state["phase"] = f"{title} · {self.index}/{self.file_count}"

    def progress(self, phase, count):
        now = monotonic()
        if self.kind == "verify":
            self.file_done = self.size
        else:
            self.file_done = max(self.file_done, count)
        if self.last is not None and now-self.last < 0.2 and count != self.size and count:
            return
        if self.sample is None:
            self.sample = now, count
        elif now-self.sample[0] >= 0.5:
            measured = max(0, count-self.sample[1]) / (now-self.sample[0])
            self.speed = measured if not self.speed else 0.4*measured + 0.6*self.speed
            self.sample = now, count
        retained = min(self.total, self.available + self.file_done - self.initial)
        network = self.speed if self.kind == "download" else 0
        hashed = count if self.kind == "verify" else 0
        with self.lock:
            self.state.update(done=retained, present=retained, required=self.total-retained,
                hashed=self.verified+hashed, verified=self.verified,
                file_done=self.file_done, file_hashed=hashed,
                phase=f"{phase} · {self.index}/{self.file_count}", bytes_s=network,
                network_bytes_s=network, verify_bytes_s=self.speed if self.kind == "verify" else 0,
                eta_seconds=(self.total-retained)/network if network > 0 else None)
        self.last = now

    def finish(self):
        self.verified += self.size
        self.available += self.size - self.initial
        with self.lock:
            self._reset_rate()
            self.state.update(verified=self.verified, hashed=self.verified,
                              file_verified=self.size, file_hashed=self.size, file_done=self.size,
                              done=self.available, present=self.available, required=self.total-self.available,
                              phase=f"文件校验完成 · {self.index}/{self.file_count}", retry_in_seconds=0)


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
        state = dict(variant=variant, status="idle", source=AUTO_SOURCE if len(REVISIONS[variant]) > 1 else DEFAULT_SOURCE,
                     parent=str(Path.home() / "Models"), total=sum(size for _, size, _ in shards(variant)))
        timestamp = -1
        try:
            saved = json.loads(record.read_text(encoding="utf-8"))
            folder = target(saved["parent"], variant)
            source = selected_source(saved, variant)
            active_source = saved.get("active_source", source if source != AUTO_SOURCE else DEFAULT_SOURCE)
            if active_source not in REVISIONS[variant] or (source != AUTO_SOURCE and source != active_source):
                raise ValueError
            timestamp = record.stat().st_mtime_ns
            state.update(status="paused", source=source, active_source=active_source,
                         parent=saved["parent"], folder=str(folder))
            found = inspect(folder, variant)
            state.update(found, done=found["present"])
            if (saved.get("variant", DEFAULT_VARIANT) == variant and saved.get("revision") == REVISIONS[variant][active_source]
                    and saved.get("manifest") == self.manifest(variant)
                    and saved.get("stamps") and saved["stamps"] == self.stamps(folder, variant)):
                state.update(status="ready", done=state["total"], verified=state["total"], hashed=state["total"])
        except (OSError, TypeError, KeyError, ValueError):
            pass
        return state, timestamp

    @staticmethod
    def manifest(variant=DEFAULT_VARIANT):
        return [list(entry) for entry in shards(variant)]

    @staticmethod
    def stamps(folder, variant=DEFAULT_VARIANT):
        entries = []
        for name, size, _ in shards(variant):
            path = folder / name
            stamp = file_stamp(path)
            if stamp is None or stamp.st_size != size:
                raise ValueError("权重文件已改变，请重新校验。")
            entries.append([stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns, stamp.st_dev, stamp.st_ino])
        return entries

    @staticmethod
    def describe(state):
        variant, source = state["variant"], state["source"]
        label, revisions = VARIANTS[variant], REVISIONS[variant]
        active_source = state.get("active_source", source if source != AUTO_SOURCE else None)
        sources = {k: SOURCES[k][0] for k in revisions}
        if len(revisions) > 1:
            sources = {AUTO_SOURCE: "自动选择最快源", **sources}
        info = dict(folder="", phase="", phase_kind="", done=0, verified=0, hashed=0, bytes_s=0,
                    retained_known=False,
                    network_bytes_s=0, verify_bytes_s=0, eta_seconds=None, active_source=active_source,
                    file_index=0, file_count=len(shards(variant)), file_name="", file_done=0, file_total=0,
                    file_verified=0, file_hashed=0, probes=[], probe_reason="", attempt=0, max_attempts=0, retry_in_seconds=0,
                    retry_reason="", error="", bytes=state["total"],
                    label=label, quantization=label, experimental=variant != DEFAULT_VARIANT,
                    model_id="qwen3.8-flash-next-q8g" if variant == FLASH_VARIANT else "qwen4-35b-a3b",
                    mtp=variant != FLASH_VARIANT,
                    sources=sources, revision=revisions[active_source or DEFAULT_SOURCE], revisions=revisions.copy())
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
        mode = data.get("mode")
        source = selected_source(data, variant)
        if mode == "inspect":
            info = inspect(target(data.get("parent"), variant), variant)
            return self.describe(dict(info, source=source))
        with self.lock:
            running = self.worker and self.worker.is_alive()
            if mode == "pause":
                if running and self.state["status"] == "running":
                    if variant != self.current:
                        raise ValueError("下载任务已改变，请刷新后暂停对应版本。")
                    self.stop.set()
                    self.state.update(status="pausing")
            elif mode in ("start", "verify"):
                if running:
                    raise ValueError("已有下载任务。")
                verify_only = mode == "verify"
                previous = self.states[variant]
                parent = data.get("parent", previous["parent"] if verify_only else None)
                if verify_only and "source" not in data:
                    source = selected_source({"source": previous["source"]}, variant)
                folder = None
                try:
                    folder = target(parent, variant)
                    info = inspect(folder, variant)
                except (OSError, ValueError) as exc:
                    if not verify_only or not isinstance(parent, str):
                        raise
                    self.current = variant
                    self.states[variant] = dict(variant=variant, parent=parent, source=source,
                        total=sum(size for _, size, _ in shards(variant)),
                        folder=(str(folder) if folder is not None else previous.get("folder", "")
                                if parent == previous["parent"] else ""),
                        status="error", retained_known=False,
                        error=str(exc) if isinstance(exc, ValueError) else "无法核对保存目录，请检查权限。")
                    return self._snapshot()
                if verify_only and info["required"]:
                    self.current = variant
                    self.states[variant] = dict(info, status="error", source=source, parent=parent,
                        done=info["present"], error="文件缺失，请继续下载。")
                    return self._snapshot()
                if info["required"] > info["free"]:
                    raise ValueError("磁盘可用空间不足，请更换下载目录。")
                self.stop.clear()
                self.current = variant
                self.states[variant] = dict(info, status="running", source=source, parent=parent,
                                            done=info["present"], phase="准备校验" if verify_only else "准备下载")
                self.worker = Thread(target=self.run, args=(folder, verify_only), daemon=True)
                self.worker.start()
            else:
                raise ValueError("未知下载操作。")
            return self._snapshot()

    def save(self, folder, finished=False, *, expected_stamps=None):
        variant, source = self.current, self.state["source"]
        record = self.receipt(variant)
        active_source = self.state.get("active_source") or (source if source != AUTO_SOURCE else DEFAULT_SOURCE)
        receipt = dict(parent=self.state["parent"], source=source, active_source=active_source,
                       variant=variant, revision=REVISIONS[variant][active_source], manifest=self.manifest(variant))
        if finished:
            if expected_stamps is None or expected_stamps != self.stamps(folder, variant):
                raise ValueError("已校验的权重文件状态已改变，请重新校验。")
            receipt["stamps"] = expected_stamps
        record.parent.mkdir(parents=True, exist_ok=True)
        tmp = record.with_suffix(f".{os.getpid()}.{time_ns()}.tmp")
        try:
            with tmp.open("x", encoding="utf-8") as stream:
                json.dump(receipt, stream, ensure_ascii=False)
            tmp.replace(record)
        finally:
            tmp.unlink(missing_ok=True)
        return receipt.get("stamps")

    def run(self, folder, verify_only=False):
        source, variant = self.state["source"], self.current
        files = shards(variant)
        finished_stamps = None
        verified_stamps = []

        try:
            with exclusive(folder, ".ae-download.lock"):
                info = inspect(folder, variant)
                if verify_only and info["required"]:
                    raise ValueError("文件缺失，请继续下载。")
                if info["required"] > info["free"]:
                    raise ValueError("磁盘可用空间不足，请更换下载目录。")
                tracker = Progress(self.state, self.lock, info["total"], info["present"], len(files))
                self.save(folder)
                for index, (name, size, digest) in enumerate(files, 1):
                    if self.stop.is_set():
                        break
                    path = folder / name
                    _, initial = _existing_size(path, partial(path), size)
                    tracker.begin(index, name, size, initial)
                    candidates = {key: shard_url(key, name, variant)
                                  for key in REVISIONS[variant] if source == AUTO_SOURCE or key == source}
                    if not verify_only and source == AUTO_SOURCE and initial < size and len(candidates) > 1:
                        candidates = rank_sources(size, digest, self.stop, candidates, tracker.event)
                    if self.stop.is_set():
                        break
                    stamp = transfer(path, size, digest, self.stop, tracker.progress, candidates,
                                     event=tracker.event, local_only=verify_only)
                    if stamp is None:
                        break
                    verified_stamps.append(stamp)
                    tracker.finish()
                    # Keep the last chosen source and its exact revision for a
                    # reopen; hash identity is independent of the chosen mirror.
                    self.save(folder)
                else:
                    finished_stamps = self.save(folder, True, expected_stamps=verified_stamps)
                if self.stop.is_set() and finished_stamps is None:
                    self.save(folder)
            outcome = dict(status="ready" if finished_stamps is not None else "paused")
        except HTTPError as exc:
            active = self.state.get("active_source", DEFAULT_SOURCE)
            hint = "请检查网络后稍后继续。" if len(REVISIONS[variant]) == 1 else "请稍后继续或切换来源。"
            outcome = dict(status="error", error=f"{SOURCES[active][0]} 返回 HTTP {exc.code}，{hint}")
        except (URLError, HTTPException, TimeoutError, ConnectionError, TransferInterrupted):
            outcome = dict(status="error", error="下载中断，请检查网络后继续。")
        except OSError as exc:
            busy = isinstance(exc, BlockingIOError) or getattr(exc, "winerror", None) == 33
            message = "另一工作台正在使用这个下载目录。" if busy else "请检查目录权限、磁盘空间和其他下载任务。"
            outcome = dict(status="error", error=message)
        except ValueError as exc:
            outcome = dict(status="error", error=str(exc))
        except Exception:
            outcome = dict(status="error", error="下载发生意外错误，请稍后重试。")
        try:
            # A paused or failed task reports bytes actually retained, not
            # merely the last throttled progress callback. Bad shards are
            # quarantined and no longer count as resumable capacity.
            info = inspect(folder, variant)
            outcome.update(done=info["present"], present=info["present"], required=info["required"],
                           free=info["free"], retained_known=True)
            if outcome["status"] == "ready" and (info["present"] != info["total"] or
                    finished_stamps != self.stamps(folder, variant)):
                outcome.update(status="error", error="权重文件状态已改变，请重新校验。")
        except (OSError, ValueError):
            outcome["retained_known"] = False
            if outcome["status"] == "ready":
                outcome.update(status="error", error="无法确认下载后的文件状态，请重新校验。")
        if outcome["status"] == "ready":
            outcome.update(done=self.state["total"], present=self.state["total"], required=0,
                           verified=self.state["total"], hashed=self.state["total"])
        with self.lock:
            self.state.update(outcome, bytes_s=0, network_bytes_s=0, verify_bytes_s=0,
                              eta_seconds=None, retry_in_seconds=0)
