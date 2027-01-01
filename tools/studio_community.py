"""Opt-in, read-only Observatory download and local cache."""
from contextlib import closing
from http.client import HTTPException, HTTPSConnection
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, time
from urllib.parse import urlsplit

if __package__:
    from . import observation
else:
    import observation


CATALOG = urlsplit("https://keqinjian.github.io/Anti-Entropy-Observatory/data-v2.json")
FORMAT = "ae-catalog-v2"
PRIOR_MAX_AGE = 30 * 86400
MAX_BYTES = 4 << 20
MAX_ROWS = 4096
TIMEOUT = 8


def _download():
    # HTTPSConnection verifies certificates and does not follow redirects,
    # send cookies or inherit credentials from a browser session.
    deadline = monotonic() + TIMEOUT
    with closing(HTTPSConnection(CATALOG.hostname, timeout=TIMEOUT)) as conn:
        conn.request("GET", CATALOG.path, headers={"Accept": "application/json"})
        sock = conn.sock
        with conn.getresponse() as response:
            if response.status != 200 or response.getheader("Content-Encoding", "identity").lower() != "identity":
                raise ValueError("观测站未返回预期的公开数据。")
            length = response.getheader("Content-Length")
            if length is not None:
                length = int(length)
                if not 0 < length <= MAX_BYTES:
                    raise ValueError("公开数据大小超出限制。")
            body = bytearray()
            while len(body) <= MAX_BYTES:
                left = deadline - monotonic()
                if left <= 0:
                    raise TimeoutError
                sock.settimeout(left)
                chunk = response.read1(min(65536, MAX_BYTES + 1 - len(body)))
                if not chunk:
                    if length is not None and len(body) != length:
                        raise ValueError("公开数据下载不完整。")
                    return body
                body.extend(chunk)
                if len(body) == length:
                    return body
            raise ValueError("公开数据大小超出限制。")


def _invalid_number(value):
    raise ValueError("非有限数值")


def _catalog(raw):
    if len(raw) > MAX_BYTES:
        raise ValueError("公开数据大小超出限制。")
    doc = json.loads(raw.decode("utf-8"), object_pairs_hook=observation.unique, parse_constant=_invalid_number)
    if (not isinstance(doc, dict) or doc.keys() != {"format", "records"} or doc["format"] not in (FORMAT, "ae-catalog-v1")
            or not isinstance(doc["records"], list) or len(doc["records"]) > MAX_ROWS):
        raise ValueError("公开数据格式不符。")
    rows = {}
    for row in doc["records"]:
        if not isinstance(row, dict) or row.keys() != {"id", "report", "metrics"}:
            raise ValueError("公开记录格式不符。")
        report = row["report"]
        key = observation.digest(report)  # Validates before hashing the canonical form.
        if doc["format"] != FORMAT and report.get("engine") != observation.LEGACY_ENGINE:
            raise ValueError("旧版目录只能包含硬件标定或标准跑分。")
        metrics = observation.metrics(report)
        supplied = row["metrics"]
        if row["id"] != key or supplied != metrics:
            raise ValueError("公开记录摘要或统计值不符。")
        # JSON booleans compare equal to integers in Python.
        if metrics is not None and any(type(supplied[k]) not in ((int,) if type(v) is int else (int, float))
                                       for k, v in metrics.items()):
            raise ValueError("公开记录统计值类型不符。")
        rows[key] = dict(id=key, report=report, metrics=metrics)
    return [rows[key] for key in sorted(rows)]


def _save(path, rows):
    payload = json.dumps(dict(format=FORMAT, records=rows), ensure_ascii=False,
                         allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(payload) > MAX_BYTES:
        raise ValueError("公开数据大小超出限制。")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, prefix=".community-", delete=False)
    try:
        with tmp:
            tmp.write(payload)
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


class Community:
    """A valid cache is the opt-in marker, even for an empty catalog."""

    def __init__(self, root: Path):
        self.path = root / "community.json"
        self._reports = None
        try:
            if self.path.is_file() and not self.path.is_symlink():
                with self.path.open("rb") as stream:
                    rows = _catalog(stream.read(MAX_BYTES + 1))
                self._reports = [row["report"] for row in rows]
        except (OSError, ValueError, OverflowError, RecursionError):
            pass  # A damaged cache never triggers a network request.

    @property
    def enabled(self):
        return self._reports is not None

    @property
    def records(self):
        return self._reports or []

    def prior(self):
        """Only use an explicitly refreshed local copy. Never fetch during tuning."""
        if not self._reports:
            return None
        try:
            modified = self.path.stat().st_mtime
        except OSError:
            return None
        # A fresh Windows file timestamp can lead the wall clock by a fraction of a second.
        if not -1 <= time() - modified <= PRIOR_MAX_AGE:
            return None
        if __package__:
            from . import community_advice
        else:
            import community_advice
        return community_advice.prior(self._reports)

    def update(self, enabled: bool):
        if type(enabled) is not bool:
            raise ValueError("请明确选择开启或关闭社区数据。")
        try:
            if enabled:
                rows = _catalog(_download())
                _save(self.path, rows)
                self._reports = [row["report"] for row in rows]
            else:
                self.path.unlink(missing_ok=True)
                self._reports = None
        except (HTTPException, OSError, ValueError, OverflowError, RecursionError) as exc:
            message = "无法下载、校验或保存观测站数据。" if enabled else "无法清除社区数据缓存。"
            raise ValueError(message + "已保留原设置。") from exc
