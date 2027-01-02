"""Read-only public model manifests. Automatic mirrors require exact SHA-256 equality.

Only known Hub APIs are queried, and mutable branches are resolved before listing
files. A Git blob ID is not the SHA-256 of its downloaded bytes (nor is xetHash).
A strictly bounded set of small ordinary support files can have its missing raw
SHA-256 computed from Git-verified immutable bytes; no model weights are read.
"""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
import hashlib
import json
import re
from time import monotonic
import unicodedata
from urllib.error import HTTPError
from urllib.parse import parse_qs, quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

if __package__:
    from .studio_weights import urlopen as _download_open
else:
    from studio_weights import urlopen as _download_open

SOURCES = ("huggingface", "modelscope")
LABELS = {"huggingface": "Hugging Face", "modelscope": "ModelScope"}
HF = "https://huggingface.co"
MS = "https://modelscope.cn"
MAX_JSON = 4 << 20
MAX_FILES = 10000
MAX_PAGES = 16
MAX_FILE_SIZE = 1 << 50
MAX_TOTAL_SIZE = (1 << 53) - 1  # exact byte counts in Studio JSON/JavaScript
LOOKUP_TIMEOUT = 30
REQUEST_TIMEOUT = 8
SEARCH_LIMIT = 20
SMALL_FILE_LIMIT = 512 << 10
SMALL_TOTAL_LIMIT = 2 << 20
SMALL_COUNT_LIMIT = 16
SMALL_HASH_TIMEOUT = 8
SMALL_REQUEST_TIMEOUT = 3
SMALL_HASH_WORKERS = 3
# Only these ordinary support files are eligible for supplementary hashing.
# In particular, neither "small" nor a text-looking extension alone permits
# a model payload to be fetched while the user is only browsing a catalog.
_SMALL_NAMES = (
    "config.json", "tokenizer_config.json", "generation_config.json",
    "special_tokens_map.json", "added_tokens.json", "tokenizer.json",
    "vocab.json", "merges.txt", "chat_template.jinja", "chat_template.json",
    "preprocessor_config.json", "processor_config.json", "feature_extractor_config.json",
    "adapter_config.json", "configuration.json", "model.safetensors.index.json",
    "pytorch_model.bin.index.json", "tokenizer.model", "sentencepiece.bpe.model",
    "readme.md", "license", "license.txt", "license.md", ".gitattributes",
)
_SMALL_PRIORITY = {name: rank for rank, name in enumerate(_SMALL_NAMES)}
_RESERVED = {"con", "prn", "aux", "nul", "conin$", "conout$",
             *(f"{prefix}{n}" for prefix in ("com", "lpt") for n in "123456789¹²³")}
_INTERNAL = {".git"}


class CatalogError(ValueError):
    pass


def _key(segment):
    # Keep the catalog portable: reject names that alias on case-insensitive
    # filesystems, including normalization variants.
    return unicodedata.normalize("NFC", segment).casefold()


def _segment(value):
    if (not value or value in (".", "..") or value.endswith((" ", "."))
            or any(c in '<>:"\\|?*' or unicodedata.category(c).startswith("C") for c in value)
            or len(value.encode("utf-8")) > 255
            or _key(value) in _INTERNAL or _key(value).startswith(".ae-")
            or _key(value.split(".", 1)[0].rstrip(" ")) in _RESERVED):
        raise CatalogError("模型文件包含不安全或本机无法使用的名称。")


def valid_path(path):
    """Validate a portable relative POSIX repository path without rewriting it."""
    if not isinstance(path, str) or len(path) > 1024 or not path:
        raise CatalogError("模型文件路径无效。")
    parts = path.split("/")
    if len(parts) > 32:
        raise CatalogError("模型文件目录层级过深。")
    for part in parts:
        _segment(part)
    return path


def valid_repo(repo):
    """Accept an exact owner/name, not a URL, command or arbitrary resource."""
    if not isinstance(repo, str):
        raise CatalogError("请输入 owner/model 格式的公开模型名称。")
    repo = repo.strip()
    parts = repo.split("/")
    name = r"[A-Za-z0-9_](?:[A-Za-z0-9_.-]{0,94}[A-Za-z0-9_])?"
    if (len(parts) != 2 or any(not re.fullmatch(name, part) or ".." in part
                               or part.lower().endswith(".git") for part in parts)):
        raise CatalogError("请输入 owner/model 格式的公开模型名称，而非下载链接。")
    for part in parts:
        _segment(part)
    return repo


def _hex(value, length):
    return value.lower() if isinstance(value, str) and re.fullmatch(f"[0-9a-fA-F]{{{length}}}", value) else None


def valid_revision(revision):
    rev = _hex(revision, 40) or _hex(revision, 64)
    if not rev:
        raise CatalogError("未取得可固定的仓库提交版本。")
    return rev


def file_url(source, repo, revision, path):
    repo = quote(valid_repo(repo), safe="/")
    revision = valid_revision(revision)
    path = valid_path(path)
    if source == "huggingface":
        return f"{HF}/{repo}/resolve/{revision}/{quote(path, safe='/')}"
    if source == "modelscope":
        query = urlencode({"Revision": revision, "FilePath": path})
        return f"{MS}/api/v1/models/{repo}/repo?{query}"
    raise CatalogError("请选择有效的下载来源。")


def _file(path, size, sha256=None, git_oid=None):
    if type(size) is not int or not 0 <= size <= MAX_FILE_SIZE:
        raise CatalogError("模型清单包含无效的文件大小。")
    sha256, git_oid = _hex(sha256, 64), _hex(git_oid, 40)
    algorithm = "sha256" if sha256 else "git-sha1" if git_oid else None
    return dict(path=valid_path(path), size=size, sha256=sha256, git_oid=git_oid,
                algorithm=algorithm, digest=sha256 or git_oid)


def validate_paths(paths):
    """Reject duplicate files, file/directory collisions and ambiguous aliases."""
    known = {}
    for path in paths:
        parts = valid_path(path).split("/")
        for end in range(1, len(parts) + 1):
            name = "/".join(parts[:end])
            key = tuple(_key(p) for p in parts[:end])
            is_file = end == len(parts)
            current = (name, is_file)
            if key in known:
                if known[key] != current or is_file:
                    raise CatalogError("模型清单中的文件名或目录存在冲突。")
            else:
                known[key] = current


def _manifest(revision, files):
    if not files:
        raise CatalogError("仓库没有可下载的文件。")
    if len(files) > MAX_FILES:
        raise CatalogError("模型文件数超出工作台可处理的清单上限。")
    validate_paths(f["path"] for f in files)
    if sum(f["size"] for f in files) > MAX_TOTAL_SIZE:
        raise CatalogError("模型文件总大小超出工作台计数范围。")
    return dict(revision=valid_revision(revision), files=sorted(files, key=lambda f: f["path"]))


class _HubRedirect(HTTPRedirectHandler):
    # Metadata redirects may canonicalize a repository name. Never follow
    # metadata links to a different origin or outside the public Hub API.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        base, new = urlsplit(req.full_url), urlsplit(newurl)
        prefix = "/api/models/" if base.netloc == "huggingface.co" else "/api/v1/models/"
        if (new.scheme != "https" or new.netloc != base.netloc
                or not new.path.startswith(prefix)):
            raise CatalogError("模型清单返回了非预期的跳转。")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _json(url, deadline):
    # Fixed API URLs, no credentials and no content downloads. Bound complete
    # responses, not just Content-Length, and disallow indefinite page walks.
    timeout = min(REQUEST_TIMEOUT, deadline - monotonic())
    if timeout <= 0:
        raise TimeoutError("模型清单查询超时。")
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "Anti-Entropy-Studio"})
    with build_opener(_HubRedirect()).open(request, timeout=timeout) as response:
        data = bytearray()
        read = getattr(response, "read1", response.read)
        while len(data) <= MAX_JSON:
            if monotonic() >= deadline:
                raise TimeoutError("模型清单查询超时。")
            chunk = read(min(65536, MAX_JSON + 1 - len(data)))
            if not chunk:
                break
            data.extend(chunk)
        if len(data) > MAX_JSON:
            raise CatalogError("模型清单过大。")
        return json.loads(data), response.headers.get("Link", "")


def _hf_next(link, path):
    """Accept only an opaque cursor for this exact tree; reconstruct the URL."""
    if not link:
        return None
    next_urls = re.findall(r'<([^<>]+)>\s*;\s*rel\s*=\s*"?next"?(?:\s*(?:;|,|$))', link)
    if not next_urls:
        # HF may supply other relations. Unknown next syntax is an error, not
        # permission to present an incomplete tree as though it were complete.
        if re.search(r"\bnext\b", link):
            raise CatalogError("模型清单分页格式无效。")
        return None
    if len(next_urls) != 1:
        raise CatalogError("模型清单分页格式无效。")
    next_url = urlsplit(next_urls[0])
    query = parse_qs(next_url.query, keep_blank_values=True, max_num_fields=8)
    cursors = query.get("cursor", [])
    if (next_url.scheme != "https" or next_url.netloc != "huggingface.co"
            or next_url.path != path or next_url.fragment
            or len(cursors) != 1 or not cursors[0] or len(cursors[0]) > 4096):
        raise CatalogError("模型清单分页地址不匹配。")
    return cursors[0]


def _huggingface(repo):
    deadline = monotonic() + LOOKUP_TIMEOUT
    base = f"/api/models/{quote(repo, safe='/')}"
    fields = urlencode({"expand": ["sha", "private", "gated"]}, doseq=True)
    info, _ = _json(f"{HF}{base}/revision/main?{fields}", deadline)
    if not isinstance(info, dict):
        raise CatalogError("Hugging Face 仓库信息格式无效。")
    if info.get("private") or info.get("gated"):
        raise CatalogError("此仓库需要授权；工作台仅支持公开免登录下载。")
    revision = valid_revision(info.get("sha"))
    path = f"{base}/tree/{revision}"
    query = {"recursive": "true", "expand": "false"}
    files, seen = [], set()
    for _ in range(MAX_PAGES):
        items, link = _json(f"{HF}{path}?{urlencode(query)}", deadline)
        if not isinstance(items, list):
            raise CatalogError("Hugging Face 文件列表格式无效。")
        for entry in items:
            if not isinstance(entry, dict) or entry.get("type") not in ("file", "directory"):
                raise CatalogError("Hugging Face 文件类型无效。")
            if entry["type"] == "directory":
                continue
            lfs = entry.get("lfs")
            size = entry.get("size")
            if lfs is not None:
                if not isinstance(lfs, dict) or type(lfs.get("size")) is not int or lfs["size"] != size:
                    raise CatalogError("Hugging Face LFS 文件大小不一致。")
                # oid here hashes the Git pointer; only lfs.oid hashes payload.
                file = _file(entry.get("path"), size, sha256=lfs.get("oid"))
            elif entry.get("xetHash"):
                # Xet object identity does not establish SHA-256 or Git blob
                # identity of the complete resolved payload.
                file = _file(entry.get("path"), size)
            else:
                file = _file(entry.get("path"), size, git_oid=entry.get("oid"))
            files.append(file)
            if len(files) > MAX_FILES:
                raise CatalogError("模型文件数超出工作台可处理的清单上限。")
        cursor = _hf_next(link, path)
        if cursor is None:
            return _manifest(revision, files)
        if cursor in seen:
            raise CatalogError("模型清单分页重复。")
        seen.add(cursor)
        query["cursor"] = cursor
    raise CatalogError("模型清单页数超出工作台上限。")


def _ms_data(document):
    if not isinstance(document, dict) or document.get("Code") != 200 or document.get("Success") is not True:
        raise CatalogError("ModelScope 仓库不可用或需要授权。")
    if not isinstance(document.get("Data"), dict):
        raise CatalogError("ModelScope 仓库信息格式无效。")
    return document["Data"]


def _modelscope(repo):
    deadline = monotonic() + LOOKUP_TIMEOUT
    base = f"{MS}/api/v1/models/{quote(repo, safe='/')}"
    revisions, _ = _json(base + "/revisions", deadline)
    mapping = _ms_data(revisions).get("RevisionMap")
    branches = mapping.get("Branches") if isinstance(mapping, dict) else None
    if not isinstance(branches, list) or any(not isinstance(b, dict) for b in branches):
        raise CatalogError("ModelScope 分支信息格式无效。")
    # ModelScope defaults to master. A repository with only main is also
    # supported; do not guess which other branch/tag the user intended.
    branch = next((b for name in ("master", "main") for b in branches if b.get("Revision") == name), None)
    if branch is None:
        raise CatalogError("未找到 ModelScope 的 master/main 分支。")
    revision = valid_revision(branch.get("Sha"))
    doc, link = _json(f"{base}/repo/files?{urlencode({'Revision': revision, 'Recursive': 'true'})}", deadline)
    if link:
        # The current recursive endpoint returns the entire tree. Do not
        # silently claim completeness if a future variant becomes paginated.
        raise CatalogError("ModelScope 文件列表返回了未知分页格式。")
    items = _ms_data(doc).get("Files")
    if not isinstance(items, list) or len(items) > MAX_FILES:
        raise CatalogError("ModelScope 文件列表无效或过大。")
    files = []
    for entry in items:
        if not isinstance(entry, dict):
            raise CatalogError("ModelScope 文件信息格式无效。")
        if entry.get("Type") == "tree":
            continue
        if entry.get("Type") != "blob":
            raise CatalogError("ModelScope 文件类型无效。")
        files.append(_file(entry.get("Path"), entry.get("Size"), sha256=entry.get("Sha256")))
    return _manifest(revision, files)


def _source(source, repo):
    try:
        return (_huggingface if source == "huggingface" else _modelscope)(repo)
    except HTTPError as exc:
        return dict(error=f"{LABELS[source]} 返回 HTTP {exc.code}，请检查名称、授权或网络。")
    except (OSError, HTTPException):
        return dict(error=f"无法连接 {LABELS[source]}，请检查网络后重试。")
    except (TypeError, ValueError, RecursionError) as exc:
        # Never show remote message bodies or URLs. Our own ValueErrors are
        # concise diagnostics; malformed JSON is an ordinary metadata failure.
        if isinstance(exc, CatalogError):
            return dict(error=str(exc))
        return dict(error=f"{LABELS[source]} 模型清单格式无效。")


def _small_sha256(repo, revision, file, deadline):
    """Read a tiny immutable Git blob in memory, verifying its Git identity."""
    timeout = min(SMALL_REQUEST_TIMEOUT, deadline - monotonic())
    if timeout <= 0:
        return None
    size = file["size"]
    request = Request(file_url("huggingface", repo, revision, file["path"]),
                      headers={"Accept-Encoding": "identity", "User-Agent": "Anti-Entropy-Studio"})
    try:
        with _download_open(request, timeout=timeout) as response:
            if (response.status != 200 or response.headers.get("Content-Encoding", "identity").lower() != "identity"
                    or ("Content-Length" in response.headers and int(response.headers["Content-Length"]) != size)):
                return None
            data = bytearray()
            read = getattr(response, "read1", response.read)
            while len(data) <= size:
                if monotonic() >= deadline:
                    return None
                chunk = read(min(65536, size + 1 - len(data)))
                if not chunk:
                    break
                data.extend(chunk)
            if len(data) != size or monotonic() >= deadline:
                return None
            git = hashlib.sha1(f"blob {size}\0".encode("ascii"))
            git.update(data)
            if git.hexdigest() != file["git_oid"]:
                return None
            return hashlib.sha256(data).hexdigest()
    except (OSError, HTTPException, ValueError):
        # Metadata is still valid; a failed extra read never silently supplies
        # an expected hash or renders the original Git-verified source unusable.
        return None


def _complete_small_hashes(repo, results):
    """Supplement missing raw SHA-256 only where a second Hub supplied one."""
    hf, ms = results.get("huggingface", {}), results.get("modelscope", {})
    if hf.get("error") or ms.get("error"):
        return
    counterpart = {file["path"]: file for file in ms["files"]}
    candidates = []
    for file in hf["files"]:
        other = counterpart.get(file["path"])
        name = file["path"].rsplit("/", 1)[-1].lower()
        if (name in _SMALL_PRIORITY and file["size"] <= SMALL_FILE_LIMIT and file["algorithm"] == "git-sha1"
                and other and other["size"] == file["size"] and other["sha256"]):
            candidates.append((_SMALL_PRIORITY[name], file["path"], file))
    deadline = monotonic() + SMALL_HASH_TIMEOUT
    budget, selected = SMALL_TOTAL_LIMIT, []
    for _, _, file in sorted(candidates):
        # Charge the entire potential read (including one overrun byte) even
        # on failure, so retries/failing servers cannot exceed the lookup cap.
        cost = file["size"] + 1
        if len(selected) >= SMALL_COUNT_LIMIT or monotonic() >= deadline:
            break
        if cost > budget:
            continue
        budget -= cost
        selected.append(file)
    if not selected:
        return
    # A few short requests overlap their network setup latency, without opening
    # a connection per candidate or allowing failures to reserve further bytes.
    with ThreadPoolExecutor(max_workers=min(SMALL_HASH_WORKERS, len(selected))) as pool:
        hashes = pool.map(lambda file: _small_sha256(repo, hf["revision"], file, deadline), selected)
        for file, digest in zip(selected, hashes):
            if digest:
                # Record the actual computed SHA, not the counterpart's claim.
                # A mismatch still requires an explicit manual source.
                file.update(sha256=digest, algorithm="sha256", digest=digest,
                            sha256_origin="computed_git_blob")


def lookup(repo):
    """Inspect the same exact public owner/name on both sites independently."""
    repo = valid_repo(repo)
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        values = list(pool.map(lambda source: _source(source, repo), SOURCES))
    sources = dict(zip(SOURCES, values))
    _complete_small_hashes(repo, sources)
    return dict(repo=repo, sources=sources)


def _search_source(source, query):
    deadline = monotonic() + REQUEST_TIMEOUT
    try:
        if source == "huggingface":
            items, _ = _json(f"{HF}/api/models?{urlencode({'search': query, 'limit': SEARCH_LIMIT})}", deadline)
        else:
            params = urlencode({"search": query, "page_number": 1, "page_size": SEARCH_LIMIT})
            response, _ = _json(f"{MS}/openapi/v1/models?{params}", deadline)
            data = response.get("data") if isinstance(response, dict) and response.get("success") is True else None
            items = data.get("models") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return None
    except (OSError, HTTPException, ValueError, RecursionError):
        return None
    models = []
    for item in items[:SEARCH_LIMIT]:
        if not isinstance(item, dict) or item.get("private") or item.get("gated"):
            continue
        try:
            repo = valid_repo(item.get("id") or item.get("modelId"))
        except ValueError:
            continue
        if repo not in models:
            models.append(repo)
    return models


def search(query):
    """Search both public Hub APIs; suggestions never authorize a download."""
    if not isinstance(query, str) or not query.strip() or len(query.strip()) > 96:
        raise CatalogError("请输入有效的公开模型名称。")
    query = query.strip()
    if any(unicodedata.category(c).startswith("C") for c in query):
        raise CatalogError("请输入有效的公开模型名称。")
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        results = list(pool.map(lambda source: _search_source(source, query), SOURCES))
    if not any(results) and any(result is None for result in results):
        raise CatalogError("未能完整搜索两站，请直接输入 owner/model 后查询。")
    # Interleave results, merging exact names so single-site entries from
    # ModelScope are not hidden behind a full Hugging Face result page.
    suggestions = {}
    for rank in range(SEARCH_LIMIT):
        for source, names in zip(SOURCES, results):
            if names and rank < len(names):
                repo = names[rank]
                suggestions.setdefault(repo, []).append(source)
    return [dict(repo=repo, sources=[s for s in SOURCES if s in sources])
            for repo, sources in suggestions.items()]

def _selection(paths):
    if not isinstance(paths, list) or not paths or len(paths) > MAX_FILES:
        raise CatalogError("请选择至少一个有效的模型文件。")
    validate_paths(paths)
    return paths


def _available(catalog):
    return {source: {f["path"]: f for f in manifest["files"]}
            for source, manifest in catalog["sources"].items()
            if source in SOURCES and manifest.get("revision") and not manifest.get("error")}


def comparison(catalog, paths):
    """Compare the user-selected file set only, not merely a model name."""
    if not paths:
        return dict(status="unknown", reason="请先选择需要下载的文件。")
    paths = _selection(paths)
    available = _available(catalog)
    if len(available) != 2:
        if len(available) == 1:
            source, files = next(iter(available.items()))
            if all(path in files for path in paths):
                return dict(status="single", reason=f"仅 {LABELS[source]} 提供有效清单，请手动确认来源。")
        return dict(status="unknown", reason="未能获得双方完整清单，请手动选择来源。")
    a, b = (available[source] for source in SOURCES)
    if any(path not in a or path not in b or a[path]["size"] != b[path]["size"] for path in paths):
        return dict(status="different", reason="两站所选文件或大小不同，请手动选择来源。")
    if any(a[path]["sha256"] and b[path]["sha256"] and a[path]["sha256"] != b[path]["sha256"]
           for path in paths):
        return dict(status="different", reason="两站所选文件的 SHA-256 不一致，请手动选择来源。")
    if any(not a[path]["sha256"] or not b[path]["sha256"] for path in paths):
        return dict(status="unknown", reason="部分文件缺少可比较的 SHA-256，请手动选择来源。")
    return dict(status="equal", reason="两站所选文件的路径、大小与 SHA-256 完全一致。")


def plan(catalog, paths, source="auto"):
    """Select only server-owned manifest entries and pin each permitted URL."""
    paths = _selection(paths)
    available = _available(catalog)
    if source == "auto":
        result = comparison(catalog, paths)
        if result["status"] != "equal":
            raise CatalogError(result["reason"])
        sources = list(SOURCES)
    elif isinstance(source, str) and source in available:
        sources = [source]
    else:
        raise CatalogError("请选择有效的下载来源。")
    selected = available[sources[0]]
    revisions = {s: valid_revision(catalog["sources"][s]["revision"]) for s in sources}
    repo = valid_repo(catalog["repo"])
    files = []
    for path in paths:
        if path not in selected:
            raise CatalogError("所选来源缺少指定文件，请重新选择。")
        file = selected[path].copy()
        if file["sha256"]:
            algorithm, digest = "sha256", file["sha256"]
        elif file["git_oid"]:
            algorithm, digest = "git-sha1", file["git_oid"]
        else:
            raise CatalogError(f"文件 {path} 缺少可验证的摘要，不能开始下载。")
        files.append(dict(file, algorithm=algorithm, digest=digest,
                          urls={s: file_url(s, repo, revisions[s], path) for s in sources}))
    total = sum(f["size"] for f in files)
    if total > MAX_TOTAL_SIZE:
        raise CatalogError("所选文件总大小超出工作台计数范围。")
    return dict(repo=repo, source=source, sources=sources, revisions=revisions, files=files, size=total)
