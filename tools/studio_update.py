"""Explicit, side-by-side updates for the portable Windows release."""
import argparse
import ast
import hashlib
import json
import ntpath
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from http.client import HTTPException
from pathlib import Path, PureWindowsPath
from urllib.request import Request, urlopen

if __package__:
    from . import cuda_pause
    from .observation import ENGINE
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import cuda_pause
    from observation import ENGINE


ROOT = Path(__file__).resolve().parents[1]
REPO = "keqinjian/Anti-Entropy"
API = f"https://api.github.com/repos/{REPO}/releases?per_page=100"
RELEASES = f"https://github.com/{REPO}/releases"
SUMS = "SHA256SUMS.txt"
MIB = 1024 * 1024
STARTUP_LIMIT = MIB
# Stable files on the Install.cmd -> install.ps1 -> start-studio.ps1 ->
# studio_server.py startup path. This is a completeness check, not an
# integrity check for every asset or an execution/driver test.
REQUIRED = (
    "Install.cmd", "bin/ae.exe", "tools/install.ps1", "tools/start-studio.ps1",
    "tools/studio_server.py", "tools/studio_runtime.py", "studio/index.html",
)
# M5bx split configuration and planning out of studio_runtime.py. The
# layout is identified by the actual import, not by the preview tag, which
# is shared with earlier releases. Include the new transitive configuration
# and device dependencies; this is not a full package or import-graph check.
SPLIT_STUDIO_MODULES = ("studio_plan", "studio_config", "device_inventory")
# The universal downloader is another mandatory Studio startup import; old
# packages that predate it must remain valid.
DOWNLOAD_STUDIO_MODULES = ("studio_custom_download", "studio_catalog", "studio_weights", "local_lock")


def _version(version):
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)*))?", version, re.ASCII)
    if not match:
        return None
    # The unnumbered 0.1 preview followed preview.6. Keep later releases
    # and other version series in their normal semver order.
    suffix = "preview.6.1" if version == "0.1.0-preview" else match[4]
    parts = tuple((0, int(p)) if p.isdigit() else (1, p) for p in (suffix or "").split("."))
    return tuple(map(int, match.groups()[:3])), suffix is None, parts


def _open(url):
    return urlopen(Request(url, headers={"User-Agent": f"Anti-Entropy-Update/{ENGINE}"}), timeout=30)


def _read(url, limit):
    with _open(url) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("GitHub 发行信息过大。")
    return data


def _release():
    try:
        releases = json.loads(_read(API, 4 * MIB))
    except (OSError, HTTPException, ValueError):
        raise ValueError("无法读取 GitHub 发行信息，请检查网络或稍后重试。") from None
    candidates = []
    if not isinstance(releases, list):
        raise ValueError("GitHub 发行信息格式无效。")
    for item in releases:
        tag = item.get("tag_name", "")
        key = _version(tag[1:]) if tag.startswith("v") else None
        if key and not item.get("draft"):
            name = f"Anti-Entropy-{tag}-windows-x64.zip"
            assets = {asset["name"]: asset for asset in item.get("assets", [])}
            if name in assets:
                candidates.append((key, tag, name, assets))
    if not candidates:
        raise ValueError("未找到官方 Windows x64 发行包。")
    _, tag, name, assets = max(candidates, key=lambda entry: entry[0])
    asset = assets[name]
    if SUMS not in assets or type(asset.get("size")) is not int or not 0 < asset["size"] <= 1024 * MIB:
        raise ValueError("官方发行包大小异常或缺少 SHA256SUMS.txt，暂时无法更新。")
    return tag[1:], name, asset


def _import_names(node):
    if isinstance(node, ast.Import):
        return tuple(entry.name for entry in node.names)
    if isinstance(node, ast.ImportFrom):
        return (node.module,) if node.module else tuple(entry.name for entry in node.names)
    return ()


def _startup_modules(source):
    """Local modules declared by the portable Studio launcher, not a recursive import graph."""
    tree = ast.parse(source)
    # Studio imports at module scope, with equivalent package and script
    # branches. Do not require optional imports from arbitrary function bodies.
    imports = list(tree.body)
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "__package__":
            imports.extend(node.body + node.orelse)
    modules = {name for node in imports for name in _import_names(node)
               if name in ("doctor", "device_inventory") or name.startswith("studio_")}
    # The ordinary Windows shortcut imports this lazily in main()/serve().
    # Check it only when the targeted release actually uses it.
    if any("studio_window" in _import_names(node) for node in ast.walk(tree)):
        modules.add("studio_window")
    if "studio_plan" in modules:
        modules.update(SPLIT_STUDIO_MODULES)
    if "studio_custom_download" in modules:
        modules.update(DOWNLOAD_STUDIO_MODULES)
    return modules


def _valid(folder, version):
    try:
        if not all((folder / name).is_file() and (folder / name).stat().st_size > 0
                   for name in REQUIRED):
            return False
        # Parse only the small, known startup source; never import or execute
        # code from the replacement directory during update verification.
        with (folder / "tools/studio_server.py").open("rb") as stream:
            startup = stream.read(STARTUP_LIMIT + 1)
        if len(startup) > STARTUP_LIMIT:
            return False
        for module in _startup_modules(startup):
            path = folder / "tools" / f"{module}.py"
            if not path.is_file() or not path.stat().st_size:
                return False
        source = (folder / "tools/observation.py").read_text(encoding="utf-8")
    except (OSError, ValueError, SyntaxError, RecursionError):
        return False
    match = re.search(r"""^ENGINE\s*=\s*["']([^"']+)["']""", source, re.M)
    return match is not None and match[1] == version


def _prepared_message(target, latest):
    reason = cuda_pause.block_reason(ROOT) or cuda_pause.block_reason(target)
    if reason:
        return f"已准备好 {latest}，但 CUDA 已暂停或状态无法确认。{reason}。请勿启动新版；可重新运行旧版 Update.cmd 同步暂停记录。", True
    # Older prepared directories may not have a migration record yet.
    # Checking is read-only; a deliberate Update.cmd invocation fills it.
    if cuda_pause.source_name(target) != ROOT.name:
        return f"已准备好 {latest}，请先运行旧版 Update.cmd 确认升级来源，再启动新版。", False
    if not all((target / name).is_file() for name in ("tools/cuda-pause.ps1", "tools/cuda_pause.py")):
        return (f"已准备好 {latest}。此版本可能不支持启动时检查升级来源；请启动前再次运行旧版 Update.cmd "
                "确认无 CUDA 暂停。", False)
    return f"已准备好 {latest}，请退出旧版并双击新版目录中的 Install.cmd。", False


def _check():
    latest, name, asset = _release()
    target = ROOT.parent / f"Anti-Entropy-v{latest}"
    newer = _version(latest) > _version(ENGINE)
    installed = newer and _valid(target, latest)
    if installed:
        cuda_pause.plain_directory(target)
    available = newer and not installed
    if available and os.path.lexists(target):
        raise ValueError("同名目录已存在，无法确认版本。请先移走同名目录，更新不会覆盖已有文件。")
    message, paused = (_prepared_message(target, latest) if installed else
                       (f"可更新到 {latest}，旧版将保留。" if available else "已是最新版本。", False))
    result = dict(current=ENGINE, latest=latest, available=available, installed=installed,
                  size_bytes=asset["size"] if available else 0, url=f"{RELEASES}/tag/v{latest}",
                  folder=str(target) if installed else "", message=message, paused=paused)
    return result, target, name, asset


def check():
    """Look up official releases, including previews, without downloading any assets."""
    return _check()[0]


def _download(url, name, asset, archive, verbose):
    sums = _read(url + SUMS, 64 * 1024).decode("utf-8-sig")
    pattern = r"^([0-9a-fA-F]{64})[ \t]+\*?" + re.escape(name) + r"\r?$"
    hashes = re.findall(pattern, sums, re.M)
    if len(hashes) != 1:
        raise ValueError("官方 SHA256SUMS.txt 中未找到唯一对应的校验值。")
    expected = hashes[0].lower()
    if asset.get("digest") and asset["digest"] != f"sha256:{expected}":
        raise ValueError("GitHub 发行信息与 SHA256SUMS.txt 不一致。")

    size = asset["size"]
    if verbose:
        print(f"正在下载 {name}（{size / MIB:.1f} MiB）")
    digest = hashlib.sha256()
    with _open(url + name) as source, archive.open("xb") as output:
        while chunk := source.read(MIB):
            if output.tell() + len(chunk) > size:
                raise ValueError("发行包超过官方标注的大小。")
            digest.update(chunk)
            output.write(chunk)
            if verbose:
                print(f"\r已下载 {output.tell() / size:.0%}", end="", flush=True)
        if verbose:
            print()
        if output.tell() != size or digest.hexdigest() != expected:
            raise ValueError("发行包大小或 SHA256 校验失败。")


def _invalid(part):
    if not part or part.endswith((" ", ".")) or re.search(r'[\\:\x00]', part):
        return True
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(part)
    return PureWindowsPath(part).is_reserved()


def _extract(archive, folder):
    with zipfile.ZipFile(archive) as bundle:
        if sum(entry.file_size for entry in bundle.infolist()) > 2048 * MIB:
            raise ValueError("发行包解压后过大。")
        for entry in bundle.infolist():
            parts = entry.orig_filename.removesuffix("/").split("/")
            if parts[0] != "Anti-Entropy" or stat.S_ISLNK(entry.external_attr >> 16) or any(map(_invalid, parts)):
                raise ValueError("发行包中存在无效路径。")
            if entry.is_dir():
                continue
            path = folder.joinpath(*parts[1:])
            path.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(entry) as src, path.open("xb") as dest:
                shutil.copyfileobj(src, dest, MIB)


def _local_directory(folder):
    # Never write migration state through a linked existing installation.
    cuda_pause.plain_directory(folder)
    local = folder / ".local"
    local.mkdir(exist_ok=True)
    cuda_pause.plain_directory(local)


def _sync_pause(folder):
    # A paused or unresolved predecessor cannot be treated as recovered.
    # Exclusive creation leaves every incident note, including a concurrent
    # one, untouched. A failed write aborts preparation/launch.
    if not cuda_pause.block_reason(ROOT):
        return
    _local_directory(folder)
    try:
        with (folder / cuda_pause.MARKER).open("x", encoding="utf-8") as pause:
            pause.write("升级来源已暂停 CUDA 或状态无法确认，请先检查主机和旧目录中的暂停记录。\n")
    except FileExistsError:
        pass


def _record_source(folder, target):
    cuda_pause.plain_directory(ROOT)
    name = cuda_pause.validate_source(ROOT.name, target.name)
    _local_directory(folder)
    record = folder / cuda_pause.SOURCE
    try:
        with record.open("x", encoding="utf-8", newline="") as stream:
            stream.write(name)
    except FileExistsError:
        # A real existing link (or one created by a competing updater) is
        # not ours to replace. Reject a conflicting source rather than
        # silently dropping its future pause checks.
        if cuda_pause.source_name(folder, root_name=target.name) != name:
            raise ValueError("新版已记录另一升级来源，原记录已保留；不能自动更换升级来源。") from None


def _prepare_source(folder, target):
    _sync_pause(folder)
    _record_source(folder, target)


def install(expected=None, *, verbose=False):
    """Recheck the selected release and publish a verified sibling directory in one rename."""
    info, target, name, asset = _check()
    latest = info["latest"]
    if expected is not None and latest != expected:
        raise ValueError("官方最新版本已发生变化，请重新检查更新。")
    if not info["available"]:
        if info["installed"]:
            _prepare_source(target, target)
            info["message"], info["paused"] = _prepared_message(target, latest)
        return info

    with tempfile.TemporaryDirectory(prefix=".ae-update-", dir=ROOT.parent) as tmp:
        archive = Path(tmp) / name
        folder = Path(tmp) / "Anti-Entropy"
        _download(f"{RELEASES}/download/v{latest}/", name, asset, archive, verbose)
        if verbose:
            print("SHA256 校验通过，正在解压。")
        _extract(archive, folder)
        if not _valid(folder, latest):
            raise ValueError("发行包缺少启动文件或版本与标签不符。")
        # Publish the source link with the verified release. A later launch
        # can inspect its direct predecessor even after this updater exits.
        _prepare_source(folder, target)
        if os.path.lexists(target):
            raise ValueError("同名目录已存在，已取消安装。")
        folder.rename(target)
    # A pause may have appeared while publishing the sibling directory.
    _sync_pause(target)
    message, paused = _prepared_message(target, latest)
    info.update(installed=True, available=False, fresh=True, folder=str(target),
                message=message, paused=paused)
    return info


def _show(folder):
    script = Path(folder) / "Install.cmd"
    print(script)
    print("预设和模型保留在原处，请保留旧版目录。需要回退时可运行旧版 Install.cmd。")
    if os.name == "nt":
        explorer = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "explorer.exe"
        try:
            subprocess.Popen([str(explorer), "/select,", str(script)])
        except OSError:
            print("请在资源管理器中打开上方路径。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="仅检查更新")
    mode.add_argument("--install", metavar="VERSION", help="指定预期版本。若官方最新版本已改变，取消安装")
    parser.add_argument("--json", action="store_true", help="仅输出 JSON")
    parser.add_argument("--pause", action="store_true", help="退出前等待按键")
    args = parser.parse_args(argv)
    try:
        if not args.json:
            print(f"当前版本 {ENGINE}，正在检查 GitHub 官方发行版本。", flush=True)
        info = check() if args.check else install(args.install, verbose=not args.json)
        if args.json:
            print(json.dumps(info))
        else:
            if args.pause and info.get("fresh") and not info["paused"] and hasattr(os, "startfile"):
                print(f"{info['latest']} 安装完成，旧版和权重已保留。请先退出旧版 Studio。")
                try:
                    launch = not input("按回车启动新版，或输入 N 稍后手动启动。").strip()
                except EOFError:
                    launch = False
                if launch:
                    folder = Path(info["folder"])
                    # The owner may have been waiting here when another
                    # experiment recorded a host pause. Do not launch it.
                    _sync_pause(folder)
                    message, paused = _prepared_message(folder, info["latest"])
                    if paused:
                        print(message)
                    else:
                        try:
                            os.startfile(str(folder / "Install.cmd"), cwd=str(folder))
                            return 0
                        except OSError:
                            pass  # The verified launcher can still be revealed.
            else:
                print(info["message"])
            if info["installed"] and not args.check:
                _show(info["folder"])
        status = 0
    except (ValueError, OSError, HTTPException, zipfile.BadZipFile) as exc:
        print(json.dumps({"error": str(exc)}) if args.json else f"更新失败，旧版已保留。{exc}")
        status = 1
    if args.pause and not args.json:
        try:
            input("按回车键关闭窗口。")
        except EOFError:
            pass
    return status


if __name__ == "__main__":
    raise SystemExit(main())
