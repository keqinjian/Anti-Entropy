"""Local attribution for public observations, not a release authenticator."""
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat

if __package__:
    from . import observation, studio_runtime as native
else:
    import observation
    import studio_runtime as native


UNAVAILABLE = ("当前引擎或标定程序不是同套安装的配套文件，或版本声明无法对应。"
               "本地推理、标定和调优仍可使用；暂停生成新的公开报告。")
CHANGED = "配套程序已变化或无法核验文件身份，请重新探测后再生成公开报告。"
RECALIBRATE = "本机标定记录没有与当前配套程序匹配的指纹；重新标定后可生成公开报告。"


def fingerprint(ae, probe):
    """Full, local-only digest of both executables; only used for report provenance."""
    def stamp(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    combined = hashlib.sha256()
    try:
        for path in (Path(ae), Path(probe)):
            digest = hashlib.sha256()
            if not stat.S_ISREG(path.stat().st_mode):
                return None
            with path.open("rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode):
                    return None
                remaining = before.st_size
                while remaining:
                    block = stream.read(min(1 << 20, remaining))
                    if not block:
                        return None
                    digest.update(block)
                    remaining -= len(block)
                if stream.read(1):
                    return None
                # Windows Python can report birth time for stat(path) but
                # metadata change time for fstat(fd) (CPython #157671).
                # Compare like with like and reopen the pathname to verify it
                # still selects the same file, rather than dropping ctime.
                with path.open("rb") as current:
                    if (stamp(os.fstat(stream.fileno())) != stamp(before)
                            or stamp(os.fstat(current.fileno())) != stamp(before)):
                        return None
            combined.update(digest.digest())
        return combined.hexdigest()
    except (OSError, RuntimeError):
        return None


def packaged_fingerprint(ae, probe):
    # Match the *actual* paired files in this Studio installation. Source build
    # directories and external --ae are supported locally but not attributed to
    # the Studio package's public version. This is not a signature check.
    roots = [native.ROOT / "bin"]
    if native.ROOT.parent.name == "doc" and native.ROOT.parent.parent.name == "share":
        roots.append(native.ROOT.parent.parent.parent / "bin")
    suffix = ".exe" if os.name == "nt" else ""
    try:
        selected = (Path(ae).resolve(strict=True), Path(probe).resolve(strict=True))
        for root in roots:
            paths = (root / ("ae" + suffix), root / ("ae_calibrate" + suffix))
            # A final symlink (or a bin directory escaping the installation)
            # is not evidence of a paired install.
            if root.is_symlink() or any(p.is_symlink() or not p.is_file() for p in paths):
                continue
            if root.resolve(strict=True) != root.absolute():
                continue
            if tuple(p.resolve(strict=True) for p in paths) == selected:
                return fingerprint(*paths)
    except (OSError, RuntimeError):
        pass
    return None


@dataclass(frozen=True)
class Origin:
    engine: str
    binaries: str

    def matches(self, profile):
        return profile.get("report_binaries") == self.binaries


def identify(version, before, after):
    # --version currently says "Anti-Entropy 0.1.0 preview +cuda ...".
    # Do not infer numbered preview releases or certify an official binary
    # from the version string, path or even matching local file hashes.
    if not isinstance(version, str):
        return None
    parts = version.split()
    known = {"+cuda", "+cublas", "+server"}
    if (before is not None and before == after and len(parts) >= 3 and parts[0] == "Anti-Entropy"
            and "-".join(parts[1:3]) == observation.ENGINE
            and set(parts[3:]) <= known and len(set(parts[3:])) == len(parts[3:])):
        return Origin(observation.ENGINE, before)
    return None
