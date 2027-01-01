"""One opt-in inference key per Studio state directory. Never export the control key."""
import os
import re
import secrets
import tempfile

if __package__:
    from .studio_runtime import Error
else:
    from studio_runtime import Error


def _dpapi(data, *, protect):
    """Windows current-user protection, with no UI on the HTTP thread."""
    import ctypes as c
    from ctypes import wintypes as w

    class Blob(c.Structure):
        _fields_ = [("size", w.DWORD), ("data", c.c_void_p)]

    crypt = c.WinDLL("crypt32", use_last_error=True)
    transform = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    transform.argtypes = [c.POINTER(Blob), c.c_void_p, c.c_void_p, c.c_void_p,
                          c.c_void_p, w.DWORD, c.POINTER(Blob)]
    transform.restype = w.BOOL
    source = c.create_string_buffer(data)
    raw, result = Blob(len(data), c.addressof(source)), Blob()
    if not transform(c.byref(raw), None, None, None, None, 1, c.byref(result)):
        raise c.WinError(c.get_last_error())
    try:
        return c.string_at(result.data, result.size)
    finally:
        c.windll.kernel32.LocalFree(c.c_void_p(result.data))


class InferenceKey:
    def __init__(self, root, external):
        self.path = root / "inference.key"
        self.external = external
        self.load()

    def load(self):
        if self.external:
            self.mode = "external"
            return self.external
        try:
            with self.path.open("rb") as stream:
                if os.name != "nt" and os.fstat(stream.fileno()).st_mode & 0o077:
                    raise PermissionError
                raw = stream.read(4096)
            if os.name == "nt":
                raw = _dpapi(raw, protect=False)
            if not re.fullmatch(rb"[0-9a-f]{64}", raw):
                raise ValueError
        except FileNotFoundError:
            self.mode = "temporary"
        except (OSError, ValueError):
            self.mode = "unavailable"
        else:
            self.mode = "managed"
            return raw.decode("ascii")

    def _save(self, key):
        raw = key.encode("ascii")
        if os.name == "nt":
            raw = _dpapi(raw, protect=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # NamedTemporaryFile creates an owner-only file on POSIX.
        tmp = tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False)
        try:
            with tmp:
                tmp.write(raw)
            os.replace(tmp.name, self.path)
        except OSError:
            os.unlink(tmp.name)
            raise
        self.mode = "managed"

    def control(self, action, service):
        if self.external:
            raise Error("external_key", "外部密钥由 AE_API_KEY 管理，请在启动环境中修改。")
        if action not in ("create", "copy", "rotate", "revoke"):
            raise Error("invalid_action", "未知的密钥操作。")
        previous = self.mode
        key = self.load()
        if previous != self.mode or (service and key and service.api_key != key):
            if service:
                # A peer may have revoked this live key. Never promote it as temporary.
                self.mode = previous
            raise Error("key_changed", "另一工作台已更改密钥，请停止当前服务并刷新。")
        if action == "copy":
            if not key:
                raise Error("no_key", "请先创建或重置本机密钥。")
            return dict(mode=self.mode, key=key)
        if action in ("rotate", "revoke") and service:
            raise Error("busy", "请先停止推理服务，仅卸载模型仍会保留原密钥。")
        if (action == "create") != (self.mode == "temporary"):
            raise Error("key_state", "密钥状态已变化，请刷新工作台。")
        try:
            if action == "revoke":
                self.path.unlink()
                self.mode = "temporary"
            else:
                # A live temporary credential can be promoted without restarting the model.
                self._save(service.api_key if service else secrets.token_hex(32))
        except OSError as exc:
            raise Error("key_write", "无法保存密钥更改，请检查 Studio 状态目录权限。") from exc
        return dict(mode=self.mode)
