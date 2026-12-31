"""Coalesce repeat clicks on the same Windows Studio shortcut."""
import ctypes
from ctypes import wintypes
import hashlib
import os


class StudioWindow:
    """Signal the owner to open a new browser tab. Never pass a URL through IPC."""

    def __init__(self, engine, state):
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        api.CreateEventW.restype = wintypes.HANDLE
        api.SetEvent.argtypes = api.CloseHandle.argtypes = [wintypes.HANDLE]
        api.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self.api = api
        identity = "\0".join(os.path.normcase(p.resolve()) for p in (engine, state))
        self.name = "Local\\AntiEntropy.Studio." + hashlib.sha256(identity.encode()).hexdigest()

    def __enter__(self):
        self.event = self.api.CreateEventW(None, False, False, self.name)
        if not self.event:
            raise ctypes.WinError(ctypes.get_last_error())
        self.owner = ctypes.get_last_error() != 183  # ERROR_ALREADY_EXISTS
        if not self.owner:
            # A notifier must not keep the old instance alive after its owner exits.
            try:
                if not self.api.SetEvent(self.event):
                    raise ctypes.WinError(ctypes.get_last_error())
            finally:
                self.api.CloseHandle(self.event)
                self.event = None
        return self

    def __exit__(self, *args):
        if self.event:
            self.api.CloseHandle(self.event)
            self.event = None

    def requested(self):
        return bool(self.event) and self.api.WaitForSingleObject(self.event, 0) == 0
