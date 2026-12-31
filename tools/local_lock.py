"""Process-scoped file leases. Closing the handle releases the lock, even after interruption."""
from contextlib import contextmanager
import os


@contextmanager
def exclusive(folder, name="lease"):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / name).open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
