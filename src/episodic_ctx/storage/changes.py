"""Cheap change detection for a cards directory, including restored mtimes."""
import os
from pathlib import Path

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _watch = _kernel.FindFirstChangeNotificationW
    _watch.argtypes = [wintypes.LPCWSTR, wintypes.BOOL, wintypes.DWORD]
    _watch.restype = wintypes.HANDLE
    _wait = _kernel.WaitForSingleObject
    _wait.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _wait.restype = wintypes.DWORD
    _close = _kernel.FindCloseChangeNotification
    _close.argtypes = [wintypes.HANDLE]
    _close.restype = wintypes.BOOL


class DirectoryStamp:
    """A one-shot snapshot. Any uncertainty forces full content verification."""

    def __init__(self, path: Path):
        self.path = path
        self.handle = None
        if os.name == "nt":
            # Names, size, attributes, last write, creation. No worker or polling loop.
            handle = _watch(str(path.resolve()), False, 0x5F)
            if handle != wintypes.HANDLE(-1).value:
                self.handle = handle
        else:
            self.entries = self._snapshot()

    def _snapshot(self):
        with os.scandir(self.path) as entries:
            return {e.name: (s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                    for e in entries if e.is_file() and (s := e.stat())}

    def unchanged(self):
        if os.name == "nt":
            return bool(self.handle and _wait(self.handle, 0) == 258)  # WAIT_TIMEOUT
        return self.entries == self._snapshot()

    def close(self):
        if self.handle:
            _close(self.handle)
            self.handle = None

    def __del__(self):
        self.close()
