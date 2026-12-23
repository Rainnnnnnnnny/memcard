"""Windows-only process containment for a single CLI invocation.

The launcher joins the job *before* spawning cmd.exe or the CLI. Attaching the
process returned by asyncio instead would race a fast-spawning npm shim.
"""

import ctypes as ct
from ctypes import wintypes as wt
from pathlib import Path
import subprocess
import sys
import uuid

_kernel = ct.WinDLL("kernel32", use_last_error=True)
_JOB_OBJECT_ASSIGN_PROCESS = 0x0001
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


class _BasicLimits(ct.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ct.c_int64),
        ("PerJobUserTimeLimit", ct.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ct.c_size_t),
        ("MaximumWorkingSetSize", ct.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ct.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class _ExtendedLimits(ct.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", ct.c_uint64 * 6),
        ("ProcessMemoryLimit", ct.c_size_t),
        ("JobMemoryLimit", ct.c_size_t),
        ("PeakProcessMemoryUsed", ct.c_size_t),
        ("PeakJobMemoryUsed", ct.c_size_t),
    ]


def _api(name, result, *args):
    fn = getattr(_kernel, name)
    fn.restype = result
    fn.argtypes = args
    return fn


_create = _api("CreateJobObjectW", wt.HANDLE, wt.LPVOID, wt.LPCWSTR)
_open = _api("OpenJobObjectW", wt.HANDLE, wt.DWORD, wt.BOOL, wt.LPCWSTR)
_set = _api("SetInformationJobObject", wt.BOOL, wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD)
_assign = _api("AssignProcessToJobObject", wt.BOOL, wt.HANDLE, wt.HANDLE)
_current = _api("GetCurrentProcess", wt.HANDLE)
_close = _api("CloseHandle", wt.BOOL, wt.HANDLE)


def _checked(value):
    if not value:
        raise ct.WinError(ct.get_last_error())
    return value


class CliJob:
    def __init__(self):
        self.name = "Local\\MemCard-" + uuid.uuid4().hex
        self.handle = _checked(_create(None, self.name))
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        try:
            _checked(_set(self.handle, _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                          ct.byref(limits), ct.sizeof(limits)))
        except OSError:
            self.close()
            raise

    def wrap(self, argv):
        return [sys.executable, "-I", "-S", str(Path(__file__).resolve()), self.name, *argv]

    def close(self):
        if self.handle is not None:
            _checked(_close(self.handle))
            self.handle = None


def _launch(name, argv):
    # Release the launcher handle before starting the CLI. Only the controller
    # retains a handle, so closing it kills all remaining job members.
    handle = _checked(_open(_JOB_OBJECT_ASSIGN_PROCESS, False, name))
    try:
        _checked(_assign(handle, _current()))
    finally:
        _checked(_close(handle))
    return subprocess.call(
        argv, stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


if __name__ == "__main__":
    try:
        sys.exit(_launch(sys.argv[1], sys.argv[2:]))
    except OSError as exc:
        sys.exit(f"MemCard CLI launcher: {exc}")
