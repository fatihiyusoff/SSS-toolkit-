"""Stage timing for ``sidescan --profile``: where the time and the memory go in one command.

Usage in the code::

    with profiling.stage("read"):
        ...

The stage marks cost nothing when profiling is off. ``report()`` gives a text table (seconds, share of the run, the
process's peak memory when the stage ended) plus the machine facts needed to read the numbers (cores, Python, NumPy).
"""
from __future__ import annotations

import contextlib
import os
import platform
import time
from typing import List, Optional, Tuple

_on = False
_t0 = 0.0
_rows: List[Tuple[str, float, Optional[float], float]] = []  # name, seconds, peak MB, start time (for the order)


def peak_mb() -> Optional[float]:
    """Peak resident memory of this process so far in MB (None where the platform gives no way to read it)."""
    try:
        import resource

        v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return v / (1024.0 if platform.system() != "Darwin" else 1024.0 * 1024.0)
    except Exception:
        pass
    try:  # psutil, when it is installed (no peak on every platform, so use the OS peak below first on Windows)
        import psutil

        mi = psutil.Process().memory_info()
        pk = getattr(mi, "peak_wset", None)  # Windows
        if pk:
            return pk / 1048576.0
    except Exception:
        pass
    try:  # Windows without psutil
        import ctypes
        from ctypes import wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE  # a 64-bit handle: without this ctypes passes it as a 32-bit int
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        if fn(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / 1048576.0
    except Exception:
        pass
    return None


def enable() -> None:
    global _on, _t0
    _on = True
    _t0 = time.perf_counter()
    _rows.clear()


def enabled() -> bool:
    return _on


@contextlib.contextmanager
def stage(name: str):
    """Time the block under ``name`` (stages of the same name add up)."""
    if not _on:
        yield
        return
    t = time.perf_counter()
    try:
        yield
    finally:
        _rows.append((name, time.perf_counter() - t, peak_mb(), t))


def report(cmd: str = "") -> str:
    total = max(time.perf_counter() - _t0, 1e-9)
    merged: dict = {}
    for name, sec, pk, t0 in sorted(_rows, key=lambda r: r[3]):  # in the order the stages started
        s_, p_, f_ = merged.get(name, (0.0, None, t0))
        merged[name] = (s_ + sec, pk if pk is not None else p_, f_)
    timed = sum(v[0] for k, v in merged.items() if not k.startswith(" "))  # indented stages are parts of the one above them
    try:
        import numpy

        npv = numpy.__version__
    except Exception:  # pragma: no cover
        npv = "?"
    lines = [f"sidescan profile  {cmd}".rstrip(),
             f"machine: {platform.system()} {platform.release()}, {platform.machine()}, {os.cpu_count()} logical cores, "
             f"Python {platform.python_version()}, NumPy {npv}",
             "", f"{'stage':<28}{'seconds':>9}{'share':>8}{'peak MB':>10}", "-" * 55]
    for name, (s, pk, _t) in merged.items():
        lines.append(f"{name:<28}{s:>9.1f}{100 * s / total:>7.0f}%{(f'{pk:.0f}' if pk is not None else '-'):>10}")
    other = total - timed
    if other > 0.05 * total:
        lines.append(f"{'(not marked)':<28}{other:>9.1f}{100 * other / total:>7.0f}%")
    pk = peak_mb()
    lines += ["-" * 55, f"{'total':<28}{total:>9.1f}{'':>8}{(f'{pk:.0f}' if pk is not None else '-'):>10}"]
    return "\n".join(lines)
