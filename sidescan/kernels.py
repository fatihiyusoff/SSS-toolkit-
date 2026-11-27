"""Compiled inner loop of the mosaic build (optional: needs the ``numba`` package).

The mosaic's hot step puts every sample of a batch of pings into its grid cell. The NumPy version of that step
(:func:`sidescan.mosaic._accumulate`) builds several large temporary arrays; :func:`scatter_batch` does the same arithmetic one
sample at a time, so it needs none, and with numba it is compiled to machine code.

It is written to give the **same numbers** as the NumPy version: the same float operations in the same order, the sums of a batch
kept in float64 in the order ``numpy.bincount`` visits them and then added to the float32 grid. ``tests/test_kernels.py`` checks
that, running the loop as plain Python (the engine ``"python"``, slow, for tests only).

Engines (``--engine`` on the command line, ``SIDESCAN_ENGINE`` in the environment, :func:`set_engine` in code):

* ``numpy``   the default: no compiled code.
* ``numba``   the compiled loop; an error if numba is not installed.
* ``auto``    numba when it is installed, otherwise numpy.
* ``python``  the same loop without compiling, for tests.

If the compiled loop fails for any reason (a numba version that rejects it, say) the build warns once and goes on with NumPy.
"""
from __future__ import annotations

import math
import os
import threading
import warnings

import numpy as np

try:  # numba is optional
    import numba as _nb

    HAVE_NUMBA = True
except Exception:  # not installed, or an install that does not import
    _nb = None
    HAVE_NUMBA = False

ENGINES = ("numpy", "numba", "auto", "python")
_engine = os.environ.get("SIDESCAN_ENGINE", "numpy").strip().lower() or "numpy"
_warned = False


def set_engine(name: str) -> None:
    global _engine
    name = (name or "numpy").strip().lower()
    if name not in ENGINES:
        raise ValueError(f"unknown engine {name!r}; use one of {', '.join(ENGINES)}")
    if name == "numba" and not HAVE_NUMBA:
        raise ValueError("the numba engine needs the numba package (pip install numba); use --engine auto to fall back to numpy")
    _engine = name


def engine() -> str:
    """The engine that runs now: ``numpy``, ``numba`` or ``python``."""
    if _engine == "auto":
        return "numba" if HAVE_NUMBA else "numpy"
    if _engine == "numba" and not HAVE_NUMBA:
        return "numpy"
    return _engine


def _scatter_batch(Ev, Nv, sb, cb, gs, A, B, u32, west, north_edge, pixel_m, H, W, acc, cnt):
    """Add the samples of one batch of ping pairs to ``acc`` (float32 sums) and ``cnt`` (uint16 counts).

    ``Ev, Nv, sb, cb``: (pings, K) float64 position and sin/cos of the ray bearing at each sub-step; ``gs``: (bins,) ground ranges;
    ``A, B``: (pings, bins) amplitudes of the ping pair; ``u32``: (K,) float32 interpolation weights."""
    n = Ev.shape[0]
    K = Ev.shape[1]
    nb = gs.shape[0]
    r_lo = H
    r_hi = -1
    c_lo = W
    c_hi = -1
    for p in range(n):
        for k in range(K):
            e = Ev[p, k]
            nn = Nv[p, k]
            s = sb[p, k]
            c = cb[p, k]
            uk = u32[k]
            for j in range(nb):
                a = A[p, j]
                v = a + (B[p, j] - a) * uk
                if not math.isfinite(v):
                    continue
                x = (gs[j] * s + e - west) / pixel_m
                y = (north_edge - (gs[j] * c + nn)) / pixel_m
                if not (x >= 0.0 and y >= 0.0):
                    continue
                col = int(math.floor(x)) if x < W else -1
                row = int(math.floor(y)) if y < H else -1
                if col < 0 or row < 0 or col >= W or row >= H:
                    continue
                if row < r_lo:
                    r_lo = row
                if row > r_hi:
                    r_hi = row
                if col < c_lo:
                    c_lo = col
                if col > c_hi:
                    c_hi = col
    if r_hi < 0:
        return
    wl = c_hi - c_lo + 1
    rh = r_hi - r_lo + 1
    sums = np.zeros((rh, wl), np.float64)
    cnts = np.zeros((rh, wl), np.int64)
    for p in range(n):
        for k in range(K):
            e = Ev[p, k]
            nn = Nv[p, k]
            s = sb[p, k]
            c = cb[p, k]
            uk = u32[k]
            for j in range(nb):
                a = A[p, j]
                v = a + (B[p, j] - a) * uk
                if not math.isfinite(v):
                    continue
                x = (gs[j] * s + e - west) / pixel_m
                y = (north_edge - (gs[j] * c + nn)) / pixel_m
                if not (x >= 0.0 and y >= 0.0):
                    continue
                col = int(math.floor(x)) if x < W else -1
                row = int(math.floor(y)) if y < H else -1
                if col < 0 or row < 0 or col >= W or row >= H:
                    continue
                sums[row - r_lo, col - c_lo] += v
                cnts[row - r_lo, col - c_lo] += 1
    for r in range(rh):
        for q in range(wl):
            m = cnts[r, q]
            if m > 0:
                acc[r_lo + r, c_lo + q] = acc[r_lo + r, c_lo + q] + np.float32(sums[r, q])
                cnt[r_lo + r, c_lo + q] = (int(cnt[r_lo + r, c_lo + q]) + m) & 65535


_jitted = None
_lock = threading.Lock()


def _compiled():
    global _jitted
    with _lock:  # several tile threads may arrive at the first call together
        if _jitted is None:
            _jitted = _nb.njit(cache=True, nogil=True)(_scatter_batch)
        return _jitted


def scatter_batch(Ev, Nv, sb, cb, gs, A, B, u32, west, north_edge, pixel_m, H, W, acc, cnt) -> bool:
    """Run the loop with the current engine; True when it did the work, False when the caller must use the NumPy code.

    The (x, y) -> cell arithmetic and the order of the sums are those of the NumPy version, so the result is identical."""
    global _engine, _warned
    eng = engine()
    if eng == "numpy":
        return False
    args = (np.ascontiguousarray(Ev), np.ascontiguousarray(Nv), np.ascontiguousarray(sb), np.ascontiguousarray(cb),
            np.ascontiguousarray(gs), np.ascontiguousarray(A), np.ascontiguousarray(B), u32,
            float(west), float(north_edge), float(pixel_m), int(H), int(W), acc, cnt)
    if eng == "python":
        _scatter_batch(*args)
        return True
    try:
        _compiled()(*args)
        return True
    except Exception as e:  # a numba that cannot compile it: carry on with NumPy, say so once
        if not _warned:
            warnings.warn(f"the numba engine failed ({type(e).__name__}: {str(e)[:200]}); using numpy", RuntimeWarning)
            _warned = True
        _engine = "numpy"
        return False
