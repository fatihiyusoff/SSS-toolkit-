"""Reference copies of the functions as they were before the speed work (verbatim). Not used by the package."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from sidescan import processing as P
from sidescan.processing import Waterfall


def simplify(rows: np.ndarray, vals: np.ndarray, tol: float) -> np.ndarray:
    """Indices of the points that keep a polyline within ``tol`` (range direction) of the original (Douglas-Peucker)."""
    n = rows.size
    if n <= 2:
        return np.arange(n)
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        x = rows[a + 1 : b]
        line = vals[a] + (vals[b] - vals[a]) * (x - rows[a]) / max(rows[b] - rows[a], 1e-12)
        dev = np.abs(vals[a + 1 : b] - line)
        k = int(np.argmax(dev))
        if dev[k] > tol:
            m = a + 1 + k
            keep[m] = True
            stack += [(a, m), (m, b)]
    return np.nonzero(keep)[0]


def _smooth(x: np.ndarray, size: int) -> np.ndarray:
    if not np.isfinite(x).any() or size <= 1:
        return x
    f = P._fill_nan_1d(x)
    f = median_filter(f, size=int(size), mode="nearest")
    return uniform_filter1d(f, size=int(size), mode="nearest")


def detect_threshold(wf: P.Waterfall, prior: np.ndarray, *, blanking_m: float = 3.0, duration: int = 3, threshold_db: float = 12.0,
                     smooth_m: float = 0.3) -> np.ndarray:
    """First range where ``duration`` samples in a row come within ``threshold_db`` of the seabed return level.

    The seabed return level is the 90th percentile of the trace in the 5 m after ``prior`` (a rough seabed range per
    ping, from the steepest-rise detector); the search runs from the blanking range up to ``prior`` + 5 m. A larger
    threshold picks earlier (on the weak foot of the return), a smaller one later (nearer its peak). NaN where
    nothing qualifies."""
    r = wf.range_m
    step = wf.range_step
    A = np.nan_to_num(wf.data, nan=0.0)
    k = max(1, int(round(smooth_m / step)))
    S = uniform_filter1d(A, size=k, axis=1, mode="nearest") if k > 1 else A
    L = (20.0 * np.log10(np.maximum(S, 1e-2))).astype(np.float32)
    n = L.shape[0]
    out = np.full(n, np.nan)
    d = max(1, int(duration))
    kern = np.ones(d)
    for i in range(n):
        p = prior[i]
        if not np.isfinite(p) or p <= 0:
            continue
        ilo = int(np.searchsorted(r, max(blanking_m, r[0])))
        iref0, iref1 = int(np.searchsorted(r, p)), int(np.searchsorted(r, p + 5.0))
        ihi = min(iref1, L.shape[1])
        if iref1 - iref0 < 3 or ihi - ilo < d + 2:
            continue
        ref = float(np.percentile(L[i, iref0:iref1], 90))
        above = (L[i, ilo:ihi] >= ref - threshold_db).astype(float)
        run = np.convolve(above, kern, mode="valid") >= d
        if run.any():
            out[i] = r[ilo + int(np.argmax(run))]
    return out
