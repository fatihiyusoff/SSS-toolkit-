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

Two more things live here:

* :func:`kalman_rts`, the Kalman filter and smoother pass of :func:`sidescan.nav.filter_fixes`, as loops over 8 x 8 matrices (the numbers
  agree with the NumPy version to rounding, about 1e-12 relative, not bit for bit; ``tests/test_speed_nav.py``). Because a track that
  differs in its last digits moves a few samples into the next pixel, the engines numba and auto leave it out unless
  ``--nav-numba`` (``SIDESCAN_NAV_NUMBA=1``) is given; the engine ``python`` always runs it, for tests.
* :func:`run_blocks` / :func:`blocks` / :func:`uniform_filter1d_blocks`: a few threads for the stages whose rows or columns are
  independent (bottom pick, stripe removal, gain). They never change a number. ``SIDESCAN_ROW_THREADS=n`` sets how many (default:
  half the cores, at most 6, because the port and starboard side already run on two threads), ``SIDESCAN_THREADS=1`` turns every
  thread off. See ``docs/speed.md``.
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
# The compiled Kalman smoother of the navigation agrees with the NumPy one to rounding, not bit for bit, and a track that differs in its
# last digits moves a few samples into the next pixel (18 pixels of 2.6e9 differed on a real 2 GB line). So the engines numba and auto do
# NOT use it unless asked (--nav-numba, SIDESCAN_NAV_NUMBA=1); it saves only a few seconds. The engine "python" always runs it (tests).
_nav_numba = os.environ.get("SIDESCAN_NAV_NUMBA", "").strip() == "1"


def set_nav_numba(flag: bool) -> None:
    """Allow (True) or forbid (False) the compiled Kalman smoother under the engines numba / auto. The environment variable is set too,
    so that the processes of a batch (``--jobs``) do the same."""
    global _nav_numba
    _nav_numba = bool(flag)
    os.environ["SIDESCAN_NAV_NUMBA"] = "1" if flag else ""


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


# ----------------------------------------------------------------------------------------------------------------------------------
# slant range -> ground range: np.interp of every ping at its own ground grid, as a loop that does not hold the interpreter
# ----------------------------------------------------------------------------------------------------------------------------------
def _interp_ground(g2, alt, r, data, out, a, b):
    """``out[i] = np.interp(np.sqrt(g * g + alt[i] ** 2), r, data[i], left=nan, right=nan)`` for the rows ``a:b`` that have a finite
    altitude (``g2`` = ``g * g``; the other rows of ``out`` are left as they are). The arithmetic is that of ``numpy.interp`` (the
    segment of every x is found, then ``slope * (x - r[j]) + data[j]`` in float64, with its fallbacks when that is NaN), and the x of a
    ping rise with the sample, so the segment is found by stepping forward, not by a search."""
    nb = r.shape[0]
    m_out = g2.shape[0]
    x_first = r[0]
    x_last = r[nb - 1]
    for i in range(a, b):
        h = alt[i]
        if not (h - h == 0.0):  # NaN or infinite
            continue
        h2 = h * h
        j = 0
        for m in range(m_out):
            x = math.sqrt(g2[m] + h2)
            if x > x_last or x < x_first:
                out[i, m] = np.nan
                continue
            while j < nb - 1 and r[j + 1] <= x:
                j += 1
            f0 = np.float64(data[i, j])
            if j == nb - 1 or r[j] == x:
                res = f0
            else:
                f1 = np.float64(data[i, j + 1])
                slope = (f1 - f0) / (r[j + 1] - r[j])
                res = slope * (x - r[j]) + f0
                if res != res:  # NaN: try the other end of the segment, as numpy does
                    res = slope * (x - r[j + 1]) + f1
                    if res != res and f0 == f1:
                        res = f0
            out[i, m] = res


_interp_jit = None
_interp_state = {"checked": False, "bad": False}


def _interp_probe(fn) -> bool:
    """Run ``fn`` on a small case with the edge cases (outside the range on both sides, NaN samples, the last point) and compare it
    with ``numpy.interp`` bit for bit: a compiler or a platform that does the arithmetic differently is caught here."""
    rng = np.random.default_rng(7)
    nb, m_out, rows = 120, 150, 6
    r = 1.0 + np.cumsum(0.02 + 0.01 * rng.random(nb))
    g = np.arange(m_out) * 0.05
    alt = np.array([3.0, 2.2, np.nan, 5.5, 0.4, 1.0])
    data = (rng.random((rows, nb)) * 1000.0).astype(np.float32)
    data[0, 10] = np.nan
    data[1, 20:23] = np.nan
    data[3, 30:34] = 5.0
    want = np.full((rows, m_out), np.nan, np.float32)
    have = want.copy()
    for i in range(rows):
        if np.isfinite(alt[i]):
            want[i] = np.interp(np.sqrt(g * g + alt[i] * alt[i]), r, data[i], left=np.nan, right=np.nan)
    fn(g * g, alt, r, data, have, 0, rows)
    return bool(np.array_equal(want, have, equal_nan=True))


def interp_ground(g2: np.ndarray, alt: np.ndarray, r: np.ndarray, data: np.ndarray, out: np.ndarray, a: int, b: int) -> bool:
    """Run :func:`_interp_ground` on the rows ``a:b`` with the current engine; True when it did the work, False when the caller must use
    ``numpy.interp`` (engine numpy, or a compiled loop that failed or did not agree with ``numpy.interp`` on the check above).

    The caller guarantees that ``r`` is strictly increasing and ``g2`` does not decrease."""
    global _interp_jit
    eng = engine()
    if eng == "numpy" or _interp_state["bad"]:
        return False
    if eng == "python":
        _interp_ground(g2, alt, r, data, out, a, b)
        return True
    try:
        with _lock:
            if _interp_jit is None:
                _interp_jit = _nb.njit(cache=True, nogil=True)(_interp_ground)
            if not _interp_state["checked"]:
                ok = _interp_probe(_interp_jit)
                _interp_state["checked"] = True
                if not ok:
                    _interp_state["bad"] = True
                    warnings.warn("the compiled slant-to-ground loop does not agree with numpy.interp on this machine; using numpy", RuntimeWarning)
                    return False
        _interp_jit(g2, alt, r, data, out, a, b)
        return True
    except Exception as e:  # a numba that cannot compile it: carry on with NumPy, say so once
        if not _interp_state["bad"]:
            warnings.warn(f"the numba slant-to-ground loop failed ({type(e).__name__}: {str(e)[:200]}); using numpy", RuntimeWarning)
        _interp_state["bad"] = True
        return False


# ----------------------------------------------------------------------------------------------------------------------------------
# row / column blocks on a few threads (for the stages whose rows or columns are independent: the numbers do not depend on it)
# ----------------------------------------------------------------------------------------------------------------------------------
_pool = None
_pool_size = 0
_pool_pid = 0
_pool_lock = threading.Lock()
_tls = threading.local()
_workers_override: "int | None" = None


def _cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))  # the cores this process may use (Linux)
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def set_row_workers(n: "int | None") -> None:
    """Threads that one stage may use for its row / column blocks (None = the default: half the cores, at most 6, because the
    port and starboard side already run on two threads). 1 = no threads. ``SIDESCAN_ROW_THREADS`` in the environment does the same;
    ``SIDESCAN_THREADS=1`` (the switch of :func:`sidescan.gain.both_sides`) turns every thread off."""
    global _workers_override
    _workers_override = None if n is None else max(1, int(n))


def row_workers() -> int:
    if _workers_override is not None:
        return _workers_override
    if os.environ.get("SIDESCAN_THREADS", "2") == "1":
        return 1
    v = os.environ.get("SIDESCAN_ROW_THREADS", "").strip()
    if v:
        try:
            return max(1, int(v))
        except ValueError:
            pass
    return max(1, min(6, _cpus() // 2))


def blocks(n: int, min_block: int, workers: "int | None" = None, per_worker: int = 2):
    """``(a, b)`` slices that cover ``range(n)``: about ``per_worker`` per worker, none shorter than ``min_block`` (one slice when
    the work is too small to share)."""
    w = row_workers() if workers is None else max(1, int(workers))
    k = max(1, min(w * max(per_worker, 1), n // max(int(min_block), 1)))
    edges = np.linspace(0, n, k + 1).astype(np.int64)
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:]) if b > a] or [(0, n)]


def run_blocks(fn, parts) -> list:
    """``[fn(a, b) for a, b in parts]``, on the shared thread pool when there is more than one part and more than one worker
    (the results come back in the order of ``parts``). ``fn`` must write its output into arrays of its own or into disjoint
    slices of a shared one, and must not call :func:`run_blocks` itself (a call from inside a block runs its parts one after the
    other, so the pool cannot wait on itself)."""
    global _pool, _pool_size, _pool_pid
    parts = list(parts)
    w = row_workers()
    if len(parts) < 2 or w < 2 or getattr(_tls, "inside", False):
        return [fn(a, b) for a, b in parts]
    with _pool_lock:
        if _pool is None or _pool_size != w or _pool_pid != os.getpid():  # (a forked child must not use its parent's pool)
            if _pool is not None and _pool_pid == os.getpid():
                _pool.shutdown(wait=False)
            from concurrent.futures import ThreadPoolExecutor

            _pool = ThreadPoolExecutor(max_workers=w, thread_name_prefix="sidescan-rows")
            _pool_size = w
            _pool_pid = os.getpid()
        pool = _pool

    def job(a, b):
        _tls.inside = True
        try:
            return fn(a, b)
        finally:
            _tls.inside = False

    futs = [pool.submit(job, a, b) for a, b in parts]
    return [f.result() for f in futs]


def uniform_filter1d_blocks(x: np.ndarray, size: int, axis: int, *, min_cells: int = 400_000) -> np.ndarray:
    """``scipy.ndimage.uniform_filter1d(x, size, axis=axis, mode="nearest")`` of a 2-D array, worked on blocks of the *other*
    axis (each line is filtered on its own, so the output is bit for bit the same) and on several threads (scipy lets go of the
    GIL). Small arrays go straight to scipy."""
    from scipy.ndimage import uniform_filter1d

    other = x.shape[1 - axis]
    if x.ndim != 2 or x.size < min_cells or row_workers() < 2:
        return uniform_filter1d(x, size=size, axis=axis, mode="nearest")
    out = np.empty_like(x)

    def part(a, b):
        if axis == 0:
            out[:, a:b] = uniform_filter1d(x[:, a:b], size=size, axis=0, mode="nearest")
        else:
            out[a:b] = uniform_filter1d(x[a:b], size=size, axis=1, mode="nearest")

    run_blocks(part, blocks(other, 8 if axis == 0 else 64))
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# Kalman filter + Rauch-Tung-Striebel smoother of sidescan.nav.filter_fixes
# ----------------------------------------------------------------------------------------------------------------------------------
def _kalman_rts(F, Q, Qbias, s_grid, x0, P0, ip, iv, ib, nb, order, starts, dlt, zz, R, use_nh, cth, sth, r_nh):
    """One pass of the filter and the smoother of :func:`sidescan.nav.filter_fixes`, written out as loops over 8 x 8 matrices.

    ``F, Q, Qbias``: (ns, ns) step matrices; ``s_grid``: (n,) noise scale per step; ``x0, P0``: start state and covariance;
    ``ip, iv, ib``: (2,) state index of position, velocity and bias of each axis (``ib`` -1 without a bias state); ``order,
    starts``: the fixes of step k are ``order[starts[k]:starts[k + 1]]``; ``dlt``: (nfix,) time of the fix from its step;
    ``zz``: (nfix, 2) fixes; ``R``: (nfix,) their noise variance; ``cth, sth, r_nh``: the heading pseudo-measurement.
    Returns ``(xs, Ps)``, the smoothed states (n, ns) and covariances (n, ns, ns).

    The matrix products are summed in a plain order, so the numbers agree with the NumPy / BLAS version to rounding
    (about 1e-12 relative), not bit for bit."""
    n = starts.shape[0] - 1
    ns = x0.shape[0]
    xp = np.empty((n, ns))
    Pp = np.empty((n, ns, ns))
    xf = np.empty((n, ns))
    Pf = np.empty((n, ns, ns))
    x = x0.copy()
    P = P0.copy()
    tx = np.empty(ns)
    T = np.empty((ns, ns))
    h = np.zeros(ns)
    Ph = np.empty(ns)
    for k in range(n):
        if k > 0:
            for a in range(ns):
                acc = 0.0
                for b in range(ns):
                    acc += F[a, b] * x[b]
                tx[a] = acc
            for a in range(ns):
                x[a] = tx[a]
            for a in range(ns):
                for c in range(ns):
                    acc = 0.0
                    for b in range(ns):
                        acc += F[a, b] * P[b, c]
                    T[a, c] = acc
            sc = s_grid[k] * s_grid[k] - 1.0
            for a in range(ns):
                for c in range(ns):
                    acc = 0.0
                    for b in range(ns):
                        acc += T[a, b] * F[c, b]
                    acc = acc + Q[a, c]
                    P[a, c] = acc + sc * Qbias[a, c]
        for a in range(ns):
            xp[k, a] = x[a]
            for c in range(ns):
                Pp[k, a, c] = P[a, c]
        t0 = starts[k]
        nfx = 2 * (starts[k + 1] - t0)
        nmeas = nfx + (1 if use_nh else 0)
        for mi in range(nmeas):
            for a in range(ns):
                h[a] = 0.0
            if mi < nfx:
                i = order[t0 + mi // 2]
                ax = mi % 2
                h[ip[ax]] = 1.0
                h[iv[ax]] = dlt[i]
                if nb == 4:
                    h[ib[ax]] = 1.0
                z = zz[i, ax]
                rv = R[i]
            else:
                h[iv[0]] = cth[k]
                h[iv[1]] = -sth[k]
                z = 0.0
                rv = r_nh
            s = 0.0
            hx = 0.0
            for a in range(ns):
                acc = 0.0
                for b in range(ns):
                    acc += P[a, b] * h[b]
                Ph[a] = acc
            for a in range(ns):
                s += h[a] * Ph[a]
                hx += h[a] * x[a]
            s += rv
            innov = z - hx
            for a in range(ns):
                kg = Ph[a] / s
                x[a] += kg * innov
                for b in range(ns):
                    P[a, b] -= kg * Ph[b]
        for a in range(ns):
            for c in range(a + 1, ns):
                m = 0.5 * (P[a, c] + P[c, a])
                P[a, c] = m
                P[c, a] = m
            P[a, a] = 0.5 * (P[a, a] + P[a, a])
        for a in range(ns):
            xf[k, a] = x[a]
            for c in range(ns):
                Pf[k, a, c] = P[a, c]
    xs = xf.copy()
    Ps = Pf.copy()
    A = np.empty((ns, ns))
    Bm = np.empty((ns, ns))
    Cg = np.empty((ns, ns))
    d = np.empty(ns)
    dP = np.empty((ns, ns))
    U = np.empty((ns, ns))
    for k in range(n - 2, -1, -1):
        # Cg = (Pp[k+1]^-1 (F Pf[k]))^T by Gaussian elimination with partial pivoting
        for a in range(ns):
            for c in range(ns):
                acc = 0.0
                for b in range(ns):
                    acc += F[a, b] * Pf[k, b, c]
                Bm[a, c] = acc
                A[a, c] = Pp[k + 1, a, c]
        for col in range(ns):
            piv = col
            big = abs(A[col, col])
            for a in range(col + 1, ns):
                if abs(A[a, col]) > big:
                    big = abs(A[a, col])
                    piv = a
            if piv != col:
                for c in range(ns):
                    tmp = A[col, c]
                    A[col, c] = A[piv, c]
                    A[piv, c] = tmp
                    tmp = Bm[col, c]
                    Bm[col, c] = Bm[piv, c]
                    Bm[piv, c] = tmp
            for a in range(col + 1, ns):
                f = A[a, col] / A[col, col]
                if f != 0.0:
                    for c in range(col, ns):
                        A[a, c] -= f * A[col, c]
                    for c in range(ns):
                        Bm[a, c] -= f * Bm[col, c]
        for c in range(ns):
            for a in range(ns - 1, -1, -1):
                acc = Bm[a, c]
                for b in range(a + 1, ns):
                    acc -= A[a, b] * Bm[b, c]
                Bm[a, c] = acc / A[a, a]
        for a in range(ns):
            for c in range(ns):
                Cg[a, c] = Bm[c, a]  # transposed
        for a in range(ns):
            d[a] = xs[k + 1, a] - xp[k + 1, a]
        for a in range(ns):
            acc = 0.0
            for b in range(ns):
                acc += Cg[a, b] * d[b]
            xs[k, a] = xf[k, a] + acc
        for a in range(ns):
            for c in range(ns):
                dP[a, c] = Ps[k + 1, a, c] - Pp[k + 1, a, c]
        for a in range(ns):
            for c in range(ns):
                acc = 0.0
                for b in range(ns):
                    acc += Cg[a, b] * dP[b, c]
                U[a, c] = acc
        for a in range(ns):
            for c in range(ns):
                acc = 0.0
                for b in range(ns):
                    acc += U[a, b] * Cg[c, b]
                Ps[k, a, c] = Pf[k, a, c] + acc
    return xs, Ps


_kalman_jitted = None


def _kalman_compiled():
    global _kalman_jitted
    with _lock:
        if _kalman_jitted is None:
            _kalman_jitted = _nb.njit(cache=True, nogil=True)(_kalman_rts)
        return _kalman_jitted


def kalman_rts(F, Q, Qbias, s_grid, x0, P0, ip, iv, ib, nb, order, starts, dlt, zz, R, use_nh, cth, sth, r_nh):
    """Run :func:`_kalman_rts` with the current engine; ``(xs, Ps)``, or None when the caller must use its NumPy code."""
    global _engine, _warned
    eng = engine()
    if eng == "numpy" or (eng == "numba" and not _nav_numba):
        return None
    f64 = np.ascontiguousarray
    args = (f64(F, np.float64), f64(Q, np.float64), f64(Qbias, np.float64), f64(s_grid, np.float64), f64(x0, np.float64),
            f64(P0, np.float64), f64(ip, np.int64), f64(iv, np.int64), f64(ib, np.int64), int(nb), f64(order, np.int64),
            f64(starts, np.int64), f64(dlt, np.float64), f64(zz, np.float64), f64(R, np.float64), bool(use_nh),
            f64(cth, np.float64), f64(sth, np.float64), float(r_nh))
    if eng == "python":
        return _kalman_rts(*args)
    try:
        return _kalman_compiled()(*args)
    except Exception as e:
        if not _warned:
            warnings.warn(f"the numba engine failed ({type(e).__name__}: {str(e)[:200]}); using numpy", RuntimeWarning)
            _warned = True
        _engine = "numpy"
        return None
