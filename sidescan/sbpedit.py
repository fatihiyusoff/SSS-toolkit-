"""Editing a sub-bottom seabed pick: the part of the sub-bottom window that does not need a GUI.

* :class:`PickEditor`: the pick of one line (two-way time per trace) with the hand edits that can be made to it (draw a line, snap to the
  strongest reflector, smooth, go back to the automatic pick, fill gaps), with undo and redo, and a sidecar file that keeps the edited pick.
* :class:`Viewport`: which part of the section (trace x two-way time) is on the screen and how to go between that and pixels (zoom, pan).
* :func:`nice_ticks`: round numbers for an axis.
* :func:`write_pick_csv`: the pick as a CSV (the columns of ``sidescan sbp --pick-csv`` and one more, ``edited``).

Everything here is plain numpy, so it is tested without a screen. The Qt window (``sidescan/sbpqt.py``) only draws and passes the mouse on.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from . import safefile
from .sbp import DEFAULT_VELOCITY, SbpError, twt_to_depth

PICK_FORMAT = "sidescan-sbp-pick"
PICK_VERSION = 1
SIDECAR_SUFFIX = ".sbppick.json"


class PickFileError(SbpError):
    """A pick sidecar that cannot be used (damaged, or for a different number of traces)."""


def sidecar_path(data_path: str) -> str:
    """Where the edited pick of ``data_path`` is kept: beside it, ``<file>.sbppick.json``."""
    return str(data_path) + SIDECAR_SUFFIX


# ---------------------------------------------------------------------------------------------------------------------
# the pick and its edits
# ---------------------------------------------------------------------------------------------------------------------
class PickEditor:
    """The seabed pick of one line, ``twt`` seconds per trace (NaN = no pick), and what has been changed by hand.

    ``auto`` keeps the automatic pick so that an edit can be taken back by region. Every edit is one step of the undo list; ``undo`` /
    ``redo`` walk it. All ranges are trace numbers, ``i0`` included and ``i1`` excluded."""

    def __init__(self, twt_s, auto=None, edited=None, max_undo: int = 200):
        self.twt = np.array(twt_s, np.float64)
        n = self.twt.size
        self.auto = self.twt.copy() if auto is None else np.array(auto, np.float64)
        self.edited = np.zeros(n, bool) if edited is None else np.array(edited, bool)
        if self.auto.size != n or self.edited.size != n:
            raise SbpError("the automatic pick and the edit mask must have one value per trace")
        self.max_undo = int(max_undo)
        self._undo: List[tuple] = []
        self._redo: List[tuple] = []
        self.version = 0  # grows with every change, so a view knows when to redraw

    @property
    def n_traces(self) -> int:
        return int(self.twt.size)

    # -- undo / redo -----------------------------------------------------------------------------------------------
    def _commit(self, i0: int, i1: int, new_twt: np.ndarray, new_edited) -> int:
        """Replace ``twt[i0:i1]`` and the mask; return how many picks actually changed (0 = nothing done, nothing recorded)."""
        i0, i1 = max(0, int(i0)), min(self.n_traces, int(i1))
        if i1 <= i0:
            return 0
        new_twt = np.asarray(new_twt, np.float64).reshape(-1)
        if new_twt.size != i1 - i0:
            raise SbpError("internal: the new picks do not fit the range")
        new_edited = np.broadcast_to(np.asarray(new_edited, bool), new_twt.shape).copy()
        old_twt, old_ed = self.twt[i0:i1].copy(), self.edited[i0:i1].copy()
        same = (old_twt == new_twt) | (np.isnan(old_twt) & np.isnan(new_twt))
        if same.all() and np.array_equal(old_ed, new_edited):
            return 0
        self.twt[i0:i1] = new_twt
        self.edited[i0:i1] = new_edited
        self._undo.append((i0, old_twt, old_ed, new_twt.copy(), new_edited))
        if len(self._undo) > self.max_undo:
            del self._undo[0]
        self._redo.clear()
        self.version += 1
        return int((~same).sum())

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> bool:
        if not self._undo:
            return False
        step = self._undo.pop()
        i0, old_twt, old_ed = step[0], step[1], step[2]
        self.twt[i0 : i0 + old_twt.size] = old_twt
        self.edited[i0 : i0 + old_twt.size] = old_ed
        self._redo.append(step)
        self.version += 1
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        step = self._redo.pop()
        i0, new_twt, new_ed = step[0], step[3], step[4]
        self.twt[i0 : i0 + new_twt.size] = new_twt
        self.edited[i0 : i0 + new_twt.size] = new_ed
        self._undo.append(step)
        self.version += 1
        return True

    # -- the edits --------------------------------------------------------------------------------------------------
    def set_line(self, points: Sequence[Tuple[float, float]], snap: Optional[Tuple] = None) -> int:
        """Draw: the pick follows the straight segments through ``points`` ``(trace, twt_s)`` between the first and the last trace of the
        line drawn (a line drawn backwards counts the same). A single point sets one trace. Returns how many picks changed.

        ``snap`` = ``(grid, t0_s, dt_s, window_s)``: the line is then moved to the strongest reflector near it (see :meth:`snap`) before it is
        recorded, so drawing and snapping are one step of the undo list."""
        pts = [(float(a), float(b)) for a, b in points if np.isfinite(a) and np.isfinite(b)]
        if not pts:
            return 0
        pts.sort(key=lambda p: p[0])
        tr = np.array([p[0] for p in pts])
        tw = np.array([p[1] for p in pts])
        i0 = int(np.ceil(tr[0] - 1e-9))
        i1 = int(np.floor(tr[-1] + 1e-9)) + 1
        if i1 <= i0:  # a click between two traces: the nearest one
            i0 = int(round(tr[0]))
            i1 = i0 + 1
        i0, i1 = max(i0, 0), min(i1, self.n_traces)
        if i1 <= i0:
            return 0
        x = np.arange(i0, i1, dtype=np.float64)
        new = np.interp(x, tr, tw) if tr.size > 1 else np.full(x.shape, tw[0])
        if snap is not None:
            grid, t0_s, dt_s, window_s = snap
            new = self._snapped(new, i0, grid, t0_s, dt_s, window_s, 5)
        return self._commit(i0, i1, new, True)

    def restore_auto(self, i0: int, i1: int) -> int:
        """Give the range back its automatic picks (and clear the 'edited' mark there)."""
        i0, i1 = max(0, int(i0)), min(self.n_traces, int(i1))
        if i1 <= i0:
            return 0
        return self._commit(i0, i1, self.auto[i0:i1], False)

    def fill_gaps(self, i0: int = 0, i1: Optional[int] = None) -> int:
        """Fill traces without a pick inside the range by a straight line between the picks on both sides."""
        i0, i1 = max(0, int(i0)), self.n_traces if i1 is None else min(self.n_traces, int(i1))
        if i1 <= i0:
            return 0
        seg = self.twt[i0:i1].copy()
        ok = np.isfinite(seg)
        if ok.sum() < 2 or ok.all():
            return 0
        x = np.arange(seg.size)
        lo, hi = x[ok][0], x[ok][-1]
        fill = ~ok & (x > lo) & (x < hi)
        if not fill.any():
            return 0
        new = seg.copy()
        new[fill] = np.interp(x[fill], x[ok], seg[ok])
        return self._commit(i0, i1, new, self.edited[i0:i1] | fill)

    def smooth(self, i0: int, i1: int, sigma_traces: float = 3.0) -> int:
        """Smooth the picks of the range with a Gaussian of ``sigma_traces`` traces (gaps are filled first, the ends stay in place)."""
        i0, i1 = max(0, int(i0)), min(self.n_traces, int(i1))
        if i1 - i0 < 3 or sigma_traces <= 0:
            return 0
        seg = self.twt[i0:i1].copy()
        ok = np.isfinite(seg)
        if ok.sum() < 3:
            return 0
        x = np.arange(seg.size)
        seg[~ok] = np.interp(x[~ok], x[ok], seg[ok])
        sm = ndi.gaussian_filter1d(seg, float(sigma_traces), mode="nearest")
        return self._commit(i0, i1, sm, True)

    @staticmethod
    def _snapped(cur: np.ndarray, i0: int, grid: np.ndarray, t0_s: float, dt_s: float, window_s: float, median_traces: int) -> np.ndarray:
        """The picks ``cur`` (traces ``i0 ...``) moved to the strongest sample of ``grid`` within ``window_s``; NaN stays NaN."""
        g = np.asarray(grid)
        i1 = i0 + cur.size
        if g.ndim != 2 or g.shape[0] < i1:
            raise SbpError("the envelope grid does not cover the traces to snap")
        n_rows = g.shape[1]
        ok = np.isfinite(cur)
        if not ok.any():
            return cur.copy()
        w = max(1, int(round(window_s / dt_s)))
        c = np.rint((np.where(ok, cur, 0.0) - t0_s) / dt_s).astype(np.int64)
        idx = np.clip(c[:, None] + np.arange(-w, w + 1)[None, :], 0, n_rows - 1)
        rows = np.arange(i0, i1)
        vals = np.take_along_axis(g[i0:i1], idx, axis=1).astype(np.float64)
        vals = np.where(np.isfinite(vals), vals, -np.inf)
        best = np.take_along_axis(idx, vals.argmax(axis=1)[:, None], axis=1)[:, 0].astype(np.int64)
        # a parabola through the sample and its two neighbours gives a fraction of a sample
        kk = np.clip(best, 1, max(n_rows - 2, 1))
        a, b, d = (g[rows, kk + o].astype(np.float64) for o in (-1, 0, 1))
        den = a - 2 * b + d
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(np.isfinite(den) & (den < 0) & (kk == best), 0.5 * (a - d) / den, 0.0)
        new_t = t0_s + (best + np.clip(np.nan_to_num(frac), -0.5, 0.5)) * dt_s
        if median_traces and median_traces > 1 and new_t.size >= median_traces:
            tmp = np.where(ok, new_t, np.interp(np.arange(new_t.size), np.flatnonzero(ok), new_t[ok]))  # gaps bridged for the filter only
            new_t = ndi.median_filter(tmp, size=int(median_traces), mode="nearest")
        return np.where(ok, new_t, np.nan)

    def snap(self, i0: int, i1: int, grid: np.ndarray, t0_s: float, dt_s: float, window_s: float = 0.002, median_traces: int = 5) -> int:
        """Move every pick of the range to the strongest sample of ``grid`` (envelope, traces x time rows, row ``k`` at ``t0_s + k * dt_s``)
        within ``window_s`` of where it is now, then take a running median over ``median_traces`` traces so the line stays smooth.
        Traces without a pick stay without one."""
        i0, i1 = max(0, int(i0)), min(self.n_traces, int(i1))
        if i1 <= i0:
            return 0
        cur = self.twt[i0:i1].copy()
        new_t = self._snapped(cur, i0, grid, t0_s, dt_s, window_s, median_traces)
        return self._commit(i0, i1, new_t, self.edited[i0:i1] | np.isfinite(cur))

    def replace_auto(self, twt_s) -> int:
        """A new automatic pick for the whole line (the hand edits are kept where they are marked 'edited'); returns how many picks changed."""
        new = np.asarray(twt_s, np.float64).reshape(-1)
        if new.size != self.n_traces:
            raise SbpError("the new automatic pick has the wrong number of traces")
        self.auto = new.copy()
        keep = self.edited
        merged = np.where(keep, self.twt, new)
        return self._commit(0, self.n_traces, merged, keep)

    # -- reading it --------------------------------------------------------------------------------------------------
    def depth_m(self, velocity: float = DEFAULT_VELOCITY, reference_depth_m: float = 0.0) -> np.ndarray:
        return twt_to_depth(self.twt, velocity, reference_depth_m)

    def edited_runs(self) -> List[Tuple[int, int]]:
        """The ranges ``(first, last + 1)`` of traces that were edited by hand."""
        e = np.concatenate([[False], self.edited, [False]]).astype(np.int8)
        d = np.diff(e)
        return [(int(a), int(b)) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))]

    # -- the sidecar file ----------------------------------------------------------------------------------------------
    def to_dict(self, source: str = "") -> Dict:
        def arr(a):
            return [None if not np.isfinite(v) else round(float(v), 7) for v in a]

        return {"format": PICK_FORMAT, "version": PICK_VERSION, "source": os.path.basename(str(source)), "n_traces": self.n_traces,
                "twt_s": arr(self.twt), "auto_twt_s": arr(self.auto), "edited_runs": self.edited_runs()}

    @classmethod
    def from_dict(cls, d: Dict, n_traces: Optional[int] = None) -> "PickEditor":
        try:
            if d.get("format") != PICK_FORMAT:
                raise PickFileError("this is not a sub-bottom pick file")
            if int(d.get("version", 0)) > PICK_VERSION:
                raise PickFileError("this pick file was written by a newer version of the program")
            tw = np.array([np.nan if v is None else v for v in d["twt_s"]], np.float64)
            au = np.array([np.nan if v is None else v for v in d["auto_twt_s"]], np.float64)
            ed = np.zeros(tw.size, bool)
            for a, b in d["edited_runs"]:
                ed[int(a):int(b)] = True
        except PickFileError:
            raise
        except (KeyError, TypeError, ValueError) as e:
            raise PickFileError(f"the pick file is damaged ({type(e).__name__}: {e})") from e
        if n_traces is not None and tw.size != int(n_traces):
            raise PickFileError(f"the pick file has {tw.size} traces, the line has {n_traces}")
        return cls(tw, auto=au, edited=ed)

    def save(self, path: str, source: str = "") -> str:
        """Write the sidecar (to a temporary file first, then moved over the old one, so a crash cannot leave half a file)."""
        folder = os.path.dirname(os.path.abspath(path))
        os.makedirs(folder, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".sbppick-", suffix=".tmp", dir=folder)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(source), fh, allow_nan=False)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return path

    @classmethod
    def load(cls, path: str, n_traces: Optional[int] = None) -> "PickEditor":
        """Read a sidecar. A file that cannot be read is first copied to ``<file>.damaged-<time>`` (so it can be recovered by hand) and
        :class:`PickFileError` is raised; the caller then starts from the automatic pick."""
        try:
            with open(path, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        except (OSError, ValueError) as e:
            safefile.keep_copy(path)
            raise PickFileError(f"the pick file could not be read ({type(e).__name__}: {e})") from e
        try:
            return cls.from_dict(d, n_traces)
        except PickFileError:
            safefile.keep_copy(path)
            raise


def _iso(t: float) -> str:
    if not np.isfinite(t):
        return ""
    return _dt.datetime.fromtimestamp(float(t), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def seabed_depth_m(traces, twt_s, velocity: float = DEFAULT_VELOCITY) -> Optional[np.ndarray]:
    """Depth of the pick below the sea surface: the sonar's own depth (the pressure depth in the JSF pings, ``aux["sensor_depth_m"]``) plus the
    distance from the sonar to the pick, ``velocity x twt / 2``. None when the file has no sonar depth. Not corrected for tide, for an offset
    between the pressure sensor and the transducer, or for a sound speed other than ``velocity``."""
    sd = traces.aux.get("sensor_depth_m")
    if sd is None or not np.isfinite(sd).any():
        return None
    return twt_to_depth(np.asarray(twt_s, np.float64), velocity, np.asarray(sd, np.float64))


def write_pick_csv(path: str, traces, editor: PickEditor, velocity: float = DEFAULT_VELOCITY) -> str:
    """The pick as a CSV: the columns of ``sidescan sbp --pick-csv`` plus ``edited`` (1 where it was changed by hand). If the file has the
    sonar's depth, ``sensor_depth_m`` and ``seabed_depth_m`` (depth below the sea surface, see :func:`seabed_depth_m`) come before ``edited``."""
    d = editor.depth_m(velocity)
    sb = seabed_depth_m(traces, editor.twt, velocity)
    head = ["trace", "time_utc", "x", "y", "twt_ms", f"depth_m_at_{velocity:g}"] + ([] if sb is None else ["sensor_depth_m", "seabed_depth_m"]) + ["edited"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for i in range(editor.n_traces):
            tw = editor.twt[i]
            row = [int(traces.trace_index[i]), _iso(float(traces.time[i])), f"{traces.x[i]:.8f}", f"{traces.y[i]:.8f}",
                   "" if not np.isfinite(tw) else f"{tw * 1e3:.3f}", "" if not np.isfinite(d[i]) else f"{d[i]:.2f}"]
            if sb is not None:
                sd = traces.aux["sensor_depth_m"][i]
                row += ["" if not np.isfinite(sd) else f"{sd:.2f}", "" if not np.isfinite(sb[i]) else f"{sb[i]:.2f}"]
            w.writerow(row + [int(editor.edited[i])])
    return path


# ---------------------------------------------------------------------------------------------------------------------
# what is on the screen
# ---------------------------------------------------------------------------------------------------------------------
class Viewport:
    """The window on the section: traces ``x0 .. x1`` and two-way times ``y0 .. y1`` (seconds, ``y0`` at the top) shown in a rectangle of
    ``w`` x ``h`` pixels. ``bounds`` = ``(x_min, x_max, y_min, y_max)``: the whole section; the view cannot leave it or get smaller than
    ``min_traces`` traces / ``min_seconds`` seconds."""

    def __init__(self, bounds: Tuple[float, float, float, float], w: int = 800, h: int = 400, min_traces: float = 20.0, min_seconds: float = 0.001):
        self.bounds = tuple(float(v) for v in bounds)
        self.w, self.h = max(1, int(w)), max(1, int(h))
        self.min_traces, self.min_seconds = float(min_traces), float(min_seconds)
        self.x0, self.x1, self.y0, self.y1 = self.bounds

    def fit(self) -> None:
        self.x0, self.x1, self.y0, self.y1 = self.bounds

    def resize(self, w: int, h: int) -> None:
        self.w, self.h = max(1, int(w)), max(1, int(h))

    def to_px(self, trace, twt):
        """Pixel ``(px, py)`` of ``(trace, twt_s)`` (arrays or numbers)."""
        px = (np.asarray(trace, float) - self.x0) / (self.x1 - self.x0) * self.w
        py = (np.asarray(twt, float) - self.y0) / (self.y1 - self.y0) * self.h
        return px, py

    def from_px(self, px, py):
        """``(trace, twt_s)`` under pixel ``(px, py)``."""
        tr = self.x0 + np.asarray(px, float) / self.w * (self.x1 - self.x0)
        tw = self.y0 + np.asarray(py, float) / self.h * (self.y1 - self.y0)
        return tr, tw

    def _clamp_axis(self, a0: float, a1: float, lo: float, hi: float, smallest: float) -> Tuple[float, float]:
        span = min(max(a1 - a0, smallest), hi - lo)
        a0 = min(max(a0, lo), hi - span)
        return a0, a0 + span

    def clamp(self) -> None:
        bx0, bx1, by0, by1 = self.bounds
        self.x0, self.x1 = self._clamp_axis(self.x0, self.x1, bx0, bx1, self.min_traces)
        self.y0, self.y1 = self._clamp_axis(self.y0, self.y1, by0, by1, self.min_seconds)

    def zoom(self, px: float, py: float, fx: float, fy: float) -> None:
        """Scale the view by ``fx`` / ``fy`` (>1 zooms in) keeping the point under pixel ``(px, py)`` where it is."""
        tr, tw = self.from_px(px, py)
        self.x0, self.x1 = tr - (tr - self.x0) / max(fx, 1e-9), tr + (self.x1 - tr) / max(fx, 1e-9)
        self.y0, self.y1 = tw - (tw - self.y0) / max(fy, 1e-9), tw + (self.y1 - tw) / max(fy, 1e-9)
        self.clamp()

    def pan_px(self, dx: float, dy: float) -> None:
        """Move the section by ``(dx, dy)`` pixels (the picture follows the hand)."""
        sx = (self.x1 - self.x0) / self.w
        sy = (self.y1 - self.y0) / self.h
        self.x0, self.x1 = self.x0 - dx * sx, self.x1 - dx * sx
        self.y0, self.y1 = self.y0 - dy * sy, self.y1 - dy * sy
        self.clamp()


def nice_ticks(lo: float, hi: float, n: int = 6) -> List[float]:
    """Round tick positions (1, 2 or 5 times a power of ten) between ``lo`` and ``hi``, about ``n`` of them."""
    lo, hi = float(lo), float(hi)
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return []
    raw = (hi - lo) / max(n, 1)
    mag = 10.0 ** np.floor(np.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw * 0.999)
    first = np.ceil(lo / step - 1e-9) * step
    out: List[float] = []
    v = first
    while v <= hi + step * 1e-9 and len(out) < 1000:
        out.append(float(round(v, 12)))
        v += step
    return out
