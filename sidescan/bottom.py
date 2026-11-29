"""Bottom tracking: detection, an editable track, and the sidecar file that processing reads.

The *bottom track* is the slant range (metres) of the first seabed return, one value per ping and per side.
It is made in its own window (right-click a line > Bottom track…), separate from gain and the other processing
settings:

1. **Detect** with one of three algorithms (steepest rise, threshold detection, sonar header altitude), per side, with
   blanking (ignore ring-down), duration (how many samples must agree) and threshold (dB);
2. **Check and edit**: the track is a set of *points* joined by straight lines. Points can be inserted, moved and
   removed, the whole track can be offset, cleared or tracked again from a ping onwards;
3. **Save** to ``<file>.bottom.json``. Processing (map, waterfall, exports, merge) then uses the saved track instead of
   its automatic pick; a line without a saved track keeps using the automatic pick.

Points are stored by *ping number* and slant range, so the file stays valid when the line is read again.
"""
from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from . import kernels as _kernels
from . import processing as P
from . import safefile

SIDES = ("port", "stbd")
SIDE_LABELS = {"port": "Port", "stbd": "Starboard"}
ALGORITHMS = ("rise", "threshold", "header")
ALGORITHM_LABELS = {"rise": "Steepest rise", "threshold": "Threshold detection", "header": "Sonar header altitude"}
SIDECAR_VERSION = 1


# ----------------------------------------------------------------------------------------
# settings
# ----------------------------------------------------------------------------------------
@dataclass
class SideSettings:
    blanking_m: float = 3.0  # ignore everything closer than this (transmit ring-down)
    duration: int = 3  # samples that have to agree (smoothing of the trace for the steepest rise)
    threshold_db: float = 6.0  # steepest rise: smallest accepted step; threshold detection: how far below the seabed level to trigger

    def validate(self) -> "SideSettings":
        if self.blanking_m < 0:
            raise ValueError("blanking must be 0 m or more")
        if int(self.duration) < 1:
            raise ValueError("duration must be at least 1 sample")
        if self.threshold_db <= 0:
            raise ValueError("threshold must be above 0 dB")
        return self


@dataclass
class TrackSettings:
    algorithm: str = "rise"
    smooth: bool = True  # median + mean filter along the track
    smooth_pings: int = 9
    sync: bool = True  # port and starboard settings are the same (editing one changes the other)
    port: SideSettings = field(default_factory=SideSettings)
    stbd: SideSettings = field(default_factory=SideSettings)

    def validate(self) -> "TrackSettings":
        if self.algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {', '.join(ALGORITHMS)}")
        if int(self.smooth_pings) < 1:
            raise ValueError("smoothing must cover at least 1 ping")
        self.port.validate()
        self.stbd.validate()
        return self

    def for_side(self, side: str) -> SideSettings:
        return self.port if side == "port" else self.stbd

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrackSettings":
        s = cls(algorithm=d.get("algorithm", "rise"), smooth=bool(d.get("smooth", True)), smooth_pings=int(d.get("smooth_pings", 9)),
                sync=bool(d.get("sync", True)))
        for side in SIDES:
            if isinstance(d.get(side), dict):
                setattr(s, side, SideSettings(**{k: d[side][k] for k in ("blanking_m", "duration", "threshold_db") if k in d[side]}))
        return s.validate()


# ----------------------------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------------------------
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
    data = wf.data
    n, nb = data.shape
    k = max(1, int(round(smooth_m / step)))
    d = max(1, int(duration))
    prior = np.asarray(prior, float)
    out = np.full(n, np.nan)
    good = np.isfinite(prior) & (prior > 0)
    p = np.where(good, prior, 0.0)
    ilo = int(np.searchsorted(r, max(blanking_m, r[0])))
    iref0, iref1 = np.searchsorted(r, p), np.searchsorted(r, p + 5.0)
    ihi = np.minimum(iref1, nb)
    use = good & ((iref1 - iref0) >= 3) & ((ihi - ilo) >= d + 2)
    margin = k + 2  # how far the smoothing reaches: columns this far outside the windows cannot change a value inside them
    rows_all = np.flatnonzero(use)
    block = 2048

    def part(a: int, b: int) -> None:
        for s0 in range(a, b, block):
            rows = rows_all[s0 : min(s0 + block, b)]
            c0 = int(max(0, min(ilo, int(iref0[rows].min())) - margin))
            c1 = int(min(nb, int(ihi[rows].max()) + margin))
            A = np.nan_to_num(data[rows, c0:c1], nan=0.0)  # only the columns the windows use (the same values there)
            S = uniform_filter1d(A, size=k, axis=1, mode="nearest") if k > 1 else A
            L = (20.0 * np.log10(np.maximum(S, 1e-2))).astype(np.float32, copy=False)
            m = rows.size
            ref = np.empty(m)
            wlen = iref1[rows] - iref0[rows]
            for ln in np.unique(wlen):  # rows whose reference window has the same length are one percentile call
                sel = np.flatnonzero(wlen == ln)
                cols = (iref0[rows[sel]] - c0)[:, None] + np.arange(int(ln))[None, :]
                ref[sel] = np.percentile(L[sel[:, None], cols], 90, axis=1)
            thr = (ref - threshold_db).astype(np.float32)
            width = int((ihi[rows] - ilo).max())
            cols = (ilo - c0) + np.arange(width)
            live = np.arange(width)[None, :] < (ihi[rows] - ilo)[:, None]
            above = (L[:, cols] >= thr[:, None]) & live
            cs = np.zeros((m, width + 1), np.int32)
            np.cumsum(above, axis=1, out=cs[:, 1:])
            run = (cs[:, d:] - cs[:, :-d] if width >= d else np.zeros((m, 0), np.int32)) >= d  # d samples in a row
            hit = run.any(axis=1)
            first = np.argmax(run, axis=1)
            out[rows[hit]] = r[ilo + first[hit]]

    _kernels.run_blocks(part, _kernels.blocks(rows_all.size, block, per_worker=1) if rows_all.size else [])
    return out


def detect(port: P.Waterfall, stbd: P.Waterfall, ts: TrackSettings, sides: Sequence[str] = SIDES) -> Dict[str, np.ndarray]:
    """Bottom picks (slant range, metres, per ping) for the requested sides. Raises ValueError on bad input."""
    ts.validate()
    out: Dict[str, np.ndarray] = {}
    for side in sides:
        wf = port if side == "port" else stbd
        ss = ts.for_side(side)
        has_hdr = np.isfinite(wf.altitude).any()
        hdr = np.asarray(wf.altitude, float) if has_hdr else None
        if ts.algorithm == "header":
            if hdr is None:
                raise ValueError("this file has no sonar-reported altitude; use another algorithm")
            picks = P._fill_nan_1d(hdr.copy())
        else:
            step = wf.range_step
            base = P.detect_bottom(wf, hdr, min_range_m=ss.blanking_m, min_step_db=ss.threshold_db if ts.algorithm == "rise" else 6.0,
                                   smooth_m=max(0.1, ss.duration * step), smooth_pings=1)
            if ts.algorithm == "rise":
                picks = base
            else:
                thr = detect_threshold(wf, base, blanking_m=ss.blanking_m, duration=ss.duration, threshold_db=ss.threshold_db)
                picks = np.where(np.isfinite(thr), thr, np.full_like(base, np.nan))
                if not np.isfinite(picks).any():
                    raise ValueError(f"{SIDE_LABELS[side]}: nothing crosses the threshold; lower it or the blanking")
        if ts.smooth:
            picks = _smooth(picks, ts.smooth_pings)
        out[side] = np.asarray(picks, float)
    return out


# ----------------------------------------------------------------------------------------
# the editable track
# ----------------------------------------------------------------------------------------
class SideTrack:
    """Points ``(row, slant range)`` of one side, sorted by row; the track between points is a straight line."""

    MAX_POINTS = 3000

    def __init__(self, rows: Optional[Sequence[float]] = None, ranges: Optional[Sequence[float]] = None):
        self.rows = np.asarray([] if rows is None else rows, float)
        self.ranges = np.asarray([] if ranges is None else ranges, float)
        order = np.argsort(self.rows, kind="stable")
        self.rows, self.ranges = self.rows[order], self.ranges[order]

    def __len__(self) -> int:
        return int(self.rows.size)

    @property
    def is_empty(self) -> bool:
        return self.rows.size == 0

    def copy(self) -> "SideTrack":
        return SideTrack(self.rows.copy(), self.ranges.copy())

    def per_ping(self, n: int) -> np.ndarray:
        """Range at every ping (NaN outside the first and last point)."""
        out = np.full(n, np.nan)
        if self.is_empty:
            return out
        idx = np.arange(n)
        inside = (idx >= self.rows[0]) & (idx <= self.rows[-1])
        out[inside] = np.interp(idx[inside], self.rows, self.ranges)
        return out

    def set_from_picks(self, picks: np.ndarray, tol: float = 0.12, from_row: int = 0) -> None:
        """Replace the track from ``from_row`` on with the (simplified) picks; earlier points stay."""
        n = picks.size
        rows = np.arange(n, dtype=float)
        ok = np.isfinite(picks) & (rows >= from_row)
        if not ok.any():
            return
        r, v = rows[ok], picks[ok]
        keep = simplify(r, v, tol)
        while keep.size > self.MAX_POINTS:
            tol *= 1.6
            keep = simplify(r, v, tol)
        head = self.rows < from_row
        self.rows = np.concatenate([self.rows[head], r[keep]])
        self.ranges = np.concatenate([self.ranges[head], np.round(v[keep], 3)])

    def insert(self, row: float, rng: float) -> int:
        """Add a point (a point on the same ping is replaced). Returns its index."""
        row = float(round(row))
        k = int(np.searchsorted(self.rows, row))
        if k < len(self) and self.rows[k] == row:
            self.ranges[k] = rng
            return k
        self.rows = np.insert(self.rows, k, row)
        self.ranges = np.insert(self.ranges, k, float(rng))
        return k

    def move(self, i: int, row: float, rng: float) -> int:
        """Move point ``i``; its ping stays between its neighbours' pings."""
        lo = self.rows[i - 1] + 1 if i > 0 else -np.inf
        hi = self.rows[i + 1] - 1 if i + 1 < len(self) else np.inf
        self.rows[i] = float(min(max(round(row), lo), hi))
        self.ranges[i] = float(rng)
        return i

    def remove(self, i: int) -> None:
        self.rows = np.delete(self.rows, i)
        self.ranges = np.delete(self.ranges, i)

    def remove_mask(self, mask) -> int:
        """Remove every point where ``mask`` is True; returns how many went."""
        mask = np.asarray(mask, bool)
        self.rows, self.ranges = self.rows[~mask], self.ranges[~mask]
        return int(mask.sum())

    def offset(self, d: float) -> None:
        self.ranges = self.ranges + float(d)

    def clear(self) -> None:
        self.rows = np.asarray([], float)
        self.ranges = np.asarray([], float)

    def clear_from(self, row: float) -> None:
        k = self.rows < row
        self.rows, self.ranges = self.rows[k], self.ranges[k]


class BottomTrack:
    """The bottom track of one stream of a line: a :class:`SideTrack` per side, bound to the line's ping numbers."""

    def __init__(self, stream: str, ping_number: Sequence[int], settings: Optional[TrackSettings] = None):
        self.stream = stream
        self.ping_number = np.asarray(ping_number, np.int64)
        self.settings = settings or TrackSettings()
        self.port = SideTrack()
        self.stbd = SideTrack()

    @property
    def n_pings(self) -> int:
        return int(self.ping_number.size)

    def side(self, name: str) -> SideTrack:
        return self.port if name == "port" else self.stbd

    def copy(self) -> "BottomTrack":
        b = BottomTrack(self.stream, self.ping_number.copy(), TrackSettings.from_dict(self.settings.to_dict()))
        b.port, b.stbd = self.port.copy(), self.stbd.copy()
        return b

    @property
    def is_empty(self) -> bool:
        return self.port.is_empty and self.stbd.is_empty

    def per_ping(self, side: str) -> np.ndarray:
        return self.side(side).per_ping(self.n_pings)

    def altitude(self, side: str) -> np.ndarray:
        """Slant range of the bottom at every ping for ``side``: gaps are filled, a side without a track takes the
        other side's. Raises ValueError if neither side has a track."""
        t = self.side(side)
        if t.is_empty:
            t = self.side("stbd" if side == "port" else "port")
        if t.is_empty:
            raise ValueError("the bottom track is empty")
        a = t.per_ping(self.n_pings)
        idx = np.arange(self.n_pings)
        a[idx < t.rows[0]] = t.ranges[0]
        a[idx > t.rows[-1]] = t.ranges[-1]
        return a

    # ---- file ----
    def to_json(self) -> dict:
        d: dict = {"settings": self.settings.to_dict(), "n_pings": self.n_pings,
                   "first_ping": int(self.ping_number[0]) if self.n_pings else 0, "last_ping": int(self.ping_number[-1]) if self.n_pings else 0}
        for s in SIDES:
            t = self.side(s)
            pings = np.interp(t.rows, np.arange(self.n_pings), self.ping_number.astype(float)) if self.n_pings else t.rows
            d[s] = [[int(round(q)) if abs(q - round(q)) < 1e-6 else round(float(q), 3), round(float(v), 3)] for q, v in zip(pings, t.ranges)]
        return d

    @classmethod
    def from_json(cls, stream: str, d: dict, ping_number: Sequence[int]) -> "BottomTrack":
        b = cls(stream, ping_number)
        try:
            b.settings = TrackSettings.from_dict(d.get("settings", {}))
        except (ValueError, TypeError):
            b.settings = TrackSettings()
        pn = b.ping_number
        mono = pn.size > 1 and bool(np.all(np.diff(pn) > 0))
        for s in SIDES:
            pts = d.get(s) or []
            if not pts:
                continue
            p = np.asarray([q[0] for q in pts], float)
            v = np.asarray([q[1] for q in pts], float)
            if mono:
                rows = np.interp(p, pn.astype(float), np.arange(pn.size, dtype=float), left=np.nan, right=np.nan)
            else:  # ping numbers repeat or reset: rely on the order of the pings
                rows = p - float(d.get("first_ping", pn[0] if pn.size else 0)) if int(d.get("n_pings", -1)) == pn.size else np.full(p.size, np.nan)
            ok = np.isfinite(rows) & np.isfinite(v)
            tr = SideTrack(np.round(rows[ok], 3), v[ok])  # fractional rows are kept when the ping set changed
            # pings that fell on the same row after rounding: keep the last
            if len(tr):
                _, last = np.unique(tr.rows[::-1], return_index=True)
                keep = np.sort(len(tr) - 1 - last)
                tr = SideTrack(tr.rows[keep], tr.ranges[keep])
            b.side(s).rows, b.side(s).ranges = tr.rows, tr.ranges
        return b


# ----------------------------------------------------------------------------------------
# sidecar file
# ----------------------------------------------------------------------------------------
def sidecar_path(path: str) -> str:
    return path + ".bottom.json"


def _read_all(path: str) -> dict:
    try:
        with open(sidecar_path(path)) as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) and isinstance(d.get("streams"), dict) else {"version": SIDECAR_VERSION, "streams": {}}
    except (OSError, ValueError):
        return {"version": SIDECAR_VERSION, "streams": {}}


@dataclass
class NadirSetting:
    """Nadir transparency of a line (saved in the same sidecar): a strip about the track made transparent."""

    mode: str = "metres"  # "metres" | "percent" (of the sonar altitude)
    value: float = 0.0
    fill: bool = False  # interpolate across the strip instead of leaving it blank

    def validate(self) -> "NadirSetting":
        if self.mode not in ("metres", "percent"):
            raise ValueError("nadir range is given in metres or as a percent of the altitude")
        if self.value < 0:
            raise ValueError("the nadir range must be 0 or more")
        if self.mode == "percent" and self.value > 200:
            raise ValueError("percent of altitude must be at most 200")
        return self

    @property
    def active(self) -> bool:
        return self.value > 0

    def apply_to(self, spec):
        """A copy of a gain.ConditionSpec with this nadir setting."""
        from dataclasses import replace

        return replace(spec, nadir_m=self.value if self.mode == "metres" else 0.0,
                       nadir_pct=self.value if self.mode == "percent" else 0.0, nadir_fill=self.fill)


def load_nadir(path: str) -> Optional[NadirSetting]:
    d = _read_all(path).get("nadir")
    if not isinstance(d, dict):
        return None
    try:
        return NadirSetting(str(d.get("mode", "metres")), float(d.get("value", 0.0)), bool(d.get("fill", False))).validate()
    except (ValueError, TypeError):
        return None


def save_nadir(path: str, nd: Optional[NadirSetting]) -> None:
    """Store the nadir setting of a line (None or 0 removes it)."""
    allv = _read_all(path)
    if nd is None or not nd.active:
        allv.pop("nadir", None)
    else:
        allv["nadir"] = {"mode": nd.mode, "value": nd.validate().value, "fill": nd.fill}
    _write_all(path, allv)


def streams_with_track(path: str) -> List[str]:
    return sorted(_read_all(path)["streams"])


def load_for(path: str, stream: str, ping_number: Sequence[int]) -> Optional[BottomTrack]:
    """The saved bottom track of ``stream`` for the line ``path``, bound to ``ping_number``; None if there is none."""
    d = _read_all(path)["streams"].get(stream)
    if not d:
        return None
    b = BottomTrack.from_json(stream, d, ping_number)
    return None if b.is_empty else b


def save_for(path: str, bt: BottomTrack) -> str:
    """Write the track (other streams already in the file are kept). An empty track removes the stream's entry."""
    allv = _read_all(path)
    if bt.is_empty:
        allv["streams"].pop(bt.stream, None)
    else:
        allv["streams"][bt.stream] = bt.to_json()
    return _write_all(path, allv)


def _write_all(path: str, allv: dict) -> str:
    f = sidecar_path(path)
    if not allv.get("streams") and not allv.get("nadir"):
        if os.path.exists(f):
            os.remove(f)
        return f
    allv["version"] = SIDECAR_VERSION
    if os.path.exists(f):  # an existing sidecar that cannot be read is about to be replaced: keep a copy of it
        try:
            with open(f) as fh:
                ok = isinstance(json.load(fh), dict)
        except (OSError, ValueError):
            ok = False
        if not ok:
            safefile.keep_copy(f)
    tmp = f + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(allv, fh, indent=None, separators=(",", ":"))
    os.replace(tmp, f)
    return f


# ----------------------------------------------------------------------------------------
# editor state (no widgets): the window forwards mouse events here
# ----------------------------------------------------------------------------------------
TOOLS = ("move", "insert", "remove", "box")  # box = remove every point inside a rectangle drawn with the mouse
CHANNELS = ("port", "stbd", "both")
CHANNEL_LABELS = {"port": "Port", "stbd": "Starboard", "both": "Both"}


class BottomEditor:
    """Detection, point editing, undo and the screen <-> data mapping for the bottom track window.

    ``wd`` is a slant-range :class:`sidescan.viewer.WaterfallData` that also carries the float waterfalls
    (``raw_port`` / ``raw_stbd``) the detector runs on."""

    HIT_PX = 9.0

    def __init__(self, wd, track: Optional[BottomTrack] = None):
        if wd.range_type != "slant" or wd.raw_port is None or wd.raw_stbd is None:
            raise ValueError("bottom tracking needs the slant-range waterfall with its raw data")
        self.wd = wd
        self.track = track if track is not None else BottomTrack(wd.stream, wd.ping_number)
        self.channel = "both"
        self.tool = "move"
        self.sel: Optional[Tuple[str, int]] = None
        self.dirty = False
        self.message = ""
        self._undo: List[BottomTrack] = []
        self._dragging = False
        self.box: Optional[Tuple[float, float, float, float]] = None  # rectangle being drawn (screen x0, y0, x1, y1) with the box tool

    # ---- bookkeeping ----
    def _push(self) -> None:
        self._undo.append(self.track.copy())
        del self._undo[:-60]

    def undo(self) -> bool:
        if not self._undo:
            return False
        self.track = self._undo.pop()
        self.sel = None
        self.dirty = True
        return True

    def sides(self) -> Tuple[str, ...]:
        return SIDES if self.channel == "both" else (self.channel,)

    # ---- operations ----
    def track_all(self, from_row: int = 0) -> str:
        """Detect on the chosen channel(s) from ``from_row`` to the end of the line."""
        self._push()
        ts = self.track.settings
        try:
            picks = detect(self.wd.raw_port, self.wd.raw_stbd, ts, self.sides())
        except ValueError as e:
            self._undo.pop()
            self.message = str(e)
            raise
        for s, p in picks.items():
            self.track.side(s).set_from_picks(p, from_row=from_row)
        self.sel = None
        self.dirty = True
        n = {s: len(self.track.side(s)) for s in picks}
        self.message = "tracked " + ", ".join(f"{SIDE_LABELS[s].lower()} ({k} points)" for s, k in n.items()) + (f" from ping row {from_row}" if from_row else "")
        return self.message

    def clear(self) -> None:
        self._push()
        for s in self.sides():
            self.track.side(s).clear()
        self.sel = None
        self.dirty = True
        self.message = "cleared " + "/".join(SIDE_LABELS[s].lower() for s in self.sides())

    def offset(self, delta: float) -> None:
        self._push()
        for s in self.sides():
            self.track.side(s).offset(delta)
        self.dirty = True
        self.message = f"track moved by {delta:+.2f} m"

    def set_settings_side(self, side: str, **kw) -> None:
        """Change blanking / duration / threshold of a side (both sides if the settings are synchronised)."""
        for s in (SIDES if self.track.settings.sync else (side,)):
            ss = self.track.settings.for_side(s)
            for k, v in kw.items():
                setattr(ss, k, type(getattr(ss, k))(v))
            ss.validate()

    # ---- screen <-> data ----
    def to_screen(self, view, side: str, row: float, rng: float) -> Tuple[float, float]:
        from . import viewer as V

        signed = -rng if side == "port" else rng
        col = (signed - self.wd.range_m[0]) / self.wd.bin_m
        return V.MARGIN_LEFT + (col - view.col0) / view.bpp, V.MARGIN_TOP + (row + 0.5 - view.row0) / view.ppr

    def to_data(self, view, sx: float, sy: float) -> Tuple[str, float, float]:
        """(side, row, slant range) of a screen point."""
        from . import viewer as V

        col = view.col0 + (sx - V.MARGIN_LEFT) * view.bpp
        signed = self.wd.range_m[0] + col * self.wd.bin_m
        row = view.row0 + (sy - V.MARGIN_TOP) * view.ppr - 0.5
        return ("port" if signed < 0 else "stbd"), float(row), float(abs(signed))

    def remove_in_rect(self, view, x0: float, y0: float, x1: float, y1: float) -> int:
        """Remove every point of the chosen channel(s) inside the screen rectangle; one undo step. Returns how many went."""
        from . import viewer as V

        xa, xb, ya, yb = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
        hits = {}
        for s in self.sides():
            t = self.track.side(s)
            if not len(t):
                continue
            signed = -t.ranges if s == "port" else t.ranges
            x = V.MARGIN_LEFT + (((signed - self.wd.range_m[0]) / self.wd.bin_m) - view.col0) / view.bpp
            y = V.MARGIN_TOP + (t.rows + 0.5 - view.row0) / view.ppr
            m = (x >= xa) & (x <= xb) & (y >= ya) & (y <= yb)
            if m.any():
                hits[s] = m
        n = int(sum(m.sum() for m in hits.values()))
        if n == 0:
            self.message = "no points in the rectangle"
            return 0
        self._push()
        for s, m in hits.items():
            self.track.side(s).remove_mask(m)
        self.sel = None
        self.dirty = True
        self.message = f"{n} point{'s' if n != 1 else ''} removed (Undo brings them back)"
        return n

    def hit(self, view, sx: float, sy: float) -> Optional[Tuple[str, int]]:
        best, bd = None, self.HIT_PX
        for s in self.sides():
            t = self.track.side(s)
            for i in range(len(t)):
                x, y = self.to_screen(view, s, t.rows[i], t.ranges[i])
                d = float(np.hypot(x - sx, y - sy))
                if d <= bd:
                    best, bd = (s, i), d
        return best

    def _allowed(self, side: str) -> bool:
        return self.channel == "both" or self.channel == side

    # ---- mouse ----
    def press(self, view, sx: float, sy: float) -> bool:
        """Returns True if the press was used for editing (False = the window should pan)."""
        from . import viewer as V

        if sx < V.MARGIN_LEFT or sy < V.MARGIN_TOP:
            return False
        if self.tool == "box":
            self.box = (sx, sy, sx, sy)
            self._dragging = False
            self.sel = None
            return True
        h = self.hit(view, sx, sy)
        if self.tool == "remove":
            if h:
                self._push()
                self.track.side(h[0]).remove(h[1])
                self.sel = None
                self.dirty = True
                self.message = "point removed"
                return True
            return False
        if self.tool == "insert":
            side, row, rng = self.to_data(view, sx, sy)
            if h is None and self._allowed(side) and 0 <= row < self.wd.n_pings:
                self._push()
                i = self.track.side(side).insert(row, rng)
                self.sel = (side, i)
                self._dragging = True
                self.dirty = True
                self.message = f"point inserted at ping {int(self.wd.ping_number[int(round(row))])}, {rng:.2f} m"
                return True
        if h:  # move tool (or insert on top of an existing point)
            self._push()
            self.sel = h
            self._dragging = True
            return True
        self.sel = None
        return False

    def drag(self, view, sx: float, sy: float) -> bool:
        if self.box is not None:
            self.box = (self.box[0], self.box[1], sx, sy)
            return True
        if not self._dragging or self.sel is None:
            return False
        side, row, rng = self.to_data(view, sx, sy)
        s, i = self.sel
        t = self.track.side(s)
        if i >= len(t):
            return False
        row = float(np.clip(row, 0, self.wd.n_pings - 1))
        t.move(i, row, max(rng, 0.0))
        self.dirty = True
        self.message = f"point: ping {int(self.wd.ping_number[int(round(t.rows[i]))])}, {t.ranges[i]:.2f} m"
        return True

    def release(self, view=None) -> bool:
        """Button up. Returns True if the track changed (a redraw is due): the rectangle removed points, or a click with the box
        tool removed the point under it."""
        self._dragging = False
        if self.box is None:
            return False
        x0, y0, x1, y1 = self.box
        self.box = None
        if view is None:
            return False
        if abs(x1 - x0) < 4 and abs(y1 - y0) < 4:  # a click, not a rectangle: remove the point under it, if any
            return self.right_click(view, x1, y1)
        return self.remove_in_rect(view, x0, y0, x1, y1) > 0


    def right_click(self, view, sx: float, sy: float) -> bool:
        """Right-click on a point removes it."""
        h = self.hit(view, sx, sy)
        if not h:
            return False
        self._push()
        self.track.side(h[0]).remove(h[1])
        self.sel = None
        self.dirty = True
        self.message = "point removed"
        return True

    def overlay(self, color: str = "#ff2020"):
        from .viewer import BottomOverlay

        return BottomOverlay(sides={s: (self.track.side(s).rows.copy(), self.track.side(s).ranges.copy()) for s in SIDES if not self.track.side(s).is_empty},
                             color=color, selected=self.sel, active=self.sides())

    def summary(self) -> str:
        parts = [f"{SIDE_LABELS[s]}: {len(self.track.side(s))} points" for s in SIDES]
        return ", ".join(parts) + ("  (UNSAVED)" if self.dirty else "")
