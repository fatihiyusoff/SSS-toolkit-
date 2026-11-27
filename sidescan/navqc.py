"""Navigation check: is the heading or the track the reason a mosaic looks folded, and smoothing for both.

Three things live here, all without any window code (the tkinter window in ``navwindow.py`` is a thin shell):

* **Smoothing** of the heading and of the track positions with a sliding window, the way a conventional
  navigation editor does it: *filter size* in records or seconds, and an optional *trim factor* for outlier
  removal (0 = plain mean, 1 = median, in between = trimmed mean). Headings are handled as angles, so a compass
  that jumps across north (359 -> 1) or has single wild values does not break the average.
  The settings are stored next to the data file (``<file>.navsmooth.json``) and picked up by the mosaic
  commands and the viewer, like the manual nav edits.
* **Swath outline**: where the outer edge of each ping lands on both sides of the fish, and where the
  heading arrows (red = port, green = starboard) are drawn. A kinked edge or an arrow that points the wrong
  way shows a heading error at a glance.
* **Fold report**: for every ping, does its swath edge land *behind* the one before it (that is what a folded
  mosaic is)? And which of three things caused it: a position jump, a heading change or the pitch of the fish.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

SIDECAR_SUFFIX = ".navsmooth.json"
UNITS = ("records", "seconds")


def sidecar_path(line_path) -> str:
    return str(line_path) + SIDECAR_SUFFIX


def wrap180(a):
    """Angle(s) in degrees brought to -180..180."""
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------------------
# sliding-window filter
# --------------------------------------------------------------------------------------
def window_records(size: float, unit: str, t=None) -> int:
    """Number of records (odd) of a window of ``size`` records or seconds (seconds use the median record spacing)."""
    if unit not in UNITS:
        raise ValueError(f"unit must be one of {UNITS}")
    if size <= 0:
        return 1
    n = float(size)
    if unit == "seconds":
        if t is None:
            raise ValueError("a window in seconds needs the record times")
        dt = np.diff(np.asarray(t, float))
        dt = dt[np.isfinite(dt) & (dt > 0)]
        n = size / float(np.median(dt)) if dt.size else 1.0
    n = max(1, int(round(n)))
    return n | 1


def _trimmed(x: np.ndarray, w: int, trim: float) -> np.ndarray:
    """Sliding trimmed mean of a 1-D array (edges use the part of the window that exists)."""
    n = x.size
    if w <= 1 or n == 0:
        return x.copy()
    if w > n:
        w = n if n % 2 else n - 1
    h = w // 2
    pad = np.concatenate([np.full(h, np.nan), x, np.full(h, np.nan)])
    out = np.empty(n)
    chunk = max(1, int(4_000_000 // w))  # keep the working array small for long lines
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        win = np.lib.stride_tricks.sliding_window_view(pad[s : e + 2 * h], w)  # (e-s, w)
        srt = np.sort(win, axis=1)  # NaN sorts last
        cnt = np.sum(np.isfinite(win), axis=1)
        if trim <= 0:
            out[s:e] = np.nanmean(win, axis=1)
            continue
        k = np.floor(cnt * trim / 2.0).astype(int)  # values cut off each end (trim 1 -> keep the median only)
        k = np.minimum(k, (cnt - 1) // 2)
        idx = np.arange(w)[None, :]
        keep = (idx >= k[:, None]) & (idx < (cnt - k)[:, None])
        out[s:e] = np.sum(np.where(keep, srt, 0.0), axis=1) / np.maximum(keep.sum(axis=1), 1)
    return out


def _odd_pad(x: np.ndarray, h: int) -> np.ndarray:
    """``x`` with ``h`` samples added at each end, mirrored through the end point (``2 x[0] - x[k]``). A straight run or a
    steady turn goes on as it was, so a window average does not pull the ends of a moving track inward."""
    return np.concatenate([2.0 * x[0] - x[1 : h + 1][::-1], x, 2.0 * x[-1] - x[-h - 1 : -1][::-1]])


def _cmean(a: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(a))), np.mean(np.cos(np.radians(a))))))


def smooth_values(x, size: float, unit: str = "records", trim: float = 0.0, *, t=None, circular: bool = False) -> np.ndarray:
    """Sliding-window mean of ``x`` (``trim`` = 0) or trimmed mean up to the median (``trim`` = 1).

    ``size`` is in records or seconds (``t`` needed for seconds); 0 = no smoothing. ``circular`` treats ``x`` as
    angles in degrees: a jump across 0/360 or a single wild value does not drag the average. At both ends the series
    is mirrored through its end point, so the ends are smoothed as much as the middle without being pulled inward.
    """
    x = np.asarray(x, float)
    if not 0.0 <= trim <= 1.0:
        raise ValueError("trim must be between 0 and 1")
    w = window_records(size, unit, t)
    if w <= 1 or x.size < 3:
        return x.copy()
    h = min(w // 2, x.size - 1)
    w = 2 * h + 1
    if not circular:
        return _trimmed(_odd_pad(x, h), w, trim)[h:-h]
    # angles: mirror the ends in deviations from the local mean direction, then a reference that follows the data
    # (running vector mean, refined by the running median of the deviations), then the trimmed mean of each sample's
    # deviation from that reference
    r0, r1 = _cmean(x[: h + 1]), _cmean(x[-h - 1 :])
    k = min(5, h + 1)  # a compass glitch right at the end must not be mirrored: anchor on the median of the last few
    a0, a1 = float(np.median(wrap180(x[:k] - r0))), float(np.median(wrap180(x[-k:] - r1)))
    left = r0 + (2.0 * a0 - wrap180(x[1 : h + 1] - r0)[::-1])
    right = r1 + (2.0 * a1 - wrap180(x[-h - 1 : -1] - r1)[::-1])
    xp = np.concatenate([left, x, right])
    s, c = np.sin(np.radians(xp)), np.cos(np.radians(xp))
    ref = np.degrees(np.arctan2(_trimmed(s, w, 0.0), _trimmed(c, w, 0.0)))
    ref = ref + _trimmed(wrap180(xp - ref), w, 1.0)
    out = ref + _trimmed(wrap180(xp - ref), w, trim)
    return out[h:-h] % 360.0


# --------------------------------------------------------------------------------------
# settings and application to a track
# --------------------------------------------------------------------------------------
@dataclass
class SmoothParams:
    """Smoothing of the heading and of the track. ``*_size`` 0 = leave that part alone."""

    heading_size: float = 0.0
    heading_unit: str = "records"
    heading_trim: float = 0.0
    track_size: float = 0.0
    track_unit: str = "records"
    track_trim: float = 0.0

    def __post_init__(self):
        for name in ("heading", "track"):
            size, unit, trim = getattr(self, name + "_size"), getattr(self, name + "_unit"), getattr(self, name + "_trim")
            if unit not in UNITS:
                raise ValueError(f"{name} filter unit must be one of {UNITS}")
            if not (np.isfinite(size) and size >= 0):
                raise ValueError(f"{name} filter size must be 0 or more")
            if not 0.0 <= trim <= 1.0:
                raise ValueError(f"{name} trim factor must be between 0 and 1")
            setattr(self, name + "_size", float(size))
            setattr(self, name + "_trim", float(trim))

    @property
    def is_empty(self) -> bool:
        return self.heading_size <= 0 and self.track_size <= 0

    def to_dict(self) -> dict:
        return {"version": 1, "heading": {"size": self.heading_size, "unit": self.heading_unit, "trim": self.heading_trim},
                "track": {"size": self.track_size, "unit": self.track_unit, "trim": self.track_trim}}

    @classmethod
    def from_dict(cls, d: dict) -> "SmoothParams":
        h, t = d.get("heading", {}), d.get("track", {})
        return cls(heading_size=h.get("size", 0.0), heading_unit=h.get("unit", "records"), heading_trim=h.get("trim", 0.0),
                   track_size=t.get("size", 0.0), track_unit=t.get("unit", "records"), track_trim=t.get("trim", 0.0))

    def describe(self) -> str:
        if self.is_empty:
            return "no smoothing"
        parts = []
        for name in ("heading", "track"):
            size = getattr(self, name + "_size")
            if size > 0:
                trim = getattr(self, name + "_trim")
                parts.append(f"{name} {size:g} {getattr(self, name + '_unit')}" + (f" (trim {trim:g})" if trim else ""))
        return ", ".join(parts)

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path) -> "SmoothParams":
        try:
            with open(path, encoding="utf-8") as f:
                return cls.from_dict(json.load(f))
        except (OSError, json.JSONDecodeError, TypeError, AttributeError) as e:
            raise ValueError(f"cannot read navigation smoothing file {path}: {e}") from None


def load_for(line_path) -> Optional[SmoothParams]:
    """The smoothing stored next to a data file, or None (also None when it smooths nothing)."""
    p = sidecar_path(line_path)
    if not os.path.exists(p):
        return None
    sp = SmoothParams.load(p)
    return None if sp.is_empty else sp


def smooth_heading(time, heading_deg, params: SmoothParams) -> np.ndarray:
    h = np.asarray(heading_deg, float)
    if params.heading_size <= 0:
        return h.copy()
    return smooth_values(h, params.heading_size, params.heading_unit, params.heading_trim, t=time, circular=True)


def smooth_track(time, E, N, params: SmoothParams) -> Tuple[np.ndarray, np.ndarray]:
    E, N = np.asarray(E, float), np.asarray(N, float)
    if params.track_size <= 0:
        return E.copy(), N.copy()
    return (smooth_values(E, params.track_size, params.track_unit, params.track_trim, t=time),
            smooth_values(N, params.track_size, params.track_unit, params.track_trim, t=time))


def apply_to_track(track, params: Optional[SmoothParams]):
    """A copy of a :class:`sidescan.mosaic.FishTrack` with the heading and the positions smoothed."""
    if params is None or params.is_empty:
        return track
    from dataclasses import replace

    E, N = smooth_track(track.time, track.E, track.N, params)
    hdg = smooth_heading(track.time, track.heading_deg, params)
    return replace(track, E=E, N=N, heading_deg=hdg)


# --------------------------------------------------------------------------------------
# swath outline and heading arrows
# --------------------------------------------------------------------------------------
def swath_edges(E, N, heading_deg, half_width_m: float):
    """Outer swath edge of every ping: ``((E_port, N_port), (E_stbd, N_stbd))``.

    The ping line runs across the heading: starboard is ``heading + 90`` degrees from the fish, port ``heading - 90``.
    """
    h = np.radians(np.asarray(heading_deg, float))
    E, N = np.asarray(E, float), np.asarray(N, float)
    sE, sN = np.cos(h), -np.sin(h)  # unit vector to starboard
    return ((E - half_width_m * sE, N - half_width_m * sN), (E + half_width_m * sE, N + half_width_m * sN))


def arrow_indices(E, N, spacing_m: float) -> np.ndarray:
    """Indices of the pings that carry a heading arrow: one about every ``spacing_m`` along the track."""
    E, N = np.asarray(E, float), np.asarray(N, float)
    if E.size == 0:
        return np.zeros(0, int)
    along = np.r_[0.0, np.cumsum(np.hypot(np.diff(E), np.diff(N)))]
    if spacing_m <= 0 or along[-1] <= 0:
        return np.array([0], int)
    pos = np.arange(0.0, along[-1] + 1e-9, spacing_m)
    return np.unique(np.clip(np.searchsorted(along, pos), 0, E.size - 1))


def heading_jumps(time, heading_deg, *, max_rate_deg_s: float = 10.0) -> np.ndarray:
    """Indices (of the second ping of a pair) where the heading changes faster than a fish can turn."""
    t = np.asarray(time, float)
    d = wrap180(np.diff(np.asarray(heading_deg, float)))
    dt = np.maximum(np.diff(t), 1e-6)
    return np.flatnonzero(np.abs(d) / dt > max_rate_deg_s) + 1


def heading_stats(heading_deg) -> dict:
    """Plain numbers for a heading series: circular mean and spread, largest step, and how many steps exceed 30 degrees."""
    h = np.asarray(heading_deg, float)
    h = h[np.isfinite(h)]
    if h.size < 2:
        return {"mean": float("nan"), "std": float("nan"), "max_step": float("nan"), "n_big_steps": 0}
    m = float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(h))), np.mean(np.cos(np.radians(h))))) % 360.0)
    d = wrap180(np.diff(h))
    return {"mean": m, "std": float(np.std(wrap180(h - m))), "max_step": float(np.max(np.abs(d))), "n_big_steps": int(np.sum(np.abs(d) > 30))}


COMPASS_WARN_DEG = 20.0  # a magnetic declination is about 10-15 degrees; more than this is a compass problem


def compass_vs_course(track, *, window_s: float = 30.0, min_speed: float = 0.2) -> Optional[dict]:
    """How far the recorded heading (towfish compass, or the NMEA course) is from the direction the track goes.

    ``diff`` is heading minus course (degrees, signed, median over the line), ``spread`` its robust scatter, ``n`` the
    number of pings used. A constant ``diff`` of 10-15 degrees is a magnetic declination; 20 degrees or more, or a
    large spread, means the heading cannot be trusted to orient the swath. None when the track has no recorded heading.
    """
    raw = getattr(track, "heading_raw_deg", None)
    if raw is None:
        return None
    t = np.asarray(track.time, float)
    E, N = np.asarray(track.E, float), np.asarray(track.N, float)
    n = t.size
    if n < 10:
        return None
    dt = float(np.median(np.diff(t))) if n > 1 else 1.0
    k = max(1, min(n // 4, int(round(0.5 * window_s / max(dt, 1e-3)))))
    i0, i1 = np.arange(n) - k, np.arange(n) + k
    i0, i1 = np.clip(i0, 0, n - 1), np.clip(i1, 0, n - 1)
    dE, dN, dtt = E[i1] - E[i0], N[i1] - N[i0], np.maximum(t[i1] - t[i0], 1e-6)
    ok = (np.hypot(dE, dN) / dtt >= min_speed) & np.isfinite(raw)
    if ok.sum() < 10:
        return None
    course = np.degrees(np.arctan2(dE, dN))
    d = wrap180(np.asarray(raw, float)[ok] - course[ok])
    m = float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(d))), np.mean(np.cos(np.radians(d))))))
    dev = wrap180(d - m)
    diff = wrap180(m + float(np.median(dev)))
    spread = 1.4826 * float(np.median(np.abs(dev - np.median(dev))))
    return {"diff": float(diff), "spread": float(spread), "n": int(ok.sum()),
            "bad": bool(abs(diff) > COMPASS_WARN_DEG or spread > COMPASS_WARN_DEG)}


def compass_warning(track) -> str:
    """A sentence for the log when the heading in use disagrees with the track, else an empty string."""
    chk = compass_vs_course(track)
    if chk is None or not chk["bad"]:
        return ""
    src = getattr(track, "heading_source", "header")
    what = {"header": "towfish compass", "nmea": "NMEA course", "track": "towfish compass"}.get(src, "heading")
    if src == "track":
        return (f"the {what} is {chk['diff']:+.0f} deg from the track course (scatter {chk['spread']:.0f} deg); it is not used, "
                "the heading is the course of the filtered track")
    return (f"WARNING: the {what} is {chk['diff']:+.0f} deg from the track course (scatter {chk['spread']:.0f} deg). A "
            "magnetic declination is about 10-15 deg, so this compass is wrong and the swath is turned by that much. "
            "Set Heading source to 'track course' (Settings, Navigation and heading), or set the heading offset to auto")


# --------------------------------------------------------------------------------------
# fold report
# --------------------------------------------------------------------------------------
CAUSES = ("position", "heading", "pitch")


@dataclass
class FoldReport:
    """Ping pairs whose outer swath edge lands behind the previous ping's (a fold), and why."""

    time: np.ndarray                  # time of the second ping of each pair
    step_m: np.ndarray                # along-track step of the swath edge (negative = folded), worse side
    folded: np.ndarray                # bool per pair
    cause: np.ndarray                 # 0 position, 1 heading, 2 pitch (the most negative part), -1 not folded
    parts: np.ndarray                 # (pairs, 3) along-track parts at the worse side: position, heading, pitch
    range_m: float
    n_pairs: int = 0
    n_folded: int = 0
    counts: dict = field(default_factory=dict)
    stretches: List[Tuple[float, float, str, int]] = field(default_factory=list)

    @property
    def fraction(self) -> float:
        return self.n_folded / self.n_pairs if self.n_pairs else 0.0

    def summary(self) -> str:
        if self.n_pairs == 0:
            return "fold check: too few pings"
        if self.n_folded == 0:
            return f"fold check at {self.range_m:g} m range: no folded pings"
        c = self.counts
        main = max(CAUSES, key=lambda k: c.get(k, 0))
        return (f"fold check at {self.range_m:g} m range: {self.n_folded} of {self.n_pairs} ping pairs fold ({100 * self.fraction:.1f} %); "
                f"cause: position {c.get('position', 0)}, heading {c.get('heading', 0)}, pitch {c.get('pitch', 0)} -> mostly {main}")


def fold_report(time, E, N, heading_deg, *, range_m: float = 100.0, pitch_deg=None, altitude_m=None,
                course_window_s: float = 30.0, min_gap: int = 3) -> FoldReport:
    """Where does the swath edge of a ping land behind the one before it, and which of position, heading or pitch did it?

    The along-track motion of the swath edge at ``range_m`` from the fish, between two successive pings, is the sum of
    three parts: the fish's own step along the track, the swing of the edge because the heading changed (``range * dheading``)
    and, if ``pitch_deg`` / ``altitude_m`` are given , the change of the pitch shift ``altitude * tan(pitch)``. A pair folds
    when the sum is negative on either side; the part that is most negative names the cause. "Along the track" is the
    direction of the heavily smoothed track (``course_window_s``), so a fish that wiggles is judged against where it is going.
    Folded pairs less than ``min_gap`` pings apart are merged into one stretch in ``stretches``.
    """
    t = np.asarray(time, float)
    E, N = np.asarray(E, float), np.asarray(N, float)
    h = np.radians(np.asarray(heading_deg, float))
    n = t.size
    empty = FoldReport(time=t[1:], step_m=np.zeros(max(n - 1, 0)), folded=np.zeros(max(n - 1, 0), bool),
                       cause=np.full(max(n - 1, 0), -1), parts=np.zeros((max(n - 1, 0), 3)), range_m=float(range_m))
    if n < 4:
        return empty
    dt = np.diff(t)
    dt = dt[dt > 0]
    w = max(3, int(round(course_window_s / float(np.median(dt)))) | 1) if dt.size else 3
    Es, Ns = _trimmed(E, w, 0.0), _trimmed(N, w, 0.0)
    fe, fn = np.gradient(Es), np.gradient(Ns)
    nrm = np.hypot(fe, fn)
    nrm[nrm == 0] = 1.0
    fe, fn = fe / nrm, fn / nrm  # forward unit vector, per ping (course made good)
    fe, fn = 0.5 * (fe[1:] + fe[:-1]), 0.5 * (fn[1:] + fn[:-1])

    pos = np.diff(E) * fe + np.diff(N) * fn
    shift = None
    if pitch_deg is not None and altitude_m is not None:
        p = np.clip(np.nan_to_num(np.asarray(pitch_deg, float), nan=0.0), -45, 45)
        a = np.asarray(altitude_m, float)
        a = np.where(np.isfinite(a), a, np.nanmedian(a) if np.isfinite(a).any() else 0.0)
        shift = a * np.tan(np.radians(p))
    if shift is not None:
        # the shift moves the ping along the heading; its along-track change is the difference of the projections
        pit = np.diff(shift * np.sin(h)) * fe + np.diff(shift * np.cos(h)) * fn
    else:
        pit = np.zeros(n - 1)
    # swing of the edge: edge = fish + s * R * (cos h, -sin h) for s = +1 (starboard), -1 (port)
    sw = []
    for s in (1.0, -1.0):
        de = s * range_m * np.diff(np.cos(h))
        dn = -s * range_m * np.diff(np.sin(h))
        sw.append(de * fe + dn * fn)
    # the angle is circular: np.diff(cos), np.diff(sin) are already free of the 0/360 wrap
    tot = np.stack([pos + pit + sw[0], pos + pit + sw[1]])
    worse = np.argmin(tot, axis=0)
    step = tot[worse, np.arange(n - 1)]
    head = np.where(worse == 0, sw[0], sw[1])
    parts = np.stack([pos, head, pit], axis=1)
    # a ping that lands on top of the previous one (step 0), or back by under a tenth of the normal ping spacing
    # (projection rounding), is crowded, not reversed
    tol = 0.1 * float(np.median(np.abs(pos))) if np.isfinite(pos).any() else 0.0
    folded = step < -tol
    cause = np.where(folded, np.argmin(parts, axis=1), -1)
    counts = {k: int(np.sum(cause == i)) for i, k in enumerate(CAUSES)}
    # stretches of folded pairs
    idx = np.flatnonzero(folded)
    stretches: List[Tuple[float, float, str, int]] = []
    if idx.size:
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > min_gap) + 1)
        for g in groups:
            cs = np.bincount(cause[g][cause[g] >= 0], minlength=3)
            stretches.append((float(t[g[0] + 1]), float(t[g[-1] + 1]), CAUSES[int(np.argmax(cs))], int(g.size)))
    return FoldReport(time=t[1:], step_m=step, folded=folded, cause=cause, parts=parts, range_m=float(range_m),
                      n_pairs=n - 1, n_folded=int(folded.sum()), counts=counts, stretches=stretches)
