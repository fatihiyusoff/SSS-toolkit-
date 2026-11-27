"""Link between the map and a waterfall: the same point on the seabed in both windows.

A waterfall pixel is ``(ping row, signed range)``; a map point is ``(E, N)`` in UTM. They are related through the fish track:
the point lies ``ground range`` to starboard (positive range) or port (negative) of the track, perpendicular to the heading
(the same geometry the mosaic uses: bearing = heading +- 90 degrees). A slant-range waterfall is first converted to ground
range with the bottom track of that ping.

No toolkit code here, so it can be tested without a display.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class LineGeometry:
    """The fish track of a line: time, UTM position and heading of every ping (as drawn in the map)."""

    t: np.ndarray
    E: np.ndarray
    N: np.ndarray
    heading_deg: np.ndarray
    zone: int
    north: bool
    source: str = "track"  # "track" = the processed (filtered, edited) track; "header" = the raw ping positions

    @classmethod
    def from_fish_track(cls, track, source: str = "track") -> "LineGeometry":
        return cls(np.asarray(track.time, float), np.asarray(track.E, float), np.asarray(track.N, float),
                   np.asarray(track.heading_deg, float), int(track.zone), bool(track.north), source)

    @classmethod
    def from_waterfall(cls, wd, zone: Optional[int] = None, north: Optional[bool] = None, smooth_s: float = 60.0) -> Optional["LineGeometry"]:
        """Approximate track from the ping positions and compass of a waterfall (for a file that is not processed yet)."""
        from .geo import latlon_to_utm, smooth_positions

        t, lat, lon = np.asarray(wd.time, float), np.asarray(wd.lat, float), np.asarray(wd.lon, float)
        ok = np.isfinite(t) & np.isfinite(lat) & np.isfinite(lon)
        if ok.sum() < 3:
            return None
        E, N, z, nth = latlon_to_utm(lat[ok], lon[ok], zone, north)
        Es, Ns = smooth_positions(t[ok] - t[ok][0], E, N, smooth_s)
        h = np.asarray(wd.heading, float)[ok]
        return cls(t[ok], np.asarray(Es, float), np.asarray(Ns, float), np.where(np.isfinite(h), h, 0.0),
                   int(zone if zone is not None else z), bool(north if north is not None else nth), "header")

    def at(self, t) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Position and heading (degrees) at time(s) ``t``; the heading is interpolated through its sine and cosine."""
        t = np.asarray(t, float)
        E = np.interp(t, self.t, self.E)
        N = np.interp(t, self.t, self.N)
        hr = np.radians(self.heading_deg)
        h = np.degrees(np.arctan2(np.interp(t, self.t, np.sin(hr)), np.interp(t, self.t, np.cos(hr)))) % 360.0
        return E, N, h


def _bottom_at(wd, row: float, signed_range: float) -> float:
    """Height of the fish above the seabed at a ping (m): the bottom track of that side, else the sonar altitude, else 0."""
    r = int(np.clip(round(row), 0, wd.n_pings - 1))
    arr = wd.bottom_port if signed_range < 0 else wd.bottom_stbd
    for a in (arr[r] if arr is not None else np.nan, wd.altitude[r] if wd.altitude is not None else np.nan):
        if np.isfinite(a):
            return float(a)
    return 0.0


def ground_range_at(wd, row: float, range_m: float) -> float:
    """Signed distance on the seabed from the track (starboard positive) of a waterfall point; a slant-range waterfall point is
    corrected with the bottom track of its ping."""
    g = float(range_m)
    if wd.range_type == "slant":
        a = _bottom_at(wd, row, g)
        g = float(np.sign(g) * np.sqrt(max(g * g - a * a, 0.0)))  # inside the water column: on the track
    return g


def position_on_track(geom: LineGeometry, t: float, ground_m: float) -> Tuple[float, float]:
    """UTM position of the point ``ground_m`` to starboard (negative = port) of the track at time ``t``."""
    E, N, h = geom.at(t)
    b = np.radians(float(h) + 90.0)
    return float(E + ground_m * np.sin(b)), float(N + ground_m * np.cos(b))


def waterfall_to_world(wd, geom: LineGeometry, row: float, range_m: float) -> Optional[Tuple[float, float]]:
    """UTM position of a waterfall point (``row`` = ping index, ``range_m`` signed: port negative), or None if the ping has no time."""
    if not (0 <= row <= wd.n_pings - 1):
        return None
    t = float(np.interp(row, np.arange(wd.n_pings), np.asarray(wd.time, float)))
    if not np.isfinite(t):
        return None
    return position_on_track(geom, t, ground_range_at(wd, row, range_m))


def world_to_waterfall(wd, geom: LineGeometry, E: float, N: float) -> Optional[Tuple[float, float]]:
    """``(row, signed range_m)`` of a map point in the waterfall, or None if it is outside the waterfall's data
    (before the first or after the last ping, or beyond the range shown)."""
    n = geom.E.size
    if n < 2:
        return None
    d2 = (geom.E - E) ** 2 + (geom.N - N) ** 2
    i = int(np.argmin(d2))
    best = None
    for a, b in ((max(i - 1, 0), i), (i, min(i + 1, n - 1))):  # nearest point on the two segments around the nearest vertex
        if a == b:
            continue
        ex, ny = geom.E[b] - geom.E[a], geom.N[b] - geom.N[a]
        L2 = ex * ex + ny * ny
        u = 0.0 if L2 <= 0 else float(np.clip(((E - geom.E[a]) * ex + (N - geom.N[a]) * ny) / L2, 0.0, 1.0))
        qx, qy = geom.E[a] + u * ex, geom.N[a] + u * ny
        dd = (E - qx) ** 2 + (N - qy) ** 2
        if best is None or dd < best[0]:
            best = (dd, a, u, qx, qy)
    if best is None:
        return None
    _, a, u, qx, qy = best
    if (a == 0 and u == 0.0 and i == 0 and _beyond(geom, E, N, 0)) or (a == n - 2 and u == 1.0 and _beyond(geom, E, N, n - 1)):
        return None  # past the end of the line: no ping there
    t = float(geom.t[a] + u * (geom.t[min(a + 1, n - 1)] - geom.t[a]))
    # The mosaic puts a ping's samples perpendicular to its *heading*, not to the track course, so find the ping whose
    # perpendicular passes through the point (a few Newton steps from the nearest point on the track).
    for _ in range(6):
        E0, N0, h = geom.at(t)
        hr = np.radians(float(h))
        fx, fy = np.sin(hr), np.cos(hr)
        along = (E - float(E0)) * fx + (N - float(N0)) * fy
        Ea, Na, _ = geom.at(t - 0.5)
        Eb, Nb, _ = geom.at(t + 0.5)
        vproj = (float(Eb) - float(Ea)) * fx + (float(Nb) - float(Na)) * fy  # m per second along the heading
        if abs(vproj) < 1e-3 or abs(along) < 1e-3:
            break
        t += float(np.clip(along / vproj, -30.0, 30.0))
    E0, N0, h = geom.at(t)
    b = np.radians(float(h) + 90.0)
    g = float((E - float(E0)) * np.sin(b) + (N - float(N0)) * np.cos(b))  # signed distance to starboard of the track
    wt = np.asarray(wd.time, float)
    ok = np.isfinite(wt)
    if ok.sum() < 2 or t < wt[ok][0] - 1.0 or t > wt[ok][-1] + 1.0:
        return None
    row = float(np.interp(t, wt[ok], np.arange(wd.n_pings)[ok]))
    r = g
    if wd.range_type == "slant":
        r = float(np.sign(g) * np.sqrt(g * g + _bottom_at(wd, row, g) ** 2)) if g != 0 else _bottom_at(wd, row, 1.0)
    if not (float(wd.range_m[0]) <= r <= float(wd.range_m[-1])):
        return None
    return row, r


def _beyond(geom: LineGeometry, E: float, N: float, end: int) -> bool:
    """True if the point lies beyond the end vertex ``end`` (0 or last) of the track, outside the line."""
    j = 1 if end == 0 else end - 1
    vx, vy = geom.E[end] - geom.E[j], geom.N[end] - geom.N[j]
    return bool((E - geom.E[end]) * vx + (N - geom.N[end]) * vy > 0)
