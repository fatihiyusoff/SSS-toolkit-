"""Measure tool: distance, bearing and length along a polyline, in the map and in a waterfall.

Both windows use one :class:`Ruler`. A ruler point carries two things:

* ``x, y`` - plane coordinates in metres in which the length is taken. In the map these are UTM easting and northing.
  In a waterfall they are the distance along the line (from the fish track) and the ground range across it, so a
  straight line drawn on the picture is measured as it would be on the seabed (the slant range of an uncorrected
  waterfall is converted to ground range with the bottom track first);
* ``E, N`` - the UTM position of the point (None when it is not known), used for the bearing.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from . import crosslink as XL


@dataclass(frozen=True)
class MeasurePoint:
    x: float
    y: float
    E: Optional[float] = None
    N: Optional[float] = None


@dataclass(frozen=True)
class Leg:
    """One segment of the ruler."""
    length: float
    dx: float
    dy: float
    bearing: Optional[float]  # degrees clockwise from north, from the UTM positions; None if they are not known


def bearing_deg(dE: float, dN: float) -> float:
    return float(np.degrees(np.arctan2(dE, dN)) % 360.0)


def format_length(m: float) -> str:
    return f"{m / 1000.0:.3f} km" if m >= 10000.0 else f"{m:.2f} m"


class Ruler:
    """A polyline of clicked points. ``kind`` is ``"map"`` or ``"waterfall"`` (it only changes the wording)."""

    def __init__(self, kind: str = "map"):
        if kind not in ("map", "waterfall"):
            raise ValueError(kind)
        self.kind = kind
        self.points: List[MeasurePoint] = []

    # -- editing ---------------------------------------------------------------------------
    def add(self, p: MeasurePoint) -> None:
        self.points.append(p)

    def undo(self) -> bool:
        """Remove the last point; True if there was one."""
        if not self.points:
            return False
        self.points.pop()
        return True

    def clear(self) -> None:
        self.points.clear()

    # -- results ---------------------------------------------------------------------------
    @staticmethod
    def leg(a: MeasurePoint, b: MeasurePoint) -> Leg:
        dx, dy = b.x - a.x, b.y - a.y
        brg = None
        if None not in (a.E, a.N, b.E, b.N):
            dE, dN = b.E - a.E, b.N - a.N
            if dE or dN:
                brg = bearing_deg(dE, dN)
        return Leg(float(np.hypot(dx, dy)), float(dx), float(dy), brg)

    def legs(self, preview: Optional[MeasurePoint] = None) -> List[Leg]:
        pts = self.points + ([preview] if preview is not None and self.points else [])
        return [self.leg(a, b) for a, b in zip(pts[:-1], pts[1:])]

    def total(self, preview: Optional[MeasurePoint] = None) -> float:
        return float(sum(g.length for g in self.legs(preview)))

    def straight(self, preview: Optional[MeasurePoint] = None) -> float:
        """Distance from the first to the last point (differs from :meth:`total` for a bent line)."""
        pts = self.points + ([preview] if preview is not None and self.points else [])
        return self.leg(pts[0], pts[-1]).length if len(pts) >= 2 else 0.0

    def text(self, preview: Optional[MeasurePoint] = None) -> str:
        """One line for the status bar: the last leg and the running total."""
        legs = self.legs(preview)
        if not legs:
            return "Measure: click the first point" if not self.points else "Measure: click the next point"
        g = legs[-1]
        a, b = ("dE", "dN") if self.kind == "map" else ("along", "across")
        s = f"Measure  {format_length(g.length)}"
        if g.bearing is not None:
            s += f"  bearing {g.bearing:.1f}°"
        s += f"   ({a} {g.dx:+.2f} m, {b} {g.dy:+.2f} m)"
        if len(legs) > 1:
            s += f"   total {format_length(self.total(preview))} in {len(legs)} legs"
        return s

    def label(self, i: int, preview: Optional[MeasurePoint] = None) -> str:
        """Short text drawn at the middle of leg ``i``."""
        g = self.legs(preview)[i]
        s = format_length(g.length)
        return s + (f"  {g.bearing:.0f}°" if g.bearing is not None else "")


# ---- points from the two windows ------------------------------------------------------------
def map_point(E: float, N: float) -> MeasurePoint:
    return MeasurePoint(float(E), float(N), float(E), float(N))


class WaterfallMeter:
    """Turns a waterfall position (ping row and signed range) into a :class:`MeasurePoint`."""

    def __init__(self, wd, geom: Optional[XL.LineGeometry] = None):
        self.wd, self.geom = wd, geom
        n = int(wd.n_pings)
        t = np.asarray(wd.time, float)
        spacing = float(getattr(wd, "spacing_m", 0.0) or 0.0)
        along = np.arange(n) * spacing  # fallback: the median ping spacing
        self._geom_ok = False
        if geom is not None and geom.E.size >= 2 and np.isfinite(t).sum() >= 2:
            step = np.hypot(np.diff(geom.E), np.diff(geom.N))
            cum = np.concatenate([[0.0], np.cumsum(step)])
            ok = np.isfinite(t)
            along = np.interp(t, geom.t, cum)
            along = np.interp(np.arange(n), np.arange(n)[ok], along[ok])
            self._geom_ok = True
        self.along = along

    def point(self, row: float, range_m: float) -> MeasurePoint:
        wd = self.wd
        row = float(np.clip(row, 0, wd.n_pings - 1))
        g = float(range_m)
        if wd.range_type == "slant":
            a = XL._bottom_at(wd, row, g)
            g = float(np.sign(g) * np.sqrt(max(g * g - a * a, 0.0)))
        s = float(np.interp(row, np.arange(wd.n_pings), self.along))
        E = N = None
        if self.geom is not None:
            en = XL.waterfall_to_world(wd, self.geom, row, range_m)
            if en is not None:
                E, N = en
        return MeasurePoint(s, g, E, N)
