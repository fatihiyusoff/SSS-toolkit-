"""Waterfall annotation: adjustable range (scale) lines and annotation rows with the data the user chooses.

* **Range lines** - vertical lines every ``scale_interval`` (metres or feet) from the nadir, dotted, solid or as cross hairs.
* **Annotation rows** - a horizontal line with the range labels and a block of text (ping number, time, position, heading, ...)
  every N pings, every N seconds, or every N metres/feet along the line.

The options are plain data (``AnnotationOptions``); ``draw`` paints them onto a PIL image of the waterfall.
"""
from __future__ import annotations

import datetime as _dt
import math
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

FIELDS = ("line", "kp", "ping", "time", "xy", "geo", "heading", "altitude", "speed", "distance")
FIELD_LABELS = {
    "line": "Line name", "kp": "KP (from the file)", "ping": "Ping number", "time": "Time (UTC)", "xy": "Position (XY, UTM)", "geo": "Position (GEO)",
    "heading": "Heading", "altitude": "Altitude", "speed": "Speed", "distance": "Distance along the line",
}
MODES = ("pings", "time", "distance")
MODE_LABELS = {"pings": "At a ping interval", "time": "At a time interval (s)", "distance": "At a distance interval"}
STYLES = ("dotted", "solid", "cross")
STYLE_LABELS = {"dotted": "Dotted lines", "solid": "Solid lines", "cross": "Cross-hair lines"}
UNITS = ("m", "ft")
M_PER_UNIT = {"m": 1.0, "ft": 0.3048}
MAX_LINES = 160  # more range lines than this (a tiny interval on a wide view) are thinned out


@dataclass
class AnnotationOptions:
    enabled: bool = True  # the annotation text
    fields: Tuple[str, ...] = ("kp", "ping", "time")
    mode: str = "pings"
    interval_pings: int = 500
    interval_s: float = 60.0
    interval_dist: float = 500.0  # in ``units``
    horizontal: bool = True  # a horizontal line (with range labels) at each annotation row
    range_lines: bool = True  # vertical range lines
    scale_interval: float = 50.0  # in ``units``
    style: str = "dotted"
    units: str = "m"
    opaque_text: bool = False
    color: str = "#3a9bff"
    draw_bottom: bool = True  # draw the bottom track on the slant-range waterfall

    def validate(self) -> "AnnotationOptions":
        if self.mode not in MODES:
            raise ValueError(f"annotation interval type must be one of {MODES}")
        if self.style not in STYLES:
            raise ValueError(f"line style must be one of {STYLES}")
        if self.units not in UNITS:
            raise ValueError("units are m or ft")
        bad = [f for f in self.fields if f not in FIELDS]
        if bad:
            raise ValueError(f"unknown annotation field {bad[0]}")
        if self.interval_pings < 1:
            raise ValueError("the ping interval must be at least 1")
        if self.interval_s <= 0 or self.interval_dist <= 0:
            raise ValueError("the time and distance intervals must be above 0")
        if self.scale_interval <= 0:
            raise ValueError("the scale line interval must be above 0")
        c = self.color
        if not (len(c) == 7 and c[0] == "#" and all(ch in "0123456789abcdefABCDEF" for ch in c[1:])):
            raise ValueError("the colour is written #rrggbb")
        return self

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fields"] = list(self.fields)
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "AnnotationOptions":
        """Options from a saved dictionary; anything missing or invalid falls back to the defaults."""
        base = cls()
        if not isinstance(d, dict):
            return base
        kw = {}
        for k, dv in asdict(base).items():
            if k not in d:
                continue
            v = d[k]
            try:
                if k == "fields":
                    kw[k] = tuple(str(x) for x in v)
                elif isinstance(dv, bool):
                    kw[k] = bool(v)
                elif isinstance(dv, int):
                    kw[k] = int(v)
                elif isinstance(dv, float):
                    kw[k] = float(v)
                else:
                    kw[k] = str(v)
            except (TypeError, ValueError):
                pass
        try:
            return cls(**{**asdict(base), **kw}).validate()
        except ValueError:
            return base

    @property
    def m_per_unit(self) -> float:
        return M_PER_UNIT[self.units]


def _changes(q: np.ndarray) -> np.ndarray:
    """Rows where the integer bucket ``q`` differs from the row before (NaN buckets never count)."""
    q = np.asarray(q, float)
    ok = np.isfinite(q)
    out = np.zeros(q.size, bool)
    if q.size > 1:
        prev = q[:-1]
        out[1:] = ok[1:] & ok[:-1] & (q[1:] != prev)
    return np.nonzero(out)[0]


def annotation_rows(wd, opts: AnnotationOptions) -> np.ndarray:
    """Rows (ping indices) where an annotation is drawn: the first ping at or after each multiple of the interval."""
    n = wd.n_pings
    if n < 2:
        return np.zeros(0, int)
    if opts.mode == "pings":
        k = max(int(opts.interval_pings), 1)
        return _changes(np.floor_divide(np.asarray(wd.ping_number, np.int64), k))
    if opts.mode == "time":
        return _changes(np.floor(np.asarray(wd.time, float) / float(opts.interval_s)))
    dist = np.arange(n) * float(wd.spacing_m)  # distance along the line, from the median ping spacing
    return _changes(np.floor(dist / (float(opts.interval_dist) * opts.m_per_unit)))


def _speed_knots(wd, row: int, half: int = 20) -> float:
    a, b = max(row - half, 0), min(row + half, wd.n_pings - 1)
    if b <= a:
        return float("nan")
    from .geo import latlon_to_utm

    lat, lon, t = np.asarray(wd.lat, float)[[a, b]], np.asarray(wd.lon, float)[[a, b]], np.asarray(wd.time, float)[[a, b]]
    if not (np.isfinite(lat).all() and np.isfinite(lon).all() and np.isfinite(t).all()) or t[1] <= t[0]:
        return float("nan")
    E, N, _, _ = latlon_to_utm(lat, lon)
    return float(np.hypot(E[1] - E[0], N[1] - N[0]) / (t[1] - t[0]) / 0.514444)


def label_lines(wd, row: int, opts: AnnotationOptions) -> List[str]:
    """The annotation text of one row: one line per chosen field, in a fixed order."""
    out: List[str] = []
    u, mu = opts.units, opts.m_per_unit
    for f in FIELDS:
        if f not in opts.fields:
            continue
        if f == "line":
            out.append(str(wd.name))
        elif f == "kp":
            kp = getattr(wd, "kp", None)
            if kp is not None and np.isfinite(kp[row]):
                out.append(f"KP {float(kp[row]):.3f}")
        elif f == "ping":
            out.append(f"Ping {int(wd.ping_number[row])}")
        elif f == "time":
            t = float(wd.time[row])
            if np.isfinite(t):
                out.append(_dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") + " UTC")
        elif f in ("xy", "geo"):
            lat, lon = float(wd.lat[row]), float(wd.lon[row])
            if not (np.isfinite(lat) and np.isfinite(lon)):
                continue
            if f == "geo":
                out.append(f"{abs(lat):.6f}{'N' if lat >= 0 else 'S'} {abs(lon):.6f}{'E' if lon >= 0 else 'W'}")
            else:
                from .geo import latlon_to_utm

                E, N, zone, north = latlon_to_utm(np.asarray([lat]), np.asarray([lon]))
                out.append(f"E {float(E[0]):.1f}  N {float(N[0]):.1f}  (UTM {int(zone)}{'N' if north else 'S'})")
        elif f == "heading":
            h = float(wd.heading[row])
            if np.isfinite(h):
                out.append(f"Heading {h % 360.0:.1f} deg")
        elif f == "altitude":
            a = float(wd.altitude[row])
            if not np.isfinite(a) and getattr(wd, "bottom_port", None) is not None:
                a = float(np.nanmean([wd.bottom_port[row], wd.bottom_stbd[row]]))
            if np.isfinite(a):
                out.append(f"Altitude {a / mu:.1f} {u}")
        elif f == "speed":
            s = _speed_knots(wd, row)
            if np.isfinite(s):
                out.append(f"Speed {s:.1f} kn")
        elif f == "distance":
            out.append(f"Distance {row * float(wd.spacing_m) / mu:,.0f} {u}")
    return out


def range_line_positions(wd, view, w: int, opts: AnnotationOptions, margin_left: int) -> List[Tuple[float, float]]:
    """``(range in the chosen unit, screen x)`` of the range lines in view."""
    dw = w - margin_left
    lo = float(wd.range_m[0]) + view.col0 * wd.bin_m
    hi = lo + dw * view.bpp * wd.bin_m
    step = opts.scale_interval * opts.m_per_unit
    n = (hi - lo) / step
    if n > MAX_LINES:
        step *= math.ceil(n / MAX_LINES)
    k0, k1 = int(math.ceil(lo / step - 1e-9)), int(math.floor(hi / step + 1e-9))
    out = []
    for k in range(k0, k1 + 1):
        rm = k * step
        x = margin_left + (((rm - float(wd.range_m[0])) / wd.bin_m) - view.col0) / view.bpp
        out.append((rm / opts.m_per_unit, x))
    return out


def _dotted(d, p0, p1, fill, on: float = 3.0, off: float = 4.0) -> None:
    (x0, y0), (x1, y1) = p0, p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    t = 0.0
    while t < length:
        e = min(t + on, length)
        d.line([(x0 + ux * t, y0 + uy * t), (x0 + ux * e, y0 + uy * e)], fill=fill)
        t += on + off


def draw(d, wd, view, w: int, h: int, opts: AnnotationOptions, *, margin_left: int, margin_top: int,
         bg: Tuple[int, int, int] = (0, 0, 0)) -> None:
    """Paint the range lines and annotation rows onto ``d`` (a PIL ImageDraw). The caller repaints the rulers on top."""
    col = tuple(int(opts.color[i : i + 2], 16) for i in (1, 3, 5))
    xs = range_line_positions(wd, view, w, opts, margin_left) if (opts.range_lines or opts.horizontal) else []
    rows = annotation_rows(wd, opts) if (opts.enabled or opts.horizontal or opts.style == "cross") else np.zeros(0, int)
    vis = (h - margin_top) * view.ppr
    rows = rows[(rows >= view.row0 - 2) & (rows <= view.row0 + vis + 2)]
    ys = [margin_top + (int(r) + 0.5 - view.row0) / view.ppr for r in rows]

    def line(p0, p1):
        if opts.style == "solid":
            d.line([p0, p1], fill=col)
        else:
            _dotted(d, p0, p1, col)

    if opts.range_lines:
        for _, x in xs:
            if not (margin_left <= x <= w):
                continue
            if opts.style == "cross":
                for y in ys:
                    d.line([(x - 6, y), (x + 6, y)], fill=col)
                    d.line([(x, y - 6), (x, y + 6)], fill=col)
            else:
                line((x, margin_top), (x, h))
    for r, y in zip(rows, ys):
        if opts.horizontal and opts.style != "cross":
            line((margin_left, y), (w, y))
        if opts.horizontal:
            for val, x in xs:
                if margin_left <= x <= w - 24:
                    _text(d, (x + 3, y + 2), f"{abs(val):g} {opts.units}" if val else "0", col, bg, opts.opaque_text)
        if opts.enabled:
            txt = label_lines(wd, int(r), opts)
            lh = 12
            top = y - lh * len(txt) - 2
            if top < margin_top:  # near the top edge: put the block under the line
                top = y + 16
            for i, s in enumerate(txt):
                _text(d, (margin_left + 5, top + i * lh), s, col, bg, opts.opaque_text)


def _text(d, xy, s: str, col, bg, opaque: bool) -> None:
    if opaque:
        x0, y0, x1, y1 = d.textbbox(xy, s)
        d.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], fill=bg)
    d.text(xy, s, fill=col)
