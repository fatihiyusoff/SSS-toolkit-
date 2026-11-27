"""The picture of a contact: a capture of the waterfall around it that the user can zoom, pan and measure on.

When a contact is picked, a patch of the waterfall (about 60 m each way, at the file's own resolution) is stored with the contact
(``C001.cap.npz``). The contact editor shows it true to scale (equal metres per pixel across and along the track), lets the user
zoom and pan, and draw the length, width and shadow of the object on it. The picture that goes into the exports and the PDF report
(``C001.png``) is rendered from the capture with the chosen field of view, brightness, palette, scale frame and measurements, so it
can be changed later without going back to the waterfall.

Coordinates here are metres from the contact: ``x`` across the track (towards starboard, as the waterfall's range axis runs) and
``y`` along the track (down = later pings).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

CAPTURE_HALF_M = 60.0  # the patch stored with a contact reaches this far from it (zoom out limit)
MIN_HALF_M, MAX_HALF_M = 1.0, CAPTURE_HALF_M
FRAME_PX = 40  # width of the scale frame round the picture
MEAS_KINDS = ("length", "width", "shadow")
MEAS_LABELS = {"length": "Length", "width": "Width", "shadow": "Shadow"}
MEAS_COLOURS = {"length": (0, 220, 255), "width": (255, 80, 220), "shadow": (255, 170, 0)}
MARK_COLOURS = ((0, 0, 0), (255, 220, 0))
_NICE = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # old Pillow: the small bitmap font
        return ImageFont.load_default()


def _hex(v: str, default: str = "#ffd400") -> str:
    v = str(v or "")
    ok = len(v) == 7 and v[0] == "#" and all(ch in "0123456789abcdefABCDEF" for ch in v[1:])
    return v.lower() if ok else default


def _rgb(v: str) -> Tuple[int, int, int]:
    v = _hex(v)
    return int(v[1:3], 16), int(v[3:5], 16), int(v[5:7], 16)


def nice_step(span_m: float, target: int = 8) -> float:
    """A tick step from 1-2-5 steps that gives roughly ``target`` ticks over ``span_m``."""
    want = span_m / max(target, 1)
    return next((s for s in _NICE if s >= want), _NICE[-1])


# ----------------------------------------------------------------------------------------
# view (how the capture is cut and shown) and measurements
# ----------------------------------------------------------------------------------------
@dataclass
class ContactView:
    half_m: float = 25.0  # half the side of the field of view
    dx: float = 0.0  # centre of the field, metres from the contact
    dy: float = 0.0
    black: float = 0.0  # display levels (0..255) of the waterfall that become black / white
    white: float = 255.0
    gamma: float = 1.0  # > 1 brightens (as the map's gamma)
    palette: str = "Grey"
    frame: bool = True  # scale frame (graduated border) round the picture
    marker: bool = True  # ring at the contact
    burn: bool = False  # show all the measurements: in the editor and in the saved picture (off: only the one being drawn is shown)
    ring_color: str = "#ffd400"  # colour of the ring round the contact
    show_id: bool = True  # the contact ID (and class) written on the picture / in the scale frame
    invert: bool = False  # swap light and dark
    equalize: bool = False  # histogram equalisation of the capture's levels
    wf: Optional[list] = None  # [black, white, gamma, invert] as the waterfall showed it when the contact was picked

    def validate(self) -> "ContactView":
        self.half_m = float(min(max(self.half_m, MIN_HALF_M), MAX_HALF_M))
        self.black = float(min(max(self.black, 0.0), 254.0))
        self.white = float(min(max(self.white, self.black + 1.0), 255.0))
        self.gamma = float(min(max(self.gamma, 0.1), 10.0))
        self.ring_color = _hex(self.ring_color)
        lim = CAPTURE_HALF_M
        self.dx, self.dy = float(min(max(self.dx, -lim), lim)), float(min(max(self.dy, -lim), lim))
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ContactView":
        keys = {f.name for f in fields(cls)}
        try:
            return cls(**{k: v for k, v in (d or {}).items() if k in keys}).validate()
        except (TypeError, ValueError):
            return cls()


Segment = Tuple[Tuple[float, float], Tuple[float, float]]


def measure_values(meas: Dict[str, Segment], ground_m: float, altitude_m: Optional[float]) -> Dict[str, Optional[float]]:
    """Length, width, shadow and height (m) from the drawn segments.

    Length and width are the true distance between the end points. The shadow is measured along the ground away from the
    fish (the across-track part of the segment); the height follows from it: ``H = S h / (R + S)`` with ``R`` the ground range to
    the nearer end of the shadow, the base of the object (flat seabed assumed)."""
    from .contacts import height_from_shadow

    out: Dict[str, Optional[float]] = {"length_m": None, "width_m": None, "shadow_m": None, "height_m": None}
    for kind in ("length", "width"):
        s = meas.get(kind)
        if s:
            out[kind + "_m"] = round(float(np.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1])), 2)
    s = meas.get("shadow")
    if s:
        sh = abs(float(s[1][0]) - float(s[0][0]))
        out["shadow_m"] = round(sh, 2)
        near = min(abs(ground_m + s[0][0]), abs(ground_m + s[1][0]))
        if altitude_m and altitude_m > 0 and sh > 0:
            out["height_m"] = round(height_from_shadow(sh, near, altitude_m), 2)
    return out


def meas_to_json(meas: Dict[str, Segment]) -> dict:
    return {k: [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in v] for k, v in meas.items() if k in MEAS_KINDS and v}


def meas_from_json(d: Optional[dict]) -> Dict[str, Segment]:
    out: Dict[str, Segment] = {}
    for k, v in (d or {}).items():
        try:
            if k in MEAS_KINDS and len(v) == 2:
                out[k] = ((float(v[0][0]), float(v[0][1])), (float(v[1][0]), float(v[1][1])))
        except (TypeError, ValueError, IndexError):
            continue
    return out


# ----------------------------------------------------------------------------------------
# the capture
# ----------------------------------------------------------------------------------------
@dataclass
class Capture:
    patch: np.ndarray  # (rows, cols) uint8 display levels of the waterfall, 0 = no data
    bin_m: float  # metres per column (across track)
    spacing_m: float  # metres per row (along track)
    cx: float  # where the contact is in the patch, as (fractional) column / row index
    cy: float

    @classmethod
    def from_waterfall(cls, wd, row: float, range_m: float, half_m: float = CAPTURE_HALF_M) -> "Capture":
        """The patch of a waterfall around a point, always in ground range (a slant-range waterfall is corrected with the bottom track of
        each ping), so lengths, shadows and heights measured on it are true distances on the seabed."""
        if getattr(wd, "range_type", "ground") == "slant":
            return cls._from_slant(wd, row, range_m, half_m)
        nrows, nbins = wd.img.shape
        dr = max(int(np.ceil(half_m / max(wd.spacing_m, 1e-3))), 2)
        dc = max(int(np.ceil(half_m / max(wd.bin_m, 1e-3))), 2)
        c_ct = (range_m - float(wd.range_m[0])) / wd.bin_m
        r0, c0 = int(round(row)) - dr, int(round(c_ct)) - dc
        r1, c1 = int(round(row)) + dr + 1, int(round(c_ct)) + dc + 1
        patch = np.zeros((r1 - r0, c1 - c0), np.uint8)
        rr0, rr1, cc0, cc1 = max(r0, 0), min(r1, nrows), max(c0, 0), min(c1, nbins)
        if rr1 > rr0 and cc1 > cc0:
            patch[rr0 - r0: rr1 - r0, cc0 - c0: cc1 - c0] = wd.img[rr0:rr1, cc0:cc1]
        return cls(patch, float(wd.bin_m), float(wd.spacing_m), float(c_ct - c0), float(row - r0))

    @classmethod
    def _from_slant(cls, wd, row: float, range_m: float, half_m: float) -> "Capture":
        from .crosslink import _bottom_at, ground_range_at

        nrows, nbins = wd.img.shape
        g0 = ground_range_at(wd, row, range_m)
        dr = max(int(np.ceil(half_m / max(wd.spacing_m, 1e-3))), 2)
        dc = max(int(np.ceil(half_m / max(wd.bin_m, 1e-3))), 2)
        r0, r1 = int(round(row)) - dr, int(round(row)) + dr + 1
        patch = np.zeros((r1 - r0, 2 * dc + 1), np.uint8)
        g = g0 + (np.arange(-dc, dc + 1)) * wd.bin_m                       # the ground-range grid of the patch
        side = np.where(g < 0, -1.0, 1.0)
        for r in range(max(r0, 0), min(r1, nrows)):
            a = _bottom_at(wd, r, g0)
            col = np.rint((side * np.sqrt(g * g + a * a) - float(wd.range_m[0])) / wd.bin_m).astype(int)
            ok = (col >= 0) & (col < nbins)
            patch[r - r0, ok] = wd.img[r, col[ok]]
        return cls(patch, float(wd.bin_m), float(wd.spacing_m), float(dc), float(row - r0))

    def save(self, path: str) -> str:
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, patch=self.patch, geo=np.array([self.bin_m, self.spacing_m, self.cx, self.cy], float))
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: str) -> "Capture":
        with np.load(path) as z:
            g = z["geo"]
            return cls(np.asarray(z["patch"], np.uint8), float(g[0]), float(g[1]), float(g[2]), float(g[3]))

    @property
    def extent_m(self) -> Tuple[float, float, float, float]:
        """x min, x max, y min, y max of the patch, metres from the contact."""
        h, w = self.patch.shape
        return (-self.cx * self.bin_m, (w - 1 - self.cx) * self.bin_m, -self.cy * self.spacing_m, (h - 1 - self.cy) * self.spacing_m)


def _reduce(patch: np.ndarray, fr: int, fc: int):
    """Block means of the valid levels (and the fraction of valid samples) by factors ``fr`` x ``fc``."""
    h, w = patch.shape
    hh, ww = (h // fr) * fr, (w // fc) * fc
    p = patch[:hh, :ww].astype(np.float32).reshape(hh // fr, fr, ww // fc, fc)
    valid = (p > 0).astype(np.float32)
    n = valid.sum(axis=(1, 3))
    lev = np.where(n > 0, (p * valid).sum(axis=(1, 3)) / np.maximum(n, 1.0), 0.0)
    return lev.astype(np.float32), (n / (fr * fc)).astype(np.float32)


class ContactPicture:
    """Capture + view + measurements of one contact: the editor's model (no widgets) and the renderer of the saved picture."""

    def __init__(self, cap: Capture, view: Optional[ContactView] = None, meas: Optional[Dict[str, Segment]] = None):
        self.cap = cap
        self.view = (view or ContactView()).validate()
        self.meas: Dict[str, Segment] = dict(meas or {})
        self.target: Tuple[float, float] = (0.0, 0.0)  # where the user has put the contact, metres from the pick (the capture's origin)
        self._reduced: Dict[Tuple[int, int], tuple] = {}

    # -- geometry -----------------------------------------------------------------------------
    def mpp(self, size_px: int) -> float:
        """Metres per pixel of the field at ``size_px`` pixels across."""
        return 2.0 * self.view.half_m / float(size_px)

    def px_to_m(self, px: float, py: float, size_px: int) -> Tuple[float, float]:
        m = self.mpp(size_px)
        return self.view.dx + (px - size_px / 2.0) * m, self.view.dy + (py - size_px / 2.0) * m

    def m_to_px(self, x: float, y: float, size_px: int) -> Tuple[float, float]:
        m = self.mpp(size_px)
        return (x - self.view.dx) / m + size_px / 2.0, (y - self.view.dy) / m + size_px / 2.0

    def zoom(self, factor: float, anchor_px: Optional[Tuple[float, float]] = None, size_px: int = 640) -> None:
        """Zoom in (``factor`` > 1) or out; the point under ``anchor_px`` stays where it is."""
        if anchor_px is not None:
            ax, ay = self.px_to_m(anchor_px[0], anchor_px[1], size_px)
        old = self.view.half_m
        self.view.half_m = float(min(max(old / factor, MIN_HALF_M), MAX_HALF_M))
        if anchor_px is not None:
            m = self.mpp(size_px)
            self.view.dx = ax - (anchor_px[0] - size_px / 2.0) * m
            self.view.dy = ay - (anchor_px[1] - size_px / 2.0) * m
        self._clamp_centre()

    def pan_px(self, dpx: float, dpy: float, size_px: int = 640) -> None:
        m = self.mpp(size_px)
        self.view.dx -= dpx * m
        self.view.dy -= dpy * m
        self._clamp_centre()

    def reset_view(self) -> None:
        self.view.dx, self.view.dy = self.target
        self.view.half_m = 25.0

    # -- the target (the contact's position) ------------------------------------------------------
    def set_target(self, x: float, y: float) -> None:
        """Put the contact at ``x`` across (starboard +) / ``y`` along the track (later pings +), metres from where it was picked; kept
        inside the capture."""
        x0, x1, y0, y1 = self.cap.extent_m
        self.target = (float(min(max(x, x0), x1)), float(min(max(y, y0), y1)))

    def move_target_px(self, px: float, py: float, size_px: int = 640) -> None:
        """Put the contact at a point of the picture."""
        self.set_target(*self.px_to_m(px, py, size_px))

    def reset_target(self) -> None:
        self.target = (0.0, 0.0)

    @property
    def target_moved(self) -> bool:
        return abs(self.target[0]) > 1e-9 or abs(self.target[1]) > 1e-9

    def recentre(self, tx: float, ty: float) -> None:
        """Make the point ``tx``, ``ty`` (metres from the current origin) the new origin, as when the contact has been moved there: the
        capture, the field of view and the measurements are re-expressed from it, so the ring, the scale frame and every position
        read from the picture refer to the new position."""
        cap = self.cap
        cap.cx += tx / cap.bin_m
        cap.cy += ty / cap.spacing_m
        v = self.view
        v.dx, v.dy = v.dx - tx, v.dy - ty
        self.meas = {k: ((a[0] - tx, a[1] - ty), (b[0] - tx, b[1] - ty)) for k, (a, b) in self.meas.items()}
        self.target = (0.0, 0.0)
        self._reduced.clear()
        v.validate()

    def _clamp_centre(self) -> None:
        x0, x1, y0, y1 = self.cap.extent_m
        self.view.dx = float(min(max(self.view.dx, x0), x1))
        self.view.dy = float(min(max(self.view.dy, y0), y1))

    # -- measurements -----------------------------------------------------------------------------
    def set_measure(self, kind: str, p0_px: Tuple[float, float], p1_px: Tuple[float, float], size_px: int = 640) -> None:
        if kind not in MEAS_KINDS:
            raise ValueError(kind)
        self.meas[kind] = (self.px_to_m(*p0_px, size_px), self.px_to_m(*p1_px, size_px))

    def clear_measure(self, kind: Optional[str] = None) -> None:
        if kind is None:
            self.meas.clear()
        else:
            self.meas.pop(kind, None)

    def values(self, ground_m: float, altitude_m: Optional[float]) -> Dict[str, Optional[float]]:
        return measure_values(self.meas, ground_m, altitude_m)

    # -- rendering ------------------------------------------------------------------------------
    def _field_levels(self, size_px: int):
        """Display levels (float 0..255) and validity of the field, resampled to ``size_px`` square at equal metres per pixel."""
        from scipy.ndimage import map_coordinates

        cap, v = self.cap, self.view
        m = self.mpp(size_px)
        fc = max(1, int(m / cap.bin_m))
        fr = max(1, int(m / cap.spacing_m))
        key = (fr, fc)
        if key not in self._reduced:
            self._reduced[key] = _reduce(cap.patch, fr, fc) if key != (1, 1) else (cap.patch.astype(np.float32), (cap.patch > 0).astype(np.float32))
            if len(self._reduced) > 6:
                self._reduced.pop(next(iter(self._reduced)))
        lev, frac = self._reduced[key]
        t = (np.arange(size_px, dtype=np.float64) + 0.5 - size_px / 2.0) * m
        xs, ys = v.dx + t, v.dy + t
        cols = ((cap.cx + xs / cap.bin_m) + 0.5) / fc - 0.5
        rows = ((cap.cy + ys / cap.spacing_m) + 0.5) / fr - 0.5
        rr, cc = np.meshgrid(rows, cols, indexing="ij")
        coords = np.stack([rr, cc])
        a = map_coordinates(lev, coords, order=1, mode="constant", cval=0.0)
        f = map_coordinates(frac, coords, order=1, mode="constant", cval=0.0)
        return a, f > 0.5

    def _equalise_curve(self):
        """Levels -> equalised levels (0..255) from the histogram of the valid samples of the whole capture."""
        if getattr(self, "_eq", None) is None:
            lv = self.cap.patch[self.cap.patch > 0]
            h = np.bincount(lv, minlength=256).astype(np.float64)[1:]
            cdf = np.cumsum(h)
            cdf = cdf / cdf[-1] if cdf[-1] > 0 else np.linspace(0, 1, 255)
            self._eq = (np.arange(1, 256, dtype=np.float64), 1.0 + 254.0 * cdf)
        return self._eq

    def match_waterfall(self) -> None:
        """Back to the look of the waterfall the contact was picked in (black, white, gamma, invert); plain levels if that is not known."""
        v = self.view
        b, w, g, inv = (list(v.wf) + [False])[:4] if v.wf and len(v.wf) >= 3 else (0.0, 255.0, 1.0, False)
        v.black, v.white, v.gamma, v.invert, v.equalize = float(b), float(w), float(g), bool(inv), False
        v.validate()

    def auto_stretch(self, lo_pct: float = 2.0, hi_pct: float = 99.5) -> None:
        """Black and white levels from the percentiles of what is in the current field of view."""
        a, valid = self._field_levels(160)
        if valid.sum() < 20:
            return
        lo, hi = np.percentile(a[valid], [lo_pct, hi_pct])
        self.view.black, self.view.white = float(lo), float(max(hi, lo + 2.0))
        self.view.validate()

    def cursor_info(self, x_m: float, y_m: float, contact, altitude_m: Optional[float] = None) -> Dict[str, Optional[float]]:
        """What lies under a point of the picture, ``x_m`` across (starboard positive) and ``y_m`` along the track (forward positive), metres
        from the contact: ground and slant range, ping, and, if the contact knows the track heading, UTM and lat / lon."""
        from .geo import utm_to_latlon

        g = float(contact.ground_m) + x_m
        alt = altitude_m if altitude_m is not None else contact.altitude_m
        out: Dict[str, Optional[float]] = {"x": x_m, "y": y_m, "ground_m": g, "slant_m": float(np.hypot(g, alt)) if alt else None,
                                           "ping": contact.ping + y_m / max(self.cap.spacing_m, 1e-6), "E": None, "N": None, "lat": None, "lon": None}
        if contact.heading is not None:
            h = np.radians(float(contact.heading))
            out["E"] = float(contact.E + x_m * np.cos(h) + y_m * np.sin(h))      # starboard is heading + 90 deg
            out["N"] = float(contact.N - x_m * np.sin(h) + y_m * np.cos(h))
            la, lo = utm_to_latlon(np.array([out["E"]]), np.array([out["N"]]), contact.zone, contact.north)
            out["lat"], out["lon"] = float(la[0]), float(lo[0])
        return out

    def field_rgb(self, size_px: int, lut: Optional[np.ndarray] = None) -> np.ndarray:
        v = self.view
        a, valid = self._field_levels(size_px)
        if v.equalize:
            xs, ys = self._equalise_curve()
            a = np.interp(a, xs, ys)
        x = np.clip((a - v.black) / max(v.white - v.black, 1e-3), 0.0, 1.0)
        if abs(v.gamma - 1.0) > 1e-6:
            x = x ** (1.0 / v.gamma)
        if v.invert:
            x = 1.0 - x
        idx = (x * 255.0 + 0.5).astype(np.uint8)
        table = np.asarray(lut, np.uint8) if lut is not None else np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
        rgb = table[idx]
        rgb[~valid] = (30, 30, 30)
        return rgb

    def render(self, size_px: int = 640, lut: Optional[np.ndarray] = None, label: str = "", meas=True, editing: bool = False):
        """The picture as a PIL image: the field, the contact ring (if on), the measurements (``meas``) and the scale: the graduated
        frame if it is on, otherwise a scale bar. ``meas``: True = all the measurements, False = none, or the kinds to show (e.g. ``("length",)``). The ring is at the target (the contact's position). ``editing``: the ring is drawn
        even if switched off while the target is being placed, and the original pick is marked with a small cross."""
        from PIL import Image, ImageDraw

        v = self.view
        field_im = Image.fromarray(self.field_rgb(size_px, lut), "RGB")
        d = ImageDraw.Draw(field_im)
        if v.marker or (editing and self.target_moved):
            cx, cy = self.m_to_px(*self.target, size_px)
            rad = max(7.0, 1.2 / self.mpp(size_px))
            if -rad < cx < size_px + rad and -rad < cy < size_px + rad:
                for col, w in ((MARK_COLOURS[0], 4), (_rgb(v.ring_color), 2)):
                    d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=col, width=w)
        if editing and self.target_moved:  # where it was picked
            ox, oy = self.m_to_px(0.0, 0.0, size_px)
            for col, w in ((MARK_COLOURS[0], 3), ((255, 255, 255), 1)):
                d.line([ox - 6, oy, ox + 6, oy], fill=col, width=w)
                d.line([ox, oy - 6, ox, oy + 6], fill=col, width=w)
        show = MEAS_KINDS if meas is True else () if not meas else tuple(k for k in MEAS_KINDS if k in meas)
        if show:
            f = _font(max(11, size_px // 52))
            for kind in show:
                s = self.meas.get(kind)
                if not s:
                    continue
                p0, p1 = self.m_to_px(*s[0], size_px), self.m_to_px(*s[1], size_px)
                col = MEAS_COLOURS[kind]
                d.line([p0, p1], fill=(0, 0, 0), width=4)
                d.line([p0, p1], fill=col, width=2)
                for p in (p0, p1):
                    d.rectangle([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], outline=(0, 0, 0), fill=col)
                length = float(np.hypot(s[1][0] - s[0][0], s[1][1] - s[0][1])) if kind != "shadow" else abs(s[1][0] - s[0][0])
                txt = f"{MEAS_LABELS[kind][0]} {length:.2f} m"
                tx, ty = (p0[0] + p1[0]) / 2.0 + 6, (p0[1] + p1[1]) / 2.0 + 4
                box = d.textbbox((tx, ty), txt, font=f)
                d.rectangle([box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=(0, 0, 0))
                d.text((tx, ty), txt, fill=col, font=f)
        if not v.frame:  # the graduated frame is the scale; a second bar beside it only confuses
            self._scale_bar(d, size_px)
        if not v.show_id:
            label = ""
        if not v.frame:
            if label:
                d.text((6, 4), label, fill=(255, 255, 255), font=_font(max(12, size_px // 45)))
            return field_im
        return self._framed(field_im, size_px, label)

    def _scale_bar(self, d, size_px: int) -> None:
        m = self.mpp(size_px)
        bar = max([x for x in _NICE if x <= 2.0 * self.view.half_m / 4.0] or [_NICE[0]])  # the longest 1-2-5 bar within a quarter of the field
        bw = bar / m
        f = _font(max(11, size_px // 52))
        x0, y0 = 10, size_px - 14
        d.rectangle([x0 - 4, y0 - 20, x0 + bw + 46, y0 + 8], fill=(0, 0, 0))
        d.line([x0, y0, x0 + bw, y0], fill=(255, 255, 255), width=2)
        for x in (x0, x0 + bw):
            d.line([x, y0 - 4, x, y0 + 4], fill=(255, 255, 255), width=1)
        d.text((x0 + bw + 6, y0 - 9), f"{bar:g} m", fill=(255, 255, 255), font=f)

    def _framed(self, im, size_px: int, label: str):
        """The picture inside a graduated frame: ticks every 1-2-5 m, labelled in metres from the contact (across track along the
        bottom, along track down the left side)."""
        from PIL import Image, ImageDraw

        M = FRAME_PX
        out = Image.new("RGB", (size_px + 2 * M, size_px + 2 * M), (28, 28, 28))
        out.paste(im, (M, M))
        d = ImageDraw.Draw(out)
        f = _font(max(10, size_px // 56))
        v, m = self.view, self.mpp(size_px)
        step = nice_step(2.0 * v.half_m)
        ox, oy = self.target  # the ticks count metres from the target (the contact), not from where it was picked
        lo_x, hi_x = v.dx - v.half_m - ox, v.dx + v.half_m - ox
        lo_y, hi_y = v.dy - v.half_m - oy, v.dy + v.half_m - oy
        white, grey = (235, 235, 235), (150, 150, 150)
        d.rectangle([M - 1, M - 1, M + size_px, M + size_px], outline=white)
        sub = step / 5.0 if step / 5.0 / m >= 6 else step
        for lo, hi, horizontal in ((lo_x, hi_x, True), (lo_y, hi_y, False)):
            k = int(np.ceil(lo / sub - 1e-9))
            while k * sub <= hi + 1e-9:
                val = k * sub
                pos = M + (val + (ox if horizontal else oy) - (v.dx if horizontal else v.dy)) / m + size_px / 2.0
                major = abs(val / step - round(val / step)) < 1e-6
                ln = 9 if major else 4
                if horizontal:
                    for yy, sgn in ((M, -1), (M + size_px, 1)):
                        d.line([pos, yy, pos, yy + sgn * ln], fill=white if major else grey)
                    if major:
                        d.text((pos, M + size_px + 11), f"{val:g}", fill=white, font=f, anchor="mt")
                else:
                    for xx, sgn in ((M, -1), (M + size_px, 1)):
                        d.line([xx, pos, xx + sgn * ln, pos], fill=white if major else grey)
                    if major:
                        d.text((M - 11, pos), f"{val:g}", fill=white, font=f, anchor="rm")
                k += 1
        d.text((M + size_px / 2.0, out.size[1] - 3), "metres from the contact: across track (+ starboard) along the bottom, along track (+ later pings, down) at the left",
               fill=grey, font=f, anchor="ms")
        if label:
            d.text((M, 6), label, fill=(255, 255, 255), font=_font(max(13, size_px // 40)))
        return out

    def save_png(self, path: str, size_px: int = 720, lut: Optional[np.ndarray] = None, label: str = "") -> str:
        """The picture used by the exports and the report: measurements are drawn into it when the view says so (``burn``)."""
        self.render(size_px, lut, label, meas=self.view.burn).save(path)
        return path


def lut_for(palette: str) -> Optional[np.ndarray]:
    """The 256 x 3 colour table of a palette of the palette store (None = grey, also for an unknown name)."""
    if not palette or palette == "Grey":
        return None
    try:
        from .palettes import ColorScale, PaletteStore

        return PaletteStore().lut(ColorScale(palette=palette))
    except (KeyError, ValueError, OSError):
        return None
