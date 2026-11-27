"""Colour palettes and the colour scale (how backscatter level becomes a colour on the screen).

A **palette** is a list of colour stops (position 0-1, RGB). The screen mapping has three steps:

1. *range*: the level range that is shown, in dB: automatic per line, automatic over all visible lines (so
   neighbouring lines are drawn on the same scale), or typed in by hand;
2. *curve*: a gamma; above 1 brightens (more colours for the dark part), below 1 darkens;
3. *palette*: the 256-entry colour table (optionally smooth or banded, optionally inverted).

Custom palettes are kept in ``palettes.json`` in the configuration folder (``~/.sidescan_toolkit``, or the folder in the
environment variable ``SIDESCAN_CONFIG_DIR``), together with the last colour scale used.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

RGB = Tuple[int, int, int]


def _hex(h: str) -> RGB:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _p(*stops: str) -> List[Tuple[float, RGB]]:
    """Evenly spaced stops from hex colours."""
    n = len(stops)
    return [(i / (n - 1), _hex(c)) for i, c in enumerate(stops)]


# Built-in palettes (colour stops chosen for this program; names are descriptive).
BUILTIN: Dict[str, List[Tuple[float, RGB]]] = {
    "Grey": _p("000000", "ffffff"),
    "Sepia": _p("140c06", "5a3a22", "a87c52", "e6cfa8", "fff6e0"),
    "Amber": _p("000000", "3a1200", "9a3d00", "e08a00", "ffd05a", "fff4c8"),
    "Phosphor": _p("000800", "003a12", "009a3a", "40e070", "b8ffcf"),
    "Ocean": _p("02081c", "0a2a5e", "0b6f9c", "35c0c8", "b4f0ea", "ffffff"),
    "Ember": _p("000000", "3b0505", "a01010", "f06000", "ffc020", "ffffe0"),
    "Spectrum": _p("08127a", "0a5ad8", "10c8d8", "4cd860", "f0e020", "f07818", "c01010"),
    "Terrain": _p("0a2a6a", "1a7ab0", "5cb868", "b8c868", "c89858", "8a5a3a", "ffffff"),
    "Ice": _p("000510", "0a2860", "2c78c8", "90c8f0", "f0fbff"),
    "Twilight": _p("04021c", "3a0a6a", "9a1a8a", "e0485a", "f8a040", "fff0a0"),
    "Copper": _p("000000", "3a1a0c", "8a4a28", "d88a58", "ffd8b0"),
    "Seabed": _p("0c1822", "2a4458", "6a8088", "b8aa88", "e8c860", "fffbe8"),
    "Contrast": _p("000000", "1a2a8a", "ffffff", "d8681a", "400000"),
    "Diverge": _p("0a2e8a", "5a8ae0", "f4f4f4", "e08a5a", "9a1a10"),
}


@dataclass
class Palette:
    name: str
    stops: List[Tuple[float, RGB]]
    builtin: bool = False

    def validate(self) -> "Palette":
        if len(self.stops) < 2:
            raise ValueError("a palette needs at least two colours")
        pos = [p for p, _ in self.stops]
        if any(not 0.0 <= p <= 1.0 for p in pos):
            raise ValueError("colour positions must be between 0 and 1")
        if not str(self.name).strip():
            raise ValueError("the palette needs a name")
        for _, c in self.stops:
            if len(c) != 3 or any(not 0 <= int(v) <= 255 for v in c):
                raise ValueError("colours must be RGB values 0-255")
        return self

    def lut(self, *, smooth: bool = True, invert: bool = False, steps: int = 24) -> np.ndarray:
        """256 x 3 uint8 colour table. Index 0 is only used for 'no data' by callers; it is a normal colour here."""
        st = sorted(self.stops, key=lambda s: s[0])
        pos = np.array([p for p, _ in st], float)
        rgb = np.array([c for _, c in st], float)
        x = np.linspace(0.0, 1.0, 256)
        if not smooth:  # banded: a handful of flat colours
            x = (np.minimum(np.floor(x * steps), steps - 1)) / max(steps - 1, 1)
        out = np.stack([np.interp(x, pos, rgb[:, k]) for k in range(3)], axis=1)
        out = np.clip(np.round(out), 0, 255).astype(np.uint8)
        return out[::-1].copy() if invert else out


# ----------------------------------------------------------------------------------------
# colour scale
# ----------------------------------------------------------------------------------------
SCALE_MODES = ("auto_line", "auto_all", "manual")
SCALE_LABELS = {"auto_line": "Auto - each line", "auto_all": "Auto - all visible lines (common)", "manual": "Manual"}


@dataclass
class ColorScale:
    palette: str = "Grey"
    smooth: bool = True
    invert: bool = False
    mode: str = "auto_line"
    vmin: float = -20.0  # dB, used in manual mode
    vmax: float = 20.0
    gamma: float = 1.0
    linear: bool = False  # grey steps proportional to the amplitude (as SonarWiz) instead of to the dB; vmin / vmax stay in dB

    def validate(self) -> "ColorScale":
        if self.mode not in SCALE_MODES:
            raise ValueError(f"scale mode must be one of {', '.join(SCALE_MODES)}")
        if not self.vmax > self.vmin:
            raise ValueError("the maximum must be above the minimum")
        if not 0.1 <= self.gamma <= 10.0:
            raise ValueError("gamma must be between 0.1 and 10")
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ColorScale":
        keys = {k: d[k] for k in ("palette", "smooth", "invert", "mode", "vmin", "vmax", "gamma", "linear") if k in d}
        return cls(**keys).validate()


def map_levels(level: np.ndarray, db_lo: float, db_hi: float, vmin: float, vmax: float, gamma: float = 1.0,
               linear: bool = False) -> np.ndarray:
    """Turn stored levels (uint16; 0 = no data, 1..65535 spread over ``db_lo``..``db_hi``) into 8-bit display values
    (0 = no data, 1..255) for the colour range ``vmin``..``vmax`` dB and a gamma."""
    span = max(db_hi - db_lo, 1e-9)
    if linear:  # a 65536-entry table over the stored levels (the amplitude of a level is 10 ** (dB / 20))
        lv = np.arange(65536, dtype=np.float64)
        amp = 10.0 ** ((db_lo + (lv - 1.0) / 65534.0 * span) / 20.0)
        a_, b_ = 10.0 ** (vmin / 20.0), 10.0 ** (vmax / 20.0)
        x = np.clip((amp - a_) / max(b_ - a_, 1e-12), 0.0, 1.0)
        if abs(gamma - 1.0) > 1e-6:
            x = x ** (1.0 / gamma)
        tab = (x * 254.0 + 1.5).astype(np.uint8)
        tab[0] = 0
        return tab[level]
    k = 65534.0 / span
    a = 1.0 + (vmin - db_lo) * k
    b = 1.0 + (vmax - db_lo) * k
    x = (level.astype(np.float32) - np.float32(a)) / np.float32(max(b - a, 1e-6))
    np.clip(x, 0.0, 1.0, out=x)
    if abs(gamma - 1.0) > 1e-6:
        np.power(x, np.float32(1.0 / gamma), out=x)  # gamma > 1 lifts the dark part, as in a monitor gamma
    out = (x * 254.0 + 1.5).astype(np.uint8)
    out[level == 0] = 0
    return out


def shown_range(scale: "ColorScale", lines: Sequence, line=None) -> Tuple[float, float]:
    """The dB range the map shows in black..white for ``scale``: the manual range, the 1-99 % of ``line`` (auto, each line)
    or of all ``lines`` (auto, common). Lines without levels are ignored; with none it is 0..1."""
    if scale.mode == "manual":
        return float(scale.vmin), float(scale.vmax)
    have = [ln for ln in lines if getattr(ln, "level", None) is not None]
    if scale.mode == "auto_line" and line is not None and getattr(line, "level", None) is not None:
        return float(line.db_p1), float(line.db_p99)
    if not have:
        return 0.0, 1.0
    return min(ln.db_p1 for ln in have), max(ln.db_p99 for ln in have)


def db_to_wf_level(db: float, lo: float, hi: float) -> float:
    """Display level 0..255 of a waterfall (dB ``lo`` at 0, ``hi`` at 255) for a dB value."""
    return (db - lo) / max(hi - lo, 1e-9) * 255.0


def wf_level_to_db(level: float, lo: float, hi: float) -> float:
    return lo + level / 255.0 * (hi - lo)


def waterfall_black_white(vmin: float, vmax: float, lo: float, hi: float) -> Tuple[float, float]:
    """Black and white points (display levels) of a waterfall that shows the dB range ``vmin``..``vmax``. They are
    limited to the ranges of the waterfall sliders (black 0..200, white 55..255) and at least 1 apart."""
    b = min(max(db_to_wf_level(vmin, lo, hi), 0.0), 200.0)
    w = min(max(db_to_wf_level(vmax, lo, hi), 55.0), 255.0)
    if w - b < 1.0:
        w = min(255.0, b + 1.0)
        b = min(b, w - 1.0)
    return b, w


BULK_SIGMAS = 3.0


def bulk_range(vals: np.ndarray, k: float = BULK_SIGMAS) -> Tuple[float, float]:
    """The dB range for the automatic colour scale: ``k`` robust sigmas either side of the median (from the quartiles of each
    half), kept inside the 0.5-99.9 % of the data. Seabed texture then fills the grey scale; the long tail of shadows and the
    few bright rocks no longer stretch the range so that the bulk is squeezed into 20 of 255 grey levels, as the plain 1-99 %
    did (std of the displayed values 32 -> 55 on the L300 quick-look, median at mid grey instead of 190)."""
    q = np.percentile(vals, (0.5, 25.0, 50.0, 75.0, 99.9))
    m = float(q[2])
    lo = max(m - k * (m - float(q[1])) / 0.6745, float(q[0]))
    hi = min(m + k * (float(q[3]) - m) / 0.6745, float(q[4]))
    if not hi > lo:
        lo, hi = (float(x) for x in np.percentile(vals, (1.0, 99.0)))
    return float(lo), float(hi)


def level_range(vals: np.ndarray, clip: Tuple[float, float] = (0.05, 99.95)):
    """The dB range the 16-bit levels span and the automatic colour range: ``(db_lo, db_hi, p1, p99)`` of the valid dB values."""
    lo, hi = (float(x) for x in np.percentile(vals, clip))
    p1, p99 = bulk_range(vals)
    if hi <= lo:
        hi = lo + 1e-6
    return lo, hi, p1, p99


def quantise_levels(v: np.ndarray, valid: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """dB values to uint16 levels over ``lo``..``hi`` (0 = no data, 1..65535)."""
    x = np.clip((np.where(valid, v, lo) - lo) / (hi - lo), 0.0, 1.0)
    lev = (1.0 + x * 65534.0 + 0.5).astype(np.uint16)
    lev = np.minimum(lev, 65535).astype(np.uint16)
    lev[~valid] = 0
    return lev


def levels_from_db(v: np.ndarray, valid: np.ndarray, clip: Tuple[float, float] = (0.05, 99.95)):
    """Quantise a dB image to uint16 levels. Returns ``(levels, db_lo, db_hi, p1, p99)``."""
    vals = v[valid]
    if vals.size == 0:
        return np.zeros(v.shape, np.uint16), 0.0, 1.0, 0.0, 1.0
    if vals.size > 3_000_000:
        vals = vals[:: vals.size // 3_000_000]
    lo, hi, p1, p99 = level_range(vals, clip)
    return quantise_levels(v, valid, lo, hi), lo, hi, p1, p99


# ----------------------------------------------------------------------------------------
# store: custom palettes and the last colour scale
# ----------------------------------------------------------------------------------------
def config_dir() -> str:
    return os.environ.get("SIDESCAN_CONFIG_DIR") or os.path.join(os.path.expanduser("~"), ".sidescan_toolkit")


class PaletteStore:
    """Built-in palettes plus the user's own (saved in ``palettes.json``)."""

    def __init__(self, folder: Optional[str] = None):
        self.folder = folder or config_dir()
        self.custom: Dict[str, Palette] = {}
        self.load()

    @property
    def _file(self) -> str:
        return os.path.join(self.folder, "palettes.json")

    @property
    def _scale_file(self) -> str:
        return os.path.join(self.folder, "colorscale.json")

    def load(self) -> None:
        self.custom = {}
        try:
            with open(self._file) as fh:
                for name, stops in json.load(fh).get("palettes", {}).items():
                    try:
                        self.custom[name] = Palette(name, [(float(p), tuple(int(v) for v in c)) for p, c in stops]).validate()
                    except (ValueError, TypeError):
                        continue  # skip a damaged entry, keep the others
        except (OSError, ValueError):
            pass

    def names(self) -> List[str]:
        return list(BUILTIN) + sorted(n for n in self.custom if n not in BUILTIN)

    def get(self, name: str) -> Palette:
        if name in self.custom:
            return self.custom[name]
        if name in BUILTIN:
            return Palette(name, BUILTIN[name], builtin=True)
        return Palette("Grey", BUILTIN["Grey"], builtin=True)

    def save_palette(self, pal: Palette) -> None:
        pal.validate()
        if pal.name in BUILTIN:
            raise ValueError(f"'{pal.name}' is a built-in palette; give your palette another name")
        self.custom[pal.name] = Palette(pal.name, sorted(pal.stops, key=lambda s: s[0]))
        self._write()

    def delete_palette(self, name: str) -> None:
        if name in BUILTIN:
            raise ValueError("built-in palettes cannot be deleted")
        self.custom.pop(name, None)
        self._write()

    def _write(self) -> None:
        os.makedirs(self.folder, exist_ok=True)
        data = {"palettes": {n: [[p, list(c)] for p, c in pal.stops] for n, pal in self.custom.items()}}
        tmp = self._file + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(data, fh, indent=1)
        os.replace(tmp, self._file)

    def lut(self, scale: ColorScale) -> np.ndarray:
        return self.get(scale.palette).lut(smooth=scale.smooth, invert=scale.invert)

    # view preferences (background colours, bottom-track colour)
    PREF_DEFAULTS = {"map_bg": "#1c1e22", "wf_bg": "#1c1e22", "bottom_color": "#ff2020"}

    @property
    def _prefs_file(self) -> str:
        return os.path.join(self.folder, "prefs.json")

    def get_pref(self, key: str) -> str:
        """A view preference as ``#rrggbb`` text (the default if unset or damaged)."""
        default = self.PREF_DEFAULTS[key]
        try:
            with open(self._prefs_file) as fh:
                v = str(json.load(fh).get(key, default))
        except (OSError, ValueError, AttributeError):
            return default
        ok = len(v) == 7 and v[0] == "#" and all(c in "0123456789abcdefABCDEF" for c in v[1:])
        return v.lower() if ok else default

    def set_pref(self, key: str, value: str) -> None:
        if key not in self.PREF_DEFAULTS:
            raise ValueError(f"unknown preference {key}")
        if len(value) != 7 or value[0] != "#":
            raise ValueError("a colour is written #rrggbb")
        try:
            with open(self._prefs_file) as fh:
                d = json.load(fh)
            if not isinstance(d, dict):
                d = {}
        except (OSError, ValueError):
            d = {}
        d[key] = value.lower()
        try:
            os.makedirs(self.folder, exist_ok=True)
            with open(self._prefs_file, "w") as fh:
                json.dump(d, fh, indent=1)
        except OSError:
            pass  # not being able to remember a colour is not worth an error

    def background(self) -> str:
        """The background colour shared by the map and the waterfall windows (``map_bg``; ``wf_bg`` is kept equal to it)."""
        return self.get_pref("map_bg")

    def set_background(self, value: str) -> None:
        """Set the one background colour: the map, the waterfall no-data area and the margins all use it."""
        self.set_pref("map_bg", value)
        self.set_pref("wf_bg", value)

    def get_annotation(self) -> dict:
        """The waterfall annotation / range line options saved by the user (an empty dict if none)."""
        try:
            with open(self._prefs_file) as fh:
                v = json.load(fh).get("wf_annotation", {})
            return v if isinstance(v, dict) else {}
        except (OSError, ValueError, AttributeError):
            return {}

    def set_annotation(self, d: dict) -> None:
        try:
            with open(self._prefs_file) as fh:
                allv = json.load(fh)
            if not isinstance(allv, dict):
                allv = {}
        except (OSError, ValueError):
            allv = {}
        allv["wf_annotation"] = dict(d)
        try:
            os.makedirs(self.folder, exist_ok=True)
            with open(self._prefs_file, "w") as fh:
                json.dump(allv, fh, indent=1)
        except OSError:
            pass

    # last colour scale
    def load_scale(self) -> ColorScale:
        try:
            with open(self._scale_file) as fh:
                sc = ColorScale.from_dict(json.load(fh))
            if sc.palette not in self.names():
                sc.palette = "Grey"
            return sc
        except (OSError, ValueError, TypeError):
            return ColorScale()

    def save_scale(self, scale: ColorScale) -> None:
        try:
            os.makedirs(self.folder, exist_ok=True)
            with open(self._scale_file, "w") as fh:
                json.dump(scale.to_dict(), fh, indent=1)
        except OSError:
            pass  # not being able to remember the choice is not worth an error


# ----------------------------------------------------------------------------------------
# preview picture for the dialog
# ----------------------------------------------------------------------------------------
def histogram(level_images: Sequence[Tuple[np.ndarray, float, float]], bins: int = 80, max_samples: int = 400_000):
    """dB histogram of the valid pixels of several stored images ``(levels, db_lo, db_hi)``.
    Returns ``(counts, edges)`` or ``(None, None)`` if there is no data."""
    vals = []
    for lev, lo, hi in level_images:
        if hasattr(lev, "tiles"):  # a TiledArray: the valid levels of its tiles
            v = np.concatenate([t[t > 0] for t in lev.tiles.values()]) if lev.tiles else np.zeros(0, np.uint16)
        else:
            v = lev[lev > 0]
        if v.size == 0:
            continue
        if v.size > max_samples:
            v = v[:: v.size // max_samples]
        vals.append(lo + (v.astype(np.float64) - 1.0) / 65534.0 * (hi - lo))
    if not vals:
        return None, None
    a = np.concatenate(vals)
    return np.histogram(a, bins=bins)


def render_preview(scale: ColorScale, lut: np.ndarray, vmin: float, vmax: float, counts, edges, size: Tuple[int, int] = (360, 220)):
    """A picture of the mapping: the level histogram, the range markers, the gamma curve and the palette bar."""
    from PIL import Image, ImageDraw

    w, h = size
    im = Image.new("RGB", (w, h), (246, 246, 246))
    d = ImageDraw.Draw(im)
    bar_w, pad = 26, 10
    px0, px1, py0, py1 = pad + 34, w - bar_w - pad * 2, pad, h - pad - 14
    d.rectangle([px0, py0, px1, py1], fill=(255, 255, 255), outline=(150, 150, 150))
    if counts is not None and edges is not None and counts.max() > 0:
        lo, hi = float(edges[0]), float(edges[-1])
        n = len(counts)
        for i, c in enumerate(counts):
            x0 = px0 + (px1 - px0) * i / n
            x1 = px0 + (px1 - px0) * (i + 1) / n
            hh = (py1 - py0 - 2) * float(c) / float(counts.max())
            d.rectangle([x0, min(py1 - hh, py1 - 1), max(x1 - 1, x0 + 1), py1 - 1], fill=(190, 198, 210))

        def X(v):
            return px0 + (px1 - px0) * (min(max(v, lo), hi) - lo) / max(hi - lo, 1e-9)

        for v in (vmin, vmax):
            d.line([(X(v), py0), (X(v), py1)], fill=(210, 60, 40), width=2)
        # gamma curve: output brightness against level
        pts = []
        for k in range(61):
            v = lo + (hi - lo) * k / 60.0
            if scale.linear:
                a_, b_ = 10.0 ** (vmin / 20.0), 10.0 ** (vmax / 20.0)
                t = min(max((10.0 ** (v / 20.0) - a_) / max(b_ - a_, 1e-12), 0.0), 1.0) ** (1.0 / scale.gamma)
            else:
                t = min(max((v - vmin) / max(vmax - vmin, 1e-9), 0.0), 1.0) ** (1.0 / scale.gamma)
            pts.append((X(v), py1 - 2 - (py1 - py0 - 4) * t))
        d.line(pts, fill=(20, 20, 20), width=2)
        d.text((px0, py1 + 1), f"{lo:.0f} dB", fill=(80, 80, 80))
        d.text((px1 - 44, py1 + 1), f"{hi:.0f} dB", fill=(80, 80, 80))
    else:
        d.text((px0 + 8, py0 + 8), "no data in view", fill=(120, 120, 120))
    # palette bar (high values at the top)
    bx0 = w - bar_w - pad
    for y in range(py0, py1):
        t = 1.0 - (y - py0) / max(py1 - py0 - 1, 1)
        c = tuple(int(v) for v in lut[int(round(t * 255))])
        d.line([(bx0, y), (bx0 + bar_w, y)], fill=c)
    d.rectangle([bx0, py0, bx0 + bar_w, py1], outline=(120, 120, 120))
    d.text((pad, py0), "bright", fill=(90, 90, 90))
    d.text((pad, py1 - 11), "dark", fill=(90, 90, 90))
    return im


def builtin_lut(scale: ColorScale) -> np.ndarray:
    """Colour table for a scale using only built-in palettes (no file access)."""
    stops = BUILTIN.get(scale.palette, BUILTIN["Grey"])
    return Palette(scale.palette, stops, builtin=True).lut(smooth=scale.smooth, invert=scale.invert)


# ----------------------------------------------------------------------------------------
# models behind the two dialogs (no window code, so they can be tested)
# ----------------------------------------------------------------------------------------
class ScaleModel:
    """State of the Color Scale dialog: a working copy of the scale, what the visible lines look like, a preview."""

    def __init__(self, scale: ColorScale, store: PaletteStore, lines: Sequence = ()):
        self.store = store
        self.original = ColorScale(**scale.to_dict())
        self.scale = ColorScale(**scale.to_dict())
        have = [ln for ln in lines if getattr(ln, "level", None) is not None]
        self.db_lo = min((ln.db_lo for ln in have), default=0.0)
        self.db_hi = max((ln.db_hi for ln in have), default=1.0)
        self.p1 = min((ln.db_p1 for ln in have), default=0.0)
        self.p99 = max((ln.db_p99 for ln in have), default=1.0)
        self.counts, self.edges = histogram([(ln.level, ln.db_lo, ln.db_hi) for ln in have])
        if self.scale.mode == "manual" and not (self.db_lo - 60 <= self.scale.vmin <= self.db_hi + 60):
            self.fit_to_data()

    def set_palette(self, name: str) -> None:
        if name not in self.store.names():
            raise ValueError(f"unknown palette {name}")
        self.scale.palette = name

    def set_mode(self, mode: str) -> None:
        if mode not in SCALE_MODES:
            raise ValueError(mode)
        if mode == "manual" and self.scale.mode != "manual":  # start from what is shown now
            self.scale.vmin, self.scale.vmax = self.p1, self.p99
        self.scale.mode = mode

    def set_range(self, vmin: float, vmax: float) -> None:
        if not vmax > vmin:
            raise ValueError("the maximum must be above the minimum")
        self.scale.mode = "manual"
        self.scale.vmin, self.scale.vmax = float(vmin), float(vmax)

    def fit_to_data(self) -> None:
        """Manual range = 1 % .. 99 % of the visible data."""
        self.set_range(self.p1, self.p99 if self.p99 > self.p1 else self.p1 + 1.0)

    def full_range(self) -> None:
        """Manual range = everything, darkest to brightest."""
        self.set_range(self.db_lo, self.db_hi if self.db_hi > self.db_lo else self.db_lo + 1.0)

    def set_gamma(self, g: float) -> None:
        self.scale.gamma = float(g)
        self.scale.validate()

    def shown_range(self) -> Tuple[float, float]:
        if self.scale.mode == "manual":
            return self.scale.vmin, self.scale.vmax
        return self.p1, self.p99

    def lut(self) -> np.ndarray:
        return self.store.lut(self.scale)

    def preview(self, size=(360, 220)):
        vmin, vmax = self.shown_range()
        return render_preview(self.scale, self.lut(), vmin, vmax, self.counts, self.edges, size)


class PaletteEditorModel:
    """State of the Edit Palette dialog: a name and a list of colour stops."""

    def __init__(self, store: PaletteStore, name: str):
        self.store = store
        src = store.get(name)
        self.base = src.name
        self.name = src.name if not src.builtin else f"{src.name} copy"
        self.stops: List[List] = [[float(p), tuple(int(v) for v in c)] for p, c in sorted(src.stops, key=lambda s: s[0])]

    def add_stop(self, pos: float, rgb: RGB) -> int:
        self.stops.append([float(min(max(pos, 0.0), 1.0)), tuple(int(v) for v in rgb)])
        self.stops.sort(key=lambda s: s[0])
        return next(i for i, s in enumerate(self.stops) if s[0] == min(max(pos, 0.0), 1.0))

    def remove_stop(self, i: int) -> None:
        if len(self.stops) <= 2:
            raise ValueError("a palette needs at least two colours")
        del self.stops[i]

    def set_color(self, i: int, rgb: RGB) -> None:
        self.stops[i][1] = tuple(int(v) for v in rgb)

    def set_pos(self, i: int, pos: float) -> int:
        col = self.stops[i][1]
        del self.stops[i]
        return self.add_stop(pos, col)

    def palette(self) -> Palette:
        return Palette(self.name.strip(), [(p, c) for p, c in self.stops]).validate()

    def lut(self, smooth: bool = True, invert: bool = False) -> np.ndarray:
        return Palette("x", [(p, c) for p, c in self.stops]).lut(smooth=smooth, invert=invert)

    def strip(self, size=(320, 28), smooth: bool = True):
        """A horizontal bar of the palette for the preview."""
        from PIL import Image

        lut = self.lut(smooth)
        w, h = size
        idx = np.linspace(0, 255, w).round().astype(int)
        return Image.fromarray(np.repeat(lut[idx][None, :, :], h, axis=0), "RGB")

    def save(self) -> Palette:
        pal = self.palette()
        self.store.save_palette(pal)
        return pal
