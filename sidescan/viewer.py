"""Everything the window needs that is not tkinter: processing a line into a quick-look mosaic,
the pan/zoom main view, hit testing, and a virtual waterfall renderer.

Kept free of tkinter so it can be tested headless. The window (``gui.py``) only moves the
pictures made here onto a canvas.
"""
from __future__ import annotations

import datetime as _dt
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import streamnames as SN
from .geo import latlon_to_utm, utm_to_latlon

Progress = Optional[Callable[[str], None]]

# ----------------------------------------------------------------------------------------
# settings
# ----------------------------------------------------------------------------------------


# what the user sees in the Heading source box -> the build_track code
HEADING_SOURCES = {"auto": "auto", "header": "header", "towfish compass": "header", "track": "track", "track course": "track",
                   "nmea": "nmea", "nmea course": "nmea"}
HEADING_SOURCE_LABELS = ("auto", "towfish compass", "track course", "NMEA course")
POSITION_SOURCES = {"header": "header", "ping header": "header", "ping header (default)": "header", "nmea": "nmea", "nmea position": "nmea",
                    "nmea (gga / rmc)": "nmea",
                    "file": "file", "nav file": "file", "navigation file": "file"}
POSITION_SOURCE_LABELS = ("ping header", "NMEA position", "navigation file")


@dataclass
class Settings:
    freq: str = "high"  # "high" | "low" | "most" | an explicit stream name such as "sub21"
    overview_px: Optional[float] = None  # None = automatic
    max_range_m: Optional[float] = None
    ping_eq: int = 31
    destripe: int = 61  # pings; 0 = off
    egn: int = 1500  # EGN window in pings (0 = whole line)
    gain_method: str = "egn"  # none | egn | agc | tvg | tvg+egn
    egn_range_smooth_m: float = 2.0
    egn_robust: bool = False
    agc_strength: float = 0.5  # "egn+agc": how much of the AGC is applied after the EGN (0-1)
    pitch: str = "off"  # fish pitch correction of the ping positions: off (default), auto (when the data confirm it), on
    angle_flat: float = 1.0  # near-nadir flattening, 0 = off
    angle_window: int = 600
    egn_limit_db: float = 6.0  # the window gain may differ from the whole-line gain by this much (0 = no limit)
    gain_max_db: float = 60.0
    agc_window_m: float = 20.0
    tvg_spreading: float = 20.0
    tvg_absorption: object = "auto"  # dB/km or "auto"
    bottom_method: str = "auto"  # auto | header | fixed
    bottom_min_range_m: float = 4.0
    bottom_min_step_db: float = 6.0
    bottom_onset: float = 0.10
    bottom_smooth_pings: int = 9
    bottom_offset_m: float = 0.0
    bottom_fixed_m: Optional[float] = None
    bottom_use_header: bool = True
    nav_method: str = "kalman"
    nav_window: float = 120.0
    usbl_sigma: Optional[float] = None
    nav_accel: float = 0.01
    use_nav_edits: bool = True  # apply <file>.navedit.json if present
    heading_constraint: bool = True
    position_source: str = "header"  # "header" (the fix in the ping headers) | "nmea" (GGA, else RMC, sentences in a JSF file) | "file"
    nav_file: str = ""  # position_source "file": one or more navigation logs separated by ";" (or a folder of them)
    nav_offset: float = 0.0  # seconds added to the times of the navigation file to match the sonar clock
    nav_columns: str = ""  # optional column numbers, e.g. "time=1,lat=3,lon=4" (counted from 1)
    nav_crs: str = "latlon"  # "latlon" or "utm 50N"
    heading_source: str = "auto"  # "auto" | "header" (towfish compass) | "track" (course of the filtered track) | "nmea"
    heading_mode: str = "filtered"  # "filtered" | "raw"  (compass only)
    heading_offset: object = 0.0  # degrees added to the compass, or "auto"
    heading_smooth: float = 0.0  # seconds
    offset_fwd: float = 0.0
    offset_stbd: float = 0.0
    latency: float = 0.0
    layback: float = 0.0

    use_saved_bottom: bool = True  # use the bottom track saved with Bottom track… (else the automatic pick)
    fast_preview: bool = True  # quick-look mosaic: average the range bins to the cell size before the stripe / gain steps (about 2 x faster)

    def condition_spec(self):
        from .gain import ConditionSpec

        return ConditionSpec(
            bottom_method=self.bottom_method, bottom_min_range_m=self.bottom_min_range_m, bottom_min_step_db=self.bottom_min_step_db,
            bottom_onset=self.bottom_onset, bottom_smooth_pings=self.bottom_smooth_pings, bottom_offset_m=self.bottom_offset_m,
            bottom_fixed_m=self.bottom_fixed_m, bottom_use_header=self.bottom_use_header, gain_method=self.gain_method,
            egn_window=self.egn, egn_range_smooth_m=self.egn_range_smooth_m, egn_robust=self.egn_robust, egn_limit_db=self.egn_limit_db, angle_flat=self.angle_flat, angle_window=self.angle_window, agc_strength=self.agc_strength, gain_max_db=self.gain_max_db,
            agc_window_m=self.agc_window_m, tvg_spreading=self.tvg_spreading, tvg_absorption=self.tvg_absorption,
            ping_eq=self.ping_eq, destripe=self.destripe,
        ).validate()

    def gain_text(self) -> str:
        """The gain choices in one line (shown for each processed line)."""
        m = self.gain_method
        parts = [m]
        if m in ("egn", "tvg+egn", "egn+agc"):
            parts.append(f"window {self.egn if self.egn else 'whole line'}" + (f", local limit {self.egn_limit_db:g} dB" if self.egn_limit_db else ""))
            if self.angle_flat > 0:
                parts.append(f"near-nadir flattening {self.angle_flat:g} ({self.angle_window} pings)")
        if m in ("agc", "egn+agc"):
            parts.append(f"AGC {self.agc_window_m:g} m")
        if self.ping_eq:
            parts.append(f"ping equalisation {self.ping_eq}")
        if self.destripe:
            parts.append(f"destripe {self.destripe}")
        return ", ".join(parts)

    def track_kwargs(self, zone: Optional[int] = None) -> dict:
        opts = {}
        if self.nav_method == "kalman":
            opts = dict(accel_sigma=self.nav_accel, heading_constraint=self.heading_constraint)
            if self.usbl_sigma:
                opts["usbl_sigma"] = self.usbl_sigma
        return dict(method=self.nav_method, window_s=self.nav_window, layback_m=self.layback, zone=zone,
                    heading_source=self.heading_source,
                    offset_fwd_m=self.offset_fwd, offset_stbd_m=self.offset_stbd, latency_s=self.latency,
                    nav_options=opts, heading_mode=self.heading_mode, heading_offset_deg=self.heading_offset,
                    heading_options={"smooth_s": self.heading_smooth} if self.heading_smooth else None)

    @classmethod
    def from_strings(cls, d: Dict[str, object]) -> "Settings":
        """Build from text-field values; raises ValueError naming the bad field."""

        def num(key, label, default=None, blank_ok=False):
            raw = str(d.get(key, "")).strip()
            if raw == "":
                if blank_ok:
                    return None
                if default is None:
                    raise ValueError(f"{label} is empty")
                return float(default)
            try:
                return float(raw)
            except ValueError:
                raise ValueError(f"{label} must be a number (got '{raw}')") from None

        hsrc = HEADING_SOURCES.get(str(d.get("heading_source", "auto")).strip().lower())
        if hsrc is None:
            raise ValueError("heading source must be one of: " + ", ".join(HEADING_SOURCE_LABELS))
        psrc = POSITION_SOURCES.get(str(d.get("position_source", "header")).strip().lower())
        if psrc is None:
            raise ValueError("position source must be one of: " + ", ".join(POSITION_SOURCE_LABELS))
        nav_file = str(d.get("nav_file", "") or "").strip()
        if psrc == "file" and not nav_file:
            raise ValueError("Position source 'navigation file' needs a file: choose it in Settings > Navigation (Navigation file)")
        hmode = str(d.get("heading_mode", "filtered"))
        if hmode not in ("filtered", "raw"):
            raise ValueError("heading mode must be filtered or raw")
        hoff_raw = str(d.get("heading_offset", "0")).strip().lower()
        if hoff_raw == "auto":
            hoff: object = "auto"
        else:
            try:
                hoff = float(hoff_raw) if hoff_raw else 0.0
            except ValueError:
                raise ValueError(f"Heading offset must be a number of degrees or 'auto' (got '{hoff_raw}')") from None
        method = str(d.get("nav_method", "kalman"))
        if method not in ("kalman", "window"):
            raise ValueError("navigation method must be kalman or window")
        gm = str(d.get("gain_method", "egn"))
        bm = str(d.get("bottom_method", "auto"))
        tva_raw = str(d.get("tvg_absorption", "auto")).strip().lower()
        if tva_raw in ("", "auto"):
            tva: object = "auto"
        else:
            try:
                tva = float(tva_raw)
            except ValueError:
                raise ValueError(f"TVG absorption must be a number (dB/km) or 'auto' (got '{tva_raw}')") from None
        st = cls(
            freq=str(d.get("freq", "high")),
            overview_px=num("overview_px", "Overview pixel", blank_ok=True),
            max_range_m=num("max_range", "Max range", blank_ok=True),
            destripe=int(num("destripe", "Destripe window", 61)),
            nav_method=method,
            nav_window=num("nav_window", "Window", 120),
            usbl_sigma=num("usbl_sigma", "USBL sigma", blank_ok=True),
            nav_accel=num("nav_accel", "Stiffness", 0.01),
            heading_constraint=bool(d.get("heading_constraint", True)),
            position_source=psrc, nav_file=nav_file, nav_offset=num("nav_offset", "Navigation file clock offset", 0),
            nav_columns=str(d.get("nav_columns", "") or "").strip(), nav_crs=str(d.get("nav_crs", "latlon") or "latlon").strip(),
            heading_source=hsrc, heading_mode=hmode, heading_offset=hoff, heading_smooth=num("heading_smooth", "Heading smoothing", 0),
            offset_fwd=num("offset_fwd", "Transponder forward", 0),
            offset_stbd=num("offset_stbd", "Transponder starboard", 0),
            latency=num("latency", "Latency", 0),
            layback=num("layback", "Layback", 0),
            gain_method=gm, egn=int(num("egn", "EGN window", 1500)), egn_range_smooth_m=num("egn_range_smooth", "EGN range smoothing", 2.0),
            egn_robust=bool(d.get("egn_robust", False)), egn_limit_db=num("egn_limit", "Local gain limit", 6.0), angle_flat=num("angle_flat", "Near-nadir flattening", 1.0), angle_window=int(num("angle_window", "Near-nadir window", 600)), pitch=(str(d.get("pitch", "off")).strip().lower() if str(d.get("pitch", "off")).strip().lower() in ("auto", "on", "off") else "off"), agc_strength=num("agc_strength", "AGC strength", 0.5), gain_max_db=num("gain_max_db", "Maximum gain", 60.0),
            agc_window_m=num("agc_window", "AGC window", 20.0), tvg_spreading=num("tvg_spreading", "TVG spreading", 20.0), tvg_absorption=tva,
            bottom_method=bm, bottom_min_range_m=num("bottom_min_range", "Bottom minimum range", 4.0),
            bottom_min_step_db=num("bottom_min_step", "Bottom threshold", 6.0), bottom_onset=num("bottom_onset", "Bottom onset", 0.10),
            bottom_smooth_pings=int(num("bottom_smooth", "Bottom smoothing", 9)), bottom_offset_m=num("bottom_offset", "Bottom offset", 0.0),
            bottom_fixed_m=num("bottom_fixed", "Fixed altitude", blank_ok=True), bottom_use_header=bool(d.get("bottom_use_header", True)), use_saved_bottom=bool(d.get("use_saved_bottom", True)), fast_preview=bool(d.get("fast_preview", True)),
            ping_eq=int(num("ping_eq", "Ping equalisation", 31)),
        )
        st.condition_spec()  # validates the combination
        return st


# ----------------------------------------------------------------------------------------
# one line -> quick-look mosaic
# ----------------------------------------------------------------------------------------


@dataclass
class LineData:
    path: str
    name: str
    stream: str
    freq_hz: Optional[float]
    n_pings: int
    zone: int
    north: bool
    img: np.ndarray  # uint8, 0 = no data; row 0 is the northern edge
    west: float
    north_edge: float
    pixel_m: float
    track_E: np.ndarray  # decimated track polyline (UTM)
    track_N: np.ndarray
    t_start: float
    t_end: float
    nav_text: str = ""
    info: Dict[str, object] = field(default_factory=dict)
    edits: Optional[object] = None  # navedit.NavEditSet in force (None = no manual edits)
    cache: Optional[dict] = field(default=None, repr=False)  # reduced waterfalls + unedited track, for re-rendering after an edit
    level: Optional[np.ndarray] = field(default=None, repr=False)  # uint16 levels over db_lo..db_hi (0 = no data), for the colour scale
    db_lo: float = 0.0
    db_hi: float = 1.0
    db_p1: float = 0.0  # 1 % and 99 % of the level, the automatic colour range
    db_p99: float = 1.0
    swath: Optional[Dict[str, np.ndarray]] = field(default=None, repr=False)  # decimated ping edges + heading, for the arrows

    @property
    def shape(self) -> Tuple[int, int]:
        return self.img.shape

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        """(west, south, east, north) in UTM metres."""
        h, w = self.img.shape
        return (self.west, self.north_edge - h * self.pixel_m, self.west + w * self.pixel_m, self.north_edge)


def line_properties(ln: LineData) -> List[Tuple[str, str]]:
    """(label, value) rows describing a processed line, for the details panel."""

    def utc(t):
        return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if np.isfinite(t) else "?"

    i = ln.info
    h, w = ln.img.shape
    west, south, east, north = ln.bounds
    dur = ln.t_end - ln.t_start
    rows = [
        ("File", ln.name), ("Folder", os.path.dirname(ln.path)),
        ("Stream", SN.display(ln.stream) + (f"  ({ln.freq_hz / 1000:.0f} kHz)" if ln.freq_hz else "")), ("Pings", f"{ln.n_pings}"),
        ("Start (UTC)", utc(ln.t_start)), ("End (UTC)", utc(ln.t_end)),
        ("Duration", f"{int(dur // 60)} min {int(dur % 60)} s" if dur > 0 else "-"),
        ("Length", f"{i['length_m']:.0f} m" if i.get("length_m") is not None else "-"),
        ("Mean speed", f"{i['speed_ms']:.2f} m/s  ({i['speed_ms'] * 1.94384:.1f} kn)" if i.get("speed_ms") else "-"),
        ("Mean heading", f"{i['heading_deg']:.1f} deg" if i.get("heading_deg") is not None else "-"),
        ("Altitude (median)", f"{i['altitude_m']:.1f} m" if i.get("altitude_m") is not None and np.isfinite(i["altitude_m"]) else "-"),
        ("Navigation", f"{i.get('nav_method', '?')}" + (f", {i['rejected']} of {i['fixes']} fixes rejected" if i.get("fixes") else "")),
        ("Heading vs course", (f"{i['heading_minus_course']:+.1f} deg (spread {i['heading_spread']:.1f})"
                               + (f", {i['heading_offset_applied']:+.1f} applied" if i.get("heading_offset_applied") else ""))
         if i.get("heading_minus_course") is not None else "-"),
        ("Manual nav edits", (f"{i['nav_edits']} stretch(es), largest shift {i['edit_max_shift_m']:.1f} m, heading {i.get('edit_max_heading_deg', 0.0):.1f} deg" if i.get("nav_edits") else "none")),
        ("Position 1-sigma", f"{i['sigma_m']:.1f} m" if i.get("sigma_m") is not None else "-"),
        ("Quick-look mosaic", f"{w} x {h} px at {ln.pixel_m:.2f} m"), ("Coverage", f"{i.get('coverage_pct', 0):.0f} % of the bounding box"),
        ("UTM zone", f"{ln.zone}{'N' if ln.north else 'S'}"),
        ("Easting range", f"{west:,.0f} - {east:,.0f}"), ("Northing range", f"{south:,.0f} - {north:,.0f}"),
    ]
    return rows


# ----------------------------------------------------------------------------------------
# raw (imported, not processed) files
# ----------------------------------------------------------------------------------------


@dataclass
class RawLine:
    """What a quick scan of a file's headers shows, before any processing."""

    path: str
    name: str
    fmt: str
    size_mb: float
    streams: Dict[str, dict]  # stream -> {"pings": n, "freq_hz": f or None, "max_range_m": r}
    t_start: float
    t_end: float
    lat: np.ndarray  # decimated track from the headers (degrees), unfiltered
    lon: np.ndarray
    altitude_m: Optional[float] = None
    heading_deg: Optional[float] = None
    has_position: bool = True

    @property
    def n_pings(self) -> int:
        return max((v["pings"] for v in self.streams.values()), default=0)


@dataclass
class RawTrack:
    """A raw file's track in map coordinates, for drawing."""

    name: str
    E: np.ndarray
    N: np.ndarray
    selected: bool = False

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        return float(self.E.min()), float(self.N.min()), float(self.E.max()), float(self.N.max())


def scan_raw(path: str, max_points: int = 800) -> RawLine:
    """Read a file's ping headers (no processing) and summarise them."""
    from . import detect_format
    from .trim import read_pings

    fmt = detect_format(path)
    stats: Dict[str, dict] = {}
    pos: Dict[str, list] = {}
    alts: List[float] = []
    hdgs: List[float] = []
    times: List[float] = []
    for p in read_pings(path):
        if p.side not in ("port", "stbd"):
            continue
        st = stats.setdefault(p.stream, {"pings": 0, "fsum": 0.0, "fn": 0, "max_range_m": 0.0})
        if p.side == "port":
            st["pings"] += 1
            if p.lat is not None and p.lon is not None and np.isfinite(p.lat) and np.isfinite(p.lon) and (p.lat or p.lon):
                pos.setdefault(p.stream, []).append((p.lat, p.lon))
            if p.altitude_m is not None and np.isfinite(p.altitude_m):
                alts.append(p.altitude_m)
            if p.heading_deg is not None and np.isfinite(p.heading_deg):
                hdgs.append(p.heading_deg)
            if np.isfinite(p.time):
                times.append(p.time)
        if p.frequency_hz:
            st["fsum"] += p.frequency_hz
            st["fn"] += 1
        st["max_range_m"] = max(st["max_range_m"], float(p.max_range_m))
    if not stats:
        raise ValueError("no port/starboard side scan pings found in this file")
    streams = {k: {"pings": v["pings"], "freq_hz": (v["fsum"] / v["fn"] if v["fn"] else None), "max_range_m": v["max_range_m"]}
               for k, v in stats.items()}
    best = max(pos, key=lambda k: len(pos[k])) if pos else None
    if best is not None:
        a = np.asarray(pos[best], float)
        a = a[:: max(1, len(a) // max_points)]
        lat, lon = a[:, 0], a[:, 1]
    else:
        lat = lon = np.zeros(0)
    ang = np.radians(hdgs) if hdgs else None
    return RawLine(
        path=path, name=os.path.basename(path), fmt=fmt, size_mb=os.path.getsize(path) / 1e6, streams=streams,
        t_start=float(min(times)) if times else float("nan"), t_end=float(max(times)) if times else float("nan"),
        lat=lat, lon=lon, altitude_m=float(np.median(alts)) if alts else None,
        heading_deg=float(np.degrees(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))) % 360.0) if ang is not None else None,
        has_position=best is not None,
    )


def raw_xy(raw: RawLine, zone: Optional[int] = None, north: Optional[bool] = None):
    """UTM track of a raw file: ``(E, N, zone, north)``."""
    from .geo import latlon_to_utm

    if raw.lat.size == 0:
        return np.zeros(0), np.zeros(0), zone or 0, True if north is None else north
    return latlon_to_utm(raw.lat, raw.lon, zone, north)


def raw_properties(raw: RawLine, status: str = "raw - not processed") -> List[Tuple[str, str]]:
    def utc(t: float) -> str:
        return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if np.isfinite(t) else "?"

    dur = raw.t_end - raw.t_start
    rows = [("File", raw.name), ("Folder", os.path.dirname(raw.path)), ("Status", status), ("Format", raw.fmt.upper()),
            ("Size", f"{raw.size_mb:,.0f} MB")]
    for k in sorted(raw.streams):
        v = raw.streams[k]
        rows.append((f"Stream {k}", f"{v['pings']} pings" + (f", {v['freq_hz'] / 1000:.0f} kHz" if v["freq_hz"] else "")
                     + f", range to {v['max_range_m']:.0f} m"))
    rows += [("Start (UTC)", utc(raw.t_start)), ("End (UTC)", utc(raw.t_end)),
             ("Duration", f"{int(dur // 60)} min {int(dur % 60)} s" if np.isfinite(dur) and dur > 0 else "-"),
             ("Header heading", f"{raw.heading_deg:.1f} deg (mean)" if raw.heading_deg is not None else "-"),
             ("Sonar altitude", f"{raw.altitude_m:.1f} m (median)" if raw.altitude_m is not None else "-"),
             ("Header position", f"{raw.lat[0]:.5f}, {raw.lon[0]:.5f} (first)" if raw.lat.size else "none in the file")]
    return rows


def hit_raw(raws: Sequence[RawTrack], view: View, w: int, h: int, sx: float, sy: float, *, tol_px: float = 8.0) -> Optional[int]:
    best, bi = tol_px, None
    for i, r in enumerate(raws):
        if r.E.size == 0:
            continue
        px, py = view.screen(r.E, r.N, w, h)
        dmin = float(np.min(np.hypot(px - sx, py - sy)))
        if dmin < best:
            best, bi = dmin, i
    return bi


def choose_stream(pings: Sequence, pref: str = "high") -> str:
    """Pick the side scan stream: highest/lowest frequency, most pings, or an explicit name."""
    stats: Dict[str, List[float]] = {}
    for p in pings:
        if p.side not in ("port", "stbd"):
            continue
        s = stats.setdefault(p.stream, [0, 0.0, 0])
        s[0] += 1
        if p.frequency_hz and np.isfinite(p.frequency_hz):
            s[1] += float(p.frequency_hz)
            s[2] += 1
    if not stats:
        raise ValueError("no port/starboard side scan pings found in this file")
    if pref in stats:
        return pref
    pref = {"LF": "low", "HF": "high"}.get(str(pref).split()[0].upper() if str(pref).strip() else "", pref)
    freq = {k: (v[1] / v[2] if v[2] else float("nan")) for k, v in stats.items()}
    names = sorted(stats)
    if pref == "most":
        return sorted(names, key=lambda k: (-stats[k][0], k))[0]
    if pref in ("high", "low"):
        sign = -1.0 if pref == "high" else 1.0
        if all(np.isnan(f) for f in freq.values()):  # no frequencies: fall back to name order
            return names[-1] if pref == "high" else names[0]
        return sorted(names, key=lambda k: (sign * (freq[k] if not np.isnan(freq[k]) else 1e12), k))[0]
    raise ValueError(f"unknown frequency choice {pref!r}")


QUICKLOOK_CELLS = 12e6  # covered cells the quick-look of one line may have (about 3 bytes each once stored)
QUICKLOOK_BBOX_CELLS = 1.5e9  # limit of the picture size (rows x columns) of the quick-look, empty tiles included


def auto_pixel(area_m2: float, requested: Optional[float], *, budget_px: float = 8e6, hard_max_px: float = 2.5e8,
               floor_m: float = 0.25) -> float:
    """Overview pixel size: the requested one if given, else the finest that keeps the line small."""
    px = float(requested) if requested else max(floor_m, math.sqrt(max(area_m2, 1.0) / budget_px))
    return max(px, math.sqrt(max(area_m2, 1.0) / hard_max_px))


def swath_area(E, N, gmax: float) -> float:
    """The ground the swath of a line covers (about track length x both sides + the two ends), not its bounding box: a long diagonal
    line fills only a small part of the box."""
    E, N = np.asarray(E, float), np.asarray(N, float)
    ok = np.isfinite(E) & np.isfinite(N)
    E, N = E[ok], N[ok]
    length = float(np.hypot(np.diff(E), np.diff(N)).sum()) if E.size > 1 else 0.0
    return length * 2.0 * gmax + math.pi * gmax * gmax


def quicklook_pixel(E, N, gmax: float, requested: Optional[float], *, budget_cells: float = QUICKLOOK_CELLS,
                    floor_m: float = 0.25) -> float:
    """Pixel size of the quick-look mosaic: the requested one, else the finest (down to ``floor_m``) that keeps the number of
    *covered* cells within ``budget_cells``. The quick-look is stored in tiles, so empty ground costs nothing; the bounding box
    only has to stay below the limit of the picture size."""
    bbox = (np.ptp(E) + 2 * gmax) * (np.ptp(N) + 2 * gmax)
    area = swath_area(E, N, gmax)
    px = float(requested) if requested else max(floor_m, math.sqrt(max(area, 1.0) / budget_cells))
    return max(px, math.sqrt(max(bbox, 1.0) / QUICKLOOK_BBOX_CELLS))


def _preview_bin_m(pings, stream, st: Settings, zone: Optional[int]) -> Optional[float]:
    """The across-track step the quick-look mosaic is built at (its pixel / 1.5), worked out from the ping positions before the
    gain steps, so that they can run on the averaged bins. None when it cannot be told (then the full resolution is used)."""
    try:
        P = [p for p in pings if p.stream == stream]
        lat = np.array([getattr(p, "lat", np.nan) for p in P], float)
        lon = np.array([getattr(p, "lon", np.nan) for p in P], float)
        rng = float(max((p.max_range_m for p in P), default=0.0))
        ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) > 1e-6)
        if ok.sum() < 2 or rng <= 0:
            return None
        E, N, _, _ = latlon_to_utm(lat[ok], lon[ok], zone)
        gmax = min(rng, float(st.max_range_m)) if st.max_range_m else rng
        return float(quicklook_pixel(E, N, gmax, st.overview_px)) / 1.5
    except (AttributeError, ValueError, TypeError):
        return None


def _prepare_waterfalls(pings, stream, st: Settings, ground: bool = True, egn: bool = True, path: Optional[str] = None,
                        mask_water: bool = False, out: Optional[dict] = None, bin_m: Optional[float] = None):
    """The conditioned port / starboard waterfalls of a line. ``pings`` is a list of pings, or a :class:`~sidescan.streaming.PingSource`
    (the file read in two passes). With a source and ``ground`` the line is also conditioned in blocks of pings, so the slant-range
    data never exists whole in memory; the result is the same either way."""
    from dataclasses import replace as _replace

    from . import bottom as _bottom
    from .gain import condition, condition_streamed
    from .processing import build_waterfalls, plan_waterfalls
    from .streaming import PingSource

    plan = None
    if isinstance(pings, PingSource):  # read in passes: the samples never exist as a list of pings
        src, pings = pings, pings.heads
        plan = plan_waterfalls(pings, stream=stream, max_range_m=st.max_range_m)
        if not ground:
            from .processing import build_waterfalls_stream

            plan = None
            port, stbd = build_waterfalls_stream(pings, lambda: src.read_stream(stream), stream=stream, max_range_m=st.max_range_m)
    else:
        port, stbd = build_waterfalls(pings, stream=stream, max_range_m=st.max_range_m)
    fz = [p.frequency_hz for p in pings if p.stream == stream and p.frequency_hz]
    spec = st.condition_spec()
    if path and st.use_saved_bottom:
        pn = plan.ping_number if plan is not None else port.ping_number
        bt = _bottom.load_for(path, stream, pn)
        if bt is not None:
            spec = _replace(spec, bottom_track=bt)
        nd = _bottom.load_nadir(path)
        if nd is not None:
            spec = nd.apply_to(spec)
    alt_p = alt_s = None
    if plan is not None:  # ground range, conditioned block by block
        port, stbd, alt_cond = condition_streamed(plan, lambda: src.read_stream(stream), spec, freq_hz=float(np.mean(fz)) if fz else None,
                                                  gain=egn, bin_m=bin_m)
    else:
        if mask_water and not ground:
            from .gain import bottom_altitudes

            try:  # picked on the unprocessed data, like the ground-range conversion does
                alt_p, alt_s = bottom_altitudes(port, stbd, spec)
            except ValueError:
                alt_p = alt_s = None
        port, stbd, alt_cond = condition(port, stbd, spec, freq_hz=float(np.mean(fz)) if fz else None, ground=ground, gain=egn, bin_m=bin_m)
    if alt_p is not None:  # slant range as recorded: the water column is no data (shown in the background colour)
        for wf, alt in ((port, alt_p), (stbd, alt_s)):
            wf.data[wf.range_m[None, :] < np.asarray(alt, float)[:, None]] = np.nan
    if out is not None:
        out["bottom_port"], out["bottom_stbd"] = alt_p, alt_s
        out["altitude"] = alt_cond
    return port, stbd


def _decimate_range(wf, pixel_m: float, oversample: float = 1.5):
    """Average range bins so the step is about pixel/oversample (enough for a quick-look mosaic)."""
    from dataclasses import replace

    step = float(wf.range_step)
    k = int(max(1, math.floor(pixel_m / oversample / step))) if step > 0 else 1
    if k <= 1:
        return wf
    nb = (wf.n_bins // k) * k
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            d = np.nanmean(wf.data[:, :nb].reshape(wf.n_pings, nb // k, k), axis=2).astype(np.float32)
    r = wf.range_m[:nb].reshape(nb // k, k).mean(axis=1)
    return replace(wf, data=d, range_m=r)


def _swath_marks(track, cache) -> Optional[Dict[str, np.ndarray]]:
    """Outer swath edge of both sides and the heading, decimated to about 1500 pings, for the map's heading arrows."""
    from . import navqc

    try:
        gmax = float(max(cache["port"].range_m[-1], cache["stbd"].range_m[-1]))
        if cache.get("max_range"):
            gmax = min(gmax, float(cache["max_range"]))
    except (KeyError, TypeError, IndexError, AttributeError):
        return None
    keep = max(1, track.E.size // 1500)
    sl = slice(None, None, keep)
    E, N, h = (np.asarray(a, float)[sl] for a in (track.E, track.N, track.heading_deg))
    (pe, pn), (se, sn) = navqc.swath_edges(E, N, h, gmax)
    return {"E": E, "N": N, "heading": h, "port_E": pe, "port_N": pn, "stbd_E": se, "stbd_N": sn}


def _line_from_mosaic(path, name, stream, freq, n_pings, track, mos, px, t0, t1, nav_text, info, edits, cache) -> "LineData":
    from .palettes import map_levels

    lev, lo, hi, p1, p99 = mos.to_levels()
    if hasattr(lev, "map_tiles"):  # tiled quick-look
        img = lev.map_tiles(lambda t: map_levels(t, lo, hi, p1, p99), np.uint8)
    else:
        img = map_levels(lev, lo, hi, p1, p99)
    keep = max(1, track.E.size // 600)
    sw = _swath_marks(track, cache)
    return LineData(
        path=path, name=name, stream=stream, freq_hz=freq, n_pings=n_pings, zone=track.zone, north=track.north,
        img=img, west=mos.west, north_edge=mos.north_edge, pixel_m=px,
        track_E=np.asarray(track.E[::keep], float), track_N=np.asarray(track.N[::keep], float),
        t_start=t0, t_end=t1, nav_text=nav_text, info=info, edits=edits, cache=cache,
        level=lev, db_lo=lo, db_hi=hi, db_p1=p1, db_p99=p99, swath=sw,
    )


_KEEP = object()


def with_nmea_position(wf, path: str, lag_s: float = 0.0):
    """A copy of a waterfall whose ping positions are the NMEA fixes (GGA, else RMC) of a JSF file, each held until the next one."""
    from dataclasses import replace as _replace

    from . import jsf as _jsf

    if not str(path).lower().endswith(".jsf"):
        raise ValueError("Position source 'NMEA position' needs a JSF file (XTF files carry no NMEA sentences here)")
    t, lat, lon = _jsf.read_nmea_position(path)
    if t.size == 0:
        raise ValueError("no GGA/RMC position found in the NMEA messages of this file; choose Position source 'ping header'")
    i = np.clip(np.searchsorted(t, np.asarray(wf.time, float) + lag_s, side="right") - 1, 0, t.size - 1)
    return _replace(wf, lat=lat[i], lon=lon[i])


def with_position_source(wf, path: str, source: str, *, nav_file: str = "", nav_offset: float = 0.0, nav_columns: str = "",
                         nav_crs: str = "latlon"):
    """``(waterfall, message)``: the waterfall with the ping positions of the chosen source. ``header`` leaves it as it is; ``nmea``
    uses the GGA/RMC sentences of a JSF file; ``file`` uses an external navigation log (see :mod:`sidescan.navfile`)."""
    from dataclasses import replace as _replace

    if source == "header":
        return wf, "positions from the ping headers"
    if source == "nmea":
        return with_nmea_position(wf, path), "positions from the NMEA sentences"
    if source == "file":
        from . import navfile as NF

        files = NF.split_paths(nav_file)
        if not files:
            raise ValueError("Position source 'navigation file' needs a file")
        log = NF.read_nav_logs(files, columns=nav_columns, crs=nav_crs)
        lat, lon, msg = NF.positions_for_pings(log, np.asarray(wf.time, float), nav_offset)
        return _replace(wf, lat=lat, lon=lon), "positions from the navigation file: " + msg
    raise ValueError(f"unknown position source {source}")


def _navqc_warning(track) -> str:
    from . import navqc

    return navqc.compass_warning(track)


def _apply_smooth(track, smooth):
    from . import navqc

    return navqc.apply_to_track(track, smooth)


def track_from_cache(c: dict, smooth) -> object:
    """The unedited track of a processed line for a given navigation smoothing: smoothing first, then the pitch shift."""
    from .mosaic import apply_pitch

    tr = _apply_smooth(c["track0"], smooth)
    ps = c.get("pitch_shift")
    return apply_pitch(tr, *ps) if ps is not None else tr


def rebuild_line(ln: "LineData", edits, progress: Progress = None, smooth=_KEEP) -> "LineData":
    """Re-render a processed line with a new set of manual nav edits and/or new heading/track smoothing
    (:class:`sidescan.navqc.SmoothParams` or None; from its cache, no file reading)."""
    from . import navedit
    from .mosaic import build_mosaic_tiled

    if ln.cache is None:
        raise ValueError("this line has no cached data; reprocess it first")
    c = ln.cache
    if smooth is not _KEEP:
        if "track0" not in c:
            raise ValueError("this line was processed with an older version; reprocess it first")
        c = dict(c)
        c["smooth"] = smooth
        c["base"] = track_from_cache(c, smooth)
    base = c["base"]
    track = navedit.apply_to_track(base, edits) if edits is not None and not edits.is_empty else base
    mos = build_mosaic_tiled(c["port"], c["stbd"], track, pixel_m=ln.pixel_m, max_range_m=c["max_range"])
    info = dict(ln.info)
    info["smooth"] = c["smooth"].describe() if c.get("smooth") is not None else ""
    info["nav_edits"] = sum(1 for e in edits.edits if e.vertices) if edits is not None else 0
    info["edit_max_shift_m"] = max((e.max_shift() for e in edits.edits), default=0.0) if edits is not None else 0.0
    info["edit_max_heading_deg"] = max((e.max_heading() for e in edits.edits), default=0.0) if edits is not None else 0.0
    return _line_from_mosaic(ln.path, ln.name, ln.stream, ln.freq_hz, ln.n_pings, track, mos, ln.pixel_m, ln.t_start, ln.t_end,
                             ln.nav_text, info, edits, c)


def process_line(path: str, st: Settings, progress: Progress = None, zone: Optional[int] = None) -> LineData:
    """Read a file and build its quick-look mosaic (nav filter included). A line processed before with the same file,
    settings, bottom track and nav edits comes from the disk cache (:mod:`sidescan.cache`)."""
    from . import cache as _cache

    c = _cache.default()
    if c is None:
        return _process_line(path, st, progress, zone)
    key = _cache.make_key("line", path, st, zone, waterfall=False)
    ln = c.get_object(key)
    if ln is not None and isinstance(ln, LineData):
        (progress or (lambda s: None))(f"{os.path.basename(path)}: opened from the cache")
        ln.path = path  # the same data may be reached by another path (moved folder)
        return ln
    ln = _process_line(path, st, progress, zone)
    c.put_object(key, ln)
    return ln


def _process_line(path: str, st: Settings, progress: Progress = None, zone: Optional[int] = None) -> LineData:
    """Read a file and build its quick-look mosaic (nav filter included)."""
    from .streaming import open_source
    from .mosaic import build_mosaic_tiled, build_track

    say = progress or (lambda s: None)
    name = os.path.basename(path)
    say(f"{name}: reading…")
    src = open_source(path)
    stream = choose_stream(src.heads, st.freq)
    fz = [p.frequency_hz for p in src.heads if p.stream == stream and p.frequency_hz]
    freq = float(np.mean(fz)) if fz else None
    say(f"{name}: stream {stream}, building waterfall…")
    prep = {}
    port, stbd = _prepare_waterfalls(src, stream, st, path=path, out=prep, bin_m=_preview_bin_m(src.heads, stream, st, zone) if st.fast_preview else None)
    del src
    say(f"{name}: navigation filter…")
    kw = st.track_kwargs(zone)
    if st.position_source != "header":
        port, msg = with_position_source(port, path, st.position_source, nav_file=st.nav_file, nav_offset=st.nav_offset,
                                         nav_columns=st.nav_columns, nav_crs=st.nav_crs)
        say(f"{name}: {msg}")
    if st.heading_source == "nmea":
        from . import jsf as _jsf

        if not path.lower().endswith(".jsf"):
            raise ValueError("Heading source 'NMEA course' needs a JSF file (XTF files carry no NMEA course here)")
        kw["external_heading"] = _jsf.read_nmea_course(path)
        if kw["external_heading"][0].size == 0:
            raise ValueError("no RMC/VTG course found in the NMEA messages of this file; choose another heading source")
    track0 = build_track(port, **kw)
    warn = _navqc_warning(track0)
    if warn:
        say(f"{name}: {warn}")
    smooth = None
    if st.use_nav_edits:
        from . import navqc

        try:
            smooth = navqc.load_for(path)
        except ValueError as e:
            say(f"{name}: navigation smoothing ignored ({e})")
    base = _apply_smooth(track0, smooth)
    pitch_msg = ""
    pitch_shift = None
    if st.pitch != "off" and getattr(port, "pitch", None) is not None and prep.get("altitude") is not None:
        from .mosaic import apply_pitch, pitch_check, pitch_decision

        along = np.r_[0.0, np.cumsum(np.hypot(np.diff(base.E), np.diff(base.N)))]
        chk = pitch_check(port, stbd, along, prep["altitude"], port.pitch) if st.pitch == "auto" else {}
        use, pitch_msg = pitch_decision(st.pitch, chk, port.pitch)
        say(f"{name}: {pitch_msg}")
        if use:
            pitch_shift = (np.asarray(port.pitch, float), np.asarray(prep["altitude"], float))
            base = apply_pitch(base, *pitch_shift)
    edits = None
    if st.use_nav_edits:
        from . import navedit

        try:
            edits = navedit.load_for(path)
            track = navedit.apply_to_track(base, edits) if edits is not None else base
        except ValueError as e:  # wrong zone / unreadable file: carry on without the edits
            say(f"{name}: manual nav edits ignored ({e})")
            edits, track = None, base
    else:
        track = base
    gmax = float(max(port.range_m[-1], stbd.range_m[-1]))
    px = quicklook_pixel(track.E, track.N, gmax, st.overview_px)
    say(f"{name}: mosaic at {px:.2f} m…")
    mos = build_mosaic_tiled(port, stbd, track, pixel_m=px, max_range_m=st.max_range_m)
    nav_text = ""
    if track.nav is not None:
        nav_text = track.nav.summary()
        if track.nav.noise is not None:
            nav_text = track.nav.noise.describe() + "; " + nav_text
    cover = float(mos.valid_cells() / max(1, mos.H * mos.W) * 100)
    seg = np.hypot(np.diff(track.E), np.diff(track.N))
    length = float(np.nansum(seg))
    dur = float(port.time[-1] - port.time[0]) if port.n_pings > 1 else 0.0
    nav = track.nav
    info = {
        "coverage_pct": cover, "length_m": length, "speed_ms": length / dur if dur > 0 else None,
        "heading_deg": float(np.degrees(np.arctan2(np.nanmean(np.sin(np.radians(track.heading_deg))),
                                                   np.nanmean(np.cos(np.radians(track.heading_deg))))) % 360.0),
        "altitude_m": float(np.nanmedian(port.altitude)) if port.altitude is not None else None,
        "sigma_m": float(np.nanmedian(track.sigma_m)) if track.sigma_m is not None else None,
        "fixes": int(nav.fix_t.size) if nav is not None else None,
        "rejected": int(nav.n_rejected) if nav is not None else None,
        "nav_method": track.method, "heading_source": track.heading_source,
        "heading_offset_applied": float(track.heading_offset_deg), "pitch": pitch_msg,
        "smooth": smooth.describe() if smooth is not None else "",
        "compass_warning": warn, "gain": st.gain_text(), "settings": asdict(st),
        "heading_minus_course": float(track.heading_sol.offset_deg) if track.heading_sol is not None else None,
        "heading_spread": float(track.heading_sol.offset_spread_deg) if track.heading_sol is not None else None,
        "nav_edits": sum(1 for e in edits.edits if e.vertices) if edits is not None else 0,
        "edit_max_shift_m": max((e.max_shift() for e in edits.edits), default=0.0) if edits is not None else 0.0,
        "edit_max_heading_deg": max((e.max_heading() for e in edits.edits), default=0.0) if edits is not None else 0.0,
    }
    say(f"{name}: done ({mos.W} x {mos.H} px at {px:.2f} m, {cover:.0f} % covered)")
    cache = {"port": _decimate_range(port, px), "stbd": _decimate_range(stbd, px), "base": base, "max_range": st.max_range_m,
             "track0": track0, "smooth": smooth, "pitch_shift": pitch_shift}
    return _line_from_mosaic(path, name, stream, freq, port.n_pings, track, mos, px, float(port.time[0]), float(port.time[-1]),
                             nav_text, info, edits, cache)


# ----------------------------------------------------------------------------------------
# main view (pan / zoom / hit test / render)
# ----------------------------------------------------------------------------------------


@dataclass
class View:
    cx: float = 0.0  # world coordinates of the viewport centre (UTM m)
    cy: float = 0.0
    scale: float = 1.0  # metres per screen pixel
    smooth: bool = True  # zoomed in beyond one mosaic pixel per screen pixel: interpolate (False: hard squares)

    def world(self, sx: float, sy: float, w: int, h: int) -> Tuple[float, float]:
        return self.cx + (sx - w / 2.0) * self.scale, self.cy - (sy - h / 2.0) * self.scale

    def screen(self, x, y, w: int, h: int):
        return (np.asarray(x) - self.cx) / self.scale + w / 2.0, (self.cy - np.asarray(y)) / self.scale + h / 2.0

    def pan(self, dx_px: float, dy_px: float) -> None:
        self.cx -= dx_px * self.scale
        self.cy += dy_px * self.scale

    def zoom_at(self, sx: float, sy: float, factor: float, w: int, h: int, *, min_scale: float = 0.02, max_scale: float = 5000.0) -> None:
        """Zoom by ``factor`` (>1 = zoom in) keeping the world point under the cursor fixed."""
        wx, wy = self.world(sx, sy, w, h)
        self.scale = float(np.clip(self.scale / factor, min_scale, max_scale))
        self.cx = wx - (sx - w / 2.0) * self.scale
        self.cy = wy + (sy - h / 2.0) * self.scale

    def fit(self, lines: Sequence[LineData], w: int, h: int, margin: float = 0.06, raw: Sequence["RawTrack"] = ()) -> None:
        """Show every processed line (and raw track) in the window."""
        boxes = [ln.bounds for ln in lines] + [r.bounds for r in raw if r.E.size]
        if not boxes:
            return
        b = np.array(boxes)
        self.fit_extent(b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max(), w, h, margin)

    def fit_extent(self, x0: float, y0: float, x1: float, y1: float, w: int, h: int, margin: float = 0.06) -> None:
        self.cx, self.cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        self.scale = max((x1 - x0) / max(w * (1 - margin), 1), (y1 - y0) / max(h * (1 - margin), 1), 0.02)


def _block_reduce(a: np.ndarray, k: int) -> np.ndarray:
    h, w = a.shape
    h2, w2 = (h // k) * k, (w // k) * k
    return a[:h2, :w2].reshape(h2 // k, k, w2 // k, k).mean(axis=(1, 3), dtype=np.float32)


def _reduce_strips(get, nrows: int, r0: int, k: int, strip_px: int = 4096):
    """Block means (k x k) of the crop that ``get(row_a, row_b)`` returns for absolute rows, as ``(a, valid)`` float32: ``a`` is the mean
    of the values (0 where there is no data), ``valid`` the share of valid cells. Done in strips of whole blocks, so that no
    float copy of the whole crop is made."""
    n_blocks = nrows // k
    step = max(1, strip_px // k)
    a_parts, v_parts = [], []
    for b0 in range(0, n_blocks, step):
        b1 = min(n_blocks, b0 + step)
        t = np.asarray(get(r0 + b0 * k, r0 + b1 * k))
        h2, w2 = (t.shape[0] // k) * k, (t.shape[1] // k) * k
        blk = t[:h2, :w2].reshape(h2 // k, k, w2 // k, k)
        a_parts.append(blk.sum(axis=(1, 3), dtype=np.float32) / np.float32(k * k))
        v_parts.append((blk > 0).sum(axis=(1, 3), dtype=np.float32) / np.float32(k * k))
    if not a_parts:
        return np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32)
    return np.concatenate(a_parts), np.concatenate(v_parts)


def _nice_length(m: float) -> float:
    e = 10 ** math.floor(math.log10(max(m, 1e-9)))
    for f in (1, 2, 5, 10):
        if f * e >= m:
            return f * e
    return 10 * e


_TRACK_COLORS = [(0, 200, 255), (255, 160, 0), (120, 255, 120), (255, 100, 200), (200, 160, 255)]


OVERLAP_MODES = ("cover", "shine", "average")
OVERLAP_LABELS = {"cover": "Cover-up", "shine": "Shine-through", "average": "Average"}


def _render_layer(ln: "LineData", view: View, w: int, h: int, mapper=None):
    """One line's mosaic resampled to the screen. Returns ``(slice_y, slice_x, gray, valid)`` for the part of the
    screen it covers, or None if it is off screen."""
    from PIL import Image

    sc = view.scale
    x0, x1 = view.cx - w / 2.0 * sc, view.cx + w / 2.0 * sc
    y0, y1 = view.cy - h / 2.0 * sc, view.cy + h / 2.0 * sc
    p = ln.pixel_m
    H, W = ln.img.shape
    c0 = max(0, int(math.floor((x0 - ln.west) / p)))
    c1 = min(W, int(math.ceil((x1 - ln.west) / p)))
    r0 = max(0, int(math.floor((ln.north_edge - y1) / p)))
    r1 = min(H, int(math.ceil((ln.north_edge - y0) / p)))
    if c1 <= c0 or r1 <= r0:
        return None
    src = ln.img if mapper is None else ln.level
    get = (lambda ra, rb: src[ra:rb, c0:c1]) if mapper is None else (lambda ra, rb: mapper(src[ra:rb, c0:c1]))
    k = int(sc / p)
    if k >= 2:  # zoomed far out: average blocks first, a strip of rows at a time (the crop of a long line is large)
        a, valid = _reduce_strips(get, r1 - r0, r0, k)
        if a.size == 0:
            return None
    else:
        crop = get(r0, r1)
        valid = (crop > 0).astype(np.float32)
        a = crop.astype(np.float32) * valid
    px_w = (ln.west + c0 * p - view.cx) / sc + w / 2.0
    px_e = (ln.west + c1 * p - view.cx) / sc + w / 2.0
    py_n = (view.cy - (ln.north_edge - r0 * p)) / sc + h / 2.0
    py_s = (view.cy - (ln.north_edge - r1 * p)) / sc + h / 2.0
    ix0, ix1, iy0, iy1 = int(round(px_w)), int(round(px_e)), int(round(py_n)), int(round(py_s))
    dw, dh = ix1 - ix0, iy1 - iy0
    if dw <= 0 or dh <= 0:
        return None
    method = Image.BILINEAR if (sc >= p or view.smooth) else Image.NEAREST
    ar = np.asarray(Image.fromarray(a, "F").resize((dw, dh), method))
    vr = np.asarray(Image.fromarray(valid, "F").resize((dw, dh), method))
    out = ar / np.maximum(vr, 1e-6)
    m = vr > 0.5
    cx0, cx1 = max(ix0, 0), min(ix1, w)
    cy0, cy1 = max(iy0, 0), min(iy1, h)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    sub = (slice(cy0 - iy0, cy1 - iy0), slice(cx0 - ix0, cx1 - ix0))
    return slice(cy0, cy1), slice(cx0, cx1), out[sub], m[sub]


SWIPE_SIDES = {"v": ("x", True), "r": ("x", True), "l": ("x", False),
               "h": ("y", True), "b": ("y", True), "t": ("y", False)}


def swipe_axis(orient: str) -> Tuple[str, bool]:
    """``(axis, hide_beyond)`` for a swipe orientation: ``"x"``/``"y"`` is the axis the divider moves along, and
    ``hide_beyond`` says the selected line is hidden at coordinates >= the divider (else those below it).

    ``"l"``, ``"r"``, ``"t"``, ``"b"`` name the edge the swipe starts from (the strip between that edge and the divider
    shows the lines beneath); ``"v"`` (= right) and ``"h"`` (= bottom) are the older names.
    """
    try:
        return SWIPE_SIDES[orient]
    except KeyError:
        raise ValueError(f"swipe side must be one of {sorted(SWIPE_SIDES)}") from None


def draw_swath_marks(d, ln: "LineData", view: "View", w: int, h: int, *, spacing_px: float = 34.0, size_px: float = 7.0) -> None:
    """Swath outline of a line (blue) with a small triangle along it every ``spacing_px``: red on the port edge, green on the
    starboard edge, each pointing the way the fish's heading says it is facing. A kink in the edge or a triangle that
    does not point along the line shows a heading error."""
    sw = ln.swath
    if not sw:
        return
    for side, col in (("port", (230, 40, 40)), ("stbd", (30, 160, 50))):
        x, y = view.screen(sw[side + "_E"], sw[side + "_N"], w, h)
        pts = np.c_[x, y]
        if len(pts) < 2 or not np.isfinite(pts).all():
            continue
        if (pts[:, 0].max() < 0 or pts[:, 0].min() > w or pts[:, 1].max() < 0 or pts[:, 1].min() > h):
            continue
        d.line([tuple(p) for p in pts.tolist()], fill=(40, 90, 230), width=1)
        seg = np.hypot(np.diff(x), np.diff(y))
        acc = np.r_[0.0, np.cumsum(seg)]
        marks = np.unique(np.clip(np.searchsorted(acc, np.arange(0.0, acc[-1] + 1e-9, spacing_px)), 0, len(x) - 1))
        for i in marks:
            px_, py_ = float(x[i]), float(y[i])
            if not (-10 <= px_ <= w + 10 and -10 <= py_ <= h + 10):
                continue
            a = np.radians(float(sw["heading"][i]))
            fx, fy = np.sin(a), -np.cos(a)       # heading on the screen (north is up)
            nx, ny = -fy, fx
            tip = (px_ + size_px * fx, py_ + size_px * fy)
            b1 = (px_ - 0.6 * size_px * fx + 0.55 * size_px * nx, py_ - 0.6 * size_px * fy + 0.55 * size_px * ny)
            b2 = (px_ - 0.6 * size_px * fx - 0.55 * size_px * nx, py_ - 0.6 * size_px * fy - 0.55 * size_px * ny)
            d.polygon([tip, b1, b2], fill=col)


def render_overview(lines: Sequence[LineData], view: View, w: int, h: int, *, selected: Optional[int] = None,
                    tracks: bool = True, labels: bool = True, grid: bool = False, swath: bool = False,
                    mode: str = "cover", opacity: float = 0.5, raise_selected: bool = True,
                    swipe: Optional[Tuple[str, float]] = None, raw_tracks: Sequence["RawTrack"] = (),
                    scale=None, lut: Optional[np.ndarray] = None, bg: Tuple[int, int, int] = (28, 30, 34)):
    """Composite all line mosaics for the current view. Returns a PIL RGB image ``w x h``.

    Where lines overlap, ``mode`` decides what is seen (the *top* line is the selected one if ``raise_selected``,
    otherwise the last one):

    * ``"cover"`` - the top line hides what is below it (100 % opaque).
    * ``"shine"`` - lines are stacked with transparency ``opacity`` each (1 = opaque, 0.5 = half), so the features of
      every line show through.
    * ``"average"`` - the top line is cross-faded with the mean of the lines below it: ``opacity`` is the weight of
      the top line (0.5 with two lines = their plain average).

    ``swipe = (side, position_px)`` hides the *selected* line between a window edge and a movable divider, so the lines
    below it can be seen and compared across the divider. ``side`` is the edge the swipe comes from: ``"l"``, ``"r"``,
    ``"t"`` or ``"b"`` (``"v"`` = right and ``"h"`` = bottom are kept for older callers); drag the divider towards the
    centre to uncover more.

    ``scale`` (a :class:`sidescan.palettes.ColorScale`) sets the colour range and gamma, and ``lut`` is the 256 x 3 colour
    table to paint with; without them the picture is the default grey, each line scaled on its own.
    """
    from PIL import Image, ImageDraw

    if mode not in OVERLAP_MODES:
        raise ValueError(f"mode must be one of {OVERLAP_MODES}")
    op = float(np.clip(opacity, 0.0, 1.0))
    sc = view.scale
    x0, x1 = view.cx - w / 2.0 * sc, view.cx + w / 2.0 * sc
    y0, y1 = view.cy - h / 2.0 * sc, view.cy + h / 2.0 * sc
    order = list(range(len(lines)))
    top = None
    if order:
        top = selected if (raise_selected and selected is not None) else order[-1]
        order.remove(top)
        order.append(top)
    gray = np.zeros((h, w), np.float32)
    filled = np.zeros((h, w), bool)
    below = np.zeros((h, w), np.float32)  # "average" mode: sum and count of the lines under the top one
    nbelow = np.zeros((h, w), np.float32)
    if scale is not None:
        from .palettes import builtin_lut, map_levels

        if lut is None:
            lut = builtin_lut(scale)
        have = [ln for ln in lines if ln.level is not None]
        common = (min(ln.db_p1 for ln in have), max(ln.db_p99 for ln in have)) if have else (0.0, 1.0)
    for i in order:
        mapper = None
        ln_i = lines[i]
        if scale is not None and ln_i.level is not None:
            vmin, vmax = ((scale.vmin, scale.vmax) if scale.mode == "manual" else common if scale.mode == "auto_all"
                          else (ln_i.db_p1, ln_i.db_p99))
            mapper = (lambda lev, ln=ln_i, a=vmin, b=vmax: map_levels(lev, ln.db_lo, ln.db_hi, a, b, scale.gamma, scale.linear))
        lay = _render_layer(ln_i, view, w, h, mapper)
        if lay is None:
            continue
        ys, xs, out, mm = lay
        if swipe is not None and i == selected:
            mm = mm.copy()
            ax, beyond = swipe_axis(swipe[0])
            if ax == "x":
                c = np.arange(xs.start, xs.stop)
                mm[:, (c >= swipe[1]) if beyond else (c < swipe[1])] = False
            else:
                c = np.arange(ys.start, ys.stop)
                mm[(c >= swipe[1]) if beyond else (c < swipe[1]), :] = False
        if not mm.any():
            continue
        reg = gray[ys, xs]
        fil = filled[ys, xs]
        if mode == "cover":
            reg[mm] = out[mm]
        elif mode == "shine":
            both = mm & fil
            reg[both] = op * out[both] + (1.0 - op) * reg[both]
            new = mm & ~fil
            reg[new] = out[new]
        else:  # average
            if i != top:
                below[ys, xs][mm] += out[mm]
                nbelow[ys, xs][mm] += 1.0
            else:
                nb = nbelow[ys, xs]
                mean = below[ys, xs] / np.maximum(nb, 1.0)
                blend = np.where(nb > 0, op * out + (1.0 - op) * mean, out)
                reg[mm] = blend[mm]
        filled[ys, xs] |= mm
    if mode == "average":  # pixels covered only by lines below the top one (or where the top line is hidden)
        gray = np.where(nbelow > 0, np.where(gray > 0, gray, below / np.maximum(nbelow, 1.0)), gray)
        filled |= nbelow > 0
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    rgb = np.empty((h, w, 3), np.uint8)
    rgb[:] = tuple(int(v) for v in bg)
    if lut is not None:
        rgb[filled] = lut[g8[filled]]
    else:
        rgb[filled] = g8[filled][:, None]
    im = Image.fromarray(rgb, "RGB")
    if grid:
        step = _nice_length(170 * sc)
        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(layer)
        gx = math.floor(x0 / step) * step
        while gx <= x1:
            sx = (gx - view.cx) / sc + w / 2.0
            gd.line([(sx, 0), (sx, h)], fill=(90, 220, 130, 110))
            gd.text((sx + 3, 3), f"{gx:,.0f}", fill=(170, 235, 190, 230))
            gx += step
        gy = math.floor(y0 / step) * step
        while gy <= y1:
            sy = (view.cy - gy) / sc + h / 2.0
            gd.line([(0, sy), (w, sy)], fill=(90, 220, 130, 110))
            gd.text((3, sy + 2), f"{gy:,.0f}", fill=(170, 235, 190, 230))
            gy += step
        im = Image.alpha_composite(im.convert("RGBA"), layer).convert("RGB")
    d = ImageDraw.Draw(im)
    if tracks:
        for i, ln in enumerate(lines):
            sx, sy = view.screen(ln.track_E, ln.track_N, w, h)
            pts = list(zip(sx.tolist(), sy.tolist()))
            if len(pts) < 2:
                continue
            if i == selected:
                d.line(pts, fill=(255, 235, 0), width=3)
            else:
                d.line(pts, fill=_TRACK_COLORS[i % len(_TRACK_COLORS)], width=1)
        if labels:
            for i, ln in enumerate(lines):
                sx, sy = view.screen(ln.track_E, ln.track_N, w, h)
                j = len(sx) // 2
                if 0 <= sx[j] < w and 0 <= sy[j] < h:
                    col = (255, 235, 0) if i == selected else (230, 230, 230)
                    d.text((float(sx[j]) + 6, float(sy[j]) + 4), ln.name, fill=(0, 0, 0))
                    d.text((float(sx[j]) + 5, float(sy[j]) + 3), ln.name, fill=col)
    if swath:
        for ln in lines:
            draw_swath_marks(d, ln, view, w, h)
    for r in raw_tracks:  # files that are only imported (no mosaic yet): their header track
        if r.E.size < 2:
            continue
        sx, sy = view.screen(r.E, r.N, w, h)
        pts = list(zip(sx.tolist(), sy.tolist()))
        d.line(pts, fill=(255, 235, 0) if r.selected else (150, 160, 175), width=3 if r.selected else 1)
        if labels:
            j = len(pts) // 2
            if 0 <= pts[j][0] < w and 0 <= pts[j][1] < h:
                d.text((pts[j][0] + 6, pts[j][1] + 4), r.name, fill=(0, 0, 0))
                d.text((pts[j][0] + 5, pts[j][1] + 3), r.name, fill=(255, 235, 0) if r.selected else (190, 198, 210))
    if swipe is not None and selected is not None:
        pos = float(swipe[1])
        ax, beyond = swipe_axis(swipe[0])
        yel = (255, 235, 0)
        # the arrow heads point away from the edge the swipe comes from, i.e. the way the divider uncovers
        if ax == "x":
            d.line([(pos, 0), (pos, h)], fill=yel, width=2)
            d.polygon([(pos - 9, h / 2 - 8), (pos - 9, h / 2 + 8), (pos - 1, h / 2)], fill=yel)
            d.polygon([(pos + 9, h / 2 - 8), (pos + 9, h / 2 + 8), (pos + 1, h / 2)], fill=yel)
        else:
            d.line([(0, pos), (w, pos)], fill=yel, width=2)
            d.polygon([(w / 2 - 8, pos - 9), (w / 2 + 8, pos - 9), (w / 2, pos - 1)], fill=yel)
            d.polygon([(w / 2 - 8, pos + 9), (w / 2 + 8, pos + 9), (w / 2, pos + 1)], fill=yel)
    # scale bar
    length = _nice_length(110 * sc)
    bar = length / sc
    bx, by = 16, h - 22
    d.rectangle([bx - 2, by - 14, bx + bar + 2, by + 6], fill=(0, 0, 0))
    d.line([(bx, by), (bx + bar, by)], fill=(255, 255, 255), width=2)
    d.text((bx, by - 12), (f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"), fill=(255, 255, 255))
    return im


def hit_lines(lines: Sequence[LineData], view: View, w: int, h: int, sx: float, sy: float, *, top: Optional[int] = None) -> List[int]:
    """Indices of every line with data under a screen point, topmost first (``top`` is drawn last, as in render_overview)."""
    x, y = view.world(sx, sy, w, h)
    order = list(range(len(lines)))
    if top is not None and top in order:
        order.remove(top)
        order.append(top)
    out = []
    for i in reversed(order):
        ln = lines[i]
        col = int(math.floor((x - ln.west) / ln.pixel_m))
        row = int(math.floor((ln.north_edge - y) / ln.pixel_m))
        if 0 <= row < ln.img.shape[0] and 0 <= col < ln.img.shape[1] and ln.img[row, col] > 0:
            out.append(i)
    return out


def hit_line(lines: Sequence[LineData], view: View, w: int, h: int, sx: float, sy: float, *, tol_px: float = 10.0) -> Optional[int]:
    """Index of the line under a screen point: topmost mosaic pixel first, then nearest track."""
    x, y = view.world(sx, sy, w, h)
    for i in range(len(lines) - 1, -1, -1):
        ln = lines[i]
        col = int(math.floor((x - ln.west) / ln.pixel_m))
        row = int(math.floor((ln.north_edge - y) / ln.pixel_m))
        if 0 <= row < ln.img.shape[0] and 0 <= col < ln.img.shape[1] and ln.img[row, col] > 0:
            return i
    best, bi = tol_px, None
    for i, ln in enumerate(lines):
        px, py = view.screen(ln.track_E, ln.track_N, w, h)
        dmin = float(np.min(np.hypot(px - sx, py - sy)))
        if dmin < best:
            best, bi = dmin, i
    return bi


def cursor_text(lines: Sequence[LineData], view: View, w: int, h: int, sx: float, sy: float) -> str:
    x, y = view.world(sx, sy, w, h)
    if not lines:
        return f"E {x:.1f}  N {y:.1f}"
    ln = lines[0]
    lat, lon = utm_to_latlon(x, y, ln.zone, ln.north)
    return f"E {x:,.1f}  N {y:,.1f}  (UTM {ln.zone}{'N' if ln.north else 'S'})   lat {float(lat):.6f}  lon {float(lon):.6f}"


# ----------------------------------------------------------------------------------------
# waterfall (virtual rendering: only the visible window is resampled)
# ----------------------------------------------------------------------------------------

MARGIN_LEFT = 70
MARGIN_TOP = 22


@dataclass
class WaterfallData:
    name: str
    stream: str
    range_type: str
    img: np.ndarray  # (n_pings, n_bins) uint8: port | starboard, nadir in the middle
    range_m: np.ndarray  # negative = port
    ping_number: np.ndarray
    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    heading: np.ndarray
    altitude: np.ndarray
    spacing_m: float  # median along-track distance between pings
    bin_m: float
    streams: List[str] = field(default_factory=list)  # every side scan stream in the file
    raw_port: Optional[object] = field(default=None, repr=False)  # slant-range float waterfalls for bottom tracking
    raw_stbd: Optional[object] = field(default=None, repr=False)
    bottom_port: Optional[np.ndarray] = field(default=None, repr=False)  # slant range of the bottom per ping (slant view only)
    bottom_stbd: Optional[np.ndarray] = field(default=None, repr=False)
    kp: Optional[np.ndarray] = field(default=None, repr=False)  # kilometre post at every ping (JSF message 2101), if recorded
    db_lo: float = 0.0  # the dB values that display levels 0 and 255 of ``img`` stand for (1 % and 99 % of the data)
    db_hi: float = 1.0

    @property
    def n_pings(self) -> int:
        return self.img.shape[0]

    @property
    def n_bins(self) -> int:
        return self.img.shape[1]


def _ping_spacing(t, lat, lon) -> float:
    """Median along-track distance between pings, from a smoothed track (raw USBL jumps would inflate it)."""
    from .geo import smooth_positions

    t = np.asarray(t, float)
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(t)
    if ok.sum() < 3:
        return 0.25
    E, N, _, _ = latlon_to_utm(np.asarray(lat)[ok], np.asarray(lon)[ok])
    Es, Ns = smooth_positions(t[ok] - t[ok][0], E, N, 60.0)
    d = float(np.sum(np.hypot(np.diff(Es), np.diff(Ns))) / max(ok.sum() - 1, 1))
    return d if np.isfinite(d) and d > 1e-3 else 0.25


def _kp_per_ping(path: str, ping_time: np.ndarray, max_gap_s: float = 5.0) -> Optional[np.ndarray]:
    """Kilometre post at each ping time, from the KP records of a JSF file (None if the file has none).
    Pings further than ``max_gap_s`` from a KP record get NaN rather than an extrapolated value."""
    if not str(path).lower().endswith(".jsf"):
        return None
    from . import jsf

    try:
        t, kp = jsf.read_kp(path)
    except OSError:
        return None
    if t.size == 0:
        return None
    out = np.interp(ping_time, t, kp)
    j = np.clip(np.searchsorted(t, ping_time), 1, t.size - 1) if t.size > 1 else np.zeros(ping_time.size, int)
    gap = np.minimum(np.abs(ping_time - t[j]), np.abs(ping_time - t[np.maximum(j - 1, 0)]))
    out[~np.isfinite(ping_time) | (gap > max_gap_s)] = np.nan
    return out


def load_waterfall(path: str, st: Settings, *, ground: bool = False, egn: bool = True, stream: Optional[str] = None,
                   progress: Progress = None, raw: bool = False) -> WaterfallData:
    """:func:`_load_waterfall` with the disk cache (see :mod:`sidescan.cache`): a view that was built before opens at once.
    The raw bottom-track view is not cached (it carries the float data the detector works on)."""
    from . import cache as _cache

    c = _cache.default()
    if c is None or raw:
        return _load_waterfall(path, st, ground=ground, egn=egn, stream=stream, progress=progress, raw=raw)
    key = _cache.make_key("wf", path, st, ground, egn, stream)
    say = progress or (lambda s: None)
    wd = c.get_waterfall(key)
    if wd is not None:
        say(f"{os.path.basename(path)}: opened from the cache")
        return wd
    wd = _load_waterfall(path, st, ground=ground, egn=egn, stream=stream, progress=progress, raw=raw)
    c.put_waterfall(key, wd)
    return wd


def _load_waterfall(path: str, st: Settings, *, ground: bool = False, egn: bool = True, stream: Optional[str] = None,
                    progress: Progress = None, raw: bool = False) -> WaterfallData:
    """Waterfall of a file for viewing. Slant range as recorded by default (the water column is no data, so the nadir shows
    as a gap bounded by the bottom track); ``ground=True`` is slant-range corrected, which closes the gap like the mosaic.
    ``raw=True``: slant range straight from the pings (only a display gain, so the
    water column and the seabed edge are visible), with the float waterfalls attached for bottom tracking."""
    from .streaming import open_source
    from .processing import combine, to_image

    say = progress or (lambda s: None)
    name = os.path.basename(path)
    say(f"{name}: reading…")
    pings = open_source(path)  # the headers now, the samples of the chosen stream when the waterfall is built
    streams = sorted({p.stream for p in pings.heads if p.side in ("port", "stbd")})
    stream = stream or choose_stream(pings.heads, st.freq)
    say(f"{name}: stream {stream}, building waterfall…")
    raw_p = raw_s = None
    extra: dict = {}
    if raw:
        from dataclasses import replace as _replace

        from .gain import egn as _egn
        from .processing import build_waterfalls_stream

        port, stbd = build_waterfalls_stream(pings.heads, lambda: pings.read_stream(stream), stream=stream, max_range_m=st.max_range_m)
        # the detector needs the near range only: keep the float data out to 60 % of the swath (at least 150 m)
        rmax = float(port.range_m[-1])
        keep = port.range_m <= min(rmax, max(150.0, 0.6 * rmax))
        raw_p, raw_s = (_replace(w, data=w.data[:, keep].copy(), range_m=w.range_m[keep]) for w in (port, stbd))
        port, stbd = _egn(port, 301), _egn(stbd, 301)  # display only
    else:
        port, stbd = _prepare_waterfalls(pings, stream, st, ground=ground, egn=egn, path=path, mask_water=True, out=extra)
    del pings
    wf = combine(port, stbd)
    kp = _kp_per_ping(path, np.asarray(wf.time, float))
    img, db_lo, db_hi = to_image(wf, db=True, clip=(1.0, 99.0), return_range=True)
    img = np.where(np.isfinite(wf.data), np.maximum(img, 1), 0).astype(np.uint8)  # 0 = no data, valid 1..255
    spacing = _ping_spacing(port.time, port.lat, port.lon)
    say(f"{name}: waterfall ready ({img.shape[0]} pings x {img.shape[1]} bins)")
    return WaterfallData(
        name=name, stream=stream, range_type=wf.range_type, img=img, range_m=np.asarray(wf.range_m, float),
        ping_number=np.asarray(wf.ping_number), time=np.asarray(wf.time, float), lat=np.asarray(wf.lat, float),
        lon=np.asarray(wf.lon, float), heading=np.asarray(wf.heading, float), altitude=np.asarray(wf.altitude, float),
        spacing_m=spacing, bin_m=float(abs(np.median(np.diff(wf.range_m)))) if wf.range_m.size > 1 else 0.1,
        streams=streams, raw_port=raw_p, raw_stbd=raw_s,
        bottom_port=extra.get("bottom_port"), bottom_stbd=extra.get("bottom_stbd"), kp=kp, db_lo=db_lo, db_hi=db_hi,
    )


@dataclass
class WaterfallView:
    row0: float = 0.0  # top visible ping row
    col0: float = 0.0  # left visible range bin
    ppr: float = 1.0  # pings per screen pixel (vertical)
    bpp: float = 1.0  # bins per screen pixel (horizontal)
    smooth: bool = True  # zoomed in beyond one bin / ping per screen pixel: interpolate (False: hard squares)

    @classmethod
    def default(cls, wd: WaterfallData, w: int, h: int, stretch: float = 1.0) -> "WaterfallView":
        bpp = max(wd.n_bins / max(w - MARGIN_LEFT, 1), 1e-3)
        v = cls(0.0, 0.0, 1.0, bpp)
        v.set_stretch(wd, stretch)
        return v

    def set_stretch(self, wd: WaterfallData, stretch: float) -> None:
        """True-scale aspect (1 = equal metres per pixel in both directions), times ``stretch``."""
        true_ppr = self.bpp * wd.bin_m / max(wd.spacing_m, 1e-6)
        self.ppr = float(np.clip(true_ppr / max(stretch, 1e-3), 0.02, 200.0))

    def clamp(self, wd: WaterfallData, w: int, h: int) -> None:
        vis_rows = (h - MARGIN_TOP) * self.ppr
        vis_cols = (w - MARGIN_LEFT) * self.bpp
        self.row0 = float(np.clip(self.row0, 0, max(wd.n_pings - vis_rows, 0)))
        self.col0 = float(np.clip(self.col0, 0, max(wd.n_bins - vis_cols, 0)))

    def focus(self, wd: WaterfallData, row: float, range_m: float, w: int, h: int, *, span_m: float = 60.0, stretch: float = 1.0,
              keep_zoom: bool = False) -> None:
        """Centre the view on ``(row, signed range)``. The scale is set so ``span_m`` metres of range fill the width (never coarser
        than 'fit'), at true aspect times ``stretch``. With ``keep_zoom`` a view that is already zoomed in (at least twice as fine as
        'fit') keeps its scale and only moves."""
        fit_bpp = max(wd.n_bins / max(w - MARGIN_LEFT, 1), 1e-3)
        if not (keep_zoom and self.bpp <= 0.5 * fit_bpp):
            want = span_m / max(float(wd.bin_m), 1e-6) / max(w - MARGIN_LEFT, 1)
            self.bpp = float(np.clip(want, 0.02, fit_bpp))
            self.set_stretch(wd, stretch)
        col = (float(range_m) - float(wd.range_m[0])) / float(wd.bin_m)
        self.row0 = float(row) + 0.5 - (h - MARGIN_TOP) * self.ppr / 2.0
        self.col0 = col - (w - MARGIN_LEFT) * self.bpp / 2.0
        self.clamp(wd, w, h)

    def zoom(self, wd: WaterfallData, factor: float, w: int, h: int, sx: Optional[float] = None, sy: Optional[float] = None) -> None:
        """Zoom both axes by ``factor`` (>1 = zoom in) about a screen point (default: centre)."""
        sx = (w + MARGIN_LEFT) / 2.0 if sx is None else sx
        sy = (h + MARGIN_TOP) / 2.0 if sy is None else sy
        ar = self.ppr / self.bpp
        row = self.row0 + (sy - MARGIN_TOP) * self.ppr
        col = self.col0 + (sx - MARGIN_LEFT) * self.bpp
        self.bpp = float(np.clip(self.bpp / factor, 0.02, wd.n_bins))
        self.ppr = float(np.clip(self.bpp * ar, 0.005, wd.n_pings))
        self.row0 = row - (sy - MARGIN_TOP) * self.ppr
        self.col0 = col - (sx - MARGIN_LEFT) * self.bpp
        self.clamp(wd, w, h)


@dataclass
class BottomOverlay:
    """The bottom track to draw on a slant-range waterfall: per side the points (row, slant range), the line colour,
    the selected point ``(side, index)`` and the sides that are being edited."""

    sides: Dict[str, Tuple[np.ndarray, np.ndarray]]
    color: str = "#ff2020"
    selected: Optional[Tuple[str, int]] = None
    active: Tuple[str, ...] = ("port", "stbd")
    points: bool = True  # draw a square on every point (off for a plain per-ping line)


def bottom_overlay_from_data(wd: "WaterfallData", color: str = "#ff2020") -> Optional[BottomOverlay]:
    """The bottom track (per-ping slant range of each side) as a plain line, for a slant-range waterfall."""
    if wd.range_type != "slant" or wd.bottom_port is None or wd.bottom_stbd is None:
        return None
    stride = max(1, wd.n_pings // 3000)
    rows = np.arange(0, wd.n_pings, stride, dtype=float)
    sides = {}
    for side, a in (("port", wd.bottom_port), ("stbd", wd.bottom_stbd)):
        v = np.asarray(a, float)[::stride]
        ok = np.isfinite(v)
        sides[side] = (rows[ok], v[ok])
    return BottomOverlay(sides=sides, color=color, points=False)


def hex_to_rgb(h: str, default: Tuple[int, int, int] = (0, 0, 0)) -> Tuple[int, int, int]:
    try:
        h = h.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    except (ValueError, AttributeError, IndexError):
        return default


def _draw_bottom(d, wd: "WaterfallData", view: "WaterfallView", w: int, h: int, ov: BottomOverlay) -> None:
    for side, (rows, ranges) in ov.sides.items():
        if len(rows) == 0:
            continue
        sign = -1.0 if side == "port" else 1.0
        xs = MARGIN_LEFT + (((sign * np.asarray(ranges) - wd.range_m[0]) / wd.bin_m) - view.col0) / view.bpp
        ys = MARGIN_TOP + (np.asarray(rows) + 0.5 - view.row0) / view.ppr
        pts = [(float(x), float(y)) for x, y in zip(xs, ys)]
        if len(pts) >= 2:
            d.line(pts, fill=ov.color, width=2)
        show = ov.points and len(pts) <= 900
        for i, (x, y) in enumerate(pts):
            if not (MARGIN_LEFT - 4 <= x <= w + 4 and MARGIN_TOP - 4 <= y <= h + 4):
                continue
            sel = ov.selected == (side, i)
            if sel:
                d.rectangle([x - 5, y - 5, x + 5, y + 5], outline=(255, 255, 255), fill=ov.color, width=2)
            elif show:
                r = 3 if side in ov.active else 2
                d.rectangle([x - r, y - r, x + r, y + r], outline=(255, 255, 255), fill=ov.color)


def _lut(black: float, white: float, gamma: float) -> np.ndarray:
    x = (np.arange(256, dtype=np.float32) - black) / max(white - black, 1e-3)
    return (np.clip(x, 0, 1) ** gamma * 255.0 + 0.5).astype(np.uint8)


def render_waterfall(wd: WaterfallData, view: WaterfallView, w: int, h: int, *, black: float = 0.0, white: float = 255.0,
                     gamma: float = 1.0, lut: Optional[np.ndarray] = None, bg: Optional[Tuple[int, int, int]] = None,
                     overlay: Optional[BottomOverlay] = None, annot=None):
    """The visible part of the waterfall, with ping-number and range rulers.

    A PIL ``L`` image, or ``RGB`` when a palette (``lut``), a background colour (``bg``: shown where there is no data, and in
    the rulers' margins), a bottom-track ``overlay`` or ``annot`` (a :class:`sidescan.annotate.AnnotationOptions`: range lines and
    annotation rows) is given."""
    from PIL import Image, ImageDraw

    view.clamp(wd, w, h)
    dw, dh = w - MARGIN_LEFT, h - MARGIN_TOP
    r0 = int(math.floor(view.row0))
    r1 = min(wd.n_pings, int(math.ceil(view.row0 + dh * view.ppr)))
    c0 = int(math.floor(view.col0))
    c1 = min(wd.n_bins, int(math.ceil(view.col0 + dw * view.bpp)))
    rgb_mode = lut is not None or bg is not None or overlay is not None or annot is not None
    canvas = Image.new("L", (w, h), 30)
    mask = Image.new("L", (w, h), 0) if bg is not None else None
    if r1 > r0 and c1 > c0:
        src = wd.img[r0:r1, c0:c1]
        crop = _lut(black, white, gamma)[src]
        # destination size so that source pixels keep their exact scale
        tw = max(1, min(dw, int(round((c1 - c0) / view.bpp))))
        th = max(1, min(dh, int(round((r1 - r0) / view.ppr))))
        zoomed_in = not (view.bpp > 1.0 or view.ppr > 1.0)
        ox = MARGIN_LEFT + int(round((c0 - view.col0) / view.bpp))
        oy = MARGIN_TOP + int(round((r0 - view.row0) / view.ppr))
        if zoomed_in and view.smooth and crop.size > 1:
            # interpolate between samples, weighted by validity so that the edge of the data does not darken or stair-step
            valid = (src > 0).astype(np.float32)
            ar = np.asarray(Image.fromarray(crop.astype(np.float32) * valid, "F").resize((tw, th), Image.BILINEAR))
            vr = np.asarray(Image.fromarray(valid, "F").resize((tw, th), Image.BILINEAR))
            piece = Image.fromarray(np.clip(ar / np.maximum(vr, 1e-6), 0, 255).astype(np.uint8), "L")
            mpiece = Image.fromarray(((vr > 0.5) * 255).astype(np.uint8), "L")
        else:
            method = Image.BOX if not zoomed_in else Image.NEAREST
            piece = Image.fromarray(crop, "L").resize((tw, th), method)
            mpiece = Image.fromarray(((src > 0) * 255).astype(np.uint8), "L").resize((tw, th), method) if mask is not None else None
        canvas.paste(piece, (ox, oy))
        if mask is not None and mpiece is not None:
            mask.paste(mpiece, (ox, oy))

    def rulers(d, margin_fill, fg):
        d.rectangle([0, 0, w, MARGIN_TOP - 1], fill=margin_fill)
        d.rectangle([0, 0, MARGIN_LEFT - 1, h], fill=margin_fill)
        span = dw * view.bpp * wd.bin_m  # range ruler (top)
        step = _nice_length(span / 6.0)
        lo_m = wd.range_m[0] + view.col0 * wd.bin_m
        k = math.ceil(lo_m / step)
        while True:
            rm = k * step
            sx = MARGIN_LEFT + (((rm - wd.range_m[0]) / wd.bin_m) - view.col0) / view.bpp
            if sx > w:
                break
            if sx >= MARGIN_LEFT:
                d.line([(sx, MARGIN_TOP - 6), (sx, MARGIN_TOP)], fill=fg)
                d.text((sx + 2, 3), f"{abs(rm):g}" + ("" if rm == 0 else (" P" if rm < 0 else " S")), fill=fg)
            k += 1
        vis = dh * view.ppr  # ping ruler (left)
        pstep = max(1, int(_nice_length(vis / 8.0)))
        first = int(math.ceil(view.row0 / pstep)) * pstep
        for r in range(first, int(view.row0 + vis) + 1, pstep):
            if 0 <= r < wd.n_pings:
                sy = MARGIN_TOP + (r - view.row0) / view.ppr
                d.line([(MARGIN_LEFT - 6, sy), (MARGIN_LEFT, sy)], fill=fg)
                d.text((3, sy - 5), str(int(wd.ping_number[r])), fill=fg)

    if not rgb_mode:
        rulers(ImageDraw.Draw(canvas), 12, 230)
        return canvas
    g = np.asarray(canvas)
    rgbv = np.repeat(g[:, :, None], 3, axis=2)
    if lut is not None:
        rgbv[MARGIN_TOP:, MARGIN_LEFT:] = lut[g[MARGIN_TOP:, MARGIN_LEFT:]]
    if mask is not None:
        empty = np.asarray(mask)[MARGIN_TOP:, MARGIN_LEFT:] <= 127
        reg = rgbv[MARGIN_TOP:, MARGIN_LEFT:]
        reg[empty] = bg
        margin = tuple(bg)
        lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
        fg = (25, 25, 25) if lum > 140 else (230, 230, 230)
    else:
        margin, fg = (12, 12, 12), (230, 230, 230)
    im = Image.fromarray(rgbv, "RGB")
    d = ImageDraw.Draw(im)
    rulers(d, margin, fg)
    if overlay is not None or annot is not None:
        if annot is not None:
            from . import annotate as _annotate

            _annotate.draw(d, wd, view, w, h, annot, margin_left=MARGIN_LEFT, margin_top=MARGIN_TOP, bg=tuple(bg) if bg is not None else (0, 0, 0))
        if overlay is not None:
            _draw_bottom(d, wd, view, w, h, overlay)
        d.rectangle([0, 0, w, MARGIN_TOP - 1], fill=margin)  # keep the ruler strips clean of the line
        d.rectangle([0, 0, MARGIN_LEFT - 1, h], fill=margin)
        rulers(d, margin, fg)
    return im


HEADING_SOURCE_NAMES = {"header": "towfish compass", "track": "track course", "nmea": "NMEA course"}


def line_heading(ln) -> Optional[Tuple[np.ndarray, np.ndarray, str]]:
    """The heading a processed line was built with: ``(times, degrees, source name)``, with the navigation smoothing and
    the manual heading edits in force; ``None`` when the line has no cached track."""
    from . import navedit

    c = getattr(ln, "cache", None)
    if not c or c.get("base") is None:
        return None
    tr = c["base"]
    try:
        if ln.edits is not None and not ln.edits.is_empty:
            tr = navedit.apply_to_track(tr, ln.edits)
    except ValueError:
        pass
    name = HEADING_SOURCE_NAMES.get(tr.heading_source, tr.heading_source)
    if c.get("smooth") is not None and not c["smooth"].is_empty:
        name += ", smoothed"
    return np.asarray(tr.time, float), np.asarray(tr.heading_deg, float), name


def waterfall_info(wd: WaterfallData, view: WaterfallView, w: int, h: int, sx: float, sy: float,
                   heading_ref: Optional[Tuple[np.ndarray, np.ndarray, str]] = None) -> Optional[Dict[str, object]]:
    """Facts about the sample under a screen point, or ``None`` outside the data. ``heading_ref`` is :func:`line_heading` of
    the processed line: the heading of that ping as used for the mosaic (else only the recorded compass is known)."""
    if sx < MARGIN_LEFT or sy < MARGIN_TOP:
        return None
    row = int(view.row0 + (sy - MARGIN_TOP) * view.ppr)
    col = int(view.col0 + (sx - MARGIN_LEFT) * view.bpp)
    if not (0 <= row < wd.n_pings and 0 <= col < wd.n_bins):
        return None
    t = float(wd.time[row])
    iso = _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3] if np.isfinite(t) else "?"
    rm = float(wd.range_m[col])
    kp = float(wd.kp[row]) if wd.kp is not None and np.isfinite(wd.kp[row]) else None
    hused, hsrc = None, None
    if heading_ref is not None and np.isfinite(t) and heading_ref[0].size:
        ht, hh, hsrc = heading_ref
        j = int(np.clip(np.searchsorted(ht, t), 1, ht.size - 1)) if ht.size > 1 else 0
        j = j if ht.size < 2 or abs(ht[j] - t) < abs(ht[j - 1] - t) else j - 1
        if abs(ht[j] - t) < 5.0:
            hused = float(hh[j]) % 360.0
    return {
        "kp": kp, "heading_used": hused, "heading_source": hsrc, "compass": float(wd.heading[row]),
        "row": row, "ping": int(wd.ping_number[row]), "time_utc": iso, "range_m": rm,
        "side": "port" if rm < 0 else "starboard", "lat": float(wd.lat[row]), "lon": float(wd.lon[row]),
        "heading": float(wd.heading[row]), "altitude": float(wd.altitude[row]), "value": int(wd.img[row, col]),
        "range_type": wd.range_type,
    }


def info_text(info: Optional[Dict[str, object]]) -> str:
    if not info:
        return ""
    kp = f"   KP {info['kp']:.3f}" if info.get("kp") is not None else ""
    h = info["heading_used"] if info.get("heading_used") is not None else info["compass"]  # not processed yet: the recorded compass
    return (f"ping {info['ping']}  {info['time_utc']} UTC{kp}   {info['side']} {abs(info['range_m']):.1f} m ({info['range_type']})   "
            f"lat {info['lat']:.6f} lon {info['lon']:.6f}   hdg {h:.0f}   alt {info['altitude']:.1f} m")
