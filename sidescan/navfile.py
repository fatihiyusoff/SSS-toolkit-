"""Positions from an external navigation log (a USBL or vessel log as a text / CSV file) instead of the ping headers.

Accepted files
    * delimited text (comma, semicolon, tab or spaces) with or without a header row. With a header the columns are found by name
      (time / utc / timestamp, date, lat / latitude, lon / long / longitude, easting, northing). Without one, give the column
      numbers (``columns="time=1,lat=3,lon=4"``, counted from 1) or let the file be guessed (time, then latitude, then longitude).
    * NMEA text logs: ``$..GGA`` (position, time of day) and ``$..RMC`` (position, time of day and date).

Times: epoch seconds (or milliseconds), ``YYYY-MM-DD HH:MM:SS(.fff)`` (also ``T`` and ``Z``), ``DD/MM/YYYY``, ``HH:MM:SS(.fff)``,
``HHMMSS(.ss)`` and seconds of the day. A time with no date takes the date of the sonar pings (and rolls over midnight).
Positions: decimal degrees, hemisphere letters (``N``/``S``/``E``/``W``), degrees and decimal minutes (``12 34.567 N`` or
``12°34.567'N``), or projected UTM easting / northing when ``crs="utm 50N"`` is given. All times are taken as UTC.
"""
from __future__ import annotations

import datetime as _dt
import io
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

KEYWORDS = {
    "time": ("time", "utc", "timestamp", "datetime", "date_time", "gps_time", "gpstime", "hhmmss", "utc_time", "time_utc"),
    "date": ("date", "day", "utc_date"),
    "lat": ("lat", "latitude", "lat_deg", "latitude_deg", "y_lat"),
    "lon": ("lon", "long", "lng", "longitude", "lon_deg", "longitude_deg", "x_lon"),
    "east": ("east", "easting", "e", "x", "utm_e", "utm_east", "utm_easting"),
    "north": ("north", "northing", "n", "y", "utm_n", "utm_north", "utm_northing"),
}
_COMMENT = ("#", "//", ";", "%", "!")


class NavFileError(ValueError):
    """The navigation file could not be understood; the message says what to do."""


@dataclass
class NavLog:
    t: np.ndarray  # seconds: epoch, or seconds of the UTC day when ``time_of_day``
    lat: np.ndarray
    lon: np.ndarray
    time_of_day: bool = False
    source: str = ""
    n_skipped: int = 0
    notes: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(self.t.size)

    def resolve(self, ref_epoch: float) -> "NavLog":
        """Absolute times: a time of day gets the UTC date of ``ref_epoch`` and rolls over midnight (a time that falls back by
        more than 12 hours starts the next day)."""
        if not self.time_of_day:
            return self
        day0 = float(np.floor(ref_epoch / 86400.0) * 86400.0)
        t = np.asarray(self.t, float).copy()
        t = t + np.cumsum(np.concatenate([[0.0], (np.diff(t) < -43200.0).astype(float)])) * 86400.0 + day0
        # the day that puts the log on (or nearest to) the pings: a log that began before midnight, pings after it, and so on
        best = min((-1, 0, 1), key=lambda k: max(float(t[0]) + 86400.0 * k - ref_epoch, ref_epoch - (float(t[-1]) + 86400.0 * k), 0.0))
        t = t + 86400.0 * best
        return NavLog(t, self.lat, self.lon, False, self.source, self.n_skipped, list(self.notes))


# ----------------------------------------------------------------------------------------
# field parsers
# ----------------------------------------------------------------------------------------
_YMD = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$")
_DMY = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$")
_HMS = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)$")
_HM = re.compile(r"^(\d{1,2}):(\d{2})$")
_HHMMSS = re.compile(r"^(\d{2})(\d{2})(\d{2}(?:\.\d*)?)$")
_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


def _date(text: str, day_first: bool = True) -> Optional[float]:
    """Epoch seconds of 00:00 UTC of a date written in the common ways, or None."""
    s = text.strip()
    m = _YMD.match(s)
    if m:
        y, mo, d = (int(x) for x in m.groups())
    else:
        m = _DMY.match(s)
        if not m:
            return None
        a, b, y = (int(x) for x in m.groups())
        d, mo = (a, b) if (day_first or b > 12) and a <= 31 and not (a > 12 and b > 12) else (b, a)
        if mo > 12:
            d, mo = mo, d
    try:
        return _dt.datetime(y, mo, d, tzinfo=_dt.timezone.utc).timestamp()
    except ValueError:
        return None


def _tod(text: str) -> Optional[float]:
    s = text.strip()
    m = _HMS.match(s)
    if m:
        h, mi, se = int(m.group(1)), int(m.group(2)), float(m.group(3))
    else:
        m = _HM.match(s)
        if m:
            h, mi, se = int(m.group(1)), int(m.group(2)), 0.0
        else:
            m = _HHMMSS.match(s)
            if not m:
                return None
            h, mi, se = int(m.group(1)), int(m.group(2)), float(m.group(3))
    if h > 23 or mi > 59 or se >= 61:
        return None
    return h * 3600.0 + mi * 60.0 + se


def parse_time(text: str, day_first: bool = True) -> Optional[Tuple[float, bool]]:
    """``(seconds, is_time_of_day)`` of one time field, or None if it is not a time."""
    s = text.strip().strip('"').strip()
    if not s:
        return None
    if s[-1] in "Zz" and len(s) > 1:
        s = s[:-1]
    for sep in ("T", " "):
        if sep in s:
            d, _, t = s.partition(sep)
            dd, tt = _date(d, day_first), _tod(t.strip().rstrip("Zz"))
            if dd is not None and tt is not None:
                return dd + tt, False
    if _NUM.match(s):
        v = float(s)
        if re.match(r"^\d{6}(\.\d*)?$", s) or re.match(r"^\d{6}\.\d+$", s):  # HHMMSS(.ss)
            t = _tod(s)
            if t is not None:
                return t, True
        if v > 1e11:
            return v / 1000.0, False  # milliseconds
        if v > 1e8:
            return v, False
        if 0 <= v < 86400.0:
            return v, True  # seconds of the day
        return None
    t = _tod(s)
    return (t, True) if t is not None else None


def parse_angle(text: str, kind: str) -> Optional[float]:
    """Decimal degrees from ``12.345``, ``-12.345``, ``12.345 N``, ``N12.345``, ``12 34.567 N``, ``12°34.567'N`` or ``12:34:56.7``."""
    s = text.strip().strip('"').strip()
    if not s:
        return None
    hemi = 1.0
    m = re.search(r"[NSEWnsew]", s)
    if m:
        if m.group(0).upper() in "SW":
            hemi = -1.0
        s = (s[: m.start()] + " " + s[m.end():]).strip()
    s = s.replace("°", " ").replace("'", " ").replace("’", " ").replace('"', " ").replace(":", " ")
    parts = s.split()
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if not nums or len(nums) > 3:
        return None
    sign = -1.0 if nums[0] < 0 or parts[0].startswith("-") else 1.0
    v = abs(nums[0]) + (nums[1] / 60.0 if len(nums) > 1 else 0.0) + (nums[2] / 3600.0 if len(nums) > 2 else 0.0)
    v *= sign * hemi
    lim = 90.0 if kind == "lat" else 180.0
    return v if abs(v) <= lim else None


def _nmea_angle(value: str, hemi: str) -> float:
    v = float(value)
    deg = int(v // 100)
    out = deg + (v - deg * 100) / 60.0
    return -out if hemi.upper() in ("S", "W") else out


# ----------------------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------------------
def _split(line: str, delim: Optional[str]) -> List[str]:
    if delim is None:
        return line.split()
    return [f.strip() for f in line.split(delim)]


def _delimiter(lines: Sequence[str]) -> Optional[str]:
    sample = lines[:30]
    best, best_n = None, 0
    for d in (",", ";", "\t"):
        counts = [ln.count(d) for ln in sample]
        if counts and min(counts) > 0 and len(set(counts)) <= 2 and max(counts) > best_n:
            best, best_n = d, max(counts)
    return best  # None = whitespace


def _parse_columns(spec: str) -> Dict[str, int]:
    """``"time=1,lat=3,lon=4"`` (counted from 1) -> {"time": 0, "lat": 2, "lon": 3}."""
    out: Dict[str, int] = {}
    for part in re.split(r"[,\s]+", spec.strip()):
        if not part:
            continue
        k, _, v = part.partition("=")
        k = k.strip().lower()
        k = {"latitude": "lat", "longitude": "lon", "easting": "east", "northing": "north", "utc": "time"}.get(k, k)
        if k not in KEYWORDS or not v.strip().isdigit() or int(v) < 1:
            raise NavFileError(f"column spec '{part}': use time=, date=, lat=, lon= (or east=, north=) with a column number from 1")
        out[k] = int(v) - 1
    return out


def _header_columns(fields: Sequence[str]) -> Dict[str, int]:
    names = [re.sub(r"[^a-z0-9_]", "", f.lower().replace(" ", "_").replace("(", "_")) for f in fields]
    out: Dict[str, int] = {}
    for key in ("time", "date", "lat", "lon", "east", "north"):
        for i, n in enumerate(names):
            base = re.sub(r"_?(deg|degrees|m|metres|meters|utc|dd)$", "", n) if key not in ("time", "date") else n
            if (n in KEYWORDS[key] or base in KEYWORDS[key]) and i not in out.values():
                out[key] = i
                break
    return out


def _looks_like_header(fields: Sequence[str]) -> bool:
    nonnum = sum(1 for f in fields if f and not _NUM.match(f.strip().strip('"')) and parse_time(f) is None and _date(f) is None)
    return nonnum >= max(2, len(fields) // 2) and bool(_header_columns(fields))


def _guess_columns(rows: Sequence[Sequence[str]]) -> Dict[str, int]:
    """Headerless file: the first field that parses as a time is the time (a date column just before it is the date); the next two
    numeric fields that fit latitude and longitude are the position."""
    r = rows[0]
    cols: Dict[str, int] = {}
    ti = next((i for i, f in enumerate(r) if parse_time(f) is not None and not (_NUM.match(f) and "." not in f and len(f) < 6)), None)
    if ti is None:
        raise NavFileError("cannot find a time in the first line; add a header row (time, lat, lon) or give the columns, e.g. time=1,lat=3,lon=4")
    cols["time"] = ti
    if ti > 0 and _date(r[ti - 1]) is not None:
        cols["date"] = ti - 1
    for i in range(ti + 1, len(r) - 1):
        la, lo = parse_angle(r[i], "lat"), parse_angle(r[i + 1], "lon")
        if la is not None and lo is not None and ("." in r[i] or " " in r[i].strip() or "°" in r[i]):
            cols["lat"], cols["lon"] = i, i + 1
            return cols
    raise NavFileError("cannot find a latitude and longitude after the time; add a header row or give the columns, e.g. time=1,lat=3,lon=4")


def _read_nmea_text(lines: Sequence[str], source: str) -> NavLog:
    gga, rmc, dates = [], [], []
    skipped = 0
    for raw in lines:
        s = raw.strip()
        k = s.find("$")
        if k < 0:
            continue
        f = s[k:].split("*")[0].split(",")
        tag = f[0][-3:]
        try:
            if tag == "GGA" and len(f) > 6 and f[1] and f[2] and f[4] and f[6] not in ("0", ""):
                gga.append((_tod(f[1]), _nmea_angle(f[2], f[3]), _nmea_angle(f[4], f[5])))
            elif tag == "RMC" and len(f) > 9 and f[1] and f[2] == "A" and f[3] and f[5]:
                t = _tod(f[1])
                d = f[9]
                if t is not None and len(d) == 6:
                    dd = _dt.datetime(2000 + int(d[4:6]), int(d[2:4]), int(d[0:2]), tzinfo=_dt.timezone.utc).timestamp()
                    dates.append(dd)
                    rmc.append((dd + t, _nmea_angle(f[3], f[4]), _nmea_angle(f[5], f[6])))
                else:
                    skipped += 1
        except (ValueError, IndexError):
            skipped += 1
    rows = [r for r in gga if r[0] is not None]
    tod = True
    if rmc and (not rows or len(rmc) >= len(rows) // 2):
        rows, tod = rmc, False
    if not rows:
        raise NavFileError("no usable $..GGA or $..RMC position sentences in this file")
    a = np.array(rows, float)
    o = np.argsort(a[:, 0], kind="stable") if not tod else np.arange(a.shape[0])
    return NavLog(a[o, 0], a[o, 1], a[o, 2], tod, source, skipped, ["NMEA sentences" + (" (RMC, with date)" if not tod else " (GGA, time of day only)")])


def parse_nav_text(text: str, *, columns: str = "", crs: str = "latlon", day_first: bool = True, source: str = "") -> NavLog:
    lines = [ln.rstrip("\r\n") for ln in text.splitlines()]
    lines = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith(_COMMENT)]
    if not lines:
        raise NavFileError("the file is empty")
    if sum(1 for ln in lines[:50] if "$" in ln and ("GGA" in ln or "RMC" in ln)) >= 1:
        return _read_nmea_text(lines, source)
    delim = _delimiter(lines)
    rows = [_split(ln, delim) for ln in lines]
    cols: Dict[str, int] = _parse_columns(columns) if columns.strip() else {}
    start = 0
    if _looks_like_header(rows[0]):
        found = _header_columns(rows[0])
        cols = {**found, **cols}
        start = 1
    elif not cols:
        cols = _guess_columns(rows)
    elif "time" not in cols:
        raise NavFileError("the column spec needs at least time= and lat=/lon= (or east=/north=)")
    utm = None
    if crs.strip().lower() != "latlon":
        m = re.match(r"^\s*(?:utm)?\s*(\d{1,2})\s*([NSns])?\s*$", crs)
        if not m or not 1 <= int(m.group(1)) <= 60:
            raise NavFileError("projection must be 'latlon' or a UTM zone such as 'utm 50N' or 'utm 11S'")
        utm = (int(m.group(1)), (m.group(2) or "N").upper() == "N")
    need = ("east", "north") if utm else ("lat", "lon")
    missing = [k for k in ("time",) + need if k not in cols]
    if missing:
        raise NavFileError("missing column(s): " + ", ".join(missing) + ". Name them in a header row (time, lat, lon) or give e.g. time=1,lat=3,lon=4")
    ts, a, b, skipped = [], [], [], 0
    tod_flags = set()
    for r in rows[start:]:
        try:
            tf = r[cols["time"]]
            pt = parse_time(tf, day_first)
            if pt is None:
                skipped += 1
                continue
            t, is_tod = pt
            if "date" in cols and is_tod:
                d = _date(r[cols["date"]], day_first)
                if d is None:
                    skipped += 1
                    continue
                t, is_tod = d + t, False
            if utm:
                x, y = float(r[cols["east"]]), float(r[cols["north"]])
            else:
                x, y = parse_angle(r[cols["lat"]], "lat"), parse_angle(r[cols["lon"]], "lon")
                if x is None or y is None:
                    skipped += 1
                    continue
        except (IndexError, ValueError):
            skipped += 1
            continue
        ts.append(t)
        a.append(x)
        b.append(y)
        tod_flags.add(is_tod)
    if not ts:
        raise NavFileError("no usable position lines found (check the column numbers, the time format and the projection)")
    if len(tod_flags) > 1:
        raise NavFileError("the file mixes times with and without a date; give a date column or write full date-times")
    t = np.array(ts, float)
    la, lo = np.array(a, float), np.array(b, float)
    if utm:
        from .geo import utm_to_latlon

        la, lo = utm_to_latlon(la, lo, utm[0], utm[1])
    o = np.argsort(t, kind="stable") if True not in tod_flags else np.arange(t.size)
    log = NavLog(t[o], la[o], lo[o], bool(tod_flags.pop()), source, skipped)
    log.notes.append(f"columns {', '.join(f'{k}={v + 1}' for k, v in sorted(cols.items()))}" + (f", UTM {utm[0]}{'N' if utm[1] else 'S'}" if utm else ""))
    return log


def read_nav_log(path: str, *, columns: str = "", crs: str = "latlon", day_first: bool = True) -> NavLog:
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as e:
        raise NavFileError(f"cannot read the navigation file {path}: {e}") from e
    text = raw.decode("utf-8-sig", errors="replace")
    try:
        return parse_nav_text(text, columns=columns, crs=crs, day_first=day_first, source=os.path.basename(path))
    except NavFileError as e:
        raise NavFileError(f"{os.path.basename(path)}: {e}") from e


def read_nav_logs(paths: Sequence[str], **kw) -> NavLog:
    """Several files (for example one per hour or per line) joined into one log in time order."""
    logs = [read_nav_log(p, **kw) for p in paths]
    if len(logs) == 1:
        return logs[0]
    if len({lg.time_of_day for lg in logs}) > 1:
        raise NavFileError("the navigation files mix times with and without a date")
    t = np.concatenate([lg.t for lg in logs])
    la = np.concatenate([lg.lat for lg in logs])
    lo = np.concatenate([lg.lon for lg in logs])
    o = np.argsort(t, kind="stable") if not logs[0].time_of_day else np.arange(t.size)
    return NavLog(t[o], la[o], lo[o], logs[0].time_of_day, ", ".join(lg.source for lg in logs), sum(lg.n_skipped for lg in logs),
                  [n for lg in logs for n in lg.notes])


def split_paths(text: str) -> List[str]:
    """``"a.csv; b.csv"`` -> ["a.csv", "b.csv"] (a folder stands for every .csv/.txt/.log/.nav/.dat file in it)."""
    out: List[str] = []
    for p in (x.strip().strip('"') for x in str(text or "").split(";")):
        if not p:
            continue
        if os.path.isdir(p):
            out += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith((".csv", ".txt", ".log", ".nav", ".dat", ".gga", ".nmea")))
        else:
            out.append(p)
    return out


# ----------------------------------------------------------------------------------------
# applying a log to the pings
# ----------------------------------------------------------------------------------------
def positions_for_pings(log: NavLog, ping_t: np.ndarray, offset_s: float = 0.0, max_gap_s: float = 60.0) -> Tuple[np.ndarray, np.ndarray, str]:
    """Latitude and longitude of every ping: the last fix of the log at or before the ping time (each fix held until the next, the
    way the ping headers carry a USBL fix). ``offset_s`` is added to the log's times to bring them onto the sonar clock. Returns
    ``(lat, lon, message)``. Raises when too few pings have a fix within ``max_gap_s``."""
    ping_t = np.asarray(ping_t, float)
    ok_t = ping_t[np.isfinite(ping_t)]
    if ok_t.size == 0:
        raise NavFileError("the pings carry no time, so the navigation file cannot be matched to them")
    lg = log.resolve(float(ok_t[0]))
    t = lg.t + float(offset_s)
    i = np.clip(np.searchsorted(t, ping_t, side="right") - 1, 0, t.size - 1)
    age = ping_t - t[i]
    before = ping_t < t[0]
    good = (~before) & (age <= max_gap_s) & np.isfinite(ping_t)
    frac = float(good.mean())
    if frac < 0.5:
        a, b = ping_t[np.isfinite(ping_t)][[0, -1]]
        fmt = lambda x: _dt.datetime.fromtimestamp(x, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")  # noqa: E731
        raise NavFileError(f"the navigation file covers only {100 * frac:.0f} % of the pings. Pings: {fmt(a)} to {fmt(b)} UTC; "
                           f"file: {fmt(t[0])} to {fmt(t[-1])} UTC (offset {offset_s:+g} s). Check the date, the time zone and the clock offset.")
    msg = (f"{log.n} fixes from {log.source or 'the navigation file'}; {100 * frac:.0f} % of the pings have a fix within {max_gap_s:g} s"
           f" (median age {float(np.median(age[good])):.1f} s)")
    return lg.lat[i], lg.lon[i], msg
