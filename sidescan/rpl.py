"""Route position list (RPL): a validated model of a cable route, with readers, writers and converters.

IMPORTANT, read this first
--------------------------
The industry exchange format for an RPL is ICPC Recommendation No. 11 ("Recommended Common Format for
Electronic Formatting of Route Position Lists", issue 4E at the time of writing). ICPC hands that
document out only on request to organisations with a bona fide interest (application form on
iscpc.org); it is not a public download, and the text was NOT available when this module was written.
Therefore:

* This module does **not** claim to read or write the ICPC layout. No ICPC record type, column,
  event code or angle convention is implemented, because none could be read and none will be guessed.
* What is here is a clear, strict, plain layout of the toolkit's own ("sidescan-rpl", described
  below) that carries what any route list needs: KP, position, depth, an event code and a remark.
  Once somebody holds the ICPC document, a column map (``read_rpl(..., colmap=...)``) or a small
  extra writer can be added on top of the same model. See ``docs/rpl_icpc.md`` for what is and is not
  known, and the questions to put to the real document.

What the model holds
--------------------
:class:`RoutePositionList` = :class:`RPLHeader` + an ordered list of :class:`RPLRecord`.
Internally, always: KP in kilometres, depth in metres (positive down), latitude/longitude in decimal
degrees (WGS 84-style signs: north and east positive), eastings and northings in metres. Files may
state other units (``m``/``km``/``nm`` for KP, ``m``/``ft``/``fm`` for depth); they are converted when
read and again when written, never guessed: a text-layout file that does not state its units is refused.

Toolkit text layout "sidescan-rpl" (version 1)
----------------------------------------------
Lines starting with ``#`` are comments and blank lines are ignored. ``@key: value`` lines form the
header and must come before the column row::

    @layout: sidescan-rpl 1
    @route: Example route
    @datum: WGS 84
    @ellipsoid: WGS 84
    @kp_unit: km
    @depth_unit: m
    @coordinates: decimal        (or ddm = degrees and decimal minutes, e.g. 03 48.462 N)
    @utm: 48N                    (optional: zone and hemisphere, needed to read Easting/Northing)
    KP,Latitude,Longitude,Depth,Event,Remarks
    0.000,3.800000,103.300000,12.5,LANDING,beach manhole

Columns are found by name (any order, any case): KP, Latitude, Longitude, Easting, Northing, Depth,
Event, Remarks. The event is free text: the toolkit does not invent an event vocabulary (pass
``allowed_events`` to :meth:`RoutePositionList.validate` to enforce a project list).

KP and distance
---------------
KP is checked with :class:`sidescan.geodesy.Route`: each leg is the geodesic on the ellipsoid named in
the header, and the first record's KP is the start. The ellipsoid comes from the header's
``ellipsoid`` field (or a few unambiguous datum names such as "WGS 84"); an unknown datum name with no
ellipsoid is reported as a warning and WGS 84 is used. If a client defines KP along another leg type
(rhumb line, grid line) the figures will differ slightly and the mismatch is reported, not hidden.

Course changes are computed from the geometry (:meth:`RoutePositionList.course_changes`), positive
to starboard (clockwise). The module does not read an alter-course angle from a file because no
standard text defining that column was available.

Not covered (gaps, not invented): cable slack, burial depth, cable type / section, joint and repeater
identifiers, landing-station names as structured fields. They can be written into ``event`` and
``remarks`` text until the ICPC layout is at hand.

This module imports no GUI code. numpy and :mod:`sidescan.geodesy` only.
"""
from __future__ import annotations

import csv
import io
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import geodesy as _g

__all__ = [
    "RPLError", "RPLValidationError", "Issue", "RPLHeader", "RPLRecord", "RoutePositionList",
    "read_rpl", "write_rpl", "parse_rpl", "format_rpl", "from_csv", "to_csv", "from_points",
    "parse_coordinate", "format_coordinate", "LAYOUT_NAME", "LAYOUT_VERSION",
    "KP_UNITS_KM", "DEPTH_UNITS_M",
]

LAYOUT_NAME = "sidescan-rpl"
LAYOUT_VERSION = 1

#: how many kilometres one unit of each KP unit is
KP_UNITS_KM: Dict[str, float] = {"km": 1.0, "m": 0.001, "nm": 1.852}
#: how many metres one unit of each depth unit is (international foot, fathom = 6 ft)
DEPTH_UNITS_M: Dict[str, float] = {"m": 1.0, "ft": 0.3048, "fm": 1.8288}

# Datum names recognised without an ellipsoid statement. Deliberately tiny: only names whose
# ellipsoid is not in doubt. Anything else needs an explicit ``ellipsoid``.
_DATUM_ELLIPSOID = {"wgs84": "WGS 84", "wgs 84": "WGS 84", "wgs-84": "WGS 84",
                    "wgs72": "WGS 72", "wgs 72": "WGS 72", "wgs-72": "WGS 72"}

_MAX_DEPTH_M = 11_000.0
_MIN_DEPTH_M = -500.0           # more than this above sea level is not a sea-route depth
_SAME_POINT_M = 0.5             # two records closer than this count as the same position


class RPLError(ValueError):
    """A route position list could not be read or built (message names the line or record)."""


@dataclass(frozen=True)
class Issue:
    """One validation finding. ``severity`` is ``"error"`` or ``"warning"``; ``record`` is 1-based (or None)."""
    severity: str
    message: str
    record: Optional[int] = None

    def __str__(self) -> str:
        where = f"record {self.record}: " if self.record else ""
        return f"{self.severity}: {where}{self.message}"


class RPLValidationError(RPLError):
    """Raised by :meth:`RoutePositionList.require_valid`; ``issues`` holds every finding."""

    def __init__(self, issues: Sequence[Issue]):
        self.issues = list(issues)
        errs = [i for i in self.issues if i.severity == "error"]
        shown = "; ".join(str(i) for i in errs[:6])
        more = f" (and {len(errs) - 6} more)" if len(errs) > 6 else ""
        super().__init__(f"route position list is not valid: {shown}{more}")


# ---------------------------------------------------------------------------------------------
# coordinates in text
# ---------------------------------------------------------------------------------------------
_NUM = r"[0-9]+(?:\.[0-9]*)?|\.[0-9]+"


def parse_coordinate(text, axis: str) -> float:
    """Read a latitude (``axis="lat"``) or longitude (``axis="lon"``) written as text, to decimal degrees.

    Accepts ``3.8077``, ``-3.8077``, ``03 48.462 N``, ``N 3 48 27.7``, ``3d48m27.7sN``, ``3°48'27.7"S``.
    A hemisphere letter (N/S for lat, E/W for lon) may stand before or after; a minus sign and a
    letter together are refused as ambiguous. Minutes and seconds must be below 60. Raises RPLError.
    """
    if axis not in ("lat", "lon"):
        raise ValueError("axis must be 'lat' or 'lon'")
    s = str(text).strip()
    if not s:
        raise RPLError(f"empty {axis} value")
    # d, m, s straight after a digit are unit marks (degrees, minutes, seconds); a trailing "s" with nothing
    # after it is the hemisphere letter S ("7.5s")
    s = re.sub(r"(?<=[0-9.])[dDmM](?![A-Za-z])", " ", s)
    s = re.sub(r"(?<=[0-9.])[sS](?=[0-9\s]|[NSEWnsew](?![A-Za-z]))", " ", s)
    # hemisphere letters: only NSEW (case-insensitive)
    hem = re.findall(r"(?<![A-Za-z])([NnSsEeWw])(?![A-Za-z])", s)
    if len(hem) > 1:
        raise RPLError(f"{axis} {s!r}: more than one hemisphere letter")
    good = "NS" if axis == "lat" else "EW"
    sign = 1.0
    if hem:
        h = hem[0].upper()
        if h not in good:
            raise RPLError(f"{axis} {s!r}: hemisphere {h} is wrong for a {'latitude' if axis == 'lat' else 'longitude'}")
        sign = -1.0 if h in "SW" else 1.0
    body = re.sub(r"(?<![A-Za-z])[NnSsEeWw](?![A-Za-z])", " ", s)
    minus = "-" in body
    if minus and hem:
        raise RPLError(f"{axis} {s!r}: both a minus sign and a hemisphere letter")
    if body.count("-") > 1 or ("-" in body and not body.strip().startswith("-")) or "+" in body.strip()[1:]:
        raise RPLError(f"{axis} {s!r}: misplaced sign")
    nums = re.findall(_NUM, body)
    leftover = re.sub(_NUM, " ", body)
    leftover = re.sub(r"[\s\-+°'\"′″:dDmMsS_]", "", leftover)
    if leftover or not nums or len(nums) > 3:
        raise RPLError(f"{axis} {s!r} is not a coordinate (use decimal degrees, 'DD MM.mmm H' or 'DD MM SS.s H')")
    try:
        vals = [float(n) for n in nums]
    except ValueError:
        raise RPLError(f"{axis} {s!r} is not a coordinate") from None
    if len(vals) >= 2 and (vals[1] >= 60.0 or (len(vals) == 3 and vals[2] >= 60.0)):
        raise RPLError(f"{axis} {s!r}: minutes and seconds must be below 60")
    if len(vals) >= 2 and any(v != int(v) for v in vals[:-1]):
        raise RPLError(f"{axis} {s!r}: only the last number may have a decimal part")
    deg = vals[0] + (vals[1] / 60.0 if len(vals) >= 2 else 0.0) + (vals[2] / 3600.0 if len(vals) == 3 else 0.0)
    if minus:
        sign = -1.0
    return sign * deg


def format_coordinate(value: float, axis: str, style: str = "decimal") -> str:
    """Write a latitude/longitude. ``style`` is ``"decimal"`` (9 decimals) or ``"ddm"`` (``DD MM.mmmmmm H``)."""
    if style == "decimal":
        return f"{value:.9f}"
    if style != "ddm":
        raise ValueError("style must be 'decimal' or 'ddm'")
    hemi = ("N" if value >= 0 else "S") if axis == "lat" else ("E" if value >= 0 else "W")
    a = abs(value)
    d = int(a)
    m = round((a - d) * 60.0, 6)
    if m >= 60.0:
        d, m = d + 1, 0.0
    width = 2 if axis == "lat" else 3
    return f"{d:0{width}d} {m:09.6f} {hemi}"


# ---------------------------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------------------------
@dataclass
class RPLHeader:
    """Route-level statements. ``datum`` and ``ellipsoid`` are text; ``ellipsoid`` (a registry name or an
    EPSG code as text) decides how KP is computed. ``utm_zone`` / ``utm_north`` say what Easting and
    Northing mean (UTM on that ellipsoid); leave ``utm_zone`` None when the list has no E/N."""
    route_name: str = ""
    datum: str = "WGS 84"
    ellipsoid: str = ""
    utm_zone: Optional[int] = None
    utm_north: bool = True
    comments: List[str] = field(default_factory=list)
    extra: Dict[str, str] = field(default_factory=dict)       # free "@x-name: value" statements

    def ellipsoid_obj(self) -> Tuple["_g.Ellipsoid", Optional[str]]:
        """The :class:`geodesy.Ellipsoid` to use and, if it had to be assumed, a warning text."""
        key = self.ellipsoid.strip()
        if key:
            try:
                return _g.get_ellipsoid(int(key) if key.isdigit() else key), None
            except KeyError as e:
                raise RPLError(f"header ellipsoid {key!r} is not known: {e.args[0]}") from None
        name = _DATUM_ELLIPSOID.get(self.datum.strip().lower())
        if name:
            return _g.get_ellipsoid(name), None
        return _g.WGS84, (f"datum {self.datum!r} has no ellipsoid statement and is not a recognised name; "
                          "WGS 84 was assumed for KP (set the header ellipsoid)")


@dataclass
class RPLRecord:
    """One position. ``kp`` km, ``lat``/``lon`` degrees, ``easting``/``northing`` m, ``depth_m`` m positive down.
    ``event`` is a free code or word (LANDING, JOINT, ...: whatever the project uses); ``remarks`` free text.
    ``line`` is the source line number when read from a file (informational only)."""
    kp: Optional[float] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    depth_m: Optional[float] = None
    event: str = ""
    remarks: str = ""
    easting: Optional[float] = None
    northing: Optional[float] = None
    line: Optional[int] = field(default=None, compare=False)


def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


@dataclass
class RoutePositionList:
    """A cable route as an ordered list of positions with KP. See the module docstring."""
    header: RPLHeader = field(default_factory=RPLHeader)
    records: List[RPLRecord] = field(default_factory=list)

    # -- basics -------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.records)

    def _ellipsoid(self):
        return self.header.ellipsoid_obj()[0]

    def _latlon(self) -> Tuple[np.ndarray, np.ndarray]:
        bad = [i + 1 for i, r in enumerate(self.records) if not (_finite(r.lat) and _finite(r.lon))]
        if bad:
            raise RPLError(f"records without a usable latitude/longitude: {bad[:8]}")
        return (np.array([r.lat for r in self.records], float), np.array([r.lon for r in self.records], float))

    def geodesic_route(self, kp_start: Optional[float] = None) -> "_g.Route":
        """The :class:`geodesy.Route` through all records (first record's KP, or ``kp_start``, as start)."""
        if len(self.records) < 2:
            raise RPLError("a route needs at least two records")
        lat, lon = self._latlon()
        if kp_start is None:
            kp_start = self.records[0].kp if _finite(self.records[0].kp) else 0.0
        return _g.Route(lat, lon, self._ellipsoid(), kp_start=float(kp_start))

    def computed_kp(self, kp_start: Optional[float] = None) -> np.ndarray:
        """KP (km) of every record from the geometry alone."""
        return self.geodesic_route(kp_start).kp

    def length_km(self) -> float:
        """Total geodesic length in km."""
        return self.geodesic_route().length_m / 1000.0

    def recompute_kp(self, kp_start: float = 0.0) -> None:
        """Overwrite every record's KP with the geodesic KP, starting at ``kp_start`` km."""
        for r, k in zip(self.records, self.computed_kp(kp_start)):
            r.kp = float(k)

    def azimuths(self) -> np.ndarray:
        """Azimuth (degrees clockwise from true north) at the start of each leg, one per leg."""
        return self.geodesic_route().segment_azimuth

    def course_changes(self) -> np.ndarray:
        """Change of direction at each interior record in degrees, positive to starboard (clockwise),
        in -180..180. Uses the azimuth at the end of the leg arriving and at the start of the leg leaving.
        Zero-length legs give NaN."""
        lat, lon = self._latlon()
        if len(lat) < 3:
            return np.zeros(0)
        _s, a1, a2 = _g.Geodesic(self._ellipsoid()).inverse(lat[:-1], lon[:-1], lat[1:], lon[1:])
        s = np.asarray(_s)
        d = (np.asarray(a1)[1:] - np.asarray(a2)[:-1] + 180.0) % 360.0 - 180.0
        d = np.where(d == -180.0, 180.0, d)
        bad = (s[:-1] <= 0.0) | (s[1:] <= 0.0)
        return np.where(bad, np.nan, d)

    def position_at_kp(self, kp: float):
        """``(lat, lon, azimuth)`` at ``kp`` km along the geodesic route (KP from the geometry)."""
        return self.geodesic_route().position_at_kp(kp)

    # -- validation ---------------------------------------------------------------------------
    def validate(self, kp_tol_m: float = 2.0, allowed_events: Optional[Iterable[str]] = None,
                 en_tol_m: float = 0.5, kp_mismatch_is_error: bool = True) -> List[Issue]:
        """Check the whole list and return every finding (nothing is raised, nothing is changed).

        Errors: fewer than two records; missing, non-finite or out-of-range values (latitude within
        +-90, longitude within +-180, depth between -500 and 11000 m); KP that goes backwards; equal KP at
        different places; a stated KP differing from the geodesic KP by more than ``kp_tol_m`` metres
        (2 m default: KP written to 3 decimals is already good to 0.5 m at both ends); Easting/Northing
        that disagree with latitude/longitude by more than ``en_tol_m`` metres; an event outside
        ``allowed_events`` when that is given; an unknown ellipsoid. Warnings: assumed ellipsoid,
        negative depth (above sea level), the same position repeated.
        """
        issues: List[Issue] = []
        add = lambda sev, msg, rec=None: issues.append(Issue(sev, msg, rec))  # noqa: E731
        recs = self.records
        if len(recs) < 2:
            add("error", f"a route needs at least two records, found {len(recs)}")
        try:
            ell, warn = self.header.ellipsoid_obj()
            if warn:
                add("warning", warn)
        except RPLError as e:
            add("error", str(e))
            ell = _g.WGS84
        allowed = None if allowed_events is None else {a.strip().upper() for a in allowed_events}
        pos_ok = []
        for n, r in enumerate(recs, 1):
            ok = True
            if not _finite(r.kp):
                add("error", "KP is missing or not a finite number", n)
            if not _finite(r.lat):
                add("error", "latitude is missing or not a finite number", n); ok = False
            elif not -90.0 <= r.lat <= 90.0:
                add("error", f"latitude {r.lat} is outside -90..90 degrees", n); ok = False
            if not _finite(r.lon):
                add("error", "longitude is missing or not a finite number", n); ok = False
            elif not -180.0 <= r.lon <= 180.0:
                add("error", f"longitude {r.lon} is outside -180..180 degrees", n); ok = False
            pos_ok.append(ok)
            if r.depth_m is not None:
                if not _finite(r.depth_m):
                    add("error", "depth is not a finite number", n)
                elif r.depth_m > _MAX_DEPTH_M:
                    add("error", f"depth {r.depth_m:g} m is deeper than any ocean (limit {_MAX_DEPTH_M:g} m); check the unit", n)
                elif r.depth_m < _MIN_DEPTH_M:
                    add("error", f"depth {r.depth_m:g} m is far above sea level; depth is positive down", n)
                elif r.depth_m < 0.0:
                    add("warning", f"negative depth {r.depth_m:g} m (above sea level; depth is positive down)", n)
            if allowed is not None and r.event.strip() and r.event.strip().upper() not in allowed:
                add("error", f"event {r.event!r} is not in the allowed list", n)
        # KP order
        for n in range(1, len(recs)):
            a, b = recs[n - 1], recs[n]
            if not (_finite(a.kp) and _finite(b.kp)):
                continue
            if b.kp < a.kp:
                add("error", f"KP {b.kp:g} is smaller than the previous KP {a.kp:g}; KP must not decrease", n + 1)
            elif b.kp == a.kp and pos_ok[n - 1] and pos_ok[n]:
                d = _g.Geodesic(ell).distance(a.lat, a.lon, b.lat, b.lon)
                if d > _SAME_POINT_M:
                    add("error", f"same KP {b.kp:g} as the previous record but {d:.1f} m away", n + 1)
        # repeated positions with advancing KP / same position
        for n in range(1, len(recs)):
            if pos_ok[n - 1] and pos_ok[n]:
                a, b = recs[n - 1], recs[n]
                if a.lat == b.lat and a.lon == b.lon and _finite(a.kp) and _finite(b.kp) and b.kp > a.kp:
                    add("error", f"same position as record {n} but KP advances by {(b.kp - a.kp) * 1000:.1f} m", n + 1)
                elif a.lat == b.lat and a.lon == b.lon:
                    add("warning", f"same position as record {n}", n + 1)
        # KP against geometry
        if all(pos_ok) and len(recs) >= 2 and all(_finite(r.kp) for r in recs):
            try:
                comp = _g.Route([r.lat for r in recs], [r.lon for r in recs], ell, kp_start=recs[0].kp).kp
                for n, (r, c) in enumerate(zip(recs, comp), 1):
                    dm = (r.kp - c) * 1000.0
                    if abs(dm) > kp_tol_m:
                        add("error" if kp_mismatch_is_error else "warning",
                            f"KP {r.kp:.6f} differs from the geodesic KP {c:.6f} by {dm:+.1f} m "
                            f"(tolerance {kp_tol_m:g} m)", n)
            except ValueError as e:
                add("error", f"could not compute KP: {e}")
        # E/N against lat/lon
        if self.header.utm_zone is not None:
            for n, r in enumerate(recs, 1):
                if _finite(r.easting) and _finite(r.northing) and pos_ok[n - 1]:
                    try:
                        E, N = _g.utm_projection(self.header.utm_zone, self.header.utm_north, ell).forward(r.lat, r.lon)
                    except ValueError as e:
                        add("error", f"E/N check failed: {e}", n)
                        continue
                    d = math.hypot(float(E) - r.easting, float(N) - r.northing)
                    if d > en_tol_m:
                        add("error", f"Easting/Northing disagree with latitude/longitude by {d:.2f} m", n)
        elif any(_finite(r.easting) or _finite(r.northing) for r in recs):
            add("error", "records have Easting/Northing but the header gives no UTM zone")
        return issues

    def require_valid(self, **kwargs) -> None:
        """Run :meth:`validate` and raise :class:`RPLValidationError` if any finding is an error."""
        issues = self.validate(**kwargs)
        if any(i.severity == "error" for i in issues):
            raise RPLValidationError(issues)

    # -- simple exports -----------------------------------------------------------------------
    def to_points(self) -> List[Tuple[float, float]]:
        """Plain list of ``(lat, lon)`` degrees."""
        lat, lon = self._latlon()
        return [(float(a), float(b)) for a, b in zip(lat, lon)]

    def to_lines(self) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """Plain list of legs, each ``((lat1, lon1), (lat2, lon2))``."""
        p = self.to_points()
        return [(p[i], p[i + 1]) for i in range(len(p) - 1)]

    def to_geojson(self) -> dict:
        """GeoJSON (RFC 7946, lon/lat order): one LineString for the route and one Point per record."""
        lat, lon = self._latlon()
        feats = [{"type": "Feature", "properties": {"name": self.header.route_name, "kind": "route"},
                  "geometry": {"type": "LineString", "coordinates": [[float(o), float(a)] for a, o in zip(lat, lon)]}}]
        for i, r in enumerate(self.records):
            feats.append({"type": "Feature",
                          "properties": {"kp": r.kp, "depth_m": r.depth_m, "event": r.event, "remarks": r.remarks},
                          "geometry": {"type": "Point", "coordinates": [float(lon[i]), float(lat[i])]}})
        return {"type": "FeatureCollection", "features": feats}


def from_points(points: Sequence[Tuple[float, float]], depths: Optional[Sequence[Optional[float]]] = None,
                kp_start: float = 0.0, header: Optional[RPLHeader] = None) -> RoutePositionList:
    """Build a list from ``(lat, lon)`` pairs; KP is computed along the geodesic legs on the header's ellipsoid."""
    if len(points) < 2:
        raise RPLError("a route needs at least two points")
    if depths is not None and len(depths) != len(points):
        raise RPLError("depths must have one value per point")
    rpl = RoutePositionList(header or RPLHeader(),
                            [RPLRecord(None, float(a), float(o), None if depths is None or depths[i] is None else float(depths[i]))
                             for i, (a, o) in enumerate(points)])
    bad = [i + 1 for i, r in enumerate(rpl.records) if not (math.isfinite(r.lat) and math.isfinite(r.lon))]
    if bad:
        raise RPLError(f"points {bad[:8]} are not finite")
    rpl.recompute_kp(kp_start)
    return rpl


# ---------------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------------
_FIELDS = ("kp", "lat", "lon", "easting", "northing", "depth", "event", "remarks")
_NAMES = {
    "kp": ("kp", "chainage", "kilometre point", "kilometer point", "kp_km", "kp (km)", "kp [km]"),
    "lat": ("lat", "latitude", "lat_deg", "latitude (deg)"),
    "lon": ("lon", "long", "lng", "longitude", "lon_deg", "longitude (deg)"),
    "easting": ("easting", "east"),
    "northing": ("northing", "north"),
    "depth": ("depth", "water depth", "wd", "depth_m", "depth (m)", "depth [m]", "depth_ft", "depth (ft)", "depth_fm", "depth (fm)"),
    "event": ("event", "event code", "code"),
    "remarks": ("remarks", "remark", "comment", "comments", "notes", "note", "description"),
}
_UNIT_HINT = re.compile(r"(?:[_\s(\[])(km|nm|ft|fm|m)[)\]]?$", re.I)


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


def _map_columns(names: Sequence[str], colmap: Optional[Dict[str, str]], where: str) -> Dict[str, int]:
    """Map our field names to column indices. ``colmap`` maps field -> the file's column title."""
    lookup: Dict[str, str] = {}
    for fld, aliases in _NAMES.items():
        for a in aliases:
            lookup.setdefault(a, fld)
    if colmap:
        for fld, title in colmap.items():
            if fld not in _FIELDS:
                raise RPLError(f"colmap: unknown field {fld!r}; fields are {list(_FIELDS)}")
            lookup[_norm(title)] = fld
    out: Dict[str, int] = {}
    for i, raw in enumerate(names):
        fld = lookup.get(_norm(raw))
        if fld is None:                       # "Depth (ft)", "KP_nm": retry without the unit suffix
            fld = lookup.get(_UNIT_HINT.sub("", _norm(raw)).strip())
        if fld is None:
            raise RPLError(f"{where}: unknown column {raw.strip()!r}; known names: "
                           + ", ".join(sorted(a for al in _NAMES.values() for a in al[:2])))
        if fld in out:
            raise RPLError(f"{where}: column {raw.strip()!r} repeats {fld!r}")
        out[fld] = i
    return out


def _to_float(text: str, what: str, where: str) -> Optional[float]:
    t = text.strip()
    if t == "":
        return None
    try:
        v = float(t)
    except ValueError:
        raise RPLError(f"{where}: {what} {t!r} is not a number") from None
    if not math.isfinite(v):
        raise RPLError(f"{where}: {what} {t!r} is not finite")
    return v


def _unit_hint(title: str) -> Optional[str]:
    m = _UNIT_HINT.search(title.strip())
    return m.group(1).lower() if m else None


def _build_records(rows: List[Tuple[int, List[str]]], cols: Dict[str, int], titles: Sequence[str], header: RPLHeader,
                   kp_unit: Optional[str], depth_unit: Optional[str]) -> List[RPLRecord]:
    # units: explicit argument wins, then a hint in the column title, then the default
    if kp_unit is None:
        kp_unit = (_unit_hint(titles[cols["kp"]]) if "kp" in cols else None) or "km"
        if kp_unit not in KP_UNITS_KM:
            kp_unit = "km"
    if depth_unit is None:
        depth_unit = (_unit_hint(titles[cols["depth"]]) if "depth" in cols else None) or "m"
        if depth_unit not in DEPTH_UNITS_M:
            depth_unit = "m"
    if kp_unit not in KP_UNITS_KM:
        raise RPLError(f"KP unit {kp_unit!r} is not one of {sorted(KP_UNITS_KM)}")
    if depth_unit not in DEPTH_UNITS_M:
        raise RPLError(f"depth unit {depth_unit!r} is not one of {sorted(DEPTH_UNITS_M)}")
    kf, df = KP_UNITS_KM[kp_unit], DEPTH_UNITS_M[depth_unit]
    ell = None
    out: List[RPLRecord] = []
    for line, cells in rows:
        where = f"line {line}"
        if len(cells) > len(titles):
            raise RPLError(f"{where}: {len(cells)} fields but the column row has {len(titles)}")
        cells = list(cells) + [""] * (len(titles) - len(cells))
        get = lambda f: cells[cols[f]] if f in cols else ""  # noqa: E731
        r = RPLRecord(line=line)
        kp = _to_float(get("kp"), "KP", where)
        r.kp = None if kp is None else kp * kf
        dp = _to_float(get("depth"), "depth", where)
        r.depth_m = None if dp is None else dp * df
        r.easting = _to_float(get("easting"), "Easting", where)
        r.northing = _to_float(get("northing"), "Northing", where)
        la, lo = get("lat").strip(), get("lon").strip()
        try:
            r.lat = parse_coordinate(la, "lat") if la else None
            r.lon = parse_coordinate(lo, "lon") if lo else None
        except RPLError as e:
            raise RPLError(f"{where}: {e}") from None
        if (r.lat is None) != (r.lon is None):
            raise RPLError(f"{where}: latitude and longitude must both be given")
        if r.lat is None:
            if r.easting is None or r.northing is None:
                raise RPLError(f"{where}: no position (need Latitude and Longitude, or Easting and Northing)")
            if header.utm_zone is None:
                raise RPLError(f"{where}: Easting/Northing given but the header has no UTM zone (@utm: 48N)")
            if ell is None:
                ell = header.ellipsoid_obj()[0]
            try:
                la_, lo_ = _g.utm_to_latlon(r.easting, r.northing, header.utm_zone, header.utm_north, ell)
            except ValueError as e:
                raise RPLError(f"{where}: {e}") from None
            r.lat, r.lon = float(la_), float(lo_)
        r.event = get("event").strip()
        r.remarks = get("remarks").strip()
        out.append(r)
    return out


def _sniff_delimiter(sample: str) -> str:
    first = next((ln for ln in sample.splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "@"))), "")
    counts = {d: first.count(d) for d in (",", "\t", ";")}
    best = max(counts, key=counts.get)
    return best if counts[best] else ","


def _read_text(path) -> str:
    try:
        with open(os.fspath(path), "rb") as fh:
            raw = fh.read()
    except OSError as e:
        raise RPLError(f"cannot read {os.fspath(path)}: {e.strerror or e}") from None
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


_HEADER_KEYS = ("layout", "route", "datum", "ellipsoid", "kp_unit", "depth_unit", "coordinates", "utm", "comment")


def parse_rpl(text: str, colmap: Optional[Dict[str, str]] = None) -> RoutePositionList:
    """Read the toolkit's text layout (see module docstring) from a string. Strict: raises :class:`RPLError`
    for an unknown header key, missing unit statement, unknown column, bad number, or a short/long row.
    Validation of the content (ordering, ranges, KP) is separate: call ``validate()`` / ``require_valid()``."""
    header = RPLHeader()
    stated: Dict[str, str] = {}
    table_lines: List[Tuple[int, str]] = []
    for n, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        if s.startswith("#"):
            header.comments.append(s[1:].strip())
            continue
        if s.startswith("@"):
            if table_lines:
                raise RPLError(f"line {n}: header statement after the column row")
            key, sep, val = s[1:].partition(":")
            key, val = key.strip().lower(), val.strip()
            if not sep or not key:
                raise RPLError(f"line {n}: header statement must look like '@key: value'")
            if key in stated and key != "comment":
                raise RPLError(f"line {n}: header key {key!r} given twice")
            if key == "comment":
                header.comments.append(val)
            elif key.startswith("x-"):
                header.extra[key] = val
            elif key in _HEADER_KEYS:
                stated[key] = val
            else:
                raise RPLError(f"line {n}: unknown header key {key!r} (known: {', '.join(_HEADER_KEYS)}; own keys must start with 'x-')")
            continue
        table_lines.append((n, raw))
    lay = stated.get("layout", "")
    if lay:
        parts = lay.split()
        if len(parts) != 2 or parts[0] != LAYOUT_NAME or parts[1] != str(LAYOUT_VERSION):
            raise RPLError(f"layout {lay!r} is not '{LAYOUT_NAME} {LAYOUT_VERSION}' (this reader does not read ICPC Recommendation 11)")
    else:
        raise RPLError(f"missing '@layout: {LAYOUT_NAME} {LAYOUT_VERSION}' line (this reader does not read ICPC Recommendation 11)")
    for need in ("kp_unit", "depth_unit"):
        if need not in stated:
            raise RPLError(f"missing '@{need}:' statement; units are never guessed")
    kp_unit, depth_unit = stated["kp_unit"].lower(), stated["depth_unit"].lower()
    for u, table, what in ((kp_unit, KP_UNITS_KM, "kp_unit"), (depth_unit, DEPTH_UNITS_M, "depth_unit")):
        if u not in table:
            raise RPLError(f"@{what}: {u!r} is not one of {sorted(table)}")
    header.route_name = stated.get("route", "")
    header.datum = stated.get("datum", "")
    header.ellipsoid = stated.get("ellipsoid", "")
    style = stated.get("coordinates", "decimal").lower()
    if style not in ("decimal", "ddm"):
        raise RPLError(f"@coordinates: {style!r} must be 'decimal' or 'ddm'")
    if "utm" in stated:
        m = re.fullmatch(r"(\d{1,2})\s*([NSns])", stated["utm"].strip())
        if not m or not 1 <= int(m.group(1)) <= 60:
            raise RPLError(f"@utm: {stated['utm']!r} must look like '48N' (zone 1..60 and N or S)")
        header.utm_zone, header.utm_north = int(m.group(1)), m.group(2).upper() == "N"
    if not table_lines:
        raise RPLError("no column row found")
    block = "\n".join(t for _n, t in table_lines)
    delim = _sniff_delimiter(block)
    parsed = list(csv.reader(io.StringIO(block), delimiter=delim, skipinitialspace=True))
    # csv.reader skips nothing; table_lines contains no blank lines, so rows align with line numbers
    if len(parsed) != len(table_lines):
        raise RPLError("quoted field spans several lines; one record per line is required")
    titles = parsed[0]
    cols = _map_columns(titles, colmap, f"line {table_lines[0][0]}")
    for need in ("kp",):
        if need not in cols:
            raise RPLError("the column row has no KP column")
    if not (("lat" in cols and "lon" in cols) or ("easting" in cols and "northing" in cols)):
        raise RPLError("the column row needs Latitude and Longitude (or Easting and Northing)")
    rows = [(table_lines[i][0], parsed[i]) for i in range(1, len(parsed))]
    header_rec = _build_records(rows, cols, titles, header, kp_unit, depth_unit)
    return RoutePositionList(header, header_rec)


def read_rpl(path, colmap: Optional[Dict[str, str]] = None) -> RoutePositionList:
    """Read a ``sidescan-rpl`` text file (see module docstring); ``colmap`` maps our field names
    (kp, lat, lon, easting, northing, depth, event, remarks) to column titles used in the file."""
    return parse_rpl(_read_text(path), colmap)


# ---------------------------------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------------------------------
def _fmt(v: Optional[float], nd: int) -> str:
    return "" if v is None or not math.isfinite(v) else f"{v:.{nd}f}"


def _clean_line(s: str) -> str:
    return " ".join(str(s).split())


def format_rpl(rpl: RoutePositionList, kp_unit: str = "km", depth_unit: str = "m", coordinates: str = "decimal",
               include_en: bool = False, validate: bool = True) -> str:
    """The toolkit text layout as a string. Units are converted from the internal km / m.
    ``validate=True`` refuses a list with validation errors (:class:`RPLValidationError`).
    ``include_en`` adds Easting/Northing columns computed from the header's UTM zone."""
    if kp_unit not in KP_UNITS_KM or depth_unit not in DEPTH_UNITS_M:
        raise RPLError(f"unknown unit: KP {kp_unit!r} (one of {sorted(KP_UNITS_KM)}), depth {depth_unit!r} (one of {sorted(DEPTH_UNITS_M)})")
    if coordinates not in ("decimal", "ddm"):
        raise RPLError("coordinates must be 'decimal' or 'ddm'")
    if validate:
        rpl.require_valid()
    h = rpl.header
    if include_en and h.utm_zone is None:
        raise RPLError("include_en needs a header UTM zone")
    kf, df = KP_UNITS_KM[kp_unit], DEPTH_UNITS_M[depth_unit]
    kpnd = 3 if kp_unit == "m" else 6
    lines = [f"@layout: {LAYOUT_NAME} {LAYOUT_VERSION}"]
    if h.route_name:
        lines.append(f"@route: {_clean_line(h.route_name)}")
    if h.datum:
        lines.append(f"@datum: {_clean_line(h.datum)}")
    if h.ellipsoid:
        lines.append(f"@ellipsoid: {_clean_line(h.ellipsoid)}")
    lines += [f"@kp_unit: {kp_unit}", f"@depth_unit: {depth_unit}", f"@coordinates: {coordinates}"]
    if h.utm_zone is not None:
        lines.append(f"@utm: {h.utm_zone}{'N' if h.utm_north else 'S'}")
    for k, v in h.extra.items():
        lines.append(f"@{k}: {_clean_line(v)}")
    for c in h.comments:
        lines.append(f"@comment: {_clean_line(c)}")
    cols = ["KP", "Latitude", "Longitude"] + (["Easting", "Northing"] if include_en else []) + ["Depth", "Event", "Remarks"]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    proj = _g.utm_projection(h.utm_zone, h.utm_north, h.ellipsoid_obj()[0]) if include_en else None
    for r in rpl.records:
        row = [_fmt(None if r.kp is None else r.kp / kf, kpnd),
               format_coordinate(r.lat, "lat", coordinates), format_coordinate(r.lon, "lon", coordinates)]
        if include_en:
            E, N = proj.forward(r.lat, r.lon)
            row += [_fmt(float(E), 3), _fmt(float(N), 3)]
        row += [_fmt(None if r.depth_m is None else r.depth_m / df, 3), _clean_line(r.event), _clean_line(r.remarks)]
        w.writerow(row)
    return "\n".join(lines) + "\n" + buf.getvalue()


def _atomic_write(path, data: str) -> None:
    p = os.fspath(path)
    tmp = p + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            fh.write(data)
        os.replace(tmp, p)
    except OSError as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise RPLError(f"cannot write {p}: {e.strerror or e}") from None


def write_rpl(rpl: RoutePositionList, path, **kwargs) -> None:
    """Write the toolkit text layout (see :func:`format_rpl` for the options). The file is replaced atomically."""
    _atomic_write(path, format_rpl(rpl, **kwargs))


# ---------------------------------------------------------------------------------------------
# plain CSV (KP, lat, lon, depth)
# ---------------------------------------------------------------------------------------------
def from_csv(path, kp_unit: Optional[str] = None, depth_unit: Optional[str] = None, header: Optional[RPLHeader] = None,
             colmap: Optional[Dict[str, str]] = None, fill_kp: bool = False, kp_start: float = 0.0) -> RoutePositionList:
    """Read a plain CSV with a title row: KP, latitude, longitude and optionally depth, event, remarks, easting, northing.

    Column titles are matched by common names (``KP``, ``Chainage``, ``Lat``, ``Latitude``, ``Lon``, ``Long``,
    ``Depth`` ...; ``colmap`` adds your own). Delimiter (comma, semicolon, tab) is detected. Units: pass
    ``kp_unit`` / ``depth_unit`` (km, m, nm / m, ft, fm), or put a suffix in the title (``Depth (ft)``,
    ``KP_nm``); with neither, km and metres are assumed. If the file has no KP column and ``fill_kp`` is
    true, KP is computed from the geometry starting at ``kp_start``. Latitude and longitude may be decimal
    degrees or ``DD MM.mmm N`` text. Lines starting with ``#`` are skipped. Content is not validated here."""
    text = _read_text(path)
    lines = [(n, ln) for n, ln in enumerate(text.splitlines(), 1) if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise RPLError("the CSV file is empty")
    delim = _sniff_delimiter("\n".join(ln for _n, ln in lines))
    parsed = list(csv.reader(io.StringIO("\n".join(ln for _n, ln in lines)), delimiter=delim, skipinitialspace=True))
    if len(parsed) != len(lines):
        raise RPLError("quoted field spans several lines; one record per line is required")
    titles = parsed[0]
    cols = _map_columns(titles, colmap, f"line {lines[0][0]}")
    if "kp" not in cols and not fill_kp:
        raise RPLError("no KP column (pass fill_kp=True to compute KP from the geometry)")
    hdr = header or RPLHeader()
    if not (("lat" in cols and "lon" in cols) or ("easting" in cols and "northing" in cols)):
        raise RPLError("need Latitude and Longitude columns (or Easting and Northing)")
    kp_added = "kp" not in cols
    if kp_added:
        cols = dict(cols)
        cols["kp"] = len(titles)
        titles = list(titles) + ["KP"]
    rows = [(lines[i][0], parsed[i]) for i in range(1, len(parsed))]
    recs = _build_records(rows, cols, titles, hdr, kp_unit, depth_unit)
    rpl = RoutePositionList(hdr, recs)
    if kp_added:
        rpl.recompute_kp(kp_start)
    return rpl


def to_csv(rpl: RoutePositionList, path, depth_unit: str = "m", kp_unit: str = "km", include_events: bool = False) -> None:
    """Write a plain CSV with the title row ``KP,Latitude,Longitude,Depth`` (``Event,Remarks`` added when
    ``include_events`` is true or any record has one). No header block: units are in the titles
    (``KP_km`` is not used; the defaults km and metres are what :func:`from_csv` assumes without a suffix, and a
    non-default unit is written as ``KP (nm)`` / ``Depth (ft)`` so it reads back correctly)."""
    if kp_unit not in KP_UNITS_KM or depth_unit not in DEPTH_UNITS_M:
        raise RPLError("unknown unit")
    rpl.require_valid()
    kf, df = KP_UNITS_KM[kp_unit], DEPTH_UNITS_M[depth_unit]
    ev = include_events or any(r.event or r.remarks for r in rpl.records)
    kt = "KP" if kp_unit == "km" else f"KP ({kp_unit})"
    dt = "Depth" if depth_unit == "m" else f"Depth ({depth_unit})"
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([kt, "Latitude", "Longitude", dt] + (["Event", "Remarks"] if ev else []))
    for r in rpl.records:
        row = [_fmt(r.kp / kf, 6), f"{r.lat:.9f}", f"{r.lon:.9f}", _fmt(None if r.depth_m is None else r.depth_m / df, 3)]
        if ev:
            row += [_clean_line(r.event), _clean_line(r.remarks)]
        w.writerow(row)
    _atomic_write(path, buf.getvalue())
