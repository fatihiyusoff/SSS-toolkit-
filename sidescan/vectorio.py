"""Vector interchange: contacts, track / route lines and areas to and from GIS and other survey software.

No GUI code is imported here; the module is plain Python (standard library, plus numpy / sidescan.geo only when a UTM
conversion is asked for).

Feature model
-------------
A :class:`FeatureCollection` holds :class:`Feature` objects (one :class:`Geometry`, a dictionary of properties and an optional id)
and a CRS tag. The CRS tag is a plain string: ``"EPSG:4326"`` (longitude / latitude, WGS84), ``"EPSG:32648"`` (UTM 48N, metres,
easting / northing) or any other text such as a WKT string. Positions are always stored ``(x, y)`` or ``(x, y, z)`` with x =
longitude / easting and y = latitude / northing, whatever the file format or its CRS says about axis order.

Formats (read and write)
------------------------
========== ===================================================================================================
GeoJSON    RFC 7946 (lon / lat). Exterior rings counter-clockwise, holes clockwise.
CSV / XYZ  delimiter and header found automatically; lat / lon as decimal degrees or degrees-decimal-minutes, or E / N.
GPX 1.1    waypoints, routes, tracks (no polygons: a GPX file cannot hold an area).
KML 2.2    placemarks with ExtendedData, lines, polygons with holes; KMZ (zip) as well.
Shapefile  .shp .shx .dbf .prj .cpg, points / polylines / polygons (outer rings clockwise, holes counter-clockwise).
DXF R12    ASCII: points, polylines, closed polygons, layers, text labels. DXF holds no attributes and no CRS.
GeoPackage .gpkg (OGC, via sqlite3), simple features with the standard geometry blob.
========== ===================================================================================================

Everything that is read from a file is treated as untrusted: XML with a DOCTYPE / ENTITY declaration is refused, the dBase and
shapefile readers check their lengths, and SQL identifiers read from a GeoPackage are quoted.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as _dt
import json
import math
import os
import re
import sqlite3
import struct
import warnings
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

WGS84 = "EPSG:4326"
GEOM_TYPES = ("Point", "LineString", "Polygon", "MultiPoint", "MultiLineString", "MultiPolygon")
_FAMILY = {"Point": "point", "MultiPoint": "point", "LineString": "line", "MultiLineString": "line", "Polygon": "polygon",
           "MultiPolygon": "polygon"}


class VectorError(ValueError):
    """A file or a feature collection that cannot be read or written in the requested format."""


class VectorWarning(UserWarning):
    """Something was changed or dropped to fit a format (a dBase name cut to 10 characters, a polygon left out of a GPX file...)."""


def _warn(msg: str) -> None:
    warnings.warn(msg, VectorWarning, stacklevel=3)


# ----------------------------------------------------------------------------------------
# the feature model
# ----------------------------------------------------------------------------------------
@dataclass
class Geometry:
    """``type`` is one of :data:`GEOM_TYPES`; ``coordinates`` nest as in GeoJSON: a Point is ``(x, y[, z])``, a LineString a list of
    positions, a Polygon a list of rings (the first is the exterior, the others are holes, each ring closed), and the Multi types a
    list of those."""
    type: str
    coordinates: Any

    def __post_init__(self):
        if self.type not in GEOM_TYPES:
            raise VectorError(f"unsupported geometry type {self.type!r}")

    @property
    def family(self) -> str:
        return _FAMILY[self.type]

    def positions(self) -> Iterator[tuple]:
        """Every vertex, flat."""
        return _iter_positions(self.type, self.coordinates)

    def parts(self) -> List["Geometry"]:
        """The single-part geometries (a Multi type gives its members, a single type gives itself)."""
        if self.type == "MultiPoint":
            return [Geometry("Point", p) for p in self.coordinates]
        if self.type == "MultiLineString":
            return [Geometry("LineString", p) for p in self.coordinates]
        if self.type == "MultiPolygon":
            return [Geometry("Polygon", p) for p in self.coordinates]
        return [self]


def point(x: float, y: float, z: Optional[float] = None) -> Geometry:
    return Geometry("Point", (x, y) if z is None else (x, y, z))


def linestring(positions: Sequence[Sequence[float]]) -> Geometry:
    return Geometry("LineString", [tuple(p) for p in positions])


def polygon(exterior: Sequence[Sequence[float]], *holes: Sequence[Sequence[float]]) -> Geometry:
    """A polygon; rings are closed automatically (a ring whose last position differs from its first gets the first appended)."""
    return Geometry("Polygon", [close_ring(r) for r in (exterior,) + holes])


def _iter_positions(t: str, c) -> Iterator[tuple]:
    if c is None:
        return
    if t == "Point":
        yield tuple(c)
    elif t in ("LineString", "MultiPoint"):
        for p in c:
            yield tuple(p)
    elif t in ("Polygon", "MultiLineString"):
        for r in c:
            for p in r:
                yield tuple(p)
    elif t == "MultiPolygon":
        for poly in c:
            for r in poly:
                for p in r:
                    yield tuple(p)


@dataclass
class Feature:
    geometry: Optional[Geometry]
    properties: Dict[str, Any] = field(default_factory=dict)
    id: Any = None


@dataclass
class FeatureCollection:
    """Features plus the CRS tag they share (``""`` = unknown)."""
    features: List[Feature] = field(default_factory=list)
    crs: str = WGS84
    name: str = ""

    def __len__(self) -> int:
        return len(self.features)

    def __iter__(self):
        return iter(self.features)

    def add(self, geometry: Optional[Geometry], properties: Optional[dict] = None, id=None) -> Feature:
        f = Feature(geometry, dict(properties or {}), id)
        self.features.append(f)
        return f

    @property
    def geographic(self) -> bool:
        return is_geographic(self.crs)

    def property_keys(self) -> List[str]:
        """Property names in order of first appearance."""
        seen: Dict[str, None] = {}
        for f in self.features:
            for k in f.properties:
                seen.setdefault(k, None)
        return list(seen)

    def bounds(self) -> Optional[Tuple[float, float, float, float]]:
        """(xmin, ymin, xmax, ymax) over the finite vertices, or None when there are none."""
        xs, ys = [], []
        for f in self.features:
            if f.geometry is not None:
                for p in f.geometry.positions():
                    if len(p) >= 2 and math.isfinite(p[0]) and math.isfinite(p[1]):
                        xs.append(p[0])
                        ys.append(p[1])
        return (min(xs), min(ys), max(xs), max(ys)) if xs else None

    def families(self) -> List[str]:
        return sorted({f.geometry.family for f in self.features if f.geometry is not None})


# ----------------------------------------------------------------------------------------
# CRS tags
# ----------------------------------------------------------------------------------------
_GEOGRAPHIC_EPSG = {4326, 4979, 4258, 4269, 4283, 4742, 4612, 4019, 4617}  # a few common ones; others are told by their WKT text


def epsg_of(crs: str) -> Optional[int]:
    """The EPSG code in a CRS tag (``EPSG:4326``, ``urn:ogc:def:crs:EPSG::32648``, or the last AUTHORITY of a WKT), else None."""
    if not crs:
        return None
    m = re.fullmatch(r"\s*(?:EPSG|epsg)\s*:\s*(\d+)\s*", crs) or re.search(r"crs:EPSG:[0-9.]*:(\d+)\s*$", crs)
    if m:
        return int(m.group(1))
    m = re.findall(r'AUTHORITY\["EPSG","(\d+)"\]', crs)
    if m and re.match(r"\s*(GEOGCS|PROJCS|GEOGCRS|PROJCRS)", crs):
        return int(m[-1])
    return None


def is_wgs84(crs: str) -> bool:
    if not crs:
        return False
    if epsg_of(crs) in (4326, 4979) or re.search(r"CRS84|OGC:1\.3:CRS84", crs):
        return True
    return bool(re.match(r'\s*GEOGCS\["(GCS_)?WGS[_ ]?(19)?84"', crs))


def is_geographic(crs: str) -> bool:
    if not crs:
        return False
    e = epsg_of(crs)
    if e is not None and (e in _GEOGRAPHIC_EPSG):
        return True
    if is_wgs84(crs):
        return True
    return bool(re.match(r"\s*(GEOGCS|GEOGCRS|GEODCRS)", crs))


def utm_of(crs: str) -> Optional[Tuple[int, bool]]:
    """(zone, north) when the tag is WGS84 UTM (EPSG 326xx / 327xx or an ESRI 'WGS_1984_UTM_Zone_48N' name), else None."""
    e = epsg_of(crs)
    if e is not None and (32601 <= e <= 32660 or 32701 <= e <= 32760):
        return e % 100, e < 32700
    m = re.search(r'WGS[_ ]?(?:19)?84[_ /]*UTM[_ ]*zone[_ ]*(\d{1,2})\s*([NS])', crs or "", re.I)
    if m and 1 <= int(m.group(1)) <= 60:
        return int(m.group(1)), m.group(2).upper() == "N"
    return None


def utm_crs(zone: int, north: bool = True) -> str:
    return f"EPSG:{(32600 if north else 32700) + int(zone)}"


_ESRI_GEOGCS = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
                'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')


def esri_wkt(crs: str) -> Optional[str]:
    """ESRI-style WKT for a .prj file when the tag is WGS84 or WGS84 UTM (or already WKT text); None when it cannot be written."""
    if is_wgs84(crs) and epsg_of(crs) in (4326, None) and not crs.lstrip().startswith("GEOGCS"):
        return _ESRI_GEOGCS
    if crs.lstrip().startswith(("GEOGCS", "PROJCS")):
        return crs.strip()
    u = utm_of(crs)
    if u:
        zone, north = u
        return (f'PROJCS["WGS_1984_UTM_Zone_{zone}{"N" if north else "S"}",{_ESRI_GEOGCS},PROJECTION["Transverse_Mercator"],'
                f'PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",{0.0 if north else 10000000.0}],'
                f'PARAMETER["Central_Meridian",{(zone - 1) * 6 - 180 + 3}.0],PARAMETER["Scale_Factor",0.9996],'
                f'PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]')
    return None


def crs_from_wkt(wkt: str) -> str:
    """A CRS tag from the text of a .prj: WGS84 and WGS84 UTM become EPSG codes, a WKT with an EPSG AUTHORITY becomes that code,
    anything else is kept as the WKT text."""
    w = wkt.strip()
    if not w:
        return ""
    if utm_of(w):
        return utm_crs(*utm_of(w))
    if w.startswith("GEOGCS") and re.match(r'GEOGCS\["(GCS_WGS_1984|WGS 84|WGS84)"', w):
        return WGS84
    e = epsg_of(w)
    return f"EPSG:{e}" if e else w


def to_wgs84(fc: FeatureCollection) -> FeatureCollection:
    """The collection in lon / lat WGS84: itself when it already is, converted when the tag is WGS84 UTM, else VectorError."""
    if is_wgs84(fc.crs):
        return fc
    u = utm_of(fc.crs)
    if not u:
        raise VectorError(f"cannot convert CRS {fc.crs[:60]!r} to WGS84 here: only WGS84 UTM (EPSG 326xx / 327xx) is supported")
    from .geo import utm_to_latlon

    zone, north = u

    def conv(p):
        la, lo = utm_to_latlon([p[0]], [p[1]], zone, north)
        return (float(lo[0]), float(la[0])) + tuple(p[2:])

    return _map_collection(fc, conv, WGS84)


def to_utm(fc: FeatureCollection, zone: Optional[int] = None, north: Optional[bool] = None) -> FeatureCollection:
    """The collection in WGS84 UTM metres (zone and hemisphere from the median position unless given)."""
    if utm_of(fc.crs) and zone is None:
        return fc
    src = to_wgs84(fc)
    from .geo import latlon_to_utm
    import numpy as np

    pts = [p for f in src.features if f.geometry for p in f.geometry.positions()]
    if not pts:
        return FeatureCollection([], utm_crs(zone or 1, True if north is None else north), fc.name)
    if zone is None:
        _e, _n, zone, north = latlon_to_utm(np.array([p[1] for p in pts]), np.array([p[0] for p in pts]), None, north)
    elif north is None:
        north = float(np.median([p[1] for p in pts])) >= 0

    def conv(p):
        e, n, _z, _h = latlon_to_utm(np.array([p[1]]), np.array([p[0]]), zone, north)
        return (float(e[0]), float(n[0])) + tuple(p[2:])

    return _map_collection(src, conv, utm_crs(zone, north))


def _map_collection(fc: FeatureCollection, fn: Callable[[tuple], tuple], crs: str) -> FeatureCollection:
    def mp(t, c):
        if t == "Point":
            return fn(tuple(c))
        if t in ("LineString", "MultiPoint"):
            return [fn(tuple(p)) for p in c]
        if t in ("Polygon", "MultiLineString"):
            return [[fn(tuple(p)) for p in r] for r in c]
        return [[[fn(tuple(p)) for p in r] for r in poly] for poly in c]

    out = FeatureCollection([], crs, fc.name)
    for f in fc.features:
        g = Geometry(f.geometry.type, mp(f.geometry.type, f.geometry.coordinates)) if f.geometry else None
        out.features.append(Feature(g, dict(f.properties), f.id))
    return out


# ----------------------------------------------------------------------------------------
# ring helpers
# ----------------------------------------------------------------------------------------
def close_ring(ring: Sequence[Sequence[float]]) -> List[tuple]:
    r = [tuple(p) for p in ring]
    if r and r[0] != r[-1]:
        r.append(r[0])
    return r


def ring_area(ring: Sequence[Sequence[float]]) -> float:
    """Signed area by the shoelace formula: positive for a counter-clockwise ring, negative for a clockwise one."""
    a = 0.0
    n = len(ring)
    for i in range(n - 1 if n and tuple(ring[0][:2]) == tuple(ring[-1][:2]) else n):
        x1, y1 = ring[i][0], ring[i][1]
        x2, y2 = ring[(i + 1) % n][0], ring[(i + 1) % n][1]
        a += x1 * y2 - x2 * y1
    return a / 2.0


def orient_ring(ring, ccw: bool) -> List[tuple]:
    r = close_ring(ring)
    return r if (ring_area(r) >= 0) == ccw else r[::-1]


def orient_polygon(rings, exterior_ccw: bool) -> List[List[tuple]]:
    """Rings of one polygon with the exterior wound ``exterior_ccw`` and the holes the other way."""
    return [orient_ring(r, exterior_ccw if i == 0 else not exterior_ccw) for i, r in enumerate(rings)]


def point_in_ring(x: float, y: float, ring) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = ring[i][0], ring[i][1], ring[j][0], ring[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


# ----------------------------------------------------------------------------------------
# angles: decimal degrees, degrees-decimal-minutes, degrees-minutes-seconds
# ----------------------------------------------------------------------------------------
_NUM = r"\d+(?:[.,]\d+)?|[.,]\d+"


def parse_angle(text, axis: str = "lat") -> float:
    """Decimal degrees from ``12.5``, ``-3.1187``, ``3 07.12 N``, ``N 3 7.12``, ``3°07.12'N``, ``3:7:7.2S``, ``103 49 30.5 E``. A
    hemisphere letter S / W (before or after) makes it negative. ``axis`` ("lat" / "lon") only limits the minutes and degrees checked.
    Raises ValueError for anything else."""
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip().replace("′", "'").replace("″", '"').replace("´", "'").replace("’", "'")
    if not s:
        raise ValueError("empty angle")
    sign = 1.0
    m = re.match(r"^([NSEWnsew])\s*(.+)$", s)
    hemi = None
    if m:
        hemi, s = m.group(1).upper(), m.group(2)
    else:
        m = re.match(r"^(.+?)\s*([NSEWnsew])$", s)
        if m:
            s, hemi = m.group(1), m.group(2).upper()
    if hemi in ("S", "W"):
        sign = -1.0
    s = s.strip()
    if s.startswith("-"):
        sign = -sign
        s = s[1:].strip()
    elif s.startswith("+"):
        s = s[1:].strip()
    s = s.replace("°", " ").replace("'", " ").replace('"', " ").replace(":", " ").replace("d", " ").replace("m", " ")
    parts = s.split()
    if not parts or len(parts) > 3 or not all(re.fullmatch(_NUM, p) for p in parts):
        raise ValueError(f"cannot read {text!r} as an angle")
    v = [float(p.replace(",", ".")) for p in parts]
    if len(v) > 1 and (v[1] >= 60 or (len(v) == 3 and (v[2] >= 60 or v[1] != int(v[1])))):
        raise ValueError(f"minutes / seconds out of range in {text!r}")
    if len(v) > 1 and v[0] != int(v[0]):
        raise ValueError(f"fractional degrees with minutes in {text!r}")
    deg = v[0] + (v[1] / 60.0 if len(v) > 1 else 0.0) + (v[2] / 3600.0 if len(v) > 2 else 0.0)
    return sign * deg


def format_ddm(value: float, axis: str = "lat", decimals: int = 4) -> str:
    """Degrees-decimal-minutes with a hemisphere letter, e.g. ``3° 07.1234' N``."""
    hemi = ("N" if value >= 0 else "S") if axis == "lat" else ("E" if value >= 0 else "W")
    v = abs(float(value))
    d = int(v)
    mins = round((v - d) * 60.0, decimals)
    if mins >= 60.0:
        d, mins = d + 1, 0.0
    return f"{d}° {mins:0{decimals + 3}.{decimals}f}' {hemi}"


def format_dms(value: float, axis: str = "lat", decimals: int = 2) -> str:
    hemi = ("N" if value >= 0 else "S") if axis == "lat" else ("E" if value >= 0 else "W")
    v = abs(float(value))
    d = int(v)
    m = int((v - d) * 60.0)
    s = round((v - d - m / 60.0) * 3600.0, decimals)
    if s >= 60.0:
        s, m = 0.0, m + 1
    if m >= 60:
        m, d = 0, d + 1
    return f"{d}° {m:02d}' {s:0{decimals + 3}.{decimals}f}\" {hemi}"


# ----------------------------------------------------------------------------------------
# small shared helpers (numbers, text, files, XML)
# ----------------------------------------------------------------------------------------
def _fmt(v: float, nd: int = 9) -> str:
    s = f"{float(v):.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


_XML_BAD = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f￾￿]")


def _xml_text(v) -> str:
    return _XML_BAD.sub("", "" if v is None else str(v))


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _json_safe(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (_dt.datetime, _dt.date)):
        return v.isoformat()
    if isinstance(v, dict):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return v


def _read_text(path: str) -> str:
    with open(path, "rb") as fh:
        data = fh.read()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _parse_xml(data: Union[bytes, str]) -> ET.Element:
    """Parse XML from outside; a DOCTYPE or ENTITY declaration (entity-expansion tricks) is refused."""
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    head = raw.upper()
    if b"<!DOCTYPE" in head or b"<!ENTITY" in head:
        raise VectorError("XML with a DOCTYPE or ENTITY declaration is refused")
    try:
        return ET.fromstring(raw)
    except ET.ParseError as e:
        raise VectorError(f"not well-formed XML: {e}") from None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _need_wgs84(fc: FeatureCollection, what: str) -> FeatureCollection:
    if is_wgs84(fc.crs):
        return fc
    if utm_of(fc.crs):
        raise VectorError(f"{what} holds lon / lat WGS84: the collection is in {fc.crs}; use to_wgs84() first")
    raise VectorError(f"{what} holds lon / lat WGS84 but the collection CRS is {fc.crs[:40]!r}; reproject, or relabel fc.crs if it is "
                      "really WGS84")


def _iso_time(v) -> Optional[str]:
    """ISO 8601 UTC text (``2026-01-02T03:04:05Z``) from epoch seconds, a datetime or a ``YYYY-MM-DD HH:MM:SS`` string."""
    try:
        if isinstance(v, _dt.datetime):
            d = v if v.tzinfo else v.replace(tzinfo=_dt.timezone.utc)
            return d.astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if _is_num(v):
            return _dt.datetime.fromtimestamp(float(v), _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        s = str(v).strip()
        if not s:
            return None
        s2 = s.replace(" ", "T", 1) if re.match(r"\d{4}-\d{2}-\d{2} \d", s) else s
        d = _dt.datetime.fromisoformat(s2.replace("Z", "+00:00"))
        return _iso_time(d)
    except (ValueError, OverflowError, OSError):
        return None


def _set_ext(path: str, ext: str) -> str:
    return os.path.splitext(path)[0] + ext


# ----------------------------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------------------------
@dataclass
class Issue:
    level: str  # "error" (the file would be wrong or refused by other software) or "warning" (probably wrong)
    code: str
    message: str
    feature: Optional[int] = None  # index in the collection; None for the whole collection

    def __str__(self) -> str:
        return f"{self.level} {self.code}" + (f" [feature {self.feature}]" if self.feature is not None else "") + f": {self.message}"


def validate(fc: FeatureCollection, expected_bounds: Optional[Tuple[float, float, float, float]] = None) -> List[Issue]:
    """Look for what makes a vector file wrong. Codes: ``nan`` (NaN / infinite coordinate), ``empty`` (no geometry, a line with fewer
    than 2 positions, a ring with fewer than 4), ``unclosed_ring``, ``zero_area``, ``hole_outside``, ``lat_range`` / ``lon_range``
    (outside +-90 / +-180), ``lon_0_360`` (longitude above 180 but below 360), ``axis_swapped`` (latitude and longitude look
    exchanged), ``antimeridian`` (a segment jumps by more than 180 degrees of longitude), ``dup_vertex`` (repeated consecutive vertex
    in a line), ``crs_unknown``, ``crs_mismatch`` (coordinates look like degrees under a projected CRS, or like metres under a
    geographic one) and ``utm_range`` (UTM easting outside 100 000 - 900 000 m, possibly E and N exchanged).

    ``expected_bounds`` = (lon_min, lat_min, lon_max, lat_max) of where the data should be, e.g. the survey area; when the data
    falls outside it but fits once x and y are exchanged, ``axis_swapped`` is reported. Self-intersections are not checked."""
    out: List[Issue] = []
    if not fc.crs:
        out.append(Issue("warning", "crs_unknown", "the collection has no CRS tag"))
    geo = fc.geographic
    xs_all: List[float] = []
    ys_all: List[float] = []
    for i, f in enumerate(fc.features):
        g = f.geometry
        if g is None:
            out.append(Issue("warning", "empty", "feature has no geometry", i))
            continue
        bad = False
        for p in g.positions():
            if len(p) < 2 or not all(math.isfinite(v) for v in p):
                bad = True
                break
        if bad:
            out.append(Issue("error", "nan", "a coordinate is NaN, infinite or missing", i))
            continue
        for p in g.positions():
            xs_all.append(p[0])
            ys_all.append(p[1])
        for part in g.parts():
            c = part.coordinates
            if part.type == "LineString":
                if len(c) < 2:
                    out.append(Issue("error", "empty", "a line needs at least 2 positions", i))
                elif any(tuple(a[:2]) == tuple(b[:2]) for a, b in zip(c, c[1:])):
                    out.append(Issue("warning", "dup_vertex", "a line repeats a vertex", i))
                if geo and any(abs(a[0] - b[0]) > 180.0 for a, b in zip(c, c[1:])):
                    out.append(Issue("warning", "antimeridian", "a segment jumps more than 180 degrees of longitude", i))
            elif part.type == "Polygon":
                for k, r in enumerate(c):
                    if len(r) < 4:
                        out.append(Issue("error", "empty", f"ring {k} has fewer than 4 positions", i))
                    elif tuple(r[0]) != tuple(r[-1]):
                        out.append(Issue("error", "unclosed_ring", f"ring {k} does not end where it starts", i))
                    elif ring_area(r) == 0.0:
                        out.append(Issue("warning", "zero_area", f"ring {k} has no area", i))
                    elif k > 0 and not point_in_ring(r[0][0], r[0][1], c[0]) and not any(tuple(r[0][:2]) == tuple(q[:2]) for q in c[0]):
                        out.append(Issue("warning", "hole_outside", f"hole {k} lies outside the exterior ring", i))
    if xs_all:
        xmin, xmax, ymin, ymax = min(xs_all), max(xs_all), min(ys_all), max(ys_all)
        if geo:
            if ymin < -90.0 or ymax > 90.0:
                if xmax <= 90.0 and xmin >= -90.0:
                    out.append(Issue("error", "axis_swapped", f"latitude reaches {ymax if ymax > 90 else ymin:g} but longitude stays within "
                                                              "+-90: latitude and longitude are probably exchanged"))
                else:
                    out.append(Issue("error", "lat_range", f"latitude outside +-90 ({ymin:g} .. {ymax:g})"))
            if xmin < -180.0 or xmax > 360.0 or (xmax > 180.0 and xmin < 0.0):
                out.append(Issue("error", "lon_range", f"longitude outside the range -180 .. 180 ({xmin:g} .. {xmax:g})"))
            elif xmax > 180.0:
                out.append(Issue("warning", "lon_0_360", "longitude above 180: a 0 .. 360 convention, not -180 .. 180"))
            if expected_bounds:
                x0, y0, x1, y1 = expected_bounds
                inside = lambda a, b, c, d: x0 <= a and c <= x1 and y0 <= b and d <= y1  # noqa: E731
                if not inside(xmin, ymin, xmax, ymax) and inside(ymin, xmin, ymax, xmax):
                    out.append(Issue("error", "axis_swapped", "the data lies outside the expected area but inside it with x and y "
                                                              "exchanged: latitude and longitude are probably in the wrong order"))
        elif fc.crs:
            if xmax <= 360.0 and xmin >= -360.0 and ymin >= -90.0 and ymax <= 90.0 and (xmax - xmin) < 20.0 and (ymax - ymin) < 20.0:
                out.append(Issue("warning", "crs_mismatch", f"the CRS is {fc.crs[:30]!r} (projected) but the values look like degrees"))
            if utm_of(fc.crs) and (xmin < 100000.0 or xmax > 900000.0):
                swapped = ymin >= 100000.0 and ymax <= 900000.0
                out.append(Issue("warning", "utm_range", "UTM easting outside 100 000 .. 900 000 m"
                                 + ("; northing fits an easting, so E and N are probably exchanged" if swapped else "")))
    return out


# ----------------------------------------------------------------------------------------
# GeoJSON (RFC 7946)
# ----------------------------------------------------------------------------------------
def _gj_coords(g: Geometry, precision: Optional[int]):
    def rp(p):
        t = tuple(p)
        if not all(math.isfinite(v) for v in t):
            raise VectorError("GeoJSON cannot hold NaN or infinite coordinates")
        return [round(v, precision) for v in t] if precision is not None else list(t)

    t, c = g.type, g.coordinates
    if t == "Point":
        return rp(c)
    if t in ("LineString", "MultiPoint"):
        return [rp(p) for p in c]
    if t == "Polygon":
        return [[rp(p) for p in r] for r in orient_polygon(c, True)]
    if t == "MultiLineString":
        return [[rp(p) for p in r] for r in c]
    return [[[rp(p) for p in r] for r in orient_polygon(poly, True)] for poly in c]


def to_geojson_dict(fc: FeatureCollection, precision: Optional[int] = 9, bbox: bool = True, legacy_crs: bool = False) -> dict:
    """A GeoJSON FeatureCollection as a dict. RFC 7946 is WGS84 lon / lat only: other CRS raise VectorError unless ``legacy_crs`` is
    set, which adds the pre-2016 ``crs`` member (read by GDAL / QGIS, but not part of RFC 7946) when the CRS has an EPSG code."""
    legacy = None
    if not is_wgs84(fc.crs):
        e = epsg_of(fc.crs)
        if legacy_crs and e:
            legacy = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{e}"}}
        else:
            _need_wgs84(fc, "RFC 7946 GeoJSON")
    feats = []
    for f in fc.features:
        d: Dict[str, Any] = {"type": "Feature"}
        if f.id is not None:
            d["id"] = f.id
        d["geometry"] = ({"type": f.geometry.type, "coordinates": _gj_coords(f.geometry, precision)} if f.geometry else None)
        d["properties"] = _json_safe(dict(f.properties))
        feats.append(d)
    out: Dict[str, Any] = {"type": "FeatureCollection"}
    if fc.name:
        out["name"] = fc.name
    if legacy:
        out["crs"] = legacy
    b = fc.bounds()
    if bbox and b and not legacy:
        out["bbox"] = [round(v, precision) if precision is not None else v for v in b]
    out["features"] = feats
    return out


def write_geojson(fc: FeatureCollection, path: str, precision: Optional[int] = 9, indent: Optional[int] = None, bbox: bool = True,
                  legacy_crs: bool = False) -> str:
    d = to_geojson_dict(fc, precision, bbox, legacy_crs)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(d, fh, indent=indent, ensure_ascii=False, allow_nan=False)
    return path


def _geom_from_gj(g) -> Optional[Geometry]:
    if g is None:
        return None
    if not isinstance(g, dict) or "type" not in g:
        raise VectorError("a GeoJSON geometry needs a type")
    t = g["type"]
    if t == "GeometryCollection":
        raise VectorError("GeometryCollection is not supported")
    if t not in GEOM_TYPES:
        raise VectorError(f"unknown GeoJSON geometry type {t!r}")
    c = g.get("coordinates")
    if c is None:
        return Geometry(t, [] if t != "Point" else ())

    def pos(p):
        if not isinstance(p, (list, tuple)) or len(p) < 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p):
            raise VectorError(f"bad GeoJSON position {p!r}")
        return tuple(float(v) for v in p[:3])

    if t == "Point":
        return Geometry(t, pos(c))
    if t in ("LineString", "MultiPoint"):
        return Geometry(t, [pos(p) for p in c])
    if t in ("Polygon", "MultiLineString"):
        return Geometry(t, [[pos(p) for p in r] for r in c])
    return Geometry(t, [[[pos(p) for p in r] for r in poly] for poly in c])


def from_geojson_dict(d: dict, name: str = "") -> FeatureCollection:
    """A FeatureCollection, a single Feature or a bare geometry. The CRS is WGS84 unless a legacy ``crs`` member names another."""
    if not isinstance(d, dict):
        raise VectorError("GeoJSON must be an object")
    crs = WGS84
    cm = d.get("crs")
    if isinstance(cm, dict) and isinstance(cm.get("properties"), dict) and cm["properties"].get("name"):
        n = str(cm["properties"]["name"])
        e = epsg_of(n)
        crs = WGS84 if (re.search(r"CRS84", n) or e == 4326) else (f"EPSG:{e}" if e else n)
    t = d.get("type")
    if t == "FeatureCollection":
        items = d.get("features")
        if not isinstance(items, list):
            raise VectorError("FeatureCollection without a features list")
    elif t == "Feature":
        items = [d]
    elif t in GEOM_TYPES or t == "GeometryCollection":
        items = [{"type": "Feature", "geometry": d, "properties": {}}]
    else:
        raise VectorError(f"not GeoJSON (type {t!r})")
    fc = FeatureCollection([], crs, str(d.get("name", name) or name))
    for it in items:
        if not isinstance(it, dict) or it.get("type") != "Feature":
            raise VectorError("a FeatureCollection may hold only Features")
        g = it.get("geometry")
        props = it.get("properties")
        props = dict(props) if isinstance(props, dict) else {}
        if isinstance(g, dict) and g.get("type") == "GeometryCollection":
            for sub in g.get("geometries") or []:
                fc.features.append(Feature(_geom_from_gj(sub), dict(props), it.get("id")))
            continue
        fc.features.append(Feature(_geom_from_gj(g), props, it.get("id")))
    return fc


def read_geojson(path_or_text: str) -> FeatureCollection:
    """Read a GeoJSON file (or, if the argument starts with ``{``, the JSON text itself)."""
    s = path_or_text
    if not s.lstrip().startswith("{"):
        s = _read_text(path_or_text)
    try:
        d = json.loads(s)
    except ValueError as e:
        raise VectorError(f"not valid JSON: {e}") from None
    return from_geojson_dict(d, os.path.splitext(os.path.basename(path_or_text))[0] if not path_or_text.lstrip().startswith("{") else "")


# ----------------------------------------------------------------------------------------
# CSV / XYZ point lists
# ----------------------------------------------------------------------------------------
def detect_delimiter(lines: Sequence[str]) -> str:
    """The delimiter of a text table: one of ``, ; \\t |`` or a space (meaning runs of white space). Chosen as the candidate that
    splits most of the sample lines into the same number (> 1) of fields."""
    sample = [ln for ln in lines if ln.strip() and not ln.lstrip().startswith(("#", "//"))][:30]
    if not sample:
        return ","
    best, best_score = ",", 0.0
    for d in (",", ";", "\t", "|", " "):
        counts = [len(ln.split()) if d == " " else len(next(csv.reader([ln], delimiter=d))) for ln in sample]
        top = max(set(counts), key=counts.count)
        if top < 2:
            continue
        score = counts.count(top) / len(counts) * 10 + min(top, 20) / 100.0 - (0.5 if d == " " else 0.0)
        if score > best_score:
            best, best_score = d, score
    return best


def _norm_header(h: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(h).lower()).split())


_LAT_NAMES = {"lat", "latitude", "lati", "y lat", "latitude deg", "lat dd", "lat ddm", "lat dms", "lat deg"}
_LON_NAMES = {"lon", "long", "longitude", "lng", "longi", "lon dd", "lon ddm", "lon dms", "lon deg", "x lon"}
_E_NAMES = {"easting", "east", "e", "x", "x easting", "eastings", "x coordinate"}
_N_NAMES = {"northing", "north", "n", "y", "y northing", "northings", "y coordinate"}
_Z_NAMES = {"z", "depth", "height", "elevation", "alt", "altitude", "ele"}
_NAME_NAMES = {"name", "id", "contact id", "target", "point", "label", "wpt", "waypoint", "station"}


def detect_columns(header: Sequence[str]) -> Dict[str, int]:
    """Which column is what, from the header names: ``{"x": i, "y": j, "kind": ..., "z": k, "name": m}`` (indexes; ``kind`` is
    "geographic" when latitude / longitude columns were found, "projected" for easting / northing). Empty dict if no position."""
    norm = [_norm_header(h) for h in header]

    def find(names, prefix=()):
        for i, n in enumerate(norm):
            if n in names:
                return i
        for i, n in enumerate(norm):
            if any(n.startswith(p) for p in prefix):
                return i
        return None

    la = find(_LAT_NAMES, ("lat ", "latitude"))
    lo = find(_LON_NAMES, ("lon ", "long ", "longitude"))
    out: Dict[str, Any] = {}
    if la is not None and lo is not None and la != lo:
        out.update(x=lo, y=la, kind="geographic")
    else:
        e = find(_E_NAMES, ("easting", "x ")) 
        n = find(_N_NAMES, ("northing", "y "))
        if e is None or n is None or e == n:
            return {}
        out.update(x=e, y=n, kind="projected")
    used = {out["x"], out["y"]}
    z = next((i for i, n in enumerate(norm) if n in _Z_NAMES and i not in used), None)
    if z is not None:
        out["z"] = z
    nm = next((i for i, n in enumerate(norm) if n in _NAME_NAMES and i not in used), None)
    if nm is not None:
        out["name"] = nm
    return out


def _to_float(s: str, decimal: str = ".") -> float:
    t = s.strip()
    if decimal == ",":
        t = t.replace(".", "").replace(",", ".") if re.search(r"\d\.\d{3},", t) else t.replace(",", ".")
    return float(t)


def _convert_column(vals: List[str], decimal: str) -> List[Any]:
    """A column of text as numbers when every non-empty cell is one (and no cell has leading zeros like an ID ``007``), else text."""
    nonempty = [v.strip() for v in vals if v.strip()]
    if nonempty and all(v.lower() in ("true", "false") for v in nonempty):
        return [None if not v.strip() else v.strip().lower() == "true" for v in vals]
    if nonempty and not any(re.match(r"^[+-]?0\d", v) for v in nonempty):
        try:
            nums = [None if not v.strip() else _to_float(v, decimal) for v in vals]
        except ValueError:
            nums = None
        if nums is not None and all(v is None or math.isfinite(v) for v in nums):
            if all(n is None or (float(n).is_integer() and re.fullmatch(r"[+-]?\d+", vals[i].strip())) for i, n in enumerate(nums)):
                return [None if n is None else int(n) for n in nums]
            return nums
    return [v.strip() if v.strip() else None for v in vals]


def _decode_cols(spec, header: Sequence[str]) -> Optional[int]:
    if spec is None:
        return None
    if isinstance(spec, int):
        return spec
    n = _norm_header(spec)
    for i, h in enumerate(header):
        if str(h) == spec or _norm_header(h) == n:
            return i
    raise VectorError(f"no column named {spec!r}; the columns are {list(header)}")


def read_csv(path: str, x=None, y=None, z=None, name=None, crs: Optional[str] = None, delimiter: Optional[str] = None,
             header: Optional[bool] = None, decimal: Optional[str] = None, geometry: str = "point", group_by=None,
             lat_first: bool = False) -> FeatureCollection:
    """Read a point list (CSV, tab / semicolon / space separated XYZ, lat / lon or E / N).

    Delimiter, header and the position columns are found automatically (``x`` / ``y`` / ``z`` / ``name`` pick them by header name
    or 0-based index). Latitude and longitude may be decimal degrees or degrees-decimal-minutes / DMS text (``3 07.1234 N``). The
    CRS is WGS84 for lat / lon columns; for E / N columns pass ``crs`` (otherwise it is left unknown, ``""``). Without a header,
    two or three numeric columns are x, y[, z] (``lat_first=True`` for y, x). ``decimal=","`` is found by itself in ``;`` files.
    ``geometry="line"`` builds a LineString from the rows in order (one per ``group_by`` value if given) instead of points.
    Lines starting ``#`` or ``//`` are skipped."""
    text = _read_text(path)
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith(("#", "//"))]
    if not lines:
        return FeatureCollection([], crs or "", os.path.splitext(os.path.basename(path))[0])
    d = delimiter or detect_delimiter(lines)
    rows = [ln.split() if d == " " else next(csv.reader([ln], delimiter=d)) for ln in lines]
    if decimal is None:
        decimal = "," if d == ";" and any(re.fullmatch(r"\s*-?\d+,\d+\s*", c) for r in rows[1:6] for c in r) else "."

    def numeric(c: str) -> bool:
        try:
            _to_float(c, decimal)
            return True
        except ValueError:
            return False

    if header is None:
        first = rows[0]
        header = not (sum(numeric(c) for c in first) >= max(2, len(first) // 2))
        if header is False and len(rows) > 1 and not any(numeric(c) for c in first):
            header = True
    names = [c.strip() for c in rows[0]] if header else [f"col{i + 1}" for i in range(len(rows[0]))]
    body = rows[1:] if header else rows
    ncol = len(names)
    body = [r + [""] * (ncol - len(r)) if len(r) < ncol else r for r in body]

    ix, iy, iz, iname = _decode_cols(x, names), _decode_cols(y, names), _decode_cols(z, names), _decode_cols(name, names)
    kind = None
    if ix is None or iy is None:
        det = detect_columns(names) if header else {}
        if det:
            ix, iy, kind = det["x"], det["y"], det["kind"]
            iz = det.get("z") if iz is None else iz
            iname = det.get("name") if iname is None else iname
        elif not header and ncol >= 2:
            ix, iy = (1, 0) if lat_first else (0, 1)
            iz = 2 if (ncol >= 3 and iz is None) else iz
        else:
            raise VectorError("cannot tell which columns are the position: pass x= and y= (header names or 0-based indexes)")
    cols = [[r[i] for r in body] for i in range(ncol)]
    # geographic text (DDM / DMS / hemisphere letters) in the position columns
    def pos_col(i: int, axis: str) -> List[float]:
        out = []
        for k, v in enumerate(cols[i]):
            v = v.strip()
            try:
                out.append(_to_float(v, decimal) if numeric(v) else parse_angle(v, axis))
            except ValueError:
                raise VectorError(f"row {k + 1 + (1 if header else 0)}: cannot read {v!r} as a coordinate") from None
        return out

    geo_guess = kind == "geographic" or any(re.search(r"[NSEWnsew°'\"]", v) for v in cols[ix][:5] + cols[iy][:5])
    xs, ys = pos_col(ix, "lon"), pos_col(iy, "lat")
    zs = None
    if iz is not None:
        zs = _convert_column(cols[iz], decimal)
    if crs is None:
        if geo_guess:
            crs = WGS84
        elif xs and all(abs(v) <= 180 for v in xs) and all(abs(v) <= 90 for v in ys) and kind != "projected":
            crs = WGS84
        else:
            crs = ""
    used = {ix, iy} | ({iz} if iz is not None else set())
    prop_idx = [i for i in range(ncol) if i not in used]
    converted = {i: _convert_column(cols[i], decimal) for i in prop_idx}
    fc = FeatureCollection([], crs, os.path.splitext(os.path.basename(path))[0])
    feats = []
    for r in range(len(body)):
        pos = (xs[r], ys[r]) + ((float(zs[r]),) if zs and zs[r] is not None and _is_num(zs[r]) else ())
        props = {names[i]: converted[i][r] for i in prop_idx}
        feats.append((pos, props))
    if geometry == "line":
        groups: Dict[Any, list] = {}
        gi = _decode_cols(group_by, names) if group_by is not None else None
        for pos, props in feats:
            groups.setdefault(props.get(names[gi]) if gi is not None else None, []).append((pos, props))
        for key, items in groups.items():
            p = {names[gi]: key} if gi is not None else {}
            fc.features.append(Feature(Geometry("LineString", [i[0] for i in items]), p))
    elif geometry == "point":
        for pos, props in feats:
            if iname is not None and names[iname] in props and "name" not in props:
                props = {"name": props[names[iname]], **props}
            fc.features.append(Feature(Geometry("Point", pos), props))
    else:
        raise VectorError("geometry must be 'point' or 'line'")
    return fc


def write_csv(fc: FeatureCollection, path: str, delimiter: str = ",", coords: str = "decimal", decimals: int = 8, z: bool = True,
              vertices: bool = False, encoding: str = "utf-8-sig", decimal: str = ".") -> str:
    """Write points (one row each; lines and polygons only with ``vertices=True``, one row per vertex with ``feature``, ``part``
    and ``vertex`` columns). Geographic collections get ``lon`` / ``lat`` columns (``coords="ddm"`` writes ``lon_ddm`` / ``lat_ddm``
    degrees-decimal-minutes text, ``"dms"`` likewise), projected ones ``easting`` / ``northing``. ``utf-8-sig`` so Excel reads
    non-ASCII text; ``decimal=","`` with ``delimiter=";"`` for European spreadsheets."""
    geo = fc.geographic or is_wgs84(fc.crs)
    keys = fc.property_keys()
    xn, yn = ("lon", "lat") if geo else ("easting", "northing")
    if geo and coords in ("ddm", "dms"):
        xn, yn = xn + "_" + coords, yn + "_" + coords
    if coords not in ("decimal", "ddm", "dms"):
        raise VectorError("coords must be 'decimal', 'ddm' or 'dms'")
    pkeys = [k for k in keys if k not in (xn, yn, "z", "feature", "part", "vertex")]
    rows: List[list] = []
    has_z = z and any(len(p) > 2 for f in fc.features if f.geometry for p in f.geometry.positions())

    def cell_xy(p):
        if geo and coords == "ddm":
            return [format_ddm(p[0], "lon"), format_ddm(p[1], "lat")]
        if geo and coords == "dms":
            return [format_dms(p[0], "lon"), format_dms(p[1], "lat")]
        return [_fmt(p[0], decimals if geo else min(decimals, 4)), _fmt(p[1], decimals if geo else min(decimals, 4))]

    def val(v):
        if v is None:
            return ""
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, float):
            s = repr(v) if math.isfinite(v) else ""
            return s.replace(".", decimal) if decimal != "." else s
        if isinstance(v, (dict, list, tuple)):
            return json.dumps(_json_safe(v), ensure_ascii=False)
        return str(v)

    for i, f in enumerate(fc.features):
        if f.geometry is None:
            continue
        if vertices:
            for part_no, part in enumerate(f.geometry.parts()):
                seqs = [part.coordinates] if part.type == "LineString" else (part.coordinates if part.type == "Polygon" else [[part.coordinates]])
                for ring_no, seq in enumerate(seqs):
                    for v_no, p in enumerate(seq):
                        rows.append([i, part_no if part.type != "Polygon" else f"{part_no}.{ring_no}", v_no] + cell_xy(p)
                                    + ([_fmt(p[2], 4) if len(p) > 2 else ""] if has_z else []) + [val(f.properties.get(k)) for k in pkeys])
        elif f.geometry.type == "Point":
            p = f.geometry.coordinates
            rows.append(cell_xy(p) + ([_fmt(p[2], 4) if len(p) > 2 else ""] if has_z else []) + [val(f.properties.get(k)) for k in pkeys])
        elif f.geometry.type == "MultiPoint":
            for p in f.geometry.coordinates:
                rows.append(cell_xy(p) + ([_fmt(p[2], 4) if len(p) > 2 else ""] if has_z else []) + [val(f.properties.get(k)) for k in pkeys])
        else:
            _warn(f"feature {i} ({f.geometry.type}) left out of the CSV: pass vertices=True to write its vertices")
    head = (["feature", "part", "vertex"] if vertices else []) + [xn, yn] + (["z"] if has_z else []) + pkeys
    if len(head) != len(set(head)):
        head = [h if head.index(h) == i else f"{h}_{i}" for i, h in enumerate(head)]
    with open(path, "w", newline="", encoding=encoding) as fh:
        w = csv.writer(fh, delimiter=delimiter, lineterminator="\r\n")
        w.writerow(head)
        w.writerows(rows)
    return path


# ----------------------------------------------------------------------------------------
# GPX 1.1
# ----------------------------------------------------------------------------------------
_GPX_NS = "http://www.topografix.com/GPX/1/1"
_SS_NS = "urn:sidescan-toolkit:vector:1"
_GPX_TIME_KEYS = ("time", "time_utc")
_GPX_DIRECT = {"name": "name", "description": "desc", "desc": "desc", "comment": "cmt", "notes": "cmt", "symbol": "sym", "sym": "sym",
               "type": "type", "class": "type"}


def _gpx_sub(parent: ET.Element, tag: str, text) -> ET.Element:
    e = ET.SubElement(parent, f"{{{_GPX_NS}}}{tag}")
    e.text = _xml_text(text)
    return e


def _gpx_wpt(parent: ET.Element, tag: str, p, props: dict, with_props: bool) -> None:
    if not (-90.0 <= p[1] <= 90.0 and -180.0 <= p[0] < 180.0):
        raise VectorError(f"GPX latitude must be -90 .. 90 and longitude -180 .. <180, got lon {p[0]}, lat {p[1]}")
    w = ET.SubElement(parent, f"{{{_GPX_NS}}}{tag}", {"lat": _fmt(p[1]), "lon": _fmt(p[0])})
    # the schema fixes the order of the children: ele, time, name, cmt, desc, type ... extensions
    if len(p) > 2:
        _gpx_sub(w, "ele", _fmt(p[2], 4))
    t = next((_iso_time(props[k]) for k in _GPX_TIME_KEYS if props.get(k) not in (None, "")), None)
    if t:
        _gpx_sub(w, "time", t)
    if props.get("name") not in (None, ""):
        _gpx_sub(w, "name", props["name"])
    cmt = next((props[k] for k in ("comment", "notes") if props.get(k) not in (None, "")), None)
    if cmt is not None:
        _gpx_sub(w, "cmt", cmt)
    desc = next((props[k] for k in ("description", "desc") if props.get(k) not in (None, "")), None)
    if desc is not None:
        _gpx_sub(w, "desc", desc)
    if props.get("symbol") not in (None, "") or props.get("sym") not in (None, ""):
        _gpx_sub(w, "sym", props.get("symbol") or props.get("sym"))
    typ = next((props[k] for k in ("type", "class") if props.get(k) not in (None, "")), None)
    if typ is not None:
        _gpx_sub(w, "type", typ)
    if with_props:
        _gpx_ext(w, props)


def _gpx_ext(parent: ET.Element, props: dict, skip: Sequence[str] = ()) -> None:
    items = [(k, v) for k, v in props.items() if v is not None and k not in skip]
    if not items:
        return
    ext = ET.SubElement(parent, f"{{{_GPX_NS}}}extensions")
    for k, v in items:
        e = ET.SubElement(ext, f"{{{_SS_NS}}}p", {"k": _xml_text(k)} if not isinstance(v, str) else {"k": _xml_text(k), "t": "s"})
        e.text = _xml_text(json.dumps(v) if isinstance(v, (dict, list)) else ("true" if v is True else "false" if v is False else v))


def write_gpx(fc: FeatureCollection, path: str, lines_as: str = "track", creator: str = "sidescan vectorio", name: str = "") -> str:
    """GPX 1.1: Points are waypoints (name, time, elevation = z, comment = notes, type = class; all other properties go in an
    ``extensions`` block under the namespace ``urn:sidescan-toolkit:vector:1``), LineStrings are tracks (``lines_as="route"`` for
    routes; a MultiLineString is one track with several segments). GPX has no polygons: they are left out with a warning. Element
    order follows the GPX 1.1 schema. Longitude / latitude must be WGS84."""
    fc = _need_wgs84(fc, "GPX")
    if lines_as not in ("track", "route"):
        raise VectorError("lines_as must be 'track' or 'route'")
    ET.register_namespace("", _GPX_NS)
    ET.register_namespace("ss", _SS_NS)
    root = ET.Element(f"{{{_GPX_NS}}}gpx", {"version": "1.1", "creator": creator})
    md = ET.SubElement(root, f"{{{_GPX_NS}}}metadata")
    if name or fc.name:
        _gpx_sub(md, "name", name or fc.name)
    _gpx_sub(md, "time", _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    b = fc.bounds()
    if b:
        ET.SubElement(md, f"{{{_GPX_NS}}}bounds", {"minlat": _fmt(b[1]), "minlon": _fmt(b[0]), "maxlat": _fmt(b[3]), "maxlon": _fmt(b[2])})
    wpts, rtes, trks = [], [], []
    skipped = 0
    for f in fc.features:
        g = f.geometry
        if g is None:
            continue
        if g.family == "point":
            for p in g.parts():
                wpts.append((p.coordinates, f.properties))
        elif g.family == "line":
            (rtes if lines_as == "route" else trks).append((g, f.properties))
        else:
            skipped += 1
    if skipped:
        _warn(f"{skipped} polygon feature(s) left out of the GPX file: GPX cannot hold areas")
    direct = set(_GPX_DIRECT) | set(_GPX_TIME_KEYS)
    for pos, props in wpts:
        _gpx_wpt(root, "wpt", pos, props, True)
    for g, props in rtes:
        if g.type == "MultiLineString":
            _warn("a MultiLineString was written as several GPX routes")
        for part in g.parts():
            r = ET.SubElement(root, f"{{{_GPX_NS}}}rte")
            if props.get("name") not in (None, ""):
                _gpx_sub(r, "name", props["name"])
            if props.get("notes") not in (None, ""):
                _gpx_sub(r, "cmt", props["notes"])
            _gpx_ext(r, props, skip=direct)
            for p in part.coordinates:
                _gpx_wpt(r, "rtept", p, {}, False)
    for g, props in trks:
        t = ET.SubElement(root, f"{{{_GPX_NS}}}trk")
        if props.get("name") not in (None, ""):
            _gpx_sub(t, "name", props["name"])
        if props.get("notes") not in (None, ""):
            _gpx_sub(t, "cmt", props["notes"])
        _gpx_ext(t, props, skip=direct)
        for part in g.parts():
            seg = ET.SubElement(t, f"{{{_GPX_NS}}}trkseg")
            for p in part.coordinates:
                _gpx_wpt(seg, "trkpt", p, {}, False)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def _num_or_text(s: str):
    t = s.strip()
    if t in ("true", "false"):
        return t == "true"
    try:
        return int(t) if re.fullmatch(r"[+-]?\d+", t) and not re.match(r"^[+-]?0\d", t) else (float(t) if re.fullmatch(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", t) else s)
    except ValueError:
        return s


def _gpx_props(el: ET.Element) -> dict:
    props: dict = {}
    for ch in el:
        ln = _local(ch.tag)
        if ln in ("name", "cmt", "desc", "src", "sym", "type", "time", "fix"):
            key = {"cmt": "comment", "desc": "description", "time": "time_utc"}.get(ln, ln)
            props[key] = (ch.text or "").strip()
        elif ln == "extensions":
            for p in ch:
                if _local(p.tag) == "p" and p.get("k"):
                    props[p.get("k")] = (p.text or "") if p.get("t") == "s" else _num_or_text(p.text or "")
    if "comment" in props and "notes" not in props:
        props["notes"] = props.pop("comment")
    return props


def _gpx_pos(el: ET.Element) -> tuple:
    try:
        lat, lon = float(el.get("lat")), float(el.get("lon"))
    except (TypeError, ValueError):
        raise VectorError("a GPX point needs numeric lat and lon") from None
    ele = next((c.text for c in el if _local(c.tag) == "ele"), None)
    try:
        return (lon, lat, float(ele)) if ele not in (None, "") else (lon, lat)
    except ValueError:
        return (lon, lat)


def read_gpx(path: str) -> FeatureCollection:
    """Waypoints become Points, routes and track segments LineStrings (a track with several segments a MultiLineString);
    ``gpx_kind`` in the properties says "waypoint", "route" or "track". Version 1.0 files (other namespace) are read too."""
    with open(path, "rb") as fh:
        root = _parse_xml(fh.read())
    if _local(root.tag) != "gpx":
        raise VectorError("not a GPX file (root element is not gpx)")
    fc = FeatureCollection([], WGS84, os.path.splitext(os.path.basename(path))[0])
    for el in root:
        ln = _local(el.tag)
        if ln == "wpt":
            p = _gpx_props(el)
            p["gpx_kind"] = "waypoint"
            fc.features.append(Feature(Geometry("Point", _gpx_pos(el)), p))
        elif ln == "rte":
            p = _gpx_props(el)
            p["gpx_kind"] = "route"
            pts = [_gpx_pos(c) for c in el if _local(c.tag) == "rtept"]
            fc.features.append(Feature(Geometry("LineString", pts), p))
        elif ln == "trk":
            p = _gpx_props(el)
            p["gpx_kind"] = "track"
            segs = [[_gpx_pos(c) for c in seg if _local(c.tag) == "trkpt"] for seg in el if _local(seg.tag) == "trkseg"]
            segs = [s for s in segs if s]
            if len(segs) == 1:
                fc.features.append(Feature(Geometry("LineString", segs[0]), p))
            elif segs:
                fc.features.append(Feature(Geometry("MultiLineString", segs), p))
    return fc


# ----------------------------------------------------------------------------------------
# KML 2.2 / KMZ
# ----------------------------------------------------------------------------------------
_KML_NS = "http://www.opengis.net/kml/2.2"


def _kml_coords(seq, z: bool) -> str:
    return " ".join(",".join([_fmt(p[0]), _fmt(p[1])] + ([_fmt(p[2], 4)] if len(p) > 2 else [])) for p in seq)


def _kml_geom(parent: ET.Element, g: Geometry) -> None:
    def k(tag, **attrs):
        return ET.SubElement(parent_stack[-1], f"{{{_KML_NS}}}{tag}", attrs)

    parts = g.parts()
    parent_stack = [parent]
    if len(parts) > 1:
        parent_stack.append(ET.SubElement(parent, f"{{{_KML_NS}}}MultiGeometry"))
    for part in parts:
        if part.type == "Point":
            ET.SubElement(k("Point"), f"{{{_KML_NS}}}coordinates").text = _kml_coords([part.coordinates], True)
        elif part.type == "LineString":
            ET.SubElement(k("LineString"), f"{{{_KML_NS}}}coordinates").text = _kml_coords(part.coordinates, True)
        else:
            poly = k("Polygon")
            rings = orient_polygon(part.coordinates, True)  # KML: outer boundary counter-clockwise
            for i, r in enumerate(rings):
                holder = ET.SubElement(poly, f"{{{_KML_NS}}}{'outerBoundaryIs' if i == 0 else 'innerBoundaryIs'}")
                ET.SubElement(ET.SubElement(holder, f"{{{_KML_NS}}}LinearRing"), f"{{{_KML_NS}}}coordinates").text = _kml_coords(r, True)


def to_kml_element(fc: FeatureCollection, name: str = "") -> ET.Element:
    fc = _need_wgs84(fc, "KML")
    ET.register_namespace("", _KML_NS)
    root = ET.Element(f"{{{_KML_NS}}}kml")
    doc = ET.SubElement(root, f"{{{_KML_NS}}}Document")
    ET.SubElement(doc, f"{{{_KML_NS}}}name").text = _xml_text(name or fc.name or "features")
    for f in fc.features:
        pm = ET.SubElement(doc, f"{{{_KML_NS}}}Placemark")
        props = f.properties
        # order fixed by the KML 2.2 schema: name, description, TimePrimitive, ExtendedData, then the geometry
        if props.get("name") not in (None, ""):
            ET.SubElement(pm, f"{{{_KML_NS}}}name").text = _xml_text(props["name"])
        desc = props.get("description") or props.get("notes")
        if desc not in (None, ""):
            ET.SubElement(pm, f"{{{_KML_NS}}}description").text = _xml_text(desc)
        t = next((_iso_time(props[k]) for k in _GPX_TIME_KEYS if props.get(k) not in (None, "")), None)
        if t:
            ET.SubElement(ET.SubElement(pm, f"{{{_KML_NS}}}TimeStamp"), f"{{{_KML_NS}}}when").text = t
        items = [(k, v) for k, v in props.items() if v is not None]
        if items:
            ext = ET.SubElement(pm, f"{{{_KML_NS}}}ExtendedData")
            for k, v in items:
                d = ET.SubElement(ext, f"{{{_KML_NS}}}Data", {"name": _xml_text(k)})
                ET.SubElement(d, f"{{{_KML_NS}}}value").text = _xml_text(json.dumps(v) if isinstance(v, (dict, list)) else ("true" if v is True else "false" if v is False else v))
        if f.geometry is not None:
            _kml_geom(pm, f.geometry)
    return root


def write_kml(fc: FeatureCollection, path: str, name: str = "") -> str:
    """KML 2.2 (``.kmz`` as the extension gives a zip with ``doc.kml``). Each property is an ExtendedData ``Data`` item, the
    ``name`` / ``description`` (or ``notes``) / time properties are also written as the Placemark's own elements. Polygons have
    their outer boundary counter-clockwise and holes as innerBoundaryIs. WGS84 only."""
    root = to_kml_element(fc, name)
    data = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    if path.lower().endswith(".kmz"):
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("doc.kml", data)
    else:
        with open(path, "wb") as fh:
            fh.write(data)
    return path


def _kml_parse_coords(text: str) -> List[tuple]:
    out = []
    for tok in (text or "").split():
        parts = tok.split(",")
        try:
            v = tuple(float(x) for x in parts[:3])
        except ValueError:
            raise VectorError(f"bad KML coordinate {tok!r}") from None
        if len(v) < 2:
            raise VectorError(f"bad KML coordinate {tok!r}")
        out.append(v)
    return out


def _kml_geometries(el: ET.Element) -> List[Geometry]:
    ln = _local(el.tag)
    if ln == "Point":
        c = next((e for e in el.iter() if _local(e.tag) == "coordinates"), None)
        pts = _kml_parse_coords(c.text if c is not None else "")
        return [Geometry("Point", pts[0])] if pts else []
    if ln in ("LineString", "LinearRing"):
        c = next((e for e in el.iter() if _local(e.tag) == "coordinates"), None)
        return [Geometry("LineString", _kml_parse_coords(c.text if c is not None else ""))]
    if ln == "Polygon":
        rings = []
        for b in el:
            if _local(b.tag) in ("outerBoundaryIs", "innerBoundaryIs"):
                c = next((e for e in b.iter() if _local(e.tag) == "coordinates"), None)
                r = _kml_parse_coords(c.text if c is not None else "")
                if _local(b.tag) == "outerBoundaryIs":
                    rings.insert(0, r)
                else:
                    rings.append(r)
        return [Geometry("Polygon", rings)] if rings else []
    if ln == "MultiGeometry":
        out = []
        for ch in el:
            out.extend(_kml_geometries(ch))
        return out
    return []


def _merge_geoms(gs: List[Geometry]) -> List[Geometry]:
    """One geometry per kind: several of one kind become the Multi type; different kinds stay separate."""
    out = []
    for t, m in (("Point", "MultiPoint"), ("LineString", "MultiLineString"), ("Polygon", "MultiPolygon")):
        same = [g for g in gs if g.type == t]
        if len(same) == 1:
            out.append(same[0])
        elif same:
            out.append(Geometry(m, [g.coordinates for g in same]))
    return out


def read_kml(path: str) -> FeatureCollection:
    """Placemarks in any Document / Folder nesting. Name, description, TimeStamp, ExtendedData ``Data`` and ``SchemaData`` items
    become properties. A Placemark with mixed geometry kinds becomes one feature per kind. ``.kmz`` is read from its first
    ``.kml`` entry. Overlays, styles and gx:Track are ignored."""
    if path.lower().endswith(".kmz"):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".kml")]
            if not names:
                raise VectorError("no .kml file inside the KMZ")
            info = z.getinfo("doc.kml" if "doc.kml" in names else names[0])
            if info.file_size > 200_000_000:
                raise VectorError("the KML inside the KMZ is too large")
            data = z.read(info)
    else:
        with open(path, "rb") as fh:
            data = fh.read()
    root = _parse_xml(data)
    if _local(root.tag) != "kml":
        raise VectorError("not a KML file (root element is not kml)")
    fc = FeatureCollection([], WGS84, os.path.splitext(os.path.basename(path))[0])
    for pm in root.iter():
        if _local(pm.tag) != "Placemark":
            continue
        props: dict = {}
        gs: List[Geometry] = []
        for ch in pm:
            ln = _local(ch.tag)
            if ln in ("name", "description"):
                props[ln] = (ch.text or "").strip()
            elif ln == "TimeStamp":
                w = next((e.text for e in ch if _local(e.tag) == "when"), None)
                if w:
                    props["time_utc"] = w.strip()
            elif ln == "ExtendedData":
                for d in ch.iter():
                    if _local(d.tag) == "Data" and d.get("name"):
                        v = next((e.text for e in d if _local(e.tag) == "value"), "") or ""
                        if d.get("name") in ("name", "description") and props.get(d.get("name")) is not None:
                            continue  # the Placemark's own element wins; its text is not guessed to be a number
                        props[d.get("name")] = _num_or_text(v) if v.strip() else None
                    elif _local(d.tag) == "SimpleData" and d.get("name"):
                        props[d.get("name")] = _num_or_text(d.text or "")
            elif ln in ("Point", "LineString", "LinearRing", "Polygon", "MultiGeometry"):
                gs.extend(_kml_geometries(ch))
        if props.get("description") is not None and props.get("description") == props.get("notes"):
            props.pop("description")  # written from 'notes' by write_kml
        merged = _merge_geoms(gs)
        if not merged:
            fc.features.append(Feature(None, props))
        for g in merged:
            fc.features.append(Feature(g, dict(props)))
    return fc


# ----------------------------------------------------------------------------------------
# dBase III (the .dbf of a shapefile)
# ----------------------------------------------------------------------------------------
DBF_MAX_NAME = 10  # bytes in a field name
DBF_MAX_CHAR = 254  # width of a text field
DBF_MAX_NUM = 19  # width of a numeric field we write (dBase III allows 19, many readers 18)
DBF_MAX_FIELDS = 255


def dbf_field_names(keys: Sequence[str], explicit: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """A dBase field name for each key: at most 10 ASCII letters / digits / underscores, starting with a letter, unique ignoring
    case. ``explicit`` names are used as given (and must already comply); others are cut to 10 characters and, when two collide,
    numbered (``LONGNAME_1``). Returns key -> name."""
    explicit = dict(explicit or {})
    out: Dict[str, str] = {}
    used: set = set()
    for k, n in explicit.items():
        if k in keys:
            if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,9}", n):
                raise VectorError(f"dBase field name {n!r} must be 1-10 ASCII letters, digits or underscores, starting with a letter")
            if n.upper() in used:
                raise VectorError(f"dBase field name {n!r} is used twice")
            out[k] = n
            used.add(n.upper())
    for k in keys:
        if k in out:
            continue
        base = re.sub(r"[^A-Za-z0-9_]", "_", str(k).encode("ascii", "replace").decode().replace("?", "_")).strip("_") or "F"
        if not base[0].isalpha():
            base = "F" + base
        n, i = base[:DBF_MAX_NAME], 0
        while n.upper() in used:
            i += 1
            suf = f"_{i}"
            n = base[:DBF_MAX_NAME - len(suf)] + suf
        if n != k:
            _warn(f"property {k!r} is stored as dBase field {n!r} (10 character limit)")
        out[k] = n
        used.add(n.upper())
    return out


def _decimals_needed(v: float, cap: int = 10) -> int:
    for d in range(cap + 1):
        if round(v, d) == v:
            return d
    return cap


def _dbf_schema(values: Sequence[Any]) -> Tuple[str, int, int]:
    """(type, width, decimals) for a column of Python values."""
    vals = [v for v in values if v is not None and not (isinstance(v, float) and not math.isfinite(v))]
    if not vals:
        return "C", 1, 0
    if all(isinstance(v, bool) for v in vals):
        return "L", 1, 0
    if all(_is_num(v) for v in vals):
        if all(isinstance(v, int) for v in vals):
            w = max(len(str(v)) for v in vals)
            if w <= 18:
                return "N", w, 0
        else:
            dec = max(_decimals_needed(float(v)) for v in vals)
            while True:
                w = max(len(f"{float(v):.{dec}f}") for v in vals)
                if w <= DBF_MAX_NUM or dec == 0:
                    break
                dec -= 1
            if w <= DBF_MAX_NUM:
                return "N", w, dec
    if all(isinstance(v, _dt.date) and not isinstance(v, _dt.datetime) for v in vals):
        return "D", 8, 0
    w = max(len(_dbf_text(v).encode("utf-8")) for v in vals)
    return "C", max(1, min(w, DBF_MAX_CHAR)), 0


def _dbf_text(v) -> str:
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(_json_safe(v), ensure_ascii=False)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (_dt.datetime, _dt.date)):
        return v.isoformat()
    return str(v)


def _cut_bytes(s: str, n: int) -> bytes:
    b = s.encode("utf-8")
    if len(b) <= n:
        return b
    return b[:n].decode("utf-8", "ignore").encode("utf-8")


def build_dbf(rows: Sequence[Dict[str, Any]], keys: Sequence[str], names: Dict[str, str], today: Optional[_dt.date] = None) -> bytes:
    """The bytes of a dBase III file: header (version 0x03, date, record count, header length, record length), 32-byte field
    descriptors, a 0x0D terminator, records (each starting with a space = not deleted), and a final 0x1A. Text is UTF-8 (the
    ``.cpg`` says so)."""
    if len(keys) > DBF_MAX_FIELDS:
        raise VectorError(f"a dBase file holds at most {DBF_MAX_FIELDS} fields, not {len(keys)}")
    schema = [(k,) + _dbf_schema([r.get(k) for r in rows]) for k in keys]
    rec_size = 1 + sum(s[2] for s in schema)
    if rec_size > 65535:
        raise VectorError("dBase record longer than 65535 bytes")
    d = today or _dt.date.today()
    hdr_len = 32 + 32 * len(schema) + 1
    out = bytearray(struct.pack("<4BIHH20x", 3, d.year - 1900, d.month, d.day, len(rows), hdr_len, rec_size))
    for k, typ, w, dec in schema:
        out += names[k].encode("ascii").ljust(11, b"\0") + typ.encode() + b"\0\0\0\0" + struct.pack("<2B14x", w, dec)
    out += b"\r"
    for r in rows:
        out += b" "
        for k, typ, w, dec in schema:
            v = r.get(k)
            blank = v is None or (isinstance(v, float) and not math.isfinite(v))
            if typ == "N":
                out += (b" " * w) if blank else (f"{float(v):.{dec}f}" if dec else str(int(v))).rjust(w).encode("ascii")
            elif typ == "L":
                out += b"?" if blank else (b"T" if v else b"F")
            elif typ == "D":
                out += b" " * 8 if blank else v.strftime("%Y%m%d").encode("ascii")
            else:
                b = b"" if blank else _cut_bytes(_dbf_text(v), w)
                if not blank and len(_dbf_text(v).encode("utf-8")) > w:
                    _warn(f"text of field {names[k]!r} cut to {w} bytes")
                out += b.ljust(w)
    out += b"\x1a"
    return bytes(out)


_LDID = {0x01: "cp437", 0x02: "cp850", 0x03: "cp1252", 0x57: "cp1252", 0x58: "cp1252", 0x59: "cp1252", 0x4D: "gbk", 0x4E: "cp949",
         0x4F: "cp950", 0x7B: "cp932", 0x65: "cp866", 0x64: "cp852", 0xC8: "cp1250", 0xC9: "cp1251", 0xCA: "cp1254", 0xCB: "cp1253"}


def _codec_of(name: str) -> Optional[str]:
    n = name.strip().lower().replace("_", "-")
    if not n:
        return None
    if re.fullmatch(r"\d{3,5}", n):
        n = "cp" + n
    n = re.sub(r"^(ansi|windows|ibm|dos)[ -]*(\d+)$", r"cp\2", n)
    try:
        import codecs

        return codecs.lookup(n).name
    except LookupError:
        return None


def read_dbf(path: str, encoding: Optional[str] = None) -> Tuple[List[Tuple[str, str, int, int]], List[Optional[Dict[str, Any]]]]:
    """(fields, records): fields are (name, type, width, decimals); a record is a dict, or None for a record marked deleted (it is
    kept so record numbers still match the .shp). The encoding comes from ``encoding``, the .cpg file, the language-driver byte
    of the header, else UTF-8 and then cp1252."""
    with open(path, "rb") as fh:
        b = fh.read()
    if len(b) < 33:
        raise VectorError("dBase file too short")
    ver, yy, mm, dd, nrec, hlen, rlen = struct.unpack("<4BIHH", b[:12])
    ldid = b[29]
    if hlen < 33 or hlen > len(b) or rlen < 1:
        raise VectorError("bad dBase header lengths")
    fields = []
    pos = 32
    while pos + 32 <= hlen - 1 and b[pos] != 0x0D:
        name = b[pos:pos + 11].split(b"\0")[0].decode("ascii", "replace")
        typ = chr(b[pos + 11])
        fields.append((name, typ, b[pos + 16], b[pos + 17]))
        pos += 32
    if sum(f[2] for f in fields) + 1 > rlen:
        raise VectorError("dBase fields wider than the record length")
    enc = encoding
    cpg = os.path.splitext(path)[0] + ".cpg"
    if enc is None and os.path.exists(cpg):
        with open(cpg, "r", encoding="ascii", errors="ignore") as fh:
            enc = _codec_of(fh.read())
    if enc is None and ldid in _LDID:
        enc = _LDID[ldid]
    avail = max(0, (len(b) - hlen) // rlen)
    if nrec > avail:
        _warn(f"the dBase header says {nrec} records but the file holds {avail}")
        nrec = avail
    recs: List[Optional[Dict[str, Any]]] = []
    for i in range(nrec):
        rec = b[hlen + i * rlen: hlen + (i + 1) * rlen]
        if rec[:1] == b"*":
            recs.append(None)
            continue
        off, row = 1, {}
        for name, typ, w, dec in fields:
            raw = rec[off:off + w]
            off += w
            if enc:
                txt = raw.decode(enc, "replace")
            else:
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    txt = raw.decode("cp1252", "replace")
            t = txt.strip(" \0")
            if typ in ("N", "F"):
                try:
                    row[name] = None if not t or t.strip("*") == "" else (int(t) if (dec == 0 and re.fullmatch(r"[+-]?\d+", t)) else float(t))
                except ValueError:
                    row[name] = None
            elif typ == "L":
                row[name] = True if t[:1] in ("T", "t", "Y", "y") else False if t[:1] in ("F", "f", "N", "n") else None
            elif typ == "D":
                row[name] = f"{t[:4]}-{t[4:6]}-{t[6:8]}" if len(t) == 8 and t.isdigit() else None
            else:
                row[name] = t.rstrip() if t.strip() else ""
        recs.append(row)
    return fields, recs


# ----------------------------------------------------------------------------------------
# ESRI Shapefile
# ----------------------------------------------------------------------------------------
SHP_NULL, SHP_POINT, SHP_POLYLINE, SHP_POLYGON, SHP_MULTIPOINT = 0, 1, 3, 5, 8
SHP_POINTZ = 11
_SHP_FAMILY_TYPE = {"point": SHP_POINT, "line": SHP_POLYLINE, "polygon": SHP_POLYGON}


def _shp_header(file_len_bytes: int, shape_type: int, bbox: Sequence[float]) -> bytes:
    """The 100-byte header shared by .shp and .shx: file code 9994, five unused ints, file length in 16-bit words (all big endian);
    then version 1000, shape type, Xmin, Ymin, Xmax, Ymax, Zmin, Zmax, Mmin, Mmax (little endian)."""
    return (struct.pack(">7i", 9994, 0, 0, 0, 0, 0, file_len_bytes // 2) + struct.pack("<2i", 1000, shape_type)
            + struct.pack("<8d", *bbox, 0.0, 0.0, 0.0, 0.0))


def _shape_record(g: Optional[Geometry], shape_type: int) -> Tuple[bytes, Optional[Tuple[float, float, float, float]]]:
    """(content bytes, bbox) of one shape."""
    if g is None or not any(True for _ in g.positions()):
        return struct.pack("<i", SHP_NULL), None
    if shape_type == SHP_POINT:
        c = g.parts()[0].coordinates
        x, y = c[0], c[1]
        return struct.pack("<i2d", 1, x, y), (x, y, x, y)
    if shape_type == SHP_MULTIPOINT:
        pts = [(part.coordinates[0], part.coordinates[1]) for part in g.parts()]
        bb = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
        return (struct.pack("<i4di", 8, *bb, len(pts)) + b"".join(struct.pack("<2d", *p) for p in pts)), bb
    if shape_type == SHP_POLYLINE:
        parts = [p.coordinates for p in g.parts()]
        for pt in parts:
            if len(pt) < 2:
                raise VectorError("a shapefile line part needs at least 2 points")
    else:
        parts = []
        for poly in g.parts():
            for r in orient_polygon(poly.coordinates, False):  # outer rings clockwise, holes counter-clockwise
                if len(r) < 4:
                    raise VectorError("a shapefile polygon ring needs at least 4 points (closed)")
                parts.append(r)
    pts = [(q[0], q[1]) for pt in parts for q in pt]
    starts, n = [], 0
    for pt in parts:
        starts.append(n)
        n += len(pt)
    bb = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
    body = (struct.pack("<i4d2i", shape_type, *bb, len(parts), n) + struct.pack(f"<{len(starts)}i", *starts)
            + b"".join(struct.pack("<2d", *p) for p in pts))
    return body, bb


def build_shapefile(fc: FeatureCollection, shape: Optional[str] = None) -> Tuple[bytes, bytes]:
    """(.shp bytes, .shx bytes). All shapes must be of one family (point / line / polygon). ``shape`` names the family when the
    collection is empty or all null. Z and M are not written (a warning says so)."""
    fams = fc.families()
    if len(fams) > 1:
        raise VectorError(f"a shapefile holds one geometry kind, this collection has {fams}: use write_shapefiles_by_kind()")
    fam = shape or (fams[0] if fams else "point")
    if fam not in _SHP_FAMILY_TYPE:
        raise VectorError("shape must be 'point', 'line' or 'polygon'")
    st = _SHP_FAMILY_TYPE[fam]
    if fam == "point" and any(f.geometry is not None and f.geometry.type == "MultiPoint" and len(f.geometry.coordinates) != 1
                              for f in fc.features):
        st = SHP_MULTIPOINT
    if any(len(p) > 2 for f in fc.features if f.geometry for p in f.geometry.positions()):
        _warn("Z values are not written to the shapefile")
    recs, bbs = [], []
    for f in fc.features:
        body, bb = _shape_record(f.geometry, st)
        recs.append(body)
        if bb:
            bbs.append(bb)
    bbox = ((min(b[0] for b in bbs), min(b[1] for b in bbs), max(b[2] for b in bbs), max(b[3] for b in bbs)) if bbs else (0.0, 0.0, 0.0, 0.0))
    shp, shx = bytearray(), bytearray()
    off = 100
    for i, body in enumerate(recs):
        clen = len(body) // 2
        shp += struct.pack(">2i", i + 1, clen) + body
        shx += struct.pack(">2i", off // 2, clen)
        off += 8 + len(body)
    if off >= 2 ** 31:
        raise VectorError("a shapefile cannot exceed 2 GB")
    return _shp_header(off, st, bbox) + bytes(shp), _shp_header(100 + 8 * len(recs), st, bbox) + bytes(shx)


def write_shapefile(fc: FeatureCollection, path: str, field_names: Optional[Dict[str, str]] = None, shape: Optional[str] = None) -> List[str]:
    """Write ``path`` (.shp optional) + .shx .dbf .prj .cpg. Returns the files written. Property names become dBase names (10
    characters, see :func:`dbf_field_names`; ``field_names`` fixes some); column types follow the values (bool L, ints N, floats N
    with the decimals needed, text C up to 254 bytes). Polygons: outer rings clockwise, holes counter-clockwise, rings closed. The
    .prj is written for WGS84 and WGS84 UTM tags (or WKT text); other EPSG codes get no .prj and a warning. The .cpg says UTF-8."""
    base = os.path.splitext(path)[0]
    shp, shx = build_shapefile(fc, shape)
    keys = fc.property_keys()
    names = dbf_field_names(keys, field_names)
    dbf = build_dbf([f.properties for f in fc.features], keys, names)
    out = [(".shp", shp), (".shx", shx), (".dbf", dbf), (".cpg", b"UTF-8")]
    wkt = esri_wkt(fc.crs) if fc.crs else None
    if wkt:
        out.append((".prj", wkt.encode("ascii", "replace")))
    else:
        _warn(f"no .prj written: cannot make WKT for CRS {fc.crs[:40]!r}" if fc.crs else "no .prj written: the collection CRS is unknown")
    paths = []
    for ext, data in out:
        with open(base + ext, "wb") as fh:
            fh.write(data)
        paths.append(base + ext)
    return paths


def write_shapefiles_by_kind(fc: FeatureCollection, base: str, **kw) -> Dict[str, List[str]]:
    """A mixed collection as ``<base>_points``, ``<base>_lines`` and ``<base>_polygons`` shapefiles (only the kinds present)."""
    out = {}
    for fam, suffix in (("point", "points"), ("line", "lines"), ("polygon", "polygons")):
        sub = FeatureCollection([f for f in fc.features if f.geometry is not None and f.geometry.family == fam], fc.crs, fc.name)
        if sub.features:
            out[fam] = write_shapefile(sub, f"{os.path.splitext(base)[0]}_{suffix}", **kw)
    return out


def _group_rings(rings: List[List[tuple]]) -> Geometry:
    """Rings of one shapefile polygon record to a Polygon / MultiPolygon: a clockwise ring starts a polygon, a counter-clockwise one
    is a hole of the smallest earlier-or-later outer ring that contains it (one with no container becomes an outer ring)."""
    outers = [r for r in rings if ring_area(r) <= 0]
    holes = [r for r in rings if ring_area(r) > 0]
    polys = [[r] for r in outers]
    for h in holes:
        cands = [(abs(ring_area(o[0])), o) for o in polys if point_in_ring(h[0][0], h[0][1], o[0])]
        if cands:
            min(cands, key=lambda c: c[0])[1].append(h)
        else:
            polys.append([h])
    if len(polys) == 1:
        return Geometry("Polygon", polys[0])
    return Geometry("MultiPolygon", polys)


def read_shapefile(path: str, crs: Optional[str] = None, encoding: Optional[str] = None) -> FeatureCollection:
    """Read a shapefile (.shp; the .dbf attributes and .prj CRS beside it are used when present). Points, MultiPoints, PolyLines and
    Polygons (also their Z / M variants, of which only X, Y and the Z of PointZ are kept). The CRS is ``crs``, else the .prj, else
    WGS84 when the coordinates look like degrees (with a warning), else unknown."""
    base = os.path.splitext(path)[0]
    with open(base + ".shp", "rb") as fh:
        b = fh.read()
    if len(b) < 100:
        raise VectorError("shapefile shorter than its 100-byte header")
    code, = struct.unpack(">i", b[:4])
    fl = struct.unpack(">i", b[24:28])[0] * 2
    ver, hst = struct.unpack("<2i", b[28:36])
    if code != 9994 or ver != 1000:
        raise VectorError(f"not a shapefile (file code {code}, version {ver})")
    if fl > len(b):
        _warn(f"the shapefile header says {fl} bytes but the file holds {len(b)}")
        fl = len(b)
    geoms: List[Optional[Geometry]] = []
    pos = 100
    dropped = False
    while pos + 8 <= fl:
        _num, clen = struct.unpack(">2i", b[pos:pos + 8])
        end = pos + 8 + clen * 2
        if clen < 2 or end > fl:
            raise VectorError(f"bad record length at byte {pos}")
        c = b[pos + 8:end]
        pos = end
        t = struct.unpack("<i", c[:4])[0]
        if t == 0:
            geoms.append(None)
        elif t in (1, 11, 21):
            need = 20 if t == 1 else (28 if t == 11 else 28)
            if len(c) < need:
                raise VectorError("point record too short")
            x, y = struct.unpack("<2d", c[4:20])
            if t == 11:
                geoms.append(Geometry("Point", (x, y, struct.unpack("<d", c[20:28])[0])))
            else:
                geoms.append(Geometry("Point", (x, y)))
        elif t in (8, 18, 28):
            n = struct.unpack("<i", c[36:40])[0]
            if n < 0 or 40 + 16 * n > len(c):
                raise VectorError("multipoint record too short")
            geoms.append(Geometry("MultiPoint", [struct.unpack("<2d", c[40 + 16 * i:56 + 16 * i]) for i in range(n)]))
        elif t in (3, 13, 23, 5, 15, 25):
            if len(c) < 44:
                raise VectorError("polyline / polygon record too short")
            np_, n = struct.unpack("<2i", c[36:44])
            if np_ < 0 or n < 0 or 44 + 4 * np_ + 16 * n > len(c):
                raise VectorError("polyline / polygon record counts exceed its length")
            starts = list(struct.unpack(f"<{np_}i", c[44:44 + 4 * np_]))
            if any(s < 0 or s >= max(n, 1) for s in starts) or starts != sorted(starts):
                raise VectorError("bad part index in a polyline / polygon record")
            po = 44 + 4 * np_
            pts = [struct.unpack("<2d", c[po + 16 * i:po + 16 * i + 16]) for i in range(n)]
            ends = starts[1:] + [n]
            parts = [pts[s:e] for s, e in zip(starts, ends)]
            dropped = dropped or t >= 13
            if t in (3, 13, 23):
                geoms.append(Geometry("LineString", parts[0]) if len(parts) == 1 else Geometry("MultiLineString", parts))
            else:
                geoms.append(_group_rings(parts) if parts else None)
        else:
            raise VectorError(f"unsupported shape type {t}")
    if dropped:
        _warn("Z / M values of the shapefile are not read")
    props: List[Dict[str, Any]] = [{} for _ in geoms]
    if os.path.exists(base + ".dbf"):
        _fields, recs = read_dbf(base + ".dbf", encoding)
        if len(recs) != len(geoms):
            _warn(f"{len(geoms)} shapes but {len(recs)} dBase records")
        for i in range(min(len(recs), len(geoms))):
            props[i] = recs[i] or {}
    wkt_crs = ""
    if crs is None and os.path.exists(base + ".prj"):
        wkt_crs = crs_from_wkt(_read_text(base + ".prj"))
    fc = FeatureCollection([], crs or wkt_crs, os.path.basename(base))
    for g, p in zip(geoms, props):
        fc.features.append(Feature(g, p))
    if not fc.crs:
        bb = fc.bounds()
        if bb and -180 <= bb[0] and bb[2] <= 360 and -90 <= bb[1] and bb[3] <= 90:
            fc.crs = WGS84
            _warn("no .prj: the coordinates look like degrees, taken as WGS84")
    return fc


# ----------------------------------------------------------------------------------------
# OGC GeoPackage (sqlite3)
# ----------------------------------------------------------------------------------------
GPKG_APPLICATION_ID = 0x47504B47  # "GPKG"
GPKG_USER_VERSION = 10400  # GeoPackage 1.4.0
_WKB_CODE = {"Point": 1, "LineString": 2, "Polygon": 3, "MultiPoint": 4, "MultiLineString": 5, "MultiPolygon": 6}
_WKB_NAME = {v: k for k, v in _WKB_CODE.items()}
_WGS84_OGC_WKT = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
                  'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
                  'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]]')


def _qi(name: str) -> str:
    """A SQL identifier, quoted."""
    return '"' + str(name).replace('"', '""') + '"'


def _ogc_utm_wkt(zone: int, north: bool) -> str:
    return (f'PROJCS["WGS 84 / UTM zone {zone}{"N" if north else "S"}",{_WGS84_OGC_WKT},PROJECTION["Transverse_Mercator"],'
            f'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",{(zone - 1) * 6 - 180 + 3}],PARAMETER["scale_factor",0.9996],'
            f'PARAMETER["false_easting",500000],PARAMETER["false_northing",{0 if north else 10000000}],'
            f'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],'
            f'AUTHORITY["EPSG","{(32600 if north else 32700) + zone}"]]')


def _wkb(g: Geometry, z: bool) -> bytes:
    t = _WKB_CODE[g.type] + (1000 if z else 0)
    head = struct.pack("<BI", 1, t)

    def pt(p):
        if not all(math.isfinite(v) for v in p[:3]):
            raise VectorError("GeoPackage geometry with NaN or infinite coordinate")
        return struct.pack("<3d" if z else "<2d", *(tuple(p[:2]) + ((p[2] if len(p) > 2 else 0.0,) if z else ())))

    c = g.coordinates
    if g.type == "Point":
        return head + pt(c)
    if g.type == "LineString":
        return head + struct.pack("<I", len(c)) + b"".join(pt(p) for p in c)
    if g.type == "Polygon":
        rings = orient_polygon(c, True)
        return head + struct.pack("<I", len(rings)) + b"".join(struct.pack("<I", len(r)) + b"".join(pt(p) for p in r) for r in rings)
    return head + struct.pack("<I", len(c)) + b"".join(_wkb(part, z) for part in g.parts())


def gpkg_blob(g: Optional[Geometry], srs_id: int, z: bool = False) -> Optional[bytes]:
    """StandardGeoPackageBinary: 'GP', version 0, flags (little endian, XY envelope; or empty), srs_id int32, envelope
    [minx, maxx, miny, maxy], then the WKB. None for no geometry."""
    if g is None:
        return None
    pts = [p for p in g.positions()]
    if not pts:
        return b"GP" + struct.pack("<BBi", 0, 1 | (1 << 4), srs_id) + _wkb(g, False) if g.type != "Point" else None
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    flags = 1 | (1 << 1)
    return b"GP" + struct.pack("<BBi4d", 0, flags, srs_id, min(xs), max(xs), min(ys), max(ys)) + _wkb(g, z)


def write_geopackage(layers: Union[FeatureCollection, Dict[str, FeatureCollection]], path: str, table: str = "features") -> str:
    """Write a GeoPackage 1.4 file (replacing an existing one). ``layers`` is one collection (table ``table``) or a dict of table name
    -> collection. Writes ``gpkg_spatial_ref_sys`` (with the three required rows), ``gpkg_contents``, ``gpkg_geometry_columns``
    and one feature table per layer: ``fid INTEGER PRIMARY KEY AUTOINCREMENT``, ``geom`` (standard geometry blob in little endian
    with an XY envelope) and one column per property. No R-tree index is written. Z is kept only when every position of a layer has
    one."""
    if isinstance(layers, FeatureCollection):
        layers = {table: layers}
    if os.path.exists(path):
        os.remove(path)
    with contextlib.closing(sqlite3.connect(path)) as con:
        con.execute(f"PRAGMA application_id = {GPKG_APPLICATION_ID}")
        con.execute(f"PRAGMA user_version = {GPKG_USER_VERSION}")
        con.executescript("""
            CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY, organization TEXT NOT NULL,
                organization_coordsys_id INTEGER NOT NULL, definition TEXT NOT NULL, description TEXT);
            CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL, identifier TEXT UNIQUE,
                description TEXT DEFAULT '', last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER,
                CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id));
            CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL, geometry_type_name TEXT NOT NULL,
                srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL, CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
                CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
                CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id));
        """)
        con.executemany("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)", [
            ("Undefined Cartesian SRS", -1, "NONE", -1, "undefined", "undefined Cartesian coordinate reference system"),
            ("Undefined geographic SRS", 0, "NONE", 0, "undefined", "undefined geographic coordinate reference system"),
            ("WGS 84 geodetic", 4326, "EPSG", 4326, _WGS84_OGC_WKT, "longitude / latitude coordinates in decimal degrees on the WGS 84 spheroid")])
        custom = 100000
        srs_of: Dict[str, int] = {}

        def srs_for(crs: str) -> int:
            nonlocal custom
            if crs in srs_of:
                return srs_of[crs]
            if not crs:
                sid = -1
            elif is_wgs84(crs):
                sid = 4326
            else:
                e = epsg_of(crs)
                u = utm_of(crs)
                if e:
                    sid = e
                    defn = _ogc_utm_wkt(*u) if u else "undefined"
                    if not u:
                        _warn(f"no definition known for {crs[:30]!r}: stored as 'undefined' under EPSG {e}")
                    con.execute("INSERT OR IGNORE INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)",
                                (f"EPSG:{e}", e, "EPSG", e, defn, None))
                else:
                    custom += 1
                    sid = custom
                    con.execute("INSERT INTO gpkg_spatial_ref_sys VALUES (?,?,?,?,?,?)", (f"custom {sid}", sid, "NONE", sid, crs, None))
            srs_of[crs] = sid
            return sid

        for tname, fc in layers.items():
            t = re.sub(r"[^A-Za-z0-9_]", "_", tname) or "features"
            if not (t[0].isalpha() or t[0] == "_") or t.lower().startswith(("gpkg_", "sqlite_", "rtree_")):
                t = "t_" + t
            sid = srs_for(fc.crs)
            gtypes = {f.geometry.type for f in fc.features if f.geometry is not None}
            gname = (next(iter(gtypes)).upper() if len(gtypes) == 1 else "GEOMETRY")
            allpos = [p for f in fc.features if f.geometry is not None for p in f.geometry.positions()]
            z = bool(allpos) and all(len(p) > 2 for p in allpos)
            keys = fc.property_keys()
            cols, used = {}, {"fid", "geom"}
            for k in keys:
                n = str(k)
                while n.lower() in used:
                    n = "_" + n
                used.add(n.lower())
                vals = [f.properties.get(k) for f in fc.features if f.properties.get(k) is not None]
                if vals and all(isinstance(v, bool) for v in vals):
                    ty = "BOOLEAN"
                elif vals and all(isinstance(v, int) and not isinstance(v, bool) for v in vals):
                    ty = "INTEGER"
                elif vals and all(_is_num(v) for v in vals):
                    ty = "REAL"
                else:
                    ty = "TEXT"
                cols[k] = (n, ty)
            con.execute(f"CREATE TABLE {_qi(t)} (fid INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, geom {gname}" +
                        "".join(f", {_qi(n)} {ty}" for n, ty in cols.values()) + ")")
            rows = []
            for f in fc.features:
                vals = []
                for k in keys:
                    v = f.properties.get(k)
                    ty = cols[k][1]
                    if v is None or (isinstance(v, float) and not math.isfinite(v)):
                        vals.append(None)
                    elif ty == "TEXT":
                        vals.append(_dbf_text(v))
                    else:
                        vals.append(v)
                rows.append([gpkg_blob(f.geometry, sid, z)] + vals)
            con.executemany(f"INSERT INTO {_qi(t)} (geom" + "".join(f", {_qi(n)}" for n, _ in cols.values()) + ") VALUES (?" + ",?" * len(cols) + ")", rows)
            b = fc.bounds()
            con.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier, description, min_x, min_y, max_x, max_y, srs_id) "
                        "VALUES (?,?,?,?,?,?,?,?,?)", (t, "features", t, fc.name or "", *(b if b else (None,) * 4), sid))
            con.execute("INSERT INTO gpkg_geometry_columns VALUES (?,?,?,?,?,?)", (t, "geom", gname, sid, 1 if z else 0, 0))
        con.commit()
    return path


def _parse_wkb(b: bytes, off: int = 0) -> Tuple[Optional[Geometry], int]:
    if off + 5 > len(b):
        raise VectorError("WKB too short")
    order = "<" if b[off] == 1 else ">" if b[off] == 0 else None
    if order is None:
        raise VectorError("bad WKB byte order")
    t = struct.unpack(order + "I", b[off + 1:off + 5])[0]
    off += 5
    hasz = hasm = False
    if t & 0x80000000 or t & 0x40000000 or t & 0x20000000:  # EWKB flags
        hasz, hasm = bool(t & 0x80000000), bool(t & 0x40000000)
        if t & 0x20000000:
            off += 4
        base = t & 0xFFFF
    else:
        base, kind = t % 1000, t // 1000
        hasz, hasm = kind in (1, 3), kind in (2, 3)
    if base not in _WKB_NAME:
        raise VectorError(f"unsupported WKB geometry type {t}")
    dims = 2 + hasz + hasm

    def pts(n, o):
        if n < 0 or o + n * dims * 8 > len(b):
            raise VectorError("WKB point count exceeds the data")
        out = []
        for i in range(n):
            v = struct.unpack(order + f"{dims}d", b[o + i * dims * 8:o + (i + 1) * dims * 8])
            out.append(v[:3] if hasz else v[:2])
        return out, o + n * dims * 8

    def count(o):
        if o + 4 > len(b):
            raise VectorError("WKB too short")
        return struct.unpack(order + "I", b[o:o + 4])[0], o + 4

    name = _WKB_NAME[base]
    if name == "Point":
        p, off = pts(1, off)
        return Geometry("Point", tuple(p[0])), off
    if name == "LineString":
        n, off = count(off)
        p, off = pts(n, off)
        return Geometry("LineString", p), off
    if name == "Polygon":
        nr, off = count(off)
        rings = []
        for _ in range(nr):
            n, off = count(off)
            p, off = pts(n, off)
            rings.append(p)
        return Geometry("Polygon", rings), off
    n, off = count(off)
    members = []
    for _ in range(n):
        g, off = _parse_wkb(b, off)
        members.append(g.coordinates)
    return Geometry(name, members), off


def parse_gpkg_blob(blob: bytes) -> Optional[Geometry]:
    """The geometry of a GeoPackageBinary value (None when flagged empty). Header: magic 'GP', version, flags, srs_id, envelope."""
    if blob is None:
        return None
    b = bytes(blob)
    if len(b) < 8 or b[:2] != b"GP":
        raise VectorError("not a GeoPackage geometry blob (no 'GP' magic)")
    flags = b[3]
    if flags & 0x20:
        raise VectorError("ExtendedGeoPackageBinary is not supported")
    env = (flags >> 1) & 7
    if env > 4:
        raise VectorError("invalid envelope indicator")
    off = 8 + (0, 32, 48, 48, 64)[env]
    if flags & 0x10:
        return None
    g, _ = _parse_wkb(b, off)
    return g


def list_geopackage_layers(path: str) -> List[str]:
    with contextlib.closing(_open_ro(path)) as con:
        return [r[0] for r in con.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features' ORDER BY table_name")]


def _open_ro(path: str) -> sqlite3.Connection:
    from pathlib import Path

    uri = Path(os.path.abspath(path)).as_uri() + "?mode=ro"
    try:
        return sqlite3.connect(uri, uri=True)
    except sqlite3.Error as e:
        raise VectorError(f"cannot open GeoPackage: {e}") from None


def read_geopackage(path: str, table: Optional[str] = None) -> FeatureCollection:
    """One feature table (``table``, else the first listed in gpkg_contents). The CRS tag is ``EPSG:n`` for an EPSG SRS, ``""`` for
    the undefined ones, else the definition text. The primary key becomes the feature id; other non-geometry columns the properties;
    BOOLEAN columns come back as bool. M values are dropped."""
    with contextlib.closing(_open_ro(path)) as con:
        try:
            tabs = [r[0] for r in con.execute("SELECT table_name FROM gpkg_contents WHERE data_type='features' ORDER BY table_name")]
        except sqlite3.Error:
            raise VectorError("not a GeoPackage (no gpkg_contents table)") from None
        if not tabs:
            raise VectorError("the GeoPackage has no feature tables")
        t = table or tabs[0]
        if t not in tabs:
            raise VectorError(f"no feature table {t!r}; the file has {tabs}")
        gc = con.execute("SELECT column_name, srs_id FROM gpkg_geometry_columns WHERE table_name=?", (t,)).fetchone()
        if gc is None:
            raise VectorError(f"table {t!r} has no gpkg_geometry_columns row")
        gcol, sid = gc
        sr = con.execute("SELECT organization, organization_coordsys_id, definition FROM gpkg_spatial_ref_sys WHERE srs_id=?", (sid,)).fetchone()
        if sr is None or sid in (-1, 0):
            crs = ""
        elif str(sr[0]).upper() == "EPSG":
            crs = f"EPSG:{sr[1]}"
        else:
            crs = sr[2]
        info = con.execute(f"PRAGMA table_info({_qi(t)})").fetchall()  # cid, name, type, notnull, dflt, pk
        pk = [c[1] for c in info if c[5]]
        names = [c[1] for c in info]
        types = {c[1]: (c[2] or "").upper() for c in info}
        fc = FeatureCollection([], crs, t)
        for row in con.execute(f"SELECT {', '.join(_qi(n) for n in names)} FROM {_qi(t)}"):
            rec = dict(zip(names, row))
            g = parse_gpkg_blob(rec[gcol]) if rec.get(gcol) is not None else None
            props = {}
            for n in names:
                if n == gcol or n in pk:
                    continue
                v = rec[n]
                if v is not None and types[n].startswith("BOOL"):
                    v = bool(v)
                props[n] = v
            fc.features.append(Feature(g, props, rec[pk[0]] if len(pk) == 1 else None))
    return fc


# ----------------------------------------------------------------------------------------
# DXF R12 (ASCII)
# ----------------------------------------------------------------------------------------
def _dxf_str(v) -> str:
    s = "".join(ch if (ch.isprintable() and ord(ch) < 127) else (" " if ch in "\r\n\t" else ("\\U+%04X" % ord(ch) if ord(ch) > 126 else "")) for ch in str(v))
    return s


def _dxf_layer(name: str) -> str:
    n = re.sub(r'[<>/\\":;?*|=`,\x00-\x1f]', "_", _dxf_str(name)).strip() or "0"
    if len(n) > 31:
        _warn(f"DXF layer name {n!r} cut to 31 characters")
        n = n[:31]
    return n


def write_dxf(fc: FeatureCollection, path: str, layer_field: str = "layer", label_fields: Sequence[str] = ("name",),
              label_height: Optional[float] = None, label_layer: Optional[str] = None, precision: int = 9) -> str:
    """AutoCAD R12 ASCII DXF (``$ACADVER AC1009``): HEADER (extents, point style), TABLES (CONTINUOUS line type, the layers
    with a colour each), ENTITIES: POINT, POLYLINE with VERTEX / SEQEND (closed flag for polygon rings), TEXT labels from the
    ``label_fields`` of point features. The layer is the ``layer_field`` property, else POINTS / LINES / AREAS. DXF has no CRS and
    no attribute table: only the labels survive, a polygon hole is a second closed polyline (nothing marks it as a hole), and
    non-ASCII characters are written as ``\\U+XXXX``. The coordinates are written as they are (use projected E / N for CAD)."""
    if fc.geographic:
        _warn("DXF has no CRS: lon / lat degrees are written as plain X / Y (CAD programs expect projected metres)")
    b = fc.bounds() or (0.0, 0.0, 0.0, 0.0)
    if label_height is None:
        diag = math.hypot(b[2] - b[0], b[3] - b[1])
        label_height = diag / 200.0 if diag > 0 else (1.0 if not fc.geographic else 0.0001)
    lines: List[str] = []

    def g(code: int, val) -> None:
        lines.append(f"{code:3d}")
        lines.append(val if isinstance(val, str) else (_fmt(val, precision) if isinstance(val, float) else str(val)))

    layer_names: Dict[str, int] = {"0": 7}

    def layer_of(f: Feature, default: str) -> str:
        n = _dxf_layer(str(f.properties.get(layer_field) or default))
        if n not in layer_names:
            layer_names[n] = 1 + (len(layer_names) - 1) % 6 if n != "0" else 7
        return n

    ents: List[str] = []
    saved, lines = lines, ents

    for f in fc.features:
        geom = f.geometry
        if geom is None:
            continue
        for part in geom.parts():
            fam = part.family
            lay = layer_of(f, {"point": "POINTS", "line": "LINES", "polygon": "AREAS"}[fam])
            if part.type == "Point":
                p = part.coordinates
                g(0, "POINT"); g(8, lay); g(10, float(p[0])); g(20, float(p[1])); g(30, float(p[2]) if len(p) > 2 else 0.0)
                txt = " ".join(str(f.properties[k]) for k in label_fields if f.properties.get(k) not in (None, ""))
                if txt:
                    ll = _dxf_layer(label_layer) if label_layer else lay
                    layer_names.setdefault(ll, 3)
                    g(0, "TEXT"); g(8, ll); g(10, float(p[0]) + label_height); g(20, float(p[1])); g(30, 0.0)
                    g(40, float(label_height)); g(1, _dxf_str(txt))
            else:
                rings = [part.coordinates] if part.type == "LineString" else part.coordinates
                for r in rings:
                    seq = list(r[:-1]) if (part.type == "Polygon" and len(r) > 1 and tuple(r[0]) == tuple(r[-1])) else list(r)
                    is3d = any(len(p) > 2 for p in seq)
                    g(0, "POLYLINE"); g(8, lay); g(66, 1); g(10, 0.0); g(20, 0.0); g(30, 0.0)
                    g(70, (1 if part.type == "Polygon" else 0) + (8 if is3d else 0))
                    for p in seq:
                        g(0, "VERTEX"); g(8, lay); g(10, float(p[0])); g(20, float(p[1])); g(30, float(p[2]) if len(p) > 2 else 0.0)
                        if is3d:
                            g(70, 32)
                    g(0, "SEQEND"); g(8, lay)
    lines = saved
    g(0, "SECTION"); g(2, "HEADER")
    g(9, "$ACADVER"); g(1, "AC1009")
    g(9, "$EXTMIN"); g(10, float(b[0])); g(20, float(b[1])); g(30, 0.0)
    g(9, "$EXTMAX"); g(10, float(b[2])); g(20, float(b[3])); g(30, 0.0)
    g(9, "$PDMODE"); g(70, 3)
    g(0, "ENDSEC")
    g(0, "SECTION"); g(2, "TABLES")
    g(0, "TABLE"); g(2, "LTYPE"); g(70, 1)
    g(0, "LTYPE"); g(2, "CONTINUOUS"); g(70, 0); g(3, "Solid line"); g(72, 65); g(73, 0); g(40, 0.0)
    g(0, "ENDTAB")
    g(0, "TABLE"); g(2, "LAYER"); g(70, len(layer_names))
    for n, col in layer_names.items():
        g(0, "LAYER"); g(2, n); g(70, 0); g(62, col); g(6, "CONTINUOUS")
    g(0, "ENDTAB")
    g(0, "ENDSEC")
    g(0, "SECTION"); g(2, "ENTITIES")
    lines.extend(ents)
    g(0, "ENDSEC")
    g(0, "EOF")
    with open(path, "w", encoding="ascii", newline="") as fh:
        fh.write("\r\n".join(lines) + "\r\n")
    return path


def _dxf_unescape(s: str) -> str:
    return re.sub(r"\\U\+([0-9A-Fa-f]{4})", lambda m: chr(int(m.group(1), 16)), s)


def read_dxf(path: str, crs: str = "") -> FeatureCollection:
    """POINT, LINE, POLYLINE (+ VERTEX / SEQEND; closed ones become Polygons), LWPOLYLINE and TEXT (a Point with ``text``) of the
    ENTITIES section. Properties: ``layer``, ``dxf_type`` (+ ``text``). Polygon-mesh / polyface meshes and everything else are
    skipped (counted in a warning). DXF has no CRS: pass ``crs`` to tag the result. Binary DXF is refused."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[:22] == b"AutoCAD Binary DXF\r\n\x1a\x00":
        raise VectorError("binary DXF is not supported")
    lines = _read_text(path).splitlines()
    if len(lines) % 2:
        lines.append("")
    pairs: List[Tuple[int, str]] = []
    for i in range(0, len(lines), 2):
        try:
            pairs.append((int(lines[i].strip()), lines[i + 1].strip()))
        except ValueError:
            raise VectorError(f"bad DXF group code at line {i + 1}") from None
    # the ENTITIES section
    start = next((i for i, (c, v) in enumerate(pairs) if c == 2 and v == "ENTITIES" and i > 0 and pairs[i - 1] == (0, "SECTION")), None)
    if start is None:
        raise VectorError("no ENTITIES section: not a DXF drawing")
    ents: List[Tuple[str, List[Tuple[int, str]]]] = []
    cur: Optional[Tuple[str, List[Tuple[int, str]]]] = None
    for c, v in pairs[start + 1:]:
        if c == 0:
            if v == "ENDSEC":
                break
            cur = (v, [])
            ents.append(cur)
        elif cur is not None:
            cur[1].append((c, v))

    def fl(v: str) -> float:
        try:
            return float(v)
        except ValueError:
            raise VectorError(f"bad DXF number {v!r}") from None

    def get(d, code, default=None):
        return next((v for c, v in d if c == code), default)

    fc = FeatureCollection([], crs, os.path.splitext(os.path.basename(path))[0])
    skipped = 0
    i = 0
    while i < len(ents):
        kind, d = ents[i]
        i += 1
        layer = get(d, 8, "0")
        props = {"layer": _dxf_unescape(layer), "dxf_type": kind}
        if kind == "POINT":
            fc.features.append(Feature(Geometry("Point", (fl(get(d, 10, "0")), fl(get(d, 20, "0")), fl(get(d, 30, "0")))), props))
        elif kind == "TEXT":
            props["text"] = _dxf_unescape(get(d, 1, ""))
            fc.features.append(Feature(Geometry("Point", (fl(get(d, 10, "0")), fl(get(d, 20, "0")))), props))
        elif kind == "LINE":
            fc.features.append(Feature(Geometry("LineString", [(fl(get(d, 10, "0")), fl(get(d, 20, "0")), fl(get(d, 30, "0"))),
                                                               (fl(get(d, 11, "0")), fl(get(d, 21, "0")), fl(get(d, 31, "0")))]), props))
        elif kind == "LWPOLYLINE":
            xs = [fl(v) for c, v in d if c == 10]
            ys = [fl(v) for c, v in d if c == 20]
            seq = list(zip(xs, ys))
            closed = int(get(d, 70, "0")) & 1
            _add_poly(fc, seq, bool(closed), props)
        elif kind == "POLYLINE":
            flags = int(get(d, 70, "0"))
            seq = []
            while i < len(ents) and ents[i][0] != "SEQEND":
                if ents[i][0] == "VERTEX" and not (int(get(ents[i][1], 70, "0")) & 16):
                    vd = ents[i][1]
                    seq.append((fl(get(vd, 10, "0")), fl(get(vd, 20, "0")), fl(get(vd, 30, "0"))) if flags & 8 else (fl(get(vd, 10, "0")), fl(get(vd, 20, "0"))))
                i += 1
            i += 1  # SEQEND
            if flags & (16 | 64):
                skipped += 1
            else:
                _add_poly(fc, seq, bool(flags & 1), props)
        else:
            skipped += 1
    if skipped:
        _warn(f"{skipped} DXF entities of other kinds (meshes, arcs, blocks...) were not read")
    return fc


def _add_poly(fc: FeatureCollection, seq: List[tuple], closed: bool, props: dict) -> None:
    if closed and len(seq) >= 3:
        fc.features.append(Feature(Geometry("Polygon", [close_ring(seq)]), props))
    elif len(seq) >= 2:
        fc.features.append(Feature(Geometry("LineString", seq), props))


# ----------------------------------------------------------------------------------------
# the toolkit's contacts <-> features
# ----------------------------------------------------------------------------------------
# property key -> dBase field name used by the shapefile of contacts (the names of contacts.to_shapefile where they exist)
CONTACT_DBF_NAMES: Dict[str, str] = {
    "name": "NAME", "line": "LINE", "ping": "PING", "time_utc": "TIME_UTC", "time_epoch": "EPOCH", "class": "CLASS", "class2": "CLASS2",
    "channel": "SIDE", "ground_range_m": "GRND_M", "altitude_m": "ALT_M", "length_m": "LENGTH_M", "width_m": "WIDTH_M",
    "height_m": "HEIGHT_M", "shadow_m": "SHADOW_M", "scour_m": "SCOUR_M", "kp": "KP", "heading": "HEADING", "stream": "STREAM",
    "easting": "EASTING", "northing": "NORTHING", "utm_zone": "UTM_ZONE", "area": "AREA", "block": "BLOCK", "tags": "TAGS",
    "notes": "NOTES", "picture": "PICTURE", "created": "CREATED"}
CONTACT_KEYS = tuple(CONTACT_DBF_NAMES)


def contact_properties(c, decimals: Optional[int] = None) -> Dict[str, Any]:
    """The properties of one :class:`sidescan.contacts.Contact` as numbers and text (machine keys, :data:`CONTACT_KEYS`). Empty
    optional values are None. ``decimals`` rounds the measurements."""
    from . import contacts as CT

    def r(v):
        return None if v is None else (round(float(v), decimals) if decimals is not None else float(v))

    return {
        "name": c.name, "line": c.line, "ping": int(c.ping), "time_utc": CT._utc(c.time), "time_epoch": float(c.time), "class": c.cls,
        "class2": c.cls2 or None, "channel": c.side, "ground_range_m": r(c.ground_m), "altitude_m": r(c.altitude_m),
        "length_m": r(c.length_m), "width_m": r(c.width_m), "height_m": r(c.height_m), "shadow_m": r(c.shadow_m),
        "scour_m": r(c.scour_m), "kp": None if c.kp is None else float(c.kp), "heading": None if c.heading is None else float(c.heading),
        "stream": c.stream or None, "easting": float(c.E), "northing": float(c.N), "utm_zone": f"{c.zone}{'N' if c.north else 'S'}",
        "area": c.area or None, "block": c.block or None, "tags": c.tags or None, "notes": c.notes or None,
        "picture": CT._picture(c) or None, "created": c.created or None}


def contacts_to_collection(contacts: Iterable, crs: str = "wgs84", decimals: Optional[int] = None) -> FeatureCollection:
    """Contacts as Point features. ``crs="wgs84"`` puts lon / lat in the geometry; ``"utm"`` puts the contacts' E / N (they must all
    be in one zone and hemisphere) and tags the collection ``EPSG:326xx`` / ``327xx``. The properties are :func:`contact_properties`."""
    cs = list(contacts)
    if crs.lower() == "utm":
        zones = {(int(c.zone), bool(c.north)) for c in cs}
        if len(zones) > 1:
            raise VectorError(f"contacts are in several UTM zones {sorted(zones)}: use crs='wgs84'")
        z = next(iter(zones), (1, True))
        fc = FeatureCollection([], utm_crs(*z), "contacts")
        for c in cs:
            fc.add(point(float(c.E), float(c.N)), contact_properties(c, decimals), c.number)
    elif crs.lower() in ("wgs84", "epsg:4326"):
        fc = FeatureCollection([], WGS84, "contacts")
        for c in cs:
            fc.add(point(float(c.lon), float(c.lat)), contact_properties(c, decimals), c.number)
    else:
        raise VectorError("crs must be 'wgs84' or 'utm'")
    return fc


_contact_alias_cache: Optional[Dict[str, str]] = None


def _contact_aliases() -> Dict[str, str]:
    """Normalised column name -> contact key: the machine keys, the dBase names and the titles the Contact Preferences / CSV use."""
    global _contact_alias_cache
    if _contact_alias_cache is None:
        from . import contacts as CT

        m: Dict[str, str] = {}
        for key, (title, _fn) in CT.FIELDS.items():
            m[_norm_header(title)] = key
        extra = {"comments": "notes", "class 1": "class", "contact id": "name", "picture file": "picture", "x easting": "easting",
                 "y northing": "northing", "dimension l x w x h m": "dimensions"}
        m.update(extra)
        for k, d in CONTACT_DBF_NAMES.items():
            m[_norm_header(d)] = k
            m[_norm_header(k)] = k
        m[_norm_header("ground_m")] = "ground_range_m"
        _contact_alias_cache = m
    return _contact_alias_cache


def _opt_float(v) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def collection_to_contacts(fc: FeatureCollection, line: str = "", start_number: int = 1) -> Tuple[List[Any], List[str]]:
    """Contacts from the Point features of ``fc`` (properties found under the machine keys, the dBase names of
    :data:`CONTACT_DBF_NAMES` or the column titles of the toolkit's own CSV / GeoJSON export). Returns ``(contacts, notes)`` where
    ``notes`` says what was skipped or guessed (non-point features, missing ping / time, ...). The contact number comes from a
    name like ``C012`` (else counts up from ``start_number``); any other name is kept as the label. Position: lon / lat from the
    geometry (WGS84 or WGS84 UTM collections); E, N and zone from the properties, else computed. Contacts are not attached to a
    ContactBook: pass them to ``ContactSet.add`` or ``ContactBook.line(...).add`` yourself."""
    from . import contacts as CT
    from .geo import latlon_to_utm

    alias = _contact_aliases()
    notes: List[str] = []
    wgs = to_wgs84(fc)
    out: List[Any] = []
    taken: set = set()
    nxt = start_number
    skipped = 0
    for idx, f in enumerate(wgs.features):
        if f.geometry is None or f.geometry.type != "Point":
            skipped += 1
            continue
        lon, lat = float(f.geometry.coordinates[0]), float(f.geometry.coordinates[1])
        p: Dict[str, Any] = {}
        for k, v in f.properties.items():
            key = alias.get(_norm_header(k))
            if key and key not in p:
                p[key] = v
        name = str(p.get("name") or "").strip()
        m = re.fullmatch(r"[Cc](\d+)", name)
        number = int(m.group(1)) if m else None
        label = "" if (m or not name) else name
        if number is None or number in taken:
            while nxt in taken:
                nxt += 1
            number = nxt
        taken.add(number)
        t = _opt_float(p.get("time_epoch"))
        if t is None and p.get("time_utc"):
            iso = _iso_time(p["time_utc"])
            if iso:
                t = _dt.datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=_dt.timezone.utc).timestamp()
        if t is None:
            t = 0.0
            notes.append(f"feature {idx}: no time, set to 0")
        gr = _opt_float(p.get("ground_range_m")) or 0.0
        side = str(p.get("channel") or "").lower()
        if side.startswith("port") and gr > 0:
            gr = -gr
        e, n_ = _opt_float(p.get("easting")), _opt_float(p.get("northing"))
        zone, north = None, True
        zt = str(p.get("utm_zone") or "")
        zm = re.fullmatch(r"\s*(\d{1,2})\s*([NSns]?)\s*", zt)
        if zm:
            zone, north = int(zm.group(1)), zm.group(2).upper() != "S"
        if e is None or n_ is None or zone is None:
            ee, nn, zone, north = latlon_to_utm(lat, lon)
            e, n_ = float(ee), float(nn)
        c = CT.Contact(number=number, line=str(p.get("line") or line), ping=int(_opt_float(p.get("ping")) or 0), time=float(t), ground_m=float(gr),
                       E=float(e), N=float(n_), zone=int(zone), north=bool(north), lat=lat, lon=lon,
                       altitude_m=_opt_float(p.get("altitude_m")), stream=str(p.get("stream") or ""), cls=str(p.get("class") or "Other"),
                       length_m=_opt_float(p.get("length_m")), width_m=_opt_float(p.get("width_m")), height_m=_opt_float(p.get("height_m")),
                       shadow_m=_opt_float(p.get("shadow_m")), notes=str(p.get("notes") or ""), tags=str(p.get("tags") or ""),
                       image=os.path.basename(str(p.get("picture") or "")), created=str(p.get("created") or ""),
                       kp=_opt_float(p.get("kp")), heading=_opt_float(p.get("heading")), scour_m=_opt_float(p.get("scour_m")),
                       cls2=str(p.get("class2") or ""), area=str(p.get("area") or ""), block=str(p.get("block") or ""), label=label)
        out.append(c)
    if skipped:
        notes.append(f"{skipped} feature(s) without a point geometry were skipped")
    return out, notes


def track_feature(lon: Sequence[float], lat: Sequence[float], properties: Optional[dict] = None) -> Feature:
    """A LineString feature from track / route arrays of longitude and latitude (NaN positions are dropped)."""
    pts = [(float(a), float(b)) for a, b in zip(lon, lat) if math.isfinite(a) and math.isfinite(b)]
    return Feature(Geometry("LineString", pts), dict(properties or {}))


# ----------------------------------------------------------------------------------------
# by file extension
# ----------------------------------------------------------------------------------------
def _w_shp(fc, path, **kw):
    return write_shapefile(fc, path, **kw)


READERS: Dict[str, Callable[..., FeatureCollection]] = {
    ".geojson": read_geojson, ".json": read_geojson, ".csv": read_csv, ".txt": read_csv, ".xyz": read_csv, ".dat": read_csv,
    ".tsv": read_csv, ".gpx": read_gpx, ".kml": read_kml, ".kmz": read_kml, ".shp": read_shapefile, ".dxf": read_dxf,
    ".gpkg": read_geopackage}
WRITERS: Dict[str, Callable[..., Any]] = {
    ".geojson": write_geojson, ".json": write_geojson, ".csv": write_csv, ".txt": write_csv, ".xyz": write_csv, ".gpx": write_gpx,
    ".kml": write_kml, ".kmz": write_kml, ".shp": _w_shp, ".dxf": write_dxf, ".gpkg": write_geopackage}


def read_vector(path: str, **kw) -> FeatureCollection:
    """Read any supported file, by its extension (.geojson .json .csv .txt .xyz .dat .tsv .gpx .kml .kmz .shp .dxf .gpkg)."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in READERS:
        raise VectorError(f"unknown vector file type {ext!r}")
    return READERS[ext](path, **kw)


def write_vector(fc: FeatureCollection, path: str, **kw) -> List[str]:
    """Write by extension; returns the files written (a shapefile is several)."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in WRITERS:
        raise VectorError(f"unknown vector file type {ext!r}")
    r = WRITERS[ext](fc, path, **kw)
    return list(r) if isinstance(r, list) else [r]
