"""Contacts (targets): features picked on the waterfall, with position, size, class and notes.

A contact belongs to one line and is kept beside it in ``<file>.contacts.json`` (a picture of each, cut from the waterfall, goes in
``<file>.contacts/``). It stores where it was picked (ping time and ground range from the track), so its map position can be
recomputed whenever the navigation of the line changes. The contacts of all lines are listed and exported together: CSV, GeoJSON,
KML, Shapefile, and a PDF report with the pictures.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import struct
from dataclasses import asdict, dataclass, field, fields
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import safefile
from . import streamnames as SN

SIDECAR_SUFFIX = ".contacts.json"
IMAGE_DIR_SUFFIX = ".contacts"
DEFAULT_CLASSES = ("Boulder", "Debris", "Cable", "Pipeline", "Wreck", "Anchor scar", "Trawl mark", "Rock outcrop", "Sand wave",
                   "Scour", "Other")


def sidecar_path(line_path) -> str:
    return str(line_path) + SIDECAR_SUFFIX


def image_dir(line_path) -> str:
    return str(line_path) + IMAGE_DIR_SUFFIX


def height_from_shadow(shadow_m: float, ground_range_m: float, altitude_m: float) -> float:
    """Height of an object above a flat seabed from the length of its shadow: ``H = S h / (R + S)`` with the fish ``h`` above the
    seabed, ``R`` the ground range to the object's base and ``S`` the shadow length measured along the ground."""
    r, s, h = abs(float(ground_range_m)), float(shadow_m), float(altitude_m)
    if s <= 0 or h <= 0 or r < 0:
        raise ValueError("shadow length and altitude must be positive")
    return s * h / (r + s)


@dataclass
class Contact:
    number: int
    line: str  # file name of the line
    ping: int  # ping number of the picked ping
    time: float  # epoch seconds of the ping
    ground_m: float  # signed ground range from the track (port negative)
    E: float
    N: float
    zone: int
    north: bool
    lat: float
    lon: float
    altitude_m: Optional[float] = None
    stream: str = ""
    cls: str = "Other"
    length_m: Optional[float] = None
    width_m: Optional[float] = None
    height_m: Optional[float] = None
    shadow_m: Optional[float] = None
    notes: str = ""
    tags: str = ""
    image: str = ""  # file name inside <line>.contacts/ of the picture used in the exports and the report
    created: str = ""
    kp: Optional[float] = None  # kilometre post at the picked ping, if the file records one
    capture: str = ""  # file name of the stored waterfall patch the picture is rendered from (see sidescan.contactimage)
    view: dict = field(default_factory=dict)  # field of view, brightness, palette, frame of the picture
    meas: dict = field(default_factory=dict)  # drawn length / width / shadow segments (metres from the contact)
    heading: Optional[float] = None  # track heading (deg true) at the pick: orients the picture, for positions read under the cursor
    scour_m: Optional[float] = None  # depth of a scour pit round the object
    cls2: str = ""  # second classification
    area: str = ""
    block: str = ""
    label: str = ""  # the contact ID as named by the user (empty: C001 from the number)
    show: bool = True  # Contact Manager "Display": the contact is shown on the map
    rotate_label: bool = False  # label drawn along the track direction
    draw_label: bool = True
    draw_symbol: bool = True
    label_pos: str = ""  # where the ID is drawn from the contact: right, left, top, bottom ("" = as set in the Contact Preferences)
    path: str = field(default="", repr=False, compare=False)  # full path of the line (not stored: the sidecar sits beside it)

    @property
    def stem(self) -> str:
        """Fixed base name of the files of this contact (picture, capture): they do not change when the contact is renamed."""
        return f"C{self.number:03d}"

    @property
    def name(self) -> str:
        """The contact ID shown everywhere: as named by the user, else C001, C002, ..."""
        return self.label or self.stem

    @property
    def side(self) -> str:
        return "port" if self.ground_m < 0 else "stbd"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("path", None)
        return d

    @classmethod
    def from_dict(cls, d: dict, path: str = "") -> "Contact":
        keys = {f.name for f in fields(cls)} - {"path"}
        c = cls(**{k: v for k, v in d.items() if k in keys})
        c.path = path
        return c

    def size_text(self, decimals: int = 2) -> str:
        parts = [f"{v:.{decimals}f}" if v is not None else "-" for v in (self.length_m, self.width_m, self.height_m)]
        return " x ".join(parts) if any(v is not None for v in (self.length_m, self.width_m, self.height_m)) else ""


# ----------------------------------------------------------------------------------------
# one line's contacts (the sidecar)
# ----------------------------------------------------------------------------------------
class ContactSet:
    def __init__(self, line_path: str):
        self.path = os.path.abspath(line_path)
        self.contacts: List[Contact] = []
        self.dirty = False
        self.damaged = False  # the sidecar existed but could not be read completely (a copy is kept before it is replaced)
        self.skipped = 0  # contacts of a readable sidecar that were left out because they are malformed

    @classmethod
    def load(cls, line_path: str) -> "ContactSet":
        """The contacts of a line. A contact that cannot be read is skipped (``skipped`` counts them) instead of hiding the others; a
        sidecar that cannot be read at all gives no contacts and ``damaged`` is True. In both cases the next :meth:`save` first keeps a
        copy of the old file (``<sidecar>.damaged-<date time>``), so nothing is lost for good."""
        cs = cls(line_path)
        try:
            with open(sidecar_path(cs.path)) as fh:
                data = json.load(fh)
            items = data.get("contacts", [])
        except FileNotFoundError:
            return cs
        except (OSError, ValueError, AttributeError, UnicodeDecodeError):
            cs.damaged = True
            return cs
        if not isinstance(items, list):
            cs.damaged = True
            return cs
        for d in items:
            try:
                cs.contacts.append(Contact.from_dict(d, cs.path))
            except (TypeError, KeyError, ValueError, AttributeError):
                cs.skipped += 1
        cs.damaged = cs.skipped > 0
        return cs

    def save(self) -> Optional[str]:
        """Write the sidecar (removed when there is no contact left). Returns its path, or None."""
        sp = sidecar_path(self.path)
        if self.damaged:
            safefile.keep_copy(sp)
            self.damaged = False
        if not self.contacts:
            if os.path.exists(sp):
                os.remove(sp)
            self.dirty = False
            return None
        tmp = sp + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"version": 1, "contacts": [c.to_dict() for c in self.contacts]}, fh, indent=1)
        os.replace(tmp, sp)
        self.dirty = False
        return sp

    def add(self, c: Contact) -> Contact:
        c.path = self.path
        self.contacts.append(c)
        self.dirty = True
        return c

    def remove(self, number: int) -> Optional[Contact]:
        for i, c in enumerate(self.contacts):
            if c.number == number:
                self.dirty = True
                gone = self.contacts.pop(i)
                if gone.image:
                    try:
                        os.remove(os.path.join(image_dir(self.path), gone.image))
                    except OSError:
                        pass
                return gone
        return None


class ContactBook:
    """The contacts of every line that is open. Numbers are unique over the book (C001, C002, ...)."""

    def __init__(self):
        self.sets: Dict[str, ContactSet] = {}

    def line(self, line_path: str) -> ContactSet:
        ap = os.path.abspath(line_path)
        if ap not in self.sets:
            self.sets[ap] = ContactSet.load(ap)
        return self.sets[ap]

    def forget(self, line_path: str) -> None:
        self.sets.pop(os.path.abspath(line_path), None)

    def all(self) -> List[Contact]:
        return sorted((c for s in self.sets.values() for c in s.contacts), key=lambda c: c.number)

    def next_number(self) -> int:
        return max((c.number for c in self.all()), default=0) + 1

    def find(self, number: int) -> Optional[Contact]:
        return next((c for c in self.all() if c.number == number), None)

    def new_contact(self, line_path: str, **kw) -> Contact:
        c = Contact(number=self.next_number(), line=os.path.basename(line_path),
                    created=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), **kw)
        return self.line(line_path).add(c)

    def delete(self, number: int) -> bool:
        for s in self.sets.values():
            if s.remove(number) is not None:
                s.save()
                return True
        return False

    def save(self, c: Optional[Contact] = None) -> None:
        for s in self.sets.values():
            if s.dirty and (c is None or s.path == os.path.abspath(c.path)):
                s.save()

    def update(self, which: int, **changes) -> Contact:
        c = self.find(which)
        if c is None:
            raise KeyError(which)
        for k, v in changes.items():
            if not hasattr(c, k) or k in ("number", "path"):
                raise ValueError(f"cannot change {k}")
            setattr(c, k, v)
        self.sets[os.path.abspath(c.path)].dirty = True
        return c


# ----------------------------------------------------------------------------------------
# position and picture
# ----------------------------------------------------------------------------------------
def update_position(c: Contact, geom) -> bool:
    """Recompute E, N, lat, lon of a contact from its ping time and ground range on ``geom`` (a ``crosslink.LineGeometry`` of the
    current track). False if the time lies outside the track."""
    from .crosslink import position_on_track
    from .geo import utm_to_latlon

    if not (float(geom.t[0]) - 1.0 <= c.time <= float(geom.t[-1]) + 1.0):
        return False
    E, N = position_on_track(geom, c.time, c.ground_m)
    c.heading = float(geom.at(c.time)[2])
    la, lo = utm_to_latlon(np.array([E]), np.array([N]), geom.zone, geom.north)
    c.E, c.N, c.zone, c.north, c.lat, c.lon = E, N, int(geom.zone), bool(geom.north), float(la[0]), float(lo[0])
    return True


def move_contact(c: Contact, across_m: float, along_m: float, geom, spacing_m: Optional[float] = None) -> bool:
    """Move a contact by ``across_m`` (starboard +) and ``along_m`` (towards later pings +), metres in the frame of the track at the
    pick. The stored pick follows: the ground range changes by ``across_m``, the ping time moves ``along_m`` along the track
    (``spacing_m``, metres per ping, moves the ping number too), and the position, heading and lat / lon are worked out again from the
    track ``geom``, so the contact keeps following the track when the navigation changes. False (nothing changed) without a track, or
    if the new time lies outside it."""
    if geom is None or not (across_m or along_m) or not (float(geom.t[0]) - 1.0 <= c.time <= float(geom.t[-1]) + 1.0):
        return False
    old = (c.time, c.ground_m, c.ping, c.E, c.N, c.lat, c.lon, c.heading, c.zone, c.north)
    if along_m:
        s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(geom.E), np.diff(geom.N)))])
        s0 = float(np.interp(c.time, geom.t, s))
        c.time = float(np.interp(min(max(s0 + along_m, 0.0), float(s[-1])), s, geom.t))
        if spacing_m:
            c.ping = int(c.ping + round(along_m / spacing_m))
    c.ground_m = float(c.ground_m + across_m)
    if not update_position(c, geom):
        c.time, c.ground_m, c.ping, c.E, c.N, c.lat, c.lon, c.heading, c.zone, c.north = old
        return False
    return True


def crop_image(wd, row: float, range_m: float, *, half_m: float = 25.0, black: float = 0.0, white: float = 255.0, gamma: float = 1.0,
               lut: Optional[np.ndarray] = None, px_per_m: float = 6.0):
    """A picture of the waterfall around a point, true to scale (equal metres per pixel across and along the track) with a thin
    cross-hair ring at the contact. ``half_m`` is half the side of the picture; the black / white points and palette are those of the
    window. Returns a PIL image."""
    from PIL import Image, ImageDraw

    nrows, nbins = wd.img.shape
    dr = max(int(round(half_m / max(wd.spacing_m, 1e-3))), 2)
    dc = max(int(round(half_m / max(wd.bin_m, 1e-3))), 2)
    r0, r1 = int(round(row)) - dr, int(round(row)) + dr + 1
    c_mid = int(round((range_m - float(wd.range_m[0])) / wd.bin_m))
    c0, c1 = c_mid - dc, c_mid + dc + 1
    out_w, out_h = int(round(2 * half_m * px_per_m)), int(round(2 * half_m * px_per_m))
    src = np.zeros((r1 - r0, c1 - c0), np.uint8)  # 0 = no data where the window leaves the waterfall
    rr0, rr1, cc0, cc1 = max(r0, 0), min(r1, nrows), max(c0, 0), min(c1, nbins)
    if rr1 > rr0 and cc1 > cc0:
        src[rr0 - r0: rr1 - r0, cc0 - c0: cc1 - c0] = wd.img[rr0:rr1, cc0:cc1]
    x = (np.arange(256, dtype=np.float32) - black) / max(white - black, 1e-3)
    table = (np.clip(x, 0, 1) ** gamma * 255.0 + 0.5).astype(np.uint8)
    g = table[src]
    if lut is not None:
        rgb = np.asarray(lut, np.uint8)[g]
        rgb[src == 0] = (30, 30, 30)
        im = Image.fromarray(rgb, "RGB")
    else:
        g = np.where(src == 0, 30, g).astype(np.uint8)
        im = Image.fromarray(g, "L").convert("RGB")
    im = im.resize((out_w, out_h), Image.BILINEAR)
    d = ImageDraw.Draw(im)
    cx = cy = out_w // 2
    rad = max(6, int(1.5 * px_per_m))
    for col in ((0, 0, 0), (255, 220, 0)):
        w = 3 if col == (0, 0, 0) else 1
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=col, width=w)
    bar_m = 10.0 if half_m >= 20 else 5.0 if half_m >= 8 else 1.0  # a scale bar, bottom left
    bw = int(round(bar_m * px_per_m))
    x0, y0 = 8, out_h - 12
    d.rectangle([x0 - 2, y0 - 14, x0 + bw + 30, y0 + 6], fill=(0, 0, 0))
    d.line([x0, y0, x0 + bw, y0], fill=(255, 255, 255), width=2)
    d.line([x0, y0 - 3, x0, y0 + 3], fill=(255, 255, 255), width=1)
    d.line([x0 + bw, y0 - 3, x0 + bw, y0 + 3], fill=(255, 255, 255), width=1)
    d.text((x0 + bw + 4, y0 - 6), f"{bar_m:g} m", fill=(255, 255, 255))
    return im


# ----------------------------------------------------------------------------------------
# export
# ----------------------------------------------------------------------------------------
CSV_COLUMNS = ("name", "line", "ping", "time_utc", "class", "channel", "ground_range_m", "lat", "lon", "easting", "northing", "utm_zone",
               "length_m", "width_m", "height_m", "shadow_m", "altitude_m", "tags", "notes", "stream", "kp", "source_file", "picture", "class2", "area",
               "block", "scour_m", "heading")


def _utc(t: float) -> str:
    return _dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _n(v, f: str) -> str:
    return "" if v is None else format(v, f)


def _picture(c: "Contact") -> str:
    return os.path.join(image_dir(c.path), c.image) if (c.image and c.path) else ""


# every field a contact report / export can carry: key -> (title shown to the user, value as text)
FIELDS: Dict[str, Tuple[str, Callable[["Contact"], str]]] = {
    "name": ("Contact ID", lambda c: c.name), "line": ("Line", lambda c: c.line), "source_file": ("Source file", lambda c: c.path),
    "ping": ("Ping", lambda c: str(c.ping)), "time_utc": ("Time (UTC)", lambda c: _utc(c.time)),
    "class": ("Class 1", lambda c: c.cls), "class2": ("Class 2", lambda c: c.cls2),
    "channel": ("Channel (port / stbd)", lambda c: c.side), "stream": ("Stream", lambda c: SN.display(c.stream)),
    "ground_range_m": ("Ground range (m)", lambda c: f"{c.ground_m:.2f}"), "altitude_m": ("Fish altitude (m)", lambda c: _n(c.altitude_m, ".1f")),
    "lat": ("Latitude", lambda c: f"{c.lat:.8f}"), "lon": ("Longitude", lambda c: f"{c.lon:.8f}"),
    "lat_dms": ("Latitude (DMS)", lambda c: format_dms(c.lat, "NS")), "lon_dms": ("Longitude (DMS)", lambda c: format_dms(c.lon, "EW")),
    "easting": ("X (Easting)", lambda c: f"{c.E:.2f}"), "northing": ("Y (Northing)", lambda c: f"{c.N:.2f}"),
    "utm_zone": ("UTM zone", lambda c: f"{c.zone}{'N' if c.north else 'S'}"), "kp": ("KP", lambda c: _n(c.kp, ".4f")),
    "heading": ("Track heading", lambda c: _n(c.heading, ".1f")),
    "length_m": ("Length (m)", lambda c: _n(c.length_m, ".2f")), "width_m": ("Width (m)", lambda c: _n(c.width_m, ".2f")),
    "height_m": ("Height (m)", lambda c: _n(c.height_m, ".2f")), "dimensions": ("Dimension L x W x H (m)", lambda c: c.size_text()), "shadow_m": ("Shadow (m)", lambda c: _n(c.shadow_m, ".2f")),
    "scour_m": ("Scour (m)", lambda c: _n(c.scour_m, ".2f")), "area": ("Area", lambda c: c.area), "block": ("Block", lambda c: c.block),
    "tags": ("Tags", lambda c: c.tags), "notes": ("Comments", lambda c: c.notes), "picture": ("Picture file", _picture),
    "created": ("Created", lambda c: c.created),
}
ALL_COLUMNS = tuple(FIELDS)
MEASURE_FIELDS = ("length_m", "width_m", "height_m", "dimensions", "shadow_m", "scour_m")  # the sizes picked by the user: 1 or 2 decimals
DECIMALS = (1, 2)


def clean_decimals(v) -> int:
    """1 or 2 (the places of the measurement values in the outputs); anything else is 2."""
    try:
        return int(v) if int(v) in DECIMALS else 2
    except (TypeError, ValueError):
        return 2


def field_title(key: str) -> str:
    """The name of a field as the Contact Preferences list it (and as the CSV header / GeoJSON property / table heading shows it)."""
    return FIELDS[key][0]


def value(c: "Contact", key: str, decimals: int = 2) -> str:
    """The text of one field of a contact; the measurements (length, width, height, dimensions, shadow, scour) at ``decimals`` places."""
    if key in MEASURE_FIELDS:
        d = clean_decimals(decimals)
        if key == "dimensions":
            return c.size_text(d)
        return _n(getattr(c, key), f".{d}f")
    return FIELDS[key][1](c)


def clean_columns(columns: Optional[Sequence[str]]) -> Tuple[str, ...]:
    """The known fields of a requested column list, in order, once each (the default list if nothing usable is left)."""
    seen: List[str] = []
    for k in columns or ():
        if k in FIELDS and k not in seen:
            seen.append(k)
    return tuple(seen) or CSV_COLUMNS


def _row(c: Contact, columns: Optional[Sequence[str]] = None, decimals: int = 2) -> list:
    return [value(c, k, decimals) for k in (columns or CSV_COLUMNS)]


def to_csv(contacts: Sequence[Contact], path: str, columns: Optional[Sequence[str]] = None, decimals: int = 2) -> str:
    """CSV with the chosen ``columns`` (keys of :data:`FIELDS`, in that order; the default set if None). The header is the name each
    field has in the Contact Preferences ("Contact ID", "X (Easting)", ...); the measurements have ``decimals`` places (1 or 2)."""
    cols = clean_columns(columns) if columns else CSV_COLUMNS
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:  # utf-8-sig so Excel reads the notes right
        w = csv.writer(fh)
        w.writerow([field_title(k) for k in cols])
        for c in contacts:
            w.writerow(_row(c, cols, decimals))
    return path


def to_geojson(contacts: Sequence[Contact], path: str, columns: Optional[Sequence[str]] = None, decimals: int = 2) -> str:
    """GeoJSON points; the properties carry the field names of the Contact Preferences, and the measurements as numbers rounded to
    ``decimals`` places."""
    feats = []
    cols = clean_columns(columns) if columns else CSV_COLUMNS
    d = clean_decimals(decimals)
    for c in contacts:
        props = {field_title(k): v for k, v in zip(cols, _row(c, cols, d)) if k not in ("lat", "lon", "easting", "northing")}  # the geometry has them
        props.update({field_title(k): round(v, d) for k, v in (("length_m", c.length_m), ("width_m", c.width_m), ("height_m", c.height_m), ("shadow_m", c.shadow_m)) if v is not None})
        props = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in props.items()}  # NaN is not valid JSON
        located = np.isfinite(c.lon) and np.isfinite(c.lat)
        geom = {"type": "Point", "coordinates": [c.lon, c.lat]} if located else None  # RFC 7946: an unlocated feature has a null geometry
        feats.append({"type": "Feature", "geometry": geom, "properties": props})
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"type": "FeatureCollection", "features": feats}, fh, indent=1, ensure_ascii=False, allow_nan=False)
    return path


def _xml(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def to_kml(contacts: Sequence[Contact], path: str, decimals: int = 2) -> str:
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2"><Document><name>Sonar contacts</name>']
    for c in contacts:
        desc = f"{c.cls}; line {c.line}, ping {c.ping}, {_utc(c.time)} UTC"
        if c.size_text():
            desc += f"; size L x W x H {c.size_text(clean_decimals(decimals))} m"
        if c.notes:
            desc += f"; {c.notes}"
        if c.image and c.path:
            desc += f"; picture {os.path.join(image_dir(c.path), c.image)}"
        out.append(f"<Placemark><name>{_xml(c.name)}</name><description>{_xml(desc)}</description>"
                   f"<Point><coordinates>{c.lon:.8f},{c.lat:.8f},0</coordinates></Point></Placemark>")
    out.append("</Document></kml>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    return path


_WGS84_PRJ = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
              'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')


def to_shapefile(contacts: Sequence[Contact], base: str) -> List[str]:
    """Point shapefile in WGS84 (``base`` + .shp/.shx/.dbf/.prj), no extra libraries needed."""
    base = os.path.splitext(base)[0] if base.lower().endswith(".shp") else base
    pts = [(c.lon, c.lat) for c in contacts]
    n = len(pts)
    xs, ys = [p[0] for p in pts] or [0.0], [p[1] for p in pts] or [0.0]
    bbox = (min(xs), min(ys), max(xs), max(ys))

    def header(file_len_bytes: int) -> bytes:
        return (struct.pack(">7i", 9994, 0, 0, 0, 0, 0, file_len_bytes // 2) + struct.pack("<2i4d", 1000, 1, *bbox)
                + struct.pack("<4d", 0, 0, 0, 0))

    rec_len = 28  # 12 byte record header + 16 byte point record
    shp = header(100 + n * rec_len) + b"".join(
        struct.pack(">2i", i + 1, 10) + struct.pack("<i2d", 1, x, y) for i, (x, y) in enumerate(pts))
    shx = header(100 + n * 8) + b"".join(struct.pack(">2i", (100 + i * rec_len) // 2, 10) for i in range(n))
    schema = [("NAME", "C", 10, 0), ("LINE", "C", 60, 0), ("CLASS", "C", 24, 0), ("PING", "N", 10, 0), ("TIME_UTC", "C", 19, 0),
              ("SIDE", "C", 4, 0), ("GRND_M", "N", 10, 2), ("LENGTH_M", "N", 10, 2), ("WIDTH_M", "N", 10, 2), ("HEIGHT_M", "N", 10, 2),
              ("SHADOW_M", "N", 10, 2), ("NOTES", "C", 120, 0)]
    rec_size = 1 + sum(f[2] for f in schema)
    today = _dt.date.today()
    dbf = bytearray(struct.pack("<4BIHH20x", 3, today.year - 1900, today.month, today.day, n, 33 + 32 * len(schema), rec_size))
    for name, typ, ln, dec in schema:
        dbf += name.encode().ljust(11, b"\0") + typ.encode() + b"\0\0\0\0" + struct.pack("<2B14x", ln, dec)
    dbf += b"\r"

    def text(s, ln):
        return str(s).encode("ascii", "replace")[:ln].ljust(ln)

    def num(v, ln, dec):
        return (b" " * ln) if v is None else f"{v:{ln}.{dec}f}".encode()[-ln:]

    for c in contacts:
        dbf += b" " + text(c.name, 10) + text(c.line, 60) + text(c.cls, 24) + num(c.ping, 10, 0) + text(_utc(c.time), 19) + text(c.side, 4)
        dbf += num(c.ground_m, 10, 2) + num(c.length_m, 10, 2) + num(c.width_m, 10, 2) + num(c.height_m, 10, 2) + num(c.shadow_m, 10, 2)
        dbf += text(c.notes, 120)
    dbf += b"\x1a"
    paths = []
    for ext, data in ((".shp", shp), (".shx", shx), (".dbf", bytes(dbf)), (".prj", _WGS84_PRJ.encode())):
        with open(base + ext, "wb") as fh:
            fh.write(data)
        paths.append(base + ext)
    return paths


def read_shapefile_points(base: str) -> List[Tuple[float, float]]:
    """Points of a point shapefile (used to check what :func:`to_shapefile` wrote)."""
    with open(os.path.splitext(base)[0] + ".shp", "rb") as fh:
        b = fh.read()
    out, pos = [], 100
    while pos + 28 <= len(b):
        _, clen = struct.unpack(">2i", b[pos: pos + 8])
        typ, x, y = struct.unpack("<i2d", b[pos + 8: pos + 28])
        out.append((x, y))
        pos += 8 + clen * 2
    return out


def report_pdf(contacts: Sequence[Contact], path: str, title: str = "Side scan sonar contacts", per_page: int = 4,
               subtitle: str = "", logo: Optional[str] = None, columns: Optional[Sequence[str]] = None, decimals: int = 2) -> str:
    """A PDF with a summary table and then a page per ``per_page`` contacts: the picture from the waterfall and the details."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image

    a4 = (8.27, 11.69)
    dec = clean_decimals(decimals)
    with PdfPages(path) as pdf:
        rows_per = 28
        chunks = [contacts[i: i + rows_per] for i in range(0, max(len(contacts), 1), rows_per)] or [[]]
        for k, chunk in enumerate(chunks):
            fig = plt.figure(figsize=a4)
            fig.text(0.07, 0.95, title, fontsize=16, weight="bold")
            fig.text(0.07, 0.925, (subtitle + "   " if subtitle else "") + f"{len(contacts)} contact(s), generated "
                     f"{_dt.datetime.now(_dt.timezone.utc):%Y-%m-%d %H:%M} UTC", fontsize=8, color="#555")
            if logo and os.path.exists(logo):
                try:
                    ax = fig.add_axes([0.80, 0.915, 0.15, 0.06])
                    ax.imshow(Image.open(logo))
                    ax.axis("off")
                except OSError:
                    pass
            ax = fig.add_axes([0.05, 0.05, 0.9, 0.85])
            ax.axis("off")
            if columns:
                keys = clean_columns(columns)[:10]
                cols = [field_title(k) for k in keys]
                cells = [[value(c, k, dec)[-28:] if k in ("line", "source_file", "picture") else value(c, k, dec)[:40] for k in keys] for c in chunk]
                widths = [1.0 / len(keys)] * len(keys)
            else:
                cols = ["No", "Class", "Line", "Latitude", "Longitude", "L x W x H (m)"]
                cells = [[c.name, c.cls, c.line[-28:], f"{c.lat:.6f}", f"{c.lon:.6f}", c.size_text()] for c in chunk]
                widths = [0.07, 0.15, 0.32, 0.14, 0.15, 0.17]
            if cells:
                t = ax.table(cellText=cells, colLabels=cols, loc="upper center", cellLoc="left", colWidths=widths)
                t.auto_set_font_size(False)
                t.set_fontsize(7)
                t.scale(1, 1.35)
            else:
                ax.text(0.5, 0.9, "No contacts", ha="center")
            pdf.savefig(fig)
            plt.close(fig)
        for i in range(0, len(contacts), per_page):
            fig = plt.figure(figsize=a4)
            block = contacts[i: i + per_page]
            for j, c in enumerate(block):
                top = 0.96 - j * (0.92 / per_page)
                h = 0.92 / per_page - 0.015
                img_ax = fig.add_axes([0.05, top - h, 0.40, h])
                img_ax.axis("off")
                p = os.path.join(image_dir(c.path), c.image) if (c.image and c.path) else ""
                if p and os.path.exists(p):
                    img_ax.imshow(Image.open(p))
                else:
                    img_ax.text(0.5, 0.5, "no picture", ha="center", va="center", color="#888")
                    img_ax.set_xlim(0, 1)
                    img_ax.set_ylim(0, 1)
                tx = fig.add_axes([0.48, top - h, 0.47, h])
                tx.axis("off")
                lines = [f"{c.name}   {c.cls}" + (f" / {c.cls2}" if c.cls2 else ""), f"Source file: {c.path or c.line}",
                         f"Channel {'Port' if c.side == 'port' else 'Starboard'} ({SN.display(c.stream)})   ping {c.ping}   {_utc(c.time)} UTC"
                         + (f"   KP {c.kp:.3f}" if c.kp is not None else ""),
                         f"Ground range {abs(c.ground_m):.1f} m from the track" + (f"   fish altitude {c.altitude_m:.1f} m" if c.altitude_m is not None else ""),
                         f"Lat {c.lat:.6f}   Lon {c.lon:.6f}", f"X (E) {c.E:.1f}   Y (N) {c.N:.1f}   UTM {c.zone}{'N' if c.north else 'S'}",
                         "Length {}   Width {}   Height {}   Shadow {}".format(*(f"{v:.{dec}f} m" if v is not None else "-" for v in (c.length_m, c.width_m, c.height_m, c.shadow_m))),
                         (f"Scour depth {c.scour_m:.{dec}f} m" if c.scour_m is not None else ""),
                         "   ".join(f"{k}: {v}" for k, v in (("Area", c.area), ("Block", c.block)) if v),
                         f"Tags: {c.tags}" if c.tags else "", f"Comments: {c.notes}" if c.notes else ""]
                import textwrap

                y = 0.98
                for k, ln in enumerate([x for x in lines if x]):
                    for part in (textwrap.wrap(ln, 62) or [""])[:4]:
                        tx.text(0, y, part, fontsize=10 if k == 0 else 7.5, weight="bold" if k == 0 else "normal", va="top")
                        y -= 0.1 if k == 0 else 0.075
            pdf.savefig(fig)
            plt.close(fig)
    return path


EXPORTERS = {"csv": ("Comma separated (CSV)", ".csv"), "geojson": ("GeoJSON", ".geojson"), "kml": ("Google Earth KML", ".kml"),
             "shp": ("Shapefile (points)", ".shp"), "pdf": ("PDF report", ".pdf")}


def export(contacts: Sequence[Contact], fmt: str, path: str, **kw) -> List[str]:
    """Write contacts in ``fmt`` (csv, geojson, kml, shp, pdf). Returns the files written. ``columns`` (keys of :data:`FIELDS`) chooses and
    orders the fields of the CSV, the GeoJSON properties and the summary table of the PDF. ``decimals`` (1 or 2, default 2) is the number of
    places of the measurements (length, width, height, dimensions, shadow, scour) in the CSV, GeoJSON, KML and PDF."""
    cols = kw.pop("columns", None)
    dec = clean_decimals(kw.pop("decimals", 2))
    if fmt == "csv":
        return [to_csv(contacts, path, cols, dec)]
    if fmt == "geojson":
        return [to_geojson(contacts, path, cols, dec)]
    if fmt == "kml":
        return [to_kml(contacts, path, dec)]
    if fmt == "shp":
        return to_shapefile(contacts, path)
    if fmt == "pdf":
        return [report_pdf(contacts, path, columns=cols, decimals=dec, **kw)]
    raise ValueError(f"unknown export format {fmt}")


def format_dms(value: float, hemis: str) -> str:
    """Degrees, minutes, seconds of a latitude (``hemis`` = "NS") or longitude ("EW")."""
    h = hemis[0] if value >= 0 else hemis[1]
    v = abs(float(value))
    d = int(v)
    m = int((v - d) * 60)
    return f"{d}\u00b0 {m:02d}' {(v - d - m / 60.0) * 3600:05.2f}\" {h}"


def attribute_rows(c: Contact) -> List[Tuple[str, str]]:
    """The read-only attributes of a contact as (label, text) rows, for the contact editor."""
    n = lambda v, f: "-" if v is None else format(v, f)  # noqa: E731
    return [
        ("Contact", c.name), ("Source file", c.path or c.line), ("Line", c.line), ("Stream", SN.display(c.stream) or "-"),
        ("Channel", "Port" if c.side == "port" else "Starboard"), ("Ping number", str(c.ping)), ("Time (UTC)", _utc(c.time)),
        ("Ground range", f"{abs(c.ground_m):.2f} m from the track"), ("Fish altitude", n(c.altitude_m, ".2f") + (" m" if c.altitude_m is not None else "")),
        ("Track heading", n(c.heading, ".1f") + ("°" if c.heading is not None else "")),
        ("KP", n(c.kp, ".4f")), ("Latitude", f"{c.lat:.8f}    {format_dms(c.lat, 'NS')}"), ("Longitude", f"{c.lon:.8f}    {format_dms(c.lon, 'EW')}"),
        ("X (Easting)", f"{c.E:.2f} m"), ("Y (Northing)", f"{c.N:.2f} m"), ("UTM zone", f"{c.zone}{'N' if c.north else 'S'}"),
    ]
