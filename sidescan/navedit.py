"""Manual navigation edits: nudge part of a line by hand so its features meet those of the next line.

An edit is a stretch of the line between two **anchors** (``t0``, ``t1``; the track is not moved
there) with any number of **vertices** between them. Each vertex carries a shift in metres
(east, north) and optionally a heading change in degrees. The shift is interpolated smoothly
(monotone cubic, so no overshoot) from zero at one anchor, through the vertices, to zero at the
other, and added to the whole swath of every ping in between: the swath follows the nav line, exactly
as when a vertex is dragged in a nav editor. The heading change is interpolated the same way and
added to the heading of those pings, which turns their swath about the fish position.

Edits are stored next to the data file (``<file>.navedit.json``) and picked up automatically by the
mosaic commands and the viewer. They are shifts of the *filtered* track, so they stay valid when the
filter settings change a little; they are tied to the ping times, not to ping numbers.
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

SIDECAR_SUFFIX = ".navedit.json"
_MIN_GAP_S = 0.5  # vertices closer than this to each other or to an anchor are merged / refused


def sidecar_path(line_path) -> str:
    return str(line_path) + SIDECAR_SUFFIX


@dataclass
class NavEdit:
    """One edited stretch: anchors ``t0 < t1`` and vertices ``[t, dE, dN, dHeading]`` strictly between them
    (``dHeading`` in degrees, clockwise positive; vertices given with three values get 0)."""

    t0: float
    t1: float
    vertices: List[List[float]] = field(default_factory=list)

    def __post_init__(self):
        self.t0, self.t1 = float(self.t0), float(self.t1)
        if not self.t1 - self.t0 > 2 * _MIN_GAP_S:
            raise ValueError("an edit needs two anchors at least one second apart")
        vs = sorted(([float(v[0]), float(v[1]), float(v[2]), float(v[3]) if len(v) > 3 else 0.0] for v in self.vertices),
                    key=lambda v: v[0])
        for v in vs:
            if not (self.t0 + _MIN_GAP_S <= v[0] <= self.t1 - _MIN_GAP_S):
                raise ValueError("vertices must lie between the anchors")
        self.vertices = vs

    # -- editing ----------------------------------------------------------------------------
    def add_vertex(self, t: float, dE: Optional[float] = None, dN: Optional[float] = None, dH: Optional[float] = None) -> int:
        """Add a vertex at time ``t`` and return its index. Without an offset it starts on the current
        correction curve, so the line does not jump. A vertex already within 0.5 s is reused."""
        t = float(t)
        if not (self.t0 + _MIN_GAP_S <= t <= self.t1 - _MIN_GAP_S):
            raise ValueError("a vertex must lie between the anchors")
        for i, v in enumerate(self.vertices):
            if abs(v[0] - t) < _MIN_GAP_S:
                return i
        if dE is None or dN is None:
            cE, cN = self.correction(np.array([t]))
            dE, dN = float(cE[0]), float(cN[0])
        if dH is None:
            dH = float(self.heading_correction(np.array([t]))[0])
        self.vertices.append([t, float(dE), float(dN), float(dH)])
        self.vertices.sort(key=lambda v: v[0])
        return next(i for i, v in enumerate(self.vertices) if v[0] == t)

    def move_vertex(self, i: int, dE: float, dN: float) -> None:
        self.vertices[i][1], self.vertices[i][2] = float(dE), float(dN)

    def set_vertex_heading(self, i: int, dH: float) -> None:
        self.vertices[i][3] = float(dH)

    def remove_vertex(self, i: int) -> None:
        del self.vertices[i]

    # -- evaluation -------------------------------------------------------------------------
    def correction(self, t) -> Tuple[np.ndarray, np.ndarray]:
        """Shift ``(dE, dN)`` in metres at times ``t`` (zero outside the anchors)."""
        t = np.asarray(t, float)
        dE = np.zeros(t.shape)
        dN = np.zeros(t.shape)
        if not self.vertices:
            return dE, dN
        kt = np.array([self.t0] + [v[0] for v in self.vertices] + [self.t1])
        kE = np.array([0.0] + [v[1] for v in self.vertices] + [0.0])
        kN = np.array([0.0] + [v[2] for v in self.vertices] + [0.0])
        inside = (t >= self.t0) & (t <= self.t1)
        if inside.any():
            dE[inside] = PchipInterpolator(kt, kE)(t[inside])
            dN[inside] = PchipInterpolator(kt, kN)(t[inside])
        return dE, dN

    def heading_correction(self, t) -> np.ndarray:
        """Heading change in degrees at times ``t`` (zero outside the anchors)."""
        t = np.asarray(t, float)
        dH = np.zeros(t.shape)
        if not self.vertices or not any(v[3] for v in self.vertices):
            return dH
        kt = np.array([self.t0] + [v[0] for v in self.vertices] + [self.t1])
        kH = np.array([0.0] + [v[3] for v in self.vertices] + [0.0])
        inside = (t >= self.t0) & (t <= self.t1)
        if inside.any():
            dH[inside] = PchipInterpolator(kt, kH)(t[inside])
        return dH

    def max_shift(self) -> float:
        return float(max((np.hypot(v[1], v[2]) for v in self.vertices), default=0.0))

    def max_heading(self) -> float:
        return float(max((abs(v[3]) for v in self.vertices), default=0.0))


@dataclass
class NavEditSet:
    """All edits of one line. Edits may not overlap."""

    zone: int
    north: bool = True
    edits: List[NavEdit] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not any(e.vertices for e in self.edits)

    def add_edit(self, t0: float, t1: float) -> int:
        t0, t1 = (float(t0), float(t1)) if t0 <= t1 else (float(t1), float(t0))
        new = NavEdit(t0, t1)
        for e in self.edits:
            if new.t0 < e.t1 and e.t0 < new.t1:
                raise ValueError("this stretch overlaps an existing edit; select that edit or remove it first")
        self.edits.append(new)
        self.edits.sort(key=lambda e: e.t0)
        return self.edits.index(new)

    def find(self, t: float) -> Optional[int]:
        """Index of the edit whose anchors enclose time ``t`` (or ``None``)."""
        for i, e in enumerate(self.edits):
            if e.t0 <= t <= e.t1:
                return i
        return None

    def remove_edit(self, i: int) -> None:
        del self.edits[i]

    def correction(self, t) -> Tuple[np.ndarray, np.ndarray]:
        t = np.asarray(t, float)
        dE = np.zeros(t.shape)
        dN = np.zeros(t.shape)
        for e in self.edits:
            a, b = e.correction(t)
            dE += a
            dN += b
        return dE, dN

    def heading_correction(self, t) -> np.ndarray:
        t = np.asarray(t, float)
        dH = np.zeros(t.shape)
        for e in self.edits:
            dH += e.heading_correction(t)
        return dH

    def copy(self) -> "NavEditSet":
        return NavEditSet.from_dict(self.to_dict())

    # -- persistence ------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "version": 1, "zone": int(self.zone), "north": bool(self.north),
            "note": "vertices are [time (unix s), shift east (m), shift north (m), heading change (deg)] of the filtered track, between two anchors",
            "edits": [{"t0": e.t0, "t1": e.t1, "vertices": [list(v) for v in e.vertices]} for e in self.edits],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NavEditSet":
        if int(d.get("version", 0)) != 1:
            raise ValueError("unsupported nav edit file version")
        return cls(zone=int(d["zone"]), north=bool(d.get("north", True)),
                   edits=[NavEdit(e["t0"], e["t1"], e.get("vertices", [])) for e in d.get("edits", [])])

    def save(self, path) -> None:
        tmp = str(path) + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.to_dict(), fh, indent=1)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path) -> "NavEditSet":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


def load_for(line_path) -> Optional[NavEditSet]:
    """The saved edits for a data file, or ``None`` if there are none."""
    p = sidecar_path(line_path)
    if not os.path.exists(p):
        return None
    es = NavEditSet.load(p)
    return None if es.is_empty else es


def apply_to_track(track, edits: Optional[NavEditSet]):
    """Return a copy of a :class:`~sidescan.mosaic.FishTrack` with the edits added to its positions."""
    if edits is None or edits.is_empty:
        return track
    if edits.zone != track.zone or edits.north != track.north:
        raise ValueError(f"nav edits are in UTM zone {edits.zone}{'N' if edits.north else 'S'} but the track is in "
                         f"{track.zone}{'N' if track.north else 'S'}")
    t = np.asarray(track.time, float)
    dE, dN = edits.correction(t)
    dH = edits.heading_correction(t)
    hdg = track.heading_deg
    if np.any(dH):
        hdg = np.mod(np.asarray(hdg, float) + dH, 360.0)
    return dataclasses.replace(track, E=np.asarray(track.E, float) + dE, N=np.asarray(track.N, float) + dN, heading_deg=hdg)
