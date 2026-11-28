"""Merge the mosaics of several lines into one seamless mosaic.

For each line the data are weighted by how good they are: data close to the track (higher signal, finer resolution) count
more than data at the far end of the swath, the nadir strip and the swath edges count less. Then

1. **gain matching** (optional): a single dB offset per line is solved from the overlaps so that the same seabed has the
   same brightness on both lines (median of the difference, weighted by overlap size; offsets are small and capped);
2. **blending**: each pixel is the weighted mean (linear amplitude) of the lines that cover it. ``sharpness`` sets how
   strongly the best line wins: 1 = smooth feathering over the whole overlap (hides gain differences, but features that
   are not perfectly registered show twice), larger values = nearly one line per pixel with only a short soft seam (crisp
   features, a visible seam if the gain differs). With the default 3 the overlap is mostly taken from the nearer line.

All lines must share the pixel size, the UTM zone, and the pixel grid (``build_mosaic(..., snap=True)``, the default).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from .mosaic import Mosaic

Progress = Optional[Callable[[str], None]]


@dataclass
class MergeSettings:
    gain_match: bool = True
    max_offset_db: float = 6.0  # largest gain correction applied to one line
    sharpness: float = 3.0  # >= 0.5; weight is raised to this power (1 = feather everything, large = best line wins)
    nadir_m: float = 10.0  # ground range over which the nadir strip fades in (0 = no fade)
    far_fade: float = 1.0  # 0 = range does not matter; 1 = weight falls linearly to ~0 at the far end of the swath
    edge_m: float = 3.0  # soft edge at the ends of the line and the swath border (0 = none)

    def validate(self) -> "MergeSettings":
        if self.sharpness < 0.5 or self.sharpness > 20:
            raise ValueError("sharpness must be between 0.5 and 20")
        if self.max_offset_db < 0:
            raise ValueError("max offset must be >= 0")
        if self.nadir_m < 0 or self.edge_m < 0 or not 0 <= self.far_fade <= 1:
            raise ValueError("nadir and edge distances must be >= 0 and far fade between 0 and 1")
        return self


@dataclass
class Source:
    """One line on the common pixel grid: dB image (NaN = no data) plus the nadir track."""

    name: str
    db: np.ndarray
    west: float
    north_edge: float
    pixel_m: float
    zone: int
    north: bool
    track_E: np.ndarray
    track_N: np.ndarray
    weight: Optional[np.ndarray] = field(default=None, repr=False)  # uint8, filled by :func:`line_weights`


def source_from_line(ln) -> Source:
    """A :class:`Source` from a processed ``viewer.LineData`` (uses its 16-bit levels)."""
    if ln.level is None:
        raise ValueError(f"{ln.name}: no level data; process the line again")
    lev = np.asarray(ln.level)  # dense (a tiled quick-look is filled out; mind the size of long lines)
    db = np.full(lev.shape, np.nan, np.float32)
    m = lev > 0
    db[m] = ln.db_lo + (lev[m].astype(np.float32) - 1.0) / 65534.0 * (ln.db_hi - ln.db_lo)
    return Source(ln.name, db, ln.west, ln.north_edge, ln.pixel_m, ln.zone, ln.north, ln.track_E, ln.track_N)


def source_from_mosaic(name: str, mos: Mosaic, track) -> Source:
    with np.errstate(invalid="ignore", divide="ignore"):
        db = (20.0 * np.log10(mos.data)).astype(np.float32)
    db[~np.isfinite(db)] = np.nan
    return Source(name, db, mos.west, mos.north_edge, mos.pixel_m, mos.zone, mos.north, np.asarray(track.E), np.asarray(track.N))


def _track_distance(src: Source) -> np.ndarray:
    """Distance (m) from every pixel to the nadir track (nearest track point), float32."""
    H, W = src.db.shape
    px = src.pixel_m
    x = (np.asarray(src.track_E, float) - src.west) / px
    y = (src.north_edge - np.asarray(src.track_N, float)) / px
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    mask = np.ones((H, W), bool)
    if x.size == 0:
        return np.full((H, W), np.inf, np.float32)
    # densify the polyline to <= 0.5 px between points
    seg = np.hypot(np.diff(x), np.diff(y))
    n = np.maximum(1, np.ceil(seg / 0.5).astype(int))
    xs = np.concatenate([np.linspace(x[i], x[i + 1], n[i], endpoint=False) for i in range(x.size - 1)] + [x[-1:]]) if x.size > 1 else x
    ys = np.concatenate([np.linspace(y[i], y[i + 1], n[i], endpoint=False) for i in range(x.size - 1)] + [y[-1:]]) if x.size > 1 else y
    c, r = np.round(xs).astype(int), np.round(ys).astype(int)
    k = (c >= 0) & (c < W) & (r >= 0) & (r < H)
    if not k.any():  # the track is outside the picture (can happen if the picture was cropped): use the data centroid
        yy, xx = np.nonzero(np.isfinite(src.db))
        if yy.size == 0:
            return np.full((H, W), np.inf, np.float32)
        r, c, k = np.array([int(yy.mean())]), np.array([int(xx.mean())]), np.array([True])
    mask[r[k], c[k]] = False
    return (ndimage.distance_transform_edt(mask) * px).astype(np.float32)


def line_weights(src: Source, st: MergeSettings) -> np.ndarray:
    """Quality weight 0..1 of every pixel of a line (uint8 0..255; 0 where there is no data)."""
    valid = np.isfinite(src.db)
    w = np.zeros(src.db.shape, np.float32)
    if not valid.any():
        return w.astype(np.uint8)
    r = _track_distance(src)
    rmax = float(np.percentile(r[valid], 99.5))
    rmax = max(rmax, src.pixel_m * 4)
    w[:] = 1.0
    if st.far_fade > 0:
        w *= np.clip(1.0 - st.far_fade * (r / rmax) * 0.95, 0.02, 1.0)
    if st.nadir_m > 0:
        t = np.clip(r / st.nadir_m, 0.0, 1.0)
        w *= (t * t * (3.0 - 2.0 * t)).astype(np.float32)  # smoothstep
    if st.edge_m > 0:
        e = ndimage.distance_transform_edt(np.pad(valid, 1, constant_values=False))[1:-1, 1:-1] * src.pixel_m
        w *= np.clip(e / st.edge_m, 0.0, 1.0)
    w = np.where(valid, np.maximum(w, 1.0 / 255.0), 0.0)
    return np.clip(np.round(w * 255.0), 0, 255).astype(np.uint8)


def _overlap(a: Source, b: Source):
    """Index slices of the pixel overlap of two sources on the common grid, or None."""
    px = a.pixel_m
    dc = int(round((b.west - a.west) / px))
    dr = int(round((a.north_edge - b.north_edge) / px))  # b's row 0 is dr rows below a's row 0
    Ha, Wa = a.db.shape
    Hb, Wb = b.db.shape
    c0, c1 = max(0, dc), min(Wa, dc + Wb)
    r0, r1 = max(0, dr), min(Ha, dr + Hb)
    if c1 <= c0 or r1 <= r0:
        return None
    return (slice(r0, r1), slice(c0, c1)), (slice(r0 - dr, r1 - dr), slice(c0 - dc, c1 - dc))


def match_gains(srcs: Sequence[Source], st: MergeSettings, min_px: int = 2000, say: Progress = None) -> Tuple[np.ndarray, List[Tuple[int, int, float, int]]]:
    """dB offset per line from the overlaps. Returns ``(offsets, pairs)``; pairs are ``(i, j, median(i - j), n_pixels)``."""
    n = len(srcs)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            ov = _overlap(srcs[i], srcs[j])
            if ov is None:
                continue
            (ra, ca), (rb, cb) = ov
            ok = (srcs[i].weight[ra, ca] > 60) & (srcs[j].weight[rb, cb] > 60)
            m = int(ok.sum())
            if m < min_px:
                continue
            d = srcs[i].db[ra, ca][ok] - srcs[j].db[rb, cb][ok]
            if d.size > 400_000:
                d = d[:: d.size // 400_000]
            pairs.append((i, j, float(np.median(d)), m))
    return solve_offsets(pairs, n, st)


def solve_offsets(pairs, n: int, st: MergeSettings) -> Tuple[np.ndarray, List[Tuple[int, int, float, int]]]:
    """The dB offset of every line from the overlap medians ``pairs`` = ``(i, j, median(i - j), n_pixels)`` (least squares)."""
    off = np.zeros(n)
    if not pairs:
        return off, pairs
    rows, rhs, wts = [], [], []
    nmax = max(p[3] for p in pairs)
    for i, j, d, m in pairs:
        r = np.zeros(n)
        r[i], r[j] = 1.0, -1.0
        rows.append(r)
        rhs.append(d)
        wts.append(math.sqrt(m / nmax))
    for i in range(n):  # weak pull to zero: ties independent groups of lines and fixes the mean
        r = np.zeros(n)
        r[i] = 1.0
        rows.append(r)
        rhs.append(0.0)
        wts.append(1e-2)
    A, b, w = np.array(rows), np.array(rhs), np.array(wts)
    sol, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
    off = np.clip(sol, -st.max_offset_db, st.max_offset_db)
    # a line gets the correction that makes it equal the others, i.e. we *subtract* the solved offset
    return -off, pairs


def merge_sources(srcs: Sequence[Source], st: Optional[MergeSettings] = None, say: Progress = None) -> Tuple[Mosaic, Dict[str, object]]:
    """Merge lines into one :class:`~sidescan.mosaic.Mosaic` (linear amplitude, NaN = no data) and a report."""
    st = (st or MergeSettings()).validate()
    say = say or (lambda s: None)
    if not srcs:
        raise ValueError("nothing to merge")
    px = srcs[0].pixel_m
    for s in srcs:
        if abs(s.pixel_m - px) > 1e-9:
            raise ValueError("all lines must have the same pixel size")
        if (s.zone, s.north) != (srcs[0].zone, srcs[0].north):
            raise ValueError("all lines must be in the same UTM zone")
        if abs(round(s.west / px) - s.west / px) > 1e-3 or abs(round(s.north_edge / px) - s.north_edge / px) > 1e-3:
            raise ValueError(f"{s.name}: pixel grid is not aligned to a multiple of {px:g} m; process the line again")
    say("weights…")
    for s in srcs:
        s.weight = line_weights(s, st)
    offsets = np.zeros(len(srcs))
    pairs: List[Tuple[int, int, float, int]] = []
    if st.gain_match and len(srcs) > 1:
        say("matching gain between lines…")
        offsets, pairs = match_gains(srcs, st, say=say)
    west = min(s.west for s in srcs)
    north_edge = max(s.north_edge for s in srcs)
    east = max(s.west + s.db.shape[1] * px for s in srcs)
    south = min(s.north_edge - s.db.shape[0] * px for s in srcs)
    W, H = int(round((east - west) / px)), int(round((north_edge - south) / px))
    if H * W > 3e8:
        raise ValueError(f"merged mosaic would be {W} x {H} pixels; use a larger pixel size")
    num = np.zeros((H, W), np.float32)
    den = np.zeros((H, W), np.float32)
    say("blending…")
    for s, o in zip(srcs, offsets):
        c0 = int(round((s.west - west) / px))
        r0 = int(round((north_edge - s.north_edge) / px))
        h, w = s.db.shape
        wt = (s.weight.astype(np.float32) / 255.0) ** st.sharpness
        valid = s.weight > 0
        lin = np.zeros((h, w), np.float32)
        lin[valid] = np.power(10.0, (s.db[valid] + o) / 20.0)
        num[r0 : r0 + h, c0 : c0 + w] += lin * wt
        den[r0 : r0 + h, c0 : c0 + w] += wt
    with np.errstate(invalid="ignore", divide="ignore"):
        data = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan).astype(np.float32)
    mos = Mosaic(data=data, pixel_m=px, west=west, north_edge=north_edge, zone=srcs[0].zone, north=srcs[0].north)
    report = {
        "lines": [s.name for s in srcs],
        "offsets_db": [float(o) for o in offsets],
        "pairs": [(srcs[i].name, srcs[j].name, d, m) for i, j, d, m in pairs],
        "shape": (H, W),
        "covered_pct": float(np.isfinite(data).mean() * 100),
        "overlap_pct": float(((den > 0) & (_count(srcs, west, north_edge, H, W, px) > 1)).mean() * 100),
    }
    return mos, report


def _count(srcs, west, north_edge, H, W, px) -> np.ndarray:
    n = np.zeros((H, W), np.uint8)
    for s in srcs:
        c0 = int(round((s.west - west) / px))
        r0 = int(round((north_edge - s.north_edge) / px))
        h, w = s.db.shape
        n[r0 : r0 + h, c0 : c0 + w] += (s.weight > 0).astype(np.uint8)
    return n


def describe(report: Dict[str, object]) -> List[str]:
    out = [f"merged {len(report['lines'])} lines: {report['shape'][1]} x {report['shape'][0]} px, {report['covered_pct']:.0f} % covered, "
           f"{report['overlap_pct']:.0f} % covered by more than one line"]
    for n, o in zip(report["lines"], report["offsets_db"]):
        out.append(f"  gain {o:+.2f} dB  {n}")
    for a, b, d, m in report["pairs"]:
        out.append(f"  overlap {a} / {b}: {m} px, difference {d:+.2f} dB before matching")
    return out
