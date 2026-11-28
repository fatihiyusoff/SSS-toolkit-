"""Merge the lines of a survey block tile by tile, so memory does not grow with the size of the block.

:func:`sidescan.merge.merge_sources` holds every line as a dense picture, makes a weight picture and a distance picture of the same
size for each, and blends into one dense picture of the whole block (it refuses more than 300 million pixels). For a block of long
diagonal lines that is far too much. Here each line is a :class:`~sidescan.mosaic.TiledMosaic` (only the tiles that hold data), and

1. the **weights** of a line are worked out tile by tile: the distance to the track by a nearest-point search (the same distances
   as the distance transform of the dense version, which also measures to the rounded track points), the distance to the edge of
   the data in a window with a border (only distances below ``edge_m`` matter, and they are the same in the window);
2. the **gain matching** looks at the overlap of two lines in bands of rows, in the same row-major order and with the same sampling
   as the dense version, so the same median comes out;
3. the **blending** is done for one tile of the merged picture at a time, adding the lines in their order with the same float
   operations as the dense version.

The result is a :class:`~sidescan.mosaic.TiledMosaic` on the same grid the dense merge would give, and the existing tile-by-tile
GeoTIFF writer saves it. ``tests/test_tiledmerge.py`` compares it with the dense merge.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import merge as M
from . import profiling
from . import mosaic as MZ
from .mosaic import TILE, Mosaic, TiledMosaic

Tile = Tuple[int, int]


@dataclass
class TiledSource:
    """One line on the common pixel grid as tiles of linear amplitude (NaN = no data), plus the nadir track."""

    name: str
    tm: TiledMosaic
    track_E: np.ndarray
    track_N: np.ndarray
    weight: Optional[Dict[Tile, np.ndarray]] = None  # uint8 tiles (0 = no data), filled by :func:`tiled_weights`
    r0: int = 0  # the line's row 0 / column 0 in the merged picture
    c0: int = 0

    @property
    def pixel_m(self) -> float:
        return self.tm.pixel_m

    @property
    def west(self) -> float:
        return self.tm.west

    @property
    def north_edge(self) -> float:
        return self.tm.north_edge

    @property
    def zone(self) -> int:
        return self.tm.zone

    @property
    def north(self) -> bool:
        return self.tm.north

    @property
    def shape(self) -> Tuple[int, int]:
        return self.tm.shape


def source_from_tiled(name: str, tm: TiledMosaic, track) -> TiledSource:
    return TiledSource(name, tm, np.asarray(track.E), np.asarray(track.N))


def tiled_from_dense(mos: Mosaic, tile: int = TILE) -> TiledMosaic:
    """A :class:`TiledMosaic` of a dense mosaic (empty tiles left out)."""
    H, W = mos.data.shape
    tiles = {}
    for ti in range(-(-H // tile)):
        for tj in range(-(-W // tile)):
            a = mos.data[ti * tile : (ti + 1) * tile, tj * tile : (tj + 1) * tile]
            if np.isfinite(a).any():
                tiles[(ti, tj)] = np.ascontiguousarray(a)
    return TiledMosaic(tiles, (H, W), tile, mos.pixel_m, mos.west, mos.north_edge, mos.zone, mos.north)


def _db(a: np.ndarray) -> np.ndarray:
    """dB of linear amplitudes, NaN where there is no data (as ``merge.source_from_mosaic``)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        db = (20.0 * np.log10(a)).astype(np.float32)
    db[~np.isfinite(db)] = np.nan
    return db


def _gather(tiles: Dict[Tile, np.ndarray], T: int, shape, r0: int, r1: int, c0: int, c1: int, dtype, fill=0) -> np.ndarray:
    """Cells ``[r0:r1, c0:c1]`` of tiles stored in a dict (``fill`` outside the picture and where there is no tile)."""
    H, W = shape
    out = np.full((r1 - r0, c1 - c0), fill, dtype)
    for ti in range(max(r0, 0) // T, -(-min(r1, H) // T)):
        for tj in range(max(c0, 0) // T, -(-min(c1, W) // T)):
            a = tiles.get((ti, tj))
            if a is None:
                continue
            ra, ca = ti * T, tj * T
            i0, i1, j0, j1 = max(r0, ra), min(r1, ra + a.shape[0]), max(c0, ca), min(c1, ca + a.shape[1])
            if i1 > i0 and j1 > j0:
                out[i0 - r0 : i1 - r0, j0 - c0 : j1 - c0] = a[i0 - ra : i1 - ra, j0 - ca : j1 - ca]
    return out


def _track_points(src: TiledSource) -> Optional[np.ndarray]:
    """The rounded pixel positions (column, row) of the densified track that lie inside the picture, as in the dense version."""
    tm = src.tm
    px = tm.pixel_m
    x = (np.asarray(src.track_E, float) - tm.west) / px
    y = (tm.north_edge - np.asarray(src.track_N, float)) / px
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size == 0:
        raise ValueError(f"{src.name}: the line has no track positions")
    if x.size > 1:
        seg = np.hypot(np.diff(x), np.diff(y))
        n = np.maximum(1, np.ceil(seg / 0.5).astype(int))
        xs = np.concatenate([np.linspace(x[i], x[i + 1], n[i], endpoint=False) for i in range(x.size - 1)] + [x[-1:]])
        ys = np.concatenate([np.linspace(y[i], y[i + 1], n[i], endpoint=False) for i in range(x.size - 1)] + [y[-1:]])
    else:
        xs, ys = x, y
    c, r = np.round(xs).astype(int), np.round(ys).astype(int)
    k = (c >= 0) & (c < tm.W) & (r >= 0) & (r < tm.H)
    if not k.any():
        return None
    return np.unique(np.column_stack([c[k], r[k]]), axis=0)


def tiled_weights(src: TiledSource, st: M.MergeSettings) -> Dict[Tile, np.ndarray]:
    """:func:`sidescan.merge.line_weights` of a line, tile by tile (uint8 tiles; a tile that holds no data has none)."""
    tm = src.tm
    T, px = tm.tile, tm.pixel_m
    H, W = tm.shape
    valid_of = {}
    for key, a in tm.tiles.items():
        v = np.isfinite(_db(a))
        if v.any():
            valid_of[key] = v
    if not valid_of:
        return {}
    pts = _track_points(src)
    if pts is None:  # the track is outside the picture: the centroid of the data, as in the dense version
        sr = sc = cnt = 0
        for (ti, tj), v in valid_of.items():
            rr, cc = np.nonzero(v)
            sr += int((rr + ti * T).sum())
            sc += int((cc + tj * T).sum())
            cnt += rr.size
        pts = np.array([[int(sc / cnt), int(sr / cnt)]])
    tree = cKDTree(pts.astype(np.float64))
    rvals, allr = {}, []
    for key, v in valid_of.items():  # distance to the nearest track point, only where there is data
        ti, tj = key
        rr, cc = np.nonzero(v)
        d, _ = tree.query(np.column_stack([cc + tj * T, rr + ti * T]).astype(np.float64), workers=-1)
        rv = (d * px).astype(np.float32)
        rvals[key] = rv
        allr.append(rv)
    rmax = float(np.percentile(np.concatenate(allr), 99.5))
    rmax = max(rmax, px * 4)
    halo = int(math.ceil(st.edge_m / px)) + 2 if st.edge_m > 0 else 0
    out = {}
    for key, v in valid_of.items():
        ti, tj = key
        h, w = v.shape
        r = np.zeros(v.shape, np.float32)
        r[v] = rvals[key]
        wt = np.ones(v.shape, np.float32)
        if st.far_fade > 0:
            wt *= np.clip(1.0 - st.far_fade * (r / rmax) * 0.95, 0.02, 1.0)
        if st.nadir_m > 0:
            t = np.clip(r / st.nadir_m, 0.0, 1.0)
            wt *= (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        if st.edge_m > 0:
            ra, ca = ti * T, tj * T
            vw = np.zeros((h + 2 * halo, w + 2 * halo), bool)  # the tile and a border; outside the picture there is no data
            win = _gather(tm.tiles, T, (H, W), ra - halo, ra + h + halo, ca - halo, ca + w + halo, np.float32, np.nan)
            vw[:] = np.isfinite(_db(win))
            if vw.all():
                e = np.full((h, w), np.inf)
            else:
                e = ndimage.distance_transform_edt(vw)[halo : halo + h, halo : halo + w] * px
            wt *= np.clip(e / st.edge_m, 0.0, 1.0)
        wt = np.where(v, np.maximum(wt, 1.0 / 255.0), 0.0)
        out[key] = np.clip(np.round(wt * 255.0), 0, 255).astype(np.uint8)
    return out


def _wwin(src: TiledSource, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    """The weights (uint8) of cells ``[r0:r1, c0:c1]`` of the line (0 outside it)."""
    return _gather(src.weight, src.tm.tile, src.tm.shape, r0, r1, c0, c1, np.uint8, 0)


def _dbwin(src: TiledSource, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    return _db(src.tm.window(r0, r1, c0, c1))


def match_gains_tiled(srcs: Sequence[TiledSource], st: M.MergeSettings, min_px: int = 2000, band: int = 256, say=None):
    """:func:`sidescan.merge.match_gains` with the overlaps read in bands of rows (same pixels, same order, same sampling)."""
    n = len(srcs)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = srcs[i], srcs[j]
            R0, R1 = max(a.r0, b.r0), min(a.r0 + a.shape[0], b.r0 + b.shape[0])
            C0, C1 = max(a.c0, b.c0), min(a.c0 + a.shape[1], b.c0 + b.shape[1])
            if R1 <= R0 or C1 <= C0:
                continue
            bands = [(r, min(r + band, R1)) for r in range(R0, R1, band)]

            def ok_of(r, rr):
                wa = _wwin(a, r - a.r0, rr - a.r0, C0 - a.c0, C1 - a.c0)
                wb = _wwin(b, r - b.r0, rr - b.r0, C0 - b.c0, C1 - b.c0)
                return (wa > 60) & (wb > 60)

            counts = [int(ok_of(r, rr).sum()) for r, rr in bands]
            m = sum(counts)
            if m < min_px:
                continue
            stride = m // 400_000 if m > 400_000 else 1
            picked, seen = [], 0
            for (r, rr), cnt in zip(bands, counts):
                if cnt == 0:
                    continue
                ok = ok_of(r, rr)
                da = _dbwin(a, r - a.r0, rr - a.r0, C0 - a.c0, C1 - a.c0)[ok]
                dbb = _dbwin(b, r - b.r0, rr - b.r0, C0 - b.c0, C1 - b.c0)[ok]
                d = da - dbb
                first = (-seen) % stride
                picked.append(d[first::stride])
                seen += d.size
            pairs.append((i, j, float(np.median(np.concatenate(picked))), m))
    return M.solve_offsets(pairs, n, st)


def merge_tiled(srcs: Sequence[TiledSource], st: Optional[M.MergeSettings] = None, say=None, tile: int = TILE, workers: Optional[int] = None):
    """Merge lines into one :class:`~sidescan.mosaic.TiledMosaic` (linear amplitude, NaN = no data) and a report, like
    :func:`sidescan.merge.merge_sources`."""
    st = (st or M.MergeSettings()).validate()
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
    nw = max(1, int(workers if workers is not None else MZ._workers))
    say("weights…")
    with profiling.stage("merge: weights"):
        for s in srcs:
            s.weight = tiled_weights(s, st)
    west = min(s.west for s in srcs)
    north_edge = max(s.north_edge for s in srcs)
    east = max(s.west + s.shape[1] * px for s in srcs)
    south = min(s.north_edge - s.shape[0] * px for s in srcs)
    W, H = int(round((east - west) / px)), int(round((north_edge - south) / px))
    for s in srcs:
        s.c0 = int(round((s.west - west) / px))
        s.r0 = int(round((north_edge - s.north_edge) / px))
    offsets = np.zeros(len(srcs))
    pairs: List[Tuple[int, int, float, int]] = []
    if st.gain_match and len(srcs) > 1:
        say("matching gain between lines…")
        with profiling.stage("merge: gain matching"):
            offsets, pairs = match_gains_tiled(srcs, st, say=say)

    todo = set()  # the tiles of the merged picture that any line has data in
    for s in srcs:
        T = s.tm.tile
        for (ti, tj), a in s.tm.tiles.items():
            ra, ca = s.r0 + ti * T, s.c0 + tj * T
            for mi in range(ra // tile, (ra + a.shape[0] - 1) // tile + 1):
                for mj in range(ca // tile, (ca + a.shape[1] - 1) // tile + 1):
                    todo.add((mi, mj))
    keys = sorted(todo)
    say(f"blending {len(keys)} tiles…")

    def one(key):
        mi, mj = key
        r0, r1 = mi * tile, min((mi + 1) * tile, H)
        c0, c1 = mj * tile, min((mj + 1) * tile, W)
        num = np.zeros((r1 - r0, c1 - c0), np.float32)
        den = np.zeros((r1 - r0, c1 - c0), np.float32)
        cnt = np.zeros((r1 - r0, c1 - c0), np.uint8)
        for s, o in zip(srcs, offsets):
            a0, a1 = max(r0, s.r0), min(r1, s.r0 + s.shape[0])
            b0, b1 = max(c0, s.c0), min(c1, s.c0 + s.shape[1])
            if a1 <= a0 or b1 <= b0:
                continue
            w8 = _wwin(s, a0 - s.r0, a1 - s.r0, b0 - s.c0, b1 - s.c0)
            valid = w8 > 0
            if not valid.any():
                continue
            db = _dbwin(s, a0 - s.r0, a1 - s.r0, b0 - s.c0, b1 - s.c0)
            wt = (w8.astype(np.float32) / 255.0) ** st.sharpness
            lin = np.zeros(w8.shape, np.float32)
            lin[valid] = np.power(10.0, (db[valid] + o) / 20.0)
            num[a0 - r0 : a1 - r0, b0 - c0 : b1 - c0] += lin * wt
            den[a0 - r0 : a1 - r0, b0 - c0 : b1 - c0] += wt
            cnt[a0 - r0 : a1 - r0, b0 - c0 : b1 - c0] += valid.astype(np.uint8)
        with np.errstate(invalid="ignore", divide="ignore"):
            data = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan).astype(np.float32)
        fin = np.isfinite(data)
        return key, (np.ascontiguousarray(data) if fin.any() else None), int(fin.sum()), int(((den > 0) & (cnt > 1)).sum())

    tiles: dict = {}
    covered = overlap = 0
    with profiling.stage("merge: blend"):
        for key, data, c, ov in MZ._ordered_map(one, keys, nw, 3 * nw):
            covered += c
            overlap += ov
            if data is not None:
                tiles[key] = data
    mos = TiledMosaic(tiles, (H, W), tile, px, west, north_edge, srcs[0].zone, srcs[0].north)
    report = {
        "lines": [s.name for s in srcs],
        "offsets_db": [float(o) for o in offsets],
        "pairs": [(srcs[i].name, srcs[j].name, d, m) for i, j, d, m in pairs],
        "shape": (H, W),
        "covered_pct": float(covered / max(H * W, 1) * 100),
        "overlap_pct": float(overlap / max(H * W, 1) * 100),
    }
    return mos, report
