"""Waterfall assembly and basic side scan processing.

Typical flow::

    pings = list(sidescan.read_pings("line01.jsf"))
    port, stbd = build_waterfalls(pings)              # slant range, one row per ping
    alt = estimate_altitude(port, stbd)               # bottom pick (metres)
    port, stbd = (slant_to_ground(w, alt) for w in (port, stbd))
    port, stbd = (gain_normalize(w) for w in (port, stbd))
    img = to_image(combine(port, stbd))
    save_png(img, "line01.png")
"""
from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

from . import kernels as _kernels
from . import streamnames
from .model import Ping

NAN = float("nan")


@dataclass
class Waterfall:
    """Pings stacked as rows. Columns are range bins; ``range_m`` is negative on the port side
    of a ``side == "swath"`` image."""

    data: np.ndarray  # (n_pings, n_bins) float32; NaN where there is no data
    range_m: np.ndarray  # (n_bins,)
    range_type: str  # "slant" | "ground"
    side: str  # "port" | "stbd" | "swath"
    stream: str
    ping_number: np.ndarray
    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    heading: np.ndarray
    altitude: np.ndarray  # as reported by the sonar; NaN if absent
    pitch: Optional[np.ndarray] = None  # degrees, from the ping headers (None if not built from pings)

    @property
    def n_pings(self) -> int:
        return self.data.shape[0]

    @property
    def n_bins(self) -> int:
        return self.data.shape[1]

    @property
    def range_step(self) -> float:
        return float(np.median(np.diff(self.range_m))) if self.n_bins > 1 else NAN


# --------------------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------------------
def available_streams(pings: Iterable[Ping]) -> Counter:
    """Count side scan channel-pings per stream (e.g. ``sub20`` / ``sub21`` or ``f100`` / ``f400``)."""
    return Counter(p.stream for p in pings if p.side in ("port", "stbd"))


def _nan(v: Optional[float]) -> float:
    return NAN if v is None else float(v)


def _resample(p: Ping, r0: float, step: float, n_bins: int) -> np.ndarray:
    if p.n_samples == 0:  # a ping that carries a header and no samples is a blank row, whatever its range step says
        return np.full(n_bins, np.nan, np.float32)
    rel = (p.range_start_m - r0) / step
    ratio = p.range_step_m / step
    if abs(ratio - 1.0) < 1e-5 and abs(rel - round(rel)) < 1e-3 and rel > -1e-3:
        out = np.full(n_bins, np.nan, np.float32)
        i0 = max(int(round(rel)), 0)
        n = min(p.n_samples, n_bins - i0)
        if n > 0:
            out[i0 : i0 + n] = p.samples[:n]
        return out
    grid = r0 + step * np.arange(n_bins)
    return np.interp(grid, p.slant_range_m, p.samples, left=np.nan, right=np.nan).astype(np.float32)


def build_waterfalls(
    pings: Iterable[Ping],
    stream: Optional[str] = None,
    *,
    step_m: Optional[float] = None,
    max_range_m: Optional[float] = None,
    stride: int = 1,
    max_pings: Optional[int] = None,
) -> Tuple[Waterfall, Waterfall]:
    """Stack the port and starboard pings of one stream into two aligned slant-range waterfalls.

    Pings are grouped into rows in file order (a new row starts when the ping number changes or
    a side repeats), so ping-number resets between lines do not merge rows. If ``stream`` is
    None the stream with the most pings is used. All rows share one range grid, so sonar range
    changes between pings are resampled onto it.
    """
    pings = [p for p in pings if p.side in ("port", "stbd")]
    if not pings:
        raise ValueError("no port/starboard side scan pings found")
    counts = Counter(p.stream for p in pings)
    stream = streamnames.resolve(stream, counts)
    if stream is None:
        stream = sorted(counts, key=lambda s: (-counts[s], s))[0]
    elif stream not in counts:
        raise ValueError(f"stream {stream!r} not found; available: {sorted(counts)}")
    pings = [p for p in pings if p.stream == stream]

    rows: List[dict] = []
    cur: Optional[dict] = None
    cur_pn = None
    for p in pings:
        if cur is None or p.ping_number != cur_pn or p.side in cur:
            cur, cur_pn = {}, p.ping_number
            rows.append(cur)
        cur[p.side] = p
    rows = rows[:: max(stride, 1)]
    if max_pings is not None:
        rows = rows[:max_pings]

    used = [p for row in rows for p in row.values()]
    r0 = min(p.range_start_m for p in used)
    step = step_m or float(np.median([p.range_step_m for p in used]))
    r_end = max(p.max_range_m for p in used)
    if max_range_m is not None:
        r_end = min(r_end, r0 + max_range_m)
    n_bins = int(np.floor((r_end - r0) / step + 1e-6)) + 1
    range_m = r0 + step * np.arange(n_bins)

    n = len(rows)
    data = {s: np.full((n, n_bins), np.nan, np.float32) for s in ("port", "stbd")}
    ping_number = np.zeros(n, np.int64)
    time, lat, lon, heading, altitude, pitch = (np.full(n, np.nan) for _ in range(6))
    for i, row in enumerate(rows):
        first = next(iter(row.values()))
        ping_number[i] = first.ping_number
        time[i] = first.time
        for side, p in row.items():
            data[side][i] = _resample(p, r0, step, n_bins)
        lat[i] = next((p.lat for p in row.values() if p.lat is not None), NAN)
        lon[i] = next((p.lon for p in row.values() if p.lon is not None), NAN)
        heading[i] = next((p.heading_deg for p in row.values() if p.heading_deg is not None), NAN)
        altitude[i] = next((p.altitude_m for p in row.values() if p.altitude_m is not None), NAN)
        pitch[i] = next((p.pitch_deg for p in row.values() if p.pitch_deg is not None), NAN)

    def make(side: str) -> Waterfall:
        return Waterfall(data[side], range_m, "slant", side, stream, ping_number, time, lat, lon, heading, altitude, pitch)

    return make("port"), make("stbd")


@dataclass
class WaterfallPlan:
    """What a line's waterfalls will look like, worked out from the ping headers alone: the rows, the range grid and the
    per-ping columns. The sample data is then read in row chunks (:meth:`fill`), so it never has to exist as a whole."""

    stream: str
    range_m: np.ndarray
    r0: float
    step: float
    n: int
    ping_number: np.ndarray
    time: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    heading: np.ndarray
    altitude: np.ndarray
    pitch: np.ndarray
    n_heads: int
    where: dict  # index (in file order, of this stream's port/starboard pings) -> (row, side)
    expect: List[Tuple[int, str, int]]  # (ping number, side, samples) of each of those pings, to notice a changed file

    @property
    def n_bins(self) -> int:
        return int(self.range_m.size)

    def waterfall(self, side: str, data: np.ndarray, a: int = 0, b: Optional[int] = None) -> Waterfall:
        """A :class:`Waterfall` of rows ``a:b`` holding ``data``."""
        sl = slice(a, self.n if b is None else b)
        return Waterfall(data, self.range_m, "slant", side, self.stream, self.ping_number[sl], self.time[sl], self.lat[sl], self.lon[sl],
                         self.heading[sl], self.altitude[sl], self.pitch[sl])

    def fill(self, read_stream: Callable[[], Iterable[Ping]], chunk_rows: int) -> Iterator[Tuple[int, int, dict]]:
        """Read the stream once and yield ``(a, b, {"port": data, "stbd": data})`` for consecutive row blocks of at most
        ``chunk_rows`` rows (resampled onto the common range grid; NaN where a side is missing)."""
        chunk_rows = max(1, int(chunk_rows))
        pings = read_stream()
        direct = getattr(pings, "fill_blocks", None)  # a JSF stream of sidescan.streaming: whole blocks decoded from the file at once
        fast = direct(self, chunk_rows) if direct is not None else None
        if fast is not None:
            yield from fast
            return
        a = 0
        b = min(chunk_rows, self.n)
        blk = {s: np.full((b - a, self.n_bins), np.nan, np.float32) for s in ("port", "stbd")}
        k = -1
        for p in pings:
            if p.side not in ("port", "stbd") or p.stream != self.stream:
                continue
            k += 1
            if k >= self.n_heads or self.expect[k] != (p.ping_number, p.side, p.n_samples):
                raise ValueError("the file changed between the two reading passes")
            hit = self.where.get(k)
            if hit is None:
                continue
            i, side = hit
            while i >= b:  # this row belongs to a later block: hand the finished one over
                yield a, b, blk
                a, b = b, min(b + chunk_rows, self.n)
                blk = {s: np.full((b - a, self.n_bins), np.nan, np.float32) for s in ("port", "stbd")}
            blk[side][i - a] = _resample(p, self.r0, self.step, self.n_bins)
        if k + 1 != self.n_heads:
            raise ValueError("the file changed between the two reading passes")
        while True:
            yield a, b, blk
            if b >= self.n:
                return
            a, b = b, min(b + chunk_rows, self.n)
            blk = {s: np.full((b - a, self.n_bins), np.nan, np.float32) for s in ("port", "stbd")}


def plan_waterfalls(
    heads: Iterable[Ping],
    stream: Optional[str] = None,
    *,
    step_m: Optional[float] = None,
    max_range_m: Optional[float] = None,
    stride: int = 1,
    max_pings: Optional[int] = None,
) -> WaterfallPlan:
    """The rows, range grid and per-ping columns of :func:`build_waterfalls`, from pings that carry only their headers
    (``jsf.read_pings(headers_only=True)``): same grouping rules, same grid."""
    heads = [p for p in heads if p.side in ("port", "stbd")]
    if not heads:
        raise ValueError("no port/starboard side scan pings found")
    counts = Counter(p.stream for p in heads)
    stream = streamnames.resolve(stream, counts)
    if stream is None:
        stream = sorted(counts, key=lambda s: (-counts[s], s))[0]
    elif stream not in counts:
        raise ValueError(f"stream {stream!r} not found; available: {sorted(counts)}")
    heads = [p for p in heads if p.stream == stream]

    rows: List[dict] = []  # side -> index into ``heads``
    cur: Optional[dict] = None
    cur_pn = None
    for k, p in enumerate(heads):
        if cur is None or p.ping_number != cur_pn or p.side in cur:
            cur, cur_pn = {}, p.ping_number
            rows.append(cur)
        cur[p.side] = k
    rows = rows[:: max(stride, 1)]
    if max_pings is not None:
        rows = rows[:max_pings]

    used = [heads[k] for row in rows for k in row.values()]
    r0 = min(p.range_start_m for p in used)
    step = step_m or float(np.median([p.range_step_m for p in used]))
    r_end = max(p.max_range_m for p in used)
    if max_range_m is not None:
        r_end = min(r_end, r0 + max_range_m)
    n_bins = int(np.floor((r_end - r0) / step + 1e-6)) + 1
    range_m = r0 + step * np.arange(n_bins)

    n = len(rows)
    ping_number = np.zeros(n, np.int64)
    time, lat, lon, heading, altitude, pitch = (np.full(n, np.nan) for _ in range(6))
    where = {}
    for i, row in enumerate(rows):
        members = [heads[k] for k in row.values()]
        ping_number[i] = members[0].ping_number
        time[i] = members[0].time
        for side, k in row.items():
            where[k] = (i, side)
        lat[i] = next((p.lat for p in members if p.lat is not None), NAN)
        lon[i] = next((p.lon for p in members if p.lon is not None), NAN)
        heading[i] = next((p.heading_deg for p in members if p.heading_deg is not None), NAN)
        altitude[i] = next((p.altitude_m for p in members if p.altitude_m is not None), NAN)
        pitch[i] = next((p.pitch_deg for p in members if p.pitch_deg is not None), NAN)
    expect = [(p.ping_number, p.side, p.n_samples) for p in heads]
    return WaterfallPlan(stream, range_m, r0, step, n, ping_number, time, lat, lon, heading, altitude, pitch, len(heads), where, expect)


def build_waterfalls_stream(
    heads: Iterable[Ping],
    read_stream: Callable[[], Iterable[Ping]],
    stream: Optional[str] = None,
    *,
    step_m: Optional[float] = None,
    max_range_m: Optional[float] = None,
    stride: int = 1,
    max_pings: Optional[int] = None,
) -> Tuple[Waterfall, Waterfall]:
    """:func:`build_waterfalls` without ever holding the pings: the same waterfalls, bit for bit, built from two passes.

    ``heads`` are the pings of the file with their headers only (the samples are a placeholder, see
    ``jsf.read_pings(headers_only=True)``); they give the rows, the range grid and the per-ping columns. ``read_stream()`` then
    yields the full pings of the chosen stream again, in the same order, and each one is resampled straight into its row. The
    memory is the two waterfalls and one ping, not the whole file as 4-byte samples.
    """
    plan = plan_waterfalls(heads, stream, step_m=step_m, max_range_m=max_range_m, stride=stride, max_pings=max_pings)
    data = {}
    for _a, _b, d in plan.fill(read_stream, max(plan.n, 1)):
        data = d
    return plan.waterfall("port", data["port"]), plan.waterfall("stbd", data["stbd"])


# --------------------------------------------------------------------------------------
# bottom detection and geometry
# --------------------------------------------------------------------------------------
def _fill_nan_1d(x: np.ndarray) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.all() or not ok.any():
        return x
    idx = np.arange(x.size)
    return np.interp(idx, idx[ok], x[ok])


def _smooth_track(x: np.ndarray, size: int) -> np.ndarray:
    if not np.isfinite(x).any():
        return x
    return median_filter(_fill_nan_1d(x), size=max(size, 1), mode="nearest")


def detect_bottom(
    wf: Waterfall,
    prior: Optional[np.ndarray] = None,
    *,
    smooth_m: float = 0.3,
    rise_m: float = 1.0,
    min_range_m: float = 4.0,
    min_step_db: float = 6.0,
    onset_frac: float = 0.10,
    median_pings: int = 11,
    smooth_pings: int = 9,
) -> np.ndarray:
    """Pick the first seabed return (height above the seabed, metres) for every ping.

    Works in dB: find the steepest rise (mean level over ``rise_m`` after vs before) inside a
    search window, then place the onset where the smoothed trace first climbs ``onset_frac`` of the way up
    that step (``onset_frac``). The window is 0.7-1.3 x ``prior`` (e.g. the sonar-reported altitude) when given,
    otherwise ``min_range_m`` to half the range (min_range_m skips transmit ring-down). A second
    pass narrows the window around the median-filtered first pass. Pings whose best step is
    below ``min_step_db`` get no pick (NaN) and are filled from neighbours. The result is median
    filtered then mean filtered (``smooth_pings``) because ground-range conversion amplifies pick
    jitter near nadir.
    """
    if wf.range_type != "slant":
        raise ValueError("bottom detection needs slant-range data")
    geo = _bottom_geometry(wf.range_m, wf.range_step, smooth_m, rise_m)
    n = wf.data.shape[0]
    prior_arr = np.full(n, np.nan) if prior is None else np.asarray(prior, dtype=float)
    kw = dict(min_range_m=min_range_m, min_step_db=min_step_db, onset_frac=onset_frac)
    first = _smooth_track(_bottom_pass(wf.data, wf.range_m, geo, prior_arr, (0.7, 1.3), **kw), median_pings)
    second = _bottom_pass(wf.data, wf.range_m, geo, first, (0.85, 1.15), **kw)
    track = _smooth_track(second, median_pings)
    if smooth_pings > 1 and np.isfinite(track).all():
        track = uniform_filter1d(track, size=smooth_pings, mode="nearest")  # altitude changes slowly
    return track


def _bottom_geometry(r: np.ndarray, step: float, smooth_m: float, rise_m: float) -> Tuple[int, int, int]:
    """``(k, w, h)``: the smoothing, rise and half-rise widths of the bottom pick, in bins."""
    k = max(1, int(round(smooth_m / step)))
    w = max(2, int(round(rise_m / step)))
    return k, w, w // 2 + 1


def _bottom_pass(data: np.ndarray, r: np.ndarray, geo: Tuple[int, int, int], prior_i: np.ndarray, window: Tuple[float, float], *,
                 min_range_m: float, min_step_db: float, onset_frac: float) -> np.ndarray:
    """One pass of the bottom pick over the rows of ``data`` (any block of pings: every row is picked on its own).

    The rows are worked in blocks (a few thousand pings each, on several threads for a long line), and inside a block the
    pick of every ping is made with array operations, not a Python loop over the pings. Every row is still picked on its own,
    from the same filtered values, so the picks do not depend on the block size or on the thread count."""
    n = data.shape[0]
    out = np.full(n, np.nan)
    if n == 0:
        return out

    def one(a: int, b: int) -> None:
        out[a:b] = _bottom_pass_block(data[a:b], r, geo, prior_i[a:b], window, min_range_m=min_range_m, min_step_db=min_step_db,
                                      onset_frac=onset_frac)

    # blocks of at most _PASS_BLOCK_ROWS rows (cut at the worker split too, so every worker gets whole blocks)
    fine = []
    for a, b in _kernels.blocks(n, min(_PASS_BLOCK_ROWS, _PASS_SPLIT_ROWS)):
        fine += [(x, min(x + _PASS_BLOCK_ROWS, b)) for x in range(a, b, _PASS_BLOCK_ROWS)]
    _kernels.run_blocks(one, fine)
    return out


_PASS_BLOCK_ROWS = 2048  # pings per block of the bottom pick (the filtered columns of a block are a few MB)
_PASS_SPLIT_ROWS = 128  # the least pings that a worker thread gets: the row blocks of a streamed line (a few hundred pings) are shared too


def _bottom_pass_block(data: np.ndarray, r: np.ndarray, geo: Tuple[int, int, int], prior_i: np.ndarray, window: Tuple[float, float], *,
                       min_range_m: float, min_step_db: float, onset_frac: float) -> np.ndarray:
    k, w, h = geo
    n, nb = data.shape
    margin = 2 * w + k + 16  # the filters below reach this far: columns this much outside the search windows cannot change a pick
    has = np.isfinite(prior_i) & (prior_i > 0)
    lo = np.where(has, window[0] * np.where(has, prior_i, 1.0), max(min_range_m, r[0]))
    hi = np.where(has, window[1] * np.where(has, prior_i, 1.0), r[0] + 0.5 * (r[-1] - r[0]))
    ilo = np.maximum(np.searchsorted(r, lo), h)
    ihi = np.minimum(np.searchsorted(r, hi), nb - h)
    use = (ihi - ilo) >= 3
    out = np.full(n, np.nan)
    if not use.any():
        return out
    # only the columns the search can touch (plus the reach of the filters) are filtered: the same picks, a fraction of the work
    c0 = int(max(0, ilo[use].min() - margin))
    c1 = int(min(nb, ihi[use].max() + margin))
    rows = np.flatnonzero(use)
    sub = data[:, c0:c1] if rows.size == n else data[rows, c0:c1]  # rows without a search window are not filtered at all
    A = np.nan_to_num(sub, nan=0.0)
    S = uniform_filter1d(A, size=k, axis=1, mode="nearest") if k > 1 else A
    L = (20.0 * np.log10(np.maximum(S, 1e-2))).astype(np.float32, copy=False)
    M = uniform_filter1d(L, size=w, axis=1, mode="nearest")
    nl = L.shape[1]
    rise = np.zeros_like(M)
    rise[:, h : nl - h] = M[:, 2 * h :] - M[:, : nl - 2 * h]
    a = (ilo[rows] - c0).astype(np.int64)
    b = (ihi[rows] - c0).astype(np.int64)
    col = np.arange(nl)
    inside = (col[None, :] >= a[:, None]) & (col[None, :] < b[:, None])
    j = np.argmax(np.where(inside, rise, np.float32(-np.inf)), axis=1)  # the first maximum of the rise inside each row's window
    q = np.arange(rows.size)
    before, after = M[q, j - h], M[q, j + h]
    keep = ~((after - before) < min_step_db)
    if not keep.any():
        return out
    q, j, before, after = q[keep], j[keep], before[keep], after[keep]
    thr = before + onset_frac * (after - before)
    a0 = np.maximum(j - 2 * h, 0)
    width = int((j - a0).max()) + 1
    cols = a0[:, None] + np.arange(width)[None, :]
    ok = cols <= j[:, None]
    hit = ok & (L[q[:, None], np.minimum(cols, nl - 1)] >= thr[:, None])
    first = np.argmax(hit, axis=1)  # the first sample from the foot of the edge that reaches the onset level (0 if none does)
    out[rows[q]] = r[c0 + a0 + first]
    return out


def estimate_altitude_stream(
    sweep: Callable[[], Iterable[Tuple[int, int, "Waterfall", "Waterfall"]]],
    n: int,
    prior_alt: Optional[np.ndarray],
    *,
    use_header: bool = True,
    smooth_m: float = 0.3,
    rise_m: float = 1.0,
    min_range_m: float = 4.0,
    min_step_db: float = 6.0,
    onset_frac: float = 0.10,
    median_pings: int = 11,
    smooth_pings: int = 9,
) -> np.ndarray:
    """:func:`estimate_altitude` (both sides, the earlier pick) for a line that is never held whole: ``sweep()`` yields
    ``(a, b, port, stbd)`` row blocks, as many times as it is called (the bottom pick reads the data twice). The picks are
    those of the whole-line call: every row is picked on its own, and only the small per-ping tracks are filtered across pings.
    """
    prior = prior_alt if use_header and prior_alt is not None and np.isfinite(prior_alt).any() else None
    prior_arr = np.full(n, np.nan) if prior is None else np.asarray(prior, dtype=float)
    kw = dict(min_range_m=min_range_m, min_step_db=min_step_db, onset_frac=onset_frac)
    first = {"port": np.full(n, np.nan), "stbd": np.full(n, np.nan)}
    geo = r = None
    for a, b, pw, sw in sweep():
        if geo is None:
            r = pw.range_m
            geo = _bottom_geometry(r, pw.range_step, smooth_m, rise_m)
        for side, w in (("port", pw), ("stbd", sw)):
            first[side][a:b] = _bottom_pass(w.data, r, geo, prior_arr[a:b], (0.7, 1.3), **kw)
    first = {s: _smooth_track(v, median_pings) for s, v in first.items()}
    second = {"port": np.full(n, np.nan), "stbd": np.full(n, np.nan)}
    for a, b, pw, sw in sweep():
        for side, w in (("port", pw), ("stbd", sw)):
            second[side][a:b] = _bottom_pass(w.data, r, geo, first[side][a:b], (0.85, 1.15), **kw)
    picks = []
    for side in ("port", "stbd"):
        track = _smooth_track(second[side], median_pings)
        if smooth_pings > 1 and np.isfinite(track).all():
            track = uniform_filter1d(track, size=smooth_pings, mode="nearest")
        picks.append(track)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmin(np.vstack(picks), axis=0)


def estimate_altitude(port: Waterfall, stbd: Optional[Waterfall] = None, *, use_header: bool = True, **kw) -> np.ndarray:
    """Altitude above seabed per ping from bottom picks on both sides.

    Takes the earlier of the two picks (the nearest seabed returns first, and the starboard/port
    onset is often more gradual on one side); uses the sonar-reported altitude as the search prior.
    """
    prior = port.altitude if use_header and np.isfinite(port.altitude).any() else None
    picks = [detect_bottom(port, prior, **kw)]
    if stbd is not None:
        picks.append(detect_bottom(stbd, prior, **kw))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmin(np.vstack(picks), axis=0)


def slant_to_ground(wf: Waterfall, altitude: np.ndarray, *, step_m: Optional[float] = None, h_ref: Optional[float] = None) -> Waterfall:
    """Flat-seabed slant-range correction: ground = sqrt(slant^2 - altitude^2).

    Output columns start at nadir (ground range 0). Water-column samples are dropped. Rows
    with no altitude are left blank. Assumes a flat seabed; relief and fish attitude are ignored.
    """
    if wf.range_type == "ground":
        return wf
    altitude = np.asarray(altitude, dtype=float)
    r = wf.range_m
    step = step_m or wf.range_step
    if h_ref is None:  # the median altitude sets the extent of the ground-range grid (port and starboard may share one)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            h_ref = float(np.nanmedian(altitude))
        if not np.isfinite(h_ref):
            raise ValueError("no sonar altitude for this line: the seabed could not be picked and the file has no usable altitude; "
                             "give one with --bottom header (if the file has an altitude) or --bottom-fixed METRES")
    g_max = float(np.sqrt(max(r[-1] ** 2 - h_ref**2, 0.0)))
    g = np.arange(0.0, g_max + step * 0.5, step)
    out = np.full((wf.n_pings, g.size), np.nan, np.float32)
    data = wf.data
    done = False
    if (_kernels.engine() != "numpy" and r.size >= 3 and g.size > 0 and data.dtype in (np.float32, np.float64) and data.ndim == 2
            and altitude.shape[0] >= wf.n_pings and bool((np.diff(r) > 0).all()) and bool((np.diff(g) >= 0).all()) and bool(np.isfinite(r).all())):
        # a compiled loop (it needs no interpreter lock, so the rows run on several threads): the same arithmetic as np.interp
        data_c = np.ascontiguousarray(data)
        r64 = np.ascontiguousarray(r, dtype=np.float64)
        g2 = g * g
        done = all(_kernels.run_blocks(lambda a, b: _kernels.interp_ground(g2, altitude, r64, data_c, out, a, b), _kernels.blocks(wf.n_pings, 64)))
    if not done:
        for i in range(wf.n_pings):
            h = altitude[i]
            if not np.isfinite(h):
                continue
            out[i] = np.interp(np.sqrt(g * g + h * h), r, wf.data[i], left=np.nan, right=np.nan)
    return replace(wf, data=out, range_m=g, range_type="ground")


def decimate_range(wf: Waterfall, factor: int) -> Waterfall:
    """Average ``factor`` neighbouring range bins (linear amplitude, valid samples only; NaN where a block has none). The range of a
    block is the mean of its bins. A last partial block is dropped. The same average the mosaic takes of the bins of a cell."""
    f = int(factor)
    if f <= 1 or wf.n_bins < 2 * f:
        return wf
    n, m = wf.data.shape
    nb = m // f
    out = np.empty((n, nb), np.float32)
    rows = max(1, int(4e6 // max(m, 1)))

    def part(a: int, b: int) -> None:  # rows are independent: the blocks may run on several threads
        for r0 in range(a, b, rows):
            r1 = min(r0 + rows, b)
            blk = wf.data[r0:r1, : nb * f]
            ok = np.isfinite(blk)
            v = np.where(ok, blk, 0.0).astype(np.float32, copy=False).reshape(blk.shape[0], nb, f).sum(axis=2)
            c = ok.reshape(blk.shape[0], nb, f).sum(axis=2)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[r0:r1] = np.where(c > 0, v / np.maximum(c, 1), np.nan)

    _kernels.run_blocks(part, _kernels.blocks(n, 128))
    return replace(wf, data=out, range_m=wf.range_m[: nb * f].reshape(nb, f).mean(axis=1))


# --------------------------------------------------------------------------------------
# gain
# --------------------------------------------------------------------------------------
def gain_normalize(wf: Waterfall, window_pings: int = 301, range_smooth_m: float = 2.0) -> Waterfall:
    """Empirical gain normalisation: divide each range bin by its running mean over pings.

    Flattens the across-track brightness trend (spreading, absorption, beam pattern) so
    that the image mean is ~1. Best applied after :func:`slant_to_ground`.
    """
    d = wf.data
    ok = np.isfinite(d)
    w = int(max(3, min(window_pings, d.shape[0])))
    num = _kernels.uniform_filter1d_blocks(np.where(ok, d, 0.0).astype(np.float32), w, 0)
    den = _kernels.uniform_filter1d_blocks(ok.astype(np.float32), w, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = num / np.maximum(den, 1e-3)
    k = max(1, int(round(range_smooth_m / abs(wf.range_step))))
    if k > 1:
        mean = _kernels.uniform_filter1d_blocks(mean, k, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = d / np.maximum(mean, 1e-9)
    out[~ok] = np.nan
    return replace(wf, data=out.astype(np.float32))


def equalize_ping_gain(wf: Waterfall, window_pings: int = 31) -> Waterfall:
    """Remove ping-to-ping gain jitter (horizontal stripes) while keeping slow trends.

    Each ping's mean level (dB over its valid bins) is brought to the running median of that
    level over ``window_pings`` pings. Apply per side, after :func:`slant_to_ground`.
    """
    d = wf.data
    n = d.shape[0]
    rows = max(1, int(2e7 // max(d.shape[1], 1)))  # blocks of pings: the same per-ping numbers without whole-array copies
    m = np.empty(n, dtype=d.dtype if d.dtype.kind == "f" else np.float64)
    for r0 in range(0, n, rows):
        with np.errstate(invalid="ignore", divide="ignore"):
            L = 20.0 * np.log10(d[r0 : r0 + rows])
        L[~np.isfinite(L)] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            m[r0 : r0 + rows] = np.nanmean(L, axis=1)
    if not np.isfinite(m).any():
        return wf
    trend = median_filter(_fill_nan_1d(m), size=max(int(window_pings), 1), mode="nearest")
    corr = np.nan_to_num(trend - m, nan=0.0)
    out = np.empty(d.shape, np.float32)
    for r0 in range(0, n, rows):
        out[r0 : r0 + rows] = (d[r0 : r0 + rows] * (10.0 ** (corr[r0 : r0 + rows] / 20.0))[:, None]).astype(np.float32)
    return replace(wf, data=out)


def destripe(
    wf: Waterfall,
    window_pings: int = 61,
    range_block_m: float = 4.0,
    protect_blocks: int = 3,
    max_correction_db: float = 6.0,
) -> Waterfall:
    """Remove ping-to-ping brightness stripes that depend on range (typically strongest near nadir).

    :func:`equalize_ping_gain` applies one gain per ping; real stripes (towfish pitch/roll/heave
    changing the incidence angle and beam footprint) differ with range. Here every ping's level
    is measured in blocks of ``range_block_m`` (dB), compared with the running median of the same
    block over ``window_pings`` pings (keep it well above the stripe period: ~5 s = 17 pings),
    and the difference is applied as a smooth, range-dependent gain.

    Slower brightness changes (longer than the window) and anything that does not repeat across
    neighbouring range blocks survive: the correction is median-filtered over ``protect_blocks``
    blocks across range so a compact target (rock, wreck, cable) is not equalised away, and it
    is limited to ``max_correction_db``. Apply per side after :func:`slant_to_ground`.
    """
    d = wf.data
    n, nb = d.shape
    k = int(max(2, round(range_block_m / abs(wf.range_step))))
    nbc = int(np.ceil(nb / k))
    if n < 5 or nbc < 1:
        return wf
    S = np.full((n, nbc), np.nan, np.float32)
    parts = _row_parts(n, nb)

    def block_levels(r0: int, r1: int) -> None:
        blk = d[r0:r1]
        ok = np.isfinite(blk) & (blk > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.where(ok, 20.0 * np.log10(np.where(ok, blk, 1.0)), 0.0)
        pad = nbc * k - nb
        if pad:
            L = np.pad(L, ((0, 0), (0, pad)))
            ok = np.pad(ok, ((0, 0), (0, pad)))
        sums = L.reshape(L.shape[0], nbc, k).sum(axis=2)
        cnt = ok.reshape(ok.shape[0], nbc, k).sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            S[r0:r1] = np.where(cnt >= max(2, k // 2), sums / np.maximum(cnt, 1), np.nan)

    _kernels.run_blocks(block_levels, parts)
    have = np.isfinite(S)
    if not have.any():
        return wf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # blocks with no data at all
        col_med = np.nanmedian(np.where(have, S, np.nan), axis=0)
    col_med = np.where(np.isfinite(col_med), col_med, 0.0)
    Sf = np.where(have, S, col_med[None, :])
    T = median_along_pings(Sf, max(int(window_pings), 3))
    C = np.where(have, T - Sf, 0.0)
    if protect_blocks > 1 and nbc > 1:
        C = median_filter(C, size=(1, int(protect_blocks)), mode="nearest")
    C = np.clip(C, -max_correction_db, max_correction_db).astype(np.float32)
    # linear interpolation of the block corrections to every range bin
    xc = (np.arange(nbc) + 0.5) * k - 0.5
    x = np.arange(nb, dtype=np.float32)
    i1 = np.clip(np.searchsorted(xc, x, side="right"), 1, max(nbc - 1, 1))
    i0 = np.maximum(i1 - 1, 0)
    span = np.maximum(xc[i1] - xc[i0], 1e-6) if nbc > 1 else np.ones(nb)
    t = np.clip((x - xc[i0]) / span, 0.0, 1.0).astype(np.float32) if nbc > 1 else np.zeros(nb, np.float32)
    out = np.empty_like(d, dtype=np.float32)

    def block_apply(r0: int, r1: int) -> None:
        c = C[r0:r1]
        corr = c[:, i0] * (1.0 - t)[None, :] + c[:, i1] * t[None, :]
        out[r0:r1] = d[r0:r1] * np.float32(10.0) ** (corr / np.float32(20.0))

    _kernels.run_blocks(block_apply, parts)
    return replace(wf, data=out)


def _row_parts(n: int, nb: int, cap: int = 4_000_000, min_rows: int = 256) -> List[Tuple[int, int]]:
    """Blocks of rows for the stages that work on ``(rows, nb)`` temporaries: at most ``cap`` cells each (a few MB per
    temporary, so the blocks stay in the cache and several threads do not add up to a large memory), and enough of them to
    share between the worker threads."""
    rows = max(1, int(cap // max(nb, 1)))
    out: List[Tuple[int, int]] = []
    for a, b in _kernels.blocks(n, min_rows):
        out += [(x, min(x + rows, b)) for x in range(a, b, rows)]
    return out


def median_along_pings(x: np.ndarray, window: int) -> np.ndarray:
    """``scipy.ndimage.median_filter(x, size=(window, 1), mode="nearest")`` for a 2-D array without NaN: every column is
    filtered as a 1-D series (scipy has a much faster path for that, 10-15 x on a long line), which gives the same values (a median
    is one of the window's own values, so it does not depend on how it is found)."""
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[0] < 2 * window or not np.isfinite(x).all():
        return median_filter(x, size=(window, 1), mode="nearest")
    out = np.empty_like(x)

    def cols(a: int, b: int) -> None:
        for j in range(a, b):
            out[:, j] = median_filter(np.ascontiguousarray(x[:, j]), size=window, mode="nearest")

    _kernels.run_blocks(cols, _kernels.blocks(x.shape[1], 4))
    return out


def tvg(wf: Waterfall, spreading: float = 20.0, absorption_db_per_km: float = 0.0) -> Waterfall:
    """Apply a simple time-varying gain: ``spreading*log10(R) + 2*alpha*R`` dB (slant range R)."""
    if wf.range_type != "slant":
        raise ValueError("apply TVG to slant-range data (range from the sonar)")
    R = np.maximum(wf.range_m, 1e-3)
    gain_db = spreading * np.log10(R) + 2.0 * absorption_db_per_km * R / 1000.0
    g = 10.0 ** (gain_db / 20.0)
    d = wf.data
    out = np.empty(d.shape, np.float32)
    rows = max(1, int(2e7 // max(d.shape[1], 1)))  # blocks of pings: no whole-array float64 temporary
    for r0 in range(0, d.shape[0], rows):
        out[r0 : r0 + rows] = (d[r0 : r0 + rows] * g).astype(np.float32)
    return replace(wf, data=out)


# --------------------------------------------------------------------------------------
# combining and rendering
# --------------------------------------------------------------------------------------
def combine(port: Waterfall, stbd: Waterfall) -> Waterfall:
    """Join port and starboard into one image with nadir in the middle (port on the left)."""
    if port.data.shape != stbd.data.shape:
        raise ValueError("port and starboard waterfalls must have the same shape")
    return replace(
        port,
        data=np.hstack([port.data[:, ::-1], stbd.data]),
        range_m=np.concatenate([-port.range_m[::-1], stbd.range_m]),
        side="swath",
    )


def to_image(wf: Waterfall, *, db: bool = True, clip: Tuple[float, float] = (1.0, 99.0), invert: bool = False,
             return_range: bool = False):
    """Scale to uint8. ``clip`` are percentiles of the valid data (in dB if ``db``). ``return_range`` gives
    ``(image, low, high)``: the dB values that 0 and 255 stand for (what the colour scale of the viewer needs).

    Worked on blocks of rows (the arithmetic of each cell is the same as on the whole array), so a large waterfall needs a few
    megabytes of temporaries instead of several copies of itself; the 1 / 99 % levels come from the same every-n-th-valid-cell sample."""
    d = wf.data
    n = d.shape[0]
    rows = max(1, int(8e6 // max(d.shape[1], 1)))

    def level(blk: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return 20.0 * np.log10(blk) if db else blk

    def count_valid(blk: np.ndarray) -> int:  # the cells whose value is finite (a dB value is finite for finite d > 0)
        return int(np.count_nonzero(np.isfinite(blk) & (blk > 0))) if db else int(np.count_nonzero(np.isfinite(blk)))

    total = sum(count_valid(d[r : r + rows]) for r in range(0, n, rows))
    if total == 0:
        z = np.zeros(d.shape, np.uint8)
        return (z, 0.0, 1.0) if return_range else z
    stride = total // 2_000_000 if total > 2_000_000 else 1
    samples, seen = [], 0
    for r in range(0, n, rows):
        v = level(d[r : r + rows])
        vals = v[np.isfinite(v)]
        first = (-seen) % stride  # the sample is every ``stride``-th valid cell of the whole array, counted from its first
        samples.append(vals[first::stride])
        seen += vals.size
    lo, hi = np.percentile(np.concatenate(samples), clip)
    if hi <= lo:
        hi = lo + 1e-9
    out = np.empty(d.shape, np.uint8)
    for r in range(0, n, rows):
        v = level(d[r : r + rows])
        valid = np.isfinite(v)
        img = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
        img[~valid] = 0.0
        if invert:
            img = 1.0 - img
        out[r : r + rows] = (img * 255.0 + 0.5).astype(np.uint8)
    return (out, float(lo), float(hi)) if return_range else out


def save_png(img: np.ndarray, path: str, cmap: str = "gray") -> None:
    from PIL import Image

    if cmap == "gray":
        Image.fromarray(img, mode="L").save(path)
        return
    import matplotlib

    rgb = (matplotlib.colormaps[cmap](img / 255.0)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb, mode="RGB").save(path)


def plot_waterfall(wf: Waterfall, path: str, *, db: bool = True, clip: Tuple[float, float] = (1.0, 99.0), cmap: str = "gray", title: str = "") -> None:
    """Annotated figure (range on x, ping number on y) via matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img = to_image(wf, db=db, clip=clip)
    fig, ax = plt.subplots(figsize=(8, 10), dpi=110)
    ax.imshow(
        img,
        cmap=cmap,
        aspect="auto",
        interpolation="nearest",
        extent=[wf.range_m[0], wf.range_m[-1], wf.ping_number[-1], wf.ping_number[0]],
    )
    ax.set_xlabel(f"{wf.range_type} range (m)" + (" - port | stbd" if wf.side == "swath" else ""))
    ax.set_ylabel("ping number")
    ax.set_title(title or f"{wf.stream} {wf.side}")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def track_distance_m(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Cumulative along-track distance from lat/lon in degrees (haversine); NaNs are bridged."""
    la = np.radians(_fill_nan_1d(np.asarray(lat, dtype=float)))
    lo = np.radians(_fill_nan_1d(np.asarray(lon, dtype=float)))
    if la.size < 2 or not np.isfinite(la).all():
        return np.zeros(la.size)
    dla, dlo = np.diff(la), np.diff(lo)
    a = np.sin(dla / 2) ** 2 + np.cos(la[:-1]) * np.cos(la[1:]) * np.sin(dlo / 2) ** 2
    return np.concatenate([[0.0], np.cumsum(2 * 6371008.8 * np.arcsin(np.sqrt(a)))])
