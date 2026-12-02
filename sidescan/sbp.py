"""Sub-bottom profiler (SBP) data layer: a trace container, readers, and first-pass processing.

No GUI, no plotting. Everything returns numpy arrays that a viewer (matplotlib today, Qt later) can draw.

What is here
------------
* :class:`SbpTraces`: traces x samples (float32) plus, per trace, the sample interval, the delay (two-way time of the
  first sample), time, position and a few optional extras. Shorter traces are padded with NaN.
* Readers: :func:`read_segy` / :func:`iter_segy` (SEG-Y, via :mod:`sidescan.segy`) and :func:`read_jsf` /
  :func:`iter_jsf` (the sub-bottom subsystem 0 of an EdgeTech JSF file, via :mod:`sidescan.jsf`). The iterators
  yield blocks so a long line never has to sit in memory; the ``read_`` functions load a range, refusing (with an
  explanation) if it would use more than ``max_bytes``.
* Processing: :func:`envelope` (Hilbert), :func:`tvg` (time-varying gain), :func:`agc`, :func:`pick_seabed`,
  :func:`twt_to_depth`, and :func:`make_image`, which runs the chain and returns a ready-to-plot 2-D array.
* :func:`to_segy` writes a container back out as SEG-Y.

Conventions and limits
----------------------
* Time is two-way travel time (TWT) in seconds measured from the firing; ``delay_s`` is the TWT of sample 0.
* Depth = velocity x TWT / 2 with ONE constant sound velocity (default 1500 m/s) that you give. There is no tide,
  heave, sound velocity profile, or transducer-to-surface correction. ``reference_depth_m`` (default 0) is simply
  added, so with 0 the depth is *below the transducer*, not below the sea surface.
* The seabed pick is a first pass: the strongest reflector, kept continuous from trace to trace. It does not know
  about multiples, the direct pulse or bubble pulses unless you exclude them with ``min_twt_s`` / ``max_twt_s``.
* Whether the traces are an envelope (all positive) or the raw oscillating signal is recorded in ``is_envelope``.
  SEG-Y has no flag for it, so :func:`read_segy` guesses (see there) unless you say.
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import fft as _fft
from scipy import ndimage as ndi
from scipy import signal as _signal

from . import segy as _segy

log = logging.getLogger(__name__)

DEFAULT_VELOCITY = 1500.0  # m/s
_WGS84_A = 6378137.0
_WGS84_E2 = 0.00669437999014


class SbpError(ValueError):
    """Bad input or a request that is too big for memory."""


# ------------------------------------------------------------------------------------------
# container
# ------------------------------------------------------------------------------------------
@dataclass
class SbpTraces:
    """Sub-bottom traces.

    ``data``: float32 (n_traces, max_samples); a trace shorter than the widest is NaN beyond ``n_samples[i]``.
    ``sample_interval_s``, ``delay_s``, ``time`` (UTC epoch seconds, NaN if unknown), ``x``, ``y`` (NaN where there is no
    position): one value per trace. ``coord_kind``: ``"geographic"`` (x = longitude, y = latitude, degrees),
    ``"projected"`` (x = easting, y = northing, metres), ``"unknown"`` or ``"none"``.
    ``is_envelope``: True if the samples are an amplitude envelope (all >= 0) rather than the oscillating signal.
    ``water_depth_m``: depth recorded in the file (e.g. SEG-Y trace header), NaN where absent; not a pick.
    ``trace_index``: where each trace was in the source file. ``aux``: extra per-trace arrays (heading, altitude, ...).
    ``meta``: free-form information about the source.
    """

    data: np.ndarray
    sample_interval_s: np.ndarray
    delay_s: np.ndarray
    time: np.ndarray = None  # type: ignore[assignment]
    x: np.ndarray = None  # type: ignore[assignment]
    y: np.ndarray = None  # type: ignore[assignment]
    coord_kind: str = "none"
    n_samples: Optional[np.ndarray] = None
    is_envelope: bool = False
    water_depth_m: Optional[np.ndarray] = None
    trace_index: Optional[np.ndarray] = None
    aux: Dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        d = np.asarray(self.data)
        if d.ndim != 2:
            raise SbpError("data must be 2-D (traces x samples)")
        self.data = d if d.dtype == np.float32 else d.astype(np.float32)
        n, m = self.data.shape
        self.sample_interval_s = _per_trace(self.sample_interval_s, n, "sample_interval_s")
        self.delay_s = _per_trace(self.delay_s, n, "delay_s", default=0.0)
        self.time = _per_trace(self.time, n, "time", default=np.nan)
        self.x = _per_trace(self.x, n, "x", default=np.nan)
        self.y = _per_trace(self.y, n, "y", default=np.nan)
        if np.any(~(self.sample_interval_s > 0)):
            raise SbpError("sample_interval_s must be positive for every trace")
        if self.n_samples is None:
            self.n_samples = np.full(n, m, np.int32)
        else:
            self.n_samples = np.asarray(self.n_samples, np.int32)
            if self.n_samples.shape != (n,):
                raise SbpError("n_samples needs one value per trace")
        if self.water_depth_m is not None:
            self.water_depth_m = _per_trace(self.water_depth_m, n, "water_depth_m", default=np.nan)
        self.trace_index = np.arange(n, dtype=np.int64) if self.trace_index is None else np.asarray(self.trace_index, np.int64)
        if self.trace_index.shape != (n,):
            raise SbpError("trace_index needs one value per trace")
        for k, v in list(self.aux.items()):
            v = np.asarray(v)
            if v.shape[:1] != (n,):
                raise SbpError(f"aux[{k!r}] needs one value per trace")
            self.aux[k] = v

    # -- shape ------------------------------------------------------------------------
    @property
    def n_traces(self) -> int:
        return int(self.data.shape[0])

    @property
    def max_samples(self) -> int:
        return int(self.data.shape[1])

    def __len__(self) -> int:
        return self.n_traces

    @property
    def end_s(self) -> np.ndarray:
        """TWT of each trace's last sample."""
        return self.delay_s + self.sample_interval_s * np.maximum(self.n_samples - 1, 0)

    def twt(self, i: int) -> np.ndarray:
        """Two-way times (s) of the samples of trace ``i`` (only its real samples)."""
        return self.delay_s[i] + self.sample_interval_s[i] * np.arange(int(self.n_samples[i]))

    def subset(self, sel) -> "SbpTraces":
        """A new container with the traces picked by a slice, an index array or a boolean mask (data is copied)."""
        idx = np.arange(self.n_traces)[sel]
        idx = np.atleast_1d(idx)
        ns = self.n_samples[idx]
        width = int(ns.max()) if idx.size else 0
        return SbpTraces(
            data=self.data[idx, :width].copy(),
            sample_interval_s=self.sample_interval_s[idx], delay_s=self.delay_s[idx], time=self.time[idx], x=self.x[idx], y=self.y[idx],
            coord_kind=self.coord_kind, n_samples=ns, is_envelope=self.is_envelope,
            water_depth_m=None if self.water_depth_m is None else self.water_depth_m[idx],
            trace_index=self.trace_index[idx], aux={k: v[idx] for k, v in self.aux.items()}, meta=dict(self.meta),
        )

    def with_data(self, data: np.ndarray, *, is_envelope: Optional[bool] = None) -> "SbpTraces":
        """Same geometry, new samples (same shape)."""
        if data.shape != self.data.shape:
            raise SbpError("with_data needs an array of the same shape")
        return SbpTraces(
            data=data, sample_interval_s=self.sample_interval_s, delay_s=self.delay_s, time=self.time, x=self.x, y=self.y,
            coord_kind=self.coord_kind, n_samples=self.n_samples, is_envelope=self.is_envelope if is_envelope is None else is_envelope,
            water_depth_m=self.water_depth_m, trace_index=self.trace_index, aux=dict(self.aux), meta=dict(self.meta),
        )

    @staticmethod
    def concatenate(parts: Sequence["SbpTraces"]) -> "SbpTraces":
        """Join containers end to end (blocks of one line). Widths are padded with NaN."""
        parts = [p for p in parts if p.n_traces]
        if not parts:
            raise SbpError("nothing to concatenate")
        width = max(p.max_samples for p in parts)
        n = sum(p.n_traces for p in parts)
        data = np.full((n, width), np.nan, np.float32)
        r = 0
        for p in parts:
            data[r : r + p.n_traces, : p.max_samples] = p.data
            r += p.n_traces
        cat = lambda name: np.concatenate([getattr(p, name) for p in parts])  # noqa: E731
        kinds = {p.coord_kind for p in parts if p.coord_kind != "none"}
        wd = None if any(p.water_depth_m is None for p in parts) else cat("water_depth_m")
        aux_keys = set.intersection(*[set(p.aux) for p in parts])
        return SbpTraces(
            data=data, sample_interval_s=cat("sample_interval_s"), delay_s=cat("delay_s"), time=cat("time"), x=cat("x"), y=cat("y"),
            coord_kind=kinds.pop() if len(kinds) == 1 else ("unknown" if kinds else "none"), n_samples=cat("n_samples"),
            is_envelope=all(p.is_envelope for p in parts), water_depth_m=wd, trace_index=cat("trace_index"),
            aux={k: np.concatenate([p.aux[k] for p in parts]) for k in aux_keys}, meta=dict(parts[0].meta),
        )

    def along_track_m(self) -> Optional[np.ndarray]:
        """Distance along the track in metres per trace, or None if there are fewer than two positions."""
        return along_track_m(self.x, self.y, self.coord_kind, smooth_fixes=TRACK_SMOOTH_FIXES)


def _per_trace(a, n: int, name: str, default: Optional[float] = None) -> np.ndarray:
    if a is None:
        if default is None:
            raise SbpError(f"{name} is required")
        return np.full(n, default, np.float64)
    arr = np.asarray(a, np.float64)
    if arr.ndim == 0:
        return np.full(n, float(arr), np.float64)
    if arr.shape != (n,):
        raise SbpError(f"{name} needs one value per trace ({n}), got shape {arr.shape}")
    return arr


TRACK_SMOOTH_FIXES = 15.0  # default smoothing of the positions for the distance axis, in position fixes (0 = the raw positions)


def _smooth_positions(v: np.ndarray, sigma: float, median: int = 9) -> np.ndarray:
    """A running median (``median`` points) and then a Gaussian (``sigma`` points) of a sequence of positions. The ends are padded by point
    reflection, so a straight, evenly spaced sequence comes back unchanged."""
    n = v.size
    if n < 3 or sigma <= 0:
        return v
    k = int(min(n - 1, max(4 * sigma, median)))
    pad = np.concatenate([2 * v[0] - v[1 : k + 1][::-1], v, 2 * v[-1] - v[-k - 1 : -1][::-1]])
    if median > 1:
        pad = ndi.median_filter(pad, size=min(median, pad.size), mode="nearest")
    pad = ndi.gaussian_filter1d(pad, sigma, mode="nearest", truncate=4.0)
    return pad[k : k + n]


def along_track_m(x, y, kind: str, smooth_fixes: float = 0.0) -> Optional[np.ndarray]:
    """Cumulative distance (m) along a track of positions. Geographic degrees use a local ellipsoidal step
    (WGS 84 radii at the mid latitude of each step: accurate to well under 0.1 % for trace-to-trace steps);
    projected metres use plain geometry. Traces without a position get the distance interpolated between their
    neighbours. Returns None for fewer than two positions or an unknown kind.

    ``smooth_fixes``: positions that come from a noisy fix (USBL, about one per second, repeated on every trace until the next one) add
    their jitter to the distance, many times the real length. With ``smooth_fixes`` > 0 the distinct fixes are smoothed (a running median of
    9 and a Gaussian of that many fixes) before the steps are added, and the distance of every trace is interpolated between the fixes."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if kind not in ("geographic", "projected") or ok.sum() < 2:
        return None
    idx = np.arange(len(x))
    xi, yi, ii = x[ok], y[ok], idx[ok]
    if smooth_fixes > 0:
        first = np.r_[True, (np.diff(xi) != 0) | (np.diff(yi) != 0)]  # a fix is a run of equal positions
        if first.sum() >= 2:
            xi = _smooth_positions(xi[first], smooth_fixes)
            yi = _smooth_positions(yi[first], smooth_fixes)
            ii = ii[first]
    if kind == "geographic":
        lat = np.radians((yi[1:] + yi[:-1]) / 2.0)
        s2 = np.sin(lat) ** 2
        w = np.sqrt(1.0 - _WGS84_E2 * s2)
        m_rad = _WGS84_A * (1.0 - _WGS84_E2) / w ** 3  # meridian radius of curvature
        n_rad = _WGS84_A / w
        dn = np.radians(np.diff(yi)) * m_rad
        dlon = (np.diff(xi) + 180.0) % 360.0 - 180.0
        de = np.radians(dlon) * n_rad * np.cos(lat)
        step = np.hypot(dn, de)
    else:
        step = np.hypot(np.diff(xi), np.diff(yi))
    d_ok = np.concatenate([[0.0], np.cumsum(step)])
    return np.interp(idx, ii, d_ok)


# ------------------------------------------------------------------------------------------
# SEG-Y
# ------------------------------------------------------------------------------------------
def _block_to_traces(sgy: _segy.SegyFile, blk: _segy.TraceBlock, pair: str, is_envelope: Optional[bool], index: np.ndarray) -> SbpTraces:
    h = blk.headers
    co = sgy.coordinates(h, pair=pair, metres=True)
    wd = sgy.water_depth_m(h)
    kind = co.kind if np.isfinite(co.x).any() else "none"
    if is_envelope is None:
        fmt_unsigned = _segy.SAMPLE_FORMATS[sgy.format_code][1][0] == "u" and sgy.format_code != 1
        v = blk.data[np.isfinite(blk.data)]
        is_envelope = bool(fmt_unsigned or (v.size > 0 and np.mean(v < 0) < 1e-4 and v.max() > 0))
    return SbpTraces(
        data=blk.data, sample_interval_s=sgy.sample_interval_s(h), delay_s=sgy.delay_s(h), time=sgy.times(h), x=co.x, y=co.y,
        coord_kind=kind, n_samples=blk.n_samples, is_envelope=is_envelope,
        water_depth_m=wd if np.isfinite(wd).any() else None, trace_index=index,
        aux={"ensemble": h["ensemble"].astype(np.int64), "shotpoint": h["shotpoint"].astype(np.int64), "field_record": h["field_record"].astype(np.int64)},
        meta={"format": "segy", "path": sgy.path, "segy_format_code": sgy.format_code, "byte_order": sgy.byte_order, "coordinate_pair": co.pair,
              "coordinate_unit": co.unit, "textual_header": sgy.textual_header},
    )


def iter_segy(path, block_traces: Optional[int] = None, *, start: int = 0, stop: Optional[int] = None, step: int = 1,
              pair: str = "auto", is_envelope: Optional[bool] = None, **segy_kwargs) -> Iterator[SbpTraces]:
    """Yield :class:`SbpTraces` blocks from a SEG-Y file, never holding more than one block (plus the variable-length
    index, if the file needs one). ``step`` keeps every n-th trace.

    ``pair``: which coordinate pair holds the positions (``"source"``, ``"group"``, ``"cdp"`` or ``"auto"``).
    ``is_envelope``: say whether the samples are an envelope; ``None`` guesses: unsigned sample formats, or a block
    in which practically no sample is negative, count as envelope. ``segy_kwargs`` go to :class:`SegyFile`."""
    with _segy.SegyFile(path, **segy_kwargs) as sgy:
        a, b = sgy._check_range(start, stop)
        for blk in sgy.iter_blocks(block_traces, a, b):
            index = np.arange(blk.start, blk.start + len(blk))
            if step > 1:
                sel = np.arange((-(blk.start - a)) % step, len(blk), step)
                if not sel.size:
                    continue
                blk = _segy.TraceBlock(blk.start, blk.headers[sel], blk.data[sel], blk.n_samples[sel])
                index = index[sel]
            yield _block_to_traces(sgy, blk, pair, is_envelope, index)


def read_segy(path, start: int = 0, stop: Optional[int] = None, step: int = 1, *, max_bytes: int = 2 * 1024 ** 3,
              pair: str = "auto", is_envelope: Optional[bool] = None, **segy_kwargs) -> SbpTraces:
    """Load traces ``start:stop:step`` of a SEG-Y file as one :class:`SbpTraces`.

    The data is read block by block, but the result lives in memory: if it would exceed ``max_bytes`` a
    :class:`SbpError` tells you to use ``step`` or a shorter range (or use :func:`iter_segy` and process blocks)."""
    with _segy.SegyFile(path, **segy_kwargs) as sgy:
        a, b = sgy._check_range(start, stop)
        n_out = len(range(a, b, step))
        width = sgy.samples_per_trace
        need = n_out * width * 4
        if need > max_bytes:
            raise SbpError(f"{n_out} traces x {width} samples need about {need / 1e9:.1f} GB; raise max_bytes, use step=, or iterate with iter_segy()")
    parts = list(iter_segy(path, start=a, stop=b, step=step, pair=pair, is_envelope=is_envelope, **segy_kwargs))
    if not parts:
        raise SbpError("no traces in the requested range")
    out = SbpTraces.concatenate(parts)
    out.is_envelope = parts[0].is_envelope if is_envelope is not None else all(p.is_envelope for p in parts)
    return out


def to_segy(traces: SbpTraces, path, *, sample_format: int = 5, byte_order: str = ">", text_lines=None, coordinate_units: str = "arc_seconds",
            revision: Tuple[int, int] = (1, 0)) -> int:
    """Write a container as SEG-Y (fixed length if every trace has the same length, else variable). Geographic
    positions go in as seconds of arc, projected ones as length (see :class:`sidescan.segy.SegyWriter`). The sample
    interval is stored in whole microseconds in rev 1: an interval that is not a whole number of microseconds is
    rounded (use ``revision=(2, 0)`` to keep it as a float64 in the binary header). Returns the trace count."""
    dt_us = float(np.median(traces.sample_interval_s)) * 1e6
    if revision[0] < 2 and abs(dt_us - round(dt_us)) > 1e-3:
        log.warning("sample interval %.4f us is not a whole microsecond; rev 1 SEG-Y stores %d us", dt_us, round(dt_us))
    fixed = bool(np.all(traces.n_samples == traces.n_samples[0]))
    units = coordinate_units if traces.coord_kind == "geographic" else ("length" if traces.coord_kind == "projected" else None)
    with _segy.SegyWriter(path, sample_interval_us=dt_us, samples_per_trace=int(traces.n_samples[0]) if fixed else None, sample_format=sample_format,
                          byte_order=byte_order, text_lines=text_lines, revision=revision) as w:
        for i in range(traces.n_traces):
            kw = {}
            if units and np.isfinite(traces.x[i]) and np.isfinite(traces.y[i]):
                kw.update(x=float(traces.x[i]), y=float(traces.y[i]), coordinate_units=units)
            if np.isfinite(traces.time[i]):
                kw["time"] = float(traces.time[i])
            if traces.water_depth_m is not None and np.isfinite(traces.water_depth_m[i]):
                kw["water_depth_m"] = float(traces.water_depth_m[i])
            si = int(round(traces.sample_interval_s[i] * 1e6))
            if si != int(round(dt_us)):
                kw["sample_interval_us"] = si
            w.write_trace(traces.data[i, : int(traces.n_samples[i])], delay_s=float(traces.delay_s[i]), **kw)
        return w.n_traces


# ------------------------------------------------------------------------------------------
# JSF (EdgeTech sub-bottom subsystem)
# ------------------------------------------------------------------------------------------
def from_pings(pings: Sequence) -> SbpTraces:
    """Build a container from :class:`sidescan.model.Ping` objects of the sub-bottom subsystem.

    The two-way delay and sample interval are recovered from the ping's slant-range fields and the sound speed that
    :mod:`sidescan.jsf` used to make them (``time = 2 x range / speed``), so the speed cancels. JSF data formats 0
    (envelope) and 1 / 9 (analytic: reduced to magnitude by the reader) are envelopes; format 2 is the raw signal."""
    if not len(pings):
        raise SbpError("no pings")
    n = len(pings)
    width = max(p.n_samples for p in pings)
    data = np.full((n, width), np.nan, np.float32)
    ns = np.zeros(n, np.int32)
    dt = np.zeros(n)
    delay = np.zeros(n)
    t = np.full(n, np.nan)
    lon = np.full(n, np.nan)
    lat = np.full(n, np.nan)
    ex = np.full(n, np.nan)
    ny = np.full(n, np.nan)
    aux = {k: np.full(n, np.nan) for k in ("heading_deg", "altitude_m", "sensor_depth_m", "layback_m", "frequency_hz")}
    pnum = np.zeros(n, np.int64)
    fmts = set()
    for i, p in enumerate(pings):
        k = p.n_samples
        data[i, :k] = p.samples
        ns[i] = k
        c = p.sound_speed
        dt[i] = 2.0 * p.range_step_m / c
        delay[i] = 2.0 * p.range_start_m / c
        t[i] = p.time
        if p.lon is not None and p.lat is not None:
            lon[i], lat[i] = p.lon, p.lat
        if p.x is not None and p.y is not None:
            ex[i], ny[i] = p.x, p.y
        for key, val in (("heading_deg", p.heading_deg), ("altitude_m", p.altitude_m), ("sensor_depth_m", p.depth_m), ("layback_m", p.layback_m), ("frequency_hz", p.frequency_hz)):
            if val is not None:
                aux[key][i] = val
        pnum[i] = p.ping_number
        fmts.add(p.meta.get("data_format"))
    if np.isfinite(lon).any():
        x, y, kind = lon, lat, "geographic"
    elif np.isfinite(ex).any():
        x, y, kind = ex, ny, "projected"
    else:
        x, y, kind = lon, lat, "none"
    aux["ping_number"] = pnum
    is_env = fmts <= {0, 1, 9}
    return SbpTraces(data=data, sample_interval_s=dt, delay_s=delay, time=t, x=x, y=y, coord_kind=kind, n_samples=ns, is_envelope=is_env,
                     aux=aux, meta={"format": "jsf", "data_formats": sorted(f for f in fmts if f is not None), "subsystem": pings[0].meta.get("subsystem"),
                                    "channel": pings[0].meta.get("channel")})


def iter_jsf(path, block_pings: int = 500, *, subsystem: int = 0, channel: Optional[int] = None, max_pings: Optional[int] = None) -> Iterator[SbpTraces]:
    """Yield blocks of ``block_pings`` sub-bottom pings from a JSF file (type 80 messages of ``subsystem``, 0 for the
    sub-bottom). ``channel`` keeps one channel (most sub-bottom systems have only channel 0)."""
    from . import jsf

    buf: list = []
    for p in jsf.read_pings(path, subsystems=[subsystem], max_pings=max_pings):
        if channel is not None and p.meta.get("channel") != channel:
            continue
        buf.append(p)
        if len(buf) >= block_pings:
            yield from_pings(buf)
            buf = []
    if buf:
        yield from_pings(buf)


def read_jsf(path, *, subsystem: int = 0, channel: Optional[int] = None, step: int = 1, max_pings: Optional[int] = None,
             max_bytes: int = 2 * 1024 ** 3) -> SbpTraces:
    """Load the sub-bottom pings of a JSF file (every ``step``-th ping) as one :class:`SbpTraces`.

    ``max_bytes`` bounds the result; the ping headers are scanned first (no samples read) to find out the size."""
    from . import jsf

    n = widest = 0
    for p in jsf.read_pings(path, subsystems=[subsystem], headers_only=True, max_pings=max_pings):
        if channel is not None and p.meta.get("channel") != channel:
            continue
        n += 1
        widest = max(widest, p.n_samples)
    n_out = len(range(0, n, step))
    if n_out == 0:
        raise SbpError(f"no sub-bottom pings (subsystem {subsystem}) in {path}")
    need = n_out * widest * 4
    if need > max_bytes:
        raise SbpError(f"{n_out} pings x {widest} samples need about {need / 1e9:.1f} GB; raise max_bytes or use step=")
    kept: list = []
    k = 0
    for p in jsf.read_pings(path, subsystems=[subsystem], max_pings=max_pings):
        if channel is not None and p.meta.get("channel") != channel:
            continue
        if k % step == 0:
            kept.append(p)
        k += 1
    out = from_pings(kept)
    out.trace_index = np.arange(0, n, step, dtype=np.int64)[: out.n_traces]
    return out


# ------------------------------------------------------------------------------------------
# processing
# ------------------------------------------------------------------------------------------
def _row_chunks(n_rows: int, n_cols: int, budget_elems: int = 2_000_000) -> Iterator[slice]:
    step = max(1, budget_elems // max(1, n_cols))
    for a in range(0, n_rows, step):
        yield slice(a, min(a + step, n_rows))


def _nanmean0(a: np.ndarray) -> np.ndarray:
    """Mean over the first axis ignoring NaN; all-NaN columns stay NaN (no warning)."""
    if a.shape[0] == 1:
        return a[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(a, axis=0)


def _valid_mask(tr: SbpTraces) -> np.ndarray:
    return np.arange(tr.max_samples)[None, :] < tr.n_samples[:, None]


def envelope(tr: SbpTraces, *, remove_dc: bool = True, inplace: bool = False) -> SbpTraces:
    """Amplitude envelope: the magnitude of the analytic signal (Hilbert transform, :func:`scipy.signal.hilbert`).

    The mean of each trace is removed first (``remove_dc``) so a constant offset does not show up as a strong
    event. Already-envelope data is returned as it is. NaN padding is kept."""
    if tr.is_envelope:
        return tr
    out = tr.data if inplace else tr.data.copy()
    m = tr.max_samples
    nfast = _fft.next_fast_len(2 * m - 1 if m > 1 else 1)
    for sl in _row_chunks(tr.n_traces, nfast):
        blk = out[sl].astype(np.float64)
        valid = np.isfinite(blk)
        cnt = np.maximum(valid.sum(axis=1, keepdims=True), 1)
        blk = np.where(valid, blk, 0.0)
        if remove_dc:
            mean = blk.sum(axis=1, keepdims=True) / cnt
            blk = np.where(valid, blk - mean, 0.0)
        env = np.abs(_signal.hilbert(blk, N=nfast, axis=1))[:, :m]
        out[sl] = np.where(valid, env, np.nan).astype(np.float32)
    return tr.with_data(out, is_envelope=True)


def tvg(tr: SbpTraces, *, exponent: float = 1.0, db_per_s: float = 0.0, t_ref_s: float = 0.005, max_gain_db: float = 60.0,
        inplace: bool = False) -> SbpTraces:
    """Time-varying gain: ``g(t) = (max(t, t_ref) / t_ref) ** exponent * 10 ** (db_per_s * (t - t_ref) / 20)`` with ``t`` the
    two-way time from the firing (delay included), capped at ``max_gain_db``.

    ``exponent`` 1 compensates spherical spreading of an amplitude; ``db_per_s`` adds a linear-in-time gain in dB
    (absorption), e.g. 20 dB per 100 ms is ``200``. Gain is 1 at and before ``t_ref_s``."""
    if t_ref_s <= 0:
        raise SbpError("t_ref_s must be positive")
    out = tr.data if inplace else tr.data.copy()
    cap = 10.0 ** (max_gain_db / 20.0)
    j = np.arange(tr.max_samples, dtype=np.float64)
    for sl in _row_chunks(tr.n_traces, tr.max_samples):
        t = tr.delay_s[sl, None] + tr.sample_interval_s[sl, None] * j[None, :]
        tt = np.maximum(t, t_ref_s)
        g = (tt / t_ref_s) ** exponent
        if db_per_s:
            g = g * 10.0 ** (db_per_s * (tt - t_ref_s) / 20.0)
        out[sl] = (out[sl] * np.minimum(g, cap)).astype(np.float32)
    return tr.with_data(out)


def agc(tr: SbpTraces, window_s: float = 0.02, *, target: float = 1.0, max_gain_db: float = 40.0, inplace: bool = False) -> SbpTraces:
    """Automatic gain control: divide each sample by the RMS in a sliding window of ``window_s`` seconds centred on it.

    The output level is ``target`` times the RMS of the whole input, so the numbers stay in the units of the data and
    ``target=1`` keeps the overall level. The window RMS is never taken below ``rms_all x 10**(-max_gain_db/20)``,
    which caps the boost and stops quiet water-column noise from being blown up. NaN padding is kept."""
    if window_s <= 0:
        raise SbpError("window_s must be positive")
    out = tr.data if inplace else tr.data.copy()
    valid_all = np.isfinite(tr.data)
    if not valid_all.any():
        return tr.with_data(out)
    rms_all = float(np.sqrt(np.mean(np.square(tr.data[valid_all].astype(np.float64)))))
    if rms_all == 0.0:
        return tr.with_data(out)
    w = max(3, int(round(window_s / float(np.median(tr.sample_interval_s)))))
    w = min(w, tr.max_samples)
    floor = rms_all * 10.0 ** (-max_gain_db / 20.0)
    for sl in _row_chunks(tr.n_traces, tr.max_samples):
        blk = out[sl].astype(np.float64)
        valid = np.isfinite(blk)
        sq = np.where(valid, blk * blk, 0.0)
        num = ndi.uniform_filter1d(sq, size=w, axis=1, mode="constant", cval=0.0)
        cnt = ndi.uniform_filter1d(valid.astype(np.float64), size=w, axis=1, mode="constant", cval=0.0)
        local = np.sqrt(num / np.maximum(cnt, 1e-12))
        gain = target * rms_all / np.maximum(local, floor)
        out[sl] = np.where(valid, blk * gain, np.nan).astype(np.float32)
    return tr.with_data(out)


def twt_to_depth(twt_s, velocity: float = DEFAULT_VELOCITY, reference_depth_m: float = 0.0):
    """Depth in metres from two-way time: ``reference_depth_m + velocity x twt / 2`` with one constant velocity.

    With the default reference depth of 0 this is the depth below the transducer. Tide, heave, tow depth and sound
    velocity changes with depth are not handled."""
    if velocity <= 0:
        raise SbpError("velocity must be positive")
    return reference_depth_m + velocity * np.asarray(twt_s, dtype=np.float64) / 2.0


def depth_to_twt(depth_m, velocity: float = DEFAULT_VELOCITY, reference_depth_m: float = 0.0):
    """Inverse of :func:`twt_to_depth`."""
    if velocity <= 0:
        raise SbpError("velocity must be positive")
    return 2.0 * (np.asarray(depth_m, dtype=np.float64) - reference_depth_m) / velocity


def resample_to_grid(tr: SbpTraces, t_start_s: float, n_rows: int, dt_s: float) -> np.ndarray:
    """All traces on one two-way-time axis ``t_start_s + dt_s x arange(n_rows)``: float32 (n_traces, n_rows), NaN where a
    trace has no data. Traces with the same interval and a delay that differs by a whole number of samples are just
    shifted; anything else is linearly interpolated."""
    out = np.full((tr.n_traces, n_rows), np.nan, np.float32)
    t_axis = t_start_s + dt_s * np.arange(n_rows)
    for i in range(tr.n_traces):
        k = int(tr.n_samples[i])
        if k == 0:
            continue
        di, d0 = tr.sample_interval_s[i], tr.delay_s[i]
        shift = (d0 - t_start_s) / dt_s
        if abs(di - dt_s) <= 1e-9 * dt_s and abs(shift - round(shift)) < 1e-6:
            s = int(round(shift))
            lo, hi = max(0, s), min(n_rows, s + k)
            if hi > lo:
                out[i, lo:hi] = tr.data[i, lo - s : hi - s]
        else:
            tt = d0 + di * np.arange(k)
            out[i] = np.interp(t_axis, tt, tr.data[i, :k], left=np.nan, right=np.nan)
    return out


@dataclass
class SeabedPick:
    """Result of :func:`pick_seabed`: per trace two-way time (s) of the pick, the envelope amplitude there, and a
    quality 0..1 (the pick's amplitude relative to the largest value in the search window of that trace; low values
    mean a weak or doubtful pick). NaN where a trace has no data in the search window."""

    twt_s: np.ndarray
    amplitude: np.ndarray
    quality: np.ndarray

    def depth_m(self, velocity: float = DEFAULT_VELOCITY, reference_depth_m: float = 0.0) -> np.ndarray:
        return twt_to_depth(self.twt_s, velocity, reference_depth_m)


def _drop_altitude_spikes(alt: np.ndarray, limit_m: float, window: int = 25) -> np.ndarray:
    """The altitudes with those that differ from the median of their ``window`` neighbours by more than ``limit_m`` set to NaN (a recorded
    altitude can be a placeholder such as the lowest value of a range, or a spike); NaN stays NaN."""
    n = alt.size
    if n == 0:
        return alt
    half = window // 2
    pad = np.concatenate([np.full(half, np.nan), alt, np.full(half, np.nan)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
        med = np.nanmedian(np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1), axis=1)
    out = alt.copy()
    out[np.isfinite(med) & (np.abs(alt - med) > limit_m)] = np.nan
    return out


def pick_seabed(tr: SbpTraces, *, min_twt_s: Optional[float] = None, max_twt_s: Optional[float] = None, max_jump_s: float = 0.002,
                jump_penalty: float = 0.02, smooth_s: Optional[float] = None, prefer_early: float = 0.0,
                guide_altitude_m: Optional[np.ndarray] = None, guide_halfwidth_m: float = 3.0,
                velocity: float = DEFAULT_VELOCITY) -> SeabedPick:
    """First-pass seabed pick: the strongest reflector, forced to be continuous.

    1. Take the envelope (computed if the container holds the raw signal) and put all traces on one time axis.
    2. Score each sample by its envelope relative to the strongest sample of that trace inside the search window
       ``min_twt_s`` .. ``max_twt_s`` (absolute two-way times; default: everything). Exclude the direct pulse and
       ringing with ``min_twt_s``, and deeper multiples with ``max_twt_s``.
    3. Find the path through all traces with the largest total score, where the pick may move at most ``max_jump_s``
       between neighbouring traces and each sample of movement costs ``jump_penalty`` (dynamic programming).
       ``prefer_early`` (score per full window) favours shallower events over deeper ones of similar strength.
    4. Refine each pick to a fraction of a sample by fitting a parabola to the envelope around it.

    ``guide_altitude_m`` (one value per trace, metres, NaN where unknown): the height of the sonar above the seabed that the
    system recorded in each ping. The pick is then kept within ``guide_halfwidth_m`` metres of the two-way time of that height
    at ``velocity`` (samples outside get a score of -1, as if there were no data); traces without a finite height are not
    limited, and a height that differs from the median of its 25 neighbours by more than the half width (a placeholder or a spike) is
    treated as unknown. This stops the pick from jumping to a stronger reflector below the seabed or to a multiple.

    The path is found for the traces given, so pick a block at a time with care: the first trace of the next block
    is not tied to the last of this one. Memory: one byte (or two) per trace per window sample for the back-pointers.
    """
    env = envelope(tr)
    dt = float(np.median(env.sample_interval_s))
    t0 = float(env.delay_s.min())
    t1 = float(env.end_s.max())
    lo_t = t0 if min_twt_s is None else max(t0, min_twt_s)
    hi_t = t1 if max_twt_s is None else min(t1, max_twt_s)
    if hi_t <= lo_t:
        raise SbpError("the search window holds no samples")
    n_rows = int(round((hi_t - lo_t) / dt)) + 1
    grid = resample_to_grid(env, lo_t, n_rows, dt)
    valid = np.isfinite(grid)
    g = np.where(valid, grid, 0.0)
    if smooth_s is None:
        smooth_n = 3
    else:
        smooth_n = max(1, int(round(smooth_s / dt)))
    if smooth_n > 1:
        g = ndi.uniform_filter1d(g, size=smooth_n, axis=1, mode="nearest")
    peak = g.max(axis=1, keepdims=True)
    score = np.where(peak > 0, g / np.where(peak > 0, peak, 1.0), 0.0).astype(np.float32)
    if prefer_early:
        score -= np.float32(prefer_early) * (np.arange(n_rows, dtype=np.float32) / max(n_rows - 1, 1))[None, :]
    score[~valid] = -1.0  # never pick where there is no data
    if guide_altitude_m is not None:
        ga = np.asarray(guide_altitude_m, np.float64).reshape(-1)
        if ga.size != tr.n_traces:
            raise SbpError(f"the guide has {ga.size} values for {tr.n_traces} traces")
        ga = _drop_altitude_spikes(ga, float(guide_halfwidth_m))
        t_row = lo_t + np.arange(n_rows, dtype=np.float64) * dt
        t_guide = 2.0 * ga / float(velocity)
        hw = 2.0 * float(guide_halfwidth_m) / float(velocity)
        outside = np.abs(t_row[None, :] - t_guide[:, None]) > hw
        outside &= np.isfinite(t_guide)[:, None]
        score[outside] = -1.0
    n = tr.n_traces
    J = max(1, int(round(max_jump_s / dt)))
    J = min(J, max(1, n_rows - 1))
    lam = np.float32(jump_penalty)
    bp = np.zeros((n, n_rows), np.int8 if J < 127 else np.int16)  # offset d = bp - J (predecessor index = k + d)
    prev = score[0].copy()
    neg = np.float32(-1e9)
    for i in range(1, n):
        best = prev.copy()
        arg = np.full(n_rows, J, bp.dtype)
        for d in range(1, J + 1):
            pen = lam * d
            # predecessor k + d (comes from deeper) and k - d (shallower)
            cand = np.full(n_rows, neg, np.float32)
            cand[: n_rows - d] = prev[d:] - pen
            m = cand > best
            best = np.where(m, cand, best)
            arg = np.where(m, J + d, arg).astype(bp.dtype)
            cand = np.full(n_rows, neg, np.float32)
            cand[d:] = prev[: n_rows - d] - pen
            m = cand > best
            best = np.where(m, cand, best)
            arg = np.where(m, J - d, arg).astype(bp.dtype)
        bp[i] = arg
        prev = best + score[i]
    path = np.zeros(n, np.int64)
    k = int(np.argmax(prev))
    path[-1] = k
    for i in range(n - 1, 0, -1):
        k = k + int(bp[i, k]) - J
        path[i - 1] = k
    # sub-sample refinement on the unsmoothed envelope
    rows = np.arange(n)
    km = np.clip(path, 1, n_rows - 2)
    a, b, c = grid[rows, km - 1], grid[rows, km], grid[rows, km + 1]
    denom = a - 2 * b + c
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = np.where(np.isfinite(denom) & (denom < 0) & (path == km), 0.5 * (a - c) / denom, 0.0)
    delta = np.clip(np.nan_to_num(delta), -0.5, 0.5)
    twt = lo_t + (path + delta) * dt
    amp = grid[rows, path]
    qual = np.where(peak[:, 0] > 0, np.clip(g[rows, path] / np.where(peak[:, 0] > 0, peak[:, 0], 1.0), 0, 1), np.nan)
    nodata = ~valid.any(axis=1)
    twt = np.where(nodata, np.nan, twt)
    amp = np.where(nodata, np.nan, amp)
    qual = np.where(nodata, np.nan, qual)
    return SeabedPick(twt_s=twt, amplitude=amp.astype(np.float32), quality=qual.astype(np.float32))


# ------------------------------------------------------------------------------------------
# image
# ------------------------------------------------------------------------------------------
@dataclass
class SbpImage:
    """A section ready for ``imshow`` / a canvas. No plotting is done here.

    ``image``: float32 (n_rows, n_cols), 0 (quiet) to 1 (loud); row 0 is the shallowest time or depth. ``valid`` is
    False where there is no data (those pixels are 0 in ``image``). ``rows``: the axis of the rows, seconds of two-way
    time (``domain="time"``) or metres (``"depth"``). ``trace_pos``: the (fractional) trace number of each column
    within the container; ``distance_m``, ``x``, ``y``, ``time``: per column (NaN/None if unknown). ``vmin_db`` /
    ``vmax_db``: the decibel range mapped to 0..1 (None when ``db=False``)."""

    image: np.ndarray
    valid: np.ndarray
    rows: np.ndarray
    domain: str
    trace_pos: np.ndarray
    distance_m: Optional[np.ndarray]
    x: np.ndarray
    y: np.ndarray
    time: np.ndarray
    vmin_db: Optional[float]
    vmax_db: Optional[float]
    velocity: float
    reference_depth_m: float

    @property
    def extent(self) -> Tuple[float, float, float, float]:
        """``(left, right, bottom, top)`` for matplotlib's ``imshow(extent=...)`` with ``origin="upper"``: the columns span
        ``distance_m`` if known, otherwise trace numbers."""
        if self.distance_m is not None and np.isfinite(self.distance_m).any():
            left, right = float(np.nanmin(self.distance_m)), float(np.nanmax(self.distance_m))
        else:
            left, right = float(self.trace_pos[0]), float(self.trace_pos[-1])
        step = float(self.rows[1] - self.rows[0]) if self.rows.size > 1 else 0.0
        return (left, right, float(self.rows[-1] + step / 2), float(self.rows[0] - step / 2))

    def overlay(self, pick: SeabedPick) -> np.ndarray:
        """A pick as values on this image's row axis (seconds, or metres for a depth image), one per trace of the
        container. Index with ``trace_pos`` to follow the columns."""
        if self.domain == "time":
            return pick.twt_s
        return twt_to_depth(pick.twt_s, self.velocity, self.reference_depth_m)


def make_image(tr: SbpTraces, *, domain: str = "time", velocity: float = DEFAULT_VELOCITY, reference_depth_m: float = 0.0,
               t_start_s: Optional[float] = None, t_end_s: Optional[float] = None, gain: Optional[dict] = None,
               agc_window_s: Optional[float] = None, db: bool = True, dynamic_range_db: float = 45.0,
               clip_percentile: float = 99.5, max_columns: Optional[int] = None, max_rows: Optional[int] = None,
               max_bytes: int = 1024 ** 3) -> SbpImage:
    """Envelope -> gain -> optional AGC -> common time axis -> decibels -> 0..1 image, as one call.

    ``domain``: ``"time"`` (rows are two-way time, s) or ``"depth"`` (rows are metres = ``reference_depth_m + velocity x
    t / 2``; a single constant velocity, see :func:`twt_to_depth`).
    ``t_start_s`` / ``t_end_s``: absolute two-way time window (default: everything any trace holds).
    ``gain``: ``None`` for no time-varying gain, or a dict of :func:`tvg` arguments, e.g. ``{"exponent": 1.0, "db_per_s": 0}``;
    ``{}`` means the :func:`tvg` defaults. ``agc_window_s``: apply :func:`agc` with this window.
    ``db``: map decibels (``dynamic_range_db`` below the ``clip_percentile`` level of the data, which is 1.0) linearly
    to 0..1; ``db=False`` maps the linear amplitude, with the same reference level, to 0..1.
    ``max_columns`` / ``max_rows``: average neighbouring traces / samples so the picture is at most that big (for a
    screen or a PNG). The input container is not changed."""
    if domain not in ("time", "depth"):
        raise SbpError("domain must be 'time' or 'depth'")
    if tr.n_traces == 0:
        raise SbpError("no traces")
    # the chain works on a private copy; the original container is never modified
    work = envelope(tr.with_data(tr.data.copy()), inplace=True) if not tr.is_envelope else tr.with_data(tr.data.copy())
    if gain is not None:
        work = tvg(work, inplace=True, **gain)
    if agc_window_s:
        work = agc(work, agc_window_s, inplace=True)
    dt = float(np.median(work.sample_interval_s))
    t0 = float(work.delay_s.min()) if t_start_s is None else float(t_start_s)
    t1 = float(work.end_s.max()) if t_end_s is None else float(t_end_s)
    if t1 <= t0:
        raise SbpError("t_end_s must be after t_start_s")
    n_rows = int(round((t1 - t0) / dt)) + 1
    gcol = 1 if not max_columns or work.n_traces <= max_columns else int(np.ceil(work.n_traces / max_columns))
    n_cols = int(np.ceil(work.n_traces / gcol))
    if n_cols * n_rows * 4 > max_bytes:
        raise SbpError(f"the image would be {n_cols} x {n_rows} pixels (about {n_cols * n_rows * 4 / 1e9:.1f} GB); set max_columns / max_rows or a time window")
    img = np.full((n_rows, n_cols), np.nan, np.float32)
    pos = np.zeros(n_cols)
    for c in range(n_cols):
        a, b = c * gcol, min((c + 1) * gcol, work.n_traces)
        sub = work.subset(slice(a, b))
        g = resample_to_grid(sub, t0, n_rows, dt)
        col = _nanmean0(g)
        img[:, c] = col
        pos[c] = (a + b - 1) / 2.0
    grow = int(np.ceil(n_rows / max_rows)) if max_rows and n_rows > max_rows else 1
    rows_t = t0 + dt * np.arange(n_rows)
    if grow > 1:
        nr = int(np.ceil(n_rows / grow))
        pad = np.full((nr * grow, n_cols), np.nan, np.float32)
        pad[:n_rows] = img
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            img = np.nanmean(pad.reshape(nr, grow, n_cols), axis=1).astype(np.float32)
        rows_t = np.array([rows_t[a : a + grow].mean() for a in range(0, n_rows, grow)])
    valid = np.isfinite(img)
    vals = img[valid]
    if vals.size == 0:
        raise SbpError("the chosen window holds no data")
    if vals.size > 2_000_000:
        vals = vals[:: int(np.ceil(vals.size / 2_000_000))]
    ref = float(np.percentile(vals[vals > 0], clip_percentile)) if np.any(vals > 0) else 1.0
    ref = ref if ref > 0 else 1.0
    if db:
        with np.errstate(divide="ignore", invalid="ignore"):
            level = 20.0 * np.log10(np.maximum(img, 1e-30) / ref)
        out = np.clip((level + dynamic_range_db) / dynamic_range_db, 0.0, 1.0)
        vmin, vmax = -dynamic_range_db, 0.0
    else:
        out = np.clip(img / ref, 0.0, 1.0)
        vmin = vmax = None
    out = np.where(valid, out, 0.0).astype(np.float32)
    # per column metadata: first/last trace of each group -> mean position
    cols_idx = [np.arange(c * gcol, min((c + 1) * gcol, work.n_traces)) for c in range(n_cols)]
    mean = lambda arr: np.array([np.nanmean(arr[i]) if np.isfinite(arr[i]).any() else np.nan for i in cols_idx])  # noqa: E731
    dist = work.along_track_m()
    rows = rows_t if domain == "time" else twt_to_depth(rows_t, velocity, reference_depth_m)
    return SbpImage(image=out, valid=valid, rows=rows, domain=domain, trace_pos=pos,
                    distance_m=None if dist is None else mean(dist), x=mean(work.x), y=mean(work.y), time=mean(work.time),
                    vmin_db=vmin, vmax_db=vmax, velocity=velocity, reference_depth_m=reference_depth_m)
