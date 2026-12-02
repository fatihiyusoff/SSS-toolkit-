"""One sub-bottom line open for picking: the traces, the picture of the section, the pick and its edits, the files.

This is everything the sub-bottom window does except drawing it, so it is tested without a screen. ``sidescan/sbpqt.py`` only shows
what is here and passes the mouse on.

* :class:`SbpSession`: open a line (:meth:`~SbpSession.from_file`, or traces you already have), make the picture
  (:meth:`~SbpSession.render`), run the automatic pick (:meth:`~SbpSession.run_auto`), edit through ``session.editor`` (a
  :class:`~sidescan.sbpedit.PickEditor`), read what is under the cursor (:meth:`~SbpSession.info_at`), save the pick
  (:meth:`~SbpSession.save`, a sidecar file beside the data) and write a CSV (:meth:`~SbpSession.export_csv`).
* :func:`synthetic_traces`: a made-up line (a sloping seabed, a layer under it, a multiple) for tests and the window's self-test.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from . import sbp
from . import sbpedit
from .sbp import DEFAULT_VELOCITY, SbpError, SbpTraces
from .sbpedit import PickEditor, PickFileError

PALETTES = ("gray_r", "gray", "viridis", "magma", "jet")
MAX_COLUMNS = 4000
MAX_ROWS = 1600
MAX_GRID_BYTES = 1_500_000_000  # the envelope grid used for snapping (traces x samples, float32)


class SessionError(SbpError):
    pass


def palette_lut(name: str) -> np.ndarray:
    """256 x 3 uint8 colours of a colour map (matplotlib's if it is there, otherwise grey)."""
    x = np.linspace(0.0, 1.0, 256)
    try:
        import matplotlib

        rgba = matplotlib.colormaps[name](x)
        return np.round(rgba[:, :3] * 255).astype(np.uint8)
    except Exception:  # unknown name or no matplotlib
        g = np.round((1.0 - x if name.endswith("_r") else x) * 255).astype(np.uint8)
        return np.stack([g, g, g], axis=1)


@dataclass
class SectionImage:
    """The picture of the section for the screen: ``pixels`` uint8 (height, padded_width) holding 0..255 (index into a palette; every row
    is padded to a multiple of 4 bytes, which Qt wants), the real width is ``width``. The picture covers traces ``x0 .. x1`` (a trace
    ``i`` spans ``i - 0.5 .. i + 0.5``) and two-way times ``y0 .. y1`` seconds, row 0 at the top."""

    pixels: np.ndarray
    width: int
    height: int
    x0: float
    x1: float
    y0: float
    y1: float
    vmin_db: Optional[float] = None
    vmax_db: Optional[float] = None

    @property
    def bounds(self) -> Tuple[float, float, float, float]:
        return (self.x0, self.x1, self.y0, self.y1)


def synthetic_traces(n_traces: int = 400, n_samples: int = 1600, seed: int = 0, trough: bool = True) -> Tuple[SbpTraces, np.ndarray]:
    """A made-up line: a seabed that slopes and (with ``trough``) drops steeply in the middle, a weaker layer 4 ms under it and a
    multiple at twice the time, with noise, positions every 0.5 m along a straight line and a recorded altitude. Returns
    ``(traces, true seabed two-way time in seconds)``."""
    dt = 50e-6
    rng = np.random.default_rng(seed)
    data = rng.normal(0.0, 0.02, (n_traces, n_samples))
    k = np.arange(61) - 30
    a = (np.pi * 3000.0 * k * dt) ** 2
    wavelet = (1 - 2 * a) * np.exp(-a)
    x = np.arange(n_traces, dtype=float)
    seabed = 0.030 + 0.006 * np.sin(np.linspace(0, 2.5, n_traces)) + 0.00004 * x
    if trough:
        seabed = seabed + 0.012 * np.clip((x - 0.45 * n_traces) / (0.1 * n_traces), 0.0, 1.0) * (x < 0.7 * n_traces)
    for i in range(n_traces):
        for t, amp in ((seabed[i], 1.0), (seabed[i] + 0.004, 0.35), (2 * seabed[i], 0.6)):
            c = int(round(t / dt))
            if c - 30 >= 0 and c + 31 <= n_samples:
                data[i, c - 30 : c + 31] += amp * wavelet
    lon = 100.0 + x * 0.5 / 111320.0
    lat = np.full(n_traces, 1.0)
    return (SbpTraces(data=data.astype(np.float32), sample_interval_s=dt, delay_s=0.0, x=lon, y=lat, coord_kind="geographic",
                      time=1.7e9 + x * 0.25, trace_index=np.arange(n_traces), is_envelope=False,
                      aux={"altitude_m": seabed * DEFAULT_VELOCITY / 2.0}), seabed)


class SbpSession:
    """One line open for picking. ``source`` is the data file (the pick is kept beside it); ``velocity`` m/s turns two-way time into depth."""

    def __init__(self, traces: SbpTraces, source: str = "", velocity: float = DEFAULT_VELOCITY, editor: Optional[PickEditor] = None):
        if traces.n_traces < 2:
            raise SessionError("a line needs at least two traces to be shown")
        self.traces = traces
        self.source = str(source or "")
        self.velocity = float(velocity)
        self.notes: list = []  # things the user should be told (a pick file that was not used, ...)
        self.distance_m = traces.along_track_m()
        self.has_altitude = "altitude_m" in traces.aux and bool(np.isfinite(traces.aux["altitude_m"]).any())
        self.editor = editor if editor is not None else PickEditor(np.full(traces.n_traces, np.nan))
        if self.editor.n_traces != traces.n_traces:
            raise SessionError("the pick does not belong to this line (different number of traces)")
        self._saved_version = self.editor.version
        self._grid: Optional[Tuple[np.ndarray, float, float]] = None
        self.t_min = float(np.nanmin(traces.delay_s))
        self.t_max = float(np.nanmax(traces.end_s))

    # -- opening -----------------------------------------------------------------------------------------------------
    @classmethod
    def from_file(cls, path: str, *, subsystem: int = 0, step: int = 1, max_traces: Optional[int] = None, velocity: float = DEFAULT_VELOCITY,
                  use_sidecar: bool = True, progress: Optional[Callable[[str], None]] = None) -> "SbpSession":
        """Read a ``.jsf`` (sub-bottom subsystem) or ``.sgy`` / ``.segy`` line. If a pick file lies beside it (and has this line's number of
        traces) it is used; otherwise the automatic pick is run."""
        say = progress or (lambda _m: None)
        ext = os.path.splitext(path)[1].lower()
        say(f"reading {os.path.basename(path)} ...")
        step = max(1, int(step))
        if ext in (".sgy", ".segy", ".seg"):
            tr = sbp.read_segy(path, 0, max_traces, step)
        elif ext == ".jsf":
            tr = sbp.read_jsf(path, subsystem=subsystem, step=step, max_pings=max_traces)
        else:
            raise SessionError(f"cannot tell the file type from the extension {ext!r}: use .jsf, .sgy or .segy")
        sess = cls(tr, source=path, velocity=velocity)
        side = sbpedit.sidecar_path(path)
        if use_sidecar and os.path.isfile(side):
            try:
                sess.editor = PickEditor.load(side, n_traces=tr.n_traces)
                sess._saved_version = sess.editor.version
                sess.notes.append(f"the saved pick {os.path.basename(side)} was loaded ({len(sess.editor.edited_runs())} edited stretches)")
                return sess
            except PickFileError as e:
                sess.notes.append(f"the saved pick was not used: {e}")
        say("picking the seabed ...")
        sess.run_auto()
        sess._saved_version = sess.editor.version  # the automatic pick alone is not 'unsaved work'
        return sess

    # -- the automatic pick ---------------------------------------------------------------------------------------------
    def run_auto(self, min_ms: Optional[float] = None, max_ms: Optional[float] = None, guide_altitude: bool = False, guide_width_m: float = 3.0) -> int:
        """(Re)run the automatic pick for the whole line. Stretches edited by hand keep their picks. Returns how many picks changed."""
        guide = None
        if guide_altitude:
            if not self.has_altitude:
                raise SessionError("this line has no recorded altitude to guide the pick")
            guide = self.traces.aux["altitude_m"]
        pick = sbp.pick_seabed(self.traces, min_twt_s=None if min_ms is None else min_ms / 1e3, max_twt_s=None if max_ms is None else max_ms / 1e3,
                               guide_altitude_m=guide, guide_halfwidth_m=guide_width_m, velocity=self.velocity)
        if not np.isfinite(self.editor.twt).any() and not self.editor.can_undo:  # first time: this is the starting point, not an edit
            self.editor = PickEditor(pick.twt_s)
            return int(np.isfinite(pick.twt_s).sum())
        return self.editor.replace_auto(pick.twt_s)

    # -- the picture ------------------------------------------------------------------------------------------------------
    def render(self, *, gain: bool = True, range_db: float = 45.0, agc_ms: Optional[float] = None, max_columns: int = MAX_COLUMNS,
               max_rows: int = MAX_ROWS) -> SectionImage:
        """The section as 0..255 pixels (``gain``: time-varying gain; ``range_db``: dynamic range; ``agc_ms``: automatic gain control)."""
        img = sbp.make_image(self.traces, domain="time", velocity=self.velocity, gain={} if gain else None,
                             agc_window_s=(agc_ms / 1e3 if agc_ms else None), dynamic_range_db=float(range_db), max_columns=max_columns, max_rows=max_rows)
        h, w = img.image.shape
        padded = (w + 3) // 4 * 4
        px = np.zeros((h, padded), np.uint8)
        px[:, :w] = np.clip(np.rint(img.image * 255.0), 0, 255).astype(np.uint8)
        step = float(img.rows[1] - img.rows[0]) if img.rows.size > 1 else float(np.median(self.traces.sample_interval_s))
        return SectionImage(pixels=px, width=w, height=h, x0=-0.5, x1=self.traces.n_traces - 0.5,
                            y0=float(img.rows[0] - step / 2.0), y1=float(img.rows[-1] + step / 2.0), vmin_db=img.vmin_db, vmax_db=img.vmax_db)

    # -- snapping -----------------------------------------------------------------------------------------------------------
    def snap_grid(self) -> Tuple[np.ndarray, float, float]:
        """``(envelope grid, t0_s, dt_s)`` for snapping to a reflector; worked out once, on first use."""
        if self._grid is None:
            tr = self.traces
            dt = float(np.median(tr.sample_interval_s))
            n_rows = int(round((self.t_max - self.t_min) / dt)) + 1
            if tr.n_traces * n_rows * 4 > MAX_GRID_BYTES:
                raise SessionError("this line is too large to snap in one piece (use --step to read every n-th trace)")
            env = tr if tr.is_envelope else sbp.envelope(tr.with_data(tr.data.copy()), inplace=True)
            grid = sbp.resample_to_grid(env, self.t_min, n_rows, dt)
            self._grid = (grid, self.t_min, dt)
        return self._grid

    def draw(self, points, snap: bool = False, window_ms: float = 2.0) -> int:
        """Draw a line ``[(trace, twt_s), ...]`` into the pick (one undo step); with ``snap`` it is pulled to the strongest reflector within
        ``window_ms`` of it. Returns how many picks changed."""
        sn = None
        if snap:
            g, t0, dt = self.snap_grid()
            sn = (g, t0, dt, window_ms / 1e3)
        return self.editor.set_line(points, snap=sn)

    def snap_range(self, i0: int, i1: int, window_ms: float = 2.0) -> int:
        g, t0, dt = self.snap_grid()
        return self.editor.snap(i0, i1, g, t0, dt, window_s=window_ms / 1e3)

    # -- what is under the cursor ----------------------------------------------------------------------------------------------
    def info_at(self, trace: float, twt_s: float) -> Dict[str, object]:
        """Facts about the point ``(trace, twt)`` for a status line: trace number in the file, distance, time, depth, and the pick there."""
        i = int(min(max(round(trace), 0), self.traces.n_traces - 1))
        out: Dict[str, object] = {"trace": i, "file_trace": int(self.traces.trace_index[i]), "twt_ms": twt_s * 1e3,
                                  "depth_m": float(sbp.twt_to_depth(twt_s, self.velocity))}
        if self.distance_m is not None and np.isfinite(self.distance_m[i]):
            out["distance_m"] = float(self.distance_m[i])
        if np.isfinite(self.traces.time[i]):
            out["time"] = float(self.traces.time[i])
        p = self.editor.twt[i]
        if np.isfinite(p):
            out["pick_ms"] = float(p * 1e3)
            out["pick_depth_m"] = float(sbp.twt_to_depth(p, self.velocity))
            sb = sbpedit.seabed_depth_m(self.traces.subset(slice(i, i + 1)), [p], self.velocity)
            if sb is not None and np.isfinite(sb[0]):
                out["seabed_depth_m"] = float(sb[0])
            out["edited"] = bool(self.editor.edited[i])
        if self.has_altitude:
            a = self.traces.aux["altitude_m"][i]
            if np.isfinite(a):
                out["altitude_m"] = float(a)
        return out

    # -- files --------------------------------------------------------------------------------------------------------------------
    @property
    def sidecar(self) -> Optional[str]:
        return sbpedit.sidecar_path(self.source) if self.source else None

    @property
    def dirty(self) -> bool:
        return self.editor.version != self._saved_version

    def save(self, path: Optional[str] = None) -> str:
        """Write the pick file (default: beside the data). The data file itself is never touched."""
        dest = path or self.sidecar
        if not dest:
            raise SessionError("there is no file name to save the pick under")
        self.editor.save(dest, source=self.source)
        self._saved_version = self.editor.version
        return dest

    def export_csv(self, path: str) -> str:
        return sbpedit.write_pick_csv(path, self.traces, self.editor, self.velocity)
