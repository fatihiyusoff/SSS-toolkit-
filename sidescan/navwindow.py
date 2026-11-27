"""Navigation check window: heading and track of a processed line, with the swath outline and heading arrows.

``NavCheckModel`` holds everything (data, smoothing, fold report, view, picking) and ``render`` paints it as a
PIL picture, so all of it is tested without a display. ``NavCheckWindow`` is the thin tkinter shell.

The picture follows the layout of a conventional navigation editor: the track with the swath of every ping on top,
the heading against the record number underneath. Red and green triangles on the outer swath edges (port and
starboard) point the way the heading says the fish is facing, so a wrong heading shows at a glance; the fold report
says whether a folded look comes from the positions, the heading or the pitch.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Dict, Optional, Tuple

import numpy as np

from . import geo, navqc
from . import viewer as V

TRACK_FRACTION = 0.64  # share of the picture height for the track view


class NavCheckModel:
    def __init__(self, ln: "V.LineData"):
        c = ln.cache
        if c is None or "track0" not in c:
            raise ValueError("this line has no cached navigation; process it again first")
        self.ln, self.c = ln, c
        port = c["port"]
        self.t = np.asarray(c["track0"].time, float)
        self.n = self.t.size
        self.raw_heading = None if getattr(port, "heading", None) is None else np.asarray(port.heading, float)
        self.pitch = None if getattr(port, "pitch", None) is None else np.asarray(port.pitch, float)
        self.altitude = None if getattr(port, "altitude", None) is None else np.asarray(port.altitude, float)
        self.use_pitch = c.get("pitch_shift") is not None and self.pitch is not None and self.altitude is not None
        self.gmax = float(max(c["port"].range_m[-1], c["stbd"].range_m[-1]))
        if c.get("max_range"):
            self.gmax = min(self.gmax, float(c["max_range"]))
        self.range_m = float(min(100.0, 0.7 * self.gmax))
        ok = np.isfinite(port.lat) & np.isfinite(port.lon)
        self.fix_E = self.fix_N = np.zeros(0)
        if ok.any():
            E, N, _, _ = geo.latlon_to_utm(np.asarray(port.lat)[ok], np.asarray(port.lon)[ok], ln.zone, ln.north)
            self.fix_E, self.fix_N = np.unique(np.c_[E, N], axis=0).T
        self.params = c.get("smooth") or navqc.SmoothParams()
        self.saved_params = self.params
        self.sel: Optional[int] = None
        self.view = V.View()
        self.show_ping_lines = True
        self.recompute()
        self.fold_before = self._fold(navqc.SmoothParams())

    # -- computation ------------------------------------------------------------------------
    def _fold(self, params) -> "navqc.FoldReport":
        ts = navqc.apply_to_track(self.c["track0"], params)
        return navqc.fold_report(ts.time, ts.E, ts.N, ts.heading_deg, range_m=self.range_m,
                                 pitch_deg=self.pitch if self.use_pitch else None,
                                 altitude_m=self.altitude if self.use_pitch else None)

    def recompute(self) -> None:
        self.track = V.track_from_cache(self.c, self.params)
        self.fold = self._fold(self.params)
        tr = self.track
        (pe, pn), (se, sn) = navqc.swath_edges(tr.E, tr.N, tr.heading_deg, self.gmax)
        self.edges = {"port_E": pe, "port_N": pn, "stbd_E": se, "stbd_N": sn}
        # the same line without the smoothing, to show (and measure) what the smoothing does
        self.track_before = V.track_from_cache(self.c, None) if not self.params.is_empty else tr
        (qe, qn), (re_, rn) = navqc.swath_edges(self.track_before.E, self.track_before.N, self.track_before.heading_deg, self.gmax)
        self.edges_before = {"port_E": qe, "port_N": qn, "stbd_E": re_, "stbd_N": rn}
        # course made good, from the track alone (heavily smoothed), for comparison with the heading
        w = max(3, int(round(30.0 / max(float(np.median(np.diff(self.t))), 1e-3))) | 1)
        Es, Ns = navqc.smooth_values(tr.E, w), navqc.smooth_values(tr.N, w)
        self.course = (np.degrees(np.arctan2(np.gradient(Es), np.gradient(Ns))) + 360.0) % 360.0
        self.stats_raw = navqc.heading_stats(self.raw_heading) if self.raw_heading is not None else None
        self.stats = navqc.heading_stats(tr.heading_deg)

    def set_params(self, params: "navqc.SmoothParams") -> None:
        self.params = params
        self.recompute()

    def set_range(self, range_m: float) -> None:
        if not np.isfinite(range_m) or range_m <= 0:
            raise ValueError("the check range must be above 0 m")
        self.range_m = float(range_m)
        self.recompute()
        self.fold_before = self._fold(navqc.SmoothParams())

    @staticmethod
    def parse_fields(f: Dict[str, object]) -> "navqc.SmoothParams":
        """Smoothing from the window's text fields: heading_size/unit/trim_on/trim and track_*. Raises ValueError with a message."""
        def num(key: str, label: str, lo: float, hi: float = float("inf")) -> float:
            try:
                v = float(str(f.get(key, "0")).strip() or 0)
            except ValueError:
                raise ValueError(f"{label} must be a number") from None
            if not (lo <= v <= hi):
                raise ValueError(f"{label} must be between {lo:g} and {hi:g}")
            return v

        kw = {}
        for name, label in (("heading", "Heading"), ("track", "Track")):
            kw[name + "_size"] = num(name + "_size", f"{label} filter size", 0.0)
            unit = str(f.get(name + "_unit", "records"))
            if unit not in navqc.UNITS:
                raise ValueError(f"{label} filter unit must be records or seconds")
            kw[name + "_unit"] = unit
            kw[name + "_trim"] = num(name + "_trim", f"{label} trim factor", 0.0, 1.0) if f.get(name + "_trim_on") else 0.0
        return navqc.SmoothParams(**kw)

    # -- selection and view -----------------------------------------------------------------
    def select(self, i: Optional[int]) -> None:
        self.sel = None if i is None else int(np.clip(i, 0, self.n - 1))

    def fit(self, w: int, h: int) -> None:
        tr = self.track
        g = self.gmax
        self.view.fit_extent(float(np.min(tr.E)) - g, float(np.min(tr.N)) - g, float(np.max(tr.E)) + g, float(np.max(tr.N)) + g,
                             w, int(h * TRACK_FRACTION))

    def pick_track(self, sx: float, sy: float, w: int, h: int) -> Optional[int]:
        """Ping nearest to a click in the track view (None if the click is not in it or far from the track)."""
        ht = int(h * TRACK_FRACTION)
        if not (0 <= sx < w and 0 <= sy < ht):
            return None
        x, y = self.view.screen(self.track.E, self.track.N, w, ht)
        d = np.hypot(x - sx, y - sy)
        i = int(np.argmin(d))
        return i if d[i] < 25 else None

    def pick_heading(self, sx: float, sy: float, w: int, h: int) -> Optional[int]:
        """Ping at the horizontal position of a click in the heading plot."""
        ht = int(h * TRACK_FRACTION)
        if sy < ht or not (0 <= sx < w):
            return None
        x0, x1 = _HEAD_LEFT, w - 10
        return int(np.clip(round((sx - x0) / max(x1 - x0, 1) * (self.n - 1)), 0, self.n - 1))

    def describe_selected(self) -> str:
        if self.sel is None:
            return "click the track or the heading plot to pick a ping"
        i = self.sel
        raw = "" if self.raw_heading is None or not np.isfinite(self.raw_heading[i]) else f", header {self.raw_heading[i]:.1f}"
        pit = "" if self.pitch is None else f", pitch {self.pitch[i]:+.1f}"
        return (f"record {i + 1} of {self.n}: heading {self.track.heading_deg[i] % 360:.1f}{raw}, course {self.course[i]:.1f}{pit}"
                f"{' (folds)' if i > 0 and self.fold.folded[i - 1] else ''}")

    # -- saving -----------------------------------------------------------------------------
    def save(self) -> str:
        """Write (or remove, if there is no smoothing) ``<file>.navsmooth.json``; returns a message."""
        path = navqc.sidecar_path(self.ln.path)
        if self.params.is_empty:
            if os.path.exists(path):
                os.remove(path)
            msg = f"no smoothing; removed {os.path.basename(path)}" if self.saved_params is not None and not self.saved_params.is_empty else "no smoothing set"
        else:
            self.params.save(path)
            msg = f"saved {os.path.basename(path)} ({self.params.describe()})"
        self.saved_params = self.params
        return msg

    def rebuilt_line(self, progress=None) -> "V.LineData":
        """The line re-rendered with the current smoothing (and its manual nav edits)."""
        return V.rebuild_line(self.ln, self.ln.edits, progress, smooth=self.params if not self.params.is_empty else None)

    def change_text(self) -> str:
        """What the smoothing moved, in metres on the ground: the track, and the swath edges at the far range."""
        if self.params.is_empty:
            return "no smoothing: the mosaic is as processed"
        b, a = self.track_before, self.track
        dpos = np.hypot(a.E - b.E, a.N - b.N)
        dh = np.abs(navqc.wrap180(a.heading_deg - b.heading_deg))
        de = np.maximum(np.hypot(self.edges["port_E"] - self.edges_before["port_E"], self.edges["port_N"] - self.edges_before["port_N"]),
                        np.hypot(self.edges["stbd_E"] - self.edges_before["stbd_E"], self.edges["stbd_N"] - self.edges_before["stbd_N"]))
        return (f"smoothing moved the track by {np.median(dpos):.2f} m (max {dpos.max():.1f}), the heading by {np.median(dh):.2f} deg "
                f"(max {dh.max():.1f}) and the swath edge {self.gmax:.0f} m out by {np.median(de):.2f} m (max {de.max():.1f}, "
                f"{100 * np.mean(de > 0.5):.0f} % of pings over 0.5 m)")

    def report_text(self) -> str:
        tr0 = self.c["track0"]
        names = {"header": "towfish compass", "track": "course of the filtered track", "nmea": "NMEA course"}
        lines = [f"heading source: {names.get(tr0.heading_source, tr0.heading_source)}", self.change_text(), self.fold.summary()]
        chk = navqc.compass_vs_course(tr0)
        if chk is not None:
            lines.append(f"recorded heading minus track course: {chk['diff']:+.1f} deg (scatter {chk['spread']:.1f} deg)")
            w = navqc.compass_warning(tr0)
            if w:
                lines.append(w)
        if self.fold_before.n_folded != self.fold.n_folded or not self.params.is_empty:
            lines.append(f"without smoothing: {self.fold_before.n_folded} of {self.fold_before.n_pairs} fold")
        if self.stats_raw is not None:
            s = self.stats_raw
            lines.append(f"header heading: spread {s['std']:.2f} deg, largest step {s['max_step']:.2f} deg, steps over 30 deg: {s['n_big_steps']}")
        s = self.stats
        lines.append(f"heading used: spread {s['std']:.2f} deg, largest step {s['max_step']:.2f} deg")
        if self.use_pitch:
            lines.append("pitch correction is in force (its fold part is counted as 'pitch')")
        for t0, t1, cause, n in self.fold.stretches[:6]:
            lines.append(f"  {t0 - self.t[0]:.0f}-{t1 - self.t[0]:.0f} s: {n} folded pairs, mostly {cause}")
        return "\n".join(lines)


# --------------------------------------------------------------------------------------
# drawing
# --------------------------------------------------------------------------------------
_HEAD_LEFT = 62
_BG = (255, 255, 255)


def _nice_step(span: float, target: int = 6) -> float:
    return V._nice_length(max(span / target, 1e-9))


def render(model: NavCheckModel, w: int, h: int):
    """Track view with swaths and heading arrows (top) and heading plot (bottom) as a PIL RGB image."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (w, h), _BG)
    ht = int(h * TRACK_FRACTION)
    top = Image.new("RGB", (w, ht), _BG)  # its own picture, so swaths running off the track view are cut at its edge
    _render_track(model, ImageDraw.Draw(top), w, ht)
    im.paste(top, (0, 0))
    d = ImageDraw.Draw(im)
    d.line([(0, ht), (w, ht)], fill=(120, 120, 120), width=2)
    _render_heading(model, d, w, ht, h)
    return im


def _render_track(m: NavCheckModel, d, w: int, ht: int) -> None:
    v, tr, ed = m.view, m.track, m.edges
    n = m.n
    # swath of the pings: a thin line across the swath for every k-th ping
    if m.show_ping_lines:
        step = max(1, int(np.ceil(n / 700)))
        px, py = v.screen(ed["port_E"][::step], ed["port_N"][::step], w, ht)
        sx, sy = v.screen(ed["stbd_E"][::step], ed["stbd_N"][::step], w, ht)
        for a, b, c, e in zip(px, py, sx, sy):
            d.line([(float(a), float(b)), (float(c), float(e))], fill=(244, 214, 214), width=1)
    if not m.params.is_empty:  # where the swath edges were before the smoothing
        for key in ("port", "stbd"):
            bx, by = v.screen(m.edges_before[key + "_E"][::max(1, n // 1500)], m.edges_before[key + "_N"][::max(1, n // 1500)], w, ht)
            pts = list(zip(bx.tolist(), by.tolist()))
            if len(pts) >= 2:
                d.line(pts, fill=(255, 150, 0), width=1)
    if m.fix_E.size:  # raw position fixes
        fx, fy = v.screen(m.fix_E, m.fix_N, w, ht)
        for a, b in zip(fx[:: max(1, fx.size // 1500)], fy[:: max(1, fy.size // 1500)]):
            d.point((float(a), float(b)), fill=(150, 150, 150))
    sw = {"E": tr.E, "N": tr.N, "heading": tr.heading_deg}
    sw.update(ed)
    thin = max(1, n // 1500)
    sw = {k: np.asarray(a)[::thin] for k, a in sw.items()}
    V.draw_swath_marks(d, SimpleNamespace(swath=sw), v, w, ht)
    x, y = v.screen(tr.E, tr.N, w, ht)
    pts = list(zip(x[::thin].tolist(), y[::thin].tolist()))
    if len(pts) >= 2:
        d.line(pts, fill=(0, 0, 0), width=2)
        d.ellipse([pts[0][0] - 4, pts[0][1] - 4, pts[0][0] + 4, pts[0][1] + 4], fill=(40, 170, 60))
        d.ellipse([pts[-1][0] - 4, pts[-1][1] - 4, pts[-1][0] + 4, pts[-1][1] + 4], fill=(220, 40, 40))
    # folded pairs: an orange tick on both swath edges
    fi = np.flatnonzero(m.fold.folded) + 1
    if fi.size:
        fi = fi[:: max(1, fi.size // 400)]
        for key in ("port", "stbd"):
            ex, ey = v.screen(ed[key + "_E"][fi], ed[key + "_N"][fi], w, ht)
            for a, b in zip(ex, ey):
                d.ellipse([float(a) - 2, float(b) - 2, float(a) + 2, float(b) + 2], fill=(255, 140, 0))
    if m.sel is not None:
        i = m.sel
        (a, b), (c, e) = ((float(u[0]), float(u[1])) for u in (v.screen(ed["port_E"][i], ed["port_N"][i], w, ht), v.screen(ed["stbd_E"][i], ed["stbd_N"][i], w, ht)))
        d.line([(a, b), (c, e)], fill=(220, 0, 220), width=2)
        fx_, fy_ = (float(u) for u in v.screen(tr.E[i], tr.N[i], w, ht))
        ang = np.radians(tr.heading_deg[i])
        d.line([(fx_, fy_), (fx_ + 30 * np.sin(ang), fy_ - 30 * np.cos(ang))], fill=(220, 0, 220), width=3)
    d.text((8, 6), f"{m.ln.name}   swath +/-{m.gmax:.0f} m   smoothing: {m.params.describe()}", fill=(0, 0, 0))
    d.text((8, 20), "red = port edge, green = starboard edge, triangles point along the heading; orange dots = folded pings"
             + ("; orange line = swath edge before the smoothing" if not m.params.is_empty else ""), fill=(90, 90, 90))
    d.text((8, ht - 16), m.describe_selected(), fill=(0, 0, 0))
    # scale bar
    bar = V._nice_length(80 * v.scale)
    L = bar / v.scale
    d.line([(w - 20 - L, ht - 14), (w - 20, ht - 14)], fill=(0, 0, 0), width=3)
    d.text((w - 20 - L, ht - 30), f"{bar:g} m", fill=(0, 0, 0))


def _render_heading(m: NavCheckModel, d, w: int, y0: int, h: int) -> None:
    top, bot = y0 + 12, h - 30
    x0, x1 = _HEAD_LEFT, w - 10
    n = m.n
    series = [("heading", m.track.heading_deg), ("course", m.course)]
    if m.raw_heading is not None:
        series.append(("raw", m.raw_heading))
    centre = m.stats["mean"] if np.isfinite(m.stats["mean"]) else 0.0

    def rel(a):
        return navqc.wrap180(np.asarray(a, float) - centre)

    allv = np.concatenate([rel(a)[np.isfinite(a)] for _, a in series])
    lo, hi = (float(np.percentile(allv, 0.5)), float(np.percentile(allv, 99.5))) if allv.size else (-1.0, 1.0)
    pad = max(1.0, 0.1 * (hi - lo))
    lo, hi = lo - pad, hi + pad
    lo, hi = min(lo, -2.0), max(hi, 2.0)

    def X(i):
        return x0 + (np.asarray(i, float) / max(n - 1, 1)) * (x1 - x0)

    def Y(v):
        return bot - (np.asarray(v, float) - lo) / (hi - lo) * (bot - top)

    d.rectangle([x0, top, x1, bot], outline=(150, 150, 150))
    gs = _nice_step(hi - lo, 6)
    for g in np.arange(np.ceil(lo / gs) * gs, hi + 1e-9, gs):
        yy = float(Y(g))
        d.line([(x0, yy), (x1, yy)], fill=(225, 225, 225))
        d.text((4, yy - 6), f"{(centre + g) % 360:.1f}", fill=(60, 60, 60))
    xs = _nice_step(n, 8)
    for g in np.arange(0, n, xs):
        xx = float(X(g))
        d.line([(xx, top), (xx, bot)], fill=(225, 225, 225))
        d.text((xx + 2, bot + 3), f"{int(g)}", fill=(60, 60, 60))
    d.text((x0 + 4, bot + 15), f"Record Number   ({n} records)", fill=(0, 0, 0))
    idx = np.arange(n)
    thin = max(1, n // 2500)
    colors = {"raw": (60, 60, 60), "course": (40, 160, 70), "heading": (200, 0, 0)}
    for name, a in series:
        yv = Y(np.clip(rel(a), lo, hi))
        ok = np.isfinite(a)
        if name == "raw":
            for i in idx[ok][::thin]:
                d.point((float(X(i)), float(yv[i])), fill=colors[name])
        else:
            pts = [(float(X(i)), float(yv[i])) for i in idx[ok][::thin]]
            if len(pts) >= 2:
                d.line(pts, fill=colors[name], width=2 if name == "heading" else 1)
    fi = np.flatnonzero(m.fold.folded) + 1
    for i in fi[:: max(1, fi.size // 600)]:
        d.line([(float(X(i)), bot - 7), (float(X(i)), bot)], fill=(255, 140, 0), width=1)
    if m.sel is not None:
        xx = float(X(m.sel))
        d.line([(xx, top), (xx, bot)], fill=(220, 0, 220), width=1)
    ly = top + 2
    for name, label in (("raw", "header heading"), ("course", "course of the smoothed track"), ("heading", "heading used")):
        if name == "raw" and m.raw_heading is None:
            continue
        d.rectangle([x0 + 8, ly + 2, x0 + 18, ly + 8], fill=colors[name])
        d.text((x0 + 24, ly), label, fill=(0, 0, 0))
        ly += 13
    d.text((6, top - 11), "Heading degrees", fill=(0, 0, 0))


# --------------------------------------------------------------------------------------
# tkinter shell
# --------------------------------------------------------------------------------------
class NavCheckWindow:
    """Heading / track check of the selected line (Process > Heading and track check)."""

    def __init__(self, app, ln: "V.LineData"):
        tk, ttk = app.tk, app.ttk
        self.app = app
        self.model = NavCheckModel(ln)
        m = self.model
        self.alive = True
        self.top = top = tk.Toplevel(app.root)
        top.title(f"Heading and track check - {ln.name}")
        top.geometry("1250x820")
        top.protocol("WM_DELETE_WINDOW", self.close)
        side = ttk.Frame(top, padding=8)
        side.pack(side="left", fill="y")
        self.canvas = tk.Canvas(top, bg="white", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        p = m.params
        self.vars = {
            "heading_size": tk.StringVar(value=f"{p.heading_size:g}"), "heading_unit": tk.StringVar(value=p.heading_unit),
            "heading_trim_on": tk.BooleanVar(value=p.heading_trim > 0), "heading_trim": tk.StringVar(value=f"{p.heading_trim:g}"),
            "track_size": tk.StringVar(value=f"{p.track_size:g}"), "track_unit": tk.StringVar(value=p.track_unit),
            "track_trim_on": tk.BooleanVar(value=p.track_trim > 0), "track_trim": tk.StringVar(value=f"{p.track_trim:g}"),
        }
        self.range = tk.StringVar(value=f"{m.range_m:g}")
        self.rings = tk.BooleanVar(value=True)
        self.msg = tk.StringVar(value="")
        r = 0
        for name, title in (("heading", "Heading filter"), ("track", "Track filter")):
            box = ttk.LabelFrame(side, text=title, padding=6)
            box.grid(row=r, column=0, sticky="ew", pady=4)
            ttk.Label(box, text="Filter size").grid(row=0, column=0, sticky="w")
            ttk.Entry(box, textvariable=self.vars[name + "_size"], width=8).grid(row=0, column=1, padx=4)
            u = ttk.Frame(box)
            u.grid(row=1, column=0, columnspan=3, sticky="w")
            ttk.Radiobutton(u, text="Records", value="records", variable=self.vars[name + "_unit"]).pack(side="left")
            ttk.Radiobutton(u, text="Seconds", value="seconds", variable=self.vars[name + "_unit"]).pack(side="left", padx=6)
            b = ttk.Frame(box)
            b.grid(row=2, column=0, columnspan=3, sticky="w", pady=2)
            ttk.Button(b, text="Less", width=6, command=lambda n=name: self.scale_size(n, 0.5)).pack(side="left")
            ttk.Button(b, text="More", width=6, command=lambda n=name: self.scale_size(n, 2.0)).pack(side="left", padx=4)
            t = ttk.Frame(box)
            t.grid(row=3, column=0, columnspan=3, sticky="w", pady=2)
            ttk.Checkbutton(t, text="Trimmed", variable=self.vars[name + "_trim_on"]).pack(side="left")
            ttk.Entry(t, textvariable=self.vars[name + "_trim"], width=5).pack(side="left", padx=4)
            ttk.Label(box, text="Trim factor 0..1: 0 = mean, 1 = median.\nCuts single wild values (outliers).", foreground="#555").grid(row=4, column=0, columnspan=3, sticky="w")
            r += 1
        rb = ttk.Frame(side)
        rb.grid(row=r, column=0, sticky="w", pady=4)
        ttk.Label(rb, text="Fold check at range (m)").pack(side="left")
        ttk.Entry(rb, textvariable=self.range, width=6).pack(side="left", padx=4)
        r += 1
        ttk.Checkbutton(side, text="Show a line for every ping", variable=self.rings, command=self.toggle_rings).grid(row=r, column=0, sticky="w")
        r += 1
        bb = ttk.Frame(side)
        bb.grid(row=r, column=0, sticky="ew", pady=6)
        ttk.Button(bb, text="Apply", command=self.apply).pack(side="left")
        ttk.Button(bb, text="No smoothing", command=self.reset).pack(side="left", padx=4)
        r += 1
        ttk.Button(side, text="Save and rebuild the mosaic", command=self.save).grid(row=r, column=0, sticky="ew", pady=2)
        r += 1
        ttk.Button(side, text="Zoom to line", command=self.zoom_all).grid(row=r, column=0, sticky="ew", pady=2)
        r += 1
        ttk.Label(side, textvariable=self.msg, foreground="#a33", wraplength=250, justify="left").grid(row=r, column=0, sticky="w")
        r += 1
        self.report = tk.Text(side, width=40, height=16, wrap="word", font=("TkFixedFont", 8))
        self.report.grid(row=r, column=0, sticky="nsew", pady=4)
        self._photo = None
        self._drag = None
        self._moved = False
        self._first = True
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Button-4>", lambda e: self._zoom(e, 1.25))
        self.canvas.bind("<Button-5>", lambda e: self._zoom(e, 0.8))
        self.refresh_report()

    # -- actions ----------------------------------------------------------------------------
    def _fields(self) -> dict:
        return {k: v.get() for k, v in self.vars.items()}

    def apply(self):
        try:
            params = NavCheckModel.parse_fields(self._fields())
            self.model.set_range(float(self.range.get()))
            self.model.set_params(params)
        except ValueError as e:
            self.msg.set(str(e))
            return
        self.msg.set("")
        self.refresh_report()
        self.redraw()

    def reset(self):
        for n in ("heading", "track"):
            self.vars[n + "_size"].set("0")
            self.vars[n + "_trim_on"].set(False)
        self.apply()

    def scale_size(self, name: str, factor: float):
        try:
            cur = float(self.vars[name + "_size"].get() or 0)
        except ValueError:
            cur = 0.0
        new = max(1.0, round(cur * factor)) if cur > 0 else (11.0 if factor > 1 else 0.0)
        self.vars[name + "_size"].set(f"{new:g}")
        self.apply()

    def toggle_rings(self):
        self.model.show_ping_lines = bool(self.rings.get())
        self.redraw()

    def save(self):
        self.apply()
        if self.msg.get():
            return
        try:
            note = self.model.save()
            ln = self.model.rebuilt_line()
        except (ValueError, OSError) as e:
            self.msg.set(str(e))
            return
        self.model.ln = ln
        self.app.line_updated(ln, f"{ln.name}: heading/track check - {note}. The mosaic was rebuilt from the cached pings with the "
                                  f"smoothed track and heading (pitch shift and manual edits on top); {self.model.change_text()}.")
        self.msg.set("")

    def refresh_report(self):
        self.report.configure(state="normal")
        self.report.delete("1.0", "end")
        self.report.insert("1.0", self.model.report_text())
        self.report.configure(state="disabled")

    # -- drawing and mouse ------------------------------------------------------------------
    def zoom_all(self):
        w, h = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        self.model.fit(w, h)
        self.redraw()

    def redraw(self):
        from PIL import ImageTk

        w, h = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        if self._first:
            self.model.fit(w, h)
            self._first = False
        self._photo = ImageTk.PhotoImage(render(self.model, w, h))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self._photo, anchor="nw")

    def _press(self, e):
        self._drag = (e.x, e.y)
        self._moved = False

    def _motion(self, e):
        if self._drag is None:
            return
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if e.y < h * TRACK_FRACTION:
            dx, dy = e.x - self._drag[0], e.y - self._drag[1]
            if abs(dx) + abs(dy) > 0:
                self._moved = True
                self.model.view.pan(dx, dy)
                self._drag = (e.x, e.y)
                self.redraw()

    def _release(self, e):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self._drag is not None and not self._moved:
            i = self.model.pick_track(e.x, e.y, w, h)
            if i is None:
                i = self.model.pick_heading(e.x, e.y, w, h)
            if i is not None:
                self.model.select(i)
                self.redraw()
        self._drag = None

    def _zoom(self, e, factor: float):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if e.y < h * TRACK_FRACTION:
            self.model.view.zoom_at(e.x, e.y, factor, w, int(h * TRACK_FRACTION))
            self.redraw()

    def _wheel(self, e):
        self._zoom(e, 1.25 if e.delta > 0 else 0.8)

    def close(self):
        self.alive = False
        self.top.destroy()
