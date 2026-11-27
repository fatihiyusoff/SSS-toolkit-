"""The Properties panel on the right of the main window (tabs General, Gain, Acoustic file, Display) and the options window
that appears when files are imported.

All behaviour that can be tested without a display is in :class:`DisplayControl` and the ``*_rows`` functions; the classes
:class:`PropertiesPanel` and :func:`import_options_dialog` only lay out widgets and call them.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import contacts as CT
from . import palettes as PAL
from . import streamnames as SN
from . import viewer as V

TABS = ("General", "Gain", "Acoustic file", "Display", "Contact")


# ----------------------------------------------------------------------------------------
# what the tabs show
# ----------------------------------------------------------------------------------------
def acoustic_rows(raw: Optional["V.RawLine"], ln: Optional["V.LineData"] = None) -> List[Tuple[str, str]]:
    """Rows for the 'Acoustic file' tab: format, size, and one block per stream (frequency, pings, range, ping rate).
    ``ln`` marks the stream that was processed."""
    if raw is None:
        if ln is None:
            return [("File", "-")]
        return [("File", ln.name), ("Stream used", SN.display(ln.stream) + (f"  ({ln.freq_hz / 1000:.0f} kHz)" if ln.freq_hz else "")),
                ("Pings", f"{ln.n_pings}")]
    dur = raw.t_end - raw.t_start
    rows = [("File", raw.name), ("Format", raw.fmt.upper()), ("Size", f"{raw.size_mb:.0f} MB")]
    if dur > 0:
        rows.append(("Duration", f"{int(dur // 60)} min {int(dur % 60)} s"))
    used = ln.stream if ln is not None else None
    for name in sorted(raw.streams):
        s = raw.streams[name]
        f = f"{s['freq_hz'] / 1000:.0f} kHz" if s.get("freq_hz") else "frequency not recorded"
        rate = f", {s['pings'] / dur:.1f} pings/s" if dur > 0 and s["pings"] > 1 else ""
        rows.append((f"Stream {SN.display(name)}" + ("  (used)" if name == used else ""),
                     f"{f}, {s['pings']} pings, range {s['max_range_m']:.0f} m{rate}"))
    if raw.altitude_m is not None:
        rows.append(("Altitude (first pings)", f"{raw.altitude_m:.1f} m"))
    if raw.heading_deg is not None:
        rows.append(("Recorded compass", f"{raw.heading_deg:.0f} deg"))
    rows.append(("Position in headers", "yes" if raw.has_position else "no"))
    return rows


CONTACT_ROWS = ("name", "class", "class2", "dimensions", "length_m", "width_m", "height_m", "shadow_m", "scour_m", "channel", "ground_range_m",
                "altitude_m", "line", "ping", "time_utc", "lat_dms", "lon_dms", "lat", "lon", "easting", "northing", "utm_zone", "kp", "heading",
                "area", "block", "tags", "notes")


def contact_rows(c: Optional["CT.Contact"]) -> List[Tuple[str, str]]:
    """Rows for the 'Contact' tab: the details of one contact (empty fields left out)."""
    if c is None:
        return [("Contact", "none selected - click a contact on the map or on a waterfall")]
    rows = []
    for k in CONTACT_ROWS:
        title, fn = CT.FIELDS[k]
        v = str(fn(c)).replace("\n", " ").strip()
        if v:
            rows.append((title, v))
    return rows


def gain_rows(ln: Optional["V.LineData"]) -> List[Tuple[str, str]]:
    """What was applied to the selected line (from the line's info), for the top of the Gain tab."""
    if ln is None:
        return [("Line", "-")]
    i = ln.info
    rows = [("Line", ln.name)]
    for key, label in (("gain", "Gain"), ("gain_text", "Gain"), ("condition", "Conditioning")):
        if i.get(key):
            rows.append((label, str(i[key])))
            break
    return rows


# ----------------------------------------------------------------------------------------
# the Display tab: live colour scale
# ----------------------------------------------------------------------------------------
class DisplayControl:
    """Changes the colour scale of the map (and, through the application, of every waterfall window). Each call builds a new
    :class:`palettes.ColorScale` and hands it to ``apply(scale, save)``; sliders pass ``save=False`` while they move and the
    scale is stored once they are released."""

    def __init__(self, get_scale: Callable[[], PAL.ColorScale], apply: Callable[[PAL.ColorScale, bool], None],
                 lines: Callable[[], Sequence], selected: Callable[[], Optional[object]], store: PAL.PaletteStore):
        self._get, self._apply, self._lines, self._selected, self.store = get_scale, apply, lines, selected, store
        self._model: Optional[PAL.ScaleModel] = None
        self._model_key = None

    # -- state -------------------------------------------------------------------------
    @property
    def scale(self) -> PAL.ColorScale:
        return PAL.ColorScale(**self._get().to_dict())

    def model(self) -> PAL.ScaleModel:
        """Histogram and limits of the visible lines (rebuilt only when the set of lines changes)."""
        lines = list(self._lines())
        key = tuple(id(ln) for ln in lines)
        if self._model is None or key != self._model_key:
            self._model = PAL.ScaleModel(self.scale, self.store, lines)
            self._model_key = key
        return self._model

    def data_limits(self) -> Tuple[float, float]:
        m = self.model()
        return m.db_lo, m.db_hi

    def shown(self) -> Tuple[float, float]:
        """The dB range that is black..white now."""
        return PAL.shown_range(self.scale, list(self._lines()), self._selected())

    # -- changes -----------------------------------------------------------------------
    def _set(self, sc: PAL.ColorScale, save: bool) -> PAL.ColorScale:
        sc.validate()
        self._apply(sc, save)
        return sc

    def set_palette(self, name: str) -> PAL.ColorScale:
        if name not in self.store.names():
            raise ValueError(f"unknown palette {name}")
        sc = self.scale
        sc.palette = name
        return self._set(sc, True)

    def set_flags(self, *, smooth: Optional[bool] = None, invert: Optional[bool] = None) -> PAL.ColorScale:
        sc = self.scale
        if smooth is not None:
            sc.smooth = bool(smooth)
        if invert is not None:
            sc.invert = bool(invert)
        return self._set(sc, True)

    def set_mode(self, mode: str) -> PAL.ColorScale:
        if mode not in PAL.SCALE_MODES:
            raise ValueError(f"scale mode must be one of {', '.join(PAL.SCALE_MODES)}")
        sc = self.scale
        if mode == "manual" and sc.mode != "manual":  # start from what is shown now, so nothing jumps
            sc.vmin, sc.vmax = self.shown()
            if not sc.vmax > sc.vmin:
                sc.vmax = sc.vmin + 1.0
        sc.mode = mode
        return self._set(sc, True)

    def set_range(self, vmin: float, vmax: float, save: bool = True) -> PAL.ColorScale:
        """Black and white point in dB (switches to the manual range). A minimum above the maximum is pulled back so the
        slider that is being moved never fights the other one."""
        sc = self.scale
        vmin, vmax = float(vmin), float(vmax)
        if not vmax > vmin:
            raise ValueError("the maximum must be above the minimum")
        sc.mode, sc.vmin, sc.vmax = "manual", vmin, vmax
        return self._set(sc, save)

    def move_min(self, vmin: float, save: bool = False) -> PAL.ColorScale:
        lo, hi = self.shown()
        return self.set_range(min(float(vmin), hi - 0.1), hi, save)

    def move_max(self, vmax: float, save: bool = False) -> PAL.ColorScale:
        lo, hi = self.shown()
        return self.set_range(lo, max(float(vmax), lo + 0.1), save)

    def set_gamma(self, g: float, save: bool = False) -> PAL.ColorScale:
        sc = self.scale
        sc.gamma = min(max(float(g), 0.1), 10.0)
        return self._set(sc, save)

    def fit(self) -> PAL.ColorScale:
        """Manual range = 1 % .. 99 % of the visible data."""
        m = self.model()
        return self.set_range(m.p1, m.p99 if m.p99 > m.p1 else m.p1 + 1.0, True)

    def full(self) -> PAL.ColorScale:
        m = self.model()
        return self.set_range(m.db_lo, m.db_hi if m.db_hi > m.db_lo else m.db_lo + 1.0, True)

    def reset(self) -> PAL.ColorScale:
        sc = self.scale
        sc.mode, sc.gamma = "auto_line", 1.0
        return self._set(sc, True)


# ----------------------------------------------------------------------------------------
# widgets
# ----------------------------------------------------------------------------------------
class PropertiesPanel:
    """Notebook with the General, Gain, Acoustic file and Display tabs. ``refresh()`` follows the selected line."""

    GAIN_FIELDS = (
        ("Method", "gain_method", ("egn", "egn+agc", "tvg+egn", "agc", "tvg", "none"), "combo"),
        ("EGN window (pings)", "egn", None, "entry"),
        ("Local gain limit (dB)", "egn_limit", None, "entry"),
        ("EGN range smoothing (m)", "egn_range_smooth", None, "entry"),
        ("Near-nadir flattening (0-1)", "angle_flat", None, "entry"),
        ("Near-nadir window (pings)", "angle_window", None, "entry"),
        ("Ping equalisation (pings)", "ping_eq", None, "entry"),
        ("Destripe window (pings)", "destripe", None, "entry"),
        ("Maximum boost (dB)", "gain_max_db", None, "entry"),
    )

    def __init__(self, app, parent):
        tk, ttk = app.tk, app.ttk
        self.app = app
        self._busy = False
        self.frame = ttk.Frame(parent, padding=(2, 2, 6, 2))
        self.nb = ttk.Notebook(self.frame)
        self.nb.pack(fill="both", expand=True)
        self.display = DisplayControl(lambda: app.mc.scale or PAL.ColorScale(), app.apply_color_scale,
                                      lambda: app._done()[0], lambda: self._selected_line(), app.palettes)
        self._tab_general()
        self._tab_gain()
        self._tab_acoustic()
        self._tab_display()
        self._tab_contact()

    # -- helpers -------------------------------------------------------------------------
    def _selected_line(self):
        return self.app.results.get(self.app.selected) if self.app.selected else None

    def _tree(self, parent):
        ttk = self.app.ttk
        holder = ttk.Frame(parent)
        holder.pack(fill="both", expand=True)
        tree = ttk.Treeview(holder, columns=("value",), show="tree", selectmode="none")
        tree.column("#0", width=120, stretch=False)
        tree.column("value", width=190, stretch=True)
        tree.pack(side="left", fill="both", expand=True)
        return tree

    @staticmethod
    def _fill(tree, keys: List[str], rows: List[Tuple[str, str]]) -> List[str]:
        new = [f"p{i}" for i in range(len(rows))]
        if new != keys:
            tree.delete(*tree.get_children())
            for k, (label, val) in zip(new, rows):
                tree.insert("", "end", iid=k, text=label, values=(val,))
        else:
            for k, (label, val) in zip(new, rows):
                tree.item(k, text=label, values=(val,))
        return new

    # -- General -----------------------------------------------------------------------
    def _tab_general(self):
        ttk = self.app.ttk
        f = ttk.Frame(self.nb, padding=4)
        self.nb.add(f, text="General")
        self.ptree = self._tree(f)
        self.prop_keys: List[str] = []
        ttk.Button(f, text="Open waterfall", command=self.app.open_waterfall).pack(fill="x", pady=(6, 1))
        ttk.Button(f, text="Navigation QC plot", command=self.app.nav_qc_selected).pack(fill="x", pady=1)
        ttk.Button(f, text="Export GeoTIFF + nav…", command=self.app.export_selected).pack(fill="x", pady=1)

    # -- Contact -----------------------------------------------------------------------
    def _tab_contact(self):
        ttk = self.app.ttk
        f = ttk.Frame(self.nb, padding=4)
        self.contact_tab = f
        self.nb.add(f, text="Contact")
        self.ctree = self._tree(f)
        self.contact_keys: List[str] = []
        self.contact_keys = self._fill(self.ctree, self.contact_keys, contact_rows(None))
        ttk.Button(f, text="Edit contact…", command=lambda: self.app.contacts_ui.edit_selected()).pack(fill="x", pady=(6, 1))
        ttk.Button(f, text="Go to contact on the map", command=lambda: self.app.contacts_ui.goto_selected()).pack(fill="x", pady=1)

    def show_contact(self, c) -> None:
        """The details of the selected contact (or the hint when none is) in the Contact tab, which is brought to the front."""
        self.contact_keys = self._fill(self.ctree, self.contact_keys, contact_rows(c))
        if c is not None:
            try:
                self.nb.select(self.contact_tab)
            except Exception:  # noqa: BLE001  (a stub notebook)
                pass

    # -- Gain ----------------------------------------------------------------------------
    def _tab_gain(self):
        tk, ttk = self.app.tk, self.app.ttk
        f = ttk.Frame(self.nb, padding=6)
        f.columnconfigure(1, weight=1)
        self.nb.add(f, text="Gain")
        r = 0
        for label, key, values, kind in self.GAIN_FIELDS:
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=2)
            if kind == "combo":
                w = ttk.Combobox(f, textvariable=self.app.v[key], state="readonly", values=list(values), width=10)
            else:
                w = ttk.Entry(f, textvariable=self.app.v[key], width=8)
                w.bind("<Return>", lambda e: self.apply_gain())
            w.grid(row=r, column=1, sticky="e", pady=2)
            r += 1
        ttk.Checkbutton(f, text="EGN robust (rocks do not darken their surroundings)", variable=self.app.egn_robust).grid(
            row=r, column=0, columnspan=2, sticky="w", pady=2)
        r += 1
        ttk.Button(f, text="Apply to selected line", command=self.apply_gain).grid(row=r, column=0, columnspan=2, sticky="ew", pady=(8, 1))
        ttk.Button(f, text="Apply to all ticked lines", command=self.apply_gain_all).grid(row=r + 1, column=0, columnspan=2, sticky="ew", pady=1)
        ttk.Label(f, text="Gain is part of the processing: a change rebuilds the mosaic of the line (a few seconds to a minute; "
                          "lines processed before with the same values open from the cache).",
                  foreground="#777", wraplength=270, justify="left").grid(row=r + 2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.gain_info = ttk.Label(f, text="", foreground="#555", wraplength=270, justify="left")
        self.gain_info.grid(row=r + 3, column=0, columnspan=2, sticky="w", pady=(6, 0))

    def apply_gain(self):
        sel = self.app.selected
        if not sel:
            self.app._log("Select a line first (click it in the map or the explorer).")
            return
        self.app.process_paths([sel])

    def apply_gain_all(self):
        self.app.process_paths(self.app._ticked())

    # -- Acoustic file -----------------------------------------------------------------
    def _tab_acoustic(self):
        ttk = self.app.ttk
        f = ttk.Frame(self.nb, padding=4)
        self.nb.add(f, text="Acoustic file")
        self.atree = self._tree(f)
        self.acoustic_keys: List[str] = []

    # -- Display -------------------------------------------------------------------------
    def _tab_display(self):
        tk, ttk = self.app.tk, self.app.ttk
        f = ttk.Frame(self.nb, padding=6)
        f.columnconfigure(1, weight=1)
        self.nb.add(f, text="Display")
        sc = self.display.scale
        self.d_palette = tk.StringVar(value=sc.palette)
        self.d_smooth = tk.BooleanVar(value=sc.smooth)
        self.d_invert = tk.BooleanVar(value=sc.invert)
        self.d_mode = tk.StringVar(value=sc.mode)
        self.d_min = tk.DoubleVar(value=sc.vmin)
        self.d_max = tk.DoubleVar(value=sc.vmax)
        self.d_gamma = tk.DoubleVar(value=sc.gamma)
        self.d_min_txt = tk.StringVar(value="")
        self.d_max_txt = tk.StringVar(value="")
        self.d_gamma_txt = tk.StringVar(value="")
        r = 0
        ttk.Label(f, text="Palette").grid(row=r, column=0, sticky="w")
        self.d_box = ttk.Combobox(f, textvariable=self.d_palette, state="readonly", values=self.app.palettes.names(), width=14)
        self.d_box.grid(row=r, column=1, sticky="e")
        self.d_box.bind("<<ComboboxSelected>>", lambda e: self._guard(lambda: self.display.set_palette(self.d_palette.get())))
        r += 1
        opt = ttk.Frame(f)
        opt.grid(row=r, column=0, columnspan=2, sticky="w", pady=(2, 0))
        ttk.Checkbutton(opt, text="Smooth", variable=self.d_smooth,
                        command=lambda: self._guard(lambda: self.display.set_flags(smooth=self.d_smooth.get()))).pack(side="left")
        ttk.Checkbutton(opt, text="Invert", variable=self.d_invert,
                        command=lambda: self._guard(lambda: self.display.set_flags(invert=self.d_invert.get()))).pack(side="left", padx=8)
        r += 1
        ttk.Separator(f).grid(row=r, column=0, columnspan=2, sticky="ew", pady=6)
        r += 1
        ttk.Label(f, text="Colour range").grid(row=r, column=0, columnspan=2, sticky="w")
        r += 1
        for mode in PAL.SCALE_MODES:
            ttk.Radiobutton(f, text=PAL.SCALE_LABELS[mode], value=mode, variable=self.d_mode,
                            command=lambda: self._guard(lambda: self.display.set_mode(self.d_mode.get()))).grid(
                row=r, column=0, columnspan=2, sticky="w")
            r += 1
        for text, var, txt, mover in (("Black (dB)", self.d_min, self.d_min_txt, self.display.move_min),
                                      ("White (dB)", self.d_max, self.d_max_txt, self.display.move_max)):
            ttk.Label(f, text=text).grid(row=r, column=0, sticky="w", pady=(6, 0))
            ttk.Label(f, textvariable=txt, width=7, anchor="e").grid(row=r, column=1, sticky="e", pady=(6, 0))
            s = ttk.Scale(f, from_=-100.0, to=100.0, variable=var, orient="horizontal",
                          command=lambda v, mv=mover, var=var: self._moved(mv, var))
            s.grid(row=r + 1, column=0, columnspan=2, sticky="ew")
            s.bind("<ButtonRelease-1>", lambda e: self._saved())
            if text.startswith("Black"):
                self.d_min_scale = s
            else:
                self.d_max_scale = s
            r += 2
        ttk.Label(f, text="Gamma").grid(row=r, column=0, sticky="w", pady=(6, 0))
        ttk.Label(f, textvariable=self.d_gamma_txt, width=7, anchor="e").grid(row=r, column=1, sticky="e", pady=(6, 0))
        g = ttk.Scale(f, from_=0.3, to=3.0, variable=self.d_gamma, orient="horizontal",
                      command=lambda v: self._moved(self.display.set_gamma, self.d_gamma))
        g.grid(row=r + 1, column=0, columnspan=2, sticky="ew")
        g.bind("<ButtonRelease-1>", lambda e: self._saved())
        r += 2
        bt = ttk.Frame(f)
        bt.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(bt, text="Fit 1-99 %", command=lambda: self._guard(self.display.fit)).pack(side="left", expand=True, fill="x")
        ttk.Button(bt, text="Full", command=lambda: self._guard(self.display.full)).pack(side="left", expand=True, fill="x", padx=2)
        ttk.Button(bt, text="Reset", command=lambda: self._guard(self.display.reset)).pack(side="left", expand=True, fill="x")
        r += 1
        self.d_preview = ttk.Label(f)
        self.d_preview.grid(row=r, column=0, columnspan=2, pady=(8, 0))
        self._preview_img = None
        r += 1
        ttk.Label(f, text="The map and every waterfall window use this scale; moving black/white in a waterfall changes it here too.",
                  foreground="#777", wraplength=270, justify="left").grid(row=r, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.refresh_display()

    def _guard(self, fn):
        if self._busy:
            return
        try:
            fn()
        except ValueError as e:
            self.app._log(f"Colour scale: {e}")
        self.refresh_display()

    def _moved(self, mover, var):
        if self._busy:
            return
        try:
            mover(float(var.get()))
        except ValueError:
            return
        self.refresh_display(sliders=False)

    def _saved(self):
        sc = self.app.mc.scale
        if sc is not None:
            self.app.palettes.save_scale(sc)

    def refresh_display(self, sliders: bool = True):
        """Show the colour scale in force (called by the application whenever it changes, whoever changed it)."""
        sc = self.app.mc.scale or PAL.ColorScale()
        self._busy = True
        try:
            self.d_palette.set(sc.palette)
            self.d_smooth.set(sc.smooth)
            self.d_invert.set(sc.invert)
            self.d_mode.set(sc.mode)
            lo, hi = self.display.shown()
            dlo, dhi = self.display.data_limits()
            self.d_min_txt.set(f"{lo:.1f}")
            self.d_max_txt.set(f"{hi:.1f}")
            self.d_gamma_txt.set(f"{sc.gamma:.2f}")
            if sliders:
                pad = max(3.0, 0.1 * (dhi - dlo))
                for s in (self.d_min_scale, self.d_max_scale):
                    s.configure(from_=dlo - pad, to=dhi + pad)
                self.d_min.set(lo)
                self.d_max.set(hi)
                self.d_gamma.set(sc.gamma)
            m = self.display.model()
            if m.counts is not None:
                from PIL import ImageTk

                self._preview_img = ImageTk.PhotoImage(PAL.render_preview(sc, self.app.palettes.lut(sc), lo, hi, m.counts, m.edges, (270, 150)))
                self.d_preview.configure(image=self._preview_img)
        finally:
            self._busy = False

    # -- whole panel ---------------------------------------------------------------------
    def refresh(self):
        app = self.app
        ln = app.results.get(app.selected) if app.selected else None
        raw = app.raws.get(app.selected) if app.selected else None
        if ln:
            rows = V.line_properties(ln)
        elif raw:
            rows = V.raw_properties(raw, "raw - not processed" if app.state.get(app.selected) not in ("queued", "processing")
                                    else app.status_text.get(app.selected, ""))
        else:
            rows = [("File", os.path.basename(app.selected) if app.selected else "-"),
                    ("Status", app.status_text.get(app.selected, "not processed") if app.selected else "-")]
        self.prop_keys = self._fill(self.ptree, self.prop_keys, rows)
        self.acoustic_keys = self._fill(self.atree, self.acoustic_keys, acoustic_rows(raw, ln))
        info = "; ".join(v for _, v in gain_rows(ln)[1:])
        self.gain_info.configure(text=info)
        self.refresh_display()


# ----------------------------------------------------------------------------------------
# the window that appears when files are imported
# ----------------------------------------------------------------------------------------
def import_summary(paths: Sequence[str]) -> str:
    """One line for the top of the import window."""
    names = [os.path.basename(p) for p in paths]
    if len(names) <= 3:
        return ", ".join(names)
    return f"{names[0]}, {names[1]} … and {len(names) - 2} more ({len(names)} files)"


def import_options_dialog(app, paths: Sequence[str], go: Callable[[Sequence[str]], None]) -> None:
    """Options for the files being imported: channel (frequency), heading source, position source and whether to process
    them straight away. They are the same settings as in Settings…; OK imports the files and calls ``go(paths)``."""
    tk, ttk = app.tk, app.ttk
    top = tk.Toplevel(app.root)
    top.title("Import side scan files")
    top.transient(app.root)
    top.resizable(False, False)
    body = ttk.Frame(top, padding=12)
    body.pack(fill="both", expand=True)
    body.columnconfigure(1, weight=1)
    ttk.Label(body, text=import_summary(paths), wraplength=420, justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
    from .gui import FREQ_CHOICES

    rows = (
        ("Channel (frequency)", app.freq, list(FREQ_CHOICES), "which frequency becomes the side scan channel when a file has several"),
        ("Heading source", app.v["heading_source"], list(V.HEADING_SOURCE_LABELS), "towfish compass is not trusted on some tows: pick track course"),
        ("Position source", app.v["position_source"], list(V.POSITION_SOURCE_LABELS),
         "ping header position, the GGA/RMC sentences inside a JSF file, or an external navigation log (USBL / vessel file)"),
    )
    r = 1
    for label, var, values, note in rows:
        ttk.Label(body, text=label).grid(row=r, column=0, sticky="w", pady=3)
        ttk.Combobox(body, textvariable=var, state="readonly", values=values, width=20).grid(row=r, column=1, sticky="w", padx=8, pady=3)
        ttk.Label(body, text=note, foreground="#777", wraplength=420, justify="left").grid(row=r + 1, column=0, columnspan=2, sticky="w")
        r += 2
    nf = ttk.Frame(body)
    nf.grid(row=r, column=0, columnspan=2, sticky="ew", pady=(2, 0))
    ttk.Label(nf, text="Navigation file").pack(side="left")
    ttk.Entry(nf, textvariable=app.v["nav_file"], width=36).pack(side="left", padx=8)
    ttk.Button(nf, text="Browse…", command=app._browse_nav_file).pack(side="left")
    r += 1
    ttk.Checkbutton(body, text="Process the files after import", variable=app.auto_process).grid(row=r, column=0, columnspan=2, sticky="w", pady=(8, 0))
    ttk.Checkbutton(body, text="Show this window when importing", variable=app.import_ask).grid(row=r + 1, column=0, columnspan=2, sticky="w")
    ttk.Label(body, text="More options (navigation filter, gain, bottom track): Settings…", foreground="#777").grid(
        row=r + 2, column=0, columnspan=2, sticky="w", pady=(6, 0))
    bb = ttk.Frame(top)
    bb.pack(fill="x", padx=12, pady=(0, 10))

    def ok():
        top.destroy()
        go(list(paths))

    ttk.Button(bb, text="Import", command=ok).pack(side="right", padx=4)
    ttk.Button(bb, text="Cancel", command=top.destroy).pack(side="right")
    top.bind("<Return>", lambda e: ok())
    top.bind("<Escape>", lambda e: top.destroy())
    top.grab_set()
