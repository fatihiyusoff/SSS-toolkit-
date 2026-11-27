"""Tk side of the mosaic export: the output section (colours, bit depth, background, transparency, crop, destination folder)
shared by the single-line and the merge dialogs, and the rectangle to draw on the map. The argument logic is plain Python
(:meth:`OutputForm.argv`) and tested without a display; the picture itself is made by :mod:`sidescan.exporter`."""
from __future__ import annotations

import math
import os
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from . import exporter as EX
from . import palettes as PAL

BOX_TAG = "exportbox"
BOX_COLOR = "#00e0ff"


def _float(text: str, label: str) -> float:
    try:
        return float(str(text).strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"{label} must be a number (got '{text}')") from None


def native_pixel(ln) -> Optional[float]:
    """The pixel size the data of a processed line can carry: the spacing of its pings along the track (the across-track
    sampling is finer). A pixel much smaller than this holds interpolated values, not more detail. None when it cannot be told."""
    try:
        E, N = np.asarray(ln.track_E, float), np.asarray(ln.track_N, float)
        n = int(ln.n_pings)
        length = float(np.hypot(np.diff(E), np.diff(N)).sum())
        if n < 2 or not np.isfinite(length) or length <= 0:
            return None
        return round(math.ceil(length / (n - 1) * 100) / 100, 2)
    except (AttributeError, TypeError, ValueError):
        return None


def pixel_hint(pixel: float, native: Optional[float]) -> str:
    """One line about the chosen pixel size against what the data holds ('' when there is nothing to say)."""
    if not native or pixel >= 0.8 * native:
        return ""
    return (f"The pings are {native:g} m apart along the track: a pixel of {pixel:g} m is smoothed between pings and shows no "
            f"more detail than {native:g} m (the file gets {(native / pixel) ** 2:.0f} x larger).")


class OutputForm:
    """The widgets of the output section and the values they hold."""

    def __init__(self, ctrl: "ExportController", default_folder: str, default_name: str):
        a = ctrl.app
        tk = a.tk
        self.ctrl = ctrl
        self.colours = tk.StringVar(value="view")
        self.palette = tk.StringVar(value=a.mc.scale.palette if a.mc.scale is not None else "Grey")
        self.clip_lo, self.clip_hi = tk.StringVar(value="1"), tk.StringVar(value="99")
        self.gamma = tk.StringVar(value="1.0")
        self.invert = tk.BooleanVar(value=False)
        self.depth = tk.StringVar(value=EX.DEPTH_LABELS["24"])
        self.background = tk.StringVar(value=a.palettes.background())
        self.transparent = tk.BooleanVar(value=False)
        self.crop_on = tk.BooleanVar(value=ctrl.box is not None)
        b = ctrl.box or (0.0, 0.0, 0.0, 0.0)
        self.box = [tk.StringVar(value=f"{v:.1f}" if ctrl.box else "") for v in (b[0], b[1], b[2], b[3])]  # west, south, east, north
        self.folder = tk.StringVar(value=ctrl.folder or default_folder)
        self.name = tk.StringVar(value=default_name)
        self._swatch = None
        self._transparent_cb = None

    # -- widgets ------------------------------------------------------------------------------
    def build(self, parent, row: int) -> int:
        a = self.ctrl.app
        tk, ttk = a.tk, a.ttk
        f = ttk.LabelFrame(parent, text="Output picture", padding=8)
        f.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        f.columnconfigure(1, weight=1)
        r = 0
        ttk.Label(f, text="Colours").grid(row=r, column=0, sticky="w")
        cf = ttk.Frame(f)
        cf.grid(row=r, column=1, sticky="w")
        ttk.Radiobutton(cf, text="Same as the map view (palette, colour range, gamma)", value="view", variable=self.colours).pack(anchor="w")
        ttk.Radiobutton(cf, text="Own settings:", value="own", variable=self.colours).pack(anchor="w")
        of = ttk.Frame(cf)
        of.pack(anchor="w", padx=(22, 0))
        ttk.Combobox(of, textvariable=self.palette, state="readonly", width=11, values=a.palettes.names()).pack(side="left")
        ttk.Label(of, text="  black / white %").pack(side="left")
        ttk.Entry(of, textvariable=self.clip_lo, width=5).pack(side="left")
        ttk.Entry(of, textvariable=self.clip_hi, width=5).pack(side="left", padx=(2, 0))
        ttk.Label(of, text="  gamma").pack(side="left")
        ttk.Entry(of, textvariable=self.gamma, width=5).pack(side="left")
        ttk.Checkbutton(of, text="invert", variable=self.invert).pack(side="left", padx=6)
        r += 1
        ttk.Label(f, text="Colour resolution").grid(row=r, column=0, sticky="w", pady=(6, 0))
        cb = ttk.Combobox(f, textvariable=self.depth, state="readonly", width=40, values=[EX.DEPTH_LABELS[k] for k in EX.DEPTHS])
        cb.grid(row=r, column=1, sticky="w", pady=(6, 0))
        cb.bind("<<ComboboxSelected>>", lambda e: self.sync())
        r += 1
        ttk.Label(f, text="Background").grid(row=r, column=0, sticky="w", pady=(6, 0))
        bf = ttk.Frame(f)
        bf.grid(row=r, column=1, sticky="w", pady=(6, 0))
        self._swatch = tk.Label(bf, width=6, bg=self.background.get(), relief="sunken")
        self._swatch.pack(side="left")
        ttk.Entry(bf, textvariable=self.background, width=9).pack(side="left", padx=4)
        ttk.Button(bf, text="Choose…", command=self.choose_colour).pack(side="left")
        ttk.Button(bf, text="Same as the map", command=lambda: self.set_background(a.palettes.background())).pack(side="left", padx=4)
        self._transparent_cb = ttk.Checkbutton(bf, text="Transparent", variable=self.transparent)
        self._transparent_cb.pack(side="left", padx=8)
        r += 1
        ttk.Checkbutton(f, text="Export only this area (UTM metres)", variable=self.crop_on).grid(row=r, column=0, columnspan=2, sticky="w", pady=(6, 0))
        r += 1
        cf2 = ttk.Frame(f)
        cf2.grid(row=r, column=0, columnspan=2, sticky="w", padx=(22, 0))
        for label, var in zip(("West", "South", "East", "North"), self.box):
            ttk.Label(cf2, text=label).pack(side="left", padx=(6, 1))
            ttk.Entry(cf2, textvariable=var, width=11).pack(side="left")
        r += 1
        cf3 = ttk.Frame(f)
        cf3.grid(row=r, column=0, columnspan=2, sticky="w", padx=(22, 0), pady=(2, 0))
        ttk.Button(cf3, text="Draw on the map", command=self.draw_on_map).pack(side="left")
        ttk.Button(cf3, text="Use the map view", command=self.use_map_view).pack(side="left", padx=4)
        ttk.Button(cf3, text="Clear", command=self.clear_box).pack(side="left")
        r += 1
        ttk.Label(f, text="Save in folder").grid(row=r, column=0, sticky="w", pady=(8, 0))
        ff = ttk.Frame(f)
        ff.grid(row=r, column=1, sticky="ew", pady=(8, 0))
        ttk.Entry(ff, textvariable=self.folder, width=46).pack(side="left", fill="x", expand=True)
        ttk.Button(ff, text="Browse…", command=self.browse).pack(side="left", padx=4)
        r += 1
        ttk.Label(f, text="File name").grid(row=r, column=0, sticky="w")
        nf = ttk.Frame(f)
        nf.grid(row=r, column=1, sticky="w")
        ttk.Entry(nf, textvariable=self.name, width=34).pack(side="left")
        ttk.Label(nf, text=".tif (+ .png)", foreground="#777").pack(side="left", padx=4)
        self.sync()
        return row + 1

    def sync(self) -> None:
        """24-bit pictures have no alpha channel: the transparent box is off and disabled for them."""
        depth = self.depth_key()
        if depth == "24":
            self.transparent.set(False)
        if self._transparent_cb is not None:
            try:
                self._transparent_cb.state(["disabled"] if depth == "24" else ["!disabled"])
            except Exception:  # noqa: BLE001  (stub toolkit)
                pass

    def depth_key(self) -> str:
        text = self.depth.get()
        for k, label in EX.DEPTH_LABELS.items():
            if text in (k, label):
                return k
        return "24"

    def set_background(self, hx: str) -> None:
        self.background.set(hx)
        if self._swatch is not None:
            try:
                self._swatch.configure(bg=hx)
            except Exception:  # noqa: BLE001
                pass

    def choose_colour(self) -> None:
        from tkinter import colorchooser

        rgb, hx = colorchooser.askcolor(color=self.background.get(), title="Background colour")
        if hx:
            self.set_background(hx)

    def browse(self) -> None:
        from tkinter import filedialog

        d = filedialog.askdirectory(title="Save the mosaic in folder", initialdir=self.folder.get() or None, mustexist=False)
        if d:
            self.folder.set(d)

    def draw_on_map(self) -> None:
        self.ctrl.begin_pick(self)

    def use_map_view(self) -> None:
        self.set_box(self.ctrl.view_box())

    def clear_box(self) -> None:
        self.crop_on.set(False)
        for v in self.box:
            v.set("")
        self.ctrl.box = None
        self.ctrl.place()

    def set_box(self, box: Optional[Tuple[float, float, float, float]]) -> None:
        if box is None:
            return
        for v, x in zip(self.box, box):
            v.set(f"{x:.1f}")
        self.crop_on.set(True)
        self.ctrl.box = tuple(float(x) for x in box)
        self.ctrl.place()

    # -- values -------------------------------------------------------------------------------
    def prefix(self) -> str:
        folder = self.folder.get().strip()
        name = self.name.get().strip()
        if not folder:
            raise ValueError("choose the folder to save in")
        if not name:
            raise ValueError("give the file name")
        if name.lower().endswith((".tif", ".tiff")):
            name = os.path.splitext(name)[0]
        if any(c in name for c in '/\\:*?"<>|'):
            raise ValueError("the file name cannot contain / \\ : * ? \" < > |")
        os.makedirs(folder, exist_ok=True)
        self.ctrl.folder = folder
        return os.path.join(folder, name)

    def argv(self, lines: Sequence, line=None) -> List[str]:
        """The ``mosaic`` / ``merge`` options for the chosen colours, depth, background, transparency and crop.

        ``lines`` are the processed lines the picture is made from (the map's 'auto' colour range is worked out from them)."""
        a = self.ctrl.app
        depth = self.depth_key()
        try:
            bg = EX.colour_hex(EX.parse_colour(self.background.get()))
        except EX.ExportError as e:
            raise ValueError(str(e)) from None
        if self.transparent.get() and depth == "24":
            raise ValueError("a 24-bit picture cannot be transparent: choose 32-bit")
        out = ["--depth", depth, "--background", bg]
        if self.transparent.get():
            out.append("--transparent")
        if self.colours.get() == "view":
            sc = a.mc.scale or PAL.ColorScale()
            lo, hi = PAL.shown_range(sc, list(lines), line)
            out += ["--palette", sc.palette, "--gamma", repr(float(sc.gamma)), "--range", repr(float(lo)), repr(float(hi))]
            if not sc.smooth:
                out.append("--banded")
            if sc.invert:
                out.append("--invert")
            if sc.linear:
                out.append("--linear")
        else:
            lo, hi = _float(self.clip_lo.get(), "Black percentile"), _float(self.clip_hi.get(), "White percentile")
            if not 0 <= lo < hi <= 100:
                raise ValueError("the black percentile must be below the white one (0 to 100)")
            out += ["--palette", self.palette.get() or "Grey", "--gamma", repr(_float(self.gamma.get(), "Gamma")), "--clip", repr(lo), repr(hi)]
            if self.invert.get():
                out.append("--invert")
        if self.crop_on.get():
            w, s, e, n = (_float(v.get(), lbl) for v, lbl in zip(self.box, ("West", "South", "East", "North")))
            if not (e > w and n > s):
                raise ValueError("the area needs East above West and North above South")
            out += ["--crop", repr(w), repr(s), repr(e), repr(n)]
            if a.zone_ref is not None:
                out += ["--zone", str(int(a.zone_ref))]
        return out


class ExportController:
    def __init__(self, app):
        self.app = app
        self.box: Optional[Tuple[float, float, float, float]] = None  # the crop area drawn on the map (UTM)
        self.folder: Optional[str] = None  # last destination folder of this session
        self._form: Optional[OutputForm] = None
        self._top = None
        self._p0: Optional[Tuple[float, float]] = None
        self._p1: Optional[Tuple[float, float]] = None

    def view_box(self) -> Tuple[float, float, float, float]:
        a = self.app
        w, h = a._size()
        x0, y0 = a.view.world(0, 0, w, h)
        x1, y1 = a.view.world(w, h, w, h)
        return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    # -- drawing the area on the map ----------------------------------------------------------
    @property
    def picking(self) -> bool:
        return self._form is not None

    def begin_pick(self, form: OutputForm, dialog=None) -> None:
        self._form = form
        self._p0 = self._p1 = None
        if self._top is not None:
            try:
                self._top.withdraw()
            except Exception:  # noqa: BLE001
                pass
        self.app._log("Export area: drag a rectangle on the map (Escape cancels).")

    def press(self, x: float, y: float) -> None:
        self._p0 = (x, y)
        self._p1 = (x, y)

    def drag(self, x: float, y: float) -> None:
        if self._p0 is None:
            return
        self._p1 = (x, y)
        a = self.app
        cv = a.canvas
        cv.delete(BOX_TAG + "_live")
        cv.create_rectangle(self._p0[0], self._p0[1], x, y, outline=BOX_COLOR, dash=(4, 3), width=2, tags=BOX_TAG + "_live")

    def release(self, x: float, y: float) -> None:
        form, self._form = self._form, None
        a = self.app
        a.canvas.delete(BOX_TAG + "_live")
        if form is not None and self._p0 is not None and abs(x - self._p0[0]) > 3 and abs(y - self._p0[1]) > 3:
            w, h = a._size()
            x0, y0 = a.view.world(self._p0[0], self._p0[1], w, h)
            x1, y1 = a.view.world(x, y, w, h)
            form.set_box((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
        self._p0 = None
        self._restore()

    def cancel(self) -> bool:
        if self._form is None:
            return False
        self._form = None
        self._p0 = None
        self.app.canvas.delete(BOX_TAG + "_live")
        self._restore()
        return True

    def _restore(self) -> None:
        if self._top is not None:
            try:
                self._top.deiconify()
            except Exception:  # noqa: BLE001
                pass

    def place(self) -> None:
        """Draw the chosen export area on the map."""
        a = self.app
        cv = a.canvas
        cv.delete(BOX_TAG)
        if self.box is None:
            return
        w, h = a._size()
        x0, y0 = (float(q) for q in a.view.screen(self.box[0], self.box[3], w, h))
        x1, y1 = (float(q) for q in a.view.screen(self.box[2], self.box[1], w, h))
        cv.create_rectangle(x0, y0, x1, y1, outline=BOX_COLOR, dash=(6, 3), width=2, tags=BOX_TAG)
        cv.create_text(x0 + 4, y0 + 4, text="export area", anchor="nw", fill=BOX_COLOR, font=("Segoe UI", 9, "bold"), tags=BOX_TAG)

    # -- dialogs --------------------------------------------------------------------------------
    def single_dialog(self) -> None:
        """Export the selected line as a GeoTIFF: pixel size plus the output section."""
        import math

        a = self.app
        path = a.selected
        if not path or a.busy_export:
            a._log("Select a line first." if not path else "An export is already running.")
            return
        ln = a.results.get(path)
        if ln is None:
            a._log("Process the file first (right-click it > Process…), then export its mosaic.")
            return
        st = a._settings()
        if st is None:
            return
        from . import viewer as V
        from .gui import export_argv

        w0, s0, e0, n0 = ln.bounds
        suggest = round(math.ceil(V.auto_pixel((e0 - w0) * (n0 - s0), 0.1) * 100) / 100, 2)
        tk, ttk = a.tk, a.ttk
        top = self._top = tk.Toplevel(a.root)
        top.title("Export mosaic - " + ln.name)
        top.transient(a.root)
        f = ttk.Frame(top, padding=12)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)
        native = native_pixel(ln)
        px = tk.StringVar(value=str(max(suggest, native) if native else suggest))  # start at what the data holds
        msg = tk.StringVar(value="")
        ttk.Label(f, text="Pixel size (m)").grid(row=0, column=0, sticky="w")
        ttk.Entry(f, textvariable=px, width=8).grid(row=0, column=1, sticky="w", padx=6)
        note = f"{suggest} is the smallest that fits in memory for this line"
        if native:
            note += f"; the data holds {native:g} m (ping spacing)"
        ttk.Label(f, text=note, foreground="#888").grid(row=0, column=2, sticky="w")
        if native and native >= suggest:
            ttk.Button(f, text="Use data resolution", command=lambda: px.set(str(native))).grid(row=0, column=3, padx=4)
        base = os.path.splitext(os.path.basename(path))[0] + (f".{ln.stream}" if ln.stream else "") + ".mosaic"
        form = OutputForm(self, a._out_dir(path), base)
        r = form.build(f, 1)
        ttk.Label(f, textvariable=msg, foreground="#a33", wraplength=520).grid(row=r, column=0, columnspan=3, sticky="w")

        warned = [None]

        def go():
            try:
                pixel = _float(px.get(), "Pixel size")
                if not 0.02 <= pixel <= 50:
                    raise ValueError("the pixel size must be between 0.02 and 50 m")
                hint = pixel_hint(pixel, native)
                if hint and warned[0] != pixel:  # said once; the same size again goes ahead
                    warned[0] = pixel
                    msg.set(hint + " Press Export again to go on.")
                    return
                prefix = form.prefix()
                extra = form.argv([ln], ln)
            except ValueError as e:
                msg.set(str(e))
                return
            argv, _ = export_argv("mosaic", path, a._out_dir(path), ln.stream, st, pixel)
            argv[argv.index("-o") + 1] = prefix
            top.destroy()
            self._top = None
            a._run_export(argv + extra, prefix + ".png", "export")

        bb = ttk.Frame(f)
        bb.grid(row=r + 1, column=0, columnspan=3, sticky="e", pady=(8, 0))
        ttk.Button(bb, text="Export", command=go).pack(side="left", padx=2)
        ttk.Button(bb, text="Cancel", command=lambda: (top.destroy(), setattr(self, "_top", None))).pack(side="left", padx=2)
