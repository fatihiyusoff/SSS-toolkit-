"""Desktop window: load a folder of JSF/XTF lines, see their mosaics, open a line's waterfall.

Start it with ``python -m sidescan gui`` (or double-click ``run_gui.bat`` on Windows). It needs
only tkinter, which ships with the standard Python installer.

* Load a folder or files: every line is processed in the background (nav filter included) and
  its quick-look mosaic appears in the main view as soon as it is ready.
* Click a mosaic (or a list row) to select that line; double-click it (or the row) to open its
  waterfall in a separate window.
* "Export full-res" runs the command-line mosaic (GeoTIFF, filtered nav CSV, nav QC plot) for the
  selected line, so results are identical to ``python -m sidescan mosaic``.

All picture making and processing lives in :mod:`sidescan.viewer`; this file is only the
window around it.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

from . import annotate as AN
from . import cache as CA
from . import bottom as BT
from . import crosslink as XL
from . import editor as ED
from . import measure as MS
from . import palettes as PAL
from . import streamnames as SN
from . import panel as PN
from . import contactsgui as CG
from . import trimgui as TG
from . import filemanagergui as FMG
from . import exportgui as EG
from . import project as PJ
from . import viewer as V

EXTS = (".jsf", ".xtf")
LAYER = "layer:sss"  # the top "Sidescan File" layer of the data tree
LAYER_TEXT = "Sidescan File"

# ----------------------------------------------------------------------------------------
# logic without any tkinter (unit-tested headless)
# ----------------------------------------------------------------------------------------


def list_sonar_files(folder: str, max_depth: int = 2) -> List[str]:
    """JSF/XTF files under ``folder`` (to ``max_depth`` sub-folder levels), as relative paths."""
    out: List[str] = []
    base = os.path.abspath(folder)
    for root, dirs, files in os.walk(base):
        depth = os.path.relpath(root, base).count(os.sep) + (0 if root == base else 1)
        if depth >= max_depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            if f.lower().endswith(EXTS):
                out.append(os.path.relpath(os.path.join(root, f), base))
    return sorted(out, key=str.lower)


def scan_streams(path: str) -> Tuple[str, Counter]:
    """Return ``(format, {stream: pings})`` for a file (reads the whole file once)."""
    from . import detect_format
    from .processing import available_streams
    from .trim import read_pings

    fmt = detect_format(path)
    counts = available_streams(read_pings(path))
    return fmt, Counter({k: v // 2 for k, v in counts.items()})  # channel-pings -> pings


def _num(s: Dict[str, str], key: str, label: str, default: Optional[float] = None, allow_blank: bool = False) -> Optional[str]:
    raw = str(s.get(key, "")).strip()
    if raw == "":
        if allow_blank:
            return None
        if default is None:
            raise ValueError(f"{label} is empty")
        return repr(float(default))
    try:
        return repr(float(raw))
    except ValueError:
        raise ValueError(f"{label} must be a number (got '{raw}')") from None


def _stream_name(s: Dict[str, str]) -> str:
    raw = str(s.get("stream", "")).strip()
    return raw.split()[0] if raw else ""


def _nav_args(s: Dict[str, str]) -> List[str]:
    method = s.get("method", "kalman")
    if method not in ("kalman", "window"):
        raise ValueError("navigation method must be kalman or window")
    a = ["--nav-method", method]
    if method == "window":
        a += ["--nav-window", _num(s, "window", "Window (s)", 120)]
    else:
        sig = _num(s, "sigma", "USBL sigma", allow_blank=True)
        if sig is not None:
            a += ["--usbl-sigma", sig]
        a += ["--nav-accel", _num(s, "accel", "Nav stiffness", 0.01)]
    a += ["--offset-fwd", _num(s, "fwd", "Offset forward", 0)]
    a += ["--offset-stbd", _num(s, "stbd", "Offset starboard", 0)]
    a += ["--latency", _num(s, "latency", "Latency", 0)]
    if s.get("heading_source"):  # the heading and position choices of the settings go to the command line too
        a += ["--heading", str(s["heading_source"]), "--heading-mode", str(s.get("heading_mode", "filtered")),
              "--heading-offset", str(s.get("heading_offset", "0")), "--position", str(s.get("position_source", "header"))]
        if s.get("position_source") == "file":
            a += ["--nav-file", str(s.get("nav_file", "")), "--nav-offset", str(s.get("nav_offset", "0")),
                  "--nav-columns", str(s.get("nav_columns", "")), "--nav-crs", str(s.get("nav_crs", "latlon"))]
        if s.get("heading_smooth"):
            a += ["--heading-smooth", str(s["heading_smooth"])]
    a += ["--layback", _num(s, "layback", "Layback", 0)]
    pitch = str(s.get("pitch", "off") or "off").strip().lower()
    a += ["--pitch", pitch if pitch in ("auto", "on", "off") else "off"]
    return a


def build_argv(cmd: str, path: str, out_dir: str, s: Dict[str, object]) -> Tuple[List[str], Optional[str]]:
    """Command-line arguments for ``cmd`` and the PNG to preview afterwards (or ``None``)."""
    s = {k: ("1" if v is True else "" if v is False else v) for k, v in s.items()}
    if cmd == "info":
        return ["info", path], None
    base = os.path.splitext(os.path.basename(path))[0]
    stream = _stream_name(s)
    tag = f".{stream}" if stream else ""
    st = ["--stream", stream] if stream else []
    if cmd == "waterfall":
        png = os.path.join(out_dir, base + tag + ".waterfall.png")
        return ["waterfall", path, "-o", png, "--ground", "--ping-eq", "31", "--egn", "1500"] + st, png
    if cmd == "navfilter":
        prefix = os.path.join(out_dir, base + tag + ".navfilter")
        return ["navfilter", path, "-o", prefix] + st + _nav_args(s), prefix + ".navqc.png"
    if cmd == "mosaic":
        prefix = os.path.join(out_dir, base + tag + ".mosaic")
        argv = ["mosaic", path, "-o", prefix, "--png", "--pixel", _num(s, "pixel", "Pixel size", 0.1)] + st + _nav_args(s)
        if str(s.get("destripe", "")).strip() != "":
            argv += ["--destripe", str(int(float(_num(s, "destripe", "Destripe window", 61))))]
        if s.get("nav_csv"):
            argv.append("--nav-csv")
        if s.get("nav_qc"):
            argv.append("--nav-qc")
        if s.get("float"):
            argv.append("--float")
        return argv, prefix + ".png"
    raise ValueError(f"unknown command {cmd}")


def run_cli(argv: List[str], write: Callable[[str], None]) -> int:
    """Run the command-line program in-process, sending its output to ``write``."""
    from .cli import main

    class _W(io.TextIOBase):
        def write(self, text):  # noqa: D401
            write(text)
            return len(text)

    w = _W()
    try:
        with contextlib.redirect_stdout(w), contextlib.redirect_stderr(w):
            return int(main(argv))
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else 2
    except Exception:  # noqa: BLE001 - show any failure in the log window
        write(traceback.format_exc())
        return 1


def open_path(p: str) -> None:
    """Open a file or folder with the operating system's default program."""
    if sys.platform.startswith("win"):
        os.startfile(p)  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p])




def export_argv(cmd: str, path: str, out_dir: str, stream: str, st: "V.Settings", pixel: float = 0.1) -> Tuple[List[str], Optional[str]]:
    """Arguments for the full-resolution ``mosaic`` / ``navfilter`` command using the window's settings."""
    d = {
        "stream": stream, "pixel": repr(float(pixel)), "method": st.nav_method, "window": repr(st.nav_window),
        "sigma": "" if not st.usbl_sigma else repr(st.usbl_sigma), "accel": repr(st.nav_accel),
        "fwd": repr(st.offset_fwd), "stbd": repr(st.offset_stbd), "latency": repr(st.latency),
        "layback": repr(st.layback), "heading_source": st.heading_source, "heading_mode": st.heading_mode,
        "heading_offset": repr(st.heading_offset) if not isinstance(st.heading_offset, str) else st.heading_offset,
        "heading_smooth": repr(st.heading_smooth) if st.heading_smooth else "", "position_source": st.position_source, "nav_file": st.nav_file, "nav_offset": repr(st.nav_offset), "nav_columns": st.nav_columns, "nav_crs": st.nav_crs, "pitch": st.pitch, "nav_csv": True, "nav_qc": True, "float": False, "destripe": str(st.destripe),
    }
    argv, png = build_argv(cmd, path, out_dir, d)
    if cmd in ("mosaic", "waterfall"):
        argv = argv + gain_argv(st)
    return argv, png


def merge_argv(paths: List[str], prefix: str, stream: str, st: "V.Settings", o: Dict[str, object], zone: Optional[int] = None) -> Tuple[List[str], Optional[str]]:
    """Arguments for the ``merge`` command: nav, bottom and gain settings of the window plus the merge options ``o``
    (pixel, gain_match, sharpness, nadir, clip_lo, clip_hi, gamma, palette, float)."""
    def f(key, label, default):
        try:
            return repr(float(o.get(key, default)))
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a number") from None

    d = {"method": st.nav_method, "window": repr(st.nav_window), "sigma": "" if not st.usbl_sigma else repr(st.usbl_sigma),
         "accel": repr(st.nav_accel), "fwd": repr(st.offset_fwd), "stbd": repr(st.offset_stbd), "latency": repr(st.latency),
         "layback": repr(st.layback), "heading_source": st.heading_source, "heading_mode": st.heading_mode,
         "heading_offset": repr(st.heading_offset) if not isinstance(st.heading_offset, str) else st.heading_offset,
         "heading_smooth": repr(st.heading_smooth) if st.heading_smooth else "", "position_source": st.position_source, "nav_file": st.nav_file, "nav_offset": repr(st.nav_offset), "nav_columns": st.nav_columns, "nav_crs": st.nav_crs, "pitch": st.pitch}
    argv = ["merge"] + list(paths) + ["-o", prefix, "--png", "--pixel", f("pixel", "Pixel size", 0.5), "--destripe", str(int(st.destripe))]
    if stream:
        argv += ["--stream", stream]
    if zone is not None:
        argv += ["--zone", str(int(zone))]
    argv += _nav_args(d) + gain_argv(st)
    if not o.get("gain_match", True):
        argv.append("--no-gain-match")
    argv += ["--sharpness", f("sharpness", "Seam sharpness", 3.0), "--nadir-fade", f("nadir", "Nadir fade", 10.0)]
    if o.get("style_args") is not None:  # colours, depth, background, transparency, crop from the export dialog
        argv += [str(x) for x in o["style_args"]]
    else:
        argv += ["--clip", f("clip_lo", "Black percentile", 1.0), f("clip_hi", "White percentile", 99.0), "--gamma", f("gamma", "Gamma", 1.0)]
        if o.get("palette") and o.get("palette") != "Grey":
            argv += ["--palette", str(o["palette"])]
    if o.get("float"):
        argv.append("--float")
    return argv, prefix + ".png"


def _pair(ttk, parent, a, b):
    fr = ttk.Frame(parent)
    ttk.Entry(fr, textvariable=a, width=6).pack(side="left")
    ttk.Label(fr, text=" / ").pack(side="left")
    ttk.Entry(fr, textvariable=b, width=6).pack(side="left")
    return fr


def gain_argv(st: "V.Settings") -> List[str]:
    """Command-line options that reproduce the window's bottom tracking, gain and stripe settings."""
    a = ["--gain-method", st.gain_method, "--egn", str(int(st.egn)), "--egn-limit-db", repr(st.egn_limit_db), "--angle-flat", repr(st.angle_flat), "--angle-window", str(int(st.angle_window)), "--agc-strength", repr(st.agc_strength), "--egn-range-smooth", repr(st.egn_range_smooth_m),
         "--gain-max-db", repr(st.gain_max_db), "--agc-window", repr(st.agc_window_m), "--tvg-spreading", repr(st.tvg_spreading),
         "--tvg-absorption", str(st.tvg_absorption), "--bottom", st.bottom_method, "--bottom-offset", repr(st.bottom_offset_m),
         "--bottom-min-range", repr(st.bottom_min_range_m), "--bottom-threshold", repr(st.bottom_min_step_db),
         "--bottom-onset", repr(st.bottom_onset), "--bottom-smooth", str(int(st.bottom_smooth_pings)), "--ping-eq", str(int(st.ping_eq))]
    if st.bottom_fixed_m:
        a += ["--bottom-fixed", repr(float(st.bottom_fixed_m))]
    if st.egn_robust:
        a.append("--egn-robust")
    a += ["--bottom-track", "auto" if st.use_saved_bottom else "none"]
    return a


FREQ_CHOICES = {"High frequency": "high", "Low frequency": "low", "Most pings": "most"}

# ----------------------------------------------------------------------------------------
# the window
# ----------------------------------------------------------------------------------------


class ImageWindow:
    """A small pop-up that shows one picture, scaled to fit."""

    def __init__(self, app: "App", path: str, title: str):
        tk = app.tk
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        self.top = tk.Toplevel(app.root)
        self.top.title(title)
        self.top.geometry("1000x720")
        self.im = Image.open(path)
        self.im.load()
        self.label = tk.Label(self.top, bg="#202020")
        self.label.pack(fill="both", expand=True)
        self._photo = None
        self._job = None
        self.top.bind("<Configure>", self._later)
        self.top.after(50, self._fit)

    def _later(self, _e=None):
        if self._job is not None:
            self.top.after_cancel(self._job)
        self._job = self.top.after(150, self._fit)

    def _fit(self):
        from PIL import Image, ImageTk

        self._job = None
        w, h = max(50, self.top.winfo_width() - 4), max(50, self.top.winfo_height() - 4)
        sc = min(w / self.im.width, h / self.im.height)
        shown = self.im.resize((max(1, int(self.im.width * sc)), max(1, int(self.im.height * sc))), Image.LANCZOS if sc < 1 else Image.NEAREST)
        self._photo = ImageTk.PhotoImage(shown)
        self.label.configure(image=self._photo)


XHAIR_COLOR = "#ff2bd6"  # the linked cursor (the point under the mouse in the other window)
PICK_COLOR = "#ffb000"  # the point picked on the map, marked in the waterfall that opened on it


def _draw_cross(canvas, items: list, x: Optional[float], y: Optional[float], arm: int = 12,
                extent: Optional[Tuple[float, float]] = None, color: str = XHAIR_COLOR) -> list:
    """Show (or move) a cross at canvas position ``(x, y)``; ``x is None`` hides it. ``extent = (width, height)`` makes the
    arms run across the whole canvas. ``color`` is used when the items are created. Returns the canvas item ids."""
    if not items:
        items = [canvas.create_line(0, 0, 0, 0, fill=color, width=2, state="hidden") for _ in range(2)]
        items.append(canvas.create_oval(0, 0, 0, 0, outline=color, width=2, state="hidden"))
    if x is None or y is None:
        for i in items:
            canvas.itemconfig(i, state="hidden")
        return items
    if extent is not None:
        canvas.coords(items[0], 0, y, extent[0], y)
        canvas.coords(items[1], x, 0, x, extent[1])
    else:
        canvas.coords(items[0], x - arm, y, x + arm, y)
        canvas.coords(items[1], x, y - arm, x, y + arm)
    canvas.coords(items[2], x - 4, y - 4, x + 4, y + 4)
    for i in items:
        canvas.itemconfig(i, state="normal")
        canvas.tag_raise(i)
    return items


RULER_COLOR = "#00e5ff"


def _draw_ruler(canvas, items: list, pts: list, labels: list, rubber: Optional[Tuple[float, float]] = None) -> list:
    """Draw the measure tool on a canvas: the polyline through ``pts`` (canvas x, y), a dot on each point, a text at the
    middle of each leg (``labels``; one per leg including the rubber-band leg to ``rubber``). The previous ``items`` are
    removed first; returns the new canvas item ids."""
    for i in items:
        canvas.delete(i)
    out: list = []
    line = list(pts) + ([rubber] if rubber is not None and pts else [])
    for (x0, y0), (x1, y1) in zip(line[:-1], line[1:]):
        out.append(canvas.create_line(x0, y0, x1, y1, fill=RULER_COLOR, width=2, dash=(6, 3)))
    for x, y in pts:
        out.append(canvas.create_oval(x - 4, y - 4, x + 4, y + 4, outline=RULER_COLOR, fill="#000000", width=2))
    for ((x0, y0), (x1, y1)), text in zip(zip(line[:-1], line[1:]), labels):
        mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0 - 10
        out.append(canvas.create_text(mx + 1, my + 1, text=text, fill="#000000", font=("Segoe UI", 10, "bold")))
        out.append(canvas.create_text(mx, my, text=text, fill=RULER_COLOR, font=("Segoe UI", 10, "bold")))
    for i in out:
        canvas.tag_raise(i)
    return out


class WaterfallWindow:
    """Pop-up waterfall: scroll, zoom, contrast, ping/range readout."""

    raw_mode = False  # True: slant range straight from the pings (the bottom track window)

    def __init__(self, app: "App", path: str, st: "V.Settings", stream: Optional[str] = None):
        tk, ttk = app.tk, app.ttk
        self.app, self.path, self.st = app, path, st
        self.stream = stream
        self.wd: Optional[V.WaterfallData] = None
        self.view = V.WaterfallView()
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.gen = 0
        self.alive = True
        self._syncing = False
        self._photo = None
        self._job = None
        self._drag = None
        self._link: Optional[Tuple[float, float]] = None  # (row, range) of the point under the mouse in another window
        self._link_items: list = []
        self._focus: Optional[Tuple[float, float]] = None  # (E, N) picked on the map: the view goes there when the data is loaded
        self._pin: Optional[Tuple[float, float]] = None  # (row, range) of that point, marked until the next click
        self._pin_items: list = []
        self.measure_on = tk.BooleanVar(value=False)
        self.contact_on = tk.BooleanVar(value=False)  # a click adds a contact
        self.ruler = MS.Ruler("waterfall")
        self._ruler_pos: List[Tuple[float, float]] = []  # (row, signed range) of each ruler point
        self._ruler_items: list = []
        self._meter: Optional[Tuple[int, "MS.WaterfallMeter"]] = None
        self._pressed: Optional[Tuple[int, int]] = None
        self._press_moved = False
        self._href_line = None  # processed line whose heading the readout shows, and that heading (V.line_heading)
        self._href = None
        self.top = tk.Toplevel(app.root)
        self.top.title(self.title_prefix() + os.path.basename(path))
        self.top.geometry("1250x860" if self.raw_mode else "1150x820")
        self.top.protocol("WM_DELETE_WINDOW", self.close)

        self._build_extra(self.top)
        bar = ttk.Frame(self.top, padding=(6, 4))
        bar.pack(fill="x")
        self.ground = tk.BooleanVar(value=False)  # False = slant range as recorded; True = slant range correction
        self.egn = tk.BooleanVar(value=True)
        if not self.raw_mode:
            ttk.Checkbutton(bar, text="Slant range correct", variable=self.ground, command=self.reload).pack(side="left")
            ttk.Checkbutton(bar, text="Gain normalise", variable=self.egn, command=self.reload).pack(side="left", padx=(8, 0))
            ttk.Checkbutton(bar, text="Measure", variable=self.measure_on, command=self.measure_toggled).pack(side="left", padx=(8, 0))
            ttk.Checkbutton(bar, text="Contact", variable=self.contact_on, command=self._contact_toggled).pack(side="left", padx=(8, 0))
        ttk.Label(bar, text="  Stream").pack(side="left")
        self.stream_var = tk.StringVar(value="")
        self.stream_box = ttk.Combobox(bar, textvariable=self.stream_var, state="readonly", width=8, values=[])
        self.stream_box.pack(side="left")
        self.stream_box.bind("<<ComboboxSelected>>", lambda e: self._stream_changed())
        self.black = tk.DoubleVar(value=0.0)
        self.white = tk.DoubleVar(value=255.0)
        self.stretch = tk.DoubleVar(value=1.0)
        for text, var, lo, hi in (("  Black", self.black, 0, 200), ("White", self.white, 55, 255), ("Stretch", self.stretch, 0.25, 8)):
            ttk.Label(bar, text=text).pack(side="left", padx=(8, 2))
            ttk.Scale(bar, from_=lo, to=hi, variable=var, length=90, command=lambda v, n=text: self._adjust(n.strip())).pack(side="left")
        ttk.Label(bar, text="  Palette").pack(side="left")
        cur = app.mc.scale.palette if app.mc.scale else "Grey"
        self.palette = tk.StringVar(value=cur)
        pbox = ttk.Combobox(bar, textvariable=self.palette, state="readonly", width=10, values=app.palettes.names())
        pbox.pack(side="left")
        pbox.bind("<<ComboboxSelected>>", lambda e: self._palette_chosen())
        ttk.Button(bar, text="Fit", width=4, command=self.fit).pack(side="left", padx=(10, 2))
        ttk.Button(bar, text="Save view…", command=self.save_view).pack(side="left", padx=2)

        # second row: range lines and annotation (adjustable, quick access to the options of the Annotation dialog)
        bar2 = ttk.Frame(self.top, padding=(6, 0, 6, 4))
        bar2.pack(fill="x")
        a = app.annot
        self.v_range = tk.BooleanVar(value=a.range_lines)
        self.v_ann = tk.BooleanVar(value=a.enabled)
        self.v_rint = tk.StringVar(value=f"{a.scale_interval:g}")
        self.v_aint = tk.StringVar(value=self._interval_text(a))
        ttk.Checkbutton(bar2, text="Range lines every", variable=self.v_range, command=self._quick_annot).pack(side="left")
        rbox = ttk.Combobox(bar2, textvariable=self.v_rint, width=6, values=["5", "10", "20", "25", "50", "100", "200"])
        rbox.pack(side="left", padx=(3, 2))
        rbox.bind("<<ComboboxSelected>>", lambda e: self._quick_annot())
        rbox.bind("<Return>", lambda e: self._quick_annot())
        self.unit_lbl = ttk.Label(bar2, text=a.units)
        self.unit_lbl.pack(side="left")
        ttk.Checkbutton(bar2, text="   Annotate every", variable=self.v_ann, command=self._quick_annot).pack(side="left")
        abox = ttk.Combobox(bar2, textvariable=self.v_aint, width=6, values=["100", "250", "500", "1000"])
        abox.pack(side="left", padx=(3, 2))
        abox.bind("<<ComboboxSelected>>", lambda e: self._quick_annot())
        abox.bind("<Return>", lambda e: self._quick_annot())
        self.aunit_lbl = ttk.Label(bar2, text=self._interval_unit(a))
        self.aunit_lbl.pack(side="left")
        ttk.Button(bar2, text="Annotation…", command=lambda: app.annotation_dialog(self.top)).pack(side="left", padx=(12, 2))

        body = ttk.Frame(self.top)
        body.pack(fill="both", expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(body, bg=app.palettes.background(), highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vbar = ttk.Scrollbar(body, orient="vertical", command=self._yview)
        self.vbar.grid(row=0, column=1, sticky="ns")
        self.hbar = ttk.Scrollbar(body, orient="horizontal", command=self._xview)
        self.hbar.grid(row=1, column=0, sticky="ew")
        self.img_item = self.canvas.create_image(0, 0, anchor="nw")
        self.msg = self.canvas.create_text(20, 20, anchor="nw", fill="#cccccc", text="Loading…", font=("Segoe UI", 12))
        self.status = tk.StringVar(value="")
        ttk.Label(self.top, textvariable=self.status, anchor="w", padding=(6, 2)).pack(fill="x")

        c = self.canvas
        c.bind("<Configure>", lambda e: self._later())
        c.bind("<Enter>", lambda e: c.focus_set())
        c.bind("<Motion>", self._motion)
        c.bind("<Leave>", lambda e: self.app.waterfall_cursor_leave(self))
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._drag_move)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Button-3>", self._right)
        c.bind("<MouseWheel>", self._wheel)
        c.bind("<Button-4>", lambda e: self._wheel(e, 120))
        c.bind("<Button-5>", lambda e: self._wheel(e, -120))
        self.top.bind("<Prior>", lambda e: self._scroll_rows(-0.9))
        self.top.bind("<Next>", lambda e: self._scroll_rows(0.9))
        self.top.bind("<Home>", lambda e: self.fit())
        self.top.bind("<Escape>", lambda e: self.measure_clear())
        self.reload()
        self.top.after(100, self._poll)

    # ---- loading ----
    def reload(self):
        self.gen += 1
        gen = self.gen
        self.canvas.itemconfig(self.msg, text="Loading…", state="normal")
        ground, egn, stream = self.ground.get(), self.egn.get(), self.stream or None

        def work():
            try:
                wd = V.load_waterfall(self.path, self.st, ground=ground, egn=egn, stream=stream, raw=self.raw_mode)
                self.q.put((gen, "ready", wd))
            except Exception as e:  # noqa: BLE001
                self.q.put((gen, "error", f"{type(e).__name__}: {e}"))

        threading.Thread(target=work, daemon=True).start()

    def _stream_changed(self):
        self.stream = SN.resolve(self.stream_var.get(), self.wd.streams if self.wd is not None else None) or None
        self.reload()

    def _poll(self):
        if not self.alive:
            return
        try:
            while True:
                gen, kind, payload = self.q.get_nowait()
                if gen != self.gen:
                    continue
                if kind == "error":
                    self.canvas.itemconfig(self.msg, text="Could not load: " + payload, state="normal")
                else:
                    keep = self.wd is not None and self.wd.n_bins == payload.n_bins and self.wd.n_pings == payload.n_pings
                    self.wd = payload
                    self.stream = payload.stream
                    self.stream_box.configure(values=[SN.display(s) for s in payload.streams])
                    self.stream_var.set(SN.display(payload.stream))
                    self.canvas.itemconfig(self.msg, state="hidden")
                    self.sync_scale(redraw=False)
                    self._data_ready(payload)
                    if not keep:
                        self.fit()
                    self.status.set(f"{payload.n_pings} pings x {payload.n_bins} bins, {payload.range_type} range"
                                    + (" (not corrected; the blank centre is the water column)" if payload.range_type == "slant" and not self.raw_mode else "")
                                    + f", stream {SN.display(payload.stream)}")
                    self.redraw()
                    if self._focus is not None:
                        self._apply_focus()
        except queue.Empty:
            pass
        self.top.after(100, self._poll)

    # ---- view control ----
    def _size(self):
        return max(120, self.canvas.winfo_width()), max(80, self.canvas.winfo_height())

    def fit(self):
        if self.wd is None:
            return
        w, h = self._size()
        self.view = V.WaterfallView.default(self.wd, w, h, float(self.stretch.get()))
        self.redraw()

    def _adjust(self, what: str):
        if what == "Stretch" and self.wd is not None:
            w, h = self._size()
            self.view.set_stretch(self.wd, float(self.stretch.get()))
            self.view.clamp(self.wd, w, h)
        elif what in ("Black", "White") and not self._syncing:
            self._push_range()
        self.redraw()

    # ---- the colour scale is shared with the main view ----
    def _gamma(self) -> float:
        sc = self.app.mc.scale
        return 1.0 / max(sc.gamma, 1e-3) if sc is not None else 1.0

    def sync_scale(self, redraw: bool = True) -> None:
        """Take black / white (and gamma) from the main view's colour scale: the manual dB range, or this waterfall's own 1-99 %
        range for 'auto - each line', or the common range of the visible lines for 'auto - all'."""
        sc = self.app.mc.scale
        if self.raw_mode or self.wd is None or sc is None:
            return
        line = self.app.results.get(self.path)
        if sc.mode == "auto_line":
            b, w = 0.0, 255.0
        else:
            lo, hi = PAL.shown_range(sc, self.app._done()[0], line)
            b, w = PAL.waterfall_black_white(lo, hi, self.wd.db_lo, self.wd.db_hi)
        self._syncing = True
        try:
            self.black.set(b)
            self.white.set(w)
        finally:
            self._syncing = False
        if redraw and self.alive:
            self.redraw()

    def _push_range(self) -> None:
        """Black / white moved here: make that the main view's manual dB range (the map and the other waterfalls follow)."""
        if self.raw_mode or self.wd is None:
            return
        b, w = float(self.black.get()), float(self.white.get())
        if w - b < 1.0:
            return
        lo = PAL.wf_level_to_db(b, self.wd.db_lo, self.wd.db_hi)
        hi = PAL.wf_level_to_db(w, self.wd.db_lo, self.wd.db_hi)
        self.app.waterfall_range_changed(self, lo, hi)

    def _palette_chosen(self) -> None:
        if self.raw_mode:
            self.redraw()
            return
        self.app.set_palette_name(self.palette.get())

    def _later(self):
        if self._job is not None:
            self.top.after_cancel(self._job)
        self._job = self.top.after(60, self.redraw)

    def redraw(self):
        self._job = None
        if self.wd is None:
            return
        from PIL import ImageTk

        w, h = self._size()
        self.view.smooth = bool(self.app.smooth_zoom.get())
        im = V.render_waterfall(self.wd, self.view, w, h, black=float(self.black.get()), white=float(self.white.get()),
                                gamma=1.0 if self.raw_mode else self._gamma(), lut=self.lut(),
                                bg=V.hex_to_rgb(self.app.palettes.background()), overlay=self._overlay(), annot=self.app.annot)
        self._photo = ImageTk.PhotoImage(im)
        self.canvas.itemconfig(self.img_item, image=self._photo)
        n, nb = self.wd.n_pings, self.wd.n_bins
        vis_r, vis_c = (h - V.MARGIN_TOP) * self.view.ppr, (w - V.MARGIN_LEFT) * self.view.bpp
        self.vbar.set(self.view.row0 / n, min(1.0, (self.view.row0 + vis_r) / n))
        self.hbar.set(self.view.col0 / nb, min(1.0, (self.view.col0 + vis_c) / nb))
        self._place_link()
        self._place_pin()
        self._place_ruler()
        self.app.contacts_ui.place_on(self)

    # hooks for the bottom track window
    def title_prefix(self) -> str:
        return "Waterfall - "

    def _build_extra(self, top) -> None:
        pass

    def _data_ready(self, wd) -> None:
        pass

    def _overlay(self):
        """The bottom track as a line on the slant-range view (the bottom track window draws its own, editable one)."""
        if self.wd is not None and self.app.annot.draw_bottom:
            return V.bottom_overlay_from_data(self.wd, self.app.palettes.get_pref("bottom_color"))
        return None

    @staticmethod
    def _interval_text(a: "AN.AnnotationOptions") -> str:
        return {"pings": str(a.interval_pings), "time": f"{a.interval_s:g}", "distance": f"{a.interval_dist:g}"}[a.mode]

    @staticmethod
    def _interval_unit(a: "AN.AnnotationOptions") -> str:
        return {"pings": "pings", "time": "s", "distance": a.units}[a.mode]

    def sync_annotation(self) -> None:
        """Take the options from the app (they changed in the dialog or another window) and redraw."""
        a = self.app.annot
        self.v_range.set(a.range_lines)
        self.v_ann.set(a.enabled)
        self.v_rint.set(f"{a.scale_interval:g}")
        self.v_aint.set(self._interval_text(a))
        self.unit_lbl.configure(text=a.units)
        self.aunit_lbl.configure(text=self._interval_unit(a))
        if self.alive:
            self.redraw()

    def _quick_annot(self) -> None:
        """The check boxes and interval boxes of the toolbar change the shared options."""
        from dataclasses import replace

        a = self.app.annot
        try:
            kw = {"range_lines": bool(self.v_range.get()), "enabled": bool(self.v_ann.get()), "scale_interval": float(self.v_rint.get())}
            ai = float(self.v_aint.get())
            if a.mode == "pings":
                kw["interval_pings"] = int(ai)
            elif a.mode == "time":
                kw["interval_s"] = ai
            else:
                kw["interval_dist"] = ai
            self.app.set_annotation(replace(a, **kw).validate())
        except ValueError as e:
            self.status.set(f"Check the interval: {e}")

    def _release(self, e) -> None:
        pressed, self._pressed = self._pressed, None
        if pressed is None or self._press_moved:
            return
        if self._pin is not None:  # the mark of the map pick has done its job
            self._pin = None
            self._place_pin()
        if self.contact_on.get():
            pos = self._data_at(e.x, e.y)
            if pos is not None:
                self.app.contacts_ui.pick(self, *pos)
        elif self.measure_on.get():
            self.measure_click(e.x, e.y)
        else:  # a click (not a drag): a contact under it is selected; the map cross jumps to this point
            hit = self.app.contacts_ui.contact_at(self, e.x, e.y)
            if hit is not None:
                self.app.contacts_ui.select(hit.number)
                self.status.set(f"{hit.name} ({hit.cls}) selected: {hit.lat:.6f}, {hit.lon:.6f}")
            pos = self._data_at(e.x, e.y)
            if pos is not None:
                self.app.waterfall_pick(self, *pos)

    def _right(self, e) -> None:
        if self.measure_on.get():
            self.measure_undo()

    # ---- measure tool ----
    def _contact_toggled(self) -> None:
        if self.contact_on.get():
            self.measure_on.set(False)
            self.measure_clear()
            self.status.set("Contact: click the object. A form asks for class, size and notes; the picture and position are stored with the line.")

    def measure_toggled(self) -> None:
        if self.measure_on.get():
            self.contact_on.set(False)
        if not self.measure_on.get():
            self.measure_clear()
        else:
            self.status.set(self.ruler.text())

    def measure_clear(self) -> None:
        self.ruler.clear()
        self._ruler_pos.clear()
        self._place_ruler()
        if self.measure_on.get():
            self.status.set(self.ruler.text())

    def measure_undo(self) -> None:
        if self.ruler.undo():
            self._ruler_pos.pop()
        self._place_ruler()
        self.status.set(self.ruler.text())

    def _data_at(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        """``(row, signed range)`` under a canvas point (fractional), or None outside the data."""
        wd = self.wd
        if wd is None or x < V.MARGIN_LEFT or y < V.MARGIN_TOP:
            return None
        row = self.view.row0 + (y - V.MARGIN_TOP) * self.view.ppr
        col = self.view.col0 + (x - V.MARGIN_LEFT) * self.view.bpp
        if not (0 <= row <= wd.n_pings - 1 and 0 <= col <= wd.n_bins - 1):
            return None
        return float(row), float(wd.range_m[0]) + float(col) * float(wd.bin_m)

    def _get_meter(self) -> Optional["MS.WaterfallMeter"]:
        if self.wd is None:
            return None
        if self._meter is None or self._meter[0] != id(self.wd):
            self._meter = (id(self.wd), MS.WaterfallMeter(self.wd, self.app.link_geometry(self.path, self.wd)))
        return self._meter[1]

    def measure_click(self, x: float, y: float) -> None:
        pos, meter = self._data_at(x, y), self._get_meter()
        if pos is None or meter is None:
            return
        self.ruler.add(meter.point(*pos))
        self._ruler_pos.append(pos)
        self._place_ruler()
        self.status.set(self.ruler.text())

    def _screen_of(self, row: float, rng: float) -> Tuple[float, float]:
        x = V.MARGIN_LEFT + (((rng - float(self.wd.range_m[0])) / self.wd.bin_m) - self.view.col0) / self.view.bpp
        y = V.MARGIN_TOP + (row + 0.5 - self.view.row0) / self.view.ppr
        return x, y

    def _place_ruler(self, hover: Optional[Tuple[float, float]] = None) -> None:
        """Draw the ruler (and the rubber-band leg to the mouse at canvas position ``hover``)."""
        if self.wd is None or not self._ruler_pos:
            self._ruler_items = _draw_ruler(self.canvas, self._ruler_items, [], [])
            return
        pts = [self._screen_of(r, g) for r, g in self._ruler_pos]
        prev = None
        if hover is not None:
            d = self._data_at(*hover)
            meter = self._get_meter()
            prev = meter.point(*d) if d is not None and meter is not None else None
        labels = [self.ruler.label(i, prev) for i in range(len(self.ruler.legs(prev)))]
        self._ruler_items = _draw_ruler(self.canvas, self._ruler_items, pts, labels, hover if prev is not None else None)
        if prev is not None:
            self.status.set(self.ruler.text(prev))

    def apply_background(self) -> None:
        self.canvas.configure(bg=self.app.palettes.background())
        if self.alive:
            self.redraw()

    def lut(self):
        """Colour table of the palette chosen here (smooth/invert follow the main map's colour scale)."""
        sc = PAL.ColorScale(**(self.app.mc.scale or PAL.ColorScale()).to_dict())
        sc.palette = self.palette.get()
        return self.app.palettes.lut(sc)

    def palette_changed(self):
        """The main map's palette changed: follow it."""
        if self.app.mc.scale is not None:
            self.palette.set(self.app.mc.scale.palette)
        self.sync_scale(redraw=False)
        if self.alive:
            self.redraw()

    def _yview(self, *args):
        if self.wd is None:
            return
        w, h = self._size()
        vis = (h - V.MARGIN_TOP) * self.view.ppr
        if args[0] == "moveto":
            self.view.row0 = float(args[1]) * self.wd.n_pings
        elif args[0] == "scroll":
            self.view.row0 += int(args[1]) * (vis * 0.9 if args[2] == "pages" else vis * 0.05)
        self.redraw()

    def _xview(self, *args):
        if self.wd is None:
            return
        w, h = self._size()
        vis = (w - V.MARGIN_LEFT) * self.view.bpp
        if args[0] == "moveto":
            self.view.col0 = float(args[1]) * self.wd.n_bins
        elif args[0] == "scroll":
            self.view.col0 += int(args[1]) * (vis * 0.9 if args[2] == "pages" else vis * 0.05)
        self.redraw()

    def _scroll_rows(self, frac: float):
        if self.wd is None:
            return
        w, h = self._size()
        self.view.row0 += frac * (h - V.MARGIN_TOP) * self.view.ppr
        self.redraw()

    def _wheel(self, e, delta=None):
        if self.wd is None:
            return
        d = delta if delta is not None else e.delta
        w, h = self._size()
        ctrl = bool(e.state & 0x4)
        shift = bool(e.state & 0x1)
        if ctrl:
            self.view.zoom(self.wd, 1.25 if d > 0 else 0.8, w, h, e.x, e.y)
        elif shift:
            vis = (w - V.MARGIN_LEFT) * self.view.bpp
            self.view.col0 -= (d / 120.0) * vis * 0.1
        else:
            vis = (h - V.MARGIN_TOP) * self.view.ppr
            self.view.row0 -= (d / 120.0) * vis * 0.1
        self.redraw()

    def _press(self, e):
        self._drag = (e.x, e.y)
        self._pressed = (e.x, e.y)
        self._press_moved = False

    def _drag_move(self, e):
        if self.wd is None or self._drag is None:
            return
        if self._pressed is not None and abs(e.x - self._pressed[0]) + abs(e.y - self._pressed[1]) > 4:
            self._press_moved = True
        dx, dy = e.x - self._drag[0], e.y - self._drag[1]
        self._drag = (e.x, e.y)
        self.view.col0 -= dx * self.view.bpp
        self.view.row0 -= dy * self.view.ppr
        self.redraw()

    def _motion(self, e):
        if self.wd is None:
            return
        w, h = self._size()
        ln = self.app.results.get(self.path)
        if ln is not self._href_line:
            self._href_line, self._href = ln, (V.line_heading(ln) if ln is not None else None)
        info = V.waterfall_info(self.wd, self.view, w, h, e.x, e.y, heading_ref=self._href)
        t = V.info_text(info)
        if t:
            self.status.set(t)
        self.show_link(None)  # the real mouse is here; the linked cross belongs to the other windows
        if self.measure_on.get() and self._ruler_pos:
            self._place_ruler((e.x, e.y))
        if info is not None:
            self.app.waterfall_cursor(self, float(info["row"]), float(info["range_m"]))
        else:
            self.app.waterfall_cursor_leave(self)

    # ---- the cursor of another window shown here ----
    def show_link(self, res: Optional[Tuple[float, float]]) -> None:
        """``res`` = (row, signed range) of the linked point in this waterfall, or None to hide the cross."""
        self._link = res
        self._place_link()

    # ---- a point picked on the main view ----
    def focus_on(self, E: float, N: float, contact: bool = True) -> None:
        """Go to the map position ``(E, N)`` (UTM): centre the view on it, mark it, and (``contact``) switch the Contact tool on so the
        next click picks the target. If the data is still loading the move happens when it is ready."""
        self._focus = (float(E), float(N))
        if contact and not self.raw_mode:
            self.measure_on.set(False)
            self.measure_clear()
            self.contact_on.set(True)
            self._contact_toggled()
        if self.wd is not None:
            self._apply_focus()
        else:
            self.status.set("Loading; the view will go to the point picked on the map.")

    def _apply_focus(self) -> None:
        pos, self._focus = self._focus, None
        if pos is None or self.wd is None:
            return
        geom = self.app.link_geometry(self.path, self.wd)
        res = XL.world_to_waterfall(self.wd, geom, *pos) if geom is not None else None
        if res is None:
            self.status.set("The point picked on the map is outside the data of this line (before the first ping, after the last, or beyond the range).")
            return
        w, h = self._size()
        self.view.smooth = bool(self.app.smooth_zoom.get())
        self.view.focus(self.wd, res[0], res[1], w, h, stretch=float(self.stretch.get()), keep_zoom=True)
        self._pin = res
        self.redraw()
        ping = int(self.wd.ping_number[min(max(int(round(res[0])), 0), self.wd.n_pings - 1)])
        self.status.set(f"Picked on the map: ping {ping}, {abs(res[1]):.1f} m {'port' if res[1] < 0 else 'starboard'}."
                        + (" Click the target to add the contact." if self.contact_on.get() else ""))

    def _place_pin(self) -> None:
        if self.wd is None or self._pin is None:
            self._pin_items = _draw_cross(self.canvas, self._pin_items, None, None, color=PICK_COLOR)
            return
        w, h = self._size()
        x, y = self._screen_of(*self._pin)
        inside = V.MARGIN_LEFT <= x <= w and V.MARGIN_TOP <= y <= h
        self._pin_items = _draw_cross(self.canvas, self._pin_items, x if inside else None, y if inside else None, arm=18, color=PICK_COLOR)

    def _place_link(self) -> None:
        if self.wd is None or self._link is None:
            self._link_items = _draw_cross(self.canvas, self._link_items, None, None)
            return
        row, rng = self._link
        w, h = self._size()
        x = V.MARGIN_LEFT + (((rng - float(self.wd.range_m[0])) / self.wd.bin_m) - self.view.col0) / self.view.bpp
        y = V.MARGIN_TOP + (row + 0.5 - self.view.row0) / self.view.ppr
        inside = V.MARGIN_LEFT <= x <= w and V.MARGIN_TOP <= y <= h
        self._link_items = _draw_cross(self.canvas, self._link_items, x if inside else None, y if inside else None)

    def save_view(self):
        if self.wd is None:
            return
        from tkinter import filedialog

        base = os.path.splitext(os.path.basename(self.path))[0] + "." + self.wd.stream + ".waterfall.png"
        f = filedialog.asksaveasfilename(parent=self.top, defaultextension=".png", initialfile=base, filetypes=[("PNG", "*.png")])
        if f:
            w, h = self._size()
            V.render_waterfall(self.wd, self.view, w, h, black=float(self.black.get()), white=float(self.white.get()),
                               gamma=1.0 if self.raw_mode else self._gamma(), lut=self.lut(),
                               bg=V.hex_to_rgb(self.app.palettes.background()), overlay=self._overlay(), annot=self.app.annot).save(f)
            self.status.set("saved " + f)

    def close(self):
        self.alive = False
        self.wd = None
        self.top.destroy()


GLYPH = {True: "☑", False: "☐", None: "▣"}  # checked / unchecked / mixed


def build_tree(paths: List[str]) -> Tuple[str, List[Tuple[str, str, str, str]]]:
    """Folder hierarchy for the explorer.

    Returns ``(root_dir, items)``; each item is ``(iid, parent_iid, text, kind)`` with kind ``"dir"`` or
    ``"file"``. Directory ids are ``"dir:" + absolute path``; file ids are the absolute path.
    """
    paths = [os.path.abspath(p) for p in paths]
    dirs = [os.path.dirname(p) for p in paths]
    try:
        root = os.path.commonpath(dirs) if dirs else ""
    except ValueError:  # different drives
        root = dirs[0] if dirs else ""
    items = [("dir:" + root, "", os.path.basename(root) or root, "dir")]
    seen = {root}
    for p in sorted(paths, key=lambda x: x.lower()):
        d = os.path.dirname(p)
        rel = os.path.relpath(d, root) if d.startswith(root) else "."
        cur = root
        if rel != ".":
            for part in rel.split(os.sep):
                nxt = os.path.join(cur, part)
                if nxt not in seen:
                    items.append(("dir:" + nxt, "dir:" + cur, part, "dir"))
                    seen.add(nxt)
                cur = nxt
        items.append((p, "dir:" + cur, os.path.basename(p), "file"))
    return root, items


def folder_state(states: List[bool]) -> Optional[bool]:
    """Tick state of a folder from its files: True (all), False (none) or None (mixed)."""
    if not states:
        return False
    if all(states):
        return True
    if not any(states):
        return False
    return None


class BottomTrackWindow(WaterfallWindow):
    """Bottom tracking: slant-range waterfall with the tracking tools on top (algorithm and settings per channel,
    Track All / Track from Ping / Offset / Clear, and insert / move / remove points on the red track line)."""

    raw_mode = True

    def __init__(self, app: "App", path: str, st: "V.Settings", stream: Optional[str] = None):
        self.editor: Optional[BT.BottomEditor] = None
        self._saved_for_stream: Optional[str] = None
        super().__init__(app, path, st, stream)
        self.top.protocol("WM_DELETE_WINDOW", self.close)

    def title_prefix(self) -> str:
        return "Bottom track - "

    # ---- the tracking ribbon ----
    def _build_extra(self, top) -> None:
        tk, ttk = self.app.tk, self.app.ttk
        ts = BT.TrackSettings()
        self._ts = ts
        self.v_channel = tk.StringVar(value="Both")
        self.v_alg = tk.StringVar(value=BT.ALGORITHM_LABELS[ts.algorithm])
        self.v_smooth = tk.BooleanVar(value=ts.smooth)
        self.v_sync = tk.BooleanVar(value=ts.sync)
        self.v_tool = tk.StringVar(value="move")
        self.v_scroll = tk.BooleanVar(value=True)
        self.v_set = {s: {"blanking_m": tk.StringVar(value=f"{getattr(ts, s).blanking_m:g}"), "duration": tk.StringVar(value=str(getattr(ts, s).duration)),
                          "threshold_db": tk.StringVar(value=f"{getattr(ts, s).threshold_db:g}")} for s in BT.SIDES}
        self.color = self.app.palettes.get_pref("bottom_color")

        rib = ttk.Frame(top, padding=(6, 4))
        rib.pack(fill="x")

        def group(title):
            g = ttk.LabelFrame(rib, text=title, padding=(6, 2))
            g.pack(side="left", fill="y", padx=3)
            return g

        g = group("Settings")
        ttk.Label(g, text="Track").grid(row=0, column=0, sticky="w")
        ttk.Combobox(g, values=["Bottom"], state="readonly", width=9, textvariable=tk.StringVar(value="Bottom")).grid(row=0, column=1, padx=3)
        ttk.Label(g, text="Channel").grid(row=1, column=0, sticky="w")
        ch = ttk.Combobox(g, textvariable=self.v_channel, state="readonly", width=9, values=[BT.CHANNEL_LABELS[c] for c in BT.CHANNELS])
        ch.grid(row=1, column=1, padx=3)
        ch.bind("<<ComboboxSelected>>", lambda e: self._channel_changed())
        ttk.Label(g, text="Algorithm").grid(row=0, column=2, sticky="w", padx=(8, 0))
        al = ttk.Combobox(g, textvariable=self.v_alg, state="readonly", width=20, values=[BT.ALGORITHM_LABELS[a] for a in BT.ALGORITHMS])
        al.grid(row=0, column=3, padx=3)
        al.bind("<<ComboboxSelected>>", lambda e: self._alg_changed())
        ttk.Checkbutton(g, text="Smoothing filter", variable=self.v_smooth, command=self._flags_changed).grid(row=1, column=2, columnspan=2, sticky="w", padx=(8, 0))
        ttk.Checkbutton(g, text="Synchronize port and starboard", variable=self.v_sync, command=self._flags_changed).grid(row=2, column=0, columnspan=4, sticky="w")

        for side in BT.SIDES:
            g = group(BT.SIDE_LABELS[side] + " settings")
            for r, (key, label) in enumerate((("blanking_m", "Blanking (m)"), ("duration", "Duration"), ("threshold_db", "Threshold (dB)"))):
                ttk.Label(g, text=label).grid(row=r, column=0, sticky="w")
                e = ttk.Entry(g, textvariable=self.v_set[side][key], width=7)
                e.grid(row=r, column=1, padx=3)
                e.bind("<Return>", lambda ev, s=side: self._settings_typed(s))
                e.bind("<FocusOut>", lambda ev, s=side: self._settings_typed(s))

        g = group("Operations")
        for i, (text, cmd) in enumerate((("Clear", self.op_clear), ("Track All", self.op_track_all), ("Track from Ping", self.op_track_from),
                                          ("Offset Track", self.op_offset), ("Undo", self.op_undo))):
            ttk.Button(g, text=text, command=cmd).grid(row=i // 3, column=i % 3, padx=2, pady=1, sticky="ew")

        g = group("Bottom Points")
        ttk.Checkbutton(g, text="Auto-scroll", variable=self.v_scroll).grid(row=0, column=0, sticky="w")
        for i, (text, val) in enumerate((("Move points", "move"), ("Insert Points", "insert"), ("Remove Points", "remove"),
                                         ("Remove in rectangle", "box"))):
            ttk.Radiobutton(g, text=text, value=val, variable=self.v_tool, command=self._tool_changed).grid(row=i % 2, column=1 + i // 2, sticky="w", padx=4)
        self.color_btn = ttk.Button(g, text="Color…", command=self.pick_color)
        self.color_btn.grid(row=2, column=0, columnspan=2, sticky="w", pady=(2, 0))

        g = group("Track file")
        for i, (text, cmd) in enumerate((("Save", self.save), ("Save and reprocess line", self.save_and_reprocess), ("Delete saved track", self.delete_saved))):
            ttk.Button(g, text=text, command=cmd).grid(row=i, column=0, padx=2, pady=1, sticky="ew")

    # ---- data arrives ----
    def _data_ready(self, wd) -> None:
        if self.editor is not None and self.editor.wd is wd:
            return
        saved = BT.load_for(self.path, wd.stream, wd.ping_number)
        self.editor = BT.BottomEditor(wd, saved)
        if saved is not None:
            self._ts = saved.settings
            self._show_settings()
            self.status.set(f"saved bottom track loaded: {self.editor.summary()}")
        else:
            self.editor.track.settings = self._ts
        self._apply_channel()
        self._saved_for_stream = wd.stream

    def _overlay(self):
        return self.editor.overlay(self.color) if self.editor is not None else None

    # ---- settings widgets <-> the track settings ----
    def _show_settings(self) -> None:
        ts = self.editor.track.settings if self.editor else self._ts
        self.v_alg.set(BT.ALGORITHM_LABELS[ts.algorithm])
        self.v_smooth.set(ts.smooth)
        self.v_sync.set(ts.sync)
        for side in BT.SIDES:
            ss = ts.for_side(side)
            self.v_set[side]["blanking_m"].set(f"{ss.blanking_m:g}")
            self.v_set[side]["duration"].set(str(ss.duration))
            self.v_set[side]["threshold_db"].set(f"{ss.threshold_db:g}")

    def _settings(self) -> BT.TrackSettings:
        return self.editor.track.settings if self.editor else self._ts

    def _apply_channel(self) -> None:
        rev = {v: k for k, v in BT.CHANNEL_LABELS.items()}
        if self.editor:
            self.editor.channel = rev.get(self.v_channel.get(), "both")
            self.editor.tool = self.v_tool.get()

    def _channel_changed(self) -> None:
        self._apply_channel()
        self.redraw()

    def _tool_changed(self) -> None:
        self._apply_channel()
        self.status.set({"move": "Move: drag a point", "insert": "Insert: click on the track line's side to add a point, drag to place it",
                         "remove": "Remove: click a point (or right-click it in any mode)",
                         "box": "Rectangle: drag an area, every point inside it is removed (Undo brings them back)"}[self.v_tool.get()])

    def _alg_changed(self) -> None:
        rev = {v: k for k, v in BT.ALGORITHM_LABELS.items()}
        ts = self._settings()
        ts.algorithm = rev.get(self.v_alg.get(), "rise")
        # the threshold means different things: smallest accepted rise (steepest rise) / dB below the seabed level (threshold)
        thr = "12" if ts.algorithm == "threshold" else "6"
        for side in BT.SIDES:
            self.v_set[side]["threshold_db"].set(thr)
            getattr(ts, side).threshold_db = float(thr)
        self.status.set({"rise": "Steepest rise: the seabed return is where the trace rises most; the threshold is the smallest accepted rise (dB)",
                         "threshold": "Threshold detection: first range within the threshold (dB) of the seabed return level, for 'duration' samples in a row",
                         "header": "Sonar header altitude: the altitude the sonar recorded"}[ts.algorithm])

    def _flags_changed(self) -> None:
        ts = self._settings()
        ts.smooth, ts.sync = bool(self.v_smooth.get()), bool(self.v_sync.get())
        if ts.sync:
            self._settings_typed("port")

    def _settings_typed(self, side: str) -> None:
        ts = self._settings()
        try:
            vals = {"blanking_m": float(self.v_set[side]["blanking_m"].get()), "duration": int(float(self.v_set[side]["duration"].get())),
                    "threshold_db": float(self.v_set[side]["threshold_db"].get())}
            new = {}
            for s in (BT.SIDES if ts.sync else (side,)):  # check on copies: a bad entry never reaches the track settings
                ss = BT.SideSettings(**vals)
                ss.validate()
                new[s] = ss
            for s, ss in new.items():
                setattr(ts, s, ss)
        except ValueError as e:
            self.status.set(f"Check the settings: {e}")
        self._show_settings()

    # ---- operations ----
    def _need(self) -> bool:
        if self.editor is None:
            self.status.set("The data is still loading.")
            return False
        self._apply_channel()
        self._settings_typed("port" if self.editor.channel != "stbd" else "stbd")
        return True

    def op_track_all(self) -> None:
        self._track(0)

    def op_track_from(self) -> None:
        if not self._need():
            return
        from tkinter import simpledialog

        w, h = self._size()
        first = int(self.wd.ping_number[min(max(int(self.view.row0), 0), self.wd.n_pings - 1)])
        n = simpledialog.askinteger("Track from ping", "Track again from ping number:", initialvalue=first, parent=self.top)
        if n is None:
            return
        rows = np.nonzero(self.wd.ping_number >= n)[0]
        if rows.size == 0:
            self.status.set("That ping number is past the end of the line.")
            return
        self._track(int(rows[0]))

    def _track(self, row: int) -> None:
        if not self._need():
            return
        try:
            msg = self.editor.track_all(from_row=row)
        except ValueError as e:
            self.status.set(f"Tracking failed: {e}")
            return
        self.status.set(msg + "  - check the red line; edit points if needed.")
        self.redraw()

    def op_clear(self) -> None:
        if self._need():
            self.editor.clear()
            self.status.set(self.editor.message)
            self.redraw()

    def op_offset(self) -> None:
        if not self._need():
            return
        from tkinter import simpledialog

        d = simpledialog.askfloat("Offset track", "Move the track by this many metres of range\n(+ = farther from the sonar, - = nearer):",
                                  initialvalue=0.0, minvalue=-100.0, maxvalue=100.0, parent=self.top)
        if d:
            self.editor.offset(d)
            self.status.set(self.editor.message)
            self.redraw()

    def op_undo(self) -> None:
        if self.editor and self.editor.undo():
            self.status.set("undone  " + self.editor.summary())
            self.redraw()

    def pick_color(self) -> None:
        from tkinter import colorchooser

        rgb, hx = colorchooser.askcolor(color=self.color, parent=self.top, title="Bottom track colour")
        if hx:
            self.color = hx
            self.app.palettes.set_pref("bottom_color", hx)
            self.redraw()

    # ---- mouse ----
    def _press(self, e) -> None:
        if self.editor is not None and self.wd is not None:
            self._apply_channel()
            w, h = self._size()
            if self.editor.press(self.view, e.x, e.y):
                self._drag = None
                if self.editor.box is not None:  # the rectangle tool: draw the rubber band, nothing to redraw yet
                    self._show_box()
                    return
                self.status.set(self.editor.message or self.editor.summary())
                self.redraw()
                return
        super()._press(e)

    def _show_box(self) -> None:
        """The rectangle being drawn with the box tool, as a dashed outline over the waterfall."""
        b = self.editor.box if self.editor is not None else None
        item = getattr(self, "_box_item", None)
        if b is None:
            if item is not None:
                self.canvas.delete(item)
            self._box_item = None
        elif item is None:
            self._box_item = self.canvas.create_rectangle(*b, outline="#ffd400", width=2, dash=(5, 3))
        else:
            self.canvas.coords(item, *b)

    def _drag_move(self, e) -> None:
        if self.editor is not None and self.editor.box is not None:
            self.editor.drag(self.view, e.x, e.y)
            self._show_box()
            return
        if self.editor is not None and self.editor._dragging:
            w, h = self._size()
            if self.v_scroll.get():  # near the top or bottom edge the view follows the point
                vis = (h - V.MARGIN_TOP) * self.view.ppr
                if e.y > h - 24:
                    self.view.row0 += 0.04 * vis
                elif e.y < V.MARGIN_TOP + 24:
                    self.view.row0 -= 0.04 * vis
                self.view.clamp(self.wd, w, h)
            if self.editor.drag(self.view, e.x, e.y):
                self.status.set(self.editor.message)
                self.redraw()
            return
        super()._drag_move(e)

    def _release(self, e) -> None:
        if self.editor is not None:
            changed = self.editor.release(self.view)
            self._show_box()  # the rectangle is gone now
            if changed:
                self.status.set(self.editor.message)
                self.redraw()
            elif self.editor.message.startswith("no points"):
                self.status.set(self.editor.message)

    def _right(self, e) -> None:
        if self.editor is not None and self.editor.right_click(self.view, e.x, e.y):
            self.status.set(self.editor.message)
            self.redraw()

    def _motion(self, e) -> None:
        if self.wd is None:
            return
        super()._motion(e)
        if self.editor is not None and self.editor.dirty:
            self.status.set(self.status.get() + "   [" + self.editor.summary() + "]")

    # ---- the track file ----
    def save(self) -> bool:
        if self.editor is None:
            return False
        try:
            f = BT.save_for(self.path, self.editor.track)
        except OSError as e:
            self.status.set(f"Could not save: {e}")
            return False
        self.editor.dirty = False
        self.status.set(f"saved {os.path.basename(f)}: {self.editor.summary()}")
        self.app.bottom_saved(self.path)
        return True

    def save_and_reprocess(self) -> None:
        if self.save():
            self.app.enqueue([self.path], force=True)

    def delete_saved(self) -> None:
        from tkinter import messagebox

        if self.editor is None:
            return
        if not messagebox.askyesno("Delete saved bottom track", "Delete the saved bottom track of this stream? The line will use the automatic bottom pick again.", parent=self.top):
            return
        empty = BT.BottomTrack(self.editor.wd.stream, self.editor.wd.ping_number)
        BT.save_for(self.path, empty)
        self.editor.track = empty
        self.editor.track.settings = self._ts
        self.editor.dirty = False
        self.status.set("saved bottom track deleted")
        self.app.bottom_saved(self.path)
        self.redraw()

    def close(self) -> None:
        if self.editor is not None and self.editor.dirty:
            from tkinter import messagebox

            a = messagebox.askyesnocancel("Bottom track", "Save the changed bottom track before closing?", parent=self.top)
            if a is None:
                return
            if a and not self.save():
                return
        super().close()


class App:
    @property
    def view(self) -> "V.View":
        return self.mc.view

    def __init__(self, root, initial: Optional[str] = None):
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.ttk = tk, ttk
        self.root = root
        root.title("Side Scan Sonar Toolkit")
        root.geometry("1500x900")
        root.minsize(1050, 620)
        self.q: "queue.Queue[tuple]" = queue.Queue()
        self.gen = 0
        self.worker: Optional[threading.Thread] = None
        self.paths: List[str] = []
        self.root_dir = ""
        self.kind: Dict[str, str] = {}
        self.children: Dict[str, List[str]] = {}
        self.checked: Dict[str, bool] = {}
        self.state: Dict[str, Optional[str]] = {}
        self.stream_text: Dict[str, str] = {}
        self.status_text: Dict[str, str] = {}
        self.results: Dict[str, V.LineData] = {}
        self.raws: Dict[str, V.RawLine] = {}
        self.zone_ref: Optional[int] = None
        self.north_ref: Optional[bool] = None
        self._raw_xy: Dict[Tuple[str, Optional[int]], tuple] = {}
        self.scanner: Optional[threading.Thread] = None
        self.mc = ED.MapController()
        self.palettes = PAL.PaletteStore()
        self.project: Optional[PJ.Project] = None
        # processed results are cached on disk (the project's cache folder when a project is open)
        self._global_cache = CA.DiskCache(os.path.join(PAL.config_dir(), "cache"))
        CA.set_default(self._global_cache)
        _sc = self.palettes.load_scale()
        self.mc.set_color_scale(_sc, self.palettes.lut(_sc))
        self.mc.bg = V.hex_to_rgb(self.palettes.background())
        self.annot = AN.AnnotationOptions.from_dict(self.palettes.get_annotation())
        self._geoms: dict = {}  # path -> (key, LineGeometry) for the map <-> waterfall cursor link
        self._xhair: Optional[Tuple[float, float]] = None  # map position of the cursor of a waterfall window
        self._xhair_items: list = []
        self._xhair_pin: Optional[Tuple[float, float]] = None  # where the last click on a waterfall was
        self.measure_on = tk.BooleanVar(value=False)
        self.pick_on = tk.BooleanVar(value=False)  # a click on the map opens the waterfall at that point, ready to pick a contact
        self.ruler = MS.Ruler("map")
        self._ruler_items: list = []
        self.selected: Optional[str] = None
        self.user_moved = False
        self._photo = None
        self._redraw_pending = False
        self._press_at = None
        self._moved = False
        self._last = None
        self.windows: list = []
        self.contacts_ui = CG.ContactsController(self)
        self.files_ui = FMG.FileManagerController(self)
        self.trim_ui = TG.TrimController(self)
        self.export_ui = EG.ExportController(self)
        self.busy_export = False
        self.n_done = 0
        self.n_batch = 0

        self.freq = tk.StringVar(value="High frequency")
        self.v = {
            "overview_px": tk.StringVar(value=""), "nav_method": tk.StringVar(value="kalman"), "nav_window": tk.StringVar(value="120"),
            "usbl_sigma": tk.StringVar(value=""), "nav_accel": tk.StringVar(value="0.01"), "offset_fwd": tk.StringVar(value="0"),
            "offset_stbd": tk.StringVar(value="0"), "latency": tk.StringVar(value="0"), "layback": tk.StringVar(value="0"),
            "max_range": tk.StringVar(value=""), "destripe": tk.StringVar(value="61"),
            "heading_source": tk.StringVar(value="auto"), "position_source": tk.StringVar(value="ping header"), "nav_file": tk.StringVar(value=""), "nav_offset": tk.StringVar(value="0"), "nav_columns": tk.StringVar(value=""), "nav_crs": tk.StringVar(value="latlon"), "heading_mode": tk.StringVar(value="filtered"), "heading_offset": tk.StringVar(value="0"), "heading_smooth": tk.StringVar(value="0"), "pitch": tk.StringVar(value="off"),
            "gain_method": tk.StringVar(value="egn"), "egn": tk.StringVar(value="1500"), "egn_limit": tk.StringVar(value="6"), "angle_flat": tk.StringVar(value="1"), "angle_window": tk.StringVar(value="600"), "agc_strength": tk.StringVar(value="0.5"), "egn_range_smooth": tk.StringVar(value="2"),
            "gain_max_db": tk.StringVar(value="60"), "agc_window": tk.StringVar(value="20"), "tvg_spreading": tk.StringVar(value="20"),
            "tvg_absorption": tk.StringVar(value="auto"), "ping_eq": tk.StringVar(value="31"),
            "bottom_method": tk.StringVar(value="auto"), "bottom_min_range": tk.StringVar(value="4"), "bottom_min_step": tk.StringVar(value="6"),
            "bottom_onset": tk.StringVar(value="0.1"), "bottom_smooth": tk.StringVar(value="9"), "bottom_offset": tk.StringVar(value="0"),
            "bottom_fixed": tk.StringVar(value=""),
        }
        self.egn_robust = tk.BooleanVar(value=False)
        self.fast_preview = tk.BooleanVar(value=True)
        self.bottom_use_header = tk.BooleanVar(value=True)
        self.use_saved_bottom = tk.BooleanVar(value=True)
        self.import_ask = tk.BooleanVar(value=True)  # the options window on import
        self.auto_process = tk.BooleanVar(value=False)  # off: imported files stay raw until you process them
        self.heading_constraint = tk.BooleanVar(value=True)
        self.show_tracks = tk.BooleanVar(value=True)
        self.show_labels = tk.BooleanVar(value=True)
        self.show_grid = tk.BooleanVar(value=False)
        self.smooth_zoom = tk.BooleanVar(value=True)  # interpolate the mosaic and waterfalls when zoomed in (False: hard squares)
        self.show_swath = tk.BooleanVar(value=False)  # swath edges with red (port) / green (starboard) heading arrows
        self.show_props = tk.BooleanVar(value=True)
        self.ov_mode = tk.StringVar(value="cover")
        self.ov_opacity = tk.DoubleVar(value=50.0)
        self.ov_text = tk.StringVar(value="50 %")
        self.ov_raise = tk.BooleanVar(value=True)
        self.palette_var = tk.StringVar(value=_sc.palette)
        self.swipe_on = tk.BooleanVar(value=False)
        self.swipe_orient = tk.StringVar(value="auto")  # auto = the side follows the direction of the drag
        self.edit_tool = tk.StringVar(value="segment")
        self.edit_live = tk.BooleanVar(value=True)
        self._rebuild_job = None
        self._rebuild_s = 0.0
        self.show_log = tk.BooleanVar(value=True)
        self.status = tk.StringVar(value="Open a survey folder to begin  (File > Open folder, Ctrl+O).")
        self.cursor = tk.StringVar(value="")

        self._build_menu()
        self._build_toolbar()
        self._build_body()
        self._build_statusbar()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind("<Control-o>", lambda e: self.import_files())
        root.bind("<Home>", lambda e: self.zoom_all())
        root.after(100, self._poll)
        if initial:
            if os.path.isdir(initial):
                self.import_paths([os.path.join(initial, f) for f in list_sonar_files(initial)])
            elif os.path.isfile(initial):
                self.import_paths([os.path.abspath(initial)])

    # ------------------------------------------------------------------ layout
    def _build_menu(self):
        tk = self.tk
        bar = tk.Menu(self.root)
        m = tk.Menu(bar, tearoff=0)
        m.add_command(label="Project folder…", command=self.project_dialog)
        m.add_command(label="Close project (link original files again)", command=self.close_project)
        m.add_command(label="Project and cache information…", command=self.project_info)
        m.add_command(label="Clear processing cache", command=self.clear_cache)
        m.add_separator()
        m.add_command(label="Import side scan files…", accelerator="Ctrl+O", command=self.import_files)
        m.add_command(label="Import all files of a folder…", command=self.import_folder)
        m.add_command(label="File Manager…", command=self.files_ui.open)
        m.add_command(label="Remove all files from the list", command=self.remove_all)
        m.add_checkbutton(label="Show the import options window", variable=self.import_ask)
        m.add_separator()
        m.add_command(label="Export selected line (GeoTIFF + nav)…", command=self.export_selected)
        m.add_command(label="Open output folder", command=self.open_output)
        m.add_separator()
        m.add_command(label="Exit", command=self.on_close)
        bar.add_cascade(label="File", menu=m)
        m = tk.Menu(bar, tearoff=0)
        m.add_command(label="Zoom to all lines", accelerator="Home", command=self.zoom_all)
        m.add_command(label="Zoom to selected line", command=self.zoom_selected)
        m.add_separator()
        m.add_checkbutton(label="Line tracks", variable=self.show_tracks, command=self.request_redraw)
        m.add_checkbutton(label="Line names", variable=self.show_labels, command=self.request_redraw)
        m.add_checkbutton(label="UTM grid", variable=self.show_grid, command=self.request_redraw)
        m.add_checkbutton(label="Swath edges and heading arrows", variable=self.show_swath, command=self.request_redraw)
        m.add_checkbutton(label="Smooth image when zoomed in", variable=self.smooth_zoom, command=self._smooth_changed)
        m.add_separator()
        m.add_separator()
        for label, val in (("Overlap: cover-up", "cover"), ("Overlap: shine-through", "shine"), ("Overlap: average", "average")):
            m.add_radiobutton(label=label, value=val, variable=self.ov_mode, command=self._ov_changed)
        m.add_checkbutton(label="Swipe selected line", variable=self.swipe_on, command=self._ov_changed)
        m.add_checkbutton(label="Measure distance", variable=self.measure_on, command=self.measure_toggled)
        m.add_separator()
        m.add_command(label="Colour scale and palette…", command=self.color_scale_dialog)
        m.add_command(label="Background colour…", command=self.background_dialog)
        m.add_command(label="Waterfall range lines and annotation…", command=self.annotation_dialog)
        m.add_separator()
        m.add_checkbutton(label="Line details panel", variable=self.show_props, command=self._toggle_props)
        m.add_checkbutton(label="Messages panel", variable=self.show_log, command=self._toggle_log)
        bar.add_cascade(label="View", menu=m)
        m = tk.Menu(bar, tearoff=0)
        m.add_command(label="Process ticked files…", command=lambda: self.process_dialog(self._ticked()))
        m.add_command(label="Process ticked files now (current settings)", command=self.reprocess)
        m.add_command(label="Stop processing", command=self.stop)
        m.add_checkbutton(label="Auto-process files when imported", variable=self.auto_process)
        m.add_separator()
        m.add_command(label="Navigation, bottom tracking and gain settings…", command=self.nav_dialog)
        m.add_separator()
        m.add_command(label="Waterfall of selected line", command=self.open_waterfall)
        m.add_command(label="Bottom track of selected line…", command=self.open_bottom_track)
        m.add_command(label="Nadir transparency…", command=self.nadir_dialog)
        m.add_command(label="Trim / split selected line…", command=self.trim_ui.dialog)
        m.add_command(label="Join ticked files (parts of one line) into one…", command=self.trim_ui.join_dialog)
        m.add_command(label="Merge ticked lines into one mosaic…", command=self.merge_dialog)
        m.add_command(label="Navigation QC plot", command=self.nav_qc_selected)
        m.add_command(label="Heading and track check…", command=self.open_navcheck)
        m.add_separator()
        m.add_command(label="Edit navigation of selected line", command=self.toggle_nav_edit)
        bar.add_cascade(label="Process", menu=m)
        m = tk.Menu(bar, tearoff=0)
        m.add_command(label="Contact Manager…", command=self.contacts_ui.open_list)
        m.add_command(label="Contact Preferences and Settings…", command=self.contacts_ui.open_prefs)
        m.add_checkbutton(label="Pick a contact on the map (opens the waterfall there)", variable=self.pick_on, command=self.pick_toggled)
        m.add_checkbutton(label="Show contacts on the map and the waterfalls", variable=self.contacts_ui.show, command=self.contacts_ui.place)
        m.add_separator()
        m.add_command(label="Export contacts (CSV, GeoJSON, KML, Shapefile)…", command=lambda: self.contacts_ui.export_dialog(None))
        m.add_command(label="Contact report (PDF)…", command=lambda: self.contacts_ui.export_dialog("pdf"))
        m.add_command(label="Update positions from the current tracks", command=self.contacts_ui.recompute_all)
        m.add_separator()
        m.add_command(label="To add a contact: tick 'Pick contact' and click the object on the map, or open a waterfall and tick 'Contact'", state="disabled")
        bar.add_cascade(label="Contacts", menu=m)
        m = tk.Menu(bar, tearoff=0)
        m.add_command(label="Quick guide", command=self.show_help)
        bar.add_cascade(label="Help", menu=m)
        self.root.config(menu=bar)
        self.layer_popup = tk.Menu(self.root, tearoff=0)
        self.layer_popup.add_command(label="Import…", command=self.import_files)
        self.layer_popup.add_command(label="Import all files of a folder…", command=self.import_folder)
        self.layer_popup.add_separator()
        self.layer_popup.add_command(label="Process ticked files…", command=lambda: self.process_dialog(self._ticked()))
        self.layer_popup.add_command(label="Merge ticked lines into one mosaic…", command=self.merge_dialog)
        self.layer_popup.add_separator()
        self.layer_popup.add_command(label="Remove all from the list", command=self.remove_all)
        self.popup = tk.Menu(self.root, tearoff=0)
        self.popup.add_command(label="Process…", command=lambda: self.process_dialog([self.selected] if self.selected else []))
        self.popup.add_command(label="Open waterfall", command=self.open_waterfall)
        self.popup.add_command(label="Bottom track…", command=self.open_bottom_track)
        self.popup.add_command(label="Nadir transparency…", command=self.nadir_dialog)
        self.popup.add_command(label="Trim / split…", command=self.trim_ui.dialog)
        self.popup.add_command(label="Heading and track check…", command=self.open_navcheck)
        self.popup.add_command(label="Edit navigation", command=self.start_nav_edit)
        self.popup.add_command(label="Zoom to line", command=self.zoom_selected)
        self.popup.add_command(label="Navigation QC plot", command=self.nav_qc_selected)
        self.popup.add_command(label="Export GeoTIFF + nav…", command=self.export_selected)
        self.popup.add_separator()
        self.popup.add_command(label="Remove from the list", command=self.remove_selected)

    def _build_toolbar(self):
        ttk = self.ttk
        bar = ttk.Frame(self.root, padding=(8, 5))
        bar.pack(fill="x")
        ttk.Button(bar, text="Import files…", command=self.import_files).pack(side="left")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Label(bar, text="Frequency").pack(side="left")
        ttk.Combobox(bar, textvariable=self.freq, state="readonly", width=15, values=list(FREQ_CHOICES)).pack(side="left", padx=4)
        ttk.Label(bar, text="Preview pixel (m)").pack(side="left", padx=(8, 0))
        ttk.Entry(bar, textvariable=self.v["overview_px"], width=6).pack(side="left", padx=4)
        ttk.Label(bar, text="blank = auto", foreground="#888").pack(side="left")
        ttk.Button(bar, text="Settings…", command=self.nav_dialog).pack(side="left", padx=(12, 2))
        ttk.Button(bar, text="Process…", command=lambda: self.process_dialog(self._ticked())).pack(side="left", padx=2)
        ttk.Button(bar, text="Stop", command=self.stop).pack(side="left", padx=2)
        ttk.Checkbutton(bar, text="Auto-process on import", variable=self.auto_process).pack(side="left", padx=(6, 0))
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(bar, text="Zoom all", command=self.zoom_all).pack(side="left", padx=2)
        ttk.Button(bar, text="Waterfall", command=self.open_waterfall).pack(side="left", padx=2)
        ttk.Button(bar, text="Export…", command=self.export_selected).pack(side="left", padx=2)
        ttk.Button(bar, text="Merge…", command=self.merge_dialog).pack(side="left", padx=2)
        # ---- second row: how overlapping lines are shown, swipe, and nav editing ----
        bar2 = ttk.Frame(self.root, padding=(8, 0, 8, 4))
        bar2.pack(fill="x")
        ttk.Label(bar2, text="Overlap:").pack(side="left")
        for label, val in (("Cover-up", "cover"), ("Shine-through", "shine"), ("Average", "average")):
            ttk.Radiobutton(bar2, text=label, value=val, variable=self.ov_mode, command=self._ov_changed).pack(side="left", padx=3)
        ttk.Label(bar2, text="Opacity").pack(side="left", padx=(8, 0))
        ttk.Scale(bar2, from_=0, to=100, orient="horizontal", length=130, variable=self.ov_opacity,
                  command=lambda v: self._ov_changed()).pack(side="left", padx=4)
        ttk.Label(bar2, textvariable=self.ov_text, width=5).pack(side="left")
        ttk.Checkbutton(bar2, text="Selected line on top", variable=self.ov_raise, command=self._ov_changed).pack(side="left", padx=6)
        ttk.Separator(bar2, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Checkbutton(bar2, text="Swipe selected line", variable=self.swipe_on, command=self._ov_changed).pack(side="left")
        ttk.Label(bar2, text="from").pack(side="left", padx=(4, 0))
        for label, val in (("Auto", "auto"), ("Left", "l"), ("Right", "r"), ("Top", "t"), ("Bottom", "b")):
            ttk.Radiobutton(bar2, text=label, value=val, variable=self.swipe_orient, command=self._ov_changed).pack(side="left", padx=2)
        ttk.Separator(bar2, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Checkbutton(bar2, text="Measure", variable=self.measure_on, command=self.measure_toggled).pack(side="left")
        ttk.Checkbutton(bar2, text="Pick contact", variable=self.pick_on, command=self.pick_toggled).pack(side="left", padx=(8, 0))
        ttk.Separator(bar2, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Label(bar2, text="Palette").pack(side="left")
        self.palette_box = ttk.Combobox(bar2, textvariable=self.palette_var, state="readonly", width=11, values=self.palettes.names())
        self.palette_box.pack(side="left", padx=3)
        self.palette_box.bind("<<ComboboxSelected>>", lambda e: self._palette_picked())
        ttk.Button(bar2, text="Colour scale…", command=self.color_scale_dialog).pack(side="left", padx=2)
        ttk.Separator(bar2, orient="vertical").pack(side="left", fill="y", padx=8)
        self.edit_btn = ttk.Button(bar2, text="Edit nav of selected line", command=self.toggle_nav_edit)
        self.edit_btn.pack(side="left", padx=2)
        # the editing tools only appear while a line is being edited
        self.edit_bar = ttk.Frame(self.root, padding=(8, 2, 8, 4))
        ttk.Label(self.edit_bar, text="NAV EDIT:", font=("Segoe UI", 9, "bold"), foreground="#b36b00").pack(side="left")
        for label, val in (("1 Pick segment", "segment"), ("2 Add vertex", "vertex"), ("3 Move", "move"), ("4 Heading", "heading")):
            ttk.Radiobutton(self.edit_bar, text=label, value=val, variable=self.edit_tool, command=self._edit_tool_changed).pack(side="left", padx=4)
        ttk.Button(self.edit_bar, text="Undo", command=self._edit_undo).pack(side="left", padx=(10, 2))
        ttk.Button(self.edit_bar, text="Clear vertices", command=self._edit_clear).pack(side="left", padx=2)
        ttk.Button(self.edit_bar, text="Delete segment", command=self._edit_delete_segment).pack(side="left", padx=2)
        ttk.Checkbutton(self.edit_bar, text="Live update", variable=self.edit_live).pack(side="left", padx=8)
        ttk.Button(self.edit_bar, text="Discard", command=lambda: self.finish_nav_edit(save=False)).pack(side="right", padx=2)
        ttk.Button(self.edit_bar, text="Save", command=self._edit_save).pack(side="right", padx=2)
        ttk.Button(self.edit_bar, text="Done", command=self.finish_nav_edit).pack(side="right", padx=2)

    def _build_body(self):
        tk, ttk = self.tk, self.ttk
        # status bar and message log are packed at the bottom first so the body takes the rest
        self.bottom = ttk.Frame(self.root)
        self.bottom.pack(side="bottom", fill="x")
        self.logf = ttk.Frame(self.bottom, padding=(8, 0))
        self.logf.pack(fill="x")
        self.log = tk.Text(self.logf, height=5, wrap="word", state="disabled", font=("Consolas", 9))
        lsb = ttk.Scrollbar(self.logf, orient="vertical", command=self.log.yview)
        self.log.configure(yscrollcommand=lsb.set)
        self.log.pack(side="left", fill="x", expand=True)
        lsb.pack(side="left", fill="y")

        self.paned = ttk.PanedWindow(self.root, orient="horizontal")
        self.paned.pack(fill="both", expand=True)

        # ---- left: survey explorer ----
        self.left = ttk.Frame(self.paned, padding=(6, 2, 2, 2))
        ttk.Label(self.left, text="SURVEY EXPLORER", font=("Segoe UI", 9, "bold"), foreground="#555").pack(anchor="w", pady=(0, 3))
        holder = ttk.Frame(self.left)
        holder.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(holder, columns=("vis", "stream", "status"), show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="Line")
        self.tree.heading("vis", text="Show")
        self.tree.heading("stream", text="Stream")
        self.tree.heading("status", text="Status")
        self.tree.column("#0", width=210, stretch=True)
        self.tree.column("vis", width=44, stretch=False, anchor="center")
        self.tree.column("stream", width=52, stretch=False)
        self.tree.column("status", width=130, stretch=False)
        ysb = ttk.Scrollbar(holder, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ysb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        ysb.pack(side="left", fill="y")
        self.tree.tag_configure("done", font=("Segoe UI", 9, "bold"))      # processed files are bold
        self.tree.tag_configure("error", foreground="#b00020")
        self.tree.tag_configure("busy", foreground="#b36b00")
        self.tree.tag_configure("raw", foreground="#444444")
        self.tree.insert("", "end", iid=LAYER, text=LAYER_TEXT, open=True, values=("", "", ""), tags=("layer",))
        self.tree.tag_configure("layer", font=("Segoe UI", 9, "bold"), foreground="#1a4f8b")
        self.kind[LAYER] = "layer"
        self.children[LAYER] = []
        self.tree.bind("<<TreeviewSelect>>", self.on_tree_select)
        self.tree.bind("<ButtonRelease-1>", self._tree_click)
        self.tree.bind("<Double-Button-1>", self._tree_double)
        self.tree.bind("<Button-3>", self._tree_popup)
        bf = ttk.Frame(self.left)
        bf.pack(fill="x", pady=(4, 0))
        ttk.Button(bf, text="Check all", command=lambda: self._set_all(True)).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Button(bf, text="Uncheck all", command=lambda: self._set_all(False)).pack(side="left", expand=True, fill="x", padx=1)
        self.paned.add(self.left, weight=0)

        # ---- centre: map ----
        self.centre = ttk.Frame(self.paned, padding=(2, 2, 2, 2))
        self.centre.rowconfigure(0, weight=1)
        self.centre.columnconfigure(0, weight=1)
        self.canvas = tk.Canvas(self.centre, bg=self.palettes.background(), highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.img_item = self.canvas.create_image(0, 0, anchor="nw")
        self.hint = self.canvas.create_text(
            30, 30, anchor="nw", fill="#9aa0a6", font=("Segoe UI", 12),
            text="Right-click 'Sidescan File' in the data tree > Import… and choose your JSF / XTF files.\n"
                 "They load as raw data; right-click a file > Process… to build its mosaic.\n\n"
                 "Wheel = zoom   drag = pan   click = select a line   double-click = waterfall\n"
                 "Tick / untick lines or folders in the explorer to show or hide them.")
        c = self.canvas
        c.bind("<Configure>", lambda e: self.request_redraw())
        c.bind("<Enter>", lambda e: c.focus_set())
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._drag)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Double-Button-1>", self._double)
        c.bind("<Button-3>", self._map_popup)
        if sys.platform != "darwin":  # middle button pans (on a Mac Button-2 is the right button)
            c.bind("<ButtonPress-2>", lambda e: self._press(e, pan=True))
            c.bind("<B2-Motion>", self._drag)
            c.bind("<ButtonRelease-2>", self._release)
        c.bind("<Motion>", self._motion)
        c.bind("<Leave>", lambda e: self._map_leave())
        c.bind("<MouseWheel>", self._wheel)
        c.bind("<Button-4>", lambda e: self._wheel(e, 120))
        c.bind("<Button-5>", lambda e: self._wheel(e, -120))
        for k, m in (("1", "segment"), ("2", "vertex"), ("3", "move"), ("4", "heading")):
            c.bind(k, lambda e, m=m: self._edit_tool(m))
        c.bind("<Escape>", self._escape)
        c.bind("<Control-z>", lambda e: self._edit_undo())
        c.bind("<Control-s>", lambda e: self._edit_save())
        self.paned.add(self.centre, weight=1)

        # ---- right: properties (General, Gain, Acoustic file, Display) ----
        self.panel = PN.PropertiesPanel(self, self.paned)
        self.props = self.panel.frame
        self.paned.add(self.props, weight=0)

    def _build_statusbar(self):
        ttk = self.ttk
        sb = self.sbar = ttk.Frame(self.bottom, padding=(8, 3))
        sb.pack(fill="x")
        ttk.Label(sb, textvariable=self.status, anchor="w").pack(side="left")
        self.progress = ttk.Progressbar(sb, mode="determinate", length=150)
        self.progress.pack(side="right", padx=(8, 0))
        ttk.Label(sb, textvariable=self.cursor, anchor="e", foreground="#444").pack(side="right")

    def _toggle_props(self):
        if self.show_props.get():
            self.paned.add(self.props, weight=0)
        else:
            self.paned.forget(self.props)

    def _toggle_log(self):
        if self.show_log.get():
            self.logf.pack(fill="x", before=self.sbar)
        else:
            self.logf.pack_forget()

    def show_help(self):
        self._log("Quick guide: right-click 'Sidescan File' > Import… and pick the files. They load as raw data (grey header track). "
                  "Right-click a file > Process… (or tick files and press Process…) to set navigation, bottom tracking and gain and build "
                  "the mosaic; processed files turn bold. 'Auto-process on import' does it for you. Tick boxes show or hide a file. "
                  "Click a line = select, double-click = waterfall, wheel = zoom, drag = pan, Home = zoom all. "
                  "Settings holds the transponder offset, latency, layback and filter options. Overlap: Cover-up = top line hides the rest, "
                  "Shine-through = every line drawn with the opacity so all features show, Average = the selected line cross-faded with the "
                  "mean of the others (opacity = its weight). Swipe selected line: drag across the map to uncover what is below it (Auto: the side follows the direction of "
                  "your drag; or fix it to Left / Right / Top / Bottom; middle button or Shift+drag pans). Click again on an overlap to select the next line there. Edit nav of selected line: "
                  "pick two points on the nav line, add a vertex between them and drag it; the swath follows. Save writes <file>.navedit.json.")

    # ------------------------------------------------------------------ helpers
    def _log(self, text: str):
        self.log.configure(state="normal")
        self.log.insert("end", text if text.endswith("\n") else text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def apply_settings_strings(self, d: dict) -> None:
        """Put settings (as :func:`filemanager.settings_to_strings` gives them) into the settings panel."""
        for k, var in self.v.items():
            if k in d:
                var.set(d[k])
        if "freq" in d:
            self.freq.set(d["freq"] if d["freq"] in FREQ_CHOICES else "High frequency")
        for k, var in (("heading_constraint", self.heading_constraint), ("egn_robust", self.egn_robust), ("fast_preview", self.fast_preview),
                       ("bottom_use_header", self.bottom_use_header), ("use_saved_bottom", self.use_saved_bottom)):
            if k in d:
                var.set(bool(d[k]))

    def open_folder_of(self, folder: str) -> None:
        if os.path.isdir(folder):
            open_path(folder)

    def _settings(self, quiet: bool = False) -> Optional["V.Settings"]:
        try:
            d = {k: var.get() for k, var in self.v.items()}
            d["freq"] = FREQ_CHOICES.get(self.freq.get(), "high")
            d["heading_constraint"] = self.heading_constraint.get()
            d["egn_robust"] = self.egn_robust.get()
            d["fast_preview"] = self.fast_preview.get()
            d["bottom_use_header"] = self.bottom_use_header.get()
            d["use_saved_bottom"] = self.use_saved_bottom.get()
            return V.Settings.from_strings(d)
        except ValueError as e:
            if not quiet:
                self._log(f"Check the settings: {e}")
                self.status.set(f"Check the settings: {e}")
            return None

    def _done(self) -> Tuple[List[V.LineData], List[str]]:
        """Lines that are processed *and* ticked, in explorer order."""
        paths = [p for p in self.paths if p in self.results and self.checked.get(p, True)]
        return [self.results[p] for p in paths], paths

    def _selected_index(self) -> Optional[int]:
        _, paths = self._done()
        return paths.index(self.selected) if self.selected in paths else None

    def _files_under(self, iid: str) -> List[str]:
        if self.kind.get(iid) == "file":
            return [iid]
        out: List[str] = []
        for c in self.children.get(iid, []):
            out.extend(self._files_under(c))
        return out

    def _tag(self, p: str) -> str:
        """Row style: bold once processed, grey while raw, orange while queued/processing, red on error."""
        st = self.state.get(p)
        if st in ("queued", "processing"):
            return "busy"
        if st == "error":
            return "error"
        return "done" if p in self.results else "raw"

    def _row_values(self, iid: str):
        if self.kind.get(iid) in ("dir", "layer"):
            st = folder_state([self.checked.get(f, True) for f in self._files_under(iid)])
            return (GLYPH[st], "", "")
        return (GLYPH[bool(self.checked.get(iid, True))], self.stream_text.get(iid, ""), self.status_text.get(iid, ""))

    def _refresh_rows(self):
        for iid in self.kind:
            if self.tree.exists(iid):
                self.tree.item(iid, values=self._row_values(iid))

    def _set_status(self, path: str, text: str, stream: Optional[str] = None):
        self.status_text[path] = text
        if stream is not None:
            self.stream_text[path] = stream
        self.files_ui.refresh_soon()
        if self.tree.exists(path):
            self.tree.item(path, values=self._row_values(path))
            if self.kind.get(path) == "file":
                self.tree.item(path, tags=(self._tag(path),))

    def _ticked(self) -> List[str]:
        return [p for p in self.paths if self.checked.get(p, True)]

    # ------------------------------------------------------------------ importing (files stay raw until processed)
    def import_files(self):
        from tkinter import filedialog

        fs = filedialog.askopenfilenames(title="Import side scan files (select one or many)",
                                         filetypes=[("Side scan files", "*.jsf *.xtf"), ("All files", "*.*")])
        if fs:
            self.ask_import(list(fs))

    def _browse_nav_file(self):
        from tkinter import filedialog

        fs = filedialog.askopenfilenames(title="Navigation log(s): USBL / vessel position files (CSV, text, NMEA)",
                                         filetypes=[("Navigation logs", "*.csv *.txt *.log *.nav *.dat *.gga *.nmea"), ("All files", "*.*")])
        if fs:
            self.v["nav_file"].set(";".join(fs))
            self.v["position_source"].set("navigation file")

    def ask_import(self, paths: List[str]):
        """The import options window (channel, heading source, position source, process after import), then the import."""
        if self.import_ask.get():
            PN.import_options_dialog(self, paths, self.import_paths)
        else:
            self.import_paths(paths)

    def import_folder(self):
        from tkinter import filedialog

        d = filedialog.askdirectory(title="Import every JSF / XTF file in a folder (sub-folders included)")
        if not d:
            return
        files = [os.path.join(d, f) for f in list_sonar_files(d, max_depth=4)]
        if not files:
            self._log(f"No .jsf or .xtf files found in {d}.")
            self.status.set("No JSF/XTF files found in that folder.")
            return
        self.ask_import(files)

    def import_paths(self, paths: List[str]):
        """Add files to the Sidescan File layer. With a project open each file is first converted into the project (a lossless
        container, the original is not touched); without one the original files are only linked. Processing is separate."""
        if self.project is None:
            self._add_paths(paths)
            return
        todo = sorted({os.path.abspath(p) for p in paths}, key=lambda x: x.lower())
        gen, project = self.gen, self.project
        self._log(f"Converting {len(todo)} file(s) into the project {project.name} (lossless, checked against the original)…")

        def work():
            done = []
            for p in todo:
                if gen != self.gen:
                    return
                t0 = time.time()
                try:
                    c = project.ingest(p, progress=lambda s_: self.q.put((gen, "status", s_)))
                    done.append(c)
                    self.q.put((gen, "log", f"{os.path.basename(p)}: {os.path.getsize(p) / 1e6:.0f} MB -> {os.path.getsize(c) / 1e6:.0f} MB "
                                            f"in the project ({time.time() - t0:.0f} s)"))
                except Exception as e:  # noqa: BLE001
                    self.q.put((gen, "log", f"{os.path.basename(p)}: not converted ({type(e).__name__}: {e})"))
            self.q.put((gen, "imported", done))

        threading.Thread(target=work, daemon=True).start()

    def _add_paths(self, paths: List[str]):
        new = []
        have = set(self.paths)
        for p in sorted({os.path.abspath(p) for p in paths}, key=lambda x: x.lower()):
            if p not in have:
                new.append(p)
        if not new:
            self._log("Those files are already in the list.")
            return
        for p in new:
            self.paths.append(p)
            self.checked[p] = True
            self.kind[p] = "file"
            self.children[LAYER].append(p)
            self.tree.insert(LAYER, "end", iid=p, text=os.path.basename(p), values=("", "", ""), tags=("raw",))
            self._set_status(p, "reading…")
            self.contacts_ui.load(p)
        self._refresh_rows()
        self.canvas.itemconfig(self.hint, state="hidden")
        self._log(f"Imported {len(new)} file(s) as raw data. Right-click a file or press 'Process…' to run the navigation filter and "
                  "build its mosaic." + (" Auto-processing is on." if self.auto_process.get() else ""))
        self._scan(new)
        if self.auto_process.get():
            self.enqueue(new)

    load_paths = import_paths  # older name

    def _scan(self, paths: List[str]):
        gen, prev = self.gen, self.scanner

        def work():
            if prev is not None:
                prev.join()
            for p in paths:
                if gen != self.gen:
                    return
                try:
                    self.q.put((gen, "raw", p, V.scan_raw(p)))
                except Exception as e:  # noqa: BLE001
                    self.q.put((gen, "rawerror", p, f"{type(e).__name__}: {e}"))

        self.scanner = threading.Thread(target=work, daemon=True)
        self.scanner.start()

    # ------------------------------------------------------------------ project folder
    def project_dialog(self):
        from tkinter import filedialog

        d = filedialog.askdirectory(title="Project folder (an existing project, or an empty folder to start one)")
        if d:
            self.open_project(d)

    def open_project(self, folder: str):
        """Work in a project folder: files are converted into it on import, and its cache and sidecars live there. Whatever
        the project already holds is listed."""
        if self.project is not None:
            self.close_project()
        try:
            self.project = PJ.Project.open(folder)
        except OSError as e:
            self._log(f"Cannot use {folder} as a project folder: {e}")
            return
        CA.set_default(self.project.cache())
        have = self.project.containers()
        self._log(f"Project {self.project.name}: {len(have)} line(s). New files are converted into {self.project.data_dir}; "
                  "the originals are not changed.")
        self.root.title(f"Side Scan Sonar Toolkit - project {self.project.name}")
        if have:
            self._add_paths(have)

    def close_project(self):
        if self.project is None:
            return
        self.stop()
        self.remove_paths(list(self.paths))
        self._log(f"Project {self.project.name} closed. Files are linked from where they are again.")
        self.project = None
        CA.set_default(self._global_cache)
        self.root.title("Side Scan Sonar Toolkit")

    def project_info(self):
        c = CA.default()
        lines = [f"Cache folder: {c.folder}", f"Cache: {c.size() / 1e6:.0f} MB in {len(c.entries())} entries (limit {c.limit / 1e9:.0f} GB)"]
        if self.project is not None:
            u = self.project.usage()
            lines.insert(0, f"Project {self.project.folder}: {u['containers']} line(s), {u['data_bytes'] / 1e6:.0f} MB of data")
        else:
            lines.insert(0, "No project open: the original files are linked, and their bottom track / nav edit files sit beside them.")
        self._log("\n".join(lines))
        self.status.set(lines[0])

    def clear_cache(self):
        c = CA.default()
        n = len(c.entries())
        mb = c.size() / 1e6
        c.clear()
        self._log(f"Cleared the processing cache ({n} entries, {mb:.0f} MB). Files are processed again the next time they are opened.")

    def remove_paths(self, paths: List[str]):
        if self.mc.editing and self.mc.state.line.path in paths and not self.finish_nav_edit():
            return
        for p in paths:
            if self.state.get(p) in ("queued", "processing"):
                self.state[p] = None
            for d in (self.results, self.raws, self.checked, self.state, self.stream_text, self.status_text, self.kind):
                d.pop(p, None)
            if p in self.paths:
                self.paths.remove(p)
            if p in self.children[LAYER]:
                self.children[LAYER].remove(p)
            if self.tree.exists(p):
                self.tree.delete(p)
            self._raw_xy = {k: v for k, v in self._raw_xy.items() if k[0] != p}
            self.contacts_ui.forget(p)
        if self.selected in paths:
            self.selected = None
        self._refresh_rows()
        self._update_props()
        self.files_ui.refresh_soon()
        self.request_redraw()

    def remove_selected(self):
        if self.selected:
            self.remove_paths([self.selected])

    def remove_all(self):
        self.stop()
        self.remove_paths(list(self.paths))

    # ------------------------------------------------------------------ processing (manual; auto-processing is an option)
    def reprocess(self):
        """Process every ticked file now with the current settings."""
        self.process_paths(self._ticked())

    def process_paths(self, paths: List[str]):
        if not self.finish_nav_edit():
            return
        paths = [p for p in paths if p in self.kind and self.state.get(p) not in ("queued", "processing")]
        if not paths:
            self._log("Nothing to process: tick the files you want, or right-click one.")
            return
        self.enqueue(paths, force=True)

    def stop(self):
        self.gen += 1  # a running worker drops out after its current line
        for p, st in list(self.state.items()):
            if st in ("queued", "processing"):
                self.state[p] = "done" if p in self.results else None
                if p in self.kind:
                    self._set_status(p, "stopped" if p not in self.results else self.status_text.get(p, ""))
        self.n_done = self.n_batch = 0
        if self.scanner is not None and self.scanner.is_alive():  # re-read what was not scanned yet
            todo = [p for p in self.paths if p not in self.raws and self.state.get(p) != "error"]
            if todo:
                self._scan(todo)

    def enqueue(self, paths: List[str], force: bool = False):
        busy = ("queued", "processing") if force else ("queued", "processing", "done")
        paths = [p for p in paths if self.state.get(p) not in busy and (force or p not in self.results)]
        if not paths:
            return
        st = self._settings()
        if st is None:
            return
        for p in paths:
            self.state[p] = "queued"
            self._set_status(p, "queued")
        self.n_batch += len(paths)
        self.progress.configure(maximum=max(1, self.n_batch), value=self.n_done)
        self.status.set(f"Processing {self.n_batch - self.n_done} line(s)…")
        gen, prev = self.gen, self.worker

        def work():
            if prev is not None:
                prev.join()
            for p in paths:
                if gen != self.gen:
                    return
                self.q.put((gen, "state", p, "processing", "processing…"))
                try:
                    ln = V.process_line(p, st, progress=lambda s: self.q.put((gen, "log", s)), zone=self.zone_ref)
                    self.q.put((gen, "line", p, ln))
                except Exception as e:  # noqa: BLE001
                    self.q.put((gen, "error", p, f"{type(e).__name__}: {e}"))
            self.q.put((gen, "finished"))

        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[1]
                if msg[0] != self.gen and kind not in ("export_log", "export_done"):
                    continue
                if kind == "log":
                    self._log(msg[2])
                elif kind == "status":
                    self.status.set(msg[2])
                elif kind == "imported":
                    if msg[2]:
                        self._add_paths(msg[2])
                elif kind == "raw":
                    p, raw = msg[2], msg[3]
                    if p not in self.kind:
                        continue
                    self.raws[p] = raw
                    if self.zone_ref is None and raw.lat.size:
                        _, _, self.zone_ref, self.north_ref = V.raw_xy(raw)
                    k = "/".join(f"{v['freq_hz'] / 1000:.0f}" for _, v in sorted(raw.streams.items()) if v["freq_hz"])
                    if p not in self.results:
                        self._set_status(p, f"raw, {raw.n_pings} pings", (k + " kHz") if k else "")
                    if not self.user_moved and not self._done()[0]:
                        self._zoom_everything()
                    if p == self.selected:
                        self._update_props()
                    self.request_redraw()
                elif kind == "rawerror":
                    self.state[msg[2]] = "error"
                    self._set_status(msg[2], "cannot read")
                    self._log(f"{os.path.basename(msg[2])}: {msg[3]}")
                elif kind == "state":
                    self.state[msg[2]] = msg[3]
                    self._set_status(msg[2], msg[4])
                    if msg[3] is None:  # skipped: not counted
                        self.n_batch -= 1
                        self.progress.configure(maximum=max(1, self.n_batch))
                elif kind == "line":
                    p, ln = msg[2], msg[3]
                    if p not in self.kind:
                        continue
                    self.results[p] = ln
                    self.state[p] = "done"
                    self.zone_ref = self.zone_ref or ln.zone
                    self.north_ref = ln.north if self.north_ref is None else self.north_ref
                    self.n_done += 1
                    self.progress.configure(value=self.n_done)
                    self._set_status(p, f"{ln.shape[1]}x{ln.shape[0]} @ {ln.pixel_m:.2f} m", SN.display(ln.stream))
                    if ln.nav_text:
                        self._log(f"  nav: {ln.nav_text}")
                    if not self.user_moved:
                        self._zoom_everything()
                    if self.selected is None:
                        self._select(p)
                    elif p == self.selected:
                        self._update_props()
                    self.request_redraw()
                elif kind == "error":
                    p = msg[2]
                    self.state[p] = "error"
                    self.n_done += 1
                    self.progress.configure(value=self.n_done)
                    self._set_status(p, "error - see messages")
                    self._log(f"{os.path.basename(p)}: {msg[3]}")
                elif kind == "finished":
                    self.status.set(f"{len(self.results)} file(s) processed of {len(self.paths)} imported, {len(self._ticked())} ticked.")
                elif kind == "export_log":
                    self._log(msg[2])
                elif kind == "export_done":
                    self._export_finished(msg[2], msg[3], msg[4])
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    # ------------------------------------------------------------------ explorer interaction
    def _tree_click(self, e):
        if self.tree.identify_region(e.x, e.y) != "cell" or self.tree.identify_column(e.x) != "#1":
            return
        item = self.tree.identify_row(e.y)
        if item:
            self._toggle(item)

    def _toggle(self, item: str):
        files = self._files_under(item)
        if not files:
            return
        new = not all(self.checked.get(f, True) for f in files)
        for f in files:
            self.checked[f] = new
        self._refresh_rows()
        if new and self.auto_process.get():
            self.enqueue([f for f in files if f not in self.results])
        self.request_redraw()

    def _set_all(self, value: bool):
        for p in self.paths:
            self.checked[p] = value
        self._refresh_rows()
        if value and self.auto_process.get():
            self.enqueue([p for p in self.paths if p not in self.results])
        self.request_redraw()

    def _tree_double(self, e):
        if self.tree.identify_region(e.x, e.y) == "tree" or self.tree.identify_column(e.x) != "#1":
            item = self.tree.identify_row(e.y)
            if item and self.kind.get(item) == "file":
                self._select(item, from_tree=True)
                self.open_waterfall()

    def _tree_popup(self, e):
        item = self.tree.identify_row(e.y)
        if item and self.kind.get(item) == "file":
            self.tree.selection_set(item)
            self.popup.tk_popup(e.x_root, e.y_root)
        elif item == LAYER or not item:  # right-click on the layer (or empty space): Import…
            self.layer_popup.tk_popup(e.x_root, e.y_root)

    def on_tree_select(self, _e=None):
        sel = self.tree.selection()
        if sel and self.kind.get(sel[0]) == "file":
            self._select(sel[0], from_tree=True)

    def _select(self, path: str, from_tree: bool = False):
        if self.mc.editing and path != self.mc.state.line.path:
            if not self.finish_nav_edit():  # cancelled: stay with the line being edited
                if from_tree and self.mc.state.line.path in self.kind:
                    self.tree.selection_set(self.mc.state.line.path)
                return
        self.selected = path
        if not from_tree and path in self.kind:
            self.tree.selection_set(path)
            self.tree.see(path)
        self._update_props()
        self.files_ui.refresh_soon()
        self.request_redraw()

    def _update_props(self):
        self.panel.refresh()

    # ------------------------------------------------------------------ map
    def _size(self) -> Tuple[int, int]:
        return max(200, self.canvas.winfo_width()), max(150, self.canvas.winfo_height())

    def request_redraw(self):
        if self._redraw_pending:
            return
        self._redraw_pending = True
        self.root.after_idle(self._redraw)

    def _smooth_changed(self) -> None:
        """View > Smooth image when zoomed in: the map and every open waterfall are drawn again."""
        self.request_redraw()
        for w in list(self.windows):
            if getattr(w, "alive", False) and getattr(w, "wd", None) is not None:
                try:
                    w.redraw()
                except Exception:  # noqa: BLE001  (a window that is closing)
                    pass

    def _redraw(self):
        self._redraw_pending = False
        self.view.smooth = bool(self.smooth_zoom.get())
        from PIL import ImageTk

        w, h = self._size()
        lines, _ = self._done()
        raws, _ = self._raw_tracks()
        if not lines and not raws:
            self.canvas.itemconfig(self.img_item, image="")
            self.contacts_ui.place_map()
            self.export_ui.place()
            return
        im = self.mc.render(lines, self._selected_index(), w, h, tracks=self.show_tracks.get(),
                            labels=self.show_labels.get(), grid=self.show_grid.get(), raw=raws,
                            swath=self.show_swath.get())
        self._photo = ImageTk.PhotoImage(im)
        self.canvas.itemconfig(self.img_item, image=self._photo)
        self._place_xhair()
        self._place_ruler()
        self.contacts_ui.place_map()
        self.export_ui.place()
        if self.mc.editing:
            st = self.mc.state
            self.edit_tool.set(st.mode)
            self.status.set(f"EDIT {st.line.name}: {st.message}   [{st.summary()}; {'UNSAVED' if st.dirty else 'saved'}]")

    def _raw_tracks(self) -> Tuple[List[V.RawTrack], List[str]]:
        """Header tracks of the ticked files that have no mosaic yet (the only picture of a raw file)."""
        out, paths = [], []
        for p in self.paths:
            raw = self.raws.get(p)
            if raw is None or p in self.results or not self.checked.get(p, True) or raw.lat.size == 0:
                continue
            key = (p, self.zone_ref)
            if key not in self._raw_xy:
                self._raw_xy[key] = V.raw_xy(raw, self.zone_ref, self.north_ref)
            E, N = self._raw_xy[key][:2]
            out.append(V.RawTrack(raw.name, E, N, selected=(p == self.selected)))
            paths.append(p)
        return out, paths

    def _zoom_everything(self):
        lines, _ = self._done()
        raws, _ = self._raw_tracks()
        if lines or raws:
            w, h = self._size()
            self.view.fit(lines, w, h, raw=raws)

    def zoom_all(self):
        self._zoom_everything()
        self.user_moved = False
        self.request_redraw()

    def zoom_selected(self):
        ln = self.results.get(self.selected) if self.selected else None
        w, h = self._size()
        if ln is not None:
            self.view.fit([ln], w, h, margin=0.12)
        else:
            raws, paths = self._raw_tracks()
            if self.selected in paths:
                self.view.fit([], w, h, margin=0.12, raw=[raws[paths.index(self.selected)]])
            else:
                self._log("Select a file first.")
                return
        self.user_moved = True
        self.request_redraw()

    def _press(self, e, pan: bool = False):
        if self.export_ui.picking:
            self.export_ui.press(e.x, e.y)
            return
        w, h = self._size()
        state = getattr(e, "state", 0)
        shift = isinstance(state, int) and bool(state & 0x1)
        self.mc.press(e.x, e.y, w, h, pan=pan or shift)
        if self.mc.editing or self.swipe_on.get():
            self.request_redraw()

    def _drag(self, e):
        if self.export_ui.picking:
            self.export_ui.drag(e.x, e.y)
            return
        w, h = self._size()
        kind = self.mc.drag(e.x, e.y, w, h)
        if kind is None:
            return
        if kind == "pan":
            self.user_moved = True
        elif kind == "vertex" and self.edit_live.get() and self._rebuild_s < 0.6:
            self._schedule_rebuild()
        self.request_redraw()

    def _release(self, e):
        if self.export_ui.picking:
            self.export_ui.release(e.x, e.y)
            return
        w, h = self._size()
        what = self.mc.release(e.x, e.y, w, h)
        if what == "vertex":
            self._rebuild_edit()
        elif what == "edit":
            if self.mc.state.changed:
                self._rebuild_edit()
            else:
                self.request_redraw()
        elif what == "click":
            if self.measure_on.get():
                self.measure_click(e.x, e.y)
            elif self.pick_on.get():
                self.pick_contact_at(e.x, e.y)
            else:
                hit = self.contacts_ui.contact_at_map(e.x, e.y)
                if hit is not None:  # a contact under the pointer: select it (its details show in the Contact tab on the right)
                    self.contacts_ui.select(hit.number)
                    self.status.set(f"{hit.name} ({hit.cls}): {hit.lat:.6f}, {hit.lon:.6f}")
                else:
                    self._select_at(e.x, e.y)

    def _double(self, e):
        if not self.mc.editing and not self.measure_on.get() and not self.pick_on.get():
            hit = self.contacts_ui.contact_at_map(e.x, e.y)
            if hit is not None:  # double-click on a contact: its editor
                self.contacts_ui.select(hit.number)
                self.contacts_ui.edit_selected()
            elif self._select_at(e.x, e.y):
                self.open_waterfall()

    def _map_popup(self, e):
        if self.measure_on.get() and not self.mc.editing:
            self.measure_undo()
            return
        w, h = self._size()
        what = self.mc.right_click(e.x, e.y, w, h)
        if what == "vertex":
            self._rebuild_edit()
        elif what == "popup" and self._select_at(e.x, e.y):
            self.popup.tk_popup(e.x_root, e.y_root)

    def _select_at(self, x, y) -> bool:
        """Select the line under the pointer; clicking again in an overlap cycles through the lines there."""
        if self.mc.editing:
            return False
        lines, paths = self._done()
        w, h = self._size()
        sel = self._selected_index()
        hits = V.hit_lines(lines, self.view, w, h, x, y, top=sel if self.ov_raise.get() else None) if lines else []
        i = ED.pick_next(hits, sel) if hits else (V.hit_line(lines, self.view, w, h, x, y) if lines else None)
        if i is not None:
            self._select(paths[i])
            return True
        raws, rpaths = self._raw_tracks()
        j = V.hit_raw(raws, self.view, w, h, x, y)
        if j is None:
            return False
        self._select(rpaths[j])
        return True

    def _wheel(self, e, delta=None):
        d = delta if delta is not None else e.delta
        w, h = self._size()
        self.mc.wheel(e.x, e.y, w, h, 1 if d > 0 else -1)
        self.user_moved = True
        self.request_redraw()

    def _motion(self, e):
        lines, _ = self._done()
        w, h = self._size()
        if lines:
            self.cursor.set(V.cursor_text(lines, self.view, w, h, e.x, e.y))
        if self._xhair is not None:  # the mouse is here now: the cross that followed a waterfall cursor goes away
            self._xhair = self._xhair_pin = None
            self._place_xhair()
        self._map_cursor_to_windows(e.x, e.y, w, h)
        if self.measure_on.get() and self.ruler.points:
            self._place_ruler((e.x, e.y))

    # ---- measure tool ----
    def measure_toggled(self) -> None:
        if not self.measure_on.get():
            self.measure_clear()
        else:
            if self.pick_on.get():
                self.pick_on.set(False)
                self.pick_toggled()
            self.cursor.set(self.ruler.text())

    def _escape(self, e=None) -> None:
        if self.export_ui.cancel():
            return
        if self.mc.editing:
            self._edit_tool(self.mc.state.mode)
        elif self.measure_on.get():
            self.measure_clear()

    def measure_clear(self) -> None:
        self.ruler.clear()
        self._place_ruler()
        if self.measure_on.get():
            self.cursor.set(self.ruler.text())

    def measure_undo(self) -> None:
        self.ruler.undo()
        self._place_ruler()
        self.cursor.set(self.ruler.text())

    def measure_click(self, x: float, y: float) -> None:
        w, h = self._size()
        E, N = self.view.world(x, y, w, h)
        self.ruler.add(MS.map_point(E, N))
        self._place_ruler()
        self.cursor.set(self.ruler.text())

    def _place_ruler(self, hover: Optional[Tuple[float, float]] = None) -> None:
        """Draw the ruler on the map; ``hover`` (canvas x, y) adds the rubber-band leg to the mouse."""
        if not self.ruler.points:
            self._ruler_items = _draw_ruler(self.canvas, self._ruler_items, [], [])
            return
        w, h = self._size()
        pts = [tuple(float(a) for a in self.view.screen(p.x, p.y, w, h)) for p in self.ruler.points]
        prev = None
        if hover is not None:
            E, N = self.view.world(hover[0], hover[1], w, h)
            prev = MS.map_point(E, N)
        labels = [self.ruler.label(i, prev) for i in range(len(self.ruler.legs(prev)))]
        self._ruler_items = _draw_ruler(self.canvas, self._ruler_items, pts, labels, hover if prev is not None else None)
        if prev is not None:
            self.cursor.set(self.ruler.text(prev))

    # ---- map <-> waterfall cursor link ----
    def link_geometry(self, path: str, wd) -> Optional["XL.LineGeometry"]:
        """The fish track of a line for the cursor link: the processed (edited) track if the line has a mosaic, else the
        ping positions of the waterfall."""
        from . import navedit

        ln = self.results.get(path)
        key = (id(ln), id(getattr(ln, "edits", None)), id(wd) if ln is None else 0)
        hit = self._geoms.get(path)
        if hit is not None and hit[0] == key:
            return hit[1]
        geom = None
        if ln is not None and ln.cache and "base" in ln.cache:
            try:
                geom = XL.LineGeometry.from_fish_track(navedit.apply_to_track(ln.cache["base"], ln.edits))
            except (ValueError, AttributeError):
                geom = None
        if geom is None and wd is not None:
            geom = XL.LineGeometry.from_waterfall(wd, self.zone_ref, self.north_ref)
        self._geoms[path] = (key, geom)
        return geom

    def _linked_windows(self):
        return [w for w in self.windows if getattr(w, "alive", False) and getattr(w, "wd", None) is not None]

    def _map_cursor_to_windows(self, sx: float, sy: float, w: int, h: int) -> None:
        """The mouse is on the map: show its position as a cross in every open waterfall."""
        wins = self._linked_windows()
        if not wins:
            return
        E, N = self.view.world(sx, sy, w, h)
        for win in wins:
            geom = self.link_geometry(win.path, win.wd)
            res = XL.world_to_waterfall(win.wd, geom, E, N) if geom is not None else None
            win.show_link(res)

    def _map_leave(self) -> None:
        for win in self._linked_windows():
            win.show_link(None)

    def waterfall_cursor(self, src, row: float, range_m: float) -> None:
        """The mouse is on a waterfall: show that point as a cross on the map and in the other waterfall windows."""
        geom = self.link_geometry(src.path, src.wd)
        pos = XL.waterfall_to_world(src.wd, geom, row, range_m) if geom is not None else None
        self._xhair = pos
        self._place_xhair()
        for win in self._linked_windows():
            if win is src:
                continue
            g2 = self.link_geometry(win.path, win.wd)
            win.show_link(XL.world_to_waterfall(win.wd, g2, *pos) if (pos is not None and g2 is not None) else None)

    def waterfall_pick(self, src, row: float, range_m: float) -> None:
        """A click on a waterfall: the cross on the map jumps there and stays. The map keeps its zoom; if the point is outside
        the part of the map in view (or near its edge) the map is moved to centre on it."""
        geom = self.link_geometry(src.path, src.wd)
        pos = XL.waterfall_to_world(src.wd, geom, row, range_m) if geom is not None else None
        self._xhair_pin = pos
        if pos is not None:
            w, h = self._size()
            sx, sy = (float(a) for a in self.view.screen(pos[0], pos[1], w, h))
            if not (0.1 * w <= sx <= 0.9 * w and 0.1 * h <= sy <= 0.9 * h):
                self.view.cx, self.view.cy = float(pos[0]), float(pos[1])
                self.user_moved = True
                self.request_redraw()
        self.waterfall_cursor(src, row, range_m)

    def waterfall_cursor_leave(self, src) -> None:
        self._xhair = self._xhair_pin
        self._place_xhair()
        for win in self._linked_windows():
            if win is not src:
                win.show_link(None)

    def _place_xhair(self) -> None:
        if self._xhair is None:
            self._xhair_items = _draw_cross(self.canvas, self._xhair_items, None, None)
            return
        w, h = self._size()
        sx, sy = self.view.screen(self._xhair[0], self._xhair[1], w, h)
        sx, sy = float(sx), float(sy)
        inside = 0 <= sx <= w and 0 <= sy <= h
        # a long cross over the whole map window, so the position can be read against both axes from anywhere
        self._xhair_items = _draw_cross(self.canvas, self._xhair_items, sx if inside else None, sy if inside else None,
                                        extent=(w, h))

    # ------------------------------------------------------------------ waterfall pop-up
    def open_waterfall(self, path: Optional[str] = None) -> Optional["WaterfallWindow"]:
        path = path or self.selected
        if not path:
            self._log("Select a line first.")
            return None
        st = self._settings()
        if st is None:
            return None
        ln = self.results.get(path)
        win = WaterfallWindow(self, path, st, stream=ln.stream if ln else None)
        self.windows.append(win)
        return win

    # ---- pick a contact on the main view ----
    def pick_toggled(self) -> None:
        """The 'Pick contact' tool: a click on a line opens its waterfall at that point, ready to pick the target there."""
        on = bool(self.pick_on.get())
        if on:
            if self.mc.editing:
                self.pick_on.set(False)
                self._log("Finish the navigation edit first; the pick tool needs the map clicks.")
                return
            if self.measure_on.get():
                self.measure_on.set(False)
                self.measure_toggled()
            if self.export_ui.picking:
                self.export_ui.cancel()
            self.status.set("Pick contact: click the object on a line; its waterfall opens there. Click again to pick another.")
        else:
            self.status.set("")
        with contextlib.suppress(Exception):
            self.canvas.configure(cursor="crosshair" if on else "")

    def pick_line_at(self, x: float, y: float) -> Optional[str]:
        """The line to open for a click on the map: the selected line if it is under the pointer, else the topmost line there
        (a processed line by its mosaic, an unprocessed one by its track)."""
        lines, paths = self._done()
        w, h = self._size()
        sel = self._selected_index()
        hits = V.hit_lines(lines, self.view, w, h, x, y) if lines else []
        if hits:
            return paths[sel] if sel in hits else paths[hits[0]]
        raws, rpaths = self._raw_tracks()
        j = V.hit_raw(raws, self.view, w, h, x, y)
        return rpaths[j] if j is not None else None

    def pick_contact_at(self, x: float, y: float) -> bool:
        """A click on the map in the pick tool: select the line under it and open (or bring forward) its waterfall, centred on that
        point and with the Contact tool on. The point is also marked on the map."""
        path = self.pick_line_at(x, y)
        if path is None:
            self.status.set("Pick contact: no line under the pointer.")
            return False
        w, h = self._size()
        E, N = (float(a) for a in self.view.world(x, y, w, h))
        if path != self.selected:
            self._select(path)
        self._xhair = self._xhair_pin = (E, N)
        self._place_xhair()
        win = next((q for q in reversed(self.windows) if isinstance(q, WaterfallWindow) and not q.raw_mode and q.alive and q.path == path), None)
        if win is None:
            win = self.open_waterfall(path)
        else:
            with contextlib.suppress(Exception):
                win.top.deiconify()
                win.top.lift()
                win.top.focus_force()
        if win is None:
            return False
        win.focus_on(E, N)
        return True

    def open_navcheck(self):
        """Process > Heading and track check: heading plot, track with swaths and heading arrows, smoothing, fold report."""
        from .navwindow import NavCheckWindow

        ln = self.results.get(self.selected) if self.selected else None
        if ln is None:
            self._log("Process the file first (right-click it > Process…); the heading and track check works on a processed line.")
            return
        try:
            win = NavCheckWindow(self, ln)
        except ValueError as e:
            self._log(f"Cannot check {ln.name}: {e}")
            return
        self.navchecks = [w for w in getattr(self, "navchecks", []) if w.alive] + [win]

    def line_updated(self, ln: "V.LineData", message: str = "") -> None:
        """A line was rebuilt outside the map (e.g. by the heading and track check): show the new one."""
        self.results[ln.path] = ln
        self._geoms.pop(ln.path, None)
        if message:
            self._log(message)
        self._update_props()
        self.request_redraw()

    def open_bottom_track(self):
        """Right-click a line > Bottom track…: the slant-range waterfall with the tracking tools on top."""
        if not self.selected:
            self._log("Select a line first.")
            return
        st = self._settings()
        if st is None:
            return
        ln = self.results.get(self.selected)
        win = BottomTrackWindow(self, self.selected, st, stream=ln.stream if ln else None)
        self.windows.append(win)

    def bottom_saved(self, path: str):
        self._log(f"bottom track saved for {os.path.basename(path)} - process the line again to use it")

    # ------------------------------------------------------------------ nadir transparency
    def nadir_dialog(self):
        """SonarWiz-style nadir transparency: a strip about the track is made transparent after water-column removal and
        slant-range correction, optionally filled by interpolating between port and starboard."""
        if not self.selected:
            self._log("Select a line first.")
            return
        tk, ttk = self.tk, self.ttk
        path = self.selected
        cur = BT.load_nadir(path) or BT.NadirSetting()
        dlg = tk.Toplevel(self.root)
        dlg.title("Set nadir transparency - " + os.path.basename(path))
        dlg.transient(self.root)
        f = ttk.Frame(dlg, padding=12)
        f.pack(fill="both", expand=True)
        mode = tk.StringVar(value=cur.mode)
        metres = tk.StringVar(value=f"{cur.value:g}" if cur.mode == "metres" else "0")
        pct = tk.StringVar(value=f"{cur.value:g}" if cur.mode == "percent" else "100")
        fill = tk.BooleanVar(value=cur.fill)
        also = tk.BooleanVar(value=False)
        ttk.Label(f, wraplength=420, justify="left", foreground="#555",
                  text="Makes a strip about the nadir transparent. It is applied after water-column removal and slant-range correction. "
                       "Useful when another line gives a better view of the nadir. 0 = no strip.").grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
        ttk.Radiobutton(f, text="Transparent nadir range (metres)", value="metres", variable=mode).grid(row=1, column=0, sticky="w")
        ttk.Entry(f, textvariable=metres, width=8).grid(row=1, column=1, padx=6)
        ttk.Radiobutton(f, text="Transparent nadir range, percent of sonar altitude", value="percent", variable=mode).grid(row=2, column=0, sticky="w")
        ttk.Entry(f, textvariable=pct, width=8).grid(row=2, column=1, padx=6)
        ttk.Checkbutton(f, text="Fill the strip by interpolating between port and starboard (no gap)", variable=fill).grid(row=3, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Checkbutton(f, text="Apply to all ticked lines", variable=also).grid(row=4, column=0, columnspan=3, sticky="w")
        msg = tk.StringVar(value="")
        ttk.Label(f, textvariable=msg, foreground="#b00").grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))

        def ok(reprocess):
            try:
                nd = BT.NadirSetting(mode.get(), float(metres.get() if mode.get() == "metres" else pct.get()), bool(fill.get())).validate()
            except ValueError as e:
                msg.set(str(e))
                return
            targets = [path] + ([p for p in self._ticked() if p != path] if also.get() else [])
            for p in targets:
                BT.save_nadir(p, nd)
            self._log("nadir transparency " + (f"{nd.value:g} {'m' if nd.mode == 'metres' else '% of altitude'}" + (", filled" if nd.fill else "") if nd.active else "off")
                      + f" for {len(targets)} line(s)")
            dlg.destroy()
            if reprocess:
                self.enqueue(targets, force=True)

        bb = ttk.Frame(f)
        bb.grid(row=6, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(bb, text="Save and reprocess", command=lambda: ok(True)).pack(side="left", padx=3)
        ttk.Button(bb, text="Save", command=lambda: ok(False)).pack(side="left", padx=3)
        ttk.Button(bb, text="Cancel", command=dlg.destroy).pack(side="left", padx=3)

    # ------------------------------------------------------------------ waterfall annotation / range lines
    def set_annotation(self, opts: "AN.AnnotationOptions") -> None:
        """Keep and save the annotation options, and update every open waterfall window."""
        self.annot = opts.validate()
        self.palettes.set_annotation(self.annot.to_dict())
        for w in list(self.windows):
            if getattr(w, "alive", False) and hasattr(w, "sync_annotation"):
                w.sync_annotation()

    def annotation_dialog(self, parent=None):
        """Annotation / display options of the waterfall windows: range lines, annotation rows and what they say."""
        tk, ttk = self.tk, self.ttk
        from tkinter import colorchooser

        a = self.annot
        dlg = tk.Toplevel(parent or self.root)
        dlg.title("Annotation / display options")
        dlg.transient(parent or self.root)
        f = ttk.Frame(dlg, padding=10)
        f.pack(fill="both", expand=True)
        v_en = tk.BooleanVar(value=a.enabled)
        v_fields = {k: tk.BooleanVar(value=(k in a.fields)) for k in AN.FIELDS}
        v_mode = tk.StringVar(value=a.mode)
        v_ip, v_is, v_id = tk.StringVar(value=str(a.interval_pings)), tk.StringVar(value=f"{a.interval_s:g}"), tk.StringVar(value=f"{a.interval_dist:g}")
        v_hor, v_rng = tk.BooleanVar(value=a.horizontal), tk.BooleanVar(value=a.range_lines)
        v_si = tk.StringVar(value=f"{a.scale_interval:g}")
        v_style, v_units = tk.StringVar(value=a.style), tk.StringVar(value=a.units)
        v_opaque, v_bot = tk.BooleanVar(value=a.opaque_text), tk.BooleanVar(value=a.draw_bottom)
        color = [a.color]
        msg = tk.StringVar(value="")

        left = ttk.LabelFrame(f, text="Annotate with", padding=6)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        ttk.Checkbutton(left, text="Enable annotations", variable=v_en).grid(row=0, column=0, sticky="w", pady=(0, 4))
        for i, k in enumerate(AN.FIELDS):
            ttk.Checkbutton(left, text=AN.FIELD_LABELS[k], variable=v_fields[k]).grid(row=1 + i, column=0, sticky="w")

        mid = ttk.LabelFrame(f, text="Annotate", padding=6)
        mid.grid(row=0, column=1, sticky="nsew", padx=(0, 8))
        for r, (mode, var, unit) in enumerate((("pings", v_ip, "pings"), ("time", v_is, "s"), ("distance", v_id, None))):
            ttk.Radiobutton(mid, text=AN.MODE_LABELS[mode].split(" (")[0], value=mode, variable=v_mode).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(mid, textvariable=var, width=8).grid(row=r, column=1, padx=4)
            ttk.Label(mid, text=unit or v_units.get()).grid(row=r, column=2, sticky="w")
        ttk.Label(mid, text="Distance is along the line, from the median ping spacing.", foreground="#777", wraplength=210,
                  justify="left").grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 0))

        right = ttk.LabelFrame(f, text="Lines and appearance", padding=6)
        right.grid(row=0, column=2, sticky="nsew")
        ttk.Checkbutton(right, text="Draw range (scale) lines", variable=v_rng).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(right, text="Scale line interval").grid(row=1, column=0, sticky="w", pady=2)
        ttk.Entry(right, textvariable=v_si, width=8).grid(row=1, column=1, padx=4)
        ttk.Combobox(right, textvariable=v_units, state="readonly", width=4, values=list(AN.UNITS)).grid(row=1, column=2)
        ttk.Checkbutton(right, text="Horizontal line and range labels at each annotation", variable=v_hor).grid(row=2, column=0, columnspan=3, sticky="w")
        for i, st_ in enumerate(AN.STYLES):
            ttk.Radiobutton(right, text=AN.STYLE_LABELS[st_], value=st_, variable=v_style).grid(row=3 + i, column=0, columnspan=3, sticky="w")
        ttk.Checkbutton(right, text="Opaque text background", variable=v_opaque).grid(row=6, column=0, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Checkbutton(right, text="Draw the bottom track (slant range view)", variable=v_bot).grid(row=7, column=0, columnspan=3, sticky="w")
        sw = tk.Label(right, width=4, bg=color[0], relief="sunken")
        sw.grid(row=8, column=0, sticky="w", pady=(8, 0))

        def pick():
            rgb, hx = colorchooser.askcolor(color=color[0], parent=dlg, title="Line and text colour")
            if hx:
                color[0] = hx
                sw.configure(bg=hx)

        ttk.Button(right, text="Line and text colour…", command=pick).grid(row=8, column=1, columnspan=2, sticky="w", pady=(8, 0), padx=4)
        ttk.Label(f, textvariable=msg, foreground="#b00").grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))

        def collect():
            try:
                return AN.AnnotationOptions(
                    enabled=bool(v_en.get()), fields=tuple(k for k in AN.FIELDS if v_fields[k].get()), mode=v_mode.get(),
                    interval_pings=int(float(v_ip.get())), interval_s=float(v_is.get()), interval_dist=float(v_id.get()),
                    horizontal=bool(v_hor.get()), range_lines=bool(v_rng.get()), scale_interval=float(v_si.get()),
                    style=v_style.get(), units=v_units.get(), opaque_text=bool(v_opaque.get()), color=color[0],
                    draw_bottom=bool(v_bot.get())).validate()
            except ValueError as e:
                msg.set(str(e))
                return None

        def apply():
            o = collect()
            if o is not None:
                msg.set("")
                self.set_annotation(o)
            return o

        def ok():
            if apply() is not None:
                dlg.destroy()

        def reset():
            self.set_annotation(AN.AnnotationOptions())
            dlg.destroy()

        bb = ttk.Frame(f)
        bb.grid(row=2, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(bb, text="Defaults", command=reset).pack(side="left", padx=3)
        ttk.Button(bb, text="Apply", command=apply).pack(side="left", padx=3)
        ttk.Button(bb, text="OK", command=ok).pack(side="left", padx=3)
        ttk.Button(bb, text="Cancel", command=dlg.destroy).pack(side="left", padx=3)

    # ------------------------------------------------------------------ background colours
    def background_dialog(self):
        """One background colour for the main view and every waterfall window (they stay in sync)."""
        tk, ttk = self.tk, self.ttk
        from tkinter import colorchooser

        dlg = tk.Toplevel(self.root)
        dlg.title("Background colour")
        dlg.transient(self.root)
        f = ttk.Frame(dlg, padding=12)
        f.pack(fill="both", expand=True)
        ttk.Label(f, text="Background of the main view and the waterfall windows\n(the no-data area and the margins)").grid(row=0, column=0, columnspan=3, sticky="w")
        sw = tk.Label(f, width=8, bg=self.palettes.background(), relief="sunken")
        sw.grid(row=1, column=0, pady=8, sticky="w")

        def set_to(hx):
            self.palettes.set_background(hx)
            sw.configure(bg=hx)
            self.apply_backgrounds()

        def pick():
            rgb, hx = colorchooser.askcolor(color=self.palettes.background(), parent=dlg, title="Background colour")
            if hx:
                set_to(hx)

        ttk.Button(f, text="Choose…", command=pick).grid(row=1, column=1, padx=8)
        bb = ttk.Frame(f)
        bb.grid(row=2, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(bb, text="Reset to default", command=lambda: set_to(self.palettes.PREF_DEFAULTS["map_bg"])).pack(side="left", padx=3)
        ttk.Button(bb, text="Close", command=dlg.destroy).pack(side="left", padx=3)

    def apply_backgrounds(self):
        hx = self.palettes.background()
        self.mc.bg = V.hex_to_rgb(hx)
        self.canvas.configure(bg=hx)
        self.request_redraw()
        for w in list(self.windows):
            if getattr(w, "alive", False):
                w.apply_background()

    # ------------------------------------------------------------------ overlap / swipe
    # ---- colour scale ----
    def apply_color_scale(self, scale, save: bool = True):
        """Use ``scale`` for the map (and new waterfalls); ``save`` remembers it for the next session."""
        self.mc.set_color_scale(scale, self.palettes.lut(scale))
        if scale.palette != self.palette_var.get():
            self.palette_var.set(scale.palette)
        if save:
            self.palettes.save_scale(scale)
        for w in list(self.windows):
            with contextlib.suppress(Exception):
                w.palette_changed()
        panel = getattr(self, "panel", None)
        if panel is not None:
            with contextlib.suppress(Exception):
                panel.refresh_display()
        self.request_redraw()

    def waterfall_range_changed(self, source, lo: float, hi: float) -> None:
        """A waterfall's black / white sliders moved: that dB range becomes the manual range of the colour scale. The map and the
        other waterfalls follow; ``source`` already shows it."""
        if not hi > lo:
            return
        sc = PAL.ColorScale(**(self.mc.scale or PAL.ColorScale()).to_dict())
        sc.mode, sc.vmin, sc.vmax = "manual", float(lo), float(hi)
        self.mc.set_color_scale(sc, self.palettes.lut(sc))
        self.palettes.save_scale(sc)
        for w in list(self.windows):
            if w is not source:
                with contextlib.suppress(Exception):
                    w.sync_scale()
        panel = getattr(self, "panel", None)
        if panel is not None:
            with contextlib.suppress(Exception):
                panel.refresh_display()
        self.request_redraw()

    def set_palette_name(self, name: str) -> None:
        sc = PAL.ColorScale(**(self.mc.scale or PAL.ColorScale()).to_dict())
        sc.palette = name
        self.apply_color_scale(sc)

    def _palette_picked(self):
        sc = PAL.ColorScale(**(self.mc.scale or PAL.ColorScale()).to_dict())
        sc.palette = self.palette_var.get()
        self.apply_color_scale(sc)

    def refresh_palette_list(self):
        with contextlib.suppress(Exception):
            self.palette_box.configure(values=self.palettes.names())

    def color_scale_dialog(self):
        from .palette_dialogs import ScaleDialog

        lines, _ = self._done()
        ScaleDialog(self, lines)
        with contextlib.suppress(Exception):
            self.palette_box.configure(values=self.palettes.names())

    def _ov_changed(self):
        self.mc.set_mode(self.ov_mode.get())
        self.mc.set_opacity(self.ov_opacity.get())
        self.ov_text.set(f"{self.ov_opacity.get():.0f} %")
        self.mc.raise_selected = bool(self.ov_raise.get())
        want = self.swipe_orient.get()
        self.mc.swipe_auto = want == "auto"
        if not self.mc.swipe_auto and want != self.mc.swipe_orient:
            self.mc.swipe_pos = None
            self.mc.swipe_orient = want
        self.mc.swipe_on = bool(self.swipe_on.get())
        if self.mc.swipe_on and self._selected_index() is None:
            self._log("Swipe works on the selected line: click a line first.")
        self.request_redraw()

    # ------------------------------------------------------------------ nav editing in the map
    def toggle_nav_edit(self):
        if self.mc.editing:
            self.finish_nav_edit()
        else:
            self.start_nav_edit()

    def start_nav_edit(self):
        if self.mc.editing:
            return
        ln = self.results.get(self.selected) if self.selected else None
        if ln is None:
            self._log("Process the file first (right-click it > Process…); nav editing works on a processed line.")
            return
        try:
            self.mc.begin_edit(ln)
        except ValueError as e:
            self._log(f"Cannot edit {ln.name}: {e}")
            return
        if self.pick_on.get():
            self.pick_on.set(False)
            self.pick_toggled()
        self.edit_bar.pack(fill="x", before=self.paned)
        self.edit_btn.configure(text="Finish nav edit")
        self.canvas.focus_set()
        self.zoom_selected()
        self._log(f"Editing the navigation of {ln.name}: 1) pick two points on the yellow nav line, 2) click between them to add a "
                  "vertex, 3) drag the vertex; the swath follows, 4) heading: drag the arrow at a vertex to turn the swath. Save writes them to disk; Done asks whether to save; Discard drops the changes.")

    def finish_nav_edit(self, save: Optional[bool] = None) -> bool:
        """Leave edit mode. ``save`` None asks if there are unsaved changes; False discards them; True saves them."""
        if not self.mc.editing:
            return True
        st = self.mc.state
        if st.dirty:
            if save is None:
                from tkinter import messagebox

                ans = messagebox.askyesnocancel("Nav edit", f"Save the navigation changes of {st.line.name}?")
                if ans is None:
                    return False
                save = bool(ans)
            if save:
                self._edit_save()
        path = st.line.path
        keep = not (st.dirty and save is False)
        self.results[path] = self.mc.end_edit(keep)
        self.edit_bar.pack_forget()
        self.edit_btn.configure(text="Edit nav of selected line")
        self.status.set("")
        self._update_props()
        self.request_redraw()
        return True

    def _edit_tool_changed(self):
        self._edit_tool(self.edit_tool.get())

    def _edit_tool(self, mode: str):
        if self.mc.editing:
            self.mc.state.set_mode(mode)
            self.request_redraw()

    def _edit_undo(self):
        if self.mc.editing:
            self.mc.state.undo()
            self._rebuild_edit()

    def _edit_clear(self):
        if self.mc.editing:
            self.mc.state.reset_active()
            self._rebuild_edit()

    def _edit_delete_segment(self):
        if self.mc.editing:
            self.mc.state.delete_active()
            self._rebuild_edit()

    def _edit_save(self):
        if not self.mc.editing:
            return
        try:
            side = self.mc.save()
        except OSError as e:
            self._log(f"Could not save the nav edits: {e}")
            return
        st = self.mc.state
        self.results[st.line.path] = st.line
        self._log(f"{st.line.name}: nav edits saved ({st.summary()}) -> {os.path.basename(side)}")
        self._update_props()
        self.request_redraw()

    def _rebuild_edit(self):
        """Re-render the edited line from its cached pings and show it."""
        import time as _t

        if self._rebuild_job is not None:
            self.root.after_cancel(self._rebuild_job)
            self._rebuild_job = None
        if not self.mc.editing:
            return
        t0 = _t.time()
        try:
            ln = self.mc.rebuild()
            self.results[ln.path] = ln
        except Exception as e:  # reported, the editor stays usable
            self.mc.state.message = f"Could not re-render: {e}"
        self._rebuild_s = _t.time() - t0
        self.request_redraw()

    def _schedule_rebuild(self):
        if self._rebuild_job is None:
            self._rebuild_job = self.root.after(max(30, int(self._rebuild_s * 1000)), self._rebuild_edit)

    # ------------------------------------------------------------------ export / QC
    def _out_dir(self, path: str) -> str:
        d = os.path.join(os.path.dirname(path), "sidescan_output")
        os.makedirs(d, exist_ok=True)
        return d

    def export_selected(self):
        """Export the selected line: pixel size, colours, bit depth, background, crop and destination in one dialog."""
        self.export_ui.single_dialog()

    def merge_dialog(self):
        """Merge the ticked lines into one seamless GeoTIFF (runs the ``merge`` command in the background)."""
        paths = self._ticked()
        if len(paths) < 1:
            self._log("Tick the lines to merge first.")
            return
        if self.busy_export:
            self._log("An export is already running.")
            return
        st = self._settings()
        if st is None:
            return
        tk, ttk = self.tk, self.ttk
        top = tk.Toplevel(self.root)
        top.title(f"Merge {len(paths)} line(s) into one mosaic")
        top.transient(self.root)
        f = ttk.Frame(top, padding=12)
        f.pack(fill="both", expand=True)
        f.columnconfigure(1, weight=1)
        v = {"pixel": tk.StringVar(value="0.5"), "nadir": tk.StringVar(value="10")}
        sharp = tk.DoubleVar(value=3.0)
        match = tk.BooleanVar(value=True)
        flt = tk.BooleanVar(value=False)
        msg = tk.StringVar(value="")
        r = [0]

        def row(label, widget_fn, hint=""):
            ttk.Label(f, text=label).grid(row=r[0], column=0, sticky="w", pady=2)
            w = widget_fn(f)
            w.grid(row=r[0], column=1, sticky="w", padx=6)
            if hint:
                ttk.Label(f, text=hint, foreground="#888").grid(row=r[0], column=2, sticky="w")
            r[0] += 1

        row("Pixel size (m)", lambda p: ttk.Entry(p, textvariable=v["pixel"], width=8), "0.5 = like a typical survey mosaic")
        row("Match gain between lines", lambda p: ttk.Checkbutton(p, variable=match), "one dB offset per line from the overlaps")
        row("Seams", lambda p: ttk.Scale(p, from_=1, to=8, variable=sharp, length=160), "left: feathered, right: nearest line wins")
        row("Nadir fade (m)", lambda p: ttk.Entry(p, textvariable=v["nadir"], width=8), "range over which the nadir strip fades in")
        row("Also write float32 data", lambda p: ttk.Checkbutton(p, variable=flt))
        form = EG.OutputForm(self.export_ui, self._out_dir(paths[0]), "merged.mosaic")
        r[0] = form.build(f, r[0])
        ttk.Label(f, textvariable=msg, foreground="#a33", wraplength=520).grid(row=r[0], column=0, columnspan=3, sticky="w")
        r[0] += 1
        self.export_ui._top = top

        def go():
            lines = [self.results[p] for p in paths if p in self.results]
            stream = lines[0].stream if lines else ""
            opts = {k: x.get() for k, x in v.items()}
            opts.update(sharpness=sharp.get(), gain_match=match.get(), float=flt.get())
            try:
                prefix = form.prefix()
                opts["style_args"] = form.argv(lines)
                argv, png = merge_argv(paths, prefix, stream, st, opts, self.zone_ref)
            except ValueError as e:
                msg.set(str(e))
                return
            top.destroy()
            self.export_ui._top = None
            self._run_export(argv, png, "export")

        bb = ttk.Frame(f)
        bb.grid(row=r[0], column=0, columnspan=3, sticky="e", pady=(8, 0))
        ttk.Button(bb, text="Merge", command=go).pack(side="left", padx=2)
        ttk.Button(bb, text="Cancel", command=lambda: (top.destroy(), setattr(self.export_ui, "_top", None))).pack(side="left", padx=2)

    def nav_qc_selected(self):
        if not self.selected or self.busy_export:
            self._log("Select a line first." if not self.selected else "An export is already running.")
            return
        st = self._settings()
        if st is None:
            return
        ln = self.results.get(self.selected)
        stream = ln.stream if ln else ""
        argv, png = export_argv("navfilter", self.selected, self._out_dir(self.selected), stream, st)
        self._run_export(argv, png, "qc")

    def _run_export(self, argv: List[str], png: Optional[str], kind: str):
        self.busy_export = True
        self.status.set("Running " + argv[0] + "…")
        self._log("> python -m sidescan " + " ".join(f'"{a}"' if " " in a else a for a in argv))

        def work():
            code = run_cli(argv, lambda t: self.q.put((self.gen, "export_log", t)))
            self.q.put((self.gen, "export_done", code, png, kind))

        threading.Thread(target=work, daemon=True).start()

    def _export_finished(self, code: int, png: Optional[str], kind: str):
        self.busy_export = False
        if code != 0:
            self.status.set("Export failed - see the messages panel.")
            return
        self.status.set("Finished. Files are in the sidescan_output folder next to the data file.")
        if png and os.path.exists(png):
            try:
                ImageWindow(self, png, "Navigation QC" if kind == "qc" else "Mosaic")
            except Exception as e:  # noqa: BLE001
                self._log(f"Could not show {png}: {e}")

    def open_output(self):
        if self.selected:
            d = os.path.join(os.path.dirname(self.selected), "sidescan_output")
            if os.path.isdir(d):
                open_path(d)
                return
        self._log("No output folder yet; export something first.")

    # ------------------------------------------------------------------ settings dialog
    def process_dialog(self, paths: List[str]):
        """Settings for navigation, bottom tracking and gain, with a button that processes the given files."""
        paths = [p for p in paths if p in self.kind]
        if not paths:
            self._log("Tick the files to process (or right-click one) first.")
            return
        self.nav_dialog(paths)

    def nav_dialog(self, target: Optional[List[str]] = None):
        tk, ttk = self.tk, self.ttk
        top = tk.Toplevel(self.root)
        top.title("Process: navigation, bottom tracking and gain" if target else "Navigation, bottom tracking and gain settings")
        top.transient(self.root)
        nb = ttk.Notebook(top)
        nb.pack(fill="both", expand=True, padx=8, pady=(8, 0))

        def page(title):
            f = ttk.Frame(nb, padding=12)
            f.columnconfigure(1, weight=1)
            nb.add(f, text=title)
            return f, [0]

        def row(page_, label, widget, note=""):
            f, r = page_
            ttk.Label(f, text=label).grid(row=r[0], column=0, sticky="w", pady=3)
            widget.grid(row=r[0], column=1, sticky="w", padx=8, pady=3)
            if note:
                ttk.Label(f, text=note, foreground="#777").grid(row=r[0], column=2, sticky="w")
            r[0] += 1

        def entry(page_, label, key, note="", width=10):
            row(page_, label, ttk.Entry(page_[0], textvariable=self.v[key], width=width), note)

        def combo(page_, label, key, values, note=""):
            row(page_, label, ttk.Combobox(page_[0], textvariable=self.v[key], state="readonly", values=values, width=12), note)

        def text(page_, msg):
            f, r = page_
            ttk.Label(f, text=msg, foreground="#555", wraplength=640, justify="left").grid(row=r[0], column=0, columnspan=3, sticky="w", pady=(10, 2))
            r[0] += 1

        # ---- navigation and heading
        n = page("Navigation and heading")
        combo(n, "Navigation filter", "nav_method", ["kalman", "window"], "kalman = recommended; window = simple moving window")
        entry(n, "Stiffness (kalman)", "nav_accel", "lower = straighter track, higher = follows turns (default 0.01)")
        entry(n, "USBL sigma (m)", "usbl_sigma", "blank = estimate from the data")
        entry(n, "Window (s)", "nav_window", "window method only; 90-120 for noisy USBL")
        entry(n, "Transponder forward (m)", "offset_fwd", "offset of the transponder from the sonar, + = toward the bow")
        entry(n, "Transponder starboard (m)", "offset_stbd", "+ = to starboard")
        entry(n, "Fix latency (s)", "latency", "position stamped t is where the fish was at t - latency")
        entry(n, "Layback (m)", "layback", "0 when the position is already the towfish's")
        combo(n, "Heading source", "heading_source", list(V.HEADING_SOURCE_LABELS),
              "towfish compass = ping headers (auto uses it); track course = direction of the Kalman-filtered track, no compass; NMEA course = raw course in a JSF file")
        combo(n, "Position source", "position_source", list(V.POSITION_SOURCE_LABELS),
              "ping header = position stored with each ping; NMEA position = the GGA/RMC sentences recorded in a JSF file")
        nf = ttk.Frame(n[0])
        ttk.Entry(nf, textvariable=self.v["nav_file"], width=34).pack(side="left")
        ttk.Button(nf, text="Browse…", command=self._browse_nav_file).pack(side="left", padx=4)
        row(n, "Navigation file", nf, "CSV / text / NMEA log, used when Position source = navigation file; several files separated by ;")
        entry(n, "Nav file clock offset (s)", "nav_offset", "added to the file's times to match the sonar clock (the sonar-minus-log difference)")
        entry(n, "Nav file columns", "nav_columns", "only for a file without header, from 1: time=1,lat=3,lon=4  (or east=,north=; date= if separate)")
        entry(n, "Nav file projection", "nav_crs", "latlon, or utm 50N / utm 11S when the columns are easting and northing")
        combo(n, "Heading (compass only)", "heading_mode", ["filtered", "raw"], "filtered = clean the compass and bridge bad stretches with the track course")
        entry(n, "Heading offset (deg)", "heading_offset", "added to the compass (+11.6 if magnetic at 120 W); auto = match the track course")
        entry(n, "Heading smoothing (s)", "heading_smooth", "0 = none; 10-20 if swath edges look ragged")
        combo(n, "Pitch correction", "pitch", ["auto", "on", "off"], "moves each ping along the track by altitude x tan(pitch); auto = only when the data confirm it helps")
        ttk.Checkbutton(n[0], text="Constrain motion to the header heading", variable=self.heading_constraint).grid(row=n[1][0], column=0, columnspan=3, sticky="w", pady=3)

        # ---- bottom tracking
        b = page("Bottom tracking")
        ttk.Checkbutton(b[0], text="Use the saved bottom track of each line (made in 'Bottom track…') and the saved nadir transparency",
                        variable=self.use_saved_bottom).grid(row=b[1][0], column=0, columnspan=3, sticky="w", pady=3)
        b[1][0] += 1
        text(b, "Lines without a saved bottom track use the automatic pick below. To check or correct the track of a line, right-click it > "
                "Bottom track… (algorithm, per-channel settings and manual point editing are in that window).")
        combo(b, "Method (no saved track)", "bottom_method", ["auto", "header", "fixed"],
              "auto = pick the seabed return from the data; header = sonar-reported altitude; fixed = one number")
        entry(b, "Fixed altitude (m)", "bottom_fixed", "only for 'fixed': height of the fish above the seabed")
        entry(b, "Offset (m)", "bottom_offset", "added to every picked altitude (negative = bottom earlier)")
        entry(b, "Ignore closer than (m)", "bottom_min_range", "skips the transmit ring-down; set it below the real altitude")
        entry(b, "Threshold (dB)", "bottom_min_step", "the seabed return must rise at least this much; lower it over soft mud")
        entry(b, "Smoothing (pings)", "bottom_smooth", "altitude is smoothed over this many pings")
        ttk.Checkbutton(b[0], text="Use the sonar-reported altitude as the search window", variable=self.bottom_use_header).grid(
            row=b[1][0], column=0, columnspan=3, sticky="w", pady=3)
        b[1][0] += 1

        # ---- gain
        g = page("Gain")
        combo(g, "Method", "gain_method", ["egn", "egn+agc", "tvg+egn", "agc", "tvg", "none"],
              "egn = recommended for mosaics; agc = quick look only")
        entry(g, "EGN window (pings)", "egn", "pings averaged along the track; 0 = whole line")
        entry(g, "Local gain limit (dB)", "egn_limit", "how far the window gain may differ from the whole-line gain; 6 default, 0 = plain window")
        entry(g, "EGN range smoothing (m)", "egn_range_smooth", "smooths the range profile; 2 default")
        entry(g, "Near-nadir flattening (0-1)", "angle_flat", "removes the bright band about the track: share of the angle correction applied after the EGN; 1 = full, 0 = off")
        entry(g, "Near-nadir window (pings)", "angle_window", "pings the angle profile is taken over; 600 default, shorter follows more but streaks")
        ttk.Checkbutton(g[0], text="EGN robust (bright rocks do not darken their surroundings)", variable=self.egn_robust).grid(
            row=g[1][0], column=0, columnspan=3, sticky="w", pady=3)
        g[1][0] += 1
        ttk.Checkbutton(g[0], text="Fast quick-look (average the range bins before the gain steps; about 2 x faster, the map only)", variable=self.fast_preview).grid(
            row=g[1][0], column=0, columnspan=3, sticky="w", pady=3)
        g[1][0] += 1
        entry(g, "Maximum boost (dB)", "gain_max_db", "limits EGN / AGC so noise at the far range is not amplified without limit")
        entry(g, "AGC window (m)", "agc_window", "AGC and EGN+AGC: running-mean length along each ping")
        entry(g, "AGC strength (0-1)", "agc_strength", "EGN+AGC only: share of the AGC applied after the EGN; 0.5 default, 1 = full AGC")
        entry(g, "TVG spreading", "tvg_spreading", "TVG only: N in N*log10(R); 20 = spherical spreading")
        entry(g, "TVG absorption (dB/km)", "tvg_absorption", "auto = Thorp's formula at the stream frequency")
        entry(g, "Ping equalisation (pings)", "ping_eq", "removes ping-to-ping level jumps; 0 = off")
        entry(g, "Destripe window (pings)", "destripe", "removes range-dependent stripes; 0 = off, 61 default")
        entry(g, "Max range per side (m)", "max_range", "blank = everything recorded")
        text(g, "Recommended: EGN with a window of a few hundred pings (robust on if there are rocks), done on ground range after the bottom "
                "is tracked. It keeps rock brighter than sand, evens out the fade with range, and brings neighbouring lines to the same "
                "level, which is what you need to compare features between lines. Add TVG only if the sonar did not apply its own. "
                "AGC levels every ping on its own, so it also flattens real contrast; use it for a quick look.")

        bf = ttk.Frame(top)
        bf.pack(fill="x", padx=8, pady=8)
        ttk.Label(bf, text="Settings apply to the next processing run or export.", foreground="#777").pack(side="left")
        ttk.Button(bf, text="Close", command=top.destroy).pack(side="right", padx=4)
        if target:
            ttk.Button(bf, text=f"Process {len(target)} file(s)", command=lambda: (top.destroy(), self.process_paths(target))).pack(side="right", padx=4)

    def on_close(self):
        if not self.finish_nav_edit():
            return
        self.gen += 1
        self.root.destroy()


def launch(initial: Optional[str] = None) -> int:
    try:
        import tkinter as tk
    except ImportError:
        print("tkinter is not available. On Windows, re-run the Python installer and tick 'tcl/tk and IDLE'. "
              "On Linux: sudo apt install python3-tk", file=sys.stderr)
        return 2
    root = tk.Tk()
    App(root, initial)
    root.mainloop()
    return 0
