"""Tk windows for the colour scale and the palette editor. All logic lives in ``palettes.ScaleModel`` and
``palettes.PaletteEditorModel`` (tested without a display); this file only lays out widgets."""
from __future__ import annotations

from typing import Callable, Optional

from . import palettes as PAL


def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


class ScaleDialog:
    """Colour scale: palette, smooth/invert, colour range, gamma, with a picture of the mapping."""

    def __init__(self, app, lines):
        tk, ttk = app.tk, app.ttk
        self.app = app
        self.model = PAL.ScaleModel(app.mc.scale or app.palettes.load_scale(), app.palettes, lines)
        m = self.model
        self.top = top = tk.Toplevel(app.root)
        top.title("Colour scale and palette")
        top.transient(app.root)
        top.resizable(False, False)
        body = ttk.Frame(top, padding=10)
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)

        self.palette = tk.StringVar(value=m.scale.palette)
        self.smooth = tk.BooleanVar(value=m.scale.smooth)
        self.invert = tk.BooleanVar(value=m.scale.invert)
        self.linear = tk.BooleanVar(value=m.scale.linear)
        self.mode = tk.StringVar(value=m.scale.mode)
        self.vmin = tk.StringVar(value=f"{m.shown_range()[0]:.1f}")
        self.vmax = tk.StringVar(value=f"{m.shown_range()[1]:.1f}")
        self.gamma = tk.DoubleVar(value=m.scale.gamma)
        self.gamma_text = tk.StringVar(value=f"{m.scale.gamma:.2f}")
        self.msg = tk.StringVar(value="")

        r = 0
        ttk.Label(body, text="Palette").grid(row=r, column=0, sticky="w")
        self.box = ttk.Combobox(body, textvariable=self.palette, state="readonly", width=22, values=app.palettes.names())
        self.box.grid(row=r, column=1, sticky="w", padx=6)
        self.box.bind("<<ComboboxSelected>>", lambda e: self.changed())
        ttk.Button(body, text="Edit palette…", command=self.edit_palette).grid(row=r, column=2, padx=2)
        r += 1
        opts = ttk.Frame(body)
        opts.grid(row=r, column=1, columnspan=2, sticky="w", padx=6, pady=(4, 0))
        ttk.Checkbutton(opts, text="Smooth", variable=self.smooth, command=self.changed).pack(side="left")
        ttk.Checkbutton(opts, text="Invert", variable=self.invert, command=self.changed).pack(side="left", padx=10)
        r += 1
        ttk.Separator(body).grid(row=r, column=0, columnspan=3, sticky="ew", pady=8)
        r += 1
        ttk.Label(body, text="Colour range").grid(row=r, column=0, sticky="nw")
        rf = ttk.Frame(body)
        rf.grid(row=r, column=1, columnspan=2, sticky="w", padx=6)
        for mode in PAL.SCALE_MODES:
            ttk.Radiobutton(rf, text=PAL.SCALE_LABELS[mode], value=mode, variable=self.mode, command=self.mode_changed).pack(anchor="w")
        r += 1
        rng = ttk.Frame(body)
        rng.grid(row=r, column=1, columnspan=2, sticky="w", padx=6, pady=(4, 0))
        ttk.Label(rng, text="Min (dB)").pack(side="left")
        e1 = ttk.Entry(rng, textvariable=self.vmin, width=8)
        e1.pack(side="left", padx=(4, 10))
        ttk.Label(rng, text="Max (dB)").pack(side="left")
        e2 = ttk.Entry(rng, textvariable=self.vmax, width=8)
        e2.pack(side="left", padx=4)
        for e in (e1, e2):
            e.bind("<Return>", lambda ev: self.range_typed())
            e.bind("<FocusOut>", lambda ev: self.range_typed())
        r += 1
        bt = ttk.Frame(body)
        bt.grid(row=r, column=1, columnspan=2, sticky="w", padx=6, pady=(4, 0))
        ttk.Button(bt, text="Scale to data (1-99 %)", command=self.to_data).pack(side="left")
        ttk.Button(bt, text="Full range", command=self.to_full).pack(side="left", padx=4)
        r += 1
        ttk.Checkbutton(body, text="Linear amplitude steps (as SonarWiz; off = steps in dB)", variable=self.linear,
                        command=self.changed).grid(row=r, column=0, columnspan=3, sticky="w", pady=(6, 0))
        r += 1
        ttk.Label(body, text="Gamma").grid(row=r, column=0, sticky="w", pady=(8, 0))
        gf = ttk.Frame(body)
        gf.grid(row=r, column=1, columnspan=2, sticky="w", padx=6, pady=(8, 0))
        ttk.Scale(gf, from_=0.3, to=3.0, variable=self.gamma, length=190, command=lambda v: self.gamma_moved()).pack(side="left")
        ttk.Label(gf, textvariable=self.gamma_text, width=5).pack(side="left", padx=4)
        ttk.Label(gf, text="> 1 brightens, < 1 darkens", foreground="#888").pack(side="left")
        r += 1
        self.pic = ttk.Label(body)
        self.pic.grid(row=r, column=0, columnspan=3, pady=(10, 2))
        r += 1
        ttk.Label(body, textvariable=self.msg, foreground="#a33", wraplength=380).grid(row=r, column=0, columnspan=3, sticky="w")
        r += 1
        ttk.Label(body, text="Histogram of the ticked lines; red lines mark the range that gets the full palette.", foreground="#888",
                  wraplength=380).grid(row=r, column=0, columnspan=3, sticky="w")
        r += 1
        bb = ttk.Frame(body)
        bb.grid(row=r, column=0, columnspan=3, sticky="e", pady=(8, 0))
        ttk.Button(bb, text="Reset", command=self.reset).pack(side="left", padx=2)
        ttk.Button(bb, text="OK", command=self.ok).pack(side="left", padx=2)
        ttk.Button(bb, text="Cancel", command=self.cancel).pack(side="left", padx=2)
        top.protocol("WM_DELETE_WINDOW", self.cancel)
        self._photo = None
        self.refresh_picture()

    # ---- reading the widgets into the model ----
    def read(self) -> bool:
        m = self.model
        try:
            m.set_palette(self.palette.get())
            m.scale.smooth, m.scale.invert = bool(self.smooth.get()), bool(self.invert.get())
            m.scale.linear = bool(self.linear.get())
            m.scale.mode = self.mode.get()
            if m.scale.mode == "manual":
                m.set_range(float(self.vmin.get()), float(self.vmax.get()))
            m.set_gamma(float(self.gamma.get()))
            self.msg.set("")
            return True
        except ValueError as e:
            self.msg.set(str(e))
            return False

    def changed(self):
        if self.read():
            self.app.apply_color_scale(self.model.scale, save=False)
        self.refresh_picture()

    def gamma_moved(self):
        self.gamma_text.set(f"{float(self.gamma.get()):.2f}")
        self.changed()

    def mode_changed(self):
        self.model.set_mode(self.mode.get())
        self.sync_range()
        self.changed()

    def range_typed(self):
        if self.mode.get() != "manual":
            self.mode.set("manual")
        self.changed()

    def sync_range(self):
        lo, hi = self.model.shown_range()
        self.vmin.set(f"{lo:.1f}")
        self.vmax.set(f"{hi:.1f}")

    def to_data(self):
        self.model.fit_to_data()
        self.mode.set("manual")
        self.sync_range()
        self.changed()

    def to_full(self):
        self.model.full_range()
        self.mode.set("manual")
        self.sync_range()
        self.changed()

    def reset(self):
        d = PAL.ColorScale()
        self.palette.set(d.palette)
        self.smooth.set(d.smooth)
        self.invert.set(d.invert)
        self.linear.set(d.linear)
        self.mode.set(d.mode)
        self.gamma.set(d.gamma)
        self.gamma_text.set("1.00")
        self.model.scale = d
        self.sync_range()
        self.changed()

    def refresh_picture(self):
        from PIL import ImageTk

        self._photo = ImageTk.PhotoImage(self.model.preview())
        self.pic.configure(image=self._photo)

    def edit_palette(self):
        PaletteEditorDialog(self.app, self.top, self.palette.get(), on_saved=self.palette_saved)

    def palette_saved(self, name: Optional[str]):
        self.box.configure(values=self.app.palettes.names())
        self.app.refresh_palette_list()
        self.palette.set(name if name and name in self.app.palettes.names() else "Grey")
        self.changed()

    # ---- closing ----
    def ok(self):
        if self.read():
            self.app.apply_color_scale(self.model.scale, save=True)
            self.top.destroy()

    def cancel(self):
        self.app.apply_color_scale(self.model.original, save=False)
        self.top.destroy()


class PaletteEditorDialog:
    """Edit the colour stops of a palette and save it under a name of your own (built-in palettes are copied)."""

    def __init__(self, app, parent, name: str, on_saved: Optional[Callable[[Optional[str]], None]] = None):
        tk, ttk = app.tk, app.ttk
        self.app, self.on_saved = app, on_saved
        self.model = PAL.PaletteEditorModel(app.palettes, name)
        m = self.model
        self.top = top = tk.Toplevel(parent)
        top.title("Edit palette")
        top.transient(parent)
        body = ttk.Frame(top, padding=10)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Name").grid(row=0, column=0, sticky="w")
        self.name = tk.StringVar(value=m.name)
        ttk.Entry(body, textvariable=self.name, width=28).grid(row=0, column=1, columnspan=2, sticky="w", padx=6)
        self.lb = tk.Listbox(body, height=9, width=26, exportselection=False)
        self.lb.grid(row=1, column=0, columnspan=2, sticky="nsew", pady=6)
        self.lb.bind("<<ListboxSelect>>", lambda e: self.picked())
        side = ttk.Frame(body)
        side.grid(row=1, column=2, sticky="n", padx=8, pady=6)
        self.pos = tk.StringVar(value="")
        ttk.Label(side, text="Position (0 dark - 1 bright)").pack(anchor="w")
        pe = ttk.Entry(side, textvariable=self.pos, width=8)
        pe.pack(anchor="w")
        pe.bind("<Return>", lambda e: self.set_pos())
        ttk.Button(side, text="Set position", command=self.set_pos).pack(anchor="w", pady=(2, 8))
        ttk.Button(side, text="Colour…", command=self.pick_color).pack(anchor="w", fill="x")
        ttk.Button(side, text="Add colour", command=self.add).pack(anchor="w", fill="x", pady=2)
        ttk.Button(side, text="Remove colour", command=self.remove).pack(anchor="w", fill="x")
        self.strip_lbl = ttk.Label(body)
        self.strip_lbl.grid(row=2, column=0, columnspan=3, pady=4)
        self.msg = tk.StringVar(value="")
        ttk.Label(body, textvariable=self.msg, foreground="#a33", wraplength=340).grid(row=3, column=0, columnspan=3, sticky="w")
        bb = ttk.Frame(body)
        bb.grid(row=4, column=0, columnspan=3, sticky="e", pady=(6, 0))
        self.del_btn = ttk.Button(bb, text="Delete palette", command=self.delete)
        self.del_btn.pack(side="left", padx=2)
        ttk.Button(bb, text="Save", command=self.save).pack(side="left", padx=2)
        ttk.Button(bb, text="Close", command=top.destroy).pack(side="left", padx=2)
        self._photo = None
        self.fill()

    def sel(self) -> Optional[int]:
        s = self.lb.curselection()
        return int(s[0]) if s else None

    def fill(self, select: Optional[int] = 0):
        self.lb.delete(0, "end")
        for i, (p, c) in enumerate(self.model.stops):
            self.lb.insert("end", f"{p:5.2f}   {_hex(c)}")
            self.lb.itemconfig(i, background=_hex(c), foreground="#000000" if sum(c) > 380 else "#ffffff")
        if select is not None and self.model.stops:
            self.lb.selection_clear(0, "end")
            self.lb.selection_set(min(select, len(self.model.stops) - 1))
            self.picked()
        self.refresh_strip()
        self.del_btn.configure(state="normal" if self.name.get() in self.app.palettes.custom else "disabled")

    def refresh_strip(self):
        from PIL import ImageTk

        self._photo = ImageTk.PhotoImage(self.model.strip())
        self.strip_lbl.configure(image=self._photo)

    def picked(self):
        i = self.sel()
        if i is not None:
            self.pos.set(f"{self.model.stops[i][0]:.3f}")

    def pick_color(self):
        from tkinter import colorchooser

        i = self.sel()
        if i is None:
            return
        rgb, _ = colorchooser.askcolor(color=_hex(self.model.stops[i][1]), parent=self.top, title="Colour")
        if rgb:
            self.model.set_color(i, tuple(int(round(v)) for v in rgb))
            self.fill(i)

    def set_pos(self):
        i = self.sel()
        if i is None:
            return
        try:
            j = self.model.set_pos(i, float(self.pos.get()))
            self.msg.set("")
            self.fill(j)
        except ValueError:
            self.msg.set("Type a number between 0 and 1.")

    def add(self):
        i = self.sel() or 0
        st = self.model.stops
        j = min(i + 1, len(st) - 1)
        if j == i:
            i = max(0, i - 1)
        a, b = st[i], st[j]
        mid = (a[0] + b[0]) / 2.0
        col = tuple((x + y) // 2 for x, y in zip(a[1], b[1]))
        self.fill(self.model.add_stop(mid, col))

    def remove(self):
        i = self.sel()
        if i is None:
            return
        try:
            self.model.remove_stop(i)
            self.msg.set("")
            self.fill(max(0, i - 1))
        except ValueError as e:
            self.msg.set(str(e))

    def save(self):
        self.model.name = self.name.get()
        try:
            pal = self.model.save()
        except ValueError as e:
            self.msg.set(str(e))
            return
        if self.on_saved:
            self.on_saved(pal.name)
        self.top.destroy()

    def delete(self):
        name = self.name.get()
        try:
            self.app.palettes.delete_palette(name)
        except ValueError as e:
            self.msg.set(str(e))
            return
        if self.on_saved:
            self.on_saved(None)
        self.top.destroy()
