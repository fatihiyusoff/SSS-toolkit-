"""The contact editor window: the picture of the contact (zoom, pan, measure length / width / shadow, scale frame, brightness, palette)
beside the details (class, size, height from the shadow, tags, comments) and the read-only attributes (file, channel, ping, time,
Lat / Lon, X / Y ...). All the picture logic is in :mod:`sidescan.contactimage`; this file is the widgets."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from . import contactimage as CI
from . import contacts as CT

PREVIEW_PX = 640
TOOLS = (("pan", "Pan"), ("length", "Length"), ("width", "Width"), ("shadow", "Shadow"))
TARGET_TOOL = ("target", "Move target")


def _trace(var, fn) -> None:
    """Call ``fn`` when a Tk variable is written (the stub variables of the tests have no trace)."""
    if hasattr(var, "trace_add"):
        var.trace_add("write", lambda *a: fn())


class ContactEditor:
    def __init__(self, app, title: str, values: Dict, ground_m: float, altitude_m: Optional[float],
                 picture: Optional[CI.ContactPicture] = None, info: Optional[List[Tuple[str, str]]] = None, label: str = "",
                 where=None, nav: Tuple[bool, bool] = (False, False), can_move: bool = True):
        self.app = app
        self.title, self.values = title, values
        self.ground_m, self.altitude_m = float(ground_m), altitude_m
        self.pic = picture
        self.info = info or []
        self.label = label
        self.where = where  # the contact: its position and track heading give the position under the cursor
        self.nav = nav
        self.can_move = bool(can_move and picture is not None and where is not None)  # the target can be moved (needs the line's track)
        self.result: Optional[Dict] = None
        self._drag: Optional[Tuple[float, float]] = None
        self._start: Optional[Tuple[float, float]] = None
        self._job = None
        self._photo = None
        self._lut = CI.lut_for(picture.view.palette) if picture is not None else None
        self._lut_name = picture.view.palette if picture is not None else "Grey"
        self._busy = False
        self._setting_height = False
        self._pan_mode = False

    # -- build --------------------------------------------------------------------------------------
    def run(self) -> Optional[Dict]:
        a = self.app
        tk, ttk = a.tk, a.ttk
        top = self.top = tk.Toplevel(a.root)
        top.title(self.title)
        top.transient(a.root)
        top.protocol("WM_DELETE_WINDOW", top.destroy)
        main = ttk.Frame(top, padding=8)
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main)
        left.pack(side="left", fill="both", expand=True)
        right = ttk.Frame(main)
        right.pack(side="left", fill="y", padx=(10, 0))
        self.v = {k: tk.StringVar(value="" if self.values.get(k) is None else str(self.values.get(k)))
                  for k in ("name", "cls", "cls2", "area", "block", "length", "width", "height", "shadow", "scour", "tags")}
        self.v["cls"].set(self.values.get("cls") or "Other")
        self.tool = tk.StringVar(value="length" if self.pic is not None else "pan")
        self.show_meas = tk.BooleanVar(value=self.pic.view.burn if self.pic is not None else True)
        self.h_auto = tk.BooleanVar(value=not str(self.values.get("height") or "").strip())
        self.readout = tk.StringVar(value="")
        self.cursor = tk.StringVar(value="Move the pointer over the picture to read its position.")
        self.target_text = tk.StringVar(value="")
        self.working = tk.StringVar(value="")
        if self.pic is not None:
            self._build_picture(left)
        else:
            ttk.Label(left, text="This contact has no stored picture capture (it was made before the contact editor existed).\n"
                                 "The details can still be edited.", justify="left").pack(padx=20, pady=20)
        nb = ttk.Notebook(right)
        nb.pack(fill="both", expand=True)
        self._build_details(nb)
        self._build_attributes(nb)
        if self.pic is not None:
            self._build_picture_tab(nb)
        bb = ttk.Frame(right)
        bb.pack(fill="x", pady=(8, 0))
        ttk.Button(bb, text="OK", command=self.ok).pack(side="right", padx=4)
        ttk.Button(bb, text="Cancel", command=top.destroy).pack(side="right")
        if self.nav[0] or self.nav[1]:
            ttk.Button(bb, text="Save, next >", command=lambda: self.ok(1), state="normal" if self.nav[1] else "disabled").pack(side="left", padx=2)
            ttk.Button(bb, text="< Save, previous", command=lambda: self.ok(-1), state="normal" if self.nav[0] else "disabled").pack(side="left", padx=2)
        top.bind("<Escape>", lambda e: top.destroy())
        if self.can_move:
            for key, (dx, dy) in (("Left", (-1, 0)), ("Right", (1, 0)), ("Up", (0, -1)), ("Down", (0, 1))):
                top.bind(f"<{key}>", lambda e, dx=dx, dy=dy: self.nudge_target(dx, dy))
        self._recalc_height()
        self._update_target_text()
        if self.pic is not None:
            self._redraw()
        top.grab_set()
        a.root.wait_window(top)
        return self.result

    def _build_picture(self, parent) -> None:
        a = self.app
        tk, ttk = a.tk, a.ttk
        bar = ttk.Frame(parent)
        bar.pack(fill="x")
        for key, text in TOOLS + ((TARGET_TOOL,) if self.can_move else ()):
            ttk.Radiobutton(bar, text=text, value=key, variable=self.tool, command=self._tool_changed).pack(side="left", padx=2)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=6)
        ttk.Button(bar, text="Zoom in", command=lambda: self.zoom(1.5)).pack(side="left", padx=1)
        ttk.Button(bar, text="Zoom out", command=lambda: self.zoom(1 / 1.5)).pack(side="left", padx=1)
        ttk.Button(bar, text="Reset view", command=self.reset_view).pack(side="left", padx=1)
        ttk.Button(bar, text="Clear measurements", command=self.clear_measures).pack(side="left", padx=(8, 1))
        ttk.Checkbutton(bar, text="Show measurements", variable=self.show_meas, command=self.view_changed).pack(side="left", padx=(8, 1))
        bar2 = ttk.Frame(parent)
        bar2.pack(fill="x", pady=(3, 0))
        ttk.Label(bar2, text="Image").pack(side="left", padx=(0, 4))
        self.iv = {"invert": tk.BooleanVar(value=self.pic.view.invert), "equalize": tk.BooleanVar(value=self.pic.view.equalize)}
        ttk.Checkbutton(bar2, text="Invert", variable=self.iv["invert"], command=self.image_changed).pack(side="left", padx=2)
        ttk.Checkbutton(bar2, text="Equalise", variable=self.iv["equalize"], command=self.image_changed).pack(side="left", padx=2)
        ttk.Button(bar2, text="Auto stretch", command=self.auto_stretch).pack(side="left", padx=2)
        ttk.Button(bar2, text="Match waterfall", command=self.restore_image).pack(side="left", padx=2)
        if self.can_move:
            ttk.Separator(bar2, orient="vertical").pack(side="left", fill="y", padx=6)
            ttk.Label(bar2, text="Target").pack(side="left", padx=(0, 4))
            ttk.Button(bar2, text="Reset target", command=self.reset_target).pack(side="left", padx=2)
        size = PREVIEW_PX + 2 * CI.FRAME_PX
        self.canvas = tk.Canvas(parent, width=size, height=size, bg="#1c1c1c", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(pady=(6, 2))
        self.img_item = self.canvas.create_image(0, 0, anchor="nw")
        ttk.Label(parent, textvariable=self.cursor, anchor="w", font=("Courier", 9), foreground="#0a5").pack(fill="x")
        ttk.Label(parent, textvariable=self.readout, anchor="w", foreground="#444").pack(fill="x")
        if self.can_move:
            ttk.Label(parent, textvariable=self.target_text, anchor="w", foreground="#a60", justify="left").pack(fill="x")
        ttk.Label(parent, foreground="#777", text="Wheel = zoom at the pointer   drag with Pan (or the right / middle button) = move   "
                  "Length / Width / Shadow: drag a line on the object" + ("   Move target: click or drag the ring to the object, arrow keys nudge it"
                                                              if self.can_move else ""), wraplength=size).pack(fill="x")
        c = self.canvas
        c.bind("<Motion>", self.on_move)
        c.bind("<Leave>", lambda e: self.cursor.set(""))
        c.bind("<ButtonPress-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_drag)
        c.bind("<ButtonRelease-1>", self.on_release)
        for b in ("2", "3"):
            c.bind(f"<ButtonPress-{b}>", lambda e: self.on_press(e, pan=True))
            c.bind(f"<B{b}-Motion>", self.on_drag)
            c.bind(f"<ButtonRelease-{b}>", self.on_release)
        c.bind("<MouseWheel>", lambda e: self.on_wheel(e, e.delta))
        c.bind("<Button-4>", lambda e: self.on_wheel(e, 120))
        c.bind("<Button-5>", lambda e: self.on_wheel(e, -120))

    def _build_details(self, nb) -> None:
        a = self.app
        tk, ttk = a.tk, a.ttk
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="Details")
        ttk.Label(f, text="Contact ID").grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.v["name"], width=27).grid(row=0, column=1, columnspan=2, sticky="w", padx=6)
        ttk.Label(f, text="Class 1").grid(row=1, column=0, sticky="w", pady=3)
        ttk.Combobox(f, textvariable=self.v["cls"], values=list(CT.DEFAULT_CLASSES), width=24).grid(row=1, column=1, columnspan=2, sticky="w", padx=6)
        ttk.Label(f, text="Class 2").grid(row=2, column=0, sticky="w", pady=3)
        ttk.Combobox(f, textvariable=self.v["cls2"], values=list(CT.DEFAULT_CLASSES), width=24).grid(row=2, column=1, columnspan=2, sticky="w", padx=6)
        r = 3
        for key, label, note in (("length", "Length (m)", "drawn with Length"), ("width", "Width (m)", "drawn with Width"),
                                 ("shadow", "Shadow length (m)", "drawn with Shadow, along the seabed")):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(f, textvariable=self.v[key], width=12).grid(row=r, column=1, sticky="w", padx=6)
            ttk.Label(f, text=note, foreground="#777").grid(row=r, column=2, sticky="w")
            r += 1
        ttk.Label(f, text="Height (m)").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.v["height"], width=12).grid(row=r, column=1, sticky="w", padx=6)
        ttk.Checkbutton(f, text="from the shadow", variable=self.h_auto, command=self._recalc_height).grid(row=r, column=2, sticky="w")
        r += 1
        ttk.Label(f, textvariable=self.working, foreground="#555", wraplength=340, justify="left").grid(row=r, column=0, columnspan=3, sticky="w")
        r += 1
        ttk.Label(f, text="Scour depth (m)").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Entry(f, textvariable=self.v["scour"], width=12).grid(row=r, column=1, sticky="w", padx=6)
        r += 1
        for key, label in (("area", "Area"), ("block", "Block"), ("tags", "Tags")):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(f, textvariable=self.v[key], width=30).grid(row=r, column=1, columnspan=2, sticky="w", padx=6)
            r += 1
        ttk.Label(f, text="Comments").grid(row=r, column=0, sticky="nw", pady=3)
        self.notes = tk.Text(f, width=34, height=6, wrap="word")
        self.notes.grid(row=r, column=1, columnspan=2, sticky="w", padx=6, pady=3)
        self.notes.insert("1.0", str(self.values.get("notes", "") or ""))
        _trace(self.v["name"], self._schedule)
        _trace(self.v["cls"], self._schedule)
        _trace(self.v["shadow"], self._recalc_height)
        _trace(self.v["height"], self._height_typed)

    def _build_attributes(self, nb) -> None:
        a = self.app
        tk, ttk = a.tk, a.ttk
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="Attributes")
        self._attr_vars = []  # Tk drops a variable that nothing refers to, and the entry would show nothing
        for r, (label, text) in enumerate(self.info):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=2)
            var = tk.StringVar(value=text)
            self._attr_vars.append(var)
            ttk.Entry(f, textvariable=var, width=46, state="readonly").grid(row=r, column=1, sticky="w", padx=6)
        ttk.Label(f, foreground="#777", wraplength=380,
                  text="Position, range and time come from the pick and the line's track; they follow the track when the navigation changes "
                       "(Contacts > Update positions from the current tracks).").grid(row=len(self.info), column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _build_picture_tab(self, nb) -> None:
        a = self.app
        tk, ttk = a.tk, a.ttk
        f = ttk.Frame(nb, padding=10)
        nb.add(f, text="Picture")
        v = self.pic.view
        self.pv = {"half": tk.DoubleVar(value=v.half_m), "black": tk.DoubleVar(value=v.black), "white": tk.DoubleVar(value=v.white),
                   "gamma": tk.DoubleVar(value=v.gamma), "palette": tk.StringVar(value=v.palette), "frame": tk.BooleanVar(value=v.frame),
                   "marker": tk.BooleanVar(value=v.marker), "show_id": tk.BooleanVar(value=v.show_id)}
        r = 0
        for key, label, lo, hi in (("half", "Field of view, half width (m)", CI.MIN_HALF_M, CI.MAX_HALF_M), ("black", "Black level", 0, 254),
                                   ("white", "White level", 1, 255), ("gamma", "Brightness (gamma)", 0.3, 3.0)):
            ttk.Label(f, text=label).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Scale(f, from_=lo, to=hi, variable=self.pv[key], length=170, command=lambda _v=None: self.view_changed()).grid(row=r, column=1, padx=6)
            r += 1
        ttk.Label(f, text="Palette").grid(row=r, column=0, sticky="w", pady=3)
        ttk.Combobox(f, textvariable=self.pv["palette"], state="readonly", width=14, values=self.app.palettes.names()).grid(row=r, column=1, sticky="w", padx=6)
        r += 1
        for key, text in (("frame", "Scale frame (graduated border)"), ("show_id", "Contact ID label on the picture"), ("marker", "Ring at the contact")):
            ttk.Checkbutton(f, text=text, variable=self.pv[key], command=self.view_changed).grid(row=r, column=0, columnspan=2, sticky="w")
            r += 1
        ttk.Checkbutton(f, text="Show measurements (here and in the saved picture)", variable=self.show_meas, command=self.view_changed).grid(
            row=r, column=0, columnspan=2, sticky="w")
        r += 1
        ttk.Label(f, text="Ring colour").grid(row=r, column=0, sticky="w", pady=3)
        rc = ttk.Frame(f)
        rc.grid(row=r, column=1, sticky="w", padx=6)
        self.ring_swatch = tk.Label(rc, width=4, background=v.ring_color, relief="sunken")
        self.ring_swatch.pack(side="left")
        ttk.Button(rc, text="Choose…", command=self.choose_ring_colour).pack(side="left", padx=6)
        r += 1
        ttk.Label(f, foreground="#777", wraplength=360,
                  text="The picture is saved with the contact when you click OK, and is the one used by the CSV / KML links and the PDF report. "
                       "It is cut from the stored capture, so it can be changed again later.").grid(row=r, column=0, columnspan=2, sticky="w", pady=(8, 4))
        _trace(self.pv["palette"], self.view_changed)

    # -- picture events ---------------------------------------------------------------------------
    def _to_image_px(self, x: float, y: float) -> Tuple[float, float]:
        m = CI.FRAME_PX if self.pic.view.frame else 0
        return x - m, y - m

    def _tool_changed(self) -> None:
        self.canvas.configure(cursor="fleur" if self.tool.get() == "pan" else "crosshair")
        self._schedule()

    # -- the target (the contact's position) -----------------------------------------------------
    def _set_target_px(self, x: float, y: float) -> None:
        ax, ay = self._to_image_px(x, y)
        self.pic.move_target_px(min(max(ax, 0.0), PREVIEW_PX), min(max(ay, 0.0), PREVIEW_PX), PREVIEW_PX)
        self._target_changed()

    def nudge_target(self, dx_px: float, dy_px: float) -> None:
        """Arrow keys with the Move target tool: one picture pixel at a time."""
        if self.pic is None or not self.can_move or self.tool.get() != "target":
            return
        m = self.pic.mpp(PREVIEW_PX)
        self.pic.set_target(self.pic.target[0] + dx_px * m, self.pic.target[1] + dy_px * m)
        self._target_changed()

    def reset_target(self) -> None:
        if self.pic is None:
            return
        self.pic.reset_target()
        self._target_changed()

    def _target_changed(self) -> None:
        """Show where the contact is now (its offset from the pick, ground range, ping and position) and redraw."""
        self._update_target_text()
        self._schedule()

    def _update_target_text(self) -> None:
        if self.pic is None or not self.can_move:
            return
        tx, ty = self.pic.target
        if not self.pic.target_moved:
            self.target_text.set("Target: where it was picked (use Move target to change it).")
            self._attr_update(0.0, 0.0)
            return
        i = self.pic.cursor_info(tx, ty, self.where, self.altitude_m)
        txt = (f"Target moved {abs(tx):.2f} m {'to starboard' if tx >= 0 else 'to port'}, {abs(ty):.2f} m {'later' if ty >= 0 else 'earlier'} along the track"
               f"   ({'Stbd' if i['ground_m'] >= 0 else 'Port'} {abs(i['ground_m']):.2f} m, ping {i['ping']:.0f})")
        if i["lat"] is not None:
            txt += f"\n{CT.format_dms(i['lat'], 'NS')}  {CT.format_dms(i['lon'], 'EW')}   X {i['E']:.2f}  Y {i['N']:.2f}"
        self.target_text.set(txt)
        self._attr_update(tx, ty)

    def _attr_update(self, tx: float, ty: float) -> None:
        """The read-only Attributes follow the target: ground range, ping, lat / lon and X / Y of the new position."""
        if not getattr(self, "_attr_vars", None) or self.where is None:
            return
        i = self.pic.cursor_info(tx, ty, self.where, self.altitude_m)
        new = {"Ground range": f"{abs(i['ground_m']):.2f} m from the track", "Ping number": f"{i['ping']:.0f}"}
        if i["lat"] is not None:
            new.update({"Latitude": f"{i['lat']:.8f}    {CT.format_dms(i['lat'], 'NS')}", "Longitude": f"{i['lon']:.8f}    {CT.format_dms(i['lon'], 'EW')}",
                        "X (Easting)": f"{i['E']:.2f} m", "Y (Northing)": f"{i['N']:.2f} m"})
        if tx == 0.0 and ty == 0.0:  # back to the stored values
            new = {k: v for (k, v) in self.info if k in new}
        for n, (label, _) in enumerate(self.info):
            if label in new and n < len(self._attr_vars):
                self._attr_vars[n].set(new[label])

    def on_press(self, e, pan: bool = False) -> None:
        if self.pic is None:
            return
        self._pan_mode = pan or self.tool.get() == "pan"
        if not pan and self.tool.get() == "target":
            self._start = self._drag = (float(e.x), float(e.y))
            self._set_target_px(float(e.x), float(e.y))
            return
        self._start = self._drag = (float(e.x), float(e.y))

    def on_drag(self, e) -> None:
        if self.pic is None or self._start is None:
            return
        x, y = float(e.x), float(e.y)
        if self._pan_mode:
            self.pic.pan_px(x - self._drag[0], y - self._drag[1], PREVIEW_PX)
            self._drag = (x, y)
        elif self.tool.get() == "target":
            self._set_target_px(x, y)
            self._drag = (x, y)
        else:
            kind = self.tool.get()
            self.pic.set_measure(kind, self._to_image_px(*self._start), self._to_image_px(x, y), PREVIEW_PX)
            self._drag = (x, y)
        self._schedule()

    def on_release(self, e) -> None:
        if self.pic is None or self._start is None:
            return
        if not self._pan_mode and self.tool.get() != "target":
            kind = self.tool.get()
            x, y = float(e.x), float(e.y)
            if abs(x - self._start[0]) + abs(y - self._start[1]) < 4:  # a click, not a line
                self.pic.meas.pop(kind, None)
            self._measures_to_fields()
        self._start = self._drag = None
        self._redraw()

    def on_wheel(self, e, delta: float) -> None:
        if self.pic is None:
            return
        ax, ay = self._to_image_px(float(e.x), float(e.y))
        self.pic.zoom(1.25 if delta > 0 else 1 / 1.25, (ax, ay), PREVIEW_PX)
        self._sync_view_vars()
        self._redraw()

    def zoom(self, factor: float) -> None:
        self.pic.zoom(factor, None, PREVIEW_PX)
        self._sync_view_vars()
        self._redraw()

    def reset_view(self) -> None:
        self.pic.reset_view()
        self._sync_view_vars()
        self._redraw()

    def clear_measures(self) -> None:
        self.pic.clear_measure()
        for k in ("length", "width", "shadow"):
            self.v[k].set("")
        self._recalc_height()
        self._redraw()

    # -- view <-> controls ------------------------------------------------------------------------
    def _sync_view_vars(self) -> None:
        if hasattr(self, "pv"):
            self._busy = True
            self.pv["half"].set(self.pic.view.half_m)
            self._busy = False

    def view_changed(self) -> None:
        if self._busy or self.pic is None or not hasattr(self, "pv"):
            return
        v = self.pic.view
        v.half_m, v.black, v.white, v.gamma = (float(self.pv[k].get()) for k in ("half", "black", "white", "gamma"))
        v.palette, v.frame, v.marker = self.pv["palette"].get(), bool(self.pv["frame"].get()), bool(self.pv["marker"].get())
        v.show_id, v.burn = bool(self.pv["show_id"].get()), bool(self.show_meas.get())
        v.validate()
        if v.palette != self._lut_name:
            self._lut, self._lut_name = CI.lut_for(v.palette), v.palette
        self._schedule()

    def choose_ring_colour(self) -> None:
        from tkinter import colorchooser

        rgb, hexv = colorchooser.askcolor(color=self.pic.view.ring_color, parent=self.top, title="Ring colour")
        if hexv:
            self.pic.view.ring_color = hexv
            self.pic.view.validate()
            self.ring_swatch.configure(background=self.pic.view.ring_color)
            self._schedule()

    # -- measurements -> fields -----------------------------------------------------------------
    def _measures_to_fields(self) -> None:
        vals = self.pic.values(self.ground_m, self.altitude_m)
        for key, k in (("length", "length_m"), ("width", "width_m"), ("shadow", "shadow_m")):
            if vals[k] is not None:
                self.v[key].set(f"{vals[k]:.2f}")
        self._recalc_height()

    def _height_typed(self) -> None:
        """Typing a height by hand switches 'from the shadow' off."""
        if not self._setting_height:
            self.h_auto.set(False)

    def _recalc_height(self) -> None:
        """Height from the shadow: H = S h / (R + S), S the shadow length, h the fish altitude, R the ground range to the near end of the shadow
        (the base of the object), flat seabed. The inputs are shown so the number can be checked."""
        try:
            s = float(str(self.v["shadow"].get()).replace(",", "."))
        except ValueError:
            self.working.set("")
            return
        if s <= 0 or not self.altitude_m or self.altitude_m <= 0:
            self.working.set("" if s <= 0 else "No fish altitude for this ping: the height cannot be worked out from the shadow.")
            return
        seg = self.pic.meas.get("shadow") if self.pic is not None else None
        near = min(abs(self.ground_m + seg[0][0]), abs(self.ground_m + seg[1][0])) if seg else abs(self.ground_m)
        h = CT.height_from_shadow(s, near, self.altitude_m)
        self.working.set(f"H = S x h / (R + S) = {s:.2f} x {self.altitude_m:.2f} / ({near:.2f} + {s:.2f}) = {h:.2f} m")
        if not self.h_auto.get():
            return
        self._setting_height = True
        try:
            self.v["height"].set(f"{h:.2f}")
        finally:
            self._setting_height = False

    # -- image tools and the cursor --------------------------------------------------------------
    def image_changed(self) -> None:
        v = self.pic.view
        v.invert, v.equalize = bool(self.iv["invert"].get()), bool(self.iv["equalize"].get())
        self._redraw()

    def auto_stretch(self) -> None:
        self.pic.auto_stretch()
        self._sync_levels()
        self._redraw()

    def restore_image(self) -> None:
        """Black, white, gamma and invert as the waterfall showed the contact when it was picked."""
        self.pic.match_waterfall()
        self.iv["invert"].set(self.pic.view.invert)
        self.iv["equalize"].set(False)
        self._sync_levels()
        self._redraw()

    def _sync_levels(self) -> None:
        if hasattr(self, "pv"):
            self._busy = True
            for k, val in (("black", self.pic.view.black), ("white", self.pic.view.white), ("gamma", self.pic.view.gamma)):
                self.pv[k].set(val)
            self._busy = False

    def on_move(self, e) -> None:
        """Read out what is under the pointer: across / along offset, ground and slant range, ping, X / Y and lat / lon."""
        if self.pic is None or self.where is None:
            return
        ax, ay = self._to_image_px(float(e.x), float(e.y))
        if not (0 <= ax < PREVIEW_PX and 0 <= ay < PREVIEW_PX):
            self.cursor.set("")
            return
        x, y = self.pic.px_to_m(ax, ay, PREVIEW_PX)
        i = self.pic.cursor_info(x, y, self.where, self.altitude_m)
        txt = (f"{'Stbd' if i['ground_m'] >= 0 else 'Port'} {abs(i['ground_m']):.1f} m" + (f" (slant {i['slant_m']:.1f})" if i["slant_m"] else "")
               + f"   ping {i['ping']:.0f}   across {i['x']:+.2f}  along {i['y']:+.2f} m")
        if i["lat"] is not None:
            txt += f"\n{CT.format_dms(i['lat'], 'NS')}  {CT.format_dms(i['lon'], 'EW')}   X {i['E']:.1f}  Y {i['N']:.1f}"
        self.cursor.set(txt)

    # -- drawing --------------------------------------------------------------------------------
    def _schedule(self) -> None:
        if self._job is not None:
            return
        try:
            self._job = self.top.after(30, self._redraw)
        except Exception:  # noqa: BLE001
            self._redraw()

    def _redraw(self) -> None:
        self._job = None
        if self.pic is None:
            return
        from PIL import ImageTk

        im = self.pic.render(PREVIEW_PX, self._lut, self._label(), meas=self._shown_measures(), editing=self.can_move and self.tool.get() == "target" or self.pic.target_moved)
        self._photo = ImageTk.PhotoImage(im)
        self.canvas.itemconfig(self.img_item, image=self._photo)
        vals = self.pic.values(self.ground_m, self.altitude_m)
        bits = [f"{n} {vals[k]:.2f} m" for n, k in (("Length", "length_m"), ("Width", "width_m"), ("Shadow", "shadow_m"), ("Height", "height_m")) if vals[k] is not None]
        self.readout.set(f"Field {2 * self.pic.view.half_m:.1f} m across, {self.pic.mpp(PREVIEW_PX) * 100:.1f} cm per pixel" + ("    " + "   ".join(bits) if bits else ""))

    def _shown_measures(self):
        """The measurements drawn in the editor: all of them with 'Show measurements', otherwise only the one of the tool in use (so a
        finished length is not on the picture while the width or the shadow is drawn; the values stay in the fields)."""
        if self.pic.view.burn:
            return True
        k = self.tool.get()
        return (k,) if k in CI.MEAS_KINDS else False

    def _label(self) -> str:
        """Text on the picture: the contact ID and the class as typed now."""
        name = str(self.v["name"].get()).strip() if "name" in self.v else ""
        cls = str(self.v["cls"].get()).strip()
        return (name + "  " + cls).strip() or self.label

    # -- finish -------------------------------------------------------------------------------------
    def ok(self, go: int = 0) -> None:
        d = {k: var.get() for k, var in self.v.items()}
        d["notes"] = self.notes.get("1.0", "end").strip()
        if self.pic is not None:
            d["view"] = self.pic.view.to_dict()
            d["meas"] = CI.meas_to_json(self.pic.meas)
            if self.pic.target_moved:
                d["target"] = [round(self.pic.target[0], 4), round(self.pic.target[1], 4)]  # metres across (stbd +) / along from the pick
        if go:
            d["go"] = go
        self.result = d
        self.top.destroy()
