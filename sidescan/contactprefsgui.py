"""Contacts > Contact Preferences and Settings: the contact ID format, how contacts are drawn on the map (symbol, colour, labels) and the
contact output format (which fields, in which order, saved as templates). The rules themselves are in :mod:`sidescan.contactprefs`."""
from __future__ import annotations

import time
from typing import List

from . import contactprefs as CP
from . import contacts as CT


class PrefsDialog:
    def __init__(self, controller):
        self.ctl = controller
        self.app = controller.app
        self.cols: List[str] = []  # the output columns being arranged (keys of contacts.FIELDS)
        self.color = controller.prefs.color

    # -- the values on screen -> preferences (no widgets needed: testable) ---------------------------------
    def collect(self) -> CP.ContactPrefs:
        v = self.v
        old = self.ctl.prefs

        def num(key: str, default: int) -> int:
            try:
                return int(str(v[key].get()).strip())
            except ValueError:
                return default

        p = CP.ContactPrefs(name_mode=v["mode"].get(), root=v["root"].get(), leading_zeros=bool(v["zeros"].get()), digits=old.digits,
                            start=num("start", old.start), increment=num("inc", old.increment), sub_class=bool(v["sub"].get()),
                            symbol=v["symbol"].get(), color=self.color, labels_transparent=bool(v["transparent"].get()),
                            draw_labels=bool(v["labels"].get()), label_position=str(v["lpos"].get()).strip().lower(), decimals=num("dec", old.decimals), template=v["template"].get(), templates=dict(old.templates), folder=old.folder)
        cols = [k for k in self.cols if k in CT.FIELDS]
        if cols and cols != p.template_columns(p.template):  # arranged but not saved under a name: kept as "Custom"
            p.templates["Custom"] = cols
            p.template = "Custom"
        return p.validate()

    def apply(self) -> None:
        p = self.collect()
        p.save()
        self.ctl.prefs = p
        self.ctl.place()
        self.ctl.refresh_list()
        self.app._log(f"Contact preferences saved (IDs: {CP.NAME_MODE_LABELS[p.name_mode]}, output template: {p.template}).")

    # -- window ---------------------------------------------------------------------------------------
    def run(self) -> None:
        a = self.app
        tk, ttk = a.tk, a.ttk
        pf = self.ctl.prefs
        top = self.top = tk.Toplevel(a.root)
        top.title("Contact Preferences and Settings")
        top.transient(a.root)
        nb = ttk.Notebook(top)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        self.v = {"mode": tk.StringVar(value=pf.name_mode), "root": tk.StringVar(value=pf.root), "zeros": tk.BooleanVar(value=pf.leading_zeros),
                  "start": tk.StringVar(value=str(pf.start)), "inc": tk.StringVar(value=str(pf.increment)), "sub": tk.BooleanVar(value=pf.sub_class),
                  "symbol": tk.StringVar(value=pf.symbol), "transparent": tk.BooleanVar(value=pf.labels_transparent),
                  "labels": tk.BooleanVar(value=pf.draw_labels), "lpos": tk.StringVar(value=pf.label_position.capitalize()), "dec": tk.StringVar(value=str(pf.decimals)), "template": tk.StringVar(value=pf.template), "sample": tk.StringVar(value="")}
        self.cols = pf.template_columns()
        self._build_ids(nb)
        self._build_display(nb)
        self._build_output(nb)
        bb = ttk.Frame(top)
        bb.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(bb, text="OK", command=self.ok).pack(side="right", padx=4)
        ttk.Button(bb, text="Apply", command=self.apply).pack(side="right")
        ttk.Button(bb, text="Cancel", command=top.destroy).pack(side="right", padx=4)
        top.bind("<Escape>", lambda e: top.destroy())
        self._update_sample()
        self._draw_preview()
        self._fill_lists()
        top.grab_set()
        a.root.wait_window(top)

    def ok(self) -> None:
        self.apply()
        self.top.destroy()

    # -- tab: contact ID -----------------------------------------------------------------------------------
    def _build_ids(self, nb) -> None:
        tk, ttk = self.app.tk, self.app.ttk
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="Contact ID")
        box = ttk.LabelFrame(f, text="Contact naming", padding=10)
        box.pack(fill="x")
        for r, mode in enumerate(CP.NAME_MODES):
            ttk.Radiobutton(box, text=CP.NAME_MODE_LABELS[mode], value=mode, variable=self.v["mode"], command=self._update_sample).grid(
                row=r, column=0, columnspan=4, sticky="w", pady=2)
        ttk.Label(box, text="Root name").grid(row=4, column=0, sticky="w", pady=(8, 2))
        ttk.Entry(box, textvariable=self.v["root"], width=28).grid(row=4, column=1, columnspan=3, sticky="w", padx=6, pady=(8, 2))
        ttk.Checkbutton(box, text="Use leading zeros (0001)", variable=self.v["zeros"], command=self._update_sample).grid(row=5, column=0, columnspan=2, sticky="w")
        ttk.Label(box, text="Start #").grid(row=6, column=0, sticky="w", pady=2)
        ttk.Entry(box, textvariable=self.v["start"], width=8).grid(row=6, column=1, sticky="w", padx=6)
        ttk.Label(box, text="Increment").grid(row=6, column=2, sticky="e")
        ttk.Entry(box, textvariable=self.v["inc"], width=6).grid(row=6, column=3, sticky="w", padx=6)
        ttk.Checkbutton(box, text="Dynamic substitution: Class 1 replaces the root name once the contact is classified", variable=self.v["sub"],
                        command=self._update_sample).grid(row=7, column=0, columnspan=4, sticky="w", pady=(6, 0))
        ttk.Label(f, textvariable=self.v["sample"], foreground="#0a5").pack(anchor="w", pady=(10, 0))
        ttk.Label(f, foreground="#777", wraplength=420, justify="left",
                  text="The ID is a suggestion in the contact editor's Contact ID box: it can be typed over there. The numbers keep running through all lines. "
                       "Existing contacts keep their IDs. NOAA format: day of year - UTC time, then P (port) or S (starboard).").pack(anchor="w", pady=(6, 0))
        for k in ("root", "start", "inc"):
            if hasattr(self.v[k], "trace_add"):
                self.v[k].trace_add("write", lambda *x: self._update_sample())

    def _update_sample(self) -> None:
        try:
            p = self.collect()
        except Exception:  # noqa: BLE001  (half-typed numbers)
            return
        n = self.ctl.book.next_number()
        self.v["sample"].set(f"Next contact ID:  {CP.make_name(p, n, time.time(), 0.0, 'Boulder')}")

    # -- tab: display ------------------------------------------------------------------------------------------
    def _build_display(self, nb) -> None:
        tk, ttk = self.app.tk, self.app.ttk
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="Contact display")
        box = ttk.LabelFrame(f, text="Contact display defaults", padding=10)
        box.pack(fill="x")
        ttk.Label(box, text="Symbol colour").grid(row=0, column=0, sticky="w", pady=4)
        sw = ttk.Frame(box)
        sw.grid(row=0, column=1, sticky="w", padx=6)
        self.swatch = tk.Label(sw, width=6, background=self.color, relief="sunken")
        self.swatch.pack(side="left")
        ttk.Button(sw, text="Choose…", command=self.choose_color).pack(side="left", padx=6)
        ttk.Label(box, text="Symbol").grid(row=1, column=0, sticky="w", pady=4)
        cb = ttk.Combobox(box, textvariable=self.v["symbol"], values=list(CP.SYMBOLS), state="readonly", width=16)
        cb.grid(row=1, column=1, sticky="w", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self._draw_preview())
        self.preview = tk.Canvas(box, width=80, height=50, background="#1c1e22", highlightthickness=0)
        self.preview.grid(row=0, column=2, rowspan=2, padx=16)
        ttk.Checkbutton(box, text="Draw labels transparently", variable=self.v["transparent"]).grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))
        ttk.Checkbutton(box, text="Draw labels (for new contacts)", variable=self.v["labels"]).grid(row=3, column=0, columnspan=3, sticky="w")
        ttk.Label(box, text="Contact ID position").grid(row=4, column=0, sticky="w", pady=(8, 2))
        ttk.Combobox(box, textvariable=self.v["lpos"], values=[x.capitalize() for x in CP.LABEL_POSITIONS], state="readonly", width=10).grid(
            row=4, column=1, sticky="w", padx=6, pady=(8, 2))
        ttk.Label(box, text="from the contact target (on the map and on the waterfalls)", foreground="#777").grid(row=4, column=2, sticky="w")
        ttk.Label(f, foreground="#777", wraplength=420, justify="left",
                  text="Symbol and colour apply to all contacts on the map. Which contacts are shown, with a label, a rotated label or a symbol "
                       "is set per contact (or for all at once, with the column headings) in the Contact Manager.").pack(anchor="w", pady=(8, 0))

    def choose_color(self) -> None:
        from tkinter import colorchooser

        rgb, hexv = colorchooser.askcolor(color=self.color, parent=self.top, title="Symbol colour")
        if hexv:
            self.color = CP.valid_colour(hexv, self.color)
            self.swatch.configure(background=self.color)
            self._draw_preview()

    def _draw_preview(self) -> None:
        from .contactsgui import draw_symbol

        self.preview.delete("all")
        draw_symbol(self.preview, 40, 25, self.v["symbol"].get(), self.color, r=8, tags="prev")

    # -- tab: output format ------------------------------------------------------------------------------------
    def _build_output(self, nb) -> None:
        tk, ttk = self.app.tk, self.app.ttk
        f = ttk.Frame(nb, padding=12)
        nb.add(f, text="Contact output format")
        top = ttk.Frame(f)
        top.pack(fill="x")
        ttk.Label(top, text="Template").pack(side="left")
        self.tcombo = ttk.Combobox(top, textvariable=self.v["template"], values=self.ctl.prefs.template_names(), state="readonly", width=26)
        self.tcombo.pack(side="left", padx=6)
        self.tcombo.bind("<<ComboboxSelected>>", lambda e: self.load_template())
        ttk.Button(top, text="Save as…", command=self.save_template).pack(side="left", padx=2)
        ttk.Button(top, text="Delete", command=self.delete_template).pack(side="left", padx=2)
        body = ttk.Frame(f)
        body.pack(fill="both", expand=True, pady=(10, 0))
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        ttk.Label(left, text="Available fields").pack(anchor="w")
        self.avail = tk.Listbox(left, height=16, width=26, exportselection=False)
        self.avail.pack(fill="both", expand=True)
        mid = ttk.Frame(body)
        mid.pack(side="left", padx=8)
        for text, cmd in (("Add >", self.add_field), ("< Remove", self.remove_field), ("Up", lambda: self.move(-1)), ("Down", lambda: self.move(1))):
            ttk.Button(mid, text=text, command=cmd, width=9).pack(pady=3)
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)
        ttk.Label(right, text="Output columns, first to last").pack(anchor="w")
        self.used = tk.Listbox(right, height=16, width=26, exportselection=False)
        self.used.pack(fill="both", expand=True)
        dec = ttk.Frame(f)
        dec.pack(fill="x", pady=(8, 0))
        ttk.Label(dec, text="Measurement values (length, width, height, shadow, scour) in the outputs:").pack(side="left")
        for text, val in (("1 decimal place", "1"), ("2 decimal places", "2")):
            ttk.Radiobutton(dec, text=text, value=val, variable=self.v["dec"]).pack(side="left", padx=(10, 0))
        ttk.Label(f, foreground="#777", wraplength=520, justify="left",
                  text="The template sets the columns of the CSV and GeoJSON exports and of the summary table in the PDF report; the column "
                       "headings are the field names shown above. Columns arranged here "
                       "but not saved under a name are kept as the template 'Custom'.").pack(anchor="w", pady=(8, 0))

    def _fill_lists(self) -> None:
        self.avail.delete(0, "end")
        self._avail_keys = [k for k in CT.FIELDS if k not in self.cols]
        for k in self._avail_keys:
            self.avail.insert("end", CT.FIELDS[k][0])
        self.used.delete(0, "end")
        for k in self.cols:
            self.used.insert("end", CT.FIELDS[k][0])

    def add_field(self) -> None:
        for i in self.avail.curselection():
            self.cols.append(self._avail_keys[int(i)])
        self._fill_lists()

    def remove_field(self) -> None:
        sel = {int(i) for i in self.used.curselection()}
        self.cols = [k for i, k in enumerate(self.cols) if i not in sel]
        self._fill_lists()

    def move(self, step: int) -> None:
        sel = [int(i) for i in self.used.curselection()]
        if len(sel) != 1:
            return
        i, j = sel[0], sel[0] + step
        if 0 <= j < len(self.cols):
            self.cols[i], self.cols[j] = self.cols[j], self.cols[i]
            self._fill_lists()
            self.used.selection_set(j)

    def load_template(self) -> None:
        self.cols = self.ctl.prefs.template_columns(self.v["template"].get())
        self._fill_lists()

    def save_template(self) -> None:
        from tkinter import messagebox, simpledialog

        name = simpledialog.askstring("Save template", "Name of the template:", parent=self.top)
        if not name:
            return
        try:
            self.ctl.prefs.save_template(name, self.cols)
        except ValueError as e:
            messagebox.showerror("Template", str(e), parent=self.top)
            return
        self.ctl.prefs.save()
        self.v["template"].set(self.ctl.prefs.template)
        self.tcombo.configure(values=self.ctl.prefs.template_names())

    def delete_template(self) -> None:
        from tkinter import messagebox

        name = self.v["template"].get()
        try:
            self.ctl.prefs.delete_template(name)
        except ValueError as e:
            messagebox.showerror("Template", str(e), parent=self.top)
            return
        self.ctl.prefs.save()
        self.v["template"].set(self.ctl.prefs.template)
        self.tcombo.configure(values=self.ctl.prefs.template_names())
        self.load_template()
