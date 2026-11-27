"""Tk side of the contacts: the pick from a waterfall, the dialog, the markers on the map and the contact list window. The data and
the exports are in :mod:`sidescan.contacts` (tested without a display)."""
from __future__ import annotations

import os
from typing import Tuple, Dict, List, Optional

import numpy as np

from . import contacteditor as CE
from . import contactimage as CI
from . import contactprefs as CP
from . import contacts as CT
from . import crosslink as XL
from . import viewer as V

MARK_COLOR = "#ffd400"  # the highlight of the contact selected in the Contact Manager
MARK_TAG = "contactmark"
# Contact Manager columns that are check boxes: column key -> contact attribute, heading
FLAG_COLUMNS = {"display": ("show", "Display"), "rotate": ("rotate_label", "Rotate Label"), "dlabel": ("draw_label", "Draw Label"),
                "dsymbol": ("draw_symbol", "Draw Symbol")}
POS_COLUMN = "lpos"  # click cycles the position of the contact ID: right, bottom, left, top
CHECKED, UNCHECKED, MIXED = "\u2611", "\u2610", "\u25a3"


def draw_symbol(cv, x: float, y: float, symbol: str, color: str, r: float = 6.0, tags: str = MARK_TAG, width: int = 2) -> None:
    """One of the contact symbols (``contactprefs.SYMBOLS``) on a canvas, centred on (x, y)."""
    kw = dict(outline=color, width=width, tags=tags)
    line = dict(fill=color, width=width, tags=tags)
    if symbol == "Solid Circle":
        cv.create_oval(x - r, y - r, x + r, y + r, fill=color, **kw)
    elif symbol == "Box":
        cv.create_rectangle(x - r, y - r, x + r, y + r, **kw)
    elif symbol == "Circle Dot":
        cv.create_oval(x - r, y - r, x + r, y + r, **kw)
        cv.create_oval(x - 1.5, y - 1.5, x + 1.5, y + 1.5, fill=color, **kw)
    elif symbol == "Box Dot":
        cv.create_rectangle(x - r, y - r, x + r, y + r, **kw)
        cv.create_oval(x - 1.5, y - 1.5, x + 1.5, y + 1.5, fill=color, **kw)
    elif symbol == "Circle Cross":
        cv.create_oval(x - r, y - r, x + r, y + r, **kw)
        cv.create_line(x - r, y, x + r, y, **line)
        cv.create_line(x, y - r, x, y + r, **line)
    elif symbol == "Box Cross":
        cv.create_rectangle(x - r, y - r, x + r, y + r, **kw)
        cv.create_line(x - r, y - r, x + r, y + r, **line)
        cv.create_line(x - r, y + r, x + r, y - r, **line)
    elif symbol == "Cross Hair":
        cv.create_line(x - 1.6 * r, y, x + 1.6 * r, y, **line)
        cv.create_line(x, y - 1.6 * r, x, y + 1.6 * r, **line)
    elif symbol == "Large Circle":
        cv.create_oval(x - 2 * r, y - 2 * r, x + 2 * r, y + 2 * r, **kw)
    else:  # Hollow Circle
        cv.create_oval(x - r, y - r, x + r, y + r, **kw)


def label_anchor(pos: str, x: float, y: float, gap: float = 10.0) -> Tuple[float, float, str]:
    """Where the contact ID is drawn and how it is anchored (Tk anchor) for ``pos`` = right / left / top / bottom of the target at (x, y)."""
    return {"left": (x - gap, y, "e"), "top": (x, y - gap, "s"), "bottom": (x, y + gap, "n")}.get(pos, (x + gap, y, "w"))


def label_angle(heading: Optional[float]) -> float:
    """Angle (degrees counter-clockwise from east) of a label drawn along the track, upright to read."""
    ang = (90.0 - float(heading)) % 360.0 if heading is not None else 90.0
    return ang - 180.0 if 90.0 < ang <= 270.0 else ang


def _num(text: str, label: str) -> Optional[float]:
    t = str(text).strip().replace(",", ".")
    if not t:
        return None
    try:
        v = float(t)
    except ValueError:
        raise ValueError(f"{label} must be a number (got '{text}')") from None
    if v < 0:
        raise ValueError(f"{label} cannot be negative")
    return v


def parse_fields(f: Dict[str, str], ground_m: float, altitude_m: Optional[float]) -> dict:
    """The values typed in the contact dialog -> keyword arguments for a contact. The height is worked out from the shadow if it is
    not typed and the shadow and the fish altitude are known."""
    out = dict(cls=str(f.get("cls", "Other")).strip() or "Other", length_m=_num(f.get("length", ""), "Length"),
               width_m=_num(f.get("width", ""), "Width"), height_m=_num(f.get("height", ""), "Height"),
               shadow_m=_num(f.get("shadow", ""), "Shadow length"), tags=str(f.get("tags", "")).strip(), notes=str(f.get("notes", "")).strip(),
               scour_m=_num(f.get("scour", ""), "Scour depth"), cls2=str(f.get("cls2", "")).strip(), area=str(f.get("area", "")).strip(),
               block=str(f.get("block", "")).strip())
    if out["height_m"] is None and out["shadow_m"] and altitude_m and altitude_m > 0:
        out["height_m"] = round(CT.height_from_shadow(out["shadow_m"], ground_m, altitude_m), 2)
    return out


class ContactsController:
    def __init__(self, app):
        self.app = app
        self.book = CT.ContactBook()
        self.prefs = CP.ContactPrefs.load(getattr(getattr(app, "palettes", None), "folder", "") or "")
        self.show = app.tk.BooleanVar(value=True)
        self.win = None
        self._selected: Optional[int] = None

    # -- lines coming and going -----------------------------------------------------------
    def load(self, path: str) -> None:
        n = len(self.book.line(path).contacts)
        if n:
            self.app._log(f"{os.path.basename(path)}: {n} contact(s) loaded.")

    def forget(self, path: str) -> None:
        self.book.forget(path)

    def visible(self) -> List[CT.Contact]:
        a = self.app
        return [c for c in self.book.all() if a.checked.get(c.path, True) and c.path in a.kind]

    # -- picking ------------------------------------------------------------------------------
    def pick(self, win, row: float, range_m: float) -> None:
        """A click on a waterfall in contact mode: ask for the details, then store the contact with its picture."""
        from .geo import utm_to_latlon

        a, wd = self.app, win.wd
        geom = a.link_geometry(win.path, wd)
        if geom is None or wd is None:
            a._log("Cannot place a contact: this line has no usable track yet (process the file first).")
            return
        r = int(np.clip(round(row), 0, wd.n_pings - 1))
        t = float(np.interp(row, np.arange(wd.n_pings), np.asarray(wd.time, float)))
        if not np.isfinite(t):
            a._log("Cannot place a contact: this ping has no time.")
            return
        g = XL.ground_range_at(wd, row, range_m)
        E, N = XL.position_on_track(geom, t, g)
        la, lo = utm_to_latlon(np.array([E]), np.array([N]), geom.zone, geom.north)
        alt = XL._bottom_at(wd, row, range_m) or None
        heading = float(geom.at(t)[2])
        base = dict(ping=int(wd.ping_number[r]), time=t, ground_m=float(g), E=float(E), N=float(N), zone=int(geom.zone), north=bool(geom.north),
                    lat=float(la[0]), lon=float(lo[0]), altitude_m=float(alt) if alt else None, stream=str(wd.stream), heading=heading)
        title = (f"New contact: {os.path.basename(win.path)}, ping {base['ping']}, {abs(g):.1f} m {'port' if g < 0 else 'starboard'}")
        try:
            base["kp"] = float(wd.kp[r]) if getattr(wd, "kp", None) is not None and np.isfinite(wd.kp[r]) else None
        except (IndexError, TypeError, ValueError):
            base["kp"] = None
        cap = CI.Capture.from_waterfall(wd, row, range_m)
        sc = a.mc.scale
        inv = bool(sc.invert) if sc is not None else False  # the waterfall's palette may be reversed: show the picture the same way
        gam = 1.0 / max(win._gamma(), 1e-3) if not win.raw_mode else 1.0
        view = CI.ContactView(black=float(win.black.get()), white=float(win.white.get()), gamma=gam, invert=inv,
                              palette=sc.palette if sc is not None else "Grey")
        view.wf = [float(win.black.get()), float(win.white.get()), float(gam), inv]
        pic = CI.ContactPicture(cap, view)
        preview = CT.Contact(number=self.book.next_number(), line=os.path.basename(win.path), **{k: v for k, v in base.items() if k != "kp"}, kp=base["kp"])
        preview.path = os.path.abspath(win.path)
        number = self.book.next_number()
        taken = {x.name for x in self.book.all()}
        name0 = CP.make_name(self.prefs, number, t, g, "", taken)
        preview.label = name0
        fields = self.dialog(title, {"cls": "Boulder", "name": name0}, g, base["altitude_m"], picture=pic, info=CT.attribute_rows(preview),
                             label=name0 + "  Boulder", where=preview)
        if fields is None:
            return
        try:
            kw = parse_fields(fields, g, base["altitude_m"])
        except ValueError as e:
            a._log(f"Contact not saved: {e}")
            return
        typed = str(fields.get("name", "")).strip()
        if not typed or (typed == name0 and self.prefs.sub_class):  # the class may be part of the ID
            typed = CP.make_name(self.prefs, number, t, g, kw["cls"], taken)
        c = self.book.new_contact(win.path, **base, **kw, label=typed, draw_label=self.prefs.draw_labels)
        shift = self._apply_target(c, fields, geom, cap.spacing_m)
        self._store_picture(c, pic, fields, cap, shift)
        self.book.save(c)
        a._log(f"{c.name} ({c.cls}) saved: {c.lat:.6f}, {c.lon:.6f}, line {c.line}, ping {c.ping}.")
        self.place()
        self.refresh_list()

    def _store_picture(self, c: CT.Contact, pic: Optional[CI.ContactPicture], fields: Dict, cap: Optional[CI.Capture] = None,
                       shift: Optional[Tuple[float, float]] = None) -> None:
        """Save the capture and the picture of a contact (view and measurements as set in the editor) beside its line. ``shift``: the contact
        was moved by that many metres (across, along): the capture, view and measurements are re-expressed from the new position."""
        a = self.app
        if pic is None:
            return
        if "view" in fields:
            pic.view = CI.ContactView.from_dict(fields["view"])
            pic.meas = CI.meas_from_json(fields.get("meas"))
        if shift is not None:
            pic.recentre(*shift)
            cap = pic.cap  # the capture's origin moved: store it again
        d = CT.image_dir(c.path)
        try:
            os.makedirs(d, exist_ok=True)
            if cap is not None:
                c.capture = f"{c.stem}.cap.npz"
                cap.save(os.path.join(d, c.capture))
            c.image = f"{c.stem}.png"
            pic.save_png(os.path.join(d, c.image), 720, CI.lut_for(pic.view.palette), f"{c.name}  {c.cls}")
            c.view, c.meas = pic.view.to_dict(), CI.meas_to_json(pic.meas)
        except OSError as e:
            c.image = ""
            a._log(f"{c.name}: the picture could not be saved ({e}).")
        self.book.sets[os.path.abspath(c.path)].dirty = True

    # -- dialog -------------------------------------------------------------------------------
    def dialog(self, title: str, values: Dict[str, str], ground_m: float, altitude_m: Optional[float], picture: Optional[CI.ContactPicture] = None,
               info: Optional[list] = None, label: str = "", where: Optional[CT.Contact] = None, nav: Tuple[bool, bool] = (False, False),
               can_move: bool = True) -> Optional[Dict[str, str]]:
        """The contact editor (picture with measuring tools, details, attributes). Returns the typed values, or None on Cancel. ``where`` is the
        contact (for the position under the cursor); ``nav`` says whether a previous / next contact exists (the result then may carry ``go``);
        ``can_move``: the target may be moved (the result then may carry ``target``, the offset in metres across / along)."""
        return CE.ContactEditor(self.app, title, values, ground_m, altitude_m, picture, info, label, where, nav, can_move).run()

    def _apply_target(self, c: CT.Contact, fields: Dict, geom, spacing_m: Optional[float]):
        """The target moved in the editor: the contact's ground range, ping time and position move with it. Returns the ``(across, along)`` shift
        in metres that was applied (the picture has to be re-centred by it), or None."""
        t = fields.get("target")
        if not t:
            return None
        try:
            tx, ty = float(t[0]), float(t[1])
        except (TypeError, ValueError, IndexError):
            return None
        if CT.move_contact(c, tx, ty, geom, spacing_m):
            self.book.sets[os.path.abspath(c.path)].dirty = True
            self.app._log(f"{c.name} moved {abs(tx):.2f} m {'stbd' if tx >= 0 else 'port'}, {abs(ty):.2f} m along: {c.lat:.6f}, {c.lon:.6f}.")
            return tx, ty
        self.app._log(f"{c.name}: the target could not be moved (the line's track is not available here); the position is unchanged.")
        return None

    # -- the map ------------------------------------------------------------------------------
    def place(self) -> None:
        """Draw the contacts on the map and on every open waterfall, so that the two always show the same contacts."""
        self.place_map()
        self.place_waterfalls()

    # -- the waterfall windows ---------------------------------------------------------------
    def waterfall_position(self, c: CT.Contact, win) -> Optional[Tuple[float, float]]:
        """Canvas position of a contact on a waterfall window of its line, or None (other line, outside the data, outside the view).
        The row follows the ping time, the column the ground range (corrected to slant range on a slant-range waterfall), so a contact
        picked on one frequency shows at the same place on the other."""
        wd = getattr(win, "wd", None)
        if wd is None or os.path.abspath(win.path) != os.path.abspath(c.path) or wd.n_pings < 2:
            return None
        t = np.asarray(wd.time, float)
        if not (np.isfinite(t[0]) and np.isfinite(t[-1])) or not (t[0] - 1.0 <= c.time <= t[-1] + 1.0):
            return None
        row = float(np.interp(c.time, t, np.arange(wd.n_pings)))
        g = float(c.ground_m)
        rng = g
        if getattr(wd, "range_type", "ground") == "slant":
            alt = XL._bottom_at(wd, row, g) or (c.altitude_m or 0.0)
            rng = float(np.sign(g) * np.hypot(g, alt))
        x, y = win._screen_of(row, rng)
        w, h = win._size()
        if not (V.MARGIN_LEFT <= x <= w and V.MARGIN_TOP <= y <= h):
            return None
        return float(x), float(y)

    def place_on(self, win) -> None:
        """Draw the contacts of the window's line on its canvas: symbol and ID as on the map, the selected one ringed."""
        cv = getattr(win, "canvas", None)
        if cv is None:
            return
        cv.delete(MARK_TAG)
        if not self.show.get() or getattr(win, "wd", None) is None:
            return
        pf = self.prefs
        for c in self.book.all():
            if not c.show or not (c.draw_symbol or c.draw_label):
                continue
            pos = self.waterfall_position(c, win)
            if pos is None:
                continue
            x, y = pos
            if c.number == self._selected:
                cv.create_oval(x - 12, y - 12, x + 12, y + 12, outline=MARK_COLOR, width=2, tags=MARK_TAG)
            if c.draw_symbol:
                draw_symbol(cv, x, y, pf.symbol, pf.color)
            if c.draw_label:
                lx, ly, anc = label_anchor(self.label_position(c), x, y)
                item = cv.create_text(lx, ly, text=c.name, anchor=anc, fill=pf.color, font=("Segoe UI", 9, "bold"), tags=MARK_TAG)
                if not pf.labels_transparent:
                    try:
                        bx = cv.bbox(item)
                        if bx:
                            bg = cv.create_rectangle(bx[0] - 2, bx[1] - 1, bx[2] + 2, bx[3] + 1, fill="#101418", outline="", tags=MARK_TAG)
                            cv.tag_lower(bg, item)
                    except Exception:  # noqa: BLE001
                        pass

    def label_position(self, c: CT.Contact) -> str:
        """Where the ID of a contact is drawn: its own setting, else the preference."""
        return c.label_pos if c.label_pos in CP.LABEL_POSITIONS else self.prefs.label_position

    def place_waterfalls(self) -> None:
        wins = getattr(self.app, "_linked_windows", None)
        for win in (wins() if callable(wins) else []):
            self.place_on(win)

    def contact_at(self, win, x: float, y: float, tol: float = 12.0) -> Optional[CT.Contact]:
        """The contact whose mark on the waterfall window is within ``tol`` pixels of a canvas point (the nearest), or None."""
        best, bd = None, tol
        for c in self.book.all():
            if not c.show:
                continue
            pos = self.waterfall_position(c, win)
            if pos is None:
                continue
            d = float(np.hypot(pos[0] - x, pos[1] - y))
            if d <= bd:
                best, bd = c, d
        return best

    def select(self, number: Optional[int]) -> None:
        """Select a contact (in the Contact Manager, on the map and on the waterfalls)."""
        self._selected = number
        self._announce()
        if self.win is not None:
            try:
                if number is not None and self.tree.exists(str(number)):
                    self.tree.selection_set(str(number))
                    self.tree.see(str(number))
                elif number is None:
                    self.tree.selection_set(())
            except Exception:  # noqa: BLE001  (the manager was closed)
                pass
        self.place()

    def map_position(self, c: CT.Contact, w: int, h: int) -> Optional[Tuple[float, float]]:
        """Screen position of a contact on the map, or None if it is off the screen."""
        from .geo import latlon_to_utm

        a = self.app
        E, N = c.E, c.N
        if a.zone_ref is not None and c.zone != a.zone_ref:
            e2, n2, _, _ = latlon_to_utm(np.array([c.lat]), np.array([c.lon]), a.zone_ref, a.north_ref if a.north_ref is not None else True)
            E, N = float(e2[0]), float(n2[0])
        x, y = (float(q) for q in a.view.screen(E, N, w, h))
        return (x, y) if (-20 <= x <= w + 20 and -20 <= y <= h + 20) else None

    def contact_at_map(self, x: float, y: float, tol: float = 12.0) -> Optional[CT.Contact]:
        """The displayed contact whose mark on the map is within ``tol`` pixels of a point (the nearest), or None."""
        if not self.show.get():
            return None
        w, h = self.app._size()
        best, bd = None, tol
        for c in self.visible():
            if not c.show:
                continue
            pos = self.map_position(c, w, h)
            if pos is None:
                continue
            d = float(np.hypot(pos[0] - x, pos[1] - y))
            if d <= bd:
                best, bd = c, d
        return best

    def place_map(self) -> None:
        """Draw the contacts of the ticked lines on the map: the symbol and the ID, as set per contact in the Contact Manager and in the
        Contact Preferences (symbol, colour, transparent labels)."""
        a = self.app
        cv = a.canvas
        cv.delete(MARK_TAG)
        if not self.show.get():
            return
        w, h = a._size()
        pf = self.prefs
        for c in self.visible():
            if not c.show:
                continue
            pos = self.map_position(c, w, h)
            if pos is None:
                continue
            x, y = pos
            sel = c.number == self._selected
            if sel:
                cv.create_oval(x - 12, y - 12, x + 12, y + 12, outline=MARK_COLOR, width=2, tags=MARK_TAG)
            if c.draw_symbol:
                draw_symbol(cv, x, y, pf.symbol, pf.color)
            if c.draw_label:
                lx, ly, anc = label_anchor(self.label_position(c), x, y)
                kw = dict(text=c.name, anchor=anc, fill=pf.color, font=("Segoe UI", 9, "bold"), tags=MARK_TAG)
                if c.rotate_label:
                    kw["angle"] = label_angle(c.heading)
                item = cv.create_text(lx, ly, **kw)
                if not pf.labels_transparent:
                    try:
                        bx = cv.bbox(item)
                        if bx:
                            bg = cv.create_rectangle(bx[0] - 2, bx[1] - 1, bx[2] + 2, bx[3] + 1, fill="#101418", outline="", tags=MARK_TAG)
                            cv.tag_lower(bg, item)
                    except Exception:  # noqa: BLE001  (a canvas without bbox: the label stays unframed)
                        pass

    # -- Contact Manager ----------------------------------------------------------------------
    COLUMNS = (("display", "Display", 70), ("rotate", "Rotate Label", 90), ("dlabel", "Draw Label", 80), ("dsymbol", "Draw Symbol", 90), ("lpos", "ID Position", 85),
               ("class", "Class 1", 100), ("class2", "Class 2", 90), ("size", "L x W x H (m)", 140), ("length", "Length (m)", 75), ("width", "Width (m)", 75), ("height", "Height (m)", 75),
               ("x", "X (Easting)", 90), ("y", "Y (Northing)", 100), ("lat", "Latitude", 90), ("lon", "Longitude", 95), ("line", "Line", 170),
               ("source", "Source file", 260), ("ping", "Ping", 60), ("side", "Side", 50), ("range", "Range (m)", 70), ("notes", "Notes", 220))

    def open_list(self) -> None:
        tk, ttk = self.app.tk, self.app.ttk
        if self.win is not None:
            try:
                self.win.lift()
                self.refresh_list()
                return
            except Exception:  # noqa: BLE001  (closed)
                self.win = None
        top = self.win = tk.Toplevel(self.app.root)
        top.title("Contact Manager")
        top.geometry("1180x460")
        top.protocol("WM_DELETE_WINDOW", self._close_list)
        cols = tuple(k for k, _, _ in self.COLUMNS)
        holder = ttk.Frame(top)
        holder.pack(fill="both", expand=True, padx=6, pady=6)
        self.tree = ttk.Treeview(holder, columns=cols, show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="Contact ID")
        self.tree.column("#0", width=150, stretch=False)
        for k, text, wd in self.COLUMNS:
            if k in FLAG_COLUMNS:
                self.tree.heading(k, text=text, command=lambda key=k: self.toggle_all(key))
                self.tree.column(k, width=wd, anchor="center", stretch=False)
            elif k == POS_COLUMN:
                self.tree.heading(k, text=text, command=self.cycle_all_label_pos)
                self.tree.column(k, width=wd, anchor="center", stretch=False)
            else:
                self.tree.heading(k, text=text)
                self.tree.column(k, width=wd, stretch=(k == "notes"), anchor="e" if k in ("length", "width", "height", "x", "y", "ping", "range") else "w")
        sb = ttk.Scrollbar(holder, orient="vertical", command=self.tree.yview)
        sbx = ttk.Scrollbar(top, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=sb.set, xscrollcommand=sbx.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        sbx.pack(fill="x", padx=6)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._picked())
        self.tree.bind("<Button-1>", self._tree_click, add="+")
        self.tree.bind("<Double-1>", self._tree_double)
        bar = ttk.Frame(top)
        bar.pack(fill="x", padx=6, pady=(4, 6))
        for text, cmd in (("Edit…", self.edit_selected), ("Delete", self.delete_selected), ("Show on map", self.goto_selected),
                          ("Update positions from tracks", self.recompute_all)):
            ttk.Button(bar, text=text, command=cmd).pack(side="left", padx=2)
        ttk.Button(bar, text="Report (PDF)…", command=lambda: self.export_dialog("pdf")).pack(side="right", padx=2)
        ttk.Button(bar, text="Export…", command=lambda: self.export_dialog(None)).pack(side="right", padx=2)
        ttk.Button(bar, text="Preferences…", command=self.open_prefs).pack(side="right", padx=2)
        self.refresh_list()

    def _close_list(self) -> None:
        try:
            self.win.destroy()
        finally:
            self.win = None

    def _row(self, c: CT.Contact) -> tuple:
        flags = tuple(CHECKED if getattr(c, FLAG_COLUMNS[k][0]) else UNCHECKED for k in ("display", "rotate", "dlabel", "dsymbol"))
        flags += (self.label_position(c).capitalize(),)
        num = lambda v: "" if v is None else f"{v:.2f}"  # noqa: E731
        return flags + (c.cls, c.cls2, c.size_text(), num(c.length_m), num(c.width_m), num(c.height_m), f"{c.E:.2f}", f"{c.N:.2f}", f"{c.lat:.6f}", f"{c.lon:.6f}",
                        c.line, c.path, c.ping, c.side, f"{abs(c.ground_m):.1f}", c.notes.replace("\n", " "))

    def _heading_texts(self) -> None:
        items = self.book.all()
        for k, (attr, text) in FLAG_COLUMNS.items():
            on = sum(1 for c in items if getattr(c, attr))
            glyph = UNCHECKED if on == 0 else (CHECKED if on == len(items) else MIXED)
            self.tree.heading(k, text=f"{glyph} {text}")

    def refresh_list(self) -> None:
        if self.win is None:
            return
        self.tree.delete(*self.tree.get_children())
        for c in self.book.all():
            self.tree.insert("", "end", iid=str(c.number), text=c.name, values=self._row(c))
        self._heading_texts()
        if self._selected is not None and self.tree.exists(str(self._selected)):
            self.tree.selection_set(str(self._selected))

    def set_flag(self, c: CT.Contact, key: str, value: bool) -> None:
        self.book.update(c.number, **{FLAG_COLUMNS[key][0]: bool(value)})

    def toggle_flag(self, number: int, key: str) -> None:
        c = self.book.find(number)
        if c is None or key not in FLAG_COLUMNS:
            return
        self.set_flag(c, key, not getattr(c, FLAG_COLUMNS[key][0]))
        self.book.save(c)
        if self.win is not None:
            self.tree.item(str(number), values=self._row(c))
            self._heading_texts()
        self.place()

    def set_label_pos(self, c: CT.Contact, pos: str) -> None:
        self.book.update(c.number, label_pos=pos if pos in CP.LABEL_POSITIONS else "")

    def cycle_label_pos(self, number: int) -> None:
        """A click on the ID Position cell: the ID moves to the next side of the contact target (right, bottom, left, top)."""
        c = self.book.find(number)
        if c is None:
            return
        order = CP.LABEL_POSITIONS
        self.set_label_pos(c, order[(order.index(self.label_position(c)) + 1) % len(order)])
        self.book.save(c)
        if self.win is not None:
            self.tree.item(str(number), values=self._row(c))
        self.place()

    def cycle_all_label_pos(self) -> None:
        """A click on the ID Position heading: all IDs to the next side after the first contact's (so they end on the same side)."""
        items = self.book.all()
        if not items:
            return
        order = CP.LABEL_POSITIONS
        nxt = order[(order.index(self.label_position(items[0])) + 1) % len(order)]
        for c in items:
            self.set_label_pos(c, nxt)
        self.book.save()
        self.refresh_list()
        self.place()

    def toggle_all(self, key: str) -> None:
        """A click on a check-box heading: all contacts on, or all off when they are all on."""
        items = self.book.all()
        if not items or key not in FLAG_COLUMNS:
            return
        value = not all(getattr(c, FLAG_COLUMNS[key][0]) for c in items)
        for c in items:
            self.set_flag(c, key, value)
        self.book.save()
        self.refresh_list()
        self.place()

    def _tree_click(self, e):
        if self.tree.identify_region(e.x, e.y) != "cell":
            return None
        try:
            idx = int(self.tree.identify_column(e.x)[1:]) - 1
            key = self.COLUMNS[idx][0]
            iid = self.tree.identify_row(e.y)
        except (ValueError, IndexError):
            return None
        if key in FLAG_COLUMNS and iid:
            self.toggle_flag(int(iid), key)
            return "break"
        if key == POS_COLUMN and iid:
            self.cycle_label_pos(int(iid))
            return "break"
        return None

    def _tree_double(self, e):
        if self.tree.identify_region(e.x, e.y) == "cell" and self.tree.identify_column(e.x) != "#0":
            try:
                if self.COLUMNS[int(self.tree.identify_column(e.x)[1:]) - 1][0] in tuple(FLAG_COLUMNS) + (POS_COLUMN,):
                    return "break"
            except (ValueError, IndexError):
                pass
        self.edit_selected()
        return None

    def _picked(self) -> None:
        sel = self.tree.selection()
        self._selected = int(sel[0]) if sel else None
        self._announce()
        self.place()

    def _announce(self) -> None:
        """Show the details of the selected contact in the Contact tab of the properties panel on the right."""
        panel = getattr(self.app, "panel", None)
        show = getattr(panel, "show_contact", None)
        if callable(show):
            show(self.selected_contact())

    def open_prefs(self) -> None:
        """Contacts > Contact Preferences and Settings."""
        from . import contactprefsgui as CPG

        CPG.PrefsDialog(self).run()

    def selected_contact(self) -> Optional[CT.Contact]:
        return self.book.find(self._selected) if self._selected is not None else None

    def edit_selected(self) -> None:
        c = self.selected_contact()
        if c is None:
            self.app._log("Select a contact in the list first.")
            return
        while c is not None:
            vals = dict(name=c.name, cls=c.cls, cls2=c.cls2, area=c.area, block=c.block, length=c.length_m, width=c.width_m, height=c.height_m, shadow=c.shadow_m,
                        scour=c.scour_m, tags=c.tags, notes=c.notes)
            pic = self._load_picture(c)
            geom = self.app.link_geometry(c.path, None) if c.path in self.app.results else None
            allc = self.book.all()
            i = next((k for k, x in enumerate(allc) if x.number == c.number), 0)
            fields = self.dialog(f"Edit {c.name}", vals, c.ground_m, c.altitude_m, picture=pic, info=CT.attribute_rows(c), label=f"{c.name}  {c.cls}",
                                 where=c, nav=(i > 0, i < len(allc) - 1), can_move=geom is not None)
            if fields is None:
                break
            try:
                kw = parse_fields(fields, c.ground_m, c.altitude_m)
            except ValueError as e:
                self.app._log(f"Contact not changed: {e}")
                break
            old_cls, old_name = c.cls, c.name
            typed = str(fields.get("name", "")).strip() or old_name
            if typed == old_name and self.prefs.sub_class and self.prefs.name_mode == "user" and kw["cls"] != old_cls:
                taken = {x.name for x in self.book.all() if x.number != c.number}  # the ID follows the class while it is still the automatic one
                if old_name == CP.make_name(self.prefs, c.number, c.time, c.ground_m, old_cls, taken):
                    typed = CP.make_name(self.prefs, c.number, c.time, c.ground_m, kw["cls"], taken)
            self.book.update(c.number, label=typed, **kw)
            shift = self._apply_target(c, fields, geom, pic.cap.spacing_m if pic is not None else None)
            self._store_picture(c, pic, fields, None, shift)
            self.book.save(c)
            go = fields.get("go")
            c = allc[i + go] if go in (-1, 1) and 0 <= i + go < len(allc) else None
            if c is not None:
                self._selected = c.number
        self.refresh_list()
        self.place()

    def _load_picture(self, c: CT.Contact) -> Optional[CI.ContactPicture]:
        """The capture of a contact as an editable picture (None if it has none)."""
        if not (c.capture and c.path):
            return None
        p = os.path.join(CT.image_dir(c.path), c.capture)
        try:
            cap = CI.Capture.load(p)
        except (OSError, ValueError, KeyError):
            return None
        return CI.ContactPicture(cap, CI.ContactView.from_dict(c.view), CI.meas_from_json(c.meas))

    def delete_selected(self) -> None:
        c = self.selected_contact()
        if c is None:
            return
        from tkinter import messagebox

        if messagebox.askyesno("Delete contact", f"Delete {c.name} ({c.cls}, {c.line})?"):
            self.book.delete(c.number)
            self._selected = None
            self.refresh_list()
            self.place()

    def goto_selected(self) -> None:
        c = self.selected_contact()
        if c is None:
            return
        a = self.app
        a.view.cx, a.view.cy = float(c.E), float(c.N)
        a.user_moved = True
        a.request_redraw()

    def recompute_all(self) -> None:
        """Positions of all contacts again from the current (filtered, edited) track of their lines."""
        a = self.app
        done = 0
        for c in self.book.all():
            geom = a.link_geometry(c.path, None) if c.path in a.results else None
            if geom is not None and CT.update_position(c, geom):
                done += 1
        self.book.save()
        a._log(f"Updated the position of {done} of {len(self.book.all())} contact(s) from the current tracks.")
        self.refresh_list()
        self.place()

    # -- export -------------------------------------------------------------------------------
    def export_dialog(self, fmt: Optional[str]) -> None:
        from tkinter import filedialog

        items = self.book.all()
        if not items:
            self.app._log("There are no contacts to export.")
            return
        if fmt is None:
            types = [(CT.EXPORTERS[k][0], "*" + CT.EXPORTERS[k][1]) for k in ("csv", "geojson", "kml", "shp")]
            f = filedialog.asksaveasfilename(title="Export contacts", defaultextension=".csv", filetypes=types, initialfile="contacts.csv")
            if not f:
                return
            fmt = {".csv": "csv", ".geojson": "geojson", ".kml": "kml", ".shp": "shp"}.get(os.path.splitext(f)[1].lower(), "csv")
        else:
            f = filedialog.asksaveasfilename(title="Contact report", defaultextension=".pdf", filetypes=[("PDF", "*.pdf")], initialfile="contacts_report.pdf")
            if not f:
                return
        try:
            files = CT.export(items, fmt, f, columns=self.prefs.columns(), decimals=self.prefs.decimals, **({"title": "Side scan sonar contacts"} if fmt == "pdf" else {}))
        except (OSError, ValueError) as e:
            self.app._log(f"Export failed: {e}")
            return
        self.app._log(f"{len(items)} contact(s) written to " + ", ".join(os.path.basename(x) for x in files))
