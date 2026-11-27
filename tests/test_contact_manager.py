"""Contact naming, preferences and output templates, the Contact Manager flags, map symbols, the new picture options."""
import json
import os
import shutil
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from sidescan import contactimage as CI
from sidescan import contactprefs as CP
from sidescan import contacts as CT
from tests.test_contact_editor import _V, _app_with_line, _editor, _pic


def _contact(book, line, **kw):
    base = dict(ping=100, time=1792286755.0, ground_m=-35.0, E=741400.0, N=3649200.0, zone=11, north=True, lat=32.95, lon=-120.4, altitude_m=12.0,
                stream="sub20", cls="Boulder", length_m=2.5, width_m=1.5, height_m=0.8, heading=45.0)
    base.update(kw)
    return book.new_contact(str(line), **base)


# -- naming ------------------------------------------------------------------------------------------
def test_naming_modes():
    t = 1792286755.0
    assert CP.make_name(CP.ContactPrefs(), 7, t, 5.0) == "C007"
    u = CP.ContactPrefs(name_mode="user", root="S2A1_05-OS_BOULDER", start=0, increment=1)
    assert CP.make_name(u, 1, t, 5.0) == "S2A1_05-OS_BOULDER0000" and CP.make_name(u, 12, t, 5.0) == "S2A1_05-OS_BOULDER0011"
    u.leading_zeros, u.start, u.increment = False, 100, 5
    assert CP.make_name(u, 3, t, 5.0) == "S2A1_05-OS_BOULDER110"
    u.sub_class, u.leading_zeros = True, True
    assert CP.make_name(u, 2, t, 5.0, "Rock outcrop") == "ROCK_OUTCROP0105"
    n = CP.ContactPrefs(name_mode="noaa")
    assert CP.make_name(n, 1, t, -3.0) == "291-012555P" and CP.make_name(n, 1, t, 3.0).endswith("S")
    assert CP.make_name(n, 1, t, 3.0, taken=["291-012555S"]) == "291-012555S-2"                # a clash gets a suffix
    assert CP.make_name(CP.ContactPrefs(name_mode="prompt"), 4, t, 1.0) == "C004"


def test_prefs_round_trip_validation_and_templates(tmp_path):
    p = CP.ContactPrefs(folder=str(tmp_path), name_mode="user", root=" my root ", symbol="Box Dot", color="#00ff00", start=5)
    p.save_template("Mine", ["name", "easting", "northing", "bogus", "name", "length_m"])
    p.save()
    q = CP.ContactPrefs.load(str(tmp_path))
    assert q.root == "my_root" and q.symbol == "Box Dot" and q.color == "#00ff00" and q.start == 5
    assert q.template == "Mine" and q.columns() == ["name", "easting", "northing", "length_m"]
    assert "Mine" in q.template_names() and CP.DEFAULT_TEMPLATE in q.template_names()
    with pytest.raises(ValueError):
        q.save_template(CP.DEFAULT_TEMPLATE, ["name"])
    with pytest.raises(ValueError):
        q.save_template("", ["name"])
    with pytest.raises(ValueError):
        q.save_template("Empty", ["bogus"])
    with pytest.raises(ValueError):
        q.delete_template("Short")
    q.delete_template("Mine")
    assert q.template == CP.DEFAULT_TEMPLATE and "Mine" not in q.templates
    bad = CP.ContactPrefs.from_dict({"symbol": "Star", "color": "red", "name_mode": "x", "template": "gone", "increment": 0})
    assert bad.symbol == CP.DEFAULT_SYMBOL and bad.color == CP.DEFAULT_COLOR and bad.name_mode == "default" and bad.template == CP.DEFAULT_TEMPLATE and bad.increment == 1
    (tmp_path / "contactprefs.json").write_text("{not json")
    assert CP.ContactPrefs.load(str(tmp_path)).name_mode == "default"                     # a damaged file does not stop anything


# -- the contact model and exports ---------------------------------------------------------------------
def test_contact_label_stem_and_old_sidecars(tmp_path):
    book = CT.ContactBook()
    c = _contact(book, tmp_path / "L.jsf")
    assert c.name == "C001" and c.stem == "C001" and c.show and c.draw_symbol and c.draw_label and not c.rotate_label
    c.label = "BOULDER0007"
    assert c.name == "BOULDER0007" and c.stem == "C001"                                      # files do not follow the ID
    old = c.to_dict()
    for k in ("label", "show", "rotate_label", "draw_label", "draw_symbol", "heading", "scour_m"):
        old.pop(k)
    d = CT.Contact.from_dict(old)
    assert d.name == "C001" and d.show is True


def test_exports_follow_the_chosen_columns(tmp_path):
    book = CT.ContactBook()
    c = _contact(book, tmp_path / "L.jsf", label="B-1", notes="n")
    cols = ["name", "easting", "northing", "length_m", "width_m", "height_m", "source_file", "lat_dms"]
    CT.to_csv([c], str(tmp_path / "a.csv"), cols)
    head, row = (tmp_path / "a.csv").read_text(encoding="utf-8-sig").splitlines()[:2]
    assert head.split(",") == [CT.field_title(k) for k in cols] and row.split(",")[:6] == ["B-1", "741400.00", "3649200.00", "2.50", "1.50", "0.80"]
    assert "32°" in row
    CT.to_csv([c], str(tmp_path / "d.csv"))                                                   # no list: the old default columns
    assert (tmp_path / "d.csv").read_text(encoding="utf-8-sig").splitlines()[0].split(",") == [CT.field_title(k) for k in CT.CSV_COLUMNS]
    CT.export([c], "csv", str(tmp_path / "b.csv"), columns=["bogus", "class", "name", "class"])
    assert (tmp_path / "b.csv").read_text(encoding="utf-8-sig").splitlines()[0] == "Class 1,Contact ID"
    CT.export([c], "geojson", str(tmp_path / "g.geojson"), columns=["name", "class"])
    props = json.load(open(tmp_path / "g.geojson"))["features"][0]["properties"]
    assert props["Contact ID"] == "B-1" and "Ping" not in props and "ping" not in props
    CT.export([c], "pdf", str(tmp_path / "r.pdf"), columns=["name", "class", "easting", "northing"], title="t")
    assert open(tmp_path / "r.pdf", "rb").read(4) == b"%PDF"


def test_cli_columns_and_template(tmp_path, monkeypatch):
    from sidescan import cli

    line = tmp_path / "L.jsf"
    line.write_bytes(b"")
    cs = CT.ContactSet(str(line))
    cs.contacts.append(CT.Contact(number=1, line="L.jsf", ping=1, time=0.0, ground_m=5.0, E=1.0, N=2.0, zone=11, north=True, lat=1.0, lon=2.0, cls="Rock",
                                  length_m=1.0, path=str(line)))
    cs.dirty = True
    cs.save()
    out = tmp_path / "o.csv"
    assert cli.main(["contacts", str(line), "-o", str(out), "--columns", "name,class,length_m"]) == 0
    assert out.read_text(encoding="utf-8-sig").splitlines() == ["Contact ID,Class 1,Length (m)", "C001,Rock,1.00"]
    monkeypatch.setenv("SIDESCAN_CONFIG_DIR", str(tmp_path / "cfg"))
    p = CP.ContactPrefs(folder=str(tmp_path / "cfg"))
    p.save_template("T", ["class", "name"])
    p.save()
    assert cli.main(["contacts", str(line), "-o", str(out), "--template", "T"]) == 0
    assert out.read_text(encoding="utf-8-sig").splitlines()[0] == "Class 1,Contact ID"
    with pytest.raises(SystemExit):
        cli.main(["contacts", str(line), "-o", str(out), "--columns", "nope"])
    with pytest.raises(SystemExit):
        cli.main(["contacts", str(line), "-o", str(out), "--template", "missing"])


# -- picture options ------------------------------------------------------------------------------
def test_ring_colour_id_label_and_measurements_toggle_change_the_picture():
    pic = _pic(frame=False)
    pic.view.half_m = 10.0
    pic.set_measure("length", (200, 320), (400, 320), 640)
    base = np.asarray(pic.render(300, None, "C001 Boulder", meas=True)).astype(int)
    assert np.abs(base - np.asarray(pic.render(300, None, "C001 Boulder", meas=False)).astype(int)).sum() > 0     # lines off
    pic.view.show_id = False
    assert np.abs(base - np.asarray(pic.render(300, None, "C001 Boulder", meas=True)).astype(int)).sum() > 0      # label off
    pic.view.show_id = True
    pic.view.ring_color = "#00ff00"
    green = np.asarray(pic.render(300, None, "C001 Boulder", meas=True)).astype(int)
    assert np.abs(base - green).sum() > 0 and ((green[..., 1] == 255) & (green[..., 0] == 0) & (green[..., 2] == 0)).any()
    v = CI.ContactView.from_dict({"ring_color": "bad", "show_id": False})
    assert v.ring_color == "#ffd400" and v.show_id is False


def test_editor_attributes_tab_keeps_its_variables_and_ring_colour_and_measure_switch():
    pic = _pic()
    ed = _editor(pic)
    ed.info = [("Contact", "C001"), ("Latitude", "1.0")]
    ed._build_attributes(mock.MagicMock())
    assert len(ed._attr_vars) == 2 and [v.get() for v in ed._attr_vars] == ["C001", "1.0"]       # not left to be garbage collected
    ed.pv = {"half": _V(10.0), "black": _V(0.0), "white": _V(255.0), "gamma": _V(1.0), "palette": _V("Grey"), "frame": _V(True), "marker": _V(True),
             "show_id": _V(False)}
    ed.show_meas = _V(False)
    ed.view_changed()
    assert pic.view.burn is False and pic.view.show_id is False
    with mock.patch.object(ed, "_schedule"):                      # drawing a line no longer ticks 'Show measurements'
        ed.tool.set("length")
        ed.on_press(SimpleNamespace(x=100, y=100))
    assert ed.show_meas.get() is False and pic.view.burn is False


# -- the Contact Manager and the map ----------------------------------------------------------------
class _Canvas:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        if name.startswith("create_"):
            return lambda *a, **k: self.calls.append((name, a, k)) or len(self.calls)
        return lambda *a, **k: None

    def count(self, kind):
        return sum(1 for c in self.calls if c[0] == kind)


def test_every_symbol_draws_and_labels_rotate_upright():
    from sidescan import contactsgui as CG

    for s in CP.SYMBOLS:
        cv = _Canvas()
        CG.draw_symbol(cv, 10, 10, s, "#ff0000")
        assert cv.calls, s
    assert CG.label_angle(None) == 90.0
    for h in (0, 45, 90, 135, 180, 225, 270, 315):
        a = CG.label_angle(h)
        assert not (90 < (a % 360) < 270)                                                          # never upside down


def test_manager_flags_header_toggle_and_map_drawing(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        for k in range(3):
            c = ui.book.new_contact(p, ping=k + 1, time=0.0, ground_m=5.0, E=0.0, N=0.0, zone=11, north=True, lat=1.0, lon=2.0, altitude_m=8.0, stream="s",
                                    cls="Rock", length_m=1.0 + k, width_m=0.5, height_m=0.2, heading=90.0)
            ui.book.save(c)
        ui.open_list()
        cols = [k for k, _, _ in ui.COLUMNS]
        for need in ("display", "rotate", "dlabel", "dsymbol", "size", "length", "width", "height", "x", "y", "source"):
            assert need in cols
        row = ui._row(ui.book.find(2))
        assert row[:4] == ("☑", "☐", "☑", "☑") and row[cols.index("length")] == "2.00" and row[cols.index("size")] == "2.00 x 0.50 x 0.20" and row[cols.index("source")] == p
        assert row[cols.index("x")] == "0.00" and row[cols.index("y")] == "0.00"
        ui.toggle_flag(2, "rotate")
        assert ui.book.find(2).rotate_label is True and CT.ContactSet.load(p).contacts[1].rotate_label is True
        ui.toggle_all("dsymbol")                                         # all were on: all off
        assert not any(c.draw_symbol for c in ui.book.all())
        ui.toggle_all("dsymbol")
        assert all(c.draw_symbol for c in ui.book.all())
        ui.toggle_all("display")
        assert not any(c.show for c in ui.book.all())
        # the map: nothing for contacts that are not displayed, symbols / labels as flagged
        cv = _Canvas()
        app.canvas = cv
        app._size = lambda: (900, 600)
        app.zone_ref = None
        ui.show.set(True)
        fake_view = mock.PropertyMock(return_value=SimpleNamespace(screen=lambda E, N, w, h: (450.0, 300.0)))
        with mock.patch.object(type(app), "view", fake_view), mock.patch.object(ui, "visible", return_value=ui.book.all()):
            ui.place()
            assert cv.calls == []
            ui.toggle_all("display")
            cv.calls.clear()
            ui.place()
            assert cv.count("create_text") == 3 and cv.count("create_line") >= 3                  # cross hairs and labels
            ui.toggle_all("dlabel")
            ui.toggle_all("dsymbol")
            cv.calls.clear()
            ui.place()
            assert cv.calls == []
            ui.toggle_all("dsymbol")
            ui.prefs.symbol = "Solid Circle"
            cv.calls.clear()
            ui.place()
            assert cv.count("create_oval") == 3
        # a rotated label is drawn at an angle
        ui.toggle_all("dlabel")
        cv.calls.clear()
        with mock.patch.object(type(app), "view", fake_view), mock.patch.object(ui, "visible", return_value=[ui.book.find(2)]):
            ui.place()
        assert [k.get("angle") for n, a, k in cv.calls if n == "create_text"] == [0.0]
        ui.prefs.labels_transparent = False
    finally:
        patcher.stop()


def _form(**kw):
    d = {"cls": "Boulder", "cls2": "", "area": "", "block": "", "length": "", "width": "", "shadow": "", "height": "", "scour": "", "tags": "", "notes": "",
         "name": ""}
    d.update(kw)
    return d


def test_pick_uses_naming_rules_and_stable_file_names(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        ui.prefs = CP.ContactPrefs(name_mode="user", root="S2A1_BOULDER", start=0, sub_class=False)
        row, rng = wd.n_pings / 2.0, float(wd.range_m[-1]) * 0.5
        seen = {}

        def suggest(title, vals, g, alt, picture=None, info=None, label="", where=None, nav=(False, False)):
            seen["name"], seen["info"] = vals["name"], dict(info)
            return _form(name=vals["name"])

        with mock.patch.object(ui, "dialog", side_effect=suggest):
            ui.pick(win, row, rng)
        assert seen["name"] == "S2A1_BOULDER0000" and seen["info"]["Contact"] == "S2A1_BOULDER0000"
        (c,) = ui.book.all()
        assert c.name == "S2A1_BOULDER0000" and c.image == "C001.png" and c.capture == "C001.cap.npz" and c.heading is not None and c.draw_label
        # next contact: with class substitution on, the suggested ID takes the class; an ID typed by the user is kept as typed
        ui.prefs.sub_class = True
        with mock.patch.object(ui, "dialog", side_effect=lambda t, vals, *a, **k: _form(cls="Debris", name=vals["name"])):
            ui.pick(win, row + 3, rng)
        assert ui.book.find(2).name == "DEBRIS0001"
        with mock.patch.object(ui, "dialog", side_effect=lambda *a, **k: _form(cls="Debris", name="My own ID")):
            ui.pick(win, row + 6, rng)
        assert ui.book.find(3).name == "My own ID" and os.path.exists(os.path.join(CT.image_dir(p), "C003.png"))
        # editing: the ID follows a class change only while it is still the automatic one; a typed ID wins
        ui._selected = 2
        with mock.patch.object(ui, "dialog", side_effect=lambda *a, **k: _form(cls="Wreck", name="DEBRIS0001")):
            ui.edit_selected()
        assert ui.book.find(2).name == "WRECK0001"
        ui._selected = 3
        with mock.patch.object(ui, "dialog", side_effect=lambda *a, **k: _form(cls="Wreck", name="My own ID")):
            ui.edit_selected()
        assert ui.book.find(3).name == "My own ID"
        with mock.patch.object(ui, "dialog", side_effect=lambda *a, **k: _form(cls="Wreck", name="Renamed")):
            ui.edit_selected()
        assert CT.ContactSet.load(p).contacts[2].name == "Renamed" and os.path.exists(os.path.join(CT.image_dir(p), "C003.png"))
        # export honours the template
        ui.prefs.save_template("Mine", ["name", "easting", "northing", "length_m"])
        with mock.patch("tkinter.filedialog.asksaveasfilename", return_value=str(tmp_path / "c.csv")):
            ui.export_dialog(None)
        assert (tmp_path / "c.csv").read_text(encoding="utf-8-sig").splitlines()[0] == "Contact ID,X (Easting),Y (Northing),Length (m)"
    finally:
        patcher.stop()


# -- the preferences dialog logic ---------------------------------------------------------------------
def test_prefs_dialog_collects_values_and_keeps_unsaved_columns_as_custom(tmp_path):
    from sidescan import contactprefsgui as PG

    ctl = SimpleNamespace(app=SimpleNamespace(), prefs=CP.ContactPrefs(folder=str(tmp_path)), book=CT.ContactBook())
    d = PG.PrefsDialog(ctl)
    d.v = {"mode": _V("user"), "root": _V("MY ROOT"), "zeros": _V(False), "start": _V("10"), "inc": _V("x"), "sub": _V(True), "symbol": _V("Large Circle"),
           "transparent": _V(False), "labels": _V(False), "lpos": _V("Top"), "dec": _V("2"), "template": _V(CP.DEFAULT_TEMPLATE), "sample": _V("")}
    d.color = "#123456"
    d.cols = list(CP.BUILTIN_TEMPLATES[CP.DEFAULT_TEMPLATE])
    p = d.collect()
    assert (p.name_mode, p.root, p.leading_zeros, p.start, p.increment, p.sub_class) == ("user", "MY_ROOT", False, 10, 1, True)
    assert (p.symbol, p.color, p.labels_transparent, p.draw_labels, p.label_position) == ("Large Circle", "#123456", False, False, "top")
    d.v["lpos"].set("nonsense")
    assert d.collect().label_position == "right"                                  # an unknown position falls back
    d.v["lpos"].set("Top")
    assert p.template == CP.DEFAULT_TEMPLATE and "Custom" not in p.templates
    d.cols = ["name", "northing", "easting"]                                     # arranged, not saved under a name
    p = d.collect()
    assert p.template == "Custom" and p.columns() == ["name", "northing", "easting"]
    ctl.place, ctl.refresh_list = mock.MagicMock(), mock.MagicMock()
    d.app = SimpleNamespace(_log=lambda m: None)
    d.apply()
    assert ctl.prefs.template == "Custom" and CP.ContactPrefs.load(str(tmp_path)).columns() == ["name", "northing", "easting"]
    d.cols = ["name", "bogus"]
    d.avail, d.used = mock.MagicMock(), mock.MagicMock()
    d.avail.curselection.return_value = (0,)
    d._avail_keys = ["class"]
    d.cols = ["name"]
    d.add_field()
    assert d.cols == ["name", "class"]
    d.used.curselection.return_value = (1,)
    d.move(-1)
    assert d.cols == ["class", "name"]
    d.remove_field()
    assert d.cols == ["class"]


# -- smooth drawing when zoomed in (map and waterfall) ---------------------------------------------
def _flat_layer(smooth: bool):
    from sidescan import viewer as V

    img = np.zeros((6, 6), np.uint8)
    img[:, 2:] = 200                                              # data on the right three quarters, a hard step in the middle
    img[:, 2] = 100
    ln = SimpleNamespace(img=img, level=img, west=0.0, north_edge=6.0, pixel_m=1.0)
    view = V.View(cx=3.0, cy=3.0, scale=0.05, smooth=smooth)      # 5 cm per screen pixel: 20 screen pixels per mosaic pixel
    return V._render_layer(ln, view, 120, 120)


def test_map_zoomed_in_interpolates_between_mosaic_pixels_unless_switched_off():
    sy, sx, gray, valid = _flat_layer(True)
    row = gray[60]
    assert len(set(np.round(row[valid[60]]).tolist())) > 8                                    # a gradient, not a few flat steps
    sy, sx, gray, valid = _flat_layer(False)
    assert len(set(np.round(gray[60][valid[60]]).tolist())) <= 3                              # hard squares
    sy, sx, g_, v_ = _flat_layer(True)
    assert not np.isnan(g_).any() and g_[v_].min() >= 0 and g_[v_].max() <= 255


def test_waterfall_zoomed_in_interpolates_and_keeps_the_data_edge_clean():
    from sidescan import viewer as V

    img = np.zeros((40, 40), np.uint8)
    img[:, 10:] = 200
    img[:, 10] = 120
    img[20:, 10:] = 0                                              # a no-data corner
    wd = SimpleNamespace(img=img, n_pings=40, n_bins=40, bin_m=1.0, spacing_m=1.0, range_m=np.arange(40.0), ping_number=np.arange(40))
    out = {}
    for smooth in (True, False):
        view = V.WaterfallView(row0=0.0, col0=0.0, ppr=0.1, bpp=0.1, smooth=smooth)          # 10 screen pixels per sample
        im = V.render_waterfall(wd, view, 460, 440, bg=(30, 30, 30))
        out[smooth] = np.asarray(im.convert("L")).astype(int)
    r = out[True][V.MARGIN_TOP + 50, V.MARGIN_LEFT: V.MARGIN_LEFT + 200]
    assert len(set(r.tolist())) > 8 and len(set(out[False][V.MARGIN_TOP + 50, V.MARGIN_LEFT: V.MARGIN_LEFT + 200].tolist())) <= 4
    # no dark halo where the data meets the no-data corner: inside the data the level stays 200 (no blending with the empty cells)
    inner = out[True][V.MARGIN_TOP + 150, V.MARGIN_LEFT + 150: V.MARGIN_LEFT + 300]
    assert inner.min() >= 195


def test_smooth_option_is_on_by_default_and_reaches_both_views():
    from sidescan import viewer as V

    assert V.View().smooth is True and V.WaterfallView().smooth is True


# -- contacts on the waterfall windows, in step with the map ---------------------------------------
def _wf_win(wd, path, cv, w=900, h=600, slant=False):
    """A stand-in for a waterfall window with the real mapping from (row, range) to the canvas."""
    from sidescan import gui
    from sidescan import viewer as V

    win = SimpleNamespace(wd=wd, path=path, canvas=cv, view=V.WaterfallView.default(wd, w, h), _size=lambda: (w, h))
    win._screen_of = lambda row, rng: gui.WaterfallWindow._screen_of(win, row, rng)
    return win


def test_contacts_show_on_the_waterfall_and_follow_the_map_flags(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        row, rng = wd.n_pings / 2.0, float(wd.range_m[-1]) * 0.5
        t = float(np.interp(row, np.arange(wd.n_pings), np.asarray(wd.time, float)))
        c = ui.book.new_contact(p, ping=int(wd.ping_number[int(row)]), time=t, ground_m=rng, E=0.0, N=0.0, zone=11, north=True, lat=1.0, lon=2.0,
                                altitude_m=8.0, stream="s", cls="Rock", heading=90.0)
        other = ui.book.new_contact(str(tmp_path / "other.jsf"), ping=1, time=t, ground_m=rng, E=0.0, N=0.0, zone=11, north=True, lat=1.0, lon=2.0,
                                    altitude_m=8.0, stream="s", cls="Rock")
        cv = _Canvas()
        wf = _wf_win(wd, p, cv)
        top = row - 50.0 * wf.view.ppr                               # the contact is 50 screen rows down in the view
        wf.view.row0 = top
        pos = ui.waterfall_position(c, wf)
        assert pos is not None
        assert pos[1] == pytest.approx(wf._screen_of(row, rng)[1]) and ui.waterfall_position(other, wf) is None   # only the line's own contacts
        ui.show.set(True)
        app._linked_windows = lambda: [wf]
        ui.place_on(wf)
        assert cv.count("create_text") == 1 and cv.count("create_line") + cv.count("create_oval") + cv.count("create_rectangle") >= 1
        # the same flags as the map: not displayed / no label / no symbol
        ui.toggle_flag(c.number, "dlabel")
        cv.calls.clear()
        ui.place_on(wf)
        assert cv.count("create_text") == 0
        ui.toggle_flag(c.number, "dsymbol")
        cv.calls.clear()
        ui.place_on(wf)
        assert cv.calls == []
        ui.toggle_flag(c.number, "dlabel"); ui.toggle_flag(c.number, "dsymbol")
        ui.toggle_flag(c.number, "display")
        cv.calls.clear()
        ui.place_on(wf)
        assert cv.calls == []
        ui.toggle_flag(c.number, "display")
        # the menu switch hides them on the waterfall too
        ui.show.set(False)
        cv.calls.clear()
        ui.place_on(wf)
        assert cv.calls == []
        ui.show.set(True)
        # out of the view: nothing drawn
        wf.view.row0 = row + 5000.0
        assert ui.waterfall_position(c, wf) is None
        # a place() on the map side redraws every open waterfall
        wf.view.row0 = top
        cv.calls.clear()
        with mock.patch.object(ui, "place_map"):
            ui.place()
        assert cv.count("create_text") == 1
        # selecting (here or in the manager) rings it on the waterfall and a click on its mark finds it
        ui.select(c.number)
        assert any(k == "create_oval" and a[2] - a[0] == 24 for k, a, kw in cv.calls)
        assert ui._selected == c.number and ui.contact_at(wf, pos[0] + 5, pos[1] - 4).number == c.number and ui.contact_at(wf, pos[0] + 60, pos[1]) is None
        # the same contact on a slant-range window sits further out (the slant range is longer than the ground range)
        import dataclasses
        wd_s = dataclasses.replace(wd, range_type="slant", bottom_port=None, bottom_stbd=None, altitude=np.full(wd.n_pings, 8.0))
        ws = _wf_win(wd_s, p, cv)
        ws.view.row0 = top
        px = ui.waterfall_position(c, ws)
        assert px is not None and px[0] > pos[0]
    finally:
        patcher.stop()


# -- where the contact ID sits from the target ----------------------------------------------------------
def test_label_position_default_validation_and_anchor():
    from sidescan import contactsgui as CG

    assert CP.ContactPrefs().label_position == "right"
    assert CP.ContactPrefs(label_position="diagonal").validate().label_position == "right"
    assert CP.ContactPrefs.from_dict(CP.ContactPrefs(label_position="top").to_dict()).label_position == "top"
    assert CG.label_anchor("right", 100, 50) == (110, 50, "w") and CG.label_anchor("left", 100, 50) == (90, 50, "e")
    assert CG.label_anchor("top", 100, 50) == (100, 40, "s") and CG.label_anchor("bottom", 100, 50) == (100, 60, "n")
    assert CG.label_anchor("nonsense", 100, 50) == (110, 50, "w")


def test_contact_id_position_on_map_and_waterfall_and_manager_cycle(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        row, rng = wd.n_pings / 2.0, float(wd.range_m[-1]) * 0.5
        t = float(np.interp(row, np.arange(wd.n_pings), np.asarray(wd.time, float)))
        c = ui.book.new_contact(p, ping=1, time=t, ground_m=rng, E=0.0, N=0.0, zone=11, north=True, lat=1.0, lon=2.0, altitude_m=8.0, stream="s", cls="Rock")
        cv = _Canvas()
        app.canvas = cv
        app._size = lambda: (900, 600)
        app.zone_ref = None
        ui.show.set(True)
        fake_view = mock.PropertyMock(return_value=SimpleNamespace(screen=lambda E, N, w, h: (450.0, 300.0)))
        anchors = lambda: [(k["anchor"], a[0], a[1]) for n, a, k in cv.calls if n == "create_text"]
        with mock.patch.object(type(app), "view", fake_view), mock.patch.object(ui, "visible", return_value=[c]):
            for pref, want in (("right", ("w", 460.0, 300.0)), ("left", ("e", 440.0, 300.0)), ("top", ("s", 450.0, 290.0)), ("bottom", ("n", 450.0, 310.0))):
                ui.prefs.label_position = pref
                cv.calls.clear()
                ui.place_map()
                assert anchors() == [want], pref
            # a contact's own setting wins over the preference, and a click in the manager cycles right -> bottom -> left -> top
            ui.prefs.label_position = "right"
            ui.cycle_label_pos(c.number)
            assert c.label_pos == "bottom" and CT.ContactSet.load(p).contacts[0].label_pos == "bottom"
            cv.calls.clear()
            ui.place_map()
            assert anchors() == [("n", 450.0, 310.0)]
            ui.cycle_label_pos(c.number); ui.cycle_label_pos(c.number)
            assert c.label_pos == "top"
            ui.cycle_label_pos(c.number)
            assert c.label_pos == "right"
            ui.cycle_all_label_pos()
            assert c.label_pos == "bottom"
        # the waterfall uses the same position
        wf = _wf_win(wd, p, cv)
        wf.view.row0 = row - 50.0 * wf.view.ppr
        pos = ui.waterfall_position(c, wf)
        cv.calls.clear()
        ui.place_on(wf)
        assert anchors() == [("n", pos[0], pos[1] + 10.0)]
        cols = [k for k, _, _ in ui.COLUMNS]
        assert "lpos" in cols and ui._row(c)[cols.index("lpos")] == "Bottom"
    finally:
        patcher.stop()


# -- selecting a contact with the mouse, its details in the right-hand panel ------------------------------
def test_contact_rows_for_the_panel():
    from sidescan import panel as PN

    assert PN.TABS[-1] == "Contact" and "none selected" in PN.contact_rows(None)[0][1]
    book = CT.ContactBook()
    c = _contact(book, "/tmp/x/L1.jsf", label="B-7", cls2="", notes="sits on a ridge", length_m=2.5, width_m=None, height_m=None)
    rows = dict(PN.contact_rows(c))
    assert rows["Contact ID"] == "B-7" and rows["Class 1"] == "Boulder" and rows["Comments"] == "sits on a ridge"
    assert rows["Length (m)"] == "2.50" and "Width (m)" not in rows and "Class 2" not in rows            # empty fields are left out
    assert rows["Latitude"] == "32.95000000" and "N" in rows["Latitude (DMS)"] and rows["Channel (port / stbd)"] == "port"


def test_a_click_on_the_map_selects_the_contact_and_shows_its_details(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        c1 = ui.book.new_contact(p, ping=1, time=0.0, ground_m=5.0, E=0.0, N=0.0, zone=11, north=True, lat=1.0, lon=2.0, altitude_m=8.0, stream="s", cls="Rock")
        c2 = ui.book.new_contact(p, ping=2, time=0.0, ground_m=6.0, E=50.0, N=0.0, zone=11, north=True, lat=1.0, lon=2.001, altitude_m=8.0, stream="s", cls="Wreck")
        app.canvas = _Canvas()
        app._size = lambda: (900, 600)
        app.zone_ref = None
        ui.show.set(True)
        fake_view = mock.PropertyMock(return_value=SimpleNamespace(screen=lambda E, N, w, h: (300.0 + E * 4.0, 300.0)))   # c1 at x 300, c2 at x 500
        seen = []
        app.panel = SimpleNamespace(show_contact=lambda c: seen.append(None if c is None else c.number))
        with mock.patch.object(type(app), "view", fake_view), mock.patch.object(ui, "visible", return_value=[c1, c2]):
            assert ui.contact_at_map(305, 296).number == 1 and ui.contact_at_map(497, 303).number == 2
            assert ui.contact_at_map(400, 300) is None and ui.contact_at_map(300, 330) is None         # empty water / too far
            c2.show = False
            assert ui.contact_at_map(500, 300) is None                                             # a hidden contact cannot be picked
            c2.show = True
            ui.show.set(False)
            assert ui.contact_at_map(300, 300) is None
            ui.show.set(True)
            # the mouse release on the map: a contact is selected, otherwise the line selection runs
            app.export_ui = SimpleNamespace(picking=False)
            app.mc = SimpleNamespace(release=lambda x, y, w, h: "click", editing=False)
            app.measure_on = SimpleNamespace(get=lambda: False)
            app.status = SimpleNamespace(set=lambda t: seen.append(t))
            with mock.patch.object(app, "_select_at") as sel_line:
                app._release(SimpleNamespace(x=302, y=300))
                assert ui._selected == 1 and seen[0] == 1 and "Rock" in seen[1] and not sel_line.called
                app._release(SimpleNamespace(x=700, y=100))
                assert sel_line.called
            # selecting from a waterfall or the manager shows the same details; clearing the selection clears them
            ui.select(2)
            assert seen[-1] == 2
            ui.select(None)
            assert seen[-1] is None
            # a double click on a contact opens its editor, not the waterfall
            with mock.patch.object(ui, "edit_selected") as ed, mock.patch.object(app, "open_waterfall") as ow:
                app._double(SimpleNamespace(x=500, y=300))
                assert ed.called and not ow.called and ui._selected == 2
    finally:
        patcher.stop()


# -- the names of the fields in the outputs, and the places of the measurements -------------------------------
def test_every_export_names_its_fields_like_the_preferences(tmp_path):
    import csv

    book = CT.ContactBook()
    c = _contact(book, tmp_path / "L.jsf", label="B-1", notes="a note", cls2="Rock")
    cols = ["name", "easting", "northing", "lat", "lon", "dimensions", "length_m", "width_m", "height_m", "class", "notes"]
    CT.to_csv([c], str(tmp_path / "a.csv"), cols)
    head = open(tmp_path / "a.csv", encoding="utf-8-sig").read().splitlines()[0].split(",")
    # the headings are what the Contact Preferences dialog lists, not the internal keys
    assert head == ["Contact ID", "X (Easting)", "Y (Northing)", "Latitude", "Longitude", "Dimension L x W x H (m)", "Length (m)", "Width (m)", "Height (m)",
                    "Class 1", "Comments"]
    row = next(csv.DictReader(open(tmp_path / "a.csv", encoding="utf-8-sig")))
    assert row["Comments"] == "a note" and row["Class 1"] == "Boulder"
    CT.to_geojson([c], str(tmp_path / "a.geojson"), cols)
    props = json.load(open(tmp_path / "a.geojson"))["features"][0]["properties"]
    assert props["Contact ID"] and props["Length (m)"] == 2.5 and props["Comments"] == "a note"
    assert "Latitude" not in props and "lat" not in props                                     # the geometry has the position
    assert set(CT.FIELDS) == set(CT.ALL_COLUMNS) and all(CT.field_title(k) for k in CT.FIELDS)


def test_measurement_values_in_one_or_two_decimals(tmp_path):
    import csv

    book = CT.ContactBook()
    c = _contact(book, tmp_path / "L.jsf", length_m=3.9137, width_m=2.4249, height_m=0.5851, shadow_m=1.2251, scour_m=0.4449)
    cols = ["name", "length_m", "width_m", "height_m", "dimensions", "shadow_m", "scour_m", "easting", "altitude_m"]
    for dec, want in ((2, ["3.91", "2.42", "0.59", "3.91 x 2.42 x 0.59", "1.23", "0.44"]), (1, ["3.9", "2.4", "0.6", "3.9 x 2.4 x 0.6", "1.2", "0.4"])):
        CT.export([c], "csv", str(tmp_path / f"c{dec}.csv"), columns=cols, decimals=dec)
        r = list(csv.reader(open(tmp_path / f"c{dec}.csv", encoding="utf-8-sig")))[1]
        assert r[1:7] == want, (dec, r)
        assert r[7] == "741400.00"                                                           # positions are not measurements: unchanged
        CT.export([c], "geojson", str(tmp_path / f"g{dec}.geojson"), columns=cols, decimals=dec)
        p = json.load(open(tmp_path / f"g{dec}.geojson"))["features"][0]["properties"]
        assert p["Length (m)"] == float(want[0]) and p["Dimension L x W x H (m)"] == want[3]
        CT.export([c], "kml", str(tmp_path / f"k{dec}.kml"), decimals=dec)
        assert f"size L x W x H {want[3]} m" in open(tmp_path / f"k{dec}.kml", encoding="utf-8").read()
        CT.export([c], "pdf", str(tmp_path / f"p{dec}.pdf"), columns=cols, decimals=dec, title="t")
        assert open(tmp_path / f"p{dec}.pdf", "rb").read(4) == b"%PDF"
    # missing values stay empty; anything but 1 and 2 is 2
    d = _contact(book, tmp_path / "M.jsf", length_m=None, width_m=None, height_m=None)
    assert CT.value(d, "length_m", 1) == "" and CT.value(d, "dimensions", 1) == ""
    assert [CT.clean_decimals(v) for v in (1, "1", 2, 3, 0, None, "x")] == [1, 1, 2, 2, 2, 2, 2]
    assert CT.value(c, "length_m", 7) == "3.91"


def test_decimals_preference_is_validated_stored_and_used_by_the_dialog_and_cli(tmp_path, monkeypatch):
    from sidescan import cli

    assert CP.ContactPrefs().decimals == 2 and CP.ContactPrefs(decimals=1).validate().decimals == 1 and CP.ContactPrefs(decimals=5).validate().decimals == 2
    assert CP.ContactPrefs.from_dict(CP.ContactPrefs(decimals=1).to_dict()).decimals == 1
    # the dialog
    from sidescan import contactprefsgui as PG

    d = PG.PrefsDialog(SimpleNamespace(app=SimpleNamespace(), prefs=CP.ContactPrefs(folder=str(tmp_path), decimals=2), book=CT.ContactBook()))
    d.v = {"mode": _V("default"), "root": _V("R"), "zeros": _V(True), "start": _V("1"), "inc": _V("1"), "sub": _V(False), "symbol": _V("Cross Hair"),
           "transparent": _V(True), "labels": _V(True), "lpos": _V("Right"), "dec": _V("2"), "template": _V(CP.DEFAULT_TEMPLATE), "sample": _V("")}
    d.color = "#ff0000"
    d.cols = list(CP.BUILTIN_TEMPLATES[CP.DEFAULT_TEMPLATE])
    d.v["dec"].set("1")
    assert d.collect().decimals == 1
    d.v["dec"].set("junk")
    assert d.collect().decimals == 2
    # the command line: the saved setting, overridden by --decimals
    monkeypatch.setenv("SIDESCAN_CONFIG_DIR", str(tmp_path / "cfg"))
    CP.ContactPrefs(folder=str(tmp_path / "cfg"), decimals=1).save()
    line = tmp_path / "L.jsf"
    line.write_bytes(b"")
    cs = CT.ContactSet(str(line))
    cs.contacts.append(CT.Contact(number=1, line="L.jsf", ping=1, time=0.0, ground_m=5.0, E=1.0, N=2.0, zone=11, north=True, lat=1.0, lon=2.0, cls="Rock",
                                  length_m=1.2345, path=str(line)))
    cs.dirty = True
    cs.save()
    out = tmp_path / "o.csv"
    assert cli.main(["contacts", str(line), "-o", str(out), "--columns", "name,length_m"]) == 0
    assert out.read_text(encoding="utf-8-sig").splitlines()[1] == "C001,1.2"
    assert cli.main(["contacts", str(line), "-o", str(out), "--columns", "name,length_m", "--decimals", "2"]) == 0
    assert out.read_text(encoding="utf-8-sig").splitlines()[1] == "C001,1.23"
