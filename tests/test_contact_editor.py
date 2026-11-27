"""Contact editor: the picture model (zoom, pan, measure, scale frame, capture), the editor window logic on a stub toolkit, and the
pick / edit flow with a real processed waterfall."""
import os
import shutil
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from sidescan import contactimage as CI
from sidescan import contacts as CT


def _wd(n=240, bins=480):
    img = np.full((n, bins), 80, np.uint8)
    img[115:125, 330:342] = 240                                   # a bright object at about +12 m
    img[115:125, 342:362] = 10                                    # and its shadow behind it
    return SimpleNamespace(img=img, spacing_m=0.25, bin_m=0.1, range_m=np.linspace(-24, 24, bins, endpoint=False), range_type="ground",
                           n_pings=n, time=1792286700.0 + np.arange(n), altitude=np.full(n, 10.0), kp=np.linspace(1.0, 1.2, n))


def _pic(**kw):
    wd = _wd()
    cap = CI.Capture.from_waterfall(wd, 120.0, 12.5)
    return CI.ContactPicture(cap, CI.ContactView(**kw))


def test_render_size_frame_and_marker():
    pic = _pic()
    im = pic.render(320, None, "C001 Boulder")
    assert im.size == (320 + 2 * CI.FRAME_PX, 320 + 2 * CI.FRAME_PX)
    pic.view.frame = False
    assert pic.render(320, None).size == (320, 320)
    pic.view.marker = False
    a = np.asarray(pic.render(320, None)).astype(int)
    pic.view.marker = True
    b = np.asarray(pic.render(320, None)).astype(int)
    assert np.abs(a - b).sum() > 0                                # the ring is drawn only when asked


def test_zoom_keeps_the_point_under_the_pointer_and_pan_moves_the_view():
    pic = _pic()
    anchor = (500.0, 200.0)
    before = pic.px_to_m(*anchor, 640)
    pic.zoom(2.0, anchor, 640)
    after = pic.px_to_m(*anchor, 640)
    assert after == pytest.approx(before, abs=1e-6)
    pic.zoom(1e6, None, 640)
    assert pic.view.half_m == CI.MIN_HALF_M
    pic.zoom(1e-9, None, 640)
    assert pic.view.half_m == CI.MAX_HALF_M
    pic.reset_view()
    assert (pic.view.dx, pic.view.dy) == (0.0, 0.0)
    pic.view.half_m = 10.0
    x0 = pic.px_to_m(320, 320, 640)
    pic.pan_px(64, 0, 640)                                         # dragging right shows what is to the left
    assert pic.px_to_m(320, 320, 640)[0] < x0[0]


def test_measurements_give_length_width_shadow_and_height():
    pic = _pic()
    pic.view.half_m = 10.0
    mpp = pic.mpp(640)
    # a 2 m segment across the picture, a 1 m one, and a 3 m shadow going away from the fish
    c = 320.0
    pic.set_measure("length", (c, c), (c + 2.0 / mpp, c), 640)
    pic.set_measure("width", (c, c), (c, c + 1.0 / mpp), 640)
    pic.set_measure("shadow", (c, c), (c + 3.0 / mpp, c), 640)
    v = pic.values(12.5, 10.0)
    assert v["length_m"] == pytest.approx(2.0, abs=0.02) and v["width_m"] == pytest.approx(1.0, abs=0.02)
    assert v["shadow_m"] == pytest.approx(3.0, abs=0.02)
    assert v["height_m"] == pytest.approx(CT.height_from_shadow(v["shadow_m"], 12.5, 10.0), abs=0.02)
    # measurements are in metres, so zooming afterwards does not move or resize them
    pic.zoom(2.0, None, 640)
    assert pic.values(12.5, 10.0)["length_m"] == v["length_m"]
    pic.clear_measure("shadow")
    assert pic.values(12.5, 10.0)["shadow_m"] is None and pic.values(12.5, 10.0)["length_m"] is not None
    assert CI.meas_from_json(CI.meas_to_json(pic.meas)) == pic.meas


def test_capture_round_trip_and_saved_png_burn_flag(tmp_path):
    pic = _pic(palette="Grey")
    p = pic.cap.save(str(tmp_path / "C001.cap.npz"))
    cap2 = CI.Capture.load(p)
    assert np.array_equal(cap2.patch, pic.cap.patch) and cap2.bin_m == pic.cap.bin_m
    pic.set_measure("length", (200, 320), (400, 320), 640)
    pic.view.burn = False
    pic.save_png(str(tmp_path / "a.png"), 400)
    pic.view.burn = True
    pic.save_png(str(tmp_path / "b.png"), 400)
    from PIL import Image
    a, b = (np.asarray(Image.open(tmp_path / n).convert("RGB")).astype(int) for n in ("a.png", "b.png"))
    assert a.shape == b.shape == (400 + 2 * CI.FRAME_PX,) * 2 + (3,) and np.abs(a - b).sum() > 0


def test_view_validation_and_dict_round_trip():
    v = CI.ContactView(half_m=1e6, black=300, white=-5, gamma=0)
    v.validate()
    assert CI.MIN_HALF_M <= v.half_m <= CI.MAX_HALF_M and 0 <= v.black < v.white <= 255 and v.gamma > 0
    assert CI.ContactView.from_dict(v.to_dict()).to_dict() == v.to_dict()
    assert CI.ContactView.from_dict(None).half_m == CI.ContactView().half_m


def test_attribute_rows_and_exports_carry_the_new_fields(tmp_path):
    book = CT.ContactBook()
    line = str(tmp_path / "L1.jsf")
    c = book.new_contact(line, ping=100, time=1792286755.0, ground_m=-35.0, E=741400.0, N=3649200.0, zone=11, north=True, lat=32.95, lon=-120.4,
                         altitude_m=12.0, stream="sub20", cls="Boulder", length_m=2.5, kp=1.234, capture="C001.cap.npz")
    rows = dict(CT.attribute_rows(c))
    assert any("Lat" in k for k in rows) and any("KP" in k for k in rows) and any("Channel" in k for k in rows)
    assert "32° 57' 00.00\" N" in " ".join(rows.values())
    csv = tmp_path / "c.csv"
    CT.to_csv(book.all(), str(csv))
    head = csv.read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert "Channel (port / stbd)" in head and "KP" in head and "Source file" in head and "side" not in head


# -- the editor window on a stub toolkit -------------------------------------------------------
class _V:
    def __init__(self, value=None):
        self._v = value

    def get(self):
        return self._v

    def set(self, v):
        self._v = v


def _editor(pic=None, values=None, ground=12.5, alt=10.0):
    from sidescan import contacteditor as CE

    tk = mock.MagicMock()
    tk.StringVar, tk.DoubleVar, tk.BooleanVar = _V, _V, _V
    app = SimpleNamespace(tk=tk, ttk=mock.MagicMock(), root=mock.MagicMock(), palettes=SimpleNamespace(names=lambda: ["Grey", "Gold"]))
    ed = CE.ContactEditor(app, "t", values or {"cls": "Boulder"}, ground, alt, pic, [("Lat", "1")], "C001 Boulder")
    ed.top = mock.MagicMock()
    ed.canvas = mock.MagicMock()
    ed.img_item = 1
    ed.readout = _V("")
    ed.tool = _V("length")
    ed.h_auto = _V(True)
    ed.working = _V("")
    ed.show_meas = _V(True)
    ed.v = {k: _V("") for k in ("name", "cls", "cls2", "area", "block", "length", "width", "height", "shadow", "scour", "tags")}
    ed.v["cls"].set("Boulder")
    ed.notes = mock.MagicMock()
    ed.notes.get.return_value = " a note \n"
    return ed


def _ev(x, y):
    return SimpleNamespace(x=x, y=y)


def test_dragging_a_length_fills_the_field_and_a_shadow_fills_the_height():
    pic = _pic()
    pic.view.half_m = 10.0
    ed = _editor(pic)
    with mock.patch.object(ed, "_redraw"):
        mpp = pic.mpp(640)
        m = CI.FRAME_PX
        ed.tool.set("length")
        ed.on_press(_ev(m + 300, m + 320))
        ed.on_drag(_ev(m + 300 + 2 / mpp, m + 320))
        ed.on_release(_ev(m + 300 + 2 / mpp, m + 320))
        assert float(ed.v["length"].get()) == pytest.approx(2.0, abs=0.02)
        ed.tool.set("shadow")
        ed.on_press(_ev(m + 300, m + 320))
        ed.on_drag(_ev(m + 300 + 3 / mpp, m + 320))
        ed.on_release(_ev(m + 300 + 3 / mpp, m + 320))
        assert float(ed.v["shadow"].get()) == pytest.approx(3.0, abs=0.02)
        assert float(ed.v["height"].get()) > 0                      # filled from the shadow
        h = ed.v["height"].get()
        ed.h_auto.set(False)                                       # a typed height is left alone
        ed.v["shadow"].set("5")
        ed._recalc_height()
        assert ed.v["height"].get() == h
        ed.tool.set("length")
        ed.on_press(_ev(m + 100, m + 100))                         # a plain click removes that measurement
        ed.on_release(_ev(m + 100, m + 100))
        assert "length" not in pic.meas
        assert ed.v["shadow"].get() != ""


def test_pan_tool_and_wheel_change_the_view_not_the_measurements():
    pic = _pic()
    pic.view.half_m = 10.0
    ed = _editor(pic)
    ed.tool.set("pan")
    with mock.patch.object(ed, "_redraw"), mock.patch.object(ed, "_schedule"):
        x0 = pic.px_to_m(320, 320, 640)
        ed.on_press(_ev(300, 300))
        ed.on_drag(_ev(360, 300))
        ed.on_release(_ev(360, 300))
        assert pic.px_to_m(320, 320, 640) != x0 and not pic.meas
        h = pic.view.half_m
        ed.on_wheel(_ev(300, 300), 120)
        assert pic.view.half_m < h
        ed.on_wheel(_ev(300, 300), -120)
        assert pic.view.half_m == pytest.approx(h)


def test_ok_returns_fields_view_and_measurements_and_no_picture_still_works():
    pic = _pic()
    pic.set_measure("length", (200, 320), (300, 320), 640)
    ed = _editor(pic)
    ed.ok()
    r = ed.result
    assert r["cls"] == "Boulder" and r["notes"] == "a note" and r["view"]["half_m"] == pic.view.half_m and "length" in r["meas"]
    ed2 = _editor(None)
    ed2.ok()
    assert "view" not in ed2.result
    ed2.on_press(_ev(1, 1))                                        # no picture: events are ignored
    ed2.on_wheel(_ev(1, 1), 120)


# -- pick and edit with a real processed waterfall ----------------------------------------------
def _app_with_line(tmp_path, jsf_path):
    from sidescan import gui
    from sidescan import viewer as V
    from tests.test_gui import _Var, _stub_app, _wait

    p = str(tmp_path / "A.jsf")
    shutil.copy(jsf_path, p)
    patcher = mock.patch.dict(sys.modules, _stub_app())
    patcher.start()
    app = gui.App(mock.MagicMock())
    app.canvas = mock.MagicMock()
    app.canvas.winfo_width.return_value = 900
    app.canvas.winfo_height.return_value = 600
    app.import_paths([p])
    app.process_paths([p])
    assert _wait(app, lambda: p in app.results)
    wd = V.load_waterfall(p, app._settings(), ground=True)
    win = SimpleNamespace(wd=wd, path=p, black=_Var(20.0), white=_Var(230.0), raw_mode=False, _gamma=lambda: 1.0, lut=lambda: None)
    return patcher, app, win, wd, p


def test_pick_stores_capture_view_and_measurements_and_edit_reopens_them(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        row, rng = wd.n_pings / 2.0, float(wd.range_m[-1]) * 0.5
        meas = {"length": ((-1.0, 0.0), (1.0, 0.5))}
        form = {"cls": "Boulder", "length": "2.06", "width": "", "shadow": "", "height": "", "tags": "", "notes": "n",
                "view": CI.ContactView(half_m=15.0, black=20, white=230, palette="Grey", burn=True).to_dict(), "meas": CI.meas_to_json(meas)}
        with mock.patch.object(ui, "dialog", return_value=form) as dlg:
            ui.pick(win, row, rng)
        kw = dlg.call_args.kwargs
        assert isinstance(kw["picture"], CI.ContactPicture) and kw["picture"].view.black == 20.0 and kw["info"]
        (c,) = ui.book.all()
        d = CT.image_dir(p)
        assert os.path.exists(os.path.join(d, c.capture)) and os.path.exists(os.path.join(d, c.image))
        assert c.view["half_m"] == 15.0 and c.meas["length"]
        # reload from disk: the capture, view and measurements come back
        c2 = CT.ContactSet.load(p).contacts[0]
        assert c2.capture == c.capture and c2.view["half_m"] == 15.0 and c2.meas == c.meas
        pic = ui._load_picture(c2)
        assert pic.view.half_m == 15.0 and pic.meas["length"] == meas["length"] and np.array_equal(pic.cap.patch, kw["picture"].cap.patch)
        # edit: change the view in the editor; the saved picture is made again from the capture
        from PIL import Image
        before = Image.open(os.path.join(d, c.image)).size
        ui.open_list()
        ui._selected = 1
        seen = {}

        def fake(title, vals, g, alt, picture=None, info=None, label="", **kw):
            seen["pic"], seen["half"] = picture, picture.view.half_m
            return {**form, "notes": "again", "view": {**form["view"], "half_m": 30.0, "frame": False}, "meas": {}}

        with mock.patch.object(ui, "dialog", side_effect=fake):
            ui.edit_selected()
        assert seen["pic"] is not None and seen["half"] == 15.0
        c3 = ui.book.find(1)
        assert c3.notes == "again" and c3.view["half_m"] == 30.0 and c3.meas == {}
        assert Image.open(os.path.join(d, c3.image)).size[0] < before[0]            # no frame any more
        # the report uses that picture
        with mock.patch("tkinter.filedialog.asksaveasfilename", return_value=str(tmp_path / "r.pdf")):
            ui.export_dialog("pdf")
        assert open(tmp_path / "r.pdf", "rb").read(4) == b"%PDF"
    finally:
        patcher.stop()


def test_a_contact_without_a_capture_still_edits(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        c = ui.book.new_contact(p, ping=1, time=0.0, ground_m=5.0, E=0.0, N=0.0, zone=11, north=True, lat=1.0, lon=2.0, altitude_m=8.0, stream="sub20", cls="Rock")
        ui.book.save(c)
        ui._selected = c.number
        got = {}

        def fake(title, vals, g, alt, picture=None, info=None, label="", **kw):
            got["pic"] = picture
            return {"cls": "Wreck", "length": "", "width": "", "shadow": "", "height": "", "tags": "", "notes": ""}

        with mock.patch.object(ui, "dialog", side_effect=fake):
            ui.edit_selected()
        assert got["pic"] is None and ui.book.find(c.number).cls == "Wreck"
    finally:
        patcher.stop()


# -- slant-range waterfalls, the cursor readout, image tools, the extra entries, previous / next ----------
def test_capture_from_a_slant_range_waterfall_is_in_ground_range():
    n, bins = 100, 600
    img = np.full((n, bins), 80, np.uint8)
    rng = np.linspace(0, 30, bins, endpoint=False)
    slant = float(np.hypot(12.0, 10.0))                            # an object 12 m out, the fish 10 m up
    col = int(slant / 0.05)
    img[48:53, col - 4:col + 4] = 250
    wd = SimpleNamespace(img=img, spacing_m=0.25, bin_m=0.05, range_m=rng, range_type="slant", n_pings=n, time=np.arange(n) * 1.0,
                         altitude=np.full(n, 10.0), bottom_port=None, bottom_stbd=None)
    cap = CI.Capture.from_waterfall(wd, 50.0, slant)
    assert cap.patch[int(cap.cy), int(cap.cx)] == 250                  # the object is at the contact position of the patch
    # a 1 m wide bright bar at 12 m on the ground must be about 1 m wide in the patch (in slant range it would be 0.78 m)
    img[:, :] = 80
    lo, hi = np.hypot(11.5, 10.0), np.hypot(12.5, 10.0)
    img[:, int(lo / 0.05): int(hi / 0.05)] = 250
    cap = CI.Capture.from_waterfall(wd, 50.0, slant)
    row = cap.patch[int(cap.cy)]
    assert (row == 250).sum() * cap.bin_m == pytest.approx(1.0, abs=0.1)


def test_cursor_info_uses_the_track_heading_for_position():
    from sidescan import geo

    pic = _pic()
    c = CT.Contact(number=1, line="L", ping=1000, time=0.0, ground_m=20.0, E=500000.0, N=3600000.0, zone=11, north=True, lat=0.0, lon=0.0,
                   altitude_m=10.0, heading=90.0)                      # heading east: starboard is south, forward is east
    i = pic.cursor_info(0.0, 0.0, c)
    assert i["ground_m"] == 20.0 and i["slant_m"] == pytest.approx(np.hypot(20, 10)) and i["ping"] == 1000
    i = pic.cursor_info(3.0, 4.0, c)
    assert i["E"] == pytest.approx(500004.0) and i["N"] == pytest.approx(3600000.0 - 3.0)
    la, lo = geo.utm_to_latlon(np.array([i["E"]]), np.array([i["N"]]), 11, True)
    assert i["lat"] == pytest.approx(la[0]) and i["lon"] == pytest.approx(lo[0])
    assert i["ping"] == pytest.approx(1000 + 4.0 / pic.cap.spacing_m)
    c.heading = None                                                    # an old contact: ranges only
    i = pic.cursor_info(1.0, 1.0, c)
    assert i["lat"] is None and i["ground_m"] == 21.0


def test_invert_equalise_and_auto_stretch_change_the_picture_not_the_capture():
    pic = _pic()
    base = pic.field_rgb(200).astype(int)
    pic.view.invert = True
    inv = pic.field_rgb(200).astype(int)
    valid = base.sum(axis=2) > 3 * 31
    assert np.abs((255 - base) - inv)[valid].max() <= 1
    pic.view.invert = False
    pic.view.equalize = True
    assert np.abs(pic.field_rgb(200).astype(int) - base).sum() > 0
    pic.view.equalize = False
    pic.auto_stretch()
    assert pic.view.black > 0 and pic.view.white < 255 and pic.view.white > pic.view.black
    assert CI.ContactView.from_dict(pic.view.to_dict()).invert is False


def test_new_entries_are_parsed_and_exported(tmp_path):
    from sidescan import contactsgui as CG

    kw = CG.parse_fields({"cls": "Boulder", "cls2": " Rock ", "area": "A1", "block": "B7", "scour": "0,3"}, -20.0, 10.0)
    assert kw["cls2"] == "Rock" and kw["area"] == "A1" and kw["block"] == "B7" and kw["scour_m"] == 0.3
    with pytest.raises(ValueError, match="Scour depth"):
        CG.parse_fields({"scour": "x"}, 1.0, 1.0)
    book = CT.ContactBook()
    c = book.new_contact(str(tmp_path / "L.jsf"), ping=1, time=0.0, ground_m=5.0, E=1.0, N=2.0, zone=11, north=True, lat=1.0, lon=2.0, heading=45.0, **kw)
    CT.to_csv([c], str(tmp_path / "x.csv"))
    head, row = (tmp_path / "x.csv").read_text(encoding="utf-8-sig").splitlines()[:2]
    d = dict(zip(head.split(","), row.split(",")))
    assert d["Class 2"] == "Rock" and d["Area"] == "A1" and d["Block"] == "B7" and d["Scour (m)"] == "0.30" and d["Track heading"] == "45.0"


def test_editor_shows_the_height_working_and_go_to_the_next_contact():
    pic = _pic()
    pic.view.half_m = 10.0
    ed = _editor(pic, ground=125.0, alt=18.9)
    ed.v["shadow"].set("2.91")
    ed._recalc_height()
    assert "2.91" in ed.working.get() and "18.90" in ed.working.get() and "125.00" in ed.working.get()
    assert float(ed.v["height"].get()) == pytest.approx(2.91 * 18.9 / (125.0 + 2.91), abs=0.005)
    ed.ok(1)
    assert ed.result["go"] == 1
    ed.ok()
    assert "go" not in ed.result


def test_edit_steps_to_the_next_contact_and_saves_each(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        for k in range(3):
            c = ui.book.new_contact(p, ping=k + 1, time=0.0, ground_m=5.0, E=0.0, N=0.0, zone=11, north=True, lat=1.0, lon=2.0, altitude_m=8.0, stream="s", cls="Rock")
            ui.book.save(c)
        ui._selected = 1
        seen = []

        def fake(title, vals, g, alt, picture=None, info=None, label="", where=None, nav=(False, False), **kw):
            seen.append((title, nav))
            go = 1 if len(seen) < 3 else 0
            return {"cls": f"K{len(seen)}", "cls2": "", "area": "", "block": "", "length": "", "width": "", "shadow": "", "height": "", "scour": "",
                    "tags": "", "notes": "", "go": go}

        with mock.patch.object(ui, "dialog", side_effect=fake):
            ui.edit_selected()
        assert [s[0] for s in seen] == ["Edit C001", "Edit C002", "Edit C003"]
        assert [s[1] for s in seen] == [(False, True), (True, True), (True, False)]
        assert [ui.book.find(k).cls for k in (1, 2, 3)] == ["K1", "K2", "K3"]
    finally:
        patcher.stop()


def _white_runs(row, lo=40):
    runs, s = [], None
    for x, v in enumerate(list(row) + [False]):
        if v and s is None:
            s = x
        if not v and s is not None:
            if x - s >= lo:
                runs.append((s, x - 1))
            s = None
    return runs


def test_one_scale_at_a_time_and_it_is_true():
    """The graduated frame is the scale when it is on; the bar only when it is off; both are drawn at the picture's own metres per pixel."""
    size = 640
    pic = _pic(half_m=16.0, frame=True)
    m = pic.mpp(size)
    im = np.asarray(pic.render(size, None).convert("L")).astype(int)
    M = CI.FRAME_PX
    assert not any(_white_runs(im[M + size - 14] > 200))           # no bar inside the picture beside the frame
    ticks = [x for x in range(im.shape[1]) if im[M + size + 4, x] > 200]  # major ticks below the picture
    step = CI.nice_step(2 * 16.0)
    gaps = np.diff(ticks)
    assert len(gaps) >= 3 and np.all(np.abs(gaps * m - step) < 2 * m)
    pic.view.frame = False
    im = np.asarray(pic.render(size, None).convert("L")).astype(int)
    runs = _white_runs(im[size - 14] > 200)
    assert len(runs) == 1
    bar = max(x for x in CI._NICE if x <= 2 * 16.0 / 4.0)
    assert abs((runs[0][1] - runs[0][0] + 1) * m - bar) < 2 * m


def test_match_waterfall_returns_to_the_look_the_waterfall_had():
    pic = _pic(black=30.0, white=210.0, gamma=1.4, invert=True, wf=[30.0, 210.0, 1.4, True])
    pic.auto_stretch()
    pic.view.equalize = True
    pic.view.invert = False
    pic.match_waterfall()
    v = pic.view
    assert (v.black, v.white, v.gamma, v.invert, v.equalize) == (30.0, 210.0, 1.4, True, False)
    assert CI.ContactView.from_dict(v.to_dict()).wf == [30.0, 210.0, 1.4, True]      # kept with the contact
    plain = _pic(black=50.0)                                                         # an old contact without it: plain levels
    plain.match_waterfall()
    assert (plain.view.black, plain.view.white, plain.view.gamma) == (0.0, 255.0, 1.0)


def test_picked_contact_starts_with_the_waterfall_display(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        win.black.set(35.0), win.white.set(190.0)
        win._gamma = lambda: 1.0 / 1.5
        app.mc.scale.invert = True
        ui = app.contacts_ui
        with mock.patch.object(ui, "dialog", return_value=None) as dlg:
            ui.pick(win, wd.n_pings / 2.0, float(wd.range_m[-1]) * 0.5)
        v = dlg.call_args.kwargs["picture"].view
        assert (v.black, v.white, round(v.gamma, 3), v.invert) == (35.0, 190.0, 1.5, True) and v.wf == [35.0, 190.0, 1.5, True]
    finally:
        patcher.stop()


# -- measurements shown one at a time; moving the target -----------------------------------------------
def test_measurements_are_off_by_default_and_only_the_tool_in_use_is_drawn():
    assert CI.ContactView().burn is False
    pic = _pic(half_m=10.0)
    pic.view.frame = False
    pic.view.marker = False
    pic.set_measure("length", (200, 320), (440, 320), 640)
    pic.set_measure("width", (320, 200), (320, 440), 640)
    px = lambda m: np.asarray(pic.render(320, None, "", meas=m)).astype(int)
    none, both, only_len, only_wid = px(False), px(True), px(("length",)), px(("width",))
    assert np.abs(none - both).sum() > 0 and np.abs(only_len - none).sum() > 0 and np.abs(only_wid - none).sum() > 0
    assert np.abs(only_len - only_wid).sum() > 0 and np.abs(both - only_len).sum() > 0
    assert np.array_equal(px(()), none)
    ed = _editor(pic)
    ed.where = SimpleNamespace()
    ed.tool.set("length")
    assert ed._shown_measures() == ("length",)
    ed.tool.set("width")                                          # the finished length is gone while the width is drawn
    assert ed._shown_measures() == ("width",)
    ed.tool.set("pan")
    assert ed._shown_measures() is False
    pic.view.burn = True                                          # 'Show measurements' ticked: all of them, and in the saved picture
    ed.tool.set("width")
    assert ed._shown_measures() is True


def _moving_editor():
    pic = _pic()
    ed = _editor(pic)
    ed.can_move = True
    ed.where = SimpleNamespace(ground_m=12.5, altitude_m=10.0, ping=120, heading=90.0, E=500000.0, N=4000000.0, zone=11, north=True)
    ed.target_text = _V("")
    ed._attr_vars = [_V("old"), _V("old"), _V("old")]
    ed.info = [("Contact", "C001"), ("Ground range", "12.50 m from the track"), ("Ping number", "120")]
    return pic, ed


def test_move_target_tool_places_the_ring_and_reports_the_offset():
    pic, ed = _moving_editor()
    ed.tool.set("target")
    m = pic.mpp(640)
    ed._redraw = lambda: None                                     # (no ImageTk in the sandbox)
    with mock.patch.object(ed, "_schedule"):
        ed.on_press(_ev(320 + 40 + 2.0 / m, 320 + 40 - 1.0 / m))      # 2 m to starboard, 1 m earlier along the track (frame offset 40 px)
        ed.on_release(_ev(320 + 40 + 2.0 / m, 320 + 40 - 1.0 / m))
    assert pic.target == pytest.approx((2.0, -1.0), abs=0.02) and not pic.meas       # no measurement was drawn
    assert "starboard" in ed.target_text.get() and "earlier" in ed.target_text.get() and "ping 116" in ed.target_text.get()
    assert ed._attr_vars[1].get().startswith("14.5") and ed._attr_vars[2].get() == "116"      # attributes follow the target
    ed.nudge_target(1, 0)
    assert pic.target[0] == pytest.approx(2.0 + m, abs=0.03)
    ed.ok()
    assert ed.result["target"] == pytest.approx(list(pic.target), abs=1e-3)
    ed.reset_target()
    assert not pic.target_moved and ed._attr_vars[1].get() == "12.50 m from the track" and ed._attr_vars[2].get() == "120"
    ed.ok()
    assert "target" not in ed.result                                # an unmoved target adds nothing
    # drawing the ring: a moved target shows the original pick as a cross and the ring at the new place
    pic.set_target(3.0, 0.0)
    a = np.asarray(pic.render(320, None, "", editing=True)).astype(int)
    b = np.asarray(pic.render(320, None, "", editing=False)).astype(int)
    assert np.abs(a - b).sum() > 0


def test_recentre_moves_the_origin_of_capture_view_and_measurements():
    pic = _pic(half_m=10.0)
    pic.view.dx, pic.view.dy = 1.0, -2.0
    pic.set_measure("length", (300, 320), (400, 320), 640)
    seg = pic.meas["length"]
    ex0 = pic.cap.extent_m
    pic.recentre(2.0, -1.0)
    ex1 = pic.cap.extent_m
    assert ex1[0] == pytest.approx(ex0[0] - 2.0, abs=0.11) and ex1[2] == pytest.approx(ex0[2] + 1.0, abs=0.26)        # the patch is where it was
    assert (pic.view.dx, pic.view.dy) == pytest.approx((-1.0, -1.0), abs=1e-6)
    assert pic.meas["length"][0] == pytest.approx((seg[0][0] - 2.0, seg[0][1] + 1.0), abs=1e-6)
    assert pic.target == (0.0, 0.0)
    # the same spot of the seabed: the level at the new origin is the level that was 2 m across / 1 m earlier before
    pic2 = _pic()
    f1 = pic2.field_rgb(160)
    pic3 = _pic()
    pic3.recentre(0.0, 0.0)
    assert np.array_equal(f1, pic3.field_rgb(160))


def test_move_contact_follows_the_track_and_can_be_undone_by_failure():
    from sidescan import crosslink as XL
    from sidescan.geo import utm_to_latlon

    t = np.arange(0.0, 100.0, 1.0)
    geom = XL.LineGeometry(t + 1000.0, np.full(t.size, 500000.0), 4000000.0 + 2.0 * t, np.zeros(t.size), 11, True)   # north at 2 m/s, heading 0
    c = CT.Contact(number=1, line="L", ping=500, time=1050.0, ground_m=20.0, E=500020.0, N=4000100.0, zone=11, north=True, lat=0.0, lon=0.0, heading=0.0)
    assert CT.move_contact(c, 1.5, 4.0, geom, spacing_m=2.0)
    assert c.ground_m == pytest.approx(21.5) and c.time == pytest.approx(1052.0) and c.ping == 502
    assert (c.E, c.N) == pytest.approx((500021.5, 4000104.0), abs=1e-6)               # starboard of a north-going track is east
    la, lo = utm_to_latlon(np.array([c.E]), np.array([c.N]), 11, True)
    assert (c.lat, c.lon) == pytest.approx((float(la[0]), float(lo[0])))
    # beyond the end of the track the time is held at the end; without a track, or with no move, nothing changes
    before = (c.time, c.ground_m, c.E, c.N)
    assert not CT.move_contact(c, 1.0, 1.0, None) and not CT.move_contact(c, 0.0, 0.0, geom)
    assert (c.time, c.ground_m, c.E, c.N) == before
    c2 = CT.Contact(number=2, line="L", ping=1, time=5000.0, ground_m=5.0, E=0.0, N=0.0, zone=11, north=True, lat=0.0, lon=0.0)   # outside the track
    assert not CT.move_contact(c2, 1.0, 1.0, geom) and c2.ground_m == 5.0 and c2.time == 5000.0


def test_moving_the_target_in_the_editor_moves_the_contact_and_re_centres_its_picture(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        row, rng = wd.n_pings / 2.0, float(wd.range_m[-1]) * 0.5
        meas = {"length": ((-1.0, 0.0), (1.0, 0.5))}
        form = {"cls": "Boulder", "length": "2.06", "width": "", "shadow": "", "height": "", "tags": "", "notes": "", "name": "",
                "view": CI.ContactView(half_m=15.0, black=20, white=230, palette="Grey", burn=True, dx=1.0, dy=0.5).to_dict(),
                "meas": CI.meas_to_json(meas)}
        with mock.patch.object(ui, "dialog", return_value=form):
            ui.pick(win, row, rng)
        c0 = ui.book.all()[0]
        old = (c0.ground_m, c0.time, c0.ping, c0.E, c0.N, c0.lat, c0.lon)
        cap0 = CI.Capture.load(os.path.join(CT.image_dir(p), c0.capture))
        seen = {}

        def fake(title, vals, g, alt, picture=None, info=None, label="", **kw):
            seen["can_move"] = kw.get("can_move")
            return {**form, "target": [2.0, 3.0]}

        ui.open_list()
        ui._selected = 1
        with mock.patch.object(ui, "dialog", side_effect=fake):
            ui.edit_selected()
        assert seen["can_move"] is True
        c = ui.book.find(1)
        assert c.ground_m == pytest.approx(old[0] + 2.0) and c.time > old[1] and (c.E, c.N) != (old[3], old[4]) and (c.lat, c.lon) != (old[5], old[6])
        d = float(np.hypot(c.E - old[3], c.N - old[4]))
        assert d == pytest.approx(np.hypot(2.0, 3.0), abs=0.3)                          # moved by about the offset on the ground
        assert c.ping == old[2] + int(round(3.0 / cap0.spacing_m))
        # the sidecar has the new position, and the stored capture, view and measurement are re-expressed from it
        c2 = CT.ContactSet.load(p).contacts[0]
        assert (c2.ground_m, c2.time, c2.E, c2.N) == (c.ground_m, c.time, c.E, c.N)
        cap = CI.Capture.load(os.path.join(CT.image_dir(p), c2.capture))
        assert cap.cx == pytest.approx(cap0.cx + 2.0 / cap0.bin_m) and cap.cy == pytest.approx(cap0.cy + 3.0 / cap0.spacing_m)
        assert c2.view["dx"] == pytest.approx(1.0 - 2.0) and c2.view["dy"] == pytest.approx(0.5 - 3.0)
        assert c2.meas["length"][0] == [pytest.approx(-1.0 - 2.0), pytest.approx(0.0 - 3.0)]
        # an edit without a target leaves the position alone
        with mock.patch.object(ui, "dialog", return_value={**form, "view": c2.view, "meas": c2.meas}):
            ui.edit_selected()
        assert (ui.book.find(1).E, ui.book.find(1).N, ui.book.find(1).time) == (c.E, c.N, c.time)
        # without the line's track the editor is told it cannot move the target, and a target that arrives anyway is refused
        with mock.patch.object(app, "link_geometry", return_value=None), mock.patch.object(ui, "dialog", side_effect=fake):
            ui.edit_selected()
        assert seen["can_move"] is False and (ui.book.find(1).E, ui.book.find(1).N) == (c.E, c.N)
    finally:
        patcher.stop()


def test_a_new_contact_can_be_placed_by_moving_the_target_before_saving(tmp_path, jsf_path):
    patcher, app, win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        ui = app.contacts_ui
        row, rng = wd.n_pings / 2.0, float(wd.range_m[-1]) * 0.5
        base = {"cls": "Boulder", "length": "", "width": "", "shadow": "", "height": "", "tags": "", "notes": "", "name": "",
                "view": CI.ContactView(half_m=15.0).to_dict(), "meas": {}}
        with mock.patch.object(ui, "dialog", return_value=base):
            ui.pick(win, row, rng)
        with mock.patch.object(ui, "dialog", return_value={**base, "target": [-1.5, 2.0]}):
            ui.pick(win, row, rng)
        a, b = ui.book.all()
        assert b.ground_m == pytest.approx(a.ground_m - 1.5) and b.time > a.time
        assert float(np.hypot(b.E - a.E, b.N - a.N)) == pytest.approx(2.5, abs=0.3)
        cap_a, cap_b = (CI.Capture.load(os.path.join(CT.image_dir(p), x.capture)) for x in (a, b))
        assert cap_b.cx == pytest.approx(cap_a.cx - 1.5 / cap_a.bin_m)
    finally:
        patcher.stop()
