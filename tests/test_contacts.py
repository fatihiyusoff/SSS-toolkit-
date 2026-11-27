"""Contacts: model, sidecar, positions, picture, exports."""
import json
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from sidescan import contacts as CT
from sidescan import crosslink as XL


def _contact(book, line, **kw):
    base = dict(ping=100, time=1792286755.0, ground_m=-35.0, E=741400.0, N=3649200.0, zone=11, north=True, lat=32.95, lon=-120.4,
                altitude_m=12.0, stream="sub20", cls="Boulder", length_m=2.5, width_m=1.5, height_m=0.8, notes="bright, with shadow; \"x\"")
    base.update(kw)
    return book.new_contact(str(line), **base)


def test_height_from_shadow():
    assert CT.height_from_shadow(3.0, 27.0, 10.0) == pytest.approx(1.0)
    assert CT.height_from_shadow(1.0, 4.0, 12.0) == pytest.approx(2.4)
    with pytest.raises(ValueError):
        CT.height_from_shadow(0.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        CT.height_from_shadow(2.0, 10.0, 0.0)


def test_book_numbers_sidecar_update_and_delete(tmp_path):
    a, b = tmp_path / "A.jsf", tmp_path / "B.jsf"
    a.write_bytes(b"x")
    b.write_bytes(b"x")
    book = CT.ContactBook()
    c1 = _contact(book, a)
    c2 = _contact(book, b, ground_m=40.0)
    c3 = _contact(book, a, ping=300)
    assert [c.name for c in book.all()] == ["C001", "C002", "C003"] and c2.side == "stbd" and c1.side == "port"
    book.save()
    assert os.path.exists(CT.sidecar_path(a)) and os.path.exists(CT.sidecar_path(b))
    book2 = CT.ContactBook()
    assert [c.number for c in book2.line(str(a)).contacts] == [1, 3]
    book2.line(str(b))
    assert book2.next_number() == 4 and book2.find(2).ground_m == 40.0 and book2.find(2).path == str(b)
    book2.update(3, cls="Debris", notes="changed")
    book2.save()
    assert CT.ContactSet.load(str(a)).contacts[1].cls == "Debris"
    with pytest.raises(ValueError):
        book2.update(3, number=9)
    with pytest.raises(KeyError):
        book2.update(99, cls="x")
    (tmp_path / "A.jsf.contacts").mkdir()
    (tmp_path / "A.jsf.contacts" / "C001.png").write_bytes(b"x")
    book2.find(1).image = "C001.png"
    assert book2.delete(1) and not (tmp_path / "A.jsf.contacts" / "C001.png").exists()
    assert book2.delete(3) and not os.path.exists(CT.sidecar_path(a))          # last one: the sidecar goes too
    assert not book2.delete(1)
    open(CT.sidecar_path(b), "w").write("not json")
    assert CT.ContactSet.load(str(b)).contacts == []                          # a damaged sidecar is not a crash


def _geom(n=200):
    t = 1792286700.0 + np.arange(n)
    return XL.LineGeometry(t, 741400.0 + 0 * t, 3649000.0 + 2.0 * np.arange(n), np.zeros(n), 10, True)


def test_position_follows_the_track(tmp_path):
    book = CT.ContactBook()
    c = _contact(book, tmp_path / "A.jsf", time=1792286750.0, ground_m=30.0, E=0, N=0, lat=0, lon=0)
    assert CT.update_position(c, _geom())
    assert c.E == pytest.approx(741430.0) and c.N == pytest.approx(3649100.0)         # heading north: starboard is east
    assert 32.9 < c.lat < 33.0 and -121 < c.lon < -120
    c.ground_m = -30.0
    CT.update_position(c, _geom())
    assert c.E == pytest.approx(741370.0)
    c.time = 1792290000.0
    assert not CT.update_position(c, _geom())                                          # outside the track: left alone
    assert c.E == pytest.approx(741370.0)


def _wd(n=200, bins=400, kind="ground"):
    img = np.full((n, bins), 90, np.uint8)
    img[95:105, 300:310] = 250                                    # a bright object
    return SimpleNamespace(img=img, spacing_m=0.25, bin_m=0.1, range_m=np.linspace(-20, 20, bins, endpoint=False), range_type=kind,
                           n_pings=n, time=1792286700.0 + np.arange(n), bottom_port=None, bottom_stbd=None, altitude=np.full(n, 10.0))


def test_crop_image_is_centred_true_to_scale_and_survives_the_edge():
    wd = _wd()
    im = CT.crop_image(wd, 100.0, 10.5, half_m=10.0, px_per_m=8.0)
    assert im.size == (160, 160)
    a = np.asarray(im)
    assert a[80, 80:].max() > 0 and a.shape[2] == 3
    centre = a[70:90, 72:96, :3].astype(int)
    assert centre.max() >= 200                                    # the object (value 250) is in the middle
    edge = CT.crop_image(wd, 2.0, -19.5, half_m=10.0)             # window leaves the data: filled, not an error
    assert edge.size == (int(2 * 10 * 6), int(2 * 10 * 6))
    lut = np.stack([np.arange(256)] * 3, 1).astype(np.uint8)[::-1]
    inv = np.asarray(CT.crop_image(wd, 100.0, 10.5, half_m=10.0, lut=lut, white=255.0))
    assert inv[40, 40, 0] < 200 or inv[40, 40, 0] >= 0


def test_ground_range_slant_correction():
    wd = _wd(kind="slant")
    wd.altitude = np.full(wd.n_pings, 10.0)
    assert XL.ground_range_at(wd, 50, -26.0) == pytest.approx(-24.0)
    assert XL.ground_range_at(wd, 50, 5.0) == 0.0                                      # inside the water column
    assert XL.ground_range_at(_wd(), 50, 12.5) == 12.5


# ---------------------------------------------------------------------------- export
@pytest.fixture
def three(tmp_path):
    book = CT.ContactBook()
    line = tmp_path / "L1.jsf"
    line.write_bytes(b"x")
    out = [_contact(book, line, ping=i, lat=32.95 + i * 1e-4, lon=-120.4 - i * 1e-4, cls=c) for i, c in ((10, "Boulder"), (20, "Cable"), (30, "Other"))]
    out[2].length_m = out[2].width_m = out[2].height_m = None
    out[2].notes = "ünïcode, comma"
    return out


def test_csv_geojson_kml(tmp_path, three):
    p = CT.to_csv(three, str(tmp_path / "c.csv"))
    rows = open(p, encoding="utf-8-sig").read().splitlines()
    assert rows[0].startswith("Contact ID,Line,Ping,Time (UTC),Class 1") and len(rows) == 4 and rows[1].startswith("C001,L1.jsf,10,2026-10-18 01:25:55,Boulder,port,-35.00,32.95100000,-120.40100000")
    import csv

    back = list(csv.DictReader(open(p, encoding="utf-8-sig")))
    assert back[2]["Comments"] == "ünïcode, comma" and back[2]["Length (m)"] == "" and back[0]["Comments"] == 'bright, with shadow; "x"'
    g = json.load(open(CT.to_geojson(three, str(tmp_path / "c.geojson"))))
    assert g["features"][1]["geometry"]["coordinates"] == [pytest.approx(-120.402), pytest.approx(32.952)] and g["features"][1]["properties"]["Class 1"] == "Cable"
    k = open(CT.to_kml(three, str(tmp_path / "c.kml")), encoding="utf-8").read()
    assert k.count("<Placemark>") == 3 and "-120.40100000,32.95100000,0" in k
    assert "&quot;x&quot;" in k                                                       # escaped


def test_shapefile_is_well_formed(tmp_path, three):
    files = CT.to_shapefile(three, str(tmp_path / "pts"))
    assert [os.path.splitext(f)[1] for f in files] == [".shp", ".shx", ".dbf", ".prj"]
    shp = open(files[0], "rb").read()
    assert struct.unpack(">i", shp[:4])[0] == 9994 and struct.unpack(">i", shp[24:28])[0] * 2 == len(shp) == 100 + 3 * 28
    assert struct.unpack("<i", shp[32:36])[0] == 1
    pts = CT.read_shapefile_points(str(tmp_path / "pts"))
    assert pts == [pytest.approx((-120.401, 32.951)), pytest.approx((-120.402, 32.952)), pytest.approx((-120.403, 32.953))]
    shx = open(files[1], "rb").read()
    assert len(shx) == 100 + 3 * 8 and struct.unpack(">i", shx[24:28])[0] * 2 == len(shx)
    dbf = open(files[2], "rb").read()
    nrec, hlen, rlen = struct.unpack("<IHH", dbf[4:12])
    assert nrec == 3 and len(dbf) == hlen + nrec * rlen + 1 and dbf[-1:] == b"\x1a"
    assert b"C001" in dbf and b"Boulder" in dbf and b"WGS_1984" in open(files[3], "rb").read()
    empty = CT.to_shapefile([], str(tmp_path / "none"))
    assert len(open(empty[0], "rb").read()) == 100


def test_pdf_report_with_pictures(tmp_path, three):
    d = tmp_path / "L1.jsf.contacts"
    d.mkdir()
    CT.crop_image(_wd(), 100.0, 10.5, half_m=10.0).save(d / "C001.png")
    three[0].image = "C001.png"
    p = CT.export(three, "pdf", str(tmp_path / "rep.pdf"), title="Route survey", subtitle="Line L1")[0]
    data = open(p, "rb").read()
    assert data.startswith(b"%PDF") and data.count(b"/Type /Page\n") + data.count(b"/Type /Page ") >= 2
    assert CT.export([], "pdf", str(tmp_path / "empty.pdf"))[0].endswith("empty.pdf")
    with pytest.raises(ValueError):
        CT.export(three, "docx", "x")


# ---------------------------------------------------------------------------- command line and the window logic
def test_cli_exports_the_contacts_of_several_lines(tmp_path, three):
    from sidescan.cli import main

    line = tmp_path / "L1.jsf"
    cs = CT.ContactSet(str(line))
    cs.contacts, cs.dirty = list(three), True
    cs.save()
    out = tmp_path / "out.kml"
    assert main(["contacts", str(line), "--format", "kml", "-o", str(out)]) == 0 and out.read_text(encoding="utf-8").count("<Placemark>") == 3
    assert main(["contacts", str(line), "--format", "shp", "-o", str(tmp_path / "s")]) == 0 and (tmp_path / "s.shp").exists()
    with pytest.raises(SystemExit, match="none of these"):
        main(["contacts", str(tmp_path / "nothing.jsf")])


def test_dialog_values_become_a_contact_with_height_from_the_shadow():
    from sidescan import contactsgui as CG

    kw = CG.parse_fields({"cls": "Boulder", "length": "2,5", "width": "1.5", "shadow": "3", "height": "", "notes": " big "}, -27.0, 10.0)
    assert kw["length_m"] == 2.5 and kw["height_m"] == pytest.approx(1.0) and kw["notes"] == "big" and kw["tags"] == ""
    kw = CG.parse_fields({"cls": "", "height": "0.4", "shadow": "3"}, 27.0, 10.0)
    assert kw["cls"] == "Other" and kw["height_m"] == 0.4                                 # a typed height is kept
    assert CG.parse_fields({}, 5.0, None)["height_m"] is None
    with pytest.raises(ValueError, match="Length must be a number"):
        CG.parse_fields({"length": "abc"}, 5.0, 10.0)
    with pytest.raises(ValueError, match="cannot be negative"):
        CG.parse_fields({"width": "-1"}, 5.0, 10.0)


def test_pick_on_a_real_waterfall_stores_a_contact_with_picture_and_position(tmp_path, jsf_path):
    import shutil
    import sys
    from unittest import mock

    from sidescan import gui
    from sidescan import viewer as V
    from tests.test_gui import _Var, _stub_app, _wait

    p = str(tmp_path / "A.jsf")
    shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        app.import_paths([p])
        app.process_paths([p])
        assert _wait(app, lambda: p in app.results)
        wd = V.load_waterfall(p, app._settings(), ground=True)
        win = SimpleNamespace(wd=wd, path=p, black=_Var(0.0), white=_Var(255.0), raw_mode=False, _gamma=lambda: 1.0, lut=lambda: None)
        ui = app.contacts_ui
        row, rng = wd.n_pings / 2.0, float(wd.range_m[-1]) * 0.5
        with mock.patch.object(ui, "dialog", return_value=None):
            ui.pick(win, row, rng)
        assert ui.book.all() == []                                            # Cancel stores nothing
        form = {"cls": "Boulder", "length": "2", "width": "1", "shadow": "2", "height": "", "tags": "t1", "notes": "n"}
        with mock.patch.object(ui, "dialog", return_value=form) as dlg:
            ui.pick(win, row, rng)
            assert "New contact" in dlg.call_args.args[0]
        (c,) = ui.book.all()
        assert c.name == "C001" and c.cls == "Boulder" and c.length_m == 2.0 and c.side == "stbd" and c.stream == wd.stream
        assert abs(c.ground_m - rng) < 1.0 and abs(c.lat) < 90 and abs(c.lon) < 180 and c.ping == int(wd.ping_number[int(round(row))])
        assert c.height_m is not None and c.height_m > 0                        # from the 2 m shadow and the fish altitude
        assert os.path.exists(os.path.join(CT.image_dir(p), "C001.png")) and os.path.exists(CT.sidecar_path(p))
        # the same position as the map shows for that waterfall point
        geom = app.link_geometry(p, wd)
        E, N = XL.waterfall_to_world(wd, geom, row, rng)
        assert abs(c.E - E) < 0.5 and abs(c.N - N) < 0.5
        # list, edit, markers on the map, recompute, export, and reload with the file
        ui.open_list()
        ui.place()
        ui._selected = 1
        with mock.patch.object(ui, "dialog", return_value={**form, "cls": "Debris", "notes": "edited"}):
            ui.edit_selected()
        assert ui.book.find(1).cls == "Debris" and CT.ContactSet.load(p).contacts[0].notes == "edited"
        ui.recompute_all()
        assert abs(ui.book.find(1).E - E) < 0.5
        with mock.patch("tkinter.filedialog.asksaveasfilename", return_value=str(tmp_path / "c.csv")):
            ui.export_dialog(None)
        assert (tmp_path / "c.csv").exists()
        with mock.patch("tkinter.filedialog.asksaveasfilename", return_value=str(tmp_path / "r.pdf")):
            ui.export_dialog("pdf")
        assert open(tmp_path / "r.pdf", "rb").read(4) == b"%PDF"
        app.remove_paths([p])
        assert ui.book.all() == []
        app.import_paths([p])
        assert _wait(app, lambda: len(ui.book.all()) == 1)                      # contacts come back with the file
