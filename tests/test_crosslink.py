"""Cursor link between the map and the waterfall windows, and the one shared background colour."""
import shutil
import sys
from unittest import mock

import numpy as np
import pytest

from sidescan import annotate as AN
from sidescan import crosslink as XL
from sidescan import palettes as PAL
from sidescan import viewer as V
from test_gui import _stub_app


@pytest.fixture(scope="module", params=["slant", "ground"])
def wd(request, jsf_path):
    return V.load_waterfall(str(jsf_path), V.Settings(), ground=(request.param == "ground"))


@pytest.fixture(scope="module")
def geom(wd):
    return XL.LineGeometry.from_waterfall(wd)


def test_waterfall_to_map_and_back_is_exact(wd, geom):
    for row in (3, 60, 120, 236):
        for r in (-30.0, -20.0, 20.0, 30.0):  # beyond the water column (inside it every point maps to the nadir)
            pos = XL.waterfall_to_world(wd, geom, row, r)
            back = XL.world_to_waterfall(wd, geom, *pos)
            assert back is not None and abs(back[0] - row) < 0.01 and abs(back[1] - r) < 0.01


def test_starboard_is_to_the_right_of_the_heading_and_port_to_the_left(wd, geom):
    row = 100
    t = float(wd.time[row])
    E, N, h = geom.at(t)
    right = np.array([np.sin(np.radians(h + 90.0)), np.cos(np.radians(h + 90.0))])
    s = np.array(XL.waterfall_to_world(wd, geom, row, 20.0)) - np.array([E, N])
    p = np.array(XL.waterfall_to_world(wd, geom, row, -20.0)) - np.array([E, N])
    assert np.dot(s, right) > 10 and np.dot(p, right) < -10
    assert abs(np.hypot(*s) - (20.0 if wd.range_type == "ground" else np.hypot(0, np.sqrt(max(20.0 ** 2 - _alt(wd, row, 1) ** 2, 0))))) < 0.01


def _alt(wd, row, sign):
    arr = wd.bottom_stbd if sign > 0 else wd.bottom_port
    return float(arr[row]) if arr is not None else 0.0


def test_slant_range_is_converted_through_the_bottom_track():
    # a hand-made slant waterfall: 10 m above the seabed, a point at 20 m slant range is sqrt(400-100) = 17.32 m across the track
    n = 50
    t = np.arange(n, dtype=float)
    geo = XL.LineGeometry(t, np.zeros(n) + 500000.0, 4000000.0 + 2.0 * t, np.zeros(n), 47, True)  # heading north
    z = np.zeros(n)
    wd = V.WaterfallData(name="x", stream="s", range_type="slant", img=np.ones((n, 400), np.uint8), range_m=np.linspace(-40, 40, 400),
                         ping_number=np.arange(n), time=t, lat=z, lon=z, heading=z, altitude=np.full(n, 10.0), spacing_m=2.0, bin_m=0.2,
                         bottom_port=np.full(n, 10.0), bottom_stbd=np.full(n, 10.0))
    E, N = XL.waterfall_to_world(wd, geo, 20, 20.0)
    assert abs(E - (500000.0 + np.sqrt(300.0))) < 1e-6 and abs(N - (4000000.0 + 40.0)) < 1e-6  # east of a north-heading track
    E, N = XL.waterfall_to_world(wd, geo, 20, -20.0)
    assert E < 500000.0
    E, N = XL.waterfall_to_world(wd, geo, 20, 6.0)  # inside the water column: on the track
    assert abs(E - 500000.0) < 1e-6
    r = XL.world_to_waterfall(wd, geo, 500000.0 + np.sqrt(300.0), 4000000.0 + 40.0)
    assert abs(r[0] - 20) < 1e-6 and abs(r[1] - 20.0) < 1e-6
    ground = V.WaterfallData(**{**wd.__dict__, "range_type": "ground"})
    assert abs(XL.waterfall_to_world(ground, geo, 20, 20.0)[0] - 500020.0) < 1e-6


def test_points_off_the_line_or_out_of_range_are_not_linked(wd, geom):
    assert XL.world_to_waterfall(wd, geom, geom.E[0] - 500.0, geom.N[0] - 500.0) is None  # before the line starts
    assert XL.world_to_waterfall(wd, geom, geom.E[-1] + 500.0, geom.N[-1] + 500.0) is None  # after it ends
    mid = geom.E.size // 2
    assert XL.world_to_waterfall(wd, geom, geom.E[mid] + 5000.0, geom.N[mid]) is None  # beyond the range shown
    assert XL.waterfall_to_world(wd, geom, wd.n_pings + 5, 10.0) is None


def test_geometry_of_a_processed_line_uses_its_track(jsf_path):
    from sidescan import viewer

    ln = viewer.process_line(str(jsf_path), V.Settings())
    g = XL.LineGeometry.from_fish_track(ln.cache["base"])
    assert g.source == "track" and g.E.size == ln.n_pings and g.zone == ln.zone
    wd = V.load_waterfall(str(jsf_path), V.Settings(), ground=True)
    pos = XL.waterfall_to_world(wd, g, 100, 15.0)
    back = XL.world_to_waterfall(wd, g, *pos)
    assert abs(back[0] - 100) < 0.01 and abs(back[1] - 15.0) < 0.01


# ---------------------------------------------------------------- one background colour
def test_one_background_colour_for_map_and_waterfall(tmp_path, monkeypatch):
    monkeypatch.setenv("SIDESCAN_CONFIG_DIR", str(tmp_path))
    ps = PAL.PaletteStore()
    assert ps.background() == ps.get_pref("wf_bg")
    ps.set_background("#ffffff")
    ps2 = PAL.PaletteStore()
    assert ps2.background() == "#ffffff" and ps2.get_pref("map_bg") == "#ffffff" and ps2.get_pref("wf_bg") == "#ffffff"
    ps.set_pref("wf_bg", "#123456")  # an old preferences file with two different colours: the map's one wins
    assert PAL.PaletteStore().background() == "#ffffff"


# ---------------------------------------------------------------- GUI (stub toolkit: real tkinter has not been run)
def test_cursor_link_between_map_and_waterfall_windows(tmp_path, jsf_path):
    from sidescan import gui

    p = str(tmp_path / "L.jsf")
    shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        win = gui.WaterfallWindow(app, p, V.Settings())
        win.canvas = mock.MagicMock()
        win.canvas.winfo_width.return_value = 900
        win.canvas.winfo_height.return_value = 600
        wd = V.load_waterfall(p, V.Settings(), ground=True)
        win.wd = wd
        win.view = V.WaterfallView.default(wd, 900, 600, 1.0)
        app.windows.append(win)
        geom = app.link_geometry(p, wd)
        assert geom is not None and geom.source == "header"
        app.zone_ref, app.north_ref = geom.zone, geom.north
        # centre the map on the line
        mid = geom.E.size // 2
        app.view.cx, app.view.cy, app.view.scale = float(geom.E[mid]), float(geom.N[mid]), 0.5

        # waterfall -> map
        row, rng = 100.0, 15.0
        app.waterfall_cursor(win, row, rng)
        E, N = XL.waterfall_to_world(wd, geom, row, rng)
        assert app._xhair == pytest.approx((E, N))
        assert len(app._xhair_items) == 3
        app.canvas.coords.assert_called()  # the cross was moved on the map canvas
        app.waterfall_cursor_leave(win)
        assert app._xhair is None

        # map -> waterfall
        sx, sy = app.view.screen(E, N, 900, 600)
        app._map_cursor_to_windows(float(sx), float(sy), 900, 600)
        assert win._link is not None and abs(win._link[0] - row) < 0.05 and abs(win._link[1] - rng) < 0.05
        assert len(win._link_items) == 3
        app._map_leave()
        assert win._link is None

        # the waterfall's own motion handler drives the link and clears its own cross
        win.show_link((50.0, 10.0))
        ev = mock.MagicMock(x=int(V.MARGIN_LEFT + 300), y=int(V.MARGIN_TOP + 200))
        win._motion(ev)
        assert win._link is None and app._xhair is not None
        win.alive = False


def test_click_in_the_waterfall_moves_the_map_cross_and_keeps_the_zoom(tmp_path, jsf_path):
    from sidescan import gui

    p = str(tmp_path / "L.jsf")
    shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        win = gui.WaterfallWindow(app, p, V.Settings())
        win.canvas = mock.MagicMock()
        win.canvas.winfo_width.return_value = 900
        win.canvas.winfo_height.return_value = 600
        win.wd = wd = V.load_waterfall(p, V.Settings(), ground=True)
        win.view = V.WaterfallView.default(wd, 900, 600, 1.0)
        app.windows.append(win)
        geom = app.link_geometry(p, wd)
        app.zone_ref, app.north_ref = geom.zone, geom.north
        # the map is zoomed in on the start of the line
        app.view.cx, app.view.cy, app.view.scale = float(geom.E[5]), float(geom.N[5]), 0.2
        # the waterfall is scrolled to the far end and clicked there
        win.view.row0 = float(wd.n_pings - 100)
        x, y = V.MARGIN_LEFT + 400, V.MARGIN_TOP + 50
        ev = mock.MagicMock(x=x, y=y)
        win._press(ev); win._release(ev)
        row, rng = win._data_at(x, y)
        E, N = XL.waterfall_to_world(wd, geom, row, rng)
        assert app._xhair == pytest.approx((E, N)) and app._xhair_pin == pytest.approx((E, N))
        # the map keeps its zoom and has moved to the clicked point
        assert app.view.scale == 0.2 and (app.view.cx, app.view.cy) == pytest.approx((E, N))
        sx, sy = app.view.screen(E, N, 900, 600)
        assert (float(sx), float(sy)) == pytest.approx((450.0, 300.0))
        # a point already well inside the map does not move it
        app.view.cx, app.view.cy = E + 5.0, N
        win._press(ev); win._release(ev)
        assert (app.view.cx, app.view.cy) == pytest.approx((E + 5.0, N))
        # the cross stays when the mouse leaves the waterfall, and a drag is not a click
        app.waterfall_cursor_leave(win)
        assert app._xhair == pytest.approx((E, N))
        app._xhair_pin = None
        win._press(ev); win._drag_move(mock.MagicMock(x=x + 30, y=y)); win._release(mock.MagicMock(x=x + 30, y=y))
        assert app._xhair_pin is None
        # the map's own mouse removes it
        app._xhair_pin = (E, N)
        app._motion(mock.MagicMock(x=10, y=10))
        assert app._xhair is None and app._xhair_pin is None
        win.alive = False


def test_map_cross_spans_the_whole_window():
    from sidescan import gui

    canvas = mock.MagicMock()
    items = gui._draw_cross(canvas, [], 300.0, 200.0, extent=(900, 600))
    canvas.coords.assert_any_call(items[0], 0, 200.0, 900, 200.0)     # horizontal arm: edge to edge
    canvas.coords.assert_any_call(items[1], 300.0, 0, 300.0, 600)     # vertical arm: top to bottom
    canvas.reset_mock()
    gui._draw_cross(canvas, items, 300.0, 200.0)                       # the waterfall's own cross stays short
    canvas.coords.assert_any_call(items[0], 288.0, 200.0, 312.0, 200.0)
