"""Measure tool: ruler maths and the waterfall point conversion."""
import numpy as np
import pytest

from sidescan import crosslink as XL
from sidescan import measure as M
from sidescan import viewer as V


def test_ruler_map_distance_bearing_and_total():
    r = M.Ruler("map")
    assert r.text() == "Measure: click the first point" and r.total() == 0.0 and r.straight() == 0.0
    r.add(M.map_point(1000.0, 5000.0))
    assert r.text() == "Measure: click the next point"
    r.add(M.map_point(1030.0, 5040.0))              # 30 E, 40 N: 50 m, bearing 36.87
    g = r.legs()[0]
    assert g.length == pytest.approx(50.0) and g.bearing == pytest.approx(36.8699, abs=1e-3)
    r.add(M.map_point(1030.0, 5000.0))              # 40 m due south: bearing 180
    assert r.legs()[1].bearing == pytest.approx(180.0)
    assert r.total() == pytest.approx(90.0) and r.straight() == pytest.approx(np.hypot(30, 0))
    assert "total 90.00 m in 2 legs" in r.text() and "bearing 180.0" in r.text()
    # a rubber-band preview adds a leg without storing the point
    assert r.total(M.map_point(1030.0, 4990.0)) == pytest.approx(100.0) and len(r.points) == 3
    assert r.label(0) == "50.00 m  37°"
    assert r.undo() and len(r.points) == 2
    r.clear()
    assert not r.points and not r.undo()
    with pytest.raises(ValueError):
        M.Ruler("x")


def test_bearing_quadrants_and_long_lengths():
    assert M.bearing_deg(0, 1) == 0 and M.bearing_deg(1, 0) == 90 and M.bearing_deg(0, -1) == 180 and M.bearing_deg(-1, 0) == 270
    assert M.format_length(12345.0) == "12.345 km" and M.format_length(9.5) == "9.50 m"
    r = M.Ruler("map")
    r.add(M.map_point(0, 0)); r.add(M.map_point(0, 0))
    assert r.legs()[0].length == 0 and r.legs()[0].bearing is None      # same point: no bearing


@pytest.fixture(scope="module", params=["slant", "ground"])
def wd(request, jsf_path):
    return V.load_waterfall(str(jsf_path), V.Settings(), ground=(request.param == "ground"))


def test_waterfall_meter_along_and_across(wd):
    geom = XL.LineGeometry.from_waterfall(wd)
    m = M.WaterfallMeter(wd, geom)
    assert m._geom_ok and np.all(np.diff(m.along) >= -1e-9)
    mid = wd.n_pings // 2
    far = float(wd.range_m[-1]) * 0.9
    p0, p1 = m.point(mid, far), m.point(mid, -far)
    # same ping, port vs starboard: the whole distance is across the track
    r = M.Ruler("waterfall")
    r.add(p0); r.add(p1)
    g = r.legs()[0]
    assert abs(g.dx) < 1e-6 and g.length == pytest.approx(abs(p1.y - p0.y)) and g.length > 20
    # the world bearing of a pure across-track line is at right angles to the heading (within the track curvature)
    h = float(wd.heading[mid])
    assert abs((g.bearing - h) % 180.0 - 90.0) < 25.0
    # two points on one side, 100 pings apart on the same range: all along-track
    a, b = m.point(mid, far), m.point(mid + 100, far)
    leg = M.Ruler.leg(a, b)
    # (in the slant view the same slant range is a slightly different ground range when the altitude changed)
    assert abs(leg.dy) < (1e-6 if wd.range_type == "ground" else 3.0) and leg.length == pytest.approx(np.hypot(b.x - a.x, b.y - a.y)) and leg.length > 1.0
    r2 = M.Ruler("waterfall"); r2.add(a); r2.add(b)
    assert "along" in r2.text() and "across" in r2.text()


def test_waterfall_meter_without_geometry_uses_ping_spacing(wd):
    m = M.WaterfallMeter(wd, None)
    assert not m._geom_ok
    a, b = m.point(0, 10.0), m.point(10, 10.0)
    assert b.x - a.x == pytest.approx(10 * float(wd.spacing_m)) and a.E is None
    assert M.Ruler.leg(a, b).bearing is None


def test_slant_range_is_converted_to_ground_inside_the_water_column(jsf_path):
    wd = V.load_waterfall(str(jsf_path), V.Settings(), ground=False)
    m = M.WaterfallMeter(wd, XL.LineGeometry.from_waterfall(wd))
    row = wd.n_pings // 2
    alt = float(XL._bottom_at(wd, row, 5.0))
    assert m.point(row, alt * 0.5).y == 0.0                      # inside the water column: straight below the fish
    far = alt + 30.0
    assert m.point(row, far).y == pytest.approx(np.sqrt(far ** 2 - alt ** 2), rel=1e-6)


def _ev(x, y):
    from unittest import mock
    return mock.MagicMock(x=int(x), y=int(y), state=0)


def test_measure_in_the_map_window(tmp_path, jsf_path):
    import shutil
    import sys
    from unittest import mock

    from sidescan import gui
    from test_gui import _stub_app

    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        app.view.cx, app.view.cy, app.view.scale = 5000.0, 7000.0, 0.5    # 0.5 m per pixel
        app.measure_on.set(True); app.measure_toggled()
        assert app.cursor.get() == "Measure: click the first point"
        app.measure_click(450, 300)
        app.measure_click(550, 300)                                         # 100 px = 50 m due east
        assert len(app.ruler.points) == 2 and app.ruler.legs()[0].length == pytest.approx(50.0)
        assert app.ruler.legs()[0].bearing == pytest.approx(90.0) and "50.00 m" in app.cursor.get()
        assert app._ruler_items                                              # drawn on the canvas
        app._place_ruler((550, 400))                                         # rubber band: 50 m east then 50 m south
        assert app.ruler.total(M.map_point(*app.view.world(550, 400, 900, 600))) == pytest.approx(100.0)
        assert "total 100.00 m" in app.cursor.get()
        # a click that selects nothing does not measure when the tool is off; right-click undoes a point
        app._map_popup(_ev(10, 10))
        assert len(app.ruler.points) == 1
        app._escape()
        assert not app.ruler.points
        app.measure_click(100, 100); app.measure_on.set(False); app.measure_toggled()
        assert not app.ruler.points                                          # switching the tool off clears it


def test_measure_in_the_waterfall_window(tmp_path, jsf_path):
    import shutil
    import sys
    from unittest import mock

    from sidescan import gui
    from test_gui import _stub_app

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
        win.measure_on.set(True)
        x0, y0 = V.MARGIN_LEFT + 100, V.MARGIN_TOP + 100
        # a click (press + release without moving) adds a point; a drag does not
        win._press(_ev(x0, y0)); win._release(_ev(x0, y0))
        assert len(win.ruler.points) == 1
        win._press(_ev(x0, y0)); win._drag_move(_ev(x0 + 30, y0)); win._release(_ev(x0 + 30, y0))
        assert len(win.ruler.points) == 1
        x1 = V.MARGIN_LEFT + 300
        win._press(_ev(x1, y0)); win._release(_ev(x1, y0))
        a, b = win._ruler_pos
        want = M.Ruler.leg(win._get_meter().point(*a), win._get_meter().point(*b)).length
        assert win.ruler.legs()[0].length == pytest.approx(want) and win.ruler.legs()[0].length > 1.0
        assert win.status.get().startswith("Measure") and "along" in win.status.get()
        win._motion(_ev(x1 + 50, y0 + 40))                                   # rubber band to the mouse
        assert "2 legs" in win.status.get()
        win._right(_ev(0, 0))
        assert len(win.ruler.points) == 2 - 1 and len(win._ruler_pos) == 1
        win.measure_on.set(False); win.measure_toggled()
        assert not win.ruler.points and not win._ruler_pos
        win.alive = False
