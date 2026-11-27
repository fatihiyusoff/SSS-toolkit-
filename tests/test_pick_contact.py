"""'Pick contact' on the main view: a click on a line opens its waterfall at that point, ready to pick the target there."""
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from sidescan import crosslink as XL
from sidescan import viewer as V
from tests.test_contact_editor import _V, _app_with_line
from tests.test_contact_manager import _Canvas


# -- the view ----------------------------------------------------------------------------------------------
def test_waterfall_view_focus_centres_a_point_and_zooms_in(tmp_path, jsf_path):
    patcher, app, _win, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        w, h = 1000, 700
        v = V.WaterfallView.default(wd, w, h)
        fit_bpp = v.bpp
        row, rng = wd.n_pings * 0.5, float(wd.range_m[-1]) * 0.4
        v.focus(wd, row, rng, w, h, span_m=30.0)
        assert v.bpp <= fit_bpp
        # the point is at the centre of the drawing area
        x = V.MARGIN_LEFT + (((rng - float(wd.range_m[0])) / wd.bin_m) - v.col0) / v.bpp
        y = V.MARGIN_TOP + (row + 0.5 - v.row0) / v.ppr
        assert x == pytest.approx((w + V.MARGIN_LEFT) / 2.0, abs=1.0) and y == pytest.approx((h + V.MARGIN_TOP) / 2.0, abs=1.0)
        # about span_m of range across the width (or all of it, if the line is narrower)
        across_m = (w - V.MARGIN_LEFT) * v.bpp * wd.bin_m
        assert across_m == pytest.approx(min(30.0, wd.n_bins * wd.bin_m), rel=0.05)
        # true aspect: metres per pixel along and across agree
        assert v.ppr * wd.spacing_m == pytest.approx(v.bpp * wd.bin_m, rel=0.05)
        # a view that is already zoomed in keeps its scale and only moves
        v.focus(wd, row * 0.8, rng * 0.5, w, h, span_m=300.0, keep_zoom=True)
        assert across_m == pytest.approx((w - V.MARGIN_LEFT) * v.bpp * wd.bin_m, rel=1e-6)
        # a view at 'fit' is zoomed in
        f = V.WaterfallView.default(wd, w, h)
        f.focus(wd, row, rng, w, h, span_m=30.0, keep_zoom=True)
        assert f.bpp < fit_bpp or across_m >= wd.n_bins * wd.bin_m * 0.99
        # the ends of the line: the view stays inside the data
        v.focus(wd, 0.0, float(wd.range_m[0]), w, h, span_m=30.0)
        assert v.row0 == 0.0 and v.col0 == 0.0
        v.focus(wd, wd.n_pings - 1.0, float(wd.range_m[-1]), w, h, span_m=30.0)
        assert v.row0 <= max(wd.n_pings - (h - V.MARGIN_TOP) * v.ppr, 0) + 1e-9 and v.col0 <= max(wd.n_bins - (w - V.MARGIN_LEFT) * v.bpp, 0) + 1e-9
    finally:
        patcher.stop()


# -- the waterfall window ---------------------------------------------------------------------------------
def _window(app, wd, path, w=900, h=600):
    """A waterfall window without Tk: the real methods on a bare instance."""
    from sidescan import gui

    win = object.__new__(gui.WaterfallWindow)
    win.app, win.path, win.wd, win.raw_mode, win.alive = app, path, wd, False, True
    win.canvas, win.view = _Canvas(), (V.WaterfallView.default(wd, w, h) if wd is not None else V.WaterfallView())
    win.stretch, win.status, win.contact_on, win.measure_on = _V(1.0), _V(""), _V(False), _V(False)
    win._focus, win._pin, win._pin_items, win._link, win._link_items = None, None, [], None, []
    win._pressed, win._press_moved = (5, 5), False
    win._size = lambda: (w, h)
    win.redraws = 0
    win.redraw = lambda: (setattr(win, "redraws", win.redraws + 1), win._place_pin())[0]
    win.measure_clear = lambda: None
    win._contact_toggled = lambda: win.status.set("Contact: click the object.")
    return win


def test_the_window_goes_to_a_point_picked_on_the_map_and_marks_it(tmp_path, jsf_path):
    patcher, app, _w, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        app.smooth_zoom = _V(True)
        win = _window(app, wd, p)
        geom = app.link_geometry(p, wd)
        row, rng = wd.n_pings * 0.6, float(wd.range_m[-1]) * 0.3
        E, N = XL.waterfall_to_world(wd, geom, row, rng)
        win.focus_on(E, N)
        assert win.contact_on.get() is True                                  # the next click picks the target
        assert win._pin is not None and win._pin[0] == pytest.approx(row, abs=0.6) and win._pin[1] == pytest.approx(rng, abs=0.3)
        x, y = win._screen_of(*win._pin)
        v = win.view
        # centred, unless the view is stopped by the first/last ping or the edge of the range (the test line is short)
        free_x = 0 < v.col0 < wd.n_bins - (900 - V.MARGIN_LEFT) * v.bpp
        free_y = 0 < v.row0 < wd.n_pings - (600 - V.MARGIN_TOP) * v.ppr
        if free_x:
            assert x == pytest.approx(450 + V.MARGIN_LEFT / 2.0, abs=2.0)
        if free_y:
            assert y == pytest.approx(300 + V.MARGIN_TOP / 2.0, abs=2.0)
        assert V.MARGIN_LEFT <= x <= 900 and V.MARGIN_TOP <= y <= 600                         # in any case it is on screen
        assert win.canvas.count("create_line") == 2 and win.canvas.count("create_oval") == 1      # the mark is drawn
        assert "ping" in win.status.get() and ("starboard" in win.status.get() or "port" in win.status.get()) and "Click the target" in win.status.get()
        # the first click after that is the contact pick, and the mark goes
        with mock.patch.object(app.contacts_ui, "pick") as pick, mock.patch.object(app.contacts_ui, "contact_at", return_value=None):
            win._release(SimpleNamespace(x=450, y=300))
        assert win._pin is None and pick.called
        # not in the contact mode (raw windows): only the view moves
        raw = _window(app, wd, p)
        raw.raw_mode = True
        raw.focus_on(E, N)
        assert raw.contact_on.get() is False and raw._pin is not None
    finally:
        patcher.stop()


def test_a_pick_made_while_the_data_is_loading_is_applied_when_it_is_ready(tmp_path, jsf_path):
    patcher, app, _w, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        app.smooth_zoom = _V(True)
        geom = app.link_geometry(p, wd)
        row, rng = wd.n_pings * 0.3, -float(wd.range_m[-1]) * 0.5
        E, N = XL.waterfall_to_world(wd, geom, row, rng)
        win = _window(app, None, p)
        win.focus_on(E, N)
        assert win._focus == (E, N) and win._pin is None and "Loading" in win.status.get()          # waits
        win.wd = wd                                                                                  # the data arrives
        win.view = V.WaterfallView.default(wd, 900, 600)
        win._apply_focus()
        assert win._focus is None and win._pin == pytest.approx((row, rng), abs=0.6) and win.redraws == 1
        assert "port" in win.status.get()
    finally:
        patcher.stop()


def test_a_point_outside_the_line_does_not_move_the_view(tmp_path, jsf_path):
    patcher, app, _w, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        app.smooth_zoom = _V(True)
        win = _window(app, wd, p)
        before = (win.view.row0, win.view.col0, win.view.bpp)
        geom = app.link_geometry(p, wd)
        E, N = XL.waterfall_to_world(wd, geom, wd.n_pings / 2.0, 0.0)
        win.focus_on(E + 5000.0, N + 5000.0)                                  # far from the line
        assert win._pin is None and (win.view.row0, win.view.col0, win.view.bpp) == before and "outside" in win.status.get()
    finally:
        patcher.stop()


# -- the main view -----------------------------------------------------------------------------------------
def _real_window_class(path, calls, alive=True):
    from sidescan import gui

    class W(gui.WaterfallWindow):
        def __init__(self):
            self.path, self.raw_mode, self.alive = path, False, alive
            self.top = mock.MagicMock()

        def focus_on(self, E, N, contact=True):
            calls.append((E, N, contact))

    return W()


def _map_point_on(app, p, frac=0.5):
    """Screen position of a mosaic pixel of the line (in the middle of its track)."""
    ln = app.results[p]
    app.view.fit([ln], 900, 600, margin=0.1)
    i = int(len(ln.track_E) * frac)
    sx, sy = app.view.screen(ln.track_E[i], ln.track_N[i], 900, 600)
    return float(sx), float(sy)


def test_a_click_on_a_line_in_the_pick_tool_opens_its_waterfall_there(tmp_path, jsf_path):
    patcher, app, _w, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        app.canvas, app._size = _Canvas(), (lambda: (900, 600))
        app.status = _V("")
        x, y = _map_point_on(app, p)
        calls, opened = [], []

        def fake_open(path=None):
            win = _real_window_class(path or app.selected, calls)
            opened.append(win)
            app.windows.append(win)
            return win

        app.pick_on.set(True)
        app.pick_toggled()
        assert "Pick contact" in app.status.get()
        with mock.patch.object(app, "open_waterfall", side_effect=fake_open), mock.patch.object(app, "_place_xhair"), \
                mock.patch.object(app.mc, "release", return_value="click"):
            app._release(SimpleNamespace(x=x, y=y))
            assert len(opened) == 1 and opened[0].path == p and app.selected == p
            E, N = app.view.world(x, y, 900, 600)
            assert calls == [(pytest.approx(float(E)), pytest.approx(float(N)), True)] and app._xhair_pin == pytest.approx((float(E), float(N)))
            # the same line again: the window is reused (brought forward), not opened twice
            app._release(SimpleNamespace(x=x + 3, y=y))
            assert len(opened) == 1 and len(calls) == 2 and opened[0].top.lift.called
            # a double click does not open a second waterfall in the pick tool
            app._double(SimpleNamespace(x=x, y=y))
            assert len(opened) == 1 and len(calls) == 2
            # a closed window is not reused
            opened[0].alive = False
            app._release(SimpleNamespace(x=x, y=y))
            assert len(opened) == 2
            # nothing under the pointer: nothing opens
            assert app.pick_contact_at(5.0, 5.0) is False and "no line" in app.status.get() and len(opened) == 2
            # with the tool off, a click only selects as before
            app.pick_on.set(False)
            app.pick_toggled()
            with mock.patch.object(app, "_select_at") as sel:
                app._release(SimpleNamespace(x=x, y=y))
            assert sel.called and len(opened) == 2
    finally:
        patcher.stop()


def test_the_pick_tool_and_the_measure_and_nav_edit_tools_exclude_each_other(tmp_path, jsf_path):
    patcher, app, _w, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        app.canvas, app.status = _Canvas(), _V("")
        app.export_ui = SimpleNamespace(picking=False, cancel=lambda: False)
        app.measure_on.set(True)
        app.pick_on.set(True)
        app.pick_toggled()
        assert app.measure_on.get() is False and app.pick_on.get() is True       # picking switched measuring off
        app.measure_on.set(True)
        app.measure_toggled()
        assert app.pick_on.get() is False                                        # and the other way round
        app.mc = SimpleNamespace(editing=True)
        app.pick_on.set(True)
        app.pick_toggled()
        assert app.pick_on.get() is False                                        # not while a navigation edit is open
    finally:
        patcher.stop()


def test_the_pick_tool_prefers_the_selected_line_where_lines_overlap(tmp_path, jsf_path):
    patcher, app, _w, wd, p = _app_with_line(tmp_path, jsf_path)
    try:
        app.canvas, app._size = _Canvas(), (lambda: (900, 600))
        x, y = _map_point_on(app, p)
        assert app.pick_line_at(x, y) == p
        # two lines under the pointer: the selected one wins, else the topmost
        with mock.patch.object(V, "hit_lines", return_value=[0, 1]), mock.patch.object(app, "_done", return_value=([object(), object()], ["a", "b"])):
            with mock.patch.object(app, "_selected_index", return_value=1):
                assert app.pick_line_at(x, y) == "b"
            with mock.patch.object(app, "_selected_index", return_value=None):
                assert app.pick_line_at(x, y) == "a"
        # a raw (unprocessed) line is found by its track
        app.results.pop(p)
        raws, rpaths = app._raw_tracks()
        if rpaths:
            j = len(raws[0].E) // 2
            app.view.fit([], 900, 600, margin=0.1, raw=[raws[0]])
            sx, sy = app.view.screen(raws[0].E[j], raws[0].N[j], 900, 600)
            assert app.pick_line_at(float(sx), float(sy)) == rpaths[0]
    finally:
        patcher.stop()
