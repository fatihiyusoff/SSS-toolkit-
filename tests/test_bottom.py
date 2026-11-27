"""Bottom tracking (detection, editable track, sidecar), nadir transparency, background colours."""
import json
import os
import shutil
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from sidescan import bottom as BT
from sidescan import cli
from sidescan import gain as G
from sidescan import palettes as PAL
from sidescan import viewer as V

import test_gui
from test_gui import _stub_app


@pytest.fixture(scope="module")
def wd(jsf_path):
    return V.load_waterfall(str(jsf_path), V.Settings(), raw=True)


@pytest.fixture()
def view(wd):
    v = V.WaterfallView.default(wd, 900, 600, 1.0)
    return v


# ---------------------------------------------------------------- track model
def test_simplify_keeps_ends_and_shape():
    r = np.arange(500.0)
    v = 10 + 3 * np.sin(r / 60)
    k = BT.simplify(r, v, 0.12)
    assert k[0] == 0 and k[-1] == 499 and 3 < len(k) < 80
    assert np.max(np.abs(np.interp(r, r[k], v[k]) - v)) <= 0.12 + 1e-9


def test_sidetrack_insert_move_remove_keep_rows_sorted():
    t = BT.SideTrack([0, 100], [10.0, 12.0])
    i = t.insert(50, 11.0)
    assert list(t.rows) == [0, 50, 100] and i == 1
    j = t.move(1, 150, 9.0)  # dragged past the end: stays in order
    assert list(np.sort(t.rows)) == list(t.rows) and t.ranges[j] == 9.0
    t.remove(j)
    assert len(t) == 2
    p = t.per_ping(101)
    assert p[0] == 10.0 and p[100] == 12.0 and abs(p[50] - 11.0) < 1e-9
    t.offset(0.5)
    assert abs(t.per_ping(101)[0] - 10.5) < 1e-9
    t.clear()
    assert t.is_empty


def test_settings_validate_and_roundtrip():
    ts = BT.TrackSettings(algorithm="threshold", smooth=False)
    ts.port.threshold_db = 9.0
    back = BT.TrackSettings.from_dict(ts.to_dict())
    assert back.algorithm == "threshold" and back.smooth is False and back.port.threshold_db == 9.0
    with pytest.raises(ValueError):
        BT.SideSettings(blanking_m=-1).validate()
    with pytest.raises(ValueError):
        BT.TrackSettings(algorithm="magic").validate()


# ---------------------------------------------------------------- detection on a clean synthetic seabed step
def _step_wf(bottom_m=10.0, n=120, nb=400, step=0.25, seed=0, side="port"):
    from sidescan import processing as P

    rng = np.random.default_rng(seed)
    r = (np.arange(nb) + 1) * step
    base = np.exp(-0.02 * np.maximum(r - bottom_m, 0)) * 400.0
    d = base[None, :] * rng.gamma(8.0, 1 / 8.0, (n, nb))
    d[:, r < bottom_m] = 2.0 * rng.gamma(8.0, 1 / 8.0, (int(n), int((r < bottom_m).sum())))
    z = np.zeros(n)
    return P.Waterfall(d.astype(np.float32), r, "slant", side, "sub", np.arange(n), np.arange(n, dtype=float), z, z, z, np.full(n, bottom_m))


@pytest.mark.parametrize("alg,tol", [("rise", 0.6), ("threshold", 1.0), ("header", 0.01)])
def test_detection_finds_a_known_seabed(alg, tol):
    port, stbd = _step_wf(10.0), _step_wf(10.0, seed=3, side="stbd")
    ts = BT.TrackSettings(algorithm=alg)
    if alg == "threshold":
        ts.port.threshold_db = ts.stbd.threshold_db = 12.0
    picks = BT.detect(port, stbd, ts)
    for side in BT.SIDES:
        assert abs(np.nanmedian(picks[side]) - 10.0) < tol, (alg, side)


def test_per_side_settings_are_independent():
    port, stbd = _step_wf(10.0), _step_wf(10.0, seed=3, side="stbd")
    ts = BT.TrackSettings(sync=False)
    ts.stbd.blanking_m = 12.0  # starboard blanking hides the real seabed
    stbd.altitude[:] = np.nan  # no sonar altitude to steer the search
    picks = BT.detect(port, stbd, ts)
    assert abs(np.nanmedian(picks["port"]) - 10.0) < 0.6 and abs(np.nanmedian(picks["stbd"]) - 10.0) > 1.0
    only = BT.detect(port, stbd, BT.TrackSettings(), sides=("stbd",))
    assert list(only) == ["stbd"]


def test_header_algorithm_needs_an_altitude():
    port, stbd = _step_wf(10.0), _step_wf(10.0, side="stbd")
    port.altitude[:] = np.nan
    with pytest.raises(ValueError, match="altitude"):
        BT.detect(port, stbd, BT.TrackSettings(algorithm="header"), sides=("port",))


def test_detection_on_the_synthetic_jsf_runs(wd):
    for alg in BT.ALGORITHMS:
        picks = BT.detect(wd.raw_port, wd.raw_stbd, BT.TrackSettings(algorithm=alg))
        assert np.isfinite(picks["port"]).mean() > 0.9 and np.isfinite(picks["stbd"]).mean() > 0.9


# ---------------------------------------------------------------- editor
def test_editor_track_all_then_edit_undo(wd, view):
    ed = BT.BottomEditor(wd)
    msg = ed.track_all()
    assert "tracked" in msg and all(len(ed.track.side(s)) >= 2 for s in BT.SIDES) and ed.dirty
    s = "stbd"
    t = ed.track.side(s)
    n0 = len(t)
    x, y = ed.to_screen(view, s, t.rows[1], t.ranges[1])
    ed.tool = "remove"
    assert ed.press(view, x, y) and len(t) == n0 - 1
    assert ed.undo() and len(ed.track.side(s)) == n0
    # insert on empty ground then drag it
    ed.tool = "insert"
    ed.channel = "stbd"
    x, y = ed.to_screen(view, s, 40, 25.0)
    assert ed.press(view, x, y) and len(ed.track.side(s)) == n0 + 1
    x2, y2 = ed.to_screen(view, s, 45, 26.0)  # a point stays between its neighbours' pings
    assert ed.drag(view, x2, y2)
    ed.release()
    assert any(abs(r - 45) < 1.5 and abs(g - 26.0) < 0.3 for r, g in zip(ed.track.side(s).rows, ed.track.side(s).ranges))
    # the port channel is locked in stbd-only mode
    n_port = len(ed.track.side("port"))
    px, py = ed.to_screen(view, "port", 40, 25.0)
    ed.press(view, px, py)
    assert len(ed.track.side("port")) == n_port


def test_editor_right_click_removes_and_clear_and_offset(wd, view):
    ed = BT.BottomEditor(wd)
    ed.track_all()
    t = ed.track.side("port")
    n0, r0 = len(t), t.ranges.copy()
    x, y = ed.to_screen(view, "port", t.rows[1], t.ranges[1])
    assert ed.right_click(view, x, y) and len(t) == n0 - 1
    assert not ed.right_click(view, 1, 1)
    ed.channel = "stbd"
    before = ed.track.side("port").ranges.copy()
    ed.offset(1.0)
    assert np.allclose(ed.track.side("port").ranges, before)  # only the chosen channel moved
    ed.channel = "both"
    ed.clear()
    assert ed.track.is_empty


def test_track_from_ping_keeps_earlier_points(wd):
    ed = BT.BottomEditor(wd)
    ed.track_all()
    ed.clear()
    ed.track_all(from_row=0)
    ed.offset(2.0)
    before = ed.track.side("stbd").per_ping(wd.n_pings).copy()
    ed.track_all(from_row=120)
    after = ed.track.side("stbd").per_ping(wd.n_pings)
    assert np.allclose(before[:100], after[:100], atol=0.2)  # earlier part untouched
    assert abs(after[150] - before[150]) > 1.0  # later part re-picked (the offset is gone)


def test_overlay_renders_with_colour_and_background(wd, view):
    ed = BT.BottomEditor(wd)
    ed.track_all()
    plain = V.render_waterfall(wd, view, 900, 600)
    assert plain.mode == "L"
    im = V.render_waterfall(wd, view, 900, 600, bg=(255, 255, 255), overlay=ed.overlay("#00ff00"))
    assert im.mode == "RGB"
    a = np.asarray(im)
    assert (np.all(a == (0, 255, 0), axis=2)).sum() > 100  # the track line is drawn in the chosen colour
    assert tuple(a[2, 2]) == (255, 255, 255)  # margin uses the background


# ---------------------------------------------------------------- sidecar
def test_sidecar_roundtrip_rebinds_by_ping_number(wd, tmp_path):
    p = str(tmp_path / "a.jsf")
    open(p, "wb").close()
    ed = BT.BottomEditor(wd)
    ed.track_all()
    f = BT.save_for(p, ed.track)
    assert os.path.exists(f)
    back = BT.load_for(p, wd.stream, wd.ping_number)
    assert np.allclose(back.per_ping("stbd"), ed.track.per_ping("stbd"), atol=1e-6)
    # same pings, but every other ping missing: points follow the ping numbers
    sub = wd.ping_number[::2]
    half = BT.load_for(p, wd.stream, sub)
    assert half.n_pings == len(sub)
    full = ed.track.per_ping("stbd")[::2]
    both = np.isfinite(half.per_ping("stbd")) & np.isfinite(full)
    assert both.mean() > 0.9 and np.allclose(half.per_ping("stbd")[both], full[both], atol=0.15)
    assert BT.load_for(p, "other", wd.ping_number) is None
    BT.save_for(p, BT.BottomTrack(wd.stream, wd.ping_number))  # empty -> removes the stream and the file
    assert not os.path.exists(f)


def test_nadir_sidecar_survives_track_saves_and_removal(wd, tmp_path):
    p = str(tmp_path / "b.jsf")
    open(p, "wb").close()
    BT.save_nadir(p, BT.NadirSetting("percent", 50.0, True))
    ed = BT.BottomEditor(wd)
    ed.track_all()
    BT.save_for(p, ed.track)
    nd = BT.load_nadir(p)
    assert nd.mode == "percent" and nd.value == 50.0 and nd.fill
    BT.save_for(p, BT.BottomTrack(wd.stream, wd.ping_number))
    assert BT.load_nadir(p).value == 50.0 and os.path.exists(BT.sidecar_path(p))
    BT.save_nadir(p, None)
    assert not os.path.exists(BT.sidecar_path(p))
    with pytest.raises(ValueError):
        BT.NadirSetting("furlongs", 1).validate()
    with pytest.raises(ValueError):
        BT.NadirSetting("metres", -1).validate()


# ---------------------------------------------------------------- processing integration
def test_condition_uses_each_sides_own_track(wd):
    port, stbd = wd.raw_port, wd.raw_stbd
    ed = BT.BottomEditor(wd)
    ed.track_all()
    ed.channel = "stbd"
    ed.offset(3.0)  # starboard track 3 m deeper than port
    spec = G.ConditionSpec(bottom_track=ed.track)
    ap, as_ = G.bottom_altitudes(port, stbd, spec)
    assert np.nanmedian(as_) - np.nanmedian(ap) > 2.5
    _, _, alt = G.condition(port, stbd, spec)
    assert alt.shape == (port.n_pings,)
    # with no saved track both sides share the automatic pick
    a1, a2 = G.bottom_altitudes(port, stbd, G.ConditionSpec())
    assert np.array_equal(a1, a2)


def test_nadir_masks_and_fills(wd):
    spec0 = G.ConditionSpec()
    p0, s0, alt = G.condition(wd.raw_port, wd.raw_stbd, spec0)
    a = float(np.nanmedian(alt))
    spec = G.ConditionSpec(nadir_m=a * 0.5)
    p1, s1, _ = G.condition(wd.raw_port, wd.raw_stbd, spec)
    g = p1.range_m
    inside = g < a * 0.5 - 0.5
    assert np.isnan(p1.data[:, inside]).all() and np.isnan(s1.data[:, inside]).all()
    outside = g > a * 0.5 + 3
    assert np.allclose(np.nan_to_num(p0.data[:, outside]), np.nan_to_num(p1.data[:, outside]))
    pf, sf, _ = G.condition(wd.raw_port, wd.raw_stbd, G.ConditionSpec(nadir_m=a * 0.5, nadir_fill=True))
    assert np.isfinite(pf.data[:, inside]).mean() > 0.9  # no gap
    pp, _, alt_pp = G.condition(wd.raw_port, wd.raw_stbd, G.ConditionSpec(nadir_pct=50.0))
    assert np.isnan(pp.data[:, g < float(np.nanmin(alt_pp)) * 0.5 - 0.5]).all()
    with pytest.raises(ValueError):
        G.ConditionSpec(nadir_m=-1).validate()


def test_saved_track_and_nadir_reach_the_viewer_and_cli(jsf_path, tmp_path):
    p = str(tmp_path / "c.jsf")
    shutil.copy(jsf_path, p)
    st = V.Settings()
    w = V.load_waterfall(p, st, raw=True)
    ed = BT.BottomEditor(w)
    ed.track_all()
    BT.save_for(p, ed.track)
    BT.save_nadir(p, BT.NadirSetting("metres", 6.0, False))
    on = V.load_waterfall(p, st, ground=True)
    off = V.load_waterfall(p, V.Settings(use_saved_bottom=False), ground=True)
    mid = on.img.shape[1] // 2
    assert (on.img[:, mid - 3 : mid + 3] == 0).mean() > (off.img[:, mid - 3 : mid + 3] == 0).mean()
    assert cli.main(["waterfall", p, "-o", str(tmp_path / "w1.png")]) == 0
    assert cli.main(["waterfall", p, "-o", str(tmp_path / "w2.png"), "--bottom-track", "none", "--nadir-m", "2"]) == 0
    assert (tmp_path / "w1.png").exists() and (tmp_path / "w2.png").exists()


def test_gain_argv_carries_the_saved_track_switch():
    from sidescan import gui

    assert gui.gain_argv(V.Settings())[-2:] == ["--bottom-track", "auto"]
    assert gui.gain_argv(V.Settings(use_saved_bottom=False))[-2:] == ["--bottom-track", "none"]
    assert V.Settings.from_strings({"use_saved_bottom": False}).use_saved_bottom is False


# ---------------------------------------------------------------- preferences
def test_view_preferences_persist_and_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("SIDESCAN_CONFIG_DIR", str(tmp_path))
    ps = PAL.PaletteStore()
    assert ps.get_pref("wf_bg") == ps.get_pref("map_bg") == "#1c1e22" and ps.get_pref("bottom_color") == "#ff2020"
    ps.set_pref("wf_bg", "#ffffff")
    ps.set_pref("bottom_color", "#00ff00")
    ps2 = PAL.PaletteStore()
    assert ps2.get_pref("wf_bg") == "#ffffff" and ps2.get_pref("bottom_color") == "#00ff00"
    assert V.hex_to_rgb("#10ff80") == (16, 255, 128)
    with pytest.raises(Exception):
        ps.set_pref("nonsense", "#fff")


def test_map_background_reaches_the_overview():
    from sidescan import editor as ED

    mc = ED.MapController()
    assert mc.bg == (28, 30, 34)
    mc.bg = (255, 255, 255)
    import inspect

    assert "bg" in inspect.getsource(ED.MapController.overview_kwargs)


# ---------------------------------------------------------------- GUI (stub toolkit: real tkinter has not been run)
def test_bottom_window_and_dialogs_run_against_stub_toolkit(tmp_path, jsf_path):
    from sidescan import gui

    p = str(tmp_path / "d.jsf")
    shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.open_bottom_track()  # nothing selected: only logs
        app.selected = p
        app.canvas = mock.MagicMock()
        win = gui.BottomTrackWindow(app, p, V.Settings())
        win.canvas = mock.MagicMock()
        win.canvas.winfo_width.return_value = 900
        win.canvas.winfo_height.return_value = 600
        wd = V.load_waterfall(p, V.Settings(), raw=True)
        win.wd = wd
        win.view = V.WaterfallView.default(wd, 900, 600, 1.0)
        win._data_ready(wd)
        assert win.editor is not None and win.raw_mode
        win.v_channel.set("Starboard")
        win.v_set["port"]["threshold_db"].set("7")
        win._settings_typed("port")
        assert win._settings().port.threshold_db == 7.0 and win._settings().stbd.threshold_db == 7.0  # synchronised
        win.v_sync.set(False)
        win._flags_changed()
        win.v_set["stbd"]["threshold_db"].set("5")
        win._settings_typed("stbd")
        assert win._settings().stbd.threshold_db == 5.0 and win._settings().port.threshold_db == 7.0
        win.v_set["stbd"]["duration"].set("-1")
        win._settings_typed("stbd")  # invalid: reported, not raised
        win.v_alg.set(BT.ALGORITHM_LABELS["threshold"])
        win._alg_changed()
        assert win._settings().algorithm == "threshold"
        win.op_track_all()
        assert win.editor.channel == "stbd" and len(win.editor.track.side("stbd")) >= 2 and win.editor.track.side("port").is_empty
        assert win._overlay() is not None
        assert win.save() and os.path.exists(BT.sidecar_path(p))
        win.op_clear()
        win.op_undo()
        assert not win.editor.track.side("stbd").is_empty
        win.delete_saved.__func__  # exists
        win.editor.dirty = False
        win.close()


def test_nadir_dialog_and_background_methods_exist_and_apply(tmp_path, jsf_path):
    from sidescan import gui

    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.palettes.set_pref("map_bg", "#202020")
        app.apply_backgrounds()
        assert app.mc.bg == (32, 32, 32)
        app.nadir_dialog()  # no selection: only logs
        p = str(tmp_path / "e.jsf")
        shutil.copy(jsf_path, p)
        app.selected = p
        app.nadir_dialog()  # builds the dialog with the stub toolkit
        app.palettes.set_pref("map_bg", app.palettes.PREF_DEFAULTS["map_bg"])


def _draw(ed, view, p0, p1):
    assert ed.press(view, *p0) and ed.box is not None
    assert ed.drag(view, *p1)
    return ed.release(view)


def test_rectangle_removes_every_point_inside_in_one_undo(wd, view):
    ed = BT.BottomEditor(wd)
    ed.track_all()
    ed.tool = "box"
    n0 = {s: len(ed.track.side(s)) for s in BT.SIDES}
    t = ed.track.side("stbd")
    k0, k1 = 2, 6
    xa, ya = ed.to_screen(view, "stbd", t.rows[k0], t.ranges[k0])
    xb, yb = ed.to_screen(view, "stbd", t.rows[k1], t.ranges[k1])
    inside = int(sum(1 for r, g in zip(t.rows, t.ranges)
                     if min(xa, xb) - 3 <= ed.to_screen(view, "stbd", r, g)[0] <= max(xa, xb) + 3
                     and min(ya, yb) - 3 <= ed.to_screen(view, "stbd", r, g)[1] <= max(ya, yb) + 3))
    assert inside >= k1 - k0 + 1
    # drawn from the bottom right to the top left, a little wider than the points; the port track is not in it
    assert _draw(ed, view, (max(xa, xb) + 3, max(ya, yb) + 3), (min(xa, xb) - 3, min(ya, yb) - 3)) and ed.box is None
    assert len(ed.track.side("stbd")) == n0["stbd"] - inside and len(ed.track.side("port")) == n0["port"]
    assert f"{inside} points removed" in ed.message and ed.dirty
    assert ed.undo() and len(ed.track.side("stbd")) == n0["stbd"]                # one step brings them all back
    # only the chosen channel is touched: a rectangle over everything, port only
    ed.channel = "port"
    assert _draw(ed, view, (V.MARGIN_LEFT + 5, V.MARGIN_TOP + 5), (5000, 5000))
    assert len(ed.track.side("stbd")) == n0["stbd"] and len(ed.track.side("port")) < n0["port"]


def test_rectangle_in_the_margin_or_with_no_points_changes_nothing(wd, view):
    ed = BT.BottomEditor(wd)
    ed.track_all()
    ed.tool = "box"
    assert ed.press(view, 1, 1) is False and ed.box is None                       # the rulers are not part of the picture
    n = sum(len(ed.track.side(s)) for s in BT.SIDES)
    steps = len(ed._undo)
    assert _draw(ed, view, (V.MARGIN_LEFT + 5, V.MARGIN_TOP + 5), (V.MARGIN_LEFT + 30, V.MARGIN_TOP + 30)) is False   # no points there
    assert sum(len(ed.track.side(s)) for s in BT.SIDES) == n and len(ed._undo) == steps and "no points" in ed.message


def test_rectangle_tool_click_removes_the_point_under_it(wd, view):
    ed = BT.BottomEditor(wd)
    ed.track_all()
    ed.tool = "box"
    t = ed.track.side("port")
    n0 = len(t)
    x, y = ed.to_screen(view, "port", t.rows[3], t.ranges[3])
    assert ed.press(view, x, y) and ed.release(view) and len(t) == n0 - 1         # a click, not a rectangle: that point
    assert ed.undo() and len(ed.track.side("port")) == n0


def test_window_rectangle_tool_draws_the_band_and_removes(tmp_path, jsf_path):
    from sidescan import gui

    p = str(tmp_path / "r.jsf")
    shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.selected = p
        app.canvas = mock.MagicMock()
        win = gui.BottomTrackWindow(app, p, V.Settings())
        win.canvas = mock.MagicMock()
        win.canvas.winfo_width.return_value = 900
        win.canvas.winfo_height.return_value = 600
        wd = V.load_waterfall(p, V.Settings(), raw=True)
        win.wd = wd
        win.view = V.WaterfallView.default(wd, 900, 600, 1.0)
        win._data_ready(wd)
        win.op_track_all()
        win.v_tool.set("box")
        win._tool_changed()
        assert win.editor.tool == "box" and "Rectangle" in win.status.get()
        n0 = sum(len(win.editor.track.side(s)) for s in BT.SIDES)
        ev = lambda x, y: SimpleNamespace(x=x, y=y)
        win._press(ev(V.MARGIN_LEFT + 5, V.MARGIN_TOP + 5))
        assert win.editor.box is not None and win.canvas.create_rectangle.called
        win._drag_move(ev(899, 599))
        assert win.canvas.coords.called                                           # the band follows the pointer
        win._release(ev(899, 599))
        assert win.editor.box is None and win.canvas.delete.called                 # the band is removed again
        assert sum(len(win.editor.track.side(s)) for s in BT.SIDES) < n0           # a big area took points
        win.op_undo()
        assert sum(len(win.editor.track.side(s)) for s in BT.SIDES) == n0
        win.editor.dirty = False
        win.close()
