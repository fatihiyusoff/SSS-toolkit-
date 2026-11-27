"""Properties panel, shared colour scale, waterfall colour sync and the import options window (no display needed)."""
import shutil
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from sidescan import gui, panel as PN
from sidescan import palettes as PAL
from sidescan import viewer as V
from tests.test_gui import _Var, _stub_app, _wait


def _line(p1, p99, lo=-60.0, hi=0.0, n=100):
    rng = np.random.default_rng(1)
    lev = (1 + rng.random((n, n)) * 65534).astype(np.uint16)
    return SimpleNamespace(level=lev, db_lo=lo, db_hi=hi, db_p1=p1, db_p99=p99)


# ---------------------------------------------------------------------------- the colour range helpers
def test_shown_range_follows_the_mode():
    a, b = _line(-40, -10), _line(-50, -20)
    sc = PAL.ColorScale(mode="auto_line")
    assert PAL.shown_range(sc, [a, b], b) == (-50, -20)
    assert PAL.shown_range(sc, [a, b], None) == (-50, -10)
    assert PAL.shown_range(PAL.ColorScale(mode="auto_all"), [a, b], b) == (-50, -10)
    assert PAL.shown_range(PAL.ColorScale(mode="manual", vmin=-30, vmax=-5), [a, b], a) == (-30, -5)
    assert PAL.shown_range(sc, [], None) == (0.0, 1.0)


def test_waterfall_levels_round_trip_and_limits():
    lo, hi = -50.0, -10.0
    assert PAL.db_to_wf_level(lo, lo, hi) == 0 and PAL.db_to_wf_level(hi, lo, hi) == 255
    for lev in (0, 30, 128, 255):
        assert PAL.db_to_wf_level(PAL.wf_level_to_db(lev, lo, hi), lo, hi) == pytest.approx(lev)
    b, w = PAL.waterfall_black_white(-30.0, -20.0, lo, hi)
    assert b == pytest.approx(127.5) and w == pytest.approx(191.25)
    b, w = PAL.waterfall_black_white(-200.0, 100.0, lo, hi)            # outside the data: limited to the slider ranges
    assert (b, w) == (0.0, 255.0)
    b, w = PAL.waterfall_black_white(-12.0, -12.0, lo, hi)
    assert w - b >= 1.0


def test_to_image_returns_the_db_range():
    from sidescan import processing as P

    d = np.tile(10 ** (np.linspace(-40, -10, 200) / 20.0), (50, 1)).astype(np.float32)
    wf = P.Waterfall(d, np.arange(200.0), "ground", "port", "s", np.arange(50), np.arange(50.0), *(np.zeros(50),) * 4)
    img, lo, hi = P.to_image(wf, return_range=True)
    assert img.shape == d.shape and lo == pytest.approx(-39.7, abs=0.5) and hi == pytest.approx(-10.3, abs=0.5)
    assert np.array_equal(img, P.to_image(wf))


def test_waterfall_data_carries_its_db_range_and_the_cache_keeps_it(jsf_path, tmp_path):
    from sidescan import cache as CA

    c = CA.DiskCache(str(tmp_path / "c"))
    CA.set_default(c)
    try:
        st = V.Settings(overview_px=0.5)
        wd = V.load_waterfall(str(jsf_path), st)
        assert wd.db_hi > wd.db_lo and wd.db_hi - wd.db_lo > 1.0
        wd2 = V.load_waterfall(str(jsf_path), st)                      # from the cache
        assert c.hits >= 1 and wd2.db_lo == pytest.approx(wd.db_lo) and wd2.db_hi == pytest.approx(wd.db_hi)
    finally:
        CA.set_default(None)


# ---------------------------------------------------------------------------- the Display tab logic
def _control(tmp_path, lines=None, mode="auto_line"):
    store = PAL.PaletteStore(str(tmp_path / "pal"))
    state = {"scale": PAL.ColorScale(mode=mode), "saved": []}

    def apply(sc, save):
        state["scale"] = sc
        if save:
            state["saved"].append(sc)

    lines = lines if lines is not None else [_line(-40, -10), _line(-50, -20)]
    ctl = PN.DisplayControl(lambda: state["scale"], apply, lambda: lines, lambda: lines[-1] if lines else None, store)
    return ctl, state


def test_display_control_changes_the_scale(tmp_path):
    ctl, st = _control(tmp_path)
    assert ctl.shown() == (-50, -20)
    ctl.set_mode("manual")                       # starts from what is on screen, nothing jumps
    assert st["scale"].mode == "manual" and (st["scale"].vmin, st["scale"].vmax) == (-50, -20)
    ctl.move_min(-45.0)                          # a slider: live, not saved
    assert st["scale"].vmin == -45.0 and st["saved"][-1].mode == "manual" and len(st["saved"]) == 1
    ctl.move_min(-5.0)                           # cannot cross the maximum
    assert st["scale"].vmin < st["scale"].vmax
    ctl.move_max(-60.0)
    assert st["scale"].vmax > st["scale"].vmin
    ctl.set_gamma(2.0)
    assert st["scale"].gamma == 2.0
    ctl.set_gamma(99.0)
    assert st["scale"].gamma == 10.0
    ctl.set_palette(ctl.store.names()[1])
    assert st["scale"].palette == ctl.store.names()[1] and st["saved"][-1].palette == st["scale"].palette
    ctl.set_flags(invert=True, smooth=False)
    assert st["scale"].invert is True and st["scale"].smooth is False
    ctl.fit()
    m = ctl.model()
    assert (st["scale"].vmin, st["scale"].vmax) == (m.p1, m.p99) and st["scale"].mode == "manual"
    ctl.full()
    assert st["scale"].vmin == m.db_lo and st["scale"].vmax == m.db_hi
    ctl.reset()
    assert st["scale"].mode == "auto_line" and st["scale"].gamma == 1.0
    with pytest.raises(ValueError):
        ctl.set_palette("nope")
    with pytest.raises(ValueError):
        ctl.set_mode("x")
    with pytest.raises(ValueError):
        ctl.set_range(5, 5)


def test_display_control_with_no_lines(tmp_path):
    ctl, st = _control(tmp_path, lines=[])
    assert ctl.shown() == (0.0, 1.0) and ctl.data_limits() == (0.0, 1.0)
    ctl.set_mode("manual")
    assert st["scale"].vmax > st["scale"].vmin


# ---------------------------------------------------------------------------- text of the other tabs
def test_acoustic_rows_and_summaries():
    raw = V.RawLine(path="/d/a.jsf", name="a.jsf", fmt="jsf", size_mb=412.0,
                    streams={"sub20": {"pings": 3000, "freq_hz": 410000.0, "max_range_m": 150.0},
                             "sub21": {"pings": 1500, "freq_hz": None, "max_range_m": 150.0}},
                    t_start=0.0, t_end=600.0, lat=np.zeros(2), lon=np.zeros(2), altitude_m=12.5, heading_deg=15.0)
    rows = dict(PN.acoustic_rows(raw))
    assert rows["Format"] == "JSF" and "410 kHz, 3000 pings, range 150 m, 5.0 pings/s" in rows["Stream LF"]
    assert "frequency not recorded" in rows["Stream HF"] and rows["Recorded compass"] == "15 deg"
    ln = SimpleNamespace(stream="sub20", name="a.jsf", freq_hz=410000.0, n_pings=3000, info={"gain": "egn"})
    assert "Stream LF  (used)" in dict(PN.acoustic_rows(raw, ln))
    assert PN.acoustic_rows(None, None) == [("File", "-")]
    assert PN.gain_rows(ln) == [("Line", "a.jsf"), ("Gain", "egn")] and PN.gain_rows(None) == [("Line", "-")]
    assert PN.import_summary(["/x/a.jsf", "/x/b.jsf"]) == "a.jsf, b.jsf"
    assert PN.import_summary([f"/x/{i}.jsf" for i in range(5)]) == "0.jsf, 1.jsf … and 3 more (5 files)"


def test_settings_describe_their_gain_and_lines_carry_it(jsf_path):
    t = V.Settings(gain_method="egn", egn=300, angle_flat=0.5).gain_text()
    assert "window 300" in t and "near-nadir flattening 0.5" in t and "destripe" in t
    assert "near-nadir" not in V.Settings(angle_flat=0.0).gain_text()
    assert V.Settings(gain_method="none", ping_eq=0, destripe=0).gain_text() == "none"
    ln = V.process_line(str(jsf_path), V.Settings(overview_px=0.5))
    assert ln.info["gain"].startswith("egn")


# ---------------------------------------------------------------------------- the window, on the stub toolkit
def _app(tmp_path, jsf_path, names=("A.jsf",)):
    paths = []
    for n in names:
        p = str(tmp_path / n)
        shutil.copy(jsf_path, p)
        paths.append(p)
    app = gui.App(mock.MagicMock())
    app.canvas = mock.MagicMock()
    app.canvas.winfo_width.return_value = 900
    app.canvas.winfo_height.return_value = 600
    return app, paths


def test_properties_panel_follows_the_selection_and_the_scale(tmp_path, jsf_path):
    with mock.patch.dict(sys.modules, _stub_app()):
        app, (p,) = _app(tmp_path, jsf_path)
        app.import_paths([p])
        assert _wait(app, lambda: p in app.raws)
        app.selected = p
        app._update_props()
        assert app.panel.acoustic_keys and app.panel.prop_keys          # a raw file: details and acoustic rows
        app.process_paths([p])
        assert _wait(app, lambda: p in app.results)
        app._update_props()
        # the Display tab: changing the scale anywhere updates the map's scale and the tab
        app.panel.display.set_mode("manual")
        assert app.mc.scale.mode == "manual"
        v0 = app.mc.scale.vmin
        app.panel.display.move_min(v0 + 1.0)
        assert app.mc.scale.vmin == pytest.approx(v0 + 1.0)
        app.panel.refresh_display()
        assert app.panel.d_mode.get() == "manual"
        # Apply gain on the selected line reprocesses it with the entries of the Gain tab
        app.v["angle_flat"].set("0.5")
        app.panel.apply_gain()
        assert _wait(app, lambda: app.state.get(p) == "done" and app.results[p].info["gain"].count("0.5") == 1)


def test_waterfall_window_takes_black_and_white_from_the_main_scale(tmp_path, jsf_path):
    with mock.patch.dict(sys.modules, _stub_app()):
        app, (p,) = _app(tmp_path, jsf_path)
        app.import_paths([p])
        app.process_paths([p])
        assert _wait(app, lambda: p in app.results)
        w = gui.WaterfallWindow.__new__(gui.WaterfallWindow)           # only the colour logic, no window
        w.app, w.path, w.raw_mode, w.alive, w._syncing = app, p, False, False, False
        w.black, w.white = _Var(0.0), _Var(255.0)
        w.wd = SimpleNamespace(db_lo=-50.0, db_hi=-10.0)
        sc = PAL.ColorScale(mode="manual", vmin=-30.0, vmax=-20.0, gamma=2.0)
        app.mc.set_color_scale(sc, app.palettes.lut(sc))
        w.sync_scale(redraw=False)
        assert w.black.get() == pytest.approx(127.5) and w.white.get() == pytest.approx(191.25)
        assert w._gamma() == pytest.approx(0.5)
        sc = PAL.ColorScale(mode="auto_line")
        app.mc.set_color_scale(sc, app.palettes.lut(sc))
        w.sync_scale(redraw=False)
        assert (w.black.get(), w.white.get()) == (0.0, 255.0)
        # moving the sliders of the waterfall sets the manual range of the whole application
        w.black.set(51.0)
        w.white.set(204.0)
        other = mock.MagicMock()
        app.windows.append(other)
        w._push_range()
        s = app.mc.scale
        assert s.mode == "manual" and s.vmin == pytest.approx(-42.0) and s.vmax == pytest.approx(-18.0)
        other.sync_scale.assert_called_once()
        assert app.palettes.load_scale().mode == "manual"
        # the bottom track view (raw display gain) is not part of the scale
        w.raw_mode = True
        w.black.set(10.0)
        w.sync_scale(redraw=False)
        assert w.black.get() == 10.0


def test_import_window_sets_the_options_and_imports(tmp_path, jsf_path):
    with mock.patch.dict(sys.modules, _stub_app()):
        app, (p,) = _app(tmp_path, jsf_path)
        got = []
        PN.import_options_dialog(app, [p], got.append)                  # builds the window on the stub toolkit
        app.v["heading_source"].set("track course")
        app.v["position_source"].set("NMEA position")
        st = app._settings()
        assert st.heading_source == "track" and st.position_source == "nmea"
        assert V.Settings.from_strings({"position_source": "ping header"}).position_source == "header"
        with mock.patch.object(PN, "import_options_dialog") as dlg:
            app.ask_import([p])
            dlg.assert_called_once()
            app.import_ask.set(False)
            app.ask_import([p])
            dlg.assert_called_once()                                     # not asked again
        assert _wait(app, lambda: p in app.raws)
