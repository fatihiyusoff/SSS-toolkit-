"""Tests of the non-tkinter window logic: line processing, main view, waterfall renderer."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sidescan import viewer as V


def _p(stream, freq, side="port"):
    return NS(stream=stream, frequency_hz=freq, side=side)


def test_choose_stream_by_frequency_count_and_name():
    pings = [_p("sub20", 100e3), _p("sub20", 100e3, "stbd"), _p("sub21", 400e3), _p("sub21", 400e3, "stbd"), _p("sub21", 400e3)]
    assert V.choose_stream(pings, "high") == "sub21"
    assert V.choose_stream(pings, "low") == "sub20"
    assert V.choose_stream(pings, "most") == "sub21"
    assert V.choose_stream(pings, "sub20") == "sub20"
    nof = [_p("sub20", None), _p("sub21", None)]
    assert V.choose_stream(nof, "high") == "sub21" and V.choose_stream(nof, "low") == "sub20"
    with pytest.raises(ValueError):
        V.choose_stream([], "high")
    with pytest.raises(ValueError):
        V.choose_stream(pings, "bogus")


def test_auto_pixel_respects_request_and_memory_limit():
    assert V.auto_pixel(1e5, None) == 0.25  # small line: finest default
    assert V.auto_pixel(4.8e6, None) == pytest.approx(np.sqrt(4.8e6 / 8e6), rel=1e-6)
    assert V.auto_pixel(4.8e6, 2.0) == 2.0
    px = V.auto_pixel(4.8e6, 0.1)  # the user's 23179 x 20958 case: 0.1 m would be too big
    assert px > 0.1 and (4.8e6 / px**2) <= 2.5e8 * 1.001


def test_settings_from_strings_validation_and_kwargs():
    s = V.Settings.from_strings({"freq": "low", "overview_px": "", "nav_method": "kalman", "nav_accel": "0.003",
                                 "offset_stbd": "1", "usbl_sigma": "", "heading_constraint": True})
    assert s.freq == "low" and s.overview_px is None and s.nav_accel == 0.003 and s.usbl_sigma is None
    kw = s.track_kwargs(zone=11)
    assert kw["zone"] == 11 and kw["offset_stbd_m"] == 1.0 and kw["nav_options"]["accel_sigma"] == 0.003
    with pytest.raises(ValueError, match="Layback"):
        V.Settings.from_strings({"layback": "x"})
    with pytest.raises(ValueError):
        V.Settings.from_strings({"nav_method": "magic"})
    assert V.Settings(nav_method="window").track_kwargs()["nav_options"] == {}


@pytest.fixture(scope="module")
def line(jsf_path):
    return V.process_line(str(jsf_path), V.Settings(offset_stbd=1.0))


def test_process_line_gives_a_georeferenced_quicklook(line):
    assert line.stream in ("sub20", "sub21") and line.img.dtype == np.uint8 and line.n_pings == 240
    assert (np.asarray(line.img) > 0).mean() > 0.05 and line.pixel_m >= 0.25
    w, s, e, n = line.bounds
    assert w < line.track_E.min() < line.track_E.max() < e and s < line.track_N.min() < line.track_N.max() < n
    assert line.zone == 47 and line.nav_text  # synthetic scene is near lon 101.65


def test_process_line_reports_progress_and_respects_zone(jsf_path):
    msgs = []
    ln = V.process_line(str(jsf_path), V.Settings(freq="low"), progress=msgs.append, zone=47)
    assert any("reading" in m for m in msgs) and any("done" in m for m in msgs) and ln.zone == 47


def _two_lines(line):
    other = V.LineData(**{**line.__dict__, "name": "other.jsf", "west": line.west + 400.0,
                          "track_E": line.track_E + 400.0, "img": np.asarray(line.img).copy()})
    return [line, other]


def test_view_fit_zoom_and_pan(line):
    lines = _two_lines(line)
    v = V.View()
    v.fit(lines, 800, 600)
    b = np.array([l.bounds for l in lines])
    # whole extent is inside the viewport after fit
    x0, y0 = v.world(0, 600, 800, 600)
    x1, y1 = v.world(800, 0, 800, 600)
    assert x0 <= b[:, 0].min() and x1 >= b[:, 2].max() and y0 <= b[:, 1].min() and y1 >= b[:, 3].max()
    # zoom keeps the world point under the cursor fixed
    before = v.world(300, 200, 800, 600)
    v.zoom_at(300, 200, 2.0, 800, 600)
    assert v.world(300, 200, 800, 600) == pytest.approx(before) and v.scale > 0
    s0 = v.scale
    v.pan(50, -20)
    assert v.scale == s0


def test_render_overview_hit_test_and_selection(line):
    lines = _two_lines(line)
    v = V.View()
    v.fit(lines, 900, 600)
    im = V.render_overview(lines, v, 900, 600, selected=1)
    a = np.asarray(im)
    assert a.shape == (600, 900, 3)
    bg = np.array([28, 30, 34])
    assert (np.abs(a.astype(int) - bg).sum(axis=2) > 30).mean() > 0.03  # something was drawn
    assert ((a[..., 0] == 255) & (a[..., 1] == 235) & (a[..., 2] == 0)).any()  # selected track colour
    # a point on each line's data hits that line; far corner hits nothing
    for i, ln in enumerate(lines):
        mid = len(ln.track_E) // 2
        sx, sy = v.screen(ln.track_E[mid], ln.track_N[mid], 900, 600)
        assert V.hit_line(lines, v, 900, 600, float(sx) + 12, float(sy), tol_px=1) in (i, 1 if i == 0 else 0, i)
    assert V.hit_line(lines, v, 900, 600, 1, 1) is None
    assert "UTM 47N" in V.cursor_text(lines, v, 900, 600, 450, 300)
    # zoomed in far enough to see single pixels still renders
    v.zoom_at(450, 300, 40, 900, 600)
    assert np.asarray(V.render_overview(lines, v, 900, 600)).shape == (600, 900, 3)
    # nothing loaded
    assert np.asarray(V.render_overview([], V.View(scale=1.0), 100, 80)).shape == (80, 100, 3)


def test_overlap_draws_later_lines_on_top(line):
    dense = np.asarray(line.img)
    bright = np.full_like(dense, 250)
    bright[dense == 0] = 0
    dark = V.LineData(**{**line.__dict__, "img": np.where(dense > 0, 5, 0).astype(np.uint8)})
    b2 = V.LineData(**{**line.__dict__, "img": bright})
    v = V.View()
    v.fit([dark], 400, 300)
    a = np.asarray(V.render_overview([dark, b2], v, 400, 300, tracks=False, labels=False))[..., 0]
    c = np.asarray(V.render_overview([b2, dark], v, 400, 300, tracks=False, labels=False))[..., 0]
    a, c = a[:250], c[:250]  # leave out the scale bar at the bottom
    assert a.max() > 200 and c.max() < 60


@pytest.fixture(scope="module")
def wd(jsf_path):
    return V.load_waterfall(str(jsf_path), V.Settings())


def test_load_waterfall_shape_and_streams(wd):
    assert wd.img.dtype == np.uint8 and wd.n_pings == 240 and wd.n_bins == wd.range_m.size
    assert wd.range_m[0] < 0 < wd.range_m[-1] and {"sub20", "sub21"} <= set(wd.streams)
    assert 0.5 < wd.spacing_m < 5.0  # 2.5 m/s * 0.5 s in the synthetic scene


def test_waterfall_render_scroll_zoom_and_info(wd):
    w, h = 700, 500
    v = V.WaterfallView.default(wd, w, h)
    im = V.render_waterfall(wd, v, w, h)
    assert im.size == (w, h) and np.asarray(im)[V.MARGIN_TOP + 5 :, V.MARGIN_LEFT + 5 :].std() > 5
    v.row0 = 1e9
    V.render_waterfall(wd, v, w, h)
    assert 0 <= v.row0 <= wd.n_pings  # clamped
    v.row0 = 100
    v.zoom(wd, 4.0, w, h, 300, 200)
    assert v.bpp < wd.n_bins / w and 0 <= v.col0 <= wd.n_bins
    V.render_waterfall(wd, v, w, h, black=30, white=200, gamma=0.8)
    info = V.waterfall_info(wd, v, w, h, 400, 250)
    assert info and info["ping"] in set(map(int, wd.ping_number)) and info["side"] in ("port", "starboard")
    assert "ping" in V.info_text(info) and V.info_text(None) == ""
    assert V.waterfall_info(wd, v, w, h, 5, 5) is None  # in the ruler margin


def test_waterfall_slant_vs_ground(jsf_path):
    s = V.load_waterfall(str(jsf_path), V.Settings(), ground=False, egn=False)
    g = V.load_waterfall(str(jsf_path), V.Settings(), ground=True)
    assert s.range_type == "slant" and g.range_type == "ground"
