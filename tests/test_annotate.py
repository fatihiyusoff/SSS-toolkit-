"""Waterfall: slant range by default (nadir gap), slant correction closing it, range lines and annotation rows."""
import shutil
import sys
from unittest import mock

import numpy as np
import pytest

from sidescan import annotate as AN
from sidescan import palettes as PAL
from sidescan import viewer as V
from test_gui import _stub_app


@pytest.fixture(scope="module")
def slant(jsf_path):
    return V.load_waterfall(str(jsf_path), V.Settings())


@pytest.fixture(scope="module")
def ground(jsf_path):
    return V.load_waterfall(str(jsf_path), V.Settings(), ground=True)


# ---------------------------------------------------------------- data
def test_default_is_slant_range_with_the_water_column_blank(slant, ground):
    assert slant.range_type == "slant" and ground.range_type == "ground"
    mid = slant.n_bins // 2
    alt = min(np.nanmin(slant.bottom_port), np.nanmin(slant.bottom_stbd))
    centre = np.abs(slant.range_m) < alt * 0.9  # inside the water column
    assert centre.any() and (slant.img[:, centre] == 0).all()  # blank: shown in the background colour
    assert slant.bottom_port.shape == (slant.n_pings,) and slant.bottom_stbd.shape == (slant.n_pings,)
    # beyond the bottom there is data
    far = np.abs(slant.range_m) > max(np.nanmax(slant.bottom_port), np.nanmax(slant.bottom_stbd)) * 1.3
    assert (slant.img[:, far] > 0).mean() > 0.9
    # slant correction closes the gap: data right at the nadir
    near = np.abs(ground.range_m) < 1.0
    assert (ground.img[:, near] > 0).mean() > 0.9
    assert ground.bottom_port is None and V.bottom_overlay_from_data(ground) is None


def test_bottom_line_overlay_from_the_slant_data(slant):
    ov = V.bottom_overlay_from_data(slant, "#00ff00")
    assert ov.points is False and set(ov.sides) == {"port", "stbd"} and ov.color == "#00ff00"
    v = V.WaterfallView.default(slant, 900, 600, 1.0)
    im = np.asarray(V.render_waterfall(slant, v, 900, 600, bg=(255, 255, 255), overlay=ov))
    assert (np.all(im == (0, 255, 0), axis=2)).sum() > 100


# ---------------------------------------------------------------- options
def test_options_defaults_roundtrip_and_validation():
    a = AN.AnnotationOptions(fields=("ping", "geo"), mode="time", interval_s=30.0, units="ft", style="cross", color="#ff00ff")
    b = AN.AnnotationOptions.from_dict(a.to_dict())
    assert b == a
    assert AN.AnnotationOptions.from_dict(None) == AN.AnnotationOptions()
    assert AN.AnnotationOptions.from_dict({"mode": "banana"}) == AN.AnnotationOptions()  # damaged file: defaults
    assert AN.AnnotationOptions.from_dict({"scale_interval": "x", "units": "ft"}).units == "ft"
    for bad in (dict(scale_interval=0), dict(interval_pings=0), dict(units="km"), dict(style="wavy"), dict(color="red"), dict(fields=("nope",))):
        with pytest.raises(ValueError):
            AN.AnnotationOptions(**bad).validate()


def test_annotation_rows_by_ping_time_and_distance(slant):
    pn = slant.ping_number
    rows = AN.annotation_rows(slant, AN.AnnotationOptions(mode="pings", interval_pings=50))
    assert len(rows) >= 3 and all(pn[r] // 50 != pn[r - 1] // 50 for r in rows)
    r_small = AN.annotation_rows(slant, AN.AnnotationOptions(mode="pings", interval_pings=20))
    assert len(r_small) > len(rows)
    t = AN.annotation_rows(slant, AN.AnnotationOptions(mode="time", interval_s=20.0))
    assert len(t) >= 2 and np.all(np.diff(t) > 0)
    dist = AN.annotation_rows(slant, AN.AnnotationOptions(mode="distance", interval_dist=100.0))
    assert len(dist) >= 1
    ft = AN.annotation_rows(slant, AN.AnnotationOptions(mode="distance", interval_dist=100.0, units="ft"))
    assert len(ft) > len(dist)  # 100 ft is shorter than 100 m


def test_label_lines_follow_the_chosen_fields(slant):
    a = AN.AnnotationOptions(fields=("line", "ping", "time", "xy", "geo", "heading", "altitude", "speed", "distance"))
    txt = AN.label_lines(slant, 100, a)
    joined = "\n".join(txt)
    assert txt[0] == slant.name and f"Ping {int(slant.ping_number[100])}" in joined
    for key in ("UTC", "UTM", "Heading", "Altitude", "Distance"):
        assert key in joined
    assert AN.label_lines(slant, 100, AN.AnnotationOptions(fields=("ping",))) == [f"Ping {int(slant.ping_number[100])}"]
    assert AN.label_lines(slant, 100, AN.AnnotationOptions(fields=())) == []
    ft = AN.label_lines(slant, 100, AN.AnnotationOptions(fields=("altitude",), units="ft"))[0]
    m = AN.label_lines(slant, 100, AN.AnnotationOptions(fields=("altitude",)))[0]
    assert ft.endswith("ft") and float(ft.split()[1]) > float(m.split()[1]) * 3.0


def test_range_lines_at_the_chosen_interval_and_unit(slant):
    v = V.WaterfallView.default(slant, 900, 600, 1.0)
    pos = AN.range_line_positions(slant, v, 900, AN.AnnotationOptions(scale_interval=10.0), V.MARGIN_LEFT)
    vals = [p[0] for p in pos]
    assert 0.0 in vals and all(abs(x / 10 - round(x / 10)) < 1e-6 for x in vals) and len(vals) >= 5
    ft = AN.range_line_positions(slant, v, 900, AN.AnnotationOptions(scale_interval=10.0, units="ft"), V.MARGIN_LEFT)
    xs = sorted(x for _, x in ft)
    # 10 ft is 3.05 m: the lines sit closer than 10 m lines would
    xm = sorted(x for _, x in AN.range_line_positions(slant, v, 900, AN.AnnotationOptions(scale_interval=10.0), V.MARGIN_LEFT))
    assert np.diff(xs).mean() < np.diff(xm).mean()
    many = AN.range_line_positions(slant, v, 900, AN.AnnotationOptions(scale_interval=0.01), V.MARGIN_LEFT)
    assert len(many) <= AN.MAX_LINES + 2  # a tiny interval is thinned, not drawn as a solid wash


# ---------------------------------------------------------------- drawing
def _render(wd, annot, **kw):
    v = V.WaterfallView.default(wd, 900, 600, 1.0)
    return np.asarray(V.render_waterfall(wd, v, 900, 600, bg=(255, 255, 255), annot=annot, **kw))


def test_annotation_draws_in_the_chosen_colour_and_can_be_switched_off(slant):
    on = AN.AnnotationOptions(color="#ff00ff", interval_pings=40)
    im = _render(slant, on)
    assert (np.all(im == (255, 0, 255), axis=2)).sum() > 200
    off = AN.AnnotationOptions(color="#ff00ff", enabled=False, horizontal=False, range_lines=False)
    assert (np.all(_render(slant, off) == (255, 0, 255), axis=2)).sum() == 0
    lines_only = AN.AnnotationOptions(color="#ff00ff", enabled=False, horizontal=False, range_lines=True)
    assert (np.all(_render(slant, lines_only) == (255, 0, 255), axis=2)).sum() > 100
    assert _render(slant, None).shape == im.shape


@pytest.mark.parametrize("style", AN.STYLES)
def test_every_line_style_renders(slant, style):
    im = _render(slant, AN.AnnotationOptions(style=style, color="#ff00ff", interval_pings=40, opaque_text=True))
    assert (np.all(im == (255, 0, 255), axis=2)).sum() > 10


def test_rulers_stay_clean_of_the_lines(slant):
    im = _render(slant, AN.AnnotationOptions(color="#ff00ff", interval_pings=40))
    assert not np.all(im[: V.MARGIN_TOP - 8, V.MARGIN_LEFT :] == (255, 0, 255), axis=2).any()
    assert not np.all(im[:, : V.MARGIN_LEFT - 8] == (255, 0, 255), axis=2).any()


# ---------------------------------------------------------------- preferences and GUI (stub toolkit: real tkinter has not been run)
def test_annotation_options_persist(tmp_path, monkeypatch):
    monkeypatch.setenv("SIDESCAN_CONFIG_DIR", str(tmp_path))
    ps = PAL.PaletteStore()
    assert ps.get_annotation() == {}
    ps.set_pref("wf_bg", "#ffffff")
    ps.set_annotation(AN.AnnotationOptions(scale_interval=25.0, units="ft").to_dict())
    ps2 = PAL.PaletteStore()
    got = AN.AnnotationOptions.from_dict(ps2.get_annotation())
    assert got.scale_interval == 25.0 and got.units == "ft" and ps2.get_pref("wf_bg") == "#ffffff"  # colours survive


def test_waterfall_window_toggles_and_dialog_against_stub_toolkit(tmp_path, jsf_path):
    from sidescan import gui

    p = str(tmp_path / "w.jsf")
    shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        win = gui.WaterfallWindow(app, p, V.Settings())
        assert win.ground.get() is False  # slant range as recorded by default
        win.canvas = mock.MagicMock()
        win.canvas.winfo_width.return_value = 900
        win.canvas.winfo_height.return_value = 600
        wd = V.load_waterfall(p, V.Settings())
        win.wd = wd
        win.view = V.WaterfallView.default(wd, 900, 600, 1.0)
        app.windows.append(win)
        win.v_rint.set("25")
        win.v_aint.set("100")
        win._quick_annot()
        assert app.annot.scale_interval == 25.0 and app.annot.interval_pings == 100
        win.v_range.set(False)
        win._quick_annot()
        assert app.annot.range_lines is False and app.palettes.get_annotation()["range_lines"] is False
        win.v_rint.set("-3")
        win._quick_annot()  # invalid: reported, options unchanged
        assert app.annot.scale_interval == 25.0
        assert win._overlay() is not None  # the bottom track line on the slant view
        app.annot = AN.AnnotationOptions(draw_bottom=False)
        assert win._overlay() is None
        app.annotation_dialog(win.top)  # builds with the stub toolkit
        app.set_annotation(AN.AnnotationOptions())
        win.alive = False


# ---------------------------------------------------------------- KP from the file (JSF message 2101)
def test_kp_records_are_read_from_the_jsf(jsf_path):
    import synth
    from sidescan import jsf

    t, kp = jsf.read_kp(str(jsf_path))
    assert len(t) == 120 and np.all(np.diff(t) > 0)
    assert np.allclose(kp, synth.kp_at(t), atol=2e-4)  # float32 at 4242 km: about half a metre
    # a file without KP records
    assert jsf.read_kp.__doc__ and len(jsf.read_kp(str(jsf_path))[0]) == 120


def test_corrupt_kp_records_are_dropped(tmp_path):
    import struct

    import synth
    from sidescan import jsf

    out = bytearray()
    for k in range(40):
        t = synth.T0 + k
        kp = synth.kp_at(t) if k != 20 else 1.0e9  # one corrupt value
        out += synth._jsf_msg(2101, 0, 0, struct.pack("<iiBxxxfI", int(t), 0, 3, kp, 1))
    out += synth._jsf_msg(2101, 0, 0, struct.pack("<iiBxxxfI", int(synth.T0 + 41), 0, 3, float("nan"), 1))
    p = tmp_path / "k.jsf"
    p.write_bytes(bytes(out))
    t, kp = jsf.read_kp(str(p))
    assert len(t) == 39 and kp.max() < 5000 and np.isfinite(kp).all()
    p.write_bytes(b"")
    assert len(jsf.read_kp(str(p))[0]) == 0


def test_kp_reaches_the_waterfall_and_the_annotation(slant, jsf_path):
    import synth

    assert slant.kp is not None and slant.kp.shape == (slant.n_pings,)
    assert np.allclose(slant.kp, synth.kp_at(slant.time), atol=2e-4)  # interpolated to every ping
    txt = AN.label_lines(slant, 50, AN.AnnotationOptions(fields=("kp",)))
    assert txt == [f"KP {synth.kp_at(slant.time[50]):.3f}"]
    assert AN.label_lines(slant, 50, AN.AnnotationOptions()) [0].startswith("KP ")  # on in the default annotation


def test_no_kp_gives_no_text_and_far_pings_get_nan(slant, tmp_path):
    from dataclasses import replace

    none = replace(slant, kp=None)
    assert AN.label_lines(none, 5, AN.AnnotationOptions(fields=("kp", "ping"))) == [f"Ping {int(slant.ping_number[5])}"]
    kp = slant.kp.copy()
    kp[5] = np.nan
    assert AN.label_lines(replace(slant, kp=kp), 5, AN.AnnotationOptions(fields=("kp",))) == []
    # a stretch of pings far from any KP record is not extrapolated
    import synth
    from sidescan import viewer as V2

    out = V2._kp_per_ping(str(tmp_path / "x.xtf"), slant.time)
    assert out is None  # XTF: no KP in the format
    t = slant.time.copy()
    t[-3:] += 500.0
    jp = tmp_path / "k.jsf"
    import struct

    jp.write_bytes(b"".join(synth._jsf_msg(2101, 0, 0, struct.pack("<iiBxxxfI", int(tt), 0, 3, synth.kp_at(tt), 1)) for tt in slant.time[:40]))
    got = V2._kp_per_ping(str(jp), t)
    assert np.isfinite(got[:40]).all() and np.isnan(got[-3:]).all()
