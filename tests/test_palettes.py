import json
import sys
from unittest import mock

import numpy as np
import pytest

from sidescan import editor as ED
from sidescan import palettes as PAL
from sidescan import viewer as V

import test_gui
from test_gui import _stub_app, _wait


@pytest.fixture(scope="module")
def line(jsf_path):
    return V.process_line(str(jsf_path), V.Settings(overview_px=0.5))


def test_every_builtin_palette_makes_a_valid_table_and_invert_reverses_it():
    for name, stops in PAL.BUILTIN.items():
        pal = PAL.Palette(name, stops, builtin=True).validate()
        lut = pal.lut()
        assert lut.shape == (256, 3) and lut.dtype == np.uint8
        assert np.array_equal(pal.lut(invert=True), lut[::-1])
    grey = PAL.Palette("Grey", PAL.BUILTIN["Grey"]).lut()
    assert tuple(grey[0]) == (0, 0, 0) and tuple(grey[255]) == (255, 255, 255) and 126 <= grey[128][0] <= 129
    # banded (not smooth) uses few distinct colours
    assert len({tuple(c) for c in PAL.Palette("s", PAL.BUILTIN["Spectrum"]).lut(smooth=False, steps=12)}) <= 12
    assert len({tuple(c) for c in PAL.Palette("s", PAL.BUILTIN["Spectrum"]).lut(smooth=True)}) > 100


def test_palette_validation():
    with pytest.raises(ValueError):
        PAL.Palette("x", [(0.0, (0, 0, 0))]).validate()
    with pytest.raises(ValueError):
        PAL.Palette("x", [(0.0, (0, 0, 0)), (1.5, (1, 1, 1))]).validate()
    with pytest.raises(ValueError):
        PAL.Palette("x", [(0.0, (0, 0, 300)), (1.0, (1, 1, 1))]).validate()
    with pytest.raises(ValueError):
        PAL.ColorScale(vmin=5, vmax=5).validate()
    with pytest.raises(ValueError):
        PAL.ColorScale(gamma=0).validate()
    with pytest.raises(ValueError):
        PAL.ColorScale(mode="nope").validate()


def test_levels_round_trip_and_map_levels_range_and_gamma():
    rng = np.random.default_rng(0)
    v = rng.normal(-10, 4, (60, 80))
    valid = np.ones(v.shape, bool)
    valid[:5] = False
    lev, lo, hi, p1, p99 = PAL.levels_from_db(v, valid)
    assert lev.dtype == np.uint16 and (lev[:5] == 0).all() and (lev[5:] >= 1).all() and lo < p1 < p99 < hi
    # mapping the full stored range gives 1..255 and keeps no-data at 0
    out = PAL.map_levels(lev, lo, hi, lo, hi)
    assert out.dtype == np.uint8 and (out[:5] == 0).all() and out[5:].min() >= 1 and out[5:].max() <= 255
    # a narrower range saturates the ends
    nar = PAL.map_levels(lev, lo, hi, p1, p99)
    assert (nar[5:] == 1).mean() > 0.0005 and (nar[5:] == 255).mean() > 0.0005
    # a dB value at the middle of the range maps to the middle of the palette
    mid = PAL.map_levels(np.array([[1 + int(round(0.5 * 65534))]], np.uint16), 0.0, 10.0, 0.0, 10.0)[0, 0]
    assert 126 <= mid <= 129
    # gamma > 1 brightens, < 1 darkens, neither touches no-data
    base = PAL.map_levels(lev, lo, hi, p1, p99, 1.0)
    assert PAL.map_levels(lev, lo, hi, p1, p99, 2.0)[5:].mean() > base[5:].mean() > PAL.map_levels(lev, lo, hi, p1, p99, 0.5)[5:].mean()
    assert (PAL.map_levels(lev, lo, hi, p1, p99, 2.0)[:5] == 0).all()
    # all-invalid image is harmless
    z = PAL.levels_from_db(v, np.zeros(v.shape, bool))
    assert not z[0].any()


def test_line_carries_levels_and_default_render_is_unchanged(line):
    assert line.level is not None and line.level.shape == line.img.shape and line.db_lo < line.db_p1 < line.db_p99 < line.db_hi
    assert ((np.asarray(line.level) == 0) == (np.asarray(line.img) == 0)).all()
    w, h = 700, 500
    view = V.View()
    view.fit([line], w, h)
    base = V.render_overview([line], view, w, h, tracks=False, labels=False)
    grey = V.render_overview([line], view, w, h, tracks=False, labels=False, scale=PAL.ColorScale())
    a, b = np.asarray(base).astype(int), np.asarray(grey).astype(int)
    assert np.abs(a - b).max() <= 1  # grey + auto per line is the same picture as before


def test_palette_colours_the_map_and_manual_range_changes_it(line):
    w, h = 700, 500
    view = V.View()
    view.fit([line], w, h)
    kw = dict(tracks=False, labels=False)
    grey = np.asarray(V.render_overview([line], view, w, h, **kw)).astype(int)
    sc = PAL.ColorScale(palette="Ember")
    col = np.asarray(V.render_overview([line], view, w, h, scale=sc, **kw)).astype(int)
    data = (np.abs(grey - np.array([28, 30, 34])).sum(axis=2) > 6)
    assert data.sum() > 1000
    # coloured: channels differ on the data, and the background stays the background
    assert (np.abs(col[..., 0] - col[..., 2])[data]).mean() > 20
    assert (col[0, 0] == grey[0, 0]).all()
    # inverting reverses the brightness order
    inv = np.asarray(V.render_overview([line], view, w, h, scale=PAL.ColorScale(palette="Grey", invert=True), **kw)).astype(int)
    # (map furniture such as the scale bar is not recoloured, so compare most pixels, not all)
    assert (np.abs(inv[..., 0] + grey[..., 0] - 255)[data] <= 2).mean() > 0.9
    # a narrow manual range saturates more pixels than the automatic one
    lo, hi = line.db_p1, line.db_p99
    mid = 0.5 * (lo + hi)
    narrow = PAL.ColorScale(mode="manual", vmin=mid - 0.5, vmax=mid + 0.5)
    n = np.asarray(V.render_overview([line], view, w, h, scale=narrow, **kw))[..., 0][data]
    assert ((n < 40) | (n > 215)).mean() > ((grey[..., 0][data] < 40) | (grey[..., 0][data] > 215)).mean()


def test_common_scale_gives_same_colour_to_same_level_on_two_lines(line):
    import copy

    a = line
    b = copy.copy(line)
    b.db_lo, b.db_hi, b.db_p1, b.db_p99 = line.db_lo + 6, line.db_hi + 6, line.db_p1 + 6, line.db_p99 + 6  # 6 dB louder line
    mk = lambda ln, mode: PAL.map_levels(np.asarray(ln.level), ln.db_lo, ln.db_hi,
                                         *((min(a.db_p1, b.db_p1), max(a.db_p99, b.db_p99)) if mode == "all" else (ln.db_p1, ln.db_p99)))
    each_a, each_b = mk(a, "line"), mk(b, "line")
    assert np.array_equal(each_a, each_b)  # per-line scaling hides the 6 dB difference
    com_a, com_b = mk(a, "all"), mk(b, "all")
    assert com_b[np.asarray(line.level) > 0].mean() > com_a[np.asarray(line.level) > 0].mean() + 10  # common scale keeps it


def test_palette_store_saves_custom_palettes_and_the_last_scale(tmp_path):
    st = PAL.PaletteStore(str(tmp_path))
    assert st.names()[0] == "Grey" and "Haxby" not in st.names()
    pal = PAL.Palette("Mine", [(0.0, (0, 0, 0)), (0.5, (255, 0, 0)), (1.0, (255, 255, 255))])
    st.save_palette(pal)
    assert "Mine" in PAL.PaletteStore(str(tmp_path)).names()
    assert tuple(PAL.PaletteStore(str(tmp_path)).get("Mine").lut()[128]) == (255, 0, 0) or PAL.PaletteStore(str(tmp_path)).get("Mine").lut()[128][0] > 240
    with pytest.raises(ValueError):
        st.save_palette(PAL.Palette("Grey", pal.stops))
    with pytest.raises(ValueError):
        st.delete_palette("Grey")
    sc = PAL.ColorScale(palette="Mine", invert=True, mode="manual", vmin=-30, vmax=-5, gamma=1.4)
    st.save_scale(sc)
    back = PAL.PaletteStore(str(tmp_path)).load_scale()
    assert back.to_dict() == sc.to_dict()
    st.delete_palette("Mine")
    assert PAL.PaletteStore(str(tmp_path)).load_scale().palette == "Grey"  # a scale that names a deleted palette falls back
    # damaged files are ignored
    (tmp_path / "palettes.json").write_text("{not json")
    (tmp_path / "colorscale.json").write_text("[]")
    s2 = PAL.PaletteStore(str(tmp_path))
    assert s2.custom == {} and s2.load_scale().palette == "Grey"
    assert s2.get("does not exist").name == "Grey"


def test_scale_model_modes_and_range_buttons(line, tmp_path):
    st = PAL.PaletteStore(str(tmp_path))
    m = PAL.ScaleModel(PAL.ColorScale(), st, [line])
    assert m.counts is not None and m.shown_range() == (line.db_p1, line.db_p99)
    m.set_mode("manual")  # starts from what is shown
    assert m.scale.vmin == pytest.approx(line.db_p1) and m.scale.vmax == pytest.approx(line.db_p99)
    m.set_range(-40, -10)
    assert m.shown_range() == (-40, -10)
    m.full_range()
    assert m.shown_range() == (pytest.approx(line.db_lo), pytest.approx(line.db_hi))
    m.fit_to_data()
    assert m.shown_range() == (pytest.approx(line.db_p1), pytest.approx(line.db_p99))
    with pytest.raises(ValueError):
        m.set_range(3, 3)
    with pytest.raises(ValueError):
        m.set_palette("nope")
    with pytest.raises(ValueError):
        m.set_gamma(50)
    m.set_palette("Ocean")
    m.set_gamma(1.5)
    im = m.preview()
    assert im.size == (360, 220) and len(set(im.getdata())) > 20
    # no lines: still works
    e = PAL.ScaleModel(PAL.ColorScale(), st, [])
    assert e.counts is None and e.preview().size == (360, 220)


def test_palette_editor_model(tmp_path):
    st = PAL.PaletteStore(str(tmp_path))
    ed = PAL.PaletteEditorModel(st, "Ocean")
    assert ed.name == "Ocean copy" and len(ed.stops) == 6
    ed.set_color(0, (255, 0, 0))
    i = ed.add_stop(0.05, (0, 255, 0))
    assert ed.stops[i][0] == 0.05 and [s[0] for s in ed.stops] == sorted(s[0] for s in ed.stops)
    j = ed.set_pos(i, 0.95)
    assert ed.stops[j][1] == (0, 255, 0) and j == len(ed.stops) - 2 or ed.stops[j][0] == 0.95
    ed.remove_stop(0)
    assert ed.strip().size == (320, 28)
    pal = ed.save()
    assert pal.name == "Ocean copy" and "Ocean copy" in PAL.PaletteStore(str(tmp_path)).names()
    small = PAL.PaletteEditorModel(st, "Grey")
    small.remove_stop(0) if False else None
    with pytest.raises(ValueError):
        small.remove_stop(0)  # two left: cannot go lower
    small.name = "Grey"
    with pytest.raises(ValueError):
        small.save()  # a built-in name is refused
    small.name = "  "
    with pytest.raises(ValueError):
        small.save()
    # editing a custom palette keeps its name
    again = PAL.PaletteEditorModel(st, "Ocean copy")
    assert again.name == "Ocean copy"


def test_waterfall_palette_colours_only_the_data_area(jsf_path):
    wd = V.load_waterfall(str(jsf_path), V.Settings()) if hasattr(V, "load_waterfall") else None
    if wd is None:
        pytest.skip("no waterfall loader")
    v = V.WaterfallView.default(wd, 600, 400, 1.0)
    grey = V.render_waterfall(wd, v, 600, 400)
    lut = PAL.Palette("e", PAL.BUILTIN["Ember"]).lut()
    col = V.render_waterfall(wd, v, 600, 400, lut=lut)
    assert grey.mode == "L" and col.mode == "RGB" and col.size == grey.size
    arr = np.asarray(col).astype(int)
    assert (np.abs(arr[V.MARGIN_TOP:, V.MARGIN_LEFT:, 0] - arr[V.MARGIN_TOP:, V.MARGIN_LEFT:, 2])).mean() > 10
    assert (arr[:V.MARGIN_TOP, :, 0] == arr[:V.MARGIN_TOP, :, 2]).all()  # the ruler stays grey


def test_controller_passes_scale_and_lut_and_gui_changes_palette(line, tmp_path, jsf_path):
    mc = ED.MapController()
    sc = PAL.ColorScale(palette="Ember")
    lut = PAL.builtin_lut(sc)
    mc.set_color_scale(sc, lut)
    kw = mc.overview_kwargs(700, 500)
    assert kw["scale"] is sc and kw["lut"] is lut
    mc.view.fit([line], 700, 500)
    im = np.asarray(mc.render([line], None, 700, 500, tracks=False, labels=False)).astype(int)
    assert np.abs(im[..., 0] - im[..., 2]).max() > 60
    with mock.patch.dict(sys.modules, _stub_app()):
        app = test_gui.gui.App(mock.MagicMock())
        assert app.mc.scale is not None and app.palette_var.get() == "Grey"
        app.apply_color_scale(PAL.ColorScale(palette="Ocean", gamma=1.3))
        assert app.mc.scale.palette == "Ocean" and app.palette_var.get() == "Ocean"
        assert app.palettes.load_scale().gamma == pytest.approx(1.3)  # remembered
        app.palette_var.set("Ember")
        app._palette_picked()
        assert app.mc.scale.palette == "Ember" and app.mc.scale.gamma == pytest.approx(1.3)
        assert tuple(app.mc.lut[255]) == tuple(PAL.BUILTIN["Ember"][-1][1])


def test_scale_dialog_logic_with_stub_widgets(line):
    from sidescan import palette_dialogs as PD

    with mock.patch.dict(sys.modules, _stub_app()):
        app = test_gui.gui.App(mock.MagicMock())
        before = app.mc.scale.to_dict()
        dlg = PD.ScaleDialog(app, [line])
        dlg.palette.set("Ember")
        dlg.invert.set(True)
        dlg.changed()  # live: the map follows while the window is open
        assert app.mc.scale.palette == "Ember" and app.mc.scale.invert is True
        dlg.to_data()
        assert app.mc.scale.mode == "manual" and app.mc.scale.vmin == pytest.approx(line.db_p1, abs=0.06)
        dlg.vmin.set("-5")
        dlg.vmax.set("-9")  # wrong order: refused, map keeps the last good scale, message shown
        dlg.changed()
        assert dlg.msg.get() and app.mc.scale.vmin == pytest.approx(line.db_p1, abs=0.06)
        dlg.vmin.set("abc")
        dlg.changed()
        assert dlg.msg.get()
        dlg.cancel()  # Cancel puts back what was there
        assert app.mc.scale.to_dict() == before
        dlg2 = PD.ScaleDialog(app, [line])
        dlg2.palette.set("Ocean")
        dlg2.gamma.set(1.7)
        dlg2.gamma_moved()
        dlg2.ok()
        assert app.mc.scale.palette == "Ocean" and app.palettes.load_scale().gamma == pytest.approx(1.7)
        dlg3 = PD.ScaleDialog(app, [])  # no processed lines: still opens
        dlg3.reset()
        assert app.mc.scale.palette == "Grey" and app.mc.scale.gamma == 1.0
        dlg3.cancel()


def test_palette_editor_dialog_saves_a_custom_palette_and_reports_it(tmp_path):
    from sidescan import palette_dialogs as PD

    with mock.patch.dict(sys.modules, _stub_app()):
        app = test_gui.gui.App(mock.MagicMock())
        app.palettes = PAL.PaletteStore(str(tmp_path))
        got = []
        dlg = PD.PaletteEditorDialog(app, mock.MagicMock(), "Grey", on_saved=got.append)
        assert dlg.name.get() == "Grey copy"
        dlg.name.set("Night")
        dlg.model.set_color(1, (200, 30, 30))
        dlg.save()
        assert got == ["Night"] and "Night" in app.palettes.names()
        assert tuple(app.palettes.get("Night").stops[-1][1]) == (200, 30, 30)
        dlg2 = PD.PaletteEditorDialog(app, mock.MagicMock(), "Grey", on_saved=got.append)
        dlg2.name.set("Grey")
        dlg2.save()  # built-in name refused, window stays with a message
        assert dlg2.msg.get() and got == ["Night"]


def test_auto_range_follows_the_bulk_not_the_tail():
    rng = np.random.default_rng(3)
    v = np.concatenate([rng.normal(-10, 3, 90000), rng.normal(-45, 6, 6000), rng.normal(5, 2, 1000)])  # sand, long shadow tail, bright rocks
    lo, hi = PAL.bulk_range(v)
    p1, p99 = np.percentile(v, (1, 99))
    assert lo > p1 and hi < p99 + 2.0                                         # the shadow tail no longer stretches the low end
    shown = np.clip((v - lo) / (hi - lo), 0, 1)
    assert 0.4 < np.median(shown) < 0.6                                       # the bulk sits mid grey, not squeezed against white
    assert np.subtract(*np.percentile(shown, (75, 25))) > 0.2                 # and fills at least a fifth of the grey scale (about 0.07 with 1-99 %)
    assert PAL.bulk_range(np.full(100, 3.0)) is not None                      # flat data: no crash


def test_linear_amplitude_mapping_matches_the_mosaic_picture_and_round_trips():
    from sidescan.mosaic import Mosaic

    rng = np.random.default_rng(7)
    db = rng.normal(-10, 4, (50, 60))
    valid = np.ones(db.shape, bool)
    valid[:4] = False
    lev, lo, hi, p1, p99 = PAL.levels_from_db(db, valid)
    a, b = -14.0, 0.0
    dbmap = PAL.map_levels(lev, lo, hi, a, b)
    lin = PAL.map_levels(lev, lo, hi, a, b, 1.0, True)
    assert lin.dtype == np.uint8 and (lin[:4] == 0).all() and lin[4:].min() >= 1
    assert not np.array_equal(dbmap, lin)                                       # a different curve
    order = np.argsort(db[4:].ravel())
    assert np.all(np.diff(lin[4:].ravel()[order].astype(int)) >= 0)             # but still monotone in the level
    # amplitude steps: the level at the middle amplitude is mid grey, the middle dB value is darker
    mid_amp_db = 20 * np.log10((10 ** (a / 20) + 10 ** (b / 20)) / 2)
    li, _, _, _, _ = PAL.levels_from_db(np.array([[mid_amp_db]]), np.ones((1, 1), bool))
    one = np.array([[1 + int(round((mid_amp_db - lo) / (hi - lo) * 65534))]], np.uint16)
    assert abs(int(PAL.map_levels(one, lo, hi, a, b, 1.0, True)[0, 0]) - 128) <= 2
    assert int(PAL.map_levels(one, lo, hi, a, b, 1.0, False)[0, 0]) > 128 + 20  # the same level is brighter in dB steps
    # the same on the mosaic picture (export)
    mos = Mosaic(data=(10 ** (db / 20)).astype(np.float32), pixel_m=1.0, west=0.0, north_edge=50.0, zone=11, north=True)
    pic = mos.to_image(vrange=(a, b), linear=True)
    ref = mos.to_image(vrange=(a, b), linear=False)
    assert not np.array_equal(pic, ref)
    sc = PAL.ColorScale(linear=True, gamma=1.2)
    assert PAL.ColorScale.from_dict(sc.to_dict()).linear is True and PAL.ColorScale().linear is False


def test_cli_linear_flag_reaches_the_export_style():
    from sidescan import cli
    from tests.test_export import _args

    st = cli._style_from_args(_args(["--linear", "--range", "-14", "0"]))
    assert st.scale.linear is True and st.vrange == (-14.0, 0.0)
    assert cli._style_from_args(_args([])).scale.linear is False
