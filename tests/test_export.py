"""Mosaic export: colours like the view, background / transparency, crop, bit depth, destination."""
import os
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import tifffile

from sidescan import exporter as EX
from sidescan import palettes as PAL
from sidescan.mosaic import Mosaic


@pytest.fixture()
def mos():
    d = np.full((60, 80), np.nan, np.float32)
    ramp = 10 ** (np.linspace(-40, 0, 60)[None, :] / 20.0)            # -40 dB .. 0 dB across the columns
    d[10:50, 10:70] = ramp * np.ones((40, 1))
    return Mosaic(d, 0.5, 1000.0, 2000.0, 50, True)


def _style(**kw):
    return EX.ExportStyle(**kw).validate()


def test_colours_parse_and_bad_requests_are_refused():
    assert EX.parse_colour("#1c1e22") == (28, 30, 34) and EX.parse_colour("255, 0,10") == (255, 0, 10) and EX.parse_colour("ffffff") == (255, 255, 255)
    for bad in ("#12", "300,0,0", "red", "1,2"):
        with pytest.raises(EX.ExportError):
            EX.parse_colour(bad)
    with pytest.raises(EX.ExportError, match="no alpha"):
        _style(depth="24", transparent=True)
    with pytest.raises(EX.ExportError):
        _style(depth="12")
    with pytest.raises(EX.ExportError):
        _style(crop=(10, 0, 5, 5))
    assert EX.colour_hex((28, 30, 34)) == "#1c1e22"


def test_8bit_grey_is_the_old_export_and_every_depth_has_its_shape(mos):
    st = EX.resolve_range(mos, _style())
    r = EX.render(mos, st)
    assert r.photometric == "minisblack" and r.nodata == "0"
    assert np.array_equal(r.array, mos.to_image(vrange=st.vrange))              # byte for byte what the old export wrote
    shapes = {"16": ((60, 80), np.uint16), "24": ((60, 80, 3), np.uint8), "32": ((60, 80, 4), np.uint8), "float": ((60, 80), np.float32)}
    for depth, (shape, dt) in shapes.items():
        a = EX.render(mos, EX.resolve_range(mos, _style(depth=depth))).array
        assert a.shape == shape and a.dtype == dt
    a16 = EX.render(mos, st.__class__(**{**st.__dict__, "depth": "16"})).array
    valid = np.isfinite(mos.data)
    assert (a16[~valid] == 0).all() and a16[valid].min() >= 1 and a16[valid].max() > 60000


def test_background_transparency_and_palette_index(mos):
    valid = np.isfinite(mos.data)
    bg = (32, 48, 64)
    rgb = EX.render(mos, EX.resolve_range(mos, _style(depth="24", background=bg))).array
    assert (rgb[~valid] == bg).all() and not (rgb[valid] == bg).all(axis=1).any()
    rgba = EX.render(mos, EX.resolve_range(mos, _style(depth="32", background=bg, transparent=True)))
    assert (rgba.array[~valid][:, :3] == bg).all() and (rgba.array[~valid][:, 3] == 0).all() and (rgba.array[valid][:, 3] == 255).all()
    assert rgba.extra == {"extrasamples": (2,)}
    solid = EX.render(mos, EX.resolve_range(mos, _style(depth="32", background=bg))).array
    assert (solid[..., 3] == 255).all()                                          # not transparent: the background is opaque
    pal = EX.render(mos, EX.resolve_range(mos, _style(depth="8", background=bg, scale=PAL.ColorScale(palette="Amber"))))
    assert pal.photometric == "palette" and pal.nodata is None and tuple(pal.colormap[:, 0] // 257) == bg          # index 0 = background
    assert (pal.array[~valid] == 0).all() and pal.array[valid].min() >= 1
    assert EX.render(mos, EX.resolve_range(mos, _style(depth="8", background=bg, transparent=True, scale=PAL.ColorScale(palette="Amber")))).nodata == "0"
    grey_bg = EX.render(mos, EX.resolve_range(mos, _style(depth="8", background=bg)))
    assert grey_bg.photometric == "palette"                                      # a grey picture on a coloured background needs a colour table


def test_tone_matches_what_the_map_shows(mos):
    """The export paints with the map's own rule: levels over the colour range, gamma, then the palette."""
    sc = PAL.ColorScale(palette="Ocean", mode="manual", vmin=-32.0, vmax=-6.0, gamma=1.4)
    lut = PAL.PaletteStore().lut(sc)
    levels, lo, hi, _p1, _p99 = mos.to_levels()
    shown = PAL.map_levels(levels, lo, hi, sc.vmin, sc.vmax, sc.gamma)           # 8-bit values on screen (0 = no data)
    on_screen = lut[shown]
    st = _style(depth="24", scale=sc, vrange=(sc.vmin, sc.vmax), background=(0, 0, 0), lut=lut)
    out = EX.render(mos, st).array
    valid = np.isfinite(mos.data)
    diff = np.abs(out[valid].astype(int) - on_screen[valid].astype(int)).max(axis=1)
    assert np.percentile(diff, 99) <= 6 and (diff > 20).mean() < 0.01             # same colours, apart from the 16-bit quantisation
    # and it is not the old grey 1-99 % picture
    old = np.repeat(mos.to_image()[..., None], 3, axis=2)
    assert np.abs(old[valid].astype(int) - on_screen[valid].astype(int)).mean() > 15


def test_crop_keeps_the_grid_and_the_tone(tmp_path, mos):
    c = mos.crop(1010.0, 1980.0, 1030.0, 1995.0)
    assert c.shape == (30, 40) and c.west == 1010.0 and c.north_edge == 1995.0
    assert np.array_equal(c.data, mos.data[10:40, 20:60], equal_nan=True)
    with pytest.raises(ValueError, match="does not overlap"):
        mos.crop(5000, 5000, 5100, 5100)
    full = EX.resolve_range(mos, _style(depth="24", scale=PAL.ColorScale(palette="Amber"), crop=(1010.0, 1980.0, 1030.0, 1995.0)))
    p = str(tmp_path / "c.tif")
    EX.write_mosaic(p, mos, full)
    t = tifffile.TiffFile(p).pages[0]
    assert t.shape == (30, 40, 3)
    tags = {k: v.value for k, v in t.tags.items()}
    assert tags[33922][3:5] == (1010.0, 1995.0) and tags[33550][:2] == (0.5, 0.5)          # georeferenced to the cropped corner
    whole = EX.render(mos, full).array[10:40, 20:60]
    assert np.array_equal(t.asarray(), whole)                                      # same colours as the same area of the whole picture
    # the colour range comes from the whole mosaic when the style is resolved first, not from the cropped part
    p2 = str(tmp_path / "c2.tif")
    EX.write_mosaic(p2, mos, _style(depth="24", crop=(1010.0, 1980.0, 1030.0, 1995.0)))   # unresolved: percentiles of the crop
    assert not np.array_equal(tifffile.imread(p2), tifffile.imread(p))


def test_written_files_carry_the_right_tags(tmp_path, mos):
    p = tmp_path
    for depth, kw in (("8", {}), ("16", {}), ("24", {}), ("32", {"transparent": True}), ("float", {})):
        f = str(p / f"{depth}.tif")
        EX.write_mosaic(f, mos, _style(depth=depth, **kw))
        t = tifffile.TiffFile(f).pages[0]
        assert 34735 in t.tags and 33550 in t.tags                                   # still a GeoTIFF
        nodata = t.tags[42113].value if 42113 in t.tags else None
        assert nodata == {"8": "0", "16": "0", "24": None, "32": None, "float": "nan"}[depth]
    assert tifffile.TiffFile(str(p / "32.tif")).pages[0].extrasamples == (2,)
    EX.write_png(str(p / "a.png"), mos, _style(depth="32", transparent=True))
    from PIL import Image

    im = Image.open(p / "a.png")
    assert im.mode == "RGBA" and im.getpixel((0, 0))[3] == 0


def _args(argv):
    import argparse

    from sidescan import cli

    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=float, nargs=2, default=(1.0, 99.0))
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--float", action="store_true")
    ap.add_argument("--png", action="store_true")
    cli._add_style_args(ap, tone=True)
    return ap.parse_args(argv)


def test_cli_helper_files(tmp_path, mos):
    from sidescan import cli

    outs = cli._write_mosaic_files(_args(["--depth", "32", "--palette", "Amber", "--transparent", "--range", "-35", "-5", "--png",
                                          "--crop", "1010", "1980", "1030", "1995", "--background", "#102030"]), mos, str(tmp_path / "x"))
    assert [os.path.basename(o) for o in outs] == ["x.tif", "x.png"]
    t = tifffile.imread(outs[0])
    assert t.shape == (30, 40, 4) and t.dtype == np.uint8
    legacy = cli._write_mosaic_files(_args(["--palette", "Ocean"]), mos, str(tmp_path / "y"))
    assert [os.path.basename(o) for o in legacy] == ["y.tif", "y.rgba.tif"]            # without --depth: the earlier pair of files
    assert tifffile.imread(legacy[0]).ndim == 2 and tifffile.imread(legacy[1]).shape[2] == 4
    for bad in (["--depth", "24", "--transparent"], ["--background", "pink"], ["--depth", "8", "--palette", "Nope"], ["--crop", "9e5", "9e5", "9.1e5", "9.1e5"]):
        with pytest.raises(SystemExit):
            cli._write_mosaic_files(_args(bad), mos, str(tmp_path / "z"))


def test_cli_mosaic_on_a_real_file_with_options(tmp_path, jsf_path):
    import shutil

    from sidescan import cli

    a = str(tmp_path / "A.jsf")
    shutil.copy(jsf_path, a)
    out = tmp_path / "dest" / "pick"
    rc = cli.main(["mosaic", a, "-o", str(out), "--pixel", "0.5", "--stream", "sub21", "--nav-edit", "none", "--depth", "24", "--palette", "Sepia",
                   "--range", "-40", "-10", "--gamma", "1.2", "--background", "#203040", "--png"])
    assert rc == 0
    t = tifffile.imread(str(out) + ".tif")
    assert t.ndim == 3 and t.shape[2] == 3 and (t == np.array([0x20, 0x30, 0x40])).all(axis=2).any()   # the no-data corners are the background
    assert os.path.exists(str(out) + ".png")


# ---- GUI side (stub toolkit) -------------------------------------------------------------------------
def _app(tmp_path, jsf_path):
    import shutil

    import test_gui

    p = str(tmp_path / "A.jsf")
    shutil.copy(jsf_path, p)
    mods = test_gui._stub_app()
    ctx = mock.patch.dict(sys.modules, mods)
    ctx.start()
    app = test_gui.gui.App(mock.MagicMock())
    app.canvas = mock.MagicMock()
    app.canvas.winfo_width.return_value = 900
    app.canvas.winfo_height.return_value = 600
    return app, p, ctx


def test_output_form_arguments_follow_the_map_view(tmp_path, jsf_path):
    from sidescan import exportgui as EG

    app, p, ctx = _app(tmp_path, jsf_path)
    try:
        sc = PAL.ColorScale(palette="Amber", mode="manual", vmin=-31.0, vmax=-7.0, gamma=1.3, invert=True, smooth=False)
        app.mc.set_color_scale(sc, app.palettes.lut(sc))
        app.palettes.set_background("#102030")
        form = EG.OutputForm(app.export_ui, str(tmp_path / "out"), "line.mosaic")
        argv = form.argv([])
        assert argv[:4] == ["--depth", "24", "--background", "#102030"]
        assert argv[argv.index("--palette") + 1] == "Amber" and argv[argv.index("--gamma") + 1] == "1.3"
        assert argv[argv.index("--range") + 1:argv.index("--range") + 3] == ["-31.0", "-7.0"] and "--banded" in argv and "--invert" in argv
        form.depth.set(EX.DEPTH_LABELS["32"])
        form.transparent.set(True)
        argv = form.argv([])
        assert argv[:2] == ["--depth", "32"] and "--transparent" in argv
        form.depth.set(EX.DEPTH_LABELS["24"])
        with pytest.raises(ValueError, match="24-bit"):
            form.argv([])
        form.sync()
        assert form.transparent.get() is False                                    # the box switches itself off for 24-bit
        form.colours.set("own")
        form.clip_lo.set("0.5")
        form.clip_hi.set("99.5")
        form.palette.set("Grey")
        a2 = form.argv([])
        assert a2[a2.index("--clip") + 1:a2.index("--clip") + 3] == ["0.5", "99.5"] and "--range" not in a2
        form.clip_hi.set("0.1")
        with pytest.raises(ValueError, match="percentile"):
            form.argv([])
        form.clip_hi.set("99.5")
        form.background.set("blue-ish")
        with pytest.raises(ValueError, match="not a colour"):
            form.argv([])
        form.background.set("#000000")
        form.crop_on.set(True)
        for v, x in zip(form.box, ("100", "200", "300", "400")):
            v.set(x)
        app.zone_ref = 50
        a3 = form.argv([])
        assert a3[a3.index("--crop") + 1:a3.index("--crop") + 5] == ["100.0", "200.0", "300.0", "400.0"] and a3[a3.index("--zone") + 1] == "50"
        form.box[2].set("50")
        with pytest.raises(ValueError, match="East above West"):
            form.argv([])
        # destination
        assert form.prefix() == str(tmp_path / "out" / "line.mosaic") and os.path.isdir(tmp_path / "out")
        form.name.set("my map.tif")
        assert form.prefix().endswith("my map")
        form.name.set("a/b")
        with pytest.raises(ValueError, match="cannot contain"):
            form.prefix()
        form.name.set("")
        with pytest.raises(ValueError, match="file name"):
            form.prefix()
        form.set_background("#ffffff")
        assert form.background.get() == "#ffffff"
    finally:
        ctx.stop()


def test_draw_the_area_on_the_map_and_the_single_dialog(tmp_path, jsf_path):
    from sidescan import viewer as V

    app, p, ctx = _app(tmp_path, jsf_path)
    try:
        import test_gui

        app.import_paths([p])
        app.process_paths([p])
        assert test_gui._wait(app, lambda: p in app.results)
        app.selected = p
        ui = app.export_ui
        ran = []
        app._run_export = lambda argv, png, kind: ran.append((argv, png, kind))
        app.export_selected()                                                       # builds the dialog
        buttons = [c for c in app.ttk.Button.call_args_list if c.kwargs.get("text") == "Export"]
        assert buttons
        # press Export: pixel size default, view colours, destination = sidescan_output next to the file
        buttons[-1].kwargs["command"]()
        argv, png, kind = ran[-1]
        prefix = argv[argv.index("-o") + 1]
        assert argv[0] == "mosaic" and os.path.dirname(prefix) == str(tmp_path / "sidescan_output") and os.path.basename(prefix).endswith(".mosaic")
        assert png == prefix + ".png"
        assert "--depth" in argv and "--range" in argv and png.endswith(".png")
        # drawing a rectangle on the map
        form = SimpleNamespace(set_box=lambda b: setattr(form, "got", b), got=None)
        ui.begin_pick(form)
        assert ui.picking
        ui.press(100, 80)
        ui.drag(300, 200)
        ui.release(300, 200)
        w, h = app._size()
        e0, n0 = app.view.world(100, 80, w, h)
        e1, n1 = app.view.world(300, 200, w, h)
        assert not ui.picking and form.got == (min(e0, e1), min(n0, n1), max(e0, e1), max(n0, n1))
        ui.begin_pick(form)
        ui.press(10, 10)
        ui.release(11, 11)                                                          # a click is not an area
        assert form.got != (0, 0, 0, 0) and not ui.picking
        ui.begin_pick(form)
        assert ui.cancel() and not ui.picking and not ui.cancel()
        vb = ui.view_box()
        assert vb[0] < vb[2] and vb[1] < vb[3]
        ui.box = vb
        ui.place()                                                                  # the rectangle is drawn on the canvas
        assert any(c.args and c.args[0] == "exportbox" for c in app.canvas.delete.call_args_list)
    finally:
        ctx.stop()


def test_native_pixel_and_hint():
    from types import SimpleNamespace as NS

    from sidescan import exportgui as EG

    ln = NS(track_E=np.linspace(0, 267.0, 50), track_N=np.zeros(50), n_pings=1001)
    assert EG.native_pixel(ln) == pytest.approx(0.27)                      # 267 m over 1000 gaps = 0.267 m, rounded up
    assert EG.native_pixel(NS(track_E=np.zeros(3), track_N=np.zeros(3), n_pings=10)) is None
    assert EG.native_pixel(NS()) is None
    assert EG.pixel_hint(0.27, 0.27) == "" and EG.pixel_hint(0.25, 0.27) == "" and EG.pixel_hint(0.1, None) == ""
    h = EG.pixel_hint(0.1, 0.27)
    assert "0.27 m apart" in h and "7 x larger" in h
