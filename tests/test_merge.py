import numpy as np
import pytest
import tifffile

from sidescan import merge as M
from sidescan import mosaic as MO
from sidescan import palettes as PAL
from sidescan import cli


def _scene(h, w, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1.5, (h, w))
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(base, 3) * 3.0 - 5.0  # smooth seabed texture in dB


def _two_lines(gain_b=3.0):
    scene = _scene(160, 320)  # scene row 0 = N 160 (pixel 1 m, UTM 0,0 based)
    a_db = scene[60:160, 0:300].copy()  # north_edge 100, west 0 (rows 60..159 -> N 100..0)
    b_db = scene[30:130, 150:320].copy() + gain_b  # north_edge 130, west 150
    E_a, N_a = np.linspace(0, 300, 60), np.full(60, 50.0)
    E_b, N_b = np.linspace(150, 320, 60), np.full(60, 80.0)
    A = M.Source("A", a_db.astype(np.float32), 0.0, 100.0, 1.0, 10, True, E_a, N_a)
    B = M.Source("B", b_db.astype(np.float32), 150.0, 130.0, 1.0, 10, True, E_b, N_b)
    return A, B, scene


def test_weights_prefer_near_range_and_fade_nadir_and_edges():
    A, B, _ = _two_lines()
    st = M.MergeSettings(nadir_m=6.0, edge_m=3.0)
    w = M.line_weights(A, st).astype(float) / 255.0
    r = np.abs(np.arange(100)[:, None] + 0.5 - 50.0) * np.ones((1, 300))  # distance to the track row (N 50 -> row 50)
    mid = w[:, 100:200]
    near, nadir, far = mid[50 + 12], mid[50], mid[2]
    assert nadir.mean() < 0.2 * near.mean()  # nadir fades
    assert near.mean() > far.mean() > 0  # nearer data count more than far data
    assert w[:, :2].max() < w[:, 100:200].max()  # swath ends are soft
    assert (M.line_weights(A, st) > 0).sum() == np.isfinite(A.db).sum()


def test_gain_match_recovers_a_known_offset_and_removes_the_seam():
    A, B, scene = _two_lines(gain_b=3.0)
    st = M.MergeSettings(gain_match=True, nadir_m=0, edge_m=0, sharpness=1.0)
    mos, rep = M.merge_sources([A, B], st)
    off = dict(zip(rep["lines"], rep["offsets_db"]))
    assert off["A"] - off["B"] == pytest.approx(-3.0, abs=0.15) or off["B"] - off["A"] == pytest.approx(-3.0, abs=0.15)
    assert abs(off["A"] + off["B"]) < 0.5  # mean about zero
    # across the overlap the merged picture follows the scene plus a constant: no step between the two lines
    db = 20 * np.log10(mos.data)
    rows = np.arange(int(round(mos.north_edge - 90.0)), int(round(mos.north_edge - 40.0)))  # merged rows N 90..40
    scene_rows = (160 - (mos.north_edge - rows - 0.5)).astype(int)  # scene row 0 is N 160
    ov = db[rows][:, 170:280]
    assert np.isfinite(ov).all()
    assert (ov - scene[scene_rows][:, 170:280]).std() < 0.25  # constant offset: no seam, no leftover gain difference


def test_no_gain_match_leaves_offsets_zero_and_sharp_seam_picks_one_line():
    A, B, _ = _two_lines(gain_b=3.0)
    st = M.MergeSettings(gain_match=False, nadir_m=0, edge_m=0, sharpness=8.0)
    mos, rep = M.merge_sources([A, B], st)
    assert rep["offsets_db"] == [0.0, 0.0] and rep["pairs"] == []
    db = 20 * np.log10(mos.data)
    assert rep["overlap_pct"] > 5
    # with a sharp seam the louder line B shows up in full wherever it is clearly the nearer one, A elsewhere
    row_b = int(round(mos.north_edge - 85.0))  # N 85: 5 m from B's track (N 80), 35 m from A's (N 50)
    row_a = int(round(mos.north_edge - 40.0))  # N 40: only A covers it... use a column both cover
    scene_b = np.nanmedian(B.db[int(130 - 85), 20:140])
    assert np.nanmedian(db[row_b, 170:290]) == pytest.approx(scene_b, abs=0.8)


def test_merge_checks_pixel_size_zone_and_grid_alignment():
    A, B, _ = _two_lines()
    B.pixel_m = 0.5
    with pytest.raises(ValueError):
        M.merge_sources([A, B])
    A, B, _ = _two_lines()
    B.zone = 11
    with pytest.raises(ValueError):
        M.merge_sources([A, B])
    A, B, _ = _two_lines()
    B.west += 0.4
    with pytest.raises(ValueError):
        M.merge_sources([A, B])
    with pytest.raises(ValueError):
        M.merge_sources([])
    with pytest.raises(ValueError):
        M.MergeSettings(sharpness=0.1).validate()


def test_single_line_merge_is_the_line_itself():
    A, _, _ = _two_lines()
    mos, rep = M.merge_sources([A], M.MergeSettings())
    got = 20 * np.log10(mos.data)
    assert np.isfinite(got).sum() == np.isfinite(A.db).sum()
    assert np.nanmax(np.abs(got - A.db)) < 1e-3  # a single line is not changed (weights cancel)


def test_tone_controls_of_to_image():
    d = np.random.default_rng(1).lognormal(0, 0.5, (40, 50)).astype(np.float32)
    d[:5] = np.nan
    mos = MO.Mosaic(d, 0.5, 0.0, 20.0, 10, True)
    a = mos.to_image(clip=(1, 99))
    wide = mos.to_image(clip=(0.0, 100.0))
    assert (a[:5] == 0).all() and a.max() == 255 and wide.max() <= 255 and (wide[5:] > 0).all()
    fixed = mos.to_image(vrange=(-40, 40))
    assert fixed[5:].min() >= 1 and fixed[5:].max() < 255  # a fixed range does not stretch to the data
    assert mos.to_image(vrange=(-40, 40), gamma=2.0)[5:].mean() > fixed[5:].mean() > mos.to_image(vrange=(-40, 40), gamma=0.5)[5:].mean()
    inv = mos.to_image(vrange=(-40, 40), invert=True)
    assert np.abs((inv[5:].astype(int) + fixed[5:].astype(int)) - 256).max() <= 2


def test_rgba_geotiff_has_alpha_and_georeference(tmp_path):
    d = np.random.default_rng(2).lognormal(0, 0.4, (30, 40)).astype(np.float32)
    d[:4] = np.nan
    mos = MO.Mosaic(d, 0.5, 700000.0, 3650000.0, 10, True)
    lut = PAL.builtin_lut(PAL.ColorScale(palette="Ember"))
    f = str(tmp_path / "m.rgba.tif")
    MO.write_geotiff(f, mos, kind="rgba", lut=lut)
    a = tifffile.imread(f)
    assert a.shape == (30, 40, 4) and (a[:4, :, 3] == 0).all() and (a[4:, :, 3] == 255).all()
    assert np.abs(a[4:, :, 0].astype(int) - a[4:, :, 2]).max() > 50  # coloured, not grey
    with tifffile.TiffFile(f) as t:
        assert t.pages[0].tags[33922].value[3:5] == (700000.0, 3650000.0)
    with pytest.raises(ValueError):
        MO.write_geotiff(str(tmp_path / "x.tif"), mos, kind="rgba")


def test_cli_merge_two_copies_gives_one_mosaic_and_outputs(tmp_path, jsf_path):
    import shutil

    a, b = str(tmp_path / "A.jsf"), str(tmp_path / "B.jsf")
    shutil.copy(jsf_path, a)
    shutil.copy(jsf_path, b)
    pre = str(tmp_path / "out" / "m")
    rc = cli.main(["merge", a, b, "-o", pre, "--pixel", "0.5", "--png", "--palette", "Ocean", "--float", "--stream", "sub21",
                   "--nav-edit", "none", "--clip", "0.5", "99.5", "--gamma", "1.2"])
    assert rc == 0
    g = tifffile.imread(pre + ".tif")
    assert g.dtype == np.uint8 and (g > 0).mean() > 0.01
    c = tifffile.imread(pre + ".rgba.tif")
    assert c.shape[:2] == g.shape and c.shape[2] == 4 and ((c[..., 3] > 0) == (g > 0)).all()
    f = tifffile.imread(pre + ".float.tif")
    assert f.dtype == np.float32 and np.isfinite(f).sum() == (g > 0).sum()
    # the same file twice: identical data on identical positions, so nothing to match and nothing changes
    single_pre = str(tmp_path / "s")
    assert cli.main(["merge", a, "-o", single_pre, "--pixel", "0.5", "--stream", "sub21", "--nav-edit", "none", "--clip", "0.5", "99.5", "--gamma", "1.2"]) == 0
    s = tifffile.imread(single_pre + ".tif")
    assert s.shape == g.shape and np.abs(s.astype(int) - g.astype(int)).max() <= 1
    # bad palette name and bad option are refused
    with pytest.raises(SystemExit):
        cli.main(["merge", a, "-o", pre, "--palette", "Nope", "--pixel", "0.5", "--stream", "sub21", "--nav-edit", "none"])
    with pytest.raises(SystemExit):
        cli.main(["merge", a, "-o", pre, "--sharpness", "0", "--pixel", "0.5"])


def test_merge_argv_from_gui_settings():
    from sidescan import gui
    from sidescan import viewer as V

    st = V.Settings()
    argv, png = gui.merge_argv(["a.jsf", "b.jsf"], "/o/m", "sub21", st,
                               dict(pixel="0.5", gain_match=False, sharpness=4.0, nadir="12", clip_lo="0.05", clip_hi="99.5",
                                    gamma="1.1", palette="Ember", float=True), zone=10)
    assert argv[:3] == ["merge", "a.jsf", "b.jsf"] and png == "/o/m.png"
    j = " ".join(argv)
    for frag in ("-o /o/m", "--pixel 0.5", "--stream sub21", "--zone 10", "--no-gain-match", "--sharpness 4.0", "--nadir-fade 12.0",
                 "--clip 0.05 99.5", "--gamma 1.1", "--palette Ember", "--float", "--gain-method", "--nav-method"):
        assert frag in j, frag
    plain, _ = gui.merge_argv(["a.jsf"], "/o/m", "", st, dict(pixel="0.5"))
    assert "--palette" not in plain and "--stream" not in plain and "--no-gain-match" not in plain
    with pytest.raises(ValueError):
        gui.merge_argv(["a.jsf"], "/o/m", "", st, dict(pixel="abc"))
    # the argument list is accepted by the real parser
    ap = cli.build_parser() if hasattr(cli, "build_parser") else None
    if ap is not None:
        ap.parse_args(argv)


def test_merge_dialog_builds_and_runs_the_merge_command_through_the_export_path(jsf_path, tmp_path):
    import shutil
    import sys
    from unittest import mock

    import test_gui

    p = str(tmp_path / "A.jsf")
    shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, test_gui._stub_app()):
        app = test_gui.gui.App(mock.MagicMock())
        app.paths, app.kind[p], app.checked[p] = [p], "file", True
        app.merge_dialog()  # builds the window without error
        ran = []
        app._run_export = lambda argv, png, kind: ran.append((argv, png, kind))
        # press "Merge": find the command bound to the button named Merge in the stub widget calls
        buttons = [c for c in app.ttk.Button.call_args_list if c.kwargs.get("text") == "Merge"]
        assert buttons
        buttons[-1].kwargs["command"]()
        assert ran and ran[0][0][0] == "merge" and p in ran[0][0] and "-o" in ran[0][0]
        assert ran[0][0][ran[0][0].index("-o") + 1] == str(tmp_path / "sidescan_output" / "merged.mosaic")   # the dialog's default folder and name
        argv = ran[0][0]
        assert argv[argv.index("--depth") + 1] == "24" and "--background" in argv and "--palette" in argv and "--range" in argv   # the map's colours


def test_cli_merge_tiled_equals_dense(tmp_path, jsf_path):
    """``--tiled yes`` (every line built and merged tile by tile) gives the same picture as ``--tiled no``."""
    import shutil

    a, b = str(tmp_path / "A.jsf"), str(tmp_path / "B.jsf")
    shutil.copy(jsf_path, a)
    shutil.copy(jsf_path, b)
    common = ["--pixel", "0.5", "--stream", "sub21", "--nav-edit", "none", "--float"]
    assert cli.main(["merge", a, b, "-o", str(tmp_path / "d"), "--tiled", "no", *common]) == 0
    assert cli.main(["--workers", "2", "merge", a, b, "-o", str(tmp_path / "t"), "--tiled", "yes", *common]) == 0
    d, t = tifffile.imread(str(tmp_path / "d.tif")), tifffile.imread(str(tmp_path / "t.tif"))
    assert d.shape == t.shape and np.array_equal(d, t)
    df, tf = tifffile.imread(str(tmp_path / "d.float.tif")), tifffile.imread(str(tmp_path / "t.float.tif"))
    assert np.array_equal(np.isfinite(df), np.isfinite(tf))
    ok = np.isfinite(df)
    assert np.allclose(df[ok], tf[ok], rtol=1e-5)
    # auto picks tile by tile for several lines at 0.5 m: same file again
    assert cli.main(["merge", a, b, "-o", str(tmp_path / "x"), *common]) == 0
    assert np.array_equal(tifffile.imread(str(tmp_path / "x.tif")), t)
