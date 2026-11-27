"""GeoTIFFs written tile by tile: the pixels, tags and colour table of the dense export, without a dense array."""
import os

import numpy as np
import pytest
import tifffile

import sidescan as ss
from sidescan import exporter as EX
from sidescan import mosaic as mz
from sidescan import palettes as PAL


@pytest.fixture(scope="module")
def prepared(jsf_path):
    pings = list(ss.read_pings(jsf_path))
    port, stbd = ss.build_waterfalls(pings, stream="sub20")
    alt = ss.estimate_altitude(port, stbd)
    port, stbd = (ss.slant_to_ground(w, alt) for w in (port, stbd))
    return port, stbd, mz.build_track(port, window_s=20.0, heading_source="header")


def _random_tiled(H, W, tile, density, seed=3):
    rng = np.random.default_rng(seed)
    tiles = {}
    for ti in range(-(-H // tile)):
        for tj in range(-(-W // tile)):
            if rng.random() > density:
                continue
            h, w = min(tile, H - ti * tile), min(tile, W - tj * tile)
            a = (rng.lognormal(0, 0.8, (h, w)) * 100).astype(np.float32)
            a[rng.random((h, w)) < 0.15] = np.nan
            a[rng.random((h, w)) < 0.01] = 0.0  # -inf dB: not a valid cell
            tiles[(ti, tj)] = a
    return mz.TiledMosaic(tiles, (H, W), tile, 0.25, 500000.0, 4000000.0, 48, True)


def _pages_equal(a, b):
    with tifffile.TiffFile(a) as fa, tifffile.TiffFile(b) as fb:
        pa, pb = fa.pages[0], fb.pages[0]
        x, y = pa.asarray(), pb.asarray()
        keys = (33550, 33922, 34735, 42113, 262, 338)
        ta = {k: pa.tags[k].value for k in keys if k in pa.tags}
        tb = {k: pb.tags[k].value for k in keys if k in pb.tags}
        cm = (320 in pa.tags) == (320 in pb.tags) and (320 not in pa.tags or np.array_equal(pa.tags[320].value, pb.tags[320].value))
        return x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y, equal_nan=True) and ta == tb and cm, pb.is_tiled


def test_window_reads_cells_across_tiles_and_outside_the_mosaic():
    tm = _random_tiled(300, 410, 128, 0.8)
    dense = tm.to_mosaic().data
    for box in [(0, 300, 0, 410), (100, 200, 120, 260), (250, 400, 380, 500), (-20, 40, -30, 50)]:
        r0, r1, c0, c1 = box
        w = tm.window(*box)
        assert w.shape == (r1 - r0, c1 - c0)
        ref = np.full(w.shape, np.nan, np.float32)
        a, b, c, d = max(r0, 0), min(r1, 300), max(c0, 0), min(c1, 410)
        if b > a and d > c:
            ref[a - r0 : b - r0, c - c0 : d - c0] = dense[a:b, c:d]
        assert np.array_equal(w, ref, equal_nan=True)


@pytest.mark.parametrize("hw,tile", [((700, 900), 256), ((2100, 2100), 512)])  # the second has over 3 million valid cells: sampled
def test_percentiles_are_those_of_the_dense_mosaic(hw, tile):
    tm = _random_tiled(*hw, tile, 0.9)
    dense = tm.to_mosaic()
    assert tm.percentiles((1, 99)) == dense.percentiles((1, 99))
    assert tm.percentiles((0.05, 99.95)) == dense.percentiles((0.05, 99.95))
    assert tm.percentiles((1, 99), db=False) == dense.percentiles((1, 99), db=False)


@pytest.mark.parametrize("depth", ["8", "16", "24", "32", "float"])
@pytest.mark.parametrize("variant", ["grey", "transparent-palette", "crop"])
def test_tiled_file_equals_the_dense_file(tmp_path, depth, variant):
    tm = _random_tiled(777, 1025, 256, 0.6)
    dense = tm.to_mosaic()
    store = PAL.PaletteStore()
    pal = "Grey" if variant != "transparent-palette" else store.names()[-1]
    sc = PAL.ColorScale(palette=pal, smooth=True, invert=variant == "crop", gamma=1.2, linear=False)
    st = EX.ExportStyle(scale=sc, clip=(1, 99), background=(10, 20, 30) if pal != "Grey" else (0, 0, 0),
                        transparent=variant == "transparent-palette" and depth != "24", depth=depth,
                        crop=(500100.0, 3999830.0, 500230.0, 3999950.0) if variant == "crop" else None, lut=store.lut(sc)).validate()
    a, b = str(tmp_path / "dense.tif"), str(tmp_path / "tiled.tif")
    EX.write_mosaic(a, dense, st)
    EX.write_mosaic(b, tm, st)  # a TiledMosaic is dispatched to the tile-by-tile writer
    same, tiled = _pages_equal(a, b)
    assert same and tiled


def test_tiled_file_with_a_crop_outside_the_mosaic_is_refused(tmp_path):
    tm = _random_tiled(300, 300, 128, 1.0)
    st = EX.ExportStyle(crop=(0.0, 0.0, 10.0, 10.0))
    with pytest.raises(EX.ExportError, match="overlap"):
        EX.write_mosaic(str(tmp_path / "x.tif"), tm, st)


def test_png_of_a_tiled_mosaic_is_the_dense_png(tmp_path):
    tm = _random_tiled(300, 400, 128, 0.8)
    st = EX.ExportStyle(crop=(500010.0, 3999950.0, 500070.0, 3999990.0))
    a, b = str(tmp_path / "a.png"), str(tmp_path / "b.png")
    EX.write_png(a, tm.to_mosaic(), st)
    EX.write_png(b, tm, st)
    from PIL import Image

    assert np.array_equal(np.asarray(Image.open(a)), np.asarray(Image.open(b)))


def test_pruned_accumulation_equals_the_full_one(prepared):
    port, stbd, track = prepared
    sides = mz._prepare_sides(port, stbd, track, 0.5, 60.0, 1.5)
    xs, ys = mz._ping_ends(track, sides)
    west, north, H, W = mz._grid(xs, ys, 0.5, True)
    for (r0, r1, c0, c1) in [(0, H, 0, W), (H // 3, H // 3 + 40, W // 4, W // 4 + 50), (0, 30, W - 30, W), (H - 25, H, 0, 25)]:
        args = (sides, track, 0.5, 1.5, west + c0 * 0.5, north - r0 * 0.5, r1 - r0, c1 - c0)
        a, ca = mz._accumulate(*args, None, 32)
        b, cb = mz._accumulate(*args, None, 32, prune=True)
        assert np.array_equal(ca, cb) and np.array_equal(a, b)


def test_a_mosaic_is_written_tile_by_tile_from_the_command_line(tmp_path, jsf_path):
    from sidescan import cli

    out = {}
    for mode in ("no", "yes"):
        pref = str(tmp_path / mode)
        rc = cli.main(["mosaic", str(jsf_path), "--stream", "LF", "--pixel", "0.5", "--max-range", "60", "--tiled", mode, "-o", pref, "--png",
                       "--float"])
        assert rc == 0
        out[mode] = pref
    same, tiled = _pages_equal(out["no"] + ".tif", out["yes"] + ".tif")  # the 8-bit picture: the same levels
    assert same and tiled
    a, b = tifffile.imread(out["no"] + ".float.tif"), tifffile.imread(out["yes"] + ".float.tif")  # the data: summed in another order
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a, b, rtol=1e-5, equal_nan=True)
    with tifffile.TiffFile(out["yes"] + ".float.tif") as f:
        assert f.pages[0].is_tiled and f.pages[0].tags[42113].value == "nan"
    assert os.path.getsize(out["yes"] + ".png") > 0



def test_threads_do_not_change_the_file_or_the_range(tmp_path):
    mos = _random_tiled(900, 1300, 128, 0.7)
    style = EX.ExportStyle()
    try:
        mz.set_workers(1)
        p_one = mos.percentiles()
        mz.set_workers(4)
        p_four = mos.percentiles()
    finally:
        mz.set_workers(1)
    assert p_one == p_four
    a, b = str(tmp_path / "one.tif"), str(tmp_path / "four.tif")
    EX.write_mosaic_tiled(a, mos, style, workers=1)
    EX.write_mosaic_tiled(b, mos, style, workers=4)
    assert open(a, "rb").read() == open(b, "rb").read()  # the same bytes
