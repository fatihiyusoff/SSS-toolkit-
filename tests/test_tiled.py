"""The tiled quick-look: the same picture as the dense mosaic, kept only where there is data."""
import dataclasses

import numpy as np
import pytest

import sidescan as ss
from sidescan import mosaic as mz
from sidescan import viewer as V


@pytest.fixture(scope="module")
def prepared(jsf_path):
    pings = list(ss.read_pings(jsf_path))
    port, stbd = ss.build_waterfalls(pings, stream="sub20")
    alt = ss.estimate_altitude(port, stbd)
    port, stbd = (ss.slant_to_ground(w, alt) for w in (port, stbd))
    return port, stbd, mz.build_track(port, window_s=20.0, heading_source="header")


def test_tiled_equals_dense(prepared):
    port, stbd, track = prepared
    dense = mz.build_mosaic(port, stbd, track, pixel_m=0.5, max_range_m=60.0)
    for tile in (64, 40):  # several tiles in both directions, so the halos between them are used
        tm = mz.build_mosaic_tiled(port, stbd, track, pixel_m=0.5, max_range_m=60.0, tile=tile)
        assert tm.shape == dense.data.shape and (tm.west, tm.north_edge) == (dense.west, dense.north_edge)
        assert len(tm.tiles) > 2
        d = tm.to_mosaic().data
        assert np.array_equal(np.isnan(d), np.isnan(dense.data))
        assert np.allclose(d, dense.data, rtol=1e-5, atol=1e-7, equal_nan=True)
        assert tm.valid_cells() == int(np.isfinite(dense.data).sum())


def test_picture_does_not_depend_on_which_pings_are_processed_together(prepared):
    port, stbd, track = prepared
    sides = mz._prepare_sides(port, stbd, track, 0.5, 60.0, 1.5)
    xs, ys = mz._ping_ends(track, sides)
    west, north, H, W = mz._grid(xs, ys, 0.5, True)
    a, ca = mz._accumulate(sides, track, 0.5, 1.5, west, north, H, W, None, 32)
    b, cb = mz._accumulate(sides, track, 0.5, 1.5, west, north, H, W, None, 5)  # other chunking
    assert np.array_equal(ca, cb) and np.allclose(a, b, rtol=1e-5)


def test_tiled_levels_match_dense_levels(prepared):
    port, stbd, track = prepared
    dense = mz.build_mosaic(port, stbd, track, pixel_m=0.5, max_range_m=60.0)
    tm = mz.build_mosaic_tiled(port, stbd, track, pixel_m=0.5, max_range_m=60.0, tile=64)
    lv, lo, hi, p1, p99 = dense.to_levels()
    tl, tlo, thi, tp1, tp99 = tm.to_levels()
    assert np.allclose([lo, hi, p1, p99], [tlo, thi, tp1, tp99], atol=1e-3)
    assert np.array_equal(np.asarray(tl) > 0, lv > 0)
    assert np.abs(np.asarray(tl).astype(int) - lv.astype(int)).max() <= 2  # the same, to rounding


def test_tiledarray_reads_like_an_array():
    rng = np.random.default_rng(0)
    full = np.zeros((70, 90), np.uint8)
    full[:20, 30:60] = rng.integers(1, 255, (20, 30))
    full[50:70, 0:25] = rng.integers(1, 255, (20, 25))
    T = 32
    tiles = {}
    for i in range(3):
        for j in range(3):
            t = full[i * T:(i + 1) * T, j * T:(j + 1) * T]
            if t.any():
                tiles[(i, j)] = t.copy()
    ta = mz.TiledArray(full.shape, np.uint8, T, tiles)
    assert ta.shape == full.shape and ta.dtype == np.uint8 and len(tiles) < 9
    assert np.array_equal(np.asarray(ta), full)
    assert np.array_equal(ta[10:55, 20:70], full[10:55, 20:70])
    assert np.array_equal(ta[5, :], full[5, :]) and np.array_equal(ta[:, 40], full[:, 40])
    assert ta[12, 40] == full[12, 40] and ta[-1, -1] == full[-1, -1]
    assert ta[100:120, 0:5].shape == (0, 5)
    assert np.array_equal(ta.copy()[0:70, 0:90], full) and ta.count_nonzero() == np.count_nonzero(full)
    assert ta.map_tiles(lambda t: (t // 2).astype(np.uint8), np.uint8)[12, 40] == full[12, 40] // 2
    import pickle
    assert np.array_equal(np.asarray(pickle.loads(pickle.dumps(ta))), full)
    with pytest.raises(IndexError):
        ta[0:10:2, 0:5]


def test_quicklook_pixel_uses_the_swath_not_the_box():
    # a 3 km line at 45 degrees with a 200 m range: the box is 2.5e7 m2 but the swath only 1.2e6 m2
    s = np.linspace(0, 3000, 300)
    E, N = s * np.sin(np.pi / 4), s * np.cos(np.pi / 4)
    old = V.auto_pixel((np.ptp(E) + 400) * (np.ptp(N) + 400), None)
    new = V.quicklook_pixel(E, N, 200.0, None)
    assert old > 0.85 and 0.25 < new < 0.4 and new < old / 2
    assert V.quicklook_pixel(E, N, 200.0, 2.0) == 2.0  # a requested pixel is kept
    assert V.quicklook_pixel(E[:2] * 0, N[:2] * 0, 50.0, None) == 0.25  # short line: the floor
    assert 1.1e6 < V.swath_area(E, N, 200.0) < 1.4e6


def test_process_line_stores_tiles_and_keeps_the_picture(jsf_path):
    ln = V.process_line(str(jsf_path), V.Settings())
    assert isinstance(ln.img, mz.TiledArray) and isinstance(ln.level, mz.TiledArray)
    assert ln.img.shape == ln.level.shape and ln.img.dtype == np.uint8 and ln.level.dtype == np.uint16
    img, lev = np.asarray(ln.img), np.asarray(ln.level)
    assert ((img == 0) == (lev == 0)).all() and 1 <= int(img[img > 0].min())
    # the picture on the screen reads the tiles
    v = V.View()
    v.fit([ln], 300, 200)
    out = np.asarray(V.render_overview([ln], v, 300, 200, tracks=False, labels=False))
    dense = dataclasses.replace(ln, img=img, level=lev)
    out2 = np.asarray(V.render_overview([dense], v, 300, 200, tracks=False, labels=False))
    assert np.array_equal(out, out2)
    # the merge uses a dense copy
    from sidescan import merge as MG
    src = MG.source_from_line(ln)
    assert src.db.shape == ln.img.shape and np.isfinite(src.db).sum() == int((lev > 0).sum())


def test_zoomed_out_reduce_in_strips_equals_whole_crop():
    rng = np.random.default_rng(1)
    img = (rng.integers(0, 256, (203, 177)) * (rng.random((203, 177)) > 0.3)).astype(np.uint8)
    for k in (2, 3, 7):
        r0, r1, c0, c1 = 11, 190, 5, 160
        crop = img[r0:r1, c0:c1]
        valid = (crop > 0).astype(np.float32)
        a = crop.astype(np.float32) * valid
        ra, rv = V._block_reduce(a, k), V._block_reduce(valid, k)
        na, nv = V._reduce_strips(lambda x, y: img[x:y, c0:c1], r1 - r0, r0, k, strip_px=16)
        assert na.shape == ra.shape and np.allclose(ra, na, atol=1e-4) and np.allclose(rv, nv, atol=1e-6)


def test_histogram_reads_tiled_levels(jsf_path):
    from sidescan import palettes as PAL

    ln = V.process_line(str(jsf_path), V.Settings())
    h1 = PAL.histogram([(ln.level, ln.db_lo, ln.db_hi)])
    h2 = PAL.histogram([(np.asarray(ln.level), ln.db_lo, ln.db_hi)])
    assert np.array_equal(h1[0], h2[0]) and np.allclose(h1[1], h2[1])


def test_threads_give_the_same_tiles_in_the_same_order(prepared):
    port, stbd, track = prepared
    kw = dict(pixel_m=0.5, max_range_m=60.0, tile=40)
    one = mz.build_mosaic_tiled(port, stbd, track, workers=1, **kw)
    many = mz.build_mosaic_tiled(port, stbd, track, workers=4, **kw)
    assert len(one.tiles) > 4 and list(one.tiles) == list(many.tiles)
    for k, a in one.tiles.items():
        assert np.array_equal(a, many.tiles[k], equal_nan=True)


def test_set_workers():
    try:
        assert mz.set_workers(3) == 3
        assert 1 <= mz.set_workers("auto") <= 16
        with pytest.raises(ValueError):
            mz.set_workers(0)
    finally:
        mz.set_workers(1)
