"""The tile-by-tile merge gives the same picture as the dense merge."""
from types import SimpleNamespace

import numpy as np
import pytest

from sidescan import merge as M
from sidescan import mosaic as MO
from sidescan import tiledmerge as TM
from tests.test_merge import _scene


def _mosaics(gain_b=3.0, hole=False):
    scene = _scene(160, 320)
    a_db = scene[60:160, 0:300].copy()
    b_db = scene[30:130, 150:320].copy() + gain_b
    if hole:  # a gap of no data across a tile border
        a_db[20:30, 40:90] = np.nan
    lin = lambda d: np.power(10.0, d / 20.0).astype(np.float32)
    A = MO.Mosaic(data=lin(a_db), pixel_m=1.0, west=0.0, north_edge=100.0, zone=10, north=True)
    B = MO.Mosaic(data=lin(b_db), pixel_m=1.0, west=150.0, north_edge=130.0, zone=10, north=True)
    tA = SimpleNamespace(E=np.linspace(0, 300, 60), N=np.full(60, 50.0))
    tB = SimpleNamespace(E=np.linspace(150, 320, 60), N=np.full(60, 80.0))
    return (A, tA), (B, tB)


def _both(st, tile=32, gain_b=3.0, hole=False):
    (A, tA), (B, tB) = _mosaics(gain_b, hole)
    dense, drep = M.merge_sources([M.source_from_mosaic("A", A, tA), M.source_from_mosaic("B", B, tB)], st)
    srcs = [TM.TiledSource("A", TM.tiled_from_dense(A, tile), tA.E, tA.N), TM.TiledSource("B", TM.tiled_from_dense(B, tile), tB.E, tB.N)]
    tiled, trep = TM.merge_tiled(srcs, st, tile=tile, workers=1)
    return dense, drep, tiled, trep, srcs


@pytest.mark.parametrize("st", [M.MergeSettings(), M.MergeSettings(sharpness=1.0, nadir_m=0, edge_m=0), M.MergeSettings(gain_match=False, edge_m=6.0)])
def test_tiled_merge_equals_dense(st):
    dense, drep, tiled, trep, _ = _both(st)
    assert tiled.shape == dense.data.shape
    assert (tiled.west, tiled.north_edge) == (dense.west, dense.north_edge)
    t = tiled.to_mosaic().data
    assert np.array_equal(np.isfinite(t), np.isfinite(dense.data))
    f = np.isfinite(t)
    assert np.allclose(t[f], dense.data[f], rtol=1e-6, atol=0)
    assert trep["offsets_db"] == pytest.approx(drep["offsets_db"], abs=1e-9)
    assert trep["covered_pct"] == pytest.approx(drep["covered_pct"])
    assert trep["overlap_pct"] == pytest.approx(drep["overlap_pct"])


def test_weights_equal_dense_weights_with_a_hole():
    st = M.MergeSettings()
    (A, tA), _ = _mosaics(hole=True)
    ds = M.source_from_mosaic("A", A, tA)
    dense_w = M.line_weights(ds, st)
    ts = TM.TiledSource("A", TM.tiled_from_dense(A, 32), tA.E, tA.N)
    tw = TM.tiled_weights(ts, st)
    got = np.zeros_like(dense_w)
    for (ti, tj), w in tw.items():
        got[ti * 32 : ti * 32 + w.shape[0], tj * 32 : tj * 32 + w.shape[1]] = w
    assert np.array_equal(got, dense_w)


def test_tiled_merge_same_for_any_number_of_workers():
    st = M.MergeSettings()
    (A, tA), (B, tB) = _mosaics()
    out = []
    for nw in (1, 3):
        srcs = [TM.TiledSource("A", TM.tiled_from_dense(A, 32), tA.E, tA.N), TM.TiledSource("B", TM.tiled_from_dense(B, 32), tB.E, tB.N)]
        m, _ = TM.merge_tiled(srcs, st, tile=32, workers=nw)
        out.append(m.to_mosaic().data)
    assert np.array_equal(out[0], out[1], equal_nan=True)


def test_gain_matching_small_bands_same_median():
    (A, tA), (B, tB) = _mosaics()
    st = M.MergeSettings()
    sa, sb = M.source_from_mosaic("A", A, tA), M.source_from_mosaic("B", B, tB)
    sa.weight, sb.weight = M.line_weights(sa, st), M.line_weights(sb, st)
    d_off, d_pairs = M.match_gains([sa, sb], st, min_px=10)
    ta = TM.TiledSource("A", TM.tiled_from_dense(A, 32), tA.E, tA.N)
    tb = TM.TiledSource("B", TM.tiled_from_dense(B, 32), tB.E, tB.N)
    ta.weight, tb.weight = TM.tiled_weights(ta, st), TM.tiled_weights(tb, st)
    tb.c0, tb.r0 = 150, 0  # B starts 150 px east of A's west edge and 30 rows above it
    ta.r0 = 30
    t_off, t_pairs = TM.match_gains_tiled([ta, tb], st, min_px=10, band=7)
    assert t_pairs[0][3] == d_pairs[0][3]
    assert t_pairs[0][2] == pytest.approx(d_pairs[0][2], abs=1e-9)
    assert t_off == pytest.approx(d_off, abs=1e-9)


def test_one_line_alone_and_empty_tiles_are_left_out():
    (A, tA), _ = _mosaics()
    ts = TM.TiledSource("A", TM.tiled_from_dense(A, 32), tA.E, tA.N)
    m, rep = TM.merge_tiled([ts], M.MergeSettings(), tile=32, workers=1)
    assert rep["offsets_db"] == [0.0]
    assert m.valid_cells() > 0


def test_rejects_different_pixel_size_or_unaligned_grid():
    (A, tA), (B, tB) = _mosaics()
    ta = TM.TiledSource("A", TM.tiled_from_dense(A, 32), tA.E, tA.N)
    B.pixel_m = 2.0
    tb = TM.TiledSource("B", TM.tiled_from_dense(B, 32), tB.E, tB.N)
    with pytest.raises(ValueError):
        TM.merge_tiled([ta, tb], M.MergeSettings())


def test_gain_matching_subsampled_overlap_matches_dense():
    """More than 400 000 overlap pixels: the dense merge takes every k-th difference; bands must pick the same ones."""
    scene = _scene(1000, 1400, seed=3)
    lin = lambda d: np.power(10.0, d / 20.0).astype(np.float32)
    A = MO.Mosaic(data=lin(scene[100:1000, 0:1000]), pixel_m=1.0, west=0.0, north_edge=900.0, zone=10, north=True)
    B = MO.Mosaic(data=lin(scene[0:900, 300:1400] + 2.0), pixel_m=1.0, west=300.0, north_edge=1000.0, zone=10, north=True)
    tA = SimpleNamespace(E=np.linspace(0, 1000, 80), N=np.full(80, 450.0))
    tB = SimpleNamespace(E=np.linspace(300, 1400, 80), N=np.full(80, 550.0))
    st = M.MergeSettings()
    sa, sb = M.source_from_mosaic("A", A, tA), M.source_from_mosaic("B", B, tB)
    sa.weight, sb.weight = M.line_weights(sa, st), M.line_weights(sb, st)
    d_off, d_pairs = M.match_gains([sa, sb], st)
    assert d_pairs[0][3] > 400_000
    ta = TM.TiledSource("A", TM.tiled_from_dense(A, 256), tA.E, tA.N)
    tb = TM.TiledSource("B", TM.tiled_from_dense(B, 256), tB.E, tB.N)
    ta.weight, tb.weight = TM.tiled_weights(ta, st), TM.tiled_weights(tb, st)
    ta.r0, ta.c0, tb.r0, tb.c0 = 100, 0, 0, 300
    t_off, t_pairs = TM.match_gains_tiled([ta, tb], st, band=97)
    assert t_pairs[0][3] == d_pairs[0][3]
    assert t_pairs[0][2] == pytest.approx(d_pairs[0][2], abs=1e-9)
    assert t_off == pytest.approx(d_off, abs=1e-9)
