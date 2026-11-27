import numpy as np
import pytest
import tifffile

import sidescan as ss
import synth
from sidescan import mosaic as mz
from sidescan.cli import main


# ------------------------------------------------------------------ projection
def test_utm_central_meridian_values():
    # on the central meridian E = 500000 and N = k0 * meridian arc (arc to 45 deg = 4984944.378 m)
    E, N, zone, north = mz.latlon_to_utm(45.0, -123.0)  # zone 10 central meridian
    assert (zone, north) == (10, True)
    assert E == pytest.approx(500000.0, abs=1e-6)
    assert N == pytest.approx(0.9996 * 4984944.378, abs=0.05)
    E0, N0, *_ = mz.latlon_to_utm(0.0, 3.0)
    assert (E0, N0) == (pytest.approx(500000.0), pytest.approx(0.0, abs=1e-6))
    _, Ns, z, nh = mz.latlon_to_utm(-10.0, 3.0)
    assert not nh and Ns < 10_000_000 and z == 31


def test_utm_zones_and_scale():
    assert mz.utm_zone(-120.41) == 10 and mz.utm_zone(101.65) == 47 and mz.utm_zone(179.9) == 60
    # 0.001 deg of longitude at 45 N is ~78.7 m on the ground (times k0 ~ 1)
    e1, _, *_ = mz.latlon_to_utm(45.0, -122.999)
    e0, _, *_ = mz.latlon_to_utm(45.0, -123.0)
    assert (e1 - e0) == pytest.approx(78.7, abs=0.2)


# ------------------------------------------------------------------ track
def test_smooth_positions_keeps_linear_track_and_rejects_jumps():
    rng = np.random.default_rng(0)
    t = np.arange(0, 300, 0.3)
    E = 1.5 * t * 0.6
    N = 1.5 * t * 0.8
    fixE = np.round(E + rng.normal(0, 2.0, t.size))  # noisy fixes
    fixN = N + rng.normal(0, 2.0, t.size)
    fixE[100] += 60  # a jump
    # repeat each fix for ~3 pings, like a 1 Hz fix with 0.3 s pings
    Er, Nr = np.repeat(fixE[::3], 3)[: t.size], np.repeat(fixN[::3], 3)[: t.size]
    Es, Ns = mz.smooth_positions(t, Er, Nr, 20.0)
    err = np.hypot(Es - E, Ns - N)
    assert np.median(err) < 1.0
    assert err[:30].max() < 3.0 and err[-30:].max() < 3.0  # ends are not dragged by the filter
    assert np.abs(Es[100] - E[100]) < 2.0  # the jump did not leak in


# ------------------------------------------------------------------ mosaic geometry
@pytest.fixture(scope="module")
def prepared(jsf_path):
    pings = list(ss.read_pings(jsf_path))
    port, stbd = ss.build_waterfalls(pings, stream="sub20")
    alt = ss.estimate_altitude(port, stbd)
    return tuple(ss.slant_to_ground(w, alt) for w in (port, stbd))


def test_object_lands_at_its_true_position(prepared):
    port, stbd = prepared
    track = mz.build_track(port, window_s=20.0, heading_source="header")
    mos = mz.build_mosaic(port, stbd, track, pixel_m=0.25, max_range_m=60.0)
    # expected: sonar position at the object's pings (index ~121.5) + 30 m along heading + 90 deg
    ks = np.arange(synth.OBJ_PING, synth.OBJ_PING + 4)
    st = [synth.ping_state(k) for k in ks]
    lat = np.mean([s[1] for s in st]); lon = synth.LON0
    heading = np.mean([s[3] for s in st])
    E0, N0, *_ = mz.latlon_to_utm(lat, lon, track.zone)
    ex = E0 + synth.OBJ_GROUND * np.sin(np.radians(heading + 90))
    ny = N0 + synth.OBJ_GROUND * np.cos(np.radians(heading + 90))
    # find the bright blob: brightest smoothed pixel in a window around the expected spot
    r = int((mos.north_edge - ny) / mos.pixel_m); c = int((ex - mos.west) / mos.pixel_m)
    win = 40
    sub = np.nan_to_num(mos.data[r - win : r + win, c - win : c + win])
    from scipy.ndimage import uniform_filter
    sm = uniform_filter(sub, 5)
    # the object is ~5 m long (4 pings), so use the centroid of the bright blob rather than one pixel
    blob = sm >= 0.5 * sm.max()
    rr, cc = (float(v.mean()) for v in np.nonzero(blob))
    pe = mos.west + (c - win + cc + 0.5) * mos.pixel_m
    pn = mos.north_edge - (r - win + rr + 0.5) * mos.pixel_m
    assert np.hypot(pe - ex, pn - ny) < 1.0, (pe - ex, pn - ny)


def test_mosaic_is_gap_free_and_north_up(prepared):
    port, stbd = prepared
    track = mz.build_track(port, heading_source="header")
    mos = mz.build_mosaic(port, stbd, track, pixel_m=0.25, max_range_m=60.0)
    assert mos.data.dtype == np.float32 and mos.epsg == 32647  # Malaysia, zone 47N
    # inside the swath footprint there should be (almost) no holes: check the central strip
    mid = mos.data[mos.shape[0] // 3 : 2 * mos.shape[0] // 3]
    row_cov = np.isfinite(mid).mean(axis=0)
    assert np.isfinite(mid).mean() > 0.4  # swath is a strip, so only part of the box is covered
    inside = row_cov > 0.9
    assert inside.sum() > 100  # well-covered columns exist, i.e. rows are filled between pings


def test_layback_shifts_track_back_along_heading(prepared):
    port, _ = prepared
    a = mz.build_track(port, heading_source="header")
    b = mz.build_track(port, heading_source="header", layback_m=15.0)
    d = np.hypot(a.E - b.E, a.N - b.N)
    assert d == pytest.approx(15.0, abs=1e-6)
    # shifted opposite to the heading
    h = np.radians(a.heading_deg)
    assert np.allclose(a.E - b.E, 15 * np.sin(h)) and np.allclose(a.N - b.N, 15 * np.cos(h))


def test_mosaic_rejects_slant_range_and_huge_output(prepared, jsf_path):
    port, stbd = prepared
    pings = list(ss.read_pings(jsf_path))
    sp, ss_ = ss.build_waterfalls(pings, stream="sub20")
    track = mz.build_track(port, heading_source="header")
    with pytest.raises(ValueError):
        mz.build_mosaic(sp, ss_, track)
    with pytest.raises(ValueError):
        mz.build_mosaic(port, stbd, track, pixel_m=0.001)


# ------------------------------------------------------------------ GeoTIFF + CLI
def test_geotiff_tags_roundtrip(prepared, tmp_path):
    port, stbd = prepared
    track = mz.build_track(port, heading_source="header")
    mos = mz.build_mosaic(port, stbd, track, pixel_m=0.5, max_range_m=60.0)
    for kind, dtype in (("byte", np.uint8), ("float", np.float32)):
        p = tmp_path / f"m_{kind}.tif"
        mz.write_geotiff(str(p), mos, kind=kind)
        with tifffile.TiffFile(p) as tf:
            pg = tf.pages[0]
            assert pg.shape == mos.shape and pg.dtype == dtype
            assert pg.tags[33550].value == (0.5, 0.5, 0.0)
            assert pg.tags[33922].value == (0.0, 0.0, 0.0, mos.west, mos.north_edge, 0.0)
            gk = pg.tags[34735].value
            assert gk[:4] == (1, 1, 0, 4) and 32647 in gk and 1024 in gk
            assert pg.tags[42113].value in ("0", "nan")
            arr = pg.asarray()
        if kind == "byte":
            assert arr.min() == 0 and arr.max() > 200
            assert ((arr == 0) == ~np.isfinite(mos.data)).all()
        else:
            np.testing.assert_array_equal(arr, mos.data)


def test_cli_mosaic(jsf_path, tmp_path, capsys):
    out = tmp_path / "line"
    assert main(["mosaic", str(jsf_path), "-o", str(out), "--stream", "sub20", "--pixel", "0.5",
                 "--max-range", "60", "--float", "--png", "--heading", "header"]) == 0
    text = capsys.readouterr().out
    assert "EPSG:32647" in text and "covered" in text
    for suffix in (".tif", ".float.tif", ".png"):
        assert (tmp_path / f"line{suffix}").stat().st_size > 1000
