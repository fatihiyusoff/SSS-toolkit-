"""The faster bottom pick, gain flattening and stripe removal give the numbers of the versions before them.

The old versions are kept verbatim in ``test_speed_ref_*.py``. Where the result is a float array the check is ``np.array_equal``
(bit for bit); the nav filter is in ``test_speed_nav.py``. Everything is run on one thread and on two, with small blocks, so the
block and thread code is exercised on a small scene."""
import numpy as np
import pytest

import test_speed_ref_bottom as RB
import test_speed_ref_gain as RG
import test_speed_ref_proc as RP
from synth import make_scene

from sidescan import bottom as B
from sidescan import gain as G
from sidescan import kernels as K
from sidescan import processing as P


@pytest.fixture(autouse=True)
def _workers():
    yield
    K.set_row_workers(None)


@pytest.fixture(params=[1, 2], ids=["1thread", "2threads"])
def threads(request):
    K.set_row_workers(request.param)
    return request.param


def same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def scene_wf(n=1200, ns=1500, seed=1, side="port"):
    """A slant-range waterfall of the synthetic scene (tests/synth.py), longer than its default by tiling the pings."""
    sc = make_scene(n_pings=240, n_samples=ns, seed=seed)
    reps = -(-n // 240)
    data = np.tile(sc[side + "_ref"], (reps, 1))[:n].copy()
    alt = np.tile(sc["alt"], reps)[:n]
    rng = np.random.default_rng(seed)
    data *= rng.uniform(0.8, 1.25, size=(n, 1)).astype(np.float32)  # ping-to-ping level jitter, so the stripes have something to do
    r = (np.arange(ns) + 1) * sc["step"]
    z = np.zeros(n)
    return P.Waterfall(data, r, "slant", side, "s", np.arange(n), np.arange(n, dtype=float), z, z, z, alt + 0.02 * rng.standard_normal(n)), alt


def ground_wf(n=1200, ns=1500, seed=1):
    w, alt = scene_wf(n, ns, seed)
    a = RP.detect_bottom(w, w.altitude)
    g = P.slant_to_ground(w, a)
    if n >= 600:
        g.data[100:140, 200:260] = np.nan  # a hole
        g.data[300] = np.nan  # a lost ping
        g.data[500, 10] = 0.0
    return g, a, w


# ---------------------------------------------------------------- kernels: blocks and threads
def test_blocks_cover_the_range_and_respect_the_minimum():
    for n, mn, w in [(10, 4, 1), (1000, 100, 3), (7, 100, 4), (0, 5, 2), (10_000, 1, 2)]:
        parts = K.blocks(n, mn, workers=w)
        assert parts[0][0] == 0 and parts[-1][1] == n or n == 0
        assert all(b > a for a, b in parts) or n == 0
        assert all(parts[i][1] == parts[i + 1][0] for i in range(len(parts) - 1))
        if len(parts) > 1:
            assert all(b - a >= mn - 1 for a, b in parts)


def test_run_blocks_keeps_the_order_runs_inside_serially_and_passes_errors_on():
    K.set_row_workers(3)
    assert K.run_blocks(lambda a, b: (a, b), [(0, 1), (1, 5), (5, 9)]) == [(0, 1), (1, 5), (5, 9)]

    def outer(a, b):  # a block that asks for blocks itself must not wait on the pool it runs in
        return sum(K.run_blocks(lambda x, y: y - x, [(a, a + 1), (a + 1, b)]))

    assert K.run_blocks(outer, [(0, 4), (4, 10), (10, 11)]) == [4, 6, 1]
    with pytest.raises(ZeroDivisionError):
        K.run_blocks(lambda a, b: 1 // (a - 1), [(0, 1), (1, 2)])


def test_row_workers_follow_the_switches(monkeypatch):
    K.set_row_workers(None)
    monkeypatch.setenv("SIDESCAN_THREADS", "1")
    assert K.row_workers() == 1
    monkeypatch.setenv("SIDESCAN_THREADS", "2")
    monkeypatch.setenv("SIDESCAN_ROW_THREADS", "5")
    assert K.row_workers() == 5
    K.set_row_workers(3)
    assert K.row_workers() == 3


@pytest.mark.parametrize("axis", [0, 1])
def test_uniform_filter_blocks_equal_scipy(threads, axis):
    from scipy.ndimage import uniform_filter1d

    x = np.random.default_rng(3).random((900, 130), dtype=np.float32)
    for size in (2, 15, 301, 5000):
        assert same(K.uniform_filter1d_blocks(x, size, axis, min_cells=1), uniform_filter1d(x, size=size, axis=axis, mode="nearest"))
    x64 = x.astype(np.float64)
    assert same(K.uniform_filter1d_blocks(x64, 9, axis, min_cells=1), uniform_filter1d(x64, size=9, axis=axis, mode="nearest"))


# ---------------------------------------------------------------- bottom pick
@pytest.mark.parametrize("prior_kind", ["header", "none", "gaps"])
@pytest.mark.parametrize("kw", [dict(), dict(min_step_db=6.3, onset_frac=0.37), dict(min_range_m=0.5, min_step_db=2.0, onset_frac=0.0),
                                dict(smooth_m=0.05, rise_m=0.3, onset_frac=1.0)])
def test_bottom_pass_is_the_same(threads, monkeypatch, prior_kind, kw):
    monkeypatch.setattr(P, "_PASS_BLOCK_ROWS", 97)  # many small blocks
    w, alt = scene_wf()
    w.data[400:420, 100:400] = np.nan
    w.data[600] = np.nan
    prior = {"header": w.altitude, "none": None, "gaps": np.where(np.arange(w.n_pings) % 7 == 0, np.nan, w.altitude)}[prior_kind]
    a = RP.detect_bottom(w, prior, **kw)
    b = P.detect_bottom(w, prior, **kw)
    assert same(a, b)
    geo = P._bottom_geometry(w.range_m, w.range_step, kw.get("smooth_m", 0.3), kw.get("rise_m", 1.0))
    pr = np.full(w.n_pings, np.nan) if prior is None else np.asarray(prior, float)
    pk = dict(min_range_m=kw.get("min_range_m", 4.0), min_step_db=kw.get("min_step_db", 6.0), onset_frac=kw.get("onset_frac", 0.10))
    for win in ((0.7, 1.3), (0.85, 1.15)):
        assert same(RP._bottom_pass(w.data, w.range_m, geo, pr, win, **pk), P._bottom_pass(w.data, w.range_m, geo, pr, win, **pk))


def test_bottom_pass_of_a_block_is_the_pass_of_the_whole_line(monkeypatch):
    w, _ = scene_wf(n=700)
    geo = P._bottom_geometry(w.range_m, w.range_step, 0.3, 1.0)
    kw = dict(min_range_m=4.0, min_step_db=6.0, onset_frac=0.1)
    whole = P._bottom_pass(w.data, w.range_m, geo, w.altitude, (0.7, 1.3), **kw)
    for a, b in [(0, 100), (100, 333), (333, 700)]:
        assert same(P._bottom_pass(w.data[a:b], w.range_m, geo, w.altitude[a:b], (0.7, 1.3), **kw), whole[a:b])


def test_estimate_altitude_is_the_same(threads):
    p, _ = scene_wf(seed=1)
    s, _ = scene_wf(seed=2, side="stbd")
    assert same(RP.estimate_altitude(p, s), P.estimate_altitude(p, s))
    assert same(RP.estimate_altitude(p, s, use_header=False), P.estimate_altitude(p, s, use_header=False))


@pytest.mark.parametrize("kw", [dict(), dict(duration=1), dict(duration=5, threshold_db=3.3, smooth_m=0.05),
                                dict(blanking_m=0.0, threshold_db=20, smooth_m=1.0), dict(blanking_m=40.0)])
def test_detect_threshold_is_the_same(threads, kw):
    w, _ = scene_wf(n=900)
    w.data[100:200, 300:400] = np.nan
    base = RP.detect_bottom(w, w.altitude)
    base[500:510] = np.nan
    base[700] = -1.0
    base[800] = base[801] + 1000.0  # a prior beyond the data
    assert same(RB.detect_threshold(w, base, **kw), B.detect_threshold(w, base, **kw))


def test_detect_with_every_algorithm_is_the_same(threads):
    p, _ = scene_wf(n=600)
    s, _ = scene_wf(n=600, seed=3, side="stbd")
    for alg in B.ALGORITHMS:
        ts = B.TrackSettings(algorithm=alg)
        got = B.detect(p, s, ts)
        # the old pick, with the old threshold detector, through the same smoothing
        if alg == "threshold":
            import unittest.mock as mock

            with mock.patch.object(B, "detect_threshold", RB.detect_threshold), mock.patch.object(P, "_bottom_pass", RP._bottom_pass):
                want = B.detect(p, s, ts)
        else:
            want = B.detect(p, s, ts)
        for side in B.SIDES:
            assert same(got[side], want[side]), (alg, side)


# ---------------------------------------------------------------- stripes and gain
@pytest.mark.parametrize("kw", [dict(), dict(window_pings=15, range_block_m=2.0, protect_blocks=1), dict(window_pings=300, protect_blocks=5)])
def test_destripe_is_the_same(threads, kw):
    g, a, w = ground_wf()
    assert same(RP.destripe(g, **kw).data, P.destripe(g, **kw).data)
    short = P.Waterfall(g.data[:4], g.range_m, "ground", "port", "s", *(x[:4] for x in (g.ping_number, g.time, g.lat, g.lon, g.heading, g.altitude)))
    assert same(RP.destripe(short, **kw).data, P.destripe(short, **kw).data)


def test_median_along_pings_equals_scipy_median_filter():
    from scipy.ndimage import median_filter

    x = np.random.default_rng(1).integers(0, 40, size=(500, 17)).astype(np.float32)  # many ties
    for w in (3, 11, 61, 499):
        assert same(P.median_along_pings(x, w), median_filter(x, size=(w, 1), mode="nearest"))
    x[3, 3] = np.nan  # with a NaN it hands over to scipy
    assert same(P.median_along_pings(x, 11), median_filter(x, size=(11, 1), mode="nearest"))


def test_gain_normalize_equalize_and_egn_are_the_same(threads):
    g, a, w = ground_wf()
    assert same(RP.gain_normalize(g).data, P.gain_normalize(g).data)
    assert same(RP.equalize_ping_gain(g, 31).data, P.equalize_ping_gain(g, 31).data)
    # the reduced profile (many bins per smoothing length) and the full-resolution one, plain / limited / robust
    fine = P.Waterfall(g.data, g.range_m, "ground", "port", "s", g.ping_number, g.time, g.lat, g.lon, g.heading, g.altitude)
    assert RG.EGN_BLOCKS_PER_SMOOTH == G.EGN_BLOCKS_PER_SMOOTH
    for wf in (g, fine):
        for kw in (dict(window_pings=301, range_smooth_m=2.0), dict(window_pings=0), dict(window_pings=200, local_limit_db=6.0),
                   dict(window_pings=200, robust=True), dict(window_pings=300, range_smooth_m=0.2, max_gain_db=12.0)):
            assert same(RG.egn(wf, **kw).data, G.egn(wf, **kw).data), kw
    assert same(RG.agc(g, 20.0).data, G.agc(g, 20.0).data)
    assert same(RG.agc(g, 5.0, strength=0.4, max_gain_db=10.0).data, G.agc(g, 5.0, strength=0.4, max_gain_db=10.0).data)


@pytest.mark.parametrize("kw", [dict(nadir_m=1.5), dict(nadir_m=1.5, nadir_fill=True), dict(nadir_pct=30.0, nadir_fill=True),
                                dict(nadir_pct=30.0), dict(nadir_m=500.0, nadir_fill=True), dict(nadir_m=0.01, nadir_fill=True)])
def test_apply_nadir_is_the_same(kw):
    g, a, w = ground_wf(n=700)
    g2 = P.Waterfall(g.data.copy(), g.range_m, "ground", "stbd", "s", g.ping_number, g.time, g.lat, g.lon, g.heading, g.altitude)
    g2.data[250:260] = np.nan
    g2.data[50:60, 3:12] = np.nan
    a = a.copy()
    a[50:60] = np.nan
    spec = G.ConditionSpec(**kw)
    for alt_s in (a * 1.1, a):  # (the same array for both sides is a different branch)
        r = RG.apply_nadir(g, g2, a, alt_s, spec)
        n = G.apply_nadir(g, g2, a, alt_s, spec)
        assert same(r[0].data, n[0].data) and same(r[1].data, n[1].data)


# ---------------------------------------------------------------- angle flattening
def test_interp_shared_equals_np_interp():
    rng = np.random.default_rng(2)
    xp = np.sort(rng.uniform(0.02, 20, 60))
    fp = rng.normal(size=(7, xp.size))
    x = np.concatenate([[0.001, xp[0], xp[-1], 50.0, xp[10], xp[11]], np.sort(rng.uniform(0.01, 25, 300)), xp[::3]])
    x = np.sort(x)
    got = G._interp_shared(x, xp, fp)
    for i in range(fp.shape[0]):
        assert same(got[i], np.interp(x, xp, fp[i]))


@pytest.mark.parametrize("kw", [dict(), dict(window_pings=100, strength=0.5), dict(window_pings=40, spacing=7, n_bins=64, ref_u=(2.0, 4.0))])
def test_angle_flatten_is_the_same_on_ground_range(threads, kw):
    g, a, w = ground_wf()
    e = G.egn(g, 300, 2.0)
    assert same(RG.angle_flatten(e, a, **kw).data, G.angle_flatten(e, a, **kw).data)


def test_angle_flatten_is_the_same_on_slant_range_and_with_odd_altitudes(threads):
    w, alt = scene_wf(n=800)
    w.data[200:230, :] = np.nan
    a = np.asarray(alt, float).copy()
    a[10:20] = np.nan
    a[30] = 0.1  # below the 0.5 m limit: takes the median
    a[40:50] = -3.0
    for wf in (w,):
        assert same(RG.angle_flatten(wf, a, 200).data, G.angle_flatten(wf, a, 200).data)


def test_angle_flatten_does_nothing_where_it_did_nothing():
    g, a, w = ground_wf(n=6)
    assert G.angle_flatten(g, a) is g  # fewer than 8 pings
    g, a, w = ground_wf(n=100)
    assert G.angle_flatten(g, a, strength=0.0) is g
    assert G.angle_flatten(g, np.full(g.n_pings, np.nan)) is g


# ---------------------------------------------------------------- the whole chain
def test_condition_is_the_same_as_with_the_old_stages(threads, monkeypatch):
    p, _ = scene_wf(n=700, seed=1)
    s, _ = scene_wf(n=700, seed=2, side="stbd")
    specs = [G.ConditionSpec(), G.ConditionSpec(nadir_m=1.0, nadir_fill=True, egn_window=200),
             G.ConditionSpec(gain_method="egn+agc", angle_window=100, egn_window=250)]
    new = [G.condition(p, s, sp, bin_m=bm) for sp in specs for bm in (None, 0.2)]
    monkeypatch.setattr(P, "_bottom_pass", RP._bottom_pass)
    monkeypatch.setattr(P, "destripe", RP.destripe)
    monkeypatch.setattr(P, "gain_normalize", RP.gain_normalize)
    monkeypatch.setattr(G, "egn", RG.egn)
    monkeypatch.setattr(G, "agc", RG.agc)
    monkeypatch.setattr(G, "angle_flatten", RG.angle_flatten)
    monkeypatch.setattr(G, "apply_nadir", RG.apply_nadir)
    old = [G.condition(p, s, sp, bin_m=bm) for sp in specs for bm in (None, 0.2)]
    for (np_, ns_, na), (op, os_, oa) in zip(new, old):
        assert same(np_.data, op.data) and same(ns_.data, os_.data) and same(na, oa)
