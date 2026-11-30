"""Second speed round, processing side: reference copies of the functions as they were (slant_to_ground, decimate_range) and the
checks that the new ones give the same numbers bit for bit, with and without the compiled loop and on several threads."""
import hashlib
import os
import warnings
from dataclasses import replace

import numpy as np
import pytest

import synth
from sidescan import cli
from sidescan import kernels as K
from sidescan import processing as P


# ------------------------------------------------------------------------------------------ the old functions, verbatim
def old_slant_to_ground(wf, altitude, *, step_m=None, h_ref=None):
    if wf.range_type == "ground":
        return wf
    altitude = np.asarray(altitude, dtype=float)
    r = wf.range_m
    step = step_m or wf.range_step
    if h_ref is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            h_ref = float(np.nanmedian(altitude))
        if not np.isfinite(h_ref):
            raise ValueError("no sonar altitude for this line: the seabed could not be picked and the file has no usable altitude; "
                             "give one with --bottom header (if the file has an altitude) or --bottom-fixed METRES")
    g_max = float(np.sqrt(max(r[-1] ** 2 - h_ref**2, 0.0)))
    g = np.arange(0.0, g_max + step * 0.5, step)
    out = np.full((wf.n_pings, g.size), np.nan, np.float32)
    for i in range(wf.n_pings):
        h = altitude[i]
        if not np.isfinite(h):
            continue
        out[i] = np.interp(np.sqrt(g * g + h * h), r, wf.data[i], left=np.nan, right=np.nan)
    return replace(wf, data=out, range_m=g, range_type="ground")


def old_decimate_range(wf, factor):
    f = int(factor)
    if f <= 1 or wf.n_bins < 2 * f:
        return wf
    n, m = wf.data.shape
    nb = m // f
    out = np.empty((n, nb), np.float32)
    rows = max(1, int(2e7 // max(m, 1)))
    for r0 in range(0, n, rows):
        blk = wf.data[r0 : r0 + rows, : nb * f]
        ok = np.isfinite(blk)
        v = np.where(ok, blk, 0.0).astype(np.float32).reshape(blk.shape[0], nb, f).sum(axis=2)
        c = ok.reshape(blk.shape[0], nb, f).sum(axis=2)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[r0 : r0 + rows] = np.where(c > 0, v / np.maximum(c, 1), np.nan)
    return replace(wf, data=out, range_m=wf.range_m[: nb * f].reshape(nb, f).mean(axis=1))


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True) and a.tobytes() == b.tobytes()


def wf_of(data, r, n=None):
    n = data.shape[0]
    z = np.zeros(n)
    return P.Waterfall(data, r, "slant", "port", "sub21", np.arange(n), np.arange(n, dtype=float), z, z, z, z, z)


@pytest.fixture(params=[1, 3])
def threads(request):
    K.set_row_workers(request.param)
    yield request.param
    K.set_row_workers(None)


@pytest.fixture(params=["numpy", "python"])
def engine(request):
    before = K._engine
    K.set_engine(request.param)
    yield request.param
    K._engine = before


# ------------------------------------------------------------------------------------------ slant range to ground range
CASES = [  # n, bins, step, dtype, share of NaN samples, start range
    (30, 400, 0.05, np.float32, 0.0, 0.0),
    (20, 300, 0.0123, np.float32, 0.05, 0.37),
    (15, 250, 0.1, np.float64, 0.3, 1.0),
    (12, 200, 0.07, np.float32, 0.9, 0.0),
    (1, 50, 0.2, np.float32, 0.0, 0.0),
]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("kw", [{}, {"h_ref": 6.0}, {"step_m": 0.03, "h_ref": 3.0}, {"step_m": 0.3}])
def test_slant_to_ground_is_the_same(engine, threads, case, kw):
    n, nb, step, dt, nan_share, r0 = case
    rng = np.random.default_rng(n * 7 + nb)
    r = r0 + step * np.arange(nb)
    d = (rng.random((n, nb)) * 1000).astype(dt)
    d[rng.random(d.shape) < nan_share] = np.nan
    alt = 1.0 + rng.random(n) * min(nb * step * 0.5, 20)
    alt[rng.random(n) < 0.15] = np.nan
    if n > 3:
        alt[1] = np.inf
        alt[2] = 0.0  # x lands on the samples
    wf = wf_of(d, r)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = old_slant_to_ground(wf, alt, **kw)
        b = P.slant_to_ground(wf, alt, **kw)
    assert same(a.data, b.data) and same(a.range_m, b.range_m)


def test_slant_to_ground_hits_the_samples_exactly(engine):
    """x = the range of a sample (zero altitude), the last sample, and the first: the cases where numpy.interp returns the sample itself."""
    r = 0.5 + 0.05 * np.arange(200)
    d = np.random.default_rng(1).random((4, 200)).astype(np.float32)
    d[1, 10] = np.nan
    alt = np.array([0.0, 0.0, 1e-9, 3.0])
    wf = wf_of(d, r)
    for kw in ({"step_m": 0.05, "h_ref": 0.0}, {"step_m": 0.05, "h_ref": 0.4}):
        assert same(old_slant_to_ground(wf, alt, **kw).data, P.slant_to_ground(wf, alt, **kw).data)


def test_slant_to_ground_with_rows_the_loop_cannot_take(engine):
    """A range that does not rise, or too few altitudes, takes the numpy route (so does a ping count that does not match)."""
    d = np.random.default_rng(2).random((5, 40)).astype(np.float32)
    r = np.concatenate([np.arange(20) * 0.1, np.arange(20) * 0.1 + 5.0])  # not increasing
    wf = wf_of(d, r)
    alt = np.full(5, 2.0)
    assert same(old_slant_to_ground(wf, alt, step_m=0.1, h_ref=2.0).data, P.slant_to_ground(wf, alt, step_m=0.1, h_ref=2.0).data)
    with pytest.raises(IndexError):
        P.slant_to_ground(wf_of(d, np.arange(40) * 0.1), np.full(3, 2.0), step_m=0.1, h_ref=2.0)


def test_the_compiled_loop_check_and_the_fallback(monkeypatch):
    assert K._interp_probe(K._interp_ground)  # the loop, as plain Python, gives numpy.interp's numbers on the edge cases
    assert not K._interp_probe(lambda *a: None)  # a loop that writes nothing is caught
    before = K._engine, dict(K._interp_state)
    try:
        K.set_engine("python")
        K._interp_state["bad"] = True  # a loop that did not pass its check is not used
        assert K.interp_ground(np.zeros(3), np.zeros(1), np.arange(3.0), np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32), 0, 1) is False
        r = np.arange(50) * 0.1
        d = np.random.default_rng(4).random((6, 50)).astype(np.float32)
        wf = wf_of(d, r)
        alt = np.full(6, 1.0)
        assert same(old_slant_to_ground(wf, alt, h_ref=1.0).data, P.slant_to_ground(wf, alt, h_ref=1.0).data)
    finally:
        K._engine = before[0]
        K._interp_state.update(before[1])


# ------------------------------------------------------------------------------------------ averaging of range bins
@pytest.mark.parametrize("f", [2, 3, 4, 5, 7, 8, 9, 11])
@pytest.mark.parametrize("n", [1, 2, 5, 127, 128, 129, 300, 1000])
def test_decimate_range_is_the_same(threads, f, n):
    rng = np.random.default_rng(n * 31 + f)
    for m in (2 * f, 2 * f + 1, 100, 997):
        d = (rng.random((n, m)) * 500 + 1e-3).astype(np.float32)
        d[rng.random(d.shape) < 0.3] = np.nan
        if n % 2:
            d *= np.float32(1e-3)
        wf = wf_of(d, np.arange(m) * 0.1)
        wf = replace(wf, range_type="ground")
        a, b = old_decimate_range(wf, f), P.decimate_range(wf, f)
        assert same(a.data, b.data) and same(a.range_m, b.range_m)


def test_decimate_range_of_float64_and_tiny_blocks(threads, monkeypatch):
    d = np.random.default_rng(9).random((300, 61))
    d[d < 0.2] = np.nan
    wf = replace(wf_of(d, np.arange(61) * 0.1), range_type="ground")
    assert same(old_decimate_range(wf, 3).data, P.decimate_range(wf, 3).data)
    assert P.decimate_range(wf, 1) is wf and P.decimate_range(wf, 40) is wf


# ------------------------------------------------------------------------------------------ the bottom pick in smaller blocks
def test_the_pick_does_not_depend_on_how_the_rows_are_split(threads, monkeypatch):
    from test_speed_stages import scene_wf

    w, _ = scene_wf(n=640)
    geo = P._bottom_geometry(w.range_m, w.range_step, 0.3, 1.0)
    kw = dict(min_range_m=4.0, min_step_db=6.0, onset_frac=0.1)
    want = P._bottom_pass(w.data, w.range_m, geo, w.altitude, (0.7, 1.3), **kw)
    for split in (1, 17, 128, 100_000):
        monkeypatch.setattr(P, "_PASS_SPLIT_ROWS", split)
        assert same(P._bottom_pass(w.data, w.range_m, geo, w.altitude, (0.7, 1.3), **kw), want)
        assert same(P._bottom_pass(w.data[100:290], w.range_m, geo, w.altitude[100:290], (0.7, 1.3), **kw), want[100:290])


# ------------------------------------------------------------------------------------------ whole commands
def _mosaic(path, out, *args):
    rc = cli.main(["mosaic", str(path), "-o", str(out), *args])
    assert rc in (0, None)
    return (out.parent / (out.name + ".tif")).read_bytes()


@pytest.mark.parametrize("args", [(), ("--fast-gain",), ("--stream", "sub21", "--fast-gain"), ("--stream", "sub21", "--gain-method", "tvg+egn"),
                                  ("--bottom", "header", "--nadir-m", "2", "--nadir-fill")])
def test_a_mosaic_is_the_same_file_on_the_slow_route_and_on_both_engines(jsf_path, tmp_path, monkeypatch, capsys, args):
    base = ("--pixel", "0.25", "--nav-edit", "none", *args)
    fast = _mosaic(jsf_path, tmp_path / "fast", *base)
    monkeypatch.setenv("SIDESCAN_SLOW_READ", "1")
    slow = _mosaic(jsf_path, tmp_path / "slow", *base)
    assert fast == slow
    monkeypatch.delenv("SIDESCAN_SLOW_READ")
    K.set_engine("python")  # the slant-to-ground loop as plain Python (slow, so a short line only)
    try:
        if len(args) == 0:
            assert _mosaic(jsf_path, tmp_path / "py", *base) == fast
    finally:
        K.set_engine("numpy")
