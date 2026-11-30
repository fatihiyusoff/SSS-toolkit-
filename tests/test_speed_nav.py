"""The faster navigation filter gives the numbers of the one before it (bit for bit with NumPy; to rounding with the loop kernel)."""
import os
import numpy as np
import pytest

import test_speed_ref_nav as RN

from sidescan import kernels as K
from sidescan import nav


@pytest.fixture(autouse=True)
def _engine():
    prev = K._engine
    yield
    K._engine = prev


def make_fixes(n_pings=300, dt=0.5, fix_dt=1.0, seed=3, outliers=True):
    rng = np.random.default_rng(seed)
    t = 1.7e9 + dt * np.arange(n_pings)
    hd = np.radians(30.0 + 8 * np.sin(np.arange(n_pings) / 90.0))
    E = 500000 + np.cumsum(2.5 * dt * np.sin(hd))
    N = 350000 + np.cumsum(2.5 * dt * np.cos(hd))
    nf = int(n_pings * dt / fix_dt)
    tf = t[0] + fix_dt * np.arange(nf)
    wander = lambda: np.cumsum(np.cumsum(rng.normal(0, 0.05, nf))) * 0.1 + rng.normal(0, 0.8, nf)  # noqa: E731
    En, Nn = np.interp(tf, t, E) + wander(), np.interp(tf, t, N) + wander()
    if outliers:
        En[nf // 3] += 40.0
        Nn[nf // 2] -= 55.0
    idx = np.clip(np.searchsorted(tf, t, side="right") - 1, 0, nf - 1)
    return t, En[idx], Nn[idx], np.degrees(hd) % 360


FIELDS = ("t", "E", "N", "vE", "vN", "sigE", "sigN", "fix_t", "fix_E", "fix_N", "fix_weight", "fix_resid_E", "fix_resid_N")

CASES = [dict(heading_deg=True, zone=48), dict(zone=48), dict(heading_deg=True, zone=48, offset_fwd_m=1.0, offset_stbd_m=0.5, latency_s=0.7),
         dict(heading_deg=True, zone=48, bias_model="none"), dict(heading_deg=True, zone=48, adaptive_noise=True),
         dict(heading_deg=True, zone=48, robust=False), dict(heading_deg=True, zone=48, usbl_sigma=4.0, white_sigma=1.0, corr_rate=0.3),
         dict(heading_deg=True, zone=48, grid_dt=0.3, t_span=(1.7e9 - 5, 1.7e9 + 200)), dict(heading_deg=True, zone=48, heading_constraint=False)]


def with_heading(kw, h):
    kw = dict(kw)
    if kw.pop("heading_deg", False):
        kw["heading_deg"] = h
    return kw


@pytest.mark.parametrize("case", range(len(CASES)))
def test_filter_fixes_is_bit_for_bit_the_same_with_numpy(case):
    K.set_engine("numpy")
    t, E, N, h = make_fixes()
    kw = with_heading(CASES[case], h)
    a, b = RN.filter_fixes(t, E, N, **kw), nav.filter_fixes(t, E, N, **kw)
    for f in FIELDS:
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    assert a.params == b.params and a.noise == b.noise


@pytest.mark.parametrize("case", [0, 1, 2, 3, 4])
def test_the_loop_kernel_agrees_to_rounding(case):
    t, E, N, h = make_fixes(n_pings=240)
    kw = with_heading(CASES[case], h)
    K.set_engine("numpy")
    a = nav.filter_fixes(t, E, N, **kw)
    K.set_engine("python")  # the same loops as the compiled kernel, uncompiled
    b = nav.filter_fixes(t, E, N, **kw)
    for f in FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        scale = max(float(np.abs(x - np.mean(x)).max()), 1.0)
        assert np.allclose(x, y, rtol=1e-9, atol=1e-9 * scale), (f, float(np.abs(x - y).max()))


@pytest.mark.skipif(not K.HAVE_NUMBA, reason="numba is not installed")
def test_the_compiled_kernel_agrees_to_rounding():
    t, E, N, h = make_fixes(n_pings=600)
    K.set_engine("numpy")
    a = nav.filter_fixes(t, E, N, heading_deg=h, zone=48)
    K.set_engine("numba")
    K.set_nav_numba(True)  # the compiled smoother is off under the engine numba unless asked for
    try:
        b = nav.filter_fixes(t, E, N, heading_deg=h, zone=48)
    finally:
        K.set_nav_numba(False)
    assert K.engine() == "numba", "the compiled kernel failed and the filter fell back to numpy"
    for f in FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        scale = max(float(np.abs(x - np.mean(x)).max()), 1.0)
        assert np.allclose(x, y, rtol=1e-9, atol=1e-9 * scale), (f, float(np.abs(x - y).max()))


def test_a_failing_kernel_falls_back_to_numpy(monkeypatch):
    t, E, N, h = make_fixes(n_pings=120)
    K.set_engine("numpy")
    a = nav.filter_fixes(t, E, N, heading_deg=h, zone=48)
    monkeypatch.setattr(K, "_kalman_rts", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no compiler")))
    monkeypatch.setattr(K, "_kalman_compiled", lambda: K._kalman_rts)
    monkeypatch.setattr(K, "engine", lambda: "numba")
    monkeypatch.setattr(K, "_nav_numba", True)
    monkeypatch.setattr(K, "_warned", False)
    with pytest.warns(RuntimeWarning, match="numba engine failed"):
        b = nav.filter_fixes(t, E, N, heading_deg=h, zone=48)
    for f in FIELDS:
        assert np.array_equal(getattr(a, f), getattr(b, f))


def test_the_engine_numba_leaves_the_compiled_smoother_out_unless_asked(monkeypatch):
    """Under --engine numba the track is the NumPy one bit for bit (the compiled smoother is only used with --nav-numba)."""
    t, E, N, h = make_fixes(n_pings=120)
    K.set_engine("numpy")
    a = nav.filter_fixes(t, E, N, heading_deg=h, zone=48)

    def boom():
        raise AssertionError("the compiled smoother was called without --nav-numba")

    monkeypatch.setattr(K, "_kalman_compiled", boom)
    monkeypatch.setattr(K, "engine", lambda: "numba")
    monkeypatch.setattr(K, "_nav_numba", False)
    b = nav.filter_fixes(t, E, N, heading_deg=h, zone=48)
    for f in FIELDS:
        assert np.array_equal(getattr(a, f), getattr(b, f))


def test_set_nav_numba_reaches_the_batch_processes(monkeypatch):
    monkeypatch.setattr(K, "_nav_numba", False)
    monkeypatch.delenv("SIDESCAN_NAV_NUMBA", raising=False)
    K.set_nav_numba(True)
    assert K._nav_numba and os.environ["SIDESCAN_NAV_NUMBA"] == "1"
    K.set_nav_numba(False)
    assert not K._nav_numba and os.environ["SIDESCAN_NAV_NUMBA"] == ""
