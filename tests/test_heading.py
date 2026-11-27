"""Heading clean-up: fusion of a compass with the track course."""
import numpy as np
import pytest

from sidescan import heading as H
import sidescan as ss


def _scene(seed=3, offset=-10.0, T=1200.0, dt=0.3):
    rng = np.random.default_rng(seed)
    t = np.arange(0, T, dt)
    psi = 235 + 4 * np.sin(2 * np.pi * t / 700) + 0.8 * np.sin(2 * np.pi * t / 15) + (t > 400) * (-3.0)
    kappa = offset + 0.002 * (t - 600)               # heading minus course
    course_true = psi - kappa
    pitch = -3 + 2 * rng.standard_normal(t.size)
    bad = np.zeros(t.size, bool)
    for c in (150, 360, 470, 900):                   # hard pitching events with a compass error
        m = (t > c) & (t < c + 12)
        bad |= m
        pitch[m] += -25 * np.exp(-(((t[m] - c - 6) / 4) ** 2))
    compass = psi + 0.35 * rng.standard_normal(t.size) + (pitch + 3) * (-0.4) * bad
    a = np.exp(-dt / 25.0)
    ou = np.zeros(t.size)
    for i in range(1, t.size):
        ou[i] = a * ou[i - 1] + 3.0 * np.sqrt(1 - a * a) * rng.standard_normal()
    course = (course_true + ou) % 360
    return t, psi, kappa, compass, course, pitch, bad


def _err(a, b):
    return H.wrap180(np.asarray(a) - np.asarray(b))


def test_fusion_beats_the_raw_compass_and_recovers_the_offset():
    t, psi, kappa, compass, course, pitch, bad = _scene()
    sol = H.filter_heading(t, compass, course_deg=course, speed=np.full(t.size, 0.85), pitch_deg=pitch)
    h = sol.at(t)
    raw_rms = np.sqrt((_err(compass, psi) ** 2).mean())
    fus_rms = np.sqrt((_err(h, psi) ** 2).mean())
    assert fus_rms < 0.5 * raw_rms and fus_rms < 0.6
    assert np.sqrt((_err(h, psi)[bad] ** 2).mean()) < 0.4 * np.sqrt((_err(compass, psi)[bad] ** 2).mean())
    assert abs(sol.offset_deg - np.median(kappa)) < 0.5       # compass minus course, about -10
    assert sol.sigma_deg.min() > 0 and np.all(np.isfinite(h))


def test_compass_only_still_smooths_and_works_across_the_wrap():
    t, psi, kappa, compass, course, pitch, bad = _scene()
    shift = 130.0                                              # put the heading across 0/360
    sol = H.filter_heading(t, (compass + shift) % 360, pitch_deg=pitch)
    h = sol.at(t)
    assert np.sqrt((_err(h, (psi + shift) % 360) ** 2).mean()) < 0.6
    assert h.min() < 60 or h.max() > 300                        # the test heading really does straddle north
    assert np.abs(np.diff(np.unwrap(np.radians(h)))).max() < 0.2


def test_user_offset_is_added_and_reported():
    t, psi, kappa, compass, course, pitch, bad = _scene()
    base = H.filter_heading(t, compass, course_deg=course, pitch_deg=pitch)
    shifted = H.filter_heading(t, compass, course_deg=course, pitch_deg=pitch, offset_deg=11.6)
    assert abs(H.wrap180(shifted.at(t) - base.at(t) - 11.6)).max() < 0.2
    assert abs((shifted.offset_deg - base.offset_deg) - 11.6) < 0.2


def test_estimate_offset_is_robust_to_the_wrap_and_outliers():
    rng = np.random.default_rng(0)
    course = (rng.normal(358, 2, 500)) % 360
    heading = (course - 11.0 + rng.normal(0, 1, 500)) % 360
    heading[:20] = (heading[:20] + 90) % 360
    off, spread = H.estimate_offset(heading, course)
    assert abs(off - (-11.0)) < 0.6 and 0.5 < spread < 2.5
    assert H.estimate_offset(heading, course, np.zeros(500))[0] == 0.0   # too slow: nothing to say


def test_smooth_option_reduces_high_frequency_content():
    t, psi, kappa, compass, course, pitch, bad = _scene()
    a = H.filter_heading(t, compass, course_deg=course, pitch_deg=pitch).heading_deg
    b = H.filter_heading(t, compass, course_deg=course, pitch_deg=pitch, smooth_s=10).heading_deg
    assert np.abs(np.diff(b)).sum() < np.abs(np.diff(a)).sum()


def test_bad_input_raises():
    with pytest.raises(ValueError):
        H.filter_heading(np.arange(5.0), np.full(5, np.nan))
    with pytest.raises(ValueError):
        H.filter_heading(np.arange(5.0), np.arange(4.0))


@pytest.fixture(scope="module")
def port(jsf_path):
    pings = list(ss.read_pings(jsf_path))
    return ss.build_waterfalls(pings, stream="sub20")[0]


def test_waterfall_carries_pitch(port):
    assert port.pitch is not None and np.isfinite(port.pitch).mean() > 0.9


def test_build_track_heading_options(port):
    raw = ss.build_track(port, heading_source="header", heading_mode="raw")
    filt = ss.build_track(port, heading_source="header")
    assert raw.heading_sol is None and filt.heading_sol is not None
    assert np.allclose(raw.heading_deg, np.asarray(port.heading) % 360, atol=1e-6)
    assert np.abs(_err(filt.heading_deg, raw.heading_deg)).max() < 1.0      # clean data stays clean
    off = ss.build_track(port, heading_source="header", heading_mode="raw", heading_offset_deg=11.6)
    assert np.allclose(_err(off.heading_deg, raw.heading_deg), 11.6, atol=1e-6) and off.heading_offset_deg == 11.6
    auto = ss.build_track(port, heading_source="header", heading_offset_deg="auto")
    # after "auto" the mean heading equals the mean course (the synthetic fish crabs by ~5 degrees)
    d = _err(auto.heading_deg, auto.nav.course_deg(port.time))
    assert abs(np.median(d)) < 1.0 and abs(auto.heading_offset_deg) > 3.0
    with pytest.raises(ValueError):
        ss.build_track(port, heading_offset_deg="north")
    with pytest.raises(ValueError):
        ss.build_track(port, heading_mode="magic")
    win = ss.build_track(port, method="window", window_s=30, heading_source="header", heading_offset_deg="auto")
    assert win.heading_sol is not None and np.isfinite(win.heading_deg).all()


def test_nav_constraint_heading_argument_is_used():
    rng = np.random.default_rng(1)
    t = np.arange(0, 300, 0.9) + 1.7e9
    E = 4e5 + 0.85 * (t - t[0]) * np.sin(np.radians(60)) + rng.normal(0, 0.5, t.size)
    N = 6e6 + 0.85 * (t - t[0]) * np.cos(np.radians(60)) + rng.normal(0, 0.5, t.size)
    from sidescan import nav

    good = nav.filter_fixes(t, E, N, heading_deg=np.full(t.size, 60.0))
    off = nav.filter_fixes(t, E, N, heading_deg=np.full(t.size, 60.0), constraint_heading_deg=np.full(t.size, 90.0))
    assert abs(H.wrap180(good.course_deg().mean() - 60.0)) < 2.0
    assert abs(H.wrap180(off.course_deg().mean() - 60.0)) <= 8.0  # the constraint argument changes the solution
    assert np.abs(good.E - off.E).max() > 1e-4 and np.abs(good.E - off.E).max() < 2.0  # used, but only a gentle pull


def _nmea_jsf(path, sentences):
    import struct
    import synth

    out = b""
    for t, text in sentences:
        sec, ms = int(t), int(round((t % 1) * 1000))
        body = struct.pack("<iiBBBB", sec, ms, 3, 0, 0, 0)[:12] + text.encode() + b"\n\x00"
        body = body[:8] + bytes([3]) + body[9:]
        out += synth._jsf_msg(2002, 100, 46, body)
    path.write_bytes(out)


def test_read_nmea_course_prefers_rmc_and_skips_empty_or_invalid(tmp_path):
    from sidescan import jsf

    p = tmp_path / "n.jsf"
    _nmea_jsf(p, [
        (1000.0, "$GPVTG,10.0,T,,M,1.0,N,1.9,K*00"),
        (1000.1, "$GPRMC,012555.00,A,3257.1,N,12024.3,W,1.0,138.1,181026,,,D*00"),
        (1001.1, "$GPRMC,012556.00,A,3257.1,N,12024.3,W,1.0,,181026,,,D*00"),      # empty course: skipped
        (1002.1, "$GPRMC,012557.00,V,3257.1,N,12024.3,W,1.0,5.0,181026,,,D*00"),   # void fix: skipped
        (1003.1, "$GPRMC,012558.00,A,3257.1,N,12024.3,W,1.0,360.0,181026,,,D*00"),
    ])
    t, c = jsf.read_nmea_course(str(p))
    assert list(np.round(t, 1)) == [1000.1, 1003.1] and list(c) == [138.1, 0.0]
    p2 = tmp_path / "v.jsf"
    _nmea_jsf(p2, [(5.0, "$GPVTG,200.5,T,,M,1.0,N,1.9,K*00")])
    assert list(jsf.read_nmea_course(str(p2))[1]) == [200.5]
    p3 = tmp_path / "e.jsf"
    _nmea_jsf(p3, [(5.0, "$GPZDA,012556.01,18,10,2026,00,00*6C")])
    assert jsf.read_nmea_course(str(p3))[0].size == 0


def test_build_track_nmea_source_holds_values_with_lag(port):
    t0 = float(port.time[0])
    et = t0 + np.arange(0, 130.0, 1.0) - 0.25
    eh = (np.arange(et.size) * 37.0) % 360.0                    # jumps through north between samples
    tr = ss.build_track(port, heading_source="nmea", external_heading=(et, eh), external_lag_s=0.5)
    assert tr.heading_source == "nmea" and tr.heading_sol is None
    want = eh[np.clip(np.searchsorted(et, port.time + 0.5, side="right") - 1, 0, et.size - 1)]
    assert np.allclose(tr.heading_deg, want)                    # held, not interpolated
    assert set(np.round(tr.heading_deg, 3)) <= set(np.round(eh, 3))
    off = ss.build_track(port, heading_source="nmea", external_heading=(et, eh), heading_offset_deg=10.0)
    assert np.allclose(_err(off.heading_deg, tr.heading_deg), 10.0, atol=1e-6)
    with pytest.raises(ValueError, match="NMEA"):
        ss.build_track(port, heading_source="nmea")
