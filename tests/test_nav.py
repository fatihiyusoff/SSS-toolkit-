"""Navigation filter tests, on synthetic tracks with a known truth."""
import numpy as np
import pytest

from sidescan import geo, nav

SPEED = 0.82
HEADING = 229.0


def _truth(T=540.0, dt=0.297, turn=False, wander=0.0):
    t = np.arange(0, T, dt)
    h = np.radians(HEADING)
    f = np.array([np.sin(h), np.cos(h)])
    s = np.array([np.cos(h), -np.sin(h)])
    al = SPEED * t
    cr = wander * np.sin(2 * np.pi * t / 220.0)
    if turn:
        ang = np.radians(40) * np.clip((t - 400) / 80, 0, 1)
        al = np.where(t > 400, SPEED * 400 + np.cumsum(np.where(t > 400, SPEED * np.cos(ang) * dt, 0)), al)
        cr = np.where(t > 400, cr[t <= 400][-1] + np.cumsum(np.where(t > 400, SPEED * np.sin(ang) * dt, 0)), cr)
    return t + 1.7e9, 400000 + al * f[0] + cr * s[0], 6000000 + al * f[1] + cr * s[1], f, s


def _sawtooth_fixes(seed, t, E, N, f, s, out_frac=0.02):
    """USBL-like error: ramp-and-jump segments (not the filter's own noise model) + outliers."""
    rng = np.random.default_rng(seed)
    base = np.arange(0, t[-1] - t[0], 0.89)
    ft = np.sort(base + rng.uniform(-0.2, 0.2, base.size))
    ft = ft[(ft >= 0) & (ft < t[-1] - t[0])]

    def saw(amp):
        err = np.zeros(ft.size)
        i, cur = 0, rng.uniform(-amp, amp)
        while i < ft.size:
            L = int(rng.integers(8, 22))
            tgt = rng.uniform(-amp, amp)
            seg = np.linspace(cur, tgt, L, endpoint=False)
            n = min(L, ft.size - i)
            err[i : i + n] = seg[:n]
            i += n
            cur = tgt
        return err

    ea = saw(9.0) * 0.8 + rng.normal(0, 0.5, ft.size)
    ec = saw(14.0) * 0.8 + rng.normal(0, 0.5, ft.size)
    out = rng.random(ft.size) < out_frac
    ec[out] += rng.choice([-1, 1], out.sum()) * rng.uniform(20, 40, out.sum())
    tt = t - t[0]
    fE = np.interp(ft, tt, E) + ea * f[0] + ec * s[0]
    fN = np.interp(ft, tt, N) + ea * f[1] + ec * s[1]
    idx = np.clip(np.searchsorted(ft, tt, side="right") - 1, 0, None)
    return fE[idx], fN[idx], out, ft


def _rms(a, b, E, N):
    return float(np.sqrt(np.mean((a - E) ** 2 + (b - N) ** 2)))


# ---------------------------------------------------------------- projection / helpers
def test_utm_roundtrip_both_hemispheres():
    rng = np.random.default_rng(3)
    for north, lat in ((True, rng.uniform(1, 80, 500)), (False, rng.uniform(-80, -1, 500))):
        lon = 101.0 + rng.uniform(-2.9, 2.9, 500)
        E, N, z, nh = geo.latlon_to_utm(lat, lon, zone=47, north=north)
        la, lo = geo.utm_to_latlon(E, N, 47, north)
        assert np.abs(la - lat).max() < 1e-9 and np.abs(lo - lon).max() < 1e-9


def test_lever_arm_forward_and_starboard():
    # heading east (90): forward = +E, starboard = -N
    E, N = nav.lever_arm_correction(np.array([100.0]), np.array([200.0]), np.array([90.0]), 1.0, 0.0)
    assert (E[0], N[0]) == pytest.approx((99.0, 200.0), abs=1e-9)
    E, N = nav.lever_arm_correction(np.array([100.0]), np.array([200.0]), np.array([90.0]), 0.0, 1.0)
    assert (E[0], N[0]) == pytest.approx((100.0, 201.0), abs=1e-9)
    # heading north: forward = +N, starboard = +E
    E, N = nav.lever_arm_correction(np.array([0.0]), np.array([0.0]), np.array([0.0]), 2.0, 3.0)
    assert (E[0], N[0]) == pytest.approx((-3.0, -2.0), abs=1e-9)


def test_unique_fixes_collapses_repeats():
    t = np.arange(10.0)
    E = np.array([0, 0, 0, 5, 5, 5, 5, 9, 9, 9], float)
    N = np.zeros(10)
    assert list(nav.unique_fixes(t, E, N)) == [0, 3, 7]


def test_heading_interpolation_across_wrap():
    h = nav._interp_heading(np.array([0.0, 10.0]), np.array([350.0, 10.0]), np.array([5.0]))
    assert (h[0] % 360.0) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------- filter
def test_perfect_fixes_are_reproduced():
    t, E, N, f, s = _truth()
    base = np.arange(0, 540, 0.89)
    idx = np.clip(np.searchsorted(base, t - t[0], side="right") - 1, 0, None)
    fE, fN = np.interp(base, t - t[0], E)[idx], np.interp(base, t - t[0], N)[idx]
    sol = nav.filter_fixes(t, fE, fN, heading_deg=np.full(t.size, HEADING), usbl_sigma=1.0)
    Ee, Ne, *_ = sol.at(t)
    assert _rms(Ee, Ne, E, N) < 0.6  # fix repetition between updates costs ~speed*0.45 s


@pytest.mark.parametrize("kind,max_rms", [("straight", 3.0), ("wander", 3.3), ("turn", 3.3)])
def test_beats_window_smoothers_on_usbl_like_error(kind, max_rms):
    t, E, N, f, s = _truth(turn=kind == "turn", wander=3.0 if kind != "straight" else 0.0)
    errs_kf, errs_w60, errs_w120, errs_raw = [], [], [], []
    for seed in range(3):
        mE, mN, _, _ = _sawtooth_fixes(seed, t, E, N, f, s)
        hd = np.full(t.size, HEADING)
        sol = nav.filter_fixes(t, mE, mN, heading_deg=hd)
        a, b, *_ = sol.at(t)
        errs_kf.append(_rms(a, b, E, N))
        errs_raw.append(_rms(mE, mN, E, N))
        errs_w60.append(_rms(*geo.smooth_positions(t - t[0], mE, mN, 60.0), E, N))
        errs_w120.append(_rms(*geo.smooth_positions(t - t[0], mE, mN, 120.0), E, N))
    kf = np.mean(errs_kf)
    assert kf < max_rms
    assert kf < np.mean(errs_raw) * 0.5
    assert kf < np.mean(errs_w60) * 0.8
    assert kf < np.mean(errs_w120) * 0.95


def test_outliers_are_rejected_and_do_not_pull_the_track():
    t, E, N, f, s = _truth()
    mE, mN, out, ft = _sawtooth_fixes(1, t, E, N, f, s, out_frac=0.0)
    # inject 6 isolated 60 m jumps into otherwise normal fixes (reload unique fixes by time)
    tt = t - t[0]
    idx = nav.unique_fixes(t, mE, mN)
    bad = idx[[40, 150, 260, 350, 450, 560]]
    for i in bad:
        j = np.searchsorted(idx, i)
        end = idx[j + 1] if j + 1 < idx.size else t.size
        mE[i:end] += 60.0 * s[0]
        mN[i:end] += 60.0 * s[1]
    sol = nav.filter_fixes(t, mE, mN, heading_deg=np.full(t.size, HEADING))
    a, b, *_ = sol.at(t)
    assert _rms(a, b, E, N) < 3.5
    # every injected jump has a very low weight
    low = [sol.fix_weight[np.argmin(np.abs(sol.fix_t - t[i]))] for i in bad]
    assert max(low) < 0.1


def test_transponder_offset_is_removed():
    t, E, N, f, s = _truth()
    # transponder 1 m starboard and 0.5 m forward: fix = truth + R(h) @ (fwd, stbd)
    h = np.radians(HEADING)
    off_E = 0.5 * np.sin(h) + 1.0 * np.cos(h)
    off_N = 0.5 * np.cos(h) - 1.0 * np.sin(h)
    base = np.arange(0, 540, 0.89)
    idx = np.clip(np.searchsorted(base, t - t[0], side="right") - 1, 0, None)
    fE = (np.interp(base, t - t[0], E) + off_E)[idx]
    fN = (np.interp(base, t - t[0], N) + off_N)[idx]
    hd = np.full(t.size, HEADING)
    with_off = nav.filter_fixes(t, fE, fN, heading_deg=hd, usbl_sigma=1.0, offset_fwd_m=0.5, offset_stbd_m=1.0)
    without = nav.filter_fixes(t, fE, fN, heading_deg=hd, usbl_sigma=1.0)
    e1 = _rms(*with_off.at(t)[:2], E, N)
    e0 = _rms(*without.at(t)[:2], E, N)
    assert e1 < 0.6 and e0 > e1 + 0.5


def test_latency_is_removed():
    t, E, N, f, s = _truth()
    lat = 3.0  # fixes arrive 3 s late: a fix stamped t is where the fish was at t - 3
    base = np.arange(0, 540, 0.89)
    idx = np.clip(np.searchsorted(base, t - t[0], side="right") - 1, 0, None)
    fE = np.interp(base - lat, t - t[0], E)[idx]
    fN = np.interp(base - lat, t - t[0], N)[idx]
    hd = np.full(t.size, HEADING)
    fixed = nav.filter_fixes(t, fE, fN, heading_deg=hd, usbl_sigma=1.0, latency_s=lat)
    plain = nav.filter_fixes(t, fE, fN, heading_deg=hd, usbl_sigma=1.0)
    assert _rms(*fixed.at(t)[:2], E, N) < 0.6
    assert _rms(*plain.at(t)[:2], E, N) > SPEED * lat * 0.8


def test_uncertainty_is_reported_and_grows_at_the_ends():
    t, E, N, f, s = _truth()
    mE, mN, _, _ = _sawtooth_fixes(0, t, E, N, f, s)
    sol = nav.filter_fixes(t, mE, mN, heading_deg=np.full(t.size, HEADING))
    sE, sN = sol.sigE, sol.sigN
    mid = slice(len(sE) // 3, 2 * len(sE) // 3)
    assert np.median(sE[mid]) < sE[0] and np.median(sN[mid]) < sN[-1]
    assert 0.2 < np.median(np.hypot(sE, sN)) < 8.0
    with pytest.raises(ValueError):
        sol.latlon()  # no UTM zone was given


def test_latlon_output_requires_zone_then_roundtrips():
    t, E, N, f, s = _truth()
    lat, lon = geo.utm_to_latlon(E, N, 47, True)
    Eu, Nu, z, nh = geo.latlon_to_utm(lat, lon, zone=47, north=True)
    sol = nav.filter_fixes(t, Eu, Nu, heading_deg=np.full(t.size, HEADING), usbl_sigma=1.0, zone=47, north=True)
    la, lo = sol.latlon(t)
    assert np.abs(la - lat).max() < 5e-5 and np.abs(lo - lon).max() < 5e-5  # < ~6 m


def test_estimate_noise_recovers_scale_and_correlation():
    rng = np.random.default_rng(5)
    t = np.arange(0, 900, 0.89)
    # critically damped Gauss-Markov error, a = 0.4/s, sigma = 8 m, on a straight track
    a, sig, dt = 0.4, 8.0, 0.05
    n = int(900 / dt)
    S = 4 * a**3 * sig**2
    x = np.zeros((2, 2))  # [axis][b, bdot]
    b = np.zeros((2, n))
    for k in range(1, n):
        for ax in range(2):
            acc = -a * a * x[ax, 0] - 2 * a * x[ax, 1]
            x[ax, 1] += acc * dt + np.sqrt(S * dt) * rng.normal()
            x[ax, 0] += x[ax, 1] * dt
            b[ax, k] = x[ax, 0]
    bE = np.interp(t, np.arange(n) * dt, b[0])
    bN = np.interp(t, np.arange(n) * dt, b[1])
    E = 400000 + 0.6 * t + bE
    N = 6000000 + 0.5 * t + bN
    ne = nav.estimate_noise(t, E, N)
    assert 4.0 < ne.sigma_total < 12.0
    assert 0.2 < ne.rate < 0.9


def test_filter_rejects_bad_input():
    t = np.arange(10.0)
    with pytest.raises(ValueError):
        nav.filter_fixes(t, np.zeros(10), np.zeros(10))  # no distinct fixes
    t, E, N, f, s = _truth(T=60)
    with pytest.raises(ValueError):
        nav.filter_fixes(t, E, N, offset_fwd_m=1.0)  # offset needs a heading
    with pytest.raises(ValueError):
        nav.filter_fixes(t, E, N, bias_model="nope")


def test_csv_and_qc_outputs(tmp_path):
    t, E, N, f, s = _truth(T=120)
    mE, mN, _, _ = _sawtooth_fixes(0, t, E, N, f, s)
    sol = nav.filter_fixes(t, mE, mN, heading_deg=np.full(t.size, HEADING), zone=47, north=True)
    Ee, Ne, sE, sN = sol.at(t)
    lat, lon = sol.latlon(t)
    p = tmp_path / "n.csv"
    n = nav.write_nav_csv(str(p), time=t, lat=lat, lon=lon, E=Ee, N=Ne, heading_deg=np.full(t.size, HEADING),
                          speed=sol.speed(t), sigma_m=np.hypot(sE, sN))
    rows = p.read_text().splitlines()
    assert n == t.size and len(rows) == t.size + 1 and rows[0].startswith("ping_number,time_utc")
    q = tmp_path / "qc.png"
    nav.plot_nav_qc(str(q), sol, t, mE, mN)
    assert q.stat().st_size > 5000
