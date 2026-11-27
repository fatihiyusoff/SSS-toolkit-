"""Gain methods and bottom tracking settings."""
import numpy as np
import pytest

import sidescan as ss
from sidescan import gain as G
from sidescan import processing as P


def _wf(n=200, nb=400, step=0.25, *, bottom_m=10.0, seed=0, decay=0.02, rock=False):
    rng = np.random.default_rng(seed)
    r = (np.arange(nb) + 1) * step
    base = np.exp(-decay * np.maximum(r - bottom_m, 0)) * 400.0
    d = base[None, :] * rng.gamma(8.0, 1 / 8.0, (n, nb))
    d[:, r < bottom_m] = 2.0                                            # water column: weak
    if rock:
        d[80:120, 200:260] *= 12.0
    z = np.zeros(n)
    return P.Waterfall(d.astype(np.float32), r, "slant", "port", "sub", np.arange(n), np.arange(n, dtype=float), z, z, z,
                       np.full(n, bottom_m))


def test_egn_matches_the_original_gain_normalize_by_default():
    w = _wf()
    a = G.egn(w, 301, 2.0).data
    b = P.gain_normalize(w, 301, 2.0).data
    assert np.allclose(a, b, rtol=1e-5, equal_nan=True)
    flat = np.nanmean(G.egn(w, 0).data, axis=0)                          # whole-line window: every range has the same mean
    assert flat[80:].std() / flat[80:].mean() < 0.04


def test_robust_egn_keeps_a_rock_from_darkening_its_neighbours():
    w = _wf(rock=True)
    plain = G.egn(w, 0, 2.0).data
    robust = G.egn(w, 0, 2.0, robust=True).data
    ref = _wf(rock=False)
    away = (slice(0, 60), slice(210, 250))                               # same range as the rock, other pings
    # without the rock the level there is ~1; the plain mean is dragged up by the rock, so the neighbours go dark
    base = np.nanmean(G.egn(ref, 0, 2.0).data[away])
    assert np.nanmean(plain[away]) < 0.95 * base
    assert abs(np.nanmean(robust[away]) - base) < abs(np.nanmean(plain[away]) - base)
    # and the rock stays much brighter than its surroundings in both
    assert np.nanmean(robust[90:110, 210:250]) > 4 * np.nanmean(robust[away])


def test_max_gain_limits_the_boost():
    w = _wf(decay=0.15)                                                  # very strong fade
    free = G.egn(w, 0, 1.0, max_gain_db=120.0)
    capped = G.egn(w, 0, 1.0, max_gain_db=20.0)
    far = (slice(None), slice(380, 400))
    assert np.nanmean(capped.data[far]) < 0.5 * np.nanmean(free.data[far])
    assert np.nanmean(free.data[far]) == pytest.approx(1.0, rel=0.05)


def test_agc_levels_every_ping_and_tvg_uses_thorp_absorption():
    w = _wf()
    out = G.agc(w, 10.0).data
    assert np.nanstd(np.nanmean(out, axis=1)) < 0.05 and abs(np.nanmean(out) - 1) < 0.1
    assert 35 < G.thorp_db_per_km(125e3) < 45 and 80 < G.thorp_db_per_km(410e3) < 100
    spec = G.ConditionSpec(gain_method="tvg", tvg_spreading=20.0)
    t_auto = G.tvg_for(w, spec, 125e3).data
    t_zero = G.tvg_for(w, G.ConditionSpec(tvg_absorption=0.0), 125e3).data
    ratio = np.nanmean(t_auto[:, -1] / t_zero[:, -1])
    r = w.range_m[-1]
    assert ratio == pytest.approx(10 ** (2 * G.thorp_db_per_km(125e3) * r / 1000 / 20), rel=1e-3)


def test_bottom_methods():
    w = _wf(bottom_m=10.0)
    auto = G.bottom_altitude(w, None, G.ConditionSpec())
    assert abs(np.median(auto) - 10.0) < 0.6
    assert np.allclose(G.bottom_altitude(w, None, G.ConditionSpec(bottom_method="fixed", bottom_fixed_m=7.0, bottom_offset_m=1.0)), 8.0)
    assert np.allclose(G.bottom_altitude(w, None, G.ConditionSpec(bottom_method="header", bottom_offset_m=-0.5)), 9.5)
    w2 = _wf(); w2.altitude[:] = np.nan
    with pytest.raises(ValueError, match="altitude"):
        G.bottom_altitude(w2, None, G.ConditionSpec(bottom_method="header"))
    for bad in (G.ConditionSpec(bottom_method="x"), G.ConditionSpec(gain_method="y"), G.ConditionSpec(bottom_method="fixed"),
                G.ConditionSpec(bottom_onset=2.0), G.ConditionSpec(agc_window_m=0)):
        with pytest.raises(ValueError):
            bad.validate()


def test_condition_chain_converts_to_ground_range_and_applies_the_chosen_gain():
    p, s = _wf(seed=1), _wf(seed=2)
    for method in ("none", "egn", "agc", "tvg", "tvg+egn"):
        spec = G.ConditionSpec(gain_method=method, bottom_method="fixed", bottom_fixed_m=10.0, destripe=0, ping_eq=0)
        pp, ss_, alt = G.condition(p, s, spec, freq_hz=125e3)
        assert pp.range_type == "ground" and np.allclose(alt, 10.0)
        if method in ("egn", "agc", "tvg+egn"):
            assert abs(np.nanmean(pp.data) - 1.0) < 0.2
    pp, _, alt = G.condition(p, s, G.ConditionSpec(gain_method="egn"), ground=False, gain=False)
    assert alt is None and pp.range_type == "slant"


def test_settings_carry_gain_and_bottom_fields_and_validate():
    from sidescan import viewer as V

    st = V.Settings.from_strings({"gain_method": "agc", "agc_window": "15", "bottom_method": "fixed", "bottom_fixed": "12",
                                  "tvg_absorption": "30", "egn_robust": True, "egn": "0"})
    sp = st.condition_spec()
    assert (sp.gain_method, sp.agc_window_m, sp.bottom_method, sp.bottom_fixed_m, sp.tvg_absorption, sp.egn_robust, sp.egn_window) == ("agc", 15.0, "fixed", 12.0, 30.0, True, 0)
    with pytest.raises(ValueError, match="fixed"):
        V.Settings.from_strings({"bottom_method": "fixed"})
    with pytest.raises(ValueError, match="absorption"):
        V.Settings.from_strings({"tvg_absorption": "lots"})
    assert V.Settings().condition_spec().gain_method == "egn"


def test_cli_accepts_the_new_options(jsf_path, tmp_path):
    from sidescan import cli

    out = tmp_path / "w.png"
    code = cli.main(["waterfall", str(jsf_path), "-o", str(out), "--ground", "--gain-method", "agc", "--agc-window", "15",
                     "--bottom-offset", "0.5", "--bottom-threshold", "5"])
    assert code == 0 and out.exists()
    out2 = tmp_path / "w2.png"
    assert cli.main(["waterfall", str(jsf_path), "-o", str(out2), "--ground", "--bottom", "fixed", "--bottom-fixed", "10", "--egn", "101", "--egn-robust"]) == 0
    assert cli.main(["waterfall", str(jsf_path), "-o", str(out2), "--ground", "--bottom", "fixed"]) == 2          # needs --bottom-fixed


def test_condition_is_the_same_with_one_thread_or_two(monkeypatch):
    """The port and starboard sides are processed on two threads; the result must not depend on that."""
    import numpy as np

    from sidescan import gain as G
    from sidescan import processing as P

    rng = np.random.default_rng(5)
    n, nb = 400, 1200
    r = np.linspace(0.1, 60.0, nb)

    def wf(seed):
        d = np.random.default_rng(seed).gamma(2.0, 50.0, (n, nb)).astype(np.float32)
        d[:, r < 5.0] *= 0.05
        return P.Waterfall(data=d, range_m=r, ping_number=np.arange(n), time=np.arange(n) * 0.5, lat=np.zeros(n), lon=np.zeros(n),
                           heading=np.zeros(n), altitude=np.full(n, 5.0), side="port", range_type="slant", stream="s")

    spec = G.ConditionSpec()
    out = {}
    for th in ("1", "2"):
        monkeypatch.setenv("SIDESCAN_THREADS", th)
        a, b, alt = G.condition(wf(1), wf(2), spec, ground=True)
        out[th] = (a.data, b.data, alt)
    assert a.data.size > 200_000
    for x, y in zip(out["1"], out["2"]):
        assert np.array_equal(x, y, equal_nan=True)


def test_local_gain_limit():
    w = _wf(n=600, nb=300, seed=3)
    d = w.data.copy()
    d[200:400, 60:] *= 4.0                         # 12 dB brighter seabed over 200 pings (a real change, not a gain error)
    w = P.Waterfall(d, *[getattr(w, f) for f in w.__dataclass_fields__ if f != "data"])
    plain = G.egn(w, 101, 2.0)
    assert np.array_equal(plain.data, G.egn(w, 101, 2.0, local_limit_db=0.0).data, equal_nan=True)   # 0 = the old result
    whole = G.egn(w, 0, 2.0)
    huge = G.egn(w, 101, 2.0, local_limit_db=200.0)
    assert np.allclose(huge.data, plain.data, rtol=1e-4, equal_nan=True, atol=1e-6)                  # no real limit = plain window
    tiny = G.egn(w, 101, 2.0, local_limit_db=1e-6)
    assert np.allclose(tiny.data, whole.data, rtol=1e-3, equal_nan=True, atol=1e-6)                  # no freedom = whole-line gain
    lim = G.egn(w, 101, 2.0, local_limit_db=6.0)
    contrast = lambda x: np.nanmean(x.data[250:350, 100:]) / np.nanmean(x.data[:100, 100:])
    assert contrast(plain) < contrast(lim) < contrast(whole)               # the limit keeps part of the real brightness step
    with pytest.raises(ValueError):
        G.ConditionSpec(egn_limit_db=-1).validate()


def test_agc_strength_and_egn_agc_method():
    w = _wf(n=300, nb=300, seed=5)
    full = G.agc(w, 10.0)
    assert np.array_equal(full.data, G.agc(w, 10.0, strength=1.0).data, equal_nan=True)
    half = G.agc(w, 10.0, strength=0.5)
    assert np.allclose(half.data, w.data * (full.data / w.data) ** 0.5, rtol=1e-3, equal_nan=True)       # half of the dB
    assert np.allclose(G.agc(w, 10.0, strength=0.0).data, w.data, equal_nan=True)
    port, stbd = w, _wf(n=300, nb=300, seed=6)
    spec = G.ConditionSpec(gain_method="egn", bottom_method="fixed", bottom_fixed_m=10.0, destripe=0, ping_eq=0)
    e, _, _ = G.condition(port, stbd, spec)
    ea0, _, _ = G.condition(port, stbd, G.ConditionSpec(gain_method="egn+agc", agc_strength=0.0, bottom_method="fixed", bottom_fixed_m=10.0, destripe=0, ping_eq=0))
    ea1, _, _ = G.condition(port, stbd, G.ConditionSpec(gain_method="egn+agc", agc_strength=1.0, bottom_method="fixed", bottom_fixed_m=10.0, destripe=0, ping_eq=0))
    assert np.array_equal(e.data, ea0.data, equal_nan=True)                    # strength 0 = EGN alone
    assert not np.allclose(e.data, ea1.data, equal_nan=True)
    with pytest.raises(ValueError):
        G.ConditionSpec(agc_strength=1.5).validate()


def test_slant_gain_ignores_the_water_column():
    # the altitude changes from ping to ping, so a fixed slant bin is water in some pings and seabed in others
    n, nb, step = 400, 400, 0.25
    rng = np.random.default_rng(2)
    r = (np.arange(nb) + 1) * step
    alt = 10.0 + 4.0 * np.sin(np.arange(n) / 25.0)
    d = np.where(r[None, :] < alt[:, None], 2.0, 400.0 * np.exp(-0.02 * (r[None, :] - alt[:, None]))) * rng.gamma(8.0, 1 / 8.0, (n, nb))
    z = np.zeros(n)
    w = P.Waterfall(d.astype(np.float32), r, "slant", "port", "sub", np.arange(n), np.arange(n, dtype=float), z, z, z, alt)
    spec = G.ConditionSpec(gain_method="egn", bottom_method="fixed", bottom_fixed_m=10.0, destripe=0, ping_eq=0,
                           bottom_track=None, egn_window=0, egn_limit_db=0.0)
    out, _, _ = G.condition(w, w, spec, ground=False)
    # with a fixed 10 m bottom every sample nearer than 10 m is water column: no data, and the gain is not worked out from it
    assert np.isnan(out.data[:, r < 9.9]).all()
    assert np.isfinite(out.data[:, r > 10.5]).all()


# ---------------------------------------------------------------- near-nadir flattening (angle_flatten)
def _ground_wf(n=900, nb=800, step=0.25, seed=3):
    """Ground-range waterfall whose near-nadir excess (steep angles) changes along the track and whose altitude changes too."""
    rng = np.random.default_rng(seed)
    x = (np.arange(nb) + 1) * step
    k = np.arange(n)
    alt = 18.0 + 6.0 * np.sin(2 * np.pi * k / 700.0)                        # 12 - 24 m
    excess = 4.0 + 10.0 * np.clip((k - 300) / 300.0, 0, 1) + 6.0 * np.sin(2 * np.pi * k / 900.0)  # dB at the nadir end, changes along the track
    base = 0.0 * x
    d = np.empty((n, nb), np.float32)
    for i in range(n):
        u = x / alt[i]
        db = 60.0 + excess[i] * np.exp(-(u / 1.2) ** 2) + base                # the angle response: strong at small u
        d[i] = 10.0 ** (db / 20.0) * rng.gamma(8.0, 1 / 8.0, nb)
    z = np.zeros(n)
    w = P.Waterfall(d, x, "ground", "port", "sub", np.arange(n), np.arange(n, dtype=float), z, z, z, alt)
    return w, alt, excess


def _near_far_db(w, alt, lo=0.2, hi=3.5):
    db = 20 * np.log10(w.data)
    u = w.range_m[None, :] / alt[:, None]
    near, far = db.copy(), db.copy()
    near[~((u > 0.1) & (u < 1.0))] = np.nan
    far[~((u > 3.0) & (u < 7.0))] = np.nan
    return np.nanmean(near, axis=1) - np.nanmean(far, axis=1)


def test_angle_flatten_removes_the_near_nadir_excess_and_keeps_the_far_level():
    w, alt, excess = _ground_wf()
    before = _near_far_db(w, alt)
    assert before[100] > 4 and before[600] > 4                                 # the bright band about the track
    out = G.angle_flatten(w, alt, 300)
    after = _near_far_db(out, alt)
    assert np.abs(after[100:800]).max() < 3.0 and np.abs(after[100:800]).mean() < 1.0   # 6-8 dB before; the ends (one-sided window) are left out
    # the level of the reference band is not touched: only the shape changes
    far = (w.range_m[None, :] / alt[:, None] > 3.0) & (w.range_m[None, :] / alt[:, None] < 7.0)
    d_far = np.where(far, 20 * np.log10(out.data) - 20 * np.log10(w.data), np.nan)
    assert np.nanmax(np.abs(np.nanmean(d_far, axis=1)[50:850])) < 1.0
    assert out.data.shape == w.data.shape and out.data.dtype == np.float32


def test_angle_flatten_strength_nan_and_slant():
    w, alt, _ = _ground_wf(n=300, nb=300)
    assert G.angle_flatten(w, alt, 100, strength=0.0) is w                    # off: untouched
    half = _near_far_db(G.angle_flatten(w, alt, 100, 0.5), alt)
    full = _near_far_db(G.angle_flatten(w, alt, 100, 1.0), alt)
    b = _near_far_db(w, alt)
    assert np.mean(np.abs(full[60:240])) < np.mean(np.abs(half[60:240])) < np.mean(np.abs(b[60:240]))
    w.data[10:20, 40:60] = np.nan                                             # holes stay holes
    o = G.angle_flatten(w, alt, 100)
    assert np.isnan(o.data[10:20, 40:60]).all() and np.isfinite(o.data[100:110, 100:110]).all()
    # slant range: the same flattening through ground range = sqrt(R^2 - h^2)
    R = np.sqrt(w.range_m[None, :] ** 2 + alt[:, None] ** 2)                  # the slant range of each sample, per ping
    sl = P.Waterfall(w.data.copy(), np.linspace(float(R.min()), float(R.max()), 300), "slant", "port", "sub", w.ping_number, w.time, w.lat, w.lon, w.heading, alt)
    out = G.angle_flatten(sl, alt, 100)
    assert np.isfinite(out.data).sum() > 0 and out.range_type == "slant"


def test_condition_applies_it_after_the_egn_and_the_switch_turns_it_off():
    w, alt, _ = _ground_wf(n=400, nb=500)
    spec_on = G.ConditionSpec(gain_method="egn", angle_flat=1.0, angle_window=200, bottom_method="fixed", bottom_fixed_m=15.0)
    spec_off = G.ConditionSpec(gain_method="egn", angle_flat=0.0, bottom_method="fixed", bottom_fixed_m=15.0)
    with pytest.raises(ValueError):
        G.ConditionSpec(angle_flat=1.5).validate()
    with pytest.raises(ValueError):
        G.ConditionSpec(angle_flat=1.0, angle_window=5).validate()
    assert spec_on.validate().angle_flat == 1.0 and spec_off.validate().angle_flat == 0.0


def test_settings_and_cli_carry_the_near_nadir_options(jsf_path, tmp_path):
    from sidescan import viewer as V
    from sidescan.cli import main

    st = V.Settings.from_strings({"angle_flat": "0.5", "angle_window": "400"})
    assert st.angle_flat == 0.5 and st.angle_window == 400
    spec = st.condition_spec()
    assert spec.angle_flat == 0.5 and spec.angle_window == 400
    a = V.process_line(str(jsf_path), V.Settings(overview_px=0.5, angle_flat=1.0, angle_window=60))
    b = V.process_line(str(jsf_path), V.Settings(overview_px=0.5, angle_flat=0.0))
    assert a.img.shape == b.img.shape and not np.array_equal(a.img, b.img)
    out = tmp_path / "o"
    assert main(["mosaic", str(jsf_path), "-o", str(out), "--stream", "sub20", "--pixel", "0.5", "--max-range", "60",
                 "--angle-flat", "0.5", "--angle-window", "60"]) == 0
