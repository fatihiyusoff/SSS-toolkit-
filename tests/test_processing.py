import numpy as np
import pytest

import sidescan
import sidescan as ss
from dataclasses import replace
import synth
from sidescan import (
    build_waterfalls,
    combine,
    estimate_altitude,
    gain_normalize,
    slant_to_ground,
    to_image,
)


@pytest.fixture(scope="module")
def waterfalls(jsf_path):
    pings = list(sidescan.read_pings(jsf_path))
    return build_waterfalls(pings, stream="sub20")


def test_default_stream_choice_and_errors(jsf_path):
    pings = list(sidescan.read_pings(jsf_path))
    port, stbd = build_waterfalls(pings)  # tie -> sorted first
    assert port.stream == "sub20"
    with pytest.raises(ValueError):
        build_waterfalls(pings, stream="nope")


def test_waterfall_matches_source(waterfalls, scene20):
    port, stbd = waterfalls
    assert port.data.shape == (240, 1500) == stbd.data.shape
    np.testing.assert_array_equal(port.data, scene20["port_ref"])
    np.testing.assert_array_equal(stbd.data, scene20["stbd_ref"])
    np.testing.assert_array_equal(port.ping_number, np.arange(1, 241))
    assert port.range_m[1] - port.range_m[0] == pytest.approx(scene20["step"], rel=1e-4)


def test_offset_stream_is_placed_on_common_grid(jsf_path, scene21):
    port, _ = build_waterfalls(list(sidescan.read_pings(jsf_path)), stream="sub21")
    assert port.range_m[0] == pytest.approx(100 * scene21["step"], rel=1e-4)
    np.testing.assert_array_equal(port.data[10], scene21["port_ref"][10])


def test_stride_and_max_pings(jsf_path):
    port, _ = build_waterfalls(list(sidescan.read_pings(jsf_path)), stream="sub20", stride=4, max_pings=20)
    assert port.n_pings == 20 and port.ping_number[1] == 5


def test_resampling_when_range_changes(scene20):
    # a ping whose range step differs from the rest must be interpolated onto the common grid
    from sidescan.model import Ping

    pings = []
    for pn in (1, 2):
        step = scene20["step"] * (1.0 if pn == 1 else 2.0)
        n = 1500 if pn == 1 else 750
        for side in ("port", "stbd"):
            pings.append(Ping(pn, side, "s", 0.0, np.linspace(1, 2, n, dtype=np.float32), 0.0, step))
    port, _ = build_waterfalls(pings, step_m=scene20["step"])
    assert port.n_bins == 1500
    assert port.data[0, 700] == pytest.approx(1 + 700 / 1499, rel=1e-5)  # native step: copied
    assert port.data[1, 700] == pytest.approx(1 + 350 / 749, rel=1e-5)  # double step: interpolated
    assert np.isnan(port.data[1, 1499])  # beyond that ping's last sample


def test_bottom_pick_matches_truth_with_and_without_header_prior(waterfalls, scene20):
    port, stbd = waterfalls
    for use_header in (True, False):
        alt = estimate_altitude(port, stbd, use_header=use_header)
        err = np.abs(alt - scene20["alt"])
        assert np.median(err) < 0.2, (use_header, np.median(err))
        assert np.percentile(err, 95) < 0.5, (use_header, np.percentile(err, 95))


def test_ground_range_places_object_correctly(waterfalls, scene20):
    port, stbd = waterfalls
    alt = estimate_altitude(port, stbd)
    g = slant_to_ground(stbd, alt)
    assert g.range_type == "ground" and g.range_m[0] == 0.0
    assert g.range_m[-1] == pytest.approx(np.sqrt(75.0**2 - np.median(alt) ** 2), abs=0.2)
    rows = slice(synth.OBJ_PING, synth.OBJ_PING + 4)
    band = (g.range_m > 20)
    prof = np.nanmean(g.data[rows][:, band], axis=0)
    peak = g.range_m[band][np.nanargmax(prof)]
    assert 29.0 <= peak <= 31.0, peak
    # shadow beyond the object is much darker than the same ground range on other pings
    sh = (g.range_m > 31.5) & (g.range_m < 35.0)
    ratio = np.nanmean(g.data[rows][:, sh]) / np.nanmean(g.data[:100][:, sh])
    assert ratio < 0.3, ratio


def test_gain_normalization_flattens_range_trend(waterfalls):
    port, stbd = waterfalls
    alt = estimate_altitude(port, stbd)
    g = slant_to_ground(stbd, alt)
    near, far = (g.range_m > 5) & (g.range_m < 15), (g.range_m > 50) & (g.range_m < 60)
    before = np.nanmean(g.data[:, near]) / np.nanmean(g.data[:, far])
    assert before > 3
    n = gain_normalize(g, 101)
    after = np.nanmean(n.data[:, near]) / np.nanmean(n.data[:, far])
    assert 0.7 < after < 1.4, after


def test_combine_and_image(waterfalls):
    port, stbd = waterfalls
    sw = combine(port, stbd)
    assert sw.side == "swath" and sw.data.shape == (240, 3000)
    assert sw.range_m[0] < 0 < sw.range_m[-1]
    np.testing.assert_array_equal(sw.data[:, 1500:], stbd.data)
    np.testing.assert_array_equal(sw.data[:, :1500], port.data[:, ::-1])
    img = to_image(sw)
    assert img.dtype == np.uint8 and img.shape == sw.data.shape and img.max() > 200
    with pytest.raises(ValueError):
        combine(port, slant_to_ground(stbd, np.full(240, 10.0)))


def test_track_distance(jsf_path):
    pings = [p for p in sidescan.read_pings(jsf_path) if p.stream == "sub20" and p.side == "port"]
    d = sidescan.track_distance_m(np.array([p.lat for p in pings]), np.array([p.lon for p in pings]))
    assert d[-1] == pytest.approx(synth.SPEED * synth.PING_DT * 239, rel=0.01)


def test_equalize_ping_gain_removes_stripes(waterfalls):
    port, stbd = waterfalls
    alt = estimate_altitude(port, stbd)
    g = slant_to_ground(stbd, alt)
    rng = np.random.default_rng(0)
    jitter_db = rng.normal(0, 3.0, g.n_pings)
    from dataclasses import replace
    striped = replace(g, data=(g.data * 10 ** (jitter_db / 20)[:, None]).astype(np.float32))

    def row_jitter(w):
        with np.errstate(all="ignore"):
            m = np.nanmean(20 * np.log10(w.data), axis=1)
        from scipy.ndimage import median_filter
        return np.std(m - median_filter(m, 31, mode="nearest"))

    assert row_jitter(striped) > 2.0
    assert row_jitter(sidescan.equalize_ping_gain(striped, 31)) < 0.5


# ------------------------------------------------------------------ destripe
def _stripy_waterfall(seed=0, n=500, nb=1000, step=0.1, stripes=True):
    """Speckle background x range-dependent ping stripes (strong near range) + a compact bright target."""
    rng = np.random.default_rng(seed)
    r = (np.arange(nb) + 0.5) * step
    base = rng.rayleigh(1.0, (n, nb)).astype(np.float32)
    amp = rng.normal(0, 2.5, n)
    amp = np.convolve(amp, np.ones(3) / 3, mode="same")  # stripes ~ a few pings wide
    prof = np.exp(-r / 25.0)  # strong near, weak far
    db = amp[:, None] * prof[None, :] if stripes else np.zeros((n, nb))
    d = base * (10.0 ** (db / 20.0)).astype(np.float32)
    target = (slice(240, 246), slice(400, 430))  # 6 pings x 3 m at 40 m range
    d[target] *= 4.0  # +12 dB
    wf = ss.Waterfall(data=d, range_m=r, range_type="ground", side="stbd", stream="t", ping_number=np.arange(n),
                      time=np.arange(n) * 0.3, lat=np.full(n, 3.0), lon=np.full(n, 101.0), heading=np.zeros(n),
                      altitude=np.full(n, 20.0))
    return wf, target, r


def _stripe_std(wf, lo, hi):
    from scipy.ndimage import median_filter

    m = (wf.range_m >= lo) & (wf.range_m < hi)
    x = 20 * np.log10(np.mean(wf.data[:, m], axis=1))
    return float((x - median_filter(x, 61, mode="nearest")).std())


def test_destripe_removes_range_dependent_stripes_and_keeps_targets():
    wf, tgt, r = _stripy_waterfall()
    clean, _, _ = _stripy_waterfall(stripes=False)
    out = ss.destripe(wf, 61)
    assert out.data.shape == wf.data.shape and out.data.dtype == np.float32
    for lo, hi in ((5, 15), (15, 30)):
        # down to (about) the speckle noise floor measured on stripe-free data
        assert _stripe_std(out, lo, hi) < 1.35 * _stripe_std(clean, lo, hi) + 0.05
    assert _stripe_std(out, 5, 15) < 0.5 * _stripe_std(wf, 5, 15)
    # target contrast (dB above the surrounding background) survives
    def contrast(w):
        t = 20 * np.log10(np.mean(w.data[tgt]))
        bg = 20 * np.log10(np.mean(w.data[200:280, 380:450]))
        return t - bg
    assert contrast(out) > 0.85 * contrast(clean)
    # untouched where there is nothing to correct: stripe-free data barely changes
    same = ss.destripe(clean, 61)
    assert np.median(np.abs(20 * np.log10(same.data / clean.data))) < 0.6


def test_destripe_handles_gaps_and_short_input():
    wf, _, _ = _stripy_waterfall(n=40, nb=200)
    d = wf.data.copy()
    d[:, :30] = np.nan  # nadir gap
    d[10:14] = np.nan  # dropped pings
    out = ss.destripe(replace(wf, data=d), 31)
    assert np.isnan(out.data[10:14]).all() and np.isnan(out.data[:, :30]).all()
    assert np.isfinite(out.data[:, 40:]).sum() > 0
    tiny = replace(wf, data=wf.data[:3])
    assert ss.destripe(tiny, 31) is tiny  # too short: returned unchanged
