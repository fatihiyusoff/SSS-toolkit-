"""The faster paths of the line loading: they must give what the full-resolution ones give (or a stated, small difference)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from sidescan import gain as G
from sidescan import processing as P
from sidescan import viewer as V

from test_gain import _wf


def test_decimate_range_averages_linear_amplitude_and_skips_nan():
    d = np.array([[1, 3, 5, 7, np.nan, np.nan, 2, 2]], np.float32)
    w = P.Waterfall(np.repeat(d, 3, axis=0), (np.arange(8) + 1) * 0.5, "ground", "port", "s", np.arange(3), np.arange(3.0),
                    np.zeros(3), np.zeros(3), np.zeros(3), np.full(3, 5.0))
    o = P.decimate_range(w, 2)
    assert o.data.shape == (3, 4) and np.allclose(o.data[0], [2, 6, np.nan, 2], equal_nan=True)
    assert o.range_step == pytest.approx(1.0) and o.range_m[0] == pytest.approx(0.75)
    assert P.decimate_range(w, 1) is w and P.decimate_range(w, 5) is w  # nothing to do / too few bins


def test_nanmedian0_equals_numpy():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(9, 30)).astype(np.float32)
    a[rng.random(a.shape) < 0.3] = np.nan
    a[:, 5] = np.nan
    a[:3, 6] = np.nan
    a[:, 7] = a[:, 7].mean()  # an even count and equal values
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = np.nanmedian(a, axis=0)
    assert np.allclose(G.nanmedian0(a), ref, equal_nan=True, atol=1e-5)


def test_reduced_egn_follows_the_full_resolution_one():
    w = _wf(n=300, nb=2400, step=0.02, bottom_m=3.0, seed=5)  # fine bins, so the 2 m smoothing spans 100 bins: the reduced path runs
    k = int(round(2.0 / w.range_step))
    assert k // G.EGN_BLOCKS_PER_SMOOTH >= 2
    fast = G.egn(w, 101, 2.0, local_limit_db=6.0).data
    old = G.EGN_BLOCKS_PER_SMOOTH
    try:
        G.EGN_BLOCKS_PER_SMOOTH = 10**6  # forces the full-resolution path
        full = G.egn(w, 101, 2.0, local_limit_db=6.0).data
    finally:
        G.EGN_BLOCKS_PER_SMOOTH = old
    assert np.isfinite(fast).sum() == np.isfinite(full).sum()
    sea = (w.range_m > 4.0) & (w.range_m < 30.0)  # the seabed; the water column (thrown away at the ground-range step) and the last metres differ more
    db = 20 * np.log10(np.maximum(fast[:, sea], 1e-6) / np.maximum(full[:, sea], 1e-6))
    assert np.abs(np.median(db)) < 0.02 and db.std() < 0.05 and np.abs(db).max() < 0.3


def test_bottom_detection_is_the_same_with_the_restricted_columns():
    w = _wf(n=160, nb=700, step=0.1, bottom_m=8.0, seed=2)
    p = P.detect_bottom(w)
    assert np.all(np.isfinite(p)) and np.abs(np.median(p) - 8.0) < 0.6


def test_condition_with_bin_m_averages_the_range_bins_and_keeps_the_level():
    p, s = _wf(n=200, nb=1600, step=0.05, seed=1, bottom_m=4.0), _wf(n=200, nb=1600, step=0.05, seed=2, bottom_m=4.0)
    spec = G.ConditionSpec(gain_method="egn", bottom_method="fixed", bottom_fixed_m=4.0, destripe=0, ping_eq=0)
    full, _, alt = G.condition(p, s, spec, freq_hz=125e3)
    fast, _, alt2 = G.condition(p, s, spec, freq_hz=125e3, bin_m=0.25)
    assert fast.data.shape[1] < full.data.shape[1] / 3 and np.allclose(alt, alt2)
    assert abs(np.nanmean(fast.data) - np.nanmean(full.data)) < 0.05
    assert abs(fast.range_step - 0.25) < 0.05
    none, _, _ = G.condition(p, s, spec, freq_hz=125e3, bin_m=None)
    assert none.data.shape == full.data.shape


def test_preview_bin_m_is_pixel_over_oversample_and_none_without_positions():
    lat = 3.0 + np.arange(50) * 2e-5
    pings = [NS(stream="s", lat=float(a), lon=101.6, max_range_m=75.0) for a in lat]
    st = V.Settings()
    b = V._preview_bin_m(pings, "s", st, None)
    assert b is not None and 0.25 / 1.5 - 1e-9 <= b < 2.0
    assert V._preview_bin_m([NS(stream="s", lat=0.0, lon=0.0, max_range_m=75.0)] * 5, "s", st, None) is None
    assert V._preview_bin_m([], "s", st, None) is None


def test_fast_preview_setting_and_the_cache_key():
    assert V.Settings().fast_preview is True
    assert V.Settings.from_strings({"fast_preview": False}).fast_preview is False
    assert V.Settings.from_strings({}).fast_preview is True


def test_fast_and_full_quicklooks_agree(jsf_path):
    a = V.process_line(str(jsf_path), V.Settings(fast_preview=True))
    b = V.process_line(str(jsf_path), V.Settings(fast_preview=False))
    assert a.img.shape[0] > 0 and b.img.shape[0] > 0
    if a.img.shape == b.img.shape:
        ai, bi = np.asarray(a.img), np.asarray(b.img)
        both = (ai > 0) & (bi > 0)
        assert np.corrcoef(ai[both].astype(float), bi[both].astype(float))[0, 1] > 0.8
    assert abs(a.pixel_m - b.pixel_m) < 1e-9
