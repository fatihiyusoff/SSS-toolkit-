"""Sub-bottom data layer tests (container, SEG-Y glue, JSF adapter, processing).

The JSF file used here is assembled in this test from the header positions that ``sidescan/jsf.py`` reads; it proves the
adapter agrees with that reader, not that real EdgeTech sub-bottom files look like this. See docs/sbp.md.
"""
import struct

import numpy as np
import pytest

from sidescan import geodesy, sbp, segy
from sidescan.sbp import SbpError, SbpTraces

DT = 50e-6  # 50 microseconds -> 20 kHz sampling


def ricker(n, f_hz, dt=DT):
    t = (np.arange(n) - n // 2) * dt
    a = (np.pi * f_hz * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def synth_section(n_traces=120, n_samples=1600, *, seed=0, noise=0.02, delay_s=0.0, multiple=True):
    """A profile with a sloping seabed (strong), a weaker layer 4 ms below, a multiple at twice the time, and noise.
    Returns (SbpTraces with the raw oscillating signal, true seabed TWT per trace in seconds)."""
    rng = np.random.default_rng(seed)
    data = rng.normal(0, noise, (n_traces, n_samples))
    wavelet = ricker(61, 3000.0)
    seabed = 0.030 + 0.006 * np.sin(np.linspace(0, 2.5, n_traces)) + 0.00004 * np.arange(n_traces)  # seconds
    for i in range(n_traces):
        events = [(seabed[i], 1.0), (seabed[i] + 0.004, 0.35)]
        if multiple:
            events.append((2 * seabed[i], 0.6))
        for t, a in events:
            k = int(round((t - delay_s) / DT))
            lo = k - 30
            if 0 <= lo and k + 31 <= n_samples:
                data[i, lo : k + 31] += a * wavelet
    tr = SbpTraces(data=data.astype(np.float32), sample_interval_s=DT, delay_s=delay_s, is_envelope=False)
    return tr, seabed


# --------------------------------------------------------------------------------------------
# container
# --------------------------------------------------------------------------------------------
def test_container_validation_and_defaults():
    tr = SbpTraces(data=np.zeros((3, 10)), sample_interval_s=1e-4, delay_s=[0.0, 0.001, 0.002])
    assert tr.data.dtype == np.float32 and tr.n_traces == 3 and tr.max_samples == 10
    assert np.all(tr.n_samples == 10) and np.isnan(tr.time).all() and tr.coord_kind == "none"
    assert tr.end_s[1] == pytest.approx(0.001 + 9e-4)
    assert tr.twt(2)[0] == pytest.approx(0.002) and tr.twt(2).size == 10
    with pytest.raises(SbpError):
        SbpTraces(data=np.zeros(10), sample_interval_s=1e-4, delay_s=0)
    with pytest.raises(SbpError):
        SbpTraces(data=np.zeros((3, 4)), sample_interval_s=[1e-4, 1e-4], delay_s=0)
    with pytest.raises(SbpError):
        SbpTraces(data=np.zeros((3, 4)), sample_interval_s=0.0, delay_s=0)
    with pytest.raises(SbpError):
        SbpTraces(data=np.zeros((3, 4)), sample_interval_s=1e-4, delay_s=0, aux={"a": np.zeros(2)})


def test_subset_concatenate_with_data():
    d = np.arange(5 * 8, dtype=np.float32).reshape(5, 8)
    d[1, 5:] = np.nan
    tr = SbpTraces(data=d, sample_interval_s=1e-4, delay_s=np.arange(5) * 1e-3, n_samples=[8, 5, 8, 8, 8], x=np.arange(5.0), y=np.zeros(5),
                   coord_kind="projected", aux={"h": np.arange(5)}, trace_index=np.arange(5) + 100)
    s = tr.subset(slice(1, 4))
    assert s.n_traces == 3 and s.trace_index[0] == 101 and s.aux["h"][2] == 3 and s.max_samples == 8
    s2 = tr.subset([1])
    assert s2.max_samples == 5 and s2.data.shape == (1, 5)
    both = SbpTraces.concatenate([tr.subset(slice(0, 2)), tr.subset(slice(2, 5))])
    assert np.array_equal(both.data, tr.data, equal_nan=True) and np.array_equal(both.n_samples, tr.n_samples)
    assert both.coord_kind == "projected" and np.array_equal(both.aux["h"], tr.aux["h"])
    w = tr.with_data(np.ones_like(tr.data), is_envelope=True)
    assert w.is_envelope and not tr.is_envelope
    with pytest.raises(SbpError):
        tr.with_data(np.ones((2, 2)))


def test_along_track_distance_matches_geodesy():
    lat = 3.0 + np.linspace(0, 0.02, 50)
    lon = 103.0 + np.linspace(0, 0.03, 50)
    got = sbp.along_track_m(lon, lat, "geographic")
    ref = geodesy.cumulative_distance(lat, lon)
    assert got[0] == 0 and abs(got[-1] - ref[-1]) / ref[-1] < 2e-4
    # a trace without a position gets an interpolated distance
    lat2, lon2 = lat.copy(), lon.copy()
    lat2[10] = lon2[10] = np.nan
    d2 = sbp.along_track_m(lon2, lat2, "geographic")
    assert np.isfinite(d2).all() and abs(d2[10] - got[10]) < 0.5
    assert sbp.along_track_m(np.array([1.0]), np.array([1.0]), "geographic") is None
    assert sbp.along_track_m(lon, lat, "unknown") is None
    xy = sbp.along_track_m(np.array([0.0, 3.0, 3.0]), np.array([0.0, 4.0, 4.0]), "projected")
    assert list(xy) == [0.0, 5.0, 5.0]


# --------------------------------------------------------------------------------------------
# processing
# --------------------------------------------------------------------------------------------
def test_envelope_of_a_burst():
    n = 2000
    t = np.arange(n) * DT
    amp = np.exp(-(((t - 0.05) / 0.01) ** 2))
    sig = amp * np.sin(2 * np.pi * 4000 * t) + 0.5  # DC offset on purpose
    tr = SbpTraces(data=sig[None, :], sample_interval_s=DT, delay_s=0)
    env = sbp.envelope(tr)
    assert env.is_envelope and (env.data >= 0).all()
    mid = slice(900, 1100)  # near the burst peak
    assert np.allclose(env.data[0, mid], amp[mid], atol=0.03)
    assert env.data[0, :100].max() < 0.02  # DC removed: nothing left far from the burst
    assert sbp.envelope(env) is env
    # input untouched
    assert not tr.is_envelope and tr.data[0, 0] == pytest.approx(0.5)


def test_envelope_keeps_nan_padding():
    d = np.random.default_rng(1).normal(size=(2, 100)).astype(np.float32)
    d[1, 60:] = np.nan
    tr = SbpTraces(data=d, sample_interval_s=1e-4, delay_s=0, n_samples=[100, 60])
    env = sbp.envelope(tr)
    assert np.isnan(env.data[1, 60:]).all() and np.isfinite(env.data[1, :60]).all() and np.isfinite(env.data[0]).all()


def test_tvg_known_gain():
    tr = SbpTraces(data=np.ones((2, 101)), sample_interval_s=1e-3, delay_s=[0.0, 0.05], is_envelope=True)
    out = sbp.tvg(tr, exponent=1.0, t_ref_s=0.010)
    # trace 0: t = k ms; gain = max(t, 10 ms)/10 ms
    assert out.data[0, 5] == pytest.approx(1.0) and out.data[0, 20] == pytest.approx(2.0) and out.data[0, 100] == pytest.approx(10.0)
    assert out.data[1, 0] == pytest.approx(5.0)  # t = 50 ms, delay counts
    out2 = sbp.tvg(tr, exponent=0.0, db_per_s=200.0, t_ref_s=0.010)  # +20 dB per 100 ms
    assert out2.data[0, 100] == pytest.approx(10 ** (200.0 * 0.090 / 20.0), rel=1e-5)
    capped = sbp.tvg(tr, exponent=2.0, t_ref_s=0.001, max_gain_db=20.0)
    assert capped.data.max() == pytest.approx(10.0, rel=1e-5)
    assert tr.data.max() == 1.0  # input untouched
    with pytest.raises(SbpError):
        sbp.tvg(tr, t_ref_s=0)


def test_agc_levels_a_step_in_amplitude():
    n = 4000
    t = np.arange(n) * DT
    sig = np.sin(2 * np.pi * 3000 * t) * np.where(t < 0.1, 1.0, 0.05)
    tr = SbpTraces(data=sig[None, :], sample_interval_s=DT, delay_s=0)
    out = sbp.agc(tr, window_s=0.01)
    a = np.sqrt(np.mean(out.data[0, 500:1500] ** 2))
    b = np.sqrt(np.mean(out.data[0, 2500:3500] ** 2))
    assert 0.7 < a / b < 1.3
    assert np.isfinite(out.data).all()
    # the boost is capped: with a 6 dB cap the quiet part cannot come up by more than about x2 relative to its floor
    capped = sbp.agc(tr, window_s=0.01, max_gain_db=6.0)
    assert np.sqrt(np.mean(capped.data[0, 2500:3500] ** 2)) < 0.4 * np.sqrt(np.mean(capped.data[0, 500:1500] ** 2))
    zero = SbpTraces(data=np.zeros((2, 50)), sample_interval_s=1e-4, delay_s=0)
    assert np.all(sbp.agc(zero).data == 0)
    with pytest.raises(SbpError):
        sbp.agc(tr, window_s=0)


def test_depth_time_conversion():
    assert sbp.twt_to_depth(0.1, 1500.0) == pytest.approx(75.0)
    assert sbp.twt_to_depth(0.1, 1480.0, reference_depth_m=3.0) == pytest.approx(77.0)
    assert sbp.depth_to_twt(sbp.twt_to_depth(0.123, 1520.0, 2.0), 1520.0, 2.0) == pytest.approx(0.123)
    assert np.allclose(sbp.twt_to_depth(np.array([0.0, 0.2]), 1500.0), [0.0, 150.0])
    with pytest.raises(SbpError):
        sbp.twt_to_depth(0.1, 0.0)


def test_resample_shift_and_interpolation():
    d = np.arange(10, dtype=np.float32)[None, :].repeat(2, axis=0)
    tr = SbpTraces(data=d, sample_interval_s=[1e-3, 1e-3], delay_s=[0.0, 0.003])
    g = sbp.resample_to_grid(tr, 0.0, 14, 1e-3)
    assert np.array_equal(g[0, :10], d[0]) and np.isnan(g[0, 10:]).all()
    assert np.isnan(g[1, :3]).all() and np.array_equal(g[1, 3:13], d[1]) and np.isnan(g[1, 13])
    # half-sample offset -> linear interpolation
    g2 = sbp.resample_to_grid(tr.subset([0]), 0.0005, 5, 1e-3)
    assert np.allclose(g2[0], [0.5, 1.5, 2.5, 3.5, 4.5])
    # different sample interval
    tr2 = SbpTraces(data=np.arange(10, dtype=np.float32)[None], sample_interval_s=2e-3, delay_s=0)
    g3 = sbp.resample_to_grid(tr2, 0.0, 6, 1e-3)
    assert np.allclose(g3[0], [0, 0.5, 1, 1.5, 2, 2.5])


def test_pick_seabed_follows_the_strongest_reflector():
    tr, truth = synth_section()
    pick = sbp.pick_seabed(tr, min_twt_s=0.005, max_twt_s=0.100)
    err = np.abs(pick.twt_s - truth)
    assert np.median(err) < 1.5 * DT and np.percentile(err, 95) < 3 * DT
    assert np.nanmin(pick.quality) > 0.5
    assert pick.depth_m(1500.0)[0] == pytest.approx(truth[0] * 750.0, abs=0.1)


def test_pick_ignores_isolated_stronger_deeper_event_and_early_pulse():
    tr, truth = synth_section(seed=2)
    d = tr.data.copy()
    wavelet = ricker(61, 3000.0)
    for i in (20, 21, 70):  # deeper reflector louder than the seabed in three traces
        k = int(round((truth[i] + 0.012) / DT))
        d[i, k - 30 : k + 31] += 2.0 * wavelet
    for i in range(d.shape[0]):  # direct pulse at 2 ms, louder than everything
        d[i, 20:81] += 5.0 * wavelet
    tr2 = tr.with_data(d)
    pick = sbp.pick_seabed(tr2, min_twt_s=0.008, max_twt_s=0.100)
    assert np.all(np.abs(pick.twt_s - truth) < 4 * DT)
    # without the window the direct pulse wins everywhere: that is what min_twt_s is for
    wrong = sbp.pick_seabed(tr2)
    assert np.median(wrong.twt_s) < 0.004


def test_pick_with_different_delays_and_noise_only_trace():
    tr, truth = synth_section(n_traces=40, seed=3, multiple=False)
    shifts = np.where(np.arange(40) % 2 == 0, 0, 20)  # whole-sample delay offsets
    d = np.full_like(tr.data, np.nan)
    for i in range(40):
        s = shifts[i]
        d[i, : tr.max_samples - s] = tr.data[i, s:]
    tr2 = SbpTraces(data=d, sample_interval_s=DT, delay_s=shifts * DT, n_samples=tr.max_samples - shifts, is_envelope=False)
    pick = sbp.pick_seabed(tr2, min_twt_s=0.005, max_twt_s=0.1)
    assert np.all(np.abs(pick.twt_s - truth) < 3 * DT)
    # a trace with no energy at all does not break the path
    d2 = tr.data.copy()
    d2[10] = 0
    pick2 = sbp.pick_seabed(tr.with_data(d2), min_twt_s=0.005, max_twt_s=0.1)
    assert np.isfinite(pick2.twt_s).all() and abs(pick2.twt_s[11] - truth[11]) < 3 * DT


def test_pick_window_errors():
    tr, _ = synth_section(n_traces=5)
    with pytest.raises(SbpError):
        sbp.pick_seabed(tr, min_twt_s=0.5)


def test_make_image_basics_and_no_mutation():
    tr, truth = synth_section()
    before = tr.data.copy()
    im = sbp.make_image(tr, gain={}, agc_window_s=None)
    assert np.array_equal(tr.data, before) and not tr.is_envelope
    assert im.image.shape == (tr.max_samples, tr.n_traces) and im.image.dtype == np.float32
    assert im.image.min() >= 0 and im.image.max() <= 1 and np.isfinite(im.image).all() and im.valid.all()
    assert im.domain == "time" and im.rows[0] == 0 and im.rows[1] == pytest.approx(DT)
    assert (im.vmin_db, im.vmax_db) == (-45.0, 0.0)
    # the seabed shows as bright: the row of the brightest pixel is at the true time in most traces
    row = np.argmax(im.image[: int(0.05 / DT)], axis=0)
    assert np.median(np.abs(im.rows[row] - truth)) < 6 * DT
    l, r, b, t = im.extent
    assert (l, r) == (0.0, 119.0) and t < b and t == pytest.approx(-DT / 2)
    assert np.array_equal(im.overlay(sbp.SeabedPick(truth, truth, truth)), truth)


def test_make_image_depth_domain_pooling_and_window():
    tr, truth = synth_section(n_traces=100)
    im = sbp.make_image(tr, domain="depth", velocity=1500.0, reference_depth_m=2.0, t_start_s=0.02, t_end_s=0.08, max_columns=25, max_rows=100)
    assert im.image.shape[1] == 25 and im.image.shape[0] <= 100
    top = 2.0 + 0.02 * 750.0  # rows are pooled in groups, so the first row is the centre of its group
    assert top <= im.rows[0] < top + 2.0 and im.rows[-1] < 2.0 + 0.08 * 750.0 + 1e-6 and np.all(np.diff(im.rows) > 0)
    assert np.allclose(im.trace_pos[:2], [1.5, 5.5])
    assert im.overlay(sbp.SeabedPick(np.array([0.04]), np.array([1.0]), np.array([1.0])))[0] == pytest.approx(2.0 + 30.0)
    lin = sbp.make_image(tr, db=False)
    assert lin.vmin_db is None and 0 <= lin.image.min() and lin.image.max() <= 1.0
    with pytest.raises(SbpError):
        sbp.make_image(tr, domain="feet")
    with pytest.raises(SbpError):
        sbp.make_image(tr, t_start_s=0.5, t_end_s=0.6)
    with pytest.raises(SbpError):
        sbp.make_image(tr, max_bytes=1000)


def test_make_image_aligns_traces_with_different_delays():
    n = 200
    ev = np.zeros((2, n), np.float32)
    ev[0, 100] = 1.0  # trace 0: delay 0 -> event at 100 samples
    ev[1, 60] = 1.0   # trace 1: delay 40 samples -> same absolute time
    tr = SbpTraces(data=ev, sample_interval_s=1e-4, delay_s=[0.0, 40e-4], is_envelope=True)
    im = sbp.make_image(tr, db=False, clip_percentile=100)
    assert np.argmax(im.image[:, 0]) == 100 and np.argmax(im.image[:, 1]) == 100
    assert not im.valid[:40, 1].any() and im.valid[40:, 1].any()  # nothing recorded before the delay


# --------------------------------------------------------------------------------------------
# SEG-Y glue
# --------------------------------------------------------------------------------------------
def _geo_traces(n=30, m=200):
    rng = np.random.default_rng(5)
    return SbpTraces(
        data=rng.normal(0, 100, (n, m)).astype(np.float32), sample_interval_s=40e-6, delay_s=np.linspace(0.0, 0.0125, n),
        time=1_750_000_000.0 + np.arange(n), x=103.0 + 1e-4 * np.arange(n), y=3.5 + 5e-5 * np.arange(n), coord_kind="geographic",
        water_depth_m=np.linspace(40, 45, n),
    )


@pytest.mark.parametrize("order", [">", "<"])
@pytest.mark.parametrize("fmt", [1, 5, 3])
def test_segy_container_round_trip(tmp_path, fmt, order):
    tr = _geo_traces()
    tr.data = np.rint(tr.data)  # exactly representable in int16 and IBM
    p = tmp_path / "line.sgy"
    assert sbp.to_segy(tr, p, sample_format=fmt, byte_order=order, text_lines=["C 1 SBP TEST"]) == 30
    back = sbp.read_segy(p)
    assert back.n_traces == 30 and back.max_samples == 200 and back.coord_kind == "geographic"
    assert np.allclose(back.data, tr.data, atol=0 if fmt == 3 else 2.0 ** -20 * 400)
    assert np.allclose(back.sample_interval_s, 40e-6)
    assert np.allclose(back.delay_s, tr.delay_s, atol=1e-6)
    assert np.allclose(back.x, tr.x, atol=1e-6) and np.allclose(back.y, tr.y, atol=1e-6)
    assert np.array_equal(back.time, tr.time)
    assert np.allclose(back.water_depth_m, tr.water_depth_m, atol=0.006)
    assert back.meta["byte_order"] == order and not back.is_envelope
    assert "SBP TEST" in back.meta["textual_header"]


def test_segy_step_range_blocks_and_memory_guard(tmp_path):
    tr = _geo_traces(n=100)
    p = tmp_path / "l.sgy"
    sbp.to_segy(tr, p)
    sub = sbp.read_segy(p, 10, 90, 7)
    assert list(sub.trace_index) == list(range(10, 90, 7))
    assert np.allclose(sub.data, tr.data[10:90:7])
    blocks = list(sbp.iter_segy(p, block_traces=16, step=3))
    assert len(blocks) > 1
    cat = SbpTraces.concatenate(blocks)
    assert list(cat.trace_index) == list(range(0, 100, 3))
    assert np.allclose(cat.data, tr.data[::3])
    with pytest.raises(SbpError, match="step"):
        sbp.read_segy(p, max_bytes=1000)
    with pytest.raises(SbpError):
        sbp.read_segy(p, 50, 50)


def test_segy_envelope_guess_and_override(tmp_path):
    env = SbpTraces(data=np.abs(np.random.default_rng(1).normal(0, 1, (10, 64))) + 0.1, sample_interval_s=1e-4, delay_s=0, is_envelope=True)
    p = tmp_path / "e.sgy"
    sbp.to_segy(env, p)
    assert sbp.read_segy(p).is_envelope
    assert not sbp.read_segy(p, is_envelope=False).is_envelope
    raw = SbpTraces(data=np.random.default_rng(1).normal(0, 1, (10, 64)), sample_interval_s=1e-4, delay_s=0)
    sbp.to_segy(raw, p)
    assert not sbp.read_segy(p).is_envelope


def test_segy_variable_length_and_projected(tmp_path):
    rng = np.random.default_rng(6)
    lens = [50, 80, 60]
    d = np.full((3, 80), np.nan, np.float32)
    for i, k in enumerate(lens):
        d[i, :k] = rng.normal(0, 1, k)
    tr = SbpTraces(data=d, sample_interval_s=1e-4, delay_s=[0.0, 0.001, 0.002], n_samples=lens, x=[500000.0, 500001.5, 500003.0],
                   y=[345000.0] * 3, coord_kind="projected")
    p = tmp_path / "v.sgy"
    sbp.to_segy(tr, p)
    back = sbp.read_segy(p)
    assert list(back.n_samples) == lens and back.coord_kind == "projected"
    assert np.allclose(back.x, tr.x, atol=0.006) and np.allclose(back.y, tr.y, atol=0.006)
    assert np.allclose(back.data, tr.data, equal_nan=True)


def test_segy_sample_interval_rounding_warns_and_rev2_keeps(tmp_path, caplog):
    tr = _geo_traces(n=4)
    tr.sample_interval_s[:] = 41.5e-6
    p = tmp_path / "r.sgy"
    with caplog.at_level("WARNING", logger="sidescan.sbp"):
        sbp.to_segy(tr, p)
    assert any("whole microsecond" in r.message for r in caplog.records)
    sbp.to_segy(tr, p, revision=(2, 0))
    assert sbp.read_segy(p).sample_interval_s[0] == pytest.approx(41.5e-6)


# --------------------------------------------------------------------------------------------
# JSF adapter (header positions as sidescan/jsf.py reads them)
# --------------------------------------------------------------------------------------------
def _jsf_msg(mtype, subsystem, channel, body):
    return struct.pack("<HBBHBBBBHi", 0x1601, 13, 0, mtype, 2, subsystem, channel, 0, 0, len(body)) + body


def _jsf_body(samples, *, t, start_depth, ping, fmt=0, dt_ns=50_000, weighting=0, lat=3.5, lon=103.0, sound_speed=1500.0, alt_mm=12_000):
    h = bytearray(240)
    struct.pack_into("<i", h, 0, int(t))
    struct.pack_into("<I", h, 4, start_depth)
    struct.pack_into("<I", h, 8, ping)
    struct.pack_into("<H", h, 30, 0x1)  # position valid
    struct.pack_into("<h", h, 34, fmt)
    struct.pack_into("<i", h, 80, int(round(lon * 60 * 10000)))
    struct.pack_into("<i", h, 84, int(round(lat * 60 * 10000)))
    struct.pack_into("<h", h, 88, 2)
    n = len(samples) // (2 if fmt in (1, 9) else 1)
    struct.pack_into("<H", h, 114, n)
    struct.pack_into("<I", h, 116, dt_ns)
    struct.pack_into("<i", h, 144, alt_mm)
    struct.pack_into("<f", h, 148, sound_speed)
    struct.pack_into("<h", h, 168, weighting)
    dtype = "<u2" if fmt == 0 else "<i2"
    return bytes(h) + np.asarray(samples).astype(dtype).tobytes()


@pytest.fixture
def jsf_sbp(tmp_path):
    out = bytearray()
    truth = []
    for k in range(12):
        t = 1_750_000_000 + k
        if k % 3 == 0:  # a side scan message in the same file must be ignored by the sub-bottom reader
            out += _jsf_msg(80, 20, 0, _jsf_body(np.full(30, 7), t=t, start_depth=0, ping=k))
        n = 100 + (10 if k == 5 else 0)
        s = (np.arange(n) * 3 + k) % 1000
        truth.append(s)
        out += _jsf_msg(80, 0, 0, _jsf_body(s, t=t, start_depth=200 + 4 * k, ping=k, lat=3.5 + 1e-4 * k, lon=103.0 + 2e-4 * k, weighting=2))
        out += _jsf_msg(2002, 0, 0, b"\0" * 12 + b"$GPGGA,*00")  # unrelated message
    p = tmp_path / "sbp.jsf"
    p.write_bytes(bytes(out))
    return p, truth


def test_read_jsf_subbottom(jsf_sbp):
    p, truth = jsf_sbp
    tr = sbp.read_jsf(p)
    assert tr.n_traces == 12 and tr.meta["format"] == "jsf" and tr.meta["subsystem"] == 0
    assert tr.is_envelope  # format 0
    assert np.allclose(tr.sample_interval_s, 50e-6)
    assert np.allclose(tr.delay_s, (200 + 4 * np.arange(12)) * 50e-6)  # start depth is in samples
    assert list(tr.n_samples) == [100] * 5 + [110] + [100] * 6 and tr.max_samples == 110
    assert np.allclose(tr.data[3, :100], truth[3] * 0.25)  # weighting factor 2**-2
    assert np.isnan(tr.data[3, 100:]).all()
    assert tr.coord_kind == "geographic" and np.allclose(tr.y, 3.5 + 1e-4 * np.arange(12), atol=1e-6)
    assert np.allclose(tr.x, 103.0 + 2e-4 * np.arange(12), atol=1e-6)
    assert np.array_equal(tr.time, 1_750_000_000 + np.arange(12))
    assert np.allclose(tr.aux["altitude_m"], 12.0) and list(tr.aux["ping_number"]) == list(range(12))
    # same answer whatever sound speed the header carried, because time is recovered from range / speed
    assert tr.along_track_m()[-1] > 0


def test_read_jsf_step_blocks_and_errors(jsf_sbp, tmp_path):
    p, _ = jsf_sbp
    tr = sbp.read_jsf(p)
    s3 = sbp.read_jsf(p, step=3)
    assert list(s3.aux["ping_number"]) == [0, 3, 6, 9] and list(s3.trace_index) == [0, 3, 6, 9]
    blocks = list(sbp.iter_jsf(p, block_pings=5))
    assert [b.n_traces for b in blocks] == [5, 5, 2]
    assert np.allclose(SbpTraces.concatenate(blocks).data, tr.data, equal_nan=True)
    with pytest.raises(SbpError, match="step"):
        sbp.read_jsf(p, max_bytes=100)
    only_ss = tmp_path / "ss.jsf"
    only_ss.write_bytes(_jsf_msg(80, 20, 0, _jsf_body(np.zeros(10), t=1_750_000_000, start_depth=0, ping=1)))
    with pytest.raises(SbpError, match="no sub-bottom"):
        sbp.read_jsf(only_ss)
    assert sbp.read_jsf(p, channel=0).n_traces == 12
    with pytest.raises(SbpError):
        sbp.read_jsf(p, channel=1)


def test_read_jsf_analytic_and_raw_formats(tmp_path):
    iq = np.array([3, 4, 6, 8, 0, -5], np.int16)  # three (real, imaginary) pairs -> magnitudes 5, 10, 5
    raw = np.array([-3, 4, -6, 8], np.int16)
    out = _jsf_msg(80, 0, 0, _jsf_body(iq, t=1_750_000_000, start_depth=0, ping=1, fmt=1))
    out += _jsf_msg(80, 0, 0, _jsf_body(iq, t=1_750_000_001, start_depth=0, ping=2, fmt=1))
    p = tmp_path / "iq.jsf"
    p.write_bytes(out)
    tr = sbp.read_jsf(p)
    assert tr.is_envelope and np.allclose(tr.data[0], [5, 10, 5])
    p2 = tmp_path / "raw.jsf"
    p2.write_bytes(_jsf_msg(80, 0, 0, _jsf_body(raw, t=1_750_000_000, start_depth=0, ping=1, fmt=2)))
    tr2 = sbp.read_jsf(p2)
    assert not tr2.is_envelope and np.array_equal(tr2.data[0], raw)
    assert sbp.envelope(tr2).is_envelope


def test_jsf_time_independent_of_sound_speed(tmp_path):
    out = b""
    for c in (1480.0, 1530.0):
        out += _jsf_msg(80, 0, 0, _jsf_body(np.arange(50), t=1_750_000_000, start_depth=80, ping=1, sound_speed=c))
    p = tmp_path / "c.jsf"
    p.write_bytes(out)
    tr = sbp.read_jsf(p)
    assert np.allclose(tr.delay_s, 80 * 50e-6) and np.allclose(tr.sample_interval_s, 50e-6)


def test_end_to_end_jsf_to_image_and_pick(tmp_path):
    """Synthetic envelope section through a JSF file, the adapter, the pick and the image."""
    tr, truth = synth_section(n_traces=60, seed=9)
    env = sbp.envelope(tr)
    out = bytearray()
    for i in range(60):
        s = np.clip(env.data[i] * 1000, 0, 65535)
        out += _jsf_msg(80, 0, 0, _jsf_body(s, t=1_750_000_000 + i, start_depth=0, ping=i, dt_ns=50_000, lat=3.5 + 1e-4 * i))
    p = tmp_path / "e2e.jsf"
    p.write_bytes(bytes(out))
    got = sbp.read_jsf(p)
    pick = sbp.pick_seabed(got, min_twt_s=0.005, max_twt_s=0.1)
    assert np.all(np.abs(pick.twt_s - truth) < 3 * DT)
    im = sbp.make_image(got, domain="depth", gain={"exponent": 1.0})
    assert im.image.shape[1] == 60 and im.distance_m is not None and im.distance_m[-1] > 0


def test_pick_guide_keeps_the_pick_near_the_recorded_altitude():
    """A deeper reflector louder than the seabed over a stretch of traces: without a guide the pick follows it, with the altitude it does not."""
    tr, truth = synth_section(seed=3)
    d = tr.data.copy()
    wavelet = ricker(61, 3000.0)
    for i in range(40, 80):
        k = int(round((truth[i] + 0.012) / DT))
        d[i, k - 30 : k + 31] += 3.0 * wavelet
    tr2 = tr.with_data(d)
    free = sbp.pick_seabed(tr2, min_twt_s=0.005, max_twt_s=0.100)
    assert np.abs(free.twt_s - truth)[40:80].max() > 0.008  # the plain pick is led away
    alt = truth * 750.0 + 0.3
    alt[10] = np.nan  # a trace without altitude is not limited
    alt[95] = 15.0  # a placeholder far from its neighbours is ignored, not followed
    guided = sbp.pick_seabed(tr2, min_twt_s=0.005, max_twt_s=0.100, guide_altitude_m=alt, guide_halfwidth_m=3.0, velocity=1500.0)
    assert np.abs(guided.twt_s - truth).max() < 3 * DT
    with pytest.raises(sbp.SbpError, match="guide has"):
        sbp.pick_seabed(tr2, guide_altitude_m=alt[:5])


def test_smoothed_distance_is_exact_on_an_even_straight_track_and_ignores_jitter():
    n = 600
    xs = np.arange(n) * 0.5  # metres east, evenly
    ys = np.zeros(n)
    d0 = sbp.along_track_m(xs, ys, "projected")
    d1 = sbp.along_track_m(xs, ys, "projected", smooth_fixes=15.0)
    assert np.allclose(d0, d1, atol=1e-6)  # nothing to smooth: the same distances, ends included
    # one fix every 3 traces, with jitter of a few metres: the raw steps add up to far more than the track
    rng = np.random.default_rng(1)
    fx = np.repeat(xs[::3] + rng.normal(0, 3.0, n // 3), 3)
    fy = np.repeat(rng.normal(0, 3.0, n // 3), 3)
    raw = sbp.along_track_m(fx, fy, "projected")[-1]
    sm = sbp.along_track_m(fx, fy, "projected", smooth_fixes=15.0)[-1]
    assert raw > 2.0 * xs[-1]
    assert abs(sm - xs[-1]) < 0.05 * xs[-1]


def test_smoothed_distance_keeps_traces_without_a_position():
    x = np.arange(200, dtype=float)
    y = np.zeros(200)
    x[50:60] = np.nan
    y[50:60] = np.nan
    d = sbp.along_track_m(x, y, "projected", smooth_fixes=5.0)
    assert np.all(np.isfinite(d)) and np.all(np.diff(d) >= 0)
    assert d[-1] == pytest.approx(199.0, abs=0.5)
