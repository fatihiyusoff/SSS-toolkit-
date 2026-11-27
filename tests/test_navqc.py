"""Navigation check: smoothing, swath outline, fold report, the viewer/CLI hooks and the check window's model."""
import json
import os
import shutil
import sys
from unittest import mock

import numpy as np
import pytest

from sidescan import cli
from sidescan import mosaic as M
from sidescan import navqc as Q
from sidescan import navwindow as NW
from sidescan import viewer as V


# ---------------------------------------------------------------- smoothing
def test_mean_median_and_trim_on_a_spike():
    x = np.zeros(21)
    x[10] = 100.0
    assert Q.smooth_values(x, 5)[10] == pytest.approx(20.0)            # plain mean is dragged by the spike
    assert Q.smooth_values(x, 5, trim=1.0)[10] == 0.0                  # median ignores it
    assert Q.smooth_values(x, 5, trim=0.4)[10] == pytest.approx(0.0)   # trimmed mean cuts it too
    assert np.array_equal(Q.smooth_values(x, 0), x)                    # size 0 = untouched


def test_the_ends_are_not_pulled_inward():
    ramp = np.arange(300) * 0.26                                         # a fish moving at a steady speed
    assert np.abs(Q.smooth_values(ramp, 101) - ramp).max() < 1e-9        # a plain window average would be 6 m off at the ends
    assert np.abs(Q.smooth_values(ramp, 101, trim=1.0) - ramp).max() < 1e-9
    h = (359.0 + 0.01 * np.arange(300)) % 360.0                          # a slow turn across north
    assert np.abs(Q.wrap180(Q.smooth_values(h, 101, trim=0.5, circular=True) - h)).max() < 0.1
    wild = h.copy()
    wild[0] = 120.0                                                      # a compass glitch on the very first ping
    assert np.abs(Q.wrap180(Q.smooth_values(wild, 101, trim=0.5, circular=True) - h)).max() < 1.0        # a 120 deg glitch is contained to under a degree


def test_window_in_seconds_uses_the_record_spacing():
    t = np.arange(100) * 0.5
    assert Q.window_records(10, "seconds", t) == 21
    assert Q.window_records(10, "records") == 11
    with pytest.raises(ValueError):
        Q.window_records(10, "seconds")           # needs the times
    with pytest.raises(ValueError):
        Q.window_records(10, "minutes")


def test_heading_smoothing_crosses_north_and_survives_wild_values():
    rng = np.random.default_rng(3)
    h = (359.0 + rng.normal(0, 1.0, 400)) % 360.0
    h[::17] = rng.uniform(0, 360, h[::17].size)                        # compass glitches
    s = Q.smooth_values(h, 31, trim=1.0, circular=True)
    assert np.all(np.abs(Q.wrap180(s + 1.0)) < 3.0)                    # stays near 359 = -1, never swings through 180
    assert np.all((s >= 0) & (s < 360))
    with pytest.raises(ValueError):
        Q.smooth_values(h, 5, trim=1.5)


def test_params_validate_roundtrip_and_sidecar(tmp_path):
    p = Q.SmoothParams(heading_size=101, heading_trim=0.5, track_size=30, track_unit="seconds")
    assert not p.is_empty and "heading 101 records (trim 0.5)" in p.describe() and "track 30 seconds" in p.describe()
    assert Q.SmoothParams.from_dict(json.loads(json.dumps(p.to_dict()))) == p
    for bad in ({"heading_size": -1}, {"track_unit": "days"}, {"heading_trim": 2.0}):
        with pytest.raises(ValueError):
            Q.SmoothParams(**bad)
    f = tmp_path / "a.jsf"
    f.write_bytes(b"x")
    assert Q.load_for(f) is None                                       # no sidecar
    p.save(Q.sidecar_path(f))
    assert Q.load_for(f) == p
    Q.SmoothParams().save(Q.sidecar_path(f))
    assert Q.load_for(f) is None                                       # a sidecar that smooths nothing counts as none
    (tmp_path / "a.jsf.navsmooth.json").write_text("not json")
    with pytest.raises(ValueError):
        Q.load_for(f)


def _track(n=400, hd=0.0, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 0.3
    return M.FishTrack(time=t, E=np.zeros(n), N=0.26 * np.arange(n), heading_deg=(hd + rng.normal(0, jitter, n)) % 360.0,
                       zone=10, north=True, heading_source="header")


def test_apply_to_track_smooths_without_touching_the_original():
    tr = _track(jitter=3.0)
    out = Q.apply_to_track(tr, Q.SmoothParams(heading_size=51))
    assert np.std(Q.wrap180(out.heading_deg)) < 0.5 * np.std(Q.wrap180(tr.heading_deg))
    assert np.array_equal(out.E, tr.E)                                  # track size 0: positions as they were
    assert Q.apply_to_track(tr, None) is tr and Q.apply_to_track(tr, Q.SmoothParams()) is tr
    wob = _track()
    wob.E = np.random.default_rng(1).normal(0, 2, wob.E.size)
    sm = Q.apply_to_track(wob, Q.SmoothParams(track_size=21))
    assert np.std(sm.E) < 0.5 * np.std(wob.E) and np.std(wob.E) > 1.5


# ---------------------------------------------------------------- swath outline
def test_swath_edges_port_and_starboard():
    (pe, pn), (se, sn) = Q.swath_edges([0.0, 0.0], [0.0, 0.0], [0.0, 90.0], 100.0)
    assert np.allclose([se[0], sn[0]], [100, 0]) and np.allclose([pe[0], pn[0]], [-100, 0])      # heading north: stbd = east
    assert np.allclose([se[1], sn[1]], [0, -100], atol=1e-9) and np.allclose([pe[1], pn[1]], [0, 100], atol=1e-9)  # heading east: stbd = south


def test_arrow_spacing_and_heading_helpers():
    E, N = np.zeros(101), np.arange(101.0)
    idx = Q.arrow_indices(E, N, 25.0)
    assert list(idx) == [0, 25, 50, 75, 100]
    t = np.arange(10.0)
    h = np.array([10, 10, 10, 80, 10, 10, 10, 10, 10, 10.0])
    assert list(Q.heading_jumps(t, h, max_rate_deg_s=30.0)) == [3, 4]
    st = Q.heading_stats(np.array([359.0, 1.0, 0.0, 2.0, 358.0]))
    assert st["mean"] == pytest.approx(0.0, abs=0.01) or st["mean"] == pytest.approx(360.0, abs=0.01)
    assert st["std"] < 2.0 and st["n_big_steps"] == 0


# ---------------------------------------------------------------- fold report
def test_clean_track_has_no_folds():
    tr = _track()
    r = Q.fold_report(tr.time, tr.E, tr.N, tr.heading_deg, range_m=100.0)
    assert r.n_folded == 0 and "no folded pings" in r.summary()


def test_heading_noise_folds_the_far_swath_and_smoothing_cures_it():
    tr = _track(jitter=0.6)                       # 0.6 deg of jitter x 100 m is 1 m, four ping steps
    raw = Q.fold_report(tr.time, tr.E, tr.N, tr.heading_deg, range_m=100.0)
    assert raw.n_folded > 100 and raw.counts["heading"] > 0.9 * raw.n_folded and raw.counts["position"] == 0
    sm = Q.fold_report(tr.time, tr.E, tr.N, Q.smooth_heading(tr.time, tr.heading_deg, Q.SmoothParams(heading_size=51)), range_m=100.0)
    assert sm.n_folded < 0.1 * raw.n_folded
    assert raw.stretches and raw.stretches[0][2] == "heading"


def test_a_position_jump_back_is_blamed_on_the_position():
    tr = _track()
    N = tr.N.copy()
    N[200:] -= 1.0                                 # the fix jumps back 1 m
    r = Q.fold_report(tr.time, tr.E, N, tr.heading_deg, range_m=100.0)
    assert r.n_folded == 1 and r.counts == {"position": 1, "heading": 0, "pitch": 0}


def test_a_pitch_swing_is_blamed_on_the_pitch():
    tr = _track()
    pitch = np.zeros(tr.time.size)
    pitch[200:215] = np.linspace(0, -30, 15)                                   # a fast nose-down swing: the shift falls 0.77 m per ping,
    pitch[215:] = -30.0                                                          # the fish only moves 0.26 m
    r = Q.fold_report(tr.time, tr.E, tr.N, tr.heading_deg, range_m=100.0, pitch_deg=pitch, altitude_m=np.full(tr.time.size, 20.0))
    assert 10 <= r.n_folded <= 15 and r.counts["pitch"] == r.n_folded
    assert Q.fold_report(tr.time, tr.E, tr.N, tr.heading_deg, range_m=100.0).n_folded == 0       # same data without the pitch term


def test_too_few_pings():
    r = Q.fold_report([0.0, 1.0], [0.0, 0.0], [0.0, 1.0], [0.0, 0.0])
    assert r.n_pairs == 0 and "too few" in r.summary()


# ---------------------------------------------------------------- viewer hooks
def test_process_line_picks_up_the_sidecar_and_rebuild_changes_it(tmp_path, jsf_path):
    f = tmp_path / "line.jsf"
    shutil.copy(jsf_path, f)
    st = V.Settings(overview_px=0.5)
    ln0 = V.process_line(str(f), st)
    assert ln0.info["smooth"] == "" and ln0.cache["smooth"] is None and "track0" in ln0.cache
    assert ln0.swath is not None and set(ln0.swath) >= {"port_E", "stbd_E", "heading"}
    p = Q.SmoothParams(heading_size=21, track_size=21)
    p.save(Q.sidecar_path(f))
    ln1 = V.process_line(str(f), st)
    assert ln1.info["smooth"] == p.describe() and ln1.cache["smooth"] == p
    ln2 = V.rebuild_line(ln0, ln0.edits, smooth=p)                      # same result without reading the file again
    assert ln2.info["smooth"] == p.describe()
    assert np.allclose(ln2.cache["base"].heading_deg, ln1.cache["base"].heading_deg)
    ln3 = V.rebuild_line(ln2, ln2.edits, smooth=None)                   # and back
    assert ln3.info["smooth"] == "" and np.allclose(ln3.cache["base"].heading_deg, ln0.cache["base"].heading_deg)
    ln4 = V.rebuild_line(ln2, ln2.edits)                                # edits only: the smoothing stays
    assert ln4.info["smooth"] == p.describe()


def test_cache_signature_changes_with_the_sidecar(tmp_path):
    from sidescan import cache as C

    f = tmp_path / "a.jsf"
    f.write_bytes(b"data")
    a = C.file_signature(str(f))
    Q.SmoothParams(heading_size=5).save(Q.sidecar_path(f))
    assert C.file_signature(str(f)) != a


def test_overview_draws_red_and_green_heading_arrows():
    n = 60
    E, N = np.zeros(n), np.arange(n) * 2.0
    (pe, pn), (se, sn) = Q.swath_edges(E, N, np.zeros(n), 30.0)
    ln = V.LineData(path="a", name="a", stream="s", freq_hz=1e5, n_pings=n, zone=10, north=True, img=np.zeros((10, 10), np.uint8),
                    west=-5.0, north_edge=5.0, pixel_m=1.0, track_E=E, track_N=N, t_start=0.0, t_end=1.0,
                    swath={"E": E, "N": N, "heading": np.zeros(n), "port_E": pe, "port_N": pn, "stbd_E": se, "stbd_N": sn})
    view = V.View(cx=0.0, cy=60.0, scale=0.4)
    on = np.asarray(V.render_overview([ln], view, 300, 300, swath=True, tracks=False, labels=False)).astype(int)
    off = np.asarray(V.render_overview([ln], view, 300, 300, swath=False, tracks=False, labels=False)).astype(int)
    red = (on[..., 0] > 200) & (on[..., 1] < 70) & (on[..., 2] < 70)
    green = (on[..., 1] > 130) & (on[..., 0] < 60) & (on[..., 2] < 80)
    assert red.sum() > 10 and green.sum() > 10 and not (off == on).all()
    ys, xs = np.nonzero(red)
    assert xs.mean() < 150 < np.nonzero(green)[1].mean()               # heading north: port edge on the left, starboard on the right


# ---------------------------------------------------------------- check window model
@pytest.fixture(scope="module")
def processed(tmp_path_factory, jsf_path):
    d = tmp_path_factory.mktemp("nc")
    f = d / "line.jsf"
    shutil.copy(jsf_path, f)
    return V.process_line(str(f), V.Settings(overview_px=0.5)), f


def test_parse_fields():
    f = {"heading_size": "100", "heading_unit": "records", "heading_trim_on": True, "heading_trim": "0.5",
         "track_size": "30", "track_unit": "seconds", "track_trim_on": False, "track_trim": "0.9"}
    p = NW.NavCheckModel.parse_fields(f)
    assert (p.heading_size, p.heading_trim, p.track_size, p.track_unit, p.track_trim) == (100.0, 0.5, 30.0, "seconds", 0.0)
    for key, bad in (("heading_size", "abc"), ("track_size", "-3"), ("heading_trim", "2"), ("track_unit", "hours")):
        g = dict(f, **{key: bad})
        if key == "heading_trim":
            g["heading_trim_on"] = True
        with pytest.raises(ValueError):
            NW.NavCheckModel.parse_fields(g)


def test_model_report_picking_saving_and_rendering(processed, tmp_path):
    ln, f = processed
    m = NW.NavCheckModel(ln)
    assert m.n == ln.n_pings and m.params.is_empty and m.fold.n_pairs == m.n - 1
    w, h = 900, 640
    m.fit(w, h)
    im = NW.render(m, w, h)
    assert im.size == (w, h)
    a = np.asarray(im).astype(int)
    assert ((a[..., 0] > 200) & (a[..., 1] < 70) & (a[..., 2] < 70)).sum() > 5          # red port arrows
    assert ((a[..., 1] > 130) & (a[..., 0] < 60) & (a[..., 2] < 80)).sum() > 5           # green starboard arrows
    # picking: a click on the track and on the heading plot select a ping
    x, y = m.view.screen(m.track.E[50], m.track.N[50], w, int(h * NW.TRACK_FRACTION))
    assert m.pick_track(float(x), float(y), w, h) == 50
    assert m.pick_track(5.0, 5.0, w, h) is None or isinstance(m.pick_track(5.0, 5.0, w, h), int)
    i = m.pick_heading(NW._HEAD_LEFT + (w - 10 - NW._HEAD_LEFT) / 2, h - 60, w, h)
    assert abs(i - m.n / 2) < 2 and m.pick_heading(100.0, 10.0, w, h) is None
    m.select(i)
    assert f"record {i + 1}" in m.describe_selected()
    assert np.asarray(NW.render(m, w, h)).shape == (h, w, 3)
    # smoothing changes the picture's data and the report; save writes the sidecar, rebuild uses it
    m.set_params(Q.SmoothParams(heading_size=31, track_size=31))
    assert "smoothing" in m.report_text() and "without smoothing" in m.report_text()
    assert "smoothing moved the track" in m.change_text() and "no smoothing" in NW.NavCheckModel(ln).change_text()
    assert np.asarray(NW.render(m, w, h)).shape == (h, w, 3)             # the grey/orange 'before' outline draws
    assert m.stats["std"] <= m.stats_raw["std"] + 1e-9 or m.stats_raw is None
    msg = m.save()
    assert "saved" in msg and Q.load_for(f) == m.params
    new = m.rebuilt_line()
    assert new.info["smooth"] == m.params.describe()
    m.set_params(Q.SmoothParams())
    assert "removed" in m.save() and Q.load_for(f) is None
    with pytest.raises(ValueError):
        m.set_range(-5.0)


def test_model_needs_a_processed_line():
    ln = V.LineData(path="a", name="a", stream="s", freq_hz=1.0, n_pings=1, zone=10, north=True, img=np.zeros((2, 2), np.uint8),
                    west=0.0, north_edge=0.0, pixel_m=1.0, track_E=np.zeros(2), track_N=np.zeros(2), t_start=0.0, t_end=1.0)
    with pytest.raises(ValueError):
        NW.NavCheckModel(ln)


class _Var:
    def __init__(self, value=""):
        self.v = value

    def get(self):
        return self.v

    def set(self, v):
        self.v = v


def test_check_window_handlers_against_a_stub_toolkit(processed):
    ln, f = processed
    stub = mock.MagicMock()
    stub.StringVar = lambda value="": _Var(value)
    stub.BooleanVar = lambda value=False: _Var(value)
    mods = {"tkinter": stub, "tkinter.ttk": stub.ttk, "PIL.ImageTk": mock.MagicMock()}
    with mock.patch.dict(sys.modules, mods):
        app = mock.MagicMock()
        app.tk, app.ttk = stub, stub.ttk
        win = NW.NavCheckWindow(app, ln)
        win.canvas = mock.MagicMock()
        win.canvas.winfo_width.return_value, win.canvas.winfo_height.return_value = 900, 640
        win.redraw()
        win.vars["heading_size"].set("31")
        win.vars["heading_trim_on"].set(True)
        win.vars["heading_trim"].set("0.5")
        win.apply()
        assert win.msg.get() == "" and win.model.params.heading_size == 31 and win.model.params.heading_trim == 0.5
        win.scale_size("heading", 2.0)
        assert win.vars["heading_size"].get() == "62"
        win.vars["track_size"].set("zzz")
        win.apply()
        assert "Track filter size" in win.msg.get()
        win.reset()
        assert win.model.params.is_empty and win.msg.get() == ""
        ev = mock.MagicMock(x=450, y=100, delta=120)
        win._press(ev)
        win._release(ev)
        win._wheel(ev)
        win._motion(mock.MagicMock(x=460, y=105))
        win.zoom_all()
        win.vars["heading_size"].set("11")
        win.save()
        app.line_updated.assert_called_once()
        assert Q.load_for(f) is not None
        win.reset()
        win.save()
        assert Q.load_for(f) is None
        win.close()


# ---------------------------------------------------------------- command line
def test_navcheck_command_reports_and_writes_the_sidecar(tmp_path, jsf_path, capsys):
    f = tmp_path / "line.jsf"
    shutil.copy(jsf_path, f)
    assert cli.main(["navcheck", str(f), "--head-filter", "21", "--head-trim", "0.5", "--track-filter", "11", "--write"]) == 0
    out = capsys.readouterr().out
    assert "smoothing sweep" in out and "chosen (heading 21 records (trim 0.5), track 11 records)" in out and "fold check" in out
    p = Q.load_for(f)
    assert p is not None and p.heading_size == 21 and p.track_size == 11 and p.heading_trim == 0.5
    # the mosaic command picks it up by itself, and --nav-smooth none ignores it
    assert cli.main(["mosaic", str(f), "--pixel", "0.5", "-o", str(tmp_path / "m")]) == 0
    assert "navigation smoothing: heading 21 records" in capsys.readouterr().out
    assert cli.main(["mosaic", str(f), "--pixel", "0.5", "-o", str(tmp_path / "m2"), "--nav-smooth", "none"]) == 0
    assert "navigation smoothing" not in capsys.readouterr().out
    # a no-smoothing run with --write removes the file again
    assert cli.main(["navcheck", str(f), "--write"]) == 0
    assert Q.load_for(f) is None and not os.path.exists(Q.sidecar_path(f))


# ---------------------------------------------------------------- which heading orients the swath
def _wf_with_compass(prepared, offset_deg):
    import copy

    port = copy.copy(prepared[0])
    port.heading = (np.asarray(port.heading, float) + offset_deg) % 360.0
    return port


@pytest.fixture(scope="module")
def prepared_wf(jsf_path):
    import sidescan as ss

    pings = list(ss.read_pings(jsf_path))
    port, stbd = ss.build_waterfalls(pings, stream="sub20")
    return port, stbd


def test_a_compass_far_from_the_course_is_reported(prepared_wf):
    ok = M.build_track(_wf_with_compass(prepared_wf, 0.0), heading_source="header")
    bad = M.build_track(_wf_with_compass(prepared_wf, 45.0), heading_source="header")
    c_ok, c_bad = Q.compass_vs_course(ok), Q.compass_vs_course(bad)
    assert not c_ok["bad"] and abs(c_ok["diff"]) < 15
    assert c_bad["bad"] and c_bad["diff"] == pytest.approx(c_ok["diff"] + 45.0, abs=1.0)
    assert Q.compass_warning(ok) == ""
    w = Q.compass_warning(bad)
    assert w.startswith("WARNING") and "track course" in w
    assert Q.compass_vs_course(M.build_track(_wf_with_compass(prepared_wf, 0.0), heading_source="track")) is not None


def test_track_course_source_ignores_the_compass_completely(prepared_wf):
    good = M.build_track(_wf_with_compass(prepared_wf, 0.0), heading_source="track")
    bad = M.build_track(_wf_with_compass(prepared_wf, 45.0), heading_source="track")
    assert good.heading_source == "track"
    assert np.allclose(good.heading_deg, bad.heading_deg) and np.allclose(good.E, bad.E) and np.allclose(good.N, bad.N)
    # and the heading is the direction the filtered track goes
    course = np.degrees(np.arctan2(np.gradient(bad.E, bad.time), np.gradient(bad.N, bad.time))) % 360.0
    assert np.abs(Q.wrap180(bad.heading_deg - course))[5:-5].max() < 1.0
    assert "not used" in Q.compass_warning(bad) or Q.compass_warning(bad) == ""
    # the compass is still kept for the plots and the check
    assert bad.heading_raw_deg is not None
    # the swath of the compass source is turned by the compass error, the swath of the track source is not
    comp = M.build_track(_wf_with_compass(prepared_wf, 45.0), heading_source="header")
    d = Q.wrap180(comp.heading_deg - bad.heading_deg)
    assert 35 < np.median(d) < 55


@pytest.mark.parametrize("method", ["kalman", "window"])
def test_track_course_source_with_a_transponder_offset(prepared_wf, method):
    port = _wf_with_compass(prepared_wf, 45.0)
    tr = M.build_track(port, heading_source="track", method=method, offset_fwd_m=2.0, offset_stbd_m=1.0, window_s=20.0)
    assert np.isfinite(tr.E).all() and np.isfinite(tr.heading_deg).all()
    plain = M.build_track(port, heading_source="track", method=method, window_s=20.0)
    shift = np.hypot(tr.E - plain.E, tr.N - plain.N)
    assert 1.5 < np.median(shift) < 3.0                      # sqrt(2^2 + 1^2) = 2.2 m


def test_settings_heading_source_names_and_errors():
    s = V.Settings.from_strings({"heading_source": "Track course"})
    assert s.heading_source == "track"
    assert V.Settings.from_strings({"heading_source": "towfish compass"}).heading_source == "header"
    assert V.Settings.from_strings({"heading_source": "NMEA course"}).heading_source == "nmea"
    assert V.Settings.from_strings({}).heading_source == "auto"
    with pytest.raises(ValueError, match="heading source"):
        V.Settings.from_strings({"heading_source": "gyro"})
    assert V.Settings(heading_source="track").track_kwargs()["heading_source"] == "track"
    a = V.Settings(heading_source="header")
    b = V.Settings(heading_source="track")
    from sidescan import cache as CA

    assert CA.settings_signature(a, waterfall=False) != CA.settings_signature(b, waterfall=False)
    assert CA.settings_signature(a, waterfall=True) == CA.settings_signature(b, waterfall=True)   # the picture is not redrawn for it


def test_process_line_uses_the_chosen_heading_source(tmp_path, jsf_path):
    f = tmp_path / "line.jsf"
    shutil.copy(jsf_path, f)
    msgs = []
    a = V.process_line(str(f), V.Settings(overview_px=0.5, heading_source="track"), progress=msgs.append)
    assert a.info["heading_source"] == "track"
    b = V.process_line(str(f), V.Settings(overview_px=0.5, heading_source="header"))
    assert b.info["heading_source"] == "header"
    assert V.process_line(str(f), V.Settings(overview_px=0.5, heading_source="nmea")) is not None if _has_nmea(f) else True


def _has_nmea(f):
    from sidescan import jsf as J

    try:
        return J.read_nmea_course(str(f))[0].size > 0
    except Exception:
        return False


def test_check_window_report_names_the_source_and_the_compass_gap(processed):
    ln, _ = processed
    m = NW.NavCheckModel(ln)
    txt = m.report_text()
    assert "heading source:" in txt and "recorded heading minus track course" in txt


# ---------------------------------------------------------------- waterfall readout: KP and the heading that was used
def test_waterfall_readout_shows_kp_and_the_heading_used(tmp_path, jsf_path):
    f = tmp_path / "line.jsf"
    shutil.copy(jsf_path, f)
    ln = V.process_line(str(f), V.Settings(overview_px=0.5, heading_source="track"))
    wd = V.load_waterfall(str(f), V.Settings(), ground=False, egn=False)
    v = V.WaterfallView.default(wd, 700, 500)
    ref = V.line_heading(ln)
    assert ref is not None and ref[2] == "track course"
    info = V.waterfall_info(wd, v, 700, 500, 400, 250, heading_ref=ref)
    row = info["row"]
    assert info["kp"] == pytest.approx(float(wd.kp[row])) and info["heading_source"] == "track course"
    assert abs(Q.wrap180(info["heading_used"] - np.degrees(np.arctan2(np.gradient(ln.cache["base"].E), np.gradient(ln.cache["base"].N)))[row])) < 2.0
    txt = V.info_text(info)
    assert f"KP {wd.kp[row]:.3f}" in txt and f"hdg {info['heading_used']:.0f}" in txt
    assert "compass" not in txt and "grey" not in txt and "level" not in txt and "track course" not in txt
    # a line that was not processed has no heading used: the recorded compass is shown as hdg
    t0 = V.info_text(V.waterfall_info(wd, v, 700, 500, 400, 250))
    assert f"hdg {info['compass']:.0f}" in t0
    # the compass source gives the compass heading, still as plain hdg
    lc = V.process_line(str(f), V.Settings(overview_px=0.5, heading_source="header"))
    ic = V.waterfall_info(wd, v, 700, 500, 400, 250, heading_ref=V.line_heading(lc))
    assert ic["heading_source"] == "towfish compass" and f"hdg {ic['heading_used']:.0f}" in V.info_text(ic)


# ---------------------------------------------------------------- position source and what the exports are told
def test_nmea_position_reader_and_the_position_source():
    from sidescan import jsf as J

    assert J._nmea_angle("3257.166348", "N") == pytest.approx(32 + 57.166348 / 60)
    assert J._nmea_angle("12024.379446", "W") == pytest.approx(-(120 + 24.379446 / 60))
    with pytest.raises(ValueError, match="position source"):
        V.Settings.from_strings({"position_source": "gps"})
    assert V.Settings.from_strings({"position_source": "NMEA position"}).position_source == "nmea"


def test_nmea_position_is_held_to_the_ping_time():
    import copy

    from sidescan import processing as P

    n = 6
    z = np.zeros(n)
    w = P.Waterfall(np.ones((n, 4), np.float32), np.arange(4.0), "ground", "port", "s", np.arange(n), np.array([10.0, 10.4, 10.9, 11.6, 12.2, 12.9]), z, z, z, z)
    from sidescan import jsf as J

    t = np.array([10.0, 12.0]); la = np.array([1.0, 2.0]); lo = np.array([3.0, 4.0])
    with mock.patch.object(J, "read_nmea_position", return_value=(t, la, lo)):
        out = V.with_nmea_position(w, "x.jsf")
    assert list(out.lat) == [1.0, 1.0, 1.0, 1.0, 2.0, 2.0] and list(out.lon) == [3.0, 3.0, 3.0, 3.0, 4.0, 4.0]
    with pytest.raises(ValueError, match="JSF"):
        V.with_nmea_position(w, "x.xtf")


def test_exports_get_the_heading_and_position_choices(tmp_path, jsf_path):
    from sidescan import gui

    st = V.Settings(heading_source="track", heading_mode="raw", heading_offset="auto", heading_smooth=12.0, position_source="nmea", pitch="off")
    argv, _ = gui.export_argv("mosaic", "a.jsf", str(tmp_path), "sub20", st, 0.5)
    i = argv.index("--heading")
    assert argv[i + 1] == "track" and argv[argv.index("--heading-mode") + 1] == "raw"
    assert argv[argv.index("--heading-offset") + 1] == "auto" and argv[argv.index("--position") + 1] == "nmea"
    assert argv[argv.index("--heading-smooth") + 1] == "12.0" and argv[argv.index("--pitch") + 1] == "off"
    margv, _ = gui.merge_argv(["a.jsf", "b.jsf"], str(tmp_path / "m"), "sub20", st, {})
    assert margv[margv.index("--heading") + 1] == "track" and "--position" in margv
    from sidescan.cli import main as cli_main

    out = tmp_path / "o"
    assert cli_main(["mosaic", str(jsf_path), "-o", str(out), "--stream", "sub20", "--pixel", "0.5", "--max-range", "60",
                     "--heading", "track", "--heading-mode", "raw", "--heading-offset", "auto", "--position", "header"]) == 0
