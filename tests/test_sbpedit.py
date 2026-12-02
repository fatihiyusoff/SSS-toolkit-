"""The pick editor, the viewport and the sidecar (no screen needed)."""
import json
import os

import numpy as np
import pytest

from sidescan import sbp, sbpedit
from sidescan.sbpedit import PickEditor, PickFileError, Viewport

from test_sbp import DT, synth_section


def make_editor(n=50, base=0.03):
    twt = np.full(n, base)
    return PickEditor(twt)


def test_set_line_interpolates_between_the_first_and_last_trace_and_marks_them():
    ed = make_editor()
    n = ed.set_line([(10, 0.040), (20, 0.050)])
    assert n == 11
    assert ed.twt[10] == pytest.approx(0.040) and ed.twt[20] == pytest.approx(0.050) and ed.twt[15] == pytest.approx(0.045)
    assert ed.twt[9] == pytest.approx(0.03) and ed.twt[21] == pytest.approx(0.03)
    assert ed.edited[10:21].all() and not ed.edited[:10].any() and not ed.edited[21:].any()
    assert ed.edited_runs() == [(10, 21)]


def test_a_line_drawn_backwards_and_a_single_click_and_points_outside():
    ed = make_editor()
    ed.set_line([(20, 0.05), (10, 0.04)])
    assert ed.twt[10] == pytest.approx(0.04) and ed.twt[20] == pytest.approx(0.05)
    ed2 = make_editor()
    assert ed2.set_line([(7.4, 0.045)]) == 1 and ed2.twt[7] == pytest.approx(0.045)
    ed3 = make_editor(20)
    ed3.set_line([(-5, 0.04), (3, 0.04)])  # partly off the line: only the traces that exist
    assert ed3.edited.sum() == 4
    assert ed3.set_line([(100, 0.04), (120, 0.04)]) == 0  # wholly off the line
    assert ed3.set_line([(np.nan, 0.04)]) == 0


def test_undo_and_redo_walk_the_edits_and_a_new_edit_clears_redo():
    ed = make_editor()
    a = ed.twt.copy()
    ed.set_line([(5, 0.04), (9, 0.04)])
    b = ed.twt.copy()
    ed.set_line([(30, 0.05), (35, 0.05)])
    assert ed.can_undo and not ed.can_redo
    assert ed.undo() and np.array_equal(ed.twt, b)
    assert ed.undo() and np.array_equal(ed.twt, a) and not ed.edited.any()
    assert not ed.undo()
    assert ed.can_redo and ed.redo() and np.array_equal(ed.twt, b)
    ed.set_line([(1, 0.06), (2, 0.06)])
    assert not ed.can_redo
    v = ed.version
    ed.undo()
    assert ed.version > v


def test_an_edit_that_changes_nothing_is_not_recorded():
    ed = make_editor()
    assert ed.set_line([(5, 0.03), (9, 0.03)]) == 0 or ed.edited[5:10].all()  # the mask changes, the picks do not
    ed2 = make_editor()
    ed2.restore_auto(0, 50)
    assert not ed2.can_undo


def test_undo_list_is_limited():
    ed = PickEditor(np.full(10, 0.03), max_undo=3)
    for k in range(6):
        ed.set_line([(0, 0.03 + 0.001 * (k + 1)), (5, 0.03 + 0.001 * (k + 1))])
    n = 0
    while ed.undo():
        n += 1
    assert n == 3


def test_restore_auto_gives_back_the_automatic_picks_in_a_range_only():
    ed = make_editor()
    ed.set_line([(0, 0.05), (49, 0.05)])
    assert ed.restore_auto(10, 20) == 10
    assert np.allclose(ed.twt[10:20], 0.03) and np.allclose(ed.twt[:10], 0.05) and not ed.edited[10:20].any()
    assert ed.edited_runs() == [(0, 10), (20, 50)]


def test_fill_gaps_and_smooth():
    twt = np.linspace(0.03, 0.04, 40)
    twt[10:15] = np.nan
    ed = PickEditor(twt)
    assert ed.fill_gaps() == 5
    assert np.allclose(ed.twt[10:15], np.linspace(0.03, 0.04, 40)[10:15])
    assert ed.fill_gaps() == 0
    rng = np.random.default_rng(0)
    ed2 = PickEditor(0.03 + rng.normal(0, 0.001, 200))
    before = np.std(np.diff(ed2.twt))
    assert ed2.smooth(0, 200, 4.0) > 0
    assert np.std(np.diff(ed2.twt)) < 0.5 * before and ed2.edited.all()
    assert ed2.smooth(5, 6, 3.0) == 0  # too short to smooth


def test_snap_moves_the_pick_to_the_nearby_strong_reflector():
    tr, truth = synth_section(seed=4)
    env = sbp.envelope(tr)
    grid = sbp.resample_to_grid(env, float(env.delay_s.min()), env.max_samples, DT)
    t0 = float(env.delay_s.min())
    ed = PickEditor(truth + 0.0012)  # a hand line close to the seabed, 1.2 ms too deep
    ed.set_line([(0, truth[0] + 0.0012), (tr.n_traces - 1, truth[-1] + 0.0012)])
    ed.snap(0, tr.n_traces, grid, t0, DT, window_s=0.003)
    assert np.median(np.abs(ed.twt - truth)) < 1.5 * DT
    # no pick, no snap
    ed2 = PickEditor(np.full(tr.n_traces, np.nan))
    assert ed2.snap(0, tr.n_traces, grid, t0, DT) == 0
    with pytest.raises(sbp.SbpError, match="grid"):
        ed.snap(0, tr.n_traces, grid[:10], t0, DT)  # a grid for 10 traces only


def test_replace_auto_keeps_the_hand_edits():
    ed = make_editor(30)
    ed.set_line([(10, 0.05), (14, 0.05)])
    ed.replace_auto(np.full(30, 0.04))
    assert np.allclose(ed.twt[10:15], 0.05) and np.allclose(ed.twt[:10], 0.04) and np.allclose(ed.auto, 0.04)
    with pytest.raises(sbp.SbpError):
        ed.replace_auto(np.zeros(5))


def test_sidecar_round_trip_with_gaps_and_edits(tmp_path):
    twt = np.linspace(0.03, 0.04, 30)
    twt[3] = np.nan
    ed = PickEditor(twt)
    ed.set_line([(10, 0.05), (14, 0.05)])
    path = sbpedit.sidecar_path(str(tmp_path / "line.jsf"))
    assert path.endswith("line.jsf.sbppick.json")
    ed.save(path, source="line.jsf")
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".tmp")]
    ed2 = PickEditor.load(path, n_traces=30)
    assert np.allclose(ed.twt, ed2.twt, equal_nan=True) and np.allclose(ed.auto, ed2.auto, equal_nan=True)
    assert ed2.edited_runs() == [(10, 15)]
    ed2.restore_auto(10, 15)  # the automatic pick survived the file
    assert np.allclose(ed2.twt[10:15], twt[10:15])
    with pytest.raises(PickFileError, match="30 traces"):
        PickEditor.load(path, n_traces=31)


def test_a_damaged_sidecar_is_kept_and_reported(tmp_path):
    path = str(tmp_path / "x.sbppick.json")
    with open(path, "w") as fh:
        fh.write("{ not json")
    with pytest.raises(PickFileError):
        PickEditor.load(path, 10)
    assert [f for f in os.listdir(tmp_path) if ".damaged-" in f]
    path2 = str(tmp_path / "y.sbppick.json")
    with open(path2, "w") as fh:
        json.dump({"format": "something else"}, fh)
    with pytest.raises(PickFileError, match="not a sub-bottom pick"):
        PickEditor.load(path2, 10)
    path3 = str(tmp_path / "z.sbppick.json")
    with open(path3, "w") as fh:
        json.dump({"format": sbpedit.PICK_FORMAT, "version": 99}, fh)
    with pytest.raises(PickFileError, match="newer"):
        PickEditor.load(path3, 10)
    path4 = str(tmp_path / "w.sbppick.json")
    with open(path4, "w") as fh:
        json.dump({"format": sbpedit.PICK_FORMAT, "version": 1, "twt_s": [0.03]}, fh)
    with pytest.raises(PickFileError, match="damaged"):
        PickEditor.load(path4, 1)


def test_pick_csv_has_the_sbp_columns_and_an_edited_flag(tmp_path):
    tr, truth = synth_section(n_traces=12)
    ed = PickEditor(truth)
    ed.set_line([(3, 0.03), (5, 0.03)])
    path = sbpedit.write_pick_csv(str(tmp_path / "p.csv"), tr, ed, 1500.0)
    rows = open(path).read().strip().splitlines()
    assert rows[0] == "trace,time_utc,x,y,twt_ms,depth_m_at_1500,edited" and len(rows) == 13
    assert rows[4].endswith(",1") and rows[1].endswith(",0")


def test_viewport_maps_pixels_and_zooms_about_the_cursor():
    vp = Viewport((0, 1000, 0.0, 0.1), 500, 200)
    px, py = vp.to_px(500, 0.05)
    assert (float(px), float(py)) == (250.0, 100.0)
    tr, tw = vp.from_px(250, 100)
    assert (float(tr), float(tw)) == (500.0, 0.05)
    vp.zoom(125, 50, 2.0, 2.0)  # the point under the cursor stays under it
    t2, w2 = vp.from_px(125, 50)
    assert float(t2) == pytest.approx(250.0) and float(w2) == pytest.approx(0.025)
    assert (vp.x1 - vp.x0) == pytest.approx(500.0)
    vp.zoom(0, 0, 1e6, 1e6)  # not smaller than the minimum
    assert (vp.x1 - vp.x0) == pytest.approx(vp.min_traces) and (vp.y1 - vp.y0) == pytest.approx(vp.min_seconds)
    vp.fit()
    vp.zoom(10, 10, 0.1, 0.1)  # not larger than the section
    assert (vp.x0, vp.x1, vp.y0, vp.y1) == (0, 1000, 0.0, 0.1)


def test_viewport_pan_follows_the_hand_and_stays_inside():
    vp = Viewport((0, 1000, 0.0, 0.1), 500, 200)
    vp.zoom(250, 100, 4.0, 4.0)
    x0 = vp.x0
    vp.pan_px(50, 0)  # drag right: the picture moves right, so we look further left
    assert vp.x0 == pytest.approx(x0 - 50 * (250.0 / 500))
    vp.pan_px(1e6, 1e6)
    assert vp.x0 == 0 and vp.y0 == 0.0
    vp.pan_px(-1e6, -1e6)
    assert vp.x1 == 1000 and vp.y1 == pytest.approx(0.1)
    vp.resize(100, 50)
    assert vp.w == 100 and vp.h == 50


def test_nice_ticks():
    t = sbpedit.nice_ticks(0, 996, 6)
    assert t[0] == 0 and t[1] - t[0] in (100, 200, 250, 500) and t[-1] <= 996
    t = sbpedit.nice_ticks(0.0289, 0.0541, 5)
    assert all(0.0289 <= v <= 0.0541 for v in t) and len(t) >= 3
    assert sbpedit.nice_ticks(5, 5) == [] and sbpedit.nice_ticks(np.nan, 3) == []


def test_drawing_with_snap_is_one_step_of_the_undo_list():
    tr, truth = synth_section(seed=5)
    env = sbp.envelope(tr)
    t0 = float(env.delay_s.min())
    grid = sbp.resample_to_grid(env, t0, env.max_samples, DT)
    ed = PickEditor(np.full(tr.n_traces, 0.02))
    n = ed.set_line([(10, truth[10] + 0.001), (90, truth[90] + 0.001)], snap=(grid, t0, DT, 0.003))
    assert n == 81
    assert np.median(np.abs(ed.twt[10:91] - truth[10:91])) < 1.5 * DT
    assert ed.undo() and not ed.can_undo and np.allclose(ed.twt, 0.02)


def test_seabed_depth_is_the_sonar_depth_plus_the_distance_to_the_pick(tmp_path):
    tr, truth = synth_section(n_traces=10)
    assert sbpedit.seabed_depth_m(tr, truth) is None  # no sonar depth in the file: nothing to add
    tr.aux["sensor_depth_m"] = np.linspace(1000.0, 1009.0, 10)
    sb = sbpedit.seabed_depth_m(tr, np.full(10, 0.040), 1500.0)
    assert np.allclose(sb, np.linspace(1000.0, 1009.0, 10) + 30.0)
    ed = PickEditor(np.full(10, 0.040))
    ed.twt[3] = np.nan
    rows = open(sbpedit.write_pick_csv(str(tmp_path / "p.csv"), tr, ed, 1500.0)).read().splitlines()
    assert rows[0] == "trace,time_utc,x,y,twt_ms,depth_m_at_1500,sensor_depth_m,seabed_depth_m,edited"
    assert rows[1].split(",")[-3:] == ["1000.00", "1030.00", "0"] and rows[4].split(",")[4] == ""
