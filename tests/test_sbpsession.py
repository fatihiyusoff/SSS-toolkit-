"""The sub-bottom session: open, picture, pick, edit, save (no screen needed)."""
import os

import numpy as np
import pytest

from sidescan import sbp, sbpedit
from sidescan.sbpsession import SbpSession, SessionError, palette_lut, synthetic_traces


@pytest.fixture(scope="module")
def line():
    return synthetic_traces(n_traces=200, seed=1)


def test_synthetic_line_has_what_the_window_needs(line):
    tr, truth = line
    assert tr.n_traces == 200 and tr.coord_kind == "geographic" and "altitude_m" in tr.aux
    d = tr.along_track_m()
    assert d is not None and d[-1] == pytest.approx(0.5 * 199, rel=0.05)
    assert truth.max() - truth.min() > 0.01  # there is a trough


def test_the_picture_is_padded_and_covers_the_section(line):
    tr, truth = synthetic_traces(n_traces=199, seed=1)  # not a multiple of 4: the rows are padded
    s = SbpSession(tr, velocity=1500.0)
    im = s.render()
    assert im.pixels.shape[1] == 200 and im.pixels.dtype == np.uint8 and im.pixels.shape[1] % 4 == 0 and im.pixels.shape[1] >= im.width == tr.n_traces
    assert im.height == im.pixels.shape[0] and im.bounds[0] == -0.5 and im.bounds[1] == tr.n_traces - 0.5
    assert im.y0 <= tr.delay_s.min() and im.y1 >= tr.end_s.max() - 1e-9
    assert im.pixels[:, im.width:].max() == 0  # padding is blank
    # the seabed is the bright band: at the true pick the pixel is brighter than the section's median
    r = int(round((truth[10] - im.y0) / (im.y1 - im.y0) * im.height))
    assert im.pixels[r - 2 : r + 3, 10].max() > np.median(im.pixels[:, :im.width]) + 40
    assert s.render(gain=False, range_db=30.0, agc_ms=20.0).width == tr.n_traces


def test_big_lines_are_averaged_to_the_column_limit():
    tr, _ = synthetic_traces(n_traces=300, seed=2)
    im = SbpSession(tr).render(max_columns=100)
    assert im.width == 100 and (im.x0, im.x1) == (-0.5, 299.5)


def test_first_auto_pick_is_the_starting_point_not_an_edit(line):
    tr, truth = line
    s = SbpSession(tr)
    assert s.run_auto(max_ms=60) == tr.n_traces
    assert not s.editor.can_undo and not s.dirty and not s.editor.edited.any()
    assert np.nanmedian(np.abs(s.editor.twt - truth)) < 2 * 50e-6
    # a second run keeps hand edits and is itself undoable
    s.editor.set_line([(10, 0.05), (20, 0.05)])
    s.run_auto(max_ms=60)
    assert np.allclose(s.editor.twt[10:21], 0.05) and s.dirty


def test_guided_auto_pick_needs_an_altitude():
    tr, truth = synthetic_traces(n_traces=60)
    s = SbpSession(tr)
    s.run_auto(guide_altitude=True)
    assert np.nanmedian(np.abs(s.editor.twt - truth)) < 2 * 50e-6
    tr2 = tr.with_data(tr.data)
    tr2.aux = {}
    with pytest.raises(SessionError, match="altitude"):
        SbpSession(tr2).run_auto(guide_altitude=True)


def test_draw_with_and_without_snap_and_undo(line):
    tr, truth = line
    s = SbpSession(tr)
    s.run_auto(max_ms=60)
    n = s.draw([(100, truth[100] + 0.0015), (120, truth[120] + 0.0015)], snap=True, window_ms=3.0)
    assert n > 0 and np.nanmax(np.abs(s.editor.twt[100:121] - truth[100:121])) < 3 * 50e-6
    s.draw([(100, 0.02), (120, 0.02)])
    assert np.allclose(s.editor.twt[100:121], 0.02)
    assert s.editor.undo() and s.editor.undo() and not s.editor.edited.any()
    assert s.snap_range(100, 140, 2.0) >= 0


def test_info_at_reports_the_trace_distance_depth_and_pick(line):
    tr, truth = line
    s = SbpSession(tr)
    s.run_auto(max_ms=60)
    s.editor.set_line([(50, 0.04), (52, 0.04)])
    info = s.info_at(50.4, 0.04)
    assert info["trace"] == 50 and info["file_trace"] == 50 and info["depth_m"] == pytest.approx(30.0)
    assert info["edited"] is True and info["pick_depth_m"] == pytest.approx(30.0) and info["distance_m"] == pytest.approx(25.0, rel=0.1)
    assert "altitude_m" in info and "time" in info
    far = s.info_at(-30, 0.01)  # off the left edge: the first trace
    assert far["trace"] == 0
    assert s.info_at(10**6, 0.01)["trace"] == tr.n_traces - 1


def test_save_and_reopen_from_a_segy_file(tmp_path, line):
    tr, truth = line
    path = str(tmp_path / "line.sgy")
    sbp.to_segy(tr, path)
    s = SbpSession.from_file(path)
    assert s.traces.n_traces == tr.n_traces and not s.dirty and s.sidecar.endswith("line.sgy.sbppick.json")
    s.editor.set_line([(30, 0.05), (40, 0.05)])
    assert s.dirty
    out = s.save()
    assert os.path.isfile(out) and not s.dirty
    s2 = SbpSession.from_file(path)
    assert np.allclose(s2.editor.twt, s.editor.twt, equal_nan=True) and s2.editor.edited_runs() == [(30, 41)]
    assert any("was loaded" in n for n in s2.notes)
    s3 = SbpSession.from_file(path, use_sidecar=False)  # asked not to use it
    assert not s3.editor.edited.any()
    csv_path = s2.export_csv(str(tmp_path / "pick.csv"))
    assert open(csv_path).read().splitlines()[0].endswith(",edited")


def test_a_pick_file_for_another_line_is_not_used(tmp_path, line):
    tr, _ = line
    path = str(tmp_path / "line.sgy")
    sbp.to_segy(tr, path)
    sbpedit.PickEditor(np.full(7, 0.03)).save(sbpedit.sidecar_path(path))
    s = SbpSession.from_file(path)
    assert any("was not used" in n for n in s.notes) and s.editor.n_traces == tr.n_traces
    assert np.isfinite(s.editor.twt).any()  # the automatic pick was run instead
    assert [f for f in os.listdir(tmp_path) if ".damaged-" in f]  # and the other file was kept


def test_bad_inputs(tmp_path, line):
    tr, _ = line
    with pytest.raises(SessionError, match="extension"):
        SbpSession.from_file(str(tmp_path / "x.txt"))
    with pytest.raises(SessionError, match="two traces"):
        SbpSession(tr.subset(slice(0, 1)))
    with pytest.raises(SessionError, match="different number"):
        SbpSession(tr, editor=sbpedit.PickEditor(np.zeros(3)))
    with pytest.raises(SessionError, match="file name"):
        SbpSession(tr).save()


def test_palettes():
    for name in ("gray_r", "gray", "viridis", "nonexistent_map"):
        lut = palette_lut(name)
        assert lut.shape == (256, 3) and lut.dtype == np.uint8
    assert palette_lut("gray_r")[0].tolist() == [255, 255, 255] and palette_lut("gray")[255].tolist() == [255, 255, 255]
