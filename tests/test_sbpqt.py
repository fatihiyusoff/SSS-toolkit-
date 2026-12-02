"""The Qt sub-bottom window. Skipped when PySide6 is not installed; runs without a screen (offscreen)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6 import QtCore, QtWidgets, QtTest  # noqa: E402

from sidescan import sbp, sbpqt  # noqa: E402
from sidescan.sbpsession import SbpSession, synthetic_traces  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture()
def window(app):
    win = sbpqt.SbpWindow()
    tr, _ = synthetic_traces(n_traces=240, seed=3)
    ses = SbpSession(tr)
    ses.run_auto(max_ms=70)
    win.load_session(ses)
    win.resize(1100, 650)
    win.show()
    app.processEvents()
    yield win
    ses._saved_version = ses.editor.version  # do not ask about unsaved work on close
    win.close()


def test_the_built_in_selftest_passes(app, tmp_path):
    ok, lines = sbpqt.selftest(None, png=str(tmp_path / "w.png"))
    assert ok, "\n".join(lines)
    assert (tmp_path / "w.png").stat().st_size > 5000


def test_window_shows_the_line_and_tracks_unsaved_work(window, app):
    assert "synthetic" in window.windowTitle() and not window.windowTitle().startswith("*")
    window.session.editor.set_line([(10, 0.05), (20, 0.05)])
    window._pick_changed()
    assert window.windowTitle().startswith("*") and window.a_undo.isEnabled()
    window.undo()
    assert not window.a_undo.isEnabled() and window.a_redo.isEnabled()


def test_zoom_pan_and_fit_keep_the_view_inside_the_section(window):
    v = window.view
    full = (v.vp.x0, v.vp.x1, v.vp.y0, v.vp.y1)
    v.zoom_at(300, 200, 4.0, 4.0)
    assert (v.vp.x1 - v.vp.x0) < 0.3 * (full[1] - full[0])
    v.vp.pan_px(1e6, 1e6)
    assert v.vp.x0 >= full[0] and v.vp.y0 >= full[2]
    a, b = v.visible_traces()
    assert 0 <= a < b <= 240
    v.fit()
    assert (v.vp.x0, v.vp.x1, v.vp.y0, v.vp.y1) == full


def test_mouse_drag_draws_and_restore_tool_gives_the_automatic_pick_back(window, app):
    v, ses = window.view, window.session
    r = v.plot_rect()
    y = float(np.nanmedian(ses.editor.twt))

    def pt(trace):
        px, py = v.vp.to_px(trace, y + 0.004)
        return QtCore.QPoint(int(r.left() + float(px)), int(r.top() + float(py)))

    v.tool = "draw"
    QtTest.QTest.mousePress(v, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier, pt(30))
    QtTest.QTest.mouseMove(v, pt(45))
    QtTest.QTest.mouseMove(v, pt(60))
    QtTest.QTest.mouseRelease(v, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier, pt(60))
    assert ses.editor.edited[35:55].all() and np.allclose(ses.editor.twt[35:55], y + 0.004, atol=3e-4)
    v.tool = "restore"
    QtTest.QTest.mousePress(v, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier, pt(20))
    QtTest.QTest.mouseMove(v, pt(70))
    QtTest.QTest.mouseRelease(v, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier, pt(70))
    assert not ses.editor.edited[30:61].any() and np.allclose(ses.editor.twt[30:61], ses.editor.auto[30:61], equal_nan=True)


def test_escape_cancels_a_polyline(window):
    v, ses = window.view, window.session
    v.tool = "polyline"
    r = v.plot_rect()
    QtTest.QTest.mouseClick(v, QtCore.Qt.MouseButton.LeftButton, QtCore.Qt.KeyboardModifier.NoModifier, QtCore.QPoint(r.left() + 50, r.top() + 60))
    assert v._poly
    QtTest.QTest.keyClick(v, QtCore.Qt.Key.Key_Escape)
    assert not v._poly and not ses.editor.edited.any()


def test_cursor_text_reports_the_trace(window, app):
    got = []
    window.view.cursorText.connect(got.append)
    r = window.view.plot_rect()
    QtTest.QTest.mouseMove(window.view, QtCore.QPoint(r.left() + 100, r.top() + 100))
    assert got and "trace" in got[-1] and "ms" in got[-1]


def test_open_a_file_in_the_background_and_save_beside_it(app, tmp_path):
    tr, _ = synthetic_traces(n_traces=120, seed=4)
    path = str(tmp_path / "line.sgy")
    sbp.to_segy(tr, path)
    win = sbpqt.SbpWindow()
    win.open_file(path)
    for _ in range(300):  # the reading runs in a thread: wait for it
        app.processEvents()
        QtTest.QTest.qWait(20)
        if win.session is not None:
            break
    assert win.session is not None and win.session.traces.n_traces == 120
    win.session.editor.set_line([(5, 0.05), (9, 0.05)])
    assert win.save() and os.path.isfile(path + ".sbppick.json")
    win.close()
    for w in list(win._workers):
        w.wait(2000)


def test_render_options_change_the_picture(window):
    before = window.view.image.pixels.copy()
    window.gain_box.setChecked(False)
    window.range_db.setValue(25)
    im = window.session.render(**window._render_args())
    window.view.set_image(im, "magma", keep_view=True)
    assert not np.array_equal(before, im.pixels)


def test_selftest_on_a_real_file_writes_nothing_beside_it(app, tmp_path):
    tr, _ = synthetic_traces(n_traces=260, seed=5)
    path = str(tmp_path / "line.sgy")
    sbp.to_segy(tr, path)
    before = sorted(os.listdir(tmp_path))
    ok, lines = sbpqt.selftest(path, png=str(tmp_path.parent / "st.png"))
    assert ok, "\n".join(lines)
    assert sorted(os.listdir(tmp_path)) == before
