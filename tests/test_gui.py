"""GUI logic tests. tkinter is not required: the window itself is only smoke-tested with a stub."""
import os
import sys
from unittest import mock

import numpy as np
import pytest

from sidescan import gui
from sidescan import viewer as V

S = {"stream": "sub21  (240 pings)", "pixel": "0.2", "method": "kalman", "window": "120", "sigma": "",
     "accel": "0.01", "fwd": "0", "stbd": "1", "latency": "0", "layback": "0",
     "nav_csv": True, "nav_qc": True, "float": False}


def test_list_sonar_files_finds_nested_and_ignores_others(tmp_path):
    (tmp_path / "a.JSF").write_bytes(b"x")
    (tmp_path / "b.txt").write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.xtf").write_bytes(b"x")
    (tmp_path / "sub" / "deep" / "deeper").mkdir(parents=True)
    (tmp_path / "sub" / "deep" / "deeper" / "d.jsf").write_bytes(b"x")
    got = gui.list_sonar_files(str(tmp_path))
    assert got == ["a.JSF", os.path.join("sub", "c.xtf")]


def test_build_argv_mosaic_kalman():
    argv, png = gui.build_argv("mosaic", os.path.join("d", "line 1.jsf"), "out", S)
    assert argv[:2] == ["mosaic", os.path.join("d", "line 1.jsf")]
    assert argv[argv.index("--stream") + 1] == "sub21"
    assert argv[argv.index("--pixel") + 1] == "0.2"
    assert argv[argv.index("--nav-method") + 1] == "kalman"
    assert argv[argv.index("--offset-stbd") + 1] == "1.0"
    assert "--nav-csv" in argv and "--nav-qc" in argv and "--float" not in argv and "--usbl-sigma" not in argv
    assert png == os.path.join("out", "line 1.sub21.mosaic.png")


def test_build_argv_window_and_sigma():
    argv, _ = gui.build_argv("mosaic", "x.jsf", "o", {**S, "method": "window", "window": "90"})
    assert argv[argv.index("--nav-window") + 1] == "90.0" and "--nav-accel" not in argv
    argv, png = gui.build_argv("navfilter", "x.jsf", "o", {**S, "sigma": "8"})
    assert argv[argv.index("--usbl-sigma") + 1] == "8.0"
    assert png == os.path.join("o", "x.sub21.navfilter.navqc.png")


def test_build_argv_waterfall_info_and_errors():
    argv, png = gui.build_argv("waterfall", "x.jsf", "o", S)
    assert "--ground" in argv and png.endswith("x.sub21.waterfall.png")
    assert gui.build_argv("info", "x.jsf", "o", S) == (["info", "x.jsf"], None)
    with pytest.raises(ValueError, match="Pixel size"):
        gui.build_argv("mosaic", "x.jsf", "o", {**S, "pixel": "abc"})
    with pytest.raises(ValueError):
        gui.build_argv("nope", "x.jsf", "o", S)


def test_scan_and_run_cli_on_a_real_file(jsf_path, tmp_path):
    fmt, streams = gui.scan_streams(str(jsf_path))
    assert fmt == "jsf" and streams["sub20"] > 0
    log = []
    assert gui.run_cli(["info", str(jsf_path)], log.append) == 0
    assert "JSF" in "".join(log)
    # an end-to-end mosaic through the same path the buttons use
    argv, png = gui.build_argv("mosaic", str(jsf_path), str(tmp_path), {**S, "stream": "sub20", "pixel": "0.5", "stbd": "1"})
    log.clear()
    assert gui.run_cli(argv, log.append) == 0, "".join(log)
    assert os.path.exists(png) and (tmp_path / (os.path.basename(png)[:-4] + ".tif")).exists()
    # errors are reported, not raised
    log.clear()
    assert gui.run_cli(["info", str(tmp_path / "missing.jsf")], log.append) != 0
    assert "error" in "".join(log).lower()


def test_window_code_runs_against_a_stub_toolkit(tmp_path, jsf_path):
    stub = mock.MagicMock()
    mods = {"tkinter": stub, "tkinter.ttk": stub.ttk, "tkinter.filedialog": stub.filedialog, "tkinter.simpledialog": stub.simpledialog}
    with mock.patch.dict(sys.modules, mods):
        root = mock.MagicMock()
        app = gui.App(root, str(tmp_path))  # empty folder: nothing to process
        assert app.paths == [] or app.paths is not None
        app.zoom_all()
        app.open_waterfall()  # no selection: only logs
        win = gui.WaterfallWindow(app, str(jsf_path), V.Settings())
        win.close()


def test_export_argv_uses_window_settings(tmp_path):
    st = V.Settings(nav_accel=0.003, offset_stbd=1.0, usbl_sigma=5.0)
    argv, png = gui.export_argv("mosaic", "x.jsf", str(tmp_path), "sub21", st, 0.2)
    assert argv[argv.index("--nav-accel") + 1] == "0.003"
    assert argv[argv.index("--offset-stbd") + 1] == "1.0"
    assert argv[argv.index("--usbl-sigma") + 1] == "5.0"
    assert argv[argv.index("--pixel") + 1] == "0.2" and "--nav-csv" in argv
    assert png.endswith("x.sub21.mosaic.png")


class _Var:
    def __init__(self, value=None):
        self._v = value

    def get(self):
        return self._v

    def set(self, v):
        self._v = v


def test_window_event_flow_with_working_variables(tmp_path, jsf_path):
    """Drive the window's own handlers (load -> background processing -> poll -> redraw -> select ->
    waterfall) with plain variables and a fake canvas, so message formats and handler wiring are checked."""
    import shutil
    import time

    shutil.copy(jsf_path, tmp_path / "lineA.jsf")
    shutil.copy(jsf_path, tmp_path / "lineB.jsf")
    stub = mock.MagicMock()
    stub.StringVar = lambda value="": _Var(value)
    stub.BooleanVar = lambda value=False: _Var(value)
    stub.DoubleVar = lambda value=0.0: _Var(value)
    mods = {"tkinter": stub, "tkinter.ttk": stub.ttk, "tkinter.filedialog": stub.filedialog,
            "tkinter.simpledialog": stub.simpledialog, "PIL.ImageTk": mock.MagicMock()}
    with mock.patch.dict(sys.modules, mods):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        app.import_paths([str(tmp_path / "lineA.jsf"), str(tmp_path / "lineB.jsf")])
        assert _wait(app, lambda: len(app.raws) == 2) and not app.results      # imported = raw, nothing processed yet
        app.process_paths(app.paths)
        assert _wait(app, lambda: len(app.results) == 2), "background processing did not finish"
        app._poll()
        assert app.selected is not None and app.n_done == 2
        app._redraw()  # renders both mosaics
        # click on the first line's track: selects it
        lines, paths = app._done()
        sx, sy = app.view.screen(lines[0].track_E[10], lines[0].track_N[10], 900, 600)
        ev = mock.MagicMock(x=float(sx), y=float(sy), delta=120)
        app._press(ev)
        app._release(ev)
        assert app.selected in paths
        app._wheel(ev)
        app._drag(mock.MagicMock(x=ev.x + 30, y=ev.y + 10))
        app._motion(ev)
        app.zoom_all()
        app.open_waterfall()
        assert len(app.windows) == 1
        app.windows[0].close()
        # settings errors are reported, not raised
        app.v["nav_accel"].set("abc")
        assert app._settings() is None
        app.stop()


def test_build_tree_groups_folders_under_common_root(tmp_path):
    a = str(tmp_path / "survey" / "day1" / "L1.jsf")
    b = str(tmp_path / "survey" / "day1" / "L2.jsf")
    c = str(tmp_path / "survey" / "day2" / "sub" / "L3.xtf")
    root, items = gui.build_tree([c, b, a])
    assert root == str(tmp_path / "survey")
    ids = {i[0]: i for i in items}
    assert items[0] == ("dir:" + root, "", "survey", "dir")
    assert ids["dir:" + root + os.sep + "day1"][1] == "dir:" + root
    assert ids["dir:" + os.path.join(root, "day2", "sub")][1] == "dir:" + os.path.join(root, "day2")
    assert ids[a][1] == "dir:" + os.path.join(root, "day1") and ids[a][3] == "file" and ids[a][2] == "L1.jsf"
    assert ids[c][1] == "dir:" + os.path.join(root, "day2", "sub")
    # parents always listed before their children (Treeview needs that order)
    seen = set()
    for iid, parent, _t, _k in items:
        assert parent == "" or parent in seen
        seen.add(iid)


def test_build_tree_single_folder_and_single_file(tmp_path):
    root, items = gui.build_tree([str(tmp_path / "a.jsf")])
    assert root == str(tmp_path) and [i[3] for i in items] == ["dir", "file"]


def test_folder_state():
    assert gui.folder_state([True, True]) is True
    assert gui.folder_state([False, False]) is False
    assert gui.folder_state([True, False]) is None
    assert gui.folder_state([]) is False


def test_line_properties_and_grid_render(jsf_path):
    import numpy as np

    ln = V.process_line(str(jsf_path), V.Settings(overview_px=0.5))
    rows = dict(V.line_properties(ln))
    for key in ("File", "Pings", "Start (UTC)", "Length", "Mean speed", "Mean heading", "Navigation", "UTM zone", "Coverage"):
        assert key in rows, key
    assert rows["File"] == ln.name and rows["Pings"] == str(ln.n_pings)
    assert ln.info["length_m"] > 0 and 0 <= ln.info["heading_deg"] < 360
    assert all(isinstance(v, str) and v for v in rows.values())
    w, h = 700, 500
    view = V.View()
    view.fit([ln], w, h)
    plain = np.asarray(V.render_overview([ln], view, w, h, grid=False)).astype(int)
    gridded = np.asarray(V.render_overview([ln], view, w, h, grid=True)).astype(int)
    assert plain.shape == gridded.shape == (h, w, 3)
    assert np.abs(plain - gridded).sum() > 0  # grid lines and labels were drawn


def _wait(app, cond, secs=120):
    import time

    end = time.time() + secs
    while not cond() and time.time() < end:
        app._poll()
        time.sleep(0.03)
    app._poll()
    return cond()


def _stub_app():
    stub = mock.MagicMock()
    stub.StringVar = lambda value="": _Var(value)
    stub.DoubleVar = lambda value=0.0: _Var(value)
    stub.BooleanVar = lambda value=False: _Var(value)
    mods = {"tkinter": stub, "tkinter.ttk": stub.ttk, "tkinter.filedialog": stub.filedialog,
            "tkinter.simpledialog": stub.simpledialog, "PIL.ImageTk": mock.MagicMock()}
    return mods


def _row_tags(app, iid):
    """Tags last set on a tree row (the tree is a mock)."""
    tags = [c.kwargs["tags"] for c in app.tree.item.call_args_list if c.args and c.args[0] == iid and "tags" in c.kwargs]
    return tags[-1] if tags else None


def test_import_keeps_files_raw_until_processed_and_processed_rows_turn_bold(tmp_path, jsf_path):
    import shutil

    pa, pb, pc = (str(tmp_path / n) for n in ("A.jsf", "B.jsf", "C.jsf"))
    for p in (pa, pb, pc):
        shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        assert app.kind[gui.LAYER] == "layer" and app.children[gui.LAYER] == []
        assert app.auto_process.get() is False
        app.import_paths([pa, pb])
        assert app.children[gui.LAYER] == sorted([pa, pb]) and all(app.kind[p] == "file" for p in (pa, pb))
        assert _wait(app, lambda: len(app.raws) == 2)
        assert not app.results and _row_tags(app, pa) == ("raw",)
        assert app.status_text[pa].startswith("raw") and "kHz" in app.stream_text[pa]
        # a raw file still has a picture: its header track, selectable on the map
        raws, rpaths = app._raw_tracks()
        assert set(rpaths) == {pa, pb} and raws[0].E.size > 10
        app._zoom_everything()
        app._redraw()
        sx, sy = app.view.screen(raws[0].E[len(raws[0].E) // 2], raws[0].N[len(raws[0].E) // 2], 900, 600)
        assert app._select_at(float(sx), float(sy)) and app.selected == rpaths[0]
        rows = dict(V.raw_properties(app.raws[app.selected]))
        assert rows["Format"] == "JSF" and "Stream sub20" in rows
        # unticking hides the raw track; importing the same file again is refused; a third file is added
        app._toggle(pb)
        assert [p for p in app._raw_tracks()[1]] == [pa]
        app._toggle(pb)
        app.import_paths([pa, pc])
        assert app.paths.count(pa) == 1 and pc in app.paths and _wait(app, lambda: len(app.raws) == 3)
        # processing is manual: only the chosen file is processed and its row turns bold
        app.process_paths([pa])
        assert _row_tags(app, pa) == ("busy",)
        assert _wait(app, lambda: pa in app.results)
        assert _row_tags(app, pa) == ("done",) and _row_tags(app, pb) == ("raw",) and pb not in app.results
        assert [p for p in app._raw_tracks()[1]] == [pb, pc]                 # processed file shows its mosaic, not the raw line
        assert app._done()[1] == [pa]
        # reprocess keeps the old mosaic visible but the row is not bold while it runs
        app.process_paths([pa])
        assert _row_tags(app, pa) == ("busy",)
        assert _wait(app, lambda: app.state.get(pa) == "done") and _row_tags(app, pa) == ("done",)
        # the layer checkbox, the file checkbox and removal
        app._toggle(gui.LAYER)
        assert not any(app.checked.values())
        app._toggle(gui.LAYER)
        assert all(app.checked.values()) and not [p for p in app.state if app.state[p] == "queued"]
        app.remove_paths([pc])
        assert pc not in app.paths and pc not in app.raws and app.children[gui.LAYER] == [pa, pb]
        app.remove_all()
        assert app.paths == [] and app.results == {} and app.children[gui.LAYER] == []


def test_auto_process_is_an_option_and_the_process_dialog_targets_ticked_files(tmp_path, jsf_path):
    import shutil

    p = str(tmp_path / "A.jsf")
    shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        app.auto_process.set(True)
        app.import_paths([p])
        assert _wait(app, lambda: p in app.results)                       # processed by itself
        assert _row_tags(app, p) == ("done",)
        # a bad setting stops processing with a message instead of a crash
        app.v["bottom_method"].set("fixed")
        app.v["bottom_fixed"].set("")
        assert app._settings() is None
        app.v["bottom_fixed"].set("12")
        st = app._settings()
        assert st.bottom_method == "fixed" and st.bottom_fixed_m == 12.0
        app.v["gain_method"].set("agc"); app.egn_robust.set(True)
        st = app._settings()
        assert st.gain_method == "agc" and st.egn_robust is True
        app.process_dialog([])                                           # nothing ticked: just a message
        app.process_dialog([p])                                          # builds the dialog on the stub toolkit


def test_settings_heading_fields_parse_and_reach_build_track():
    st = V.Settings.from_strings({"heading_mode": "raw", "heading_offset": "11.6", "heading_smooth": "10"})
    kw = st.track_kwargs()
    assert kw["heading_mode"] == "raw" and kw["heading_offset_deg"] == 11.6 and kw["heading_options"] == {"smooth_s": 10.0}
    assert V.Settings.from_strings({"heading_offset": " AUTO "}).heading_offset == "auto"
    assert V.Settings.from_strings({}).track_kwargs()["heading_options"] is None
    with pytest.raises(ValueError, match="Heading offset"):
        V.Settings.from_strings({"heading_offset": "north"})
    with pytest.raises(ValueError, match="heading mode"):
        V.Settings.from_strings({"heading_mode": "x"})


def test_process_line_reports_heading_vs_course(jsf_path):
    ln = V.process_line(str(jsf_path), V.Settings(overview_px=0.5, heading_offset="auto"))
    rows = dict(V.line_properties(ln))
    assert "Heading vs course" in rows and "applied" in rows["Heading vs course"]


def _fake_line(name, west, north_edge, val, shape=(60, 60), px=1.0):
    ln = V.LineData(path=name, name=name, stream="s", freq_hz=1e5, n_pings=1, zone=50, north=False,
                    img=np.full(shape, val, np.uint8), west=west, north_edge=north_edge, pixel_m=px,
                    track_E=np.array([west, west + shape[1]]), track_N=np.array([north_edge - 30.0] * 2),
                    t_start=0.0, t_end=1.0)
    return ln


def test_overlap_modes_and_swipe():
    A = _fake_line("A", 0.0, 100.0, 200)      # bright, drawn first
    B = _fake_line("B", 30.0, 100.0, 100)     # dark, overlaps A on x = 30..60
    view = V.View(cx=45.0, cy=70.0, scale=1.0)
    w, h = 90, 60

    def px(im, x, y):
        return int(np.asarray(im)[y, x, 0])

    # cover: the top line hides the other; selecting A raises it
    im = V.render_overview([A, B], view, w, h, tracks=False, labels=False, mode="cover", raise_selected=False)
    assert px(im, 45, 10) == 100 and px(im, 10, 10) == 200 and px(im, 80, 10) == 100
    im = V.render_overview([A, B], view, w, h, selected=0, tracks=False, labels=False, mode="cover")
    assert px(im, 45, 10) == 200
    # shine-through: each line has the opacity, features of both show; opacity 1 = cover, 0 = only what is below
    im = V.render_overview([A, B], view, w, h, selected=1, tracks=False, labels=False, mode="shine", opacity=0.25)
    assert abs(px(im, 45, 10) - (0.25 * 100 + 0.75 * 200)) <= 1 and px(im, 10, 10) == 200 and px(im, 80, 10) == 100
    im = V.render_overview([A, B], view, w, h, selected=1, tracks=False, labels=False, mode="shine", opacity=1.0)
    assert px(im, 45, 10) == 100
    # average: opacity is the weight of the top (selected) line
    for sel, op, want in ((1, 0.5, 150), (1, 0.8, 120), (0, 0.8, 180)):
        im = V.render_overview([A, B], view, w, h, selected=sel, tracks=False, labels=False, mode="average", opacity=op)
        assert abs(px(im, 45, 10) - want) <= 1, (sel, op, px(im, 45, 10))
        assert px(im, 10, 10) == 200 and px(im, 80, 10) == 100       # single-coverage pixels are untouched
    with pytest.raises(ValueError):
        V.render_overview([A], view, w, h, mode="blend")
    # swipe: the selected (top) line B is hidden right of the divider, so A shows through there
    im = V.render_overview([A, B], view, w, h, selected=1, tracks=False, labels=False, mode="cover", swipe=("v", 50.0))
    assert px(im, 40, 10) == 100 and px(im, 55, 10) == 200 and px(im, 80, 10) == 28    # B-only area right of it: background
    im = V.render_overview([A, B], view, w, h, selected=1, tracks=False, labels=False, mode="cover", swipe=("h", 20.0))
    assert px(im, 45, 10) == 100 and px(im, 45, 55) == 200
    # the divider is drawn
    assert px(V.render_overview([A, B], view, w, h, selected=1, tracks=False, labels=False, swipe=("v", 50.0)), 50, 5) == 255
    # click cycling support
    assert V.hit_lines([A, B], view, w, h, 45, 30) == [1, 0] and V.hit_lines([A, B], view, w, h, 45, 30, top=0) == [0, 1]
    assert V.hit_lines([A, B], view, w, h, 10, 10) == [0] and V.hit_lines([A, B], view, w, h, 80, 10) == [1]


def test_pick_next_cycles_through_overlapping_lines():
    from sidescan import editor as ED

    assert ED.pick_next([], 0) is None and ED.pick_next([2, 0, 1], None) == 2 and ED.pick_next([2, 0, 1], 5) == 2
    assert [ED.pick_next([2, 0, 1], s) for s in (0, 1, 2)] == [1, 2, 0]


def test_map_controller_swipe_pan_and_modes():
    from sidescan import editor as ED

    mc = ED.MapController()
    w, h = 400, 300
    assert mc.swipe_tuple(w, h) is None and mc.overview_kwargs(w, h)["mode"] == "cover"
    mc.set_mode("average"); mc.set_opacity(140)
    assert mc.mode == "average" and mc.opacity == 1.0
    mc.set_opacity(-5); assert mc.opacity == 0.0
    with pytest.raises(ValueError):
        mc.set_mode("x")
    # plain drag pans, a click without movement is a click
    c0 = (mc.view.cx, mc.view.cy)
    assert mc.press(100, 100, w, h) == "pan" and mc.drag(130, 110, w, h) == "pan" and mc.release(130, 110, w, h) == "none"
    assert (mc.view.cx, mc.view.cy) != c0
    mc.press(50, 50, w, h); mc.drag(51, 50, w, h)
    assert mc.release(51, 50, w, h) == "click"            # a 1 px wobble is still a click (tolerance 4 px)
    mc.press(50, 50, w, h)
    assert mc.release(50, 50, w, h) == "click"
    # swipe: a drag anywhere moves the divider, shift/middle button pans instead
    mc.swipe_on = True
    assert mc.swipe_tuple(w, h) == ("r", 200.0)
    assert mc.press(120, 40, w, h) == "swipe" and mc.swipe_tuple(w, h) == ("r", 120.0)
    assert mc.drag(260, 60, w, h) == "swipe" and mc.swipe_tuple(w, h)[1] == 260.0
    assert mc.release(260, 60, w, h) == "none"
    mc.drag(5000, 0, w, h)                                   # no active press: ignored
    assert mc.press(10, 10, w, h, pan=True) == "pan"
    mc.swipe_orient = "h"; mc.swipe_pos = None
    assert mc.swipe_tuple(w, h) == ("h", 150.0)
    assert mc.press(10, 500, w, h) == "swipe" and mc.swipe_tuple(w, h)[1] == 300.0   # clamped to the window
    # the four edges: left/right move the divider along x, top/bottom along y
    for side, want in (("l", 200.0), ("r", 200.0), ("t", 150.0), ("b", 150.0)):
        mc.swipe_orient = side; mc.swipe_pos = None
        assert mc.swipe_tuple(w, h) == (side, want)
    mc.swipe_orient = "t"
    assert mc.press(10, 80, w, h) == "swipe" and mc.swipe_tuple(w, h) == ("t", 80.0)
    mc.release(10, 80, w, h)
    with pytest.raises(ValueError):
        V.swipe_axis("x")


def test_swipe_from_each_of_the_four_sides():
    A = _fake_line("A", 0.0, 100.0, 200, shape=(100, 100))
    B = _fake_line("B", 0.0, 100.0, 100, shape=(100, 100))     # same footprint, selected (top) line
    view = V.View(cx=50.0, cy=50.0, scale=1.0)
    w, h = 100, 100

    def px(im, x, y):
        return int(np.asarray(im)[y, x, 0])

    def img(side, pos):
        return V.render_overview([A, B], view, w, h, selected=1, tracks=False, labels=False, swipe=(side, pos))

    # the strip between the edge and the divider shows the line beneath (A = 200); the rest still shows B (= 100)
    im = img("l", 30.0);  assert px(im, 10, 50) == 200 and px(im, 70, 50) == 100
    im = img("r", 70.0);  assert px(im, 90, 50) == 200 and px(im, 30, 50) == 100
    im = img("t", 30.0);  assert px(im, 90, 10) == 200 and px(im, 90, 50) == 100
    im = img("b", 90.0);  assert px(im, 90, 95) == 200 and px(im, 90, 30) == 100
    # dragging the divider toward the centre uncovers more
    assert px(img("l", 60.0), 45, 50) == 200 and px(img("l", 30.0), 45, 50) == 100


def test_app_edits_navigation_in_the_main_view_and_asks_before_leaving(tmp_path, jsf_path):
    import shutil
    import time

    from sidescan import navedit

    p = str(tmp_path / "A.jsf")
    shutil.copy(jsf_path, p)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        app.import_paths([p])
        assert _wait(app, lambda: p in app.raws)
        app.start_nav_edit()                                            # a raw file cannot be edited yet
        assert not app.mc.editing
        app.process_paths([p])
        assert _wait(app, lambda: p in app.results)
        app.root.after = lambda ms, fn=None, *a: fn() if fn else None
        app.root.after_idle = lambda fn, *a: fn()
        app._select(p)
        orig = app.results[p]
        # overlap controls reach the controller
        app.ov_mode.set("shine"); app.ov_opacity.set(30.0); app.swipe_on.set(True); app.swipe_orient.set("h"); app.ov_raise.set(False)
        app._ov_changed()
        assert (app.mc.mode, round(app.mc.opacity, 2), app.mc.swipe_on, app.mc.swipe_orient, app.mc.raise_selected) == ("shine", 0.3, True, "h", False)
        assert not app.mc.swipe_auto
        app.swipe_orient.set("auto"); app._ov_changed()
        assert app.mc.swipe_auto and app.mc.swipe_orient == "h"            # automatic: the side is the controller's, from the drag
        app.swipe_on.set(False); app._ov_changed()
        app.start_nav_edit()
        assert app.mc.editing
        st, w, h = app.mc.state, 900, 600
        app.zoom_selected()

        def at(i):
            E, N = st.track()
            x, y = app.view.screen(E[i], N[i], w, h)
            return mock.Mock(x=float(x), y=float(y), state=0)

        n = st.t.size
        for i in (n // 5, 4 * n // 5, n // 2):
            e = at(i)
            app._press(e)
            app._release(e)
        assert app.results[p].info["nav_edits"] == 1
        ve, vn = st.vertex_positions()[0][2:]
        sx, sy = (float(a) for a in app.view.screen(ve, vn, w, h))
        app._press(mock.Mock(x=sx, y=sy, state=0))
        app._drag(mock.Mock(x=sx + 25, y=sy, state=0))
        app._release(mock.Mock(x=sx + 25, y=sy, state=0))
        assert st.dirty and abs(app.results[p].track_E - orig.track_E).max() > 1.0
        # selecting another line while editing asks; cancel keeps editing
        with mock.patch("tkinter.messagebox.askyesnocancel", return_value=None, create=True):
            assert app.finish_nav_edit() is False and app.mc.editing
        side = navedit.sidecar_path(p)
        app._edit_save()
        assert os.path.exists(side) and not st.dirty
        assert app.finish_nav_edit() is True and not app.mc.editing
        assert app.results[p].edits is not None and app.results[p].info["nav_edits"] == 1
        # discard drops unsaved changes and puts the saved line back
        app.start_nav_edit()
        st = app.mc.state
        st.edits.edits[0].vertices = []
        st.changed = True
        app._rebuild_edit()
        assert st.dirty
        assert app.finish_nav_edit(save=False) is True
        assert app.results[p] is orig or app.results[p].info["nav_edits"] == 1


def test_scan_raw_summarises_headers_and_raw_tracks_draw_and_hit(jsf_path):
    raw = V.scan_raw(str(jsf_path))
    assert raw.fmt == "jsf" and raw.n_pings > 50 and raw.streams and raw.has_position and raw.lat.size > 10
    assert raw.t_end > raw.t_start and 0 <= raw.heading_deg < 360
    E, N, zone, north = V.raw_xy(raw)
    assert E.size == raw.lat.size and 1 <= zone <= 60
    E2, N2, z2, n2 = V.raw_xy(raw, zone, north)
    assert np.allclose(E, E2)
    rows = dict(V.raw_properties(raw))
    assert rows["Status"].startswith("raw") and rows["Format"] == "JSF"
    tr = V.RawTrack("A", E, N, selected=False)
    view = V.View()
    view.fit([], 600, 400, raw=[tr])
    assert view.scale > 0 and abs(view.cx - (E.min() + E.max()) / 2) < 1e-6
    plain = np.asarray(V.render_overview([], view, 600, 400, tracks=False, labels=False)).astype(int)
    drawn = np.asarray(V.render_overview([], view, 600, 400, tracks=False, labels=False, raw_tracks=[tr])).astype(int)
    assert np.abs(plain - drawn).sum() > 0
    i = len(E) // 2
    sx, sy = view.screen(E[i], N[i], 600, 400)
    assert V.hit_raw([tr], view, 600, 400, float(sx), float(sy)) == 0
    assert V.hit_raw([tr], view, 600, 400, float(sx) + 200, float(sy) + 200) is None
    with pytest.raises(Exception):
        V.scan_raw(__file__)


def test_swipe_auto_side_follows_the_drag_direction():
    from sidescan import editor as ED

    mc = ED.MapController()
    w, h = 400, 300
    mc.swipe_on = mc.swipe_auto = True

    def drag(points):
        mc.press(*points[0], w, h)
        for p in points[1:]:
            mc.drag(p[0], p[1], w, h)
        mc.release(*points[-1], w, h)
        return mc.swipe_tuple(w, h)

    assert drag([(100 + 10 * i, 150) for i in range(12)]) == ("l", 210.0)         # drag right: it comes from the left edge
    assert drag([(300 - 10 * i, 150) for i in range(12)]) == ("r", 190.0)         # drag left: from the right edge
    assert drag([(200, 50 + 10 * i) for i in range(12)]) == ("t", 160.0)          # drag down: from the top
    assert drag([(200, 250 - 10 * i) for i in range(12)]) == ("b", 140.0)         # drag up: from the bottom
    # a still pointer and 1-2 px of jitter keep the side; the divider still follows the pointer
    mc.swipe_orient = "l"
    assert drag([(100, 100), (101, 101), (100, 100), (102, 100), (101, 99)]) == ("l", 101.0)
    # a horizontal drag with a little vertical drift stays horizontal
    assert drag([(100 + 8 * i, 100 + i) for i in range(15)]) == ("l", 212.0)
    # reversing in the middle of a drag turns the side
    path = [(100 + 10 * i, 150) for i in range(8)] + [(170 - 10 * i, 150) for i in range(8)]
    assert drag(path)[0] == "r"
    # not automatic: the chosen side stays whatever the direction
    mc.swipe_auto = False
    mc.swipe_orient = "t"
    assert drag([(100 + 10 * i, 150) for i in range(12)])[0] == "t"
