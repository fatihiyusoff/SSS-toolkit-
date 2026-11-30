"""Manual nav edits: data model, application to a track, editor logic, persistence, CLI and viewer hookup."""
import json
import os
import shutil

import numpy as np
import pytest

import sidescan as ss
from sidescan import editor as ED
from sidescan import navedit as NE
from sidescan import viewer as V


def test_edit_is_zero_at_anchors_smooth_and_hits_its_vertex():
    e = NE.NavEdit(100.0, 200.0)
    e.add_vertex(150.0, 6.0, -3.0)
    t = np.linspace(80, 220, 1401)
    dE, dN = e.correction(t)
    assert abs(dE[t < 100]).max() == 0 and abs(dE[t > 200]).max() == 0 and abs(dN[t > 200]).max() == 0
    i100, i150, i200 = (np.argmin(abs(t - x)) for x in (100, 150, 200))
    assert abs(dE[i100]) < 1e-12 and abs(dE[i200]) < 1e-12 and abs(dE[i150] - 6.0) < 1e-9 and abs(dN[i150] + 3.0) < 1e-9
    assert dE.max() <= 6.0 + 1e-9 and dE.min() >= 0.0            # no overshoot
    assert np.abs(np.diff(dE)).max() < 0.2                        # no jumps (steps of 0.1 s)


def test_new_vertex_starts_on_the_current_curve_and_vertices_are_validated():
    e = NE.NavEdit(0.0, 100.0)
    e.add_vertex(50.0, 4.0, 0.0)
    i = e.add_vertex(25.0)                                        # no offset: stays on the existing curve
    want = e.correction(np.array([25.0]))[0][0]
    assert abs(e.vertices[i][1] - want) < 1e-9
    assert e.add_vertex(25.2) == i                               # within 0.5 s: reused
    with pytest.raises(ValueError):
        e.add_vertex(100.0)
    with pytest.raises(ValueError):
        NE.NavEdit(10.0, 10.5)
    with pytest.raises(ValueError):
        NE.NavEdit(0.0, 10.0, [[20.0, 1.0, 1.0]])


def test_edit_set_rejects_overlap_and_round_trips_through_json(tmp_path):
    es = NE.NavEditSet(zone=10, north=True)
    a = es.add_edit(300, 100)                                    # given in reverse order
    es.edits[a].add_vertex(200, 2.0, 1.0)
    with pytest.raises(ValueError, match="overlaps"):
        es.add_edit(250, 400)
    b = es.add_edit(300, 400)                                    # touching is fine
    assert es.find(150) == 0 and es.find(350) == b and es.find(50) is None
    p = tmp_path / "x.navedit.json"
    es.save(p)
    back = NE.NavEditSet.load(p)
    assert back.zone == 10 and len(back.edits) == 2 and back.edits[0].vertices == [[200.0, 2.0, 1.0, 0.0]]
    t = np.linspace(0, 450, 91)
    assert np.allclose(es.correction(t)[0], back.correction(t)[0])
    d = json.loads(p.read_text()); d["version"] = 9
    with pytest.raises(ValueError):
        NE.NavEditSet.from_dict(d)
    assert NE.load_for(tmp_path / "none.jsf") is None
    assert NE.sidecar_path("a/b.jsf") == "a/b.jsf.navedit.json"


@pytest.fixture(scope="module")
def port(jsf_path):
    return ss.build_waterfalls(list(ss.read_pings(jsf_path)), stream="sub20")[0]


def test_apply_to_track_shifts_only_the_edited_stretch(port):
    tr = ss.build_track(port, heading_source="header")
    t0, t1 = float(tr.time[40]), float(tr.time[160])
    es = NE.NavEditSet(tr.zone, tr.north)
    es.edits[es.add_edit(t0, t1)].add_vertex(float(tr.time[100]), 5.0, -2.0)
    new = NE.apply_to_track(tr, es)
    dE, dN = new.E - tr.E, new.N - tr.N
    assert np.allclose(dE[:41], 0) and np.allclose(dE[160:], 0) and abs(dE[100] - 5.0) < 1e-6 and abs(dN[100] + 2.0) < 1e-6
    assert np.array_equal(new.heading_deg, tr.heading_deg)
    via = ss.build_track(port, heading_source="header", nav_edits=es)
    assert np.allclose(via.E, new.E) and via.n_edits == 1
    bad = NE.NavEditSet(zone=tr.zone + 1, north=True)
    bad.edits.append(NE.NavEdit(t0, t1, [[(t0 + t1) / 2, 1.0, 1.0]]))
    with pytest.raises(ValueError, match="zone"):
        NE.apply_to_track(tr, bad)
    assert NE.apply_to_track(tr, NE.NavEditSet(tr.zone)) is tr     # nothing to do


@pytest.fixture(scope="module")
def line(jsf_path):
    return V.process_line(str(jsf_path), V.Settings(overview_px=0.5))


def _click_at(view, w, h, st, i):
    E, N = st.track()
    x, y = view.screen(E[i], N[i], w, h)
    return float(x), float(y)


def test_editor_workflow_pick_segment_add_vertex_drag_and_rebuild(line):
    w, h = 900, 600
    view = V.View()
    view.fit([line], w, h)
    st = ED.NavEditorState(line)
    n = st.t.size
    assert st.mode == "segment"
    st.click(view, w, h, *_click_at(view, w, h, st, n // 5))
    assert st.pending is not None
    st.click(view, w, h, *_click_at(view, w, h, st, 4 * n // 5))
    assert st.mode == "vertex" and st.cur == 0 and len(st.edits.edits) == 1
    mid = n // 2
    st.click(view, w, h, *_click_at(view, w, h, st, mid))
    assert st.mode == "move" and len(st.edits.edits[0].vertices) == 1 and st.sel == (0, 0)
    ve, vn = st.vertex_positions()[0][2:]
    sx, sy = (float(a) for a in view.screen(ve, vn, w, h))
    assert st.press(view, w, h, sx, sy) and st.dragging
    target_x, target_y = sx + 20, sy - 10                          # drag 20 px right, 10 px up
    st.drag(view, w, h, target_x, target_y)
    assert st.release() and st.changed
    v = st.edits.edits[0].vertices[0]
    assert abs(v[1] - 20 * view.scale) < 1e-6 and abs(v[2] - 10 * view.scale) < 1e-6   # east +, north + (screen up)
    E, N = st.track()
    assert np.hypot(E[mid] - st.bE[mid], N[mid] - st.bN[mid]) > 1.0
    assert np.allclose(E[: n // 5], st.bE[: n // 5]) and np.allclose(E[4 * n // 5 + 1 :], st.bE[4 * n // 5 + 1 :])
    im = st.render([line], view, w, h)
    assert im.size == (w, h)
    # re-render the swath with the edit: the mosaic moves with the vertex
    new = V.rebuild_line(line, st.edits)
    assert new.info["nav_edits"] == 1 and new.info["edit_max_shift_m"] > 1.0 and new.edits is st.edits
    assert abs((new.track_E - line.track_E)).max() > 1.0
    # undo, reset, delete
    assert st.undo() is True
    st.reset_active(); st.delete_active()
    assert st.edits.edits == [] or all(not e.vertices for e in st.edits.edits)


def test_editor_clicks_far_from_the_line_do_nothing_and_vertices_can_be_deleted(line):
    w, h = 900, 600
    view = V.View(); view.fit([line], w, h)
    st = ED.NavEditorState(line)
    st.click(view, w, h, 3.0, 3.0)
    assert st.pending is None and "nav line" in st.message
    n = st.t.size
    st.click(view, w, h, *_click_at(view, w, h, st, n // 4)); st.click(view, w, h, *_click_at(view, w, h, st, 3 * n // 4))
    st.click(view, w, h, *_click_at(view, w, h, st, n // 2))
    assert len(st.edits.edits[0].vertices) == 1
    st.delete_vertex(0, 0)
    assert st.edits.edits[0].vertices == [] and st.changed
    st.set_mode("segment")
    st.click(view, w, h, *_click_at(view, w, h, st, n // 2))      # inside an existing edit: selects it
    assert st.cur == 0 and st.mode == "vertex"
    st.set_mode("segment")
    st.click(view, w, h, *_click_at(view, w, h, st, n // 8)); st.click(view, w, h, *_click_at(view, w, h, st, n // 2 + 5))
    assert "overlaps" in st.message and len(st.edits.edits) == 1
    with pytest.raises(ValueError):
        st.set_mode("fly")


def test_saved_edits_are_used_by_process_line_and_the_cli(jsf_path, tmp_path, line):
    p = tmp_path / "L.jsf"
    shutil.copy(jsf_path, p)
    base = V.process_line(str(p), V.Settings(overview_px=0.5))
    assert base.edits is None and base.info["nav_edits"] == 0
    t = line.cache["base"].time
    es = NE.NavEditSet(base.zone, base.north)
    es.edits[es.add_edit(float(t[30]), float(t[200]))].add_vertex(float(t[110]), 8.0, 0.0)
    es.save(NE.sidecar_path(p))
    edited = V.process_line(str(p), V.Settings(overview_px=0.5))
    assert edited.edits is not None and edited.info["nav_edits"] == 1 and abs(edited.info["edit_max_shift_m"] - 8.0) < 1e-6
    ignored = V.process_line(str(p), V.Settings(overview_px=0.5, use_nav_edits=False))
    assert ignored.edits is None
    wrong = NE.NavEditSet(base.zone + 2, True)
    wrong.edits.append(NE.NavEdit(float(t[30]), float(t[200]), [[float(t[110]), 1.0, 1.0]]))
    wrong.save(NE.sidecar_path(p))
    msgs = []
    again = V.process_line(str(p), V.Settings(overview_px=0.5), progress=msgs.append)
    assert again.edits is None and any("ignored" in m for m in msgs)
    # command line: the nav CSV carries the edited positions, --nav-edit none ignores them
    es.save(NE.sidecar_path(p))
    from sidescan import cli
    import csv

    runs = []

    def run(*extra):
        runs.append(extra)  # a numbered name: the arguments themselves can hold a full path, which is not a legal file name on Windows
        out = tmp_path / f"o_{len(runs)}.csv"
        code = cli.main(["navfilter", str(p), "--stream", "sub20", "--nav-csv", "-o", str(out.with_suffix("")), *extra])
        assert code == 0
        with open(str(out.with_suffix("")) + ".nav.csv") as fh:
            return np.array([float(r["easting_m"]) for r in csv.DictReader(fh)])

    e_auto, e_none = run(), run("--nav-edit", "none")
    assert np.abs(e_auto - e_none).max() > 5.0
    assert np.abs(e_auto - run("--nav-edit", NE.sidecar_path(p))).max() < 1e-6


def test_main_view_nav_editing_without_a_popup(line):
    mc = ED.MapController()
    w, h = 900, 600
    mc.view.fit([line], w, h)
    assert mc.right_click(5, 5, w, h) == "popup"
    st = mc.begin_edit(line)
    assert mc.editing and st.mode == "segment"
    E, N = st.track()

    def xy(i):
        x, y = mc.view.screen(E[i], N[i], w, h)
        return float(x), float(y)

    n = E.size
    for i in (n // 5, 4 * n // 5, n // 2):                     # the same three clicks as in the pop-up editor
        x, y = xy(i)
        mc.press(x, y, w, h)
        assert mc.release(x, y, w, h) == "edit"
    assert len(st.edits.edits[0].vertices) == 1 and st.changed
    ln1 = mc.rebuild()
    assert ln1.info["nav_edits"] == 1 and not st.changed
    ve, vn = st.vertex_positions()[0][2:]
    sx, sy = (float(a) for a in mc.view.screen(ve, vn, w, h))
    assert mc.press(sx, sy, w, h) == "vertex"
    assert mc.drag(sx + 30, sy, w, h) == "vertex"
    assert mc.release(sx + 30, sy, w, h) == "vertex"
    ln2 = mc.rebuild()
    assert abs(ln2.track_E - line.track_E).max() > 1.0
    # swipe while editing: only a drag that starts at the divider moves it; elsewhere clicks still edit
    mc.swipe_on = True
    assert mc.press(sx - 200, 40, w, h) in ("pan",) and mc.release(sx - 200, 40, w, h) in ("edit", "none")
    mid = mc.swipe_tuple(w, h)[1]
    assert mc.press(mid + 3, 100, w, h) == "swipe"
    mc.release(mid + 3, 100, w, h)
    im = mc.render([ln2], 0, w, h)
    assert im.size == (w, h)
    # right-click on the vertex deletes it
    ve, vn = st.vertex_positions()[0][2:]
    sx, sy = (float(a) for a in mc.view.screen(ve, vn, w, h))
    assert mc.right_click(sx, sy, w, h) == "vertex" and st.edits.edits[0].vertices == []
    # save writes the sidecar next to the data; an empty edit set removes it again
    st.edits.edits[0].add_vertex(float((st.edits.edits[0].t0 + st.edits.edits[0].t1) / 2), 3.0, 0.0)
    side = mc.save()
    assert os.path.exists(side) and not st.dirty
    st.delete_active()
    assert mc.save() == side and not os.path.exists(side)
    assert mc.end_edit(keep=False) is line and not mc.editing




def test_heading_channel_of_an_edit_and_its_file_format(tmp_path):
    e = NE.NavEdit(0.0, 100.0)
    i = e.add_vertex(50.0, 0.0, 0.0, 12.0)
    assert e.vertices[i] == [50.0, 0.0, 0.0, 12.0] and e.max_heading() == 12.0
    t = np.linspace(-10, 110, 241)
    dH = e.heading_correction(t)
    assert abs(dH[np.argmin(abs(t - 50))] - 12.0) < 1e-9 and dH[0] == 0 and dH[-1] == 0 and abs(dH[np.argmin(abs(t))]) < 1e-9
    assert dH.max() <= 12.0 + 1e-9 and dH.min() >= 0.0 and np.abs(np.diff(dH)).max() < 1.0
    assert not np.any(e.correction(t)[0])                          # heading only: no position shift
    e.set_vertex_heading(i, -5.0)
    assert e.vertices[i][3] == -5.0
    es = NE.NavEditSet(10, True, [e])
    f = tmp_path / "h.navedit.json"
    es.save(f)
    back = NE.NavEditSet.load(f)
    assert back.edits[0].vertices == [[50.0, 0.0, 0.0, -5.0]] and abs(back.heading_correction(np.array([50.0]))[0] + 5.0) < 1e-9
    # files written before the heading channel existed (3 numbers per vertex) still load
    old = es.to_dict(); old["edits"][0]["vertices"] = [[50.0, 2.0, 1.0]]
    assert NE.NavEditSet.from_dict(old).edits[0].vertices == [[50.0, 2.0, 1.0, 0.0]]


def test_heading_edit_turns_the_swath_and_the_editor_arrow_drags_it(line):
    ln = line
    base = ln.cache["base"]
    st = ED.NavEditorState(ln)
    w, h = 900, 600
    view = V.View(); view.fit([ln], w, h)
    n = st.t.size
    E, N = st.track()

    def at(i):
        x, y = view.screen(E[i], N[i], w, h)
        return float(x), float(y)

    st.click(view, w, h, *at(n // 5)); st.click(view, w, h, *at(4 * n // 5)); st.click(view, w, h, *at(n // 2))
    assert st.mode == "move" and st.sel == (0, 0)
    st.set_mode("heading")
    arrow = st.heading_arrow(view, w, h)
    assert arrow is not None and abs(((arrow[4] - st.base_heading(st.edits.edits[0].vertices[0][0])) + 180) % 360 - 180) < 1e-6
    vx, vy, tx, ty, b0 = arrow
    assert not st.press(view, w, h, vx + 1, vy + 1)                # grabbing at the vertex itself does not start a turn
    assert st.press(view, w, h, tx, ty) and st.hdrag
    # swing the arrow tip to a point 90 deg clockwise from where it was
    r = np.radians(b0 + 90)
    st.drag(view, w, h, vx + 90 * np.sin(r), vy - 90 * np.cos(r))
    assert st.release() and "Heading at" in st.message
    d = st.edits.edits[0].vertices[0][3]
    assert abs(d - 90.0) < 0.5
    new = V.rebuild_line(ln, st.edits)
    assert new.info["edit_max_heading_deg"] > 89 and new.info["nav_edits"] == 1
    tr = NE.apply_to_track(base, st.edits)
    k = int(np.argmin(abs(base.time - st.edits.edits[0].vertices[0][0])))
    assert abs(((tr.heading_deg[k] - base.heading_deg[k]) + 180) % 360 - 180 - d) < 1.0
    assert np.array_equal(tr.heading_deg[: n // 5], np.mod(base.heading_deg[: n // 5], 360.0)) or np.allclose(tr.heading_deg[: n // 5], base.heading_deg[: n // 5])
    assert tr.E[k] == base.E[k] and tr.N[k] == base.N[k]
    im = st.render([ln], view, w, h)
    assert im.size == (w, h)
    # click on another vertex selects it; with no vertex heading mode says so
    st2 = ED.NavEditorState(ln)
    st2.set_mode("heading")
    assert st2.sel is None and "vertex first" in st2.message
    assert not st2.press(view, w, h, 5, 5)
    st.undo()
    assert st.edits.edits[0].vertices[0][3] == 0.0
