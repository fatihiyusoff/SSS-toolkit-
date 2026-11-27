"""Trim (non-destructive, sidecar) and split (new files) of lines."""
import json
import os
import shutil
import sys
from unittest import mock

import numpy as np
import pytest

import sidescan
from sidescan import trim as TR


def _line(tmp_path, src, name):
    p = tmp_path / name
    shutil.copy(src, p)
    return str(p)


def test_ranges_merge_cut_mask_and_sidecar_roundtrip(tmp_path):
    ts = TR.TrimSet([(50, 80), (10, 20), (21, 30), (75, 90)])
    assert ts.keep == [(10, 30), (50, 90)]
    assert ts.mask([5, 10, 30, 31, 49, 50, 90, 91]).tolist() == [False, True, True, False, False, True, True, False]
    ts.cut(60, 70, (1, 100))
    assert ts.keep == [(10, 30), (50, 59), (71, 90)]
    whole = TR.TrimSet()
    whole.cut(40, 60, (1, 100))                       # nothing trimmed yet: the whole line is the base
    assert whole.keep == [(1, 39), (61, 100)]
    with pytest.raises(TR.TrimError, match="every ping"):
        TR.TrimSet([(5, 10)]).cut(1, 20, (1, 20))
    p = str(tmp_path / "L.jsf")
    assert TR.load_for(p) is None
    TR.save_for(p, ts)
    assert json.load(open(TR.sidecar_path(p)))["keep"] == [[10, 30], [50, 59], [71, 90]]
    assert TR.load_for(p).keep == ts.keep
    assert TR.clear(p) is True and not os.path.exists(TR.sidecar_path(p)) and TR.clear(p) is False
    with open(TR.sidecar_path(p), "w") as f:
        f.write("{not json")
    with pytest.raises(TR.TrimError, match="cannot read"):
        TR.load_for(p)


def test_span_times_and_range_parsing(tmp_path, jsf_path):
    p = _line(tmp_path, jsf_path, "A.jsf")
    sp = TR.scan_span(p)
    assert (sp.first, sp.last, sp.n_pings) == (1, 240, 240)
    assert TR.parse_cut("100", sp) == 100
    t_mid = sp.t0 + 10.0                                           # ping times are 0.5 s apart in the synthetic scene
    import datetime as dt

    s = dt.datetime.fromtimestamp(t_mid, dt.timezone.utc).strftime("%H:%M:%S")
    assert abs(TR.parse_cut(s, sp) - 21) <= 1
    assert TR.parse_range("10-50", sp) == (10, 50) and TR.parse_range("-50", sp) == (1, 50) and TR.parse_range("100-", sp) == (100, 240)
    assert TR.parse_range("50-10", sp) == (10, 50)
    with pytest.raises(TR.TrimError):
        TR.parse_range("banana", sp)
    with pytest.raises(TR.TrimError):
        TR.parse_cut("xx", sp)
    assert TR.split_ranges(1, 240, [100, 100, 5, 999, 1]) == [(1, 4), (5, 99), (100, 240)]
    with pytest.raises(TR.TrimError, match="no cut"):
        TR.split_ranges(1, 240, [1, 500])


def test_reader_honours_the_trim_and_the_cache_notices_it(tmp_path, jsf_path):
    from sidescan import cache

    p = _line(tmp_path, jsf_path, "A.jsf")
    sig0 = cache.file_signature(p)
    assert len(list(TR.read_pings(p))) == len(list(sidescan.read_pings(p)))
    TR.save_for(p, TR.TrimSet([(41, 80), (121, 130)]))
    got = sorted({q.ping_number for q in TR.read_pings(p)})
    assert got == list(range(41, 81)) + list(range(121, 131))
    assert len(list(TR.read_pings(p, trim=False))) == len(list(sidescan.read_pings(p)))
    assert cache.file_signature(p) != sig0                           # a trimmed line must not hit the cache of the whole one
    TR.clear(p)
    assert cache.file_signature(p) == sig0


def test_split_jsf_parts_join_to_the_original_and_xtf_parts_hold_every_ping(tmp_path, jsf_path, xtf_path):
    p = _line(tmp_path, jsf_path, "A.jsf")
    outs = TR.split_file(p, [81, 161], out_dir=str(tmp_path / "parts"))
    assert [os.path.basename(o) for o in outs] == ["A_part1.jsf", "A_part2.jsf", "A_part3.jsf"]
    assert b"".join(open(o, "rb").read() for o in outs) == open(p, "rb").read()      # nothing lost, nothing changed
    spans = [TR.scan_span(o) for o in outs]
    assert [(s.first, s.last) for s in spans] == [(1, 80), (81, 160), (161, 240)]
    assert {q.stream for q in sidescan.read_pings(outs[1])} == {"sub20", "sub21"}      # both subsystems follow
    with pytest.raises(TR.TrimError, match="exists already"):
        TR.split_file(p, [81, 161], out_dir=str(tmp_path / "parts"))
    assert len(TR.split_file(p, [81, 161], out_dir=str(tmp_path / "parts"), overwrite=True)) == 3
    q = _line(tmp_path, xtf_path, "B.xtf")
    xo = TR.split_file(q, [100], out_dir=str(tmp_path / "xparts"))
    n_all = len(list(sidescan.read_pings(q)))
    assert sum(len(list(sidescan.read_pings(o))) for o in xo) == n_all
    assert [(TR.scan_span(o).first, TR.scan_span(o).last) for o in xo] == [(1, 99), (100, 240)]


def test_trimmed_line_is_what_the_waterfall_and_the_map_build(tmp_path, jsf_path):
    from sidescan import viewer as V

    p = _line(tmp_path, jsf_path, "A.jsf")
    st = V.Settings()
    TR.save_for(p, TR.TrimSet([(61, 140)]))
    wd = V._load_waterfall(p, st, ground=True)
    assert wd.n_pings == 80 and int(wd.ping_number[0]) == 61 and int(wd.ping_number[-1]) == 140
    ln = V._process_line(p, st)
    assert ln.n_pings == 80                                             # the map line is built from the trimmed pings only
    assert max(s["pings"] for s in V.scan_raw(p).streams.values()) == 80


def test_cli_trim_and_split(tmp_path, jsf_path, capsys):
    from sidescan.cli import main

    p = _line(tmp_path, jsf_path, "A.jsf")
    assert main(["trim", p, "--keep", "11-200"]) == 0
    assert TR.load_for(p).keep == [(11, 200)]
    assert main(["trim", p, "--cut", "50-60"]) == 0
    assert TR.load_for(p).keep == [(11, 49), (61, 200)]
    assert "179 of 240" in capsys.readouterr().out
    assert main(["trim", p, "--keep", "1-10", "--keep", "30-40"]) == 0 and TR.load_for(p).keep == [(1, 10), (30, 40)]   # --keep replaces
    assert main(["trim", p, "--clear"]) == 0 and TR.load_for(p) is None
    with pytest.raises(SystemExit, match="no ping"):
        main(["trim", p, "--keep", "900-999"])
    assert main(["split", p, "--at", "100", "-o", str(tmp_path / "o")]) == 0
    assert sorted(os.listdir(tmp_path / "o")) == ["A_part1.jsf", "A_part2.jsf"]
    with pytest.raises(SystemExit, match="exists already"):
        main(["split", p, "--at", "100", "-o", str(tmp_path / "o")])


def test_gui_trim_reprocesses_and_split_adds_the_parts(tmp_path, jsf_path):
    from sidescan import gui
    from tests.test_gui import _stub_app, _wait

    p = _line(tmp_path, jsf_path, "A.jsf")
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        app.import_paths([p])
        app.process_paths([p])
        assert _wait(app, lambda: p in app.results)
        old = app.results[p]
        ui = app.trim_ui
        msg = ui.apply(p, "41", "120")
        assert "keep pings 41-120" in msg and TR.load_for(p).keep == [(41, 120)]
        assert _wait(app, lambda: app.results.get(p) is not old and app.state.get(p) == "done")
        msg = ui.apply(p, "60", "70", remove_between=True)
        assert TR.load_for(p).keep == [(41, 59), (71, 120)]
        with pytest.raises(TR.TrimError):
            ui.apply(p, "900", "990")
        assert "trim removed" in ui.remove(p) and TR.load_for(p) is None
        assert "there was no trim" in ui.remove(p)
        app.selected = p
        with mock.patch.object(ui, "span", wraps=ui.span):
            ui.dialog()                                                              # builds with the stub toolkit
        outs = ui.split(p, "81 161")
        assert len(outs) == 3 and all(o in app.kind for o in outs)                 # the parts are lines of their own now
        with pytest.raises(TR.TrimError, match="at least one"):
            ui.split(p, "  ")


def test_join_gives_back_the_original_and_reports_gaps(tmp_path, jsf_path, xtf_path):
    p = _line(tmp_path, jsf_path, "L1.jsf")
    parts = TR.split_file(p, [81, 161], out_dir=str(tmp_path / "p"))
    rep = TR.join_files(parts[::-1], str(tmp_path / "back.jsf"))                    # given out of order
    assert open(rep.out, "rb").read() == open(p, "rb").read() and rep.n_pings == 240
    assert rep.parts == parts and any("not in time order" in n for n in rep.notes)
    gap = TR.join_files([parts[0], parts[2]], str(tmp_path / "gap.jsf"))
    assert gap.n_pings == 160 and any("jump from 80 to 161" in n for n in gap.notes) and any("gap of" in n for n in gap.notes)
    with pytest.raises(TR.TrimError, match="exists already"):
        TR.join_files(parts, str(tmp_path / "back.jsf"))
    with pytest.raises(TR.TrimError, match="overwrite one of the parts"):
        TR.join_files(parts, parts[0], overwrite=True)
    with pytest.raises(TR.TrimError, match="at least two"):
        TR.join_files(parts[:1])
    q = _line(tmp_path, xtf_path, "B.xtf")
    xo = TR.split_file(q, [60, 150], out_dir=str(tmp_path / "x"))
    xr = TR.join_files(xo, str(tmp_path / "xback.xtf"))
    assert open(xr.out, "rb").read() == open(q, "rb").read() and not xr.notes
    with pytest.raises(TR.TrimError, match="not all the same format"):
        TR.join_files([parts[0], xo[0]], str(tmp_path / "mixed.jsf"))


def test_parts_are_found_by_name_and_the_default_name(tmp_path):
    names = ["B4-L300.001.jsf", "B4-L300.002.jsf", "B4-L150.001.jsf", "B4-L150.002.jsf", "A_part1.xtf", "A_part2.xtf", "Single.jsf", "L300.jsf", "L150.jsf"]
    g = TR.group_parts([str(tmp_path / n) for n in names])
    assert sorted(sorted(os.path.basename(x) for x in grp) for grp in g) == [["A_part1.xtf", "A_part2.xtf"], ["B4-L150.001.jsf", "B4-L150.002.jsf"],
                                                                               ["B4-L300.001.jsf", "B4-L300.002.jsf"]]   # L300.jsf and L150.jsf are different lines
    assert os.path.basename(TR.joined_name([str(tmp_path / "B4-L300.001.jsf")])) == "B4-L300_joined.jsf"


def test_cli_join_by_folder_and_auto(tmp_path, jsf_path):
    from sidescan.cli import main

    d = tmp_path / "raw"
    d.mkdir()
    src = _line(tmp_path, jsf_path, "L9.jsf")
    parts = TR.split_file(src, [100], out_dir=str(d))
    for i, o in enumerate(parts):                                                    # name them the way an acquisition system does
        os.rename(o, d / f"L9.00{i + 1}.jsf")
    assert main(["join", str(d), "--auto"]) == 0
    assert open(d / "L9_joined.jsf", "rb").read() == open(src, "rb").read()
    with pytest.raises(SystemExit, match="exists already"):
        main(["join", str(d / "L9.001.jsf"), str(d / "L9.002.jsf")])
    with pytest.raises(SystemExit, match="look like parts"):
        main(["join", src, "--auto"])


def test_gui_join_adds_the_joined_line(tmp_path, jsf_path):
    from sidescan import gui

    src = _line(tmp_path, jsf_path, "L7.jsf")
    parts = TR.split_file(src, [120], out_dir=str(tmp_path / "pp"))
    with mock.patch.dict(sys.modules, {**__import__("tests.test_gui", fromlist=["x"])._stub_app()}):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        app.import_paths(parts)
        out = str(tmp_path / "L7_joined.jsf")
        with mock.patch("tkinter.filedialog.asksaveasfilename", return_value=out):
            app.trim_ui.join_dialog()
        assert os.path.exists(out) and out in app.kind and open(out, "rb").read() == open(src, "rb").read()
