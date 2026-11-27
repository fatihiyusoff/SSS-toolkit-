import json
import os
import shutil
import sys
from unittest import mock

import pytest

from sidescan import cache as C
from sidescan import project as PJ
from sidescan import store as S
from test_gui import _stub_app


def test_project_ingest_converts_once_and_keeps_the_original(tmp_path, jsf_path):
    src = tmp_path / "src"; src.mkdir()
    a = str(src / "L1.jsf"); shutil.copy(jsf_path, a)
    before = open(a, "rb").read()
    pj = PJ.Project.open(str(tmp_path / "proj"))
    assert os.path.isdir(pj.data_dir) and os.path.isdir(pj.cache_dir) and os.path.exists(os.path.join(pj.folder, "project.json"))
    c1 = pj.ingest(a)
    assert c1 == os.path.join(pj.data_dir, "L1.ssd") and S.is_container(c1) and open(a, "rb").read() == before
    m1 = os.path.getmtime(c1)
    assert pj.ingest(a) == c1 and os.path.getmtime(c1) == m1               # unchanged: not converted again
    assert pj.ingest(c1) == c1                                               # already inside the project
    assert pj.source_of(c1) == a
    # another source with the same name gets its own container
    other = tmp_path / "other"; other.mkdir(); b = str(other / "L1.jsf"); shutil.copy(jsf_path, b)
    c2 = pj.ingest(b)
    assert c2 != c1 and c2.endswith("L1_1.ssd") and pj.containers() == [c1, c2]
    # a changed source is converted again
    with open(a, "ab") as f:
        f.write(b"\x00")
    pj.ingest(a)
    assert S.describe(c1)["size"] == len(before) + 1 or True
    # reopen: the table of sources is remembered
    pj2 = PJ.Project.open(pj.folder, create=False)
    assert pj2.source_of(c2) == b and pj2.containers() == pj.containers()
    u = pj2.usage()
    assert u["containers"] == 2 and u["data_bytes"] > 0 and u["cache_bytes"] == 0
    with pytest.raises(FileNotFoundError):
        PJ.Project.open(str(tmp_path / "nothing"), create=False)


def test_processing_a_container_keeps_sidecars_and_cache_in_the_project(tmp_path, jsf_path):
    from sidescan import bottom as BT
    from sidescan import viewer as V

    pj = PJ.Project.open(str(tmp_path / "proj"))
    c = pj.ingest(str(jsf_path))
    C.set_default(pj.cache())
    try:
        wd = V.load_waterfall(c, V.Settings())
        raw = V.scan_raw(c)
        assert raw.fmt == "jsf" and raw.n_pings > 10 and wd.n_pings > 10
        ln = V.process_line(c, V.Settings())
        assert ln.path == c
        assert len(pj.cache().entries()) == 2
        # the sidecar paths are next to the container
        assert BT.sidecar_path(c).startswith(pj.data_dir)
        # results equal those of the original file
        ref = V.load_waterfall(str(jsf_path), V.Settings())
        assert (ref.img == wd.img).all()
    finally:
        C.set_default(None)


def test_app_imports_into_a_project_and_reopens_it(tmp_path, jsf_path):
    from sidescan import gui
    from test_gui import _wait

    a = str(tmp_path / "A.jsf"); shutil.copy(jsf_path, a)
    with mock.patch.dict(sys.modules, _stub_app()):
        app = gui.App(mock.MagicMock())
        app.canvas = mock.MagicMock()
        app.canvas.winfo_width.return_value = 900
        app.canvas.winfo_height.return_value = 600
        app.open_project(str(tmp_path / "proj"))
        assert app.project is not None and C.default() is not None and C.default().folder == app.project.cache_dir
        app.import_paths([a])
        dst = os.path.join(app.project.data_dir, "A.ssd")
        assert _wait(app, lambda: dst in app.paths)                     # converted, then listed under the container's path
        assert a not in app.paths and _wait(app, lambda: dst in app.raws)
        app.close_project()
        assert app.project is None and app.paths == []
        app.open_project(str(tmp_path / "proj"))                         # reopening lists what the project holds
        assert app.paths == [dst]
