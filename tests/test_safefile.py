import os

from sidescan import bottom as B
from sidescan import safefile


def test_keep_copy_makes_a_new_name_each_time(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("abc")
    a = safefile.keep_copy(str(f))
    b = safefile.keep_copy(str(f))
    assert a != b and open(a).read() == open(b).read() == "abc"
    assert safefile.keep_copy(str(tmp_path / "missing")) is None


def test_damaged_bottom_sidecar_is_copied_before_it_is_replaced(tmp_path):
    line = tmp_path / "L.jsf"
    line.write_bytes(b"x")
    sp = B.sidecar_path(str(line))
    open(sp, "w").write('{"version": 1, "streams": {"sub21"')  # half written
    nd = B.NadirSetting("metres", 2.0)
    B.save_nadir(str(line), nd)
    kept = [f for f in os.listdir(tmp_path) if ".damaged-" in f]
    assert len(kept) == 1 and open(tmp_path / kept[0]).read().startswith('{"version": 1, "streams": {"sub21"')
    assert B.load_nadir(str(line)).value == 2.0
