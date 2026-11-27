"""Project container: bit-exact round trip, transparent reading, damaged input, disk cache."""
import hashlib
import io
import os
import shutil
import struct

import numpy as np
import pytest

import sidescan
from sidescan import cache as C
from sidescan import jsf
from sidescan import store as S
from sidescan import viewer as V


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_jsf_roundtrip_is_bit_exact_and_smaller(tmp_path, jsf_path):
    dst = str(tmp_path / "a.ssd")
    r = S.convert(str(jsf_path), dst)
    assert r["verified"] and r["sha256"] == sha(jsf_path) and S.is_container(dst) and not S.is_container(jsf_path)
    assert r["stored_bytes"] < r["original_bytes"] and r["ratio"] > 1.0
    out = str(tmp_path / "back.jsf")
    assert S.restore(dst, out) == sha(jsf_path) and sha(out) == sha(jsf_path)
    d = S.describe(dst)
    assert d["kind"] == "jsf" and d["name"] == os.path.basename(jsf_path) and d["size"] == os.path.getsize(jsf_path)
    assert not os.path.exists(dst + ".part")


def test_xtf_roundtrip(tmp_path, xtf_path):
    dst = str(tmp_path / "a.ssd")
    S.convert(str(xtf_path), dst)
    out = str(tmp_path / "b.xtf")
    assert S.restore(dst, out) == sha(xtf_path) and S.describe(dst)["kind"] == "xtf"


def test_readers_open_a_container_like_the_original(tmp_path, jsf_path, xtf_path):
    for src in (jsf_path, xtf_path):
        dst = str(tmp_path / (src.stem + src.suffix.replace(".", "_") + ".ssd"))
        S.convert(str(src), dst, chunk_bytes=64 * 1024)           # many small chunks: reads cross chunk borders
        assert sidescan.detect_format(dst) == sidescan.detect_format(str(src))
        a, b = list(sidescan.read_pings(str(src))), list(sidescan.read_pings(dst))
        assert len(a) == len(b) > 10
        for x, y in zip(a, b):
            assert (x.stream, x.side, x.ping_number) == (y.stream, y.side, y.ping_number)
            assert np.array_equal(x.samples, y.samples) and x.lat == y.lat and x.time == y.time
    # header scan and message listing at the original offsets
    h1 = [(m.offset, m.msg_type, m.size) for m, _ in jsf.iter_messages(str(jsf_path))]
    h2 = [(m.offset, m.msg_type, m.size) for m, _ in jsf.iter_messages(str(tmp_path / "demo_jsf.ssd"), types=None)]
    assert h1 == h2
    t1, k1 = jsf.read_kp(str(jsf_path)); t2, k2 = jsf.read_kp(str(tmp_path / "demo_jsf.ssd"))
    assert np.array_equal(k1, k2) and k1.size > 0


def test_seek_and_partial_reads(tmp_path, jsf_path):
    dst = str(tmp_path / "a.ssd")
    S.convert(str(jsf_path), dst, chunk_bytes=50_000)
    raw = open(jsf_path, "rb").read()
    with S.StoredFile(dst) as f:
        assert f.size == len(raw) and f.tell() == 0 and f.read(0) == b""
        rng = np.random.default_rng(3)
        for _ in range(40):
            a = int(rng.integers(0, len(raw))); n = int(rng.integers(1, 200_000))
            f.seek(a)
            assert f.read(n) == raw[a:a + n] and f.tell() == min(a + n, len(raw))
        f.seek(-10, 2); assert f.read() == raw[-10:] and f.read(5) == b""
        f.seek(5); f.seek(7, 1); assert f.tell() == 12


def test_garbage_between_messages_and_truncated_tail_are_kept(tmp_path, jsf_path):
    raw = open(jsf_path, "rb").read()
    # find the 2nd message boundary and insert noise there; cut the last message in half
    msgs = [m for m, _ in jsf.iter_messages(str(jsf_path))]
    cut = msgs[2].offset
    bad = raw[:cut] + b"\x00garbage\x01\x02\x03" * 5 + raw[cut:msgs[-1].offset + 20]
    p = tmp_path / "bad.jsf"; p.write_bytes(bad)
    dst = str(tmp_path / "bad.ssd")
    r = S.convert(str(p), dst, chunk_bytes=20_000)
    assert r["verified"]
    out = str(tmp_path / "bad_back.jsf")
    S.restore(dst, out)
    assert open(out, "rb").read() == bad
    with S.StoredFile(dst) as f:
        assert {c[4] for c in f._chunks} == {S.JSF, S.PLAIN}


def test_odd_sized_and_tiny_files(tmp_path):
    # a message with an odd sample byte count must not be shuffled; a one-message file works
    hdr = lambda t, size: struct.pack("<HBBHBBBBHi", 0x1601, 1, 0, t, 0, 20, 0, 0, 0, size)
    body = bytes(range(240)) + bytes(range(7))
    data = hdr(80, len(body)) + body + hdr(2002, 5) + b"hello"
    p = tmp_path / "t.jsf"; p.write_bytes(data)
    S.convert(str(p), str(tmp_path / "t.ssd"))
    out = tmp_path / "t2.jsf"; S.restore(str(tmp_path / "t.ssd"), str(out))
    assert out.read_bytes() == data
    e = tmp_path / "empty.jsf"; e.write_bytes(b"")
    with pytest.raises(ValueError):
        S.convert(str(e), str(tmp_path / "e.ssd"))
    with pytest.raises(ValueError):
        S.convert(str(tmp_path / "t.ssd"), str(tmp_path / "again.ssd"))     # already a container


def test_damage_is_detected(tmp_path, jsf_path):
    dst = str(tmp_path / "a.ssd")
    S.convert(str(jsf_path), dst)
    b = bytearray(open(dst, "rb").read())
    b[len(b) // 3] ^= 0xFF
    bad = tmp_path / "d.ssd"; bad.write_bytes(bytes(b))
    with pytest.raises((IOError, Exception)):
        S.restore(str(bad), str(tmp_path / "x.jsf"))
    assert not (tmp_path / "x.jsf").exists()
    with pytest.raises(ValueError):
        S.StoredFile(str(jsf_path))


def test_cli_convert_restore_info(tmp_path, jsf_path, capsys):
    from sidescan import cli

    p = str(tmp_path / "L.jsf"); shutil.copy(jsf_path, p)
    assert cli.main(["convert", p]) == 0
    assert os.path.exists(str(tmp_path / "L.ssd")) and "lossless" in capsys.readouterr().out
    assert cli.main(["info", str(tmp_path / "L.ssd")]) == 0
    assert "JSF" in capsys.readouterr().out
    os.remove(p)
    assert cli.main(["restore", str(tmp_path / "L.ssd")]) == 0 and sha(p) == sha(jsf_path)
    assert cli.main(["restore", str(tmp_path / "L.ssd")]) == 1             # will not overwrite


# ---- the disk cache -------------------------------------------------------------------------
@pytest.fixture()
def disk(tmp_path):
    c = C.DiskCache(str(tmp_path / "cache"))
    C.set_default(c)
    yield c
    C.set_default(None)


def test_waterfall_comes_from_the_cache_and_is_identical(tmp_path, jsf_path, disk):
    p = str(tmp_path / "L.jsf"); shutil.copy(jsf_path, p)
    a = V.load_waterfall(p, V.Settings(), ground=False)
    assert disk.hits == 0 and len(disk.entries()) == 1
    b = V.load_waterfall(p, V.Settings(), ground=False)
    assert disk.hits == 1
    for f in ("img", "range_m", "time", "lat", "heading", "altitude", "bottom_port", "bottom_stbd", "kp"):
        x, y = getattr(a, f), getattr(b, f)
        assert (x is None) == (y is None) and (x is None or np.array_equal(np.asarray(x), np.asarray(y), equal_nan=True)), f
    assert (a.name, a.stream, a.range_type, a.spacing_m, a.bin_m, a.streams) == (b.name, b.stream, b.range_type, b.spacing_m, b.bin_m, b.streams)
    # another view is another entry
    V.load_waterfall(p, V.Settings(), ground=True)
    assert len(disk.entries()) == 2 and disk.hits == 1


def test_cache_misses_when_anything_that_matters_changes(tmp_path, jsf_path, disk):
    from dataclasses import replace
    from sidescan import bottom as BT

    p = str(tmp_path / "L.jsf"); shutil.copy(jsf_path, p)
    st = V.Settings()
    V.load_waterfall(p, st)
    V.load_waterfall(p, replace(st, egn=301))                         # a gain setting
    assert disk.hits == 0 and len(disk.entries()) == 2
    V.load_waterfall(p, replace(st, nav_window=33.0))                 # a navigation setting: the picture is the same
    assert disk.hits == 1
    wd = V.load_waterfall(p, st)
    n0 = len(disk.entries())
    # a bottom track saved beside the file changes the picture, so the old entry is not used
    pings = list(sidescan.read_pings(p))
    open(p + ".bottom.json", "w").write('{"x": 1}')
    k_old = C.make_key("wf", p, st, False, True, None)
    os.remove(p + ".bottom.json")
    assert C.make_key("wf", p, st, False, True, None) != k_old
    # a changed source file
    k = C.make_key("wf", p, st, False, True, None)
    with open(p, "ab") as f:
        f.write(b"\0")
    assert C.make_key("wf", p, st, False, True, None) != k
    # the raw bottom-track view is never cached
    V.load_waterfall(p, st, raw=True)
    assert len(disk.entries()) == n0


def test_line_comes_from_the_cache(tmp_path, jsf_path, disk):
    p = str(tmp_path / "L.jsf"); shutil.copy(jsf_path, p)
    a = V.process_line(p, V.Settings())
    b = V.process_line(p, V.Settings())
    assert disk.hits == 1 and np.array_equal(a.img, b.img) and a.stream == b.stream and a.n_pings == b.n_pings
    assert b.cache is not None and np.array_equal(a.cache["port"].data, b.cache["port"].data, equal_nan=True)
    # the cached line can be edited again (rebuild uses its cache)
    from sidescan import navedit
    ln2 = V.rebuild_line(b, navedit.NavEdits([]) if hasattr(navedit, "NavEdits") else None)
    assert ln2.img.shape == b.img.shape


def test_cache_limit_removes_the_oldest_and_a_broken_entry_is_a_miss(tmp_path, jsf_path):
    import time

    c = C.DiskCache(str(tmp_path / "c"), limit_bytes=1)
    for i in range(3):
        c.put_object(f"obj-{i}", {"a": np.zeros(1000)})
        time.sleep(0.02)
    assert len(c.entries()) == 1 and c.entries()[0][1] == "obj-2"      # only the newest survives
    c = C.DiskCache(str(tmp_path / "c2"))
    c.put_object("obj-x", {"a": 1})
    with open(os.path.join(c.folder, "obj-x", "obj.pkl"), "wb") as f:
        f.write(b"not a pickle")
    assert c.get_object("obj-x") is None and c.misses == 1
    c.clear()
    assert c.entries() == []
