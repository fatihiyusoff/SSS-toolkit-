"""Audit: readers and waterfall assembly tried with damaged and unusual files.

Tests marked ``xfail(strict=True)`` pin a confirmed defect (they pass the day it is fixed, and then the marker has to go);
the others pin behaviour that was checked and is right.
"""
import os
import struct

import numpy as np
import pytest

import sidescan
import synth
from sidescan import cli, jsf, processing as P, streaming


@pytest.fixture(scope="module")
def small_scene():
    return synth.make_scene(n_pings=30, n_samples=300, range_max=40.0, seed=11)


@pytest.fixture()
def small_jsf(tmp_path, small_scene):
    p = tmp_path / "small.jsf"
    synth.write_jsf(p, small_scene, extras=False)
    return p


def _messages(raw: bytes):
    pos = 0
    while pos < len(raw):
        size = struct.unpack_from("<i", raw, pos + 12)[0]
        yield pos, size
        pos += 16 + size


# ---------------------------------------------------------------------------------------------------------------
# JSF: damaged files that are handled correctly
# ---------------------------------------------------------------------------------------------------------------
def test_zero_byte_file_is_a_clean_error(tmp_path):
    p = tmp_path / "empty.jsf"
    p.write_bytes(b"")
    with pytest.raises(ValueError):
        list(sidescan.read_pings(p))


def test_truncated_jsf_gives_the_complete_pings_only(small_jsf, tmp_path):
    raw = small_jsf.read_bytes()
    full = len(list(sidescan.read_pings(small_jsf)))
    for cut in (len(raw) - 1, len(raw) - 300, len(raw) // 2 + 7, 20):
        p = tmp_path / "cut.jsf"
        p.write_bytes(raw[:cut])
        n = len(list(sidescan.read_pings(p)))
        assert 0 <= n < full


def test_trailing_garbage_and_a_bad_marker_are_skipped(small_jsf, tmp_path):
    raw = small_jsf.read_bytes()
    full = len(list(sidescan.read_pings(small_jsf)))
    p = tmp_path / "garb.jsf"
    p.write_bytes(raw + os.urandom(4000) + b"\x01\x16" * 5)
    assert len(list(sidescan.read_pings(p))) == full


def test_negative_and_tiny_length_fields_resync(small_jsf, tmp_path):
    raw = bytearray(small_jsf.read_bytes())
    full = len(list(sidescan.read_pings(small_jsf)))
    pos = [p for p, _ in _messages(bytes(raw))][20]
    for bad in (-5, 10):
        r = bytearray(raw)
        struct.pack_into("<i", r, pos + 12, bad)
        p = tmp_path / "bad.jsf"
        p.write_bytes(bytes(r))
        got = len(list(sidescan.read_pings(p)))
        assert full - 2 <= got <= full


def test_single_ping_jsf(tmp_path):
    sc = synth.make_scene(n_pings=1, n_samples=200)
    p = tmp_path / "one.jsf"
    synth.write_jsf(p, sc, extras=False)
    pings = list(sidescan.read_pings(p))
    assert [x.side for x in pings] == ["port", "stbd"]
    port, stbd = P.build_waterfalls(pings)
    assert port.data.shape[0] == 1


def test_ping_time_survives_midnight(tmp_path, monkeypatch):
    monkeypatch.setattr(synth, "T0", 1731024000 - 30)  # 2024-11-07 23:59:30 UTC; midnight falls after 60 pings
    sc = synth.make_scene(n_pings=120, n_samples=100)
    p = tmp_path / "mid.jsf"
    synth.write_jsf(p, sc, extras=False)
    t = np.array([x.time for x in sidescan.read_pings(p) if x.side == "port"])
    assert np.allclose(np.diff(t), synth.PING_DT) and t[0] < 1731024000 < t[-1]


# ---------------------------------------------------------------------------------------------------------------
# confirmed defects
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="jsf.iter_messages(head_bytes=...) seeks past the end of a truncated final sonar message "
                                       "without noticing, so the header pass counts a ping that the data pass drops")
def test_truncated_last_sonar_message_streams_like_it_reads(small_jsf, tmp_path):
    """An interrupted recording (power cut, disk full, copy in progress) ends inside the samples of the last ping. The default
    two-pass path then stops with "the file changed between the two reading passes"; ``--load-all`` works."""
    raw = small_jsf.read_bytes()
    p = tmp_path / "cut.jsf"
    p.write_bytes(raw[: len(raw) - 150])  # inside the samples of the last starboard ping
    assert len(list(sidescan.read_pings(p))) == 59
    src = streaming.open_source(str(p))
    assert len(src.heads) == 59
    P.build_waterfalls_stream(src.heads, lambda: src.read_stream("sub20"))


def _xtf_with_port_reversed(tmp_path, n_pings, no_altitude_for):
    sc = synth.make_scene(n_pings=n_pings, n_samples=400, range_max=75.0)
    b = bytearray(synth.write_xtf(tmp_path / "r.xtf", sc, port_reversed=True))
    pos, k = 1024, 0
    while pos < len(b):
        _magic, htype, _s, _n, _r1, _r2, nbytes = struct.unpack_from("<HBBHHHI", b, pos)
        if htype == 0:
            if k < no_altitude_for:
                struct.pack_into("<f", b, pos + 196, 0.0)  # no sonar altitude yet
            k += 1
        pos += nbytes
    p = tmp_path / "r2.xtf"
    p.write_bytes(bytes(b))
    return p, sc


def test_xtf_port_orientation_is_found_when_altitude_is_there(tmp_path):
    p, sc = _xtf_with_port_reversed(tmp_path, 100, 0)
    port = [x for x in sidescan.read_pings(p) if x.side == "port"]
    assert all(np.allclose(x.samples, sc["port_ref"][i]) for i, x in enumerate(port))


@pytest.mark.xfail(strict=True, reason="xtf.read_pings decides the stored order from the first 120 channel-pings only; if the header "
                                       "altitude is 0 there, nothing is decided and the whole file keeps the mirrored port side")
def test_xtf_port_orientation_when_altitude_starts_late(tmp_path):
    p, sc = _xtf_with_port_reversed(tmp_path, 100, 65)
    port = [x for x in sidescan.read_pings(p) if x.side == "port"]
    assert sum(np.allclose(x.samples, sc["port_ref"][i]) for i, x in enumerate(port)) == len(port)


def _jsf_with_empty_ping(tmp_path, small_scene, zero_interval):
    raw = synth.write_jsf(tmp_path / "e.jsf", small_scene, extras=False)
    out = bytearray()
    for i, (pos, size) in enumerate(_messages(raw)):
        m = bytearray(raw[pos : pos + 16 + size])
        if i == 10:  # a port ping that carries its header and no samples
            m = m[: 16 + 240]
            struct.pack_into("<i", m, 12, 240)
            if zero_interval:
                struct.pack_into("<I", m, 16 + 116, 0)
        out += m
    p = tmp_path / "e2.jsf"
    p.write_bytes(bytes(out))
    return p


def test_empty_ping_with_the_normal_header_is_a_blank_row(tmp_path, small_scene):
    p = _jsf_with_empty_ping(tmp_path, small_scene, zero_interval=False)
    port, _stbd = P.build_waterfalls(list(sidescan.read_pings(p)))
    assert port.data.shape[0] == 30 and np.isnan(port.data[5]).all()


@pytest.mark.xfail(strict=True, reason="processing._resample calls np.interp with an empty ping on its slow path (range step differs "
                                       "from the grid) and the ValueError aborts the whole line")
def test_empty_ping_with_a_zero_sample_interval_does_not_abort_the_line(tmp_path, small_scene):
    p = _jsf_with_empty_ping(tmp_path, small_scene, zero_interval=True)
    port, _stbd = P.build_waterfalls(list(sidescan.read_pings(p)))
    assert port.data.shape[0] == 30 and np.isnan(port.data[5]).all()


@pytest.mark.xfail(strict=True, reason="a line without a bottom pick fails inside slant_to_ground with 'arange: cannot compute length' "
                                       "(also when the header altitude is there); the message does not say what to do")
def test_no_bottom_gives_a_message_about_the_bottom(tmp_path, small_scene, capsys):
    raw = synth.write_jsf(tmp_path / "nb.jsf", small_scene, extras=False)
    rng = np.random.default_rng(3)
    out = bytearray()
    for pos, size in _messages(raw):
        m = bytearray(raw[pos : pos + 16 + size])
        if struct.unpack_from("<H", m, 4)[0] == 80:
            m[16 + 240 :] = rng.integers(20, 60, (len(m) - 16 - 240) // 2).astype("<u2").tobytes()  # flat noise: no seabed edge
        out += m
    p = tmp_path / "nb2.jsf"
    p.write_bytes(bytes(out))
    rc = cli.main(["waterfall", str(p), "--ground", "-o", str(tmp_path / "w.png")])
    err = capsys.readouterr().err.lower()
    assert rc == 2 and ("bottom" in err or "altitude" in err)
