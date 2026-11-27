import io
import math

import numpy as np
import pytest

import sidescan
import synth
from sidescan import jsf, xtf


def _by_key(pings):
    out = {}
    for p in pings:
        out[(p.stream, p.side, p.ping_number)] = p
    return out


# ------------------------------------------------------------------ JSF
def test_detect_format(jsf_path, xtf_path):
    assert sidescan.detect_format(jsf_path) == "jsf"
    assert sidescan.detect_format(xtf_path) == "xtf"


def test_jsf_counts_and_streams(jsf_path, scene20):
    pings = list(sidescan.read_pings(jsf_path))
    assert len(pings) == 240 * 4
    assert sidescan.available_streams(pings) == {"sub20": 480, "sub21": 480}
    assert {p.side for p in pings} == {"port", "stbd"}


def test_jsf_samples_exact(jsf_path, scene20, scene21):
    got = _by_key(jsf.read_pings(jsf_path))
    for k in (0, 57, 239):
        for side in ("port", "stbd"):
            np.testing.assert_array_equal(got[("sub20", side, k + 1)].samples, scene20[side + "_ref"][k])
            np.testing.assert_array_equal(got[("sub21", side, k + 1)].samples, scene21[side + "_ref"][k])


def test_jsf_geometry_and_nav(jsf_path, scene20, scene21):
    got = _by_key(jsf.read_pings(jsf_path))
    p = got[("sub20", "stbd", 101)]
    assert p.range_step_m == pytest.approx(scene20["step"], rel=1e-4)
    assert p.range_start_m == 0.0
    assert p.frequency_hz == pytest.approx(100_000.0)
    q = got[("sub21", "port", 101)]
    assert q.range_step_m == pytest.approx(scene21["step"], rel=1e-4)
    assert q.range_start_m == pytest.approx(100 * scene21["step"], rel=1e-4)  # window offset in samples
    assert q.frequency_hz == pytest.approx(400_000.0)

    t, lat, lon, heading, pitch, roll = synth.ping_state(100)
    assert p.time == pytest.approx(t, abs=0.01)
    assert p.lat == pytest.approx(lat, abs=2e-6)
    assert p.lon == pytest.approx(lon, abs=2e-6)
    assert p.heading_deg == pytest.approx(heading, abs=0.01)
    assert p.pitch_deg == pytest.approx(pitch, abs=0.01)
    assert p.roll_deg == pytest.approx(roll, abs=0.01)
    assert p.altitude_m == pytest.approx(scene20["alt"][100], abs=1e-3)
    assert p.depth_m == pytest.approx(38.0)
    assert p.layback_m == pytest.approx(15.0)
    assert p.sound_speed == 1500.0


def test_jsf_skips_other_messages_and_reads_nmea(jsf_path):
    kinds = {h.msg_type for h, _ in jsf.iter_messages(jsf_path)}
    assert kinds == {80, 2002, 2020, 2101, 9999}
    nmea = list(jsf.iter_nmea(jsf_path))
    assert len(nmea) == 240 and nmea[0][2].startswith("$GPGGA")


def test_jsf_subsystem_selection(jsf_path):
    assert len(list(jsf.read_pings(jsf_path, subsystems=[21]))) == 480
    assert len(list(jsf.read_pings(jsf_path, subsystems="all"))) == 960
    assert len(list(jsf.read_pings(jsf_path, max_pings=7))) == 7


def test_jsf_truncated_file_is_tolerated(scene20, tmp_path):
    raw = synth.write_jsf(tmp_path / "a.jsf", scene20)
    cut = raw[: len(raw) - 1234]
    pings = list(jsf.read_pings(io.BytesIO(cut)))
    assert 0 < len(pings) < 480
    assert len(pings) >= 470


def test_jsf_resyncs_after_garbage(scene20, tmp_path):
    raw = synth.write_jsf(tmp_path / "a.jsf", scene20, extras=False)
    one = len(raw) // 240
    bad = raw[: one * 100] + b"\xde\xad\xbe\xef" * 50 + raw[one * 100 :]
    pings = list(jsf.read_pings(io.BytesIO(bad)))
    assert len(pings) == 480


# ------------------------------------------------------------------ XTF
@pytest.mark.parametrize("pad", [True, False])
def test_xtf_samples_and_nav(tmp_path, scene20, pad):
    path = tmp_path / "a.xtf"
    synth.write_xtf(path, scene20, pad=pad)
    pings = list(xtf.read_pings(path))
    assert len(pings) == 480
    got = _by_key(pings)
    for k in (0, 99, 239):
        for side in ("port", "stbd"):
            np.testing.assert_array_equal(got[("f100", side, k + 1)].samples, scene20[side + "_ref"][k])
    p = got[("f100", "stbd", 101)]
    t, lat, lon, heading, pitch, roll = synth.ping_state(100)
    assert p.time == pytest.approx(t, abs=0.01)
    assert (p.lat, p.lon) == (pytest.approx(lat), pytest.approx(lon))
    assert p.heading_deg == pytest.approx(heading, abs=1e-4)
    assert p.altitude_m == pytest.approx(scene20["alt"][100], abs=1e-4)
    assert p.sound_speed == 1500.0  # stored one-way as 750
    assert p.range_step_m == pytest.approx(scene20["step"], rel=1e-6)
    assert p.meta["channel_name"] in ("Port", "Stbd")


def test_xtf_weight_only_for_weighted_sonar_types(tmp_path, scene20):
    path = tmp_path / "a.xtf"
    synth.write_xtf(path, scene20, sonar_type=0)
    p = next(xtf.read_pings(path))
    np.testing.assert_array_equal(p.samples, scene20["port_q"][0].astype(np.float32))
    p2 = next(xtf.read_pings(path, apply_weight=True))
    np.testing.assert_array_equal(p2.samples, scene20["port_ref"][0])


def test_xtf_header(xtf_path):
    fh = xtf.read_header(xtf_path)
    assert fh.sonar_name == "EdgeTech 4200" and fh.sonar_type == 24 and fh.nav_units == 3
    assert [c.type_of_channel for c in fh.channels] == [1, 2]
    assert fh.data_offset == 1024


def test_xtf_resyncs_and_skips_non_sonar(tmp_path, scene20):
    raw = synth.write_xtf(tmp_path / "a.xtf", scene20)
    cut = len(raw) // 2
    bad = raw[:cut] + b"\x00" * 77 + raw[cut:]
    n = len(list(xtf.read_pings(io.BytesIO(bad))))
    assert n >= 470  # may lose the packet the garbage landed in or before


def test_not_a_sonar_file(tmp_path):
    p = tmp_path / "x.bin"
    p.write_bytes(b"hello world")
    with pytest.raises(ValueError):
        sidescan.detect_format(p)


# ------------------------------------------------------------------ XTF channel orientation
def test_xtf_reversed_port_is_detected_and_flipped(tmp_path, scene20):
    path = tmp_path / "rev.xtf"
    synth.write_xtf(path, scene20, port_reversed=True)
    got = _by_key(xtf.read_pings(path))
    for k in (0, 100, 239):
        np.testing.assert_array_equal(got[("f100", "port", k + 1)].samples, scene20["port_ref"][k])
        np.testing.assert_array_equal(got[("f100", "stbd", k + 1)].samples, scene20["stbd_ref"][k])
    assert got[("f100", "port", 1)].meta.get("flipped_to_nadir_first") is True
    assert "flipped_to_nadir_first" not in got[("f100", "stbd", 1)].meta


def test_xtf_orientation_override_and_no_false_flip(tmp_path, scene20, xtf_path):
    rev = tmp_path / "rev.xtf"
    synth.write_xtf(rev, scene20, port_reversed=True)
    raw = next(xtf.read_pings(rev, reversed_sides=[]))  # forced: leave as stored
    np.testing.assert_array_equal(raw.samples, scene20["port_ref"][0][::-1])
    forced = next(xtf.read_pings(rev, reversed_sides=["port"]))
    np.testing.assert_array_equal(forced.samples, scene20["port_ref"][0])
    plain = next(xtf.read_pings(xtf_path))  # nadir-first file must not be flipped
    np.testing.assert_array_equal(plain.samples, scene20["port_ref"][0])
