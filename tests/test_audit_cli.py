"""Audit: the command line and the mosaic on awkward input (batch of lines, odd names, damaged lines, a stationary fish)."""
import os
import struct

import numpy as np
import pytest

import synth
from sidescan import cli, mosaic as M
from sidescan.processing import Waterfall

COMMON = ["--pixel", "0.5", "--nav-edit", "none", "--nav-smooth", "none"]


@pytest.fixture(scope="module")
def scene():
    return synth.make_scene(n_pings=60, n_samples=400, range_max=40.0, seed=21)


def _jsf_with_rmc(path, scene):
    """A JSF whose NMEA stream carries RMC sentences (course over ground), so ``--heading nmea`` has something to read."""
    raw = bytearray(synth.write_jsf(path, scene, extras=False))
    for k in range(0, scene["n_pings"], 2):
        t = int(synth.T0 + synth.PING_DT * k)
        text = b"$GPRMC,000000.00,A,0307.404,N,10139.258,E,005.0,005.0,071124,,,A*00\x00"
        body = struct.pack("<iiB3x", t, 0, 1) + text
        raw += struct.pack("<HBBHBBBBHi", 0x1601, 13, 0, 2002, 2, 0, 0, 0, 0, len(body)) + body
    path.write_bytes(bytes(raw))


# ---------------------------------------------------------------------------------------------------------------
# the batch call: checked and right
# ---------------------------------------------------------------------------------------------------------------
def test_batch_with_spaces_unicode_and_a_new_output_folder(tmp_path, scene):
    a, b = tmp_path / "über line 1.jsf", tmp_path / "日本語 line.jsf"
    for p in (a, b):
        synth.write_jsf(p, scene, extras=False)
    out = tmp_path / "new out" / "ünï"
    assert cli.main(["mosaic", str(a), str(b), "-o", str(out), "--jobs", "1", *COMMON]) == 0
    assert sorted(os.listdir(out)) == sorted(["über line 1.mosaic.tif", "日本語 line.mosaic.tif"])


def test_batch_same_name_in_two_folders_needs_separate_output(tmp_path, scene, capsys):
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
        synth.write_jsf(tmp_path / d / "L1.jsf", scene, extras=False)
    files = [str(tmp_path / "a" / "L1.jsf"), str(tmp_path / "b" / "L1.jsf")]
    assert cli.main(["mosaic", *files, "-o", str(tmp_path / "out"), "--jobs", "1", *COMMON]) == 2  # refused before any work
    assert not (tmp_path / "out").exists() or not os.listdir(tmp_path / "out")
    assert cli.main(["mosaic", *files, "--jobs", "1", *COMMON]) == 0  # next to each file: no clash
    assert (tmp_path / "a" / "L1.mosaic.tif").exists() and (tmp_path / "b" / "L1.mosaic.tif").exists()


def test_batch_keeps_going_when_a_line_has_an_error(tmp_path, scene):
    good, bad, empty = tmp_path / "good.jsf", tmp_path / "bad.jsf", tmp_path / "empty.jsf"
    synth.write_jsf(good, scene, extras=False)
    bad.write_bytes(good.read_bytes()[:100])
    empty.write_bytes(b"")
    last = tmp_path / "last.jsf"
    synth.write_jsf(last, scene, extras=False)
    rc = cli.main(["mosaic", str(good), str(bad), str(empty), str(last), "--jobs", "1", *COMMON])
    assert rc == 2
    assert (tmp_path / "good.mosaic.tif").exists() and (tmp_path / "last.mosaic.tif").exists()


# ---------------------------------------------------------------------------------------------------------------
# confirmed defects
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.xfail(strict=True, reason="_cmd_mosaic_batch (in-process path, --jobs 1 / --workers 1 / one core) only catches ValueError, "
                                       "FileNotFoundError and OSError; the SystemExit the CLI helpers raise for one bad line "
                                       "(e.g. --heading nmea on an XTF) ends the whole batch. The process-pool path loses the summary too")
def test_batch_one_line_ending_in_system_exit_does_not_stop_the_rest(tmp_path, scene):
    xtf, jsf_ok = tmp_path / "a_first.xtf", tmp_path / "b_second.jsf"
    synth.write_xtf(xtf, scene)
    _jsf_with_rmc(jsf_ok, scene)
    rc = cli.main(["mosaic", str(xtf), str(jsf_ok), "--jobs", "1", "--heading", "nmea", *COMMON])
    assert rc == 2
    assert (tmp_path / "b_second.mosaic.tif").exists()


@pytest.mark.xfail(strict=True, reason="mosaic._accumulate counts samples per cell in uint16; a fish that sits still for ~45 000 pings "
                                       "wraps the count and the cell value (sum / count) is wrong")
def test_many_pings_in_one_place_do_not_overflow_the_cell_count():
    n = 45000
    g = np.arange(0.0, 3.0, 0.1)

    def wf(side):
        return Waterfall(np.full((n, g.size), 5.0, np.float32), g, "ground", side, "sub20", np.arange(n), 1.7e9 + 0.25 * np.arange(n),
                         np.full(n, 3.0), np.full(n, 101.0), np.zeros(n), np.full(n, 10.0), np.zeros(n))

    track = M.FishTrack(time=wf("port").time, E=500000.0 + 1e-3 * np.arange(n) / n, N=np.full(n, 350000.0), heading_deg=np.zeros(n),
                        zone=47, north=True, heading_source="header")
    mos = M.build_mosaic(wf("port"), wf("stbd"), track, pixel_m=0.5)
    v = mos.data[np.isfinite(mos.data)]
    assert np.allclose(v, 5.0, rtol=1e-3)  # every sample is 5, so every cell must be 5
