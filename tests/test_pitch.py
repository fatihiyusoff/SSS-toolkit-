"""Fish pitch: along-track shift of the ping footprint."""
import numpy as np

from sidescan import mosaic as M
from sidescan import viewer as V


def test_pitch_shift_is_altitude_times_tan_pitch():
    sh = M.pitch_shift_m([10.0, -10.0, 0.0, np.nan, 80.0], [20.0, 20.0, 20.0, 20.0, 20.0])
    assert np.allclose(sh[:3], [20 * np.tan(np.radians(10)), -20 * np.tan(np.radians(10)), 0.0])
    assert sh[3] == 0.0                                                      # no pitch reading: no shift
    assert np.isclose(sh[4], 20 * np.tan(np.radians(45)))                    # absurd pitch is limited to 45 degrees


def test_apply_pitch_moves_the_pings_along_the_heading():
    n = 5
    tr = M.FishTrack(time=np.arange(n, dtype=float), E=np.zeros(n), N=np.arange(n, dtype=float), heading_deg=np.full(n, 90.0),
                     zone=10, north=True, heading_source="header")
    out = M.apply_pitch(tr, np.full(n, 10.0), np.full(n, 20.0))
    assert np.allclose(out.E, 20 * np.tan(np.radians(10)))                   # heading east: the shift is to the east
    assert np.allclose(out.N, tr.N)
    assert np.all(tr.E == 0)                                                 # the original track is not changed


def test_pitch_decision():
    pitch = np.array([0.0, 10.0, -10.0, 5.0])
    assert M.pitch_decision("off", {}, pitch)[0] is False
    assert M.pitch_decision("on", {}, pitch)[0] is True
    good = {"none": -0.09, "plus": -0.37, "minus": 0.29, "n": 2000}
    assert M.pitch_decision("auto", good, pitch)[0] is True
    other_sign = {"none": -0.09, "plus": 0.20, "minus": -0.30, "n": 2000}   # the file counts pitch the other way round
    assert M.pitch_decision("auto", other_sign, pitch)[0] is False
    flat = {"none": -0.09, "plus": -0.10, "minus": 0.0, "n": 2000}
    assert M.pitch_decision("auto", flat, pitch)[0] is False
    assert M.pitch_decision("auto", {"none": np.nan, "plus": np.nan, "minus": np.nan, "n": 0}, pitch)[0] is False


def test_settings_accept_the_pitch_choice():
    d = {"pitch": "OFF"}
    assert V.Settings.from_strings(d).pitch == "off"
    assert V.Settings.from_strings({"pitch": "nonsense"}).pitch == "off"
    assert V.Settings.from_strings({}).pitch == "off"
