"""Tests for sidescan.rpl (route position list model, text layout, CSV converters).

Evidence labels:
  [INDEPENDENT] compared with figures worked out separately from the module (equator arc length,
                the ellipsoid's own meridian arc, hand-written files).
  [ROUNDTRIP]   write then read; proves only that the two halves agree.
  [HAND]        a hand-made example in the toolkit's own layout. There is NO test that the files follow
                ICPC Recommendation 11, because that document was not available (see docs/rpl_icpc.md).
"""
import math
import os
import re

import numpy as np
import pytest

from sidescan import geodesy as g
from sidescan import rpl as R

EQ_KM_PER_DEG = g.WGS84.a * math.pi / 180.0 / 1000.0      # one degree of longitude on the equator, km

HAND = """\
# hand-made example, toolkit layout (NOT ICPC Recommendation 11)
@layout: sidescan-rpl 1
@route: Example landing to deep water
@datum: WGS 84
@kp_unit: km
@depth_unit: m
@coordinates: decimal
@utm: 48N
@x-client: Example Co
KP,Latitude,Longitude,Depth,Event,Remarks
0.000000,0.000000,103.000000,0.0,LANDING,beach manhole
{k1:.6f},0.000000,103.100000,35.5,,
{k2:.6f},0.000000,103.250000,120,JOINT,"joint, spare"
"""


def hand_text():
    return HAND.format(k1=0.1 * EQ_KM_PER_DEG, k2=0.25 * EQ_KM_PER_DEG)


def simple(n=4, lat0=3.0, lon0=103.0, dlat=0.05, dlon=0.07):
    pts = [(lat0 + i * dlat, lon0 + i * dlon + 0.01 * (i % 2)) for i in range(n)]
    return R.from_points(pts, depths=[10.0 * (i + 1) for i in range(n)])


def errors(rpl, **kw):
    return [i for i in rpl.validate(**kw) if i.severity == "error"]


# =============================================================================================
# coordinates in text
# =============================================================================================
@pytest.mark.parametrize("text,axis,val", [
    ("3.8077", "lat", 3.8077), ("-3.8077", "lat", -3.8077), ("103.326", "lon", 103.326),
    ("03 48.462 N", "lat", 3 + 48.462 / 60), ("03 48.462 S", "lat", -(3 + 48.462 / 60)),
    ("N 3 48 27.7", "lat", 3 + 48 / 60 + 27.7 / 3600), ("103 19 33.6 E", "lon", 103 + 19 / 60 + 33.6 / 3600),
    ("103d19m33.6sW", "lon", -(103 + 19 / 60 + 33.6 / 3600)), ("3°48'27.7\"S", "lat", -(3 + 48 / 60 + 27.7 / 3600)),
    ("  7.5n ", "lat", 7.5), ("0", "lon", 0.0),
])
def test_parse_coordinate_good(text, axis, val):
    """[INDEPENDENT] values computed by hand from degrees, minutes, seconds."""
    assert R.parse_coordinate(text, axis) == pytest.approx(val, abs=1e-12)


@pytest.mark.parametrize("text,axis,frag", [
    ("", "lat", "empty"), ("abc", "lat", "not a coordinate"), ("3 75 N", "lat", "below 60"),
    ("3 10 70 N", "lat", "below 60"), ("-3 10 N", "lat", "minus sign and a hemisphere"),
    ("3.5 10 N", "lat", "only the last number"), ("103 E", "lat", "wrong for a latitude"),
    ("3 N", "lon", "wrong for a longitude"), ("3 N S", "lat", "more than one"), ("1 2 3 4", "lat", "not a coordinate"),
    ("3,5", "lat", "not a coordinate"), ("--3", "lat", "misplaced sign"),
])
def test_parse_coordinate_bad(text, axis, frag):
    with pytest.raises(R.RPLError, match=frag):
        R.parse_coordinate(text, axis)


def test_format_coordinate_ddm_and_carry():
    assert R.format_coordinate(3.8077, "lat", "ddm") == "03 48.462000 N"
    assert R.format_coordinate(-103.5, "lon", "ddm") == "103 30.000000 W"
    assert R.format_coordinate(2.99999999999, "lat", "ddm") == "03 00.000000 N"     # 60.000000 minutes carries
    with pytest.raises(ValueError):
        R.format_coordinate(1.0, "lat", "dms")
    for v in (0.0, 3.123456789, -3.123456789, 89.999999, -0.0000005):
        assert R.parse_coordinate(R.format_coordinate(v, "lat", "ddm"), "lat") == pytest.approx(v, abs=1e-8)


# =============================================================================================
# hand-made example, reading, KP
# =============================================================================================
def test_hand_example_reads():
    """[HAND] a small file written by hand in the toolkit layout."""
    r = R.parse_rpl(hand_text())
    assert r.header.route_name == "Example landing to deep water"
    assert r.header.utm_zone == 48 and r.header.utm_north
    assert r.header.extra == {"x-client": "Example Co"}
    assert r.header.comments == ["hand-made example, toolkit layout (NOT ICPC Recommendation 11)"]
    assert len(r) == 3
    assert [x.event for x in r.records] == ["LANDING", "", "JOINT"]
    assert r.records[2].remarks == "joint, spare"
    assert r.records[2].depth_m == 120.0
    assert r.records[0].line == 11
    assert errors(r) == []


def test_kp_on_equator_independent():
    """[INDEPENDENT] on the equator a geodesic is the equator itself: KP = a * delta-lambda."""
    r = R.parse_rpl(hand_text())
    kp = r.computed_kp()
    assert kp == pytest.approx([0.0, 0.1 * EQ_KM_PER_DEG, 0.25 * EQ_KM_PER_DEG], abs=1e-9)
    assert r.length_km() == pytest.approx(0.25 * EQ_KM_PER_DEG, abs=1e-9)


def test_kp_on_meridian_independent():
    """[INDEPENDENT] along a meridian the geodesic length is the ellipsoid's meridian arc difference."""
    pts = [(0.0, 103.0), (0.5, 103.0), (1.0, 103.0)]
    r = R.from_points(pts)
    arc = g.WGS84.meridian_arc
    want = (float(arc(1.0)) - float(arc(0.0))) / 1000.0
    assert r.records[-1].kp == pytest.approx(want, abs=1e-6)


def test_kp_start_offset_and_recompute():
    r = R.from_points([(0.0, 100.0), (0.0, 101.0)], kp_start=12.5)
    assert r.records[0].kp == 12.5
    assert r.records[1].kp == pytest.approx(12.5 + EQ_KM_PER_DEG, abs=1e-9)
    r.recompute_kp(0.0)
    assert r.records[0].kp == 0.0


def test_position_at_kp_matches_vertices():
    r = simple()
    for rec in r.records:
        lat, lon, _az = r.position_at_kp(rec.kp)
        assert lat == pytest.approx(rec.lat, abs=1e-8) and lon == pytest.approx(rec.lon, abs=1e-8)


def test_ellipsoid_comes_from_header():
    """The header's ellipsoid, not a hard-wired WGS 84, drives KP."""
    base = [(1.0, 103.0), (4.0, 105.0)]
    a = R.from_points(base)
    b = R.from_points(base, header=R.RPLHeader(datum="Kertau 1968", ellipsoid="Everest 1830 Modified"))
    c = R.from_points(base, header=R.RPLHeader(ellipsoid="7018"))               # EPSG code as text
    want = g.Route([p[0] for p in base], [p[1] for p in base], g.EVEREST_1830_MODIFIED).length_m / 1000.0
    assert b.records[-1].kp == pytest.approx(want, abs=1e-9)
    assert c.records[-1].kp == pytest.approx(want, abs=1e-9)
    assert abs(b.records[-1].kp - a.records[-1].kp) > 0.02                      # a different ellipsoid does matter


def test_unknown_datum_warns_and_unknown_ellipsoid_errors():
    r = simple()
    r.header.datum = "Somewhere 1950"
    w = [i for i in r.validate() if i.severity == "warning"]
    assert any("WGS 84 was assumed" in i.message for i in w)
    r.header.datum = "WGS84"
    assert not any("assumed" in i.message for i in r.validate())
    r.header.ellipsoid = "Nonsense 1"
    assert any("Nonsense 1" in i.message for i in errors(r))


def test_course_changes_signs():
    """[INDEPENDENT] east then south is a right (starboard, +) turn of about 90 deg; east then north is left (-)."""
    right = R.from_points([(0.0, 103.0), (0.0, 103.1), (-0.1, 103.1)])
    left = R.from_points([(0.0, 103.0), (0.0, 103.1), (0.1, 103.1)])
    assert right.course_changes() == pytest.approx([90.0], abs=0.05)
    assert left.course_changes() == pytest.approx([-90.0], abs=0.05)
    straight = R.from_points([(0.0, 103.0), (0.0, 103.1), (0.0, 103.2)])
    assert straight.course_changes() == pytest.approx([0.0], abs=1e-9)
    assert R.from_points([(0.0, 103.0), (0.0, 103.1)]).course_changes().size == 0
    az = right.azimuths()
    assert az[0] == pytest.approx(90.0, abs=1e-9) and az[1] == pytest.approx(180.0, abs=0.05)


# =============================================================================================
# round trips
# =============================================================================================
@pytest.mark.parametrize("coords", ["decimal", "ddm"])
def test_text_layout_round_trip(tmp_path, coords):
    """[ROUNDTRIP] model -> file -> model, both coordinate styles."""
    src = simple(6)
    src.header = R.RPLHeader(route_name="Round trip, with comma", datum="WGS 84", comments=["first", "second"],
                             extra={"x-job": "J1"})
    src.records[1].event = "ALTER COURSE"
    src.records[3].remarks = 'has "quotes", and a comma'
    p = tmp_path / "a.rpl"
    R.write_rpl(src, p, coordinates=coords)
    back = R.read_rpl(p)
    assert back.header.route_name == src.header.route_name
    assert back.header.comments == ["first", "second"] and back.header.extra == {"x-job": "J1"}
    assert len(back) == len(src)
    for a, b in zip(src.records, back.records):
        assert b.kp == pytest.approx(a.kp, abs=1e-6)
        assert b.lat == pytest.approx(a.lat, abs=1e-8) and b.lon == pytest.approx(a.lon, abs=1e-8)
        assert b.depth_m == pytest.approx(a.depth_m, abs=1e-3)
        assert (b.event, b.remarks) == (a.event, a.remarks)
    assert errors(back) == []
    assert not os.path.exists(str(p) + ".tmp")


def test_units_in_file_are_converted(tmp_path):
    """KP in nautical miles and depth in feet are converted to km and metres on read, and back on write."""
    nm_per_km = 1 / 1.852
    text = ("@layout: sidescan-rpl 1\n@kp_unit: nm\n@depth_unit: ft\n"
            "KP,Latitude,Longitude,Depth\n"
            f"0,0,100,10\n{EQ_KM_PER_DEG * nm_per_km:.9f},0,101,100\n")
    r = R.parse_rpl(text)
    assert r.records[1].kp == pytest.approx(EQ_KM_PER_DEG, abs=1e-6)
    assert r.records[1].depth_m == pytest.approx(30.48, abs=1e-9)
    assert errors(r) == []
    out = R.format_rpl(r, kp_unit="nm", depth_unit="ft")
    assert "@kp_unit: nm" in out and "@depth_unit: ft" in out
    assert R.parse_rpl(out).records[1].depth_m == pytest.approx(30.48, abs=1e-3)
    assert R.parse_rpl(R.format_rpl(r, kp_unit="m", depth_unit="fm")).records[1].kp == pytest.approx(EQ_KM_PER_DEG, abs=1e-6)
    assert R.parse_rpl(R.format_rpl(r, kp_unit="m", depth_unit="fm")).records[1].depth_m == pytest.approx(30.48, abs=2e-3)


def test_wrong_depth_unit_is_caught_by_range():
    """A value of 30000 stated as metres (really feet?) is deeper than any ocean and is refused with a hint.
    A unit mistake that stays inside 0..11000 cannot be caught by any range check."""
    r = R.parse_rpl("@layout: sidescan-rpl 1\n@kp_unit: km\n@depth_unit: m\nKP,Latitude,Longitude,Depth\n"
                    f"0,0,100,10\n{EQ_KM_PER_DEG:.6f},0,101,30000\n")
    e = errors(r)
    assert len(e) == 1 and e[0].record == 2 and "check the unit" in e[0].message


def test_easting_northing_read_write(tmp_path):
    """[INDEPENDENT] positions given only as UTM 48N are converted with geodesy; writer can add E/N back."""
    E, N = 450000.0, 331000.0
    lat, lon = g.utm_to_latlon(E, N, 48, True, g.WGS84)
    lat2, lon2 = g.utm_to_latlon(E + 5000.0, N + 3000.0, 48, True, g.WGS84)
    kp = g.Route([lat, lat2], [lon, lon2]).length_m / 1000.0
    text = ("@layout: sidescan-rpl 1\n@kp_unit: km\n@depth_unit: m\n@utm: 48N\n"
            f"KP,Easting,Northing,Depth\n0,{E},{N},20\n{kp:.6f},{E + 5000},{N + 3000},25\n")
    r = R.parse_rpl(text)
    assert r.records[0].lat == pytest.approx(float(lat), abs=1e-10)
    assert errors(r) == []
    out = R.format_rpl(r, include_en=True)
    back = R.parse_rpl(out)
    assert back.records[1].easting == pytest.approx(E + 5000, abs=2e-3)
    assert errors(back) == []
    south = R.RPLHeader(utm_zone=48, utm_north=False)
    assert "@utm: 48S" in R.format_rpl(R.from_points([(-3.0, 103.0), (-3.1, 103.0)], header=south))


def test_en_disagreeing_with_latlon_is_an_error():
    r = R.parse_rpl("@layout: sidescan-rpl 1\n@kp_unit: km\n@depth_unit: m\n@utm: 48N\n"
                    "KP,Latitude,Longitude,Easting,Northing\n0,3.0,103.0,500000,331000\n")
    E, N = g.utm_projection(48).forward(3.0, 103.0)
    r.records[0].easting, r.records[0].northing = float(E) + 10.0, float(N)
    r2 = R.from_points([(3.0, 103.0), (3.1, 103.0)], header=R.RPLHeader(utm_zone=48))
    r2.records[0].easting, r2.records[0].northing = float(E) + 10.0, float(N)
    assert any("disagree" in i.message and i.record == 1 for i in errors(r2))
    r2.records[0].easting = float(E)
    assert errors(r2) == []
    r3 = R.from_points([(3.0, 103.0), (3.1, 103.0)])
    r3.records[0].easting, r3.records[0].northing = 1.0, 2.0
    assert any("no UTM zone" in i.message for i in errors(r3))


# =============================================================================================
# malformed files
# =============================================================================================
BASE = "@layout: sidescan-rpl 1\n@kp_unit: km\n@depth_unit: m\n"


@pytest.mark.parametrize("text,frag", [
    ("KP,Latitude,Longitude\n0,0,100\n", "missing '@layout"),
    ("@layout: icpc-11 4E\n@kp_unit: km\n@depth_unit: m\nKP,Latitude,Longitude\n", "does not read ICPC"),
    ("@layout: sidescan-rpl 2\n@kp_unit: km\n@depth_unit: m\nKP,Latitude,Longitude\n", "is not 'sidescan-rpl 1'"),
    ("@layout: sidescan-rpl 1\n@depth_unit: m\nKP,Latitude,Longitude\n", "missing '@kp_unit"),
    ("@layout: sidescan-rpl 1\n@kp_unit: km\nKP,Latitude,Longitude\n", "missing '@depth_unit"),
    (BASE.replace("km", "furlong") + "KP,Latitude,Longitude\n", "furlong"),
    (BASE + "@bogus: 1\nKP,Latitude,Longitude\n", "unknown header key 'bogus'"),
    (BASE + "@route: a\n@route: b\nKP,Latitude,Longitude\n", "given twice"),
    (BASE + "@route a\nKP,Latitude,Longitude\n", "must look like"),
    (BASE + "@utm: 61N\nKP,Latitude,Longitude\n", "@utm"),
    (BASE + "@coordinates: dms\nKP,Latitude,Longitude\n", "@coordinates"),
    (BASE + "", "no column row"),
    (BASE + "KP,Latitude,Longitude\n@route: late\n", "after the column row"),
    (BASE + "KP,Latitude,Longitude,Colour\n0,0,100,red\n", "unknown column 'Colour'"),
    (BASE + "KP,KP,Latitude,Longitude\n0,0,0,100\n", "repeats 'kp'"),
    (BASE + "Latitude,Longitude\n0,100\n", "no KP column"),
    (BASE + "KP,Latitude\n0,0\n", "needs Latitude and Longitude"),
    (BASE + "KP,Latitude,Longitude\nabc,0,100\n0,0,100\n", "line 5: KP 'abc' is not a number"),
    (BASE + "KP,Latitude,Longitude\n0,0,100,7\n", "4 fields but the column row has 3"),
    (BASE + "KP,Latitude,Longitude\n0,0,\n", "both be given"),
    (BASE + "KP,Latitude,Longitude\n0,,\n", "no position"),
    (BASE + "KP,Latitude,Longitude\n0,xx,100\n", "line 5: lat 'xx'"),
    (BASE + "KP,Easting,Northing\n0,1,2\n", "no UTM zone"),
    (BASE + "KP,Latitude,Longitude,Depth\n0,0,100,nan\n", "not finite"),
    (BASE + 'KP,Latitude,Longitude,Remarks\n0,0,100,"two\nlines"\n', "one record per line"),
])
def test_malformed_files_raise_clear_errors(text, frag):
    with pytest.raises(R.RPLError, match=re.escape(frag)):
        R.parse_rpl(text)


def test_read_missing_file_and_bad_bytes(tmp_path):
    with pytest.raises(R.RPLError, match="cannot read"):
        R.read_rpl(tmp_path / "nope.rpl")
    p = tmp_path / "latin.rpl"
    p.write_bytes((BASE + "KP,Latitude,Longitude,Remarks\n0,0,100,caf\xe9\n1,0,100.1,x\n").encode("latin-1"))
    assert R.read_rpl(p).records[0].remarks == "caf\xe9"
    q = tmp_path / "bom.rpl"
    q.write_bytes(b"\xef\xbb\xbf" + (BASE + "KP,Latitude,Longitude\n0,0,100\n1,0,100.1\n").encode())
    assert len(R.read_rpl(q)) == 2


def test_colmap_renames_columns():
    text = BASE + "Chainage_km,Y,X,Water\n0,0,100,5\n"
    with pytest.raises(R.RPLError, match="unknown column"):
        R.parse_rpl(text)
    r = R.parse_rpl(text, colmap={"lat": "Y", "lon": "X", "depth": "Water"})
    assert r.records[0].lon == 100.0 and r.records[0].depth_m == 5.0
    with pytest.raises(R.RPLError, match="unknown field"):
        R.parse_rpl(text, colmap={"colour": "X"})


# =============================================================================================
# validation
# =============================================================================================
def test_valid_list_has_no_findings():
    assert simple(5).validate() == []


def test_too_few_records():
    assert any("at least two" in i.message for i in errors(R.RoutePositionList()))
    one = R.RoutePositionList(records=[R.RPLRecord(0.0, 1.0, 100.0)])
    assert any("at least two" in i.message for i in errors(one))


def test_kp_must_not_decrease():
    r = simple(4)
    r.records[2].kp = r.records[1].kp - 1.0
    msgs = [i for i in errors(r) if "must not decrease" in i.message]
    assert msgs and msgs[0].record == 3


def test_same_kp_different_place_and_repeated_position():
    r = simple(3)
    r.records[1].kp = r.records[0].kp
    assert any("same KP" in i.message and i.record == 2 for i in errors(r))
    # a joint written twice at one place with equal KP is fine
    s = R.from_points([(1.0, 100.0), (1.0, 100.0), (1.0, 100.1)])
    assert errors(s) == []
    assert any("same position as record 1" in i.message for i in s.validate() if i.severity == "warning")
    s.records[1].kp = 0.5
    assert any("KP advances" in i.message for i in errors(s))


@pytest.mark.parametrize("field,val,frag", [
    ("lat", 91.0, "outside -90..90"), ("lat", -90.5, "outside -90..90"), ("lat", float("nan"), "latitude is missing"),
    ("lon", 180.5, "outside -180..180"), ("lon", 250.0, "outside -180..180"), ("lon", None, "longitude is missing"),
    ("kp", None, "KP is missing"), ("kp", float("inf"), "KP is missing"),
    ("depth_m", 12000.0, "deeper than any ocean"), ("depth_m", -900.0, "far above sea level"),
    ("depth_m", float("nan"), "not a finite"),
])
def test_range_errors(field, val, frag):
    r = simple(4)
    setattr(r.records[2], field, val)
    e = errors(r)
    assert any(frag in i.message and i.record == 3 for i in e), [str(i) for i in e]


def test_negative_depth_is_only_a_warning():
    r = simple(3)
    r.records[0].depth_m = -2.0
    assert errors(r) == []
    assert any("negative depth" in i.message for i in r.validate())


def test_kp_mismatch_tolerance_and_severity():
    r = simple(4)
    r.records[3].kp += 0.010                                   # 10 m out
    e = errors(r)
    assert len(e) == 1 and e[0].record == 4 and "+10." in e[0].message and "geodesic KP" in e[0].message
    assert errors(r, kp_tol_m=20.0) == []
    w = r.validate(kp_mismatch_is_error=False)
    assert all(i.severity == "warning" for i in w) and w
    r.records[3].kp -= 0.010
    r.records[3].kp += 0.0004                                  # 0.4 m: within the 3-decimal rounding band
    assert errors(r) == []


def test_kp_rounded_to_three_decimals_passes():
    r = simple(8)
    for x in r.records:
        x.kp = round(x.kp, 3)
    assert errors(r) == []


def test_allowed_events():
    r = simple(3)
    r.records[1].event = "joint"
    r.records[2].event = "WIDGET"
    e = errors(r, allowed_events=["Joint", "Landing"])
    assert len(e) == 1 and e[0].record == 3 and "WIDGET" in e[0].message
    assert errors(r) == []                                    # free text unless a list is given


def test_require_valid_and_write_refuse_bad_lists(tmp_path):
    r = simple(4)
    r.records[1].lat = 95.0
    with pytest.raises(R.RPLValidationError, match="outside -90..90") as ei:
        r.require_valid()
    assert ei.value.issues and isinstance(ei.value, R.RPLError)
    with pytest.raises(R.RPLValidationError):
        R.write_rpl(r, tmp_path / "bad.rpl")
    assert not (tmp_path / "bad.rpl").exists()
    with pytest.raises(R.RPLValidationError):
        R.to_csv(r, tmp_path / "bad.csv")
    R.write_rpl(r, tmp_path / "forced.rpl", validate=False)   # explicit opt-out is allowed
    assert (tmp_path / "forced.rpl").exists()
    many = simple(12)
    for x in many.records:
        x.lat = 99.0
    with pytest.raises(R.RPLValidationError, match="more"):
        many.require_valid()


def test_writer_unit_and_style_errors(tmp_path):
    r = simple(3)
    with pytest.raises(R.RPLError, match="unknown unit"):
        R.format_rpl(r, kp_unit="mile")
    with pytest.raises(R.RPLError, match="unknown unit"):
        R.format_rpl(r, depth_unit="yd")
    with pytest.raises(R.RPLError, match="coordinates"):
        R.format_rpl(r, coordinates="dms")
    with pytest.raises(R.RPLError, match="UTM zone"):
        R.format_rpl(r, include_en=True)
    with pytest.raises(R.RPLError, match="cannot write"):
        R.write_rpl(r, tmp_path / "no_such_dir" / "x.rpl")


# =============================================================================================
# plain CSV converters
# =============================================================================================
def test_csv_round_trip(tmp_path):
    src = simple(5)
    p = tmp_path / "r.csv"
    R.to_csv(src, p)
    head = p.read_text().splitlines()[0]
    assert head == "KP,Latitude,Longitude,Depth"
    back = R.from_csv(p)
    assert len(back) == 5 and errors(back) == []
    for a, b in zip(src.records, back.records):
        assert (b.kp, b.lat, b.lon, b.depth_m) == pytest.approx((a.kp, a.lat, a.lon, a.depth_m), abs=1e-6)


def test_csv_events_and_units_round_trip(tmp_path):
    src = simple(4)
    src.records[0].event = "LANDING"
    p = tmp_path / "r.csv"
    R.to_csv(src, p, kp_unit="nm", depth_unit="ft")
    head = p.read_text().splitlines()[0]
    assert head == "KP (nm),Latitude,Longitude,Depth (ft),Event,Remarks"
    back = R.from_csv(p)                                     # units come from the titles
    assert back.records[3].kp == pytest.approx(src.records[3].kp, abs=1e-5)
    assert back.records[3].depth_m == pytest.approx(src.records[3].depth_m, abs=1e-3)
    assert back.records[0].event == "LANDING"
    other = R.from_csv(p, kp_unit="km", depth_unit="m")      # explicit arguments win over the titles
    assert other.records[3].depth_m == pytest.approx(src.records[3].depth_m / 0.3048, abs=1e-3)


def test_csv_aliases_delimiters_and_comments(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("# survey export\nChainage;Lat;Long;Water Depth;Comment\n"
                 "0;03 00.000 N;103 00.000 E;12;start\n"
                 "5.5;3.05;103.05;14;\n", encoding="utf-8")
    r = R.from_csv(p)
    assert r.records[0].lat == 3.0 and r.records[0].lon == 103.0 and r.records[0].remarks == "start"
    t = tmp_path / "t.csv"
    t.write_text("kp\tlatitude\tlongitude\n0\t1\t100\n1\t1\t100.00898\n")
    assert len(R.from_csv(t)) == 2


def test_csv_missing_kp_and_fill(tmp_path):
    p = tmp_path / "nokp.csv"
    p.write_text("lat,lon,depth\n0,100,5\n0,101,6\n0,102,7\n")
    with pytest.raises(R.RPLError, match="no KP column"):
        R.from_csv(p)
    r = R.from_csv(p, fill_kp=True, kp_start=2.0)
    assert [x.kp for x in r.records] == pytest.approx([2.0, 2.0 + EQ_KM_PER_DEG, 2.0 + 2 * EQ_KM_PER_DEG], abs=1e-9)
    assert errors(r) == []


def test_csv_errors(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("")
    with pytest.raises(R.RPLError, match="empty"):
        R.from_csv(p)
    p.write_text("KP,Lat\n0,1\n")
    with pytest.raises(R.RPLError, match="Latitude and Longitude"):
        R.from_csv(p)
    p.write_text("KP,Lat,Lon,Depth (yd)\n0,1,2,3\n")
    with pytest.raises(R.RPLError, match="unknown column"):
        R.from_csv(p)
    p.write_text("KP,Lat,Lon\n0,1,2\n")
    with pytest.raises(R.RPLError, match="KP unit"):
        R.from_csv(p, kp_unit="mile")
    with pytest.raises(R.RPLError, match="depth unit"):
        R.from_csv(p, depth_unit="yd")


def test_from_points_checks():
    with pytest.raises(R.RPLError, match="at least two"):
        R.from_points([(0.0, 0.0)])
    with pytest.raises(R.RPLError, match="one value per point"):
        R.from_points([(0.0, 0.0), (1.0, 1.0)], depths=[1.0])
    with pytest.raises(R.RPLError, match="not finite"):
        R.from_points([(0.0, 0.0), (float("nan"), 1.0)])
    r = R.from_points([(0.0, 0.0), (1.0, 1.0)], depths=[None, 5.0])
    assert r.records[0].depth_m is None and r.records[1].depth_m == 5.0 and errors(r) == []


# =============================================================================================
# plain point / line / GeoJSON exports
# =============================================================================================
def test_points_lines_geojson():
    r = simple(4)
    r.records[1].event = "JOINT"
    pts = r.to_points()
    assert pts[0] == (r.records[0].lat, r.records[0].lon) and len(pts) == 4
    lines = r.to_lines()
    assert len(lines) == 3 and lines[1] == (pts[1], pts[2])
    gj = r.to_geojson()
    assert gj["type"] == "FeatureCollection" and len(gj["features"]) == 5
    line = gj["features"][0]["geometry"]
    assert line["type"] == "LineString" and line["coordinates"][0] == [r.records[0].lon, r.records[0].lat]   # lon first
    assert gj["features"][2]["properties"]["event"] == "JOINT"
    broken = R.RoutePositionList(records=[R.RPLRecord(0.0, None, None)])
    with pytest.raises(R.RPLError, match="usable latitude"):
        broken.to_points()


def test_module_has_no_gui_imports():
    src = open(R.__file__, encoding="utf-8").read()
    assert not re.search(r"^\s*(import|from)\s+(tkinter|PyQt\d?|PySide\d?|matplotlib)\b", src, re.M)
    assert "sidescan.gui" not in src
