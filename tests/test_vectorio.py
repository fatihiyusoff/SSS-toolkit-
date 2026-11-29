"""Vector interchange: feature model, validation, GeoJSON, CSV, GPX, KML, Shapefile, DXF R12, GeoPackage and the contacts adapters.

The byte-level tests encode rules read from the written specs (ESRI shapefile white paper, GeoPackage 1.4, GPX 1.1 XSD, RFC 7946,
KML 2.2 XSD); the file-opens-in-QGIS part cannot be tested here (no GDAL)."""
import json
import math
import os
import sqlite3
import struct
import warnings
import zipfile
import xml.etree.ElementTree as ET

import pytest

from sidescan import contacts as CT
from sidescan import vectorio as V
from sidescan.geo import latlon_to_utm

pytestmark = pytest.mark.filterwarnings("ignore::sidescan.vectorio.VectorWarning")  # the tests that need a warning say so with pytest.warns
GPX = "{http://www.topografix.com/GPX/1/1}"
KML = "{http://www.opengis.net/kml/2.2}"


def sample():
    fc = V.FeatureCollection([], V.WGS84, "sample")
    fc.add(V.point(103.8, 1.3), {"name": "C001", "class": "Boulder", "length_m": 2.5, "ping": 10, "ok": True, "notes": 'a, "b" é'})
    fc.add(V.linestring([(103.8, 1.3), (103.9, 1.4), (104.0, 1.35)]), {"name": "route", "kp": 1})
    fc.add(V.polygon([(103, 1), (104, 1), (104, 2), (103, 2)], [(103.3, 1.3), (103.6, 1.3), (103.6, 1.6), (103.3, 1.6)]), {"name": "zone"})
    return fc


def only(fc, fam):
    return V.FeatureCollection([f for f in fc if f.geometry.family == fam], fc.crs, fc.name)


def codes(issues):
    return {i.code for i in issues}


# ---------------------------------------------------------------- model, CRS, angles
def test_crs_helpers():
    assert V.epsg_of("EPSG:32648") == 32648 and V.epsg_of("urn:ogc:def:crs:EPSG::4326") == 4326 and V.epsg_of("") is None
    assert V.utm_of("EPSG:32648") == (48, True) and V.utm_of("EPSG:32748") == (48, False) and V.utm_of("EPSG:4326") is None
    assert V.utm_of('PROJCS["WGS_1984_UTM_Zone_49N",GEOGCS[...]]') == (49, True)
    assert V.is_wgs84("EPSG:4326") and V.is_wgs84("urn:ogc:def:crs:OGC:1.3:CRS84") and not V.is_wgs84("EPSG:32648")
    assert V.is_geographic("EPSG:4742") and not V.is_geographic("EPSG:3375") and not V.is_geographic("")
    assert V.crs_from_wkt(V.esri_wkt("EPSG:4326")) == "EPSG:4326"
    assert V.crs_from_wkt(V.esri_wkt("EPSG:32648")) == "EPSG:32648" and V.crs_from_wkt(V.esri_wkt("EPSG:32749")) == "EPSG:32749"
    assert "Central_Meridian\",105.0" in V.esri_wkt("EPSG:32648") and "False_Northing\",10000000.0" in V.esri_wkt("EPSG:32748")
    assert V.esri_wkt("EPSG:3375") is None
    assert V.crs_from_wkt('PROJCS["x",AUTHORITY["EPSG","3375"]]') == "EPSG:3375"


def test_utm_round_trip():
    fc = V.FeatureCollection([V.Feature(V.point(103.8, 1.3), {"a": 1}), V.Feature(V.linestring([(103.8, 1.3), (103.9, 1.4)]))], V.WGS84)
    u = V.to_utm(fc)
    assert u.crs == "EPSG:32648" and 100000 < u.features[0].geometry.coordinates[0] < 900000
    back = V.to_wgs84(u)
    assert back.crs == V.WGS84 and back.features[0].geometry.coordinates == pytest.approx((103.8, 1.3), abs=1e-8)
    assert back.features[1].geometry.coordinates[1] == pytest.approx((103.9, 1.4), abs=1e-8)
    with pytest.raises(V.VectorError):
        V.to_wgs84(V.FeatureCollection([], "EPSG:3375"))


def test_geometry_rules():
    with pytest.raises(V.VectorError):
        V.Geometry("Circle", [])
    pg = V.polygon([(0, 0), (1, 0), (1, 1)])
    assert pg.coordinates[0][0] == pg.coordinates[0][-1] and len(pg.coordinates[0]) == 4
    assert V.ring_area([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]) == 1.0 and V.ring_area([(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)]) == -1.0
    assert V.FeatureCollection([V.Feature(V.point(1, 2))]).bounds() == (1, 2, 1, 2)


def test_parse_angle():
    assert V.parse_angle("3.5") == 3.5 and V.parse_angle(-3.25) == -3.25
    assert V.parse_angle("3 07.5 N") == pytest.approx(3 + 7.5 / 60)
    assert V.parse_angle("S 3 07.5") == pytest.approx(-(3 + 7.5 / 60))
    assert V.parse_angle("103° 49.5' E") == pytest.approx(103 + 49.5 / 60)
    assert V.parse_angle("103:49:30.0W") == pytest.approx(-(103 + 49 / 60 + 30 / 3600))
    assert V.parse_angle("-3 7.5") == pytest.approx(-(3 + 7.5 / 60))
    assert V.parse_angle("3,5") == 3.5
    for bad in ("", "abc", "3 75 N", "1 2 3 4", "3.5 20"):
        with pytest.raises(ValueError):
            V.parse_angle(bad)


def test_format_ddm_dms_round_trip():
    for v, ax in ((1.3, "lat"), (-3.123456, "lat"), (103.8123, "lon"), (-120.4, "lon"), (0.0, "lat")):
        assert V.parse_angle(V.format_ddm(v, ax, 6)) == pytest.approx(v, abs=1e-7)
        assert V.parse_angle(V.format_dms(v, ax, 4)) == pytest.approx(v, abs=1e-6)
    assert V.format_ddm(1.9999999999, "lat", 4).startswith("2° 00.0000'")  # minutes never print as 60
    assert V.format_ddm(-3.5, "lat", 2) == "3° 30.00' S"


# ---------------------------------------------------------------- validation
def test_validate_clean_and_nan():
    assert V.validate(sample()) == []
    fc = V.FeatureCollection([V.Feature(V.point(float("nan"), 1.0)), V.Feature(None)])
    assert "nan" in codes(V.validate(fc)) and "empty" in codes(V.validate(fc))


def test_validate_rings_and_lines():
    bad = V.Geometry("Polygon", [[(0, 0), (1, 0), (1, 1), (0, 1)]])  # not closed
    tiny = V.Geometry("Polygon", [[(0, 0), (1, 0), (0, 0)]])
    flat = V.Geometry("Polygon", [[(0, 0), (1, 0), (2, 0), (0, 0)]])
    short = V.Geometry("LineString", [(0, 0)])
    dup = V.Geometry("LineString", [(0, 0), (0, 0), (1, 1)])
    hole = V.Geometry("Polygon", [[(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)], [(10, 10), (11, 10), (11, 11), (10, 10)]])
    got = [codes(V.validate(V.FeatureCollection([V.Feature(g)]))) for g in (bad, tiny, flat, short, dup, hole)]
    assert "unclosed_ring" in got[0] and "empty" in got[1] and "zero_area" in got[2] and "empty" in got[3]
    assert "dup_vertex" in got[4] and "hole_outside" in got[5]


def test_validate_ranges_and_axis_order():
    assert "axis_swapped" in codes(V.validate(V.FeatureCollection([V.Feature(V.point(1.3, 103.8))])))  # lat, lon exchanged
    assert "lat_range" in codes(V.validate(V.FeatureCollection([V.Feature(V.point(100.0, 95.0))])))
    assert "lon_range" in codes(V.validate(V.FeatureCollection([V.Feature(V.point(-190.0, 5.0))])))
    assert "lon_0_360" in codes(V.validate(V.FeatureCollection([V.Feature(V.point(190.0, 5.0))])))
    ok = V.FeatureCollection([V.Feature(V.point(-4.0, 52.0))])  # looks valid either way: only a region check can tell
    assert V.validate(ok) == []
    sw = V.FeatureCollection([V.Feature(V.point(52.0, -4.0))])
    assert "axis_swapped" in codes(V.validate(sw, expected_bounds=(-10, 45, 5, 60)))
    anti = V.FeatureCollection([V.Feature(V.linestring([(179.0, 0.0), (-179.0, 0.0)]))])
    assert "antimeridian" in codes(V.validate(anti))


def test_validate_projected():
    ok = V.FeatureCollection([V.Feature(V.point(400000.0, 150000.0))], "EPSG:32648")
    assert V.validate(ok) == []
    deg = V.FeatureCollection([V.Feature(V.point(103.8, 1.3))], "EPSG:32648")
    assert {"crs_mismatch", "utm_range"} <= codes(V.validate(deg))
    sw = V.FeatureCollection([V.Feature(V.point(150000.0 + 1e6, 400000.0))], "EPSG:32648")
    assert any("exchanged" in i.message for i in V.validate(sw))
    assert "crs_unknown" in codes(V.validate(V.FeatureCollection([V.Feature(V.point(1, 2))], "")))


# ---------------------------------------------------------------- GeoJSON
def test_geojson_rfc7946_rings_and_members(tmp_path):
    p = V.write_geojson(sample(), str(tmp_path / "a.geojson"))
    d = json.load(open(p, encoding="utf-8"))
    assert d["type"] == "FeatureCollection" and d["bbox"] == [103.0, 1.0, 104.0, 2.0] and d["name"] == "sample"
    poly = d["features"][2]["geometry"]["coordinates"]
    assert V.ring_area(poly[0]) > 0 and V.ring_area(poly[1]) < 0  # exterior counter-clockwise, hole clockwise (RFC 7946 3.1.6)
    assert all(r[0] == r[-1] for r in poly)
    assert d["features"][0]["geometry"]["coordinates"] == [103.8, 1.3]  # lon, lat
    back = V.read_geojson(p)
    assert back.crs == V.WGS84 and back.features[0].properties["notes"] == 'a, "b" é' and back.features[2].geometry.type == "Polygon"


def test_geojson_orients_clockwise_input():
    cw = V.Geometry("Polygon", [[(0, 0), (0, 1), (1, 1), (1, 0), (0, 0)]])
    d = V.to_geojson_dict(V.FeatureCollection([V.Feature(cw)]))
    assert V.ring_area(d["features"][0]["geometry"]["coordinates"][0]) > 0


def test_geojson_refusals_and_extras(tmp_path):
    with pytest.raises(V.VectorError):
        V.write_geojson(V.FeatureCollection([V.Feature(V.point(float("nan"), 1))]), str(tmp_path / "x.json"))
    with pytest.raises(V.VectorError):
        V.write_geojson(V.FeatureCollection([V.Feature(V.point(4e5, 1e5))], "EPSG:32648"), str(tmp_path / "x.json"))
    p = V.write_geojson(V.FeatureCollection([V.Feature(V.point(4e5, 1e5), {"v": float("inf")})], "EPSG:32648"), str(tmp_path / "u.json"), legacy_crs=True)
    d = json.load(open(p))
    assert d["crs"]["properties"]["name"] == "urn:ogc:def:crs:EPSG::32648" and d["features"][0]["properties"]["v"] is None
    assert V.read_geojson(p).crs == "EPSG:32648"
    with pytest.raises(V.VectorError):
        V.read_geojson("{not json")
    with pytest.raises(V.VectorError):
        V.read_geojson('{"type": "Banana"}')


def test_geojson_read_variants():
    fc = V.read_geojson('{"type":"Point","coordinates":[1,2,3]}')
    assert fc.features[0].geometry.coordinates == (1.0, 2.0, 3.0)
    fc = V.read_geojson('{"type":"Feature","id":7,"geometry":null,"properties":null}')
    assert fc.features[0].geometry is None and fc.features[0].properties == {} and fc.features[0].id == 7
    gcol = {"type": "Feature", "properties": {"a": 1}, "geometry": {"type": "GeometryCollection", "geometries": [
        {"type": "Point", "coordinates": [1, 2]}, {"type": "LineString", "coordinates": [[0, 0], [1, 1]]}]}}
    fc = V.read_geojson(json.dumps({"type": "FeatureCollection", "features": [gcol]}))
    assert [f.geometry.type for f in fc] == ["Point", "LineString"] and all(f.properties == {"a": 1} for f in fc)
    with pytest.raises(V.VectorError):
        V.read_geojson('{"type":"Point","coordinates":[1]}')
    with pytest.raises(V.VectorError):
        V.read_geojson('{"type":"Point","coordinates":["a","b"]}')


# ---------------------------------------------------------------- CSV / XYZ
@pytest.mark.parametrize("delim", [",", ";", "\t", "|", " "])
def test_csv_delimiter_detection(tmp_path, delim):
    rows = [["lon", "lat", "name"], ["103.8", "1.3", "A"], ["103.9", "1.4", "B"]]
    p = tmp_path / "d.csv"
    p.write_text("\n".join(delim.join(r) for r in rows), encoding="utf-8")
    assert V.detect_delimiter(p.read_text().splitlines()) == delim
    fc = V.read_csv(str(p))
    assert fc.crs == V.WGS84 and fc.features[1].geometry.coordinates == (103.9, 1.4) and fc.features[1].properties["name"] == "B"


def test_csv_columns_and_ddm(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text('Name,Latitude,Longitude,Depth,Id\nA,"1 18.0 N","103 48.0 E",-35.5,007\nB,1.3,103.8,,010\n', encoding="utf-8")
    fc = V.read_csv(str(p))
    a, b = fc.features
    assert a.geometry.coordinates == pytest.approx((103.8, 1.3, -35.5)) and b.geometry.coordinates == (103.8, 1.3)
    assert a.properties["Id"] == "007" and a.properties["name"] == "A"  # leading zeros are an ID, not a number
    assert fc.crs == V.WGS84
    assert V.detect_columns(["Contact ID", "Latitude", "Longitude", "X (Easting)", "Y (Northing)"]) == {"x": 2, "y": 1, "kind": "geographic", "name": 0}
    assert V.detect_columns(["Easting", "Northing", "Depth"]) == {"x": 0, "y": 1, "kind": "projected", "z": 2}
    assert V.detect_columns(["foo", "bar"]) == {}


def test_csv_projected_headerless_and_explicit(tmp_path):
    p = tmp_path / "x.xyz"
    p.write_text("# comment\n// another\n400000.5 150000.25 -12.5\n400010.0 150020.0 -13.0\n")
    fc = V.read_csv(str(p))
    assert fc.crs == "" and fc.features[0].geometry.coordinates == (400000.5, 150000.25, -12.5)  # E N Z
    assert V.read_csv(str(p), crs="EPSG:32648").crs == "EPSG:32648"
    q = tmp_path / "ll.txt"
    q.write_text("1.3 103.8\n1.4 103.9\n")
    fc = V.read_csv(str(q), lat_first=True)
    assert fc.features[0].geometry.coordinates == (103.8, 1.3) and fc.crs == V.WGS84
    r = tmp_path / "m.csv"
    r.write_text("a,b,c\n1,2,3\n")
    assert V.read_csv(str(r), x="b", y=2).features[0].geometry.coordinates == (2.0, 3.0)
    with pytest.raises(V.VectorError):
        V.read_csv(str(r))  # no recognisable position columns
    with pytest.raises(V.VectorError):
        V.read_csv(str(r), x="nope", y="a")


def test_csv_decimal_comma_bom_and_bad_rows(tmp_path):
    p = tmp_path / "e.csv"
    p.write_bytes("﻿lat;lon;note\n1,3;103,8;café\n".encode("utf-8"))
    fc = V.read_csv(str(p))
    assert fc.features[0].geometry.coordinates == (103.8, 1.3) and fc.features[0].properties["note"] == "café"
    q = tmp_path / "bad.csv"
    q.write_text("lat,lon\n1.3,103.8\nxx,yy\n")
    with pytest.raises(V.VectorError, match="row 3"):
        V.read_csv(str(q))
    assert len(V.read_csv(str(tmp_path / "e.csv"))) == 1
    (tmp_path / "empty.csv").write_text("")
    assert len(V.read_csv(str(tmp_path / "empty.csv"))) == 0


def test_csv_lines_by_group(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("route,lon,lat\nA,1,1\nA,2,2\nB,3,3\nB,4,4\nB,5,5\n")
    fc = V.read_csv(str(p), geometry="line", group_by="route")
    assert [len(f.geometry.coordinates) for f in fc] == [2, 3] and fc.features[1].properties == {"route": "B"}
    assert len(V.read_csv(str(p), geometry="line")) == 1


def test_csv_write_round_trip_and_ddm(tmp_path):
    fc = only(sample(), "point")
    p = V.write_csv(fc, str(tmp_path / "w.csv"))
    raw = open(p, "rb").read()
    assert raw.startswith(b"\xef\xbb\xbf") and b"\r\n" in raw
    back = V.read_csv(p)
    assert back.features[0].geometry.coordinates == (103.8, 1.3) and back.features[0].properties["ok"] is True
    assert back.features[0].properties["notes"] == 'a, "b" é' and back.features[0].properties["length_m"] == 2.5
    q = V.write_csv(fc, str(tmp_path / "ddm.csv"), coords="ddm")
    head = open(q, encoding="utf-8-sig").readline()
    assert head.startswith("lon_ddm,lat_ddm")
    b2 = V.read_csv(q)
    assert b2.features[0].geometry.coordinates == pytest.approx((103.8, 1.3), abs=1e-6)
    eu = V.write_csv(fc, str(tmp_path / "eu.csv"), delimiter=";", decimal=",")
    assert V.read_csv(eu).features[0].properties["length_m"] == 2.5
    with pytest.warns(V.VectorWarning):
        V.write_csv(sample(), str(tmp_path / "all.csv"))  # lines / polygons need vertices=True
    v = V.write_csv(sample(), str(tmp_path / "v.csv"), vertices=True)
    rows = open(v, encoding="utf-8-sig").read().splitlines()
    assert rows[0].startswith("feature,part,vertex,lon,lat") and len(rows) == 1 + 1 + 3 + 5 + 5
    u = V.write_csv(V.to_utm(fc), str(tmp_path / "u.csv"))
    assert open(u, encoding="utf-8-sig").readline().startswith("easting,northing")


# ---------------------------------------------------------------- GPX
def test_gpx_schema_order_and_attributes(tmp_path):
    fc = V.FeatureCollection([V.Feature(V.point(103.8, 1.3, -12.5), {"name": "W1", "notes": "n", "description": "d", "class": "Wreck",
                                                                       "time_utc": "2026-01-02 03:04:05", "length_m": 4.5})])
    fc.add(V.linestring([(103.8, 1.3), (103.9, 1.4)]), {"name": "T1"})
    p = V.write_gpx(fc, str(tmp_path / "a.gpx"))
    root = ET.parse(p).getroot()
    assert root.tag == GPX + "gpx" and root.get("version") == "1.1" and root.get("creator")
    assert [c.tag for c in root] == [GPX + "metadata", GPX + "wpt", GPX + "trk"]  # gpx schema: metadata, wpt*, rte*, trk*
    w = root.find(GPX + "wpt")
    assert w.get("lat") == "1.3" and w.get("lon") == "103.8"
    order = ["ele", "time", "magvar", "geoidheight", "name", "cmt", "desc", "src", "link", "sym", "type", "fix", "sat", "hdop", "vdop",
             "pdop", "ageofdgpsdata", "dgpsid", "extensions"]
    tags = [c.tag.replace(GPX, "") for c in w]
    assert tags == ["ele", "time", "name", "cmt", "desc", "type", "extensions"] and tags == sorted(tags, key=order.index)
    assert w.find(GPX + "time").text == "2026-01-02T03:04:05Z" and w.find(GPX + "ele").text == "-12.5"
    assert [c.tag.replace(GPX, "") for c in root.find(GPX + "metadata")] == ["time", "bounds"]
    trk = root.find(GPX + "trk")
    assert [c.tag.replace(GPX, "") for c in trk] == ["name", "trkseg"] and len(trk.find(GPX + "trkseg")) == 2


def test_gpx_round_trip_routes_and_refusals(tmp_path):
    fc = sample()
    with pytest.warns(V.VectorWarning, match="polygon"):
        p = V.write_gpx(fc, str(tmp_path / "t.gpx"), lines_as="route")
    root = ET.parse(p).getroot()
    assert root.find(GPX + "rte") is not None and root.find(GPX + "trk") is None
    back = V.read_gpx(p)
    assert [f.properties["gpx_kind"] for f in back] == ["waypoint", "route"]
    pt = back.features[0]
    assert pt.properties["class"] == "Boulder" and pt.properties["length_m"] == 2.5 and pt.properties["ping"] == 10 and pt.properties["ok"] is True
    assert pt.properties["notes"] == 'a, "b" é'
    multi = V.FeatureCollection([V.Feature(V.Geometry("MultiLineString", [[(0, 0), (1, 1)], [(2, 2), (3, 3)]]), {"name": "m"})])
    back = V.read_gpx(V.write_gpx(multi, str(tmp_path / "m.gpx")))
    assert back.features[0].geometry.type == "MultiLineString" and len(back.features[0].geometry.coordinates) == 2
    with pytest.raises(V.VectorError):
        V.write_gpx(V.FeatureCollection([V.Feature(V.point(180.0, 0))]), str(tmp_path / "x.gpx"))  # longitude must be < 180
    with pytest.raises(V.VectorError):
        V.write_gpx(V.FeatureCollection([V.Feature(V.point(1, 2))], "EPSG:32648"), str(tmp_path / "x.gpx"))


def test_gpx_read_foreign_file_and_hostile_xml(tmp_path):
    p = tmp_path / "f.gpx"
    p.write_text('<?xml version="1.0"?><gpx version="1.0" creator="x" xmlns="http://www.topografix.com/GPX/1/0">'
                 '<wpt lat="1.5" lon="103.5"><ele>3</ele><name>A &amp; B</name><sym>Flag</sym></wpt>'
                 '<trk><trkseg><trkpt lat="1" lon="2"/><trkpt lat="3" lon="4"/></trkseg><trkseg><trkpt lat="5" lon="6"/></trkseg></trk></gpx>')
    fc = V.read_gpx(str(p))
    assert fc.features[0].properties["name"] == "A & B" and fc.features[0].geometry.coordinates == (103.5, 1.5, 3.0)
    assert fc.features[1].geometry.type == "MultiLineString"
    h = tmp_path / "h.gpx"
    h.write_text('<?xml version="1.0"?><!DOCTYPE gpx [<!ENTITY a "aaaa">]><gpx version="1.1"><wpt lat="1" lon="2"><name>&a;</name></wpt></gpx>')
    with pytest.raises(V.VectorError, match="DOCTYPE"):
        V.read_gpx(str(h))
    (tmp_path / "n.gpx").write_text("<kml/>")
    with pytest.raises(V.VectorError):
        V.read_gpx(str(tmp_path / "n.gpx"))


def test_xml_control_characters_removed(tmp_path):
    fc = V.FeatureCollection([V.Feature(V.point(1, 2), {"name": "a\x00b\x0bc"})])
    for fn, rd in ((V.write_gpx, V.read_gpx), (V.write_kml, V.read_kml)):
        p = fn(fc, str(tmp_path / "c.xml"))
        assert rd(p).features[0].properties["name"] == "abc"


# ---------------------------------------------------------------- KML
def test_kml_structure(tmp_path):
    fc = sample()
    fc.features[0].properties["time_utc"] = "2026-01-02 03:04:05"
    p = V.write_kml(fc, str(tmp_path / "a.kml"), name="Survey")
    root = ET.parse(p).getroot()
    assert root.tag == KML + "kml"
    doc = root.find(KML + "Document")
    assert doc.find(KML + "name").text == "Survey"
    pm = doc.findall(KML + "Placemark")
    order = ["name", "visibility", "open", "address", "phoneNumber", "description", "TimeStamp", "TimeSpan", "styleUrl", "Region",
             "ExtendedData", "Point", "LineString", "Polygon", "MultiGeometry"]
    for m in pm:
        tags = [c.tag.replace(KML, "") for c in m]
        assert tags == sorted(tags, key=order.index)  # KML 2.2 schema: name, description, time, ExtendedData, then the geometry
    assert [c.tag.replace(KML, "") for c in pm[0]] == ["name", "description", "TimeStamp", "ExtendedData", "Point"]
    assert pm[0].find(KML + "Point/" + KML + "coordinates").text == "103.8,1.3"  # lon, lat
    poly = pm[2].find(KML + "Polygon")
    assert [c.tag.replace(KML, "") for c in poly] == ["outerBoundaryIs", "innerBoundaryIs"]

    def ring(el):
        txt = el.find(KML + "LinearRing/" + KML + "coordinates").text
        return [tuple(float(v) for v in t.split(",")) for t in txt.split()]

    outer, hole = ring(poly.find(KML + "outerBoundaryIs")), ring(poly.find(KML + "innerBoundaryIs"))
    assert V.ring_area(outer) > 0 and V.ring_area(hole) < 0 and outer[0] == outer[-1]
    data = {d.get("name"): d.find(KML + "value").text for d in pm[0].iter(KML + "Data")}
    assert data["class"] == "Boulder" and data["length_m"] == "2.5"


def test_kml_round_trip_kmz_and_multi(tmp_path):
    fc = sample()
    fc.add(V.Geometry("MultiPolygon", [[[(0, 0), (1, 0), (1, 1), (0, 0)]], [[(5, 5), (6, 5), (6, 6), (5, 5)]]]), {"name": "mp"})
    for ext in (".kml", ".kmz"):
        p = V.write_kml(fc, str(tmp_path / ("m" + ext)))
        back = V.read_kml(p)
        assert [f.geometry.type for f in back] == ["Point", "LineString", "Polygon", "MultiPolygon"]
        assert back.features[0].properties["ping"] == 10 and back.features[0].properties["ok"] is True
        assert "description" not in back.features[0].properties  # the Placemark description came from 'notes'
        assert len(back.features[2].geometry.coordinates) == 2 and len(back.features[3].geometry.coordinates) == 2
    with zipfile.ZipFile(tmp_path / "m.kmz") as z:
        assert z.namelist() == ["doc.kml"]


def test_kml_read_foreign(tmp_path):
    p = tmp_path / "g.kml"
    p.write_text('<?xml version="1.0"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><Folder><Folder><Placemark><name>x</name>'
                 '<ExtendedData><SchemaData schemaUrl="#s"><SimpleData name="depth">12.5</SimpleData></SchemaData></ExtendedData>'
                 '<MultiGeometry><Point><coordinates>1,2,3</coordinates></Point><Point><coordinates>4,5</coordinates></Point>'
                 '<LineString><coordinates>0,0 1,1</coordinates></LineString></MultiGeometry></Placemark></Folder></Folder>'
                 '<Placemark><name>none</name></Placemark></Document></kml>')
    fc = V.read_kml(str(p))
    assert [f.geometry.type if f.geometry else None for f in fc] == ["MultiPoint", "LineString", None]
    assert fc.features[0].properties == {"name": "x", "depth": 12.5}
    (tmp_path / "b.kml").write_text('<kml><Placemark><Point><coordinates>a,b</coordinates></Point></Placemark></kml>')
    with pytest.raises(V.VectorError):
        V.read_kml(str(tmp_path / "b.kml"))
    (tmp_path / "e.kml").write_text('<!DOCTYPE kml [<!ENTITY x "y">]><kml/>')
    with pytest.raises(V.VectorError, match="DOCTYPE"):
        V.read_kml(str(tmp_path / "e.kml"))
    with zipfile.ZipFile(tmp_path / "e.kmz", "w") as z:
        z.writestr("readme.txt", "x")
    with pytest.raises(V.VectorError):
        V.read_kml(str(tmp_path / "e.kmz"))


# ---------------------------------------------------------------- Shapefile (byte layout from the ESRI white paper)
def parse_header(b):
    code, *_unused, flen = struct.unpack(">7i", b[:28])
    ver, st = struct.unpack("<2i", b[28:36])
    bbox = struct.unpack("<8d", b[36:100])
    return code, flen, ver, st, bbox


def test_shapefile_point_bytes(tmp_path):
    fc = only(sample(), "point")
    fc.add(V.point(104.5, 0.5), {"name": "second"})
    paths = V.write_shapefile(fc, str(tmp_path / "pts.shp"))
    assert [os.path.splitext(p)[1] for p in paths] == [".shp", ".shx", ".dbf", ".cpg", ".prj"]
    shp = open(paths[0], "rb").read()
    shx = open(paths[1], "rb").read()
    code, flen, ver, st, bbox = parse_header(shp)
    assert code == 9994 and ver == 1000 and st == 1
    assert flen * 2 == len(shp) == 100 + 2 * (8 + 20)  # length in 16-bit words, header included
    assert bbox[:4] == (103.8, 0.5, 104.5, 1.3) and bbox[4:] == (0.0,) * 4  # Xmin Ymin Xmax Ymax, then Z and M unused
    c2, flen2, _v, st2, bbox2 = parse_header(shx)
    assert c2 == 9994 and flen2 == 50 + 4 * 2 and len(shx) == flen2 * 2 and st2 == 1 and bbox2 == bbox
    rec = struct.unpack(">2i", shp[100:108])
    assert rec == (1, 10)  # record number from 1; content length 20 bytes = 10 words
    assert struct.unpack("<i2d", shp[108:128]) == (1, 103.8, 1.3)
    assert struct.unpack(">2i", shx[100:108]) == (50, 10) and struct.unpack(">2i", shx[108:116]) == (50 + 14, 10)  # offsets in words
    assert open(paths[3], "rb").read() == b"UTF-8" and open(paths[4]).read().startswith('GEOGCS["GCS_WGS_1984"')
    back = V.read_shapefile(paths[0])
    assert back.crs == "EPSG:4326" and [f.geometry.coordinates for f in back] == [(103.8, 1.3), (104.5, 0.5)]
    assert back.features[1].properties["name"] == "second" and back.features[0].properties["ok"] is True


def test_shapefile_polygon_bytes_and_orientation(tmp_path):
    fc = only(sample(), "polygon")
    p = V.write_shapefile(fc, str(tmp_path / "poly"))[0]
    b = open(p, "rb").read()
    code, flen, ver, st, bbox = parse_header(b)
    assert st == 5 and bbox[:4] == (103.0, 1.0, 104.0, 2.0)
    rn, clen = struct.unpack(">2i", b[100:108])
    assert 8 + clen * 2 + 100 == len(b) == flen * 2
    c = b[108:]
    t, xmin, ymin, xmax, ymax, nparts, npts = struct.unpack("<i4d2i", c[:44])
    assert t == 5 and (xmin, ymin, xmax, ymax) == (103.0, 1.0, 104.0, 2.0) and nparts == 2 and npts == 10
    parts = struct.unpack("<2i", c[44:52])
    assert parts == (0, 5)
    pts = [struct.unpack("<2d", c[52 + 16 * i:68 + 16 * i]) for i in range(npts)]
    outer, hole = pts[:5], pts[5:]
    assert outer[0] == outer[-1] and hole[0] == hole[-1]
    assert V.ring_area(outer) < 0  # outer ring clockwise
    assert V.ring_area(hole) > 0  # hole counter-clockwise
    assert len(c) == 44 + 8 + 16 * npts
    back = V.read_shapefile(p)
    g = back.features[0].geometry
    assert g.type == "Polygon" and len(g.coordinates) == 2 and V.ring_area(g.coordinates[0]) < 0 and V.ring_area(g.coordinates[1]) > 0


def test_shapefile_multi_polygon_regrouping_and_lines(tmp_path):
    outer1 = [(0, 0), (0, 10), (10, 10), (10, 0), (0, 0)]  # clockwise
    hole1 = [(2, 2), (4, 2), (4, 4), (2, 4), (2, 2)]
    outer2 = [(20, 0), (20, 5), (25, 5), (25, 0), (20, 0)]
    mp = V.Geometry("MultiPolygon", [[outer1, hole1], [outer2]])
    ln = V.Geometry("MultiLineString", [[(0, 0), (1, 1)], [(5, 5), (6, 6), (7, 5)]])
    p1 = V.write_shapefile(V.FeatureCollection([V.Feature(mp, {"k": 1}), V.Feature(None, {"k": 2})], "EPSG:32648"), str(tmp_path / "mp"))[0]
    back = V.read_shapefile(p1)
    assert back.crs == "EPSG:32648" and back.features[1].geometry is None and back.features[1].properties["k"] == 2
    g = back.features[0].geometry
    assert g.type == "MultiPolygon" and sorted(len(p) for p in g.coordinates) == [1, 2]
    p2 = V.write_shapefile(V.FeatureCollection([V.Feature(ln)]), str(tmp_path / "ml"))[0]
    b = open(p2, "rb").read()
    assert parse_header(b)[3] == 3
    assert struct.unpack("<i", b[108:112])[0] == 3 and struct.unpack("<2i", b[144:152]) == (2, 5)
    assert V.read_shapefile(p2).features[0].geometry.coordinates == ln.coordinates
    with pytest.raises(V.VectorError):
        V.write_shapefile(V.FeatureCollection([V.Feature(V.Geometry("LineString", [(0, 0)]))]), str(tmp_path / "bad"))
    with pytest.raises(V.VectorError):
        V.write_shapefile(sample(), str(tmp_path / "mixed"))
    out = V.write_shapefiles_by_kind(sample(), str(tmp_path / "all"))
    assert set(out) == {"point", "line", "polygon"} and os.path.exists(str(tmp_path / "all_polygons.shp"))


def test_shapefile_empty_and_multipoint(tmp_path):
    p = V.write_shapefile(V.FeatureCollection([], "EPSG:4326"), str(tmp_path / "e"), shape="line")[0]
    b = open(p, "rb").read()
    assert len(b) == 100 and parse_header(b)[1] == 50 and parse_header(b)[3] == 3
    assert len(V.read_shapefile(p)) == 0
    mp = V.FeatureCollection([V.Feature(V.Geometry("MultiPoint", [(1, 2), (3, 4)])), V.Feature(V.point(5, 6))])
    q = V.write_shapefile(mp, str(tmp_path / "mpt"))[0]
    assert parse_header(open(q, "rb").read())[3] == 8
    back = V.read_shapefile(q)
    assert [f.geometry.type for f in back] == ["MultiPoint", "MultiPoint"] and back.features[0].geometry.coordinates == [(1.0, 2.0), (3.0, 4.0)]


def test_shapefile_reader_checks_lengths(tmp_path):
    p = V.write_shapefile(only(sample(), "line"), str(tmp_path / "l"))[0]
    good = open(p, "rb").read()
    open(p, "wb").write(b"\x00" * 50)
    with pytest.raises(V.VectorError):
        V.read_shapefile(p)
    bad = bytearray(good)
    bad[0:4] = struct.pack(">i", 1234)
    open(p, "wb").write(bytes(bad))
    with pytest.raises(V.VectorError, match="not a shapefile"):
        V.read_shapefile(p)
    bad = bytearray(good)
    struct.pack_into("<i", bad, 144, 10 ** 9)  # NumPoints far beyond the record
    open(p, "wb").write(bytes(bad))
    with pytest.raises(V.VectorError):
        V.read_shapefile(p)
    bad = bytearray(good)
    struct.pack_into(">i", bad, 104, 10 ** 6)  # record content length beyond the file
    open(p, "wb").write(bytes(bad))
    with pytest.raises(V.VectorError):
        V.read_shapefile(p)


def test_shapefile_without_prj_guesses_degrees(tmp_path):
    p = V.write_shapefile(only(sample(), "point"), str(tmp_path / "n"))[0]
    os.remove(str(tmp_path / "n.prj"))
    with pytest.warns(V.VectorWarning, match="degrees"):
        assert V.read_shapefile(p).crs == "EPSG:4326"
    assert V.read_shapefile(p, crs="EPSG:4742").crs == "EPSG:4742"
    with pytest.warns(V.VectorWarning, match="prj"):
        V.write_shapefile(V.FeatureCollection([V.Feature(V.point(1, 2))], "EPSG:3375"), str(tmp_path / "m"))
    assert not os.path.exists(str(tmp_path / "m.prj"))


# ---------------------------------------------------------------- dBase
def test_dbf_header_and_field_limits(tmp_path):
    keys = ["name", "a_very_long_property_name", "a_very_long_property_other", "n", "x", "t", "d", "b"]
    import datetime
    rows = [{"name": "café", "a_very_long_property_name": 1, "a_very_long_property_other": 2.5, "n": 12345, "x": 1.0 / 3, "t": "T" * 300,
             "d": datetime.date(2026, 1, 2), "b": True}, {"name": None, "n": -7, "x": float("nan")}]
    with pytest.warns(V.VectorWarning):
        names = V.dbf_field_names(keys)
    assert all(len(n) <= 10 for n in names.values()) and len({n.upper() for n in names.values()}) == len(keys)
    assert names["a_very_long_property_name"] == "a_very_lon" and names["a_very_long_property_other"] == "a_very_l_1"
    b = V.build_dbf(rows, keys, names, today=datetime.date(2026, 11, 29))
    ver, yy, mm, dd, nrec, hlen, rlen = struct.unpack("<4BIHH", b[:12])
    assert (ver, yy, mm, dd, nrec) == (3, 126, 11, 29, 2)
    assert hlen == 32 + 32 * len(keys) + 1 and b[hlen - 1] == 0x0D  # terminator after the field descriptors
    descr = [b[32 + 32 * i:64 + 32 * i] for i in range(len(keys))]
    got = [(d[:11].split(b"\0")[0].decode(), chr(d[11]), d[16], d[17]) for d in descr]
    types = {g[0]: g for g in got}
    assert types["name"][1] == "C" and types["n"][1:] == ("N", 5, 0)  # 12345 and -7: the widest text is 5
    assert types["t"][1:] == ("C", 254, 0) and types["d"][1:] == ("D", 8, 0) and types["b"][1:] == ("L", 1, 0)
    assert types["x"][1] == "N" and types["x"][2] <= V.DBF_MAX_NUM and types["x"][3] > 0
    assert rlen == 1 + sum(g[2] for g in got) and len(b) == hlen + nrec * rlen + 1 and b[-1] == 0x1A
    assert b[hlen] == 0x20  # record not deleted
    open(tmp_path / "t.dbf", "wb").write(b)
    fields, recs = V.read_dbf(str(tmp_path / "t.dbf"))
    assert recs[0]["name"] == "café" and recs[0]["d"] == "2026-01-02" and recs[0]["b"] is True and len(recs[0]["t"]) == 254
    assert recs[1]["name"] == "" and recs[1]["n"] == -7 and recs[1]["x"] is None and recs[1]["b"] is None


def test_dbf_text_cut_on_character_boundary_and_names(tmp_path):
    assert V._cut_bytes("é" * 5, 5) == "éé".encode()  # never half a UTF-8 character
    with pytest.warns(V.VectorWarning):
        assert V.dbf_field_names(["1abc", "a b"]) == {"1abc": "F1abc", "a b": "a_b"}  # must start with a letter, no blanks
    n = V.dbf_field_names(["same_name_1", "same_name_2", "SAME_NAME_1"])
    assert len({v.upper() for v in n.values()}) == 3
    assert V.dbf_field_names(["velocity_m_s"], {"velocity_m_s": "VEL"}) == {"velocity_m_s": "VEL"}
    with pytest.raises(V.VectorError):
        V.dbf_field_names(["a"], {"a": "toolongfieldname"})
    with pytest.raises(V.VectorError):
        V.build_dbf([{}], [f"k{i}" for i in range(256)], {f"k{i}": f"k{i}" for i in range(256)})


def test_dbf_numeric_widths_and_deleted_records(tmp_path):
    rows = [{"a": 1}, {"a": 123456}, {"f": 12345678.123456789}, {"f": 0.1 + 0.2}]
    b = bytearray(V.build_dbf(rows, ["a", "f"], {"a": "a", "f": "f"}))
    hlen, rlen = struct.unpack("<HH", b[8:12])
    assert chr(b[32 + 11]) == "N" and b[32 + 16] == 6
    assert b[32 + 32 + 16] <= 19
    b[hlen + 1 * rlen] = ord("*")  # delete record 2
    open(tmp_path / "d.dbf", "wb").write(bytes(b))
    _f, recs = V.read_dbf(str(tmp_path / "d.dbf"))
    assert recs[1] is None and recs[0]["a"] == 1 and recs[2]["f"] == pytest.approx(12345678.123456789, rel=1e-12)
    open(tmp_path / "s.dbf", "wb").write(bytes(b[:hlen + rlen + 3]))  # truncated: fewer records than the header claims
    with pytest.warns(V.VectorWarning):
        assert len(V.read_dbf(str(tmp_path / "s.dbf"))[1]) == 1
    open(tmp_path / "x.dbf", "wb").write(b"\x03" * 10)
    with pytest.raises(V.VectorError):
        V.read_dbf(str(tmp_path / "x.dbf"))


def test_dbf_encodings(tmp_path):
    b = bytearray(V.build_dbf([{"t": "abc"}], ["t"], {"t": "t"}))
    hlen = struct.unpack("<H", b[8:10])[0]
    b[hlen + 1:hlen + 4] = "éaè".encode("cp1252")
    open(tmp_path / "c.dbf", "wb").write(bytes(b))
    assert V.read_dbf(str(tmp_path / "c.dbf"))[1][0]["t"] == "éaè"  # not UTF-8: falls back to cp1252
    open(tmp_path / "c.cpg", "w").write("ISO-8859-1\n")
    assert V.read_dbf(str(tmp_path / "c.dbf"))[1][0]["t"] == "éaè"
    b[29] = 0x57
    open(tmp_path / "w.dbf", "wb").write(bytes(b))
    assert V.read_dbf(str(tmp_path / "w.dbf"))[1][0]["t"] == "éaè"


def test_toolkit_shapefile_is_readable_and_ours_is_readable_by_toolkit(tmp_path):
    book = CT.ContactBook()
    line = tmp_path / "L1.jsf"
    line.write_bytes(b"x")
    book.new_contact(str(line), ping=5, time=1792286755.0, ground_m=-12.5, E=400000.0, N=150000.0, zone=48, north=True, lat=1.3, lon=103.8,
                     cls="Wreck", length_m=10.0, notes="n")
    cs = book.all()
    CT.to_shapefile(cs, str(tmp_path / "old"))
    old = V.read_shapefile(str(tmp_path / "old.shp"))
    assert old.crs == "EPSG:4326" and old.features[0].geometry.coordinates == (103.8, 1.3)
    assert old.features[0].properties["CLASS"] == "Wreck" and old.features[0].properties["GRND_M"] == -12.5
    back, notes = V.collection_to_contacts(old)
    assert back[0].cls == "Wreck" and back[0].ground_m == -12.5 and back[0].number == 1 and back[0].line == "L1.jsf"
    V.write_shapefile(V.contacts_to_collection(cs), str(tmp_path / "new"), field_names=V.CONTACT_DBF_NAMES)
    assert CT.read_shapefile_points(str(tmp_path / "new")) == [(103.8, 1.3)]


# ---------------------------------------------------------------- DXF R12
def test_dxf_structure(tmp_path):
    fc = V.FeatureCollection([], "EPSG:32648")
    fc.add(V.point(400000.0, 150000.0, -3.0), {"name": "C001 café", "layer": "Targets"})
    fc.add(V.linestring([(0, 0), (10, 0), (10, 10)]), {"layer": "Route"})
    fc.add(V.polygon([(0, 0), (10, 0), (10, 10), (0, 10)]), {})
    p = V.write_dxf(fc, str(tmp_path / "a.dxf"))
    raw = open(p, "rb").read()
    assert b"\r\n" in raw and raw.endswith(b"  0\r\nEOF\r\n") and all(b < 128 for b in raw)
    lines = raw.decode("ascii").split("\r\n")[:-1]
    pairs = [(int(lines[i]), lines[i + 1]) for i in range(0, len(lines), 2)]
    assert lines[0] == "  0" and pairs[:2] == [(0, "SECTION"), (2, "HEADER")] and (1, "AC1009") in pairs  # R12
    secs = [pairs[i + 1][1] for i, pr in enumerate(pairs) if pr == (0, "SECTION")]
    assert secs == ["HEADER", "TABLES", "ENTITIES"] and pairs.count((0, "ENDSEC")) == 3
    layers = [pairs[i + 1][1] for i, pr in enumerate(pairs) if pr == (0, "LAYER")]
    assert layers == ["0", "Targets", "Route", "AREAS"]
    assert (0, "LTYPE") in pairs and (2, "CONTINUOUS") in pairs
    assert pairs.count((0, "POLYLINE")) == pairs.count((0, "SEQEND")) == 2 and pairs.count((0, "VERTEX")) == 3 + 4
    i = pairs.index((0, "POLYLINE", ))
    assert (66, "1") in pairs[i:i + 8]
    poly_flags = [pairs[j + 1:j + 12] for j, pr in enumerate(pairs) if pr == (0, "POLYLINE")]
    assert (70, "0") in poly_flags[0] and (70, "1") in poly_flags[1]  # the polygon is a closed polyline (no repeated last vertex)
    assert (1, "C001 caf\\U+00E9") in pairs and (0, "TEXT") in pairs
    back = V.read_dxf(p, crs="EPSG:32648")
    kinds = [(f.geometry.type, f.properties["layer"]) for f in back]
    assert ("Point", "Targets") in kinds and ("LineString", "Route") in kinds and ("Polygon", "AREAS") in kinds
    poly = next(f for f in back if f.geometry.type == "Polygon").geometry
    assert poly.coordinates[0][0] == poly.coordinates[0][-1] and len(poly.coordinates[0]) == 5
    txt = next(f for f in back if f.properties["dxf_type"] == "TEXT")
    assert txt.properties["text"] == "C001 café" and back.crs == "EPSG:32648"
    assert next(f for f in back if f.properties["dxf_type"] == "POINT").geometry.coordinates == (400000.0, 150000.0, -3.0)


def test_dxf_edge_cases(tmp_path):
    fc = V.FeatureCollection([V.Feature(V.point(1, 2), {"name": "x" * 5, "layer": "bad<name>:" + "L" * 40})], "EPSG:32648")
    with pytest.warns(V.VectorWarning, match="31"):
        p = V.write_dxf(fc, str(tmp_path / "l.dxf"), label_fields=())
    assert "TEXT" not in open(p).read()
    assert all(len(f.properties["layer"]) <= 31 and "<" not in f.properties["layer"] for f in V.read_dxf(p))
    with pytest.warns(V.VectorWarning, match="no CRS"):
        V.write_dxf(sample(), str(tmp_path / "g.dxf"))
    (tmp_path / "b.dxf").write_bytes(b"AutoCAD Binary DXF\r\n\x1a\x00" + b"\x00" * 20)
    with pytest.raises(V.VectorError, match="binary"):
        V.read_dxf(str(tmp_path / "b.dxf"))
    (tmp_path / "t.dxf").write_text("hello\nworld\n")
    with pytest.raises(V.VectorError):
        V.read_dxf(str(tmp_path / "t.dxf"))
    (tmp_path / "o.dxf").write_text("  0\nSECTION\n  2\nENTITIES\n  0\nLINE\n  8\nA\n 10\n0\n 20\n0\n 11\n3\n 21\n4\n  0\nARC\n  8\nA\n  0\n"
                                    "LWPOLYLINE\n  8\nA\n 70\n1\n 10\n0\n 20\n0\n 10\n1\n 20\n0\n 10\n1\n 20\n1\n  0\nENDSEC\n  0\nEOF\n")
    with pytest.warns(V.VectorWarning, match="1 DXF"):
        got = V.read_dxf(str(tmp_path / "o.dxf"))
    assert [f.geometry.type for f in got] == ["LineString", "Polygon"]


# ---------------------------------------------------------------- GeoPackage (GeoPackage 1.4 requirements)
def test_geopackage_structure(tmp_path):
    p = V.write_geopackage(sample(), str(tmp_path / "a.gpkg"))
    con = sqlite3.connect(p)
    assert con.execute("PRAGMA application_id").fetchone()[0] == 0x47504B47 and con.execute("PRAGMA user_version").fetchone()[0] == 10400
    assert con.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    srs = {r[0]: r for r in con.execute("SELECT srs_id, organization, organization_coordsys_id, definition FROM gpkg_spatial_ref_sys")}
    assert set(srs) >= {-1, 0, 4326} and srs[-1][1] == "NONE" and srs[0][1] == "NONE" and srs[4326][1].upper() == "EPSG" and srs[4326][2] == 4326
    cols = [r[1] for r in con.execute("PRAGMA table_info(gpkg_contents)")]
    assert cols == ["table_name", "data_type", "identifier", "description", "last_change", "min_x", "min_y", "max_x", "max_y", "srs_id"]
    row = con.execute("SELECT table_name, data_type, min_x, min_y, max_x, max_y, srs_id, last_change FROM gpkg_contents").fetchone()
    assert row[:7] == ("features", "features", 103.0, 1.0, 104.5 - 0.5, 2.0, 4326) and row[7].endswith("Z") and "T" in row[7]
    assert con.execute("SELECT * FROM gpkg_geometry_columns").fetchall() == [("features", "geom", "GEOMETRY", 4326, 0, 0)]
    info = {r[1]: r for r in con.execute("PRAGMA table_info(features)")}
    assert info["fid"][5] == 1 and info["fid"][2] == "INTEGER" and info["geom"][2] == "GEOMETRY" and info["ok"][2] == "BOOLEAN" and info["ping"][2] == "INTEGER"
    blob = con.execute("SELECT geom FROM features WHERE fid=1").fetchone()[0]
    assert blob[:2] == b"GP" and blob[2] == 0 and blob[3] == 0b00000011  # version 1 (0), little endian, XY envelope
    srs_id = struct.unpack("<i", blob[4:8])[0]
    env = struct.unpack("<4d", blob[8:40])
    assert srs_id == 4326 and env == (103.8, 103.8, 1.3, 1.3)  # minx, maxx, miny, maxy
    assert blob[40] == 1 and struct.unpack("<I", blob[41:45])[0] == 1 and struct.unpack("<2d", blob[45:61]) == (103.8, 1.3)  # WKB point (x, y)
    pblob = con.execute("SELECT geom FROM features WHERE fid=3").fetchone()[0]
    assert struct.unpack("<4d", pblob[8:40]) == (103.0, 104.0, 1.0, 2.0) and struct.unpack("<I", pblob[41:45])[0] == 3
    nr = struct.unpack("<I", pblob[45:49])[0]
    n0 = struct.unpack("<I", pblob[49:53])[0]
    ring0 = [struct.unpack("<2d", pblob[53 + 16 * i:69 + 16 * i]) for i in range(n0)]
    assert nr == 2 and V.ring_area(ring0) > 0 and ring0[0] == ring0[-1]
    con.close()


def test_geopackage_round_trip_layers_and_crs(tmp_path):
    fc = sample()
    p = V.write_geopackage(fc, str(tmp_path / "r.gpkg"), table="my layer")
    assert V.list_geopackage_layers(p) == ["my_layer"]
    back = V.read_geopackage(p)
    assert back.crs == "EPSG:4326" and [f.geometry.type for f in back] == ["Point", "LineString", "Polygon"]
    assert back.features[0].properties["ok"] is True and back.features[0].properties["notes"] == 'a, "b" é' and back.features[0].id == 1
    assert back.features[2].geometry.coordinates[0][0] == (103.0, 1.0) or V.ring_area(back.features[2].geometry.coordinates[0]) > 0
    z = V.FeatureCollection([V.Feature(V.point(400000.0, 150000.0, -5.5), {"a-b \"q\"": 1, "fid": 9})], "EPSG:32648")
    two = V.write_geopackage({"pts": z, "plain": only(fc, "line")}, str(tmp_path / "two.gpkg"))
    con = sqlite3.connect(two)
    assert con.execute("SELECT z FROM gpkg_geometry_columns WHERE table_name='pts'").fetchone()[0] == 1
    assert con.execute("SELECT srs_id FROM gpkg_contents WHERE table_name='pts'").fetchone()[0] == 32648
    assert "UTM zone 48N" in con.execute("SELECT definition FROM gpkg_spatial_ref_sys WHERE srs_id=32648").fetchone()[0]
    assert con.execute("SELECT geometry_type_name FROM gpkg_geometry_columns WHERE table_name='plain'").fetchone()[0] == "LINESTRING"
    blob = con.execute("SELECT geom FROM pts").fetchone()[0]
    con.close()
    assert struct.unpack("<I", blob[41:45])[0] == 1001  # ISO WKB PointZ
    g = V.read_geopackage(two, table="pts")
    assert g.crs == "EPSG:32648" and g.features[0].geometry.coordinates == (400000.0, 150000.0, -5.5)
    assert g.features[0].properties == {'a-b "q"': 1, "_fid": 9}
    with pytest.raises(V.VectorError):
        V.read_geopackage(two, table="nope")
    with pytest.warns(V.VectorWarning):
        V.write_geopackage(V.FeatureCollection([V.Feature(V.point(1, 2))], "EPSG:3375"), str(tmp_path / "u.gpkg"))
    text = V.write_geopackage(V.FeatureCollection([V.Feature(V.point(1, 2))], 'PROJCS["custom"]'), str(tmp_path / "c.gpkg"))
    assert V.read_geopackage(text).crs == 'PROJCS["custom"]'
    unk = V.write_geopackage(V.FeatureCollection([V.Feature(V.point(1, 2)), V.Feature(None, {"x": 1})], ""), str(tmp_path / "k.gpkg"))
    r = V.read_geopackage(unk)
    assert r.crs == "" and r.features[1].geometry is None


def test_geopackage_wkb_variants_and_errors(tmp_path):
    for g in (V.Geometry("MultiPoint", [(1, 2), (3, 4)]), V.Geometry("MultiLineString", [[(0, 0), (1, 1)], [(2, 2), (3, 3)]]),
              V.Geometry("MultiPolygon", [[[(0, 0), (1, 0), (1, 1), (0, 0)]]])):
        assert V.parse_gpkg_blob(V.gpkg_blob(g, 4326)).type == g.type
    be = b"GP" + struct.pack(">BBi", 0, 0, 4326) + struct.pack(">BIdd", 0, 1, 5.0, 6.0)  # big endian, no envelope
    assert V.parse_gpkg_blob(be).coordinates == (5.0, 6.0)
    empty = b"GP" + struct.pack("<BBi", 0, 0b00010001, 4326) + struct.pack("<BIdd", 1, 1, float("nan"), float("nan"))
    assert V.parse_gpkg_blob(empty) is None
    with pytest.raises(V.VectorError):
        V.parse_gpkg_blob(b"XX" + b"\x00" * 20)
    with pytest.raises(V.VectorError):
        V.parse_gpkg_blob(b"GP" + struct.pack("<BBi", 0, 1, 4326) + struct.pack("<BII", 1, 2, 10 ** 9))  # point count beyond the data? no envelope
    plain = tmp_path / "plain.db"
    sqlite3.connect(str(plain)).close()
    with pytest.raises(V.VectorError):
        V.read_geopackage(str(plain))
    with pytest.raises(V.VectorError):
        V.write_geopackage(V.FeatureCollection([V.Feature(V.point(float("nan"), 1))]), str(tmp_path / "nan.gpkg"))


# ---------------------------------------------------------------- contacts adapters
@pytest.fixture
def book(tmp_path):
    line = tmp_path / "Line_A.jsf"
    line.write_bytes(b"x")
    b = CT.ContactBook()
    e, n, _z, _h = latlon_to_utm(1.3, 103.8, 48, True)
    e2, n2, _z, _h = latlon_to_utm(1.302, 103.801, 48, True)
    b.new_contact(str(line), ping=100, time=1792286755.5, ground_m=-35.0, E=float(e), N=float(n), zone=48, north=True, lat=1.3, lon=103.8,
                  altitude_m=12.0, stream="sub20", cls="Boulder", length_m=2.5, width_m=1.5, height_m=0.8, shadow_m=1.1, kp=1.2345, heading=87.5,
                  notes="bright, with shadow; \"x\"", tags="t1", area="A1", block="B2", scour_m=0.3, cls2="Rock")
    b.new_contact(str(line), ping=250, time=1792286800.0, ground_m=22.0, E=float(e2), N=float(n2), zone=48, north=True, lat=1.302, lon=103.801,
                  cls="Wreck", label="Target-7")
    return b


def same_contacts(a, b, skip=()):
    for k in ("number", "line", "ping", "time", "ground_m", "cls", "cls2", "length_m", "width_m", "height_m", "shadow_m", "scour_m", "kp",
              "heading", "altitude_m", "notes", "tags", "area", "block", "label", "zone", "north", "stream"):
        if k in skip:
            continue
        assert getattr(a, k) == pytest.approx(getattr(b, k)) if isinstance(getattr(a, k), float) else getattr(a, k) == getattr(b, k), k
    assert (a.lat, a.lon) == pytest.approx((b.lat, b.lon), abs=1e-7) and (a.E, a.N) == pytest.approx((b.E, b.N), abs=1e-2)


def test_contacts_to_features(book):
    cs = book.all()
    fc = V.contacts_to_collection(cs)
    assert fc.crs == "EPSG:4326" and fc.features[0].geometry.coordinates == (103.8, 1.3) and fc.features[0].id == 1
    p = fc.features[0].properties
    assert p["name"] == "C001" and p["class"] == "Boulder" and p["channel"] == "port" and p["ground_range_m"] == -35.0 and p["length_m"] == 2.5
    assert p["time_utc"] == CT._utc(cs[0].time) and p["utm_zone"] == "48N" and p["easting"] == cs[0].E and p["picture"] is None
    assert set(p) == set(V.CONTACT_KEYS)
    assert fc.features[1].properties["name"] == "Target-7" and fc.features[1].properties["length_m"] is None
    cs[0].width_m = 1.5678
    assert V.contacts_to_collection(cs, decimals=1).features[0].properties["width_m"] == 1.6
    u = V.contacts_to_collection(cs, crs="utm")
    assert u.crs == "EPSG:32648" and u.features[0].geometry.coordinates == (cs[0].E, cs[0].N)
    assert V.validate(fc) == [] and V.validate(u) == []
    cs[1].zone = 49
    with pytest.raises(V.VectorError):
        V.contacts_to_collection(cs, crs="utm")


@pytest.mark.parametrize("ext", [".geojson", ".gpkg", ".kml", ".kmz", ".csv", ".shp"])
def test_contacts_round_trip_through_formats(book, tmp_path, ext):
    cs = book.all()
    fc = V.contacts_to_collection(cs)
    kw = {"field_names": V.CONTACT_DBF_NAMES} if ext == ".shp" else {}
    path = str(tmp_path / ("c" + ext))
    V.write_vector(fc, path, **kw)
    back, notes = V.collection_to_contacts(V.read_vector(path), line="")
    assert notes == [] and len(back) == 2
    # the epoch time is kept exactly (also by dBase / CSV text as a 3 decimal number), the others as numbers
    same_contacts(cs[0], back[0], skip=("time",) if ext in (".shp",) else ())
    same_contacts(cs[1], back[1], skip=("time",) if ext in (".shp",) else ())
    assert back[0].time == pytest.approx(cs[0].time, abs=1.0) and back[1].label == "Target-7" and back[0].label == ""


def test_contacts_in_utm_and_toolkit_exports_are_read(book, tmp_path):
    cs = book.all()
    p = str(tmp_path / "u.geojson")
    V.write_geojson(V.contacts_to_collection(cs, crs="utm"), p, legacy_crs=True)
    back, _ = V.collection_to_contacts(V.read_geojson(p))
    assert (back[0].lat, back[0].lon) == pytest.approx((1.3, 103.8), abs=1e-6) and back[0].E == pytest.approx(cs[0].E, abs=1e-3)
    # what contacts.py already writes: titles as column names
    CT.to_csv(cs, str(tmp_path / "old.csv"))
    old = V.read_csv(str(tmp_path / "old.csv"))
    assert old.crs == V.WGS84 and old.features[0].geometry.coordinates == (103.8, 1.3)
    c_old, notes = V.collection_to_contacts(old)
    assert c_old[0].cls == "Boulder" and c_old[0].ground_m == -35.0 and c_old[1].label == "Target-7" and c_old[0].zone == 48 and c_old[0].ping == 100
    assert c_old[0].time == pytest.approx(cs[0].time, abs=1.0) and c_old[0].line == "Line_A.jsf"
    CT.to_geojson(cs, str(tmp_path / "old.geojson"))
    c_gj, _ = V.collection_to_contacts(V.read_geojson(str(tmp_path / "old.geojson")))
    assert c_gj[0].cls == "Boulder" and c_gj[0].length_m == 2.5 and c_gj[1].label == "Target-7"
    CT.to_kml(cs, str(tmp_path / "old.kml"))
    assert V.read_kml(str(tmp_path / "old.kml")).features[1].properties["name"] == "Target-7"


def test_collection_to_contacts_defaults_and_skips():
    fc = V.FeatureCollection([V.Feature(V.point(103.8, 1.3), {"name": "C005"}), V.Feature(V.point(103.9, 1.4), {"Contact ID": "C005", "Class 1": "Debris"}),
                              V.Feature(V.linestring([(0, 0), (1, 1)])), V.Feature(None)])
    cs, notes = V.collection_to_contacts(fc, line="X.jsf", start_number=10)
    assert [c.number for c in cs] == [5, 10] and cs[1].cls == "Debris" and cs[0].cls == "Other" and cs[0].line == "X.jsf"
    assert cs[0].zone == 48 and cs[0].north and 100000 < cs[0].E < 900000
    assert any("2 feature" in n for n in notes) and any("no time" in n for n in notes)
    with pytest.raises(V.VectorError):
        V.collection_to_contacts(V.FeatureCollection([V.Feature(V.point(1, 2))], "EPSG:3375"))


def test_track_feature_and_dispatch(tmp_path):
    f = V.track_feature([103.0, float("nan"), 103.2], [1.0, 1.1, 1.2], {"name": "t"})
    assert f.geometry.coordinates == [(103.0, 1.0), (103.2, 1.2)]
    with pytest.raises(V.VectorError):
        V.read_vector(str(tmp_path / "a.xyzzy"))
    with pytest.raises(V.VectorError):
        V.write_vector(V.FeatureCollection(), str(tmp_path / "a.xyzzy"))
    out = V.write_vector(only(sample(), "point"), str(tmp_path / "d.shp"))
    assert len(out) == 5 and len(V.read_vector(str(tmp_path / "d.shp"))) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for ext in (".geojson", ".kml", ".gpkg", ".csv"):
            V.write_vector(only(sample(), "point"), str(tmp_path / ("e" + ext)))


def test_numeric_looking_names_stay_text(tmp_path):
    fc = V.FeatureCollection([V.Feature(V.point(1, 2), {"name": "123", "notes": "45", "n": 45})])
    g = V.read_gpx(V.write_gpx(fc, str(tmp_path / "a.gpx"))).features[0].properties
    assert g["name"] == "123" and g["notes"] == "45" and g["n"] == 45
    k = V.read_kml(V.write_kml(fc, str(tmp_path / "a.kml"))).features[0].properties
    assert k["name"] == "123"
