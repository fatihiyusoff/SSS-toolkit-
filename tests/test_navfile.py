"""External navigation file as the position source."""
import datetime as dt

import numpy as np
import pytest

from sidescan import navfile as NF
from sidescan import viewer as V


def _utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc)


# ---------------------------------------------------------------------------- field parsers
def test_times_in_the_usual_formats():
    full = NF.parse_time("2026-10-18 01:25:55.986")
    assert full == (pytest.approx(1792286755.986), False)
    assert NF.parse_time("2026-10-18T01:25:55Z") == (1792286755.0, False)
    assert NF.parse_time("18/10/2026 01:25:55") == (1792286755.0, False)
    assert NF.parse_time("01:25:55.5") == (5155.5, True)
    assert NF.parse_time("012555.50") == (5155.5, True)
    assert NF.parse_time("45123.5") == (45123.5, True)
    assert NF.parse_time("1792286755.5") == (1792286755.5, False)
    assert NF.parse_time("1792286755500") == (1792286755.5, False)
    assert NF.parse_time("25:00:00") is None and NF.parse_time("abc") is None and NF.parse_time("") is None
    assert NF.parse_time("10/18/2026 01:00:00", day_first=False) == (1792285200.0, False)


def test_angles_in_the_usual_formats():
    assert NF.parse_angle("32.95", "lat") == pytest.approx(32.95)
    assert NF.parse_angle("32 57.166 N", "lat") == pytest.approx(32 + 57.166 / 60)
    assert NF.parse_angle("120°24.379'W", "lon") == pytest.approx(-(120 + 24.379 / 60))
    assert NF.parse_angle("S 33.5", "lat") == -33.5
    assert NF.parse_angle("-120.4", "lon") == -120.4
    assert NF.parse_angle("95.0", "lat") is None and NF.parse_angle("x", "lon") is None and NF.parse_angle("", "lat") is None


# ---------------------------------------------------------------------------- files
HEADER = """# USBL beacon log
Date,Time,Latitude,Longitude,Depth
2026-10-18,01:25:50.0,32.95270,-120.40630,3000
2026-10-18,01:25:55.0,32.95280,-120.40640,3001
bad line,,,,
2026-10-18,01:26:00.0,32.95290,-120.40650,3001
"""


def test_csv_with_header_and_a_bad_line():
    lg = NF.parse_nav_text(HEADER)
    assert lg.n == 3 and lg.n_skipped == 1 and not lg.time_of_day
    assert lg.t[0] == 1792286750.0 and lg.lat[2] == pytest.approx(32.9529) and lg.lon[0] == pytest.approx(-120.4063)


def test_headerless_guess_columns_and_time_of_day():
    lg = NF.parse_nav_text("01:25:50.0 32.95270 -120.40630\n01:25:55.0 32.95280 -120.40640\n01:26:00.0 32.95290 -120.40650\n")
    assert lg.time_of_day and lg.n == 3
    assert lg.resolve(1792286755.0).t[1] == 1792286755.0
    lg2 = NF.parse_nav_text("1,01:25:50,0,32.9527,-120.4063\n2,01:25:55,0,32.9528,-120.4064\n", columns="time=2,lat=4,lon=5")
    assert lg2.n == 2 and lg2.lat[1] == pytest.approx(32.9528)
    with pytest.raises(NF.NavFileError, match="time"):
        NF.parse_nav_text("a b c\nd e f\n")
    with pytest.raises(NF.NavFileError, match="column spec"):
        NF.parse_nav_text("1 2 3\n", columns="speed=3")


def test_time_of_day_rolls_over_midnight_and_picks_the_right_day():
    lg = NF.parse_nav_text("23:59:50 1.0 2.0\n23:59:58 1.1 2.1\n00:00:05 1.2 2.2\n00:00:20 1.3 2.3\n")
    day = dt.datetime(2026, 10, 18, tzinfo=dt.timezone.utc).timestamp()
    r = lg.resolve(day + 23 * 3600 + 59 * 60 + 55)
    assert r.t[0] == day + 86400 - 10 and r.t[2] == day + 86400 + 5 and np.all(np.diff(r.t) > 0)
    r2 = lg.resolve(day + 86400 + 3.0)                     # pings began just after midnight: the log's first part is the day before
    assert r2.t[0] == day + 86400 - 10
    # a time of day in a log of another day than the pings: the nearest day
    assert abs(lg.resolve(day + 5 * 86400 + 100).t[0] - (day + 5 * 86400 + 100)) < 86400


def test_utm_columns_and_nmea_text():
    from sidescan.geo import latlon_to_utm

    E, N, zone, north = latlon_to_utm(np.array([32.95277]), np.array([-120.40632]))
    txt = f"time,easting,northing\n2026-10-18 01:25:50,{E[0]:.2f},{N[0]:.2f}\n2026-10-18 01:25:55,{E[0] + 1:.2f},{N[0]:.2f}\n"
    lg = NF.parse_nav_text(txt, crs=f"utm {zone}{'N' if north else 'S'}")
    assert lg.lat[0] == pytest.approx(32.95277, abs=1e-6) and lg.lon[0] == pytest.approx(-120.40632, abs=1e-6)
    with pytest.raises(NF.NavFileError, match="projection"):
        NF.parse_nav_text(txt, crs="mercator")
    with pytest.raises(NF.NavFileError, match="missing column"):
        NF.parse_nav_text(txt)                              # lat/lon requested but the file has easting/northing
    nm = ("$GPGGA,012550.00,3257.1664,N,12024.3794,W,1,08,0.9,0.0,M,0.0,M,,*47\n"
          "$GPGGA,012555.00,3257.1668,N,12024.3800,W,1,08,0.9,0.0,M,0.0,M,,*47\n"
          "$GPRMC,012555.00,A,3257.1668,N,12024.3800,W,1.2,59.0,181026,,,A*00\n")
    lg = NF.parse_nav_text(nm)
    assert lg.n == 1 and not lg.time_of_day and lg.t[0] == 1792286755.0       # RMC carries the date
    assert lg.lat[0] == pytest.approx(32 + 57.1668 / 60)
    only_gga = NF.parse_nav_text("\n".join(nm.splitlines()[:2]))
    assert only_gga.n == 2 and only_gga.time_of_day and only_gga.lon[0] == pytest.approx(-(120 + 24.3794 / 60))


def test_files_folders_and_errors(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text(HEADER)
    b.write_text(HEADER.replace("01:25:5", "01:26:5").replace("01:26:00", "01:27:00"))
    lg = NF.read_nav_logs([str(a), str(b)])
    assert lg.n == 6 and np.all(np.diff(lg.t) >= 0) and "a.csv" in lg.source
    assert NF.split_paths(f"{a}; {b}") == [str(a), str(b)] and NF.split_paths(str(tmp_path)) == [str(a), str(b)]
    with pytest.raises(NF.NavFileError, match="cannot read"):
        NF.read_nav_log(str(tmp_path / "none.csv"))
    (tmp_path / "e.csv").write_text("")
    with pytest.raises(NF.NavFileError, match="e.csv: the file is empty"):
        NF.read_nav_log(str(tmp_path / "e.csv"))


def test_positions_for_pings_hold_offset_and_coverage():
    lg = NF.parse_nav_text(HEADER)
    ping_t = 1792286750.0 + np.array([0.0, 2.0, 4.9, 5.0, 7.0, 10.0, 14.0])
    lat, lon, msg = NF.positions_for_pings(lg, ping_t)
    assert list(np.round(lat, 4)) == [32.9527, 32.9527, 32.9527, 32.9528, 32.9528, 32.9529, 32.9529] and "100 %" in msg
    lat2, _, _ = NF.positions_for_pings(lg, ping_t, offset_s=-5.0)   # log times shifted 5 s earlier: pings meet later fixes
    assert lat2[1] == pytest.approx(32.9528) and lat2[4] == pytest.approx(32.9529)
    with pytest.raises(NF.NavFileError, match="covers only"):
        NF.positions_for_pings(lg, ping_t + 3600.0)
    with pytest.raises(NF.NavFileError, match="no time"):
        NF.positions_for_pings(lg, np.array([np.nan]))


# ---------------------------------------------------------------------------- in the processing
def _write_log_from_pings(path, jsf_path, offset=0.0, every=3):
    from sidescan import read_pings

    seen, rows = set(), []
    for p in read_pings(str(jsf_path)):
        if p.side == "port" and p.stream not in seen or p.side == "port":
            rows.append((p.time, p.lat, p.lon))
    rows = rows[::every]
    with open(path, "w") as f:
        f.write("UTC,Lat,Lon\n")
        for t, la, lo in rows:
            f.write(f"{_utc(t - offset).strftime('%Y-%m-%d %H:%M:%S.%f')},{la:.7f},{lo:.7f}\n")
    return rows


def test_process_line_with_a_navigation_file_matches_the_header_positions(jsf_path, tmp_path):
    f = tmp_path / "nav.csv"
    rows = _write_log_from_pings(f, jsf_path, offset=2.0)               # a log whose clock is 2 s behind the sonar
    base = V.process_line(str(jsf_path), V.Settings(overview_px=0.5))
    st = V.Settings.from_strings({"overview_px": "0.5", "position_source": "navigation file", "nav_file": str(f), "nav_offset": "2"})
    assert st.position_source == "file" and st.nav_offset == 2.0
    msgs = []
    ln = V.process_line(str(jsf_path), st, progress=msgs.append)
    assert any("navigation file" in m for m in msgs) and ln.n_pings == base.n_pings
    # the positions are the same data, thinned: the two mosaics sit on top of each other (within a few metres)
    assert abs(ln.west - base.west) < 15 and abs(ln.north_edge - base.north_edge) < 15
    assert abs(ln.info["length_m"] - base.info["length_m"]) < 0.1 * base.info["length_m"]
    # a wrong clock offset is visible in the message of a log that no longer covers the pings
    far = V.Settings.from_strings({"overview_px": "0.5", "position_source": "file", "nav_file": str(f), "nav_offset": "7200"})
    with pytest.raises(ValueError, match="covers only"):
        V.process_line(str(jsf_path), far)


def test_settings_and_cli_for_the_navigation_file(jsf_path, tmp_path):
    with pytest.raises(ValueError, match="needs a file"):
        V.Settings.from_strings({"position_source": "navigation file"})
    a = V.Settings.from_strings({"position_source": "file", "nav_file": "x.csv"})
    b = V.Settings.from_strings({"position_source": "file", "nav_file": "x.csv", "nav_offset": "1"})
    from sidescan import cache as CA

    assert CA.settings_signature(a, waterfall=False) != CA.settings_signature(b, waterfall=False)
    assert CA.settings_signature(a, waterfall=True) == CA.settings_signature(b, waterfall=True)     # the picture of a waterfall does not change
    f = tmp_path / "nav.csv"
    _write_log_from_pings(f, jsf_path)
    from sidescan.cli import main

    out = tmp_path / "o"
    assert main(["mosaic", str(jsf_path), "-o", str(out), "--stream", "sub20", "--pixel", "0.5", "--max-range", "60",
                 "--position", "file", "--nav-file", str(f)]) == 0
    with pytest.raises(SystemExit):
        main(["mosaic", str(jsf_path), "-o", str(out), "--position", "file", "--nav-file", str(tmp_path / "missing.csv")])
