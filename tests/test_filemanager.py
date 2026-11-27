"""File Manager: the settings stored with every line, the tables and the window logic (stub toolkit)."""
import csv
import io
import os
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pytest

from sidescan import filemanager as FM
from sidescan import viewer as V
from tests.test_export import _app


def _odd() -> V.Settings:
    return V.Settings(freq="low", overview_px=0.4, max_range_m=80.0, ping_eq=15, destripe=0, egn=800, gain_method="tvg+egn", egn_range_smooth_m=3.0,
                      egn_robust=True, egn_limit_db=4.0, angle_flat=0.5, angle_window=300, agc_strength=0.3, gain_max_db=40.0, agc_window_m=15.0,
                      tvg_spreading=30.0, tvg_absorption=12.5, bottom_method="fixed", bottom_fixed_m=14.0, bottom_min_range_m=5.0,
                      bottom_min_step_db=4.0, bottom_onset=0.2, bottom_smooth_pings=5, bottom_offset_m=0.5, bottom_use_header=False,
                      nav_method="window", nav_window=60.0, usbl_sigma=2.0, nav_accel=0.02, heading_constraint=False, position_source="nmea",
                      heading_source="track", heading_mode="raw", heading_offset="auto", heading_smooth=3.0, offset_fwd=1.0, offset_stbd=-2.0,
                      latency=0.4, layback=12.0, pitch="off", use_saved_bottom=False, fast_preview=False)


def test_settings_round_trip_through_the_panel_strings():
    for st in (V.Settings(), _odd()):
        d = FM.settings_to_strings(st)
        d["freq"] = {v: k for k, v in FM.FREQ_LABEL.items()}[d["freq"]]                      # the window turns the label into the code
        back = V.Settings.from_strings(d)
        # fields the panel does not carry keep their defaults
        assert FM.settings_dict(back) == FM.settings_dict(replace(st, use_nav_edits=back.use_nav_edits, nav_file=back.nav_file,
                                                                     nav_columns=back.nav_columns, nav_crs=back.nav_crs))
    assert FM.settings_to_strings(_odd())["heading_source"] == "track course" and FM.settings_to_strings(_odd())["freq"] == "Low frequency"


def test_settings_from_dict_ignores_unknown_and_missing():
    d = FM.settings_dict(_odd())
    d["from_the_future"] = 1
    st = FM.settings_from_dict(d)
    assert st.egn == 800 and st.gain_method == "tvg+egn"
    assert FM.settings_from_dict({"egn": 5}).egn == 5 and FM.settings_from_dict(None) is None and FM.settings_from_dict({}) is None


def test_changed_fields_lists_headings():
    a, b = FM.settings_dict(V.Settings()), FM.settings_dict(replace(V.Settings(), egn=500, layback=10.0, gain_method="agc"))
    assert FM.changed_fields(a, b) == ["Gain method", "EGN window (pings)", "Layback (m)"] or set(FM.changed_fields(a, b)) == {"Gain method", "EGN window (pings)", "Layback (m)"}
    assert FM.changed_fields(a, a) == [] and FM.changed_fields(None, a) == []
    assert set(FM.LABELS) == {f for f in FM.settings_dict(V.Settings())}                       # every setting has a heading


def test_a_processed_line_records_its_settings(jsf_path):
    st = V.Settings(egn=900, layback=3.0)
    ln = V.process_line(str(jsf_path), st)
    assert ln.info["settings"]["egn"] == 900 and ln.info["settings"]["layback"] == 3.0
    assert FM.settings_from_dict(ln.info["settings"]) == st


def _rec(ln, path, settings, state="done", raw=None):
    return FM.FileRecord(path, os.path.basename(path), state, "", True, raw, ln, settings)


def test_table_rows_details_and_csv(jsf_path):
    st = _odd()
    ln = V.process_line(str(jsf_path), replace(st, freq="high", overview_px=None, max_range_m=None, gain_method="egn", bottom_method="auto",
                                               bottom_fixed_m=None, destripe=0, position_source="header", nav_method="kalman", heading_source="auto",
                                               heading_mode="filtered", heading_offset=0.0, heading_smooth=0.0, pitch="auto", usbl_sigma=None))
    d = ln.info["settings"]
    rec = _rec(ln, str(jsf_path), d)
    row = FM.table_row(rec, FM.settings_dict(V.Settings()))
    assert row["state"] == "processed" and row["pings"] == "240" and row["pixel"] != "" and "egn" in row["gain"]
    assert row["nav"].startswith("ping header, kalman") and "Gain method" not in row["diff"] and row["diff"] != ""      # differs from the defaults
    assert FM.table_row(rec, d)["diff"] == ""                                                                          # same settings: nothing differs
    old = _rec(ln, str(jsf_path), None)
    assert "older version" in FM.table_row(old, d)["diff"]
    secs = dict(FM.details(rec))
    assert {"Source file", "Processed line", "Navigation", "Bottom tracking", "Gain and conditioning"} <= set(secs)
    assert ("EGN window (pings)", "800") in secs["Gain and conditioning"] and ("Method", "auto") in secs["Bottom tracking"]
    assert dict(secs["Processed line"])["Settings recorded"] == "yes"
    assert dict(FM.details(old))["Processed line"] and "no (" in dict(dict(FM.details(old))["Processed line"])["Settings recorded"]
    raw = _rec(None, "/x/raw.jsf", None, state="raw")
    assert FM.table_row(raw, d)["state"] == "raw" and FM.table_row(raw, d)["diff"] == "" and list(dict(FM.details(raw))) == ["Source file"]
    text = FM.table_csv([rec, raw, old], d)
    rows = list(csv.reader(io.StringIO(text)))
    assert len(rows) == 4 and rows[0][0] == "File" and "EGN window (pings)" in rows[0]
    assert rows[1][rows[0].index("EGN window (pings)")] == "800" and rows[2][rows[0].index("EGN window (pings)")] == ""


def test_build_records_state_and_settings():
    ln = NS(info={"settings": {"egn": 1}})
    recs = FM.build_records(["/a/x.jsf", "/a/y.jsf", "/a/z.jsf"], results={"/a/x.jsf": ln}, raws={}, state={"/a/y.jsf": "queued", "/a/x.jsf": "done"},
                            status_text={"/a/y.jsf": "queued"}, checked={"/a/z.jsf": False})
    assert [r.state for r in recs] == ["done", "queued", "raw"] and recs[0].settings == {"egn": 1} and recs[1].settings is None
    assert [r.ticked for r in recs] == [True, True, False]


# ---- the window (stub toolkit) ------------------------------------------------------------------------
def test_file_manager_window_logic(tmp_path, jsf_path):
    import test_gui

    app, p, ctx = _app(tmp_path, jsf_path)
    try:
        app.import_paths([p])
        app.v["layback"].set("5")
        app.v["egn"].set("700")
        app.process_paths([p])
        assert test_gui._wait(app, lambda: p in app.results)
        ui = app.files_ui
        ui.open()
        assert ui.win is not None
        recs = ui.records()
        assert [r.path for r in recs] == [p] and recs[0].settings["layback"] == 5.0 and recs[0].settings["egn"] == 700
        ui.refresh()
        assert any(c.kwargs.get("iid") == p for c in ui.tree.insert.call_args_list)
        ui.tree.selection.return_value = (p,)
        ui._picked()
        assert ui.det.insert.called
        # the panel is changed, then put back from the line
        app.v["layback"].set("0")
        app.v["egn"].set("1500")
        app.egn_robust.set(True)
        assert ui.use_settings() is True
        assert app.v["layback"].get() == "5.0" or float(app.v["layback"].get()) == 5.0
        assert int(app.v["egn"].get()) == 700 and app.egn_robust.get() is False
        assert app._settings().layback == 5.0
        # process again with these settings
        calls = []
        app.process_paths = lambda paths: calls.append(list(paths))
        app.v["egn"].set("100")
        ui.process_with_these()
        assert calls == [[p]] and int(app.v["egn"].get()) == 700
        ui.process_with_panel()
        assert calls[-1] == [p]
        # no recorded settings: nothing is changed, the window says why
        app.results[p].info.pop("settings")
        ui.refresh()
        app.v["egn"].set("42")
        assert ui.use_settings() is False and app.v["egn"].get() == "42" and "No settings were recorded" in ui.hint.get()
        ui.close()
        assert ui.win is None
        app.v["egn"].set("43")
        ui.refresh_soon()                                                                 # closed window: nothing happens
        app._settings(quiet=True)
    finally:
        ctx.stop()
