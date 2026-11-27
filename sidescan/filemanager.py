"""File Manager: what is known about every loaded file and how it was processed, as plain tables (no tkinter, tested without a
display). The window is :mod:`sidescan.filemanagergui`.

Each processed line carries the settings it was made with (``ln.info["settings"]``, written by :func:`viewer.process_line`), so the
manager can show them, compare them with the settings in the panel now and put them back into the panel."""
from __future__ import annotations

import csv
import datetime as _dt
import io
import os
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple

from . import streamnames as SN
from . import viewer as V

# one entry per Settings field: the heading used in the manager
LABELS: Dict[str, str] = {
    "freq": "Frequency", "overview_px": "Overview pixel (m)", "max_range_m": "Maximum range (m)", "ping_eq": "Ping equalisation (pings)",
    "destripe": "Destripe (pings)", "egn": "EGN window (pings)", "gain_method": "Gain method", "egn_range_smooth_m": "EGN range smoothing (m)",
    "egn_robust": "EGN robust", "agc_strength": "AGC strength", "pitch": "Fish pitch correction", "angle_flat": "Near-nadir flattening",
    "angle_window": "Near-nadir window (pings)", "egn_limit_db": "Local gain limit (dB)", "gain_max_db": "Maximum boost (dB)",
    "agc_window_m": "AGC window (m)", "tvg_spreading": "TVG spreading", "tvg_absorption": "TVG absorption (dB/km)",
    "bottom_method": "Bottom method", "bottom_min_range_m": "Bottom minimum range (m)", "bottom_min_step_db": "Bottom threshold (dB)",
    "bottom_onset": "Bottom onset", "bottom_smooth_pings": "Bottom smoothing (pings)", "bottom_offset_m": "Bottom offset (m)",
    "bottom_fixed_m": "Fixed altitude (m)", "bottom_use_header": "Header altitude as a check", "nav_method": "Navigation filter",
    "nav_window": "Window (s)", "usbl_sigma": "USBL sigma (m)", "nav_accel": "Stiffness", "use_nav_edits": "Manual nav edits applied",
    "heading_constraint": "Heading constraint", "position_source": "Position source", "nav_file": "Navigation file",
    "nav_offset": "Navigation file clock offset (s)", "nav_columns": "Navigation file columns", "nav_crs": "Navigation file CRS",
    "heading_source": "Heading source", "heading_mode": "Heading mode", "heading_offset": "Heading offset (deg)",
    "heading_smooth": "Heading smoothing (s)", "offset_fwd": "Transponder forward (m)", "offset_stbd": "Transponder starboard (m)",
    "latency": "Latency (s)", "layback": "Layback (m)", "use_saved_bottom": "Saved bottom track used",
    "fast_preview": "Fast quick-look",
}

HEADING_LABEL = {"auto": "auto", "header": "towfish compass", "track": "track course", "nmea": "NMEA course"}
POSITION_LABEL = {"header": "ping header", "nmea": "NMEA position", "file": "navigation file"}
FREQ_LABEL = {"high": "High frequency", "low": "Low frequency", "most": "Most pings"}


def settings_dict(st) -> Dict[str, object]:
    """The settings of a line as a plain dict (what is stored with it)."""
    return asdict(st)


def settings_from_dict(d: Optional[dict]):
    """A :class:`viewer.Settings` from a stored dict (unknown keys are ignored, missing ones take the defaults); None if there is none."""
    if not d:
        return None
    names = {f.name for f in fields(V.Settings)}
    try:
        return V.Settings(**{k: v for k, v in d.items() if k in names})
    except TypeError:
        return None


def _s(v: object) -> str:
    if v is None or v == "":
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def settings_to_strings(st) -> Dict[str, object]:
    """The settings as the text-field values of the settings panel (the inverse of :meth:`viewer.Settings.from_strings`), so that a
    line's settings can be put back into the panel. Keys that are check boxes carry booleans."""
    d = settings_dict(st)
    out: Dict[str, object] = {
        "freq": FREQ_LABEL.get(str(d["freq"]), str(d["freq"])), "overview_px": _s(d["overview_px"]), "max_range": _s(d["max_range_m"]),
        "destripe": _s(d["destripe"]), "nav_method": d["nav_method"], "nav_window": _s(d["nav_window"]), "usbl_sigma": _s(d["usbl_sigma"]),
        "nav_accel": _s(d["nav_accel"]), "heading_constraint": bool(d["heading_constraint"]),
        "position_source": POSITION_LABEL.get(d["position_source"], d["position_source"]), "nav_file": d["nav_file"],
        "nav_offset": _s(d["nav_offset"]), "nav_columns": d["nav_columns"], "nav_crs": d["nav_crs"],
        "heading_source": HEADING_LABEL.get(d["heading_source"], d["heading_source"]), "heading_mode": d["heading_mode"],
        "heading_offset": _s(d["heading_offset"]), "heading_smooth": _s(d["heading_smooth"]), "offset_fwd": _s(d["offset_fwd"]),
        "offset_stbd": _s(d["offset_stbd"]), "latency": _s(d["latency"]), "layback": _s(d["layback"]),
        "gain_method": d["gain_method"], "egn": _s(d["egn"]), "egn_range_smooth": _s(d["egn_range_smooth_m"]),
        "egn_robust": bool(d["egn_robust"]), "egn_limit": _s(d["egn_limit_db"]), "angle_flat": _s(d["angle_flat"]),
        "angle_window": _s(d["angle_window"]), "pitch": d["pitch"], "agc_strength": _s(d["agc_strength"]),
        "gain_max_db": _s(d["gain_max_db"]), "agc_window": _s(d["agc_window_m"]), "tvg_spreading": _s(d["tvg_spreading"]),
        "tvg_absorption": _s(d["tvg_absorption"]), "ping_eq": _s(d["ping_eq"]), "bottom_method": d["bottom_method"],
        "bottom_min_range": _s(d["bottom_min_range_m"]), "bottom_min_step": _s(d["bottom_min_step_db"]),
        "bottom_onset": _s(d["bottom_onset"]), "bottom_smooth": _s(d["bottom_smooth_pings"]), "bottom_offset": _s(d["bottom_offset_m"]),
        "bottom_fixed": _s(d["bottom_fixed_m"]), "bottom_use_header": bool(d["bottom_use_header"]),
        "use_saved_bottom": bool(d["use_saved_bottom"]), "fast_preview": bool(d["fast_preview"]),
    }
    return out


def changed_fields(a: Optional[dict], b: Optional[dict]) -> List[str]:
    """Settings that differ between two stored dicts, as the headings of :data:`LABELS` (empty when one of them is missing)."""
    if not a or not b:
        return []
    return [LABELS.get(k, k) for k in LABELS if k in a and k in b and a[k] != b[k]]


# ----------------------------------------------------------------------------------------
# the records
# ----------------------------------------------------------------------------------------


@dataclass
class FileRecord:
    path: str
    name: str
    state: str  # raw | processing | queued | done | error
    status: str
    ticked: bool
    raw: Optional[object]  # viewer.RawLine
    line: Optional[object]  # viewer.LineData
    settings: Optional[dict]  # the settings the line was processed with (None: raw, or processed by an older version)


def build_records(paths: Sequence[str], *, results: dict, raws: dict, state: dict, status_text: dict, checked: dict) -> List[FileRecord]:
    out = []
    for p in paths:
        ln = results.get(p)
        stt = state.get(p)
        s = "done" if ln is not None and stt in (None, "done") else (stt or "raw")
        out.append(FileRecord(p, os.path.basename(p), s, status_text.get(p, ""), bool(checked.get(p, True)), raws.get(p), ln,
                              (ln.info.get("settings") if ln is not None else None)))
    return out


def _utc(t) -> str:
    try:
        return _dt.datetime.fromtimestamp(float(t), _dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def gain_summary(d: Optional[dict]) -> str:
    st = settings_from_dict(d)
    return st.gain_text() if st is not None else ""


def nav_summary(d: Optional[dict]) -> str:
    if not d:
        return ""
    pos = POSITION_LABEL.get(d.get("position_source"), d.get("position_source"))
    return f"{pos}, {d.get('nav_method')}, heading {HEADING_LABEL.get(d.get('heading_source'), d.get('heading_source'))}"


def bottom_summary(d: Optional[dict]) -> str:
    if not d:
        return ""
    s = str(d.get("bottom_method"))
    if d.get("bottom_method") == "fixed" and d.get("bottom_fixed_m") is not None:
        s += f" {d['bottom_fixed_m']:g} m"
    return s + (", saved track" if d.get("use_saved_bottom") else "")


# the columns of the file table: key, heading, width
COLUMNS: Tuple[Tuple[str, str, int], ...] = (
    ("state", "State", 80), ("format", "Format", 55), ("stream", "Stream", 90), ("pings", "Pings", 65), ("size", "MB", 60),
    ("pixel", "Pixel (m)", 65), ("gain", "Gain", 300), ("nav", "Navigation", 250), ("bottom", "Bottom", 120), ("edits", "Nav edits", 65),
    ("diff", "Differs from the settings in the panel", 280),
)


def table_row(rec: FileRecord, current: Optional[dict] = None) -> Dict[str, str]:
    """The cells of one row of the file table (``current``: the settings dict of the panel, to list what differs)."""
    ln, raw, d = rec.line, rec.raw, rec.settings
    stream = SN.display(ln.stream) + (f" {ln.freq_hz / 1000:.0f} kHz" if ln is not None and ln.freq_hz else "") if ln is not None else (
        "/".join(f"{v['freq_hz'] / 1000:.0f}" for _, v in sorted(raw.streams.items()) if v.get("freq_hz")) + " kHz" if raw is not None and raw.streams else "")
    if ln is not None and d is None:
        diff = "not recorded (processed by an older version)"
    else:
        diff = ", ".join(changed_fields(d, current)) if ln is not None else ""
    nedits = ""
    if ln is not None:
        nedits = str(int(ln.info.get("nav_edits") or 0)) if ln.info.get("nav_edits") else "none"
    return {
        "state": {"done": "processed", "raw": "raw"}.get(rec.state, rec.state),
        "format": (raw.fmt.upper() if raw is not None else os.path.splitext(rec.path)[1].lstrip(".").upper()),
        "stream": stream,
        "pings": str(ln.n_pings if ln is not None else (raw.n_pings if raw is not None else "")),
        "size": (f"{raw.size_mb:,.0f}" if raw is not None else ""),
        "pixel": (f"{ln.pixel_m:.2f}" if ln is not None else ""),
        "gain": gain_summary(d) or (str(ln.info.get("gain", "")) if ln is not None else ""),
        "nav": nav_summary(d) or (str(ln.info.get("nav_method", "")) if ln is not None else ""),
        "bottom": bottom_summary(d),
        "edits": nedits,
        "diff": diff,
    }


def details(rec: FileRecord) -> List[Tuple[str, List[Tuple[str, str]]]]:
    """Sections of (label, value) rows for one file: source, processed line, navigation, bottom tracking, gain."""
    ln, raw, d = rec.line, rec.raw, rec.settings or {}
    secs: List[Tuple[str, List[Tuple[str, str]]]] = []
    src = [("File", rec.name), ("Folder", os.path.dirname(rec.path)), ("State", rec.state + (f" ({rec.status})" if rec.status else ""))]
    if raw is not None:
        src += [("Format", raw.fmt.upper()), ("Size", f"{raw.size_mb:,.0f} MB"), ("Start (UTC)", _utc(raw.t_start)), ("End (UTC)", _utc(raw.t_end))]
        for name, v in sorted(raw.streams.items()):
            src.append((f"Stream {name}", f"{v['pings']} pings" + (f", {v['freq_hz'] / 1000:.0f} kHz" if v.get("freq_hz") else "")
                        + (f", range {v['max_range_m']:.0f} m" if v.get("max_range_m") else "")))
    secs.append(("Source file", src))
    if ln is None:
        return secs
    i = ln.info
    h, w = ln.img.shape
    secs.append(("Processed line", [
        ("Stream used", SN.display(ln.stream) + (f" ({ln.freq_hz / 1000:.0f} kHz)" if ln.freq_hz else "")), ("Pings", str(ln.n_pings)),
        ("Quick-look mosaic", f"{w} x {h} px at {ln.pixel_m:.2f} m"), ("Coverage", f"{i.get('coverage_pct', 0):.0f} % of the bounding box"),
        ("UTM zone", f"{ln.zone}{'N' if ln.north else 'S'}"),
        ("Length", f"{i['length_m']:.0f} m" if i.get("length_m") is not None else ""),
        ("Mean speed", f"{i['speed_ms']:.2f} m/s" if i.get("speed_ms") else ""),
        ("Altitude (median)", f"{i['altitude_m']:.1f} m" if i.get("altitude_m") is not None else ""),
        ("Settings recorded", "yes" if rec.settings else "no (processed by an older version)"),
    ]))
    nav = [("Position source", POSITION_LABEL.get(d.get("position_source"), "")), ("Navigation file", d.get("nav_file", "")),
           ("Navigation filter", d.get("nav_method", ""))]
    if d.get("nav_method") == "kalman":
        nav += [("Stiffness", _s(d.get("nav_accel"))), ("USBL sigma (m)", _s(d.get("usbl_sigma"))), ("Heading constraint", _s(d.get("heading_constraint")))]
    else:
        nav.append(("Window (s)", _s(d.get("nav_window"))))
    nav += [("Heading source", HEADING_LABEL.get(d.get("heading_source"), "")), ("Heading mode", _s(d.get("heading_mode"))),
            ("Heading offset set (deg)", _s(d.get("heading_offset"))),
            ("Heading offset applied (deg)", f"{i['heading_offset_applied']:+.1f}" if i.get("heading_offset_applied") is not None else ""),
            ("Heading smoothing (s)", _s(d.get("heading_smooth"))),
            ("Transponder forward / starboard (m)", f"{_s(d.get('offset_fwd'))} / {_s(d.get('offset_stbd'))}" if d else ""),
            ("Latency (s)", _s(d.get("latency"))), ("Layback (m)", _s(d.get("layback"))), ("Fish pitch correction", _s(d.get("pitch"))),
            ("Pitch result", str(i.get("pitch") or "")),
            ("Fixes", f"{i['fixes']}, {i['rejected']} rejected" if i.get("fixes") else ""),
            ("Position 1-sigma (m)", f"{i['sigma_m']:.1f}" if i.get("sigma_m") is not None else ""),
            ("Heading minus course (deg)", f"{i['heading_minus_course']:+.1f} (spread {i['heading_spread']:.1f})" if i.get("heading_minus_course") is not None else ""),
            ("Navigation smoothing", str(i.get("smooth") or "none")),
            ("Manual nav edits", (f"{i['nav_edits']} stretch(es), largest shift {i['edit_max_shift_m']:.1f} m" if i.get("nav_edits") else "none"))]
    secs.append(("Navigation", [(a, b) for a, b in nav if b != ""]))
    bot = [("Method", d.get("bottom_method", "")), ("Minimum range (m)", _s(d.get("bottom_min_range_m"))),
           ("Threshold (dB)", _s(d.get("bottom_min_step_db"))), ("Onset", _s(d.get("bottom_onset"))),
           ("Smoothing (pings)", _s(d.get("bottom_smooth_pings"))), ("Offset (m)", _s(d.get("bottom_offset_m"))),
           ("Fixed altitude (m)", _s(d.get("bottom_fixed_m"))), ("Header altitude as a check", _s(d.get("bottom_use_header"))),
           ("Saved bottom track used", _s(d.get("use_saved_bottom"))), ("Saved bottom file on disk", "yes" if os.path.exists(rec.path + ".bottom.json") else "no")]
    secs.append(("Bottom tracking", [(a, str(b)) for a, b in bot if b != ""]))
    gain = [("Summary", gain_summary(rec.settings) or str(i.get("gain", ""))), ("Method", d.get("gain_method", "")), ("EGN window (pings)", _s(d.get("egn"))),
            ("EGN range smoothing (m)", _s(d.get("egn_range_smooth_m"))), ("EGN robust", _s(d.get("egn_robust"))),
            ("Local gain limit (dB)", _s(d.get("egn_limit_db"))), ("Near-nadir flattening", _s(d.get("angle_flat"))),
            ("Near-nadir window (pings)", _s(d.get("angle_window"))), ("AGC strength", _s(d.get("agc_strength"))),
            ("AGC window (m)", _s(d.get("agc_window_m"))), ("TVG spreading", _s(d.get("tvg_spreading"))),
            ("TVG absorption (dB/km)", _s(d.get("tvg_absorption"))), ("Maximum boost (dB)", _s(d.get("gain_max_db"))),
            ("Ping equalisation (pings)", _s(d.get("ping_eq"))), ("Destripe (pings)", _s(d.get("destripe"))),
            ("Maximum range (m)", _s(d.get("max_range_m"))), ("Overview pixel (m)", _s(d.get("overview_px"))),
            ("Fast quick-look", _s(d.get("fast_preview")))]
    secs.append(("Gain and conditioning", [(a, str(b)) for a, b in gain if b != ""]))
    return secs


def table_csv(recs: Sequence[FileRecord], current: Optional[dict] = None) -> str:
    """The whole table as CSV: the visible columns, then every recorded setting (one column each), for a report or a check list."""
    buf = io.StringIO()
    wr = csv.writer(buf, lineterminator="\n")
    keys = list(LABELS)
    wr.writerow(["File", "Folder"] + [h for _, h, _ in COLUMNS] + [LABELS[k] for k in keys])
    for r in recs:
        row = table_row(r, current)
        s = r.settings or {}
        wr.writerow([r.name, os.path.dirname(r.path)] + [row[k] for k, _, _ in COLUMNS] + [_s(s.get(k)) if r.settings else "" for k in keys])
    return buf.getvalue()
