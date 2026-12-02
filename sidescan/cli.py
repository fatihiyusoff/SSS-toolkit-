"""Command line interface: ``python -m sidescan {gui,info,waterfall,mosaic,merge,navfilter,nav,contacts,trim,split,join} FILE``."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import logging
import os
import sys
from collections import Counter, defaultdict
from types import SimpleNamespace
from typing import List, Optional

import numpy as np

from .gain import BOTTOM_METHODS, GAIN_METHODS, ConditionSpec, condition

from . import kernels, profiling
from . import mosaic as mosaic_mod
from . import streamnames as SN
from . import (
    build_mosaic,
    build_track,
    build_waterfalls,
    combine,
    destripe,
    detect_format,
    equalize_ping_gain,
    estimate_altitude,
    gain_normalize,
    jsf,
    plot_waterfall,
    read_pings,
    save_png,
    slant_to_ground,
    to_image,
    write_geotiff,
    xtf,
)
from .mosaic import TiledMosaic, build_mosaic_tiled
from .trim import read_pings as read_trimmed


def _iso(t: float) -> str:
    return "" if not np.isfinite(t) else dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _inventory(path: str, fmt: str) -> List[str]:
    lines = []
    if fmt == "jsf":
        c: Counter = Counter()
        for h, _ in jsf.iter_messages(path):
            c[(h.msg_type, h.subsystem, h.channel)] += 1
        names = {80: "sonar data", 2002: "NMEA", 2020: "pitch/roll", 2060: "pressure", 2080: "DVL",
                 2091: "situation", 2100: "cable counter", 2101: "KP", 2111: "container time", 182: "system info"}
        for (mt, sub, ch), n in sorted(c.items()):
            lines.append(f"  type {mt:<5} subsystem {sub:<3} channel {ch:<2} {n:>8}  {names.get(mt, '')}")
    else:
        fh = xtf.read_header(path)
        lines.append(f"  {fh.sonar_name or '(no sonar name)'}  sonar type {fh.sonar_type}  recorded by {fh.program} {fh.program_version}")
        lines.append(f"  nav units: {'lat/long' if fh.nav_units == 3 else 'metres' if fh.nav_units == 0 else fh.nav_units}")
        for ch in fh.channels:
            kind = {0: "sub-bottom", 1: "port", 2: "stbd", 3: "bathy"}.get(ch.type_of_channel, "?")
            lines.append(f"  channel {ch.index}: {kind:<10} {ch.bytes_per_sample} B/sample, {'unipolar' if ch.unipolar else 'bipolar'}, {ch.name!r}")
        c2: Counter = Counter()
        from .store import open_binary

        with open_binary(path) as f:
            for _o, ht, _p in xtf.iter_packets(f, fh.data_offset):
                c2[ht] += 1
        for ht, n in sorted(c2.items()):
            lines.append(f"  packet type {ht:<4} {n:>8}")
    return lines


def cmd_convert(args) -> int:
    from . import store

    out = args.output or os.path.splitext(args.file)[0] + store.EXT
    r = store.convert(args.file, out, level=args.level, verify=not args.no_verify, progress=lambda t: print("  " + t, end="\r", flush=True))
    print(f"\n{r['src']} -> {r['dst']}\n  {r['original_bytes'] / 1e6:.1f} MB -> {r['stored_bytes'] / 1e6:.1f} MB "
          f"({r['ratio']:.2f}x smaller, lossless), {r['seconds']:.1f} s" + ("; verified against the original (SHA-256)" if r["verified"] else ""))
    return 0


def cmd_restore(args) -> int:
    from . import store

    out = args.output or os.path.splitext(args.file)[0] + "." + store.describe(args.file)["kind"]
    if os.path.exists(out) and not args.force:
        print(f"{out} exists (use --force to overwrite)")
        return 1
    h = store.restore(args.file, out)
    print(f"{args.file} -> {out}\n  SHA-256 {h} (same as the original)")
    return 0


def cmd_contacts(args) -> int:
    """Export the contacts picked in the GUI (stored beside each line) from the command line."""
    from . import contacts as CT

    book = CT.ContactBook()
    for f in args.files:
        book.line(f)
    items = book.all()
    if not items:
        raise SystemExit("error: none of these files has contacts (they are stored in <file>.contacts.json)")
    out = args.output or "contacts" + CT.EXPORTERS[args.format][1]
    kw = {"title": args.title} if args.format == "pdf" else {}
    if args.decimals:
        kw["decimals"] = int(args.decimals)
    else:  # the places chosen in Contacts > Contact Preferences
        from . import contactprefs as _CP
        from .palettes import config_dir as _cd

        kw["decimals"] = _CP.ContactPrefs.load(_cd()).decimals
    if args.columns or args.template:
        from . import contactprefs as CP
        from .palettes import config_dir

        if args.columns:
            bad = [k for k in args.columns.split(",") if k.strip() not in CT.FIELDS]
            if bad:
                raise SystemExit(f"error: unknown contact field(s) {', '.join(bad)}; choose from {', '.join(CT.FIELDS)}")
            kw["columns"] = [k.strip() for k in args.columns.split(",")]
        else:
            prefs = CP.ContactPrefs.load(config_dir())
            if args.template not in prefs.template_names():
                raise SystemExit(f"error: no template '{args.template}'; available: {', '.join(prefs.template_names())}")
            kw["columns"] = prefs.template_columns(args.template)
    for p in CT.export(items, args.format, out, **kw):
        print("wrote", p)
    print(f"{len(items)} contact(s) from {len(args.files)} file(s)")
    return 0


def cmd_trim(args) -> int:
    """Keep only part of a line (saved beside the file, nothing is deleted), or show / clear the trim."""
    from . import trim as TR

    try:
        if args.clear:
            print("trim removed" if TR.clear(args.file) else "no trim on this line")
            return 0
        span = TR.scan_span(args.file)
        ts = TR.load_for(args.file) or TR.TrimSet()
        if args.keep:
            ts = TR.TrimSet(note=ts.note)
            for r in args.keep:
                ts.add_keep(*TR.parse_range(r, span))
        for r in args.cut or []:
            a, b = TR.parse_range(r, span)
            ts.cut(a, b, (span.first, span.last))
        if args.keep or args.cut:
            ts.keep = [(max(a, span.first), min(b, span.last)) for a, b in ts.keep if b >= span.first and a <= span.last]
            if ts.is_empty:
                raise TR.TrimError("no ping of the line is left")
            print("wrote", TR.save_for(args.file, ts))
        kept = int(ts.mask(span.pings).sum()) if not ts.is_empty else span.n_pings
        print(f"line: pings {span.first}-{span.last} ({span.n_pings} pings, {_iso(span.t0)} -> {_iso(span.t1)})")
        print(f"trim: {ts.describe()}  ->  {kept} of {span.n_pings} pings kept")
    except TR.TrimError as e:
        raise SystemExit(f"error: {e}")
    return 0


def cmd_join(args) -> int:
    """Put the parts of a line (the acquisition software splits files by size or time) back into one file."""
    from . import trim as TR

    files: List[str] = []
    for f in args.files:
        if os.path.isdir(f):
            files += [os.path.join(f, n) for n in sorted(os.listdir(f)) if n.lower().endswith((".jsf", ".xtf"))]
        else:
            files.append(f)
    try:
        if args.auto:
            groups = TR.group_parts(files)
            if not groups:
                raise TR.TrimError("no files that look like parts of one line (same name apart from a trailing number)")
            if args.output and len(groups) > 1:
                raise TR.TrimError("--output names one file, but there are %d groups of parts; give the parts of one line" % len(groups))
        else:
            groups = [files]
        for g in groups:
            rep = TR.join_files(g, args.output, overwrite=args.overwrite)
            print(rep.describe())
    except TR.TrimError as e:
        raise SystemExit(f"error: {e}")
    return 0


def cmd_split(args) -> int:
    """Write each part of a line, cut before the given pings / times, as a file of its own."""
    from . import trim as TR

    try:
        span = TR.scan_span(args.file)
        cuts = [TR.parse_cut(a, span) for a in args.at]
        for o in TR.split_file(args.file, cuts, out_dir=args.output, overwrite=args.overwrite):
            print("wrote", o)
    except TR.TrimError as e:
        raise SystemExit(f"error: {e}")
    return 0


def cmd_info(args) -> int:
    fmt = detect_format(args.file)
    from . import trim as _trim

    try:
        _ts = _trim.load_for(args.file)
    except _trim.TrimError:
        _ts = None
    if _ts is not None:
        print(f"trim on this line: {_ts.describe()} (the figures below are for the whole file; `trim --clear` removes it)")
    size_mb = os.path.getsize(args.file) / 1e6
    print(f"{args.file}  [{fmt.upper()}, {size_mb:.1f} MB]")
    print("Contents:")
    print("\n".join(_inventory(args.file, fmt)))
    if fmt == "jsf":
        kt, kk = jsf.read_kp(args.file)
        if kk.size:
            print(f"  KP in the file: {kk[0]:.3f} -> {kk[-1]:.3f} km ({kk.size} records, min {kk.min():.3f}, max {kk.max():.3f})")

    kw = {"subsystems": "all"} if fmt == "jsf" and args.all else {}
    stats = defaultdict(lambda: {"n": 0, "ns": [], "r": [], "dr": [], "pn": [], "f": set(), "alt": []})
    t, lat, lon = [], [], []
    for p in read_pings(args.file, **kw):
        s = stats[(p.stream, p.side)]
        s["n"] += 1
        s["ns"].append(p.n_samples)
        s["r"].append(p.max_range_m)
        s["dr"].append(p.range_step_m)
        s["pn"].append(p.ping_number)
        if p.frequency_hz:
            s["f"].add(round(p.frequency_hz / 1000.0, 1))
        if p.altitude_m is not None:
            s["alt"].append(p.altitude_m)
        if p.time == p.time:
            t.append(p.time)
        if p.lat is not None:
            lat.append(p.lat)
            lon.append(p.lon)
    if not stats:
        print("\nNo side scan pings found" + (" (try --all to include other subsystems)." if fmt == "jsf" else "."))
        return 1
    print("\nSide scan streams:")
    for (stream, side), s in sorted(stats.items()):
        f = f" ~{'/'.join(map(str, sorted(s['f'])))} kHz" if s["f"] else ""
        print(
            f"  {stream:<8}{side:<5} {s['n']:>7} pings  ping# {min(s['pn'])}-{max(s['pn'])}  "
            f"samples {min(s['ns'])}-{max(s['ns'])}  range <= {max(s['r']):.1f} m  step {np.median(s['dr']) * 100:.2f} cm{f}"
        )
        if s["alt"]:
            print(f"{'':<14}sonar altitude {min(s['alt']):.1f}-{max(s['alt']):.1f} m")
    if t:
        print(f"\nTime (UTC): {_iso(min(t))}  ->  {_iso(max(t))}   ({(max(t) - min(t)) / 60:.1f} min)")
    if lat:
        print(f"Position:   lat {min(lat):.6f} .. {max(lat):.6f}   lon {min(lon):.6f} .. {max(lon):.6f}")
        print("            (last nav fix before each ping, not corrected for layback)")
    return 0


def _stream_freq(pings, stream):
    fz = [p.frequency_hz for p in pings if p.stream == stream and p.frequency_hz]
    return float(np.mean(fz)) if fz else None


def _condition_spec(args, default_egn: int, path=None, wf=None):
    """Bottom tracking, stripe and gain settings from the command line. With ``path`` and ``wf`` (a waterfall of that
    file) a saved bottom track (<file>.bottom.json, made in the GUI) replaces the automatic pick."""
    if args.gain_method:  # explicit method: --egn is taken literally (0 = the whole line); default window 1500
        method = args.gain_method
        egn_w = 1500 if args.egn is None else args.egn
    else:  # older behaviour: --egn PINGS turns EGN on, 0 turns it off
        egn_w = default_egn if args.egn is None else args.egn
        method = "egn" if egn_w else "none"
    fixed = args.bottom_fixed
    bm = args.bottom or ("fixed" if fixed else "auto")
    absorption = "auto" if str(args.tvg_absorption).lower() == "auto" else float(args.tvg_absorption)
    saved = None
    if path and wf is not None and getattr(args, "bottom_track", "auto") == "auto" and bm == "auto":
        from . import bottom as _bottom

        saved = _bottom.load_for(path, wf.stream, wf.ping_number)
        if saved is not None:
            print(f"bottom: saved bottom track used ({_bottom.sidecar_path(os.path.basename(path))})")
    nadir_m, nadir_pct, nadir_fill = args.nadir_m or 0.0, args.nadir_pct or 0.0, args.nadir_fill
    if not (nadir_m or nadir_pct) and path and getattr(args, "bottom_track", "auto") == "auto":
        from . import bottom as _bottom

        nd = _bottom.load_nadir(path)
        if nd is not None and nd.active:
            nadir_m, nadir_pct, nadir_fill = (nd.value, 0.0, nd.fill) if nd.mode == "metres" else (0.0, nd.value, nd.fill)
            print(f"nadir: {nd.value:g} {'m' if nd.mode == 'metres' else '% of altitude'} transparent" + (", filled by interpolation" if nd.fill else ""))
    return ConditionSpec(
        nadir_m=nadir_m, nadir_pct=nadir_pct, nadir_fill=nadir_fill,
        bottom_track=saved, bottom_method=bm, bottom_min_range_m=args.bottom_min_range, bottom_min_step_db=args.bottom_threshold, bottom_onset=args.bottom_onset,
        bottom_smooth_pings=args.bottom_smooth, bottom_offset_m=args.bottom_offset, bottom_fixed_m=fixed,
        gain_method=method, egn_window=egn_w, egn_range_smooth_m=args.egn_range_smooth, egn_robust=args.egn_robust, egn_limit_db=args.egn_limit_db, angle_flat=args.angle_flat, angle_window=args.angle_window, agc_strength=args.agc_strength,
        gain_max_db=args.gain_max_db, agc_window_m=args.agc_window, tvg_spreading=args.tvg_spreading, tvg_absorption=absorption,
        ping_eq=args.ping_eq, destripe=args.destripe,
    ).validate()


def _add_gain_args(p) -> None:
    g = p.add_argument_group("bottom tracking and gain")
    g.add_argument("--bottom-track", choices=["auto", "none"], default="auto",
                   help="auto (default): use the bottom track saved by the GUI (<file>.bottom.json) when there is one; none: ignore it")
    g.add_argument("--nadir-m", type=float, metavar="M", help="make this range about the nadir transparent (after water-column removal and slant-range correction)")
    g.add_argument("--nadir-pct", type=float, metavar="PCT", help="same, as a percent of the sonar altitude (used if --nadir-m is not given)")
    g.add_argument("--nadir-fill", action="store_true", help="fill the transparent nadir strip by interpolating between port and starboard")
    g.add_argument("--bottom", choices=BOTTOM_METHODS, help="bottom tracking: auto (pick from the data; default), header (sonar altitude) or fixed (needs --bottom-fixed)")
    g.add_argument("--bottom-fixed", type=float, metavar="M", help="use this constant altitude above the seabed (m)")
    g.add_argument("--bottom-offset", type=float, default=0.0, metavar="M", help="add this to the picked altitude (m)")
    g.add_argument("--bottom-min-range", type=float, default=4.0, metavar="M", help="ignore returns closer than this (ring-down); default 4")
    g.add_argument("--bottom-threshold", type=float, default=6.0, metavar="DB", help="seabed return must rise by this many dB; default 6")
    g.add_argument("--bottom-onset", type=float, default=0.10, metavar="0-1", help="where on the rising edge the bottom is placed; default 0.10")
    g.add_argument("--bottom-smooth", type=int, default=9, metavar="PINGS", help="altitude smoothing; default 9")
    g.add_argument("--gain-method", choices=GAIN_METHODS, help="none, egn, agc, tvg, tvg+egn or egn+agc (default: egn if --egn is not 0)")
    g.add_argument("--egn-range-smooth", type=float, default=2.0, metavar="M", help="EGN: smooth the range profile over this length; default 2")
    g.add_argument("--egn-robust", action="store_true", help="EGN: stop bright rocks from darkening their surroundings")
    g.add_argument("--angle-flat", type=float, default=1.0, metavar="0-1",
                   help="near-nadir flattening after the EGN: share of the correction applied (default 1; 0 = off). It takes the shape of the "
                        "backscatter against incidence angle out, locally along the track, and keeps the level at the far range")
    g.add_argument("--angle-window", type=int, default=600, metavar="PINGS", help="pings the near-nadir flattening is taken over (default 600)")
    g.add_argument("--egn-limit-db", type=float, default=6.0, metavar="DB", help="EGN: how far the window gain may differ from the whole-line gain; default 6 (0 = plain window, no limit)")
    g.add_argument("--gain-max-db", type=float, default=60.0, metavar="DB", help="EGN/AGC: limit the boost to this many dB; default 60")
    g.add_argument("--agc-strength", type=float, default=0.5, metavar="0-1", help="egn+agc: how much of the AGC is applied after the EGN; default 0.5")
    g.add_argument("--agc-window", type=float, default=20.0, metavar="M", help="AGC: running-mean length along the range; default 20")
    g.add_argument("--tvg-spreading", type=float, default=20.0, metavar="N", help="TVG: spreading loss N*log10(R); default 20")
    g.add_argument("--tvg-absorption", default="auto", metavar="DB/KM", help="TVG: absorption, or auto = Thorp at the stream frequency")


def cmd_waterfall(args) -> int:
    fmt = detect_format(args.file)
    kw = {"subsystems": "all"} if fmt == "jsf" and args.all else {}
    pings = list(read_trimmed(args.file, **kw))
    port, stbd = build_waterfalls(
        pings, stream=args.stream, stride=args.stride, max_pings=args.max_pings, max_range_m=args.max_range
    )
    print(f"stream {SN.display(port.stream)}: {port.n_pings} pings x {port.n_bins} bins/side, step {port.range_step * 100:.2f} cm")
    port, stbd, alt = condition(port, stbd, _condition_spec(args, default_egn=0, path=args.file, wf=port), freq_hz=_stream_freq(pings, port.stream), ground=args.ground)
    if alt is not None:
        print(f"bottom pick: altitude median {np.nanmedian(alt):.2f} m (range {np.nanmin(alt):.2f}-{np.nanmax(alt):.2f})")
    wf = combine(port, stbd)
    out = args.output or os.path.splitext(args.file)[0] + (".ground" if args.ground else ".slant") + ".png"
    clip = (args.clip[0], args.clip[1])
    if args.annotate:
        plot_waterfall(wf, out, db=not args.linear, clip=clip, cmap=args.cmap, title=os.path.basename(args.file))
    else:
        save_png(to_image(wf, db=not args.linear, clip=clip, invert=args.invert), out, cmap=args.cmap)
    print(f"wrote {out}  ({wf.n_bins} x {wf.n_pings} px)")
    return 0



def _add_nav_args(p) -> None:
    g = p.add_argument_group("navigation filtering (USBL / noisy fixes)")
    g.add_argument("--nav-method", choices=["kalman", "window"], default="kalman",
                   help="kalman = robust Kalman/RTS filter (default); window = median+mean window (--nav-window)")
    g.add_argument("--nav-window", type=float, default=60.0, help="window method only: smoothing window, seconds (use 90-120 for noisy fixes)")
    g.add_argument("--usbl-sigma", type=float, help="1-sigma scatter of one fix per axis, metres (default: estimated from the data)")
    g.add_argument("--nav-accel", type=float, default=0.01,
                   help="Kalman process noise (default 0.01): lower = stiffer/straighter track, higher = follows turns")
    g.add_argument("--offset-fwd", type=float, default=0.0, help="transponder offset forward of the sonar, metres")
    g.add_argument("--offset-stbd", type=float, default=0.0, help="transponder offset to starboard of the sonar, metres")
    g.add_argument("--latency", type=float, default=0.0, help="fix latency, seconds (fix stamped t is the position at t - latency)")
    g.add_argument("--no-heading-constraint", action="store_true", help="do not constrain motion to the header heading")
    g.add_argument("--position", choices=["header", "nmea", "file"], default="header",
                   help="where the ping positions come from: header = the fix in the ping headers (default); nmea = the GGA (else RMC) sentences in a JSF file; "
                        "file = an external navigation log (--nav-file)")
    g.add_argument("--nav-file", default="", help="navigation log(s) for --position file: CSV / text / NMEA; several separated by ';' or a folder")
    g.add_argument("--nav-offset", type=float, default=0.0, help="seconds added to the navigation file's times to match the sonar clock")
    g.add_argument("--nav-columns", default="", help="columns of a file without header, counted from 1, e.g. time=1,lat=3,lon=4 (or east=,north=)")
    g.add_argument("--nav-crs", default="latlon", help="'latlon' (default) or a UTM zone such as 'utm 50N' for easting/northing columns")
    g.add_argument("--heading", choices=["auto", "header", "track", "nmea"], default="auto",
                   help="header = sonar/tow fish heading in the ping headers (compass); track = course of the filtered track (use this when the compass is wrong); "
                        "nmea = course over ground from the NMEA RMC/VTG messages in a JSF file (raw, as SonarWiz shows it)")
    g.add_argument("--heading-mode", choices=["filtered", "raw"], default="filtered",
                   help="filtered (default): clean the header heading and bridge bad stretches with the track course; raw: use it as recorded")
    g.add_argument("--heading-smooth", type=float, default=0.0, metavar="SECONDS",
                   help="extra low-pass on the fused heading (default 0 = none); try 10-20 if swath edges look ragged")
    g.add_argument("--pitch", choices=("auto", "on", "off"), default="off", help="fish pitch correction of the ping positions: off (default), auto = when the data confirm it, on")
    g.add_argument("--heading-offset", default="0", metavar="DEG|auto",
                   help="degrees added to the header heading (e.g. +11.6 if it is magnetic and the positions are true); "
                        "auto = make the mean heading equal the mean track course (only right if there is no crab)")
    g.add_argument("--layback", type=float, default=0.0, help="metres to shift the recorded position back along the heading (0 if the position is already the sonar's)")
    g.add_argument("--nav-edit", default="auto", metavar="auto|none|FILE",
                   help="manual nav edits made in the GUI's nav editor: auto (default) uses <file>.navedit.json if it exists, none ignores it")
    g.add_argument("--nav-smooth", default="auto", metavar="auto|none|FILE",
                   help="heading/track smoothing saved by the navigation check (GUI or the navcheck command): auto (default) uses "
                        "<file>.navsmooth.json if it exists, none ignores it")
    g.add_argument("--zone", type=int, help="force UTM zone")
    g.add_argument("--nav-csv", action="store_true", help="also write the filtered per-ping navigation (lat/lon) to <prefix>.nav.csv")
    g.add_argument("--nav-qc", action="store_true", help="also write a navigation QC plot to <prefix>.navqc.png")


def parse_heading_offset(text):
    """``"auto"`` or a number of degrees."""
    if str(text).strip().lower() == "auto":
        return "auto"
    try:
        return float(text)
    except ValueError:
        raise SystemExit(f"error: --heading-offset must be a number of degrees or 'auto' (got '{text}')") from None


def _pitch(args, track, port, stbd, alt):
    """Move the pings along the track by the fish pitch (see :func:`sidescan.mosaic.apply_pitch`) when asked for or when the data confirm it."""
    from .mosaic import apply_pitch, pitch_check, pitch_decision

    mode = getattr(args, "pitch", "off")
    if mode == "off" or getattr(port, "pitch", None) is None or alt is None:
        return track
    along = np.r_[0.0, np.cumsum(np.hypot(np.diff(track.E), np.diff(track.N)))]
    chk = pitch_check(port, stbd, along, alt, port.pitch) if mode == "auto" else {}
    use, msg = pitch_decision(mode, chk, port.pitch)
    print(msg)
    return apply_pitch(track, port.pitch, alt) if use else track


def _build_track(args, wf):
    opts = {}
    if args.nav_method == "kalman":
        opts = dict(accel_sigma=args.nav_accel, heading_constraint=not args.no_heading_constraint)
        if args.usbl_sigma:
            opts["usbl_sigma"] = args.usbl_sigma
    from . import navedit as _ne

    edits = None
    if args.nav_edit == "auto":
        edits = _ne.load_for(args.file)
    elif args.nav_edit != "none":
        edits = _ne.NavEditSet.load(args.nav_edit)
    ext = None
    if args.heading == "nmea":
        if detect_format(args.file) != "jsf":
            raise SystemExit("error: --heading nmea needs a JSF file (XTF files carry no NMEA course here)")
        from . import jsf as _jsf

        ext = _jsf.read_nmea_course(args.file)
        if ext[0].size == 0:
            raise SystemExit("error: no RMC/VTG course found in the NMEA messages of this file")
    if getattr(args, "position", "header") != "header":
        from .viewer import with_position_source

        try:
            wf, msg = with_position_source(wf, args.file, args.position, nav_file=args.nav_file, nav_offset=args.nav_offset,
                                           nav_columns=args.nav_columns, nav_crs=args.nav_crs)
        except ValueError as e:
            raise SystemExit(f"error: {e}") from None
        print(msg)
    track = build_track(wf, method=args.nav_method, window_s=args.nav_window, heading_source=args.heading,
                        layback_m=args.layback, zone=args.zone, offset_fwd_m=args.offset_fwd,
                        offset_stbd_m=args.offset_stbd, latency_s=args.latency, nav_options=opts,
                        heading_mode=args.heading_mode, heading_offset_deg=parse_heading_offset(args.heading_offset),
                        heading_options={"smooth_s": args.heading_smooth} if args.heading_smooth else None,
                        external_heading=ext, nav_edits=edits)
    from . import navqc as _nq

    sm = None
    ns = getattr(args, "nav_smooth", "auto")
    if ns == "auto":
        sm = _nq.load_for(args.file)
    elif ns != "none":
        sm = _nq.SmoothParams.load(ns)
    if sm is not None and not sm.is_empty:
        track = _nq.apply_to_track(track, sm)
        print("  navigation smoothing: " + sm.describe())
    from . import navqc as _nq2

    _w = _nq2.compass_warning(track)
    if _w:
        print("  " + _w)
    msg = f"track: UTM zone {track.zone}{'N' if track.north else 'S'} (EPSG:{track.epsg}), heading from {track.heading_source}, "
    if track.method == "kalman":
        sol = track.nav
        msg += "Kalman/RTS nav filter"
        print(msg)
        if sol.noise is not None:
            print("  fix noise: " + sol.noise.describe())
        print("  " + sol.summary())
    else:
        print(msg + f"window smoothing {args.nav_window:g} s")
    if track.n_edits:
        print(f"  manual nav edits applied: {track.n_edits} stretch(es), largest shift {max(e.max_shift() for e in edits.edits):.1f} m")
    if track.heading_sol is not None:
        print("  " + track.heading_sol.summary())
        if track.heading_offset_deg:
            print(f"  heading offset applied to the compass: {track.heading_offset_deg:+.1f} deg")
    if args.offset_fwd or args.offset_stbd or args.latency or args.layback:
        print(f"  offsets: transponder fwd {args.offset_fwd:g} m / stbd {args.offset_stbd:g} m, latency {args.latency:g} s, layback {args.layback:g} m")
    return track


def _write_nav_outputs(args, wf, track, prefix) -> List[str]:
    outs: List[str] = []
    if not (args.nav_csv or args.nav_qc):
        return outs
    from . import nav as _nav
    from .geo import latlon_to_utm
    lat, lon = latlon_from_track(track)
    if args.nav_csv:
        _nav.write_nav_csv(prefix + ".nav.csv", time=track.time, lat=lat, lon=lon, E=track.E, N=track.N,
                           heading_deg=track.heading_deg, ping_number=wf.ping_number, speed=track.speed_ms,
                           sigma_m=track.sigma_m, raw_lat=wf.lat, raw_lon=wf.lon)
        outs.append(prefix + ".nav.csv")
    if args.nav_qc:
        if track.nav is None:
            print("note: --nav-qc needs --nav-method kalman; skipped")
        else:
            E, N, *_ = latlon_to_utm(wf.lat, wf.lon, track.zone, track.north)
            _nav.plot_nav_qc(prefix + ".navqc.png", track.nav, track.time, E, N, title=os.path.basename(args.file),
                         heading=track.heading_sol, compass=(track.time, track.heading_raw_deg) if track.heading_raw_deg is not None else None,
                         heading_used=track.heading_deg)
            outs.append(prefix + ".navqc.png")
    return outs


def latlon_from_track(track):
    from .geo import utm_to_latlon
    return utm_to_latlon(track.E, track.N, track.zone, track.north)


def _add_style_args(p, *, tone: bool) -> None:
    """Colour, background, bit depth and crop of the exported mosaic (see :mod:`sidescan.exporter`)."""
    g = p.add_argument_group("export picture: colour, depth, background, crop")
    if tone:  # the merge command has these already
        g.add_argument("--range", type=float, nargs=2, metavar=("MIN_DB", "MAX_DB"), help="black and white levels in dB instead of --clip (the map's range)")
        g.add_argument("--gamma", type=float, default=1.0, help="above 1 brightens, below 1 darkens")
        g.add_argument("--palette", help="colour palette (see the GUI's Colour scale list); with --depth it paints the main file")
        g.add_argument("--banded", action="store_true", help="banded instead of smooth palette colours")
        g.add_argument("--linear", action="store_true", help="grey steps proportional to the amplitude (as SonarWiz) instead of to the dB; --range stays in dB")
    g.add_argument("--depth", choices=("8", "16", "24", "32", "float"),
                   help="output bit depth of the main GeoTIFF: 8 (grey / palette-indexed), 16 (grey), 24 (RGB), 32 (RGBA), float (data). "
                        "Default: 8-bit grey, and --palette writes an extra .rgba.tif")
    g.add_argument("--background", default="#000000", metavar="COLOUR", help="colour of the no-data area (#rrggbb or r,g,b; default black)")
    g.add_argument("--transparent", action="store_true", help="make the no-data area transparent (32-bit alpha, or the no-data value of 8-/16-bit / float)")
    g.add_argument("--crop", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"), help="export only this UTM box (metres, the mosaic's zone)")


def _style_from_args(args):
    """The :class:`sidescan.exporter.ExportStyle` a command line asks for."""
    from . import exporter as EX
    from . import palettes as _pal

    pal = args.palette if (args.depth and args.palette) else "Grey"
    store = _pal.PaletteStore()
    if pal not in store.names():
        raise SystemExit(f"error: unknown palette '{pal}'; known: {', '.join(store.names())}")
    sc = _pal.ColorScale(palette=pal, smooth=not args.banded, invert=args.invert, gamma=args.gamma, linear=bool(getattr(args, 'linear', False)))
    try:
        return EX.ExportStyle(scale=sc, vrange=tuple(args.range) if args.range else None, clip=(args.clip[0], args.clip[1]),
                              background=EX.parse_colour(args.background), transparent=args.transparent, depth=args.depth or "8",
                              crop=tuple(args.crop) if args.crop else None, lut=store.lut(sc)).validate()
    except EX.ExportError as e:
        raise SystemExit(f"error: {e}") from None


def _write_mosaic_files(args, mos, prefix: str) -> List[str]:
    """The picture files of a mosaic: the main GeoTIFF in the asked style, the legacy extras, and the PNG."""
    from . import exporter as EX
    from . import palettes as _pal

    style = _style_from_args(args)
    tiled = isinstance(mos, TiledMosaic)
    try:
        if style.depth != "float":
            style = EX.resolve_range(mos, style)  # the range of the whole mosaic, so a crop does not change the tone
        if tiled:  # each writer crops by itself, tile by tile; only the PNG is (and has to be) a dense picture of the crop area
            whole = style
        else:
            mos = EX.apply_crop(mos, style)
            whole = EX.replace(style, crop=None)
        EX.write_mosaic(prefix + ".tif", mos, whole)
        outs = [prefix + ".tif"]
        if args.palette and not args.depth:  # the earlier behaviour: an extra coloured file beside the grey one
            store = _pal.PaletteStore()
            if args.palette not in store.names():
                raise SystemExit(f"error: unknown palette '{args.palette}'; known: {', '.join(store.names())}")
            sc = _pal.ColorScale(palette=args.palette, smooth=not args.banded, invert=args.invert, gamma=args.gamma, linear=bool(getattr(args, 'linear', False)))
            rgba = EX.replace(style, scale=sc, lut=store.lut(sc), depth="32", transparent=True)  # as before: alpha 0 where there is no data
            EX.write_mosaic(prefix + ".rgba.tif", mos, rgba if tiled else EX.replace(rgba, crop=None))
            outs.append(prefix + ".rgba.tif")
        if args.float:
            if tiled:
                EX.write_mosaic(prefix + ".float.tif", mos, EX.replace(style, depth="float"))
            else:
                write_geotiff(prefix + ".float.tif", mos, kind="float")
            outs.append(prefix + ".float.tif")
        if args.png:
            EX.write_png(prefix + ".png", mos, whole)
            outs.append(prefix + ".png")
    except EX.ExportError as e:
        raise SystemExit(f"error: {e}") from None
    if style.crop is not None:
        h, w = EX.apply_crop(mos, style).shape if tiled else mos.shape
        print(f"cropped to the box: {w} x {h} px")
    return outs


TILED_AUTO_CELLS = 50e6  # the bounding box (in pixels) from which the mosaic is built and written tile by tile unless told otherwise


def _use_tiled(args, port, track) -> bool:
    """Tile by tile (memory stays flat for any line length) or one dense array: ``--tiled yes|no``, else by the size of the box."""
    mode = getattr(args, "tiled", "auto")
    if mode != "auto":
        return mode == "yes"
    reach = float(args.max_range or np.nanmax(port.range_m))
    cells = (np.ptp(track.E) + 2 * reach) * (np.ptp(track.N) + 2 * reach) / max(args.pixel, 1e-6) ** 2
    return bool(cells > TILED_AUTO_CELLS)


def _load_conditioned(args, path: str, bin_m=None):
    """The conditioned ground-range waterfalls of one line and its altitude: ``(port, stbd, alt)``.

    Normally the file is read in two passes (headers, then the pings of the chosen stream in blocks) and conditioned block by block,
    so the whole line never exists as samples in memory (the waterfalls are the same, bit for bit; see :mod:`sidescan.streaming`).
    ``--load-all`` (and ``--all``, which adds the non side scan subsystems) read every ping first instead."""
    from .gain import condition_streamed
    from .processing import plan_waterfalls
    from .streaming import open_source

    fmt = detect_format(path)
    if not getattr(args, "load_all", False) and not (fmt == "jsf" and args.all):
        with profiling.stage("read headers"):
            src = open_source(path)
            plan = plan_waterfalls(src.heads, stream=args.stream, stride=args.stride, max_pings=args.max_pings)
        wf_like = SimpleNamespace(stream=plan.stream, ping_number=plan.ping_number)
        with profiling.stage("gain conditioning"):
            return condition_streamed(plan, lambda: src.read_stream(plan.stream), _condition_spec(args, default_egn=1500, path=path, wf=wf_like),
                                      freq_hz=_stream_freq(src.heads, plan.stream), bin_m=bin_m)
    kw = {"subsystems": "all"} if fmt == "jsf" and args.all else {}
    with profiling.stage("read and parse pings"):
        pings = list(read_trimmed(path, **kw))
    with profiling.stage("build waterfalls"):
        port, stbd = build_waterfalls(pings, stream=args.stream, stride=args.stride, max_pings=args.max_pings)
    with profiling.stage("gain conditioning"):
        return condition(port, stbd, _condition_spec(args, default_egn=1500, path=path, wf=port), freq_hz=_stream_freq(pings, port.stream), ground=True, bin_m=bin_m)


def _mosaic_one(args) -> int:
    """The mosaic of the one line ``args.file``, written to ``args.output`` (a prefix) or next to the file."""
    port, stbd, alt = _load_conditioned(args, args.file, bin_m=(args.pixel / 1.5 if getattr(args, "fast_gain", False) else None))
    print(f"stream {SN.display(port.stream)}: {port.n_pings} pings; altitude median {np.nanmedian(alt):.1f} m")
    with profiling.stage("navigation track"):
        track = _pitch(args, _build_track(args, port), port, stbd, alt)
    tiled = _use_tiled(args, port, track)
    with profiling.stage("build mosaic"):
        mos = (build_mosaic_tiled if tiled else build_mosaic)(port, stbd, track, pixel_m=args.pixel, max_range_m=args.max_range)
    h, w = mos.shape
    prefix = args.output or os.path.splitext(args.file)[0] + (f".{port.stream}" if args.stream else "") + ".mosaic"
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    with profiling.stage("write mosaic files"):
        outs = _write_mosaic_files(args, mos, prefix)
    with profiling.stage("write navigation files"):
        outs += _write_nav_outputs(args, port, track, prefix)
    cover = (mos.valid_cells() / max(h * w, 1) if tiled else np.isfinite(mos.data).mean()) * 100
    print(f"mosaic {w} x {h} px at {args.pixel:g} m ({w * args.pixel:.0f} x {h * args.pixel:.0f} m), {cover:.0f} % covered"
          + (", built and written tile by tile" if tiled else ""))
    print("wrote " + ", ".join(outs))
    return 0


def _expand_files(patterns: List[str]) -> List[str]:
    """The line files named on the command line: wildcards (``*.jsf``; Windows does not expand them for us) become the matching files, in
    name order; repeated files are used once; a name that is not a file is an error before any work starts."""
    import glob

    out: List[str] = []
    for pat in patterns:
        hits = sorted(glob.glob(pat)) if any(c in pat for c in "*?[") else [pat]
        if not hits:
            raise FileNotFoundError(f"no file matches {pat!r}")
        for h in hits:
            if not os.path.isfile(h):
                raise FileNotFoundError(f"not a file: {h}")
            if h not in out:
                out.append(h)
    return out


def _batch_prefix(args, path: str, out_dir: Optional[str]) -> str:
    """Output prefix of one line of a batch: ``<out_dir>/<name>[.<stream>].mosaic``, or next to the file when no folder is given."""
    base = os.path.splitext(os.path.basename(path))[0] + (f".{args.stream}" if args.stream else "") + ".mosaic"
    return os.path.join(out_dir, base) if out_dir else os.path.splitext(path)[0] + (f".{args.stream}" if args.stream else "") + ".mosaic"


def _plan_jobs(args, n_lines: int) -> "tuple[int, int]":
    """``(lines at the same time, tile threads per line)`` for a batch. ``--workers`` is the whole CPU budget (default: all cores, at most 16,
    for a batch); ``--jobs`` is how many lines run at once (default auto: half the budget, at most 2, at most the number of lines).
    Two, because one real line at 0.1 m peaked at about 3.4 GB: four at once would not fit in 16 GB."""
    budget = mosaic_mod._workers if args.workers else min(16, os.cpu_count() or 1)
    jobs = getattr(args, "jobs", None)
    if jobs in (None, "auto"):
        jobs = min(n_lines, 2, max(1, budget // 2))
    else:
        jobs = max(1, min(int(jobs), n_lines))
    return jobs, max(1, budget // jobs)


def _batch_worker(args, path: str, prefix: str, tile_workers: int, engine: str):
    """One line in its own process: its text output is captured and returned, an error is returned, not raised."""
    import contextlib
    import io
    import traceback

    buf = io.StringIO()
    try:
        mosaic_mod.set_workers(tile_workers)
        kernels.set_engine(engine)
        a = _copy_args(args)
        a.file, a.output = path, prefix
        with contextlib.redirect_stdout(buf):
            rc = _mosaic_one(a)
        return path, rc, buf.getvalue(), ""
    except (ValueError, FileNotFoundError, OSError) as e:
        return path, 2, buf.getvalue(), str(e)
    except SystemExit as e:  # the option helpers end a line with SystemExit("error: ..."); that must not end the batch
        return path, 2, buf.getvalue(), str(e.code if e.code not in (None, 0) else "stopped")
    except Exception:  # a bug in one line must not hide the other lines' results
        return path, 2, buf.getvalue(), traceback.format_exc(limit=3)


def _copy_args(args):
    import copy

    return copy.copy(args)


def _cmd_mosaic_batch(args, files: List[str]) -> int:
    """Several lines, one mosaic each (identical to running them one by one), several lines at the same time in separate processes."""
    out_dir = args.output
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plans = [(f, _batch_prefix(args, f, out_dir)) for f in files]
    seen: dict = {}
    for f, pre in plans:
        if pre in seen:
            raise ValueError(f"{seen[pre]} and {f} would both write {pre}.*; give them different folders or run them separately")
        seen[pre] = f
    jobs, tile_workers = _plan_jobs(args, len(files))
    print(f"{len(files)} lines, {jobs} at the same time, {tile_workers} tile thread(s) each")
    results = []
    if jobs == 1:  # one after the other in this process: also the way to get a profile of the stages of every line
        for f, pre in plans:
            print(f"\n== {os.path.basename(f)}")
            a = _copy_args(args)
            a.file, a.output = f, pre
            try:
                rc = _mosaic_one(a)
                results.append((f, rc, ""))
            except (ValueError, FileNotFoundError, OSError) as e:
                print(f"error: {e}")
                results.append((f, 2, str(e)))
            except SystemExit as e:  # one line's bad option must not stop the next lines
                msg = str(e.code if e.code not in (None, 0) else "stopped")
                print(msg if msg.startswith("error") else f"error: {msg}")
                results.append((f, 2, msg))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=jobs, mp_context=mp.get_context("spawn")) as ex:  # spawn: the same on Windows and elsewhere
            futs = [ex.submit(_batch_worker, args, f, pre, tile_workers, kernels._engine) for f, pre in plans]
            done = 0
            by_future = {fu: f for fu, (f, _pre) in zip(futs, plans)}
            for fu in as_completed(futs):
                try:
                    f, rc, text, err = fu.result()
                except Exception as e:  # a worker process that died (out of memory, killed) breaks the pool: report it, do not crash
                    f, rc, text = by_future[fu], 2, ""
                    err = (f"the worker process stopped ({type(e).__name__}); probably out of memory: try a lower --jobs "
                           "(--jobs 1 runs the lines one after the other)")
                done += 1
                print(f"\n== {os.path.basename(f)}  ({done}/{len(files)} done)")
                if text.strip():
                    print(text.rstrip())
                if err:
                    print(f"error: {err}")
                results.append((f, rc, err))
    bad = [f for f, rc, _ in results if rc]
    if bad:
        print(f"\n{len(bad)} of {len(files)} lines failed: " + ", ".join(os.path.basename(f) for f in bad))
        return 2
    print(f"\nall {len(files)} lines done")
    return 0


def cmd_mosaic(args) -> int:
    files = _expand_files(args.files)
    if len(files) == 1:
        args.file = files[0]
        return _mosaic_one(args)
    return _cmd_mosaic_batch(args, files)


def _merge_source(args, path: str, tiled: bool = False):
    """Read one file, build its mosaic on the common pixel grid and return it as a merge source (and the UTM zone).

    ``tiled``: build the line tile by tile and return a :class:`~sidescan.tiledmerge.TiledSource` (memory does not grow with the line);
    otherwise a dense :class:`~sidescan.merge.Source`."""
    import copy

    from . import merge as _merge
    from . import tiledmerge as _tm

    a = copy.copy(args)
    a.file = path
    name = os.path.basename(path)
    with profiling.stage(f"{name}: load and condition"):
        port, stbd, alt = _load_conditioned(args, path, bin_m=(args.pixel / 1.5 if getattr(args, "fast_gain", False) else None))
    print(f"{name}: stream {SN.display(port.stream)}, {port.n_pings} pings; altitude median {np.nanmedian(alt):.1f} m")
    with profiling.stage(f"{name}: navigation track"):
        track = _pitch(a, _build_track(a, port), port, stbd, alt)
    with profiling.stage(f"{name}: build mosaic"):
        if tiled:
            mos = build_mosaic_tiled(port, stbd, track, pixel_m=args.pixel, max_range_m=args.max_range)
            return _tm.source_from_tiled(name, mos, track), track.zone
        mos = build_mosaic(port, stbd, track, pixel_m=args.pixel, max_range_m=args.max_range)
    return _merge.source_from_mosaic(name, mos, track), track.zone


def cmd_merge(args) -> int:
    """Merge the mosaics of several lines into one seamless GeoTIFF."""
    from . import merge as _merge
    from . import palettes as _pal

    if len(args.files) < 1:
        raise SystemExit("error: give at least one file")
    ms = _merge.MergeSettings(gain_match=not args.no_gain_match, max_offset_db=args.match_max_db, sharpness=args.sharpness,
                              nadir_m=args.nadir_fade, far_fade=args.far_fade, edge_m=args.edge_fade)
    try:
        ms.validate()
    except ValueError as e:
        raise SystemExit(f"error: {e}") from None
    mode = getattr(args, "tiled", "auto")
    # dense merge: every line is a whole picture in memory and it refuses a block of over 300 million pixels; tile by tile has no such
    # limit and uses little memory. auto: tile by tile for more than one line at 0.5 m or finer, or whenever the block is large
    tiled = mode == "yes" or (mode == "auto" and (len(args.files) > 1 and args.pixel <= 0.5 or len(args.files) > 3))
    srcs = []
    for f in args.files:
        src, zone = _merge_source(args, f, tiled=tiled)
        if args.zone is None:
            args.zone = zone  # every later line is projected into the zone of the first
        srcs.append(src)
    from . import tiledmerge as _tm

    with profiling.stage("merge"):
        if tiled:
            mos, rep = _tm.merge_tiled(srcs, ms, say=print)
        else:
            mos, rep = _merge.merge_sources(srcs, ms, say=print)
    for line in _merge.describe(rep):
        print(line)
    prefix = args.output or os.path.join(os.path.dirname(os.path.abspath(args.files[0])), "merged.mosaic")
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    with profiling.stage("write mosaic files"):
        outs = _write_mosaic_files(args, mos, prefix)
    print("wrote " + ", ".join(outs))
    return 0


def cmd_navfilter(args) -> int:
    fmt = detect_format(args.file)
    kw = {"subsystems": "all"} if fmt == "jsf" and args.all else {}
    pings = list(read_trimmed(args.file, **kw))
    port, _ = build_waterfalls(pings, stream=args.stream, max_range_m=1.0)
    track = _build_track(args, port)
    prefix = args.output or os.path.splitext(args.file)[0] + ".navfilter"
    args.nav_csv = True
    args.nav_qc = args.nav_qc or track.nav is not None
    outs = _write_nav_outputs(args, port, track, prefix)
    print("wrote " + ", ".join(outs))
    return 0


def cmd_navcheck(args) -> int:
    """Heading and track check: is a fold caused by position jumps, the heading or the pitch? Optionally save the smoothing."""
    from . import navqc as nq

    fmt = detect_format(args.file)
    kw = {"subsystems": "all"} if fmt == "jsf" and args.all else {}
    pings = list(read_trimmed(args.file, **kw))
    port, stbd = build_waterfalls(pings, stream=args.stream, stride=args.stride, max_pings=args.max_pings)
    port, stbd, alt = condition(port, stbd, _condition_spec(args, default_egn=1500, path=args.file, wf=port), freq_hz=_stream_freq(pings, port.stream), ground=True)
    args.nav_smooth = "none"
    track = _build_track(args, port)
    pit = getattr(port, "pitch", None)
    gmax = float(max(port.range_m[-1], stbd.range_m[-1]))
    rng = args.range if args.range else min(100.0, 0.7 * gmax)
    print(f"\n{os.path.basename(args.file)}: {port.n_pings} pings, swath half-width {gmax:.0f} m, checked at {rng:g} m")
    for name, h in (("sonar heading in the ping headers", port.heading), ("heading used for the swaths", track.heading_deg)):
        st = nq.heading_stats(h)
        print(f"  {name}: mean {st['mean']:.1f}, spread {st['std']:.2f} deg, largest step {st['max_step']:.2f} deg, steps over 30 deg: {st['n_big_steps']}")
    if pit is not None:
        print(f"  pitch: {np.nanmin(pit):.1f} to {np.nanmax(pit):.1f} deg (std {np.nanstd(pit):.2f}); altitude median {np.nanmedian(alt):.1f} m")

    def report(sp):
        E, N = nq.smooth_track(track.time, track.E, track.N, sp)
        h = nq.smooth_heading(track.time, track.heading_deg, sp)
        use_pitch = pit is not None and getattr(args, "pitch", "off") != "off"
        return nq.fold_report(track.time, E, N, h, range_m=rng, pitch_deg=pit if use_pitch else None, altitude_m=alt if use_pitch else None)

    print("\n  smoothing sweep (heading filter, track filter in records -> ping pairs that fold, by cause)")
    for hs in (0, 15, 51, 101, 201):
        for ts in (0, hs):
            if ts == hs and hs == 0:
                continue
            r = report(nq.SmoothParams(heading_size=hs, track_size=ts))
            c = r.counts
            print(f"    heading {hs:4d}  track {ts:4d}: {r.n_folded:5d} of {r.n_pairs}  (position {c['position']}, heading {c['heading']}, pitch {c['pitch']})")
    sp = nq.SmoothParams(heading_size=args.head_filter, heading_unit=args.head_unit, heading_trim=args.head_trim,
                         track_size=args.track_filter, track_unit=args.track_unit, track_trim=args.track_trim)
    r = report(sp)
    print("\n  chosen (" + sp.describe() + "): " + r.summary())
    for t0, t1, cause, n in r.stretches[:12]:
        print(f"    {t0 - track.time[0]:7.1f} s .. {t1 - track.time[0]:7.1f} s  {n:4d} folded pairs, mostly {cause}")
    if args.write:
        out = nq.sidecar_path(args.file)
        if sp.is_empty:
            if os.path.exists(out):
                os.remove(out)
            print(f"no smoothing chosen; removed {out}" if not os.path.exists(out) else "")
        else:
            sp.save(out)
            print(f"wrote {out} - mosaic, merge and the GUI pick it up automatically")
    return 0


def _sbp_load(args):
    """The sub-bottom traces of a SEG-Y or JSF file (chosen by the extension), and a one-line description of the file."""
    from . import sbp as _sbp
    from . import segy as _segy

    ext = os.path.splitext(args.file)[1].lower()
    step = max(1, int(args.step))
    if ext in (".sgy", ".segy", ".seg"):
        with _segy.SegyFile(args.file) as sg:
            desc = sg.summary()
            lines = [ln.rstrip() for ln in sg.textual_header.splitlines() if ln.strip()][:6]
        tr = _sbp.read_segy(args.file, 0, args.max_traces, step)
        return tr, desc, lines
    if ext == ".jsf":
        tr = _sbp.read_jsf(args.file, subsystem=args.subsystem, channel=args.channel, step=step, max_pings=args.max_traces)
        return tr, f"{os.path.basename(args.file)}: JSF sub-bottom, subsystem {args.subsystem}", []
    raise ValueError(f"cannot tell the file type from the extension {ext!r}: use .sgy / .segy (SEG-Y) or .jsf")


def cmd_sbp(args) -> int:
    """Sub-bottom profiler line (SEG-Y or JSF): a summary, a seabed pick and a section picture."""
    from . import sbp as _sbp

    with profiling.stage("read"):
        tr, desc, text = _sbp_load(args)
    print(desc)
    for ln in text:
        print("  | " + ln)
    dt = np.median(tr.sample_interval_s) * 1e6
    print(f"{tr.n_traces} traces read, up to {tr.max_samples} samples, sample interval {dt:g} us, "
          f"delay {np.nanmin(tr.delay_s) * 1e3:.1f} to {np.nanmax(tr.delay_s) * 1e3:.1f} ms, trace length up to {np.nanmax(tr.end_s) * 1e3:.1f} ms two-way, "
          f"{'envelope' if tr.is_envelope else 'oscillating signal (the envelope is taken)'}")
    ok = np.isfinite(tr.x) & np.isfinite(tr.y)
    if ok.any():
        unit = "degrees" if tr.coord_kind == "geographic" else "m" if tr.coord_kind == "projected" else "?"
        print(f"position ({tr.coord_kind}): x {np.nanmin(tr.x):.6f} to {np.nanmax(tr.x):.6f}, y {np.nanmin(tr.y):.6f} to {np.nanmax(tr.y):.6f} {unit}, "
              f"{int(ok.sum())} of {tr.n_traces} traces have a position")
    else:
        print("position: none in the file")
    if np.isfinite(tr.time).any():
        print(f"time: {_iso(float(np.nanmin(tr.time)))} to {_iso(float(np.nanmax(tr.time)))}")
    if tr.water_depth_m is not None and np.isfinite(tr.water_depth_m).any():
        print(f"water depth recorded in the file: {np.nanmin(tr.water_depth_m):.1f} to {np.nanmax(tr.water_depth_m):.1f} m")
    if args.track_smooth is not None:
        _sbp.TRACK_SMOOTH_FIXES = max(0.0, float(args.track_smooth))
    dist_s = tr.along_track_m()
    if dist_s is not None:
        raw = _sbp.along_track_m(tr.x, tr.y, tr.coord_kind)
        msg = f"track length: {np.nanmax(dist_s):.0f} m"
        if _sbp.TRACK_SMOOTH_FIXES > 0:
            msg += f" (positions smoothed over {_sbp.TRACK_SMOOTH_FIXES:g} fixes; the raw positions add up to {np.nanmax(raw):.0f} m"
            msg += " - the difference is position jitter)" if np.nanmax(raw) > 1.2 * np.nanmax(dist_s) else ")"
        print(msg)
    prefix = args.output or os.path.splitext(args.file)[0] + ".sbp"
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    outs: List[str] = []
    pick = None
    with profiling.stage("seabed pick"):
        try:
            guide = None
            if args.guide == "altitude":
                guide = tr.aux.get("altitude_m")
                if guide is None or not np.isfinite(guide).any():
                    raise _sbp.SbpError("--guide altitude needs the sonar altitude in the file's pings; there is none here (use --min-ms / --max-ms)")
                print(f"seabed pick guided by the altitude in the pings, within {args.guide_width:g} m "
                      f"({int(np.isfinite(guide).sum())} of {tr.n_traces} traces have one)")
            pick = _sbp.pick_seabed(tr, min_twt_s=(args.min_ms / 1e3 if args.min_ms is not None else None),
                                    max_twt_s=(args.max_ms / 1e3 if args.max_ms is not None else None),
                                    guide_altitude_m=guide, guide_halfwidth_m=args.guide_width, velocity=args.velocity)
            d = pick.depth_m(args.velocity)
            fin = np.isfinite(d)
            print(f"seabed pick (first pass, velocity {args.velocity:g} m/s): {np.nanmin(pick.twt_s) * 1e3:.1f} to {np.nanmax(pick.twt_s) * 1e3:.1f} ms two-way, "
                  f"depth {np.nanmin(d):.1f} to {np.nanmax(d):.1f} m (median {np.nanmedian(d):.1f} m) on {int(fin.sum())} traces")
        except _sbp.SbpError as e:
            print(f"seabed pick skipped: {e}")
    if args.pick_csv and pick is not None:
        path = prefix + ".pick.csv"
        d = pick.depth_m(args.velocity)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            from . import sbpedit as _sbpedit

            sb = _sbpedit.seabed_depth_m(tr, pick.twt_s, args.velocity)
            w.writerow(["trace", "time_utc", "x", "y", "twt_ms", f"depth_m_at_{args.velocity:g}"] + ([] if sb is None else ["sensor_depth_m", "seabed_depth_m"]) + ["amplitude"])
            for i in range(tr.n_traces):
                row = [int(tr.trace_index[i]), _iso(float(tr.time[i])), f"{tr.x[i]:.8f}", f"{tr.y[i]:.8f}", f"{pick.twt_s[i] * 1e3:.3f}", f"{d[i]:.2f}"]
                if sb is not None:
                    row += [f"{tr.aux['sensor_depth_m'][i]:.2f}", f"{sb[i]:.2f}"]
                w.writerow(row + [f"{pick.amplitude[i]:.4g}"])
        outs.append(path)
    if not args.no_image:
        with profiling.stage("image"):
            gain = None if args.no_gain else {}
            img = _sbp.make_image(tr, domain=args.domain, velocity=args.velocity, gain=gain, agc_window_s=(args.agc_ms / 1e3 if args.agc_ms else None),
                                  dynamic_range_db=args.range_db, max_columns=args.max_columns, max_rows=1600)
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(13, 6))
            ax.imshow(img.image, cmap=args.cmap, aspect="auto", extent=img.extent, origin="upper", vmin=0, vmax=1, interpolation="nearest")
            if pick is not None:
                have_dist = img.distance_m is not None and np.isfinite(img.distance_m).any()
                xs = img.distance_m if have_dist else img.trace_pos
                ys = np.interp(img.trace_pos, np.arange(tr.n_traces), img.overlay(pick))
                ax.plot(xs, ys, color="red", lw=0.8, label="seabed pick (first pass)")
                ax.legend(loc="lower right")
            ax.set_xlabel("distance along the line (m)" if img.distance_m is not None and np.isfinite(img.distance_m).any() else "trace number")
            ax.set_ylabel("two-way time (s)" if img.domain == "time" else f"depth (m) at {args.velocity:g} m/s")
            ax.set_title(os.path.basename(args.file))
            fig.tight_layout()
            path = prefix + ".png"
            fig.savefig(path, dpi=110)
            plt.close(fig)
            outs.append(path)
    if args.export_segy:
        n = _sbp.to_segy(tr, args.export_segy)
        outs.append(f"{args.export_segy} ({n} traces)")
    if outs:
        print("wrote " + ", ".join(outs))
    return 0


def cmd_gui(args) -> int:
    from .gui import launch

    return launch(args.path)


def cmd_sbpgui(args) -> int:
    """The sub-bottom window (needs PySide6): look at a line and correct the seabed pick by hand."""
    try:
        import PySide6  # noqa: F401
    except ImportError:
        print("The sub-bottom window needs PySide6. Install it with:  python -m pip install PySide6", file=sys.stderr)
        return 2
    kw = dict(velocity=args.velocity, subsystem=args.subsystem, step=max(1, int(args.step)), max_traces=args.max_traces)
    if args.selftest:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # no window appears (Windows prints harmless font warnings; it passed there)
        import faulthandler

        faulthandler.enable()  # a crash inside Qt prints where it happened
        print("self-test: reading the line and opening the window (no window appears; the font warnings are harmless) ...", flush=True)
        from . import sbpqt

        png = args.selftest_png
        ok, lines = sbpqt.selftest(args.file, png=png, **kw)
        print("\n".join(lines))
        print(f"picture of the window: {os.path.abspath(png)}" if png and os.path.isfile(png) else "no picture was written")
        print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
        return 0 if ok else 1
    from . import sbpqt

    return sbpqt.launch(args.file, **kw)


def cmd_nav(args) -> int:
    fmt = detect_format(args.file)
    seen = set()
    n = 0
    out = args.output or os.path.splitext(args.file)[0] + ".nav.csv"
    nt = nc = None
    if fmt == "jsf":
        from . import jsf as _jsf

        nt, nc = _jsf.read_nmea_course(args.file)
        if nt.size == 0:
            nt = None
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stream", "ping_number", "time_utc", "lat", "lon", "x_m", "y_m", "heading_deg",
                    "pitch_deg", "roll_deg", "altitude_m", "depth_m", "layback_m"] + (["nmea_course_deg"] if nt is not None else []))
        for p in read_pings(args.file):
            key = (p.stream, p.ping_number, p.time)
            if key in seen:
                continue
            seen.add(key)
            w.writerow([p.stream, p.ping_number, _iso(p.time)] + ["" if v is None else f"{v:.7f}" if i < 2 else f"{v:.3f}"
                       for i, v in enumerate([p.lat, p.lon, p.x, p.y, p.heading_deg, p.pitch_deg, p.roll_deg,
                                              p.altitude_m, p.depth_m, p.layback_m])]
                       + ([f"{nc[max(0, int(np.searchsorted(nt, p.time + 0.5, side='right')) - 1)]:.1f}"] if nt is not None else []))
            n += 1
    print(f"wrote {n} rows to {out}  ({fmt.upper()}; positions are as recorded in the ping headers"
          + ("; nmea_course_deg = RMC/VTG course, as SonarWiz's NMEA Heading)" if nt is not None else ")"))
    return 0


def _print_profile(args, prof) -> None:
    """The ``--profile`` table (and, with ``--profile-detail``, the slowest functions), printed and saved to sidescan_profile.txt."""
    text = profiling.report(" ".join(sys.argv[1:]) if sys.argv[1:] else args.cmd)
    if prof is not None:
        import io
        import pstats

        buf = io.StringIO()
        pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(30)
        text += "\n\nslowest functions (cumulative):\n" + buf.getvalue()
    print("\n" + text)
    try:
        with open("sidescan_profile.txt", "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print("profile saved to sidescan_profile.txt")
    except OSError as e:  # pragma: no cover
        print(f"could not save sidescan_profile.txt: {e}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="sidescan", description="Read and process JSF / XTF side scan sonar data.")
    ap.add_argument("-v", "--verbose", action="store_true", help="show parser warnings")
    ap.add_argument("--engine", choices=("numpy", "numba", "auto"), default=None,
                    help="mosaic inner loop: numpy (default), numba (compiled; needs the numba package) or auto (numba if installed). "
                         "The result is the same; before the compiled loop is trusted, compare the GeoTIFF with the numpy one")
    ap.add_argument("--nav-numba", action="store_true",
                    help="with --engine numba/auto: also run the navigation smoother compiled (saves a few seconds, but the track then differs from the "
                         "NumPy one in its last digits and a few pixels of the mosaic can change). Off by default, so that numba gives the same mosaic")
    ap.add_argument("--workers", default=None, metavar="N",
                    help="build this many mosaic tiles at the same time (a number, or auto = the CPU cores; default 1). The result is the "
                         "same; it only helps for long lines, which are built tile by tile")
    ap.add_argument("--zlib-level", type=int, default=None, metavar="N",
                    help="GeoTIFF compression level 1 to 9: 1 writes fastest and makes larger files, 9 slowest and smallest. The pixels are the same at "
                         "every level. Default: the library's own. On a big mosaic the writing is a large part of the time: try --zlib-level 1")
    ap.add_argument("--profile", action="store_true",
                    help="time the stages of the command (read, gain, mosaic, write) and the peak memory; the table is printed and saved "
                         "to sidescan_profile.txt (put it before the command: sidescan --profile mosaic ...)")
    ap.add_argument("--profile-detail", action="store_true",
                    help="like --profile, plus the 30 slowest functions (Python's cProfile; makes the run somewhat slower)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("convert", help="store a JSF/XTF file as a lossless compressed project container (.ssd), original untouched")
    p.add_argument("file")
    p.add_argument("-o", "--output", help="container to write (default: next to the file, extension .ssd)")
    p.add_argument("--level", type=int, default=3, help="zlib level 1 (fast) .. 9 (smallest), default 3")
    p.add_argument("--no-verify", action="store_true", help="skip reading the container back to compare it with the original")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("restore", help="write the original JSF/XTF file back from a container, bit for bit")
    p.add_argument("file")
    p.add_argument("-o", "--output")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_restore)

    p = sub.add_parser("contacts", help="export the contacts of one or more lines (picked in the GUI): CSV, GeoJSON, KML, Shapefile or a PDF report")
    p.add_argument("files", nargs="+", help="the side scan files (their .contacts.json sidecars are read)")
    p.add_argument("--format", choices=("csv", "geojson", "kml", "shp", "pdf"), default="csv")
    p.add_argument("-o", "--output", help="output file (default: contacts.<ext> in the current folder)")
    p.add_argument("--title", default="Side scan sonar contacts", help="PDF report title")
    p.add_argument("--columns", help="fields and their order for CSV / GeoJSON / the PDF table, e.g. name,class,lat,lon,length_m,width_m,height_m")
    p.add_argument("--template", help="a contact output template saved in Contacts > Contact Preferences and Settings")
    p.add_argument("--decimals", choices=("1", "2"), help="places of the measurement values (length, width, height, ...); default: the setting of the Contact Preferences")
    p.set_defaults(func=cmd_contacts)

    p = sub.add_parser("trim", help="keep only part of a line, or cut a part out (saved beside the file as <file>.trim.json; nothing is deleted)")
    p.add_argument("file")
    p.add_argument("--keep", action="append", metavar="RANGE", help="ping range to keep, e.g. 1200-5400 or 01:20:00-01:41:30 (UTC); repeat for several; replaces the old trim")
    p.add_argument("--cut", action="append", metavar="RANGE", help="ping range to remove from what is kept now (a turn, a dropout); repeat for several")
    p.add_argument("--clear", action="store_true", help="remove the trim: the whole line again")
    p.set_defaults(func=cmd_trim)

    p = sub.add_parser("split", help="write the parts of a line, cut before each given ping or time, as separate files (<name>_part1.jsf, ...)")
    p.add_argument("file")
    p.add_argument("--at", nargs="+", required=True, metavar="PING|HH:MM:SS", help="where to cut: the part starts at this ping / time")
    p.add_argument("-o", "--output", metavar="DIR", help="folder for the new files (default: beside the original)")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("join", help="join the parts of a line (files the acquisition software split by size or time) into one file")
    p.add_argument("files", nargs="+", help="the part files, or a folder with them (they are joined in the order of their ping times)")
    p.add_argument("--auto", action="store_true", help="find the parts by name (L300.001.jsf, L300.002.jsf, ...) and join each group")
    p.add_argument("-o", "--output", help="output file (default: <common name>_joined.jsf beside the first part)")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_join)

    p = sub.add_parser("info", help="summarise a file")
    p.add_argument("file")
    p.add_argument("--all", action="store_true", help="JSF: include non side scan subsystems")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("waterfall", help="render a waterfall PNG")
    p.add_argument("file")
    p.add_argument("-o", "--output")
    p.add_argument("--stream", help="LF / HF (JSF sub20 / sub21), or a stream name such as f100 / f400 (XTF); default: most pings")
    p.add_argument("--ground", action="store_true", help="bottom-pick and correct slant range to ground range")
    p.add_argument("--egn", type=int, default=None, metavar="PINGS", help="empirical gain normalisation window (pings); 0 = off (0 = whole line with --gain-method egn)")
    p.add_argument("--ping-eq", type=int, default=0, metavar="PINGS", help="remove ping-to-ping gain stripes (running-median window, pings); 0 = off")
    p.add_argument("--destripe", type=int, default=0, metavar="PINGS", help="remove range-dependent ping-to-ping stripes: running-median window in pings (0 = off; default off here, on for the mosaic command)")
    p.add_argument("--stride", type=int, default=1, help="keep every Nth ping")
    p.add_argument("--max-pings", type=int)
    p.add_argument("--max-range", type=float, help="limit range per side (m)")
    p.add_argument("--clip", type=float, nargs=2, default=(1.0, 99.0), metavar=("LO", "HI"), help="display percentiles")
    p.add_argument("--linear", action="store_true", help="linear amplitude instead of dB")
    p.add_argument("--invert", action="store_true")
    p.add_argument("--cmap", default="gray", help="matplotlib colormap name (default gray)")
    p.add_argument("--annotate", action="store_true", help="matplotlib figure with axes")
    p.add_argument("--all", action="store_true", help="JSF: include non side scan subsystems")
    _add_gain_args(p)
    p.set_defaults(func=cmd_waterfall)

    p = sub.add_parser("mosaic", help="geo-referenced single-line mosaic (UTM GeoTIFF); give several lines for one mosaic each, run in parallel")
    p.add_argument("files", nargs="+", metavar="file",
                   help="the line file; or several files (wildcards such as *.jsf work on Windows too): one mosaic per line, several at the same time")
    p.add_argument("-o", "--output", help="output prefix (default: <file>.mosaic); with several lines: the output FOLDER (default: next to each file)")
    p.add_argument("--jobs", default=None, metavar="N",
                   help="several lines: how many run at the same time, each in its own process (default auto = half of --workers, at most 2; "
                        "1 = one after the other). --workers is then the whole CPU budget, shared by the lines. More lines at once need more memory")
    p.add_argument("--stream", help="LF / HF (JSF sub20 / sub21), or a stream name such as f125 / f410 (XTF); default: most pings")
    p.add_argument("--pixel", type=float, default=0.1, help="pixel size in metres (default 0.1)")
    p.add_argument("--fast-gain", action="store_true",
                   help="average the range bins to the mosaic cell BEFORE the stripe and gain steps (as the quick-look map does): they then work on "
                        "fewer bins, which is several times faster. The picture is almost, not exactly, the same as without it")
    p.add_argument("--max-range", type=float, help="limit ground range per side (m)")
    p.add_argument("--ping-eq", type=int, default=31, metavar="PINGS", help="ping gain equalisation window (0 = off; default 31)")
    p.add_argument("--destripe", type=int, default=61, metavar="PINGS", help="remove range-dependent ping-to-ping stripes: running-median window in pings (0 = off; default 61)")
    p.add_argument("--egn", type=int, default=None, metavar="PINGS", help="empirical gain normalisation window (default 1500; 0 = off, or the whole line with --gain-method egn)")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-pings", type=int)
    p.add_argument("--clip", type=float, nargs=2, default=(1.0, 99.0), metavar=("LO", "HI"))
    p.add_argument("--invert", action="store_true")
    p.add_argument("--float", action="store_true", help="also write a float32 linear-amplitude GeoTIFF")
    p.add_argument("--png", action="store_true", help="also write a PNG preview (a PNG is one whole picture: with --tiled it is the one thing that is not tile by tile)")
    p.add_argument("--load-all", action="store_true",
                   help="read every ping into memory first (the old way) instead of in blocks; the result is the same, it only needs much more memory")
    p.add_argument("--tiled", choices=("auto", "yes", "no"), default="auto",
                   help="build the mosaic and write the GeoTIFFs tile by tile, so memory does not grow with the picture (identical pixels). "
                        "auto (default): tile by tile when the line's box is over about 50 million pixels")
    p.add_argument("--all", action="store_true", help="JSF: include non side scan subsystems")
    _add_style_args(p, tone=True)
    _add_gain_args(p)
    _add_nav_args(p)
    p.set_defaults(func=cmd_mosaic)

    p = sub.add_parser("sbp", help="sub-bottom profiler line (SEG-Y or JSF): summary, first-pass seabed pick, section picture")
    p.add_argument("file", help=".sgy / .segy (SEG-Y) or .jsf (sub-bottom subsystem)")
    p.add_argument("-o", "--output", help="output prefix (default: <file>.sbp)")
    p.add_argument("--subsystem", type=int, default=0, help="JSF: the sub-bottom subsystem (default 0)")
    p.add_argument("--channel", type=int, default=None, help="JSF: one channel only")
    p.add_argument("--step", type=int, default=1, help="read every N-th trace (long lines)")
    p.add_argument("--max-traces", type=int, default=None, help="read only the first N traces")
    p.add_argument("--velocity", type=float, default=1500.0, help="sound velocity for depths, m/s (default 1500)")
    p.add_argument("--domain", choices=("time", "depth"), default="time", help="picture rows: two-way time (default) or depth")
    p.add_argument("--no-gain", action="store_true", help="no time-varying gain in the picture")
    p.add_argument("--agc", dest="agc_ms", type=float, default=None, metavar="MS", help="automatic gain control window in ms (default off)")
    p.add_argument("--range-db", type=float, default=45.0, help="dynamic range of the picture in dB (default 45)")
    p.add_argument("--min-ms", type=float, default=None, help="seabed pick: earliest two-way time, ms (skip the direct pulse)")
    p.add_argument("--max-ms", type=float, default=None, help="seabed pick: latest two-way time, ms (skip the multiples)")
    p.add_argument("--track-smooth", type=float, default=None, metavar="FIXES",
                   help="the distance along the line is worked out from the positions smoothed over this many position fixes (default 15; 0 = the raw "
                        "positions). A noisy fix (USBL) otherwise adds its jitter to the distance and the picture comes out several times too long")
    p.add_argument("--guide", choices=("none", "altitude"), default="none",
                   help="seabed pick: altitude = keep the pick near the sonar altitude recorded in each ping (JSF), so it cannot jump to a stronger "
                        "reflector below the seabed; none (default) = the strongest continuous reflector")
    p.add_argument("--guide-width", type=float, default=3.0, metavar="M",
                   help="with --guide altitude: how far from the recorded altitude the pick may go, metres (default 3)")
    p.add_argument("--max-columns", type=int, default=4000, help="average traces so the picture is at most this wide (default 4000)")
    p.add_argument("--cmap", default="gray_r", help="matplotlib colour map of the picture (default gray_r)")
    p.add_argument("--pick-csv", action="store_true", help="also write the seabed pick as a CSV")
    p.add_argument("--no-image", action="store_true", help="no picture, summary and pick only")
    p.add_argument("--export-segy", metavar="FILE", help="also write the traces as a SEG-Y file (for example to convert a JSF)")
    p.set_defaults(func=cmd_sbp)

    p = sub.add_parser("merge", help="merge several lines into one seamless mosaic (gain matching + blended overlaps)")
    p.add_argument("files", nargs="+", help="the line files, in any order")
    p.add_argument("-o", "--output", help="output prefix (default: merged.mosaic next to the first file)")
    p.add_argument("--stream", help="LF / HF (JSF sub20 / sub21), or a stream name such as f125 / f410 (XTF); default: most pings")
    p.add_argument("--pixel", type=float, default=0.5, help="pixel size in metres (default 0.5)")
    p.add_argument("--max-range", type=float, help="limit ground range per side (m)")
    p.add_argument("--ping-eq", type=int, default=31, metavar="PINGS", help="ping gain equalisation window (0 = off; default 31)")
    p.add_argument("--destripe", type=int, default=61, metavar="PINGS", help="destripe window in pings (0 = off; default 61)")
    p.add_argument("--egn", type=int, default=None, metavar="PINGS", help="empirical gain normalisation window (default 1500)")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-pings", type=int)
    p.add_argument("--all", action="store_true", help="JSF: include non side scan subsystems")
    g = p.add_argument_group("merging")
    g.add_argument("--no-gain-match", action="store_true", help="do not match the brightness of the lines to each other")
    g.add_argument("--match-max-db", type=float, default=6.0, help="largest gain correction per line, dB (default 6)")
    g.add_argument("--sharpness", type=float, default=3.0,
                   help="how strongly the better line wins in an overlap: 1 = feather everything, 3 = default, 8 = nearly a hard seam")
    g.add_argument("--nadir-fade", type=float, default=10.0, metavar="M", help="ground range over which the nadir strip fades in (default 10 m)")
    g.add_argument("--far-fade", type=float, default=1.0, help="0 = range does not matter, 1 = prefer the near range (default)")
    g.add_argument("--edge-fade", type=float, default=3.0, metavar="M", help="soft edge at the ends of a line and the swath border (default 3 m)")
    g = p.add_argument_group("picture")
    g.add_argument("--clip", type=float, nargs=2, default=(1.0, 99.0), metavar=("LO", "HI"),
                   help="percentiles of the data that become black and white (0.05 99.5 keeps shadows grey, a softer look)")
    g.add_argument("--range", type=float, nargs=2, metavar=("MIN_DB", "MAX_DB"), help="black and white levels in dB instead of --clip")
    g.add_argument("--gamma", type=float, default=1.0, help="above 1 brightens, below 1 darkens")
    g.add_argument("--invert", action="store_true")
    g.add_argument("--palette", help="also write <prefix>.rgba.tif painted with this palette (see the GUI's Colour scale list)")
    g.add_argument("--banded", action="store_true", help="with --palette: banded instead of smooth colours")
    g.add_argument("--linear", action="store_true", help="grey steps proportional to the amplitude (as SonarWiz) instead of to the dB; --range stays in dB")
    g.add_argument("--float", action="store_true", help="also write a float32 linear-amplitude GeoTIFF")
    g.add_argument("--png", action="store_true", help="also write a PNG")
    p.add_argument("--load-all", action="store_true", help="read every ping into memory first (the old way); the result is the same, it needs much more memory")
    p.add_argument("--fast-gain", action="store_true", help="work out the gain on the pixel grid instead of the full ping resolution (faster; as in mosaic)")
    p.add_argument("--tiled", choices=("auto", "yes", "no"), default="auto",
                   help="build every line and merge tile by tile, so memory does not grow with the block and there is no size limit. "
                        "auto (default): tile by tile for several lines at 0.5 m or finer; 'no' is the old dense merge")
    _add_style_args(p, tone=False)
    _add_gain_args(p)
    _add_nav_args(p)
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("navcheck", help="heading and track check: fold report (position / heading / pitch) and heading/track smoothing")
    p.add_argument("file")
    p.add_argument("--stream", help="LF / HF (JSF sub20 / sub21), or a stream name such as f125 / f410 (XTF); default: most pings")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max-pings", type=int)
    p.add_argument("--all", action="store_true", help="JSF: include non side scan subsystems")
    p.add_argument("--range", type=float, default=0.0, metavar="M", help="check the swath edge at this range from the fish (default min(100, 70 %% of the swath))")
    p.add_argument("--head-filter", type=float, default=0.0, metavar="SIZE", help="heading smoothing window (0 = none)")
    p.add_argument("--head-unit", choices=("records", "seconds"), default="records")
    p.add_argument("--head-trim", type=float, default=0.0, metavar="0..1", help="outlier trim for the heading window: 0 = mean, 1 = median")
    p.add_argument("--track-filter", type=float, default=0.0, metavar="SIZE", help="track smoothing window (0 = none)")
    p.add_argument("--track-unit", choices=("records", "seconds"), default="records")
    p.add_argument("--track-trim", type=float, default=0.0, metavar="0..1")
    p.add_argument("--write", action="store_true", help="save the chosen smoothing next to the file (<file>.navsmooth.json)")
    p.add_argument("--ping-eq", type=int, default=31, metavar="PINGS", help=argparse.SUPPRESS)
    p.add_argument("--destripe", type=int, default=61, metavar="PINGS", help=argparse.SUPPRESS)
    p.add_argument("--egn", type=int, default=None, metavar="PINGS", help=argparse.SUPPRESS)
    _add_gain_args(p)
    _add_nav_args(p)
    p.set_defaults(func=cmd_navcheck)

    p = sub.add_parser("navfilter", help="filter the navigation only: CSV (lat/lon) + QC plot, no mosaic")
    p.add_argument("file")
    p.add_argument("-o", "--output", help="output prefix (default: <file>.navfilter)")
    p.add_argument("--stream", help="LF / HF (JSF sub20 / sub21), or a stream name such as f125 / f410 (XTF); default: most pings")
    p.add_argument("--all", action="store_true", help="JSF: include non side scan subsystems")
    _add_nav_args(p)
    p.set_defaults(func=cmd_navfilter)

    p = sub.add_parser("nav", help="export per-ping navigation to CSV")
    p.add_argument("file")
    p.add_argument("-o", "--output")
    p.set_defaults(func=cmd_nav)

    p = sub.add_parser("gui", help="open the desktop window (browse a folder, pick a file, run, preview)")
    p.add_argument("path", nargs="?", help="optional folder or file to open at start")
    p.set_defaults(func=cmd_gui)

    p = sub.add_parser("sbpgui", help="sub-bottom window: see a line (JSF or SEG-Y) and correct the seabed pick by hand (needs PySide6)")
    p.add_argument("file", nargs="?", help=".jsf / .sgy / .segy line to open at start")
    p.add_argument("--subsystem", type=int, default=0, help="JSF: the sub-bottom subsystem (default 0)")
    p.add_argument("--step", type=int, default=1, help="read every N-th trace (long lines)")
    p.add_argument("--max-traces", type=int, default=None, help="read only the first N traces")
    p.add_argument("--velocity", type=float, default=1500.0, help="sound velocity for depths, m/s (default 1500)")
    p.add_argument("--selftest", action="store_true", help="open the window without showing it, drive it with the mouse, print what worked, and exit")
    p.add_argument("--selftest-png", default="sbpgui_selftest.png", metavar="FILE", help="with --selftest: where to write a picture of the window")
    p.set_defaults(func=cmd_sbpgui)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.verbose else logging.ERROR, format="%(levelname)s %(message)s")
    if args.workers:
        try:
            mosaic_mod.set_workers(args.workers)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if args.zlib_level is not None:
        try:
            from . import exporter as _exporter

            _exporter.set_zlib_level(args.zlib_level)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if args.nav_numba:
        kernels.set_nav_numba(True)
    if args.engine:
        try:
            kernels.set_engine(args.engine)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    prof = None
    if args.profile or args.profile_detail:
        profiling.enable()
        if args.profile_detail:
            import cProfile

            prof = cProfile.Profile()
    try:
        if prof is not None:
            prof.enable()
        try:
            return args.func(args)
        finally:
            if prof is not None:
                prof.disable()
            if profiling.enabled():
                _print_profile(args, prof)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
