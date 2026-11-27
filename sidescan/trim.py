"""Trim and split survey lines.

A line recorded across a turn, or with the fish still being lowered, rarely is all usable. Two operations:

* **Trim** is non-destructive. The ping ranges to keep are saved beside the data file (``<file>.trim.json``) and
  every reader in the toolkit (viewer, waterfall, mosaic, contacts, CLI) then sees only those pings. Delete the
  sidecar, or ``trim --clear``, and the whole file is back. Several ranges can be kept (the gap between them is cut
  out). Ranges are ping numbers, inclusive; this assumes the sonar numbers its subsystems together, as the Edgetech
  4200 series does (checked on the B4 L300 / L150 files: the 300 and 600 kHz pings carry the same numbers).
* **Split** is destructive in the sense that it writes new files: the raw messages (pings, NMEA, attitude, ...) of
  each part are copied unchanged into ``<name>_part1.jsf``, ``_part2``, ... so each part is a line of its own in
  this toolkit and in any other software. The original is left alone.

Messages that carry no ping number (NMEA and so on) follow the ping that precedes them; those before the first ping
go with the first part.
"""
from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np

SIDECAR_SUFFIX = ".trim.json"
VERSION = 1


class TrimError(ValueError):
    """A trim / split request that makes no sense (empty range, unknown file...)."""


def sidecar_path(line_path) -> str:
    return str(line_path) + SIDECAR_SUFFIX


def _merge(ranges: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for a, b in sorted((int(min(a, b)), int(max(a, b))) for a, b in ranges):
        if out and a <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


@dataclass
class TrimSet:
    """The ping ranges (inclusive ping numbers) kept from a line."""

    keep: List[Tuple[int, int]] = field(default_factory=list)
    note: str = ""

    def __post_init__(self):
        self.keep = _merge(self.keep)

    @property
    def is_empty(self) -> bool:
        return not self.keep

    def mask(self, ping_number) -> np.ndarray:
        """Boolean array: which of ``ping_number`` lie in a kept range."""
        pn = np.asarray(ping_number)
        ok = np.zeros(pn.shape, bool)
        for a, b in self.keep:
            ok |= (pn >= a) & (pn <= b)
        return ok

    def accepts(self, ping_number: int) -> bool:
        return any(a <= ping_number <= b for a, b in self.keep)

    def add_keep(self, first: int, last: int) -> None:
        self.keep = _merge(self.keep + [(first, last)])

    def cut(self, first: int, last: int, span: Tuple[int, int]) -> None:
        """Remove pings ``first..last`` from what is kept (``span`` = first and last ping of the file, used when
        nothing was trimmed yet, i.e. the whole line is kept)."""
        first, last = int(min(first, last)), int(max(first, last))
        base = self.keep or [(int(span[0]), int(span[1]))]
        out: List[Tuple[int, int]] = []
        for a, b in base:
            if b < first or a > last:
                out.append((a, b))
                continue
            if a < first:
                out.append((a, first - 1))
            if b > last:
                out.append((last + 1, b))
        if not out:
            raise TrimError("that would remove every ping of the line")
        self.keep = _merge(out)

    def describe(self) -> str:
        if not self.keep:
            return "no trim (whole line)"
        return "keep pings " + ", ".join(f"{a}-{b}" for a, b in self.keep)

    def to_json(self) -> dict:
        return {"version": VERSION, "keep": [[a, b] for a, b in self.keep], "note": self.note}

    @classmethod
    def from_json(cls, d: dict) -> "TrimSet":
        try:
            return cls([(int(a), int(b)) for a, b in d.get("keep", [])], str(d.get("note", "")))
        except (TypeError, ValueError) as e:
            raise TrimError(f"unreadable trim file: {e}") from e


def load_for(path) -> Optional[TrimSet]:
    """The saved trim of ``path`` (None when there is none, or it is empty)."""
    f = sidecar_path(path)
    if not os.path.exists(f):
        return None
    try:
        with open(f) as fh:
            ts = TrimSet.from_json(json.load(fh))
    except (OSError, json.JSONDecodeError) as e:
        raise TrimError(f"cannot read {f}: {e}") from e
    return None if ts.is_empty else ts


def save_for(path, ts: Optional[TrimSet]) -> str:
    """Write the trim next to ``path``; an empty trim removes the sidecar."""
    f = sidecar_path(path)
    if ts is None or ts.is_empty:
        if os.path.exists(f):
            os.remove(f)
        return f
    tmp = f + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(ts.to_json(), fh)
    os.replace(tmp, f)
    return f


def clear(path) -> bool:
    """Remove the trim; True if there was one."""
    had = os.path.exists(sidecar_path(path))
    save_for(path, None)
    return had


# ----------------------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------------------
def read_pings(path, *, trim: bool = True, **kw) -> Iterator:
    """:func:`sidescan.read_pings` that honours the line's trim file (``trim=False``: the whole file)."""
    from . import read_pings as _read

    ts = load_for(path) if trim else None
    if ts is None:
        yield from _read(path, **kw)
        return
    for p in _read(path, **kw):
        if ts.accepts(p.ping_number):
            yield p


@dataclass
class LineSpan:
    """What a file holds: ping range (whole file, ignoring any trim), time range and ping count of the main stream."""

    first: int
    last: int
    n_pings: int
    t0: float
    t1: float
    pings: np.ndarray  # ping numbers, in file order
    times: np.ndarray  # their times (NaN if unknown)


def scan_span(path, stream: Optional[str] = None) -> LineSpan:
    """Ping numbers and times of the port channel of one stream (default: the first stream found) of the whole file."""
    from . import read_pings as _read

    pn: List[int] = []
    tt: List[float] = []
    for p in _read(path):
        if p.side != "port":
            continue
        if stream is None:
            stream = p.stream
        if p.stream != stream:
            continue
        pn.append(p.ping_number)
        tt.append(p.time)
    if not pn:
        raise TrimError("no side scan pings in the file")
    a = np.asarray(pn, np.int64)
    t = np.asarray(tt, float)
    ok = np.isfinite(t)
    return LineSpan(int(a.min()), int(a.max()), int(a.size), float(t[ok].min()) if ok.any() else float("nan"),
                    float(t[ok].max()) if ok.any() else float("nan"), a, t)


def ping_at_time(span: LineSpan, epoch: float) -> int:
    """The ping of the line nearest in time to ``epoch``."""
    ok = np.isfinite(span.times)
    if not ok.any():
        raise TrimError("the file has no ping times")
    i = int(np.argmin(np.abs(np.where(ok, span.times, np.inf) - epoch)))
    return int(span.pings[i])


def parse_cut(text: str, span: LineSpan) -> int:
    """A cut position from the user: a ping number (``12345``), or a time of day ``HH:MM[:SS]`` (UTC, on the day of the line)."""
    s = str(text).strip()
    if ":" not in s:
        try:
            v = int(float(s))
        except ValueError as e:
            raise TrimError(f"not a ping number or a time: {text!r}") from e
        return v
    import calendar
    import datetime as _dt

    if not np.isfinite(span.t0):
        raise TrimError("the file has no ping times, give ping numbers")
    parts = s.split(":")
    try:
        h, m = int(parts[0]), int(parts[1])
        sec = float(parts[2]) if len(parts) > 2 else 0.0
    except (ValueError, IndexError) as e:
        raise TrimError(f"not a time of day (HH:MM:SS): {text!r}") from e
    day0 = _dt.datetime.fromtimestamp(span.t0, _dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    cands = [calendar.timegm((day0 + _dt.timedelta(days=d)).timetuple()) + h * 3600 + m * 60 + sec for d in (0, 1)]
    t = min(cands, key=lambda c: abs(c - (span.t0 + span.t1) / 2.0))
    return ping_at_time(span, t)


def parse_range(text: str, span: LineSpan) -> Tuple[int, int]:
    """``first-last`` (pings or times), e.g. ``1200-5400``, ``01:20:00-01:41:30``; an open end uses the line's own."""
    s = str(text).strip()
    for sep in ("..", "-", " to "):
        if sep in s and not (sep == "-" and s.count("-") != 1):
            a, b = s.split(sep, 1)
            break
    else:
        raise TrimError(f"a range looks like 1200-5400 or 01:20:00-01:41:30, got {text!r}")
    first = span.first if not a.strip() else parse_cut(a, span)
    last = span.last if not b.strip() else parse_cut(b, span)
    if first > last:
        first, last = last, first
    return first, last


# ----------------------------------------------------------------------------------------
# split
# ----------------------------------------------------------------------------------------
def split_ranges(first: int, last: int, cuts: Sequence[int]) -> List[Tuple[int, int]]:
    """Parts of ``first..last`` when cut *before* each ping in ``cuts`` (cuts outside the line are ignored)."""
    inside = sorted({int(c) for c in cuts if first < int(c) <= last})
    if not inside:
        raise TrimError("no cut lies inside the line")
    edges = [first] + inside + [last + 1]
    return [(edges[i], edges[i + 1] - 1) for i in range(len(edges) - 1)]


def part_names(path, n: int, out_dir: Optional[str] = None) -> List[str]:
    base, ext = os.path.splitext(os.path.basename(str(path)))
    d = out_dir or os.path.dirname(os.path.abspath(str(path)))
    return [os.path.join(d, f"{base}_part{i + 1}{ext}") for i in range(n)]


def _segment_of(ping: int, ranges: Sequence[Tuple[int, int]]) -> Optional[int]:
    for i, (a, b) in enumerate(ranges):
        if a <= ping <= b:
            return i
    return None


def split_file(path, cuts: Sequence[int], out_dir: Optional[str] = None, overwrite: bool = False) -> List[str]:
    """Write one file per part of the line, cut before each ping number in ``cuts``. Returns the new paths.

    The original line's trim (if any) is not applied: this splits the file as recorded."""
    from . import detect_format

    fmt = detect_format(path)
    span = scan_span(path)
    ranges = split_ranges(span.first, span.last, cuts)
    outs = part_names(path, len(ranges), out_dir)
    if not overwrite:
        for o in outs:
            if os.path.exists(o):
                raise TrimError(f"{o} exists already (pass overwrite to replace it)")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fhs = [open(o + ".part", "wb") for o in outs]
    try:
        if fmt == "jsf":
            counts = _split_jsf(path, ranges, fhs)
        else:
            counts = _split_xtf(path, ranges, fhs)
    except BaseException:
        for f in fhs:
            f.close()
        for o in outs:
            if os.path.exists(o + ".part"):
                os.remove(o + ".part")
        raise
    for f in fhs:
        f.close()
    for i, o in enumerate(outs):
        if counts[i] == 0:  # nothing landed in this part (ranges covered no ping of the file)
            os.remove(o + ".part")
            raise TrimError(f"part {i + 1} ({ranges[i][0]}-{ranges[i][1]}) holds no ping")
    for o in outs:
        os.replace(o + ".part", o)
    return outs


def _split_jsf(path, ranges, fhs) -> List[int]:
    from . import jsf

    counts = [0] * len(ranges)
    cur = 0
    with open(path, "rb") as src:
        for hdr, body in jsf.iter_messages(path):
            if hdr.msg_type == jsf.MSG_SONAR and len(body) >= 12:
                seg = _segment_of(struct.unpack_from("<I", body, 8)[0], ranges)
                if seg is not None:
                    cur = seg
                    counts[seg] += 1
            src.seek(hdr.offset)
            fhs[cur].write(src.read(16 + hdr.size))
    return counts


def _split_xtf(path, ranges, fhs) -> List[int]:
    from . import xtf

    counts = [0] * len(ranges)
    cur = 0
    with open(path, "rb") as f:
        fh = xtf.read_file_header(f)
        f.seek(0)
        head = f.read(fh.data_offset)
        for w in fhs:
            w.write(head)
        for _off, htype, pkt in xtf.iter_packets(f, fh.data_offset):
            if htype == xtf.HT_SONAR and len(pkt) >= 32:
                seg = _segment_of(struct.unpack_from("<I", pkt, 28)[0], ranges)
                if seg is not None:
                    cur = seg
                    counts[seg] += 1
            fhs[cur].write(pkt)
    return counts


# ----------------------------------------------------------------------------------------
# join: put the parts an acquisition system wrote back into one line
# ----------------------------------------------------------------------------------------
import re as _re

_PART_TAIL = _re.compile(r"([._\- ]\d{1,4}|[._\- ]?(?:part|pt|seg|segment)[._\- ]?\d{1,4})$", _re.IGNORECASE)  # a separator, or the word part, before the number


def _stem(path) -> str:
    return _PART_TAIL.sub("", os.path.splitext(os.path.basename(str(path)))[0]) or os.path.splitext(os.path.basename(str(path)))[0]


def group_parts(paths: Sequence[str]) -> List[List[str]]:
    """Group files that look like parts of one line: the same name apart from a trailing number (``L300.001.jsf``,
    ``L300.002.jsf`` / ``Line5_part2.xtf``), the same folder and extension. Groups of one file are left out; each group is in
    name order (the join itself orders by ping time)."""
    groups: dict = {}
    for p in paths:
        key = (os.path.dirname(os.path.abspath(str(p))), _stem(p).lower(), os.path.splitext(str(p))[1].lower())
        groups.setdefault(key, []).append(str(p))
    return [sorted(v, key=lambda s: (len(os.path.basename(s)), s)) for v in groups.values() if len(v) > 1]


def joined_name(paths: Sequence[str], out_dir: Optional[str] = None) -> str:
    """Default output name: the common stem of the parts + ``_joined`` + their extension."""
    first = str(paths[0])
    d = out_dir or os.path.dirname(os.path.abspath(first))
    return os.path.join(d, _stem(first) + "_joined" + os.path.splitext(first)[1])


@dataclass
class JoinReport:
    out: str
    parts: List[str]  # in the order they were joined (by first ping time)
    n_pings: int
    notes: List[str]

    def describe(self) -> str:
        s = f"joined {len(self.parts)} files, {self.n_pings} pings -> {os.path.basename(self.out)}"
        return s + ("; " + "; ".join(self.notes) if self.notes else "")


def join_files(paths: Sequence[str], out: Optional[str] = None, overwrite: bool = False) -> JoinReport:
    """Write the parts as one file, in the order of their first ping time (ping number if the files have no time).

    The messages are copied unchanged, so joining the parts written by :func:`split_file` gives back the original byte for byte.
    Nothing is dropped or renumbered; gaps, overlaps and a different ping numbering are reported in ``notes``, not repaired."""
    from . import detect_format

    paths = [str(p) for p in paths]
    if len(paths) < 2:
        raise TrimError("give at least two files to join")
    fmts = {detect_format(p) for p in paths}
    if len(fmts) != 1:
        raise TrimError("the files are not all the same format (" + ", ".join(sorted(fmts)) + ")")
    fmt = fmts.pop()
    spans = {p: scan_span(p) for p in paths}

    def key(p):
        s = spans[p]
        return (s.t0 if np.isfinite(s.t0) else float("inf"), s.first)

    order = sorted(paths, key=key)
    if len(set(os.path.abspath(p) for p in order)) != len(order):
        raise TrimError("the same file is listed twice")
    notes: List[str] = []
    if order != paths:
        notes.append("files were not in time order, joined by time")
    for a, b in zip(order, order[1:]):
        sa, sb = spans[a], spans[b]
        if np.isfinite(sa.t1) and np.isfinite(sb.t0):
            step = float(np.median(np.diff(sa.times[np.isfinite(sa.times)]))) if sa.n_pings > 2 else 0.0
            gap = sb.t0 - sa.t1
            if gap < 0:
                notes.append(f"{os.path.basename(a)} and {os.path.basename(b)} overlap in time by {-gap:.1f} s")
            elif step > 0 and gap > 3 * step:
                notes.append(f"gap of {gap:.1f} s between {os.path.basename(a)} and {os.path.basename(b)}")
        if sb.first != sa.last + 1:
            notes.append(f"ping numbers jump from {sa.last} to {sb.first} between {os.path.basename(a)} and {os.path.basename(b)}")
    out = out or joined_name(order)
    if os.path.abspath(out) in {os.path.abspath(p) for p in order}:
        raise TrimError("the output would overwrite one of the parts")
    if os.path.exists(out) and not overwrite:
        raise TrimError(f"{out} exists already (pass overwrite to replace it)")
    tmp = out + ".part"
    try:
        with open(tmp, "wb") as w:
            if fmt == "jsf":
                _join_jsf(order, w)
            else:
                notes += _join_xtf(order, w)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    os.replace(tmp, out)
    return JoinReport(out, order, sum(spans[p].n_pings for p in order), notes)


def _join_jsf(order, w) -> None:
    from . import jsf

    for p in order:
        with open(p, "rb") as src:
            for hdr, _body in jsf.iter_messages(p):
                src.seek(hdr.offset)
                w.write(src.read(16 + hdr.size))


def _join_xtf(order, w) -> List[str]:
    from . import xtf

    notes: List[str] = []
    head0 = None
    for i, p in enumerate(order):
        with open(p, "rb") as f:
            fh = xtf.read_file_header(f)
            f.seek(0)
            head = f.read(fh.data_offset)
            if i == 0:
                head0 = head
                w.write(head)
            elif head != head0:
                notes.append(f"{os.path.basename(p)} has a different file header; the first file's header is used")
            for _off, _ht, pkt in xtf.iter_packets(f, fh.data_offset):
                w.write(pkt)
    return notes
