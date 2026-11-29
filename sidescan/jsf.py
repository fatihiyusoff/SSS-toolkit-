"""Reader for EdgeTech JSF files.

Implements the 16-byte message header and Message Type 80 (sonar data: 240-byte header
followed by the trace) from EdgeTech's "JSF File Format" manual (0023492 Rev R). All other
message types are skipped by :func:`read_pings`; NMEA strings (type 2002) are available from
:func:`iter_nmea` and everything is available raw from :func:`iter_messages`.

Notes on interpretation:
  * The position stored in a type 80 header is the last navigation fix before the ping, not
    the sonar position; layback is *not* applied (it is exposed as ``Ping.layback_m``).
  * Samples are scaled by 2**-weighting_factor, as the manual specifies.
  * Format 0 (envelope) samples are read as unsigned 16-bit; format 2 (raw) as signed;
    formats 1 and 9 (analytic real/imaginary pairs) are reduced to magnitude.
  * The sub-nanosecond sample-interval fraction (protocol 0xB+) is ignored.
"""
from __future__ import annotations

import calendar
import logging
import struct
from dataclasses import dataclass
from typing import BinaryIO, Iterable, Iterator, Optional, Tuple, Union

import numpy as np

from .model import DEFAULT_SOUND_SPEED, Ping

log = logging.getLogger(__name__)

MARKER = 0x1601
MSG_SONAR = 80
MSG_NMEA = 2002
MSG_KP = 2101  # kilometre post (chainage along the route), float32 km
MSG_PITCH_ROLL = 2020

SUBSYSTEM_SBP = 0
SIDESCAN_SUBSYSTEMS = (20, 21)  # low / high frequency side scan of a dual-frequency system

_HDR = struct.Struct("<HBBHBBBBHi")  # 16 bytes
_MAX_MESSAGE = 64 * 1024 * 1024
_SONAR_HDR_LEN = 240

Source = Union[str, "os.PathLike[str]", BinaryIO]


@dataclass(frozen=True)
class MessageHeader:
    offset: int
    version: int
    session: int
    msg_type: int
    command: int
    subsystem: int
    channel: int
    sequence: int
    size: int  # bytes following the 16-byte header


def _open(source: Source) -> Tuple[BinaryIO, bool]:
    if hasattr(source, "read"):
        return source, False  # type: ignore[return-value]
    from .store import open_binary  # a project container opens as the file it holds

    return open_binary(source), True


def _resync(f: BinaryIO, start: int) -> Optional[int]:
    """Find the next 0x1601 marker at or after ``start``; leave the file positioned on it."""
    f.seek(start)
    chunk_len = 1 << 20
    while True:
        base = f.tell()
        chunk = f.read(chunk_len)
        if not chunk:
            return None
        i = chunk.find(b"\x01\x16")
        if i >= 0:
            f.seek(base + i)
            log.warning("JSF: lost sync at byte %d, resumed at byte %d", start - 1, base + i)
            return base + i
        if len(chunk) < chunk_len:
            return None
        f.seek(base + len(chunk) - 1)  # keep one byte of overlap


def iter_messages(source: Source, types: Optional[Iterable[int]] = None, *, subsystems: Optional[Iterable[int]] = None,
                  head_bytes: Optional[int] = None) -> Iterator[Tuple[MessageHeader, bytes]]:
    """Yield ``(header, body)`` for every message in the file (only those of ``types`` if given; the bodies of the
    others are skipped without being read, which is much faster on a large file).

    ``subsystems``: sonar messages (type 80) of other subsystems are skipped without being read.
    ``head_bytes``: only the first ``head_bytes`` bytes of each sonar message body are read (``header.size`` still gives the
    full length), enough for the ping header when the samples are not wanted."""
    want = None if types is None else set(types)
    subs = None if subsystems is None else set(subsystems)
    f, close = _open(source)
    try:
        while True:
            pos = f.tell()
            raw = f.read(16)
            if len(raw) < 16:
                if raw:
                    log.warning("JSF: truncated message header at byte %d", pos)
                return
            marker, ver, sess, mtype, cmd, sub, chan, seq, _res, size = _HDR.unpack(raw)
            if marker != MARKER or not (0 <= size <= _MAX_MESSAGE):
                if _resync(f, pos + 1) is None:
                    return
                continue
            if want is not None and mtype not in want:
                f.seek(size, 1)
                continue
            if subs is not None and mtype == MSG_SONAR and sub not in subs:
                f.seek(size, 1)
                continue
            if head_bytes is not None and mtype == MSG_SONAR and size > head_bytes:
                body = f.read(head_bytes)
                if len(body) < head_bytes:
                    log.warning("JSF: truncated message (type %d) at byte %d", mtype, pos)
                    return
                f.seek(size - head_bytes - 1, 1)
                if len(f.read(1)) < 1:  # the file ends inside the samples: treat the message as truncated, as the full read does
                    log.warning("JSF: truncated message (type %d) at byte %d", mtype, pos)
                    return
                yield MessageHeader(pos, ver, sess, mtype, cmd, sub, chan, seq, size), body
                continue
            body = f.read(size)
            if len(body) < size:
                log.warning("JSF: truncated message (type %d) at byte %d", mtype, pos)
                return
            yield MessageHeader(pos, ver, sess, mtype, cmd, sub, chan, seq, size), body
    finally:
        if close:
            f.close()


def _ping_time(h: bytes) -> float:
    t = struct.unpack_from("<i", h, 0)[0]
    ms_today = struct.unpack_from("<I", h, 200)[0]
    if t > 0:
        if 0 < ms_today < 86_400_000 + 1000:
            midnight = t - (t % 86400)
            for shift in (0, -86400, 86400):  # tolerate midnight rollover between fields
                cand = midnight + shift + ms_today / 1000.0
                if abs(cand - t) < 2.0:
                    return cand
        return float(t)
    year, day, hh, mm, ss, _basis = struct.unpack_from("<6h", h, 156)  # protocol < 8 files
    if year < 1970 or not (1 <= day <= 366):
        return float("nan")
    return float(calendar.timegm((year, 1, 1, 0, 0, 0)) + (day - 1) * 86400 + hh * 3600 + mm * 60 + ss)


def _parse_sonar(hdr: MessageHeader, body: bytes, side_map, headers_only: bool = False) -> Optional[Ping]:
    """``headers_only``: ``body`` may hold just the 240-byte header; the samples are a zero-memory placeholder of the right
    length (a broadcast zero), so the ping can be grouped, counted and ranged but must not be used for its data."""
    if len(body) < _SONAR_HDR_LEN:
        log.warning("JSF: sonar message at byte %d shorter than its 240-byte header", hdr.offset)
        return None
    u16 = lambda o: struct.unpack_from("<H", body, o)[0]  # noqa: E731
    i16 = lambda o: struct.unpack_from("<h", body, o)[0]  # noqa: E731
    i32 = lambda o: struct.unpack_from("<i", body, o)[0]  # noqa: E731
    u32 = lambda o: struct.unpack_from("<I", body, o)[0]  # noqa: E731
    f32 = lambda o: struct.unpack_from("<f", body, o)[0]  # noqa: E731

    ping_number = u32(8)
    msb1 = u16(16)
    validity = u16(30)
    data_format = i16(34)
    weighting = i16(168)
    sample_interval_ns = u32(116)
    start_depth = u32(4)  # window offset, in samples

    sound_speed = f32(148)
    if not (1300.0 < sound_speed < 1700.0):
        sound_speed = DEFAULT_SOUND_SPEED

    # --- trace -------------------------------------------------------------------------
    n_bytes = (hdr.size if headers_only else len(body)) - _SONAR_HDR_LEN
    if headers_only:
        if data_format in (0, 2):
            n_s = n_bytes // 2
        elif data_format in (1, 9):
            n_s = n_bytes // 4
        else:
            log.warning("JSF: unsupported data format %d (ping %d); skipped", data_format, ping_number)
            return None
        arr = np.broadcast_to(np.float32(0.0), (n_s,))
    elif data_format == 0:
        arr = np.frombuffer(body, "<u2", count=n_bytes // 2, offset=_SONAR_HDR_LEN).astype(np.float32)
    elif data_format == 2:
        arr = np.frombuffer(body, "<i2", count=n_bytes // 2, offset=_SONAR_HDR_LEN).astype(np.float32)
    elif data_format in (1, 9):
        iq = np.frombuffer(body, "<i2", count=(n_bytes // 4) * 2, offset=_SONAR_HDR_LEN)
        iq = iq.reshape(-1, 2).astype(np.float32)
        arr = np.hypot(iq[:, 0], iq[:, 1])
    else:
        log.warning("JSF: unsupported data format %d (ping %d); skipped", data_format, ping_number)
        return None
    if weighting and not headers_only:
        arr *= np.float32(2.0 ** (-weighting))

    n_header = u16(114) | (((msb1 >> 8) & 0xF) << 16)
    if n_header != arr.shape[0]:
        log.debug("JSF: header says %d samples, message holds %d (using message)", n_header, arr.shape[0])

    # --- geometry ----------------------------------------------------------------------
    step = sample_interval_ns * 1e-9 * sound_speed / 2.0
    start = start_depth * step

    # --- frequency (10 Hz units, MSBs in msb1) -----------------------------------------
    f_start = (u16(126) | ((msb1 & 0xF) << 16)) * 10.0
    f_end = (u16(128) | (((msb1 >> 4) & 0xF) << 16)) * 10.0
    freq = (f_start + f_end) / 2.0 if (f_start or f_end) else None

    # --- navigation / attitude ---------------------------------------------------------
    lat = lon = x = y = None
    if validity & 0x1:
        units = i16(88)
        a, b = i32(80), i32(84)
        if units == 2:  # minutes of arc x 10000
            lon, lat = a / 10000.0 / 60.0, b / 10000.0 / 60.0
        elif units in (1, 3, 4):
            scale = {1: 1e-3, 3: 0.1, 4: 0.01}[units]
            x, y = a * scale, b * scale
    heading = u16(172) / 100.0 if validity & 0x8 else None
    pitch = i16(174) * 180.0 / 32768.0 if validity & 0x20 else None
    roll = i16(176) * 180.0 / 32768.0 if validity & 0x20 else None
    altitude = i32(144) / 1000.0
    altitude = altitude if altitude > 0 else None
    depth = i32(136) / 1000.0
    depth = depth if depth > 0 else None
    layback = f32(228)
    layback = layback if np.isfinite(layback) and layback != 0.0 else None

    side = side_map(hdr.subsystem, hdr.channel)
    return Ping(
        ping_number=ping_number,
        side=side,
        stream=f"sub{hdr.subsystem}",
        time=_ping_time(body),
        samples=arr,
        range_start_m=start,
        range_step_m=step,
        frequency_hz=freq,
        lat=lat,
        lon=lon,
        x=x,
        y=y,
        heading_deg=heading,
        pitch_deg=pitch,
        roll_deg=roll,
        altitude_m=altitude,
        depth_m=depth,
        sound_speed=sound_speed,
        layback_m=layback,
        meta={
            "format": "jsf",
            "subsystem": hdr.subsystem,
            "channel": hdr.channel,
            "protocol": hdr.version,
            "data_format": data_format,
            "weighting": weighting,
            "validity": validity,
            "adc_gain": u16(120),
            "tx_level_pct": i16(122),
            "sweep_ms": u16(130),
            "start_depth_samples": start_depth,
            "file_offset": hdr.offset,
        },
    )


def _make_side_map(sidescan_subsystems: Iterable[int]):
    ss = set(sidescan_subsystems)

    def side_map(subsystem: int, channel: int) -> str:
        if subsystem == SUBSYSTEM_SBP:
            return "sbp"
        if subsystem in ss:
            return "port" if channel == 0 else "stbd" if channel == 1 else "other"
        return "other"

    return side_map


def read_pings(
    source: Source,
    *,
    subsystems: Union[None, str, Iterable[int]] = None,
    max_pings: Optional[int] = None,
    headers_only: bool = False,
) -> Iterator[Ping]:
    """Yield sonar pings (message type 80) from a JSF file.

    ``subsystems``: ``None`` -> side scan only (20, 21); ``"all"`` -> every type 80 message
    (including sub-bottom and bathymetric subsystems); or an explicit iterable of numbers.
    ``headers_only``: read only each ping's header (very fast, no samples in memory): the samples are a zero placeholder of the
    right length, for grouping, counting and ranging pings before the data is read.
    """
    if subsystems is None:
        wanted = set(SIDESCAN_SUBSYSTEMS)
        side_map = _make_side_map(SIDESCAN_SUBSYSTEMS)
    elif subsystems == "all":
        wanted = None
        side_map = _make_side_map(SIDESCAN_SUBSYSTEMS)
    else:
        wanted = set(subsystems)
        side_map = _make_side_map(wanted | set(SIDESCAN_SUBSYSTEMS))
    n = 0
    for hdr, body in iter_messages(source, types=(MSG_SONAR,), subsystems=wanted, head_bytes=_SONAR_HDR_LEN if headers_only else None):
        if hdr.msg_type != MSG_SONAR:
            continue
        if wanted is not None and hdr.subsystem not in wanted:
            continue
        ping = _parse_sonar(hdr, body, side_map, headers_only)
        if ping is None:
            continue
        yield ping
        n += 1
        if max_pings is not None and n >= max_pings:
            return


def iter_nmea(source: Source) -> Iterator[Tuple[float, int, str]]:
    """Yield ``(time_epoch, source_code, sentence)`` for every NMEA message (type 2002)."""
    for hdr, body in iter_messages(source):
        if hdr.msg_type != MSG_NMEA or len(body) < 12:
            continue
        sec, ms = struct.unpack_from("<ii", body, 0)
        src = body[8]
        text = body[12:].split(b"\x00", 1)[0].decode("ascii", errors="replace")
        yield sec + ms / 1000.0, src, text


def read_kp(source: Source):
    """Kilometre post (KP) records the acquisition system wrote into the file (message 2101), as ``(time, kp_km)`` arrays.

    The value is a float32 in kilometres, written about once a second. Records that are clearly corrupt (not finite, or far
    from their neighbours) are dropped. Returns empty arrays if the file has no KP records.
    """
    rows = []
    for hdr, body in iter_messages(source, types=(MSG_KP,)):
        if hdr.msg_type != MSG_KP or len(body) < 16:
            continue
        sec, ms = struct.unpack_from("<ii", body, 0)
        kp = struct.unpack_from("<f", body, 12)[0]
        if np.isfinite(kp) and sec > 0:
            rows.append((sec + ms / 1000.0, float(kp)))
    if not rows:
        return np.zeros(0), np.zeros(0)
    a = np.array(rows, float)
    a = a[np.argsort(a[:, 0], kind="stable")]
    t, kp = a[:, 0], a[:, 1]
    if kp.size >= 5:  # corrupt records: far from the running median of their neighbours
        k = 7
        pad = np.pad(kp, k // 2, mode="edge")
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, k), axis=1)
        spread = max(float(np.median(np.abs(np.diff(kp)))) * 50.0, 0.05)  # km: generous, the KP moves ~2 m/s
        keep = np.abs(kp - med) <= spread
        t, kp = t[keep], kp[keep]
    return t, kp


def _nmea_angle(value: str, hemi: str) -> float:
    """``ddmm.mmmm`` / ``dddmm.mmmm`` and N/S/E/W to signed degrees."""
    v = float(value)
    deg = int(v // 100)
    out = deg + (v - 100 * deg) / 60.0
    return -out if hemi.upper() in ("S", "W") else out


def read_nmea_position(source: Source):
    """Position the positioning system wrote into the file, as ``(time, lat, lon)`` arrays (degrees).

    Uses ``$..GGA`` sentences (fix quality above 0), or ``$..RMC`` (status A) if there are none. For a USBL-driven file this is
    the beacon fix that the sonar also copies into its ping headers. Returns empty arrays if the file has no such sentences.
    """
    gga, rmc = [], []
    for t, _src, text in iter_nmea(source):
        f = text.strip().split("*")[0].split(",")
        tag = f[0][-3:]
        try:
            if tag == "GGA" and len(f) > 6 and f[2] != "" and f[4] != "" and f[6] not in ("0", ""):
                gga.append((t, _nmea_angle(f[2], f[3]), _nmea_angle(f[4], f[5])))
            elif tag == "RMC" and len(f) > 6 and f[2] == "A" and f[3] != "" and f[5] != "":
                rmc.append((t, _nmea_angle(f[3], f[4]), _nmea_angle(f[5], f[6])))
        except (ValueError, IndexError):
            continue
    rows = gga or rmc
    if not rows:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    a = np.array(rows, float)
    order = np.argsort(a[:, 0], kind="stable")
    return a[order, 0], a[order, 1], a[order, 2]


def read_nmea_course(source: Source):
    """Course over ground the positioning system wrote into the file, as ``(time, degrees)`` arrays.

    Uses ``$..RMC`` (field 8) sentences, or ``$..VTG`` (field 1) if there are none, and keeps only
    valid, non-empty values. This is what SonarWiz shows as "NMEA Heading" for a USBL-driven file: the
    course the beacon system computed from consecutive fixes, so it is noisy at low speed.
    Returns empty arrays if the file has no such sentences.
    """
    rmc, vtg = [], []
    for t, _src, text in iter_nmea(source):
        f = text.strip().split("*")[0].split(",")
        tag = f[0][-3:]
        try:
            if tag == "RMC" and len(f) > 8 and f[2] in ("A", "") and f[8] != "":
                rmc.append((t, float(f[8])))
            elif tag == "VTG" and len(f) > 1 and f[1] != "":
                vtg.append((t, float(f[1])))
        except ValueError:
            continue
    rows = rmc or vtg
    if not rows:
        return np.zeros(0), np.zeros(0)
    a = np.array(rows, float)
    order = np.argsort(a[:, 0], kind="stable")
    return a[order, 0], a[order, 1] % 360.0
