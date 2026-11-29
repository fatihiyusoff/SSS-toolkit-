"""Reader for Triton / Exail XTF files (sonar packets, HeaderType 0).

Layouts follow the Triton XTF specification (file header, CHANINFO, packet header,
XTFPINGHEADER 256 bytes, XTFPINGCHANHEADER 64 bytes). Non-sonar packets (notes, attitude,
bathymetry, ...) are skipped using NumBytesThisRecord.

Interpretation choices (override with the keyword arguments of :func:`read_pings`):
  * 2-byte samples are read as unsigned when CHANINFO.UniPolar is set, otherwise signed
    (``signed=True/False`` forces one or the other).
  * The per-ping weight (``2**-Weight``) is applied only for the sonar types the spec says
    require it (24, 35, 38, 48); ``apply_weight=True/False`` forces it.
  * Slant range per sample comes from SlantRange / NumSamples, falling back to
    TimeDuration * c / 2 / NumSamples.
  * Channel orientation is vendor-defined: EdgeTech Discover XTF stores the port channel
    far-range-first (verified against the same line's JSF). Pings are returned nadir-first
    for both sides; the stored order is detected from the header altitude, or forced with
    ``reversed_sides``.
"""
from __future__ import annotations

import calendar
import logging
import struct
from dataclasses import dataclass, field
from typing import BinaryIO, Iterable, Iterator, List, Optional, Tuple, Union

import numpy as np

from .model import DEFAULT_SOUND_SPEED, Ping

log = logging.getLogger(__name__)

MAGIC = 0xFACE
HT_SONAR = 0
HT_NOTES = 1
HT_BATHY = 2
HT_ATTITUDE = 3

WEIGHTED_SONAR_TYPES = {24, 35, 38, 48}

_PKT = struct.Struct("<HBBHHHI")  # 14 bytes
_CHAN = struct.Struct("<HHfffffHHHHHIHBBIHfBBfh4s")  # 64 bytes
_CHANINFO = struct.Struct("<BBHHHI16s" + "f" * 11 + "HB53s")  # 128 bytes
assert _PKT.size == 14 and _CHAN.size == 64 and _CHANINFO.size == 128

Source = Union[str, "os.PathLike[str]", BinaryIO]


@dataclass
class ChannelInfo:
    index: int
    type_of_channel: int  # 0 sub-bottom, 1 port, 2 starboard, 3 bathymetry
    correction_flags: int  # bit0 slant-range corrected, bit1 ground-range corrected
    unipolar: bool
    bytes_per_sample: int
    name: str
    frequency_hz: Optional[float]
    sample_format: int


@dataclass
class FileHeader:
    program: str
    program_version: str
    sonar_name: str
    sonar_type: int
    nav_units: int  # 0 = metres, 3 = lat/long
    n_sonar_channels: int
    n_bathy_channels: int
    channels: List[ChannelInfo] = field(default_factory=list)
    data_offset: int = 1024

    def channel(self, index: int) -> Optional[ChannelInfo]:
        return self.channels[index] if 0 <= index < len(self.channels) else None


def _open(source: Source) -> Tuple[BinaryIO, bool]:
    if hasattr(source, "read"):
        return source, False  # type: ignore[return-value]
    from .store import open_binary  # a project container opens as the file it holds

    return open_binary(source), True


def _cstr(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("latin-1", errors="replace").strip()


def _freq_hz(value: float) -> Optional[float]:
    """CHANINFO.Frequency is documented loosely; treat small values as kHz."""
    if not value or value <= 0:
        return None
    return value * 1000.0 if value < 5000 else float(value)


def read_file_header(f: BinaryIO) -> FileHeader:
    f.seek(0)
    raw = f.read(1024)
    if len(raw) < 1024 or raw[0] != 123:
        raise ValueError("not an XTF file (first byte should be 123)")
    n_sonar = struct.unpack_from("<H", raw, 166)[0]
    n_bathy = struct.unpack_from("<H", raw, 168)[0]
    hdr = FileHeader(
        program=_cstr(raw[2:10]),
        program_version=_cstr(raw[10:18]),
        sonar_name=_cstr(raw[18:34]),
        sonar_type=struct.unpack_from("<H", raw, 34)[0],
        nav_units=struct.unpack_from("<H", raw, 164)[0],
        n_sonar_channels=n_sonar,
        n_bathy_channels=n_bathy,
    )
    n_entries = n_sonar + n_bathy
    for i in range(n_entries):
        # The first six CHANINFO entries sit at 256 + 128*i. The location of entries 7+ is not
        # stated in the spec we verified; contiguous placement from byte 1024 is assumed.
        off = 256 + 128 * i if i < 6 else 1024 + 128 * (i - 6)
        if i >= 6:
            f.seek(off)
            blk = f.read(128)
        else:
            blk = raw[off : off + 128]
        if len(blk) < 128:
            break
        v = _CHANINFO.unpack(blk)
        hdr.channels.append(
            ChannelInfo(
                index=i,
                type_of_channel=v[0],
                correction_flags=v[2],
                unipolar=bool(v[3]),
                bytes_per_sample=v[4] or 2,
                name=_cstr(v[6]),
                frequency_hz=_freq_hz(v[8]),
                sample_format=v[19],
            )
        )
    hdr.data_offset = _find_data_start(f)
    return hdr


def _find_data_start(f: BinaryIO) -> int:
    """The header grows in 1024-byte steps; probe each step for the first packet magic."""
    for k in range(1, 17):
        f.seek(1024 * k)
        b = f.read(14)
        if len(b) < 14:
            break
        magic, _ht, _sub, _n, _r1, _r2, nbytes = _PKT.unpack(b)
        if magic == MAGIC and 14 <= nbytes <= (1 << 24):
            return 1024 * k
    return 1024


def _resync(f: BinaryIO, start: int) -> Optional[int]:
    f.seek(start)
    chunk_len = 1 << 20
    while True:
        base = f.tell()
        chunk = f.read(chunk_len)
        if not chunk:
            return None
        i = chunk.find(b"\xce\xfa")
        if i >= 0:
            f.seek(base + i)
            log.warning("XTF: lost sync at byte %d, resumed at byte %d", start - 1, base + i)
            return base + i
        if len(chunk) < chunk_len:
            return None
        f.seek(base + len(chunk) - 1)


def iter_packets(f: BinaryIO, start: int) -> Iterator[Tuple[int, int, bytes]]:
    """Yield ``(offset, header_type, packet_bytes)``; packet bytes include the 14-byte header."""
    f.seek(start)
    while True:
        pos = f.tell()
        raw = f.read(14)
        if len(raw) < 14:
            return
        magic, htype, _sub, _nch, _r1, _r2, nbytes = _PKT.unpack(raw)
        if magic != MAGIC or nbytes < 14 or nbytes > (1 << 26):
            if _resync(f, pos + 1) is None:
                return
            continue
        rest = f.read(nbytes - 14)
        if len(rest) < nbytes - 14:
            log.warning("XTF: truncated packet (type %d) at byte %d", htype, pos)
            return
        yield pos, htype, raw + rest


def _ping_time(pkt: bytes) -> float:
    year, month, day, hh, mm, ss, hs = struct.unpack_from("<HBBBBBB", pkt, 14)
    if year < 1970 or not (1 <= month <= 12 and 1 <= day <= 31):
        return float("nan")
    return float(calendar.timegm((year, month, day, hh, mm, ss)) + hs / 100.0)


def _sample_dtype(info: Optional[ChannelInfo], signed: Optional[bool]) -> np.dtype:
    bps = info.bytes_per_sample if info else 2
    fmt = info.sample_format if info else 0
    if fmt == 5:
        return np.dtype("<f4")
    if fmt == 2:
        return np.dtype("<i4")
    if fmt == 8:
        return np.dtype("i1") if signed else np.dtype("u1")
    if fmt == 1:
        raise ValueError("XTF IBM-float samples (SampleFormat 1) are not supported")
    if bps == 1:
        return np.dtype("i1") if signed else np.dtype("u1")
    if bps == 2:
        uni = info.unipolar if info else True
        if signed is None:
            signed = not uni
        return np.dtype("<i2") if signed else np.dtype("<u2")
    if bps == 4:
        return np.dtype("<i4")
    raise ValueError(f"unsupported BytesPerSample {bps}")


def _side(info: Optional[ChannelInfo], channel_number: int) -> str:
    if info is not None:
        if info.type_of_channel == 1:
            return "port"
        if info.type_of_channel == 2:
            return "stbd"
        if info.type_of_channel == 0:
            return "sbp"
        if info.type_of_channel == 3:
            return "other"
    return "port" if channel_number % 2 == 0 else "stbd"


def _parse_sonar_packet(
    offset: int,
    pkt: bytes,
    fh: FileHeader,
    signed: Optional[bool],
    apply_weight: Optional[bool],
) -> Iterator[Ping]:
    if len(pkt) < 256:
        log.warning("XTF: sonar packet at byte %d shorter than its ping header", offset)
        return
    n_chans = struct.unpack_from("<H", pkt, 4)[0]
    ping_number = struct.unpack_from("<I", pkt, 28)[0]
    sv = struct.unpack_from("<f", pkt, 32)[0]
    if 1300 < sv < 1700:
        sound_speed = float(sv)
    elif 650 < sv < 850:  # some writers store the one-way value
        sound_speed = float(sv) * 2.0
    else:
        sound_speed = DEFAULT_SOUND_SPEED
    ship_y, ship_x = struct.unpack_from("<dd", pkt, 128)
    sens_y, sens_x = struct.unpack_from("<dd", pkt, 160)
    layback, _tension, sensor_depth, alt1, _alt2, pitch, roll, heading = struct.unpack_from("<8f", pkt, 184)
    when = _ping_time(pkt)

    y, x = (sens_y, sens_x) if (sens_y or sens_x) else (ship_y, ship_x)
    lat = lon = px = py = None
    if x or y:
        if fh.nav_units == 3:
            lat, lon = y, x
        else:
            px, py = x, y

    weighted = apply_weight if apply_weight is not None else fh.sonar_type in WEIGHTED_SONAR_TYPES

    off = 256
    for _ in range(n_chans):
        if off + 64 > len(pkt):
            log.warning("XTF: ping %d at byte %d: channel header runs past packet end", ping_number, offset)
            return
        v = _CHAN.unpack_from(pkt, off)
        off += 64
        # v indices: 0 chan, 1 downsample, 2 slant, 3 ground, 4 delay, 5 duration, 6 secs/ping,
        # 7 flags, 8 freq, 9 init gain, 10 gain, 11 bandwidth, 12 contact#, 13 class, 14 sub,
        # 15 type, 16 nsamples, 17 mv scale, 18 offtrack, 19 close#, 20 res, 21 vsop, 22 weight
        chan_no, slant, t_delay, t_dur = v[0], v[2], v[4], v[5]
        freq_khz, n_samples, weight = v[8], v[16], v[22]
        info = fh.channel(chan_no)
        dtype = _sample_dtype(info, signed)
        nbytes = n_samples * dtype.itemsize
        if off + nbytes > len(pkt):
            log.warning("XTF: ping %d at byte %d: samples run past packet end", ping_number, offset)
            return
        arr = np.frombuffer(pkt, dtype, count=n_samples, offset=off).astype(np.float32)
        off += nbytes
        if weighted and weight:
            arr *= np.float32(2.0 ** (-weight))

        if n_samples == 0:
            continue
        if slant > 0:
            step, start = slant / n_samples, 0.0
        elif t_dur > 0:
            step, start = t_dur * sound_speed / 2.0 / n_samples, t_delay * sound_speed / 2.0
        else:
            log.warning("XTF: ping %d channel %d has no range information; skipped", ping_number, chan_no)
            continue

        freq_hz = float(freq_khz) * 1000.0 if freq_khz else (info.frequency_hz if info else None)
        stream = f"f{round(freq_hz / 1000.0)}" if freq_hz else f"pair{chan_no // 2}"
        corrected = info.correction_flags if info else 0
        yield Ping(
            ping_number=ping_number,
            side=_side(info, chan_no),
            stream=stream,
            time=when,
            samples=arr,
            range_start_m=start,
            range_step_m=step,
            frequency_hz=freq_hz,
            lat=lat,
            lon=lon,
            x=px,
            y=py,
            heading_deg=heading if np.isfinite(heading) else None,
            pitch_deg=pitch if np.isfinite(pitch) else None,
            roll_deg=roll if np.isfinite(roll) else None,
            altitude_m=alt1 if np.isfinite(alt1) and alt1 > 0 else None,
            depth_m=sensor_depth if np.isfinite(sensor_depth) and sensor_depth > 0 else None,
            sound_speed=sound_speed,
            layback_m=layback if np.isfinite(layback) and layback != 0 else None,
            meta={
                "format": "xtf",
                "channel": chan_no,
                "channel_name": info.name if info else "",
                "range_type": "ground" if corrected & 2 else "slant",
                "weight": weight,
                "file_offset": offset,
            },
        )


def _orientation_score(p: Ping) -> Optional[float]:
    """>0 if the samples look stored far-range-first, <0 if nadir-first (uses header altitude).

    Compares water-column-to-seabed contrast around the expected seabed sample
    (altitude / range step) in the stored order versus the reversed order.
    """
    if p.altitude_m is None or p.range_step_m <= 0:
        return None
    a = np.abs(p.samples)
    idx = int(p.altitude_m / p.range_step_m)
    if idx < 20 or int(idx * 1.3) + 2 >= a.size:
        return None

    def contrast(x: np.ndarray) -> float:
        return float((x[idx : int(idx * 1.3) + 2].mean() + 1e-6) / (x[: int(idx * 0.8)].mean() + 1e-6))

    return float(np.log10(contrast(a[::-1]) / contrast(a)))


def detect_reversed_sides(pings: Iterable[Ping], min_pings: int = 3) -> dict:
    """Decide per (stream, side) whether samples are stored outer-range-first.

    The XTF spec does not say; EdgeTech Discover files store the port channel reversed.
    Returns ``{(stream, side): bool}`` for the groups with enough usable pings.
    """
    scores: dict = {}
    for p in pings:
        s = _orientation_score(p)
        if s is not None:
            scores.setdefault((p.stream, p.side), []).append(s)
    return _decide_reversed(scores, min_pings)


def _decide_reversed(scores: dict, min_pings: int = 3) -> dict:
    return {k: float(np.median(v)) > 0.0 for k, v in scores.items() if len(v) >= min_pings}


def read_pings(
    source: Source,
    *,
    include_sbp: bool = False,
    signed: Optional[bool] = None,
    apply_weight: Optional[bool] = None,
    reversed_sides: Optional[Iterable[str]] = None,
    max_pings: Optional[int] = None,
) -> Iterator[Ping]:
    """Yield side scan channel-pings from an XTF file, with every channel nadir-first.

    ``reversed_sides``: ``None`` -> detect per stream/side from the first pings (needs header
    altitude; without it samples are left as stored). Pass e.g. ``["port"]`` or ``[]`` to force.
    """
    f, close = _open(source)
    try:
        fh = read_file_header(f)
        decided = None
        if reversed_sides is not None:
            forced = set(reversed_sides)
        else:
            # look at the first 120 channel-pings; when a side has no usable ping there yet (the header altitude is 0 at the start of a
            # line, say) keep looking, 120 more at a time, until every side seen is decided or about 6000 channel-pings have been probed
            scores: dict = {}
            groups: set = set()
            n_probe, next_check = 0, 120
            decided = {}
            for offset, htype, pkt in iter_packets(f, fh.data_offset):
                if htype != HT_SONAR:
                    continue
                for pg in _parse_sonar_packet(offset, pkt, fh, signed, apply_weight):
                    n_probe += 1
                    if pg.side in ("port", "stbd"):
                        groups.add((pg.stream, pg.side))
                    sc = _orientation_score(pg)
                    if sc is not None:
                        scores.setdefault((pg.stream, pg.side), []).append(sc)
                if n_probe >= next_check:
                    decided = _decide_reversed(scores)
                    if groups <= set(decided) or n_probe >= 6000:
                        break
                    next_check = n_probe + 120
            else:
                decided = _decide_reversed(scores)
            log.info("XTF orientation (stream, side) -> reversed: %s", decided)
        n = 0
        for offset, htype, pkt in iter_packets(f, fh.data_offset):
            if htype != HT_SONAR:
                continue
            for ping in _parse_sonar_packet(offset, pkt, fh, signed, apply_weight):
                if ping.side == "sbp" and not include_sbp:
                    continue
                flip = (ping.side in forced) if decided is None else decided.get((ping.stream, ping.side), False)
                if flip:
                    ping.samples = np.ascontiguousarray(ping.samples[::-1])
                    ping.meta["flipped_to_nadir_first"] = True
                yield ping
            n += 1
            if max_pings is not None and n >= max_pings:
                return
    finally:
        if close:
            f.close()


def read_header(source: Source) -> FileHeader:
    f, close = _open(source)
    try:
        return read_file_header(f)
    finally:
        if close:
            f.close()
