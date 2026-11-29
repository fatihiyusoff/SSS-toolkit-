"""SEG-Y reader and writer (rev 1, with the few rev 2 byte-order and size extensions that matter for sub-bottom data).

Plain-English summary of the format (section numbers are those of the SEG Technical Standards
Committee's "SEG Y rev 1 Data Exchange format", release 1.0, May 2002; rev 2 means "SEG-Y rev 2.0",
January 2017):

* A file is a 3200-byte textual header (40 cards of 80 characters, EBCDIC or ASCII, section 4),
  a 400-byte binary header (section 5, Table 2), optional 3200-byte extended textual headers
  (section 6), then the traces. Every trace is a 240-byte trace header (section 7.1, Table 3)
  followed by its samples.
* All binary numbers are big-endian (section 3.3). Rev 1 says little-endian files are not
  conforming (Appendix A); rev 2 allows them and adds a "byte order" constant at bytes 3297-3300
  (the integer 0x01020304). Many real files are little-endian anyway, so this module detects the
  byte order and reads both.
* Sample formats (binary header bytes 3225-3226): 1 = IBM hexadecimal float, 2 = int32, 3 = int16,
  5 = IEEE float32, 8 = int8. Rev 2 adds 6 = float64, 9 = int64, 10 = uint32, 11 = uint16, 12 = uint64,
  16 = uint8; those are read and written here too. Codes 4 (obsolete fixed point with gain), 7 and 15
  (24-bit integers) are recognised but not supported.
* Traces may have different lengths (section 3.4): the "fixed length trace flag" at bytes 3503-3504
  says whether they do not. Fixed files allow arithmetic random access; variable files need one
  pass over the headers to find where each trace starts (done lazily, 2 bytes read per trace).
* Several trace header fields are scaled by a signed "scalar": a positive scalar multiplies, a
  negative scalar divides (section 7.1). Coordinates use bytes 71-72, elevations and water depths
  bytes 69-70, times (delay recording time) bytes 215-216. A scalar of 0 is treated as 1.

Nothing here imports any GUI code. Memory stays flat on big files: nothing is read until asked for,
traces are read in blocks (:meth:`SegyFile.iter_blocks`) and only the (optional) variable-length
index is held for the whole file (12 bytes per trace).

What has and has not been checked is listed in ``docs/sbp.md``.
"""
from __future__ import annotations

import logging
import os
import struct
from array import array
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

log = logging.getLogger(__name__)

TEXT_HEADER_BYTES = 3200
BINARY_HEADER_BYTES = 400
TRACE_HEADER_BYTES = 240
DATA_START_NO_EXT = TEXT_HEADER_BYTES + BINARY_HEADER_BYTES  # 3600
BYTE_ORDER_MAGIC = 0x01020304  # rev 2 bytes 3297-3300
FEET_TO_METRES = 0.3048

# bytes 3225-3226 -> (name, numpy dtype character (without byte order), bytes per sample)
SAMPLE_FORMATS: Dict[int, Tuple[str, str, int]] = {
    1: ("IBM float32", "u4", 4),  # stored as the raw 32 bits; converted by ibm_to_float
    2: ("int32", "i4", 4),
    3: ("int16", "i2", 2),
    5: ("IEEE float32", "f4", 4),
    6: ("IEEE float64", "f8", 8),  # rev 2
    8: ("int8", "i1", 1),
    9: ("int64", "i8", 8),  # rev 2
    10: ("uint32", "u4", 4),  # rev 2
    11: ("uint16", "u2", 2),  # rev 2
    12: ("uint64", "u8", 8),  # rev 2
    16: ("uint8", "u1", 1),  # rev 2
}
_KNOWN_BUT_UNSUPPORTED = {4: "4-byte fixed point with gain (obsolete)", 7: "3-byte int (rev 2)", 15: "3-byte uint (rev 2)"}

COORD_UNITS = {1: "length", 2: "arc_seconds", 3: "decimal_degrees", 4: "dms"}


class SegyError(ValueError):
    """The file is not SEG-Y, or is damaged or unsupported in a way that stops reading."""


# --------------------------------------------------------------------------------------------
# Binary file header (section 5, Table 2). (first byte, size, kind, name, default).
# Byte numbers count from 1 over the whole file, so the binary header starts at byte 3201.
# kind: s = signed int, u = unsigned int, d = IEEE float64.
# --------------------------------------------------------------------------------------------
_BIN_FIELDS: List[Tuple[int, int, str, str, int]] = [
    (3201, 4, "s", "job_id", 0),
    (3205, 4, "s", "line_number", 0),
    (3209, 4, "s", "reel_number", 0),
    (3213, 2, "s", "traces_per_ensemble", 0),
    (3215, 2, "s", "aux_traces_per_ensemble", 0),
    (3217, 2, "u", "sample_interval_us", 0),
    (3219, 2, "u", "orig_sample_interval_us", 0),
    (3221, 2, "u", "samples_per_trace", 0),
    (3223, 2, "u", "orig_samples_per_trace", 0),
    (3225, 2, "s", "format_code", 5),
    (3227, 2, "s", "ensemble_fold", 0),
    (3229, 2, "s", "sort_code", 0),
    (3231, 2, "s", "vertical_sum_code", 0),
    (3233, 2, "s", "sweep_freq_start_hz", 0),
    (3235, 2, "s", "sweep_freq_end_hz", 0),
    (3237, 2, "s", "sweep_length_ms", 0),
    (3239, 2, "s", "sweep_type_code", 0),
    (3241, 2, "s", "sweep_channel_trace", 0),
    (3243, 2, "s", "sweep_taper_start_ms", 0),
    (3245, 2, "s", "sweep_taper_end_ms", 0),
    (3247, 2, "s", "taper_type", 0),
    (3249, 2, "s", "correlated_traces", 0),
    (3251, 2, "s", "binary_gain_recovered", 0),
    (3253, 2, "s", "amplitude_recovery", 0),
    (3255, 2, "s", "measurement_system", 0),  # 1 metres, 2 feet
    (3257, 2, "s", "impulse_polarity", 0),
    (3259, 2, "s", "vibratory_polarity", 0),
    # rev 2 only (bytes 3261-3500 are unassigned in rev 1, so these are read only when the revision is 2+)
    (3269, 4, "u", "ext_samples_per_trace", 0),
    (3273, 8, "d", "ext_sample_interval_us", 0),
    (3281, 8, "d", "ext_orig_sample_interval_us", 0),
    (3297, 4, "u", "byte_order_magic", 0),
    (3501, 1, "u", "revision_major", 1),
    (3502, 1, "u", "revision_minor", 0),
    (3503, 2, "s", "fixed_length_flag", 0),
    (3505, 2, "s", "n_extended_text", 0),
]
_REV2_ONLY = {"ext_samples_per_trace", "ext_sample_interval_us", "ext_orig_sample_interval_us", "byte_order_magic"}


class BinaryHeader:
    """The 400-byte binary file header as named attributes (see ``_BIN_FIELDS`` for the byte positions)."""

    FIELD_NAMES = tuple(f[3] for f in _BIN_FIELDS)

    def __init__(self, **values):
        for _b, _n, _k, name, default in _BIN_FIELDS:
            setattr(self, name, values.pop(name, default))
        if values:
            raise TypeError(f"unknown binary header field(s): {', '.join(sorted(values))}")

    def as_dict(self) -> Dict[str, Union[int, float]]:
        return {n: getattr(self, n) for n in self.FIELD_NAMES}

    def __eq__(self, other) -> bool:
        return isinstance(other, BinaryHeader) and self.as_dict() == other.as_dict()

    def __repr__(self) -> str:
        shown = {k: v for k, v in self.as_dict().items() if v}
        return f"BinaryHeader({shown})"


def _bin_struct(size: int, kind: str, order: str) -> str:
    if kind == "d":
        return order + "d"
    code = {1: "b", 2: "h", 4: "i", 8: "q"}[size]
    return order + (code.upper() if kind == "u" else code)


def parse_binary_header(raw: bytes, byte_order: str = ">") -> BinaryHeader:
    """Turn the 400 binary header bytes into a :class:`BinaryHeader`. ``byte_order`` is ``">"`` or ``"<"``.

    The revision bytes 3501 and 3502 are single bytes (major, minor) and are not affected by the byte order.
    Rev 2 only fields are filled in only when the revision major number is 2 or more.
    """
    if len(raw) < BINARY_HEADER_BYTES:
        raise SegyError(f"binary header needs {BINARY_HEADER_BYTES} bytes, got {len(raw)}")
    vals = {}
    for first, size, kind, name, _d in _BIN_FIELDS:
        vals[name] = struct.unpack_from(_bin_struct(size, kind, byte_order), raw, first - 3201)[0]
    # A rev 1 file written little-endian with the revision as one 16-bit number 0x0100 shows (0, 1): read it as rev 1.0.
    if byte_order == "<" and (vals["revision_major"], vals["revision_minor"]) == (0, 1):
        vals["revision_major"], vals["revision_minor"] = 1, 0
    if vals["revision_major"] < 2:
        for n in _REV2_ONLY:
            vals[n] = 0
    return BinaryHeader(**vals)


def pack_binary_header(hdr: BinaryHeader, byte_order: str = ">") -> bytes:
    """The 400 bytes for ``hdr``. Unassigned bytes are zero."""
    buf = bytearray(BINARY_HEADER_BYTES)
    for first, size, kind, name, _d in _BIN_FIELDS:
        v = getattr(hdr, name)
        if kind == "d":
            v = float(v)
        else:
            v = int(v)
            lo, hi = (0, (1 << (8 * size)) - 1) if kind == "u" else (-(1 << (8 * size - 1)), (1 << (8 * size - 1)) - 1)
            if not lo <= v <= hi:
                raise SegyError(f"binary header field {name}={v} does not fit in {size} byte(s)")
        struct.pack_into(_bin_struct(size, kind, byte_order), buf, first - 3201, v)
    return bytes(buf)


# --------------------------------------------------------------------------------------------
# Trace header (section 7.1, Table 3). (first byte, size, kind, name); bytes count from 1 in the 240.
# Bytes 219-224 (source energy direction) are kept as 6 raw bytes: the text I read gave their meaning
# but not a clear internal layout. Bytes 233-240 are unassigned.
# --------------------------------------------------------------------------------------------
_TRACE_FIELDS: List[Tuple[int, int, str, str]] = [
    (1, 4, "i", "trace_seq_line"),
    (5, 4, "i", "trace_seq_file"),
    (9, 4, "i", "field_record"),
    (13, 4, "i", "trace_in_field_record"),
    (17, 4, "i", "source_point"),
    (21, 4, "i", "ensemble"),
    (25, 4, "i", "trace_in_ensemble"),
    (29, 2, "i", "trace_id_code"),
    (31, 2, "i", "n_vertical_sum"),
    (33, 2, "i", "n_horizontal_stack"),
    (35, 2, "i", "data_use"),
    (37, 4, "i", "source_receiver_distance"),
    (41, 4, "i", "receiver_elevation"),
    (45, 4, "i", "source_surface_elevation"),
    (49, 4, "i", "source_depth"),
    (53, 4, "i", "datum_elevation_receiver"),
    (57, 4, "i", "datum_elevation_source"),
    (61, 4, "i", "water_depth_source"),
    (65, 4, "i", "water_depth_group"),
    (69, 2, "i", "elevation_scalar"),
    (71, 2, "i", "coordinate_scalar"),
    (73, 4, "i", "source_x"),
    (77, 4, "i", "source_y"),
    (81, 4, "i", "group_x"),
    (85, 4, "i", "group_y"),
    (89, 2, "i", "coordinate_units"),
    (91, 2, "i", "weathering_velocity"),
    (93, 2, "i", "subweathering_velocity"),
    (95, 2, "i", "uphole_time_source"),
    (97, 2, "i", "uphole_time_group"),
    (99, 2, "i", "source_static"),
    (101, 2, "i", "group_static"),
    (103, 2, "i", "total_static"),
    (105, 2, "i", "lag_time_a"),
    (107, 2, "i", "lag_time_b"),
    (109, 2, "i", "delay_recording_time"),
    (111, 2, "i", "mute_time_start"),
    (113, 2, "i", "mute_time_end"),
    (115, 2, "u", "n_samples"),
    (117, 2, "u", "sample_interval_us"),
    (119, 2, "i", "gain_type"),
    (121, 2, "i", "instrument_gain_db"),
    (123, 2, "i", "instrument_early_gain_db"),
    (125, 2, "i", "correlated"),
    (127, 2, "i", "sweep_freq_start_hz"),
    (129, 2, "i", "sweep_freq_end_hz"),
    (131, 2, "i", "sweep_length_ms"),
    (133, 2, "i", "sweep_type"),
    (135, 2, "i", "sweep_taper_start_ms"),
    (137, 2, "i", "sweep_taper_end_ms"),
    (139, 2, "i", "taper_type"),
    (141, 2, "i", "alias_filter_hz"),
    (143, 2, "i", "alias_filter_slope"),
    (145, 2, "i", "notch_filter_hz"),
    (147, 2, "i", "notch_filter_slope"),
    (149, 2, "i", "low_cut_hz"),
    (151, 2, "i", "high_cut_hz"),
    (153, 2, "i", "low_cut_slope"),
    (155, 2, "i", "high_cut_slope"),
    (157, 2, "i", "year"),
    (159, 2, "i", "day_of_year"),
    (161, 2, "i", "hour"),
    (163, 2, "i", "minute"),
    (165, 2, "i", "second"),
    (167, 2, "i", "time_basis"),
    (169, 2, "i", "trace_weighting"),
    (171, 2, "i", "roll_switch_group"),
    (173, 2, "i", "first_trace_group"),
    (175, 2, "i", "last_trace_group"),
    (177, 2, "i", "gap_size"),
    (179, 2, "i", "overtravel"),
    (181, 4, "i", "cdp_x"),
    (185, 4, "i", "cdp_y"),
    (189, 4, "i", "inline"),
    (193, 4, "i", "crossline"),
    (197, 4, "i", "shotpoint"),
    (201, 2, "i", "shotpoint_scalar"),
    (203, 2, "i", "measurement_unit"),
    (205, 4, "i", "transduction_mantissa"),
    (209, 2, "i", "transduction_exponent"),
    (211, 2, "i", "transduction_units"),
    (213, 2, "i", "device_id"),
    (215, 2, "i", "time_scalar"),
    (217, 2, "i", "source_orientation"),
    (219, 6, "V", "source_energy_direction_raw"),
    (225, 4, "i", "source_measurement_mantissa"),
    (229, 2, "i", "source_measurement_exponent"),
    (231, 2, "i", "source_measurement_unit"),
]
TRACE_FIELD_NAMES = tuple(f[3] for f in _TRACE_FIELDS)
_TRACE_FIELD_INFO = {f[3]: f for f in _TRACE_FIELDS}


def trace_header_dtype(byte_order: str = ">") -> np.dtype:
    """A numpy structured dtype that maps the 240 trace header bytes to named fields (itemsize 240)."""
    names, formats, offsets = [], [], []
    for first, size, kind, name in _TRACE_FIELDS:
        names.append(name)
        formats.append("V6" if kind == "V" else f"{byte_order}{kind}{size}")
        offsets.append(first - 1)
    return np.dtype({"names": names, "formats": formats, "offsets": offsets, "itemsize": TRACE_HEADER_BYTES})


# --------------------------------------------------------------------------------------------
# Textual headers
# --------------------------------------------------------------------------------------------
_EBCDIC_TO_TEXT = bytes(range(256)).decode("cp037")
_PRINTABLE = set(" abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:;-_/()[]=+*&%#@!?'\"<>$|\\^~`{}")
_EBC_OK = np.array([c in _PRINTABLE for c in _EBCDIC_TO_TEXT], dtype=bool)
_ASC_OK = np.array([chr(i) in _PRINTABLE for i in range(256)], dtype=bool)


def looks_ebcdic(raw: bytes) -> bool:
    """True if the 3200 textual header bytes read better as EBCDIC (code page 037) than as ASCII.

    A header that is all zeros or all spaces counts as ASCII. The test counts printable letters, digits and
    punctuation under each reading, so it does not depend on the "C" card marker (although EBCDIC "C" is 0xC3
    and ASCII "C" is 0x43)."""
    a = np.frombuffer(bytes(raw[:TEXT_HEADER_BYTES]), np.uint8)
    if a.size == 0:
        return False
    if a[0] == 0xC3:
        return True
    if a[0] == 0x43:
        return False
    return int(_EBC_OK[a].sum()) > int(_ASC_OK[a].sum())


def decode_text_header(raw: bytes, encoding: Optional[str] = None) -> Tuple[str, str]:
    """``(text, encoding)`` for a 3200 byte textual header; encoding is ``"ebcdic"`` or ``"ascii"``.

    ``encoding=None`` detects it. The text has one line per 80 byte card (40 lines, trailing blanks and NULs
    removed, joined by newlines). Undecodable bytes become ``?``."""
    raw = bytes(raw[:TEXT_HEADER_BYTES])
    enc = encoding or ("ebcdic" if looks_ebcdic(raw) else "ascii")
    if enc not in ("ebcdic", "ascii"):
        raise ValueError("encoding must be 'ebcdic', 'ascii' or None")
    if enc == "ebcdic":
        text = raw.decode("cp037", errors="replace")
    else:
        text = "".join(chr(b) if 32 <= b < 127 else ("?" if b > 127 else " ") for b in raw)
    text = text.replace("\x00", " ")
    # a card is 80 bytes; some writers append newlines inside the 3200 bytes, so strip control characters per card
    lines = [text[i : i + 80] for i in range(0, len(text), 80)]
    lines = ["".join(ch if ch.isprintable() else " " for ch in ln).rstrip() for ln in lines]
    return "\n".join(lines), enc


def encode_text_header(lines: Union[None, str, Sequence[str]] = None, encoding: str = "ebcdic", *, add_revision: bool = True) -> bytes:
    """The 3200 bytes of a textual header: 40 cards of 80 characters, padded with blanks.

    ``lines`` is a list of strings, or one string with newlines, up to 40 cards. A card that does not already
    start with ``C`` and a number gets ``"C nn "`` in front (section 4, Table 1). With ``add_revision`` card 39
    becomes ``C39 SEG Y REV1`` and card 40 ``C40 END TEXTUAL HEADER``: section 4 makes the revision level
    mandatory in the textual header. Characters that do not exist in the code page are written as ``?``."""
    if lines is None:
        lines = []
    elif isinstance(lines, str):
        lines = lines.split("\n")
    cards: List[str] = []
    for i, ln in enumerate(lines[:40]):
        ln = str(ln)
        if not (len(ln) >= 3 and ln[0] == "C" and ln[1:3].strip().isdigit()):
            ln = f"C{i + 1:2d} {ln}"
        cards.append(ln)
    while len(cards) < 40:
        cards.append(f"C{len(cards) + 1:2d}")
    if add_revision:
        cards[38] = "C39 SEG Y REV1"
        cards[39] = "C40 END TEXTUAL HEADER"
    text = "".join(c[:80].ljust(80) for c in cards)
    if encoding == "ebcdic":
        return text.encode("cp037", errors="replace")
    if encoding == "ascii":
        return text.encode("ascii", errors="replace")
    raise ValueError("encoding must be 'ebcdic' or 'ascii'")


# --------------------------------------------------------------------------------------------
# Sample formats
# --------------------------------------------------------------------------------------------
def ibm_to_float(raw: np.ndarray) -> np.ndarray:
    """IBM hexadecimal float (SEG-Y format 1) bits, as a ``uint32`` array in native order, to float32.

    Layout (the System/360 single-precision format): bit 31 sign, bits 30-24 exponent in base 16 with a bias
    of 64, bits 23-0 fraction; value = (-1)^sign x 0.fraction x 16^(exponent-64). Values too large for float32
    (above about 3.4e38) become infinity; a zero fraction is zero."""
    u = np.asarray(raw, dtype=np.uint32)
    out = np.empty(u.shape, np.float32)
    flat_u, flat_o = u.reshape(-1), out.reshape(-1)
    step = 1 << 20  # bound the float64 temporaries to a few MB whatever the block size
    for a in range(0, flat_u.size, step):
        c = flat_u[a : a + step]
        sign = (c >> np.uint32(31)).astype(bool)
        exp = ((c >> np.uint32(24)) & np.uint32(0x7F)).astype(np.int32)
        frac = (c & np.uint32(0x00FFFFFF)).astype(np.float64)
        with np.errstate(over="ignore"):
            val = np.ldexp(frac, 4 * (exp - 64) - 24)
            flat_o[a : a + step] = np.where(sign, -val, val).astype(np.float32)
    return out


def float_to_ibm(values: np.ndarray) -> np.ndarray:
    """float array to IBM hexadecimal float bits (``uint32``, native order). NaN and infinity become 0 / the
    largest IBM value. A float32 can lose up to 3 low bits of precision when it is written as IBM (a hexadecimal
    fraction wastes up to 3 leading bits)."""
    x = np.asarray(values, dtype=np.float64)
    out = np.zeros(x.shape, dtype=np.uint32)
    finite = np.isfinite(x)
    nz = finite & (x != 0.0)
    if nz.any():
        ax = np.abs(x[nz])
        m, e2 = np.frexp(ax)  # ax = m x 2^e2, m in [0.5, 1)
        e16 = -((-e2) // 4)  # ceil(e2 / 4)
        f = np.ldexp(m, e2 - 4 * e16)  # in [1/16, 1)
        frac = np.rint(f * (1 << 24)).astype(np.int64)
        over = frac >= (1 << 24)  # rounding carried into a new hex digit
        frac = np.where(over, frac >> 4, frac)
        e16 = np.where(over, e16 + 1, e16)
        biased = e16 + 64
        too_big = biased > 127
        too_small = biased < 0
        frac = np.where(too_big, 0xFFFFFF, np.where(too_small, 0, frac))
        biased = np.where(too_big, 127, np.where(too_small, 0, biased))
        sign = (x[nz] < 0).astype(np.uint32) << np.uint32(31)
        bits = sign | (biased.astype(np.uint32) << np.uint32(24)) | frac.astype(np.uint32)
        bits = np.where(too_small, np.uint32(0), bits)
        out[nz] = bits
    big = np.isinf(x)
    if big.any():
        out[big] = np.where(x[big] < 0, 0xFFFFFFFF, 0x7FFFFFFF)
    return out


def sample_dtype(format_code: int, byte_order: str = ">") -> np.dtype:
    """numpy dtype of the stored samples (IBM float is read as ``u4`` and converted afterwards)."""
    if format_code in _KNOWN_BUT_UNSUPPORTED:
        raise SegyError(f"sample format {format_code} ({_KNOWN_BUT_UNSUPPORTED[format_code]}) is not supported")
    if format_code not in SAMPLE_FORMATS:
        raise SegyError(f"unknown sample format code {format_code}")
    ch = SAMPLE_FORMATS[format_code][1]
    return np.dtype(ch if ch.endswith("1") else byte_order + ch)


def decode_samples(stored: np.ndarray, format_code: int) -> np.ndarray:
    """Stored sample array (as read with :func:`sample_dtype`) to native float32."""
    if format_code == 1:
        return ibm_to_float(stored.astype(np.uint32, copy=False))
    return stored.astype(np.float32)


def encode_samples(values: np.ndarray, format_code: int, byte_order: str = ">") -> bytes:
    """float array to the bytes of a SEG-Y trace. Integer formats round to nearest and clip to the range of the
    type (NaN becomes 0); float formats keep NaN; IBM turns NaN into 0."""
    dt = sample_dtype(format_code, byte_order)
    v = np.asarray(values)
    if format_code == 1:
        return float_to_ibm(np.nan_to_num(v.astype(np.float64), nan=0.0)).astype(byte_order + "u4").tobytes()
    if dt.kind in "iu":
        info = np.iinfo(dt)
        r = np.rint(np.nan_to_num(v.astype(np.float64), nan=0.0, posinf=float(info.max), neginf=float(info.min)))
        return np.clip(r, float(info.min), float(info.max)).astype(dt).tobytes()
    return v.astype(dt).tobytes()


# --------------------------------------------------------------------------------------------
# Scalars, coordinates, times
# --------------------------------------------------------------------------------------------
def scalar_factor(scalar) -> np.ndarray:
    """Multiplier for a SEG-Y scalar field: ``+n`` -> n (multiply), ``-n`` -> 1/n (divide), ``0`` -> 1."""
    s = np.asarray(scalar, dtype=np.float64)
    safe = np.where(s == 0, 1.0, s)
    return np.where(s > 0, s, np.where(s < 0, 1.0 / np.abs(safe), 1.0))


@dataclass
class Coordinates:
    """Per-trace positions. ``kind`` is ``"geographic"`` (x = longitude, y = latitude, degrees), ``"projected"``
    (x = easting, y = northing, metres unless ``unit`` says ``"ft"``) or ``"unknown"`` (scaled values, no units).
    Traces with no position (both coordinates zero, or out of range for geographic values) are NaN."""

    x: np.ndarray
    y: np.ndarray
    kind: str
    unit: str
    pair: str


def _dms_to_degrees(v: np.ndarray) -> np.ndarray:
    sign = np.where(v < 0, -1.0, 1.0)
    a = np.abs(v)
    ddd = np.floor(a / 1e4)
    mm = np.floor((a - ddd * 1e4) / 1e2)
    ss = a - ddd * 1e4 - mm * 1e2
    return sign * (ddd + mm / 60.0 + ss / 3600.0)


def scaled_coordinates(headers: np.ndarray, pair: str = "source", *, measurement_system: int = 1, metres: bool = True) -> Coordinates:
    """Positions from the trace headers: the coordinate scalar (bytes 71-72) applied, then the units code (bytes 89-90).

    ``pair``: ``"source"`` (bytes 73-80), ``"group"`` (81-88) or ``"cdp"`` (181-188). Units code 1 = length (metres
    or feet according to the binary header's measurement system; ``metres=True`` converts feet), 2 = seconds of arc,
    3 = decimal degrees, 4 = packed DDDMMSS.ss. Section 7.1 gives these codes. If the codes differ inside the
    block, the most common one is kept and the other traces are NaN."""
    names = {"source": ("source_x", "source_y"), "group": ("group_x", "group_y"), "cdp": ("cdp_x", "cdp_y")}
    if pair not in names:
        raise ValueError("pair must be 'source', 'group' or 'cdp'")
    n = len(headers)
    if n == 0:
        return Coordinates(np.zeros(0), np.zeros(0), "unknown", "unknown", pair)
    fac = scalar_factor(headers["coordinate_scalar"])
    x = headers[names[pair][0]].astype(np.float64) * fac
    y = headers[names[pair][1]].astype(np.float64) * fac
    codes = headers["coordinate_units"].astype(np.int64)
    vals, counts = np.unique(codes, return_counts=True)
    code = int(vals[np.argmax(counts)])
    ok = codes == code
    if not ok.all():
        log.warning("SEG-Y: coordinate units differ inside a block; keeping code %d (%d of %d traces)", code, int(ok.sum()), n)
    if code == 2:
        x, y, kind, unit = x / 3600.0, y / 3600.0, "geographic", "degrees"
    elif code == 3:
        kind, unit = "geographic", "degrees"
    elif code == 4:
        x, y, kind, unit = _dms_to_degrees(x), _dms_to_degrees(y), "geographic", "degrees"
    elif code == 1:
        kind, unit = "projected", "m"
        if measurement_system == 2:
            if metres:
                x, y = x * FEET_TO_METRES, y * FEET_TO_METRES
            else:
                unit = "ft"
    else:
        kind, unit = "unknown", "unknown"
    bad = ~ok | ((headers[names[pair][0]] == 0) & (headers[names[pair][1]] == 0))
    if kind == "geographic":
        bad |= (np.abs(x) > 180.0) | (np.abs(y) > 90.0)
    x = np.where(bad, np.nan, x)
    y = np.where(bad, np.nan, y)
    return Coordinates(x, y, kind, unit, pair)


def trace_times(headers: np.ndarray) -> np.ndarray:
    """UTC-style epoch seconds from the year, day-of-year, hour, minute, second fields (bytes 157-166); NaN where
    the fields are unset or out of range. Whole seconds only: SEG-Y rev 1 has no sub-second field. The time basis
    code (bytes 167-168: 1 local, 2 GMT, 3 other, 4 UTC) is not applied; read ``headers["time_basis"]`` if it matters."""
    year = headers["year"].astype(np.int64)
    doy = headers["day_of_year"].astype(np.int64)
    hh, mm, ss = (headers[k].astype(np.int64) for k in ("hour", "minute", "second"))
    ok = (year >= 1900) & (year <= 2200) & (doy >= 1) & (doy <= 366) & (hh >= 0) & (hh < 24) & (mm >= 0) & (mm < 60) & (ss >= 0) & (ss <= 60)
    y = np.where(ok, year, 1970)
    days = (y - 1970).astype("M8[Y]").astype("M8[D]").astype(np.int64) + (np.where(ok, doy, 1) - 1)
    t = days * 86400.0 + hh * 3600.0 + mm * 60.0 + ss
    return np.where(ok, t, np.nan)


def epoch_to_fields(t: float) -> Dict[str, int]:
    """Epoch seconds to the trace header time fields (UTC, time basis 4)."""
    import time as _time

    g = _time.gmtime(int(np.floor(t)))
    return {"year": g.tm_year, "day_of_year": g.tm_yday, "hour": g.tm_hour, "minute": g.tm_min, "second": g.tm_sec, "time_basis": 4}


# --------------------------------------------------------------------------------------------
# Byte order detection
# --------------------------------------------------------------------------------------------
def detect_byte_order(binary_header: bytes, file_size: Optional[int] = None) -> str:
    """``">"`` (big-endian, the standard) or ``"<"`` for a 400-byte binary header.

    1. If the rev 2 byte-order constant at bytes 3297-3300 reads 0x01020304 one way, that is the answer
       (0x02010403 means byte pairs swapped, which is not supported).
    2. Otherwise both readings are scored: the sample format code must be a known code (decisive: a
       little-endian file read big-endian gives 256, 512, 768, ..., none of them valid), the fixed length flag
       must be 0 or 1, the extended header count small, and for a fixed length file the file size must be a
       whole number of traces. Ties go to big-endian."""
    if len(binary_header) < BINARY_HEADER_BYTES:
        raise SegyError("binary header too short")
    magic = struct.unpack_from(">I", binary_header, 3297 - 3201)[0]
    if magic == BYTE_ORDER_MAGIC:
        return ">"
    if magic == 0x04030201:
        return "<"
    if magic == 0x02010403:
        raise SegyError("byte-pair-swapped SEG-Y (byte order constant 0x02010403) is not supported")
    scores = {}
    for order in (">", "<"):
        h = parse_binary_header(binary_header, order)
        s = 0
        fmt_ok = h.format_code in SAMPLE_FORMATS or h.format_code in _KNOWN_BUT_UNSUPPORTED
        s += 4 if fmt_ok else -100
        s += 1 if h.sample_interval_us > 0 else 0
        s += 1 if h.samples_per_trace > 0 else 0
        s += 2 if h.fixed_length_flag in (0, 1) else -2
        s += 1 if -1 <= h.n_extended_text <= 64 else -1
        if file_size is not None and fmt_ok and h.fixed_length_flag == 1 and h.samples_per_trace > 0 and h.n_extended_text >= 0:
            bps = SAMPLE_FORMATS.get(h.format_code, ("", "", 4))[2]
            rec = TRACE_HEADER_BYTES + h.samples_per_trace * bps
            body = file_size - DATA_START_NO_EXT - TEXT_HEADER_BYTES * h.n_extended_text
            if body >= 0 and body % rec == 0:
                s += 4
        scores[order] = s
    if scores[">"] < -50 and scores["<"] < -50:
        raise SegyError("not a SEG-Y file: the sample format code in the binary header is not valid in either byte order")
    return "<" if scores["<"] > scores[">"] else ">"


# --------------------------------------------------------------------------------------------
# Reader
# --------------------------------------------------------------------------------------------
@dataclass
class TraceBlock:
    """A run of traces. ``data`` is float32 (n_traces, max samples): shorter traces are padded with NaN."""

    start: int
    headers: np.ndarray
    data: np.ndarray
    n_samples: np.ndarray

    def __len__(self) -> int:
        return int(self.data.shape[0])


class SegyFile:
    """An open SEG-Y file, read lazily.

    >>> with SegyFile("line.sgy") as sgy:                 # doctest: +SKIP
    ...     print(sgy.summary())
    ...     for block in sgy.iter_blocks():                # a few thousand traces at a time
    ...         process(block.data)
    ...     h, s = sgy.trace(1234)                         # random access

    ``byte_order`` (``">"`` / ``"<"``), ``text_encoding`` (``"ebcdic"`` / ``"ascii"``), ``sample_format`` and
    ``samples_per_trace`` override what the headers say: for the occasional file whose headers are wrong.

    Truncated files: only whole traces count. ``truncated`` is True when bytes are left over after the last whole
    trace; a warning is logged and the partial trace is ignored.
    """

    def __init__(self, path, *, byte_order: Optional[str] = None, text_encoding: Optional[str] = None,
                 sample_format: Optional[int] = None, samples_per_trace: Optional[int] = None,
                 block_bytes: int = 32 * 1024 * 1024):
        self.path = os.fspath(path)
        self.block_bytes = int(block_bytes)
        self._f = open(self.path, "rb")
        try:
            self._open(byte_order, text_encoding, sample_format, samples_per_trace)
        except Exception:
            self._f.close()
            raise

    # -- open ------------------------------------------------------------------------------
    def _open(self, byte_order, text_encoding, sample_format, samples_per_trace):
        f = self._f
        f.seek(0, os.SEEK_END)
        self.file_size = f.tell()
        f.seek(0)
        head = f.read(DATA_START_NO_EXT)
        if len(head) < DATA_START_NO_EXT:
            raise SegyError(f"file is {len(head)} bytes: too short for the 3200 + 400 byte file headers")
        raw_text, raw_bin = head[:TEXT_HEADER_BYTES], head[TEXT_HEADER_BYTES:]
        self.textual_header, self.text_encoding = decode_text_header(raw_text, text_encoding)
        if byte_order is None:
            byte_order = detect_byte_order(raw_bin, self.file_size)
        elif byte_order in ("big", "little"):
            byte_order = ">" if byte_order == "big" else "<"
        if byte_order not in (">", "<"):
            raise ValueError("byte_order must be '>' or '<'")
        self.byte_order = byte_order
        self.binary_header = parse_binary_header(raw_bin, byte_order)
        bh = self.binary_header
        self.format_code = int(sample_format if sample_format is not None else bh.format_code)
        self._sdtype = sample_dtype(self.format_code, byte_order)  # raises on unknown / unsupported
        self.bytes_per_sample = SAMPLE_FORMATS[self.format_code][2]
        self.header_dtype = trace_header_dtype(byte_order)
        self.revision = (bh.revision_major, bh.revision_minor)

        # extended textual headers (section 6)
        self.extended_text: List[str] = []
        pos = DATA_START_NO_EXT
        n_ext = bh.n_extended_text
        if n_ext > 0:
            for _ in range(n_ext):
                rec = f.read(TEXT_HEADER_BYTES)
                if len(rec) < TEXT_HEADER_BYTES:
                    raise SegyError("file ends inside the extended textual headers")
                self.extended_text.append(decode_text_header(rec, self.text_encoding)[0])
                pos += TEXT_HEADER_BYTES
        elif n_ext == -1:  # variable number, the last one holds the ((SEG: EndText)) stanza (section 6.2)
            while True:
                rec = f.read(TEXT_HEADER_BYTES)
                if len(rec) < TEXT_HEADER_BYTES:
                    raise SegyError("file ends inside the extended textual headers (no EndText stanza found)")
                text = decode_text_header(rec, self.text_encoding)[0]
                self.extended_text.append(text)
                pos += TEXT_HEADER_BYTES
                if "((SEG:EndText))" in text.replace(" ", ""):
                    break
        self.data_start = pos

        # samples per trace, sample interval
        spt = bh.samples_per_trace
        if bh.revision_major >= 2 and bh.ext_samples_per_trace:
            spt = bh.ext_samples_per_trace
        self._spt_binary = int(samples_per_trace if samples_per_trace is not None else spt)
        self._override_spt = samples_per_trace is not None
        self._interval_from_ext = bool(bh.revision_major >= 2 and bh.ext_sample_interval_us)
        self.binary_sample_interval_us = float(bh.ext_sample_interval_us) if self._interval_from_ext else float(bh.sample_interval_us)

        self._offsets: Optional[np.ndarray] = None
        self._nsamp: Optional[np.ndarray] = None
        self._n_traces: Optional[int] = None
        self.truncated = False
        self._pair: Optional[str] = None
        self.fixed_length = bool(bh.fixed_length_flag == 1)
        if self.fixed_length:
            self._setup_fixed()
        # variable length files are indexed on first use

    def _first_trace_nsamples(self) -> int:
        self._f.seek(self.data_start + 114)
        b = self._f.read(2)
        return struct.unpack(self.byte_order + "H", b)[0] if len(b) == 2 else 0

    def _setup_fixed(self):
        body = self.file_size - self.data_start
        candidates = [self._spt_binary] if self._override_spt else [self._spt_binary, self._first_trace_nsamples()]
        chosen = None
        for c in candidates:
            if c > 0 and body >= 0 and body % (TRACE_HEADER_BYTES + c * self.bytes_per_sample) == 0:
                chosen = c
                break
        if chosen is None:
            chosen = next((c for c in candidates if c > 0), 0)
        if chosen == 0:
            # flag says fixed but no usable sample count: fall back to scanning the headers
            log.warning("SEG-Y: fixed length flag set but no sample count in the headers; scanning trace headers")
            self.fixed_length = False
            return
        if chosen != self._spt_binary:
            log.warning("SEG-Y: binary header says %d samples per trace but the file size fits %d (trace header); using %d",
                        self._spt_binary, chosen, chosen)
        self._spt = int(chosen)
        self._rec_size = TRACE_HEADER_BYTES + self._spt * self.bytes_per_sample
        self._n_traces = max(body, 0) // self._rec_size
        if body > 0 and body % self._rec_size:
            self.truncated = True
            log.warning("SEG-Y: %s ends inside a trace (%d stray bytes); %d whole traces readable",
                        os.path.basename(self.path), body % self._rec_size, self._n_traces)

    def _ensure_index(self):
        """Variable length files: find every trace by hopping from header to header (reads 2 bytes per trace)."""
        if self.fixed_length or self._offsets is not None:
            return
        f, order, bps, size = self._f, self.byte_order, self.bytes_per_sample, self.file_size
        offs, ns = array("q"), array("i")
        pos = self.data_start
        unpack = struct.Struct(order + "H").unpack
        fallback = self._spt_binary
        f.seek(pos)
        while pos + TRACE_HEADER_BYTES <= size:
            f.seek(pos + 114)
            n = unpack(f.read(2))[0]
            if n == 0:
                n = fallback
            end = pos + TRACE_HEADER_BYTES + n * bps
            if end > size:
                self.truncated = True
                log.warning("SEG-Y: %s ends inside trace %d; %d whole traces readable", os.path.basename(self.path), len(offs), len(offs))
                break
            offs.append(pos)
            ns.append(n)
            pos = end
        else:
            if pos < size:
                self.truncated = True
                log.warning("SEG-Y: %d stray bytes after the last whole trace", size - pos)
        self._offsets = np.frombuffer(offs, dtype=np.int64) if len(offs) else np.zeros(0, np.int64)
        self._nsamp = np.frombuffer(ns, dtype=np.int32) if len(ns) else np.zeros(0, np.int32)
        self._n_traces = len(offs)

    # -- basic info ------------------------------------------------------------------------
    @property
    def n_traces(self) -> int:
        if self._n_traces is None:
            self._ensure_index()
        return int(self._n_traces or 0)

    def __len__(self) -> int:
        return self.n_traces

    @property
    def samples_per_trace(self) -> int:
        """Samples in the longest trace (all traces for a fixed length file)."""
        if self.fixed_length:
            return self._spt
        self._ensure_index()
        return int(self._nsamp.max()) if self._nsamp is not None and self._nsamp.size else self._spt_binary

    @property
    def measurement_system(self) -> int:
        return int(self.binary_header.measurement_system)

    def summary(self) -> str:
        bh = self.binary_header
        return (
            f"{os.path.basename(self.path)}: SEG-Y rev {self.revision[0]}.{self.revision[1]}, "
            f"{'big' if self.byte_order == '>' else 'little'}-endian, text {self.text_encoding}, "
            f"{SAMPLE_FORMATS[self.format_code][0]}, {self.n_traces} traces, "
            f"{'fixed' if self.fixed_length else 'variable'} length ({self.samples_per_trace} samples max), "
            f"interval {self.binary_sample_interval_us:g} us{', TRUNCATED' if self.truncated else ''}"
        )

    # -- reading ---------------------------------------------------------------------------
    def _check_range(self, start: int, stop: Optional[int]) -> Tuple[int, int]:
        n = self.n_traces
        start = int(start)
        if start < 0:
            start += n
        stop = n if stop is None else int(stop)
        if stop < 0:
            stop += n
        start, stop = max(0, min(start, n)), max(0, min(stop, n))
        return start, max(start, stop)

    def _block_size(self) -> int:
        if self.fixed_length:
            avg = self._rec_size
        else:
            self._ensure_index()
            avg = TRACE_HEADER_BYTES + (float(self._nsamp.mean()) if self._nsamp.size else 0.0) * self.bytes_per_sample
        # the float32 copy needs memory too, so budget for stored bytes plus the decoded block
        per = avg + (avg - TRACE_HEADER_BYTES) * (4.0 / self.bytes_per_sample) + 1
        return max(1, int(self.block_bytes // per))

    def _read_block(self, a: int, b: int) -> TraceBlock:
        """Traces ``a`` to ``b`` (exclusive), already range checked."""
        n = b - a
        f = self._f
        if n == 0:
            return TraceBlock(a, np.zeros(0, self.header_dtype), np.zeros((0, 0), np.float32), np.zeros(0, np.int32))
        if self.fixed_length:
            rec = np.dtype([("h", self.header_dtype), ("s", self._sdtype, (self._spt,))])
            f.seek(self.data_start + a * self._rec_size)
            buf = f.read(n * self._rec_size)
            arr = np.frombuffer(buf, dtype=rec, count=n)
            headers = arr["h"].copy()
            data = decode_samples(arr["s"], self.format_code)
            return TraceBlock(a, headers, data, np.full(n, self._spt, np.int32))
        self._ensure_index()
        offs, ns = self._offsets[a:b], self._nsamp[a:b]
        base = int(offs[0])
        end = int(offs[-1]) + TRACE_HEADER_BYTES + int(ns[-1]) * self.bytes_per_sample
        f.seek(base)
        buf = f.read(end - base)
        width = int(ns.max())
        headers = np.zeros(n, self.header_dtype)
        data = np.full((n, width), np.nan, np.float32)
        for i in range(n):
            o = int(offs[i]) - base
            k = int(ns[i])
            headers[i] = np.frombuffer(buf, self.header_dtype, count=1, offset=o)[0]
            data[i, :k] = decode_samples(np.frombuffer(buf, self._sdtype, count=k, offset=o + TRACE_HEADER_BYTES), self.format_code)
        return TraceBlock(a, headers, data, ns.astype(np.int32))

    def iter_blocks(self, block_traces: Optional[int] = None, start: int = 0, stop: Optional[int] = None) -> Iterator[TraceBlock]:
        """Yield :class:`TraceBlock` objects of up to ``block_traces`` traces (default: about ``block_bytes`` of file)."""
        a, b = self._check_range(start, stop)
        step = int(block_traces) if block_traces else self._block_size()
        while a < b:
            e = min(a + step, b)
            yield self._read_block(a, e)
            a = e

    def read(self, start: int = 0, stop: Optional[int] = None, step: int = 1) -> TraceBlock:
        """Traces ``start:stop:step`` as one block. Reads in bounded pieces, but the result is held in memory:
        use ``step`` or a short range for big files."""
        if step < 1:
            raise ValueError("step must be 1 or more")
        a, b = self._check_range(start, stop)
        if step == 1 and b - a <= self._block_size():
            return self._read_block(a, b)
        heads, datas, nss = [], [], []
        for blk in self.iter_blocks(start=a, stop=b):
            sel = np.arange((-(blk.start - a)) % step, len(blk), step)
            if sel.size:
                heads.append(blk.headers[sel])
                datas.append(blk.data[sel])
                nss.append(blk.n_samples[sel])
        if not heads:
            return TraceBlock(a, np.zeros(0, self.header_dtype), np.zeros((0, 0), np.float32), np.zeros(0, np.int32))
        width = max(d.shape[1] for d in datas)
        data = np.full((sum(len(d) for d in datas), width), np.nan, np.float32)
        r = 0
        for d in datas:
            data[r : r + len(d), : d.shape[1]] = d
            r += len(d)
        return TraceBlock(a, np.concatenate(heads), data, np.concatenate(nss))

    def read_headers(self, start: int = 0, stop: Optional[int] = None, step: int = 1) -> np.ndarray:
        """Trace headers only (structured array, :data:`TRACE_FIELD_NAMES`), without reading samples where possible."""
        a, b = self._check_range(start, stop)
        if step < 1:
            raise ValueError("step must be 1 or more")
        idx = np.arange(a, b, step)
        out = np.zeros(idx.size, self.header_dtype)
        for k, i in enumerate(idx):
            out[k] = self._read_header(int(i))
        return out

    def _offset_of(self, i: int) -> int:
        if self.fixed_length:
            return self.data_start + i * self._rec_size
        self._ensure_index()
        return int(self._offsets[i])

    def _read_header(self, i: int) -> np.void:
        self._f.seek(self._offset_of(i))
        raw = self._f.read(TRACE_HEADER_BYTES)
        return np.frombuffer(raw, self.header_dtype, count=1)[0]

    def trace(self, i: int) -> Tuple[np.void, np.ndarray]:
        """Random access: ``(header, samples)`` of trace ``i`` (negative counts from the end)."""
        n = self.n_traces
        if i < 0:
            i += n
        if not 0 <= i < n:
            raise IndexError(f"trace {i} out of range (0..{n - 1})")
        blk = self._read_block(i, i + 1)
        return blk.headers[0], blk.data[0, : int(blk.n_samples[0])]

    # -- per trace quantities ----------------------------------------------------------------
    def sample_interval_s(self, headers: np.ndarray) -> np.ndarray:
        """Sample interval in seconds per trace: the trace header (bytes 117-118) if set, else the binary header.
        A rev 2 file that carries the extended (float64) interval in its binary header uses that for every trace."""
        us = headers["sample_interval_us"].astype(np.float64)
        us = np.where(us > 0, us, self.binary_sample_interval_us)
        if self._interval_from_ext:
            us = np.full(us.shape, self.binary_sample_interval_us)
        return us * 1e-6

    def delay_s(self, headers: np.ndarray) -> np.ndarray:
        """Delay recording time (bytes 109-110) in seconds, with the time scalar (bytes 215-216) applied: the two-way
        time from the source firing to the first sample. May be negative."""
        return headers["delay_recording_time"].astype(np.float64) * scalar_factor(headers["time_scalar"]) * 1e-3

    def water_depth_m(self, headers: np.ndarray, which: str = "source") -> np.ndarray:
        """Water depth (bytes 61-64 source, 65-68 group) in metres: elevation scalar applied, feet converted if the
        binary header says feet. 0 (no value) becomes NaN."""
        v = headers["water_depth_source" if which == "source" else "water_depth_group"].astype(np.float64)
        v = v * scalar_factor(headers["elevation_scalar"])
        if self.measurement_system == 2:
            v = v * FEET_TO_METRES
        return np.where(headers["water_depth_source" if which == "source" else "water_depth_group"] == 0, np.nan, v)

    def times(self, headers: np.ndarray) -> np.ndarray:
        """Epoch seconds from the trace header date and time fields (see :func:`trace_times`)."""
        return trace_times(headers)

    def detect_coordinate_pair(self) -> str:
        """Which coordinate pair holds positions: the first of source (73-80), group (81-88), CDP (181-188) that is
        not all zero in up to 200 traces spread over the file. Falls back to ``"source"``."""
        if self._pair is not None:
            return self._pair
        n = self.n_traces
        pair = "source"
        if n:
            idx = np.unique(np.linspace(0, n - 1, min(n, 200)).astype(int))
            hs = np.zeros(idx.size, self.header_dtype)
            for k, i in enumerate(idx):
                hs[k] = self._read_header(int(i))
            for cand, (xn, yn) in (("source", ("source_x", "source_y")), ("group", ("group_x", "group_y")), ("cdp", ("cdp_x", "cdp_y"))):
                if np.any(hs[xn] != 0) or np.any(hs[yn] != 0):
                    pair = cand
                    break
        self._pair = pair
        return pair

    def coordinates(self, headers: np.ndarray, pair: str = "auto", metres: bool = True) -> Coordinates:
        """Per-trace positions as degrees or metres; see :func:`scaled_coordinates`. ``pair="auto"`` uses
        :meth:`detect_coordinate_pair`."""
        if pair == "auto":
            pair = self.detect_coordinate_pair()
        return scaled_coordinates(headers, pair, measurement_system=self.measurement_system, metres=metres)

    # -- housekeeping ----------------------------------------------------------------------
    def close(self):
        if not self._f.closed:
            self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):  # pragma: no cover - best effort so Windows does not keep the file locked
        try:
            self.close()
        except Exception:
            pass


# --------------------------------------------------------------------------------------------
# Writer
# --------------------------------------------------------------------------------------------
_TIME_SCALARS = (-10000, -1000, -100, -10)  # try the finest resolution that fits in 16 bits


def _fit_scalar(value: float, bits: int = 16, candidates: Sequence[int] = _TIME_SCALARS) -> Tuple[int, int]:
    """``(stored integer, scalar)`` so that stored x factor(scalar) ~ value, with the finest allowed resolution."""
    lim = (1 << (bits - 1)) - 1
    for s in candidates:
        v = int(round(value * -s))
        if abs(v) <= lim:
            return v, s
    for s in (1, 10, 100, 1000, 10000):
        v = int(round(value / s))
        if abs(v) <= lim:
            return v, s
    raise SegyError(f"value {value} does not fit a {bits}-bit SEG-Y field with any allowed scalar")


class SegyWriter:
    """Write a SEG-Y file trace by trace.

    >>> with SegyWriter("out.sgy", sample_interval_us=50, samples_per_trace=2000) as w:   # doctest: +SKIP
    ...     w.write_trace(samples, x=lon, y=lat, delay_s=0.012, water_depth_m=41.5, time=t)

    Defaults produce a rev 1 file as the standard describes it: big-endian, EBCDIC textual header with the revision
    card, IEEE float samples (format 5), trace headers numbered from 1. ``byte_order="<"`` writes little-endian,
    which rev 1 says is not conforming; with ``revision=(2, 0)`` it also writes the byte-order constant of rev 2.
    ``samples_per_trace=None`` writes a variable length file (fixed length flag 0); the first trace's length is then
    put in the binary header.

    ``write_trace`` keyword arguments:

    * ``x, y`` with ``coordinate_units`` ``"arc_seconds"`` (default; x = longitude, y = latitude in degrees, stored as
      seconds of arc with scalar -1000, about 3 cm), ``"decimal_degrees"`` (scalar -10000: only about 11 m, because the
      scalar values the standard lists stop at 10000) or ``"length"`` (metres, scalar -100). Written to source and group
      coordinates (``position_in``).
    * ``delay_s`` (delay recording time, bytes 109-110, in ms with the time scalar chosen for resolution),
      ``water_depth_m`` (bytes 61-68, scalar -100), ``time`` (epoch seconds, UTC; whole seconds are stored),
      ``sample_interval_us`` (if it differs from the binary header).
    * any trace header field by name (see :data:`TRACE_FIELD_NAMES`), written as given (integers).
    """

    def __init__(self, path, *, sample_interval_us: float, samples_per_trace: Optional[int] = None, sample_format: int = 5,
                 byte_order: str = ">", text_encoding: str = "ebcdic", text_lines: Union[None, str, Sequence[str]] = None,
                 measurement_system: int = 1, revision: Tuple[int, int] = (1, 0), binary: Optional[dict] = None,
                 extended_text: Optional[Sequence[str]] = None):
        if byte_order not in (">", "<"):
            raise ValueError("byte_order must be '>' or '<'")
        if sample_format not in SAMPLE_FORMATS:
            sample_dtype(sample_format)  # raises the right error
        self.path = os.fspath(path)
        self.byte_order = byte_order
        self.sample_format = int(sample_format)
        self.revision = (int(revision[0]), int(revision[1]))
        self.sample_interval_us = float(sample_interval_us)
        self._spt = samples_per_trace
        self._hdr_dt = trace_header_dtype(byte_order)
        self._n = 0
        interval_int = int(round(self.sample_interval_us))
        bin_vals = dict(sample_interval_us=interval_int if interval_int <= 65535 else 0, orig_sample_interval_us=interval_int if interval_int <= 65535 else 0,
                        samples_per_trace=0, format_code=self.sample_format, measurement_system=measurement_system,
                        revision_major=self.revision[0], revision_minor=self.revision[1],
                        fixed_length_flag=1 if samples_per_trace else 0, n_extended_text=len(extended_text) if extended_text else 0)
        if samples_per_trace:
            if samples_per_trace > 65535:
                if self.revision[0] < 2:
                    raise SegyError("more than 65535 samples per trace needs revision 2 (extended sample count at bytes 3269-3272)")
                bin_vals["ext_samples_per_trace"] = int(samples_per_trace)
            else:
                bin_vals["samples_per_trace"] = int(samples_per_trace)
                bin_vals["orig_samples_per_trace"] = int(samples_per_trace)
        if self.revision[0] >= 2:
            bin_vals["byte_order_magic"] = BYTE_ORDER_MAGIC
            if interval_int > 65535 or self.sample_interval_us != interval_int:
                bin_vals["ext_sample_interval_us"] = self.sample_interval_us
        elif interval_int > 65535:
            raise SegyError("sample interval above 65535 us needs revision 2")
        if binary:
            bin_vals.update(binary)
        self.binary_header = BinaryHeader(**bin_vals)
        self._f = open(self.path, "wb")
        try:
            self._f.write(encode_text_header(text_lines, text_encoding))
            self._f.write(pack_binary_header(self.binary_header, byte_order))
            for rec in extended_text or []:
                self._f.write(_ext_record(rec, text_encoding))
        except Exception:
            self._f.close()
            raise

    @property
    def n_traces(self) -> int:
        return self._n

    def write_trace(self, samples, *, x: Optional[float] = None, y: Optional[float] = None, coordinate_units: str = "arc_seconds",
                    position_in: Sequence[str] = ("source", "group"), delay_s: Optional[float] = None,
                    water_depth_m: Optional[float] = None, time: Optional[float] = None,
                    sample_interval_us: Optional[float] = None, **fields):
        s = np.asarray(samples)
        if s.ndim != 1:
            raise ValueError("samples must be 1-D")
        n = s.shape[0]
        if self._spt is not None and n != self._spt:
            raise SegyError(f"fixed length file expects {self._spt} samples, got {n}")
        if self._spt is None and self._n == 0:
            self._patch_samples_per_trace(n)
        rec = np.zeros(1, self._hdr_dt)
        h = rec[0]
        vals: Dict[str, int] = {"trace_seq_line": self._n + 1, "trace_seq_file": self._n + 1, "trace_id_code": 1,
                                "n_samples": n if n <= 65535 else 0}
        if n > 65535 and not (self._spt is not None and self.revision[0] >= 2):
            raise SegyError("more than 65535 samples in a trace needs a fixed length revision 2 file")
        si = self.sample_interval_us if sample_interval_us is None else float(sample_interval_us)
        vals["sample_interval_us"] = int(round(si)) if si <= 65535 else 0
        if x is not None and y is not None:
            vals.update(_encode_position(x, y, coordinate_units, position_in))
        elif (x is None) != (y is None):
            raise ValueError("give both x and y, or neither")
        if delay_s is not None:
            v, sc = _fit_scalar(delay_s * 1e3)
            vals["delay_recording_time"], vals["time_scalar"] = v, sc
        if water_depth_m is not None:
            v = int(round(water_depth_m * 100.0))
            vals["water_depth_source"] = vals["water_depth_group"] = v
            vals["elevation_scalar"] = -100
        if time is not None and np.isfinite(time):
            vals.update(epoch_to_fields(float(time)))
        for k, v in fields.items():
            if k not in _TRACE_FIELD_INFO:
                raise TypeError(f"unknown trace header field {k!r}")
            vals[k] = v
        for k, v in vals.items():
            _, size, kind, _n = _TRACE_FIELD_INFO[k]
            if kind == "V":
                h[k] = v
                continue
            bits = 8 * size
            lo, hi = (0, (1 << bits) - 1) if kind == "u" else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
            iv = int(v)
            if not lo <= iv <= hi:
                raise SegyError(f"trace header field {k}={iv} does not fit in {size} bytes")
            h[k] = iv
        self._f.write(rec.tobytes())
        self._f.write(encode_samples(s, self.sample_format, self.byte_order))
        self._n += 1

    def write_traces(self, data, **per_trace):
        """Write a 2-D array (traces x samples). Each keyword is a scalar (same for every trace) or a sequence with one
        value per trace, e.g. ``write_traces(data, x=lon, y=lat, delay_s=delay, time=t)``. NaN values in ``x`` / ``y`` /
        ``delay_s`` / ``water_depth_m`` / ``time`` are skipped for that trace."""
        d = np.asarray(data)
        if d.ndim != 2:
            raise ValueError("data must be 2-D (traces x samples)")
        n = d.shape[0]
        cols = {}
        for k, v in per_trace.items():
            if isinstance(v, str) or np.ndim(v) == 0:
                cols[k] = [v] * n
            else:
                if len(v) != n:
                    raise ValueError(f"{k}: {len(v)} values for {n} traces")
                cols[k] = v
        for i in range(n):
            kw = {k: (v[i].item() if isinstance(v[i], np.generic) else v[i]) for k, v in cols.items()}
            for k in ("x", "y", "delay_s", "water_depth_m", "time"):
                if k in kw and isinstance(kw[k], float) and not np.isfinite(kw[k]):
                    kw.pop(k)
            if "x" in kw and "y" not in kw:
                kw.pop("x")
            if "y" in kw and "x" not in kw:
                kw.pop("y")
            self.write_trace(d[i], **kw)

    def _patch_samples_per_trace(self, n: int):
        if n > 65535:
            return
        self.binary_header.samples_per_trace = n
        self.binary_header.orig_samples_per_trace = n
        here = self._f.tell()
        self._f.seek(TEXT_HEADER_BYTES)
        self._f.write(pack_binary_header(self.binary_header, self.byte_order))
        self._f.seek(here)

    def close(self):
        if not self._f.closed:
            self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _ext_record(text: str, encoding: str) -> bytes:
    raw = "".join(ln[:80].ljust(80) for ln in (text.split("\n") + [""] * 40)[:40])
    return raw.encode("cp037" if encoding == "ebcdic" else "ascii", errors="replace")


def _encode_position(x: float, y: float, units: str, position_in: Sequence[str]) -> Dict[str, int]:
    if units == "arc_seconds":
        sc, code, mul = -1000, 2, 3600.0 * 1000.0
    elif units == "decimal_degrees":
        sc, code, mul = -10000, 3, 10000.0
    elif units == "length":
        sc, code, mul = -100, 1, 100.0
    else:
        raise ValueError("coordinate_units must be 'arc_seconds', 'decimal_degrees' or 'length'")
    xv, yv = round(float(x) * mul), round(float(y) * mul)
    out = {"coordinate_scalar": sc, "coordinate_units": code}
    names = {"source": ("source_x", "source_y"), "group": ("group_x", "group_y"), "cdp": ("cdp_x", "cdp_y")}
    for p in position_in:
        if p not in names:
            raise ValueError("position_in entries must be 'source', 'group' or 'cdp'")
        out[names[p][0]], out[names[p][1]] = int(xv), int(yv)
    return out


def write_segy(path, data, *, sample_interval_us: float, **kwargs) -> int:
    """Write a 2-D array (traces x samples) as a fixed length SEG-Y file. Keywords as :class:`SegyWriter` plus the
    per-trace keywords of :meth:`SegyWriter.write_traces` given as ``per_trace={...}``. Returns the trace count."""
    d = np.asarray(data)
    per_trace = kwargs.pop("per_trace", {})
    with SegyWriter(path, sample_interval_us=sample_interval_us, samples_per_trace=d.shape[1], **kwargs) as w:
        w.write_traces(d, **per_trace)
        return w.n_traces


def read_segy(path, start: int = 0, stop: Optional[int] = None, step: int = 1, **kwargs) -> Tuple[SegyFile, TraceBlock]:
    """Convenience: open ``path`` and read ``start:stop:step`` as one block. Returns ``(file, block)``; the file is
    left open (close it, or use :class:`SegyFile` in a ``with`` block)."""
    sgy = SegyFile(path, **kwargs)
    return sgy, sgy.read(start, stop, step)
