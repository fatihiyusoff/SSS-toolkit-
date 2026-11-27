"""Synthetic side scan scene plus *independent* JSF/XTF writers for testing.

The writers pack fields at the byte offsets given in the EdgeTech JSF manual (rev R) and the
Triton XTF spec (rev X26) directly, not through the reader's struct definitions, so a layout
mistake in the readers cannot cancel out against the same mistake in the writers.
"""
from __future__ import annotations

import calendar
import struct
import time as _time

import numpy as np

T0 = 1_731_000_000  # 2024-11-07 17:20 UTC
PING_DT = 0.5  # s
SPEED = 2.5  # m/s, due north
LAT0, LON0 = 3.1234, 101.6543
WEIGHT = 5  # samples stored as round(value * 2**WEIGHT)
OBJ_GROUND = 30.0  # m, starboard
OBJ_PING = 120


def make_scene(n_pings=240, n_samples=1500, range_max=75.0, seed=1):
    rng = np.random.default_rng(seed)
    step = range_max / n_samples
    r = np.arange(n_samples) * step
    k = np.arange(n_pings)
    alt = 10.0 + 1.5 * np.sin(2 * np.pi * k / n_pings * 2)
    scene = {"n_pings": n_pings, "n_samples": n_samples, "range_max": range_max, "step": step, "alt": alt}
    for side, phase in (("port", 0.0), ("stbd", 1.3)):
        amp = np.zeros((n_pings, n_samples), np.float64)
        speckle = rng.gamma(3.0, 1 / 3.0, size=(n_pings, n_samples))
        for i in range(n_pings):
            h = alt[i]
            wc = r < h
            patch = 1 + 0.3 * np.sin(2 * np.pi * i / 60 + phase) * np.sin(2 * np.pi * r / 25 + phase)
            seabed = 50.0 * (h / np.maximum(r, h)) ** 1.5 * patch * speckle[i]
            nadir = np.where(wc, 0.0, 80.0 * np.exp(-(r - h) / 0.8))
            noise = 0.3 * np.abs(rng.standard_normal(n_samples))
            amp[i] = np.where(wc, 0.0, seabed) + nadir + noise
            if side == "stbd" and OBJ_PING <= i < OBJ_PING + 4:
                g = np.sqrt(np.maximum(r * r - h * h, 0.0))
                amp[i] = np.where((g >= 29.5) & (g < 30.5), amp[i] * 6.0, amp[i])
                amp[i] = np.where((g >= 30.5) & (g < 36.0), amp[i] * 0.08, amp[i])
        q = np.clip(np.rint(amp * 2**WEIGHT), 0, 65535).astype(np.uint16)
        scene[side + "_q"] = q
        scene[side + "_ref"] = q.astype(np.float32) * np.float32(2.0**-WEIGHT)
    return scene


KP0, KP_RATE = 4242.0, -0.002  # km at T0 and km per second (-2 m/s: the KP falls along the line)


def kp_at(t):
    return KP0 + KP_RATE * (t - T0)


def ping_state(k):
    """Navigation/attitude truth for ping index k."""
    t = T0 + PING_DT * k
    lat = LAT0 + (SPEED * PING_DT * k) / 111_320.0
    heading = 5.0 + 2.0 * np.sin(k / 20.0)
    pitch = 1.0 * np.sin(k / 15.0)
    roll = -2.0 * np.cos(k / 17.0)
    return t, lat, LON0, heading, pitch, roll


# --------------------------------------------------------------------------------------
# JSF
# --------------------------------------------------------------------------------------
def _jsf_msg(msg_type, subsystem, channel, body, seq=0):
    hdr = struct.pack("<HBBHBBBBHi", 0x1601, 13, 0, msg_type, 2, subsystem, channel, seq & 0xFF, 0, len(body))
    return hdr + body


def _jsf_sonar_body(scene, k, side, start_depth, freq_start_hz, freq_end_hz):
    q = scene[side + "_q"][k]
    n = q.shape[0]
    t, lat, lon, heading, pitch, roll = ping_state(k)
    c = 1500.0
    dt_ns = int(round(2 * scene["step"] / c * 1e9))
    h = bytearray(240)
    struct.pack_into("<i", h, 0, int(t))
    struct.pack_into("<I", h, 4, start_depth)
    struct.pack_into("<I", h, 8, k + 1)
    struct.pack_into("<H", h, 30, 0x1 | 0x8 | 0x20 | 0x200)  # position, heading, pitch/roll, depth
    struct.pack_into("<h", h, 34, 0)  # format 0: envelope
    struct.pack_into("<i", h, 80, int(round(lon * 60 * 10000)))
    struct.pack_into("<i", h, 84, int(round(lat * 60 * 10000)))
    struct.pack_into("<h", h, 88, 2)
    struct.pack_into("<H", h, 114, n)
    struct.pack_into("<I", h, 116, dt_ns)
    struct.pack_into("<H", h, 126, int(freq_start_hz / 10))
    struct.pack_into("<H", h, 128, int(freq_end_hz / 10))
    struct.pack_into("<i", h, 136, 38_000)  # depth, mm
    struct.pack_into("<i", h, 144, int(round(scene["alt"][k] * 1000)))  # altitude, mm
    struct.pack_into("<f", h, 148, c)
    struct.pack_into("<h", h, 168, WEIGHT)
    struct.pack_into("<H", h, 172, int(round(heading * 100)))
    struct.pack_into("<h", h, 174, int(round(pitch * 32768 / 180)))
    struct.pack_into("<h", h, 176, int(round(roll * 32768 / 180)))
    midnight = int(t) - int(t) % 86400
    struct.pack_into("<I", h, 200, int(round((t - midnight) * 1000)))
    struct.pack_into("<f", h, 228, 15.0)  # layback
    return bytes(h) + q.astype("<u2").tobytes()


def write_jsf(path, scene20, scene21=None, *, extras=True):
    """sub20 = 100 kHz-ish (start depth 0), sub21 = 400 kHz-ish (window starts 100 samples in)."""
    out = bytearray()
    for k in range(scene20["n_pings"]):
        t = T0 + PING_DT * k
        if extras:
            nmea = b"$GPGGA,123456.00,0307.404,N,10139.258,E,1,08,1.0,0.0,M,,M,,*00"
            out += _jsf_msg(2002, 0, 0, struct.pack("<iiB3x", int(t), 0, 1) + nmea)
            if k % 2 == 0:  # message 2101: time, ms, source, float32 KP (km), flag
                out += _jsf_msg(2101, 0, 0, struct.pack("<iiBxxxfI", int(t), 0, 3, kp_at(t), 1))
            out += _jsf_msg(2020, 0, 0, bytes(44))
            out += _jsf_msg(9999, 0, 0, b"unknown!!!")
        for ch, side in ((0, "port"), (1, "stbd")):
            out += _jsf_msg(80, 20, ch, _jsf_sonar_body(scene20, k, side, 0, 90_000, 110_000), seq=k)
        if scene21 is not None:
            for ch, side in ((0, "port"), (1, "stbd")):
                out += _jsf_msg(80, 21, ch, _jsf_sonar_body(scene21, k, side, 100, 380_000, 420_000), seq=k)
    with open(path, "wb") as f:
        f.write(out)
    return bytes(out)


# --------------------------------------------------------------------------------------
# XTF
# --------------------------------------------------------------------------------------
def _xtf_file_header(sonar_type, freq_khz, nav_units=3):
    h = bytearray(1024)
    h[0], h[1] = 123, 1
    h[2:10] = b"Isis".ljust(8, b"\0")
    h[10:18] = b"223".ljust(8, b"\0")
    h[18:34] = b"EdgeTech 4200".ljust(16, b"\0")
    struct.pack_into("<H", h, 34, sonar_type)
    struct.pack_into("<H", h, 164, nav_units)
    struct.pack_into("<H", h, 166, 2)  # sonar channels
    for i, ctype in enumerate((1, 2)):
        o = 256 + 128 * i
        h[o + 0] = ctype
        h[o + 1] = i
        struct.pack_into("<H", h, o + 2, 1)  # corrections: slant range
        struct.pack_into("<H", h, o + 4, 1)  # unipolar
        struct.pack_into("<H", h, o + 6, 2)  # bytes per sample
        h[o + 12 : o + 28] = (b"Port" if ctype == 1 else b"Stbd").ljust(16, b"\0")
        struct.pack_into("<f", h, o + 28, 5.0)
        struct.pack_into("<f", h, o + 32, float(freq_khz))
    return bytes(h)


def _xtf_ping_packet(scene, k, freq_khz, pad, port_reversed=False):
    t, lat, lon, heading, pitch, roll = ping_state(k)
    gm = _time.gmtime(t)
    blocks = []
    for ci, side in enumerate(("port", "stbd")):
        q = scene[side + "_q"][k]
        if port_reversed and side == "port":
            q = q[::-1]  # EdgeTech Discover convention: port stored far range first
        ch = bytearray(64)
        struct.pack_into("<H", ch, 0, ci)
        struct.pack_into("<f", ch, 4, scene["range_max"])  # SlantRange
        struct.pack_into("<H", ch, 26, freq_khz)
        struct.pack_into("<I", ch, 42, q.shape[0])
        struct.pack_into("<h", ch, 58, WEIGHT)
        blocks.append(bytes(ch) + q.astype("<u2").tobytes())
    body_len = 256 + sum(len(b) for b in blocks)
    total = ((body_len + 63) // 64) * 64 if pad else body_len
    p = bytearray(256)
    struct.pack_into("<HBBHHHI", p, 0, 0xFACE, 0, 0, 2, 0, 0, total)
    struct.pack_into("<HBBBBBB", p, 14, gm.tm_year, gm.tm_mon, gm.tm_mday, gm.tm_hour, gm.tm_min, gm.tm_sec, 0)
    struct.pack_into("<H", p, 22, gm.tm_yday)
    struct.pack_into("<I", p, 28, k + 1)
    struct.pack_into("<f", p, 32, 750.0)  # one-way sound speed, as some writers store it
    struct.pack_into("<dd", p, 128, lat, lon)  # ship
    struct.pack_into("<dd", p, 160, lat, lon)  # sensor
    struct.pack_into("<f", p, 184, 15.0)  # layback
    struct.pack_into("<f", p, 192, 38.0)  # sensor depth
    struct.pack_into("<f", p, 196, float(scene["alt"][k]))  # primary altitude
    struct.pack_into("<f", p, 204, pitch)
    struct.pack_into("<f", p, 208, roll)
    struct.pack_into("<f", p, 212, heading)
    pkt = bytes(p) + b"".join(blocks)
    return pkt + bytes(total - len(pkt))


def write_xtf(path, scene, *, sonar_type=24, freq_khz=100, pad=True, port_reversed=False):
    out = bytearray(_xtf_file_header(sonar_type, freq_khz))
    notes = bytearray(256)
    struct.pack_into("<HBBHHHI", notes, 0, 0xFACE, 1, 0, 0, 0, 0, 256)
    out += notes
    for k in range(scene["n_pings"]):
        att = bytearray(64)
        struct.pack_into("<HBBHHHI", att, 0, 0xFACE, 3, 0, 0, 0, 0, 64)
        out += att
        out += _xtf_ping_packet(scene, k, freq_khz, pad, port_reversed)
    with open(path, "wb") as f:
        f.write(out)
    return bytes(out)
