"""SEG-Y reader/writer tests.

Three kinds of check, and the difference matters:

* hand-built bytes: files assembled in this test with ``struct`` at byte positions copied from the SEG-Y rev 1
  tables (Table 2 binary header, Table 3 trace header), not through the module's own tables;
* round trips: files written by ``SegyWriter`` and read back (proves self-consistency, not compatibility with
  vendor files);
* known values of the IBM float format.
"""
import logging
import struct

import numpy as np
import pytest

from sidescan import segy
from sidescan.segy import SegyError, SegyFile, SegyWriter

FORMATS = [1, 2, 3, 5, 8, 6, 10, 11, 16]  # IBM, i32, i16, f32, i8 and the rev 2 extras
ORDERS = [">", "<"]


# --------------------------------------------------------------------------------------------
# an independent, hand-written file builder (positions from Table 2 / Table 3, 1-based bytes)
# --------------------------------------------------------------------------------------------
def build_file(traces, *, order=">", fmt=5, interval_us=100, fixed=1, text=None, text_enc="ebcdic", n_ext=0, ext=b"",
               magic=False, rev=(1, 0), header_fields=None, spt_in_binary=True):
    """traces: list of 1-D arrays already encoded to bytes by the caller via ``enc``; here we take (n_samples, bytes)."""
    text_raw = text if text is not None else (b"C 1 HAND BUILT".ljust(3200, b" ") if text_enc == "ascii" else "C 1 HAND BUILT".ljust(3200).encode("cp037"))
    b = bytearray(400)
    o = order
    struct.pack_into(o + "H", b, 3217 - 3201, interval_us)
    struct.pack_into(o + "H", b, 3221 - 3201, traces[0][0] if spt_in_binary and fixed else 0)
    struct.pack_into(o + "h", b, 3225 - 3201, fmt)
    struct.pack_into(o + "h", b, 3255 - 3201, 1)
    if magic:
        struct.pack_into(o + "I", b, 3297 - 3201, 0x01020304)
    b[3501 - 3201], b[3502 - 3201] = rev
    struct.pack_into(o + "h", b, 3503 - 3201, fixed)
    struct.pack_into(o + "h", b, 3505 - 3201, n_ext)
    out = bytearray(text_raw) + b + ext
    for i, (n, payload) in enumerate(traces):
        h = bytearray(240)
        struct.pack_into(o + "i", h, 0, i + 1)  # bytes 1-4
        struct.pack_into(o + "H", h, 115 - 1, n)
        struct.pack_into(o + "H", h, 117 - 1, interval_us)
        for (first, size, value) in (header_fields or []):
            code = {2: "h", 4: "i"}[size]
            struct.pack_into(o + code, h, first - 1, value)
        out += h + payload
    return bytes(out)


def f32_payload(vals, order):
    return np.asarray(vals, dtype=order + "f4").tobytes()


# --------------------------------------------------------------------------------------------
# table sanity
# --------------------------------------------------------------------------------------------
def test_trace_header_table_is_gapless_where_expected_and_nonoverlapping():
    end = 0
    names = set()
    for first, size, kind, name in segy._TRACE_FIELDS:
        assert first - 1 >= end, f"{name} overlaps the previous field"
        assert name not in names
        names.add(name)
        end = first - 1 + size
    assert end == 232  # the last assigned byte is 232 (233-240 unassigned)
    dt = segy.trace_header_dtype(">")
    assert dt.itemsize == 240
    # a few positions straight from Table 3
    assert dt.fields["n_samples"][1] == 114
    assert dt.fields["sample_interval_us"][1] == 116
    assert dt.fields["delay_recording_time"][1] == 108
    assert dt.fields["coordinate_scalar"][1] == 70
    assert dt.fields["source_x"][1] == 72
    assert dt.fields["group_y"][1] == 84
    assert dt.fields["coordinate_units"][1] == 88
    assert dt.fields["year"][1] == 156
    assert dt.fields["cdp_x"][1] == 180
    assert dt.fields["time_scalar"][1] == 214


def test_binary_header_table_nonoverlapping_and_positions():
    end = 3201
    for first, size, kind, name, _d in segy._BIN_FIELDS:
        assert first >= end, name
        end = first + size
    assert end - 1 <= 3506
    by = {f[3]: f[0] for f in segy._BIN_FIELDS}
    assert by["sample_interval_us"] == 3217
    assert by["samples_per_trace"] == 3221
    assert by["format_code"] == 3225
    assert by["measurement_system"] == 3255
    assert by["fixed_length_flag"] == 3503
    assert by["n_extended_text"] == 3505
    assert by["byte_order_magic"] == 3297


# --------------------------------------------------------------------------------------------
# IBM float
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("bits,value", [
    (0x41100000, 1.0),          # 0.1(hex) x 16^1
    (0xC1100000, -1.0),
    (0xC276A000, -118.625),     # the worked example for the IBM hexadecimal format
    (0x42640000, 100.0),        # 0.64(hex) = 0.390625 x 16^2
    (0x40800000, 0.5),          # 0.8(hex) x 16^0
    (0x00000000, 0.0),
    (0x3F100000, 1.0 / 256.0),  # 0.1(hex) x 16^(63-64) = 1/16 x 1/16
])
def test_ibm_known_values(bits, value):
    got = segy.ibm_to_float(np.array([bits], np.uint32))[0]
    assert got == pytest.approx(value, rel=1e-7)
    if value in (1.0, -1.0, -118.625, 100.0, 0.5, 0.0):
        assert int(segy.float_to_ibm(np.array([value]))[0]) == bits


def test_ibm_round_trip_random_and_extremes():
    rng = np.random.default_rng(3)
    v = np.concatenate([rng.normal(0, 1, 5000) * 10.0 ** rng.integers(-20, 20, 5000), [0.0, 1e-30, -1e30, 1e37]])
    v = v.astype(np.float32)
    back = segy.ibm_to_float(segy.float_to_ibm(v))
    nz = v != 0
    assert np.max(np.abs(back[nz] - v[nz]) / np.abs(v[nz])) < 2.0 ** -20  # up to 3 bits lost in a hex fraction
    # values with few significant bits are exact
    exact = np.array([0.0, 1.0, -2.0, 0.375, 1024.0, -3.0 / 64], np.float32)
    assert np.array_equal(segy.ibm_to_float(segy.float_to_ibm(exact)), exact)


def test_ibm_rounding_carry_and_overflow():
    # 0xFFFFFF.8 hex-fraction values round up into the next exponent
    x = np.float64(1.0 - 2.0 ** -26)  # just below 1.0 -> fraction rounds to 0x1000000
    bits = int(segy.float_to_ibm(np.array([x]))[0])
    assert bits == 0x41100000
    assert np.isinf(segy.ibm_to_float(np.array([0x7FFFFFFF], np.uint32))[0])  # 7.2e75 does not fit a float32
    assert int(segy.float_to_ibm(np.array([1e-90]))[0]) == 0  # underflow to zero
    assert int(segy.float_to_ibm(np.array([np.nan]))[0]) == 0


# --------------------------------------------------------------------------------------------
# scalar rule
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scalar,expected", [(1, 1.0), (-1, 1.0), (10, 10.0), (-10, 0.1), (-1000, 0.001), (10000, 10000.0), (0, 1.0), (-100, 0.01)])
def test_scalar_factor(scalar, expected):
    assert segy.scalar_factor(scalar) == pytest.approx(expected)


def _headers(n=1, **kw):
    h = np.zeros(n, segy.trace_header_dtype(">"))
    for k, v in kw.items():
        h[k] = v
    return h


def test_negative_scalar_divides_arc_seconds():
    # 101 deg 30' 00" E = 365400 arc seconds; stored x1000 with scalar -1000; lat 3 deg 7' 30" = 11250 arc s
    h = _headers(coordinate_scalar=-1000, coordinate_units=2, source_x=365_400_000, source_y=11_250_000)
    c = segy.scaled_coordinates(h, "source")
    assert c.kind == "geographic" and c.unit == "degrees"
    assert c.x[0] == pytest.approx(101.5) and c.y[0] == pytest.approx(3.125)


def test_positive_scalar_multiplies_length():
    h = _headers(coordinate_scalar=10, coordinate_units=1, source_x=50_000, source_y=345_000)
    c = segy.scaled_coordinates(h, "source")
    assert c.kind == "projected" and (c.x[0], c.y[0]) == (500_000.0, 3_450_000.0)


def test_scalar_zero_and_unit_codes():
    h = _headers(coordinate_scalar=0, coordinate_units=3, group_x=103, group_y=-4)
    c = segy.scaled_coordinates(h, "group")
    assert (c.x[0], c.y[0]) == (103.0, -4.0)
    h = _headers(coordinate_scalar=1, coordinate_units=9, group_x=5, group_y=6)
    assert segy.scaled_coordinates(h, "group").kind == "unknown"


def test_dms_units():
    # +101 39' 15" E -> 1013915 with scalar 1; -3 07' 30.50" -> -30730.50 stored as -3073050 with scalar -100
    h = _headers(coordinate_scalar=1, coordinate_units=4, source_x=1013915, source_y=-30730)
    c = segy.scaled_coordinates(h, "source")
    assert c.x[0] == pytest.approx(101 + 39 / 60 + 15 / 3600)
    assert c.y[0] == pytest.approx(-(3 + 7 / 60 + 30 / 3600))
    h = _headers(coordinate_scalar=-100, coordinate_units=4, source_x=101391550, source_y=-3073050)
    c = segy.scaled_coordinates(h, "source")
    assert c.x[0] == pytest.approx(101 + 39 / 60 + 15.5 / 3600)
    assert c.y[0] == pytest.approx(-(3 + 7 / 60 + 30.5 / 3600))


def test_no_position_and_out_of_range_are_nan():
    h = _headers(3, coordinate_scalar=-1, coordinate_units=3)
    h["source_x"] = [0, 200, 100]
    h["source_y"] = [0, 5, 5]
    c = segy.scaled_coordinates(h, "source")
    assert np.isnan(c.x[0]) and np.isnan(c.x[1]) and c.x[2] == 100.0


def test_feet_to_metres():
    h = _headers(coordinate_scalar=1, coordinate_units=1, source_x=1000, source_y=2000)
    c = segy.scaled_coordinates(h, "source", measurement_system=2)
    assert c.x[0] == pytest.approx(304.8) and c.unit == "m"
    assert segy.scaled_coordinates(h, "source", measurement_system=2, metres=False).unit == "ft"


def test_trace_times():
    h = _headers(2, year=[2025, 0], day_of_year=[60, 0], hour=[23, 0], minute=[59, 0], second=[58, 0])
    t = segy.trace_times(h)
    assert t[0] == 1740873598.0  # 2025-03-01 23:59:58 UTC
    assert np.isnan(t[1])


# --------------------------------------------------------------------------------------------
# hand built files
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order", ORDERS)
def test_hand_built_fixed_file(tmp_path, order):
    samples = [[1.5, -2.5, 3.0], [4.0, 5.0, 6.5]]
    traces = [(3, f32_payload(s, order)) for s in samples]
    raw = build_file(traces, order=order, fmt=5, interval_us=250, magic=(order == "<"), rev=(2, 0) if order == "<" else (1, 0),
                     header_fields=[(109, 2, 12), (69, 2, -100), (61, 4, 4150), (71, 2, -1000), (89, 2, 2), (73, 4, 365_400_000), (77, 4, 11_250_000),
                                    (157, 2, 2025), (159, 2, 60), (161, 2, 12), (163, 2, 30), (165, 2, 15)])
    p = tmp_path / "hand.sgy"
    p.write_bytes(raw)
    with SegyFile(p) as s:
        assert s.byte_order == order
        assert s.text_encoding == "ebcdic"
        assert "HAND BUILT" in s.textual_header
        assert s.fixed_length and s.n_traces == 2 and s.samples_per_trace == 3
        assert s.binary_header.sample_interval_us == 250 and s.format_code == 5
        blk = s.read()
        assert np.array_equal(blk.data, np.array(samples, np.float32))
        assert list(blk.headers["trace_seq_line"]) == [1, 2]
        assert s.sample_interval_s(blk.headers)[0] == pytest.approx(250e-6)
        assert s.delay_s(blk.headers)[0] == pytest.approx(0.012)  # time scalar 0 -> 1
        assert s.water_depth_m(blk.headers)[0] == pytest.approx(41.5)  # 4150 / 100
        c = s.coordinates(blk.headers)
        assert (c.x[0], c.y[0]) == (pytest.approx(101.5), pytest.approx(3.125))
        assert s.times(blk.headers)[0] == 1740832215.0  # 2025-03-01 12:30:15 UTC


def test_hand_built_ascii_textual_header_and_extended(tmp_path):
    ext = "C 1 EXT".ljust(3200).encode("cp037")
    traces = [(2, f32_payload([1, 2], ">"))]
    raw = build_file(traces, text_enc="ascii", n_ext=1, ext=ext)
    p = tmp_path / "a.sgy"
    p.write_bytes(raw)
    with SegyFile(p) as s:
        assert s.text_encoding == "ascii" and "HAND BUILT" in s.textual_header
        assert s.data_start == 3600 + 3200 and len(s.extended_text) == 1
        assert s.n_traces == 1 and np.array_equal(s.read().data, [[1, 2]])


def test_variable_extended_text_until_endtext(tmp_path):
    e1 = "C 1 FIRST".ljust(3200).encode("cp037")
    e2 = "((SEG: EndText))".ljust(3200).encode("cp037")
    raw = build_file([(2, f32_payload([7, 8], ">"))], n_ext=-1, ext=e1 + e2)
    p = tmp_path / "v.sgy"
    p.write_bytes(raw)
    with SegyFile(p) as s:
        assert len(s.extended_text) == 2 and s.data_start == 3600 + 6400
        assert np.array_equal(s.read().data, [[7, 8]])


def test_variable_length_hand_built(tmp_path):
    traces = [(2, f32_payload([1, 2], ">")), (4, f32_payload([3, 4, 5, 6], ">")), (1, f32_payload([9], ">"))]
    p = tmp_path / "var.sgy"
    p.write_bytes(build_file(traces, fixed=0))
    with SegyFile(p) as s:
        assert not s.fixed_length and s.n_traces == 3 and s.samples_per_trace == 4
        blk = s.read()
        assert blk.data.shape == (3, 4)
        assert list(blk.n_samples) == [2, 4, 1]
        assert np.array_equal(blk.data[1], [3, 4, 5, 6])
        assert np.isnan(blk.data[0, 2:]).all() and np.isnan(blk.data[2, 1:]).all()
        h, smp = s.trace(1)
        assert h["trace_seq_line"] == 2 and np.array_equal(smp, [3, 4, 5, 6])
        h, smp = s.trace(-1)
        assert np.array_equal(smp, [9])
        with pytest.raises(IndexError):
            s.trace(3)


def test_fixed_flag_zero_but_traces_identical_still_reads(tmp_path):
    traces = [(3, f32_payload([i, i + 1, i + 2], ">")) for i in range(5)]
    p = tmp_path / "z.sgy"
    p.write_bytes(build_file(traces, fixed=0))
    with SegyFile(p) as s:
        assert s.n_traces == 5 and s.read(1, 4).data[0, 0] == 1.0


def test_fixed_flag_set_but_binary_samples_zero_uses_trace_header(tmp_path):
    traces = [(3, f32_payload([1, 2, 3], ">")) for _ in range(4)]
    p = tmp_path / "z2.sgy"
    p.write_bytes(_zero_binary_spt(build_file(traces, fixed=1)))
    with SegyFile(p) as s:
        assert s.n_traces == 4 and s.samples_per_trace == 3


def _zero_binary_spt(raw):
    b = bytearray(raw)
    b[3220:3222] = b"\x00\x00"
    return bytes(b)


# --------------------------------------------------------------------------------------------
# round trips
# --------------------------------------------------------------------------------------------
def _signal(fmt, n_tr=7, n=50):
    rng = np.random.default_rng(fmt)
    if fmt in (2, 10):
        return rng.integers(0 if fmt == 10 else -100000, 100000, (n_tr, n)).astype(np.float64)
    if fmt in (3,):
        return rng.integers(-3000, 3000, (n_tr, n)).astype(np.float64)
    if fmt == 11:
        return rng.integers(0, 60000, (n_tr, n)).astype(np.float64)
    if fmt == 8:
        return rng.integers(-128, 127, (n_tr, n)).astype(np.float64)
    if fmt == 16:
        return rng.integers(0, 255, (n_tr, n)).astype(np.float64)
    return (rng.normal(0, 1, (n_tr, n)) * 1000).astype(np.float32).astype(np.float64)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("fmt", FORMATS)
def test_round_trip_fixed(tmp_path, fmt, order):
    d = _signal(fmt)
    p = tmp_path / f"f{fmt}{'b' if order == '>' else 'l'}.sgy"
    t = 1_750_000_000.0
    segy.write_segy(p, d, sample_interval_us=80, sample_format=fmt, byte_order=order, text_lines=["C 1 TEST LINE"],
                    per_trace=dict(x=np.linspace(101.0, 101.01, 7), y=np.linspace(3.0, 3.01, 7), delay_s=0.0125, water_depth_m=np.linspace(40, 41, 7),
                                   time=t + np.arange(7)))
    with SegyFile(p) as s:
        assert s.byte_order == order and s.format_code == fmt and s.fixed_length
        assert s.n_traces == 7 and s.samples_per_trace == 50
        assert s.text_encoding == "ebcdic" and s.textual_header.startswith("C 1 TEST LINE")
        assert "SEG Y REV1" in s.textual_header.splitlines()[38]
        blk = s.read()
        tol = 2.0 ** -20 if fmt == 1 else 0
        got = blk.data.astype(np.float64)
        if fmt in (1, 5, 6):
            assert np.allclose(got, d, rtol=max(tol, 1e-7), atol=0)
        else:
            assert np.array_equal(got, d)
        c = s.coordinates(blk.headers)
        assert np.allclose(c.x, np.linspace(101.0, 101.01, 7), atol=1e-6)
        assert np.allclose(c.y, np.linspace(3.0, 3.01, 7), atol=1e-6)
        assert np.allclose(s.delay_s(blk.headers), 0.0125)
        assert np.allclose(s.water_depth_m(blk.headers), np.linspace(40, 41, 7), atol=0.006)
        assert np.array_equal(s.times(blk.headers), t + np.arange(7))
        assert np.allclose(s.sample_interval_s(blk.headers), 80e-6)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("fmt", [1, 2, 3, 5, 8])
def test_round_trip_variable(tmp_path, fmt, order):
    lens = [30, 45, 12, 45, 1, 20]
    arrs = [_signal(fmt, 1, n)[0] for n in lens]
    p = tmp_path / "v.sgy"
    with SegyWriter(p, sample_interval_us=100, sample_format=fmt, byte_order=order) as w:
        for a in arrs:
            w.write_trace(a)
    with SegyFile(p) as s:
        assert not s.fixed_length and s.n_traces == 6 and s.samples_per_trace == 45
        assert s.binary_header.samples_per_trace == 30  # first trace's length, patched into the header
        blk = s.read()
        assert list(blk.n_samples) == lens
        for i, a in enumerate(arrs):
            got = blk.data[i, : lens[i]].astype(np.float64)
            assert np.allclose(got, a, rtol=1e-6 if fmt in (1, 5) else 0, atol=0)
            if lens[i] < 45:
                assert np.isnan(blk.data[i, lens[i]:]).all()
        h, smp = s.trace(4)
        assert smp.shape == (1,)


@pytest.mark.parametrize("enc", ["ebcdic", "ascii"])
def test_textual_encodings_detected(tmp_path, enc):
    p = tmp_path / "t.sgy"
    segy.write_segy(p, np.zeros((2, 4)), sample_interval_us=10, text_encoding=enc, text_lines=["C 1 HELLO SUB-BOTTOM", "C 2 LINE 42 (TEST)"])
    with SegyFile(p) as s:
        assert s.text_encoding == enc
        lines = s.textual_header.split("\n")
        assert lines[0] == "C 1 HELLO SUB-BOTTOM" and lines[1] == "C 2 LINE 42 (TEST)"
        assert lines[39] == "C40 END TEXTUAL HEADER" and len(lines) == 40


def test_text_header_edge_cases():
    assert segy.decode_text_header(bytes(3200)) == ("\n".join([""] * 40), "ascii")
    raw = segy.encode_text_header("plain line without C prefix")
    assert len(raw) == 3200
    text, enc = segy.decode_text_header(raw)
    assert enc == "ebcdic" and text.splitlines()[0] == "C 1 plain line without C prefix"
    assert len(segy.encode_text_header(["x" * 200], "ascii")) == 3200


def test_integer_formats_clip_and_round(tmp_path):
    p = tmp_path / "c.sgy"
    d = np.array([[1.4, 1.6, -1.5, 40000.0, -40000.0, np.nan]])
    segy.write_segy(p, d, sample_interval_us=10, sample_format=3)
    with SegyFile(p) as s:
        assert list(s.read().data[0]) == [1, 2, -2, 32767, -32768, 0]


def test_blocks_random_access_and_step(tmp_path):
    p = tmp_path / "b.sgy"
    d = np.arange(100 * 20, dtype=np.float32).reshape(100, 20)
    segy.write_segy(p, d, sample_interval_us=10, sample_format=5)
    with SegyFile(p, block_bytes=2000) as s:  # tiny budget -> several blocks
        blocks = list(s.iter_blocks())
        assert len(blocks) > 5 and sum(len(b) for b in blocks) == 100
        assert all(b.data.nbytes <= 4000 for b in blocks)
        assert np.array_equal(np.concatenate([b.data for b in blocks]), d)
        assert np.array_equal(s.read(10, 90, 7).data, d[10:90:7])
        assert np.array_equal(s.read(-5).data, d[-5:])
        assert np.array_equal(s.read(95, 200).data, d[95:])
        assert len(s.read(50, 50)) == 0
        assert np.array_equal(s.trace(63)[1], d[63])
        hs = s.read_headers(3, 9, 2)
        assert list(hs["trace_seq_line"]) == [4, 6, 8]
        assert [b.start for b in s.iter_blocks(block_traces=30)] == [0, 30, 60, 90]


# --------------------------------------------------------------------------------------------
# damaged and odd files
# --------------------------------------------------------------------------------------------
def test_truncated_fixed_file(tmp_path, caplog):
    p = tmp_path / "t.sgy"
    d = np.arange(10 * 8, dtype=np.float32).reshape(10, 8)
    segy.write_segy(p, d, sample_interval_us=10)
    raw = p.read_bytes()
    cut = tmp_path / "cut.sgy"
    cut.write_bytes(raw[: len(raw) - 40])  # inside the last trace (rec = 240 + 32)
    with caplog.at_level(logging.WARNING, logger="sidescan.segy"):
        with SegyFile(cut) as s:
            assert s.n_traces == 9 and s.truncated
            assert np.array_equal(s.read().data, d[:9])
    assert any("ends inside a trace" in r.message for r in caplog.records)
    # cut inside a trace header
    cut.write_bytes(raw[: 3600 + 3 * 272 + 100])
    with SegyFile(cut) as s:
        assert s.n_traces == 3 and s.truncated
    # cut exactly on a trace boundary: not truncated
    cut.write_bytes(raw[: 3600 + 4 * 272])
    with SegyFile(cut) as s:
        assert s.n_traces == 4 and not s.truncated


def test_truncated_variable_file(tmp_path):
    p = tmp_path / "v.sgy"
    with SegyWriter(p, sample_interval_us=10) as w:
        for n in (5, 9, 7, 6):
            w.write_trace(np.arange(n))
    raw = p.read_bytes()
    cut = tmp_path / "vc.sgy"
    cut.write_bytes(raw[:-9])
    with SegyFile(cut) as s:
        assert s.n_traces == 3 and s.truncated
        assert list(s.read().n_samples) == [5, 9, 7]
    cut.write_bytes(raw[:3600 + 100])  # file ends inside the first trace header
    with SegyFile(cut) as s:
        assert s.n_traces == 0 and s.truncated
        assert len(s.read()) == 0


def test_too_short_or_not_segy(tmp_path):
    p = tmp_path / "x.sgy"
    p.write_bytes(b"\0" * 1000)
    with pytest.raises(SegyError, match="too short"):
        SegyFile(p)
    p.write_bytes(b"\xAB" * 5000)
    with pytest.raises(SegyError):
        SegyFile(p)
    p.write_bytes(bytes(3600))  # all zero: format code 0 is not valid
    with pytest.raises(SegyError):
        SegyFile(p)


def test_unsupported_format_codes(tmp_path):
    for code in (4, 7, 15, 99):
        raw = bytearray(build_file([(2, f32_payload([1, 2], ">"))]))
        struct.pack_into(">h", raw, 3224, code)
        p = tmp_path / f"u{code}.sgy"
        p.write_bytes(bytes(raw))
        with pytest.raises(SegyError):
            SegyFile(p)


def test_file_handle_released(tmp_path):
    p = tmp_path / "h.sgy"
    segy.write_segy(p, np.zeros((2, 3)), sample_interval_us=10)
    s = SegyFile(p)
    s.close()
    p.unlink()  # would fail on Windows if the handle were still open
    assert not p.exists()


# --------------------------------------------------------------------------------------------
# byte order detection
# --------------------------------------------------------------------------------------------
def test_byte_order_by_rev2_constant_and_by_scoring():
    big = bytearray(400)
    struct.pack_into(">I", big, 96, 0x01020304)
    assert segy.detect_byte_order(bytes(big)) == ">"
    little = bytearray(400)
    struct.pack_into("<I", little, 96, 0x01020304)
    assert segy.detect_byte_order(bytes(little)) == "<"
    swapped = bytearray(400)
    struct.pack_into(">I", swapped, 96, 0x02010403)
    with pytest.raises(SegyError, match="swapped"):
        segy.detect_byte_order(bytes(swapped))
    # no constant (rev 1): decided by the format code
    for order in ORDERS:
        h = bytearray(400)
        struct.pack_into(order + "H", h, 16, 100)
        struct.pack_into(order + "H", h, 20, 1000)
        struct.pack_into(order + "h", h, 24, 1)  # IBM
        struct.pack_into(order + "h", h, 302, 1)
        assert segy.detect_byte_order(bytes(h)) == order


def test_override_byte_order(tmp_path):
    p = tmp_path / "l.sgy"
    segy.write_segy(p, np.ones((3, 4)), sample_interval_us=10, byte_order="<")
    with SegyFile(p, byte_order="little") as s:
        assert s.byte_order == "<" and s.read().data.sum() == 12
    with pytest.raises(SegyError):  # forcing the wrong order gives an invalid format code
        SegyFile(p, byte_order=">")


def test_rev2_extended_sample_count_and_interval(tmp_path):
    n = 70000  # more than 16 bits
    p = tmp_path / "r2.sgy"
    d = np.zeros((2, n), np.float32)
    d[1, 69999] = 5.0
    with SegyWriter(p, sample_interval_us=100.5, samples_per_trace=n, revision=(2, 0), byte_order="<") as w:
        w.write_traces(d)
    with SegyFile(p) as s:
        assert s.byte_order == "<" and s.revision == (2, 0)
        assert s.samples_per_trace == n and s.n_traces == 2
        assert s.binary_sample_interval_us == pytest.approx(100.5)
        assert s.read().data[1, 69999] == 5.0


# --------------------------------------------------------------------------------------------
# writer rules
# --------------------------------------------------------------------------------------------
def test_writer_validation(tmp_path):
    p = tmp_path / "w.sgy"
    with SegyWriter(p, sample_interval_us=10, samples_per_trace=4) as w:
        with pytest.raises(SegyError, match="expects 4"):
            w.write_trace(np.zeros(5))
        with pytest.raises(TypeError):
            w.write_trace(np.zeros(4), not_a_field=1)
        with pytest.raises(SegyError, match="does not fit"):
            w.write_trace(np.zeros(4), trace_id_code=70000)
        with pytest.raises(ValueError):
            w.write_trace(np.zeros(4), x=1.0)
        with pytest.raises(SegyError):
            w.write_trace(np.zeros(4), x=700.0, y=0.0)  # 700 deg in arc seconds x1000 overflows int32
    with pytest.raises(SegyError):
        SegyWriter(tmp_path / "w2.sgy", sample_interval_us=10, samples_per_trace=70000)  # rev 1 cannot
    with pytest.raises(SegyError):
        SegyWriter(tmp_path / "w3.sgy", sample_interval_us=10, sample_format=4)


def test_writer_header_layout_matches_hand_positions(tmp_path):
    """Read the raw bytes the writer made at the positions from Tables 2 and 3."""
    p = tmp_path / "pos.sgy"
    with SegyWriter(p, sample_interval_us=125, samples_per_trace=3, sample_format=3, measurement_system=1) as w:
        w.write_trace(np.array([1, 2, 3]), x=101.5, y=3.125, delay_s=0.0125, water_depth_m=41.5, time=1740832215)
    raw = p.read_bytes()
    assert len(raw) == 3600 + 240 + 6
    assert struct.unpack(">h", raw[3224:3226])[0] == 3                       # 3225-3226 format code
    assert struct.unpack(">H", raw[3216:3218])[0] == 125                     # 3217-3218 interval
    assert struct.unpack(">H", raw[3220:3222])[0] == 3                       # 3221-3222 samples
    assert struct.unpack(">h", raw[3502:3504])[0] == 1                       # 3503-3504 fixed flag
    assert raw[3500:3502] == b"\x01\x00"                                     # 3501-3502 revision 1.0
    assert struct.unpack(">h", raw[3254:3256])[0] == 1                       # 3255-3256 metres
    t = raw[3600:3840]
    assert struct.unpack(">i", t[0:4])[0] == 1                               # 1-4 trace sequence
    assert struct.unpack(">h", t[28:30])[0] == 1                             # 29-30 trace id: seismic data
    assert struct.unpack(">i", t[60:64])[0] == 4150 and struct.unpack(">h", t[68:70])[0] == -100   # 61-64, 69-70
    assert struct.unpack(">h", t[70:72])[0] == -1000                         # 71-72
    assert struct.unpack(">i", t[72:76])[0] == 365_400_000                   # 73-76 source X (arc s x 1000)
    assert struct.unpack(">i", t[84:88])[0] == 11_250_000                    # 85-88 group Y
    assert struct.unpack(">h", t[88:90])[0] == 2                             # 89-90 units: seconds of arc
    assert struct.unpack(">h", t[108:110])[0] == 12500 and struct.unpack(">h", t[214:216])[0] == -1000   # 12.5 ms stored 12500 with scalar -1000
    assert struct.unpack(">H", t[114:116])[0] == 3 and struct.unpack(">H", t[116:118])[0] == 125
    assert struct.unpack(">hhhhh", t[156:166]) == (2025, 60, 12, 30, 15)     # 157-166 date and time
    assert struct.unpack(">h", t[166:168])[0] == 4                           # 167-168 UTC
    assert struct.unpack(">hhh", raw[3840:3846]) == (1, 2, 3)


def test_time_scalar_choice():
    assert segy._fit_scalar(12.5) == (12500, -1000)
    v, sc = segy._fit_scalar(3.4567)
    assert v * segy.scalar_factor(sc) == pytest.approx(3.4567, abs=1e-3)
    v, sc = segy._fit_scalar(-250000.0)
    assert sc > 0 and v * segy.scalar_factor(sc) == pytest.approx(-250000.0)
    v, sc = segy._fit_scalar(0.0)
    assert v == 0
