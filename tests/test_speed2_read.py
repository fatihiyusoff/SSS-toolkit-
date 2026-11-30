"""The fast header pass and the fast data pass of a JSF line (sidescan.jsf.scan_sonar, sidescan.streaming) against the message
reader they replace, which is still in the package (a file object takes the old route): every field, every Python type, every warning,
and the row blocks bit for bit."""
import dataclasses
import logging
import struct
import threading

import numpy as np
import pytest

import synth
from sidescan import jsf, trim
from sidescan import processing as P
from sidescan import streaming
from sidescan.streaming import open_source


# ------------------------------------------------------------------------------------------ a writer with every knob
def _msg(sub, chan, body, mtype=80, ver=13):
    return struct.pack("<HBBHBBBBHi", 0x1601, ver, 0, mtype, 2, sub, chan, 0, 0, len(body)) + body


def sonar(sub, chan, ping, samples, *, fmt=0, weight=0, start=0, interval_ns=2000, sound=1500.0, tail=b"", validity=0x1 | 0x8 | 0x20, t=None, alt_mm=9000):
    h = bytearray(240)
    t = 1_731_000_000 + ping // 2 if t is None else t
    struct.pack_into("<i", h, 0, t)
    struct.pack_into("<I", h, 4, start)
    struct.pack_into("<I", h, 8, ping)
    struct.pack_into("<H", h, 30, validity)
    struct.pack_into("<h", h, 34, fmt)
    struct.pack_into("<i", h, 80, int(101.6 * 60 * 10000) + ping)
    struct.pack_into("<i", h, 84, int(3.1 * 60 * 10000) + ping)
    struct.pack_into("<h", h, 88, 2)
    struct.pack_into("<H", h, 114, len(samples))
    struct.pack_into("<I", h, 116, interval_ns)
    struct.pack_into("<H", h, 126, 38000)
    struct.pack_into("<H", h, 128, 42000)
    struct.pack_into("<i", h, 136, 38000)
    struct.pack_into("<i", h, 144, alt_mm)
    struct.pack_into("<f", h, 148, sound)
    struct.pack_into("<h", h, 168, weight)
    struct.pack_into("<H", h, 172, 500)
    struct.pack_into("<I", h, 200, ((t % 86400) * 1000))
    struct.pack_into("<f", h, 228, 15.0)
    if fmt == 0:
        raw = np.asarray(samples, "<u2").tobytes()
    elif fmt == 2:
        raw = np.asarray(samples, "<i2").tobytes()
    else:  # analytic pairs
        raw = np.asarray(samples, "<i2").reshape(-1).tobytes()
    return _msg(sub, chan, bytes(h) + raw + tail)


def write_line(path, n=40, subs=(20, 21), ns=(300, 200), nmea=True, seed=0, **per):
    """``per(sub, chan, ping)`` may be given as a callable keyword ``vary`` returning extra ``sonar`` arguments."""
    rng = np.random.default_rng(seed)
    vary = per.pop("vary", None)
    out = bytearray()
    for k in range(n):
        if nmea:
            out += _msg(0, 0, struct.pack("<iiB3x", 1_731_000_000 + k // 2, 0, 1) + b"$GPGGA,123456.00,0307.404,N,10139.258,E,1,08,1.0,0.0,M,,M,,*00" + bytes(k % 5))
        for sub, nsmp in zip(subs, ns):
            for chan in (0, 1):
                kw = dict(per)
                if vary:
                    kw.update(vary(sub, chan, k))
                fmt = kw.get("fmt", 0)
                m = nsmp
                if fmt in (1, 9):
                    s = rng.integers(-3000, 3000, (m, 2))
                elif fmt == 2:
                    s = rng.integers(-3000, 3000, m)
                else:
                    s = rng.integers(0, 4000, m)
                out += sonar(sub, chan, k + 1, s, **kw)
    with open(path, "wb") as f:
        f.write(out)
    return bytes(out)


# ------------------------------------------------------------------------------------------ comparison helpers
def old_heads(path, **kw):
    with open(path, "rb") as f:  # a file object: the message-by-message reader
        return list(jsf.read_pings(f, headers_only=True, **kw))


def same_pings(a, b):
    assert len(a) == len(b), (len(a), len(b))
    for x, y in zip(a, b):
        for f in dataclasses.fields(x):
            u, v = getattr(x, f.name), getattr(y, f.name)
            if f.name == "samples":
                assert (u.shape, u.dtype, u.strides) == (v.shape, v.dtype, v.strides) and u.flags.writeable == v.flags.writeable
                continue
            assert type(u) is type(v) and (u == v or (u != u and v != v)), (f.name, u, v)
            if f.name == "meta":
                assert list(u) == list(v) and all(type(u[k]) is type(v[k]) for k in u)


class _Log(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines = []

    def emit(self, r):
        self.lines.append((r.levelno, r.getMessage()))


def both_ways(path, **kw):
    """(old, new) pings and the log lines of each; the logs must agree too."""
    lg = logging.getLogger("sidescan.jsf")
    h = _Log()
    keep = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.DEBUG)
    try:
        a = old_heads(path, **kw)
        la, h.lines = list(h.lines), []
        b = list(jsf.read_pings(path, headers_only=True, **kw))
        lb = list(h.lines)
    finally:
        lg.removeHandler(h)
        lg.setLevel(keep)
    return a, b, la, lb


def check_headers(path):
    for kw in ({}, {"subsystems": [21]}, {"subsystems": "all"}):
        a, b, la, lb = both_ways(path, **kw)
        same_pings(a, b)
        assert la == lb


# ------------------------------------------------------------------------------------------ the header pass
def test_header_pass_of_the_synthetic_line(jsf_path):
    check_headers(jsf_path)


def test_header_pass_goes_through_the_fast_scan(jsf_path, monkeypatch):
    called = []
    orig = jsf.scan_sonar
    monkeypatch.setattr(jsf, "scan_sonar", lambda *a, **k: called.append(1) or orig(*a, **k))
    assert len(list(jsf.read_pings(jsf_path, headers_only=True))) > 100
    assert called
    called.clear()
    list(jsf.read_pings(jsf_path, headers_only=True, max_pings=3))  # (a limit takes the message reader)
    assert not called


FORMATS = {
    "envelope": dict(),
    "raw int16": dict(fmt=2),
    "analytic": dict(fmt=1),
    "analytic 9": dict(fmt=9),
    "weighted": dict(weight=5),
    "negative weight": dict(weight=-3),
    "unsupported format": dict(vary=lambda s, c, k: {"fmt": 5 if k % 7 == 3 else 0}),
    "mixed": dict(vary=lambda s, c, k: {"fmt": [0, 2, 1, 9][(k + c) % 4], "weight": (k % 3) - 1}),
    "range changes": dict(vary=lambda s, c, k: {"start": 10 * (k % 4), "interval_ns": 2000 + 7 * (k % 3), "sound": 1500.0 + 0.5 * (k % 2)}),
    "odd tail": dict(vary=lambda s, c, k: {"tail": bytes(k % 4)}),
    "header only": dict(vary=lambda s, c, k: {}, ns=(0, 0)),
    "no position": dict(validity=0),
    "old time": dict(t=0),
    "bad sound speed": dict(sound=0.0),
}


@pytest.mark.parametrize("name", list(FORMATS))
def test_header_pass_of_odd_headers(tmp_path, name):
    p = tmp_path / "v.jsf"
    write_line(p, **FORMATS[name])
    check_headers(p)


def test_header_pass_of_protocol_below_8_times(tmp_path):
    p = tmp_path / "old.jsf"

    def body(k):
        h = bytearray(240)
        struct.pack_into("<I", h, 8, k + 1)
        struct.pack_into("<I", h, 4, 0)
        struct.pack_into("<I", h, 116, 2000)
        struct.pack_into("<6h", h, 156, 2020 + k % 4, 1 + 40 * (k % 10) if k % 9 else 0, k % 24, k % 60, k % 60, 1)
        struct.pack_into("<I", h, 200, [0, 50_000_000, 99_000_000][k % 3])
        struct.pack_into("<i", h, 0, [0, -1, 1_731_000_000, 1_731_086_399][k % 4])
        return bytes(h) + bytes(20)

    p.write_bytes(b"".join(_msg(20, k % 2, body(k)) for k in range(60)))
    check_headers(p)


@pytest.mark.parametrize("back", [1, 3, 5, 100, 239, 241, 300, 700, 5000])
def test_header_pass_of_a_file_cut_short(tmp_path, back):
    raw = write_line(tmp_path / "full.jsf", n=12)
    p = tmp_path / "cut.jsf"
    p.write_bytes(raw[:-back])
    check_headers(p)


@pytest.mark.parametrize("cut", [0, 8, 15, 16, 17, 255, 256, 257, 700])
def test_header_pass_of_a_tiny_file(tmp_path, cut):
    raw = write_line(tmp_path / "full.jsf", n=3)
    p = tmp_path / "tiny.jsf"
    p.write_bytes(raw[:cut])
    check_headers(p)


@pytest.mark.parametrize("seed", range(12))
def test_header_pass_of_a_damaged_file(tmp_path, seed):
    raw = bytearray(write_line(tmp_path / "full.jsf", n=30, seed=seed))
    rng = np.random.default_rng(seed)
    for _ in range(int(rng.integers(1, 6))):
        kind = int(rng.integers(0, 4))
        at = int(rng.integers(0, len(raw) - 400))
        if kind == 0:
            raw[at] = int(rng.integers(0, 256))
        elif kind == 1:
            n = int(rng.integers(1, 100))
            raw[at : at + n] = bytes(rng.integers(0, 256, min(n, len(raw) - at), dtype=np.uint8))
        elif kind == 2:
            raw[at:at] = bytes(rng.integers(0, 256, int(rng.integers(1, 50)), dtype=np.uint8))
        else:
            del raw[at : at + int(rng.integers(1, 50))]
    p = tmp_path / "bad.jsf"
    p.write_bytes(bytes(raw))
    check_headers(p)


def test_header_pass_across_the_read_blocks(tmp_path, monkeypatch):
    """Messages that straddle the end of a read block, and a message bigger than a block."""
    p = tmp_path / "big.jsf"
    write_line(p, n=60, ns=(900, 700))
    monkeypatch.setattr(jsf, "_SCAN_CHUNK", 5000)
    check_headers(p)
    monkeypatch.setattr(jsf, "_SCAN_CHUNK", 300)
    check_headers(p)


def test_a_container_or_a_file_object_takes_the_message_reader(jsf_path, tmp_path):
    from sidescan import store

    ssd = tmp_path / "line.ssd"
    store.convert(str(jsf_path), str(ssd)) if hasattr(store, "convert") else None
    assert jsf.plain_file(str(jsf_path)) == str(jsf_path)
    with open(jsf_path, "rb") as f:
        assert jsf.plain_file(f) is None
    if ssd.exists():
        assert jsf.plain_file(str(ssd)) is None
        same_pings(list(jsf.read_pings(str(ssd), headers_only=True)), old_heads(jsf_path))


def test_open_source_honours_the_trim_file(tmp_path):
    p = tmp_path / "t.jsf"
    write_line(p, n=50)
    trim.save_for(p, trim.TrimSet([(5, 12), (30, 41)]))
    got = open_source(str(p)).heads
    ts = trim.load_for(p)
    want = [x for x in old_heads(p) if ts.accepts(x.ping_number)]
    same_pings(want, got)
    assert {x.ping_number for x in got} == set(range(5, 13)) | set(range(30, 42))


# ------------------------------------------------------------------------------------------ the data pass
def reference_blocks(src, plan, stream, chunk):
    """What plan.fill gives from a plain iterable of pings (the old route: one Ping per message)."""
    pings = list(src.read_stream(stream))  # iterates the generic route
    return list(plan.fill(lambda: iter(pings), chunk))


def fast_blocks(src, plan, stream, chunk):
    reader = src.read_stream(stream)
    assert reader.fill_blocks(plan, chunk) is not None, "the fast data pass was not used"
    return list(plan.fill(lambda: src.read_stream(stream), chunk))


def same_blocks(a, b):
    assert len(a) == len(b)
    for (a0, a1, da), (b0, b1, db) in zip(a, b):
        assert (a0, a1) == (b0, b1)
        for s in ("port", "stbd"):
            assert da[s].dtype == db[s].dtype == np.float32 and da[s].shape == db[s].shape
            assert np.array_equal(da[s], db[s], equal_nan=True) and da[s].tobytes() == db[s].tobytes()


@pytest.mark.parametrize("chunk", [1, 7, 64, 10_000])
@pytest.mark.parametrize("stream", ["sub20", "sub21"])
@pytest.mark.parametrize("kw", [{}, {"stride": 3}, {"max_pings": 50}, {"stride": 2, "max_pings": 40, "max_range_m": 30.0}])
def test_row_blocks_of_the_synthetic_line(jsf_path, stream, chunk, kw):
    src = open_source(str(jsf_path))
    plan = P.plan_waterfalls(src.heads, stream, **kw)
    same_blocks(reference_blocks(src, plan, stream, chunk), fast_blocks(src, plan, stream, chunk))


@pytest.mark.parametrize("name", list(FORMATS))
@pytest.mark.parametrize("chunk", [1, 9, 1000])
def test_row_blocks_of_odd_lines(tmp_path, name, chunk):
    p = tmp_path / "v.jsf"
    spec = dict(FORMATS[name])
    write_line(p, **spec)
    src = open_source(str(p))
    heads = [h for h in src.heads if h.side in ("port", "stbd")]
    if not heads:
        pytest.skip("no side scan pings")
    plan = P.plan_waterfalls(src.heads, "sub21")
    if streaming._prepare(src, "sub21", plan) is None:
        pytest.skip("not a case for the fast pass")
    same_blocks(reference_blocks(src, plan, "sub21", chunk), fast_blocks(src, plan, "sub21", chunk))


def test_pings_that_need_the_interpolation_take_the_same_route(tmp_path):
    """A range that changes ping by ping: those rows are resampled as processing._resample does."""
    p = tmp_path / "r.jsf"
    def vary(s, c, k):
        if k % 3 == 0:
            return {"start": 3 * (k % 5), "interval_ns": 2000 + (k % 4) * 40, "sound": 1500.0 + (k % 2) * 30.0, "weight": 2, "fmt": [0, 2, 1][(k // 3) % 3]}
        return {}

    write_line(p, n=60, vary=vary)
    src = open_source(str(p))
    plan = P.plan_waterfalls(src.heads, "sub21")
    st = streaming._prepare(src, "sub21", plan)
    assert st is not None and (st.i0 < 0).any() and (st.i0 >= 0).any()
    for chunk in (1, 13, 1000):
        same_blocks(reference_blocks(src, plan, "sub21", chunk), fast_blocks(src, plan, "sub21", chunk))


def test_a_trimmed_line(tmp_path):
    p = tmp_path / "t.jsf"
    write_line(p, n=70)
    trim.save_for(p, trim.TrimSet([(3, 20), (40, 66)]))
    src = open_source(str(p))
    plan = P.plan_waterfalls(src.heads, "sub20")
    assert plan.n == 18 + 27
    same_blocks(reference_blocks(src, plan, "sub20", 8), fast_blocks(src, plan, "sub20", 8))


def test_a_line_that_ends_inside_a_message(tmp_path):
    raw = write_line(tmp_path / "f.jsf", n=30)
    p = tmp_path / "cut.jsf"
    p.write_bytes(raw[:-100])
    src = open_source(str(p))
    plan = P.plan_waterfalls(src.heads, "sub21")
    same_blocks(reference_blocks(src, plan, "sub21", 11), fast_blocks(src, plan, "sub21", 11))


def test_the_other_subsystem_between_the_messages_is_read_along_or_seeked_over(tmp_path, monkeypatch):
    p = tmp_path / "gap.jsf"
    write_line(p, n=40, ns=(1500, 100))
    src = open_source(str(p))
    plan = P.plan_waterfalls(src.heads, "sub21")
    want = reference_blocks(src, plan, "sub21", 6)
    for gap in (0, 500, 1 << 30):  # every message alone / only the close ones together / everything in one read
        monkeypatch.setattr(streaming, "_RUN_GAP", gap)
        same_blocks(want, fast_blocks(src, plan, "sub21", 6))
    for run in (900, 4000):
        monkeypatch.setattr(streaming, "_RUN_MAX", run)
        same_blocks(want, fast_blocks(src, plan, "sub21", 6))


def test_a_file_that_changed_between_the_passes_is_noticed(tmp_path):
    p = tmp_path / "c.jsf"
    raw = bytearray(write_line(p, n=30))
    src = open_source(str(p))
    plan = P.plan_waterfalls(src.heads, "sub21")
    first = src.heads[3].meta["file_offset"]
    raw[first + 16 + 8 : first + 16 + 12] = struct.pack("<I", 99_999)  # another ping number
    p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="changed"):
        list(plan.fill(lambda: src.read_stream("sub21"), 10))
    p.write_bytes(bytes(raw) + b"\x00" * 7)  # a longer file
    with pytest.raises(ValueError, match="changed"):
        list(plan.fill(lambda: src.read_stream("sub21"), 10))


def test_a_trim_that_changed_between_the_passes_is_noticed(tmp_path):
    p = tmp_path / "c.jsf"
    write_line(p, n=30)
    src = open_source(str(p))
    plan = P.plan_waterfalls(src.heads, "sub21")
    trim.save_for(p, trim.TrimSet([(2, 9)]))
    with pytest.raises(ValueError, match="changed"):
        list(plan.fill(lambda: src.read_stream("sub21"), 10))


def test_the_slow_route_can_be_asked_for(jsf_path, monkeypatch):
    src = open_source(str(jsf_path))
    plan = P.plan_waterfalls(src.heads, "sub20")
    want = fast_blocks(src, plan, "sub20", 50)
    monkeypatch.setenv("SIDESCAN_SLOW_READ", "1")
    assert src.read_stream("sub20").fill_blocks(plan, 50) is None
    same_blocks(want, list(plan.fill(lambda: src.read_stream("sub20"), 50)))


def test_the_xtf_route_is_unchanged(xtf_path):
    src = open_source(str(xtf_path))
    stream = P.plan_waterfalls(src.heads).stream
    plan = P.plan_waterfalls(src.heads, stream)
    assert src.read_stream(stream).fill_blocks(plan, 20) is None
    ref = P.build_waterfalls(list(__import__("sidescan").read_pings(xtf_path)), stream=stream)
    new = P.build_waterfalls_stream(src.heads, lambda: src.read_stream(stream), stream=stream)
    assert all(np.array_equal(a.data, b.data, equal_nan=True) for a, b in zip(ref, new))


def test_the_stream_reader_is_an_iterator_of_pings(jsf_path):
    src = open_source(str(jsf_path))
    r = src.read_stream("sub21")
    first = next(r)
    rest = list(r)
    both = [first] + rest
    ref = [p for p in jsf.read_pings(str(jsf_path)) if p.stream == "sub21"]
    assert len(both) == len(ref)
    assert all(a.ping_number == b.ping_number and np.array_equal(a.samples, b.samples) for a, b in zip(both, ref))
    assert len(list(src.read_stream("sub21"))) == len(ref)


def test_read_ahead_thread_stops_with_the_consumer(tmp_path):
    p = tmp_path / "long.jsf"
    write_line(p, n=200)
    src = open_source(str(p))
    plan = P.plan_waterfalls(src.heads, "sub21")

    def threads():
        return [t for t in threading.enumerate() if t.name == "sidescan-read-ahead"]

    gen = plan.fill(lambda: src.read_stream("sub21"), 10)
    next(gen)
    assert threads()
    gen.close()
    assert not threads()
    # an error on the thread comes out in the consumer
    with open(p, "r+b") as f:
        f.seek(src.heads[-1].meta["file_offset"])
        f.write(b"\x00\x00")
    with pytest.raises(ValueError, match="changed"):
        list(plan.fill(lambda: src.read_stream("sub21"), 10))
    assert not threads()


def test_the_pick_and_the_conditioning_are_the_same_on_both_routes(jsf_path, monkeypatch):
    from sidescan import gain as G

    src = open_source(str(jsf_path))
    plan = P.plan_waterfalls(src.heads, "sub21")
    spec = G.ConditionSpec()
    fast = G.condition_streamed(plan, lambda: src.read_stream("sub21"), spec, freq_hz=400e3, bin_m=0.1, chunk_rows=37)
    monkeypatch.setenv("SIDESCAN_SLOW_READ", "1")
    slow = G.condition_streamed(plan, lambda: src.read_stream("sub21"), spec, freq_hz=400e3, bin_m=0.1, chunk_rows=37)
    for a, b in zip(fast[:2], slow[:2]):
        assert np.array_equal(a.data, b.data, equal_nan=True) and np.array_equal(a.range_m, b.range_m)
    assert np.array_equal(fast[2], slow[2], equal_nan=True)


def test_a_container_line_gives_the_same_blocks_by_the_old_route(jsf_path, tmp_path):
    from sidescan import store

    ssd = tmp_path / "l.ssd"
    store.convert(str(jsf_path), str(ssd))
    a, b = open_source(str(jsf_path)), open_source(str(ssd))
    same_pings(a.heads, b.heads)
    pa, pb = P.plan_waterfalls(a.heads, "sub20"), P.plan_waterfalls(b.heads, "sub20")
    assert b.read_stream("sub20").fill_blocks(pb, 40) is None  # a container is read through its own file object
    assert a.read_stream("sub20").fill_blocks(pa, 40) is not None
    same_blocks(list(pa.fill(lambda: a.read_stream("sub20"), 40)), list(pb.fill(lambda: b.read_stream("sub20"), 40)))
