"""Reading and conditioning a line in passes and row blocks: the result must be the one of the whole-array path, bit for bit."""
import numpy as np
import pytest

import sidescan
from sidescan import gain as G
from sidescan import jsf
from sidescan import processing as P
from sidescan import viewer as V
from sidescan.streaming import open_source


def _same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


# -- the header pass -------------------------------------------------------------------------------------------
def test_header_pass_gives_every_header_field_and_the_right_sample_count(jsf_path):
    full = list(jsf.read_pings(jsf_path))
    head = list(jsf.read_pings(jsf_path, headers_only=True))
    assert len(full) == len(head) > 100
    for a, b in zip(full, head):
        assert (a.ping_number, a.side, a.stream, a.time, a.lat, a.lon, a.heading_deg, a.altitude_m, a.frequency_hz) == \
               (b.ping_number, b.side, b.stream, b.time, b.lat, b.lon, b.heading_deg, b.altitude_m, b.frequency_hz)
        assert a.n_samples == b.n_samples and a.range_start_m == b.range_start_m and a.range_step_m == b.range_step_m
        assert a.max_range_m == b.max_range_m and a.meta["file_offset"] == b.meta["file_offset"]
    assert head[0].samples.strides == (0,) and not head[0].samples.any()   # a broadcast zero: no memory behind it


def test_only_the_wanted_subsystem_is_read(jsf_path):
    only = list(jsf.read_pings(jsf_path, subsystems=[21]))
    both = [p for p in jsf.read_pings(jsf_path) if p.stream == "sub21"]
    assert len(only) == len(both) > 0 and all(_same(a.samples, b.samples) and a.ping_number == b.ping_number for a, b in zip(only, both))


# -- the waterfalls --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [{}, {"stride": 3}, {"max_pings": 50}, {"stride": 2, "max_pings": 40, "max_range_m": 30.0}])
@pytest.mark.parametrize("stream", ["sub20", "sub21"])
def test_streamed_waterfalls_equal_the_ones_built_from_a_list(jsf_path, stream, kw):
    pings = list(sidescan.read_pings(jsf_path))
    ref = P.build_waterfalls(pings, stream=stream, **kw)
    src = open_source(str(jsf_path))
    new = P.build_waterfalls_stream(src.heads, lambda: src.read_stream(stream), stream=stream, **kw)
    for a, b in zip(ref, new):
        assert _same(a.data, b.data) and _same(a.range_m, b.range_m) and a.side == b.side and a.stream == b.stream
        for f in ("ping_number", "time", "lat", "lon", "heading", "altitude", "pitch"):
            assert _same(getattr(a, f), getattr(b, f)), f


def test_the_xtf_path_streams_too(xtf_path):
    pings = list(sidescan.read_pings(xtf_path))
    ref = P.build_waterfalls(pings)
    src = open_source(str(xtf_path))
    stream = P.build_waterfalls(pings)[0].stream
    new = P.build_waterfalls_stream(src.heads, lambda: src.read_stream(stream), stream=stream)
    assert all(_same(a.data, b.data) for a, b in zip(ref, new))


@pytest.mark.parametrize("chunk", [1, 7, 64, 10_000])
def test_row_blocks_join_up_to_the_whole_waterfall(jsf_path, chunk):
    src = open_source(str(jsf_path))
    plan = P.plan_waterfalls(src.heads, "sub20")
    whole = P.build_waterfalls(list(sidescan.read_pings(jsf_path)), stream="sub20")
    got, last = {"port": [], "stbd": []}, 0
    for a, b, d in plan.fill(lambda: src.read_stream("sub20"), chunk):
        assert a == last and b - a <= chunk and d["port"].shape == (b - a, plan.n_bins)
        last = b
        for s in got:
            got[s].append(d[s])
    assert last == plan.n
    assert _same(np.vstack(got["port"]), whole[0].data) and _same(np.vstack(got["stbd"]), whole[1].data)


def test_a_file_that_changes_between_the_passes_is_noticed(jsf_path, tmp_path):
    src = open_source(str(jsf_path))
    plan = P.plan_waterfalls(src.heads, "sub20")
    short = [p for p in src.read_stream("sub20")][:-4]
    with pytest.raises(ValueError, match="changed"):
        for _ in plan.fill(lambda: iter(short), 50):
            pass


# -- the bottom pick and the conditioning ----------------------------------------------------------------------
@pytest.mark.parametrize("chunk", [5, 33, 1000])
def test_bottom_pick_in_blocks_is_the_whole_line_pick(jsf_path, chunk):
    pings = list(sidescan.read_pings(jsf_path))
    port, stbd = P.build_waterfalls(pings, stream="sub20")
    ref = P.estimate_altitude(port, stbd)
    src = open_source(str(jsf_path))
    plan = P.plan_waterfalls(src.heads, "sub20")

    def sweep():
        for a, b, d in plan.fill(lambda: src.read_stream("sub20"), chunk):
            yield a, b, plan.waterfall("port", d["port"], a, b), plan.waterfall("stbd", d["stbd"], a, b)

    assert _same(P.estimate_altitude_stream(sweep, plan.n, plan.altitude), ref)


SPECS = {
    "default egn": dict(),
    "tvg+egn": dict(gain_method="tvg+egn"),
    "agc": dict(gain_method="agc"),
    "no gain": dict(gain_method="none", ping_eq=0, destripe=0),
    "header bottom": dict(bottom_method="header"),
    "fixed bottom": dict(bottom_method="fixed", bottom_fixed_m=9.0, bottom_offset_m=0.3),
    "nadir": dict(nadir_m=2.0, nadir_fill=True),
}


@pytest.mark.parametrize("name", list(SPECS))
@pytest.mark.parametrize("bin_m", [None, 0.2])
def test_conditioning_in_blocks_equals_the_whole_array_conditioning(jsf_path, name, bin_m):
    spec = G.ConditionSpec(**SPECS[name])
    pings = list(sidescan.read_pings(jsf_path))
    port, stbd = P.build_waterfalls(pings, stream="sub20")
    rp, rs, ra = G.condition(port, stbd, spec, freq_hz=100e3, ground=True, gain=True, bin_m=bin_m)
    src = open_source(str(jsf_path))
    plan = P.plan_waterfalls(src.heads, "sub20")
    for chunk in (23, 10_000):
        np_, ns, na = G.condition_streamed(plan, lambda: src.read_stream("sub20"), spec, freq_hz=100e3, gain=True, bin_m=bin_m, chunk_rows=chunk)
        assert _same(np_.data, rp.data) and _same(ns.data, rs.data) and _same(np_.range_m, rp.range_m) and _same(na, ra), (name, chunk)
        assert np_.range_type == "ground" and _same(np_.ping_number, rp.ping_number) and _same(np_.time, rp.time)


def test_a_saved_bottom_track_is_used_in_blocks_too(jsf_path):
    from sidescan import bottom as BT

    wd = V._load_waterfall(str(jsf_path), V.Settings(), raw=True, stream="sub20")
    ed = BT.BottomEditor(wd)
    ed.track_all()
    ed.channel = "stbd"
    ed.offset(3.0)                                       # a different track for each side
    spec = G.ConditionSpec(bottom_track=ed.track)
    port, stbd = P.build_waterfalls(list(sidescan.read_pings(jsf_path)), stream="sub20")
    rp, _rs, ra = G.condition(port, stbd, spec, freq_hz=100e3)
    src = open_source(str(jsf_path))
    plan = P.plan_waterfalls(src.heads, "sub20")
    np_, _ns, na = G.condition_streamed(plan, lambda: src.read_stream("sub20"), spec, freq_hz=100e3, chunk_rows=40)
    assert _same(np_.data, rp.data) and _same(na, ra)


# -- the viewer ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ground,egn,mask", [(True, True, False), (True, False, False), (False, True, True), (False, False, True)])
def test_the_viewer_gives_the_same_waterfalls_from_a_source_and_from_a_list(jsf_path, ground, egn, mask):
    st = V.Settings()
    pings = list(sidescan.read_pings(jsf_path))
    src = open_source(str(jsf_path))
    stream = V.choose_stream(src.heads, st.freq)
    o1, o0 = {}, {}
    a = V._prepare_waterfalls(src, stream, st, ground=ground, egn=egn, path=str(jsf_path), mask_water=mask, out=o1)
    b = V._prepare_waterfalls(pings, stream, st, ground=ground, egn=egn, path=str(jsf_path), mask_water=mask, out=o0)
    assert _same(a[0].data, b[0].data) and _same(a[1].data, b[1].data) and _same(a[0].range_m, b[0].range_m)
    assert _same(o1["altitude"], o0["altitude"]) if o0["altitude"] is not None else o1["altitude"] is None


def test_the_processed_line_and_the_waterfall_do_not_depend_on_how_the_file_was_read(jsf_path):
    """The whole of ``_process_line`` / ``_load_waterfall`` (which read in passes) against the same functions fed with a list."""
    from unittest import mock

    from sidescan.streaming import PingSource

    st = V.Settings()
    ln = V._process_line(str(jsf_path), st)
    wd = V._load_waterfall(str(jsf_path), st, ground=True)
    orig = V._prepare_waterfalls

    def list_style(src, *a, **k):          # what the code did before: every ping of the file as one list
        if isinstance(src, PingSource):
            src = list(sidescan.read_pings(src.path))
        return orig(src, *a, **k)

    with mock.patch.object(V, "_prepare_waterfalls", list_style):
        ln0 = V._process_line(str(jsf_path), st)
        wd0 = V._load_waterfall(str(jsf_path), st, ground=True)
    assert np.array_equal(np.asarray(ln.img), np.asarray(ln0.img)) and np.array_equal(np.asarray(ln.level), np.asarray(ln0.level))
    assert np.array_equal(wd.img, wd0.img) and np.array_equal(wd.range_m, wd0.range_m) and np.array_equal(wd.time, wd0.time, equal_nan=True)


def test_cli_mosaic_streamed_equals_load_all(jsf_path, tmp_path):
    import numpy as np
    import tifffile

    from sidescan.cli import main

    outs = []
    for flag in ([], ["--load-all"]):
        o = str(tmp_path / ("all" if flag else "streamed"))
        assert main(["mosaic", str(jsf_path), "--stream", "LF", "--pixel", "0.25", "-o", o, *flag]) == 0
        outs.append(tifffile.imread(o + ".tif"))
    assert np.array_equal(outs[0], outs[1])  # the same picture, only the memory differs


def test_cli_mosaic_streamed_with_stride_and_max_pings(jsf_path, tmp_path):
    import numpy as np
    import tifffile

    from sidescan.cli import main

    outs = []
    for flag in ([], ["--load-all"]):
        o = str(tmp_path / ("all" if flag else "streamed"))
        assert main(["mosaic", str(jsf_path), "--stream", "HF", "--stride", "2", "--max-pings", "80", "--pixel", "0.5", "-o", o, *flag]) == 0
        outs.append(tifffile.imread(o + ".tif"))
    assert np.array_equal(outs[0], outs[1])
