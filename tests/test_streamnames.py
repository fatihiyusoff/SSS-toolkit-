"""LF / HF instead of sub20 / sub21: what is shown, and what is accepted as input."""
import numpy as np
import pytest

from sidescan import contacts as CT
from sidescan import panel as PN
from sidescan import streamnames as SN
from sidescan import viewer as V
from sidescan.model import Ping
from sidescan.processing import build_waterfalls


def _ping(stream, n, side, f):
    return Ping(time=float(n), ping_number=n, side=side, stream=stream, frequency_hz=f, range_start_m=0.0, range_step_m=0.1,
                samples=np.ones(20, np.float32), lat=1.0, lon=100.0)


def _pings():
    out = []
    for n in range(6):
        for st, f in (("sub20", 125e3), ("sub21", 410e3)):
            out += [_ping(st, n, "port", f), _ping(st, n, "stbd", f)]
    return out


def test_display_names():
    assert SN.display("sub20") == "LF" and SN.display("sub21") == "HF"
    assert SN.display("f410") == "f410" and SN.display("") == "" and SN.display(None) == ""


@pytest.mark.parametrize("text,want", [("LF", "sub20"), ("hf", "sub21"), (" Hf 410 kHz ", "sub21"), ("sub21", "sub21"), ("f410", "f410"),
                                       ("", ""), (None, None)])
def test_resolve_accepts_labels_any_case_and_the_file_names(text, want):
    assert SN.resolve(text) == want


def test_resolve_only_when_the_file_has_that_stream():
    assert SN.resolve("LF", ["sub21"]) == "LF"  # not there: left alone so the caller reports it
    assert SN.resolve("HF 410 kHz", ["sub20", "sub21"]) == "sub21"
    assert SN.resolve("sub20 125 kHz", ["sub20", "sub21"]) == "sub20"


def test_build_waterfalls_and_choose_stream_take_lf_hf():
    ps = _pings()
    assert build_waterfalls(ps, stream="HF")[0].stream == "sub21"
    assert build_waterfalls(ps, stream="lf")[0].stream == "sub20"
    assert build_waterfalls(ps, stream="sub21")[0].stream == "sub21"
    assert V.choose_stream(ps, "HF") == "sub21" and V.choose_stream(ps, "LF") == "sub20"
    with pytest.raises(ValueError):
        build_waterfalls(ps, stream="MF")


def test_choose_stream_lf_hf_follow_the_frequency_for_other_names():
    ps = [_ping("f125", 0, "port", 125e3), _ping("f410", 0, "port", 410e3)]
    assert V.choose_stream(ps, "HF") == "f410" and V.choose_stream(ps, "LF") == "f125"


def test_panel_and_contacts_show_lf_hf_but_keep_the_stored_name():
    raw = V.RawLine(path="/x/a.jsf", name="a.jsf", fmt="jsf", size_mb=1.0,
                    streams={"sub20": {"pings": 5, "freq_hz": 125e3, "max_range_m": 100.0},
                             "sub21": {"pings": 5, "freq_hz": 410e3, "max_range_m": 50.0}},
                    **{k: v for k, v in _raw_defaults().items()})
    text = " | ".join(a + " " + b for a, b in PN.acoustic_rows(raw))
    assert "Stream LF" in text and "Stream HF" in text and "sub2" not in text
    c = CT.Contact(number=1, line="a", ping=1, time=0.0, ground_m=-10.0, E=1.0, N=2.0, zone=48, north=True, lat=0.0, lon=100.0,
                   stream="sub21")
    assert c.stream == "sub21"  # what is saved in the sidecar
    assert CT.FIELDS["stream"][1](c) == "HF"  # what the exports and the panel show
    assert CT.value(c, "stream", 2) == "HF"


def _raw_defaults():
    import dataclasses
    d = {}
    for f in dataclasses.fields(V.RawLine):
        if f.name in ("path", "name", "fmt", "size_mb", "streams"):
            continue
        if f.default is not dataclasses.MISSING or f.default_factory is not dataclasses.MISSING:
            continue
        ann = str(f.type)
        d[f.name] = (np.zeros(0) if "ndarray" in ann else 0.0 if "float" in ann else 0 if "int" in ann else False if "bool" in ann
                     else "" if "str" in ann else None)
    return d
