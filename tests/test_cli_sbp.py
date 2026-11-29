"""The ``sbp`` command: a SEG-Y or JSF sub-bottom line to a summary, a seabed pick and a picture."""
import csv
import os

import numpy as np
import pytest

from sidescan import cli
from sidescan import sbp as S
from test_sbp import _geo_traces, jsf_sbp, synth_section  # noqa: F401  (the fixtures and helpers of the sub-bottom tests)


def _sgy(tmp_path, n=60):
    tr, seabed = synth_section(n_traces=n, n_samples=1600)
    n_tr = tr.n_traces
    tr = S.SbpTraces(data=tr.data, sample_interval_s=tr.sample_interval_s, delay_s=0.0, is_envelope=False,
                     time=1_750_000_000.0 + np.arange(n_tr), x=103.0 + 1e-4 * np.arange(n_tr), y=3.5 + 5e-5 * np.arange(n_tr), coord_kind="geographic")
    p = str(tmp_path / "line.sgy")
    S.to_segy(tr, p)
    return p, seabed


def test_sbp_command_on_segy_gives_summary_pick_picture_and_csv(tmp_path, capsys):
    p, seabed = _sgy(tmp_path)
    assert cli.main(["sbp", p, "--pick-csv", "--velocity", "1500"]) == 0
    out = capsys.readouterr().out
    assert "SEG-Y rev" in out and "60 traces read" in out and "seabed pick" in out and "position (geographic)" in out
    assert os.path.getsize(tmp_path / "line.sbp.png") > 5000
    rows = list(csv.reader(open(tmp_path / "line.sbp.pick.csv")))
    assert rows[0][0] == "trace" and len(rows) == 61
    twt_ms = np.array([float(r[4]) for r in rows[1:]])
    assert np.nanmedian(np.abs(twt_ms - seabed * 1e3)) < 0.5  # the pick follows the synthetic seabed to within half a millisecond


def test_sbp_command_on_jsf_converts_to_segy(jsf_sbp, tmp_path, capsys):  # noqa: F811
    path, _truth = jsf_sbp
    out_sgy = tmp_path / "conv.sgy"
    assert cli.main(["sbp", str(path), "--export-segy", str(out_sgy), "--no-image", "-o", str(tmp_path / "j")]) == 0
    text = capsys.readouterr().out
    assert "JSF sub-bottom" in text and "12 traces read" in text
    assert S.read_segy(str(out_sgy)).n_traces == 12


def test_sbp_command_step_max_traces_depth_and_no_gain(tmp_path):
    p, _ = _sgy(tmp_path, n=40)
    assert cli.main(["sbp", p, "--step", "2", "--max-traces", "30", "--domain", "depth", "--no-gain", "--agc", "20", "-o", str(tmp_path / "o")]) == 0
    assert (tmp_path / "o.png").exists()


def test_sbp_command_errors_are_messages_not_tracebacks(tmp_path, capsys):
    assert cli.main(["sbp", str(tmp_path / "missing.sgy")]) == 2
    other = tmp_path / "x.txt"
    other.write_text("hello")
    assert cli.main(["sbp", str(other)]) == 2
    assert "extension" in capsys.readouterr().err
    bad = tmp_path / "bad.sgy"
    bad.write_bytes(b"not a segy file")
    assert cli.main(["sbp", str(bad)]) == 2
