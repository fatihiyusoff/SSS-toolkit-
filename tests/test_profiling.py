"""``sidescan --profile``: stage times and peak memory of one command."""
import os

from sidescan import cli, profiling


def test_stage_is_a_no_op_when_off():
    profiling._on = False
    profiling._rows.clear()
    with profiling.stage("x"):
        pass
    assert profiling._rows == []


def test_report_lists_the_stages_and_the_machine():
    profiling.enable()
    with profiling.stage("alpha"):
        sum(range(1000))
    with profiling.stage("alpha"):
        pass
    with profiling.stage("beta"):
        pass
    text = profiling.report("mosaic x.jsf")
    profiling._on = False
    assert "alpha" in text and "beta" in text and "total" in text
    assert text.count("alpha") == 1  # stages of one name are added up
    assert "logical cores" in text and "NumPy" in text


def test_peak_memory_is_positive_where_known():
    pk = profiling.peak_mb()
    assert pk is None or pk > 0


def test_cli_profile_prints_and_saves_the_table(jsf_path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    out = str(tmp_path / "m")
    try:
        rc = cli.main(["--profile", "mosaic", str(jsf_path), "--stream", "LF", "--pixel", "0.5", "-o", out])
    finally:
        profiling._on = False
    assert rc == 0
    text = capsys.readouterr().out
    assert "build mosaic" in text and "gain conditioning" in text and "profile saved" in text
    saved = (tmp_path / "sidescan_profile.txt").read_text(encoding="utf-8")
    assert "read and parse pings" in saved


def test_cli_profile_detail_adds_the_slowest_functions(jsf_path, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    try:
        rc = cli.main(["--profile-detail", "mosaic", str(jsf_path), "--stream", "LF", "--pixel", "0.5", "-o", str(tmp_path / "m")])
    finally:
        profiling._on = False
    assert rc == 0
    assert "slowest functions" in capsys.readouterr().out


def test_no_profile_file_without_the_switch(jsf_path, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli.main(["mosaic", str(jsf_path), "--stream", "LF", "--pixel", "0.5", "-o", str(tmp_path / "m")])
    assert not os.path.exists(tmp_path / "sidescan_profile.txt")


def test_indented_stages_follow_their_parent_and_are_not_counted_twice():
    import time

    profiling.enable()
    with profiling.stage("parent"):
        with profiling.stage("  child"):
            time.sleep(0.05)
    text = profiling.report()
    profiling._on = False
    lines = [ln for ln in text.splitlines() if ln.startswith(("parent", "  child", "(not marked)"))]
    assert [ln.split()[0] for ln in lines][:2] == ["parent", "child"]
    assert not any(ln.startswith("(not marked)") for ln in lines)  # the child's time is inside the parent's
