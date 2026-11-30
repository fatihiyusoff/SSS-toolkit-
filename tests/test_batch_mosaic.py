"""Several lines in one ``mosaic`` call: one mosaic each, identical to running them one by one, several at the same time."""
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from sidescan import cli

COMMON = ["--pixel", "0.5", "--stream", "sub21", "--nav-edit", "none"]


def _lines(tmp_path, jsf_path, names=("A", "B", "C")):
    d = tmp_path / "in"
    d.mkdir()
    out = []
    for n in names:
        p = d / f"{n}.jsf"
        shutil.copy(jsf_path, p)
        out.append(str(p))
    return out


def _single(tmp_path, path, tag):
    pre = str(tmp_path / f"single_{tag}")
    assert cli.main(["mosaic", path, "-o", pre, *COMMON]) == 0
    return tifffile.imread(pre + ".tif")


def test_batch_in_process_equals_single_file_runs(tmp_path, jsf_path):
    files = _lines(tmp_path, jsf_path, ("A", "B"))
    ref = _single(tmp_path, files[0], "a")
    out = tmp_path / "out"
    assert cli.main(["mosaic", *files, "-o", str(out), "--jobs", "1", *COMMON]) == 0
    for n in ("A", "B"):
        got = tifffile.imread(str(out / f"{n}.sub21.mosaic.tif"))
        assert got.shape == ref.shape and np.array_equal(got, ref)


def test_batch_in_separate_processes_equals_single_file_runs(tmp_path, jsf_path):
    """``--jobs 2`` runs each line in its own (spawned) process; the pictures are the same bit for bit."""
    files = _lines(tmp_path, jsf_path, ("A", "B", "C"))
    ref = _single(tmp_path, files[0], "a")
    out = tmp_path / "out"
    assert cli.main(["--workers", "2", "mosaic", *files, "-o", str(out), "--jobs", "2", *COMMON]) == 0
    for n in ("A", "B", "C"):
        got = tifffile.imread(str(out / f"{n}.sub21.mosaic.tif"))
        assert np.array_equal(got, ref)


def test_batch_without_folder_writes_next_to_each_file(tmp_path, jsf_path):
    files = _lines(tmp_path, jsf_path, ("A", "B"))
    assert cli.main(["mosaic", *files, "--jobs", "1", *COMMON]) == 0
    for f in files:
        assert (tmp_path / "in" / (f.rsplit("/", 1)[-1][:-4] + ".sub21.mosaic.tif")).exists()


def test_wildcard_is_expanded_by_the_program(tmp_path, jsf_path):
    files = _lines(tmp_path, jsf_path, ("B", "A"))
    got = cli._expand_files([str(tmp_path / "in" / "*.jsf")])
    assert got == sorted(files)  # in name order, whatever order the shell would give
    assert cli._expand_files([files[0], files[0]]) == [files[0]]  # a repeated file is used once
    with pytest.raises(FileNotFoundError):
        cli._expand_files([str(tmp_path / "in" / "*.xtf")])
    with pytest.raises(FileNotFoundError):
        cli._expand_files([str(tmp_path / "missing.jsf")])


def test_one_bad_line_does_not_stop_the_others(tmp_path, jsf_path, capsys):
    files = _lines(tmp_path, jsf_path, ("A", "B"))
    bad = tmp_path / "in" / "Bad.jsf"
    bad.write_bytes(b"not a sonar file")
    out = tmp_path / "out"
    for jobs in ("1", "2"):
        rc = cli.main(["--workers", "2", "mosaic", files[0], str(bad), files[1], "-o", str(out), "--jobs", jobs, *COMMON])
        text = capsys.readouterr().out
        assert rc == 2 and "1 of 3 lines failed: Bad.jsf" in text
        assert (out / "A.sub21.mosaic.tif").exists() and (out / "B.sub21.mosaic.tif").exists()


def test_two_lines_with_the_same_name_in_one_folder_are_refused(tmp_path, jsf_path):
    a = tmp_path / "x"
    b = tmp_path / "y"
    a.mkdir()
    b.mkdir()
    shutil.copy(jsf_path, a / "L.jsf")
    shutil.copy(jsf_path, b / "L.jsf")
    rc = cli.main(["mosaic", str(a / "L.jsf"), str(b / "L.jsf"), "-o", str(tmp_path / "o"), *COMMON])
    assert rc == 2
    assert not list((tmp_path / "o").glob("*.tif"))  # nothing was written


@pytest.mark.parametrize("workers,jobs,n,expect", [
    (12, None, 9, (2, 6)),     # his PC: 12 cores, 9 lines -> 2 lines at once (about 3.4 GB each), 6 tile threads each
    (12, None, 2, (2, 6)),     # fewer lines than jobs: all the cores are still used
    (2, None, 5, (1, 2)),      # a small machine: one line at a time
    (12, "4", 9, (4, 3)),     # more lines at once only when asked
    (12, "1", 9, (1, 12)),     # --jobs 1: the whole budget goes to the tiles of one line
    (12, "6", 9, (6, 2)),
    (12, "50", 3, (3, 4)),     # never more jobs than lines
])
def test_job_plan_splits_the_cpu_budget(workers, jobs, n, expect, monkeypatch):
    from sidescan import mosaic as MO

    monkeypatch.setattr(MO, "_workers", workers)
    assert cli._plan_jobs(SimpleNamespace(workers=str(workers), jobs=jobs), n) == expect


def test_job_plan_without_workers_uses_the_cpu_count(monkeypatch):
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 8)
    assert cli._plan_jobs(SimpleNamespace(workers=None, jobs=None), 10) == (2, 4)
    monkeypatch.setattr(cli.os, "cpu_count", lambda: 64)
    assert cli._plan_jobs(SimpleNamespace(workers=None, jobs=None), 10) == (2, 8)  # the budget is at most 16
