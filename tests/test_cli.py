import csv

from PIL import Image

from sidescan.cli import main


def test_info_jsf(jsf_path, capsys):
    assert main(["info", str(jsf_path)]) == 0
    out = capsys.readouterr().out
    assert "JSF" in out and "sub20" in out and "sub21" in out
    assert "type 2002" in out and "480 pings" not in out  # per-side counts are 240
    assert "240 pings" in out


def test_info_xtf(xtf_path, capsys):
    assert main(["info", str(xtf_path)]) == 0
    out = capsys.readouterr().out
    assert "XTF" in out and "EdgeTech 4200" in out and "f100" in out


def test_waterfall_png(jsf_path, tmp_path):
    out = tmp_path / "w.png"
    assert main(["waterfall", str(jsf_path), "-o", str(out), "--ground", "--egn", "101"]) == 0
    im = Image.open(out)
    assert im.size[1] == 240 and im.size[0] > 2000


def test_waterfall_annotated_xtf(xtf_path, tmp_path):
    out = tmp_path / "w.png"
    assert main(["waterfall", str(xtf_path), "-o", str(out), "--annotate", "--stride", "2", "--cmap", "copper"]) == 0
    assert out.stat().st_size > 5000


def test_nav_csv(jsf_path, tmp_path):
    out = tmp_path / "nav.csv"
    assert main(["nav", str(jsf_path), "-o", str(out)]) == 0
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 480  # 240 pings x 2 streams
    assert float(rows[0]["lat"]) > 3.12 and rows[0]["time_utc"].endswith("Z")


def test_bad_file_returns_error(tmp_path, capsys):
    p = tmp_path / "x.bin"
    p.write_bytes(b"nope")
    assert main(["info", str(p)]) == 2


def test_navfilter_command_writes_latlon_csv_and_qc(jsf_path, tmp_path, capsys):
    out = tmp_path / "nf"
    assert main(["navfilter", str(jsf_path), "-o", str(out), "--stream", "sub20", "--offset-stbd", "1.0"]) == 0
    text = capsys.readouterr().out
    assert "Kalman" in text and "fixes" in text
    rows = list(csv.DictReader(open(str(out) + ".nav.csv")))
    assert rows and {"lat", "lon", "sigma_m", "raw_lat", "heading_deg"} <= set(rows[0])
    assert 3.0 < float(rows[0]["lat"]) < 3.3 and 101.0 < float(rows[0]["lon"]) < 102.0
    assert (tmp_path / "nf.navqc.png").stat().st_size > 5000


def test_mosaic_window_method_and_nav_outputs(jsf_path, tmp_path, capsys):
    out = tmp_path / "m"
    assert main(["mosaic", str(jsf_path), "-o", str(out), "--stream", "sub20", "--pixel", "0.5",
                 "--nav-method", "window", "--nav-window", "20", "--nav-csv"]) == 0
    assert "window smoothing 20" in capsys.readouterr().out
    assert (tmp_path / "m.tif").exists() and (tmp_path / "m.nav.csv").exists()


def test_mosaic_fast_gain_gives_a_similar_picture(jsf_path, tmp_path):
    import numpy as np
    import tifffile

    outs = []
    for flag in ([], ["--fast-gain"]):
        o = str(tmp_path / ("fast" if flag else "ref"))
        assert main(["mosaic", str(jsf_path), "--stream", "LF", "--pixel", "0.25", "-o", o, *flag]) == 0
        outs.append(tifffile.imread(o + ".tif").astype(np.int16))
    a, b = outs
    assert a.shape == b.shape
    both = (a > 0) & (b > 0)
    assert both.mean() > 0.9 * (a > 0).mean()  # nearly the same cells are covered
    assert np.abs(a - b)[both].mean() < 6  # grey levels, on a 0-255 scale
