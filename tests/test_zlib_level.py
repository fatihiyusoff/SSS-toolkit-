import os

import numpy as np
import pytest
import tifffile

from sidescan import cli
from sidescan import exporter as EX


@pytest.fixture(autouse=True)
def _reset():
    yield
    EX.set_zlib_level(None)


def test_level_changes_the_file_not_the_pixels(tmp_path, jsf_path):
    common = ["--pixel", "0.2", "--stream", "sub21", "--nav-edit", "none", "--float", "--tiled", "yes"]
    sizes = {}
    pics = {}
    for lv in ("1", "9"):
        pre = str(tmp_path / f"z{lv}")
        assert cli.main(["--zlib-level", lv, "mosaic", str(jsf_path), "-o", pre, *common]) == 0
        sizes[lv] = (os.path.getsize(pre + ".tif"), os.path.getsize(pre + ".float.tif"))
        pics[lv] = (tifffile.imread(pre + ".tif"), tifffile.imread(pre + ".float.tif"))
        with tifffile.TiffFile(pre + ".tif") as tf:
            assert tf.pages[0].compression.name in ("ADOBE_DEFLATE", "DEFLATE")  # still zlib, whatever the level
    assert np.array_equal(pics["1"][0], pics["9"][0]) and np.array_equal(pics["1"][1], pics["9"][1], equal_nan=True)
    # (the file sizes of a noisy synthetic scene say nothing about the level; test_level_is_applied checks them on a compressible picture)


def test_bad_level_is_a_message(tmp_path, jsf_path, capsys):
    assert cli.main(["--zlib-level", "12", "mosaic", str(jsf_path), "-o", str(tmp_path / "x")]) == 2
    assert "zlib level" in capsys.readouterr().err


def test_level_is_applied(tmp_path):
    """On a compressible picture level 1 gives a larger file than level 9, and both read back the same."""
    rng = np.random.default_rng(0)
    a = (np.cumsum(rng.normal(0, 1, (600, 600)), axis=1) % 256).astype(np.uint8)
    size = {}
    for lv in (1, 9):
        EX.set_zlib_level(lv)
        p = str(tmp_path / f"l{lv}.tif")
        tifffile.imwrite(p, a, tile=(256, 256), **EX._zlib_kw())
        size[lv] = os.path.getsize(p)
        assert np.array_equal(tifffile.imread(p), a)
    assert size[1] > size[9]
    EX.set_zlib_level(None)
    assert EX._zlib_kw() == {"compression": "zlib"}
    with pytest.raises(ValueError):
        EX.set_zlib_level(0)
