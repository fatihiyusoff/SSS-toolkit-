"""The compiled inner loop gives the same grid as the NumPy code (checked here with the loop run as plain Python)."""
import numpy as np
import pytest

import sidescan as ss
from sidescan import kernels
from sidescan import mosaic as mz


@pytest.fixture(scope="module")
def prepared(jsf_path):
    pings = list(ss.read_pings(jsf_path))
    port, stbd = ss.build_waterfalls(pings, stream="sub20")
    alt = ss.estimate_altitude(port, stbd)
    port, stbd = (ss.slant_to_ground(w, alt) for w in (port, stbd))
    return port, stbd, mz.build_track(port, window_s=20.0, heading_source="header")


@pytest.fixture(autouse=True)
def _restore_engine():
    old = kernels._engine
    yield
    kernels._engine = old


def _grid(prepared, px=1.0, rng=40.0):
    port, stbd, track = prepared
    sides = mz._prepare_sides(port, stbd, track, px, rng, 1.5)
    xs, ys = mz._ping_ends(track, sides)
    west, north, H, W = mz._grid(xs, ys, px, True)
    return sides, track, px, west, north, H, W


def test_python_loop_equals_numpy_exactly(prepared):
    sides, track, px, west, north, H, W = _grid(prepared)
    kernels.set_engine("numpy")
    a, ca = mz._accumulate(sides, track, px, 1.5, west, north, H, W, None, 32)
    kernels.set_engine("python")
    b, cb = mz._accumulate(sides, track, px, 1.5, west, north, H, W, None, 32)
    assert int(ca.sum()) > 1000
    assert np.array_equal(ca, cb)
    assert np.array_equal(a, b)  # same float32 bits


def test_python_loop_equals_numpy_on_a_pruned_window(prepared):
    sides, track, px, west, north, H, W = _grid(prepared)
    h, w = H // 3, W // 3  # a window inside the grid, as one tile of the tiled build
    kernels.set_engine("numpy")
    a, ca = mz._accumulate(sides, track, px, 1.5, west + w * px, north - h * px, h, w, None, 7, prune=True)
    kernels.set_engine("python")
    b, cb = mz._accumulate(sides, track, px, 1.5, west + w * px, north - h * px, h, w, None, 7, prune=True)
    assert np.array_equal(ca, cb) and np.array_equal(a, b)


def test_engine_names_and_errors():
    kernels.set_engine("AUTO")
    assert kernels.engine() in ("numba", "numpy")
    with pytest.raises(ValueError):
        kernels.set_engine("fortran")
    if not kernels.HAVE_NUMBA:
        with pytest.raises(ValueError, match="numba"):
            kernels.set_engine("numba")


def test_a_failing_compiled_loop_falls_back_to_numpy(prepared, monkeypatch):
    sides, track, px, west, north, H, W = _grid(prepared)
    kernels.set_engine("numpy")
    a, ca = mz._accumulate(sides, track, px, 1.5, west, north, H, W, None, 32)

    def boom():
        raise RuntimeError("cannot compile")

    monkeypatch.setattr(kernels, "HAVE_NUMBA", True)
    monkeypatch.setattr(kernels, "_compiled", boom)
    monkeypatch.setattr(kernels, "_warned", False)
    kernels._engine = "numba"
    with pytest.warns(RuntimeWarning, match="numba engine failed"):
        b, cb = mz._accumulate(sides, track, px, 1.5, west, north, H, W, None, 32)
    assert kernels._engine == "numpy"
    assert np.array_equal(ca, cb) and np.array_equal(a, b)


def test_cli_engine_option(jsf_path, tmp_path):
    from sidescan import cli

    rc = cli.main(["--engine", "auto", "mosaic", str(jsf_path), "--stream", "LF", "--pixel", "1", "-o", str(tmp_path / "m")])
    assert rc == 0 and (tmp_path / "m.tif").exists()
