import os
import tempfile

import pytest

import synth

# the GUI tests must never read or write the real ~/.sidescan_toolkit
os.environ.setdefault("SIDESCAN_CONFIG_DIR", tempfile.mkdtemp(prefix="sss_cfg_"))


@pytest.fixture(scope="session")
def scene20():
    return synth.make_scene(seed=1)


@pytest.fixture(scope="session")
def scene21():
    return synth.make_scene(n_pings=240, n_samples=1000, range_max=40.0, seed=2)


@pytest.fixture(scope="session")
def jsf_path(tmp_path_factory, scene20, scene21):
    p = tmp_path_factory.mktemp("jsf") / "demo.jsf"
    synth.write_jsf(p, scene20, scene21)
    return p


@pytest.fixture(scope="session")
def xtf_path(tmp_path_factory, scene20):
    p = tmp_path_factory.mktemp("xtf") / "demo.xtf"
    synth.write_xtf(p, scene20)
    return p
