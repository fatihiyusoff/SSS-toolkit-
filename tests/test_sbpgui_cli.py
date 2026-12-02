"""The sbpgui command line (works with or without PySide6)."""
import importlib.util

import pytest

from sidescan import cli


def test_sbpgui_is_a_subcommand():
    with pytest.raises(SystemExit) as e:
        cli.main(["sbpgui", "--help"])
    assert e.value.code == 0


@pytest.mark.skipif(importlib.util.find_spec("PySide6") is not None, reason="PySide6 is installed")
def test_without_pyside6_it_says_how_to_install_it(capsys):
    assert cli.main(["sbpgui", "--selftest"]) == 2
    assert "pip install PySide6" in capsys.readouterr().err
