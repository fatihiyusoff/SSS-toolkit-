"""Audit: sidecar files (contacts, trim, project) with unicode names, damaged JSON and NaN positions."""
import json
import os

import pytest

from sidescan import contacts as C
from sidescan import project, trim


def _book_with_three(tmp_path):
    line = tmp_path / "L 1.jsf"
    line.write_bytes(b"x")
    book = C.ContactBook()
    base = dict(ping=1, time=1.7e9, ground_m=10.0, E=1.0, N=2.0, zone=47, north=True, lat=3.1, lon=101.6)
    book.new_contact(str(line), label="Ünï 日本 ⚓", notes='say "hi"   tab\t', cls="Wreck", **base)
    book.new_contact(str(line), **base)
    book.new_contact(str(line), **base)
    book.save()
    return line


def test_contacts_unicode_round_trip(tmp_path):
    line = _book_with_three(tmp_path)
    cs = C.ContactBook().line(str(line))
    assert cs.contacts[0].label == "Ünï 日本 ⚓" and cs.contacts[0].notes == 'say "hi"   tab\t'
    out = tmp_path / "c.csv"
    C.to_csv(cs.contacts, str(out))
    assert "Ünï 日本 ⚓" in out.read_text(encoding="utf-8-sig")


def test_contacts_sidecar_is_ascii_json(tmp_path):
    """Written without an explicit encoding: only safe on Windows (cp1252) because json escapes non-ASCII."""
    line = _book_with_three(tmp_path)
    (tmp_path / "L 1.jsf.contacts.json").read_bytes().decode("ascii")


@pytest.mark.xfail(strict=True, reason="ContactSet.load turns any TypeError / KeyError (one contact without a field) into 'no contacts': "
                                       "the good ones are dropped too, and the next save writes the empty-plus-one list over the file")
def test_one_malformed_contact_does_not_hide_the_others(tmp_path):
    line = _book_with_three(tmp_path)
    sp = tmp_path / "L 1.jsf.contacts.json"
    data = json.loads(sp.read_text())
    del data["contacts"][2]["E"]
    sp.write_text(json.dumps(data))
    assert len(C.ContactBook().line(str(line)).contacts) == 2


@pytest.mark.xfail(strict=True, reason="a damaged contacts sidecar loads as 'no contacts' without a word; adding one contact then "
                                       "overwrites the damaged file (no backup) and C001 is issued again")
def test_damaged_sidecar_is_not_silently_overwritten(tmp_path):
    line = _book_with_three(tmp_path)
    sp = tmp_path / "L 1.jsf.contacts.json"
    text = sp.read_text()
    sp.write_text(text[: len(text) // 2])  # half-written / half-synced file
    book = C.ContactBook()
    assert book.line(str(line)).contacts == []
    book.new_contact(str(line), ping=1, time=1.7e9, ground_m=1.0, E=1.0, N=2.0, zone=47, north=True, lat=3.1, lon=101.6)
    book.save()
    kept = [f for f in os.listdir(tmp_path) if f != sp.name and f.startswith(sp.name)]
    assert kept and (tmp_path / kept[0]).read_text() == text[: len(text) // 2]


@pytest.mark.xfail(strict=True, reason="to_geojson writes NaN (not valid JSON) for a contact whose position is NaN; strict readers refuse the file")
def test_geojson_with_a_nan_position_is_valid_json(tmp_path):
    line = tmp_path / "L.jsf"
    line.write_bytes(b"x")
    book = C.ContactBook()
    nan = float("nan")
    book.new_contact(str(line), ping=1, time=1.7e9, ground_m=1.0, E=nan, N=nan, zone=47, north=True, lat=nan, lon=nan)
    out = tmp_path / "o.geojson"
    C.to_geojson(book.all(), str(out))

    def refuse(c):
        raise ValueError(c)

    json.loads(out.read_text(encoding="utf-8"), parse_constant=refuse)


def test_corrupt_trim_sidecar_is_an_error_not_a_silent_whole_line(tmp_path):
    line = tmp_path / "L.jsf"
    line.write_bytes(b"x")
    (tmp_path / "L.jsf.trim.json").write_text("{not json")
    with pytest.raises(trim.TrimError):
        trim.load_for(str(line))


def test_corrupt_project_json_is_a_value_error(tmp_path):
    (tmp_path / "project.json").write_text("{")
    with pytest.raises(ValueError):
        project.Project.open(str(tmp_path))
