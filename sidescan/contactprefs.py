"""Contact preferences: how contact IDs are named, how contacts are drawn on the map, and which fields (in which order) the contact
outputs carry, with saved templates. No Tk here; the dialog is :mod:`sidescan.contactprefsgui`."""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Dict, Iterable, List, Optional, Sequence

from . import contacts as CT

NAME_MODES = ("default", "user", "prompt", "noaa")
NAME_MODE_LABELS = {"default": "Default (C001, C002, ...)", "user": "User specified (root name + number)", "prompt": "Prompt at capture time",
                    "noaa": "NOAA format (day-time + P / S)"}
LABEL_POSITIONS = ("right", "bottom", "left", "top")  # where the ID sits from the contact target (the order a click in the manager cycles)
SYMBOLS = ("Hollow Circle", "Solid Circle", "Box", "Circle Dot", "Box Dot", "Circle Cross", "Box Cross", "Cross Hair", "Large Circle")
DEFAULT_COLOR = "#ff0000"
DEFAULT_SYMBOL = "Cross Hair"

# output templates that always exist (the user's own are saved beside the other preferences)
BUILTIN_TEMPLATES: Dict[str, List[str]] = {
    "Default (all details)": list(CT.CSV_COLUMNS),
    "Short": ["name", "class", "lat", "lon", "length_m", "width_m", "height_m"],
    "Positions (X, Y)": ["name", "class", "easting", "northing", "utm_zone", "lat", "lon", "length_m", "width_m", "height_m", "source_file"],
}
DEFAULT_TEMPLATE = "Default (all details)"


def valid_colour(v: str, default: str = DEFAULT_COLOR) -> str:
    v = str(v or "")
    return v.lower() if re.fullmatch(r"#[0-9a-fA-F]{6}", v) else default


@dataclass
class ContactPrefs:
    # contact ID
    name_mode: str = "default"
    root: str = "CONTACT"
    leading_zeros: bool = True
    digits: int = 4
    start: int = 1
    increment: int = 1
    sub_class: bool = False  # the root name is replaced by Class 1 when the contact is classified
    # map display of new contacts
    symbol: str = DEFAULT_SYMBOL
    color: str = DEFAULT_COLOR
    labels_transparent: bool = True
    draw_labels: bool = True
    label_position: str = "right"  # right / left / top / bottom of the contact target
    # output
    decimals: int = 2  # places of the measurement values (length, width, height, ...) in the outputs: 1 or 2
    template: str = DEFAULT_TEMPLATE
    templates: Dict[str, List[str]] = field(default_factory=dict)  # the user's saved templates
    folder: str = field(default="", repr=False, compare=False)

    # -- validation / storage -------------------------------------------------------------------
    def validate(self) -> "ContactPrefs":
        if self.name_mode not in NAME_MODES:
            self.name_mode = "default"
        self.root = re.sub(r'[\\/:*?"<>|\s]+', "_", str(self.root).strip()) or "CONTACT"
        self.digits = int(min(max(int(self.digits), 1), 8))
        self.start, self.increment = int(self.start), max(int(self.increment), 1)
        if self.symbol not in SYMBOLS:
            self.symbol = DEFAULT_SYMBOL
        self.color = valid_colour(self.color)
        if self.label_position not in LABEL_POSITIONS:
            self.label_position = "right"
        self.decimals = CT.clean_decimals(self.decimals)
        self.templates = {str(k): list(CT.clean_columns(v)) for k, v in dict(self.templates).items() if str(k) and str(k) not in BUILTIN_TEMPLATES}
        if self.template not in BUILTIN_TEMPLATES and self.template not in self.templates:
            self.template = DEFAULT_TEMPLATE
        return self

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("folder", None)
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict], folder: str = "") -> "ContactPrefs":
        keys = {f.name for f in fields(cls)} - {"folder"}
        try:
            p = cls(**{k: v for k, v in (d or {}).items() if k in keys})
            p.folder = folder
            return p.validate()
        except (TypeError, ValueError):
            return cls(folder=folder)

    @staticmethod
    def _file(folder: str) -> str:
        return os.path.join(folder, "contactprefs.json")

    @classmethod
    def load(cls, folder: str) -> "ContactPrefs":
        try:
            with open(cls._file(folder), encoding="utf-8") as fh:
                return cls.from_dict(json.load(fh), folder)
        except (OSError, ValueError):
            return cls(folder=folder)

    def save(self) -> None:
        """Write the preferences (not being able to is not worth an error: they simply do not last)."""
        if not self.folder:
            return
        try:
            os.makedirs(self.folder, exist_ok=True)
            tmp = self._file(self.folder) + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self.to_dict(), fh, indent=1)
            os.replace(tmp, self._file(self.folder))
        except OSError:
            pass

    # -- templates ----------------------------------------------------------------------------------
    def template_names(self) -> List[str]:
        return list(BUILTIN_TEMPLATES) + sorted(self.templates)

    def template_columns(self, name: Optional[str] = None) -> List[str]:
        name = name or self.template
        cols = self.templates.get(name) or BUILTIN_TEMPLATES.get(name) or BUILTIN_TEMPLATES[DEFAULT_TEMPLATE]
        return list(CT.clean_columns(cols))

    def columns(self) -> List[str]:
        """The fields (keys of ``contacts.FIELDS``) of the current output template, in order."""
        return self.template_columns()

    def save_template(self, name: str, columns: Sequence[str]) -> None:
        name = str(name).strip()
        if not name:
            raise ValueError("give the template a name")
        if name in BUILTIN_TEMPLATES:
            raise ValueError(f"'{name}' is a built-in template; give yours another name")
        cols = [k for k in columns if k in CT.FIELDS]
        if not cols:
            raise ValueError("a template needs at least one field")
        self.templates[name] = list(dict.fromkeys(cols))
        self.template = name

    def delete_template(self, name: str) -> None:
        if name in BUILTIN_TEMPLATES:
            raise ValueError("built-in templates cannot be deleted")
        self.templates.pop(name, None)
        if self.template == name:
            self.template = DEFAULT_TEMPLATE


# ----------------------------------------------------------------------------------------
# naming
# ----------------------------------------------------------------------------------------
def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").upper() or "CONTACT"


def noaa_name(time_s: float, ground_m: float) -> str:
    """ddd-HHMMSSs: the day of the year, the UTC time and P (port) or S (starboard)."""
    t = _dt.datetime.fromtimestamp(float(time_s), _dt.timezone.utc)
    return f"{t:%j}-{t:%H%M%S}{'P' if ground_m < 0 else 'S'}"


def make_name(prefs: ContactPrefs, number: int, time_s: float, ground_m: float, cls: str = "", taken: Iterable[str] = ()) -> str:
    """The ID of a new contact (number = its number in the project) under the naming rules. A name already in use gets -2, -3, ..."""
    mode = prefs.name_mode
    if mode == "noaa":
        base = noaa_name(time_s, ground_m)
    elif mode == "user":
        root = _slug(cls) if (prefs.sub_class and cls) else prefs.root
        value = prefs.start + (max(int(number), 1) - 1) * prefs.increment
        base = f"{root}{value:0{prefs.digits}d}" if prefs.leading_zeros else f"{root}{value}"
    else:  # default, and the starting text of "prompt"
        base = f"C{int(number):03d}"
    used = set(taken)
    name, k = base, 2
    while name in used:
        name, k = f"{base}-{k}", k + 1
    return name
