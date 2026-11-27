"""Display names of the side scan channels: ``LF`` / ``HF`` instead of the JSF subsystem numbers ``sub20`` / ``sub21``.

Inside the toolkit a stream keeps its file name (``sub20``), because saved contacts, the bottom cache and the output file
names refer to it. Only what the person reads is translated, and wherever a stream can be typed or picked, ``LF`` and ``HF``
(any case, optionally followed by the frequency, e.g. ``HF 410 kHz``) are accepted as well as the file's own name.
"""
from __future__ import annotations

from typing import Iterable, Optional

LABELS = {"sub20": "LF", "sub21": "HF"}  # Edgetech: subsystem 20 is the low-frequency, 21 the high-frequency side scan
_BY_LABEL = {v: k for k, v in LABELS.items()}


def display(stream: Optional[str]) -> str:
    """The name to show for a stream (``sub21`` -> ``HF``; names without a label, such as ``f410``, are kept)."""
    s = "" if stream is None else str(stream)
    return LABELS.get(s, s)


def resolve(text: Optional[str], available: Optional[Iterable[str]] = None) -> Optional[str]:
    """The stream a typed or picked name stands for: ``LF`` / ``HF`` become ``sub20`` / ``sub21`` (when the file has that
    stream, or whatever ``available`` is), a name the file has is returned as it is, and anything else comes back unchanged."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return s
    names = set(available) if available is not None else None
    if names is not None and s in names:
        return s
    word = s.split()[0]
    inner = _BY_LABEL.get(word.upper())
    if inner is not None and (names is None or inner in names):
        return inner
    return word if names is not None and word in names else s
