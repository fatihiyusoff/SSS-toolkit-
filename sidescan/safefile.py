"""Small helpers so a damaged sidecar is never silently overwritten."""
from __future__ import annotations

import os
import shutil
import time
from typing import Optional


def keep_copy(path: str) -> Optional[str]:
    """Copy ``path`` to ``<path>.damaged-<date time>`` (a number is added if that name is taken) and return the copy's path.

    Used right before a sidecar that could not be read is replaced by a new one, so what was in it can still be recovered by hand.
    Returns None when there is nothing to copy or the copy fails (the caller goes on: the sidecar is a convenience, not the data)."""
    if not os.path.isfile(path):
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = f"{path}.damaged-{stamp}"
    n = 1
    while os.path.exists(dest):
        n += 1
        dest = f"{path}.damaged-{stamp}-{n}"
    try:
        shutil.copy2(path, dest)
    except OSError:
        return None
    return dest
