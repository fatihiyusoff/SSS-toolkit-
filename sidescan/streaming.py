"""Reading a line without holding it in memory as 4-byte samples.

A JSF file stores a sample in 2 bytes; the pings the readers return hold them as float32, and the old path kept all of them
(both frequencies) in a list while the waterfalls were built: about twice the file size, on top of the waterfalls. Here the
file is read twice instead:

1. a **header pass** (:func:`open_source`): only the 240-byte header of every ping is read, which is quick even for a large
   file, and gives the streams, the frequencies, the positions and the range of every ping;
2. a **data pass** (:meth:`PingSource.read_stream`): only the pings of the chosen stream are read in full, and
   :func:`sidescan.processing.build_waterfalls_stream` resamples each one straight into its row of the waterfall.

The result is identical to ``build_waterfalls(list(read_pings(path)))`` (checked bit for bit in the tests); only the memory
is different.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Iterator, List

import numpy as np

from .model import Ping


@dataclass
class PingSource:
    """A file read as headers now and data on demand. ``heads`` are pings whose samples are a zero placeholder."""

    path: str
    heads: List[Ping]

    def read_stream(self, stream: str) -> Iterator[Ping]:
        """The full pings of one stream, in file order, honouring the line's trim file (as the header pass did)."""
        from . import detect_format
        from .trim import read_pings

        m = re.fullmatch(r"sub(\d+)", stream)
        if m and detect_format(self.path) == "jsf":
            yield from read_pings(self.path, subsystems=[int(m.group(1))])  # the other frequency is not even read from disk
            return
        for p in read_pings(self.path):
            if p.stream == stream:
                yield p


def open_source(path: str) -> PingSource:
    """Read the headers of a file (JSF: header only; XTF: parsed and the samples dropped as they go)."""
    from . import detect_format
    from .trim import read_pings

    if detect_format(path) == "jsf":
        heads = list(read_pings(path, headers_only=True))
    else:
        heads = [replace(p, samples=np.broadcast_to(np.float32(0.0), (p.n_samples,))) for p in read_pings(path)]
    return PingSource(path, heads)
