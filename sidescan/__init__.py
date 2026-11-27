"""Read and process side scan sonar data from EdgeTech JSF and Triton/Exail XTF files."""
from __future__ import annotations

from typing import Iterator, Union

from . import jsf, xtf
from .model import Ping
from .mosaic import FishTrack, Mosaic, build_mosaic, build_track, latlon_to_utm, write_geotiff
from .processing import (
    Waterfall,
    available_streams,
    build_waterfalls,
    combine,
    destripe,
    detect_bottom,
    equalize_ping_gain,
    estimate_altitude,
    gain_normalize,
    plot_waterfall,
    save_png,
    slant_to_ground,
    to_image,
    track_distance_m,
    tvg,
)

__version__ = "0.1.0"

__all__ = [
    "Ping",
    "FishTrack",
    "Mosaic",
    "build_mosaic",
    "build_track",
    "latlon_to_utm",
    "write_geotiff",
    "Waterfall",
    "detect_format",
    "read_pings",
    "jsf",
    "xtf",
    "available_streams",
    "build_waterfalls",
    "destripe",
    "combine",
    "detect_bottom",
    "equalize_ping_gain",
    "estimate_altitude",
    "gain_normalize",
    "plot_waterfall",
    "save_png",
    "slant_to_ground",
    "to_image",
    "track_distance_m",
    "tvg",
]


def detect_format(path) -> str:
    """Return ``"jsf"`` or ``"xtf"`` from the file's first bytes (the extension is ignored)."""
    from .store import MAGIC, inner_format

    with open(path, "rb") as f:
        head = f.read(len(MAGIC))
    if head == MAGIC:  # a project container: the format of the file inside
        return inner_format(path)
    head = head[:2]
    if head == b"\x01\x16":
        return "jsf"
    if head[:1] == b"\x7b":
        return "xtf"
    raise ValueError(f"{path}: not a recognised JSF or XTF file")


def read_pings(path, **kwargs) -> Iterator[Ping]:
    """Yield side scan pings from a JSF or XTF file. Keyword arguments go to the format reader."""
    fmt = detect_format(path)
    return (jsf if fmt == "jsf" else xtf).read_pings(path, **kwargs)
