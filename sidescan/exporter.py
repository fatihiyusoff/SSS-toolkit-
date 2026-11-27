"""Export a mosaic the way it looks on screen: colour palette and range, background, transparency, crop and bit depth.

The old export wrote a grey 8-bit picture scaled on its own 1-99 % range, so it never matched the map (which has a palette, a
manual or common colour range, a gamma and a background colour). :class:`ExportStyle` carries those choices and
:func:`write_mosaic` paints with them:

========  ==============================================================================================================
depth     file
========  ==============================================================================================================
``8``     8-bit. Grey, or palette-indexed (colour table inside the file) when the palette is not grey or the background is
          not black. Index 0 is the background; with *transparent* it is also the no-data value.
``16``    16-bit grey, 65 534 levels over the colour range; 0 = no data. A colour palette is not used (values, not colours).
``24``    24-bit RGB. No data is painted with the background colour (a picture without alpha cannot be transparent).
``32``    32-bit RGBA. No data has the background colour and, with *transparent*, alpha 0.
``float`` 32-bit float, linear amplitude (the data itself); NaN = no data. Palette, range and background do not apply.
========  ==============================================================================================================
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

import numpy as np

from . import mosaic as _mz
from .mosaic import Mosaic, TiledMosaic, crop_window, geo_extratags


def mz_workers() -> int:
    return _mz._workers
from .palettes import ColorScale, PaletteStore

DEPTHS = ("8", "16", "24", "32", "float")
DEPTH_LABELS = {
    "8": "8-bit (256 levels; grey or palette-indexed)",
    "16": "16-bit grey (65 534 levels)",
    "24": "24-bit RGB colour",
    "32": "32-bit RGBA colour (with transparency)",
    "float": "32-bit float (linear amplitude data)",
}
RGB = Tuple[int, int, int]


class ExportError(ValueError):
    """An export request that cannot be met (bad colour, crop outside the mosaic, transparency without alpha...)."""


def parse_colour(text) -> RGB:
    """``#rrggbb``, ``rrggbb`` or ``r,g,b`` (0-255) -> (r, g, b)."""
    if isinstance(text, (tuple, list)) and len(text) == 3:
        vals = [int(v) for v in text]
    else:
        t = str(text).strip()
        try:
            if "," in t:
                vals = [int(float(x)) for x in t.split(",")]
            else:
                t = t.lstrip("#")
                if len(t) != 6:
                    raise ValueError
                vals = [int(t[i:i + 2], 16) for i in (0, 2, 4)]
        except ValueError:
            raise ExportError(f"not a colour: {text!r} (write #rrggbb or r,g,b)") from None
    if len(vals) != 3 or any(not 0 <= v <= 255 for v in vals):
        raise ExportError(f"not a colour: {text!r} (three values 0-255)")
    return (vals[0], vals[1], vals[2])


def colour_hex(rgb: RGB) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in rgb)


@dataclass
class ExportStyle:
    scale: ColorScale = field(default_factory=ColorScale)  # palette, smooth, invert, gamma (the range comes from vrange / clip)
    vrange: Optional[Tuple[float, float]] = None  # dB shown black..white; None = the clip percentiles of the data
    clip: Tuple[float, float] = (1.0, 99.0)
    background: RGB = (0, 0, 0)
    transparent: bool = False
    depth: str = "8"
    crop: Optional[Tuple[float, float, float, float]] = None  # west, south, east, north (UTM m)
    lut: Optional[np.ndarray] = None  # 256 x 3; default: the palette of ``scale`` from the palette store

    def validate(self) -> "ExportStyle":
        if self.depth not in DEPTHS:
            raise ExportError("depth must be one of " + ", ".join(DEPTHS))
        if self.transparent and self.depth == "24":
            raise ExportError("a 24-bit picture has no alpha channel and cannot be transparent: use 32-bit (or 8-bit / 16-bit / float, "
                              "where 'no data' is marked)")
        if self.vrange is not None and not self.vrange[1] > self.vrange[0]:
            raise ExportError("the colour range maximum must be above the minimum")
        if self.crop is not None and not (self.crop[2] > self.crop[0] and self.crop[3] > self.crop[1]):
            raise ExportError("the crop area needs east > west and north > south")
        self.background = parse_colour(self.background)
        return self

    def colour_table(self) -> np.ndarray:
        if self.lut is not None:
            return np.asarray(self.lut, np.uint8)
        return PaletteStore().lut(self.scale)

    @property
    def is_grey(self) -> bool:
        t = self.colour_table().astype(int)
        return bool(np.all(t[:, 0] == t[:, 1]) and np.all(t[:, 1] == t[:, 2]))


def resolve_range(mos: Mosaic, style: ExportStyle) -> ExportStyle:
    """Fix the colour range of ``style`` from the whole mosaic (call before cropping, so a crop does not change the tone)."""
    if style.vrange is not None:
        return style
    return replace(style, vrange=mos.percentiles(style.clip))


def apply_crop(mos, style: ExportStyle) -> Mosaic:
    """The part of ``mos`` inside ``style.crop`` as a dense :class:`Mosaic`. A :class:`TiledMosaic` always comes back dense (only
    the crop area is built; without a crop that is the whole picture, so write a tiled one with :func:`write_mosaic_tiled`)."""
    if isinstance(mos, TiledMosaic):
        try:
            r0, r1, c0, c1 = crop_window(mos, *style.crop) if style.crop is not None else (0, mos.H, 0, mos.W)
        except ValueError as e:
            raise ExportError(str(e)) from None
        return Mosaic(mos.window(r0, r1, c0, c1), mos.pixel_m, mos.west + c0 * mos.pixel_m, mos.north_edge - r0 * mos.pixel_m,
                      mos.zone, mos.north)
    if style.crop is None:
        return mos
    try:
        return mos.crop(*style.crop)
    except ValueError as e:
        raise ExportError(str(e)) from None


@dataclass
class Rendered:
    array: np.ndarray
    photometric: str
    extra: dict
    nodata: Optional[str]
    colormap: Optional[np.ndarray] = None


def render(mos: Mosaic, style: ExportStyle) -> Rendered:
    """The picture of ``mos`` for ``style`` (the colour range must be fixed: ``style.vrange`` or the clip percentiles are used)."""
    style = style.validate()
    if style.depth == "float":
        return Rendered(mos.data.astype(np.float32), "minisblack", {}, "nan")
    unit, valid = mos.to_unit(clip=style.clip, vrange=style.vrange, gamma=style.scale.gamma, linear=style.scale.linear)
    if style.depth == "16":
        x = 1.0 - unit if style.scale.invert else unit
        arr = np.where(valid, 1.0 + np.nan_to_num(x) * 65534.0 + 0.5, 0).astype(np.uint16)
        return Rendered(arr, "minisblack", {}, "0")
    lev = np.where(valid, 1.0 + np.nan_to_num(unit) * 254.0 + 0.5, 0).astype(np.uint8)
    lut = style.colour_table()
    bg = np.asarray(style.background, np.uint8)
    if style.depth == "8":
        if style.is_grey and style.background == (0, 0, 0):
            arr = np.where(valid, np.clip(lut[lev, 0], 1, 255), 0).astype(np.uint8)  # plain grey, 0 = no data
            return Rendered(arr, "minisblack", {}, "0")
        table = lut.copy()
        table[0] = bg
        cmap = (table.T.astype(np.uint16) * 257)  # 3 x 256, 16-bit as TIFF wants it
        return Rendered(lev, "palette", {}, "0" if style.transparent else None, cmap)
    rgb = lut[lev]
    rgb[~valid] = bg
    if style.depth == "24":
        return Rendered(rgb, "rgb", {}, None)
    alpha = np.where(valid | (not style.transparent), 255, 0).astype(np.uint8)
    return Rendered(np.concatenate([rgb, alpha[..., None]], axis=2), "rgb", {"extrasamples": (2,)}, None)  # unassociated alpha


def write_mosaic(path: str, mos: Mosaic, style: ExportStyle) -> str:
    """Write ``mos`` as a GeoTIFF in ``style``. Crop and colour range are applied here when not done by the caller."""
    import tifffile

    if isinstance(mos, TiledMosaic):
        return write_mosaic_tiled(path, mos, style)
    style = style.validate()
    style = resolve_range(mos, style) if style.depth != "float" else style
    mos = apply_crop(mos, style)
    r = render(mos, style)
    extratags = geo_extratags(mos)
    if r.nodata is not None:
        extratags.append((42113, "s", 0, r.nodata, True))  # GDAL_NODATA
    kw = dict(photometric=r.photometric, compression="zlib", extratags=extratags, metadata=None, **r.extra)
    if r.colormap is not None:
        kw["colormap"] = r.colormap
    tifffile.imwrite(path, r.array, **kw)
    return path


OUT_TILE = 512  # tile edge of the GeoTIFFs written tile by tile (a multiple of 16, as TIFF wants)


def write_mosaic_tiled(path: str, mos: TiledMosaic, style: ExportStyle, *, tile: int = OUT_TILE, workers: Optional[int] = None) -> str:
    """:func:`write_mosaic` for a :class:`TiledMosaic`, without ever building the whole picture: the colour range is worked out over
    the tiles, then each tile of the file is rendered from its window of cells and compressed straight into the (tiled, BigTIFF
    when it may pass 4 GB) GeoTIFF. The pixels are those of the dense export; only the file layout (tiles instead of strips)
    differs. The memory is a few tiles whatever the size of the picture.

    ``workers``: threads that draw and compress tiles at the same time (default: ``--workers`` / :func:`sidescan.mosaic.set_workers`, 1
    unless set). The file is the same for any number."""
    import inspect

    import tifffile

    style = style.validate()
    if style.depth != "float":
        style = resolve_range(mos, style)  # of the whole mosaic, before any crop, as for the dense export
    try:
        r0, r1, c0, c1 = crop_window(mos, *style.crop) if style.crop is not None else (0, mos.H, 0, mos.W)
    except ValueError as e:
        raise ExportError(str(e)) from None
    h, w = r1 - r0, c1 - c0
    ox, oy = mos.west + c0 * mos.pixel_m, mos.north_edge - r0 * mos.pixel_m

    def render_window(a, b, c, d):  # rows a..b, columns c..d of the output, padded with 'no data' to a whole tile
        win = np.full((tile, tile), np.nan, np.float32)
        part = mos.window(r0 + a, r0 + min(b, h), c0 + c, c0 + min(d, w))
        win[: part.shape[0], : part.shape[1]] = part
        return render(Mosaic(win, mos.pixel_m, ox + c * mos.pixel_m, oy - a * mos.pixel_m, mos.zone, mos.north), style)

    blank = render(Mosaic(np.full((tile, tile), np.nan, np.float32), mos.pixel_m, ox, oy, mos.zone, mos.north), style)  # one empty tile
    shape = (h, w) + tuple(blank.array.shape[2:])
    present = {(ti, tj) for (ti, tj) in mos.tiles}
    src = mos.tile

    def has_data(a, c):  # does any stored tile touch this output tile?
        ra0, ra1, ca0, ca1 = r0 + a, r0 + min(a + tile, h), c0 + c, c0 + min(c + tile, w)
        return any((ti, tj) in present for ti in range(ra0 // src, -(-ra1 // src)) for tj in range(ca0 // src, -(-ca1 // src)))

    coords = [(a, c) for a in range(0, h, tile) for c in range(0, w, tile)]

    def one_tile(ac):
        a, c = ac
        return (render_window(a, a + tile, c, c + tile) if has_data(a, c) else blank).array

    nw = max(1, int(workers if workers is not None else mz_workers()))

    def tiles():
        # drawn by several threads, a few ahead of the tile being written, and handed over in the same order
        yield from _mz._ordered_map(one_tile, coords, nw, 3 * nw)

    extratags = geo_extratags(mos)
    if r.nodata is not None:
        extratags.append((42113, "s", 0, r.nodata, True))  # GDAL_NODATA
    kw = dict(photometric=r.photometric, compression="zlib", extratags=extratags, metadata=None, **r.extra)
    if r.colormap is not None:
        kw["colormap"] = r.colormap
    tifffile.imwrite(path, r.array, **kw)
    return path


OUT_TILE = 512  # tile edge of the GeoTIFFs written tile by tile (a multiple of 16, as TIFF wants)


def write_mosaic_tiled(path: str, mos: TiledMosaic, style: ExportStyle, *, tile: int = OUT_TILE, workers: Optional[int] = None) -> str:
    """:func:`write_mosaic` for a :class:`TiledMosaic`, without ever building the whole picture: the colour range is worked out over
    the tiles, then each tile of the file is rendered from its window of cells and compressed straight into the (tiled, BigTIFF
    when it may pass 4 GB) GeoTIFF. The pixels are those of the dense export; only the file layout (tiles instead of strips)
    differs. The memory is a few tiles whatever the size of the picture.

    ``workers``: threads that draw and compress tiles at the same time (default: ``--workers`` / :func:`sidescan.mosaic.set_workers`, 1
    unless set). The file is the same for any number."""
    import inspect

    import tifffile

    style = style.validate()
    if style.depth != "float":
        style = resolve_range(mos, style)  # of the whole mosaic, before any crop, as for the dense export
    try:
        r0, r1, c0, c1 = crop_window(mos, *style.crop) if style.crop is not None else (0, mos.H, 0, mos.W)
    except ValueError as e:
        raise ExportError(str(e)) from None
    h, w = r1 - r0, c1 - c0
    ox, oy = mos.west + c0 * mos.pixel_m, mos.north_edge - r0 * mos.pixel_m

    def render_window(a, b, c, d):  # rows a..b, columns c..d of the output, padded with 'no data' to a whole tile
        win = np.full((tile, tile), np.nan, np.float32)
        part = mos.window(r0 + a, r0 + min(b, h), c0 + c, c0 + min(d, w))
        win[: part.shape[0], : part.shape[1]] = part
        return render(Mosaic(win, mos.pixel_m, ox + c * mos.pixel_m, oy - a * mos.pixel_m, mos.zone, mos.north), style)

    blank = render(Mosaic(np.full((tile, tile), np.nan, np.float32), mos.pixel_m, ox, oy, mos.zone, mos.north), style)  # one empty tile
    shape = (h, w) + tuple(blank.array.shape[2:])
    present = {(ti, tj) for (ti, tj) in mos.tiles}
    src = mos.tile

    def has_data(a, c):  # does any stored tile touch this output tile?
        ra0, ra1, ca0, ca1 = r0 + a, r0 + min(a + tile, h), c0 + c, c0 + min(c + tile, w)
        return any((ti, tj) in present for ti in range(ra0 // src, -(-ra1 // src)) for tj in range(ca0 // src, -(-ca1 // src)))

    coords = [(a, c) for a in range(0, h, tile) for c in range(0, w, tile)]

    def one_tile(ac):
        a, c = ac
        return (render_window(a, a + tile, c, c + tile) if has_data(a, c) else blank).array

    nw = max(1, int(workers if workers is not None else mz_workers()))

    def tiles():
        if nw == 1:
            for ac in coords:
                yield one_tile(ac)
            return
        # the tiles are drawn by several threads, a few ahead of the one being written, and handed over in the same order
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=nw) as ex:
            pending = deque()
            it = iter(coords)
            for ac in it:
                pending.append(ex.submit(one_tile, ac))
                if len(pending) >= 3 * nw:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()

    extratags = geo_extratags(Mosaic(np.empty((1, 1), np.float32), mos.pixel_m, ox, oy, mos.zone, mos.north))
    if blank.nodata is not None:
        extratags.append((42113, "s", 0, blank.nodata, True))  # GDAL_NODATA
    kw = dict(photometric=blank.photometric, compression="zlib", extratags=extratags, metadata=None, tile=(tile, tile), **blank.extra)
    if blank.colormap is not None:
        kw["colormap"] = blank.colormap
    big = h * w * int(np.prod(shape[2:], dtype=np.int64) if len(shape) > 2 else 1) * blank.array.dtype.itemsize > 3_500_000_000
    if nw > 1 and "maxworkers" in inspect.signature(tifffile.TiffWriter.write).parameters:
        kw["maxworkers"] = nw  # the zlib of the tiles in several threads too (it lets go of Python's lock)
    with tifffile.TiffWriter(path, bigtiff=big) as tw:
        tw.write(tiles(), shape=shape, dtype=blank.array.dtype, **kw)
    return path


def write_png(path: str, mos: Mosaic, style: ExportStyle) -> str:
    """A PNG of the same picture (RGBA when the style is transparent, grey for 16-bit / float data)."""
    from PIL import Image

    style = style.validate()
    style = resolve_range(mos, style)
    mos = apply_crop(mos, style)
    if style.depth in ("16", "float"):
        style = replace(style, depth="8")
    colour = "32" if style.transparent else "24"
    r = render(mos, replace(style, depth=colour))
    Image.fromarray(r.array, mode="RGBA" if colour == "32" else "RGB").save(path)
    return path
