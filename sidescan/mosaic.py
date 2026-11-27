"""Geo-referenced side scan mosaic (one line) and GeoTIFF export.

Pipeline::

    port, stbd = build_waterfalls(pings)
    alt = estimate_altitude(port, stbd)
    port, stbd = (gain_normalize(slant_to_ground(w, alt)) for w in (port, stbd))
    track = build_track(port)                         # Kalman-filtered UTM track + heading
    mosaic = build_mosaic(port, stbd, track, pixel_m=0.1)
    write_geotiff("line01.tif", mosaic)                # 8-bit dB image, EPSG UTM

Geometry: each ping is a line through the sonar position perpendicular to the sonar heading
(starboard = heading + 90 deg). Positions are the fix recorded in the ping headers, filtered
(see :mod:`sidescan.nav`); they are used as the sonar position, so a layback has to be supplied if the recorded
position is the ship's. Consecutive pings are interpolated onto the pixel grid, so ping spacing
and turns do not leave gaps.
"""
from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import uniform_filter

from . import heading, kernels, nav, navedit
from .geo import latlon_to_utm, smooth_positions, utm_epsg, utm_to_latlon, utm_zone  # noqa: F401
from .processing import Waterfall


# --------------------------------------------------------------------------------------
# track
# --------------------------------------------------------------------------------------
@dataclass
class FishTrack:
    time: np.ndarray
    E: np.ndarray
    N: np.ndarray
    heading_deg: np.ndarray  # degrees clockwise from grid north
    zone: int
    north: bool
    heading_source: str
    sigma_m: Optional[np.ndarray] = None  # 1-sigma horizontal position uncertainty per row (Kalman only)
    speed_ms: Optional[np.ndarray] = None
    nav: Optional[object] = None  # the NavSolution behind a Kalman track
    method: str = "window"
    heading_raw_deg: Optional[np.ndarray] = None  # compass heading from the ping headers (before cleaning)
    heading_sol: Optional[object] = None  # HeadingSolution when the heading was fused with the course
    heading_offset_deg: float = 0.0  # offset added to the compass (user value, or "auto")
    n_edits: int = 0  # manual nav edits (sidescan.navedit) added to E, N

    @property
    def epsg(self) -> int:
        return utm_epsg(self.zone, self.north)


def build_track(
    wf: Waterfall,
    *,
    method: str = "kalman",
    window_s: float = 60.0,
    heading_source: str = "auto",
    layback_m: float = 0.0,
    zone: Optional[int] = None,
    offset_fwd_m: float = 0.0,
    offset_stbd_m: float = 0.0,
    latency_s: float = 0.0,
    nav_options: Optional[dict] = None,
    heading_mode: str = "filtered",
    heading_offset_deg=0.0,
    heading_options: Optional[dict] = None,
    external_heading: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    external_lag_s: float = 0.5,
    nav_edits: Optional[object] = None,
) -> FishTrack:
    """Smoothed UTM sonar track and heading, one value per waterfall row.

    ``method``: ``"kalman"`` (default) runs the robust Kalman/RTS filter of :mod:`sidescan.nav`,
    which models correlated USBL error, rejects jumps and gives a per-ping uncertainty;
    ``"window"`` is the simple median+mean window of ``window_s`` seconds (needs 90-120 s for
    noisy USBL, which rounds off turns). ``nav_options`` are extra keyword arguments for
    :func:`sidescan.nav.filter_fixes` (``usbl_sigma``, ``accel_sigma``, ``heading_constraint`` ...).

    ``offset_fwd_m`` / ``offset_stbd_m``: where the transponder sits relative to the sonar
    (forward / starboard, in the vehicle frame); ``latency_s``: delay of the fixes. Both are
    removed. ``heading_source``: ``"header"`` (sonar heading from the ping headers), ``"track"``
    (course from the smoothed positions) or ``"auto"`` (header if >= 90 % of pings have it). Pass
    ``layback_m`` > 0 if the recorded position belongs to the ship rather than the sonar; the
    position is shifted back along the heading by that distance.

    ``heading_mode`` (header heading only): ``"filtered"`` (default) cleans the compass with
    :func:`sidescan.heading.filter_heading` (robust to spikes, distrusts it when the fish pitches
    hard, bridges bad stretches with the track course); ``"raw"`` uses the header values as they are.
    ``heading_offset_deg`` is added to the compass heading (e.g. +11.6 for a magnetic compass at
    120 W when the positions are true); ``"auto"`` chooses the offset that makes the mean heading
    equal the mean track course, which is only right when the fish has no crab. ``heading_options``
    are extra keyword arguments for :func:`sidescan.heading.filter_heading`.

    ``heading_source="nmea"`` uses ``external_heading = (times, degrees)`` as the heading, held from
    one sample to the next (no interpolation, since a noisy course can jump through north) with the
    ping time advanced by ``external_lag_s`` (0.5 s reproduces the pairing SonarWiz uses). It is used
    as recorded: no cleaning, though ``heading_offset_deg`` still applies. See
    :func:`sidescan.jsf.read_nmea_course`.

    ``nav_edits`` (a :class:`sidescan.navedit.NavEditSet`): hand edits added to the final positions.
    """
    if method not in ("kalman", "window"):
        raise ValueError("method must be 'kalman' or 'window'")
    t = np.asarray(wf.time, dtype=float)
    ok = np.isfinite(wf.lat) & np.isfinite(wf.lon)
    if ok.sum() < 2:
        raise ValueError("no geographic (lat/lon) positions in the pings; projected x/y files are not supported yet")
    if not np.isfinite(t).all():
        raise ValueError("some pings have no time; cannot build a track")
    t = t + 1e-6 * np.arange(t.size)  # strictly increasing
    E0, N0, zone, north = latlon_to_utm(wf.lat[ok], wf.lon[ok], zone)

    hd = np.asarray(wf.heading, dtype=float)
    src = heading_source
    if src == "auto":
        src = "header" if np.isfinite(hd).mean() >= 0.9 else "track"
    if src not in ("header", "track", "nmea"):
        raise ValueError("heading_source must be 'auto', 'header', 'track' or 'nmea'")
    header_heading = None
    if src == "nmea":
        if external_heading is None or len(external_heading[0]) < 1:
            raise ValueError("heading_source='nmea' needs NMEA course values (this file has none, or is not a JSF file)")
        et = np.asarray(external_heading[0], float)
        eh = np.asarray(external_heading[1], float)
        i = np.clip(np.searchsorted(et, t + external_lag_s, side="right") - 1, 0, et.size - 1)
        header_heading = eh[i] % 360.0
    elif np.isfinite(hd).sum() >= 2:
        good = np.isfinite(hd)
        un = np.unwrap(np.radians(hd[good]))
        header_heading = np.degrees(np.interp(t, t[good], un)) % 360.0
    if src in ("header", "nmea") and header_heading is None:
        raise ValueError("no sonar heading in the pings; use heading_source='track'")
    raw_compass = header_heading  # kept for the checks and plots even when it is not used
    if src == "track":
        header_heading = None  # the heading is then the course of the filtered track; the compass takes no part

    if heading_mode not in ("filtered", "raw"):
        raise ValueError("heading_mode must be 'filtered' or 'raw'")
    auto_offset = isinstance(heading_offset_deg, str)
    if auto_offset and heading_offset_deg != "auto":
        raise ValueError("heading_offset_deg must be a number or 'auto'")
    user_off = 0.0 if auto_offset else float(heading_offset_deg)
    fuse = src == "header" and heading_mode == "filtered" and header_heading is not None
    pitch = None if getattr(wf, "pitch", None) is None else np.asarray(wf.pitch, float)

    def solve_nav(hd_for_lever, constraint_hd, constrain):
        opts = dict(nav_options or {})
        if not constrain:
            opts["heading_constraint"] = False
        return nav.filter_fixes(
            t[ok], E0, N0, heading_deg=None if hd_for_lever is None else hd_for_lever[ok],
            constraint_heading_deg=None if constraint_hd is None else constraint_hd[ok],
            zone=zone, north=north, offset_fwd_m=offset_fwd_m, offset_stbd_m=offset_stbd_m,
            latency_s=latency_s, **opts,
        )

    sigma = speed = nav_sol = None
    hsol = None
    heading_used = header_heading
    applied_off = user_off
    if method == "kalman":
        if fuse:
            # pass 1: course and speed from the positions alone, then fuse them with the compass
            sol0 = solve_nav(header_heading, None, False)
            hsol = heading.filter_heading(t, header_heading, course_deg=sol0.course_deg(t), course_t=t, speed=sol0.speed(t),
                                          pitch_deg=pitch, offset_deg=user_off, **(heading_options or {}))
            if auto_offset:
                applied_off = float(-hsol.offset_deg)
                hsol = heading.filter_heading(t, header_heading, course_deg=sol0.course_deg(t), course_t=t, speed=sol0.speed(t),
                                              pitch_deg=pitch, offset_deg=applied_off, **(heading_options or {}))
            heading_used = hsol.at(t)
            # pass 2: swath/lever-arm heading = fused heading; the motion constraint uses heading - crab
            kap = float(np.median(hsol.kappa_at(t)))
            nav_sol = solve_nav(heading_used, (heading_used - kap) % 360.0, True)
        elif src == "track":
            # no compass anywhere: the motion constraint would need a heading, and the heading comes from the track
            if offset_fwd_m or offset_stbd_m:
                o = dict(nav_options or {})
                o["heading_constraint"] = False
                s0 = nav.filter_fixes(t[ok], E0, N0, zone=zone, north=north, latency_s=latency_s, **o)
                heading_used = s0.course_deg(t)  # lever arm needs a heading: the course of a first pass
            nav_sol = solve_nav(heading_used, None, False)
        else:
            if header_heading is not None and auto_offset:
                sol0 = solve_nav(header_heading, None, False)
                applied_off = float(-heading.estimate_offset(header_heading, sol0.course_deg(t), sol0.speed(t))[0])
            if header_heading is not None:
                heading_used = (header_heading + applied_off) % 360.0
            nav_sol = solve_nav(heading_used, None, src != "nmea")  # a raw NMEA course is too noisy to constrain motion
        Es, Ns, sE, sN = nav_sol.at(t)
        sigma = np.sqrt(0.5 * (sE**2 + sN**2))
        speed = nav_sol.speed(t)
        course = nav_sol.course_deg(t)
    else:
        E = np.interp(t, t[ok], E0)
        N = np.interp(t, t[ok], N0)
        if header_heading is not None:
            if fuse or auto_offset:
                Ew, Nw = smooth_positions(t, E, N, window_s)
                cw = (np.degrees(np.arctan2(np.gradient(Ew, t), np.gradient(Nw, t))) + 360.0) % 360.0
                spw = np.hypot(np.gradient(Ew, t), np.gradient(Nw, t))
                if auto_offset:
                    applied_off = float(-heading.estimate_offset(header_heading, cw, spw)[0])
                if fuse:
                    hsol = heading.filter_heading(t, header_heading, course_deg=cw, course_t=t, speed=spw, pitch_deg=pitch,
                                                  offset_deg=applied_off, **(heading_options or {}))
                    heading_used = hsol.at(t)
            if heading_used is header_heading and applied_off:
                heading_used = (header_heading + applied_off) % 360.0
        if offset_fwd_m or offset_stbd_m:
            if src == "track":
                Ew, Nw = smooth_positions(t, E, N, window_s)
                heading_used = (np.degrees(np.arctan2(np.gradient(Ew, t), np.gradient(Nw, t))) + 360.0) % 360.0
            elif header_heading is None:
                raise ValueError("a transponder offset needs the sonar heading")
            E, N = nav.lever_arm_correction(E, N, heading_used, offset_fwd_m, offset_stbd_m)
        Es, Ns = smooth_positions(t, E, N, window_s)
        if latency_s:
            Es, Ns = np.interp(t + latency_s, t, Es), np.interp(t + latency_s, t, Ns)
        course = (np.degrees(np.arctan2(np.gradient(Es, t), np.gradient(Ns, t))) + 360.0) % 360.0
    hdg = heading_used if src in ("header", "nmea") else course
    if layback_m:
        h = np.radians(hdg)
        Es = Es - layback_m * np.sin(h)
        Ns = Ns - layback_m * np.cos(h)
    track = FishTrack(time=wf.time, E=Es, N=Ns, heading_deg=hdg, zone=zone, north=north, heading_source=src,
                     sigma_m=sigma, speed_ms=speed, nav=nav_sol, method=method,
                     heading_raw_deg=raw_compass, heading_sol=hsol, heading_offset_deg=applied_off if src in ("header", "nmea") else 0.0)
    if nav_edits is not None and not nav_edits.is_empty:
        track = navedit.apply_to_track(track, nav_edits)
        track.n_edits = sum(1 for e in nav_edits.edits if e.vertices)
    return track


# --------------------------------------------------------------------------------------
# fish pitch
# --------------------------------------------------------------------------------------
PITCH_MODES = ("auto", "on", "off")


def pitch_shift_m(pitch_deg, altitude_m, max_pitch_deg: float = 45.0) -> np.ndarray:
    """Along-track shift (m, forward positive) of the whole ping footprint on the seabed when the fish is pitched.

    The fan beam is perpendicular to the body of the fish, so with a pitch of p degrees the line it ensonifies is not
    directly abeam of the fish but ``altitude * tan(p)`` ahead of (bow up, positive) or behind it. Where the pitch
    swings, successive pings land out of order and a mosaic looks folded."""
    p = np.clip(np.nan_to_num(np.asarray(pitch_deg, float), nan=0.0), -max_pitch_deg, max_pitch_deg)
    a = np.asarray(altitude_m, float)
    a = np.where(np.isfinite(a), a, np.nanmedian(a) if np.isfinite(a).any() else 0.0)
    return a * np.tan(np.radians(p))


def apply_pitch(track: "FishTrack", pitch_deg, altitude_m) -> "FishTrack":
    """The track with every ping moved along the heading by :func:`pitch_shift_m` (see there)."""
    sh = pitch_shift_m(pitch_deg, altitude_m)
    h = np.radians(track.heading_deg)
    from dataclasses import replace as _replace

    return _replace(track, E=track.E + sh * np.sin(h), N=track.N + sh * np.cos(h))


def pitch_check(port: Waterfall, stbd: Waterfall, along_m, altitude_m, pitch_deg, *, lag: int = 4,
                r0: float = 15.0, r1: float = 120.0) -> dict:
    """Does the pitch shift explain the data? Pings a few steps apart see the same texture if their footprints are close.

    Returns the rank correlation between the texture match of ping pairs and their separation along the track, without
    the pitch shift (``none``), with it (``plus``) and with the opposite sign (``minus``); more negative is better.
    The shift is right when ``plus`` is clearly below ``none`` and ``minus`` is above it."""
    from scipy.ndimage import uniform_filter1d
    from scipy.stats import spearmanr

    def prof(wf):
        g = wf.range_m
        m = (g >= r0) & (g < r1)
        if m.sum() < 80:
            return None
        d = wf.data[:, m]
        k = 10
        nb = d.shape[1] // k
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            d = np.nanmean(d[:, : nb * k].reshape(d.shape[0], nb, k), axis=2)
        d = np.where(np.isfinite(d), d, np.nanmean(d) if np.isfinite(d).any() else 1.0)
        d = np.log(np.maximum(d, 1e-6))
        return d - uniform_filter1d(d, 21, axis=1, mode="nearest")

    profs = [x for x in (prof(port), prof(stbd)) if x is not None]
    al = np.asarray(along_m, float)
    n = al.size
    if not profs or n < lag + 50:
        return {"none": np.nan, "plus": np.nan, "minus": np.nan, "n": 0}
    i = np.arange(0, n - lag)
    cs = []
    for X in profs:
        a, b = X[i], X[i + lag]
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        cs.append((a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-9))
    c = np.mean(cs, axis=0)
    sh = pitch_shift_m(pitch_deg, altitude_m)
    dal, dsh = al[i + lag] - al[i], sh[i + lag] - sh[i]
    big = np.abs(dsh) > 0.4
    if big.sum() < 100:
        return {"none": np.nan, "plus": np.nan, "minus": np.nan, "n": int(big.sum())}
    out = {"n": int(big.sum())}
    for key, sgn in (("none", 0.0), ("plus", 1.0), ("minus", -1.0)):
        out[key] = float(spearmanr(c[big], np.abs(dal + sgn * dsh)[big])[0])
    return out


def pitch_decision(mode: str, check: dict, pitch_deg) -> Tuple[bool, str]:
    """Whether to apply the pitch shift, and a line for the log. ``mode`` is "on", "off" or "auto" (apply when the check
    shows a clear benefit, so a file with another pitch sign convention is left alone)."""
    sd = float(np.nanstd(np.asarray(pitch_deg, float))) if np.isfinite(np.asarray(pitch_deg, float)).any() else 0.0
    if mode == "off":
        return False, "pitch correction off"
    if mode == "on":
        return True, f"pitch correction on (pitch std {sd:.1f} deg)"
    if not np.isfinite(check.get("plus", np.nan)):
        return False, f"pitch correction not needed (pitch std {sd:.1f} deg, too little change to test)"
    ok = check["plus"] < check["none"] - 0.03 and check["minus"] > check["plus"]
    msg = (f"pitch correction {'applied' if ok else 'not applied'}: pitch std {sd:.1f} deg; texture-vs-separation correlation "
           f"{check['none']:+.2f} without, {check['plus']:+.2f} with the shift, {check['minus']:+.2f} with the opposite sign")
    return ok, msg


# --------------------------------------------------------------------------------------
# mosaic
# --------------------------------------------------------------------------------------
@dataclass
class Mosaic:
    data: np.ndarray  # (H, W) float32 linear amplitude, NaN = no data; row 0 is the northern edge
    pixel_m: float
    west: float  # easting of the left edge
    north_edge: float  # northing of the top edge
    zone: int
    north: bool

    @property
    def epsg(self) -> int:
        return utm_epsg(self.zone, self.north)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.data.shape

    def to_levels(self, clip: Tuple[float, float] = (0.05, 99.95)):
        """16-bit levels over a dB range (0 = no data), so the colour range can be changed later without re-rendering.
        Returns ``(levels, db_lo, db_hi, p1, p99)``."""
        from .palettes import levels_from_db

        with np.errstate(invalid="ignore", divide="ignore"):
            v = 20.0 * np.log10(self.data)
        return levels_from_db(v, np.isfinite(v), clip)

    def to_unit(self, *, db: bool = True, clip: Tuple[float, float] = (1.0, 99.0),
                vrange: Optional[Tuple[float, float]] = None, gamma: float = 1.0, linear: bool = False):
        """The data scaled to 0..1 over the colour range (NaN = no data): ``vrange`` = (min, max) in dB when given, else the
        ``clip`` percentiles of the data; ``gamma`` > 1 brightens, < 1 darkens. Returns ``(unit, valid)``."""
        d = self.data
        with np.errstate(invalid="ignore", divide="ignore"):
            v = 20.0 * np.log10(d) if db else d
        valid = np.isfinite(v)
        if not valid.any():
            return np.zeros(d.shape, np.float32), valid
        if vrange is not None:
            lo, hi = float(vrange[0]), float(vrange[1])
        else:
            lo, hi = self.percentiles(clip, db=db)
        if hi <= lo:
            hi = lo + 1e-9
        if linear:  # grey steps in amplitude: the range is still given in dB
            a_, b_ = 10.0 ** (lo / 20.0), 10.0 ** (hi / 20.0)
            img = np.clip((np.where(valid, 10.0 ** (v / 20.0), 0.0) - a_) / max(b_ - a_, 1e-12), 0.0, 1.0)
        else:
            img = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
        if abs(gamma - 1.0) > 1e-9:
            img = img ** (1.0 / gamma)
        return img, valid

    def percentiles(self, clip: Tuple[float, float] = (1.0, 99.0), *, db: bool = True) -> Tuple[float, float]:
        """The ``clip`` percentiles of the valid data (dB by default): the colour range the 'auto' scale uses."""
        with np.errstate(invalid="ignore", divide="ignore"):
            v = 20.0 * np.log10(self.data) if db else self.data
        vals = v[np.isfinite(v)]
        if vals.size == 0:
            return 0.0, 1.0
        if vals.size > 3_000_000:
            vals = vals[:: vals.size // 3_000_000]
        lo, hi = np.percentile(vals, clip)
        return float(lo), float(hi)

    def to_image(self, *, db: bool = True, clip: Tuple[float, float] = (1.0, 99.0), invert: bool = False,
                 vrange: Optional[Tuple[float, float]] = None, gamma: float = 1.0, linear: bool = False) -> np.ndarray:
        """8-bit image with 0 reserved for no data (valid data maps to 1..255).

        The grey range is the ``clip`` percentiles of the data, or ``vrange`` = (min, max) in dB when given;
        ``gamma`` > 1 brightens, < 1 darkens."""
        img, valid = self.to_unit(db=db, clip=clip, vrange=vrange, gamma=gamma, linear=linear)
        if not valid.any():
            return np.zeros(self.data.shape, np.uint8)
        if invert:
            img = 1.0 - img
        img[~valid] = 0.0
        out = (1.0 + img * 254.0 + 0.5).astype(np.uint8)
        out[~valid] = 0
        return out

    def crop(self, west: float, south: float, east: float, north: float) -> "Mosaic":
        """The part of the mosaic inside the UTM box (whole pixels, so the grid stays aligned). Raises ValueError if the box
        misses the mosaic."""
        r0, r1, c0, c1 = crop_window(self, west, south, east, north)
        return Mosaic(self.data[r0:r1, c0:c1].copy(), self.pixel_m, self.west + c0 * self.pixel_m,
                      self.north_edge - r0 * self.pixel_m, self.zone, self.north)


def crop_window(mos, west: float, south: float, east: float, north: float) -> Tuple[int, int, int, int]:
    """``(row0, row1, col0, col1)`` of the whole pixels of ``mos`` (a :class:`Mosaic` or :class:`TiledMosaic`) inside the UTM
    box. Raises ValueError if the box misses the mosaic."""
    h, w = mos.shape
    c0 = int(np.floor((min(west, east) - mos.west) / mos.pixel_m))
    c1 = int(np.ceil((max(west, east) - mos.west) / mos.pixel_m))
    r0 = int(np.floor((mos.north_edge - max(south, north)) / mos.pixel_m))
    r1 = int(np.ceil((mos.north_edge - min(south, north)) / mos.pixel_m))
    c0, c1, r0, r1 = max(c0, 0), min(c1, w), max(r0, 0), min(r1, h)
    if c1 <= c0 or r1 <= r0:
        raise ValueError("the crop area does not overlap the mosaic")
    return r0, r1, c0, c1


def _decimate(wf: Waterfall, target_step: float, max_range: Optional[float]):
    d, g = wf.data, wf.range_m
    if max_range is not None:
        keep = g <= max_range
        d, g = d[:, keep], g[keep]
    f = max(1, int(round(target_step / wf.range_step)))
    if f > 1:
        nb = (d.shape[1] // f) * f
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            d = np.nanmean(d[:, :nb].reshape(d.shape[0], nb // f, f), axis=2)
        g = g[:nb].reshape(-1, f).mean(axis=1)
    return d.astype(np.float32), g.astype(np.float64)


def _fill_holes(img: np.ndarray, iterations: int) -> np.ndarray:
    """Fill narrow gaps (<= 2 px per iteration) without growing the outer edge."""
    for _ in range(iterations):
        valid = np.isfinite(img)
        if valid.all():
            break
        num = uniform_filter(np.where(valid, img, 0.0).astype(np.float32), size=5, mode="constant")
        den = uniform_filter(valid.astype(np.float32), size=5, mode="constant")
        fill = (~valid) & (den > 0.5)
        if not fill.any():
            break
        img = np.where(fill, num / np.maximum(den, 1e-6), img).astype(np.float32)
    return img


def _prepare_sides(port: Waterfall, stbd: Waterfall, track: FishTrack, pixel_m: float, max_range_m: Optional[float], oversample: float):
    """The two waterfalls averaged to the working step ``pixel_m / oversample`` as ``[(data, ground range, sign)]`` (port is -1)."""
    n = track.E.size
    sides = []
    for wf, sgn in ((port, -1.0), (stbd, 1.0)):
        if wf.range_type != "ground":
            raise ValueError("mosaic needs ground-range waterfalls (apply slant_to_ground first)")
        if wf.n_pings != n:
            raise ValueError("waterfall and track have different numbers of pings")
        d, g = _decimate(wf, pixel_m / oversample, max_range_m)
        sides.append((d, g, sgn))
    if n < 2:
        raise ValueError("need at least two pings")
    return sides


def _ping_ends(track: FishTrack, sides):
    """UTM positions of the track and of the outer end of every ping on both sides (the footprint of each ping)."""
    E, N, hd = track.E, track.N, track.heading_deg
    xs, ys = [E], [N]
    for d, g, sgn in sides:
        fin = np.isfinite(d)
        last = d.shape[1] - 1 - np.argmax(fin[:, ::-1], axis=1)
        gmax = np.where(fin.any(axis=1), g[last], 0.0)
        b = np.radians(hd + 90.0 * sgn)
        xs.append(E + gmax * np.sin(b))
        ys.append(N + gmax * np.cos(b))
    return xs, ys


def _grid(xs, ys, pixel_m: float, snap: bool):
    """The grid (west, north edge, rows, columns) that holds every point of ``xs``, ``ys``."""
    xs, ys = np.concatenate(xs), np.concatenate(ys)
    margin = 2 * pixel_m
    west, east = xs.min() - margin, xs.max() + margin
    south, north_edge = ys.min() - margin, ys.max() + margin
    if snap:
        west, south = math.floor(west / pixel_m) * pixel_m, math.floor(south / pixel_m) * pixel_m
        east, north_edge = math.ceil(east / pixel_m) * pixel_m, math.ceil(north_edge / pixel_m) * pixel_m
    W = int(math.ceil((east - west) / pixel_m))
    H = int(math.ceil((north_edge - south) / pixel_m))
    return west, north_edge, H, W


def _bins_in_window(g, Ev, Nv, sb, cb, xl, xr, yb, yt, slack):
    """The range bins ``[j0, j1)`` of the ground-range grid ``g`` (increasing) that any of the rays ``(Ev, Nv) + g * (sb, cb)``
    can have in the box ``[xl, xr] x [yb, yt]`` (widened by ``slack`` metres); ``j1 <= j0`` when no ray reaches it."""
    lo, hi = np.zeros(Ev.shape), np.full(Ev.shape, np.inf)
    for p0, d, a, b in ((Ev, sb, xl - slack, xr + slack), (Nv, cb, yb - slack, yt + slack)):
        small = np.abs(d) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            t0, t1 = (a - p0) / d, (b - p0) / d
        t_lo, t_hi = np.minimum(t0, t1), np.maximum(t0, t1)
        inside = (p0 >= a) & (p0 <= b)  # a ray parallel to the axis is in the slab everywhere or nowhere
        t_lo = np.where(small, np.where(inside, -np.inf, np.inf), t_lo)
        t_hi = np.where(small, np.where(inside, np.inf, -np.inf), t_hi)
        lo, hi = np.maximum(lo, t_lo), np.minimum(hi, t_hi)
    ok = lo <= hi
    if not ok.any():
        return 0, 0
    g_in, g_out = lo[ok].min(), hi[ok].max()
    return int(np.searchsorted(g, g_in - slack, "left")), int(np.searchsorted(g, g_out + slack, "right"))


def _accumulate(sides, track: FishTrack, pixel_m: float, oversample: float, west: float, north_edge: float, H: int, W: int,
                intervals: Optional[np.ndarray] = None, chunk_pings: int = 32, prune: bool = False):
    """Sums and counts of the samples that fall in each cell of the grid ``(west, north_edge, H, W)``.

    ``intervals``: the indices ``i`` of the ping pairs (i, i + 1) to use (default all); a pair is interpolated so that the
    along-track spacing of the samples is at most ``pixel_m / oversample``.

    ``prune``: for a grid that is only a small part of the swath (a tile), work out per batch of pings the range bins whose ray
    crosses the grid and compute only those. The samples that land in the grid, and their order, are the same, so the result is
    the same; it saves the evaluation of the samples that fall outside."""
    n = track.E.size
    E, N = track.E, track.N
    hd = track.heading_deg
    acc = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.uint16)
    dh_all = ((np.diff(hd) + 180.0) % 360.0) - 180.0
    dP_all = np.hypot(np.diff(E), np.diff(N))
    g_far = max(g[-1] for _, g, _ in sides)
    step_target = pixel_m / oversample
    idx_all = np.arange(n - 1) if intervals is None else np.sort(np.asarray(intervals, np.int64))
    # the number of sub-steps of a ping pair depends on that pair alone (rounded up to a step of 1.25x), so the picture does not
    # depend on which other pairs are processed with it (needed for the tiled build to equal the dense one)
    spacing_all = dP_all[idx_all] + g_far * np.radians(np.abs(dh_all[idx_all]))
    need = np.maximum(spacing_all / step_target, 1.0)
    Kall = np.clip(np.ceil(1.25 ** np.ceil(np.log(need) / math.log(1.25) - 1e-9)), 1, 400).astype(np.int64)

    batches = []
    for Kv in np.unique(Kall):
        sub = idx_all[Kall == Kv]
        for k0 in range(0, sub.size, chunk_pings):
            batches.append((int(Kv), sub[k0 : k0 + chunk_pings]))

    for K, ii in batches:
        u = np.arange(K) / K
        Ev = E[ii, None] + (E[ii + 1] - E[ii])[:, None] * u
        Nv = N[ii, None] + (N[ii + 1] - N[ii])[:, None] * u
        Hv = hd[ii, None] + dh_all[ii, None] * u
        for d, g, sgn in sides:
            bear = np.radians(Hv + 90.0 * sgn)
            sb, cb = np.sin(bear), np.cos(bear)
            j0, j1 = 0, g.size
            if prune:
                j0, j1 = _bins_in_window(g, Ev, Nv, sb, cb, west, west + W * pixel_m, north_edge - H * pixel_m, north_edge, 2.0 * pixel_m)
                if j1 <= j0:
                    continue
            gs = g[j0:j1]
            A, B = d[ii, j0:j1], d[ii + 1, j0:j1]
            if kernels.engine() != "numpy" and kernels.scatter_batch(
                    Ev, Nv, sb, cb, gs, A, B, u.astype(np.float32), west, north_edge, pixel_m, H, W, acc, cnt):
                continue
            V = A[:, None, :] + (B - A)[:, None, :] * u[None, :, None].astype(np.float32)
            # the same arithmetic as before, in place (no extra float64 arrays); the values are identical
            X = np.multiply(gs[None, None, :], sb[..., None])
            X += Ev[..., None]
            X -= west
            X /= pixel_m
            np.floor(X, out=X)
            col = X.astype(np.int64)
            Y = np.multiply(gs[None, None, :], cb[..., None])
            Y += Nv[..., None]
            np.subtract(north_edge, Y, out=Y)
            Y /= pixel_m
            np.floor(Y, out=Y)
            row = Y.astype(np.int64)
            ok = np.isfinite(V)
            ok &= col >= 0
            ok &= col < W
            ok &= row >= 0
            ok &= row < H
            if not ok.any():
                continue
            col, row, val = col[ok], row[ok], V[ok]
            r_lo, r_hi, c_lo, c_hi = row.min(), row.max(), col.min(), col.max()
            wl = c_hi - c_lo + 1
            idx = (row - r_lo) * wl + (col - c_lo)
            size = (r_hi - r_lo + 1) * wl
            s = np.bincount(idx, weights=val, minlength=size).reshape(-1, wl)
            c = np.bincount(idx, minlength=size).reshape(-1, wl)
            acc[r_lo : r_hi + 1, c_lo : c_hi + 1] += s.astype(np.float32)
            cnt[r_lo : r_hi + 1, c_lo : c_hi + 1] += c.astype(np.uint16)
    return acc, cnt


def build_mosaic(
    port: Waterfall,
    stbd: Waterfall,
    track: FishTrack,
    *,
    pixel_m: float = 0.1,
    max_range_m: Optional[float] = None,
    oversample: float = 1.5,
    fill_iterations: int = 2,
    chunk_pings: int = 32,
    max_pixels: float = 3e8,
    snap: bool = True,
) -> Mosaic:
    """Project ground-range waterfalls onto a north-up UTM grid.

    Consecutive pings are interpolated (position, heading and amplitude) so that the
    along-track spacing of samples is at most ``pixel_m / oversample`` even when pings are far
    apart or the line turns; samples falling in one pixel are averaged (linear amplitude).

    With ``snap`` the grid corner is a multiple of ``pixel_m`` (UTM 0,0 based), so mosaics of different lines with the
    same pixel size lie on one common grid and can be merged without resampling (see :mod:`sidescan.merge`).
    """
    sides = _prepare_sides(port, stbd, track, pixel_m, max_range_m, oversample)
    xs, ys = _ping_ends(track, sides)
    west, north_edge, H, W = _grid(xs, ys, pixel_m, snap)
    if H * W > max_pixels:
        raise ValueError(f"mosaic would be {W} x {H} pixels; use a larger pixel size or --max-range")
    acc, cnt = _accumulate(sides, track, pixel_m, oversample, west, north_edge, H, W, None, chunk_pings)
    with np.errstate(invalid="ignore", divide="ignore"):
        data = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).astype(np.float32)
    data = _fill_holes(data, fill_iterations)
    return Mosaic(data=data, pixel_m=pixel_m, west=west, north_edge=north_edge, zone=track.zone, north=track.north)


# --------------------------------------------------------------------------------------
# tiled mosaic: only the tiles that hold data are kept (a long diagonal line has a huge, mostly empty bounding box)
# --------------------------------------------------------------------------------------
TILE = 512
_workers = 1


def _ordered_map(fn, items, workers: int, ahead: int):
    """``[fn(x) for x in items]`` as a generator in the order of ``items``, with up to ``workers`` threads and at most ``ahead``
    results worked out beyond the one being read (so the memory stays bounded). One worker: a plain loop."""
    if workers <= 1:
        for x in items:
            yield fn(x)
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=workers) as ex:
        pending = deque()
        for x in items:
            pending.append(ex.submit(fn, x))
            if len(pending) > ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def set_workers(n) -> int:
    """How many tiles :func:`build_mosaic_tiled` builds at the same time: a number, or ``"auto"`` for the CPU cores (at most 16)."""
    global _workers
    if isinstance(n, str) and n.strip().lower() == "auto":
        n = min(16, os.cpu_count() or 1)
    n = int(n)
    if n < 1:
        raise ValueError("workers must be 1 or more (or 'auto')")
    _workers = n
    return n




class TiledArray:
    """A 2-D array stored as square tiles, only the non-empty ones (the rest read as ``fill``). Slices and single cells read like
    a numpy array (``a[r0:r1, c0:c1]`` gives a dense array); ``np.asarray(a)`` makes the whole array (mind the memory)."""

    ndim = 2

    def __init__(self, shape, dtype, tile: int = TILE, tiles: Optional[dict] = None, fill=0):
        self.shape = (int(shape[0]), int(shape[1]))
        self.dtype = np.dtype(dtype)
        self.tile = int(tile)
        self.tiles = {} if tiles is None else tiles  # (tile row, tile column) -> 2-D array of up to tile x tile cells
        self.fill = fill

    @property
    def nbytes(self) -> int:
        return int(sum(t.nbytes for t in self.tiles.values()))

    def __len__(self) -> int:
        return self.shape[0]

    def _span(self, k, n):
        if isinstance(k, slice):
            a, b, st = k.indices(n)
            if st != 1:
                raise IndexError("TiledArray slices must have step 1")
            return a, max(a, b), False
        k = int(k)
        if k < 0:
            k += n
        if not 0 <= k < n:
            raise IndexError("index out of range")
        return k, k + 1, True

    def __getitem__(self, key):
        if not isinstance(key, tuple) or len(key) != 2:
            raise IndexError("TiledArray needs two indices")
        r0, r1, rint = self._span(key[0], self.shape[0])
        c0, c1, cint = self._span(key[1], self.shape[1])
        out = np.full((r1 - r0, c1 - c0), self.fill, self.dtype)
        T = self.tile
        for ti in range(r0 // T, (r1 - 1) // T + 1 if r1 > r0 else 0):
            for tj in range(c0 // T, (c1 - 1) // T + 1 if c1 > c0 else 0):
                t = self.tiles.get((ti, tj))
                if t is None:
                    continue
                a0, a1 = max(r0, ti * T), min(r1, ti * T + t.shape[0])
                b0, b1 = max(c0, tj * T), min(c1, tj * T + t.shape[1])
                if a1 > a0 and b1 > b0:
                    out[a0 - r0 : a1 - r0, b0 - c0 : b1 - c0] = t[a0 - ti * T : a1 - ti * T, b0 - tj * T : b1 - tj * T]
        if rint and cint:
            return out[0, 0]
        if rint:
            return out[0]
        if cint:
            return out[:, 0]
        return out

    def __array__(self, dtype=None, copy=None):
        a = self[0 : self.shape[0], 0 : self.shape[1]]
        return a.astype(dtype) if dtype is not None else a

    def copy(self) -> "TiledArray":
        return TiledArray(self.shape, self.dtype, self.tile, {k: v.copy() for k, v in self.tiles.items()}, self.fill)

    def count_nonzero(self) -> int:
        return int(sum(np.count_nonzero(t) for t in self.tiles.values()))

    def map_tiles(self, fn, dtype) -> "TiledArray":
        """A new array with ``fn`` applied to every stored tile (``fn`` must map ``fill`` to ``fill``)."""
        return TiledArray(self.shape, dtype, self.tile, {k: fn(v) for k, v in self.tiles.items()}, self.fill)


class TiledMosaic:
    """The result of :func:`build_mosaic_tiled`: float32 linear-amplitude tiles (NaN = no data) on the same grid a dense
    :class:`Mosaic` of the same pixel size would have."""

    def __init__(self, tiles: dict, shape, tile: int, pixel_m: float, west: float, north_edge: float, zone: int, north: bool):
        self.tiles, self.tile = tiles, int(tile)
        self.H, self.W = int(shape[0]), int(shape[1])
        self.pixel_m, self.west, self.north_edge, self.zone, self.north = float(pixel_m), float(west), float(north_edge), zone, north

    @property
    def shape(self):
        return (self.H, self.W)

    def valid_cells(self) -> int:
        return int(sum(int(np.isfinite(t).sum()) for t in self.tiles.values()))

    def to_mosaic(self) -> Mosaic:
        data = np.full((self.H, self.W), np.nan, np.float32)
        for (ti, tj), t in self.tiles.items():
            data[ti * self.tile : ti * self.tile + t.shape[0], tj * self.tile : tj * self.tile + t.shape[1]] = t
        return Mosaic(data=data, pixel_m=self.pixel_m, west=self.west, north_edge=self.north_edge, zone=self.zone, north=self.north)

    @property
    def epsg(self) -> int:
        return utm_epsg(self.zone, self.north)

    def window(self, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
        """The cells ``[r0:r1, c0:c1]`` as one float32 array (NaN = no data, also outside the mosaic)."""
        out = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
        t = self.tile
        for ti in range(max(r0, 0) // t, -(-min(r1, self.H) // t)):
            for tj in range(max(c0, 0) // t, -(-min(c1, self.W) // t)):
                a = self.tiles.get((ti, tj))
                if a is None:
                    continue
                ra, ca = ti * t, tj * t
                i0, i1, j0, j1 = max(r0, ra), min(r1, ra + a.shape[0]), max(c0, ca), min(c1, ca + a.shape[1])
                if i1 > i0 and j1 > j0:
                    out[i0 - r0 : i1 - r0, j0 - c0 : j1 - c0] = a[i0 - ra : i1 - ra, j0 - ca : j1 - ca]
        return out

    def percentiles(self, clip: Tuple[float, float] = (1.0, 99.0), *, db: bool = True) -> Tuple[float, float]:
        """:meth:`Mosaic.percentiles` of the dense mosaic, worked out one row of tiles at a time (the same cells are sampled, so
        the same colour range comes out, but no array of the whole picture is built)."""

        def logs(a):
            with np.errstate(invalid="ignore", divide="ignore"):
                return 20.0 * np.log10(a) if db else a

        rows = sorted({ti for ti, _ in self.tiles})
        nw = max(1, _workers)
        total = sum(_ordered_map(lambda a: int(np.isfinite(logs(a)).sum()), list(self.tiles.values()), nw, 4 * nw))
        if total == 0:
            return 0.0, 1.0
        stride = total // 3_000_000 if total > 3_000_000 else 1
        picked, seen = [], 0

        def strip(ti):  # one row of tiles: the finite values in dense row-major order
            r0, r1 = ti * self.tile, min((ti + 1) * self.tile, self.H)
            v = logs(self.window(r0, r1, 0, self.W))
            return v[np.isfinite(v)]

        # the strips are worked out by several threads (a few ahead, to bound the memory) and taken in row order, so the cells
        # sampled (every stride-th, counted along the whole picture) are the same for any number of threads
        for v in _ordered_map(strip, rows, min(nw, 4), min(nw, 4) + 1):
            if v.size:
                first = (-seen) % stride
                picked.append(v[first::stride])
                seen += v.size
        vals = np.concatenate(picked)
        lo, hi = np.percentile(vals, clip)
        return float(lo), float(hi)

    def to_levels(self, clip: Tuple[float, float] = (0.05, 99.95)):
        """As :meth:`Mosaic.to_levels`, with the levels as a :class:`TiledArray` (the range is worked out over all tiles)."""
        from .palettes import level_range, quantise_levels

        vals = []
        total = sum(int(np.isfinite(t).sum()) for t in self.tiles.values())
        stride = max(1, total // 3_000_000)
        for t in self.tiles.values():
            with np.errstate(invalid="ignore", divide="ignore"):
                v = 20.0 * np.log10(t)
            v = v[np.isfinite(v)]
            if v.size:
                vals.append(v[::stride])
        if not vals:
            return TiledArray(self.shape, np.uint16, self.tile), 0.0, 1.0, 0.0, 1.0
        lo, hi, p1, p99 = level_range(np.concatenate(vals), clip)

        def q(t):
            with np.errstate(invalid="ignore", divide="ignore"):
                v = 20.0 * np.log10(t)
            return quantise_levels(v, np.isfinite(v), lo, hi)

        lev = TiledArray(self.shape, np.uint16, self.tile, {k: q(t) for k, t in self.tiles.items()})
        return lev, lo, hi, p1, p99


def build_mosaic_tiled(
    port: Waterfall,
    stbd: Waterfall,
    track: FishTrack,
    *,
    pixel_m: float = 0.25,
    max_range_m: Optional[float] = None,
    oversample: float = 1.5,
    fill_iterations: int = 2,
    chunk_pings: int = 32,
    snap: bool = True,
    tile: int = TILE,
    workers: Optional[int] = None,
) -> TiledMosaic:
    """The same picture as :func:`build_mosaic`, built one tile at a time and keeping only the tiles that hold data.

    Each tile is worked out from the ping pairs whose footprint reaches it (with a border of ``2 * fill_iterations`` cells for the
    hole filling), so the memory is that of one tile plus the stored data, not that of the bounding box of the line. The cells are
    the same as the dense mosaic's.

    ``workers``: threads that build tiles at the same time (default: :func:`set_workers`, 1 unless set). The result does not depend on it."""
    sides = _prepare_sides(port, stbd, track, pixel_m, max_range_m, oversample)
    xs, ys = _ping_ends(track, sides)
    west, north_edge, H, W = _grid(xs, ys, pixel_m, snap)
    halo = 2 * int(fill_iterations) + 1
    # the footprint of every ping pair (i, i + 1): its bounding box, widened for the sweep of the turn
    px_, py_ = np.stack(xs, axis=0), np.stack(ys, axis=0)  # (3, n)
    xmin, xmax = px_.min(axis=0), px_.max(axis=0)
    ymin, ymax = py_.min(axis=0), py_.max(axis=0)
    g_far = max(g[-1] for _, g, _ in sides)
    dh = np.abs(((np.diff(track.heading_deg) + 180.0) % 360.0) - 180.0)
    pad = 2.0 * pixel_m + g_far * np.radians(dh)
    bx0, bx1 = np.minimum(xmin[:-1], xmin[1:]) - pad, np.maximum(xmax[:-1], xmax[1:]) + pad
    by0, by1 = np.minimum(ymin[:-1], ymin[1:]) - pad, np.maximum(ymax[:-1], ymax[1:]) + pad
    jobs = []  # (tile row, tile column, the ping pairs that reach it, rows, columns)
    for ti in range(-(-H // tile)):
        r0, r1 = ti * tile, min((ti + 1) * tile, H)
        y_top, y_bot = north_edge - (r0 - halo) * pixel_m, north_edge - (r1 + halo) * pixel_m
        row_sel = (by1 >= y_bot) & (by0 <= y_top)
        if not row_sel.any():
            continue
        for tj in range(-(-W // tile)):
            c0, c1 = tj * tile, min((tj + 1) * tile, W)
            x_l, x_r = west + (c0 - halo) * pixel_m, west + (c1 + halo) * pixel_m
            sel = np.nonzero(row_sel & (bx1 >= x_l) & (bx0 <= x_r))[0]
            if sel.size:
                jobs.append((ti, tj, sel, r0, r1, c0, c1))

    def one(job):
        ti, tj, sel, r0, r1, c0, c1 = job
        hr0, hc0 = r0 - halo, c0 - halo
        Hw, Ww = (r1 - r0) + 2 * halo, (c1 - c0) + 2 * halo
        acc, cnt = _accumulate(sides, track, pixel_m, oversample, west + hc0 * pixel_m, north_edge - hr0 * pixel_m, Hw, Ww, sel, chunk_pings, prune=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            data = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan).astype(np.float32)
        data = _fill_holes(data, fill_iterations)[halo : halo + (r1 - r0), halo : halo + (c1 - c0)]
        return (ti, tj), (np.ascontiguousarray(data) if np.isfinite(data).any() else None)

    nw = max(1, min(int(workers if workers is not None else _workers), len(jobs) or 1))
    if nw == 1:
        results = map(one, jobs)
    else:  # the tiles are independent and read-only share the pings, so threads do (numpy and the compiled loop release the GIL)
        from concurrent.futures import ThreadPoolExecutor

        ex = ThreadPoolExecutor(max_workers=nw)
        results = ex.map(one, jobs)
    tiles: dict = {}
    try:
        for key, data in results:  # in tile order, so the stored tiles are in the same order as a single-thread build
            if data is not None:
                tiles[key] = data
    finally:
        if nw > 1:
            ex.shutdown(wait=True, cancel_futures=True)
    return TiledMosaic(tiles, (H, W), tile, pixel_m, west, north_edge, track.zone, track.north)


# --------------------------------------------------------------------------------------
# GeoTIFF
# --------------------------------------------------------------------------------------
def geo_extratags(mosaic: "Mosaic") -> list:
    """The GeoTIFF tags (pixel scale, tie point, projected CRS) of a mosaic, for ``tifffile``."""
    keys = [1, 1, 0, 4, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, mosaic.epsg, 3076, 0, 1, 9001]
    return [
        (33550, "d", 3, (mosaic.pixel_m, mosaic.pixel_m, 0.0), True),  # ModelPixelScale
        (33922, "d", 6, (0.0, 0.0, 0.0, mosaic.west, mosaic.north_edge, 0.0), True),  # ModelTiepoint
        (34735, "H", len(keys), tuple(keys), True),  # GeoKeyDirectory
    ]


def write_geotiff(path: str, mosaic: Mosaic, *, kind: str = "byte", clip: Tuple[float, float] = (1.0, 99.0), invert: bool = False,
                  vrange: Optional[Tuple[float, float]] = None, gamma: float = 1.0, lut: Optional[np.ndarray] = None) -> None:
    """Write a projected (UTM, EPSG 326xx / 327xx) GeoTIFF.

    ``kind="byte"``: 8-bit dB image, 0 = no data. ``kind="float"``: linear amplitude float32, NaN = no data.
    ``kind="rgba"``: the 8-bit image painted with ``lut`` (256 x 3 colour table, see :mod:`sidescan.palettes`) as an
    RGBA picture whose alpha channel is 0 where there is no data.
    """
    import tifffile

    photometric, extra = "minisblack", {}
    if kind == "byte":
        arr, nodata = mosaic.to_image(clip=clip, invert=invert, vrange=vrange, gamma=gamma), "0"
    elif kind == "rgba":
        if lut is None:
            raise ValueError("kind='rgba' needs a colour table (lut)")
        g = mosaic.to_image(clip=clip, invert=invert, vrange=vrange, gamma=gamma)
        arr = np.concatenate([np.asarray(lut, np.uint8)[g], np.where(g > 0, 255, 0).astype(np.uint8)[..., None]], axis=2)
        nodata, photometric, extra = None, "rgb", {"extrasamples": (2,)}  # unassociated alpha
    elif kind == "float":
        arr, nodata = mosaic.data.astype(np.float32), "nan"
    else:
        raise ValueError("kind must be 'byte', 'rgba' or 'float'")
    extratags = geo_extratags(mosaic)
    if nodata is not None:
        extratags.append((42113, "s", 0, nodata, True))  # GDAL_NODATA
    tifffile.imwrite(path, arr, photometric=photometric, compression="zlib", extratags=extratags, metadata=None, **extra)
