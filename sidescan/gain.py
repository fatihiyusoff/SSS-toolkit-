"""Bottom tracking and gain settings, applied in one place for the viewer, the CLI and the exports.

Gain, in the order a line is conditioned (see :func:`condition`):

* **TVG** (time varied gain): a *physical* correction for spreading and absorption along the slant range,
  ``spreading * log10(R) + 2 * alpha * R`` dB. Most sonars already apply a TVG in the hardware, so use this only
  if the raw image still fades with range; alpha comes from Thorp's formula for the stream frequency unless given.
* **EGN** (empirical gain normalisation): measure the average backscatter against range along the line and divide it
  out, so the image has the same mean at every range. It removes residual TVG error and the beam pattern, keeps the
  relative brightness *along* the track (so rock still looks brighter than sand), and, with the same level on every
  line, makes neighbouring lines match. Run on ground range, after the bottom is tracked. The window is how many
  pings the average is taken over (a short window follows altitude changes on a slope; ``0`` = the whole line).
  ``robust`` stops bright rocks from darkening their surroundings; ``max gain`` limits how much it may boost.
* **Near-nadir flattening** (after the EGN): the bright band about the track. See :func:`angle_flatten`.
* **AGC** (automatic gain control): divides every ping by its own running mean along the range. It is quick and
  hides ranging problems, but it also flattens real contrast (rocks and shadows lose their strength), so it is for a
  quick look rather than for matching features or comparing lines.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, replace
from typing import Optional, Tuple

import numpy as np

from . import kernels as _kernels
from . import processing as P
from . import profiling

warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)  # angle_flatten, angle bins without data

GAIN_METHODS = ("none", "egn", "agc", "tvg", "tvg+egn", "egn+agc")
BOTTOM_METHODS = ("auto", "header", "fixed")


def thorp_db_per_km(freq_hz: float) -> float:
    """Sound absorption in sea water (dB/km) from Thorp's formula, for a frequency in Hz."""
    f = max(float(freq_hz), 1.0) / 1000.0
    f2 = f * f
    return 0.11 * f2 / (1 + f2) + 44.0 * f2 / (4100.0 + f2) + 2.75e-4 * f2 + 0.003


@dataclass
class ConditionSpec:
    """Everything that turns a raw waterfall into a gain-corrected, ground-range one."""

    # bottom tracking
    bottom_method: str = "auto"          # auto = pick it from the data, header = sonar-reported altitude, fixed = a number
    bottom_min_range_m: float = 4.0      # ignore anything closer than this (transmit ring-down)
    bottom_min_step_db: float = 6.0      # the seabed return must rise at least this much to be accepted
    bottom_onset: float = 0.10           # where on the rising edge the bottom is placed (0 = foot, 1 = top)
    bottom_smooth_pings: int = 9         # altitude is smoothed over this many pings
    bottom_offset_m: float = 0.0         # added to the picked altitude (e.g. to move the pick to the first return)
    bottom_fixed_m: Optional[float] = None
    bottom_use_header: bool = True       # use the sonar-reported altitude as the search window
    # gain
    gain_method: str = "egn"
    egn_window: int = 1500                # pings; 0 = the whole line
    egn_range_smooth_m: float = 2.0
    egn_robust: bool = False
    egn_limit_db: float = 6.0            # how far the window gain may differ from the whole-line gain (0 = no limit)
    gain_max_db: float = 60.0            # limit on how much EGN / AGC may boost relative to the loudest range
    angle_flat: float = 1.0              # near-nadir flattening (angle_flatten): share of the dB correction applied, 0 = off
    angle_window: int = 600              # pings the angle profile is taken over
    agc_window_m: float = 20.0
    agc_strength: float = 0.5            # "egn+agc" only: 0 = EGN alone, 1 = full AGC after the EGN
    tvg_spreading: float = 20.0
    tvg_absorption: object = "auto"      # dB/km, or "auto" (Thorp at the stream frequency)
    # stripe removal
    ping_eq: int = 31
    destripe: int = 61
    # a bottom track made and edited by hand (sidescan.bottom.BottomTrack); when set it replaces the automatic pick
    bottom_track: Optional[object] = None
    # nadir: a strip about the track that is made transparent after water-column removal and slant-range correction
    # (useful when another line sees the nadir better); ``nadir_fill`` interpolates across it instead of leaving it blank
    nadir_m: float = 0.0
    nadir_pct: float = 0.0               # alternative: percent of the altitude (used when nadir_m is 0)
    nadir_fill: bool = False

    def validate(self) -> "ConditionSpec":
        if self.gain_method not in GAIN_METHODS:
            raise ValueError(f"gain method must be one of {', '.join(GAIN_METHODS)}")
        if self.bottom_method not in BOTTOM_METHODS:
            raise ValueError(f"bottom method must be one of {', '.join(BOTTOM_METHODS)}")
        if self.bottom_method == "fixed" and not (self.bottom_fixed_m and self.bottom_fixed_m > 0):
            raise ValueError("a fixed bottom needs an altitude above 0 m")
        if not 0.0 <= self.bottom_onset <= 1.0:
            raise ValueError("bottom onset must be between 0 and 1")
        if self.nadir_m < 0 or self.nadir_pct < 0:
            raise ValueError("nadir transparency must be 0 or more")
        if self.egn_limit_db < 0:
            raise ValueError("the local gain limit must be 0 (off) or more")
        if not 0.0 <= self.angle_flat <= 1.0:
            raise ValueError("near-nadir flattening must be between 0 and 1")
        if self.angle_flat > 0 and self.angle_window < 20:
            raise ValueError("the near-nadir window must be at least 20 pings")
        if not 0.0 <= self.agc_strength <= 1.0:
            raise ValueError("AGC strength must be between 0 and 1")
        if self.agc_window_m <= 0 or self.gain_max_db <= 0:
            raise ValueError("AGC window and maximum gain must be above 0")
        return self


# --------------------------------------------------------------------------------------
# bottom tracking
# --------------------------------------------------------------------------------------
def bottom_altitude(port: P.Waterfall, stbd: Optional[P.Waterfall], spec: ConditionSpec) -> np.ndarray:
    """Height above the seabed for every ping, according to the bottom tracking settings."""
    n = port.n_pings
    if spec.bottom_method == "fixed":
        alt = np.full(n, float(spec.bottom_fixed_m))
    elif spec.bottom_method == "header":
        alt = np.asarray(port.altitude, float).copy()
        if not np.isfinite(alt).any():
            raise ValueError("this file has no sonar-reported altitude; use automatic or fixed bottom tracking")
        alt = P._fill_nan_1d(alt)
    else:
        alt = P.estimate_altitude(
            port, stbd, use_header=spec.bottom_use_header, min_range_m=spec.bottom_min_range_m,
            min_step_db=spec.bottom_min_step_db, onset_frac=spec.bottom_onset, smooth_pings=spec.bottom_smooth_pings,
        )
    return alt + float(spec.bottom_offset_m)


def bottom_altitudes(port: P.Waterfall, stbd: P.Waterfall, spec: ConditionSpec) -> Tuple[np.ndarray, np.ndarray]:
    """Bottom (slant range to the first return) for the port and starboard side of every ping.

    A saved bottom track gives each side its own range; otherwise both sides use the automatic pick."""
    bt = spec.bottom_track
    if bt is not None and getattr(bt, "n_pings", -1) == port.n_pings and not bt.is_empty:
        return bt.altitude("port"), bt.altitude("stbd")
    alt = bottom_altitude(port, stbd, spec)
    return alt, alt


# --------------------------------------------------------------------------------------
# gain
# --------------------------------------------------------------------------------------
def _cap_gain(gain: np.ndarray, max_gain_db: float) -> np.ndarray:
    """Limit gain (per row) to ``max_gain_db`` above the smallest gain of that row."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        floor = np.nanmin(np.where(np.isfinite(gain), gain, np.inf), axis=1, keepdims=True)
    floor = np.where(np.isfinite(floor), floor, 1.0)
    return np.minimum(gain, floor * 10.0 ** (max_gain_db / 20.0))


EGN_BLOCKS_PER_SMOOTH = 16  # the range smoothing of the EGN spans this many blocks when the profile is worked out on block means (0.02 dB rms vs full resolution)


def _block_sums(d: np.ndarray, f: int, rows: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Sums and counts of the valid samples in blocks of ``f`` range bins (the last, partial block included)."""
    n, m = d.shape
    nb = -(-m // f)
    S = np.empty((n, nb), np.float32)
    C = np.empty((n, nb), np.float32)
    full = (m // f) * f

    def part(a: int, b: int) -> None:
        for r0 in range(a, b, rows):
            r1 = min(r0 + rows, b)
            blk = d[r0:r1]
            ok = np.isfinite(blk)
            v = np.where(ok, blk, 0.0).astype(np.float32)
            S[r0:r1, : m // f] = v[:, :full].reshape(v.shape[0], m // f, f).sum(axis=2)
            C[r0:r1, : m // f] = ok[:, :full].reshape(ok.shape[0], m // f, f).sum(axis=2)
            if full < m:
                S[r0:r1, -1] = v[:, full:].sum(axis=1)
                C[r0:r1, -1] = ok[:, full:].sum(axis=1)

    _kernels.run_blocks(part, _kernels.blocks(n, 4 * rows))
    return S, C


def _egn_reduced(wf: P.Waterfall, window_pings: int, k: int, f: int, max_gain_db: float, local_limit_db: float) -> P.Waterfall:
    """EGN with the gain profile worked out on block means of ``f`` range bins and applied at full resolution.

    The profile is smoothed over ``k`` bins (2 m by default) anyway, so it holds nothing that a half-metre block loses; it is a
    fraction of the work (the running means over the pings are the slow part) and the result differs from the full-resolution
    one by a few hundredths of a dB."""
    d = wf.data
    n, m = d.shape
    S, C = _block_sums(d, f)
    mb = S.shape[1]
    kb = max(1, int(round(k / f)))
    Sf, Cf = S / f, C / f  # per-sample means over the valid samples of the block, and the valid fraction

    def profile(w: int) -> np.ndarray:
        den = _kernels.uniform_filter1d_blocks(Cf, w, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = _kernels.uniform_filter1d_blocks(Sf, w, 0) / np.maximum(den, 1e-3)
        return _kernels.uniform_filter1d_blocks(mean, kb, 1) if kb > 1 else mean

    w = n if not window_pings else int(max(3, min(window_pings, n)))
    mean = profile(w)
    if local_limit_db > 0 and w < n:
        whole = profile(n)
        lim = 10.0 ** (float(local_limit_db) / 20.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = whole * np.clip(mean / np.maximum(whole, 1e-9), 1.0 / lim, lim)
    gain = _cap_gain(1.0 / np.maximum(mean, 1e-9), max_gain_db).astype(np.float32)
    # block centres in sample units -> every sample takes the gain interpolated between the two nearest block centres
    cen = (np.arange(mb) + 0.5) * f - 0.5
    cen[-1] = min(cen[-1], m - 1.0) if m % f == 0 else (((mb - 1) * f) + (m - 1)) / 2.0
    x = np.arange(m, dtype=np.float64)
    j1 = np.clip(np.searchsorted(cen, x), 1, mb - 1)
    j0 = j1 - 1
    wgt = np.clip((x - cen[j0]) / np.maximum(cen[j1] - cen[j0], 1e-9), 0.0, 1.0).astype(np.float32)
    out = np.empty_like(d, dtype=np.float32)
    omw = 1.0 - wgt

    def apply(a: int, b: int) -> None:
        for r0 in range(a, b, 512):
            r1 = min(r0 + 512, b)
            g = gain[r0:r1]
            full = g[:, j0] * omw + g[:, j1] * wgt
            out[r0:r1] = d[r0:r1] * full

    _kernels.run_blocks(apply, _kernels.blocks(n, 1024))
    return replace(wf, data=out)


def egn(wf: P.Waterfall, window_pings: int = 301, range_smooth_m: float = 2.0, *, robust: bool = False,
        max_gain_db: float = 60.0, clip_factor: float = 3.0, local_limit_db: float = 0.0) -> P.Waterfall:
    """Empirical gain normalisation (see the module notes). ``window_pings`` 0 = whole line.

    ``local_limit_db`` > 0 limits how far the gain of the running window may differ from the gain of the whole line: the
    range profile of the whole line removes the spreading, absorption and beam pattern, and the window only follows slow
    changes (towfish height, bottom type) by at most this many dB. A plain short window removes *every* brightness
    difference of its length, real seabed differences and the shadows of targets included (it lifts the shadows and shades
    patches of sand and rock to one grey); a long one leaves banding. With the limit the real contrast stays and the
    banding is still taken out. On the L150 / L300 overlap this kept the agreement of the two lines (std of the
    difference 6.7 dB, as before) and raised their correlation from 0.15 to 0.22."""
    d = wf.data
    ok = np.isfinite(d)
    n = d.shape[0]
    k = max(1, int(round(range_smooth_m / abs(wf.range_step))))
    f = k // EGN_BLOCKS_PER_SMOOTH
    if f >= 2 and not robust and d.shape[1] >= 4 * f:
        return _egn_reduced(wf, window_pings, k, f, max_gain_db, local_limit_db)
    d0 = np.where(ok, d, 0.0).astype(np.float32)

    def profile(w: int) -> np.ndarray:
        den = _kernels.uniform_filter1d_blocks(ok.astype(np.float32), w, 0)

        def running_mean(x: np.ndarray) -> np.ndarray:
            with np.errstate(invalid="ignore", divide="ignore"):
                m = _kernels.uniform_filter1d_blocks(x, w, 0) / np.maximum(den, 1e-3)
            return _kernels.uniform_filter1d_blocks(m, k, 1) if k > 1 else m

        mean = running_mean(d0)
        if robust:  # a second pass in which bright outliers (rocks, wrecks) are limited, so they do not darken their surroundings
            mean = running_mean(np.minimum(d0, (clip_factor * mean).astype(np.float32)))
        return mean

    w = n if not window_pings else int(max(3, min(window_pings, n)))
    mean = profile(w)
    if local_limit_db > 0 and w < n:
        whole = profile(n)
        lim = 10.0 ** (float(local_limit_db) / 20.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = whole * np.clip(mean / np.maximum(whole, 1e-9), 1.0 / lim, lim)
    gain = 1.0 / np.maximum(mean, 1e-9)
    gain = _cap_gain(gain, max_gain_db)
    out = d * gain
    out[~ok] = np.nan
    return replace(wf, data=out.astype(np.float32))


def nanmedian0(a: np.ndarray) -> np.ndarray:
    """``np.nanmedian(a, axis=0)`` for a 2-D array, without numpy's slow per-column path when there are NaNs (sort, then take the
    middle value(s) of each column; all-NaN columns give NaN, with no warning)."""
    a = np.asarray(a)
    cnt = np.isfinite(a).sum(axis=0)
    srt = np.sort(np.where(np.isfinite(a), a, np.inf), axis=0)  # the missing values last
    cols = np.arange(a.shape[1])
    lo, hi = np.maximum(cnt - 1, 0) // 2, cnt // 2
    out = 0.5 * (srt[lo, cols].astype(np.float64) + srt[np.minimum(hi, a.shape[0] - 1), cols].astype(np.float64))
    out[cnt == 0] = np.nan
    return out


def _interp_shared(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """``np.interp(x, xp, fp[i])`` for every row ``i`` of ``fp`` at once, for one ascending ``x`` and ``xp`` shared by all rows (the
    same float64 operations as numpy's, in the same order, so the same numbers; ``fp`` must be finite).

    Between two sample points ``xp[j]`` and ``xp[j+1]`` numpy takes ``slope * (x - xp[j]) + fp[j]``: the slopes are worked out once
    for all the rows and repeated over the ``x`` that fall into each interval (no gather); the few ``x`` outside the sample points
    or exactly on one get numpy's special cases afterwards."""
    last = xp.size - 1
    j = np.searchsorted(xp, x, side="right") - 1
    jj = np.clip(j, 0, last - 1)
    counts = np.bincount(jj, minlength=last)
    slope = (fp[:, 1:] - fp[:, :-1]) / (xp[1:] - xp[:-1])
    out = np.repeat(slope, counts, axis=1)  # one slope per x
    out *= (x - xp[jj])[None, :]
    out += np.repeat(fp[:, :-1], counts, axis=1)
    below, above = x < xp[0], x > xp[-1]
    on = ~(below | above) & ((j >= last) | (x == xp[np.clip(j, 0, last)]))  # on a sample point (and the last one): its own value
    if below.any():
        out[:, below] = fp[:, :1]
    if above.any():
        out[:, above] = fp[:, -1:]
    if on.any():
        out[:, on] = fp[:, np.minimum(j[on], last)]
    return out


def angle_flatten(wf: P.Waterfall, altitude, window_pings: int = 600, strength: float = 1.0, *,
                  ref_u: Tuple[float, float] = (3.0, 7.0), n_bins: int = 240, spacing: int = 0) -> P.Waterfall:
    """Local angle-varying gain: take the *shape* of the backscatter against incidence angle out of the picture, keep its level.

    Near the nadir the seabed returns are stronger than further out (steep incidence, the beam pattern, a smooth bottom), and by
    how much depends on the bottom type and on the towfish height, so it changes along the line. A correction that depends on
    ground range only (EGN) cannot follow it, because the same range is a different angle when the altitude changes, and a
    correction limited in size leaves what is beyond the limit: the bright band about the track.

    Here the samples are put on an angle axis ``u = ground range / altitude`` (the tangent of the incidence angle). For every
    stretch of ``window_pings`` pings the *median* backscatter in dB is taken in each ``u`` bin (a median, so rocks, shadows and
    other targets shorter than half the window do not move it), smoothed in ``u`` and along the track, and the part that differs
    from the level of a reference band ``ref_u`` (far from the nadir, where the angle matters little) is removed. The level in the
    reference band is untouched, so a darker or brighter seabed along the line stays darker or brighter; only the way the level
    changes from the nadir to the far range is made the same everywhere. ``strength`` 0..1 applies that fraction of the dB
    correction. Works on ground range (after slant-range correction) and on slant range.

    The per-ping work is done on blocks of pings with array operations (and on several threads for a long line); every number is
    the one the ping-by-ping version gave."""
    d = wf.data
    n, m = d.shape
    if n < 8 or strength <= 0:
        return wf
    alt = np.asarray(altitude, float).copy()
    good = np.isfinite(alt) & (alt > 0.5)
    if not good.any():
        return wf
    alt[~good] = float(np.median(alt[good]))
    r = np.asarray(wf.range_m, float)
    slant = wf.range_type == "slant"
    r2 = r[None, :] ** 2

    def x_rows(a: int, b: int) -> np.ndarray:  # ground range of the samples of rows a:b (float64)
        if slant:
            return np.sqrt(np.maximum(r2 - alt[a:b, None] ** 2, 0.0))
        return np.broadcast_to(r[None, :], (b - a, m))

    parts = P._row_parts(n, m, cap=2_000_000)
    if slant:
        top = max(float(np.nanmax(x_rows(a, b) / alt[a:b, None])) for a, b in parts)
    else:  # the same maximum without the (n, m) quotient: division is monotone in both arguments
        rmax = float(np.nanmax(r))
        top = max(rmax / float(alt.min()), rmax / float(alt.max()))
    u_lo, u_hi = 0.02, float(min(max(top, 1.0), 20.0))
    lg = np.linspace(np.log(u_lo), np.log(u_hi), n_bins + 1)
    uc = np.exp(0.5 * (lg[:-1] + lg[1:]))
    dl = lg[1] - lg[0]
    Dp = np.full((n, n_bins), np.nan, np.float32)

    def bin_rows(a: int, b: int) -> None:
        blk = d[a:b]
        ok = np.isfinite(blk) & (blk > 0)
        if not ok.any():
            return
        rows = b - a
        cnt_row = ok.sum(axis=1)
        u = (x_rows(a, b) / alt[a:b, None])[ok]  # the valid samples of the block, row by row, in column order
        np.maximum(u, u_lo, out=u)  # (the steps below are done in place: the same operations, without a new array for each)
        np.log(u, out=u)
        u -= lg[0]
        u /= dl
        np.floor(u, out=u)
        kk = u.astype(np.int64)
        np.clip(kk, 0, n_bins - 1, out=kk)
        db = np.log10(blk[ok], dtype=np.float64)
        db *= 20.0
        kk += np.repeat(np.arange(rows, dtype=np.int64) * n_bins, cnt_row)  # one flat index per (ping, angle bin)
        cnt = np.bincount(kk, minlength=rows * n_bins)  # each (ping, bin) cell is summed in column order, as one ping at a time
        sm = np.bincount(kk, weights=db, minlength=rows * n_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            Dp[a:b] = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan).reshape(rows, n_bins)

    P._kernels.run_blocks(bin_rows, parts)
    W = int(max(5, min(window_pings, n)))
    step = spacing or max(1, W // 8)
    centres = np.unique(np.r_[np.arange(0, n, step), n - 1])
    Mg = np.full((centres.size, n_bins), np.nan)

    def medians(i0: int, i1: int) -> None:
        for i in range(i0, i1):
            c = centres[i]
            lo, hi = max(0, c - W // 2), min(n, c + W // 2 + 1)
            Mg[i] = nanmedian0(Dp[lo:hi])

    P._kernels.run_blocks(medians, P._kernels.blocks(centres.size, 16))
    kk = np.arange(n_bins)
    for i in range(Mg.shape[0]):  # fill gaps in u, then smooth in u
        f = np.isfinite(Mg[i])
        if f.sum() >= 2:
            Mg[i] = np.interp(kk, kk[f], Mg[i][f])
        else:
            Mg[i] = np.nan
    f_rows = np.isfinite(Mg).all(axis=1)
    if not f_rows.any():
        return wf
    ci = np.arange(centres.size)
    for j in range(n_bins):  # rows that had no data take their neighbours' values
        Mg[:, j] = np.interp(ci, ci[f_rows], Mg[f_rows, j])
    from scipy.ndimage import gaussian_filter1d

    Mg = gaussian_filter1d(Mg, 2.0, axis=1, mode="nearest")
    if centres.size > 2:
        Mg = gaussian_filter1d(Mg, 1.0, axis=0, mode="nearest")
    ref = (uc >= ref_u[0]) & (uc <= ref_u[1])
    if not ref.any():
        ref = uc >= np.percentile(uc, 60)
    Rg = Mg[:, ref].mean(axis=1, keepdims=True)
    Cg = float(strength) * (Mg - Rg)  # dB above the reference level, per stretch and angle bin
    pos = np.interp(np.arange(n), centres, ci)
    i0 = np.clip(np.floor(pos).astype(int), 0, centres.size - 1)
    i1 = np.clip(i0 + 1, 0, centres.size - 1)
    fr = (pos - i0)[:, None]
    C = (1 - fr) * Cg[i0] + fr * Cg[i1]
    out = np.empty(d.shape, np.float32)
    # the correction in dB is put on an 8 x finer angle grid once, and its gain factor (10 ** (-dB / 20)) is interpolated to the samples:
    # the same to a few thousandths of a dB as interpolating the dB itself, without a power on every sample
    uf = np.exp(np.linspace(np.log(uc[0]), np.log(uc[-1]), 8 * n_bins))
    shared = bool(np.isfinite(C).all() and np.isfinite(uc).all() and np.all(np.diff(uc) > 0) and np.all(np.diff(uf) > 0) and uc.size > 1)

    def apply_rows(a: int, b: int) -> None:
        if shared:
            fac = _interp_shared(uf, uc, C[a:b])
            np.negative(fac, out=fac)
            fac /= 20.0
            fac = np.power(10.0, fac, out=fac)
        xb = None if not slant else x_rows(a, b)
        for q in range(a, b):
            f_p = fac[q - a] if shared else 10.0 ** (-np.interp(uf, uc, C[q]) / 20.0)
            out[q] = d[q] * np.interp((xb[q - a] if slant else r) / alt[q], uf, f_p).astype(np.float32)

    P._kernels.run_blocks(apply_rows, P._row_parts(n, 8 * n_bins, cap=2_000_000, min_rows=64))
    out[~np.isfinite(d)] = np.nan
    return replace(wf, data=out)


def agc(wf: P.Waterfall, window_m: float = 20.0, *, max_gain_db: float = 60.0, strength: float = 1.0) -> P.Waterfall:
    """Automatic gain control: divide each ping by its own running mean over ``window_m`` of range.

    ``strength`` < 1 applies only that fraction of the correction in dB (0.5 = half of it): on top of EGN a full AGC lifts
    shadows and flattens every real brightness difference inside the window, a partial one keeps some of it."""
    d = wf.data
    ok = np.isfinite(d)
    k = max(3, int(round(window_m / abs(wf.range_step))))
    num = _kernels.uniform_filter1d_blocks(np.where(ok, d, 0.0).astype(np.float32), k, 1)
    den = _kernels.uniform_filter1d_blocks(ok.astype(np.float32), k, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = num / np.maximum(den, 1e-3)
    gain = _cap_gain(1.0 / np.maximum(mean, 1e-9), max_gain_db)
    if strength < 1.0:
        gain = gain ** float(max(strength, 0.0))
    out = d * gain
    out[~ok] = np.nan
    return replace(wf, data=out.astype(np.float32))


def tvg_for(wf: P.Waterfall, spec: ConditionSpec, freq_hz: Optional[float]) -> P.Waterfall:
    a = spec.tvg_absorption
    if isinstance(a, str):
        a = thorp_db_per_km(freq_hz) if freq_hz else 0.0
    return P.tvg(wf, spreading=spec.tvg_spreading, absorption_db_per_km=float(a))


# --------------------------------------------------------------------------------------
# the whole chain
# --------------------------------------------------------------------------------------
def apply_nadir(port: P.Waterfall, stbd: P.Waterfall, alt_p: np.ndarray, alt_s: np.ndarray, spec: ConditionSpec) -> Tuple[P.Waterfall, P.Waterfall]:
    """Make the ground range within ``nadir_m`` (or ``nadir_pct`` % of the altitude) of the track transparent (NaN).

    With ``nadir_fill`` the strip is not left blank: every ping is filled by a straight line between the port and the
    starboard data next to the strip, so the picture stays continuous and the lines on either side meet in the middle."""
    if spec.nadir_m <= 0 and spec.nadir_pct <= 0:
        return port, stbd
    g = port.range_m
    step = float(g[1] - g[0]) if g.size > 1 else 1.0
    n = port.n_pings
    alt = np.fmax(alt_p, alt_s) if alt_p is not alt_s else alt_p
    width = np.full(n, spec.nadir_m) if spec.nadir_m > 0 else spec.nadir_pct / 100.0 * np.nan_to_num(alt, nan=0.0)
    dp, ds = port.data.copy(), stbd.data.copy()
    k_edge = 5
    m = dp.shape[1]
    with np.errstate(invalid="ignore"):
        has = width > 0  # (a NaN width is skipped, as a width of 0)
    kx = np.minimum(np.ceil(np.where(has, width, 1.0) / step), m - k_edge - 1).astype(np.int64)
    all_rows = np.flatnonzero(has & (kx >= 1))  # the pings that have a strip, worked on in blocks with array operations
    step_rows = max(1, int(2_000_000 // max(int(kx[all_rows].max()) if all_rows.size else 1, 1)))
    for b0 in range(0, all_rows.size, step_rows):
        rows = all_rows[b0 : b0 + step_rows]
        kxr = kx[rows]
        kmax = int(kxr.max())
        inside = np.arange(kmax)[None, :] < kxr[:, None]  # the strip of each ping (columns 0 .. kx - 1)
        blank = inside
        if spec.nadir_fill:
            idx = kxr[:, None] + np.arange(k_edge)[None, :]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                pe, se = np.nanmean(dp[rows[:, None], idx], axis=1), np.nanmean(ds[rows[:, None], idx], axis=1)
            good = np.isfinite(pe) & np.isfinite(se)
            if good.any():
                x = width[rows][:, None]
                t = np.clip(0.5 * (x - g[None, :kmax]) / x, 0.0, 0.5)  # 0 at the strip edge, 0.5 at nadir
                pe_, se_ = pe[:, None], se[:, None]
                fill_p = pe_ + (se_ - pe_) * t
                fill_s = se_ + (pe_ - se_) * t
                put = inside & good[:, None]
                sub_p, sub_s = dp[rows, :kmax], ds[rows, :kmax]
                sub_p[put], sub_s[put] = fill_p[put], fill_s[put]
                dp[rows, :kmax], ds[rows, :kmax] = sub_p, sub_s
                blank = inside & ~good[:, None]
        sub_p, sub_s = dp[rows, :kmax], ds[rows, :kmax]
        sub_p[blank], sub_s[blank] = np.nan, np.nan
        dp[rows, :kmax], ds[rows, :kmax] = sub_p, sub_s
    return replace(port, data=dp.astype(np.float32)), replace(stbd, data=ds.astype(np.float32))


def _mask_water(wf: P.Waterfall, alt: np.ndarray) -> P.Waterfall:
    """Slant-range data closer than the bottom (the water column) set to NaN."""
    if wf.range_type != "slant":
        return wf
    d = wf.data.copy()
    d[wf.range_m[None, :] < np.asarray(alt, float)[:, None]] = np.nan
    return replace(wf, data=d)


def both_sides(fn, port, stbd, args=None):
    """Apply ``fn`` to the port and the starboard waterfall at the same time (numpy and scipy release the GIL in the
    heavy loops, so two threads take close to half the time). ``args`` = (port_arg, stbd_arg) is passed as a second
    argument. Both results are always computed in the same way, so the output does not depend on threading."""
    if args is None:
        a, b = (lambda: fn(port)), (lambda: fn(stbd))
    else:
        a, b = (lambda: fn(port, args[0])), (lambda: fn(stbd, args[1]))
    if os.environ.get("SIDESCAN_THREADS", "2") == "1" or min(port.data.size, stbd.data.size) < 200_000:
        return a(), b()
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as ex:
        fb = ex.submit(b)
        ra = a()
        return ra, fb.result()


def condition(port: P.Waterfall, stbd: P.Waterfall, spec: ConditionSpec, *, freq_hz: Optional[float] = None,
              ground: bool = True, gain: bool = True, bin_m: Optional[float] = None) -> Tuple[P.Waterfall, P.Waterfall, Optional[np.ndarray]]:
    """TVG on slant range, bottom tracking and ground range, stripe removal, then EGN or AGC.

    ``bin_m``: the across-track cell the result is wanted at (for a mosaic: pixel / oversample). The ground-range data is then
    averaged to about that step *before* the stripe and gain steps, which are 5-20 x cheaper on the fewer bins; the mosaic would
    average the bins of a cell anyway. Not used when the full resolution is needed (waterfalls, contacts).

    Returns ``(port, stbd, altitude)``; altitude is None if ``ground`` is False."""
    spec.validate()
    if gain and spec.gain_method in ("tvg", "tvg+egn"):
        with profiling.stage("  gain: TVG"):
            port, stbd = both_sides(lambda w: tvg_for(w, spec, freq_hz), port, stbd)
    alt = alt_p = alt_s = None
    if ground:
        with profiling.stage("  gain: bottom pick"):
            alt_p, alt_s = bottom_altitudes(port, stbd, spec)
        # both sides share one ground-range grid even when their bottom tracks differ
        h_ref = float(min(np.nanmedian(alt_p), np.nanmedian(alt_s))) if np.isfinite(alt_p).any() and np.isfinite(alt_s).any() else None
        with profiling.stage("  gain: slant to ground"):
            # one side after the other: np.interp keeps the GIL, so two threads only wait for each other (measured: slower)
            port, stbd = P.slant_to_ground(port, alt_p, h_ref=h_ref), P.slant_to_ground(stbd, alt_s, h_ref=h_ref)
        alt = alt_p if alt_p is alt_s else 0.5 * (alt_p + alt_s)
        if bin_m and bin_m > 0 and port.range_step > 0:
            fb = int(max(1, round(float(bin_m) / port.range_step)))
            if fb > 1:
                with profiling.stage("  gain: average range bins"):
                    port, stbd = P.decimate_range(port, fb), P.decimate_range(stbd, fb)
    return _condition_back(port, stbd, spec, alt_p, alt_s, alt, ground=ground, gain=gain)


def _condition_back(port: P.Waterfall, stbd: P.Waterfall, spec: ConditionSpec, alt_p, alt_s, alt, *, ground: bool, gain: bool):
    """The steps after the ground-range conversion: ping equalisation, stripe removal, EGN / AGC, angle correction, nadir."""
    if spec.ping_eq:
        with profiling.stage("  gain: ping equalise"):
            port, stbd = both_sides(lambda w: P.equalize_ping_gain(w, spec.ping_eq), port, stbd)
    if spec.destripe:
        with profiling.stage("  gain: destripe"):
            port, stbd = both_sides(lambda w: P.destripe(w, spec.destripe), port, stbd)
    gain_alt = (alt_p, alt_s) if ground else None
    if gain and not ground and spec.gain_method in ("egn", "tvg+egn", "egn+agc", "agc"):
        # slant range: the gain is worked out from the seabed only. The water column (and the ring-down) is dark and its
        # length changes with the altitude, so left in it pulls the running means down and over-boosts the first metres
        # of the seabed. Bottom tracking comes first, as in the usual workflow.
        try:
            wa_p, wa_s = bottom_altitudes(port, stbd, spec)
        except ValueError:
            wa_p = wa_s = None
        if wa_p is not None:
            port, stbd = _mask_water(port, wa_p), _mask_water(stbd, wa_s)
            gain_alt = (wa_p, wa_s)
    if gain:
        if spec.gain_method in ("egn", "tvg+egn", "egn+agc"):
            kw = dict(window_pings=spec.egn_window, range_smooth_m=spec.egn_range_smooth_m, robust=spec.egn_robust,
                      max_gain_db=spec.gain_max_db, local_limit_db=spec.egn_limit_db)
            with profiling.stage("  gain: EGN"):
                port, stbd = both_sides(lambda w: egn(w, **kw), port, stbd)
            if spec.gain_method == "egn+agc" and spec.agc_strength > 0:
                port, stbd = both_sides(lambda w: agc(w, spec.agc_window_m, max_gain_db=spec.gain_max_db, strength=spec.agc_strength), port, stbd)
        elif spec.gain_method == "agc":
            port, stbd = both_sides(lambda w: agc(w, spec.agc_window_m, max_gain_db=spec.gain_max_db), port, stbd)
        if spec.angle_flat > 0 and spec.gain_method in ("egn", "tvg+egn", "egn+agc") and gain_alt is not None:
            # after the EGN: the shape of the backscatter against incidence angle, local along the track, is taken out
            with profiling.stage("  gain: angle flatten"):
                port, stbd = both_sides(lambda w, a: angle_flatten(w, a, spec.angle_window, spec.angle_flat), port, stbd, args=gain_alt)
    if ground:
        with profiling.stage("  gain: nadir"):
            port, stbd = apply_nadir(port, stbd, alt_p, alt_s, spec)
    return port, stbd, alt


def condition_streamed(plan, read_stream, spec: ConditionSpec, *, freq_hz: Optional[float] = None, gain: bool = True,
                       bin_m: Optional[float] = None, chunk_rows: int = 768) -> Tuple[P.Waterfall, P.Waterfall, np.ndarray]:
    """:func:`condition` with ``ground=True`` for a line that is read in row blocks and never held whole as slant-range data.

    TVG, the bottom pick, the ground-range conversion and the averaging of range bins act on each ping on its own, so they run on
    ``chunk_rows`` pings at a time while the file is read (``plan`` = :class:`sidescan.processing.WaterfallPlan`, ``read_stream()``
    yields the pings of its stream); only the ground-range result (small once ``bin_m`` averages the bins) is kept. The steps that look
    along the track (ping equalisation, stripes, EGN) then run on that result exactly as in :func:`condition`, so the output is the
    same. The bottom pick reads the file twice more and the ground-range conversion once more, so there are three sweeps after
    the header pass. That is not cheap (a sweep decodes and resamples every ping again; on a real line it was several seconds each, see
    ``docs/speed2.md``), which is why a sweep takes whole row blocks straight from large reads of the file (``plan.fill``) and the next
    block is read from the disk while this one is worked on."""
    spec.validate()
    n = plan.n
    use_tvg = bool(gain and spec.gain_method in ("tvg", "tvg+egn"))

    def sweep():
        for a, b, d in plan.fill(read_stream, chunk_rows):
            pw, sw = plan.waterfall("port", d["port"], a, b), plan.waterfall("stbd", d["stbd"], a, b)
            if use_tvg:
                pw, sw = tvg_for(pw, spec, freq_hz), tvg_for(sw, spec, freq_hz)
            yield a, b, pw, sw

    bt = spec.bottom_track
    if bt is not None and getattr(bt, "n_pings", -1) == n and not bt.is_empty:
        alt_p, alt_s = bt.altitude("port"), bt.altitude("stbd")
    else:
        if spec.bottom_method == "fixed":
            alt = np.full(n, float(spec.bottom_fixed_m))
        elif spec.bottom_method == "header":
            alt = np.asarray(plan.altitude, float).copy()
            if not np.isfinite(alt).any():
                raise ValueError("this file has no sonar-reported altitude; use automatic or fixed bottom tracking")
            alt = P._fill_nan_1d(alt)
        else:
            alt = P.estimate_altitude_stream(
                sweep, n, plan.altitude, use_header=spec.bottom_use_header, min_range_m=spec.bottom_min_range_m,
                min_step_db=spec.bottom_min_step_db, onset_frac=spec.bottom_onset, smooth_pings=spec.bottom_smooth_pings)
        alt_p = alt_s = alt + float(spec.bottom_offset_m)
    h_ref = float(min(np.nanmedian(alt_p), np.nanmedian(alt_s))) if np.isfinite(alt_p).any() and np.isfinite(alt_s).any() else None
    out = {"port": None, "stbd": None}
    rng = None
    for a, b, pw, sw in sweep():
        for side, w, al in (("port", pw, alt_p), ("stbd", sw, alt_s)):
            g = P.slant_to_ground(w, np.asarray(al, float)[a:b], h_ref=h_ref)
            if bin_m and bin_m > 0 and g.range_step > 0:
                fb = int(max(1, round(float(bin_m) / g.range_step)))
                if fb > 1:
                    g = P.decimate_range(g, fb)
            if out[side] is None:
                out[side] = np.empty((n, g.data.shape[1]), np.float32)
                rng = g.range_m
            out[side][a:b] = g.data
    port = replace(plan.waterfall("port", out["port"]), range_m=rng, range_type="ground")
    stbd = replace(plan.waterfall("stbd", out["stbd"]), range_m=rng, range_type="ground")
    alt = alt_p if alt_p is alt_s else 0.5 * (alt_p + alt_s)
    port, stbd, alt = _condition_back(port, stbd, spec, alt_p, alt_s, alt, ground=True, gain=gain)
    return port, stbd, alt
