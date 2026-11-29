"""Reference copies of the functions as they were before the speed work (verbatim from the commit before it), kept so that
the tests can assert that the faster versions give the same numbers. Not used by the package."""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import warnings
from dataclasses import replace

import numpy as np
from scipy.ndimage import uniform_filter1d

from sidescan import processing as P

EGN_BLOCKS_PER_SMOOTH = 16


def _cap_gain(gain: np.ndarray, max_gain_db: float) -> np.ndarray:
    """Limit gain (per row) to ``max_gain_db`` above the smallest gain of that row."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        floor = np.nanmin(np.where(np.isfinite(gain), gain, np.inf), axis=1, keepdims=True)
    floor = np.where(np.isfinite(floor), floor, 1.0)
    return np.minimum(gain, floor * 10.0 ** (max_gain_db / 20.0))


def _block_sums(d: np.ndarray, f: int, rows: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Sums and counts of the valid samples in blocks of ``f`` range bins (the last, partial block included)."""
    n, m = d.shape
    nb = -(-m // f)
    S = np.empty((n, nb), np.float32)
    C = np.empty((n, nb), np.float32)
    full = (m // f) * f
    for r0 in range(0, n, rows):
        blk = d[r0 : r0 + rows]
        ok = np.isfinite(blk)
        v = np.where(ok, blk, 0.0).astype(np.float32)
        S[r0 : r0 + rows, : m // f] = v[:, :full].reshape(v.shape[0], m // f, f).sum(axis=2)
        C[r0 : r0 + rows, : m // f] = ok[:, :full].reshape(ok.shape[0], m // f, f).sum(axis=2)
        if full < m:
            S[r0 : r0 + rows, -1] = v[:, full:].sum(axis=1)
            C[r0 : r0 + rows, -1] = ok[:, full:].sum(axis=1)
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
        den = uniform_filter1d(Cf, size=w, axis=0, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = uniform_filter1d(Sf, size=w, axis=0, mode="nearest") / np.maximum(den, 1e-3)
        return uniform_filter1d(mean, size=kb, axis=1, mode="nearest") if kb > 1 else mean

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
    for r0 in range(0, n, 512):
        g = gain[r0 : r0 + 512]
        full = g[:, j0] * (1.0 - wgt) + g[:, j1] * wgt
        out[r0 : r0 + 512] = d[r0 : r0 + 512] * full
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
        den = uniform_filter1d(ok.astype(np.float32), size=w, axis=0, mode="nearest")

        def running_mean(x: np.ndarray) -> np.ndarray:
            with np.errstate(invalid="ignore", divide="ignore"):
                m = uniform_filter1d(x, size=w, axis=0, mode="nearest") / np.maximum(den, 1e-3)
            return uniform_filter1d(m, size=k, axis=1, mode="nearest") if k > 1 else m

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
    """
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
    if wf.range_type == "slant":
        x = np.sqrt(np.maximum(r[None, :] ** 2 - alt[:, None] ** 2, 0.0))  # per ping
    else:
        x = np.broadcast_to(r[None, :], (n, m))
    u_lo, u_hi = 0.02, float(min(max(np.nanmax(x / alt[:, None]), 1.0), 20.0))
    lg = np.linspace(np.log(u_lo), np.log(u_hi), n_bins + 1)
    uc = np.exp(0.5 * (lg[:-1] + lg[1:]))
    dl = lg[1] - lg[0]
    Dp = np.full((n, n_bins), np.nan, np.float32)
    for p in range(n):
        row = d[p]
        ok = np.isfinite(row) & (row > 0)
        if not ok.any():
            continue
        u = x[p][ok] / alt[p]
        k = np.floor((np.log(np.maximum(u, u_lo)) - lg[0]) / dl).astype(np.int64)
        k = np.clip(k, 0, n_bins - 1)
        db = 20.0 * np.log10(row[ok].astype(np.float64))
        cnt = np.bincount(k, minlength=n_bins)
        sm = np.bincount(k, weights=db, minlength=n_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            Dp[p] = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
    W = int(max(5, min(window_pings, n)))
    step = spacing or max(1, W // 8)
    centres = np.unique(np.r_[np.arange(0, n, step), n - 1])
    Mg = np.full((centres.size, n_bins), np.nan)
    import warnings as _w

    for i, c in enumerate(centres):
        lo, hi = max(0, c - W // 2), min(n, c + W // 2 + 1)
        Mg[i] = nanmedian0(Dp[lo:hi])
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
    out = d.copy()
    # the correction in dB is put on an 8 x finer angle grid once, and its gain factor (10 ** (-dB / 20)) is interpolated to the samples:
    # the same to a few thousandths of a dB as interpolating the dB itself, without a power on every sample
    uf = np.exp(np.linspace(np.log(uc[0]), np.log(uc[-1]), 8 * n_bins))
    for p in range(n):
        fac = 10.0 ** (-np.interp(uf, uc, C[p]) / 20.0)
        out[p] = d[p] * np.interp(x[p] / alt[p], uf, fac).astype(np.float32)
    out[~np.isfinite(d)] = np.nan
    return replace(wf, data=out.astype(np.float32))


def agc(wf: P.Waterfall, window_m: float = 20.0, *, max_gain_db: float = 60.0, strength: float = 1.0) -> P.Waterfall:
    """Automatic gain control: divide each ping by its own running mean over ``window_m`` of range.

    ``strength`` < 1 applies only that fraction of the correction in dB (0.5 = half of it): on top of EGN a full AGC lifts
    shadows and flattens every real brightness difference inside the window, a partial one keeps some of it."""
    d = wf.data
    ok = np.isfinite(d)
    k = max(3, int(round(window_m / abs(wf.range_step))))
    num = uniform_filter1d(np.where(ok, d, 0.0).astype(np.float32), size=k, axis=1, mode="nearest")
    den = uniform_filter1d(ok.astype(np.float32), size=k, axis=1, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = num / np.maximum(den, 1e-3)
    gain = _cap_gain(1.0 / np.maximum(mean, 1e-9), max_gain_db)
    if strength < 1.0:
        gain = gain ** float(max(strength, 0.0))
    out = d * gain
    out[~ok] = np.nan
    return replace(wf, data=out.astype(np.float32))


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
    for i in range(n):
        x = float(width[i])
        if not x > 0:
            continue
        kx = int(min(np.ceil(x / step), dp.shape[1] - k_edge - 1))
        if kx < 1:
            continue
        if spec.nadir_fill:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                pe, se = np.nanmean(dp[i, kx : kx + k_edge]), np.nanmean(ds[i, kx : kx + k_edge])
            if np.isfinite(pe) and np.isfinite(se):
                t = 0.5 * (x - g[:kx]) / x  # 0 at the strip edge, 0.5 at nadir
                t = np.clip(t, 0.0, 0.5)
                dp[i, :kx] = pe + (se - pe) * t
                ds[i, :kx] = se + (pe - se) * t
                continue
        dp[i, :kx] = np.nan
        ds[i, :kx] = np.nan
    return replace(port, data=dp.astype(np.float32)), replace(stbd, data=ds.astype(np.float32))
