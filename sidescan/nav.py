"""Navigation filtering for noisy positioning (USBL towfish fixes).

Why a model-based filter
------------------------
USBL fixes from deep water are not white noise. On the WERRIBEE line the error has a 1-sigma of
~7 m along and ~11 m across track, sampled ~every 0.9 s, and is strongly correlated in time:
autocorrelation 0.93 / 0.80 / 0.42 / 0.10 at lags of 1 / 2 / 5 / 10 s. That is almost exactly a
critically damped second-order Gauss-Markov process, ``(1 + a|t|) exp(-a|t|)`` with ``a ~ 0.4 /s``.
Averaging with a boxcar therefore either leaves the wander in (short window) or rounds real turns
off and lags the ends (long window).

This module estimates the true track with a Kalman filter followed by a Rauch-Tung-Striebel
smoother. Per axis the state is::

    [position, velocity, usbl error, usbl error rate]

* position/velocity: constant-velocity model driven by small white acceleration noise;
* usbl error: second-order Gauss-Markov bias, so correlated error is attributed to the
  positioning system and not to the vehicle;
* fix = position + bias + small white noise;
* optional pseudo-measurement that the vehicle moves along its (header) heading, which
  constrains cross-track velocity (the largest error);
* Student-t reweighting (IRLS) so jumps / outliers are down-weighted instead of followed.

The transponder lever arm and a fix latency are removed before filtering. The result carries a
per-ping 1-sigma position uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.linalg import expm

from . import kernels as _kernels
from .geo import smooth_positions, utm_to_latlon

# ----------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------

_MAD = 1.4826


def _mad(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(_MAD * np.median(np.abs(x - np.median(x)))) if x.size else 0.0


def unique_fixes(t: np.ndarray, E: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Indices of pings where a *new* position starts (fixes are repeated between updates)."""
    t = np.asarray(t, float)
    ch = np.r_[True, (np.diff(E) != 0) | (np.diff(N) != 0)]
    ok = np.isfinite(E) & np.isfinite(N) & np.isfinite(t)
    return np.flatnonzero(ch & ok)


def _interp_heading(t_src: np.ndarray, h_deg: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Interpolate a compass heading (degrees) across the 0/360 wrap."""
    ok = np.isfinite(h_deg) & np.isfinite(t_src)
    if ok.sum() == 0:
        return np.full(t_dst.shape, np.nan)
    ts, hs = t_src[ok], np.unwrap(np.radians(h_deg[ok]))
    order = np.argsort(ts)
    return np.degrees(np.interp(t_dst, ts[order], hs[order]))


def lever_arm_correction(E, N, heading_deg, fwd_m: float, stbd_m: float):
    """Remove a (forward, starboard) transponder offset from positions.

    ``heading_deg`` is the vehicle heading (clockwise from north). The returned positions refer
    to the vehicle reference point (the sonar), i.e. ``fix - R(heading) @ (fwd, stbd)``.
    """
    h = np.radians(np.asarray(heading_deg, float))
    dE = fwd_m * np.sin(h) + stbd_m * np.cos(h)
    dN = fwd_m * np.cos(h) - stbd_m * np.sin(h)
    return np.asarray(E, float) - dE, np.asarray(N, float) - dN


# ----------------------------------------------------------------------------------------
# noise characterisation
# ----------------------------------------------------------------------------------------


@dataclass
class NoiseEstimate:
    sigma_total: float  # 1-sigma scatter of a fix about a smooth track (per axis, m)
    sigma_white: float  # uncorrelated part (m)
    sigma_bias: float  # correlated (Gauss-Markov) part (m)
    rate: float  # Gauss-Markov rate a, 1/s  (autocorrelation (1 + a t) exp(-a t))
    n_fixes: int
    update_s: float  # median fix interval

    def describe(self) -> str:
        return (
            f"fix scatter {self.sigma_total:.1f} m (white {self.sigma_white:.1f}, correlated "
            f"{self.sigma_bias:.1f}), correlation rate a={self.rate:.2f}/s "
            f"(~{2.0 / self.rate:.0f} s memory), {self.n_fixes} fixes every {self.update_s:.2f} s"
        )


def _acf_fit_rate(res: np.ndarray, tf: np.ndarray, max_lag: int = 40) -> float:
    """Fit a critically damped Gauss-Markov autocorrelation to residuals sampled at tf."""
    g = np.arange(tf[0], tf[-1], 1.0)
    if g.size < 3 * max_lag:
        return 0.4
    acfs = []
    for r in res:
        x = np.interp(g, tf, r)
        x = x - x.mean()
        den = float(x @ x)
        if den <= 0:
            continue
        full = np.correlate(x, x, "full")[x.size - 1 :]
        acfs.append(full[: max_lag + 1] / den)
    if not acfs:
        return 0.4
    acf = np.mean(acfs, axis=0)
    lags = np.arange(max_lag + 1, dtype=float)
    best, ba = 1e30, 0.4
    for a in np.exp(np.linspace(np.log(0.05), np.log(3.0), 120)):
        model = (1 + a * lags) * np.exp(-a * lags)
        # weight early lags more; the tail is noisy
        w = 1.0 / (1.0 + lags[1:] / 5.0)
        err = float(np.sum(w * (acf[1:] - model[1:]) ** 2))
        if err < best:
            best, ba = err, float(a)
    return ba


def estimate_noise(t, E, N, *, reference_window_s: float = 90.0) -> NoiseEstimate:
    """Characterise the fix noise from the fixes themselves (robust, no ground truth needed)."""
    t = np.asarray(t, float)
    idx = unique_fixes(t, E, N)
    tf, Ef, Nf = t[idx], np.asarray(E, float)[idx], np.asarray(N, float)[idx]
    if tf.size < 20:
        return NoiseEstimate(5.0, 2.0, 4.5, 0.4, int(tf.size), 1.0)
    rE, rN = smooth_positions(tf, Ef, Nf, reference_window_s)
    res = np.vstack([Ef - rE, Nf - rN])
    sig_tot = max(0.5, float(np.sqrt(0.5 * (_mad(res[0]) ** 2 + _mad(res[1]) ** 2))))
    rate = _acf_fit_rate(res, tf)
    # uncorrelated part: second differences remove the smooth (correlated) component
    d2 = []
    for r in res:
        d2.append(r[2:] - 2 * r[1:-1] + r[:-2])
    d2 = np.concatenate(d2)
    sig_w = _mad(d2) / np.sqrt(6.0)
    sig_w = float(np.clip(sig_w, min(0.3, 0.6 * sig_tot), 0.6 * sig_tot))
    sig_b = float(np.sqrt(max(sig_tot**2 - sig_w**2, 0.25 * sig_tot**2)))
    return NoiseEstimate(sig_tot, sig_w, sig_b, rate, int(tf.size), float(np.median(np.diff(tf))))


# ----------------------------------------------------------------------------------------
# the filter
# ----------------------------------------------------------------------------------------


@dataclass
class NavSolution:
    """Smoothed track on a regular time grid, plus diagnostics."""

    t: np.ndarray  # absolute times of the grid
    E: np.ndarray
    N: np.ndarray
    vE: np.ndarray
    vN: np.ndarray
    sigE: np.ndarray  # 1-sigma position uncertainty from the smoother (m)
    sigN: np.ndarray
    zone: Optional[int] = None
    north: bool = True
    # fixes that were used (after lever arm / latency)
    fix_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fix_E: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fix_N: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fix_weight: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 1 = trusted, ~0 = rejected
    fix_resid_E: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fix_resid_N: np.ndarray = field(default_factory=lambda: np.zeros(0))
    noise: Optional[NoiseEstimate] = None
    params: Dict[str, object] = field(default_factory=dict)

    @property
    def n_rejected(self) -> int:
        return int((self.fix_weight < 0.1).sum())

    def at(self, t) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate to arbitrary times: ``(E, N, sigma_E, sigma_N)``."""
        t = np.asarray(t, float)
        return (
            np.interp(t, self.t, self.E),
            np.interp(t, self.t, self.N),
            np.interp(t, self.t, self.sigE),
            np.interp(t, self.t, self.sigN),
        )

    def course_deg(self, t=None) -> np.ndarray:
        vE = self.vE if t is None else np.interp(t, self.t, self.vE)
        vN = self.vN if t is None else np.interp(t, self.t, self.vN)
        return (np.degrees(np.arctan2(vE, vN)) + 360.0) % 360.0

    def speed(self, t=None) -> np.ndarray:
        vE = self.vE if t is None else np.interp(t, self.t, self.vE)
        vN = self.vN if t is None else np.interp(t, self.t, self.vN)
        return np.hypot(vE, vN)

    def latlon(self, t=None) -> Tuple[np.ndarray, np.ndarray]:
        if self.zone is None:
            raise ValueError("solution has no UTM zone; pass zone= to filter_fixes")
        E, N = (self.E, self.N) if t is None else self.at(t)[:2]
        return utm_to_latlon(E, N, self.zone, self.north)

    def summary(self) -> str:
        r = np.hypot(self.fix_resid_E, self.fix_resid_N)
        ok = self.fix_weight >= 0.1
        return (
            f"{self.fix_t.size} fixes, {self.n_rejected} rejected; residual (fix - estimate incl. usbl "
            f"error) rms {np.sqrt(np.mean(r[ok] ** 2)) if ok.any() else float('nan'):.1f} m; "
            f"position 1-sigma median {np.median(np.hypot(self.sigE, self.sigN) / np.sqrt(2)):.1f} m"
        )


def _discretise(a_cont: np.ndarray, q_cont: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Van Loan: exact discrete F and Q for x' = A x + w, E[w w'] = Qc delta."""
    n = a_cont.shape[0]
    m = np.zeros((2 * n, 2 * n))
    m[:n, :n] = -a_cont
    m[:n, n:] = q_cont
    m[n:, n:] = a_cont.T
    e = expm(m * dt)
    f = e[n:, n:].T
    q = f @ e[:n, n:]
    return f, 0.5 * (q + q.T)


def local_noise_scale(t, E, N, *, window_s: float = 240.0, base_window_s: float = 60.0, lo: float = 0.5, hi: float = 3.0):
    """Per-fix noise multiplier (1 = typical for this line) from the local scatter of the fixes.

    The scatter is the distance of each fix from the running median of its neighbours over
    ``base_window_s``; its local median over ``window_s`` is divided by the line-wide median.
    """
    from scipy.ndimage import median_filter

    t = np.asarray(t, float)
    n = t.size
    dtm = float(np.median(np.diff(t))) if n > 2 else 1.0
    kb = max(5, int(round(base_window_s / dtm))) | 1
    r = np.hypot(E - median_filter(E, size=kb, mode="nearest"), N - median_filter(N, size=kb, mode="nearest"))
    kw = max(9, int(round(window_s / dtm))) | 1
    loc = median_filter(r, size=kw, mode="nearest")
    ref = float(np.median(r))
    if ref <= 0:
        return np.ones(n)
    return np.clip(loc / ref, lo, hi)


def filter_fixes(
    t,
    E,
    N,
    *,
    heading_deg=None,
    constraint_heading_deg=None,
    zone: Optional[int] = None,
    north: bool = True,
    offset_fwd_m: float = 0.0,
    offset_stbd_m: float = 0.0,
    latency_s: float = 0.0,
    usbl_sigma: Optional[float] = None,
    white_sigma: Optional[float] = None,
    corr_rate: Optional[float] = None,
    accel_sigma: float = 0.01,
    bias_model: str = "gm2",
    heading_constraint: bool = True,
    heading_sigma_ms: float = 0.3,
    heading_corr_s: float = 30.0,
    robust: bool = True,
    adaptive_noise: bool = False,
    adapt_window_s: float = 240.0,
    irls_iterations: int = 5,
    t_dof: float = 4.0,
    grid_dt: float = 0.5,
    t_span: Optional[Tuple[float, float]] = None,
    max_grid: int = 60000,
) -> NavSolution:
    """Kalman filter + RTS smoother for a noisy, correlated-error fix series.

    Parameters
    ----------
    t, E, N : per-ping time (s), UTM easting/northing (m); positions may be repeated between fix
        updates (as in JSF) and are de-duplicated.
    heading_deg : per-ping vehicle heading (deg); needed for ``offset_*`` and the heading
        constraint (which is silently disabled when it is missing).
    offset_fwd_m, offset_stbd_m : transponder position relative to the sonar reference point.
    latency_s : fix delay; the fix stamped *t* describes the position at ``t - latency_s``.
    usbl_sigma : total 1-sigma fix scatter per axis (m). ``None`` = estimate from the data.
    white_sigma, corr_rate : override the uncorrelated part (m) / Gauss-Markov rate (1/s).
    accel_sigma : process noise, white-acceleration spectral density sqrt (m/s^1.5). Larger =
        follows manoeuvres better but smooths less. 0.01 is a safe default: on synthetic ramp-and-jump USBL noise it was best or near-best on straight lines, wander and a 40 deg turn (0.001-0.003 lag in turns).
    bias_model : ``"gm2"`` (default) or ``"none"`` (treat fix error as white).
    adaptive_noise : scale the fix noise with the local scatter of the fixes about their 60 s running median
        (``adapt_window_s`` averaging window). Off by default: on synthetic USBL whose noise doubles along
        the line it did not reduce the position error (3.1 m vs 3.0 m RMS), so it is only a diagnostic knob.
    constraint_heading_deg : per-ping direction of travel for the constraint (default ``heading_deg``);
        pass the heading minus the crab/offset when the fish does not point along its track.
    heading_constraint : constrain cross-heading velocity to ~0 (``heading_sigma_ms``, correlated
        over ``heading_corr_s``).
    robust, irls_iterations, t_dof : Student-t reweighting of outlying fixes.
    t_span : output grid range (absolute seconds); defaults to the data range.
    """
    t = np.asarray(t, float)
    E = np.asarray(E, float)
    N = np.asarray(N, float)
    if not (t.shape == E.shape == N.shape):
        raise ValueError("t, E, N must have the same shape")
    has_heading = heading_deg is not None
    h_all = np.asarray(heading_deg, float) if has_heading else None
    if (offset_fwd_m or offset_stbd_m) and not has_heading:
        raise ValueError("a transponder offset needs heading_deg")

    idx = unique_fixes(t, E, N)
    if idx.size < 4:
        raise ValueError("need at least 4 distinct position fixes to filter")
    tf = t[idx] - latency_s
    zE, zN = E[idx].copy(), N[idx].copy()
    if offset_fwd_m or offset_stbd_m:
        hf = _interp_heading(t, h_all, t[idx])
        zE, zN = lever_arm_correction(zE, zN, hf, offset_fwd_m, offset_stbd_m)

    noise = estimate_noise(t, E, N) if (usbl_sigma is None or white_sigma is None or corr_rate is None) else None
    sig_tot = float(usbl_sigma) if usbl_sigma is not None else noise.sigma_total
    a = float(corr_rate) if corr_rate is not None else (noise.rate if noise else 0.4)
    if bias_model not in ("gm2", "none"):
        raise ValueError("bias_model must be 'gm2' or 'none'")
    if bias_model == "gm2":
        if white_sigma is not None:
            sig_w = float(white_sigma)
        elif usbl_sigma is not None and noise is not None:
            sig_w = float(np.clip(noise.sigma_white * usbl_sigma / max(noise.sigma_total, 1e-6), 0.3, 0.6 * usbl_sigma))
        else:
            sig_w = noise.sigma_white
        sig_b = float(np.sqrt(max(sig_tot**2 - sig_w**2, 0.25 * sig_tot**2)))
    else:
        sig_w, sig_b = sig_tot, 0.0

    s_fix = np.ones(zE.size)
    if adaptive_noise and zE.size >= 30:
        s_fix = local_noise_scale(tf, zE, zN, window_s=adapt_window_s)

    # ---- grid ----
    t_ref = float(min(t[np.isfinite(t)].min(), tf.min()))
    lo = (t_span[0] if t_span else float(np.nanmin(t))) - t_ref
    hi = (t_span[1] if t_span else float(np.nanmax(t))) - t_ref
    lo = min(lo, tf.min() - t_ref)
    hi = max(hi, tf.max() - t_ref)
    dt = float(grid_dt)
    if (hi - lo) / dt + 1 > max_grid:
        dt = (hi - lo) / (max_grid - 1)
    g = lo + dt * np.arange(int(np.ceil((hi - lo) / dt)) + 1)
    n = g.size
    tz = tf - t_ref
    k_of = np.clip(np.rint((tz - lo) / dt).astype(int), 0, n - 1)
    dlt = tz - g[k_of]

    # ---- model ----
    nb = 4 if bias_model == "gm2" else 2
    A = np.zeros((nb, nb))
    A[0, 1] = 1.0
    Qc = np.zeros((nb, nb))
    Qc[1, 1] = accel_sigma**2
    if nb == 4:
        A[2, 3] = 1.0
        A[3, 2] = -a * a
        A[3, 3] = -2.0 * a
        Qc[3, 3] = 4.0 * a**3 * sig_b**2
    Fb, Qb = _discretise(A, Qc, dt)
    ns = 2 * nb
    F = np.zeros((ns, ns))
    Q = np.zeros((ns, ns))
    F[:nb, :nb] = F[nb:, nb:] = Fb
    Q[:nb, :nb] = Q[nb:, nb:] = Qb
    ip = (0, nb)
    iv = (1, nb + 1)
    ib = (2, nb + 2) if nb == 4 else (None, None)
    s_grid = np.interp(g, tz, s_fix) if zE.size else np.ones(n)
    Qbias = np.zeros_like(Q)
    if nb == 4:
        for o in (0, nb):
            Qbias[o + 2 : o + 4, o + 2 : o + 4] = Qb[2:4, 2:4]

    # heading on the grid for the non-holonomic pseudo-measurement
    h_nh = h_all if constraint_heading_deg is None else np.asarray(constraint_heading_deg, float)
    use_nh = bool(heading_constraint and h_nh is not None and np.isfinite(h_nh).sum() > 2)
    if use_nh:
        hg = np.radians(_interp_heading(t, h_nh, g + t_ref))
        cth, sth = np.cos(hg), np.sin(hg)
        r_nh = (heading_sigma_ms**2) * max(1.0, heading_corr_s / dt)

    # ---- initial state ----
    x0 = np.zeros(ns)
    m0 = min(3, zE.size)
    x0[ip[0]], x0[ip[1]] = zE[:m0].mean(), zN[:m0].mean()
    x0[iv[0]] = x0[iv[1]] = 0.0
    P0 = np.zeros((ns, ns))
    for ax in (0, 1):
        P0[ip[ax], ip[ax]] = sig_tot**2
        P0[iv[ax], iv[ax]] = 2.0**2
        if nb == 4:
            P0[ib[ax], ib[ax]] = sig_b**2
            P0[ib[ax] + 1, ib[ax] + 1] = (a * sig_b) ** 2

    # the fixes of every grid step (in the order they came), and the row of h of each fix and axis: worked out once, not in the loop
    order = np.argsort(k_of, kind="stable")
    starts = np.searchsorted(k_of[order], np.arange(n + 1))
    nfix = zE.size
    h_fix = np.zeros((nfix, 2, ns))
    zz = np.stack([zE, zN], axis=1)
    for ax in (0, 1):
        h_fix[:, ax, ip[ax]] = 1.0
        h_fix[:, ax, iv[ax]] = dlt
        if nb == 4:
            h_fix[:, ax, ib[ax]] = 1.0
    h_nh = np.zeros((n, ns))
    if use_nh:
        h_nh[:, iv[0]] = cth
        h_nh[:, iv[1]] = -sth
    unit_scale = bool(np.all(s_grid == 1.0))  # (s^2 - 1) * Qbias is then exactly zero
    ip_a, iv_a = np.asarray(ip, np.int64), np.asarray(iv, np.int64)
    ib_a = np.asarray(ib if nb == 4 else (-1, -1), np.int64)

    def run(R: np.ndarray):
        out = _kernels.kalman_rts(F, Q, Qbias, s_grid, x0, P0, ip_a, iv_a, ib_a, nb, order, starts, dlt, zz, R, use_nh,
                                  cth if use_nh else np.zeros(n), sth if use_nh else np.zeros(n), r_nh if use_nh else 0.0)
        if out is not None:  # compiled (or plain-Python) loop: the same filter, summed in another order
            return out
        x = x0.copy()
        P = P0.copy()
        xp = np.empty((n, ns))
        Pp = np.empty((n, ns, ns))
        xf = np.empty((n, ns))
        Pf = np.empty((n, ns, ns))
        Ft = F.T
        outer = np.multiply.outer
        ord_l, st_l = order.tolist(), starts.tolist()
        for k in range(n):
            if k > 0:
                x = F @ x
                P = F @ P @ Ft + Q
                if not unit_scale:
                    P = P + (s_grid[k] ** 2 - 1.0) * Qbias
            xp[k], Pp[k] = x, P
            for t in range(st_l[k], st_l[k + 1]):
                i = ord_l[t]
                for ax in (0, 1):
                    h = h_fix[i, ax]
                    Ph = P @ h
                    s = h @ Ph + R[i]
                    K = Ph / s
                    x = x + K * (zz[i, ax] - h @ x)
                    P = P - outer(K, Ph)
            if use_nh:
                h = h_nh[k]
                Ph = P @ h
                s = h @ Ph + r_nh
                K = Ph / s
                x = x + K * (0.0 - h @ x)
                P = P - outer(K, Ph)
            P = 0.5 * (P + P.T)
            xf[k], Pf[k] = x, P
        # RTS smoother: the gains do not depend on the smoothed values, so they are all solved at once
        xs = xf.copy()
        Ps = Pf.copy()
        if n > 1:
            Cs = np.linalg.solve(Pp[1:], F @ Pf[:-1]).transpose(0, 2, 1)
            for k in range(n - 2, -1, -1):
                C = Cs[k]
                xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
                Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
        return xs, Ps

    def residuals(xs: np.ndarray):
        sx = xs[k_of]
        mE = sx[:, ip[0]] + dlt * sx[:, iv[0]] + (sx[:, ib[0]] if nb == 4 else 0.0)
        mN = sx[:, ip[1]] + dlt * sx[:, iv[1]] + (sx[:, ib[1]] if nb == 4 else 0.0)
        return zE - mE, zN - mN

    w = np.ones(zE.size)
    xs, Ps = run((sig_w * s_fix) ** 2)
    if robust:
        for _ in range(max(0, irls_iterations)):
            rE, rN = residuals(xs)
            # scale of the (Rayleigh) residual magnitude: robust median, never below the white sigma
            scale = max(sig_w, float(np.median(np.hypot(rE, rN) / s_fix)) / 1.1774, 1e-3)
            d2 = (rE**2 + rN**2) / (scale * s_fix) ** 2
            w_new = np.minimum(1.0, (t_dof + 2.0) / (t_dof + d2))
            if np.max(np.abs(w_new - w)) < 0.02:
                w = w_new
                break
            w = w_new
            xs, Ps = run((sig_w * s_fix) ** 2 / np.maximum(w, 1e-4))
    rE, rN = residuals(xs)

    sigE = np.sqrt(np.maximum(Ps[:, ip[0], ip[0]], 0.0))
    sigN = np.sqrt(np.maximum(Ps[:, ip[1], ip[1]], 0.0))
    params = dict(
        usbl_sigma=sig_tot, white_sigma=sig_w, bias_sigma=sig_b, corr_rate=a, accel_sigma=accel_sigma,
        bias_model=bias_model, heading_constraint=use_nh, heading_sigma_ms=heading_sigma_ms,
        offset_fwd_m=offset_fwd_m, offset_stbd_m=offset_stbd_m, latency_s=latency_s,
        robust=robust, grid_dt=dt, adaptive_noise=bool(adaptive_noise and zE.size >= 30),
        noise_scale_min=float(s_fix.min()), noise_scale_max=float(s_fix.max()),
    )
    return NavSolution(
        t=g + t_ref, E=xs[:, ip[0]], N=xs[:, ip[1]], vE=xs[:, iv[0]], vN=xs[:, iv[1]],
        sigE=sigE, sigN=sigN, zone=zone, north=north,
        fix_t=tf, fix_E=zE, fix_N=zN, fix_weight=w, fix_resid_E=rE, fix_resid_N=rN,
        noise=noise, params=params,
    )


# ----------------------------------------------------------------------------------------
# outputs
# ----------------------------------------------------------------------------------------


def write_nav_csv(
    path: str,
    *,
    time,
    lat,
    lon,
    E,
    N,
    heading_deg,
    ping_number=None,
    speed=None,
    sigma_m=None,
    raw_lat=None,
    raw_lon=None,
) -> int:
    """Write the filtered per-ping navigation as CSV (lat/lon in decimal degrees, WGS84).

    Suitable for re-importing as custom navigation. ``time_unix`` is seconds since the epoch as
    stored in the sonar file (UTC); ``sigma_m`` is the 1-sigma horizontal position uncertainty.
    """
    import csv
    import datetime as _dt

    n = len(time)
    cols = ["ping_number", "time_utc", "time_unix", "lat", "lon", "easting_m", "northing_m", "heading_deg"]
    if speed is not None:
        cols.append("speed_ms")
    if sigma_m is not None:
        cols.append("sigma_m")
    if raw_lat is not None:
        cols += ["raw_lat", "raw_lon"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(n):
            tt = float(time[i])
            iso = _dt.datetime.fromtimestamp(tt, _dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            row = [int(ping_number[i]) if ping_number is not None else i, iso, f"{tt:.3f}", f"{lat[i]:.8f}",
                   f"{lon[i]:.8f}", f"{E[i]:.3f}", f"{N[i]:.3f}", f"{float(heading_deg[i]) % 360.0:.2f}"]
            if speed is not None:
                row.append(f"{speed[i]:.3f}")
            if sigma_m is not None:
                row.append(f"{sigma_m[i]:.2f}")
            if raw_lat is not None:
                row += [f"{raw_lat[i]:.8f}", f"{raw_lon[i]:.8f}"]
            w.writerow(row)
    return n


def plot_nav_qc(path: str, sol: NavSolution, t, E_raw, N_raw, *, compare: Optional[Dict[str, Tuple]] = None, title: str = "",
                heading=None, compass=None, heading_used=None) -> None:
    """QC figure: map, along-track and cross-track error versus time, with rejected fixes marked.

    ``compare`` maps a label to ``(E, N)`` arrays at the ping times ``t`` (e.g. a window smoother).
    With ``compass=(t, heading)``, a heading panel compares the recorded compass, the heading actually
    used (``heading_used`` at ``t``) and the track course; ``heading`` is the HeadingSolution.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.asarray(t, float)
    Ee, Ne, sE, sN = sol.at(t)
    ok = sol.fix_weight >= 0.1
    # line frame from the overall displacement (robust for a single line)
    course = np.arctan2(Ee[-1] - Ee[0], Ne[-1] - Ne[0])
    f = (np.sin(course), np.cos(course))
    s = (np.cos(course), -np.sin(course))
    E0, N0, t0 = Ee[0], Ne[0], t[0]

    def al(a, b):
        return (np.asarray(a) - E0) * f[0] + (np.asarray(b) - N0) * f[1]

    def cr(a, b):
        return (np.asarray(a) - E0) * s[0] + (np.asarray(b) - N0) * s[1]

    with_hdg = compass is not None
    nrow = 4 if with_hdg else 3
    fig = plt.figure(figsize=(13, 10.5 if with_hdg else 8.5))
    gs = fig.add_gridspec(nrow, 2, width_ratios=[1, 1.5])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_a = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1], sharex=ax_a)
    ax_s = fig.add_subplot(gs[2, 1], sharex=ax_a)
    ax_h = fig.add_subplot(gs[3, 1], sharex=ax_a) if with_hdg else None
    ax_map.plot(E_raw - E0, N_raw - N0, ".", ms=2, c="0.65", label="recorded fixes")
    ax_map.plot(sol.fix_E[~ok] - E0, sol.fix_N[~ok] - N0, "x", c="C3", ms=5, label=f"rejected ({int((~ok).sum())})")
    ax_map.plot(Ee - E0, Ne - N0, c="C3", lw=1.6, label="filtered track")
    for name, (a, b) in (compare or {}).items():
        ax_map.plot(np.asarray(a) - E0, np.asarray(b) - N0, lw=1.0, label=name)
    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.set_xlabel("easting (m)")
    ax_map.set_ylabel("northing (m)")
    ax_map.legend(loc="best", fontsize=8)
    ax_map.grid(alpha=0.3)
    tt = t - t0
    ax_a.plot(tt, al(E_raw, N_raw), ".", ms=2, c="0.65")
    ax_a.plot(tt, al(Ee, Ne), c="C3")
    ax_c.plot(tt, cr(E_raw, N_raw), ".", ms=2, c="0.65")
    ax_c.plot(tt, cr(Ee, Ne), c="C3")
    sig = np.sqrt(0.5 * (sE**2 + sN**2))
    ax_c.fill_between(tt, cr(Ee, Ne) - 2 * sig, cr(Ee, Ne) + 2 * sig, color="C3", alpha=0.18, lw=0, label="2 sigma")
    for name, (a, b) in (compare or {}).items():
        ax_a.plot(tt, al(a, b), lw=1.0)
        ax_c.plot(tt, cr(a, b), lw=1.0)
    ax_a.set_ylabel("along line (m)")
    ax_c.set_ylabel("across line (m)")
    ax_c.legend(loc="best", fontsize=8)
    ax_s.plot(sol.t - t0, sol.speed(), c="C0", label="speed (m/s)")
    ax_s.set_ylabel("speed (m/s)")
    ax_s.set_xlabel("time since start (s)")
    ax2 = ax_s.twinx()
    ax2.plot(sol.t - t0, sol.course_deg(), c="C2", lw=1.0)
    ax2.set_ylabel("course (deg)", color="C2")
    if with_hdg:
        ct, ch = compass
        un = np.degrees(np.unwrap(np.radians(np.asarray(ch, float))))
        base = np.median(un) - (np.median(un) % 360.0)
        crs = np.degrees(np.unwrap(np.radians(sol.course_deg())))
        crs = crs - 360.0 * np.round((np.median(crs) - np.median(un)) / 360.0)
        ax_h.plot(np.asarray(ct) - t0, un, c="0.6", lw=0.8, label="compass as recorded")
        if heading_used is not None:
            hu = np.degrees(np.unwrap(np.radians(np.asarray(heading_used, float))))
            hu = hu - 360.0 * np.round((np.median(hu) - np.median(un)) / 360.0)
            ax_h.plot(t - t0, hu, c="C1", lw=1.4, label="heading used")
        ax_h.plot(sol.t - t0, crs, c="C2", lw=1.2, label="track course (filtered)")
        ax_h.set_ylabel("heading / course (deg)")
        ax_h.set_xlabel("time since start (s)")
        txt = heading.summary() if heading is not None else ""
        ax_h.set_title(txt, fontsize=8, loc="left")
        ax_h.legend(loc="best", fontsize=8)
        ax_h.grid(alpha=0.3)
    for a in (ax_a, ax_c, ax_s):
        a.grid(alpha=0.3)
    fig.suptitle((title + "\n" if title else "") + sol.summary(), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
