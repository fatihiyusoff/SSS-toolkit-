"""Reference copies of the functions as they were before the speed work (verbatim from the commit before it), kept so that
the tests can assert that the faster versions give the same numbers. Not used by the package."""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import expm

from sidescan.geo import smooth_positions
from sidescan.nav import (NavSolution, _MAD, _mad, unique_fixes, _interp_heading, lever_arm_correction, _acf_fit_rate, NoiseEstimate,
                          _discretise)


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

    by_step: Dict[int, list] = {}
    for i, k in enumerate(k_of):
        by_step.setdefault(int(k), []).append(i)

    def run(R: np.ndarray):
        x = x0.copy()
        P = P0.copy()
        xp = np.empty((n, ns))
        Pp = np.empty((n, ns, ns))
        xf = np.empty((n, ns))
        Pf = np.empty((n, ns, ns))
        h = np.zeros(ns)
        for k in range(n):
            if k > 0:
                x = F @ x
                P = F @ P @ F.T + Q + (s_grid[k] ** 2 - 1.0) * Qbias
            xp[k], Pp[k] = x, P
            for i in by_step.get(k, ()):
                for ax, z in ((0, zE), (1, zN)):
                    h[:] = 0.0
                    h[ip[ax]] = 1.0
                    h[iv[ax]] = dlt[i]
                    if nb == 4:
                        h[ib[ax]] = 1.0
                    Ph = P @ h
                    s = h @ Ph + R[i]
                    K = Ph / s
                    x = x + K * (z[i] - h @ x)
                    P = P - np.outer(K, Ph)
            if use_nh:
                h[:] = 0.0
                h[iv[0]] = cth[k]
                h[iv[1]] = -sth[k]
                Ph = P @ h
                s = h @ Ph + r_nh
                K = Ph / s
                x = x + K * (0.0 - h @ x)
                P = P - np.outer(K, Ph)
            P = 0.5 * (P + P.T)
            xf[k], Pf[k] = x, P
        # RTS smoother
        xs = xf.copy()
        Ps = Pf.copy()
        for k in range(n - 2, -1, -1):
            C = np.linalg.solve(Pp[k + 1], F @ Pf[k]).T
            xs[k] = xf[k] + C @ (xs[k + 1] - xp[k + 1])
            Ps[k] = Pf[k] + C @ (Ps[k + 1] - Pp[k + 1]) @ C.T
        return xs, Ps

    def residuals(xs: np.ndarray):
        rE = np.empty(zE.size)
        rN = np.empty(zN.size)
        for i, k in enumerate(k_of):
            s = xs[k]
            mE = s[ip[0]] + dlt[i] * s[iv[0]] + (s[ib[0]] if nb == 4 else 0.0)
            mN = s[ip[1]] + dlt[i] * s[iv[1]] + (s[ib[1]] if nb == 4 else 0.0)
            rE[i], rN[i] = zE[i] - mE, zN[i] - mN
        return rE, rN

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
