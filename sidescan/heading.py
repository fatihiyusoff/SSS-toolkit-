"""Heading clean-up for a slowly towed sonar.

The heading in the ping headers comes from the beacon / sonar compass. At 1 m/s in deep water it is
the only direct measure of how the fish is pointing, but it can have

* a constant offset from the true heading (magnetic instead of true north: roughly +11 to +12 deg in
  the Santa Barbara Channel; or the offset is crab, the fish pointing off its track),
* steps and spikes when the fish pitches hard (tilt-compensation errors, winch or ship-speed events), and
* a slow wander the position track does not show.

The track course, on the other hand, is true-north referenced but at 1 m/s it is only good to a few
degrees because USBL errors are metres over tens of metres.

:func:`filter_heading` fuses the two with a small Kalman filter and RTS smoother:

* state: heading ``psi`` (from the compass, so it keeps the compass's high-frequency yaw) and
  ``kappa = psi - course``, a slowly varying offset (crab plus compass bias);
* compass measurement: ``psi``, with its noise inflated when the fish is far from its usual pitch,
  and robust (Student-t) so spikes do not pull the estimate;
* course measurement: ``psi - kappa``, weak (a few degrees), so it bridges the stretches where the
  compass cannot be trusted and tells us ``kappa``.

Nothing here decides whether ``kappa`` is a real crab angle or a compass offset; that needs
knowledge of the beacon settings. The offset is reported, and it is only applied to the swath
orientation when asked (``heading_offset_deg``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from scipy.ndimage import median_filter


def wrap180(a):
    """Wrap degrees to [-180, 180)."""
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def circ_mean_deg(a) -> float:
    a = np.radians(np.asarray(a, float))
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360.0)


@dataclass
class HeadingSolution:
    t: np.ndarray                 # grid times (s)
    heading_deg: np.ndarray       # fused heading on the grid, [0, 360)
    sigma_deg: np.ndarray         # 1-sigma of the fused heading
    kappa_deg: np.ndarray         # heading minus course on the grid
    compass_weight: np.ndarray    # 0..1, how much each compass sample was trusted (robust weight)
    offset_deg: float             # median of heading - course over the line (what kappa averages to)
    offset_spread_deg: float      # robust spread of the instantaneous (compass - course) difference
    n_downweighted: int
    params: Dict[str, float] = field(default_factory=dict)

    def at(self, t):
        """Heading (deg, [0,360)) interpolated to ``t`` without wrap artefacts."""
        u = np.unwrap(np.radians(self.heading_deg))
        return np.degrees(np.interp(np.asarray(t, float), self.t, u)) % 360.0

    def kappa_at(self, t):
        return np.interp(np.asarray(t, float), self.t, self.kappa_deg)

    def summary(self) -> str:
        return (f"heading: compass minus track course {self.offset_deg:+.1f} deg (spread {self.offset_spread_deg:.1f}), "
                f"{self.n_downweighted} of {self.t.size} s down-weighted, fused 1-sigma median {np.median(self.sigma_deg):.2f} deg")


def estimate_offset(heading_deg, course_deg, speed=None, *, min_speed: float = 0.2):
    """Robust ``(offset, spread)`` of ``heading - course`` in degrees (offset in (-180, 180])."""
    h = np.asarray(heading_deg, float)
    c = np.asarray(course_deg, float)
    ok = np.isfinite(h) & np.isfinite(c)
    if speed is not None:
        ok &= np.asarray(speed, float) >= min_speed
    if ok.sum() < 3:
        return 0.0, float("nan")
    d = wrap180(h[ok] - c[ok])
    ref = circ_mean_deg(d)
    d = wrap180(d - ref)
    med = float(np.median(d))
    return float(wrap180(ref + med)), float(1.4826 * np.median(np.abs(d - med)))


def _bin_median(t, v, g):
    """Median of ``v`` in 1-cell bins centred on grid ``g`` (NaN where empty)."""
    dt = g[1] - g[0]
    k = np.floor((t - g[0] + dt / 2) / dt).astype(int)
    ok = (k >= 0) & (k < g.size) & np.isfinite(v)
    out = np.full(g.size, np.nan)
    if not ok.any():
        return out
    order = np.argsort(k[ok], kind="stable")
    kk, vv = k[ok][order], v[ok][order]
    cuts = np.flatnonzero(np.diff(kk)) + 1
    for kb, vb in zip(np.split(kk, cuts), np.split(vv, cuts)):
        out[kb[0]] = np.median(vb)
    return out


def _fill(v):
    ok = np.isfinite(v)
    if ok.all() or not ok.any():
        return v
    x = np.arange(v.size)
    return np.interp(x, x[ok], v[ok])


def filter_heading(
    t,
    heading_deg,
    *,
    course_deg=None,
    course_t=None,
    speed=None,
    pitch_deg=None,
    offset_deg: float = 0.0,
    grid_dt: float = 1.0,
    yaw_sigma: float = 0.5,
    kappa_sigma: float = 0.03,
    compass_sigma: Optional[float] = None,
    course_sigma: float = 3.5,
    pitch_scale_deg: float = 8.0,
    pitch_window_s: float = 120.0,
    t_dof: float = 4.0,
    irls_iterations: int = 4,
    min_speed: float = 0.2,
    smooth_s: float = 0.0,
) -> HeadingSolution:
    """Fuse a compass heading with the track course. See the module docstring.

    Parameters (degrees and seconds)
    ----------------------------------
    t, heading_deg : per-ping time and compass heading. ``offset_deg`` is added to the compass first
        (a magnetic declination, say).
    course_deg, course_t, speed : track course and speed (optional) at ``course_t`` (default ``t``).
    pitch_deg : per-ping pitch. The compass is distrusted where the pitch is far from its own
        running median (``pitch_window_s``): its sigma grows by ``1 + (d / pitch_scale_deg)**2``.
    yaw_sigma : heading random-walk strength, deg per sqrt(s) (how fast the fish can really turn).
    kappa_sigma : same for the heading-minus-course offset (small: it is a slow quantity).
    compass_sigma : white noise of the compass; default estimated from the data (floor 0.3 deg).
    course_sigma : 1-sigma of one course sample at ~0.85 m/s (scaled by 0.85/speed, floor 1.5).
    smooth_s : extra Gaussian low-pass (sigma, seconds) on the fused heading; 0 = none. Removes real
        yaw faster than about this period along with the noise, so raise it only if the swath edges look ragged.
    """
    t = np.asarray(t, float)
    h = np.asarray(heading_deg, float)
    if t.shape != h.shape or t.size < 3:
        raise ValueError("t and heading_deg must have the same length (>= 3)")
    good = np.isfinite(h) & np.isfinite(t)
    if good.sum() < 3:
        raise ValueError("no usable heading values")
    t, h = t[good], h[good]
    pitch = None if pitch_deg is None else np.asarray(pitch_deg, float)[good]
    # continuous compass in degrees, referenced to its own circular mean so the numbers stay small
    u = np.degrees(np.unwrap(np.radians(h))) + float(offset_deg)
    base = float(np.median(u))
    u = u - base

    t0 = t[0]
    n = int(np.floor((t[-1] - t0) / grid_dt)) + 1
    g = t0 + grid_dt * np.arange(n)
    z = _bin_median(t, u, g)
    zf = _fill(z)
    have = np.isfinite(z)

    # --- compass noise scale and pitch inflation
    k = max(3, int(round(20.0 / grid_dt))) | 1
    hp = zf - median_filter(zf, size=k, mode="nearest")
    s0 = float(compass_sigma) if compass_sigma is not None else max(0.3, 1.4826 * float(np.median(np.abs(hp[have]))))
    infl = np.ones(n)
    if pitch is not None and np.isfinite(pitch).sum() > 3:
        pg = _fill(_bin_median(t, pitch, g))
        kw = max(3, int(round(pitch_window_s / grid_dt))) | 1
        dev = np.abs(pg - median_filter(pg, size=kw, mode="nearest"))
        infl = 1.0 + (dev / pitch_scale_deg) ** 2
    r_c0 = (s0 * infl) ** 2

    # --- course measurements on the same grid (subsampled so their slow errors are not over-counted)
    zc = np.full(n, np.nan)
    r_v = np.full(n, np.inf)
    if course_deg is not None:
        ct = t if course_t is None else np.asarray(course_t, float)
        cd = np.asarray(course_deg, float)
        sp = None if speed is None else np.asarray(speed, float)
        okc = np.isfinite(cd) & np.isfinite(ct)
        if sp is not None:
            okc &= np.isfinite(sp)
        if okc.sum() > 3:
            cu = np.unwrap(np.radians(cd[okc]))
            cg = np.degrees(np.interp(g, ct[okc], cu))
            # bring the course onto the same branch as the compass: (compass - course) is small
            cg = cg - 360.0 * np.round((cg - (zf + base)) / 360.0)
            spd = np.full(n, 0.85) if sp is None else np.interp(g, ct[okc], sp[okc])
            use = spd >= min_speed
            sub = (np.arange(n) % max(1, int(round(5.0 / grid_dt)))) == 0
            zc = np.where(use & sub, cg - base, np.nan)
            sig = np.maximum(1.5, course_sigma * 0.85 / np.maximum(spd, min_speed))
            r_v = np.where(np.isfinite(zc), (1.5 * sig) ** 2, np.inf)
    use_course = bool(np.isfinite(zc).any())

    # --- Kalman filter / RTS smoother on x = [psi, kappa]
    dt = grid_dt
    Q = np.diag([yaw_sigma**2 * dt, kappa_sigma**2 * dt])
    w = np.ones(n)  # robust compass weights
    x_s = P_s = None
    kap0 = 0.0
    if use_course:
        d0 = (zf - zc)[np.isfinite(zc)]
        kap0 = float(np.median(d0))
    for it in range(max(1, irls_iterations) + 1):
        rc = np.where(have, r_c0 / np.maximum(w, 1e-3), np.inf)
        xf = np.zeros((n, 2))
        Pf = np.zeros((n, 2, 2))
        xp = np.zeros((n, 2))
        Pp = np.zeros((n, 2, 2))
        x = np.array([zf[0], kap0])
        P = np.diag([4.0, 25.0 if use_course else 1e-6])
        for i in range(n):
            if i > 0:
                x = np.array([x[0], x[1]])
                P = P + Q
            xp[i], Pp[i] = x, P
            # compass update
            if np.isfinite(rc[i]):
                S = P[0, 0] + rc[i]
                K = P[:, 0] / S
                x = x + K * (zf[i] - x[0])
                P = P - np.outer(K, P[0, :])
            # course update: z = psi - kappa
            if np.isfinite(r_v[i]):
                Hc = np.array([1.0, -1.0])
                S = Hc @ P @ Hc + r_v[i]
                K = (P @ Hc) / S
                x = x + K * (zc[i] - Hc @ x)
                P = P - np.outer(K, Hc @ P)
            xf[i], Pf[i] = x, P
        xs = xf.copy()
        Ps = Pf.copy()
        for i in range(n - 2, -1, -1):
            C = Pf[i] @ np.linalg.inv(Pp[i + 1])  # F = I
            xs[i] = xf[i] + C @ (xs[i + 1] - xp[i + 1])
            Ps[i] = Pf[i] + C @ (Ps[i + 1] - Pp[i + 1]) @ C.T
        x_s, P_s = xs, Ps
        if it == irls_iterations:
            break
        res = np.where(have, zf - xs[:, 0], 0.0)
        sd = np.sqrt(r_c0)
        a = (res / sd) ** 2
        w = np.where(have, (t_dof + 1.0) / (t_dof + a), 1.0)
    n_down = int(np.sum(have & (w < 0.5)))
    psi = x_s[:, 0]
    if smooth_s and smooth_s > 0:
        from scipy.ndimage import gaussian_filter1d

        psi = gaussian_filter1d(psi, sigma=smooth_s / grid_dt, mode="nearest")
    heading = (psi + base) % 360.0
    kappa = x_s[:, 1]
    sig = np.sqrt(np.maximum(P_s[:, 0, 0], 0.0))

    # compass (offset applied) minus course, for reporting
    okc = np.isfinite(zc)
    if use_course and okc.any():
        dd = (zf - zc)[okc]
        offset = float(wrap180(np.median(dd)))
        spread = float(1.4826 * np.median(np.abs(dd - np.median(dd))))
    else:
        offset, spread = 0.0, float("nan")
    return HeadingSolution(
        t=g, heading_deg=heading, sigma_deg=sig, kappa_deg=kappa, compass_weight=np.where(have, np.minimum(w, 1.0), 0.0),
        offset_deg=offset, offset_spread_deg=spread, n_downweighted=n_down,
        params={"compass_sigma": s0, "course_sigma": course_sigma, "yaw_sigma": yaw_sigma, "kappa_sigma": kappa_sigma,
                "pitch_scale_deg": pitch_scale_deg, "offset_applied_deg": float(offset_deg), "smooth_s": float(smooth_s)},
    )
