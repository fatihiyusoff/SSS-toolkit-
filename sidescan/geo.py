"""Map projection (WGS84 <-> UTM) and a simple robust position smoother."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d

_A = 6378137.0
_F = 1.0 / 298.257223563
_K0 = 0.9996


def utm_zone(lon_deg: float) -> int:
    return int(math.floor((lon_deg + 180.0) / 6.0) % 60) + 1


def utm_epsg(zone: int, north: bool) -> int:
    return (32600 if north else 32700) + zone


def _tm_constants():
    n = _F / (2.0 - _F)
    A = _A / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    alpha = (
        n / 2 - 2 * n**2 / 3 + 5 * n**3 / 16 + 41 * n**4 / 180,
        13 * n**2 / 48 - 3 * n**3 / 5 + 557 * n**4 / 1440,
        61 * n**3 / 240 - 103 * n**4 / 140,
        49561 * n**4 / 161280,
    )
    beta = (
        n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96 - n**4 / 360,
        n**2 / 48 + n**3 / 15 - 437 * n**4 / 1440,
        17 * n**3 / 480 - 37 * n**4 / 840,
        4397 * n**4 / 161280,
    )
    delta = (
        2 * n - 2 * n**2 / 3 - 2 * n**3 + 116 * n**4 / 45,
        7 * n**2 / 3 - 8 * n**3 / 5 - 227 * n**4 / 45,
        56 * n**3 / 15 - 136 * n**4 / 35,
        4279 * n**4 / 630,
    )
    return n, A, alpha, beta, delta


def latlon_to_utm(lat, lon, zone: Optional[int] = None, north: Optional[bool] = None):
    """WGS84 degrees -> UTM metres. Zone and hemisphere default to those of the median position.

    Returns ``(easting, northing, zone, north)``.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    if zone is None:
        zone = utm_zone(float(np.nanmedian(lon)))
    if north is None:
        north = bool(np.nanmedian(lat) >= 0)
    lon0 = (zone - 1) * 6 - 180 + 3
    _n, A, alpha, _b, _d = _tm_constants()
    e = math.sqrt(_F * (2.0 - _F))
    phi = np.radians(lat)
    dl = np.radians(lon - lon0)
    sphi = np.sin(phi)
    t = np.sinh(np.arctanh(sphi) - e * np.arctanh(e * sphi))
    xi = np.arctan2(t, np.cos(dl))
    eta = np.arcsinh(np.sin(dl) / np.hypot(t, np.cos(dl)))
    E = eta.copy()
    N = xi.copy()
    for j, a in enumerate(alpha, start=1):
        E = E + a * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
        N = N + a * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
    return 500000.0 + _K0 * A * E, (0.0 if north else 10_000_000.0) + _K0 * A * N, zone, north


def utm_to_latlon(E, N, zone: int, north: bool = True):
    """UTM metres -> WGS84 degrees ``(lat, lon)`` (inverse of :func:`latlon_to_utm`)."""
    E = np.asarray(E, dtype=float)
    N = np.asarray(N, dtype=float)
    lon0 = (zone - 1) * 6 - 180 + 3
    _n, A, _a, beta, delta = _tm_constants()
    xi = (N - (0.0 if north else 10_000_000.0)) / (_K0 * A)
    eta = (E - 500000.0) / (_K0 * A)
    xi_p, eta_p = xi.copy(), eta.copy()
    for j, b in enumerate(beta, start=1):
        xi_p = xi_p - b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta_p = eta_p - b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xi_p) / np.cosh(eta_p))
    phi = chi.copy()
    for j, d in enumerate(delta, start=1):
        phi = phi + d * np.sin(2 * j * chi)
    lam = np.arctan2(np.sinh(eta_p), np.cos(xi_p))
    return np.degrees(phi), lon0 + np.degrees(lam)


def _odd_pad(x: np.ndarray, n: int) -> np.ndarray:
    """Extend by point reflection so linear trends survive filtering near the ends."""
    n = min(n, x.size - 1)
    if n <= 0:
        return x
    left = 2 * x[0] - x[n:0:-1]
    right = 2 * x[-1] - x[-2 : -n - 2 : -1]
    return np.concatenate([left, x, right])


def smooth_positions(t: np.ndarray, E: np.ndarray, N: np.ndarray, window_s: float) -> Tuple[np.ndarray, np.ndarray]:
    """Robustly smooth a fix series that is repeated between updates and can jump.

    Repeated positions are collapsed to their first occurrence, resampled to 0.5 s, passed
    through a running median then a running mean of ``window_s`` seconds, and interpolated
    back to the ping times. Simple and model-free; see :mod:`sidescan.nav` for the Kalman
    filter that should be preferred for noisy (USBL) fixes.
    """
    if window_s <= 0:
        return E.copy(), N.copy()
    chg = np.r_[True, (np.diff(E) != 0) | (np.diff(N) != 0)]
    tf, Ef, Nf = t[chg], E[chg], N[chg]
    if tf.size < 3:
        return E.copy(), N.copy()
    dt = 0.5
    g = np.arange(tf[0], tf[-1] + dt, dt)
    out = []
    k = max(3, int(round(window_s / dt)) | 1)
    for v in (Ef, Nf):
        x = np.interp(g, tf, v)
        pad = k
        xp = _odd_pad(x, pad)
        xp = median_filter(xp, size=k, mode="nearest")
        xp = uniform_filter1d(xp, size=max(3, k // 2), mode="nearest")
        p = min(pad, x.size - 1)
        out.append(np.interp(t, g, xp[p : p + x.size]))
    return out[0], out[1]
